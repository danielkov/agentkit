//! Project provisional model events before the consumer assigns message IDs.
//! Never modify the winning result or infer a tool call from matching text.
use super::{
    Delta, LoopError, ModelTurn, ModelTurnEvent as Event, PartId, PartKind, TurnCancellation,
    inference::StopReason,
};
use std::{collections::VecDeque, time::Duration};

/// Choose a projection before publishing provisional output. Reconcile and
/// Buffered require a session started with response-attempt supersession.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OutputDelivery {
    /// Match text up to this many bytes. Beyond the bound use full replacement.
    Reconcile { max_bytes: usize },
    /// Limit the sum of serialized provisional events. Finished is never copied.
    Buffered { max_bytes: usize },
    /// Start the session without supersession when output cannot be replaced.
    Irreversible,
}

pub struct ManagedTurn<T> {
    inner: T,
    projection: Projection,
    ready: VecDeque<Event>,
    batch: VecDeque<Event>,
}

enum Projection {
    Stopped(StopReason),
    Pass,
    Text(Prefix),
    Buffer {
        limit: usize,
        bytes: usize,
        pending: VecDeque<Event>,
    },
}

#[derive(Default)]
struct Prefix {
    limit: usize,
    // Only an uninterrupted, single textual part can be spliced. A tool,
    // metadata change or distinct part requires a real replacement marker.
    visible: Option<(PartId, PartKind)>,
    text: String,
    incoming: Option<PartId>,
    matched: Option<usize>,
    replace_only: bool,
    usage: Option<agentkit_core::Usage>,
}

impl Prefix {
    fn reset(&mut self) {
        *self = Self {
            limit: self.limit,
            ..Self::default()
        }
    }
    fn project(&mut self, mut event: Event, out: &mut VecDeque<Event>) {
        use Delta::{AppendText, BeginPart};
        // A matching prefix hides the reset, so publishing speculative usage
        // would leak counts from a discarded attempt. Keep only the latest snapshot.
        if let Event::Usage(mut usage) = event {
            if let Some(previous) = self.usage.take() {
                usage.tokens = usage.tokens.or(previous.tokens);
                usage.cost = usage.cost.or(previous.cost);
            }
            self.usage = Some(usage);
            return;
        }
        if matches!(event, Event::ResponseAttemptSuperseded) {
            self.usage = None;
            if !self.replace_only && self.visible.is_some() {
                self.matched = Some(0);
                self.incoming = None;
            } else {
                self.reset();
                out.push_back(event)
            }
            return;
        }
        if let Some(n) = self.matched {
            let (_, kind) = self
                .visible
                .as_ref()
                .expect("matched prefix has a visible part");
            match &mut event {
                Event::Delta(BeginPart { part_id, kind: k })
                    if k == kind && self.incoming.is_none() =>
                {
                    self.incoming = Some(part_id.clone());
                    return;
                }
                Event::Delta(AppendText { part_id, chunk })
                    if self.incoming.as_ref() == Some(part_id) =>
                {
                    let remaining = &self.text[n..];
                    if remaining.starts_with(chunk.as_str()) {
                        self.matched = Some(n + chunk.len());
                        return;
                    }
                    if chunk.starts_with(remaining) {
                        chunk.drain(..remaining.len());
                        self.matched = None;
                    }
                }
                _ if n == self.text.len() && self.incoming.is_some() => self.matched = None,
                _ => {}
            }
            if self.matched.is_some() {
                out.push_back(Event::ResponseAttemptSuperseded);
                let part = self.incoming.take().map(|id| (id, *kind));
                self.text.truncate(n);
                if let Some((id, kind)) = &part {
                    out.push_back(Event::Delta(BeginPart {
                        part_id: id.clone(),
                        kind: *kind,
                    }));
                    if n != 0 {
                        out.push_back(Event::Delta(AppendText {
                            part_id: id.clone(),
                            chunk: self.text.clone(),
                        }));
                    }
                }
                self.visible = part;
                self.matched = None;
            }
        }
        // Transpose IDs for the entire attempt. The replacement may reuse the
        // old visible ID for a second part after its first BeginPart was hidden.
        if let (
            Some((visible, _)),
            Some(incoming),
            Event::Delta(
                BeginPart { part_id, .. }
                | AppendText { part_id, .. }
                | Delta::AppendBytes { part_id, .. }
                | Delta::SetMetadata { part_id, .. }
                | Delta::ReplaceStructured { part_id, .. },
            ),
        ) = (&self.visible, &self.incoming, &mut event)
            && visible != incoming
        {
            if part_id == incoming {
                *part_id = visible.clone();
            } else if part_id == visible {
                *part_id = incoming.clone();
            }
        }
        if !self.replace_only {
            match &mut event {
                Event::Delta(BeginPart { part_id, kind })
                    if self.visible.is_none()
                        && matches!(kind, PartKind::Text | PartKind::Reasoning) =>
                {
                    self.visible = Some((part_id.clone(), *kind))
                }
                Event::Delta(AppendText { part_id, chunk })
                    if self.visible.as_ref().is_some_and(|(id, _)| id == part_id)
                        && self.text.len().saturating_add(chunk.len()) <= self.limit =>
                {
                    self.text.push_str(chunk)
                }
                _ => {
                    self.replace_only = true;
                    self.text = String::new()
                }
            }
        }
        if matches!(event, Event::Finished(_))
            && let Some(usage) = self.usage.take()
        {
            out.push_back(Event::Usage(usage));
        }
        out.push_back(event);
    }
}
impl OutputDelivery {
    pub fn wrap<T: ModelTurn>(self, inner: T) -> ManagedTurn<T> {
        let projection = match self {
            Self::Irreversible => Projection::Pass,
            Self::Reconcile { max_bytes } => Projection::Text(Prefix {
                limit: max_bytes,
                ..Default::default()
            }),
            Self::Buffered { max_bytes } => Projection::Buffer {
                limit: max_bytes,
                bytes: 0,
                pending: VecDeque::new(),
            },
        };
        ManagedTurn {
            inner,
            projection,
            ready: VecDeque::new(),
            batch: VecDeque::new(),
        }
    }
}
impl<T: ModelTurn> ManagedTurn<T> {
    fn stop(&mut self, reason: StopReason) -> LoopError {
        if let Projection::Stopped(previous) = self.projection {
            return previous.error();
        }
        self.projection = Projection::Stopped(reason);
        self.ready.clear();
        self.batch.clear();
        self.inner.on_stopped(reason);
        reason.error()
    }
}
impl<T: ModelTurn> ModelTurn for ManagedTurn<T> {
    fn on_stopped(&mut self, reason: StopReason) {
        self.stop(reason);
    }
    fn on_cancelled(&mut self) {
        self.stop(StopReason::Cancelled);
    }
    fn retry_after(&self) -> Option<Duration> {
        self.inner.retry_after()
    }
    async fn next_event(
        &mut self,
        cancel: Option<&TurnCancellation>,
    ) -> Result<Option<Event>, LoopError> {
        if matches!(self.projection, Projection::Pass) {
            return self.inner.next_event(cancel).await;
        }
        loop {
            if cancel.is_some_and(TurnCancellation::is_cancelled) {
                return Err(self.stop(StopReason::Cancelled));
            }
            if let Projection::Stopped(reason) = self.projection {
                return Err(reason.error());
            }
            if let Some(event) = self.ready.pop_front() {
                return Ok(Some(event));
            }
            let event = if let Some(e) = self.batch.pop_front() {
                e
            } else {
                let e = match self.inner.next_event(cancel).await {
                    Ok(Some(e)) => e,
                    Err(LoopError::Cancelled) => {
                        // The inner poll already handled cancellation. Drop pending output.
                        self.projection = Projection::Stopped(StopReason::Cancelled);
                        return Err(LoopError::Cancelled);
                    }
                    other => return other,
                };
                if !matches!(e, Event::ResponseAttemptSuperseded | Event::Finished(_)) {
                    self.inner.drain_ready(&mut self.batch)
                }
                e
            };
            match &mut self.projection {
                Projection::Pass | Projection::Stopped(_) => unreachable!(),
                Projection::Text(prefix) => prefix.project(event, &mut self.ready),
                Projection::Buffer {
                    limit,
                    bytes,
                    pending,
                } => match event {
                    Event::ResponseAttemptSuperseded => {
                        pending.clear();
                        *bytes = 0
                    }
                    Event::Finished(_) => {
                        std::mem::swap(&mut self.ready, pending);
                        self.ready.push_back(event)
                    }
                    _ => {
                        let mut count = Counter(0);
                        if serde_json::to_writer(&mut count, &event).is_err() {
                            return Err(self.stop(StopReason::InvariantBroken));
                        }
                        if count.0 > *limit - *bytes {
                            return Err(self.stop(StopReason::BufferLimit));
                        }
                        *bytes += count.0;
                        pending.push_back(event)
                    }
                },
            }
        }
    }
    fn drain_ready(&mut self, out: &mut VecDeque<Event>) {
        match &mut self.projection {
            Projection::Pass => self.inner.drain_ready(out),
            Projection::Text(prefix) => {
                while self.ready.front().is_some_and(|e| {
                    !matches!(e, Event::Finished(_) | Event::ResponseAttemptSuperseded)
                }) {
                    out.push_back(self.ready.pop_front().unwrap())
                }
                while self.ready.is_empty()
                    && let Some(event) = self.batch.pop_front()
                {
                    if prefix.matched.is_some() {
                        prefix.project(event, &mut self.ready)
                    } else {
                        prefix.project(event, out)
                    }
                }
            }
            Projection::Buffer { .. } | Projection::Stopped(_) => {}
        }
    }
}
struct Counter(usize);
impl std::io::Write for Counter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 = self.0.saturating_add(buf.len());
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ModelTurnResult;
    struct Stream(VecDeque<Event>);
    impl ModelTurn for Stream {
        async fn next_event(
            &mut self,
            _: Option<&TurnCancellation>,
        ) -> Result<Option<Event>, LoopError> {
            Ok(self.0.pop_front())
        }
    }
    fn start(id: &str) -> Event {
        Event::Delta(Delta::BeginPart {
            part_id: id.into(),
            kind: PartKind::Text,
        })
    }
    fn text(id: &str, s: &str) -> Event {
        Event::Delta(Delta::AppendText {
            part_id: id.into(),
            chunk: s.into(),
        })
    }
    fn end() -> Event {
        Event::finished(ModelTurnResult {
            finish_reason: agentkit_core::FinishReason::Completed,
            output_items: vec![],
            usage: None,
            metadata: Default::default(),
            model: None,
            response_id: None,
        })
    }
    async fn collect(mode: OutputDelivery, events: Vec<Event>) -> Result<Vec<Event>, LoopError> {
        let mut turn = mode.wrap(Stream(events.into()));
        let mut out = VecDeque::new();
        while let Some(e) = turn.next_event(None).await? {
            out.push_back(e);
            turn.drain_ready(&mut out)
        }
        Ok(out.into())
    }
    #[tokio::test]
    async fn prefix_uses_content_not_provider_ids_or_chunk_boundaries() {
        use Event::ResponseAttemptSuperseded as Reset;
        let mode = OutputDelivery::Reconcile { max_bytes: 32 };
        let usage = || Event::Usage(Default::default());
        let input = vec![
            usage(),
            start("a"),
            text("a", "hi 🍏"),
            Reset,
            start("b"),
            text("b", "hi"),
            Reset,
            usage(),
            start("c"),
            text("c", "h"),
            text("c", "i 🍏!"),
            text("c", "!"),
            end(),
        ];
        assert_eq!(
            collect(mode, input).await.unwrap(),
            vec![
                start("a"),
                text("a", "hi 🍏"),
                text("a", "!"),
                text("a", "!"),
                usage(),
                end()
            ]
        );
        for (s, mut suffix) in [
            ("hi", vec![]),
            ("", vec![Reset, start("b")]),
            ("ho", vec![Reset, start("b"), text("b", "ho")]),
        ] {
            let mut events = vec![usage(), start("a"), text("a", "hi"), Reset];
            if s == "ho" {
                events.push(usage());
                suffix.push(usage());
            }
            events.push(start("b"));
            if !s.is_empty() {
                events.push(text("b", s))
            }
            events.push(end());
            let mut expected = vec![start("a"), text("a", "hi")];
            expected.append(&mut suffix);
            expected.push(end());
            assert_eq!(collect(mode, events).await.unwrap(), expected);
        }
        let mut events = vec![
            start("a"),
            text("a", "long"),
            Reset,
            start("b"),
            text("b", "lo"),
            end(),
        ];
        assert_eq!(collect(mode, events.clone()).await.unwrap(), events);
        events.insert(5, text("b", "t"));
        assert_eq!(collect(mode, events.clone()).await.unwrap(), events);
    }
    #[tokio::test]
    async fn splicing_keeps_reused_ids_distinct() {
        let events = vec![
            start("a"),
            text("a", "hi"),
            Event::ResponseAttemptSuperseded,
            start("b"),
            text("b", "hi!"),
            start("a"),
            text("a", "other"),
            text("b", "."),
            end(),
        ];
        assert_eq!(
            collect(OutputDelivery::Reconcile { max_bytes: 8 }, events)
                .await
                .unwrap(),
            vec![
                start("a"),
                text("a", "hi"),
                text("a", "!"),
                start("b"),
                text("b", "other"),
                text("a", "."),
                end()
            ]
        );
    }
    #[tokio::test]
    async fn spliced_part_keeps_visible_id_after_limit_and_metadata() {
        let metadata = |id: &str| {
            Event::Delta(Delta::SetMetadata {
                part_id: id.into(),
                metadata: Default::default(),
            })
        };
        let tail = |id| [text(id, "y"), metadata(id), text(id, "z"), end()];
        let mut events = vec![start("a"), text("a", "x")];
        let mut expected = events.clone();
        expected.extend(tail("a"));
        events.extend([Event::ResponseAttemptSuperseded, start("b"), text("b", "x")]);
        events.extend(tail("b"));
        for max_bytes in [1, 32] {
            let mode = OutputDelivery::Reconcile { max_bytes };
            assert_eq!(collect(mode, events.clone()).await.unwrap(), expected);
        }
    }
    #[tokio::test]
    async fn buffered_stop_survives_repoll_and_discards_queued_events() {
        let e = text("a", "x");
        let len = serde_json::to_vec(&e).unwrap().len();
        for max_bytes in [len, 2 * len] {
            let mut turn = OutputDelivery::Buffered { max_bytes }
                .wrap(Stream([e.clone(), e.clone(), end()].into()));
            let controller = agentkit_core::CancellationController::new();
            let cancel = controller.handle().checkpoint();
            if max_bytes > len {
                assert_eq!(turn.next_event(None).await.unwrap(), Some(e.clone()));
                controller.interrupt();
            }
            for token in [Some(&cancel), None] {
                let err = turn.next_event(token).await.unwrap_err();
                if max_bytes > len {
                    assert!(matches!(err, LoopError::Cancelled));
                } else {
                    assert_eq!(
                        err.provider_failure().unwrap().reason,
                        crate::ProviderFailureReason::Stopped(StopReason::BufferLimit)
                    );
                }
                let mut out = VecDeque::new();
                turn.drain_ready(&mut out);
                assert!(out.is_empty());
            }
        }
    }
    #[tokio::test]
    async fn bounded_delivery_never_leaks_a_failed_attempt() {
        let e = text("a", "test");
        let len = serde_json::to_vec(&e).unwrap().len();
        let events = vec![
            e.clone(),
            Event::ResponseAttemptSuperseded,
            e.clone(),
            end(),
        ];
        for max_bytes in [len - 1, len, len + 1] {
            let output = collect(OutputDelivery::Buffered { max_bytes }, events.clone()).await;
            if max_bytes < len {
                assert_eq!(
                    output.unwrap_err().provider_failure().unwrap().reason,
                    crate::ProviderFailureReason::Stopped(StopReason::BufferLimit)
                )
            } else {
                assert_eq!(output.unwrap(), vec![e.clone(), end()])
            }
        }
        assert!(
            collect(OutputDelivery::Buffered { max_bytes: len }, vec![e])
                .await
                .unwrap()
                .is_empty()
        );
    }
}
