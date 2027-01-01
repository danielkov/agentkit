//! A second copy of a request whose response has gone quiet.
//!
//! A stuck response and a model that reasons quietly look the same from here, so
//! the original keeps running and the first copy to advance answers the turn.
use super::*;

type Opening = std::pin::Pin<Box<dyn Future<Output = Option<Box<LiveAttempt>>> + Send>>;

/// `response.created` alone says nothing: stuck responses send it too.
const ACCEPTED: u64 = 1;

pub(super) struct Hedge {
    /// Private to this copy until it wins, so a losing one cannot change the turn's state.
    turn_state: Arc<Mutex<Option<HeaderValue>>>,
    /// The turn's wire bytes as if this copy were its only attempt since it was sent.
    wire_bytes: usize,
    stage: Stage,
}

enum Stage {
    Opening(Opening),
    Live(Box<LiveAttempt>),
}

pub(super) enum HedgeStep {
    Opened(Option<Box<LiveAttempt>>),
    Read(Result<Option<LiveChunk>, HttpError>),
}

impl Hedge {
    /// Time left before `attempt` deserves a second copy, or `None` if it never does.
    ///
    /// Only an answer that has produced nothing is raced. The request must also be
    /// safe to send twice: `store: false`, on a socket of its own.
    pub(super) fn due(
        context: &ResponsesRequestContext,
        attempt: &LiveAttempt,
    ) -> Option<Duration> {
        let delay = context.config.hedge_delay?;
        (attempt.progress <= ACCEPTED
            && matches!(attempt.body, LiveBody::WebSocket(_))
            && context.config.request_policy.store == Some(false))
        .then(|| delay.saturating_sub(attempt.progress_at.elapsed()))
    }

    pub(super) fn open(context: &ResponsesRequestContext) -> Result<Self, LoopError> {
        let turn_state = context
            .turn_state
            .lock()
            .map_err(|_| local_error(ProviderFailureReason::Protocol))?
            .clone();
        let turn_state = Arc::new(Mutex::new(turn_state));
        let mut config = (*context.config).clone();
        // Never fall back to HTTP for an optional copy.
        config.transport = OpenAIResponsesTransport::WebSocket;
        let mut copy = ResponsesRequestContext {
            client: context.client.clone(),
            config: Arc::new(config),
            websocket_client: context.websocket_client.clone(),
            body: context.body.clone(),
            // The original is still running. The provider must not merge the two.
            idempotency_key: format!("{}-hedge", context.idempotency_key),
            session_id: context.session_id.clone(),
            prompt_cache_key: context.prompt_cache_key.clone(),
            turn_state: turn_state.clone(),
            auth: context.auth.clone(),
            deadline: context.deadline.clone(),
            retries: context.retries,
            refreshed: context.refreshed,
            wire_bytes: context.wire_bytes,
            tracker: context.tracker.for_copy(),
            websocket: Some(websocket::Lease::checkout(Arc::default())?),
            websocket_sent: false,
        };
        let opening = async move {
            let opened_at = Instant::now();
            let deadline = copy
                .config
                .resilience
                .as_ref()
                .and_then(|config| config.attempt_timeout)
                .map(LogicalDeadline::new);
            let open_timeout = copy.config.open_timeout();
            let logical = copy.deadline.clone();
            attempt_with_timeout(
                send_live_attempt(&mut copy, None, &mut None),
                Some(open_timeout),
                logical.as_ref(),
                None,
            )
            .await
            .ok()
            .map(|mut attempt| {
                attempt.deadline = deadline;
                attempt.progress_at = opened_at;
                attempt.idle_from = Some(Instant::now());
                Box::new(attempt)
            })
        };
        Ok(Self {
            turn_state,
            wire_bytes: context.wire_bytes,
            stage: Stage::Opening(Box::pin(opening)),
        })
    }

    /// Waits for the copy to open or receive a frame, within the copy's own time limits.
    /// Dropping this future loses nothing.
    pub(super) async fn step(&mut self, config: &OpenAIResponsesConfig) -> HedgeStep {
        match &mut self.stage {
            Stage::Opening(opening) => HedgeStep::Opened(opening.await),
            Stage::Live(attempt) => {
                let timeout = time_left(attempt, config);
                HedgeStep::Read(
                    attempt
                        .body
                        .next_chunk(timeout, &mut attempt.idle_timer)
                        .await,
                )
            }
        }
    }

    /// Applies a step. Returns `None` when the copy failed, which never affects the original.
    pub(super) fn apply(
        mut self,
        step: HedgeStep,
        context: &mut ResponsesRequestContext,
    ) -> Option<Self> {
        match step {
            HedgeStep::Opened(opened) => {
                self.stage = Stage::Live(opened?);
                // What the original received before the copy was sent belongs to both.
                self.wire_bytes = context.wire_bytes;
            }
            HedgeStep::Read(read) => {
                let Stage::Live(attempt) = &mut self.stage else {
                    return None;
                };
                let chunk = read.ok()??;
                std::mem::swap(&mut context.wire_bytes, &mut self.wire_bytes);
                let received = attempt.receive(chunk, context);
                std::mem::swap(&mut context.wire_bytes, &mut self.wire_bytes);
                received.ok()?;
                attempt.idle_from = Some(Instant::now());
                // Date any progress now, not when the winner is next read.
                attempt.stall_remaining(&context.config);
            }
        }
        Some(self)
    }

    pub(super) fn is_opening(&self) -> bool {
        matches!(self.stage, Stage::Opening(_))
    }

    /// Whether an open copy has run out of its own time, noticed or not.
    pub(super) fn is_expired(&mut self, config: &OpenAIResponsesConfig) -> bool {
        match &mut self.stage {
            Stage::Opening(_) => false,
            Stage::Live(attempt) => time_left(attempt, config).is_some_and(|left| left.is_zero()),
        }
    }

    pub(super) fn has_advanced(&self) -> bool {
        matches!(&self.stage, Stage::Live(attempt) if attempt.decoder.state.progress > ACCEPTED)
    }

    /// Makes the copy the turn's own attempt.
    pub(super) fn promote(
        self,
        context: &mut ResponsesRequestContext,
    ) -> Result<LiveAttempt, LoopError> {
        let protocol = || local_error(ProviderFailureReason::Protocol);
        let Stage::Live(mut attempt) = self.stage else {
            return Err(protocol());
        };
        let state = self.turn_state.lock().map_err(|_| protocol())?.clone();
        *context.turn_state.lock().map_err(|_| protocol())? = state;
        attempt.decoder.state.turn_state = context.turn_state.clone();
        context.wire_bytes = self.wire_bytes;
        context.websocket_sent = true;
        Ok(*attempt)
    }
}

/// The original answered, so its copy is no longer needed.
pub(super) fn original_advanced(attempt: &LiveAttempt) -> bool {
    attempt.progress > ACCEPTED
}

fn time_left(attempt: &mut LiveAttempt, config: &OpenAIResponsesConfig) -> Option<Duration> {
    let idle_from = attempt.idle_from.unwrap_or_else(Instant::now);
    [
        config
            .idle_timeout()
            .map(|limit| limit.saturating_sub(idle_from.elapsed())),
        attempt
            .deadline
            .as_ref()
            .map(|limit| limit.budget.saturating_sub(limit.started_at.elapsed())),
        attempt.stall_remaining(config),
    ]
    .into_iter()
    .flatten()
    .min()
}
