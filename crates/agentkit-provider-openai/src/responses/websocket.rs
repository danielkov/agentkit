//! A session owns at most one leased socket. No lock is held across I/O.
use super::*;
use futures_util::{FutureExt, SinkExt, StreamExt};
use serde::Deserialize;
use tokio_tungstenite::{
    WebSocketStream,
    tungstenite::{
        Error as WsError, Message,
        error::ProtocolError,
        handshake::{client::generate_key, derive_accept_key},
        protocol::{Role, WebSocketConfig, frame::coding::CloseCode},
    },
};

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Default)]
pub(super) struct Session {
    busy: bool,
    http_only: bool,
    idle: Option<Box<Connection>>,
}

/// Writers: checkout, sticky fallback, completion and Drop. Checkout commits the
/// busy bit and takes the socket under one guard. Only that lease can return it.
/// Failure/cancellation/unwind drops the private socket; Drop clears the claim.
/// Poison is fail-closed, never recovered. No callbacks/I/O/destructors run under
/// the guard. A completed owned turn releases its claim before returning Finished.
pub(super) struct Lease {
    session: Arc<Mutex<Session>>,
    connection: Option<Box<Connection>>,
    reusable: bool,
    http_only: bool,
}

impl Lease {
    pub(super) fn checkout(session: Arc<Mutex<Session>>) -> Result<Self, LoopError> {
        let (connection, http_only) = {
            let mut state = session
                .lock()
                .map_err(|_| local_error(ProviderFailureReason::Protocol))?;
            if state.busy {
                return Err(LoopError::Provider(
                    "Responses WebSocket session already has an active turn".into(),
                ));
            }
            state.busy = true;
            (state.idle.take(), state.http_only)
        };
        Ok(Self {
            session,
            connection,
            reusable: false,
            http_only,
        })
    }

    pub(super) fn http_only(&self) -> bool {
        self.http_only
    }

    fn fallback(&mut self) -> Result<(), AttemptFailure> {
        self.session
            .lock()
            .map_err(|_| local_failure("WebSocket session lock poisoned"))?
            .http_only = true;
        self.http_only = true;
        Ok(())
    }

    pub(super) fn complete(&mut self, mut connection: Box<Connection>, response_id: Option<&str>) {
        // Only successful response.completed checkpoints may survive the lease.
        if let Some(id) = response_id
            && id.len() <= 1024
            && connection.completed_ids.len() < 1024
        {
            connection.completed_ids.insert(id.to_owned());
            if !connection.checkpoint.as_ref().is_some_and(|c| c.completed) {
                connection.checkpoint = None;
            } else if let Some(checkpoint) = &mut connection.checkpoint {
                checkpoint.response_id = id.to_owned();
            }
            self.connection = Some(connection);
            self.reusable = true;
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let returned = if self.reusable {
            self.connection.take()
        } else {
            None
        };
        // No poison recovery: a poisoned session rejects all future checkouts.
        let old = if let Ok(mut state) = self.session.lock() {
            state.busy = false;
            std::mem::replace(&mut state.idle, returned)
        } else {
            returned
        };
        drop(old);
    }
}

pub(super) struct Connection {
    stream: WebSocketStream<reqwest::Upgraded>,
    pong_pending: bool,
    auth_headers: HeaderMap,
    binding: Option<String>,
    completed_ids: BTreeSet<String>,
    checkpoint: Option<Checkpoint>,
    previous_response_id: Option<String>,
}

struct ZeroizingValue(Value);

fn zeroize_value(root: &mut Value) {
    let mut stack = vec![std::mem::take(root)];
    while let Some(value) = stack.pop() {
        match value {
            Value::String(mut text) => text.zeroize(),
            Value::Array(mut items) => {
                for item in items.iter_mut() {
                    stack.push(std::mem::take(item));
                }
            }
            Value::Object(mut map) => {
                for (_, val) in map.iter_mut() {
                    stack.push(std::mem::take(val));
                }
                for (mut key, _) in map {
                    key.zeroize();
                }
            }
            Value::Null | Value::Bool(_) | Value::Number(_) => {}
        }
    }
}

impl Drop for ZeroizingValue {
    fn drop(&mut self) {
        zeroize_value(&mut self.0);
    }
}

fn map_preserves_insertion_order() -> bool {
    static PRESERVES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PRESERVES.get_or_init(|| {
        let mut map = serde_json::Map::new();
        map.insert("b".into(), Value::Null);
        map.insert("a".into(), Value::Null);
        map.keys().next().map(String::as_str) == Some("b")
    })
}

/// Serializes any `serde_json::Value` in canonical sorted-key JSON order
/// (normalizing `-0.0` to `0.0`), so byte equality matches structural
/// `Value::PartialEq` regardless of whether `serde_json/preserve_order` is active.
struct CanonicalValue<'a>(&'a Value);

impl serde::Serialize for CanonicalValue<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{SerializeMap, SerializeSeq};
        match self.0 {
            Value::Null => serializer.serialize_unit(),
            Value::Bool(b) => serializer.serialize_bool(*b),
            Value::Number(n) => {
                if n.is_f64() && n.as_f64() == Some(0.0) {
                    serializer.serialize_f64(0.0)
                } else {
                    n.serialize(serializer)
                }
            }
            Value::String(s) => serializer.serialize_str(s),
            Value::Array(items) => {
                let mut seq = serializer.serialize_seq(Some(items.len()))?;
                for item in items {
                    seq.serialize_element(&CanonicalValue(item))?;
                }
                seq.end()
            }
            Value::Object(map) => {
                let mut out = serializer.serialize_map(Some(map.len()))?;
                if map.len() > 1 && map_preserves_insertion_order() {
                    let mut entries: Vec<(&str, &Value)> =
                        map.iter().map(|(k, v)| (k.as_str(), v)).collect();
                    entries.sort_unstable_by_key(|(k, _)| *k);
                    for (k, v) in entries {
                        out.serialize_entry(k, &CanonicalValue(v))?;
                    }
                } else {
                    for (k, v) in map {
                        out.serialize_entry(k, &CanonicalValue(v))?;
                    }
                }
                out.end()
            }
        }
    }
}

/// Serializes all top-level fields of a request object except `"input"` in
/// canonical sorted-key JSON order.
struct CanonicalSettings<'a>(&'a serde_json::Map<String, Value>);

impl serde::Serialize for CanonicalSettings<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let len = self.0.len() - usize::from(self.0.contains_key("input"));
        let mut out = serializer.serialize_map(Some(len))?;
        if len > 1 && map_preserves_insertion_order() {
            let mut entries: Vec<(&str, &Value)> = self
                .0
                .iter()
                .filter(|(k, _)| k.as_str() != "input")
                .map(|(k, v)| (k.as_str(), v))
                .collect();
            entries.sort_unstable_by_key(|(k, _)| *k);
            for (k, v) in entries {
                out.serialize_entry(k, &CanonicalValue(v))?;
            }
        } else {
            for (k, v) in self.0 {
                if k != "input" {
                    out.serialize_entry(k, &CanonicalValue(v))?;
                }
            }
        }
        out.end()
    }
}

/// Contiguous zeroized buffer storing canonical JSON encodings of a sequence
/// of input items without retaining decoded `serde_json::Value` trees.
struct PackedItems {
    buf: Zeroizing<Vec<u8>>,
    ends: Vec<usize>,
}

impl PackedItems {
    fn encode(items: &[Value], limit: usize) -> Option<Self> {
        let ends_bytes = items.len().checked_mul(std::mem::size_of::<usize>())?;
        let byte_limit = limit.checked_sub(ends_bytes)?;
        let mut writer = BoundedZeroizingWriter {
            buf: Zeroizing::new(Vec::new()),
            limit: byte_limit,
            exceeded: false,
        };
        let mut ends = Vec::with_capacity(items.len());
        for item in items {
            serde_json::to_writer(&mut writer, &CanonicalValue(item)).ok()?;
            ends.push(writer.buf.len());
        }
        Some(Self {
            buf: writer.buf,
            ends,
        })
    }

    fn len(&self) -> usize {
        self.ends.len()
    }

    fn total_bytes(&self) -> Option<usize> {
        self.buf
            .len()
            .checked_add(self.ends.len().checked_mul(std::mem::size_of::<usize>())?)
    }

    fn iter(&self) -> impl Iterator<Item = &[u8]> {
        let mut start = 0usize;
        self.ends.iter().map(move |&end| {
            let slice = &self.buf[start..end];
            start = end;
            slice
        })
    }
}

// All fields are private to the leased connection: no new lock or persistent
// state. Retained checkpoint payloads live exclusively in compact Zeroizing
// byte buffers (scrubbed on every drop/unwind path), and raw_output is cleared
// immediately after terminal response validation.
struct Checkpoint {
    settings: Zeroizing<Vec<u8>>,
    request_input: PackedItems,
    response_id: String,
    raw_output: BTreeMap<u64, Zeroizing<Vec<u8>>>,
    replay_output: BTreeMap<u64, PackedItems>,
    bytes: usize,
    raw_output_bytes: usize,
    completed: bool,
}

impl Checkpoint {
    fn from_request(request: &Value, max_request_bytes: usize) -> Option<Self> {
        let obj = request.as_object()?;
        let input = obj.get("input")?.as_array()?;
        let mut settings_writer = BoundedZeroizingWriter {
            buf: Zeroizing::new(Vec::new()),
            limit: max_request_bytes,
            exceeded: false,
        };
        serde_json::to_writer(&mut settings_writer, &CanonicalSettings(obj)).ok()?;
        let remaining = max_request_bytes.checked_sub(settings_writer.buf.len())?;
        let request_input = PackedItems::encode(input, remaining)?;
        Some(Self {
            settings: settings_writer.buf,
            request_input,
            response_id: String::new(),
            raw_output: BTreeMap::new(),
            replay_output: BTreeMap::new(),
            bytes: 0,
            raw_output_bytes: 0,
            completed: false,
        })
    }

    fn suffix_offset(&self, current: &Value) -> Option<usize> {
        if !self.completed || self.response_id.is_empty() {
            return None;
        }
        let new = current.as_object()?;
        let input = new.get("input")?.as_array()?;
        let replay_count: usize = self.replay_output.values().map(PackedItems::len).sum();
        let prefix_len = self.request_input.len().checked_add(replay_count)?;
        if input.len() < prefix_len {
            return None;
        }

        let mut scratch = BoundedZeroizingWriter {
            buf: Zeroizing::new(Vec::new()),
            limit: self.settings.len(),
            exceeded: false,
        };
        serde_json::to_writer(&mut scratch, &CanonicalSettings(new)).ok()?;
        if scratch.buf.as_slice() != self.settings.as_slice() {
            return None;
        }

        let mut offset = 0usize;
        for expected in self
            .request_input
            .iter()
            .chain(self.replay_output.values().flat_map(PackedItems::iter))
        {
            scratch.buf.clear();
            scratch.exceeded = false;
            scratch.limit = expected.len();
            serde_json::to_writer(&mut scratch, &CanonicalValue(&input[offset])).ok()?;
            if scratch.buf.as_slice() != expected {
                return None;
            }
            offset += 1;
        }
        Some(offset)
    }

    #[cfg(test)]
    fn suffix<'a>(&self, current: &'a Value) -> Option<&'a [Value]> {
        let offset = self.suffix_offset(current)?;
        let input = current.get("input")?.as_array()?;
        Some(&input[offset..])
    }
}

impl Connection {
    pub(super) fn missing_previous(&self, decoder: &ResponsesSseDecoder) -> bool {
        // Successful-completion-only, single-flight reuse and unique response IDs
        // ensure this predecessor was never used by an earlier request. A delayed
        // rejection naming an older predecessor cannot authorize a replay here.
        self.previous_response_id.as_ref().is_some_and(|id| {
            decoder.previous_response_missing.as_ref() == Some(id) && !decoder.state.created
        })
    }

    pub(super) fn observe_event(
        &mut self,
        kind: &str,
        event: &Value,
        state: &ResponsesState,
        context: &ResponsesRequestContext,
    ) {
        let Some(checkpoint) = &mut self.checkpoint else {
            return;
        };
        let valid = (|| {
            match kind {
                "response.completed" => {
                    let response = event.get("response")?;
                    if response
                        .get("status")
                        .is_some_and(|status| status != "completed")
                    {
                        return None;
                    }
                    // Streamed output_item.done items are the indexed source of
                    // truth used by Finished and the checkpoint. Live WS completion
                    // envelopes can omit output or send output:[] despite those
                    // items. An empty terminal array must not erase them. Validate
                    // any nonempty terminal copy against the observed raw items.
                    if let Some(output) = response.get("output") {
                        let output = output.as_array()?;
                        if !output.is_empty() && output.len() != checkpoint.raw_output.len() {
                            return None;
                        }
                        let mut scratch = BoundedZeroizingWriter {
                            buf: Zeroizing::new(Vec::new()),
                            limit: context.config.limits.max_request_bytes,
                            exceeded: false,
                        };
                        for (item, observed) in output.iter().zip(checkpoint.raw_output.values()) {
                            scratch.buf.clear();
                            scratch.exceeded = false;
                            scratch.limit = observed.len();
                            serde_json::to_writer(&mut scratch, &CanonicalValue(item)).ok()?;
                            if scratch.buf.as_slice() != observed.as_slice() {
                                return None;
                            }
                        }
                    }
                    checkpoint.raw_output.clear();
                    checkpoint.bytes = checkpoint.bytes.saturating_sub(checkpoint.raw_output_bytes);
                    checkpoint.raw_output_bytes = 0;
                    checkpoint.completed = true;
                }
                "response.output_item.done" => {
                    if checkpoint.raw_output.len() >= context.config.limits.max_items {
                        return None;
                    }
                    let index = event.get("output_index")?.as_u64()?;
                    let raw_item = event.get("item")?;
                    // The same representation the next real transcript produces:
                    // status/annotations and readable reasoning summaries are not
                    // request continuation fields in this adapter.
                    let item = state.output.get(&index)?;
                    let replay_items = encode_item(
                        &context.config,
                        &context.session_id,
                        context.auth.binding(),
                        item,
                    )
                    .ok()?;
                    let replay_slice = &replay_items.0;
                    if replay_slice.is_empty() {
                        return None;
                    }
                    let remaining = context
                        .config
                        .limits
                        .max_request_bytes
                        .checked_sub(checkpoint.bytes)?;
                    let replay = PackedItems::encode(replay_slice, remaining)?;
                    let replay_cost = replay.total_bytes()?;
                    let mut raw_writer = BoundedZeroizingWriter {
                        buf: Zeroizing::new(Vec::new()),
                        limit: remaining - replay_cost,
                        exceeded: false,
                    };
                    serde_json::to_writer(&mut raw_writer, &CanonicalValue(raw_item)).ok()?;
                    let raw_cost = raw_writer.buf.len();
                    checkpoint.bytes = checkpoint
                        .bytes
                        .checked_add(replay_cost)?
                        .checked_add(raw_cost)?;
                    checkpoint.raw_output_bytes =
                        checkpoint.raw_output_bytes.checked_add(raw_cost)?;
                    checkpoint.raw_output.insert(index, raw_writer.buf);
                    checkpoint.replay_output.insert(index, replay);
                }
                _ => {}
            }
            Some(())
        })()
        .is_some();
        if !valid {
            self.checkpoint = None;
        }
    }

    pub(super) fn can_retry_rejection(&self) -> bool {
        // Wrapped errors have no reliable request correlation. On a reused
        // socket they may belong to a previous turn, even after a pending read.
        self.completed_ids.is_empty()
    }

    pub(super) async fn recv(&mut self) -> Result<Option<LiveChunk>, HttpError> {
        // Deliver the Ping first. Flush tungstenite's queued Pong under the next
        // read's fresh idle window, still subject to cancellation and deadlines.
        if self.pong_pending {
            self.stream
                .flush()
                .await
                .map_err(|_| HttpError::Body("WebSocket pong failed".into()))?;
            self.pong_pending = false;
        }
        // Return one frame per read. Include the two-byte control header in the
        // aggregate wire budget so even empty heartbeats consume space.
        match self.stream.next().await {
            Some(Ok(Message::Text(text))) => {
                if !self.completed_ids.is_empty() && check_stale_frame(&text, &self.completed_ids)?
                {
                    return Err(HttpError::Other(
                        "stale Responses WebSocket response".into(),
                    ));
                }
                Ok(Some(LiveChunk::Data(agentkit_http::Bytes::from(text))))
            }
            Some(Ok(Message::Ping(payload))) => {
                self.pong_pending = true;
                Ok(Some(LiveChunk::Heartbeat(payload.len() + 2)))
            }
            Some(Ok(Message::Pong(payload))) => Ok(Some(LiveChunk::Heartbeat(payload.len() + 2))),
            Some(Ok(Message::Close(Some(frame))))
                if !matches!(
                    frame.code,
                    CloseCode::Normal
                        | CloseCode::Away
                        | CloseCode::Error
                        | CloseCode::Restart
                        | CloseCode::Again
                ) =>
            {
                Err(HttpError::Other("WebSocket request rejected".into()))
            }
            Some(Ok(Message::Close(_))) | None => Ok(None),
            Some(Err(
                WsError::Io(_)
                | WsError::ConnectionClosed
                | WsError::AlreadyClosed
                | WsError::Protocol(ProtocolError::ResetWithoutClosingHandshake),
            )) => Err(HttpError::Body("WebSocket disconnected".into())),
            Some(Err(WsError::Capacity(_))) => Ok(Some(LiveChunk::Oversized)),
            _ => Err(HttpError::Other(
                "invalid or failed Responses WebSocket message".into(),
            )),
        }
    }
}

pub(super) async fn send(
    context: &mut ResponsesRequestContext,
    headers: HeaderMap,
    http_cause: &mut Option<RetryCause>,
) -> Result<Option<LiveAttempt>, OpenFailure> {
    // Encode the complete credential-bound transcript first. The connection-local
    // checkpoint is only an optimization, never an alternative source of history.
    let mut value = ZeroizingValue(
        serde_json::from_slice(&context.body)
            .map_err(|_| local_failure("invalid encoded Responses request"))?,
    );
    let fields = value
        .0
        .as_object_mut()
        .ok_or_else(|| local_failure("invalid Responses request object"))?;
    fields.remove("stream");
    fields.remove("background");
    fields.insert("type".into(), json!("response.create"));
    let previous = context
        .websocket
        .as_mut()
        .expect("WebSocket lease")
        .connection
        .take();
    let previous = previous.and_then(|mut connection| {
        // Polling mutates the framed reader, so Option::filter cannot be used.
        // Unsolicited data/close/error at a boundary forces a fresh connection.
        let clean = connection.stream.next().now_or_never().is_none();
        clean.then_some(connection)
    });
    let mut connection = if let Some(connection) = previous.filter(|connection| {
        connection.auth_headers == *context.auth.headers()
            && connection.binding.as_deref() == context.auth.binding()
    }) {
        context.tracker.accounting.attempts = context.tracker.accounting.attempts.saturating_add(1);
        connection
    } else {
        let Some(connection) = connect(context, headers, http_cause).await? else {
            return Ok(None);
        };
        connection
    };
    connection.previous_response_id = None;
    let suffix_offset = if let Some(checkpoint) = connection.checkpoint.take()
        && let Some(offset) = checkpoint.suffix_offset(&value.0)
    {
        connection.previous_response_id = Some(checkpoint.response_id);
        Some(offset)
    } else {
        None
    };
    let request = serialize_request(
        context,
        value.0.as_object().expect("validated object above"),
        suffix_offset,
        connection.previous_response_id.as_deref(),
    )?;
    connection.checkpoint =
        Checkpoint::from_request(&value.0, context.config.limits.max_request_bytes);
    drop(value);
    let request_text = std::str::from_utf8(&request)
        .map_err(|_| local_failure("could not serialize WebSocket request"))?;
    // Once send is polled, delivery is ambiguous. The caller checks replay policy.
    context.websocket_sent = true;
    run_bounded_http(
        async {
            *http_cause = None;
            connection
                .stream
                .send(Message::Text(request_text.into()))
                .await
                .map_err(|_| HttpError::Other("WebSocket request send failed".into()))
        },
        Some(HANDSHAKE_TIMEOUT),
        context.deadline.as_ref(),
        "WebSocket send",
    )
    .await
    .map_err(|e| nonretryable(http_loop_error(e)))?;
    Ok(Some(LiveAttempt::new(
        LiveBody::WebSocket(connection),
        TruncatedStreamDetector::from_headers(&HeaderMap::new()),
        ResponsesSseDecoder::with_policy(
            &context.config.model,
            &context.session_id,
            context.config.profile,
            context.config.request_policy.include_encrypted_reasoning,
            context.auth.binding(),
            context.turn_state.clone(),
            context.config.limits,
        ),
    )))
}

struct WsRequestEnvelope<'a> {
    fields: &'a serde_json::Map<String, Value>,
    suffix_input: Option<&'a [Value]>,
    previous_response_id: Option<&'a str>,
    turn_state: Option<&'a str>,
}

impl serde::Serialize for WsRequestEnvelope<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;

        struct TurnStateMeta<'a>(&'a str);
        impl serde::Serialize for TurnStateMeta<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry(X_CODEX_TURN_STATE, self.0)?;
                map.end()
            }
        }

        let mut map = serializer.serialize_map(None)?;
        for (key, value) in self.fields {
            if key == "input"
                && let Some(suffix) = self.suffix_input
            {
                map.serialize_entry("input", suffix)?;
                continue;
            }
            if key == "previous_response_id" && self.previous_response_id.is_some() {
                continue;
            }
            if key == "client_metadata" && self.turn_state.is_some() {
                continue;
            }
            map.serialize_entry(key, value)?;
        }
        if let Some(previous_response_id) = self.previous_response_id {
            map.serialize_entry("previous_response_id", previous_response_id)?;
        }
        if let Some(turn_state) = self.turn_state {
            map.serialize_entry("client_metadata", &TurnStateMeta(turn_state))?;
        }
        map.end()
    }
}

/// Adds per-message fields that are excluded from checkpoint comparison.
fn serialize_request(
    context: &ResponsesRequestContext,
    fields: &serde_json::Map<String, Value>,
    suffix_offset: Option<usize>,
    previous_response_id: Option<&str>,
) -> Result<Zeroizing<Vec<u8>>, AttemptFailure> {
    let turn_state = if context.config.profile == OpenAIResponsesProfile::ChatGptPrivate {
        context
            .turn_state
            .lock()
            .map_err(|_| local_failure("turn-state lock poisoned"))?
            .as_ref()
            .and_then(|state| state.to_str().ok())
            .map(str::to_owned)
    } else {
        None
    };
    let suffix_input = suffix_offset.and_then(|offset| {
        fields
            .get("input")
            .and_then(Value::as_array)
            .and_then(|input| input.get(offset..))
    });
    let envelope = WsRequestEnvelope {
        fields,
        suffix_input,
        previous_response_id,
        turn_state: turn_state.as_deref(),
    };
    let mut writer = BoundedZeroizingWriter {
        buf: Zeroizing::new(Vec::new()),
        limit: context.config.limits.max_request_bytes,
        exceeded: false,
    };
    match serde_json::to_writer(&mut writer, &envelope) {
        Ok(()) => Ok(writer.buf),
        Err(_) if writer.exceeded => Err(local_failure(
            "Responses WebSocket request exceeds byte limit",
        )),
        Err(_) => Err(local_failure("could not serialize WebSocket request")),
    }
}

#[derive(PartialEq, Eq)]
struct ProxyEnvSnapshot([Option<std::ffi::OsString>; 9]);

impl ProxyEnvSnapshot {
    fn current() -> Self {
        const KEYS: [&str; 9] = [
            "HTTP_PROXY",
            "http_proxy",
            "HTTPS_PROXY",
            "https_proxy",
            "ALL_PROXY",
            "all_proxy",
            "NO_PROXY",
            "no_proxy",
            "REQUEST_METHOD",
        ];
        Self(KEYS.map(std::env::var_os))
    }
}

pub(super) struct CachedUpgradeClient {
    proxy_env: Option<ProxyEnvSnapshot>,
    client: reqwest::Client,
}

fn websocket_upgrade_client(
    slot: &Mutex<Option<CachedUpgradeClient>>,
    no_proxy: bool,
) -> Result<reqwest::Client, AttemptFailure> {
    let proxy_env = (!no_proxy).then(ProxyEnvSnapshot::current);
    {
        let guard = slot
            .lock()
            .map_err(|_| local_failure("WebSocket client lock poisoned"))?;
        if let Some(cached) = guard.as_ref()
            && cached.proxy_env == proxy_env
        {
            return Ok(cached.client.clone());
        }
    }
    let builder = reqwest::Client::builder()
        .http1_only()
        .pool_max_idle_per_host(0)
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .connect_timeout(HANDSHAKE_TIMEOUT)
        .timeout(HANDSHAKE_TIMEOUT);
    let builder = if no_proxy {
        builder.no_proxy()
    } else {
        builder
    };
    let client = builder
        .build()
        .map_err(|_| local_failure("could not build WebSocket upgrade client"))?;
    let mut guard = slot
        .lock()
        .map_err(|_| local_failure("WebSocket client lock poisoned"))?;
    *guard = Some(CachedUpgradeClient {
        proxy_env,
        client: client.clone(),
    });
    Ok(client)
}

async fn connect(
    context: &mut ResponsesRequestContext,
    mut headers: HeaderMap,
    http_cause: &mut Option<RetryCause>,
) -> Result<Option<Box<Connection>>, OpenFailure> {
    headers.remove("idempotency-key"); // WebSocket response.create has no idempotency contract.
    headers.remove("accept");
    headers.remove("content-type");
    headers.insert(
        "openai-beta",
        HeaderValue::from_static("responses_websockets=2026-02-06"),
    );
    let key = generate_key();
    headers.insert("connection", HeaderValue::from_static("Upgrade"));
    headers.insert("upgrade", HeaderValue::from_static("websocket"));
    headers.insert("sec-websocket-version", HeaderValue::from_static("13"));
    headers.insert(
        "sec-websocket-key",
        HeaderValue::from_str(&key).map_err(|_| local_failure("invalid WebSocket nonce"))?,
    );
    let client =
        websocket_upgrade_client(&context.websocket_client, context.config.websocket_no_proxy)?;
    deadline_remaining(context.deadline.as_ref())
        .map_err(|error| nonretryable(http_loop_error(error)))?;
    *http_cause = None;
    context.tracker.accounting.attempts = context.tracker.accounting.attempts.saturating_add(1);
    // HTTP/1 upgrade on https uses reqwest's existing rustls trust/proxy stack;
    // it is the same wire operation as connecting to the corresponding wss URL.
    let response = client
        .get(&context.config.endpoint)
        .headers(headers)
        .send()
        .await
        .map_err(|error| transport_failure(HttpError::request(error)))?;
    let status = response.status();
    if status != StatusCode::SWITCHING_PROTOCOLS {
        let cause =
            RetryCause::HttpRejection(HttpRejection::from_headers(status, response.headers()));
        *http_cause = Some(cause.clone());
        if status == StatusCode::UPGRADE_REQUIRED
            && context.config.transport == OpenAIResponsesTransport::Auto
        {
            context
                .websocket
                .as_mut()
                .expect("WebSocket lease")
                .fallback()?;
            context.observe_retry(Duration::ZERO, cause);
            return Ok(None);
        }
        let headers = retry::rejection_headers(context, status, response.headers());
        let body = response
            .bytes_stream()
            .map(|chunk| chunk.map_err(HttpError::body));
        return Err(OpenFailure::Rejected {
            status,
            headers,
            body: Box::pin(body),
        });
    }
    validate_handshake(response.headers(), &key)?;
    if context.config.profile == OpenAIResponsesProfile::ChatGptPrivate
        && let Some(captured) = validated_turn_state_header(response.headers())?
    {
        *context
            .turn_state
            .lock()
            .map_err(|_| local_failure("turn-state lock poisoned"))? = Some(captured);
    }
    let socket = response
        .upgrade()
        .await
        .map_err(|_| protocol_failure("WebSocket upgrade failed"))?;
    let limit = context.config.limits.max_attempt_bytes;
    let config = WebSocketConfig::default()
        .max_message_size(Some(limit))
        .max_frame_size(Some(limit))
        .write_buffer_size(0);
    Ok(Some(Box::new(Connection {
        stream: WebSocketStream::from_raw_socket(socket, Role::Client, Some(config)).await,
        pong_pending: false,
        auth_headers: context.auth.headers().clone(),
        binding: context.auth.binding().map(str::to_owned),
        completed_ids: BTreeSet::new(),
        checkpoint: None,
        previous_response_id: None,
    })))
}

fn validate_handshake(headers: &HeaderMap, key: &str) -> Result<(), AttemptFailure> {
    let has_token = |name: &str, token: &str| {
        headers
            .get_all(name)
            .iter()
            .filter_map(|v| v.to_str().ok())
            .flat_map(|v| v.split(','))
            .any(|v| v.trim().eq_ignore_ascii_case(token))
    };
    let accepts: Vec<_> = headers.get_all("sec-websocket-accept").iter().collect();
    if !has_token("connection", "upgrade")
        || !has_token("upgrade", "websocket")
        || accepts.len() != 1
        || accepts[0].as_bytes() != derive_accept_key(key.as_bytes()).as_bytes()
        || headers.contains_key("sec-websocket-extensions")
        || headers.contains_key("sec-websocket-protocol")
    {
        return Err(protocol_failure("invalid Responses WebSocket handshake"));
    }
    Ok(())
}

#[derive(Default)]
enum StaleIdField<'a> {
    #[default]
    Missing,
    Null,
    Value(BorrowedStr<'a>),
}

impl<'de: 'a, 'a> Deserialize<'de> for StaleIdField<'a> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match Option::<BorrowedStr<'de>>::deserialize(deserializer)? {
            Some(v) => Ok(StaleIdField::Value(v)),
            None => Ok(StaleIdField::Null),
        }
    }
}

struct StaleResponseId<'a> {
    id: StaleIdField<'a>,
}

impl<'de: 'a, 'a> Deserialize<'de> for StaleResponseId<'a> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = StaleResponseId<'de>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a response object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut id = StaleIdField::Missing;
                while let Some(key) = map.next_key::<BorrowedStr<'de>>()? {
                    match key.as_str() {
                        "id" => id = map.next_value()?,
                        _ => {
                            map.next_value::<ValidJson>()?;
                        }
                    }
                }
                Ok(StaleResponseId { id })
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

struct StaleCheck<'a> {
    response_id: Option<BorrowedStr<'a>>,
    response: Option<StaleResponseId<'a>>,
}

impl<'de: 'a, 'a> Deserialize<'de> for StaleCheck<'a> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = StaleCheck<'de>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a WebSocket event object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut response_id = None;
                let mut response = None;
                while let Some(key) = map.next_key::<BorrowedStr<'de>>()? {
                    match key.as_str() {
                        "response_id" => response_id = map.next_value()?,
                        "response" => response = map.next_value()?,
                        _ => {
                            map.next_value::<ValidJson>()?;
                        }
                    }
                }
                Ok(StaleCheck {
                    response_id,
                    response,
                })
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

fn check_stale_frame(text: &str, completed_ids: &BTreeSet<String>) -> Result<bool, HttpError> {
    match serde_json::from_str::<StaleCheck<'_>>(text) {
        Ok(check) => {
            // Preserve exact `/response/id` precedence: explicit `null` shadows `response_id`.
            let candidate = match check.response.map(|r| r.id) {
                Some(StaleIdField::Value(id)) => Some(id),
                Some(StaleIdField::Null) => None,
                Some(StaleIdField::Missing) | None => check.response_id,
            };
            Ok(candidate.is_some_and(|id| completed_ids.contains(id.as_str())))
        }
        Err(_) => {
            let mut value: Value = serde_json::from_str(text)
                .map_err(|_| HttpError::Other("invalid WebSocket JSON".into()))?;
            let stale = value
                .pointer("/response/id")
                .or_else(|| value.get("response_id"))
                .and_then(Value::as_str)
                .is_some_and(|id| completed_ids.contains(id));
            zeroize_encrypted_content(&mut value);
            Ok(stale)
        }
    }
}

#[cfg(test)]
mod tests;
