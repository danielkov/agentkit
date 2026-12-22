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
            .map_err(|_| protocol_failure("WebSocket session lock poisoned"))?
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

fn serialized_len_within(value: &Value, limit: usize) -> Option<usize> {
    let mut counter = BoundedCountingWriter { bytes: 0, limit };
    serde_json::to_writer(&mut counter, value).ok()?;
    Some(counter.bytes)
}

fn retained_value_bytes_within(root: &Value, limit: usize) -> Option<usize> {
    const VALUE_NODE: usize = std::mem::size_of::<Value>();
    const MAP_ENTRY: usize = std::mem::size_of::<(String, Value)>();
    let mut total = VALUE_NODE;
    if total > limit {
        return None;
    }
    let mut stack = vec![root];
    while let Some(value) = stack.pop() {
        match value {
            Value::Null | Value::Bool(_) | Value::Number(_) => {}
            Value::String(text) => {
                total = total.checked_add(text.capacity())?;
            }
            Value::Array(items) => {
                let alloc = items.capacity().checked_mul(VALUE_NODE)?;
                total = total.checked_add(alloc)?;
                stack.extend(items.iter());
            }
            Value::Object(map) => {
                let entries = map.len().checked_mul(MAP_ENTRY)?;
                total = total.checked_add(entries)?;
                for (key, val) in map {
                    total = total.checked_add(key.capacity())?;
                    if total > limit {
                        return None;
                    }
                    stack.push(val);
                }
            }
        }
        if total > limit {
            return None;
        }
    }
    Some(total)
}

fn checkpoint_value_cost_within(value: &Value, limit: usize) -> Option<usize> {
    let retained = retained_value_bytes_within(value, limit)?;
    let serialized = serialized_len_within(value, limit)?;
    Some(retained.max(serialized))
}

// All fields are private to the leased connection: no new lock or persistent
// state. ZeroizingValue scrubs all retained strings and keys on every drop path,
// and raw_output holds compact zeroized JSON bytes only until terminal validation.
struct Checkpoint {
    request: ZeroizingValue,
    response_id: String,
    raw_output: BTreeMap<u64, Zeroizing<Vec<u8>>>,
    replay_output: BTreeMap<u64, ZeroizingValue>,
    bytes: usize,
    raw_output_bytes: usize,
    completed: bool,
}

impl Checkpoint {
    fn suffix_offset(&self, current: &Value) -> Option<usize> {
        if !self.completed || self.response_id.is_empty() {
            return None;
        }
        let old = self.request.0.as_object()?;
        let new = current.as_object()?;
        if old.len() != new.len()
            || old
                .iter()
                .any(|(key, value)| key != "input" && new.get(key) != Some(value))
        {
            return None;
        }
        let old_input = old.get("input")?.as_array()?;
        let input = new.get("input")?.as_array()?;
        if !input.starts_with(old_input) {
            return None;
        }
        let mut offset = old_input.len();
        for encoded in self.replay_output.values() {
            let items = encoded.0.as_array()?;
            let end = offset + items.len();
            if input.get(offset..end) != Some(items.as_slice()) {
                return None;
            }
            offset = end;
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
                            serde_json::to_writer(&mut scratch, item).ok()?;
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
                    let replay = ZeroizingValue(Value::Array(
                        encode_item(
                            &context.config,
                            &context.session_id,
                            context.auth.binding(),
                            item,
                        )
                        .ok()?,
                    ));
                    if replay.0.as_array().is_none_or(Vec::is_empty) {
                        return None;
                    }
                    let remaining = context
                        .config
                        .limits
                        .max_request_bytes
                        .checked_sub(checkpoint.bytes)?;
                    let replay_cost = checkpoint_value_cost_within(&replay.0, remaining)?;
                    let mut raw_writer = BoundedZeroizingWriter {
                        buf: Zeroizing::new(Vec::new()),
                        limit: remaining - replay_cost,
                        exceeded: false,
                    };
                    serde_json::to_writer(&mut raw_writer, raw_item).ok()?;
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

    pub(super) async fn recv(&mut self) -> Result<Option<agentkit_http::Bytes>, HttpError> {
        // Bound control traffic as well as data, including peers that only ping.
        for _ in 0..128 {
            match self.stream.next().await {
                Some(Ok(Message::Text(text))) => {
                    if !self.completed_ids.is_empty()
                        && check_stale_frame(&text, &self.completed_ids)?
                    {
                        return Err(HttpError::Other(
                            "stale Responses WebSocket response".into(),
                        ));
                    }
                    return Ok(Some(agentkit_http::Bytes::from(text)));
                }
                Some(Ok(Message::Ping(_))) => self
                    .stream
                    .flush()
                    .await
                    .map_err(|_| HttpError::Body("WebSocket pong failed".into()))?,
                Some(Ok(Message::Pong(_))) => {}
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
                    return Err(HttpError::Other("WebSocket request rejected".into()));
                }
                Some(Ok(Message::Close(_))) | None => return Ok(None),
                Some(Err(
                    WsError::Io(_)
                    | WsError::ConnectionClosed
                    | WsError::AlreadyClosed
                    | WsError::Protocol(ProtocolError::ResetWithoutClosingHandshake),
                )) => {
                    return Err(HttpError::Body("WebSocket disconnected".into()));
                }
                _ => {
                    return Err(HttpError::Other(
                        "invalid or failed Responses WebSocket message".into(),
                    ));
                }
            }
        }
        Err(HttpError::Other(
            "excessive WebSocket control frames".into(),
        ))
    }
}

pub(super) async fn send(
    context: &mut ResponsesRequestContext,
    headers: HeaderMap,
) -> Result<Option<LiveAttempt>, OpenFailure> {
    // Encode the complete credential-bound transcript first. The connection-local
    // checkpoint is only an optimization, never an alternative source of history.
    let mut value = ZeroizingValue(
        serde_json::from_slice(&context.body)
            .map_err(|_| protocol_failure("invalid encoded Responses request"))?,
    );
    let fields = value
        .0
        .as_object_mut()
        .ok_or_else(|| protocol_failure("invalid Responses request object"))?;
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
        let Some(connection) = connect(context, headers).await? else {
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
    let max_request_bytes = context.config.limits.max_request_bytes;
    connection.checkpoint = retained_value_bytes_within(&value.0, max_request_bytes)
        .map(|retained| retained.max(context.body.len()))
        .filter(|&bytes| bytes <= max_request_bytes)
        .map(|bytes| Checkpoint {
            request: value,
            response_id: String::new(),
            raw_output: BTreeMap::new(),
            replay_output: BTreeMap::new(),
            bytes,
            raw_output_bytes: 0,
            completed: false,
        });
    let request_text = std::str::from_utf8(&request)
        .map_err(|_| protocol_failure("could not serialize WebSocket request"))?;
    // Once send is polled, delivery is ambiguous. The caller checks replay policy.
    context.websocket_sent = true;
    run_bounded_http(
        async {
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
            .map_err(|_| protocol_failure("turn-state lock poisoned"))?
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
        Err(_) if writer.exceeded => Err(protocol_failure(
            "Responses WebSocket request exceeds byte limit",
        )),
        Err(_) => Err(protocol_failure("could not serialize WebSocket request")),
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
            .map_err(|_| protocol_failure("WebSocket client lock poisoned"))?;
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
        .map_err(|_| protocol_failure("could not build WebSocket upgrade client"))?;
    let mut guard = slot
        .lock()
        .map_err(|_| protocol_failure("WebSocket client lock poisoned"))?;
    *guard = Some(CachedUpgradeClient {
        proxy_env,
        client: client.clone(),
    });
    Ok(client)
}

async fn connect(
    context: &mut ResponsesRequestContext,
    mut headers: HeaderMap,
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
        HeaderValue::from_str(&key).map_err(|_| protocol_failure("invalid WebSocket nonce"))?,
    );
    let client =
        websocket_upgrade_client(&context.websocket_client, context.config.websocket_no_proxy)?;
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
    if status == StatusCode::UPGRADE_REQUIRED
        && context.config.transport == OpenAIResponsesTransport::Auto
    {
        context
            .websocket
            .as_mut()
            .expect("WebSocket lease")
            .fallback()?;
        return Ok(None);
    }
    if status != StatusCode::SWITCHING_PROTOCOLS {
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
            .map_err(|_| protocol_failure("turn-state lock poisoned"))? = Some(captured);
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
