//! Loopback-only transport tests; no live inference.
use super::*;
use agentkit_core::{SessionId, TurnId};
use agentkit_loop::PromptCacheRequest;
use async_trait::async_trait;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use tokio_tungstenite::tungstenite::{self, WebSocket};

// Same text/tool/reasoning/usage events as the HTTP decoder tests. Live WS
// completion envelopes can contain output:[] even after output_item.done; the
// streamed items, not this empty terminal field, supply the real transcript.
const SUCCESS: &str = r#"event: response.created
data: {"type":"response.created","sequence_number":1,"response":{"id":"resp-1","model":"gpt-test"}}

event: response.output_item.added
data: {"type":"response.output_item.added","sequence_number":2,"output_index":0,"item":{"id":"msg-1","type":"message"}}

event: response.content_part.added
data: {"type":"response.content_part.added","sequence_number":3,"item_id":"msg-1","output_index":0,"content_index":0,"part":{"type":"output_text"}}

event: response.output_text.delta
data: {"type":"response.output_text.delta","sequence_number":4,"item_id":"msg-1","output_index":0,"content_index":0,"delta":"hello"}

event: response.output_text.done
data: {"type":"response.output_text.done","sequence_number":5,"item_id":"msg-1","output_index":0,"content_index":0,"text":"hello"}

event: response.content_part.done
data: {"type":"response.content_part.done","sequence_number":6,"item_id":"msg-1","output_index":0,"content_index":0,"part":{"type":"output_text","text":"hello"}}

event: response.output_item.done
data: {"type":"response.output_item.done","sequence_number":7,"output_index":0,"item":{"id":"msg-1","type":"message","role":"assistant","content":[{"type":"output_text","text":"hello"}]}}

event: response.output_item.added
data: {"type":"response.output_item.added","sequence_number":8,"output_index":1,"item":{"id":"reason-1","type":"reasoning"}}

event: response.reasoning_summary_part.added
data: {"type":"response.reasoning_summary_part.added","sequence_number":9,"item_id":"reason-1","output_index":1,"summary_index":0,"part":{"type":"summary_text"}}

event: response.reasoning_summary_text.delta
data: {"type":"response.reasoning_summary_text.delta","sequence_number":10,"item_id":"reason-1","output_index":1,"summary_index":0,"delta":"brief"}

event: response.reasoning_summary_text.done
data: {"type":"response.reasoning_summary_text.done","sequence_number":11,"item_id":"reason-1","output_index":1,"summary_index":0,"text":"brief"}

event: response.reasoning_summary_part.done
data: {"type":"response.reasoning_summary_part.done","sequence_number":12,"item_id":"reason-1","output_index":1,"summary_index":0,"part":{"type":"summary_text","text":"brief"}}

event: response.output_item.done
data: {"type":"response.output_item.done","sequence_number":13,"output_index":1,"item":{"id":"reason-1","type":"reasoning","summary":[{"type":"summary_text","text":"brief"}],"encrypted_content":"opaque"}}

event: response.output_item.added
data: {"type":"response.output_item.added","sequence_number":14,"output_index":2,"item":{"id":"call-item","type":"function_call"}}

event: response.function_call_arguments.delta
data: {"type":"response.function_call_arguments.delta","sequence_number":15,"item_id":"call-item","output_index":2,"delta":"{\"q\":1}"}

event: response.function_call_arguments.done
data: {"type":"response.function_call_arguments.done","sequence_number":16,"item_id":"call-item","output_index":2,"arguments":"{\"q\":1}"}

event: response.output_item.done
data: {"type":"response.output_item.done","sequence_number":17,"output_index":2,"item":{"id":"call-item","type":"function_call","call_id":"call-1","name":"lookup","arguments":"{\"q\":1}"}}

event: response.completed
data: {"type":"response.completed","sequence_number":18,"response":{"id":"resp-1","model":"gpt-test","output":[],"usage":{"input_tokens":3,"output_tokens":5,"output_tokens_details":{"reasoning_tokens":2}}}}

"#;

const WAIT: Duration = Duration::from_secs(5);
type Socket = WebSocket<TcpStream>;

fn server<F>(run: F) -> (String, thread::JoinHandle<()>)
where
    F: FnOnce(TcpListener) + Send + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}/v1/responses", listener.local_addr().unwrap());
    listener.set_nonblocking(true).unwrap();
    (endpoint, thread::spawn(move || run(listener)))
}
fn accept(listener: &TcpListener) -> TcpStream {
    let start = Instant::now();
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false).unwrap();
                stream.set_read_timeout(Some(WAIT)).unwrap();
                stream.set_write_timeout(Some(WAIT)).unwrap();
                return stream;
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                assert!(start.elapsed() < WAIT, "missing expected connection");
                thread::sleep(Duration::from_millis(2));
            }
            Err(e) => panic!("accept: {e}"),
        }
    }
}
fn socket(listener: &TcpListener) -> Socket {
    tungstenite::accept(accept(listener)).unwrap()
}
fn receive(ws: &mut Socket) -> Value {
    let value = receive_continuation(ws);
    assert!(value.get("previous_response_id").is_none());
    value
}
fn receive_continuation(ws: &mut Socket) -> Value {
    let message = ws.read().unwrap();
    let value: Value = serde_json::from_str(message.to_text().unwrap()).unwrap();
    assert_eq!(value["type"], "response.create");
    assert!(
        value.get("stream").is_none(),
        "HTTP stream field on WS wire"
    );
    assert!(
        value.get("background").is_none(),
        "HTTP background field on WS wire"
    );
    assert!(value.get("model").is_some_and(Value::is_string));
    assert!(value.get("input").is_some_and(Value::is_array));
    value
}
fn success(ws: &mut Socket) {
    success_id(ws, "resp-1");
}
fn success_id(ws: &mut Socket, id: &str) {
    for line in SUCCESS
        .replace("resp-1", id)
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
    {
        ws.send(Message::Text(line.into())).unwrap();
    }
}
// Read one request without over-reading into the next. Close each HTTP response.
fn http(listener: &TcpListener, status: &str, body: &str) -> (String, Value) {
    let mut stream = accept(listener);
    let mut raw = Vec::new();
    while !raw.ends_with(b"\r\n\r\n") {
        let mut byte = [0];
        stream.read_exact(&mut byte).unwrap();
        raw.push(byte[0]);
        assert!(raw.len() < 64 * 1024);
    }
    let headers = String::from_utf8(raw).unwrap();
    let length = headers
        .lines()
        .find_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().unwrap())
        })
        .unwrap_or(0);
    let mut request = vec![0; length];
    stream.read_exact(&mut request).unwrap();
    write!(stream, "HTTP/1.1 {status}\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
    (
        headers,
        serde_json::from_slice(&request).unwrap_or(Value::Null),
    )
}
fn config(endpoint: &str, transport: OpenAIResponsesTransport) -> OpenAIResponsesConfig {
    OpenAIResponsesConfig::new("loopback-test", "gpt-test")
        .with_endpoint(endpoint)
        .with_transport(transport)
        .with_resilience(ResilienceConfig {
            max_retries: 0,
            retry_budget: WAIT,
            attempt_timeout: Some(Duration::from_secs(2)),
            stream_idle_timeout: Some(Duration::from_secs(2)),
            initial_backoff: Duration::ZERO,
            max_backoff: Duration::ZERO,
        })
}
fn request() -> TurnRequest {
    TurnRequest {
        session_id: SessionId::new("session"),
        turn_id: TurnId::new("turn"),
        transcript: vec![Arc::new(Item::text(ItemKind::User, "hello"))],
        available_tools: Arc::from([]),
        cache: None,
        metadata: MetadataMap::new(),
    }
}
async fn drain(turn: &mut OpenAIResponsesTurn) -> Result<Vec<ModelTurnEvent>, LoopError> {
    tokio::time::timeout(WAIT, async {
        let mut events = vec![];
        while let Some(event) = turn.next_event(None).await? {
            events.push(event);
        }
        Ok(events)
    })
    .await
    .expect("turn hung")
}
fn finished(events: &[ModelTurnEvent]) {
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ModelTurnEvent::Finished(_)))
            .count(),
        1
    );
    assert!(events.iter().any(|event| matches!(event,
        ModelTurnEvent::Delta(Delta::AppendText {chunk, ..}) if chunk == "hello")));
}
#[tokio::test]
async fn reuses_completed_socket_releases_claim_and_isolates_sessions() {
    let (endpoint, peer) = server(|listener| {
        let mut first = socket(&listener);
        let one = receive(&mut first);
        success(&mut first);
        let two = receive(&mut first);
        assert_eq!(one["input"], two["input"]);
        success_id(&mut first, "resp-2");
        let mut second = socket(&listener);
        receive(&mut second);
        success(&mut second);
    });
    let adapter =
        OpenAIResponsesAdapter::new(config(&endpoint, OpenAIResponsesTransport::WebSocket))
            .unwrap();
    let mut session = adapter
        .start_session(SessionConfig::new("session"))
        .await
        .unwrap();
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    assert!(session.begin_turn(request(), None).await.is_err());
    finished(&drain(&mut turn).await.unwrap());
    // Finished, not Drop, releases the claim: keep the completed turn alive.
    let mut next = session.begin_turn(request(), None).await.unwrap();
    finished(&drain(&mut next).await.unwrap());
    let mut other = adapter
        .start_session(SessionConfig::new("other"))
        .await
        .unwrap();
    let mut third = other.begin_turn(request(), None).await.unwrap();
    finished(&drain(&mut third).await.unwrap());
    peer.join().unwrap();
}
#[tokio::test]
async fn http_and_websocket_have_identical_text_tool_reasoning_usage_events() {
    let (endpoint, peer) = server(|listener| {
        let mut ws = socket(&listener);
        let ws_request = receive(&mut ws);
        success(&mut ws);
        let (headers, http_request) = http(&listener, "200 OK", SUCCESS);
        assert!(headers.starts_with("POST /v1/responses"));
        assert_eq!(http_request["stream"], true);
        assert!(http_request.get("type").is_none());
        // Compare semantic request fields, not transport-specific wire envelopes.
        for (key, value) in http_request.as_object().unwrap() {
            if key != "stream" && key != "background" {
                assert_eq!(ws_request.get(key), Some(value), "field {key}");
            }
        }
        for key in ws_request.as_object().unwrap().keys() {
            assert!(key == "type" || http_request.get(key).is_some());
        }
    });
    let mut outputs = vec![];
    let base = config(&endpoint, OpenAIResponsesTransport::WebSocket);
    for transport in [
        OpenAIResponsesTransport::WebSocket,
        OpenAIResponsesTransport::Http,
    ] {
        let mut session = socket_session(base.clone().with_transport(transport)).await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        let events = drain(&mut turn).await.unwrap();
        finished(&events);
        outputs.push(format!("{events:?}"));
    }
    assert_eq!(outputs[0], outputs[1]);
    peer.join().unwrap();
}
#[tokio::test]
async fn auto_reports_rejected_upgrade_and_any_rejected_fallback_post() {
    for fallback in [false, true] {
        let (endpoint, peer) = server(move |listener| {
            let status = if fallback {
                "426 Upgrade Required\r\nx-request-id: req_upgrade"
            } else {
                "403 Forbidden\r\nx-request-id: req_upgrade"
            };
            let (headers, _) = http(&listener, status, "");
            assert!(headers.starts_with("GET /v1/responses"));
            if fallback {
                let (headers, _) = http(&listener, "403 Forbidden\r\nx-request-id: req_post", "");
                assert!(headers.starts_with("POST /v1/responses"));
            }
        });
        let mut session = socket_session(config(&endpoint, OpenAIResponsesTransport::Auto)).await;
        let observations = Arc::new(Mutex::new(Vec::new()));
        let captured = observations.clone();
        session.client = session.client.clone().with_retry_observer(move |event| {
            captured.lock().unwrap().push(event);
        });
        assert!(session.begin_turn(request(), None).await.is_err());
        peer.join().unwrap();
        let observations = observations.lock().unwrap();
        assert_eq!(observations.len(), if fallback { 2 } else { 1 });
        if fallback {
            assert_eq!(observations[0].retry_number, Some(0));
            assert_eq!(observations[0].delay, Some(Duration::ZERO));
            let RetryCause::HttpRejection(rejection) = &observations[0].cause else {
                panic!("expected fallback rejection")
            };
            assert_eq!(rejection.status, StatusCode::UPGRADE_REQUIRED);
            assert_eq!(
                rejection.provider_request_id.as_deref(),
                Some("req_upgrade")
            );
        }
        let terminal = observations.last().unwrap();
        assert_eq!(terminal.retry_number, None);
        let RetryCause::HttpRejection(rejection) = &terminal.cause else {
            panic!("expected rejection")
        };
        assert_eq!(rejection.status, StatusCode::FORBIDDEN);
        assert_eq!(
            rejection.provider_request_id.as_deref(),
            Some(if fallback { "req_post" } else { "req_upgrade" })
        );
    }
}

#[tokio::test]
async fn auto_426_fallback_is_sticky_but_explicit_websocket_fails() {
    let (endpoint, peer) = server(|listener| {
        let (headers, _) = http(&listener, "426 Upgrade Required", "");
        assert!(headers.starts_with("GET /v1/responses"));
        for _ in 0..2 {
            let (headers, _) = http(&listener, "200 OK", SUCCESS);
            assert!(
                headers.starts_with("POST /v1/responses"),
                "fallback must remain sticky"
            );
        }
        let (headers, _) = http(&listener, "426 Upgrade Required", "");
        assert!(headers.starts_with("GET /v1/responses"));
    });
    let adapter =
        OpenAIResponsesAdapter::new(config(&endpoint, OpenAIResponsesTransport::Auto)).unwrap();
    let mut session = adapter
        .start_session(SessionConfig::new("session"))
        .await
        .unwrap();
    for _ in 0..2 {
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        finished(&drain(&mut turn).await.unwrap());
    }
    let adapter =
        OpenAIResponsesAdapter::new(config(&endpoint, OpenAIResponsesTransport::WebSocket))
            .unwrap();
    let mut session = adapter
        .start_session(SessionConfig::new("session"))
        .await
        .unwrap();
    assert!(session.begin_turn(request(), None).await.is_err());
    peer.join().unwrap();
}
#[tokio::test]
async fn eof_malformed_binary_and_oversized_frames_never_complete() {
    for frame in [
        None,
        Some(Message::Text("not json".into())),
        Some(Message::Binary(vec![0, 1].into())),
        Some(Message::Text("x".repeat(1025).into())),
    ] {
        let (endpoint, peer) = server(move |listener| {
            let mut ws = socket(&listener);
            receive(&mut ws);
            if let Some(frame) = frame {
                ws.send(frame).unwrap();
            }
            let _ = ws.close(None);
            let mut fresh = socket(&listener);
            receive(&mut fresh);
            fresh.send(Message::Text(r#"{"type":"response.created","sequence_number":1,"response":{"id":"fresh","model":"gpt-test"}}"#.into())).unwrap();
            fresh.send(Message::Text(r#"{"type":"response.completed","sequence_number":2,"response":{"id":"fresh","model":"gpt-test","status":"completed","output":[]}}"#.into())).unwrap();
        });
        let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket);
        cfg.limits.max_attempt_bytes = 1024;
        cfg.limits.max_text_bytes = 1024;
        let mut session = socket_session(cfg).await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        assert!(drain(&mut turn).await.is_err());
        let mut fresh = session.begin_turn(request(), None).await.unwrap();
        let events = drain(&mut fresh).await.unwrap();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, ModelTurnEvent::Finished(_)))
        );
        peer.join().unwrap();
    }
}

#[tokio::test]
async fn dropped_and_cancelled_turns_discard_late_frames_and_release_claim() {
    for cancel in [false, true] {
        let (release, released) = std::sync::mpsc::channel();
        let (endpoint, peer) = server(move |listener| {
            let mut old = socket(&listener);
            receive(&mut old);
            released.recv_timeout(WAIT).unwrap();
            // This old response must never satisfy the next turn, even if the
            // kernel accepts the write after the client has dropped its socket.
            let late = SUCCESS
                .lines()
                .find_map(|l| l.strip_prefix("data: "))
                .unwrap();
            let _ = old.send(Message::Text(late.replace("resp-1", "late").into()));
            let mut fresh = socket(&listener);
            receive(&mut fresh);
            success_id(&mut fresh, "fresh");
        });
        let adapter =
            OpenAIResponsesAdapter::new(config(&endpoint, OpenAIResponsesTransport::WebSocket))
                .unwrap();
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        if cancel {
            let handle = agentkit_core::CancellationController::new();
            let cancellation = handle.handle().checkpoint();
            handle.interrupt();
            assert!(turn.next_event(Some(&cancellation)).await.is_err());
        } else {
            drop(turn);
        }
        release.send(()).unwrap();
        let mut fresh = session.begin_turn(request(), None).await.unwrap();
        let events = drain(&mut fresh).await.unwrap();
        finished(&events);
        assert!(events.iter().any(|event| matches!(event,
            ModelTurnEvent::Finished(result) if result.response_id.as_deref() == Some("fresh"))));
        peer.join().unwrap();
    }
}

#[tokio::test]
async fn attempt_and_logical_deadlines_bound_silent_socket() {
    for logical in [false, true] {
        let (release, released) = std::sync::mpsc::channel();
        let (endpoint, peer) = server(move |listener| {
            let mut ws = socket(&listener);
            receive(&mut ws);
            released.recv_timeout(WAIT).unwrap();
        });
        let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket);
        cfg.resilience = Some(ResilienceConfig {
            max_retries: 0,
            retry_budget: if logical {
                Duration::from_millis(100)
            } else {
                WAIT
            },
            attempt_timeout: if logical {
                None
            } else {
                Some(Duration::from_millis(100))
            },
            stream_idle_timeout: None,
            initial_backoff: Duration::ZERO,
            max_backoff: Duration::ZERO,
        });
        let mut session = socket_session(cfg).await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        let start = Instant::now();
        let error = drain(&mut turn).await.unwrap_err();
        assert!(start.elapsed() < Duration::from_secs(2));
        assert!(error.provider_failure().is_some());
        release.send(()).unwrap();
        peer.join().unwrap();
    }
}

#[tokio::test]
async fn wrapped_retryable_error_reconnects_before_and_after_acceptance() {
    for accepted in [false, true] {
        let (endpoint, peer) = server(move |listener| {
            let mut ws = socket(&listener);
            let original = receive(&mut ws);
            if accepted {
                ws.send(Message::Text(r#"{"type":"response.created","sequence_number":1,"response":{"id":"accepted","model":"gpt-test"}}"#.into())).unwrap();
            }
            ws.send(Message::Text(r#"{"type":"error","status":429,"error":{"type":"rate_limit_error","code":"rate_limit_exceeded","message":"retry later"}}"#.into())).unwrap();
            let mut retry = socket(&listener);
            assert_eq!(original, receive(&mut retry));
            success(&mut retry);
        });
        let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket);
        cfg.resilience.as_mut().unwrap().max_retries = 1;
        let mut session = socket_session(cfg).await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        let result = drain(&mut turn).await;
        finished(&result.unwrap());
        peer.join().unwrap();
    }
}

// Deliver an accepted attempt, optionally including a user-visible text delta.
fn accepted_failed(ws: &mut Socket, visible: bool, failure: Value) {
    for line in SUCCESS
        .replace("resp-1", "accepted")
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .take(if visible { 4 } else { 1 })
    {
        ws.send(Message::Text(line.into())).unwrap();
    }
    ws.send(Message::Text(failure.to_string().into())).unwrap();
}

fn transient_response_failed(visible: bool) -> Value {
    json!({
        "type": "response.failed", "sequence_number": if visible { 5 } else { 2 },
        "response": {"id": "accepted", "error": {"code": "server_error"}}
    })
}

fn overload_failure(wrapped: bool, visible: bool) -> Value {
    let error = json!({
        "type": "service_unavailable_error",
        "code": "server_is_overloaded",
        "message": "The server is overloaded. Please try again later.",
        "status": 503
    });
    if wrapped {
        json!({"type": "error", "status": 503, "error": error})
    } else {
        // No response ID: recovery must not depend on correlation metadata.
        json!({"type": "response.failed", "sequence_number": if visible { 5 } else { 2 },
            "response": {"status_code": 503, "error": error}})
    }
}

#[tokio::test]
async fn uncorrelated_overload_replaces_fresh_and_reused_sockets() {
    for reused in [false, true] {
        for (accepted, visible) in [(false, false), (true, false), (true, true)] {
            for wrapped in [false, true] {
                // response.failed before response.created remains a protocol error.
                if !accepted && !wrapped {
                    continue;
                }
                let (endpoint, peer) = server(move |listener| {
                    let mut ws = socket(&listener);
                    if reused {
                        receive(&mut ws);
                        success(&mut ws);
                    }
                    let original = receive(&mut ws);
                    let failure = overload_failure(wrapped, visible);
                    if accepted {
                        accepted_failed(&mut ws, visible, failure);
                    } else {
                        ws.send(Message::Text(failure.to_string().into())).unwrap();
                    }
                    let mut retry = socket(&listener);
                    assert_eq!(receive(&mut retry), original);
                    success(&mut retry);
                });
                let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket);
                cfg.profile = OpenAIResponsesProfile::ChatGptPrivate;
                cfg.resilience.as_mut().unwrap().max_retries = 1;
                let adapter = OpenAIResponsesAdapter::new(cfg).unwrap();
                let mut session = adapter
                    .start_session(
                        SessionConfig::new("session").with_response_attempt_supersession(),
                    )
                    .await
                    .unwrap();
                if reused {
                    let mut turn = session.begin_turn(request(), None).await.unwrap();
                    finished(&drain(&mut turn).await.unwrap());
                }
                let mut turn = session.begin_turn(request(), None).await.unwrap();
                let events = drain(&mut turn).await.unwrap();
                finished(&events);
                assert_eq!(
                    events
                        .iter()
                        .filter(|event| matches!(event, ModelTurnEvent::ResponseAttemptSuperseded))
                        .count(),
                    usize::from(visible)
                );
                peer.join().unwrap();
            }
        }
    }
}

#[tokio::test]
async fn uncorrelated_failures_preserve_store_and_supersession_guards() {
    for wrapped in [false, true] {
        for case in ["visible", "stored", "unspecified_store"] {
            let visible = case == "visible";
            let (endpoint, peer) = server(move |listener| {
                let mut ws = socket(&listener);
                receive(&mut ws);
                let failure = overload_failure(wrapped, visible);
                accepted_failed(&mut ws, visible, failure);
                no_connection_within(&listener, Duration::from_millis(300));
            });
            let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket);
            cfg.profile = OpenAIResponsesProfile::ChatGptPrivate;
            cfg.resilience.as_mut().unwrap().max_retries = 2;
            cfg.request_policy.store = match case {
                "stored" => Some(true),
                "unspecified_store" => None,
                _ => Some(false),
            };
            let mut session = socket_session(cfg).await;
            let mut turn = session.begin_turn(request(), None).await.unwrap();
            let error = drain(&mut turn).await.expect_err(case);
            assert_eq!(
                error.provider_failure().unwrap().accounting.attempts,
                1,
                "{case}"
            );
            peer.join().unwrap();
        }
    }
}

#[tokio::test]
async fn uncorrelated_overload_stops_on_budget_or_cancellation() {
    use agentkit_core::CancellationController;
    for cancel in [false, true] {
        let (endpoint, peer) = server(move |listener| {
            let mut ws = socket(&listener);
            receive(&mut ws);
            accepted_failed(&mut ws, false, overload_failure(false, false));
            no_connection_within(&listener, Duration::from_millis(300));
        });
        let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket);
        cfg.profile = OpenAIResponsesProfile::ChatGptPrivate;
        let resilience = cfg.resilience.as_mut().unwrap();
        resilience.max_retries = usize::MAX;
        let retry_budget = Duration::from_secs(2);
        resilience.retry_budget = retry_budget;
        resilience.initial_backoff = Duration::from_secs(1);
        resilience.max_backoff = Duration::from_secs(1);
        let mut session = socket_session(cfg).await;
        let controller = Arc::new(CancellationController::new());
        let interrupt = controller.clone();
        session.set_retry_observer(Some(Arc::new(move |event| {
            if matches!(event, ProviderRetryEvent::Scheduled(_)) {
                if cancel {
                    interrupt.interrupt();
                } else {
                    // Exhaust the wall-clock budget only after the overload is
                    // classified, independent of handshake timing and jitter.
                    std::thread::sleep(retry_budget);
                }
            }
        })));
        let cancellation = controller.handle().checkpoint();
        let mut turn = session
            .begin_turn(request(), Some(&cancellation))
            .await
            .unwrap();
        let error = tokio::time::timeout(WAIT, async {
            loop {
                match turn.next_event(Some(&cancellation)).await {
                    Err(error) => break error,
                    Ok(Some(_)) => {}
                    Ok(None) => panic!("overload unexpectedly completed"),
                }
            }
        })
        .await
        .unwrap();
        if cancel {
            assert!(matches!(error, LoopError::Cancelled));
        } else {
            let failure = error.provider_failure().unwrap();
            assert_eq!(failure.reason, ProviderFailureReason::RetryBudget);
            assert_eq!(failure.upstream.http_status, Some(503));
            assert_eq!(failure.accounting.attempts, 1);
        }
        peer.join().unwrap();
    }
}

#[tokio::test]
async fn correlated_transient_response_failed_retries_on_fresh_socket() {
    for visible in [false, true] {
        // Exercise both the provider error code and the HTTP status classifier.
        for status_only in [false, true] {
            let (endpoint, peer) = server(move |listener| {
                let mut first = socket(&listener);
                let original = receive(&mut first);
                assert_eq!(original["store"], false);
                let mut failure = transient_response_failed(visible);
                if status_only {
                    failure["response"]["error"] = json!({"message":"temporarily unavailable"});
                    failure["response"]["status_code"] = json!(503);
                }
                accepted_failed(&mut first, visible, failure);
                let mut retry = socket(&listener);
                assert_eq!(receive(&mut retry), original);
                success(&mut retry);
            });
            let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket);
            if status_only {
                // ChatGPT uses status-based retries; the public API retains its
                // existing transient error-code allowlist.
                cfg.profile = OpenAIResponsesProfile::ChatGptPrivate;
            }
            cfg.resilience.as_mut().unwrap().max_retries = 1;
            let adapter = OpenAIResponsesAdapter::new(cfg).unwrap();
            let session_cfg = if visible {
                SessionConfig::new("session").with_response_attempt_supersession()
            } else {
                SessionConfig::new("session")
            };
            let mut session = adapter.start_session(session_cfg).await.unwrap();
            let mut turn = session.begin_turn(request(), None).await.unwrap();
            let events = drain(&mut turn).await.unwrap();
            finished(&events);
            let superseded: Vec<_> = events
                .iter()
                .enumerate()
                .filter_map(|(index, event)| {
                    matches!(event, ModelTurnEvent::ResponseAttemptSuperseded).then_some(index)
                })
                .collect();
            assert_eq!(superseded.len(), usize::from(visible));
            if visible {
                let boundary = superseded[0];
                assert!(events[..boundary].iter().any(|event| matches!(event,
                    ModelTurnEvent::Delta(Delta::AppendText {chunk, ..}) if chunk == "hello")));
                finished(&events[boundary + 1..]);
            }
            peer.join().unwrap();
        }
    }
}

#[tokio::test]
async fn uncorrelated_response_failed_continuation_resends_authoritative_history() {
    let (endpoint, peer) = server(|listener| {
        let mut first = socket(&listener);
        receive(&mut first);
        success(&mut first);
        let continuation = receive_continuation(&mut first);
        assert_eq!(continuation["previous_response_id"], "resp-1");
        assert_eq!(continuation["input"].as_array().unwrap().len(), 1);
        accepted_failed(&mut first, false, overload_failure(false, false));
        let mut retry = socket(&listener);
        let full = receive(&mut retry);
        assert_eq!(full["store"], false);
        assert_eq!(full["input"].as_array().unwrap().len(), 5);
        assert_eq!(full["input"][0]["role"], "user");
        assert_canonical_output(&full, "opaque", json!({"q":1}));
        assert_eq!(full["input"][4], continuation["input"][0]);
        success_id(&mut retry, "recovered");
    });
    let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket);
    cfg.profile = OpenAIResponsesProfile::ChatGptPrivate;
    cfg.resilience.as_mut().unwrap().max_retries = 1;
    let mut session = socket_session(cfg).await;
    let mut request = request();
    let mut turn = session.begin_turn(request.clone(), None).await.unwrap();
    append_completed(&mut turn, &mut request).await;
    append_tool_result(&mut request);
    let mut turn = session.begin_turn(request, None).await.unwrap();
    finished(&drain(&mut turn).await.unwrap());
    peer.join().unwrap();
}

#[tokio::test]
async fn response_failed_unsafe_attempts_are_not_replayed() {
    for case in ["stored", "visible"] {
        let visible = case == "visible";
        let (endpoint, peer) = server(move |listener| {
            let mut ws = socket(&listener);
            receive(&mut ws);
            let failure = transient_response_failed(visible);
            accepted_failed(&mut ws, visible, failure);
            no_connection_within(&listener, Duration::from_millis(300));
        });
        let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket);
        cfg.resilience.as_mut().unwrap().max_retries = 2;
        if case == "stored" {
            cfg.request_policy.store = Some(true);
        }
        let mut session = socket_session(cfg).await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        let error = drain(&mut turn).await.expect_err(case);
        assert_eq!(
            error.provider_failure().unwrap().accounting.attempts,
            1,
            "{case}"
        );
        peer.join().unwrap();
    }
}

#[tokio::test]
async fn uncorrelated_overload_exhausts_retry_limit_and_supersedes_each_visible_attempt() {
    for visible in [false, true] {
        let (endpoint, peer) = server(move |listener| {
            let mut original = None;
            for _ in 0..3 {
                let mut ws = socket(&listener);
                let wire = receive(&mut ws);
                if let Some(original) = &original {
                    assert_eq!(&wire, original);
                } else {
                    original = Some(wire);
                }
                accepted_failed(&mut ws, visible, overload_failure(false, visible));
            }
            no_connection_within(&listener, Duration::from_millis(300));
        });
        let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket);
        cfg.profile = OpenAIResponsesProfile::ChatGptPrivate;
        cfg.resilience.as_mut().unwrap().max_retries = 2;
        let adapter = OpenAIResponsesAdapter::new(cfg).unwrap();
        let mut session = adapter
            .start_session(SessionConfig::new("session").with_response_attempt_supersession())
            .await
            .unwrap();
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        let (events, error) = tokio::time::timeout(WAIT, async {
            let mut events = vec![];
            loop {
                match turn.next_event(None).await {
                    Ok(Some(event)) => events.push(event),
                    Ok(None) => panic!("failed attempt unexpectedly finished"),
                    Err(error) => break (events, error),
                }
            }
        })
        .await
        .expect("turn hung");
        assert_eq!(error.provider_failure().unwrap().accounting.attempts, 3);
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, ModelTurnEvent::ResponseAttemptSuperseded))
                .count(),
            if visible { 2 } else { 0 }
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, ModelTurnEvent::Finished(_)))
        );
        peer.join().unwrap();
    }
}

#[test]
fn poisoned_session_is_fail_closed() {
    let session = Arc::new(Mutex::new(Session::default()));
    let poisoned = session.clone();
    assert!(
        std::panic::catch_unwind(move || {
            let _guard = poisoned.lock().unwrap();
            panic!("poison the session");
        })
        .is_err()
    );
    assert!(Lease::checkout(session.clone()).is_err());
    assert!(Lease::checkout(session).is_err());
}

#[tokio::test]
async fn observer_unwind_does_not_poison_session_or_strand_lease() {
    use futures_util::FutureExt;
    let (endpoint, peer) = server(|listener| {
        let mut first = socket(&listener);
        receive(&mut first);
        first.send(Message::Text(r#"{"type":"error","status":429,"error":{"type":"rate_limit_error","code":"rate_limit_exceeded"}}"#.into())).unwrap();
        let mut fresh = socket(&listener);
        receive(&mut fresh);
        success(&mut fresh);
    });
    let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket);
    cfg.resilience.as_mut().unwrap().max_retries = 1;
    let mut session = socket_session(cfg).await;
    let armed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let callback_armed = armed.clone();
    session.set_retry_observer(Some(Arc::new(move |_: ProviderRetryEvent| {
        if callback_armed.load(std::sync::atomic::Ordering::SeqCst) {
            panic!("observer panic");
        }
    })));
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    armed.store(true, std::sync::atomic::Ordering::SeqCst);
    assert!(
        std::panic::AssertUnwindSafe(turn.next_event(None))
            .catch_unwind()
            .await
            .is_err()
    );
    drop(turn);
    session.set_retry_observer(None);
    let mut fresh = session.begin_turn(request(), None).await.unwrap();
    finished(&drain(&mut fresh).await.unwrap());
    peer.join().unwrap();
}

#[tokio::test]
async fn stale_completed_response_id_is_rejected_on_reused_socket() {
    let (endpoint, peer) = server(|listener| {
        let mut ws = socket(&listener);
        receive(&mut ws);
        success(&mut ws);
        receive(&mut ws);
        ws.send(Message::Text(r#"{"type":"response.created","sequence_number":1,"response":{"id":"resp-1","model":"gpt-test"}}"#.into())).unwrap();
    });
    let adapter =
        OpenAIResponsesAdapter::new(config(&endpoint, OpenAIResponsesTransport::WebSocket))
            .unwrap();
    let mut session = adapter
        .start_session(SessionConfig::new("session"))
        .await
        .unwrap();
    let mut first = session.begin_turn(request(), None).await.unwrap();
    finished(&drain(&mut first).await.unwrap());
    let mut second = session.begin_turn(request(), None).await.unwrap();
    assert!(drain(&mut second).await.is_err());
    peer.join().unwrap();
}

struct RefreshAuth;
#[async_trait]
impl AuthenticationProvider for RefreshAuth {
    async fn authenticate(
        &self,
        previous: Option<&AuthenticationAttempt>,
    ) -> Result<AuthenticationAttempt, HttpError> {
        let mut headers = HeaderMap::new();
        headers.insert(
            "authorization",
            HeaderValue::from_static(if previous.is_some() {
                "Bearer refreshed"
            } else {
                "Bearer initial"
            }),
        );
        Ok(AuthenticationAttempt::stateless(headers).with_binding("loopback-identity"))
    }
}

#[tokio::test]
#[allow(
    clippy::result_large_err,
    reason = "tungstenite fixes the handshake callback error type"
)]
async fn handshake_and_wrapped_401_refresh_credentials_on_fresh_connection() {
    // A rejection can arrive as a status, a wrapped status, or only a code.
    for wrapped in [
        None,
        Some(
            r#"{"type":"error","status":401,"error":{"type":"authentication_error","code":"invalid_api_key"}}"#,
        ),
        Some(r#"{"type":"error","error":{"code":"invalid_api_key"}}"#),
    ] {
        let (endpoint, peer) = server(move |listener| {
            let original = if let Some(rejection) = wrapped {
                let mut first = socket(&listener);
                let request = receive(&mut first);
                first.send(Message::Text(rejection.into())).unwrap();
                Some(request)
            } else {
                let (headers, _) = http(&listener, "401 Unauthorized", "");
                assert!(
                    headers
                        .to_ascii_lowercase()
                        .contains("authorization: bearer initial")
                );
                None
            };
            let mut refreshed = tungstenite::accept_hdr(
                accept(&listener),
                |request: &tungstenite::handshake::server::Request,
                 response: tungstenite::handshake::server::Response| {
                    assert_eq!(request.headers()["authorization"], "Bearer refreshed");
                    Ok(response)
                },
            )
            .unwrap();
            let replay = receive(&mut refreshed);
            if let Some(original) = original {
                assert_eq!(original, replay);
            }
            success(&mut refreshed);
        });
        let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket)
            .with_authentication_provider(RefreshAuth);
        cfg.resilience.as_mut().unwrap().max_retries = 1;
        let mut session = socket_session(cfg).await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        finished(&drain(&mut turn).await.unwrap());
        peer.join().unwrap();
    }
}

#[tokio::test]
#[allow(
    clippy::result_large_err,
    reason = "tungstenite fixes the handshake callback error type"
)]
async fn wrapped_401s_refresh_once_only_when_correlated() {
    const REJECTED: &str = r#"{"type":"error","status":401,"error":{"type":"authentication_error","code":"invalid_api_key"}}"#;
    fn expecting(listener: &TcpListener, authorization: &'static str) -> Socket {
        tungstenite::accept_hdr(
            accept(listener),
            move |request: &tungstenite::handshake::server::Request,
                  response: tungstenite::handshake::server::Response| {
                assert_eq!(request.headers()["authorization"], authorization);
                Ok(response)
            },
        )
        .unwrap()
    }
    struct Counted(std::sync::atomic::AtomicUsize);
    #[async_trait]
    impl AuthenticationProvider for Counted {
        async fn authenticate(
            &self,
            _previous: Option<&AuthenticationAttempt>,
        ) -> Result<AuthenticationAttempt, HttpError> {
            let grant = self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            // Each turn authenticates once before any refresh.
            let value = ["Bearer 0", "Bearer 0", "Bearer 1", "Bearer 2"][grant];
            let mut headers = HeaderMap::new();
            headers.insert("authorization", HeaderValue::from_static(value));
            Ok(AuthenticationAttempt::stateless(headers).with_binding("loopback-identity"))
        }
    }
    let (endpoint, peer) = server(|listener| {
        let mut ws = expecting(&listener, "Bearer 0");
        receive(&mut ws);
        success(&mut ws);
        // Uncorrelated on a reused socket, so the same grant is tried again.
        receive(&mut ws);
        ws.send(Message::Text(REJECTED.into())).unwrap();
        for grant in ["Bearer 0", "Bearer 1"] {
            let mut ws = expecting(&listener, grant);
            receive(&mut ws);
            ws.send(Message::Text(REJECTED.into())).unwrap();
        }
        no_connection_within(&listener, HEDGE);
    });
    let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket)
        .with_authentication_provider(Counted(Default::default()));
    cfg.request_policy.store = Some(false);
    cfg.resilience.as_mut().unwrap().max_retries = 2;
    let mut session = socket_session(cfg).await;
    let mut first = session.begin_turn(request(), None).await.unwrap();
    finished(&drain(&mut first).await.unwrap());
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    let error = drain(&mut turn).await.unwrap_err();
    assert_eq!(
        error.provider_failure().unwrap().reason,
        ProviderFailureReason::Authentication
    );
    peer.join().unwrap();
}

#[tokio::test]
async fn unsolicited_buffered_frames_force_reconnect_before_next_send() {
    let (endpoint, peer) = server(|listener| {
        let mut ws = socket(&listener);
        receive(&mut ws);
        for line in SUCCESS
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
        {
            ws.write(Message::Text(line.into())).unwrap();
        }
        ws.write(Message::Text(
            r#"{"type":"error","status":429,"error":{"code":"rate_limit_exceeded"}}"#.into(),
        ))
        .unwrap();
        ws.flush().unwrap();
        let mut fresh = socket(&listener);
        receive(&mut fresh);
        success_id(&mut fresh, "fresh-response");
    });
    let adapter =
        OpenAIResponsesAdapter::new(config(&endpoint, OpenAIResponsesTransport::WebSocket))
            .unwrap();
    let mut session = adapter
        .start_session(SessionConfig::new("session"))
        .await
        .unwrap();
    let mut first = session.begin_turn(request(), None).await.unwrap();
    finished(&drain(&mut first).await.unwrap());
    let mut second = session.begin_turn(request(), None).await.unwrap();
    finished(&drain(&mut second).await.unwrap());
    peer.join().unwrap();
}

#[tokio::test]
async fn partial_stale_error_on_reused_socket_replaces_with_fresh_request() {
    let (partial_tx, partial_rx) = tokio::sync::oneshot::channel();
    let (endpoint, peer) = server(move |listener| {
        let mut ws = socket(&listener);
        receive(&mut ws);
        success(&mut ws);
        let error = br#"{"type":"error","status":429,"error":{"code":"rate_limit_exceeded"}}"#;
        assert!(error.len() < 126);
        // An unmasked text frame, split before the next request is sent.
        ws.get_mut().write_all(&[0x81, error.len() as u8]).unwrap();
        let split = error.len() / 2;
        ws.get_mut().write_all(&error[..split]).unwrap();
        partial_tx.send(()).unwrap();
        let original = receive(&mut ws);
        ws.get_mut().write_all(&error[split..]).unwrap();
        let mut retry = socket(&listener);
        assert_eq!(receive(&mut retry), original);
        success_id(&mut retry, "replacement");
    });
    let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket);
    cfg.resilience.as_mut().unwrap().max_retries = 1;
    let mut session = socket_session(cfg).await;
    let mut first = session.begin_turn(request(), None).await.unwrap();
    finished(&drain(&mut first).await.unwrap());
    partial_rx.await.unwrap();
    let mut second = session.begin_turn(request(), None).await.unwrap();
    let result = drain(&mut second).await;
    finished(&result.unwrap());
    peer.join().unwrap();
}

struct SuspendedRefresh {
    started: Arc<std::sync::atomic::AtomicBool>,
    calls: Arc<std::sync::atomic::AtomicUsize>,
}

#[async_trait]
impl AuthenticationProvider for SuspendedRefresh {
    async fn authenticate(
        &self,
        previous: Option<&AuthenticationAttempt>,
    ) -> Result<AuthenticationAttempt, HttpError> {
        if previous.is_some() {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.started
                .store(true, std::sync::atomic::Ordering::SeqCst);
            futures_util::future::pending().await
        } else {
            let mut headers = HeaderMap::new();
            headers.insert("authorization", HeaderValue::from_static("Bearer initial"));
            Ok(AuthenticationAttempt::stateless(headers).with_binding("loopback-identity"))
        }
    }
}

#[tokio::test]
async fn dropped_refresh_future_repolls_safely_without_replaying_stale_credentials() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::task::Poll;
    for handshake_refresh in [false, true] {
        let (check_tx, check_rx) = std::sync::mpsc::channel();
        let (checked_tx, checked_rx) = std::sync::mpsc::channel();
        let (endpoint, peer) = server(move |listener| {
            let mut first = socket(&listener);
            receive(&mut first);
            let status = if handshake_refresh { 429 } else { 401 };
            first
                .send(Message::Text(
                    json!({"type":"error", "status": status,
                "error":{"code":"rate_limit_exceeded"}})
                    .to_string()
                    .into(),
                ))
                .unwrap();
            if handshake_refresh {
                http(&listener, "401 Unauthorized", "");
            }
            // The rejected socket is discarded before entering authentication.
            assert!(first.read().is_err());
            check_rx.recv_timeout(WAIT).unwrap();
            assert_eq!(
                listener.accept().unwrap_err().kind(),
                std::io::ErrorKind::WouldBlock,
                "repoll must not reconnect with stale credentials"
            );
            checked_tx.send(()).unwrap();
            let mut fresh = socket(&listener);
            receive(&mut fresh);
            success(&mut fresh);
        });
        let started = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(AtomicUsize::new(0));
        let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket)
            .with_authentication_provider(SuspendedRefresh {
                started: started.clone(),
                calls: calls.clone(),
            });
        cfg.resilience.as_mut().unwrap().max_retries = 2;
        let mut session = socket_session(cfg).await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        let mut pending = Box::pin(turn.next_event(None));
        tokio::time::timeout(
            WAIT,
            futures_util::future::poll_fn(|cx| {
                assert!(pending.as_mut().poll(cx).is_pending());
                if started.load(Ordering::SeqCst) {
                    Poll::Ready(())
                } else {
                    Poll::Pending
                }
            }),
        )
        .await
        .unwrap();
        drop(pending);
        let error = turn.next_event(None).await.unwrap_err();
        assert_eq!(
            error.provider_failure().unwrap().reason,
            if handshake_refresh {
                ProviderFailureReason::ReplayUnsafe
            } else {
                ProviderFailureReason::Authentication
            }
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(turn.next_event(None).await.unwrap().is_none());
        check_tx.send(()).unwrap();
        checked_rx.recv_timeout(WAIT).unwrap();
        // Terminal failure released the claim even though the owned turn remains alive.
        let mut fresh = session.begin_turn(request(), None).await.unwrap();
        finished(&drain(&mut fresh).await.unwrap());
        peer.join().unwrap();
    }
}

// Like the loop, append Finished's canonical items rather than synthesizing
// continuation metadata from raw wire output or incremental text deltas.
async fn append_completed(turn: &mut OpenAIResponsesTurn, request: &mut TurnRequest) {
    let events = drain(turn).await.unwrap();
    finished(&events);
    let result = events
        .into_iter()
        .find_map(|event| match event {
            ModelTurnEvent::Finished(result) => Some(result),
            _ => None,
        })
        .unwrap();
    assert!(
        result
            .output_items
            .iter()
            .flat_map(|item| &item.parts)
            .any(|part| matches!(part, Part::Reasoning(_)))
    );
    assert!(
        result
            .output_items
            .iter()
            .flat_map(|item| &item.parts)
            .any(|part| matches!(part, Part::ToolCall(_)))
    );
    request.transcript.extend(result.output_items);
}
fn append_tool_result(request: &mut TurnRequest) {
    request.transcript.push(Arc::new(Item::new(
        ItemKind::Tool,
        vec![Part::ToolResult(agentkit_core::ToolResultPart::success(
            "call-1",
            ToolOutput::text("found"),
        ))],
    )));
}
fn missing_previous(ws: &mut Socket) {
    ws.send(Message::Text(r#"{"type":"error","status":400,"error":{"type":"invalid_request_error","code":"previous_response_not_found","message":"Previous response with id 'resp-1' not found."}}"#.into())).unwrap();
}

#[tokio::test]
async fn continuation_reduces_real_tool_reasoning_rounds_and_new_user_turn() {
    let (endpoint, peer) = server(|listener| {
        let mut ws = socket(&listener);
        receive(&mut ws);
        normalized_success(&mut ws);
        for (previous, next) in [("resp-1", "resp-2"), ("resp-2", "resp-3")] {
            let wire = receive_continuation(&mut ws);
            assert_eq!(wire["previous_response_id"], previous);
            assert_eq!(
                wire["input"],
                json!([{
                    "type": "function_call_output", "call_id": "call-1", "output": "found"
                }])
            );
            success_id(&mut ws, next);
        }
        let wire = receive_continuation(&mut ws);
        assert_eq!(wire["previous_response_id"], "resp-3");
        assert_eq!(wire["input"].as_array().unwrap().len(), 2);
        assert_eq!(wire["input"][0]["type"], "function_call_output");
        assert_eq!(wire["input"][1]["role"], "user");
        assert_eq!(wire["input"][1]["content"][0]["text"], "next question");
        success_id(&mut ws, "resp-4");
    });
    let adapter =
        OpenAIResponsesAdapter::new(config(&endpoint, OpenAIResponsesTransport::WebSocket))
            .unwrap();
    let mut session = adapter
        .start_session(SessionConfig::new("session"))
        .await
        .unwrap();
    let mut request = request();
    for _ in 0..3 {
        let mut turn = session.begin_turn(request.clone(), None).await.unwrap();
        append_completed(&mut turn, &mut request).await;
        append_tool_result(&mut request);
    }
    request.turn_id = TurnId::new("next-user-turn");
    request
        .transcript
        .push(Arc::new(Item::text(ItemKind::User, "next question")));
    let mut turn = session.begin_turn(request, None).await.unwrap();
    finished(&drain(&mut turn).await.unwrap());
    peer.join().unwrap();
}

#[tokio::test]
async fn continuation_falls_back_to_full_input_for_mutated_history_or_settings() {
    for mutation in ["user", "tools", "system", "compaction", "call", "reasoning"] {
        let (endpoint, peer) = server(move |listener| {
            let mut ws = socket(&listener);
            let initial = receive(&mut ws);
            decorated_success(&mut ws);
            let full = receive(&mut ws);
            assert!(
                full["input"].as_array().unwrap().len()
                    > initial["input"].as_array().unwrap().len()
            );
            assert!(
                full["input"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|item| item["type"] == "reasoning")
            );
            assert!(
                full["input"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|item| item["type"] == "function_call")
            );
            if mutation == "tools" {
                assert_ne!(full["tools"], initial["tools"]);
            } else if matches!(mutation, "system" | "compaction") {
                assert_ne!(full["input"][0], initial["input"][0]);
            }
            assert_canonical_output(
                &full,
                if mutation == "reasoning" {
                    "changed-opaque"
                } else {
                    "opaque"
                },
                if mutation == "call" {
                    json!({"q":2})
                } else {
                    json!({"q":1})
                },
            );
            success_id(&mut ws, "resp-2");
        });
        let adapter =
            OpenAIResponsesAdapter::new(config(&endpoint, OpenAIResponsesTransport::WebSocket))
                .unwrap();
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let mut request = request();
        request.transcript.insert(
            0,
            Arc::new(Item::text(ItemKind::System, "original instructions")),
        );
        let mut turn = session.begin_turn(request.clone(), None).await.unwrap();
        append_completed(&mut turn, &mut request).await;
        append_tool_result(&mut request);
        if mutation == "tools" {
            let mut tools = request.available_tools.to_vec();
            tools.push(Arc::new(
                serde_json::from_value(json!({
                    "name": "lookup", "description": "changed tools",
                    "input_schema": {"type": "object"}, "annotations": {"read_only_hint": false, "destructive_hint": false,
                    "idempotent_hint": false, "needs_approval_hint": false,
                    "supports_streaming_hint": false}, "metadata": {}
                }))
                .unwrap(),
            ));
            request.available_tools = Arc::from(tools);
        } else {
            match mutation {
                "user" => {
                    request.transcript[1] = Arc::new(Item::text(ItemKind::User, "edited history"))
                }
                "system" => {
                    request.transcript[0] =
                        Arc::new(Item::text(ItemKind::System, "new instructions"))
                }
                "compaction" => {
                    request.transcript.drain(..2);
                    request
                        .transcript
                        .insert(0, Arc::new(Item::text(ItemKind::User, "compacted history")));
                }
                "call" | "reasoning" => {
                    for part in request
                        .transcript
                        .iter_mut()
                        .flat_map(|item| &mut Arc::make_mut(item).parts)
                    {
                        match part {
                            Part::ToolCall(call) if mutation == "call" => {
                                call.input = json!({"q":2})
                            }
                            Part::Reasoning(reasoning) if mutation == "reasoning" => {
                                reasoning.metadata.get_mut(CONTINUATION_METADATA).unwrap()["encrypted_content"] =
                                    json!("changed-opaque");
                            }
                            _ => {}
                        }
                    }
                }
                _ => unreachable!(),
            }
        }
        let mut next = session.begin_turn(request, None).await.unwrap();
        finished(&drain(&mut next).await.unwrap());
        peer.join().unwrap();
    }
}

#[tokio::test]
async fn continuation_missing_previous_recovers_once_on_fresh_socket() {
    for reject_full_retry in [false, true] {
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let (endpoint, peer) =
            server(move |listener| {
                let mut ws = socket(&listener);
                receive(&mut ws);
                success(&mut ws);
                let suffix = receive_continuation(&mut ws);
                assert_eq!(suffix["previous_response_id"], "resp-1");
                assert_eq!(suffix["input"].as_array().unwrap().len(), 1);
                missing_previous(&mut ws);
                assert!(ws.read().is_err(), "rejected socket must be discarded");
                let mut fresh = socket(&listener);
                let full = receive(&mut fresh);
                let input = full["input"].as_array().unwrap();
                assert_eq!(input.len(), 5); // user, text, reasoning, call, result
                assert_eq!(input.last(), suffix["input"].as_array().unwrap().last());
                assert_eq!(input[0]["role"], "user");
                assert!(input.iter().any(
                    |item| item["type"] == "reasoning" && item["encrypted_content"] == "opaque"
                ));
                if reject_full_retry {
                    missing_previous(&mut fresh);
                } else {
                    success_id(&mut fresh, "resp-recovered");
                }
                done_rx.recv_timeout(WAIT).unwrap();
                assert_eq!(
                    listener.accept().unwrap_err().kind(),
                    std::io::ErrorKind::WouldBlock
                );
            });
        let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket);
        cfg.resilience.as_mut().unwrap().max_retries = 1;
        let mut session = socket_session(cfg).await;
        let mut request = request();
        let mut turn = session.begin_turn(request.clone(), None).await.unwrap();
        append_completed(&mut turn, &mut request).await;
        append_tool_result(&mut request);
        let mut next = session.begin_turn(request, None).await.unwrap();
        let result = drain(&mut next).await;
        if reject_full_retry {
            assert!(result.is_err());
            assert!(next.next_event(None).await.unwrap().is_none());
        } else {
            finished(&result.unwrap());
        }
        done_tx.send(()).unwrap();
        peer.join().unwrap();
    }
}

#[tokio::test]
async fn continuation_missing_previous_after_created_or_output_never_replays() {
    for case in ["created", "output", "code_only", "stale_id", "out_of_order"] {
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let (endpoint, peer) = server(move |listener| {
            let mut ws = socket(&listener);
            receive(&mut ws);
            success(&mut ws);
            assert_eq!(
                receive_continuation(&mut ws)["previous_response_id"],
                "resp-1"
            );
            for line in SUCCESS
                .replace("resp-1", "accepted")
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .take(match case {
                    "output" => 4,
                    "created" => 1,
                    _ => 0,
                })
            {
                ws.send(Message::Text(line.into())).unwrap();
            }
            if matches!(case, "created" | "output") {
                missing_previous(&mut ws);
            } else {
                let mut error = json!({"type":"error", "status":400, "error":{
                    "type":"invalid_request_error", "code":"previous_response_not_found"
                }});
                if case == "stale_id" {
                    error["error"]["message"] =
                        json!("Previous response with id 'resp-stale' not found.");
                } else if case == "out_of_order" {
                    ws.send(Message::Text(
                        json!({"type":"keepalive", "sequence_number":1})
                            .to_string()
                            .into(),
                    ))
                    .unwrap();
                    error["sequence_number"] = json!(1);
                    error["error"]["message"] =
                        json!("Previous response with id 'resp-1' not found.");
                }
                ws.send(Message::Text(error.to_string().into())).unwrap();
            }
            assert!(ws.read().is_err(), "failed socket must be discarded");
            done_rx.recv_timeout(WAIT).unwrap();
            assert_eq!(
                listener.accept().unwrap_err().kind(),
                std::io::ErrorKind::WouldBlock
            );
        });
        let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket);
        cfg.request_policy.store = Some(true);
        cfg.resilience.as_mut().unwrap().max_retries = 3;
        let mut session = socket_session(cfg).await;
        let mut request = request();
        let mut turn = session.begin_turn(request.clone(), None).await.unwrap();
        append_completed(&mut turn, &mut request).await;
        append_tool_result(&mut request);
        let mut next = session.begin_turn(request, None).await.unwrap();
        assert!(drain(&mut next).await.is_err());
        assert!(next.next_event(None).await.unwrap().is_none());
        done_tx.send(()).unwrap();
        peer.join().unwrap();
    }
}

#[tokio::test]
async fn continuation_raw_output_is_bounded_and_overflow_uses_full_request() {
    for overflow in [false, true] {
        let (endpoint, peer) = server(move |listener| {
            let mut ws = socket(&listener);
            receive(&mut ws);
            for line in SUCCESS
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
            {
                let mut event: Value = serde_json::from_str(line).unwrap();
                if event["type"] == "response.output_item.done" && event["output_index"] == 0 {
                    // Real output may contain provider-only fields absent from the
                    // canonical replay representation. They still consume the bound.
                    event["item"]["provider_padding"] =
                        json!("x".repeat(if overflow { 8192 } else { 16 }));
                }
                ws.send(Message::Text(event.to_string().into())).unwrap();
            }
            let wire = if overflow {
                receive(&mut ws)
            } else {
                receive_continuation(&mut ws)
            };
            if overflow {
                assert_eq!(wire["input"].as_array().unwrap().len(), 5);
            } else {
                assert_eq!(wire["previous_response_id"], "resp-1");
                assert_eq!(wire["input"].as_array().unwrap().len(), 1);
            }
            success_id(&mut ws, "resp-2");
        });
        let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket);
        cfg.limits.max_request_bytes = 4096;
        cfg.limits.max_text_bytes = 4096;
        let mut session = socket_session(cfg).await;
        let mut request = request();
        let mut turn = session.begin_turn(request.clone(), None).await.unwrap();
        append_completed(&mut turn, &mut request).await;
        {
            let state = session.websocket.lock().unwrap();
            let connection = state.idle.as_ref().unwrap();
            if overflow {
                assert!(connection.checkpoint.is_none());
            } else {
                let checkpoint = connection.checkpoint.as_ref().unwrap();
                assert!(checkpoint.raw_output.is_empty());
                assert_eq!(checkpoint.raw_output_bytes, 0);
                assert_eq!(checkpoint.replay_output.len(), 3);
                assert!(checkpoint.bytes <= 4096);
            }
        }
        append_tool_result(&mut request);
        let mut next = session.begin_turn(request, None).await.unwrap();
        finished(&drain(&mut next).await.unwrap());
        peer.join().unwrap();
    }
}

fn decorated_success(ws: &mut Socket) {
    let fixture = SUCCESS.replace(r#"{\"q\":1}"#, r#"{ \"q\" : 1 }"#);
    for line in fixture
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
    {
        let mut event: Value = serde_json::from_str(line).unwrap();
        if event["type"] == "response.output_item.done" {
            event["item"]["status"] = json!("completed");
            event["item"]["annotations"] = json!([{"type":"provider_only"}]);
        }
        ws.send(Message::Text(event.to_string().into())).unwrap();
    }
}
fn assert_canonical_output(wire: &Value, encrypted: &str, arguments: Value) {
    let input = wire["input"].as_array().unwrap();
    assert_eq!(
        input
            .iter()
            .find(|item| item["type"] == "reasoning")
            .unwrap(),
        &json!({
            "id":"reason-1", "type":"reasoning", "summary":[], "encrypted_content":encrypted
        })
    );
    assert_eq!(
        input
            .iter()
            .find(|item| item["type"] == "function_call")
            .unwrap(),
        &json!({
            "id":"call-item", "type":"function_call", "call_id":"call-1", "name":"lookup",
            "arguments":arguments.to_string()
        })
    );
}

#[tokio::test]
async fn continuation_generated_image_reduces_into_real_transcript() {
    let (endpoint, peer) = server(|listener| {
        let mut ws = socket(&listener);
        receive(&mut ws);
        let item = json!({"id":"image-1", "type":"image_generation_call", "status":"completed",
            "revised_prompt":"safer prompt", "result":"AQID"});
        for event in [
            json!({"type":"response.created", "sequence_number":1, "response":{"id":"resp-image", "model":"gpt-test"}}),
            json!({"type":"response.output_item.added", "sequence_number":2, "output_index":0, "item":{"id":"image-1", "type":"image_generation_call"}}),
            json!({"type":"response.output_item.done", "sequence_number":3, "output_index":0, "item":item}),
            json!({"type":"response.completed", "sequence_number":4, "response":{"id":"resp-image", "model":"gpt-test", "status":"completed", "output":[item]}}),
        ] {
            ws.send(Message::Text(event.to_string().into())).unwrap();
        }
        let wire = receive_continuation(&mut ws);
        assert_eq!(wire["previous_response_id"], "resp-image");
        assert_eq!(
            wire["input"],
            json!([{"type":"message", "role":"user", "content":[{"type":"input_text", "text":"describe image"}]}])
        );
        success_id(&mut ws, "resp-after-image");
    });
    let adapter =
        OpenAIResponsesAdapter::new(config(&endpoint, OpenAIResponsesTransport::WebSocket))
            .unwrap();
    let mut session = adapter
        .start_session(SessionConfig::new("session"))
        .await
        .unwrap();
    let mut request = request();
    let mut turn = session.begin_turn(request.clone(), None).await.unwrap();
    let events = drain(&mut turn).await.unwrap();
    let result = events
        .into_iter()
        .find_map(|event| match event {
            ModelTurnEvent::Finished(result) => Some(result),
            _ => None,
        })
        .unwrap();
    let Part::Media(media) = &result.output_items[0].parts[0] else {
        panic!("missing generated image")
    };
    assert_eq!(media.data, DataRef::InlineBytes(vec![1, 2, 3]));
    request.transcript.extend(result.output_items);
    request
        .transcript
        .push(Arc::new(Item::text(ItemKind::User, "describe image")));
    let mut next = session.begin_turn(request, None).await.unwrap();
    finished(&drain(&mut next).await.unwrap());
    peer.join().unwrap();
}

#[test]
fn continuation_checkpoint_requires_identical_model_and_reasoning_settings() {
    let previous = json!({"type":"response.create", "model":"gpt-test", "reasoning":{"effort":"low", "summary":"auto"}, "input":[{"role":"user","content":"hello"}]});
    let output = json!({"type":"reasoning","id":"r", "summary":[], "encrypted_content":"opaque"});
    let mut checkpoint = Checkpoint::from_request(&previous, 64 * 1024).unwrap();
    checkpoint.response_id = "resp-1".into();
    checkpoint.replay_output = BTreeMap::from([(
        0,
        PackedItems::encode(&[output.clone()], 64 * 1024).unwrap(),
    )]);
    checkpoint.completed = true;
    let mut current = previous.clone();
    current["input"]
        .as_array_mut()
        .unwrap()
        .extend([output, json!({"role":"user","content":"next"})]);
    assert_eq!(
        checkpoint.suffix(&current),
        Some([json!({"role":"user","content":"next"})].as_slice())
    );
    for (key, value) in [
        ("model", json!("other-model")),
        ("reasoning", json!({"effort":"high","summary":"auto"})),
    ] {
        let mut changed = current.clone();
        changed[key] = value;
        assert!(checkpoint.suffix(&changed).is_none(), "changed {key}");
    }
}

#[tokio::test]
async fn continuation_terminal_output_preserves_streamed_items_or_discards_conflicts() {
    for variant in [
        "malformed",
        "missing_item",
        "mismatch",
        "status",
        "matching",
        "empty",
    ] {
        let (endpoint, peer) = server(move |listener| {
            let mut ws = socket(&listener);
            receive(&mut ws);
            let mut output = vec![];
            for line in SUCCESS
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
            {
                let mut event: Value = serde_json::from_str(line).unwrap();
                if event["type"] == "response.output_item.done" {
                    output.push(event["item"].clone());
                }
                if event["type"] == "response.completed" {
                    event["response"]["status"] = json!("completed");
                    event["response"]["output"] = json!(output);
                    match variant {
                        "malformed" => event["response"]["output"] = json!({"unexpected":"object"}),
                        "missing_item" => {
                            event["response"]["output"].as_array_mut().unwrap().pop();
                        }
                        "mismatch" => {
                            event["response"]["output"][1]["encrypted_content"] = json!("different")
                        }
                        "status" => event["response"]["status"] = json!("in_progress"),
                        "matching" => {}
                        "empty" => event["response"]["output"] = json!([]),
                        _ => unreachable!(),
                    }
                }
                ws.send(Message::Text(event.to_string().into())).unwrap();
            }
            if matches!(variant, "matching" | "empty") {
                let wire = receive_continuation(&mut ws);
                assert_eq!(wire["previous_response_id"], "resp-1");
                assert_eq!(wire["input"].as_array().unwrap().len(), 1);
            } else {
                let full = receive(&mut ws);
                assert_eq!(full["input"].as_array().unwrap().len(), 5);
                assert_canonical_output(&full, "opaque", json!({"q":1}));
            }
            success_id(&mut ws, "resp-2");
        });
        let adapter =
            OpenAIResponsesAdapter::new(config(&endpoint, OpenAIResponsesTransport::WebSocket))
                .unwrap();
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let mut request = request();
        let mut turn = session.begin_turn(request.clone(), None).await.unwrap();
        append_completed(&mut turn, &mut request).await;
        append_tool_result(&mut request);
        let mut next = session.begin_turn(request, None).await.unwrap();
        finished(&drain(&mut next).await.unwrap());
        peer.join().unwrap();
    }
}

// Change every arguments-bearing frame, not just output_item.done: the real
// decoder observes identical values with noncanonical whitespace and key order.
fn normalized_success(ws: &mut Socket) {
    let fixture = SUCCESS.replace(r#"{\"q\":1}"#, r#"{ \"z\" : 2, \"q\" : 1 }"#);
    assert_ne!(fixture, SUCCESS);
    for line in fixture
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
    {
        let mut event: Value = serde_json::from_str(line).unwrap();
        if event["type"] == "response.output_item.done" {
            event["item"]["status"] = json!("completed");
            if event["item"]["type"] == "message" {
                event["item"]["content"][0]["annotations"] = json!([]);
            }
        }
        ws.send(Message::Text(event.to_string().into())).unwrap();
    }
}

struct RotatingInitialAuth {
    calls: std::sync::atomic::AtomicUsize,
    change_binding: bool,
}
#[async_trait]
impl AuthenticationProvider for RotatingInitialAuth {
    async fn authenticate(
        &self,
        previous: Option<&AuthenticationAttempt>,
    ) -> Result<AuthenticationAttempt, HttpError> {
        assert!(
            previous.is_none(),
            "this test must not refresh a rejected attempt"
        );
        let generation = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut headers = HeaderMap::new();
        headers.insert(
            "authorization",
            HeaderValue::from_str(&format!("Bearer loopback-{generation}")).unwrap(),
        );
        Ok(
            AuthenticationAttempt::stateless(headers).with_binding(if self.change_binding {
                format!("loopback-identity-{generation}")
            } else {
                "loopback-identity".to_owned()
            }),
        )
    }
}

#[tokio::test]
async fn continuation_reconnect_or_rotated_headers_sends_full_reduced_history() {
    for rotate_headers in [false, true] {
        let (close_tx, close_rx) = tokio::sync::oneshot::channel();
        let (endpoint, peer) = server(move |listener| {
            let mut first = socket(&listener);
            receive(&mut first);
            success(&mut first);
            if !rotate_headers {
                first.close(None).unwrap();
                close_tx.send(()).unwrap();
                assert!(matches!(first.read(), Ok(Message::Close(_))));
                drop(first);
            }
            let mut fresh = socket(&listener);
            let full = receive(&mut fresh);
            assert_eq!(full["input"].as_array().unwrap().len(), 5);
            assert_canonical_output(&full, "opaque", json!({"q":1}));
            assert_eq!(full["input"][0]["role"], "user");
            assert_eq!(
                full["input"][4],
                json!({"type":"function_call_output", "call_id":"call-1", "output":"found"})
            );
            success_id(&mut fresh, "resp-fresh");
        });
        let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket);
        if rotate_headers {
            cfg = cfg.with_authentication_provider(RotatingInitialAuth {
                calls: std::sync::atomic::AtomicUsize::new(0),
                change_binding: false,
            });
        }
        let mut session = socket_session(cfg).await;
        let mut request = request();
        let mut turn = session.begin_turn(request.clone(), None).await.unwrap();
        append_completed(&mut turn, &mut request).await;
        append_tool_result(&mut request);
        if !rotate_headers {
            tokio::time::timeout(WAIT, close_rx).await.unwrap().unwrap();
            // Synchronize receipt of the peer's Close, not a sleep or a race
            // against send's nonblocking boundary check. Leave the completed
            // checkpoint on the closed connection for normal checkout to reject.
            let mut connection = session.websocket.lock().unwrap().idle.take().unwrap();
            let frame = tokio::time::timeout(WAIT, connection.stream.next())
                .await
                .unwrap();
            assert!(matches!(frame, Some(Ok(Message::Close(_)))));
            connection.stream.flush().await.unwrap();
            assert!(
                tokio::time::timeout(WAIT, connection.stream.next())
                    .await
                    .unwrap()
                    .is_none()
            );
            assert!(connection.checkpoint.as_ref().unwrap().completed);
            session.websocket.lock().unwrap().idle = Some(connection);
        }
        let mut next = session.begin_turn(request, None).await.unwrap();
        finished(&drain(&mut next).await.unwrap());
        peer.join().unwrap();
    }
}

#[tokio::test]
async fn continuation_changed_binding_reconnects_with_full_text_history() {
    let (endpoint, peer) = server(|listener| {
        let mut first = socket(&listener);
        receive(&mut first);
        // Text-only output has no authentication-bound protected metadata.
        for line in SUCCESS
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .take(7)
        {
            first.send(Message::Text(line.into())).unwrap();
        }
        first
            .send(Message::Text(
                json!({"type":"response.completed", "sequence_number":8,
            "response":{"id":"resp-1", "model":"gpt-test", "status":"completed"}})
                .to_string()
                .into(),
            ))
            .unwrap();
        let mut fresh = socket(&listener);
        let full = receive(&mut fresh);
        assert_eq!(
            full["input"],
            json!([
                {"type":"message", "role":"user", "content":[{"type":"input_text", "text":"hello"}]},
                {"type":"message", "role":"assistant", "content":[{"type":"output_text", "text":"hello"}]},
                {"type":"message", "role":"user", "content":[{"type":"input_text", "text":"next"}]}
            ])
        );
        success_id(&mut fresh, "resp-2");
    });
    let cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket).with_authentication_provider(
        RotatingInitialAuth {
            calls: std::sync::atomic::AtomicUsize::new(0),
            change_binding: true,
        },
    );
    let mut session = socket_session(cfg).await;
    let mut request = request();
    let mut turn = session.begin_turn(request.clone(), None).await.unwrap();
    let events = drain(&mut turn).await.unwrap();
    finished(&events);
    for event in events {
        if let ModelTurnEvent::Finished(result) = event {
            request.transcript.extend(result.output_items);
        }
    }
    request
        .transcript
        .push(Arc::new(Item::text(ItemKind::User, "next")));
    let mut next = session.begin_turn(request, None).await.unwrap();
    finished(&drain(&mut next).await.unwrap());
    peer.join().unwrap();
}

#[tokio::test]
async fn interrupted_missing_previous_backoff_releases_session_without_replay() {
    use std::future::Future;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::task::Poll;

    for cancel in [false, true] {
        let (resume_tx, resume_rx) = std::sync::mpsc::channel();
        let (checked_tx, checked_rx) = tokio::sync::oneshot::channel();
        let (endpoint, peer) = server(move |listener| {
            let mut ws = socket(&listener);
            receive(&mut ws);
            success(&mut ws);
            let incremental = receive_continuation(&mut ws);
            assert_eq!(incremental["previous_response_id"], "resp-1");
            assert_eq!(incremental["input"].as_array().unwrap().len(), 1);
            missing_previous(&mut ws);
            assert!(ws.read().is_err(), "rejected socket must be discarded");
            // The client signals only after interrupting the suspended backoff.
            // No recovery connection may have been opened in the meantime.
            resume_rx.recv_timeout(WAIT).unwrap();
            assert_eq!(
                listener.accept().unwrap_err().kind(),
                std::io::ErrorKind::WouldBlock
            );
            checked_tx.send(()).unwrap();
            let mut fresh = socket(&listener);
            let full = receive(&mut fresh);
            let input = full["input"].as_array().unwrap();
            assert_eq!(input.len(), 6);
            assert_eq!(input[0]["content"][0]["text"], "hello");
            assert_eq!(input[2]["type"], "reasoning");
            assert_eq!(input[2]["encrypted_content"], "opaque");
            assert_eq!(input[4], incremental["input"][0]);
            assert_eq!(input[5]["content"][0]["text"], "after interrupted recovery");
            success_id(&mut fresh, "fresh-after-interruption");
        });
        let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket);
        let resilience = cfg.resilience.as_mut().unwrap();
        resilience.max_retries = 1;
        // Never wait for this duration: an observed Scheduled event followed by
        // Poll::Pending proves suspension, without sleep-based timing assertions.
        resilience.initial_backoff = Duration::from_secs(3600);
        resilience.max_backoff = Duration::from_secs(3600);
        resilience.retry_budget = Duration::from_secs(7200);
        let mut session = socket_session(cfg).await;
        let mut history = request();
        let mut first = session.begin_turn(history.clone(), None).await.unwrap();
        append_completed(&mut first, &mut history).await;
        append_tool_result(&mut history);

        let scheduled = Arc::new(AtomicBool::new(false));
        let observed = scheduled.clone();
        session.set_retry_observer(Some(Arc::new(move |event: ProviderRetryEvent| {
            if let ProviderRetryEvent::Scheduled(progress) = event {
                assert_eq!(progress.accounting.attempts, 1);
                assert_eq!(progress.accounting.completed_backoff, Duration::ZERO);
                assert!(!progress.next_delay.is_zero());
                assert!(!observed.swap(true, Ordering::SeqCst));
            }
        })));
        let controller = agentkit_core::CancellationController::new();
        let cancellation = controller.handle().checkpoint();
        let mut interrupted = session.begin_turn(history.clone(), None).await.unwrap();
        let mut pending = Box::pin(interrupted.next_event(Some(&cancellation)));
        tokio::time::timeout(
            WAIT,
            futures_util::future::poll_fn(|cx| {
                assert!(pending.as_mut().poll(cx).is_pending());
                if scheduled.load(Ordering::SeqCst) {
                    Poll::Ready(())
                } else {
                    Poll::Pending
                }
            }),
        )
        .await
        .unwrap();
        if cancel {
            controller.interrupt();
            assert!(matches!(pending.await, Err(LoopError::Cancelled)));
            // Cancellation finalizes the lease even while the owned turn lives.
            assert!(interrupted.next_event(None).await.unwrap().is_none());
        } else {
            drop(pending);
            drop(interrupted);
        }
        resume_tx.send(()).unwrap();
        // Do not open the legitimate next socket until the server has completed
        // its no-replay assertion; channel ordering, not elapsed time, controls it.
        tokio::time::timeout(WAIT, checked_rx)
            .await
            .unwrap()
            .unwrap();
        history.transcript.push(Arc::new(Item::text(
            ItemKind::User,
            "after interrupted recovery",
        )));
        let mut fresh = session.begin_turn(history, None).await.unwrap();
        let events = drain(&mut fresh).await.unwrap();
        finished(&events);
        assert!(events.iter().any(|event| matches!(event,
            ModelTurnEvent::Finished(result)
                if result.response_id.as_deref() == Some("fresh-after-interruption"))));
        peer.join().unwrap();
    }
}

#[test]
fn websocket_proxy_policy_child_process() {
    const ENDPOINT: &str = "AGENTKIT_TEST_WEBSOCKET_PROXY_ENDPOINT";
    if let Ok(endpoint) = std::env::var(ENDPOINT) {
        // Only this child inherits the proxy environment; never mutate process globals.
        tokio::runtime::Runtime::new().unwrap().block_on(async {
            for transport in [
                OpenAIResponsesTransport::WebSocket,
                OpenAIResponsesTransport::Auto,
            ] {
                for no_proxy in [None, Some(false), Some(true)] {
                    let config = config(&endpoint, transport);
                    let config = match no_proxy {
                        Some(value) => config.with_websocket_no_proxy(value),
                        None => config,
                    };
                    // An explicitly direct HTTP client must not silently change the
                    // independent WebSocket client's default proxy policy.
                    let http = Http::new(reqwest::Client::builder().no_proxy().build().unwrap());
                    let adapter = OpenAIResponsesAdapter::with_client(config, http);
                    let mut session = adapter
                        .start_session(SessionConfig::new("proxy-policy"))
                        .await
                        .unwrap();
                    let result = session.begin_turn(request(), None).await;
                    if no_proxy == Some(true) {
                        let mut turn = result.expect("direct WebSocket upgrade must succeed");
                        finished(&drain(&mut turn).await.unwrap());
                    } else {
                        assert!(result.is_err(), "proxy must block the upgrade");
                    }
                }
            }
        });
        return;
    }

    let (endpoint, direct) = server(|listener| {
        for _ in 0..2 {
            let mut ws = socket(&listener);
            receive(&mut ws);
            success(&mut ws);
        }
    });
    let expected_endpoint = endpoint.clone();
    let (proxy, blocked) = server(move |listener| {
        for _ in 0..4 {
            let (headers, _) = http(&listener, "403 Forbidden", "proxy blocked upgrade");
            assert!(headers.starts_with(&format!("GET {expected_endpoint} HTTP/1.1\r\n")));
            assert!(
                headers
                    .to_ascii_lowercase()
                    .contains("upgrade: websocket\r\n")
            );
        }
    });
    let mut child = std::process::Command::new(std::env::current_exe().unwrap());
    child.args([
        "--exact",
        "responses::websocket::tests::websocket_proxy_policy_child_process",
        "--nocapture",
    ]);
    // Clear inherited bypasses and conflicting proxy variables in the child only.
    for key in [
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ] {
        child.env(key, &proxy);
    }
    child.env("NO_PROXY", "").env("no_proxy", "");
    child.env_remove("REQUEST_METHOD");
    let output = child.env(ENDPOINT, endpoint).output().unwrap();
    assert!(
        output.status.success(),
        "proxy policy child failed:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    blocked.join().unwrap();
    direct.join().unwrap();
}

fn private_config(endpoint: &str) -> OpenAIResponsesConfig {
    let base = config(endpoint, OpenAIResponsesTransport::WebSocket);
    OpenAIResponsesConfig::chatgpt_private("gpt-test", Authentication::bearer("loopback-test"))
        .with_endpoint(endpoint)
        .with_transport(OpenAIResponsesTransport::WebSocket)
        .with_resilience(base.resilience.unwrap())
}

#[tokio::test]
#[allow(
    clippy::result_large_err,
    reason = "tungstenite fixes the handshake callback error type"
)]
async fn private_handshake_routes_by_cache_key_and_sends_turn_state_per_message() {
    for key in [None, Some("shared-key")] {
        let (endpoint, peer) = server(move |listener| {
            let mut ws = tungstenite::accept_hdr(
                accept(&listener),
                |request: &tungstenite::handshake::server::Request,
                 mut response: tungstenite::handshake::server::Response| {
                    let headers = request.headers();
                    assert_eq!(headers[X_CODEX_ROUTING_HINT], "model=gpt-test");
                    assert_eq!(headers["session-id"], key.unwrap_or("ws-session"));
                    assert_eq!(headers["thread-id"], "ws-session");
                    assert!(!headers.contains_key(X_CODEX_TURN_STATE));
                    response
                        .headers_mut()
                        .insert(X_CODEX_TURN_STATE, "ws-state".parse().unwrap());
                    Ok(response)
                },
            )
            .unwrap();
            let first = receive(&mut ws);
            assert_eq!(first["client_metadata"][X_CODEX_TURN_STATE], "ws-state");
            success(&mut ws);
            let next = receive_continuation(&mut ws);
            assert_eq!(next["previous_response_id"], "resp-1");
            assert_eq!(next["client_metadata"][X_CODEX_TURN_STATE], "ws-state");
            success_id(&mut ws, "resp-2");
        });
        let adapter = OpenAIResponsesAdapter::new(private_config(&endpoint)).unwrap();
        let mut session = adapter
            .start_session(SessionConfig::new("ws-session"))
            .await
            .unwrap();
        let mut request = request();
        request.session_id = SessionId::new("ws-session");
        request.cache = key.map(|key| PromptCacheRequest::automatic().with_key(key));
        let mut turn = session.begin_turn(request.clone(), None).await.unwrap();
        let events = drain(&mut turn).await.unwrap();
        finished(&events);
        request.transcript.extend(
            events
                .into_iter()
                .find_map(|event| match event {
                    ModelTurnEvent::Finished(result) => Some(result.output_items),
                    _ => None,
                })
                .unwrap(),
        );
        append_tool_result(&mut request);
        let mut turn = session.begin_turn(request, None).await.unwrap();
        finished(&drain(&mut turn).await.unwrap());
        peer.join().unwrap();
    }
}

const STALL: Duration = Duration::from_millis(300);

fn stall_config(endpoint: &str) -> OpenAIResponsesConfig {
    let mut cfg = private_config(endpoint).with_progress_timeouts(Some(STALL), Some(STALL));
    cfg.resilience = Some(ResilienceConfig {
        max_retries: 1,
        retry_budget: WAIT,
        attempt_timeout: Some(Duration::from_secs(4)),
        stream_idle_timeout: Some(Duration::from_secs(4)),
        initial_backoff: Duration::ZERO,
        max_backoff: Duration::ZERO,
    });
    cfg
}
fn created(ws: &mut Socket) {
    ws.send(Message::Text(
        r#"{"type":"response.created","sequence_number":1,"response":{"id":"stalled","model":"gpt-test"}}"#.into(),
    ))
    .unwrap();
}
// Keeps a stalled socket busy with non-progress traffic until the client drops it.
fn keepalive_until_closed(ws: &mut Socket) {
    let start = Instant::now();
    while start.elapsed() < WAIT {
        let sent = ws
            .send(Message::Text(r#"{"type":"keepalive"}"#.into()))
            .and_then(|()| {
                ws.send(Message::Text(
                    r#"{"type":"codex.rate_limits","primary":{"used_percent":1}}"#.into(),
                ))
            });
        if sent.is_err() {
            return;
        }
        thread::sleep(Duration::from_millis(20));
    }
    panic!("client kept a stalled socket open");
}
fn no_connection_within(listener: &TcpListener, wait: Duration) {
    thread::sleep(wait);
    assert!(
        listener
            .accept()
            .is_err_and(|e| e.kind() == std::io::ErrorKind::WouldBlock),
        "unexpected retry connection"
    );
}

#[tokio::test]
async fn non_progress_traffic_stalls_attempt_and_retries_full_request_on_fresh_socket() {
    for accepted in [false, true] {
        let (endpoint, peer) = server(move |listener| {
            let mut first = socket(&listener);
            let original = receive(&mut first);
            if accepted {
                created(&mut first);
            }
            keepalive_until_closed(&mut first);
            let mut second = socket(&listener);
            assert_eq!(receive(&mut second), original);
            success(&mut second);
        });
        let mut session = socket_session(stall_config(&endpoint)).await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        finished(&drain(&mut turn).await.unwrap());
        peer.join().unwrap();
    }
}

#[tokio::test]
async fn ambiguous_delivery_without_store_false_blocks_loop_recovery() {
    for (store, cause) in [
        (Some(true), ProviderFailureReason::Transport),
        (None, ProviderFailureReason::IdleTimeout),
    ] {
        let (endpoint, peer) = server(move |listener| {
            let mut ws = socket(&listener);
            receive(&mut ws);
            if cause == ProviderFailureReason::IdleTimeout {
                keepalive_until_closed(&mut ws);
            }
            drop(ws);
            no_connection_within(&listener, Duration::from_millis(300));
        });
        let mut cfg = stall_config(&endpoint);
        cfg.request_policy.store = store;
        let mut session = socket_session(cfg).await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        let error = drain(&mut turn).await.unwrap_err();
        let failure = error.provider_failure().unwrap();
        assert_eq!(failure.reason, ProviderFailureReason::ReplayUnsafe);
        assert_eq!(failure.accounting.attempts, 1);
        assert_eq!(failure.last_attempt_reason, Some(cause));
        peer.join().unwrap();
    }
}

#[tokio::test]
async fn silent_socket_after_send_is_retried_on_fresh_socket() {
    let (endpoint, peer) = server(|listener| {
        let mut first = socket(&listener);
        receive(&mut first);
        let mut second = socket(&listener);
        receive(&mut second);
        success(&mut second);
        drop(first);
    });
    let mut session = socket_session(stall_config(&endpoint)).await;
    let start = Instant::now();
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    finished(&drain(&mut turn).await.unwrap());
    assert!(start.elapsed() >= STALL);
    peer.join().unwrap();
}

#[tokio::test]
async fn stall_after_visible_output_fails_without_retry() {
    let (endpoint, peer) = server(|listener| {
        let mut ws = socket(&listener);
        receive(&mut ws);
        for line in SUCCESS
            .replace("resp-1", "stalled")
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .take(4)
        {
            ws.send(Message::Text(line.into())).unwrap();
        }
        keepalive_until_closed(&mut ws);
        no_connection_within(&listener, Duration::from_millis(500));
    });
    let mut session = socket_session(stall_config(&endpoint)).await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    let error = drain(&mut turn).await.unwrap_err();
    assert_eq!(
        error.provider_failure().unwrap().reason,
        ProviderFailureReason::Stopped(StopReason::OutputIrrevocable)
    );
    peer.join().unwrap();
}

#[tokio::test]
async fn lost_socket_after_visible_output_supersedes_and_resends_when_opted_in() {
    for stalled in [true, false] {
        let (endpoint, peer) = server(move |listener| {
            let mut first = socket(&listener);
            let original = receive(&mut first);
            for line in SUCCESS
                .replace("resp-1", "lost")
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .take(4)
            {
                first.send(Message::Text(line.into())).unwrap();
            }
            if stalled {
                keepalive_until_closed(&mut first);
            } else {
                drop(first);
            }
            let mut second = socket(&listener);
            assert_eq!(receive(&mut second), original);
            success(&mut second);
        });
        let adapter = OpenAIResponsesAdapter::new(stall_config(&endpoint)).unwrap();
        let mut session = adapter
            .start_session(SessionConfig::new("session").with_response_attempt_supersession())
            .await
            .unwrap();
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        let events = drain(&mut turn).await.unwrap();
        let superseded = events
            .iter()
            .position(|event| matches!(event, ModelTurnEvent::ResponseAttemptSuperseded))
            .expect("visible attempt was not superseded");
        assert!(
            events[superseded..]
                .iter()
                .any(|event| matches!(event, ModelTurnEvent::Finished(_)))
        );
        peer.join().unwrap();
    }
}

#[test]
fn both_responses_profiles_leave_progress_deadlines_opt_in() {
    for cfg in [
        OpenAIResponsesConfig::new("loopback-test", "gpt-test"),
        OpenAIResponsesConfig::chatgpt_private("gpt-test", Authentication::bearer("loopback-test")),
    ] {
        assert_eq!(cfg.first_progress_timeout, None);
        assert_eq!(cfg.progress_gap_timeout, None);
    }
}

#[tokio::test]
async fn control_and_data_frames_share_the_attempt_wire_budget() {
    let data_bytes: usize = SUCCESS
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(str::len)
        .sum();
    // Two empty control frames occupy four bytes. Allow the exact boundary,
    // then reject the same exchange one byte below it with ample turn budget.
    for allowance in [4, 3] {
        let (endpoint, peer) = server(|listener| {
            let mut ws = socket(&listener);
            receive(&mut ws);
            ws.send(Message::Ping(Default::default())).unwrap();
            assert!(matches!(ws.read().unwrap(), Message::Pong(_)));
            ws.send(Message::Pong(Default::default())).unwrap();
            success(&mut ws);
        });
        let mut cfg = private_config(&endpoint);
        cfg.limits.max_attempt_bytes = data_bytes + allowance;
        cfg.limits.max_text_bytes = data_bytes;
        let mut session = socket_session(cfg).await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        let result = drain(&mut turn).await;
        if allowance == 4 {
            finished(&result.unwrap());
        } else {
            assert_eq!(
                result.unwrap_err().provider_failure().unwrap().reason,
                ProviderFailureReason::Stopped(StopReason::OutputIrrevocable)
            );
        }
        peer.join().unwrap();
    }
}

#[tokio::test]
async fn server_heartbeats_keep_an_attempt_alive_without_model_output() {
    let (endpoint, peer) = server(|listener| {
        let mut ws = socket(&listener);
        receive(&mut ws);
        let mut events = SUCCESS
            .lines()
            .filter_map(|line| line.strip_prefix("data: "));
        ws.send(Message::Text(events.next().unwrap().into()))
            .unwrap();
        // Each kind alone must sustain the same stream past its idle timeout.
        for heartbeat in [
            Message::Ping(Default::default()),
            Message::Pong(Default::default()),
            Message::Text(r#"{"type":"keepalive"}"#.into()),
        ] {
            for _ in 0..6 {
                thread::sleep(STALL / 4);
                ws.send(heartbeat.clone()).unwrap();
                if matches!(heartbeat, Message::Ping(_)) {
                    assert!(matches!(ws.read().unwrap(), Message::Pong(_)));
                }
            }
        }
        for line in events {
            ws.send(Message::Text(line.into())).unwrap();
        }
    });
    let cfg = private_config(&endpoint).with_resilience(ResilienceConfig {
        max_retries: 0,
        stream_idle_timeout: Some(STALL),
        attempt_timeout: None,
        ..ResilienceConfig::unbounded()
    });
    let mut session = socket_session(cfg).await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    finished(&drain(&mut turn).await.unwrap());
    peer.join().unwrap();
}

#[tokio::test]
async fn slow_progressing_stream_outlives_progress_gap() {
    let (endpoint, peer) = server(|listener| {
        let mut ws = socket(&listener);
        receive(&mut ws);
        for line in SUCCESS
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
        {
            thread::sleep(STALL / 2);
            ws.send(Message::Text(r#"{"type":"keepalive"}"#.into()))
                .unwrap();
            ws.send(Message::Text(line.into())).unwrap();
        }
        no_connection_within(&listener, Duration::from_millis(100));
    });
    let mut session = socket_session(stall_config(&endpoint)).await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    let start = Instant::now();
    finished(&drain(&mut turn).await.unwrap());
    assert!(start.elapsed() > STALL * 2);
    peer.join().unwrap();
}

#[tokio::test]
async fn websocket_context_length_rejection_is_typed_and_payload_free() {
    for private in [false, true] {
        let (endpoint, peer) = server(|listener| {
            let mut ws = socket(&listener);
            receive(&mut ws);
            ws.send(Message::Text(r#"{"type":"error","error":{"code":"context_length_exceeded","message":"SECRET-PROMPT"}}"#.into())).unwrap();
            assert!(
                matches!(ws.read(), Err(_) | Ok(Message::Close(_))),
                "context rejection must not resend on the socket"
            );
            no_connection_within(&listener, Duration::from_millis(100));
        });
        let mut cfg = if private {
            private_config(&endpoint)
        } else {
            config(&endpoint, OpenAIResponsesTransport::WebSocket)
        };
        cfg.resilience.as_mut().unwrap().max_retries = 2;
        let mut session = socket_session(cfg).await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        let error = drain(&mut turn).await.unwrap_err();
        let failure = error.provider_failure().unwrap();
        assert_eq!(failure.accounting.attempts, 1);
        assert_eq!(failure.reason, ProviderFailureReason::ResponseFailed);
        assert_eq!(
            failure.upstream.code,
            UpstreamErrorKind::ContextLengthExceeded
        );
        assert_eq!(
            failure.route,
            if private {
                ProviderRoute::OpenAiChatGptResponses
            } else {
                ProviderRoute::OpenAiResponses
            }
        );
        assert!(!format!("{error:?} {error}").contains("SECRET-PROMPT"));
        drop(turn);
        drop(session);
        peer.join().unwrap();
    }
}

#[tokio::test]
async fn unbounded_private_websocket_recovers_unclassified_response_failure() {
    let (endpoint, peer) = server(|listener| {
        let mut first = socket(&listener);
        let original = receive(&mut first);
        created(&mut first);
        first
            .send(Message::Text(
                json!({
                    "type":"response.failed", "sequence_number":2,
                    "response":{"id":"stalled", "error":{"code":"unknown_error"}}
                })
                .to_string()
                .into(),
            ))
            .unwrap();
        let mut replacement = socket(&listener);
        assert_eq!(receive(&mut replacement), original);
        success(&mut replacement);
    });
    let cfg = private_config(&endpoint)
        .with_websocket_no_proxy(true)
        .with_resilience(ResilienceConfig {
            initial_backoff: Duration::ZERO,
            max_backoff: Duration::ZERO,
            ..ResilienceConfig::unbounded()
        });
    let mut session = socket_session(cfg).await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    finished(&drain(&mut turn).await.unwrap());
    assert_eq!(turn.context.recovery.accounting().attempts, 2);
    peer.join().unwrap();
}

#[tokio::test]
async fn unbounded_websocket_recovers_disconnects_and_idle_on_fresh_sockets() {
    let (endpoint, peer) = server(move |listener| {
        let mut first = socket(&listener);
        let original = receive(&mut first);
        first.close(None).unwrap();
        let mut second = socket(&listener);
        assert_eq!(receive(&mut second), original);
        created(&mut second);
        drop(second);
        let mut stalled = socket(&listener);
        assert_eq!(receive(&mut stalled), original);
        for line in SUCCESS
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .take(4)
        {
            stalled.send(Message::Text(line.into())).unwrap();
        }
        // A final heartbeat resets the idle timer but must not disable it.
        stalled.send(Message::Ping(Default::default())).unwrap();
        assert!(matches!(stalled.read().unwrap(), Message::Pong(_)));
        let mut replacement = socket(&listener);
        assert_eq!(receive(&mut replacement), original);
        success(&mut replacement);
    });
    let cfg =
        config(&endpoint, OpenAIResponsesTransport::WebSocket).with_resilience(ResilienceConfig {
            stream_idle_timeout: Some(STALL),
            initial_backoff: Duration::ZERO,
            max_backoff: Duration::ZERO,
            ..ResilienceConfig::unbounded()
        });
    let mut session = OpenAIResponsesAdapter::new(cfg)
        .unwrap()
        .start_session(SessionConfig::new("session").with_response_attempt_supersession())
        .await
        .unwrap();
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    let events = drain(&mut turn).await.unwrap();
    finished(&events);
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ModelTurnEvent::ResponseAttemptSuperseded))
            .count(),
        1
    );
    assert_eq!(turn.context.recovery.accounting().attempts, 4);
    peer.join().unwrap();
}

#[tokio::test]
async fn upstream_failures_resend_the_full_request_on_a_fresh_socket() {
    fn frame(value: Value) -> Message {
        Message::Text(value.to_string().into())
    }
    // Sent on an accepted, invisible response unless noted otherwise.
    fn failure(case: &str) -> Message {
        let mut failed = transient_response_failed(false);
        match case {
            // Sent by OpenAI when a socket reaches its 60-minute lifetime.
            "connection_limit" => {
                return frame(json!({"type":"error","status":400,"error":{
                    "type":"invalid_request_error",
                    "code":"websocket_connection_limit_reached",
                    "message":"Responses websocket connection limit reached (60 minutes)."
                }}));
            }

            "mismatched_id" => failed["response"]["id"] = json!("another-response"),
            "regressed_sequence" => failed["sequence_number"] = json!(1),
            "malformed_sequence" => failed["sequence_number"] = json!("invalid"),
            "malformed_json" => return Message::Text("{".into()),
            "binary" => return Message::Binary(vec![1].into()),
            code => {
                return Message::Close(Some(tungstenite::protocol::CloseFrame {
                    code: CloseCode::from(code.parse::<u16>().unwrap()),
                    reason: "rejected".into(),
                }));
            }
        }
        frame(failed)
    }
    for case in [
        "connection_limit",
        "mismatched_id",
        "regressed_sequence",
        "malformed_sequence",
        "malformed_json",
        "binary",
        "1000",
        "1002",
        "1003",
        "1007",
        "1008",
        "1009",
        "1011",
        "4000",
    ] {
        for (reused, accepted) in [(false, false), (false, true), (true, false), (true, true)] {
            let (endpoint, peer) = server(move |listener| {
                let mut ws = socket(&listener);
                if reused {
                    receive(&mut ws);
                    success(&mut ws);
                }
                let original = receive(&mut ws);
                if accepted {
                    created(&mut ws);
                }
                ws.send(failure(case)).unwrap();
                let mut retry = socket(&listener);
                assert_eq!(receive(&mut retry), original, "{case}");
                success(&mut retry);
            });
            let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket);
            cfg.profile = OpenAIResponsesProfile::ChatGptPrivate;
            cfg.request_policy.store = Some(false);
            cfg.resilience.as_mut().unwrap().max_retries = 1;
            let mut session = socket_session(cfg).await;
            for _ in 0..=usize::from(reused) {
                let mut turn = session.begin_turn(request(), None).await.unwrap();
                let events = drain(&mut turn)
                    .await
                    .unwrap_or_else(|e| panic!("{case} reused={reused} accepted={accepted}: {e}"));
                finished(&events);
            }
            peer.join().unwrap();
        }
    }
}

#[tokio::test]
async fn oversized_frames_stop_with_a_finite_wire_budget() {
    let (endpoint, peer) = server(|listener| {
        let mut ws = socket(&listener);
        receive(&mut ws);
        ws.send(Message::Text("x".repeat(64 * 1024).into()))
            .unwrap();
    });
    let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket)
        .with_resilience(ResilienceConfig::unbounded());
    cfg.limits.max_text_bytes = 16 * 1024;
    cfg.limits.max_attempt_bytes = 16 * 1024;
    cfg.limits.max_wire_bytes = 128 * 1024;
    let mut session = socket_session(cfg).await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    let error = drain(&mut turn).await.unwrap_err();
    assert_eq!(
        error.provider_failure().unwrap().reason,
        ProviderFailureReason::Stopped(StopReason::TransferLimit)
    );
    assert_eq!(turn.context.recovery.accounting().attempts, 1);
    peer.join().unwrap();
}

#[tokio::test]
async fn oversized_frames_retry_on_a_fresh_socket() {
    let (endpoint, peer) = server(|listener| {
        let mut ws = socket(&listener);
        receive(&mut ws);
        ws.send(Message::Text("x".repeat(64 * 1024).into()))
            .unwrap();
        let mut fresh = socket(&listener);
        receive(&mut fresh);
        success(&mut fresh);
    });
    let mut cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket)
        .with_resilience(ResilienceConfig::unbounded());
    cfg.limits.max_text_bytes = 16 * 1024;
    cfg.limits.max_attempt_bytes = 16 * 1024;
    let mut session = socket_session(cfg).await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    finished(&drain(&mut turn).await.unwrap());
    assert_eq!(turn.context.recovery.accounting().attempts, 2);
    peer.join().unwrap();
}

#[tokio::test]
async fn rejected_oauth_grant_and_builder_errors_are_not_disconnects() {
    struct OAuth(String);
    #[async_trait]
    impl AuthenticationProvider for OAuth {
        async fn authenticate(
            &self,
            _: Option<&AuthenticationAttempt>,
        ) -> Result<AuthenticationAttempt, HttpError> {
            let response = reqwest::Client::builder()
                .no_proxy()
                .build()
                .unwrap()
                .get(&self.0)
                .send()
                .await
                .and_then(reqwest::Response::error_for_status);
            Err(HttpError::request(response.unwrap_err()))
        }
    }
    let (endpoint, peer) = server(|listener| {
        http(&listener, "401 Unauthorized", "");
    });
    for url in [endpoint.clone(), "relative".into()] {
        let mut cfg = config(&endpoint, OpenAIResponsesTransport::Http)
            .with_authentication_provider(OAuth(url));
        cfg.resilience.as_mut().unwrap().max_retries = 1;
        let mut session = socket_session(cfg).await;
        let error = session.begin_turn(request(), None).await.err().unwrap();
        let failure = error.provider_failure().unwrap();
        assert_eq!(failure.reason, ProviderFailureReason::Authentication);
        assert_eq!(failure.accounting.attempts, 0);
    }
    peer.join().unwrap();
}

#[tokio::test]
async fn stored_http_post_is_not_replayed_if_headers_are_lost() {
    let (endpoint, peer) = server(|listener| {
        let mut connection = accept(&listener);
        let mut prefix = [0; 5];
        connection.read_exact(&mut prefix).unwrap();
        assert_eq!(&prefix, b"POST ");
        drop(connection);
        no_connection_within(&listener, HEDGE * 2);
    });
    let mut cfg = config(&endpoint, OpenAIResponsesTransport::Http);
    cfg.request_policy.store = Some(true);
    cfg.resilience.as_mut().unwrap().max_retries = 1;
    let mut session = socket_session(cfg).await;
    let error = session.begin_turn(request(), None).await.err().unwrap();
    assert_eq!(
        error.provider_failure().unwrap().reason,
        ProviderFailureReason::ReplayUnsafe
    );
    assert_eq!(error.provider_failure().unwrap().accounting.attempts, 1);
    peer.join().unwrap();
}

#[tokio::test]
async fn opt_in_rejections_honor_private_delays_on_both_transports() {
    use agentkit_core::CancellationController;

    for transport in [
        OpenAIResponsesTransport::Http,
        OpenAIResponsesTransport::Auto,
    ] {
        for (response, status, expected) in [
            ("429 Throttled\r\nRetry-After: 3600", 429, 600),
            (
                "429 Throttled\r\nRetry-After: 90\r\nx-ratelimit-reset-tokens: 30s",
                429,
                90,
            ),
            (
                "429 Throttled\r\nratelimit-reset: 120\r\nx-ratelimit-reset-tokens: 1s",
                429,
                120,
            ),
            (
                "429 Throttled\r\nx-rate-limit-reset: 180\r\nx-ratelimit-reset-tokens: 1s",
                429,
                180,
            ),
            ("530 Origin Error\r\nRetry-After: 120", 530, 120),
            (
                "429 Throttled\r\nx-ratelimit-reset-requests: 10s\r\nx-ratelimit-reset-tokens: 1m30s",
                429,
                90,
            ),
            ("429 Throttled\r\nx-ratelimit-reset-tokens: 1h", 429, 600),
        ] {
            let (endpoint, peer) = server(move |listener| {
                let (headers, _) = http(
                    &listener,
                    response,
                    r#"{"error":{"code":"rate_limit_exceeded", "message":"private-message"}}"#,
                );
                let method = if transport == OpenAIResponsesTransport::Http {
                    "POST "
                } else {
                    "GET "
                };
                assert!(headers.starts_with(method));
            });
            let config = private_config(&endpoint)
                .with_transport(transport)
                .with_websocket_no_proxy(true)
                .with_resilience(ResilienceConfig::unbounded());
            let client = Http::new(reqwest::Client::builder().no_proxy().build().unwrap());
            let mut session = OpenAIResponsesAdapter::with_client(config, client)
                .start_session(SessionConfig::new("session"))
                .await
                .unwrap();
            let controller = CancellationController::new();
            let cancellation = controller.handle().checkpoint();
            let (tx, events) = std::sync::mpsc::channel();
            session.set_retry_observer(Some(Arc::new(move |event| {
                if let ProviderRetryEvent::Scheduled(progress) = event {
                    tx.send(progress).unwrap();
                    controller.interrupt();
                }
            })));
            let result =
                tokio::time::timeout(WAIT, session.begin_turn(request(), Some(&cancellation)))
                    .await
                    .unwrap();
            assert!(matches!(result, Err(LoopError::Cancelled)));
            let progress = events.try_recv().unwrap();
            assert_eq!(progress.upstream.http_status, Some(status));
            assert_eq!(progress.next_delay, Duration::from_secs(expected));
            assert_eq!(progress.accounting.attempts, 1);
            assert!(!format!("{progress:?}").contains("private-message"));
            peer.join().unwrap();
        }
    }
}

#[test]
fn stale_check_borrows_strings_preserves_null_precedence_and_validates_skipped_fields() {
    let mut completed = BTreeSet::new();
    completed.insert("resp-old".to_owned());

    // Borrowed string check.
    let parsed: StaleCheck<'_> =
        serde_json::from_str(r#"{"response":{"id":"resp-old"},"response_id":"resp-other"}"#)
            .unwrap();
    let Some(StaleIdField::Value(id)) = parsed.response.map(|r| r.id) else {
        panic!("expected nested response.id");
    };
    assert!(matches!(id.0, std::borrow::Cow::Borrowed("resp-old")));

    // Explicit `response.id: null` must shadow `response_id` (matching Value::pointer precedence).
    assert!(
        !check_stale_frame(
            r#"{"response":{"id":null},"response_id":"resp-old"}"#,
            &completed
        )
        .unwrap()
    );
    assert!(check_stale_frame(r#"{"response_id":"resp-old"}"#, &completed).unwrap());

    // Positional array must not match as a stale object.
    assert!(serde_json::from_str::<StaleCheck<'_>>(r#"["resp-old",null]"#).is_err());
    assert!(!check_stale_frame(r#"["resp-old",null]"#, &completed).unwrap());

    // Out-of-range skipped number must still be rejected as invalid WebSocket JSON.
    assert!(check_stale_frame(r#"{"response_id":"resp-new","extra":1e400}"#, &completed).is_err());
}

#[test]
fn upgrade_client_does_not_pool_rejected_keep_alive_connection_across_runtimes() {
    let (endpoint, peer) = server(|listener| {
        // First connection: reject with keep-alive and hold open briefly so a pooled
        // client would try to reuse it on the second runtime.
        let mut first_stream = accept(&listener);
        let mut req = vec![0u8; 4096];
        let _ = first_stream.read(&mut req);
        first_stream
            .write_all(
                b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
            )
            .unwrap();
        first_stream.flush().unwrap();

        // Second connection: accept WebSocket upgrade on a fresh TCP socket and finish a turn.
        let mut ws = socket(&listener);
        let _ = ws.read().unwrap();
        for event in SUCCESS.split("\n\n").filter(|e| !e.trim().is_empty()) {
            let data = event
                .lines()
                .find_map(|line| line.strip_prefix("data: "))
                .unwrap();
            ws.send(tungstenite::Message::Text(data.into())).unwrap();
        }
        ws.close(None).ok();
        drop(first_stream);
    });

    let config = OpenAIResponsesConfig::new("test-key", "gpt-test")
        .with_endpoint(endpoint)
        .with_transport(OpenAIResponsesTransport::WebSocket)
        .with_websocket_no_proxy(true)
        .with_resilience(ResilienceConfig::no_retries());
    let client = Http::new(reqwest::Client::builder().no_proxy().build().unwrap());
    let adapter = OpenAIResponsesAdapter::with_client(config, client);

    // First current-thread runtime receives the keep-alive rejection and stays parked.
    let first_rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let first_err = first_rt.block_on(async {
        let mut session = adapter
            .start_session(SessionConfig::new("session-1"))
            .await
            .unwrap();
        tokio::time::timeout(WAIT, session.begin_turn(request(), None))
            .await
            .unwrap()
    });
    assert!(first_err.is_err());

    // Second current-thread runtime must open a fresh socket rather than hanging on
    // a pooled connection driven by the parked first runtime.
    let second_rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let ok = second_rt.block_on(async {
        let mut session = adapter
            .start_session(SessionConfig::new("session-2"))
            .await
            .unwrap();
        let mut turn = tokio::time::timeout(WAIT, session.begin_turn(request(), None))
            .await
            .unwrap()
            .unwrap();
        while let Some(ev) = tokio::time::timeout(WAIT, turn.next_event(None))
            .await
            .unwrap()
            .unwrap()
        {
            if matches!(ev, ModelTurnEvent::Finished(_)) {
                return true;
            }
        }
        false
    });
    assert!(ok);
    drop(first_rt);
    peer.join().unwrap();
}

#[tokio::test]
async fn continuation_checkpoint_handles_reordered_terminal_output_keys() {
    let (endpoint, peer) = server(move |listener| {
        let mut ws = socket(&listener);
        receive(&mut ws);
        let frames = [
            r#"{"type":"response.created","sequence_number":1,"response":{"id":"resp-1","model":"gpt-test"}}"#,
            r#"{"type":"response.output_item.added","sequence_number":2,"output_index":0,"item":{"id":"msg-1","type":"message"}}"#,
            r#"{"type":"response.content_part.added","sequence_number":3,"item_id":"msg-1","output_index":0,"content_index":0,"part":{"type":"output_text"}}"#,
            r#"{"type":"response.output_text.delta","sequence_number":4,"item_id":"msg-1","output_index":0,"content_index":0,"delta":"hello"}"#,
            r#"{"type":"response.output_text.done","sequence_number":5,"item_id":"msg-1","output_index":0,"content_index":0,"text":"hello"}"#,
            r#"{"type":"response.content_part.done","sequence_number":6,"item_id":"msg-1","output_index":0,"content_index":0,"part":{"type":"output_text","text":"hello"}}"#,
            r#"{"type":"response.output_item.done","sequence_number":7,"output_index":0,"item":{"type":"message","id":"msg-1","role":"assistant","content":[{"type":"output_text","text":"hello"}]}}"#,
            // Same JSON object with reordered top-level and nested object keys.
            r#"{"type":"response.completed","sequence_number":8,"response":{"id":"resp-1","model":"gpt-test","status":"completed","output":[{"content":[{"text":"hello","type":"output_text"}],"role":"assistant","id":"msg-1","type":"message"}],"usage":{"input_tokens":3,"output_tokens":5}}}"#,
        ];
        for frame in frames {
            ws.send(Message::Text(frame.into())).unwrap();
        }

        let next = receive_continuation(&mut ws);
        assert_eq!(next["previous_response_id"], "resp-1");
        assert_eq!(next["input"].as_array().unwrap().len(), 1);
        success_id(&mut ws, "resp-2");
    });

    let cfg = config(&endpoint, OpenAIResponsesTransport::WebSocket);
    let mut session = socket_session(cfg).await;
    let mut request = request();
    let mut turn = session.begin_turn(request.clone(), None).await.unwrap();
    let events = drain(&mut turn).await.unwrap();
    let Some(ModelTurnEvent::Finished(result)) = events.into_iter().last() else {
        panic!("expected Finished event");
    };
    request.transcript.extend(result.output_items);
    {
        let state = session.websocket.lock().unwrap();
        let checkpoint = state.idle.as_ref().unwrap().checkpoint.as_ref().unwrap();
        assert!(checkpoint.completed);
        assert!(checkpoint.raw_output.is_empty());
        assert_eq!(checkpoint.raw_output_bytes, 0);
    }
    request
        .transcript
        .push(Arc::new(Item::text(ItemKind::User, "follow-up")));
    let mut next = session.begin_turn(request, None).await.unwrap();
    finished(&drain(&mut next).await.unwrap());
    peer.join().unwrap();
}

#[test]
fn zeroizing_value_scrubs_full_payload_tree() {
    let mut value = json!({
        "type": "response.create",
        "input": [
            {"role": "user", "content": "secret prompt"},
            {"type": "function_call", "arguments": "{\"token\":\"abc\"}"},
            {"type": "reasoning", "encrypted_content": "opaque"}
        ],
        "nested": [[1, true, "deep"]]
    });
    assert!(PackedItems::encode(&[value.clone()], 32).is_none());
    zeroize_value(&mut value);
    assert!(value.is_null());
}

const HEDGE: Duration = Duration::from_millis(100);

fn hedge_config(endpoint: &str) -> OpenAIResponsesConfig {
    let mut cfg = stall_config(endpoint)
        .with_progress_timeouts(Some(WAIT), Some(WAIT))
        .with_hedge_delay(Some(HEDGE));
    cfg.resilience.as_mut().unwrap().max_retries = 1;
    cfg
}
async fn socket_session(cfg: OpenAIResponsesConfig) -> OpenAIResponsesSession {
    OpenAIResponsesAdapter::new(cfg)
        .unwrap()
        .start_session(SessionConfig::new("session"))
        .await
        .unwrap()
}
// What a stuck response sends: accepted, in progress, then nothing but pings.
fn stuck(ws: &mut Socket) {
    created(ws);
    ws.send(Message::Text(
        r#"{"type":"response.in_progress","sequence_number":2,"response":{"id":"stalled"}}"#.into(),
    ))
    .unwrap();
}
fn ping_for(ws: &mut Socket, wait: Duration) {
    let start = Instant::now();
    while start.elapsed() < wait {
        ws.send(Message::Ping(vec![1].into())).unwrap();
        thread::sleep(Duration::from_millis(10));
    }
}
fn closed_by_client(ws: &mut Socket) {
    let start = Instant::now();
    while let Ok(message) = ws.read() {
        assert!(!message.is_text(), "client reused a losing socket");
    }
    // A read timeout also ends the loop.
    assert!(start.elapsed() < WAIT / 2, "client kept a losing socket");
}
fn retryable_hedge_config(endpoint: &str) -> OpenAIResponsesConfig {
    let mut cfg = hedge_config(endpoint);
    cfg.resilience.as_mut().unwrap().max_retries = 2;
    cfg
}
fn answered_by(events: &[ModelTurnEvent], text: &str) {
    let chunks: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            ModelTurnEvent::Delta(Delta::AppendText { chunk, .. }) if chunk != "brief" => {
                Some(chunk.as_str())
            }
            _ => None,
        })
        .collect();
    assert_eq!(chunks, [text]);
}
fn answer(ws: &mut Socket, id: &str, text: &str) {
    for line in SUCCESS
        .replace("resp-1", id)
        .replace("hello", text)
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
    {
        ws.send(Message::Text(line.into())).unwrap();
    }
}

#[tokio::test]
async fn stuck_response_is_answered_by_a_concurrent_copy_whose_socket_is_reused() {
    for accepted in [true, false] {
        let (endpoint, peer) = server(move |listener| {
            let mut first = socket(&listener);
            let original = receive(&mut first);
            if accepted {
                stuck(&mut first);
                first
                    .send(Message::Text(
                        r#"{"type":"response.extension","sequence_number":3}"#.into(),
                    ))
                    .unwrap();
            }
            ping_for(&mut first, HEDGE / 2);
            let mut second = socket(&listener);
            assert_eq!(receive(&mut second), original);
            // Both requests are open here: the original is still being read.
            ping_for(&mut first, HEDGE);
            answer(&mut second, "resp-copy", "copy");
            closed_by_client(&mut first);
            receive(&mut second);
            answer(&mut second, "resp-next", "next");
            no_connection_within(&listener, HEDGE * 3);
        });
        let mut session = socket_session(hedge_config(&endpoint)).await;
        let start = Instant::now();
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        answered_by(&drain(&mut turn).await.unwrap(), "copy");
        assert!(start.elapsed() >= HEDGE);
        assert_eq!(turn.context.recovery.accounting().attempts, 2);
        assert_eq!(turn.context.recovery.retries(), 1);
        let mut next = session.begin_turn(request(), None).await.unwrap();
        answered_by(&drain(&mut next).await.unwrap(), "next");
        peer.join().unwrap();
    }
}

#[tokio::test]
async fn quiet_original_that_answers_first_wins_and_closes_the_copy() {
    let (endpoint, peer) = server(|listener| {
        let mut first = socket(&listener);
        receive(&mut first);
        stuck(&mut first);
        let mut second = socket(&listener);
        receive(&mut second);
        // Being accepted is not an answer.
        stuck(&mut second);
        thread::sleep(HEDGE);
        for line in SUCCESS
            .replace("resp-1", "stalled")
            .replace("hello", "original")
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .skip(1)
        {
            let mut event: Value = serde_json::from_str(line).unwrap();
            event["sequence_number"] = json!(event["sequence_number"].as_u64().unwrap() + 1);
            first.send(Message::Text(event.to_string().into())).unwrap();
        }
        closed_by_client(&mut second);
        no_connection_within(&listener, HEDGE * 2);
    });
    let mut session = socket_session(hedge_config(&endpoint)).await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    answered_by(&drain(&mut turn).await.unwrap(), "original");
    peer.join().unwrap();
}

#[tokio::test]
async fn failed_copy_leaves_the_original_running() {
    for failure in ["rejected", "closed", "error"] {
        let (endpoint, peer) = server(move |listener| {
            let mut first = socket(&listener);
            receive(&mut first);
            if failure == "rejected" {
                let (headers, _) = http(&listener, "403 Forbidden", "");
                assert!(headers.starts_with("GET "));
            } else {
                let mut second = socket(&listener);
                receive(&mut second);
                if failure == "error" {
                    second
                        .send(Message::Text(
                            r#"{"type":"error","status":429,"error":{"type":"rate_limit_error"}}"#
                                .into(),
                        ))
                        .unwrap();
                    closed_by_client(&mut second);
                }
            }
            // One copy per response, even after it failed.
            no_connection_within(&listener, HEDGE * 3);
            answer(&mut first, "resp-1", "original");
        });
        let mut session = socket_session(hedge_config(&endpoint)).await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        answered_by(&drain(&mut turn).await.unwrap(), "original");
        peer.join().unwrap();
    }
}

#[tokio::test]
async fn original_that_stalls_out_hands_over_to_its_waiting_copy() {
    let (endpoint, peer) = server(|listener| {
        let mut first = socket(&listener);
        receive(&mut first);
        stuck(&mut first);
        let mut second = socket(&listener);
        receive(&mut second);
        stuck(&mut second);
        // Only the original has reached its limit when the client closes it.
        closed_by_client(&mut first);
        for line in SUCCESS
            .replace("resp-1", "stalled")
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .skip(1)
        {
            let mut event: Value = serde_json::from_str(line).unwrap();
            event["sequence_number"] = json!(event["sequence_number"].as_u64().unwrap() + 1);
            second
                .send(Message::Text(event.to_string().into()))
                .unwrap();
        }
    });
    let mut cfg = hedge_config(&endpoint)
        .with_progress_timeouts(Some(STALL), Some(STALL))
        .with_hedge_delay(Some(STALL - Duration::from_millis(50)));
    cfg.resilience.as_mut().unwrap().max_retries = 1;
    let mut session = socket_session(cfg).await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    finished(&drain(&mut turn).await.unwrap());
    assert_eq!(turn.context.recovery.retries(), 1);
    assert_eq!(turn.context.recovery.accounting().attempts, 2);
    peer.join().unwrap();
}

#[tokio::test]
async fn copies_are_opt_in_and_skip_visible_output_and_stored_requests() {
    for case in ["default", "visible", "stored", "no_retries"] {
        let (endpoint, peer) = server(move |listener| {
            let mut ws = socket(&listener);
            receive(&mut ws);
            let mut lines: Vec<_> = SUCCESS
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .collect();
            if case == "visible" {
                for line in lines.drain(..4) {
                    ws.send(Message::Text(line.into())).unwrap();
                }
            }
            no_connection_within(&listener, HEDGE * 3);
            for line in lines {
                ws.send(Message::Text(line.into())).unwrap();
            }
        });
        let mut cfg = hedge_config(&endpoint);
        match case {
            "default" => cfg.hedge_delay = private_config(&endpoint).hedge_delay,
            "stored" => cfg.request_policy.store = Some(true),
            "no_retries" => cfg.resilience = Some(ResilienceConfig::no_retries()),
            _ => {}
        }
        let mut session = socket_session(cfg).await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        finished(&drain(&mut turn).await.unwrap());
        peer.join().unwrap();
    }
}

#[tokio::test]
async fn cancelling_closes_both_copies() {
    let (endpoint, peer) = server(|listener| {
        let mut first = socket(&listener);
        receive(&mut first);
        let mut second = socket(&listener);
        receive(&mut second);
        closed_by_client(&mut first);
        closed_by_client(&mut second);
    });
    let mut session = socket_session(hedge_config(&endpoint)).await;
    let controller = agentkit_core::CancellationController::new();
    let cancellation = TurnCancellation::new(controller.handle());
    let mut turn = session
        .begin_turn(request(), Some(&cancellation))
        .await
        .unwrap();
    let stop = thread::spawn(move || {
        thread::sleep(HEDGE * 3);
        controller.interrupt();
    });
    let error = turn.next_event(Some(&cancellation)).await.unwrap_err();
    assert!(matches!(error, LoopError::Cancelled));
    stop.join().unwrap();
    peer.join().unwrap();
}

#[tokio::test]
async fn copy_past_its_own_limits_is_closed_while_the_original_runs() {
    for limit in ["progress", "idle"] {
        let (endpoint, peer) = server(move |listener| {
            let mut first = socket(&listener);
            receive(&mut first);
            stuck(&mut first);
            let mut second = socket(&listener);
            receive(&mut second);
            // Frames on the original must not extend the copy's idle window.
            let mut pinging = first;
            let pings = thread::spawn(move || {
                ping_for(&mut pinging, HEDGE * 6);
                pinging
            });
            closed_by_client(&mut second);
            let mut first = pings.join().unwrap();
            first
                .send(Message::Text(
                    json!({"type":"response.failed","sequence_number":3,"response":{"id":"stalled","error":{"code":"content_policy_violation"}}})
                        .to_string()
                        .into(),
                ))
                .unwrap();
        });
        let mut cfg = hedge_config(&endpoint);
        if limit == "progress" {
            cfg = cfg.with_progress_timeouts(Some(HEDGE * 3), Some(WAIT));
        } else {
            cfg.resilience.as_mut().unwrap().stream_idle_timeout = Some(HEDGE * 3);
        }
        let mut session = socket_session(cfg).await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        // The original's own ending proves that it outlived the copy.
        let error = drain(&mut turn).await.unwrap_err();
        assert_eq!(
            error.provider_failure().unwrap().upstream.code,
            UpstreamErrorKind::ContentPolicyViolation,
            "{limit}"
        );
        peer.join().unwrap();
    }
}

#[tokio::test]
async fn copy_takes_over_from_a_broken_original_without_a_third_request_or_backoff() {
    for pending in [false, true] {
        let (endpoint, peer) = server(move |listener| {
            let mut first = socket(&listener);
            receive(&mut first);
            let stream = accept(&listener);
            let mut second = if pending {
                first.send(Message::Text("{malformed".into())).unwrap();
                wait_for_close(&mut first, HEDGE);
                let mut second = tungstenite::accept(stream).unwrap();
                receive(&mut second);
                second
            } else {
                let mut second = tungstenite::accept(stream).unwrap();
                receive(&mut second);
                created(&mut second);
                thread::sleep(HEDGE / 2);
                first.send(Message::Text("{malformed".into())).unwrap();
                second
            };
            // A copy that took over is not copied again.
            no_connection_within(&listener, HEDGE * 3);
            if pending {
                answer(&mut second, "resp-copy", "copy");
            } else {
                for line in SUCCESS
                    .replace("resp-1", "stalled")
                    .replace("hello", "copy")
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .skip(1)
                {
                    second.send(Message::Text(line.into())).unwrap();
                }
            }
        });
        let mut cfg = retryable_hedge_config(&endpoint);
        let resilience = cfg.resilience.as_mut().unwrap();
        resilience.initial_backoff = WAIT;
        resilience.max_backoff = WAIT;
        let mut session = socket_session(cfg).await;
        let delays = Arc::new(Mutex::new(Vec::new()));
        let seen = delays.clone();
        session.set_retry_observer(Some(Arc::new(move |event: ProviderRetryEvent| {
            if let ProviderRetryEvent::Scheduled(progress) = event {
                seen.lock().unwrap().push(progress.next_delay);
            }
        })));
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        answered_by(&drain(&mut turn).await.unwrap(), "copy");
        assert_eq!(*delays.lock().unwrap(), [Duration::ZERO]);
        assert_eq!(
            turn.context.recovery.accounting().completed_backoff,
            Duration::ZERO
        );
        assert_eq!(turn.context.recovery.retries(), 1);
        peer.join().unwrap();
    }
}
// The client may keep the socket while it waits for a pending copy to open.
fn wait_for_close(ws: &mut Socket, wait: Duration) {
    ws.get_ref().set_read_timeout(Some(wait)).unwrap();
    let _ = ws.read();
}

#[tokio::test]
async fn failed_copy_does_not_restart_the_originals_idle_window() {
    const IDLE: Duration = Duration::from_secs(1);
    let (endpoint, peer) = server(|listener| {
        let mut first = socket(&listener);
        receive(&mut first);
        let copy = accept(&listener);
        thread::sleep(IDLE - HEDGE * 3);
        drop(copy);
        closed_by_client(&mut first);
    });
    let mut cfg = hedge_config(&endpoint);
    cfg.resilience.as_mut().unwrap().stream_idle_timeout = Some(IDLE);
    let mut session = socket_session(cfg).await;
    let start = Instant::now();
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    drain(&mut turn).await.unwrap_err();
    assert!(start.elapsed() >= IDLE);
    assert!(start.elapsed() < IDLE + IDLE / 2, "{:?}", start.elapsed());
    peer.join().unwrap();
}

#[tokio::test]
async fn discarded_copy_does_not_spend_the_originals_wire_budget() {
    // Accepted frames that leave too little for the original, then a rejected one.
    for sizes in [
        vec![SUCCESS.len() * 3 / 2],
        vec![SUCCESS.len() / 2, SUCCESS.len() * 19 / 10],
    ] {
        let (endpoint, peer) = server(move |listener| {
            let mut first = socket(&listener);
            receive(&mut first);
            let mut second = socket(&listener);
            receive(&mut second);
            for size in sizes {
                let padding = "x".repeat(size);
                second
                    .send(Message::Text(
                        json!({"type":"keepalive","padding":padding})
                            .to_string()
                            .into(),
                    ))
                    .unwrap();
            }
            // The client answers the ping once it has read what came before, unless it
            // has already closed the copy.
            let _ = second.send(Message::Ping(vec![1].into()));
            let read = second.read();
            assert!(matches!(
                read,
                Ok(Message::Pong(_)) | Ok(Message::Close(_)) | Err(_)
            ));
            answer(&mut first, "resp-1", "original");
            closed_by_client(&mut second);
        });
        let mut cfg = hedge_config(&endpoint);
        cfg.limits.max_wire_bytes = SUCCESS.len() * 2;
        cfg.limits.max_attempt_bytes = SUCCESS.len() * 2;
        cfg.limits.max_text_bytes = SUCCESS.len() * 2;
        let mut session = socket_session(cfg).await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        answered_by(&drain(&mut turn).await.unwrap(), "original");
        peer.join().unwrap();
    }
}

#[tokio::test]
async fn bytes_received_before_the_copy_was_sent_count_when_it_wins() {
    let (endpoint, peer) = server(|listener| {
        let mut first = socket(&listener);
        receive(&mut first);
        let stream = accept(&listener);
        let padding = "x".repeat(SUCCESS.len() * 3 / 2);
        first
            .send(Message::Text(
                json!({"type":"keepalive","padding":padding})
                    .to_string()
                    .into(),
            ))
            .unwrap();
        first.send(Message::Ping(vec![1].into())).unwrap();
        assert!(first.read().unwrap().is_pong());
        let mut second = tungstenite::accept(stream).unwrap();
        receive(&mut second);
        answer(&mut second, "resp-copy", "copy");
        let _ = second.read();
    });
    let mut cfg = hedge_config(&endpoint);
    cfg.limits.max_wire_bytes = SUCCESS.len() * 2;
    cfg.limits.max_attempt_bytes = SUCCESS.len() * 2;
    cfg.limits.max_text_bytes = SUCCESS.len() * 2;
    let mut session = socket_session(cfg).await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    assert!(drain(&mut turn).await.is_err());
    peer.join().unwrap();
}

#[tokio::test]
async fn replay_of_a_copied_turn_is_not_copied_again() {
    let (endpoint, peer) = server(|listener| {
        let mut first = socket(&listener);
        receive(&mut first);
        http(&listener, "403 Forbidden", "");
        drop(first);
        let mut replay = socket(&listener);
        receive(&mut replay);
        no_connection_within(&listener, HEDGE * 3);
        answer(&mut replay, "resp-1", "replay");
    });
    let mut session = socket_session(hedge_config(&endpoint)).await;
    let mut failed = session.begin_turn(request(), None).await.unwrap();
    drain(&mut failed).await.unwrap_err();
    let mut replay = session.begin_turn(request(), None).await.unwrap();
    replay.inherit_hedge(&failed);
    answered_by(&drain(&mut replay).await.unwrap(), "replay");
    peer.join().unwrap();
}

#[tokio::test]
async fn permanent_failure_of_the_original_ends_the_turn_despite_an_open_copy() {
    for pending in [false, true] {
        let (endpoint, peer) = server(move |listener| {
            let mut first = socket(&listener);
            receive(&mut first);
            let stream = accept(&listener);
            let second = (!pending).then(|| {
                let mut second = tungstenite::accept(stream.try_clone().unwrap()).unwrap();
                receive(&mut second);
                stuck(&mut second);
                second
            });
            thread::sleep(HEDGE / 2);
            first
                .send(Message::Text(
                    r#"{"type":"error","error":{"code":"context_length_exceeded"}}"#.into(),
                ))
                .unwrap();
            // The copy stays silent for as long as the client is willing to wait.
            closed_by_client(&mut first);
            drop((stream, second));
        });
        let mut session = socket_session(retryable_hedge_config(&endpoint)).await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        let start = Instant::now();
        let error = drain(&mut turn).await.unwrap_err();
        assert_eq!(
            error.provider_failure().unwrap().upstream.code,
            UpstreamErrorKind::ContextLengthExceeded
        );
        assert!(start.elapsed() < WAIT / 2, "waited for the copy");
        assert_eq!(turn.context.recovery.retries(), 1);
        peer.join().unwrap();
    }
}

#[tokio::test]
async fn retry_of_a_turn_that_was_already_copied_is_not_copied_again() {
    let (endpoint, peer) = server(|listener| {
        let mut first = socket(&listener);
        receive(&mut first);
        http(&listener, "403 Forbidden", "");
        drop(first);
        let mut retry = socket(&listener);
        receive(&mut retry);
        no_connection_within(&listener, HEDGE * 3);
        answer(&mut retry, "resp-1", "retry");
    });
    let mut session = socket_session(retryable_hedge_config(&endpoint)).await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    answered_by(&drain(&mut turn).await.unwrap(), "retry");
    assert_eq!(turn.context.recovery.accounting().attempts, 3);
    peer.join().unwrap();
}

#[tokio::test]
async fn credential_refresh_closes_the_copy_with_the_old_credentials() {
    let (endpoint, peer) = server(|listener| {
        let mut first = socket(&listener);
        receive(&mut first);
        let mut second = socket(&listener);
        receive(&mut second);
        first
            .send(Message::Text(
                r#"{"type":"error","status":401,"error":{"type":"authentication_error","code":"invalid_api_key"}}"#.into(),
            ))
            .unwrap();
        closed_by_client(&mut second);
        let mut refreshed = socket(&listener);
        receive(&mut refreshed);
        answer(&mut refreshed, "resp-1", "refreshed");
    });
    let cfg = retryable_hedge_config(&endpoint).with_authentication_provider(RefreshAuth);
    let mut session = socket_session(cfg).await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    answered_by(&drain(&mut turn).await.unwrap(), "refreshed");
    peer.join().unwrap();
}

#[tokio::test]
async fn abandoned_copy_upgrade_is_still_counted() {
    let (endpoint, peer) = server(|listener| {
        let mut first = socket(&listener);
        receive(&mut first);
        let _copy = accept(&listener);
        thread::sleep(HEDGE);
        answer(&mut first, "resp-1", "original");
    });
    let mut session = socket_session(hedge_config(&endpoint)).await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    answered_by(&drain(&mut turn).await.unwrap(), "original");
    assert_eq!(turn.context.recovery.accounting().attempts, 2);
    peer.join().unwrap();
}

#[tokio::test]
async fn expired_copy_leaves_the_retry_to_a_fresh_request() {
    let (endpoint, peer) = server(|listener| {
        let mut first = socket(&listener);
        receive(&mut first);
        let mut second = socket(&listener);
        receive(&mut second);
        let mut third = socket(&listener);
        receive(&mut third);
        answer(&mut third, "resp-1", "retry");
    });
    let cfg =
        retryable_hedge_config(&endpoint).with_progress_timeouts(Some(HEDGE * 4), Some(HEDGE * 4));
    let mut session = socket_session(cfg).await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    assert!(
        tokio::time::timeout(HEDGE * 2, turn.next_event(None))
            .await
            .is_err()
    );
    // Both limits pass while nobody polls.
    tokio::time::sleep(HEDGE * 5).await;
    answered_by(&drain(&mut turn).await.unwrap(), "retry");
    assert_eq!(turn.context.recovery.retries(), 2);
    peer.join().unwrap();
}

#[tokio::test]
async fn dropped_polls_do_not_restart_the_originals_idle_window() {
    const IDLE: Duration = Duration::from_millis(600);
    let (endpoint, peer) = server(|listener| {
        let mut first = socket(&listener);
        receive(&mut first);
        let mut second = socket(&listener);
        receive(&mut second);
        closed_by_client(&mut first);
    });
    let mut cfg = hedge_config(&endpoint);
    cfg.resilience.as_mut().unwrap().stream_idle_timeout = Some(IDLE);
    let mut session = socket_session(cfg).await;
    let start = Instant::now();
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    // The first poll lasts until the copy is open. Later ones are dropped early.
    let mut poll = HEDGE * 2;
    while let Err(_dropped) = tokio::time::timeout(poll, turn.next_event(None)).await {
        assert!(start.elapsed() < IDLE * 2, "idle window restarted");
        poll = HEDGE / 2;
    }
    assert!(start.elapsed() >= IDLE);
    peer.join().unwrap();
}

// Why each retry was scheduled.
#[derive(Default)]
struct Causes(Mutex<Vec<ProviderFailureReason>>);

impl Causes {
    fn seen(&self) -> Vec<ProviderFailureReason> {
        self.0.lock().unwrap().clone()
    }
}

impl RetryObserver for Causes {
    fn on_retry_event(&self, event: ProviderRetryEvent) {
        if let ProviderRetryEvent::Scheduled(progress) = event {
            self.0.lock().unwrap().push(progress.reason);
        }
    }
}

async fn observed(cfg: OpenAIResponsesConfig) -> (OpenAIResponsesSession, Arc<Causes>) {
    let causes = Arc::new(Causes::default());
    let mut session = socket_session(cfg).await;
    session.retry_observer = Some(causes.clone());
    (session, causes)
}

// A call that closes too early, then blanks for as long as the client listens.
fn runaway_call(ws: &mut Socket) {
    created(ws);
    let call = r#"{"type":"response.output_item.added","sequence_number":2,"output_index":0,"item":{"id":"call-1","type":"function_call"}}"#;
    ws.send(Message::Text(call.into())).unwrap();
    let start = Instant::now();
    for (at, delta) in std::iter::once(r#"{"script":"return 1"}"#)
        .chain(std::iter::repeat("\n\n\n\n\n\n\n\n"))
        .enumerate()
    {
        let event = json!({"type":"response.function_call_arguments.delta","sequence_number":at + 3,"item_id":"call-1","output_index":0,"delta":delta});
        if ws.send(Message::Text(event.to_string().into())).is_err() {
            return;
        }
        assert!(start.elapsed() < WAIT, "client kept reading blanks");
        thread::sleep(Duration::from_millis(1));
    }
}

#[tokio::test]
async fn runaway_tool_call_is_cut_off_and_sampled_again() {
    let (endpoint, peer) = server(|listener| {
        let mut first = socket(&listener);
        let original = receive(&mut first);
        runaway_call(&mut first);
        let mut second = socket(&listener);
        assert_eq!(receive(&mut second), original);
        answer(&mut second, "resp-2", "recovered");
    });
    let (mut session, causes) = observed(stall_config(&endpoint)).await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    answered_by(&drain(&mut turn).await.unwrap(), "recovered");
    assert_eq!(causes.seen(), [ProviderFailureReason::ResponseFailed]);
    peer.join().unwrap();
}

#[tokio::test]
async fn runaway_tool_call_over_http_is_sampled_again() {
    let (endpoint, peer) = server(|listener| {
        let frames = [
            json!({"type":"response.created","sequence_number":1,"response":{"id":"resp-0","model":"gpt-test"}}),
            json!({"type":"response.output_item.added","sequence_number":2,"output_index":0,"item":{"id":"call-1","type":"function_call"}}),
            json!({"type":"response.function_call_arguments.delta","sequence_number":3,"item_id":"call-1","output_index":0,"delta":format!("{{}}{}", "\n".repeat(5000))}),
        ];
        let body: String = frames
            .iter()
            .map(|frame| {
                format!(
                    "event: {}\ndata: {frame}\n\n",
                    frame["type"].as_str().unwrap()
                )
            })
            .collect();
        let (first, original) = http(&listener, "200 OK", &body);
        let (second, retry) = http(&listener, "200 OK", SUCCESS);
        assert_eq!(retry, original);
        let key = |headers: &str| {
            let line = headers
                .lines()
                .find(|line| line.to_ascii_lowercase().starts_with("idempotency-key:"));
            line.expect("request has a key").to_owned()
        };
        assert_ne!(key(&first), key(&second));
    });
    let mut cfg = config(&endpoint, OpenAIResponsesTransport::Http);
    cfg.resilience = stall_config(&endpoint).resilience;
    let (mut session, causes) = observed(cfg).await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    finished(&drain(&mut turn).await.unwrap());
    assert_eq!(causes.seen(), [ProviderFailureReason::ResponseFailed]);
    peer.join().unwrap();
}

#[tokio::test]
async fn repeated_runaways_end_the_turn_despite_unbounded_retries() {
    for private in [true, false] {
        let (endpoint, peer) = server(|listener| {
            for _ in 0..6 {
                runaway_call(&mut socket_after_request(&listener));
            }
            no_connection_within(&listener, HEDGE * 3);
        });
        let mut cfg = stall_config(&endpoint);
        if !private {
            cfg.profile = OpenAIResponsesProfile::Public;
        }
        let mut resilience = ResilienceConfig::unbounded();
        resilience.initial_backoff = Duration::ZERO;
        resilience.max_backoff = Duration::ZERO;
        cfg.resilience = Some(resilience);
        let (mut session, causes) = observed(cfg).await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        let error = drain(&mut turn).await.unwrap_err();
        let failure = error.provider_failure().unwrap();
        assert_eq!(causes.seen(), [ProviderFailureReason::ResponseFailed; 5]);
        assert_eq!(failure.reason, ProviderFailureReason::RetryExhausted);
        assert_eq!(failure.accounting.attempts, 6);
        peer.join().unwrap();
    }
}

fn socket_after_request(listener: &TcpListener) -> Socket {
    let mut ws = socket(listener);
    receive(&mut ws);
    ws
}
