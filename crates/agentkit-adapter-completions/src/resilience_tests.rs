use std::collections::VecDeque;
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll, Wake, Waker};

use agentkit_http::{
    Authentication, AuthenticationAttempt, AuthenticationProvider, Bytes, HeaderMap, HeaderValue,
    HttpClient, HttpError, HttpRequest, HttpResponse, ResilienceConfig, StatusCode,
    TruncatedStreamDetector, header,
};
use agentkit_loop::{ModelTurn, ModelTurnEvent, ProviderRetryEvent};
use async_trait::async_trait;
use futures_util::stream;
use serde::Serialize;

use super::*;

fn block_on<F: Future>(future: F) -> F::Output {
    struct ThreadWake(std::thread::Thread);
    impl Wake for ThreadWake {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
    let mut context = Context::from_waker(&waker);
    let mut future = Box::pin(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(output) => return output,
            Poll::Pending => std::thread::park(),
        }
    }
}

#[derive(Clone, Serialize)]
struct Config {
    model: &'static str,
}

#[derive(Clone)]
struct Provider {
    streaming: bool,
}

const STREAMING: Provider = Provider { streaming: true };

impl CompletionsProvider for Provider {
    type Config = Config;

    fn streaming(&self) -> bool {
        self.streaming
    }
    fn provider_name(&self) -> &str {
        "test"
    }
    fn endpoint_url(&self) -> &str {
        "https://example.test/chat"
    }
    fn config(&self) -> &Self::Config {
        static CONFIG: Config = Config { model: "test" };
        &CONFIG
    }
}

struct SequenceClient {
    statuses: std::sync::Mutex<VecDeque<StatusCode>>,
    bodies: std::sync::Mutex<Vec<Bytes>>,
}

#[async_trait]
impl HttpClient for SequenceClient {
    async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
        self.bodies
            .lock()
            .unwrap()
            .push(request.body.unwrap_or_default());
        let status = self.statuses.lock().unwrap().pop_front().unwrap();
        Ok(HttpResponse::new(
            status,
            HeaderMap::new(),
            request.url,
            Box::pin(stream::empty()),
        ))
    }
}

struct RefreshingAuth {
    calls: Arc<AtomicUsize>,
}

struct NeverAuth;

#[async_trait]
impl AuthenticationProvider for NeverAuth {
    async fn authenticate(
        &self,
        _previous: Option<&AuthenticationAttempt>,
    ) -> Result<AuthenticationAttempt, HttpError> {
        futures_util::future::pending().await
    }
}

struct HangingClient;

#[async_trait]
impl HttpClient for HangingClient {
    async fn execute(&self, _request: HttpRequest) -> Result<HttpResponse, HttpError> {
        futures_util::future::pending().await
    }
}

#[async_trait]
impl AuthenticationProvider for RefreshingAuth {
    async fn authenticate(
        &self,
        previous: Option<&AuthenticationAttempt>,
    ) -> Result<AuthenticationAttempt, HttpError> {
        let generation = self.calls.fetch_add(1, Ordering::SeqCst);
        assert_eq!(
            previous
                .and_then(|attempt| attempt.state::<usize>())
                .copied(),
            generation.checked_sub(1)
        );
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer redacted"),
        );
        Ok(AuthenticationAttempt::new(headers, generation))
    }
}

fn replay_request(
    client: Arc<dyn HttpClient>,
    authentication: Option<Authentication>,
    resilience: Option<ResilienceConfig>,
) -> ReplayRequest<Provider> {
    let deadline = resilience
        .as_ref()
        .map(|config| LogicalDeadline::new(config.retry_budget));
    ReplayRequest {
        client: Http::from_arc(client),
        provider: Arc::new(STREAMING),
        body: Bytes::from_static(b"stable request bytes"),
        authentication,
        authentication_attempt: Arc::new(std::sync::Mutex::new(None)),
        initial_binding: Arc::default(),
        reauthenticated: Arc::new(AtomicBool::new(false)),
        resilience,
        deadline,
        started: Instant::now(),
        retries_used: Arc::new(AtomicUsize::new(0)),
        tracker: Arc::new(RetryTracker::new(None, Instant::now())),
        unknown_throttles: Arc::default(),
    }
}

fn transient_only(client: Http) -> Http {
    client.with_retry_policy(agentkit_http::HttpRetryPolicy::Transient)
}

#[test]
fn performs_only_one_reactive_401_reauthentication() {
    block_on(async {
        let client = Arc::new(SequenceClient {
            statuses: std::sync::Mutex::new(VecDeque::from([
                StatusCode::UNAUTHORIZED,
                StatusCode::UNAUTHORIZED,
                StatusCode::OK,
            ])),
            bodies: std::sync::Mutex::new(Vec::new()),
        });
        let auth_calls = Arc::new(AtomicUsize::new(0));
        let request = replay_request(
            client.clone(),
            Some(Authentication::new(RefreshingAuth {
                calls: auth_calls.clone(),
            })),
            None,
        );

        let response = request.open_response().await.unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(auth_calls.load(Ordering::SeqCst), 2);
        assert_eq!(client.bodies.lock().unwrap().len(), 2);
    });
}

#[test]
fn retries_retryable_status_with_identical_body_bytes() {
    block_on(async {
        let client = Arc::new(SequenceClient {
            statuses: std::sync::Mutex::new(VecDeque::from([
                StatusCode::SERVICE_UNAVAILABLE,
                StatusCode::OK,
            ])),
            bodies: std::sync::Mutex::new(Vec::new()),
        });
        let resilience = ResilienceConfig {
            max_retries: 1,
            retry_budget: Duration::from_secs(1),
            attempt_timeout: None,
            stream_idle_timeout: None,
            initial_backoff: Duration::ZERO,
            max_backoff: Duration::ZERO,
        };
        let request = replay_request(client.clone(), None, Some(resilience));

        assert_eq!(
            request.open_response().await.unwrap().status(),
            StatusCode::OK
        );
        let bodies = client.bodies.lock().unwrap();
        assert_eq!(
            bodies.as_slice(),
            [
                Bytes::from_static(b"stable request bytes"),
                Bytes::from_static(b"stable request bytes")
            ]
        );
    });
}

fn observe(client: &mut Http) -> Arc<std::sync::Mutex<Vec<agentkit_http::RetryObservation>>> {
    let observations = Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = observations.clone();
    *client = client
        .clone()
        .with_retry_observer(move |event| sink.lock().unwrap().push(event));
    observations
}

#[test]
fn observes_replay_rejection_retry_and_terminal_status_in_order() {
    block_on(async {
        let client = Arc::new(SequenceClient {
            statuses: std::sync::Mutex::new(VecDeque::from([
                StatusCode::SERVICE_UNAVAILABLE,
                StatusCode::FORBIDDEN,
            ])),
            bodies: std::sync::Mutex::default(),
        });
        let mut request = replay_request(
            client,
            None,
            Some(ResilienceConfig {
                max_retries: 2,
                initial_backoff: Duration::ZERO,
                ..ResilienceConfig::default()
            }),
        );
        let observations = observe(&mut request.client);
        assert!(
            request
                .replay_stream(RetryCause::TruncatedStream, None)
                .await
                .is_err()
        );
        let events = observations.lock().unwrap();
        assert_eq!(events.len(), 3);
        assert_eq!(events[0].cause, RetryCause::TruncatedStream);
        assert_eq!(events[0].retry_number, Some(0));
        assert!(
            matches!(&events[1].cause, RetryCause::HttpRejection(r) if r.status == StatusCode::SERVICE_UNAVAILABLE)
        );
        assert_eq!(events[1].retry_number, Some(1));
        assert_eq!(events[1].delay, Some(Duration::ZERO));
        assert!(
            matches!(&events[2].cause, RetryCause::HttpRejection(r) if r.status == StatusCode::FORBIDDEN)
        );
        assert_eq!(events[2].retry_number, None);
        assert_eq!(events[2].delay, None);
    });
}

#[test]
fn logical_retry_budget_bounds_authentication_attempt_body_backoff_and_stream() {
    block_on(async {
        let short = || ResilienceConfig {
            max_retries: 1,
            retry_budget: Duration::from_millis(20),
            attempt_timeout: Some(Duration::from_secs(10)),
            stream_idle_timeout: None,
            initial_backoff: Duration::from_secs(10),
            max_backoff: Duration::from_secs(10),
        };
        let assert_budget = |error: LoopError| {
            assert!(
                error.to_string().contains("logical request retry budget"),
                "unexpected error: {error}"
            );
        };

        let auth_client = Arc::new(SequenceClient {
            statuses: std::sync::Mutex::new(VecDeque::from([StatusCode::OK])),
            bodies: std::sync::Mutex::new(Vec::new()),
        });
        let auth_request = replay_request(
            auth_client,
            Some(Authentication::new(NeverAuth)),
            Some(short()),
        );
        assert_budget(auth_request.open_response().await.unwrap_err());

        let attempt_config = short();
        let attempt_request = ReplayRequest {
            client: Http::new(HangingClient),
            provider: Arc::new(STREAMING),
            body: Bytes::from_static(b"body"),
            authentication: None,
            authentication_attempt: Arc::new(std::sync::Mutex::new(None)),
            initial_binding: Arc::default(),
            reauthenticated: Arc::new(AtomicBool::new(false)),
            deadline: Some(LogicalDeadline::new(attempt_config.retry_budget)),
            resilience: Some(attempt_config),
            started: Instant::now(),
            retries_used: Arc::new(AtomicUsize::new(0)),
            tracker: Arc::new(RetryTracker::new(None, Instant::now())),
            unknown_throttles: Arc::default(),
        };
        assert_budget(attempt_request.open_response().await.unwrap_err());

        let body_request = replay_request(
            Arc::new(SequenceClient {
                statuses: std::sync::Mutex::new(VecDeque::new()),
                bodies: std::sync::Mutex::new(Vec::new()),
            }),
            None,
            Some(short()),
        );
        let pending_body: BodyStream = Box::pin(stream::pending());
        let response = HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            "https://example.test".into(),
            pending_body,
        );
        let body_error = body_request.read_response_text(response).await.unwrap_err();
        assert!(
            body_error
                .to_string()
                .contains("logical request retry budget")
        );

        let backoff_client = Arc::new(SequenceClient {
            statuses: std::sync::Mutex::new(VecDeque::from([
                StatusCode::SERVICE_UNAVAILABLE,
                StatusCode::OK,
            ])),
            bodies: std::sync::Mutex::new(Vec::new()),
        });
        let backoff_request = replay_request(backoff_client.clone(), None, Some(short()));
        assert_budget(backoff_request.open_response().await.unwrap_err());
        assert_eq!(backoff_client.bodies.lock().unwrap().len(), 1);

        let stream_deadline = LogicalDeadline::new(Duration::from_millis(20));
        let mut turn = CompletionsTurn::streaming(
            Box::pin(stream::pending()),
            Arc::new(|_, _, _| {}),
            None,
            StreamRecovery::BeforeOutput,
            Some(stream_deadline),
            TruncatedStreamDetector::default(),
            None,
        );
        assert_budget(turn.next_event(None).await.unwrap_err());
    });
}

#[test]
fn no_resilience_preserves_legacy_non_terminal_eof() {
    block_on(async {
        let mut turn = CompletionsTurn::streaming(
            Box::pin(stream::empty()),
            Arc::new(|_, _, _| {}),
            None,
            StreamRecovery::Legacy,
            None,
            TruncatedStreamDetector::default(),
            None,
        );
        assert!(turn.next_event(None).await.unwrap().is_none());
    });
}

#[test]
fn stream_does_not_retry_non_transient_body_errors() {
    block_on(async {
        let replay_calls = Arc::new(AtomicUsize::new(0));
        let replay_counter = replay_calls.clone();
        let replay: StreamReplay = Box::new(move |_, _| {
            replay_counter.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { unreachable!("non-transient errors must not replay") })
        });
        let initial = stream::iter([Err(HttpError::Other("protocol failure".into()))]);
        let mut turn = CompletionsTurn::streaming(
            Box::pin(initial),
            Arc::new(|_, _, _| {}),
            None,
            StreamRecovery::BeforeOutput,
            Some(LogicalDeadline::new(Duration::from_secs(1))),
            TruncatedStreamDetector::default(),
            Some(replay),
        );

        let error = turn.next_event(None).await.unwrap_err();
        assert!(error.to_string().contains("protocol failure"));
        assert_eq!(replay_calls.load(Ordering::SeqCst), 0);
    });
}

#[test]
fn stream_retries_only_before_output_without_supersession() {
    block_on(async {
        let replay_calls = Arc::new(AtomicUsize::new(0));
        let replay_counter = replay_calls.clone();
        let replay: StreamReplay = Box::new(move |_, _| {
            replay_counter.fetch_add(1, Ordering::SeqCst);
            let body: BodyStream =
                Box::pin(stream::iter([Ok::<_, HttpError>(Bytes::from_static(
                    b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"}}]}\n\n",
                ))]));
            Box::pin(async move { Ok((body, TruncatedStreamDetector::default())) })
        });
        let initial = stream::iter([Err(HttpError::body(std::io::Error::other("disconnected")))]);
        let mut turn = CompletionsTurn::streaming(
            Box::pin(initial),
            Arc::new(|_, _, _| {}),
            None,
            StreamRecovery::BeforeOutput,
            Some(LogicalDeadline::new(Duration::from_secs(1))),
            TruncatedStreamDetector::default(),
            Some(replay),
        );

        assert!(matches!(
            turn.next_event(None).await.unwrap(),
            Some(ModelTurnEvent::Delta(_))
        ));
        assert_eq!(replay_calls.load(Ordering::SeqCst), 1);
        let mut failure = None;
        for _ in 0..4 {
            match turn.next_event(None).await {
                Err(error) => {
                    failure = Some(error);
                    break;
                }
                Ok(Some(_)) => {}
                Ok(None) => panic!("truncated stream was accepted"),
            }
        }
        assert!(failure.unwrap().to_string().contains("terminal event"));
        assert_eq!(replay_calls.load(Ordering::SeqCst), 1);
    });
}

struct FaultClient(std::sync::Mutex<VecDeque<Result<BodyStream, HttpError>>>);

#[async_trait]
impl HttpClient for FaultClient {
    async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
        let body = self
            .0
            .lock()
            .unwrap()
            .pop_front()
            .expect("unexpected replay")?;
        Ok(HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            request.url,
            body,
        ))
    }
}

async fn fault_turn(attempts: Vec<Result<BodyStream, HttpError>>) -> CompletionsTurn {
    let client = Arc::new(FaultClient(std::sync::Mutex::new(attempts.into())));
    let adapter = CompletionsAdapter::with_client(STREAMING, Http::from_arc(client))
        .with_resilience(ResilienceConfig {
            initial_backoff: Duration::ZERO,
            stream_idle_timeout: Some(Duration::from_millis(20)),
            ..ResilienceConfig::unbounded()
        });
    let mut session = adapter
        .start_session(SessionConfig::new("session").with_response_attempt_supersession())
        .await
        .unwrap();
    session.begin_turn(turn_request(), None).await.unwrap()
}

fn turn_request() -> TurnRequest {
    TurnRequest {
        session_id: "session".into(),
        turn_id: "turn".into(),
        transcript: vec![],
        available_tools: std::sync::Arc::from([]),
        cache: None,
        metadata: MetadataMap::new(),
    }
}

const PARTIAL: Bytes = Bytes::from_static(b"data: {\"id\":\"stale\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"old\"}}]}\n\ndata: \xf0");

#[test]
fn supersedes_partial_attempts_across_truncation_open_body_and_idle_failures() {
    use futures_util::StreamExt;
    block_on(async {
        let success = "data: {\"id\":\"fresh\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"🍏\"}}]}\n\ndata: [DONE]\n\n";
        let mut turn = fault_turn(vec![
            Ok(Box::pin(stream::iter([Ok(PARTIAL)]))),
            Err(HttpError::request(std::io::Error::other("offline"))),
            Ok(Box::pin(stream::empty())),
            Ok(Box::pin(stream::iter([
                Ok(PARTIAL),
                Err(HttpError::body(std::io::Error::other("reset"))),
            ]))),
            Ok(Box::pin(
                stream::iter([Ok(PARTIAL)]).chain(stream::pending()),
            )),
            Ok(Box::pin(stream::iter(
                success
                    .as_bytes()
                    .chunks(1)
                    .map(|chunk| Ok(Bytes::from_static(chunk))),
            ))),
        ])
        .await;
        let mut trace = Vec::new();
        while let Some(event) = turn.next_event(None).await.unwrap() {
            match event {
                ModelTurnEvent::Delta(agentkit_core::Delta::AppendText { chunk, .. }) => {
                    trace.push(chunk)
                }
                ModelTurnEvent::ResponseAttemptSuperseded => trace.push("reset".into()),
                ModelTurnEvent::Finished(result) => {
                    assert_eq!(result.response_id.as_deref(), Some("fresh"));
                    assert!(
                        !serde_json::to_string(&result.output_items)
                            .unwrap()
                            .contains("old")
                    );
                    trace.push("done".into());
                }
                _ => {}
            }
        }
        assert_eq!(
            trace,
            ["old", "reset", "old", "reset", "old", "reset", "🍏", "done"]
        );
    });
}

#[test]
fn stream_failures_retry_whatever_they_report() {
    use futures_util::StreamExt;
    const SUCCESS: &str = "data: {\"id\":\"fresh\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n";
    let body = |bytes: &'static [u8]| -> BodyStream {
        Box::pin(stream::iter([Ok(Bytes::from_static(bytes))]))
    };
    block_on(async {
        // One turn sees every failure, so no hidden cap can stop it.
        let mut turn = fault_turn(vec![
            Ok(body(b"\xff")),
            Ok(body(b"data: not-json\n\n")),
            Ok(body(
                b"event: error\ndata: {\"error\":{\"message\":\"x\"},\"status_code\":400}\n\n",
            )),
            Ok(body(
                b"data: {\"error\":{\"code\":\"insufficient_quota\"},\"status_code\":402}\n\n",
            )),
            Ok(body(SUCCESS.as_bytes())),
        ])
        .await;
        let mut finished = false;
        while let Some(event) = turn.next_event(None).await.unwrap() {
            finished |= matches!(event, ModelTurnEvent::Finished(_));
        }
        assert!(finished);

        // A client that refuses to send is not an upstream failure.
        let mut turn = fault_turn(vec![
            Ok(Box::pin(stream::iter([Ok(PARTIAL)]).chain(stream::empty()))),
            Err(HttpError::Other("refused".into())),
        ])
        .await;
        let failure = loop {
            match turn.next_event(None).await {
                Ok(Some(_)) => continue,
                Ok(None) => panic!("local error was swallowed"),
                Err(error) => break error,
            }
        };
        assert!(failure.to_string().contains("refused"), "{failure}");
    });
}

#[test]
fn unbounded_recovery_is_cancellable() {
    block_on(async {
        let controller = agentkit_core::CancellationController::new();
        let mut turn = fault_turn(vec![
            Ok(Box::pin(stream::empty())),
            Ok(Box::pin(stream::pending())),
        ])
        .await;
        let cancellation = controller.handle().checkpoint();
        let next = turn.next_event(Some(&cancellation));
        futures_util::pin_mut!(next);
        assert!(futures_util::poll!(&mut next).is_pending());
        controller.interrupt();
        assert!(matches!(next.await, Err(LoopError::Cancelled)));
    });
}

struct RateLimitClient {
    rejections: usize,
    rejection: &'static str,
    calls: AtomicUsize,
}

#[async_trait]
impl HttpClient for RateLimitClient {
    async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
        let status = if self.calls.fetch_add(1, Ordering::SeqCst) < self.rejections {
            StatusCode::TOO_MANY_REQUESTS
        } else {
            StatusCode::OK
        };
        let chunks = self
            .rejection
            .as_bytes()
            .chunks(8)
            .map(|chunk| Ok(Bytes::from_static(chunk)));
        Ok(HttpResponse::new(
            status,
            HeaderMap::new(),
            request.url,
            Box::pin(stream::iter(chunks)),
        ))
    }
}

#[test]
fn transient_policy_retries_only_transient_429s() {
    use agentkit_loop::UpstreamErrorKind::*;
    block_on(async {
        for (rejection, expected) in [
            (
                r#"{"error":{"code":429,"metadata":{"raw":"{\"error\":{\"code\":\"insufficient_quota\"}}"}}}"#,
                Some(InsufficientQuota),
            ),
            (
                r#"{"error":{"code":"rate_limit_exceeded","metadata":{"raw":{"error":{"type":"invalid_api_key"}}}}}"#,
                Some(InvalidApiKey),
            ),
            (
                r#"{"error":{"code":"insufficient_quota","type":"rate_limit_error","message":"private"}}"#,
                Some(InsufficientQuota),
            ),
            (
                r#"{"error":{"type":"invalid_key","message":"private"}}"#,
                Some(InvalidApiKey),
            ),
            (
                r#"{"error":{"code":"invalid_api_key"}}"#,
                Some(InvalidApiKey),
            ),
            (
                r#"{"error":{"code":"rate_limit_exceeded","message":"insufficient_quota invalid_key"}}"#,
                None,
            ),
        ] {
            let client = Arc::new(RateLimitClient {
                rejections: 1,
                rejection,
                calls: AtomicUsize::new(0),
            });
            let mut request = replay_request(
                client.clone(),
                None,
                Some(ResilienceConfig {
                    initial_backoff: Duration::ZERO,
                    max_backoff: Duration::ZERO,
                    ..ResilienceConfig::unbounded()
                }),
            );
            request.client = transient_only(request.client);
            let result = request.open_response().await;
            if let Some(kind) = expected {
                let error = result.unwrap_err();
                let upstream = error.provider_failure().unwrap().upstream;
                assert_eq!(upstream.http_status, Some(429));
                assert!([upstream.code, upstream.error_type].contains(&kind));
                assert!(!format!("{error:?}").contains("private"));
                assert_eq!(client.calls.load(Ordering::SeqCst), 1);
            } else {
                assert_eq!(result.unwrap().status(), StatusCode::OK);
                assert_eq!(client.calls.load(Ordering::SeqCst), 2);
            }
        }
    });
}

#[test]
fn unbounded_budget_still_limits_authentication_refresh_and_buffered_idle() {
    use futures_util::StreamExt;

    block_on(async {
        let request = replay_request(
            Arc::new(SequenceClient {
                statuses: std::sync::Mutex::new(VecDeque::new()),
                bodies: std::sync::Mutex::new(Vec::new()),
            }),
            Some(Authentication::new(NeverAuth)),
            Some(ResilienceConfig {
                max_retries: 0,
                attempt_timeout: Some(Duration::from_millis(50)),
                stream_idle_timeout: Some(Duration::from_millis(10)),
                ..ResilienceConfig::unbounded()
            }),
        );
        let error = request.authentication_attempt().await.unwrap_err();
        assert!(error.to_string().contains("authentication timed out"));
        let previous = AuthenticationAttempt::new(HeaderMap::new(), ());
        let error = request.reauthenticate(previous).await.unwrap_err();
        assert!(error.to_string().contains("reauthentication timed out"));

        let response = HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            "https://example.test".into(),
            Box::pin(stream::iter([Ok(Bytes::from_static(b"partial"))]).chain(stream::pending())),
        );
        assert!(matches!(
            request.read_response_text(response).await,
            Err(HttpError::Timeout {
                operation: "response stream idle",
                ..
            })
        ));
    });
}

#[test]
fn previous_server_errors_do_not_exhaust_unknown_throttle_retries() {
    block_on(async {
        let client = Arc::new(SequenceClient {
            statuses: std::sync::Mutex::new(VecDeque::from([
                StatusCode::SERVICE_UNAVAILABLE,
                StatusCode::SERVICE_UNAVAILABLE,
                StatusCode::SERVICE_UNAVAILABLE,
                StatusCode::TOO_MANY_REQUESTS,
                StatusCode::OK,
            ])),
            bodies: std::sync::Mutex::new(Vec::new()),
        });
        let request = replay_request(
            client,
            None,
            Some(ResilienceConfig {
                initial_backoff: Duration::ZERO,
                ..ResilienceConfig::unbounded()
            }),
        );
        assert_eq!(
            request.open_response().await.unwrap().status(),
            StatusCode::OK
        );
    });
}

#[test]
fn transient_policy_caps_unknown_gateway_rejections() {
    block_on(async {
        let client = Arc::new(RateLimitClient {
            rejections: usize::MAX,
            rejection: r#"{"error":{"code":429,"metadata":{"raw":"private"}}}"#,
            calls: AtomicUsize::new(0),
        });
        let mut request = replay_request(
            client.clone(),
            None,
            Some(ResilienceConfig {
                initial_backoff: Duration::ZERO,
                max_backoff: Duration::ZERO,
                ..ResilienceConfig::unbounded()
            }),
        );
        request.client = transient_only(request.client);
        let error = request.open_response().await.unwrap_err();
        assert!(matches!(error, LoopError::Provider(_)));
        assert!(!error.to_string().contains("private"));
        assert_eq!(client.calls.load(Ordering::SeqCst), 4);
    });
}

#[test]
fn only_unconfigured_transport_errors_reach_loop_recovery() {
    block_on(async {
        for (streaming, opening) in [(true, true), (true, false), (false, false)] {
            for policy in [None, Some(ResilienceConfig::no_retries())] {
                let reset = std::io::Error::other("reset");
                let fault = if opening {
                    Err(HttpError::request(reset))
                } else {
                    Ok(Box::pin(stream::iter([Err(HttpError::body(reset))])) as BodyStream)
                };
                let client = FaultClient(std::sync::Mutex::new([fault].into()));
                let mut adapter =
                    CompletionsAdapter::with_client(Provider { streaming }, Http::new(client));
                if let Some(config) = policy.clone() {
                    adapter = adapter.with_resilience(config);
                }
                let mut session = adapter
                    .start_session(SessionConfig::new("session"))
                    .await
                    .unwrap();
                let error = match session.begin_turn(turn_request(), None).await {
                    Ok(mut turn) => turn.next_event(None).await.unwrap_err(),
                    Err(error) => error,
                };
                assert_eq!(
                    error.provider_failure().map(|failure| failure.reason),
                    policy.is_none().then_some(ProviderFailureReason::Transport)
                );
            }
        }
    });
}

#[test]
fn declared_truncation_takes_precedence_over_partial_utf8() {
    block_on(async {
        let request = replay_request(Arc::new(HangingClient), None, None);
        let mut headers = HeaderMap::new();
        headers.insert(header::CONTENT_LENGTH, HeaderValue::from_static("4"));
        let response = HttpResponse::new(
            StatusCode::OK,
            headers,
            "https://example.test".into(),
            Box::pin(stream::iter([Ok(Bytes::from_static(b"\xf0"))])),
        );
        let error = request.read_response_text(response).await.unwrap_err();
        assert!(matches!(error, HttpError::TruncatedBody { .. }));
        assert!(error.is_retryable_transport());
    });
}

#[test]
fn invalid_buffered_utf8_is_terminal() {
    block_on(async {
        let body: BodyStream = Box::pin(stream::iter([Ok(Bytes::from_static(b"\xff"))]));
        let client = FaultClient(std::sync::Mutex::new([Ok(body)].into()));
        let adapter =
            CompletionsAdapter::with_client(Provider { streaming: false }, Http::new(client))
                .with_resilience(ResilienceConfig::unbounded());
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let Err(error) = session.begin_turn(turn_request(), None).await else {
            panic!("accepted invalid body")
        };
        assert!(error.to_string().contains("invalid UTF-8"));
    });
}

struct SlowAuth(AtomicUsize);

#[async_trait]
impl AuthenticationProvider for SlowAuth {
    async fn authenticate(
        &self,
        previous: Option<&AuthenticationAttempt>,
    ) -> Result<AuthenticationAttempt, HttpError> {
        let call = self.0.fetch_add(1, Ordering::SeqCst);
        assert_eq!(previous.is_some(), call >= 2);
        if call == 0 || call == 2 {
            futures_util::future::pending::<()>().await;
        }
        Ok(AuthenticationAttempt::new(HeaderMap::new(), ()))
    }
}

#[test]
fn authentication_and_refresh_timeouts_share_retry_budget() {
    block_on(async {
        let client = Arc::new(SequenceClient {
            statuses: std::sync::Mutex::new([StatusCode::UNAUTHORIZED, StatusCode::OK].into()),
            bodies: std::sync::Mutex::new(Vec::new()),
        });
        let mut request = replay_request(
            client.clone(),
            Some(Authentication::new(SlowAuth(AtomicUsize::new(0)))),
            Some(ResilienceConfig {
                max_retries: 2,
                initial_backoff: Duration::ZERO,
                attempt_timeout: Some(Duration::from_millis(10)),
                ..ResilienceConfig::unbounded()
            }),
        );
        request.client = transient_only(request.client);
        let observations = observe(&mut request.client);
        assert_eq!(
            request.open_response().await.unwrap().status(),
            StatusCode::OK
        );
        assert_eq!(request.retries_used.load(Ordering::SeqCst), 2);
        assert_eq!(client.bodies.lock().unwrap().len(), 2);
        let events = observations.lock().unwrap();
        assert_eq!(events.len(), 1);
        assert!(
            matches!(&events[0].cause, RetryCause::HttpRejection(r) if r.status == StatusCode::UNAUTHORIZED)
        );
        assert_eq!(events[0].delay, Some(Duration::ZERO));
    });
}

#[test]
fn replacement_after_heartbeat_timeout_gets_a_fresh_attempt_budget() {
    use futures_util::StreamExt;
    block_on(async {
        let comments = stream::iter(0..10).then(|_| async {
            resilience_sleep(Duration::from_millis(5)).await;
            Ok(Bytes::from_static(b": ping\n\n"))
        });
        let done = || stream::once(async { Ok(Bytes::from_static(b"data: [DONE]\n\n")) });
        let client = Arc::new(FaultClient(std::sync::Mutex::new(VecDeque::from([
            Ok(Box::pin(comments.chain(done())) as BodyStream),
            Ok(Box::pin(done()) as BodyStream),
        ]))));
        let adapter = CompletionsAdapter::with_client(STREAMING, Http::from_arc(client.clone()))
            .with_resilience(ResilienceConfig {
                max_retries: 1,
                initial_backoff: Duration::ZERO,
                attempt_timeout: Some(Duration::from_millis(20)),
                ..ResilienceConfig::unbounded()
            });
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let mut turn = session.begin_turn(turn_request(), None).await.unwrap();
        assert!(matches!(
            turn.next_event(None).await.unwrap(),
            Some(ModelTurnEvent::Finished(_))
        ));
        assert!(client.0.lock().unwrap().is_empty());
    });
}

#[test]
fn stream_idle_timeout_does_not_limit_response_headers() {
    struct DelayedHeaders;
    #[async_trait]
    impl HttpClient for DelayedHeaders {
        async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
            resilience_sleep(Duration::from_millis(20)).await;
            Ok(HttpResponse::new(
                StatusCode::OK,
                HeaderMap::new(),
                request.url,
                Box::pin(stream::empty()),
            ))
        }
    }
    block_on(async {
        let request = replay_request(
            Arc::new(DelayedHeaders),
            None,
            Some(ResilienceConfig {
                max_retries: 0,
                stream_idle_timeout: Some(Duration::from_millis(5)),
                ..ResilienceConfig::unbounded()
            }),
        );
        assert!(request.open_response().await.unwrap().status().is_success());
    });
}

#[test]
fn comments_keep_stream_alive() {
    use futures_util::StreamExt;
    block_on(async {
        let comments = stream::iter(0..10).then(|_| async {
            resilience_sleep(Duration::from_millis(5)).await;
            Ok(Bytes::from_static(b": ping\n\n"))
        });
        let body = comments.chain(stream::once(async {
            Ok(Bytes::from_static(b"data: [DONE]\n\n"))
        }));
        let mut turn = fault_turn(vec![Ok(Box::pin(body))]).await;
        assert!(matches!(
            turn.next_event(None).await.unwrap(),
            Some(ModelTurnEvent::Finished(_))
        ));
    });
}

#[test]
fn dropping_a_poll_resumes_the_same_replacement() {
    use futures_util::FutureExt;
    block_on(async {
        let replay: StreamReplay = Box::new(move |_, _| {
            Box::pin(async move {
                let mut first_poll = true;
                std::future::poll_fn(|cx| {
                    if std::mem::take(&mut first_poll) {
                        cx.waker().wake_by_ref();
                        Poll::Pending
                    } else {
                        Poll::Ready(())
                    }
                })
                .await;
                let body: BodyStream = Box::pin(stream::iter([Ok(PARTIAL)]));
                Ok((body, TruncatedStreamDetector::default()))
            })
        });
        let mut turn = CompletionsTurn::streaming(
            Box::pin(stream::empty()),
            Arc::new(|_, _, _| {}),
            None,
            StreamRecovery::Supersede,
            None,
            TruncatedStreamDetector::default(),
            Some(replay),
        );
        assert!(turn.next_event(None).now_or_never().is_none());

        assert!(matches!(
            turn.next_event(None).await,
            Ok(Some(ModelTurnEvent::Delta(_)))
        ));
    });
}

#[derive(Default)]
struct ExpiringCredentials(AtomicUsize);

#[async_trait]
impl AuthenticationProvider for ExpiringCredentials {
    fn refresh_before_retry(&self) -> bool {
        true
    }

    async fn authenticate(
        &self,
        previous: Option<&AuthenticationAttempt>,
    ) -> Result<AuthenticationAttempt, HttpError> {
        let generation = self.0.fetch_add(1, Ordering::SeqCst);
        // Both 401s, including the one on stream reopen, identify the exact
        // rejected grant. Other checks must be proactive.
        assert_eq!(
            previous.and_then(|p| p.state::<usize>()).copied(),
            match generation {
                2 => Some(1),
                5 => Some(4),
                _ => None,
            }
        );
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {generation}")).unwrap(),
        );
        Ok(AuthenticationAttempt::new(headers, generation).with_binding("same-account"))
    }
}

struct Rejections {
    attempts: AtomicUsize,
    replies: Vec<(u16, &'static str)>,
}

#[async_trait]
impl HttpClient for Rejections {
    async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
        let attempt = self.attempts.fetch_add(1, Ordering::SeqCst);
        assert_eq!(
            request.headers[header::AUTHORIZATION],
            format!("Bearer {attempt}")
        );
        let (status, body) = self.replies[attempt];
        let mut headers = HeaderMap::new();
        headers.insert("x-request-id", HeaderValue::from_static("req-123"));
        Ok(HttpResponse::new(
            StatusCode::from_u16(status).unwrap(),
            headers,
            request.url,
            Box::pin(stream::iter([Ok(Bytes::from_static(body.as_bytes()))])),
        ))
    }
}

#[derive(Clone)]
struct NamedProvider(&'static str);

impl CompletionsProvider for NamedProvider {
    type Config = Config;
    fn provider_name(&self) -> &str {
        self.0
    }
    fn endpoint_url(&self) -> &str {
        STREAMING.endpoint_url()
    }
    fn config(&self) -> &Config {
        STREAMING.config()
    }
    fn streaming(&self) -> bool {
        true
    }
    fn preprocess_response(&self, status: StatusCode, body: &str) -> Result<(), LoopError> {
        // Match the OpenAI adapter's strict envelope, plus a custom non-JSON provider.
        let overflow = match self.0 {
            "OpenAI" => {
                status == StatusCode::BAD_REQUEST
                    && serde_json::from_str::<Value>(body)
                        .is_ok_and(|v| v["error"]["code"] == "context_length_exceeded")
            }
            "custom" => status.as_u16() == 422 && body == "oversized prompt",
            _ => false,
        };
        if overflow {
            return Err(provider_failure(
                ProviderFailureReason::InvalidRequest,
                ProviderClassification {
                    code: UpstreamErrorKind::ContextLengthExceeded,
                    http_status: Some(status.as_u16()),
                    ..Default::default()
                },
            ));
        }
        Err(LoopError::Provider(body.to_owned()))
    }
}

fn stream_client(bodies: Vec<Vec<u8>>) -> (Http, Arc<FaultClient>) {
    let attempts = bodies
        .into_iter()
        .map(|body| {
            Ok(Box::pin(stream::iter([Ok::<_, HttpError>(Bytes::from(body))])) as BodyStream)
        })
        .collect();
    let client = Arc::new(FaultClient(std::sync::Mutex::new(attempts)));
    (Http::from_arc(client.clone()), client)
}

#[test]
fn unsent_output_of_a_failed_attempt_is_discarded() {
    block_on(async {
        let (http, _) = stream_client(vec![
            b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"discard\"}}]}\n\ndata: {\"error\":{\"message\":\"x\"}}\n\n".to_vec(),
            b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"keep\"}}]}\n\ndata: [DONE]\n\n".to_vec(),
        ]);
        let mut turn = CompletionsAdapter::with_client(STREAMING, http)
            .with_resilience(ResilienceConfig {
                initial_backoff: Duration::ZERO,
                ..ResilienceConfig::unbounded()
            })
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap()
            .begin_turn(turn_request(), None)
            .await
            .unwrap();
        let mut events = Vec::new();
        while let Some(event) = turn.next_event(None).await.unwrap() {
            events.push(event);
        }
        let events = format!("{events:?}");
        assert!(events.contains("keep") && !events.contains("discard"));
    });
}

#[test]
fn completed_overflowing_and_locally_limited_streams_are_never_repeated() {
    block_on(async {
        let refusal = |count: usize| {
            let text = "x".repeat(8 * 1024 * 1024);
            format!(
                "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"refusal\":\"{text}\"}}}}]}}\n\n"
            )
            .repeat(count)
            .into_bytes()
        };
        for (body, overflow) in [
            (b"data: [DONE]\n\n\xff".to_vec(), false),
            (
                b"event: error\ndata: {\"code\":\"context_length_exceeded\",\"message\":\"x\"}\n\n"
                    .to_vec(),
                true,
            ),
            (refusal(3), false),
        ] {
            // A second request would find no scripted reply.
            let (http, client) = stream_client(vec![body]);
            let mut turn = CompletionsAdapter::with_client(NamedProvider("OpenAI"), http)
                .with_resilience(ResilienceConfig::unbounded())
                .start_session(SessionConfig::new("session"))
                .await
                .unwrap()
                .begin_turn(turn_request(), None)
                .await
                .unwrap();
            let result = loop {
                match turn.next_event(None).await {
                    Ok(Some(_)) => {}
                    Ok(None) => break Ok(()),
                    Err(error) => break Err(error),
                }
            };
            assert_eq!(
                result.is_err_and(|error| error.is_context_length_exceeded()),
                overflow
            );
            assert!(client.0.lock().unwrap().is_empty());
        }
    });
}

#[test]
fn exhausted_stream_retries_keep_the_last_upstream_classification() {
    block_on(async {
        let body = b"data: {\"error\":{\"code\":\"insufficient_quota\",\"message\":\"SECRET\"},\"status_code\":402}\n\n";
        let (http, _) = stream_client(vec![body.to_vec(); 2]);
        let mut turn = CompletionsAdapter::with_client(STREAMING, http)
            .with_resilience(ResilienceConfig {
                max_retries: 1,
                initial_backoff: Duration::ZERO,
                ..ResilienceConfig::unbounded()
            })
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap()
            .begin_turn(turn_request(), None)
            .await
            .unwrap();
        let error = turn.next_event(None).await.unwrap_err();
        let failure = error.provider_failure().unwrap();
        assert_eq!(failure.reason, ProviderFailureReason::RetryExhausted);
        assert_eq!(failure.upstream.code, UpstreamErrorKind::InsufficientQuota);
        assert_eq!(failure.upstream.http_status, Some(402));
        assert_eq!(failure.accounting.attempts, 2);
        assert!(!error.to_string().contains("SECRET"));
    });
}

#[test]
fn default_policy_observes_provider_classified_overflow_once() {
    block_on(async {
        let mut client = Http::new(Rejections {
            attempts: AtomicUsize::new(0),
            replies: vec![(400, r#"{"error":{"code":"context_length_exceeded"}}"#)],
        });
        let observations = observe(&mut client);
        let mut session = CompletionsAdapter::with_client(NamedProvider("OpenAI"), client)
            .with_authentication(Authentication::bearer("0"))
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let error = session
            .begin_turn(turn_request(), None)
            .await
            .err()
            .unwrap();
        assert!(error.is_context_length_exceeded());
        let events = observations.lock().unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].retry_number, None);
        assert!(matches!(&events[0].cause, RetryCause::HttpRejection(r)
            if r.status == StatusCode::BAD_REQUEST && r.classification == Some("context_length_exceeded")));
    });
}

#[test]
fn failed_refresh_preserves_terminal_401_with_or_without_backoff() {
    struct Revoked;
    #[async_trait]
    impl AuthenticationProvider for Revoked {
        async fn authenticate(
            &self,
            previous: Option<&AuthenticationAttempt>,
        ) -> Result<AuthenticationAttempt, HttpError> {
            if previous.is_some() {
                return Err(HttpError::Other("grant revoked".into()));
            }
            Authentication::bearer("0").authenticate(None).await
        }
    }
    block_on(async {
        for budgeted in [false, true] {
            let mut request = replay_request(
                Arc::new(Rejections {
                    attempts: AtomicUsize::new(0),
                    replies: vec![(401, r#"{"error":{"code":"invalid_api_key"}}"#)],
                }),
                Some(Authentication::new(Revoked)),
                Some(ResilienceConfig {
                    initial_backoff: Duration::ZERO,
                    ..ResilienceConfig::unbounded()
                }),
            );
            if !budgeted {
                request.client = transient_only(request.client);
            }
            let observations = observe(&mut request.client);
            let error = request.open_response().await.unwrap_err();
            assert!(error.to_string().contains("grant revoked"));
            let events = observations.lock().unwrap();
            assert_eq!(events.len(), if budgeted { 2 } else { 1 });
            let terminal = events.last().unwrap();
            assert_eq!(terminal.retry_number, None);
            assert_eq!(terminal.delay, None);
            assert!(matches!(&terminal.cause, RetryCause::HttpRejection(r)
                if r.status == StatusCode::UNAUTHORIZED && r.provider_request_id.as_deref() == Some("req-123")));
            if budgeted {
                assert_eq!(events[0].retry_number, Some(0));
                assert_eq!(events[0].cause, terminal.cause);
                assert!(
                    matches!(&terminal.cause, RetryCause::HttpRejection(r) if r.classification == Some("invalid_api_key"))
                );
            }
        }
    });
}

async fn all_rejections(
    name: &'static str,
    replies: Vec<(u16, &'static str)>,
    retries: usize,
) -> Result<CompletionsTurn, LoopError> {
    let client = Http::new(Rejections {
        attempts: AtomicUsize::new(0),
        replies,
    })
    .with_retry_policy(agentkit_http::HttpRetryPolicy::AllRejections);
    let mut session = CompletionsAdapter::with_client(NamedProvider(name), client)
        .with_authentication(Authentication::new(ExpiringCredentials::default()))
        .with_resilience(ResilienceConfig {
            initial_backoff: Duration::ZERO,
            max_retries: retries,
            ..ResilienceConfig::unbounded()
        })
        .start_session(SessionConfig::new("session"))
        .await
        .unwrap();
    session.begin_turn(turn_request(), None).await
}

#[test]
fn retries_rejections_before_and_during_stream_reopen_with_current_credentials() {
    block_on(async {
        let replies = vec![
            (403, "policy"),
            (401, "expired"),
            (429, r#"{"error":{"code":"insufficient_quota"}}"#),
            (200, ""),
            (401, "new grant expired"),
            (530, "gateway"),
            (400, r#"{"error":{"message":"context_length_exceeded"}}"#),
            (
                200,
                "data: {\"id\":\"ok\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"fresh\"}}]}\n\ndata: [DONE]\n\n",
            ),
        ];
        let mut turn = all_rejections("OpenRouter", replies, 7).await.unwrap();
        while let Some(event) = turn.next_event(None).await.unwrap() {
            if matches!(event, ModelTurnEvent::Finished(_)) {
                return;
            }
        }
        panic!("reopened stream did not finish");
    });
}

#[test]
fn all_rejections_respects_send_cap_and_redacts_final_failure() {
    block_on(async {
        for (status, body, expected) in [
            (
                429,
                r#"{"error":{"code":"insufficient_quota","message":"private"}}"#,
                UpstreamErrorKind::InsufficientQuota,
            ),
            (503, "private", UpstreamErrorKind::Unknown),
        ] {
            let error = all_rejections("OpenAI", vec![(status, body); 2], 1)
                .await
                .err()
                .unwrap();
            let failure = error.provider_failure().unwrap();
            assert_eq!(failure.reason, ProviderFailureReason::RetryExhausted);
            assert_eq!(
                failure.last_attempt_reason,
                Some(ProviderFailureReason::HttpStatus)
            );
            assert_eq!(failure.upstream.http_status, Some(status));
            assert_eq!(failure.upstream.code, expected);
            assert!(!format!("{error:?}").contains("private"));
        }
    });
}

#[test]
fn only_provider_recognized_overflow_is_terminal_before_exhaustion() {
    block_on(async {
        let nested = r#"{"error":{"code":"context_length_exceeded"}}"#;
        let top = r#"{"code":"context_length_exceeded"}"#;
        for (name, status, body) in [("OpenAI", 400, nested), ("custom", 422, "oversized prompt")] {
            let error = all_rejections(name, vec![(status, body)], 1)
                .await
                .err()
                .unwrap();
            assert!(error.is_context_length_exceeded());
        }
        for (name, status, body) in [
            ("OpenAI", 429, nested),
            ("OpenAI", 400, top),
            ("OpenRouter", 429, nested),
            ("custom", 400, nested),
        ] {
            let error = all_rejections(name, vec![(status, body); 2], 1)
                .await
                .err()
                .unwrap();
            assert!(!error.is_context_length_exceeded());
            assert_eq!(
                error.provider_failure().unwrap().reason,
                ProviderFailureReason::RetryExhausted
            );
        }
    });
}

#[test]
fn proactive_authentication_cannot_change_account_on_retry_or_reopen() {
    struct Switched(AtomicUsize);
    #[async_trait]
    impl AuthenticationProvider for Switched {
        fn refresh_before_retry(&self) -> bool {
            true
        }
        async fn authenticate(
            &self,
            _: Option<&AuthenticationAttempt>,
        ) -> Result<AuthenticationAttempt, HttpError> {
            let account = if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                "private-account-a"
            } else {
                "private-account-b"
            };
            Ok(AuthenticationAttempt::stateless(HeaderMap::new()).with_binding(account))
        }
    }
    block_on(async {
        for status in [
            StatusCode::SERVICE_UNAVAILABLE,
            StatusCode::OK,
            StatusCode::UNAUTHORIZED,
        ] {
            let client = Arc::new(SequenceClient {
                statuses: std::sync::Mutex::new(VecDeque::from([status])),
                bodies: std::sync::Mutex::new(Vec::new()),
            });
            let mut request = replay_request(
                client.clone(),
                Some(Authentication::new(Switched(AtomicUsize::new(0)))),
                Some(ResilienceConfig {
                    initial_backoff: Duration::ZERO,
                    ..ResilienceConfig::unbounded()
                }),
            );
            request.client = request
                .client
                .with_retry_policy(agentkit_http::HttpRetryPolicy::AllRejections);
            let error = if status.is_success() {
                request.open_response().await.unwrap();
                request
                    .clone()
                    .replay_stream(RetryCause::StreamInterrupted, None)
                    .await
                    .err()
                    .unwrap()
            } else {
                request.open_response().await.unwrap_err()
            };
            assert_eq!(
                error.provider_failure().unwrap().reason,
                ProviderFailureReason::Authentication
            );
            assert_eq!(client.bodies.lock().unwrap().len(), 1);
            assert!(!format!("{error:?}").contains("private-account"));
        }
    });
}

#[test]
fn proactive_authentication_failure_does_not_resend_cached_credentials() {
    struct Revoked(AtomicUsize);
    #[async_trait]
    impl AuthenticationProvider for Revoked {
        fn refresh_before_retry(&self) -> bool {
            true
        }
        async fn authenticate(
            &self,
            previous: Option<&AuthenticationAttempt>,
        ) -> Result<AuthenticationAttempt, HttpError> {
            assert!(previous.is_none());
            if self.0.fetch_add(1, Ordering::SeqCst) > 0 {
                return Err(HttpError::Other("grant revoked".into()));
            }
            Authentication::bearer("0").authenticate(None).await
        }
    }
    block_on(async {
        let mut request = replay_request(
            Arc::new(Rejections {
                attempts: AtomicUsize::new(0),
                replies: vec![(403, "")],
            }),
            Some(Authentication::new(Revoked(AtomicUsize::new(0)))),
            Some(ResilienceConfig {
                initial_backoff: Duration::ZERO,
                ..ResilienceConfig::unbounded()
            }),
        );
        request.client = request
            .client
            .with_retry_policy(agentkit_http::HttpRetryPolicy::AllRejections);
        let error = request.open_response().await.unwrap_err();
        assert!(error.to_string().contains("grant revoked"));
    });
}

#[test]
fn stream_failures_report_each_wait_and_one_sanitized_end() {
    const REFUSED: &[u8] =
        b"data: {\"error\":{\"code\":\"insufficient_quota\",\"message\":\"SECRET\"},\"status_code\":402}\n\n";
    const DONE: &[u8] = b"data: {\"id\":\"ok\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n";
    #[derive(Clone, Copy, PartialEq)]
    enum End {
        Success,
        Exhausted,
        Cancelled,
    }
    for end in [End::Success, End::Exhausted, End::Cancelled] {
        block_on(async {
            let last = if end == End::Success { DONE } else { REFUSED };
            let (http, _) = stream_client(vec![REFUSED.to_vec(), last.to_vec()]);
            // A cancelled request must not sit out its backoff.
            let backoff = if end == End::Cancelled {
                Duration::from_secs(3600)
            } else {
                Duration::ZERO
            };
            let mut session = CompletionsAdapter::with_client(STREAMING, http)
                .with_resilience(ResilienceConfig {
                    max_retries: 1,
                    initial_backoff: backoff,
                    max_backoff: backoff,
                    ..ResilienceConfig::unbounded()
                })
                .start_session(SessionConfig::new("session"))
                .await
                .unwrap();
            let controller = agentkit_core::CancellationController::new();
            let cancellation = controller.handle().checkpoint();
            let events = Arc::new(std::sync::Mutex::new(Vec::new()));
            let captured = events.clone();
            session.set_retry_observer(Some(Arc::new(move |event| {
                captured.lock().unwrap().push(event);
                if end == End::Cancelled {
                    controller.interrupt();
                }
            })));
            let mut turn = session
                .begin_turn(turn_request(), Some(&cancellation))
                .await
                .unwrap();
            let result = loop {
                match turn.next_event(Some(&cancellation)).await {
                    Ok(Some(_)) => {}
                    Ok(None) => break Ok(()),
                    Err(error) => break Err(error),
                }
            };
            turn.on_cancelled();

            let events = events.lock().unwrap();
            assert!(!format!("{events:?}").contains("SECRET"));
            let [ProviderRetryEvent::Scheduled(progress), terminal] = events.as_slice() else {
                panic!("unexpected events: {events:?}")
            };
            assert_eq!(progress.reason, ProviderFailureReason::ResponseFailed);
            assert_eq!(progress.upstream.code, UpstreamErrorKind::InsufficientQuota);
            assert_eq!(progress.accounting.attempts, 1);
            match (end, terminal) {
                (End::Success, ProviderRetryEvent::Succeeded { accounting, .. }) => {
                    result.unwrap();
                    assert_eq!(accounting.attempts, 2);
                }
                (End::Exhausted, ProviderRetryEvent::Stopped(failure)) => {
                    let error = result.unwrap_err();
                    assert_eq!(failure.reason, ProviderFailureReason::RetryExhausted);
                    assert_eq!(failure.upstream, error.provider_failure().unwrap().upstream);
                    assert_eq!(failure.accounting.attempts, 2);
                }
                (End::Cancelled, ProviderRetryEvent::Stopped(failure)) => {
                    assert!(matches!(result, Err(LoopError::Cancelled)));
                    assert_eq!(failure.reason, ProviderFailureReason::Cancelled);
                    assert_eq!(
                        failure.last_attempt_reason,
                        Some(ProviderFailureReason::ResponseFailed)
                    );
                    assert_eq!(failure.accounting.attempts, 1);
                }
                (_, event) => panic!("unexpected terminal event: {event:?}"),
            }
        });
    }
}

#[test]
fn rejected_opens_are_reported_before_their_wait() {
    block_on(async {
        let http = Http::new(SequenceClient {
            statuses: std::sync::Mutex::new(VecDeque::from([StatusCode::BAD_REQUEST; 2])),
            bodies: std::sync::Mutex::default(),
        });
        let mut session = CompletionsAdapter::with_client(STREAMING, http)
            .with_resilience(ResilienceConfig {
                max_retries: 1,
                initial_backoff: Duration::ZERO,
                ..ResilienceConfig::unbounded()
            })
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let events = Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured = events.clone();
        session.set_retry_observer(Some(Arc::new(move |event| {
            captured.lock().unwrap().push(event);
        })));
        assert!(session.begin_turn(turn_request(), None).await.is_err());
        assert!(matches!(
            events.lock().unwrap().as_slice(),
            [ProviderRetryEvent::Scheduled(progress), ProviderRetryEvent::Stopped(failure)]
                if progress.reason == ProviderFailureReason::HttpStatus
                    && progress.upstream.http_status == Some(400)
                    && failure.reason == ProviderFailureReason::RetryExhausted
                    && failure.accounting.attempts == 2
        ));
    });
}

#[test]
fn the_terminal_event_names_the_last_failure_not_the_last_retry() {
    struct RejectThenHang(AtomicUsize);
    #[async_trait]
    impl HttpClient for RejectThenHang {
        async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
            if self.0.fetch_add(1, Ordering::SeqCst) > 0 {
                return futures_util::future::pending().await;
            }
            Ok(HttpResponse::new(
                StatusCode::SERVICE_UNAVAILABLE,
                HeaderMap::new(),
                request.url,
                Box::pin(stream::empty()),
            ))
        }
    }
    block_on(async {
        let events = Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured = events.clone();
        let mut session = CompletionsAdapter::with_client(
            STREAMING,
            Http::new(RejectThenHang(AtomicUsize::new(0))),
        )
        .with_resilience(ResilienceConfig {
            max_retries: 1,
            attempt_timeout: Some(Duration::from_millis(20)),
            initial_backoff: Duration::ZERO,
            ..ResilienceConfig::unbounded()
        })
        .start_session(SessionConfig::new("session"))
        .await
        .unwrap();
        session.set_retry_observer(Some(Arc::new(move |event| {
            captured.lock().unwrap().push(event);
        })));
        assert!(session.begin_turn(turn_request(), None).await.is_err());
        let events = events.lock().unwrap();
        let [
            ProviderRetryEvent::Scheduled(_),
            ProviderRetryEvent::Stopped(failure),
        ] = events.as_slice()
        else {
            panic!("unexpected events: {events:?}")
        };
        assert_eq!(failure.reason, ProviderFailureReason::RetryExhausted);
        assert_eq!(
            failure.last_attempt_reason,
            Some(ProviderFailureReason::AttemptTimeout)
        );
        assert_eq!(failure.upstream.http_status, None);
    });
}

#[test]
fn a_reactive_refresh_is_reported_before_it_runs_and_always_closed() {
    /// Refuses or completes the refresh, checking it was announced first.
    struct Refresh {
        succeeds: bool,
        events: Arc<std::sync::Mutex<Vec<ProviderRetryEvent>>>,
    }
    #[async_trait]
    impl AuthenticationProvider for Refresh {
        async fn authenticate(
            &self,
            previous: Option<&AuthenticationAttempt>,
        ) -> Result<AuthenticationAttempt, HttpError> {
            if previous.is_some() {
                assert!(matches!(
                    self.events.lock().unwrap().as_slice(),
                    [ProviderRetryEvent::Scheduled(progress)]
                        if progress.reason == ProviderFailureReason::Authentication
                            && progress.upstream.http_status == Some(401)
                ));
                if !self.succeeds {
                    return Err(HttpError::Other("revoked".into()));
                }
            }
            Ok(AuthenticationAttempt::stateless(HeaderMap::new()))
        }
    }
    for succeeds in [false, true] {
        block_on(async {
            let events = Arc::new(std::sync::Mutex::new(Vec::new()));
            let captured = events.clone();
            // The reopened stream closes without a terminal event.
            let http = Http::new(SequenceClient {
                statuses: std::sync::Mutex::new(VecDeque::from([
                    StatusCode::UNAUTHORIZED,
                    StatusCode::OK,
                ])),
                bodies: std::sync::Mutex::default(),
            });
            let mut session = CompletionsAdapter::with_client(STREAMING, http)
                .with_authentication(Authentication::new(Refresh {
                    succeeds,
                    events: events.clone(),
                }))
                .start_session(SessionConfig::new("session"))
                .await
                .unwrap();
            session.set_retry_observer(Some(Arc::new(move |event| {
                captured.lock().unwrap().push(event);
            })));
            let reason = match session.begin_turn(turn_request(), None).await {
                Ok(mut turn) => {
                    assert!(turn.next_event(None).await.unwrap().is_none());
                    ProviderFailureReason::Transport
                }
                Err(_) => ProviderFailureReason::Authentication,
            };
            assert_eq!(reason == ProviderFailureReason::Transport, succeeds);
            let events = events.lock().unwrap();
            assert!(
                matches!(events.as_slice(), [_, ProviderRetryEvent::Stopped(failure)]
                    if failure.reason == reason),
                "{events:?}"
            );
        });
    }
}
