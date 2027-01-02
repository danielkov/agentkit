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
    let resilience = resilience.unwrap_or_default();
    let deadline = resilience.logical_deadline();
    ReplayRequest {
        client: Http::from_arc(client),
        provider: Arc::new(STREAMING),
        body: Bytes::from_static(b"stable request bytes"),
        authentication,
        authentication_attempt: Arc::new(std::sync::Mutex::new(None)),
        tracker: recovery(&resilience, None),
        resilience,
        deadline,
        started: Instant::now(),
    }
}

#[test]
fn every_401_reauthenticates_until_accepted() {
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
            Some(ResilienceConfig {
                initial_backoff: Duration::ZERO,
                ..ResilienceConfig::unbounded()
            }),
        );

        request.open_response(false).await.unwrap();
        assert_eq!(auth_calls.load(Ordering::SeqCst), 3);
        assert_eq!(client.bodies.lock().unwrap().len(), 3);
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
            request.open_response(false).await.unwrap().status(),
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
                .replay_stream(
                    RetryCause::TruncatedStream,
                    Fault::new(ProviderFailureReason::Transport)
                )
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
            assert_eq!(
                error.provider_failure().unwrap().reason,
                ProviderFailureReason::RetryBudget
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
        assert_budget(auth_request.open_response(false).await.unwrap_err());

        let attempt_config = short();
        let attempt_request = ReplayRequest {
            client: Http::new(HangingClient),
            provider: Arc::new(STREAMING),
            body: Bytes::from_static(b"body"),
            authentication: None,
            authentication_attempt: Arc::new(std::sync::Mutex::new(None)),
            deadline: Some(LogicalDeadline::new(attempt_config.retry_budget)),
            tracker: recovery(&attempt_config, None),
            resilience: attempt_config,
            started: Instant::now(),
        };
        assert_budget(attempt_request.open_response(false).await.unwrap_err());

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

        // Full jitter can produce a near-zero delay. A server hint makes the
        // wait longer than the remaining deadline on every run.
        struct RetryAfter(AtomicUsize);
        #[async_trait]
        impl HttpClient for RetryAfter {
            async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
                self.0.fetch_add(1, Ordering::SeqCst);
                let mut headers = HeaderMap::new();
                headers.insert(header::RETRY_AFTER, HeaderValue::from_static("10"));
                Ok(HttpResponse::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    headers,
                    request.url,
                    Box::pin(stream::empty()),
                ))
            }
        }
        let backoff_client = Arc::new(RetryAfter(AtomicUsize::new(0)));
        let backoff_request = replay_request(backoff_client.clone(), None, Some(short()));
        assert_budget(backoff_request.open_response(false).await.unwrap_err());
        assert_eq!(backoff_client.0.load(Ordering::SeqCst), 1);

        let stream_deadline = LogicalDeadline::new(Duration::from_millis(20));
        let mut turn = CompletionsTurn::streaming(
            Box::pin(stream::pending()),
            Arc::new(|_, _, _| {}),
            None,
            Some(stream_deadline),
            TruncatedStreamDetector::default(),
            None,
        );
        assert_budget(turn.next_event(None).await.unwrap_err());
    });
}

#[test]
fn missing_terminal_event_without_replay_is_an_error() {
    block_on(async {
        let mut turn = CompletionsTurn::streaming(
            Box::pin(stream::empty()),
            Arc::new(|_, _, _| {}),
            None,
            None,
            TruncatedStreamDetector::default(),
            None,
        );
        assert!(turn.next_event(None).await.is_err());
    });
}

#[test]
fn stream_routes_protocol_errors_to_recovery() {
    block_on(async {
        let replay_calls = Arc::new(AtomicUsize::new(0));
        let replay_counter = replay_calls.clone();
        let replay: StreamReplay = Box::new(move |_, _| {
            replay_counter.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Err(StopReason::SendLimit.error()) })
        });
        let initial = stream::iter([Err(HttpError::Other("protocol failure".into()))]);
        let mut turn = CompletionsTurn::streaming(
            Box::pin(initial),
            Arc::new(|_, _, _| {}),
            None,
            Some(LogicalDeadline::new(Duration::from_secs(1))),
            TruncatedStreamDetector::default(),
            Some(replay),
        );

        let error = turn.next_event(None).await.unwrap_err();
        assert_eq!(
            error.provider_failure().unwrap().reason,
            ProviderFailureReason::RetryExhausted
        );
        assert_eq!(replay_calls.load(Ordering::SeqCst), 1);
    });
}

#[test]
fn stream_retries_before_and_after_output() {
    block_on(async {
        let replay_calls = Arc::new(AtomicUsize::new(0));
        let replay_counter = replay_calls.clone();
        let controller = recovery(&ResilienceConfig::default(), None);
        let replay: StreamReplay = Box::new(move |_, fault| {
            if let Action::Stop(stop) = controller.decide(fault) {
                return Box::pin(async move { Err(stop.error()) });
            }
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
            Some(LogicalDeadline::new(Duration::from_secs(1))),
            TruncatedStreamDetector::default(),
            Some(replay),
        );

        assert!(matches!(
            turn.next_event(None).await.unwrap(),
            Some(ModelTurnEvent::Delta(_))
        ));
        assert_eq!(replay_calls.load(Ordering::SeqCst), 1);
        while !matches!(
            turn.next_event(None).await.unwrap().unwrap(),
            ModelTurnEvent::ResponseAttemptSuperseded
        ) {}
        assert_eq!(replay_calls.load(Ordering::SeqCst), 2);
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
        .start_session(SessionConfig::new("session"))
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
fn stream_failures_retry_until_success_or_invalid_input() {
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
                b"data: {\"error\":{\"code\":\"rate_limit_error\"},\"status_code\":402}\n\n",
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
            Err(HttpError::InvalidUrl("refused".into())),
        ])
        .await;
        let failure = loop {
            match turn.next_event(None).await {
                Ok(Some(_)) => continue,
                Ok(None) => panic!("local error was swallowed"),
                Err(error) => break error,
            }
        };
        assert_eq!(StopReason::of(&failure), Some(StopReason::InvalidInput));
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
fn rejections_report_the_most_specific_classification() {
    use agentkit_loop::UpstreamErrorKind::*;
    block_on(async {
        for (rejection, expected) in [
            (
                r#"{"error":{"code":429,"metadata":{"raw":"{\"error\":{\"code\":\"insufficient_quota\"}}"}}}"#,
                Some(InsufficientQuota),
            ),
            (
                r#"{"error":{"code":"insufficient_quota","metadata":{"raw":{"error":{"type":"content_filter"}}}}}"#,
                Some(ContentPolicyViolation),
            ),
            (
                r#"{"error":{"code":429,"metadata":{"error_type":"content_policy_violation","raw":{"error":{"code":"rate_limit_exceeded"}}}}}"#,
                Some(ContentPolicyViolation),
            ),
            (
                r#"{"error":{"code":"permission_denied","metadata":{"raw":{"error":{"code":"context_length_exceeded"}}}}}"#,
                Some(PermissionDenied),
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
            let request = replay_request(
                client.clone(),
                None,
                Some(ResilienceConfig {
                    // Observe the first rejection, which would otherwise be retried.
                    max_retries: if expected.is_some() { 0 } else { usize::MAX },
                    initial_backoff: Duration::ZERO,
                    max_backoff: Duration::ZERO,
                    ..ResilienceConfig::unbounded()
                }),
            );
            let result = request.open_response(false).await;
            if let Some(kind) = expected {
                let error = request.tracker.finish(result.unwrap_err());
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
        let request = || {
            replay_request(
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
            )
        };
        let error = request().authentication_attempt().await.unwrap_err();
        assert_eq!(
            error.provider_failure().unwrap().reason,
            ProviderFailureReason::RetryExhausted
        );
        let previous = AuthenticationAttempt::new(HeaderMap::new(), ());
        let error = request()
            .acquire_credentials(Some(&previous))
            .await
            .unwrap_err();
        assert_eq!(
            error.provider_failure().unwrap().reason,
            ProviderFailureReason::RetryExhausted
        );

        let response = HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            "https://example.test".into(),
            Box::pin(stream::iter([Ok(Bytes::from_static(b"partial"))]).chain(stream::pending())),
        );
        assert!(matches!(
            request().read_response_text(response).await,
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
            request.open_response(false).await.unwrap().status(),
            StatusCode::OK
        );
    });
}

#[test]
fn explicit_send_limit_caps_unknown_gateway_rejections() {
    block_on(async {
        let client = Arc::new(RateLimitClient {
            rejections: usize::MAX,
            rejection: r#"{"error":{"code":429,"metadata":{"raw":"private"}}}"#,
            calls: AtomicUsize::new(0),
        });
        let request = replay_request(
            client.clone(),
            None,
            Some(ResilienceConfig {
                max_retries: 3,
                initial_backoff: Duration::ZERO,
                max_backoff: Duration::ZERO,
                ..ResilienceConfig::unbounded()
            }),
        );
        let error = request.open_response(false).await.unwrap_err();
        assert_eq!(
            error.provider_failure().unwrap().reason,
            ProviderFailureReason::RetryExhausted
        );
        assert!(!error.to_string().contains("private"));
        assert_eq!(client.calls.load(Ordering::SeqCst), 4);
    });
}

#[test]
fn transport_errors_report_exhaustion_for_explicit_limits() {
    block_on(async {
        for (streaming, opening) in [(true, true), (true, false), (false, false)] {
            let reset = std::io::Error::other("reset");
            let fault = if opening {
                Err(HttpError::request(reset))
            } else {
                Ok(Box::pin(stream::iter([Err(HttpError::body(reset))])) as BodyStream)
            };
            let client = FaultClient(std::sync::Mutex::new([fault].into()));
            let adapter =
                CompletionsAdapter::with_client(Provider { streaming }, Http::new(client))
                    .with_resilience(ResilienceConfig::no_retries());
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
                Some(ProviderFailureReason::RetryExhausted)
            );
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
fn invalid_buffered_utf8_with_disabled_retries() {
    block_on(async {
        let body: BodyStream = Box::pin(stream::iter([Ok(Bytes::from_static(b"\xff"))]));
        let client = FaultClient(std::sync::Mutex::new([Ok(body)].into()));
        let adapter =
            CompletionsAdapter::with_client(Provider { streaming: false }, Http::new(client))
                .with_resilience(ResilienceConfig::no_retries());
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let Err(error) = session.begin_turn(turn_request(), None).await else {
            panic!("accepted invalid body")
        };
        assert_eq!(
            error.provider_failure().unwrap().last_attempt_reason,
            Some(ProviderFailureReason::Protocol)
        );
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
                max_retries: 3,
                initial_backoff: Duration::ZERO,
                attempt_timeout: Some(Duration::from_millis(10)),
                ..ResilienceConfig::unbounded()
            }),
        );
        let observations = observe(&mut request.client);
        assert_eq!(
            request.open_response(false).await.unwrap().status(),
            StatusCode::OK
        );
        assert_eq!(request.tracker.retries(), 3);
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
            agentkit_http::sleep(Duration::from_millis(5)).await;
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
            agentkit_http::sleep(Duration::from_millis(20)).await;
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
        assert!(
            request
                .open_response(false)
                .await
                .unwrap()
                .status()
                .is_success()
        );
    });
}

#[test]
fn comments_keep_stream_alive() {
    use futures_util::StreamExt;
    block_on(async {
        let comments = stream::iter(0..10).then(|_| async {
            agentkit_http::sleep(Duration::from_millis(5)).await;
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
        // A 401 identifies the exact
        // rejected grant. Other checks must be proactive.
        assert_eq!(
            previous.and_then(|p| p.state::<usize>()).copied(),
            match generation {
                2 => Some(1),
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
        if body == "capacity" {
            headers.insert("x-should-retry", HeaderValue::from_static("false"));
        }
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
        self.0 != "buffered"
    }
    fn preprocess_response(&self, status: StatusCode, body: &str) -> Result<(), LoopError> {
        match self.0 {
            "cancel" | "buffered" => return Err(LoopError::Cancelled),
            "unbuilt" => return Err(StopReason::InvalidInput.error()),
            "completed" => return Err(StopReason::AlreadyCompleted.error()),
            _ => {}
        }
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
fn completed_and_overflowing_streams_are_never_repeated() {
    block_on(async {
        for (body, overflow) in [
            (b"data: [DONE]\n\n\xff".to_vec(), false),
            (
                b"event: error\ndata: {\"code\":\"context_length_exceeded\",\"message\":\"x\"}\n\n"
                    .to_vec(),
                true,
            ),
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
            match result {
                Ok(()) => assert!(!overflow),
                Err(error) => assert!(overflow && error.is_context_length_exceeded()),
            }
            assert!(client.0.lock().unwrap().is_empty());
        }
    });
}

#[test]
fn exhausted_stream_retries_keep_the_last_upstream_classification() {
    block_on(async {
        let body = b"data: {\"error\":{\"code\":\"rate_limit_error\",\"message\":\"SECRET\"},\"status_code\":402}\n\n";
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
        assert_eq!(failure.upstream.code, UpstreamErrorKind::RateLimitError);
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
fn failed_refresh_preserves_terminal_401_at_the_send_limit() {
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
        {
            let mut request = replay_request(
                Arc::new(Rejections {
                    attempts: AtomicUsize::new(0),
                    replies: vec![(401, r#"{"error":{"code":"invalid_api_key"}}"#)],
                }),
                Some(Authentication::new(Revoked)),
                Some(ResilienceConfig {
                    max_retries: 1,
                    initial_backoff: Duration::ZERO,
                    ..ResilienceConfig::unbounded()
                }),
            );
            let observations = observe(&mut request.client);
            let error = request.open_response(false).await.unwrap_err();
            assert_eq!(
                error.provider_failure().unwrap().reason,
                ProviderFailureReason::RetryExhausted
            );
            let events = observations.lock().unwrap();
            assert_eq!(events.len(), 2);
            let terminal = events.last().unwrap();
            assert_eq!(terminal.retry_number, None);
            assert_eq!(terminal.delay, None);
            assert!(matches!(&terminal.cause, RetryCause::HttpRejection(r)
                if r.status == StatusCode::UNAUTHORIZED && r.provider_request_id.as_deref() == Some("req-123")));
            {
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
    });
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
fn router_rejection_signals_and_attempt_bound() {
    block_on(async {
        let error = all_rejections("OpenRouter", vec![(503, "capacity"); 2], 1)
            .await
            .err()
            .unwrap();
        assert_eq!(
            error.provider_failure().unwrap().reason,
            ProviderFailureReason::RetryExhausted
        );
        let mut headers = HeaderMap::new();
        let now = std::time::UNIX_EPOCH.elapsed().unwrap();
        headers.insert(
            "x-ratelimit-reset",
            (now.as_millis() + 60_000).to_string().parse().unwrap(),
        );
        assert!(
            (Duration::from_secs(50)..=Duration::from_secs(60))
                .contains(&router_reset(&headers).unwrap())
        );
        headers.insert("x-ratelimit-reset", HeaderValue::from_static("0"));
        headers.insert("retry-after", HeaderValue::from_static("30"));
        assert_eq!(router_hint(&headers), Some(Duration::from_secs(30)));
        let response = HttpResponse::new(
            StatusCode::BAD_REQUEST,
            headers,
            STREAMING.endpoint_url().into(),
            Box::pin(stream::pending()),
        );
        let start = Instant::now();
        assert!(
            rejection_body(response, Some(Duration::from_millis(10)), None)
                .await
                .is_none()
        );
        assert!(start.elapsed() < Duration::from_secs(1));
    });
}

#[test]
fn invalid_reqwest_builder_is_not_a_disconnect() {
    let err = reqwest::Client::new().get(":").build().unwrap_err();
    let error = http_fault(&HttpError::request(err), ProviderFailureReason::Transport).unwrap_err();
    assert_eq!(StopReason::of(&error), Some(StopReason::InvalidInput));
}

#[test]
fn provider_hooks_cannot_stop_a_retry() {
    block_on(async {
        for (name, status) in [
            ("cancel", 503),
            ("buffered", 200),
            ("unbuilt", 503),
            ("completed", 200),
            ("OpenAI", 404),
        ] {
            let body = "event: error\ndata: {\"error\":{\"message\":\"x\"}}\n\n";
            let err = match all_rejections(name, vec![(status, body); 2], 1).await {
                Ok(mut turn) => turn.next_event(None).await.unwrap_err(),
                Err(err) => err,
            };
            let failure = err.provider_failure().unwrap();
            assert_eq!(failure.reason, ProviderFailureReason::RetryExhausted);
            assert_eq!(failure.accounting.attempts, 2);
        }
    });
}

/// The rule in `agentkit_loop::inference`. Do not exempt an error here.
#[test]
fn no_provider_error_stops_a_turn() {
    struct Script(std::sync::Mutex<VecDeque<(u16, Bytes, Option<Bytes>)>>);
    #[async_trait]
    impl HttpClient for Script {
        async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
            let (status, first, second) = self.0.lock().unwrap().pop_front().unwrap();
            if status == 0 {
                return Err(HttpError::request(std::io::Error::other("reset")));
            }
            let mut headers = HeaderMap::new();
            headers.insert("x-should-retry", HeaderValue::from_static("false"));
            let chunks: Vec<_> = std::iter::once(first).chain(second).map(Ok).collect();
            Ok(HttpResponse::new(
                StatusCode::from_u16(status).unwrap(),
                headers,
                request.url,
                Box::pin(stream::iter(chunks)),
            ))
        }
    }
    let kinds = [
        "invalid_request_error",
        "model_not_found",
        "invalid_api_key",
        "permission_denied",
        "insufficient_quota",
        "content_policy_violation",
        "rate_limit_exceeded",
        "server_error",
        "made_up_error",
    ];
    let partial = Bytes::from_static(
        b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"}}]}\n\n",
    );
    let refusal = "x".repeat(17 * 1024 * 1024);
    let mut script = VecDeque::from([(0, Bytes::new(), None)]);
    script.extend((300..600).map(|status| (status, Bytes::new(), None)));
    for kind in kinds {
        let error = format!(r#"{{"error":{{"code":"{kind}"}}}}"#);
        script.push_back((400, error.clone().into(), None));
        let frame = Bytes::from(format!("data: {error}\n\n"));
        script.push_back((200, frame.clone(), None));
        script.push_back((200, partial.clone(), Some(frame)));
    }
    script.extend([
        // The arguments are cut off, but the stream still says that it is done.
        (
            200,
            Bytes::from_static(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"shell\",\"arguments\":\"{\\\"a\"}}]}}]}\n\ndata: [DONE]\n\n"),
            None,
        ),
        (
            200,
            format!("data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"refusal\":\"{refusal}\"}}}}]}}\n\n").into(),
            None,
        ),
        (
            200,
            Bytes::from_static(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"recovered\"}}]}\n\ndata: [DONE]\n\n"),
            None,
        ),
    ]);
    block_on(async {
        for name in ["OpenAI", "OpenRouter"] {
            let client = Http::new(Script(std::sync::Mutex::new(script.clone())));
            let mut turn = CompletionsAdapter::with_client(NamedProvider(name), client)
                .with_resilience(ResilienceConfig {
                    initial_backoff: Duration::ZERO,
                    max_backoff: Duration::ZERO,
                    ..ResilienceConfig::unbounded()
                })
                .start_session(SessionConfig::new("session"))
                .await
                .unwrap()
                .begin_turn(turn_request(), None)
                .await
                .unwrap();
            let mut superseded = 0;
            loop {
                match turn.next_event(None).await.unwrap().unwrap() {
                    ModelTurnEvent::Finished(result) => {
                        assert!(format!("{result:?}").contains("recovered"));
                        break;
                    }
                    ModelTurnEvent::ResponseAttemptSuperseded => superseded += 1,
                    _ => {}
                }
            }
            assert!(superseded >= kinds.len());
        }
    });
}

#[test]
fn retries_rejections_before_and_during_stream_reopen_with_current_credentials() {
    block_on(async {
        let replies = vec![
            (403, "policy"),
            (401, "expired"),
            (429, r#"{"error":{"code":"rate_limit_exceeded"}}"#),
            (200, ""),
            (403, "gateway refusal"),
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
fn proactive_authentication_follows_the_current_login_on_retry_or_reopen() {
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
                statuses: std::sync::Mutex::new(VecDeque::from([status, StatusCode::OK])),
                bodies: std::sync::Mutex::new(Vec::new()),
            });
            let request = replay_request(
                client.clone(),
                Some(Authentication::new(Switched(AtomicUsize::new(0)))),
                Some(ResilienceConfig {
                    initial_backoff: Duration::ZERO,
                    ..ResilienceConfig::unbounded()
                }),
            );
            request.open_response(false).await.unwrap();
            if status.is_success() {
                let fault = Fault::new(ProviderFailureReason::Transport);
                assert!(
                    request
                        .replay_stream(RetryCause::StreamInterrupted, fault)
                        .await
                        .is_ok()
                );
            }
            assert_eq!(client.bodies.lock().unwrap().len(), 2);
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
            match self.0.fetch_add(1, Ordering::SeqCst) {
                0 => Authentication::bearer("0").authenticate(None).await,
                1..5 => Err(HttpError::Other("grant revoked".into())),
                _ => Authentication::bearer("1").authenticate(None).await,
            }
        }
    }
    block_on(async {
        let request = replay_request(
            Arc::new(Rejections {
                attempts: AtomicUsize::new(0),
                replies: vec![(403, ""), (200, "")],
            }),
            Some(Authentication::new(Revoked(AtomicUsize::new(0)))),
            Some(ResilienceConfig {
                initial_backoff: Duration::ZERO,
                ..ResilienceConfig::unbounded()
            }),
        );
        // The client asserts the credential of each send.
        request.open_response(false).await.unwrap();
    });
}

#[test]
fn stream_failures_report_each_wait_and_one_sanitized_end() {
    const REFUSED: &[u8] =
        b"data: {\"error\":{\"code\":\"rate_limit_error\",\"message\":\"SECRET\"},\"status_code\":402}\n\n";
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
            assert_eq!(progress.upstream.code, UpstreamErrorKind::RateLimitError);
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
                        if progress.reason == ProviderFailureReason::HttpStatus
                            && progress.upstream.http_status == Some(401)
                ));
                if !self.succeeds {
                    // The send limit ends this refresh.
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
                .with_resilience(ResilienceConfig {
                    max_retries: 1,
                    ..Default::default()
                })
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
                    turn.next_event(None)
                        .await
                        .unwrap_err()
                        .provider_failure()
                        .unwrap()
                        .reason
                }
                Err(error) => error.provider_failure().unwrap().reason,
            };
            assert_eq!(reason, ProviderFailureReason::RetryExhausted);
            let events = events.lock().unwrap();
            assert!(
                matches!(events.as_slice(), [_, ProviderRetryEvent::Stopped(failure)]
                    if failure.reason == reason),
                "{events:?}"
            );
        });
    }
}

#[test]
fn default_direct_session_retries_malformed_buffered_and_streaming_responses() {
    block_on(async {
        for streaming in [false, true] {
            let (bad, good): (&[u8], &[u8]) = if streaming {
                (b"data: invalid\n\n", b"data: [DONE]\n\n")
            } else {
                (b"invalid", br#"{"id":"ok","choices":[{"message":{"content":"hello"},"finish_reason":"stop"}]}"#)
            };
            let (http, client) = stream_client(vec![bad.to_vec(), good.to_vec()]);
            let mut session = CompletionsAdapter::with_client(Provider { streaming }, http)
                .start_session(SessionConfig::new("session"))
                .await
                .unwrap();
            let events = Arc::new(std::sync::Mutex::new(Vec::new()));
            let observed = events.clone();
            session.set_retry_observer(Some(Arc::new(move |event| {
                observed.lock().unwrap().push(event)
            })));
            let mut turn = session.begin_turn(turn_request(), None).await.unwrap();
            while !matches!(
                turn.next_event(None).await.unwrap().unwrap(),
                ModelTurnEvent::Finished(_)
            ) {}
            assert!(client.0.lock().unwrap().is_empty());
            assert!(
                matches!(events.lock().unwrap().as_slice(), [ProviderRetryEvent::Scheduled(_),ProviderRetryEvent::Succeeded {accounting,..}] if accounting.attempts == 2)
            );
        }
    });
}

#[test]
fn credential_errors_inside_successful_responses_refresh() {
    block_on(async {
        for streaming in [false, true] {
            let rejected: &[u8] = if streaming {
                b"data: {\"error\":{\"code\":\"invalid_api_key\"}}\n\n"
            } else {
                br#"{"error":{"code":"invalid_api_key"}}"#
            };
            let calls = Arc::new(AtomicUsize::new(0));
            let (http, _) = stream_client(vec![rejected.to_vec(); 2]);
            let adapter = CompletionsAdapter::with_client(Provider { streaming }, http)
                .with_authentication(Authentication::new(RefreshingAuth {
                    calls: calls.clone(),
                }))
                .with_resilience(ResilienceConfig {
                    max_retries: 1,
                    ..ResilienceConfig::unbounded()
                });
            let mut session = adapter
                .start_session(SessionConfig::new("session"))
                .await
                .unwrap();
            let error = match session.begin_turn(turn_request(), None).await {
                Err(error) => error,
                Ok(mut turn) => turn.next_event(None).await.unwrap_err(),
            };
            let failure = error.provider_failure().unwrap();
            assert_eq!(failure.reason, ProviderFailureReason::RetryExhausted);
            assert_eq!(failure.accounting.attempts, 2);
            assert_eq!(calls.load(Ordering::SeqCst), 2);
        }
    });
}
