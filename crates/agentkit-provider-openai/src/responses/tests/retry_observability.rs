use super::*;
use agentkit_core::CancellationController;

const OVERLOADED: &str = r#"event: response.created
data: {"type":"response.created","sequence_number":1,"response":{"id":"private-id","model":"private-model"}}

event: response.failed
data: {"type":"response.failed","sequence_number":2,"response":{"error":{"type":"service_unavailable_error","code":"server_is_overloaded","message":"SECRET-PROMPT-CREDENTIAL"}}}

"#;

fn policy(retries: usize) -> ResilienceConfig {
    instant_retries(retries, 120)
}

async fn observed(
    config: OpenAIResponsesConfig,
    responses: Vec<WireResponse>,
) -> (
    OpenAIResponsesSession,
    Arc<Mutex<Vec<ProviderRetryEvent>>>,
    Arc<ScriptedClient>,
) {
    let client = Arc::new(ScriptedClient {
        responses: Mutex::new(responses.into()),
        requests: Mutex::new(Vec::new()),
    });
    let mut session = OpenAIResponsesAdapter::with_client(config, Http::from_arc(client.clone()))
        .start_session(SessionConfig::new("session"))
        .await
        .unwrap();
    let events = Arc::new(Mutex::new(Vec::new()));
    let capture = events.clone();
    session.set_retry_observer(Some(Arc::new(move |event| {
        capture.lock().unwrap().push(event)
    })));
    (session, events, client)
}

async fn finish(turn: &mut OpenAIResponsesTurn) -> Result<usize, LoopError> {
    let mut results = 0;
    while let Some(event) = turn.next_event(None).await? {
        if matches!(event, ModelTurnEvent::Finished(_)) {
            results += 1;
        }
    }
    Ok(results)
}

#[tokio::test]
async fn initial_retries_are_live_before_begin_turn_returns_and_cancelled_wait_is_not_completed() {
    let mut overloaded = wire(StatusCode::SERVICE_UNAVAILABLE, "SECRET-BODY");
    overloaded
        .headers
        .insert("retry-after", HeaderValue::from_static("60"));
    let (mut session, events, client) = observed(
        OpenAIResponsesConfig::new("SECRET-CREDENTIAL", "private-model").with_resilience(policy(1)),
        vec![overloaded],
    )
    .await;
    let observations = capture_http(&mut session);
    let controller = CancellationController::new();
    let cancellation = TurnCancellation::new(controller.handle());
    let future = session.begin_turn(request(), Some(&cancellation));
    futures_util::pin_mut!(future);
    assert!(futures_util::poll!(future.as_mut()).is_pending());
    {
        let events = events.lock().unwrap();
        let ProviderRetryEvent::Scheduled(progress) = events[0] else {
            panic!("missing live retry")
        };
        assert_eq!(progress.accounting.attempts, 1);
        assert_eq!(progress.next_delay, Duration::from_secs(60));
        assert_eq!(progress.accounting.completed_backoff, Duration::ZERO);
        assert_eq!(progress.upstream.http_status, Some(503));
    }
    controller.interrupt();
    assert!(matches!(future.await, Err(LoopError::Cancelled)));
    let observations = observations.lock().unwrap();
    assert_eq!(observations.len(), 2);
    assert_eq!(observations[0].retry_number, Some(0));
    assert_eq!(observations[1].retry_number, None);
    assert_eq!(observations[0].cause, observations[1].cause);
    let events = events.lock().unwrap();
    let ProviderRetryEvent::Stopped(failure) = events[1] else {
        panic!("missing cancellation summary")
    };
    assert_eq!(failure.reason, ProviderFailureReason::Cancelled);
    assert_eq!(failure.accounting.attempts, 1);
    assert_eq!(failure.accounting.completed_backoff, Duration::ZERO);
    assert_eq!(failure.upstream.http_status, Some(503));
    assert_eq!(events.len(), 2);
    assert_eq!(client.requests.lock().unwrap().len(), 1);
    assert!(!serde_json::to_string(&*events).unwrap().contains("SECRET"));
}

fn capture_http(
    session: &mut OpenAIResponsesSession,
) -> Arc<Mutex<Vec<agentkit_http::RetryObservation>>> {
    let observations = Arc::new(Mutex::new(Vec::new()));
    let captured = observations.clone();
    session.client = session.client.clone().with_retry_observer(move |event| {
        captured.lock().unwrap().push(event);
    });
    observations
}

#[tokio::test]
async fn deadline_during_backoff_reports_the_scheduled_rejection_as_terminal() {
    let mut response = wire(StatusCode::TOO_MANY_REQUESTS, "");
    response
        .headers
        .insert("retry-after", HeaderValue::from_static("60"));
    response
        .headers
        .insert("x-request-id", HeaderValue::from_static("req_backoff"));
    let config =
        OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(ResilienceConfig {
            retry_budget: Duration::from_millis(100),
            ..policy(1)
        });
    let (mut session, _, client) = observed(config, vec![response]).await;
    let observations = capture_http(&mut session);
    assert!(session.begin_turn(request(), None).await.is_err());
    assert_eq!(client.requests.lock().unwrap().len(), 1);
    let observations = observations.lock().unwrap();
    assert_eq!(observations.len(), 2);
    assert!(observations[0].retry_number.is_some());
    assert_eq!(observations[1].retry_number, None);
    assert_eq!(observations[0].cause, observations[1].cause);
    let RetryCause::HttpRejection(rejection) = &observations[1].cause else {
        panic!("expected rejection")
    };
    assert_eq!(rejection.status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        rejection.provider_request_id.as_deref(),
        Some("req_backoff")
    );
}

#[tokio::test]
async fn late_wake_or_dropped_backoff_finalizes_the_pending_rejection_once() {
    for drop_wait in [false, true] {
        let mut response = wire(StatusCode::TOO_MANY_REQUESTS, "");
        response
            .headers
            .insert("x-request-id", HeaderValue::from_static("req_pending"));
        let config =
            OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(ResilienceConfig {
                initial_backoff: Duration::from_millis(50),
                max_backoff: Duration::from_millis(50),
                retry_budget: Duration::from_millis(100),
                ..policy(1)
            });
        let (mut session, _, client) = observed(config, vec![response]).await;
        let observations = capture_http(&mut session);
        let mut opening = Box::pin(session.begin_turn(request(), None));
        assert!(futures_util::poll!(opening.as_mut()).is_pending());
        if drop_wait {
            drop(opening);
        } else {
            // Do not poll the opening future until both timers are ready.
            tokio::time::sleep(Duration::from_millis(125)).await;
            let error = opening.await.err().unwrap();
            assert_eq!(
                error.provider_failure().unwrap().reason,
                ProviderFailureReason::RetryBudget
            );
        }
        assert_eq!(client.requests.lock().unwrap().len(), 1);
        let observations = observations.lock().unwrap();
        assert_eq!(observations.len(), 2);
        assert_eq!(observations[0].retry_number, Some(0));
        assert_eq!(observations[1].retry_number, None);
        assert_eq!(observations[0].cause, observations[1].cause);
        let RetryCause::HttpRejection(rejection) = &observations[1].cause else {
            panic!("expected rejection")
        };
        assert_eq!(
            rejection.provider_request_id.as_deref(),
            Some("req_pending")
        );
    }
}

#[tokio::test]
async fn refreshed_rejection_is_terminal_only_if_cancellation_prevents_the_resend() {
    for cancel in [false, true] {
        let mut response = wire(StatusCode::UNAUTHORIZED, "");
        response
            .headers
            .insert("x-request-id", HeaderValue::from_static("req_refresh"));
        let (mut session, _, client) = observed(
            OpenAIResponsesConfig::new("secret", "gpt-test"),
            vec![response, wire(StatusCode::OK, SUCCESS)],
        )
        .await;
        let controller = CancellationController::new();
        let cancellation = TurnCancellation::new(controller.handle());
        let observations = Arc::new(Mutex::new(Vec::new()));
        let captured = observations.clone();
        session.client = session.client.clone().with_retry_observer(move |event| {
            if cancel && event.retry_number.is_some() {
                controller.interrupt();
            }
            captured.lock().unwrap().push(event);
        });
        let result = session.begin_turn(request(), Some(&cancellation)).await;
        let observations = observations.lock().unwrap();
        assert_eq!(observations[0].retry_number, Some(0));
        let RetryCause::HttpRejection(rejection) = &observations[0].cause else {
            panic!("expected rejection")
        };
        assert_eq!(
            rejection.provider_request_id.as_deref(),
            Some("req_refresh")
        );
        if cancel {
            assert!(matches!(result, Err(LoopError::Cancelled)));
            assert_eq!(client.requests.lock().unwrap().len(), 1);
            assert_eq!(observations.len(), 2);
            assert_eq!(observations[1].retry_number, None);
            assert_eq!(observations[0].cause, observations[1].cause);
        } else {
            assert!(result.is_ok());
            assert_eq!(client.requests.lock().unwrap().len(), 2);
            assert_eq!(observations.len(), 1);
        }
    }
}

#[tokio::test]
async fn http_replays_distinguish_clean_eof_from_explicit_provider_failure() {
    let (mut session, _, _) = observed(
        OpenAIResponsesConfig::chatgpt_private("private-model", "SECRET")
            .with_resilience(policy(2)),
        vec![
            wire(StatusCode::OK, ""),
            wire(StatusCode::OK, OVERLOADED),
            wire(StatusCode::OK, OVERLOADED),
        ],
    )
    .await;
    let observations = capture_http(&mut session);
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    finish(&mut turn).await.unwrap_err();
    let observations = observations.lock().unwrap();
    assert_eq!(observations.len(), 2);
    assert_eq!(observations[0].cause, RetryCause::TruncatedStream);
    assert_eq!(observations[1].cause, RetryCause::ProviderFailure);
}

#[tokio::test]
async fn failed_immediate_refresh_reports_only_the_terminal_http_rejection() {
    let config = OpenAIResponsesConfig::new("secret", "gpt-test").with_authentication_provider(
        BindingChangingAuth {
            calls: Arc::new(AtomicUsize::new(0)),
        },
    );
    let mut response = wire(StatusCode::UNAUTHORIZED, "");
    response
        .headers
        .insert("x-request-id", HeaderValue::from_static("req_immediate"));
    let (mut session, _, client) = observed(config, vec![response]).await;
    let observations = capture_http(&mut session);
    assert!(session.begin_turn(request(), None).await.is_err());
    assert_eq!(client.requests.lock().unwrap().len(), 1);
    let observations = observations.lock().unwrap();
    assert_eq!(observations.len(), 1);
    assert_eq!(observations[0].retry_number, None);
    let RetryCause::HttpRejection(rejection) = &observations[0].cause else {
        panic!("expected rejection")
    };
    assert_eq!(
        rejection.provider_request_id.as_deref(),
        Some("req_immediate")
    );
}

#[tokio::test]
async fn stream_exhaustion_preserves_two_classification_layers_and_is_finalized_once() {
    let (mut session, events, client) = observed(
        OpenAIResponsesConfig::chatgpt_private("private-model", "SECRET")
            .with_resilience(policy(3)),
        vec![wire(StatusCode::OK, OVERLOADED); 4],
    )
    .await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    let error = finish(&mut turn).await.unwrap_err();
    let failure = error.provider_failure().unwrap();
    assert_eq!(failure.reason, ProviderFailureReason::RetryExhausted);
    assert_eq!(
        failure.last_attempt_reason,
        Some(ProviderFailureReason::ResponseFailed)
    );
    assert_eq!(
        failure.upstream.error_type,
        UpstreamErrorKind::ServiceUnavailableError
    );
    assert_eq!(failure.upstream.code, UpstreamErrorKind::ServerIsOverloaded);
    assert_eq!(failure.accounting.attempts, 4);
    assert_eq!(failure.accounting.completed_backoff, Duration::ZERO);
    assert!(turn.next_event(None).await.unwrap().is_none());
    let events = events.lock().unwrap();
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderRetryEvent::Stopped(_)))
            .count(),
        1
    );
    assert_eq!(events.last(), Some(&ProviderRetryEvent::Stopped(*failure)));
    assert_eq!(client.requests.lock().unwrap().len(), 4);
    let rendered = format!(
        "{error:?} {error} {}",
        serde_json::to_string(&*events).unwrap()
    );
    for secret in ["SECRET", "private-id", "private-model", "message"] {
        assert!(!rendered.contains(secret));
    }
}

#[tokio::test]
async fn successful_retries_and_refresh_count_sends_and_clear_progress_once() {
    for status in [StatusCode::SERVICE_UNAVAILABLE, StatusCode::UNAUTHORIZED] {
        let (mut session, events, client) = observed(
            OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(policy(1)),
            vec![wire(status, ""), wire(StatusCode::OK, SUCCESS)],
        )
        .await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        assert_eq!(finish(&mut turn).await.unwrap(), 1);
        assert!(turn.next_event(None).await.unwrap().is_none());
        let events = events.lock().unwrap();
        assert!(matches!(
            events.first(),
            Some(ProviderRetryEvent::Scheduled(_))
        ));
        let Some(ProviderRetryEvent::Succeeded { accounting, .. }) = events.last() else {
            panic!("missing success")
        };
        assert_eq!(accounting.attempts, 2);
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, ProviderRetryEvent::Succeeded { .. }))
                .count(),
            1
        );
        assert_eq!(client.requests.lock().unwrap().len(), 2);
    }
}

#[tokio::test]
async fn already_cancelled_and_invalid_preflight_have_zero_sends() {
    for cancel in [false, true] {
        let (mut session, events, client) = observed(
            OpenAIResponsesConfig::new("secret", "gpt-test")
                .with_user_agent("invalid header value\n"),
            vec![],
        )
        .await;
        let controller = CancellationController::new();
        let cancellation = TurnCancellation::new(controller.handle());
        if cancel {
            controller.interrupt();
        }
        let result = session.begin_turn(request(), Some(&cancellation)).await;
        assert!(result.is_err());
        let events = events.lock().unwrap();
        let ProviderRetryEvent::Stopped(failure) = events[0] else {
            panic!("missing stop")
        };
        assert_eq!(
            failure.reason,
            if cancel {
                ProviderFailureReason::Cancelled
            } else {
                ProviderFailureReason::InvalidRequest
            }
        );
        assert_eq!(failure.accounting.attempts, 0);
        assert_eq!(events.len(), 1);
        assert!(client.requests.lock().unwrap().is_empty());
    }
}

#[tokio::test]
async fn ready_cancellation_wins_without_polling_request() {
    let controller = CancellationController::new();
    let cancellation = TurnCancellation::new(controller.handle());
    controller.interrupt();
    let polled = AtomicUsize::new(0);
    let result = cancellable(
        async {
            polled.fetch_add(1, Ordering::SeqCst);
        },
        Some(&cancellation),
    )
    .await;
    assert!(matches!(result, Err(LoopError::Cancelled)));
    assert_eq!(polled.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn cancellation_of_deferred_stream_retry_preserves_supersession_order() {
    let partial = SUCCESS
        .split_once("event: response.output_text.done")
        .unwrap()
        .0;
    let (mut session, _, client) = observed(
        OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(policy(1)),
        vec![wire(StatusCode::OK, partial)],
    )
    .await;
    session.session = SessionConfig::new("session").with_response_attempt_supersession();
    let controller = Arc::new(CancellationController::new());
    let cancellation = TurnCancellation::new(controller.handle());
    let events = Arc::new(Mutex::new(Vec::new()));
    let capture = events.clone();
    let interrupt = controller.clone();
    session.set_retry_observer(Some(Arc::new(move |event| {
        capture.lock().unwrap().push(event);
        if matches!(event, ProviderRetryEvent::Scheduled(_)) {
            interrupt.interrupt();
        }
    })));
    let mut turn = session
        .begin_turn(request(), Some(&cancellation))
        .await
        .unwrap();
    loop {
        match turn.next_event(Some(&cancellation)).await {
            Err(LoopError::Cancelled) => break,
            Ok(Some(ModelTurnEvent::ResponseAttemptSuperseded)) => {
                panic!("cancelled retry must not escape as an event")
            }
            Ok(Some(_)) => {}
            _ => panic!("expected cancellation"),
        }
    }
    assert!(turn.next_event(None).await.unwrap().is_none());
    let events = events.lock().unwrap();
    let ProviderRetryEvent::Stopped(failure) = events[1] else {
        panic!("missing stop")
    };
    assert_eq!(failure.accounting.attempts, 1);
    assert_eq!(failure.accounting.completed_backoff, Duration::ZERO);
    assert_eq!(client.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn cancellation_wins_when_request_and_cancellation_become_ready_together() {
    use std::task::Poll;
    let controller = CancellationController::new();
    let cancellation = TurnCancellation::new(controller.handle());
    let mut polls = 0;
    let request = futures_util::future::poll_fn(|cx| {
        polls += 1;
        if polls == 1 {
            controller.interrupt();
            cx.waker().wake_by_ref();
            Poll::Pending
        } else {
            Poll::Ready(())
        }
    });
    assert!(matches!(
        cancellable(request, Some(&cancellation)).await,
        Err(LoopError::Cancelled)
    ));
    assert_eq!(polls, 1);
}

#[derive(Clone)]
struct Capture(Arc<Mutex<Vec<agentkit_loop::ObservedEvent>>>);

impl agentkit_loop::LoopObserver for Capture {
    fn handle_event(&self, event: &agentkit_loop::ObservedEvent) {
        self.0.lock().unwrap().push(event.clone());
    }
}

#[tokio::test]
async fn loop_fans_out_initial_retries_with_isolated_session_accounting() {
    use agentkit_loop::{Agent, AgentEvent};
    let client = Arc::new(ScriptedClient {
        responses: Mutex::new(VecDeque::from([
            wire(StatusCode::SERVICE_UNAVAILABLE, ""),
            wire(StatusCode::BAD_REQUEST, ""),
            wire(StatusCode::SERVICE_UNAVAILABLE, ""),
            wire(StatusCode::BAD_REQUEST, ""),
        ])),
        requests: Mutex::new(Vec::new()),
    });
    let adapter = OpenAIResponsesAdapter::with_client(
        OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(policy(1)),
        Http::from_arc(client),
    );
    let first = Arc::new(Mutex::new(Vec::new()));
    let second = Arc::new(Mutex::new(Vec::new()));
    let agent = Agent::builder()
        .model(adapter)
        .input(vec![Item::text(ItemKind::User, "SECRET-PROMPT")])
        .observer(Capture(first.clone()))
        .observer(Capture(second.clone()))
        .build()
        .unwrap();
    for id in ["session-a", "session-b"] {
        let mut driver = agent.start(SessionConfig::new(id)).await.unwrap();
        let error = driver.next().await.unwrap_err();
        assert_eq!(error.provider_failure().unwrap().accounting.attempts, 2);
    }
    let first = first.lock().unwrap();
    assert_eq!(*first, *second.lock().unwrap());
    for id in ["session-a", "session-b"] {
        let retries: Vec<_> = first
            .iter()
            .filter(|event| event.session_id.as_str() == id)
            .filter_map(|event| {
                if let AgentEvent::ProviderRetry(event) = event.event {
                    Some(event)
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(retries.len(), 2);
        let ProviderRetryEvent::Scheduled(progress) = retries[0] else {
            panic!("missing schedule")
        };
        assert_eq!(progress.accounting.attempts, 1);
        assert!(matches!(retries[1], ProviderRetryEvent::Stopped(_)));
    }
}

struct FailingAuthentication;

#[async_trait]
impl AuthenticationProvider for FailingAuthentication {
    async fn authenticate(
        &self,
        _: Option<&AuthenticationAttempt>,
    ) -> Result<AuthenticationAttempt, HttpError> {
        Err(HttpError::Other("SECRET-AUTH-DETAIL".into()))
    }
}

#[tokio::test]
async fn initial_auth_failure_has_typed_zero_send_summary_without_raw_source() {
    let (mut session, events, client) = observed(
        OpenAIResponsesConfig::new("secret", "gpt-test")
            .with_authentication_provider(FailingAuthentication),
        vec![],
    )
    .await;
    let error = match session.begin_turn(request(), None).await {
        Err(error) => error,
        Ok(_) => panic!("unexpected success"),
    };
    let failure = error.provider_failure().unwrap();
    assert_eq!(failure.reason, ProviderFailureReason::Authentication);
    assert_eq!(failure.accounting.attempts, 0);
    assert_eq!(failure.last_attempt_reason, None);
    assert_eq!(
        *events.lock().unwrap(),
        vec![ProviderRetryEvent::Stopped(*failure)]
    );
    assert!(client.requests.lock().unwrap().is_empty());
    assert!(!format!("{error:?} {error}").contains("SECRET"));
}

#[tokio::test]
async fn budget_interrupts_backoff_without_erasing_upstream_or_counting_planned_wait() {
    let mut response = wire(StatusCode::SERVICE_UNAVAILABLE, "SECRET");
    response
        .headers
        .insert("retry-after", HeaderValue::from_static("60"));
    let mut resilience = policy(2);
    resilience.retry_budget = Duration::from_millis(10);
    let (mut session, events, _) = observed(
        OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(resilience),
        vec![response],
    )
    .await;
    let error = match session.begin_turn(request(), None).await {
        Err(error) => error,
        Ok(_) => panic!("unexpected success"),
    };
    let failure = error.provider_failure().unwrap();
    assert_eq!(failure.reason, ProviderFailureReason::RetryBudget);
    assert_eq!(failure.upstream.http_status, Some(503));
    assert_eq!(
        failure.last_attempt_reason,
        Some(ProviderFailureReason::HttpStatus)
    );
    assert_eq!(failure.accounting.attempts, 1);
    assert_eq!(failure.accounting.completed_backoff, Duration::ZERO);
    assert!(failure.accounting.elapsed >= Duration::from_millis(10));
    assert_eq!(
        events.lock().unwrap().last(),
        Some(&ProviderRetryEvent::Stopped(*failure))
    );
}

#[tokio::test]
async fn buffered_events_cannot_outrun_the_logical_budget() {
    let (mut session, events, _) = observed(
        OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(policy(1)),
        vec![wire(StatusCode::OK, SUCCESS)],
    )
    .await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    assert!(turn.next_event(None).await.unwrap().is_some());
    let deadline = turn.context.deadline.as_mut().unwrap();
    deadline.started_at = Instant::now() - deadline.budget;
    let error = turn.next_event(None).await.unwrap_err();
    assert_eq!(
        error.provider_failure().unwrap().reason,
        ProviderFailureReason::RetryBudget
    );
    assert!(matches!(
        events.lock().unwrap().as_slice(),
        [ProviderRetryEvent::Stopped(_)]
    ));
}

#[derive(Clone)]
struct InterruptRetry {
    events: Arc<Mutex<Vec<ProviderRetryEvent>>>,
    controller: Arc<CancellationController>,
}

impl agentkit_loop::LoopObserver for InterruptRetry {
    fn handle_event(&self, event: &agentkit_loop::ObservedEvent) {
        if let agentkit_loop::AgentEvent::ProviderRetry(event) = event.event {
            self.events.lock().unwrap().push(event);
            if matches!(event, ProviderRetryEvent::Scheduled(_)) {
                self.controller.interrupt();
            }
        }
    }
}

#[tokio::test]
async fn driver_delivers_terminal_accounting_when_retry_observer_cancels() {
    let partial = SUCCESS
        .split_once("event: response.output_text.done")
        .unwrap()
        .0;
    let client = Arc::new(ScriptedClient {
        responses: Mutex::new(VecDeque::from([wire(StatusCode::OK, partial)])),
        requests: Mutex::new(Vec::new()),
    });
    let controller = Arc::new(CancellationController::new());
    let events = Arc::new(Mutex::new(Vec::new()));
    let adapter = OpenAIResponsesAdapter::with_client(
        OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(policy(1)),
        Http::from_arc(client.clone()),
    );
    let agent = agentkit_loop::Agent::builder()
        .model(adapter)
        .input(vec![Item::text(ItemKind::User, "hello")])
        .cancellation(controller.handle())
        .observer(InterruptRetry {
            events: events.clone(),
            controller,
        })
        .build()
        .unwrap();
    let mut driver = agent
        .start(SessionConfig::new("session").with_response_attempt_supersession())
        .await
        .unwrap();
    driver.next().await.unwrap();
    let events = events.lock().unwrap();
    assert_eq!(events.len(), 2);
    assert!(matches!(events[0], ProviderRetryEvent::Scheduled(_)));
    let ProviderRetryEvent::Stopped(failure) = events[1] else {
        panic!("missing terminal accounting")
    };
    assert_eq!(failure.reason, ProviderFailureReason::Cancelled);
    assert_eq!(failure.accounting.attempts, 1);
    assert_eq!(failure.accounting.completed_backoff, Duration::ZERO);
    assert_eq!(client.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn explicit_driver_drop_hook_finalizes_without_another_poll() {
    let (mut session, events, _) = observed(
        OpenAIResponsesConfig::new("secret", "gpt-test"),
        vec![wire(StatusCode::OK, SUCCESS)],
    )
    .await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    turn.on_cancelled();
    turn.on_cancelled();
    assert!(turn.next_event(None).await.unwrap().is_none());
    let events = events.lock().unwrap();
    assert_eq!(events.len(), 1);
    let ProviderRetryEvent::Stopped(failure) = events[0] else {
        panic!("missing cancellation")
    };
    assert_eq!(failure.reason, ProviderFailureReason::Cancelled);
    assert_eq!(failure.accounting.attempts, 1);
}

#[tokio::test]
async fn completed_http_wait_survives_a_later_interrupted_wait() {
    let mut first = wire(StatusCode::SERVICE_UNAVAILABLE, "");
    first
        .headers
        .insert("retry-after", HeaderValue::from_static("0.001"));
    let mut second = first.clone();
    second
        .headers
        .insert("retry-after", HeaderValue::from_static("60"));
    let (mut session, events, client) = observed(
        OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(policy(2)),
        vec![first, second],
    )
    .await;
    let controller = CancellationController::new();
    let cancellation = TurnCancellation::new(controller.handle());
    let future = session.begin_turn(request(), Some(&cancellation));
    futures_util::pin_mut!(future);
    // Poll the real HTTP retry path until the second wait starts. The only real
    // completed sleep is a server-directed 1ms; no elapsed-time equality is used.
    tokio::time::timeout(
        Duration::from_secs(2),
        futures_util::future::poll_fn(|cx| {
            assert!(future.as_mut().poll(cx).is_pending());
            if client.requests.lock().unwrap().len() == 2 {
                std::task::Poll::Ready(())
            } else {
                std::task::Poll::Pending
            }
        }),
    )
    .await
    .unwrap();
    controller.interrupt();
    assert!(matches!(future.await, Err(LoopError::Cancelled)));
    let events = events.lock().unwrap();
    let Some(ProviderRetryEvent::Stopped(failure)) = events.last() else {
        panic!("missing stop")
    };
    assert_eq!(failure.accounting.attempts, 2);
    assert_eq!(
        failure.accounting.completed_backoff,
        Duration::from_millis(1)
    );
    assert!(failure.accounting.elapsed >= Duration::from_millis(1));
}

async fn superseded(turn: &mut OpenAIResponsesTurn) {
    loop {
        match turn.next_event(None).await.unwrap() {
            Some(ModelTurnEvent::ResponseAttemptSuperseded) => return,
            Some(_) => {}
            None => panic!("expected retry"),
        }
    }
}

#[tokio::test]
async fn completed_deferred_stream_wait_survives_a_later_interrupted_wait() {
    let partial = SUCCESS
        .split_once("event: response.output_text.done")
        .unwrap()
        .0;
    let (mut session, events, client) = observed(
        OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(policy(2)),
        vec![wire(StatusCode::OK, partial); 2],
    )
    .await;
    session.session = SessionConfig::new("session").with_response_attempt_supersession();
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    superseded(&mut turn).await;
    // Inject fixed delays at the existing deferred-wait seam rather than relying
    // on random full jitter. Both waits still use the real reopen implementation.
    turn.pending_delay = Duration::from_millis(1);
    superseded(&mut turn).await;
    turn.pending_delay = Duration::from_secs(60);
    let controller = CancellationController::new();
    let cancellation = TurnCancellation::new(controller.handle());
    let future = turn.next_event(Some(&cancellation));
    futures_util::pin_mut!(future);
    assert!(futures_util::poll!(future.as_mut()).is_pending());
    controller.interrupt();
    assert!(matches!(future.await, Err(LoopError::Cancelled)));
    let events = events.lock().unwrap();
    let Some(ProviderRetryEvent::Stopped(failure)) = events.last() else {
        panic!("missing stop")
    };
    assert_eq!(failure.accounting.attempts, 2);
    assert_eq!(
        failure.accounting.completed_backoff,
        Duration::from_millis(1)
    );
    assert_eq!(client.requests.lock().unwrap().len(), 2);
}

struct PendingAuthentication {
    initial: bool,
}

#[async_trait]
impl AuthenticationProvider for PendingAuthentication {
    async fn authenticate(
        &self,
        previous: Option<&AuthenticationAttempt>,
    ) -> Result<AuthenticationAttempt, HttpError> {
        if self.initial || previous.is_some() {
            futures_util::future::pending().await
        } else {
            Ok(AuthenticationAttempt::stateless(HeaderMap::new()))
        }
    }
}

#[tokio::test]
async fn cancellation_during_initial_auth_and_refresh_preserves_phase_accounting() {
    for initial in [true, false] {
        let (mut session, events, client) = observed(
            OpenAIResponsesConfig::new("secret", "gpt-test")
                .with_authentication_provider(PendingAuthentication { initial }),
            if initial {
                vec![]
            } else {
                vec![wire(StatusCode::UNAUTHORIZED, "")]
            },
        )
        .await;
        let observations = capture_http(&mut session);
        let controller = CancellationController::new();
        let cancellation = TurnCancellation::new(controller.handle());
        let future = session.begin_turn(request(), Some(&cancellation));
        futures_util::pin_mut!(future);
        assert!(futures_util::poll!(future.as_mut()).is_pending());
        controller.interrupt();
        assert!(matches!(future.await, Err(LoopError::Cancelled)));
        let observations = observations.lock().unwrap();
        assert_eq!(observations.len(), usize::from(!initial));
        if !initial {
            assert_eq!(observations[0].retry_number, None);
        }
        let events = events.lock().unwrap();
        let Some(ProviderRetryEvent::Stopped(failure)) = events.last() else {
            panic!("missing stop")
        };
        assert_eq!(failure.accounting.attempts, if initial { 0 } else { 1 });
        assert_eq!(
            failure.upstream.http_status,
            if initial { None } else { Some(401) }
        );
        assert_eq!(
            client.requests.lock().unwrap().len(),
            if initial { 0 } else { 1 }
        );
    }
}

struct PendingClient(Arc<AtomicUsize>);

#[async_trait]
impl HttpClient for PendingClient {
    async fn execute(&self, _: HttpRequest) -> Result<HttpResponse, HttpError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        futures_util::future::pending().await
    }
}

#[tokio::test]
async fn cancellation_during_send_counts_the_started_attempt() {
    let sends = Arc::new(AtomicUsize::new(0));
    let adapter = OpenAIResponsesAdapter::with_client(
        OpenAIResponsesConfig::new("secret", "gpt-test"),
        Http::new(PendingClient(sends.clone())),
    );
    let mut session = adapter
        .start_session(SessionConfig::new("session"))
        .await
        .unwrap();
    let events = Arc::new(Mutex::new(Vec::new()));
    let capture = events.clone();
    session.set_retry_observer(Some(Arc::new(move |event| {
        capture.lock().unwrap().push(event)
    })));
    let controller = CancellationController::new();
    let cancellation = TurnCancellation::new(controller.handle());
    let future = session.begin_turn(request(), Some(&cancellation));
    futures_util::pin_mut!(future);
    assert!(futures_util::poll!(future.as_mut()).is_pending());
    controller.interrupt();
    assert!(matches!(future.await, Err(LoopError::Cancelled)));
    let events = events.lock().unwrap();
    assert_eq!(events.len(), 1);
    let ProviderRetryEvent::Stopped(failure) = events[0] else {
        panic!("missing stop")
    };
    assert_eq!(failure.accounting.attempts, 1);
    assert_eq!(sends.load(Ordering::SeqCst), 1);
}

#[test]
fn timeout_and_transport_source_classification_is_typed_and_sanitized() {
    for (error, expected) in [
        (
            HttpError::Timeout {
                operation: "response stream idle",
                timeout: Duration::ZERO,
            },
            ProviderFailureReason::IdleTimeout,
        ),
        (
            HttpError::Timeout {
                operation: "secret-transport-operation",
                timeout: Duration::ZERO,
            },
            ProviderFailureReason::AttemptTimeout,
        ),
        (
            HttpError::Other("SECRET-PROTOCOL-ERROR".into()),
            ProviderFailureReason::Protocol,
        ),
        (
            HttpError::request(std::io::Error::other("SECRET-TRANSPORT-CONNECT")),
            ProviderFailureReason::Transport,
        ),
        (
            HttpError::Body("SECRET-TRANSPORT-BODY".into()),
            ProviderFailureReason::Transport,
        ),
    ] {
        let failure = transport_failure(error);
        assert_eq!(failure.error.provider_failure().unwrap().reason, expected);
        assert!(!format!("{failure:?}").to_lowercase().contains("secret"));
    }
}

#[tokio::test]
async fn ready_finished_event_loses_to_an_expired_logical_deadline() {
    let (mut session, events, _) = observed(
        OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(policy(1)),
        vec![wire(StatusCode::OK, SUCCESS)],
    )
    .await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    let attempt = turn.attempt.as_mut().unwrap();
    attempt.decoder.push(SUCCESS.as_bytes()).unwrap();
    attempt.decoder.process_all_pending().unwrap();
    while !matches!(
        attempt.decoder.peek_event(),
        Some(ModelTurnEvent::Finished(_))
    ) {
        assert!(attempt.decoder.pop_event().is_some());
    }
    attempt.closed = true; // EOF and final result are already ready.
    let deadline = turn.context.deadline.as_mut().unwrap();
    deadline.started_at = Instant::now() - deadline.budget;
    let error = turn.next_event(None).await.unwrap_err();
    assert_eq!(
        error.provider_failure().unwrap().reason,
        ProviderFailureReason::RetryBudget
    );
    assert!(matches!(
        events.lock().unwrap().as_slice(),
        [ProviderRetryEvent::Stopped(_)]
    ));
}

struct CountedReqwest {
    client: reqwest::Client,
    executions: Arc<AtomicUsize>,
}

#[async_trait]
impl HttpClient for CountedReqwest {
    async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
        self.executions.fetch_add(1, Ordering::SeqCst);
        HttpClient::execute(&self.client, request).await
    }
}

#[tokio::test]
async fn invalid_endpoint_preflight_never_executes_or_retries_real_transport() {
    // Each endpoint is also rejected locally by reqwest if adapter preflight
    // regresses. The real transport cannot dispatch a network request here.
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    for endpoint in [
        "SECRET-ENDPOINT not a URL",
        "https://",
        "http://127.0.0.1:SECRET-ENDPOINT",
        "file:///SECRET-ENDPOINT",
        "ftp://127.0.0.1/SECRET-ENDPOINT",
    ] {
        let executions = Arc::new(AtomicUsize::new(0));
        let adapter = OpenAIResponsesAdapter::with_client(
            OpenAIResponsesConfig::new("SECRET-CREDENTIAL", "gpt-test")
                .with_endpoint(endpoint)
                .with_resilience(policy(2)),
            Http::new(CountedReqwest {
                client: client.clone(),
                executions: executions.clone(),
            }),
        );
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let events = Arc::new(Mutex::new(Vec::new()));
        let capture = events.clone();
        session.set_retry_observer(Some(Arc::new(move |event| {
            capture.lock().unwrap().push(event)
        })));
        let error = match session.begin_turn(request(), None).await {
            Err(error) => error,
            Ok(_) => panic!("invalid endpoint accepted"),
        };
        let failure = error.provider_failure().unwrap();
        assert_eq!(failure.reason, ProviderFailureReason::InvalidRequest);
        assert_eq!(failure.last_attempt_reason, None);
        assert_eq!(failure.upstream, ProviderClassification::default());
        assert_eq!(failure.accounting.attempts, 0);
        assert_eq!(failure.accounting.completed_backoff, Duration::ZERO);
        assert_eq!(executions.load(Ordering::SeqCst), 0);
        let events = events.lock().unwrap();
        assert_eq!(*events, vec![ProviderRetryEvent::Stopped(*failure)]);
        let rendered = format!(
            "{error:?} {error} {}",
            serde_json::to_string(&*events).unwrap()
        );
        assert!(!rendered.contains("SECRET"));
    }
}

#[tokio::test]
async fn invalid_local_headers_preflight_have_zero_attempts_and_no_retry() {
    for invalid_session in [false, true] {
        let invalid = format!("SECRET-HEADER{}", char::from(10));
        let mut config = OpenAIResponsesConfig::chatgpt_private("gpt-test", "SECRET-CREDENTIAL")
            .with_resilience(policy(2));
        let mut request = request();
        if invalid_session {
            request.session_id = SessionId::new(invalid);
        } else {
            config = config.with_originator(invalid);
        }
        let (mut session, events, client) = observed(config, vec![]).await;
        let error = match session.begin_turn(request, None).await {
            Err(error) => error,
            Ok(_) => panic!("invalid local header accepted"),
        };
        let failure = error.provider_failure().unwrap();
        assert_eq!(failure.reason, ProviderFailureReason::InvalidRequest);
        assert_eq!(failure.accounting.attempts, 0);
        assert_eq!(failure.accounting.completed_backoff, Duration::ZERO);
        assert_eq!(failure.last_attempt_reason, None);
        assert_eq!(
            *events.lock().unwrap(),
            vec![ProviderRetryEvent::Stopped(*failure)]
        );
        assert!(client.requests.lock().unwrap().is_empty());
        assert!(!format!("{error:?} {error}").contains("SECRET"));
    }
}

#[tokio::test]
async fn http_context_length_rejection_is_typed_and_payload_free() {
    for (status, body, expected) in [
        (
            StatusCode::BAD_REQUEST,
            r#"{"error":{"type":"invalid_request_error","code":"context_length_exceeded","message":"SECRET-PROMPT"}}"#,
            true,
        ),
        (
            StatusCode::BAD_REQUEST,
            r#"{"error":{"type":"invalid_request_error","message":"context_length_exceeded SECRET-PROMPT"}}"#,
            false,
        ),
        (
            StatusCode::BAD_REQUEST,
            r#"{"code":"context_length_exceeded"}"#,
            false,
        ),
        (
            StatusCode::BAD_REQUEST,
            "context_length_exceeded SECRET-PROMPT",
            false,
        ),
        (
            StatusCode::UNAUTHORIZED,
            r#"{"error":{"code":"invalid_api_key"}}"#,
            false,
        ),
        (
            StatusCode::TOO_MANY_REQUESTS,
            r#"{"error":{"code":"rate_limit_exceeded"}}"#,
            false,
        ),
    ] {
        let (mut session, events, _) = observed(
            OpenAIResponsesConfig::new("key", "model").with_resilience(policy(0)),
            // Authentication refresh may resend once even with max_retries = 0.
            vec![wire(status, body), wire(status, body)],
        )
        .await;
        let error = match session.begin_turn(request(), None).await {
            Err(error) => error,
            Ok(_) => panic!("expected rejection"),
        };
        assert_eq!(
            error.provider_failure().unwrap().upstream.code
                == UpstreamErrorKind::ContextLengthExceeded,
            expected
        );
        assert!(
            !format!("{error:?} {error} {:?}", events.lock().unwrap()).contains("SECRET-PROMPT")
        );
    }
}

#[tokio::test]
async fn code_only_context_rejection_never_retries_private_or_public_sse() {
    const BODY: &str = r#"event: response.created
data: {"type":"response.created","sequence_number":1,"response":{"id":"private-id","model":"private-model"}}

event: response.failed
data: {"type":"response.failed","sequence_number":2,"response":{"error":{"code":"context_length_exceeded","message":"SECRET-PROMPT"}}}

"#;
    for private in [false, true] {
        let config = if private {
            OpenAIResponsesConfig::chatgpt_private("model", Authentication::bearer("key"))
        } else {
            OpenAIResponsesConfig::new("key", "model")
        }
        .with_resilience(policy(2));
        let (mut session, events, client) =
            observed(config, vec![wire(StatusCode::OK, BODY)]).await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        let error = finish(&mut turn).await.unwrap_err();
        let failure = error.provider_failure().unwrap();
        assert_eq!(
            failure.upstream.code,
            UpstreamErrorKind::ContextLengthExceeded
        );
        assert_eq!(failure.reason, ProviderFailureReason::ResponseFailed);
        assert_eq!(failure.accounting.attempts, 1);
        assert_eq!(client.requests.lock().unwrap().len(), 1);
        assert!(
            !events
                .lock()
                .unwrap()
                .iter()
                .any(|event| matches!(event, ProviderRetryEvent::Scheduled(_)))
        );
        assert!(!format!("{error:?} {error}").contains("SECRET-PROMPT"));
    }
}

#[tokio::test]
async fn unbounded_sse_recovers_empty_partial_and_accepted_disconnects() {
    let created = SUCCESS
        .split_once("event: response.output_item.added")
        .unwrap()
        .0;
    let visible = SUCCESS
        .split_once("event: response.output_text.done")
        .unwrap()
        .0;
    let resilience = ResilienceConfig {
        initial_backoff: Duration::ZERO,
        max_backoff: Duration::ZERO,
        ..ResilienceConfig::unbounded()
    };
    let (mut session, _, client) = observed(
        OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(resilience),
        [
            "",
            ": heartbeat\n\n",
            "data: {",
            created,
            OVERLOADED,
            visible,
            SUCCESS,
        ]
        .into_iter()
        .map(|body| wire(StatusCode::OK, body))
        .collect(),
    )
    .await;
    session.session = SessionConfig::new("session").with_response_attempt_supersession();
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    assert!(turn.context.deadline.is_none());
    superseded(&mut turn).await;
    assert_eq!(client.requests.lock().unwrap().len(), 6);
    assert_eq!(finish(&mut turn).await.unwrap(), 1);
    assert_eq!(client.requests.lock().unwrap().len(), 7);
}

/// Opt a session out of the default policy, which retries every upstream failure.

#[tokio::test]
async fn stream_failures_retry_unless_they_prove_a_stop() {
    let mut frames = Vec::new();
    for status in 300..=599 {
        if matches!(status, 404 | 405 | 413 | 415 | 422) {
            continue;
        }
        frames.push(json!({"type":"error","status":status,"error":{"message":"x"}}));
    }
    for code in ["websocket_connection_limit_reached", "never_seen_before"] {
        frames.push(json!({"type":"error","error":{"code":code}}));
        frames.push(json!({"type":"error","status":400,"error":{"type":code,"code":code}}));
    }
    let mut bodies: Vec<String> = frames.iter().map(|f| format!("data: {f}\n\n")).collect();
    bodies.push("data: invalid-json\n\n".into());
    bodies.push("data: {\"no\":\"type\"}\n\n".into());
    for private in [false, true] {
        // Every failure belongs to one turn, so no hidden cap can stop it either.
        let mut responses: Vec<_> = bodies
            .iter()
            .map(|body| wire(StatusCode::OK, body.clone().leak()))
            .collect();
        responses.push(wire(StatusCode::OK, SUCCESS));
        let sends = responses.len();
        let config = if private {
            OpenAIResponsesConfig::chatgpt_private("gpt-test", "secret")
        } else {
            OpenAIResponsesConfig::new("secret", "gpt-test")
        }
        .with_resilience(ResilienceConfig {
            initial_backoff: Duration::ZERO,
            max_backoff: Duration::ZERO,
            ..ResilienceConfig::unbounded()
        });
        let (mut session, _, client) = observed(config, responses).await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        finish(&mut turn).await.unwrap();
        assert_eq!(client.requests.lock().unwrap().len(), sends);
    }
}

#[tokio::test]
async fn stream_failures_stop_at_the_configured_retry_limit() {
    let body = "data: {\"type\":\"error\",\"status\":400,\"error\":{\"code\":\"nope\"}}\n\n";
    for (resilience, sends) in [
        (Some(ResilienceConfig::no_retries()), 1),
        (Some(policy(0)), 1),
        (Some(policy(3)), 4),
    ] {
        let mut config = OpenAIResponsesConfig::chatgpt_private("gpt-test", "secret");
        config.resilience = resilience;
        let (mut session, _, client) =
            observed(config, vec![wire(StatusCode::OK, body); sends]).await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        finish(&mut turn).await.unwrap_err();
        assert_eq!(client.requests.lock().unwrap().len(), sends);
    }
}

#[tokio::test]
async fn local_wire_limits_are_never_retried() {
    let mut config = OpenAIResponsesConfig::new("secret", "gpt-test")
        .with_resilience(ResilienceConfig::unbounded());
    config.limits.max_text_bytes = 4096;
    config.limits.max_attempt_bytes = 4096;

    let body: &'static str = std::str::from_utf8(&[b'x'; 5000]).unwrap();
    let (mut session, _, client) = observed(config, vec![wire(StatusCode::OK, body)]).await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    assert_eq!(
        finish(&mut turn)
            .await
            .unwrap_err()
            .provider_failure()
            .unwrap()
            .reason,
        ProviderFailureReason::Stopped(StopReason::TransferLimit)
    );
    assert_eq!(client.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn bare_404_is_retryable_only_on_the_private_route() {
    for body in ["", "404 page not found\n", "{}"] {
        let responses = vec![
            wire(StatusCode::NOT_FOUND, body),
            wire(StatusCode::OK, SUCCESS),
        ];
        let public = OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(policy(1));
        let (mut session, _, client) = observed(public, responses.clone()).await;
        let error = session.begin_turn(request(), None).await.err().unwrap();
        assert_eq!(
            error.provider_failure().unwrap().reason,
            ProviderFailureReason::InvalidRequest
        );
        assert_eq!(client.requests.lock().unwrap().len(), 1);
        let private =
            OpenAIResponsesConfig::chatgpt_private("gpt-test", "secret").with_resilience(policy(1));
        let (mut session, _, client) = observed(private, responses).await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        finish(&mut turn).await.unwrap();
        assert_eq!(client.requests.lock().unwrap().len(), 2);
    }
}

#[tokio::test]
async fn oversized_output_is_retried_before_publication() {
    const PREFIX: &str = r#"data: {"type":"response.created","response":{"id":"r","model":"gpt-test"}}

data: {"type":"response.output_item.added","output_index":0,"item":{"id":"m","type":"message"}}

data: {"type":"response.content_part.added","item_id":"m","output_index":0,"content_index":0,"part":{"type":"output_text"}}

"#;
    let long = "x".repeat(65);
    for frame in [
        json!({"type":"response.output_text.delta","item_id":"m","output_index":0,"content_index":0,"delta":long}),
        json!({"type":"response.output_text.done","item_id":"m","output_index":0,"content_index":0,"text":long}),
        json!({"type":"response.output_item.added","output_index":4,"item":{"id":"n","type":"message"}}),
    ] {
        let mut config = OpenAIResponsesConfig::new("secret", "gpt-test")
            .with_resilience(ResilienceConfig::unbounded());
        config.limits.max_text_bytes = 64;
        config.limits.max_items = 4;
        let body = format!("{PREFIX}data: {frame}\n\n").leak();
        let (mut session, _, client) = observed(
            config,
            vec![wire(StatusCode::OK, body), wire(StatusCode::OK, SUCCESS)],
        )
        .await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        finish(&mut turn).await.unwrap();
        assert_eq!(client.requests.lock().unwrap().len(), 2);
    }
}

#[tokio::test]
async fn completed_http_response_with_invalid_output_is_never_repeated() {
    let body = r#"data: {"type":"response.created","response":{"id":"r","model":"gpt-test"}}

data: {"type":"response.output_item.added","output_index":0,"item":{"id":"m","type":"message"}}

data: {"type":"response.completed","response":{"id":"r"}}

"#;
    let config = OpenAIResponsesConfig::new("secret", "gpt-test")
        .with_resilience(ResilienceConfig::unbounded());
    let (mut session, _, client) = observed(config, vec![wire(StatusCode::OK, body)]).await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    let error = finish(&mut turn).await.unwrap_err();
    assert_eq!(
        error.provider_failure().unwrap().reason,
        ProviderFailureReason::Stopped(StopReason::AlreadyCompleted)
    );
    assert_eq!(client.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn sse_media_type_is_case_insensitive() {
    let mut response = wire(StatusCode::OK, SUCCESS);
    response.headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("Text/Event-Stream; charset=utf-8"),
    );
    let config = OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(policy(0));
    let (mut session, _, client) = observed(config, vec![response]).await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    assert_eq!(finish(&mut turn).await.unwrap(), 1);
    assert_eq!(client.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn in_stream_unauthorized_refreshes_the_rejected_grant() {
    struct Generations;
    #[async_trait]
    impl AuthenticationProvider for Generations {
        async fn authenticate(
            &self,
            previous: Option<&AuthenticationAttempt>,
        ) -> Result<AuthenticationAttempt, HttpError> {
            let generation = previous.map_or(0, |auth| auth.state::<usize>().unwrap() + 1);
            let mut headers = HeaderMap::new();
            headers.insert(
                header::AUTHORIZATION,
                format!("Bearer generation-{generation}").parse().unwrap(),
            );
            Ok(AuthenticationAttempt::new(headers, generation).with_binding("account"))
        }
    }
    // Private envelopes can carry only a code, with no HTTP status.
    for body in [
        r#"data: {"type":"response.created","response":{"id":"r","model":"gpt-test"}}

data: {"type":"error","status":401,"error":{"message":"expired"}}

"#,
        "data: {\"type\":\"error\",\"error\":{\"code\":\"invalid_api_key\"}}\n\n",
        "data: {\"type\":\"error\",\"code\":\"unauthorized\"}\n\n",
    ] {
        let config = OpenAIResponsesConfig::new("secret", "gpt-test")
            .with_authentication_provider(Generations)
            .with_resilience(policy(1));
        let (mut session, _, client) = observed(
            config,
            vec![wire(StatusCode::OK, body), wire(StatusCode::OK, SUCCESS)],
        )
        .await;
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        assert_eq!(finish(&mut turn).await.unwrap(), 1);
        let requests = client.requests.lock().unwrap();
        assert_eq!(
            requests[1].headers[header::AUTHORIZATION],
            "Bearer generation-1"
        );
    }
}

#[tokio::test]
async fn repeated_in_stream_forbidden_reports_exhaustion_not_authentication() {
    let body = "data: {\"type\":\"error\",\"status\":403,\"error\":{\"code\":\"forbidden\"}}\n\n";
    let config = OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(policy(1));
    let (mut session, _, client) = observed(config, vec![wire(StatusCode::OK, body); 2]).await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    let error = finish(&mut turn).await.unwrap_err();
    let failure = error.provider_failure().unwrap();
    assert_eq!(failure.reason, ProviderFailureReason::RetryExhausted);
    assert_eq!(
        failure.last_attempt_reason,
        Some(ProviderFailureReason::ResponseFailed)
    );
    assert_eq!(failure.upstream.http_status, Some(403));
    assert_eq!(client.requests.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn oversized_response_id_retries_within_budget() {
    let body = format!(
        "data: {{\"type\":\"response.created\",\"response\":{{\"id\":\"{}\",\"model\":\"gpt-test\"}}}}\n\n",
        "x".repeat(513)
    );
    let config = OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(policy(1));
    let (mut session, _, client) =
        observed(config, vec![wire(StatusCode::OK, body.leak()); 2]).await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    assert!(finish(&mut turn).await.is_err());
    assert_eq!(client.requests.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn unknown_and_transient_stream_failures_share_the_configured_limit() {
    for retry_budget in [Duration::MAX, Duration::from_secs(300)] {
        let unknown = "data: {\"type\":\"error\",\"error\":{\"code\":\"unknown_error\"}}\n\n";
        let mut responses = vec![wire(StatusCode::OK, unknown); 6];
        responses.insert(3, wire(StatusCode::OK, OVERLOADED));
        let (mut session, _, client) = observed(
            OpenAIResponsesConfig::chatgpt_private("gpt-test", "secret").with_resilience(
                ResilienceConfig {
                    retry_budget,
                    max_retries: 6,
                    initial_backoff: Duration::ZERO,
                    max_backoff: Duration::ZERO,
                    ..ResilienceConfig::unbounded()
                },
            ),
            responses,
        )
        .await;

        let mut turn = session.begin_turn(request(), None).await.unwrap();
        let error = finish(&mut turn).await.unwrap_err();
        let failure = error.provider_failure().unwrap();
        assert_eq!(failure.reason, ProviderFailureReason::RetryExhausted);
        assert_eq!(
            failure.last_attempt_reason,
            Some(ProviderFailureReason::ResponseFailed)
        );
        assert_eq!(failure.accounting.attempts, 7);
        assert_eq!(client.requests.lock().unwrap().len(), 7);
    }
}

#[tokio::test]
async fn fresh_turn_has_independent_retry_allowance() {
    let unknown = wire(StatusCode::OK, "data: {\"type\":\"error\"}\n\n");
    let mut responses = vec![unknown.clone(); 5];
    responses.push(wire(StatusCode::OK, "data: invalid-json\n\n"));
    responses.extend([unknown.clone(), unknown, wire(StatusCode::OK, SUCCESS)]);
    let (mut session, _, client) = observed(
        OpenAIResponsesConfig::chatgpt_private("gpt-test", "secret").with_resilience(policy(5)),
        responses,
    )
    .await;

    let mut first = session.begin_turn(request(), None).await.unwrap();
    let error = finish(&mut first).await.unwrap_err();
    assert_eq!(
        error.provider_failure().unwrap().last_attempt_reason,
        Some(ProviderFailureReason::Protocol)
    );
    assert_eq!(client.requests.lock().unwrap().len(), 6);
    let mut fresh = session.begin_turn(request(), None).await.unwrap();
    finish(&mut fresh).await.unwrap();
}

#[tokio::test]
async fn visible_output_precedes_unclassified_retry_exhaustion() {
    let visible_failure = r#"event: response.created
data: {"type":"response.created","sequence_number":1,"response":{"id":"resp-1","model":"gpt-test"}}

event: response.output_item.added
data: {"type":"response.output_item.added","sequence_number":2,"output_index":0,"item":{"id":"msg-1","type":"message"}}

event: response.content_part.added
data: {"type":"response.content_part.added","sequence_number":3,"item_id":"msg-1","output_index":0,"content_index":0,"part":{"type":"output_text"}}

event: response.output_text.delta
data: {"type":"response.output_text.delta","sequence_number":4,"item_id":"msg-1","output_index":0,"content_index":0,"delta":"hello"}

event: response.failed
data: {"type":"response.failed","sequence_number":5,"response":{"error":{}}}

"#;
    let mut responses = vec![wire(StatusCode::OK, "data: {\"type\":\"error\"}\n\n"); 5];
    responses.push(wire(StatusCode::OK, visible_failure));
    let (mut session, _, client) = observed(
        OpenAIResponsesConfig::chatgpt_private("gpt-test", "secret").with_resilience(
            ResilienceConfig {
                initial_backoff: Duration::ZERO,
                max_backoff: Duration::ZERO,
                ..ResilienceConfig::unbounded()
            },
        ),
        responses,
    )
    .await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    let error = finish(&mut turn).await.unwrap_err();
    assert_eq!(
        error.provider_failure().unwrap().reason,
        ProviderFailureReason::Stopped(StopReason::OutputIrrevocable)
    );
    assert_eq!(client.requests.lock().unwrap().len(), 6);
}

#[tokio::test]
async fn controller_honors_wrapped_policy_codes_over_status() {
    for body in [
        "data: {\"type\":\"error\",\"status\":429,\"error\":{\"code\":\"bio_policy\"}}\n\n",
        "data: {\"type\":\"error\",\"status\":429,\"error\":{\"code\":\"misalignment_policy_violation\"}}\n\n",
    ] {
        for resilience in [policy(1), ResilienceConfig::unbounded()] {
            let (mut session, _, client) = observed(
                OpenAIResponsesConfig::chatgpt_private("gpt-test", "secret")
                    .with_resilience(resilience),
                vec![wire(StatusCode::OK, body), wire(StatusCode::OK, SUCCESS)],
            )
            .await;

            let mut turn = session.begin_turn(request(), None).await.unwrap();
            let error = finish(&mut turn).await.unwrap_err();
            let failure = error.provider_failure().unwrap();
            assert_eq!(
                failure.reason,
                ProviderFailureReason::Stopped(StopReason::AccessDenied)
            );
            assert_eq!(
                failure.upstream.code,
                UpstreamErrorKind::ContentPolicyViolation
            );
            assert_eq!(client.requests.lock().unwrap().len(), 1);
        }
    }
}

#[tokio::test]
async fn stored_http_generation_is_not_replayed_on_ambiguous_delivery() {
    for store in [Some(true), None] {
        for (status, body) in [
            (StatusCode::BAD_GATEWAY, ""),
            (StatusCode::REQUEST_TIMEOUT, ""),
            (StatusCode::OK, ""),
            (
                StatusCode::OK,
                "event: error\ndata: {\"type\":\"error\",\"status\":502,\"error\":{\"message\":\"gateway\"}}\n\n",
            ),
        ] {
            let mut cfg = OpenAIResponsesConfig::new("secret", "gpt-test");
            cfg.request_policy.store = store;
            let (mut session, _, client) =
                observed(cfg, vec![wire(status, body), wire(StatusCode::OK, SUCCESS)]).await;
            let error = match session.begin_turn(request(), None).await {
                Ok(mut turn) => finish(&mut turn).await.unwrap_err(),
                Err(error) => error,
            };
            assert_eq!(
                error.provider_failure().unwrap().reason,
                ProviderFailureReason::ReplayUnsafe
            );
            assert_eq!(client.requests.lock().unwrap().len(), 1);
        }
    }
}

#[tokio::test]
async fn structured_proof_required_to_stop_rejections() {
    for (status, body) in [
        (
            StatusCode::NOT_FOUND,
            r#"{"error":{"code":"resource_not_found"}}"#,
        ),
        (
            StatusCode::OK,
            "data: {\"type\":\"error\",\"status\":404,\"error\":{\"code\":\"resource_not_found\"}}\n\n",
        ),
        (
            StatusCode::TOO_MANY_REQUESTS,
            r#"{"error":{"code":"insufficient_quota"}}"#,
        ),
        (
            StatusCode::OK,
            r#"data: {"type":"response.created","sequence_number":1,"response":{"id":"resp-1","model":"gpt-test"}}

data: {"type":"response.failed","sequence_number":2,"response":{"error":{"code":"image_too_large"}}}

"#,
        ),
        (
            StatusCode::OK,
            r#"data: {"type":"response.created","sequence_number":1,"response":{"id":"resp-1","model":"gpt-test"}}

data: {"type":"response.failed","sequence_number":2,"response":{"error":{"code":"data_residency_mismatch"}}}

"#,
        ),
        (
            StatusCode::OK,
            "data: {\"type\":\"error\",\"error\":{\"code\":\"bio_policy\"}}\n\n",
        ),
        (
            StatusCode::OK,
            "data: {\"type\":\"error\",\"error\":{\"code\":\"misalignment_policy_violation\"}}\n\n",
        ),
        (
            StatusCode::NOT_FOUND,
            r#"{"error":{"code":"model_not_found"}}"#,
        ),
        (
            StatusCode::BAD_REQUEST,
            r#"{"error":{"type":"invalid_request_error"}}"#,
        ),
        (
            StatusCode::OK,
            "data: {\"type\":\"error\",\"error\":{\"code\":\"invalid_custom_input\"}}\n\n",
        ),
        (
            StatusCode::OK,
            "data: {\"type\":\"error\",\"status\":429,\"error\":{\"code\":\"insufficient_quota\"}}\n\n",
        ),
    ] {
        let (mut session, _, client) = observed(
            OpenAIResponsesConfig::chatgpt_private("gpt-test", "secret")
                .with_resilience(ResilienceConfig::unbounded()),
            vec![wire(status, body), wire(StatusCode::OK, SUCCESS)],
        )
        .await;

        let error = match session.begin_turn(request(), None).await {
            Ok(mut turn) => finish(&mut turn).await.unwrap_err(),
            Err(error) => error,
        };
        assert!(matches!(
            error.provider_failure().unwrap().reason,
            ProviderFailureReason::InvalidRequest
                | ProviderFailureReason::Stopped(
                    StopReason::AccessDenied | StopReason::QuotaUnavailable
                )
        ));
        assert_eq!(client.requests.lock().unwrap().len(), 1);
    }
}

#[tokio::test]
async fn unbounded_backoff_with_extreme_timeouts_remains_cancellable() {
    let mut overloaded = wire(StatusCode::SERVICE_UNAVAILABLE, "");
    overloaded
        .headers
        .insert("retry-after", HeaderValue::from_static("86400"));
    let resilience = ResilienceConfig {
        initial_backoff: Duration::ZERO,
        max_backoff: Duration::ZERO,
        attempt_timeout: Some(Duration::MAX),
        stream_idle_timeout: Some(Duration::MAX),
        ..ResilienceConfig::unbounded()
    };
    let (mut session, events, client) = observed(
        OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(resilience),
        vec![wire(StatusCode::OK, ""), overloaded],
    )
    .await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    let controller = CancellationController::new();
    let cancellation = TurnCancellation::new(controller.handle());
    let next = turn.next_event(Some(&cancellation));
    futures_util::pin_mut!(next);
    assert!(futures_util::poll!(next.as_mut()).is_pending());
    assert_eq!(client.requests.lock().unwrap().len(), 2);
    controller.interrupt();
    assert!(matches!(next.await, Err(LoopError::Cancelled)));
    let events = events.lock().unwrap();
    let Some(ProviderRetryEvent::Stopped(failure)) = events.last() else {
        panic!("missing stop");
    };
    assert_eq!(failure.accounting.completed_backoff, Duration::ZERO);
    assert_eq!(failure.accounting.attempts, 2);
}

#[tokio::test]
async fn stalled_rejection_keeps_retry_after_when_opening_deadline_expires() {
    struct Stalled;
    #[async_trait]
    impl HttpClient for Stalled {
        async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
            let mut headers = HeaderMap::new();
            headers.insert("retry-after", HeaderValue::from_static("172800"));
            Ok(HttpResponse::new(
                StatusCode::TOO_MANY_REQUESTS,
                headers,
                request.url,
                Box::pin(stream::pending()),
            ))
        }
    }
    let config =
        OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(ResilienceConfig {
            attempt_timeout: Some(Duration::from_millis(20)),
            ..ResilienceConfig::unbounded()
        });
    let mut session =
        OpenAIResponsesAdapter::with_client(config, Http::from_arc(Arc::new(Stalled)))
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
    let controller = CancellationController::new();
    let cancellation = TurnCancellation::new(controller.handle());
    session.set_retry_observer(Some(Arc::new(move |event| {
        if let ProviderRetryEvent::Scheduled(progress) = event {
            assert_eq!(progress.accounting.attempts, 1);
            assert_eq!(progress.upstream.http_status, Some(429));
            assert_eq!(progress.next_delay, Duration::from_secs(172800));
            controller.interrupt();
        }
    })));
    let result = tokio::time::timeout(
        Duration::from_secs(1),
        session.begin_turn(request(), Some(&cancellation)),
    )
    .await
    .unwrap();
    assert!(matches!(result, Err(LoopError::Cancelled)));
}

#[tokio::test]
async fn rejection_chunks_count_toward_attempt_and_wire_limits_even_above_inspection_cap() {
    let body: &'static str = std::str::from_utf8(&[b'x'; 65537]).unwrap();
    for (size, attempt, wire_limit, sends) in [
        (8000, 4096, 12288, 1),
        (8000, 8192, 12288, 2),
        (65537, 70000, 90000, 2),
    ] {
        let mut config =
            OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(ResilienceConfig {
                initial_backoff: Duration::ZERO,
                max_backoff: Duration::ZERO,
                ..ResilienceConfig::unbounded()
            });
        config.limits.max_text_bytes = attempt;
        config.limits.max_attempt_bytes = attempt;
        config.limits.max_wire_bytes = wire_limit;
        let response = wire(StatusCode::TOO_MANY_REQUESTS, &body[..size]);
        let (mut session, _, client) = observed(config, vec![response; sends]).await;
        let error = session.begin_turn(request(), None).await.err().unwrap();
        assert!(
            error
                .provider_failure()
                .unwrap()
                .upstream
                .http_status
                .is_some()
        );
        assert_eq!(
            error.provider_failure().unwrap().reason,
            ProviderFailureReason::Stopped(StopReason::TransferLimit)
        );
        assert_eq!(client.requests.lock().unwrap().len(), sends);
    }
}

#[tokio::test]
async fn recovery_retries_rejected_opens_after_refresh_and_on_stream_reopen() {
    let (mut session, events, client) = observed(
        OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(ResilienceConfig {
            retry_budget: Duration::MAX,
            ..policy(6)
        }),
        vec![
            wire(StatusCode::UNAUTHORIZED, ""),
            wire(StatusCode::FORBIDDEN, ""),
            wire(
                StatusCode::BAD_GATEWAY,
                r#"{"error":{"code":"server_error","message":"private-input"}}"#,
            ),
            wire(StatusCode::OK, ""),
            wire(StatusCode::from_u16(530).unwrap(), ""),
            wire(StatusCode::GATEWAY_TIMEOUT, ""),
            wire(StatusCode::OK, SUCCESS),
        ],
    )
    .await;
    let mut turn = session.begin_turn(request(), None).await.unwrap();
    assert_eq!(finish(&mut turn).await.unwrap(), 1);
    assert_eq!(client.requests.lock().unwrap().len(), 7);
    let events = events.lock().unwrap();
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, ProviderRetryEvent::Stopped(_)))
    );
    assert!(
        matches!(events.last(), Some(ProviderRetryEvent::Succeeded { accounting, .. }) if accounting.attempts == 7)
    );
    assert!(!format!("{events:?}").contains("private-input"));
}

#[tokio::test]
async fn context_errors_are_never_replayed() {
    for (status, body) in [
        (
            StatusCode::BAD_REQUEST,
            r#"{"error":{"code":"context_length_exceeded","message":"private-input"}}"#,
        ),
        (
            StatusCode::OK,
            "data: {\"type\":\"error\",\"error\":{\"code\":\"context_length_exceeded\",\"message\":\"private-input\"}}\n\n",
        ),
    ] {
        let (mut session, _, client) = observed(
            OpenAIResponsesConfig::chatgpt_private("gpt-test", "secret")
                .with_resilience(ResilienceConfig::unbounded()),
            vec![wire(status, body)],
        )
        .await;
        let error = match session.begin_turn(request(), None).await {
            Ok(mut turn) => finish(&mut turn).await.unwrap_err(),
            Err(error) => error,
        };
        assert!(error.is_context_length_exceeded());
        assert!(!format!("{error:?}").contains("private-input"));
        assert_eq!(client.requests.lock().unwrap().len(), 1);
    }
}

#[tokio::test]
async fn recovery_respects_disabled_and_exhausted_retries() {
    for (resilience, sends) in [
        (Some(ResilienceConfig::no_retries()), 1),
        (Some(policy(1)), 2),
    ] {
        let mut config = OpenAIResponsesConfig::new("secret", "gpt-test");
        config.resilience = resilience;
        let (mut session, _, client) = observed(
            config,
            (0..sends)
                .map(|_| wire(StatusCode::BAD_GATEWAY, "private-input"))
                .collect(),
        )
        .await;
        let error = session.begin_turn(request(), None).await.err().unwrap();
        assert_eq!(client.requests.lock().unwrap().len(), sends);
        assert_eq!(
            error.provider_failure().unwrap().upstream.http_status,
            Some(502)
        );
        assert!(!format!("{error:?}").contains("private-input"));
    }
}

#[tokio::test]
async fn recovery_rejections_charge_attempt_and_aggregate_limits_before_resending() {
    let body: &'static str = std::str::from_utf8(&[b'x'; 8000]).unwrap();
    for (status, attempt, sends) in [
        (StatusCode::NOT_FOUND, 4096, 1),
        (StatusCode::BAD_GATEWAY, 4096, 1),
        (StatusCode::FORBIDDEN, 4096, 1),
        (StatusCode::TOO_MANY_REQUESTS, 4096, 1),
        (StatusCode::from_u16(530).unwrap(), 8192, 2),
    ] {
        let mut config =
            OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(policy(2));
        config.request_policy.store = Some(sends == 1);
        config.limits.max_text_bytes = attempt;
        config.limits.max_attempt_bytes = attempt;
        config.limits.max_wire_bytes = 12288;
        let (mut session, _, client) = observed(config, vec![wire(status, body); sends]).await;
        let error = session.begin_turn(request(), None).await.err().unwrap();
        assert!(
            error
                .provider_failure()
                .unwrap()
                .upstream
                .http_status
                .is_some()
        );
        assert_eq!(
            error.provider_failure().unwrap().reason,
            ProviderFailureReason::Stopped(StopReason::TransferLimit)
        );
        assert_eq!(client.requests.lock().unwrap().len(), sends);
    }
}

#[tokio::test]
async fn later_unauthorized_reopens_stop_after_one_refresh_or_send_limit() {
    struct Grants {
        change_binding: bool,
    }
    #[async_trait]
    impl AuthenticationProvider for Grants {
        async fn authenticate(
            &self,
            previous: Option<&AuthenticationAttempt>,
        ) -> Result<AuthenticationAttempt, HttpError> {
            let generation = previous.map_or(0, |auth| auth.state::<usize>().unwrap() + 1);
            let mut headers = HeaderMap::new();
            headers.insert(
                header::AUTHORIZATION,
                format!("Bearer generation-{generation}").parse().unwrap(),
            );
            let binding = if self.change_binding && generation >= 1 {
                "other"
            } else {
                "account"
            };
            Ok(AuthenticationAttempt::new(headers, generation).with_binding(binding))
        }
    }
    for (change_binding, retries, reason, sends) in [
        (false, 3, ProviderFailureReason::Authentication, 3),
        (true, 2, ProviderFailureReason::Authentication, 1),
        (false, 1, ProviderFailureReason::RetryExhausted, 2),
    ] {
        let config = OpenAIResponsesConfig::new("secret", "gpt-test")
            .with_authentication_provider(Grants { change_binding })
            .with_resilience(policy(retries));
        let mut later = wire(StatusCode::UNAUTHORIZED, "");
        later
            .headers
            .insert("x-request-id", HeaderValue::from_static("req_later"));
        let (mut session, _, client) = observed(
            config,
            vec![
                wire(StatusCode::UNAUTHORIZED, ""),
                wire(StatusCode::OK, ""),
                later,
                wire(StatusCode::OK, SUCCESS),
            ],
        )
        .await;
        let observations = capture_http(&mut session);
        let error = match session.begin_turn(request(), None).await {
            Err(error) => error,
            Ok(mut turn) => finish(&mut turn).await.unwrap_err(),
        };
        let failure = error.provider_failure().unwrap();
        assert_eq!(failure.reason, reason);
        let requests = client.requests.lock().unwrap();
        assert_eq!(requests.len(), sends);
        if sends == 3 {
            assert_eq!(failure.upstream.http_status, Some(401));
            let observations = observations.lock().unwrap();
            assert_eq!(observations.len(), 3);
            assert_eq!(observations[2].retry_number, None);
            let RetryCause::HttpRejection(rejection) = &observations[2].cause else {
                panic!("expected rejection")
            };
            assert_eq!(rejection.provider_request_id.as_deref(), Some("req_later"));
            assert_eq!(
                requests[2].headers[header::AUTHORIZATION],
                "Bearer generation-1"
            );
        }
    }
}

#[tokio::test]
async fn deadline_bound_responses_turn_checks_deadline_between_buffered_events() {
    let client = Arc::new(ScriptedClient {
        responses: Mutex::new(VecDeque::from([wire(StatusCode::OK, SUCCESS)])),
        requests: Mutex::new(Vec::new()),
    });
    let resilience = ResilienceConfig {
        max_retries: 0,
        retry_budget: Duration::from_millis(50),
        attempt_timeout: Some(Duration::from_millis(50)),
        stream_idle_timeout: None,
        initial_backoff: Duration::ZERO,
        max_backoff: Duration::ZERO,
    };
    let adapter = OpenAIResponsesAdapter::with_client(
        OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(resilience),
        Http::from_arc(client),
    );
    let saw_append_text = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let saw_append_text_clone = Arc::clone(&saw_append_text);

    struct ExhaustDeadlineOnBeginPart {
        saw_append_text: Arc<std::sync::atomic::AtomicBool>,
    }

    impl agentkit_loop::LoopObserver for ExhaustDeadlineOnBeginPart {
        fn handle_event(&self, event: &agentkit_loop::ObservedEvent) {
            match &event.event {
                agentkit_loop::AgentEvent::ContentDelta(agentkit_core::Delta::BeginPart {
                    ..
                }) => {
                    std::thread::sleep(Duration::from_millis(80));
                }
                agentkit_loop::AgentEvent::ContentDelta(agentkit_core::Delta::AppendText {
                    ..
                }) => {
                    self.saw_append_text.store(true, Ordering::SeqCst);
                }
                _ => {}
            }
        }
    }

    let agent = agentkit_loop::Agent::builder()
        .model(adapter)
        .input(vec![Item::text(ItemKind::User, "hello")])
        .observer(ExhaustDeadlineOnBeginPart {
            saw_append_text: saw_append_text_clone,
        })
        .build()
        .unwrap();
    let mut driver = agent.start(SessionConfig::new("session")).await.unwrap();
    let error = driver.next().await.unwrap_err();
    let failure = error.provider_failure().unwrap();
    assert!(matches!(
        failure.reason,
        ProviderFailureReason::AttemptTimeout | ProviderFailureReason::RetryBudget
    ));
    assert!(
        !saw_append_text.load(Ordering::SeqCst),
        "buffered AppendText must not be delivered after provider deadline expires"
    );
}
