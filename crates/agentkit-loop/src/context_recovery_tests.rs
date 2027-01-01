mod context_recovery {
    use super::*;

    #[derive(Clone, Copy)]
    enum Replacement {
        RejectBegin,
        RejectStream,
        CancelAfterRetries,
        Supersede,
        LongDelay,
    }

    #[derive(Clone, Copy)]
    enum FailureSite {
        Partial(Replacement),
        LongBeginDelay,
        Transient(ProviderFailureReason),
        Eof,
        ContextThenTransport,
        Begin,
        EarlyStream,
        AfterDelta,
        AfterSuperseded,
        AfterTool,
        NonContext,
        Always,
        AfterTools,
        SlowRetry,
        SlowStream,
        SlowInitial,
    }

    struct RecoveryAdapter {
        executions: StdArc<AtomicUsize>,
        site: FailureSite,
        requests: StdArc<StdMutex<Vec<TurnRequest>>>,
    }
    struct RecoverySession {
        cancellations: StdArc<AtomicUsize>,
        polls: StdArc<AtomicUsize>,
        executions: StdArc<AtomicUsize>,
        site: FailureSite,
        requests: StdArc<StdMutex<Vec<TurnRequest>>>,
    }
    struct RecoveryTurn {
        cancellations: StdArc<AtomicUsize>,
        polls: StdArc<AtomicUsize>,
        hold_when_empty: bool,
        retry_after: Option<Duration>,
        events: VecDeque<Result<ModelTurnEvent, LoopError>>,
    }

    fn failure(reason: ProviderFailureReason) -> LoopError {
        LoopError::ProviderFailure(Box::new(ProviderFailure {
            recovery_complete: false,
            route: ProviderRoute::Unknown,
            reason,
            last_attempt_reason: None,
            upstream: ProviderClassification {
                http_status: (reason == ProviderFailureReason::HttpStatus).then_some(503),
                ..Default::default()
            },
            accounting: RetryAccounting {attempts: 1,..Default::default()},
        }))
    }

    fn rejection() -> LoopError {
        LoopError::ProviderFailure(Box::new(ProviderFailure {
            recovery_complete: false,
            route: ProviderRoute::Unknown,
            reason: ProviderFailureReason::InvalidRequest,
            last_attempt_reason: None,
            upstream: ProviderClassification {
                code: UpstreamErrorKind::ContextLengthExceeded,
                ..Default::default()
            },
            accounting: RetryAccounting::default(),
        }))
    }
    fn finished() -> ModelTurnEvent {
        ModelTurnEvent::finished(ModelTurnResult {
            finish_reason: FinishReason::Completed,
            output_items: vec![Arc::new(Item::text(ItemKind::Assistant, "ok"))],
            usage: None,
            metadata: MetadataMap::new(),
            model: None,
            response_id: None,
        })
    }
    impl ModelAdapter for RecoveryAdapter {
        type Session = RecoverySession;
        async fn start_session(&self, _: SessionConfig) -> Result<Self::Session, LoopError> {
            Ok(RecoverySession {
                cancellations: StdArc::new(AtomicUsize::new(0)),
                polls: StdArc::new(AtomicUsize::new(0)),
                executions: self.executions.clone(),
                site: self.site,
                requests: self.requests.clone(),
            })
        }
    }
    impl ModelSession for RecoverySession {
        type Turn = RecoveryTurn;
        fn retry_after(&self) -> Option<Duration> {
            matches!(self.site, FailureSite::LongBeginDelay).then_some(Duration::from_secs(60))
        }
        async fn begin_turn(
            &mut self,
            request: TurnRequest,
            cancellation: Option<&TurnCancellation>,
        ) -> Result<Self::Turn, LoopError> {
            let attempt = {
                let mut requests = self.requests.lock().unwrap();
                requests.push(request.clone());
                requests.len()
            };
            if matches!(self.site, FailureSite::AfterTools) {
                if attempt == 2 {
                    return Err(rejection());
                }
                let mut turn = FakeSession.begin_turn(request, cancellation).await?;
                let mut events = VecDeque::new();
                while let Some(event) = turn.next_event(None).await? {
                    events.push_back(Ok(event));
                }
                return Ok(RecoveryTurn {
                    retry_after: None,
                    cancellations: self.cancellations.clone(),
                    polls: self.polls.clone(),
                    events,
                    hold_when_empty: false,
                });
            }
            if attempt == 2 && matches!(self.site, FailureSite::ContextThenTransport) {
                return Err(failure(ProviderFailureReason::Transport));
            }
            if attempt > 1 && !matches!(self.site, FailureSite::Always) {
                match self.site {
                    FailureSite::Partial(Replacement::RejectBegin) => return Err(rejection()),
                    FailureSite::Partial(Replacement::CancelAfterRetries) if attempt <= 3 => {
                        return Err(failure(ProviderFailureReason::Transport));
                    }
                    FailureSite::Partial(Replacement::CancelAfterRetries) => {
                        return Err(LoopError::Cancelled);
                    }
                    _ => {}
                }
                if matches!(self.site, FailureSite::SlowRetry) {
                    std::future::pending::<()>().await;
                }
                return Ok(RecoveryTurn {
                    retry_after: None,
                    cancellations: self.cancellations.clone(),
                    polls: self.polls.clone(),
                    hold_when_empty: matches!(self.site, FailureSite::SlowStream),
                    events: if matches!(self.site, FailureSite::Partial(Replacement::RejectStream))
                    {
                        VecDeque::from([Err(rejection())])
                    } else if matches!(self.site, FailureSite::Partial(Replacement::Supersede)) {
                        VecDeque::from([
                            Ok(ModelTurnEvent::ResponseAttemptSuperseded),
                            Ok(finished()),
                        ])
                    } else if matches!(self.site, FailureSite::SlowStream) {
                        VecDeque::from([Ok(ModelTurnEvent::Usage(Usage::default()))])
                    } else {
                        VecDeque::from([Ok(finished())])
                    },
                });
            }
            if matches!(self.site, FailureSite::SlowInitial) {
                tokio::time::sleep(Duration::from_millis(40)).await;
            }
            let events = match self.site {
                FailureSite::LongBeginDelay => {
                    return Err(failure(ProviderFailureReason::HttpStatus));
                }
                FailureSite::Partial(_) => VecDeque::from([
                    Ok(ModelTurnEvent::Delta(Delta::BeginPart {
                        part_id: PartId::new("text"),
                        kind: PartKind::Text,
                    })),
                    Ok(ModelTurnEvent::Delta(Delta::AppendText {
                        part_id: PartId::new("text"),
                        chunk: "partial".into(),
                    })),
                    Err(failure(ProviderFailureReason::HttpStatus)),
                ]),
                FailureSite::Transient(ProviderFailureReason::IdleTimeout) => {
                    VecDeque::from([Err(failure(ProviderFailureReason::IdleTimeout))])
                }
                FailureSite::Transient(reason) => return Err(failure(reason)),
                FailureSite::Eof => VecDeque::from([
                    Ok(ModelTurnEvent::Usage(Usage::default())),
                    Ok(ModelTurnEvent::ToolCall(ToolCallPart {
                        id: ToolCallId::new("discard"),
                        name: "echo".into(),
                        input: json!({}),
                        metadata: MetadataMap::new(),
                    })),
                ]),
                FailureSite::ContextThenTransport
                | FailureSite::Begin
                | FailureSite::Always
                | FailureSite::SlowRetry
                | FailureSite::SlowStream
                | FailureSite::SlowInitial => {
                    return Err(rejection());
                }
                FailureSite::NonContext => {
                    return Err(LoopError::Provider("context_length_exceeded".into()));
                }
                FailureSite::EarlyStream => VecDeque::from([
                    Ok(ModelTurnEvent::Usage(Usage::default())),
                    Err(rejection()),
                ]),
                FailureSite::AfterDelta => VecDeque::from([
                    Ok(ModelTurnEvent::Delta(Delta::AppendText {
                        part_id: PartId::new("text"),
                        chunk: "visible".into(),
                    })),
                    Err(rejection()),
                ]),
                FailureSite::AfterSuperseded => VecDeque::from([
                    Ok(ModelTurnEvent::Delta(Delta::AppendText {
                        part_id: PartId::new("text"),
                        chunk: "visible".into(),
                    })),
                    Ok(ModelTurnEvent::ResponseAttemptSuperseded),
                    Err(rejection()),
                ]),
                FailureSite::AfterTool => VecDeque::from([
                    Ok(ModelTurnEvent::ToolCall(ToolCallPart {
                        id: ToolCallId::new("unsafe"),
                        name: "echo".into(),
                        input: json!({}),
                        metadata: MetadataMap::new(),
                    })),
                    Err(rejection()),
                ]),
                FailureSite::AfterTools => unreachable!(),
            };
            Ok(RecoveryTurn {
                retry_after: matches!(self.site, FailureSite::Partial(Replacement::LongDelay))
                    .then_some(Duration::MAX),
                cancellations: self.cancellations.clone(),
                polls: self.polls.clone(),
                events,
                hold_when_empty: false,
            })
        }
    }
    impl ModelTurn for RecoveryTurn {
        fn retry_after(&self) -> Option<Duration> {
            self.retry_after
        }
        fn on_cancelled(&mut self) {
            self.cancellations.fetch_add(1, Ordering::SeqCst);
        }
        async fn next_event(
            &mut self,
            _: Option<&TurnCancellation>,
        ) -> Result<Option<ModelTurnEvent>, LoopError> {
            self.polls.fetch_add(1, Ordering::SeqCst);
            if self.hold_when_empty && self.events.is_empty() {
                std::future::pending::<()>().await;
            }
            self.events.pop_front().transpose()
        }
    }

    #[derive(Clone, Copy)]
    enum Edit {
        Change,
        Noop,
        Empty,
        AssistantTail,
        Hang,
        Invalid,
        Fail,
    }
    struct RecoveryMutator {
        deadline: StdMutex<Option<std::time::Instant>>,
        edit: Edit,
        calls: StdArc<AtomicUsize>,
    }
    #[async_trait]
    impl LoopMutator for RecoveryMutator {
        async fn mutate(
            &self,
            cursor: &mut TranscriptCursor<'_>,
            ctx: LoopCtx<'_>,
        ) -> Result<(), LoopError> {
            if ctx.point != MutationPoint::ContextLengthRejected {
                assert!(ctx.recovery.is_none());
                return Ok(());
            }
            let attempt = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            let info = ctx.recovery.unwrap();
            assert_eq!(info.attempt as usize, attempt);
            {
                let mut deadline = self.deadline.lock().unwrap();
                match *deadline {
                    Some(previous) => assert_eq!(
                        info.deadline, previous,
                        "all recovery attempts share one absolute deadline"
                    ),
                    None => *deadline = Some(info.deadline),
                }
            }
            if matches!(self.edit, Edit::Noop) {
                let copy = cursor.to_vec();
                **cursor = copy;
                return Ok(());
            }
            cursor.insert(
                0,
                Arc::new(Item::text(ItemKind::System, format!("recovered {attempt}"))),
            );
            match self.edit {
                Edit::Empty => cursor.clear(),
                Edit::AssistantTail => {
                    **cursor = vec![Arc::new(Item::text(ItemKind::Assistant, "summary"))]
                }
                Edit::Hang => std::future::pending::<()>().await,
                Edit::Fail => return Err(LoopError::Mutator("failed".into())),
                Edit::Invalid => cursor.push(Arc::new(Item {
                    parts: vec![Part::ToolResult(ToolResultPart {
                        call_id: ToolCallId::new("orphan"),
                        output: ToolOutput::Text("bad".into()),
                        is_error: false,
                        metadata: MetadataMap::new(),
                    })],
                    ..Item::text(ItemKind::Tool, "")
                })),
                _ => {}
            }
            Ok(())
        }
    }
    struct CountingEcho {
        inner: EchoTool,
        count: StdArc<AtomicUsize>,
    }
    #[async_trait]
    impl Tool for CountingEcho {
        fn spec(&self) -> &ToolSpec {
            self.inner.spec()
        }
        async fn invoke(
            &self,
            request: ToolRequest,
            ctx: &mut ToolContext<'_>,
        ) -> Result<ToolResult, ToolError> {
            self.count.fetch_add(1, Ordering::SeqCst);
            self.inner.invoke(request, ctx).await
        }
    }
    struct Replacements(StdArc<StdMutex<Vec<Vec<Arc<Item>>>>>);
    impl TranscriptObserver for Replacements {
        fn on_transcript_event(&self, _: TranscriptEvent<'_>) {}
        fn on_transcript_replaced(&self, _: &SessionId, items: &[Arc<Item>]) {
            self.0.lock().unwrap().push(items.to_vec());
        }
    }
    async fn driver(
        site: FailureSite,
        edit: Edit,
        attempts: u32,
        budget: Duration,
    ) -> (
        LoopDriver<RecoverySession>,
        StdArc<StdMutex<Vec<TurnRequest>>>,
        StdArc<AtomicUsize>,
        StdArc<StdMutex<Vec<Vec<Arc<Item>>>>>,
        CancellationController,
    ) {
        let requests = StdArc::new(StdMutex::new(Vec::new()));
        let calls = StdArc::new(AtomicUsize::new(0));
        let replacements = StdArc::new(StdMutex::new(Vec::new()));
        let controller = CancellationController::default();
        let mut tools = ToolRegistry::default();
        let executions = StdArc::new(AtomicUsize::new(0));
        tools.register(CountingEcho {
            inner: EchoTool::default(),
            count: executions.clone(),
        });
        let builder = Agent::builder()
            .model(RecoveryAdapter {
                executions,
                site,
                requests: requests.clone(),
            })
            .add_tool_source(tools)
            .input(vec![Item::text(ItemKind::User, "hello")])
            .context_recovery(ContextRecoveryPolicy {
                max_attempts: attempts,
                budget,
            })
            .mutator(RecoveryMutator {
                deadline: StdMutex::new(None),
                edit,
                calls: calls.clone(),
            })
            .transcript_observer(Replacements(replacements.clone()))
            .cancellation(controller.handle());
        let agent = builder
        .build()
        .unwrap();
        (
            agent
                .start(
                    SessionConfig::new("recovery")
                        .with_cache(PromptCacheRequest::automatic())
                        .with_response_attempt_supersession(),
                )
                .await
                .unwrap(),
            requests,
            calls,
            replacements,
            controller,
        )
    }

    #[tokio::test]
    async fn inference_recovery_is_the_default() {
        let requests = StdArc::new(StdMutex::new(Vec::new()));
        let agent = Agent::builder()
            .model(RecoveryAdapter {
                executions: StdArc::new(AtomicUsize::new(0)),
                site: FailureSite::Transient(ProviderFailureReason::Transport),
                requests: requests.clone(),
            })
            .input(vec![Item::text(ItemKind::User, "hello")])
            .build()
            .unwrap();
        let mut driver = agent.start(SessionConfig::new("default")).await.unwrap();
        let background = Item::text(ItemKind::Notification, "unrelated");
        driver.pending_loop_updates.push_back(TaskResolution::Item(background));
        assert!(matches!(
            driver.next().await,
            Ok(LoopStep::Finished(_))
        ));
        assert_eq!(requests.lock().unwrap().len(), 2);
        assert_eq!(driver.pending_loop_updates.len(), 1);
        let requests = requests.lock().unwrap();
        assert_eq!(requests[0].transcript, requests[1].transcript);
    }

    #[tokio::test]
    async fn transient_generation_reuses_input_without_mutation() {
        use ProviderFailureReason as Reason;
        for reason in [
            Reason::Protocol,
            Reason::ResponseFailed,
            Reason::Transport,
            Reason::AttemptTimeout,
            Reason::IdleTimeout,
            Reason::HttpStatus,
        ] {
            let (mut driver, requests, calls, _, _) = driver(
                FailureSite::Transient(reason),
                Edit::Change,
                2,
                Duration::from_secs(1),
            )
            .await;
            assert!(matches!(driver.next().await, Ok(LoopStep::Finished(_))));
            let requests = requests.lock().unwrap();
            assert_eq!(requests.len(), 2);
            assert_eq!(calls.load(Ordering::SeqCst), 0);
            assert_eq!(requests[0].transcript, requests[1].transcript);
            assert_eq!(requests[0].turn_id, requests[1].turn_id);
            assert_eq!(requests[0].cache, requests[1].cache);
            assert_eq!(requests[0].available_tools, requests[1].available_tools);
        }
    }

    #[tokio::test]
    async fn eof_discards_visible_attempt_only_with_consent() {
        for consent in [false, true] {
            let (mut driver, requests, _, _, _) =
                driver(FailureSite::Eof, Edit::Change, 2, Duration::from_secs(1)).await;
            driver.allow_supersession = consent;
            let events = StdArc::new(StdMutex::new(Vec::new()));
            driver.observers.push(StdArc::new(RecordingObserver {
                events: events.clone(),
            }));
            let result = driver.next().await;
            if consent {
                let LoopStep::Finished(result) = result.unwrap() else {
                    panic!("expected completion")
                };
                assert!(result.usage.is_none());
            } else {
                assert!(matches!(result, Err(LoopError::ProviderFailure(_))));
            }
            assert_eq!(requests.lock().unwrap().len(), 1 + usize::from(consent));
            assert_eq!(
                driver
                    .session
                    .as_ref()
                    .unwrap()
                    .executions
                    .load(Ordering::SeqCst),
                0
            );
            assert_eq!(
                events
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|e| matches!(e, AgentEvent::ResponseAttemptSuperseded))
                    .count(),
                usize::from(consent)
            );
        }
    }

    #[tokio::test]
    async fn provider_delays_outlast_local_backoff_but_allow_cancellation() {
        for site in [
            FailureSite::LongBeginDelay,
            FailureSite::Partial(Replacement::LongDelay),
        ] {
            let (mut driver, requests, _, _, controller) =
                driver(site, Edit::Change, 2, Duration::from_secs(1)).await;
            let events = StdArc::new(StdMutex::new(Vec::new()));
            driver.observers.push(StdArc::new(RecordingObserver {
                events: events.clone(),
            }));
            let mut step = std::pin::pin!(driver.next());
            assert!(
                timeout(Duration::from_millis(400), &mut step)
                    .await
                    .is_err()
            );
            controller.interrupt();
            let LoopStep::Finished(result) = timeout(Duration::from_secs(1), step)
                .await
                .unwrap()
                .unwrap()
            else {
                panic!("expected interruption")
            };
            assert_eq!(result.finish_reason, FinishReason::Cancelled);
            assert_eq!(requests.lock().unwrap().len(), 1);
            if matches!(site, FailureSite::Partial(_)) {
                assert!(
                    matches!(&result.items[0].parts[0], Part::Text(text) if text.text == "partial")
                );
                assert!(
                    !events
                        .lock()
                        .unwrap()
                        .iter()
                        .any(|event| matches!(event, AgentEvent::ResponseAttemptSuperseded))
                );
            }
        }
    }

    #[tokio::test]
    async fn partial_content_survives_repeated_open_failures_until_replaced() {
        for replacement in [Replacement::CancelAfterRetries, Replacement::Supersede] {
            let (mut driver, requests, _, _, _) = driver(
                FailureSite::Partial(replacement),
                Edit::Change,
                2,
                Duration::from_secs(1),
            )
            .await;
            let events = StdArc::new(StdMutex::new(Vec::new()));
            driver.observers.push(StdArc::new(RecordingObserver {
                events: events.clone(),
            }));
            let LoopStep::Finished(result) = driver.next().await.unwrap() else {
                panic!("expected finished")
            };
            let cancelled = matches!(replacement, Replacement::CancelAfterRetries);
            if cancelled {
                assert_eq!(result.finish_reason, FinishReason::Cancelled);
                assert_eq!(requests.lock().unwrap().len(), 4);
                assert!(
                    matches!(&result.items[0].parts[0], Part::Text(text) if text.text == "partial")
                );
            }
            assert_eq!(
                events
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|event| matches!(event, AgentEvent::ResponseAttemptSuperseded))
                    .count(),
                usize::from(!cancelled)
            );
        }
    }

    #[tokio::test]
    async fn visible_content_blocks_context_mutation_on_replacement() {
        for replacement in [Replacement::RejectBegin, Replacement::RejectStream] {
            let (mut driver, requests, calls, _, _) = driver(
                FailureSite::Partial(replacement),
                Edit::Change,
                2,
                Duration::from_secs(1),
            )
            .await;
            assert!(matches!(
                driver.next().await,
                Err(LoopError::ProviderFailure(_))
            ));
            assert_eq!(requests.lock().unwrap().len(), 2);
            assert_eq!(calls.load(Ordering::SeqCst), 0);
        }
    }

    #[tokio::test]
    async fn backoff_obeys_context_deadline_and_cancellation() {
        let (mut recovering, requests, _, _, _) = driver(
            FailureSite::ContextThenTransport,
            Edit::Change,
            2,
            Duration::from_millis(50),
        )
        .await;
        assert!(matches!(
            recovering.next().await,
            Err(LoopError::ContextRecoveryDeadlineExceeded)
        ));
        assert_eq!(requests.lock().unwrap().len(), 2);
        let (mut driver, requests, _, _, controller) = driver(
            FailureSite::Transient(ProviderFailureReason::Transport),
            Edit::Change,
            2,
            Duration::from_secs(1),
        )
        .await;
        let mut step = std::pin::pin!(driver.next());
        assert!(timeout(Duration::from_millis(10), &mut step).await.is_err());
        controller.interrupt();
        assert!(matches!(
            timeout(Duration::from_millis(150), step).await.unwrap(),
            Ok(LoopStep::Finished(_))
        ));
        assert_eq!(requests.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn begin_and_early_stream_recover_canonical_request() {
        for site in [FailureSite::Begin, FailureSite::EarlyStream] {
            let (mut driver, requests, calls, replacements, _) =
                driver(site, Edit::Change, 2, Duration::from_secs(1)).await;
            assert!(matches!(
                driver.next().await.unwrap(),
                LoopStep::Finished(_)
            ));
            let requests = requests.lock().unwrap();
            assert_eq!(requests.len(), 2);
            assert_eq!(calls.load(Ordering::SeqCst), 1);
            assert_eq!(requests[0].turn_id, requests[1].turn_id);
            assert_eq!(requests[0].cache, requests[1].cache);
            assert_eq!(requests[0].available_tools, requests[1].available_tools);
            assert_eq!(replacements.lock().unwrap()[0], requests[1].transcript);
            assert!(driver.transcript.starts_with(&requests[1].transcript));
        }
    }
    #[tokio::test]
    async fn untyped_context_message_cannot_authorize_replay() {
        let (mut driver, requests, calls, replacements, _) = driver(FailureSite::NonContext,Edit::Change,2,Duration::from_secs(1)).await;
        assert!(matches!(driver.next().await, Err(LoopError::Provider(_))));
        assert_eq!(requests.lock().unwrap().len(),1);
        assert_eq!(calls.load(Ordering::SeqCst),0);
        assert!(replacements.lock().unwrap().is_empty());
    }
    #[tokio::test]
    async fn refuses_noop_and_visible_output() {
        for (site, edit, attempts, expected_calls) in [
            (FailureSite::Begin, Edit::Noop, 2, 1),
            (FailureSite::AfterDelta, Edit::Change, 2, 0),
            (FailureSite::AfterSuperseded, Edit::Change, 2, 0),
            (FailureSite::AfterTool, Edit::Change, 2, 0),
            (FailureSite::Begin, Edit::Change, 0, 0),
        ] {
            let (mut driver, requests, calls, replacements, _) =
                driver(site, edit, attempts, Duration::from_secs(1)).await;
            assert!(
                timeout(Duration::from_secs(2), driver.next())
                    .await
                    .expect("recovery hung")
                    .is_err()
            );
            assert_eq!(requests.lock().unwrap().len(), 1);
            assert_eq!(calls.load(Ordering::SeqCst), expected_calls);
            assert!(replacements.lock().unwrap().is_empty());
        }
    }
    #[tokio::test]
    async fn bounded_exhaustion_and_transactional_failures() {
        let (mut exhausted, requests, calls, _, _) =
            driver(FailureSite::Always, Edit::Change, 2, Duration::from_secs(1)).await;
        assert!(
            exhausted
                .next()
                .await
                .unwrap_err()
                .is_context_length_exceeded()
        );
        assert_eq!(requests.lock().unwrap().len(), 3);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        for edit in [Edit::Invalid, Edit::Fail, Edit::Hang] {
            let (mut driver, requests, _, replacements, _) =
                driver(FailureSite::Begin, edit, 2, Duration::from_millis(20)).await;
            assert!(
                timeout(Duration::from_secs(2), driver.next())
                    .await
                    .expect("recovery hung")
                    .is_err()
            );
            assert_eq!(driver.transcript, requests.lock().unwrap()[0].transcript);
            assert!(replacements.lock().unwrap().is_empty());
        }
    }
    #[tokio::test]
    async fn deadline_bounds_replacement_generation() {
        for site in [FailureSite::SlowRetry, FailureSite::SlowStream] {
            let (mut driver, requests, _, _, _) =
                driver(site, Edit::Change, 2, Duration::from_millis(20)).await;
            assert!(matches!(
                timeout(Duration::from_secs(2), driver.next())
                    .await
                    .expect("replacement generation hung"),
                Err(LoopError::ContextRecoveryDeadlineExceeded)
            ));
            assert_eq!(requests.lock().unwrap().len(), 2);
        }
    }
    #[tokio::test]
    async fn cancellation_interrupts_mutation_without_commit() {
        let (mut driver, requests, calls, replacements, controller) =
            driver(FailureSite::Begin, Edit::Hang, 2, Duration::from_secs(5)).await;
        let cancel = async {
            while calls.load(Ordering::SeqCst) == 0 {
                tokio::task::yield_now().await;
            }
            controller.interrupt();
        };
        let (result, _) = timeout(Duration::from_secs(2), async {
            tokio::join!(driver.next(), cancel)
        })
        .await
        .expect("cancellation hung");
        assert!(matches!(
            result,
            Err(LoopError::Cancelled) | Ok(LoopStep::Finished(_))
        ));
        assert!(
            driver
                .transcript
                .starts_with(&requests.lock().unwrap()[0].transcript)
        );
        assert!(
            !driver
                .transcript
                .iter()
                .any(|item| item.kind == ItemKind::System)
        );
        assert!(replacements.lock().unwrap().is_empty());
    }
    #[tokio::test]
    async fn recovery_after_tools_does_not_replay_execution() {
        let (mut driver, requests, calls, _, _) = driver(
            FailureSite::AfterTools,
            Edit::Change,
            2,
            Duration::from_secs(1),
        )
        .await;
        let _ = run_until_finished(&mut driver).await;
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 3);
        assert_eq!(
            driver
                .session
                .as_ref()
                .unwrap()
                .executions
                .load(Ordering::SeqCst),
            1
        );
        for request in &requests[1..] {
            assert_eq!(
                request
                    .transcript
                    .iter()
                    .filter(|item| item.kind == ItemKind::Tool)
                    .count(),
                1
            );
        }
        assert_eq!(
            driver
                .transcript
                .iter()
                .filter(|item| item.kind == ItemKind::Tool)
                .count(),
            1
        );
    }
    #[tokio::test]
    async fn budget_starts_at_rejection_and_default_remains_disabled() {
        let (mut delayed, _, _, _, _) = driver(
            FailureSite::SlowInitial,
            Edit::Change,
            2,
            Duration::from_millis(20),
        )
        .await;
        assert!(matches!(
            delayed.next().await.unwrap(),
            LoopStep::Finished(_)
        ));
        let (mut disabled, requests, calls, _, _) =
            driver(FailureSite::Begin, Edit::Change, 2, Duration::from_secs(1)).await;
        disabled.context_recovery = None;
        assert!(
            disabled
                .next()
                .await
                .unwrap_err()
                .is_context_length_exceeded()
        );
        assert_eq!(requests.lock().unwrap().len(), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }
    #[test]
    fn classifier_accepts_only_typed_context_evidence() {
        assert!(rejection().is_context_length_exceeded());
        let mut failure = *rejection().provider_failure().unwrap();
        failure.upstream.code = UpstreamErrorKind::Unknown;
        failure.upstream.error_type = UpstreamErrorKind::ContextLengthExceeded;
        assert!(!LoopError::ProviderFailure(Box::new(failure)).is_context_length_exceeded());
        failure.upstream.error_type = UpstreamErrorKind::InvalidRequestError;
        failure.upstream.http_status = Some(400);
        assert!(!LoopError::ProviderFailure(Box::new(failure)).is_context_length_exceeded());
        assert!(
            !LoopError::Provider("maximum context length exceeded".into())
                .is_context_length_exceeded()
        );
        failure.upstream.code = UpstreamErrorKind::ContextLengthExceeded;
        failure.upstream.error_type = UpstreamErrorKind::ContentPolicyViolation;
        assert!(!LoopError::ProviderFailure(Box::new(failure)).is_context_length_exceeded());
        failure.upstream.error_type = UpstreamErrorKind::InvalidRequestError;
        for reason in [
            ProviderFailureReason::Cancelled,
            ProviderFailureReason::ReplayUnsafe,
            ProviderFailureReason::RetryBudget,
            ProviderFailureReason::RetryExhausted,
            ProviderFailureReason::Stopped(crate::inference::StopReason::OutputIrrevocable),
        ] {
            failure.reason = reason;
            assert!(!LoopError::ProviderFailure(Box::new(failure)).is_context_length_exceeded());
        }
        assert_eq!(
            serde_json::to_string(&MutationPoint::ContextLengthRejected).unwrap(),
            "\"ContextLengthRejected\""
        );
    }
    #[tokio::test]
    async fn recovery_without_pending_input_rolls_back() {
        for edit in [Edit::Empty, Edit::AssistantTail] {
            let (mut driver, requests, calls, replacements, _) =
                driver(FailureSite::Begin, edit, 2, Duration::from_secs(1)).await;
            assert!(
                driver
                    .next()
                    .await
                    .unwrap_err()
                    .is_context_length_exceeded()
            );
            let requests = requests.lock().unwrap();
            assert_eq!(requests.len(), 1);
            assert_eq!(calls.load(Ordering::SeqCst), 1);
            assert_eq!(driver.transcript, requests[0].transcript);
            assert!(replacements.lock().unwrap().is_empty());
        }
    }

    #[tokio::test]
    async fn cancellation_finalizes_held_provider_turn() {
        let (mut driver, _, _, _, controller) = driver(
            FailureSite::SlowStream,
            Edit::Change,
            2,
            Duration::from_secs(5),
        )
        .await;
        let session = driver.session.as_ref().unwrap();
        let cancellations = session.cancellations.clone();
        let polls = session.polls.clone();
        let cancel = async {
            while polls.load(Ordering::SeqCst) < 2 {
                tokio::task::yield_now().await;
            }
            controller.interrupt();
        };
        let (result, _) = timeout(Duration::from_secs(2), async {
            tokio::join!(driver.next(), cancel)
        })
        .await
        .unwrap();
        assert!(matches!(result, Ok(LoopStep::Finished(_))));
        assert_eq!(cancellations.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn usage_recovery_requires_supersession_and_invalidates_only_on_commit() {
        for (allow_supersession, edit, succeeds) in [
            (false, Edit::Change, false),
            (true, Edit::Noop, false),
            (true, Edit::Fail, false),
            (true, Edit::Change, true),
        ] {
            let (mut driver, requests, calls, _, _) =
                driver(FailureSite::EarlyStream, edit, 2, Duration::from_secs(1)).await;
            driver.allow_supersession = allow_supersession;
            let events = StdArc::new(StdMutex::new(Vec::new()));
            driver.observers.push(StdArc::new(RecordingObserver {
                events: events.clone(),
            }));
            let result = driver.next().await;
            if succeeds {
                let LoopStep::Finished(result) = result.unwrap() else {
                    panic!("expected finished")
                };
                assert!(
                    result.usage.is_none(),
                    "rejected attempt usage must not leak into result"
                );
            } else {
                assert!(result.is_err());
            }
            assert_eq!(requests.lock().unwrap().len(), if succeeds { 2 } else { 1 });
            if !allow_supersession {
                assert_eq!(calls.load(Ordering::SeqCst), 0);
            }
            let sequence: Vec<_> = events
                .lock()
                .unwrap()
                .iter()
                .filter_map(|event| match event {
                    AgentEvent::UsageUpdated(_) => Some("usage"),
                    AgentEvent::ResponseAttemptSuperseded => Some("superseded"),
                    _ => None,
                })
                .collect();
            assert_eq!(
                sequence,
                if succeeds {
                    vec!["usage", "superseded"]
                } else {
                    vec!["usage"]
                }
            );
        }
    }

    #[cfg(not(feature = "otel"))]
    #[tokio::test]
    async fn input_capture_tracks_each_dispatched_transcript() {
        // Tracing callsite interest and max-level caches are process-global.
        // Keep this subscriber assertion isolated from concurrently running
        // tests that register/drop dispatchers for the same inference callsite.
        const CHILD: &str = "AGENTKIT_TEST_RECOVERY_INPUT_CAPTURE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "tests::context_recovery::input_capture_tracks_each_dispatched_transcript",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD, "1")
                .output()
                .expect("launch isolated input capture regression");
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                output.status.success(),
                "isolated regression failed:\n{stdout}\n{stderr}"
            );
            assert!(
                stdout.contains("1 passed"),
                "child did not execute the regression:\n{stdout}"
            );
            return;
        }
        use tracing_subscriber::prelude::*;
        struct InputRecords(StdArc<StdMutex<Vec<String>>>);
        impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for InputRecords {
            fn on_record(
                &self,
                _: &tracing::span::Id,
                values: &tracing::span::Record<'_>,
                _: tracing_subscriber::layer::Context<'_, S>,
            ) {
                struct Visitor<'a>(&'a StdMutex<Vec<String>>);
                impl tracing::field::Visit for Visitor<'_> {
                    fn record_debug(
                        &mut self,
                        field: &tracing::field::Field,
                        value: &dyn std::fmt::Debug,
                    ) {
                        if field.name() == "gen_ai.input.messages" {
                            self.0.lock().unwrap().push(format!("{value:?}"));
                        }
                    }
                }
                values.record(&mut Visitor(&self.0));
            }
        }
        let records = StdArc::new(StdMutex::new(Vec::new()));
        let subscriber = tracing_subscriber::registry().with(InputRecords(records.clone()));
        // This process runs only this exact test. Install the subscriber before
        // any driver work and keep it registered for the child's whole lifetime.
        tracing::subscriber::set_global_default(subscriber).unwrap();
        async {
            let (mut driver, requests, _, _, _) =
                driver(FailureSite::Begin, Edit::Change, 2, Duration::from_secs(1)).await;
            driver.telemetry = TelemetryConfig::default()
                .with_input_messages(MessageCapture::new(10, 10000).unwrap());
            driver.next().await.unwrap();
            let records = records.lock().unwrap();
            let requests = requests.lock().unwrap();
            assert_eq!(records.len(), requests.len());
            for (record, request) in records.iter().zip(requests.iter()) {
                assert_eq!(
                    *record,
                    format!(
                        "{:?}",
                        capture_messages(
                            &request.transcript,
                            driver.telemetry.input_messages.unwrap(),
                            CaptureOrder::NewestTail
                        )
                    )
                );
            }
            assert_ne!(records[0], records[1]);
        }
        .await;
    }
}
