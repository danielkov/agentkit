//! Sanitized, payload-free model retry observations. These are not effects provenance.

use std::time::Duration;

use serde::{Deserialize, Serialize};

/// Static provider route; never an endpoint URL or account identifier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ProviderRoute {
    #[default]
    Unknown,
    OpenAiResponses,
    OpenAiChatGptResponses,
    Gemini,
}

/// Allowlisted provider type/code values. Unknown strings are never retained.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum UpstreamErrorKind {
    ServiceUnavailableError,
    ServerIsOverloaded,
    ServerError,
    RateLimitError,
    RateLimitExceeded,
    TemporarilyUnavailable,
    AuthenticationError,
    InvalidApiKey,
    InvalidAuthentication,
    Unauthorized,
    InvalidRequestError,
    PermissionDenied,
    InsufficientQuota,
    ContentPolicyViolation,
    /// Explicit provider rejection because the input exceeds the context window.
    ContextLengthExceeded,
    #[default]
    #[serde(other)]
    Unknown,
}

impl UpstreamErrorKind {
    /// Stable diagnostic spelling for recognized upstream classifications.
    pub fn diagnostic_label(self) -> Option<&'static str> {
        match self {
            UpstreamErrorKind::ServiceUnavailableError => Some("service_unavailable_error"),
            UpstreamErrorKind::ServerIsOverloaded => Some("server_is_overloaded"),
            UpstreamErrorKind::ServerError => Some("server_error"),
            UpstreamErrorKind::RateLimitError => Some("rate_limit_error"),
            UpstreamErrorKind::RateLimitExceeded => Some("rate_limit_exceeded"),
            UpstreamErrorKind::TemporarilyUnavailable => Some("temporarily_unavailable"),
            UpstreamErrorKind::AuthenticationError => Some("authentication_error"),
            UpstreamErrorKind::InvalidApiKey => Some("invalid_api_key"),
            UpstreamErrorKind::InvalidAuthentication => Some("invalid_authentication"),
            UpstreamErrorKind::Unauthorized => Some("unauthorized"),
            UpstreamErrorKind::InvalidRequestError => Some("invalid_request_error"),
            UpstreamErrorKind::PermissionDenied => Some("permission_denied"),
            UpstreamErrorKind::InsufficientQuota => Some("insufficient_quota"),
            UpstreamErrorKind::ContentPolicyViolation => Some("content_policy_violation"),
            UpstreamErrorKind::ContextLengthExceeded => Some("context_length_exceeded"),
            UpstreamErrorKind::Unknown => None,
        }
    }
}

/// Sanitized source classification, kept separate from the local stopping reason.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderClassification {
    pub error_type: UpstreamErrorKind,
    pub code: UpstreamErrorKind,
    /// Source HTTP status, if present. No headers or response body are retained.
    pub http_status: Option<u16>,
}

/// Local reason for a failed attempt or logical request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ProviderFailureReason {
    HttpStatus,
    Transport,
    ResponseFailed,
    Protocol,
    InvalidRequest,
    Authentication,
    AttemptTimeout,
    IdleTimeout,
    RetryExhausted,
    RetryBudget,
    RetryDisabled,
    ReplayUnsafe,
    Cancelled,
}

/// Per-logical-request accounting, independent of policy retry count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetryAccounting {
    /// Actual HTTP sends started, including a resend after authentication refresh.
    /// Preflight/authentication failures can have zero attempts.
    pub attempts: u64,
    /// Sum of requested durations of fully completed backoff waits. Interrupted
    /// waits contribute zero, even when they consumed wall-clock time.
    pub completed_backoff: Duration,
    /// Monotonic elapsed time since before initial authentication/preflight.
    pub elapsed: Duration,
}

/// A nonterminal snapshot emitted before a retry wait or reactive refresh.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetryProgress {
    pub route: ProviderRoute,
    pub reason: ProviderFailureReason,
    pub upstream: ProviderClassification,
    /// Attempts already started. The planned next send is `attempts + 1`, but
    /// cancellation/preflight failure can prevent it from ever starting.
    pub accounting: RetryAccounting,
    pub next_delay: Duration,
}

/// Payload-free terminal model failure. Display and Debug contain only typed data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
#[error("provider request failed ({reason:?}; attempts: {attempts})", attempts = .accounting.attempts)]
pub struct ProviderFailure {
    pub route: ProviderRoute,
    pub reason: ProviderFailureReason,
    /// Last failed request-attempt category, retained across local budget/limit stops.
    /// None when no request attempt failed (for example initial authentication).
    pub last_attempt_reason: Option<ProviderFailureReason>,
    pub upstream: ProviderClassification,
    pub accounting: RetryAccounting,
}

/// Observational lifecycle; never a second model result or a tool-effects record.
///
/// Correlate through the enclosing `ObservedEvent.session_id` and current
/// `AgentEvent::TurnStarted`. Direct session consumers own that association.
/// Stable fatal event IDs belong to the host, not to this payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ProviderRetryEvent {
    Scheduled(RetryProgress),
    /// Emitted once on explicit failure/cancellation, including zero-send failures.
    Stopped(ProviderFailure),
    /// Clears retry activity without introducing another successful model result.
    Succeeded {
        route: ProviderRoute,
        accounting: RetryAccounting,
    },
}

/// Synchronous, queue-free observer installed before `begin_turn`.
///
/// Implementations must not block or re-enter the session. Panics propagate, just
/// like loop observers; delivery cannot be guaranteed if observers panic/block.
/// Dropping a future or turn is not explicit cancellation and does not promise a
/// terminal observation. Implementations should rate-limit Scheduled snapshots
/// per logical turn, retaining exact accounting and unsuppressed terminal events.
pub trait RetryObserver: Send + Sync {
    fn on_retry_event(&self, event: ProviderRetryEvent);
}

impl<F: Fn(ProviderRetryEvent) + Send + Sync> RetryObserver for F {
    fn on_retry_event(&self, event: ProviderRetryEvent) {
        self(event);
    }
}

/// Optional fallback for upstream failures that escape adapter-level retries.
#[derive(Clone, Copy, Debug)]
pub struct InferenceRecoveryPolicy {
    delay: Duration,
}

impl InferenceRecoveryPolicy {
    /// Retry without an attempt limit, backing off from 250 ms to 30 seconds.
    /// Longer provider retry delays take precedence over local backoff.
    /// Cancellation, exhausted adapter retries and context recovery deadlines still apply.
    /// This policy is independent of the adapter's HTTP retry policy: it also repeats
    /// rejections that an adapter limited to transient failures returned without retrying.
    pub fn unbounded() -> Self {
        Self {
            delay: Duration::from_millis(250),
        }
    }

    pub(super) async fn wait(
        &mut self,
        retry_after: Option<Duration>,
        recovery: Option<super::ContextRecoveryInfo>,
        cancellation: Option<super::TurnCancellation>,
    ) -> Result<bool, super::LoopError> {
        let mut delay = self.delay.max(retry_after.unwrap_or_default());
        self.delay = (self.delay * 2).min(Duration::from_secs(30));
        super::cancellable_recovery(
            async {
                // A server hint may exceed the timer's representable deadline.
                while !delay.is_zero() {
                    let segment = delay.min(Duration::from_secs(86_400));
                    futures_timer::Delay::new(segment).await;
                    delay -= segment;
                }
                Ok(true)
            },
            recovery,
            cancellation.as_ref(),
        )
        .await
    }
}

/// Whether an unretried inference failure may be repeated. The upstream status,
/// type and code are irrelevant; the policy and cancellation set the limits.
/// Context overflow belongs to compaction, and an adapter's terminal decision
/// (exhaustion, replay safety, a failed stream) stays terminal.
pub(super) fn retryable(error: &super::LoopError) -> bool {
    use ProviderFailureReason as Reason;
    let Some(failure) = error.provider_failure() else {
        return false;
    };
    let retryable = |reason| {
        matches!(
            reason,
            Reason::Transport | Reason::AttemptTimeout | Reason::IdleTimeout | Reason::HttpStatus
        )
    };
    !error.is_context_length_exceeded()
        && retryable(failure.reason)
        && failure.last_attempt_reason.is_none_or(retryable)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AgentEvent;

    #[test]
    fn fallback_ignores_status_and_code_but_keeps_terminal_decisions() {
        use crate::LoopError;
        use ProviderFailureReason as Reason;
        let mut failure = ProviderFailure {
            route: ProviderRoute::Unknown,
            reason: Reason::HttpStatus,
            last_attempt_reason: Some(Reason::Transport),
            upstream: ProviderClassification::default(),
            accounting: RetryAccounting::default(),
        };
        assert!(retryable(&LoopError::ProviderFailure(Box::new(failure))));
        for status in 300..=599 {
            failure.upstream.http_status = Some(status);
            for code in [
                UpstreamErrorKind::Unknown,
                UpstreamErrorKind::InvalidRequestError,
                UpstreamErrorKind::InsufficientQuota,
                UpstreamErrorKind::PermissionDenied,
            ] {
                failure.upstream.code = code;
                assert!(retryable(&LoopError::ProviderFailure(Box::new(failure))));
            }
        }
        failure.upstream.code = UpstreamErrorKind::ContextLengthExceeded;
        assert!(!retryable(&LoopError::ProviderFailure(Box::new(failure))));
        failure.upstream = ProviderClassification::default();
        for reason in [
            Reason::Authentication,
            Reason::Protocol,
            Reason::InvalidRequest,
            Reason::ResponseFailed,
            Reason::RetryBudget,
            Reason::RetryDisabled,
            Reason::RetryExhausted,
            Reason::ReplayUnsafe,
            Reason::Cancelled,
        ] {
            failure.reason = reason;
            assert!(!retryable(&LoopError::ProviderFailure(Box::new(failure))));
        }
        failure.reason = Reason::Transport;
        failure.last_attempt_reason = Some(Reason::ReplayUnsafe);
        assert!(!retryable(&LoopError::ProviderFailure(Box::new(failure))));
        assert!(!retryable(&LoopError::Provider(
            "model turn ended without a Finished event".into()
        )));
    }

    #[test]
    fn context_length_kind_uses_stable_wire_name() {
        let kind = UpstreamErrorKind::ContextLengthExceeded;
        assert_eq!(
            serde_json::to_string(&kind).unwrap(),
            "\"context_length_exceeded\""
        );
        assert_eq!(
            serde_json::from_str::<UpstreamErrorKind>("\"context_length_exceeded\"").unwrap(),
            kind
        );
    }

    #[test]
    fn event_roundtrip_and_legacy_shape_remain_compatible() {
        let old = r#"{"RunStarted":{"session_id":"session"}}"#;
        let event: AgentEvent = serde_json::from_str(old).unwrap();
        assert_eq!(serde_json::to_string(&event).unwrap(), old);
        let current = AgentEvent::ProviderRetry(ProviderRetryEvent::Stopped(ProviderFailure {
            route: ProviderRoute::OpenAiChatGptResponses,
            reason: ProviderFailureReason::RetryExhausted,
            last_attempt_reason: Some(ProviderFailureReason::ResponseFailed),
            upstream: ProviderClassification {
                error_type: UpstreamErrorKind::ServiceUnavailableError,
                code: UpstreamErrorKind::ServerIsOverloaded,
                http_status: None,
            },
            accounting: RetryAccounting {
                attempts: 3,
                completed_backoff: Duration::from_millis(125),
                elapsed: Duration::from_millis(250),
            },
        }));
        let encoded = serde_json::to_string(&current).unwrap();
        assert_eq!(
            serde_json::from_str::<AgentEvent>(&encoded).unwrap(),
            current
        );
        assert!(encoded.contains("service_unavailable_error"));
        assert!(encoded.contains("server_is_overloaded"));
        assert!(serde_json::from_str::<AgentEvent>(r#"{"ProviderRetry":{"Stopped":{}}}"#).is_err());
        assert_eq!(
            serde_json::from_str::<UpstreamErrorKind>(r#""future-private-value""#).unwrap(),
            UpstreamErrorKind::Unknown
        );
    }
}

#[cfg(test)]
mod cancellation_hook_tests {
    use crate::{
        Agent, LoopError, ModelAdapter, ModelSession, ModelTurn, ModelTurnEvent, SessionConfig,
        TurnRequest,
    };
    use agentkit_core::{CancellationController, Item, ItemKind, TurnCancellation, Usage};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    #[derive(Clone)]
    struct CancellingModel {
        controller: Arc<CancellationController>,
        notified: Arc<AtomicUsize>,
    }

    impl ModelAdapter for CancellingModel {
        type Session = Self;
        async fn start_session(&self, _: SessionConfig) -> Result<Self, LoopError> {
            Ok(self.clone())
        }
    }

    impl ModelSession for CancellingModel {
        type Turn = Self;
        async fn begin_turn(
            &mut self,
            _: TurnRequest,
            _: Option<&TurnCancellation>,
        ) -> Result<Self, LoopError> {
            Ok(self.clone())
        }
    }

    impl ModelTurn for CancellingModel {
        fn on_cancelled(&mut self) {
            self.notified.fetch_add(1, Ordering::SeqCst);
        }
        async fn next_event(
            &mut self,
            _: Option<&TurnCancellation>,
        ) -> Result<Option<ModelTurnEvent>, LoopError> {
            self.controller.interrupt();
            Ok(Some(ModelTurnEvent::Usage(Usage::default())))
        }
    }

    #[tokio::test]
    async fn driver_notifies_before_dropping_a_turn_cancelled_between_events() {
        let controller = Arc::new(CancellationController::new());
        let notified = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .model(CancellingModel {
                controller: controller.clone(),
                notified: notified.clone(),
            })
            .cancellation(controller.handle())
            .input(vec![Item::text(ItemKind::User, "hello")])
            .build()
            .unwrap();
        let mut driver = agent.start(SessionConfig::new("session")).await.unwrap();
        driver.next().await.unwrap();
        assert_eq!(notified.load(Ordering::SeqCst), 1);
    }
}
