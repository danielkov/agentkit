//! Policy and accounting for a logical inference.
//!
//! Every provider error is retried. No status, code, message, credential, quota,
//! policy or transport failure proves that the next attempt will fail: accounts
//! are topped up, policies change, login servers come back, and providers reject
//! valid requests. A [`Fault`] therefore has no way to ask for a stop. Inference
//! ends only for a [`StopReason`], and each one is a fact about the caller or the
//! request, never about what a provider said. Do not add one for a provider error.
use crate::{
    LoopError, ProviderClassification, ProviderFailure, ProviderFailureReason as Reason,
    ProviderRetryEvent as Event, ProviderRoute, RetryAccounting, RetryObserver, RetryProgress,
    UpstreamErrorKind as Kind,
};
use serde::{Deserialize, Serialize};
use std::{
    hash::{BuildHasher, RandomState},
    sync::{Arc, Mutex, MutexGuard},
    time::{Duration, Instant},
};

/// The complete list of reasons to abandon an inference.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// The caller cancelled.
    Cancelled,
    /// The time budget that the caller set ran out.
    DeadlineReached,
    /// The retry limit that the caller set ran out.
    SendLimit,
    /// The request could not be built, so nothing was ever sent.
    InvalidInput,
    /// The response already completed.
    AlreadyCompleted,
    /// Reads codes that earlier releases recorded. Never stops an inference.
    #[serde(other)]
    Retired,
}
impl StopReason {
    /// Stable diagnostic label; never includes request or provider strings.
    pub fn code(self) -> &'static str {
        match self {
            Self::Cancelled => "cancelled",
            Self::DeadlineReached => "deadline_reached",
            Self::SendLimit => "send_limit",
            Self::InvalidInput => "invalid_input",
            Self::AlreadyCompleted => "already_completed",
            Self::Retired => "retired",
        }
    }

    pub fn error(self) -> LoopError {
        use StopReason::*;
        let reason = match self {
            Cancelled => return LoopError::Cancelled,
            DeadlineReached => Reason::RetryBudget,
            SendLimit => Reason::RetryExhausted,
            InvalidInput | AlreadyCompleted | Retired => Reason::Stopped(self),
        };
        LoopError::ProviderFailure(Box::new(ProviderFailure {
            reason,
            route: ProviderRoute::Unknown,
            upstream: Default::default(),
            last_attempt_reason: None,
            accounting: Default::default(),
        }))
    }

    /// The stop that an error represents, or `None` when it must be retried.
    pub fn of(error: &LoopError) -> Option<Self> {
        match error {
            LoopError::Cancelled => Some(Self::Cancelled),
            LoopError::ContextRecoveryDeadlineExceeded => Some(Self::DeadlineReached),
            LoopError::ProviderFailure(failure) => Self::from_reason(failure.reason),
            // Raised by this process before or outside a request.
            LoopError::InvalidState(_) | LoopError::Tool(_) | LoopError::Unsupported(_) => {
                Some(Self::InvalidInput)
            }
            LoopError::Provider(_) | LoopError::Mutator(_) => None,
        }
    }

    fn from_reason(reason: Reason) -> Option<Self> {
        match reason {
            Reason::Cancelled => Some(Self::Cancelled),
            Reason::RetryBudget => Some(Self::DeadlineReached),
            Reason::RetryExhausted | Reason::RetryDisabled => Some(Self::SendLimit),
            Reason::Stopped(Self::Retired) => None,
            Reason::Stopped(stop) => Some(stop),
            // Listed so that a new reason has to be classified here.
            Reason::HttpStatus
            | Reason::Transport
            | Reason::ResponseFailed
            | Reason::Protocol
            | Reason::InvalidRequest
            | Reason::Authentication
            | Reason::AttemptTimeout
            | Reason::IdleTimeout
            | Reason::ReplayUnsafe => None,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Retry(Duration),
    /// Renew the credential after this wait, then retry.
    Refresh(Duration),
    RepairContext,
    Stop(StopReason),
}

/// A failed attempt. It can shape the next attempt but cannot prevent it.
#[derive(Clone, Copy, Debug)]
pub struct Fault {
    reason: Reason,
    upstream: ProviderClassification,
    hint: Option<Duration>,
    credentials: bool,
    unrepaired: bool,
}
impl Fault {
    pub fn new(reason: Reason) -> Self {
        Self {
            reason,
            upstream: Default::default(),
            hint: None,
            credentials: false,
            unrepaired: false,
        }
    }
    /// Separates an error to retry from a [`StopReason`].
    pub fn from_error(error: &LoopError) -> Result<Self, StopReason> {
        if let Some(stop) = StopReason::of(error) {
            return Err(stop);
        }
        Ok(match error.provider_failure() {
            Some(f) => Self::new(f.reason).upstream(f.upstream),
            None => Self::new(Reason::Protocol),
        })
    }
    pub fn upstream(mut self, value: ProviderClassification) -> Self {
        self.upstream = value;
        self
    }
    pub fn hint(mut self, value: Option<Duration>) -> Self {
        self.hint = value;
        self
    }
    pub fn credentials(mut self) -> Self {
        self.credentials = true;
        self
    }
    /// The context cannot shrink now. Wait and send it again.
    pub fn context_unrepaired(mut self) -> Self {
        self.unrepaired = true;
        self
    }
}

/// A provider can ask for a wait of hours, such as the rest of a quota window.
/// Try again sooner, because the account can change in the meantime.
const MAX_HINT: Duration = Duration::from_secs(300);

#[derive(Default)]
struct Ledger {
    accounting: RetryAccounting,
    retries: usize,
    refreshed: bool,
    last: Option<Reason>,
    upstream: ProviderClassification,
    published: Option<Duration>,
    wait_started: Option<Instant>,
    finished: bool,
}
impl Ledger {
    /// A failed refresh is not another inference send.
    fn record(&mut self, fault: Fault) {
        if self.accounting.attempts != 0
            && (self.last.is_none() || fault.upstream != ProviderClassification::default())
        {
            self.last = Some(fault.reason);
            self.upstream = fault.upstream;
        }
    }
}
/// Shared only by the opener, decoder and any racing copy of one request.
/// No lock is acquired for deltas or ordinary reads from the wire.
pub struct Recovery {
    route: ProviderRoute,
    observer: Option<Arc<dyn RetryObserver>>,
    started: Instant,
    max_retries: usize,
    budget: Duration,
    initial: Duration,
    cap: Duration,
    ledger: Mutex<Ledger>,
}
/// A pending logical operation, not an individual poll or racing attempt.
pub struct RecoveryGuard(Option<Arc<Recovery>>);
impl RecoveryGuard {
    pub fn disarm(mut self) {
        self.0 = None;
    }
}
impl std::ops::Deref for RecoveryGuard {
    type Target = Arc<Recovery>;
    fn deref(&self) -> &Self::Target {
        self.0.as_ref().expect("armed until consumed")
    }
}
impl Drop for RecoveryGuard {
    fn drop(&mut self) {
        if let Some(recovery) = &self.0
            && !std::thread::panicking()
        {
            let _ = recovery.finish(LoopError::Cancelled);
        }
    }
}

impl Recovery {
    pub fn new(
        route: ProviderRoute,
        observer: Option<Arc<dyn RetryObserver>>,
        max_retries: usize,
        budget: Duration,
        initial: Duration,
        cap: Duration,
    ) -> Self {
        Self {
            route,
            observer,
            max_retries,
            budget,
            initial,
            cap,
            started: Instant::now(),
            ledger: Mutex::default(),
        }
    }
    fn state(&self) -> MutexGuard<'_, Ledger> {
        // Only Copy counters and classifications under this lock; updates use
        // saturating arithmetic, never call out, await, or transfer ownership.
        self.ledger
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }
    /// When the budget ends, if it does.
    pub fn deadline(&self) -> Option<Instant> {
        self.started.checked_add(self.budget)
    }
    pub fn retries(&self) -> usize {
        self.state().retries
    }
    pub fn accounting(&self) -> RetryAccounting {
        RetryAccounting {
            elapsed: self.elapsed(),
            ..self.state().accounting
        }
    }
    pub fn guard(self: &Arc<Self>) -> RecoveryGuard {
        RecoveryGuard(Some(self.clone()))
    }
    pub fn received_status(&self, status: u16) {
        if !(200..300).contains(&status) {
            let mut s = self.state();
            s.last = Some(Reason::HttpStatus);
            s.upstream = ProviderClassification {
                http_status: Some(status),
                ..Default::default()
            };
        }
    }
    /// Reserve a second generation before racing it, without scheduling a wait.
    pub fn reserve_hedge(&self) -> bool {
        let mut s = self.state();
        if s.finished || self.elapsed() >= self.budget || s.retries >= self.max_retries {
            return false;
        }
        s.retries += 1;
        true
    }
    /// Count from an earlier start, so that `elapsed` and the budget cover it.
    pub fn since(mut self, started: Instant) -> Self {
        self.started = started;
        self
    }
    /// Continue after a generation that another ledger recorded.
    pub(crate) fn resume(&self, generation: RetryAccounting) {
        let mut s = self.state();
        s.last = None;
        s.upstream = Default::default();
        let total = &mut s.accounting;
        total.attempts = total.attempts.saturating_add(generation.attempts.max(1));
        total.completed_backoff = total
            .completed_backoff
            .saturating_add(generation.completed_backoff);
    }
    pub fn started_attempt(&self) {
        let mut s = self.state();
        s.last = None;
        s.upstream = Default::default();
        s.accounting.attempts = s.accounting.attempts.saturating_add(1)
    }
    /// Wait once for the reserved retry. Keep the start in the ledger: a
    /// cancelled event poll must not start the same backoff again on repoll.
    /// A caller can interrupt this future using its native cancellation scope.
    pub async fn wait(&self, delay: Duration) -> Result<(), LoopError> {
        let started = *self.state().wait_started.get_or_insert_with(Instant::now);
        loop {
            let remaining = self.budget.saturating_sub(self.elapsed());
            if remaining.is_zero() {
                return Err(StopReason::DeadlineReached.error());
            }
            let left = delay.saturating_sub(started.elapsed());
            if left.is_zero() {
                break;
            }
            futures_timer::Delay::new(left.min(remaining).min(Duration::from_secs(86400))).await;
        }
        self.completed_wait(delay);
        Ok(())
    }
    pub fn completed_wait(&self, delay: Duration) {
        let mut s = self.state();
        s.wait_started = None;
        s.accounting.completed_backoff = s.accounting.completed_backoff.saturating_add(delay)
    }
    fn emit(&self, event: Event) {
        if let Some(observer) = &self.observer {
            observer.on_retry_event(event)
        }
    }
    /// Keep a failure for diagnostics when the caller's limit already ended the wait.
    pub fn record(&self, fault: Fault) {
        self.state().record(fault);
    }
    /// The error for [`Action::RepairContext`]. The loop repairs and sends again.
    pub fn context_error(&self) -> LoopError {
        let s = self.state();
        LoopError::ProviderFailure(Box::new(ProviderFailure {
            route: self.route,
            reason: s.last.unwrap_or(Reason::HttpStatus),
            last_attempt_reason: None,
            upstream: ProviderClassification {
                code: Kind::ContextLengthExceeded,
                ..s.upstream
            },
            accounting: Default::default(),
        }))
    }
    pub fn decide(&self, fault: Fault) -> Action {
        self.choose(fault, false)
    }
    pub fn takeover(&self, fault: Fault) -> Action {
        self.choose(fault, true)
    }
    fn choose(&self, fault: Fault, takeover: bool) -> Action {
        use StopReason::*;
        let mut s = self.state();
        if s.finished {
            return Action::Stop(AlreadyCompleted);
        }
        let elapsed = self.elapsed();
        s.record(fault);
        if elapsed >= self.budget {
            return Action::Stop(DeadlineReached);
        }
        if fault.upstream.code == Kind::ContextLengthExceeded && !fault.unrepaired {
            return Action::RepairContext;
        }
        if !takeover && s.retries >= self.max_retries {
            return Action::Stop(SendLimit);
        }
        let delay = if takeover {
            Duration::ZERO
        } else if fault.credentials && !std::mem::replace(&mut s.refreshed, true) {
            // An expired credential is routine. Later rejections wait like any error.
            Duration::ZERO
        } else if let Some(hint) = fault.hint.filter(|h| !h.is_zero()) {
            hint.min(MAX_HINT.max(self.cap)).min(self.budget)
        } else {
            let cap = self
                .initial
                .saturating_mul(1u32 << s.retries.min(31))
                .min(self.cap);
            let nanos = cap.as_nanos().min(u128::from(u64::MAX));
            // Equal jitter keeps an outage from degenerating into rapid retries.
            let random = u128::from(RandomState::new().hash_one(s.retries));
            Duration::from_nanos((nanos / 2 + ((random * (nanos / 2)) >> 64)) as u64)
        };
        if !takeover {
            s.retries = s.retries.saturating_add(1);
        }
        if s.published
            .is_none_or(|t| elapsed.saturating_sub(t) >= Duration::from_millis(250))
        {
            s.published = Some(elapsed);
            let accounting = RetryAccounting {
                elapsed,
                ..s.accounting
            };
            drop(s);
            self.emit(Event::Scheduled(RetryProgress {
                route: self.route,
                reason: fault.reason,
                upstream: fault.upstream,
                accounting,
                next_delay: delay,
            }));
        }
        if fault.credentials && !takeover {
            Action::Refresh(delay)
        } else {
            Action::Retry(delay)
        }
    }
    pub fn succeed(&self) {
        let mut s = self.state();
        if s.finished {
            return;
        }
        s.finished = true;
        let accounting = RetryAccounting {
            elapsed: self.elapsed(),
            ..s.accounting
        };
        drop(s);
        self.emit(Event::Succeeded {
            route: self.route,
            accounting,
        });
    }
    /// End this ledger with its accounting on the error. Observers hear of it
    /// only when the error stops the inference; the loop retries any other.
    pub fn finish(&self, error: LoopError) -> LoopError {
        let stopped = StopReason::of(&error).is_some();
        let (reason, upstream) = match error.provider_failure() {
            Some(f) => (f.reason, f.upstream),
            None => (
                match StopReason::of(&error) {
                    Some(StopReason::Cancelled) => Reason::Cancelled,
                    Some(stop) => Reason::Stopped(stop),
                    None => Reason::Protocol,
                },
                Default::default(),
            ),
        };
        let mut s = self.state();
        let failure = ProviderFailure {
            route: self.route,
            reason,
            last_attempt_reason: error
                .provider_failure()
                .and_then(|f| f.last_attempt_reason)
                .filter(|reason| StopReason::from_reason(*reason).is_some())
                .or_else(|| {
                    if upstream != ProviderClassification::default() && s.accounting.attempts > 0 {
                        Some(reason)
                    } else {
                        s.last
                            .or_else(|| (s.accounting.attempts > 0 && !stopped).then_some(reason))
                    }
                }),
            upstream: if upstream == ProviderClassification::default() {
                s.upstream
            } else {
                upstream
            },
            accounting: RetryAccounting {
                elapsed: self.elapsed(),
                ..s.accounting
            },
        };
        if !s.finished {
            s.finished = true;
            drop(s);
            if stopped {
                self.emit(Event::Stopped(failure));
            }
        }
        if matches!(error, LoopError::Cancelled) {
            error
        } else {
            LoopError::ProviderFailure(Box::new(failure))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use StopReason::*;
    fn controller(limit: usize, budget: Duration) -> Recovery {
        Recovery::new(
            ProviderRoute::Unknown,
            None,
            limit,
            budget,
            Duration::from_secs(1),
            Duration::from_secs(4),
        )
    }
    fn peer(code: Kind) -> Fault {
        Fault::new(Reason::ResponseFailed).upstream(ProviderClassification {
            code,
            ..Default::default()
        })
    }
    #[test]
    fn throttling_keeps_exact_accounting_and_never_suppresses_terminal() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let capture = events.clone();
        let tracker = Recovery::new(
            ProviderRoute::OpenAiResponses,
            Some(Arc::new(move |event| capture.lock().unwrap().push(event))),
            usize::MAX,
            Duration::MAX,
            Duration::ZERO,
            Duration::ZERO,
        );
        for _ in 0..5 {
            tracker.started_attempt();
            tracker.completed_wait(Duration::from_millis(15));
            assert!(matches!(
                tracker.decide(Fault::new(Reason::Transport)),
                Action::Retry(_)
            ));
        }
        let error = tracker.finish(DeadlineReached.error());
        assert_eq!(error.provider_failure().unwrap().accounting.attempts, 5);
        assert_eq!(
            error
                .provider_failure()
                .unwrap()
                .accounting
                .completed_backoff,
            Duration::from_millis(75)
        );
        assert_eq!(
            error.provider_failure().unwrap().route,
            ProviderRoute::OpenAiResponses
        );
        tracker.succeed(); // finalization is idempotent, even across dispositions
        let events = events.lock().unwrap();
        assert!(matches!(events.first(), Some(Event::Scheduled(_))));
        assert_eq!(events.len(), 2);
        assert!(matches!(events.last(), Some(Event::Stopped(_))));
    }

    #[test]
    fn unclassified_failures_continue_after_escalation() {
        let c = controller(usize::MAX, Duration::MAX);
        for status in 300..600 {
            c.started_attempt();
            let f = Fault::new(Reason::HttpStatus).upstream(ProviderClassification {
                http_status: Some(status),
                ..Default::default()
            });
            assert!(matches!(c.decide(f),Action::Retry(d) if d<=Duration::from_secs(4)));
        }
        for reason in [
            Reason::ResponseFailed,
            Reason::Protocol,
            Reason::AttemptTimeout,
            Reason::IdleTimeout,
            Reason::Transport,
        ] {
            assert!(matches!(c.decide(Fault::new(reason)), Action::Retry(_)));
        }
        assert_eq!(c.accounting().attempts, 300);
        assert_eq!(
            c.decide(peer(Kind::ContextLengthExceeded)),
            Action::RepairContext
        );
    }
    /// The rule this module exists for. If a new error makes this fail, retry the
    /// error. Do not exempt it here.
    #[test]
    fn no_provider_error_stops_an_inference() {
        // Adding a kind or a reason makes these matches fail to compile. Add it to
        // the list next to the match as well.
        fn known_kind(kind: Kind) {
            match kind {
                Kind::ServiceUnavailableError
                | Kind::ServerIsOverloaded
                | Kind::ServerError
                | Kind::RateLimitError
                | Kind::RateLimitExceeded
                | Kind::TemporarilyUnavailable
                | Kind::AuthenticationError
                | Kind::InvalidApiKey
                | Kind::InvalidAuthentication
                | Kind::Unauthorized
                | Kind::InvalidRequestError
                | Kind::PermissionDenied
                | Kind::InsufficientQuota
                | Kind::ContentPolicyViolation
                | Kind::ContextLengthExceeded
                | Kind::Unknown => {}
            }
        }
        let kinds = [
            Kind::ServiceUnavailableError,
            Kind::ServerIsOverloaded,
            Kind::ServerError,
            Kind::RateLimitError,
            Kind::RateLimitExceeded,
            Kind::TemporarilyUnavailable,
            Kind::AuthenticationError,
            Kind::InvalidApiKey,
            Kind::InvalidAuthentication,
            Kind::Unauthorized,
            Kind::InvalidRequestError,
            Kind::PermissionDenied,
            Kind::InsufficientQuota,
            Kind::ContentPolicyViolation,
            Kind::ContextLengthExceeded,
            Kind::Unknown,
        ];
        kinds.into_iter().for_each(known_kind);
        // `from_reason` is exhaustive, so a new reason is classified there first.
        let reasons = [
            Reason::HttpStatus,
            Reason::Transport,
            Reason::ResponseFailed,
            Reason::Protocol,
            Reason::InvalidRequest,
            Reason::Authentication,
            Reason::AttemptTimeout,
            Reason::IdleTimeout,
            Reason::ReplayUnsafe,
            Reason::Stopped(Retired),
        ];
        let statuses = std::iter::once(None).chain((100..1000).map(Some));
        let c = controller(usize::MAX, Duration::MAX);
        for http_status in statuses {
            for reason in reasons {
                for code in kinds {
                    for error_type in kinds {
                        let upstream = ProviderClassification {
                            error_type,
                            code,
                            http_status,
                        };
                        let error = LoopError::ProviderFailure(Box::new(ProviderFailure {
                            route: ProviderRoute::Unknown,
                            reason,
                            last_attempt_reason: None,
                            upstream,
                            accounting: Default::default(),
                        }));
                        let fault = Fault::from_error(&error).expect("no provider error stops");
                        for fault in [fault, fault.credentials(), fault.context_unrepaired()] {
                            assert!(
                                !matches!(c.decide(fault), Action::Stop(_)),
                                "{reason:?} {upstream:?}"
                            );
                        }
                    }
                }
            }
        }
        for error in [
            LoopError::Provider("anything a provider can say".into()),
            LoopError::Mutator("compaction failed".into()),
        ] {
            assert!(Fault::from_error(&error).is_ok());
        }
    }
    #[test]
    fn only_the_caller_or_a_finished_or_unbuilt_request_stops() {
        let unknown = peer(Kind::Unknown);
        assert_eq!(
            controller(1, Duration::ZERO).decide(unknown),
            Action::Stop(DeadlineReached)
        );
        assert_eq!(
            controller(0, Duration::MAX).decide(unknown),
            Action::Stop(SendLimit)
        );
        for stop in [
            Cancelled,
            DeadlineReached,
            SendLimit,
            InvalidInput,
            AlreadyCompleted,
        ] {
            assert_eq!(Fault::from_error(&stop.error()).unwrap_err(), stop);
            assert_eq!(serde_json::to_value(stop).unwrap(), stop.code());
            let finished = controller(1, Duration::MAX).finish(stop.error());
            assert_eq!(StopReason::of(&finished), Some(stop));
        }
        let c = controller(1, Duration::MAX);
        let unbuilt = c.finish(LoopError::Unsupported("audio".into()));
        assert_eq!(StopReason::of(&unbuilt), Some(InvalidInput));
        c.succeed();
        assert_eq!(c.decide(unknown), Action::Stop(AlreadyCompleted));
    }
    #[test]
    fn codes_from_earlier_releases_still_load_and_never_stop() {
        for code in ["access_denied", "quota_unavailable", "output_irrevocable"] {
            let stop: StopReason = serde_json::from_value(code.into()).unwrap();
            assert_eq!(stop, Retired);
            assert!(Fault::from_error(&stop.error()).is_ok());
        }
    }
    #[test]
    fn rejected_credentials_refresh_at_once_and_then_back_off() {
        let c = controller(usize::MAX, Duration::MAX);
        let fault = peer(Kind::InvalidApiKey).credentials();
        assert_eq!(c.decide(fault), Action::Refresh(Duration::ZERO));
        for _ in 0..10 {
            assert!(matches!(c.decide(fault), Action::Refresh(d) if !d.is_zero()));
        }
    }
    #[test]
    fn a_long_provider_wait_does_not_hide_a_recovered_account() {
        let c = controller(usize::MAX, Duration::MAX);
        let quota = peer(Kind::InsufficientQuota);
        assert_eq!(
            c.decide(quota.hint(Some(Duration::from_secs(17)))),
            Action::Retry(Duration::from_secs(17))
        );
        assert_eq!(
            c.decide(quota.hint(Some(Duration::from_secs(18_000)))),
            Action::Retry(MAX_HINT)
        );
    }
    #[test]
    fn setup_preserves_rejection_until_another_send() {
        let c = controller(3, Duration::MAX);
        c.started_attempt();
        c.received_status(401);
        c.decide(Fault::new(Reason::AttemptTimeout));
        assert_eq!(c.state().upstream.http_status, Some(401));
        c.started_attempt();
        let mut f = *InvalidInput.error().provider_failure().unwrap();
        f.upstream.code = Kind::ContextLengthExceeded;
        let error = c.finish(LoopError::ProviderFailure(Box::new(f)));
        let failure = error.provider_failure().unwrap();
        assert_eq!(
            failure.last_attempt_reason,
            Some(Reason::Stopped(InvalidInput))
        );
        assert_eq!(failure.upstream.http_status, None);
    }
    #[test]
    fn a_panicking_observer_cannot_poison_the_ledger() {
        let c = Recovery::new(
            ProviderRoute::Unknown,
            Some(Arc::new(|_: Event| panic!("observer"))),
            1,
            Duration::MAX,
            Duration::ZERO,
            Duration::ZERO,
        );
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            c.decide(peer(Kind::Unknown))
        }));
        assert!(result.is_err());
        assert_eq!(c.decide(peer(Kind::Unknown)), Action::Stop(SendLimit));
    }
}
