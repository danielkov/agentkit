//! Policy and accounting for a logical inference. The transport owns sockets and
//! parsers, never a second eligibility policy. Only failures enter `decide`.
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

/// Evidence required to abandon an inference. Never infer one from an unknown
/// upstream status, a malformed response, or the text of an error.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    Cancelled,
    DeadlineReached,
    SendLimit,
    TransferLimit,
    InvalidInput,
    CredentialsRequired,
    AccessDenied,
    QuotaUnavailable,
    ContextUnrepairable,
    EffectUncertain,
    OutputIrrevocable,
    AlreadyCompleted,
    InvariantBroken,
    BufferLimit,
}
impl StopReason {
    /// Stable diagnostic label; never includes request or provider strings.
    pub fn code(self) -> &'static str {
        match self {
            Self::Cancelled => "cancelled",
            Self::DeadlineReached => "deadline_reached",
            Self::SendLimit => "send_limit",
            Self::TransferLimit => "transfer_limit",
            Self::InvalidInput => "invalid_input",
            Self::CredentialsRequired => "credentials_required",
            Self::AccessDenied => "access_denied",
            Self::QuotaUnavailable => "quota_unavailable",
            Self::ContextUnrepairable => "context_unrepairable",
            Self::EffectUncertain => "effect_uncertain",
            Self::OutputIrrevocable => "output_irrevocable",
            Self::AlreadyCompleted => "already_completed",
            Self::InvariantBroken => "invariant_broken",
            Self::BufferLimit => "buffer_limit",
        }
    }

    pub fn error(self) -> LoopError {
        use StopReason::*;
        let reason = match self {
            Cancelled => return LoopError::Cancelled,
            DeadlineReached => Reason::RetryBudget,
            SendLimit => Reason::RetryExhausted,
            CredentialsRequired => Reason::Authentication,
            InvalidInput => Reason::InvalidRequest,
            EffectUncertain => Reason::ReplayUnsafe,
            AccessDenied | TransferLimit | QuotaUnavailable | ContextUnrepairable
            | OutputIrrevocable | AlreadyCompleted | InvariantBroken | BufferLimit => {
                Reason::Stopped(self)
            }
        };
        LoopError::ProviderFailure(Box::new(ProviderFailure {
            recovery_complete: true,
            reason,
            route: ProviderRoute::Unknown,
            upstream: Default::default(),
            last_attempt_reason: None,
            accounting: Default::default(),
        }))
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Retry(Duration),
    Refresh,
    RepairContext,
    Stop(StopReason),
}

#[derive(Clone, Copy, Debug)]
pub struct Fault {
    reason: Reason,
    upstream: ProviderClassification,
    hint: Option<Duration>,
    stop: Option<StopReason>,
    credentials: bool,
    quota_reset: bool,
}
impl Fault {
    pub fn new(reason: Reason) -> Self {
        use StopReason::*;
        let stop = match reason {
            Reason::Cancelled => Some(Cancelled),
            Reason::ReplayUnsafe => Some(EffectUncertain),
            Reason::RetryBudget => Some(DeadlineReached),
            Reason::InvalidRequest => Some(InvalidInput),
            Reason::RetryExhausted | Reason::RetryDisabled => Some(SendLimit),
            Reason::Stopped(s) => Some(s),
            _ => None,
        };
        Self {
            reason,
            upstream: Default::default(),
            hint: None,
            stop,
            credentials: false,
            quota_reset: false,
        }
    }
    pub fn from_error(error: &LoopError) -> Self {
        match error {
            LoopError::Cancelled => Self::new(Reason::Cancelled),
            LoopError::ProviderFailure(f) => {
                let mut fault = Self::new(f.reason).upstream(f.upstream);
                if let Some(stop) = f.last_attempt_reason.and_then(|r| Self::new(r).stop) {
                    fault.stop = Some(stop);
                }
                fault
            }
            _ => Self::new(Reason::Protocol),
        }
    }
    pub fn stop_reason(&self) -> Option<StopReason> {
        self.stop
    }
    pub fn upstream(mut self, value: ProviderClassification) -> Self {
        self.upstream = value;
        self
    }
    pub fn hint(mut self, value: Option<Duration>) -> Self {
        self.hint = value;
        self
    }
    /// Only a provider-confirmed future reset can lift a hard quota refusal.
    pub fn quota_reset(mut self, delay: Duration) -> Self {
        self.quota_reset = !delay.is_zero();
        self.hint.get_or_insert(delay);
        self
    }
    pub fn stop(mut self, reason: StopReason) -> Self {
        self.stop = Some(reason);
        self
    }
    pub fn credentials(mut self) -> Self {
        self.credentials = true;
        self
    }
    pub fn visible(self, irrevocable: bool) -> Self {
        if irrevocable {
            self.stop(StopReason::OutputIrrevocable)
        } else {
            self
        }
    }
    pub fn unsafe_replay(self, unsafe_delivery: bool) -> Self {
        if unsafe_delivery {
            self.stop(StopReason::EffectUncertain)
        } else {
            self
        }
    }
}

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

pub(crate) fn refusal(upstream: ProviderClassification, reset: bool) -> Option<StopReason> {
    let codes = [upstream.code, upstream.error_type];
    if codes.contains(&Kind::PermissionDenied) || codes.contains(&Kind::ContentPolicyViolation) {
        Some(StopReason::AccessDenied)
    } else if codes.contains(&Kind::InsufficientQuota) && !reset {
        Some(StopReason::QuotaUnavailable)
    } else {
        None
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
        // A failed refresh is not another inference send.
        if s.accounting.attempts != 0
            && (s.last.is_none() || fault.upstream != ProviderClassification::default())
        {
            s.last = Some(fault.reason);
            s.upstream = fault.upstream;
        }
        if let Some(reason) = fault.stop {
            return Action::Stop(reason);
        }
        if elapsed >= self.budget {
            return Action::Stop(DeadlineReached);
        }
        if let Some(stop) = refusal(fault.upstream, fault.quota_reset) {
            return Action::Stop(stop);
        }
        if fault.upstream.code == Kind::ContextLengthExceeded {
            return Action::RepairContext;
        }
        if [fault.upstream.code, fault.upstream.error_type].contains(&Kind::InvalidRequestError) {
            return Action::Stop(InvalidInput);
        }
        if fault.credentials && s.refreshed {
            return Action::Stop(CredentialsRequired);
        }
        if !takeover && s.retries >= self.max_retries {
            return Action::Stop(SendLimit);
        }
        let delay = if takeover {
            Duration::ZERO
        } else if fault.credentials {
            s.refreshed = true;
            Duration::ZERO
        } else if let Some(hint) = fault.hint.filter(|h| !h.is_zero()) {
            hint.min(self.budget)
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
            Action::Refresh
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
    pub fn finish(&self, error: LoopError) -> LoopError {
        let fault = Fault::from_error(&error);
        let mut s = self.state();
        let failure = ProviderFailure {
            recovery_complete: true,
            route: self.route,
            reason: fault.reason,
            last_attempt_reason: error
                .provider_failure()
                .and_then(|f| f.last_attempt_reason)
                .filter(|reason| Fault::new(*reason).stop_reason().is_some())
                .or_else(|| {
                    if fault.upstream != ProviderClassification::default()
                        && s.accounting.attempts > 0
                    {
                        Some(fault.reason)
                    } else {
                        s.last.or_else(|| {
                            (s.accounting.attempts > 0 && fault.stop.is_none())
                                .then_some(fault.reason)
                        })
                    }
                }),
            upstream: if fault.upstream == ProviderClassification::default() {
                s.upstream
            } else {
                fault.upstream
            },
            accounting: RetryAccounting {
                elapsed: self.elapsed(),
                ..s.accounting
            },
        };
        if !s.finished {
            s.finished = true;
            drop(s);
            self.emit(Event::Stopped(failure));
        }
        if matches!(error, LoopError::Cancelled) {
            error
        } else {
            LoopError::ProviderFailure(Box::new(failure))
        }
    }
}

/// Third-party sessions can report a bare failure instead of owning a controller.
/// Never restart a managed operation or a context repair deadline here.
pub(crate) async fn recover_raw(
    slot: &mut Option<Recovery>,
    error: &LoopError,
    hint: Option<Duration>,
    context: Option<crate::ContextRecoveryInfo>,
    cancellation: Option<&crate::TurnCancellation>,
) -> Option<Result<bool, LoopError>> {
    match error {
        LoopError::ProviderFailure(f)
            if f.reason != Reason::Authentication
                && !f.recovery_complete
                && !error.is_context_length_exceeded() => {}
        _ => return None,
    }
    let controller = slot.get_or_insert_with(|| {
        Recovery::new(
            ProviderRoute::Unknown,
            None,
            usize::MAX,
            Duration::MAX,
            Duration::from_millis(250),
            Duration::from_secs(30),
        )
    });
    controller.started_attempt();
    let Action::Retry(delay) = controller.decide(Fault::from_error(error).hint(hint)) else {
        return None;
    };
    Some(
        crate::cancellable_recovery(
            async {
                controller.wait(delay).await?;
                Ok(true)
            },
            context,
            cancellation,
        )
        .await,
    )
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
            c.decide(peer(Kind::InsufficientQuota).quota_reset(Duration::from_secs(17))),
            Action::Retry(Duration::from_secs(17))
        );
        assert_eq!(
            c.decide(peer(Kind::ContextLengthExceeded)),
            Action::RepairContext
        );
    }
    #[test]
    fn stops_require_evidence() {
        let c = controller(3, Duration::MAX);
        let unknown = peer(Kind::Unknown);
        assert_eq!(
            controller(1, Duration::ZERO).decide(unknown),
            Action::Stop(DeadlineReached)
        );
        assert_eq!(
            controller(0, Duration::MAX).decide(unknown),
            Action::Stop(SendLimit)
        );
        assert_eq!(c.decide(unknown.credentials()), Action::Refresh);
        assert_eq!(
            c.decide(unknown.credentials()),
            Action::Stop(CredentialsRequired)
        );
        for (fault, expected) in [
            (Fault::new(Reason::Cancelled), Cancelled),
            (Fault::new(Reason::InvalidRequest), InvalidInput),
            (peer(Kind::InvalidRequestError), InvalidInput),
            (
                peer(Kind::InsufficientQuota).hint(Some(Duration::from_secs(1))),
                QuotaUnavailable,
            ),
            (
                peer(Kind::InsufficientQuota).quota_reset(Duration::ZERO),
                QuotaUnavailable,
            ),
            (peer(Kind::PermissionDenied), AccessDenied),
            (peer(Kind::ContentPolicyViolation), AccessDenied),
            (peer(Kind::InsufficientQuota), QuotaUnavailable),
            (unknown.visible(true), OutputIrrevocable),
            (
                peer(Kind::ContextLengthExceeded).unsafe_replay(true),
                EffectUncertain,
            ),
        ] {
            assert_eq!(c.decide(fault), Action::Stop(expected));
        }
        for stop in [
            DeadlineReached,
            SendLimit,
            InvalidInput,
            EffectUncertain,
            AccessDenied,
            QuotaUnavailable,
            OutputIrrevocable,
            Cancelled,
            BufferLimit,
            TransferLimit,
            ContextUnrepairable,
            InvariantBroken,
            AlreadyCompleted,
        ] {
            assert_eq!(
                c.decide(Fault::from_error(&stop.error())),
                Action::Stop(stop)
            );
            assert_eq!(serde_json::to_value(stop).unwrap(), stop.code());
        }
        assert_eq!(c.retries(), 1);
        c.succeed();
        assert_eq!(c.decide(unknown), Action::Stop(AlreadyCompleted));
    }
    #[tokio::test]
    async fn credential_stop_is_not_a_new_raw_attempt() {
        let mut slot = None;
        assert!(
            recover_raw(&mut slot, &CredentialsRequired.error(), None, None, None)
                .await
                .is_none()
        );
        assert!(slot.is_none());
    }
    #[test]
    fn refusal_beats_context_and_nested_stops_prevent_replay() {
        let c = controller(1, Duration::MAX);
        let upstream = ProviderClassification {
            code: Kind::ContextLengthExceeded,
            error_type: Kind::ContentPolicyViolation,
            http_status: Some(400),
        };
        assert_eq!(
            c.decide(Fault::new(Reason::HttpStatus).upstream(upstream)),
            Action::Stop(AccessDenied)
        );
        for stop in [EffectUncertain, OutputIrrevocable] {
            let mut failure = *stop.error().provider_failure().unwrap();
            failure.reason = Reason::Protocol;
            failure.last_attempt_reason = Some(Reason::Stopped(stop));
            assert_eq!(
                c.decide(Fault::from_error(&LoopError::ProviderFailure(Box::new(
                    failure
                )))),
                Action::Stop(stop)
            );
        }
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
        assert_eq!(failure.last_attempt_reason, Some(Reason::InvalidRequest));
        assert_eq!(failure.upstream.http_status, None);
        assert!(failure.recovery_complete);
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
