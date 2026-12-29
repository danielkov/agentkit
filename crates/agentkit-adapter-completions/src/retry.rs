//! Reports one logical request's retries to the loop's retry observer.
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use agentkit_http::{LogicalDeadline, RetryCause};
use agentkit_loop::{
    LoopError, ProviderClassification, ProviderFailure, ProviderFailureReason, ProviderRetryEvent,
    ProviderRoute, RetryAccounting, RetryObserver, RetryProgress,
};

/// Backoff can be zero, so limit how often progress is published.
const PROGRESS_INTERVAL: Duration = Duration::from_millis(250);

pub(crate) struct RetryTracker {
    observer: Option<Arc<dyn RetryObserver>>,
    started: Instant,
    deadline: Option<LogicalDeadline>,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    accounting: RetryAccounting,
    last_failure: Option<(ProviderFailureReason, ProviderClassification)>,
    last_published: Option<Instant>,
    finalized: bool,
}

impl RetryTracker {
    pub(crate) fn new(
        observer: Option<Arc<dyn RetryObserver>>,
        started: Instant,
        deadline: Option<LogicalDeadline>,
    ) -> Self {
        Self {
            observer,
            started,
            deadline,
            state: Mutex::default(),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        // Plain counters stay valid even if a holder panicked.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Exact sends and completed waits of this logical request so far.
    pub(crate) fn accounting(&self) -> RetryAccounting {
        RetryAccounting {
            elapsed: self.started.elapsed(),
            ..self.state().accounting
        }
    }

    pub(crate) fn started_attempt(&self) {
        self.state().accounting.attempts += 1;
    }

    pub(crate) fn completed_wait(&self, delay: Duration) {
        let mut state = self.state();
        state.accounting.completed_backoff =
            state.accounting.completed_backoff.saturating_add(delay);
    }

    /// Call before waiting, so that a long backoff is visible while it runs.
    pub(crate) fn scheduled(
        &self,
        reason: ProviderFailureReason,
        upstream: ProviderClassification,
        next_delay: Duration,
    ) {
        {
            let mut state = self.state();
            state.last_failure = Some((reason, upstream));
            let now = Instant::now();
            if state
                .last_published
                .is_some_and(|last| now.duration_since(last) < PROGRESS_INTERVAL)
            {
                return;
            }
            state.last_published = Some(now);
        }
        self.emit(ProviderRetryEvent::Scheduled(RetryProgress {
            route: ProviderRoute::Unknown,
            reason,
            upstream,
            accounting: self.accounting(),
            next_delay,
        }));
    }

    /// Never carries the error text, which can hold raw provider output.
    pub(crate) fn stopped(&self, error: &LoopError) {
        let Some(last) = self.finalize() else {
            return;
        };
        let accounting = self.accounting();
        let failure = if let Some(failure) = error.provider_failure() {
            ProviderFailure {
                accounting,
                ..*failure
            }
        } else {
            let reason = if matches!(error, LoopError::Cancelled) {
                ProviderFailureReason::Cancelled
            } else if self
                .deadline
                .as_ref()
                .is_some_and(|deadline| deadline.remaining().is_err())
            {
                ProviderFailureReason::RetryBudget
            } else {
                ProviderFailureReason::Protocol
            };
            ProviderFailure {
                route: ProviderRoute::Unknown,
                reason,
                last_attempt_reason: last.map(|(reason, _)| reason),
                upstream: last.map(|(_, upstream)| upstream).unwrap_or_default(),
                accounting,
            }
        };
        self.emit(ProviderRetryEvent::Stopped(failure));
    }

    /// Clears retry activity, if any was reported.
    pub(crate) fn succeeded(&self) {
        if self.finalize().flatten().is_some() {
            self.emit(ProviderRetryEvent::Succeeded {
                route: ProviderRoute::Unknown,
                accounting: self.accounting(),
            });
        }
    }

    /// The last retried failure, or `None` if the request already ended.
    fn finalize(&self) -> Option<Option<(ProviderFailureReason, ProviderClassification)>> {
        let mut state = self.state();
        (!std::mem::replace(&mut state.finalized, true)).then_some(state.last_failure)
    }

    fn emit(&self, event: ProviderRetryEvent) {
        if let Some(observer) = &self.observer {
            observer.on_retry_event(event);
        }
    }
}

pub(crate) fn failure_reason(cause: &RetryCause) -> ProviderFailureReason {
    match cause {
        RetryCause::HttpRejection(_) => ProviderFailureReason::HttpStatus,
        RetryCause::ProviderFailure => ProviderFailureReason::ResponseFailed,
        RetryCause::StreamIdle => ProviderFailureReason::IdleTimeout,
        _ => ProviderFailureReason::Transport,
    }
}
