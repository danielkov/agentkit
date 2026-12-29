//! Reports one logical request's retries to the loop's retry observer.
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use agentkit_http::HttpError;
use agentkit_loop::{
    LoopError, ProviderClassification, ProviderFailure, ProviderFailureReason, ProviderRetryEvent,
    ProviderRoute, RetryAccounting, RetryObserver, RetryProgress,
};

/// Backoff can be close to zero, so limit how often short waits are published.
const PROGRESS_INTERVAL: Duration = Duration::from_millis(250);

pub(crate) struct RetryTracker {
    observer: Option<Arc<dyn RetryObserver>>,
    started: Instant,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    accounting: RetryAccounting,
    /// The latest failed request attempt. Credential failures are not attempts.
    last_failure: Option<(ProviderFailureReason, ProviderClassification)>,
    /// Why the adapter itself gave up, if it did.
    stop: Option<ProviderFailureReason>,
    published: bool,
    last_published: Option<Instant>,
    finalized: bool,
}

impl RetryTracker {
    pub(crate) fn new(observer: Option<Arc<dyn RetryObserver>>, started: Instant) -> Self {
        Self {
            observer,
            started,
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

    /// Record a failed attempt, whether or not it will be retried.
    pub(crate) fn failed(&self, reason: ProviderFailureReason, upstream: ProviderClassification) {
        self.state().last_failure = Some((reason, upstream));
    }

    pub(crate) fn failed_http(&self, error: &HttpError) {
        let reason = match error {
            // The budget ended the request; it says nothing about the attempt.
            HttpError::Timeout {
                operation: "logical request retry budget",
                ..
            } => return self.stop(ProviderFailureReason::RetryBudget),
            HttpError::Timeout {
                operation: "response stream idle",
                ..
            } => ProviderFailureReason::IdleTimeout,
            HttpError::Timeout { .. } => ProviderFailureReason::AttemptTimeout,
            HttpError::Request(_) | HttpError::Body(_) | HttpError::TruncatedBody { .. } => {
                ProviderFailureReason::Transport
            }
            _ => ProviderFailureReason::Protocol,
        };
        self.failed(reason, ProviderClassification::default());
    }

    /// Record why the adapter gives up, for errors that carry no typed reason.
    /// The first reason wins, because later ones follow from it. Only the budget
    /// can still interrupt a request that has used its last retry.
    pub(crate) fn stop(&self, reason: ProviderFailureReason) {
        let mut state = self.state();
        if reason == ProviderFailureReason::RetryBudget {
            state.stop = Some(reason);
        } else {
            state.stop.get_or_insert(reason);
        }
    }

    /// Publish the wait that follows the last failed attempt, before it starts.
    pub(crate) fn scheduled(&self, next_delay: Duration) {
        let (reason, upstream) = self.state().last_failure.unwrap_or((
            ProviderFailureReason::Transport,
            ProviderClassification::default(),
        ));
        self.publish(reason, upstream, next_delay);
    }

    pub(crate) fn publish(
        &self,
        reason: ProviderFailureReason,
        upstream: ProviderClassification,
        next_delay: Duration,
    ) {
        {
            let mut state = self.state();
            state.published = true;
            let now = Instant::now();
            // A long wait is always published: it must not look like the
            // short one before it, and it limits the rate by itself. So is a
            // credential refresh, which has no delay but can be slow.
            if next_delay < PROGRESS_INTERVAL
                && reason != ProviderFailureReason::Authentication
                && state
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
        let (last, stop) = {
            let mut state = self.state();
            if std::mem::replace(&mut state.finalized, true) {
                return;
            }
            (state.last_failure, state.stop)
        };
        let accounting = self.accounting();
        let failure = if let Some(failure) = error.provider_failure() {
            ProviderFailure {
                accounting,
                ..*failure
            }
        } else {
            let last_attempt_reason = last.map(|(reason, _)| reason);
            ProviderFailure {
                route: ProviderRoute::Unknown,
                reason: if matches!(error, LoopError::Cancelled) {
                    ProviderFailureReason::Cancelled
                } else {
                    stop.or(last_attempt_reason)
                        .unwrap_or(ProviderFailureReason::Protocol)
                },
                last_attempt_reason,
                upstream: last.map(|(_, upstream)| upstream).unwrap_or_default(),
                accounting,
            }
        };
        self.emit(ProviderRetryEvent::Stopped(failure));
    }

    /// Clears retry activity, if any was reported.
    pub(crate) fn succeeded(&self) {
        let clear = {
            let mut state = self.state();
            !std::mem::replace(&mut state.finalized, true) && state.published
        };
        if clear {
            self.emit(ProviderRetryEvent::Succeeded {
                route: ProviderRoute::Unknown,
                accounting: self.accounting(),
            });
        }
    }

    fn emit(&self, event: ProviderRetryEvent) {
        if let Some(observer) = &self.observer {
            observer.on_retry_event(event);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_waits_are_throttled_but_a_long_wait_is_always_published() {
        let delays = Arc::new(Mutex::new(Vec::new()));
        let captured = delays.clone();
        let tracker = RetryTracker::new(
            Some(Arc::new(move |event| {
                if let ProviderRetryEvent::Scheduled(progress) = event {
                    captured.lock().unwrap().push(progress.next_delay);
                }
            })),
            Instant::now(),
        );
        let long = Duration::from_secs(30);
        for delay in [Duration::ZERO, Duration::ZERO, long] {
            tracker.scheduled(delay);
        }
        assert_eq!(*delays.lock().unwrap(), [Duration::ZERO, long]);
        tracker.publish(
            ProviderFailureReason::Authentication,
            ProviderClassification::default(),
            Duration::ZERO,
        );
        assert_eq!(delays.lock().unwrap().len(), 3);
    }

    #[test]
    fn budget_expiry_overrides_an_earlier_exhausted_allowance() {
        let stopped = Arc::new(Mutex::new(None));
        let captured = stopped.clone();
        let tracker = RetryTracker::new(
            Some(Arc::new(move |event| {
                *captured.lock().unwrap() = Some(event);
            })),
            Instant::now(),
        );
        let upstream = ProviderClassification {
            http_status: Some(503),
            ..Default::default()
        };
        tracker.failed(ProviderFailureReason::HttpStatus, upstream);
        tracker.stop(ProviderFailureReason::RetryExhausted);
        tracker.failed_http(&HttpError::Timeout {
            operation: "logical request retry budget",
            timeout: Duration::ZERO,
        });
        tracker.stopped(&LoopError::Provider("private".into()));
        let event = *stopped.lock().unwrap();
        assert!(
            matches!(event, Some(ProviderRetryEvent::Stopped(failure))
                if failure.reason == ProviderFailureReason::RetryBudget
                    && failure.last_attempt_reason == Some(ProviderFailureReason::HttpStatus)
                    && failure.upstream == upstream),
            "{event:?}"
        );
    }
}
