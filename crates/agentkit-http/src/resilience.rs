use std::future::Future;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use futures_timer::Delay;
use futures_util::future::{Either, select};
use futures_util::{Stream, StreamExt};
use http::{HeaderMap, StatusCode};

use crate::{BodyStream, HttpError};

/// Retry and timeout policy shared by HTTP-backed adapters.
/// `retry_budget` is the primary wall-clock budget for a logical request.
/// `max_retries` is an optional safety cap in addition to the initial try; the
/// default leaves the wall-clock budget in control.
/// `retry_budget` bounds the complete logical request, including authentication,
/// attempts, response reads, stream reads, and backoff.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResilienceConfig {
    pub max_retries: usize,
    pub retry_budget: Duration,
    /// Optional hard cap on an attempt, including an active response stream.
    pub attempt_timeout: Option<Duration>,
    /// Maximum silence between reads, independent of model output progress.
    pub stream_idle_timeout: Option<Duration>,
    pub initial_backoff: Duration,
    pub max_backoff: Duration,
}

impl Default for ResilienceConfig {
    fn default() -> Self {
        Self {
            max_retries: usize::MAX,
            retry_budget: Duration::MAX,
            attempt_timeout: None,
            stream_idle_timeout: Some(Duration::from_secs(300)),
            initial_backoff: Duration::from_millis(200),
            max_backoff: Duration::from_secs(10),
        }
    }
}

impl ResilienceConfig {
    /// Retry upstream failures until cancellation. Only stream inactivity limits
    /// established streams by default. Set max_retries to limit send count.
    pub fn unbounded() -> Self {
        Self::default()
    }

    /// Whether the logical request has no wall-clock limit.
    pub fn is_unbounded(&self) -> bool {
        self.retry_budget == Duration::MAX
    }

    /// Start one shared budget before the first send. Unbounded requests only
    /// install operation-local timers, never a far-future deadline.
    pub fn logical_deadline(&self) -> Option<LogicalDeadline> {
        (!self.is_unbounded()).then(|| LogicalDeadline::new(self.retry_budget))
    }

    pub fn no_retries() -> Self {
        Self {
            max_retries: 0,
            ..Self::default()
        }
    }

    /// Computes capped exponential full-jitter backoff, honoring server hints.
    /// `retry_number` starts at zero for the first retry.
    pub fn retry_delay(&self, retry_number: usize, headers: Option<&HeaderMap>) -> Duration {
        // A zero or past hint carries no wait. Back off instead, so a failure that
        // never clears cannot be resent in a tight loop.
        if let Some(hint) = headers.and_then(retry_hint).filter(|hint| !hint.is_zero()) {
            // Server-directed waits are not exponential backoff. The logical
            // request deadline remains authoritative and bounds this delay.
            return hint.min(self.retry_budget);
        }
        let shift = retry_number.min(31) as u32;
        let cap = self
            .initial_backoff
            .saturating_mul(1_u32 << shift)
            .min(self.max_backoff);
        full_jitter(cap)
    }
}

/// HTTP statuses which are normally safe to retry when the adapter can replay.
pub fn is_retryable_status(status: StatusCode) -> bool {
    matches!(status.as_u16(), 408 | 425 | 429 | 500 | 502 | 503 | 504)
}

/// Whether a body-read failure can safely replay a successful response.
pub fn is_retryable_body_read(status: StatusCode, error: &HttpError) -> bool {
    status.is_success() && error.is_retryable_transport()
}

/// Parses Retry-After and common rate-limit reset headers into a delay.
pub fn retry_hint(headers: &HeaderMap) -> Option<Duration> {
    retry_after(headers).or_else(|| reset_hint(headers))
}

/// Parse only Retry-After, before applying provider-specific reset semantics.
pub fn retry_after(headers: &HeaderMap) -> Option<Duration> {
    if let Some(value) = headers
        .get("retry-after")
        .and_then(|value| value.to_str().ok())
    {
        if let Ok(seconds) = value.trim().parse::<f64>()
            && let Some(delay) = duration_from_seconds(seconds)
        {
            return Some(delay);
        }
        if let Ok(timestamp) = httpdate::parse_http_date(value) {
            return Some(
                timestamp
                    .duration_since(SystemTime::now())
                    .unwrap_or_default(),
            );
        }
    }
    None
}

fn reset_hint(headers: &HeaderMap) -> Option<Duration> {
    for name in [
        "ratelimit-reset",
        "x-ratelimit-reset",
        "x-rate-limit-reset",
        "x-ratelimit-reset-requests-day",
        "x-ratelimit-reset-tokens-minute",
    ] {
        if let Some(value) = header_number(headers, name) {
            if value.is_nan() {
                continue;
            }
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs_f64();
            let seconds = if value > now - 60.0 {
                value - now
            } else {
                value
            };
            if let Some(delay) = duration_from_seconds(seconds) {
                return Some(delay);
            }
        }
    }
    None
}

fn duration_from_seconds(seconds: f64) -> Option<Duration> {
    if !seconds.is_finite() || seconds < 0.0 {
        return None;
    }
    if seconds >= Duration::MAX.as_secs_f64() {
        return Some(Duration::MAX);
    }
    Duration::try_from_secs_f64(seconds).ok()
}

fn header_number(headers: &HeaderMap, name: &str) -> Option<f64> {
    headers
        .get(name)?
        .to_str()
        .ok()?
        .trim()
        .trim_end_matches('s')
        .parse()
        .ok()
}

fn full_jitter(cap: Duration) -> Duration {
    let cap_nanos = cap.as_nanos().min(u64::MAX as u128) as u64;
    Duration::from_nanos(fastrand::u64(..=cap_nanos))
}

/// Wall-clock deadline shared by all work for one logical HTTP request.
#[derive(Clone, Debug)]
pub struct LogicalDeadline {
    started_at: Instant,
    budget: Duration,
}

impl LogicalDeadline {
    pub fn new(budget: Duration) -> Self {
        Self {
            started_at: Instant::now(),
            budget,
        }
    }

    /// Remaining logical request budget, or the deadline error if exhausted.
    pub fn remaining(&self) -> Result<Duration, HttpError> {
        let elapsed = self.started_at.elapsed();
        if elapsed >= self.budget {
            Err(self.timeout_error())
        } else {
            Ok(self.budget - elapsed)
        }
    }

    fn timeout_error(&self) -> HttpError {
        HttpError::Timeout {
            operation: "logical request retry budget",
            timeout: self.budget,
        }
    }
}

/// Runs an HTTP operation within its own timeout and the logical request deadline.
pub async fn run_bounded<F, T>(
    future: F,
    operation_timeout: Option<Duration>,
    deadline: Option<&LogicalDeadline>,
    operation: &'static str,
) -> Result<T, HttpError>
where
    F: Future<Output = Result<T, HttpError>>,
{
    let remaining = deadline
        .filter(|d| d.budget != Duration::MAX)
        .map(LogicalDeadline::remaining)
        .transpose()?;
    let timeout = match (operation_timeout, remaining) {
        (Some(operation), Some(remaining)) => operation.min(remaining),
        (Some(operation), None) => operation,
        (None, Some(remaining)) => remaining,
        (None, None) => return future.await,
    };
    let budget_limited = remaining
        .is_some_and(|remaining| operation_timeout.is_none_or(|operation| remaining <= operation));

    futures_util::pin_mut!(future);
    let timeout_wait = sleep(timeout);
    futures_util::pin_mut!(timeout_wait);
    match select(future, timeout_wait).await {
        Either::Left((result, _)) => result,
        Either::Right((_, _)) if budget_limited => Err(deadline
            .expect("budget-limited timeout has deadline")
            .timeout_error()),
        Either::Right((_, _)) => Err(HttpError::Timeout { operation, timeout }),
    }
}

/// Sleeps without tying the HTTP abstraction to a particular async runtime.
/// Dropping the returned future cancels the timer registration.
pub async fn sleep(duration: Duration) {
    // Segment long server-directed waits: constructing Instant + duration can
    // overflow. Each segment is still cancellable by dropping this future.
    const SEGMENT: Duration = Duration::from_secs(24 * 60 * 60);
    let mut remaining = duration;
    while remaining > SEGMENT {
        Delay::new(SEGMENT).await;
        remaining -= SEGMENT;
    }
    Delay::new(remaining).await;
}

#[derive(Default)]
struct ForwardWaker {
    target: std::sync::Mutex<Option<std::task::Waker>>,
}

impl ForwardWaker {
    fn set(&self, waker: &std::task::Waker) {
        {
            let guard = self.target.lock().unwrap_or_else(|e| e.into_inner());
            if guard
                .as_ref()
                .is_some_and(|existing| existing.will_wake(waker))
            {
                return;
            }
        }
        let cloned = waker.clone();
        let old = {
            let mut guard = self.target.lock().unwrap_or_else(|e| e.into_inner());
            guard.replace(cloned)
        };
        drop(old);
    }

    fn clear(&self) {
        let old = {
            let mut guard = self.target.lock().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };
        drop(old);
    }
}

impl std::task::Wake for ForwardWaker {
    fn wake(self: std::sync::Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &std::sync::Arc<Self>) {
        let waker = {
            let mut guard = self.target.lock().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

struct DetachWakerOnDrop(Option<std::sync::Arc<ForwardWaker>>);

impl Drop for DetachWakerOnDrop {
    fn drop(&mut self) {
        if let Some(forward) = self.0.take() {
            forward.clear();
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ChunkPollKey {
    body_ptr: usize,
    idle_timeout: Option<Duration>,
    deadline: Option<(Instant, Duration)>,
}

impl ChunkPollKey {
    fn new(
        body: &BodyStream,
        idle_timeout: Option<Duration>,
        deadline: Option<&LogicalDeadline>,
    ) -> Self {
        let body_ptr = std::ptr::from_ref(body.as_ref().get_ref()) as *const () as usize;
        Self {
            body_ptr,
            idle_timeout,
            deadline: deadline.map(|d| (d.started_at, d.budget)),
        }
    }
}

struct IdlePollState {
    timeout: Duration,
    target: Option<Instant>,
    overflow: Duration,
    error_operation: &'static str,
    error_timeout: Duration,
}

impl IdlePollState {
    fn prepare(
        idle_timeout: Option<Duration>,
        deadline: Option<&LogicalDeadline>,
        timeout_operation: &'static str,
    ) -> Result<Option<Self>, HttpError> {
        const MAX_SEGMENT: Duration = Duration::from_secs(24 * 60 * 60);
        let remaining = deadline
            .filter(|d| d.budget != Duration::MAX)
            .map(LogicalDeadline::remaining)
            .transpose()?;
        let timeout = match (idle_timeout, remaining) {
            (Some(idle), Some(remaining)) => idle.min(remaining),
            (Some(idle), None) => idle,
            (None, Some(remaining)) => remaining,
            (None, None) => return Ok(None),
        };
        let budget_limited =
            remaining.is_some_and(|remaining| idle_timeout.is_none_or(|idle| remaining <= idle));
        let (error_operation, error_timeout) = if budget_limited {
            let budget = deadline
                .expect("budget-limited timeout has deadline")
                .budget;
            ("logical request retry budget", budget)
        } else {
            (timeout_operation, timeout)
        };
        let seg = timeout.min(MAX_SEGMENT);
        let overflow = timeout.saturating_sub(seg);
        Ok(Some(Self {
            timeout,
            target: None,
            overflow,
            error_operation,
            error_timeout,
        }))
    }

    fn timeout_error(&self) -> HttpError {
        HttpError::Timeout {
            operation: self.error_operation,
            timeout: self.error_timeout,
        }
    }
}

/// Reusable idle-timeout timer for streaming reads.
///
/// Avoids allocating, registering, and dropping a fresh timer wheel entry on
/// every streaming chunk by lazily resetting a single underlying [`Delay`]
/// only when it actually fires before the updated idle deadline or when a
/// caller tightens the timeout.
#[derive(Default)]
pub struct StreamIdleTimer {
    ready_reads: u8,
    delay: Option<(Instant, Delay)>,
    waker: Option<(std::sync::Arc<ForwardWaker>, std::task::Waker)>,
    pending_chunk: Option<(ChunkPollKey, IdlePollState)>,
}

impl Drop for StreamIdleTimer {
    fn drop(&mut self) {
        if let Some((forward, _)) = &self.waker {
            forward.clear();
        }
    }
}

impl std::fmt::Debug for StreamIdleTimer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamIdleTimer")
            .field("armed", &self.delay.is_some())
            .finish()
    }
}

impl StreamIdleTimer {
    /// Creates an unarmed idle timer ready for reuse across stream chunks.
    pub fn new() -> Self {
        Self::default()
    }

    /// Reads the next chunk from `body`, enforcing `idle_timeout` and
    /// `deadline` while reusing the underlying timer registration across calls.
    pub fn next_chunk<'a>(
        &'a mut self,
        body: &'a mut BodyStream,
        idle_timeout: Option<Duration>,
        deadline: Option<&'a LogicalDeadline>,
    ) -> impl Future<Output = Result<Option<Bytes>, HttpError>> + 'a {
        NextChunkFuture {
            timer: self,
            body,
            idle_timeout,
            deadline,
        }
    }

    /// Clears any in-flight [`poll_next_chunk`](Self::poll_next_chunk) state
    /// and detaches the forwarding waker.
    ///
    /// Call this if you abandon a `Poll::Pending` call to
    /// [`poll_next_chunk`](Self::poll_next_chunk) and plan to reuse the timer
    /// for another read with the same stream and timeout arguments.
    pub fn reset_pending(&mut self) {
        if self.pending_chunk.take().is_some()
            && let Some((forward, _)) = &self.waker
        {
            forward.clear();
        }
    }

    // Always-ready streams (including comment-only SSE) must return control
    // to the executor so cancellation can run even without a timer firing.
    fn yield_to_executor(&mut self, cx: &mut std::task::Context<'_>) -> bool {
        if self.ready_reads == 64 {
            self.ready_reads = 0;
            cx.waker().wake_by_ref();
            return true;
        }
        false
    }

    /// Polls the next chunk from `body` in place, enforcing `idle_timeout` and
    /// `deadline` while reusing the underlying timer registration across polls.
    pub fn poll_next_chunk(
        &mut self,
        cx: &mut std::task::Context<'_>,
        body: &mut BodyStream,
        idle_timeout: Option<Duration>,
        deadline: Option<&LogicalDeadline>,
    ) -> std::task::Poll<Result<Option<Bytes>, HttpError>> {
        if self.yield_to_executor(cx) {
            return std::task::Poll::Pending;
        }
        let key = ChunkPollKey::new(body, idle_timeout, deadline);
        if self
            .pending_chunk
            .as_ref()
            .is_some_and(|(saved_key, _)| *saved_key != key)
        {
            self.reset_pending();
        }
        let prepared = if self.pending_chunk.is_none() {
            match IdlePollState::prepare(idle_timeout, deadline, "response stream idle") {
                Ok(state) => state,
                Err(err) => return std::task::Poll::Ready(Err(err)),
            }
        } else {
            None
        };
        if let std::task::Poll::Ready(item) = Stream::poll_next(std::pin::Pin::new(body), cx) {
            self.reset_pending();
            self.ready_reads += 1;
            return std::task::Poll::Ready(item.transpose());
        }
        self.ready_reads = 0;
        let mut state = match self.pending_chunk.take() {
            Some((_, state)) => state,
            None => match prepared {
                Some(state) => state,
                None => return std::task::Poll::Pending,
            },
        };
        if state.timeout.is_zero() {
            if let Some((forward, _)) = &self.waker {
                forward.clear();
            }
            return std::task::Poll::Ready(Err(state.timeout_error()));
        }
        let mut dummy = DetachWakerOnDrop(None);
        let expired = self.poll_timer_expired(cx, &mut state, &mut dummy, false);
        if expired {
            if let Some((forward, _)) = &self.waker {
                forward.clear();
            }
            return std::task::Poll::Ready(Err(state.timeout_error()));
        }
        self.pending_chunk = Some((key, state));
        std::task::Poll::Pending
    }

    fn poll_timer_expired(
        &mut self,
        cx: &mut std::task::Context<'_>,
        state: &mut IdlePollState,
        detach_guard: &mut DetachWakerOnDrop,
        arm_detach_guard: bool,
    ) -> bool {
        const MAX_SEGMENT: Duration = Duration::from_secs(24 * 60 * 60);
        let (forward, proxy_waker) = self.waker.get_or_insert_with(|| {
            let forward = std::sync::Arc::new(ForwardWaker::default());
            let proxy = std::task::Waker::from(std::sync::Arc::clone(&forward));
            (forward, proxy)
        });
        if arm_detach_guard && detach_guard.0.is_none() {
            detach_guard.0 = Some(std::sync::Arc::clone(forward));
        }
        forward.set(cx.waker());
        let mut proxy_cx = std::task::Context::from_waker(proxy_waker);

        let mut target = *state.target.get_or_insert_with(|| {
            let seg = state.timeout.min(MAX_SEGMENT);
            let now = Instant::now();
            now.checked_add(seg).unwrap_or(now)
        });

        loop {
            match &mut self.delay {
                Some((existing_target, delay)) => {
                    if target < *existing_target {
                        let now = Instant::now();
                        delay.reset(target.saturating_duration_since(now));
                        *existing_target = target;
                    }
                }
                None => {
                    let now = Instant::now();
                    let wait = target.saturating_duration_since(now);
                    self.delay = Some((target, Delay::new(wait)));
                }
            }

            let (existing_target, delay) = self.delay.as_mut().expect("delay armed above");
            match std::pin::Pin::new(&mut *delay).poll(&mut proxy_cx) {
                std::task::Poll::Pending => return false,
                std::task::Poll::Ready(()) => {
                    let now = Instant::now();
                    if now >= target {
                        if state.overflow > Duration::ZERO {
                            let next_seg = state.overflow.min(MAX_SEGMENT);
                            state.overflow = state.overflow.saturating_sub(next_seg);
                            target = now.checked_add(next_seg).unwrap_or(now);
                            state.target = Some(target);
                            delay.reset(next_seg);
                            *existing_target = target;
                            continue;
                        }
                        self.delay = None;
                        return true;
                    }
                    let rem = target.saturating_duration_since(now);
                    delay.reset(rem);
                    *existing_target = target;
                }
            }
        }
    }

    /// Awaits `operation`, enforcing `idle_timeout` and `deadline` while
    /// reusing the underlying timer registration across calls.
    ///
    /// When both `operation` and the timeout are ready on the same poll,
    /// `operation` takes precedence.
    pub async fn run_bounded<T, F>(
        &mut self,
        operation: F,
        idle_timeout: Option<Duration>,
        deadline: Option<&LogicalDeadline>,
        timeout_operation: &'static str,
    ) -> Result<T, HttpError>
    where
        F: Future<Output = Result<T, HttpError>>,
    {
        self.run_bounded_inner(operation, idle_timeout, deadline, timeout_operation, false)
            .await
    }

    /// Like [`run_bounded`](Self::run_bounded), but gives the timeout
    /// precedence if both the timer and `operation` are ready on the same poll.
    pub async fn run_bounded_timer_first<T, F>(
        &mut self,
        operation: F,
        idle_timeout: Option<Duration>,
        deadline: Option<&LogicalDeadline>,
        timeout_operation: &'static str,
    ) -> Result<T, HttpError>
    where
        F: Future<Output = Result<T, HttpError>>,
    {
        self.run_bounded_inner(operation, idle_timeout, deadline, timeout_operation, true)
            .await
    }

    async fn run_bounded_inner<T, F>(
        &mut self,
        operation: F,
        idle_timeout: Option<Duration>,
        deadline: Option<&LogicalDeadline>,
        timeout_operation: &'static str,
        timer_first: bool,
    ) -> Result<T, HttpError>
    where
        F: Future<Output = Result<T, HttpError>>,
    {
        self.reset_pending();
        let mut call_state = IdlePollState::prepare(idle_timeout, deadline, timeout_operation)?;

        futures_util::pin_mut!(operation);
        let mut detach_guard = DetachWakerOnDrop(None);

        let result = futures_util::future::poll_fn(|cx| {
            if self.yield_to_executor(cx) {
                return std::task::Poll::Pending;
            }
            if !timer_first && let std::task::Poll::Ready(result) = operation.as_mut().poll(cx) {
                return std::task::Poll::Ready(result);
            }

            let Some(state) = call_state.as_mut() else {
                return if timer_first {
                    operation.as_mut().poll(cx)
                } else {
                    std::task::Poll::Pending
                };
            };

            if state.timeout.is_zero() {
                return std::task::Poll::Ready(Err(state.timeout_error()));
            }

            if self.poll_timer_expired(cx, state, &mut detach_guard, true) {
                return std::task::Poll::Ready(Err(state.timeout_error()));
            }

            if timer_first && let std::task::Poll::Ready(result) = operation.as_mut().poll(cx) {
                return std::task::Poll::Ready(result);
            }

            std::task::Poll::Pending
        })
        .await;
        self.ready_reads += 1;
        result
    }
}

struct NextChunkFuture<'a> {
    timer: &'a mut StreamIdleTimer,
    body: &'a mut BodyStream,
    idle_timeout: Option<Duration>,
    deadline: Option<&'a LogicalDeadline>,
}

impl Future for NextChunkFuture<'_> {
    type Output = Result<Option<Bytes>, HttpError>;

    fn poll(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let this = self.get_mut();
        this.timer
            .poll_next_chunk(cx, this.body, this.idle_timeout, this.deadline)
    }
}

impl Drop for NextChunkFuture<'_> {
    fn drop(&mut self) {
        self.timer.reset_pending();
    }
}

/// Reads one body chunk and fails if the stream stays idle for `timeout`.
/// Dropping this future cancels the body poll and the caller's wait.
pub async fn next_body_chunk(
    body: &mut BodyStream,
    timeout: Option<Duration>,
) -> Result<Option<Bytes>, HttpError> {
    next_body_chunk_bounded(body, timeout, None).await
}

/// Reads one body chunk using a single timer for the idle and logical deadlines.
pub async fn next_body_chunk_bounded(
    body: &mut BodyStream,
    idle_timeout: Option<Duration>,
    deadline: Option<&LogicalDeadline>,
) -> Result<Option<Bytes>, HttpError> {
    let remaining = deadline
        .filter(|d| d.budget != Duration::MAX)
        .map(LogicalDeadline::remaining)
        .transpose()?;
    let timeout = match (idle_timeout, remaining) {
        (Some(idle), Some(remaining)) => idle.min(remaining),
        (Some(idle), None) => idle,
        (None, Some(remaining)) => remaining,
        (None, None) => return body.next().await.transpose(),
    };
    let budget_limited =
        remaining.is_some_and(|remaining| idle_timeout.is_none_or(|idle| remaining <= idle));

    let next = body.next();
    futures_util::pin_mut!(next);
    let timeout_wait = sleep(timeout);
    futures_util::pin_mut!(timeout_wait);
    match select(next, timeout_wait).await {
        Either::Left((chunk, _)) => chunk.transpose(),
        Either::Right((_, _)) if budget_limited => Err(deadline
            .expect("budget-limited timeout has deadline")
            .timeout_error()),
        Either::Right((_, _)) => Err(HttpError::Timeout {
            operation: "response stream idle",
            timeout,
        }),
    }
}

/// Byte-count hook for detecting a body shorter than Content-Length.
#[derive(Clone, Debug, Default)]
pub struct TruncatedStreamDetector {
    expected: Option<u64>,
    received: u64,
}

impl TruncatedStreamDetector {
    pub fn from_headers(headers: &HeaderMap) -> Self {
        let expected = headers
            .get(http::header::CONTENT_LENGTH)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse().ok());
        Self {
            expected,
            received: 0,
        }
    }
    pub fn observe(&mut self, bytes: &Bytes) {
        self.received = self.received.saturating_add(bytes.len() as u64);
    }
    pub fn finish(&self) -> Result<(), HttpError> {
        if self
            .expected
            .is_some_and(|expected| self.received < expected)
        {
            return Err(HttpError::TruncatedBody {
                expected: self.expected.unwrap_or_default(),
                received: self.received,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn ready_heartbeats_yield_to_cancellation() {
        for websocket in [false, true] {
            let mut timer = StreamIdleTimer::new();
            let mut body: BodyStream = Box::pin(futures_util::stream::repeat_with(|| {
                Ok(Bytes::from_static(b": ping\n\n"))
            }));
            let consume = async {
                for _ in 0..4096 {
                    if websocket {
                        timer
                            .run_bounded_timer_first(async { Ok(()) }, None, None, "heartbeat")
                            .await
                            .unwrap();
                    } else {
                        timer.next_chunk(&mut body, None, None).await.unwrap();
                    }
                }
            };
            tokio::select! {
                biased;
                _ = consume => panic!("always-ready stream monopolized the executor"),
                _ = tokio::task::yield_now() => {}
            }
        }
    }

    #[tokio::test]
    async fn unbounded_budget_preserves_attempt_limits_without_a_deadline_timer() {
        let policy = ResilienceConfig::unbounded();
        assert!(policy.logical_deadline().is_none());
        assert_eq!(policy.max_retries, usize::MAX);
        let deadline = LogicalDeadline::new(policy.retry_budget);
        let result = run_bounded(async { Ok(42) }, None, Some(&deadline), "request").await;
        assert_eq!(result.unwrap(), 42);
        let timeout = run_bounded(
            std::future::pending::<Result<(), HttpError>>(),
            Some(Duration::ZERO),
            Some(&deadline),
            "request",
        )
        .await;
        assert!(matches!(
            timeout,
            Err(HttpError::Timeout {
                operation: "request",
                ..
            })
        ));
        let mut headers = HeaderMap::new();
        headers.insert("retry-after", "172800".parse().unwrap());
        assert_eq!(
            policy.retry_delay(0, Some(&headers)),
            Duration::from_secs(172800)
        );
        assert_eq!(
            ResilienceConfig {
                retry_budget: Duration::from_secs(60),
                ..Default::default()
            }
            .retry_delay(0, Some(&headers)),
            Duration::from_secs(60)
        );
        headers.insert("retry-after", "1e40".parse().unwrap());
        let delay = policy.retry_delay(0, Some(&headers));
        assert_eq!(delay, Duration::MAX);
        assert!(futures_util::FutureExt::now_or_never(sleep(delay)).is_none());
        assert!(ResilienceConfig::default().logical_deadline().is_none());
    }

    #[test]
    fn unbounded_inference_limits_silence_not_stream_lifetime() {
        let policy = ResilienceConfig::unbounded();
        assert!(policy.logical_deadline().is_none());
        assert_eq!(policy.attempt_timeout, None);
        assert_eq!(policy.stream_idle_timeout, Some(Duration::from_secs(300)));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stream_idle_timer_reuses_delay_resets_lazily_and_times_out() {
        let mut timer = StreamIdleTimer::new();

        // First call arms the delay for 80ms and finishes after 40ms.
        let ok = timer
            .run_bounded(
                async {
                    Delay::new(Duration::from_millis(40)).await;
                    Ok::<_, HttpError>(1usize)
                },
                Some(Duration::from_millis(80)),
                None,
                "idle",
            )
            .await
            .unwrap();
        assert_eq!(ok, 1);
        assert!(timer.delay.is_some());

        // Second call finishes in 60ms (> remaining 40ms of original 80ms arm,
        // but < its own 80ms timeout), exercising the lazy reset path.
        let ok = timer
            .run_bounded(
                async {
                    Delay::new(Duration::from_millis(60)).await;
                    Ok::<_, HttpError>(2usize)
                },
                Some(Duration::from_millis(80)),
                None,
                "idle",
            )
            .await
            .unwrap();
        assert_eq!(ok, 2);

        // Tightening the timeout on a pending future fires promptly.
        let err = timer
            .run_bounded(
                std::future::pending::<Result<(), HttpError>>(),
                Some(Duration::from_millis(20)),
                None,
                "idle",
            )
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            HttpError::Timeout {
                operation: "idle",
                ..
            }
        ));
        assert!(timer.delay.is_none());

        // Zero timeout times out immediately on a pending future.
        let err = timer
            .run_bounded(
                std::future::pending::<Result<(), HttpError>>(),
                Some(Duration::ZERO),
                None,
                "idle",
            )
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            HttpError::Timeout {
                operation: "idle",
                ..
            }
        ));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stream_idle_timer_detaches_waker_on_completion_and_drop() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::task::{Context, Poll, Wake, Waker};

        struct CountingWaker(AtomicUsize);
        impl Wake for CountingWaker {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
            fn wake_by_ref(self: &Arc<Self>) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        for complete in [true, false] {
            let mut timer = StreamIdleTimer::new();
            let ready = Arc::new(AtomicBool::new(false));
            let ready_clone = Arc::clone(&ready);
            let counter = Arc::new(CountingWaker(AtomicUsize::new(0)));
            let waker = Waker::from(Arc::clone(&counter));
            let mut cx = Context::from_waker(&waker);

            {
                let mut fut = Box::pin(timer.run_bounded(
                    futures_util::future::poll_fn(move |_| {
                        if ready_clone.load(Ordering::SeqCst) {
                            Poll::Ready(Ok::<_, HttpError>(7usize))
                        } else {
                            Poll::Pending
                        }
                    }),
                    Some(Duration::from_millis(30)),
                    None,
                    "idle",
                ));
                assert!(fut.as_mut().poll(&mut cx).is_pending());
                if complete {
                    ready.store(true, Ordering::SeqCst);
                    assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Ready(Ok(7))));
                }
            }

            Delay::new(Duration::from_millis(60)).await;
            assert_eq!(counter.0.load(Ordering::SeqCst), 0);
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stream_idle_timer_timer_first_prefers_timeout_over_late_ready_value() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::task::{Context, Poll, Wake, Waker};

        struct NoopWaker;
        impl Wake for NoopWaker {
            fn wake(self: Arc<Self>) {}
        }

        let mut timer = StreamIdleTimer::new();
        let ready = Arc::new(AtomicBool::new(false));
        let ready_clone = Arc::clone(&ready);
        let waker = Waker::from(Arc::new(NoopWaker));
        let mut cx = Context::from_waker(&waker);

        let mut fut = Box::pin(timer.run_bounded_timer_first(
            futures_util::future::poll_fn(move |_| {
                if ready_clone.load(Ordering::SeqCst) {
                    Poll::Ready(Ok::<_, HttpError>(99usize))
                } else {
                    Poll::Pending
                }
            }),
            Some(Duration::from_millis(20)),
            None,
            "ws idle",
        ));

        assert!(fut.as_mut().poll(&mut cx).is_pending());
        Delay::new(Duration::from_millis(45)).await;
        ready.store(true, Ordering::SeqCst);
        let result = fut.await;
        assert!(matches!(
            result,
            Err(HttpError::Timeout {
                operation: "ws idle",
                ..
            })
        ));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stream_idle_timer_poll_next_chunk_times_out_and_detaches_on_drop() {
        use std::sync::Arc;
        use std::task::{Context, Wake, Waker};

        struct NoopWaker;
        impl Wake for NoopWaker {
            fn wake(self: Arc<Self>) {}
        }

        // Dropping a timer that returned Pending must detach its forwarding waker.
        let waker = Waker::from(Arc::new(NoopWaker));
        let mut cx = Context::from_waker(&waker);
        let forward = {
            let mut timer = StreamIdleTimer::new();
            let mut stalled: BodyStream = Box::pin(futures_util::stream::pending());
            assert!(
                timer
                    .poll_next_chunk(&mut cx, &mut stalled, Some(Duration::from_secs(60)), None)
                    .is_pending()
            );
            let forward = Arc::clone(&timer.waker.as_ref().expect("waker armed").0);
            assert!(forward.target.lock().unwrap().is_some());
            forward
        };
        assert!(forward.target.lock().unwrap().is_none());

        // Switching from a pending poll_next_chunk to run_bounded detaches the waker.
        {
            let mut timer = StreamIdleTimer::new();
            let mut stalled: BodyStream = Box::pin(futures_util::stream::pending());
            assert!(
                timer
                    .poll_next_chunk(&mut cx, &mut stalled, Some(Duration::from_secs(60)), None)
                    .is_pending()
            );
            let forward = Arc::clone(&timer.waker.as_ref().expect("waker armed").0);
            assert!(forward.target.lock().unwrap().is_some());
            let value = timer
                .run_bounded(async { Ok::<_, HttpError>(7u8) }, None, None, "op")
                .await
                .unwrap();
            assert_eq!(value, 7);
            assert!(forward.target.lock().unwrap().is_none());
        }

        // Idle timeout fires via poll_next_chunk.
        let mut timer = StreamIdleTimer::new();
        let mut stalled: BodyStream = Box::pin(futures_util::stream::pending());
        let res = futures_util::future::poll_fn(|cx| {
            timer.poll_next_chunk(cx, &mut stalled, Some(Duration::from_millis(20)), None)
        })
        .await;
        assert!(matches!(
            res,
            Err(HttpError::Timeout {
                operation: "response stream idle",
                ..
            })
        ));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stream_idle_timer_cancelled_poll_does_not_leak_deadline_into_next_read() {
        use std::sync::Arc;
        use std::task::{Context, Wake, Waker};

        struct NoopWaker;
        impl Wake for NoopWaker {
            fn wake(self: Arc<Self>) {}
        }

        let mut timer = StreamIdleTimer::new();
        let mut stalled: BodyStream = Box::pin(futures_util::stream::pending());
        let deadline = LogicalDeadline::new(Duration::from_millis(20));
        {
            let mut first = Box::pin(futures_util::future::poll_fn(|cx| {
                timer.poll_next_chunk(cx, &mut stalled, None, Some(&deadline))
            }));
            assert!(futures_util::poll!(&mut first).is_pending());
        }
        Delay::new(Duration::from_millis(40)).await;

        let waker = Waker::from(Arc::new(NoopWaker));
        let mut cx = Context::from_waker(&waker);
        let mut another_stalled: BodyStream = Box::pin(futures_util::stream::pending());
        assert!(
            timer
                .poll_next_chunk(&mut cx, &mut another_stalled, None, None)
                .is_pending()
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stream_idle_timer_chooses_limiting_timeout_before_first_poll() {
        struct SlowFirstPollStream {
            polled: bool,
            delay: Duration,
        }

        impl Stream for SlowFirstPollStream {
            type Item = Result<Bytes, HttpError>;

            fn poll_next(
                mut self: std::pin::Pin<&mut Self>,
                _cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<Option<Self::Item>> {
                if !self.polled {
                    self.polled = true;
                    std::thread::sleep(self.delay);
                }
                std::task::Poll::Pending
            }
        }

        let mut timer = StreamIdleTimer::new();
        let mut body: BodyStream = Box::pin(SlowFirstPollStream {
            polled: false,
            delay: Duration::from_millis(40),
        });
        let deadline = LogicalDeadline::new(Duration::from_millis(130));
        let result = timer
            .next_chunk(&mut body, Some(Duration::from_millis(100)), Some(&deadline))
            .await;
        assert!(matches!(
            result,
            Err(HttpError::Timeout {
                operation: "response stream idle",
                ..
            })
        ));

        struct SlowFirstPollFuture {
            polled: bool,
            delay: Duration,
        }

        impl Future for SlowFirstPollFuture {
            type Output = Result<(), HttpError>;

            fn poll(
                mut self: std::pin::Pin<&mut Self>,
                _cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<Self::Output> {
                if !self.polled {
                    self.polled = true;
                    std::thread::sleep(self.delay);
                }
                std::task::Poll::Pending
            }
        }

        let deadline = LogicalDeadline::new(Duration::from_millis(130));
        let result = timer
            .run_bounded(
                SlowFirstPollFuture {
                    polled: false,
                    delay: Duration::from_millis(40),
                },
                Some(Duration::from_millis(100)),
                Some(&deadline),
                "op idle",
            )
            .await;
        assert!(matches!(
            result,
            Err(HttpError::Timeout {
                operation: "op idle",
                ..
            })
        ));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn stream_idle_timer_starts_idle_window_after_first_pending_poll() {
        struct SlowFirstPollThenChunkStream {
            first_poll_delay: Duration,
            chunk_delay: Option<Delay>,
            polled: bool,
        }

        impl Stream for SlowFirstPollThenChunkStream {
            type Item = Result<Bytes, HttpError>;

            fn poll_next(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<Option<Self::Item>> {
                if !self.polled {
                    self.polled = true;
                    std::thread::sleep(self.first_poll_delay);
                    self.chunk_delay = Some(Delay::new(Duration::from_millis(70)));
                }
                if let Some(delay) = self.chunk_delay.as_mut() {
                    match std::pin::Pin::new(delay).poll(cx) {
                        std::task::Poll::Pending => return std::task::Poll::Pending,
                        std::task::Poll::Ready(()) => {
                            self.chunk_delay = None;
                            return std::task::Poll::Ready(Some(Ok(Bytes::from_static(b"ok"))));
                        }
                    }
                }
                std::task::Poll::Ready(None)
            }
        }

        let mut timer = StreamIdleTimer::new();
        let mut body: BodyStream = Box::pin(SlowFirstPollThenChunkStream {
            first_poll_delay: Duration::from_millis(60),
            chunk_delay: None,
            polled: false,
        });
        let chunk = timer
            .next_chunk(&mut body, Some(Duration::from_millis(120)), None)
            .await
            .expect("chunk arriving 70ms after first pending poll must not idle-timeout");
        assert_eq!(chunk, Some(Bytes::from_static(b"ok")));
    }
}
