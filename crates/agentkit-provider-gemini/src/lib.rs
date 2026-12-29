//! Google Gemini API adapter for the agentkit agent loop.
//!
//! This crate implements the agentkit [`ModelAdapter`] directly against
//! Google's Gemini REST API (`generateContent` / `streamGenerateContent?alt=sse`),
//! supporting both the Gemini Developer API and Google Cloud Vertex AI.
//!
//! Streaming is enabled by default. Call [`GeminiConfig::with_streaming`]
//! with `false` to use the buffered JSON response path.
//!
//! # Quick start
//!
//! ```rust,ignore
//! use agentkit_http::ResilienceConfig;
//! use agentkit_loop::{Agent, SessionConfig};
//! use agentkit_provider_gemini::{GeminiAdapter, GeminiConfig};
//!
//! #[tokio::main]
//! async fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let config = GeminiConfig::from_env()?
//!         .with_resilience(ResilienceConfig::default());
//!     let adapter = GeminiAdapter::new(config)?;
//!     let agent = Agent::builder().model(adapter).build()?;
//!     let _driver = agent.start(SessionConfig::new("demo")).await?;
//!     Ok(())
//! }
//! ```

mod config;
mod error;
mod media;
mod request;
mod response;
mod retry;
mod sse;
mod stream;
mod usage;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use agentkit_core::TurnCancellation;
use agentkit_http::{
    Authentication, AuthenticationAttempt, AuthenticationProvider, BodyStream, Bytes, Http,
    HttpError, HttpRejection, HttpResponse, LogicalDeadline, ResilienceConfig, RetryCause,
    StatusCode, StreamIdleTimer, TruncatedStreamDetector, is_retryable_body_read,
    is_retryable_status, retry_hint, run_bounded, sleep as resilience_sleep,
};
use agentkit_loop::{
    LoopError, ModelAdapter, ModelSession, ModelTurn, ModelTurnEvent, ProviderFailureReason,
    RetryObserver, SessionConfig, TurnRequest, UpstreamErrorKind,
};
#[cfg(test)]
use async_trait::async_trait;
use futures_util::StreamExt;
use futures_util::future::{BoxFuture, Either, select};

use crate::retry::{
    RetryTracker, classify_http_body, context_length_error, gemini_retry_hint, local_error,
    provider_error,
};
use crate::stream::{EventTranslator, SseDecoder};

pub use crate::config::{
    DEFAULT_BASE_URL, GeminiApiKey, GeminiAuthToken, GeminiConfig, GeminiLimits, GeminiServerTool,
    OutputFormat, SafetySetting, ThinkingConfig, ThinkingLevel, ToolChoice,
};
pub use crate::error::GeminiError;

const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

/// Model adapter connecting the agentkit agent loop to Google's Gemini API.
#[derive(Clone)]
pub struct GeminiAdapter {
    client: Http,
    config: Arc<GeminiConfig>,
}

impl GeminiAdapter {
    /// Creates a new adapter from the given configuration with a default reqwest HTTP client.
    ///
    /// Redirects are disabled on the adapter-owned client so `x-goog-api-key`
    /// authentication headers cannot be forwarded across origins.
    pub fn new(config: GeminiConfig) -> Result<Self, GeminiError> {
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map(Http::new)
            .map_err(|error| GeminiError::HttpClient(HttpError::request(error)))?;
        Ok(Self::with_client(config, client))
    }

    /// Creates a new adapter using a pre-configured [`Http`] client.
    ///
    /// Callers supplying a custom client should disable redirects or restrict
    /// them to the same origin so `x-goog-api-key` headers cannot leak across
    /// origins.
    pub fn with_client(config: GeminiConfig, client: Http) -> Self {
        Self {
            client,
            config: Arc::new(config),
        }
    }

    /// Overrides the configured `x-goog-api-key` or bearer-token authentication.
    pub fn with_authentication(mut self, authentication: impl Into<Authentication>) -> Self {
        Arc::make_mut(&mut self.config).authentication = authentication.into();
        self
    }

    /// Overrides authentication with a custom refresh-capable provider.
    pub fn with_authentication_provider<P: AuthenticationProvider>(self, provider: P) -> Self {
        self.with_authentication(Authentication::new(provider))
    }

    /// Enables request and pre-visible-output stream retries and timeouts.
    pub fn with_resilience(mut self, resilience: ResilienceConfig) -> Self {
        Arc::make_mut(&mut self.config).resilience = Some(resilience);
        self
    }
}

/// An active session with the Gemini API.
pub struct GeminiSession {
    client: Http,
    config: Arc<GeminiConfig>,
    authentication: Authentication,
    resilience: Option<ResilienceConfig>,
    retry_observer: Option<Arc<dyn RetryObserver>>,
    retry_after: Option<Duration>,
    can_supersede: bool,
    wire_cache: request::WireFragmentCache,
}

/// A turn in progress against the Gemini API.
pub struct GeminiTurn {
    inner: TurnInner,
    tracker: Arc<Mutex<RetryTracker>>,
}

enum TurnInner {
    Buffered { events: VecDeque<ModelTurnEvent> },
    Streaming(Box<StreamingState>),
}

type PendingReplay = BoxFuture<'static, Result<(BodyStream, TruncatedStreamDetector), LoopError>>;

struct StreamingState {
    body: BodyStream,
    decoder: SseDecoder,
    translator: EventTranslator,
    pending: VecDeque<ModelTurnEvent>,
    eof: bool,
    visible_output: bool,
    can_supersede: bool,
    idle_timeout: Option<Duration>,
    idle_timer: StreamIdleTimer,
    deadline: Option<LogicalDeadline>,
    integrity: TruncatedStreamDetector,
    replay: Option<ReplayRequest>,
    pending_replay: Option<PendingReplay>,
    attempt_bytes: usize,
    wire_bytes: Arc<AtomicUsize>,
    limits: GeminiLimits,
    tracker: Arc<Mutex<RetryTracker>>,
}

impl StreamingState {
    /// Whether an upstream failure in the stream may be retried, whatever its
    /// classification. Never repeats a completed response or a context overflow.
    fn may_retry(&self, error: &LoopError) -> bool {
        self.replay
            .as_ref()
            .is_some_and(|request| request.client.retries_upstream_failures())
            && !self.translator.is_done()
            && !self.translator.saw_terminal_signal()
            && !error.is_context_length_exceeded()
    }
}

#[derive(Clone)]
struct ReplayRequest {
    started: Instant,
    client: Http,
    config: Arc<GeminiConfig>,
    endpoint_url: String,
    body: Bytes,
    authentication: Authentication,
    authentication_attempt: Arc<Mutex<Option<AuthenticationAttempt>>>,
    reauthenticated: Arc<AtomicBool>,
    resilience: Option<ResilienceConfig>,
    deadline: Option<LogicalDeadline>,
    retries_used: Arc<AtomicUsize>,
    wire_bytes: Arc<AtomicUsize>,
    tracker: Arc<Mutex<RetryTracker>>,
}

/// Keep the rejection until dispatch, even across refresh and backoff.
/// Dropping the future on cancellation also finalizes the observation.
struct PendingRejection<'a> {
    request: &'a ReplayRequest,
    rejection: Option<HttpRejection>,
}

impl Drop for PendingRejection<'_> {
    fn drop(&mut self) {
        if !std::thread::panicking()
            && let Some(rejection) = self.rejection.take()
        {
            self.request
                .client
                .observe_rejection(self.request.started, rejection);
        }
    }
}

impl ReplayRequest {
    fn pending_rejection(&self) -> PendingRejection<'_> {
        PendingRejection {
            request: self,
            rejection: None,
        }
    }

    fn attempt_timeout(&self) -> Option<Duration> {
        self.resilience
            .as_ref()
            .and_then(|config| config.attempt_timeout)
    }

    async fn authentication_attempt(&self) -> Result<AuthenticationAttempt, LoopError> {
        let existing = self
            .authentication_attempt
            .lock()
            .map_err(|_| local_error(ProviderFailureReason::Authentication))?
            .clone();
        if let Some(existing) = existing {
            return Ok(existing);
        }
        self.authenticate(None).await
    }

    async fn authenticate(
        &self,
        previous: Option<&AuthenticationAttempt>,
    ) -> Result<AuthenticationAttempt, LoopError> {
        loop {
            let result = run_bounded(
                self.authentication.authenticate(previous),
                self.resilience
                    .as_ref()
                    .map(|config| config.attempt_timeout.unwrap_or(Duration::from_secs(30))),
                self.deadline.as_ref(),
                "authentication",
            )
            .await
            .map_err(|error| map_auth_error(&error));
            match result {
                Ok(attempt) => {
                    if let Some(previous) = previous
                        && self.resilience.is_some()
                        && self.client.retries_upstream_failures()
                        && previous.binding() != attempt.binding()
                    {
                        return Err(local_error(ProviderFailureReason::Authentication));
                    }
                    let prior = self
                        .authentication_attempt
                        .lock()
                        .map_err(|_| local_error(ProviderFailureReason::Authentication))?
                        .replace(attempt.clone());
                    drop(prior);
                    return Ok(attempt);
                }
                Err(error)
                    if self.resilience.is_some()
                        && error.provider_failure().is_some_and(|failure| {
                            failure.reason == ProviderFailureReason::AttemptTimeout
                        }) =>
                {
                    let Some(number) = self.reserve_retry() else {
                        return Err(local_error(ProviderFailureReason::RetryExhausted));
                    };
                    self.wait_for_retry_delay(&error, self.retry_delay(number, None))
                        .await?;
                }
                Err(error) => return Err(error),
            }
        }
    }

    fn reserve_retry(&self) -> Option<usize> {
        let maximum = self.resilience.as_ref()?.max_retries;
        let mut current = self.retries_used.load(Ordering::SeqCst);
        loop {
            if current >= maximum {
                return None;
            }
            match self.retries_used.compare_exchange(
                current,
                current + 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(prev) => return Some(prev),
                Err(actual) => current = actual,
            }
        }
    }

    fn retry_delay(&self, retry_number: usize, hint: Option<Duration>) -> Duration {
        let resilience = self
            .resilience
            .as_ref()
            .expect("reserved retry requires resilience");
        // A zero hint carries no wait, so back off instead of resending in a loop.
        hint.filter(|hint| !hint.is_zero())
            .unwrap_or_else(|| resilience.retry_delay(retry_number, None))
    }

    async fn wait_for_retry_delay(
        &self,
        error: &LoopError,
        delay: Duration,
    ) -> Result<(), LoopError> {
        if let Ok(mut tracker) = self.tracker.lock() {
            tracker.scheduled(error, delay);
        }
        run_bounded(
            async {
                resilience_sleep(delay).await;
                // Both timers can be ready on the same poll. Do not lose the
                // rejected attempt to a preflight timeout on the next send.
                if let Some(deadline) = &self.deadline {
                    deadline.remaining()?;
                }
                Ok(())
            },
            None,
            self.deadline.as_ref(),
            "retry backoff",
        )
        .await
        .map_err(|error| map_http_error(&error, ProviderFailureReason::RetryBudget))?;
        if let Ok(mut tracker) = self.tracker.lock() {
            tracker.completed_wait(delay);
        }
        Ok(())
    }

    async fn execute_attempt(
        &self,
        request: agentkit_http::HttpRequest,
        pending: &mut PendingRejection<'_>,
    ) -> Result<HttpResponse, HttpError> {
        if let Ok(mut tracker) = self.tracker.lock() {
            tracker.accounting.attempts += 1;
        }
        // Header setup is independent of the idle window between SSE chunks.
        let setup = self
            .resilience
            .as_ref()
            .map(|config| config.attempt_timeout.unwrap_or(Duration::from_secs(300)));
        let started = Instant::now();
        let response = run_bounded(
            async {
                // run_bounded may fail preflight without polling this future.
                pending.rejection = None;
                self.client.execute(request).await
            },
            setup,
            self.deadline.as_ref(),
            "HTTP request attempt",
        )
        .await?;
        if response.status().is_success()
            && self.config.streaming
            && let Some(timeout) = self.attempt_timeout()
        {
            return Ok(response.with_attempt_timeout(started, timeout));
        }
        Ok(response)
    }

    async fn inspect_rejection(
        &self,
        response: HttpResponse,
        reason: ProviderFailureReason,
    ) -> Result<Option<String>, LoopError> {
        // Cancellation may drop this future during the optional body read.
        if let Ok(mut tracker) = self.tracker.lock() {
            tracker.note_failure(&provider_error(
                reason,
                classify_http_body(None, response.status().as_u16()),
            ));
        }
        let timeout = self
            .resilience
            .as_ref()
            .and_then(|config| config.attempt_timeout)
            .unwrap_or(Duration::from_secs(2))
            .min(Duration::from_secs(2));
        let max_attempt = self.config.limits.max_attempt_bytes;
        let max_wire = self.config.limits.max_wire_bytes;
        let wire_bytes = self.wire_bytes.clone();
        let inspect = async {
            let mut body = response.bytes_stream();
            let mut bytes = Vec::new();
            let mut attempt_bytes: usize = 0;
            while let Some(chunk) = body.next().await {
                // A broken error body cannot invalidate the received status or
                // headers. Only our own limits and deadline stop inspection.
                let Ok(chunk) = chunk else { return Ok(None) };
                attempt_bytes = attempt_bytes.saturating_add(chunk.len());
                let prev_wire = wire_bytes.fetch_add(chunk.len(), Ordering::SeqCst);
                if attempt_bytes > max_attempt || prev_wire.saturating_add(chunk.len()) > max_wire {
                    return Err(HttpError::Other(
                        "Gemini error response exceeded configured byte limit".into(),
                    ));
                }
                if bytes.len().saturating_add(chunk.len()) > MAX_ERROR_BODY_BYTES {
                    return Ok(None);
                }
                bytes.extend_from_slice(&chunk);
            }
            Ok(String::from_utf8(bytes).ok())
        };
        match run_bounded(
            inspect,
            Some(timeout),
            self.deadline.as_ref(),
            "HTTP error body",
        )
        .await
        {
            Ok(body) => Ok(body),
            Err(HttpError::Timeout {
                operation: "logical request retry budget",
                ..
            }) => Err(local_error(ProviderFailureReason::RetryBudget)),
            Err(HttpError::Other(_)) => Err(local_error(ProviderFailureReason::Protocol)),
            Err(_) => Ok(None),
        }
        .inspect_err(|_| {
            if let Ok(mut tracker) = self.tracker.lock() {
                tracker.preserve_last_attempt_reason();
            }
        })
    }

    async fn read_response_text(&self, response: HttpResponse) -> Result<String, HttpError> {
        const MAX_PREALLOC: usize = 16 * 1024 * 1024;
        let timeout = self.attempt_timeout();
        let idle = self
            .resilience
            .as_ref()
            .and_then(|config| config.stream_idle_timeout);
        let max_attempt = self.config.limits.max_attempt_bytes;
        let max_wire = self.config.limits.max_wire_bytes;
        let hint = response
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<usize>().ok())
            .map(|n| n.min(MAX_PREALLOC).min(max_attempt))
            .unwrap_or(0);
        let wire_bytes = self.wire_bytes.clone();
        let read_all = async {
            let mut integrity = TruncatedStreamDetector::from_headers(response.headers());
            let mut body = response.bytes_stream();
            let mut idle_timer = StreamIdleTimer::new();
            let mut bytes = Vec::new();
            while let Some(chunk) = idle_timer
                .next_chunk(&mut body, idle, self.deadline.as_ref())
                .await?
            {
                let next_attempt = bytes.len().saturating_add(chunk.len());
                let prev_wire = wire_bytes.fetch_add(chunk.len(), Ordering::SeqCst);
                let next_wire = prev_wire.saturating_add(chunk.len());
                if next_attempt > max_attempt || next_wire > max_wire {
                    return Err(HttpError::Other(
                        "Gemini response exceeded configured byte limit".into(),
                    ));
                }
                integrity.observe(&chunk);
                if !chunk.is_empty() {
                    let remaining_wire = max_wire.saturating_sub(next_wire);
                    let max_target = hint.min(next_attempt.saturating_add(remaining_wire));
                    if next_attempt > bytes.capacity() && max_target >= next_attempt {
                        let target = max_target.min(next_attempt.saturating_mul(2));
                        bytes.reserve_exact(target.saturating_sub(bytes.len()));
                    }
                    bytes.extend_from_slice(&chunk);
                }
                drop(chunk);
            }
            integrity.finish()?;
            String::from_utf8(bytes).map_err(|error| {
                let utf8 = error.utf8_error();
                if utf8.error_len().is_none() {
                    HttpError::body(utf8)
                } else {
                    HttpError::Other(format!("invalid UTF-8 in Gemini response: {utf8}"))
                }
            })
        };
        run_bounded(
            read_all,
            timeout,
            self.deadline.as_ref(),
            "HTTP response body",
        )
        .await
    }

    async fn rejection_error(&self, response: HttpResponse) -> LoopError {
        let mut pending = self.pending_rejection();
        let rejection = pending
            .rejection
            .insert(HttpRejection::from_response(&response));
        let status = response.status();
        let reason = match status {
            StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
                ProviderFailureReason::Authentication
            }
            StatusCode::BAD_REQUEST => ProviderFailureReason::InvalidRequest,
            _ => ProviderFailureReason::HttpStatus,
        };
        let body = match self.inspect_rejection(response, reason).await {
            Ok(body) => body,
            Err(error) => return error,
        };
        if status == StatusCode::BAD_REQUEST
            && let Some(text) = body.as_deref()
            && let Some(ctx_err) = context_length_error(text, Some(400))
        {
            rejection.error_type = Some("invalid_request_error");
            rejection.classification = Some("context_length_exceeded");
            return ctx_err;
        }
        let classification = classify_http_body(body.as_deref(), status.as_u16());
        rejection.error_type = classification.error_type.diagnostic_label();
        rejection.classification = classification.code.diagnostic_label();
        provider_error(reason, classification)
    }

    async fn open_response(&self) -> Result<HttpResponse, LoopError> {
        let mut pending = self.pending_rejection();
        loop {
            let authentication = self.authentication_attempt().await?;
            let mut builder = self
                .client
                .post(&self.endpoint_url)
                .header("Content-Type", "application/json")
                .header(
                    "User-Agent",
                    concat!("agentkit-provider-gemini/", env!("CARGO_PKG_VERSION")),
                );
            if self.config.streaming {
                builder = builder.header("Accept", "text/event-stream");
            }
            if !self.config.extra_headers.is_empty() {
                builder = builder.headers(self.config.extra_headers.clone());
            }
            builder = builder.headers(authentication.headers().clone());
            let request = builder
                .body(self.body.clone())
                .build()
                .map_err(|_| local_error(ProviderFailureReason::InvalidRequest))?;

            match self.execute_attempt(request, &mut pending).await {
                Ok(response) => {
                    let status = response.status();
                    if status == StatusCode::UNAUTHORIZED
                        && !self.reauthenticated.swap(true, Ordering::SeqCst)
                    {
                        let auth_401 = classify_http_body(None, 401);
                        let rejection = pending
                            .rejection
                            .insert(HttpRejection::from_response(&response));
                        rejection.error_type = auth_401.error_type.diagnostic_label();
                        drop(response);
                        if let Ok(mut tracker) = self.tracker.lock() {
                            tracker.scheduled_reauth(auth_401);
                        }
                        if let Err(refresh_err) = self.authenticate(Some(&authentication)).await {
                            if let Ok(mut tracker) = self.tracker.lock() {
                                tracker.note_failure(&provider_error(
                                    ProviderFailureReason::Authentication,
                                    auth_401,
                                ));
                            }
                            return Err(refresh_err);
                        }
                        self.client.observe_retry(
                            self.started,
                            self.retries_used.load(Ordering::SeqCst),
                            Duration::ZERO,
                            RetryCause::HttpRejection(rejection.clone()),
                        );
                        continue;
                    }
                    let all_rejections =
                        self.resilience.is_some() && self.client.retries_upstream_failures();
                    if is_retryable_status(status) || (all_rejections && !status.is_success()) {
                        let rejection = pending
                            .rejection
                            .insert(HttpRejection::from_response(&response));
                        let headers = response.headers().clone();
                        let body = self
                            .inspect_rejection(response, ProviderFailureReason::HttpStatus)
                            .await?;
                        let bounded = self.resilience.as_ref().is_some_and(|policy| {
                            !policy.is_unbounded() || policy.max_retries < usize::MAX
                        });
                        let classification = retry::classify_retryable_status(
                            body.as_deref(),
                            status.as_u16(),
                            bounded,
                        );
                        rejection.error_type = classification.error_type.diagnostic_label();
                        rejection.classification = classification.code.diagnostic_label();
                        // Retrying the same oversized prompt would prevent compaction.
                        if classification.code == UpstreamErrorKind::ContextLengthExceeded {
                            return Err(provider_error(
                                ProviderFailureReason::InvalidRequest,
                                classification,
                            ));
                        }
                        let attempt_err =
                            provider_error(ProviderFailureReason::HttpStatus, classification);
                        let hint =
                            retry_hint(&headers).max(body.as_deref().and_then(gemini_retry_hint));
                        if !all_rejections
                            && matches!(
                                classification.code,
                                UpstreamErrorKind::InsufficientQuota
                                    | UpstreamErrorKind::InvalidRequestError
                                    | UpstreamErrorKind::PermissionDenied
                                    | UpstreamErrorKind::Unauthorized
                            )
                        {
                            return Err(attempt_err);
                        }
                        if let Some(retry_number) = self.reserve_retry() {
                            let delay = self.retry_delay(retry_number, hint);
                            self.client.observe_retry(
                                self.started,
                                retry_number,
                                delay,
                                RetryCause::HttpRejection(rejection.clone()),
                            );
                            self.wait_for_retry_delay(&attempt_err, delay).await?;
                            // The first 401 gets the existing one-shot refresh. Any
                            // later 401 needs a retry slot and its own rejected grant.
                            if status == StatusCode::UNAUTHORIZED {
                                self.authenticate(Some(&authentication)).await?;
                            }
                            continue;
                        }
                        if let Ok(mut tracker) = self.tracker.lock() {
                            tracker.note_failure(&attempt_err);
                            tracker.retry_after = hint;
                        }
                        return Err(if self.resilience.is_some() {
                            local_error(ProviderFailureReason::RetryExhausted)
                        } else {
                            attempt_err
                        });
                    }
                    return Ok(response);
                }
                Err(error) if error.is_retryable_transport() => {
                    let attempt_err = map_http_error(&error, ProviderFailureReason::Transport);
                    if let Some(retry_number) = self.reserve_retry() {
                        let delay = self.retry_delay(retry_number, None);
                        self.client.observe_retry(
                            self.started,
                            retry_number,
                            delay,
                            RetryCause::Transport,
                        );
                        self.wait_for_retry_delay(&attempt_err, delay).await?;
                        continue;
                    }
                    if let Ok(mut tracker) = self.tracker.lock() {
                        tracker.note_failure(&attempt_err);
                    }
                    return Err(if self.resilience.is_some() {
                        match attempt_err.provider_failure().map(|f| f.reason) {
                            Some(ProviderFailureReason::RetryBudget) => attempt_err,
                            _ => local_error(ProviderFailureReason::RetryExhausted),
                        }
                    } else {
                        attempt_err
                    });
                }
                Err(error) => {
                    return Err(map_http_error(&error, ProviderFailureReason::Protocol));
                }
            }
        }
    }

    async fn replay_stream(
        &self,
        cause: LoopError,
        retry_cause: RetryCause,
        hint: Option<Duration>,
    ) -> Result<(BodyStream, TruncatedStreamDetector), LoopError> {
        let Some(retry_number) = self.reserve_retry() else {
            if let Ok(mut tracker) = self.tracker.lock() {
                tracker.note_failure(&cause);
                tracker.retry_after = hint;
            }
            return Err(local_error(ProviderFailureReason::RetryExhausted));
        };
        let delay = self.retry_delay(retry_number, hint);
        self.client
            .observe_retry(self.started, retry_number, delay, retry_cause);
        self.wait_for_retry_delay(&cause, delay).await?;
        if cause
            .provider_failure()
            .is_some_and(|failure| failure.upstream.http_status == Some(401))
        {
            // The stream rejected the cached grant, so replace it before resending.
            let rejected = self.authentication_attempt().await?;
            self.authenticate(Some(&rejected)).await?;
        }
        let response = self.open_response().await?;
        if !response.status().is_success() {
            return Err(self.rejection_error(response).await);
        }
        let integrity = TruncatedStreamDetector::from_headers(response.headers());
        Ok((response.bytes_stream(), integrity))
    }
}

fn map_auth_error(error: &HttpError) -> LoopError {
    match error {
        HttpError::Timeout {
            operation: "logical request retry budget",
            ..
        } => local_error(ProviderFailureReason::RetryBudget),
        HttpError::Timeout { .. } => local_error(ProviderFailureReason::AttemptTimeout),
        _ => local_error(ProviderFailureReason::Authentication),
    }
}

fn map_http_error(error: &HttpError, fallback: ProviderFailureReason) -> LoopError {
    match error {
        HttpError::Timeout {
            operation: "logical request retry budget",
            ..
        } => local_error(ProviderFailureReason::RetryBudget),
        HttpError::Timeout {
            operation: "response stream idle",
            ..
        } => local_error(ProviderFailureReason::IdleTimeout),
        HttpError::Timeout { .. } => local_error(ProviderFailureReason::AttemptTimeout),
        HttpError::Request(_) | HttpError::Body(_) | HttpError::TruncatedBody { .. } => {
            local_error(fallback)
        }
        _ => local_error(ProviderFailureReason::Protocol),
    }
}

impl ModelAdapter for GeminiAdapter {
    type Session = GeminiSession;

    async fn start_session(&self, config: SessionConfig) -> Result<Self::Session, LoopError> {
        Ok(GeminiSession {
            client: self.client.clone(),
            config: self.config.clone(),
            authentication: self.config.authentication.clone(),
            resilience: self.config.resilience.clone(),
            retry_observer: None,
            retry_after: None,
            can_supersede: config.consumer_capabilities.response_attempt_supersession,
            wire_cache: request::WireFragmentCache::default(),
        })
    }

    fn provider_name(&self) -> Option<&str> {
        Some("gemini")
    }
}

impl ModelSession for GeminiSession {
    type Turn = GeminiTurn;

    fn retry_after(&self) -> Option<Duration> {
        self.retry_after
    }

    fn set_retry_observer(&mut self, observer: Option<Arc<dyn RetryObserver>>) {
        self.retry_observer = observer;
    }

    async fn begin_turn(
        &mut self,
        turn_request: TurnRequest,
        cancellation: Option<&TurnCancellation>,
    ) -> Result<GeminiTurn, LoopError> {
        self.retry_after = None;
        let tracker = Arc::new(Mutex::new(RetryTracker::new(self.retry_observer.clone())));
        let config = self.config.clone();

        if cancellation.is_some_and(TurnCancellation::is_cancelled) {
            if let Ok(mut guard) = tracker.lock() {
                return Err(guard.finish(LoopError::Cancelled));
            }
            return Err(LoopError::Cancelled);
        }

        let request_future = async {
            let body = match request::encode_request_bytes_cached(
                &config,
                &turn_request,
                config.limits.max_request_bytes,
                &mut self.wire_cache,
            ) {
                Ok(bytes) => Bytes::from(bytes),
                Err(request::EncodeBytesError::TooLarge) => {
                    return Err(local_error(ProviderFailureReason::InvalidRequest));
                }
                Err(request::EncodeBytesError::Build(err)) => return Err(err.into()),
            };

            let deadline = self
                .resilience
                .as_ref()
                .and_then(ResilienceConfig::logical_deadline);
            let wire_bytes = Arc::new(AtomicUsize::new(0));
            let replay_request = ReplayRequest {
                started: Instant::now(),
                client: self.client.clone(),
                config: config.clone(),
                endpoint_url: config.endpoint_url(),
                body,
                authentication: self.authentication.clone(),
                authentication_attempt: Arc::new(Mutex::new(None)),
                reauthenticated: Arc::new(AtomicBool::new(false)),
                resilience: self.resilience.clone(),
                deadline: deadline.clone(),
                retries_used: Arc::new(AtomicUsize::new(0)),
                wire_bytes: wire_bytes.clone(),
                tracker: tracker.clone(),
            };

            loop {
                let response = replay_request.open_response().await?;
                let status = response.status();
                if !status.is_success() {
                    return Err(replay_request.rejection_error(response).await);
                }

                if config.streaming {
                    let integrity = TruncatedStreamDetector::from_headers(response.headers());
                    let idle_timeout = self
                        .resilience
                        .as_ref()
                        .and_then(|resilience| resilience.stream_idle_timeout);
                    return Ok(GeminiTurn {
                        inner: TurnInner::Streaming(Box::new(StreamingState {
                            body: response.bytes_stream(),
                            decoder: SseDecoder::new(),
                            translator: EventTranslator::new(),
                            pending: VecDeque::new(),
                            eof: false,
                            visible_output: false,
                            can_supersede: self.can_supersede,
                            idle_timeout,
                            idle_timer: StreamIdleTimer::new(),
                            deadline: deadline.clone(),
                            integrity,
                            replay: self.resilience.as_ref().map(|_| replay_request),
                            pending_replay: None,
                            attempt_bytes: 0,
                            wire_bytes: wire_bytes.clone(),
                            limits: config.limits,
                            tracker: tracker.clone(),
                        })),
                        tracker: tracker.clone(),
                    });
                }

                let (buffered, retry_cause) =
                    match replay_request.read_response_text(response).await {
                        Ok(body) => (
                            response::build_turn_from_response(&body),
                            RetryCause::TruncatedStream,
                        ),
                        Err(error) if is_retryable_body_read(status, &error) => (
                            Err(map_http_error(&error, ProviderFailureReason::Transport)),
                            RetryCause::from_stream_error(&error),
                        ),
                        Err(error) => {
                            return Err(map_http_error(&error, ProviderFailureReason::Protocol));
                        }
                    };
                let events = match buffered {
                    Ok(events) => events,
                    Err(attempt_err)
                        if matches!(
                            attempt_err.provider_failure().map(|f| f.reason),
                            Some(
                                ProviderFailureReason::Transport
                                    | ProviderFailureReason::AttemptTimeout
                                    | ProviderFailureReason::IdleTimeout
                            )
                        ) =>
                    {
                        if let Some(retry_number) = replay_request.reserve_retry() {
                            let delay = replay_request.retry_delay(retry_number, None);
                            replay_request.client.observe_retry(
                                replay_request.started,
                                retry_number,
                                delay,
                                retry_cause,
                            );
                            replay_request
                                .wait_for_retry_delay(&attempt_err, delay)
                                .await?;
                            continue;
                        }
                        if let Ok(mut guard) = tracker.lock() {
                            guard.note_failure(&attempt_err);
                        }
                        return Err(if self.resilience.is_some() {
                            local_error(ProviderFailureReason::RetryExhausted)
                        } else {
                            attempt_err
                        });
                    }
                    Err(error) => return Err(error),
                };
                if let Ok(mut guard) = tracker.lock() {
                    guard.succeed();
                }
                return Ok(GeminiTurn {
                    inner: TurnInner::Buffered { events },
                    tracker: tracker.clone(),
                });
            }
        };

        let result = if let Some(cancellation) = cancellation {
            futures_util::pin_mut!(request_future);
            let cancelled = cancellation.cancelled();
            futures_util::pin_mut!(cancelled);
            match select(cancelled, request_future).await {
                Either::Left((_, _)) => Err(LoopError::Cancelled),
                Either::Right((result, _)) => result,
            }
        } else {
            request_future.await
        };

        match result {
            Ok(turn) => Ok(turn),
            Err(error) => {
                if let Ok(mut guard) = tracker.lock() {
                    self.retry_after = guard.retry_after;
                    Err(guard.finish(error))
                } else {
                    Err(error)
                }
            }
        }
    }

    fn model_name(&self) -> Option<&str> {
        Some(&self.config.model)
    }

    fn provider_name(&self) -> Option<&str> {
        Some("gemini")
    }
}

impl ModelTurn for GeminiTurn {
    fn retry_after(&self) -> Option<Duration> {
        self.tracker.lock().ok()?.retry_after
    }

    fn on_cancelled(&mut self) {
        if let TurnInner::Streaming(state) = &mut self.inner {
            state.pending_replay = None;
        }
        if let Ok(mut guard) = self.tracker.lock() {
            let _ = guard.finish(LoopError::Cancelled);
        }
    }

    async fn next_event(
        &mut self,
        cancellation: Option<&TurnCancellation>,
    ) -> Result<Option<ModelTurnEvent>, LoopError> {
        if cancellation.is_some_and(TurnCancellation::is_cancelled) {
            self.on_cancelled();
            return Err(LoopError::Cancelled);
        }
        match &mut self.inner {
            TurnInner::Buffered { events } => Ok(events.pop_front()),
            TurnInner::Streaming(state) => {
                let result = next_streaming_event(state.as_mut(), cancellation).await;
                match result {
                    Ok(Some(event)) => {
                        if matches!(event, ModelTurnEvent::Finished(_))
                            && let Ok(mut guard) = self.tracker.lock()
                        {
                            guard.succeed();
                        }
                        Ok(Some(event))
                    }
                    Ok(None) => {
                        if let Ok(mut guard) = self.tracker.lock() {
                            guard.succeed();
                        }
                        Ok(None)
                    }
                    Err(error) => {
                        if let Ok(mut guard) = self.tracker.lock() {
                            Err(guard.finish(error))
                        } else {
                            Err(error)
                        }
                    }
                }
            }
        }
    }

    fn drain_ready(&mut self, out: &mut VecDeque<ModelTurnEvent>) {
        match &mut self.inner {
            TurnInner::Buffered { events } => {
                while let Some(front) = events.front() {
                    if matches!(
                        front,
                        ModelTurnEvent::Finished(_) | ModelTurnEvent::ResponseAttemptSuperseded
                    ) {
                        break;
                    }
                    if let Some(ev) = events.pop_front() {
                        out.push_back(ev);
                    }
                }
            }
            TurnInner::Streaming(state) if state.pending_replay.is_none() => {
                while let Some(front) = state.pending.front() {
                    if matches!(
                        front,
                        ModelTurnEvent::Finished(_) | ModelTurnEvent::ResponseAttemptSuperseded
                    ) {
                        break;
                    }
                    if let Some(ev) = state.pending.pop_front() {
                        state.visible_output = true;
                        out.push_back(ev);
                    }
                }
            }
            TurnInner::Streaming(_) => {}
        }
    }
}

async fn next_stream_chunk(
    body: &mut BodyStream,
    idle_timer: &mut StreamIdleTimer,
    idle_timeout: Option<Duration>,
    deadline: Option<&LogicalDeadline>,
    cancellation: Option<&TurnCancellation>,
) -> Result<Result<Option<Bytes>, HttpError>, LoopError> {
    let next = idle_timer.next_chunk(body, idle_timeout, deadline);
    futures_util::pin_mut!(next);
    if let Some(cancellation) = cancellation {
        let cancelled = cancellation.cancelled();
        futures_util::pin_mut!(cancelled);
        match select(cancelled, next).await {
            Either::Left((_, _)) => Err(LoopError::Cancelled),
            Either::Right((chunk, _)) => Ok(chunk),
        }
    } else {
        Ok(next.await)
    }
}

async fn next_streaming_event(
    state: &mut StreamingState,
    cancellation: Option<&TurnCancellation>,
) -> Result<Option<ModelTurnEvent>, LoopError> {
    loop {
        // A consumer can drop next_event during backoff or while opening the
        // replacement. Resume that exact reservation before observing old EOF.
        if let Some(replay_future) = state.pending_replay.as_mut() {
            let result = if let Some(cancellation) = cancellation.as_ref() {
                let cancelled = cancellation.cancelled();
                futures_util::pin_mut!(cancelled);
                match select(cancelled, replay_future).await {
                    Either::Left((_, _)) => Err(LoopError::Cancelled),
                    Either::Right((result, _)) => result,
                }
            } else {
                replay_future.await
            };
            state.pending_replay = None;
            let replayed = result?;
            state.body = replayed.0;
            state.integrity = replayed.1;
            state.decoder = SseDecoder::new();
            state.translator = EventTranslator::new();
            state.pending.clear();
            state.attempt_bytes = 0;
            state.eof = false;
            if state.visible_output {
                state.visible_output = false;
                return Ok(Some(ModelTurnEvent::ResponseAttemptSuperseded));
            }
        }
        if let Some(event) = state.pending.pop_front() {
            state.visible_output = true;
            return Ok(Some(event));
        }
        if state.eof || state.translator.is_done() {
            return Ok(None);
        }

        let chunk = next_stream_chunk(
            &mut state.body,
            &mut state.idle_timer,
            state.idle_timeout,
            state.deadline.as_ref(),
            cancellation,
        )
        .await?;
        let mut hint = None;
        let failure = match chunk {
            Ok(Some(bytes)) => {
                state.attempt_bytes = state.attempt_bytes.saturating_add(bytes.len());
                let prev_wire = state.wire_bytes.fetch_add(bytes.len(), Ordering::SeqCst);
                if state.attempt_bytes > state.limits.max_attempt_bytes
                    || prev_wire.saturating_add(bytes.len()) > state.limits.max_wire_bytes
                {
                    return Err(local_error(ProviderFailureReason::Protocol));
                }
                state.integrity.observe(&bytes);
                let result = state
                    .decoder
                    .feed_bytes(&bytes)
                    .map_err(|_| local_error(ProviderFailureReason::Protocol))
                    .and_then(|records| {
                        records.iter().try_for_each(|sse| {
                            state
                                .translator
                                .handle_into(sse, &mut state.pending)
                                .inspect_err(|_| hint = gemini_retry_hint(&sse.data))
                        })
                    })
                    .and_then(|()| {
                        if state.decoder.has_invalid_utf8() {
                            return Err(local_error(ProviderFailureReason::Protocol));
                        }
                        Ok(())
                    });
                match result {
                    Ok(()) => None,
                    Err(error) if state.may_retry(&error) => {
                        Some((error, RetryCause::ProviderFailure))
                    }
                    Err(error) => return Err(error),
                }
            }
            Ok(None) => {
                state.eof = true;
                let mut truncated_tail = false;
                let tail_events = match state.decoder.finish() {
                    Ok(events) => events,
                    Err(utf8_err) if utf8_err.error_len().is_none() => {
                        // Incomplete multi-byte UTF-8 sequence at EOF -> truncated stream
                        truncated_tail = true;
                        Vec::new()
                    }
                    Err(_) => return Err(local_error(ProviderFailureReason::Protocol)),
                };
                let mut tail_error = None;
                for sse in tail_events {
                    let trimmed = sse.data.trim();
                    if !trimmed.is_empty()
                        && serde_json::from_str::<serde_json::Value>(trimmed)
                            .is_err_and(|e| e.is_eof())
                    {
                        // Stream cut off mid-JSON frame -> treat as truncated stream
                        truncated_tail = true;
                        break;
                    }
                    if let Err(error) = state.translator.handle_into(&sse, &mut state.pending) {
                        if !state.may_retry(&error) {
                            return Err(error);
                        }
                        hint = gemini_retry_hint(&sse.data);
                        tail_error = Some(error);
                        break;
                    }
                }

                let integrity_ok = state.integrity.finish();
                let complete = !truncated_tail
                    && state.translator.saw_terminal_signal()
                    && integrity_ok.is_ok();
                if let Some(error) = tail_error {
                    Some((error, RetryCause::ProviderFailure))
                } else if complete {
                    state.translator.finalize_into(&mut state.pending);
                    None
                } else {
                    Some((
                        local_error(ProviderFailureReason::Transport),
                        RetryCause::TruncatedStream,
                    ))
                }
            }
            Err(error) if !error.is_retryable_transport() => {
                let failure = map_http_error(&error, ProviderFailureReason::Protocol);
                if !state.may_retry(&failure) {
                    return Err(failure);
                }
                Some((failure, RetryCause::from_stream_error(&error)))
            }
            Err(error) => {
                let err = map_http_error(&error, ProviderFailureReason::Transport);
                if matches!(
                    err.provider_failure().map(|f| f.reason),
                    Some(ProviderFailureReason::RetryBudget)
                ) {
                    return Err(err);
                }
                Some((err, RetryCause::from_stream_error(&error)))
            }
        };

        let Some((failure, retry_cause)) = failure else {
            continue;
        };

        if state.visible_output && !state.can_supersede {
            if let Ok(mut guard) = state.tracker.lock() {
                guard.note_failure(&failure);
            }
            return Err(if state.replay.is_some() {
                local_error(ProviderFailureReason::ReplayUnsafe)
            } else {
                failure
            });
        }
        let Some(replay) = state.replay.as_ref() else {
            return Err(failure);
        };

        if let Ok(mut guard) = state.tracker.lock() {
            guard.note_failure(&failure);
        }
        state.body = Box::pin(futures_util::stream::empty());
        let request = replay.clone();
        state.pending_replay = Some(Box::pin(async move {
            request.replay_stream(failure, retry_cause, hint).await
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agentkit_core::{CancellationController, FinishReason, Item, ItemKind, SessionId, TurnId};
    use agentkit_http::{HeaderMap, HeaderValue, HttpClient, HttpRequest, HttpRetryPolicy};
    use agentkit_loop::{ProviderRetryEvent, ProviderRoute};
    use futures_util::stream;
    use serde_json::json;

    fn sample_turn_request() -> TurnRequest {
        TurnRequest {
            session_id: SessionId::new("s1"),
            turn_id: TurnId::new("t1"),
            transcript: vec![std::sync::Arc::new(Item::text(
                ItemKind::User,
                "Hello Gemini",
            ))],
            available_tools: std::sync::Arc::from([]),
            cache: None,
            metadata: agentkit_core::MetadataMap::new(),
        }
    }

    fn fast_resilience(max_retries: usize) -> ResilienceConfig {
        ResilienceConfig {
            max_retries,
            retry_budget: Duration::from_secs(5),
            attempt_timeout: Some(Duration::from_secs(2)),
            stream_idle_timeout: Some(Duration::from_secs(2)),
            initial_backoff: Duration::from_millis(1),
            max_backoff: Duration::from_millis(5),
        }
    }

    struct SequenceClient {
        calls: AtomicUsize,
        responses: Mutex<VecDeque<Result<HttpResponse, HttpError>>>,
        captured_headers: Mutex<Vec<HeaderMap>>,
    }

    impl SequenceClient {
        fn new(responses: Vec<Result<HttpResponse, HttpError>>) -> Self {
            Self {
                calls: AtomicUsize::new(0),
                responses: Mutex::new(responses.into()),
                captured_headers: Mutex::new(Vec::new()),
            }
        }
    }

    #[async_trait]
    impl HttpClient for SequenceClient {
        async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.captured_headers.lock().unwrap().push(request.headers);
            self.responses
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected extra HTTP call")
        }
    }

    fn ok_response(body: &'static [u8]) -> Result<HttpResponse, HttpError> {
        Ok(HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse".into(),
            Box::pin(stream::once(async move { Ok(Bytes::from_static(body)) })),
        ))
    }

    fn status_response(status: StatusCode, body: &'static [u8]) -> Result<HttpResponse, HttpError> {
        Ok(HttpResponse::new(
            status,
            HeaderMap::new(),
            "https://example.test".into(),
            Box::pin(stream::once(async move { Ok(Bytes::from_static(body)) })),
        ))
    }

    #[tokio::test]
    async fn context_length_rejection_is_typed_for_streaming_and_buffered() {
        let body = br#"{"error":{"code":400,"status":"INVALID_ARGUMENT","message":"The input token count (2000000) exceeds the maximum number of tokens allowed (1048576). SECRET-PROMPT"}}"#;
        for streaming in [false, true] {
            let client = Arc::new(SequenceClient::new(vec![status_response(
                StatusCode::BAD_REQUEST,
                body,
            )]));
            let config = GeminiConfig::new("k", "gemini-2.5-flash")
                .unwrap()
                .with_streaming(streaming);
            let adapter = GeminiAdapter::with_client(config, Http::from_arc(client));
            let mut session = adapter
                .start_session(SessionConfig::new("s1"))
                .await
                .unwrap();
            let err = match session.begin_turn(sample_turn_request(), None).await {
                Err(e) => e,
                Ok(_) => panic!("expected context length error"),
            };
            let failure = err.provider_failure().unwrap();
            assert_eq!(failure.route, ProviderRoute::Gemini);
            assert_eq!(
                failure.upstream.code,
                UpstreamErrorKind::ContextLengthExceeded
            );
            assert!(!format!("{err:?} {err}").contains("SECRET-PROMPT"));
        }
    }

    #[tokio::test]
    async fn retries_429_with_retry_observer_and_succeeds() {
        let rate_limit_body = br#"{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"Too many requests","details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"0.001s"}]}}"#;
        let ok_body = br#"data: {"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":2}}

"#;
        let client = Arc::new(SequenceClient::new(vec![
            status_response(StatusCode::TOO_MANY_REQUESTS, rate_limit_body),
            ok_response(ok_body),
        ]));
        let events = Arc::new(Mutex::new(Vec::new()));
        let capture = events.clone();

        let config = GeminiConfig::new("test-key", "gemini-2.5-flash")
            .unwrap()
            .with_resilience(fast_resilience(2));
        let adapter = GeminiAdapter::with_client(config, Http::from_arc(client.clone()));
        let mut session = adapter
            .start_session(SessionConfig::new("s1"))
            .await
            .unwrap();
        session.set_retry_observer(Some(Arc::new(move |ev| {
            capture.lock().unwrap().push(ev);
        })));

        let mut turn = session
            .begin_turn(sample_turn_request(), None)
            .await
            .unwrap();
        let mut finished = None;
        while let Some(ev) = turn.next_event(None).await.unwrap() {
            if let ModelTurnEvent::Finished(res) = ev {
                finished = Some(res);
            }
        }
        assert_eq!(client.calls.load(Ordering::SeqCst), 2);
        assert_eq!(finished.unwrap().finish_reason, FinishReason::Completed);

        let observed = events.lock().unwrap();
        assert!(observed.iter().any(|e| matches!(
            e,
            ProviderRetryEvent::Scheduled(p) if p.route == ProviderRoute::Gemini && p.upstream.error_type == UpstreamErrorKind::RateLimitExceeded
        )));
        assert!(matches!(
            observed.last().unwrap(),
            ProviderRetryEvent::Succeeded { route: ProviderRoute::Gemini, accounting } if accounting.attempts == 2
        ));
    }

    struct RefreshAuth(AtomicUsize);

    #[async_trait]
    impl AuthenticationProvider for RefreshAuth {
        async fn authenticate(
            &self,
            previous: Option<&AuthenticationAttempt>,
        ) -> Result<AuthenticationAttempt, HttpError> {
            let gen_id = self.0.fetch_add(1, Ordering::SeqCst);
            assert_eq!(
                previous.and_then(|p| p.state::<usize>()).copied(),
                gen_id.checked_sub(1)
            );
            let mut headers = HeaderMap::new();
            headers.insert(
                agentkit_http::header::AUTHORIZATION,
                HeaderValue::from_str(&format!("Bearer tok-{gen_id}")).unwrap(),
            );
            Ok(AuthenticationAttempt::new(headers, gen_id))
        }
    }

    #[tokio::test]
    async fn reauthenticates_once_on_401() {
        let ok_body = br#"{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]}"#;
        let client = Arc::new(SequenceClient::new(vec![
            status_response(
                StatusCode::UNAUTHORIZED,
                br#"{"error":{"code":401,"status":"UNAUTHENTICATED"}}"#,
            ),
            ok_response(ok_body),
        ]));

        let config = GeminiConfig::new("unused", "gemini-2.5-flash")
            .unwrap()
            .with_streaming(false)
            .with_authentication_provider(RefreshAuth(AtomicUsize::new(0)));
        let adapter = GeminiAdapter::with_client(config, Http::from_arc(client.clone()));
        let mut session = adapter
            .start_session(SessionConfig::new("s1"))
            .await
            .unwrap();
        let mut turn = session
            .begin_turn(sample_turn_request(), None)
            .await
            .unwrap();
        assert!(turn.next_event(None).await.unwrap().is_some());

        let headers = client.captured_headers.lock().unwrap();
        assert_eq!(headers.len(), 2);
        assert_eq!(headers[0]["authorization"], "Bearer tok-0");
        assert_eq!(headers[1]["authorization"], "Bearer tok-1");
    }

    #[tokio::test]
    async fn replays_truncated_stream_before_visible_output_and_stops_after_visible_output() {
        // First attempt: EOF before finishReason and before any visible event -> replayed!
        let truncated_empty = Ok(HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            "https://example.test".into(),
            Box::pin(stream::empty()),
        ));
        let complete = ok_response(
            br#"data: {"candidates":[{"content":{"role":"model","parts":[{"text":"recovered"}]},"finishReason":"STOP"}]}

"#,
        );
        let client = Arc::new(SequenceClient::new(vec![truncated_empty, complete]));
        let config = GeminiConfig::new("k", "gemini-2.5-flash")
            .unwrap()
            .with_resilience(fast_resilience(2));
        let adapter = GeminiAdapter::with_client(config, Http::from_arc(client.clone()));
        let mut session = adapter
            .start_session(SessionConfig::new("s1"))
            .await
            .unwrap();
        let mut turn = session
            .begin_turn(sample_turn_request(), None)
            .await
            .unwrap();
        let mut got_finished = false;
        while let Some(ev) = turn.next_event(None).await.unwrap() {
            if matches!(ev, ModelTurnEvent::Finished(_)) {
                got_finished = true;
            }
        }
        assert!(got_finished);
        assert_eq!(client.calls.load(Ordering::SeqCst), 2);

        // Second scenario: visible output emitted, then transport error -> must NOT replay!
        let partial_then_err = Ok(HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            "https://example.test".into(),
            Box::pin(stream::iter(vec![
                Ok(Bytes::from_static(
                    br#"data: {"candidates":[{"content":{"role":"model","parts":[{"text":"partial"}]}}]}

"#,
                )),
                Err(HttpError::body(std::io::Error::other("reset"))),
            ])),
        ));
        let client2 = Arc::new(SequenceClient::new(vec![partial_then_err]));
        let config2 = GeminiConfig::new("k", "gemini-2.5-flash")
            .unwrap()
            .with_resilience(fast_resilience(2));
        let adapter2 = GeminiAdapter::with_client(config2, Http::from_arc(client2.clone()));
        let mut session2 = adapter2
            .start_session(SessionConfig::new("s1"))
            .await
            .unwrap();
        let mut turn2 = session2
            .begin_turn(sample_turn_request(), None)
            .await
            .unwrap();
        let mut err = None;
        loop {
            match turn2.next_event(None).await {
                Ok(Some(_)) => continue,
                Ok(None) => break,
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        let failure = *err.unwrap().provider_failure().unwrap();
        assert_eq!(failure.reason, ProviderFailureReason::ReplayUnsafe);
        assert_eq!(client2.calls.load(Ordering::SeqCst), 1);
    }

    const PARTIAL: &[u8] = br#"data: {"candidates":[{"content":{"parts":[{"text":"partial"}]}}]}

"#;
    const COMPLETE: &[u8] = br#"data: {"candidates":[{"content":{"parts":[{"text":"replacement"}]},"finishReason":"STOP"}]}

"#;

    async fn resilient_session(client: Arc<SequenceClient>, streaming: bool) -> GeminiSession {
        let config = GeminiConfig::new("k", "gemini-2.5-flash")
            .unwrap()
            .with_streaming(streaming)
            .with_resilience(ResilienceConfig {
                initial_backoff: Duration::from_millis(1),
                stream_idle_timeout: Some(Duration::from_millis(20)),
                ..ResilienceConfig::unbounded()
            });
        GeminiAdapter::with_client(config, Http::from_arc(client))
            .start_session(SessionConfig::new("s1").with_response_attempt_supersession())
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn completed_stream_with_trailing_invalid_utf8_is_never_repeated() {
        let mut body = COMPLETE.to_vec();
        body.push(0xff);
        let client = Arc::new(SequenceClient::new(vec![ok_response(body.leak())]));
        let mut session = resilient_session(client.clone(), true).await;
        let mut turn = session
            .begin_turn(sample_turn_request(), None)
            .await
            .unwrap();
        while let Ok(Some(_)) = turn.next_event(None).await {}
        assert_eq!(client.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn stream_errors_at_eof_and_in_records_keep_the_retry_hint() {
        let error = r#"data: {"error":{"code":429,"status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"0.3s"}]}}"#;
        for ending in ["", "\n\n"] {
            let client = Arc::new(SequenceClient::new(vec![
                ok_response(format!("{error}{ending}").leak().as_bytes()),
                ok_response(COMPLETE),
            ]));
            let mut session = resilient_session(client.clone(), true).await;
            let delays = Arc::new(Mutex::new(Vec::new()));
            let captured = delays.clone();
            session.set_retry_observer(Some(Arc::new(move |event| {
                if let ProviderRetryEvent::Scheduled(progress) = event {
                    captured.lock().unwrap().push(progress.next_delay);
                }
            })));
            let mut turn = session
                .begin_turn(sample_turn_request(), None)
                .await
                .unwrap();
            while turn.next_event(None).await.unwrap().is_some() {}
            assert_eq!(client.calls.load(Ordering::SeqCst), 2);
            assert_eq!(*delays.lock().unwrap(), [Duration::from_millis(300)]);
        }
    }

    #[tokio::test]
    async fn in_stream_unauthorized_refreshes_the_rejected_grant() {
        let client = Arc::new(SequenceClient::new(vec![
            ok_response(b"data: {\"error\":{\"code\":401,\"status\":\"UNAUTHENTICATED\"}}\n\n"),
            ok_response(COMPLETE),
        ]));
        let mut session = resilient_session(client.clone(), true).await;
        session.authentication = Authentication::new(RefreshAuth(AtomicUsize::new(0)));
        let mut turn = session
            .begin_turn(sample_turn_request(), None)
            .await
            .unwrap();
        while turn.next_event(None).await.unwrap().is_some() {}
        let headers = client.captured_headers.lock().unwrap();
        assert_eq!(headers.len(), 2);
        assert_ne!(headers[0], headers[1]);
    }

    #[tokio::test]
    async fn stream_failures_retry_whatever_they_report_except_context_overflow() {
        for (last, overflow) in [
            (COMPLETE, false),
            (
                br#"data: {"error":{"code":400,"status":"INVALID_ARGUMENT","message":"The input token count (2000000) exceeds the maximum number of tokens allowed (1048576)."}}

"#
                .as_slice(),
                true,
            ),
        ] {
            let client = Arc::new(SequenceClient::new(vec![
                ok_response(b"data: {\"error\":{\"code\":400,\"status\":\"INVALID_ARGUMENT\"}}\n\n"),
                ok_response(b"data: {\"error\":{\"code\":403,\"status\":\"PERMISSION_DENIED\"}}\n\n"),
                ok_response(b"data: not-json\n\n"),
                ok_response(b"\xff"),
                ok_response(last),
            ]));
            let mut session = resilient_session(client.clone(), true).await;
            let mut turn = session
                .begin_turn(sample_turn_request(), None)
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
                Err(error) => assert!(overflow && error.is_context_length_exceeded(), "{error}"),
            }
            assert_eq!(client.calls.load(Ordering::SeqCst), 5);
        }
    }

    #[tokio::test]
    async fn supersedes_visible_attempts_after_truncation_body_and_idle_failures() {
        use futures_util::StreamExt;
        let partial = || stream::iter([Ok(Bytes::from_static(PARTIAL))]);
        let interrupted = |body: BodyStream| {
            Ok(HttpResponse::new(
                StatusCode::OK,
                HeaderMap::new(),
                "https://example.test".into(),
                body,
            ))
        };
        let client = Arc::new(SequenceClient::new(vec![
            ok_response(PARTIAL),
            Err(HttpError::request(std::io::Error::other(
                "connection failed",
            ))),
            interrupted(Box::pin(partial().chain(stream::iter([Err(
                HttpError::body(std::io::Error::other("reset")),
            )])))),
            interrupted(Box::pin(partial().chain(stream::pending()))),
            ok_response(COMPLETE),
        ]));
        let mut session = resilient_session(client.clone(), true).await;
        let mut turn = session
            .begin_turn(sample_turn_request(), None)
            .await
            .unwrap();
        let mut order = Vec::new();
        while let Some(event) = turn.next_event(None).await.unwrap() {
            match event {
                ModelTurnEvent::Delta(agentkit_core::Delta::AppendText { chunk, .. }) => {
                    order.push(chunk)
                }
                ModelTurnEvent::ResponseAttemptSuperseded => order.push("reset".into()),
                ModelTurnEvent::Finished(result) => {
                    assert_eq!(result.finish_reason, FinishReason::Completed);
                    assert_eq!(result.output_items.len(), 1);
                    order.push("finished".into());
                }
                _ => {}
            }
        }
        assert_eq!(
            order,
            [
                "partial",
                "reset",
                "partial",
                "reset",
                "partial",
                "reset",
                "replacement",
                "finished"
            ]
        );
        assert_eq!(client.calls.load(Ordering::SeqCst), 5);
    }

    #[tokio::test]
    async fn cancellation_interrupts_replay_backoff() {
        let controller = CancellationController::new();
        let checkpoint = controller.handle().checkpoint();
        let mut headers = HeaderMap::new();
        headers.insert("retry-after", HeaderValue::from_static("60"));
        let client = Arc::new(SequenceClient::new(vec![
            ok_response(PARTIAL),
            Ok(HttpResponse::new(
                StatusCode::SERVICE_UNAVAILABLE,
                headers,
                "https://example.test".into(),
                Box::pin(stream::once(async move {
                    controller.interrupt();
                    Ok(Bytes::new())
                })),
            )),
        ]));
        let mut session = resilient_session(client.clone(), true).await;
        let observations = Arc::new(Mutex::new(Vec::new()));
        let capture = observations.clone();
        session.client = session.client.with_retry_observer(move |event| {
            if matches!(event.cause, RetryCause::HttpRejection(_)) {
                capture.lock().unwrap().push(event);
            }
        });
        let mut turn = session
            .begin_turn(sample_turn_request(), None)
            .await
            .unwrap();
        assert!(matches!(
            turn.next_event(None).await.unwrap(),
            Some(ModelTurnEvent::Delta(
                agentkit_core::Delta::BeginPart { .. }
            ))
        ));
        assert!(matches!(
            turn.next_event(None).await.unwrap(),
            Some(ModelTurnEvent::Delta(
                agentkit_core::Delta::AppendText { .. }
            ))
        ));
        let result = turn.next_event(Some(&checkpoint)).await;
        assert!(matches!(result, Err(LoopError::Cancelled)));
        assert_eq!(client.calls.load(Ordering::SeqCst), 2);
        assert_eq!(observations.lock().unwrap().len(), 2);
        turn.on_cancelled();
        drop(turn);
        let events = observations.lock().unwrap();
        assert_eq!(events.len(), 2);
        assert!(events[0].retry_number.is_some());
        assert_eq!(events[1].retry_number, None);
        assert_eq!(events[0].cause, events[1].cause);
    }

    #[tokio::test]
    async fn buffered_idle_replays_under_unbounded_budget() {
        let stalled = HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            "https://example.test".into(),
            Box::pin(stream::once(async {
                agentkit_http::sleep(Duration::from_millis(150)).await;
                Ok(Bytes::from_static(b"not json"))
            })),
        );
        let client = Arc::new(SequenceClient::new(vec![
            Ok(stalled),
            ok_response(br#"{"candidates":[{"content":{"parts":[{"text":"replacement"}]},"finishReason":"STOP"}]}"#),
        ]));
        let mut session = resilient_session(client.clone(), false).await;
        session
            .begin_turn(sample_turn_request(), None)
            .await
            .unwrap();
        assert_eq!(client.calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn buffered_truncation_replays_but_malformed_json_stops() {
        let client = Arc::new(SequenceClient::new(vec![
            ok_response(br#"{"candidates":["#),
            ok_response(b"not json"),
        ]));
        let mut session = resilient_session(client.clone(), false).await;
        let Err(error) = session.begin_turn(sample_turn_request(), None).await else {
            panic!("expected protocol error")
        };
        assert_eq!(
            error.provider_failure().unwrap().reason,
            ProviderFailureReason::Protocol
        );
        assert_eq!(client.calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn zero_retries_stops_before_loop_fallback() {
        let client = Arc::new(SequenceClient::new(vec![ok_response(b"")]));
        let mut session = resilient_session(client.clone(), true).await;
        session.resilience = Some(ResilienceConfig::no_retries());
        let mut turn = session
            .begin_turn(sample_turn_request(), None)
            .await
            .unwrap();
        let error = turn.next_event(None).await.unwrap_err();
        let failure = error.provider_failure().unwrap();
        assert_eq!(failure.reason, ProviderFailureReason::RetryExhausted);
        assert_eq!(
            failure.last_attempt_reason,
            Some(ProviderFailureReason::Transport)
        );
        assert_eq!(client.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn fallback_hint_is_scoped_to_failed_request() {
        let mut headers = HeaderMap::new();
        headers.insert("retry-after", HeaderValue::from_static("172800"));
        let client = Arc::new(SequenceClient::new(vec![
            Ok(HttpResponse::new(StatusCode::TOO_MANY_REQUESTS, headers, "https://example.test".into(), Box::pin(stream::empty()))),
            status_response(StatusCode::TOO_MANY_REQUESTS, br#"{"error":{"details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"5s"}]}}"#),
            ok_response(COMPLETE),
        ]));
        let mut session = resilient_session(client, true).await;
        session.resilience = None;
        for seconds in [172800, 5] {
            assert!(
                session
                    .begin_turn(sample_turn_request(), None)
                    .await
                    .is_err()
            );
            assert_eq!(session.retry_after(), Some(Duration::from_secs(seconds)));
        }
        session
            .begin_turn(sample_turn_request(), None)
            .await
            .unwrap();
        assert_eq!(session.retry_after(), None);
    }

    #[tokio::test]
    async fn dropped_replay_poll_resumes_the_same_reservation() {
        use futures_util::FutureExt;
        // A server hint guarantees a pending wait even if local jitter is zero.
        let limited = br#"{"error":{"details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"0.02s"}]}}"#;
        let client = Arc::new(SequenceClient::new(vec![
            ok_response(PARTIAL),
            status_response(StatusCode::TOO_MANY_REQUESTS, limited),
            ok_response(COMPLETE),
        ]));
        let mut session = resilient_session(client.clone(), true).await;
        session.resilience = Some(fast_resilience(2));
        let mut turn = session
            .begin_turn(sample_turn_request(), None)
            .await
            .unwrap();
        for _ in 0..2 {
            assert!(matches!(
                turn.next_event(None).await.unwrap(),
                Some(ModelTurnEvent::Delta(_))
            ));
        }
        assert!(turn.next_event(None).now_or_never().is_none());
        assert!(matches!(
            turn.next_event(None).await.unwrap(),
            Some(ModelTurnEvent::ResponseAttemptSuperseded)
        ));
        assert_eq!(client.calls.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn comments_do_not_extend_explicit_attempt_budget() {
        let comments = stream::iter(0..10).then(|_| async {
            resilience_sleep(Duration::from_millis(5)).await;
            Ok(Bytes::from_static(b": ping\n\n"))
        });
        let client = Arc::new(SequenceClient::new(vec![Ok(HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            "https://example.test".into(),
            Box::pin(comments),
        ))]));
        let config = GeminiConfig::new("k", "gemini-2.5-flash")
            .unwrap()
            .with_resilience(ResilienceConfig {
                max_retries: 0,
                attempt_timeout: Some(Duration::from_millis(20)),
                ..ResilienceConfig::unbounded()
            });
        let mut session = GeminiAdapter::with_client(config, Http::from_arc(client))
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let mut turn = session
            .begin_turn(sample_turn_request(), None)
            .await
            .unwrap();
        let err = turn.next_event(None).await.unwrap_err();
        let failure = err.provider_failure().unwrap();
        assert_eq!(failure.reason, ProviderFailureReason::RetryExhausted);
        assert_eq!(
            failure.last_attempt_reason,
            Some(ProviderFailureReason::AttemptTimeout)
        );
    }

    #[tokio::test]
    async fn comments_keep_stream_alive() {
        use futures_util::StreamExt;
        let comments = stream::iter(0..10).then(|_| async {
            resilience_sleep(Duration::from_millis(5)).await;
            Ok(Bytes::from_static(b": ping\n\n"))
        });
        let body = comments.chain(stream::once(async { Ok(Bytes::from_static(COMPLETE)) }));
        let client = Arc::new(SequenceClient::new(vec![Ok(HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            "https://example.test".into(),
            Box::pin(body),
        ))]));
        let mut session = resilient_session(client.clone(), true).await;
        let mut turn = session
            .begin_turn(sample_turn_request(), None)
            .await
            .unwrap();
        assert!(turn.next_event(None).await.unwrap().is_some());
        assert_eq!(client.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn authentication_timeouts_share_the_retry_limit() {
        struct TimeoutAuth(Arc<AtomicUsize>, bool);
        #[async_trait]
        impl AuthenticationProvider for TimeoutAuth {
            async fn authenticate(
                &self,
                previous: Option<&AuthenticationAttempt>,
            ) -> Result<AuthenticationAttempt, HttpError> {
                if self.1 && previous.is_none() {
                    return Ok(AuthenticationAttempt::stateless(HeaderMap::new()));
                }
                self.0.fetch_add(1, Ordering::SeqCst);
                Err(HttpError::Timeout {
                    operation: "authentication",
                    timeout: Duration::ZERO,
                })
            }
        }
        for (retries, refresh) in [(0, false), (1, false), (0, true), (1, true)] {
            let calls = Arc::new(AtomicUsize::new(0));
            let client = Arc::new(SequenceClient::new(vec![status_response(
                StatusCode::UNAUTHORIZED,
                b"",
            )]));
            let mut session = resilient_session(client, true).await;
            let observations = Arc::new(Mutex::new(Vec::new()));
            let capture = observations.clone();
            session.client = session
                .client
                .with_retry_observer(move |event| capture.lock().unwrap().push(event));
            session.authentication = Authentication::new(TimeoutAuth(calls.clone(), refresh));
            session.resilience = Some(fast_resilience(retries));
            let Err(error) = session.begin_turn(sample_turn_request(), None).await else {
                panic!("expected authentication timeout")
            };
            assert_eq!(
                error.provider_failure().unwrap().reason,
                ProviderFailureReason::RetryExhausted
            );
            assert_eq!(calls.load(Ordering::SeqCst), retries + 1);
            let events = observations.lock().unwrap();
            assert_eq!(events.len(), usize::from(refresh));
            if refresh {
                assert_eq!(events[0].retry_number, None);
                assert!(
                    matches!(&events[0].cause, RetryCause::HttpRejection(r) if r.status == StatusCode::UNAUTHORIZED)
                );
            }
        }
    }

    #[tokio::test]
    async fn replenishing_quota_retries_without_hint() {
        let quota = br#"{"error":{"status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"description":"requests per minute"}]}]}}"#;
        for policy in [fast_resilience(1), ResilienceConfig::unbounded()] {
            let client = Arc::new(SequenceClient::new(vec![
                status_response(StatusCode::TOO_MANY_REQUESTS, quota),
                ok_response(COMPLETE),
            ]));
            let mut session = resilient_session(client.clone(), true).await;
            session.resilience = Some(policy);
            session
                .begin_turn(sample_turn_request(), None)
                .await
                .unwrap();
            assert_eq!(client.calls.load(Ordering::SeqCst), 2);
        }
    }

    async fn all_rejections_session(
        client: Arc<SequenceClient>,
        config: GeminiConfig,
    ) -> GeminiSession {
        let http = Http::from_arc(client).with_retry_policy(HttpRetryPolicy::AllRejections);
        GeminiAdapter::with_client(config, http)
            .start_session(SessionConfig::new("s1"))
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn all_rejections_cannot_switch_accounts_on_401() {
        struct Switch;
        #[async_trait]
        impl AuthenticationProvider for Switch {
            async fn authenticate(
                &self,
                previous: Option<&AuthenticationAttempt>,
            ) -> Result<AuthenticationAttempt, HttpError> {
                let binding = if previous.is_some() {
                    "second"
                } else {
                    "first"
                };
                Ok(AuthenticationAttempt::stateless(HeaderMap::new()).with_binding(binding))
            }
        }
        let config = GeminiConfig::new("unused", "gemini-2.5-flash")
            .unwrap()
            .with_resilience(fast_resilience(1))
            .with_authentication_provider(Switch);
        let client = Arc::new(SequenceClient::new(vec![status_response(
            StatusCode::UNAUTHORIZED,
            b"",
        )]));
        let mut session = all_rejections_session(client.clone(), config).await;
        let error = session
            .begin_turn(sample_turn_request(), None)
            .await
            .err()
            .unwrap();
        assert_eq!(
            error.provider_failure().unwrap().reason,
            ProviderFailureReason::Authentication
        );
        assert_eq!(client.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn all_rejections_refreshes_each_rejected_grant_only_with_a_retry_slot() {
        for retries in [0, 1] {
            let config = GeminiConfig::new("unused", "gemini-2.5-flash")
                .unwrap()
                .with_resilience(fast_resilience(retries))
                .with_authentication_provider(RefreshAuth(AtomicUsize::new(0)));
            let client = Arc::new(SequenceClient::new(vec![
                status_response(StatusCode::UNAUTHORIZED, b""),
                status_response(StatusCode::UNAUTHORIZED, b""),
                ok_response(COMPLETE),
            ]));
            let mut session = all_rejections_session(client.clone(), config).await;
            let result = session.begin_turn(sample_turn_request(), None).await;
            if retries == 0 {
                let Err(error) = result else {
                    panic!("expected exhausted retries")
                };
                let failure = error.provider_failure().unwrap();
                assert_eq!(failure.reason, ProviderFailureReason::RetryExhausted);
                assert_eq!(failure.upstream.http_status, Some(401));
            } else {
                result.unwrap();
                assert_eq!(
                    client.captured_headers.lock().unwrap()[2]["authorization"],
                    "Bearer tok-2"
                );
            }
        }
    }

    #[tokio::test]
    async fn cancellation_during_rejection_inspection_keeps_latest_status() {
        let controller = CancellationController::new();
        let checkpoint = controller.handle().checkpoint();
        let client = Arc::new(SequenceClient::new(vec![
            status_response(StatusCode::BAD_GATEWAY, b""),
            Ok(HttpResponse::new(
                StatusCode::FORBIDDEN,
                HeaderMap::new(),
                "https://example.test".into(),
                Box::pin(stream::once(async move {
                    controller.interrupt();
                    std::future::pending().await
                })),
            )),
        ]));
        let config = GeminiConfig::new("k", "gemini-2.5-flash")
            .unwrap()
            .with_resilience(fast_resilience(2));
        let mut session = all_rejections_session(client, config).await;
        let events = Arc::new(Mutex::new(Vec::new()));
        let capture = events.clone();
        session.set_retry_observer(Some(Arc::new(move |event| {
            capture.lock().unwrap().push(event)
        })));
        assert!(matches!(
            session
                .begin_turn(sample_turn_request(), Some(&checkpoint))
                .await,
            Err(LoopError::Cancelled)
        ));
        assert!(
            matches!(events.lock().unwrap().last(), Some(ProviderRetryEvent::Stopped(failure)) if failure.upstream.http_status == Some(403))
        );
    }

    #[tokio::test]
    async fn observes_scheduled_and_terminal_rejections() {
        let client = Arc::new(SequenceClient::new(vec![
            status_response(
                StatusCode::SERVICE_UNAVAILABLE,
                br#"{"error":{"status":"UNAVAILABLE"}}"#,
            ),
            status_response(
                StatusCode::FORBIDDEN,
                br#"{"error":{"status":"PERMISSION_DENIED"}}"#,
            ),
        ]));
        let events = Arc::new(Mutex::new(Vec::new()));
        let capture = events.clone();
        let http = Http::from_arc(client)
            .with_retry_observer(move |event| capture.lock().unwrap().push(event));
        let config = GeminiConfig::new("k", "gemini-2.5-flash")
            .unwrap()
            .with_resilience(fast_resilience(1));
        let mut session = GeminiAdapter::with_client(config, http)
            .start_session(SessionConfig::new("s1"))
            .await
            .unwrap();
        assert!(
            session
                .begin_turn(sample_turn_request(), None)
                .await
                .is_err()
        );
        let events = events.lock().unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].retry_number, Some(0));
        assert!(events[0].delay.is_some());
        assert!(
            matches!(&events[0].cause, RetryCause::HttpRejection(r) if r.status == StatusCode::SERVICE_UNAVAILABLE && r.classification == Some("service_unavailable_error"))
        );
        assert_eq!(events[1].retry_number, None);
        assert_eq!(events[1].delay, None);
        assert!(
            matches!(&events[1].cause, RetryCause::HttpRejection(r) if r.status == StatusCode::FORBIDDEN && r.error_type == Some("permission_denied"))
        );
    }

    #[tokio::test]
    async fn unreadable_rejection_body_keeps_retry_after() {
        let mut headers = HeaderMap::new();
        headers.insert("retry-after", HeaderValue::from_static("0.025"));
        let client = Arc::new(SequenceClient::new(vec![
            Ok(HttpResponse::new(
                StatusCode::FORBIDDEN,
                headers,
                "https://example.test".into(),
                Box::pin(stream::once(async {
                    Err(HttpError::Other("body unavailable".into()))
                })),
            )),
            ok_response(COMPLETE),
        ]));
        let config = GeminiConfig::new("k", "gemini-2.5-flash")
            .unwrap()
            .with_resilience(fast_resilience(1));
        let mut session = all_rejections_session(client.clone(), config).await;
        let events = Arc::new(Mutex::new(Vec::new()));
        let capture = events.clone();
        session.set_retry_observer(Some(Arc::new(move |event| {
            capture.lock().unwrap().push(event)
        })));
        session
            .begin_turn(sample_turn_request(), None)
            .await
            .unwrap();
        assert!(
            matches!(events.lock().unwrap().first(), Some(ProviderRetryEvent::Scheduled(progress)) if progress.next_delay == Duration::from_millis(25))
        );
        assert_eq!(client.calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn all_rejections_retries_quota_and_arbitrary_status_with_native_hint() {
        let quota = br#"{"error":{"status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaValue":"0"}]},{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"0.025s"}]}}"#;
        let client = Arc::new(SequenceClient::new(vec![
            status_response(StatusCode::TOO_MANY_REQUESTS, quota),
            status_response(StatusCode::from_u16(530).unwrap(), b"gateway"),
            status_response(
                StatusCode::BAD_REQUEST,
                br#"{"error":{"status":"INVALID_ARGUMENT"}}"#,
            ),
            ok_response(COMPLETE),
        ]));
        let config = GeminiConfig::new("k", "gemini-2.5-flash")
            .unwrap()
            .with_resilience(fast_resilience(3));
        let mut session = all_rejections_session(client.clone(), config).await;
        let events = Arc::new(Mutex::new(Vec::new()));
        let capture = events.clone();
        session.set_retry_observer(Some(Arc::new(move |event| {
            capture.lock().unwrap().push(event)
        })));
        let mut turn = session
            .begin_turn(sample_turn_request(), None)
            .await
            .unwrap();
        while turn.next_event(None).await.unwrap().is_some() {}
        let events = events.lock().unwrap();
        assert!(
            matches!(events.first(), Some(ProviderRetryEvent::Scheduled(progress))
            if progress.next_delay == Duration::from_millis(25)
            && progress.upstream.code == UpstreamErrorKind::InsufficientQuota)
        );
        assert!(
            matches!(events.last(), Some(ProviderRetryEvent::Succeeded { accounting, .. }) if accounting.attempts == 4)
        );
    }

    #[tokio::test]
    async fn all_rejections_requires_resilience_and_obeys_retry_limit() {
        for retries in [None, Some(1)] {
            let mut config = GeminiConfig::new("k", "gemini-2.5-flash").unwrap();
            if let Some(max) = retries {
                config = config.with_resilience(fast_resilience(max));
            }
            let denied = br#"{"error":{"status":"PERMISSION_DENIED"}}"#;
            let client = Arc::new(SequenceClient::new(vec![
                status_response(StatusCode::FORBIDDEN, denied),
                status_response(StatusCode::FORBIDDEN, denied),
                ok_response(COMPLETE),
            ]));
            let mut session = all_rejections_session(client.clone(), config).await;
            let Err(error) = session.begin_turn(sample_turn_request(), None).await else {
                panic!("expected rejection");
            };
            let failure = error.provider_failure().unwrap();
            assert_eq!(failure.upstream.http_status, Some(403));
            assert_eq!(
                failure.reason,
                if retries.is_some() {
                    ProviderFailureReason::RetryExhausted
                } else {
                    ProviderFailureReason::Authentication
                }
            );
            assert_eq!(
                client.calls.load(Ordering::SeqCst),
                1 + retries.unwrap_or_default()
            );
        }
    }

    #[tokio::test]
    async fn all_rejections_preserves_context_compaction_on_reopen() {
        let overflow = br#"{"error":{"code":400,"status":"INVALID_ARGUMENT","message":"The input token count (2000000) exceeds the maximum number of tokens allowed (1048576). SECRET-PROMPT"}}"#;
        let client = Arc::new(SequenceClient::new(vec![
            ok_response(b""),
            status_response(StatusCode::from_u16(530).unwrap(), b"gateway"),
            status_response(StatusCode::BAD_REQUEST, overflow),
            ok_response(COMPLETE),
        ]));
        let config = GeminiConfig::new("k", "gemini-2.5-flash")
            .unwrap()
            .with_resilience(fast_resilience(3));
        let mut session = all_rejections_session(client.clone(), config).await;
        let mut turn = session
            .begin_turn(sample_turn_request(), None)
            .await
            .unwrap();
        let error = turn.next_event(None).await.unwrap_err();
        assert_eq!(
            error.provider_failure().unwrap().upstream.code,
            UpstreamErrorKind::ContextLengthExceeded
        );
        assert!(!format!("{error:?}").contains("SECRET-PROMPT"));
        assert_eq!(client.calls.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn transient_policy_stops_on_zero_quota_despite_hint() {
        let quota = br#"{"error":{"status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"RequestsPerMinute","quotaValue":"0"}]},{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"0s"}]}}"#;
        let client = Arc::new(SequenceClient::new(vec![status_response(
            StatusCode::TOO_MANY_REQUESTS,
            quota,
        )]));
        let mut session = resilient_session(client.clone(), true).await;
        session.client = session
            .client
            .clone()
            .with_retry_policy(HttpRetryPolicy::Transient);
        let Err(error) = session.begin_turn(sample_turn_request(), None).await else {
            panic!("expected quota error")
        };
        assert_eq!(
            error.provider_failure().unwrap().upstream.code,
            UpstreamErrorKind::InsufficientQuota
        );
        assert_eq!(client.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn transient_policy_stops_on_structured_quota_failure() {
        let quota = br#"{"error":{"status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure"}]}}"#;
        let client = Arc::new(SequenceClient::new(vec![status_response(
            StatusCode::TOO_MANY_REQUESTS,
            quota,
        )]));
        let mut session = resilient_session(client.clone(), true).await;
        session.client = session
            .client
            .clone()
            .with_retry_policy(HttpRetryPolicy::Transient);
        let Err(error) = session.begin_turn(sample_turn_request(), None).await else {
            panic!("expected quota error")
        };
        assert_eq!(
            error.provider_failure().unwrap().upstream.code,
            UpstreamErrorKind::InsufficientQuota
        );
        assert_eq!(client.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn cancellation_finalizes_retry_observer() {
        let controller = CancellationController::new();
        let checkpoint = controller.handle().checkpoint();
        controller.interrupt();

        let events = Arc::new(Mutex::new(Vec::new()));
        let capture = events.clone();

        let client = Arc::new(SequenceClient::new(vec![]));
        let config = GeminiConfig::new("k", "gemini-2.5-flash").unwrap();
        let adapter = GeminiAdapter::with_client(config, Http::from_arc(client));
        let mut session = adapter
            .start_session(SessionConfig::new("s1"))
            .await
            .unwrap();
        session.set_retry_observer(Some(Arc::new(move |ev| {
            capture.lock().unwrap().push(ev);
        })));

        let err = match session
            .begin_turn(sample_turn_request(), Some(&checkpoint))
            .await
        {
            Err(e) => e,
            Ok(_) => panic!("expected cancellation"),
        };
        assert!(matches!(err, LoopError::Cancelled));
        let observed = events.lock().unwrap();
        assert!(matches!(
            observed.last().unwrap(),
            ProviderRetryEvent::Stopped(f) if f.reason == ProviderFailureReason::Cancelled && f.route == ProviderRoute::Gemini
        ));
    }

    #[test]
    fn provider_and_model_identity_match_conventions() {
        let cfg = GeminiConfig::new("k", "gemini-2.5-pro").unwrap();
        let adapter = GeminiAdapter::new(cfg).unwrap();
        assert_eq!(adapter.provider_name(), Some("gemini"));
        let _ = json!({});
    }

    #[tokio::test]
    async fn rejects_incomplete_sse_even_when_resilience_is_disabled() {
        let incomplete = Ok(HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            "https://example.test".into(),
            Box::pin(stream::once(async {
                Ok(Bytes::from_static(
                    br#"data: {"candidates":[{"content":{"role":"model","parts":[{"text":"cut off"}]}}]}

"#,
                ))
            })),
        ));
        let client = Arc::new(SequenceClient::new(vec![incomplete]));
        let config = GeminiConfig::new("k", "gemini-2.5-flash").unwrap();
        let adapter = GeminiAdapter::with_client(config, Http::from_arc(client));
        let mut session = adapter
            .start_session(SessionConfig::new("s1"))
            .await
            .unwrap();
        let mut turn = session
            .begin_turn(sample_turn_request(), None)
            .await
            .unwrap();
        loop {
            match turn.next_event(None).await {
                Ok(Some(ModelTurnEvent::Finished(_))) => {
                    panic!("incomplete stream must not emit Finished")
                }
                Ok(Some(_)) => continue,
                Ok(None) => panic!("incomplete stream must not succeed on EOF"),
                Err(_) => break,
            }
        }
    }

    #[tokio::test]
    async fn buffered_logical_deadline_preserves_retry_budget_reason() {
        struct SlowBodyClient;

        #[async_trait]
        impl HttpClient for SlowBodyClient {
            async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
                Ok(HttpResponse::new(
                    StatusCode::OK,
                    HeaderMap::new(),
                    request.url,
                    Box::pin(stream::once(async {
                        agentkit_http::sleep(Duration::from_millis(80)).await;
                        Ok(Bytes::from_static(b"{}"))
                    })),
                ))
            }
        }

        let config = GeminiConfig::new("k", "gemini-2.5-flash")
            .unwrap()
            .with_streaming(false)
            .with_resilience(ResilienceConfig {
                max_retries: 0,
                retry_budget: Duration::from_millis(20),
                attempt_timeout: Some(Duration::from_secs(5)),
                stream_idle_timeout: Some(Duration::from_secs(5)),
                initial_backoff: Duration::from_millis(1),
                max_backoff: Duration::from_millis(5),
            });
        let adapter = GeminiAdapter::with_client(config, Http::from_arc(Arc::new(SlowBodyClient)));
        let mut session = adapter
            .start_session(SessionConfig::new("s1"))
            .await
            .unwrap();
        let err = match session.begin_turn(sample_turn_request(), None).await {
            Err(e) => e,
            Ok(_) => panic!("expected retry budget timeout"),
        };
        assert_eq!(
            err.provider_failure().unwrap().reason,
            ProviderFailureReason::RetryBudget
        );
    }

    #[tokio::test]
    async fn replays_pre_output_stream_cut_off_inside_sse_frame() {
        let mid_json = Ok(HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            "https://example.test".into(),
            Box::pin(stream::once(async {
                Ok(Bytes::from_static(b"data: {\"candidates\":[{\"content\":"))
            })),
        ));
        let complete = ok_response(
            br#"data: {"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]}

"#,
        );
        let client = Arc::new(SequenceClient::new(vec![mid_json, complete]));
        let config = GeminiConfig::new("k", "gemini-2.5-flash")
            .unwrap()
            .with_resilience(fast_resilience(2));
        let adapter = GeminiAdapter::with_client(config, Http::from_arc(client.clone()));
        let mut session = adapter
            .start_session(SessionConfig::new("s1"))
            .await
            .unwrap();
        let mut turn = session
            .begin_turn(sample_turn_request(), None)
            .await
            .unwrap();
        let mut finished = false;
        while let Some(ev) = turn.next_event(None).await.unwrap() {
            if matches!(ev, ModelTurnEvent::Finished(_)) {
                finished = true;
            }
        }
        assert!(finished);
        assert_eq!(client.calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn invalid_credential_header_maps_to_authentication_failure() {
        let client = Arc::new(SequenceClient::new(vec![]));
        let config = GeminiConfig::new("bad\nkey", "gemini-2.5-flash").unwrap();
        let adapter = GeminiAdapter::with_client(config, Http::from_arc(client));
        let mut session = adapter
            .start_session(SessionConfig::new("s1"))
            .await
            .unwrap();
        let err = match session.begin_turn(sample_turn_request(), None).await {
            Err(e) => e,
            Ok(_) => panic!("expected auth error"),
        };
        assert_eq!(
            err.provider_failure().unwrap().reason,
            ProviderFailureReason::Authentication
        );
    }

    #[tokio::test]
    async fn recovered_401_does_not_label_subsequent_transport_failure() {
        let client = Arc::new(SequenceClient::new(vec![
            status_response(
                StatusCode::UNAUTHORIZED,
                br#"{"error":{"code":401,"status":"UNAUTHENTICATED"}}"#,
            ),
            Err(HttpError::request(std::io::Error::other(
                "connection reset",
            ))),
        ]));
        let config = GeminiConfig::new("k", "gemini-2.5-flash")
            .unwrap()
            .with_streaming(false);
        let adapter = GeminiAdapter::with_client(config, Http::from_arc(client));
        let mut session = adapter
            .start_session(SessionConfig::new("s1"))
            .await
            .unwrap();
        let err = match session.begin_turn(sample_turn_request(), None).await {
            Err(e) => e,
            Ok(_) => panic!("expected transport error"),
        };
        let failure = *err.provider_failure().unwrap();
        assert_eq!(failure.reason, ProviderFailureReason::Transport);
        assert_eq!(failure.upstream.http_status, None);
        assert_eq!(failure.upstream.error_type, UpstreamErrorKind::Unknown);
    }

    #[tokio::test]
    async fn inspected_error_bodies_count_toward_wire_byte_limits() {
        let client = Arc::new(SequenceClient::new(vec![status_response(
            StatusCode::TOO_MANY_REQUESTS,
            b"0123456789abcdef0123456789abcdef",
        )]));
        let config = GeminiConfig::new("k", "gemini-2.5-flash")
            .unwrap()
            .with_resilience(fast_resilience(2))
            .with_limits(GeminiLimits {
                max_request_bytes: 1024 * 1024,
                max_attempt_bytes: 16,
                max_wire_bytes: 16,
            });
        let adapter = GeminiAdapter::with_client(config, Http::from_arc(client));
        let mut session = adapter
            .start_session(SessionConfig::new("s1"))
            .await
            .unwrap();
        let err = match session.begin_turn(sample_turn_request(), None).await {
            Err(e) => e,
            Ok(_) => panic!("expected byte limit failure"),
        };
        let failure = *err.provider_failure().unwrap();
        assert_eq!(failure.reason, ProviderFailureReason::Protocol);
        assert_eq!(
            failure.last_attempt_reason,
            Some(ProviderFailureReason::HttpStatus)
        );
        assert_eq!(failure.upstream.http_status, Some(429));
    }

    #[tokio::test]
    async fn deadline_during_backoff_emits_terminal_rejection_with_support_ids() {
        let mut headers = HeaderMap::new();
        headers.insert("retry-after", HeaderValue::from_static("60"));
        headers.insert("x-request-id", HeaderValue::from_static("req_123"));
        headers.insert("x-amzn-requestid", HeaderValue::from_static("aws_123"));
        let response = HttpResponse::new(
            StatusCode::TOO_MANY_REQUESTS,
            headers,
            "https://example.test".into(),
            Box::pin(stream::empty()),
        );
        let client = Arc::new(SequenceClient::new(vec![Ok(response)]));
        let config = GeminiConfig::new("k", "gemini-2.5-flash")
            .unwrap()
            .with_resilience(ResilienceConfig {
                retry_budget: Duration::from_millis(80),
                ..fast_resilience(1)
            });
        let mut session = all_rejections_session(client.clone(), config).await;
        let observations = Arc::new(Mutex::new(Vec::new()));
        let capture = observations.clone();
        session.client = session
            .client
            .with_retry_observer(move |event| capture.lock().unwrap().push(event));
        let Err(err) = session.begin_turn(sample_turn_request(), None).await else {
            panic!("expected retry budget timeout")
        };
        assert_eq!(
            err.provider_failure().unwrap().reason,
            ProviderFailureReason::RetryBudget
        );
        assert_eq!(client.calls.load(Ordering::SeqCst), 1);
        let events = observations.lock().unwrap();
        assert_eq!(events.len(), 2);
        assert!(events[0].retry_number.is_some());
        assert_eq!(events[1].retry_number, None);
        assert_eq!(events[1].delay, None);
        assert_eq!(events[1].cause, events[0].cause);
        let RetryCause::HttpRejection(rejection) = &events[1].cause else {
            panic!("expected terminal rejection")
        };
        assert_eq!(rejection.status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            rejection.error_type,
            UpstreamErrorKind::RateLimitExceeded.diagnostic_label()
        );
        assert_eq!(rejection.provider_request_id.as_deref(), Some("req_123"));
        assert_eq!(rejection.aws_request_id.as_deref(), Some("aws_123"));
    }

    #[tokio::test]
    async fn expired_preflight_after_refresh_keeps_original_rejection() {
        let mut headers = HeaderMap::new();
        headers.insert("x-request-id", HeaderValue::from_static("req_refresh"));
        let client = Arc::new(SequenceClient::new(vec![Ok(HttpResponse::new(
            StatusCode::UNAUTHORIZED,
            headers,
            "https://example.test".into(),
            Box::pin(stream::empty()),
        ))]));
        let budget = Duration::from_millis(80);
        let config = GeminiConfig::new("k", "gemini-2.5-flash")
            .unwrap()
            .with_authentication_provider(RefreshAuth(AtomicUsize::new(0)))
            .with_resilience(ResilienceConfig {
                retry_budget: budget,
                ..fast_resilience(0)
            });
        let mut session = all_rejections_session(client.clone(), config).await;
        let observations = Arc::new(Mutex::new(Vec::new()));
        let capture = observations.clone();
        session.client = session.client.with_retry_observer(move |event| {
            // The zero-delay observation follows refresh but precedes resend preflight.
            if event.retry_number == Some(0) {
                std::thread::sleep(budget);
            }
            capture.lock().unwrap().push(event);
        });
        let Err(err) = session.begin_turn(sample_turn_request(), None).await else {
            panic!("expected preflight timeout")
        };
        assert_eq!(
            err.provider_failure().unwrap().reason,
            ProviderFailureReason::RetryBudget
        );
        assert_eq!(client.calls.load(Ordering::SeqCst), 1);
        let events = observations.lock().unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].retry_number, Some(0));
        assert_eq!(events[1].retry_number, None);
        assert_eq!(events[1].cause, events[0].cause);
        let RetryCause::HttpRejection(rejection) = &events[1].cause else {
            panic!("expected terminal rejection")
        };
        assert_eq!(rejection.status, StatusCode::UNAUTHORIZED);
        assert_eq!(
            rejection.provider_request_id.as_deref(),
            Some("req_refresh")
        );
    }

    #[tokio::test]
    async fn failed_refresh_after_401_retains_http_401_status() {
        struct FailingRefresh {
            fail_next: AtomicBool,
        }

        #[async_trait]
        impl AuthenticationProvider for FailingRefresh {
            async fn authenticate(
                &self,
                previous: Option<&AuthenticationAttempt>,
            ) -> Result<AuthenticationAttempt, HttpError> {
                if previous.is_some() && self.fail_next.swap(true, Ordering::SeqCst) {
                    return Err(HttpError::Other("refresh failed".into()));
                }
                Ok(AuthenticationAttempt::stateless(HeaderMap::new()))
            }
        }

        for budgeted in [false, true] {
            let responses = ["req_first", "req_second"]
                .into_iter()
                .map(|id| {
                    let mut headers = HeaderMap::new();
                    headers.insert("x-request-id", HeaderValue::from_static(id));
                    Ok(HttpResponse::new(
                        StatusCode::UNAUTHORIZED,
                        headers,
                        "https://example.test".into(),
                        Box::pin(stream::once(async {
                            Ok(Bytes::from_static(
                                br#"{"error":{"status":"UNAUTHENTICATED"}}"#,
                            ))
                        })),
                    ))
                })
                .collect();
            let client = Arc::new(SequenceClient::new(responses));
            let config = GeminiConfig::new("unused", "gemini-2.5-flash")
                .unwrap()
                .with_streaming(false)
                .with_resilience(fast_resilience(1))
                .with_authentication_provider(FailingRefresh {
                    fail_next: AtomicBool::new(!budgeted),
                });
            let mut session = all_rejections_session(client.clone(), config).await;
            let observations = Arc::new(Mutex::new(Vec::new()));
            let capture = observations.clone();
            session.client = session
                .client
                .with_retry_observer(move |event| capture.lock().unwrap().push(event));
            let Err(err) = session.begin_turn(sample_turn_request(), None).await else {
                panic!("expected auth failure")
            };
            let failure = err.provider_failure().unwrap();
            assert_eq!(failure.reason, ProviderFailureReason::Authentication);
            assert_eq!(failure.upstream.http_status, Some(401));
            let events = observations.lock().unwrap();
            assert_eq!(
                client.calls.load(Ordering::SeqCst),
                if budgeted { 2 } else { 1 }
            );
            assert_eq!(events.len(), if budgeted { 3 } else { 1 });
            if budgeted {
                assert_eq!(events[0].delay, Some(Duration::ZERO));
                assert_eq!(events[1].retry_number, Some(0));
                assert_eq!(events[1].cause, events[2].cause);
            }
            let terminal = events.last().unwrap();
            assert_eq!(terminal.retry_number, None);
            assert_eq!(terminal.delay, None);
            let RetryCause::HttpRejection(rejection) = &terminal.cause else {
                panic!("expected rejection")
            };
            assert_eq!(rejection.status, StatusCode::UNAUTHORIZED);
            assert_eq!(
                rejection.provider_request_id.as_deref(),
                Some(if budgeted { "req_second" } else { "req_first" })
            );
            assert_eq!(rejection.error_type, Some("unauthorized"));
        }
    }

    #[tokio::test]
    async fn trailing_sse_cut_inside_utf8_after_finish_reason_is_rejected() {
        // Complete chunk with finishReason followed by an incomplete UTF-8 byte sequence at EOF
        let mut raw = br#"data: {"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]},"finishReason":"STOP"}]}

data: {"candidates":[{"content":{"role":"model","parts":[{"text":""#.to_vec();
        raw.extend_from_slice(&[0xE3, 0x81]); // incomplete 3-byte UTF-8 char
        let response = Ok(HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            "https://example.test".into(),
            Box::pin(stream::once(async move { Ok(Bytes::from(raw)) })),
        ));
        let client = Arc::new(SequenceClient::new(vec![response]));
        let config = GeminiConfig::new("k", "gemini-2.5-flash").unwrap();
        let adapter = GeminiAdapter::with_client(config, Http::from_arc(client));
        let mut session = adapter
            .start_session(SessionConfig::new("s1"))
            .await
            .unwrap();
        let mut turn = session
            .begin_turn(sample_turn_request(), None)
            .await
            .unwrap();
        loop {
            match turn.next_event(None).await {
                Ok(Some(ModelTurnEvent::Finished(_))) => {
                    panic!("truncated UTF-8 tail must not emit Finished")
                }
                Ok(Some(_)) => continue,
                Ok(None) => panic!("truncated UTF-8 tail must fail"),
                Err(_) => break,
            }
        }
    }

    #[tokio::test]
    async fn logical_deadline_during_error_body_inspection_preserves_retry_budget_and_status() {
        let response = HttpResponse::new(
            StatusCode::SERVICE_UNAVAILABLE,
            HeaderMap::new(),
            "https://example.test".into(),
            Box::pin(stream::pending()),
        );
        let client = Arc::new(SequenceClient::new(vec![Ok(response)]));
        let resilience = ResilienceConfig {
            retry_budget: Duration::from_millis(80),
            ..fast_resilience(0)
        };
        let config = GeminiConfig::new("k", "gemini-2.5-flash")
            .unwrap()
            .with_resilience(resilience);
        let adapter = GeminiAdapter::with_client(config, Http::from_arc(client));
        let mut session = adapter
            .start_session(SessionConfig::new("s1"))
            .await
            .unwrap();
        let err = match session.begin_turn(sample_turn_request(), None).await {
            Err(e) => e,
            Ok(_) => panic!("expected retry budget timeout"),
        };
        let failure = *err.provider_failure().unwrap();
        assert_eq!(failure.reason, ProviderFailureReason::RetryBudget);
        assert_eq!(failure.upstream.http_status, Some(503));
    }

    #[tokio::test]
    async fn logical_deadline_during_403_rejection_body_preserves_authentication_category() {
        let response = HttpResponse::new(
            StatusCode::FORBIDDEN,
            HeaderMap::new(),
            "https://example.test".into(),
            Box::pin(stream::pending()),
        );
        let client = Arc::new(SequenceClient::new(vec![Ok(response)]));
        let resilience = ResilienceConfig {
            retry_budget: Duration::from_millis(80),
            ..fast_resilience(0)
        };
        let config = GeminiConfig::new("k", "gemini-2.5-flash")
            .unwrap()
            .with_resilience(resilience);
        let adapter = GeminiAdapter::with_client(
            config,
            Http::from_arc(client).with_retry_policy(HttpRetryPolicy::Transient),
        );
        let mut session = adapter
            .start_session(SessionConfig::new("s1"))
            .await
            .unwrap();
        let err = match session.begin_turn(sample_turn_request(), None).await {
            Err(e) => e,
            Ok(_) => panic!("expected retry budget timeout"),
        };
        let failure = *err.provider_failure().unwrap();
        assert_eq!(failure.reason, ProviderFailureReason::RetryBudget);
        assert_eq!(
            failure.last_attempt_reason,
            Some(ProviderFailureReason::Authentication)
        );
        assert_eq!(failure.upstream.http_status, Some(403));
    }

    #[tokio::test]
    async fn byte_limit_during_403_body_preserves_authentication_attempt_category() {
        let client = Arc::new(SequenceClient::new(vec![status_response(
            StatusCode::FORBIDDEN,
            b"0123456789abcdef0123456789abcdef",
        )]));
        let config = GeminiConfig::new("k", "gemini-2.5-flash")
            .unwrap()
            .with_limits(GeminiLimits {
                max_request_bytes: 1024 * 1024,
                max_attempt_bytes: 16,
                max_wire_bytes: 16,
            });
        let adapter = GeminiAdapter::with_client(config, Http::from_arc(client));
        let mut session = adapter
            .start_session(SessionConfig::new("s1"))
            .await
            .unwrap();
        let err = match session.begin_turn(sample_turn_request(), None).await {
            Err(e) => e,
            Ok(_) => panic!("expected byte limit stop"),
        };
        let failure = *err.provider_failure().unwrap();
        assert_eq!(failure.reason, ProviderFailureReason::Protocol);
        assert_eq!(
            failure.last_attempt_reason,
            Some(ProviderFailureReason::Authentication)
        );
        assert_eq!(failure.upstream.http_status, Some(403));
    }
}
