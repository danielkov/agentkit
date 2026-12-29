//! Anthropic Messages API adapter for the agentkit agent loop.
//!
//! This crate implements the agentkit [`ModelAdapter`] directly against
//! Anthropic's `/v1/messages` endpoint. The API is not OpenAI-compatible
//! (different message shape, `system` is top-level, tool results live as
//! content blocks inside user messages, etc.), so the generic completions
//! adapter is not reused.
//!
//! Streaming is on by default: the adapter consumes Anthropic's SSE response
//! and yields `ModelTurnEvent`s as tokens arrive. Call
//! [`AnthropicConfig::with_streaming(false)`] to opt out in favour of a single
//! buffered request.
//!
//! # Quick start
//!
//! ```rust,ignore
//! use agentkit_loop::{Agent, SessionConfig};
//! use agentkit_provider_anthropic::{AnthropicAdapter, AnthropicConfig};
//!
//! #[tokio::main]
//! async fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let config = AnthropicConfig::from_env()?;
//!     let adapter = AnthropicAdapter::new(config)?;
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
mod server_tool;
mod sse;
mod stream;
mod usage;

use std::collections::{BTreeSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use agentkit_core::{SessionId, TurnCancellation};
use agentkit_http::{
    Authentication, AuthenticationAttempt, AuthenticationProvider, BodyStream, Bytes, Http,
    HttpError, HttpRejection, HttpResponse, LogicalDeadline, ResilienceConfig, RetryCause,
    StatusCode, StreamIdleTimer, TruncatedStreamDetector, is_retryable_body_read,
    is_retryable_status, run_bounded, sleep as resilience_sleep,
};
use agentkit_loop::{
    LoopError, ModelAdapter, ModelSession, ModelTurn, ModelTurnEvent,
    ProviderFailureReason as Reason, SessionConfig, TurnRequest,
};
#[cfg(test)]
use async_trait::async_trait;
use futures_util::future::{BoxFuture, Either, select};

use crate::stream::{EventTranslator, SseDecoder};

pub use crate::config::{
    AnthropicApiKey, AnthropicAuthToken, AnthropicConfig, AnthropicMcpServer,
    DEFAULT_ANTHROPIC_VERSION, DEFAULT_ENDPOINT, OutputEffort, OutputFormat, ServiceTier,
    ThinkingConfig, ToolChoice,
};
pub use crate::error::AnthropicError;
pub use crate::server_tool::{
    BashCodeExecutionTool, CodeExecutionTool, DEFAULT_BASH_EXECUTION_VERSION,
    DEFAULT_CODE_EXECUTION_VERSION, DEFAULT_TEXT_EDITOR_EXECUTION_VERSION,
    DEFAULT_WEB_FETCH_VERSION, DEFAULT_WEB_SEARCH_VERSION, RawServerTool, ServerTool,
    ServerToolHandle, TextEditorCodeExecutionTool, WebFetchTool, WebSearchTool, boxed,
};

type FailureCallback = dyn Fn(&SessionId, Reason, Option<Reason>) + Send + Sync;

#[derive(Clone, Default)]
struct FailureObserver(Option<(SessionId, Arc<FailureCallback>)>);

impl FailureObserver {
    fn stop(&self, reason: Reason, last: Option<Reason>) {
        if let Some((session, observer)) = &self.0 {
            observer(session, reason, last);
        }
    }

    fn attempt(&self, reason: Reason) {
        self.stop(reason, Some(reason));
    }
}

fn http_reason(error: &HttpError, fallback: Reason) -> Reason {
    match error {
        HttpError::Timeout {
            operation: "logical request retry budget",
            ..
        } => Reason::RetryBudget,
        HttpError::Timeout {
            operation: "response stream idle",
            ..
        } => Reason::IdleTimeout,
        HttpError::Timeout { .. } => Reason::AttemptTimeout,
        _ => fallback,
    }
}

/// Model adapter that connects the agentkit agent loop to the Anthropic
/// Messages API.
#[derive(Clone)]
pub struct AnthropicAdapter {
    failures: Option<Arc<FailureCallback>>,
    client: Http,
    config: Arc<AnthropicConfig>,
}

impl AnthropicAdapter {
    /// Creates a new adapter from the given configuration, building a default
    /// reqwest-backed HTTP client.
    pub fn new(config: AnthropicConfig) -> Result<Self, AnthropicError> {
        let client = reqwest::Client::builder()
            .build()
            .map(Http::new)
            .map_err(|error| AnthropicError::HttpClient(HttpError::request(error)))?;
        Ok(Self::with_client(config, client))
    }

    /// Creates a new adapter using a pre-configured [`Http`] client.
    pub fn with_client(config: AnthropicConfig, client: Http) -> Self {
        Self {
            client,
            config: Arc::new(config),
            failures: None,
        }
    }

    /// Supplements unstructured provider errors with the session ID, a stop reason and, when
    /// known, the last failed HTTP attempt's reason. Called inline; must not block.
    /// Use structured loop errors directly for cancellation and context overflow,
    /// and the HTTP retry observer for rejection metadata. Unclassified errors
    /// (e.g. malformed SSE) do not trigger this callback.
    ///
    /// Reporting transport errors through the loop instead would enable a second
    /// layer of inference recovery after the adapter has finished retrying.
    pub fn with_terminal_failure_observer(
        mut self,
        observer: impl Fn(&SessionId, Reason, Option<Reason>) + Send + Sync + 'static,
    ) -> Self {
        self.failures = Some(Arc::new(observer));
        self
    }

    /// Overrides the configured `x-api-key` or bearer-token authentication.
    pub fn with_authentication(mut self, authentication: impl Into<Authentication>) -> Self {
        Arc::make_mut(&mut self.config).authentication = authentication.into();
        self
    }

    /// Overrides authentication with a custom refresh-capable provider.
    pub fn with_authentication_provider<P: AuthenticationProvider>(self, provider: P) -> Self {
        self.with_authentication(Authentication::new(provider))
    }

    /// Enables request and stream retries and timeouts.
    pub fn with_resilience(mut self, resilience: ResilienceConfig) -> Self {
        Arc::make_mut(&mut self.config).resilience = Some(resilience);
        self
    }
}

/// An active session with the Anthropic Messages API.
pub struct AnthropicSession {
    failures: FailureObserver,
    client: Http,
    config: Arc<AnthropicConfig>,
    authentication: Option<Authentication>,
    resilience: Option<ResilienceConfig>,
    allow_supersession: bool,
    wire_cache: request::WireFragmentCache,
}

/// A turn in progress against the Messages API.
///
/// Either runs in buffered (full-JSON) or streaming (SSE) mode depending on
/// [`AnthropicConfig::streaming`]. The variant is private because the
/// streaming state carries opaque decoder/translator types.
pub struct AnthropicTurn {
    inner: TurnInner,
}

enum TurnInner {
    /// Buffered, non-streaming mode.
    Buffered { events: VecDeque<ModelTurnEvent> },
    /// Live SSE stream in progress. Boxed because [`EventTranslator`] carries
    /// a fairly large state machine and SSE responses are a small fraction of
    /// total turns; keeping the enum compact avoids a ~350B stack cost on the
    /// buffered path.
    Streaming(Box<StreamingState>),
}

#[derive(Clone, Copy, Default)]
struct AttemptHistory {
    last: Option<Reason>,
    exhausted: bool,
}

impl AttemptHistory {
    fn record(&mut self, reason: Reason) {
        // A logical deadline may prevent the resend from even starting.
        if reason != Reason::RetryBudget {
            self.last = Some(reason);
        }
    }
}

type Replacement =
    BoxFuture<'static, Result<(BodyStream, TruncatedStreamDetector, AttemptHistory), LoopError>>;
type StreamReplay = Box<
    dyn FnMut(
            RetryCause,
            Reason,
            AttemptHistory,
            Option<agentkit_loop::ProviderClassification>,
        ) -> Replacement
        + Send,
>;

/// Sanitized classification of an error event, for failures reported after a retry.
fn classify_error_event(data: &str) -> agentkit_loop::ProviderClassification {
    let value = serde_json::from_str::<serde_json::Value>(data).unwrap_or_default();
    let error_type = value
        .pointer("/error/type")
        .filter(|kind| kind.is_string())
        .and_then(|kind| serde_json::from_value(kind.clone()).ok())
        .unwrap_or_default();
    agentkit_loop::ProviderClassification {
        error_type,
        ..Default::default()
    }
}

// Only surface a retryable cause when the adapter has no policy of its own.
fn transport_failure() -> LoopError {
    use agentkit_loop::{ProviderFailure, ProviderFailureReason, ProviderRoute};
    LoopError::ProviderFailure(Box::new(ProviderFailure {
        route: ProviderRoute::Unknown,
        reason: ProviderFailureReason::Transport,
        last_attempt_reason: None,
        upstream: Default::default(),
        accounting: Default::default(),
    }))
}

struct StreamingState {
    history: AttemptHistory,
    failures: FailureObserver,
    body: BodyStream,
    decoder: SseDecoder,
    translator: EventTranslator,
    pending: VecDeque<ModelTurnEvent>,
    eof: bool,
    visible_output: bool,
    allow_supersession: bool,
    has_retry_policy: bool,
    /// Retry any upstream failure in the stream, whatever its classification.
    retry_all: bool,
    idle_timeout: Option<Duration>,
    idle_timer: StreamIdleTimer,
    deadline: Option<LogicalDeadline>,
    integrity: TruncatedStreamDetector,
    replay: Option<StreamReplay>,
    replacement: Option<Replacement>,
}

#[derive(Clone)]
struct ReplayRequest {
    failures: FailureObserver,
    client: Http,
    config: Arc<AnthropicConfig>,
    body: Bytes,
    authentication: Option<Authentication>,
    authentication_attempt: Arc<std::sync::Mutex<Option<AuthenticationAttempt>>>,
    reauthenticated: Arc<AtomicBool>,
    resilience: Option<ResilienceConfig>,
    deadline: Option<LogicalDeadline>,
    started: Instant,
    retries_used: Arc<AtomicUsize>,
    accounting: Arc<std::sync::Mutex<agentkit_loop::RetryAccounting>>,
}

// Keep the sanitized response through inspection, backoff, refresh and send
// preflight. Dropping any of those futures must finalize it exactly once.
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
    fn retryable_status(&self, status: StatusCode) -> bool {
        (self.client.retries_upstream_failures()
            && self.resilience.is_some()
            && !status.is_success())
            || is_retryable_status(status)
            || status.as_u16() == 529
    }

    fn retries_exhausted(&self) -> bool {
        self.resilience.as_ref().is_some_and(|policy| {
            policy.max_retries > 0 && self.retries_used.load(Ordering::SeqCst) >= policy.max_retries
        })
    }

    fn retry_stopped(&self, reason: Reason, last: Option<Reason>) {
        let stop = if reason != Reason::RetryBudget && self.retries_exhausted() {
            Reason::RetryExhausted
        } else {
            reason
        };
        self.failures.stop(stop, last);
    }

    fn report_rejection(&self, status: StatusCode) {
        if self.retryable_status(status) {
            self.retry_stopped(Reason::HttpStatus, Some(Reason::HttpStatus));
        } else {
            self.failures.attempt(Reason::HttpStatus);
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
            .map_err(|_| LoopError::Provider("authentication state lock poisoned".into()))?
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
        let authentication = self
            .authentication
            .as_ref()
            .ok_or_else(|| LoopError::Provider(AnthropicError::MissingCredentials.to_string()))?;
        let last = previous.map(|_| Reason::HttpStatus);
        let operation = if previous.is_some() {
            "reauthentication"
        } else {
            "authentication"
        };
        let attempt = loop {
            match run_bounded(
                authentication.authenticate(previous),
                self.resilience
                    .as_ref()
                    .map(|config| config.attempt_timeout.unwrap_or(Duration::from_secs(30))),
                self.deadline.as_ref(),
                operation,
            )
            .await
            {
                Ok(attempt) => break attempt,
                Err(error) => {
                    if matches!(error, HttpError::Timeout { .. })
                        && let Some(retry_number) = self.reserve_retry()
                    {
                        self.wait_for_retry_delay(self.retry_delay(retry_number, None), last)
                            .await?;
                        continue;
                    }
                    self.failures
                        .stop(http_reason(&error, Reason::Authentication), last);
                    return Err(LoopError::Provider(format!("{operation} failed: {error}")));
                }
            }
        };
        if let Some(previous) = previous
            && self.resilience.is_some()
            && self.client.retries_upstream_failures()
            && previous.binding() != attempt.binding()
        {
            self.failures.stop(Reason::Authentication, last);
            return Err(LoopError::Provider(
                "Anthropic credential binding changed".into(),
            ));
        }
        *self
            .authentication_attempt
            .lock()
            .map_err(|_| LoopError::Provider("authentication state lock poisoned".into()))? =
            Some(attempt.clone());
        Ok(attempt)
    }

    /// Exact sends and completed waits of this logical request so far.
    fn retry_accounting(&self) -> agentkit_loop::RetryAccounting {
        let accounting = *self.lock_accounting();
        agentkit_loop::RetryAccounting {
            elapsed: self.started.elapsed(),
            ..accounting
        }
    }

    fn lock_accounting(&self) -> std::sync::MutexGuard<'_, agentkit_loop::RetryAccounting> {
        // Plain counters stay valid even if a holder panicked.
        self.accounting
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn reserve_retry(&self) -> Option<usize> {
        let maximum = self.resilience.as_ref()?.max_retries;
        self.retries_used
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |used| {
                (used < maximum).then(|| used + 1)
            })
            .ok()
    }

    fn retry_delay(
        &self,
        retry_number: usize,
        headers: Option<&agentkit_http::HeaderMap>,
    ) -> Duration {
        self.resilience
            .as_ref()
            .expect("reserved retry requires resilience")
            .retry_delay(retry_number, headers)
    }

    async fn wait_before_retry(
        &self,
        retry_number: usize,
        cause: RetryCause,
        last: Option<Reason>,
    ) -> Result<(), LoopError> {
        let delay = self.retry_delay(retry_number, None);
        self.client
            .observe_retry(self.started, retry_number, delay, cause);
        self.wait_for_retry_delay(delay, last).await
    }

    async fn wait_for_retry_delay(
        &self,
        delay: Duration,
        last: Option<Reason>,
    ) -> Result<(), LoopError> {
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
        .inspect_err(|_| self.failures.stop(Reason::RetryBudget, last))
        .map_err(|error| LoopError::Provider(format!("retry backoff failed: {error}")))?;
        self.lock_accounting().completed_backoff += delay;
        Ok(())
    }

    async fn execute_attempt(
        &self,
        request: agentkit_http::HttpRequest,
        pending: &mut PendingRejection<'_>,
    ) -> Result<HttpResponse, HttpError> {
        // Header setup is independent of the idle window between SSE chunks.
        let setup = self
            .resilience
            .as_ref()
            .map(|config| config.attempt_timeout.unwrap_or(Duration::from_secs(300)));
        let started = Instant::now();
        let response = run_bounded(
            async {
                // run_bounded checks the logical deadline before polling us.
                pending.rejection = None;
                self.lock_accounting().attempts += 1;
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

    async fn read_response_text(&self, response: HttpResponse) -> Result<String, HttpError> {
        const MAX_PREALLOC: usize = 16 * 1024 * 1024;
        let timeout = self.attempt_timeout();
        let idle = self
            .resilience
            .as_ref()
            .and_then(|config| config.stream_idle_timeout);
        let hint = response
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<usize>().ok())
            .map(|n| n.min(MAX_PREALLOC))
            .unwrap_or(0);
        run_bounded(
            async {
                let mut integrity = TruncatedStreamDetector::from_headers(response.headers());
                let mut body = response.bytes_stream();
                let mut idle_timer = StreamIdleTimer::new();
                let mut bytes = Vec::new();
                while let Some(chunk) = idle_timer
                    .next_chunk(&mut body, idle, self.deadline.as_ref())
                    .await?
                {
                    integrity.observe(&chunk);
                    if !chunk.is_empty() {
                        let next_len = bytes.len().saturating_add(chunk.len());
                        if next_len > bytes.capacity() && hint >= next_len {
                            let target = hint.min(next_len.saturating_mul(2));
                            bytes.reserve_exact(target.saturating_sub(bytes.len()));
                        }
                        bytes.extend_from_slice(&chunk);
                    }
                    drop(chunk);
                }
                if self.resilience.is_some() {
                    integrity.finish()?;
                }
                String::from_utf8(bytes).map_err(|error| {
                    HttpError::Other(format!("invalid UTF-8 in Anthropic response: {error}"))
                })
            },
            timeout,
            self.deadline.as_ref(),
            "HTTP response body",
        )
        .await
    }

    /// Inspect only a complete, bounded HTTP 400 envelope. Failure to inspect is
    /// not evidence of context overflow; never expose the rejection body.
    async fn rejection_error(&self, response: HttpResponse) -> LoopError {
        let mut pending = PendingRejection {
            request: self,
            rejection: None,
        };
        let rejection = pending
            .rejection
            .insert(HttpRejection::from_response(&response));
        let status = response.status();
        let error = self.inspect_rejection(response, rejection).await;
        drop(pending);
        error.unwrap_or_else(|| {
            self.report_rejection(status);
            LoopError::Provider(format!("Anthropic request failed with status {status}"))
        })
    }

    async fn inspect_rejection(
        &self,
        response: HttpResponse,
        rejection: &mut HttpRejection,
    ) -> Option<LoopError> {
        if response.status() != StatusCode::BAD_REQUEST {
            return None;
        }
        let idle = self
            .resilience
            .as_ref()
            .and_then(|config| config.stream_idle_timeout);
        let timeout = self
            .attempt_timeout()
            .unwrap_or(Duration::from_secs(2))
            .min(Duration::from_secs(2));
        let inspect = async {
            let mut body = response.bytes_stream();
            let mut idle_timer = StreamIdleTimer::new();
            let mut bytes = Vec::new();
            while let Some(chunk) = idle_timer
                .next_chunk(&mut body, idle, self.deadline.as_ref())
                .await?
            {
                if bytes.len().saturating_add(chunk.len()) > 64 * 1024 {
                    return Ok(None);
                }
                bytes.extend_from_slice(&chunk);
            }
            let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
                return Ok(None);
            };
            classify_rejection(&value, rejection);
            Ok(context_length_failure(&value, Some(400)))
        };
        match run_bounded(
            inspect,
            Some(timeout),
            self.deadline.as_ref(),
            "HTTP rejection body",
        )
        .await
        {
            Ok(error) => error,
            // Only the logical deadline ends the retry policy. An optional
            // inspection timeout still falls back to the status as before.
            Err(error) if http_reason(&error, Reason::Protocol) == Reason::RetryBudget => {
                self.failures
                    .stop(Reason::RetryBudget, Some(Reason::HttpStatus));
                Some(LoopError::Provider(format!(
                    "Anthropic request failed with status {}",
                    rejection.status
                )))
            }
            Err(_) => None,
        }
    }

    async fn open_response(&self, history: &mut AttemptHistory) -> Result<HttpResponse, LoopError> {
        let mut pending = PendingRejection {
            request: self,
            rejection: None,
        };
        loop {
            let authentication = self.authentication_attempt().await?;
            let mut builder = self
                .client
                .post(&self.config.base_url)
                .header("Content-Type", "application/json")
                .header("anthropic-version", self.config.anthropic_version.as_str());

            let betas = collect_beta_flags(&self.config);
            if !betas.is_empty() {
                builder = builder.header(
                    "anthropic-beta",
                    betas.into_iter().collect::<Vec<_>>().join(","),
                );
            }
            builder = builder.header(
                "User-Agent",
                concat!("agentkit-provider-anthropic/", env!("CARGO_PKG_VERSION")),
            );
            if self.config.streaming {
                builder = builder.header("Accept", "text/event-stream");
            }
            builder = builder.headers(authentication.headers().clone());
            let request = builder.body(self.body.clone()).build().map_err(|error| {
                LoopError::Provider(format!("Anthropic request failed: {error}"))
            })?;

            match self.execute_attempt(request, &mut pending).await {
                Ok(response) => {
                    let status = response.status();
                    if status.is_success() {
                        history.exhausted = self.retries_exhausted();
                        return Ok(response);
                    }
                    history.record(Reason::HttpStatus);
                    if status == StatusCode::UNAUTHORIZED
                        && !self.reauthenticated.swap(true, Ordering::SeqCst)
                    {
                        let rejection = pending
                            .rejection
                            .insert(HttpRejection::from_response(&response));
                        drop(response);
                        self.authenticate(Some(&authentication)).await?;
                        self.client.observe_retry(
                            self.started,
                            self.retries_used.load(Ordering::SeqCst),
                            Duration::ZERO,
                            RetryCause::HttpRejection(rejection.clone()),
                        );
                        continue;
                    }
                    // Anthropic uses 529 for temporary overload.
                    if self.retryable_status(status) {
                        if let Some(retry_number) = self.reserve_retry() {
                            let delay = self.retry_delay(retry_number, Some(response.headers()));
                            let rejection = pending
                                .rejection
                                .insert(HttpRejection::from_response(&response));
                            if let Some(error) = self.inspect_rejection(response, rejection).await {
                                return Err(error);
                            }
                            self.client.observe_retry(
                                self.started,
                                retry_number,
                                delay,
                                RetryCause::HttpRejection(rejection.clone()),
                            );
                            self.wait_for_retry_delay(delay, history.last).await?;
                            // The first 401 gets the original one-shot refresh. Later 401s
                            // must spend a retry slot before replacing the rejected grant.
                            if status == StatusCode::UNAUTHORIZED {
                                self.authenticate(Some(&authentication)).await?;
                            }
                            continue;
                        }
                        if self.client.retries_upstream_failures() && self.resilience.is_some() {
                            return Err(self.rejection_error(response).await);
                        }
                    }
                    return Ok(response);
                }
                Err(error) if error.is_retryable_transport() => {
                    if self.resilience.is_none() {
                        return Err(transport_failure());
                    }
                    let reason = http_reason(&error, Reason::Transport);
                    history.record(reason);
                    if let Some(retry_number) = self.reserve_retry() {
                        self.wait_before_retry(retry_number, RetryCause::Transport, history.last)
                            .await?;
                        continue;
                    }
                    self.retry_stopped(reason, history.last);
                    return Err(LoopError::Provider(format!(
                        "Anthropic request failed: {error}"
                    )));
                }
                Err(error) => {
                    self.failures.attempt(http_reason(&error, Reason::Protocol));
                    return Err(LoopError::Provider(format!(
                        "Anthropic request failed: {error}"
                    )));
                }
            }
        }
    }

    async fn replay_stream(
        &self,
        cause: RetryCause,
        reason: Reason,
        mut history: AttemptHistory,
        upstream: Option<agentkit_loop::ProviderClassification>,
    ) -> Result<(BodyStream, TruncatedStreamDetector, AttemptHistory), LoopError> {
        let retry_number = self.reserve_retry().ok_or_else(|| {
            self.retry_stopped(reason, history.last);
            match upstream {
                Some(upstream) => {
                    LoopError::ProviderFailure(Box::new(agentkit_loop::ProviderFailure {
                        route: Default::default(),
                        reason: Reason::RetryExhausted,
                        last_attempt_reason: Some(Reason::ResponseFailed),
                        upstream,
                        accounting: self.retry_accounting(),
                    }))
                }
                None => LoopError::Provider(
                    "Anthropic stream failed and retry budget is exhausted".into(),
                ),
            }
        })?;
        self.wait_before_retry(retry_number, cause, history.last)
            .await?;
        let response = self.open_response(&mut history).await?;
        if !response.status().is_success() {
            return Err(self.rejection_error(response).await);
        }
        let integrity = TruncatedStreamDetector::from_headers(response.headers());
        Ok((response.bytes_stream(), integrity, history))
    }
}

impl ModelAdapter for AnthropicAdapter {
    type Session = AnthropicSession;

    async fn start_session(&self, config: SessionConfig) -> Result<Self::Session, LoopError> {
        Ok(AnthropicSession {
            failures: FailureObserver(
                self.failures
                    .clone()
                    .map(|callback| (config.session_id, callback)),
            ),
            client: self.client.clone(),
            config: self.config.clone(),
            authentication: Some(self.config.authentication.clone()),
            resilience: self.config.resilience.clone(),
            allow_supersession: config.consumer_capabilities.response_attempt_supersession,
            wire_cache: request::WireFragmentCache::default(),
        })
    }

    fn provider_name(&self) -> Option<&str> {
        Some("anthropic")
    }
}

impl ModelSession for AnthropicSession {
    type Turn = AnthropicTurn;

    async fn begin_turn(
        &mut self,
        turn_request: TurnRequest,
        cancellation: Option<&TurnCancellation>,
    ) -> Result<AnthropicTurn, LoopError> {
        let config = self.config.clone();

        let request_future = async {
            let body =
                request::encode_request_bytes_cached(&config, &turn_request, &mut self.wire_cache)
                    .map(Bytes::from)
                    .map_err(|e| LoopError::Provider(e.to_string()))?;
            let deadline = self
                .resilience
                .as_ref()
                .and_then(ResilienceConfig::logical_deadline);
            let replay_request = ReplayRequest {
                failures: self.failures.clone(),
                client: self.client.clone(),
                config: config.clone(),
                body,
                authentication: self.authentication.clone(),
                authentication_attempt: Arc::new(std::sync::Mutex::new(None)),
                reauthenticated: Arc::new(AtomicBool::new(false)),
                resilience: self.resilience.clone(),
                deadline: deadline.clone(),
                started: Instant::now(),
                retries_used: Arc::new(AtomicUsize::new(0)),
                accounting: Arc::default(),
            };

            let mut history = AttemptHistory::default();
            loop {
                let response = replay_request.open_response(&mut history).await?;
                let status = response.status();
                if status == StatusCode::BAD_REQUEST {
                    return Err(replay_request.rejection_error(response).await);
                }
                if config.streaming && status.is_success() {
                    let integrity = TruncatedStreamDetector::from_headers(response.headers());
                    let idle_timeout = self
                        .resilience
                        .as_ref()
                        .and_then(|resilience| resilience.stream_idle_timeout);
                    let replay = self.resilience.as_ref().and_then(|resilience| {
                        (resilience.max_retries > 0).then(|| {
                            let replay_request = replay_request.clone();
                            Box::new(move |cause, reason, history, upstream| {
                                let replay_request = replay_request.clone();
                                Box::pin(async move {
                                    replay_request
                                        .replay_stream(cause, reason, history, upstream)
                                        .await
                                }) as BoxFuture<'static, _>
                            }) as StreamReplay
                        })
                    });
                    return Ok(AnthropicTurn {
                        inner: TurnInner::Streaming(Box::new(StreamingState {
                            history,
                            failures: self.failures.clone(),
                            body: response.bytes_stream(),
                            decoder: SseDecoder::new(),
                            translator: EventTranslator::new(),
                            pending: VecDeque::new(),
                            eof: false,
                            visible_output: false,
                            allow_supersession: self.allow_supersession,
                            has_retry_policy: self.resilience.is_some(),
                            retry_all: self.resilience.is_some()
                                && self.client.retries_upstream_failures(),
                            idle_timeout,
                            idle_timer: StreamIdleTimer::new(),
                            deadline: deadline.clone(),
                            integrity,
                            replay,
                            replacement: None,
                        })),
                    });
                }

                if !status.is_success() {
                    replay_request.client.observe_rejection(
                        replay_request.started,
                        HttpRejection::from_response(&response),
                    );
                }
                let body_text = match replay_request.read_response_text(response).await {
                    Ok(body) => body,
                    Err(error) if is_retryable_body_read(status, &error) => {
                        if self.resilience.is_none() {
                            return Err(transport_failure());
                        }
                        let reason = http_reason(&error, Reason::Transport);
                        history.record(reason);
                        if let Some(retry_number) = replay_request.reserve_retry() {
                            replay_request
                                .wait_before_retry(
                                    retry_number,
                                    RetryCause::Transport,
                                    history.last,
                                )
                                .await?;
                            continue;
                        }
                        replay_request.retry_stopped(reason, history.last);
                        return Err(LoopError::Provider(format!(
                            "failed to read Anthropic response body: {error}"
                        )));
                    }
                    Err(error) => {
                        if status.is_success() {
                            self.failures.attempt(Reason::Protocol);
                        } else {
                            self.failures.stop(
                                http_reason(
                                    &error,
                                    if error.is_retryable_transport() {
                                        Reason::Transport
                                    } else {
                                        Reason::Protocol
                                    },
                                ),
                                Some(Reason::HttpStatus),
                            );
                        }
                        return Err(LoopError::Provider(format!(
                            "failed to read Anthropic response body: {error}"
                        )));
                    }
                };

                if !status.is_success() {
                    replay_request.report_rejection(status);
                    return Err(LoopError::Provider(format!(
                        "Anthropic request failed with status {status}: {body_text}"
                    )));
                }
                let events = response::build_turn_from_response(&body_text)
                    .map_err(|e| LoopError::Provider(e.to_string()))?;
                return Ok(AnthropicTurn {
                    inner: TurnInner::Buffered { events },
                });
            }
        };

        if let Some(cancellation) = cancellation {
            futures_util::pin_mut!(request_future);
            let cancelled = cancellation.cancelled();
            futures_util::pin_mut!(cancelled);
            match select(cancelled, request_future).await {
                Either::Left((_, _)) => Err(LoopError::Cancelled),
                Either::Right((result, _)) => result,
            }
        } else {
            request_future.await
        }
    }

    fn model_name(&self) -> Option<&str> {
        Some(&self.config.model)
    }

    fn provider_name(&self) -> Option<&str> {
        Some("anthropic")
    }
}

impl ModelTurn for AnthropicTurn {
    async fn next_event(
        &mut self,
        cancellation: Option<&TurnCancellation>,
    ) -> Result<Option<ModelTurnEvent>, LoopError> {
        if cancellation.is_some_and(TurnCancellation::is_cancelled) {
            if let TurnInner::Streaming(state) = &mut self.inner {
                state.replacement = None;
            }
            return Err(LoopError::Cancelled);
        }
        match &mut self.inner {
            TurnInner::Buffered { events } => Ok(events.pop_front()),
            TurnInner::Streaming(state) => {
                if state.replacement.is_none()
                    && let Some(event) = state.pending.pop_front()
                {
                    state.visible_output = true;
                    return Ok(Some(event));
                }
                if let Some(cancellation) = cancellation {
                    {
                        let cancelled = cancellation.cancelled();
                        let next = next_streaming_event(state);
                        futures_util::pin_mut!(cancelled, next);
                        if let Either::Right((result, _)) = select(cancelled, next).await {
                            return result;
                        }
                    }
                    // Explicit cancellation is terminal. A dropped poll alone
                    // leaves the replacement intact for the next event poll.
                    state.replacement = None;
                    Err(LoopError::Cancelled)
                } else {
                    next_streaming_event(state).await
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
            TurnInner::Streaming(state) if state.replacement.is_none() => {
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

async fn next_streaming_event(
    state: &mut StreamingState,
) -> Result<Option<ModelTurnEvent>, LoopError> {
    let StreamingState {
        history,
        failures,
        body,
        decoder,
        translator,
        pending,
        eof,
        visible_output,
        allow_supersession,
        has_retry_policy,
        retry_all,
        idle_timeout,
        idle_timer,
        deadline,
        integrity,
        replay,
        replacement,
    } = state;
    loop {
        // A dropped event poll must not lose a retry reservation or the in-flight request.
        if let Some(future) = replacement {
            let result = future.await;
            *replacement = None;
            (*body, *integrity, *history) = result?;
            *decoder = SseDecoder::new();
            *translator = EventTranslator::new();
            pending.clear();
            *eof = false;
            if std::mem::take(visible_output) {
                return Ok(Some(ModelTurnEvent::ResponseAttemptSuperseded));
            }
        }
        if let Some(event) = pending.pop_front() {
            *visible_output = true;
            return Ok(Some(event));
        }
        if *eof || translator.is_done() {
            return Ok(None);
        }

        let chunk = idle_timer
            .next_chunk(body, *idle_timeout, deadline.as_ref())
            .await;
        let mut reason = match &chunk {
            Err(error) => http_reason(error, Reason::Transport),
            _ => Reason::Transport,
        };
        let mut cause = match &chunk {
            Ok(None) => RetryCause::TruncatedStream,
            Err(error) => RetryCause::from_stream_error(error),
            _ => RetryCause::StreamInterrupted,
        };
        let mut upstream = None;
        let failure = match chunk {
            Ok(Some(bytes)) => {
                integrity.observe(&bytes);
                let records = decoder.feed_bytes(&bytes).map_err(|e| {
                    LoopError::Provider(format!("invalid UTF-8 in Anthropic stream: {e}"))
                });
                // The record limit is local; a resend cannot satisfy it.
                decoder.check_pending_record()?;
                let mut error_event = false;
                let result = records.and_then(|records| {
                    records.iter().try_for_each(|sse| {
                        error_event = sse.name == "error";
                        translator
                            .handle_into(sse, pending)
                            .map(|_| ())
                            .inspect_err(|_| {
                                upstream = error_event.then(|| classify_error_event(&sse.data));
                            })
                    })
                });
                match result {
                    Ok(()) => None,
                    // Never repeat a completed response or a context overflow.
                    Err(error)
                        if !*retry_all
                            || translator.is_done()
                            || error.is_context_length_exceeded() =>
                    {
                        if error_event && error.provider_failure().is_none() {
                            failures.attempt(Reason::ResponseFailed);
                        }
                        return Err(error);
                    }
                    Err(error) => {
                        reason = if error_event {
                            Reason::ResponseFailed
                        } else {
                            Reason::Protocol
                        };
                        cause = RetryCause::ProviderFailure;
                        Some(error)
                    }
                }
            }
            Ok(None) if !*has_retry_policy && !decoder.has_incomplete_utf8() => {
                *eof = true;
                None
            }
            Ok(None) => {
                *eof = true;
                let message = match integrity.finish() {
                    Ok(()) => "Anthropic stream ended before its terminal event".to_owned(),
                    Err(error) => format!("Anthropic stream body error: {error}"),
                };
                Some(LoopError::Provider(message))
            }
            Err(error) if !error.is_retryable_transport() && !*retry_all => {
                failures.attempt(Reason::Protocol);
                return Err(LoopError::Provider(format!(
                    "Anthropic stream body error: {error}"
                )));
            }
            Err(_) if !*has_retry_policy => return Err(transport_failure()),
            Err(error) => Some(LoopError::Provider(format!(
                "Anthropic stream body error: {error}"
            ))),
        };

        let Some(failure) = failure else {
            continue;
        };
        history.record(reason);
        let Some(reopen) = replay else {
            failures.stop(reason, history.last);
            return Err(failure);
        };
        if *visible_output && !*allow_supersession {
            let stop = if reason == Reason::RetryBudget {
                reason
            } else if history.exhausted {
                Reason::RetryExhausted
            } else {
                Reason::ReplayUnsafe
            };
            failures.stop(stop, history.last);
            return Err(failure);
        }
        // Release the failed connection before waiting for another one.
        *body = Box::pin(futures_util::stream::empty());
        *replacement = Some(reopen(cause, reason, *history, upstream));
    }
}

fn collect_beta_flags(config: &AnthropicConfig) -> BTreeSet<String> {
    let mut betas: BTreeSet<String> = config.anthropic_beta.iter().cloned().collect();
    for tool in &config.server_tools {
        for flag in tool.beta_flags() {
            betas.insert(flag);
        }
    }
    betas
}

#[cfg(test)]
mod tests {
    use agentkit_core::{CancellationController, FinishReason};
    use agentkit_http::{HeaderMap, HeaderValue, HttpClient, HttpError, HttpRequest, header};
    use bytes::Bytes;
    use futures_util::stream;

    use super::*;

    struct ContextRejection;

    #[async_trait]
    impl HttpClient for ContextRejection {
        async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
            Ok(HttpResponse::new(
                StatusCode::BAD_REQUEST,
                HeaderMap::new(),
                request.url,
                Box::pin(stream::once(async {
                    Ok(Bytes::from_static(br#"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: SECRET-PROMPT"}}"#))
                })),
            ))
        }
    }

    #[tokio::test]
    async fn http_context_rejection_is_typed_for_streaming_and_buffered_requests() {
        for streaming in [false, true] {
            let config = AnthropicConfig::new("key", "model", 1024)
                .unwrap()
                .with_streaming(streaming);
            let (tx, rx) = std::sync::mpsc::channel();
            let http = Http::new(ContextRejection)
                .with_retry_observer(move |event| tx.send(event).unwrap());
            let adapter = AnthropicAdapter::with_client(config, http);
            let mut session = adapter
                .start_session(SessionConfig::new("session"))
                .await
                .unwrap();
            let request = TurnRequest {
                session_id: agentkit_core::SessionId::new("session"),
                turn_id: agentkit_core::TurnId::new("turn"),
                transcript: vec![],
                available_tools: Arc::from([]),
                cache: None,
                metadata: agentkit_core::MetadataMap::new(),
            };
            let error = match session.begin_turn(request, None).await {
                Err(error) => error,
                Ok(_) => panic!("expected rejection"),
            };
            let event = rx.try_recv().unwrap();
            assert_eq!(event.retry_number, None);
            let RetryCause::HttpRejection(rejection) = event.cause else {
                panic!()
            };
            assert_eq!(rejection.classification, Some("context_length_exceeded"));
            assert!(rx.try_recv().is_err());
            assert_eq!(
                error.provider_failure().unwrap().upstream.code,
                agentkit_loop::UpstreamErrorKind::ContextLengthExceeded
            );
            assert!(!format!("{error:?} {error}").contains("SECRET-PROMPT"));
        }
    }

    struct StreamFaults(AtomicUsize);

    #[async_trait]
    impl HttpClient for StreamFaults {
        async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
            use futures_util::StreamExt;
            const START: &str = "event: content_block_start\ndata: {\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
            let text = |value: &str| {
                format!(
                    "{START}event: content_block_delta\ndata: {{\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"{value}\"}}}}\n\n"
                )
            };
            let mut headers = HeaderMap::new();
            let body: BodyStream = match self.0.fetch_add(1, Ordering::SeqCst) {
                0 => Box::pin(stream::iter([
                    Ok(Bytes::from(text("reset"))),
                    Err(HttpError::body(std::io::Error::other("reset"))),
                ])),
                1 => return Err(HttpError::request(std::io::Error::other("open"))),
                2 => {
                    headers.insert(header::CONTENT_LENGTH, HeaderValue::from_static("9999"));
                    Box::pin(stream::iter([
                        Ok(Bytes::from(text("short"))),
                        Ok(Bytes::from_static(b"data: \xf0")),
                    ]))
                }
                3 => {
                    Box::pin(stream::iter([Ok(Bytes::from(text("idle")))]).chain(stream::pending()))
                }
                4 => Box::pin(stream::empty()),
                5 => {
                    let complete = format!(
                        "{}event: content_block_stop\ndata: {{\"index\":0}}\n\nevent: message_stop\ndata: {{}}\n\n",
                        text("🌱")
                    );
                    Box::pin(stream::iter(
                        complete
                            .into_bytes()
                            .into_iter()
                            .map(|b| Ok(Bytes::from(vec![b]))),
                    ))
                }
                _ => panic!("unexpected replay"),
            };
            Ok(HttpResponse::new(
                StatusCode::OK,
                headers,
                request.url,
                body,
            ))
        }
    }

    async fn fault_turn(idle: Option<Duration>) -> AnthropicTurn {
        fault_turn_with_policy(ResilienceConfig {
            stream_idle_timeout: idle,
            initial_backoff: Duration::ZERO,
            max_backoff: Duration::ZERO,
            ..ResilienceConfig::unbounded()
        })
        .await
    }

    #[tokio::test]
    async fn attempt_deadline_runs_before_first_body_poll() {
        let mut turn = fault_turn_with_policy(ResilienceConfig {
            max_retries: 0,
            attempt_timeout: Some(Duration::from_millis(20)),
            ..ResilienceConfig::unbounded()
        })
        .await;
        resilience_sleep(Duration::from_millis(30)).await;
        let error = turn.next_event(None).await.unwrap_err();
        assert!(
            error.to_string().contains("HTTP request attempt timed out"),
            "{error}"
        );
    }

    async fn fault_turn_with_policy(policy: ResilienceConfig) -> AnthropicTurn {
        let adapter = AnthropicAdapter::with_client(
            AnthropicConfig::new("key", "model", 1024).unwrap(),
            Http::from_arc(Arc::new(StreamFaults(AtomicUsize::new(0)))),
        )
        .with_resilience(policy);
        let mut session = adapter
            .start_session(SessionConfig::new("session").with_response_attempt_supersession())
            .await
            .unwrap();
        session.begin_turn(test_request(), None).await.unwrap()
    }

    struct StatusSequence(AtomicUsize);

    #[async_trait]
    impl HttpClient for StatusSequence {
        async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
            let (status, body): (u16, &[u8]) = match self.0.fetch_add(1, Ordering::SeqCst) {
                0 => (530, b"SECRET"),
                1 => (400, br#"{"type":"error","error":{"type":"invalid_request_error","message":"messages.0: SECRET"}}"#),
                2 => (429, br#"{"error":{"code":"insufficient_quota"}}"#),
                3 => (400, br#"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: SECRET"}}"#),
                _ => panic!("context overflow must not be retried"),
            };
            Ok(HttpResponse::new(
                StatusCode::from_u16(status).unwrap(),
                HeaderMap::new(),
                request.url,
                Box::pin(stream::iter([Ok(Bytes::from_static(body))])),
            ))
        }
    }

    #[tokio::test]
    async fn reports_bad_request_before_server_directed_backoff() {
        struct BadRequest;
        #[async_trait::async_trait]
        impl HttpClient for BadRequest {
            async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
                let mut headers = HeaderMap::new();
                headers.insert("retry-after", "60".parse().unwrap());
                headers.insert("request-id", "req_abc".parse().unwrap());
                let body = br#"{"type":"error","error":{"type":"SECRET","message":"SECRET"}}"#;
                Ok(HttpResponse::new(
                    StatusCode::BAD_REQUEST,
                    headers,
                    request.url,
                    Box::pin(stream::iter([Ok(Bytes::from_static(body))])),
                ))
            }
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let http = Http::new(BadRequest)
            .with_retry_policy(agentkit_http::HttpRetryPolicy::AllRejections)
            .with_retry_observer(move |event| tx.send(event).unwrap());
        let config = AnthropicConfig::new("key", "model", 1024).unwrap();
        let adapter = AnthropicAdapter::with_client(config, http)
            .with_resilience(ResilienceConfig::unbounded());
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let turn = session.begin_turn(test_request(), None);
        futures_util::pin_mut!(turn);
        assert!(futures_util::poll!(turn).is_pending());
        let event = rx.try_recv().unwrap();
        assert_eq!(event.delay, Some(Duration::from_secs(60)));
        assert_eq!(event.retry_number, Some(0));
        let RetryCause::HttpRejection(rejection) = event.cause else {
            panic!("expected HTTP rejection")
        };
        assert_eq!(rejection.provider_request_id.as_deref(), Some("req_abc"));
        assert_eq!(rejection.error_type, None);
        assert_eq!(rejection.classification, None);
    }

    #[tokio::test]
    async fn all_rejections_respects_limits_and_stops_for_context_compaction() {
        for (opt_in, limit, sends) in [
            (false, Some(4), 1),
            (true, None, 1),
            (true, Some(1), 2),
            (true, Some(4), 4),
        ] {
            let client = Arc::new(StatusSequence(AtomicUsize::new(0)));
            let (tx, rx) = std::sync::mpsc::channel();
            let mut http = Http::from_arc(client.clone())
                .with_retry_observer(move |event| tx.send(event).unwrap());
            if !opt_in {
                http = http.with_retry_policy(agentkit_http::HttpRetryPolicy::Transient);
            }
            let config = AnthropicConfig::new("key", "model", 1024).unwrap();
            let mut adapter = AnthropicAdapter::with_client(config, http);
            if let Some(max_retries) = limit {
                adapter = adapter.with_resilience(ResilienceConfig {
                    max_retries,
                    initial_backoff: Duration::ZERO,
                    ..ResilienceConfig::unbounded()
                });
            }
            let mut session = adapter
                .start_session(SessionConfig::new("session"))
                .await
                .unwrap();
            let error = session
                .begin_turn(test_request(), None)
                .await
                .err()
                .unwrap();
            assert_eq!(client.0.load(Ordering::SeqCst), sends);
            assert_eq!(error.is_context_length_exceeded(), sends == 4);
            let events: Vec<_> = rx.try_iter().collect();
            assert_eq!(events.len(), sends);
            assert!(!format!("{events:?}").contains("SECRET"));
            for (index, event) in events.iter().enumerate() {
                let retry = index + 1 < sends;
                assert_eq!(event.retry_number, retry.then_some(index));
                assert_eq!(event.delay, retry.then_some(Duration::ZERO));
                let RetryCause::HttpRejection(rejection) = &event.cause else {
                    panic!("expected HTTP rejection")
                };
                assert_eq!(rejection.status.as_u16(), [530, 400, 429, 400][index]);
                if index == 1 || index == 3 {
                    assert_eq!(rejection.error_type, Some("invalid_request_error"));
                    assert_eq!(
                        rejection.classification,
                        Some(if index == 1 {
                            "invalid_message"
                        } else {
                            "context_length_exceeded"
                        })
                    );
                }
            }
            if opt_in && limit.is_some() {
                assert!(!format!("{error:?}").contains("SECRET"));
            }
        }
    }

    fn test_request() -> TurnRequest {
        TurnRequest {
            session_id: agentkit_core::SessionId::new("session"),
            turn_id: agentkit_core::TurnId::new("turn"),
            transcript: vec![],
            available_tools: Arc::from([]),
            cache: None,
            metadata: agentkit_core::MetadataMap::new(),
        }
    }

    struct Replies(std::sync::Mutex<VecDeque<Result<HttpResponse, HttpError>>>);

    #[async_trait]
    impl HttpClient for Replies {
        async fn execute(&self, _: HttpRequest) -> Result<HttpResponse, HttpError> {
            self.0
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected resend")
        }
    }

    fn reply(status: u16, body: BodyStream) -> HttpResponse {
        let mut headers = HeaderMap::new();
        headers.insert("request-id", HeaderValue::from_static("req_test"));
        HttpResponse::new(
            StatusCode::from_u16(status).unwrap(),
            headers,
            "https://example.test".into(),
            body,
        )
    }

    fn reset_body() -> BodyStream {
        Box::pin(stream::iter([Err(HttpError::body(std::io::Error::other(
            "reset",
        )))]))
    }

    fn observed_adapter(
        replies: Vec<Result<HttpResponse, HttpError>>,
        streaming: bool,
        max_retries: usize,
    ) -> (
        AnthropicAdapter,
        std::sync::mpsc::Receiver<agentkit_http::RetryObservation>,
    ) {
        let (tx, rx) = std::sync::mpsc::channel();
        let http = Http::new(Replies(std::sync::Mutex::new(replies.into())))
            .with_retry_observer(move |event| tx.send(event).unwrap());
        let adapter = AnthropicAdapter::with_client(
            AnthropicConfig::new("key", "model", 1024)
                .unwrap()
                .with_streaming(streaming),
            http,
        )
        .with_resilience(ResilienceConfig {
            max_retries,
            initial_backoff: Duration::ZERO,
            retry_budget: Duration::from_millis(80),
            ..Default::default()
        });
        (adapter, rx)
    }

    fn assert_terminal_rejection(
        events: &std::sync::mpsc::Receiver<agentkit_http::RetryObservation>,
        status: u16,
    ) {
        let terminal: Vec<_> = events
            .try_iter()
            .filter(|event| event.retry_number.is_none())
            .collect();
        assert_eq!(terminal.len(), 1);
        let RetryCause::HttpRejection(rejection) = &terminal[0].cause else {
            panic!("expected rejection")
        };
        assert_eq!(rejection.status.as_u16(), status);
        assert_eq!(rejection.provider_request_id.as_deref(), Some("req_test"));
    }

    #[tokio::test]
    async fn stalled_rejection_inspection_reports_budget_and_terminal_status() {
        for limit in [1, 2] {
            let (mut adapter, events) = observed_adapter(
                vec![
                    Ok(reply(429, Box::pin(stream::empty()))),
                    Ok(reply(400, Box::pin(stream::pending()))),
                ],
                false,
                limit,
            );
            adapter.client = adapter
                .client
                .with_retry_policy(agentkit_http::HttpRetryPolicy::AllRejections);
            let (tx, rx) = std::sync::mpsc::channel();
            let mut session = adapter
                .with_terminal_failure_observer(move |_, reason, last| {
                    tx.send((reason, last)).unwrap()
                })
                .start_session(SessionConfig::new("session"))
                .await
                .unwrap();
            assert!(session.begin_turn(test_request(), None).await.is_err());
            assert_eq!(
                rx.try_iter().collect::<Vec<_>>(),
                [(Reason::RetryBudget, Some(Reason::HttpStatus))]
            );
            assert_terminal_rejection(&events, 400);
        }
    }

    #[tokio::test]
    async fn stream_failures_retry_whatever_they_report_except_context_overflow() {
        let body = |bytes: &'static [u8]| -> BodyStream {
            Box::pin(stream::iter([Ok(Bytes::from_static(bytes))]))
        };
        let failures: [&'static [u8]; 5] = [
            b"event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\"}}\n\n",
            b"event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\"}}\n\n",
            b"event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"permission_error\"}}\n\n",
            b"event: message_start\ndata: not-json\n\n",
            b"\xff",
        ];
        for (last, overflow) in [
            (b"event: message_stop\ndata: {}\n\n".as_slice(), false),
            (
                br#"event: error
data: {"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: x"}}

"#,
                true,
            ),
        ] {
            let mut replies: Vec<_> = failures.iter().map(|f| Ok(reply(200, body(f)))).collect();
            replies.push(Ok(reply(200, body(last))));
            let (mut adapter, events) = observed_adapter(replies, true, usize::MAX);
            adapter = adapter.with_resilience(ResilienceConfig {
                initial_backoff: Duration::ZERO,
                max_backoff: Duration::ZERO,
                ..ResilienceConfig::unbounded()
            });
            let mut session = adapter
                .start_session(SessionConfig::new("session"))
                .await
                .unwrap();
            let mut turn = session.begin_turn(test_request(), None).await.unwrap();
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
            assert_eq!(events.try_iter().count(), failures.len());
        }
    }

    #[tokio::test]
    async fn exhausted_stream_retries_keep_the_last_error_type_and_sends() {
        let error = || -> BodyStream {
            Box::pin(stream::iter([Ok(Bytes::from_static(
                b"event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"rate_limit_error\",\"message\":\"SECRET\"}}\n\n",
            ))]))
        };
        let (adapter, _events) = observed_adapter(
            vec![Ok(reply(200, error())), Ok(reply(200, error()))],
            true,
            1,
        );
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let mut turn = session.begin_turn(test_request(), None).await.unwrap();
        let error = turn.next_event(None).await.unwrap_err();
        let failure = error.provider_failure().unwrap();
        assert_eq!(failure.reason, Reason::RetryExhausted);
        assert_eq!(
            failure.upstream.error_type,
            agentkit_loop::UpstreamErrorKind::RateLimitError
        );
        assert_eq!(failure.accounting.attempts, 2);
        assert!(!error.to_string().contains("SECRET"));
    }

    #[tokio::test]
    async fn terminal_observer_reports_exhaustion_only_for_enabled_retryable_failures() {
        use Reason::*;
        for (resend, reason, last) in [
            (
                Err(HttpError::request(std::io::Error::other("reset"))),
                RetryExhausted,
                Transport,
            ),
            (Ok(reply(200, reset_body())), RetryExhausted, Transport),
            (
                Ok(reply(503, Box::pin(stream::empty()))),
                RetryExhausted,
                HttpStatus,
            ),
            (
                Ok(reply(403, Box::pin(stream::empty()))),
                HttpStatus,
                HttpStatus,
            ),
            (Ok(reply(503, reset_body())), Transport, HttpStatus),
            (
                Ok(reply(
                    503,
                    Box::pin(stream::iter([Ok(Bytes::from_static(b"\xff"))])),
                )),
                Protocol,
                HttpStatus,
            ),
        ] {
            let (adapter, events) = observed_adapter(
                vec![Ok(reply(429, Box::pin(stream::empty()))), resend],
                false,
                1,
            );
            let mut adapter = adapter;
            adapter.client = adapter
                .client
                .with_retry_policy(agentkit_http::HttpRetryPolicy::Transient);
            let (tx, rx) = std::sync::mpsc::channel();
            let mut session = adapter
                .with_terminal_failure_observer(move |session, reason, last| {
                    tx.send((session.clone(), reason, last)).unwrap()
                })
                .start_session(SessionConfig::new("configured-session"))
                .await
                .unwrap();
            assert!(matches!(
                session.begin_turn(test_request(), None).await,
                Err(LoopError::Provider(_))
            ));
            assert_eq!(
                rx.try_iter().collect::<Vec<_>>(),
                [(SessionId::new("configured-session"), reason, Some(last))]
            );
            assert!(!events.try_iter().any(|event| event.retry_number.is_none() && matches!(event.cause, RetryCause::HttpRejection(r) if r.status.as_u16() == 429)));
        }
    }

    #[tokio::test]
    async fn body_deadline_retains_previous_failure_across_open_and_replacement() {
        for (streaming, replay) in [(false, false), (true, false), (true, true)] {
            let mut replies = vec![Ok(reply(429, Box::pin(stream::empty())))];
            if replay {
                replies.push(Ok(reply(200, reset_body())));
            }
            replies.push(Ok(reply(200, Box::pin(stream::pending()))));
            let (adapter, _events) = observed_adapter(replies, streaming, 2);
            let (tx, rx) = std::sync::mpsc::channel();
            let mut session = adapter
                .with_terminal_failure_observer(move |_, reason, last| {
                    tx.send((reason, last)).unwrap()
                })
                .start_session(SessionConfig::new("session"))
                .await
                .unwrap();
            let result = session.begin_turn(test_request(), None).await;
            if streaming {
                assert!(result.unwrap().next_event(None).await.is_err());
            } else {
                assert!(result.is_err());
            }
            let last = if replay {
                Reason::Transport
            } else {
                Reason::HttpStatus
            };
            assert_eq!(
                rx.try_iter().collect::<Vec<_>>(),
                [(Reason::RetryBudget, Some(last))]
            );
        }
    }

    fn delayed_rejection() -> HttpResponse {
        let mut headers = HeaderMap::new();
        headers.insert(header::RETRY_AFTER, HeaderValue::from_static("60"));
        headers.insert("request-id", HeaderValue::from_static("req_test"));
        HttpResponse::new(
            StatusCode::TOO_MANY_REQUESTS,
            headers,
            "https://example.test".into(),
            Box::pin(stream::empty()),
        )
    }

    #[tokio::test]
    async fn backoff_finalizes_once_on_cancellation_or_when_both_timers_are_ready() {
        for cancel in [false, true] {
            let (adapter, events) = observed_adapter(vec![Ok(delayed_rejection())], false, 1);
            let (tx, rx) = std::sync::mpsc::channel();
            let mut session = adapter
                .with_terminal_failure_observer(move |_, reason, last| {
                    tx.send((reason, last)).unwrap()
                })
                .start_session(SessionConfig::new("session"))
                .await
                .unwrap();
            let controller = CancellationController::new();
            let cancellation = TurnCancellation::new(controller.handle());
            let turn = session.begin_turn(test_request(), Some(&cancellation));
            futures_util::pin_mut!(turn);
            assert!(futures_util::poll!(&mut turn).is_pending());
            assert_eq!(events.try_recv().unwrap().retry_number, Some(0));
            if cancel {
                controller.interrupt();
                assert!(matches!(turn.await, Err(LoopError::Cancelled)));
                assert!(rx.try_recv().is_err());
            } else {
                resilience_sleep(Duration::from_millis(110)).await;
                assert!(matches!(turn.await, Err(LoopError::Provider(_))));
                assert_eq!(
                    rx.try_iter().collect::<Vec<_>>(),
                    [(Reason::RetryBudget, Some(Reason::HttpStatus))]
                );
            }
            assert_terminal_rejection(&events, 429);
        }
    }

    #[tokio::test]
    async fn refresh_retains_rejection_until_resend_starts() {
        struct YieldRefresh;
        #[async_trait]
        impl AuthenticationProvider for YieldRefresh {
            async fn authenticate(
                &self,
                previous: Option<&AuthenticationAttempt>,
            ) -> Result<AuthenticationAttempt, HttpError> {
                if previous.is_some() {
                    tokio::task::yield_now().await;
                }
                Authentication::bearer("token").authenticate(None).await
            }
        }
        for cancel in [false, true] {
            let (adapter, events) =
                observed_adapter(vec![Ok(reply(401, Box::pin(stream::empty())))], false, 1);
            let mut adapter = adapter;
            adapter.client = adapter
                .client
                .with_retry_policy(agentkit_http::HttpRetryPolicy::Transient);
            let mut session = adapter
                .with_authentication_provider(YieldRefresh)
                .start_session(SessionConfig::new("session"))
                .await
                .unwrap();
            let controller = CancellationController::new();
            let cancellation = TurnCancellation::new(controller.handle());
            let turn = session.begin_turn(test_request(), Some(&cancellation));
            futures_util::pin_mut!(turn);
            assert!(futures_util::poll!(&mut turn).is_pending());
            if cancel {
                controller.interrupt();
                assert!(matches!(turn.await, Err(LoopError::Cancelled)));
            } else {
                resilience_sleep(Duration::from_millis(110)).await;
                assert!(turn.await.is_err());
                assert!(matches!(
                    events.try_recv().unwrap().cause,
                    RetryCause::HttpRejection(_)
                ));
            }
            assert_terminal_rejection(&events, 401);
        }
    }

    #[tokio::test]
    async fn cancelled_replacement_finalizes_rejection_before_turn_drop() {
        let (adapter, events) = observed_adapter(
            vec![Ok(reply(200, reset_body())), Ok(delayed_rejection())],
            true,
            2,
        );
        let mut session = adapter
            .with_resilience(ResilienceConfig {
                initial_backoff: Duration::ZERO,
                ..ResilienceConfig::unbounded()
            })
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let mut turn = session.begin_turn(test_request(), None).await.unwrap();
        let controller = CancellationController::new();
        let cancellation = TurnCancellation::new(controller.handle());
        {
            let next = turn.next_event(Some(&cancellation));
            futures_util::pin_mut!(next);
            for _ in 0..100 {
                assert!(futures_util::poll!(&mut next).is_pending());
                if events.try_iter().any(|event| event.retry_number == Some(1)) {
                    break;
                }
                resilience_sleep(Duration::from_millis(1)).await;
            }
            controller.interrupt();
            assert!(matches!(next.await, Err(LoopError::Cancelled)));
        }
        assert_terminal_rejection(&events, 429);
        drop(turn);
        assert!(events.try_recv().is_err());
    }

    #[tokio::test]
    async fn transport_failures_are_typed_only_without_adapter_policy() {
        for (streaming, attempt) in [(true, 0), (false, 0), (true, 1)] {
            for policy in [false, true] {
                let (tx, rx) = std::sync::mpsc::channel();
                let mut adapter = AnthropicAdapter::with_client(
                    AnthropicConfig::new("key", "model", 1024)
                        .unwrap()
                        .with_streaming(streaming),
                    Http::from_arc(Arc::new(StreamFaults(AtomicUsize::new(attempt)))),
                )
                .with_terminal_failure_observer(move |_, reason, last| {
                    tx.send((reason, last)).unwrap()
                });
                if policy {
                    adapter = adapter.with_resilience(ResilienceConfig {
                        max_retries: 0,
                        ..Default::default()
                    });
                }
                let mut session = adapter
                    .start_session(SessionConfig::new("session"))
                    .await
                    .unwrap();
                let error = match session.begin_turn(test_request(), None).await {
                    Err(error) => error,
                    Ok(mut turn) => {
                        assert!(turn.next_event(None).await.unwrap().is_some());
                        assert!(turn.next_event(None).await.unwrap().is_some());
                        turn.next_event(None).await.unwrap_err()
                    }
                };
                assert_eq!(
                    rx.try_recv().ok(),
                    policy.then_some((Reason::Transport, Some(Reason::Transport)))
                );
                assert_eq!(
                    error.provider_failure().map(|failure| failure.reason),
                    (!policy).then_some(agentkit_loop::ProviderFailureReason::Transport)
                );
            }
        }
    }

    #[tokio::test]
    async fn stream_error_observation_distinguishes_provider_failure_from_budget() {
        for budget in [true, false] {
            let mut turn = streaming_turn_from(vec!["event: error\ndata: {}\n\n"]);
            let TurnInner::Streaming(state) = &mut turn.inner else {
                unreachable!()
            };
            state.has_retry_policy = true;
            let (tx, rx) = std::sync::mpsc::channel();
            state.failures = FailureObserver(Some((
                SessionId::new("session"),
                Arc::new(move |_, reason, last| tx.send((reason, last)).unwrap()),
            )));
            let expected = if budget {
                state.deadline = Some(LogicalDeadline::new(Duration::ZERO));
                (Reason::RetryBudget, None)
            } else {
                (Reason::ResponseFailed, Some(Reason::ResponseFailed))
            };
            assert!(matches!(
                turn.next_event(None).await,
                Err(LoopError::Provider(_))
            ));
            assert_eq!(rx.try_iter().collect::<Vec<_>>(), [expected]);
        }
    }

    #[tokio::test]
    async fn keepalives_reset_stream_idle_timeout() {
        use futures_util::StreamExt;
        let mut turn = streaming_turn_from(vec![]);
        let TurnInner::Streaming(state) = &mut turn.inner else {
            unreachable!()
        };
        state.has_retry_policy = true;
        state.idle_timeout = Some(Duration::from_millis(100));
        let pings = stream::iter(0..12).then(|_| async {
            resilience_sleep(Duration::from_millis(10)).await;
            Ok(Bytes::from_static(b"event: ping\ndata: {}\n\n"))
        });
        state.body = Box::pin(pings.chain(stream::once(async {
            Ok(Bytes::from_static(b"event: message_stop\ndata: {}\n\n"))
        })));
        assert!(matches!(
            turn.next_event(None).await.unwrap(),
            Some(ModelTurnEvent::Finished(_))
        ));
    }

    #[tokio::test]
    async fn dropped_event_poll_resumes_pending_replacement() {
        let mut turn = streaming_turn_from(vec![]);
        let TurnInner::Streaming(state) = &mut turn.inner else {
            unreachable!()
        };
        state.has_retry_policy = true;
        state.replay = Some(Box::new(|_, _, _, _| {
            Box::pin(async {
                tokio::task::yield_now().await;
                Err(LoopError::Provider("replacement failed".into()))
            })
        }));
        {
            let first = turn.next_event(None);
            futures_util::pin_mut!(first);
            assert!(futures_util::poll!(first).is_pending());
        }
        let error = turn.next_event(None).await.unwrap_err();
        assert!(error.to_string().contains("replacement failed"));
    }

    #[tokio::test]
    async fn authentication_timeouts_retry_initial_and_refresh_without_resending_stale_credentials()
    {
        struct SlowAuth(Arc<AtomicUsize>);
        #[async_trait]
        impl AuthenticationProvider for SlowAuth {
            async fn authenticate(
                &self,
                previous: Option<&AuthenticationAttempt>,
            ) -> Result<AuthenticationAttempt, HttpError> {
                let call = self.0.fetch_add(1, Ordering::SeqCst);
                assert_eq!(previous.is_some(), call >= 2);
                match call {
                    0 | 2 => std::future::pending().await,
                    1 => Authentication::bearer("initial").authenticate(None).await,
                    3 => Authentication::bearer("refresh").authenticate(None).await,
                    _ => panic!("unexpected retry"),
                }
            }
        }
        let calls = Arc::new(AtomicUsize::new(0));
        let client = Arc::new(AlwaysUnauthorized {
            authorizations: Default::default(),
        });
        let (tx, rx) = std::sync::mpsc::channel();
        let adapter = AnthropicAdapter::with_client(
            AnthropicConfig::new("unused", "model", 1024)
                .unwrap()
                .with_authentication_provider(SlowAuth(calls.clone())),
            Http::from_arc(client.clone())
                .with_retry_policy(agentkit_http::HttpRetryPolicy::Transient)
                .with_retry_observer(move |event| tx.send(event).unwrap()),
        )
        .with_resilience(ResilienceConfig {
            initial_backoff: Duration::ZERO,
            max_backoff: Duration::ZERO,
            attempt_timeout: Some(Duration::from_millis(5)),
            ..ResilienceConfig::unbounded()
        });
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let error = session
            .begin_turn(test_request(), None)
            .await
            .err()
            .unwrap();
        assert!(error.to_string().contains("401"));
        assert_eq!(calls.load(Ordering::SeqCst), 4);
        let events: Vec<_> = rx.try_iter().collect();
        assert_eq!(events.len(), 2);
        assert!(events.iter().all(|e| matches!(&e.cause, RetryCause::HttpRejection(r) if r.status == StatusCode::UNAUTHORIZED)));
        assert_eq!(
            *client.authorizations.lock().unwrap(),
            ["Bearer initial", "Bearer refresh"]
        );
    }

    #[tokio::test]
    async fn partial_stream_recovers_across_reset_open_truncation_idle_and_split_utf8() {
        let mut turn = fault_turn(Some(Duration::from_millis(10))).await;
        let mut seen = vec![];
        while let Some(event) = turn.next_event(None).await.unwrap() {
            match event {
                ModelTurnEvent::Delta(agentkit_core::Delta::BeginPart { .. }) => {
                    seen.push("begin".into())
                }
                ModelTurnEvent::Delta(agentkit_core::Delta::AppendText { chunk, .. }) => {
                    seen.push(chunk)
                }
                ModelTurnEvent::ResponseAttemptSuperseded => seen.push("discard".into()),
                ModelTurnEvent::Finished(result) => {
                    assert!(
                        matches!(&result.output_items[0].parts[..], [agentkit_core::Part::Text(text)] if text.text == "🌱")
                    );
                    seen.push("done".into());
                }
                _ => {}
            }
        }
        assert_eq!(
            seen,
            [
                "begin", "reset", "discard", "begin", "short", "discard", "begin", "idle",
                "discard", "begin", "🌱", "done"
            ]
        );
    }

    #[tokio::test]
    async fn cancellation_interrupts_unbounded_replacement_stream() {
        let mut turn = fault_turn(None).await;
        while let Some(event) = turn.next_event(None).await.unwrap() {
            if matches!(event, ModelTurnEvent::Delta(agentkit_core::Delta::AppendText { chunk, .. }) if chunk == "idle")
            {
                break;
            }
        }
        let controller = CancellationController::new();
        let cancellation = TurnCancellation::new(controller.handle());
        let next = turn.next_event(Some(&cancellation));
        futures_util::pin_mut!(next);
        assert!(futures_util::poll!(&mut next).is_pending());
        controller.interrupt();
        assert!(matches!(next.await, Err(LoopError::Cancelled)));
    }

    struct ReplayRejection {
        calls: AtomicUsize,
        body: Vec<u8>,
        pending: bool,
    }

    #[async_trait]
    impl HttpClient for ReplayRejection {
        async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
            let first = self.calls.fetch_add(1, Ordering::SeqCst) == 0;
            let body: BodyStream = if first {
                Box::pin(stream::once(async {
                    Err(HttpError::body(std::io::Error::new(
                        std::io::ErrorKind::ConnectionReset,
                        "stream reset",
                    )))
                }))
            } else if self.pending {
                Box::pin(stream::pending())
            } else {
                let bytes = Bytes::copy_from_slice(&self.body);
                Box::pin(stream::once(async move { Ok(bytes) }))
            };
            Ok(HttpResponse::new(
                if first {
                    StatusCode::OK
                } else {
                    StatusCode::BAD_REQUEST
                },
                HeaderMap::new(),
                request.url,
                body,
            ))
        }
    }

    async fn replay_rejection_turn(
        body: Vec<u8>,
        pending: bool,
        budget: Duration,
    ) -> (AnthropicTurn, Arc<ReplayRejection>) {
        let client = Arc::new(ReplayRejection {
            calls: AtomicUsize::new(0),
            body,
            pending,
        });
        let adapter = AnthropicAdapter::with_client(
            AnthropicConfig::new("key", "model", 1024).unwrap(),
            Http::from_arc(client.clone()),
        )
        .with_resilience(ResilienceConfig {
            max_retries: 2,
            retry_budget: budget,
            attempt_timeout: None,
            stream_idle_timeout: None,
            initial_backoff: Duration::ZERO,
            max_backoff: Duration::ZERO,
        });
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let request = TurnRequest {
            session_id: agentkit_core::SessionId::new("session"),
            turn_id: agentkit_core::TurnId::new("turn"),
            transcript: vec![],
            available_tools: Arc::from([]),
            cache: None,
            metadata: agentkit_core::MetadataMap::new(),
        };
        (session.begin_turn(request, None).await.unwrap(), client)
    }

    #[tokio::test]
    async fn replay_http_context_rejection_is_typed_bounded_and_payload_free() {
        let valid = br#"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: SECRET-PROMPT"}}"#;
        let oversized = format!(
            r#"{{"type":"error","error":{{"type":"invalid_request_error","message":"prompt is too long: {}"}}}}"#,
            "x".repeat(64 * 1024)
        );
        for (body, expected) in [
            (valid.to_vec(), true),
            (br#"{"type":"error","error":{"type":"invalid_request_error","message":"SECRET-PROMPT too many tokens"}}"#.to_vec(), false),
            (b"prompt is too long: SECRET-PROMPT".to_vec(), false),
            (oversized.into_bytes(), false),
        ] {
            let (mut turn, client) = replay_rejection_turn(body, false, Duration::from_secs(10)).await;
            let error = turn.next_event(None).await.unwrap_err();
            assert_eq!(error.is_context_length_exceeded(), expected);
            assert!(!format!("{error:?} {error}").contains("SECRET-PROMPT"));
            // Only a confirmed overflow stops before the retry limit.
            assert_eq!(
                client.calls.load(Ordering::SeqCst),
                if expected { 2 } else { 3 }
            );
        }
    }

    #[tokio::test]
    async fn replay_rejection_body_respects_logical_deadline() {
        let (mut turn, client) =
            replay_rejection_turn(vec![], true, Duration::from_millis(50)).await;
        let start = std::time::Instant::now();
        let error = turn.next_event(None).await.unwrap_err();
        assert!(!error.is_context_length_exceeded());
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(client.calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn replay_rejection_body_is_cancellable() {
        let (mut turn, client) = replay_rejection_turn(vec![], true, Duration::from_secs(10)).await;
        let controller = CancellationController::new();
        let cancellation = TurnCancellation::new(controller.handle());
        let future = turn.next_event(Some(&cancellation));
        futures_util::pin_mut!(future);
        for _ in 0..100 {
            assert!(futures_util::poll!(future.as_mut()).is_pending());
            if client.calls.load(Ordering::SeqCst) == 2 {
                break;
            }
            resilience_sleep(Duration::from_millis(1)).await;
        }
        assert_eq!(client.calls.load(Ordering::SeqCst), 2);
        controller.interrupt();
        assert!(matches!(future.await, Err(LoopError::Cancelled)));
    }

    struct AlwaysUnauthorized {
        authorizations: std::sync::Mutex<Vec<String>>,
    }

    #[async_trait]
    impl HttpClient for AlwaysUnauthorized {
        async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
            let authorization = request.headers[header::AUTHORIZATION]
                .to_str()
                .unwrap()
                .to_owned();
            self.authorizations.lock().unwrap().push(authorization);
            Ok(HttpResponse::new(
                StatusCode::UNAUTHORIZED,
                HeaderMap::new(),
                request.url,
                Box::pin(stream::empty()),
            ))
        }
    }

    #[tokio::test]
    async fn failed_refresh_preserves_terminal_401_after_immediate_or_budgeted_retry() {
        struct Revoked(usize, RefreshingAuthentication);
        #[async_trait]
        impl AuthenticationProvider for Revoked {
            async fn authenticate(
                &self,
                previous: Option<&AuthenticationAttempt>,
            ) -> Result<AuthenticationAttempt, HttpError> {
                if self.1.calls.load(Ordering::SeqCst) == self.0 {
                    return Err(HttpError::Other("revoked".into()));
                }
                self.1.authenticate(previous).await
            }
        }
        for fail_at in [1, 2] {
            let (tx, rx) = std::sync::mpsc::channel();
            let http = Http::new(AlwaysUnauthorized {
                authorizations: Default::default(),
            })
            .with_retry_policy(agentkit_http::HttpRetryPolicy::AllRejections)
            .with_retry_observer(move |event| tx.send(event).unwrap());
            let config = AnthropicConfig::new("key", "model", 1024).unwrap();
            let adapter = AnthropicAdapter::with_client(config, http)
                .with_authentication_provider(Revoked(
                    fail_at,
                    RefreshingAuthentication {
                        calls: Default::default(),
                    },
                ))
                .with_resilience(ResilienceConfig {
                    initial_backoff: Duration::ZERO,
                    ..ResilienceConfig::unbounded()
                });
            let mut session = adapter
                .start_session(SessionConfig::new("session"))
                .await
                .unwrap();
            let error = session
                .begin_turn(test_request(), None)
                .await
                .err()
                .unwrap();
            assert!(error.to_string().contains("revoked"));
            let events: Vec<_> = rx.try_iter().collect();
            assert_eq!(events.len(), if fail_at == 1 { 1 } else { 3 });
            for (index, event) in events.iter().enumerate() {
                assert_eq!(event.retry_number.is_none(), index + 1 == events.len());
                assert!(
                    matches!(&event.cause, RetryCause::HttpRejection(r) if r.status == StatusCode::UNAUTHORIZED)
                );
            }
        }
    }

    #[tokio::test]
    async fn later_401_refresh_uses_the_rejected_attempt_only_with_a_retry_slot() {
        let client = Arc::new(AlwaysUnauthorized {
            authorizations: std::sync::Mutex::new(Vec::new()),
        });
        let calls = Arc::new(AtomicUsize::new(0));
        let http = Http::from_arc(client.clone())
            .with_retry_policy(agentkit_http::HttpRetryPolicy::AllRejections);
        let config = AnthropicConfig::new("key", "model", 1024).unwrap();
        let adapter = AnthropicAdapter::with_client(config, http)
            .with_authentication_provider(RefreshingAuthentication {
                calls: calls.clone(),
            })
            .with_resilience(ResilienceConfig {
                max_retries: 1,
                initial_backoff: Duration::ZERO,
                ..ResilienceConfig::unbounded()
            });
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let error = session
            .begin_turn(test_request(), None)
            .await
            .err()
            .unwrap();
        assert!(error.to_string().contains("401"));
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert_eq!(
            *client.authorizations.lock().unwrap(),
            [
                "Bearer refreshed-0",
                "Bearer refreshed-1",
                "Bearer refreshed-2"
            ]
        );
    }

    struct RefreshingAuthentication {
        calls: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl AuthenticationProvider for RefreshingAuthentication {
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
                HeaderValue::from_str(&format!("Bearer refreshed-{generation}")).unwrap(),
            );
            Ok(AuthenticationAttempt::new(headers, generation))
        }
    }

    #[test]
    fn config_debug_redacts_api_key_and_auth_token() {
        let api_key = AnthropicConfig::new("anthropic-secret", "debug-model", 1024).unwrap();
        assert_eq!(api_key.resilience, None);
        let auth_token =
            AnthropicConfig::with_auth_token("bearer-secret", "debug-model", 1024).unwrap();

        for debug in [format!("{api_key:?}"), format!("{auth_token:?}")] {
            assert!(!debug.contains("anthropic-secret"));
            assert!(!debug.contains("bearer-secret"));
            assert!(debug.contains("<redacted>"));
            assert!(debug.contains("debug-model"));
        }
    }

    #[test]
    fn rejects_zero_max_tokens() {
        match AnthropicConfig::new("k", "claude-opus-4-7", 0) {
            Err(AnthropicError::InvalidMaxTokens) => {}
            other => panic!("expected InvalidMaxTokens, got {:?}", other.map(|_| ())),
        }
    }

    #[tokio::test]
    async fn replay_request_reauthenticates_exactly_once() {
        let client = Arc::new(AlwaysUnauthorized {
            authorizations: std::sync::Mutex::new(Vec::new()),
        });
        let calls = Arc::new(AtomicUsize::new(0));
        let config = Arc::new(
            AnthropicConfig::new("unused", "claude-opus-4-7", 1024)
                .unwrap()
                .with_streaming(false),
        );
        let request = ReplayRequest {
            failures: FailureObserver::default(),
            client: Http::from_arc(client.clone()),
            config,
            body: Bytes::from_static(b"{}"),
            authentication: Some(Authentication::new(RefreshingAuthentication {
                calls: calls.clone(),
            })),
            authentication_attempt: Arc::new(std::sync::Mutex::new(None)),
            reauthenticated: Arc::new(AtomicBool::new(false)),
            resilience: None,
            deadline: None,
            started: Instant::now(),
            retries_used: Arc::new(AtomicUsize::new(0)),
            accounting: Arc::default(),
        };

        let response = request
            .open_response(&mut AttemptHistory::default())
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(
            *client.authorizations.lock().unwrap(),
            ["Bearer refreshed-0", "Bearer refreshed-1"]
        );
    }

    #[tokio::test]
    async fn logical_deadline_starts_before_initial_authentication() {
        let client = Arc::new(AlwaysUnauthorized {
            authorizations: std::sync::Mutex::new(Vec::new()),
        });
        let resilience = ResilienceConfig {
            retry_budget: Duration::ZERO,
            ..ResilienceConfig::default()
        };
        let deadline = LogicalDeadline::new(resilience.retry_budget);
        let request = ReplayRequest {
            failures: FailureObserver::default(),
            client: Http::from_arc(client.clone()),
            config: Arc::new(AnthropicConfig::new("unused", "claude-opus-4-7", 1024).unwrap()),
            body: Bytes::from_static(b"{}"),
            authentication: Some(Authentication::bearer("unused")),
            authentication_attempt: Arc::new(std::sync::Mutex::new(None)),
            reauthenticated: Arc::new(AtomicBool::new(false)),
            resilience: Some(resilience),
            deadline: Some(deadline),
            started: Instant::now(),
            retries_used: Arc::new(AtomicUsize::new(0)),
            accounting: Arc::default(),
        };

        let error = request
            .open_response(&mut AttemptHistory::default())
            .await
            .unwrap_err();

        assert!(error.to_string().contains("logical request retry budget"));
        assert!(client.authorizations.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn default_authentication_preserves_anthropic_header_schemes() {
        let borrowed_key = String::from("borrowed-key");
        let key_configs = [
            AnthropicConfig::new("secret-key", "claude-opus-4-7", 1024).unwrap(),
            AnthropicConfig::new(&borrowed_key, "claude-opus-4-7", 1024).unwrap(),
            AnthropicConfig::new(Box::<str>::from("boxed-key"), "claude-opus-4-7", 1024).unwrap(),
            AnthropicConfig::new(
                std::sync::Arc::<str>::from("arc-key"),
                "claude-opus-4-7",
                1024,
            )
            .unwrap(),
            AnthropicConfig::new(
                std::borrow::Cow::Borrowed("cow-key"),
                "claude-opus-4-7",
                1024,
            )
            .unwrap(),
        ];
        for key_config in key_configs {
            let key_attempt = key_config.authentication.authenticate(None).await.unwrap();
            assert!(key_attempt.headers().get("x-api-key").is_some());
            assert!(
                key_attempt
                    .headers()
                    .get(agentkit_http::header::AUTHORIZATION)
                    .is_none()
            );
            assert!(key_attempt.headers()["x-api-key"].is_sensitive());
        }

        let key_config = AnthropicConfig::new("secret-key", "claude-opus-4-7", 1024).unwrap();
        let key_attempt = key_config.authentication.authenticate(None).await.unwrap();
        assert_eq!(key_attempt.headers()["x-api-key"], "secret-key");
        assert!(
            key_attempt
                .headers()
                .get(agentkit_http::header::AUTHORIZATION)
                .is_none()
        );
        assert!(key_attempt.headers()["x-api-key"].is_sensitive());

        let token_config =
            AnthropicConfig::with_auth_token("secret-token", "claude-opus-4-7", 1024).unwrap();
        let token_attempt = token_config
            .authentication
            .authenticate(None)
            .await
            .unwrap();
        assert_eq!(
            token_attempt.headers()[agentkit_http::header::AUTHORIZATION],
            "Bearer secret-token"
        );
        assert!(token_attempt.headers().get("x-api-key").is_none());
        assert!(token_attempt.headers()[agentkit_http::header::AUTHORIZATION].is_sensitive());

        let borrowed_token = String::from("borrowed-token");
        for token_config in [
            AnthropicConfig::with_auth_token(&borrowed_token, "claude-opus-4-7", 1024).unwrap(),
            AnthropicConfig::with_auth_token(
                Box::<str>::from("boxed-token"),
                "claude-opus-4-7",
                1024,
            )
            .unwrap(),
            AnthropicConfig::with_auth_token(
                std::sync::Arc::<str>::from("arc-token"),
                "claude-opus-4-7",
                1024,
            )
            .unwrap(),
            AnthropicConfig::with_auth_token(
                std::borrow::Cow::Borrowed("cow-token"),
                "claude-opus-4-7",
                1024,
            )
            .unwrap(),
        ] {
            let token_attempt = token_config
                .authentication
                .authenticate(None)
                .await
                .unwrap();
            assert!(token_attempt.headers().get("x-api-key").is_none());
            assert!(token_attempt.headers()[agentkit_http::header::AUTHORIZATION].is_sensitive());
        }
    }

    #[test]
    fn beta_flags_union_includes_server_tool_requirements() {
        let cfg = AnthropicConfig::new("k", "claude-opus-4-7", 1024)
            .unwrap()
            .with_beta("extended-thinking-2025-05-07")
            .with_server_tool(boxed(
                RawServerTool::new(serde_json::json!({
                    "type": "future_tool_20271231",
                    "name": "future_tool",
                }))
                .with_beta("future-tool-2027-12-31"),
            ));
        let flags = collect_beta_flags(&cfg);
        assert!(flags.contains("extended-thinking-2025-05-07"));
        assert!(flags.contains("future-tool-2027-12-31"));
    }

    /// Builds an `AnthropicTurn::Streaming` backed by a canned byte stream so
    /// we can exercise the full decode -> translate -> yield pipeline without
    /// a live HTTP connection.
    fn streaming_turn_from(chunks: Vec<&'static str>) -> AnthropicTurn {
        let body: BodyStream = Box::pin(stream::iter(
            chunks
                .into_iter()
                .map(|c| Ok::<_, HttpError>(Bytes::from_static(c.as_bytes()))),
        ));
        AnthropicTurn {
            inner: TurnInner::Streaming(Box::new(StreamingState {
                history: AttemptHistory::default(),
                failures: FailureObserver::default(),
                body,
                decoder: SseDecoder::new(),
                translator: EventTranslator::new(),
                pending: VecDeque::new(),
                eof: false,
                visible_output: false,
                allow_supersession: false,
                has_retry_policy: false,
                retry_all: false,
                idle_timeout: None,
                idle_timer: StreamIdleTimer::new(),
                deadline: None,
                integrity: TruncatedStreamDetector::from_headers(&agentkit_http::HeaderMap::new()),
                replacement: None,
                replay: None,
            })),
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn streaming_turn_drains_to_finished() {
        let chunks = vec![
            "event: message_start\ndata: {\"message\":{\"id\":\"m\",\"model\":\"x\",\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n",
            "event: content_block_start\ndata: {\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\ndata: {\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n",
            "event: content_block_stop\ndata: {\"index\":0}\n\n",
            "event: message_delta\ndata: {\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\n",
            "event: message_stop\ndata: {}\n\n",
        ];
        let mut turn = streaming_turn_from(chunks);

        let mut seen_finished = false;
        while let Some(event) = turn.next_event(None).await.expect("next_event") {
            if let ModelTurnEvent::Finished(result) = event {
                assert_eq!(result.finish_reason, FinishReason::Completed);
                seen_finished = true;
            }
        }
        assert!(seen_finished, "turn never emitted Finished");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn streaming_turn_requires_supersession_support_after_visible_output() {
        let chunk = Bytes::from_static(
            b"event: message_start\ndata: {\"message\":{\"id\":\"m\",\"model\":\"x\",\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\nevent: content_block_start\ndata: {\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\nevent: content_block_delta\ndata: {\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n",
        );
        let body: BodyStream = Box::pin(stream::iter(vec![
            Ok(chunk),
            Err(HttpError::body(std::io::Error::other("stream failed"))),
        ]));
        let replay_count = Arc::new(AtomicUsize::new(0));
        let count = replay_count.clone();
        let replay: StreamReplay = Box::new(move |_, _, _, _| {
            count.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Err(LoopError::Provider("unexpected replay".into())) })
        });
        let mut turn = AnthropicTurn {
            inner: TurnInner::Streaming(Box::new(StreamingState {
                history: AttemptHistory::default(),
                failures: FailureObserver::default(),
                body,
                decoder: SseDecoder::new(),
                translator: EventTranslator::new(),
                pending: VecDeque::new(),
                eof: false,
                visible_output: false,
                allow_supersession: false,
                has_retry_policy: true,
                retry_all: false,
                idle_timeout: None,
                idle_timer: StreamIdleTimer::new(),
                deadline: None,
                integrity: TruncatedStreamDetector::from_headers(&agentkit_http::HeaderMap::new()),
                replacement: None,
                replay: Some(replay),
            })),
        };

        let mut visible_events = 0;
        loop {
            match turn.next_event(None).await {
                Ok(Some(_)) => visible_events += 1,
                Err(_) => break,
                Ok(None) => panic!("stream ended without surfacing the body error"),
            }
        }
        assert!(visible_events > 0);
        assert_eq!(replay_count.load(Ordering::SeqCst), 0);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn streaming_turn_does_not_replay_non_transient_body_errors() {
        let body: BodyStream = Box::pin(stream::iter([Err(HttpError::Other(
            "protocol failure".into(),
        ))]));
        let replay_count = Arc::new(AtomicUsize::new(0));
        let count = replay_count.clone();
        let replay: StreamReplay = Box::new(move |_, _, _, _| {
            count.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { unreachable!("non-transient errors must not replay") })
        });
        let mut turn = AnthropicTurn {
            inner: TurnInner::Streaming(Box::new(StreamingState {
                history: AttemptHistory::default(),
                failures: FailureObserver::default(),
                body,
                decoder: SseDecoder::new(),
                translator: EventTranslator::new(),
                pending: VecDeque::new(),
                eof: false,
                visible_output: false,
                allow_supersession: false,
                has_retry_policy: true,
                retry_all: false,
                idle_timeout: None,
                idle_timer: StreamIdleTimer::new(),
                deadline: None,
                integrity: TruncatedStreamDetector::default(),
                replacement: None,
                replay: Some(replay),
            })),
        };

        let error = turn.next_event(None).await.unwrap_err();
        assert!(error.to_string().contains("protocol failure"));
        assert_eq!(replay_count.load(Ordering::SeqCst), 0);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn streaming_turn_respects_pre_fired_cancellation() {
        let chunks = vec![
            "event: message_start\ndata: {\"message\":{\"id\":\"m\",\"model\":\"x\",\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n",
        ];
        let mut turn = streaming_turn_from(chunks);

        let controller = CancellationController::new();
        let checkpoint = TurnCancellation::new(controller.handle());
        // Fire cancellation before polling.
        controller.interrupt();

        let err = turn.next_event(Some(&checkpoint)).await.unwrap_err();
        assert!(matches!(err, LoopError::Cancelled));
    }
}

/// Recognize only Anthropic's structured invalid-request prompt-size rejection.
/// Message text is inspected here but never retained in the typed failure.
fn context_length_error(body: &str, status: Option<u16>) -> Option<LoopError> {
    if status.is_some_and(|status| status != 400) {
        return None;
    }
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    context_length_failure(&value, status)
}

fn classify_rejection(value: &serde_json::Value, rejection: &mut HttpRejection) {
    if value.get("type").and_then(|v| v.as_str()) != Some("error") {
        return;
    }
    let Some(kind) = value.pointer("/error/type").and_then(|v| v.as_str()) else {
        return;
    };
    rejection.error_type = [
        "invalid_request_error",
        "authentication_error",
        "permission_error",
        "not_found_error",
        "request_too_large",
        "rate_limit_error",
        "api_error",
        "overloaded_error",
    ]
    .into_iter()
    .find(|&known| known == kind);
    if rejection.error_type == Some("invalid_request_error") {
        let message = value
            .pointer("/error/message")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        rejection.classification = if message.starts_with("prompt is too long: ") {
            Some("context_length_exceeded")
        } else if message.starts_with("messages.") {
            Some("invalid_message")
        } else if message.starts_with("tools.") {
            Some("invalid_tool")
        } else {
            None
        };
    }
}

fn context_length_failure(value: &serde_json::Value, status: Option<u16>) -> Option<LoopError> {
    use agentkit_loop::{
        ProviderClassification, ProviderFailure, ProviderFailureReason, ProviderRoute,
        RetryAccounting, UpstreamErrorKind,
    };
    if value.get("type")?.as_str()? != "error"
        || value.pointer("/error/type")?.as_str()? != "invalid_request_error"
        || !value
            .pointer("/error/message")?
            .as_str()?
            .starts_with("prompt is too long: ")
    {
        return None;
    }
    Some(LoopError::ProviderFailure(Box::new(ProviderFailure {
        route: ProviderRoute::Unknown,
        reason: ProviderFailureReason::InvalidRequest,
        last_attempt_reason: Some(ProviderFailureReason::InvalidRequest),
        upstream: ProviderClassification {
            error_type: UpstreamErrorKind::InvalidRequestError,
            code: UpstreamErrorKind::ContextLengthExceeded,
            http_status: status,
        },
        accounting: RetryAccounting::default(),
    })))
}

#[cfg(test)]
mod context_length_tests {
    use super::*;

    #[test]
    fn only_structured_prompt_too_long_is_classified_without_payload() {
        let body = r#"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: SECRET"}}"#;
        let error = context_length_error(body, Some(400)).unwrap();
        assert_eq!(
            error.provider_failure().unwrap().upstream.code,
            agentkit_loop::UpstreamErrorKind::ContextLengthExceeded
        );
        assert_eq!(
            error.provider_failure().unwrap().route,
            agentkit_loop::ProviderRoute::Unknown
        );
        assert!(!format!("{error:?} {error}").contains("SECRET"));
        assert!(context_length_error(body, None).is_some());
        for status in [401, 403, 429, 500] {
            assert!(context_length_error(body, Some(status)).is_none());
        }
        for body in [
            "prompt is too long: SECRET",
            "{}",
            r#"{"type":"error","error":{"type":"invalid_request_error","message":"too many tokens"}}"#,
            r#"{"type":"error","error":{"type":"authentication_error","message":"prompt is too long: SECRET"}}"#,
            r#"{"type":"message","error":{"type":"invalid_request_error","message":"prompt is too long: SECRET"}}"#,
        ] {
            assert!(context_length_error(body, Some(400)).is_none());
        }
    }
}
