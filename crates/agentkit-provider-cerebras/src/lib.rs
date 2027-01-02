//! Cerebras Inference API adapter for the agentkit agent loop.
//!
//! This crate implements the agentkit [`ModelAdapter`] directly against
//! Cerebras' `/v1/chat/completions` endpoint.
//!
//! Streaming is on by default. Toggle via [`CerebrasConfig::with_streaming`].
//!
//! # Quick start
//!
//! ```rust,ignore
//! use agentkit_loop::{Agent, SessionConfig};
//! use agentkit_provider_cerebras::{CerebrasAdapter, CerebrasConfig};
//!
//! #[tokio::main]
//! async fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let config = CerebrasConfig::from_env()?;
//!     let adapter = CerebrasAdapter::new(config)?;
//!     let agent = Agent::builder().model(adapter).build()?;
//!     let _driver = agent.start(SessionConfig::new("demo")).await?;
//!     Ok(())
//! }
//! ```

pub mod config;
pub mod error;
pub mod models;
pub mod rate_limit;
pub mod request;
pub mod response;
pub mod version;

#[cfg(feature = "batch")]
pub mod batch;
#[cfg(feature = "compression")]
pub mod compression;
#[cfg(feature = "batch")]
pub mod files;

mod sse;
mod stream;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use agentkit_core::TurnCancellation;
use agentkit_http::{
    Authentication, AuthenticationAttempt, AuthenticationProvider, BodyStream, Bytes, Http,
    HttpError, HttpRejection, HttpRequestBuilder, HttpResponse, LogicalDeadline, ResilienceConfig,
    RetryCause, StatusCode, StreamIdleTimer, TruncatedStreamDetector, is_retryable_body_read,
    is_retryable_status, retry_hint, run_bounded, sleep as resilience_sleep,
};
use agentkit_loop::{
    LoopError, ModelAdapter, ModelSession, ModelTurn, ModelTurnEvent, ProviderClassification,
    ProviderFailureReason, SessionConfig, TurnRequest,
};
use agentkit_loop::{
    ProviderRoute, RetryLimits, RetryObserver,
    inference::{Action, Fault, Recovery, StopReason},
};
#[cfg(test)]
use async_trait::async_trait;
use futures_util::future::{BoxFuture, Either, select};

pub use crate::config::{
    CerebrasConfig, DEFAULT_BASE_URL, DEFAULT_VERSION_PATCH, OutputFormat, PartKindName,
    ReasoningConfig, ReasoningEffort, ReasoningFormat, ToolChoice,
};
pub use crate::error::{BuildError, CerebrasError, ResponseError};
pub use crate::models::{ModelObject, ModelsClient};
pub use crate::rate_limit::RateLimitSnapshot;

#[cfg(feature = "predicted-outputs")]
pub use crate::config::Prediction;
#[cfg(feature = "compression")]
pub use crate::config::{CompressionConfig, RequestEncoding};
#[cfg(feature = "service-tiers")]
pub use crate::config::{QueueThreshold, ServiceTier};

#[cfg(feature = "batch")]
pub use crate::batch::{
    BatchClient, BatchItem, BatchJob, BatchOutcome, BatchRequestCounts, BatchStatus, ChatOverrides,
};
#[cfg(feature = "batch")]
pub use crate::files::{FileObject, FilePurpose, FilesClient};

use crate::stream::{EventTranslator, SseDecoder};

/// Model adapter that connects the agentkit agent loop to Cerebras'
/// `/v1/chat/completions` endpoint.
#[derive(Clone)]
pub struct CerebrasAdapter {
    client: Http,
    config: Arc<CerebrasConfig>,
    last_rate_limit: Arc<Mutex<Option<RateLimitSnapshot>>>,
}

impl CerebrasAdapter {
    /// Creates a new adapter from the given configuration, building a default
    /// reqwest-backed HTTP client.
    pub fn new(config: CerebrasConfig) -> Result<Self, CerebrasError> {
        config.validate()?;
        let client = reqwest::Client::builder()
            .build()
            .map(Http::new)
            .map_err(|error| CerebrasError::Http(HttpError::request(error)))?;
        Self::with_client(config, client)
    }

    /// Creates a new adapter using a pre-configured [`Http`] client.
    pub fn with_client(config: CerebrasConfig, client: Http) -> Result<Self, CerebrasError> {
        config.validate()?;
        Ok(Self {
            client,
            config: Arc::new(config),
            last_rate_limit: Arc::new(Mutex::new(None)),
        })
    }

    /// Overrides the configured authentication.
    pub fn with_authentication(mut self, authentication: impl Into<Authentication>) -> Self {
        Arc::make_mut(&mut self.config).authentication = authentication.into();
        self
    }

    /// Overrides authentication with a custom refresh-capable provider.
    pub fn with_authentication_provider<P: AuthenticationProvider>(self, provider: P) -> Self {
        self.with_authentication(Authentication::new(provider))
    }

    /// Configures request and stream retries and timeouts.
    pub fn with_resilience(mut self, resilience: ResilienceConfig) -> Self {
        Arc::make_mut(&mut self.config).resilience = Some(resilience);
        self
    }

    /// Reads the latest rate-limit snapshot, if any response has been received.
    pub fn last_rate_limit(&self) -> Option<RateLimitSnapshot> {
        self.last_rate_limit.lock().ok()?.clone()
    }

    /// Returns a typed client over `/v1/models`.
    pub fn models(&self) -> ModelsClient<'_> {
        ModelsClient::new(&self.client, self.config.clone())
    }

    /// Returns a typed client over the Batch API.
    #[cfg(feature = "batch")]
    pub fn batches(&self) -> BatchClient<'_> {
        BatchClient::new(&self.client, self.config.clone())
    }

    /// Returns a typed client over the Files API.
    #[cfg(feature = "batch")]
    pub fn files(&self) -> FilesClient<'_> {
        FilesClient::new(&self.client, self.config.clone())
    }
}

/// An active session against the Cerebras chat-completions endpoint.
pub struct CerebrasSession {
    client: Http,
    config: Arc<CerebrasConfig>,
    rate_limit_slot: Arc<Mutex<Option<RateLimitSnapshot>>>,
    observer: Option<Arc<dyn RetryObserver>>,
}

/// A single Cerebras chat-completions turn in progress.
pub struct CerebrasTurn {
    recovery: Arc<Recovery>,
    inner: TurnInner,
}

enum TurnInner {
    Buffered { events: VecDeque<ModelTurnEvent> },
    Streaming(Box<StreamingState>),
}

type ReplayFuture = BoxFuture<'static, Result<(BodyStream, TruncatedStreamDetector), LoopError>>;
type StreamReplay =
    Box<dyn FnMut(RetryCause, Fault, Option<TurnCancellation>) -> ReplayFuture + Send>;

struct StreamingState {
    body: BodyStream,
    decoder: SseDecoder,
    translator: EventTranslator,
    pending: VecDeque<ModelTurnEvent>,
    eof: bool,
    visible_output: bool,
    idle_timeout: Option<Duration>,
    idle_timer: StreamIdleTimer,
    deadline: Option<LogicalDeadline>,
    integrity: TruncatedStreamDetector,
    replay: Option<StreamReplay>,
    reopening: Option<ReplayFuture>,
}

#[cfg(any(feature = "batch", test))]
struct GuardedBodyStream {
    body: Option<BodyStream>,
    idle_timeout: Option<Duration>,
    idle_timer: StreamIdleTimer,
    deadline: Option<LogicalDeadline>,
    integrity: TruncatedStreamDetector,
}

#[cfg(any(feature = "batch", test))]
impl futures_util::Stream for GuardedBodyStream {
    type Item = Result<Bytes, HttpError>;

    fn poll_next(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let Some(body) = this.body.as_mut() else {
            return std::task::Poll::Ready(None);
        };
        match this
            .idle_timer
            .poll_next_chunk(cx, body, this.idle_timeout, this.deadline.as_ref())
        {
            std::task::Poll::Pending => std::task::Poll::Pending,
            std::task::Poll::Ready(Ok(Some(bytes))) => {
                this.integrity.observe(&bytes);
                std::task::Poll::Ready(Some(Ok(bytes)))
            }
            std::task::Poll::Ready(Ok(None)) => {
                this.body = None;
                this.idle_timer.reset_pending();
                match this.integrity.finish() {
                    Ok(()) => std::task::Poll::Ready(None),
                    Err(error) => std::task::Poll::Ready(Some(Err(error))),
                }
            }
            std::task::Poll::Ready(Err(error)) => {
                this.body = None;
                this.idle_timer.reset_pending();
                std::task::Poll::Ready(Some(Err(error)))
            }
        }
    }
}

pub(crate) struct BufferedResponse {
    status: StatusCode,
    body: Bytes,
}

impl BufferedResponse {
    pub(crate) fn status(&self) -> StatusCode {
        self.status
    }

    pub(crate) async fn text(self) -> Result<String, HttpError> {
        String::from_utf8(self.body.to_vec()).map_err(|error| HttpError::Body(Box::new(error)))
    }

    pub(crate) async fn json<T: serde::de::DeserializeOwned>(self) -> Result<T, HttpError> {
        serde_json::from_slice(&self.body).map_err(HttpError::Deserialize)
    }
}

/// Authentication and resilience state for one replayable logical request.
#[derive(Clone)]
pub(crate) struct RequestExecutor {
    client: Http,
    authentication: Authentication,
    authentication_attempt: Arc<Mutex<Option<AuthenticationAttempt>>>,
    reauthenticated: Arc<AtomicBool>,
    inference: bool,
    streaming: bool,
    resilience: Option<ResilienceConfig>,
    deadline: Option<LogicalDeadline>,
    retries_used: Arc<AtomicUsize>,
    started: Instant,
}

impl RequestExecutor {
    pub(crate) fn new(
        client: &Http,
        authentication: Authentication,
        resilience: Option<ResilienceConfig>,
    ) -> Self {
        let deadline = resilience
            .as_ref()
            .and_then(ResilienceConfig::logical_deadline);
        Self {
            client: client.clone(),
            authentication,
            authentication_attempt: Arc::new(Mutex::new(None)),
            reauthenticated: Arc::new(AtomicBool::new(false)),
            inference: false,
            streaming: false,
            resilience,
            deadline,
            retries_used: Arc::new(AtomicUsize::new(0)),
            started: Instant::now(),
        }
    }

    fn attempt_timeout(&self) -> Option<Duration> {
        self.resilience
            .as_ref()
            .and_then(|config| config.attempt_timeout)
    }

    async fn authenticate(
        &self,
        previous: Option<&AuthenticationAttempt>,
    ) -> Result<AuthenticationAttempt, HttpError> {
        if previous.is_none()
            && !(self.inference && self.authentication.refresh_before_retry())
            && let Some(existing) = self
                .authentication_attempt
                .lock()
                .map_err(|_| HttpError::Other("authentication state lock poisoned".into()))?
                .clone()
        {
            return Ok(existing);
        }

        let attempt = run_bounded(
            self.authentication.authenticate(previous),
            self.resilience
                .as_ref()
                .map(|config| config.attempt_timeout.unwrap_or(Duration::from_secs(30))),
            self.deadline.as_ref(),
            "authentication",
        )
        .await?;
        *self
            .authentication_attempt
            .lock()
            .map_err(|_| HttpError::Other("authentication state lock poisoned".into()))? =
            Some(attempt.clone());
        Ok(attempt)
    }

    // Only files, batches and models use the auxiliary retry policy below.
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

    async fn wait_before_retry(&self, retry_number: usize) -> Result<(), HttpError> {
        let delay = self.retry_delay(retry_number, None);
        self.wait_for_retry_delay(delay).await
    }

    async fn wait_for_retry_delay(&self, delay: Duration) -> Result<(), HttpError> {
        run_bounded(
            async {
                resilience_sleep(delay).await;
                Ok(())
            },
            None,
            self.deadline.as_ref(),
            "retry backoff",
        )
        .await?;
        Ok(())
    }

    async fn execute_attempt(
        &self,
        request: agentkit_http::HttpRequest,
        recovery: Option<&Recovery>,
    ) -> Result<HttpResponse, HttpError> {
        // Header setup is independent of the idle window between SSE chunks.
        let setup = self
            .resilience
            .as_ref()
            .map(|config| config.attempt_timeout.unwrap_or(Duration::from_secs(300)));
        let started = Instant::now();
        let response = run_bounded(
            async {
                if let Some(recovery) = recovery {
                    recovery.started_attempt();
                }
                self.client.execute(request).await
            },
            setup,
            self.deadline.as_ref(),
            "HTTP request attempt",
        )
        .await?;
        if response.status().is_success()
            && self.streaming
            && let Some(timeout) = self.attempt_timeout()
        {
            return Ok(response.with_attempt_timeout(started, timeout));
        }
        Ok(response)
    }

    async fn read_response_vec(&self, response: HttpResponse) -> Result<Vec<u8>, HttpError> {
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
                let mut body = response.bytes_stream();
                let mut idle_timer = StreamIdleTimer::new();
                let mut bytes = Vec::new();
                while let Some(chunk) = idle_timer
                    .next_chunk(&mut body, idle, self.deadline.as_ref())
                    .await?
                {
                    if !chunk.is_empty() {
                        let next_len = bytes.len().saturating_add(chunk.len());
                        if next_len > bytes.capacity() && hint > next_len {
                            let target = hint.min(next_len.saturating_mul(2));
                            bytes.reserve(target.saturating_sub(bytes.len()));
                        }
                        bytes.extend_from_slice(&chunk);
                    }
                }
                Ok(bytes)
            },
            timeout,
            self.deadline.as_ref(),
            "HTTP response body",
        )
        .await
    }

    async fn read_response_bytes(&self, response: HttpResponse) -> Result<Bytes, HttpError> {
        self.read_response_vec(response).await.map(Bytes::from)
    }

    #[cfg(feature = "batch")]
    pub(crate) async fn read_response_text(
        &self,
        response: HttpResponse,
    ) -> Result<String, HttpError> {
        let bytes = self.read_response_vec(response).await?;
        String::from_utf8(bytes).map_err(HttpError::body)
    }

    #[cfg(any(feature = "batch", test))]
    pub(crate) async fn execute<F>(&self, build: F) -> Result<HttpResponse, HttpError>
    where
        F: Fn() -> HttpRequestBuilder,
    {
        self.execute_inner(build, true).await
    }

    #[cfg(feature = "batch")]
    pub(crate) async fn execute_without_retries<F>(
        &self,
        build: F,
    ) -> Result<HttpResponse, HttpError>
    where
        F: Fn() -> HttpRequestBuilder,
    {
        self.execute_inner(build, false).await
    }

    async fn execute_inner<F>(&self, build: F, retry_safe: bool) -> Result<HttpResponse, HttpError>
    where
        F: Fn() -> HttpRequestBuilder,
    {
        loop {
            let authentication = self.authenticate(None).await?;
            let request = build().headers(authentication.headers().clone()).build()?;
            match self.execute_attempt(request, None).await {
                Ok(response) => {
                    if response.status() == StatusCode::UNAUTHORIZED
                        && !self.reauthenticated.swap(true, Ordering::SeqCst)
                    {
                        drop(response);
                        self.authenticate(Some(&authentication)).await?;
                        continue;
                    }
                    if retry_safe
                        && is_retryable_status(response.status())
                        && let Some(number) = self.reserve_retry()
                    {
                        let delay = self.retry_delay(number, Some(response.headers()));
                        drop(response);
                        self.wait_for_retry_delay(delay).await?;
                        continue;
                    }
                    return Ok(response);
                }
                Err(error) if retry_safe && error.is_retryable_transport() => {
                    if let Some(retry_number) = self.reserve_retry() {
                        self.wait_before_retry(retry_number).await?;
                        continue;
                    }
                    return Err(error);
                }
                Err(error) => return Err(error),
            }
        }
    }

    pub(crate) async fn execute_buffered<F>(&self, build: F) -> Result<BufferedResponse, HttpError>
    where
        F: Fn() -> HttpRequestBuilder,
    {
        self.execute_buffered_inner(build, true).await
    }

    #[cfg(any(feature = "batch", test))]
    pub(crate) async fn execute_buffered_without_retries<F>(
        &self,
        build: F,
    ) -> Result<BufferedResponse, HttpError>
    where
        F: Fn() -> HttpRequestBuilder,
    {
        self.execute_buffered_inner(build, false).await
    }

    async fn execute_buffered_inner<F>(
        &self,
        build: F,
        retry_safe: bool,
    ) -> Result<BufferedResponse, HttpError>
    where
        F: Fn() -> HttpRequestBuilder,
    {
        loop {
            let response = self.execute_inner(&build, retry_safe).await?;
            let status = response.status();
            match self.read_response_bytes(response).await {
                Ok(body) => return Ok(BufferedResponse { status, body }),
                Err(error) if retry_safe && is_retryable_body_read(status, &error) => {
                    if let Some(retry_number) = self.reserve_retry() {
                        self.wait_before_retry(retry_number).await?;
                        continue;
                    }
                    return Err(error);
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Applies the configured logical deadline, idle timeout, and content-length
    /// truncation check without changing the public `BodyStream` type. The
    /// stream reports failures but never replays after it has been returned.
    #[cfg(any(feature = "batch", test))]
    pub(crate) fn guard_body_stream(&self, response: HttpResponse) -> BodyStream {
        if self.resilience.is_none() {
            return response.bytes_stream();
        }
        Box::pin(GuardedBodyStream {
            idle_timeout: self
                .resilience
                .as_ref()
                .and_then(|resilience| resilience.stream_idle_timeout),
            idle_timer: StreamIdleTimer::new(),
            deadline: self.deadline.clone(),
            integrity: TruncatedStreamDetector::from_headers(response.headers()),
            body: Some(response.bytes_stream()),
        })
    }
}

#[derive(Clone)]
struct InferenceRequest {
    cancellation: Option<TurnCancellation>,
    recovery: Arc<Recovery>,
    executor: RequestExecutor,
    config: Arc<CerebrasConfig>,
    body: Bytes,
    content_type: &'static str,
    content_encoding: Option<&'static str>,
    extra_headers: Vec<(&'static str, String)>,
    rate_limit_slot: Arc<Mutex<Option<RateLimitSnapshot>>>,
}

/// Sanitized classification of an error frame, for failures reported after a retry.
fn classify_error_frame(event: &sse::SseEvent) -> Option<ProviderClassification> {
    let value: serde_json::Value = serde_json::from_str(&event.data).ok()?;
    if event.name.as_deref() != Some("error")
        && value.get("error").is_none()
        && value.get("code").is_none()
        && value.get("type").is_none()
    {
        return None;
    }
    Some(classify(&value))
}

fn classify(value: &serde_json::Value) -> ProviderClassification {
    let error = value.get("error").unwrap_or(value);
    let kind = |field: &str| {
        if error[field] == "model_not_found" {
            return agentkit_loop::UpstreamErrorKind::InvalidRequestError;
        }
        error
            .get(field)
            .filter(|kind| kind.is_string())
            .and_then(|kind| serde_json::from_value(kind.clone()).ok())
            .unwrap_or_default()
    };
    let mut result = ProviderClassification {
        code: kind("code"),
        error_type: kind("type"),
        http_status: value
            .get("status_code")
            .and_then(serde_json::Value::as_u64)
            .and_then(|status| u16::try_from(status).ok()),
    };
    if result.error_type == agentkit_loop::UpstreamErrorKind::ContextLengthExceeded {
        std::mem::swap(&mut result.code, &mut result.error_type);
    }
    result
}

fn recovery(config: &ResilienceConfig, observer: Option<Arc<dyn RetryObserver>>) -> Arc<Recovery> {
    Arc::new(Recovery::new(
        ProviderRoute::Cerebras,
        observer,
        config.max_retries,
        config.retry_budget,
        config.initial_backoff,
        config.max_backoff,
    ))
}

fn upstream_fault(reason: ProviderFailureReason, source: ProviderClassification) -> Fault {
    use agentkit_loop::UpstreamErrorKind as Kind;
    let fault = Fault::new(reason).upstream(source);
    if source.http_status == Some(401)
        || [source.code, source.error_type].iter().any(|kind| {
            matches!(
                kind,
                Kind::InvalidApiKey
                    | Kind::InvalidAuthentication
                    | Kind::AuthenticationError
                    | Kind::Unauthorized
            )
        })
    {
        fault.credentials()
    } else {
        fault
    }
}

/// Separates a failure to retry from a local stop.
fn http_fault(error: &HttpError, fallback: ProviderFailureReason) -> Result<Fault, LoopError> {
    if let HttpError::Request(source) = error
        && let Some(status) = source
            .downcast_ref::<reqwest::Error>()
            .and_then(reqwest::Error::status)
    {
        return Ok(upstream_fault(
            ProviderFailureReason::HttpStatus,
            ProviderClassification {
                http_status: Some(status.as_u16()),
                ..Default::default()
            },
        ));
    }
    Ok(Fault::new(match error {
        HttpError::Timeout {
            operation: "logical request retry budget",
            ..
        } => return Err(StopReason::DeadlineReached.error()),
        HttpError::Timeout {
            operation: "response stream idle",
            ..
        } => ProviderFailureReason::IdleTimeout,
        HttpError::Timeout { .. } => ProviderFailureReason::AttemptTimeout,
        _ if error.is_unsendable() => return Err(StopReason::InvalidInput.error()),
        _ if error.is_retryable_transport() => ProviderFailureReason::Transport,
        _ => fallback,
    }))
}

impl InferenceRequest {
    async fn recover(&self, fault: Fault, cause: Option<RetryCause>) -> Result<bool, LoopError> {
        let number = self.recovery.retries();
        let action = self.recovery.decide(fault);
        let delay = match action {
            Action::Refresh(delay) | Action::Retry(delay) => delay,
            Action::Stop(stop) => return Err(stop.error()),
            Action::RepairContext => return Err(self.recovery.context_error()),
        };
        if let Some(cause) = cause {
            self.executor
                .client
                .observe_retry(self.executor.started, number, delay, cause);
        }
        self.recovery.wait(delay).await?;
        Ok(matches!(action, Action::Refresh(_)))
    }

    async fn authenticate(
        &self,
        previous: Option<&AuthenticationAttempt>,
    ) -> Result<AuthenticationAttempt, LoopError> {
        loop {
            match self.executor.authenticate(previous).await {
                Ok(attempt) => return Ok(attempt),
                Err(error) => {
                    let fault = http_fault(&error, ProviderFailureReason::Authentication)?;
                    self.recover(fault, None).await?;
                }
            }
        }
    }

    async fn open_response(&self, refresh: bool) -> Result<HttpResponse, LoopError> {
        let mut refreshed = if refresh {
            let attempt = self
                .executor
                .authentication_attempt
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            Some(self.authenticate(attempt.as_ref()).await?)
        } else {
            None
        };
        loop {
            let auth = match refreshed.take() {
                Some(attempt) => attempt,
                None => self.authenticate(None).await?,
            };
            let request = self
                .build()
                .headers(auth.headers().clone())
                .build()
                .map_err(|_| StopReason::InvalidInput.error())?;
            if self
                .cancellation
                .as_ref()
                .is_some_and(TurnCancellation::is_cancelled)
            {
                return Err(LoopError::Cancelled);
            }
            let response = match self
                .executor
                .execute_attempt(request, Some(&self.recovery))
                .await
            {
                Ok(response) => response,
                Err(error) => {
                    let fault = http_fault(&error, ProviderFailureReason::Transport)?;
                    if self.recover(fault, Some(RetryCause::Transport)).await? {
                        refreshed = Some(self.authenticate(Some(&auth)).await?);
                    }
                    continue;
                }
            };
            self.recovery.received_status(response.status().as_u16());
            let snapshot = RateLimitSnapshot::from_headers(response.headers());
            if let Ok(mut slot) = self.rate_limit_slot.lock() {
                *slot = Some(snapshot);
            }
            if response.status().is_success() {
                return Ok(response);
            }
            let mut rejection = HttpRejection::from_response(&response);
            let hint = retry_hint(response.headers());
            let upstream = self.inspect_rejection(response).await;
            rejection.classification = upstream.code.diagnostic_label();
            rejection.error_type = upstream.error_type.diagnostic_label();
            let fault = upstream_fault(ProviderFailureReason::HttpStatus, upstream).hint(hint);
            let terminal = |_: &LoopError| {
                self.executor
                    .client
                    .observe_rejection(self.executor.started, rejection.clone())
            };
            if self
                .recover(fault, Some(RetryCause::HttpRejection(rejection.clone())))
                .await
                .inspect_err(terminal)?
            {
                refreshed = Some(self.authenticate(Some(&auth)).await.inspect_err(terminal)?);
            }
        }
    }

    async fn inspect_rejection(&self, response: HttpResponse) -> ProviderClassification {
        let status = response.status();
        let deadline = self.executor.deadline.as_ref();
        let timeout = Duration::from_secs(2);
        let inspect = async {
            let mut body = response.bytes_stream();
            let mut idle_timer = StreamIdleTimer::new();
            let mut bytes = Vec::new();
            while let Some(chunk) = idle_timer.next_chunk(&mut body, None, deadline).await? {
                if bytes.len().saturating_add(chunk.len()) > 64 * 1024 {
                    return Ok(None);
                }
                bytes.extend_from_slice(&chunk);
            }
            Ok(serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        };
        let timeout = self
            .executor
            .attempt_timeout()
            .unwrap_or(timeout)
            .min(timeout);
        let mut upstream = run_bounded(inspect, Some(timeout), deadline, "HTTP rejection body")
            .await
            .ok()
            .flatten()
            .as_ref()
            .map(classify)
            .unwrap_or_default();
        upstream.http_status = Some(status.as_u16());
        upstream
    }

    fn build(&self) -> HttpRequestBuilder {
        let url = format!("{}/chat/completions", self.config.base_url);
        let mut builder = self
            .executor
            .client
            .post(&url)
            .header("Content-Type", self.content_type);
        if let Some(encoding) = self.content_encoding {
            builder = builder.header("Content-Encoding", encoding);
        }
        if let Some(patch) = self.config.version_patch {
            builder = builder.header(
                crate::version::VERSION_PATCH_HEADER,
                crate::version::format_version_patch(patch),
            );
        }
        for (name, value) in &self.extra_headers {
            builder = builder.header(*name, value.clone());
        }
        builder = builder.header(
            "User-Agent",
            concat!("agentkit-provider-cerebras/", env!("CARGO_PKG_VERSION")),
        );
        if self.config.streaming {
            builder = builder.header("Accept", "text/event-stream");
        }
        for (name, value) in &self.config.extra_headers {
            builder = builder.header(name.as_str(), value.as_str());
        }
        builder.body(self.body.clone())
    }

    async fn read_body(&self, response: HttpResponse) -> Result<String, HttpError> {
        let mut integrity = TruncatedStreamDetector::from_headers(response.headers());
        let bytes = self.executor.read_response_bytes(response).await?;
        integrity.observe(&bytes);
        integrity.finish()?;
        String::from_utf8(bytes.to_vec()).map_err(|error| {
            HttpError::Other(format!("invalid UTF-8 in Cerebras response: {error}"))
        })
    }

    async fn replay_stream(
        &self,
        cause: RetryCause,
        fault: Fault,
    ) -> Result<(BodyStream, TruncatedStreamDetector), LoopError> {
        let refresh = self.recover(fault, Some(cause)).await?;
        let response = self.open_response(refresh).await?;
        let integrity = TruncatedStreamDetector::from_headers(response.headers());
        Ok((response.bytes_stream(), integrity))
    }
}

impl ModelAdapter for CerebrasAdapter {
    type Session = CerebrasSession;

    async fn start_session(&self, _: SessionConfig) -> Result<Self::Session, LoopError> {
        Ok(CerebrasSession {
            client: self.client.clone(),
            config: self.config.clone(),
            rate_limit_slot: self.last_rate_limit.clone(),
            observer: None,
        })
    }

    fn provider_name(&self) -> Option<&str> {
        Some("cerebras")
    }
}

impl ModelSession for CerebrasSession {
    type Turn = CerebrasTurn;

    fn retry_limits(&self) -> RetryLimits {
        let policy = self.config.resilience.clone().unwrap_or_default();
        RetryLimits {
            max_retries: policy.max_retries,
            budget: policy.retry_budget,
        }
    }

    fn set_retry_observer(&mut self, observer: Option<Arc<dyn RetryObserver>>) {
        self.observer = observer;
    }
    async fn begin_turn(
        &mut self,
        turn_request: TurnRequest,
        cancellation: Option<&TurnCancellation>,
    ) -> Result<CerebrasTurn, LoopError> {
        let config = self.config.clone();
        let rate_limit_slot = self.rate_limit_slot.clone();

        let limits = config.resilience.clone().unwrap_or_default();
        let recovery = recovery(&limits, self.observer.clone());
        let mut executor = RequestExecutor::new(
            &self.client,
            config.authentication.clone(),
            Some(limits.clone()),
        );
        executor.inference = true;
        executor.streaming = config.streaming;
        let request_future = async {
            let built = request::build_chat_body(&config, &turn_request)
                .map_err(|_| StopReason::InvalidInput.error())?;

            #[cfg(feature = "compression")]
            let (body, content_type, content_encoding) = match &config.compression {
                Some(cfg) => {
                    let encoded = crate::compression::encode_body(&built.body, cfg)
                        .map_err(|_| StopReason::InvalidInput.error())?;
                    (
                        Bytes::from(encoded.body),
                        encoded.content_type,
                        encoded.content_encoding,
                    )
                }
                None => (
                    Bytes::from(
                        serde_json::to_vec(&built.body)
                            .map_err(|_| StopReason::InvalidInput.error())?,
                    ),
                    "application/json",
                    None,
                ),
            };
            #[cfg(not(feature = "compression"))]
            let (body, content_type, content_encoding) = (
                Bytes::from(
                    serde_json::to_vec(&built.body)
                        .map_err(|_| StopReason::InvalidInput.error())?,
                ),
                "application/json",
                None::<&'static str>,
            );

            let inference_request = InferenceRequest {
                cancellation: cancellation.cloned(),
                executor,
                recovery: recovery.clone(),
                config: config.clone(),
                body,
                content_type,
                content_encoding,
                extra_headers: built.extra_headers,
                rate_limit_slot,
            };

            let mut refresh = false;
            loop {
                let response = inference_request
                    .open_response(std::mem::take(&mut refresh))
                    .await?;
                if config.streaming {
                    let integrity = TruncatedStreamDetector::from_headers(response.headers());
                    let idle_timeout = limits.stream_idle_timeout;
                    let replay = Some({
                        let inference_request = inference_request.clone();
                        Box::new(
                            move |cause, fault, cancellation: Option<TurnCancellation>| {
                                let mut inference_request = inference_request.clone();
                                if cancellation.is_some() {
                                    inference_request.cancellation = cancellation;
                                }
                                Box::pin(async move {
                                    inference_request.replay_stream(cause, fault).await
                                }) as BoxFuture<'static, _>
                            },
                        ) as StreamReplay
                    });
                    return Ok(CerebrasTurn {
                        recovery: recovery.clone(),
                        inner: TurnInner::Streaming(Box::new(StreamingState {
                            body: response.bytes_stream(),
                            decoder: SseDecoder::new(),
                            translator: EventTranslator::new(),
                            pending: VecDeque::new(),
                            eof: false,
                            visible_output: false,
                            idle_timeout,
                            idle_timer: StreamIdleTimer::new(),
                            reopening: None,
                            deadline: inference_request.executor.deadline.clone(),
                            integrity,
                            replay,
                        })),
                    });
                }

                let body_text = match inference_request.read_body(response).await {
                    Ok(body) => body,
                    Err(error) => {
                        refresh = inference_request
                            .recover(
                                http_fault(&error, ProviderFailureReason::Protocol)?,
                                Some(RetryCause::from_stream_error(&error)),
                            )
                            .await?;
                        continue;
                    }
                };
                match response::build_turn_from_response(&body_text) {
                    Ok(events) => {
                        return Ok(CerebrasTurn {
                            recovery: recovery.clone(),
                            inner: TurnInner::Buffered { events },
                        });
                    }
                    Err(_) => {
                        let fault = if let Ok(value) =
                            serde_json::from_str::<serde_json::Value>(&body_text)
                            && (value.get("error").is_some()
                                || value.get("code").is_some()
                                || value.get("type").is_some())
                        {
                            let mut upstream = classify(&value);
                            upstream.http_status.get_or_insert(200);
                            upstream_fault(ProviderFailureReason::ResponseFailed, upstream)
                        } else {
                            Fault::new(ProviderFailureReason::Protocol)
                        };
                        refresh = inference_request
                            .recover(fault, Some(RetryCause::ProviderFailure))
                            .await?;
                    }
                }
            }
        };
        if cancellation.is_some_and(TurnCancellation::is_cancelled) {
            return Err(recovery.finish(LoopError::Cancelled));
        }
        if let Some(cancellation) = cancellation {
            futures_util::pin_mut!(request_future);
            let cancelled = cancellation.cancelled();
            futures_util::pin_mut!(cancelled);
            match select(cancelled, request_future).await {
                Either::Right((result, _)) => result,
                Either::Left((_, _)) => Err(LoopError::Cancelled),
            }
        } else {
            request_future.await
        }
        .map_err(|error| recovery.finish(error))
    }

    fn model_name(&self) -> Option<&str> {
        Some(&self.config.model)
    }

    fn provider_name(&self) -> Option<&str> {
        Some("cerebras")
    }
}

impl ModelTurn for CerebrasTurn {
    fn on_cancelled(&mut self) {
        self.on_stopped(StopReason::Cancelled);
    }

    fn on_stopped(&mut self, reason: StopReason) {
        let _ = self.recovery.finish(reason.error());
    }
    async fn next_event(
        &mut self,
        cancellation: Option<&TurnCancellation>,
    ) -> Result<Option<ModelTurnEvent>, LoopError> {
        if cancellation.is_some_and(TurnCancellation::is_cancelled) {
            return Err(self.recovery.finish(LoopError::Cancelled));
        }
        let result = match &mut self.inner {
            TurnInner::Buffered { events } => Ok(events.pop_front()),
            TurnInner::Streaming(state) => next_streaming_event(state, cancellation).await,
        };
        if matches!(result, Ok(Some(ModelTurnEvent::Finished(_)))) {
            self.recovery.succeed();
        }
        result.map_err(|error| self.recovery.finish(error))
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
            TurnInner::Streaming(state) if state.reopening.is_none() => {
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
            Either::Right((chunk, _)) => Ok(chunk),
            Either::Left((_, _)) => Err(LoopError::Cancelled),
        }
    } else {
        Ok(next.await)
    }
}

async fn next_streaming_event(
    state: &mut StreamingState,
    cancellation: Option<&TurnCancellation>,
) -> Result<Option<ModelTurnEvent>, LoopError> {
    let StreamingState {
        body,
        decoder,
        translator,
        pending,
        eof,
        visible_output,
        idle_timeout,
        idle_timer,
        deadline,
        integrity,
        replay,
        reopening,
    } = state;
    loop {
        // Keep the reservation and pending send across dropped next_event polls.
        if let Some(replay_future) = reopening.as_mut() {
            let replayed = if let Some(cancellation) = cancellation.as_ref() {
                let cancelled = cancellation.cancelled();
                futures_util::pin_mut!(cancelled);
                match select(cancelled, replay_future).await {
                    Either::Right((result, _)) => result,
                    Either::Left((_, _)) => Err(LoopError::Cancelled),
                }
            } else {
                replay_future.await
            };
            *reopening = None;
            let replayed = replayed?;
            *body = replayed.0;
            *integrity = replayed.1;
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

        let chunk = next_stream_chunk(
            body,
            idle_timer,
            *idle_timeout,
            deadline.as_ref(),
            cancellation,
        )
        .await?;
        let mut upstream = None;
        let failure = match chunk {
            Ok(Some(bytes)) => {
                integrity.observe(&bytes);
                let records = decoder.feed_bytes(&bytes).map_err(|e| {
                    LoopError::Provider(format!("invalid UTF-8 in Cerebras stream: {e}"))
                });
                let result = records.and_then(|records| {
                    decoder.check_pending_record()?;
                    records.iter().try_for_each(|sse| {
                        translator
                            .handle_into(sse, pending)
                            .map(|_| ())
                            .map_err(|e| {
                                upstream = classify_error_frame(sse);
                                LoopError::Provider(e.to_string())
                            })
                    })
                });
                match result {
                    Ok(()) => continue,
                    // The response is complete. Noise after it changes nothing.
                    Err(_) if translator.is_done() => continue,
                    Err(_) => {
                        let fault = match upstream {
                            Some(source) => {
                                upstream_fault(ProviderFailureReason::ResponseFailed, source)
                            }
                            None => Fault::new(ProviderFailureReason::Protocol),
                        };
                        (RetryCause::ProviderFailure, fault)
                    }
                }
            }
            Ok(None) => {
                *eof = true;
                let reason = if integrity.finish().is_ok() && decoder.has_incomplete_utf8() {
                    ProviderFailureReason::Protocol
                } else {
                    ProviderFailureReason::Transport
                };
                (RetryCause::TruncatedStream, Fault::new(reason))
            }
            Err(error) => (
                RetryCause::from_stream_error(&error),
                http_fault(&error, ProviderFailureReason::Protocol)?,
            ),
        };
        let Some(reopen) = replay else {
            return Err(StopReason::SendLimit.error());
        };
        let (cause, fault) = failure;
        *body = Box::pin(futures_util::stream::empty());
        *reopening = Some(reopen(cause, fault, cancellation.cloned()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agentkit_core::{CancellationController, FinishReason};
    use agentkit_http::{HeaderMap, HeaderValue, HttpClient, HttpError, HttpRequest, header};
    use bytes::Bytes;
    use futures_util::{StreamExt, stream};

    struct AlwaysUnauthorized {
        authorizations: Mutex<Vec<String>>,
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

    struct FixedStatus {
        calls: AtomicUsize,
        status: StatusCode,
    }

    #[async_trait]
    impl HttpClient for FixedStatus {
        async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
            let index = self.calls.fetch_add(1, Ordering::SeqCst);
            let mut headers = HeaderMap::new();
            headers.insert(
                "x-request-id",
                HeaderValue::from_str(&format!("req_{index}")).unwrap(),
            );
            if self.status == StatusCode::TOO_MANY_REQUESTS {
                headers.insert(header::RETRY_AFTER, HeaderValue::from_static("45"));
            }
            Ok(HttpResponse::new(
                self.status,
                headers,
                request.url,
                Box::pin(stream::empty()),
            ))
        }
    }

    #[tokio::test]
    async fn later_401_refresh_uses_the_rejected_attempt_only_with_a_retry_slot() {
        let client = Arc::new(AlwaysUnauthorized {
            authorizations: std::sync::Mutex::new(Vec::new()),
        });
        let calls = Arc::new(AtomicUsize::new(0));
        let http = Http::from_arc(client.clone());
        let config = CerebrasConfig::new("key", "model").unwrap();
        let adapter = CerebrasAdapter::with_client(config, http)
            .unwrap()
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
        assert_eq!(
            error.provider_failure().unwrap().upstream.http_status,
            Some(401)
        );
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(
            *client.authorizations.lock().unwrap(),
            ["Bearer refreshed-0", "Bearer refreshed-1",]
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

    #[tokio::test]
    async fn request_executor_replays_unauthorized_exactly_once() {
        let client = Arc::new(AlwaysUnauthorized {
            authorizations: Mutex::new(Vec::new()),
        });
        let calls = Arc::new(AtomicUsize::new(0));
        let http = Http::from_arc(client.clone());
        let executor = RequestExecutor::new(
            &http,
            Authentication::new(RefreshingAuthentication {
                calls: calls.clone(),
            }),
            None,
        );

        let response = executor
            .execute(|| http.get("https://example.test/models"))
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(
            *client.authorizations.lock().unwrap(),
            ["Bearer refreshed-0", "Bearer refreshed-1"]
        );
    }

    struct RevokedAuthentication {
        fail_at: usize,
        calls: AtomicUsize,
    }

    #[async_trait]
    impl AuthenticationProvider for RevokedAuthentication {
        async fn authenticate(
            &self,
            _: Option<&AuthenticationAttempt>,
        ) -> Result<AuthenticationAttempt, HttpError> {
            if self.calls.fetch_add(1, Ordering::SeqCst) == self.fail_at {
                return Err(HttpError::Other("revoked".into()));
            }
            Ok(AuthenticationAttempt::new(HeaderMap::new(), ()))
        }
    }

    #[tokio::test]
    async fn failed_immediate_and_budgeted_refresh_preserve_terminal_401() {
        for fail_at in [1, 2] {
            let client = Arc::new(FixedStatus {
                calls: AtomicUsize::new(0),
                status: StatusCode::UNAUTHORIZED,
            });
            let observations = Arc::new(Mutex::new(Vec::new()));
            let sink = observations.clone();
            let http = Http::from_arc(client.clone())
                .with_retry_observer(move |event| sink.lock().unwrap().push(event));
            let adapter =
                CerebrasAdapter::with_client(CerebrasConfig::new("key", "model").unwrap(), http)
                    .unwrap()
                    .with_authentication_provider(RevokedAuthentication {
                        fail_at,
                        calls: AtomicUsize::new(0),
                    })
                    .with_resilience(ResilienceConfig {
                        max_retries: 1,
                        ..Default::default()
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
            assert_eq!(
                error.provider_failure().unwrap().reason,
                ProviderFailureReason::RetryExhausted
            );
            assert_eq!(client.calls.load(Ordering::SeqCst), fail_at);
            let events = observations.lock().unwrap();
            let expected = if fail_at == 1 {
                vec![("req_0", Some(0)), ("req_0", None)]
            } else {
                vec![("req_0", Some(0)), ("req_1", None)]
            };
            assert_eq!(events.len(), expected.len());
            for (event, (id, number)) in events.iter().zip(expected) {
                let RetryCause::HttpRejection(rejection) = &event.cause else {
                    panic!("expected rejection")
                };
                assert_eq!(rejection.status, StatusCode::UNAUTHORIZED);
                assert_eq!(rejection.provider_request_id.as_deref(), Some(id));
                assert_eq!(event.retry_number, number);
                assert_eq!(event.delay, number.map(|_| Duration::ZERO));
            }
        }
    }

    struct SlowAuthentication(AtomicUsize);

    #[async_trait]
    impl AuthenticationProvider for SlowAuthentication {
        async fn authenticate(
            &self,
            previous: Option<&AuthenticationAttempt>,
        ) -> Result<AuthenticationAttempt, HttpError> {
            let call = self.0.fetch_add(1, Ordering::SeqCst);
            assert_eq!(previous.is_some(), call >= 2);
            match call {
                0 | 2 => std::future::pending().await,
                1 | 3 => Ok(AuthenticationAttempt::new(HeaderMap::new(), ())),
                _ => panic!("unexpected authentication retry"),
            }
        }
    }

    #[tokio::test]
    async fn inference_retries_initial_and_refresh_timeouts_without_extra_sends() {
        let client = Arc::new(FixedStatus {
            calls: AtomicUsize::new(0),
            status: StatusCode::UNAUTHORIZED,
        });
        let observations = Arc::new(Mutex::new(Vec::new()));
        let sink = observations.clone();
        let http = Http::from_arc(client.clone())
            .with_retry_observer(move |event| sink.lock().unwrap().push(event));
        let adapter =
            CerebrasAdapter::with_client(CerebrasConfig::new("key", "model").unwrap(), http)
                .unwrap()
                .with_authentication_provider(SlowAuthentication(AtomicUsize::new(0)))
                .with_resilience(ResilienceConfig {
                    attempt_timeout: Some(Duration::from_millis(2)),
                    initial_backoff: Duration::ZERO,
                    max_retries: 3,
                    ..Default::default()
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
        assert_eq!(error.provider_failure().unwrap().accounting.attempts, 2);
        assert_eq!(client.calls.load(Ordering::SeqCst), 2);
        let events = observations.lock().unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!(events[1].retry_number, None);
        assert!(matches!(events[0].cause, RetryCause::HttpRejection(_)));
        assert_eq!(events[0].retry_number, Some(1));
    }

    #[tokio::test]
    async fn logical_deadline_starts_before_auxiliary_authentication() {
        let client = Arc::new(FixedStatus {
            calls: AtomicUsize::new(0),
            status: StatusCode::OK,
        });
        let http = Http::from_arc(client.clone());
        let resilience = ResilienceConfig {
            retry_budget: Duration::ZERO,
            ..ResilienceConfig::default()
        };
        let executor =
            RequestExecutor::new(&http, Authentication::bearer("unused"), Some(resilience));

        let error = executor
            .execute(|| http.get("https://example.test/models"))
            .await
            .unwrap_err();

        assert!(error.to_string().contains("logical request retry budget"));
        assert_eq!(client.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn unsafe_post_policy_does_not_retry_retryable_statuses() {
        let client = Arc::new(FixedStatus {
            calls: AtomicUsize::new(0),
            status: StatusCode::SERVICE_UNAVAILABLE,
        });
        let http = Http::from_arc(client.clone());
        let resilience = ResilienceConfig {
            initial_backoff: Duration::ZERO,
            max_backoff: Duration::ZERO,
            ..ResilienceConfig::unbounded()
        };
        let executor =
            RequestExecutor::new(&http, Authentication::bearer("unused"), Some(resilience));

        let response = executor
            .execute_buffered_without_retries(|| http.post("https://example.test/files"))
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(client.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn guarded_file_stream_reports_content_length_truncation() {
        let http = Http::from_arc(Arc::new(FixedStatus {
            calls: AtomicUsize::new(0),
            status: StatusCode::OK,
        }));
        let executor = RequestExecutor::new(
            &http,
            Authentication::bearer("unused"),
            Some(ResilienceConfig::default()),
        );
        let mut headers = HeaderMap::new();
        headers.insert(header::CONTENT_LENGTH, HeaderValue::from_static("5"));
        let response = HttpResponse::new(
            StatusCode::OK,
            headers,
            "https://example.test/files/1/content".into(),
            Box::pin(stream::once(async {
                Ok::<_, HttpError>(Bytes::from_static(b"123"))
            })),
        );
        let mut body = executor.guard_body_stream(response);

        assert_eq!(
            body.next().await.unwrap().unwrap(),
            Bytes::from_static(b"123")
        );
        assert!(matches!(
            body.next().await.unwrap(),
            Err(HttpError::TruncatedBody {
                expected: 5,
                received: 3
            })
        ));
        assert!(body.next().await.is_none());
    }

    struct StreamFaults(AtomicUsize);

    #[async_trait]
    impl HttpClient for StreamFaults {
        async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
            let text = |value: &str| {
                let chunk = serde_json::json!({"choices":[{"index":0,"delta":{"content":value}}]});
                format!("data: {chunk}\n\n")
            };
            let mut headers = HeaderMap::new();
            headers.insert(
                "x-ratelimit-reset-requests-day",
                HeaderValue::from_static("43200"),
            );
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
                    let complete = format!("{}data: [DONE]\n\n", text("🌱"));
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

    struct Bodies(Mutex<VecDeque<&'static [u8]>>);

    #[async_trait]
    impl HttpClient for Bodies {
        async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
            let body = self.0.lock().unwrap().pop_front().expect("unexpected send");
            Ok(HttpResponse::new(
                StatusCode::OK,
                HeaderMap::new(),
                request.url,
                Box::pin(stream::iter([Ok(Bytes::from_static(body))])),
            ))
        }
    }

    /// The rule in `agentkit_loop::inference`. Do not exempt an error here.
    #[tokio::test]
    async fn no_provider_error_stops_a_turn() {
        struct Script(Mutex<VecDeque<(u16, Vec<Bytes>)>>);
        #[async_trait]
        impl HttpClient for Script {
            async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
                let (status, chunks) = self.0.lock().unwrap().pop_front().unwrap();
                if status == 0 {
                    return Err(HttpError::request(std::io::Error::other("reset")));
                }
                Ok(HttpResponse::new(
                    StatusCode::from_u16(status).unwrap(),
                    HeaderMap::new(),
                    request.url,
                    Box::pin(stream::iter(chunks.into_iter().map(Ok))),
                ))
            }
        }
        let kinds = [
            "invalid_request_error",
            "model_not_found",
            "invalid_api_key",
            "permission_denied",
            "insufficient_quota",
            "content_policy_violation",
            "rate_limit_exceeded",
            "server_error",
            "made_up_error",
        ];
        let partial = Bytes::from_static(
            b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"}}]}\n\n",
        );
        let mut script = VecDeque::from([(0, vec![])]);
        script.extend((300..600).map(|status| (status, vec![])));
        for kind in kinds {
            let error = format!(r#"{{"error":{{"code":"{kind}"}}}}"#);
            script.push_back((400, vec![error.clone().into()]));
            let frame = Bytes::from(format!("data: {error}\n\n"));
            script.push_back((200, vec![frame.clone()]));
            script.push_back((200, vec![partial.clone(), frame]));
        }
        script.push_back((200, vec![Bytes::from_static(
            b"data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"content_filter\"}]}\n\n",
        )]));
        script.push_back((200, vec![Bytes::from_static(b"data: [DONE]\n\n")]));
        let adapter = CerebrasAdapter::with_client(
            CerebrasConfig::new("key", "model").unwrap(),
            Http::new(Script(Mutex::new(script))),
        )
        .unwrap()
        .with_resilience(ResilienceConfig {
            initial_backoff: Duration::ZERO,
            max_backoff: Duration::ZERO,
            ..ResilienceConfig::unbounded()
        });
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let mut turn = session.begin_turn(test_request(), None).await.unwrap();
        let mut superseded = 0;
        loop {
            match turn.next_event(None).await.unwrap().unwrap() {
                ModelTurnEvent::Finished(_) => break,
                ModelTurnEvent::ResponseAttemptSuperseded => superseded += 1,
                _ => {}
            }
        }
        assert!(superseded >= kinds.len());
    }

    #[tokio::test]
    async fn stream_quota_error_keeps_its_code_at_the_send_limit() {
        let body =
            b"data: {\"error\":{\"code\":\"insufficient_quota\",\"message\":\"SECRET\"}}\n\n"
                .as_slice();
        let adapter = CerebrasAdapter::with_client(
            CerebrasConfig::new("key", "model").unwrap(),
            Http::from_arc(Arc::new(Bodies(Mutex::new([body, body].into())))),
        )
        .unwrap()
        .with_resilience(ResilienceConfig {
            max_retries: 1,
            initial_backoff: Duration::ZERO,
            max_backoff: Duration::ZERO,
            ..ResilienceConfig::unbounded()
        });
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let mut turn = session.begin_turn(test_request(), None).await.unwrap();
        let error = turn.next_event(None).await.unwrap_err();
        let failure = error.provider_failure().unwrap();
        assert_eq!(failure.reason, ProviderFailureReason::RetryExhausted);
        assert_eq!(
            failure.upstream.code,
            agentkit_loop::UpstreamErrorKind::InsufficientQuota
        );
        assert_eq!(failure.accounting.attempts, 2);
        assert!(!error.to_string().contains("SECRET"));
    }

    #[tokio::test]
    async fn stream_failures_retry_until_success_or_context_overflow() {
        for (last, overflow) in [
            (
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n"
                    .as_slice(),
                false,
            ),
            (
                b"data: {\"error\":{\"code\":\"context_length_exceeded\"}}\n\n",
                true,
            ),
        ] {
            let client = Arc::new(Bodies(Mutex::new(
                [
                    b"event: error\ndata: {\"error\":{\"message\":\"x\"},\"status_code\":400}\n\n"
                        .as_slice(),
                    b"data: {\"error\":{\"code\":\"rate_limit_error\"}}\n\n",
                    b"data: not-json\n\n",
                    b"\xff",
                    last,
                ]
                .into(),
            )));
            let adapter = CerebrasAdapter::with_client(
                CerebrasConfig::new("key", "model").unwrap(),
                Http::from_arc(client.clone()),
            )
            .unwrap()
            .with_resilience(ResilienceConfig {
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
            assert!(client.0.lock().unwrap().is_empty());
        }
    }

    async fn fault_turn(idle: Option<Duration>) -> CerebrasTurn {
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
        assert_eq!(
            error.provider_failure().unwrap().last_attempt_reason,
            Some(ProviderFailureReason::AttemptTimeout)
        );
    }

    async fn fault_turn_with_policy(policy: ResilienceConfig) -> CerebrasTurn {
        let adapter = CerebrasAdapter::with_client(
            CerebrasConfig::new("key", "model").unwrap(),
            Http::from_arc(Arc::new(StreamFaults(AtomicUsize::new(0)))),
        )
        .unwrap()
        .with_resilience(policy);
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        session.begin_turn(test_request(), None).await.unwrap()
    }

    struct BadRequest {
        body: Option<&'static [u8]>,
        sent: AtomicBool,
    }

    #[async_trait]
    impl HttpClient for BadRequest {
        async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
            assert!(!self.sent.swap(true, Ordering::SeqCst), "unexpected replay");
            let body: BodyStream = match self.body {
                Some(bytes) => Box::pin(stream::iter([Ok(Bytes::from_static(bytes))])),
                None => Box::pin(stream::pending()),
            };
            Ok(HttpResponse::new(
                StatusCode::BAD_REQUEST,
                HeaderMap::new(),
                request.url,
                body,
            ))
        }
    }

    async fn bad_request_error(body: Option<&'static [u8]>, policy: ResilienceConfig) -> LoopError {
        let http = Http::new(BadRequest {
            body,
            sent: AtomicBool::new(false),
        });
        let adapter =
            CerebrasAdapter::with_client(CerebrasConfig::new("key", "model").unwrap(), http)
                .unwrap()
                .with_resilience(policy);
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        session
            .begin_turn(test_request(), None)
            .await
            .err()
            .unwrap()
    }

    #[tokio::test]
    async fn context_overflow_accepts_top_level_markers_only_without_an_error_wrapper() {
        for (body, expected) in [
            (
                br#"{"code":"context_length_exceeded","type":"invalid_request_error"}"#.as_slice(),
                true,
            ),
            (br#"{"type":"context_length_exceeded"}"#, true),
            (
                br#"{"code":"content_policy_violation","type":"context_length_exceeded"}"#,
                true,
            ),
            (
                br#"{"error":{"code":"other"},"code":"context_length_exceeded"}"#,
                false,
            ),
        ] {
            let policy = ResilienceConfig {
                max_retries: if expected { 2 } else { 0 },
                initial_backoff: Duration::ZERO,
                ..ResilienceConfig::unbounded()
            };
            let error = bad_request_error(Some(body), policy).await;
            assert_eq!(error.is_context_length_exceeded(), expected);
        }
    }

    #[tokio::test]
    async fn rejection_inspection_distinguishes_logical_and_local_timeouts_at_the_cap() {
        let short = Duration::from_millis(50);
        for (retry_budget, attempt_timeout, expected) in [
            (short, None, ProviderFailureReason::RetryBudget),
            (
                Duration::MAX,
                Some(short),
                ProviderFailureReason::RetryExhausted,
            ),
        ] {
            let error = bad_request_error(
                None,
                ResilienceConfig {
                    retry_budget,
                    attempt_timeout,
                    ..ResilienceConfig::no_retries()
                },
            )
            .await;
            assert_eq!(error.provider_failure().unwrap().reason, expected);
        }
    }

    struct StatusSequence(AtomicUsize);

    #[async_trait]
    impl HttpClient for StatusSequence {
        async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
            let (status, body): (u16, &[u8]) = match self.0.fetch_add(1, Ordering::SeqCst) {
                0 => (530, b"SECRET"),
                1 => (400, br#"{"error":{"message":"SECRET"}}"#),
                2 => (429, br#"{"error":{"code":"unknown"}}"#),
                3 => (
                    400,
                    br#"{"error":{"code":"context_length_exceeded","message":"SECRET"}}"#,
                ),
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
    async fn all_rejections_respects_limits_and_stops_for_context_compaction() {
        for (limit, sends) in [(Some(0), 1), (None, 4), (Some(1), 2), (Some(4), 4)] {
            let client = Arc::new(StatusSequence(AtomicUsize::new(0)));
            let observations = Arc::new(Mutex::new(Vec::new()));
            let sink = observations.clone();
            let http = Http::from_arc(client.clone()).with_retry_observer(move |observation| {
                sink.lock().unwrap().push(observation);
            });
            let config = CerebrasConfig::new("key", "model").unwrap();
            let mut adapter = CerebrasAdapter::with_client(config, http).unwrap();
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
            let observations = observations.lock().unwrap();
            assert_eq!(observations.len(), sends);
            for (index, observation) in observations.iter().enumerate() {
                let RetryCause::HttpRejection(rejection) = &observation.cause else {
                    panic!("expected HTTP rejection");
                };
                assert_eq!(rejection.status.as_u16(), [530, 400, 429, 400][index]);
                assert_eq!(
                    rejection.classification,
                    (index == 3).then_some("context_length_exceeded")
                );
                assert_eq!(
                    observation.retry_number,
                    (index + 1 < sends).then_some(index)
                );
                assert_eq!(observation.delay.is_some(), index + 1 < sends);
            }
            {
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

    #[tokio::test]
    async fn no_retries_reports_typed_open_buffered_and_stream_failures() {
        for (streaming, fault) in [(true, 1), (false, 0), (true, 0)] {
            let adapter = CerebrasAdapter::with_client(
                CerebrasConfig::new("key", "model")
                    .unwrap()
                    .with_resilience(ResilienceConfig::no_retries())
                    .with_streaming(streaming),
                Http::from_arc(Arc::new(StreamFaults(AtomicUsize::new(fault)))),
            )
            .unwrap();
            let mut session = adapter
                .start_session(SessionConfig::new("session"))
                .await
                .unwrap();
            let error = match session.begin_turn(test_request(), None).await {
                Err(error) => error,
                Ok(mut turn) => loop {
                    match turn.next_event(None).await {
                        Ok(Some(_)) => continue,
                        Ok(None) => panic!("lost body reset"),
                        Err(error) => {
                            break error;
                        }
                    }
                },
            };
            assert_eq!(
                error.provider_failure().unwrap().reason,
                ProviderFailureReason::RetryExhausted
            );
        }
    }

    #[tokio::test]
    async fn disabled_retries_stop_despite_retry_hint() {
        let config = CerebrasConfig::new("key", "model")
            .unwrap()
            .with_resilience(ResilienceConfig::no_retries());
        let adapter = CerebrasAdapter::with_client(
            config,
            Http::from_arc(Arc::new(FixedStatus {
                calls: AtomicUsize::new(0),
                status: StatusCode::TOO_MANY_REQUESTS,
            })),
        )
        .unwrap();
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let Err(error) = session.begin_turn(test_request(), None).await else {
            panic!("accepted HTTP 429")
        };
        assert_eq!(
            error.provider_failure().unwrap().upstream.http_status,
            Some(429)
        );
        assert_eq!(error.provider_failure().unwrap().accounting.attempts, 1);
    }

    #[tokio::test]
    async fn keepalives_reset_stream_idle_timeout() {
        let mut turn = streaming_turn_from(vec![]);
        let TurnInner::Streaming(state) = &mut turn.inner else {
            unreachable!()
        };
        state.idle_timeout = Some(Duration::from_millis(100));
        let pings = stream::iter(0..12).then(|_| async {
            resilience_sleep(Duration::from_millis(10)).await;
            Ok(Bytes::from_static(b": ping\n\n"))
        });
        state.body = Box::pin(pings.chain(stream::once(async {
            Ok(Bytes::from_static(b"data: [DONE]\n\n"))
        })));
        assert!(matches!(
            turn.next_event(None).await.unwrap(),
            Some(ModelTurnEvent::Finished(_))
        ));
    }

    #[tokio::test]
    async fn dropped_replacement_poll_resumes_same_send() {
        let mut turn = streaming_turn_from(vec![]);
        let TurnInner::Streaming(state) = &mut turn.inner else {
            unreachable!()
        };
        state.visible_output = true;
        let mut started = false;
        state.replay = Some(Box::new(move |_, _, _| {
            assert!(!std::mem::replace(&mut started, true));
            Box::pin(async {
                tokio::task::yield_now().await;
                let body: BodyStream = Box::pin(stream::empty());
                Ok((body, TruncatedStreamDetector::default()))
            })
        }));
        {
            let first = turn.next_event(None);
            futures_util::pin_mut!(first);
            assert!(futures_util::poll!(first).is_pending());
        }
        assert!(matches!(
            turn.next_event(None).await.unwrap(),
            Some(ModelTurnEvent::ResponseAttemptSuperseded)
        ));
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
    async fn cancellation_during_retry_reservation_prevents_dispatch() {
        let controller = CancellationController::new();
        let cancellation = TurnCancellation::new(controller.handle());
        let client = Arc::new(StatusSequence(AtomicUsize::new(0)));
        let adapter = CerebrasAdapter::with_client(
            CerebrasConfig::new("key", "model").unwrap(),
            Http::from_arc(client.clone()),
        )
        .unwrap()
        .with_resilience(ResilienceConfig {
            initial_backoff: Duration::ZERO,
            ..ResilienceConfig::unbounded()
        });
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        session.set_retry_observer(Some(Arc::new(move |event| {
            if matches!(event, agentkit_loop::ProviderRetryEvent::Scheduled(_)) {
                controller.interrupt();
            }
        })));
        assert!(matches!(
            session
                .begin_turn(test_request(), Some(&cancellation))
                .await,
            Err(LoopError::Cancelled)
        ));
        assert_eq!(client.0.load(Ordering::SeqCst), 1);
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

    fn streaming_turn_from(chunks: Vec<&'static str>) -> CerebrasTurn {
        let body: BodyStream = Box::pin(stream::iter(
            chunks
                .into_iter()
                .map(|c| Ok::<_, HttpError>(Bytes::from_static(c.as_bytes()))),
        ));
        CerebrasTurn {
            recovery: recovery(&ResilienceConfig::no_retries(), None),
            inner: TurnInner::Streaming(Box::new(StreamingState {
                body,
                decoder: SseDecoder::new(),
                translator: EventTranslator::new(),
                pending: VecDeque::new(),
                eof: false,
                visible_output: false,
                idle_timeout: None,
                idle_timer: StreamIdleTimer::new(),
                reopening: None,
                deadline: None,
                integrity: TruncatedStreamDetector::from_headers(&agentkit_http::HeaderMap::new()),
                replay: None,
            })),
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn streaming_turn_drains_to_finished() {
        let chunks = vec![
            "data: {\"id\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"done\"}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}\n\n",
            "data: [DONE]\n\n",
        ];
        let mut turn = streaming_turn_from(chunks);
        let mut saw_finished = false;
        while let Some(event) = turn.next_event(None).await.expect("next_event") {
            if let ModelTurnEvent::Finished(result) = event {
                assert_eq!(result.finish_reason, FinishReason::Completed);
                saw_finished = true;
            }
        }
        assert!(saw_finished);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn streaming_turn_replays_after_visible_output() {
        let body: BodyStream = Box::pin(stream::iter(vec![
            Ok(Bytes::from_static(
                b"data: {\"id\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n",
            )),
            Err(HttpError::body(std::io::Error::other("reset"))),
        ]));
        let replay_count = Arc::new(AtomicUsize::new(0));
        let count = replay_count.clone();
        let controller = recovery(&ResilienceConfig::default(), None);
        let replay: StreamReplay = Box::new(move |_, fault, _| {
            if let Action::Stop(stop) = controller.decide(fault) {
                return Box::pin(async move { Err(stop.error()) });
            }
            count.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Err(LoopError::Provider("replay failed".into())) })
        });
        let mut turn = CerebrasTurn {
            recovery: recovery(&ResilienceConfig::no_retries(), None),
            inner: TurnInner::Streaming(Box::new(StreamingState {
                body,
                decoder: SseDecoder::new(),
                translator: EventTranslator::new(),
                pending: VecDeque::new(),
                eof: false,
                visible_output: false,
                idle_timeout: None,
                idle_timer: StreamIdleTimer::new(),
                reopening: None,
                deadline: None,
                integrity: TruncatedStreamDetector::from_headers(&agentkit_http::HeaderMap::new()),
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
        assert_eq!(replay_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn streaming_turn_routes_protocol_failures_to_recovery() {
        let body: BodyStream = Box::pin(stream::iter([Err(HttpError::Other(
            "protocol failure".into(),
        ))]));
        let replay_count = Arc::new(AtomicUsize::new(0));
        let count = replay_count.clone();
        let controller = recovery(&ResilienceConfig::default(), None);
        let replay: StreamReplay = Box::new(move |_, fault, _| {
            if let Action::Stop(stop) = controller.decide(fault) {
                return Box::pin(async move { Err(stop.error()) });
            }
            count.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Err(StopReason::SendLimit.error()) })
        });
        let mut turn = CerebrasTurn {
            recovery: recovery(&ResilienceConfig::no_retries(), None),
            inner: TurnInner::Streaming(Box::new(StreamingState {
                body,
                decoder: SseDecoder::new(),
                translator: EventTranslator::new(),
                pending: VecDeque::new(),
                eof: false,
                visible_output: false,
                idle_timeout: None,
                idle_timer: StreamIdleTimer::new(),
                reopening: None,
                deadline: None,
                integrity: TruncatedStreamDetector::default(),
                replay: Some(replay),
            })),
        };

        let error = turn.next_event(None).await.unwrap_err();
        assert_eq!(
            error.provider_failure().unwrap().reason,
            ProviderFailureReason::RetryExhausted
        );
        assert_eq!(replay_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn streaming_turn_respects_pre_fired_cancellation() {
        let chunks = vec!["data: {\"id\":\"m\",\"choices\":[]}\n\n"];
        let mut turn = streaming_turn_from(chunks);
        let controller = CancellationController::new();
        let checkpoint = TurnCancellation::new(controller.handle());
        controller.interrupt();
        let err = turn.next_event(Some(&checkpoint)).await.unwrap_err();
        assert!(matches!(err, LoopError::Cancelled));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn guarded_body_stream_drops_underlying_body_on_timeout_and_eof() {
        struct DropTrackedStream<S> {
            inner: S,
            dropped: Arc<AtomicBool>,
        }

        impl<S> Drop for DropTrackedStream<S> {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::SeqCst);
            }
        }

        impl<S: futures_util::Stream<Item = Result<Bytes, HttpError>> + Unpin> futures_util::Stream
            for DropTrackedStream<S>
        {
            type Item = Result<Bytes, HttpError>;

            fn poll_next(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<Option<Self::Item>> {
                std::pin::Pin::new(&mut self.inner).poll_next(cx)
            }
        }

        struct UnusedClient;

        #[async_trait]
        impl HttpClient for UnusedClient {
            async fn execute(&self, _request: HttpRequest) -> Result<HttpResponse, HttpError> {
                unreachable!("guard_body_stream does not execute HTTP requests")
            }
        }

        let executor = RequestExecutor::new(
            &Http::from_arc(Arc::new(UnusedClient)),
            Authentication::bearer("test-key"),
            Some(ResilienceConfig {
                stream_idle_timeout: Some(Duration::from_millis(20)),
                ..ResilienceConfig::unbounded()
            }),
        );

        // Timeout drops the underlying body even while the finished stream is retained.
        let dropped = Arc::new(AtomicBool::new(false));
        let body: BodyStream = Box::pin(DropTrackedStream {
            inner: stream::pending(),
            dropped: dropped.clone(),
        });
        let response = HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            "https://example.invalid/files".to_string(),
            body,
        );
        let mut guarded = executor.guard_body_stream(response);
        assert!(matches!(
            guarded.next().await,
            Some(Err(HttpError::Timeout { .. }))
        ));
        assert!(guarded.next().await.is_none());
        assert!(dropped.load(Ordering::SeqCst));

        // Clean EOF also drops the underlying body while the stream wrapper is retained.
        let dropped = Arc::new(AtomicBool::new(false));
        let body: BodyStream = Box::pin(DropTrackedStream {
            inner: stream::iter([Ok(Bytes::from_static(b"ok"))]),
            dropped: dropped.clone(),
        });
        let response = HttpResponse::new(
            StatusCode::OK,
            HeaderMap::new(),
            "https://example.invalid/files".to_string(),
            body,
        );
        let mut guarded = executor.guard_body_stream(response);
        assert_eq!(
            guarded.next().await.unwrap().unwrap(),
            Bytes::from_static(b"ok")
        );
        assert!(guarded.next().await.is_none());
        assert!(dropped.load(Ordering::SeqCst));

        // Truncated EOF drops the underlying body immediately when surfacing the integrity error.
        let dropped = Arc::new(AtomicBool::new(false));
        let body: BodyStream = Box::pin(DropTrackedStream {
            inner: stream::iter([Ok(Bytes::from_static(b"ok"))]),
            dropped: dropped.clone(),
        });
        let mut headers = HeaderMap::new();
        headers.insert(header::CONTENT_LENGTH, HeaderValue::from_static("100"));
        let response = HttpResponse::new(
            StatusCode::OK,
            headers,
            "https://example.invalid/files".to_string(),
            body,
        );
        let mut guarded = executor.guard_body_stream(response);
        assert_eq!(
            guarded.next().await.unwrap().unwrap(),
            Bytes::from_static(b"ok")
        );
        assert!(guarded.next().await.unwrap().is_err());
        assert!(dropped.load(Ordering::SeqCst));
        assert!(guarded.next().await.is_none());
    }
    #[tokio::test]
    async fn default_direct_session_retries_malformed_buffered_and_streaming_responses() {
        use agentkit_loop::ProviderRetryEvent;
        for streaming in [false, true] {
            let bodies: [&[u8]; 2] = if streaming {
                [b"data: invalid\n\n", b"data: [DONE]\n\n"]
            } else {
                [b"invalid", br#"{"id":"ok","choices":[{"message":{"content":"hello"},"finish_reason":"stop"}]}"#]
            };
            let client = Arc::new(Bodies(Mutex::new(bodies.into())));
            let config = CerebrasConfig::new("key", "model")
                .unwrap()
                .with_streaming(streaming);
            let mut session = CerebrasAdapter::with_client(config, Http::from_arc(client.clone()))
                .unwrap()
                .start_session(SessionConfig::new("session"))
                .await
                .unwrap();
            let events = Arc::new(Mutex::new(Vec::new()));
            let observed = events.clone();
            session.set_retry_observer(Some(Arc::new(move |event| {
                observed.lock().unwrap().push(event)
            })));
            let mut turn = session.begin_turn(test_request(), None).await.unwrap();
            while !matches!(
                turn.next_event(None).await.unwrap().unwrap(),
                ModelTurnEvent::Finished(_)
            ) {}
            assert!(client.0.lock().unwrap().is_empty());
            assert!(
                matches!(events.lock().unwrap().as_slice(), [ProviderRetryEvent::Scheduled(_),ProviderRetryEvent::Succeeded {accounting,..}] if accounting.attempts == 2)
            );
        }
    }

    #[tokio::test]
    async fn credential_errors_inside_successful_responses_refresh() {
        for streaming in [false, true] {
            let rejected: &[u8] = if streaming {
                b"data: {\"error\":{\"code\":\"invalid_api_key\"}}\n\n"
            } else {
                br#"{"error":{"code":"invalid_api_key"}}"#
            };
            let calls = Arc::new(AtomicUsize::new(0));
            let http = Http::from_arc(Arc::new(Bodies(Mutex::new([rejected, rejected].into()))));
            let config = CerebrasConfig::new("key", "model")
                .unwrap()
                .with_streaming(streaming);
            let adapter = CerebrasAdapter::with_client(config, http)
                .unwrap()
                .with_authentication_provider(RefreshingAuthentication {
                    calls: calls.clone(),
                })
                .with_resilience(ResilienceConfig {
                    max_retries: 1,
                    ..ResilienceConfig::unbounded()
                });
            let mut session = adapter
                .start_session(SessionConfig::new("session"))
                .await
                .unwrap();
            let error = match session.begin_turn(test_request(), None).await {
                Err(error) => error,
                Ok(mut turn) => turn.next_event(None).await.unwrap_err(),
            };
            let failure = error.provider_failure().unwrap();
            assert_eq!(failure.reason, ProviderFailureReason::RetryExhausted);
            assert_eq!(failure.accounting.attempts, 2);
            assert_eq!(calls.load(Ordering::SeqCst), 2);
        }
    }
}
