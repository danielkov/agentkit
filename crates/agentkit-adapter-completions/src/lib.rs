//! Generic OpenAI-compatible chat completions adapter for agentkit.
//!
//! This crate provides the [`CompletionsProvider`] trait and a generic
//! [`CompletionsAdapter`] that handles all common chat completions logic:
//! transcript conversion, request building, response parsing, tool call
//! extraction, usage mapping, cancellation, and multimodal content.
//!
//! Provider crates (OpenRouter, OpenAI, Ollama, etc.) implement
//! [`CompletionsProvider`] to supply authentication, endpoint URLs, and
//! provider-specific hooks. The adapter does the rest.
//!
//! # Example
//!
//! ```rust,ignore
//! use agentkit_adapter_completions::{CompletionsAdapter, CompletionsProvider};
//!
//! let adapter = CompletionsAdapter::new(my_provider)?;
//! let agent = Agent::builder().model(adapter).build()?;
//! ```

mod error;
mod media;
mod request;
mod response;
mod retry;
mod sse;
mod stream;

#[cfg(test)]
mod resilience_tests;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use agentkit_core::{MetadataMap, TurnCancellation, Usage};
use agentkit_http::{
    Authentication, AuthenticationAttempt, BodyStream, Bytes, Http, HttpError, HttpRejection,
    HttpRequestBuilder, HttpResponse, LogicalDeadline, ResilienceConfig, RetryCause, StatusCode,
    StreamIdleTimer, TruncatedStreamDetector, is_retryable_body_read, is_retryable_status,
    run_bounded, sleep as resilience_sleep,
};
use agentkit_loop::{
    LoopError, ModelAdapter, ModelSession, ModelTurn, ModelTurnEvent, PromptCacheBreakpoint,
    ProviderClassification, ProviderFailure, ProviderFailureReason, ProviderRoute, RetryAccounting,
    RetryObserver, SessionConfig, TurnRequest, UpstreamErrorKind,
};
use futures_util::future::{BoxFuture, Either, select};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use crate::error::CompletionsError;
use crate::retry::RetryTracker;
use crate::stream::{EventTranslator, PostprocessResponse, SseDecoder};

/// Typed `stream_options` object for streaming chat completions requests.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletionsStreamOptions {
    /// Whether the upstream should emit a terminal usage chunk in the SSE stream.
    pub include_usage: bool,
}

impl CompletionsStreamOptions {
    /// Requests usage statistics in the final streaming chunk (`{"include_usage": true}`).
    pub const fn include_usage() -> Self {
        Self {
            include_usage: true,
        }
    }
}

/// Provider-native `cache_control` object attached to explicit prompt cache
/// breakpoints on messages or tool definitions.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletionsCacheControl {
    /// Cache control type (for example `"ephemeral"`).
    #[serde(rename = "type")]
    pub kind: String,
    /// Optional retention TTL (for example `"1h"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttl: Option<String>,
}

impl CompletionsCacheControl {
    /// Ephemeral cache control with default retention (`{"type": "ephemeral"}`).
    pub fn ephemeral() -> Self {
        Self {
            kind: "ephemeral".into(),
            ttl: None,
        }
    }

    /// Ephemeral cache control with an explicit TTL (`{"type": "ephemeral", "ttl": ttl}`).
    pub fn ephemeral_with_ttl(ttl: impl Into<String>) -> Self {
        Self {
            kind: "ephemeral".into(),
            ttl: Some(ttl.into()),
        }
    }
}

/// Explicit prompt-cache breakpoints applied directly to typed wire messages
/// and tool definitions before JSON serialization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompletionsExplicitPromptCache {
    /// Breakpoints to apply (if more than `max_breakpoints`, the trailing
    /// `max_breakpoints` entries are applied).
    pub breakpoints: Vec<PromptCacheBreakpoint>,
    /// Cache control metadata attached to each targeted message block or tool.
    pub cache_control: CompletionsCacheControl,
    /// When `true`, fail encoding if any selected breakpoint cannot be placed.
    pub required: bool,
    /// Maximum number of breakpoints supported by the provider (e.g. `4`).
    pub max_breakpoints: usize,
}

/// Typed prompt-caching plan returned by [`CompletionsProvider::prompt_cache_plan`].
///
/// The adapter applies these fields directly onto the borrowed wire request
/// without constructing an intermediate `serde_json::Value` DOM for messages
/// or tools.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompletionsPromptCachePlan {
    /// Optional top-level `prompt_cache_key` field (e.g. OpenAI automatic caching).
    pub prompt_cache_key: Option<String>,
    /// Optional top-level `prompt_cache_retention` field (e.g. `"in_memory"` or `"24h"`).
    pub prompt_cache_retention: Option<String>,
    /// Optional explicit breakpoint placement (e.g. OpenRouter / Anthropic routes).
    pub explicit: Option<CompletionsExplicitPromptCache>,
    /// Optional provider-specific top-level fields merged into the request body.
    pub extra_fields: serde_json::Map<String, Value>,
}

/// Encodes a [`TurnRequest`] for `provider` directly into UTF-8 JSON bytes
/// without constructing an intermediate `serde_json::Value` tree for messages
/// or tool definitions.
pub fn encode_request_bytes<P: CompletionsProvider>(
    provider: &P,
    request: &TurnRequest,
) -> Result<Vec<u8>, CompletionsError> {
    request::build_request_bytes(provider, request)
}

/// Trait implemented by each provider to customise the generic chat completions adapter.
///
/// The associated [`Config`](CompletionsProvider::Config) type allows each provider
/// to define a strongly-typed struct with the exact request parameters it supports.
/// The adapter serialises it and merges it into the request body.
///
/// # Required methods
///
/// - [`provider_name`](CompletionsProvider::provider_name) — for error messages
/// - [`endpoint_url`](CompletionsProvider::endpoint_url) — the chat completions URL
/// - [`config`](CompletionsProvider::config) — returns the request configuration
///
/// # Hooks
///
/// All have default implementations that pass through unchanged:
///
/// - [`preprocess_request`](CompletionsProvider::preprocess_request) — add auth headers, custom user-agent, etc.
/// - [`prompt_cache_plan`](CompletionsProvider::prompt_cache_plan) — map normalized cache requests into typed wire caching controls
/// - [`stream_options`](CompletionsProvider::stream_options) — supply typed `stream_options` when streaming is enabled
/// - [`preprocess_response`](CompletionsProvider::preprocess_response) — inspect/reject raw response before parsing
/// - [`postprocess_response`](CompletionsProvider::postprocess_response) — enrich parsed usage/metadata from raw response
pub trait CompletionsProvider: Send + Sync + Clone {
    /// Strongly-typed request configuration (model, temperature, top_p, etc.).
    ///
    /// Serialised via `serde_json::to_value` and merged into the request body.
    /// Use `#[serde(skip_serializing_if = "Option::is_none")]` on optional fields
    /// to avoid sending `null` values.
    type Config: Serialize + Clone + Send + Sync;

    /// Provider name for error messages (e.g. "OpenRouter", "Ollama").
    fn provider_name(&self) -> &str;

    /// The chat completions endpoint URL.
    fn endpoint_url(&self) -> &str;

    /// Returns the request configuration to merge into the body.
    fn config(&self) -> &Self::Config;

    /// Hook to modify the HTTP request before it is sent.
    ///
    /// Use this to add authentication headers, set a custom user-agent,
    /// or apply any other request-level customisation.
    ///
    /// The default implementation passes the builder through unchanged.
    fn preprocess_request(&self, builder: HttpRequestBuilder) -> HttpRequestBuilder {
        builder
    }

    /// Optional generic authentication. Existing provider request hooks continue
    /// to work when this returns `None`.
    fn authentication(&self) -> Option<Authentication> {
        None
    }

    /// Optional retry and timeout policy. `None` preserves the original single-
    /// attempt, no-timeout behavior.
    fn resilience_config(&self) -> Option<ResilienceConfig> {
        None
    }

    /// Hook to map a normalized prompt cache request into typed wire caching
    /// controls.
    ///
    /// Providers can inspect [`TurnRequest::cache`] and return top-level cache
    /// keys/retentions, explicit breakpoints, or extra fields. The adapter
    /// applies the returned plan directly onto the borrowed wire request before
    /// serializing JSON bytes.
    fn prompt_cache_plan(
        &self,
        _request: &TurnRequest,
    ) -> Result<CompletionsPromptCachePlan, LoopError> {
        Ok(CompletionsPromptCachePlan::default())
    }

    /// Whether to request an SSE streaming response. Defaults to `true`.
    fn streaming(&self) -> bool {
        true
    }

    /// Optional typed `stream_options` emitted when [`streaming`](Self::streaming)
    /// is `true` and the provider's [`Config`](Self::Config) did not already set
    /// `stream_options`.
    fn stream_options(&self) -> Option<CompletionsStreamOptions> {
        None
    }

    /// Whether the upstream chat template enforces strict
    /// `user`/`assistant` role alternation.
    ///
    /// When `true`, the adapter merges adjacent `user`-role messages
    /// (including notifications and tool-result follow-ups that come back
    /// as user messages) into a single message before sending. Required
    /// for vLLM-served Mistral templates and the Mistral hosted API; see
    /// <https://github.com/vllm-project/vllm/issues/6862>.
    ///
    /// Defaults to `false`. Providers that target strictly-alternating
    /// upstreams should override.
    fn requires_alternating_roles(&self) -> bool {
        false
    }

    /// Hook to inspect the raw HTTP response before deserialisation.
    ///
    /// Called after the response body is read but before it is parsed into
    /// the chat completion response struct. Return `Err` to reject the
    /// response (e.g. for providers that return HTTP 200 with an error payload).
    ///
    /// The default implementation does nothing.
    fn preprocess_response(&self, _status: StatusCode, _body: &str) -> Result<(), LoopError> {
        Ok(())
    }

    /// Hook to enrich parsed response data with provider-specific fields.
    ///
    /// Called after the standard response parsing is complete. The provider
    /// can read extra fields from the raw JSON (e.g. `cost` in the usage
    /// object, `model` or `refusal` in the response) and fold them into
    /// the `Usage` and `MetadataMap` that will be attached to the output items.
    ///
    /// The default implementation does nothing.
    fn postprocess_response(
        &self,
        _usage: &mut Option<Usage>,
        _metadata: &mut MetadataMap,
        _raw_response: &Value,
    ) {
    }
}

/// Generic chat completions adapter, parameterised by a [`CompletionsProvider`].
///
/// Implements [`ModelAdapter`] so it can be passed to
/// [`Agent::builder().model()`](agentkit_loop::Agent::builder).
#[derive(Clone)]
pub struct CompletionsAdapter<P: CompletionsProvider> {
    client: Http,
    provider: Arc<P>,
    /// Lowercase provider name stamped onto telemetry spans as the
    /// `gen_ai.provider.name` attribute from the OTel GenAI semantic
    /// conventions.
    provider_label: String,
    authentication: Option<Authentication>,
    resilience: Option<ResilienceConfig>,
}

impl<P: CompletionsProvider> CompletionsAdapter<P> {
    /// Creates a new adapter from the given provider.
    ///
    /// Builds a default reqwest-backed HTTP client reused for all sessions and turns.
    pub fn new(provider: P) -> Result<Self, CompletionsError> {
        let client = reqwest::Client::builder()
            .build()
            .map(Http::new)
            .map_err(|error| CompletionsError::HttpClient(HttpError::request(error)))?;

        let authentication = provider.authentication();
        let resilience = provider.resilience_config();
        Ok(Self {
            client,
            provider_label: provider.provider_name().to_lowercase(),
            provider: Arc::new(provider),
            authentication,
            resilience,
        })
    }

    /// Creates a new adapter with a pre-configured [`Http`] client. Use this to
    /// attach auth headers via `default_headers`, supply custom TLS/proxies,
    /// or plug in a non-reqwest backend.
    pub fn with_client(provider: P, client: Http) -> Self {
        let authentication = provider.authentication();
        let resilience = provider.resilience_config();
        Self {
            client,
            provider_label: provider.provider_name().to_lowercase(),
            provider: Arc::new(provider),
            authentication,
            resilience,
        }
    }

    /// Overrides the provider's generic authentication configuration.
    pub fn with_authentication(mut self, authentication: impl Into<Authentication>) -> Self {
        self.authentication = Some(authentication.into());
        self
    }

    /// Enables request and stream retries and timeouts. Replaying visible output
    /// requires a session consumer that supports response attempt supersession.
    pub fn with_resilience(mut self, resilience: ResilienceConfig) -> Self {
        self.resilience = Some(resilience);
        self
    }
}

/// An active session with a chat completions provider.
///
/// Created by [`CompletionsAdapter::start_session`](ModelAdapter::start_session).
pub struct CompletionsSession<P: CompletionsProvider> {
    client: Http,
    provider: Arc<P>,
    model: Option<String>,
    provider_label: String,
    authentication: Option<Authentication>,
    resilience: Option<ResilienceConfig>,
    recovery: StreamRecovery,
    wire_cache: request::WireFragmentCache,
    retry_observer: Option<Arc<dyn RetryObserver>>,
}

/// A turn from a chat completion response.
pub struct CompletionsTurn {
    inner: TurnInner,
    tracker: Option<Arc<RetryTracker>>,
}

enum TurnInner {
    Buffered { events: VecDeque<ModelTurnEvent> },
    Streaming(Box<StreamingState>),
}

type Replacement = BoxFuture<'static, Result<(BodyStream, TruncatedStreamDetector), LoopError>>;
/// Returns the typed error when an error frame reports a context overflow.
type ContextOverflow = Arc<dyn Fn(&sse::SseEvent) -> Option<LoopError> + Send + Sync>;
type StreamReplay =
    Box<dyn FnMut(RetryCause, Option<ProviderClassification>) -> Replacement + Send>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum StreamRecovery {
    Legacy,
    BeforeOutput,
    Supersede,
}

struct StreamingState {
    body: BodyStream,
    decoder: SseDecoder,
    translator: EventTranslator,
    pending: VecDeque<ModelTurnEvent>,
    eof: bool,
    visible_output: bool,
    recovery: StreamRecovery,
    /// Set to retry any upstream failure in the stream, whatever its
    /// classification, except the context overflows it identifies.
    retry_all: Option<ContextOverflow>,
    idle_timeout: Option<Duration>,
    idle_timer: StreamIdleTimer,
    deadline: Option<LogicalDeadline>,
    integrity: TruncatedStreamDetector,
    replay: Option<StreamReplay>,
    replacement: Option<Replacement>,
    postprocess: PostprocessResponse,
}

impl CompletionsTurn {
    fn buffered(events: VecDeque<ModelTurnEvent>) -> Self {
        Self {
            inner: TurnInner::Buffered { events },
            tracker: None,
        }
    }

    fn streaming(
        body: BodyStream,
        postprocess: PostprocessResponse,
        idle_timeout: Option<Duration>,
        recovery: StreamRecovery,
        deadline: Option<LogicalDeadline>,
        integrity: TruncatedStreamDetector,
        replay: Option<StreamReplay>,
    ) -> Self {
        Self {
            inner: TurnInner::Streaming(Box::new(StreamingState {
                body,
                decoder: SseDecoder::new(),
                translator: EventTranslator::new(),
                pending: VecDeque::new(),
                eof: false,
                visible_output: false,
                recovery,
                retry_all: None,
                idle_timeout,
                idle_timer: StreamIdleTimer::new(),
                deadline,
                integrity,
                replay,
                replacement: None,
                postprocess,
            })),
            tracker: None,
        }
    }

    fn tracked(mut self, tracker: Arc<RetryTracker>) -> Self {
        self.tracker = Some(tracker);
        self
    }

    fn retrying_all(mut self, context_overflow: Option<ContextOverflow>) -> Self {
        if let TurnInner::Streaming(state) = &mut self.inner {
            state.retry_all = context_overflow;
        }
        self
    }
}

#[derive(Clone)]
struct ReplayRequest<P: CompletionsProvider> {
    client: Http,
    provider: Arc<P>,
    body: Bytes,
    authentication: Option<Authentication>,
    authentication_attempt: Arc<std::sync::Mutex<Option<AuthenticationAttempt>>>,
    initial_binding: Arc<OnceLock<Option<String>>>,
    reauthenticated: Arc<AtomicBool>,
    resilience: Option<ResilienceConfig>,
    deadline: Option<LogicalDeadline>,
    started: Instant,
    retries_used: Arc<AtomicUsize>,
    tracker: Arc<RetryTracker>,
    unknown_throttles: Arc<AtomicUsize>,
}

fn provider_failure(reason: ProviderFailureReason, upstream: ProviderClassification) -> LoopError {
    LoopError::ProviderFailure(Box::new(ProviderFailure {
        route: ProviderRoute::Unknown,
        reason,
        last_attempt_reason: Some(reason),
        upstream,
        accounting: RetryAccounting::default(),
    }))
}

fn transport_failure() -> LoopError {
    provider_failure(
        ProviderFailureReason::Transport,
        ProviderClassification::default(),
    )
}

/// Sanitized classification of an error frame, for failures reported after a retry.
fn classify_error_frame(sse: &sse::SseEvent) -> Option<ProviderClassification> {
    let value: Value = serde_json::from_str(&sse.data).ok()?;
    if sse.name.as_deref() != Some("error") && value.get("error").is_none() {
        return None;
    }
    let mut upstream = classify_rejection(&value, StatusCode::OK);
    upstream.http_status = value
        .get("status_code")
        .and_then(Value::as_u64)
        .and_then(|status| u16::try_from(status).ok());
    // Only the provider hook may report a context overflow.
    for kind in [&mut upstream.code, &mut upstream.error_type] {
        if *kind == UpstreamErrorKind::ContextLengthExceeded {
            *kind = UpstreamErrorKind::Unknown;
        }
    }
    Some(upstream)
}

fn classify_rejection(value: &Value, status: StatusCode) -> ProviderClassification {
    let error = value.get("error").unwrap_or(value);
    let kind = |field: &str| match error.get(field) {
        Some(value) if value == "invalid_key" => UpstreamErrorKind::InvalidApiKey,
        Some(value @ Value::String(_)) => serde_json::from_value(value.clone()).unwrap_or_default(),
        _ => UpstreamErrorKind::Unknown,
    };
    ProviderClassification {
        code: kind("code"),
        error_type: kind("type"),
        http_status: Some(status.as_u16()),
    }
}

// Bound both the time and memory spent inspecting a rejected request.
async fn rejection_body(
    response: HttpResponse,
    config: &ResilienceConfig,
    deadline: Option<&LogicalDeadline>,
) -> Option<String> {
    let read = async move {
        let mut body = response.bytes_stream();
        let mut idle_timer = StreamIdleTimer::new();
        let mut bytes = Vec::new();
        while let Some(chunk) = idle_timer
            .next_chunk(&mut body, config.stream_idle_timeout, deadline)
            .await?
        {
            if bytes.len().saturating_add(chunk.len()) > 64 * 1024 {
                return Ok(None);
            }
            bytes.extend_from_slice(&chunk);
        }
        Ok(String::from_utf8(bytes).ok())
    };
    let limit = Duration::from_secs(2);
    let timeout = config.attempt_timeout.unwrap_or(limit).min(limit);
    run_bounded(read, Some(timeout), deadline, "rejection body")
        .await
        .ok()?
}

// OpenRouter wraps the provider error in metadata.raw, often as encoded JSON.
fn rejection_kinds(
    value: &Value,
    status: StatusCode,
) -> (ProviderClassification, Option<ProviderClassification>) {
    let raw = value.pointer("/error/metadata/raw");
    let nested = match raw {
        Some(Value::String(json)) => serde_json::from_str::<Value>(json).ok(),
        _ => None,
    };
    let outer = classify_rejection(value, status);
    let inner = nested
        .as_ref()
        .or(raw)
        .map(|v| classify_rejection(v, status));
    (outer, inner)
}

// In the default policy, retry only explicitly transient rejections indefinitely.
async fn check_rate_limit(
    response: HttpResponse,
    config: &ResilienceConfig,
    unknown_throttles: &AtomicUsize,
    rejection: &mut HttpRejection,
) -> Result<(), LoopError> {
    use UpstreamErrorKind as Kind;
    // Plain-text and empty 429s are common at gateways. Give them a few
    // retries without assuming an unknown billing refusal will ever clear.
    let unknown = || {
        if unknown_throttles.fetch_add(1, Ordering::Relaxed) < 3 {
            Ok(())
        } else {
            Err(LoopError::Provider(
                "unclassified completions rate limit (429)".into(),
            ))
        }
    };
    let Some(value) = rejection_body(response, config, None)
        .await
        .and_then(|body| serde_json::from_str(&body).ok())
    else {
        return unknown();
    };
    let (outer, inner) = rejection_kinds(&value, StatusCode::TOO_MANY_REQUESTS);
    for upstream in [Some(outer), inner].into_iter().flatten() {
        for kind in [upstream.code, upstream.error_type] {
            match kind {
                Kind::Unknown
                | Kind::RateLimitExceeded
                | Kind::RateLimitError
                | Kind::TemporarilyUnavailable
                | Kind::ServerIsOverloaded
                | Kind::ServiceUnavailableError
                | Kind::ServerError => {}
                _ => {
                    rejection.error_type = upstream.error_type.diagnostic_label();
                    rejection.classification = kind.diagnostic_label();
                    return Err(provider_failure(
                        ProviderFailureReason::HttpStatus,
                        upstream,
                    ));
                }
            }
        }
    }
    let source = inner.unwrap_or(outer);
    rejection.error_type = source.error_type.diagnostic_label();
    rejection.classification = source.code.diagnostic_label();
    if source.code == Kind::Unknown && source.error_type == Kind::Unknown {
        return unknown();
    }
    Ok(())
}

impl<P: CompletionsProvider + 'static> ReplayRequest<P> {
    fn attempt_timeout(&self) -> Option<Duration> {
        self.resilience
            .as_ref()
            .and_then(|config| config.attempt_timeout)
    }

    async fn authentication_attempt(&self) -> Result<Option<AuthenticationAttempt>, LoopError> {
        let existing = self
            .authentication_attempt
            .lock()
            .map_err(|_| LoopError::Provider("authentication state lock poisoned".into()))?
            .clone();
        if existing.is_some() || self.authentication.is_none() {
            return Ok(existing);
        }
        self.acquire_credentials(None).await.map(Some)
    }

    async fn reauthenticate(
        &self,
        previous: AuthenticationAttempt,
    ) -> Result<AuthenticationAttempt, LoopError> {
        self.acquire_credentials(Some(&previous)).await
    }

    async fn acquire_credentials(
        &self,
        previous: Option<&AuthenticationAttempt>,
    ) -> Result<AuthenticationAttempt, LoopError> {
        let authentication = self
            .authentication
            .as_ref()
            .expect("authentication configured");
        let operation = if previous.is_some() {
            "reauthentication"
        } else {
            "authentication"
        };
        loop {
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
                Ok(attempt) => {
                    // A proactive provider supplies a fresh attempt on every send.
                    if !authentication.refresh_before_retry() {
                        let prior = self
                            .authentication_attempt
                            .lock()
                            .map_err(|_| {
                                LoopError::Provider("authentication state lock poisoned".into())
                            })?
                            .replace(attempt.clone());
                        drop(prior);
                    }
                    return Ok(attempt);
                }
                Err(error) => {
                    if matches!(error, HttpError::Timeout { operation: timed_out, .. } if timed_out == operation)
                        && let Some(retry) = self.reserve_retry()
                    {
                        let delay = self.retry_delay(retry, None);
                        self.tracker.publish(
                            ProviderFailureReason::AttemptTimeout,
                            ProviderClassification::default(),
                            delay,
                        );
                        self.wait_for_retry_delay(delay).await?;
                        continue;
                    }
                    self.tracker.stop(match error {
                        HttpError::Timeout {
                            operation: "logical request retry budget",
                            ..
                        } => ProviderFailureReason::RetryBudget,
                        _ => ProviderFailureReason::Authentication,
                    });
                    return Err(LoopError::Provider(format!("{operation} failed: {error}")));
                }
            }
        }
    }

    fn reserve_retry(&self) -> Option<usize> {
        let maximum = self.resilience.as_ref()?.max_retries;
        let reserved = self
            .retries_used
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |used| {
                (used < maximum).then(|| used + 1)
            })
            .ok();
        if reserved.is_none() {
            self.tracker.stop(ProviderFailureReason::RetryExhausted);
        }
        reserved
    }

    fn retry_delay(
        &self,
        retry_number: usize,
        headers: Option<&agentkit_http::HeaderMap>,
    ) -> Duration {
        self.resilience
            .as_ref()
            .expect("a reserved retry has resilience")
            .retry_delay(retry_number, headers)
    }

    async fn wait_before_retry(
        &self,
        retry_number: usize,
        headers: Option<&agentkit_http::HeaderMap>,
        cause: RetryCause,
    ) -> Result<(), LoopError> {
        let delay = self.retry_delay(retry_number, headers);
        self.tracker.scheduled(delay);
        self.client
            .observe_retry(self.started, retry_number, delay, cause);
        self.wait_for_retry_delay(delay).await
    }

    async fn wait_for_retry_delay(&self, delay: Duration) -> Result<(), LoopError> {
        run_bounded(
            async {
                resilience_sleep(delay).await;
                Ok(())
            },
            None,
            self.deadline.as_ref(),
            "retry backoff",
        )
        .await
        .map_err(|error| {
            self.tracker.failed_http(&error);
            LoopError::Provider(format!("retry backoff failed: {error}"))
        })?;
        self.tracker.completed_wait(delay);
        Ok(())
    }

    async fn execute_attempt(
        &self,
        request: agentkit_http::HttpRequest,
    ) -> Result<HttpResponse, HttpError> {
        // Header setup is independent of the idle window between SSE chunks.
        let setup = self
            .resilience
            .as_ref()
            .map(|config| config.attempt_timeout.unwrap_or(Duration::from_secs(300)));
        let started = Instant::now();
        let response = run_bounded(
            async {
                self.tracker.started_attempt();
                self.client.execute(request).await
            },
            setup,
            self.deadline.as_ref(),
            "HTTP request attempt",
        )
        .await?;
        if response.status().is_success()
            && self.provider.streaming()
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
                integrity.finish()?;
                String::from_utf8(bytes)
                    .map_err(|_| HttpError::Other("invalid UTF-8 in completions response".into()))
            },
            timeout,
            self.deadline.as_ref(),
            "HTTP response body",
        )
        .await
    }

    // Only the provider can identify a context failure. Its hook can also
    // return raw provider text, so propagate only typed context failures.
    fn classify_status(
        &self,
        status: StatusCode,
        body: &str,
    ) -> Result<ProviderClassification, LoopError> {
        use UpstreamErrorKind::{ContextLengthExceeded, Unknown};
        if let Err(error) = self.provider.preprocess_response(status, body)
            && error.is_context_length_exceeded()
        {
            return Err(error);
        }

        let value = serde_json::from_str::<Value>(body).unwrap_or_default();
        let (outer, inner) = rejection_kinds(&value, status);
        // An unrecognized envelope must not trigger compaction via the
        // retained code on an exhausted request either.
        let mut upstream = inner
            .filter(|v| v.code != Unknown || v.error_type != Unknown)
            .unwrap_or(outer);
        if upstream.code == ContextLengthExceeded {
            upstream.code = Unknown;
        }
        if upstream.error_type == ContextLengthExceeded {
            upstream.error_type = Unknown;
        }
        Ok(upstream)
    }

    async fn retry_rejection(
        &self,
        response: HttpResponse,
        config: &ResilienceConfig,
    ) -> Result<HttpRejection, LoopError> {
        let status = response.status();
        let mut rejection = HttpRejection::from_response(&response);
        let headers = response.headers().clone();
        let upstream = match rejection_body(response, config, self.deadline.as_ref()).await {
            Some(body) => self.classify_status(status, &body).inspect_err(|_| {
                rejection.classification = Some("context_length_exceeded");
                self.client
                    .observe_rejection(self.started, rejection.clone());
            })?,
            None => ProviderClassification {
                http_status: Some(status.as_u16()),
                ..Default::default()
            },
        };
        self.tracker
            .failed(ProviderFailureReason::HttpStatus, upstream);
        rejection.error_type = upstream.error_type.diagnostic_label();
        rejection.classification = upstream.code.diagnostic_label();
        let Some(retry) = self.reserve_retry() else {
            self.client.observe_rejection(self.started, rejection);
            return Err(LoopError::ProviderFailure(Box::new(ProviderFailure {
                route: ProviderRoute::Unknown,
                reason: ProviderFailureReason::RetryExhausted,
                last_attempt_reason: Some(ProviderFailureReason::HttpStatus),
                upstream,
                accounting: self.tracker.accounting(),
            })));
        };
        self.wait_before_retry(
            retry,
            Some(&headers),
            RetryCause::HttpRejection(rejection.clone()),
        )
        .await?;
        Ok(rejection)
    }

    async fn open_response(&self) -> Result<HttpResponse, LoopError> {
        let provider_name = self.provider.provider_name().to_owned();
        let proactive = self
            .authentication
            .as_ref()
            .is_some_and(Authentication::refresh_before_retry);
        let all_rejections = self
            .resilience
            .as_ref()
            .filter(|_| self.client.retries_upstream_failures());
        let mut refreshed = None;
        loop {
            let (authentication, refresh_rejection) = match refreshed.take() {
                Some((attempt, rejection)) => (Some(attempt), Some(rejection)),
                None => (self.authentication_attempt().await?, None),
            };
            // Preserve the original identity across retries and stream reopens.
            // None is also a binding: it cannot silently become a named account.
            if (proactive || all_rejections.is_some())
                && let Some(attempt) = &authentication
            {
                let binding = self
                    .initial_binding
                    .get_or_init(|| attempt.binding().map(str::to_owned));
                if binding.as_deref() != attempt.binding() {
                    if let Some(rejection) = refresh_rejection {
                        self.client.observe_rejection(self.started, rejection);
                    }
                    return Err(provider_failure(
                        ProviderFailureReason::Authentication,
                        ProviderClassification::default(),
                    ));
                }
            }
            // A reactive refresh uses no backoff reservation. Report it only once
            // the refreshed credentials have passed the identity check.
            if all_rejections.is_none()
                && let Some(rejection) = refresh_rejection
            {
                self.client.observe_retry(
                    self.started,
                    self.retries_used.load(Ordering::SeqCst),
                    Duration::ZERO,
                    RetryCause::HttpRejection(rejection),
                );
            }
            let mut builder = self
                .client
                .post(self.provider.endpoint_url())
                .header("Content-Type", "application/json");
            builder = self.provider.preprocess_request(builder);
            if self.provider.streaming() {
                builder = builder.header("Accept", "text/event-stream");
            }
            if let Some(authentication) = authentication.as_ref() {
                builder = builder.headers(authentication.headers().clone());
            }
            let request = builder.body(self.body.clone()).build().map_err(|error| {
                LoopError::Provider(format!("{provider_name} request failed: {error}"))
            })?;

            match self.execute_attempt(request).await {
                Ok(response) => {
                    let status = response.status();
                    if status.is_success() {
                        return Ok(response);
                    }
                    let upstream = ProviderClassification {
                        http_status: Some(status.as_u16()),
                        ..Default::default()
                    };
                    self.tracker
                        .failed(ProviderFailureReason::HttpStatus, upstream);
                    let refresh = authentication.filter(|_| {
                        status == StatusCode::UNAUTHORIZED
                            && ((proactive && all_rejections.is_some())
                                || !self.reauthenticated.swap(true, Ordering::SeqCst))
                    });
                    let rejection = if let Some(config) = all_rejections {
                        self.retry_rejection(response, config).await?
                    } else if refresh.is_some() {
                        let rejection = HttpRejection::from_response(&response);
                        drop(response);
                        self.tracker.publish(
                            ProviderFailureReason::Authentication,
                            upstream,
                            Duration::ZERO,
                        );
                        rejection
                    } else if is_retryable_status(response.status())
                        && let Some(retry_number) = self.reserve_retry()
                    {
                        let mut rejection = HttpRejection::from_response(&response);
                        let delay = self.retry_delay(retry_number, Some(response.headers()));
                        if response.status() == StatusCode::TOO_MANY_REQUESTS
                            && let Some(config) =
                                self.resilience.as_ref().filter(|c| c.is_unbounded())
                        {
                            if let Err(error) = check_rate_limit(
                                response,
                                config,
                                &self.unknown_throttles,
                                &mut rejection,
                            )
                            .await
                            {
                                self.client.observe_rejection(self.started, rejection);
                                return Err(error);
                            }
                        } else {
                            drop(response);
                        }
                        self.tracker.scheduled(delay);
                        self.client.observe_retry(
                            self.started,
                            retry_number,
                            delay,
                            RetryCause::HttpRejection(rejection),
                        );
                        self.wait_for_retry_delay(delay).await?;
                        continue;
                    } else {
                        // The caller may still classify this rejection from its body.
                        return Ok(response);
                    };
                    if let Some(previous) = refresh {
                        match self.reauthenticate(previous).await {
                            Ok(attempt) => refreshed = Some((attempt, rejection)),
                            Err(error) => {
                                self.client.observe_rejection(self.started, rejection);
                                return Err(error);
                            }
                        }
                    }
                }
                Err(error) if error.is_retryable_transport() => {
                    self.tracker.failed_http(&error);
                    if let Some(retry_number) = self.reserve_retry() {
                        self.wait_before_retry(retry_number, None, RetryCause::Transport)
                            .await?;
                        continue;
                    }
                    if self.resilience.is_none() {
                        return Err(transport_failure());
                    }
                    return Err(LoopError::Provider(format!(
                        "{provider_name} request failed: {error}"
                    )));
                }
                Err(error) => {
                    self.tracker.failed_http(&error);
                    return Err(LoopError::Provider(format!(
                        "{provider_name} request failed: {error}"
                    )));
                }
            }
        }
    }

    async fn replay_stream(
        &self,
        cause: RetryCause,
        upstream: Option<ProviderClassification>,
    ) -> Result<(BodyStream, TruncatedStreamDetector), LoopError> {
        let retry_number = self.reserve_retry().ok_or_else(|| match upstream {
            Some(upstream) => LoopError::ProviderFailure(Box::new(ProviderFailure {
                route: ProviderRoute::Unknown,
                reason: ProviderFailureReason::RetryExhausted,
                last_attempt_reason: Some(ProviderFailureReason::ResponseFailed),
                upstream,
                accounting: self.tracker.accounting(),
            })),
            None => LoopError::Provider("completions stream retry budget is exhausted".into()),
        })?;
        self.wait_before_retry(retry_number, None, cause).await?;
        let response = self.open_response().await?;
        if !response.status().is_success() {
            self.client
                .observe_rejection(self.started, HttpRejection::from_response(&response));
            return Err(LoopError::Provider(format!(
                "{} stream replay failed with status {}",
                self.provider.provider_name(),
                response.status()
            )));
        }
        let integrity = TruncatedStreamDetector::from_headers(response.headers());
        Ok((response.bytes_stream(), integrity))
    }
}

impl<P: CompletionsProvider + 'static> ModelAdapter for CompletionsAdapter<P> {
    type Session = CompletionsSession<P>;

    async fn start_session(&self, config: SessionConfig) -> Result<Self::Session, LoopError> {
        // The provider's typed request config is opaque to the adapter; the
        // serialized "model" key is the chat-completions contract, so pull
        // the telemetry model name from there.
        let model = serde_json::to_value(self.provider.config())
            .ok()
            .and_then(|config| {
                config
                    .get("model")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            });
        Ok(CompletionsSession {
            client: self.client.clone(),
            provider: self.provider.clone(),
            model,
            provider_label: self.provider_label.clone(),
            authentication: self.authentication.clone(),
            resilience: self.resilience.clone(),
            recovery: if self.resilience.is_none() {
                StreamRecovery::Legacy
            } else if config.consumer_capabilities.response_attempt_supersession {
                StreamRecovery::Supersede
            } else {
                StreamRecovery::BeforeOutput
            },
            wire_cache: request::WireFragmentCache::default(),
            retry_observer: None,
        })
    }

    fn provider_name(&self) -> Option<&str> {
        Some(&self.provider_label)
    }
}

impl<P: CompletionsProvider + 'static> ModelSession for CompletionsSession<P> {
    type Turn = CompletionsTurn;

    fn set_retry_observer(&mut self, observer: Option<Arc<dyn RetryObserver>>) {
        self.retry_observer = observer;
    }

    async fn begin_turn(
        &mut self,
        turn_request: TurnRequest,
        cancellation: Option<&TurnCancellation>,
    ) -> Result<CompletionsTurn, LoopError> {
        let started = Instant::now();
        let provider = self.provider.clone();
        let provider_name = provider.provider_name().to_owned();
        let deadline = self
            .resilience
            .as_ref()
            .and_then(ResilienceConfig::logical_deadline);
        let tracker = Arc::new(RetryTracker::new(self.retry_observer.clone(), started));

        let request_future = async {
            let body = request::build_request_bytes_cached(
                provider.as_ref(),
                &turn_request,
                &mut self.wire_cache,
            )
            .map(Bytes::from)
            .map_err(|e| LoopError::Provider(e.to_string()))?;
            let replay_request = ReplayRequest {
                client: self.client.clone(),
                provider: provider.clone(),
                body,
                authentication: self.authentication.clone(),
                authentication_attempt: Arc::new(std::sync::Mutex::new(None)),
                initial_binding: Arc::default(),
                reauthenticated: Arc::new(AtomicBool::new(false)),
                resilience: self.resilience.clone(),
                deadline: deadline.clone(),
                started,
                retries_used: Arc::new(AtomicUsize::new(0)),
                tracker: tracker.clone(),
                unknown_throttles: Arc::default(),
            };

            loop {
                let response = replay_request.open_response().await?;
                let status = response.status();
                if provider.streaming() && status.is_success() {
                    let provider_for_postprocess = provider.clone();
                    let postprocess: PostprocessResponse = Arc::new(move |usage, metadata, raw| {
                        provider_for_postprocess.postprocess_response(usage, metadata, raw);
                    });
                    let integrity = TruncatedStreamDetector::from_headers(response.headers());
                    let idle_timeout = self
                        .resilience
                        .as_ref()
                        .and_then(|config| config.stream_idle_timeout.or(config.attempt_timeout));
                    let replay = self.resilience.as_ref().and_then(|config| {
                        (config.max_retries > 0).then(|| {
                            let replay_request = replay_request.clone();
                            Box::new(move |cause, upstream| {
                                let replay_request = replay_request.clone();
                                Box::pin(async move {
                                    replay_request.replay_stream(cause, upstream).await
                                }) as BoxFuture<'static, _>
                            }) as StreamReplay
                        })
                    });
                    let retry_all = (self.resilience.is_some()
                        && self.client.retries_upstream_failures())
                    .then(|| {
                        let provider = provider.clone();
                        Arc::new(move |sse: &sse::SseEvent| {
                            // Provider hooks identify context overflows on 400s.
                            let inspect = |body: &str| {
                                provider
                                    .preprocess_response(StatusCode::BAD_REQUEST, body)
                                    .err()
                                    .filter(LoopError::is_context_length_exceeded)
                            };
                            // They expect an envelope, which a named error frame may omit.
                            inspect(&sse.data).or_else(|| {
                                (sse.name.as_deref() == Some("error"))
                                    .then(|| inspect(&format!(r#"{{"error":{}}}"#, sse.data)))
                                    .flatten()
                            })
                        }) as ContextOverflow
                    });
                    return Ok(CompletionsTurn::streaming(
                        response.bytes_stream(),
                        postprocess,
                        idle_timeout,
                        self.recovery,
                        deadline.clone(),
                        integrity,
                        replay,
                    )
                    .retrying_all(retry_all));
                }

                let rejection =
                    (!status.is_success()).then(|| HttpRejection::from_response(&response));
                let body_result = replay_request.read_response_text(response).await;
                let body = match body_result {
                    Ok(body) => body,
                    Err(error) if is_retryable_body_read(status, &error) => {
                        tracker.failed_http(&error);
                        if let Some(retry_number) = replay_request.reserve_retry() {
                            replay_request
                                .wait_before_retry(
                                    retry_number,
                                    None,
                                    RetryCause::from_stream_error(&error),
                                )
                                .await?;
                            continue;
                        }
                        if self.resilience.is_none() {
                            return Err(transport_failure());
                        }
                        return Err(LoopError::Provider(format!(
                            "failed to read {provider_name} response body: {error}"
                        )));
                    }
                    Err(error) => {
                        tracker.failed_http(&error);
                        if let Some(rejection) = rejection {
                            self.client.observe_rejection(started, rejection);
                        }
                        return Err(LoopError::Provider(format!(
                            "failed to read {provider_name} response body: {error}"
                        )));
                    }
                };

                let inspected = provider.preprocess_response(status, &body);
                if let Some(mut rejection) = rejection {
                    if let Err(error) = &inspected {
                        if let Some(failure) = error.provider_failure() {
                            rejection.error_type = failure.upstream.error_type.diagnostic_label();
                            rejection.classification = failure.upstream.code.diagnostic_label();
                        }
                        if error.is_context_length_exceeded() {
                            rejection.classification = Some("context_length_exceeded");
                        }
                    }
                    self.client.observe_rejection(started, rejection);
                }
                if status.is_success() && inspected.is_err() {
                    tracker.failed(
                        ProviderFailureReason::ResponseFailed,
                        ProviderClassification::default(),
                    );
                }
                inspected?;
                if !status.is_success() {
                    return Err(LoopError::Provider(format!(
                        "{provider_name} request failed with status {status}: {body}"
                    )));
                }
                let (events, _raw) = response::build_turn_from_response(provider.as_ref(), &body)
                    .map_err(|e| {
                    tracker.failed(
                        ProviderFailureReason::Protocol,
                        ProviderClassification::default(),
                    );
                    LoopError::Provider(e.to_string())
                })?;
                return Ok(CompletionsTurn::buffered(events));
            }
        };

        cancellable(request_future, cancellation)
            .await
            .map(|turn| turn.tracked(tracker.clone()))
            .inspect_err(|error| tracker.stopped(error))
    }

    fn model_name(&self) -> Option<&str> {
        self.model.as_deref()
    }

    fn provider_name(&self) -> Option<&str> {
        Some(&self.provider_label)
    }
}

impl CompletionsTurn {
    async fn advance(
        &mut self,
        cancellation: Option<&TurnCancellation>,
    ) -> Result<Option<ModelTurnEvent>, LoopError> {
        if cancellation.is_some_and(TurnCancellation::is_cancelled) {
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
                cancellable(
                    next_streaming_event(state, self.tracker.as_deref(), cancellation),
                    cancellation,
                )
                .await
            }
        }
    }
}

impl ModelTurn for CompletionsTurn {
    fn on_cancelled(&mut self) {
        if let Some(tracker) = &self.tracker {
            tracker.stopped(&LoopError::Cancelled);
        }
    }

    async fn next_event(
        &mut self,
        cancellation: Option<&TurnCancellation>,
    ) -> Result<Option<ModelTurnEvent>, LoopError> {
        let result = self.advance(cancellation).await;
        if let Some(tracker) = &self.tracker {
            match &result {
                Ok(Some(ModelTurnEvent::Finished(_))) => tracker.succeeded(),
                // The caller treats a missing terminal event as a premature end.
                Ok(None) => tracker.stopped(&transport_failure()),
                Err(error) => tracker.stopped(error),
                Ok(Some(_)) => {}
            }
        }
        result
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

async fn cancellable<T>(
    operation: impl std::future::Future<Output = Result<T, LoopError>>,
    cancellation: Option<&TurnCancellation>,
) -> Result<T, LoopError> {
    let Some(cancellation) = cancellation else {
        return operation.await;
    };
    let cancelled = cancellation.cancelled();
    futures_util::pin_mut!(cancelled, operation);
    match select(cancelled, operation).await {
        Either::Left(_) => Err(LoopError::Cancelled),
        Either::Right((result, _)) => result,
    }
}

async fn next_streaming_event(
    state: &mut StreamingState,
    tracker: Option<&RetryTracker>,
    cancellation: Option<&TurnCancellation>,
) -> Result<Option<ModelTurnEvent>, LoopError> {
    let StreamingState {
        body,
        decoder,
        translator,
        pending,
        eof,
        visible_output,
        recovery,
        retry_all,
        idle_timeout,
        idle_timer,
        deadline,
        integrity,
        replay,
        replacement,
        postprocess,
    } = state;
    let failed = |reason, upstream: Option<ProviderClassification>| {
        if let Some(tracker) = tracker {
            tracker.failed(reason, upstream.unwrap_or_default());
        }
    };
    loop {
        if cancellation.is_some_and(TurnCancellation::is_cancelled) {
            return Err(LoopError::Cancelled);
        }
        if let Some(future) = replacement.as_mut() {
            let result = future.await;
            *replacement = None;
            (*body, *integrity) = result?;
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
        let mut upstream = None;
        let failure = match chunk {
            Ok(Some(bytes)) => {
                integrity.observe(&bytes);
                let records = decoder.feed_bytes(&bytes).map_err(|e| {
                    LoopError::Provider(format!("invalid UTF-8 in completions stream: {e}"))
                });
                // The record limit is local; a resend cannot satisfy it.
                decoder.check_pending_record()?;
                let result = records.and_then(|records| {
                    records.iter().try_for_each(|sse| {
                        translator
                            .handle_into(sse, postprocess, pending)
                            .map(|_| ())
                            .map_err(|e| {
                                upstream = classify_error_frame(sse);
                                retry_all
                                    .as_ref()
                                    .and_then(|context_overflow| context_overflow(sse))
                                    .unwrap_or_else(|| LoopError::Provider(e.to_string()))
                            })
                    })
                });
                if result.is_err() {
                    let reason = if upstream.is_some() {
                        ProviderFailureReason::ResponseFailed
                    } else {
                        ProviderFailureReason::Protocol
                    };
                    failed(reason, upstream);
                }
                match result {
                    Ok(()) => None,
                    // Never repeat a completed response or a context overflow.
                    Err(error)
                        if retry_all.is_none()
                            || translator.is_done()
                            || translator.exceeded_refusal_limit()
                            || error.is_context_length_exceeded() =>
                    {
                        return Err(error);
                    }
                    Err(error) => Some((error, RetryCause::ProviderFailure)),
                }
            }
            Ok(None) if *recovery == StreamRecovery::Legacy => {
                if integrity.finish().is_err() {
                    return Err(transport_failure());
                }
                if decoder.has_partial_utf8() {
                    return Err(LoopError::Provider(
                        "incomplete UTF-8 in completions stream".into(),
                    ));
                }
                *eof = true;
                None
            }
            Ok(None) => {
                *eof = true;
                failed(ProviderFailureReason::Transport, None);
                let message = match integrity.finish() {
                    Ok(()) => "completions stream ended before its terminal event".to_owned(),
                    Err(error) => format!("completions stream body error: {error}"),
                };
                Some((LoopError::Provider(message), RetryCause::TruncatedStream))
            }
            Err(error) if !error.is_retryable_transport() && retry_all.is_none() => {
                if let Some(tracker) = tracker {
                    tracker.failed_http(&error);
                }
                return Err(LoopError::Provider(format!(
                    "completions stream body error: {error}"
                )));
            }
            Err(_) if *recovery == StreamRecovery::Legacy => return Err(transport_failure()),
            Err(error) => {
                if let Some(tracker) = tracker {
                    tracker.failed_http(&error);
                }
                Some((
                    LoopError::Provider(format!("completions stream body error: {error}")),
                    RetryCause::from_stream_error(&error),
                ))
            }
        };

        let Some((failure, cause)) = failure else {
            continue;
        };
        let Some(replay) = replay.as_mut() else {
            return Err(failure);
        };
        if *visible_output && *recovery != StreamRecovery::Supersede {
            if let Some(tracker) = tracker {
                tracker.stop(ProviderFailureReason::ReplayUnsafe);
            }
            return Err(failure);
        }

        // Release a stalled connection before opening the replacement.
        *body = Box::pin(futures_util::stream::empty());
        // Keep the reservation and backoff alive if next_event is dropped.
        *replacement = Some(replay(cause, upstream));
    }
}
