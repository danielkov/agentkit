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

mod sse;
mod stream;

#[cfg(test)]
mod resilience_tests;

use std::collections::VecDeque;

use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use agentkit_core::{MetadataMap, TurnCancellation, Usage};
use agentkit_http::{
    Authentication, AuthenticationAttempt, BodyStream, Bytes, Http, HttpError, HttpRejection,
    HttpRequestBuilder, HttpResponse, LogicalDeadline, ResilienceConfig, RetryCause, StatusCode,
    StreamIdleTimer, TruncatedStreamDetector, retry_hint, run_bounded,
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
use crate::stream::{EventTranslator, PostprocessResponse, SseDecoder};
use agentkit_loop::inference::{Action, Fault, Recovery, StopReason};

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

    /// Retry and timeout overrides. `None` uses `ResilienceConfig::default()`.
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
    resilience: ResilienceConfig,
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
        let resilience = provider.resilience_config().unwrap_or_default();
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
        let resilience = provider.resilience_config().unwrap_or_default();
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

    /// Overrides request and stream retries and timeouts. Replaying visible output
    /// requires a session consumer that supports response attempt supersession.
    pub fn with_resilience(mut self, resilience: ResilienceConfig) -> Self {
        self.resilience = resilience;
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
    resilience: ResilienceConfig,
    recovery: StreamRecovery,
    wire_cache: request::WireFragmentCache,
    retry_observer: Option<Arc<dyn RetryObserver>>,
}

/// A turn from a chat completion response.
pub struct CompletionsTurn {
    inner: TurnInner,
    tracker: Option<Arc<Recovery>>,
}

enum TurnInner {
    Buffered { events: VecDeque<ModelTurnEvent> },
    Streaming(Box<StreamingState>),
}

type Replacement = BoxFuture<'static, Result<(BodyStream, TruncatedStreamDetector), LoopError>>;
/// Returns the typed error when an error frame reports a context overflow.
type ContextOverflow = Arc<dyn Fn(&sse::SseEvent) -> Option<LoopError> + Send + Sync>;
type StreamReplay = Box<dyn FnMut(RetryCause, Fault) -> Replacement + Send>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum StreamRecovery {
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
    context_overflow: Option<ContextOverflow>,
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
                context_overflow: None,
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

    fn tracked(mut self, tracker: Arc<Recovery>) -> Self {
        self.tracker = Some(tracker);
        self
    }

    fn with_context_check(mut self, context_overflow: Option<ContextOverflow>) -> Self {
        if let TurnInner::Streaming(state) = &mut self.inner {
            state.context_overflow = context_overflow;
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
    resilience: ResilienceConfig,
    deadline: Option<LogicalDeadline>,
    started: Instant,
    tracker: Arc<Recovery>,
}

fn provider_failure(reason: ProviderFailureReason, upstream: ProviderClassification) -> LoopError {
    LoopError::ProviderFailure(Box::new(ProviderFailure {
        route: ProviderRoute::Completions,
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
    let mut upstream = rejection_source(&value, StatusCode::OK);
    upstream.http_status = value
        .get("status_code")
        .and_then(Value::as_u64)
        .and_then(|status| u16::try_from(status).ok());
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
    deadline: Option<&LogicalDeadline>,
) -> Option<String> {
    let read = async move {
        let mut body = response.bytes_stream();
        let mut idle_timer = StreamIdleTimer::new();
        let mut bytes = Vec::new();
        while let Some(chunk) = idle_timer.next_chunk(&mut body, None, deadline).await? {
            if bytes.len().saturating_add(chunk.len()) > 64 * 1024 {
                return Ok(None);
            }
            bytes.extend_from_slice(&chunk);
        }
        Ok(String::from_utf8(bytes).ok())
    };
    // A rejection is not a live stream. Bound classification by its own
    // two-second cap and the operation deadline, not the generation idle gap.
    let limit = Duration::from_secs(2);
    run_bounded(read, Some(limit), deadline, "rejection body")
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

fn recovery(config: &ResilienceConfig, observer: Option<Arc<dyn RetryObserver>>) -> Arc<Recovery> {
    Arc::new(Recovery::new(
        ProviderRoute::Completions,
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

fn http_fault(error: &HttpError) -> Fault {
    match error {
        HttpError::Timeout {
            operation: "logical request retry budget",
            ..
        } => Fault::new(ProviderFailureReason::RetryBudget).stop(StopReason::DeadlineReached),
        HttpError::Timeout {
            operation: "response stream idle",
            ..
        } => Fault::new(ProviderFailureReason::IdleTimeout),
        HttpError::Timeout { .. } => Fault::new(ProviderFailureReason::AttemptTimeout),
        HttpError::InvalidUrl(_) | HttpError::InvalidHeader(_) | HttpError::Serialize(_) => {
            Fault::new(ProviderFailureReason::InvalidRequest)
        }
        HttpError::Other(_) | HttpError::Deserialize(_) => {
            Fault::new(ProviderFailureReason::Protocol)
        }
        _ => Fault::new(ProviderFailureReason::Transport),
    }
}

impl<P: CompletionsProvider + 'static> ReplayRequest<P> {
    fn attempt_timeout(&self) -> Option<Duration> {
        self.resilience.attempt_timeout
    }

    async fn authentication_attempt(&self) -> Result<Option<AuthenticationAttempt>, LoopError> {
        let existing = self
            .authentication_attempt
            .lock()
            .map_err(|_| LoopError::Provider("authentication state lock poisoned".into()))?
            .clone();
        if self.authentication.is_none()
            || (existing.is_some()
                && !self
                    .authentication
                    .as_ref()
                    .is_some_and(Authentication::refresh_before_retry))
        {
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
                Some(
                    self.resilience
                        .attempt_timeout
                        .unwrap_or(Duration::from_secs(30)),
                ),
                self.deadline.as_ref(),
                operation,
            )
            .await
            {
                Ok(attempt) => {
                    // Keep the exact rejected grant for a possible reactive refresh.
                    {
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

                Err(error @ HttpError::Timeout { .. }) => {
                    self.recover(http_fault(&error), None).await?;
                }
                Err(_) => return Err(StopReason::CredentialsRequired.error()),
            }
        }
    }

    async fn recover(&self, fault: Fault, cause: Option<RetryCause>) -> Result<bool, LoopError> {
        let number = self.tracker.retries();
        let action = self.tracker.decide(fault);
        let delay = match action {
            Action::Refresh if self.authentication.is_none() => {
                return Err(self.tracker.finish(StopReason::CredentialsRequired.error()));
            }
            Action::Refresh => Duration::ZERO,
            Action::Retry(delay) => delay,
            Action::Stop(stop) => return Err(self.tracker.finish(stop.error())),
            Action::RepairContext => return Err(StopReason::ContextUnrepairable.error()),
        };
        if let Some(cause) = cause {
            self.client
                .observe_retry(self.started, number, delay, cause);
        }
        if matches!(action, Action::Refresh) {
            return Ok(true);
        }
        self.tracker.wait(delay).await?;
        Ok(false)
    }
    async fn execute_attempt(
        &self,
        request: agentkit_http::HttpRequest,
    ) -> Result<HttpResponse, HttpError> {
        // Header setup is independent of the idle window between SSE chunks.
        let setup = Some(
            self.resilience
                .attempt_timeout
                .unwrap_or(Duration::from_secs(300)),
        );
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
        let idle = self.resilience.stream_idle_timeout;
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
        if let Err(error) = self.provider.preprocess_response(status, body)
            && error.is_context_length_exceeded()
        {
            return Err(error);
        }

        let value = serde_json::from_str::<Value>(body).unwrap_or_default();
        Ok(rejection_source(&value, status))
    }

    async fn open_response(&self, refresh: bool) -> Result<HttpResponse, LoopError> {
        let mut refreshed = if refresh {
            let attempt = self
                .authentication_attempt
                .lock()
                .map_err(|_| StopReason::InvariantBroken.error())?
                .clone()
                .ok_or_else(|| StopReason::CredentialsRequired.error())?;
            Some(self.reauthenticate(attempt).await?)
        } else {
            None
        };
        loop {
            let authentication = match refreshed.take() {
                Some(attempt) => Some(attempt),
                None => self.authentication_attempt().await?,
            };
            // None is also a binding; retries cannot silently switch accounts.
            if let Some(attempt) = &authentication {
                let binding = self
                    .initial_binding
                    .get_or_init(|| attempt.binding().map(str::to_owned));
                if binding.as_deref() != attempt.binding() {
                    return Err(StopReason::CredentialsRequired.error());
                }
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
            let request = builder
                .body(self.body.clone())
                .build()
                .map_err(|_| StopReason::InvalidInput.error())?;
            let response = match self.execute_attempt(request).await {
                Ok(response) if response.status().is_success() => return Ok(response),
                Ok(response) => response,
                Err(error) => {
                    self.recover(http_fault(&error), Some(RetryCause::Transport))
                        .await?;
                    continue;
                }
            };
            let status = response.status();
            let mut rejection = HttpRejection::from_response(&response);
            let hint = retry_hint(response.headers());
            let body = rejection_body(response, self.deadline.as_ref())
                .await
                .unwrap_or_default();
            let upstream = self.classify_status(status, &body).inspect_err(|_| {
                rejection.classification = Some("context_length_exceeded");
                self.client
                    .observe_rejection(self.started, rejection.clone());
            })?;
            rejection.error_type = upstream.error_type.diagnostic_label();
            rejection.classification = upstream.code.diagnostic_label();
            let fault = upstream_fault(ProviderFailureReason::HttpStatus, upstream).hint(hint);
            let terminal = |_: &LoopError| {
                self.client
                    .observe_rejection(self.started, rejection.clone())
            };
            if self
                .recover(fault, Some(RetryCause::HttpRejection(rejection.clone())))
                .await
                .inspect_err(terminal)?
            {
                let previous =
                    authentication.ok_or_else(|| StopReason::CredentialsRequired.error())?;
                refreshed = Some(self.reauthenticate(previous).await.inspect_err(terminal)?);
            }
        }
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

fn rejection_source(value: &Value, status: StatusCode) -> ProviderClassification {
    use UpstreamErrorKind::{ContextLengthExceeded, Unknown};
    let (outer, inner) = rejection_kinds(value, status);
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
    upstream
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
            recovery: if config.consumer_capabilities.response_attempt_supersession {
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
        let deadline = self.resilience.logical_deadline();
        let tracker = recovery(&self.resilience, self.retry_observer.clone());

        let request_future = async {
            let body = request::build_request_bytes_cached(
                provider.as_ref(),
                &turn_request,
                &mut self.wire_cache,
            )
            .map(Bytes::from)
            .map_err(|_| StopReason::InvalidInput.error())?;
            let replay_request = ReplayRequest {
                client: self.client.clone(),
                provider: provider.clone(),
                body,
                authentication: self.authentication.clone(),
                authentication_attempt: Arc::new(std::sync::Mutex::new(None)),
                initial_binding: Arc::default(),
                resilience: self.resilience.clone(),
                deadline: deadline.clone(),
                started,
                tracker: tracker.clone(),
            };

            let mut refresh = false;
            loop {
                let response = replay_request
                    .open_response(std::mem::take(&mut refresh))
                    .await?;
                let status = response.status();
                if provider.streaming() {
                    let provider_for_postprocess = provider.clone();
                    let postprocess: PostprocessResponse = Arc::new(move |usage, metadata, raw| {
                        provider_for_postprocess.postprocess_response(usage, metadata, raw);
                    });
                    let integrity = TruncatedStreamDetector::from_headers(response.headers());
                    let idle_timeout = self
                        .resilience
                        .stream_idle_timeout
                        .or(self.resilience.attempt_timeout);
                    let replay = Some({
                        let replay_request = replay_request.clone();
                        Box::new(move |cause, fault| {
                            let replay_request = replay_request.clone();
                            Box::pin(
                                async move { replay_request.replay_stream(cause, fault).await },
                            ) as BoxFuture<'static, _>
                        }) as StreamReplay
                    });
                    let context_overflow = Some({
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
                    .with_context_check(context_overflow));
                }

                let body = match replay_request.read_response_text(response).await {
                    Ok(body) => body,
                    Err(error) => {
                        replay_request
                            .recover(
                                http_fault(&error),
                                Some(RetryCause::from_stream_error(&error)),
                            )
                            .await?;
                        continue;
                    }
                };
                let error = match provider.preprocess_response(status, &body) {
                    Err(error) if error.is_context_length_exceeded() => return Err(error),
                    Err(error) => Some(error),
                    Ok(()) => match response::build_turn_from_response(provider.as_ref(), &body) {
                        Ok((events, _)) => return Ok(CompletionsTurn::buffered(events)),
                        Err(_) => None,
                    },
                };
                let fault = if let Some(error) =
                    error.as_ref().filter(|e| e.provider_failure().is_some())
                {
                    Fault::from_error(error)
                } else if let Ok(value) = serde_json::from_str::<Value>(&body)
                    && value.get("error").is_some()
                {
                    upstream_fault(
                        ProviderFailureReason::ResponseFailed,
                        rejection_source(&value, status),
                    )
                } else {
                    Fault::new(ProviderFailureReason::Protocol)
                };
                refresh = replay_request
                    .recover(fault, Some(RetryCause::ProviderFailure))
                    .await?;
            }
        };
        cancellable(request_future, cancellation)
            .await
            .map(|turn| turn.tracked(tracker.clone()))
            .map_err(|error| tracker.finish(error))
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
                cancellable(next_streaming_event(state, cancellation), cancellation).await
            }
        }
    }
}

impl ModelTurn for CompletionsTurn {
    fn on_cancelled(&mut self) {
        if let Some(tracker) = &self.tracker {
            let _ = tracker.finish(LoopError::Cancelled);
        }
    }

    async fn next_event(
        &mut self,
        cancellation: Option<&TurnCancellation>,
    ) -> Result<Option<ModelTurnEvent>, LoopError> {
        let result = self.advance(cancellation).await;
        if let Some(tracker) = &self.tracker {
            if matches!(result, Ok(Some(ModelTurnEvent::Finished(_)))) {
                tracker.succeed();
            }
            return result.map_err(|error| tracker.finish(error));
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
        context_overflow,
        idle_timeout,
        idle_timer,
        deadline,
        integrity,
        replay,
        replacement,
        postprocess,
    } = state;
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
                decoder
                    .check_pending_record()
                    .map_err(|_| StopReason::BufferLimit.error())?;
                let result = records.and_then(|records| {
                    records.iter().try_for_each(|sse| {
                        translator
                            .handle_into(sse, postprocess, pending)
                            .map(|_| ())
                            .map_err(|error| {
                                upstream = classify_error_frame(sse);
                                context_overflow
                                    .as_ref()
                                    .and_then(|check| check(sse))
                                    .unwrap_or_else(|| LoopError::Provider(error.to_string()))
                            })
                    })
                });
                match result {
                    Ok(()) => continue,
                    Err(error) if error.is_context_length_exceeded() => return Err(error),
                    Err(_) if translator.is_done() => {
                        return Err(StopReason::AlreadyCompleted.error());
                    }
                    Err(_) if translator.exceeded_refusal_limit() => {
                        return Err(StopReason::BufferLimit.error());
                    }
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
                let reason = if integrity.finish().is_ok() && decoder.has_partial_utf8() {
                    ProviderFailureReason::Protocol
                } else {
                    ProviderFailureReason::Transport
                };
                (RetryCause::TruncatedStream, Fault::new(reason))
            }
            Err(error) => (RetryCause::from_stream_error(&error), http_fault(&error)),
        };
        let Some(replay) = replay.as_mut() else {
            return Err(
                if deadline.as_ref().is_some_and(|d| d.remaining().is_err()) {
                    StopReason::DeadlineReached.error()
                } else {
                    transport_failure()
                },
            );
        };
        let (cause, fault) = failure;
        let irrevocable = *visible_output && *recovery != StreamRecovery::Supersede;
        *body = Box::pin(futures_util::stream::empty());
        // Keep the reservation and backoff alive if next_event is dropped.
        *replacement = Some(replay(cause, fault.visible(irrevocable)));
    }
}
