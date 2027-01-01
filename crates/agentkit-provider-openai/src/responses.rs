//! Transport-neutral OpenAI Responses API adapter.

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt;
use std::future::Future;
use std::io::Write as _;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;

use agentkit_core::{
    DataRef, Delta, FinishReason, Item, ItemKind, MediaPart, MessageId, MetadataMap, Modality,
    Part, PartId, PartKind, ReasoningPart, TextPart, TokenUsage, ToolCallPart, ToolOutput,
    TurnCancellation, Usage,
};
use agentkit_http::{
    Authentication, AuthenticationAttempt, AuthenticationProvider, HeaderMap, HeaderValue, Http,
    HttpError, HttpRejection, ResilienceConfig, RetryCause, StatusCode, StreamIdleTimer,
    TruncatedStreamDetector, is_retryable_status, sleep,
};
use agentkit_loop::{
    LoopError, ModelAdapter, ModelSession, ModelTurn, ModelTurnEvent, ModelTurnResult,
    PromptCacheMode, PromptCacheStrategy, ProviderClassification, ProviderFailure,
    ProviderFailureReason, ProviderRetryEvent, ProviderRoute, RetryAccounting, RetryObserver,
    RetryProgress, SessionConfig, TurnRequest, UpstreamErrorKind, set_provider_finish_reasons,
};
use futures_util::future::{Either, select};
use serde_json::{Map, Value, json};
use thiserror::Error;
use zeroize::{Zeroize, Zeroizing};

mod blanks;
mod hedge;
mod retry;
mod websocket;
use hedge::{Hedge, HedgeStep};
use retry::{RetryTracker, local_error, provider_error, stream_classification};

const PUBLIC_ENDPOINT: &str = "https://api.openai.com/v1/responses";
const PRIVATE_ENDPOINT: &str = "https://chatgpt.com/backend-api/codex/responses";
const DEFAULT_MAX_REQUEST_BYTES: usize = 32 * 1024 * 1024;
const DEFAULT_MAX_ATTEMPT_BYTES: usize = 16 * 1024 * 1024;
const DEFAULT_MAX_WIRE_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_MAX_TEXT_BYTES: usize = 8 * 1024 * 1024;
const DEFAULT_MAX_ITEMS: usize = 100_000;
const CONTINUATION_METADATA: &str = "openai.responses.continuation.v1";
const CONTINUATION_SCHEMA_VERSION: u64 = 3;
const GENERATED_IMAGE_METADATA: &str = "openai.responses.generated_image.v1";
const X_CODEX_TURN_STATE: &str = "x-codex-turn-state";
const X_CODEX_ROUTING_HINT: &str = "x-codex-routing-hint";
const MAX_CACHE_KEY_BYTES: usize = 256;
const DEFAULT_SETUP_TIMEOUT: Duration = Duration::from_secs(120);
const HTTP_TERMINAL_DRAIN_TIMEOUT: Duration = Duration::from_secs(30);

/// Selects the public Responses API or ChatGPT's private Codex-shaped profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenAIResponsesProfile {
    /// `https://api.openai.com/v1/responses`, including public request fields.
    Public,
    /// `https://chatgpt.com/backend-api/codex/responses`, with its narrower field policy.
    ChatGptPrivate,
}

/// Transport selection for a Responses session. HTTP/SSE remains the default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OpenAIResponsesTransport {
    #[default]
    Http,
    /// Require a real WebSocket upgrade; never fall back to HTTP.
    WebSocket,
    /// Try WebSocket, then use HTTP for this session after HTTP 426.
    Auto,
}

/// Bounds serialized requests, streamed responses, counts, and individual fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpenAIResponsesLimits {
    /// Maximum serialized JSON request body size.
    pub max_request_bytes: usize,
    /// Maximum wire bytes accepted from one response attempt.
    pub max_attempt_bytes: usize,
    /// Maximum aggregate wire bytes accepted across all attempts for one logical turn.
    /// Bytes of a copy discarded by [`OpenAIResponsesConfig::with_hedge_delay`], or of an
    /// original received after its winning copy was sent, do not count.
    pub max_wire_bytes: usize,
    /// Maximum request/response collection cardinality and exclusive index bound.
    pub max_items: usize,
    /// Maximum bytes accepted in any text, reasoning, ciphertext, or media field.
    pub max_text_bytes: usize,
}

impl Default for OpenAIResponsesLimits {
    fn default() -> Self {
        Self {
            max_request_bytes: DEFAULT_MAX_REQUEST_BYTES,
            max_attempt_bytes: DEFAULT_MAX_ATTEMPT_BYTES,
            max_wire_bytes: DEFAULT_MAX_WIRE_BYTES,
            max_items: DEFAULT_MAX_ITEMS,
            max_text_bytes: DEFAULT_MAX_TEXT_BYTES,
        }
    }
}

/// Controls fields whose support differs between Responses deployments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenAIResponsesRequestPolicy {
    /// Downgrade system/context items to developer messages. Required by the private profile.
    pub downgrade_system_to_developer: bool,
    /// Send `store`; both built-in profiles default to `false`.
    pub store: Option<bool>,
    /// Ask the service to return encrypted reasoning for safe continuation.
    pub include_encrypted_reasoning: bool,
    /// Send `max_output_tokens` when configured. The private profile rejects it.
    pub send_max_output_tokens: bool,
}

impl OpenAIResponsesRequestPolicy {
    pub fn public() -> Self {
        Self {
            downgrade_system_to_developer: false,
            store: Some(false),
            include_encrypted_reasoning: true,
            send_max_output_tokens: true,
        }
    }

    pub fn chatgpt_private() -> Self {
        Self {
            downgrade_system_to_developer: true,
            store: Some(false),
            include_encrypted_reasoning: true,
            send_max_output_tokens: false,
        }
    }
}

/// Configuration shared by public and private Responses endpoints.
#[derive(Clone)]
pub struct OpenAIResponsesConfig {
    pub model: String,
    pub endpoint: String,
    pub profile: OpenAIResponsesProfile,
    pub headers: HeaderMap,
    pub request_policy: OpenAIResponsesRequestPolicy,
    pub reasoning_effort: Option<String>,
    pub max_output_tokens: Option<u32>,
    pub parallel_tool_calls: Option<bool>,
    authentication: Authentication,
    resilience: Option<ResilienceConfig>,
    limits: OpenAIResponsesLimits,
    user_agent: Option<String>,
    originator: Option<String>,
    transport: OpenAIResponsesTransport,
    websocket_no_proxy: bool,
    first_progress_timeout: Option<Duration>,
    progress_gap_timeout: Option<Duration>,
    hedge_delay: Option<Duration>,
}

impl fmt::Debug for OpenAIResponsesConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAIResponsesConfig")
            .field("model", &self.model)
            .field("endpoint", &self.endpoint)
            .field("profile", &self.profile)
            .field("transport", &self.transport)
            .field("websocket_no_proxy", &self.websocket_no_proxy)
            .field("first_progress_timeout", &self.first_progress_timeout)
            .field("progress_gap_timeout", &self.progress_gap_timeout)
            .field("hedge_delay", &self.hedge_delay)
            .field("header_names", &self.headers.keys().collect::<Vec<_>>())
            .field("request_policy", &self.request_policy)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("max_output_tokens", &self.max_output_tokens)
            .field("parallel_tool_calls", &self.parallel_tool_calls)
            .field("authentication", &"<redacted>")
            .field("resilience", &self.resilience)
            .field("limits", &self.limits)
            .field("user_agent", &self.user_agent)
            .field("originator", &self.originator)
            .finish()
    }
}

impl OpenAIResponsesConfig {
    /// Creates a public Responses configuration using the given authentication.
    ///
    /// The argument order is `(authentication, model)`, matching [`crate::OpenAIConfig::new`].
    /// Bare strings are treated as bearer tokens.
    pub fn new(authentication: impl Into<Authentication>, model: impl Into<String>) -> Self {
        Self::public(model, authentication)
    }

    /// Creates a public Responses configuration with injectable authentication.
    ///
    /// Unlike [`Self::new`], the profile-specific constructors take `(model, authentication)`.
    pub fn public(model: impl Into<String>, authentication: impl Into<Authentication>) -> Self {
        Self {
            model: model.into(),
            endpoint: PUBLIC_ENDPOINT.into(),
            profile: OpenAIResponsesProfile::Public,
            headers: HeaderMap::new(),
            request_policy: OpenAIResponsesRequestPolicy::public(),
            reasoning_effort: None,
            max_output_tokens: None,
            parallel_tool_calls: None,
            authentication: authentication.into(),
            resilience: None,
            limits: OpenAIResponsesLimits::default(),
            user_agent: None,
            originator: None,
            transport: OpenAIResponsesTransport::Http,
            websocket_no_proxy: false,
            first_progress_timeout: None,
            progress_gap_timeout: None,
            hedge_delay: None,
        }
    }

    /// Creates a private ChatGPT Codex Responses configuration.
    ///
    /// Profile-specific constructors take `(model, authentication)`; [`Self::new`] takes
    /// `(authentication, model)` for compatibility with [`crate::OpenAIConfig::new`].
    pub fn chatgpt_private(
        model: impl Into<String>,
        authentication: impl Into<Authentication>,
    ) -> Self {
        Self {
            model: model.into(),
            endpoint: PRIVATE_ENDPOINT.into(),
            profile: OpenAIResponsesProfile::ChatGptPrivate,
            headers: HeaderMap::new(),
            request_policy: OpenAIResponsesRequestPolicy::chatgpt_private(),
            reasoning_effort: None,
            max_output_tokens: None,
            parallel_tool_calls: Some(true),
            authentication: authentication.into(),
            resilience: None,
            limits: OpenAIResponsesLimits::default(),
            user_agent: None,
            originator: None,
            transport: OpenAIResponsesTransport::Http,
            websocket_no_proxy: false,
            first_progress_timeout: None,
            progress_gap_timeout: None,
            hedge_delay: None,
        }
    }

    /// Selects the transport without changing request or authentication semantics.
    pub fn with_transport(mut self, transport: OpenAIResponsesTransport) -> Self {
        self.transport = transport;
        self
    }

    /// Disables proxy discovery for WebSocket upgrades when `true`.
    ///
    /// Defaults to `false`, preserving reqwest's environment/system proxy discovery.
    /// Applies to both `WebSocket` and `Auto`, but not HTTP/SSE (including Auto fallback).
    /// A custom HTTP client's proxy policy is not inherited by the dedicated WebSocket
    /// client. Set this explicitly to preserve a no-proxy policy across transports.
    /// HTTP/1, redirect/retry restrictions, and handshake timeouts remain enforced.
    pub fn with_websocket_no_proxy(mut self, no_proxy: bool) -> Self {
        self.websocket_no_proxy = no_proxy;
        self
    }

    fn idle_timeout(&self) -> Option<Duration> {
        self.resilience.as_ref().map_or_else(
            || ResilienceConfig::default().stream_idle_timeout,
            |config| config.stream_idle_timeout,
        )
    }

    fn setup_timeout(&self) -> Duration {
        self.resilience
            .as_ref()
            .and_then(|config| config.attempt_timeout)
            .unwrap_or(DEFAULT_SETUP_TIMEOUT)
    }

    /// The first-progress bound covers opening the attempt too (connecting, sending,
    /// and waiting for response headers), not only the stream after it.
    fn open_timeout(&self) -> Duration {
        let setup = self.setup_timeout();
        self.first_progress_timeout
            .map_or(setup, |first| first.min(setup))
    }

    /// Bounds an attempt by response progress rather than by raw traffic.
    ///
    /// `first` limits the wait from opening an attempt to its first progress event
    /// (normally `response.created`); `gap` limits the wait between later progress
    /// events. Progress is any `response.*` event except `response.queued`,
    /// `response.in_progress` and `response.metadata`: keepalives, rate-limit,
    /// metadata and timing events can arrive indefinitely without the response
    /// advancing, so they do not reset these timers. A stalled attempt is a
    /// retryable failure. `None` disables a bound.
    ///
    /// Both bounds are disabled by default. Authentication and opening the stream
    /// remain bounded independently of inference progress.
    pub fn with_progress_timeouts(
        mut self,
        first: Option<Duration>,
        gap: Option<Duration>,
    ) -> Self {
        self.first_progress_timeout = first;
        self.progress_gap_timeout = gap;
        self
    }

    /// Sends a second copy of a WebSocket request that has produced nothing for `delay`.
    ///
    /// The copy uses its own connection while the original keeps running, because a
    /// stuck response cannot be told apart from a model that is reasoning quietly.
    /// The first one to advance answers the turn and the other is closed, so choose a
    /// delay above the longest quiet period the model normally needs. Each turn is
    /// copied at most once, including its retries, only before it has any output and
    /// only with `store: false`.
    ///
    /// Both copies may count against usage limits, and only the winner's usage is
    /// reported. A failed copy is ignored. If the original fails first, the copy replaces a
    /// retry, so a failure that would not be retried ends the turn. Disabled by default; use a delay below the bounds of
    /// [`Self::with_progress_timeouts`], which still apply to each attempt.
    pub fn with_hedge_delay(mut self, delay: Option<Duration>) -> Self {
        self.hedge_delay = delay;
        self
    }

    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = endpoint.into();
        self
    }

    /// Replaces non-authentication request headers. Authentication headers are applied last.
    pub fn with_headers(mut self, headers: HeaderMap) -> Self {
        self.headers = headers;
        self
    }

    pub fn with_authentication(mut self, authentication: impl Into<Authentication>) -> Self {
        self.authentication = authentication.into();
        self
    }

    /// Uses a custom refresh-capable authentication provider.
    pub fn with_authentication_provider<P: AuthenticationProvider>(self, provider: P) -> Self {
        self.with_authentication(Authentication::new(provider))
    }

    pub fn with_request_policy(mut self, policy: OpenAIResponsesRequestPolicy) -> Self {
        self.request_policy = policy;
        self
    }

    pub fn with_reasoning_effort(mut self, effort: impl Into<String>) -> Self {
        self.reasoning_effort = Some(effort.into());
        self
    }

    pub fn with_max_output_tokens(mut self, value: u32) -> Self {
        self.max_output_tokens = Some(value);
        self
    }

    pub fn with_parallel_tool_calls(mut self, value: bool) -> Self {
        self.parallel_tool_calls = Some(value);
        self
    }

    /// Opts into retries and stream/attempt timeouts. `None` means no transient retry.
    pub fn with_resilience(mut self, resilience: ResilienceConfig) -> Self {
        self.resilience = Some(resilience);
        self
    }

    fn unbounded(&self) -> bool {
        self.resilience
            .as_ref()
            .is_some_and(ResilienceConfig::is_unbounded)
    }

    /// Overrides request, response, item/event, and per-field limits.
    pub fn with_limits(mut self, limits: OpenAIResponsesLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Overrides the adapter's default HTTP user agent.
    pub fn with_user_agent(mut self, user_agent: impl Into<String>) -> Self {
        self.user_agent = Some(user_agent.into());
        self
    }

    /// Sets or overrides the Responses `originator` header.
    pub fn with_originator(mut self, originator: impl Into<String>) -> Self {
        self.originator = Some(originator.into());
        self
    }

    /// Encodes only the transport-neutral JSON request.
    ///
    /// This synchronous helper does not resolve authentication and therefore has no
    /// authentication binding. It rejects adapter-emitted continuation metadata instead of
    /// silently dropping bound function-call IDs, reasoning, or generated-image state. Submit
    /// the request through [`OpenAIResponsesAdapter`] when continuation replay is required.
    pub fn encode_request(&self, request: &TurnRequest) -> Result<Value, OpenAIResponsesError> {
        encode_request(self, request)
    }
}

/// Errors produced while configuring or encoding a Responses request.
#[derive(Debug, Error)]
pub enum OpenAIResponsesError {
    #[error("failed to create HTTP client: {0}")]
    HttpClient(#[source] HttpError),
    #[error("invalid Responses request: {0}")]
    InvalidRequest(String),
    #[error("Responses protocol error: {0}")]
    Protocol(String),
    #[error("Responses request serialization failed: {0}")]
    Serialize(#[source] serde_json::Error),
}

/// OpenAI Responses adapter with live SSE delivery and capability-gated attempt replacement.
#[derive(Clone)]
pub struct OpenAIResponsesAdapter {
    client: Http,
    config: Arc<OpenAIResponsesConfig>,
    websocket_client: Arc<Mutex<Option<websocket::CachedUpgradeClient>>>,
}

impl OpenAIResponsesAdapter {
    pub fn new(config: OpenAIResponsesConfig) -> Result<Self, OpenAIResponsesError> {
        validate_limits(config.limits)?;
        let client = reqwest::Client::builder()
            .build()
            .map(Http::new)
            .map_err(|error| OpenAIResponsesError::HttpClient(HttpError::request(error)))?;
        Ok(Self::with_client(config, client))
    }

    /// Creates an adapter over an arbitrary AgentKit HTTP transport.
    ///
    /// The [retry policy](agentkit_http::HttpRetryPolicy) applies to HTTP
    /// rejections and WebSocket upgrade failures, not in-stream error frames.
    /// With all rejections enabled, the private ChatGPT profile honors compound
    /// reset windows and caps server-directed waits at ten minutes.
    pub fn with_client(config: OpenAIResponsesConfig, client: Http) -> Self {
        Self {
            client,
            config: Arc::new(config),
            websocket_client: Arc::new(Mutex::new(None)),
        }
    }

    /// Overrides authentication after constructing the adapter.
    pub fn with_authentication(mut self, authentication: impl Into<Authentication>) -> Self {
        Arc::make_mut(&mut self.config).authentication = authentication.into();
        self
    }

    /// Overrides authentication with a custom refresh-capable provider.
    pub fn with_authentication_provider<P: AuthenticationProvider>(self, provider: P) -> Self {
        self.with_authentication(Authentication::new(provider))
    }

    /// Enables retries and stream/attempt timeouts after constructing the adapter.
    pub fn with_resilience(mut self, resilience: ResilienceConfig) -> Self {
        Arc::make_mut(&mut self.config).resilience = Some(resilience);
        self
    }
}

impl ModelAdapter for OpenAIResponsesAdapter {
    type Session = OpenAIResponsesSession;

    async fn start_session(&self, config: SessionConfig) -> Result<Self::Session, LoopError> {
        Ok(OpenAIResponsesSession {
            client: self.client.clone(),
            config: self.config.clone(),
            websocket_client: self.websocket_client.clone(),
            session: config,
            retry_observer: None,
            websocket: Arc::new(Mutex::new(websocket::Session::default())),
            turn_state: Arc::new(Mutex::new(None)),
            turn_scope: None,
            wire_cache: ResponsesWireCache::default(),
        })
    }

    fn provider_name(&self) -> Option<&str> {
        Some("openai")
    }
}

/// Active Responses session.
pub struct OpenAIResponsesSession {
    client: Http,
    config: Arc<OpenAIResponsesConfig>,
    websocket_client: Arc<Mutex<Option<websocket::CachedUpgradeClient>>>,
    session: SessionConfig,
    retry_observer: Option<Arc<dyn RetryObserver>>,
    websocket: Arc<Mutex<websocket::Session>>,
    turn_state: Arc<Mutex<Option<HeaderValue>>>,
    turn_scope: Option<(Option<String>, agentkit_core::TurnId)>,
    wire_cache: ResponsesWireCache,
}

impl ModelSession for OpenAIResponsesSession {
    type Turn = OpenAIResponsesTurn;

    fn set_retry_observer(&mut self, observer: Option<Arc<dyn RetryObserver>>) {
        self.retry_observer = observer;
    }

    async fn begin_turn(
        &mut self,
        request: TurnRequest,
        cancellation: Option<&TurnCancellation>,
    ) -> Result<Self::Turn, LoopError> {
        let websocket = if self.config.transport != OpenAIResponsesTransport::Http {
            Some(websocket::Lease::checkout(self.websocket.clone())?)
        } else {
            None
        };
        let mut tracker = RetryTracker::new(self.config.profile, self.retry_observer.clone());
        let prepared = async {
            if cancelled(cancellation) {
                return Err(LoopError::Cancelled);
            }
            // One logical deadline starts before encoding and initial authentication.
            let deadline = self
                .config
                .resilience
                .as_ref()
                .filter(|config| !config.is_unbounded())
                .map(|config| LogicalDeadline {
                    started_at: tracker.started_at,
                    budget: config.retry_budget,
                });
            deadline_remaining(deadline.as_ref()).map_err(http_loop_error)?;
            let auth = cancellable(
                run_bounded_http(
                    self.config.authentication.authenticate(None),
                    Some(self.config.setup_timeout()),
                    deadline.as_ref(),
                    "OpenAI authentication",
                ),
                cancellation,
            )
            .await?
            .map_err(|error| match error {
                HttpError::Timeout {
                    operation: "logical request retry budget",
                    ..
                } => http_loop_error(error),
                _ => local_error(ProviderFailureReason::Authentication),
            })?;
            // Encode and serialize once. Every status, transport, and stream retry reuses these exact bytes.
            let body = agentkit_http::Bytes::from_owner(
                encode_request_bound_bytes_cached(
                    &self.config,
                    &request,
                    auth.binding(),
                    &mut self.wire_cache,
                )
                .map_err(|_| local_error(ProviderFailureReason::InvalidRequest))?,
            );
            let idempotency_key = stable_idempotency_key(
                &self.session.session_id.to_string(),
                &request.turn_id.to_string(),
                &body,
            );
            let supersession_enabled = self
                .session
                .consumer_capabilities
                .response_attempt_supersession;
            Ok((body, idempotency_key, auth, deadline, supersession_enabled))
        }
        .await;
        let (body, idempotency_key, auth, deadline, supersession_enabled) =
            prepared.map_err(|error| tracker.finish(error))?;
        // x-codex-turn-state is scoped to one logical turn (every request from
        // its input through its tool rounds) and one account. The turn ID, not
        // a transcript position, identifies it: compaction can move or reuse
        // positions.
        let scope = (auth.binding().map(str::to_owned), request.turn_id.clone());
        if self.turn_scope.as_ref() != Some(&scope) {
            self.turn_scope = Some(scope);
            *self
                .turn_state
                .lock()
                .map_err(|_| tracker.finish(local_error(ProviderFailureReason::Protocol)))? = None;
        }
        OpenAIResponsesTurn::open(
            ResponsesRequestContext {
                client: self.client.clone(),
                config: self.config.clone(),
                websocket_client: self.websocket_client.clone(),
                body,
                idempotency_key,
                session_id: request.session_id.to_string(),
                prompt_cache_key: request
                    .cache
                    .as_ref()
                    .filter(|cache| !matches!(cache.mode, PromptCacheMode::Disabled))
                    .and_then(|cache| cache.key.clone()),
                turn_state: self.turn_state.clone(),
                auth,
                deadline,
                retries: 0,
                refreshed: false,
                wire_bytes: 0,
                tracker,
                websocket,
                websocket_sent: false,
            },
            supersession_enabled,
            cancellation,
        )
        .await
    }

    fn model_name(&self) -> Option<&str> {
        Some(&self.config.model)
    }

    fn provider_name(&self) -> Option<&str> {
        Some("openai")
    }
}

/// Live-streaming Responses turn.
pub struct OpenAIResponsesTurn {
    context: ResponsesRequestContext,
    attempt: Option<LiveAttempt>,
    hedge: Option<Hedge>,
    /// One copy per turn: a retry of a copied request is not copied again.
    hedged: bool,
    supersession_enabled: bool,
    attempt_output_emitted: bool,
    unclassified_retries: usize,
    pending_reopen: bool,
    pending_delay: Duration,
    pending_refresh: bool,
    interrupted_operation: Option<ProviderFailureReason>,
    finished: bool,
}

impl ModelTurn for OpenAIResponsesTurn {
    fn on_cancelled(&mut self) {
        if !self.finished {
            self.finished = true;
            self.attempt = None;
            self.hedge = None;
            self.context.websocket = None;
            let _ = self.context.tracker.finish(LoopError::Cancelled);
        }
    }

    async fn next_event(
        &mut self,
        cancellation: Option<&TurnCancellation>,
    ) -> Result<Option<ModelTurnEvent>, LoopError> {
        if self.finished {
            return Ok(None);
        }
        match self.next_event_inner(cancellation).await {
            Ok(event) => {
                if matches!(event, Some(ModelTurnEvent::Finished(_))) {
                    self.context.tracker.succeed();
                    if let Some(mut lease) = self.context.websocket.take()
                        && let Some(attempt) = self.attempt.take()
                        && let LiveBody::WebSocket(connection) = attempt.body
                    {
                        lease.complete(connection, attempt.decoder.state.response_id.as_deref());
                    }
                }
                Ok(event)
            }
            Err(error) => {
                self.finished = true;
                self.attempt = None;
                self.hedge = None;
                self.context.websocket = None;
                Err(self.context.tracker.finish(error))
            }
        }
    }

    fn drain_ready(&mut self, out: &mut VecDeque<ModelTurnEvent>) {
        // Keep deadline-bound turns on `next_event` so both logical and
        // per-attempt deadlines are checked between every buffered event.
        if self.finished
            || self.pending_reopen
            || self.interrupted_operation.is_some()
            || self.context.deadline.is_some()
        {
            return;
        }
        let Some(attempt) = self.attempt.as_mut() else {
            return;
        };
        if attempt.deadline.is_some() {
            return;
        }
        while let Some(front) = attempt.decoder.peek_event() {
            if matches!(
                front,
                ModelTurnEvent::Finished(_) | ModelTurnEvent::ResponseAttemptSuperseded
            ) {
                break;
            }
            if let Some(event) = attempt.pop_event() {
                self.attempt_output_emitted = true;
                out.push_back(event);
            }
        }
    }
}

impl OpenAIResponsesTurn {
    /// Carry the private stream retry allowance across a caller-managed replay,
    /// along with whether the request was already copied by
    /// [`OpenAIResponsesConfig::with_hedge_delay`].
    /// Call on the replacement before polling its first event, only when replaying
    /// the same logical request. Unrelated turns start with a fresh allowance.
    pub fn inherit_unclassified_retries(&mut self, previous: &Self) {
        self.unclassified_retries = self.unclassified_retries.max(previous.unclassified_retries);
        self.hedged |= previous.hedged;
    }

    async fn open(
        context: ResponsesRequestContext,
        supersession_enabled: bool,
        cancellation: Option<&TurnCancellation>,
    ) -> Result<Self, LoopError> {
        let mut turn = Self {
            context,
            attempt: None,
            hedge: None,
            hedged: false,
            supersession_enabled,
            attempt_output_emitted: false,
            unclassified_retries: 0,
            pending_reopen: true,
            pending_delay: Duration::ZERO,
            pending_refresh: false,
            interrupted_operation: None,
            finished: false,
        };
        if let Err(error) = turn.reopen(cancellation).await {
            return Err(turn.context.tracker.finish(error));
        }
        Ok(turn)
    }

    fn advance_hedge(&mut self, step: HedgeStep) -> Result<(), LoopError> {
        self.hedge = self
            .hedge
            .take()
            .and_then(|hedge| hedge.apply(step, &mut self.context));
        if self.hedge.as_ref().is_some_and(Hedge::has_advanced) {
            self.promote_hedge()?;
        }
        Ok(())
    }

    /// Lets an open copy take over from a failed original, in place of a retry.
    /// A failure that must not be retried ends the turn with or without a copy.
    async fn hand_over(
        &mut self,
        failure: &AttemptFailure,
        cancellation: Option<&TurnCancellation>,
    ) -> Result<bool, LoopError> {
        if self.hedge.is_none() {
            return Ok(false);
        }
        let max_retries = self
            .context
            .config
            .resilience
            .as_ref()
            .map_or(0, |config| config.max_retries);
        // The copy carries the same credentials, so it cannot replace a rejected one.
        let rejected = failure
            .error
            .provider_failure()
            .is_some_and(|provider| rejects_credential(provider.upstream));
        if rejected
            || !failure.retryable
            || matches!(*failure.error, LoopError::Cancelled)
            || self.context.retries >= max_retries
            || deadline_remaining(self.context.deadline.as_ref()).is_err()
        {
            self.hedge = None;
            return Ok(false);
        }
        if let Some(hedge) = self.hedge.as_mut().filter(|hedge| hedge.is_opening()) {
            // As in `reopen`: a poll dropped here cannot resume the failed original.
            self.interrupted_operation = Some(ProviderFailureReason::ReplayUnsafe);
            let step = cancellable(hedge.step(&self.context.config), cancellation).await?;
            self.interrupted_operation = None;
            self.advance_hedge(step)?;
        }
        // Both can run out before a poll. Spend the retry on a fresh request then.
        if self
            .hedge
            .as_mut()
            .is_none_or(|hedge| hedge.is_expired(&self.context.config))
        {
            self.hedge = None;
            return Ok(false);
        }
        self.context
            .tracker
            .scheduled(&failure.error, Duration::ZERO);
        // Observers may request cancellation without re-entering this turn.
        if cancelled(cancellation) {
            return Err(LoopError::Cancelled);
        }
        self.context.retries += 1;
        self.promote_hedge()?;
        Ok(true)
    }

    fn promote_hedge(&mut self) -> Result<(), LoopError> {
        if let Some(hedge) = self.hedge.take() {
            self.attempt = Some(hedge.promote(&mut self.context)?);
        }
        Ok(())
    }

    async fn reopen(&mut self, cancellation: Option<&TurnCancellation>) -> Result<(), LoopError> {
        // Dropping a pending next_event future can interrupt a send without
        // dropping the owned turn. Do not replay that ambiguous attempt on repoll.
        if self.context.websocket_sent {
            return Err(local_error(ProviderFailureReason::ReplayUnsafe));
        }
        if !self.pending_delay.is_zero() {
            let delay = self.pending_delay;
            cancellable(
                run_bounded_http(
                    async {
                        sleep(delay).await;
                        Ok(())
                    },
                    None,
                    self.context.deadline.as_ref(),
                    "retry backoff",
                ),
                cancellation,
            )
            .await?
            .map_err(http_loop_error)?;
            self.pending_delay = Duration::ZERO;
            self.context.tracker.completed_wait(delay);
        }
        // Renew a repeatedly rejected grant after backoff, as HTTP opens do.
        if self.pending_refresh {
            self.interrupted_operation = Some(ProviderFailureReason::Authentication);
            refresh_authentication(&mut self.context, cancellation).await?;
            self.pending_refresh = false;
            self.interrupted_operation = None;
        }
        // An owned turn can outlive a dropped next_event future. Conservatively
        // terminate an interrupted WS opening operation on repoll: it may have
        // suspended in authentication, backoff, or a partially delivered send.
        if self.context.websocket.is_some() {
            self.interrupted_operation = Some(ProviderFailureReason::ReplayUnsafe);
        }
        self.attempt = Some(open_live_attempt(&mut self.context, cancellation).await?);
        self.interrupted_operation = None;
        self.pending_reopen = false;
        Ok(())
    }

    async fn next_event_inner(
        &mut self,
        cancellation: Option<&TurnCancellation>,
    ) -> Result<Option<ModelTurnEvent>, LoopError> {
        loop {
            if let Some(reason) = self.interrupted_operation {
                return Err(local_error(reason));
            }
            if cancelled(cancellation) {
                return Err(LoopError::Cancelled);
            }
            // Buffered events and EOF must not bypass the logical request budget.
            deadline_remaining(self.context.deadline.as_ref()).map_err(http_loop_error)?;
            if self.pending_reopen {
                self.reopen(cancellation).await?;
            }
            let expired_attempt_timeout = self
                .attempt
                .as_ref()
                .and_then(|attempt| attempt.deadline.as_ref())
                .filter(|deadline| deadline.started_at.elapsed() >= deadline.budget)
                .map(|deadline| deadline.budget);
            if expired_attempt_timeout.is_none()
                && let Some(event) = self.attempt.as_mut().and_then(LiveAttempt::pop_event)
            {
                self.attempt_output_emitted = true;
                self.hedge = None;
                if matches!(event, ModelTurnEvent::Finished(_)) {
                    self.finished = true;
                }
                return Ok(Some(event));
            }
            if self.finished {
                return Ok(None);
            }

            let pending = if let Some(timeout) = expired_attempt_timeout {
                Err(attempt_timeout_failure(timeout))
            } else {
                self.attempt
                    .as_mut()
                    .expect("live attempt is open")
                    .decoder
                    .process_pending()
            };
            let result = if let Err(failure) = pending {
                Err(failure)
            } else if self
                .attempt
                .as_ref()
                .expect("live attempt is open")
                .decoder
                .peek_event()
                .is_some_and(|event| !matches!(event, ModelTurnEvent::Finished(_)))
            {
                continue;
            } else if self.attempt.as_ref().expect("live attempt is open").eof {
                let attempt = self.attempt.as_mut().expect("live attempt is open");
                let finished = attempt.decoder.finish_live();
                if finished.is_ok() {
                    attempt.closed = true;
                }
                finished
            } else {
                let remaining =
                    deadline_remaining(self.context.deadline.as_ref()).map_err(http_loop_error)?;
                let idle_timeout = self.context.config.idle_timeout();
                let attempt_remaining = self
                    .attempt
                    .as_ref()
                    .and_then(|attempt| attempt.deadline.as_ref())
                    .map(|deadline| {
                        deadline
                            .budget
                            .saturating_sub(deadline.started_at.elapsed())
                    });
                let stall_remaining = self
                    .attempt
                    .as_mut()
                    .expect("live attempt is open")
                    .stall_remaining(&self.context.config);
                let attempt = self.attempt.as_mut().expect("live attempt is open");
                let mut hedge_due = None;
                if hedge::original_advanced(attempt) {
                    self.hedge = None;
                } else if !self.hedged {
                    hedge_due = Hedge::due(&self.context, attempt);
                    if hedge_due.is_some_and(|due| due.is_zero()) {
                        hedge_due = None;
                        self.hedged = true;
                        self.hedge = Some(Hedge::open(&self.context)?);
                    }
                }
                // Hedging interrupts this read, and the caller may drop it. Once a copy is
                // open, neither may extend the idle window: only a frame starts a new one.
                let idle_from = attempt.idle_from.unwrap_or_else(Instant::now);
                if self.hedge.is_some() {
                    attempt.idle_from = Some(idle_from);
                }
                let idle_timeout =
                    idle_timeout.map(|limit| limit.saturating_sub(idle_from.elapsed()));
                let timeout = [idle_timeout, remaining, attempt_remaining, stall_remaining]
                    .into_iter()
                    .flatten()
                    .min();
                let chunk = if stall_remaining.is_some_and(|remaining| remaining.is_zero()) {
                    Ok(Err(HttpError::Timeout {
                        operation: "response progress",
                        timeout: Duration::ZERO,
                    }))
                } else {
                    let hedge = &mut self.hedge;
                    let side = async {
                        match (hedge, hedge_due) {
                            (Some(hedge), _) => Some(hedge.step(&self.context.config).await),
                            (None, Some(due)) => {
                                sleep(due).await;
                                None
                            }
                            (None, None) => std::future::pending().await,
                        }
                    };
                    let read = attempt.body.next_chunk(timeout, &mut attempt.idle_timer);
                    let raced = async {
                        futures_util::pin_mut!(read, side);
                        // Polled first, the original wins a tie.
                        match select(read, side).await {
                            Either::Left((chunk, _)) => Either::Left(chunk),
                            Either::Right((step, _)) => Either::Right(step),
                        }
                    };
                    match cancellable(raced, cancellation).await {
                        Err(error) => Err(error),
                        Ok(Either::Left(chunk)) => {
                            attempt.idle_from = None;
                            Ok(chunk)
                        }
                        Ok(Either::Right(step)) => {
                            attempt.idle_from = Some(idle_from);
                            if let Some(step) = step {
                                self.advance_hedge(step)?;
                            }
                            continue;
                        }
                    }
                };
                match chunk {
                    Err(error) => Err(nonretryable(error)),
                    Ok(Err(error)) => {
                        if self.context.deadline.as_ref().is_some_and(|deadline| {
                            deadline.started_at.elapsed() >= deadline.budget
                        }) {
                            Err(nonretryable(http_loop_error(HttpError::Timeout {
                                operation: "logical request retry budget",
                                timeout: self
                                    .context
                                    .deadline
                                    .as_ref()
                                    .expect("checked logical deadline")
                                    .budget,
                            })))
                        } else {
                            let attempt = self.attempt.as_mut().expect("live attempt is open");
                            if let Some(timeout) = attempt
                                .deadline
                                .as_ref()
                                .filter(|deadline| deadline.started_at.elapsed() >= deadline.budget)
                                .map(|deadline| deadline.budget)
                            {
                                Err(attempt_timeout_failure(timeout))
                            } else if attempt.decoder.state.terminal
                                && matches!(attempt.body, LiveBody::Http(_))
                            {
                                if !matches!(error, HttpError::Timeout { .. })
                                    || !attempt
                                        .stall_remaining(&self.context.config)
                                        .is_some_and(|left| left.is_zero())
                                {
                                    return Err(local_error(ProviderFailureReason::ReplayUnsafe));
                                }
                                // A terminal response may already have been billed. Never
                                // replay it just because the proxy kept the connection open.
                                attempt.finish_http_drain()?;
                                Ok(())
                            } else if attempt
                                .stall_remaining(&self.context.config)
                                .is_some_and(|remaining| remaining.is_zero())
                            {
                                Err(AttemptFailure {
                                    error: Box::new(local_error(
                                        ProviderFailureReason::IdleTimeout,
                                    )),
                                    retryable: true,
                                    local: false,
                                    headers: None,
                                })
                            } else {
                                Err(transport_failure(error))
                            }
                        }
                    }
                    Ok(Ok(Some(chunk))) => self
                        .attempt
                        .as_mut()
                        .expect("live attempt is open")
                        .receive(chunk, &mut self.context),
                    Ok(Ok(None)) => {
                        let attempt = self.attempt.as_mut().expect("live attempt is open");
                        attempt.eof = true;
                        attempt.truncated.finish().map_err(transport_failure)
                    }
                }
            };
            if let Err(mut failure) = result {
                let retry_all = self.context.retry_all();
                failure.apply_policy(retry_all);
                // Recovery at either layer must not repeat a completed POST,
                // including on truncation or an explicit attempt deadline.
                if failure.retryable
                    && self.attempt.as_ref().is_some_and(|attempt| {
                        attempt.decoder.state.completed && matches!(attempt.body, LiveBody::Http(_))
                    })
                {
                    return Err(local_error(ProviderFailureReason::ReplayUnsafe));
                }
                self.context.note_failure(&failure)?;
                let websocket = self
                    .attempt
                    .as_ref()
                    .is_some_and(|attempt| matches!(attempt.body, LiveBody::WebSocket(_)));
                // A sent WebSocket request has no idempotency guarantee. Recovery
                // must discard the socket and any continuation checkpoint; reused
                // sockets can deliver uncorrelated stale errors.
                let missing_previous = self.attempt.as_ref().is_some_and(|attempt| {
                    matches!(&attempt.body, LiveBody::WebSocket(connection)
                        if connection.missing_previous(&attempt.decoder))
                });
                let mut unclassified = false;
                // A precise missing-continuation rejection is recoverable by dropping
                // this socket and using the authoritative full request. The new socket
                // has no checkpoint, so this exception cannot repeat. It shares the
                // existing retry budget, observer and cancellation-safe reopen path.
                if missing_previous {
                    failure.retryable = true;
                } else if self
                    .attempt
                    .as_ref()
                    .is_some_and(|attempt| attempt.decoder.state.runaway)
                {
                    // Every sample is billed, so no policy may repeat this forever.
                    unclassified = true;
                } else if !retry_all
                    && let Some(provider) = failure.error.provider_failure()
                    && provider.reason == ProviderFailureReason::ResponseFailed
                {
                    unclassified = self.context.config.profile
                        == OpenAIResponsesProfile::ChatGptPrivate
                        && failure.retryable
                        && provider.upstream == ProviderClassification::default();
                    if self.context.config.unbounded() && !unclassified {
                        failure.retryable = transient_upstream(provider.upstream)
                            && (failure.retryable
                                || self.context.config.profile == OpenAIResponsesProfile::Public);
                    }
                }
                if self.hand_over(&failure, cancellation).await? {
                    continue;
                }
                // Retry transient failures on a fresh socket with the authoritative
                // full request, even when the error cannot be correlated. Correlation
                // is not an idempotency guarantee: require store:false and either
                // no visible output or explicit supersession support.
                let resendable = websocket
                    && (!self.attempt_output_emitted || self.supersession_enabled)
                    && self.context.config.request_policy.store == Some(false)
                    && failure.retryable;
                if websocket
                    && !resendable
                    && (self.attempt_output_emitted
                        || !self.attempt.as_ref().is_some_and(|attempt| {
                            missing_previous
                                || attempt.decoder.request_rejected
                                    && matches!(&attempt.body, LiveBody::WebSocket(connection)
                                            if connection.can_retry_rejection())
                        }))
                {
                    return Err(*failure.error);
                }
                if websocket {
                    self.context.websocket_sent = false;
                }
                let unauthorized = failure
                    .error
                    .provider_failure()
                    .is_some_and(|f| rejects_credential(f.upstream));
                // An uncorrelated 401 on a reused socket may be stale. Resend it
                // on a fresh socket before spending a credential refresh.
                let attributable =
                    self.attempt
                        .as_ref()
                        .is_some_and(|attempt| match &attempt.body {
                            LiveBody::Http(_) => true,
                            LiveBody::WebSocket(connection) => connection.can_retry_rejection(),
                        });
                let correlated = attributable
                    && self.attempt.as_ref().is_some_and(|attempt| {
                        matches!(attempt.body, LiveBody::WebSocket(_))
                            && attempt.decoder.request_rejected
                    });
                if correlated && unauthorized && !self.context.refreshed {
                    self.context
                        .tracker
                        .scheduled(&failure.error, Duration::ZERO);
                    // Commit a safe repoll state before discarding the attempt
                    // and awaiting a refresh that may itself be cancelled by Drop.
                    self.interrupted_operation = Some(ProviderFailureReason::Authentication);
                    self.attempt = None;
                    refresh_authentication(&mut self.context, cancellation).await?;
                    self.pending_reopen = true;
                    self.interrupted_operation = None;
                    continue;
                }
                if !failure.retryable
                    || self.context.retries
                        >= self
                            .context
                            .config
                            .resilience
                            .as_ref()
                            .map_or(0, |config| config.max_retries)
                {
                    return Err(stopped_attempt(&self.context, failure));
                }
                if self.attempt_output_emitted && !self.supersession_enabled {
                    return Err(local_error(ProviderFailureReason::ReplayUnsafe));
                }
                // Only charge replayable failures. Known transient errors neither
                // consume nor reset the private stream's finite allowance.
                if unclassified {
                    const MAX_UNCLASSIFIED_RETRIES: usize = 5;
                    if self.unclassified_retries >= MAX_UNCLASSIFIED_RETRIES {
                        return Err(local_error(ProviderFailureReason::RetryExhausted));
                    }
                    self.unclassified_retries += 1;
                }
                let delay = self
                    .context
                    .config
                    .resilience
                    .as_ref()
                    .expect("retry requires resilience")
                    .retry_delay(self.context.retries, failure.headers.as_ref());
                if let Some(attempt) = &self.attempt
                    && matches!(attempt.body, LiveBody::Http(_))
                {
                    let cause = match failure.error.provider_failure().map(|p| p.reason) {
                        Some(ProviderFailureReason::ResponseFailed) => RetryCause::ProviderFailure,
                        Some(ProviderFailureReason::IdleTimeout) => RetryCause::StreamIdle,
                        // EOF can be premature even without a Content-Length mismatch.
                        _ if attempt.eof => RetryCause::TruncatedStream,
                        _ => RetryCause::StreamInterrupted,
                    };
                    self.context.observe_retry(delay, cause);
                }
                self.context.tracker.scheduled(&failure.error, delay);
                // Observers may request cancellation without re-entering this turn.
                // Finalize now: the driver can drop the turn after this event.
                if cancelled(cancellation) {
                    return Err(LoopError::Cancelled);
                }
                self.context.retries += 1;
                self.attempt = None;
                self.pending_reopen = true;
                self.pending_delay = delay;
                self.pending_refresh = attributable && unauthorized;
                if self.attempt_output_emitted {
                    self.attempt_output_emitted = false;
                    return Ok(Some(ModelTurnEvent::ResponseAttemptSuperseded));
                }
            }
        }
    }
}

fn encode_request(
    config: &OpenAIResponsesConfig,
    request: &TurnRequest,
) -> Result<Value, OpenAIResponsesError> {
    if request
        .transcript
        .iter()
        .flat_map(|item| &item.parts)
        .any(part_has_continuation_metadata)
    {
        return Err(invalid_request(
            "OpenAIResponsesConfig::encode_request cannot encode authentication-bound continuation metadata; submit through OpenAIResponsesAdapter",
        ));
    }
    encode_request_bound(config, request, None)
}

fn part_has_continuation_metadata(part: &Part) -> bool {
    match part {
        Part::ToolCall(call) => call.metadata.contains_key(CONTINUATION_METADATA),
        Part::Reasoning(reasoning) => reasoning.metadata.contains_key(CONTINUATION_METADATA),
        Part::Media(media) => media.metadata.contains_key(CONTINUATION_METADATA),
        Part::Text(_)
        | Part::Structured(_)
        | Part::ToolResult(_)
        | Part::File(_)
        | Part::Custom(_) => false,
    }
}

struct BoundedCountingWriter {
    bytes: usize,
    limit: usize,
}

impl std::io::Write for BoundedCountingWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.bytes = self.bytes.saturating_add(buf.len());
        if self.bytes > self.limit {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "byte limit exceeded",
            ));
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn check_serialized_len_within(
    value: &Value,
    limit: usize,
    field: &str,
) -> Result<(), OpenAIResponsesError> {
    let mut counter = BoundedCountingWriter { bytes: 0, limit };
    match serde_json::to_writer(&mut counter, value) {
        Ok(()) => Ok(()),
        Err(_) if counter.bytes > limit => Err(invalid_request(format!(
            "Responses {field} exceeds {limit} bytes"
        ))),
        Err(err) => Err(OpenAIResponsesError::Serialize(err)),
    }
}

fn build_request_value(
    config: &OpenAIResponsesConfig,
    request: &TurnRequest,
    authentication_binding: Option<&str>,
) -> Result<Value, OpenAIResponsesError> {
    validate_limits(config.limits)?;
    if request.transcript.len() > config.limits.max_items
        || request.available_tools.len() > config.limits.max_items
    {
        return Err(OpenAIResponsesError::InvalidRequest(
            "too many transcript items or tools".into(),
        ));
    }
    let session_id = request.session_id.to_string();
    let mut input = Vec::new();
    for item in &request.transcript {
        let mut encoded = encode_item(config, &session_id, authentication_binding, item)?;
        if input.len().saturating_add(encoded.0.len()) > config.limits.max_items {
            return Err(invalid_request(
                "Responses transcript expands beyond the configured item limit",
            ));
        }
        input.extend(std::mem::take(&mut encoded.0));
    }
    let tools = request
        .available_tools
        .iter()
        .map(|tool| {
            validate_tool_name(&tool.name.0)?;
            validate_request_field(
                &tool.description,
                config.limits.max_text_bytes,
                "tool description",
            )?;
            check_serialized_len_within(
                &tool.input_schema,
                config.limits.max_text_bytes,
                "tool input schema",
            )?;
            Ok(json!({
                "type": "function",
                "name": tool.name.0,
                "description": tool.description,
                "parameters": tool.input_schema,
                "strict": false
            }))
        })
        .collect::<Result<Vec<_>, OpenAIResponsesError>>()?;
    let mut body = Map::new();
    body.insert("model".into(), Value::String(config.model.clone()));
    body.insert("input".into(), Value::Array(input));
    body.insert("tools".into(), Value::Array(tools));
    body.insert("tool_choice".into(), Value::String("auto".into()));
    body.insert("stream".into(), Value::Bool(true));
    if let Some(value) = config.request_policy.store {
        body.insert("store".into(), Value::Bool(value));
    }
    if config.request_policy.include_encrypted_reasoning {
        body.insert("include".into(), json!(["reasoning.encrypted_content"]));
    }
    if config.reasoning_effort.is_some() || config.request_policy.include_encrypted_reasoning {
        let mut reasoning = Map::new();
        reasoning.insert("summary".into(), Value::String("auto".into()));
        if let Some(effort) = &config.reasoning_effort {
            reasoning.insert("effort".into(), Value::String(effort.clone()));
        }
        body.insert("reasoning".into(), Value::Object(reasoning));
    }
    if let Some(value) = config.parallel_tool_calls {
        body.insert("parallel_tool_calls".into(), Value::Bool(value));
    }
    if config.request_policy.send_max_output_tokens
        && let Some(value) = config.max_output_tokens
    {
        body.insert("max_output_tokens".into(), Value::from(value));
    }
    apply_prompt_cache(&mut body, request, config.profile)?;
    Ok(Value::Object(body))
}

fn encode_request_bound(
    config: &OpenAIResponsesConfig,
    request: &TurnRequest,
    authentication_binding: Option<&str>,
) -> Result<Value, OpenAIResponsesError> {
    let mut value = build_request_value(config, request, authentication_binding)?;
    if let Err(err) = check_serialized_len_within(
        &value,
        config.limits.max_request_bytes,
        "serialized request",
    ) {
        zeroize_encrypted_content(&mut value);
        return Err(err);
    }
    Ok(value)
}

struct BoundedZeroizingWriter {
    buf: Zeroizing<Vec<u8>>,
    limit: usize,
    exceeded: bool,
}

impl std::io::Write for BoundedZeroizingWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        let next_len = self.buf.len().saturating_add(data.len());
        if next_len > self.limit {
            self.exceeded = true;
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "byte limit exceeded",
            ));
        }
        if next_len > self.buf.capacity() {
            // Allocate a fresh zeroizing buffer and replace the old one so
            // `Zeroizing::drop` wipes every byte of the previous backing
            // allocation before freeing it (avoiding raw `Vec` realloc).
            let new_cap = self
                .buf
                .capacity()
                .saturating_mul(2)
                .max(next_len)
                .min(self.limit);
            let mut grown = Zeroizing::new(Vec::with_capacity(new_cap));
            grown.extend_from_slice(&self.buf);
            let mut old = std::mem::replace(&mut self.buf, grown);
            old.zeroize();
            drop(old);
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
fn encode_request_bound_bytes(
    config: &OpenAIResponsesConfig,
    request: &TurnRequest,
    authentication_binding: Option<&str>,
) -> Result<Zeroizing<Vec<u8>>, OpenAIResponsesError> {
    let mut value = build_request_value(config, request, authentication_binding)?;
    let mut writer = BoundedZeroizingWriter {
        buf: Zeroizing::new(Vec::new()),
        limit: config.limits.max_request_bytes,
        exceeded: false,
    };
    let result = serde_json::to_writer(&mut writer, &value);
    zeroize_encrypted_content(&mut value);
    match result {
        Ok(()) => Ok(writer.buf),
        Err(_) if writer.exceeded => Err(invalid_request(format!(
            "Responses serialized request exceeds {} bytes",
            config.limits.max_request_bytes
        ))),
        Err(err) => Err(OpenAIResponsesError::Serialize(err)),
    }
}

const MAX_WIRE_CACHE_BYTES: usize = 16 * 1024 * 1024;
const MAX_WIRE_CACHED_ITEMS: usize = 8_192;
const WIRE_ENTRY_OVERHEAD_BYTES: usize = 128;

fn map_preserves_insertion_order() -> bool {
    static PRESERVES: OnceLock<bool> = OnceLock::new();
    *PRESERVES.get_or_init(|| {
        let mut map = Map::new();
        map.insert("b".into(), Value::Null);
        map.insert("a".into(), Value::Null);
        map.keys().next().map(String::as_str) == Some("b")
    })
}

trait LiveSliceToken: Send + Sync {
    fn matches(&self, addr: usize, len: usize) -> bool;
}

struct WeakSliceToken<T: Send + Sync + 'static> {
    weak: Weak<[T]>,
}

impl<T: Send + Sync + 'static> LiveSliceToken for WeakSliceToken<T> {
    fn matches(&self, addr: usize, len: usize) -> bool {
        self.weak.strong_count() > 0
            && (self.weak.as_ptr() as *const () as usize) == addr
            && self.weak.as_ptr().len() == len
    }
}

#[derive(Clone, PartialEq, Eq)]
struct ResponsesWireCacheScope {
    profile: OpenAIResponsesProfile,
    downgrade_system_to_developer: bool,
    max_text_bytes: usize,
    max_items: usize,
    authentication_binding: Option<String>,
}

#[derive(Clone)]
struct CachedResponsesItem {
    weak: Weak<Item>,
    /// Comma-joined JSON representations of the Responses `input` items
    /// emitted for this `Item` (empty if the item emits no input items).
    bytes: Arc<[u8]>,
    emitted_items: usize,
}

impl CachedResponsesItem {
    fn cost(&self) -> usize {
        WIRE_ENTRY_OVERHEAD_BYTES.saturating_add(self.bytes.len())
    }
}

#[derive(Clone)]
enum ResponsesPositionSlot {
    Cached(CachedResponsesItem),
    /// Transcript-aligned placeholder for intentionally uncached positions
    /// (sensitive continuation items, oversized items) so later turns keep
    /// append-only prefix matching without rebuilding `items_by_ptr`.
    Skipped(Weak<Item>),
}

impl ResponsesPositionSlot {
    fn weak(&self) -> &Weak<Item> {
        match self {
            Self::Cached(c) => &c.weak,
            Self::Skipped(w) => w,
        }
    }
}

#[derive(Clone)]
struct CachedResponsesTool {
    weak: Weak<dyn Any + Send + Sync>,
    bytes: Arc<[u8]>,
}

impl CachedResponsesTool {
    fn cost(&self) -> usize {
        WIRE_ENTRY_OVERHEAD_BYTES.saturating_add(self.bytes.len())
    }
}

struct CachedResponsesToolset {
    token: Box<dyn LiveSliceToken>,
    /// Complete JSON array bytes (`[...]`) for `available_tools`.
    bytes: Arc<[u8]>,
}

impl CachedResponsesToolset {
    fn cost(&self) -> usize {
        WIRE_ENTRY_OVERHEAD_BYTES.saturating_add(self.bytes.len())
    }
}

/// Session-scoped bounded cache of pre-encoded non-sensitive Responses wire
/// fragments keyed by live `Arc` identity (`Weak` + pointer equality).
///
/// Items carrying continuation metadata, encrypted reasoning (including nested
/// inside composite `ToolOutput::Parts`), persisted generated-image metadata,
/// or literal `encrypted_content` values are NEVER cached here and are always
/// encoded fresh into zeroizing buffers with immediate zeroization of temporary
/// DOM values.
struct ResponsesWireCache {
    max_bytes: usize,
    max_items: usize,
    scope: Option<ResponsesWireCacheScope>,
    positions: Vec<ResponsesPositionSlot>,
    items_by_ptr: HashMap<usize, usize>,
    items_bytes: usize,
    tools: HashMap<usize, CachedResponsesTool>,
    tools_bytes: usize,
    toolset: Option<CachedResponsesToolset>,
    #[cfg(test)]
    index_rebuilds: usize,
}

impl Default for ResponsesWireCache {
    fn default() -> Self {
        Self {
            max_bytes: MAX_WIRE_CACHE_BYTES,
            max_items: MAX_WIRE_CACHED_ITEMS,
            scope: None,
            positions: Vec::new(),
            items_by_ptr: HashMap::new(),
            items_bytes: 0,
            tools: HashMap::new(),
            tools_bytes: 0,
            toolset: None,
            #[cfg(test)]
            index_rebuilds: 0,
        }
    }
}

impl ResponsesWireCache {
    fn clear(&mut self) {
        self.scope = None;
        self.positions.clear();
        self.items_by_ptr.clear();
        self.items_bytes = 0;
        self.tools.clear();
        self.tools_bytes = 0;
        self.toolset = None;
    }

    #[cfg(test)]
    fn with_limits(max_bytes: usize, max_items: usize) -> Self {
        Self {
            max_bytes,
            max_items,
            ..Self::default()
        }
    }

    #[cfg(test)]
    fn cached_item_count(&self) -> usize {
        self.items_by_ptr.len()
    }

    #[cfg(test)]
    fn cached_position_count(&self) -> usize {
        self.positions.len()
    }
}

fn weak_item_matches(weak: &Weak<Item>, arc: &Arc<Item>) -> bool {
    std::ptr::eq(weak.as_ptr(), Arc::as_ptr(arc)) && weak.strong_count() > 0
}

fn weak_any_matches<T: Any + Send + Sync + 'static>(
    weak: &Weak<dyn Any + Send + Sync>,
    arc: &Arc<T>,
) -> bool {
    std::ptr::eq(weak.as_ptr() as *const (), Arc::as_ptr(arc) as *const ())
        && weak.strong_count() > 0
}

fn value_contains_sensitive_key(value: &Value) -> bool {
    match value {
        Value::Object(map) => map.iter().any(|(k, v)| {
            k == "encrypted_content"
                || k == CONTINUATION_METADATA
                || k == GENERATED_IMAGE_METADATA
                || value_contains_sensitive_key(v)
        }),
        Value::Array(items) => items.iter().any(value_contains_sensitive_key),
        _ => false,
    }
}

fn metadata_contains_sensitive_key(metadata: &MetadataMap) -> bool {
    metadata.iter().any(|(k, v)| {
        k == "encrypted_content"
            || k == CONTINUATION_METADATA
            || k == GENERATED_IMAGE_METADATA
            || value_contains_sensitive_key(v)
    })
}

fn part_is_cacheable(item_kind: ItemKind, part: &Part) -> bool {
    match part {
        Part::Reasoning(reasoning) => reasoning.metadata.is_empty(),
        Part::ToolCall(call) => {
            !metadata_contains_sensitive_key(&call.metadata)
                && !value_contains_sensitive_key(&call.input)
        }
        Part::Media(media) => {
            item_kind != ItemKind::Assistant && !metadata_contains_sensitive_key(&media.metadata)
        }
        Part::Structured(structured) => {
            !metadata_contains_sensitive_key(&structured.metadata)
                && !value_contains_sensitive_key(&structured.value)
        }
        Part::ToolResult(result) => {
            if metadata_contains_sensitive_key(&result.metadata) {
                return false;
            }
            match &result.output {
                ToolOutput::Parts(parts) => parts
                    .iter()
                    .all(|nested| part_is_cacheable(ItemKind::Tool, nested)),
                ToolOutput::Structured(value) => !value_contains_sensitive_key(value),
                ToolOutput::Files(files) => files
                    .iter()
                    .all(|file| !metadata_contains_sensitive_key(&file.metadata)),
                ToolOutput::Text(_) => true,
            }
        }
        Part::Custom(custom) => {
            !metadata_contains_sensitive_key(&custom.metadata)
                && custom
                    .value
                    .as_ref()
                    .is_none_or(|v| !value_contains_sensitive_key(v))
        }
        Part::Text(text) => !metadata_contains_sensitive_key(&text.metadata),
        Part::File(file) => !metadata_contains_sensitive_key(&file.metadata),
    }
}

/// Returns `true` only when encoding `item` cannot emit encrypted reasoning,
/// nested continuation state, or session/authentication-bound continuation metadata.
fn item_is_cacheable(item: &Item) -> bool {
    item.parts
        .iter()
        .all(|part| part_is_cacheable(item.kind, part))
}

fn zeroize_all_strings(value: &mut Value) {
    match value {
        Value::String(s) => s.zeroize(),
        Value::Array(items) => items.iter_mut().for_each(zeroize_all_strings),
        Value::Object(map) => {
            for (_, v) in map.iter_mut() {
                zeroize_all_strings(v);
            }
        }
        _ => {}
    }
}

struct ZeroizingValue(Value);

impl ZeroizingValue {
    fn take(&mut self) -> Value {
        std::mem::replace(&mut self.0, Value::Null)
    }
}

impl Drop for ZeroizingValue {
    fn drop(&mut self) {
        zeroize_all_strings(&mut self.0);
    }
}

struct ZeroizingValues(Vec<Value>);

impl Drop for ZeroizingValues {
    fn drop(&mut self) {
        for value in &mut self.0 {
            zeroize_all_strings(value);
        }
    }
}

/// Serializes `value` into an exact-sized `Zeroizing<String>` without intermediate
/// reallocations or unzeroed temporary copies, enforcing `max_text_bytes` before
/// allocating.
fn serialize_bounded_zeroizing_string<T: serde::Serialize + ?Sized>(
    value: &T,
    max_text_bytes: usize,
    field: &str,
) -> Result<Zeroizing<String>, OpenAIResponsesError> {
    let mut counter = BoundedCountingWriter {
        bytes: 0,
        limit: max_text_bytes,
    };
    match serde_json::to_writer(&mut counter, value) {
        Ok(()) => {}
        Err(_) if counter.bytes > max_text_bytes => {
            return Err(invalid_request(format!(
                "Responses {field} exceeds {max_text_bytes} bytes"
            )));
        }
        Err(err) => return Err(OpenAIResponsesError::Serialize(err)),
    }
    let mut writer = BoundedZeroizingWriter {
        buf: Zeroizing::new(Vec::with_capacity(counter.bytes)),
        limit: counter.bytes,
        exceeded: false,
    };
    serde_json::to_writer(&mut writer, value).map_err(OpenAIResponsesError::Serialize)?;
    let bytes = std::mem::take(&mut *writer.buf);
    let text = String::from_utf8(bytes).expect("serde_json always emits valid UTF-8");
    Ok(Zeroizing::new(text))
}

fn serialize_pretty_zeroizing_string<T: serde::Serialize + ?Sized>(
    value: &T,
    max_text_bytes: usize,
    field: &str,
) -> Result<Zeroizing<String>, OpenAIResponsesError> {
    let mut counter = BoundedCountingWriter {
        bytes: 0,
        limit: max_text_bytes,
    };
    match serde_json::to_writer_pretty(&mut counter, value) {
        Ok(()) => {}
        Err(_) if counter.bytes > max_text_bytes => {
            return Err(invalid_request(format!(
                "Responses {field} exceeds {max_text_bytes} bytes"
            )));
        }
        Err(err) => return Err(OpenAIResponsesError::Serialize(err)),
    }
    let mut writer = BoundedZeroizingWriter {
        buf: Zeroizing::new(Vec::with_capacity(counter.bytes)),
        limit: counter.bytes,
        exceeded: false,
    };
    serde_json::to_writer_pretty(&mut writer, value).map_err(OpenAIResponsesError::Serialize)?;
    let bytes = std::mem::take(&mut *writer.buf);
    let text = String::from_utf8(bytes).expect("serde_json always emits valid UTF-8");
    Ok(Zeroizing::new(text))
}

enum EncodedTool {
    Cached(Arc<[u8]>),
    Sensitive(usize),
}

enum EncodedTools {
    Empty,
    Shared(Arc<[u8]>),
    Owned(Vec<u8>),
    /// Contains at least one sensitive tool schema; streamed directly into the
    /// final `BoundedZeroizingWriter` with no intermediate scratch buffer.
    Streamed {
        entries: Vec<EncodedTool>,
        len: usize,
    },
}

impl EncodedTools {
    fn len_est(&self) -> usize {
        match self {
            Self::Empty => 2,
            Self::Shared(b) => b.len(),
            Self::Owned(b) => b.len(),
            Self::Streamed { len, .. } => *len,
        }
    }
}

struct BoundedPlainWriter {
    buf: Vec<u8>,
    limit: usize,
    exceeded: bool,
}

impl std::io::Write for BoundedPlainWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if self.buf.len().saturating_add(data.len()) > self.limit {
            self.exceeded = true;
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "byte limit exceeded",
            ));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn charge_responses_wire_budget(
    remaining: &mut usize,
    bytes: usize,
    max_req: usize,
) -> Result<(), OpenAIResponsesError> {
    match remaining.checked_sub(bytes) {
        Some(next) => {
            *remaining = next;
            Ok(())
        }
        None => Err(invalid_request(format!(
            "Responses serialized request exceeds {max_req} bytes"
        ))),
    }
}

struct ResponsesToolWire<'a> {
    name: &'a str,
    description: &'a str,
    parameters: &'a Value,
}

impl serde::Serialize for ResponsesToolWire<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(5))?;
        if map_preserves_insertion_order() {
            map.serialize_entry("type", "function")?;
            map.serialize_entry("name", self.name)?;
            map.serialize_entry("description", self.description)?;
            map.serialize_entry("parameters", self.parameters)?;
            map.serialize_entry("strict", &false)?;
        } else {
            map.serialize_entry("description", self.description)?;
            map.serialize_entry("name", self.name)?;
            map.serialize_entry("parameters", self.parameters)?;
            map.serialize_entry("strict", &false)?;
            map.serialize_entry("type", "function")?;
        }
        map.end()
    }
}

fn write_zeroizing_raw(
    writer: &mut BoundedZeroizingWriter,
    data: &[u8],
    max_request_bytes: usize,
) -> Result<(), OpenAIResponsesError> {
    match writer.write_all(data) {
        Ok(()) => Ok(()),
        Err(_) if writer.exceeded => Err(invalid_request(format!(
            "Responses serialized request exceeds {max_request_bytes} bytes"
        ))),
        Err(err) => Err(OpenAIResponsesError::Serialize(serde_json::Error::io(err))),
    }
}

fn write_zeroizing_key(
    writer: &mut BoundedZeroizingWriter,
    first: &mut bool,
    key: &str,
    max_request_bytes: usize,
) -> Result<(), OpenAIResponsesError> {
    if !*first {
        write_zeroizing_raw(writer, b",", max_request_bytes)?;
    }
    *first = false;
    write_zeroizing_raw(writer, b"\"", max_request_bytes)?;
    write_zeroizing_raw(writer, key.as_bytes(), max_request_bytes)?;
    write_zeroizing_raw(writer, b"\":", max_request_bytes)
}

fn write_zeroizing_entry<V: serde::Serialize + ?Sized>(
    writer: &mut BoundedZeroizingWriter,
    first: &mut bool,
    key: &str,
    value: &V,
    max_request_bytes: usize,
) -> Result<(), OpenAIResponsesError> {
    write_zeroizing_key(writer, first, key, max_request_bytes)?;
    match serde_json::to_writer(&mut *writer, value) {
        Ok(()) => Ok(()),
        Err(_) if writer.exceeded => Err(invalid_request(format!(
            "Responses serialized request exceeds {max_request_bytes} bytes"
        ))),
        Err(err) => Err(OpenAIResponsesError::Serialize(err)),
    }
}

fn encode_request_bound_bytes_cached(
    config: &OpenAIResponsesConfig,
    request: &TurnRequest,
    authentication_binding: Option<&str>,
    cache: &mut ResponsesWireCache,
) -> Result<Zeroizing<Vec<u8>>, OpenAIResponsesError> {
    validate_limits(config.limits)?;
    if request.transcript.len() > config.limits.max_items
        || request.available_tools.len() > config.limits.max_items
    {
        return Err(OpenAIResponsesError::InvalidRequest(
            "too many transcript items or tools".into(),
        ));
    }

    let scope = ResponsesWireCacheScope {
        profile: config.profile,
        downgrade_system_to_developer: config.request_policy.downgrade_system_to_developer,
        max_text_bytes: config.limits.max_text_bytes,
        max_items: config.limits.max_items,
        authentication_binding: authentication_binding.map(str::to_owned),
    };
    if cache.scope.as_ref() != Some(&scope) {
        cache.clear();
    }

    // Validate prompt cache settings up front so errors match `build_request_value`.
    let mut prompt_cache_retention: Option<&'static str> = None;
    let mut prompt_cache_key: Option<&str> = None;
    if let Some(cache_req) = &request.cache
        && !matches!(cache_req.mode, PromptCacheMode::Disabled)
    {
        if matches!(cache_req.strategy, PromptCacheStrategy::Explicit { .. })
            && matches!(cache_req.mode, PromptCacheMode::Required)
        {
            return Err(invalid_request(
                "Responses does not support required explicit cache breakpoints",
            ));
        }
        if let Some(retention) = cache_req.retention
            && config.profile == OpenAIResponsesProfile::Public
        {
            prompt_cache_retention = Some(crate::prompt_cache_retention_value(retention));
        }
        if let Some(key) = &cache_req.key {
            if key.is_empty() || key.len() > MAX_CACHE_KEY_BYTES || !key.is_ascii() {
                return Err(invalid_request(
                    "Responses prompt cache key is outside canonical bounds",
                ));
            }
            prompt_cache_key = Some(key.as_str());
        }
    }

    let max_req = config.limits.max_request_bytes;
    let mut remaining_wire_budget = max_req;

    enum InputFragment {
        CachedSlot(usize),
        FreshCached(usize),
        /// Sensitive encoded values streamed directly into the final
        /// `BoundedZeroizingWriter` with no intermediate scratch byte buffer.
        FreshSensitive(ZeroizingValues),
    }

    // Match unchanged transcript-aligned prefix across both Cached and Skipped
    // slots (so continuation-bearing or oversized items do not force index
    // rebuilds on subsequent append-only turns).
    let mut prefix_len = 0usize;
    let max_prefix = cache.positions.len().min(request.transcript.len());
    while prefix_len < max_prefix
        && weak_item_matches(
            cache.positions[prefix_len].weak(),
            &request.transcript[prefix_len],
        )
    {
        prefix_len += 1;
    }
    let append_only = prefix_len == cache.positions.len();

    let mut fresh_cached: Vec<Option<CachedResponsesItem>> = vec![None; request.transcript.len()];
    let mut fresh_by_ptr: HashMap<usize, usize> = HashMap::new();
    let mut resolved_slot: Vec<Option<usize>> = vec![None; request.transcript.len()];
    let mut input_fragments: Vec<InputFragment> = Vec::with_capacity(request.transcript.len());
    let mut total_input_items = 0usize;
    let mut input_bytes_est = 0usize;
    let mut session_id_owned: Option<String> = None;

    for (tx_idx, item) in request.transcript.iter().enumerate() {
        // Fast path for matched prefix slot.
        if tx_idx < prefix_len
            && let ResponsesPositionSlot::Cached(entry) = &cache.positions[tx_idx]
        {
            total_input_items = total_input_items.saturating_add(entry.emitted_items);
            if total_input_items > config.limits.max_items {
                return Err(invalid_request(
                    "Responses transcript expands beyond the configured item limit",
                ));
            }
            if !entry.bytes.is_empty() {
                let extra = usize::from(!input_fragments.is_empty());
                charge_responses_wire_budget(
                    &mut remaining_wire_budget,
                    entry.bytes.len().saturating_add(extra),
                    max_req,
                )?;
                input_bytes_est = input_bytes_est.saturating_add(entry.bytes.len() + 1);
                input_fragments.push(InputFragment::CachedSlot(tx_idx));
            }
            resolved_slot[tx_idx] = Some(tx_idx);
            continue;
        }

        if !item_is_cacheable(item) {
            let sid = session_id_owned.get_or_insert_with(|| request.session_id.to_string());
            let encoded = encode_item(config, sid, authentication_binding, item)?;
            total_input_items = total_input_items.saturating_add(encoded.0.len());
            if total_input_items > config.limits.max_items {
                return Err(invalid_request(
                    "Responses transcript expands beyond the configured item limit",
                ));
            }
            if !encoded.0.is_empty() {
                let extra = usize::from(!input_fragments.is_empty());
                charge_responses_wire_budget(&mut remaining_wire_budget, extra, max_req)?;
                let mut counter = BoundedCountingWriter {
                    bytes: 0,
                    limit: remaining_wire_budget,
                };
                for (i, val) in encoded.0.iter().enumerate() {
                    if i > 0 && counter.write_all(b",").is_err() {
                        return Err(invalid_request(format!(
                            "Responses serialized request exceeds {max_req} bytes"
                        )));
                    }
                    match serde_json::to_writer(&mut counter, val) {
                        Ok(()) => {}
                        Err(_) if counter.bytes > counter.limit => {
                            return Err(invalid_request(format!(
                                "Responses serialized request exceeds {max_req} bytes"
                            )));
                        }
                        Err(err) => return Err(OpenAIResponsesError::Serialize(err)),
                    }
                }
                remaining_wire_budget = remaining_wire_budget.saturating_sub(counter.bytes);
                input_bytes_est = input_bytes_est.saturating_add(counter.bytes + 1);
                input_fragments.push(InputFragment::FreshSensitive(encoded));
            }
            continue;
        }

        let key = Arc::as_ptr(item) as usize;
        if let Some(&slot_idx) = cache.items_by_ptr.get(&key)
            && let ResponsesPositionSlot::Cached(entry) = &cache.positions[slot_idx]
            && weak_item_matches(&entry.weak, item)
        {
            total_input_items = total_input_items.saturating_add(entry.emitted_items);
            if total_input_items > config.limits.max_items {
                return Err(invalid_request(
                    "Responses transcript expands beyond the configured item limit",
                ));
            }
            if !entry.bytes.is_empty() {
                let extra = usize::from(!input_fragments.is_empty());
                charge_responses_wire_budget(
                    &mut remaining_wire_budget,
                    entry.bytes.len().saturating_add(extra),
                    max_req,
                )?;
                input_bytes_est = input_bytes_est.saturating_add(entry.bytes.len() + 1);
                input_fragments.push(InputFragment::CachedSlot(slot_idx));
            }
            resolved_slot[tx_idx] = Some(slot_idx);
            continue;
        }
        if let Some(&prev_tx) = fresh_by_ptr.get(&key)
            && let Some(entry) = &fresh_cached[prev_tx]
            && weak_item_matches(&entry.weak, item)
        {
            total_input_items = total_input_items.saturating_add(entry.emitted_items);
            if total_input_items > config.limits.max_items {
                return Err(invalid_request(
                    "Responses transcript expands beyond the configured item limit",
                ));
            }
            if !entry.bytes.is_empty() {
                let extra = usize::from(!input_fragments.is_empty());
                charge_responses_wire_budget(
                    &mut remaining_wire_budget,
                    entry.bytes.len().saturating_add(extra),
                    max_req,
                )?;
                input_bytes_est = input_bytes_est.saturating_add(entry.bytes.len() + 1);
                input_fragments.push(InputFragment::FreshCached(prev_tx));
            }
            fresh_cached[tx_idx] = Some(entry.clone());
            continue;
        }

        let sid = session_id_owned.get_or_insert_with(|| request.session_id.to_string());
        let encoded = encode_item(config, sid, authentication_binding, item)?;
        let emitted_items = encoded.0.len();
        total_input_items = total_input_items.saturating_add(emitted_items);
        if total_input_items > config.limits.max_items {
            return Err(invalid_request(
                "Responses transcript expands beyond the configured item limit",
            ));
        }

        let extra = usize::from(!encoded.0.is_empty() && !input_fragments.is_empty());
        charge_responses_wire_budget(&mut remaining_wire_budget, extra, max_req)?;
        let mut p_writer = BoundedPlainWriter {
            buf: Vec::new(),
            limit: remaining_wire_budget,
            exceeded: false,
        };
        for (i, val) in encoded.0.iter().enumerate() {
            if i > 0 {
                if p_writer.write_all(b",").is_err() {
                    return Err(invalid_request(format!(
                        "Responses serialized request exceeds {max_req} bytes"
                    )));
                }
            }
            match serde_json::to_writer(&mut p_writer, val) {
                Ok(()) => {}
                Err(_) if p_writer.exceeded => {
                    return Err(invalid_request(format!(
                        "Responses serialized request exceeds {max_req} bytes"
                    )));
                }
                Err(err) => return Err(OpenAIResponsesError::Serialize(err)),
            }
        }
        remaining_wire_budget = remaining_wire_budget.saturating_sub(p_writer.buf.len());
        let entry_len = p_writer.buf.len();
        fresh_cached[tx_idx] = Some(CachedResponsesItem {
            weak: Arc::downgrade(item),
            bytes: Arc::from(p_writer.buf),
            emitted_items,
        });
        fresh_by_ptr.insert(key, tx_idx);
        if entry_len > 0 {
            input_bytes_est = input_bytes_est.saturating_add(entry_len + 1);
            input_fragments.push(InputFragment::FreshCached(tx_idx));
        }
    }

    // Compute exact deduplicated item admission plan BEFORE tool budgeting.
    let (admitted_positions, admitted_by_ptr, admitted_items_bytes) = if append_only {
        let mut extra_slots: Vec<(Option<usize>, ResponsesPositionSlot)> = Vec::new();
        let mut bytes = cache.items_bytes;
        let mut count = cache.positions.len();
        let mut seen_new: HashSet<usize> = HashSet::new();

        for (tx_idx, item) in request.transcript.iter().enumerate().skip(prefix_len) {
            if count >= cache.max_items {
                break;
            }
            let key = Arc::as_ptr(item) as usize;
            let candidate = if let Some(slot_idx) = resolved_slot[tx_idx] {
                match &cache.positions[slot_idx] {
                    ResponsesPositionSlot::Cached(c) => Some(c.clone()),
                    ResponsesPositionSlot::Skipped(_) => None,
                }
            } else {
                fresh_cached[tx_idx].clone()
            };

            let (insert_key, slot) = if let Some(entry) = candidate {
                let already_indexed =
                    cache.items_by_ptr.contains_key(&key) || seen_new.contains(&key);
                let cost = if already_indexed {
                    WIRE_ENTRY_OVERHEAD_BYTES
                } else {
                    entry.cost()
                };
                if bytes.saturating_add(cost) <= cache.max_bytes {
                    bytes = bytes.saturating_add(cost);
                    if !already_indexed {
                        seen_new.insert(key);
                        (Some(key), ResponsesPositionSlot::Cached(entry))
                    } else {
                        (None, ResponsesPositionSlot::Cached(entry))
                    }
                } else if bytes.saturating_add(WIRE_ENTRY_OVERHEAD_BYTES) <= cache.max_bytes {
                    bytes = bytes.saturating_add(WIRE_ENTRY_OVERHEAD_BYTES);
                    (None, ResponsesPositionSlot::Skipped(Arc::downgrade(item)))
                } else {
                    break;
                }
            } else if bytes.saturating_add(WIRE_ENTRY_OVERHEAD_BYTES) <= cache.max_bytes {
                bytes = bytes.saturating_add(WIRE_ENTRY_OVERHEAD_BYTES);
                (None, ResponsesPositionSlot::Skipped(Arc::downgrade(item)))
            } else {
                break;
            };
            count += 1;
            extra_slots.push((insert_key, slot));
        }
        (Some(extra_slots), None, bytes)
    } else {
        let mut next_positions = Vec::new();
        let mut next_by_ptr = HashMap::new();
        let mut bytes = 0usize;

        for (tx_idx, item) in request.transcript.iter().enumerate() {
            if next_positions.len() >= cache.max_items {
                break;
            }
            let key = Arc::as_ptr(item) as usize;
            let candidate = if let Some(slot_idx) = resolved_slot[tx_idx] {
                match &cache.positions[slot_idx] {
                    ResponsesPositionSlot::Cached(c) => Some(c.clone()),
                    ResponsesPositionSlot::Skipped(_) => None,
                }
            } else {
                fresh_cached[tx_idx].clone()
            };

            if let Some(entry) = candidate {
                let already_indexed = next_by_ptr.contains_key(&key);
                let cost = if already_indexed {
                    WIRE_ENTRY_OVERHEAD_BYTES
                } else {
                    entry.cost()
                };
                if bytes.saturating_add(cost) <= cache.max_bytes {
                    let slot_idx = next_positions.len();
                    bytes = bytes.saturating_add(cost);
                    next_positions.push(ResponsesPositionSlot::Cached(entry));
                    if !already_indexed {
                        next_by_ptr.insert(key, slot_idx);
                    }
                } else if bytes.saturating_add(WIRE_ENTRY_OVERHEAD_BYTES) <= cache.max_bytes {
                    bytes = bytes.saturating_add(WIRE_ENTRY_OVERHEAD_BYTES);
                    next_positions.push(ResponsesPositionSlot::Skipped(Arc::downgrade(item)));
                } else {
                    break;
                }
            } else if bytes.saturating_add(WIRE_ENTRY_OVERHEAD_BYTES) <= cache.max_bytes {
                bytes = bytes.saturating_add(WIRE_ENTRY_OVERHEAD_BYTES);
                next_positions.push(ResponsesPositionSlot::Skipped(Arc::downgrade(item)));
            } else {
                break;
            }
        }
        (None, Some((next_positions, next_by_ptr)), bytes)
    };

    // Resolve or encode tools (O(1) whole-toolset hit when unchanged; sensitive
    // schemas containing `encrypted_content` are excluded from both tool cache
    // tiers and serialized exclusively into zeroizing buffers).
    let has_tools = !request.available_tools.is_empty();
    let tools_addr = Arc::as_ptr(&request.available_tools) as *const () as usize;
    let tools_len = request.available_tools.len();
    let mut toolset_hit = false;
    let mut next_tools: HashMap<usize, CachedResponsesTool> = HashMap::new();
    let mut next_tools_bytes = 0usize;
    let mut next_toolset: Option<CachedResponsesToolset> = None;

    let encoded_tools_plan: EncodedTools = if !has_tools {
        charge_responses_wire_budget(&mut remaining_wire_budget, 2, max_req)?;
        EncodedTools::Empty
    } else if let Some(ts) = cache
        .toolset
        .as_ref()
        .filter(|ts| ts.token.matches(tools_addr, tools_len))
    {
        charge_responses_wire_budget(&mut remaining_wire_budget, ts.bytes.len(), max_req)?;
        toolset_hit = true;
        EncodedTools::Shared(Arc::clone(&ts.bytes))
    } else {
        charge_responses_wire_budget(&mut remaining_wire_budget, 2, max_req)?; // `[` + `]`
        let mut encoded_tools: Vec<EncodedTool> = Vec::with_capacity(tools_len);
        let mut total_len = 2usize;
        let mut any_sensitive_tool = false;

        for (idx, tool) in request.available_tools.iter().enumerate() {
            if idx > 0 {
                charge_responses_wire_budget(&mut remaining_wire_budget, 1, max_req)?;
                total_len = total_len.saturating_add(1);
            }
            let key = Arc::as_ptr(tool) as usize;
            if let Some(hit) = cache
                .tools
                .get(&key)
                .filter(|t| weak_any_matches(&t.weak, tool))
                .or_else(|| {
                    next_tools
                        .get(&key)
                        .filter(|t| weak_any_matches(&t.weak, tool))
                })
            {
                charge_responses_wire_budget(&mut remaining_wire_budget, hit.bytes.len(), max_req)?;
                let cloned = hit.clone();
                if !next_tools.contains_key(&key)
                    && admitted_items_bytes
                        .saturating_add(next_tools_bytes)
                        .saturating_add(cloned.cost())
                        <= cache.max_bytes
                {
                    next_tools_bytes = next_tools_bytes.saturating_add(cloned.cost());
                    next_tools.insert(key, cloned.clone());
                }
                total_len = total_len.saturating_add(cloned.bytes.len());
                encoded_tools.push(EncodedTool::Cached(cloned.bytes));
                continue;
            }

            validate_tool_name(&tool.name.0)?;
            validate_request_field(
                &tool.description,
                config.limits.max_text_bytes,
                "tool description",
            )?;
            check_serialized_len_within(
                &tool.input_schema,
                config.limits.max_text_bytes,
                "tool input schema",
            )?;
            let wire = ResponsesToolWire {
                name: tool.name.0.as_str(),
                description: tool.description.as_str(),
                parameters: &tool.input_schema,
            };

            if value_contains_sensitive_key(&tool.input_schema) {
                any_sensitive_tool = true;
                let mut counter = BoundedCountingWriter {
                    bytes: 0,
                    limit: remaining_wire_budget,
                };
                match serde_json::to_writer(&mut counter, &wire) {
                    Ok(()) => {}
                    Err(_) if counter.bytes > counter.limit => {
                        return Err(invalid_request(format!(
                            "Responses serialized request exceeds {max_req} bytes"
                        )));
                    }
                    Err(err) => return Err(OpenAIResponsesError::Serialize(err)),
                }
                remaining_wire_budget = remaining_wire_budget.saturating_sub(counter.bytes);
                total_len = total_len.saturating_add(counter.bytes);
                encoded_tools.push(EncodedTool::Sensitive(idx));
                continue;
            }

            let mut p_writer = BoundedPlainWriter {
                buf: Vec::new(),
                limit: remaining_wire_budget,
                exceeded: false,
            };
            match serde_json::to_writer(&mut p_writer, &wire) {
                Ok(()) => {}
                Err(_) if p_writer.exceeded => {
                    return Err(invalid_request(format!(
                        "Responses serialized request exceeds {max_req} bytes"
                    )));
                }
                Err(err) => return Err(OpenAIResponsesError::Serialize(err)),
            }
            remaining_wire_budget = remaining_wire_budget.saturating_sub(p_writer.buf.len());
            let weak = Arc::downgrade(tool) as Weak<dyn Any + Send + Sync>;
            let entry = CachedResponsesTool {
                weak,
                bytes: Arc::from(p_writer.buf),
            };
            if !next_tools.contains_key(&key)
                && admitted_items_bytes
                    .saturating_add(next_tools_bytes)
                    .saturating_add(entry.cost())
                    <= cache.max_bytes
            {
                next_tools_bytes = next_tools_bytes.saturating_add(entry.cost());
                next_tools.insert(key, entry.clone());
            }
            total_len = total_len.saturating_add(entry.bytes.len());
            encoded_tools.push(EncodedTool::Cached(entry.bytes));
        }

        if any_sensitive_tool {
            EncodedTools::Streamed {
                entries: encoded_tools,
                len: total_len,
            }
        } else {
            let mut array = Vec::with_capacity(total_len);
            array.push(b'[');
            for (i, tool) in encoded_tools.iter().enumerate() {
                if i > 0 {
                    array.push(b',');
                }
                match tool {
                    EncodedTool::Cached(b) => array.extend_from_slice(b),
                    EncodedTool::Sensitive(_) => unreachable!(),
                }
            }
            array.push(b']');

            let ts_cost = WIRE_ENTRY_OVERHEAD_BYTES.saturating_add(array.len());
            if admitted_items_bytes
                .saturating_add(next_tools_bytes)
                .saturating_add(ts_cost)
                <= cache.max_bytes
            {
                let shared: Arc<[u8]> = Arc::from(array);
                next_toolset = Some(CachedResponsesToolset {
                    token: Box::new(WeakSliceToken {
                        weak: Arc::downgrade(&request.available_tools),
                    }),
                    bytes: Arc::clone(&shared),
                });
                EncodedTools::Shared(shared)
            } else {
                EncodedTools::Owned(array)
            }
        }
    };

    let reasoning_obj =
        if config.reasoning_effort.is_some() || config.request_policy.include_encrypted_reasoning {
            let mut reasoning = Map::new();
            reasoning.insert("summary".into(), Value::String("auto".into()));
            if let Some(effort) = &config.reasoning_effort {
                reasoning.insert("effort".into(), Value::String(effort.clone()));
            }
            Some(Value::Object(reasoning))
        } else {
            None
        };
    let include_val = config
        .request_policy
        .include_encrypted_reasoning
        .then(|| json!(["reasoning.encrypted_content"]));
    let max_output_tokens = config
        .request_policy
        .send_max_output_tokens
        .then_some(config.max_output_tokens)
        .flatten();

    let initial_cap = input_bytes_est
        .saturating_add(encoded_tools_plan.len_est())
        .saturating_add(512)
        .min(max_req)
        .min(MAX_WIRE_CACHE_BYTES);

    let mut writer = BoundedZeroizingWriter {
        buf: Zeroizing::new(Vec::with_capacity(initial_cap)),
        limit: max_req,
        exceeded: false,
    };

    let write_input = |writer: &mut BoundedZeroizingWriter,
                       first: &mut bool|
     -> Result<(), OpenAIResponsesError> {
        write_zeroizing_key(writer, first, "input", max_req)?;
        write_zeroizing_raw(writer, b"[", max_req)?;
        let mut first_item = true;
        for frag in &input_fragments {
            if !first_item {
                write_zeroizing_raw(writer, b",", max_req)?;
            }
            first_item = false;
            match frag {
                InputFragment::CachedSlot(slot_idx) => match &cache.positions[*slot_idx] {
                    ResponsesPositionSlot::Cached(entry) => {
                        write_zeroizing_raw(writer, &entry.bytes, max_req)?;
                    }
                    ResponsesPositionSlot::Skipped(_) => unreachable!(),
                },
                InputFragment::FreshCached(tx_idx) => {
                    let entry = fresh_cached[*tx_idx].as_ref().expect("encoded above");
                    write_zeroizing_raw(writer, &entry.bytes, max_req)?;
                }
                InputFragment::FreshSensitive(values) => {
                    for (i, val) in values.0.iter().enumerate() {
                        if i > 0 {
                            write_zeroizing_raw(writer, b",", max_req)?;
                        }
                        match serde_json::to_writer(&mut *writer, val) {
                            Ok(()) => {}
                            Err(_) if writer.exceeded => {
                                return Err(invalid_request(format!(
                                    "Responses serialized request exceeds {max_req} bytes"
                                )));
                            }
                            Err(err) => return Err(OpenAIResponsesError::Serialize(err)),
                        }
                    }
                }
            }
        }
        write_zeroizing_raw(writer, b"]", max_req)
    };

    let write_tools = |writer: &mut BoundedZeroizingWriter,
                       first: &mut bool|
     -> Result<(), OpenAIResponsesError> {
        write_zeroizing_key(writer, first, "tools", max_req)?;
        match &encoded_tools_plan {
            EncodedTools::Empty => write_zeroizing_raw(writer, b"[]", max_req),
            EncodedTools::Shared(b) => write_zeroizing_raw(writer, b, max_req),
            EncodedTools::Owned(b) => write_zeroizing_raw(writer, b, max_req),
            EncodedTools::Streamed { entries, .. } => {
                write_zeroizing_raw(writer, b"[", max_req)?;
                for (i, entry) in entries.iter().enumerate() {
                    if i > 0 {
                        write_zeroizing_raw(writer, b",", max_req)?;
                    }
                    match entry {
                        EncodedTool::Cached(b) => write_zeroizing_raw(writer, b, max_req)?,
                        EncodedTool::Sensitive(idx) => {
                            let tool = &request.available_tools[*idx];
                            let wire = ResponsesToolWire {
                                name: tool.name.0.as_str(),
                                description: tool.description.as_str(),
                                parameters: &tool.input_schema,
                            };
                            match serde_json::to_writer(&mut *writer, &wire) {
                                Ok(()) => {}
                                Err(_) if writer.exceeded => {
                                    return Err(invalid_request(format!(
                                        "Responses serialized request exceeds {max_req} bytes"
                                    )));
                                }
                                Err(err) => return Err(OpenAIResponsesError::Serialize(err)),
                            }
                        }
                    }
                }
                write_zeroizing_raw(writer, b"]", max_req)
            }
        }
    };

    let preserve = map_preserves_insertion_order();
    write_zeroizing_raw(&mut writer, b"{", max_req)?;
    let mut first = true;

    if preserve {
        write_zeroizing_entry(
            &mut writer,
            &mut first,
            "model",
            config.model.as_str(),
            max_req,
        )?;
        write_input(&mut writer, &mut first)?;
        write_tools(&mut writer, &mut first)?;
        write_zeroizing_entry(&mut writer, &mut first, "tool_choice", "auto", max_req)?;
        write_zeroizing_entry(&mut writer, &mut first, "stream", &true, max_req)?;
        if let Some(store) = config.request_policy.store {
            write_zeroizing_entry(&mut writer, &mut first, "store", &store, max_req)?;
        }
        if let Some(inc) = &include_val {
            write_zeroizing_entry(&mut writer, &mut first, "include", inc, max_req)?;
        }
        if let Some(r) = &reasoning_obj {
            write_zeroizing_entry(&mut writer, &mut first, "reasoning", r, max_req)?;
        }
        if let Some(ptc) = config.parallel_tool_calls {
            write_zeroizing_entry(
                &mut writer,
                &mut first,
                "parallel_tool_calls",
                &ptc,
                max_req,
            )?;
        }
        if let Some(mot) = max_output_tokens {
            write_zeroizing_entry(&mut writer, &mut first, "max_output_tokens", &mot, max_req)?;
        }
        if let Some(ret) = prompt_cache_retention {
            write_zeroizing_entry(
                &mut writer,
                &mut first,
                "prompt_cache_retention",
                ret,
                max_req,
            )?;
        }
        if let Some(pk) = prompt_cache_key {
            write_zeroizing_entry(&mut writer, &mut first, "prompt_cache_key", pk, max_req)?;
        }
    } else {
        if let Some(inc) = &include_val {
            write_zeroizing_entry(&mut writer, &mut first, "include", inc, max_req)?;
        }
        write_input(&mut writer, &mut first)?;
        if let Some(mot) = max_output_tokens {
            write_zeroizing_entry(&mut writer, &mut first, "max_output_tokens", &mot, max_req)?;
        }
        write_zeroizing_entry(
            &mut writer,
            &mut first,
            "model",
            config.model.as_str(),
            max_req,
        )?;
        if let Some(ptc) = config.parallel_tool_calls {
            write_zeroizing_entry(
                &mut writer,
                &mut first,
                "parallel_tool_calls",
                &ptc,
                max_req,
            )?;
        }
        if let Some(pk) = prompt_cache_key {
            write_zeroizing_entry(&mut writer, &mut first, "prompt_cache_key", pk, max_req)?;
        }
        if let Some(ret) = prompt_cache_retention {
            write_zeroizing_entry(
                &mut writer,
                &mut first,
                "prompt_cache_retention",
                ret,
                max_req,
            )?;
        }
        if let Some(r) = &reasoning_obj {
            write_zeroizing_entry(&mut writer, &mut first, "reasoning", r, max_req)?;
        }
        if let Some(store) = config.request_policy.store {
            write_zeroizing_entry(&mut writer, &mut first, "store", &store, max_req)?;
        }
        write_zeroizing_entry(&mut writer, &mut first, "stream", &true, max_req)?;
        write_zeroizing_entry(&mut writer, &mut first, "tool_choice", "auto", max_req)?;
        write_tools(&mut writer, &mut first)?;
    }
    write_zeroizing_raw(&mut writer, b"}", max_req)?;

    // Commit generational cache state only after encoding succeeds.
    cache.scope = Some(scope);
    if let Some(extra_slots) = admitted_positions {
        for (insert_key, slot) in extra_slots {
            let slot_idx = cache.positions.len();
            cache.positions.push(slot);
            if let Some(key) = insert_key {
                cache.items_by_ptr.insert(key, slot_idx);
            }
        }
        cache.items_bytes = admitted_items_bytes;
    } else if let Some((next_positions, next_by_ptr)) = admitted_by_ptr {
        cache.positions = next_positions;
        cache.items_by_ptr = next_by_ptr;
        cache.items_bytes = admitted_items_bytes;
        #[cfg(test)]
        {
            cache.index_rebuilds += 1;
        }
    }

    if !has_tools {
        cache.tools.clear();
        cache.tools_bytes = 0;
        cache.toolset = None;
    } else if !toolset_hit {
        cache.tools = next_tools;
        cache.tools_bytes = next_tools_bytes;
        cache.toolset = next_toolset;
    } else {
        let toolset_cost = cache
            .toolset
            .as_ref()
            .map_or(0, CachedResponsesToolset::cost);
        if cache
            .items_bytes
            .saturating_add(cache.tools_bytes)
            .saturating_add(toolset_cost)
            > cache.max_bytes
        {
            cache.tools.clear();
            cache.tools_bytes = 0;
            if cache.items_bytes.saturating_add(toolset_cost) > cache.max_bytes {
                cache.toolset = None;
            }
        }
    }

    Ok(writer.buf)
}

fn encode_item(
    config: &OpenAIResponsesConfig,
    session_id: &str,
    authentication_binding: Option<&str>,
    item: &Item,
) -> Result<ZeroizingValues, OpenAIResponsesError> {
    if item.parts.len() > config.limits.max_items {
        return Err(invalid_request(
            "Responses transcript item has too many parts",
        ));
    }
    let role = match item.kind {
        ItemKind::System | ItemKind::Context
            if !config.request_policy.downgrade_system_to_developer =>
        {
            "system"
        }
        ItemKind::System | ItemKind::Developer | ItemKind::Context => "developer",
        ItemKind::User => "user",
        ItemKind::Assistant => "assistant",
        ItemKind::Tool => "tool",
        ItemKind::Notification => "user",
    };
    if matches!(
        item.kind,
        ItemKind::System | ItemKind::Developer | ItemKind::Context | ItemKind::Notification
    ) {
        let mut text = stringify_message_parts(
            &item.parts,
            item.kind,
            config.limits.max_text_bytes,
            item.kind == ItemKind::Notification,
        )?;
        if text.is_empty() {
            return Ok(ZeroizingValues(Vec::new()));
        }
        validate_request_field(&text, config.limits.max_text_bytes, "message text")?;
        let mut part_obj = Map::with_capacity(2);
        part_obj.insert("type".into(), Value::String("input_text".into()));
        part_obj.insert("text".into(), Value::String(std::mem::take(&mut *text)));
        let mut msg = Map::with_capacity(3);
        msg.insert("type".into(), Value::String("message".into()));
        msg.insert("role".into(), Value::String(role.into()));
        msg.insert(
            "content".into(),
            Value::Array(vec![Value::Object(part_obj)]),
        );
        return Ok(ZeroizingValues(vec![Value::Object(msg)]));
    }
    let mut output = ZeroizingValues(Vec::new());
    let mut content = ZeroizingValues(Vec::new());
    for part in &item.parts {
        validate_part_role(item.kind, part)?;
        match part {
            Part::Text(text) => {
                let text = match item.kind {
                    ItemKind::Notification => {
                        format!("<system-reminder>{}</system-reminder>", text.text)
                    }
                    _ => text.text.clone(),
                };
                validate_request_field(&text, config.limits.max_text_bytes, "message text")?;
                let mut obj = Map::with_capacity(2);
                obj.insert(
                    "type".into(),
                    Value::String(
                        if role == "assistant" {
                            "output_text"
                        } else {
                            "input_text"
                        }
                        .into(),
                    ),
                );
                obj.insert("text".into(), Value::String(text));
                content.0.push(Value::Object(obj));
            }
            Part::Structured(value) => {
                let mut text = serialize_bounded_zeroizing_string(
                    &value.value,
                    config.limits.max_text_bytes,
                    "structured message text",
                )?;
                let mut obj = Map::with_capacity(2);
                obj.insert(
                    "type".into(),
                    Value::String(
                        if role == "assistant" {
                            "output_text"
                        } else {
                            "input_text"
                        }
                        .into(),
                    ),
                );
                obj.insert("text".into(), Value::String(std::mem::take(&mut *text)));
                content.0.push(Value::Object(obj));
            }
            Part::ToolCall(call) => {
                validate_tool_name(&call.name)?;
                let continuation = continuation_from_metadata(
                    &call.metadata,
                    config,
                    session_id,
                    authentication_binding,
                    "function_call",
                    false,
                )?;
                let mut arguments = serialize_bounded_zeroizing_string(
                    &call.input,
                    config.limits.max_text_bytes,
                    "function arguments",
                )?;
                let mut obj = Map::with_capacity(if continuation.is_some() { 5 } else { 4 });
                obj.insert("type".into(), Value::String("function_call".into()));
                obj.insert("call_id".into(), Value::String(call.id.0.to_string()));
                obj.insert("name".into(), Value::String(call.name.clone()));
                obj.insert(
                    "arguments".into(),
                    Value::String(std::mem::take(&mut *arguments)),
                );
                if let Some(continuation) = continuation {
                    obj.insert("id".into(), Value::String(continuation.item_id.to_owned()));
                }
                output.0.push(Value::Object(obj));
            }
            Part::ToolResult(result) => {
                let mut encoded_output = encode_tool_output(&result.output, config)?;
                let mut obj = Map::with_capacity(3);
                obj.insert("type".into(), Value::String("function_call_output".into()));
                obj.insert(
                    "call_id".into(),
                    Value::String(result.call_id.0.to_string()),
                );
                obj.insert("output".into(), encoded_output.take());
                output.0.push(Value::Object(obj));
            }
            Part::Reasoning(reasoning) => {
                if let Some(continuation) = continuation_from_metadata(
                    &reasoning.metadata,
                    config,
                    session_id,
                    authentication_binding,
                    "reasoning",
                    true,
                )? {
                    let mut obj = Map::with_capacity(4);
                    obj.insert("id".into(), Value::String(continuation.item_id.to_owned()));
                    obj.insert("type".into(), Value::String("reasoning".into()));
                    obj.insert("summary".into(), Value::Array(Vec::new()));
                    obj.insert(
                        "encrypted_content".into(),
                        Value::String(
                            continuation
                                .encrypted_content
                                .expect("validated encrypted reasoning")
                                .to_owned(),
                        ),
                    );
                    output.0.push(Value::Object(obj));
                }
                // A readable summary without encrypted continuation state is deliberately not
                // converted into ordinary assistant text.
            }
            Part::Media(media) => {
                if role == "assistant" {
                    let generated =
                        generated_image_item(media, config, session_id, authentication_binding)?;
                    if let Some(generated) = generated {
                        output.0.push(generated);
                    } else {
                        return Err(invalid_request(
                            "assistant media is not a persisted Responses generated image",
                        ));
                    }
                } else if role == "tool" {
                    return Err(invalid_request(
                        "tool item media must be carried by a tool result",
                    ));
                } else {
                    content.0.push(encode_media(media, config)?);
                }
            }
            Part::File(_) | Part::Custom(_) => {
                return Err(invalid_request(
                    "Responses transcript contains unsupported content",
                ));
            }
        }
    }
    if !content.0.is_empty() && role != "tool" {
        let mut msg = Map::with_capacity(3);
        msg.insert("type".into(), Value::String("message".into()));
        msg.insert("role".into(), Value::String(role.into()));
        msg.insert(
            "content".into(),
            Value::Array(std::mem::take(&mut content.0)),
        );
        output.0.insert(0, Value::Object(msg));
    }
    Ok(output)
}

fn validate_tool_name(name: &str) -> Result<(), OpenAIResponsesError> {
    if name.is_empty()
        || name.len() > 64
        || !name.chars().all(|character| {
            character.is_ascii_alphanumeric() || character == '_' || character == '-'
        })
    {
        return Err(invalid_request(format!(
            "invalid OpenAI tool name `{name}`"
        )));
    }
    Ok(())
}

fn validate_part_role(role: ItemKind, part: &Part) -> Result<(), OpenAIResponsesError> {
    let supported = match role {
        ItemKind::System | ItemKind::Developer | ItemKind::Context | ItemKind::Notification => {
            matches!(
                part,
                Part::Text(_) | Part::Structured(_) | Part::Reasoning(_)
            )
        }
        ItemKind::User => matches!(part, Part::Text(_) | Part::Structured(_) | Part::Media(_)),
        ItemKind::Assistant => matches!(
            part,
            Part::Text(_)
                | Part::Structured(_)
                | Part::ToolCall(_)
                | Part::Reasoning(_)
                | Part::Media(_)
        ),
        ItemKind::Tool => matches!(part, Part::ToolResult(_)),
    };
    if supported {
        Ok(())
    } else {
        Err(unsupported_part(role, part))
    }
}

fn unsupported_part(role: ItemKind, part: &Part) -> OpenAIResponsesError {
    invalid_request(format!(
        "Responses does not support {} content on {role:?} items",
        match part {
            Part::Text(_) => "text",
            Part::Media(_) => "media",
            Part::File(_) => "file",
            Part::Structured(_) => "structured",
            Part::Reasoning(_) => "reasoning",
            Part::ToolCall(_) => "tool-call",
            Part::ToolResult(_) => "tool-result",
            Part::Custom(_) => "custom",
        }
    ))
}

fn stringify_message_parts(
    parts: &[Part],
    role: ItemKind,
    max_text_bytes: usize,
    wrap_as_notification: bool,
) -> Result<Zeroizing<String>, OpenAIResponsesError> {
    let mut segments: Vec<Zeroizing<String>> = Vec::with_capacity(parts.len());
    for part in parts {
        validate_part_role(role, part)?;
        match part {
            Part::Text(text) => segments.push(Zeroizing::new(text.text.clone())),
            Part::Structured(value) => segments.push(serialize_pretty_zeroizing_string(
                &value.value,
                max_text_bytes,
                "message text",
            )?),
            Part::Reasoning(reasoning) => {
                if let Some(summary) = &reasoning.summary {
                    segments.push(Zeroizing::new(summary.clone()));
                }
            }
            _ => unreachable!("validated string content"),
        }
    }
    let sep_len = segments.len().saturating_sub(1).saturating_mul(2);
    let body_len: usize = segments
        .iter()
        .map(|s| s.len())
        .fold(sep_len, usize::saturating_add);
    let (prefix, suffix) = if wrap_as_notification {
        ("<system-reminder>\n", "\n</system-reminder>")
    } else {
        ("", "")
    };
    let total_len = body_len
        .saturating_add(prefix.len())
        .saturating_add(suffix.len());
    if total_len > max_text_bytes {
        return Err(invalid_request(format!(
            "Responses message text exceeds {max_text_bytes} bytes"
        )));
    }
    let mut joined = Zeroizing::new(String::with_capacity(total_len));
    joined.push_str(prefix);
    for (i, seg) in segments.iter().enumerate() {
        if i > 0 {
            joined.push_str("\n\n");
        }
        joined.push_str(seg);
    }
    joined.push_str(suffix);
    Ok(joined)
}

fn apply_prompt_cache(
    body: &mut Map<String, Value>,
    request: &TurnRequest,
    profile: OpenAIResponsesProfile,
) -> Result<(), OpenAIResponsesError> {
    let Some(cache) = &request.cache else {
        return Ok(());
    };
    if matches!(cache.mode, PromptCacheMode::Disabled) {
        return Ok(());
    }
    if matches!(cache.strategy, PromptCacheStrategy::Explicit { .. })
        && matches!(cache.mode, PromptCacheMode::Required)
    {
        return Err(invalid_request(
            "Responses does not support required explicit cache breakpoints",
        ));
    }
    if let Some(retention) = cache.retention
        && profile == OpenAIResponsesProfile::Public
    {
        body.insert(
            "prompt_cache_retention".into(),
            Value::String(crate::prompt_cache_retention_value(retention).into()),
        );
    }
    if let Some(key) = &cache.key {
        if key.is_empty() || key.len() > MAX_CACHE_KEY_BYTES || !key.is_ascii() {
            return Err(invalid_request(
                "Responses prompt cache key is outside canonical bounds",
            ));
        }
        body.insert("prompt_cache_key".into(), Value::String(key.clone()));
    }
    Ok(())
}

fn encode_media(
    media: &MediaPart,
    config: &OpenAIResponsesConfig,
) -> Result<Value, OpenAIResponsesError> {
    let profile = config.profile;
    let expected = match media.modality {
        Modality::Image => "image/",
        Modality::Audio if profile == OpenAIResponsesProfile::ChatGptPrivate => "audio/",
        Modality::Audio => {
            return Err(invalid_request(
                "public Responses audio input is not supported by this adapter",
            ));
        }
        Modality::Video | Modality::Binary => {
            return Err(invalid_request(
                "Responses supports only image and private-profile audio media input",
            ));
        }
    };
    if !media.mime_type.starts_with(expected) || media.mime_type.contains(['\r', '\n', ';', ',']) {
        return Err(invalid_request("Responses media has an invalid MIME type"));
    }
    let url = media_data_url(media, config.limits.max_text_bytes)?;
    Ok(match media.modality {
        Modality::Image => {
            json!({"type": "input_image", "image_url": url, "detail": "high"})
        }
        Modality::Audio => json!({"type": "input_audio", "audio_url": url}),
        Modality::Video | Modality::Binary => unreachable!("rejected above"),
    })
}

fn media_data_url(
    media: &MediaPart,
    max_text_bytes: usize,
) -> Result<String, OpenAIResponsesError> {
    let url = match &media.data {
        DataRef::InlineBytes(bytes) => Ok(format!(
            "data:{};base64,{}",
            media.mime_type,
            STANDARD.encode(bytes)
        )),
        DataRef::InlineText(text) if text.starts_with("data:") => {
            validate_data_url(text, &media.mime_type)?;
            Ok(text.clone())
        }
        DataRef::InlineText(text) => {
            validate_base64(text, "inline media")?;
            Ok(format!("data:{};base64,{text}", media.mime_type))
        }
        DataRef::Uri(uri) if uri.starts_with("data:") => {
            validate_data_url(uri, &media.mime_type)?;
            Ok(uri.clone())
        }
        DataRef::Uri(uri)
            if media.modality == Modality::Image
                && uri.len() <= max_text_bytes
                && reqwest::Url::parse(uri)
                    .is_ok_and(|url| matches!(url.scheme(), "http" | "https")) =>
        {
            Ok(uri.clone())
        }
        DataRef::Uri(_) => Err(invalid_request(
            "Responses cannot read this media URI; use inline bytes or an HTTP(S) image URL",
        )),
        DataRef::Handle(_) => Err(invalid_request(
            "Responses cannot resolve media handles; use inline bytes",
        )),
    }?;
    validate_request_field(&url, max_text_bytes, "media")?;
    Ok(url)
}

fn validate_data_url(value: &str, mime_type: &str) -> Result<(), OpenAIResponsesError> {
    let payload = value
        .strip_prefix("data:")
        .and_then(|rest| rest.strip_prefix(mime_type))
        .and_then(|rest| rest.strip_prefix(";base64,"))
        .filter(|payload| !payload.is_empty())
        .ok_or_else(|| invalid_request("Responses media data URL is not canonical base64"))?;
    validate_base64(payload, "media data URL")
}

const fn base64_decode_table() -> [u8; 256] {
    let mut table = [0xFFu8; 256];
    let mut i = 0u8;
    while i < 26 {
        table[(b'A' + i) as usize] = i;
        table[(b'a' + i) as usize] = i + 26;
        i += 1;
    }
    let mut d = 0u8;
    while d < 10 {
        table[(b'0' + d) as usize] = d + 52;
        d += 1;
    }
    table[b'+' as usize] = 62;
    table[b'/' as usize] = 63;
    table
}

const BASE64_TABLE: [u8; 256] = base64_decode_table();

fn validate_base64(value: &str, field: &str) -> Result<(), OpenAIResponsesError> {
    let bytes = value.as_bytes();
    if bytes.is_empty() {
        return Err(invalid_request(format!(
            "Responses {field} is not canonical base64"
        )));
    }
    if bytes.len() % 4 != 0 {
        return Err(invalid_request(format!(
            "Responses {field} is not valid base64"
        )));
    }
    let len = bytes.len();
    let pad = if bytes[len - 1] == b'=' {
        if bytes[len - 2] == b'=' { 2 } else { 1 }
    } else {
        0
    };
    let data = &bytes[..len - pad];
    for chunk in data.chunks(64) {
        let invalid = chunk
            .iter()
            .fold(0u8, |acc, &b| acc | BASE64_TABLE[b as usize])
            & 0x80;
        if invalid != 0 {
            return Err(invalid_request(format!(
                "Responses {field} is not valid base64"
            )));
        }
    }
    // RFC 4648 base64 requires unused trailing bits before `=` to be zero;
    // keep the same "is not valid base64" detail previously returned by `STANDARD.decode`.
    if pad == 1 && (BASE64_TABLE[data[data.len() - 1] as usize] & 0x03) != 0 {
        return Err(invalid_request(format!(
            "Responses {field} is not valid base64"
        )));
    }
    if pad == 2 && (BASE64_TABLE[data[data.len() - 1] as usize] & 0x0F) != 0 {
        return Err(invalid_request(format!(
            "Responses {field} is not valid base64"
        )));
    }
    Ok(())
}

fn generated_image_item(
    media: &MediaPart,
    config: &OpenAIResponsesConfig,
    session_id: &str,
    authentication_binding: Option<&str>,
) -> Result<Option<Value>, OpenAIResponsesError> {
    let Some(metadata) = media.metadata.get(GENERATED_IMAGE_METADATA) else {
        return Ok(None);
    };
    let metadata = metadata
        .as_object()
        .filter(|metadata| (2..=3).contains(&metadata.len()))
        .ok_or_else(|| protocol_error("generated image metadata is malformed"))?;
    let item_id = bounded_metadata_string(metadata.get("item_id"), "generated image item_id")?;
    if metadata.get("status").and_then(Value::as_str) != Some("completed")
        || media.modality != Modality::Image
        || media.mime_type != "image/png"
    {
        return Err(protocol_error("generated image metadata is invalid"));
    }
    let Some(continuation) = continuation_from_metadata(
        &media.metadata,
        config,
        session_id,
        authentication_binding,
        "image_generation_call",
        false,
    )?
    else {
        return Ok(None);
    };
    if continuation.item_id != item_id {
        return Err(protocol_error(
            "generated image continuation item binding is invalid",
        ));
    }
    let revised_prompt = metadata
        .get("revised_prompt")
        .filter(|value| !value.is_null())
        .map(|value| {
            let value = value.as_str().ok_or_else(|| {
                protocol_error("Responses generated image revised prompt is invalid")
            })?;
            validate_request_field(
                value,
                config.limits.max_text_bytes,
                "generated image revised prompt",
            )?;
            Ok(value)
        })
        .transpose()?;
    let result = match &media.data {
        DataRef::InlineBytes(bytes) if !bytes.is_empty() => STANDARD.encode(bytes),
        DataRef::InlineText(text) if !text.starts_with("data:") => {
            validate_base64(text, "persisted generated image result")?;
            text.clone()
        }
        DataRef::InlineText(text) => {
            validate_data_url(text, "image/png")?;
            text.split_once(',')
                .map(|(_, payload)| payload.to_owned())
                .ok_or_else(|| protocol_error("persisted generated image data URL is malformed"))?
        }
        DataRef::Uri(_) | DataRef::Handle(_) | DataRef::InlineBytes(_) => {
            return Err(invalid_request(
                "Responses cannot replay a generated image without inline bytes",
            ));
        }
    };
    validate_request_field(
        &result,
        config.limits.max_text_bytes,
        "persisted generated image result",
    )?;
    let mut obj = Map::with_capacity(5);
    obj.insert("id".into(), Value::String(item_id.to_owned()));
    obj.insert("type".into(), Value::String("image_generation_call".into()));
    obj.insert("status".into(), Value::String("completed".into()));
    obj.insert(
        "revised_prompt".into(),
        revised_prompt.map_or(Value::Null, |p| Value::String(p.to_owned())),
    );
    obj.insert("result".into(), Value::String(result));
    Ok(Some(Value::Object(obj)))
}

struct Continuation<'a> {
    item_id: &'a str,
    encrypted_content: Option<&'a str>,
}

fn continuation_from_metadata<'a>(
    metadata: &'a MetadataMap,
    config: &OpenAIResponsesConfig,
    session_id: &str,
    authentication_binding: Option<&str>,
    expected_kind: &str,
    encrypted_required: bool,
) -> Result<Option<Continuation<'a>>, OpenAIResponsesError> {
    let Some(raw) = metadata.get(CONTINUATION_METADATA) else {
        return Ok(None);
    };
    let object = raw
        .as_object()
        .ok_or_else(|| protocol_error("Responses continuation metadata is not an object"))?;
    let expected_len = if encrypted_required { 7 } else { 6 };
    if object.len() != expected_len
        || object.get("schema_version").and_then(Value::as_u64) != Some(CONTINUATION_SCHEMA_VERSION)
        || object.get("kind").and_then(Value::as_str) != Some(expected_kind)
        || object.get("session_id").and_then(Value::as_str) != Some(session_id)
    {
        return Err(protocol_error(
            "Responses continuation metadata binding is invalid",
        ));
    }
    // The originating model is provenance, not a replay boundary. Responses continuation
    // state can be consumed by another model when the remaining bindings still match.
    let _originating_model = bounded_metadata_string(object.get("model"), "model")?;
    let metadata_binding = bounded_metadata_string(
        object.get("authentication_binding"),
        "authentication binding",
    )?;
    let item_id = bounded_metadata_string(object.get("item_id"), "item_id")?;
    let encrypted_content = object.get("encrypted_content").and_then(Value::as_str);
    if encrypted_required
        && encrypted_content
            .is_none_or(|value| value.is_empty() || value.len() > config.limits.max_text_bytes)
    {
        return Err(protocol_error(
            "Responses encrypted continuation is invalid",
        ));
    }
    if authentication_binding != Some(metadata_binding) {
        return Ok(None);
    }
    Ok(Some(Continuation {
        item_id,
        encrypted_content,
    }))
}

fn bounded_metadata_string<'a>(
    value: Option<&'a Value>,
    name: &str,
) -> Result<&'a str, OpenAIResponsesError> {
    value
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty() && value.len() <= 512)
        .ok_or_else(|| protocol_error(format!("Responses continuation {name} is invalid")))
}

#[allow(clippy::too_many_arguments)]
fn continuation_metadata(
    model: &str,
    session_id: &str,
    authentication_binding: Option<&str>,
    _response_id: &str,
    item_id: &str,
    _output_index: u64,
    kind: &str,
    encrypted_content: Option<&str>,
) -> MetadataMap {
    let Some(authentication_binding) = authentication_binding else {
        return MetadataMap::new();
    };
    let mut value = json!({
        "schema_version": CONTINUATION_SCHEMA_VERSION,
        "authentication_binding": authentication_binding,
        "model": model,
        "session_id": session_id,
        "item_id": item_id,
        "kind": kind,
    });
    if let Some(encrypted) = encrypted_content {
        value["encrypted_content"] = Value::String(encrypted.to_owned());
    }
    MetadataMap::from([(CONTINUATION_METADATA.into(), value)])
}

fn validate_request_field(
    value: &str,
    max_text_bytes: usize,
    field: &str,
) -> Result<(), OpenAIResponsesError> {
    if value.len() > max_text_bytes {
        return Err(invalid_request(format!(
            "Responses {field} exceeds {max_text_bytes} bytes"
        )));
    }
    Ok(())
}

fn validate_request_value(
    value: &Value,
    max_text_bytes: usize,
    field: &str,
) -> Result<(), OpenAIResponsesError> {
    match value {
        Value::String(value) => validate_request_field(value, max_text_bytes, field),
        Value::Array(values) => {
            for value in values {
                validate_request_value(value, max_text_bytes, field)?;
            }
            Ok(())
        }
        Value::Object(values) => {
            for value in values.values() {
                validate_request_value(value, max_text_bytes, field)?;
            }
            Ok(())
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => Ok(()),
    }
}

fn validate_limits(limits: OpenAIResponsesLimits) -> Result<(), OpenAIResponsesError> {
    if limits.max_request_bytes == 0
        || limits.max_attempt_bytes == 0
        || limits.max_wire_bytes == 0
        || limits.max_items == 0
        || limits.max_text_bytes == 0
    {
        return Err(invalid_request("Responses limits must be non-zero"));
    }
    if limits.max_text_bytes > limits.max_request_bytes
        || limits.max_text_bytes > limits.max_attempt_bytes
        || limits.max_attempt_bytes > limits.max_wire_bytes
    {
        return Err(invalid_request(
            "Responses limits are inconsistent: text bytes must fit request and attempt bounds, and attempt bytes must fit the aggregate wire bound",
        ));
    }
    Ok(())
}

fn invalid_request(message: impl Into<String>) -> OpenAIResponsesError {
    OpenAIResponsesError::InvalidRequest(message.into())
}

fn protocol_error(message: impl Into<String>) -> OpenAIResponsesError {
    OpenAIResponsesError::Protocol(message.into())
}

fn encode_tool_output(
    output: &ToolOutput,
    config: &OpenAIResponsesConfig,
) -> Result<ZeroizingValue, OpenAIResponsesError> {
    let max_text_bytes = config.limits.max_text_bytes;
    let encoded = if config.profile == OpenAIResponsesProfile::Public {
        match output {
            ToolOutput::Text(value) => {
                validate_request_field(value, max_text_bytes, "tool output")?;
                ZeroizingValue(Value::String(value.clone()))
            }
            ToolOutput::Structured(value) => {
                let mut text =
                    serialize_bounded_zeroizing_string(value, max_text_bytes, "tool output")?;
                ZeroizingValue(Value::String(std::mem::take(&mut *text)))
            }
            ToolOutput::Parts(parts) => {
                let mut text =
                    serialize_bounded_zeroizing_string(parts, max_text_bytes, "tool output")?;
                ZeroizingValue(Value::String(std::mem::take(&mut *text)))
            }
            ToolOutput::Files(files) => {
                let mut text =
                    serialize_bounded_zeroizing_string(files, max_text_bytes, "tool output")?;
                ZeroizingValue(Value::String(std::mem::take(&mut *text)))
            }
        }
    } else {
        match output {
            ToolOutput::Text(value) => {
                validate_request_field(value, max_text_bytes, "tool output")?;
                ZeroizingValue(Value::String(value.clone()))
            }
            ToolOutput::Structured(value) => {
                let mut text =
                    serialize_bounded_zeroizing_string(value, max_text_bytes, "tool output")?;
                ZeroizingValue(Value::String(std::mem::take(&mut *text)))
            }
            ToolOutput::Parts(parts) if parts.iter().any(|part| matches!(part, Part::Media(_))) => {
                let mut encoded_parts = ZeroizingValues(Vec::with_capacity(parts.len()));
                for part in parts {
                    match part {
                        Part::Text(text) => {
                            validate_request_field(&text.text, max_text_bytes, "tool output")?;
                            let mut obj = Map::with_capacity(2);
                            obj.insert("type".into(), Value::String("input_text".into()));
                            obj.insert("text".into(), Value::String(text.text.clone()));
                            encoded_parts.0.push(Value::Object(obj));
                        }
                        Part::Structured(value) => {
                            let mut text = serialize_bounded_zeroizing_string(
                                &value.value,
                                max_text_bytes,
                                "tool output",
                            )?;
                            let mut obj = Map::with_capacity(2);
                            obj.insert("type".into(), Value::String("input_text".into()));
                            obj.insert("text".into(), Value::String(std::mem::take(&mut *text)));
                            encoded_parts.0.push(Value::Object(obj));
                        }
                        Part::Media(media) => {
                            let val = encode_media(media, config)?;
                            validate_request_value(&val, max_text_bytes, "tool output")?;
                            encoded_parts.0.push(val);
                        }
                        _ => {
                            return Err(invalid_request(
                                "private Responses tool output contains unsupported content",
                            ));
                        }
                    }
                }
                ZeroizingValue(Value::Array(std::mem::take(&mut encoded_parts.0)))
            }
            ToolOutput::Parts(parts) => {
                let mut segments: Vec<Zeroizing<String>> = Vec::with_capacity(parts.len());
                for part in parts {
                    match part {
                        Part::Text(text) => segments.push(Zeroizing::new(text.text.clone())),
                        Part::Structured(value) => {
                            segments.push(serialize_bounded_zeroizing_string(
                                &value.value,
                                max_text_bytes,
                                "tool output",
                            )?);
                        }
                        _ => {
                            return Err(invalid_request(
                                "private Responses tool output contains unsupported content",
                            ));
                        }
                    }
                }
                let sep_len = segments.len().saturating_sub(1);
                let total_len = segments
                    .iter()
                    .map(|s| s.len())
                    .fold(sep_len, usize::saturating_add);
                if total_len > max_text_bytes {
                    return Err(invalid_request(format!(
                        "Responses tool output exceeds {max_text_bytes} bytes"
                    )));
                }
                let mut joined = Zeroizing::new(String::with_capacity(total_len));
                for (i, seg) in segments.iter().enumerate() {
                    if i > 0 {
                        joined.push('\n');
                    }
                    joined.push_str(seg);
                }
                ZeroizingValue(Value::String(std::mem::take(&mut *joined)))
            }
            ToolOutput::Files(_) => {
                return Err(invalid_request(
                    "private Responses file tool output is unsupported",
                ));
            }
        }
    };
    Ok(encoded)
}

#[derive(Clone, Debug)]
struct LogicalDeadline {
    started_at: Instant,
    budget: Duration,
}

impl LogicalDeadline {
    fn new(budget: Duration) -> Self {
        Self {
            started_at: Instant::now(),
            budget,
        }
    }

    fn remaining(&self) -> Result<Duration, HttpError> {
        let elapsed = self.started_at.elapsed();
        if elapsed >= self.budget {
            Err(HttpError::Timeout {
                operation: "logical request retry budget",
                timeout: self.budget,
            })
        } else {
            Ok(self.budget - elapsed)
        }
    }
}

fn deadline_remaining(deadline: Option<&LogicalDeadline>) -> Result<Option<Duration>, HttpError> {
    deadline.map(LogicalDeadline::remaining).transpose()
}

async fn run_bounded_http<F, T>(
    future: F,
    operation_timeout: Option<Duration>,
    deadline: Option<&LogicalDeadline>,
    operation: &'static str,
) -> Result<T, HttpError>
where
    F: Future<Output = Result<T, HttpError>>,
{
    let remaining = deadline_remaining(deadline)?;
    let timeout = match (operation_timeout, remaining) {
        (Some(operation), Some(remaining)) => operation.min(remaining),
        (Some(operation), None) => operation,
        (None, Some(remaining)) => remaining,
        (None, None) => return future.await,
    };
    let budget_limited = remaining
        .is_some_and(|remaining| operation_timeout.is_none_or(|operation| remaining <= operation));
    futures_util::pin_mut!(future);
    let timer = sleep(timeout);
    futures_util::pin_mut!(timer);
    match select(timer, future).await {
        Either::Right((result, _)) => {
            deadline_remaining(deadline)?;
            result
        }
        Either::Left((_, _)) if budget_limited => Err(HttpError::Timeout {
            operation: "logical request retry budget",
            timeout: deadline
                .expect("budget-limited operation has deadline")
                .budget,
        }),
        Either::Left((_, _)) => Err(HttpError::Timeout { operation, timeout }),
    }
}

fn http_loop_error(error: HttpError) -> LoopError {
    let reason = match error {
        HttpError::Timeout {
            operation: "logical request retry budget",
            ..
        } => ProviderFailureReason::RetryBudget,
        HttpError::Timeout {
            operation: "response stream idle",
            ..
        } => ProviderFailureReason::IdleTimeout,
        HttpError::Timeout { .. } => ProviderFailureReason::AttemptTimeout,
        HttpError::InvalidUrl(_) | HttpError::InvalidHeader(_) | HttpError::Serialize(_) => {
            ProviderFailureReason::InvalidRequest
        }
        _ => ProviderFailureReason::Transport,
    };
    local_error(reason)
}

#[derive(Debug)]
struct AttemptFailure {
    error: Box<LoopError>,
    retryable: bool,
    /// Decided locally (cancellation, budgets, limits, invalid configuration).
    /// No retry policy may override it, unlike an upstream failure.
    local: bool,
    headers: Option<HeaderMap>,
}

impl AttemptFailure {
    /// The one place that decides whether an upstream failure may be retried.
    /// Under `retry_all` its status, type, code and message are irrelevant: only
    /// `ResilienceConfig` limits it. Context overflow belongs to compaction.
    /// Callers still enforce replay safety.
    fn apply_policy(&mut self, retry_all: bool) {
        if retry_all && !self.local {
            self.retryable = !self.error.is_context_length_exceeded();
        }
    }

    fn is_transport_failure(&self) -> bool {
        self.error.provider_failure().is_some_and(|failure| {
            matches!(
                failure.reason,
                ProviderFailureReason::Transport
                    | ProviderFailureReason::AttemptTimeout
                    | ProviderFailureReason::IdleTimeout
            )
        })
    }
}

struct ResponsesRequestContext {
    client: Http,
    config: Arc<OpenAIResponsesConfig>,
    websocket_client: Arc<Mutex<Option<websocket::CachedUpgradeClient>>>,
    body: agentkit_http::Bytes,
    idempotency_key: String,
    session_id: String,
    prompt_cache_key: Option<String>,
    turn_state: Arc<Mutex<Option<HeaderValue>>>,
    auth: AuthenticationAttempt,
    deadline: Option<LogicalDeadline>,
    retries: usize,
    refreshed: bool,
    wire_bytes: usize,
    tracker: RetryTracker,
    websocket: Option<websocket::Lease>,
    websocket_sent: bool,
}

fn charge_wire_bytes(
    wire_bytes: &mut usize,
    count: usize,
    limit: usize,
) -> Result<(), AttemptFailure> {
    *wire_bytes = wire_bytes
        .checked_add(count)
        .ok_or_else(|| local_failure("Responses wire-byte count overflowed"))?;
    if *wire_bytes > limit {
        return Err(local_failure(
            "Responses logical turn exceeds configured wire-byte limit",
        ));
    }
    Ok(())
}

impl ResponsesRequestContext {
    fn retry_all(&self) -> bool {
        self.config.resilience.is_some() && self.client.retries_upstream_failures()
    }

    fn observe_retry(&self, delay: Duration, cause: RetryCause) {
        self.client
            .observe_retry(self.tracker.started_at, self.retries, delay, cause);
    }

    fn note_failure(&mut self, failure: &AttemptFailure) -> Result<(), LoopError> {
        self.tracker.note_failure(&failure.error);
        // Delivery is ambiguous both during send and while awaiting a response.
        // Keep the attempt cause, but block loop recovery from replaying a request
        // that may have created server state.
        if self.websocket_sent
            && self.config.request_policy.store != Some(false)
            && failure.is_transport_failure()
        {
            return Err(local_error(ProviderFailureReason::ReplayUnsafe));
        }
        Ok(())
    }
}

enum LiveChunk {
    Data(agentkit_http::Bytes),
    Heartbeat(usize),
    /// A frame exceeded the configured local limit.
    Oversized,
}

enum LiveBody {
    Http(agentkit_http::BodyStream),
    WebSocket(Box<websocket::Connection>),
}

impl LiveBody {
    async fn next_chunk(
        &mut self,
        timeout: Option<Duration>,
        idle_timer: &mut StreamIdleTimer,
    ) -> Result<Option<LiveChunk>, HttpError> {
        match self {
            Self::Http(body) => Ok(idle_timer
                .next_chunk(body, timeout, None)
                .await?
                .map(LiveChunk::Data)),
            Self::WebSocket(connection) => {
                idle_timer
                    .run_bounded_timer_first(
                        connection.recv(),
                        timeout,
                        None,
                        "response stream idle",
                    )
                    .await
            }
        }
    }
}

struct LiveAttempt {
    body: LiveBody,
    truncated: TruncatedStreamDetector,
    decoder: ResponsesSseDecoder,
    idle_timer: StreamIdleTimer,
    deadline: Option<LogicalDeadline>,
    eof: bool,
    closed: bool,
    progress: u64,
    progress_at: Instant,
    /// Start of the current idle window, when reading was interrupted within it.
    idle_from: Option<Instant>,
}

impl LiveAttempt {
    fn new(
        body: LiveBody,
        truncated: TruncatedStreamDetector,
        decoder: ResponsesSseDecoder,
    ) -> Self {
        Self {
            body,
            truncated,
            decoder,
            idle_timer: StreamIdleTimer::new(),
            deadline: None,
            eof: false,
            closed: false,
            progress: 0,
            progress_at: Instant::now(),
            idle_from: None,
        }
    }

    fn receive(
        &mut self,
        chunk: LiveChunk,
        context: &mut ResponsesRequestContext,
    ) -> Result<(), AttemptFailure> {
        let max_wire_bytes = context.config.limits.max_wire_bytes;
        match chunk {
            LiveChunk::Oversized => Err(local_failure(
                "Responses WebSocket message exceeds byte limit",
            )),
            // Receiving a control frame starts a new idle window, but does not
            // advance the decoder or reset an explicitly configured progress gap.
            LiveChunk::Heartbeat(bytes) => {
                charge_wire_bytes(&mut context.wire_bytes, bytes, max_wire_bytes)?;
                self.decoder.charge_websocket_bytes(bytes)
            }
            LiveChunk::Data(chunk) => {
                charge_wire_bytes(&mut context.wire_bytes, chunk.len(), max_wire_bytes)?;
                self.truncated.observe(&chunk);
                match &mut self.body {
                    LiveBody::Http(_) => self.decoder.push(&chunk),
                    LiveBody::WebSocket(connection) => {
                        let result =
                            self.decoder
                                .push_json_with_observer(&chunk, |kind, value, state| {
                                    connection.observe_event(kind, value, state, context);
                                });
                        if result.is_ok() && self.decoder.state.terminal {
                            self.eof = true;
                        }
                        result
                    }
                }
            }
        }
    }

    fn finish_http_drain(&mut self) -> Result<(), LoopError> {
        if self.truncated.finish().is_err() || self.decoder.finish_live().is_err() {
            return Err(local_error(ProviderFailureReason::Protocol));
        }
        self.closed = true;
        Ok(())
    }

    fn stall_remaining(&mut self, config: &OpenAIResponsesConfig) -> Option<Duration> {
        if self.decoder.state.progress != self.progress {
            self.progress = self.decoder.state.progress;
            self.progress_at = Instant::now();
        }
        let budget = if self.decoder.state.terminal && matches!(self.body, LiveBody::Http(_)) {
            // Finished stays buffered until EOF validates the tail. This final
            // progress timestamp cannot be advanced by trailing SSE comments.
            [
                Some(HTTP_TERMINAL_DRAIN_TIMEOUT),
                config.idle_timeout(),
                config.progress_gap_timeout,
            ]
            .into_iter()
            .flatten()
            .min()
        } else if self.progress == 0 {
            config.first_progress_timeout
        } else {
            config.progress_gap_timeout
        }?;
        Some(budget.saturating_sub(self.progress_at.elapsed()))
    }

    fn pop_event(&mut self) -> Option<ModelTurnEvent> {
        if !self.closed && matches!(self.decoder.peek_event(), Some(ModelTurnEvent::Finished(_))) {
            return None;
        }
        self.decoder.pop_event()
    }
}

fn stopped_attempt(context: &ResponsesRequestContext, failure: AttemptFailure) -> LoopError {
    if failure.error.provider_failure().is_some_and(|provider| {
        matches!(provider.upstream.http_status, Some(401 | 403)) && !failure.retryable
    }) {
        local_error(ProviderFailureReason::Authentication)
    } else if !failure.retryable {
        *failure.error
    } else if context.config.resilience.is_none() {
        local_error(ProviderFailureReason::RetryDisabled)
    } else {
        local_error(ProviderFailureReason::RetryExhausted)
    }
}

async fn refresh_authentication(
    context: &mut ResponsesRequestContext,
    cancellation: Option<&TurnCancellation>,
) -> Result<(), LoopError> {
    let binding = context.auth.binding().map(str::to_owned);
    let refreshed = cancellable(
        run_bounded_http(
            context
                .config
                .authentication
                .authenticate(Some(&context.auth)),
            Some(context.config.setup_timeout()),
            context.deadline.as_ref(),
            "OpenAI reauthentication",
        ),
        cancellation,
    )
    .await?
    .map_err(|error| match error {
        HttpError::Timeout {
            operation: "logical request retry budget",
            ..
        } => http_loop_error(error),
        _ => local_error(ProviderFailureReason::Authentication),
    })?;
    if refreshed.binding() != binding.as_deref() {
        return Err(local_error(ProviderFailureReason::Authentication));
    }
    context.auth = refreshed;
    context.refreshed = true;
    Ok(())
}

// A scheduled retry can still be abandoned during backoff, authentication or
// send preflight. Keep the rejection until the next send is actually polled,
// including when the caller cancels by dropping the opening future.
struct PendingHttpAttempt {
    client: Http,
    started_at: Instant,
    cause: Option<RetryCause>,
}

impl Drop for PendingHttpAttempt {
    fn drop(&mut self) {
        if !std::thread::panicking()
            && let Some(RetryCause::HttpRejection(rejection)) = self.cause.take()
        {
            self.client.observe_rejection(self.started_at, rejection);
        }
    }
}

async fn open_live_attempt(
    context: &mut ResponsesRequestContext,
    cancellation: Option<&TurnCancellation>,
) -> Result<LiveAttempt, LoopError> {
    let mut pending = PendingHttpAttempt {
        client: context.client.clone(),
        started_at: context.tracker.started_at,
        cause: None,
    };
    loop {
        let attempt_timeout = context
            .config
            .resilience
            .as_ref()
            .and_then(|config| config.attempt_timeout);
        let attempt_deadline = attempt_timeout.map(LogicalDeadline::new);
        let logical_deadline = context.deadline.clone();
        context.websocket_sent = false;
        let opened_at = Instant::now();
        let open_timeout = Some(context.config.open_timeout());
        let opened = attempt_with_timeout(
            send_live_attempt(context, cancellation, &mut pending.cause),
            open_timeout,
            logical_deadline.as_ref(),
            cancellation,
        )
        .await;
        // Optional inspection must not replace a known rejection and its
        // Retry-After with an opening timeout.
        let mut result = match opened {
            Ok(attempt) => Ok(attempt),
            Err(OpenFailure::Failed(failure)) => Err(failure),
            Err(OpenFailure::Rejected {
                status,
                headers,
                body,
            }) => {
                let remaining = open_timeout.map(|bound| bound.saturating_sub(opened_at.elapsed()));
                let failure =
                    status_failure(context, status, headers, body, remaining, cancellation).await;
                if let Some(RetryCause::HttpRejection(rejection)) = &mut pending.cause
                    && let Some(provider) = failure.error.provider_failure()
                {
                    rejection.error_type = provider.upstream.error_type.diagnostic_label();
                    rejection.classification = provider.upstream.code.diagnostic_label();
                }
                Err(failure)
            }
        };
        if let Err(failure) = &mut result {
            context.note_failure(failure)?;
            if context.websocket_sent {
                // A timeout may interrupt the send after bytes have left the socket.
                failure.retryable = failure.is_transport_failure();
            }
            failure.apply_policy(context.retry_all());
        }
        match result {
            Ok(mut attempt) => {
                attempt.deadline = attempt_deadline;
                attempt.progress_at = opened_at;
                return Ok(attempt);
            }
            Err(failure) if is_unauthorized(&failure.error) && !context.refreshed => {
                context.tracker.scheduled(&failure.error, Duration::ZERO);
                refresh_authentication(context, cancellation).await?;
                if let Some(cause) = pending.cause.clone() {
                    context.observe_retry(Duration::ZERO, cause);
                }
            }
            Err(failure)
                if failure.retryable
                    && context.retries
                        < context
                            .config
                            .resilience
                            .as_ref()
                            .map_or(0, |config| config.max_retries) =>
            {
                let delay = context
                    .config
                    .resilience
                    .as_ref()
                    .expect("retry requires resilience")
                    .retry_delay(context.retries, failure.headers.as_ref());
                if let Some(cause) = pending.cause.clone() {
                    context.observe_retry(delay, cause);
                }
                context.tracker.scheduled(&failure.error, delay);
                context.retries += 1;
                cancellable(
                    run_bounded_http(
                        async {
                            sleep(delay).await;
                            Ok(())
                        },
                        None,
                        context.deadline.as_ref(),
                        "retry backoff",
                    ),
                    cancellation,
                )
                .await?
                .map_err(http_loop_error)?;
                context.tracker.completed_wait(delay);
                // After the one immediate reactive refresh, subsequent 401s
                // consume normal retry slots. Renew the rejected grant only
                // after backoff so the next send starts with fresh credentials.
                if is_unauthorized(&failure.error) {
                    refresh_authentication(context, cancellation).await?;
                }
            }
            Err(failure) => return Err(stopped_attempt(context, failure)),
        }
    }
}

enum OpenFailure {
    Failed(AttemptFailure),
    Rejected {
        status: StatusCode,
        headers: Option<HeaderMap>,
        body: agentkit_http::BodyStream,
    },
}

impl From<AttemptFailure> for OpenFailure {
    fn from(failure: AttemptFailure) -> Self {
        Self::Failed(failure)
    }
}

async fn send_live_attempt(
    context: &mut ResponsesRequestContext,
    cancellation: Option<&TurnCancellation>,
    http_cause: &mut Option<RetryCause>,
) -> Result<LiveAttempt, OpenFailure> {
    deadline_remaining(context.deadline.as_ref())
        .map_err(|error| nonretryable(http_loop_error(error)))?;
    // The transport-neutral request builder only stores the URL string. Reject
    // local endpoint errors before they become counted, retryable transport errors.
    reqwest::Url::parse(&context.config.endpoint)
        .ok()
        .filter(|url| matches!(url.scheme(), "http" | "https") && url.has_host())
        .ok_or_else(|| nonretryable(local_error(ProviderFailureReason::InvalidRequest)))?;
    let mut headers = context.config.headers.clone();
    headers.insert("accept", HeaderValue::from_static("text/event-stream"));
    headers.insert("content-type", HeaderValue::from_static("application/json"));
    if let Some(user_agent) = &context.config.user_agent {
        headers.insert(
            "user-agent",
            HeaderValue::from_str(user_agent)
                .map_err(|_| nonretryable(local_error(ProviderFailureReason::InvalidRequest)))?,
        );
    } else {
        headers
            .entry("user-agent")
            .or_insert(HeaderValue::from_static(concat!(
                "agentkit-provider-openai/",
                env!("CARGO_PKG_VERSION")
            )));
    }
    headers.insert(
        "idempotency-key",
        HeaderValue::from_str(&context.idempotency_key)
            .map_err(|_| local_failure("invalid idempotency key"))?,
    );
    if let Some(originator) = &context.config.originator {
        headers.insert(
            "originator",
            HeaderValue::from_str(originator)
                .map_err(|_| nonretryable(local_error(ProviderFailureReason::InvalidRequest)))?,
        );
    }
    if context.config.profile == OpenAIResponsesProfile::ChatGptPrivate {
        headers.remove(X_CODEX_TURN_STATE);
        headers
            .entry("originator")
            .or_insert(HeaderValue::from_static("agentkit"));
        headers.entry("session-id").or_insert(
            HeaderValue::from_str(
                context
                    .prompt_cache_key
                    .as_deref()
                    .unwrap_or(&context.session_id),
            )
            .map_err(|_| nonretryable(local_error(ProviderFailureReason::InvalidRequest)))?,
        );
        headers.entry("thread-id").or_insert(
            HeaderValue::from_str(&context.session_id)
                .map_err(|_| nonretryable(local_error(ProviderFailureReason::InvalidRequest)))?,
        );
        if let Ok(hint) = HeaderValue::from_str(&format!("model={}", context.config.model)) {
            headers.entry(X_CODEX_ROUTING_HINT).or_insert(hint);
        }
        if let Some(value) = context
            .turn_state
            .lock()
            .map_err(|_| local_failure("turn-state lock poisoned"))?
            .clone()
        {
            headers.insert(X_CODEX_TURN_STATE, value);
        }
    }
    headers.extend(context.auth.headers().clone());
    if context
        .websocket
        .as_ref()
        .is_some_and(|lease| !lease.http_only())
        && let Some(attempt) = websocket::send(context, headers.clone(), http_cause).await?
    {
        return Ok(attempt);
    }
    // Auto: rejected upgrade (426), never a sent response.create.
    let request = context
        .client
        .post(&context.config.endpoint)
        .headers(headers)
        .body(context.body.clone())
        .build()
        .map_err(|error| nonretryable(http_loop_error(error)))?;
    deadline_remaining(context.deadline.as_ref())
        .map_err(|error| nonretryable(http_loop_error(error)))?;
    let response = cancellable(
        async {
            // Count only a polled send, after preflight and cancellation checks.
            context.tracker.count_send();
            *http_cause = Some(RetryCause::Transport);
            let response = context.client.execute(request).await?;
            // Capture headers before cancellation can win the response race.
            if !response.status().is_success() {
                *http_cause = Some(RetryCause::HttpRejection(HttpRejection::from_response(
                    &response,
                )));
            }
            Ok(response)
        },
        cancellation,
    )
    .await
    .map_err(nonretryable)?
    .map_err(|error: HttpError| AttemptFailure {
        // The client refused to send, so nothing upstream failed.
        local: !error.is_retryable_transport(),
        ..transport_failure(error)
    })?;

    let status = response.status();
    if !status.is_success() {
        let headers = retry::rejection_headers(context, status, response.headers());
        return Err(OpenFailure::Rejected {
            status,
            headers,
            body: response.bytes_stream(),
        });
    }
    if response
        .headers()
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| {
            let media_type = value.split(';').next().unwrap_or("").trim();
            !media_type.eq_ignore_ascii_case("text/event-stream")
        })
    {
        return Err(protocol_failure("OpenAI Responses response is not text/event-stream").into());
    }
    if context.config.profile == OpenAIResponsesProfile::ChatGptPrivate
        && let Some(captured) = validated_turn_state_header(response.headers())?
    {
        *context
            .turn_state
            .lock()
            .map_err(|_| local_failure("turn-state lock poisoned"))? = Some(captured);
    }
    let truncated = TruncatedStreamDetector::from_headers(response.headers());
    Ok(LiveAttempt::new(
        LiveBody::Http(response.bytes_stream()),
        truncated,
        ResponsesSseDecoder::with_policy(
            &context.config.model,
            &context.session_id,
            context.config.profile,
            context.config.request_policy.include_encrypted_reasoning,
            context.auth.binding(),
            context.turn_state.clone(),
            context.config.limits,
        ),
    ))
}

async fn status_failure(
    context: &mut ResponsesRequestContext,
    status: StatusCode,
    headers: Option<HeaderMap>,
    mut body: agentkit_http::BodyStream,
    remaining: Option<Duration>,
    cancellation: Option<&TurnCancellation>,
) -> AttemptFailure {
    let config = &context.config;
    let mut upstream = ProviderClassification {
        http_status: Some(status.as_u16()),
        ..ProviderClassification::default()
    };
    let retry_all = context.retry_all();
    let mut retryable = retryable_response_status(status, config.profile);
    // Inspect only bounded structured rejections. A 429 can signal permanent
    // quota exhaustion under the default policy, and a 400 can signal
    // context overflow regardless of policy.
    if config.unbounded() && status == StatusCode::NOT_FOUND {
        retryable = false;
    }
    if retry_all || status == StatusCode::BAD_REQUEST || (config.unbounded() && retryable) {
        let read = async {
            let mut bytes = Zeroizing::new(Vec::new());
            while let Some(chunk) = futures_util::StreamExt::next(&mut body).await {
                let Ok(chunk) = chunk else { return Ok(None) };
                charge_wire_bytes(
                    &mut context.wire_bytes,
                    chunk.len(),
                    config.limits.max_wire_bytes,
                )?;
                let total = bytes.len().saturating_add(chunk.len());
                if total > config.limits.max_attempt_bytes {
                    return Err(local_failure(
                        "Responses rejection exceeds configured attempt byte limit",
                    ));
                }
                if total > 64 * 1024 {
                    return Ok(None);
                }
                bytes.extend_from_slice(&chunk);
            }
            Ok(serde_json::from_slice::<Value>(&bytes).ok())
        };
        let cap = Duration::from_secs(2);
        let timeout = remaining.map_or(cap, |time| time.min(cap));
        match attempt_with_timeout(read, Some(timeout), context.deadline.as_ref(), cancellation)
            .await
        {
            Ok(Some(value)) => upstream = retry::http_classification(&value, status.as_u16()),
            Ok(None) => {}
            Err(failure) if failure.retryable => {} // Optional inspection timed out.
            Err(failure) => return failure,
        }
        retryable &= transient_upstream(upstream);
    }
    AttemptFailure {
        error: Box::new(provider_error(ProviderFailureReason::HttpStatus, upstream)),
        retryable,
        local: false,
        headers,
    }
}

fn transient_upstream(upstream: ProviderClassification) -> bool {
    use UpstreamErrorKind::*;
    let kinds = [upstream.error_type, upstream.code];
    if kinds.iter().any(|kind| {
        matches!(
            kind,
            AuthenticationError
                | InvalidApiKey
                | InvalidAuthentication
                | Unauthorized
                | InvalidRequestError
                | PermissionDenied
                | InsufficientQuota
                | ContentPolicyViolation
                | ContextLengthExceeded
        )
    }) {
        return false;
    }
    if let Some(status) = upstream.http_status {
        return matches!(status, 408 | 425 | 429 | 500 | 502 | 503 | 504 | 529);
    }
    kinds.iter().any(|kind| {
        matches!(
            kind,
            ServiceUnavailableError
                | ServerIsOverloaded
                | ServerError
                | RateLimitError
                | RateLimitExceeded
                | TemporarilyUnavailable
        )
    })
}

fn retryable_response_status(status: StatusCode, profile: OpenAIResponsesProfile) -> bool {
    is_retryable_status(status)
        || (profile == OpenAIResponsesProfile::ChatGptPrivate
            && matches!(status.as_u16(), 404 | 529))
}

fn attempt_timeout_failure(_timeout: Duration) -> AttemptFailure {
    AttemptFailure {
        error: Box::new(local_error(ProviderFailureReason::AttemptTimeout)),
        retryable: true,
        local: false,
        headers: None,
    }
}

async fn attempt_with_timeout<F, T, E>(
    future: F,
    timeout: Option<Duration>,
    deadline: Option<&LogicalDeadline>,
    cancellation: Option<&TurnCancellation>,
) -> Result<T, E>
where
    E: From<AttemptFailure>,
    F: Future<Output = Result<T, E>>,
{
    let timed = async {
        let remaining = match deadline_remaining(deadline) {
            Ok(value) => value,
            Err(error) => return Err(nonretryable(http_loop_error(error)).into()),
        };
        let timeout = match (timeout, remaining) {
            (Some(operation), Some(remaining)) => operation.min(remaining),
            (Some(operation), None) => operation,
            (None, Some(remaining)) => remaining,
            (None, None) => return future.await,
        };
        let budget_limited = remaining.is_some_and(|remaining| timeout == remaining);
        futures_util::pin_mut!(future);
        let timer = sleep(timeout);
        futures_util::pin_mut!(timer);
        match select(timer, future).await {
            Either::Right((result, _)) => {
                deadline_remaining(deadline)
                    .map_err(|error| nonretryable(http_loop_error(error)))?;
                result
            }
            Either::Left((_, _)) if budget_limited => {
                Err(nonretryable(http_loop_error(HttpError::Timeout {
                    operation: "logical request retry budget",
                    timeout: deadline.expect("budget timeout has deadline").budget,
                }))
                .into())
            }
            Either::Left((_, _)) => Err(attempt_timeout_failure(timeout).into()),
        }
    };
    match cancellable(timed, cancellation).await {
        Ok(result) => result,
        Err(error) => Err(AttemptFailure {
            error: Box::new(error),
            retryable: false,
            local: true,
            headers: None,
        }
        .into()),
    }
}

struct ResponsesSseDecoder {
    buffer: Zeroizing<Vec<u8>>,
    buffer_start: usize,
    scan_pos: usize,
    received: usize,
    request_rejected: bool,
    previous_response_missing: Option<String>,
    max_attempt_bytes: usize,
    state: ResponsesState,
}

impl ResponsesSseDecoder {
    #[cfg(test)]
    fn new(model: &str, session_id: &str) -> Self {
        Self::with_policy(
            model,
            session_id,
            OpenAIResponsesProfile::Public,
            true,
            Some("test-authentication-binding"),
            Arc::new(Mutex::new(None)),
            OpenAIResponsesLimits::default(),
        )
    }

    fn with_policy(
        model: &str,
        session_id: &str,
        profile: OpenAIResponsesProfile,
        require_encrypted_reasoning: bool,
        authentication_binding: Option<&str>,
        turn_state: Arc<Mutex<Option<HeaderValue>>>,
        limits: OpenAIResponsesLimits,
    ) -> Self {
        Self {
            buffer: Zeroizing::new(Vec::new()),
            buffer_start: 0,
            scan_pos: 0,
            received: 0,
            request_rejected: false,
            previous_response_missing: None,
            max_attempt_bytes: limits.max_attempt_bytes,
            state: ResponsesState::new(
                model,
                session_id,
                profile,
                require_encrypted_reasoning,
                authentication_binding,
                turn_state,
                limits,
            ),
        }
    }

    fn push(&mut self, bytes: &[u8]) -> Result<(), AttemptFailure> {
        self.received = self.received.saturating_add(bytes.len());
        if self.received > self.max_attempt_bytes {
            return Err(local_failure(
                "Responses SSE attempt exceeds configured byte limit",
            ));
        }
        if self.buffer_start == self.buffer.len() {
            self.buffer.clear();
            self.buffer_start = 0;
            self.scan_pos = 0;
        } else if self.buffer_start != 0
            && ((self.buffer_start >= 4096 && self.buffer_start >= self.buffer.len() / 2)
                || (self.buffer.len().saturating_add(bytes.len()) > self.buffer.capacity()
                    && (self.buffer.len() - self.buffer_start).saturating_add(bytes.len())
                        <= self.buffer.capacity())
                || self.buffer.len().saturating_add(bytes.len()) > self.max_attempt_bytes)
        {
            let len = self.buffer.len();
            let remaining = len - self.buffer_start;
            self.buffer.copy_within(self.buffer_start..len, 0);
            self.buffer[remaining..len].zeroize();
            self.buffer.truncate(remaining);
            self.scan_pos = self.scan_pos.saturating_sub(self.buffer_start);
            self.buffer_start = 0;
        }
        zeroizing_extend(&mut self.buffer, bytes, self.max_attempt_bytes)?;
        self.process_pending()
    }

    fn consume_next_frame(&mut self) -> Result<bool, AttemptFailure> {
        let Some((end, delimiter)) = find_frame_end(&self.buffer, self.buffer_start, self.scan_pos)
        else {
            self.scan_pos = self.buffer.len();
            if self.buffer.len().saturating_sub(self.buffer_start) > self.max_attempt_bytes {
                return Err(local_failure(
                    "Responses SSE event exceeds configured byte limit",
                ));
            }
            return Ok(false);
        };
        let start = self.buffer_start;
        if end - start > self.max_attempt_bytes {
            return Err(local_failure(
                "Responses SSE event exceeds configured byte limit",
            ));
        }
        let next_start = end + delimiter;
        self.buffer_start = next_start;
        self.scan_pos = next_start;
        let result = consume_frame_slice(
            &self.buffer[start..end],
            &mut self.state,
            &mut self.request_rejected,
            &mut self.previous_response_missing,
        );
        self.buffer[start..next_start].zeroize();
        result?;
        Ok(true)
    }

    fn process_pending(&mut self) -> Result<(), AttemptFailure> {
        while (self.state.events.is_empty() || self.state.terminal) && self.consume_next_frame()? {}
        Ok(())
    }

    #[cfg(test)]
    fn process_all_pending(&mut self) -> Result<(), AttemptFailure> {
        while self.consume_next_frame()? {}
        Ok(())
    }

    fn peek_event(&self) -> Option<&ModelTurnEvent> {
        self.state.events.front()
    }

    fn pop_event(&mut self) -> Option<ModelTurnEvent> {
        self.state.events.pop_front()
    }

    fn finish_live(&mut self) -> Result<(), AttemptFailure> {
        if self.buffer_start != self.buffer.len() {
            return Err(AttemptFailure {
                error: Box::new(LoopError::Provider(
                    "Responses SSE closed with a partial event".into(),
                )),
                retryable: true,
                local: false,
                headers: None,
            });
        }
        self.state.validate_finished()
    }

    #[cfg(test)]
    fn finish(mut self) -> Result<VecDeque<ModelTurnEvent>, AttemptFailure> {
        self.process_all_pending()?;
        if self.buffer_start != self.buffer.len() {
            return Err(AttemptFailure {
                error: Box::new(LoopError::Provider(
                    "Responses SSE closed with a partial event".into(),
                )),
                retryable: true,
                local: false,
                headers: None,
            });
        }
        self.state.finish()
    }

    #[cfg(test)]
    fn push_json(&mut self, bytes: &[u8]) -> Result<(), AttemptFailure> {
        self.push_json_with_observer(bytes, |_, _, _| {})
    }

    fn charge_websocket_bytes(&mut self, bytes: usize) -> Result<(), AttemptFailure> {
        self.received = self.received.saturating_add(bytes);
        if self.received > self.max_attempt_bytes {
            return Err(local_failure(
                "Responses WebSocket attempt exceeds byte limit",
            ));
        }
        Ok(())
    }

    fn push_json_with_observer(
        &mut self,
        bytes: &[u8],
        observer: impl FnOnce(&str, &Value, &ResponsesState),
    ) -> Result<(), AttemptFailure> {
        self.charge_websocket_bytes(bytes.len())?;
        consume_json_into(
            bytes,
            None,
            &mut self.state,
            &mut self.request_rejected,
            &mut self.previous_response_missing,
            observer,
        )
    }
}

fn consume_frame_slice(
    frame: &[u8],
    state: &mut ResponsesState,
    request_rejected: &mut bool,
    previous_response_missing: &mut Option<String>,
) -> Result<(), AttemptFailure> {
    let text = std::str::from_utf8(frame)
        .map_err(|_| protocol_failure("Responses SSE event is not UTF-8"))?;
    let mut event = None;
    let mut first_data: Option<&str> = None;
    let mut extra_lines: Vec<&str> = Vec::new();
    for raw in text.lines() {
        let line = raw.trim_end_matches('\r');
        if line.starts_with(':') || line.is_empty() {
            continue;
        }
        let (field, value) = line.split_once(':').unwrap_or((line, ""));
        let value = value.strip_prefix(' ').unwrap_or(value);
        match field {
            "event" => event = Some(value),
            "data" => {
                if first_data.is_none() {
                    first_data = Some(value);
                } else {
                    extra_lines.push(value);
                }
            }
            "id" | "retry" => {}
            _ => {}
        }
    }
    let Some(first) = first_data else {
        return Ok(());
    };
    let joined: Option<Zeroizing<String>> = if extra_lines.is_empty() {
        None
    } else {
        let total_len = first.len() + extra_lines.iter().map(|line| 1 + line.len()).sum::<usize>();
        let mut buf = Zeroizing::new(String::with_capacity(total_len));
        buf.push_str(first);
        for line in extra_lines {
            buf.push('\n');
            buf.push_str(line);
        }
        Some(buf)
    };
    let payload: &[u8] = match joined.as_ref() {
        Some(buf) => {
            if buf.as_str() == "[DONE]" {
                return Err(protocol_failure(
                    "Responses SSE used an unsupported terminal marker",
                ));
            }
            buf.as_bytes()
        }
        None => {
            if first == "[DONE]" {
                return Err(protocol_failure(
                    "Responses SSE used an unsupported terminal marker",
                ));
            }
            first.as_bytes()
        }
    };
    consume_json_into(
        payload,
        event,
        state,
        request_rejected,
        previous_response_missing,
        |_, _, _| {},
    )
}

struct BorrowedStr<'a>(std::borrow::Cow<'a, str>);

impl<'a> BorrowedStr<'a> {
    fn as_str(&self) -> &str {
        self.0.as_ref()
    }
}

impl<'de: 'a, 'a> serde::Deserialize<'de> for BorrowedStr<'a> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = BorrowedStr<'de>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a string")
            }
            fn visit_borrowed_str<E: serde::de::Error>(
                self,
                v: &'de str,
            ) -> Result<Self::Value, E> {
                Ok(BorrowedStr(std::borrow::Cow::Borrowed(v)))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(BorrowedStr(std::borrow::Cow::Owned(v.to_owned())))
            }
            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(BorrowedStr(std::borrow::Cow::Owned(v)))
            }
        }
        deserializer.deserialize_str(Visitor)
    }
}

struct ValidJson;

impl<'de> serde::Deserialize<'de> for ValidJson {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = ValidJson;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("any valid JSON value")
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(ValidJson)
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(ValidJson)
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(ValidJson)
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(ValidJson)
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(ValidJson)
            }
            fn visit_borrowed_str<E>(self, _: &'de str) -> Result<Self::Value, E> {
                Ok(ValidJson)
            }
            fn visit_string<E>(self, _: String) -> Result<Self::Value, E> {
                Ok(ValidJson)
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(ValidJson)
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(ValidJson)
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                while seq.next_element::<ValidJson>()?.is_some() {}
                Ok(ValidJson)
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                while map.next_entry::<ValidJson, ValidJson>()?.is_some() {}
                Ok(ValidJson)
            }
        }
        deserializer.deserialize_any(Visitor)
    }
}

fn is_fast_delta_kind(kind: &str) -> bool {
    matches!(
        kind,
        "response.output_text.delta"
            | "response.refusal.delta"
            | "response.reasoning_summary_text.delta"
            | "response.function_call_arguments.delta"
    )
}

struct FastDeltaEvent<'a> {
    kind: BorrowedStr<'a>,
    sequence_number: Option<u64>,
    item_id: Option<BorrowedStr<'a>>,
    output_index: Option<u64>,
    content_index: Option<u64>,
    summary_index: Option<u64>,
    delta: Option<BorrowedStr<'a>>,
}

impl<'de: 'a, 'a> serde::Deserialize<'de> for FastDeltaEvent<'a> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = FastDeltaEvent<'de>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a Responses delta event object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut kind: Option<BorrowedStr<'de>> = None;
                let mut sequence_number: Option<u64> = None;
                let mut item_id: Option<BorrowedStr<'de>> = None;
                let mut output_index: Option<u64> = None;
                let mut content_index: Option<u64> = None;
                let mut summary_index: Option<u64> = None;
                let mut delta: Option<BorrowedStr<'de>> = None;
                while let Some(key) = map.next_key::<BorrowedStr<'de>>()? {
                    match key.as_str() {
                        "type" => {
                            let parsed: BorrowedStr<'de> = map.next_value()?;
                            if !is_fast_delta_kind(parsed.as_str()) {
                                // Bail before scanning large lifecycle payloads on fallback events.
                                return Err(serde::de::Error::custom("fallback"));
                            }
                            kind = Some(parsed);
                        }
                        // Explicit `null` must fail so Value path rejects non-u64 sequence_number.
                        "sequence_number" => sequence_number = Some(map.next_value::<u64>()?),
                        "item_id" => item_id = map.next_value()?,
                        "output_index" => output_index = map.next_value()?,
                        "content_index" => content_index = map.next_value()?,
                        "summary_index" => summary_index = map.next_value()?,
                        "delta" => delta = map.next_value()?,
                        _ => {
                            map.next_value::<ValidJson>()?;
                        }
                    }
                }
                let kind = kind.ok_or_else(|| serde::de::Error::missing_field("type"))?;
                Ok(FastDeltaEvent {
                    kind,
                    sequence_number,
                    item_id,
                    output_index,
                    content_index,
                    summary_index,
                    delta,
                })
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

fn consume_json_into(
    data: &[u8],
    event: Option<&str>,
    state: &mut ResponsesState,
    request_rejected: &mut bool,
    previous_response_missing: &mut Option<String>,
    observer: impl FnOnce(&str, &Value, &ResponsesState),
) -> Result<(), AttemptFailure> {
    if event.is_none_or(is_fast_delta_kind)
        && let Ok(fast) = serde_json::from_slice::<FastDeltaEvent<'_>>(data)
    {
        if event.is_some_and(|name| name != fast.kind.as_str()) {
            return Err(protocol_failure("Responses SSE event name/type mismatch"));
        }
        if let (Some(item_id), Some(output_index), Some(delta)) =
            (fast.item_id, fast.output_index, fast.delta)
        {
            let sub_index = match fast.kind.as_str() {
                "response.reasoning_summary_text.delta" => fast.summary_index,
                "response.output_text.delta" | "response.refusal.delta" => fast.content_index,
                "response.function_call_arguments.delta" => Some(output_index),
                _ => None,
            };
            if let Some(sub_index) = sub_index {
                *previous_response_missing = None;
                return state.consume_fast_delta(
                    fast.kind.as_str(),
                    fast.sequence_number,
                    item_id.as_str(),
                    output_index,
                    sub_index,
                    delta.as_str(),
                );
            }
        }
    }

    let mut value: Value = serde_json::from_slice(data)
        .map_err(|_| protocol_failure("Responses SSE data is malformed JSON"))?;
    let kind = value
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| protocol_failure("Responses SSE event omitted type"))?
        .to_owned();
    if event.is_some_and(|name| name != kind) {
        zeroize_encrypted_content(&mut value);
        return Err(protocol_failure("Responses SSE event name/type mismatch"));
    }
    *previous_response_missing = None;
    let mut result = state.consume(&kind, &value);
    if result.is_ok()
        && matches!(
            kind.as_str(),
            "response.completed" | "response.output_item.done"
        )
    {
        observer(&kind, &value, state);
    }
    if kind == "error"
        && let Err(failure) = &mut result
        && failure
            .error
            .provider_failure()
            .is_some_and(|failure| failure.reason == ProviderFailureReason::ResponseFailed)
    {
        // Only a validated rejection may authorize recovery, never a sequence
        // or lifecycle protocol failure containing an error-shaped payload.
        let error = value.get("error").unwrap_or(&value);
        if !state.created
            && value
                .get("status")
                .or_else(|| value.get("status_code"))
                .and_then(Value::as_u64)
                == Some(400)
            && error.get("type").and_then(Value::as_str) == Some("invalid_request_error")
            && error
                .get("param")
                .is_none_or(|param| param == "previous_response_id")
            && error
                .get("code")
                .or_else(|| value.get("code"))
                .and_then(Value::as_str)
                == Some("previous_response_not_found")
        {
            // https://developers.openai.com/api/docs/guides/websocket-mode#errors-to-handle
            // The code alone is uncorrelated on a reused socket. Extract only
            // the bounded ID from the provider's precise rejection message;
            // never retain or expose arbitrary provider message text.
            *previous_response_missing = error
                .get("message")
                .and_then(Value::as_str)
                .and_then(|message| message.strip_prefix("Previous response with id '"))
                .and_then(|message| message.strip_suffix("' not found."))
                .filter(|id| !id.is_empty() && id.len() <= 512)
                .map(str::to_owned);
        }
        if let Some(status) = value
            .get("status")
            .or_else(|| value.get("status_code"))
            .and_then(Value::as_u64)
            .and_then(|s| u16::try_from(s).ok())
            .and_then(|s| StatusCode::from_u16(s).ok())
        {
            // A wrapped HTTP error before response.created is an explicit
            // request rejection. A failure of an accepted response is not.
            *request_rejected = !state.created && !status.is_success();
            let mut classification = stream_classification(&value, &kind);
            classification.http_status = Some(status.as_u16());
            *failure.error = provider_error(ProviderFailureReason::ResponseFailed, classification);
            failure.retryable = !terminal_stream_rejection(classification)
                && retryable_response_status(status, state.profile);
        } else if !state.created && rejects_credential(stream_classification(&value, &kind)) {
            *request_rejected = true;
        }
        if let Some(headers) = value.get("headers").and_then(Value::as_object) {
            let mut parsed = HeaderMap::new();
            for name in ["retry-after", "retry-after-ms"] {
                if let Some(value) = headers
                    .get(name)
                    .and_then(Value::as_str)
                    .and_then(|v| HeaderValue::from_str(v).ok())
                {
                    parsed.insert(name, value);
                }
            }
            failure.headers = retry_headers(&parsed);
        }
    }
    zeroize_encrypted_content(&mut value);
    result
}

struct PartAccumulator {
    id: PartId,
    text: String,
}

struct OutputItemState {
    output_index: u64,
    item_type: Option<&'static str>,
    done: bool,
    argument_done: bool,
    function_arguments: Option<String>,
    blanks: blanks::BlankRun,
    content_added: BTreeSet<u64>,
    content_done: BTreeSet<u64>,
    summary_added: BTreeSet<u64>,
    summary_done: BTreeSet<u64>,
    text: BTreeMap<u64, PartAccumulator>,
    reasoning: BTreeMap<u64, PartAccumulator>,
}

impl OutputItemState {
    fn new(output_index: u64, item_type: Option<&'static str>) -> Self {
        Self {
            output_index,
            item_type,
            done: false,
            argument_done: false,
            function_arguments: None,
            blanks: blanks::BlankRun::default(),
            content_added: BTreeSet::new(),
            content_done: BTreeSet::new(),
            summary_added: BTreeSet::new(),
            summary_done: BTreeSet::new(),
            text: BTreeMap::new(),
            reasoning: BTreeMap::new(),
        }
    }
}

struct ResponsesState {
    requested_model: String,
    profile: OpenAIResponsesProfile,
    limits: OpenAIResponsesLimits,
    session_id: String,
    authentication_binding: Option<String>,
    turn_state: Arc<Mutex<Option<HeaderValue>>>,
    require_encrypted_reasoning: bool,
    sequence: Option<u64>,
    created: bool,
    /// The provider ended this response, whether or not its output is valid.
    completed: bool,
    /// A tool call stopped making sense and was cut off. Only a new sample can help.
    runaway: bool,
    terminal: bool,
    response_id: Option<String>,
    response_model: Option<String>,
    events: VecDeque<ModelTurnEvent>,
    output: BTreeMap<u64, Item>,
    items: BTreeMap<String, OutputItemState>,
    seen_indices: BTreeSet<u64>,
    seen_call_ids: BTreeSet<String>,
    usage: Option<Usage>,
    finish_reason: Option<FinishReason>,
    provider_finish_reason: Option<String>,
    tool_call: bool,
    next_media: usize,
    progress: u64,
}

impl ResponsesState {
    fn new(
        model: &str,
        session_id: &str,
        profile: OpenAIResponsesProfile,
        require_encrypted_reasoning: bool,
        authentication_binding: Option<&str>,
        turn_state: Arc<Mutex<Option<HeaderValue>>>,
        limits: OpenAIResponsesLimits,
    ) -> Self {
        Self {
            requested_model: model.to_owned(),
            profile,
            limits,
            session_id: session_id.to_owned(),
            authentication_binding: authentication_binding.map(str::to_owned),
            turn_state,
            require_encrypted_reasoning,
            sequence: None,
            created: false,
            completed: false,
            runaway: false,
            terminal: false,
            response_id: None,
            response_model: None,
            events: VecDeque::new(),
            output: BTreeMap::new(),
            items: BTreeMap::new(),
            seen_indices: BTreeSet::new(),
            seen_call_ids: BTreeSet::new(),
            usage: None,
            finish_reason: None,
            provider_finish_reason: None,
            tool_call: false,
            next_media: 0,
            progress: 0,
        }
    }

    fn begin_event(
        &mut self,
        counts_as_progress: bool,
        sequence: Option<u64>,
    ) -> Result<(), AttemptFailure> {
        if self.terminal {
            return Err(protocol_failure(
                "Responses event followed a terminal event",
            ));
        }
        if counts_as_progress {
            self.progress = self.progress.saturating_add(1);
        }
        if let Some(sequence) = sequence {
            if self
                .sequence
                .is_some_and(|last| last.checked_add(1) != Some(sequence))
            {
                return Err(protocol_failure(
                    "Responses SSE sequence is duplicate or out of order",
                ));
            }
            self.sequence = Some(sequence);
        }
        Ok(())
    }

    fn apply_text_delta(
        &mut self,
        id: &str,
        output_index: u64,
        sub_index: u64,
        delta: Option<&str>,
        reasoning: bool,
    ) -> Result<(), AttemptFailure> {
        let limits = self.limits;
        let item = validated_item_mut(
            self.created,
            &mut self.items,
            limits,
            id,
            output_index,
            sub_index,
        )?;
        let added = if reasoning {
            &item.summary_added
        } else {
            &item.content_added
        };
        if !added.contains(&sub_index) {
            return Err(protocol_failure(
                "Responses text delta preceded content-part add",
            ));
        }
        let delta = bounded_text(
            delta,
            limits.max_text_bytes,
            "Responses text delta is missing",
        )?;
        let target = if reasoning {
            &mut item.reasoning
        } else {
            &mut item.text
        };
        append_part(
            target,
            id,
            sub_index,
            delta,
            if reasoning {
                PartKind::Reasoning
            } else {
                PartKind::Text
            },
            &mut self.events,
            limits,
        )
    }

    fn apply_arguments_delta(
        &mut self,
        id: &str,
        output_index: u64,
        delta: Option<&str>,
    ) -> Result<(), AttemptFailure> {
        let limits = self.limits;
        let item = validated_item_mut(
            self.created,
            &mut self.items,
            limits,
            id,
            output_index,
            output_index,
        )?;
        if item
            .item_type
            .is_some_and(|item_kind| item_kind != "function_call")
        {
            return Err(protocol_failure(
                "function arguments referred to a non-call item",
            ));
        }
        let delta = bounded_text(
            delta,
            limits.max_text_bytes,
            "Responses text delta is missing",
        )?;
        let entry = item.function_arguments.get_or_insert_with(String::new);
        if entry.len().saturating_add(delta.len()) > limits.max_text_bytes {
            return Err(local_failure(
                "Responses output exceeds configured text bounds",
            ));
        }
        entry.push_str(delta);
        if item.blanks.is_runaway(delta) {
            self.runaway = true;
            return Err(AttemptFailure {
                error: Box::new(local_error(ProviderFailureReason::ResponseFailed)),
                retryable: true,
                local: false,
                headers: None,
            });
        }
        Ok(())
    }

    fn consume_fast_delta(
        &mut self,
        kind: &str,
        sequence: Option<u64>,
        item_id: &str,
        output_index: u64,
        sub_index: u64,
        delta: &str,
    ) -> Result<(), AttemptFailure> {
        self.begin_event(true, sequence)?;
        if kind == "response.function_call_arguments.delta" {
            self.apply_arguments_delta(item_id, output_index, Some(delta))
        } else {
            self.apply_text_delta(
                item_id,
                output_index,
                sub_index,
                Some(delta),
                kind == "response.reasoning_summary_text.delta",
            )
        }
    }

    fn consume(&mut self, kind: &str, value: &Value) -> Result<(), AttemptFailure> {
        let counts_as_progress = kind.starts_with("response.")
            && !matches!(
                kind,
                "response.queued" | "response.in_progress" | "response.metadata"
            );
        let sequence = match value.get("sequence_number") {
            Some(sequence) => Some(sequence.as_u64().ok_or_else(|| {
                protocol_failure("Responses SSE sequence is not an unsigned integer")
            })?),
            None => None,
        };
        self.begin_event(counts_as_progress, sequence)?;

        match kind {
            "response.created" => self.created(value),
            "response.in_progress" => {
                self.require_created()?;
                self.observe_response(value.get("response"), "response.in_progress")
            }
            "response.output_item.added" => self.output_item_added(value),
            "response.content_part.added" => self.section_added(value, false),
            "response.content_part.done" => self.section_done(value, false),
            "response.reasoning_summary_part.added" => self.section_added(value, true),
            "response.reasoning_summary_part.done" => self.section_done(value, true),
            "response.output_text.delta" | "response.refusal.delta" => {
                self.text_delta(value, false)
            }
            "response.reasoning_summary_text.delta" => self.text_delta(value, true),
            "response.output_text.done" | "response.refusal.done" => self.text_done(value, false),
            "response.reasoning_summary_text.done" => self.text_done(value, true),
            "response.function_call_arguments.delta" => self.arguments_delta(value),
            "response.function_call_arguments.done" => self.arguments_done(value),
            "response.output_item.done" => self.output_item_done(value),
            "response.completed" => self.complete(value, FinishReason::Completed),
            "response.incomplete" => self.incomplete(value),
            "response.failed" | "error" => {
                self.require_created_if_response_event(kind)?;
                if kind == "response.failed" {
                    if let Some(id) = value.pointer("/response/id") {
                        let id = bounded_id(Some(id))?;
                        if self.response_id.as_deref() != Some(id) {
                            return Err(protocol_failure(
                                "response.failed changed the response ID",
                            ));
                        }
                    }
                    if let Some(model) = value.pointer("/response/model") {
                        let model = bounded_id(Some(model))?;
                        if self
                            .response_model
                            .as_deref()
                            .is_some_and(|expected| expected != model)
                        {
                            return Err(protocol_failure(
                                "response.failed changed the response model",
                            ));
                        }
                    }
                }
                let retryable = stream_failure_retryable(self.profile, value, kind);
                Err(AttemptFailure {
                    error: Box::new(provider_error(
                        ProviderFailureReason::ResponseFailed,
                        stream_classification(value, kind),
                    )),
                    retryable,
                    local: false,
                    headers: None,
                })
            }
            "keepalive" => Ok(()),
            "codex.response.metadata" => {
                if let Some(captured) = responses_turn_state(value)? {
                    *self
                        .turn_state
                        .lock()
                        .map_err(|_| local_failure("turn-state lock poisoned"))? = Some(captured);
                }
                Ok(())
            }
            "response.metadata" => {
                self.require_created()?;
                if let Some(response) = value.get("response") {
                    self.observe_response(Some(response), "response.metadata")?;
                }
                if let Some(captured) = responses_turn_state(value)? {
                    *self
                        .turn_state
                        .lock()
                        .map_err(|_| local_failure("turn-state lock poisoned"))? = Some(captured);
                }
                Ok(())
            }
            _ if self.profile == OpenAIResponsesProfile::ChatGptPrivate => Ok(()),
            _ => Err(protocol_failure("unsupported Responses SSE event kind")),
        }
    }

    fn created(&mut self, value: &Value) -> Result<(), AttemptFailure> {
        if self.created {
            return Err(protocol_failure("duplicate response.created"));
        }
        self.created = true;
        self.observe_response(value.get("response"), "response.created")?;
        if self.response_id.is_none() {
            return Err(protocol_failure("response.created omitted response ID"));
        }
        Ok(())
    }

    fn require_created(&self) -> Result<(), AttemptFailure> {
        if self.created {
            Ok(())
        } else {
            Err(protocol_failure(
                "Responses event preceded response.created",
            ))
        }
    }

    fn require_created_if_response_event(&self, kind: &str) -> Result<(), AttemptFailure> {
        if kind == "response.failed" {
            self.require_created()
        } else {
            Ok(())
        }
    }

    fn observe_response(
        &mut self,
        response: Option<&Value>,
        event: &str,
    ) -> Result<(), AttemptFailure> {
        let response = response
            .and_then(Value::as_object)
            .ok_or_else(|| protocol_failure("Responses lifecycle event omitted response"))?;
        let id = bounded_id(response.get("id"))?;
        if self
            .response_id
            .as_deref()
            .is_some_and(|expected| expected != id)
        {
            return Err(protocol_failure(
                "Responses lifecycle event changed response ID",
            ));
        }
        self.response_id.get_or_insert_with(|| id.to_owned());
        if let Some(model) = response.get("model") {
            let model = bounded_id(Some(model))?;
            if self
                .response_model
                .as_deref()
                .is_some_and(|expected| expected != model)
            {
                return Err(protocol_failure(
                    "Responses lifecycle event changed response model",
                ));
            }
            self.response_model.get_or_insert_with(|| model.to_owned());
        }
        let _ = event;
        Ok(())
    }

    fn output_item_added(&mut self, value: &Value) -> Result<(), AttemptFailure> {
        self.require_created()?;
        let item = value
            .get("item")
            .and_then(Value::as_object)
            .ok_or_else(|| protocol_failure("output_item.added omitted item"))?;
        let id = bounded_id(item.get("id"))?;
        let index = nonnegative(value, "output_index", self.limits.max_items)?;
        let kind = match item.get("type").and_then(Value::as_str) {
            None => None,
            Some("message") => Some("message"),
            Some("reasoning") => Some("reasoning"),
            Some("function_call") => Some("function_call"),
            Some("image_generation_call") => Some("image_generation_call"),
            Some(_) => return Err(protocol_failure("unsupported Responses output item")),
        };
        if self.items.contains_key(id) {
            return Err(protocol_failure("duplicate output item ID"));
        }
        if !self.seen_indices.insert(index) {
            return Err(protocol_failure("duplicate output item index"));
        }
        self.items
            .insert(id.to_owned(), OutputItemState::new(index, kind));
        Ok(())
    }

    fn event_item<'a>(
        &self,
        value: &'a Value,
        index_field: &str,
    ) -> Result<(&'a str, u64, u64), AttemptFailure> {
        self.require_created()?;
        let id = bounded_id(value.get("item_id"))?;
        let output_index = nonnegative(value, "output_index", self.limits.max_items)?;
        if self.items.get(id).map(|item| item.output_index) != Some(output_index) {
            return Err(protocol_failure(
                "content event refers to an unknown or inconsistent output item",
            ));
        }
        Ok((
            id,
            output_index,
            nonnegative(value, index_field, self.limits.max_items)?,
        ))
    }

    fn section_added(&mut self, value: &Value, reasoning: bool) -> Result<(), AttemptFailure> {
        let field = if reasoning {
            "summary_index"
        } else {
            "content_index"
        };
        let (id, _, sub_index) = self.event_item(value, field)?;
        let expected_type = if reasoning {
            "summary_text"
        } else {
            "output_text"
        };
        let part = value
            .get("part")
            .and_then(Value::as_object)
            .ok_or_else(|| protocol_failure("content-part add omitted part"))?;
        let part_type = part.get("type").and_then(Value::as_str);
        let supported =
            part_type == Some(expected_type) || (!reasoning && part_type == Some("refusal"));
        if !supported {
            return Err(protocol_failure("unsupported Responses content part"));
        }
        let item = self.items.get_mut(id).expect("validated event item");
        let set = if reasoning {
            &mut item.summary_added
        } else {
            &mut item.content_added
        };
        if !set.insert(sub_index) {
            return Err(protocol_failure("duplicate Responses content-part add"));
        }
        Ok(())
    }

    fn section_done(&mut self, value: &Value, reasoning: bool) -> Result<(), AttemptFailure> {
        let field = if reasoning {
            "summary_index"
        } else {
            "content_index"
        };
        let (id, _, sub_index) = self.event_item(value, field)?;
        let expected_type = if reasoning {
            "summary_text"
        } else {
            "output_text"
        };
        let part = value
            .get("part")
            .and_then(Value::as_object)
            .ok_or_else(|| protocol_failure("content-part done omitted part"))?;
        let part_type = part.get("type").and_then(Value::as_str);
        let supported =
            part_type == Some(expected_type) || (!reasoning && part_type == Some("refusal"));
        if !supported {
            return Err(protocol_failure(
                "unsupported completed Responses content part",
            ));
        }
        let item = self.items.get_mut(id).expect("validated event item");
        let (added, done) = if reasoning {
            (&item.summary_added, &mut item.summary_done)
        } else {
            (&item.content_added, &mut item.content_done)
        };
        if !added.contains(&sub_index) || !done.insert(sub_index) {
            return Err(protocol_failure(
                "Responses content part completed without add or twice",
            ));
        }
        Ok(())
    }

    fn text_delta(&mut self, value: &Value, reasoning: bool) -> Result<(), AttemptFailure> {
        let field = if reasoning {
            "summary_index"
        } else {
            "content_index"
        };
        let (id, output_index, sub_index) = self.event_item(value, field)?;
        self.apply_text_delta(
            id,
            output_index,
            sub_index,
            value.get("delta").and_then(Value::as_str),
            reasoning,
        )
    }

    fn text_done(&mut self, value: &Value, reasoning: bool) -> Result<(), AttemptFailure> {
        let field = if reasoning {
            "summary_index"
        } else {
            "content_index"
        };
        let (id, _, sub_index) = self.event_item(value, field)?;
        let item = self.items.get(id).expect("validated event item");
        let added = if reasoning {
            &item.summary_added
        } else {
            &item.content_added
        };
        if !added.contains(&sub_index) {
            return Err(protocol_failure(
                "Responses text done preceded content-part add",
            ));
        }
        if let Some(completed) = value.get("text").or_else(|| value.get("refusal")) {
            let completed = bounded_text(
                completed.as_str(),
                self.limits.max_text_bytes,
                "Responses completed text is not a string",
            )?;
            let target = if reasoning {
                &item.reasoning
            } else {
                &item.text
            };
            if target
                .get(&sub_index)
                .is_some_and(|streamed| streamed.text != completed)
            {
                return Err(protocol_failure(
                    "Responses text done changed streamed content",
                ));
            }
        }
        Ok(())
    }

    fn arguments_delta(&mut self, value: &Value) -> Result<(), AttemptFailure> {
        let (id, output_index, _) = self.event_item(value, "output_index")?;
        self.apply_arguments_delta(id, output_index, value.get("delta").and_then(Value::as_str))
    }

    fn arguments_done(&mut self, value: &Value) -> Result<(), AttemptFailure> {
        let id = bounded_id(value.get("item_id"))?;
        let output_index = nonnegative(value, "output_index", self.limits.max_items)?;
        let Some(item) = self.items.get_mut(id) else {
            return Err(protocol_failure(
                "function arguments done is inconsistent or duplicate",
            ));
        };
        if item.output_index != output_index || item.argument_done {
            return Err(protocol_failure(
                "function arguments done is inconsistent or duplicate",
            ));
        }
        item.argument_done = true;
        if let Some(arguments) = value.get("arguments") {
            let arguments = bounded_text(
                arguments.as_str(),
                self.limits.max_text_bytes,
                "Responses function arguments are not a string",
            )?;
            if item
                .function_arguments
                .as_deref()
                .is_some_and(|streamed| streamed != arguments)
            {
                return Err(protocol_failure(
                    "function arguments done changed streamed arguments",
                ));
            }
        }
        Ok(())
    }

    fn output_item_done(&mut self, value: &Value) -> Result<(), AttemptFailure> {
        self.require_created()?;
        let item = value
            .get("item")
            .ok_or_else(|| protocol_failure("output item omitted item"))?;
        let id = bounded_id(item.get("id"))?;
        let Some(entry) = self.items.get_mut(id) else {
            return Err(protocol_failure(
                "output item completed without add or completed twice",
            ));
        };
        if entry.done {
            return Err(protocol_failure(
                "output item completed without add or completed twice",
            ));
        }
        entry.done = true;
        let output_index = nonnegative(value, "output_index", self.limits.max_items)?;
        if entry.output_index != output_index {
            return Err(protocol_failure("completed output item index changed"));
        }
        if entry
            .item_type
            .is_some_and(|expected| Some(expected) != item.get("type").and_then(Value::as_str))
        {
            return Err(protocol_failure("completed output item type changed"));
        }
        self.output_item(output_index, item)
    }

    fn output_item(&mut self, output_index: u64, item: &Value) -> Result<(), AttemptFailure> {
        let item_id = bounded_id(item.get("id"))?;
        match item.get("type").and_then(Value::as_str) {
            Some("message") => {
                if item.get("role").and_then(Value::as_str) != Some("assistant") {
                    return Err(protocol_failure("output message role is not assistant"));
                }
                let content = item
                    .get("content")
                    .and_then(Value::as_array)
                    .ok_or_else(|| protocol_failure("output message content is malformed"))?;
                if content.len() > self.limits.max_items {
                    return Err(local_failure("output message has too many content parts"));
                }
                let mut parts = Vec::new();
                for (index, raw) in content.iter().enumerate() {
                    let sub_index = index as u64;
                    let content_type = raw.get("type").and_then(Value::as_str);
                    let entry = self.items.get_mut(item_id).expect("validated output item");
                    if !matches!(content_type, Some("output_text" | "refusal"))
                        || !entry.content_added.contains(&sub_index)
                        || !entry.content_done.contains(&sub_index)
                    {
                        return Err(protocol_failure(
                            "output message content lifecycle is incomplete",
                        ));
                    }
                    let text = if content_type == Some("refusal") {
                        bounded_field(raw, "refusal", self.limits.max_text_bytes)?
                    } else {
                        bounded_field(raw, "text", self.limits.max_text_bytes)?
                    };
                    let streamed = entry.text.remove(&sub_index);
                    if streamed
                        .as_ref()
                        .is_some_and(|streamed| streamed.text != text)
                    {
                        return Err(protocol_failure(
                            "completed output changed streamed text content",
                        ));
                    }
                    let part = Part::Text(TextPart::new(text));
                    if streamed.is_some() {
                        push_event(
                            &mut self.events,
                            ModelTurnEvent::Delta(Delta::commit_part(part.clone())),
                        )?;
                    }
                    parts.push(part);
                }
                self.output
                    .insert(output_index, provider_item(item_id, parts));
            }
            Some("function_call") => {
                let call_id = bounded_nonempty_field(item, "call_id", self.limits.max_text_bytes)?;
                if !self.seen_call_ids.insert(call_id.to_owned()) {
                    return Err(protocol_failure("duplicate function call ID"));
                }
                let name = bounded_nonempty_field(item, "name", self.limits.max_text_bytes)?;
                validate_tool_name(name)
                    .map_err(|error| protocol_failure(&format!("provider returned {error}")))?;
                let arguments = bounded_field(item, "arguments", self.limits.max_text_bytes)?;
                let entry = self.items.get_mut(item_id).expect("validated output item");
                if let Some(streamed) = entry.function_arguments.take()
                    && (streamed != arguments || !entry.argument_done)
                {
                    return Err(protocol_failure(
                        "completed function arguments changed streamed arguments",
                    ));
                }
                let input: Value = serde_json::from_str(arguments)
                    .map_err(|_| protocol_failure("function-call arguments are not JSON"))?;
                if !input.is_object() {
                    return Err(protocol_failure(
                        "function-call arguments are not an object",
                    ));
                }
                let response_id = self
                    .response_id
                    .as_deref()
                    .expect("created response has ID");
                let call =
                    ToolCallPart::new(call_id, name, input).with_metadata(continuation_metadata(
                        &self.requested_model,
                        &self.session_id,
                        self.authentication_binding.as_deref(),
                        response_id,
                        item_id,
                        output_index,
                        "function_call",
                        None,
                    ));
                self.tool_call = true;
                self.output.insert(
                    output_index,
                    provider_item(item_id, vec![Part::ToolCall(call)]),
                );
            }
            Some("image_generation_call") => {
                let status = bounded_nonempty_field(item, "status", self.limits.max_text_bytes)?;
                if status != "completed" {
                    return Err(protocol_failure("image generation did not complete"));
                }
                let result = bounded_nonempty_field(item, "result", self.limits.max_text_bytes)?;
                let bytes = STANDARD
                    .decode(result)
                    .map_err(|_| protocol_failure("generated image result is not valid base64"))?;
                if bytes.is_empty() || STANDARD.encode(&bytes) != result {
                    return Err(protocol_failure(
                        "generated image result is not canonical base64",
                    ));
                }
                let revised_prompt = item
                    .get("revised_prompt")
                    .filter(|value| !value.is_null())
                    .map(|_| bounded_field(item, "revised_prompt", self.limits.max_text_bytes))
                    .transpose()?;
                let response_id = self
                    .response_id
                    .as_deref()
                    .expect("created response has ID");
                let mut metadata = continuation_metadata(
                    &self.requested_model,
                    &self.session_id,
                    self.authentication_binding.as_deref(),
                    response_id,
                    item_id,
                    output_index,
                    "image_generation_call",
                    None,
                );
                metadata.insert(
                    GENERATED_IMAGE_METADATA.to_owned(),
                    json!({
                        "item_id": item_id,
                        "status": status,
                        "revised_prompt": revised_prompt,
                    }),
                );
                let media =
                    MediaPart::new(Modality::Image, "image/png", DataRef::InlineBytes(bytes))
                        .with_metadata(metadata);
                self.next_media += 1;
                let placeholder = format!("[Image #{}]", self.next_media);
                let placeholder_id = PartId::new(format!("generated-image-{output_index}"));
                push_event(
                    &mut self.events,
                    ModelTurnEvent::Delta(Delta::BeginPart {
                        part_id: placeholder_id.clone(),
                        kind: PartKind::Text,
                    }),
                )?;
                push_event(
                    &mut self.events,
                    ModelTurnEvent::Delta(Delta::AppendText {
                        part_id: placeholder_id,
                        chunk: placeholder.clone(),
                    }),
                )?;
                push_event(
                    &mut self.events,
                    ModelTurnEvent::Delta(Delta::commit_part(Part::Text(TextPart::new(
                        placeholder,
                    )))),
                )?;
                self.output.insert(
                    output_index,
                    provider_item(item_id, vec![Part::Media(media)]),
                );
            }
            Some("reasoning") => {
                let summaries = item
                    .get("summary")
                    .and_then(Value::as_array)
                    .ok_or_else(|| protocol_failure("reasoning summary is malformed"))?;
                if summaries.len() > self.limits.max_items {
                    return Err(local_failure("reasoning output has too many summary parts"));
                }
                let encrypted = item
                    .get("encrypted_content")
                    .and_then(Value::as_str)
                    .filter(|value| !value.is_empty());
                let fits = encrypted.is_none_or(|value| value.len() <= self.limits.max_text_bytes);
                if self.require_encrypted_reasoning {
                    if encrypted.is_none() {
                        return Err(protocol_failure("encrypted reasoning is missing"));
                    }
                    if !fits {
                        return Err(local_failure(
                            "encrypted reasoning exceeds configured text bounds",
                        ));
                    }
                }
                let encrypted = encrypted.filter(|_| fits);
                let mut summary_texts = Vec::new();
                for (index, raw) in summaries.iter().enumerate() {
                    let sub_index = index as u64;
                    let entry = self.items.get_mut(item_id).expect("validated output item");
                    if raw.get("type").and_then(Value::as_str) != Some("summary_text")
                        || !entry.summary_added.contains(&sub_index)
                        || !entry.summary_done.contains(&sub_index)
                    {
                        return Err(protocol_failure(
                            "reasoning summary lifecycle is incomplete",
                        ));
                    }
                    let text = bounded_field(raw, "text", self.limits.max_text_bytes)?;
                    let streamed = entry.reasoning.remove(&sub_index);
                    if streamed
                        .as_ref()
                        .is_some_and(|streamed| streamed.text != text)
                    {
                        return Err(protocol_failure(
                            "completed reasoning changed streamed summary",
                        ));
                    }
                    if streamed.is_some() {
                        push_event(
                            &mut self.events,
                            ModelTurnEvent::Delta(Delta::commit_part(Part::Reasoning(
                                ReasoningPart::summary(text),
                            ))),
                        )?;
                    }
                    summary_texts.push(text);
                }
                let response_id = self
                    .response_id
                    .as_deref()
                    .expect("created response has ID");
                let metadata = encrypted.map_or_else(MetadataMap::new, |encrypted| {
                    continuation_metadata(
                        &self.requested_model,
                        &self.session_id,
                        self.authentication_binding.as_deref(),
                        response_id,
                        item_id,
                        output_index,
                        "reasoning",
                        Some(encrypted),
                    )
                });
                let part = Part::Reasoning(ReasoningPart {
                    summary: (!summary_texts.is_empty()).then(|| summary_texts.join("\n\n")),
                    data: None,
                    redacted: encrypted.is_some(),
                    metadata,
                });
                self.output
                    .insert(output_index, provider_item(item_id, vec![part]));
            }
            _ => return Err(protocol_failure("unsupported Responses output item")),
        }
        Ok(())
    }

    fn complete(&mut self, value: &Value, default: FinishReason) -> Result<(), AttemptFailure> {
        self.require_created()?;
        self.observe_response(value.get("response"), "response.completed")?;
        self.completed = true;
        if self.items.values().any(|item| {
            !item.done
                || item.content_added != item.content_done
                || item.summary_added != item.summary_done
                || !item.text.is_empty()
                || !item.reasoning.is_empty()
        }) {
            return Err(protocol_failure(
                "response.completed preceded complete output items",
            ));
        }
        let response = value.get("response").expect("observed response");
        if let Some(raw) = response.get("usage") {
            self.usage = Some(parse_usage(raw));
        }
        self.provider_finish_reason = response
            .get("status")
            .and_then(Value::as_str)
            .filter(|reason| !reason.is_empty() && reason.len() <= 128 && reason.is_ascii())
            .map(str::to_owned)
            .or_else(|| Some("completed".into()));
        self.finish_reason = Some(if self.tool_call {
            FinishReason::ToolCall
        } else {
            default
        });
        self.terminal = true;
        self.queue_terminal()?;
        Ok(())
    }

    fn incomplete(&mut self, value: &Value) -> Result<(), AttemptFailure> {
        self.require_created()?;
        self.observe_response(value.get("response"), "response.incomplete")?;
        self.completed = true;
        let response = value.get("response").expect("observed response");
        let reason = response
            .pointer("/incomplete_details/reason")
            .and_then(Value::as_str)
            .filter(|reason| !reason.is_empty() && reason.len() <= 128 && reason.is_ascii())
            .ok_or_else(|| protocol_failure("response.incomplete omitted a valid reason"))?;
        self.provider_finish_reason = Some(reason.to_owned());
        self.finish_reason = Some(match reason {
            "max_output_tokens" => FinishReason::MaxTokens,
            "content_filter" => FinishReason::Blocked,
            other => FinishReason::Other(other.to_owned()),
        });
        if let Some(raw) = response.get("usage") {
            self.usage = Some(parse_usage(raw));
        }
        self.flush_partial_text()?;
        self.output
            .retain(|_, item| item.parts.iter().all(|part| matches!(part, Part::Text(_))));
        for item in self.items.values_mut() {
            item.reasoning.clear();
            item.function_arguments = None;
        }
        self.terminal = true;
        self.queue_terminal()?;
        Ok(())
    }

    fn flush_partial_text(&mut self) -> Result<(), AttemptFailure> {
        for (item_id, item) in &mut self.items {
            let partial = std::mem::take(&mut item.text);
            for (_, accumulator) in partial {
                if accumulator.text.is_empty() {
                    continue;
                }
                let part = Part::Text(TextPart::new(accumulator.text));
                push_event(
                    &mut self.events,
                    ModelTurnEvent::Delta(Delta::commit_part(part.clone())),
                )?;
                self.output
                    .insert(item.output_index, provider_item(item_id, vec![part]));
            }
        }
        Ok(())
    }

    fn queue_terminal(&mut self) -> Result<(), AttemptFailure> {
        for call in self
            .output
            .values()
            .flat_map(|item| item.parts.iter())
            .filter_map(|part| match part {
                Part::ToolCall(call) => Some(call.clone()),
                _ => None,
            })
        {
            push_event(
                &mut self.events,
                ModelTurnEvent::Delta(Delta::commit_part(Part::ToolCall(call.clone()))),
            )?;
            push_event(&mut self.events, ModelTurnEvent::ToolCall(call))?;
        }
        if let Some(usage) = self.usage.clone() {
            push_event(&mut self.events, ModelTurnEvent::Usage(usage))?;
        }
        let mut metadata = MetadataMap::from([(
            "openai.responses.profile".into(),
            Value::String("responses".into()),
        )]);
        set_provider_finish_reasons(&mut metadata, self.provider_finish_reason.iter().cloned());
        push_event(
            &mut self.events,
            ModelTurnEvent::finished(ModelTurnResult {
                finish_reason: self.finish_reason.clone().expect("terminal reason"),
                output_items: std::mem::take(&mut self.output)
                    .into_values()
                    .map(Arc::new)
                    .collect(),
                usage: self.usage.clone(),
                metadata,
                model: self.response_model.clone(),
                response_id: self.response_id.clone(),
            }),
        )?;
        Ok(())
    }

    fn validate_finished(&self) -> Result<(), AttemptFailure> {
        // EOF without any event (including a comments-only SSE stream) is
        // as much a disconnect as EOF midway through a response.
        if !self.terminal {
            return Err(AttemptFailure {
                error: Box::new(LoopError::Provider(
                    "OpenAI Responses SSE stream closed before a terminal event".into(),
                )),
                retryable: true,
                local: false,
                headers: None,
            });
        }
        Ok(())
    }

    #[cfg(test)]
    fn finish(mut self) -> Result<VecDeque<ModelTurnEvent>, AttemptFailure> {
        self.validate_finished()?;
        Ok(std::mem::take(&mut self.events))
    }
}

fn provider_item(item_id: &str, parts: Vec<Part>) -> Item {
    let mut item = Item::new(ItemKind::Assistant, parts);
    item.id = Some(MessageId::new(item_id));
    item
}

fn push_event(
    events: &mut VecDeque<ModelTurnEvent>,
    event: ModelTurnEvent,
) -> Result<(), AttemptFailure> {
    events.push_back(event);
    Ok(())
}

fn append_part(
    parts: &mut BTreeMap<u64, PartAccumulator>,
    item_id: &str,
    sub_index: u64,
    delta: &str,
    kind: PartKind,
    events: &mut VecDeque<ModelTurnEvent>,
    limits: OpenAIResponsesLimits,
) -> Result<(), AttemptFailure> {
    let part = if let Some(part) = parts.get_mut(&sub_index) {
        part
    } else {
        let id = PartId::new(format!(
            "openai-responses:{}:{}:{:?}:{}",
            item_id.len(),
            item_id,
            kind,
            sub_index
        ));
        push_event(
            events,
            ModelTurnEvent::Delta(Delta::BeginPart {
                part_id: id.clone(),
                kind,
            }),
        )?;
        parts.insert(
            sub_index,
            PartAccumulator {
                id,
                text: String::new(),
            },
        );
        parts
            .get_mut(&sub_index)
            .expect("inserted part accumulator")
    };
    if part.text.len().saturating_add(delta.len()) > limits.max_text_bytes {
        return Err(local_failure(
            "Responses streamed content exceeds configured text bounds",
        ));
    }
    part.text.push_str(delta);
    push_event(
        events,
        ModelTurnEvent::Delta(Delta::AppendText {
            part_id: part.id.clone(),
            chunk: delta.to_owned(),
        }),
    )
}

fn nonnegative(value: &Value, field: &str, max_items: usize) -> Result<u64, AttemptFailure> {
    let index = value
        .get(field)
        .and_then(Value::as_u64)
        .ok_or_else(|| protocol_failure("Responses index is missing"))?;
    bounded_index(index, max_items)
}

fn bounded_index(index: u64, max_items: usize) -> Result<u64, AttemptFailure> {
    if index >= max_items as u64 {
        return Err(local_failure(
            "Responses output exceeds configured item bounds",
        ));
    }
    Ok(index)
}

/// Missing text is an upstream failure; oversized text is a configured limit.
fn bounded_text<'a>(
    value: Option<&'a str>,
    max_text_bytes: usize,
    missing: &str,
) -> Result<&'a str, AttemptFailure> {
    let value = value.ok_or_else(|| protocol_failure(missing))?;
    if value.len() > max_text_bytes {
        return Err(local_failure(
            "Responses output exceeds configured text bounds",
        ));
    }
    Ok(value)
}

fn bounded_id(value: Option<&Value>) -> Result<&str, AttemptFailure> {
    let id = value
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| protocol_failure("Responses ID is missing"))?;
    if id.len() > 512 {
        return Err(local_failure("Responses ID exceeds its length limit"));
    }
    Ok(id)
}

fn bounded_nonempty_field<'a>(
    value: &'a Value,
    field: &str,
    max_text_bytes: usize,
) -> Result<&'a str, AttemptFailure> {
    bounded_field(value, field, max_text_bytes).and_then(|value| {
        if value.is_empty() {
            Err(protocol_failure("Responses field is empty"))
        } else {
            Ok(value)
        }
    })
}

fn zeroizing_extend(
    buffer: &mut Zeroizing<Vec<u8>>,
    bytes: &[u8],
    limit: usize,
) -> Result<(), AttemptFailure> {
    let new_len = buffer
        .len()
        .checked_add(bytes.len())
        .filter(|length| *length <= limit)
        .ok_or_else(|| local_failure("Responses SSE buffer exceeds canonical bounds"))?;
    if new_len > buffer.capacity() {
        let capacity = buffer.capacity().saturating_mul(2).max(new_len).min(limit);
        let mut replacement = Vec::with_capacity(capacity);
        replacement.extend_from_slice(buffer);
        let mut previous = std::mem::replace(&mut **buffer, replacement);
        previous.zeroize();
    }
    buffer.extend_from_slice(bytes);
    Ok(())
}

fn zeroize_encrypted_content(value: &mut Value) {
    match value {
        Value::Object(object) => {
            for (key, value) in object {
                if key == "encrypted_content" {
                    if let Value::String(secret) = value {
                        secret.zeroize();
                    }
                } else {
                    zeroize_encrypted_content(value);
                }
            }
        }
        Value::Array(values) => values.iter_mut().for_each(zeroize_encrypted_content),
        _ => {}
    }
}

fn responses_turn_state(value: &Value) -> Result<Option<HeaderValue>, AttemptFailure> {
    let mut state = None;
    for headers in [value.pointer("/response/headers"), value.get("headers")]
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
    {
        for raw in headers.iter().filter_map(|(name, value)| {
            name.eq_ignore_ascii_case(X_CODEX_TURN_STATE)
                .then_some(value)
        }) {
            let values: Vec<&str> = match raw {
                Value::String(value) => vec![value],
                Value::Array(values) if !values.is_empty() => values
                    .iter()
                    .map(Value::as_str)
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| protocol_failure("response metadata turn state is invalid"))?,
                _ => {
                    return Err(protocol_failure("response metadata turn state is invalid"));
                }
            };
            for value in values {
                let value = HeaderValue::from_str(value)
                    .map_err(|_| protocol_failure("response metadata turn state is invalid"))?;
                if state.as_ref().is_some_and(|expected| expected != value) {
                    return Err(protocol_failure(
                        "response metadata changed x-codex-turn-state",
                    ));
                }
                state = Some(value);
            }
        }
    }
    Ok(state)
}

fn retry_headers(headers: &HeaderMap) -> Option<HeaderMap> {
    let mut retained = HeaderMap::new();
    for name in [
        "retry-after",
        "ratelimit-reset",
        "x-ratelimit-reset",
        "x-rate-limit-reset",
    ] {
        if let Some(value) = headers.get(name) {
            retained.insert(agentkit_http::HeaderName::from_static(name), value.clone());
        }
    }
    (!retained.is_empty()).then_some(retained)
}

fn validated_turn_state_header(headers: &HeaderMap) -> Result<Option<HeaderValue>, AttemptFailure> {
    let mut state: Option<HeaderValue> = None;
    for value in headers.get_all(X_CODEX_TURN_STATE) {
        if state.as_ref().is_some_and(|expected| expected != value) {
            return Err(protocol_failure(
                "provider returned conflicting x-codex-turn-state headers",
            ));
        }
        state = Some(value.clone());
    }
    Ok(state)
}

fn parse_usage(value: &Value) -> Usage {
    let input = value
        .get("input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output = value
        .get("output_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let mut tokens = TokenUsage::new(input, output);
    if let Some(reasoning) = value
        .pointer("/output_tokens_details/reasoning_tokens")
        .and_then(Value::as_u64)
    {
        tokens = tokens.with_reasoning_tokens(reasoning);
    }
    if let Some(cached) = value
        .pointer("/input_tokens_details/cached_tokens")
        .and_then(Value::as_u64)
    {
        tokens = tokens.with_cached_input_tokens(cached);
    }
    Usage::new(tokens)
}

fn bounded_field<'a>(
    value: &'a Value,
    field: &str,
    max_text_bytes: usize,
) -> Result<&'a str, AttemptFailure> {
    bounded_text(
        value.get(field).and_then(Value::as_str),
        max_text_bytes,
        "Responses text field is missing",
    )
}

fn validated_item_mut<'a>(
    created: bool,
    items: &'a mut BTreeMap<String, OutputItemState>,
    limits: OpenAIResponsesLimits,
    id: &str,
    output_index: u64,
    sub_index: u64,
) -> Result<&'a mut OutputItemState, AttemptFailure> {
    if !created {
        return Err(protocol_failure(
            "Responses event preceded response.created",
        ));
    }
    if id.is_empty() || id.len() > 512 {
        return Err(protocol_failure(
            "Responses ID is missing or outside bounds",
        ));
    }
    bounded_index(output_index, limits.max_items)?;
    let item = items
        .get_mut(id)
        .filter(|item| item.output_index == output_index)
        .ok_or_else(|| {
            protocol_failure("content event refers to an unknown or inconsistent output item")
        })?;
    bounded_index(sub_index, limits.max_items)?;
    Ok(item)
}

fn find_frame_end(buffer: &[u8], start: usize, scan_pos: usize) -> Option<(usize, usize)> {
    let mut i = scan_pos.max(start);
    while i < buffer.len() {
        match buffer[i] {
            b'\n' => {
                if i > start && buffer[i - 1] == b'\n' {
                    return Some((i - 1, 2));
                }
                if i >= start + 3
                    && buffer[i - 3] == b'\r'
                    && buffer[i - 2] == b'\n'
                    && buffer[i - 1] == b'\r'
                {
                    return Some((i - 3, 4));
                }
            }
            b'\r' => {
                if i > start && buffer[i - 1] == b'\r' {
                    return Some((i - 1, 2));
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

#[cfg(test)]
fn frame_end(buffer: &[u8]) -> Option<(usize, usize)> {
    find_frame_end(buffer, 0, 0)
}

fn stable_idempotency_key(session: &str, turn: &str, body: &[u8]) -> String {
    #[inline(always)]
    fn update(left: &mut u64, right: &mut u64, bytes: &[u8]) {
        let mut l = *left;
        let mut r = *right;
        for &byte in bytes {
            l ^= u64::from(byte);
            l = l.wrapping_mul(0x100000001b3);
            r ^= l.rotate_left(17).wrapping_add(u64::from(byte));
            r = r.wrapping_mul(0xff51afd7ed558ccd);
        }
        *left = l;
        *right = r;
    }

    let mut left = 0xcbf29ce484222325_u64;
    let mut right = 0x9e3779b97f4a7c15_u64;
    update(&mut left, &mut right, session.as_bytes());
    update(&mut left, &mut right, &[0]);
    update(&mut left, &mut right, turn.as_bytes());
    update(&mut left, &mut right, &[0]);
    update(&mut left, &mut right, body);
    format!("agentkit-{left:016x}{right:016x}")
}

fn transport_failure(error: HttpError) -> AttemptFailure {
    let retryable = error.is_retryable_transport();
    // Protocol rejections must stay terminal under loop transport recovery.
    if !retryable
        && matches!(
            error,
            HttpError::Other(_) | HttpError::Body(_) | HttpError::Request(_)
        )
    {
        return AttemptFailure {
            // A malformed local request also surfaces as `Request`.
            local: matches!(error, HttpError::Request(_)),
            ..nonretryable(local_error(ProviderFailureReason::Protocol))
        };
    }
    AttemptFailure {
        error: Box::new(http_loop_error(error)),
        retryable,
        local: false,
        headers: None,
    }
}

/// The peer sent something this adapter cannot accept.
fn protocol_failure(message: &str) -> AttemptFailure {
    AttemptFailure {
        local: false,
        ..local_failure(message)
    }
}

/// A local invariant or configured limit failed. Resending cannot help.
fn local_failure(message: &str) -> AttemptFailure {
    nonretryable(LoopError::Provider(message.into()))
}

// A wrapped transient status must not override a policy or context rejection.
fn terminal_stream_rejection(classification: ProviderClassification) -> bool {
    classification.code == UpstreamErrorKind::ContextLengthExceeded
        || [classification.code, classification.error_type]
            .contains(&UpstreamErrorKind::ContentPolicyViolation)
}

fn stream_failure_retryable(profile: OpenAIResponsesProfile, value: &Value, kind: &str) -> bool {
    // A confirmed context rejection cannot succeed by resending the same input,
    // including private code-only envelopes with no HTTP status or error type.
    if terminal_stream_rejection(stream_classification(value, kind)) {
        return false;
    }
    let error = if kind == "response.failed" {
        value.pointer("/response/error").unwrap_or(&Value::Null)
    } else {
        value.get("error").unwrap_or(value)
    };
    let code = error
        .get("code")
        .or_else(|| value.get("code"))
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    if profile == OpenAIResponsesProfile::Public {
        return matches!(
            code,
            "server_error" | "rate_limit_exceeded" | "temporarily_unavailable"
        );
    }
    let error_type = error
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let status = error
        .get("status")
        .or_else(|| value.get("status"))
        .or_else(|| value.pointer("/response/status_code"))
        .and_then(Value::as_u64);
    let authentication = status.is_some_and(|status| status == 401 || status == 403)
        || [code, error_type].iter().any(|value| {
            matches!(
                *value,
                "authentication_error"
                    | "invalid_api_key"
                    | "invalid_authentication"
                    | "unauthorized"
            )
        });
    let permanent = status.is_some_and(|status| {
        matches!(
            status,
            400 | 402 | 403 | 404 | 405 | 406 | 410 | 413 | 415 | 422 | 501 | 505
        )
    }) || [code, error_type].iter().any(|value| {
        [
            "billing",
            "data_residency_mismatch",
            "image_too_large",
            "image_too_small",
            "image_parse_error",
            "empty_image_file",
            "image_file_too_large",
            "image_file_too_small",
            "image_file_not_image",
            "content_policy",
            "deactivated",
            "insufficient",
            "invalid",
            "not_found",
            "not_supported",
            "permission",
            "quota",
            "unsupported",
        ]
        .iter()
        .any(|marker| value.contains(marker))
    });
    !authentication
        && !permanent
        && status
            .is_none_or(|status| matches!(status, 408 | 425 | 429 | 500 | 502 | 503 | 504 | 529))
}

fn nonretryable(error: LoopError) -> AttemptFailure {
    AttemptFailure {
        error: Box::new(error),
        retryable: false,
        local: true,
        headers: None,
    }
}

/// Stream errors can reject a credential by code alone, without a status.
fn rejects_credential(upstream: ProviderClassification) -> bool {
    use UpstreamErrorKind::{
        AuthenticationError, InvalidApiKey, InvalidAuthentication, Unauthorized,
    };
    match upstream.http_status {
        Some(status) => status == 401,
        None => [upstream.code, upstream.error_type].iter().any(|kind| {
            matches!(
                kind,
                AuthenticationError | InvalidApiKey | InvalidAuthentication | Unauthorized
            )
        }),
    }
}

fn is_unauthorized(error: &LoopError) -> bool {
    error.provider_failure().is_some_and(|failure| {
        failure.reason == ProviderFailureReason::HttpStatus
            && failure.upstream.http_status == Some(401)
    })
}

fn cancelled(cancellation: Option<&TurnCancellation>) -> bool {
    cancellation.is_some_and(TurnCancellation::is_cancelled)
}

async fn cancellable<F, T>(
    future: F,
    cancellation: Option<&TurnCancellation>,
) -> Result<T, LoopError>
where
    F: Future<Output = T>,
{
    let Some(cancellation) = cancellation else {
        return Ok(future.await);
    };
    if cancellation.is_cancelled() {
        return Err(LoopError::Cancelled);
    }
    futures_util::pin_mut!(future);
    let cancelled = cancellation.cancelled();
    futures_util::pin_mut!(cancelled);
    let raced = select(cancelled, future);
    futures_util::pin_mut!(raced);
    futures_util::future::poll_fn(|cx| {
        // TurnCancellation's notification future polls on a timer. Check the
        // generation on every wake too, so a ready request cannot outrun it.
        if cancellation.is_cancelled() {
            return std::task::Poll::Ready(Err(LoopError::Cancelled));
        }
        match raced.as_mut().poll(cx) {
            std::task::Poll::Ready(Either::Right((result, _))) if !cancellation.is_cancelled() => {
                std::task::Poll::Ready(Ok(result))
            }
            std::task::Poll::Ready(_) => std::task::Poll::Ready(Err(LoopError::Cancelled)),
            std::task::Poll::Pending => std::task::Poll::Pending,
        }
    })
    .await
}

#[cfg(test)]
mod tests {
    mod retry_observability;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use agentkit_core::{Item, SessionId, TurnId};
    use agentkit_http::{HeaderValue, HttpClient, HttpRequest, HttpResponse, StatusCode, header};
    use agentkit_loop::PromptCacheRequest;
    use async_trait::async_trait;
    use futures_util::stream;

    use super::*;

    #[derive(Clone)]
    struct WireResponse {
        status: StatusCode,
        headers: HeaderMap,
        body: &'static str,
    }

    struct ScriptedClient {
        responses: Mutex<VecDeque<WireResponse>>,
        requests: Mutex<Vec<HttpRequest>>,
    }

    #[async_trait]
    impl HttpClient for ScriptedClient {
        async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
            self.requests.lock().unwrap().push(request.clone());
            let response = self.responses.lock().unwrap().pop_front().unwrap();
            let body = agentkit_http::Bytes::from_static(response.body.as_bytes());
            Ok(HttpResponse::new(
                response.status,
                response.headers,
                request.url,
                Box::pin(stream::once(async move { Ok(body) })),
            ))
        }
    }

    struct ActiveStreamClient {
        prelude: Option<&'static str>,
        requests: AtomicUsize,
    }

    #[async_trait]
    impl HttpClient for ActiveStreamClient {
        async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
            self.requests.fetch_add(1, Ordering::SeqCst);
            let body = stream::unfold(self.prelude, |prelude| async move {
                if let Some(text) = prelude {
                    return Some((Ok(agentkit_http::Bytes::from_static(text.as_bytes())), None));
                }
                sleep(Duration::from_millis(1)).await;
                Some((
                    Ok(agentkit_http::Bytes::from_static(b": keepalive\n\n")),
                    None,
                ))
            });
            Ok(HttpResponse::new(
                StatusCode::OK,
                sse_headers(),
                request.url,
                Box::pin(body),
            ))
        }
    }

    /// The first request's headers arrive after `delay` (never when `None`) and
    /// its stream carries only keepalives; later requests succeed.
    struct DelayedHeadersClient {
        delay: Option<Duration>,
        sent: Mutex<Vec<Instant>>,
    }

    #[async_trait]
    impl HttpClient for DelayedHeadersClient {
        async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
            let first = {
                let mut sent = self.sent.lock().unwrap();
                sent.push(Instant::now());
                sent.len() == 1
            };
            if !first {
                let body = stream::once(async {
                    Ok(agentkit_http::Bytes::from_static(SUCCESS.as_bytes()))
                });
                return Ok(HttpResponse::new(
                    StatusCode::OK,
                    sse_headers(),
                    request.url,
                    Box::pin(body),
                ));
            }
            match self.delay {
                Some(delay) => sleep(delay).await,
                None => std::future::pending::<()>().await,
            }
            let body = stream::unfold((), |_| async {
                sleep(Duration::from_millis(1)).await;
                Some((
                    Ok(agentkit_http::Bytes::from_static(b": keepalive\n\n")),
                    (),
                ))
            });
            Ok(HttpResponse::new(
                StatusCode::OK,
                sse_headers(),
                request.url,
                Box::pin(body),
            ))
        }
    }

    struct RefreshingAuth {
        calls: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl agentkit_http::AuthenticationProvider for RefreshingAuth {
        async fn authenticate(
            &self,
            previous: Option<&AuthenticationAttempt>,
        ) -> Result<AuthenticationAttempt, HttpError> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            if call == 0 {
                assert!(previous.is_none());
            } else {
                assert_eq!(previous.and_then(|value| value.state::<usize>()), Some(&0));
            }
            let mut headers = HeaderMap::new();
            headers.insert(
                header::AUTHORIZATION,
                HeaderValue::from_str(if call == 0 {
                    "Bearer first"
                } else {
                    "Bearer refreshed"
                })
                .unwrap(),
            );
            Ok(AuthenticationAttempt::new(headers, call))
        }
    }

    struct BindingChangingAuth {
        calls: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl AuthenticationProvider for BindingChangingAuth {
        async fn authenticate(
            &self,
            _previous: Option<&AuthenticationAttempt>,
        ) -> Result<AuthenticationAttempt, HttpError> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(AuthenticationAttempt::stateless(HeaderMap::new())
                .with_binding(format!("binding-{call}")))
        }
    }

    fn request() -> TurnRequest {
        TurnRequest {
            session_id: SessionId::new("session"),
            turn_id: TurnId::new("turn"),
            transcript: vec![Arc::new(Item::text(ItemKind::User, "hello"))],
            available_tools: Arc::from([]),
            cache: None,
            metadata: MetadataMap::new(),
        }
    }

    fn sse_headers() -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream"),
        );
        headers
    }

    const SUCCESS: &str = r#"event: response.created
data: {"type":"response.created","sequence_number":1,"response":{"id":"resp-1","model":"gpt-test"}}

event: response.output_item.added
data: {"type":"response.output_item.added","sequence_number":2,"output_index":0,"item":{"id":"msg-1","type":"message"}}

event: response.content_part.added
data: {"type":"response.content_part.added","sequence_number":3,"item_id":"msg-1","output_index":0,"content_index":0,"part":{"type":"output_text"}}

event: response.output_text.delta
data: {"type":"response.output_text.delta","sequence_number":4,"item_id":"msg-1","output_index":0,"content_index":0,"delta":"hello"}

event: response.output_text.done
data: {"type":"response.output_text.done","sequence_number":5,"item_id":"msg-1","output_index":0,"content_index":0,"text":"hello"}

event: response.content_part.done
data: {"type":"response.content_part.done","sequence_number":6,"item_id":"msg-1","output_index":0,"content_index":0,"part":{"type":"output_text","text":"hello"}}

event: response.output_item.done
data: {"type":"response.output_item.done","sequence_number":7,"output_index":0,"item":{"id":"msg-1","type":"message","role":"assistant","content":[{"type":"output_text","text":"hello"}]}}

event: response.output_item.added
data: {"type":"response.output_item.added","sequence_number":8,"output_index":1,"item":{"id":"reason-1","type":"reasoning"}}

event: response.reasoning_summary_part.added
data: {"type":"response.reasoning_summary_part.added","sequence_number":9,"item_id":"reason-1","output_index":1,"summary_index":0,"part":{"type":"summary_text"}}

event: response.reasoning_summary_text.delta
data: {"type":"response.reasoning_summary_text.delta","sequence_number":10,"item_id":"reason-1","output_index":1,"summary_index":0,"delta":"brief"}

event: response.reasoning_summary_text.done
data: {"type":"response.reasoning_summary_text.done","sequence_number":11,"item_id":"reason-1","output_index":1,"summary_index":0,"text":"brief"}

event: response.reasoning_summary_part.done
data: {"type":"response.reasoning_summary_part.done","sequence_number":12,"item_id":"reason-1","output_index":1,"summary_index":0,"part":{"type":"summary_text","text":"brief"}}

event: response.output_item.done
data: {"type":"response.output_item.done","sequence_number":13,"output_index":1,"item":{"id":"reason-1","type":"reasoning","summary":[{"type":"summary_text","text":"brief"}],"encrypted_content":"opaque"}}

event: response.output_item.added
data: {"type":"response.output_item.added","sequence_number":14,"output_index":2,"item":{"id":"call-item","type":"function_call"}}

event: response.function_call_arguments.delta
data: {"type":"response.function_call_arguments.delta","sequence_number":15,"item_id":"call-item","output_index":2,"delta":"{\"q\":1}"}

event: response.function_call_arguments.done
data: {"type":"response.function_call_arguments.done","sequence_number":16,"item_id":"call-item","output_index":2,"arguments":"{\"q\":1}"}

event: response.output_item.done
data: {"type":"response.output_item.done","sequence_number":17,"output_index":2,"item":{"id":"call-item","type":"function_call","call_id":"call-1","name":"lookup","arguments":"{\"q\":1}"}}

event: response.completed
data: {"type":"response.completed","sequence_number":18,"response":{"id":"resp-1","model":"gpt-test","usage":{"input_tokens":3,"output_tokens":5,"output_tokens_details":{"reasoning_tokens":2}}}}

"#;

    #[test]
    fn public_and_private_profiles_encode_distinct_fields() {
        let mut request = request();
        request.transcript[0] = Arc::new(Item::text(ItemKind::System, "rules"));

        let public = OpenAIResponsesConfig::new("secret", "gpt-test")
            .with_max_output_tokens(99)
            .encode_request(&request)
            .unwrap();
        assert_eq!(public.pointer("/input/0/role"), Some(&json!("system")));
        assert_eq!(public["max_output_tokens"], 99);
        assert_eq!(public["include"], json!(["reasoning.encrypted_content"]));

        let private =
            OpenAIResponsesConfig::chatgpt_private("gpt-test", Authentication::bearer("secret"))
                .with_max_output_tokens(99)
                .encode_request(&request)
                .unwrap();
        assert_eq!(private.pointer("/input/0/role"), Some(&json!("developer")));
        assert!(private.get("max_output_tokens").is_none());
        assert_eq!(private["include"], json!(["reasoning.encrypted_content"]));
        assert_eq!(private["parallel_tool_calls"], true);
    }

    #[test]
    fn context_content_is_unchanged_and_honors_role_downgrade_policy() {
        let mut request = request();
        request.transcript[0] = Arc::new(Item::text(ItemKind::Context, "project facts"));

        let public = OpenAIResponsesConfig::new("secret", "gpt-test")
            .encode_request(&request)
            .unwrap();
        let private =
            OpenAIResponsesConfig::chatgpt_private("gpt-test", Authentication::bearer("secret"))
                .encode_request(&request)
                .unwrap();

        assert_eq!(public.pointer("/input/0/role"), Some(&json!("system")));
        assert_eq!(private.pointer("/input/0/role"), Some(&json!("developer")));
        assert_eq!(
            public.pointer("/input/0/content/0/text"),
            Some(&json!("project facts"))
        );
        assert_eq!(
            private.pointer("/input/0/content/0/text"),
            Some(&json!("project facts"))
        );
    }

    #[tokio::test]
    async fn refreshes_once_and_replays_stable_body_and_idempotency_key_before_output() {
        let calls = Arc::new(AtomicUsize::new(0));
        let client = Arc::new(ScriptedClient {
            responses: Mutex::new(VecDeque::from([
                WireResponse {
                    status: StatusCode::UNAUTHORIZED,
                    headers: HeaderMap::new(),
                    body: "",
                },
                WireResponse {
                    status: StatusCode::OK,
                    headers: sse_headers(),
                    body: "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":1,\"response\":{\"id\":\"discarded-response\",\"model\":\"gpt-test\"}}\n\n",
                },
                WireResponse {
                    status: StatusCode::OK,
                    headers: sse_headers(),
                    body: SUCCESS,
                },
            ])),
            requests: Mutex::new(Vec::new()),
        });
        let config = OpenAIResponsesConfig::public(
            "gpt-test",
            Authentication::new(RefreshingAuth {
                calls: calls.clone(),
            }),
        )
        .with_resilience(ResilienceConfig {
            max_retries: 1,
            retry_budget: Duration::from_secs(1),
            attempt_timeout: None,
            stream_idle_timeout: None,
            initial_backoff: Duration::ZERO,
            max_backoff: Duration::ZERO,
        });
        let adapter = OpenAIResponsesAdapter::with_client(config, Http::from_arc(client.clone()));
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        let mut events = Vec::new();
        while let Some(event) = turn.next_event(None).await.unwrap() {
            events.push(event);
        }

        assert_eq!(calls.load(Ordering::SeqCst), 2);
        let requests = client.requests.lock().unwrap();
        assert_eq!(requests.len(), 3);
        assert_eq!(requests[0].body, requests[1].body);
        assert_eq!(requests[1].body, requests[2].body);
        let keys: Vec<_> = requests
            .iter()
            .map(|value| value.headers["idempotency-key"].clone())
            .collect();
        assert!(keys.windows(2).all(|pair| pair[0] == pair[1]));
        assert_eq!(requests[0].headers[header::AUTHORIZATION], "Bearer first");
        assert_eq!(
            requests[1].headers[header::AUTHORIZATION],
            "Bearer refreshed"
        );
        assert_eq!(
            requests[2].headers[header::AUTHORIZATION],
            "Bearer refreshed"
        );
        assert!(events.iter().any(|event| matches!(
            event,
            ModelTurnEvent::Delta(Delta::AppendText { chunk, .. }) if chunk == "hello"
        )));
        assert!(!events.iter().any(|event| matches!(
            event,
            ModelTurnEvent::Delta(Delta::AppendText { chunk, .. }) if chunk == "discarded"
        )));
        assert!(
            events.iter().any(
                |event| matches!(event, ModelTurnEvent::ToolCall(call) if call.name == "lookup")
            )
        );
        assert!(events.iter().any(|event| matches!(
            event,
            ModelTurnEvent::Delta(Delta::CommitPart { part })
                if matches!(part.as_ref(), Part::ToolCall(call) if call.name == "lookup")
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            ModelTurnEvent::Usage(usage)
                if usage.tokens.as_ref().is_some_and(|tokens| tokens.reasoning_tokens == Some(2))
        )));
        assert!(
            matches!(events.last(), Some(ModelTurnEvent::Finished(result)) if result.finish_reason == FinishReason::ToolCall && result.response_id.as_deref() == Some("resp-1"))
        );
    }

    #[tokio::test]
    async fn reactive_refresh_rejects_changed_authentication_binding() {
        let calls = Arc::new(AtomicUsize::new(0));
        let client = Arc::new(ScriptedClient {
            responses: Mutex::new(VecDeque::from([WireResponse {
                status: StatusCode::UNAUTHORIZED,
                headers: HeaderMap::new(),
                body: "",
            }])),
            requests: Mutex::new(Vec::new()),
        });
        let config = OpenAIResponsesConfig::public(
            "gpt-test",
            Authentication::new(BindingChangingAuth {
                calls: calls.clone(),
            }),
        )
        .with_endpoint("https://example.test/responses");
        let adapter = OpenAIResponsesAdapter::with_client(config, Http::from_arc(client.clone()));
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let error = match session.begin_turn(request(), None).await {
            Ok(_) => panic!("changed authentication binding unexpectedly succeeded"),
            Err(error) => error,
        };
        assert_eq!(
            error.provider_failure().unwrap().reason,
            ProviderFailureReason::Authentication
        );
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(client.requests.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn retries_retryable_status_and_honors_none_as_no_retry() {
        for (resilience, expected_requests, succeeds) in [
            (
                Some(ResilienceConfig {
                    max_retries: 1,
                    retry_budget: Duration::from_secs(1),
                    attempt_timeout: None,
                    stream_idle_timeout: None,
                    initial_backoff: Duration::ZERO,
                    max_backoff: Duration::ZERO,
                }),
                2,
                true,
            ),
            (None, 1, false),
        ] {
            let client = Arc::new(ScriptedClient {
                responses: Mutex::new(VecDeque::from([
                    WireResponse {
                        status: StatusCode::SERVICE_UNAVAILABLE,
                        headers: HeaderMap::from_iter([(
                            header::HeaderName::from_static("x-request-id"),
                            HeaderValue::from_static("req_503"),
                        )]),
                        body: "",
                    },
                    WireResponse {
                        status: StatusCode::OK,
                        headers: sse_headers(),
                        body: SUCCESS,
                    },
                ])),
                requests: Mutex::new(Vec::new()),
            });
            let mut config = OpenAIResponsesConfig::new("secret", "gpt-test");
            config.resilience = resilience;
            let observations = Arc::new(Mutex::new(Vec::new()));
            let captured = observations.clone();
            let http = Http::from_arc(client.clone()).with_retry_observer(move |event| {
                captured.lock().unwrap().push(event);
            });
            let adapter = OpenAIResponsesAdapter::with_client(config, http);
            let mut session = adapter
                .start_session(SessionConfig::new("session"))
                .await
                .unwrap();
            let result = session.begin_turn(request(), None).await;
            assert_eq!(result.is_ok(), succeeds);
            let observations = observations.lock().unwrap();
            assert_eq!(observations.len(), 1);
            let event = &observations[0];
            assert_eq!(event.retry_number, succeeds.then_some(0));
            assert_eq!(event.delay, succeeds.then_some(Duration::ZERO));
            let RetryCause::HttpRejection(rejection) = &event.cause else {
                panic!("expected a rejection");
            };
            assert_eq!(rejection.status, StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(rejection.provider_request_id.as_deref(), Some("req_503"));
            assert_eq!(client.requests.lock().unwrap().len(), expected_requests);
        }
    }

    #[test]
    fn strict_lifecycle_rejects_invalid_order_sequence_and_terminal_events() {
        let before_create = b"event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"sequence_number\":1,\"output_index\":0,\"item\":{\"id\":\"x\",\"type\":\"message\"}}\n\n";
        let mut decoder = ResponsesSseDecoder::new("gpt-test", "session");
        assert!(decoder.push(before_create).is_err());

        let duplicate_sequence = concat!(
            "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":1,\"response\":{\"id\":\"r\",\"model\":\"gpt-test\"}}\n\n",
            "event: response.in_progress\ndata: {\"type\":\"response.in_progress\",\"sequence_number\":1,\"response\":{\"id\":\"r\",\"model\":\"gpt-test\"}}\n\n",
        );
        let mut decoder = ResponsesSseDecoder::new("gpt-test", "session");
        assert!(decoder.push(duplicate_sequence.as_bytes()).is_err());

        let mut decoder = ResponsesSseDecoder::new("gpt-test", "session");
        decoder.push(SUCCESS.as_bytes()).unwrap();
        decoder.process_all_pending().unwrap();
        // Even with Finished buffered, consume a trailing comment and reject data.
        decoder.push(b": trailing comment\n\n").unwrap();
        decoder.finish_live().unwrap();
        let trailing = b"event: response.in_progress\ndata: {\"type\":\"response.in_progress\",\"sequence_number\":19,\"response\":{\"id\":\"resp-1\",\"model\":\"gpt-test\"}}\n\n";
        assert!(decoder.push(trailing).is_err());
    }

    #[test]
    fn incomplete_is_an_explicit_terminal_with_normalized_finish_reason() {
        let wire = concat!(
            "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":1,\"response\":{\"id\":\"r\",\"model\":\"gpt-test\"}}\n\n",
            "event: response.incomplete\ndata: {\"type\":\"response.incomplete\",\"sequence_number\":2,\"response\":{\"id\":\"r\",\"model\":\"gpt-test\",\"incomplete_details\":{\"reason\":\"max_output_tokens\"}}}\n\n",
        );
        let mut decoder = ResponsesSseDecoder::new("gpt-test", "session");
        decoder.push(wire.as_bytes()).unwrap();
        let events = decoder.finish().unwrap();
        assert!(
            matches!(events.back(), Some(ModelTurnEvent::Finished(result)) if result.finish_reason == FinishReason::MaxTokens)
        );

        let unknown = concat!(
            "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":1,\"response\":{\"id\":\"r2\",\"model\":\"gpt-test\"}}\n\n",
            "event: response.incomplete\ndata: {\"type\":\"response.incomplete\",\"sequence_number\":2,\"response\":{\"id\":\"r2\",\"model\":\"gpt-test\",\"incomplete_details\":{\"reason\":\"provider_new_reason\"}}}\n\n",
        );
        let mut decoder = ResponsesSseDecoder::new("gpt-test", "session");
        decoder.push(unknown.as_bytes()).unwrap();
        let events = decoder.finish().unwrap();
        let Some(ModelTurnEvent::Finished(result)) = events.back() else {
            panic!("incomplete response must finish");
        };
        assert_eq!(
            result.finish_reason,
            FinishReason::Other("provider_new_reason".into())
        );
        assert_eq!(
            result.metadata[agentkit_loop::PROVIDER_FINISH_REASONS_METADATA_KEY],
            json!(["provider_new_reason"])
        );
    }

    #[test]
    fn continuation_is_versioned_and_replays_reasoning_and_calls_across_models() {
        let mut decoder = ResponsesSseDecoder::new("gpt-test", "session");
        decoder.push(SUCCESS.as_bytes()).unwrap();
        let events = decoder.finish().unwrap();
        let result = events
            .iter()
            .find_map(|event| match event {
                ModelTurnEvent::Finished(result) => Some(result),
                _ => None,
            })
            .unwrap();
        assert!(result.output_items.iter().all(|item| item.id.is_some()));
        let mut replay = request();
        replay.transcript = result.output_items.clone();
        let config = OpenAIResponsesConfig::chatgpt_private(
            "gpt-cross-model",
            Authentication::bearer("secret"),
        );
        assert!(matches!(
            config.encode_request(&replay),
            Err(OpenAIResponsesError::InvalidRequest(_))
        ));
        let encoded =
            encode_request_bound(&config, &replay, Some("test-authentication-binding")).unwrap();
        assert_eq!(encoded["model"], "gpt-cross-model");
        let same_model =
            OpenAIResponsesConfig::chatgpt_private("gpt-test", Authentication::bearer("secret"));
        let control =
            encode_request_bound(&same_model, &replay, Some("test-authentication-binding"))
                .unwrap();
        assert_eq!(encoded["input"], control["input"]);
        let input = encoded["input"].as_array().unwrap();
        assert!(
            input
                .iter()
                .any(|item| item.get("type") == Some(&json!("function_call"))
                    && item.get("id") == Some(&json!("call-item")))
        );
        assert!(
            input
                .iter()
                .any(|item| item.get("type") == Some(&json!("reasoning"))
                    && item.get("id") == Some(&json!("reason-1"))
                    && item.get("encrypted_content") == Some(&json!("opaque")))
        );
        let metadata = result
            .output_items
            .iter()
            .flat_map(|item| &item.parts)
            .find_map(|part| match part {
                Part::Reasoning(reasoning) => reasoning.metadata.get(CONTINUATION_METADATA),
                _ => None,
            })
            .unwrap();
        assert_eq!(metadata["schema_version"], CONTINUATION_SCHEMA_VERSION);
        assert_eq!(
            metadata["authentication_binding"],
            "test-authentication-binding"
        );
        assert_eq!(metadata["model"], "gpt-test");
        assert_eq!(metadata["session_id"], "session");
        assert!(metadata.get("response_id").is_none());
        assert!(metadata.get("output_index").is_none());

        let mismatched = encode_request_bound(&config, &replay, Some("other-binding")).unwrap();
        let mismatched = mismatched["input"].as_array().unwrap();
        assert!(mismatched.iter().all(|item| {
            item.get("type") != Some(&json!("reasoning"))
                && item.get("id") != Some(&json!("call-item"))
        }));

        for (field, value) in [
            ("", json!("malformed")),
            ("model", json!(null)),
            ("model", json!("")),
            ("model", json!("x".repeat(513))),
            ("session_id", json!("other-session")),
            ("kind", json!("function_call")),
            ("authentication_binding", json!(null)),
        ] {
            let mut malformed = replay.clone();
            let reasoning = malformed
                .transcript
                .iter_mut()
                .flat_map(|item| &mut Arc::make_mut(item).parts)
                .find_map(|part| match part {
                    Part::Reasoning(reasoning) => Some(reasoning),
                    _ => None,
                })
                .unwrap();
            let metadata = reasoning.metadata.get_mut(CONTINUATION_METADATA).unwrap();
            if field.is_empty() {
                *metadata = value;
            } else {
                metadata[field] = value;
            }
            assert!(matches!(
                encode_request_bound(&config, &malformed, Some("test-authentication-binding")),
                Err(OpenAIResponsesError::Protocol(_))
            ));
        }
    }

    #[test]
    fn continuation_metadata_is_not_emitted_without_authentication_binding() {
        let mut decoder = ResponsesSseDecoder::with_policy(
            "gpt-test",
            "session",
            OpenAIResponsesProfile::Public,
            true,
            None,
            Arc::new(Mutex::new(None)),
            OpenAIResponsesLimits::default(),
        );
        decoder.push(SUCCESS.as_bytes()).unwrap();
        let events = decoder.finish().unwrap();
        let result = events
            .iter()
            .find_map(|event| match event {
                ModelTurnEvent::Finished(result) => Some(result),
                _ => None,
            })
            .unwrap();
        assert!(
            result
                .output_items
                .iter()
                .flat_map(|item| &item.parts)
                .all(|part| {
                    match part {
                        Part::Reasoning(reasoning) => reasoning.metadata.is_empty(),
                        Part::ToolCall(call) => call.metadata.is_empty(),
                        _ => true,
                    }
                })
        );
    }

    #[test]
    fn public_profile_keeps_unencrypted_reasoning_as_reasoning() {
        let wire = SUCCESS.replace(",\"encrypted_content\":\"opaque\"", "");
        let mut decoder = ResponsesSseDecoder::with_policy(
            "gpt-test",
            "session",
            OpenAIResponsesProfile::Public,
            false,
            Some("test-authentication-binding"),
            Arc::new(Mutex::new(None)),
            OpenAIResponsesLimits::default(),
        );
        decoder.push(wire.as_bytes()).unwrap();
        let events = decoder.finish().unwrap();
        let result = events
            .iter()
            .find_map(|event| match event {
                ModelTurnEvent::Finished(result) => Some(result),
                _ => None,
            })
            .unwrap();
        assert!(result.output_items.iter().flat_map(|item| &item.parts).any(|part| {
            matches!(part, Part::Reasoning(reasoning) if reasoning.summary.as_deref() == Some("brief") && !reasoning.redacted)
        }));
    }

    #[test]
    fn role_validation_and_media_encoding_are_strict() {
        let mut invalid = request();
        invalid.transcript = vec![Arc::new(Item::new(
            ItemKind::User,
            vec![Part::Reasoning(ReasoningPart::summary("do not expose"))],
        ))];
        assert!(
            OpenAIResponsesConfig::new("secret", "gpt-test")
                .encode_request(&invalid)
                .is_err()
        );

        let mut request = request();
        request.transcript = vec![Arc::new(Item::new(
            ItemKind::User,
            vec![Part::media(
                Modality::Image,
                "image/png",
                DataRef::InlineBytes(vec![1, 2, 3]),
            )],
        ))];
        let encoded = OpenAIResponsesConfig::new("secret", "gpt-test")
            .encode_request(&request)
            .unwrap();
        let content = encoded
            .pointer("/input/0/content")
            .and_then(Value::as_array)
            .unwrap();
        assert_eq!(content.len(), 1);
        assert_eq!(content[0]["type"], "input_image");
        assert!(
            content[0]["image_url"]
                .as_str()
                .unwrap()
                .starts_with("data:image/png;base64,")
        );
    }

    #[tokio::test]
    async fn private_turn_state_spans_user_turn_adopts_changes_and_resets_on_new_input() {
        let state = |value: &'static str| {
            let mut headers = sse_headers();
            headers.insert(X_CODEX_TURN_STATE, HeaderValue::from_static(value));
            headers
        };
        let ok = |headers| WireResponse {
            status: StatusCode::OK,
            headers,
            body: SUCCESS,
        };
        let client = Arc::new(ScriptedClient {
            responses: Mutex::new(VecDeque::from([
                WireResponse {
                    status: StatusCode::SERVICE_UNAVAILABLE,
                    headers: state("state-1"),
                    body: "",
                },
                ok(state("state-1")),
                ok(state("state-2")),
                ok(sse_headers()),
                ok(sse_headers()),
            ])),
            requests: Mutex::new(Vec::new()),
        });
        let config =
            OpenAIResponsesConfig::chatgpt_private("gpt-test", Authentication::bearer("secret"))
                .with_resilience(ResilienceConfig {
                    max_retries: 1,
                    retry_budget: Duration::from_secs(1),
                    attempt_timeout: None,
                    stream_idle_timeout: None,
                    initial_backoff: Duration::ZERO,
                    max_backoff: Duration::ZERO,
                });
        let adapter = OpenAIResponsesAdapter::with_client(config, Http::from_arc(client.clone()));
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let mut request = request();
        session.begin_turn(request.clone(), None).await.unwrap();
        for _ in 0..2 {
            request
                .transcript
                .push(Arc::new(Item::text(ItemKind::Assistant, "tool round")));
            session.begin_turn(request.clone(), None).await.unwrap();
        }
        request
            .transcript
            .push(Arc::new(Item::text(ItemKind::User, "next")));
        request.turn_id = TurnId::new("next-turn");
        session.begin_turn(request, None).await.unwrap();
        let requests = client.requests.lock().unwrap();
        assert_eq!(requests[0].headers["originator"], "agentkit");
        assert_eq!(requests[0].headers["session-id"], "session");
        assert_eq!(requests[0].headers[X_CODEX_ROUTING_HINT], "model=gpt-test");
        assert!(!requests[0].headers.contains_key(X_CODEX_TURN_STATE));
        assert!(!requests[1].headers.contains_key(X_CODEX_TURN_STATE));
        assert_eq!(requests[2].headers[X_CODEX_TURN_STATE], "state-1");
        assert_eq!(requests[3].headers[X_CODEX_TURN_STATE], "state-2");
        assert!(!requests[4].headers.contains_key(X_CODEX_TURN_STATE));
        assert_eq!(requests[0].body, requests[1].body);
        assert_eq!(
            requests[0].headers["idempotency-key"],
            requests[1].headers["idempotency-key"]
        );
    }

    #[tokio::test]
    async fn private_turn_state_follows_turn_identity_not_transcript_position() {
        let state = |value: &'static str| {
            let mut headers = sse_headers();
            headers.insert(X_CODEX_TURN_STATE, HeaderValue::from_static(value));
            headers
        };
        let ok = |headers| WireResponse {
            status: StatusCode::OK,
            headers,
            body: SUCCESS,
        };
        let client = Arc::new(ScriptedClient {
            responses: Mutex::new(VecDeque::from([
                ok(state("state-1")),
                ok(sse_headers()),
                ok(state("state-2")),
                ok(sse_headers()),
            ])),
            requests: Mutex::new(Vec::new()),
        });
        let adapter = OpenAIResponsesAdapter::with_client(
            OpenAIResponsesConfig::chatgpt_private("gpt-test", Authentication::bearer("secret")),
            Http::from_arc(client.clone()),
        );
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let mut first = request();
        first.transcript = vec![
            Arc::new(Item::text(ItemKind::User, "old")),
            Arc::new(Item::text(ItemKind::Assistant, "old answer")),
            Arc::new(Item::text(ItemKind::User, "current")),
        ];
        session.begin_turn(first.clone(), None).await.unwrap();
        // Compaction drops a prefix during a tool round: the user message moves.
        let mut compacted = first.clone();
        compacted.transcript = vec![
            Arc::new(Item::text(ItemKind::User, "current")),
            Arc::new(Item::text(ItemKind::Assistant, "tool round")),
        ];
        session.begin_turn(compacted, None).await.unwrap();
        // A rolling window puts the next turn's user message at the old index.
        let mut next = first.clone();
        next.turn_id = TurnId::new("next-turn");
        next.transcript = vec![
            Arc::new(Item::text(ItemKind::User, "current")),
            Arc::new(Item::text(ItemKind::Assistant, "answer")),
            Arc::new(Item::text(ItemKind::User, "next")),
        ];
        session.begin_turn(next.clone(), None).await.unwrap();
        next.transcript
            .push(Arc::new(Item::text(ItemKind::Assistant, "tool round")));
        session.begin_turn(next, None).await.unwrap();
        let requests = client.requests.lock().unwrap();
        assert!(!requests[0].headers.contains_key(X_CODEX_TURN_STATE));
        assert_eq!(requests[1].headers[X_CODEX_TURN_STATE], "state-1");
        assert!(!requests[2].headers.contains_key(X_CODEX_TURN_STATE));
        assert_eq!(requests[3].headers[X_CODEX_TURN_STATE], "state-2");
    }

    #[tokio::test]
    async fn private_session_id_header_follows_prompt_cache_key() {
        let ok = || WireResponse {
            status: StatusCode::OK,
            headers: sse_headers(),
            body: SUCCESS,
        };
        let client = Arc::new(ScriptedClient {
            responses: Mutex::new(VecDeque::from([ok(), ok(), ok()])),
            requests: Mutex::new(Vec::new()),
        });
        let adapter = OpenAIResponsesAdapter::with_client(
            OpenAIResponsesConfig::chatgpt_private("gpt-test", Authentication::bearer("secret")),
            Http::from_arc(client.clone()),
        );
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        for cache in [
            None,
            Some(PromptCacheRequest::automatic().with_key("shared-key")),
            Some(PromptCacheRequest::disabled().with_key("shared-key")),
        ] {
            let mut request = request();
            request.cache = cache;
            session.begin_turn(request, None).await.unwrap();
        }
        let requests = client.requests.lock().unwrap();
        for (request, session_id) in requests.iter().zip(["session", "shared-key", "session"]) {
            assert_eq!(request.headers["session-id"], session_id);
            assert_eq!(request.headers["thread-id"], "session");
        }
    }

    #[test]
    fn codex_response_metadata_before_created_captures_turn_state() {
        let turn_state = Arc::new(Mutex::new(Some(HeaderValue::from_static("old"))));
        let mut decoder = ResponsesSseDecoder::with_policy(
            "gpt-test",
            "session",
            OpenAIResponsesProfile::ChatGptPrivate,
            true,
            None,
            turn_state.clone(),
            OpenAIResponsesLimits::default(),
        );
        decoder
            .push_json(
                br#"{"type":"codex.response.metadata","headers":{"x-codex-turn-state":"new"}}"#,
            )
            .unwrap();
        decoder
            .push_json(br#"{"type":"response.created","sequence_number":1,"response":{"id":"resp-1","model":"gpt-test"}}"#)
            .unwrap();
        assert_eq!(
            *turn_state.lock().unwrap(),
            Some(HeaderValue::from_static("new"))
        );
    }

    #[tokio::test]
    async fn private_turn_state_resets_on_authentication_binding_change() {
        let mut headers = sse_headers();
        headers.insert(X_CODEX_TURN_STATE, HeaderValue::from_static("state-1"));
        let response = WireResponse {
            status: StatusCode::OK,
            headers,
            body: SUCCESS,
        };
        let client = Arc::new(ScriptedClient {
            responses: Mutex::new(VecDeque::from([response.clone(), response])),
            requests: Mutex::new(Vec::new()),
        });
        let config = OpenAIResponsesConfig::chatgpt_private(
            "gpt-test",
            Authentication::new(BindingChangingAuth {
                calls: Arc::new(AtomicUsize::new(0)),
            }),
        );
        let adapter = OpenAIResponsesAdapter::with_client(config, Http::from_arc(client.clone()));
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let mut request = request();
        session.begin_turn(request.clone(), None).await.unwrap();
        request
            .transcript
            .push(Arc::new(Item::text(ItemKind::Assistant, "tool round")));
        session.begin_turn(request, None).await.unwrap();
        let requests = client.requests.lock().unwrap();
        assert!(!requests[1].headers.contains_key(X_CODEX_TURN_STATE));
    }

    #[tokio::test]
    async fn public_profile_sends_no_routing_hint() {
        let client = Arc::new(ScriptedClient {
            responses: Mutex::new(VecDeque::from([WireResponse {
                status: StatusCode::OK,
                headers: sse_headers(),
                body: SUCCESS,
            }])),
            requests: Mutex::new(Vec::new()),
        });
        let adapter = OpenAIResponsesAdapter::with_client(
            OpenAIResponsesConfig::public("gpt-test", Authentication::bearer("secret")),
            Http::from_arc(client.clone()),
        );
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        session.begin_turn(request(), None).await.unwrap();
        let requests = client.requests.lock().unwrap();
        assert!(!requests[0].headers.contains_key(X_CODEX_ROUTING_HINT));
        assert!(!requests[0].headers.contains_key(X_CODEX_TURN_STATE));
    }

    #[tokio::test]
    async fn response_metadata_turn_state_updates_same_turn_retry_context() {
        const FAILED: &str = concat!(
            "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":1,\"response\":{\"id\":\"resp-1\",\"model\":\"gpt-test\"}}\n\n",
            "event: response.metadata\ndata: {\"type\":\"response.metadata\",\"sequence_number\":2,\"headers\":{\"X-Codex-Turn-State\":[\"retry-state\"]}}\n\n",
            "event: response.failed\ndata: {\"type\":\"response.failed\",\"sequence_number\":3,\"response\":{\"id\":\"resp-1\",\"model\":\"gpt-test\",\"error\":{\"code\":\"server_error\"}}}\n\n",
        );
        let client = Arc::new(ScriptedClient {
            responses: Mutex::new(VecDeque::from([
                WireResponse {
                    status: StatusCode::OK,
                    headers: sse_headers(),
                    body: FAILED,
                },
                WireResponse {
                    status: StatusCode::OK,
                    headers: sse_headers(),
                    body: SUCCESS,
                },
            ])),
            requests: Mutex::new(Vec::new()),
        });
        let config =
            OpenAIResponsesConfig::chatgpt_private("gpt-test", Authentication::bearer("secret"))
                .with_resilience(ResilienceConfig {
                    max_retries: 1,
                    retry_budget: Duration::from_secs(1),
                    attempt_timeout: None,
                    stream_idle_timeout: None,
                    initial_backoff: Duration::ZERO,
                    max_backoff: Duration::ZERO,
                });
        let adapter = OpenAIResponsesAdapter::with_client(config, Http::from_arc(client.clone()));
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        while turn.next_event(None).await.unwrap().is_some() {}
        let requests = client.requests.lock().unwrap();
        assert!(!requests[0].headers.contains_key(X_CODEX_TURN_STATE));
        assert_eq!(requests[1].headers[X_CODEX_TURN_STATE], "retry-state");
        assert_eq!(requests[0].body, requests[1].body);
    }

    struct SlowAuthentication;

    #[async_trait]
    impl AuthenticationProvider for SlowAuthentication {
        async fn authenticate(
            &self,
            _previous: Option<&AuthenticationAttempt>,
        ) -> Result<AuthenticationAttempt, HttpError> {
            sleep(Duration::from_millis(100)).await;
            Ok(AuthenticationAttempt::stateless(HeaderMap::new()))
        }
    }

    #[test]
    fn prompt_cache_modes_keys_and_redacted_debug_are_validated() {
        let config = OpenAIResponsesConfig::new("super-secret", "gpt-test");
        assert!(!format!("{config:?}").contains("super-secret"));

        let mut disabled = request();
        disabled.cache = Some(agentkit_loop::PromptCacheRequest::disabled().with_key("ignored"));
        let body = config.encode_request(&disabled).unwrap();
        assert!(body.get("prompt_cache_key").is_none());

        let mut explicit = request();
        explicit.cache = Some(agentkit_loop::PromptCacheRequest::explicit_required([]));
        assert!(config.encode_request(&explicit).is_err());

        let mut invalid_key = request();
        invalid_key.cache =
            Some(agentkit_loop::PromptCacheRequest::automatic().with_key("x".repeat(257)));
        assert!(config.encode_request(&invalid_key).is_err());
    }

    #[tokio::test]
    async fn logical_deadline_starts_before_initial_authentication() {
        let client = Arc::new(ScriptedClient {
            responses: Mutex::new(VecDeque::new()),
            requests: Mutex::new(Vec::new()),
        });
        let config =
            OpenAIResponsesConfig::public("gpt-test", Authentication::new(SlowAuthentication))
                .with_resilience(ResilienceConfig {
                    max_retries: 1,
                    retry_budget: Duration::from_millis(10),
                    attempt_timeout: Some(Duration::from_secs(1)),
                    stream_idle_timeout: Some(Duration::from_secs(1)),
                    initial_backoff: Duration::ZERO,
                    max_backoff: Duration::ZERO,
                });
        let adapter = OpenAIResponsesAdapter::with_client(config, Http::from_arc(client.clone()));
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let error = session.begin_turn(request(), None).await.err().unwrap();
        assert_eq!(
            error.provider_failure().unwrap().reason,
            ProviderFailureReason::RetryBudget
        );
        assert!(client.requests.lock().unwrap().is_empty());
    }

    struct SlowRefreshAuthentication(AtomicUsize);

    #[async_trait]
    impl AuthenticationProvider for SlowRefreshAuthentication {
        async fn authenticate(
            &self,
            previous: Option<&AuthenticationAttempt>,
        ) -> Result<AuthenticationAttempt, HttpError> {
            let call = self.0.fetch_add(1, Ordering::SeqCst);
            if call == 0 {
                assert!(previous.is_none());
            } else {
                assert!(previous.is_some());
                sleep(Duration::from_millis(100)).await;
            }
            Ok(AuthenticationAttempt::new(HeaderMap::new(), call))
        }
    }

    #[tokio::test]
    async fn logical_deadline_also_bounds_reactive_refresh() {
        let client = Arc::new(ScriptedClient {
            responses: Mutex::new(VecDeque::from([WireResponse {
                status: StatusCode::UNAUTHORIZED,
                headers: HeaderMap::new(),
                body: "",
            }])),
            requests: Mutex::new(Vec::new()),
        });
        let config = OpenAIResponsesConfig::public(
            "gpt-test",
            Authentication::new(SlowRefreshAuthentication(AtomicUsize::new(0))),
        )
        .with_resilience(ResilienceConfig {
            max_retries: 1,
            retry_budget: Duration::from_millis(10),
            attempt_timeout: Some(Duration::from_secs(1)),
            stream_idle_timeout: Some(Duration::from_secs(1)),
            initial_backoff: Duration::ZERO,
            max_backoff: Duration::ZERO,
        });
        let adapter = OpenAIResponsesAdapter::with_client(config, Http::from_arc(client));
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let error = session.begin_turn(request(), None).await.err().unwrap();
        assert_eq!(
            error.provider_failure().unwrap().reason,
            ProviderFailureReason::RetryBudget
        );
    }

    #[test]
    fn request_helpers_preserve_boundaries_cache_and_idempotency() {
        assert_eq!(frame_end(b"data: a\n\nlater\r\n\r\n"), Some((7, 2)));
        assert_ne!(
            stable_idempotency_key("session", "turn", b"one"),
            stable_idempotency_key("session", "turn", b"two")
        );

        let mut request = request();
        request.cache = Some(
            agentkit_loop::PromptCacheRequest::automatic()
                .with_retention(agentkit_loop::PromptCacheRetention::Extended),
        );
        let public = OpenAIResponsesConfig::new("secret", "gpt-test")
            .encode_request(&request)
            .unwrap();
        assert_eq!(public["prompt_cache_retention"], "24h");
        let private =
            OpenAIResponsesConfig::chatgpt_private("gpt-test", Authentication::bearer("secret"))
                .encode_request(&request)
                .unwrap();
        assert!(private.get("prompt_cache_retention").is_none());
    }

    #[test]
    fn notifications_are_wrapped_once_and_invalid_tools_and_audio_are_rejected() {
        let mut notification = request();
        notification.transcript = vec![Arc::new(Item::new(
            ItemKind::Notification,
            vec![Part::text("notice"), Part::structured(json!({"code": 7}))],
        ))];
        let encoded = OpenAIResponsesConfig::new("secret", "gpt-test")
            .encode_request(&notification)
            .unwrap();
        assert_eq!(
            encoded
                .pointer("/input/0/content/0/text")
                .and_then(Value::as_str),
            Some("<system-reminder>\nnotice\n\n{\n  \"code\": 7\n}\n</system-reminder>")
        );

        let mut invalid_tool = request();
        invalid_tool.transcript = vec![Arc::new(Item::new(
            ItemKind::Assistant,
            vec![Part::ToolCall(ToolCallPart::new(
                "call",
                "not a valid tool",
                json!({}),
            ))],
        ))];
        assert!(
            OpenAIResponsesConfig::new("secret", "gpt-test")
                .encode_request(&invalid_tool)
                .is_err()
        );

        let mut audio = request();
        audio.transcript = vec![Arc::new(Item::new(
            ItemKind::User,
            vec![Part::media(
                Modality::Audio,
                "audio/wav",
                DataRef::InlineBytes(vec![1, 2, 3]),
            )],
        ))];
        assert!(
            OpenAIResponsesConfig::new("secret", "gpt-test")
                .encode_request(&audio)
                .is_err()
        );
    }

    #[test]
    fn refusal_and_keepalive_decode_without_losing_provider_item_id() {
        let body = concat!(
            "event: keepalive\ndata: {\"type\":\"keepalive\",\"sequence_number\":0}\n\n",
            "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":1,\"response\":{\"id\":\"resp-refusal\",\"model\":\"gpt-test\"}}\n\n",
            "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"sequence_number\":2,\"output_index\":0,\"item\":{\"id\":\"refusal-item\",\"type\":\"message\"}}\n\n",
            "event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"sequence_number\":3,\"item_id\":\"refusal-item\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"refusal\"}}\n\n",
            "event: response.refusal.delta\ndata: {\"type\":\"response.refusal.delta\",\"sequence_number\":4,\"item_id\":\"refusal-item\",\"output_index\":0,\"content_index\":0,\"delta\":\"no\"}\n\n",
            "event: response.refusal.done\ndata: {\"type\":\"response.refusal.done\",\"sequence_number\":5,\"item_id\":\"refusal-item\",\"output_index\":0,\"content_index\":0,\"refusal\":\"no\"}\n\n",
            "event: response.content_part.done\ndata: {\"type\":\"response.content_part.done\",\"sequence_number\":6,\"item_id\":\"refusal-item\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"refusal\",\"refusal\":\"no\"}}\n\n",
            "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"sequence_number\":7,\"output_index\":0,\"item\":{\"id\":\"refusal-item\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"refusal\",\"refusal\":\"no\"}]}}\n\n",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":8,\"response\":{\"id\":\"resp-refusal\",\"model\":\"gpt-test\",\"status\":\"completed\"}}\n\n",
        );
        let mut decoder = ResponsesSseDecoder::new("gpt-test", "session");
        decoder.push(body.as_bytes()).unwrap();
        let result = decoder
            .finish()
            .unwrap()
            .into_iter()
            .find_map(|event| match event {
                ModelTurnEvent::Finished(result) => Some(result),
                _ => None,
            })
            .unwrap();
        assert_eq!(
            result.output_items[0].id.as_ref().unwrap().as_str(),
            "refusal-item"
        );
        assert!(matches!(
            &result.output_items[0].parts[0],
            Part::Text(text) if text.text == "no"
        ));
    }

    #[tokio::test]
    async fn static_bearer_authentication_has_a_stable_non_secret_binding() {
        let authentication = Authentication::bearer("secret");
        let first = authentication.authenticate(None).await.unwrap();
        let second = authentication.authenticate(Some(&first)).await.unwrap();
        assert!(first.binding().is_some());
        assert_eq!(first.binding(), second.binding());
        assert_ne!(first.binding(), Some("secret"));
    }

    #[tokio::test]
    async fn visible_stream_failure_is_fatal_without_replacement_capability() {
        const PARTIAL: &str = concat!(
            "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":1,\"response\":{\"id\":\"failed\",\"model\":\"gpt-test\"}}\n\n",
            "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"sequence_number\":2,\"output_index\":0,\"item\":{\"id\":\"failed-item\",\"type\":\"message\"}}\n\n",
            "event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"sequence_number\":3,\"item_id\":\"failed-item\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\"}}\n\n",
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"sequence_number\":4,\"item_id\":\"failed-item\",\"output_index\":0,\"content_index\":0,\"delta\":\"visible\"}\n\n",
        );
        let client = Arc::new(ScriptedClient {
            responses: Mutex::new(VecDeque::from([
                WireResponse {
                    status: StatusCode::OK,
                    headers: sse_headers(),
                    body: PARTIAL,
                },
                WireResponse {
                    status: StatusCode::OK,
                    headers: sse_headers(),
                    body: SUCCESS,
                },
            ])),
            requests: Mutex::new(Vec::new()),
        });
        let config =
            OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(ResilienceConfig {
                max_retries: 1,
                retry_budget: Duration::from_secs(1),
                attempt_timeout: None,
                stream_idle_timeout: None,
                initial_backoff: Duration::ZERO,
                max_backoff: Duration::ZERO,
            });
        let adapter = OpenAIResponsesAdapter::with_client(config, Http::from_arc(client.clone()));
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        let mut saw_visible = false;
        let error = loop {
            match turn.next_event(None).await {
                Ok(Some(ModelTurnEvent::Delta(Delta::AppendText { chunk, .. }))) => {
                    saw_visible |= chunk == "visible";
                }
                Ok(Some(_)) => {}
                Ok(None) => panic!("truncated attempt unexpectedly completed"),
                Err(error) => break error,
            }
        };
        assert!(saw_visible);
        assert_eq!(
            error.provider_failure().unwrap().reason,
            ProviderFailureReason::ReplayUnsafe
        );
        assert_eq!(client.requests.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn opted_in_visible_stream_failure_emits_supersession_then_replays() {
        const PARTIAL: &str = concat!(
            "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":1,\"response\":{\"id\":\"failed\",\"model\":\"gpt-test\"}}\n\n",
            "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"sequence_number\":2,\"output_index\":0,\"item\":{\"id\":\"failed-item\",\"type\":\"message\"}}\n\n",
            "event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"sequence_number\":3,\"item_id\":\"failed-item\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\"}}\n\n",
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"sequence_number\":4,\"item_id\":\"failed-item\",\"output_index\":0,\"content_index\":0,\"delta\":\"replace me\"}\n\n",
        );
        let client = Arc::new(ScriptedClient {
            responses: Mutex::new(VecDeque::from([
                WireResponse {
                    status: StatusCode::OK,
                    headers: sse_headers(),
                    body: PARTIAL,
                },
                WireResponse {
                    status: StatusCode::OK,
                    headers: sse_headers(),
                    body: SUCCESS,
                },
            ])),
            requests: Mutex::new(Vec::new()),
        });
        let config =
            OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(ResilienceConfig {
                max_retries: 1,
                retry_budget: Duration::from_secs(1),
                attempt_timeout: None,
                stream_idle_timeout: None,
                initial_backoff: Duration::ZERO,
                max_backoff: Duration::ZERO,
            });
        let adapter = OpenAIResponsesAdapter::with_client(config, Http::from_arc(client.clone()));
        let session_config = SessionConfig::new("session").with_response_attempt_supersession();
        let mut session = adapter.start_session(session_config).await.unwrap();
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        let mut saw_supersession = false;
        let mut saw_replacement = false;
        while let Some(event) = turn.next_event(None).await.unwrap() {
            match event {
                ModelTurnEvent::ResponseAttemptSuperseded => {
                    assert!(!saw_supersession);
                    saw_supersession = true;
                }
                ModelTurnEvent::Delta(Delta::AppendText { chunk, .. }) if chunk == "hello" => {
                    assert!(saw_supersession);
                    saw_replacement = true;
                }
                _ => {}
            }
        }
        assert!(saw_supersession);
        assert!(saw_replacement);
        assert_eq!(client.requests.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn performs_only_one_reactive_refresh() {
        let calls = Arc::new(AtomicUsize::new(0));
        let client = Arc::new(ScriptedClient {
            responses: Mutex::new(VecDeque::from([
                WireResponse {
                    status: StatusCode::UNAUTHORIZED,
                    headers: HeaderMap::new(),
                    body: "",
                },
                WireResponse {
                    status: StatusCode::UNAUTHORIZED,
                    headers: HeaderMap::new(),
                    body: "",
                },
            ])),
            requests: Mutex::new(Vec::new()),
        });
        let config = OpenAIResponsesConfig::public(
            "gpt-test",
            Authentication::new(RefreshingAuth {
                calls: calls.clone(),
            }),
        );
        let adapter = OpenAIResponsesAdapter::with_client(config, Http::from_arc(client.clone()));
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        assert!(session.begin_turn(request(), None).await.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(client.requests.lock().unwrap().len(), 2);
    }

    #[test]
    fn private_audio_and_media_tool_outputs_preserve_multimodal_content() {
        let config =
            OpenAIResponsesConfig::chatgpt_private("gpt-test", Authentication::bearer("secret"));
        let mut audio = request();
        audio.transcript = vec![Arc::new(Item::new(
            ItemKind::User,
            vec![Part::media(
                Modality::Audio,
                "audio/wav",
                DataRef::InlineBytes(vec![1, 2, 3]),
            )],
        ))];
        let encoded = config.encode_request(&audio).unwrap();
        assert_eq!(encoded["input"][0]["content"][0]["type"], "input_audio");
        assert_eq!(
            encoded["input"][0]["content"][0]["audio_url"],
            "data:audio/wav;base64,AQID"
        );

        let mut tool = request();
        tool.transcript = vec![Arc::new(Item::new(
            ItemKind::Tool,
            vec![Part::ToolResult(agentkit_core::ToolResultPart::success(
                "call-1",
                ToolOutput::parts(vec![
                    Part::text("screenshot"),
                    Part::media(
                        Modality::Image,
                        "image/png",
                        DataRef::InlineBytes(vec![1, 2, 3]),
                    ),
                ]),
            ))],
        ))];
        let encoded = config.encode_request(&tool).unwrap();
        let output = encoded["input"][0]["output"].as_array().unwrap();
        assert_eq!(output[0]["type"], "input_text");
        assert_eq!(output[1]["type"], "input_image");
    }

    #[test]
    fn media_validation_rejects_noncanonical_base64_and_unsafe_uris() {
        let config = OpenAIResponsesConfig::new("secret", "gpt-test");
        for data in [
            DataRef::InlineText("%%%".into()),
            DataRef::Uri("file:///tmp/private.png".into()),
            DataRef::Uri("custom://artifact/image".into()),
            DataRef::Uri("data:image/jpeg;base64,AQID".into()),
        ] {
            let mut invalid = request();
            invalid.transcript = vec![Arc::new(Item::new(
                ItemKind::User,
                vec![Part::media(Modality::Image, "image/png", data)],
            ))];
            assert!(config.encode_request(&invalid).is_err());
        }
        let mut valid = request();
        valid.transcript = vec![Arc::new(Item::new(
            ItemKind::User,
            vec![Part::media(
                Modality::Image,
                "image/png",
                DataRef::Uri("https://example.com/image.png".into()),
            )],
        ))];
        assert!(config.encode_request(&valid).is_ok());
    }

    #[test]
    fn generated_image_output_is_persisted_and_replayed_across_models() {
        let wire = concat!(
            "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":1,\"response\":{\"id\":\"resp-image\",\"model\":\"gpt-test\"}}\n\n",
            "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"sequence_number\":2,\"output_index\":0,\"item\":{\"id\":\"image-1\",\"type\":\"image_generation_call\"}}\n\n",
            "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"sequence_number\":3,\"output_index\":0,\"item\":{\"id\":\"image-1\",\"type\":\"image_generation_call\",\"status\":\"completed\",\"revised_prompt\":\"safer prompt\",\"result\":\"AQID\"}}\n\n",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":4,\"response\":{\"id\":\"resp-image\",\"model\":\"gpt-test\",\"status\":\"completed\"}}\n\n",
        );
        let mut decoder = ResponsesSseDecoder::with_policy(
            "gpt-test",
            "session",
            OpenAIResponsesProfile::ChatGptPrivate,
            true,
            Some("test-authentication-binding"),
            Arc::new(Mutex::new(None)),
            OpenAIResponsesLimits::default(),
        );
        decoder.push(wire.as_bytes()).unwrap();
        let events = decoder.finish().unwrap();
        let deltas = events
            .iter()
            .filter_map(|event| match event {
                ModelTurnEvent::Delta(delta) => Some(delta),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert!(matches!(
            deltas.as_slice(),
            [
                Delta::BeginPart {
                    part_id: begin,
                    kind: PartKind::Text,
                },
                Delta::AppendText {
                    part_id: append,
                    chunk,
                },
                Delta::CommitPart { part },
            ] if begin.as_str() == "generated-image-0"
                && append == begin
                && chunk == "[Image #1]"
                && matches!(part.as_ref(), Part::Text(committed) if committed.text == "[Image #1]")
        ));
        let result = events
            .iter()
            .find_map(|event| match event {
                ModelTurnEvent::Finished(result) => Some(result),
                _ => None,
            })
            .unwrap();
        let Part::Media(media) = &result.output_items[0].parts[0] else {
            panic!("generated image was not persisted as media");
        };
        assert_eq!(media.data, DataRef::InlineBytes(vec![1, 2, 3]));
        assert!(media.metadata.contains_key(CONTINUATION_METADATA));
        assert!(media.metadata.contains_key(GENERATED_IMAGE_METADATA));

        let replay = TurnRequest {
            transcript: result.output_items.clone(),
            ..request()
        };
        let config = OpenAIResponsesConfig::chatgpt_private(
            "gpt-cross-model",
            Authentication::bearer("secret"),
        );
        let encoded =
            encode_request_bound(&config, &replay, Some("test-authentication-binding")).unwrap();
        assert_eq!(encoded["input"][0]["type"], "image_generation_call");
        assert_eq!(encoded["input"][0]["result"], "AQID");

        let bounded = config.with_limits(OpenAIResponsesLimits {
            max_text_bytes: 3,
            ..OpenAIResponsesLimits::default()
        });
        assert!(
            encode_request_bound(&bounded, &replay, Some("test-authentication-binding")).is_err()
        );
    }

    #[test]
    fn private_unknown_events_are_ignored_and_statusless_failures_retry_unless_permanent() {
        let unknown = b"event: response.future_hint\ndata: {\"type\":\"response.future_hint\",\"sequence_number\":1}\n\n";
        let mut private = ResponsesSseDecoder::with_policy(
            "gpt-test",
            "session",
            OpenAIResponsesProfile::ChatGptPrivate,
            true,
            Some("binding"),
            Arc::new(Mutex::new(None)),
            OpenAIResponsesLimits::default(),
        );
        assert!(private.push(unknown).is_ok());
        let mut public = ResponsesSseDecoder::new("gpt-test", "session");
        assert!(public.push(unknown).is_err());

        assert!(stream_failure_retryable(
            OpenAIResponsesProfile::ChatGptPrivate,
            &json!({"type": "error", "error": {"type": "brand_new_error", "code": "never_seen_before"}}),
            "error",
        ));
        assert!(!stream_failure_retryable(
            OpenAIResponsesProfile::ChatGptPrivate,
            &json!({"type": "error", "error": {"type": "invalid_request_error", "code": "invalid_prompt"}}),
            "error",
        ));
    }

    #[test]
    fn serialized_request_limit_is_configurable() {
        let config =
            OpenAIResponsesConfig::new("secret", "gpt-test").with_limits(OpenAIResponsesLimits {
                max_request_bytes: 16,
                max_text_bytes: 8,
                ..OpenAIResponsesLimits::default()
            });
        assert!(config.encode_request(&request()).is_err());
    }

    #[test]
    fn item_and_text_defaults_preserve_public_bounds() {
        let limits = OpenAIResponsesLimits::default();
        assert_eq!(limits.max_items, 100_000);
        assert_eq!(limits.max_text_bytes, 8 * 1024 * 1024);
    }

    #[test]
    fn zero_and_inconsistent_limits_are_rejected() {
        for limits in [
            OpenAIResponsesLimits {
                max_items: 0,
                ..OpenAIResponsesLimits::default()
            },
            OpenAIResponsesLimits {
                max_text_bytes: DEFAULT_MAX_REQUEST_BYTES + 1,
                ..OpenAIResponsesLimits::default()
            },
            OpenAIResponsesLimits {
                max_attempt_bytes: DEFAULT_MAX_WIRE_BYTES + 1,
                ..OpenAIResponsesLimits::default()
            },
        ] {
            let config = OpenAIResponsesConfig::new("secret", "gpt-test").with_limits(limits);
            assert!(OpenAIResponsesAdapter::new(config).is_err());
        }
    }

    #[test]
    fn request_item_and_text_limits_are_configurable() {
        let mut too_many = request();
        too_many
            .transcript
            .push(Arc::new(Item::text(ItemKind::User, "again")));
        let item_bounded =
            OpenAIResponsesConfig::new("secret", "gpt-test").with_limits(OpenAIResponsesLimits {
                max_items: 1,
                ..OpenAIResponsesLimits::default()
            });
        assert!(item_bounded.encode_request(&too_many).is_err());

        let text_bounded =
            OpenAIResponsesConfig::new("secret", "gpt-test").with_limits(OpenAIResponsesLimits {
                max_text_bytes: 4,
                ..OpenAIResponsesLimits::default()
            });
        assert!(text_bounded.encode_request(&request()).is_err());
    }

    #[test]
    fn event_traffic_and_response_limits_are_independent() {
        let decoder = |limits| {
            ResponsesSseDecoder::with_policy(
                "gpt-test",
                "session",
                OpenAIResponsesProfile::Public,
                true,
                Some("test-authentication-binding"),
                Arc::new(Mutex::new(None)),
                limits,
            )
        };

        let mut traffic_unbounded = decoder(OpenAIResponsesLimits {
            max_items: 3,
            ..OpenAIResponsesLimits::default()
        });
        traffic_unbounded.push(SUCCESS.as_bytes()).unwrap();
        assert!(traffic_unbounded.finish().is_ok());

        let outside_index = concat!(
            "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp-1\",\"model\":\"gpt-test\"}}\n\n",
            "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"id\":\"msg-1\",\"type\":\"message\"}}\n\n",
        );
        let mut index_bounded = decoder(OpenAIResponsesLimits {
            max_items: 1,
            ..OpenAIResponsesLimits::default()
        });
        assert!(index_bounded.push(outside_index.as_bytes()).is_err());

        let mut text_bounded = decoder(OpenAIResponsesLimits {
            max_text_bytes: 4,
            ..OpenAIResponsesLimits::default()
        });
        assert!(text_bounded.push(SUCCESS.as_bytes()).is_err());
    }

    #[test]
    fn private_response_status_retry_policy_is_scoped() {
        assert!(retryable_response_status(
            StatusCode::NOT_FOUND,
            OpenAIResponsesProfile::ChatGptPrivate,
        ));
        assert!(retryable_response_status(
            StatusCode::from_u16(529).unwrap(),
            OpenAIResponsesProfile::ChatGptPrivate,
        ));
        assert!(!retryable_response_status(
            StatusCode::NOT_FOUND,
            OpenAIResponsesProfile::Public,
        ));
    }

    #[tokio::test]
    async fn private_http_529_retries_and_custom_attribution_is_sent() {
        let status_529 = StatusCode::from_u16(529).unwrap();
        let client = Arc::new(ScriptedClient {
            responses: Mutex::new(VecDeque::from([
                WireResponse {
                    status: status_529,
                    headers: HeaderMap::new(),
                    body: "",
                },
                WireResponse {
                    status: StatusCode::OK,
                    headers: sse_headers(),
                    body: SUCCESS,
                },
            ])),
            requests: Mutex::new(Vec::new()),
        });
        let config =
            OpenAIResponsesConfig::chatgpt_private("gpt-test", Authentication::bearer("secret"))
                .with_user_agent("example-client/test")
                .with_originator("example-client")
                .with_resilience(ResilienceConfig {
                    max_retries: 1,
                    retry_budget: Duration::from_secs(1),
                    attempt_timeout: None,
                    stream_idle_timeout: None,
                    initial_backoff: Duration::ZERO,
                    max_backoff: Duration::ZERO,
                });
        let adapter = OpenAIResponsesAdapter::with_client(config, Http::from_arc(client.clone()));
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        session.begin_turn(request(), None).await.unwrap();
        let requests = client.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].headers["user-agent"], "example-client/test");
        assert_eq!(requests[0].headers["originator"], "example-client");
    }

    #[tokio::test]
    async fn attempt_deadline_bounds_continuously_active_stream() {
        let client = Arc::new(ActiveStreamClient {
            prelude: None,
            requests: AtomicUsize::new(0),
        });
        let config =
            OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(ResilienceConfig {
                max_retries: 0,
                retry_budget: Duration::from_secs(1),
                attempt_timeout: Some(Duration::from_millis(10)),
                stream_idle_timeout: Some(Duration::from_millis(100)),
                initial_backoff: Duration::ZERO,
                max_backoff: Duration::ZERO,
            });
        let adapter = OpenAIResponsesAdapter::with_client(config, Http::from_arc(client.clone()));
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        let error = turn.next_event(None).await.unwrap_err();
        assert_eq!(
            error.provider_failure().unwrap().last_attempt_reason,
            Some(ProviderFailureReason::AttemptTimeout)
        );
        assert_eq!(client.requests.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn reset_after_http_completion_is_not_replayable() {
        struct ResetAfterCompletion;
        #[async_trait]
        impl HttpClient for ResetAfterCompletion {
            async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
                Ok(HttpResponse::new(
                    StatusCode::OK,
                    sse_headers(),
                    request.url,
                    Box::pin(stream::iter([
                        Ok(agentkit_http::Bytes::from_static(SUCCESS.as_bytes())),
                        Err(HttpError::Body("connection reset".into())),
                    ])),
                ))
            }
        }
        let adapter = OpenAIResponsesAdapter::with_client(
            OpenAIResponsesConfig::new("secret", "gpt-test"),
            Http::new(ResetAfterCompletion),
        );
        let mut session = adapter
            .start_session(SessionConfig::new("session").with_response_attempt_supersession())
            .await
            .unwrap();
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        let error = loop {
            match turn.next_event(None).await {
                Ok(Some(_)) => (),
                Ok(None) => panic!("accepted a reset"),
                Err(error) => break error,
            }
        };
        assert_eq!(
            error.provider_failure().unwrap().reason,
            ProviderFailureReason::ReplayUnsafe
        );
    }

    #[test]
    fn terminal_timeout_rejects_unfinished_frames_and_truncated_bodies() {
        for partial in [true, false] {
            let mut decoder = ResponsesSseDecoder::new("gpt-test", "session");
            decoder.push(SUCCESS.as_bytes()).unwrap();
            decoder.process_all_pending().unwrap();
            let mut headers = sse_headers();
            if partial {
                decoder.push(b"data: \xff\n").unwrap();
            } else {
                headers.insert("content-length", "999999".parse().unwrap());
            }
            let mut attempt = LiveAttempt::new(
                LiveBody::Http(Box::pin(stream::pending())),
                TruncatedStreamDetector::from_headers(&headers),
                decoder,
            );
            let error = attempt.finish_http_drain().unwrap_err();
            assert_eq!(
                error.provider_failure().unwrap().reason,
                ProviderFailureReason::Protocol
            );
            assert!(!attempt.closed);
        }
    }

    #[tokio::test]
    async fn comments_after_completion_cannot_postpone_eof_validation_forever() {
        let client = Arc::new(ActiveStreamClient {
            prelude: Some(SUCCESS),
            requests: AtomicUsize::new(0),
        });
        let config =
            OpenAIResponsesConfig::new("secret", "gpt-test").with_resilience(ResilienceConfig {
                max_retries: 1,
                max_backoff: Duration::ZERO,
                stream_idle_timeout: Some(Duration::from_millis(100)),
                ..ResilienceConfig::unbounded()
            });
        let adapter = OpenAIResponsesAdapter::with_client(config, Http::from_arc(client.clone()));
        let mut session = adapter
            .start_session(SessionConfig::new("session").with_response_attempt_supersession())
            .await
            .unwrap();
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                match turn.next_event(None).await.unwrap() {
                    Some(ModelTurnEvent::Finished(_)) => break,
                    Some(ModelTurnEvent::ResponseAttemptSuperseded) | None => {
                        panic!("lost completed response")
                    }
                    Some(_) => (),
                }
            }
        })
        .await
        .expect("comments extended the terminal drain");
        assert_eq!(client.requests.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn keepalive_only_sse_stream_stalls_and_retries() {
        let client = Arc::new(ActiveStreamClient {
            prelude: None,
            requests: AtomicUsize::new(0),
        });
        let config = OpenAIResponsesConfig::new("secret", "gpt-test")
            .with_progress_timeouts(Some(Duration::from_millis(20)), None)
            .with_resilience(ResilienceConfig {
                max_retries: 1,
                retry_budget: Duration::from_secs(1),
                attempt_timeout: None,
                stream_idle_timeout: Some(Duration::from_millis(100)),
                initial_backoff: Duration::ZERO,
                max_backoff: Duration::ZERO,
            });
        let adapter = OpenAIResponsesAdapter::with_client(config, Http::from_arc(client.clone()));
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        let error = turn.next_event(None).await.unwrap_err();
        let failure = error.provider_failure().unwrap();
        assert_eq!(failure.reason, ProviderFailureReason::RetryExhausted);
        assert_eq!(
            failure.last_attempt_reason,
            Some(ProviderFailureReason::IdleTimeout)
        );
        assert_eq!(client.requests.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn first_progress_bound_covers_waiting_for_response_headers() {
        const FIRST: Duration = Duration::from_millis(600);
        const DELAY: Duration = Duration::from_millis(450);
        for delay in [None, Some(DELAY)] {
            let client = Arc::new(DelayedHeadersClient {
                delay,
                sent: Mutex::new(Vec::new()),
            });
            let config = OpenAIResponsesConfig::new("secret", "gpt-test")
                .with_progress_timeouts(Some(FIRST), None)
                .with_resilience(ResilienceConfig {
                    max_retries: 1,
                    retry_budget: Duration::from_secs(5),
                    attempt_timeout: None,
                    stream_idle_timeout: None,
                    initial_backoff: Duration::ZERO,
                    max_backoff: Duration::ZERO,
                });
            let adapter =
                OpenAIResponsesAdapter::with_client(config, Http::from_arc(client.clone()));
            let mut session = adapter
                .start_session(SessionConfig::new("session"))
                .await
                .unwrap();
            let started = Instant::now();
            let mut turn = session.begin_turn(request(), None).await.unwrap();
            let events = tokio::time::timeout(Duration::from_secs(3), async {
                let mut events = Vec::new();
                while let Some(event) = turn.next_event(None).await.unwrap() {
                    events.push(event);
                }
                events
            })
            .await
            .expect("an attempt without headers or progress must not hang");
            assert!(
                events
                    .iter()
                    .any(|event| matches!(event, ModelTurnEvent::Finished(_)))
            );
            let sent = client.sent.lock().unwrap();
            assert_eq!(sent.len(), 2, "{delay:?}");
            // The bound starts inside begin_turn, before the client sees the request.
            let elapsed = sent[1] - started;
            assert!(elapsed >= FIRST, "{delay:?}: {elapsed:?}");
            let first_attempt = sent[1] - sent[0];
            // Waiting for headers counts against the same bound; without that the
            // delayed attempt would last at least FIRST + DELAY.
            assert!(
                first_attempt < FIRST + DELAY,
                "{delay:?}: {first_attempt:?}"
            );
        }
    }

    #[tokio::test]
    async fn aggregate_wire_limit_spans_retries() {
        let client = Arc::new(ScriptedClient {
            responses: Mutex::new(VecDeque::from([
                WireResponse {
                    status: StatusCode::OK,
                    headers: sse_headers(),
                    body: "1234567890",
                },
                WireResponse {
                    status: StatusCode::OK,
                    headers: sse_headers(),
                    body: "1234567890",
                },
            ])),
            requests: Mutex::new(Vec::new()),
        });
        let config = OpenAIResponsesConfig::new("secret", "gpt-test")
            .with_limits(OpenAIResponsesLimits {
                max_request_bytes: DEFAULT_MAX_REQUEST_BYTES,
                max_attempt_bytes: 10,
                max_wire_bytes: 15,
                max_items: DEFAULT_MAX_ITEMS,
                max_text_bytes: 8,
            })
            .with_resilience(ResilienceConfig {
                max_retries: 3,
                retry_budget: Duration::from_secs(1),
                attempt_timeout: None,
                stream_idle_timeout: None,
                initial_backoff: Duration::ZERO,
                max_backoff: Duration::ZERO,
            });
        let adapter = OpenAIResponsesAdapter::with_client(config, Http::from_arc(client.clone()));
        let mut session = adapter
            .start_session(SessionConfig::new("session"))
            .await
            .unwrap();
        let mut turn = session.begin_turn(request(), None).await.unwrap();
        let error = turn.next_event(None).await.unwrap_err();
        assert_eq!(
            error.provider_failure().unwrap().reason,
            ProviderFailureReason::Protocol
        );
        assert_eq!(client.requests.lock().unwrap().len(), 2);
    }

    #[test]
    fn responses_sse_decoder_handles_split_delimiters_and_compaction() {
        let mut decoder = ResponsesSseDecoder::new("gpt-test", "session");
        let mut stream = String::new();
        stream.push_str("event: response.created\r\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"status\":\"in_progress\",\"output\":[]}}\r\n\r\n");
        stream.push_str("event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"msg_1\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}\n\n");
        stream.push_str("data: {\"type\":\"response.content_part.added\",\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\"}}\r\r");
        for i in 0..80 {
            stream.push_str(&format!(
                "event: response.output_text.delta\r\ndata: {{\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"delta\":\"chunk-{i}-{}\"}}\r\n\r\n",
                "a".repeat(64)
            ));
        }
        let mut events = Vec::new();
        for chunk in stream.as_bytes().chunks(3) {
            decoder.push(chunk).unwrap();
            loop {
                while let Some(ev) = decoder.pop_event() {
                    events.push(ev);
                }
                decoder.process_pending().unwrap();
                if decoder.peek_event().is_none() {
                    break;
                }
            }
        }
        assert_eq!(events.len(), 81);
    }

    #[test]
    fn responses_sse_decoder_handles_multiline_payload_and_reclaims_prefix() {
        let mut decoder = ResponsesSseDecoder::new("gpt-test", "session");
        decoder.buffer = Zeroizing::new(Vec::with_capacity(64 * 1024));
        let capacity = decoder.buffer.capacity();
        let multiline = concat!(
            "event: response.created\n",
            "data: {\"type\":\"response.created\",\n",
            "data: \"response\":{\"id\":\"resp_1\",\n",
            "data: \"status\":\"in_progress\",\"output\":[]}}\n\n",
            "event: response.output_item.added\n",
            "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"msg_1\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}\n\n",
            "event: response.content_part.added\n",
            "data: {\"type\":\"response.content_part.added\",\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\"}}\n\n",
        );
        decoder.push(multiline.as_bytes()).unwrap();
        let mut burst = String::with_capacity(64 * 1024);
        burst.push_str("event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"delta\":\"");
        burst.push_str(&"a".repeat(20 * 1024));
        burst.push_str("\"}\n\n");
        burst.push_str("event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"delta\":\"");
        burst.push_str(&"b".repeat(40 * 1024));
        decoder.push(burst.as_bytes()).unwrap();
        assert!(decoder.pop_event().is_some());
        assert!(decoder.pop_event().is_some());
        decoder.process_pending().unwrap();
        decoder.push(&vec![b'c'; 8 * 1024]).unwrap();
        assert_eq!(decoder.buffer.capacity(), capacity);
    }

    #[test]
    fn fast_delta_path_preserves_null_sequence_and_event_mismatch_errors() {
        let mut decoder = ResponsesSseDecoder::new("gpt-5", "sess-1");
        decoder
            .push_json(br#"{"type":"response.created","sequence_number":0,"response":{"id":"resp_1","model":"gpt-5","status":"in_progress","output":[]}}"#)
            .unwrap();
        decoder
            .push_json(br#"{"type":"response.output_item.added","sequence_number":1,"output_index":0,"item":{"type":"message","id":"msg_1","status":"in_progress","role":"assistant","content":[]}}"#)
            .unwrap();
        decoder
            .push_json(br#"{"type":"response.content_part.added","sequence_number":2,"item_id":"msg_1","output_index":0,"content_index":0,"part":{"type":"output_text","text":""}}"#)
            .unwrap();

        // Explicit null sequence_number must still be rejected as non-u64.
        let err = decoder
            .push_json(br#"{"type":"response.output_text.delta","sequence_number":null,"item_id":"msg_1","output_index":0,"content_index":0,"delta":"hi"}"#)
            .unwrap_err();
        assert!(
            err.error
                .to_string()
                .contains("sequence is not an unsigned integer"),
            "unexpected error: {}",
            err.error
        );

        // Mismatched SSE event header must still be rejected on the fast delta path.
        let mut decoder2 = ResponsesSseDecoder::new("gpt-5", "sess-1");
        let err = decoder2
            .push(b"event: wrong.event\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"delta\":\"hi\"}\n\n")
            .unwrap_err();
        assert!(
            err.error.to_string().contains("event name/type mismatch"),
            "unexpected error: {}",
            err.error
        );
    }

    #[test]
    fn fast_delta_borrows_strings_rejects_arrays_and_validates_skipped_fields() {
        let plain: FastDeltaEvent<'_> = serde_json::from_slice(
            br#"{"type":"response.output_text.delta","item_id":"msg","delta":"hi"}"#,
        )
        .unwrap();
        assert!(matches!(
            plain.item_id.unwrap().0,
            std::borrow::Cow::Borrowed("msg")
        ));
        assert!(matches!(
            plain.delta.unwrap().0,
            std::borrow::Cow::Borrowed("hi")
        ));
        let escaped: FastDeltaEvent<'_> = serde_json::from_slice(
            br#"{"type":"response.output_text.delta","item_id":"m\u0073g","delta":"h\u0069"}"#,
        )
        .unwrap();
        assert!(matches!(
            escaped.item_id.unwrap().0,
            std::borrow::Cow::Owned(ref s) if s == "msg"
        ));

        let mut decoder = ResponsesSseDecoder::new("gpt-5", "sess-1");
        decoder
            .push_json(br#"{"type":"response.created","sequence_number":0,"response":{"id":"resp_1","model":"gpt-5","status":"in_progress","output":[]}}"#)
            .unwrap();
        decoder
            .push_json(br#"{"type":"response.output_item.added","sequence_number":1,"output_index":0,"item":{"type":"message","id":"msg_1","status":"in_progress","role":"assistant","content":[]}}"#)
            .unwrap();
        decoder
            .push_json(br#"{"type":"response.content_part.added","sequence_number":2,"item_id":"msg_1","output_index":0,"content_index":0,"part":{"type":"output_text","text":""}}"#)
            .unwrap();

        // Positional array must be rejected instead of accepted as FastDeltaEvent.
        assert!(
            decoder
                .push_json(br#"["response.output_text.delta",3,"msg_1",0,0,null,"hello"]"#)
                .is_err()
        );

        // Out-of-range skipped number must fail frame validation.
        assert!(
            decoder
                .push_json(br#"{"type":"response.output_text.delta","sequence_number":3,"item_id":"msg_1","output_index":0,"content_index":0,"delta":"hello","extra":1e400}"#)
                .is_err()
        );
    }

    #[test]
    fn validate_base64_matches_canonical_roundtrip() {
        let cases = [
            "", "A", "AA", "AAA", "====", "A===", "AA==", "AB==", "AQ==", "AR==", "AQE=", "AQF=",
            "AQID", "AQID\n", "AQ=D", "QUFBQUFB", "+/9=", "+/8=",
        ];
        for case in cases {
            let expected = STANDARD
                .decode(case)
                .ok()
                .is_some_and(|decoded| !decoded.is_empty() && STANDARD.encode(&decoded) == case);
            assert_eq!(
                validate_base64(case, "test").is_ok(),
                expected,
                "mismatch for base64 input {case:?}"
            );
        }
        for input in ["AB==", "AQF="] {
            let err = validate_base64(input, "inline media").unwrap_err();
            assert!(
                matches!(
                    err,
                    OpenAIResponsesError::InvalidRequest(ref detail)
                        if detail == "Responses inline media is not valid base64"
                ),
                "unexpected detail for {input}: {err:?}"
            );
        }
        for len in 1..=32 {
            let raw: Vec<u8> = (0..len).map(|i| (i * 37) as u8).collect();
            let encoded = STANDARD.encode(&raw);
            assert!(validate_base64(&encoded, "test").is_ok());
        }
    }

    #[test]
    fn cached_encoding_matches_uncached_and_never_caches_encrypted_reasoning() {
        let make_tool = |name: &str| {
            Arc::new(
                serde_json::from_value(json!({
                    "name": name,
                    "description": format!("Run {name}"),
                    "input_schema": {
                        "type": "object",
                        "properties": { "path": { "type": "string" } }
                    },
                    "annotations": {
                        "read_only_hint": false,
                        "destructive_hint": false,
                        "idempotent_hint": false,
                        "needs_approval_hint": false,
                        "supports_streaming_hint": false
                    },
                    "metadata": {}
                }))
                .unwrap(),
            )
        };
        let tools_one: Arc<[_]> = Arc::from([make_tool("read_file")]);
        let tools_two: Arc<[_]> = Arc::from([make_tool("read_file"), make_tool("write_file")]);

        let cfg = OpenAIResponsesConfig::new("secret", "gpt-test")
            .with_reasoning_effort("medium")
            .with_max_output_tokens(2048);
        let binding = Some("account-a");

        // Build an encrypted reasoning part carrying authentication-bound continuation metadata.
        let mut reasoning = ReasoningPart::summary("summary");
        reasoning.metadata = continuation_metadata(
            "gpt-test",
            "session",
            binding,
            "resp_1",
            "rs_123",
            0,
            "reasoning",
            Some("super-secret-encrypted-blob"),
        );

        let mut tx: Vec<Arc<Item>> = vec![
            Arc::new(Item::text(ItemKind::System, "System prompt")),
            Arc::new(Item::text(ItemKind::User, "Inspect code")),
            Arc::new(Item::new(
                ItemKind::Assistant,
                vec![
                    Part::Reasoning(reasoning),
                    Part::Text(TextPart::new("Calling tool")),
                    Part::ToolCall(ToolCallPart::new(
                        "call_1",
                        "read_file",
                        json!({"path": "lib.rs"}),
                    )),
                ],
            )),
            Arc::new(Item::new(
                ItemKind::Tool,
                vec![Part::ToolResult(agentkit_core::ToolResultPart::success(
                    "call_1",
                    ToolOutput::text("pub fn ok() {}"),
                ))],
            )),
        ];

        let mut cache = ResponsesWireCache::default();
        let req1 = TurnRequest {
            session_id: SessionId::new("session"),
            turn_id: TurnId::new("t1"),
            transcript: tx.clone(),
            available_tools: Arc::clone(&tools_one),
            cache: Some(agentkit_loop::PromptCacheRequest::automatic().with_key("cache-k")),
            metadata: MetadataMap::new(),
        };
        let cached1 = encode_request_bound_bytes_cached(&cfg, &req1, binding, &mut cache).unwrap();
        let uncached1 = encode_request_bound_bytes(&cfg, &req1, binding).unwrap();
        assert_eq!(cached1.as_slice(), uncached1.as_slice());
        // The assistant item carrying encrypted reasoning MUST NOT be cached;
        // only the 3 non-sensitive items (system, user, tool) are cached.
        assert_eq!(cache.cached_item_count(), 3);

        // Turn 2: append follow-up user turn and update tools -> byte-for-byte parity.
        tx.push(Arc::new(Item::text(ItemKind::User, "Follow up")));
        let req2 = TurnRequest {
            session_id: SessionId::new("session"),
            turn_id: TurnId::new("t2"),
            transcript: tx.clone(),
            available_tools: Arc::clone(&tools_two),
            cache: Some(agentkit_loop::PromptCacheRequest::automatic().with_key("cache-k")),
            metadata: MetadataMap::new(),
        };
        let cached2 = encode_request_bound_bytes_cached(&cfg, &req2, binding, &mut cache).unwrap();
        let uncached2 = encode_request_bound_bytes(&cfg, &req2, binding).unwrap();
        assert_eq!(cached2.as_slice(), uncached2.as_slice());
        assert_eq!(cache.cached_item_count(), 4);
        // Continuation gap at index 2 stayed aligned via Skipped slot -> zero rebuilds.
        assert_eq!(cache.index_rebuilds, 0);

        // Turn 3: mutate item via Arc::make_mut, drop encrypted item, and switch
        // authentication_binding -> old cache cleared cleanly and parity holds.
        Arc::make_mut(&mut tx[1]).parts = vec![Part::Text(TextPart::new("Edited prompt"))];
        tx.remove(2);
        let req3 = TurnRequest {
            session_id: SessionId::new("session"),
            turn_id: TurnId::new("t3"),
            transcript: tx,
            available_tools: Arc::clone(&tools_two),
            cache: None,
            metadata: MetadataMap::new(),
        };
        let cached3 =
            encode_request_bound_bytes_cached(&cfg, &req3, Some("account-b"), &mut cache).unwrap();
        let uncached3 = encode_request_bound_bytes(&cfg, &req3, Some("account-b")).unwrap();
        assert_eq!(cached3.as_slice(), uncached3.as_slice());
        assert_eq!(cache.cached_item_count(), 4);
    }

    #[test]
    fn cached_encoder_excludes_nested_continuation_and_sensitive_schemas_and_bounds_staging() {
        let binding = Some("account-a");
        let mut nested_reasoning = ReasoningPart::summary("hidden");
        nested_reasoning.metadata = continuation_metadata(
            "gpt-test",
            "session",
            binding,
            "resp_1",
            "rs_nested",
            0,
            "reasoning",
            Some("nested-secret"),
        );

        let tool_with_encrypted_schema = Arc::new(
            serde_json::from_value(json!({
                "name": "secret_tool",
                "description": "Has encrypted_content in schema",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "encrypted_content": { "type": "string", "const": "sensitive-literal" }
                    }
                },
                "annotations": {
                    "read_only_hint": false,
                    "destructive_hint": false,
                    "idempotent_hint": false,
                    "needs_approval_hint": false,
                    "supports_streaming_hint": false
                },
                "metadata": {}
            }))
            .unwrap(),
        );

        let cfg = OpenAIResponsesConfig::new("secret", "gpt-test");
        let req = TurnRequest {
            session_id: SessionId::new("session"),
            turn_id: TurnId::new("t1"),
            transcript: vec![Arc::new(Item::new(
                ItemKind::Tool,
                vec![Part::ToolResult(agentkit_core::ToolResultPart::success(
                    "call_1",
                    ToolOutput::Parts(vec![Part::Reasoning(nested_reasoning)]),
                ))],
            ))],
            available_tools: Arc::from([tool_with_encrypted_schema]),
            cache: None,
            metadata: MetadataMap::new(),
        };

        let mut cache = ResponsesWireCache::default();
        let cached = encode_request_bound_bytes_cached(&cfg, &req, binding, &mut cache).unwrap();
        let uncached = encode_request_bound_bytes(&cfg, &req, binding).unwrap();
        assert_eq!(cached.as_slice(), uncached.as_slice());
        assert_eq!(cache.cached_item_count(), 0);
        assert!(cache.tools.is_empty());
        assert!(cache.toolset.is_none());

        // Sensitive metadata on nested TextPart (ToolOutput::Parts) and FilePart
        // (ToolOutput::Files) must also be excluded from the non-zeroizing cache.
        let mut sensitive_text = TextPart::new("result");
        sensitive_text
            .metadata
            .insert("encrypted_content".into(), json!("sensitive"));
        let mut sensitive_file = agentkit_core::FilePart::new(DataRef::inline_text("hello"));
        sensitive_file
            .metadata
            .insert("encrypted_content".into(), json!("sensitive-file"));
        let nested_meta_req = TurnRequest {
            session_id: SessionId::new("session"),
            turn_id: TurnId::new("t1b"),
            transcript: vec![
                Arc::new(Item::new(
                    ItemKind::Tool,
                    vec![Part::ToolResult(agentkit_core::ToolResultPart::success(
                        "call_2",
                        ToolOutput::Parts(vec![Part::Text(sensitive_text)]),
                    ))],
                )),
                Arc::new(Item::new(
                    ItemKind::Tool,
                    vec![Part::ToolResult(agentkit_core::ToolResultPart::success(
                        "call_3",
                        ToolOutput::Files(vec![sensitive_file]),
                    ))],
                )),
            ],
            available_tools: Arc::from([]),
            cache: None,
            metadata: MetadataMap::new(),
        };
        let mut meta_cache = ResponsesWireCache::default();
        let cached_meta =
            encode_request_bound_bytes_cached(&cfg, &nested_meta_req, None, &mut meta_cache)
                .unwrap();
        let uncached_meta = encode_request_bound_bytes(&cfg, &nested_meta_req, None).unwrap();
        assert_eq!(cached_meta.as_slice(), uncached_meta.as_slice());
        assert_eq!(meta_cache.cached_item_count(), 0);

        // Enforce max_request_bytes while staging fragments: first two valid
        // 300-byte items together exceed max_request_bytes (512) and stop
        // before touching a third item that would otherwise error on an
        // unsupported part.
        let mut small_cfg = OpenAIResponsesConfig::new("secret", "gpt-test");
        small_cfg.limits.max_text_bytes = 512;
        small_cfg.limits.max_request_bytes = 512;
        let oversize_req = TurnRequest {
            session_id: SessionId::new("session"),
            turn_id: TurnId::new("t2"),
            transcript: vec![
                Arc::new(Item::text(ItemKind::User, "x".repeat(300))),
                Arc::new(Item::text(ItemKind::User, "y".repeat(300))),
                Arc::new(Item::new(
                    ItemKind::User,
                    vec![Part::ToolCall(ToolCallPart::new("c1", "noop", json!({})))],
                )),
            ],
            available_tools: Arc::from([]),
            cache: None,
            metadata: MetadataMap::new(),
        };
        let err = encode_request_bound_bytes_cached(&small_cfg, &oversize_req, None, &mut cache)
            .unwrap_err();
        assert!(
            err.to_string().contains("exceeds 512 bytes"),
            "expected size limit error before second item, got: {err}"
        );

        // Distinct zero-byte elided items are bounded by max_items and entry overhead.
        let elided: Vec<Arc<Item>> = (0..10)
            .map(|_| {
                Arc::new(Item::new(
                    ItemKind::Assistant,
                    vec![Part::Reasoning(ReasoningPart::summary("plain summary"))],
                ))
            })
            .collect();
        let elided_req = TurnRequest {
            session_id: SessionId::new("session"),
            turn_id: TurnId::new("t3"),
            transcript: elided,
            available_tools: Arc::from([]),
            cache: None,
            metadata: MetadataMap::new(),
        };
        let mut bounded_cache = ResponsesWireCache::with_limits(MAX_WIRE_CACHE_BYTES, 4);
        encode_request_bound_bytes_cached(&cfg, &elided_req, None, &mut bounded_cache).unwrap();
        assert!(bounded_cache.cached_item_count() <= 4);
        assert!(bounded_cache.cached_position_count() <= 4);
    }

    #[test]
    fn bounded_zeroizing_writer_grows_via_zeroizing_replacement_and_enforces_limit() {
        let mut writer = BoundedZeroizingWriter {
            buf: Zeroizing::new(Vec::with_capacity(8)),
            limit: 128,
            exceeded: false,
        };
        writer.write_all(b"secret01").unwrap();
        assert_eq!(writer.buf.as_slice(), b"secret01");

        // Force multiple capacity growths past the initial 8-byte buffer.
        let chunk = b"-sensitive-payload-that-exceeds-initial-cap";
        writer.write_all(chunk).unwrap();
        writer.write_all(chunk).unwrap();
        let mut expected = b"secret01".to_vec();
        expected.extend_from_slice(chunk);
        expected.extend_from_slice(chunk);
        assert_eq!(writer.buf.as_slice(), expected.as_slice());
        assert!(!writer.exceeded);

        // Writing past `limit` fails cleanly and marks `exceeded`.
        assert!(writer.write_all(&[b'x'; 64]).is_err());
        assert!(writer.exceeded);
        assert_eq!(writer.buf.as_slice(), expected.as_slice());
    }
}
