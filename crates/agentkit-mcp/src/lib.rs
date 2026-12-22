//! Model Context Protocol integration for agentkit, built on top of [`rmcp`].
//!
//! This crate exposes:
//!
//! - [`McpServerConfig`] / [`McpTransportBinding`] / [`StdioTransportConfig`] /
//!   [`StreamableHttpTransportConfig`] — declarative transport configuration.
//! - [`McpConnection`] — a live, single-server connection wrapping
//!   [`rmcp::service::RunningService`].
//! - [`McpServerManager`] — multi-server lifecycle, discovery, catalog diffing,
//!   and auth replay.
//! - [`McpServerHandle`], [`McpToolExecutor`], [`McpToolAdapter`],
//!   [`McpResourceHandle`], [`McpPromptHandle`],
//!   [`McpCapabilityProvider`] — bridges into the agentkit `Tool` / capabilities
//!   systems.
//!
//! Wire-protocol types (`CallToolResult`, `ReadResourceResult`, `Content`,
//! `ToolAnnotations`, `Prompt`, sampling/elicitation/roots payloads, …) are
//! re-exported from [`rmcp::model`] directly — there is no parallel
//! agentkit-side vocabulary. As `rmcp` tracks new MCP spec revisions, those
//! types and their fields propagate into agentkit unchanged.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use agentkit_capabilities::{
    CapabilityContext, CapabilityError, CapabilityProvider, Invocable, PromptContents,
    PromptDescriptor, PromptId, PromptProvider, ResourceContents, ResourceDescriptor, ResourceId,
    ResourceProvider,
};
use agentkit_core::{
    DataRef, Item, ItemKind, MediaPart, MetadataMap, Modality, Part, TextPart, ToolOutput,
    ToolResultPart,
};
use agentkit_tools_core::{
    AllowAllPermissions, CatalogReader, CatalogWriter, PermissionChecker, Tool, ToolAnnotations,
    ToolCapabilityProvider, ToolContext, ToolError, ToolName, ToolRegistry, ToolRequest,
    ToolResult, ToolSpec, dynamic_catalog,
};
use async_trait::async_trait;
use futures_util::future::{join_all, try_join_all};
use futures_util::stream::BoxStream;
use http::{HeaderName, HeaderValue};
use rmcp::handler::client::ClientHandler;
use rmcp::model as rmcp_model;
use rmcp::service::{
    ClientInitializeError, Peer, PeerRequestOptions, RoleClient, RunningService, ServiceError,
};
use rmcp::service::{ClientLifecycleMode, ClientServiceExt};
use rmcp::transport::streamable_http_client::{
    AuthRequiredError, InsufficientScopeError, StreamableHttpClient as RmcpStreamableHttpClient,
    StreamableHttpClientTransportConfig as RmcpStreamableHttpClientTransportConfig,
    StreamableHttpError, StreamableHttpPostResponse,
};
use rmcp::transport::{DynamicTransportError, StreamableHttpClientTransport};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sse_stream::{Error as SseError, Sse};
use thiserror::Error;
use tokio::sync::{Mutex, broadcast, mpsc, watch};

mod skills;
pub use skills::{
    MCP_SKILLS_EXTENSION_ID, McpSkill, McpSkillFile, McpSkillFrontmatter, McpSkillResources,
    McpSkillScanLimit, McpSkillScanLimits, McpSkillScanOutcome,
};
mod stdio;
mod subscriptions;
pub use subscriptions::McpSubscriptionStatus;

/// Re-exports of the rmcp wire-protocol types this crate now surfaces directly
/// instead of wrapping. Pull these in to pattern-match on tool annotations,
/// content blocks, structured tool output, embedded resources, sampling /
/// elicitation requests, progress and log notifications, etc.
pub use rmcp::model::{
    Annotations as McpAnnotations, AudioContent, AudioContent as RawAudioContent, CallToolResult,
    CancelledNotificationParam as McpCancelledNotificationParam,
    ClientCapabilities as McpClientCapabilities, ContentBlock, ContentBlock as Content,
    ContentBlock as PromptMessageContent, ContentBlock as RawContent, ElicitRequestParams,
    ElicitRequestParams as McpCreateElicitationRequestParams, ElicitResult,
    ElicitResult as McpCreateElicitationResult, ElicitationAction as McpElicitationAction,
    ElicitationCapability as McpElicitationCapability, EmbeddedResource,
    EmbeddedResource as RawEmbeddedResource,
    FormElicitationCapability as McpFormElicitationCapability, GetPromptResult, ImageContent,
    ImageContent as RawImageContent, Implementation as McpImplementation,
    ProgressNotificationParam as McpProgressNotificationParam, Prompt as McpPrompt, PromptArgument,
    PromptMessage, ProtocolVersion as McpProtocolVersion, ReadResourceResult,
    Resource as McpRawResource, Resource as McpResource, ResourceContents as McpResourceContents,
    ResourceUpdatedNotificationParam as McpResourceUpdatedNotificationParam, Role,
    Role as PromptMessageRole, RootsCapabilities as McpRootsCapabilities,
    SamplingCapability as McpSamplingCapability, SubscriptionFilter as McpSubscriptionFilter,
    TextContent as RawTextContent, TextContent, Tool as McpTool,
    ToolAnnotations as McpToolAnnotations, UrlElicitationCapability as McpUrlElicitationCapability,
};

// RMCP 3 still supports these legacy MCP surfaces. Keep exposing them for API
// compatibility while containing the upstream deprecation allowance here.
#[allow(deprecated)]
pub use rmcp::model::{
    CreateMessageRequestParams as McpCreateMessageRequestParams,
    CreateMessageResult as McpCreateMessageResult, ListRootsResult as McpListRootsResult,
    LoggingLevel as McpLoggingLevel,
    LoggingMessageNotificationParam as McpLoggingMessageNotificationParam, Root as McpRoot,
    SamplingMessage as McpSamplingMessage, SetLevelRequestParams as McpSetLevelRequestParams,
};

/// Re-export of the JSON-RPC client→server envelope handed to
/// [`McpHttpClient::post_message`].
pub use rmcp::model::ClientJsonRpcMessage;

/// Re-exports of the types handed to
/// [`McpRequestDecorator::decorate_call_tool`].
pub use rmcp::model::{
    CallToolRequestParams as McpCallToolRequestParams, Extensions as McpExtensions,
};

/// Re-exports of the rmcp Streamable HTTP transport types used by
/// [`McpHttpClient`] implementations.
pub use rmcp::transport::streamable_http_client::{
    StreamableHttpError as McpStreamableHttpError,
    StreamableHttpPostResponse as McpStreamableHttpPostResponse,
};

/// Re-export of the SSE event/error types referenced by [`McpHttpClient::get_stream`].
pub use sse_stream::{Error as McpSseError, Sse as McpSse};

/// Alias for [`McpTool`].
pub type McpToolDescriptor = McpTool;
/// Alias for [`McpResource`].
pub type McpResourceDescriptor = McpResource;
/// Alias for [`McpPrompt`].
pub type McpPromptDescriptor = McpPrompt;

const URL_ELICITATION_REQUIRED_CODE: i32 = -32042;

/// An auth challenge raised by an MCP server during a tool call, resource
/// read, prompt fetch, or connection handshake.
///
/// Hosts handle these via an [`McpAuthResponder`] registered on
/// [`McpHandlerConfig::with_auth_responder`]. The responder is invoked
/// inline by [`McpToolAdapter::invoke`] (and equivalent paths in
/// [`McpServerManager`]) — auth never crosses the executor boundary as a
/// loop interrupt.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthRequest {
    /// Unique identifier for this auth challenge.
    pub id: String,
    /// Name of the authentication provider (e.g. `"github"`, `"google"`).
    pub provider: String,
    /// The MCP operation that triggered the auth requirement.
    pub operation: AuthOperation,
    /// Provider-specific challenge data (e.g. OAuth URLs, scopes).
    pub challenge: MetadataMap,
}

impl AuthRequest {
    /// Convenience: returns the MCP server id this challenge targets, if any.
    pub fn server_id(&self) -> Option<&str> {
        self.operation.server_id()
    }
}

/// The MCP operation that triggered an [`AuthRequest`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuthOperation {
    /// Connecting to an MCP server.
    McpConnect {
        server_id: String,
        metadata: MetadataMap,
    },
    /// Invoking a tool on an MCP server.
    McpToolCall {
        server_id: String,
        tool_name: String,
        input: Value,
        metadata: MetadataMap,
    },
    /// Reading a resource from an MCP server.
    McpResourceRead {
        server_id: String,
        resource_id: String,
        metadata: MetadataMap,
    },
    /// Fetching a prompt from an MCP server.
    McpPromptGet {
        server_id: String,
        prompt_id: String,
        args: Value,
        metadata: MetadataMap,
    },
    /// Any other MCP method that requires auth (resource subscribe/unsubscribe,
    /// logging level changes, future protocol additions). The typed variants
    /// above cover the common cases; this catch-all preserves the method name
    /// and JSON params verbatim for hosts that need to render or log them.
    McpOther {
        server_id: String,
        method: String,
        params: Value,
        metadata: MetadataMap,
    },
}

impl AuthOperation {
    /// Returns the MCP server ID this operation targets.
    pub fn server_id(&self) -> Option<&str> {
        match self {
            Self::McpConnect { server_id, .. }
            | Self::McpToolCall { server_id, .. }
            | Self::McpResourceRead { server_id, .. }
            | Self::McpPromptGet { server_id, .. }
            | Self::McpOther { server_id, .. } => Some(server_id.as_str()),
        }
    }
}

/// Outcome of an [`AuthRequest`] after the host's [`McpAuthResponder`] runs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuthResolution {
    /// The host obtained credentials.
    Provided {
        request: AuthRequest,
        credentials: MetadataMap,
    },
    /// The host cancelled the auth flow.
    Cancelled { request: AuthRequest },
}

impl AuthResolution {
    /// Builds a successful auth resolution.
    pub fn provided(request: AuthRequest, credentials: MetadataMap) -> Self {
        Self::Provided {
            request,
            credentials,
        }
    }

    /// Builds a cancelled auth resolution.
    pub fn cancelled(request: AuthRequest) -> Self {
        Self::Cancelled { request }
    }

    /// Returns the underlying [`AuthRequest`] regardless of variant.
    pub fn request(&self) -> &AuthRequest {
        match self {
            Self::Provided { request, .. } | Self::Cancelled { request } => request,
        }
    }
}

/// Host-supplied resolver for MCP auth challenges.
///
/// Install one via [`McpHandlerConfig::with_auth_responder`]. When an MCP
/// server returns an auth challenge during a tool call, resource read, or
/// prompt fetch, the adapter invokes [`McpAuthResponder::resolve`] inline,
/// applies the resulting credentials to the [`McpConnection`], and retries
/// the original operation. Auth never surfaces as a loop interrupt.
///
/// Hosts that want to interleave the auth UI with the loop's main thread
/// implement a thin channel-bridging responder (responder sends the
/// challenge to the UI thread on a `mpsc::Sender`, awaits a `oneshot`
/// reply with the resolution).
#[async_trait]
pub trait McpAuthResponder: Send + Sync + 'static {
    async fn resolve(&self, request: AuthRequest) -> Result<AuthResolution, McpError>;
}

/// Typed view of a JSON-RPC error returned by an MCP server for an invoked
/// method.
///
/// Surfaced by [`McpError::Invocation`] so callers can branch on the
/// underlying error code without re-parsing strings. The variants cover
/// every rmcp [`rmcp::model::ErrorCode`] constant defined at the time of
/// writing; anything else (custom server codes, future protocol additions)
/// lands in [`Self::Other`] with the original code preserved.
///
/// For the legacy URL elicitation error (`-32042`), the `data` payload is
/// best-effort parsed into [`UrlElicitationData`].
/// When the server's payload does not match the documented shape the typed
/// `data` slot is `None` but `raw_data` always preserves the original
/// [`serde_json::Value`] so callers can fall back to ad-hoc inspection.
#[derive(Debug, Clone, thiserror::Error)]
pub enum McpInvocationError {
    /// JSON-RPC error `-32042` (URL elicitation required).
    #[error("url elicitation required: {message}")]
    UrlElicitation {
        /// Human-readable message from the server.
        message: String,
        /// Typed view of the server's `data` payload, when it matched the
        /// documented URL elicitation shape.
        data: Option<UrlElicitationData>,
        /// The original `data` value, preserved verbatim.
        raw_data: Option<serde_json::Value>,
    },
    /// JSON-RPC error `-32600` (invalid request).
    #[error("invalid request: {message}")]
    InvalidRequest {
        message: String,
        data: Option<serde_json::Value>,
    },
    /// JSON-RPC error `-32601` (method not found).
    #[error("method not found: {message}")]
    MethodNotFound {
        message: String,
        data: Option<serde_json::Value>,
    },
    /// JSON-RPC error `-32602` (invalid params).
    #[error("invalid params: {message}")]
    InvalidParams {
        message: String,
        data: Option<serde_json::Value>,
    },
    /// JSON-RPC error `-32603` (internal error).
    #[error("internal error: {message}")]
    InternalError {
        message: String,
        data: Option<serde_json::Value>,
    },
    /// JSON-RPC error `-32700` (parse error).
    #[error("parse error: {message}")]
    ParseError {
        message: String,
        data: Option<serde_json::Value>,
    },
    /// JSON-RPC error `-32002` (resource not found).
    #[error("resource not found: {message}")]
    ResourceNotFound {
        message: String,
        data: Option<serde_json::Value>,
    },
    /// Forward-compat for custom server codes and any future rmcp additions
    /// not yet recognized by this crate.
    #[error("mcp error code {code}: {message}")]
    Other {
        code: i32,
        message: String,
        data: Option<serde_json::Value>,
    },
}

/// Typed payload for the URL elicitation error case.
///
/// Mirrors the shape of [`rmcp::model::ElicitRequestParams::UrlElicitationParams`]
/// (camelCase on the wire). Server messages that include extra fields are
/// accepted; missing required fields make typed parsing fail and the
/// surrounding [`McpInvocationError::UrlElicitation`] preserves the raw
/// payload instead.
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UrlElicitationData {
    /// The URL where the user can complete the elicitation.
    pub url: String,
    /// The server-issued identifier for this elicitation request.
    pub elicitation_id: String,
    /// Optional human-readable message that accompanied the payload.
    #[serde(default)]
    pub message: Option<String>,
}

impl McpInvocationError {
    /// Lifts an rmcp wire error into the typed enum. Infallible: well-known
    /// codes attempt a typed `data` parse and degrade to a raw-only view
    /// when parsing fails; unrecognized codes land in [`Self::Other`].
    pub fn from_error_data(err: rmcp::model::ErrorData) -> Self {
        let rmcp::model::ErrorData {
            code,
            message,
            data,
        } = err;
        let message = message.into_owned();
        match code {
            // RMCP 3 removed this legacy constant, but servers still use the
            // established code and agentkit keeps recognizing it.
            code if code.0 == URL_ELICITATION_REQUIRED_CODE => {
                let typed = data.as_ref().and_then(|value| {
                    serde_json::from_value::<UrlElicitationData>(value.clone()).ok()
                });
                Self::UrlElicitation {
                    message,
                    data: typed,
                    raw_data: data,
                }
            }
            rmcp::model::ErrorCode::INVALID_REQUEST => Self::InvalidRequest { message, data },
            rmcp::model::ErrorCode::METHOD_NOT_FOUND => Self::MethodNotFound { message, data },
            rmcp::model::ErrorCode::INVALID_PARAMS => Self::InvalidParams { message, data },
            rmcp::model::ErrorCode::INTERNAL_ERROR => Self::InternalError { message, data },
            rmcp::model::ErrorCode::PARSE_ERROR => Self::ParseError { message, data },
            rmcp::model::ErrorCode::RESOURCE_NOT_FOUND => Self::ResourceNotFound { message, data },
            other => Self::Other {
                code: other.0,
                message,
                data,
            },
        }
    }

    /// Returns the underlying JSON-RPC error code.
    pub fn code(&self) -> i32 {
        match self {
            Self::UrlElicitation { .. } => URL_ELICITATION_REQUIRED_CODE,
            Self::InvalidRequest { .. } => rmcp::model::ErrorCode::INVALID_REQUEST.0,
            Self::MethodNotFound { .. } => rmcp::model::ErrorCode::METHOD_NOT_FOUND.0,
            Self::InvalidParams { .. } => rmcp::model::ErrorCode::INVALID_PARAMS.0,
            Self::InternalError { .. } => rmcp::model::ErrorCode::INTERNAL_ERROR.0,
            Self::ParseError { .. } => rmcp::model::ErrorCode::PARSE_ERROR.0,
            Self::ResourceNotFound { .. } => rmcp::model::ErrorCode::RESOURCE_NOT_FOUND.0,
            Self::Other { code, .. } => *code,
        }
    }
}

/// Userland hook invoked when an MCP server returns a JSON-RPC error for an
/// invoked method.
///
/// Lets the host translate well-known errors (e.g. URL elicitation
/// challenges) into a synthesized tool result the agent can render —
/// without agentkit-mcp baking in any specific UX or response policy.
///
/// Install one via [`McpHandlerConfig::with_error_responder`]. When set,
/// [`McpToolAdapter::invoke`] forwards every JSON-RPC error to the
/// responder before falling back to [`ToolError::ExecutionFailed`]; the
/// responder returns either a synthesized [`CallToolResult`] (treated as a
/// successful call so `structured_content` flows through
/// [`ToolOutput::Structured`]) or [`ErrorResponderOutcome::PassThrough`] to
/// preserve the default failure path.
#[async_trait]
pub trait McpErrorResponder: Send + Sync + 'static {
    /// Inspects an invocation error and decides whether to synthesize a
    /// replacement [`CallToolResult`] or propagate the error.
    async fn handle(
        &self,
        error: &McpInvocationError,
        ctx: McpErrorContext<'_>,
    ) -> ErrorResponderOutcome;
}

/// Context describing which server / method / input produced the
/// invocation error currently being inspected by [`McpErrorResponder::handle`].
pub struct McpErrorContext<'a> {
    /// The server that returned the error.
    pub server_id: &'a McpServerId,
    /// The MCP method that was invoked.
    pub method: &'a McpMethod,
    /// The input payload supplied to the invocation, when available.
    pub input: Option<&'a serde_json::Value>,
}

/// Decision returned by an [`McpErrorResponder`].
pub enum ErrorResponderOutcome {
    /// Replace the error with a synthesized successful response. The
    /// returned [`CallToolResult`] flows through agentkit-mcp's normal
    /// tool-result conversion: `structured_content` becomes
    /// [`ToolOutput::Structured`], `content` becomes text / media parts,
    /// and `is_error` is honoured.
    SynthesizeResult(CallToolResult),
    /// Defer to default behavior; the invocation error continues to surface
    /// as [`ToolError::ExecutionFailed`].
    PassThrough,
}

/// Unique identifier for a registered MCP server.
///
/// Each MCP server in a [`McpServerManager`] is addressed by its `McpServerId`.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct McpServerId(pub String);

impl McpServerId {
    /// Creates a new server identifier from any string-like value.
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }
}

impl fmt::Display for McpServerId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Configuration for an MCP server that communicates over standard I/O.
///
/// The specified command is spawned as a child process; rmcp drives the
/// JSON-RPC framing over its stdin/stdout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StdioTransportConfig {
    /// The executable to launch (e.g. `"npx"`, `"python"`, `"node"`).
    pub command: String,
    /// Command-line arguments passed to the executable.
    pub args: Vec<String>,
    /// Additional environment variables set for the child process.
    pub env: Vec<(String, String)>,
    /// Optional working directory for the child process.
    pub cwd: Option<std::path::PathBuf>,
    /// Maximum bytes in an incoming JSON-RPC line, including the newline (default: 16 MiB).
    ///
    /// An oversized line closes the connection and fails pending requests with
    /// [`StdioLineTooLong`].
    pub max_line_length: usize,
}

impl StdioTransportConfig {
    /// Creates a new stdio transport configuration for the given command.
    pub fn new(command: impl Into<String>) -> Self {
        Self {
            command: command.into(),
            args: Vec::new(),
            env: Vec::new(),
            cwd: None,
            max_line_length: rmcp::transport::async_rw::DEFAULT_MAX_LINE_LENGTH,
        }
    }

    /// Sets a finite maximum byte length for incoming lines, including the newline.
    ///
    /// Zero and `usize::MAX` are rejected when connecting.
    pub fn with_max_line_length(mut self, max_line_length: usize) -> Self {
        self.max_line_length = max_line_length;
        self
    }

    /// Appends a command-line argument. Returns `self` for chaining.
    pub fn with_arg(mut self, arg: impl Into<String>) -> Self {
        self.args.push(arg.into());
        self
    }

    /// Adds an environment variable for the child process. Returns `self` for chaining.
    pub fn with_env(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.env.push((key.into(), value.into()));
        self
    }

    /// Sets the working directory for the child process. Returns `self` for chaining.
    pub fn with_cwd(mut self, cwd: impl Into<std::path::PathBuf>) -> Self {
        self.cwd = Some(cwd.into());
        self
    }
}

/// Configuration for an MCP server that communicates over the MCP Streamable HTTP transport.
#[derive(Clone, Default)]
pub struct StreamableHttpTransportConfig {
    /// The MCP endpoint URL to connect to.
    pub url: String,
    /// Static bearer token sent as an HTTP `Authorization: Bearer ...` header.
    ///
    /// Ignored when [`Self::http_client`] is set, since the custom client owns
    /// authorization for every request.
    pub bearer_token: Option<String>,
    /// Static custom HTTP headers sent with every Streamable HTTP request.
    ///
    /// Ignored when [`Self::http_client`] is set.
    pub headers: Vec<(HeaderName, HeaderValue)>,
    /// Optional caller-supplied HTTP client.
    ///
    /// When `Some`, agentkit-mcp routes every Streamable HTTP request through
    /// the provided implementation instead of rmcp's default reqwest client.
    /// This is the seam to inject dynamic bearers, request signing, retry
    /// middleware, custom TLS, and so on. See [`McpHttpClient`].
    pub http_client: Option<Arc<dyn McpHttpClient>>,
}

impl fmt::Debug for StreamableHttpTransportConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamableHttpTransportConfig")
            .field("url", &self.url)
            .field(
                "bearer_token",
                &self.bearer_token.as_deref().map(|_| "<redacted>"),
            )
            .field("headers", &self.headers)
            .field(
                "http_client",
                &self.http_client.as_ref().map(|_| "<custom>"),
            )
            .finish()
    }
}

impl StreamableHttpTransportConfig {
    /// Creates a new Streamable HTTP transport configuration for the given MCP endpoint.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            bearer_token: None,
            headers: Vec::new(),
            http_client: None,
        }
    }

    /// Sets a static bearer token for Streamable HTTP authorization.
    ///
    /// Ignored when a custom [`McpHttpClient`] is installed via
    /// [`Self::with_http_client`].
    pub fn with_bearer_token(mut self, token: impl Into<String>) -> Self {
        self.bearer_token = Some(token.into());
        self
    }

    /// Installs a caller-supplied HTTP client for every Streamable HTTP
    /// request issued by this transport.
    ///
    /// This is the only seam capable of producing per-request dynamic state
    /// (rotating bearers, request signing, distributed-tracing headers).
    /// rmcp's default reqwest path is bypassed entirely when this is set, so
    /// implementations are responsible for forwarding `auth_header` /
    /// `custom_headers` if they want the static config to keep applying.
    pub fn with_http_client(mut self, client: Arc<dyn McpHttpClient>) -> Self {
        self.http_client = Some(client);
        self
    }

    /// Adds a static HTTP header for every Streamable HTTP request.
    ///
    /// Reserved MCP session and protocol headers are still managed by RMCP.
    /// Ignored when a custom [`McpHttpClient`] is installed.
    pub fn with_header<N, V>(mut self, name: N, value: V) -> Result<Self, McpError>
    where
        N: TryInto<HeaderName>,
        N::Error: fmt::Display,
        V: TryInto<HeaderValue>,
        V::Error: fmt::Display,
    {
        let name = name
            .try_into()
            .map_err(|error| McpError::Transport(format!("invalid HTTP header name: {error}")))?;
        let value = value
            .try_into()
            .map_err(|error| McpError::Transport(format!("invalid HTTP header value: {error}")))?;
        self.headers.push((name, value));
        Ok(self)
    }
}

/// Type alias for the SSE stream returned by [`McpHttpClient::get_stream`].
pub type McpSseStream = BoxStream<'static, Result<Sse, SseError>>;

/// Pluggable HTTP transport for the MCP Streamable HTTP client.
///
/// Mirrors [`rmcp::transport::streamable_http_client::StreamableHttpClient`]
/// but is dyn-compatible (boxed via `async_trait`) so the configuration can
/// store an `Arc<dyn McpHttpClient>` without genericizing every type that
/// flows through [`McpServerConfig`] / [`McpTransportBinding`].
///
/// The associated error type is fixed to [`reqwest::Error`] so that
/// agentkit-mcp's auth-challenge detection (which downcasts to
/// [`StreamableHttpError<reqwest::Error>`]) keeps working — implementations
/// that wrap a non-reqwest backend should map their failures into a
/// `reqwest::Error` before returning.
///
/// All three methods are invoked by rmcp's worker on every protocol op.
/// `auth_header` and `custom_headers` carry the values resolved from
/// [`StreamableHttpTransportConfig`] at connection time; implementations are
/// free to ignore them and inject their own per-call values (e.g. a fresh
/// bearer pulled from a runtime registry).
#[async_trait]
pub trait McpHttpClient: Send + Sync + 'static {
    /// POSTs a single client→server JSON-RPC message. The response carries
    /// either a JSON body or an SSE stream depending on what the server
    /// negotiates.
    async fn post_message(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<StreamableHttpPostResponse, StreamableHttpError<reqwest::Error>>;

    /// Tears down a server-issued session (HTTP DELETE).
    async fn delete_session(
        &self,
        uri: Arc<str>,
        session_id: Arc<str>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<(), StreamableHttpError<reqwest::Error>>;

    /// Opens a server→client SSE stream (HTTP GET) for push notifications and
    /// reconnect resumes.
    async fn get_stream(
        &self,
        uri: Arc<str>,
        session_id: Option<Arc<str>>,
        last_event_id: Option<String>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<McpSseStream, StreamableHttpError<reqwest::Error>>;
}

/// Internal newtype that adapts an `Arc<dyn McpHttpClient>` to rmcp's
/// generic, non-dyn-compatible [`RmcpStreamableHttpClient`] trait.
#[derive(Clone)]
struct DynHttpClient(Arc<dyn McpHttpClient>);

impl RmcpStreamableHttpClient for DynHttpClient {
    type Error = reqwest::Error;

    async fn post_message(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<StreamableHttpPostResponse, StreamableHttpError<reqwest::Error>> {
        self.0
            .post_message(uri, message, session_id, auth_header, custom_headers)
            .await
    }

    async fn delete_session(
        &self,
        uri: Arc<str>,
        session_id: Arc<str>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<(), StreamableHttpError<reqwest::Error>> {
        self.0
            .delete_session(uri, session_id, auth_header, custom_headers)
            .await
    }

    async fn get_stream(
        &self,
        uri: Arc<str>,
        session_id: Option<Arc<str>>,
        last_event_id: Option<String>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<McpSseStream, StreamableHttpError<reqwest::Error>> {
        self.0
            .get_stream(uri, session_id, last_event_id, auth_header, custom_headers)
            .await
    }
}

/// Selects which transport an MCP server should use.
#[derive(Clone, Debug)]
pub enum McpTransportBinding {
    /// Communicate over the child process's stdin/stdout.
    Stdio(StdioTransportConfig),
    /// Communicate over the MCP Streamable HTTP transport.
    StreamableHttp(StreamableHttpTransportConfig),
}

/// Full configuration for a single MCP server.
#[derive(Clone, Debug)]
pub struct McpServerConfig {
    /// Unique identifier for this server.
    pub id: McpServerId,
    /// Transport binding that determines how communication happens.
    pub transport: McpTransportBinding,
    /// Arbitrary metadata attached to this server configuration.
    pub metadata: MetadataMap,
}

impl McpServerConfig {
    /// Creates a new server configuration with the given identifier and transport.
    pub fn new(id: impl Into<String>, transport: McpTransportBinding) -> Self {
        Self {
            id: McpServerId::new(id),
            transport,
            metadata: MetadataMap::new(),
        }
    }

    /// Creates a stdio-backed server configuration.
    pub fn stdio(id: impl Into<String>, command: impl Into<String>) -> Self {
        Self::new(
            id,
            McpTransportBinding::Stdio(StdioTransportConfig::new(command)),
        )
    }

    /// Creates a Streamable HTTP-backed server configuration.
    pub fn streamable_http(id: impl Into<String>, url: impl Into<String>) -> Self {
        Self::new(
            id,
            McpTransportBinding::StreamableHttp(StreamableHttpTransportConfig::new(url)),
        )
    }

    /// Replaces the configuration metadata.
    pub fn with_metadata(mut self, metadata: MetadataMap) -> Self {
        self.metadata = metadata;
        self
    }
}

type CustomNamespace = Arc<dyn Fn(&McpServerId, &str) -> String + Send + Sync>;

/// Strategy used to derive the agentkit-side tool name for an MCP tool.
///
/// The default (`Default`) preserves agentkit's historical
/// `mcp_<server>_<tool>` shape so that names satisfy provider validators
/// that only allow `[a-zA-Z0-9_-]` (e.g. Anthropic on Vertex). Use
/// [`McpToolNamespace::None`] when the calling provider already namespaces
/// remote tools, or [`McpToolNamespace::Custom`] for a bespoke scheme.
#[derive(Clone, Default)]
pub enum McpToolNamespace {
    /// Format names as `mcp_<server>_<tool>`.
    #[default]
    Default,
    /// Use the raw MCP tool name with no prefix at all.
    None,
    /// Apply a caller-supplied function for full control.
    Custom(CustomNamespace),
}

impl fmt::Debug for McpToolNamespace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Default => f.write_str("McpToolNamespace::Default"),
            Self::None => f.write_str("McpToolNamespace::None"),
            Self::Custom(_) => f.write_str("McpToolNamespace::Custom(<fn>)"),
        }
    }
}

impl McpToolNamespace {
    /// Builds a custom namespace from a closure.
    pub fn custom(f: impl Fn(&McpServerId, &str) -> String + Send + Sync + 'static) -> Self {
        Self::Custom(Arc::new(f))
    }

    /// Applies the namespace strategy to produce the agentkit tool name.
    pub fn apply(&self, server_id: &McpServerId, tool_name: &str) -> String {
        match self {
            Self::Default => format!("mcp_{server_id}_{tool_name}"),
            Self::None => tool_name.to_string(),
            Self::Custom(f) => f(server_id, tool_name),
        }
    }

    /// Recovers the raw MCP tool name from an agentkit-side name. Returns
    /// `None` for [`Self::Custom`] (no general inverse) or when the name
    /// doesn't match the expected shape.
    pub fn unapply(&self, server_id: &McpServerId, agentkit_name: &str) -> Option<String> {
        match self {
            Self::Default => agentkit_name
                .strip_prefix("mcp_")
                .and_then(|rest| rest.strip_prefix(server_id.0.as_str()))
                .and_then(|rest| rest.strip_prefix('_'))
                .map(str::to_string),
            Self::None => Some(agentkit_name.to_string()),
            Self::Custom(_) => None,
        }
    }
}

/// A snapshot of all capabilities discovered from a single MCP server.
///
/// Tools, resources, and prompts are stored as raw rmcp wire types
/// ([`McpTool`], [`McpResource`], [`McpPrompt`]) so that consumers see the
/// full typed surface — `Tool::annotations`, `Tool::output_schema`,
/// `Tool::execution`, `Tool::icons`; `Resource::title` / `mime_type` /
/// `size`; `Prompt::arguments` (with the typed `required` flag and per-arg
/// `description`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct McpDiscoverySnapshot {
    /// The server this snapshot was taken from.
    pub server_id: McpServerId,
    /// Tools advertised by the server.
    pub tools: Vec<McpTool>,
    /// Resources advertised by the server.
    pub resources: Vec<McpResource>,
    /// Prompts advertised by the server.
    pub prompts: Vec<McpPrompt>,
    /// Arbitrary metadata attached to this snapshot.
    pub metadata: MetadataMap,
}

/// Catalog and lifecycle events emitted by [`McpServerManager`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum McpCatalogEvent {
    /// A server connected and completed initial discovery.
    ServerConnected { server_id: McpServerId },
    /// A server disconnected.
    ServerDisconnected { server_id: McpServerId },
    /// The server's tool list changed.
    ToolsChanged {
        server_id: McpServerId,
        added: Vec<String>,
        removed: Vec<String>,
        changed: Vec<String>,
    },
    /// The server's resource list changed.
    ResourcesChanged {
        server_id: McpServerId,
        added: Vec<String>,
        removed: Vec<String>,
        changed: Vec<String>,
    },
    /// The server's prompt list changed.
    PromptsChanged {
        server_id: McpServerId,
        added: Vec<String>,
        removed: Vec<String>,
        changed: Vec<String>,
    },
    /// Authentication state changed for a server.
    AuthChanged { server_id: McpServerId },
    /// A catalog refresh failed.
    RefreshFailed {
        server_id: McpServerId,
        message: String,
    },
}

/// Capabilities advertised by an MCP server during the `initialize` handshake.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServerCapabilities {
    /// Advertised `tools` capability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<ToolsCapability>,
    /// Advertised `resources` capability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resources: Option<ResourcesCapability>,
    /// Advertised `prompts` capability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompts: Option<PromptsCapability>,
    /// Advertised `logging` capability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logging: Option<LoggingCapability>,
}

impl McpServerCapabilities {
    /// Returns a capabilities struct with every top-level capability
    /// advertised. Useful for tests.
    pub fn all() -> Self {
        Self {
            tools: Some(ToolsCapability::default()),
            resources: Some(ResourcesCapability::default()),
            prompts: Some(PromptsCapability::default()),
            logging: Some(LoggingCapability::default()),
        }
    }
}

/// Tools sub-capability flags from the MCP `initialize` response.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolsCapability {
    /// Server emits `notifications/tools/list_changed` when the catalog changes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub list_changed: Option<bool>,
}

/// Resources sub-capability flags from the MCP `initialize` response.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResourcesCapability {
    /// Server supports `resources/subscribe`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subscribe: Option<bool>,
    /// Server emits `notifications/resources/list_changed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub list_changed: Option<bool>,
}

/// Prompts sub-capability flags from the MCP `initialize` response.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PromptsCapability {
    /// Server emits `notifications/prompts/list_changed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub list_changed: Option<bool>,
}

/// Logging sub-capability. Spec reserves the key with no defined sub-fields yet.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoggingCapability {}

/// Server-originated catalog notifications observed by [`McpClientHandler`].
///
/// Consumed by [`McpConnection`] to advance its coalesced catalog revision.
/// Hosts use [`McpServerManager::refresh_changed_catalogs`] to reconcile
/// the affected capability lists. For richer push-style consumption (progress,
/// logging, resource updates, cancellation), subscribe via
/// [`McpConnection::subscribe_events`] and pattern-match on
/// [`McpServerEvent`].
#[allow(clippy::enum_variant_names)]
#[derive(Clone, Debug)]
pub enum McpServerNotification {
    /// Server announced `notifications/tools/list_changed`.
    ToolsChanged,
    /// Server announced `notifications/resources/list_changed`.
    ResourcesChanged,
    /// Server announced `notifications/prompts/list_changed`.
    PromptsChanged,
}

/// Server-pushed events broadcast to every [`McpConnection::subscribe_events`]
/// receiver.
///
/// Covers the rmcp client-handler notification surface that does not feed the
/// catalog refresh path: progress, logging, resource updates, cancellation,
/// plus list-changed announcements (also delivered over the legacy
/// [`McpServerNotification`] channel).
#[allow(deprecated)]
#[derive(Clone, Debug)]
pub enum McpServerEvent {
    /// `notifications/progress` from the server, scoped to a
    /// `progress_token` issued in a previous request.
    Progress(McpProgressNotificationParam),
    /// `notifications/message` (server log emission). Drives the optional
    /// log-level negotiation initiated by [`McpConnection::set_logging_level`].
    Logging(McpLoggingMessageNotificationParam),
    /// `notifications/resources/updated` for a resource the client previously
    /// subscribed to via [`McpConnection::subscribe_resource`].
    ResourceUpdated(McpResourceUpdatedNotificationParam),
    /// `notifications/tools/list_changed`.
    ToolListChanged,
    /// `notifications/resources/list_changed`.
    ResourceListChanged,
    /// `notifications/prompts/list_changed`.
    PromptListChanged,
    /// `notifications/cancelled` from the server, requesting cancellation of
    /// an in-flight client request.
    Cancelled(McpCancelledNotificationParam),
}

/// Pluggable handler invoked when an MCP server issues `sampling/createMessage`.
///
/// Install one via [`McpHandlerConfig::with_sampling_responder`] to expose
/// the host application's LLM as a sampling target for connected MCP servers.
#[allow(deprecated)]
#[async_trait]
pub trait McpSamplingResponder: Send + Sync + 'static {
    /// Produces a sampled completion in response to a server-initiated
    /// `sampling/createMessage` request.
    async fn create_message(
        &self,
        params: McpCreateMessageRequestParams,
    ) -> Result<McpCreateMessageResult, McpError>;
}

/// Pluggable handler invoked when an MCP server issues `elicitation/create`.
///
/// Install one via [`McpHandlerConfig::with_elicitation_responder`] to drive
/// the host application's user-input UI.
#[async_trait]
pub trait McpElicitationResponder: Send + Sync + 'static {
    /// Returns the user's response to a server-initiated elicitation request.
    async fn create_elicitation(
        &self,
        params: McpCreateElicitationRequestParams,
    ) -> Result<McpCreateElicitationResult, McpError>;
}

/// Pluggable handler invoked when an MCP server issues `roots/list`.
///
/// Install one via [`McpHandlerConfig::with_roots_provider`] to surface
/// workspace roots that scope the server's filesystem access.
#[allow(deprecated)]
#[async_trait]
pub trait McpRootsProvider: Send + Sync + 'static {
    /// Returns the roots the server should consider in scope.
    async fn list_roots(&self) -> Result<Vec<McpRoot>, McpError>;
}

/// Default broadcast capacity for [`McpServerEvent`] subscribers.
const DEFAULT_EVENTS_CAPACITY: usize = 128;

/// Channels paired with an [`McpClientHandler`] returned by
/// [`McpHandlerConfig::build`].
///
/// `notifications` preserves the compatibility mpsc stream for standalone
/// handler consumers. Connections track coalesced revisions directly and release
/// this receiver on adoption. `events` is the broadcast sender that surfaces every [`McpServerEvent`] — clone it once and
/// pass it into [`McpConnection::from_running_service_with_events`] when
/// adopting an externally constructed [`rmcp::service::RunningService`]. If the
/// adopted connection also needs adapter-time hooks from the same
/// [`McpHandlerConfig`], use
/// [`McpConnection::from_running_service_with_events_and_handler_config`].
pub struct McpClientChannels {
    /// Legacy mpsc receiver for catalog list-changed announcements.
    pub notifications: mpsc::UnboundedReceiver<McpServerNotification>,
    /// Broadcast sender that forwards every [`McpServerEvent`] to subscribers.
    pub events: broadcast::Sender<McpServerEvent>,
}

/// rmcp [`ClientHandler`] used by [`McpConnection`].
///
/// You only need to construct this directly if you're wiring rmcp transports
/// that [`McpTransportBinding`] does not cover (in-memory pipes, websockets,
/// custom IO). Build one via [`McpHandlerConfig::build`], then pair the
/// resulting service with [`McpConnection::from_running_service`],
/// [`McpConnection::from_running_service_with_events`], or
/// [`McpConnection::from_running_service_with_events_and_handler_config`] when
/// the connection must preserve adapter-time hooks from the config.
#[derive(Clone)]
pub struct McpClientHandler {
    info: rmcp_model::ClientConfig,
    revision: watch::Sender<u64>,
    active: Arc<AtomicBool>,
    notifications: mpsc::UnboundedSender<McpServerNotification>,
    events: broadcast::Sender<McpServerEvent>,
    sampling: Option<Arc<dyn McpSamplingResponder>>,
    elicitation: Option<Arc<dyn McpElicitationResponder>>,
    roots: Option<Arc<dyn McpRootsProvider>>,
}

impl ClientHandler for McpClientHandler {
    #[allow(deprecated)]
    fn create_message(
        &self,
        params: rmcp_model::CreateMessageRequestParams,
        _context: rmcp::service::RequestContext<RoleClient>,
    ) -> impl Future<Output = Result<rmcp_model::CreateMessageResult, rmcp_model::ErrorData>>
    + rmcp::service::MaybeSendFuture
    + '_ {
        let responder = self.sampling.clone();
        async move {
            match responder {
                Some(responder) => responder.create_message(params).await.map_err(Into::into),
                None => Err(rmcp_model::ErrorData::method_not_found::<
                    rmcp_model::CreateMessageRequestMethod,
                >()),
            }
        }
    }

    #[allow(deprecated)]
    fn list_roots(
        &self,
        _context: rmcp::service::RequestContext<RoleClient>,
    ) -> impl Future<Output = Result<rmcp_model::ListRootsResult, rmcp_model::ErrorData>>
    + rmcp::service::MaybeSendFuture
    + '_ {
        let provider = self.roots.clone();
        async move {
            match provider {
                Some(provider) => provider
                    .list_roots()
                    .await
                    .map(McpListRootsResult::new)
                    .map_err(Into::into),
                None => Ok(McpListRootsResult::default()),
            }
        }
    }

    fn create_elicitation(
        &self,
        params: rmcp_model::ElicitRequestParams,
        _context: rmcp::service::RequestContext<RoleClient>,
    ) -> impl Future<Output = Result<rmcp_model::ElicitResult, rmcp_model::ErrorData>>
    + rmcp::service::MaybeSendFuture
    + '_ {
        let responder = self.elicitation.clone();
        async move {
            match responder {
                Some(responder) => responder
                    .create_elicitation(params)
                    .await
                    .map_err(Into::into),
                None => Ok(McpCreateElicitationResult::new(
                    McpElicitationAction::Decline,
                )),
            }
        }
    }

    fn on_progress(
        &self,
        params: rmcp_model::ProgressNotificationParam,
        _context: rmcp::service::NotificationContext<RoleClient>,
    ) -> impl Future<Output = ()> + rmcp::service::MaybeSendFuture + '_ {
        if !self.active.load(Ordering::Acquire) {
            return std::future::ready(());
        }
        let _ = self.events.send(McpServerEvent::Progress(params));
        std::future::ready(())
    }

    #[allow(deprecated)]
    fn on_logging_message(
        &self,
        params: rmcp_model::LoggingMessageNotificationParam,
        _context: rmcp::service::NotificationContext<RoleClient>,
    ) -> impl Future<Output = ()> + rmcp::service::MaybeSendFuture + '_ {
        if !self.active.load(Ordering::Acquire) {
            return std::future::ready(());
        }
        let _ = self.events.send(McpServerEvent::Logging(params));
        std::future::ready(())
    }

    fn on_resource_updated(
        &self,
        params: rmcp_model::ResourceUpdatedNotificationParam,
        _context: rmcp::service::NotificationContext<RoleClient>,
    ) -> impl Future<Output = ()> + rmcp::service::MaybeSendFuture + '_ {
        if !self.active.load(Ordering::Acquire) {
            return std::future::ready(());
        }
        let _ = self.events.send(McpServerEvent::ResourceUpdated(params));
        std::future::ready(())
    }

    fn on_cancelled(
        &self,
        params: rmcp_model::CancelledNotificationParam,
        _context: rmcp::service::NotificationContext<RoleClient>,
    ) -> impl Future<Output = ()> + rmcp::service::MaybeSendFuture + '_ {
        if !self.active.load(Ordering::Acquire) {
            return std::future::ready(());
        }
        let _ = self.events.send(McpServerEvent::Cancelled(params));
        std::future::ready(())
    }

    fn on_tool_list_changed(
        &self,
        _context: rmcp::service::NotificationContext<RoleClient>,
    ) -> impl Future<Output = ()> + rmcp::service::MaybeSendFuture + '_ {
        if !self.active.load(Ordering::Acquire) {
            return std::future::ready(());
        }
        self.revision
            .send_modify(|revision| *revision = revision.saturating_add(1));
        let _ = self.notifications.send(McpServerNotification::ToolsChanged);
        let _ = self.events.send(McpServerEvent::ToolListChanged);
        std::future::ready(())
    }

    fn on_resource_list_changed(
        &self,
        _context: rmcp::service::NotificationContext<RoleClient>,
    ) -> impl Future<Output = ()> + rmcp::service::MaybeSendFuture + '_ {
        if !self.active.load(Ordering::Acquire) {
            return std::future::ready(());
        }
        self.revision
            .send_modify(|revision| *revision = revision.saturating_add(1));
        let _ = self
            .notifications
            .send(McpServerNotification::ResourcesChanged);
        let _ = self.events.send(McpServerEvent::ResourceListChanged);
        std::future::ready(())
    }

    fn on_prompt_list_changed(
        &self,
        _context: rmcp::service::NotificationContext<RoleClient>,
    ) -> impl Future<Output = ()> + rmcp::service::MaybeSendFuture + '_ {
        if !self.active.load(Ordering::Acquire) {
            return std::future::ready(());
        }
        self.revision
            .send_modify(|revision| *revision = revision.saturating_add(1));
        let _ = self
            .notifications
            .send(McpServerNotification::PromptsChanged);
        let _ = self.events.send(McpServerEvent::PromptListChanged);
        std::future::ready(())
    }

    fn get_info(&self) -> rmcp_model::ClientConfig {
        self.info.clone()
    }
}

impl From<McpError> for rmcp_model::ErrorData {
    fn from(error: McpError) -> Self {
        rmcp_model::ErrorData::internal_error(error.to_string(), None)
    }
}

type RmcpClientService = RunningService<RoleClient, McpClientHandler>;

/// Configuration applied to every [`McpClientHandler`] this crate builds on
/// behalf of a connection or [`McpServerManager`].
///
/// Holds the optional sampling / elicitation / roots responders plus the
/// broadcast capacity for [`McpServerEvent`] subscribers. Pass an instance to
/// [`McpConnection::connect_with_handler`] to drive a single connection, or
/// install one on the manager via
/// [`McpServerManager::with_handler_config`] / per-trait builders.
#[derive(Clone, Default)]
pub struct McpHandlerConfig {
    /// Responder for server-initiated `sampling/createMessage` requests.
    pub sampling: Option<Arc<dyn McpSamplingResponder>>,
    /// Responder for server-initiated `elicitation/create` requests.
    pub elicitation: Option<Arc<dyn McpElicitationResponder>>,
    /// Provider for `roots/list`.
    pub roots: Option<Arc<dyn McpRootsProvider>>,
    /// Resolver for auth challenges raised during MCP operations. When
    /// installed, [`McpToolAdapter::invoke`] (and other operation paths)
    /// invoke the responder inline on auth challenges and retry — auth
    /// never surfaces as a loop interrupt.
    pub auth: Option<Arc<dyn McpAuthResponder>>,
    /// Handler invoked when an MCP server returns a JSON-RPC error for an
    /// invoked tool. When installed, [`McpToolAdapter::invoke`] forwards
    /// the typed [`McpInvocationError`] to the responder before falling
    /// back to [`ToolError::ExecutionFailed`]; the responder may synthesize
    /// a [`CallToolResult`] (the agent sees a successful tool call) or
    /// pass the error through unchanged.
    pub error_responder: Option<Arc<dyn McpErrorResponder>>,
    /// Broadcast capacity for the [`McpServerEvent`] channel. Defaults to
    /// `DEFAULT_EVENTS_CAPACITY` when `None`.
    pub events_capacity: Option<usize>,
}

/// Attaches transport-local data to outgoing `tools/call` requests.
///
/// Install one with [`McpConnection::with_request_decorator`] or
/// [`McpServerManager::with_request_decorator`].
/// [`McpConnection::call_tool`] builds each request and calls the decorator
/// once, just before sending it, with the call's parameters (read-only, so the
/// call the server receives is the one reported to auth responders and
/// traces) and its extensions. Each call gets its own extensions, and a retry
/// or replay builds a new request.
///
/// The decorator runs inside the INFO-level `mcp.call_tool` span. When a
/// subscriber filters that span out, [`tracing::Span::current`] is whatever
/// enclosing span is enabled, or none, so a decorator that propagates trace
/// context must not assume it is looking at the wire-call span.
///
/// Extensions stay in memory and travel with the message to the transport: a
/// custom [`McpHttpClient`] can read them in [`McpHttpClient::post_message`],
/// for example to copy W3C trace context into HTTP headers. The exception is
/// rmcp's own `RequestMetaObject`, which rmcp serializes into `params._meta`;
/// store transport-only data under a type of your own.
pub trait McpRequestDecorator: Send + Sync {
    /// Called once per outgoing `tools/call` request.
    fn decorate_call_tool(&self, params: &McpCallToolRequestParams, extensions: &mut McpExtensions);
}

impl<F> McpRequestDecorator for F
where
    F: Fn(&McpCallToolRequestParams, &mut McpExtensions) + Send + Sync,
{
    fn decorate_call_tool(
        &self,
        params: &McpCallToolRequestParams,
        extensions: &mut McpExtensions,
    ) {
        self(params, extensions);
    }
}

impl McpHandlerConfig {
    /// Returns an empty handler config.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the sampling responder.
    pub fn with_sampling_responder(mut self, responder: Arc<dyn McpSamplingResponder>) -> Self {
        self.sampling = Some(responder);
        self
    }

    /// Sets the elicitation responder.
    pub fn with_elicitation_responder(
        mut self,
        responder: Arc<dyn McpElicitationResponder>,
    ) -> Self {
        self.elicitation = Some(responder);
        self
    }

    /// Sets the roots provider.
    pub fn with_roots_provider(mut self, provider: Arc<dyn McpRootsProvider>) -> Self {
        self.roots = Some(provider);
        self
    }

    /// Sets the auth responder.
    pub fn with_auth_responder(mut self, responder: Arc<dyn McpAuthResponder>) -> Self {
        self.auth = Some(responder);
        self
    }

    /// Sets the invocation-error responder.
    pub fn with_error_responder(mut self, responder: Arc<dyn McpErrorResponder>) -> Self {
        self.error_responder = Some(responder);
        self
    }

    /// Sets the broadcast capacity for [`McpServerEvent`] subscribers.
    pub fn with_events_capacity(mut self, capacity: usize) -> Self {
        self.events_capacity = Some(capacity);
        self
    }

    /// Builds a handler together with a fresh [`McpClientChannels`] pair —
    /// the notification receiver and a new broadcast sender for
    /// [`McpServerEvent`].
    pub fn build(&self) -> (McpClientHandler, McpClientChannels) {
        self.build_inner(None)
    }

    /// Builds a handler that publishes [`McpServerEvent`] into the provided
    /// broadcast sender. Use this when adopting an externally constructed
    /// rmcp service via [`McpConnection::from_running_service_with_events`]
    /// so subscribers see the same stream.
    pub fn build_with(
        &self,
        events: broadcast::Sender<McpServerEvent>,
    ) -> (McpClientHandler, McpClientChannels) {
        self.build_inner(Some(events))
    }

    fn build_inner(
        &self,
        events: Option<broadcast::Sender<McpServerEvent>>,
    ) -> (McpClientHandler, McpClientChannels) {
        let (notifications_tx, notifications_rx) = mpsc::unbounded_channel();
        let events_tx = events.unwrap_or_else(|| {
            let capacity = self.events_capacity.unwrap_or(DEFAULT_EVENTS_CAPACITY);
            let (tx, _) = broadcast::channel(capacity);
            tx
        });

        let mut capabilities = rmcp_model::ClientCapabilities::default();
        if self.sampling.is_some() {
            capabilities.sampling = Some(McpSamplingCapability::default());
        }
        if self.elicitation.is_some() {
            capabilities.elicitation = Some(
                McpElicitationCapability::new().with_form(McpFormElicitationCapability::default()),
            );
        }
        if self.roots.is_some() {
            capabilities.roots = Some(McpRootsCapabilities::default());
        }

        let handler = McpClientHandler {
            revision: watch::channel(1).0,
            active: Arc::new(AtomicBool::new(true)),
            info: rmcp_model::ClientConfig::new(
                capabilities,
                rmcp_model::Implementation::new("agentkit-mcp", env!("CARGO_PKG_VERSION"))
                    .with_title("agentkit MCP client"),
            )
            .with_protocol_version(rmcp_model::ProtocolVersion::LATEST),
            notifications: notifications_tx,
            events: events_tx.clone(),
            sampling: self.sampling.clone(),
            elicitation: self.elicitation.clone(),
            roots: self.roots.clone(),
        };

        (
            handler,
            McpClientChannels {
                notifications: notifications_rx,
                events: events_tx,
            },
        )
    }
}

/// Notification state is scoped to a connection. Each invalidation advances a
/// watch revision; catalog publishers acknowledge only the revision they fetched.
#[derive(Clone)]
struct McpNotificationSink {
    revision: watch::Sender<u64>,
    active: Arc<AtomicBool>,
    events: broadcast::Sender<McpServerEvent>,
}

impl McpNotificationSink {
    fn mark_catalog_dirty(&self) {
        self.revision
            .send_modify(|revision| *revision = revision.saturating_add(1));
    }

    fn dispatch(&self, notification: rmcp_model::ServerNotification) {
        if !self.active.load(Ordering::Acquire) {
            return;
        }
        use rmcp_model::ServerNotification as N;
        let event = match notification {
            N::ToolListChangedNotification(_) => McpServerEvent::ToolListChanged,
            N::ResourceListChangedNotification(_) => McpServerEvent::ResourceListChanged,
            N::PromptListChangedNotification(_) => McpServerEvent::PromptListChanged,
            N::ResourceUpdatedNotification(update) => {
                let _ = self
                    .events
                    .send(McpServerEvent::ResourceUpdated(update.params));
                return;
            }
            _ => return,
        };
        self.mark_catalog_dirty();
        let _ = self.events.send(event);
    }
}

// Snapshot the peer and its read fault together so an in-flight call never
// diagnoses a disconnect using the state of an auth replacement transport.
#[derive(Clone)]
struct ConnectedPeer {
    peer: Peer<RoleClient>,
    line_limit: Option<stdio::StdioLineLimit>,
}

impl ConnectedPeer {
    fn service_error(&self, error: ServiceError) -> McpError {
        self.stdio_error(&error)
            .unwrap_or_else(|| rmcp_service_error(error))
    }

    fn operation_error(
        &self,
        server_id: &McpServerId,
        method: McpMethod,
        error: ServiceError,
    ) -> McpError {
        self.stdio_error(&error)
            .unwrap_or_else(|| rmcp_operation_error(server_id, method, error))
    }

    fn stdio_error(&self, error: &ServiceError) -> Option<McpError> {
        if matches!(error, ServiceError::TransportClosed) {
            return self.line_limit.as_ref()?.error();
        }
        None
    }

    async fn start_subscriptions(
        &self,
        filter: McpSubscriptionFilter,
        sink: McpNotificationSink,
    ) -> Result<subscriptions::SubscriptionController, McpError> {
        subscriptions::SubscriptionController::start(self.clone(), filter, sink).await
    }
}

/// A live connection to a single MCP server, wrapping an
/// [`rmcp::service::RunningService`].
pub struct McpConnection {
    server_id: McpServerId,
    config: Option<McpServerConfig>,
    inner: Mutex<RmcpClientService>,
    peer: RwLock<ConnectedPeer>,
    auth: Mutex<Option<MetadataMap>>,
    sink: McpNotificationSink,
    subscriptions: Mutex<Option<subscriptions::SubscriptionController>>,
    lifecycle: Mutex<()>,
    epoch: AtomicU64,
    closed: AtomicBool,
    desired_resources: Mutex<BTreeSet<String>>,
    events: broadcast::Sender<McpServerEvent>,
    handler_config: McpHandlerConfig,
    capabilities: RwLock<McpServerCapabilities>,
    request_decorator: Option<Arc<dyn McpRequestDecorator>>,
}

/// The result of replaying an MCP operation after auth resolution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum McpOperationResult {
    /// The server was successfully (re)connected; contains the discovery snapshot.
    Connected(McpDiscoverySnapshot),
    /// A tool call completed; contains the typed rmcp [`CallToolResult`].
    Tool(CallToolResult),
    /// A resource was read successfully.
    Resource(ReadResourceResult),
    /// A prompt was retrieved successfully.
    Prompt(GetPromptResult),
}

impl McpConnection {
    /// Connects to an MCP server with modern discovery or legacy initialization,
    /// and returns a ready-to-use connection. No sampling / elicitation /
    /// roots responders are wired; use [`Self::connect_with_handler`] when
    /// the server may issue those requests.
    pub async fn connect(config: &McpServerConfig) -> Result<Self, McpError> {
        Self::connect_with_auth(config, None, McpHandlerConfig::default()).await
    }

    /// Connects to an MCP server with a fully configured [`McpHandlerConfig`].
    pub async fn connect_with_handler(
        config: &McpServerConfig,
        handler_config: McpHandlerConfig,
    ) -> Result<Self, McpError> {
        Self::connect_with_auth(config, None, handler_config).await
    }

    async fn connect_with_auth(
        config: &McpServerConfig,
        auth: Option<&MetadataMap>,
        handler_config: McpHandlerConfig,
    ) -> Result<Self, McpError> {
        let (handler, channels) = handler_config.build();
        let McpClientChannels {
            notifications: notification_rx,
            events: events_tx,
        } = channels;
        let (service, capabilities, peer) = match &config.transport {
            McpTransportBinding::Stdio(binding) => {
                connect_rmcp_stdio(config, binding, handler).await?
            }
            McpTransportBinding::StreamableHttp(binding) => {
                connect_rmcp_streamable_http(config, binding, auth, handler).await?
            }
        };

        let revision = service.service().revision.clone();
        let sink = McpNotificationSink {
            revision,
            active: service.service().active.clone(),
            events: events_tx.clone(),
        };
        drop(notification_rx);
        let connection = Self {
            server_id: config.id.clone(),
            config: Some(config.clone()),
            inner: Mutex::new(service),
            peer: RwLock::new(peer),
            auth: Mutex::new(auth.cloned()),
            sink,
            subscriptions: Mutex::new(None),
            lifecycle: Mutex::new(()),
            epoch: AtomicU64::new(1),
            closed: AtomicBool::new(false),
            desired_resources: Mutex::new(BTreeSet::new()),
            events: events_tx,
            handler_config,
            capabilities: RwLock::new(capabilities),
            request_decorator: None,
        };
        connection.ensure_subscriptions().await?;
        Ok(connection)
    }

    /// Adopts an externally constructed [`rmcp::service::RunningService`] as
    /// an [`McpConnection`].
    ///
    /// Use this when you need a transport rmcp supports but
    /// [`McpTransportBinding`] does not (in-memory pipes for tests, websockets,
    /// custom IO). Pass the notification receiver returned by
    /// [`McpHandlerConfig::build`]; the handler tracks catalog revisions directly
    /// and the compatibility receiver is released on adoption.
    ///
    /// The connection has no [`McpServerConfig`] attached, so reconnect-on-auth
    /// is unavailable; [`resolve_auth`](Self::resolve_auth) only updates stored
    /// credentials in this mode. Server-pushed events from the underlying
    /// handler are *not* forwarded to subscribers — use
    /// [`Self::from_running_service_with_events`] paired with the broadcast
    /// sender from [`McpClientChannels`] when you need event delivery.
    pub fn from_running_service(
        server_id: impl Into<McpServerId>,
        service: RmcpClientService,
        notifications: mpsc::UnboundedReceiver<McpServerNotification>,
    ) -> Self {
        let (events_tx, _) = broadcast::channel(DEFAULT_EVENTS_CAPACITY);
        Self::from_running_service_with_events(server_id, service, notifications, events_tx)
    }

    /// Variant of [`Self::from_running_service`] that wires the broadcast
    /// sender returned by [`McpHandlerConfig::build`] (or [`build_with`])
    /// so [`Self::subscribe_events`] receivers observe the same stream the
    /// handler is publishing into.
    ///
    /// [`build_with`]: McpHandlerConfig::build_with
    pub fn from_running_service_with_events(
        server_id: impl Into<McpServerId>,
        service: RmcpClientService,
        notifications: mpsc::UnboundedReceiver<McpServerNotification>,
        events: broadcast::Sender<McpServerEvent>,
    ) -> Self {
        Self::from_running_service_with_events_and_handler_config(
            server_id,
            service,
            notifications,
            events,
            McpHandlerConfig::default(),
        )
    }

    /// Variant of [`Self::from_running_service_with_events`] that also
    /// preserves the handler config used to build the adopted service.
    ///
    /// Use this when the connection needs to reach client-side hooks that are
    /// not carried by the rmcp handler itself, such as [`McpAuthResponder`] and
    /// [`McpErrorResponder`] during [`McpToolAdapter`] invocation.
    pub fn from_running_service_with_events_and_handler_config(
        server_id: impl Into<McpServerId>,
        service: RmcpClientService,
        notifications: mpsc::UnboundedReceiver<McpServerNotification>,
        events: broadcast::Sender<McpServerEvent>,
        handler_config: McpHandlerConfig,
    ) -> Self {
        let capabilities = service
            .peer_info()
            .map(|info| rmcp_server_capabilities_to_agentkit(&info.capabilities))
            .unwrap_or_default();
        let peer = ConnectedPeer {
            peer: service.peer().clone(),
            line_limit: None,
        };
        let revision = service.service().revision.clone();
        let sink = McpNotificationSink {
            revision,
            active: service.service().active.clone(),
            events: events.clone(),
        };
        drop(notifications);
        Self {
            server_id: server_id.into(),
            config: None,
            inner: Mutex::new(service),
            peer: RwLock::new(peer),
            auth: Mutex::new(None),
            sink,
            subscriptions: Mutex::new(None),
            lifecycle: Mutex::new(()),
            epoch: AtomicU64::new(1),
            closed: AtomicBool::new(false),
            desired_resources: Mutex::new(BTreeSet::new()),
            events,
            handler_config,
            capabilities: RwLock::new(capabilities),
            request_decorator: None,
        }
    }

    /// Sets the decorator applied to each outgoing `tools/call` request on
    /// this connection, across reconnects. See [`McpRequestDecorator`].
    pub fn with_request_decorator(mut self, decorator: Arc<dyn McpRequestDecorator>) -> Self {
        self.request_decorator = Some(decorator);
        self
    }

    async fn reconnect_inner(&self, auth: Option<&MetadataMap>) -> Result<(), McpError> {
        let _lifecycle = self.lifecycle.lock().await;
        if self.closed.load(Ordering::Acquire) {
            return Err(McpError::Transport("MCP connection is closed".into()));
        }
        let Some(config) = self.config.clone() else {
            return Ok(());
        };
        let (mut handler, channels) = self.handler_config.build_with(self.events.clone());
        handler.revision = self.sink.revision.clone();
        handler.active = Arc::new(AtomicBool::new(false));
        let mut candidate_sink = self.sink.clone();
        candidate_sink.active = handler.active.clone();
        let (service, capabilities, new_peer) = match &config.transport {
            McpTransportBinding::Stdio(binding) => {
                connect_rmcp_stdio(&config, binding, handler).await?
            }
            McpTransportBinding::StreamableHttp(binding) => {
                connect_rmcp_streamable_http(&config, binding, auth, handler).await?
            }
        };
        let modern = new_peer
            .peer
            .peer_info()
            .is_some_and(|info| !info.protocol_version.has_initialize());
        let resources = match self.subscriptions.lock().await.as_ref() {
            Some(controller) => controller.settled_resources().await,
            None => self.desired_resources.lock().await.clone(),
        };
        let controller = if modern {
            let mut filter = filter_for_capabilities(&capabilities);
            if !resources.is_empty() {
                filter.resource_subscriptions = Some(resources.iter().cloned().collect());
            }
            if subscription_filter_is_empty(&filter) {
                None
            } else {
                Some(
                    new_peer
                        .start_subscriptions(filter, candidate_sink.clone())
                        .await?,
                )
            }
        } else {
            // Legacy subscriptions are session-scoped and must be replayed on
            // the candidate before retiring the authoritative old transport.
            for uri in &resources {
                #[allow(deprecated)]
                new_peer
                    .peer
                    .subscribe(rmcp_model::SubscribeRequestParams::new(uri.clone()))
                    .await
                    .map_err(|error| new_peer.service_error(error))?;
            }
            None
        };
        drop(channels.notifications);
        // Acquire every async publication guard before changing state. Cancellation
        // during preparation leaves the old connection and controller untouched.
        let mut inner = self.inner.lock().await;
        let mut active = self.subscriptions.lock().await;
        let mut desired_resources = self.desired_resources.lock().await;
        let next_epoch = self
            .epoch
            .load(Ordering::Acquire)
            .checked_add(1)
            .filter(|epoch| *epoch < u64::MAX)
            .ok_or_else(|| McpError::Transport("MCP connection generation exhausted".into()))?;
        let (mut previous, old_controller, old_peer) = {
            let mut peer = self.peer.write().expect("MCP peer lock poisoned");
            let mut current_capabilities = self
                .capabilities
                .write()
                .expect("MCP capabilities lock poisoned");
            self.epoch.store(next_epoch, Ordering::Release);
            inner.service().active.store(false, Ordering::Release);
            let previous = std::mem::replace(&mut *inner, service);
            candidate_sink.active.store(true, Ordering::Release);
            let old_peer = std::mem::replace(&mut *peer, new_peer);
            *current_capabilities = capabilities;
            *desired_resources = resources;
            (
                previous,
                std::mem::replace(&mut *active, controller),
                old_peer,
            )
        };
        drop(desired_resources);
        drop(active);
        drop(inner);
        drop(old_peer);
        self.mark_catalog_dirty();
        if let Some(mut controller) = old_controller {
            controller.shutdown().await;
        }
        let _ = previous.close().await;
        Ok(())
    }

    fn peer(&self) -> ConnectedPeer {
        self.peer.read().expect("MCP peer lock poisoned").clone()
    }

    /// Returns the [`McpServerId`] for this connection.
    pub fn server_id(&self) -> &McpServerId {
        &self.server_id
    }

    /// Returns the capabilities from the current connection, including auth reconnects.
    pub fn capabilities(&self) -> McpServerCapabilities {
        self.capabilities
            .read()
            .expect("MCP capabilities lock poisoned")
            .clone()
    }

    /// Returns the full wire capabilities of the current peer, including extension
    /// settings, experimental capabilities, and completions.
    pub fn wire_capabilities(&self) -> Option<rmcp_model::ServerCapabilities> {
        self.peer()
            .peer
            .peer_info()
            .map(|info| info.capabilities.clone())
    }

    /// Protocol selected by discovery or the legacy initialization handshake.
    pub fn protocol_version(&self) -> Option<McpProtocolVersion> {
        self.peer()
            .peer
            .peer_info()
            .map(|info| info.protocol_version.clone())
    }

    /// Receives coalesced catalog invalidations; revision one denotes initial discovery.
    pub fn catalog_changes(&self) -> watch::Receiver<u64> {
        self.sink.revision.subscribe()
    }

    /// Returns whether the current peer's transport has terminated.
    /// This does not probe the server or predict transport health.
    pub fn is_transport_closed(&self) -> bool {
        self.peer().peer.is_transport_closed()
    }

    /// Changes whenever authentication replaces the transport or the connection closes.
    pub fn connection_epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    /// Current catalog invalidation revision. A successful fetch acknowledges only its captured revision.
    pub fn catalog_revision(&self) -> u64 {
        *self.sink.revision.borrow()
    }

    fn mark_catalog_dirty(&self) {
        self.sink.mark_catalog_dirty();
    }

    fn modern(&self) -> bool {
        self.protocol_version()
            .is_some_and(|version| !version.has_initialize())
    }

    fn subscription_filter(&self) -> McpSubscriptionFilter {
        let capabilities = self.capabilities();
        filter_for_capabilities(&capabilities)
    }

    async fn ensure_subscriptions(&self) -> Result<(), McpError> {
        let _lifecycle = self.lifecycle.lock().await;
        if self.closed.load(Ordering::Acquire) {
            return Err(McpError::Transport("MCP connection is closed".into()));
        }
        let mut subscriptions = self.subscriptions.lock().await;
        if self.modern() && subscriptions.is_none() {
            let mut filter = self.subscription_filter();
            let resources = self.desired_resources.lock().await;
            if !resources.is_empty() {
                filter.resource_subscriptions = Some(resources.iter().cloned().collect());
            }
            if subscription_filter_is_empty(&filter) {
                return Ok(());
            }
            let mut sink = self.sink.clone();
            sink.active = self.inner.lock().await.service().active.clone();
            let controller = self.peer().start_subscriptions(filter, sink).await?;
            *subscriptions = Some(controller);
        }
        Ok(())
    }

    /// Returns the [`McpHandlerConfig`] this connection was built with.
    /// Used by [`McpToolAdapter`] to reach the registered
    /// [`McpAuthResponder`] when an auth challenge surfaces.
    pub fn handler_config(&self) -> &McpHandlerConfig {
        &self.handler_config
    }

    /// Subscribes to the per-connection [`McpServerEvent`] broadcast.
    ///
    /// Receivers buffer up to `events_capacity` (configured via
    /// [`McpHandlerConfig::with_events_capacity`], defaults to
    /// `DEFAULT_EVENTS_CAPACITY`) before slow consumers are signalled with
    /// [`broadcast::error::RecvError::Lagged`]. Catalog `*ListChanged` events
    /// also advance [`Self::catalog_revision`] independently of broadcast lag.
    /// Hosts reconcile them with [`McpServerManager::refresh_changed_catalogs`].
    pub fn subscribe_events(&self) -> broadcast::Receiver<McpServerEvent> {
        self.events.subscribe()
    }

    /// Subscribes to `notifications/resources/updated` for the given URI.
    ///
    /// Updates surface as [`McpServerEvent::ResourceUpdated`] on every
    /// receiver returned by [`Self::subscribe_events`].
    #[allow(deprecated)]
    pub async fn subscribe_resource(&self, uri: impl Into<String>) -> Result<(), McpError> {
        let uri = uri.into();
        self.ensure_subscriptions().await?;
        let _lifecycle = self.lifecycle.lock().await;
        if let Some(controller) = self.subscriptions.lock().await.as_ref() {
            return controller.subscribe_resource(uri).await;
        }
        if self.modern() {
            // Resource-only servers have no catalog stream to extend. Start a
            // modern stream with the explicit URI, never a legacy subscribe RPC.
            let mut filter = self.subscription_filter();
            filter.resource_subscriptions = Some(vec![uri]);
            let mut sink = self.sink.clone();
            sink.active = self.inner.lock().await.service().active.clone();
            let controller = self.peer().start_subscriptions(filter, sink).await?;
            *self.subscriptions.lock().await = Some(controller);
            return Ok(());
        }
        let peer = self.peer();
        peer.peer
            .subscribe(rmcp_model::SubscribeRequestParams::new(uri.clone()))
            .await
            .map_err(|error| {
                peer.operation_error(
                    &self.server_id,
                    McpMethod::ResourcesSubscribe { uri: uri.clone() },
                    error,
                )
            })?;
        self.desired_resources.lock().await.insert(uri);
        Ok(())
    }

    /// Cancels a previous [`Self::subscribe_resource`] subscription.
    #[allow(deprecated)]
    pub async fn unsubscribe_resource(&self, uri: impl Into<String>) -> Result<(), McpError> {
        let uri = uri.into();
        self.ensure_subscriptions().await?;
        let _lifecycle = self.lifecycle.lock().await;
        if let Some(controller) = self.subscriptions.lock().await.as_ref() {
            return controller.unsubscribe_resource(uri).await;
        }
        if self.modern() {
            // No modern controller means no resource subscription exists.
            return Ok(());
        }
        let peer = self.peer();
        peer.peer
            .unsubscribe(rmcp_model::UnsubscribeRequestParams::new(uri.clone()))
            .await
            .map_err(|error| {
                peer.operation_error(
                    &self.server_id,
                    McpMethod::ResourcesUnsubscribe { uri: uri.clone() },
                    error,
                )
            })?;
        self.desired_resources.lock().await.remove(&uri);
        Ok(())
    }

    /// Negotiates the minimum severity the server should emit through
    /// `notifications/message`. Surfaced as [`McpServerEvent::Logging`].
    #[allow(deprecated)]
    pub async fn set_logging_level(&self, level: McpLoggingLevel) -> Result<(), McpError> {
        let peer = self.peer();
        peer.peer
            .set_level(rmcp_model::SetLevelRequestParams::new(level))
            .await
            .map_err(|error| {
                peer.operation_error(
                    &self.server_id,
                    McpMethod::LoggingSetLevel {
                        level: format!("{level:?}"),
                    },
                    error,
                )
            })
    }

    /// Sends a `notifications/cancelled` to the server, asking it to stop
    /// processing a previously issued request.
    pub async fn notify_cancelled(
        &self,
        params: McpCancelledNotificationParam,
    ) -> Result<(), McpError> {
        let peer = self.peer();
        peer.peer
            .notify_cancelled(params)
            .await
            .map_err(|error| peer.service_error(error))
    }

    /// Notifies the server that the client's roots list has changed; servers
    /// may respond by re-issuing `roots/list`.
    pub async fn notify_roots_list_changed(&self) -> Result<(), McpError> {
        let peer = self.peer();
        peer.peer
            .notify_roots_list_changed()
            .await
            .map_err(|error| peer.service_error(error))
    }

    /// Current acknowledged modern subscription, or `None` for legacy peers.
    pub async fn subscription_status(&self) -> Option<McpSubscriptionStatus> {
        self.subscriptions
            .lock()
            .await
            .as_ref()
            .map(|controller| controller.status())
    }

    /// Watches establishment, accepted filters, disconnects, and recovery.
    pub async fn subscription_changes(&self) -> Option<watch::Receiver<McpSubscriptionStatus>> {
        self.subscriptions
            .lock()
            .await
            .as_ref()
            .map(|controller| controller.subscribe_status())
    }

    /// Closes owned subscriptions before shutting down the underlying transport.
    /// Legacy HTTP sessions retain their protocol-specific DELETE cleanup.
    pub async fn close(&self) -> Result<(), McpError> {
        let _lifecycle = self.lifecycle.lock().await;
        // Acquire every guard before initiating shutdown. Once closed becomes
        // visible, transport cancellation and worker stop need no more awaits.
        let mut inner = self.inner.lock().await;
        let mut subscriptions = self.subscriptions.lock().await;
        self.closed.store(true, Ordering::Release);
        inner.service().active.store(false, Ordering::Release);
        self.epoch
            .store(self.connection_epoch().saturating_add(1), Ordering::Release);
        let controller = subscriptions.take();
        inner.cancellation_token().cancel();
        drop(subscriptions);
        self.mark_catalog_dirty();
        if let Some(mut controller) = controller {
            controller.shutdown().await;
        }
        inner
            .close()
            .await
            .map(|_| ())
            .map_err(|error| McpError::Transport(format!("rmcp service close failed: {error}")))
    }

    /// Stores or clears authentication credentials and, when configured to do
    /// so via [`McpServerConfig`], reconnects to apply them.
    pub async fn resolve_auth(&self, resolution: AuthResolution) -> Result<(), McpError> {
        let mut auth_slot = self.auth.lock().await;
        match resolution {
            AuthResolution::Provided { credentials, .. } => {
                *auth_slot = Some(credentials);
            }
            AuthResolution::Cancelled { .. } => {
                *auth_slot = None;
            }
        }
        let snapshot = auth_slot.clone();
        // Keep auth ordering through reconnect: later resolutions cannot publish
        // an older transport after a newer credential selection.
        // Only reconnect if we have a config to reconnect with. Without one
        // (e.g. constructed via [`from_running_service`]) the auth is stored
        // but not pushed to the live transport.
        if self.config.is_some() {
            self.reconnect_inner(snapshot.as_ref()).await?;
        }
        drop(auth_slot);
        Ok(())
    }

    /// Discovers tools, resources, and prompts that the server advertised.
    pub async fn discover(&self) -> Result<McpDiscoverySnapshot, McpError> {
        self.ensure_subscriptions().await?;
        let capabilities = self.capabilities();
        let tools = async {
            match capabilities.tools {
                Some(_) => self.list_tools().await,
                None => Ok(Vec::new()),
            }
        };
        let resources = async {
            match capabilities.resources {
                Some(_) => self.list_resources().await,
                None => Ok(Vec::new()),
            }
        };
        let prompts = async {
            match capabilities.prompts {
                Some(_) => self.list_prompts().await,
                None => Ok(Vec::new()),
            }
        };
        let (tools, resources, prompts) = tokio::try_join!(tools, resources, prompts)?;
        Ok(McpDiscoverySnapshot {
            server_id: self.server_id.clone(),
            tools,
            resources,
            prompts,
            metadata: MetadataMap::new(),
        })
    }

    /// Lists all tools advertised by the connected MCP server.
    pub async fn list_tools(&self) -> Result<Vec<McpTool>, McpError> {
        let peer = self.peer();
        peer.peer
            .list_all_tools()
            .await
            .map_err(|error| peer.service_error(error))
    }

    /// Lists all resources advertised by the connected MCP server.
    pub async fn list_resources(&self) -> Result<Vec<McpResource>, McpError> {
        let peer = self.peer();
        peer.peer
            .list_all_resources()
            .await
            .map_err(|error| peer.service_error(error))
    }

    /// Lists all prompts advertised by the connected MCP server.
    pub async fn list_prompts(&self) -> Result<Vec<McpPrompt>, McpError> {
        let peer = self.peer();
        peer.peer
            .list_all_prompts()
            .await
            .map_err(|error| peer.service_error(error))
    }

    /// Invokes a tool on the MCP server.
    ///
    /// Returns the typed [`CallToolResult`] — the [`Vec<Content>`] block list,
    /// the optional `structured_content` field, and the `is_error` flag are
    /// all preserved. Adapters convert this into agentkit
    /// [`ToolOutput`]/[`InvocableOutput`] at the boundary.
    pub async fn call_tool(
        &self,
        name: &str,
        arguments: Value,
    ) -> Result<CallToolResult, McpError> {
        self.call_tool_with_request_options(name, arguments, PeerRequestOptions::default())
            .await
    }

    /// Invokes a tool with a fixed response-wait timeout.
    ///
    /// The timeout starts after RMCP admits the request to its outbound queue;
    /// the transport send may still be in flight. Progress does not extend it.
    /// On expiry, RMCP attempts one `notifications/cancelled` for this request
    /// and removes its local pending entry when the cancellation send completes
    /// (including a send error), unless a response or request-send error already
    /// removed it. This method then returns [`McpError::Timeout`] for `tools/call`,
    /// even if the cancellation send failed.
    ///
    /// This is **not a wall-clock deadline**: queue admission and cancellation
    /// transport I/O are outside the response-wait budget. A stalled cancellation
    /// send can delay both timeout return and pending cleanup indefinitely.
    /// Dropping this future (including via an outer timeout) does not guarantee
    /// cancellation or cleanup. Await it to completion to use RMCP's lifecycle.
    ///
    /// Cancellation is best effort, not an acknowledgement of remote termination
    /// or a rollback guarantee. A remote side effect can still complete; inspect
    /// remote state before retrying. A response ready at expiry may win the race.
    /// A zero timeout still admits the request and can dispatch it.
    pub async fn call_tool_with_timeout(
        &self,
        name: &str,
        arguments: Value,
        timeout: Duration,
    ) -> Result<CallToolResult, McpError> {
        self.call_tool_with_request_options(
            name,
            arguments,
            PeerRequestOptions::with_timeout(timeout),
        )
        .await
    }

    async fn call_tool_with_request_options(
        &self,
        name: &str,
        arguments: Value,
        options: PeerRequestOptions,
    ) -> Result<CallToolResult, McpError> {
        // Stdio transports never produce HTTP auth challenges, so skip cloning
        // potentially large tool arguments when building auth-error context.
        let arguments_for_auth = if matches!(
            self.config.as_ref().map(|c| &c.transport),
            Some(McpTransportBinding::Stdio(_))
        ) {
            Value::Null
        } else {
            arguments.clone()
        };
        let mut params = rmcp_model::CallToolRequestParams::new(name.to_string());
        if !arguments.is_null() {
            params =
                params.with_arguments(value_to_json_object(arguments, "tools/call arguments")?);
        }

        // Wire-call span so tool latency on `agent.execute_tool` can be
        // broken down into MCP round-trip vs dispatch overhead. Parents
        // under the loop's execute_tool span via the tracing hierarchy.
        let span = tracing::info_span!(
            "mcp.call_tool",
            "otel.name" = %format!("mcp.call_tool {name}"),
            "mcp.server.id" = %self.server_id,
            "mcp.tool.name" = %name,
            "error.type" = tracing::field::Empty,
        );
        use tracing::Instrument;
        let (peer, result) = async {
            let mut call = rmcp_model::CallToolRequest::new(params);
            if let Some(decorator) = &self.request_decorator {
                decorator.decorate_call_tool(&call.params, &mut call.extensions);
            }
            let request = rmcp_model::ClientRequest::CallToolRequest(call);
            let peer = self.peer();
            let result = async {
                let handle = peer.peer.send_request_with_option(request, options).await?;
                match handle.await_response().await? {
                    rmcp_model::ServerResult::CallToolResult(result) => Ok(result),
                    _ => Err(ServiceError::UnexpectedResponse),
                }
            }
            .await;
            (peer, result)
        }
        .instrument(span.clone())
        .await;
        match result {
            Ok(result) => {
                if result.is_error == Some(true) {
                    span.record("error.type", "tool_error");
                }
                Ok(result)
            }
            Err(ServiceError::Timeout { timeout }) => {
                span.record("error.type", "timeout");
                Err(McpError::Timeout {
                    operation: "tools/call",
                    duration: timeout,
                })
            }
            Err(error) => {
                span.record("error.type", "mcp_error");
                Err(peer.operation_error(
                    &self.server_id,
                    McpMethod::ToolsCall {
                        name: name.to_string(),
                        arguments: arguments_for_auth,
                    },
                    error,
                ))
            }
        }
    }

    /// Reads a resource from the MCP server by URI.
    ///
    /// Returns the typed [`ReadResourceResult`] — the full
    /// [`Vec<McpResourceContents>`] is preserved (text vs blob, mime types,
    /// metadata). Use [`McpResourceHandle`] for the agentkit
    /// [`ResourceProvider`] view that collapses to a single inline `DataRef`.
    pub async fn read_resource(&self, uri: &str) -> Result<ReadResourceResult, McpError> {
        let peer = self.peer();
        peer.peer
            .read_resource(rmcp_model::ReadResourceRequestParams::new(uri))
            .await
            .map_err(|error| {
                peer.operation_error(
                    &self.server_id,
                    McpMethod::ResourcesRead {
                        uri: uri.to_string(),
                    },
                    error,
                )
            })
    }

    /// Retrieves a prompt from the MCP server, rendering it with the given
    /// arguments.
    ///
    /// Returns the typed [`GetPromptResult`] — message role and content
    /// blocks (text/image/audio/embedded resource) are preserved. Use
    /// [`McpPromptHandle`] for the collapsed agentkit [`PromptProvider`]
    /// view.
    pub async fn get_prompt(
        &self,
        name: &str,
        arguments: Value,
    ) -> Result<GetPromptResult, McpError> {
        let arguments_for_auth = if matches!(
            self.config.as_ref().map(|c| &c.transport),
            Some(McpTransportBinding::Stdio(_))
        ) {
            Value::Null
        } else {
            arguments.clone()
        };
        let mut params = rmcp_model::GetPromptRequestParams::new(name);
        if !arguments.is_null() {
            params =
                params.with_arguments(value_to_json_object(arguments, "prompts/get arguments")?);
        }
        let peer = self.peer();
        peer.peer.get_prompt(params).await.map_err(|error| {
            peer.operation_error(
                &self.server_id,
                McpMethod::PromptsGet {
                    name: name.to_string(),
                    arguments: arguments_for_auth,
                },
                error,
            )
        })
    }
}

fn filter_for_capabilities(capabilities: &McpServerCapabilities) -> McpSubscriptionFilter {
    let mut filter = McpSubscriptionFilter::default();
    filter.tools_list_changed = capabilities
        .tools
        .as_ref()
        .and_then(|c| c.list_changed)
        .filter(|enabled| *enabled);
    filter.resources_list_changed = capabilities
        .resources
        .as_ref()
        .and_then(|c| c.list_changed)
        .filter(|enabled| *enabled);
    filter.prompts_list_changed = capabilities
        .prompts
        .as_ref()
        .and_then(|c| c.list_changed)
        .filter(|enabled| *enabled);
    filter
}

fn subscription_filter_is_empty(filter: &McpSubscriptionFilter) -> bool {
    filter.tools_list_changed != Some(true)
        && filter.resources_list_changed != Some(true)
        && filter.prompts_list_changed != Some(true)
        && filter
            .resource_subscriptions
            .as_ref()
            .is_none_or(Vec::is_empty)
}

fn client_lifecycle() -> ClientLifecycleMode {
    ClientLifecycleMode::Auto {
        // Auto must retry discovery at a mutually supported version before an
        // unknown method response can trigger the legacy initialize handshake.
        preferred_versions: vec![
            rmcp_model::ProtocolVersion::V_2026_07_28,
            rmcp_model::ProtocolVersion::V_2025_11_25,
            rmcp_model::ProtocolVersion::V_2025_06_18,
            rmcp_model::ProtocolVersion::V_2025_03_26,
            rmcp_model::ProtocolVersion::V_2024_11_05,
        ],
        legacy_version: Some(rmcp_model::ProtocolVersion::V_2025_11_25),
    }
}

async fn connect_rmcp_stdio(
    config: &McpServerConfig,
    binding: &StdioTransportConfig,
    handler: McpClientHandler,
) -> Result<(RmcpClientService, McpServerCapabilities, ConnectedPeer), McpError> {
    let transport = stdio::StdioTransport::spawn(binding).map_err(McpError::Io)?;
    let line_limit = transport.line_limit();

    let service = handler
        .serve_with_lifecycle(transport, client_lifecycle())
        .await
        .map_err(|error| {
            stdio_initialize_error(&error, &line_limit)
                .unwrap_or_else(|| rmcp_initialize_error(config, error))
        })?;
    let capabilities = service
        .peer_info()
        .map(|info| rmcp_server_capabilities_to_agentkit(&info.capabilities))
        .unwrap_or_default();

    let peer = ConnectedPeer {
        peer: service.peer().clone(),
        line_limit: Some(line_limit),
    };
    Ok((service, capabilities, peer))
}

async fn connect_rmcp_streamable_http(
    config: &McpServerConfig,
    binding: &StreamableHttpTransportConfig,
    auth: Option<&MetadataMap>,
    handler: McpClientHandler,
) -> Result<(RmcpClientService, McpServerCapabilities, ConnectedPeer), McpError> {
    let auth_header = auth
        .and_then(bearer_token_from_metadata)
        .or_else(|| binding.bearer_token.clone());
    let mut rmcp_config = RmcpStreamableHttpClientTransportConfig::with_uri(binding.url.clone());
    if let Some(auth_header) = auth_header {
        rmcp_config = rmcp_config.auth_header(auth_header);
    }
    rmcp_config = rmcp_config.custom_headers(binding.headers.iter().cloned().collect());

    let result = match binding.http_client.as_ref() {
        Some(client) => {
            let transport = StreamableHttpClientTransport::with_client(
                DynHttpClient(client.clone()),
                rmcp_config,
            );
            handler
                .serve_with_lifecycle(transport, client_lifecycle())
                .await
        }
        None => {
            let transport = StreamableHttpClientTransport::from_config(rmcp_config);
            handler
                .serve_with_lifecycle(transport, client_lifecycle())
                .await
        }
    };
    let service = result.map_err(|error| rmcp_initialize_error(config, error))?;
    let capabilities = service
        .peer_info()
        .map(|info| rmcp_server_capabilities_to_agentkit(&info.capabilities))
        .unwrap_or_default();

    let peer = ConnectedPeer {
        peer: service.peer().clone(),
        line_limit: None,
    };
    Ok((service, capabilities, peer))
}

/// Adapter exposing a single MCP resource as a [`ResourceProvider`].
pub struct McpResourceHandle {
    connection: Arc<McpConnection>,
    descriptor: ResourceDescriptor,
}

#[async_trait]
impl ResourceProvider for McpResourceHandle {
    async fn list_resources(&self) -> Result<Vec<ResourceDescriptor>, CapabilityError> {
        Ok(vec![self.descriptor.clone()])
    }

    async fn read_resource(
        &self,
        id: &ResourceId,
        _ctx: &mut CapabilityContext<'_>,
    ) -> Result<ResourceContents, CapabilityError> {
        let result = self
            .connection
            .read_resource(&id.0)
            .await
            .map_err(|error| match error {
                McpError::AuthRequired(request) => {
                    CapabilityError::Unavailable(format!("auth required: {:?}", request))
                }
                other => CapabilityError::ExecutionFailed(other.to_string()),
            })?;
        read_resource_result_to_capabilities(result)
            .map_err(|error| CapabilityError::ExecutionFailed(error.to_string()))
    }
}

/// Adapter exposing a single MCP prompt as a [`PromptProvider`].
pub struct McpPromptHandle {
    connection: Arc<McpConnection>,
    descriptor: PromptDescriptor,
}

#[async_trait]
impl PromptProvider for McpPromptHandle {
    async fn list_prompts(&self) -> Result<Vec<PromptDescriptor>, CapabilityError> {
        Ok(vec![self.descriptor.clone()])
    }

    async fn get_prompt(
        &self,
        id: &PromptId,
        args: Value,
        _ctx: &mut CapabilityContext<'_>,
    ) -> Result<PromptContents, CapabilityError> {
        let result =
            self.connection
                .get_prompt(&id.0, args)
                .await
                .map_err(|error| match error {
                    McpError::AuthRequired(request) => {
                        CapabilityError::Unavailable(format!("auth required: {:?}", request))
                    }
                    other => CapabilityError::ExecutionFailed(other.to_string()),
                })?;
        Ok(get_prompt_result_to_capabilities(result))
    }
}

/// A [`CapabilityProvider`] that surfaces MCP tools, resources, and prompts.
///
/// The tool side is built by wrapping [`McpToolAdapter`]s in
/// [`agentkit_tools_core::ToolInvocableAdapter`], so the same
/// permission-check + adapter-spec plumbing the rest of agentkit uses also
/// applies to MCP tools — this crate no longer ships its own
/// `McpInvocable`.
pub struct McpCapabilityProvider {
    invocables: Vec<Arc<dyn Invocable>>,
    resources: Vec<Arc<dyn ResourceProvider>>,
    prompts: Vec<Arc<dyn PromptProvider>>,
}

impl McpCapabilityProvider {
    /// Builds a capability provider from an existing connection and snapshot,
    /// using the [`McpToolNamespace::Default`] tool naming strategy.
    pub fn from_snapshot(connection: Arc<McpConnection>, snapshot: &McpDiscoverySnapshot) -> Self {
        Self::from_snapshot_with_namespace(connection, snapshot, &McpToolNamespace::Default)
    }

    /// Builds a capability provider with a custom tool naming strategy.
    pub fn from_snapshot_with_namespace(
        connection: Arc<McpConnection>,
        snapshot: &McpDiscoverySnapshot,
        namespace: &McpToolNamespace,
    ) -> Self {
        let server_id = connection.server_id().clone();
        let registry =
            snapshot
                .tools
                .iter()
                .cloned()
                .fold(ToolRegistry::new(), |registry, tool| {
                    registry.with(McpToolAdapter::with_namespace(
                        &server_id,
                        connection.clone(),
                        tool,
                        namespace,
                    ))
                });
        let permissions: Arc<dyn PermissionChecker> = Arc::new(AllowAllPermissions);
        let resources_arc: Arc<dyn agentkit_tools_core::ToolResources> = Arc::new(());
        let invocables =
            ToolCapabilityProvider::from_registry(&registry, permissions, resources_arc)
                .invocables();

        let resources = snapshot
            .resources
            .iter()
            .cloned()
            .map(|resource| {
                Arc::new(McpResourceHandle {
                    connection: connection.clone(),
                    descriptor: resource_descriptor_from_rmcp(resource),
                }) as Arc<dyn ResourceProvider>
            })
            .collect();

        let prompts = snapshot
            .prompts
            .iter()
            .cloned()
            .map(|prompt| {
                Arc::new(McpPromptHandle {
                    connection: connection.clone(),
                    descriptor: prompt_descriptor_from_rmcp(prompt),
                }) as Arc<dyn PromptProvider>
            })
            .collect();

        Self {
            invocables,
            resources,
            prompts,
        }
    }

    /// Merges multiple capability providers into one.
    pub fn merge<I>(providers: I) -> Self
    where
        I: IntoIterator<Item = Self>,
    {
        let mut invocables = Vec::new();
        let mut resources = Vec::new();
        let mut prompts = Vec::new();

        for provider in providers {
            invocables.extend(provider.invocables);
            resources.extend(provider.resources);
            prompts.extend(provider.prompts);
        }

        Self {
            invocables,
            resources,
            prompts,
        }
    }

    /// Connects to an MCP server, performs discovery, and builds a provider.
    pub async fn connect(
        config: &McpServerConfig,
    ) -> Result<(Arc<McpConnection>, Self, McpDiscoverySnapshot), McpError> {
        let connection = Arc::new(McpConnection::connect(config).await?);
        let snapshot = connection.discover().await?;
        let provider = Self::from_snapshot(connection.clone(), &snapshot);

        Ok((connection, provider, snapshot))
    }
}

impl CapabilityProvider for McpCapabilityProvider {
    fn invocables(&self) -> Vec<Arc<dyn Invocable>> {
        self.invocables.clone()
    }

    fn resources(&self) -> Vec<Arc<dyn ResourceProvider>> {
        self.resources.clone()
    }

    fn prompts(&self) -> Vec<Arc<dyn PromptProvider>> {
        self.prompts.clone()
    }
}

/// A connected MCP server together with its configuration and snapshot.
#[derive(Clone)]
pub struct McpServerHandle {
    config: McpServerConfig,
    connection: Arc<McpConnection>,
    snapshot: McpDiscoverySnapshot,
    namespace: McpToolNamespace,
}

impl McpServerHandle {
    /// Returns the original configuration used to connect this server.
    pub fn config(&self) -> &McpServerConfig {
        &self.config
    }

    /// Returns the server's unique identifier.
    pub fn server_id(&self) -> &McpServerId {
        self.connection.server_id()
    }

    /// Returns a shared reference to the underlying [`McpConnection`].
    pub fn connection(&self) -> Arc<McpConnection> {
        self.connection.clone()
    }

    /// Returns the discovery snapshot captured when the server was connected.
    pub fn snapshot(&self) -> &McpDiscoverySnapshot {
        &self.snapshot
    }

    /// Returns the tool naming strategy in effect for this server.
    pub fn namespace(&self) -> &McpToolNamespace {
        &self.namespace
    }

    /// Returns the agentkit-namespaced name of every tool this server
    /// advertised at discovery time, without building adapters or cloning
    /// schemas. Cheaper than [`Self::tool_registry`] when only the names
    /// are needed.
    pub fn tool_names(&self) -> Vec<ToolName> {
        self.snapshot
            .tools
            .iter()
            .map(|tool| ToolName::new(self.namespace.apply(self.server_id(), &tool.name)))
            .collect()
    }

    /// Builds a [`ToolRegistry`] containing an [`McpToolAdapter`] for each tool.
    pub fn tool_registry(&self) -> ToolRegistry {
        self.snapshot
            .tools
            .iter()
            .cloned()
            .fold(ToolRegistry::new(), |registry, tool| {
                registry.with(McpToolAdapter::with_namespace(
                    self.server_id(),
                    self.connection.clone(),
                    tool,
                    &self.namespace,
                ))
            })
    }

    /// Builds an [`McpCapabilityProvider`] from this server's snapshot.
    pub fn capability_provider(&self) -> McpCapabilityProvider {
        McpCapabilityProvider::from_snapshot_with_namespace(
            self.connection.clone(),
            &self.snapshot,
            &self.namespace,
        )
    }
}

/// Connection failure for one server returned by
/// [`McpServerManager::connect_all_settled`].
#[derive(Debug)]
pub struct McpServerConnectionError {
    /// The registered server that failed to connect or complete discovery.
    pub server_id: McpServerId,
    /// The underlying connection or discovery error for this server.
    pub error: McpError,
}

/// Best-effort outcome returned by [`McpServerManager::connect_all_settled`].
///
/// Successful connections are installed into the manager and its tool catalog.
/// Failed entries leave any existing connection for that server untouched.
#[must_use = "inspect `failed` before ignoring the settled MCP connection result"]
pub struct McpConnectAllSettled {
    /// Handles for servers that connected and completed discovery.
    pub connected: Vec<McpServerHandle>,
    /// Per-server failures for servers that did not connect or discover.
    pub failed: Vec<McpServerConnectionError>,
}

impl McpConnectAllSettled {
    /// Returns `true` when every registered server connected successfully.
    pub fn all_connected(&self) -> bool {
        self.failed.is_empty()
    }

    /// Returns `true` when at least one server failed to connect.
    pub fn has_failures(&self) -> bool {
        !self.failed.is_empty()
    }

    /// Borrows the successful connection handles.
    pub fn connected(&self) -> &[McpServerHandle] {
        &self.connected
    }

    /// Borrows the per-server connection failures.
    pub fn failed(&self) -> &[McpServerConnectionError] {
        &self.failed
    }

    /// Consumes the result into successful handles and failures.
    pub fn into_parts(self) -> (Vec<McpServerHandle>, Vec<McpServerConnectionError>) {
        (self.connected, self.failed)
    }
}

impl fmt::Debug for McpConnectAllSettled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let connected = self
            .connected
            .iter()
            .map(|handle| handle.server_id())
            .collect::<Vec<_>>();
        f.debug_struct("McpConnectAllSettled")
            .field("connected", &connected)
            .field("failed", &self.failed)
            .finish()
    }
}

/// Per-server lifecycle options used by [`McpServerManager`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct McpServerOptions {
    /// Maximum time allowed to establish a server connection — transport
    /// setup and the MCP initialize handshake — and complete initial
    /// discovery (`tools/list`, `resources/list`, and `prompts/list`).
    /// Refresh discovery is bounded by the same duration.
    pub connect_timeout: Option<Duration>,
}

impl McpServerOptions {
    /// Creates default server options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the connect timeout.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = Some(timeout);
        self
    }
}

/// Prepared catalog discovery. Fetch outside the manager lock, then publish
/// under the lock. Dropping this value never acknowledges pending changes.
pub struct McpCatalogRefresh {
    server_id: McpServerId,
    connection: Arc<McpConnection>,
    revision: u64,
    epoch: u64,
    publication: u64,
    options: McpServerOptions,
}

impl McpCatalogRefresh {
    /// Returns the target server.
    pub fn server_id(&self) -> &McpServerId {
        &self.server_id
    }

    /// Performs discovery without borrowing the manager.
    pub async fn fetch(self) -> McpCatalogRefreshResult {
        let snapshot =
            McpServerManager::discover_with_options(&self.connection, &self.options).await;
        McpCatalogRefreshResult {
            request: self,
            snapshot,
        }
    }
}

/// Completed discovery with its identity and generation publication fences.
pub struct McpCatalogRefreshResult {
    request: McpCatalogRefresh,
    snapshot: Result<McpDiscoverySnapshot, McpError>,
}

/// Wake sources captured under the manager lock. Rebuild after each wake to
/// include newly connected servers. Waiting does not borrow the manager.
pub struct McpCatalogRefreshWake {
    receivers: Vec<tokio::sync::watch::Receiver<u64>>,
}

impl McpCatalogRefreshWake {
    /// Waits for a pending change or a connection lifecycle change.
    pub async fn changed(&mut self) {
        let waits = self.receivers.iter_mut().map(|receiver| {
            Box::pin(async move {
                let _ = receiver.changed().await;
            })
        });
        let _ = futures_util::future::select_all(waits).await;
    }
}

#[derive(Default)]
struct McpCatalogPublication {
    revision: u64,
    publication: u64,
}

/// Manages the lifecycle of one or more MCP servers.
pub struct McpServerManager {
    configs: BTreeMap<McpServerId, McpServerConfig>,
    options: BTreeMap<McpServerId, McpServerOptions>,
    connections: BTreeMap<McpServerId, McpServerHandle>,
    auth: BTreeMap<McpServerId, MetadataMap>,
    catalog_tx: broadcast::Sender<McpCatalogEvent>,
    namespace: McpToolNamespace,
    handler_config: McpHandlerConfig,
    catalog_writer: CatalogWriter,
    /// Agentkit-namespaced tool names this manager has registered for each
    /// connected server. Used to perform surgical writes against the
    /// [`CatalogWriter`] on connect/disconnect/refresh without rebuilding
    /// the whole catalog.
    server_tools: BTreeMap<McpServerId, BTreeSet<ToolName>>,
    catalog_publications: BTreeMap<McpServerId, McpCatalogPublication>,
    catalog_wake_tx: tokio::sync::watch::Sender<u64>,
    request_decorator: Option<Arc<dyn McpRequestDecorator>>,
}

impl Default for McpServerManager {
    fn default() -> Self {
        let (catalog_tx, _) = broadcast::channel(128);
        let (catalog_writer, _) = dynamic_catalog("mcp");
        Self {
            configs: BTreeMap::new(),
            options: BTreeMap::new(),
            connections: BTreeMap::new(),
            auth: BTreeMap::new(),
            catalog_tx,
            namespace: McpToolNamespace::Default,
            handler_config: McpHandlerConfig::default(),
            catalog_writer,
            server_tools: BTreeMap::new(),
            catalog_publications: BTreeMap::new(),
            catalog_wake_tx: tokio::sync::watch::channel(0).0,
            request_decorator: None,
        }
    }
}

impl McpServerManager {
    /// Creates an empty server manager with no registered servers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the tool naming strategy for every adapter built by this manager.
    pub fn with_namespace(mut self, namespace: McpToolNamespace) -> Self {
        self.namespace = namespace;
        self
    }

    /// Replaces the tool naming strategy in place.
    pub fn set_namespace(&mut self, namespace: McpToolNamespace) -> &mut Self {
        self.namespace = namespace;
        self
    }

    /// Returns the active tool naming strategy.
    pub fn namespace(&self) -> &McpToolNamespace {
        &self.namespace
    }

    /// Replaces the [`McpHandlerConfig`] applied to every connection this
    /// manager opens.
    pub fn with_handler_config(mut self, handler_config: McpHandlerConfig) -> Self {
        self.handler_config = handler_config;
        self
    }

    /// Sets the [`McpHandlerConfig`] in place.
    pub fn set_handler_config(&mut self, handler_config: McpHandlerConfig) -> &mut Self {
        self.handler_config = handler_config;
        self
    }

    /// Returns the active [`McpHandlerConfig`].
    pub fn handler_config(&self) -> &McpHandlerConfig {
        &self.handler_config
    }

    /// Sets the [`McpRequestDecorator`] installed on every connection this
    /// manager opens from now on.
    pub fn with_request_decorator(mut self, decorator: Arc<dyn McpRequestDecorator>) -> Self {
        self.request_decorator = Some(decorator);
        self
    }

    /// Registers a server configuration. Returns `self` for chaining.
    pub fn with_server(mut self, config: McpServerConfig) -> Self {
        self.register_server(config);
        self
    }

    /// Registers a server configuration with lifecycle options. Returns
    /// `self` for chaining.
    pub fn with_server_options(
        mut self,
        config: McpServerConfig,
        options: McpServerOptions,
    ) -> Self {
        self.register_server_with_options(config, options);
        self
    }

    /// Registers a server configuration by mutable reference.
    pub fn register_server(&mut self, config: McpServerConfig) -> &mut Self {
        let id = config.id.clone();
        self.configs.insert(id.clone(), config);
        self.options.entry(id).or_default();
        self
    }

    /// Registers a server configuration and lifecycle options by mutable
    /// reference.
    pub fn register_server_with_options(
        &mut self,
        config: McpServerConfig,
        options: McpServerOptions,
    ) -> &mut Self {
        let id = config.id.clone();
        self.configs.insert(id.clone(), config);
        self.options.insert(id, options);
        self
    }

    /// Returns the handle for a connected server, or `None` if not connected.
    pub fn connected_server(&self, server_id: &McpServerId) -> Option<&McpServerHandle> {
        self.connections.get(server_id)
    }

    /// Returns handles for all currently connected servers.
    pub fn connected_servers(&self) -> Vec<&McpServerHandle> {
        self.connections.values().collect()
    }

    /// Subscribes to MCP catalog and lifecycle events.
    pub fn subscribe_catalog_events(&self) -> broadcast::Receiver<McpCatalogEvent> {
        self.catalog_tx.subscribe()
    }

    fn emit_catalog_event(&self, event: McpCatalogEvent) {
        let _ = self.catalog_tx.send(event);
    }

    async fn discover_with_options(
        connection: &McpConnection,
        options: &McpServerOptions,
    ) -> Result<McpDiscoverySnapshot, McpError> {
        match options.connect_timeout {
            Some(timeout) => tokio::time::timeout(timeout, connection.discover())
                .await
                .map_err(|_| McpError::Timeout {
                    operation: "discover",
                    duration: timeout,
                })?,
            None => connection.discover().await,
        }
    }

    async fn connect_and_discover(
        config: &McpServerConfig,
        auth: Option<&MetadataMap>,
        handler_config: McpHandlerConfig,
        request_decorator: Option<Arc<dyn McpRequestDecorator>>,
        options: &McpServerOptions,
    ) -> Result<(Arc<McpConnection>, McpDiscoverySnapshot), McpError> {
        let connect = async {
            let mut connection =
                McpConnection::connect_with_auth(config, auth, handler_config).await?;
            connection.request_decorator = request_decorator;
            let connection = Arc::new(connection);
            let snapshot = connection.discover().await?;
            Ok((connection, snapshot))
        };
        match options.connect_timeout {
            Some(timeout) => {
                tokio::time::timeout(timeout, connect)
                    .await
                    .map_err(|_| McpError::Timeout {
                        operation: "connect",
                        duration: timeout,
                    })?
            }
            None => connect.await,
        }
    }

    /// Connects a single registered server by its identifier.
    pub async fn connect_server(
        &mut self,
        server_id: &McpServerId,
    ) -> Result<McpServerHandle, McpError> {
        let config = self
            .configs
            .get(server_id)
            .cloned()
            .ok_or_else(|| McpError::UnknownServer(server_id.to_string()))?;
        let options = self.options.get(server_id).cloned().unwrap_or_default();
        let (connection, snapshot) = Self::connect_and_discover(
            &config,
            self.auth.get(server_id),
            self.handler_config.clone(),
            self.request_decorator.clone(),
            &options,
        )
        .await?;
        let handle = McpServerHandle {
            config,
            connection,
            snapshot,
            namespace: self.namespace.clone(),
        };
        let previous = self.install_connection(server_id.clone(), handle.clone());
        if let Some(previous) = previous {
            let _ = previous.connection.close().await;
        }
        Ok(handle)
    }

    /// Commits a connection and its complete catalog without suspension. The
    /// caller closes the returned old handle only after this state is consistent.
    fn install_connection(
        &mut self,
        server_id: McpServerId,
        handle: McpServerHandle,
    ) -> Option<McpServerHandle> {
        self.catalog_publications.remove(&server_id);
        self.register_server_tools_with(&server_id, &handle.connection, &handle.snapshot);
        let previous = self.connections.insert(server_id.clone(), handle);
        self.catalog_wake_tx
            .send_modify(|revision| *revision = revision.saturating_add(1));
        self.emit_catalog_event(McpCatalogEvent::ServerConnected { server_id });
        previous
    }

    /// Connects all registered servers concurrently.
    pub async fn connect_all(&mut self) -> Result<Vec<McpServerHandle>, McpError> {
        let plans: Vec<(
            McpServerId,
            McpServerConfig,
            McpServerOptions,
            Option<MetadataMap>,
        )> = self
            .configs
            .iter()
            .map(|(id, cfg)| {
                (
                    id.clone(),
                    cfg.clone(),
                    self.options.get(id).cloned().unwrap_or_default(),
                    self.auth.get(id).cloned(),
                )
            })
            .collect();
        let handler_config = self.handler_config.clone();
        let request_decorator = self.request_decorator.clone();
        let namespace = self.namespace.clone();

        let futures = plans.into_iter().map(|(server_id, config, options, auth)| {
            let handler_config = handler_config.clone();
            let request_decorator = request_decorator.clone();
            let namespace = namespace.clone();
            async move {
                let (connection, snapshot) = Self::connect_and_discover(
                    &config,
                    auth.as_ref(),
                    handler_config,
                    request_decorator,
                    &options,
                )
                .await?;
                Ok::<(McpServerId, McpServerHandle), McpError>((
                    server_id,
                    McpServerHandle {
                        config,
                        connection,
                        snapshot,
                        namespace,
                    },
                ))
            }
        });

        let results = try_join_all(futures).await?;
        let mut handles = Vec::with_capacity(results.len());
        let mut replaced = Vec::new();
        for (server_id, handle) in results {
            if let Some(previous) = self.install_connection(server_id, handle.clone()) {
                replaced.push(previous);
            }
            handles.push(handle);
        }
        // Every successful installation is consistent before any cleanup await.
        for previous in replaced {
            let _ = previous.connection.close().await;
        }
        Ok(handles)
    }

    /// Connects all registered servers concurrently and waits for every
    /// connection attempt to settle.
    ///
    /// Unlike [`Self::connect_all`], this method does not fail fast. Every
    /// unconnected server is attempted in parallel; successful connections
    /// are installed into the manager and tool catalog, while each failed
    /// connection is returned with its [`McpServerId`] and [`McpError`].
    ///
    /// Already-connected servers are not re-handshaken: their existing
    /// handles are left untouched and returned as connected.
    pub async fn connect_all_settled(&mut self) -> McpConnectAllSettled {
        let server_ids: Vec<McpServerId> = self.configs.keys().cloned().collect();
        self.connect_servers_settled(server_ids).await
    }

    /// Connects the given registered servers concurrently and waits for
    /// every connection attempt to settle.
    ///
    /// The settled semantics match [`Self::connect_all_settled`], scoped to
    /// `server_ids`. The call is idempotent per server:
    ///
    /// - already-connected servers are not re-handshaken; their existing
    ///   handles are returned as connected,
    /// - unregistered identifiers settle as failures with
    ///   [`McpError::UnknownServer`],
    /// - duplicate identifiers are attempted once.
    ///
    /// This is the building block for lazy, on-demand connection strategies:
    /// connect exactly the servers a turn needs, in parallel, without
    /// touching (or resurrecting) anything else the manager knows about.
    pub async fn connect_servers_settled<I, T>(&mut self, server_ids: I) -> McpConnectAllSettled
    where
        I: IntoIterator<Item = T>,
        T: Into<McpServerId>,
    {
        let mut connected = Vec::new();
        let mut failures = Vec::new();
        let mut seen = BTreeSet::new();
        let mut plans: Vec<(
            McpServerId,
            McpServerConfig,
            McpServerOptions,
            Option<MetadataMap>,
        )> = Vec::new();

        for server_id in server_ids {
            let server_id: McpServerId = server_id.into();
            if !seen.insert(server_id.clone()) {
                continue;
            }
            if let Some(existing) = self.connections.get(&server_id) {
                connected.push(existing.clone());
                continue;
            }
            let Some(config) = self.configs.get(&server_id).cloned() else {
                failures.push(McpServerConnectionError {
                    error: McpError::UnknownServer(server_id.to_string()),
                    server_id,
                });
                continue;
            };
            plans.push((
                server_id.clone(),
                config,
                self.options.get(&server_id).cloned().unwrap_or_default(),
                self.auth.get(&server_id).cloned(),
            ));
        }

        let handler_config = self.handler_config.clone();
        let request_decorator = self.request_decorator.clone();
        let namespace = self.namespace.clone();

        let futures = plans.into_iter().map(|(server_id, config, options, auth)| {
            let handler_config = handler_config.clone();
            let request_decorator = request_decorator.clone();
            let namespace = namespace.clone();
            async move {
                let result = async {
                    let (connection, snapshot) = Self::connect_and_discover(
                        &config,
                        auth.as_ref(),
                        handler_config,
                        request_decorator,
                        &options,
                    )
                    .await?;
                    Ok::<McpServerHandle, McpError>(McpServerHandle {
                        config,
                        connection,
                        snapshot,
                        namespace,
                    })
                }
                .await;
                (server_id, result)
            }
        });

        let results = join_all(futures).await;
        let mut replaced = Vec::new();

        for (server_id, result) in results {
            match result {
                Ok(handle) => {
                    if let Some(previous) = self.install_connection(server_id, handle.clone()) {
                        replaced.push(previous);
                    }
                    connected.push(handle);
                }
                Err(error) => {
                    failures.push(McpServerConnectionError { server_id, error });
                }
            }
        }

        for previous in replaced {
            let _ = previous.connection.close().await;
        }

        McpConnectAllSettled {
            connected,
            failed: failures,
        }
    }

    /// Prepares explicit refresh without network I/O. Marks the server dirty
    /// so failed or cancelled work can be retried by the changed-catalog path.
    pub fn prepare_catalog_refresh(
        &self,
        server_id: &McpServerId,
    ) -> Result<McpCatalogRefresh, McpError> {
        let handle = self
            .connections
            .get(server_id)
            .ok_or_else(|| McpError::UnknownServer(server_id.to_string()))?;
        handle.connection.mark_catalog_dirty();
        Ok(self.catalog_refresh_request(server_id, handle))
    }

    fn catalog_refresh_request(
        &self,
        server_id: &McpServerId,
        handle: &McpServerHandle,
    ) -> McpCatalogRefresh {
        McpCatalogRefresh {
            server_id: server_id.clone(),
            connection: handle.connection.clone(),
            revision: handle.connection.catalog_revision(),
            epoch: handle.connection.connection_epoch(),
            publication: self
                .catalog_publications
                .get(server_id)
                .map_or(0, |state| state.publication),
            options: self.options.get(server_id).cloned().unwrap_or_default(),
        }
    }

    /// Coalesces notifications into one request per dirty server. Preparation
    /// never acknowledges changes, so dropping a request leaves it retryable.
    pub fn prepare_changed_catalogs(&self) -> Vec<McpCatalogRefresh> {
        self.connections
            .iter()
            .filter_map(|(server_id, handle)| {
                let published = self
                    .catalog_publications
                    .get(server_id)
                    .map_or(0, |state| state.revision);
                let revision = handle.connection.catalog_revision();
                (revision == u64::MAX || revision != published)
                    .then(|| self.catalog_refresh_request(server_id, handle))
            })
            .collect()
    }

    /// Captures wake sources while locked. Await outside the lock and rebuild
    /// after each wake. Already-dirty servers wake immediately.
    pub fn catalog_refresh_wake(&self) -> McpCatalogRefreshWake {
        let mut receivers = vec![self.catalog_wake_tx.subscribe()];
        for (server_id, handle) in &self.connections {
            let mut receiver = handle.connection.catalog_changes();
            let published = self
                .catalog_publications
                .get(server_id)
                .map_or(0, |state| state.revision);
            let revision = *receiver.borrow();
            if revision == u64::MAX || revision != published {
                receiver.mark_changed();
            }
            receivers.push(receiver);
        }
        McpCatalogRefreshWake { receivers }
    }

    /// Publishes only while connection identity, connection epoch, notification
    /// revision and prior publication still match. Superseded results are ignored.
    /// Failure retains the previous catalog and dirty revision for retry.
    pub fn publish_catalog_refresh(
        &mut self,
        result: McpCatalogRefreshResult,
    ) -> Result<Vec<McpCatalogEvent>, McpError> {
        let McpCatalogRefreshResult { request, snapshot } = result;
        let Some(handle) = self.connections.get(&request.server_id) else {
            return Ok(Vec::new());
        };
        let publication = self
            .catalog_publications
            .get(&request.server_id)
            .map_or(0, |state| state.publication);
        if !Arc::ptr_eq(&handle.connection, &request.connection)
            || handle.connection.connection_epoch() != request.epoch
            || handle.connection.catalog_revision() != request.revision
            || publication != request.publication
        {
            return Ok(Vec::new());
        }
        let snapshot = match snapshot {
            Ok(snapshot) => snapshot,
            Err(error) => {
                self.emit_catalog_event(McpCatalogEvent::RefreshFailed {
                    server_id: request.server_id,
                    message: error.to_string(),
                });
                return Err(error);
            }
        };
        let events = diff_discovery_snapshots(&request.server_id, &handle.snapshot, &snapshot);
        self.apply_catalog_events(&request.server_id, &snapshot, &events);
        self.connections
            .get_mut(&request.server_id)
            .expect("identity checked above")
            .snapshot = snapshot;
        self.catalog_publications.insert(
            request.server_id,
            McpCatalogPublication {
                revision: request.revision,
                publication: publication.saturating_add(1),
            },
        );
        for event in &events {
            self.emit_catalog_event(event.clone());
        }
        Ok(events)
    }

    /// Re-discovers capabilities. Prefer prepare/fetch/publish for shared managers.
    pub async fn refresh_server(
        &mut self,
        server_id: &McpServerId,
    ) -> Result<McpDiscoverySnapshot, McpError> {
        let request = self.prepare_catalog_refresh(server_id)?;
        self.publish_catalog_refresh(request.fetch().await)?;
        Ok(self
            .connections
            .get(server_id)
            .expect("server remains connected")
            .snapshot
            .clone())
    }

    /// Refreshes dirty servers concurrently, isolating failures. All completed
    /// results are processed before the first error is returned.
    pub async fn refresh_changed_catalogs(&mut self) -> Result<Vec<McpCatalogEvent>, McpError> {
        let results = join_all(
            self.prepare_changed_catalogs()
                .into_iter()
                .map(McpCatalogRefresh::fetch),
        )
        .await;
        let mut emitted = Vec::new();
        let mut first_error = None;
        for result in results {
            match self.publish_catalog_refresh(result) {
                Ok(events) => emitted.extend(events),
                Err(error) => {
                    if first_error.is_none() {
                        first_error = Some(error);
                    }
                }
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(emitted),
        }
    }

    /// Disconnects a server and removes it from active connections.
    ///
    /// The server's tools are always removed from the catalog and
    /// [`McpCatalogEvent::ServerDisconnected`] is always emitted, even when
    /// closing the underlying connection fails — the returned error is
    /// advisory. After this method returns the manager no longer tracks the
    /// connection, and the server (whose config stays registered) can be
    /// reconnected via [`Self::connect_server`].
    pub async fn disconnect_server(&mut self, server_id: &McpServerId) -> Result<(), McpError> {
        let Some(handle) = self.connections.remove(server_id) else {
            return Err(McpError::UnknownServer(server_id.to_string()));
        };
        self.catalog_publications.remove(server_id);
        self.catalog_wake_tx
            .send_modify(|revision| *revision = revision.saturating_add(1));
        self.unregister_server_tools(server_id);
        self.emit_catalog_event(McpCatalogEvent::ServerDisconnected {
            server_id: server_id.clone(),
        });
        handle.connection.close().await
    }

    /// Removes a server's registration entirely: its config, options, and
    /// stored credentials. If the server is currently connected it is
    /// disconnected first (tools unregistered,
    /// [`McpCatalogEvent::ServerDisconnected`] emitted), and any close error
    /// is returned as advisory after the removal has completed.
    ///
    /// Unlike [`Self::disconnect_server`], the server cannot be reconnected
    /// afterwards without registering it again, and bulk operations such as
    /// [`Self::connect_all_settled`] no longer attempt it.
    pub async fn unregister_server(&mut self, server_id: &McpServerId) -> Result<(), McpError> {
        let was_registered = self.configs.remove(server_id).is_some();
        self.options.remove(server_id);
        self.auth.remove(server_id);
        match self.disconnect_server(server_id).await {
            // Registered but not connected: nothing to close.
            Err(McpError::UnknownServer(_)) if was_registered => Ok(()),
            result => result,
        }
    }

    /// Stores or clears authentication credentials for a server.
    pub async fn resolve_auth(&mut self, resolution: AuthResolution) -> Result<(), McpError> {
        let server_id = resolution
            .request()
            .server_id()
            .ok_or_else(|| McpError::AuthResolution("auth resolution missing server id".into()))?;
        let server_id = McpServerId::new(server_id);
        match &resolution {
            AuthResolution::Provided { credentials, .. } => {
                self.auth.insert(server_id.clone(), credentials.clone());
            }
            AuthResolution::Cancelled { .. } => {
                self.auth.remove(&server_id);
            }
        }

        if let Some(handle) = self.connections.get(&server_id) {
            handle.connection.resolve_auth(resolution).await?;
        } else if !self.configs.contains_key(&server_id) {
            return Err(McpError::UnknownServer(server_id.to_string()));
        }
        self.emit_catalog_event(McpCatalogEvent::AuthChanged { server_id });
        Ok(())
    }

    /// Builds a one-shot snapshot [`ToolRegistry`] of every tool across all
    /// connected servers. Use [`source`](Self::source) instead when wiring
    /// the manager into an [`agentkit_loop::Agent`] so tool catalog changes
    /// flow through automatically.
    pub fn tool_registry(&self) -> ToolRegistry {
        self.connections
            .values()
            .fold(ToolRegistry::new(), |mut registry, handle| {
                for tool in handle.snapshot.tools.iter().cloned() {
                    registry.register(McpToolAdapter::with_namespace(
                        handle.server_id(),
                        handle.connection.clone(),
                        tool,
                        &self.namespace,
                    ));
                }
                registry
            })
    }

    /// Returns the manager's federated [`CatalogReader`].
    ///
    /// The manager keeps an internal `CatalogWriter` in sync with every
    /// connect, disconnect, and catalog refresh; the returned reader sees
    /// the added/removed/changed tool sets via
    /// [`ToolSource::drain_catalog_events`]. Pass it to
    /// [`agentkit_loop::AgentBuilder::tools`] alongside any frozen native
    /// [`ToolRegistry`].
    ///
    /// Each call returns a fresh reader subscription — events emitted before
    /// this call are not replayed. Call once at agent setup time and reuse.
    pub fn source(&self) -> CatalogReader {
        self.catalog_writer.reader()
    }

    /// Surgically updates the tool catalog from the diff events produced
    /// by [`diff_discovery_snapshots`]. Only [`McpCatalogEvent::ToolsChanged`]
    /// affects the catalog — resource and prompt diffs are observed by the
    /// caller via the broadcast stream and don't touch tool state.
    fn apply_catalog_events(
        &mut self,
        server_id: &McpServerId,
        snapshot: &McpDiscoverySnapshot,
        events: &[McpCatalogEvent],
    ) {
        for event in events {
            if let McpCatalogEvent::ToolsChanged {
                added,
                removed,
                changed,
                ..
            } = event
            {
                self.apply_server_tool_diff(server_id, snapshot, added, removed, changed);
            }
        }
    }

    /// Registers every tool from a freshly-discovered snapshot, recording
    /// the agentkit-namespaced names so [`Self::unregister_server_tools`]
    /// can later remove exactly this set.
    fn register_server_tools_with(
        &mut self,
        server_id: &McpServerId,
        connection: &Arc<McpConnection>,
        snapshot: &McpDiscoverySnapshot,
    ) {
        let previous = self.server_tools.remove(server_id).unwrap_or_default();
        let mut names = BTreeSet::new();
        for tool in &snapshot.tools {
            let adapter = McpToolAdapter::with_namespace(
                server_id,
                connection.clone(),
                tool.clone(),
                &self.namespace,
            );
            names.insert(adapter.spec().name.clone());
            self.catalog_writer.upsert(Arc::new(adapter));
        }
        for stale in previous.difference(&names) {
            self.catalog_writer.remove(stale);
        }
        self.server_tools.insert(server_id.clone(), names);
    }

    /// Removes every agentkit-namespaced tool previously registered for
    /// `server_id`. No-op if the server was never registered.
    fn unregister_server_tools(&mut self, server_id: &McpServerId) {
        let Some(names) = self.server_tools.remove(server_id) else {
            return;
        };
        for name in names {
            self.catalog_writer.remove(&name);
        }
    }

    /// Applies a per-tool diff (in raw MCP names) against the current
    /// catalog: removes are pruned, adds and changes are upserted from the
    /// fresh snapshot. Updates the per-server name index accordingly.
    fn apply_server_tool_diff(
        &mut self,
        server_id: &McpServerId,
        snapshot: &McpDiscoverySnapshot,
        added: &[String],
        removed: &[String],
        changed: &[String],
    ) {
        let connection = match self.connections.get(server_id) {
            Some(handle) => handle.connection.clone(),
            None => return,
        };
        let names = self.server_tools.entry(server_id.clone()).or_default();

        for raw_name in removed {
            let agentkit_name = ToolName::new(self.namespace.apply(server_id, raw_name));
            if names.remove(&agentkit_name) {
                self.catalog_writer.remove(&agentkit_name);
            }
        }

        let upsert_count = added.len() + changed.len();
        if upsert_count == 0 {
            return;
        }

        const PREFIX_SCAN_LIMIT: usize = 16;
        let mut tool_index: Option<HashMap<&str, &McpTool>> = None;

        for raw_name in added.iter().chain(changed.iter()) {
            let tool = if let Some(index) = &tool_index {
                index.get(raw_name.as_str()).copied()
            } else if let Some(found) = snapshot
                .tools
                .iter()
                .take(PREFIX_SCAN_LIMIT)
                .find(|tool| tool.name.as_ref() == raw_name.as_str())
            {
                Some(found)
            } else if upsert_count > 4 && snapshot.tools.len() > PREFIX_SCAN_LIMIT {
                let index = tool_index.get_or_insert_with(|| {
                    let mut map = HashMap::with_capacity(snapshot.tools.len());
                    for tool in &snapshot.tools {
                        map.entry(tool.name.as_ref()).or_insert(tool);
                    }
                    map
                });
                index.get(raw_name.as_str()).copied()
            } else {
                snapshot
                    .tools
                    .iter()
                    .skip(PREFIX_SCAN_LIMIT)
                    .find(|tool| tool.name.as_ref() == raw_name.as_str())
            };
            if let Some(tool) = tool {
                let adapter = McpToolAdapter::with_namespace(
                    server_id,
                    connection.clone(),
                    tool.clone(),
                    &self.namespace,
                );
                names.insert(adapter.spec().name.clone());
                self.catalog_writer.upsert(Arc::new(adapter));
            }
        }
    }

    /// Builds a combined [`McpCapabilityProvider`] from all connected servers.
    pub fn capability_provider(&self) -> McpCapabilityProvider {
        McpCapabilityProvider::merge(
            self.connections
                .values()
                .map(McpServerHandle::capability_provider),
        )
    }
}

fn diff_discovery_snapshots(
    server_id: &McpServerId,
    previous: &McpDiscoverySnapshot,
    current: &McpDiscoverySnapshot,
) -> Vec<McpCatalogEvent> {
    let mut events = Vec::new();
    let (added, removed, changed) = diff_named_items(
        previous.tools.iter().map(|item| (item.name.as_ref(), item)),
        current.tools.iter().map(|item| (item.name.as_ref(), item)),
    );
    if !added.is_empty() || !removed.is_empty() || !changed.is_empty() {
        events.push(McpCatalogEvent::ToolsChanged {
            server_id: server_id.clone(),
            added,
            removed,
            changed,
        });
    }

    let (added, removed, changed) = diff_named_items(
        previous
            .resources
            .iter()
            .map(|item| (item.uri.as_str(), item)),
        current
            .resources
            .iter()
            .map(|item| (item.uri.as_str(), item)),
    );
    if !added.is_empty() || !removed.is_empty() || !changed.is_empty() {
        events.push(McpCatalogEvent::ResourcesChanged {
            server_id: server_id.clone(),
            added,
            removed,
            changed,
        });
    }

    let (added, removed, changed) = diff_named_items(
        previous
            .prompts
            .iter()
            .map(|item| (item.name.as_str(), item)),
        current
            .prompts
            .iter()
            .map(|item| (item.name.as_str(), item)),
    );
    if !added.is_empty() || !removed.is_empty() || !changed.is_empty() {
        events.push(McpCatalogEvent::PromptsChanged {
            server_id: server_id.clone(),
            added,
            removed,
            changed,
        });
    }

    events
}

/// Merge-walks two name-keyed sequences and produces added/removed/changed
/// name lists. Each side is sorted in place; no intermediate maps are
/// allocated. Names are cloned only at output time.
fn diff_named_items<'a, T>(
    previous: impl IntoIterator<Item = (&'a str, &'a T)>,
    current: impl IntoIterator<Item = (&'a str, &'a T)>,
) -> (Vec<String>, Vec<String>, Vec<String>)
where
    T: PartialEq + 'a,
{
    let mut prev: Vec<(&str, &T)> = previous.into_iter().collect();
    let mut curr: Vec<(&str, &T)> = current.into_iter().collect();
    prev.sort_unstable_by_key(|(name, _)| *name);
    curr.sort_unstable_by_key(|(name, _)| *name);

    let mut added = Vec::new();
    let mut removed = Vec::new();
    let mut changed = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < prev.len() && j < curr.len() {
        match prev[i].0.cmp(curr[j].0) {
            std::cmp::Ordering::Less => {
                removed.push(prev[i].0.to_string());
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                added.push(curr[j].0.to_string());
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                if prev[i].1 != curr[j].1 {
                    changed.push(curr[j].0.to_string());
                }
                i += 1;
                j += 1;
            }
        }
    }
    while i < prev.len() {
        removed.push(prev[i].0.to_string());
        i += 1;
    }
    while j < curr.len() {
        added.push(curr[j].0.to_string());
        j += 1;
    }

    (added, removed, changed)
}

/// Adapter exposing an MCP tool as an agentkit [`Tool`].
pub struct McpToolAdapter {
    tool_name: String,
    connection: Arc<McpConnection>,
    spec: ToolSpec,
}

impl McpToolAdapter {
    /// Creates a new tool adapter for the given MCP tool, using the
    /// [`McpToolNamespace::Default`] naming strategy.
    pub fn new(server_id: &McpServerId, connection: Arc<McpConnection>, tool: McpTool) -> Self {
        Self::with_namespace(server_id, connection, tool, &McpToolNamespace::Default)
    }

    /// Creates a new tool adapter with a custom name-namespacing strategy.
    pub fn with_namespace(
        server_id: &McpServerId,
        connection: Arc<McpConnection>,
        tool: McpTool,
        namespace: &McpToolNamespace,
    ) -> Self {
        let spec = tool_spec_from_tool(server_id, &tool, namespace);
        Self {
            tool_name: tool.name.into_owned(),
            connection,
            spec,
        }
    }

    async fn handle_invocation_error(
        &self,
        err: McpInvocationError,
        input: &Value,
    ) -> Result<CallToolResult, ToolError> {
        let Some(responder) = self.connection.handler_config().error_responder.clone() else {
            return Err(tool_error_from_invocation(err));
        };
        let method = McpMethod::ToolsCall {
            name: self.tool_name.clone(),
            arguments: input.clone(),
        };
        let ctx = McpErrorContext {
            server_id: self.connection.server_id(),
            method: &method,
            input: Some(input),
        };
        match responder.handle(&err, ctx).await {
            ErrorResponderOutcome::SynthesizeResult(result) => Ok(result),
            ErrorResponderOutcome::PassThrough => Err(tool_error_from_invocation(err)),
        }
    }
}

/// Maps a JSON-RPC invocation error that no [`McpErrorResponder`]
/// synthesized into the [`ToolError`] vocabulary. Request-side faults —
/// invalid params, invalid request, parse errors — surface as
/// [`ToolError::InvalidInput`] so the model is told to fix its arguments
/// rather than that the tool broke; server-side and unrecognized codes stay
/// [`ToolError::ExecutionFailed`].
fn tool_error_from_invocation(error: McpInvocationError) -> ToolError {
    match &error {
        McpInvocationError::InvalidParams { .. }
        | McpInvocationError::InvalidRequest { .. }
        | McpInvocationError::ParseError { .. } => ToolError::InvalidInput(error.to_string()),
        _ => ToolError::ExecutionFailed(error.to_string()),
    }
}

/// Maps a non-invocation [`McpError`] onto the [`ToolError`] vocabulary.
///
/// I/O, transport, and timeout failures mean the connection itself is
/// unhealthy rather than that the call was invalid, so they surface as
/// [`ToolError::Unavailable`] — callers can match on the variant to trigger
/// reconnects without string-inspection. JSON-RPC application errors and
/// everything else remain [`ToolError::ExecutionFailed`].
fn tool_error_from_mcp(error: McpError) -> ToolError {
    match &error {
        McpError::Io(_) | McpError::Transport(_) | McpError::Timeout { .. } => {
            ToolError::Unavailable(error.to_string())
        }
        _ => ToolError::ExecutionFailed(error.to_string()),
    }
}

#[async_trait]
impl Tool for McpToolAdapter {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    async fn invoke(
        &self,
        request: ToolRequest,
        _ctx: &mut ToolContext<'_>,
    ) -> Result<ToolResult, ToolError> {
        let input = request.input;
        let handlers = self.connection.handler_config();
        let mut saved_input =
            (handlers.auth.is_some() || handlers.error_responder.is_some()).then(|| input.clone());
        let result = match self.connection.call_tool(&self.tool_name, input).await {
            Ok(result) => result,
            Err(McpError::AuthRequired(auth_request)) => {
                let responder = handlers.auth.clone().ok_or_else(|| {
                    ToolError::ExecutionFailed(
                        "MCP server requires auth but no McpAuthResponder is registered".into(),
                    )
                })?;
                let resolution = responder.resolve(*auth_request).await.map_err(|error| {
                    ToolError::ExecutionFailed(format!("auth responder failed: {error}"))
                })?;
                match &resolution {
                    AuthResolution::Provided { .. } => {
                        self.connection
                            .resolve_auth(resolution.clone())
                            .await
                            .map_err(|error| {
                                ToolError::ExecutionFailed(format!(
                                    "applying auth resolution failed: {error}"
                                ))
                            })?;
                    }
                    AuthResolution::Cancelled { .. } => {
                        return Err(ToolError::ExecutionFailed(
                            "user cancelled MCP auth flow".into(),
                        ));
                    }
                }
                let retry_input = if handlers.error_responder.is_some() {
                    saved_input
                        .as_ref()
                        .expect("saved when auth handler is registered")
                        .clone()
                } else {
                    saved_input
                        .take()
                        .expect("saved when auth handler is registered")
                };
                match self
                    .connection
                    .call_tool(&self.tool_name, retry_input)
                    .await
                {
                    Ok(result) => result,
                    Err(McpError::AuthRequired(req)) => {
                        return Err(ToolError::ExecutionFailed(format!(
                            "MCP auth challenge unresolved after retry: {}",
                            req.id
                        )));
                    }
                    Err(McpError::Invocation(err)) => {
                        self.handle_invocation_error(
                            err,
                            saved_input.as_ref().unwrap_or(&Value::Null),
                        )
                        .await?
                    }
                    Err(other) => return Err(tool_error_from_mcp(other)),
                }
            }
            Err(McpError::Invocation(err)) => {
                self.handle_invocation_error(err, saved_input.as_ref().unwrap_or(&Value::Null))
                    .await?
            }
            Err(other) => return Err(tool_error_from_mcp(other)),
        };

        let is_error = result.is_error.unwrap_or(false);
        Ok(ToolResult {
            result: ToolResultPart {
                call_id: request.call_id,
                output: call_tool_result_to_tool_output(result),
                is_error,
                metadata: MetadataMap::new(),
            },
            duration: None,
            metadata: MetadataMap::new(),
        })
    }
}

fn rmcp_server_capabilities_to_agentkit(
    capabilities: &rmcp_model::ServerCapabilities,
) -> McpServerCapabilities {
    McpServerCapabilities {
        tools: capabilities.tools.as_ref().map(|tools| ToolsCapability {
            list_changed: tools.list_changed,
        }),
        resources: capabilities
            .resources
            .as_ref()
            .map(|resources| ResourcesCapability {
                subscribe: resources.subscribe,
                list_changed: resources.list_changed,
            }),
        prompts: capabilities
            .prompts
            .as_ref()
            .map(|prompts| PromptsCapability {
                list_changed: prompts.list_changed,
            }),
        logging: capabilities.logging.as_ref().map(|_| LoggingCapability {}),
    }
}

fn tool_spec_from_tool(
    server_id: &McpServerId,
    tool: &McpTool,
    namespace: &McpToolNamespace,
) -> ToolSpec {
    ToolSpec {
        name: ToolName::new(namespace.apply(server_id, &tool.name)),
        description: tool
            .description
            .as_ref()
            .map(|d| d.to_string())
            .unwrap_or_else(|| tool.name.to_string()),
        input_schema: Value::Object((*tool.input_schema).clone()),
        output_schema: tool
            .output_schema
            .as_ref()
            .map(|schema| Value::Object((**schema).clone())),
        annotations: tool_annotations_from_rmcp(tool.annotations.as_ref()),
        metadata: MetadataMap::new(),
    }
}

fn tool_annotations_from_rmcp(annotations: Option<&McpToolAnnotations>) -> ToolAnnotations {
    let Some(annotations) = annotations else {
        return ToolAnnotations::default();
    };
    // rmcp expresses each hint as `Option<bool>` (advisory; absent means
    // unspecified). agentkit collapses absent → false. Tools that need to
    // distinguish "absent" from "false" should inspect the underlying
    // `McpTool::annotations` directly via the snapshot. MCP has no
    // `needs_approval` hint, so leave it unset and let the loop's permission
    // policy drive approval.
    ToolAnnotations {
        read_only_hint: annotations.read_only_hint.unwrap_or(false),
        destructive_hint: annotations.destructive_hint.unwrap_or(false),
        idempotent_hint: annotations.idempotent_hint.unwrap_or(false),
        needs_approval_hint: false,
        supports_streaming_hint: false,
    }
}

fn resource_descriptor_from_rmcp(resource: McpResource) -> ResourceDescriptor {
    ResourceDescriptor {
        id: ResourceId::new(resource.uri),
        name: resource.name,
        description: resource.description,
        mime_type: resource.mime_type,
        metadata: MetadataMap::new(),
    }
}

fn prompt_descriptor_from_rmcp(prompt: McpPrompt) -> PromptDescriptor {
    let arguments = prompt.arguments.unwrap_or_default();
    let mut required = Vec::new();
    let properties = arguments
        .into_iter()
        .map(|argument| {
            let mut schema = serde_json::Map::new();
            schema.insert("type".into(), Value::String("string".into()));
            if let Some(description) = argument.description {
                schema.insert("description".into(), Value::String(description));
            }
            if argument.required.unwrap_or(false) {
                required.push(Value::String(argument.name.clone()));
            }
            (argument.name, Value::Object(schema))
        })
        .collect::<serde_json::Map<String, Value>>();
    let mut input_schema = serde_json::Map::new();
    input_schema.insert("type".into(), Value::String("object".into()));
    input_schema.insert("properties".into(), Value::Object(properties));
    if !required.is_empty() {
        input_schema.insert("required".into(), Value::Array(required));
    }

    PromptDescriptor {
        id: PromptId::new(prompt.name.clone()),
        name: prompt.name,
        description: prompt.description,
        input_schema: Value::Object(input_schema),
        metadata: MetadataMap::new(),
    }
}

fn read_resource_result_to_capabilities(
    result: ReadResourceResult,
) -> Result<ResourceContents, McpError> {
    let content = result
        .contents
        .into_iter()
        .next()
        .ok_or_else(|| McpError::Protocol("resources/read returned no contents".into()))?;
    Ok(resource_contents_to_capabilities(content))
}

fn resource_contents_to_capabilities(content: McpResourceContents) -> ResourceContents {
    let mut metadata = MetadataMap::new();
    let data = match content {
        McpResourceContents::TextResourceContents {
            text, mime_type, ..
        } => {
            if let Some(mime) = mime_type {
                metadata.insert("mime_type".into(), Value::String(mime));
            }
            DataRef::InlineText(text)
        }
        McpResourceContents::BlobResourceContents {
            blob,
            mime_type,
            uri,
            ..
        } => {
            if let Some(mime) = mime_type {
                metadata.insert("mime_type".into(), Value::String(mime));
            }
            metadata.insert("uri".into(), Value::String(uri));
            // rmcp delivers blobs as base64-encoded text on the wire.
            DataRef::InlineText(blob)
        }
        // Preserve future RMCP resource variants rather than rejecting them.
        other => DataRef::InlineText(serde_json::to_string(&other).unwrap_or_default()),
    };
    ResourceContents { data, metadata }
}

fn get_prompt_result_to_capabilities(result: GetPromptResult) -> PromptContents {
    let items = result
        .messages
        .into_iter()
        .map(prompt_message_to_item)
        .collect();
    let mut metadata = MetadataMap::new();
    if let Some(description) = result.description {
        metadata.insert("description".into(), Value::String(description));
    }
    PromptContents { items, metadata }
}

fn prompt_message_to_item(message: PromptMessage) -> Item {
    let kind = match message.role {
        PromptMessageRole::Assistant => ItemKind::Assistant,
        PromptMessageRole::User => ItemKind::User,
    };
    Item {
        id: None,
        kind,
        parts: vec![prompt_message_content_to_part(message.content)],
        metadata: MetadataMap::new(),
        usage: None,
        finish_reason: None,
        created_at: None,
    }
}

fn prompt_message_content_to_part(content: PromptMessageContent) -> Part {
    content_to_part(content)
}

fn agentkit_part_from_resource(resource: ResourceContents) -> Part {
    let mime = resource
        .metadata
        .get("mime_type")
        .and_then(Value::as_str)
        .unwrap_or("text/plain")
        .to_string();
    Part::Media(MediaPart::new(Modality::Binary, mime, resource.data))
}

fn call_tool_result_to_tool_output(result: CallToolResult) -> ToolOutput {
    if let Some(structured) = result.structured_content {
        return ToolOutput::Structured(structured);
    }
    let parts = call_tool_content_to_parts(result.content);
    if parts.iter().all(|part| matches!(part, Part::Text(_))) {
        match parts.len() {
            0 => ToolOutput::Text(String::new()),
            1 => match parts.into_iter().next().expect("length checked above") {
                Part::Text(text) => ToolOutput::Text(text.text),
                _ => unreachable!("all parts verified as text"),
            },
            count => {
                let total_len = parts
                    .iter()
                    .map(|part| match part {
                        Part::Text(text) => text.text.len(),
                        _ => 0,
                    })
                    .sum::<usize>()
                    .saturating_add(count - 1);
                let mut combined = String::with_capacity(total_len);
                for (index, part) in parts.into_iter().enumerate() {
                    if index > 0 {
                        combined.push('\n');
                    }
                    if let Part::Text(text) = part {
                        combined.push_str(&text.text);
                    }
                }
                ToolOutput::Text(combined)
            }
        }
    } else {
        ToolOutput::Parts(parts)
    }
}

fn call_tool_content_to_parts(contents: Vec<Content>) -> Vec<Part> {
    contents.into_iter().map(content_to_part).collect()
}

fn content_to_part(content: Content) -> Part {
    match content {
        RawContent::Text(text) => Part::Text(TextPart::new(text.text)),
        RawContent::Image(image) => Part::Media(MediaPart::new(
            Modality::Image,
            image.mime_type,
            DataRef::InlineText(image.data),
        )),
        RawContent::Audio(audio) => Part::Media(MediaPart::new(
            Modality::Audio,
            audio.mime_type,
            DataRef::InlineText(audio.data),
        )),
        RawContent::Resource(embedded) => {
            agentkit_part_from_resource(resource_contents_to_capabilities(embedded.resource))
        }
        RawContent::ResourceLink(link) => Part::Text(TextPart::new(link.uri)),
        other => Part::Text(TextPart::new(
            serde_json::to_string(&other).unwrap_or_default(),
        )),
    }
}

fn value_to_json_object(value: Value, context: &str) -> Result<rmcp_model::JsonObject, McpError> {
    match value {
        Value::Object(object) => Ok(object),
        Value::Null => Ok(serde_json::Map::new()),
        other => Err(McpError::Protocol(format!(
            "{context} must be a JSON object, got {other}"
        ))),
    }
}

fn bearer_token_from_metadata(metadata: &MetadataMap) -> Option<String> {
    ["bearer_token", "access_token", "token", "api_key"]
        .into_iter()
        .find_map(|key| metadata.get(key).and_then(Value::as_str).map(str::to_owned))
}

fn stdio_send_error(error: &DynamicTransportError) -> Option<McpError> {
    if error.transport_type_id != std::any::TypeId::of::<stdio::StdioTransport>() {
        return None;
    }
    let io_error = error.error.downcast_ref::<std::io::Error>()?;
    let oversize = StdioLineTooLong::from_io_error(io_error)?;
    Some(McpError::Io(oversize.into_io_error()))
}

fn stdio_initialize_error(
    error: &ClientInitializeError,
    line_limit: &stdio::StdioLineLimit,
) -> Option<McpError> {
    match error {
        ClientInitializeError::ConnectionClosed(_) => line_limit.error(),
        ClientInitializeError::TransportError { error, .. } => stdio_send_error(error),
        ClientInitializeError::LegacyFallbackFailed { fallback, .. } => {
            stdio_initialize_error(fallback, line_limit)
        }
        _ => None,
    }
}

fn rmcp_initialize_error(config: &McpServerConfig, error: ClientInitializeError) -> McpError {
    if let Some(signal) = match &error {
        ClientInitializeError::TransportError { error: dyn_err, .. } => {
            transport_auth_signal(dyn_err)
        }
        _ => None,
    } {
        return McpError::AuthRequired(Box::new(auth_request_from_signal(
            &config.id,
            McpMethod::Initialize,
            signal,
            &error.to_string(),
        )));
    }
    McpError::Transport(error.to_string())
}

fn rmcp_service_error(error: ServiceError) -> McpError {
    service_error_to_mcp_error(error)
}

fn rmcp_operation_error(
    server_id: &McpServerId,
    method: McpMethod,
    error: ServiceError,
) -> McpError {
    operation_error(server_id, method.method_name(), error, || {
        method.into_auth_operation(server_id)
    })
}

fn operation_error(
    server_id: &McpServerId,
    method_name: &str,
    error: ServiceError,
    operation: impl FnOnce() -> AuthOperation,
) -> McpError {
    if let Some(signal) = service_auth_signal(&error) {
        return McpError::AuthRequired(Box::new(build_auth_request(
            server_id,
            method_name,
            operation(),
            signal,
            &error.to_string(),
        )));
    }
    service_error_to_mcp_error(error)
}

fn service_error_to_mcp_error(error: ServiceError) -> McpError {
    if let ServiceError::TransportSend(send_error) = &error
        && let Some(oversize) = stdio_send_error(send_error)
    {
        return oversize;
    }
    match error {
        ServiceError::McpError(data) => {
            McpError::Invocation(McpInvocationError::from_error_data(data))
        }
        other => McpError::Transport(other.to_string()),
    }
}

#[derive(Debug)]
enum AuthSignal {
    Required {
        www_authenticate: Option<String>,
    },
    InsufficientScope {
        www_authenticate: Option<String>,
        required_scope: Option<String>,
    },
}

fn service_auth_signal(error: &ServiceError) -> Option<AuthSignal> {
    match error {
        ServiceError::TransportSend(dyn_err) => transport_auth_signal(dyn_err),
        _ => None,
    }
}

fn transport_auth_signal(error: &DynamicTransportError) -> Option<AuthSignal> {
    let inner = error
        .error
        .downcast_ref::<StreamableHttpError<reqwest::Error>>()?;
    match inner {
        StreamableHttpError::AuthRequired(AuthRequiredError {
            www_authenticate_header,
            ..
        }) => Some(AuthSignal::Required {
            www_authenticate: Some(www_authenticate_header.clone()),
        }),
        StreamableHttpError::InsufficientScope(InsufficientScopeError {
            www_authenticate_header,
            required_scope,
            ..
        }) => Some(AuthSignal::InsufficientScope {
            www_authenticate: Some(www_authenticate_header.clone()),
            required_scope: required_scope.clone(),
        }),
        _ => None,
    }
}

fn auth_request_from_signal(
    server_id: &McpServerId,
    method: McpMethod,
    signal: AuthSignal,
    message: &str,
) -> AuthRequest {
    build_auth_request(
        server_id,
        method.method_name(),
        method.into_auth_operation(server_id),
        signal,
        message,
    )
}

fn build_auth_request(
    server_id: &McpServerId,
    method_name: &str,
    operation: AuthOperation,
    signal: AuthSignal,
    message: &str,
) -> AuthRequest {
    let mut challenge = MetadataMap::new();
    challenge.insert("server_id".into(), Value::String(server_id.to_string()));
    challenge.insert("method".into(), Value::String(method_name.into()));
    challenge.insert("message".into(), Value::String(message.into()));
    challenge.insert("flow_kind".into(), Value::String("http_bearer".into()));
    match signal {
        AuthSignal::Required { www_authenticate } => {
            if let Some(header) = www_authenticate {
                challenge.insert("www_authenticate".into(), Value::String(header));
            }
        }
        AuthSignal::InsufficientScope {
            www_authenticate,
            required_scope,
        } => {
            challenge.insert("insufficient_scope".into(), Value::Bool(true));
            if let Some(header) = www_authenticate {
                challenge.insert("www_authenticate".into(), Value::String(header));
            }
            if let Some(scope) = required_scope {
                challenge.insert("required_scope".into(), Value::String(scope));
            }
        }
    }
    AuthRequest {
        id: format!("mcp:{}:{}", server_id, method_name),
        provider: format!("mcp.{}", server_id),
        operation,
        challenge,
    }
}

/// Typed dispatch for MCP requests that may surface auth or invocation
/// errors. Each peer call constructs the matching variant;
/// [`auth_request_from_signal`] converts to a public [`AuthOperation`]
/// (typed for the four common cases, [`AuthOperation::McpOther`] for the
/// long tail). The same value is also exposed to [`McpErrorResponder`]
/// implementations via [`McpErrorContext::method`].
#[derive(Debug, Clone)]
pub enum McpMethod {
    /// `initialize` — the MCP handshake.
    Initialize,
    /// `tools/call`.
    ToolsCall {
        /// The raw MCP tool name (no agentkit namespacing).
        name: String,
        /// The arguments object as sent to the server.
        arguments: Value,
    },
    /// `resources/read`.
    ResourcesRead {
        /// Resource URI being read.
        uri: String,
    },
    /// `resources/subscribe`.
    ResourcesSubscribe {
        /// Resource URI being subscribed to.
        uri: String,
    },
    /// `resources/unsubscribe`.
    ResourcesUnsubscribe {
        /// Resource URI being unsubscribed from.
        uri: String,
    },
    /// `prompts/get`.
    PromptsGet {
        /// The raw MCP prompt name.
        name: String,
        /// Arguments forwarded to the prompt.
        arguments: Value,
    },
    /// `logging/setLevel`.
    LoggingSetLevel {
        /// Negotiated minimum log severity, formatted for diagnostics.
        level: String,
    },
}

impl McpMethod {
    /// Returns the JSON-RPC method name (e.g. `"tools/call"`).
    pub fn method_name(&self) -> &'static str {
        match self {
            Self::Initialize => "initialize",
            Self::ToolsCall { .. } => "tools/call",
            Self::ResourcesRead { .. } => "resources/read",
            Self::ResourcesSubscribe { .. } => "resources/subscribe",
            Self::ResourcesUnsubscribe { .. } => "resources/unsubscribe",
            Self::PromptsGet { .. } => "prompts/get",
            Self::LoggingSetLevel { .. } => "logging/setLevel",
        }
    }

    fn into_auth_operation(self, server_id: &McpServerId) -> AuthOperation {
        let server = server_id.to_string();
        match self {
            Self::Initialize => AuthOperation::McpConnect {
                server_id: server,
                metadata: MetadataMap::new(),
            },
            Self::ToolsCall { name, arguments } => AuthOperation::McpToolCall {
                server_id: server,
                tool_name: name,
                input: arguments,
                metadata: MetadataMap::new(),
            },
            Self::ResourcesRead { uri } => AuthOperation::McpResourceRead {
                server_id: server,
                resource_id: uri,
                metadata: MetadataMap::new(),
            },
            Self::PromptsGet { name, arguments } => AuthOperation::McpPromptGet {
                server_id: server,
                prompt_id: name,
                args: arguments,
                metadata: MetadataMap::new(),
            },
            other @ (Self::ResourcesSubscribe { .. }
            | Self::ResourcesUnsubscribe { .. }
            | Self::LoggingSetLevel { .. }) => {
                let method = other.method_name().to_string();
                AuthOperation::McpOther {
                    server_id: server,
                    method,
                    params: other.into_params_json(),
                    metadata: MetadataMap::new(),
                }
            }
        }
    }

    fn into_params_json(self) -> Value {
        match self {
            Self::Initialize => json!({}),
            Self::ToolsCall { name, arguments } => json!({ "name": name, "arguments": arguments }),
            Self::ResourcesRead { uri } => json!({ "uri": uri }),
            Self::ResourcesSubscribe { uri } => json!({ "uri": uri }),
            Self::ResourcesUnsubscribe { uri } => json!({ "uri": uri }),
            Self::PromptsGet { name, arguments } => {
                json!({ "name": name, "arguments": arguments })
            }
            Self::LoggingSetLevel { level } => json!({ "level": level }),
        }
    }
}

/// A stdio peer exhausted its configured stdout line budget before a newline.
///
/// Returned in [`McpError::Io`] with [`std::io::ErrorKind::InvalidData`].
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
#[error("stdio line exceeded the {limit}-byte limit")]
pub struct StdioLineTooLong {
    /// Configured limit in bytes, including the newline delimiter.
    pub limit: usize,
}

impl StdioLineTooLong {
    fn from_io_error(error: &std::io::Error) -> Option<&Self> {
        error.get_ref()?.downcast_ref()
    }

    fn into_io_error(self) -> std::io::Error {
        std::io::Error::new(std::io::ErrorKind::InvalidData, self)
    }
}

/// Errors produced by MCP transport, protocol, and lifecycle operations.
#[derive(Debug, Error)]
pub enum McpError {
    /// An underlying I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// A JSON serialization or deserialization error.
    #[error("serialization error: {0}")]
    Serialize(#[from] serde_json::Error),
    /// A transport-level error.
    #[error("transport error: {0}")]
    Transport(String),
    /// An operation exceeded its configured timeout.
    #[error("{operation} timed out after {duration:?}")]
    Timeout {
        /// Operation that timed out.
        operation: &'static str,
        /// Configured timeout duration.
        duration: Duration,
    },
    /// An MCP protocol violation.
    #[error("protocol error: {0}")]
    Protocol(String),
    /// The server requires authentication before the operation can proceed.
    #[error("MCP auth required: {0:?}")]
    AuthRequired(Box<AuthRequest>),
    /// An error occurred while resolving or replaying authentication.
    #[error("auth resolution error: {0}")]
    AuthResolution(String),
    /// The MCP server returned a JSON-RPC error for the invoked method.
    #[error("invocation error: {0}")]
    Invocation(McpInvocationError),
    /// The referenced server ID is not registered in the [`McpServerManager`].
    #[error("unknown MCP server: {0}")]
    UnknownServer(String),
}

impl McpError {
    /// Returns the stdout line limit violation, if it caused this error.
    pub fn stdio_line_too_long(&self) -> Option<&StdioLineTooLong> {
        match self {
            Self::Io(error) => StdioLineTooLong::from_io_error(error),
            _ => None,
        }
    }
}

impl From<&str> for McpServerId {
    fn from(value: &str) -> Self {
        Self::new(value)
    }
}

impl From<String> for McpServerId {
    fn from(value: String) -> Self {
        Self::new(value)
    }
}

#[cfg(test)]
mod error_mapping_tests {
    use super::*;

    #[test]
    fn transport_class_errors_map_to_unavailable() {
        for error in [
            McpError::Transport("connection reset".into()),
            McpError::Timeout {
                operation: "tools/call",
                duration: Duration::from_secs(5),
            },
            McpError::Io(std::io::Error::other("broken pipe")),
        ] {
            assert!(
                matches!(tool_error_from_mcp(error), ToolError::Unavailable(_)),
                "transport-class errors must surface as Unavailable"
            );
        }
    }

    #[test]
    fn non_transport_errors_stay_execution_failed() {
        for error in [
            McpError::Protocol("bad frame".into()),
            McpError::Invocation(McpInvocationError::InternalError {
                message: "server exploded".into(),
                data: None,
            }),
        ] {
            assert!(matches!(
                tool_error_from_mcp(error),
                ToolError::ExecutionFailed(_)
            ));
        }
    }

    #[test]
    fn request_side_invocation_errors_map_to_invalid_input() {
        for error in [
            McpInvocationError::InvalidParams {
                message: "missing field `id`".into(),
                data: None,
            },
            McpInvocationError::InvalidRequest {
                message: "not a request".into(),
                data: None,
            },
            McpInvocationError::ParseError {
                message: "bad json".into(),
                data: None,
            },
        ] {
            assert!(matches!(
                tool_error_from_invocation(error),
                ToolError::InvalidInput(_)
            ));
        }
    }

    #[test]
    fn server_side_invocation_errors_stay_execution_failed() {
        for error in [
            McpInvocationError::InternalError {
                message: "boom".into(),
                data: None,
            },
            McpInvocationError::MethodNotFound {
                message: "tools/call".into(),
                data: None,
            },
            McpInvocationError::Other {
                code: -32099,
                message: "custom".into(),
                data: None,
            },
        ] {
            assert!(matches!(
                tool_error_from_invocation(error),
                ToolError::ExecutionFailed(_)
            ));
        }
    }

    #[test]
    fn call_tool_result_to_tool_output_handles_empty_single_and_multi_text() {
        assert_eq!(
            call_tool_result_to_tool_output(CallToolResult::success(vec![])),
            ToolOutput::Text(String::new())
        );
        assert_eq!(
            call_tool_result_to_tool_output(CallToolResult::success(vec![Content::text("hello")])),
            ToolOutput::Text("hello".to_string())
        );
        assert_eq!(
            call_tool_result_to_tool_output(CallToolResult::success(vec![
                Content::text("a"),
                Content::text("b"),
                Content::text("c"),
            ])),
            ToolOutput::Text("a\nb\nc".to_string())
        );
    }

    #[test]
    fn namespace_unapply_matches_default_prefix_without_false_positives() {
        let ns = McpToolNamespace::Default;
        let server_id = McpServerId::new("fs");
        assert_eq!(ns.unapply(&server_id, "mcp_fs_read"), Some("read".into()));
        assert_eq!(ns.unapply(&server_id, "mcp_fs_"), Some(String::new()));
        assert_eq!(ns.unapply(&server_id, "mcp_fs2_read"), None);
        assert_eq!(ns.unapply(&server_id, "other_fs_read"), None);
    }
}
