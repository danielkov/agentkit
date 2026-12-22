use std::borrow::Cow;
use std::sync::OnceLock;

use agentkit_core::{Item, ItemKind, Modality, Part, PartKind};
use agentkit_loop::{
    LoopError, PromptCacheBreakpoint, PromptCacheMode, PromptCacheRequest, PromptCacheRetention,
    PromptCacheStrategy, TurnRequest,
};
use agentkit_tools_core::ToolSpec;
use serde::Serialize;
use serde_json::{Map, Value};
use thiserror::Error;

use crate::config::{AnthropicConfig, AnthropicMcpServer, ThinkingConfig};
use crate::media::{file_to_content, media_to_content};

/// Internal error produced while building a request body.
#[derive(Debug, Error)]
pub(crate) enum BuildError {
    #[error("unsupported content part {part_kind:?} on role {role:?}")]
    UnsupportedPart { role: ItemKind, part_kind: PartKind },
    #[error("unsupported modality: {0:?}")]
    UnsupportedModality(Modality),
    #[error("unsupported data reference: {0}")]
    UnsupportedDataRef(String),
    #[error("serialization error: {0}")]
    Serialize(#[from] serde_json::Error),
    #[error("tool name {0:?} does not match ^[a-zA-Z0-9_-]{{1,64}}$")]
    InvalidToolName(String),
    #[error(
        "max_tokens ({max_tokens}) must be strictly greater than thinking.budget_tokens \
         ({budget_tokens}); raise max_tokens or lower the thinking budget"
    )]
    InvalidThinkingBudget { max_tokens: u32, budget_tokens: u32 },
    #[error("{0}")]
    CacheViolation(String),
}

impl From<BuildError> for LoopError {
    fn from(error: BuildError) -> Self {
        LoopError::Provider(error.to_string())
    }
}

/// Max `cache_control` breakpoints Anthropic accepts per request.
const MAX_CACHE_BREAKPOINTS: usize = 4;

/// Returns `true` when `serde_json::Map` preserves insertion order
/// (`serde_json/preserve_order` feature active) rather than sorting keys.
fn map_preserves_insertion_order() -> bool {
    static PRESERVES: OnceLock<bool> = OnceLock::new();
    *PRESERVES.get_or_init(|| {
        let mut map = Map::new();
        map.insert("b".into(), Value::Null);
        map.insert("a".into(), Value::Null);
        map.keys().next().map(String::as_str) == Some("b")
    })
}

#[derive(Clone, Copy)]
struct CacheControl {
    ttl: Option<&'static str>,
    kind: &'static str,
}

impl CacheControl {
    fn ephemeral(ttl: Option<&'static str>) -> Self {
        Self {
            ttl,
            kind: "ephemeral",
        }
    }
}

impl Serialize for CacheControl {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let len = 1 + usize::from(self.ttl.is_some());
        let mut map = serializer.serialize_map(Some(len))?;
        if map_preserves_insertion_order() {
            map.serialize_entry("type", self.kind)?;
            if let Some(ttl) = self.ttl {
                map.serialize_entry("ttl", ttl)?;
            }
        } else {
            if let Some(ttl) = self.ttl {
                map.serialize_entry("ttl", ttl)?;
            }
            map.serialize_entry("type", self.kind)?;
        }
        map.end()
    }
}

#[derive(Serialize)]
#[serde(untagged)]
enum ToolResultContent<'a> {
    Text(&'a str),
    Blocks(Vec<AnthropicBlock<'a>>),
}

// Serialized field order mirrors the active serde_json::Map ordering (sorted
// BTreeMap vs preserve_order IndexMap) so prompt-cache prefix hashes stay
// byte-for-byte identical to the legacy serde_json::Value encoder.
enum AnthropicBlock<'a> {
    Text {
        cache_control: Option<CacheControl>,
        text: Cow<'a, str>,
        kind: &'static str,
    },
    Thinking {
        cache_control: Option<CacheControl>,
        signature: &'a str,
        thinking: &'a str,
        kind: &'static str,
    },
    RedactedThinking {
        cache_control: Option<CacheControl>,
        data: &'a str,
        kind: &'static str,
    },
    ToolUse {
        cache_control: Option<CacheControl>,
        id: &'a str,
        input: &'a Value,
        name: &'a str,
        kind: &'static str,
    },
    ToolResult {
        cache_control: Option<CacheControl>,
        content: ToolResultContent<'a>,
        is_error: bool,
        tool_use_id: &'a str,
        kind: &'static str,
    },
    Raw(Value),
}

impl Serialize for AnthropicBlock<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let preserve = map_preserves_insertion_order();
        match self {
            Self::Text {
                cache_control,
                text,
                kind,
            } => {
                let mut map =
                    serializer.serialize_map(Some(2 + usize::from(cache_control.is_some())))?;
                if preserve {
                    map.serialize_entry("type", kind)?;
                    map.serialize_entry("text", text)?;
                    if let Some(cc) = cache_control {
                        map.serialize_entry("cache_control", cc)?;
                    }
                } else {
                    if let Some(cc) = cache_control {
                        map.serialize_entry("cache_control", cc)?;
                    }
                    map.serialize_entry("text", text)?;
                    map.serialize_entry("type", kind)?;
                }
                map.end()
            }
            Self::Thinking {
                cache_control,
                signature,
                thinking,
                kind,
            } => {
                let mut map =
                    serializer.serialize_map(Some(3 + usize::from(cache_control.is_some())))?;
                if preserve {
                    map.serialize_entry("type", kind)?;
                    map.serialize_entry("thinking", thinking)?;
                    map.serialize_entry("signature", signature)?;
                    if let Some(cc) = cache_control {
                        map.serialize_entry("cache_control", cc)?;
                    }
                } else {
                    if let Some(cc) = cache_control {
                        map.serialize_entry("cache_control", cc)?;
                    }
                    map.serialize_entry("signature", signature)?;
                    map.serialize_entry("thinking", thinking)?;
                    map.serialize_entry("type", kind)?;
                }
                map.end()
            }
            Self::RedactedThinking {
                cache_control,
                data,
                kind,
            } => {
                let mut map =
                    serializer.serialize_map(Some(2 + usize::from(cache_control.is_some())))?;
                if preserve {
                    map.serialize_entry("type", kind)?;
                    map.serialize_entry("data", data)?;
                    if let Some(cc) = cache_control {
                        map.serialize_entry("cache_control", cc)?;
                    }
                } else {
                    if let Some(cc) = cache_control {
                        map.serialize_entry("cache_control", cc)?;
                    }
                    map.serialize_entry("data", data)?;
                    map.serialize_entry("type", kind)?;
                }
                map.end()
            }
            Self::ToolUse {
                cache_control,
                id,
                input,
                name,
                kind,
            } => {
                let mut map =
                    serializer.serialize_map(Some(4 + usize::from(cache_control.is_some())))?;
                if preserve {
                    map.serialize_entry("type", kind)?;
                    map.serialize_entry("id", id)?;
                    map.serialize_entry("name", name)?;
                    map.serialize_entry("input", input)?;
                    if let Some(cc) = cache_control {
                        map.serialize_entry("cache_control", cc)?;
                    }
                } else {
                    if let Some(cc) = cache_control {
                        map.serialize_entry("cache_control", cc)?;
                    }
                    map.serialize_entry("id", id)?;
                    map.serialize_entry("input", input)?;
                    map.serialize_entry("name", name)?;
                    map.serialize_entry("type", kind)?;
                }
                map.end()
            }
            Self::ToolResult {
                cache_control,
                content,
                is_error,
                tool_use_id,
                kind,
            } => {
                let mut map = serializer.serialize_map(Some(
                    3 + usize::from(*is_error) + usize::from(cache_control.is_some()),
                ))?;
                if preserve {
                    map.serialize_entry("type", kind)?;
                    map.serialize_entry("tool_use_id", tool_use_id)?;
                    map.serialize_entry("content", content)?;
                    if *is_error {
                        map.serialize_entry("is_error", is_error)?;
                    }
                    if let Some(cc) = cache_control {
                        map.serialize_entry("cache_control", cc)?;
                    }
                } else {
                    if let Some(cc) = cache_control {
                        map.serialize_entry("cache_control", cc)?;
                    }
                    map.serialize_entry("content", content)?;
                    if *is_error {
                        map.serialize_entry("is_error", is_error)?;
                    }
                    map.serialize_entry("tool_use_id", tool_use_id)?;
                    map.serialize_entry("type", kind)?;
                }
                map.end()
            }
            Self::Raw(value) => value.serialize(serializer),
        }
    }
}

impl<'a> AnthropicBlock<'a> {
    fn text(text: impl Into<Cow<'a, str>>) -> Self {
        Self::Text {
            kind: "text",
            text: text.into(),
            cache_control: None,
        }
    }

    fn attach_cache_control(&mut self, ttl: Option<&'static str>) {
        let cc = CacheControl::ephemeral(ttl);
        match self {
            Self::Text { cache_control, .. }
            | Self::Thinking { cache_control, .. }
            | Self::RedactedThinking { cache_control, .. }
            | Self::ToolUse { cache_control, .. }
            | Self::ToolResult { cache_control, .. } => *cache_control = Some(cc),
            Self::Raw(value) => attach_cache_control_value(value, ttl),
        }
    }
}

enum AnthropicTool<'a> {
    Function {
        cache_control: Option<CacheControl>,
        description: &'a str,
        input_schema: &'a Value,
        name: &'a str,
    },
    Server(Value),
}

impl Serialize for AnthropicTool<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        match self {
            Self::Function {
                cache_control,
                description,
                input_schema,
                name,
            } => {
                let mut map =
                    serializer.serialize_map(Some(3 + usize::from(cache_control.is_some())))?;
                if map_preserves_insertion_order() {
                    map.serialize_entry("name", name)?;
                    map.serialize_entry("description", description)?;
                    map.serialize_entry("input_schema", input_schema)?;
                    if let Some(cc) = cache_control {
                        map.serialize_entry("cache_control", cc)?;
                    }
                } else {
                    if let Some(cc) = cache_control {
                        map.serialize_entry("cache_control", cc)?;
                    }
                    map.serialize_entry("description", description)?;
                    map.serialize_entry("input_schema", input_schema)?;
                    map.serialize_entry("name", name)?;
                }
                map.end()
            }
            Self::Server(value) => value.serialize(serializer),
        }
    }
}

impl AnthropicTool<'_> {
    fn attach_cache_control(&mut self, ttl: Option<&'static str>) {
        let cc = CacheControl::ephemeral(ttl);
        match self {
            Self::Function { cache_control, .. } => *cache_control = Some(cc),
            Self::Server(value) => attach_cache_control_value(value, ttl),
        }
    }
}

#[derive(Serialize)]
struct RequestMetadata<'a> {
    user_id: &'a str,
}

struct OutputConfigWire {
    effort: Option<&'static str>,
    format: Option<Value>,
}

impl Serialize for OutputConfigWire {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let len = usize::from(self.effort.is_some()) + usize::from(self.format.is_some());
        let mut map = serializer.serialize_map(Some(len))?;
        if map_preserves_insertion_order() {
            if let Some(format) = &self.format {
                map.serialize_entry("format", format)?;
            }
            if let Some(effort) = self.effort {
                map.serialize_entry("effort", effort)?;
            }
        } else {
            if let Some(effort) = self.effort {
                map.serialize_entry("effort", effort)?;
            }
            if let Some(format) = &self.format {
                map.serialize_entry("format", format)?;
            }
        }
        map.end()
    }
}

struct McpServersSlice<'a>(&'a [AnthropicMcpServer]);

impl Serialize for McpServersSlice<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for server in self.0 {
            seq.serialize_element(&server.0)?;
        }
        seq.end()
    }
}

struct AnthropicWireRequest<'a> {
    container: Option<&'a str>,
    max_tokens: u32,
    mcp_servers: Option<McpServersSlice<'a>>,
    messages: Vec<Message<'a>>,
    metadata: Option<RequestMetadata<'a>>,
    model: &'a str,
    output_config: Option<OutputConfigWire>,
    service_tier: Option<&'static str>,
    stop_sequences: Option<&'a [String]>,
    stream: bool,
    system: Vec<AnthropicBlock<'a>>,
    temperature: Option<Value>,
    thinking: Option<Value>,
    tool_choice: Option<Value>,
    tools: Vec<AnthropicTool<'a>>,
    top_k: Option<u32>,
    top_p: Option<Value>,
}

impl Serialize for AnthropicWireRequest<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(None)?;
        if map_preserves_insertion_order() {
            map.serialize_entry("model", self.model)?;
            map.serialize_entry("max_tokens", &self.max_tokens)?;
            if !self.system.is_empty() {
                map.serialize_entry("system", &self.system)?;
            }
            map.serialize_entry("messages", &self.messages)?;
            if !self.tools.is_empty() {
                map.serialize_entry("tools", &self.tools)?;
            }
            if let Some(tool_choice) = &self.tool_choice {
                map.serialize_entry("tool_choice", tool_choice)?;
            }
            if let Some(temperature) = &self.temperature {
                map.serialize_entry("temperature", temperature)?;
            }
            if let Some(top_p) = &self.top_p {
                map.serialize_entry("top_p", top_p)?;
            }
            if let Some(top_k) = self.top_k {
                map.serialize_entry("top_k", &top_k)?;
            }
            if let Some(stop_sequences) = self.stop_sequences {
                map.serialize_entry("stop_sequences", stop_sequences)?;
            }
            if let Some(thinking) = &self.thinking {
                map.serialize_entry("thinking", thinking)?;
            }
            if let Some(service_tier) = self.service_tier {
                map.serialize_entry("service_tier", service_tier)?;
            }
            if let Some(metadata) = &self.metadata {
                map.serialize_entry("metadata", metadata)?;
            }
            if let Some(container) = self.container {
                map.serialize_entry("container", container)?;
            }
            if let Some(output_config) = &self.output_config {
                map.serialize_entry("output_config", output_config)?;
            }
            if let Some(mcp_servers) = &self.mcp_servers {
                map.serialize_entry("mcp_servers", mcp_servers)?;
            }
            map.serialize_entry("stream", &self.stream)?;
        } else {
            if let Some(container) = self.container {
                map.serialize_entry("container", container)?;
            }
            map.serialize_entry("max_tokens", &self.max_tokens)?;
            if let Some(mcp_servers) = &self.mcp_servers {
                map.serialize_entry("mcp_servers", mcp_servers)?;
            }
            map.serialize_entry("messages", &self.messages)?;
            if let Some(metadata) = &self.metadata {
                map.serialize_entry("metadata", metadata)?;
            }
            map.serialize_entry("model", self.model)?;
            if let Some(output_config) = &self.output_config {
                map.serialize_entry("output_config", output_config)?;
            }
            if let Some(service_tier) = self.service_tier {
                map.serialize_entry("service_tier", service_tier)?;
            }
            if let Some(stop_sequences) = self.stop_sequences {
                map.serialize_entry("stop_sequences", stop_sequences)?;
            }
            map.serialize_entry("stream", &self.stream)?;
            if !self.system.is_empty() {
                map.serialize_entry("system", &self.system)?;
            }
            if let Some(temperature) = &self.temperature {
                map.serialize_entry("temperature", temperature)?;
            }
            if let Some(thinking) = &self.thinking {
                map.serialize_entry("thinking", thinking)?;
            }
            if let Some(tool_choice) = &self.tool_choice {
                map.serialize_entry("tool_choice", tool_choice)?;
            }
            if !self.tools.is_empty() {
                map.serialize_entry("tools", &self.tools)?;
            }
            if let Some(top_k) = self.top_k {
                map.serialize_entry("top_k", &top_k)?;
            }
            if let Some(top_p) = &self.top_p {
                map.serialize_entry("top_p", top_p)?;
            }
        }
        map.end()
    }
}

fn build_wire_request<'a>(
    config: &'a AnthropicConfig,
    request: &'a TurnRequest,
) -> Result<AnthropicWireRequest<'a>, BuildError> {
    validate_thinking_budget(config)?;

    // Split the transcript up front into system blocks + interleaved messages.
    let mut system_blocks: Vec<AnthropicBlock<'a>> = Vec::new();
    let mut messages: Vec<Message<'a>> = Vec::new();

    for item in &request.transcript {
        match item.kind {
            ItemKind::System | ItemKind::Developer | ItemKind::Context => {
                extend_system_blocks(&mut system_blocks, item)?;
            }
            ItemKind::User => {
                let content = build_user_content(&item.parts)?;
                append_user_message(&mut messages, content);
            }
            ItemKind::Assistant => {
                let content = build_assistant_content(&item.parts)?;
                // Anthropic rejects assistant messages with an empty
                // content array (`messages.X.content: minimum 1 item`).
                // Skip when every part filtered out (blank text, summary-
                // less reasoning, etc.) rather than emitting `[]`.
                if !content.is_empty() {
                    messages.push(Message::Assistant { content });
                }
            }
            ItemKind::Tool => {
                let blocks = build_tool_result_blocks(&item.parts)?;
                append_user_message(&mut messages, blocks);
            }
            ItemKind::Notification => {
                // Out-of-band signal: emit as a user-role message with
                // the content wrapped in <system-reminder> so the model
                // reads it as a notification, not a user turn. Crucially
                // this stays in the messages stream — DO NOT hoist into
                // system_blocks — so its temporal position is preserved.
                let block = build_notification_block(&item.parts)?;
                append_user_message(&mut messages, vec![block]);
            }
        }
    }

    // Synthesize tools
    let mut tools: Vec<AnthropicTool<'a>> =
        Vec::with_capacity(request.available_tools.len() + config.server_tools.len());
    for spec in request.available_tools.iter() {
        tools.push(build_tool_spec(spec)?);
    }
    for server_tool in &config.server_tools {
        tools.push(AnthropicTool::Server(server_tool.to_tool_json()));
    }

    // Apply prompt caching (may mutate tools/system/messages)
    apply_prompt_cache(&mut system_blocks, &mut messages, &mut tools, request)?;

    let output_config = match (&config.output_format, config.output_effort) {
        (Some(format), effort) => Some(OutputConfigWire {
            format: Some(format.to_json()),
            effort: effort.map(|e| e.as_str()),
        }),
        (None, Some(effort)) => Some(OutputConfigWire {
            format: None,
            effort: Some(effort.as_str()),
        }),
        (None, None) => None,
    };

    Ok(AnthropicWireRequest {
        model: config.model.as_str(),
        max_tokens: config.max_tokens,
        system: system_blocks,
        messages,
        tools,
        tool_choice: config
            .tool_choice
            .as_ref()
            .map(|c| c.to_json(config.disable_parallel_tool_use)),
        temperature: config.temperature.map(|t| json_number(t as f64)),
        top_p: config.top_p.map(|p| json_number(p as f64)),
        top_k: config.top_k,
        stop_sequences: config.stop_sequences.as_deref(),
        thinking: config.thinking.as_ref().map(|t| t.to_json()),
        service_tier: config.service_tier.map(|t| t.as_str()),
        metadata: config
            .metadata_user_id
            .as_deref()
            .map(|user_id| RequestMetadata { user_id }),
        container: config.container.as_deref(),
        output_config,
        mcp_servers: (!config.mcp_servers.is_empty())
            .then_some(McpServersSlice(&config.mcp_servers)),
        stream: config.streaming,
    })
}

/// Encodes the Messages API request body directly to JSON bytes without
/// materializing an intermediate `serde_json::Value` tree.
pub(crate) fn encode_request_bytes(
    config: &AnthropicConfig,
    request: &TurnRequest,
) -> Result<Vec<u8>, BuildError> {
    let wire = build_wire_request(config, request)?;
    Ok(serde_json::to_vec(&wire)?)
}

/// Builds the Messages API request body as a `Value` (used by unit tests).
#[cfg(test)]
pub(crate) fn build_request_body(
    config: &AnthropicConfig,
    request: &TurnRequest,
) -> Result<Value, BuildError> {
    let wire = build_wire_request(config, request)?;
    Ok(serde_json::to_value(&wire)?)
}

fn json_number(n: f64) -> Value {
    serde_json::Number::from_f64(n).map_or(Value::Null, Value::Number)
}

/// Enforce the Anthropic constraint that `max_tokens` must be strictly greater
/// than `thinking.budget_tokens` when extended thinking is enabled.
fn validate_thinking_budget(config: &AnthropicConfig) -> Result<(), BuildError> {
    let Some(ThinkingConfig::Enabled { budget_tokens }) = &config.thinking else {
        return Ok(());
    };
    if config.max_tokens <= *budget_tokens {
        return Err(BuildError::InvalidThinkingBudget {
            max_tokens: config.max_tokens,
            budget_tokens: *budget_tokens,
        });
    }
    Ok(())
}

// --- System extraction ---

fn extend_system_blocks<'a>(
    blocks: &mut Vec<AnthropicBlock<'a>>,
    item: &'a Item,
) -> Result<(), BuildError> {
    for part in &item.parts {
        match part {
            Part::Text(text) => blocks.push(AnthropicBlock::text(text.text.as_str())),
            Part::Structured(structured) => {
                blocks.push(AnthropicBlock::text(serde_json::to_string_pretty(
                    &structured.value,
                )?));
            }
            Part::Reasoning(reasoning) => {
                if let Some(summary) = &reasoning.summary {
                    blocks.push(AnthropicBlock::text(summary.as_str()));
                }
            }
            _ => {
                return Err(BuildError::UnsupportedPart {
                    role: item.kind,
                    part_kind: part_kind(part),
                });
            }
        }
    }
    Ok(())
}

// --- Notification (out-of-band side-channel) ---

fn build_notification_block<'a>(parts: &'a [Part]) -> Result<AnthropicBlock<'a>, BuildError> {
    let mut buf = String::from("<system-reminder>\n");
    for part in parts {
        match part {
            Part::Text(text) => buf.push_str(&text.text),
            Part::Structured(structured) => {
                buf.push_str(&serde_json::to_string_pretty(&structured.value)?);
            }
            Part::Reasoning(reasoning) => {
                if let Some(summary) = &reasoning.summary {
                    buf.push_str(summary);
                }
            }
            _ => {
                return Err(BuildError::UnsupportedPart {
                    role: ItemKind::Notification,
                    part_kind: part_kind(part),
                });
            }
        }
    }
    buf.push_str("\n</system-reminder>");
    Ok(AnthropicBlock::text(buf))
}

// --- User / tool-result message content ---

fn build_user_content<'a>(parts: &'a [Part]) -> Result<Vec<AnthropicBlock<'a>>, BuildError> {
    let mut blocks = Vec::new();
    for part in parts {
        match part {
            Part::Text(text) => blocks.push(AnthropicBlock::text(text.text.as_str())),
            Part::Structured(structured) => {
                blocks.push(AnthropicBlock::text(serde_json::to_string_pretty(
                    &structured.value,
                )?));
            }
            Part::Reasoning(reasoning) => {
                if let Some(summary) = &reasoning.summary {
                    blocks.push(AnthropicBlock::text(summary.as_str()));
                }
            }
            Part::Media(media) => blocks.push(AnthropicBlock::Raw(media_to_content(media)?)),
            Part::File(file) => blocks.push(AnthropicBlock::Raw(file_to_content(file)?)),
            Part::ToolCall(_) | Part::ToolResult(_) | Part::Custom(_) => {
                return Err(BuildError::UnsupportedPart {
                    role: ItemKind::User,
                    part_kind: part_kind(part),
                });
            }
        }
    }
    Ok(blocks)
}

fn build_tool_result_blocks<'a>(parts: &'a [Part]) -> Result<Vec<AnthropicBlock<'a>>, BuildError> {
    let mut blocks = Vec::new();
    for part in parts {
        let Part::ToolResult(result) = part else {
            return Err(BuildError::UnsupportedPart {
                role: ItemKind::Tool,
                part_kind: part_kind(part),
            });
        };
        let content = tool_output_to_content(&result.output)?;
        blocks.push(AnthropicBlock::ToolResult {
            kind: "tool_result",
            tool_use_id: result.call_id.as_str(),
            content,
            is_error: result.is_error,
            cache_control: None,
        });
    }
    Ok(blocks)
}

fn tool_output_to_content<'a>(
    output: &'a agentkit_core::ToolOutput,
) -> Result<ToolResultContent<'a>, BuildError> {
    use agentkit_core::ToolOutput;
    match output {
        ToolOutput::Text(text) => Ok(ToolResultContent::Text(text.as_str())),
        ToolOutput::Structured(value) => Ok(ToolResultContent::Blocks(vec![AnthropicBlock::text(
            serde_json::to_string(value)?,
        )])),
        ToolOutput::Parts(parts) => {
            let mut blocks = Vec::new();
            for part in parts {
                match part {
                    Part::Text(text) => blocks.push(AnthropicBlock::text(text.text.as_str())),
                    Part::Structured(structured) => {
                        blocks.push(AnthropicBlock::text(serde_json::to_string(
                            &structured.value,
                        )?));
                    }
                    Part::Media(media) => {
                        blocks.push(AnthropicBlock::Raw(media_to_content(media)?));
                    }
                    Part::File(file) => {
                        blocks.push(AnthropicBlock::Raw(file_to_content(file)?));
                    }
                    _ => {
                        return Err(BuildError::UnsupportedPart {
                            role: ItemKind::Tool,
                            part_kind: part_kind(part),
                        });
                    }
                }
            }
            Ok(ToolResultContent::Blocks(blocks))
        }
        ToolOutput::Files(files) => {
            let mut blocks = Vec::new();
            for file in files {
                blocks.push(AnthropicBlock::Raw(file_to_content(file)?));
            }
            Ok(ToolResultContent::Blocks(blocks))
        }
    }
}

// --- Assistant message content ---

fn build_assistant_content<'a>(parts: &'a [Part]) -> Result<Vec<AnthropicBlock<'a>>, BuildError> {
    // Anthropic requires thinking blocks first, then text/tool_use.
    let mut thinking_blocks = Vec::new();
    let mut content_blocks = Vec::new();

    for part in parts {
        match part {
            Part::Reasoning(reasoning) => {
                if reasoning.redacted {
                    let data = reasoning
                        .metadata
                        .get("anthropic.redacted_data")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    thinking_blocks.push(AnthropicBlock::RedactedThinking {
                        kind: "redacted_thinking",
                        data,
                        cache_control: None,
                    });
                } else if let Some(summary) = &reasoning.summary {
                    let signature = reasoning
                        .metadata
                        .get("anthropic.thinking_signature")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    thinking_blocks.push(AnthropicBlock::Thinking {
                        kind: "thinking",
                        thinking: summary.as_str(),
                        signature,
                        cache_control: None,
                    });
                }
            }
            Part::Text(text) => {
                if !text.text.is_empty() {
                    content_blocks.push(AnthropicBlock::text(text.text.as_str()));
                }
            }
            Part::Structured(structured) => {
                content_blocks.push(AnthropicBlock::text(serde_json::to_string(
                    &structured.value,
                )?));
            }
            Part::ToolCall(call) => {
                content_blocks.push(AnthropicBlock::ToolUse {
                    kind: "tool_use",
                    id: call.id.as_str(),
                    name: call.name.as_str(),
                    input: &call.input,
                    cache_control: None,
                });
            }
            Part::Custom(custom) => {
                // Round-trip server tool blocks stashed by the response parser.
                if let Some(kind) = custom.kind.strip_prefix("anthropic.")
                    && let Some(value) = &custom.value
                {
                    let mut cloned = value.clone();
                    if let Some(obj) = cloned.as_object_mut()
                        && !obj.contains_key("type")
                    {
                        obj.insert("type".into(), Value::String(kind.to_string()));
                    }
                    content_blocks.push(AnthropicBlock::Raw(cloned));
                    continue;
                }
                return Err(BuildError::UnsupportedPart {
                    role: ItemKind::Assistant,
                    part_kind: PartKind::Custom,
                });
            }
            Part::ToolResult(_) | Part::Media(_) | Part::File(_) => {
                return Err(BuildError::UnsupportedPart {
                    role: ItemKind::Assistant,
                    part_kind: part_kind(part),
                });
            }
        }
    }

    if thinking_blocks.is_empty() {
        return Ok(content_blocks);
    }
    thinking_blocks.extend(content_blocks);
    Ok(thinking_blocks)
}

// --- Tools ---

fn build_tool_spec<'a>(spec: &'a ToolSpec) -> Result<AnthropicTool<'a>, BuildError> {
    validate_tool_name(&spec.name.0)?;
    Ok(AnthropicTool::Function {
        name: spec.name.0.as_str(),
        description: spec.description.as_str(),
        input_schema: &spec.input_schema,
        cache_control: None,
    })
}

fn validate_tool_name(name: &str) -> Result<(), BuildError> {
    if name.is_empty() || name.len() > 64 {
        return Err(BuildError::InvalidToolName(name.into()));
    }
    if !name
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err(BuildError::InvalidToolName(name.into()));
    }
    Ok(())
}

// --- Role alternation helpers ---

enum Message<'a> {
    User { content: Vec<AnthropicBlock<'a>> },
    Assistant { content: Vec<AnthropicBlock<'a>> },
}

impl Serialize for Message<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let (role, content) = match self {
            Self::User { content } => ("user", content),
            Self::Assistant { content } => ("assistant", content),
        };
        let mut map = serializer.serialize_map(Some(2))?;
        if map_preserves_insertion_order() {
            map.serialize_entry("role", role)?;
            map.serialize_entry("content", content)?;
        } else {
            map.serialize_entry("content", content)?;
            map.serialize_entry("role", role)?;
        }
        map.end()
    }
}

/// Append user content to the last message if it's already a user message,
/// otherwise start a new user message. Keeps tool_results and fresh user text
/// in the same message so role alternation holds.
fn append_user_message<'a>(messages: &mut Vec<Message<'a>>, mut content: Vec<AnthropicBlock<'a>>) {
    if let Some(Message::User { content: prev }) = messages.last_mut() {
        prev.append(&mut content);
    } else {
        messages.push(Message::User { content });
    }
}

// --- Prompt cache mapping ---

fn apply_prompt_cache(
    system_blocks: &mut [AnthropicBlock<'_>],
    messages: &mut [Message<'_>],
    tools: &mut [AnthropicTool<'_>],
    request: &TurnRequest,
) -> Result<(), BuildError> {
    let Some(cache) = &request.cache else {
        return Ok(());
    };
    if matches!(cache.mode, PromptCacheMode::Disabled) {
        return Ok(());
    }

    let ttl = match cache.retention {
        Some(PromptCacheRetention::Extended) => Some("1h"),
        _ => None,
    };

    match &cache.strategy {
        PromptCacheStrategy::Automatic => {
            place_on_last_block(messages, system_blocks, ttl);
        }
        PromptCacheStrategy::Explicit { breakpoints } => {
            if matches!(cache.mode, PromptCacheMode::Required)
                && breakpoints.len() > MAX_CACHE_BREAKPOINTS
            {
                return Err(BuildError::CacheViolation(format!(
                    "Anthropic supports at most {MAX_CACHE_BREAKPOINTS} cache breakpoints"
                )));
            }
            let mut placed: usize = 0;
            for bp in breakpoints {
                if placed >= MAX_CACHE_BREAKPOINTS {
                    break;
                }
                if try_place_breakpoint(bp, system_blocks, messages, tools, ttl, cache)? {
                    placed += 1;
                }
            }
        }
    }

    Ok(())
}

fn place_on_last_block(
    messages: &mut [Message<'_>],
    system_blocks: &mut [AnthropicBlock<'_>],
    ttl: Option<&'static str>,
) -> bool {
    for message in messages.iter_mut().rev() {
        let content = match message {
            Message::User { content } | Message::Assistant { content } => content,
        };
        if let Some(block) = content.last_mut() {
            block.attach_cache_control(ttl);
            return true;
        }
    }
    if let Some(last) = system_blocks.last_mut() {
        last.attach_cache_control(ttl);
        return true;
    }
    false
}

fn try_place_breakpoint(
    bp: &PromptCacheBreakpoint,
    system_blocks: &mut [AnthropicBlock<'_>],
    messages: &mut [Message<'_>],
    tools: &mut [AnthropicTool<'_>],
    ttl: Option<&'static str>,
    cache: &PromptCacheRequest,
) -> Result<bool, BuildError> {
    match bp {
        PromptCacheBreakpoint::ToolsEnd => {
            if let Some(last) = tools.last_mut() {
                last.attach_cache_control(ttl);
                Ok(true)
            } else if matches!(cache.mode, PromptCacheMode::Required) {
                Err(BuildError::CacheViolation(
                    "cannot apply ToolsEnd breakpoint: no tools configured".into(),
                ))
            } else {
                Ok(false)
            }
        }
        PromptCacheBreakpoint::TranscriptItemEnd { index } => {
            if let Some(message) = messages.get_mut(*index) {
                let content = match message {
                    Message::User { content } | Message::Assistant { content } => content,
                };
                if let Some(last) = content.last_mut() {
                    last.attach_cache_control(ttl);
                    return Ok(true);
                }
            }
            if let Some(last) = system_blocks.last_mut() {
                last.attach_cache_control(ttl);
                return Ok(true);
            }
            Ok(false)
        }
        PromptCacheBreakpoint::TranscriptPartEnd {
            item_index,
            part_index,
        } => {
            if let Some(message) = messages.get_mut(*item_index) {
                let content = match message {
                    Message::User { content } | Message::Assistant { content } => content,
                };
                if let Some(block) = content.get_mut(*part_index) {
                    block.attach_cache_control(ttl);
                    return Ok(true);
                }
            }
            Ok(false)
        }
    }
}

fn attach_cache_control_value(block: &mut Value, ttl: Option<&str>) {
    let Some(obj) = block.as_object_mut() else {
        return;
    };
    let mut control = Map::new();
    control.insert("type".into(), Value::String("ephemeral".into()));
    if let Some(ttl) = ttl {
        control.insert("ttl".into(), Value::String(ttl.to_string()));
    }
    obj.insert("cache_control".into(), Value::Object(control));
}

fn part_kind(part: &Part) -> PartKind {
    match part {
        Part::Text(_) => PartKind::Text,
        Part::Media(_) => PartKind::Media,
        Part::File(_) => PartKind::File,
        Part::Structured(_) => PartKind::Structured,
        Part::Reasoning(_) => PartKind::Reasoning,
        Part::ToolCall(_) => PartKind::ToolCall,
        Part::ToolResult(_) => PartKind::ToolResult,
        Part::Custom(_) => PartKind::Custom,
    }
}

#[cfg(test)]
mod tests {
    use agentkit_core::{
        Item, ItemKind, MetadataMap, Part, SessionId, TextPart, ToolCallPart, ToolOutput,
        ToolResultPart, TurnId,
    };
    use agentkit_loop::{
        PromptCacheBreakpoint, PromptCacheRequest, PromptCacheRetention, TurnRequest,
    };
    use agentkit_tools_core::{ToolName, ToolSpec};
    use serde_json::json;

    use super::*;
    use crate::config::AnthropicConfig;

    fn base_request(transcript: Vec<Item>) -> TurnRequest {
        TurnRequest {
            session_id: SessionId::new("s"),
            turn_id: TurnId::new("t"),
            transcript: transcript.into_iter().map(std::sync::Arc::new).collect(),
            available_tools: std::sync::Arc::from([]),
            cache: None,
            metadata: MetadataMap::new(),
        }
    }

    fn cfg() -> AnthropicConfig {
        AnthropicConfig::new("k", "claude-opus-4-7", 1024).unwrap()
    }

    #[test]
    fn system_extracted_to_top_level() {
        let transcript = vec![
            Item::text(ItemKind::System, "be concise"),
            Item::text(ItemKind::User, "hello"),
        ];
        let body = build_request_body(&cfg(), &base_request(transcript)).unwrap();
        assert_eq!(body["system"][0]["text"], "be concise");
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"][0]["text"], "hello");
    }

    #[test]
    fn tool_results_merge_into_user_message() {
        let transcript = vec![
            Item::text(ItemKind::User, "q"),
            Item::new(
                ItemKind::Assistant,
                vec![Part::ToolCall(ToolCallPart::new(
                    "call-1",
                    "search",
                    json!({ "q": "x" }),
                ))],
            ),
            Item::new(
                ItemKind::Tool,
                vec![Part::ToolResult(ToolResultPart::success(
                    "call-1",
                    ToolOutput::text("hit"),
                ))],
            ),
            Item::text(ItemKind::User, "now summarize"),
        ];
        let body = build_request_body(&cfg(), &base_request(transcript)).unwrap();
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[1]["role"], "assistant");
        assert_eq!(messages[1]["content"][0]["type"], "tool_use");
        assert_eq!(messages[2]["role"], "user");
        let content = messages[2]["content"].as_array().unwrap();
        assert_eq!(content[0]["type"], "tool_result");
        assert_eq!(content[1]["type"], "text");
        assert_eq!(content[1]["text"], "now summarize");
    }

    #[test]
    fn notification_emits_user_message_with_system_reminder_wrap() {
        // A notification mid-conversation: must land in the messages
        // stream (not hoisted to system_blocks), wrapped in
        // <system-reminder>. Adjacent user content can merge with it
        // since both carry the user role.
        let transcript = vec![
            Item::new(
                ItemKind::Assistant,
                vec![Part::ToolCall(ToolCallPart::new(
                    "call-1",
                    "mcp_install",
                    json!({}),
                ))],
            ),
            Item::new(
                ItemKind::Tool,
                vec![Part::ToolResult(ToolResultPart::success(
                    "call-1",
                    ToolOutput::text("running in background"),
                ))],
            ),
            Item::text(ItemKind::Assistant, "ok, kicked it off"),
            Item::new(
                ItemKind::Notification,
                vec![
                    Part::text("Slack install completed: ok"),
                    Part::structured(json!({ "typed": true })),
                ],
            ),
        ];
        let body = build_request_body(&cfg(), &base_request(transcript)).unwrap();
        let messages = body["messages"].as_array().unwrap();
        // assistant -> tool_result-as-user -> assistant -> notification-as-user
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[3]["role"], "user");
        let text = messages[3]["content"][0]["text"].as_str().unwrap();
        assert!(text.starts_with("<system-reminder>"));
        assert!(text.contains("Slack install completed: ok"));
        assert!(text.contains("\"typed\": true"));
        assert!(text.ends_with("</system-reminder>"));
        // Critical: must NOT leak into top-level system blocks.
        let no_leak = body
            .get("system")
            .and_then(|s| s.as_array())
            .is_none_or(|arr| {
                arr.iter()
                    .all(|b| !b["text"].as_str().unwrap_or("").contains("Slack install"))
            });
        assert!(no_leak, "notification leaked into system blocks");
    }

    #[test]
    fn automatic_cache_places_single_breakpoint() {
        let transcript = vec![Item::text(ItemKind::User, "hi")];
        let mut req = base_request(transcript);
        req.cache = Some(PromptCacheRequest::automatic());
        let body = build_request_body(&cfg(), &req).unwrap();
        let block = &body["messages"][0]["content"][0];
        assert_eq!(block["cache_control"]["type"], "ephemeral");
        assert!(block["cache_control"].get("ttl").is_none());
    }

    #[test]
    fn extended_retention_sets_1h_ttl() {
        let transcript = vec![Item::text(ItemKind::User, "hi")];
        let mut req = base_request(transcript);
        req.cache =
            Some(PromptCacheRequest::automatic().with_retention(PromptCacheRetention::Extended));
        let body = build_request_body(&cfg(), &req).unwrap();
        assert_eq!(
            body["messages"][0]["content"][0]["cache_control"]["ttl"],
            "1h"
        );
    }

    #[test]
    fn explicit_tools_end_breakpoint_targets_last_tool() {
        let transcript = vec![Item::text(ItemKind::User, "hi")];
        let mut req = base_request(transcript);
        req.available_tools = std::sync::Arc::from([
            std::sync::Arc::new(ToolSpec::new(
                ToolName("alpha".into()),
                "a",
                json!({ "type": "object" }),
            )),
            std::sync::Arc::new(ToolSpec::new(
                ToolName("beta".into()),
                "b",
                json!({ "type": "object" }),
            )),
        ]);
        req.cache = Some(PromptCacheRequest::explicit([
            PromptCacheBreakpoint::ToolsEnd,
        ]));
        let body = build_request_body(&cfg(), &req).unwrap();
        let tools = body["tools"].as_array().unwrap();
        assert!(tools[0].get("cache_control").is_none());
        assert_eq!(tools[1]["cache_control"]["type"], "ephemeral");
    }

    #[test]
    fn explicit_breakpoints_over_cap_rejected_when_required() {
        let transcript = vec![Item::text(ItemKind::User, "hi")];
        let mut req = base_request(transcript);
        req.cache = Some(PromptCacheRequest::explicit_required([
            PromptCacheBreakpoint::transcript_item_end(0),
            PromptCacheBreakpoint::transcript_item_end(0),
            PromptCacheBreakpoint::transcript_item_end(0),
            PromptCacheBreakpoint::transcript_item_end(0),
            PromptCacheBreakpoint::transcript_item_end(0),
        ]));
        let result = build_request_body(&cfg(), &req);
        let err = result.unwrap_err().to_string();
        assert!(err.contains("at most 4"), "err was: {err}");
    }

    #[test]
    fn rejects_invalid_tool_names() {
        let transcript = vec![Item::text(ItemKind::User, "hi")];
        let mut req = base_request(transcript);
        req.available_tools = std::sync::Arc::from([std::sync::Arc::new(ToolSpec::new(
            ToolName("bad.name".into()),
            "",
            json!({ "type": "object" }),
        ))]);
        let err = build_request_body(&cfg(), &req).unwrap_err().to_string();
        assert!(err.contains("bad.name"));
    }

    #[test]
    fn rejects_thinking_budget_at_or_above_max_tokens() {
        let transcript = vec![Item::text(ItemKind::User, "hi")];
        let req = base_request(transcript);

        // Equal budget and max_tokens — what the user actually hit against Anthropic.
        let cfg_equal = AnthropicConfig::new("k", "claude-opus-4-7", 4096)
            .unwrap()
            .with_thinking(crate::config::ThinkingConfig::Enabled {
                budget_tokens: 4096,
            });
        let err = build_request_body(&cfg_equal, &req)
            .unwrap_err()
            .to_string();
        assert!(err.contains("must be strictly greater"), "err was: {err}");

        // Budget greater than max_tokens — also invalid.
        let cfg_over = AnthropicConfig::new("k", "claude-opus-4-7", 1024)
            .unwrap()
            .with_thinking(crate::config::ThinkingConfig::Enabled {
                budget_tokens: 2048,
            });
        assert!(build_request_body(&cfg_over, &req).is_err());

        // Budget strictly below — accepted.
        let cfg_ok = AnthropicConfig::new("k", "claude-opus-4-7", 8192)
            .unwrap()
            .with_thinking(crate::config::ThinkingConfig::Enabled {
                budget_tokens: 4096,
            });
        assert!(build_request_body(&cfg_ok, &req).is_ok());
    }

    #[test]
    fn streaming_is_enabled_by_default() {
        let transcript = vec![Item::text(ItemKind::User, "hi")];
        let body = build_request_body(&cfg(), &base_request(transcript)).unwrap();
        assert_eq!(body["stream"], true);
    }

    #[test]
    fn streaming_can_be_disabled_via_config() {
        let transcript = vec![Item::text(ItemKind::User, "hi")];
        let body =
            build_request_body(&cfg().with_streaming(false), &base_request(transcript)).unwrap();
        assert_eq!(body["stream"], false);
    }

    #[test]
    fn empty_assistant_item_is_skipped() {
        // An assistant Item where every part filters away (blank text,
        // reasoning without summary) would emit `content: []`, which
        // Anthropic rejects. Skip the message.
        use agentkit_core::ReasoningPart;

        let blank_text = TextPart {
            text: String::new(),
            metadata: MetadataMap::new(),
        };
        let summaryless = ReasoningPart {
            summary: None,
            data: None,
            redacted: false,
            metadata: MetadataMap::new(),
        };
        let transcript = vec![
            Item::text(ItemKind::User, "hi"),
            Item::new(
                ItemKind::Assistant,
                vec![Part::Text(blank_text), Part::Reasoning(summaryless)],
            ),
            Item::text(ItemKind::User, "still there?"),
        ];
        let body = build_request_body(&cfg(), &base_request(transcript)).unwrap();
        let messages = body["messages"].as_array().unwrap();
        // Empty assistant collapsed; the two user messages merge into one
        // (consecutive user-role turns share a message).
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0]["role"], "user");
        let parts = messages[0]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["text"], "hi");
        assert_eq!(parts[1]["text"], "still there?");
    }

    #[test]
    fn round_trips_thinking_signature() {
        let mut meta = MetadataMap::new();
        meta.insert(
            "anthropic.thinking_signature".into(),
            Value::String("sig-123".into()),
        );
        let reasoning = agentkit_core::ReasoningPart::summary("pondering").with_metadata(meta);
        let transcript = vec![
            Item::text(ItemKind::User, "q"),
            Item::new(
                ItemKind::Assistant,
                vec![
                    Part::Reasoning(reasoning),
                    Part::Text(TextPart::new("answer")),
                ],
            ),
        ];
        let body = build_request_body(&cfg(), &base_request(transcript)).unwrap();
        let assistant = &body["messages"][1];
        assert_eq!(assistant["content"][0]["type"], "thinking");
        assert_eq!(assistant["content"][0]["signature"], "sig-123");
        assert_eq!(assistant["content"][1]["type"], "text");
    }

    #[test]
    fn encode_request_bytes_matches_build_request_body() {
        let mut req = base_request(vec![
            Item::text(ItemKind::System, "Be concise."),
            Item::text(ItemKind::User, "check weather"),
            Item::new(
                ItemKind::Assistant,
                vec![
                    Part::Text(TextPart::new("checking")),
                    Part::ToolCall(ToolCallPart::new(
                        "call_1",
                        "get_weather",
                        json!({"city": "NYC"}),
                    )),
                ],
            ),
            Item::new(
                ItemKind::Tool,
                vec![Part::ToolResult(ToolResultPart::success(
                    "call_1",
                    ToolOutput::text("sunny"),
                ))],
            ),
            Item::notification("background done"),
        ]);
        req.available_tools = std::sync::Arc::from([std::sync::Arc::new(ToolSpec::new(
            agentkit_tools_core::ToolName::new("get_weather"),
            "Get weather",
            json!({"type": "object", "properties": {"city": {"type": "string"}}}),
        ))]);
        req.cache = Some(PromptCacheRequest::automatic());

        let config = cfg();
        let expected = build_request_body(&config, &req).unwrap();
        let bytes = encode_request_bytes(&config, &req).unwrap();
        let decoded: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(decoded, expected);
        // Preserve sorted-map key order byte-for-byte so warm Anthropic prompt caches stay hot.
        assert_eq!(bytes, serde_json::to_vec(&expected).unwrap());
        let legacy_tool_use = json!({"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "NYC"}});
        assert!(
            String::from_utf8(bytes)
                .unwrap()
                .contains(&legacy_tool_use.to_string())
        );
    }
}
