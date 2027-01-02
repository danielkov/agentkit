use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock, Weak};

use agentkit_core::{Item, ItemKind, Modality, Part, PartKind};
#[cfg(test)]
use agentkit_loop::PromptCacheRequest;
use agentkit_loop::{
    LoopError, PromptCacheBreakpoint, PromptCacheMode, PromptCacheRetention, PromptCacheStrategy,
    TurnRequest,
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
        LoopError::Unsupported(error.to_string())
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

#[cfg(test)]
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

#[cfg(test)]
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

#[cfg(test)]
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
#[cfg(test)]
pub(crate) fn encode_request_bytes(
    config: &AnthropicConfig,
    request: &TurnRequest,
) -> Result<Vec<u8>, BuildError> {
    let wire = build_wire_request(config, request)?;
    Ok(serde_json::to_vec(&wire)?)
}

const MAX_CACHE_BYTES: usize = 16 * 1024 * 1024;
const MAX_CACHED_ITEMS: usize = 8_192;
const ENTRY_OVERHEAD_BYTES: usize = 128;

#[derive(Clone)]
struct CachedItem {
    weak: Weak<Item>,
    /// Comma-joined JSON representations of the `AnthropicBlock`s emitted by
    /// this `Item` without `cache_control`.
    bytes: Arc<[u8]>,
    block_count: usize,
}

impl CachedItem {
    fn cost(&self) -> usize {
        ENTRY_OVERHEAD_BYTES.saturating_add(self.bytes.len())
    }
}

#[derive(Clone)]
enum PositionSlot {
    Cached(CachedItem),
    Skipped(Weak<Item>),
}

impl PositionSlot {
    fn weak(&self) -> &Weak<Item> {
        match self {
            Self::Cached(c) => &c.weak,
            Self::Skipped(w) => w,
        }
    }
}

#[derive(Clone)]
struct CachedTool {
    weak: Weak<ToolSpec>,
    bytes: Arc<[u8]>,
}

impl CachedTool {
    fn cost(&self) -> usize {
        ENTRY_OVERHEAD_BYTES.saturating_add(self.bytes.len())
    }
}

#[derive(Clone)]
struct CachedToolset {
    weak: Weak<[Arc<ToolSpec>]>,
    /// Comma-joined JSON representations of `available_tools` without outer
    /// brackets and without `cache_control`.
    bytes: Arc<[u8]>,
}

impl CachedToolset {
    fn cost(&self) -> usize {
        ENTRY_OVERHEAD_BYTES.saturating_add(self.bytes.len())
    }
}

/// Session-scoped bounded cache of pre-encoded Anthropic UTF-8 JSON wire
/// fragments keyed by live `Arc` identity (`Weak` + pointer equality).
pub(crate) struct WireFragmentCache {
    max_bytes: usize,
    max_items: usize,
    positions: Vec<PositionSlot>,
    items_by_ptr: HashMap<usize, usize>,
    items_bytes: usize,
    tools: HashMap<usize, CachedTool>,
    tools_bytes: usize,
    toolset: Option<CachedToolset>,
    #[cfg(test)]
    index_rebuilds: usize,
}

impl Default for WireFragmentCache {
    fn default() -> Self {
        Self {
            max_bytes: MAX_CACHE_BYTES,
            max_items: MAX_CACHED_ITEMS,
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

impl WireFragmentCache {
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

fn weak_matches<T: ?Sized>(weak: &Weak<T>, arc: &Arc<T>) -> bool {
    std::ptr::eq(weak.as_ptr(), Arc::as_ptr(arc)) && weak.strong_count() > 0
}

struct MessageGroup {
    is_user: bool,
    items: Vec<(usize, usize)>,
    total_blocks: usize,
}

enum RawBytes {
    Shared(Arc<[u8]>),
    Owned(Vec<u8>),
}

impl RawBytes {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Shared(b) => b,
            Self::Owned(b) => b,
        }
    }
}

/// Counts emitted Anthropic content blocks and validates part roles without
/// base64-encoding media/file attachments or serializing JSON.
fn item_block_count(item: &Item) -> Result<usize, BuildError> {
    match item.kind {
        ItemKind::System | ItemKind::Developer | ItemKind::Context => {
            let mut count = 0usize;
            for part in &item.parts {
                match part {
                    Part::Text(_) | Part::Structured(_) => count += 1,
                    Part::Reasoning(reasoning) => {
                        if reasoning.summary.is_some() {
                            count += 1;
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
            Ok(count)
        }
        ItemKind::Notification => {
            for part in &item.parts {
                match part {
                    Part::Text(_) | Part::Structured(_) | Part::Reasoning(_) => {}
                    _ => {
                        return Err(BuildError::UnsupportedPart {
                            role: ItemKind::Notification,
                            part_kind: part_kind(part),
                        });
                    }
                }
            }
            Ok(1)
        }
        ItemKind::User => {
            let mut count = 0usize;
            for part in &item.parts {
                match part {
                    Part::Text(_) | Part::Structured(_) | Part::Media(_) | Part::File(_) => {
                        count += 1;
                    }
                    Part::Reasoning(reasoning) => {
                        if reasoning.summary.is_some() {
                            count += 1;
                        }
                    }
                    Part::ToolCall(_) | Part::ToolResult(_) | Part::Custom(_) => {
                        return Err(BuildError::UnsupportedPart {
                            role: ItemKind::User,
                            part_kind: part_kind(part),
                        });
                    }
                }
            }
            Ok(count)
        }
        ItemKind::Tool => {
            for part in &item.parts {
                if !matches!(part, Part::ToolResult(_)) {
                    return Err(BuildError::UnsupportedPart {
                        role: ItemKind::Tool,
                        part_kind: part_kind(part),
                    });
                }
            }
            Ok(item.parts.len())
        }
        ItemKind::Assistant => {
            let mut count = 0usize;
            for part in &item.parts {
                match part {
                    Part::Reasoning(reasoning) => {
                        if reasoning.redacted || reasoning.summary.is_some() {
                            count += 1;
                        }
                    }
                    Part::Text(text) => {
                        if !text.text.is_empty() {
                            count += 1;
                        }
                    }
                    Part::Structured(_) | Part::ToolCall(_) => count += 1,
                    Part::Custom(custom) => {
                        if custom.kind.starts_with("anthropic.") && custom.value.is_some() {
                            count += 1;
                        } else {
                            return Err(BuildError::UnsupportedPart {
                                role: ItemKind::Assistant,
                                part_kind: PartKind::Custom,
                            });
                        }
                    }
                    Part::ToolResult(_) | Part::Media(_) | Part::File(_) => {
                        return Err(BuildError::UnsupportedPart {
                            role: ItemKind::Assistant,
                            part_kind: part_kind(part),
                        });
                    }
                }
            }
            Ok(count)
        }
    }
}

/// Encodes the Messages API request body to UTF-8 JSON bytes while reusing
/// cached per-item block fragments and tool definition fragments across turns
/// of the same session.
///
/// Output is byte-for-byte identical to [`encode_request_bytes`].
pub(crate) fn encode_request_bytes_cached(
    config: &AnthropicConfig,
    request: &TurnRequest,
    cache: &mut WireFragmentCache,
) -> Result<Vec<u8>, BuildError> {
    validate_thinking_budget(config)?;

    // 1. Match unchanged transcript-aligned prefix in O(prefix_len) pointer
    //    comparisons (preserving append-only matching across Skipped gaps).
    let mut prefix_len = 0usize;
    let max_prefix = cache.positions.len().min(request.transcript.len());
    while prefix_len < max_prefix
        && weak_matches(
            cache.positions[prefix_len].weak(),
            &request.transcript[prefix_len],
        )
    {
        prefix_len += 1;
    }
    let append_only = prefix_len == cache.positions.len();

    enum ItemLookup {
        CachedSlot(usize),
        Cold,
    }

    let mut lookups: Vec<ItemLookup> = Vec::with_capacity(request.transcript.len());
    let mut system_items: Vec<(usize, usize)> = Vec::new();
    let mut messages: Vec<MessageGroup> = Vec::with_capacity(request.transcript.len());

    for (tx_idx, item) in request.transcript.iter().enumerate() {
        let block_count = if tx_idx < prefix_len
            && let PositionSlot::Cached(entry) = &cache.positions[tx_idx]
        {
            lookups.push(ItemLookup::CachedSlot(tx_idx));
            entry.block_count
        } else {
            let key = Arc::as_ptr(item) as usize;
            if let Some(&slot_idx) = cache.items_by_ptr.get(&key)
                && let PositionSlot::Cached(entry) = &cache.positions[slot_idx]
                && weak_matches(&entry.weak, item)
            {
                lookups.push(ItemLookup::CachedSlot(slot_idx));
                entry.block_count
            } else {
                let count = item_block_count(item)?;
                lookups.push(ItemLookup::Cold);
                count
            }
        };

        match item.kind {
            ItemKind::System | ItemKind::Developer | ItemKind::Context => {
                if block_count > 0 {
                    system_items.push((tx_idx, block_count));
                }
            }
            ItemKind::User | ItemKind::Tool | ItemKind::Notification => {
                if let Some(last) = messages.last_mut()
                    && last.is_user
                {
                    last.items.push((tx_idx, block_count));
                    last.total_blocks += block_count;
                } else {
                    messages.push(MessageGroup {
                        is_user: true,
                        items: vec![(tx_idx, block_count)],
                        total_blocks: block_count,
                    });
                }
            }
            ItemKind::Assistant => {
                if block_count > 0 {
                    messages.push(MessageGroup {
                        is_user: false,
                        items: vec![(tx_idx, block_count)],
                        total_blocks: block_count,
                    });
                }
            }
        }
    }

    // 2. Resolve prompt-cache breakpoints BEFORE encoding cold payloads so
    //    overridden items are encoded only once (never double-encoding large
    //    attachments).
    let mut item_targets: Vec<(usize, usize)> = Vec::new();
    let mut mark_last_tool = false;
    let mut cache_ttl: Option<&'static str> = None;
    let total_tools = request.available_tools.len() + config.server_tools.len();

    if let Some(cache_req) = &request.cache
        && !matches!(cache_req.mode, PromptCacheMode::Disabled)
    {
        let ttl = match cache_req.retention {
            Some(PromptCacheRetention::Extended) => Some("1h"),
            _ => None,
        };
        cache_ttl = ttl;

        match &cache_req.strategy {
            PromptCacheStrategy::Automatic => {
                if let Some(target) = messages
                    .iter()
                    .rev()
                    .find_map(|msg| resolve_last_block_in_items(&msg.items))
                    .or_else(|| resolve_last_block_in_items(&system_items))
                {
                    item_targets.push(target);
                }
            }
            PromptCacheStrategy::Explicit { breakpoints } => {
                if matches!(cache_req.mode, PromptCacheMode::Required)
                    && breakpoints.len() > MAX_CACHE_BREAKPOINTS
                {
                    return Err(BuildError::CacheViolation(format!(
                        "Anthropic supports at most {MAX_CACHE_BREAKPOINTS} cache breakpoints"
                    )));
                }
                let mut placed = 0usize;
                for bp in breakpoints {
                    if placed >= MAX_CACHE_BREAKPOINTS {
                        break;
                    }
                    let applied = match bp {
                        PromptCacheBreakpoint::ToolsEnd => {
                            if total_tools > 0 {
                                mark_last_tool = true;
                                true
                            } else if matches!(cache_req.mode, PromptCacheMode::Required) {
                                return Err(BuildError::CacheViolation(
                                    "cannot apply ToolsEnd breakpoint: no tools configured".into(),
                                ));
                            } else {
                                false
                            }
                        }
                        PromptCacheBreakpoint::TranscriptItemEnd { index } => {
                            if let Some(target) = messages
                                .get(*index)
                                .and_then(|msg| resolve_last_block_in_items(&msg.items))
                                .or_else(|| resolve_last_block_in_items(&system_items))
                            {
                                item_targets.push(target);
                                true
                            } else {
                                false
                            }
                        }
                        PromptCacheBreakpoint::TranscriptPartEnd {
                            item_index,
                            part_index,
                        } => {
                            if let Some(target) = messages
                                .get(*item_index)
                                .and_then(|msg| resolve_block_at_offset(&msg.items, *part_index))
                            {
                                item_targets.push(target);
                                true
                            } else {
                                false
                            }
                        }
                    };
                    if applied {
                        placed += 1;
                    }
                }
            }
        }
    }

    let mut overridden = vec![false; request.transcript.len()];
    for &(tx_idx, _) in &item_targets {
        overridden[tx_idx] = true;
    }

    // 3. Encode only needed cold plain items (skipping overridden cold items so
    //    attachments are never encoded twice), then encode the <=4 overrides.
    let mut cold_encoded: Vec<Option<CachedItem>> = vec![None; request.transcript.len()];
    let mut cold_by_ptr: HashMap<usize, usize> = HashMap::new();
    for (tx_idx, item) in request.transcript.iter().enumerate() {
        if matches!(lookups[tx_idx], ItemLookup::CachedSlot(_)) || overridden[tx_idx] {
            continue;
        }
        let key = Arc::as_ptr(item) as usize;
        if let Some(&prev_tx) = cold_by_ptr.get(&key) {
            cold_encoded[tx_idx] = cold_encoded[prev_tx].clone();
            continue;
        }
        let blocks = build_single_item_blocks(item)?;
        let encoded = encode_blocks_fragment(&blocks)?;
        cold_encoded[tx_idx] = Some(CachedItem {
            weak: Arc::downgrade(item),
            bytes: Arc::from(encoded),
            block_count: blocks.len(),
        });
        cold_by_ptr.insert(key, tx_idx);
    }

    let mut item_overrides: Vec<(usize, Vec<u8>)> = Vec::with_capacity(item_targets.len());
    if !item_targets.is_empty() {
        item_targets.sort_unstable();
        let mut i = 0;
        while i < item_targets.len() {
            let tx_idx = item_targets[i].0;
            let mut blocks = build_single_item_blocks(&request.transcript[tx_idx])?;
            while i < item_targets.len() && item_targets[i].0 == tx_idx {
                let block_idx = item_targets[i].1;
                if let Some(block) = blocks.get_mut(block_idx) {
                    block.attach_cache_control(cache_ttl);
                }
                i += 1;
            }
            item_overrides.push((tx_idx, encode_blocks_fragment(&blocks)?));
        }
    }

    // 4. Compute exact deduplicated item admission plan before tool budgeting.
    let (admitted_upgrades, admitted_positions, admitted_by_ptr, admitted_items_bytes) =
        if append_only {
            let mut upgrades: Vec<(usize, Option<usize>, CachedItem)> = Vec::new();
            let mut extra_slots: Vec<(Option<usize>, PositionSlot)> = Vec::new();
            let mut bytes = cache.items_bytes;
            let mut count = cache.positions.len();
            let mut seen_new: HashSet<usize> = HashSet::new();

            for (tx_idx, item) in request.transcript.iter().enumerate().take(prefix_len) {
                if !matches!(cache.positions[tx_idx], PositionSlot::Skipped(_)) {
                    continue;
                }
                let Some(entry) = cold_encoded[tx_idx].clone() else {
                    continue;
                };
                let key = Arc::as_ptr(item) as usize;
                let already_indexed =
                    cache.items_by_ptr.contains_key(&key) || seen_new.contains(&key);
                let delta = if already_indexed {
                    0
                } else {
                    entry.cost().saturating_sub(ENTRY_OVERHEAD_BYTES)
                };
                if bytes.saturating_add(delta) <= cache.max_bytes {
                    bytes = bytes.saturating_add(delta);
                    let insert_key = if !already_indexed {
                        seen_new.insert(key);
                        Some(key)
                    } else {
                        None
                    };
                    upgrades.push((tx_idx, insert_key, entry));
                }
            }

            for (tx_idx, item) in request.transcript.iter().enumerate().skip(prefix_len) {
                if count >= cache.max_items {
                    break;
                }
                let key = Arc::as_ptr(item) as usize;
                let candidate = if let ItemLookup::CachedSlot(slot_idx) = lookups[tx_idx] {
                    match &cache.positions[slot_idx] {
                        PositionSlot::Cached(c) => Some(c.clone()),
                        PositionSlot::Skipped(_) => None,
                    }
                } else {
                    cold_encoded[tx_idx].clone()
                };

                let (insert_key, slot) = if let Some(entry) = candidate {
                    let already_indexed =
                        cache.items_by_ptr.contains_key(&key) || seen_new.contains(&key);
                    let cost = if already_indexed {
                        ENTRY_OVERHEAD_BYTES
                    } else {
                        entry.cost()
                    };
                    if bytes.saturating_add(cost) <= cache.max_bytes {
                        bytes = bytes.saturating_add(cost);
                        if !already_indexed {
                            seen_new.insert(key);
                            (Some(key), PositionSlot::Cached(entry))
                        } else {
                            (None, PositionSlot::Cached(entry))
                        }
                    } else if bytes.saturating_add(ENTRY_OVERHEAD_BYTES) <= cache.max_bytes {
                        bytes = bytes.saturating_add(ENTRY_OVERHEAD_BYTES);
                        (None, PositionSlot::Skipped(Arc::downgrade(item)))
                    } else {
                        break;
                    }
                } else if bytes.saturating_add(ENTRY_OVERHEAD_BYTES) <= cache.max_bytes {
                    bytes = bytes.saturating_add(ENTRY_OVERHEAD_BYTES);
                    (None, PositionSlot::Skipped(Arc::downgrade(item)))
                } else {
                    break;
                };
                count += 1;
                extra_slots.push((insert_key, slot));
            }
            (Some(upgrades), Some(extra_slots), None, bytes)
        } else {
            let mut next_positions = Vec::new();
            let mut next_by_ptr = HashMap::new();
            let mut bytes = 0usize;

            for (tx_idx, item) in request.transcript.iter().enumerate() {
                if next_positions.len() >= cache.max_items {
                    break;
                }
                let key = Arc::as_ptr(item) as usize;
                let candidate = if let ItemLookup::CachedSlot(slot_idx) = lookups[tx_idx] {
                    match &cache.positions[slot_idx] {
                        PositionSlot::Cached(c) => Some(c.clone()),
                        PositionSlot::Skipped(_) => None,
                    }
                } else {
                    cold_encoded[tx_idx].clone()
                };

                if let Some(entry) = candidate {
                    let already_indexed = next_by_ptr.contains_key(&key);
                    let cost = if already_indexed {
                        ENTRY_OVERHEAD_BYTES
                    } else {
                        entry.cost()
                    };
                    if bytes.saturating_add(cost) <= cache.max_bytes {
                        let slot_idx = next_positions.len();
                        bytes = bytes.saturating_add(cost);
                        next_positions.push(PositionSlot::Cached(entry));
                        if !already_indexed {
                            next_by_ptr.insert(key, slot_idx);
                        }
                    } else if bytes.saturating_add(ENTRY_OVERHEAD_BYTES) <= cache.max_bytes {
                        bytes = bytes.saturating_add(ENTRY_OVERHEAD_BYTES);
                        next_positions.push(PositionSlot::Skipped(Arc::downgrade(item)));
                    } else {
                        break;
                    }
                } else if bytes.saturating_add(ENTRY_OVERHEAD_BYTES) <= cache.max_bytes {
                    bytes = bytes.saturating_add(ENTRY_OVERHEAD_BYTES);
                    next_positions.push(PositionSlot::Skipped(Arc::downgrade(item)));
                } else {
                    break;
                }
            }
            (None, None, Some((next_positions, next_by_ptr)), bytes)
        };

    // 5. Resolve or encode tools (O(1) whole-toolset hit when unchanged and
    //    the last function tool is not marked; preserves plain toolset across
    //    temporary `ToolsEnd` markers).
    let has_fn_tools = !request.available_tools.is_empty();
    let has_server_tools = !config.server_tools.is_empty();
    let mark_last_fn_tool = mark_last_tool && has_fn_tools && !has_server_tools;
    let mark_last_server_tool = mark_last_tool && has_server_tools;
    let toolset_matches_cache = has_fn_tools
        && cache
            .toolset
            .as_ref()
            .is_some_and(|ts| weak_matches(&ts.weak, &request.available_tools));

    let mut toolset_hit = false;
    let mut next_tools: HashMap<usize, CachedTool> = HashMap::new();
    let mut next_tools_bytes = 0usize;
    let mut next_toolset: Option<CachedToolset> = None;

    let fn_tools_bytes: Option<RawBytes> = if !has_fn_tools {
        None
    } else if !mark_last_fn_tool && toolset_matches_cache {
        toolset_hit = true;
        let ts = cache.toolset.as_ref().expect("matched above");
        Some(RawBytes::Shared(Arc::clone(&ts.bytes)))
    } else {
        let len = request.available_tools.len();
        let mut encoded_tools: Vec<RawBytes> = Vec::with_capacity(len);
        let mut total_len = 0usize;

        for (idx, spec) in request.available_tools.iter().enumerate() {
            let key = Arc::as_ptr(spec) as usize;
            let cached_plain = cache
                .tools
                .get(&key)
                .filter(|t| weak_matches(&t.weak, spec))
                .cloned()
                .or_else(|| {
                    next_tools
                        .get(&key)
                        .filter(|t| weak_matches(&t.weak, spec))
                        .cloned()
                });

            if mark_last_fn_tool && idx + 1 == len {
                let mut tool = build_tool_spec(spec)?;
                tool.attach_cache_control(cache_ttl);
                let bytes = serde_json::to_vec(&tool)?;
                total_len = total_len.saturating_add(bytes.len() + 1);
                encoded_tools.push(RawBytes::Owned(bytes));
                if let Some(plain) = cached_plain
                    && !next_tools.contains_key(&key)
                    && admitted_items_bytes
                        .saturating_add(next_tools_bytes)
                        .saturating_add(plain.cost())
                        <= cache.max_bytes
                {
                    next_tools_bytes = next_tools_bytes.saturating_add(plain.cost());
                    next_tools.insert(key, plain);
                }
                continue;
            }

            let entry = if let Some(hit) = cached_plain {
                hit
            } else {
                let tool = build_tool_spec(spec)?;
                let bytes = serde_json::to_vec(&tool)?;
                CachedTool {
                    weak: Arc::downgrade(spec),
                    bytes: Arc::from(bytes),
                }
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
            total_len = total_len.saturating_add(entry.bytes.len() + 1);
            encoded_tools.push(RawBytes::Shared(entry.bytes));
        }

        let mut joined = Vec::with_capacity(total_len);
        for (i, tool) in encoded_tools.iter().enumerate() {
            if i > 0 {
                joined.push(b',');
            }
            joined.extend_from_slice(tool.as_slice());
        }

        if !mark_last_fn_tool {
            let ts_cost = ENTRY_OVERHEAD_BYTES.saturating_add(joined.len());
            if admitted_items_bytes
                .saturating_add(next_tools_bytes)
                .saturating_add(ts_cost)
                <= cache.max_bytes
            {
                let shared: Arc<[u8]> = Arc::from(joined);
                next_toolset = Some(CachedToolset {
                    weak: Arc::downgrade(&request.available_tools),
                    bytes: Arc::clone(&shared),
                });
                Some(RawBytes::Shared(shared))
            } else {
                Some(RawBytes::Owned(joined))
            }
        } else {
            if toolset_matches_cache
                && let Some(existing) = cache.toolset.as_ref()
                && admitted_items_bytes
                    .saturating_add(next_tools_bytes)
                    .saturating_add(existing.cost())
                    <= cache.max_bytes
            {
                next_toolset = Some(existing.clone());
            }
            Some(RawBytes::Owned(joined))
        }
    };

    let mut server_tools: Vec<AnthropicTool<'_>> = Vec::with_capacity(config.server_tools.len());
    for (idx, server_tool) in config.server_tools.iter().enumerate() {
        let mut tool = AnthropicTool::Server(server_tool.to_tool_json());
        if mark_last_server_tool && idx + 1 == config.server_tools.len() {
            tool.attach_cache_control(cache_ttl);
        }
        server_tools.push(tool);
    }

    // 6. Prepare optional scalar/config fields.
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
    let tool_choice = config
        .tool_choice
        .as_ref()
        .map(|c| c.to_json(config.disable_parallel_tool_use));
    let temperature = config.temperature.map(|t| json_number(t as f64));
    let top_p = config.top_p.map(|p| json_number(p as f64));
    let thinking = config.thinking.as_ref().map(|t| t.to_json());
    let service_tier = config.service_tier.map(|t| t.as_str());
    let metadata = config
        .metadata_user_id
        .as_deref()
        .map(|user_id| RequestMetadata { user_id });
    let container = config.container.as_deref();
    let mcp_servers =
        (!config.mcp_servers.is_empty()).then_some(McpServersSlice(&config.mcp_servers));
    let stop_sequences = config.stop_sequences.as_deref();

    // 7. Assemble the JSON object directly into a pre-sized Vec<u8> preserving
    //    exact key ordering for both preserve_order and sorted BTreeMap modes.
    let lookup_item_bytes = |tx_idx: usize| -> &[u8] {
        if let Some((_, ov)) = item_overrides.iter().find(|(idx, _)| *idx == tx_idx) {
            return ov.as_slice();
        }
        match &lookups[tx_idx] {
            ItemLookup::CachedSlot(slot_idx) => match &cache.positions[*slot_idx] {
                PositionSlot::Cached(entry) => &entry.bytes,
                PositionSlot::Skipped(_) => unreachable!(),
            },
            ItemLookup::Cold => cold_encoded[tx_idx]
                .as_ref()
                .map_or(&[][..], |entry| &entry.bytes),
        }
    };

    let item_bytes_est: usize = (0..request.transcript.len())
        .map(|tx_idx| lookup_item_bytes(tx_idx).len() + 2)
        .sum();
    let tools_est = fn_tools_bytes.as_ref().map_or(0, |b| b.as_slice().len());
    let mut out = Vec::with_capacity(
        item_bytes_est
            .saturating_add(tools_est)
            .saturating_add(messages.len().saturating_mul(32))
            .saturating_add(512)
            .min(MAX_CACHE_BYTES),
    );
    let preserve = map_preserves_insertion_order();
    let has_system = !system_items.is_empty();
    let has_tools = fn_tools_bytes.is_some() || !server_tools.is_empty();

    let write_system = |out: &mut Vec<u8>, first: &mut bool| {
        write_json_key(out, first, "system");
        out.push(b'[');
        let mut first_block = true;
        for &(tx_idx, _) in &system_items {
            let slice = lookup_item_bytes(tx_idx);
            if !slice.is_empty() {
                if !first_block {
                    out.push(b',');
                }
                first_block = false;
                out.extend_from_slice(slice);
            }
        }
        out.push(b']');
    };

    let write_messages = |out: &mut Vec<u8>, first: &mut bool| {
        write_json_key(out, first, "messages");
        out.push(b'[');
        for (msg_idx, msg) in messages.iter().enumerate() {
            if msg_idx > 0 {
                out.push(b',');
            }
            let role = if msg.is_user {
                b"\"user\"".as_slice()
            } else {
                b"\"assistant\"".as_slice()
            };
            if preserve {
                out.extend_from_slice(b"{\"role\":");
                out.extend_from_slice(role);
                out.extend_from_slice(b",\"content\":[");
                write_message_blocks(out, &msg.items, &lookup_item_bytes);
                out.extend_from_slice(b"]}");
            } else {
                out.extend_from_slice(b"{\"content\":[");
                write_message_blocks(out, &msg.items, &lookup_item_bytes);
                out.extend_from_slice(b"],\"role\":");
                out.extend_from_slice(role);
                out.push(b'}');
            }
        }
        out.push(b']');
    };

    let write_tools = |out: &mut Vec<u8>, first: &mut bool| -> Result<(), BuildError> {
        write_json_key(out, first, "tools");
        out.push(b'[');
        let mut first_tool = true;
        if let Some(fn_raw) = &fn_tools_bytes {
            let slice = fn_raw.as_slice();
            if !slice.is_empty() {
                out.extend_from_slice(slice);
                first_tool = false;
            }
        }
        for tool in &server_tools {
            if !first_tool {
                out.push(b',');
            }
            first_tool = false;
            serde_json::to_writer(&mut *out, tool)?;
        }
        out.push(b']');
        Ok(())
    };

    out.push(b'{');
    let mut first = true;
    if preserve {
        write_json_entry(&mut out, &mut first, "model", config.model.as_str())?;
        write_json_entry(&mut out, &mut first, "max_tokens", &config.max_tokens)?;
        if has_system {
            write_system(&mut out, &mut first);
        }
        write_messages(&mut out, &mut first);
        if has_tools {
            write_tools(&mut out, &mut first)?;
        }
        if let Some(tc) = &tool_choice {
            write_json_entry(&mut out, &mut first, "tool_choice", tc)?;
        }
        if let Some(t) = &temperature {
            write_json_entry(&mut out, &mut first, "temperature", t)?;
        }
        if let Some(p) = &top_p {
            write_json_entry(&mut out, &mut first, "top_p", p)?;
        }
        if let Some(k) = config.top_k {
            write_json_entry(&mut out, &mut first, "top_k", &k)?;
        }
        if let Some(stops) = stop_sequences {
            write_json_entry(&mut out, &mut first, "stop_sequences", stops)?;
        }
        if let Some(th) = &thinking {
            write_json_entry(&mut out, &mut first, "thinking", th)?;
        }
        if let Some(st) = service_tier {
            write_json_entry(&mut out, &mut first, "service_tier", st)?;
        }
        if let Some(md) = &metadata {
            write_json_entry(&mut out, &mut first, "metadata", md)?;
        }
        if let Some(c) = container {
            write_json_entry(&mut out, &mut first, "container", c)?;
        }
        if let Some(oc) = &output_config {
            write_json_entry(&mut out, &mut first, "output_config", oc)?;
        }
        if let Some(mcp) = &mcp_servers {
            write_json_entry(&mut out, &mut first, "mcp_servers", mcp)?;
        }
        write_json_entry(&mut out, &mut first, "stream", &config.streaming)?;
    } else {
        if let Some(c) = container {
            write_json_entry(&mut out, &mut first, "container", c)?;
        }
        write_json_entry(&mut out, &mut first, "max_tokens", &config.max_tokens)?;
        if let Some(mcp) = &mcp_servers {
            write_json_entry(&mut out, &mut first, "mcp_servers", mcp)?;
        }
        write_messages(&mut out, &mut first);
        if let Some(md) = &metadata {
            write_json_entry(&mut out, &mut first, "metadata", md)?;
        }
        write_json_entry(&mut out, &mut first, "model", config.model.as_str())?;
        if let Some(oc) = &output_config {
            write_json_entry(&mut out, &mut first, "output_config", oc)?;
        }
        if let Some(st) = service_tier {
            write_json_entry(&mut out, &mut first, "service_tier", st)?;
        }
        if let Some(stops) = stop_sequences {
            write_json_entry(&mut out, &mut first, "stop_sequences", stops)?;
        }
        write_json_entry(&mut out, &mut first, "stream", &config.streaming)?;
        if has_system {
            write_system(&mut out, &mut first);
        }
        if let Some(t) = &temperature {
            write_json_entry(&mut out, &mut first, "temperature", t)?;
        }
        if let Some(th) = &thinking {
            write_json_entry(&mut out, &mut first, "thinking", th)?;
        }
        if let Some(tc) = &tool_choice {
            write_json_entry(&mut out, &mut first, "tool_choice", tc)?;
        }
        if has_tools {
            write_tools(&mut out, &mut first)?;
        }
        if let Some(k) = config.top_k {
            write_json_entry(&mut out, &mut first, "top_k", &k)?;
        }
        if let Some(p) = &top_p {
            write_json_entry(&mut out, &mut first, "top_p", p)?;
        }
    }
    out.push(b'}');

    // Commit generational cache state only after encoding succeeds.
    if let Some(upgrades) = admitted_upgrades {
        for (slot_idx, insert_key, entry) in upgrades {
            cache.positions[slot_idx] = PositionSlot::Cached(entry);
            if let Some(key) = insert_key {
                cache.items_by_ptr.insert(key, slot_idx);
            }
        }
    }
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

    if !has_fn_tools {
        cache.tools.clear();
        cache.tools_bytes = 0;
        cache.toolset = None;
    } else if !toolset_hit {
        cache.tools = next_tools;
        cache.tools_bytes = next_tools_bytes;
        cache.toolset = next_toolset;
    } else {
        let toolset_cost = cache.toolset.as_ref().map_or(0, CachedToolset::cost);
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

    Ok(out)
}

fn write_json_key(out: &mut Vec<u8>, first: &mut bool, key: &str) {
    if !*first {
        out.push(b',');
    }
    *first = false;
    out.push(b'"');
    out.extend_from_slice(key.as_bytes());
    out.extend_from_slice(b"\":");
}

fn write_json_entry<V: Serialize + ?Sized>(
    out: &mut Vec<u8>,
    first: &mut bool,
    key: &str,
    value: &V,
) -> Result<(), BuildError> {
    write_json_key(out, first, key);
    serde_json::to_writer(out, value)?;
    Ok(())
}

fn write_message_blocks<'a>(
    out: &mut Vec<u8>,
    items: &[(usize, usize)],
    lookup_item_bytes: &impl Fn(usize) -> &'a [u8],
) {
    let mut first_block = true;
    for &(tx_idx, _) in items {
        let slice = lookup_item_bytes(tx_idx);
        if !slice.is_empty() {
            if !first_block {
                out.push(b',');
            }
            first_block = false;
            out.extend_from_slice(slice);
        }
    }
}

fn build_single_item_blocks(item: &Item) -> Result<Vec<AnthropicBlock<'_>>, BuildError> {
    match item.kind {
        ItemKind::System | ItemKind::Developer | ItemKind::Context => {
            let mut blocks = Vec::new();
            extend_system_blocks(&mut blocks, item)?;
            Ok(blocks)
        }
        ItemKind::User => build_user_content(&item.parts),
        ItemKind::Assistant => build_assistant_content(&item.parts),
        ItemKind::Tool => build_tool_result_blocks(&item.parts),
        ItemKind::Notification => Ok(vec![build_notification_block(&item.parts)?]),
    }
}

fn encode_blocks_fragment(blocks: &[AnthropicBlock<'_>]) -> Result<Vec<u8>, BuildError> {
    if blocks.is_empty() {
        return Ok(Vec::new());
    }
    let mut buf = Vec::new();
    for (i, block) in blocks.iter().enumerate() {
        if i > 0 {
            buf.push(b',');
        }
        serde_json::to_writer(&mut buf, block)?;
    }
    Ok(buf)
}

fn resolve_last_block_in_items(items: &[(usize, usize)]) -> Option<(usize, usize)> {
    items
        .iter()
        .rev()
        .find_map(|&(tx_idx, count)| (count > 0).then(|| (tx_idx, count - 1)))
}

fn resolve_block_at_offset(items: &[(usize, usize)], mut offset: usize) -> Option<(usize, usize)> {
    for &(tx_idx, count) in items {
        if offset < count {
            return Some((tx_idx, offset));
        }
        offset -= count;
    }
    None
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

#[cfg(test)]
enum Message<'a> {
    User { content: Vec<AnthropicBlock<'a>> },
    Assistant { content: Vec<AnthropicBlock<'a>> },
}

#[cfg(test)]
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
#[cfg(test)]
fn append_user_message<'a>(messages: &mut Vec<Message<'a>>, mut content: Vec<AnthropicBlock<'a>>) {
    if let Some(Message::User { content: prev }) = messages.last_mut() {
        prev.append(&mut content);
    } else {
        messages.push(Message::User { content });
    }
}

// --- Prompt cache mapping ---

#[cfg(test)]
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

#[cfg(test)]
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

#[cfg(test)]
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

    #[test]
    fn cached_encoding_matches_uncached_across_growing_sessions_breakpoints_and_compaction() {
        let tool_a = Arc::new(ToolSpec::new(
            ToolName::new("read_file"),
            "Read a file",
            json!({"type": "object", "properties": {"path": {"type": "string"}}}),
        ));
        let tool_b = Arc::new(ToolSpec::new(
            ToolName::new("search"),
            "Search code",
            json!({"type": "object", "properties": {"q": {"type": "string"}}}),
        ));
        let tools_one: Arc<[Arc<ToolSpec>]> = Arc::from([Arc::clone(&tool_a)]);
        let tools_two: Arc<[Arc<ToolSpec>]> = Arc::from([Arc::clone(&tool_a), Arc::clone(&tool_b)]);

        let config = cfg();
        let mut cache = WireFragmentCache::default();

        let shared_user = Arc::new(Item::text(ItemKind::User, "Repeated prompt"));
        let mut tx: Vec<Arc<Item>> = vec![
            Arc::new(Item::text(ItemKind::System, "System instructions.")),
            Arc::clone(&shared_user),
        ];

        // Turn 1: automatic cache + 1 tool
        let req1 = TurnRequest {
            session_id: SessionId::new("s"),
            turn_id: TurnId::new("t1"),
            transcript: tx.clone(),
            available_tools: Arc::clone(&tools_one),
            cache: Some(PromptCacheRequest::automatic()),
            metadata: MetadataMap::new(),
        };
        assert_eq!(
            encode_request_bytes_cached(&config, &req1, &mut cache).unwrap(),
            encode_request_bytes(&config, &req1).unwrap()
        );
        // Item 1 was overridden by Automatic caching on cold turn 1, so only
        // item 0 staged plain bytes while both transcript positions are tracked.
        assert_eq!(cache.cached_item_count(), 1);
        assert_eq!(cache.cached_position_count(), 2);

        // Turn 2: append assistant tool call, tool result, notification, and
        // duplicate Arc<Item> user prompt (coalesced into one user message)
        // with explicit breakpoints including ToolsEnd and TranscriptPartEnd.
        tx.push(Arc::new(Item::new(
            ItemKind::Assistant,
            vec![
                Part::Text(TextPart::new("Reading file.")),
                Part::ToolCall(ToolCallPart::new(
                    "call-1",
                    "read_file",
                    json!({"path": "src/lib.rs"}),
                )),
            ],
        )));
        tx.push(Arc::new(Item::new(
            ItemKind::Tool,
            vec![Part::ToolResult(ToolResultPart::success(
                "call-1",
                ToolOutput::text("pub fn ok() {}"),
            ))],
        )));
        tx.push(Arc::new(Item::text(ItemKind::Notification, "updated")));
        tx.push(Arc::clone(&shared_user));

        let req2 = TurnRequest {
            session_id: SessionId::new("s"),
            turn_id: TurnId::new("t2"),
            transcript: tx.clone(),
            available_tools: Arc::clone(&tools_two),
            cache: Some(
                PromptCacheRequest::explicit(vec![
                    PromptCacheBreakpoint::ToolsEnd,
                    PromptCacheBreakpoint::TranscriptItemEnd { index: 1 },
                    PromptCacheBreakpoint::TranscriptPartEnd {
                        item_index: 2,
                        part_index: 2,
                    },
                ])
                .with_retention(PromptCacheRetention::Extended),
            ),
            metadata: MetadataMap::new(),
        };
        assert_eq!(
            encode_request_bytes_cached(&config, &req2, &mut cache).unwrap(),
            encode_request_bytes(&config, &req2).unwrap()
        );
        // Appended cleanly with zero index rebuilds; slot 1 upgraded in-place.
        assert_eq!(cache.cached_position_count(), 6);
        assert_eq!(cache.index_rebuilds, 0);

        // Turn 3: mutate via Arc::make_mut and compact transcript -> old items pruned
        Arc::make_mut(&mut tx[0]).parts = vec![Part::Text(TextPart::new("Updated system"))];
        tx.truncate(3);
        let req3 = TurnRequest {
            session_id: SessionId::new("s"),
            turn_id: TurnId::new("t3"),
            transcript: tx,
            available_tools: Arc::clone(&tools_two),
            cache: Some(PromptCacheRequest::automatic()),
            metadata: MetadataMap::new(),
        };
        assert_eq!(
            encode_request_bytes_cached(&config, &req3, &mut cache).unwrap(),
            encode_request_bytes(&config, &req3).unwrap()
        );
        assert_eq!(cache.cached_position_count(), 3);
    }

    #[test]
    fn cached_encoder_preserves_plain_toolset_across_tools_end_and_bounds_budget() {
        let tools: Arc<[Arc<ToolSpec>]> = Arc::from([Arc::new(ToolSpec::new(
            ToolName::new("lookup"),
            "Lookup",
            json!({"type": "object"}),
        ))]);
        let config = cfg();

        // Temporary ToolsEnd marker preserves an existing valid plain toolset.
        let mut cache = WireFragmentCache::default();
        let plain_req = TurnRequest {
            session_id: SessionId::new("s"),
            turn_id: TurnId::new("t1"),
            transcript: vec![Arc::new(Item::text(ItemKind::User, "hello"))],
            available_tools: Arc::clone(&tools),
            cache: None,
            metadata: MetadataMap::new(),
        };
        let marked_req = TurnRequest {
            session_id: SessionId::new("s"),
            turn_id: TurnId::new("t2"),
            transcript: plain_req.transcript.clone(),
            available_tools: Arc::clone(&tools),
            cache: Some(PromptCacheRequest::explicit(vec![
                PromptCacheBreakpoint::ToolsEnd,
            ])),
            metadata: MetadataMap::new(),
        };
        encode_request_bytes_cached(&config, &plain_req, &mut cache).unwrap();
        assert!(cache.toolset.is_some());
        encode_request_bytes_cached(&config, &marked_req, &mut cache).unwrap();
        assert!(cache.toolset.is_some());

        // Tool admission budgets against actually retained items (not rejected oversized ones).
        let req_budget = TurnRequest {
            session_id: SessionId::new("s"),
            turn_id: TurnId::new("t3"),
            transcript: vec![
                Arc::new(Item::text(ItemKind::User, "a".repeat(1200))),
                Arc::new(Item::text(ItemKind::User, "b".repeat(800))),
            ],
            available_tools: Arc::clone(&tools),
            cache: None,
            metadata: MetadataMap::new(),
        };
        let mut budget_cache = WireFragmentCache::with_limits(2100, 32);
        encode_request_bytes_cached(&config, &req_budget, &mut budget_cache).unwrap();
        assert!(budget_cache.toolset.is_some());
    }
}
