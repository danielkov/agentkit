use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::Write as _;
use std::sync::{Arc, Weak};

use agentkit_core::{Item, ItemKind, Part, PartKind, ToolOutput};
use agentkit_loop::{LoopError, PromptCacheMode, PromptCacheStrategy, TurnRequest};
use agentkit_tools_core::ToolSpec;
use serde::Serialize;
use serde_json::{Map, Value};
use thiserror::Error;

use crate::config::{GeminiConfig, OutputFormat};
use crate::media::{file_to_part, media_to_part};

/// Internal error produced while building a Gemini request body.
#[derive(Debug, Error)]
pub(crate) enum BuildError {
    #[error("unsupported content part {part_kind:?} on role {role:?}")]
    UnsupportedPart { role: ItemKind, part_kind: PartKind },
    #[error("unsupported data reference: {0}")]
    UnsupportedDataRef(String),
    #[error("serialization error: {0}")]
    Serialize(#[from] serde_json::Error),
    #[error("tool result for call_id {0:?} has no matching function name in transcript")]
    MissingToolName(String),
    #[error("{0}")]
    CacheViolation(String),
}

impl From<BuildError> for LoopError {
    fn from(error: BuildError) -> Self {
        LoopError::Unsupported(error.to_string())
    }
}

#[derive(Clone, Copy)]
struct CallOrigin<'a> {
    name: &'a str,
    has_provider_id: bool,
    batch_id: usize,
    call_index: usize,
}

#[derive(Serialize)]
struct SystemTextPart<'a> {
    text: Cow<'a, str>,
}

#[cfg(test)]
#[derive(Serialize)]
struct SystemInstructionWire<'a> {
    parts: Vec<SystemTextPart<'a>>,
}

#[cfg(test)]
#[derive(Serialize)]
#[serde(untagged)]
enum GeminiToolEntry<'a> {
    Declarations {
        #[serde(rename = "functionDeclarations")]
        function_declarations: Vec<FunctionDeclaration<'a>>,
    },
    Server(Value),
}

struct CallArgs<'a>(&'a Value);

impl Serialize for CallArgs<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        match self.0 {
            Value::Object(_) => self.0.serialize(serializer),
            Value::Null => {
                let map = serializer.serialize_map(Some(0))?;
                map.end()
            }
            other => {
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry("input", other)?;
                map.end()
            }
        }
    }
}

#[derive(Serialize)]
struct FunctionCallBody<'a> {
    name: &'a str,
    args: CallArgs<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<&'a str>,
}

enum ToolResponsePayload<'a> {
    KeyedText {
        key: &'static str,
        text: Cow<'a, str>,
    },
    KeyedValue {
        key: &'static str,
        value: &'a Value,
    },
    RawObject(&'a Value),
}

impl Serialize for ToolResponsePayload<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        match self {
            Self::KeyedText { key, text } => {
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry(key, text.as_ref())?;
                map.end()
            }
            Self::KeyedValue { key, value } => {
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry(key, value)?;
                map.end()
            }
            Self::RawObject(value) => value.serialize(serializer),
        }
    }
}

#[derive(Serialize)]
struct FunctionResponseBody<'a> {
    name: &'a str,
    response: ToolResponsePayload<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<&'a str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    parts: Vec<Value>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum GeminiPart<'a> {
    Text {
        #[serde(skip_serializing_if = "Option::is_none")]
        thought: Option<bool>,
        text: Cow<'a, str>,
        #[serde(rename = "thoughtSignature", skip_serializing_if = "Option::is_none")]
        thought_signature: Option<&'a str>,
    },
    ThoughtOnly {
        thought: bool,
        #[serde(rename = "thoughtSignature")]
        thought_signature: &'a str,
    },
    FunctionCall {
        #[serde(rename = "functionCall")]
        function_call: FunctionCallBody<'a>,
        #[serde(rename = "thoughtSignature", skip_serializing_if = "Option::is_none")]
        thought_signature: Option<&'a str>,
    },
    FunctionResponse {
        #[serde(rename = "functionResponse")]
        function_response: FunctionResponseBody<'a>,
    },
    Raw(Value),
}

impl<'a> GeminiPart<'a> {
    fn text(text: impl Into<Cow<'a, str>>) -> Self {
        Self::Text {
            thought: None,
            text: text.into(),
            thought_signature: None,
        }
    }
}

#[cfg(test)]
#[derive(Serialize)]
struct ContentMessageWire<'a> {
    role: &'static str,
    parts: Vec<GeminiPart<'a>>,
}

#[cfg(test)]
#[derive(Serialize)]
struct GeminiWireRequest<'a> {
    #[serde(rename = "cachedContent", skip_serializing_if = "Option::is_none")]
    cached_content: Option<&'a str>,
    #[serde(rename = "systemInstruction", skip_serializing_if = "Option::is_none")]
    system_instruction: Option<SystemInstructionWire<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<GeminiToolEntry<'a>>,
    #[serde(rename = "toolConfig", skip_serializing_if = "Option::is_none")]
    tool_config: Option<Map<String, Value>>,
    contents: Vec<ContentMessageWire<'a>>,
    #[serde(rename = "safetySettings", skip_serializing_if = "Vec::is_empty")]
    safety_settings: Vec<Value>,
    #[serde(rename = "generationConfig", skip_serializing_if = "Option::is_none")]
    generation_config: Option<Map<String, Value>>,
}

#[cfg(test)]
fn build_wire_request<'a>(
    config: &'a GeminiConfig,
    request: &'a TurnRequest,
) -> Result<GeminiWireRequest<'a>, BuildError> {
    validate_prompt_cache(request)?;

    let cache_disabled = matches!(
        request.cache.as_ref().map(|c| c.mode),
        Some(PromptCacheMode::Disabled)
    );
    let active_cached_content = if cache_disabled {
        None
    } else {
        config.cached_content.as_deref()
    };

    if active_cached_content.is_some()
        && (!config.server_tools.is_empty() || config.tool_choice.is_some())
    {
        return Err(BuildError::CacheViolation(
            "cannot combine cachedContent with live server_tools or tool_choice; define tool declarations and toolConfig in the cached content resource".into(),
        ));
    }

    // Track call_id -> CallOrigin from assistant tool calls so subsequent Tool
    // items can populate Gemini's required `functionResponse.name` and restore
    // parallel invocation order.
    let mut call_lookup: HashMap<&'a str, CallOrigin<'a>> = HashMap::new();
    let mut next_batch_id: usize = 0;
    let mut system_parts: Vec<SystemTextPart<'a>> = Vec::new();
    let mut contents: Vec<ContentMessage<'a>> = Vec::new();

    for item in &request.transcript {
        match item.kind {
            ItemKind::System | ItemKind::Developer | ItemKind::Context => {
                extend_system_parts(&mut system_parts, item)?;
            }
            ItemKind::User => {
                let parts = build_user_parts(&item.parts)?;
                append_content(
                    &mut contents,
                    "user",
                    parts.into_iter().map(ContentPart::plain).collect(),
                );
            }
            ItemKind::Assistant => {
                let mut call_index: usize = 0;
                let batch_id = next_batch_id;
                for part in &item.parts {
                    if let Part::ToolCall(call) = part {
                        let has_provider_id = call
                            .metadata
                            .get("gemini.has_call_id")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        call_lookup.insert(
                            call.id.as_str(),
                            CallOrigin {
                                name: call.name.as_str(),
                                has_provider_id,
                                batch_id,
                                call_index,
                            },
                        );
                        call_index += 1;
                    }
                }
                if call_index > 0 {
                    next_batch_id += 1;
                }
                let parts = build_model_parts(&item.parts)?;
                if !parts.is_empty() {
                    append_content(
                        &mut contents,
                        "model",
                        parts.into_iter().map(ContentPart::plain).collect(),
                    );
                }
            }
            ItemKind::Tool => {
                let parts = build_tool_response_parts(&item.parts, &call_lookup)?;
                append_content(&mut contents, "user", parts);
            }
            ItemKind::Notification => {
                let part = build_notification_part(&item.parts)?;
                append_content(&mut contents, "user", vec![ContentPart::plain(part)]);
            }
        }
    }

    let mut cached_content = None;
    let mut system_instruction = None;
    let mut tools: Vec<GeminiToolEntry<'a>> = Vec::new();
    let mut tool_config_out = None;

    // When explicit `cachedContent` is active, verify that transcript system
    // instructions and live function declarations match what the cache owns in
    // both directions before omitting those wire fields.
    if let Some(cached) = active_cached_content {
        let system_matches = system_parts.len() == config.cached_system_instructions.len()
            && system_parts
                .iter()
                .zip(&config.cached_system_instructions)
                .all(|(part, expected)| part.text.as_ref() == expected.as_str());
        if !system_matches {
            return Err(BuildError::CacheViolation(
                "transcript system/developer/context instructions do not match cached_system_instructions; update cached_system_instructions or disable caching for this turn".into(),
            ));
        }
        let live_tools: BTreeSet<&str> = request
            .available_tools
            .iter()
            .map(|spec| spec.name.0.as_str())
            .collect();
        let mut uncovered = Vec::new();
        let mut schema_mismatches = Vec::new();
        for spec in request.available_tools.iter() {
            let name = spec.name.0.as_str();
            match config.cached_tools.get(name) {
                None => uncovered.push(name),
                Some(cached_spec)
                    if FunctionDeclaration::from_spec(spec)
                        != FunctionDeclaration::from_spec(cached_spec) =>
                {
                    schema_mismatches.push(name);
                }
                Some(_) => {}
            }
        }
        if !uncovered.is_empty() {
            return Err(BuildError::CacheViolation(format!(
                "cannot attach cachedContent with live tools not declared in cached_tools: {}",
                uncovered.join(", ")
            )));
        }
        if !schema_mismatches.is_empty() {
            return Err(BuildError::CacheViolation(format!(
                "cannot attach cachedContent because tool declarations differ from cached_tools: {}",
                schema_mismatches.join(", ")
            )));
        }
        if !config.allow_unadvertised_cached_tools {
            let unavailable: Vec<&str> = config
                .cached_tools
                .keys()
                .map(String::as_str)
                .filter(|name| !live_tools.contains(name))
                .collect();
            if !unavailable.is_empty() {
                return Err(BuildError::CacheViolation(format!(
                    "cannot attach cachedContent advertising functions unavailable in this turn: {} (set with_unadvertised_cached_tools(true) if backed by dispatch-only tools)",
                    unavailable.join(", ")
                )));
            }
        }
        cached_content = Some(cached);
    } else {
        if !system_parts.is_empty() {
            system_instruction = Some(SystemInstructionWire {
                parts: system_parts,
            });
        }

        // Tools: function declarations + built-in Gemini server tools
        if !request.available_tools.is_empty() {
            let declarations = request
                .available_tools
                .iter()
                .map(|spec| FunctionDeclaration::from_spec(spec))
                .collect();
            tools.push(GeminiToolEntry::Declarations {
                function_declarations: declarations,
            });
        }
        for server_tool in &config.server_tools {
            tools.push(GeminiToolEntry::Server(server_tool.to_json()));
        }

        let mixed_tools = !request.available_tools.is_empty() && !config.server_tools.is_empty();
        let mut tool_config = match &config.tool_choice {
            Some(choice) => choice.to_json().as_object().cloned().unwrap_or_default(),
            None => Map::new(),
        };
        if mixed_tools {
            tool_config.insert("includeServerSideToolInvocations".into(), Value::Bool(true));
        }
        if !tool_config.is_empty() {
            tool_config_out = Some(tool_config);
        }
    }

    let contents = contents
        .into_iter()
        .map(ContentMessage::into_wire)
        .collect();
    let safety_settings = config.safety_settings.iter().map(|s| s.to_json()).collect();
    let generation_config = build_generation_config(config);

    Ok(GeminiWireRequest {
        cached_content,
        system_instruction,
        tools,
        tool_config: tool_config_out,
        contents,
        safety_settings,
        generation_config: (!generation_config.is_empty()).then_some(generation_config),
    })
}

struct BoundedRequestWriter {
    buf: Vec<u8>,
    limit: usize,
    exceeded: bool,
}

impl std::io::Write for BoundedRequestWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if self.buf.len().saturating_add(data.len()) > self.limit {
            self.exceeded = true;
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "request byte limit exceeded",
            ));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

pub(crate) enum EncodeBytesError {
    Build(BuildError),
    TooLarge,
}

/// Encodes the Gemini request directly to JSON bytes while enforcing
/// `max_request_bytes` without building an intermediate `serde_json::Value` tree.
#[cfg(test)]
pub(crate) fn encode_request_bytes(
    config: &GeminiConfig,
    request: &TurnRequest,
    max_request_bytes: usize,
) -> Result<Vec<u8>, EncodeBytesError> {
    let wire = build_wire_request(config, request).map_err(EncodeBytesError::Build)?;
    let mut writer = BoundedRequestWriter {
        buf: Vec::new(),
        limit: max_request_bytes,
        exceeded: false,
    };
    match serde_json::to_writer(&mut writer, &wire) {
        Ok(()) => Ok(writer.buf),
        Err(_) if writer.exceeded => Err(EncodeBytesError::TooLarge),
        Err(err) => Err(EncodeBytesError::Build(BuildError::Serialize(err))),
    }
}

const MAX_CACHE_BYTES: usize = 16 * 1024 * 1024;
const MAX_CACHED_ITEMS: usize = 8_192;
const ENTRY_OVERHEAD_BYTES: usize = 128;

#[derive(Clone)]
struct CachedPlainItem {
    weak: Weak<Item>,
    /// Comma-joined JSON representations of `SystemTextPart` (for system
    /// items) or `GeminiPart` (for user/notification/assistant items).
    bytes: Arc<[u8]>,
}

#[derive(Clone)]
struct CachedToolPart {
    resolved_name: Box<str>,
    resolved_has_id: bool,
    bytes: Arc<[u8]>,
}

#[derive(Clone)]
struct CachedToolItem {
    weak: Weak<Item>,
    parts: Vec<CachedToolPart>,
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
    /// Complete JSON object bytes: `{"functionDeclarations":[...]}`.
    bytes: Arc<[u8]>,
}

impl CachedToolset {
    fn cost(&self) -> usize {
        ENTRY_OVERHEAD_BYTES.saturating_add(self.bytes.len())
    }
}

#[derive(Clone)]
enum CachedGeminiItem {
    Plain(CachedPlainItem),
    Tool(CachedToolItem),
}

impl CachedGeminiItem {
    fn weak(&self) -> &Weak<Item> {
        match self {
            Self::Plain(p) => &p.weak,
            Self::Tool(t) => &t.weak,
        }
    }

    /// Computes the incremental memory cost of retaining `self`, deduplicating
    /// only `Arc<[u8]>` buffers already present in `seen_buffers` while always
    /// charging per-slot overhead and separately owned metadata.
    fn incremental_cost(&self, seen_buffers: &HashSet<usize>) -> usize {
        let mut cost = ENTRY_OVERHEAD_BYTES;
        match self {
            Self::Plain(p) => {
                let ptr = Arc::as_ptr(&p.bytes) as *const () as usize;
                if !seen_buffers.contains(&ptr) {
                    cost = cost.saturating_add(p.bytes.len());
                }
            }
            Self::Tool(t) => {
                for part in &t.parts {
                    cost = cost
                        .saturating_add(std::mem::size_of::<CachedToolPart>())
                        .saturating_add(part.resolved_name.len());
                    let ptr = Arc::as_ptr(&part.bytes) as *const () as usize;
                    if !seen_buffers.contains(&ptr) {
                        cost = cost.saturating_add(part.bytes.len());
                    }
                }
            }
        }
        cost
    }

    fn record_buffers(&self, seen_buffers: &mut HashSet<usize>) {
        match self {
            Self::Plain(p) => {
                seen_buffers.insert(Arc::as_ptr(&p.bytes) as *const () as usize);
            }
            Self::Tool(t) => {
                for part in &t.parts {
                    seen_buffers.insert(Arc::as_ptr(&part.bytes) as *const () as usize);
                }
            }
        }
    }
}

#[derive(Clone)]
enum PositionSlot {
    Cached(CachedGeminiItem),
    /// Transcript-aligned placeholder for intentionally uncached positions
    /// (e.g. system items under `cachedContent` or oversized items) so later
    /// turns keep append-only prefix matching across gaps.
    Skipped(Weak<Item>),
}

impl PositionSlot {
    fn weak(&self) -> &Weak<Item> {
        match self {
            Self::Cached(c) => c.weak(),
            Self::Skipped(w) => w,
        }
    }
}

/// Session-scoped bounded cache of pre-encoded Gemini UTF-8 JSON wire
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

struct ContentPartBytes {
    bytes: Arc<[u8]>,
    tool_order: Option<(usize, usize)>,
}

struct ContentMessageCached {
    role: &'static str,
    parts: Vec<ContentPartBytes>,
}

impl ContentMessageCached {
    fn sort_tool_runs(&mut self) {
        let mut i = 0;
        while i < self.parts.len() {
            if self.parts[i].tool_order.is_some() {
                let start = i;
                while i < self.parts.len() && self.parts[i].tool_order.is_some() {
                    i += 1;
                }
                self.parts[start..i].sort_by_key(|p| p.tool_order.unwrap());
            } else {
                i += 1;
            }
        }
    }
}

fn append_cached_single(
    contents: &mut Vec<ContentMessageCached>,
    role: &'static str,
    part: ContentPartBytes,
) {
    if let Some(last) = contents.last_mut()
        && last.role == role
    {
        last.parts.push(part);
        return;
    }
    contents.push(ContentMessageCached {
        role,
        parts: vec![part],
    });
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

fn write_raw(writer: &mut BoundedRequestWriter, data: &[u8]) -> Result<(), EncodeBytesError> {
    match writer.write_all(data) {
        Ok(()) => Ok(()),
        Err(_) if writer.exceeded => Err(EncodeBytesError::TooLarge),
        Err(err) => Err(EncodeBytesError::Build(BuildError::Serialize(
            serde_json::Error::io(err),
        ))),
    }
}

fn write_key(
    writer: &mut BoundedRequestWriter,
    first: &mut bool,
    key: &str,
) -> Result<(), EncodeBytesError> {
    if !*first {
        write_raw(writer, b",")?;
    }
    *first = false;
    write_raw(writer, b"\"")?;
    write_raw(writer, key.as_bytes())?;
    write_raw(writer, b"\":")
}

fn write_entry<V: Serialize + ?Sized>(
    writer: &mut BoundedRequestWriter,
    first: &mut bool,
    key: &str,
    value: &V,
) -> Result<(), EncodeBytesError> {
    write_key(writer, first, key)?;
    match serde_json::to_writer(&mut *writer, value) {
        Ok(()) => Ok(()),
        Err(_) if writer.exceeded => Err(EncodeBytesError::TooLarge),
        Err(err) => Err(EncodeBytesError::Build(BuildError::Serialize(err))),
    }
}

fn charge_wire_budget(remaining: &mut usize, bytes: usize) -> Result<(), EncodeBytesError> {
    match remaining.checked_sub(bytes) {
        Some(next) => {
            *remaining = next;
            Ok(())
        }
        None => Err(EncodeBytesError::TooLarge),
    }
}

fn encode_parts_fragment_bounded<T: Serialize>(
    parts: &[T],
    remaining_wire_budget: &mut usize,
) -> Result<Vec<u8>, EncodeBytesError> {
    if parts.is_empty() {
        return Ok(Vec::new());
    }
    let mut writer = BoundedRequestWriter {
        buf: Vec::new(),
        limit: *remaining_wire_budget,
        exceeded: false,
    };
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            write_raw(&mut writer, b",")?;
        }
        match serde_json::to_writer(&mut writer, part) {
            Ok(()) => {}
            Err(_) if writer.exceeded => return Err(EncodeBytesError::TooLarge),
            Err(err) => return Err(EncodeBytesError::Build(BuildError::Serialize(err))),
        }
    }
    *remaining_wire_budget = remaining_wire_budget.saturating_sub(writer.buf.len());
    Ok(writer.buf)
}

fn encode_single_bounded<T: Serialize>(
    value: &T,
    remaining_wire_budget: &mut usize,
) -> Result<Vec<u8>, EncodeBytesError> {
    let mut writer = BoundedRequestWriter {
        buf: Vec::new(),
        limit: *remaining_wire_budget,
        exceeded: false,
    };
    match serde_json::to_writer(&mut writer, value) {
        Ok(()) => {
            *remaining_wire_budget = remaining_wire_budget.saturating_sub(writer.buf.len());
            Ok(writer.buf)
        }
        Err(_) if writer.exceeded => Err(EncodeBytesError::TooLarge),
        Err(err) => Err(EncodeBytesError::Build(BuildError::Serialize(err))),
    }
}

/// Encodes the Gemini request directly to JSON bytes while reusing cached
/// per-item part fragments and tool declarations across turns of the same
/// session, enforcing `max_request_bytes` both while staging fragments and
/// during final envelope emission.
///
/// Output is byte-for-byte identical to [`encode_request_bytes`].
pub(crate) fn encode_request_bytes_cached(
    config: &GeminiConfig,
    request: &TurnRequest,
    max_request_bytes: usize,
    cache: &mut WireFragmentCache,
) -> Result<Vec<u8>, EncodeBytesError> {
    validate_prompt_cache(request).map_err(EncodeBytesError::Build)?;

    let cache_disabled = matches!(
        request.cache.as_ref().map(|c| c.mode),
        Some(PromptCacheMode::Disabled)
    );
    let active_cached_content = if cache_disabled {
        None
    } else {
        config.cached_content.as_deref()
    };

    if active_cached_content.is_some()
        && (!config.server_tools.is_empty() || config.tool_choice.is_some())
    {
        return Err(EncodeBytesError::Build(BuildError::CacheViolation(
            "cannot combine cachedContent with live server_tools or tool_choice; define tool declarations and toolConfig in the cached content resource".into(),
        )));
    }

    // Track remaining wire budget during staging so oversized turns stop
    // serializing immediately instead of staging unbounded copies.
    // Account for minimum envelope `{"contents":[]}` (15 bytes).
    let mut remaining_wire_budget = max_request_bytes;
    charge_wire_budget(&mut remaining_wire_budget, 15)?;

    // Match unchanged transcript-aligned prefix in O(prefix_len) pointer
    // comparisons, preserving append-only matching across Skipped gaps (including
    // system items under `cachedContent` and oversized items).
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
    let mut append_only = prefix_len == cache.positions.len();

    // Per-transcript-index resolved entry (`None` for intentionally uncached
    // system items under `cachedContent`).
    let mut resolved_items: Vec<Option<CachedGeminiItem>> = vec![None; request.transcript.len()];
    let mut newly_encoded_by_ptr: HashMap<usize, usize> = HashMap::new();

    type ResolvedToolCall<'a> = (&'a str, bool, Option<(usize, usize)>);
    let mut call_lookup: HashMap<&str, CallOrigin<'_>> =
        HashMap::with_capacity(request.transcript.len() / 2);
    let mut resolved: Vec<ResolvedToolCall<'_>> = Vec::new();
    let mut next_batch_id: usize = 0;
    let mut system_parts_raw: Vec<Arc<[u8]>> = Vec::new();
    let mut system_parts_check: Vec<SystemTextPart<'_>> = Vec::new();
    let mut contents: Vec<ContentMessageCached> = Vec::with_capacity(request.transcript.len());
    let mut content_bytes_est = 0usize;

    fn find_plain<'a>(
        cache: &'a WireFragmentCache,
        prefix_len: usize,
        tx_idx: usize,
        key: usize,
        item: &Arc<Item>,
        resolved_items: &'a [Option<CachedGeminiItem>],
        newly_encoded_by_ptr: &HashMap<usize, usize>,
    ) -> Option<&'a CachedPlainItem> {
        if tx_idx < prefix_len
            && let PositionSlot::Cached(CachedGeminiItem::Plain(p)) = &cache.positions[tx_idx]
        {
            return Some(p);
        }
        if let Some(&slot_idx) = cache.items_by_ptr.get(&key)
            && let PositionSlot::Cached(CachedGeminiItem::Plain(p)) = &cache.positions[slot_idx]
            && weak_matches(&p.weak, item)
        {
            return Some(p);
        }
        if let Some(&prev_tx) = newly_encoded_by_ptr.get(&key)
            && let Some(CachedGeminiItem::Plain(p)) = &resolved_items[prev_tx]
            && weak_matches(&p.weak, item)
        {
            return Some(p);
        }
        None
    }

    for (tx_idx, item) in request.transcript.iter().enumerate() {
        let key = Arc::as_ptr(item) as usize;
        match item.kind {
            ItemKind::System | ItemKind::Developer | ItemKind::Context => {
                if active_cached_content.is_some() {
                    extend_system_parts(&mut system_parts_check, item)
                        .map_err(EncodeBytesError::Build)?;
                    // If a previously cached system item is now skipped under
                    // `cachedContent`, rebuild positions so its cached payload
                    // is dropped rather than retained unused.
                    if tx_idx < prefix_len
                        && matches!(cache.positions[tx_idx], PositionSlot::Cached(_))
                    {
                        append_only = false;
                    }
                } else {
                    let bytes = if let Some(hit) = find_plain(
                        cache,
                        prefix_len,
                        tx_idx,
                        key,
                        item,
                        &resolved_items,
                        &newly_encoded_by_ptr,
                    ) {
                        charge_wire_budget(&mut remaining_wire_budget, hit.bytes.len())?;
                        let b = Arc::clone(&hit.bytes);
                        if !append_only || tx_idx >= prefix_len {
                            resolved_items[tx_idx] = Some(CachedGeminiItem::Plain(hit.clone()));
                        }
                        b
                    } else {
                        if tx_idx < prefix_len
                            && matches!(cache.positions[tx_idx], PositionSlot::Skipped(_))
                        {
                            append_only = false;
                        }
                        let mut parts = Vec::new();
                        extend_system_parts(&mut parts, item).map_err(EncodeBytesError::Build)?;
                        let encoded =
                            encode_parts_fragment_bounded(&parts, &mut remaining_wire_budget)?;
                        let entry = CachedPlainItem {
                            weak: Arc::downgrade(item),
                            bytes: Arc::from(encoded),
                        };
                        let out_bytes = Arc::clone(&entry.bytes);
                        resolved_items[tx_idx] = Some(CachedGeminiItem::Plain(entry));
                        newly_encoded_by_ptr.entry(key).or_insert(tx_idx);
                        out_bytes
                    };
                    if !bytes.is_empty() {
                        content_bytes_est = content_bytes_est.saturating_add(bytes.len() + 1);
                        system_parts_raw.push(bytes);
                    }
                }
            }
            ItemKind::User | ItemKind::Notification => {
                let bytes = if let Some(hit) = find_plain(
                    cache,
                    prefix_len,
                    tx_idx,
                    key,
                    item,
                    &resolved_items,
                    &newly_encoded_by_ptr,
                ) {
                    charge_wire_budget(&mut remaining_wire_budget, hit.bytes.len())?;
                    let b = Arc::clone(&hit.bytes);
                    if !append_only || tx_idx >= prefix_len {
                        resolved_items[tx_idx] = Some(CachedGeminiItem::Plain(hit.clone()));
                    }
                    b
                } else {
                    let encoded = if item.kind == ItemKind::User {
                        let parts =
                            build_user_parts(&item.parts).map_err(EncodeBytesError::Build)?;
                        encode_parts_fragment_bounded(&parts, &mut remaining_wire_budget)?
                    } else {
                        let part = build_notification_part(&item.parts)
                            .map_err(EncodeBytesError::Build)?;
                        encode_single_bounded(&part, &mut remaining_wire_budget)?
                    };
                    let entry = CachedPlainItem {
                        weak: Arc::downgrade(item),
                        bytes: Arc::from(encoded),
                    };
                    let out_bytes = Arc::clone(&entry.bytes);
                    resolved_items[tx_idx] = Some(CachedGeminiItem::Plain(entry));
                    newly_encoded_by_ptr.entry(key).or_insert(tx_idx);
                    out_bytes
                };
                if !bytes.is_empty() {
                    content_bytes_est = content_bytes_est.saturating_add(bytes.len() + 1);
                    append_cached_single(
                        &mut contents,
                        "user",
                        ContentPartBytes {
                            bytes,
                            tool_order: None,
                        },
                    );
                }
            }
            ItemKind::Assistant => {
                let mut call_index: usize = 0;
                let batch_id = next_batch_id;
                for part in &item.parts {
                    if let Part::ToolCall(call) = part {
                        let has_provider_id = call
                            .metadata
                            .get("gemini.has_call_id")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        call_lookup.insert(
                            call.id.as_str(),
                            CallOrigin {
                                name: call.name.as_str(),
                                has_provider_id,
                                batch_id,
                                call_index,
                            },
                        );
                        call_index += 1;
                    }
                }
                if call_index > 0 {
                    next_batch_id += 1;
                }

                let bytes = if let Some(hit) = find_plain(
                    cache,
                    prefix_len,
                    tx_idx,
                    key,
                    item,
                    &resolved_items,
                    &newly_encoded_by_ptr,
                ) {
                    charge_wire_budget(&mut remaining_wire_budget, hit.bytes.len())?;
                    let b = Arc::clone(&hit.bytes);
                    if !append_only || tx_idx >= prefix_len {
                        resolved_items[tx_idx] = Some(CachedGeminiItem::Plain(hit.clone()));
                    }
                    b
                } else {
                    let parts = build_model_parts(&item.parts).map_err(EncodeBytesError::Build)?;
                    let encoded =
                        encode_parts_fragment_bounded(&parts, &mut remaining_wire_budget)?;
                    let entry = CachedPlainItem {
                        weak: Arc::downgrade(item),
                        bytes: Arc::from(encoded),
                    };
                    let out_bytes = Arc::clone(&entry.bytes);
                    resolved_items[tx_idx] = Some(CachedGeminiItem::Plain(entry));
                    newly_encoded_by_ptr.entry(key).or_insert(tx_idx);
                    out_bytes
                };
                if !bytes.is_empty() {
                    content_bytes_est = content_bytes_est.saturating_add(bytes.len() + 1);
                    append_cached_single(
                        &mut contents,
                        "model",
                        ContentPartBytes {
                            bytes,
                            tool_order: None,
                        },
                    );
                }
            }
            ItemKind::Tool => {
                resolved.clear();
                for part in &item.parts {
                    let Part::ToolResult(result) = part else {
                        return Err(EncodeBytesError::Build(BuildError::UnsupportedPart {
                            role: ItemKind::Tool,
                            part_kind: part_kind(part),
                        }));
                    };
                    let info = match call_lookup.get(result.call_id.as_str()) {
                        Some(origin) => (
                            origin.name,
                            origin.has_provider_id,
                            Some((origin.batch_id, origin.call_index)),
                        ),
                        None => {
                            let name = result
                                .metadata
                                .get("gemini.tool_name")
                                .or_else(|| result.metadata.get("tool_name"))
                                .and_then(Value::as_str)
                                .ok_or_else(|| {
                                    EncodeBytesError::Build(BuildError::MissingToolName(
                                        result.call_id.as_str().to_owned(),
                                    ))
                                })?;
                            (name, false, None)
                        }
                    };
                    resolved.push(info);
                }

                let matches_resolved = |cached: &CachedToolItem| {
                    weak_matches(&cached.weak, item)
                        && cached.parts.len() == resolved.len()
                        && cached
                            .parts
                            .iter()
                            .zip(&resolved)
                            .all(|(p, &(name, has_id, _))| {
                                p.resolved_name.as_ref() == name && p.resolved_has_id == has_id
                            })
                };

                let cached_hit: Option<&CachedToolItem> = if tx_idx < prefix_len
                    && let PositionSlot::Cached(CachedGeminiItem::Tool(t)) =
                        &cache.positions[tx_idx]
                    && matches_resolved(t)
                {
                    Some(t)
                } else if let Some(&slot_idx) = cache.items_by_ptr.get(&key)
                    && let PositionSlot::Cached(CachedGeminiItem::Tool(t)) =
                        &cache.positions[slot_idx]
                    && matches_resolved(t)
                {
                    Some(t)
                } else if let Some(&prev_tx) = newly_encoded_by_ptr.get(&key)
                    && let Some(CachedGeminiItem::Tool(t)) = &resolved_items[prev_tx]
                    && matches_resolved(t)
                {
                    Some(t)
                } else {
                    None
                };

                if let Some(hit) = cached_hit {
                    for (part, &(_, _, order)) in hit.parts.iter().zip(&resolved) {
                        charge_wire_budget(&mut remaining_wire_budget, part.bytes.len())?;
                        content_bytes_est = content_bytes_est.saturating_add(part.bytes.len() + 1);
                        append_cached_single(
                            &mut contents,
                            "user",
                            ContentPartBytes {
                                bytes: Arc::clone(&part.bytes),
                                tool_order: order,
                            },
                        );
                    }
                    if !append_only || tx_idx >= prefix_len {
                        resolved_items[tx_idx] = Some(CachedGeminiItem::Tool(hit.clone()));
                    }
                } else {
                    if tx_idx < prefix_len
                        && matches!(cache.positions[tx_idx], PositionSlot::Cached(_))
                    {
                        append_only = false;
                    }
                    let mut cached_parts = Vec::with_capacity(item.parts.len());
                    for (part, &(name, has_id, order)) in item.parts.iter().zip(&resolved) {
                        let Part::ToolResult(result) = part else {
                            unreachable!("validated above");
                        };
                        let (response_payload, multimodal_parts) =
                            tool_output_to_gemini(&result.output, result.is_error)
                                .map_err(EncodeBytesError::Build)?;
                        let wire_part = GeminiPart::FunctionResponse {
                            function_response: FunctionResponseBody {
                                name,
                                response: response_payload,
                                id: has_id.then_some(result.call_id.as_str()),
                                parts: multimodal_parts,
                            },
                        };
                        let bytes: Arc<[u8]> = Arc::from(encode_single_bounded(
                            &wire_part,
                            &mut remaining_wire_budget,
                        )?);
                        content_bytes_est = content_bytes_est.saturating_add(bytes.len() + 1);
                        append_cached_single(
                            &mut contents,
                            "user",
                            ContentPartBytes {
                                bytes: Arc::clone(&bytes),
                                tool_order: order,
                            },
                        );
                        cached_parts.push(CachedToolPart {
                            resolved_name: name.into(),
                            resolved_has_id: has_id,
                            bytes,
                        });
                    }
                    let entry = CachedToolItem {
                        weak: Arc::downgrade(item),
                        parts: cached_parts,
                    };
                    resolved_items[tx_idx] = Some(CachedGeminiItem::Tool(entry));
                    newly_encoded_by_ptr.entry(key).or_insert(tx_idx);
                }
            }
        }
    }

    // Compute exact deduplicated item admission plan BEFORE tool budgeting.
    // Deduplicate only actual shared `Arc<[u8]>` payload buffers (never
    // distinct resolved variants that happen to share an `Arc<Item>` pointer).
    let (admitted_positions, admitted_by_ptr, admitted_items_bytes) = if append_only {
        let mut extra_slots: Vec<(Option<usize>, PositionSlot)> = Vec::new();
        let mut bytes = cache.items_bytes;
        let mut count = cache.positions.len();
        let mut seen_new_keys: HashSet<usize> = HashSet::new();
        let mut seen_buffers: HashSet<usize> = HashSet::new();
        let mut seeded_existing_buffers = false;

        for (tx_idx, item) in request.transcript.iter().enumerate().skip(prefix_len) {
            if count >= cache.max_items {
                break;
            }
            let key = Arc::as_ptr(item) as usize;
            let (insert_key, slot) = if let Some(entry) = resolved_items[tx_idx].clone() {
                let already_indexed =
                    cache.items_by_ptr.contains_key(&key) || seen_new_keys.contains(&key);
                if already_indexed && !seeded_existing_buffers {
                    for slot in &cache.positions {
                        if let PositionSlot::Cached(existing) = slot {
                            existing.record_buffers(&mut seen_buffers);
                        }
                    }
                    seeded_existing_buffers = true;
                }
                let cost = entry.incremental_cost(&seen_buffers);
                if bytes.saturating_add(cost) <= cache.max_bytes {
                    bytes = bytes.saturating_add(cost);
                    entry.record_buffers(&mut seen_buffers);
                    if !already_indexed {
                        seen_new_keys.insert(key);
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
        (Some(extra_slots), None, bytes)
    } else {
        let mut next_positions = Vec::new();
        let mut next_by_ptr = HashMap::new();
        let mut seen_buffers: HashSet<usize> = HashSet::new();
        let mut bytes = 0usize;

        for (tx_idx, item) in request.transcript.iter().enumerate() {
            if next_positions.len() >= cache.max_items {
                break;
            }
            let key = Arc::as_ptr(item) as usize;
            let candidate = resolved_items[tx_idx].clone().or_else(|| {
                if tx_idx < prefix_len
                    && let PositionSlot::Cached(c) = &cache.positions[tx_idx]
                {
                    Some(c.clone())
                } else {
                    None
                }
            });

            if let Some(entry) = candidate {
                let already_indexed = next_by_ptr.contains_key(&key);
                let cost = entry.incremental_cost(&seen_buffers);
                if bytes.saturating_add(cost) <= cache.max_bytes {
                    let slot_idx = next_positions.len();
                    bytes = bytes.saturating_add(cost);
                    entry.record_buffers(&mut seen_buffers);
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
        (None, Some((next_positions, next_by_ptr)), bytes)
    };

    // Validate explicit cachedContent or resolve/encode tools.
    let mut cached_content = None;
    let mut fn_decls_bytes: Option<RawBytes> = None;
    let mut server_tools: Vec<Value> = Vec::new();
    let mut tool_config_out = None;

    let mut toolset_hit = false;
    let mut next_tools: HashMap<usize, CachedTool> = HashMap::new();
    let mut next_tools_bytes = 0usize;
    let mut next_toolset: Option<CachedToolset> = None;
    let mut has_fn_tools = false;

    if let Some(cached) = active_cached_content {
        let system_matches = system_parts_check.len() == config.cached_system_instructions.len()
            && system_parts_check
                .iter()
                .zip(&config.cached_system_instructions)
                .all(|(part, expected)| part.text.as_ref() == expected.as_str());
        if !system_matches {
            return Err(EncodeBytesError::Build(BuildError::CacheViolation(
                "transcript system/developer/context instructions do not match cached_system_instructions; update cached_system_instructions or disable caching for this turn".into(),
            )));
        }
        let live_tools: BTreeSet<&str> = request
            .available_tools
            .iter()
            .map(|spec| spec.name.0.as_str())
            .collect();
        let mut uncovered = Vec::new();
        let mut schema_mismatches = Vec::new();
        for spec in request.available_tools.iter() {
            let name = spec.name.0.as_str();
            match config.cached_tools.get(name) {
                None => uncovered.push(name),
                Some(cached_spec)
                    if FunctionDeclaration::from_spec(spec)
                        != FunctionDeclaration::from_spec(cached_spec) =>
                {
                    schema_mismatches.push(name);
                }
                Some(_) => {}
            }
        }
        if !uncovered.is_empty() {
            return Err(EncodeBytesError::Build(BuildError::CacheViolation(
                format!(
                    "cannot attach cachedContent with live tools not declared in cached_tools: {}",
                    uncovered.join(", ")
                ),
            )));
        }
        if !schema_mismatches.is_empty() {
            return Err(EncodeBytesError::Build(BuildError::CacheViolation(
                format!(
                    "cannot attach cachedContent because tool declarations differ from cached_tools: {}",
                    schema_mismatches.join(", ")
                ),
            )));
        }
        if !config.allow_unadvertised_cached_tools {
            let unavailable: Vec<&str> = config
                .cached_tools
                .keys()
                .map(String::as_str)
                .filter(|name| !live_tools.contains(name))
                .collect();
            if !unavailable.is_empty() {
                return Err(EncodeBytesError::Build(BuildError::CacheViolation(
                    format!(
                        "cannot attach cachedContent advertising functions unavailable in this turn: {} (set with_unadvertised_cached_tools(true) if backed by dispatch-only tools)",
                        unavailable.join(", ")
                    ),
                )));
            }
        }
        cached_content = Some(cached);
    } else {
        has_fn_tools = !request.available_tools.is_empty();
        if has_fn_tools {
            if let Some(ts) = cache
                .toolset
                .as_ref()
                .filter(|ts| weak_matches(&ts.weak, &request.available_tools))
            {
                charge_wire_budget(&mut remaining_wire_budget, ts.bytes.len())?;
                toolset_hit = true;
                fn_decls_bytes = Some(RawBytes::Shared(Arc::clone(&ts.bytes)));
            } else {
                // Account for `{"functionDeclarations":[]}` wrapper (26 bytes) up front.
                charge_wire_budget(&mut remaining_wire_budget, 26)?;
                let mut decl_slices: Vec<Arc<[u8]>> =
                    Vec::with_capacity(request.available_tools.len());
                let mut total_len = 26usize;
                for (i, spec) in request.available_tools.iter().enumerate() {
                    if i > 0 {
                        charge_wire_budget(&mut remaining_wire_budget, 1)?;
                        total_len = total_len.saturating_add(1);
                    }
                    let key = Arc::as_ptr(spec) as usize;
                    let entry = if let Some(hit) = cache
                        .tools
                        .get(&key)
                        .filter(|t| weak_matches(&t.weak, spec))
                    {
                        charge_wire_budget(&mut remaining_wire_budget, hit.bytes.len())?;
                        hit.clone()
                    } else if let Some(hit) =
                        next_tools.get(&key).filter(|t| weak_matches(&t.weak, spec))
                    {
                        charge_wire_budget(&mut remaining_wire_budget, hit.bytes.len())?;
                        hit.clone()
                    } else {
                        let decl = FunctionDeclaration::from_spec(spec);
                        let bytes = encode_single_bounded(&decl, &mut remaining_wire_budget)?;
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
                    total_len = total_len.saturating_add(entry.bytes.len());
                    decl_slices.push(entry.bytes);
                }

                let mut obj = Vec::with_capacity(total_len);
                obj.extend_from_slice(b"{\"functionDeclarations\":[");
                for (i, decl) in decl_slices.iter().enumerate() {
                    if i > 0 {
                        obj.push(b',');
                    }
                    obj.extend_from_slice(decl);
                }
                obj.extend_from_slice(b"]}");

                let ts_cost = ENTRY_OVERHEAD_BYTES.saturating_add(obj.len());
                if admitted_items_bytes
                    .saturating_add(next_tools_bytes)
                    .saturating_add(ts_cost)
                    <= cache.max_bytes
                {
                    let shared: Arc<[u8]> = Arc::from(obj);
                    next_toolset = Some(CachedToolset {
                        weak: Arc::downgrade(&request.available_tools),
                        bytes: Arc::clone(&shared),
                    });
                    fn_decls_bytes = Some(RawBytes::Shared(shared));
                } else {
                    fn_decls_bytes = Some(RawBytes::Owned(obj));
                }
            }
        }

        for server_tool in &config.server_tools {
            server_tools.push(server_tool.to_json());
        }

        let mixed_tools = has_fn_tools && !config.server_tools.is_empty();
        let mut tool_config = match &config.tool_choice {
            Some(choice) => choice.to_json().as_object().cloned().unwrap_or_default(),
            None => Map::new(),
        };
        if mixed_tools {
            tool_config.insert("includeServerSideToolInvocations".into(), Value::Bool(true));
        }
        if !tool_config.is_empty() {
            tool_config_out = Some(tool_config);
        }
    }

    for msg in &mut contents {
        msg.sort_tool_runs();
    }

    let safety_settings: Vec<Value> = config.safety_settings.iter().map(|s| s.to_json()).collect();
    let generation_config = build_generation_config(config);

    let tools_est = fn_decls_bytes.as_ref().map_or(0, |b| b.as_slice().len());
    let initial_cap = content_bytes_est
        .saturating_add(tools_est)
        .saturating_add(contents.len().saturating_mul(32))
        .saturating_add(512)
        .min(max_request_bytes)
        .min(MAX_CACHE_BYTES);

    let mut writer = BoundedRequestWriter {
        buf: Vec::with_capacity(initial_cap),
        limit: max_request_bytes,
        exceeded: false,
    };

    // Write fields in exact `GeminiWireRequest` struct order.
    write_raw(&mut writer, b"{")?;
    let mut first = true;

    if let Some(cached) = cached_content {
        write_entry(&mut writer, &mut first, "cachedContent", cached)?;
    }
    if active_cached_content.is_none() && !system_parts_raw.is_empty() {
        write_key(&mut writer, &mut first, "systemInstruction")?;
        write_raw(&mut writer, b"{\"parts\":[")?;
        for (i, part) in system_parts_raw.iter().enumerate() {
            if i > 0 {
                write_raw(&mut writer, b",")?;
            }
            write_raw(&mut writer, part)?;
        }
        write_raw(&mut writer, b"]}")?;
    }
    if fn_decls_bytes.is_some() || !server_tools.is_empty() {
        write_key(&mut writer, &mut first, "tools")?;
        write_raw(&mut writer, b"[")?;
        let mut first_tool = true;
        if let Some(decls) = &fn_decls_bytes {
            write_raw(&mut writer, decls.as_slice())?;
            first_tool = false;
        }
        for tool in &server_tools {
            if !first_tool {
                write_raw(&mut writer, b",")?;
            }
            first_tool = false;
            match serde_json::to_writer(&mut writer, tool) {
                Ok(()) => {}
                Err(_) if writer.exceeded => return Err(EncodeBytesError::TooLarge),
                Err(err) => return Err(EncodeBytesError::Build(BuildError::Serialize(err))),
            }
        }
        write_raw(&mut writer, b"]")?;
    }
    if let Some(tc) = &tool_config_out {
        write_entry(&mut writer, &mut first, "toolConfig", tc)?;
    }
    write_key(&mut writer, &mut first, "contents")?;
    write_raw(&mut writer, b"[")?;
    for (msg_idx, msg) in contents.iter().enumerate() {
        if msg_idx > 0 {
            write_raw(&mut writer, b",")?;
        }
        write_raw(&mut writer, b"{\"role\":\"")?;
        write_raw(&mut writer, msg.role.as_bytes())?;
        write_raw(&mut writer, b"\",\"parts\":[")?;
        for (p_idx, part) in msg.parts.iter().enumerate() {
            if p_idx > 0 {
                write_raw(&mut writer, b",")?;
            }
            write_raw(&mut writer, &part.bytes)?;
        }
        write_raw(&mut writer, b"]}")?;
    }
    write_raw(&mut writer, b"]")?;

    if !safety_settings.is_empty() {
        write_entry(&mut writer, &mut first, "safetySettings", &safety_settings)?;
    }
    if !generation_config.is_empty() {
        write_entry(
            &mut writer,
            &mut first,
            "generationConfig",
            &generation_config,
        )?;
    }
    write_raw(&mut writer, b"}")?;

    // Commit generational cache state only after encoding succeeds.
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

    Ok(writer.buf)
}

/// Builds the Gemini `generateContent` / `streamGenerateContent` JSON request body (used by unit tests).
#[cfg(test)]
pub(crate) fn build_request_body(
    config: &GeminiConfig,
    request: &TurnRequest,
) -> Result<Value, BuildError> {
    let wire = build_wire_request(config, request)?;
    Ok(serde_json::to_value(&wire)?)
}

fn validate_prompt_cache(request: &TurnRequest) -> Result<(), BuildError> {
    let Some(cache) = request.cache.as_ref() else {
        return Ok(());
    };
    if cache.mode == PromptCacheMode::Required
        && matches!(cache.strategy, PromptCacheStrategy::Explicit { .. })
    {
        return Err(BuildError::CacheViolation(
            "Gemini does not support inline cache breakpoints; use GeminiConfig::with_cached_content for explicit caching or PromptCacheStrategy::Automatic for implicit caching".into(),
        ));
    }
    Ok(())
}

fn build_generation_config(config: &GeminiConfig) -> Map<String, Value> {
    let mut gc = Map::new();
    if let Some(max_tokens) = config.max_output_tokens {
        gc.insert("maxOutputTokens".into(), Value::from(max_tokens));
    }
    if let Some(temp) = config.temperature {
        gc.insert("temperature".into(), json_number(temp as f64));
    }
    if let Some(top_p) = config.top_p {
        gc.insert("topP".into(), json_number(top_p as f64));
    }
    if let Some(top_k) = config.top_k {
        gc.insert("topK".into(), Value::from(top_k));
    }
    if let Some(stops) = &config.stop_sequences {
        gc.insert(
            "stopSequences".into(),
            Value::Array(stops.iter().cloned().map(Value::String).collect()),
        );
    }
    if let Some(seed) = config.seed {
        gc.insert("seed".into(), Value::from(seed));
    }
    if let Some(penalty) = config.presence_penalty {
        gc.insert("presencePenalty".into(), json_number(penalty as f64));
    }
    if let Some(penalty) = config.frequency_penalty {
        gc.insert("frequencyPenalty".into(), json_number(penalty as f64));
    }
    if let Some(thinking) = &config.thinking {
        gc.insert("thinkingConfig".into(), thinking.to_json());
    }
    if let Some(format) = &config.output_format {
        match format {
            OutputFormat::Json => {
                gc.insert(
                    "responseMimeType".into(),
                    Value::String("application/json".into()),
                );
            }
            OutputFormat::JsonSchema { schema } => {
                gc.insert(
                    "responseMimeType".into(),
                    Value::String("application/json".into()),
                );
                gc.insert("responseJsonSchema".into(), schema.clone());
            }
        }
    }
    gc
}

fn json_number(n: f64) -> Value {
    serde_json::Number::from_f64(n).map_or(Value::Null, Value::Number)
}

#[cfg(test)]
struct ContentPart<'a> {
    part: GeminiPart<'a>,
    /// Optional `(batch_id, call_index)` for `functionResponse` parts so
    /// parallel responses are reordered to match their model invocation order.
    tool_order: Option<(usize, usize)>,
}

#[cfg(test)]
impl<'a> ContentPart<'a> {
    fn plain(part: GeminiPart<'a>) -> Self {
        Self {
            part,
            tool_order: None,
        }
    }

    fn tool_response(part: GeminiPart<'a>, order: Option<(usize, usize)>) -> Self {
        Self {
            part,
            tool_order: order,
        }
    }
}

#[cfg(test)]
struct ContentMessage<'a> {
    role: &'static str,
    parts: Vec<ContentPart<'a>>,
}

#[cfg(test)]
impl<'a> ContentMessage<'a> {
    fn into_wire(mut self) -> ContentMessageWire<'a> {
        // Reorder contiguous runs of keyed `functionResponse` parts so parallel
        // tool completions always arrive in original function-call order.
        let mut i = 0;
        while i < self.parts.len() {
            if self.parts[i].tool_order.is_some() {
                let start = i;
                while i < self.parts.len() && self.parts[i].tool_order.is_some() {
                    i += 1;
                }
                self.parts[start..i].sort_by_key(|p| p.tool_order.unwrap());
            } else {
                i += 1;
            }
        }
        ContentMessageWire {
            role: self.role,
            parts: self.parts.into_iter().map(|p| p.part).collect(),
        }
    }
}

#[cfg(test)]
fn append_content<'a>(
    contents: &mut Vec<ContentMessage<'a>>,
    role: &'static str,
    parts: Vec<ContentPart<'a>>,
) {
    if parts.is_empty() {
        return;
    }
    if let Some(last) = contents.last_mut()
        && last.role == role
    {
        last.parts.extend(parts);
        return;
    }
    contents.push(ContentMessage { role, parts });
}

fn extend_system_parts<'a>(
    parts: &mut Vec<SystemTextPart<'a>>,
    item: &'a Item,
) -> Result<(), BuildError> {
    for part in &item.parts {
        match part {
            Part::Text(text) => parts.push(SystemTextPart {
                text: Cow::Borrowed(text.text.as_str()),
            }),
            Part::Structured(structured) => parts.push(SystemTextPart {
                text: Cow::Owned(serde_json::to_string_pretty(&structured.value)?),
            }),
            Part::Reasoning(reasoning) => {
                if let Some(summary) = &reasoning.summary {
                    parts.push(SystemTextPart {
                        text: Cow::Borrowed(summary.as_str()),
                    });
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

fn build_notification_part<'a>(parts: &'a [Part]) -> Result<GeminiPart<'a>, BuildError> {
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
    Ok(GeminiPart::text(buf))
}

fn build_user_parts<'a>(parts: &'a [Part]) -> Result<Vec<GeminiPart<'a>>, BuildError> {
    let mut out = Vec::new();
    for part in parts {
        match part {
            Part::Text(text) => out.push(GeminiPart::text(text.text.as_str())),
            Part::Structured(structured) => out.push(GeminiPart::text(
                serde_json::to_string_pretty(&structured.value)?,
            )),
            Part::Reasoning(reasoning) => {
                if let Some(summary) = &reasoning.summary {
                    out.push(GeminiPart::text(summary.as_str()));
                }
            }
            Part::Media(media) => {
                let mut part = media_to_part(media)?;
                if let Some(sig) = media
                    .metadata
                    .get("gemini.thought_signature")
                    .and_then(Value::as_str)
                    && let Some(obj) = part.as_object_mut()
                {
                    obj.insert("thoughtSignature".into(), Value::String(sig.to_string()));
                }
                out.push(GeminiPart::Raw(part));
            }
            Part::File(file) => out.push(GeminiPart::Raw(file_to_part(file)?)),
            Part::ToolCall(_) | Part::ToolResult(_) | Part::Custom(_) => {
                return Err(BuildError::UnsupportedPart {
                    role: ItemKind::User,
                    part_kind: part_kind(part),
                });
            }
        }
    }
    Ok(out)
}

fn build_model_parts<'a>(parts: &'a [Part]) -> Result<Vec<GeminiPart<'a>>, BuildError> {
    let mut out = Vec::new();
    for part in parts {
        match part {
            Part::Reasoning(reasoning) => {
                let signature = reasoning
                    .metadata
                    .get("gemini.thought_signature")
                    .and_then(Value::as_str);
                if let Some(summary) = &reasoning.summary {
                    out.push(GeminiPart::Text {
                        thought: Some(true),
                        text: Cow::Borrowed(summary.as_str()),
                        thought_signature: signature,
                    });
                } else if let Some(sig) = signature {
                    out.push(GeminiPart::ThoughtOnly {
                        thought: true,
                        thought_signature: sig,
                    });
                }
            }
            Part::Text(text) => {
                let signature = text
                    .metadata
                    .get("gemini.thought_signature")
                    .and_then(Value::as_str);
                if text.text.is_empty() && signature.is_none() {
                    continue;
                }
                out.push(GeminiPart::Text {
                    thought: None,
                    text: Cow::Borrowed(text.text.as_str()),
                    thought_signature: signature,
                });
            }
            Part::Structured(structured) => {
                out.push(GeminiPart::text(serde_json::to_string(&structured.value)?));
            }
            Part::ToolCall(call) => {
                let has_id = call
                    .metadata
                    .get("gemini.has_call_id")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let signature = call
                    .metadata
                    .get("gemini.thought_signature")
                    .and_then(Value::as_str);
                out.push(GeminiPart::FunctionCall {
                    function_call: FunctionCallBody {
                        name: call.name.as_str(),
                        args: CallArgs(&call.input),
                        id: has_id.then_some(call.id.as_str()),
                    },
                    thought_signature: signature,
                });
            }
            Part::Media(media) => {
                let mut part = media_to_part(media)?;
                if let Some(sig) = media
                    .metadata
                    .get("gemini.thought_signature")
                    .and_then(Value::as_str)
                    && let Some(obj) = part.as_object_mut()
                {
                    obj.insert("thoughtSignature".into(), Value::String(sig.to_string()));
                }
                out.push(GeminiPart::Raw(part));
            }
            Part::File(file) => out.push(GeminiPart::Raw(file_to_part(file)?)),
            Part::Custom(custom) => {
                if let Some(raw_key) = custom.kind.strip_prefix("gemini.")
                    && let Some(value) = &custom.value
                {
                    if value
                        .as_object()
                        .is_some_and(|map| map.contains_key(raw_key))
                    {
                        out.push(GeminiPart::Raw(value.clone()));
                    } else {
                        let mut obj = Map::new();
                        obj.insert(raw_key.to_string(), value.clone());
                        out.push(GeminiPart::Raw(Value::Object(obj)));
                    }
                }
            }
            Part::ToolResult(_) => {
                return Err(BuildError::UnsupportedPart {
                    role: ItemKind::Assistant,
                    part_kind: PartKind::ToolResult,
                });
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
fn build_tool_response_parts<'a>(
    parts: &'a [Part],
    call_lookup: &HashMap<&'a str, CallOrigin<'a>>,
) -> Result<Vec<ContentPart<'a>>, BuildError> {
    let mut out = Vec::new();
    for part in parts {
        let Part::ToolResult(result) = part else {
            return Err(BuildError::UnsupportedPart {
                role: ItemKind::Tool,
                part_kind: part_kind(part),
            });
        };
        let (name, has_id, order) = match call_lookup.get(result.call_id.as_str()) {
            Some(origin) => (
                origin.name,
                origin.has_provider_id,
                Some((origin.batch_id, origin.call_index)),
            ),
            None => {
                let name = result
                    .metadata
                    .get("gemini.tool_name")
                    .or_else(|| result.metadata.get("tool_name"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        BuildError::MissingToolName(result.call_id.as_str().to_owned())
                    })?;
                (name, false, None)
            }
        };

        let (response_payload, multimodal_parts) =
            tool_output_to_gemini(&result.output, result.is_error)?;

        out.push(ContentPart::tool_response(
            GeminiPart::FunctionResponse {
                function_response: FunctionResponseBody {
                    name,
                    response: response_payload,
                    id: has_id.then_some(result.call_id.as_str()),
                    parts: multimodal_parts,
                },
            },
            order,
        ));
    }
    Ok(out)
}

fn push_tool_file_part(
    file: &agentkit_core::FilePart,
    text_chunks: &mut Vec<String>,
    multimodal: &mut Vec<Value>,
) -> Result<(), BuildError> {
    let encoded = file_to_part(file)?;
    if let Some(text) = encoded.get("text").and_then(Value::as_str)
        && encoded.get("inlineData").is_none()
        && encoded.get("fileData").is_none()
    {
        text_chunks.push(text.to_string());
    } else {
        multimodal.push(encoded);
    }
    Ok(())
}

fn tool_output_to_gemini<'a>(
    output: &'a ToolOutput,
    is_error: bool,
) -> Result<(ToolResponsePayload<'a>, Vec<Value>), BuildError> {
    let key = if is_error { "error" } else { "output" };
    match output {
        ToolOutput::Text(text) => Ok((
            ToolResponsePayload::KeyedText {
                key,
                text: Cow::Borrowed(text.as_str()),
            },
            Vec::new(),
        )),
        ToolOutput::Structured(value) => match value {
            Value::Object(_) if !is_error => {
                Ok((ToolResponsePayload::RawObject(value), Vec::new()))
            }
            other => Ok((
                ToolResponsePayload::KeyedValue { key, value: other },
                Vec::new(),
            )),
        },
        ToolOutput::Parts(parts) => {
            let mut text_chunks = Vec::new();
            let mut multimodal = Vec::new();
            for part in parts {
                match part {
                    Part::Text(t) => text_chunks.push(t.text.clone()),
                    Part::Structured(s) => text_chunks.push(serde_json::to_string(&s.value)?),
                    Part::Media(m) => multimodal.push(media_to_part(m)?),
                    Part::File(f) => push_tool_file_part(f, &mut text_chunks, &mut multimodal)?,
                    _ => {
                        return Err(BuildError::UnsupportedPart {
                            role: ItemKind::Tool,
                            part_kind: part_kind(part),
                        });
                    }
                }
            }
            let response = if text_chunks.is_empty() {
                ToolResponsePayload::KeyedText {
                    key,
                    text: Cow::Borrowed("ok"),
                }
            } else {
                ToolResponsePayload::KeyedText {
                    key,
                    text: Cow::Owned(text_chunks.join("\n")),
                }
            };
            Ok((response, multimodal))
        }
        ToolOutput::Files(files) => {
            let mut text_chunks = Vec::new();
            let mut multimodal = Vec::new();
            for file in files {
                push_tool_file_part(file, &mut text_chunks, &mut multimodal)?;
            }
            let response = if text_chunks.is_empty() {
                ToolResponsePayload::KeyedText {
                    key,
                    text: Cow::Borrowed("files_attached"),
                }
            } else {
                ToolResponsePayload::KeyedText {
                    key,
                    text: Cow::Owned(text_chunks.join("\n")),
                }
            };
            Ok((response, multimodal))
        }
    }
}

#[derive(PartialEq, serde::Serialize)]
struct FunctionDeclaration<'a> {
    name: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<&'a str>,
    #[serde(
        rename = "parametersJsonSchema",
        skip_serializing_if = "Option::is_none"
    )]
    parameters_json_schema: Option<&'a Value>,
}

impl<'a> FunctionDeclaration<'a> {
    fn from_spec(spec: &'a ToolSpec) -> Self {
        Self {
            name: spec.name.0.as_str(),
            description: (!spec.description.is_empty()).then_some(spec.description.as_str()),
            parameters_json_schema: (!spec.input_schema.is_null()).then_some(&spec.input_schema),
        }
    }
}

fn part_kind(part: &Part) -> PartKind {
    match part {
        Part::Text(_) => PartKind::Text,
        Part::Structured(_) => PartKind::Structured,
        Part::Media(_) => PartKind::Media,
        Part::File(_) => PartKind::File,
        Part::ToolCall(_) => PartKind::ToolCall,
        Part::ToolResult(_) => PartKind::ToolResult,
        Part::Reasoning(_) => PartKind::Reasoning,
        Part::Custom(_) => PartKind::Custom,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{GeminiServerTool, ThinkingConfig, ThinkingLevel, ToolChoice};
    use agentkit_core::{
        DataRef, MediaPart, MetadataMap, Modality, ReasoningPart, SessionId, TextPart,
        ToolCallPart, ToolResultPart, TurnId,
    };
    use serde_json::json;

    fn empty_turn(transcript: Vec<Item>, tools: Vec<ToolSpec>) -> TurnRequest {
        TurnRequest {
            session_id: SessionId::new("s1"),
            turn_id: TurnId::new("t1"),
            transcript: transcript.into_iter().map(std::sync::Arc::new).collect(),
            available_tools: tools.into_iter().map(std::sync::Arc::new).collect(),
            cache: None,
            metadata: MetadataMap::new(),
        }
    }

    #[test]
    fn hoists_system_and_coalesces_user_and_notification() {
        let cfg = GeminiConfig::new("k", "gemini-2.5-flash").unwrap();
        let req = empty_turn(
            vec![
                Item::text(ItemKind::System, "Be concise."),
                Item::text(ItemKind::Developer, "Use JSON."),
                Item::text(ItemKind::User, "Hello"),
                Item::notification("Background task done"),
            ],
            vec![],
        );
        let body = build_request_body(&cfg, &req).unwrap();
        assert_eq!(
            body["systemInstruction"]["parts"],
            json!([{ "text": "Be concise." }, { "text": "Use JSON." }])
        );
        assert_eq!(body["contents"].as_array().unwrap().len(), 1);
        assert_eq!(body["contents"][0]["role"], "user");
        assert_eq!(body["contents"][0]["parts"][0]["text"], "Hello");
        assert!(
            body["contents"][0]["parts"][1]["text"]
                .as_str()
                .unwrap()
                .contains("<system-reminder>")
        );
    }

    #[test]
    fn round_trips_thought_signature_and_correlates_tool_responses() {
        let cfg = GeminiConfig::new("k", "gemini-3-pro")
            .unwrap()
            .with_thinking(ThinkingConfig::level(ThinkingLevel::High))
            .with_tool_choice(ToolChoice::Auto)
            .with_server_tool(GeminiServerTool::GoogleSearch);

        let mut call_meta = MetadataMap::new();
        call_meta.insert("gemini.thought_signature".into(), json!("sig-xyz"));
        call_meta.insert("gemini.has_call_id".into(), json!(true));

        let mut call = ToolCallPart::new("fc_1", "get_weather", json!({ "city": "Tokyo" }));
        call.metadata = call_meta;

        let mut reasoning_meta = MetadataMap::new();
        reasoning_meta.insert("gemini.thought_signature".into(), json!("rsig-1"));
        let reasoning = ReasoningPart::summary("Thinking...").with_metadata(reasoning_meta);

        let result = ToolResultPart::success("fc_1", ToolOutput::Text("22C sunny".into()));

        let req = empty_turn(
            vec![
                Item::text(ItemKind::User, "Weather in Tokyo?"),
                Item::new(
                    ItemKind::Assistant,
                    vec![Part::Reasoning(reasoning), Part::ToolCall(call)],
                ),
                Item::new(ItemKind::Tool, vec![Part::ToolResult(result)]),
            ],
            vec![ToolSpec::new(
                "get_weather",
                "Gets weather",
                json!({
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"]
                }),
            )],
        );

        let body = build_request_body(&cfg, &req).unwrap();
        let model_parts = body["contents"][1]["parts"].as_array().unwrap();
        assert_eq!(model_parts[0]["thought"], true);
        assert_eq!(model_parts[0]["thoughtSignature"], "rsig-1");
        assert_eq!(model_parts[1]["functionCall"]["name"], "get_weather");
        assert_eq!(model_parts[1]["functionCall"]["id"], "fc_1");
        assert_eq!(model_parts[1]["thoughtSignature"], "sig-xyz");

        let tool_part = &body["contents"][2]["parts"][0]["functionResponse"];
        assert_eq!(tool_part["name"], "get_weather");
        assert_eq!(tool_part["id"], "fc_1");
        assert_eq!(tool_part["response"], json!({ "output": "22C sunny" }));

        assert_eq!(
            body["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"]["type"],
            "object"
        );
        assert_eq!(body["tools"][1], json!({ "googleSearch": {} }));
        assert_eq!(
            body["generationConfig"]["thinkingConfig"],
            json!({ "thinkingLevel": "HIGH", "includeThoughts": true })
        );
    }

    #[test]
    fn encodes_multimodal_inline_and_uri_media() {
        let cfg = GeminiConfig::new("k", "gemini-2.5-flash").unwrap();
        let req = empty_turn(
            vec![Item::new(
                ItemKind::User,
                vec![
                    Part::Text(TextPart::new("Describe these")),
                    Part::Media(MediaPart::new(
                        Modality::Image,
                        "image/png",
                        DataRef::InlineBytes(vec![1, 2, 3]),
                    )),
                    Part::Media(MediaPart::new(
                        Modality::Audio,
                        "audio/mp3",
                        DataRef::Uri("gs://bucket/clip.mp3".into()),
                    )),
                ],
            )],
            vec![],
        );
        let body = build_request_body(&cfg, &req).unwrap();
        let parts = body["contents"][0]["parts"].as_array().unwrap();
        assert_eq!(parts[1]["inlineData"]["mimeType"], "image/png");
        assert_eq!(parts[1]["inlineData"]["data"], "AQID");
        assert_eq!(parts[2]["fileData"]["mimeType"], "audio/mp3");
        assert_eq!(parts[2]["fileData"]["fileUri"], "gs://bucket/clip.mp3");
    }

    #[test]
    fn orders_parallel_tool_responses_by_function_call_order() {
        let cfg = GeminiConfig::new("k", "gemini-2.5-flash").unwrap();
        let call = |id, n| Part::ToolCall(ToolCallPart::new(id, "lookup", json!({ "n": n })));
        let result = |id, text: &str| {
            Item::new(
                ItemKind::Tool,
                vec![Part::ToolResult(ToolResultPart::success(
                    id,
                    ToolOutput::Text(text.into()),
                ))],
            )
        };
        let model = Item::new(ItemKind::Assistant, vec![call("a", 1), call("b", 2)]);
        let req = empty_turn(
            vec![model, result("b", "second"), result("a", "first")],
            vec![],
        );
        let body = build_request_body(&cfg, &req).unwrap();
        assert_eq!(
            body["contents"][1]["parts"][0]["functionResponse"]["response"]["output"],
            "first"
        );
        assert_eq!(
            body["contents"][1]["parts"][1]["functionResponse"]["response"]["output"],
            "second"
        );
    }

    #[test]
    fn enables_server_side_tool_invocations_for_mixed_tools() {
        let cfg = GeminiConfig::new("k", "gemini-2.5-flash")
            .unwrap()
            .with_server_tool(GeminiServerTool::GoogleSearch);
        let req = empty_turn(
            vec![Item::text(ItemKind::User, "Hello")],
            vec![ToolSpec::new(
                "local_fn",
                "desc",
                json!({ "type": "object" }),
            )],
        );
        let body = build_request_body(&cfg, &req).unwrap();
        assert_eq!(body["toolConfig"]["includeServerSideToolInvocations"], true);
    }

    #[test]
    fn honors_cache_disablement_and_validates_cache_owned_fields() {
        let local_spec = ToolSpec::new("local_fn", "desc", json!({ "type": "object" }));
        let cfg = GeminiConfig::new("k", "gemini-2.5-flash")
            .unwrap()
            .with_cached_content("cachedContents/example")
            .with_cached_system_instructions(["sys"])
            .with_cached_tools([local_spec.clone()]);

        // Matching system instructions + exact matching tool declaration -> attaches cache
        let mut req = empty_turn(
            vec![
                Item::text(ItemKind::System, "sys"),
                Item::text(ItemKind::User, "Hello"),
            ],
            vec![local_spec.clone()],
        );
        let cached_body = build_request_body(&cfg, &req).unwrap();
        assert_eq!(cached_body["cachedContent"], "cachedContents/example");
        assert!(cached_body.get("systemInstruction").is_none());
        assert!(cached_body.get("tools").is_none());
        assert!(cached_body.get("toolConfig").is_none());

        // Same tool name with changed schema -> rejected instead of serving stale schema
        let updated_schema_req = empty_turn(
            vec![
                Item::text(ItemKind::System, "sys"),
                Item::text(ItemKind::User, "Hello"),
            ],
            vec![ToolSpec::new(
                "local_fn",
                "desc",
                json!({
                    "type": "object",
                    "properties": { "required_param": { "type": "string" } },
                    "required": ["required_param"]
                }),
            )],
        );
        assert!(matches!(
            build_request_body(&cfg, &updated_schema_req),
            Err(BuildError::CacheViolation(_))
        ));

        // Live Context item not covered by cache -> rejected instead of silently dropped
        let live_ctx = empty_turn(
            vec![
                Item::text(ItemKind::System, "sys"),
                Item::text(ItemKind::Context, "compaction summary"),
                Item::text(ItemKind::User, "Hello"),
            ],
            vec![ToolSpec::new(
                "local_fn",
                "desc",
                json!({ "type": "object" }),
            )],
        );
        assert!(matches!(
            build_request_body(&cfg, &live_ctx),
            Err(BuildError::CacheViolation(_))
        ));

        // Uncovered live tool -> rejected
        let uncovered_tool = empty_turn(
            vec![
                Item::text(ItemKind::System, "sys"),
                Item::text(ItemKind::User, "Hello"),
            ],
            vec![
                ToolSpec::new("local_fn", "desc", json!({ "type": "object" })),
                ToolSpec::new("new_fn", "desc", json!({ "type": "object" })),
            ],
        );
        assert!(matches!(
            build_request_body(&cfg, &uncovered_tool),
            Err(BuildError::CacheViolation(_))
        ));

        // Cache advertising a function unavailable in this turn -> rejected by default
        let missing_cached_tool = empty_turn(
            vec![
                Item::text(ItemKind::System, "sys"),
                Item::text(ItemKind::User, "Hello"),
            ],
            vec![],
        );
        assert!(matches!(
            build_request_body(&cfg, &missing_cached_tool),
            Err(BuildError::CacheViolation(_))
        ));

        // Dispatch-only tools opted in -> permitted without wire redeclaration
        let dispatch_only_cfg = cfg.clone().with_unadvertised_cached_tools(true);
        let dispatch_only_body =
            build_request_body(&dispatch_only_cfg, &missing_cached_tool).unwrap();
        assert_eq!(
            dispatch_only_body["cachedContent"],
            "cachedContents/example"
        );
        assert!(dispatch_only_body.get("tools").is_none());

        // Disabling cache on the turn omits cachedContent and restores live fields
        req.cache = Some(agentkit_loop::PromptCacheRequest::disabled());
        let uncached_body = build_request_body(&cfg, &req).unwrap();
        assert!(uncached_body.get("cachedContent").is_none());
        assert!(uncached_body.get("systemInstruction").is_some());
        assert!(uncached_body.get("tools").is_some());
    }

    #[test]
    fn keeps_plain_text_files_out_of_function_response_parts() {
        let cfg = GeminiConfig::new("k", "gemini-2.5-flash").unwrap();
        let file = agentkit_core::FilePart {
            name: Some("note.txt".into()),
            mime_type: Some("text/plain".into()),
            data: DataRef::InlineText("hello from file".into()),
            metadata: MetadataMap::new(),
        };
        let req = empty_turn(
            vec![
                Item::new(
                    ItemKind::Assistant,
                    vec![Part::ToolCall(ToolCallPart::new("c1", "read", json!({})))],
                ),
                Item::new(
                    ItemKind::Tool,
                    vec![Part::ToolResult(ToolResultPart::success(
                        "c1",
                        ToolOutput::Files(vec![file]),
                    ))],
                ),
            ],
            vec![],
        );
        let body = build_request_body(&cfg, &req).unwrap();
        let fr = &body["contents"][1]["parts"][0]["functionResponse"];
        assert_eq!(fr["response"]["output"], "hello from file");
        assert!(fr.get("parts").is_none());
    }

    #[test]
    fn round_trips_thought_signature_on_assistant_media() {
        let cfg = GeminiConfig::new("k", "gemini-2.5-flash").unwrap();
        let mut media = MediaPart::new(
            Modality::Image,
            "image/png",
            DataRef::InlineBytes(vec![1, 2, 3]),
        );
        media
            .metadata
            .insert("gemini.thought_signature".into(), json!("img-sig-1"));
        let req = empty_turn(
            vec![Item::new(ItemKind::Assistant, vec![Part::Media(media)])],
            vec![],
        );
        let body = build_request_body(&cfg, &req).unwrap();
        assert_eq!(
            body["contents"][0]["parts"][0]["thoughtSignature"],
            "img-sig-1"
        );
    }

    #[test]
    fn encode_request_bytes_matches_build_request_body_and_enforces_limit() {
        let cfg = GeminiConfig::new("k", "gemini-2.5-flash").unwrap();
        let req = empty_turn(
            vec![
                Item::text(ItemKind::System, "Be concise."),
                Item::text(ItemKind::User, "hello"),
                Item::new(
                    ItemKind::Assistant,
                    vec![Part::ToolCall(ToolCallPart::new(
                        "fc_1",
                        "lookup",
                        json!({"q": "rust"}),
                    ))],
                ),
                Item::new(
                    ItemKind::Tool,
                    vec![Part::ToolResult(ToolResultPart::success(
                        "fc_1",
                        ToolOutput::text("ok"),
                    ))],
                ),
            ],
            vec![ToolSpec::new(
                "lookup",
                "Lookup query",
                json!({"type": "object", "properties": {"q": {"type": "string"}}}),
            )],
        );

        let expected = build_request_body(&cfg, &req).unwrap();
        let bytes = encode_request_bytes(&cfg, &req, cfg.limits.max_request_bytes)
            .ok()
            .unwrap();
        let decoded: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(decoded, expected);

        assert!(encode_request_bytes(&cfg, &req, bytes.len()).is_ok());
        assert!(matches!(
            encode_request_bytes(&cfg, &req, bytes.len().saturating_sub(1)),
            Err(EncodeBytesError::TooLarge)
        ));
    }

    #[test]
    fn cached_encoding_matches_uncached_including_parallel_tool_reorder_and_limits() {
        let tool_a = Arc::new(ToolSpec::new(
            agentkit_tools_core::ToolName::new("alpha"),
            "Alpha tool",
            json!({"type": "object", "properties": {"x": {"type": "integer"}}}),
        ));
        let tool_b = Arc::new(ToolSpec::new(
            agentkit_tools_core::ToolName::new("beta"),
            "Beta tool",
            json!({"type": "object", "properties": {"y": {"type": "string"}}}),
        ));
        let tools_one: Arc<[Arc<ToolSpec>]> = Arc::from([Arc::clone(&tool_a)]);
        let tools_two: Arc<[Arc<ToolSpec>]> = Arc::from([Arc::clone(&tool_a), Arc::clone(&tool_b)]);

        let cfg = GeminiConfig::new("k", "gemini-2.5-flash").unwrap();
        let mut cache = WireFragmentCache::default();

        let mut call_a = ToolCallPart::new("c1", "alpha", json!({"x": 1}));
        call_a
            .metadata
            .insert("gemini.has_call_id".into(), Value::Bool(true));
        let call_b = ToolCallPart::new("c2", "beta", json!({"y": "hi"}));

        let mut tx: Vec<Arc<Item>> = vec![
            Arc::new(Item::text(ItemKind::System, "Be helpful.")),
            Arc::new(Item::text(ItemKind::User, "Run both tools.")),
            Arc::new(Item::new(
                ItemKind::Assistant,
                vec![Part::ToolCall(call_a), Part::ToolCall(call_b)],
            )),
            // Tool results arrive in reverse order (c2 then c1) and must be
            // reordered to match invocation order (c1 then c2).
            Arc::new(Item::new(
                ItemKind::Tool,
                vec![Part::ToolResult(ToolResultPart::success(
                    "c2",
                    ToolOutput::text("beta-out"),
                ))],
            )),
            Arc::new(Item::new(
                ItemKind::Tool,
                vec![Part::ToolResult(ToolResultPart::success(
                    "c1",
                    ToolOutput::text("alpha-out"),
                ))],
            )),
        ];

        let req1 = TurnRequest {
            session_id: SessionId::new("s"),
            turn_id: TurnId::new("t1"),
            transcript: tx.clone(),
            available_tools: Arc::clone(&tools_one),
            cache: None,
            metadata: MetadataMap::new(),
        };
        let bytes1 =
            encode_request_bytes_cached(&cfg, &req1, cfg.limits.max_request_bytes, &mut cache)
                .ok()
                .unwrap();
        let uncached1 = encode_request_bytes(&cfg, &req1, cfg.limits.max_request_bytes)
            .ok()
            .unwrap();
        assert_eq!(bytes1, uncached1);
        assert_eq!(cache.cached_item_count(), 5);

        // Enforce max_request_bytes incrementally without corrupting cache.
        assert!(matches!(
            encode_request_bytes_cached(&cfg, &req1, bytes1.len().saturating_sub(1), &mut cache),
            Err(EncodeBytesError::TooLarge)
        ));
        assert_eq!(cache.cached_item_count(), 5);

        // Turn 2: append notification + user and expand tools.
        tx.push(Arc::new(Item::text(ItemKind::Notification, "context note")));
        tx.push(Arc::new(Item::text(ItemKind::User, "Next step")));
        let req2 = TurnRequest {
            session_id: SessionId::new("s"),
            turn_id: TurnId::new("t2"),
            transcript: tx.clone(),
            available_tools: Arc::clone(&tools_two),
            cache: None,
            metadata: MetadataMap::new(),
        };
        assert_eq!(
            encode_request_bytes_cached(&cfg, &req2, cfg.limits.max_request_bytes, &mut cache)
                .ok()
                .unwrap(),
            encode_request_bytes(&cfg, &req2, cfg.limits.max_request_bytes)
                .ok()
                .unwrap()
        );
        assert_eq!(cache.cached_item_count(), 7);

        // Turn 3: mutate assistant call_a's `gemini.has_call_id` to false ->
        // downstream cached Tool item for c1 must notice the changed resolved
        // origin and re-encode without `id`, and compaction drops removed items.
        if let Part::ToolCall(call) = &mut Arc::make_mut(&mut tx[2]).parts[0] {
            call.metadata
                .insert("gemini.has_call_id".into(), Value::Bool(false));
        }
        tx.truncate(5);
        let req3 = TurnRequest {
            session_id: SessionId::new("s"),
            turn_id: TurnId::new("t3"),
            transcript: tx,
            available_tools: Arc::clone(&tools_two),
            cache: None,
            metadata: MetadataMap::new(),
        };
        assert_eq!(
            encode_request_bytes_cached(&cfg, &req3, cfg.limits.max_request_bytes, &mut cache)
                .ok()
                .unwrap(),
            encode_request_bytes(&cfg, &req3, cfg.limits.max_request_bytes)
                .ok()
                .unwrap()
        );
        assert_eq!(cache.cached_item_count(), 5);
    }

    #[test]
    fn cached_encoder_stops_staging_on_too_large_and_keeps_append_only_under_cached_content() {
        let cfg = GeminiConfig::new("k", "gemini-2.5-flash").unwrap();
        let mut cache = WireFragmentCache::default();

        // First item exceeds max_request_bytes; second item has an unsupported part
        // (would return Build(UnsupportedPart) if staging didn't stop immediately).
        let oversize_req = TurnRequest {
            session_id: SessionId::new("s"),
            turn_id: TurnId::new("t1"),
            transcript: vec![
                Arc::new(Item::text(ItemKind::User, "x".repeat(2048))),
                Arc::new(Item::new(
                    ItemKind::User,
                    vec![Part::ToolCall(ToolCallPart::new("c1", "noop", json!({})))],
                )),
            ],
            available_tools: Arc::from([]),
            cache: None,
            metadata: MetadataMap::new(),
        };
        assert!(matches!(
            encode_request_bytes_cached(&cfg, &oversize_req, 512, &mut cache),
            Err(EncodeBytesError::TooLarge)
        ));
        assert_eq!(cache.cached_item_count(), 0);

        // Under active cachedContent, system items are Skipped placeholders while
        // the user/model suffix stays append-only with zero index rebuilds.
        let cc_cfg = cfg
            .with_cached_content("cachedContents/abc")
            .with_cached_system_instructions(vec!["System instruction"]);
        let mut cc_cache = WireFragmentCache::default();
        let mut tx = vec![
            Arc::new(Item::text(ItemKind::System, "System instruction")),
            Arc::new(Item::text(ItemKind::User, "turn 1")),
        ];
        let req1 = TurnRequest {
            session_id: SessionId::new("s"),
            turn_id: TurnId::new("t1"),
            transcript: tx.clone(),
            available_tools: Arc::from([]),
            cache: None,
            metadata: MetadataMap::new(),
        };
        assert_eq!(
            encode_request_bytes_cached(
                &cc_cfg,
                &req1,
                cc_cfg.limits.max_request_bytes,
                &mut cc_cache
            )
            .ok()
            .unwrap(),
            encode_request_bytes(&cc_cfg, &req1, cc_cfg.limits.max_request_bytes)
                .ok()
                .unwrap()
        );
        assert_eq!(cc_cache.cached_item_count(), 1);
        assert_eq!(cc_cache.cached_position_count(), 2);

        tx.push(Arc::new(Item::text(ItemKind::User, "turn 2")));
        let req2 = TurnRequest {
            session_id: SessionId::new("s"),
            turn_id: TurnId::new("t2"),
            transcript: tx,
            available_tools: Arc::from([]),
            cache: None,
            metadata: MetadataMap::new(),
        };
        assert_eq!(
            encode_request_bytes_cached(
                &cc_cfg,
                &req2,
                cc_cfg.limits.max_request_bytes,
                &mut cc_cache
            )
            .ok()
            .unwrap(),
            encode_request_bytes(&cc_cfg, &req2, cc_cfg.limits.max_request_bytes)
                .ok()
                .unwrap()
        );
        assert_eq!(cc_cache.cached_item_count(), 2);
        assert_eq!(cc_cache.index_rebuilds, 0);

        // Tool admission budgets against actually retained items (not rejected oversized ones).
        let tools: Arc<[Arc<ToolSpec>]> = Arc::from([Arc::new(ToolSpec::new(
            agentkit_tools_core::ToolName::new("lookup"),
            "Lookup",
            json!({"type": "object"}),
        ))]);
        let budget_req = TurnRequest {
            session_id: SessionId::new("s"),
            turn_id: TurnId::new("t3"),
            transcript: vec![
                Arc::new(Item::text(ItemKind::User, "a".repeat(1200))),
                Arc::new(Item::text(ItemKind::User, "b".repeat(800))),
            ],
            available_tools: tools,
            cache: None,
            metadata: MetadataMap::new(),
        };
        let mut budget_cache = WireFragmentCache::with_limits(2100, 32);
        encode_request_bytes_cached(
            &GeminiConfig::new("k", "gemini-2.5-flash").unwrap(),
            &budget_req,
            1024 * 1024,
            &mut budget_cache,
        )
        .ok()
        .unwrap();
        assert!(budget_cache.toolset.is_some());

        // Distinct resolved tool-result variants sharing an Arc<Item> pointer
        // own separate buffers and must both be charged against cache.max_bytes.
        let shared_result = Arc::new(Item::new(
            ItemKind::Tool,
            vec![Part::ToolResult(ToolResultPart::success(
                "call_1",
                ToolOutput::text("z".repeat(1200)),
            ))],
        ));
        let shared_variant_req = TurnRequest {
            session_id: SessionId::new("s"),
            turn_id: TurnId::new("t4"),
            transcript: vec![
                Arc::new(Item::new(
                    ItemKind::Assistant,
                    vec![Part::ToolCall(ToolCallPart::new(
                        "call_1",
                        "read",
                        json!({}),
                    ))],
                )),
                Arc::clone(&shared_result),
                Arc::new(Item::new(
                    ItemKind::Assistant,
                    vec![Part::ToolCall(ToolCallPart::new(
                        "call_1",
                        "search",
                        json!({}),
                    ))],
                )),
                Arc::clone(&shared_result),
            ],
            available_tools: Arc::from([]),
            cache: None,
            metadata: MetadataMap::new(),
        };
        // Budget accommodates the two small assistant calls (~200B each) plus
        // ONE ~1350B resolved tool-result variant, NOT two (~2700B).
        let mut variant_cache = WireFragmentCache::with_limits(2400, 32);
        let gemini_cfg = GeminiConfig::new("k", "gemini-2.5-flash").unwrap();
        let cached_var = encode_request_bytes_cached(
            &gemini_cfg,
            &shared_variant_req,
            1024 * 1024,
            &mut variant_cache,
        )
        .ok()
        .unwrap();
        let uncached_var = encode_request_bytes(&gemini_cfg, &shared_variant_req, 1024 * 1024)
            .ok()
            .unwrap();
        assert_eq!(cached_var, uncached_var);
        let cached_tool_slots = variant_cache
            .positions
            .iter()
            .filter(|slot| matches!(slot, PositionSlot::Cached(CachedGeminiItem::Tool(_))))
            .count();
        assert_eq!(cached_tool_slots, 1);
        assert!(variant_cache.items_bytes <= variant_cache.max_bytes);
    }
}
