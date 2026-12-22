use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Weak};

use agentkit_core::{Item, ItemKind, Part, PartKind};
use agentkit_loop::{PromptCacheBreakpoint, TurnRequest};
use agentkit_tools_core::ToolSpec;
use serde::Serialize;
use serde_json::{Map, Value};

use crate::error::CompletionsError;
use crate::media::{file_to_content, media_to_content};
use crate::{
    CompletionsCacheControl, CompletionsExplicitPromptCache, CompletionsProvider,
    CompletionsStreamOptions,
};

const MAX_CACHE_BYTES: usize = 16 * 1024 * 1024;
const MAX_CACHED_ITEMS: usize = 8_192;
const ENTRY_OVERHEAD_BYTES: usize = 128;

#[derive(Clone)]
struct ItemWireMeta {
    emitted_messages: usize,
    is_user_role: bool,
    ends_with_tool_calls: bool,
    parts: PartBlockMap,
}

impl ItemWireMeta {
    fn metadata_bytes(&self) -> usize {
        match &self.parts {
            PartBlockMap::Blocks(v) => v.len().saturating_mul(std::mem::size_of::<usize>()),
            PartBlockMap::Empty | PartBlockMap::Single { .. } => 0,
        }
    }
}

#[derive(Clone)]
struct CachedItem {
    weak: Weak<Item>,
    /// Comma-joined JSON representations of the 0, 1, or N `ChatMessage`s
    /// emitted by this `Item` without `cache_control` and without user-role
    /// merging.
    bytes: Arc<[u8]>,
    meta: ItemWireMeta,
}

impl CachedItem {
    fn cost(&self) -> usize {
        ENTRY_OVERHEAD_BYTES
            .saturating_add(self.bytes.len())
            .saturating_add(self.meta.metadata_bytes())
    }
}

#[derive(Clone)]
enum PositionSlot {
    /// Cached plain wire fragment at this transcript position.
    Cached(CachedItem),
    /// Intentionally uncached position (e.g. oversized, overridden-only, or
    /// part of a merged user run). Holds only `Weak<Item>` so later turns keep
    /// transcript-aligned append-only prefix matching across cache gaps.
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
struct CachedMergedRun {
    weaks: Vec<Weak<Item>>,
    bytes: Arc<[u8]>,
}

impl CachedMergedRun {
    fn cost(&self) -> usize {
        ENTRY_OVERHEAD_BYTES
            .saturating_add(
                self.weaks
                    .len()
                    .saturating_mul(std::mem::size_of::<Weak<Item>>()),
            )
            .saturating_add(self.bytes.len())
    }

    fn matches(&self, transcript: &[Arc<Item>], indices: &[usize]) -> bool {
        self.weaks.len() == indices.len()
            && self
                .weaks
                .iter()
                .zip(indices)
                .all(|(weak, &idx)| weak_matches(weak, &transcript[idx]))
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
    /// Complete JSON array bytes (`[...]`) for `available_tools` without
    /// `cache_control`.
    bytes: Arc<[u8]>,
}

impl CachedToolset {
    fn cost(&self) -> usize {
        ENTRY_OVERHEAD_BYTES.saturating_add(self.bytes.len())
    }
}

/// Session-scoped bounded cache of pre-encoded UTF-8 JSON wire fragments keyed
/// by live `Arc` identity (`Weak` + pointer equality).
pub(crate) struct WireFragmentCache {
    max_bytes: usize,
    max_items: usize,
    /// Transcript-aligned slots from the previous turn so append-only turns
    /// match the prefix in O(prefix_len) pointer comparisons even across gaps.
    positions: Vec<PositionSlot>,
    items_by_ptr: HashMap<usize, usize>,
    items_bytes: usize,
    merged_runs: Vec<CachedMergedRun>,
    merged_runs_bytes: usize,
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
            merged_runs: Vec::new(),
            merged_runs_bytes: 0,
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

struct PreparedEnvelope {
    config_fields: Map<String, Value>,
    streaming: bool,
    stream_options: Option<CompletionsStreamOptions>,
    prompt_cache_key: Option<String>,
    prompt_cache_retention: Option<String>,
    explicit: Option<CompletionsExplicitPromptCache>,
    extra_fields: Map<String, Value>,
}

fn prepare_envelope<P: CompletionsProvider>(
    provider: &P,
    request: &TurnRequest,
) -> Result<PreparedEnvelope, CompletionsError> {
    let cache_plan = provider
        .prompt_cache_plan(request)
        .map_err(|error| CompletionsError::Protocol(error.to_string()))?;

    let config_fields =
        match serde_json::to_value(provider.config()).map_err(CompletionsError::Serialize)? {
            Value::Object(fields) => fields,
            _ => Map::new(),
        };

    let streaming = provider.streaming();
    let stream_options = if streaming
        && !config_fields.contains_key("stream_options")
        && !cache_plan.extra_fields.contains_key("stream_options")
    {
        provider.stream_options()
    } else {
        None
    };

    Ok(PreparedEnvelope {
        config_fields,
        streaming,
        stream_options,
        prompt_cache_key: cache_plan.prompt_cache_key,
        prompt_cache_retention: cache_plan.prompt_cache_retention,
        explicit: cache_plan.explicit,
        extra_fields: cache_plan.extra_fields,
    })
}

fn finalize_envelope_fields(
    envelope: &mut PreparedEnvelope,
    has_tools: bool,
) -> Result<(), CompletionsError> {
    for key in envelope.extra_fields.keys() {
        let collision = match key.as_str() {
            "messages" | "stream" => true,
            "tools" => has_tools,
            "prompt_cache_key" => envelope.prompt_cache_key.is_some(),
            "prompt_cache_retention" => envelope.prompt_cache_retention.is_some(),
            _ => false,
        };
        if collision {
            return Err(CompletionsError::Protocol(format!(
                "prompt_cache_plan.extra_fields cannot override reserved field `{key}`"
            )));
        }
    }

    envelope.config_fields.remove("messages");
    envelope.config_fields.remove("stream");
    if has_tools {
        envelope.config_fields.remove("tools");
    }
    envelope.config_fields.remove("user");
    if envelope.prompt_cache_key.is_some() {
        envelope.config_fields.remove("prompt_cache_key");
    }
    if envelope.prompt_cache_retention.is_some() {
        envelope.config_fields.remove("prompt_cache_retention");
    }
    for key in envelope.extra_fields.keys() {
        envelope.config_fields.remove(key);
    }

    Ok(())
}

enum WireMessages<'a> {
    Typed(&'a [ChatMessage<'a>]),
    Raw(&'a [&'a [u8]]),
}

enum WireTools<'a> {
    None,
    Typed(&'a [ToolDefinition<'a>]),
    Raw(&'a [u8]),
}

/// Shared wire envelope emitter used by both the one-shot uncached helper and
/// the session-cached encoder so field precedence, omission, and JSON key order
/// stay in a single implementation.
fn write_completions_envelope(
    envelope: &PreparedEnvelope,
    session_id: &str,
    messages: WireMessages<'_>,
    tools: WireTools<'_>,
    capacity: usize,
) -> Result<Vec<u8>, CompletionsError> {
    let mut out = Vec::with_capacity(capacity);
    out.push(b'{');
    let mut first = true;

    for (key, value) in &envelope.config_fields {
        write_json_entry(&mut out, &mut first, key, value)?;
    }

    write_json_key_prefix(&mut out, &mut first, "messages");
    match messages {
        WireMessages::Typed(msgs) => {
            serde_json::to_writer(&mut out, msgs).map_err(CompletionsError::Serialize)?;
        }
        WireMessages::Raw(slices) => {
            out.push(b'[');
            let mut first_msg = true;
            for slice in slices {
                if !slice.is_empty() {
                    if !first_msg {
                        out.push(b',');
                    }
                    first_msg = false;
                    out.extend_from_slice(slice);
                }
            }
            out.push(b']');
        }
    }

    write_json_key_prefix(&mut out, &mut first, "stream");
    out.extend_from_slice(if envelope.streaming {
        b"true"
    } else {
        b"false"
    });

    if let Some(options) = &envelope.stream_options {
        write_json_entry(&mut out, &mut first, "stream_options", options)?;
    }
    match tools {
        WireTools::None => {}
        WireTools::Typed(defs) if defs.is_empty() => {}
        WireTools::Typed(defs) => {
            write_json_entry(&mut out, &mut first, "tools", defs)?;
        }
        WireTools::Raw(bytes) => {
            write_json_key_prefix(&mut out, &mut first, "tools");
            out.extend_from_slice(bytes);
        }
    }
    if !envelope.extra_fields.contains_key("user") {
        write_json_entry(&mut out, &mut first, "user", session_id)?;
    }
    if let Some(key) = envelope.prompt_cache_key.as_deref() {
        write_json_entry(&mut out, &mut first, "prompt_cache_key", key)?;
    }
    if let Some(retention) = envelope.prompt_cache_retention.as_deref() {
        write_json_entry(&mut out, &mut first, "prompt_cache_retention", retention)?;
    }
    for (key, value) in &envelope.extra_fields {
        write_json_entry(&mut out, &mut first, key, value)?;
    }
    out.push(b'}');

    Ok(out)
}

pub(crate) fn build_request_bytes<P: CompletionsProvider>(
    provider: &P,
    request: &TurnRequest,
) -> Result<Vec<u8>, CompletionsError> {
    let mut envelope = prepare_envelope(provider, request)?;

    let track_item_map = envelope.explicit.is_some();
    let (mut messages, mut item_map) = build_messages(&request.transcript, track_item_map)?;
    if provider.requires_alternating_roles() {
        merge_consecutive_user_messages(&mut messages, &mut item_map);
    }

    let mut tools = build_tools(&request.available_tools)?;
    finalize_envelope_fields(&mut envelope, !tools.is_empty())?;

    let explicit = envelope.explicit.take();
    if let Some(explicit) = &explicit {
        apply_explicit_prompt_cache(
            &mut messages,
            &mut tools,
            &mut envelope.extra_fields,
            &mut envelope.config_fields,
            &item_map,
            explicit,
        )?;
    }

    let estimated = estimate_request_capacity(&request.transcript, &request.available_tools);
    write_completions_envelope(
        &envelope,
        request.session_id.as_str(),
        WireMessages::Typed(&messages),
        WireTools::Typed(&tools),
        estimated,
    )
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

enum MessageSegment {
    SingleItem(usize),
    MergedUserRun(Vec<usize>),
}

/// Computes lightweight item wire metadata and validates part roles without
/// base64-encoding attachments or serializing JSON.
fn item_wire_meta(item: &Item) -> Result<ItemWireMeta, CompletionsError> {
    match item.kind {
        ItemKind::Tool => {
            for part in &item.parts {
                if !matches!(part, Part::ToolResult(_)) {
                    return Err(CompletionsError::UnsupportedPart {
                        role: item.kind,
                        part_kind: part_kind(part),
                    });
                }
            }
            Ok(ItemWireMeta {
                emitted_messages: item.parts.len(),
                is_user_role: false,
                ends_with_tool_calls: false,
                parts: PartBlockMap::Empty,
            })
        }
        ItemKind::System | ItemKind::Context | ItemKind::Developer | ItemKind::Notification => {
            let mut last_emitted_part = None;
            for (part_index, part) in item.parts.iter().enumerate() {
                match part {
                    Part::Text(_) | Part::Structured(_) => {
                        last_emitted_part = Some(part_index);
                    }
                    Part::Reasoning(reasoning) => {
                        if reasoning.summary.is_some() {
                            last_emitted_part = Some(part_index);
                        }
                    }
                    _ => {
                        return Err(CompletionsError::UnsupportedPart {
                            role: item.kind,
                            part_kind: part_kind(part),
                        });
                    }
                }
            }
            Ok(ItemWireMeta {
                emitted_messages: 1,
                is_user_role: item.kind == ItemKind::Notification,
                ends_with_tool_calls: false,
                parts: PartBlockMap::Single { last_emitted_part },
            })
        }
        ItemKind::User => {
            if let [Part::Text(_)] = item.parts.as_slice() {
                return Ok(ItemWireMeta {
                    emitted_messages: 1,
                    is_user_role: true,
                    ends_with_tool_calls: false,
                    parts: PartBlockMap::Single {
                        last_emitted_part: Some(0),
                    },
                });
            }
            let mut emitted_indices = Vec::new();
            let mut single_is_text_only = false;
            for (part_index, part) in item.parts.iter().enumerate() {
                match part {
                    Part::Text(_) | Part::Structured(_) => {
                        emitted_indices.push(part_index);
                        single_is_text_only = true;
                    }
                    Part::Reasoning(reasoning) => {
                        if reasoning.summary.is_some() {
                            emitted_indices.push(part_index);
                            single_is_text_only = true;
                        }
                    }
                    Part::Media(_) | Part::File(_) => {
                        emitted_indices.push(part_index);
                        single_is_text_only = false;
                    }
                    Part::ToolCall(_) | Part::ToolResult(_) | Part::Custom(_) => {
                        return Err(CompletionsError::UnsupportedPart {
                            role: ItemKind::User,
                            part_kind: part_kind(part),
                        });
                    }
                }
            }
            let parts = match emitted_indices.len() {
                0 => PartBlockMap::Empty,
                1 if single_is_text_only => PartBlockMap::Single {
                    last_emitted_part: Some(emitted_indices[0]),
                },
                _ => PartBlockMap::Blocks(emitted_indices),
            };
            Ok(ItemWireMeta {
                emitted_messages: 1,
                is_user_role: true,
                ends_with_tool_calls: false,
                parts,
            })
        }
        ItemKind::Assistant => {
            let mut has_tool_calls = false;
            let mut emitted_indices = Vec::new();
            for (part_index, part) in item.parts.iter().enumerate() {
                match part {
                    Part::Text(text) => {
                        if !text.text.is_empty() {
                            emitted_indices.push(part_index);
                        }
                    }
                    Part::Structured(_) => {
                        emitted_indices.push(part_index);
                    }
                    Part::Reasoning(reasoning) => {
                        if reasoning.summary.is_some() {
                            emitted_indices.push(part_index);
                        }
                    }
                    Part::ToolCall(_) => {
                        has_tool_calls = true;
                    }
                    Part::ToolResult(_) | Part::Media(_) | Part::File(_) | Part::Custom(_) => {
                        return Err(CompletionsError::UnsupportedPart {
                            role: item.kind,
                            part_kind: part_kind(part),
                        });
                    }
                }
            }
            if emitted_indices.is_empty() && !has_tool_calls {
                return Ok(ItemWireMeta {
                    emitted_messages: 0,
                    is_user_role: false,
                    ends_with_tool_calls: false,
                    parts: PartBlockMap::Empty,
                });
            }
            let parts = match emitted_indices.len() {
                0 => PartBlockMap::Empty,
                1 => PartBlockMap::Single {
                    last_emitted_part: Some(emitted_indices[0]),
                },
                _ => PartBlockMap::Blocks(emitted_indices),
            };
            Ok(ItemWireMeta {
                emitted_messages: 1,
                is_user_role: false,
                ends_with_tool_calls: has_tool_calls,
                parts,
            })
        }
    }
}

/// Encodes a [`TurnRequest`] to UTF-8 JSON bytes while reusing cached wire
/// fragments for unchanged `Arc<Item>` transcript entries and `Arc<ToolSpec>`
/// tool definitions across turns of the same session.
///
/// Output and validation error ordering match [`build_request_bytes`].
pub(crate) fn build_request_bytes_cached<P: CompletionsProvider>(
    provider: &P,
    request: &TurnRequest,
    cache: &mut WireFragmentCache,
) -> Result<Vec<u8>, CompletionsError> {
    let mut envelope = prepare_envelope(provider, request)?;
    let has_tools = !request.available_tools.is_empty();
    let requires_alternation = provider.requires_alternating_roles();
    let has_explicit = envelope.explicit.is_some();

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
        Cold(ItemWireMeta),
    }

    let mut lookups: Vec<ItemLookup> = Vec::with_capacity(request.transcript.len());
    for (tx_idx, item) in request.transcript.iter().enumerate() {
        if tx_idx < prefix_len
            && let PositionSlot::Cached(_) = &cache.positions[tx_idx]
        {
            lookups.push(ItemLookup::CachedSlot(tx_idx));
            continue;
        }
        let key = Arc::as_ptr(item) as usize;
        if let Some(&slot_idx) = cache.items_by_ptr.get(&key)
            && let PositionSlot::Cached(entry) = &cache.positions[slot_idx]
            && weak_matches(&entry.weak, item)
        {
            lookups.push(ItemLookup::CachedSlot(slot_idx));
            continue;
        }
        lookups.push(ItemLookup::Cold(item_wire_meta(item)?));
    }

    let get_meta = |tx_idx: usize| -> &ItemWireMeta {
        match &lookups[tx_idx] {
            ItemLookup::CachedSlot(slot_idx) => match &cache.positions[*slot_idx] {
                PositionSlot::Cached(entry) => &entry.meta,
                PositionSlot::Skipped(_) => unreachable!("CachedSlot always points to Cached"),
            },
            ItemLookup::Cold(meta) => meta,
        }
    };

    // 2. Plan segments & identify which items belong to merged user runs or
    //    explicit breakpoints BEFORE encoding any cold attachment payloads.
    let mut segments: Vec<MessageSegment> = Vec::new();
    let mut segment_msg_start: Vec<usize> = Vec::new();
    let mut item_map: Vec<ItemMapping> = Vec::new();
    let mut in_merged_run = vec![false; request.transcript.len()];

    if requires_alternation || has_explicit {
        segment_msg_start.reserve(request.transcript.len());
        if has_explicit {
            item_map.reserve(request.transcript.len());
        }
        let mut next_msg_idx = 0usize;
        let mut last_merged_blocks = 0usize;

        for (idx, item) in request.transcript.iter().enumerate() {
            let meta = get_meta(idx);
            if meta.emitted_messages == 0 {
                if has_explicit {
                    if item.kind == ItemKind::Tool {
                        item_map.push(ItemMapping::ToolResults {
                            results: Vec::new(),
                        });
                    } else {
                        item_map.push(ItemMapping::Skipped);
                    }
                }
                continue;
            }

            if requires_alternation && meta.is_user_role {
                let can_merge = match segments.last() {
                    Some(MessageSegment::SingleItem(prev_idx)) => get_meta(*prev_idx).is_user_role,
                    Some(MessageSegment::MergedUserRun(_)) => true,
                    None => false,
                };
                if can_merge {
                    let prev_msg_idx = *segment_msg_start.last().expect("segment exists");
                    match segments.last_mut().expect("segment exists") {
                        seg @ MessageSegment::SingleItem(_) => {
                            let MessageSegment::SingleItem(prev_idx) = *seg else {
                                unreachable!();
                            };
                            last_merged_blocks = get_meta(prev_idx).parts.block_count();
                            in_merged_run[prev_idx] = true;
                            in_merged_run[idx] = true;
                            *seg = MessageSegment::MergedUserRun(vec![prev_idx, idx]);
                        }
                        MessageSegment::MergedUserRun(run) => {
                            in_merged_run[idx] = true;
                            run.push(idx);
                        }
                    }
                    let block_offset = last_merged_blocks;
                    last_merged_blocks =
                        last_merged_blocks.saturating_add(meta.parts.block_count());
                    if has_explicit {
                        item_map.push(ItemMapping::Single {
                            message_index: prev_msg_idx,
                            block_offset,
                            ends_with_tool_calls: false,
                            parts: meta.parts.clone(),
                        });
                    }
                    continue;
                }
            }

            let msg_idx = next_msg_idx;
            segment_msg_start.push(msg_idx);
            segments.push(MessageSegment::SingleItem(idx));
            next_msg_idx += meta.emitted_messages;

            if has_explicit {
                if item.kind == ItemKind::Tool {
                    let results = (0..meta.emitted_messages)
                        .map(|part_idx| (part_idx, msg_idx + part_idx))
                        .collect();
                    item_map.push(ItemMapping::ToolResults { results });
                } else {
                    item_map.push(ItemMapping::Single {
                        message_index: msg_idx,
                        block_offset: 0,
                        ends_with_tool_calls: meta.ends_with_tool_calls,
                        parts: meta.parts.clone(),
                    });
                }
            }
        }
    }

    let mut targeted_segments: HashMap<usize, Vec<(usize, usize, String)>> = HashMap::new();
    let mut mark_last_tool = false;
    let mut deferred_unsupported: Vec<String> = Vec::new();
    let mut deferred_zero_max_err = false;
    let mut fallback_tools_end_pending = false;

    if let Some(explicit) = &envelope.explicit {
        let max = explicit.max_breakpoints;
        if max == 0 {
            if explicit.required && !explicit.breakpoints.is_empty() {
                deferred_zero_max_err = true;
            }
        } else {
            let selected = if explicit.breakpoints.len() > max {
                &explicit.breakpoints[explicit.breakpoints.len() - max..]
            } else {
                &explicit.breakpoints[..]
            };
            for breakpoint in selected {
                match breakpoint {
                    PromptCacheBreakpoint::ToolsEnd => {
                        if has_tools {
                            mark_last_tool = true;
                        } else {
                            fallback_tools_end_pending = true;
                        }
                    }
                    PromptCacheBreakpoint::TranscriptItemEnd { index } => {
                        if let Some((msg_idx, block_idx)) = resolve_item_target(&item_map, *index) {
                            let seg_idx = segment_msg_start
                                .partition_point(|&start| start <= msg_idx)
                                .saturating_sub(1);
                            let local_msg = msg_idx - segment_msg_start[seg_idx];
                            targeted_segments.entry(seg_idx).or_default().push((
                                local_msg,
                                block_idx,
                                format!("{breakpoint:?}"),
                            ));
                        } else {
                            deferred_unsupported.push(format!("{breakpoint:?}"));
                        }
                    }
                    PromptCacheBreakpoint::TranscriptPartEnd {
                        item_index,
                        part_index,
                    } => {
                        if let Some((msg_idx, block_idx)) =
                            resolve_part_target(&item_map, *item_index, *part_index)
                        {
                            let seg_idx = segment_msg_start
                                .partition_point(|&start| start <= msg_idx)
                                .saturating_sub(1);
                            let local_msg = msg_idx - segment_msg_start[seg_idx];
                            targeted_segments.entry(seg_idx).or_default().push((
                                local_msg,
                                block_idx,
                                format!("{breakpoint:?}"),
                            ));
                        } else {
                            deferred_unsupported.push(format!("{breakpoint:?}"));
                        }
                    }
                }
            }
        }
    }

    let mut overridden_single_item = vec![false; request.transcript.len()];
    for &seg_idx in targeted_segments.keys() {
        if let MessageSegment::SingleItem(tx_idx) = segments[seg_idx] {
            overridden_single_item[tx_idx] = true;
        }
    }

    // 3. Encode only needed cold plain items (skipping items that are merged or
    //    overridden on this turn so attachment payloads are never encoded twice).
    let mut cold_encoded: Vec<Option<CachedItem>> = vec![None; request.transcript.len()];
    let mut cold_by_ptr: HashMap<usize, usize> = HashMap::new();

    for (tx_idx, item) in request.transcript.iter().enumerate() {
        if matches!(lookups[tx_idx], ItemLookup::CachedSlot(_)) {
            continue;
        }
        if in_merged_run[tx_idx] || overridden_single_item[tx_idx] {
            continue;
        }
        let key = Arc::as_ptr(item) as usize;
        if let Some(&prev_tx) = cold_by_ptr.get(&key) {
            cold_encoded[tx_idx] = cold_encoded[prev_tx].clone();
            continue;
        }
        let (msgs, _, _, _) = build_single_item(item, false)?;
        let encoded = encode_messages_fragment(&msgs)?;
        let meta = match &lookups[tx_idx] {
            ItemLookup::Cold(m) => m.clone(),
            ItemLookup::CachedSlot(_) => unreachable!(),
        };
        cold_encoded[tx_idx] = Some(CachedItem {
            weak: Arc::downgrade(item),
            bytes: Arc::from(encoded),
            meta,
        });
        cold_by_ptr.insert(key, tx_idx);
    }

    // Encode or reuse cached merged user runs for non-overridden merged runs.
    let mut segment_overrides: HashMap<usize, RawBytes> = HashMap::new();
    let mut active_merged_runs: Vec<CachedMergedRun> = Vec::new();
    if requires_alternation {
        for (seg_idx, seg) in segments.iter().enumerate() {
            if let MessageSegment::MergedUserRun(indices) = seg
                && !targeted_segments.contains_key(&seg_idx)
            {
                if let Some(hit) = cache
                    .merged_runs
                    .iter()
                    .find(|run| run.matches(&request.transcript, indices))
                {
                    segment_overrides.insert(seg_idx, RawBytes::Shared(Arc::clone(&hit.bytes)));
                    active_merged_runs.push(hit.clone());
                } else {
                    let seg_msgs = build_segment_messages(seg, &request.transcript)?;
                    let bytes: Arc<[u8]> = Arc::from(encode_messages_fragment(&seg_msgs)?);
                    let run = CachedMergedRun {
                        weaks: indices
                            .iter()
                            .map(|&i| Arc::downgrade(&request.transcript[i]))
                            .collect(),
                        bytes: Arc::clone(&bytes),
                    };
                    segment_overrides.insert(seg_idx, RawBytes::Shared(bytes));
                    active_merged_runs.push(run);
                }
            }
        }
    }

    // Build and encode overridden segments now so transcript media/file errors
    // fire before tool name validation (exact uncached error ordering), while
    // deferring breakpoint-unsupported errors until after tool & reserved checks.
    if let Some(explicit) = &envelope.explicit {
        for (seg_idx, targets) in targeted_segments {
            let mut seg_msgs = build_segment_messages(&segments[seg_idx], &request.transcript)?;
            for (local_msg, block_idx, bp_debug) in targets {
                if !apply_cache_control_to_message(
                    &mut seg_msgs,
                    local_msg,
                    block_idx,
                    &explicit.cache_control,
                ) {
                    deferred_unsupported.push(bp_debug);
                }
            }
            segment_overrides.insert(
                seg_idx,
                RawBytes::Owned(encode_messages_fragment(&seg_msgs)?),
            );
        }
    }

    // 4. Validate tool names BEFORE reserved-field collisions and explicit
    //    breakpoint errors, matching `build_request_bytes`.
    let toolset_matches_cache = has_tools
        && cache
            .toolset
            .as_ref()
            .is_some_and(|ts| weak_matches(&ts.weak, &request.available_tools));
    if has_tools && !toolset_matches_cache {
        for spec in request.available_tools.iter() {
            let key = Arc::as_ptr(spec) as usize;
            let already_valid = cache
                .tools
                .get(&key)
                .is_some_and(|t| weak_matches(&t.weak, spec));
            if !already_valid {
                validate_tool_name(&spec.name.0)?;
            }
        }
    }

    // 5. Check `extra_fields` reserved-field collisions and strip overridden
    //    keys from `config_fields` (shared with uncached `build_request_bytes`).
    finalize_envelope_fields(&mut envelope, has_tools)?;

    // 6. Enforce explicit prompt-cache breakpoint errors.
    if deferred_zero_max_err {
        return Err(CompletionsError::Protocol(
            "provider does not support explicit prompt cache breakpoints (max_breakpoints = 0)"
                .into(),
        ));
    }
    if fallback_tools_end_pending
        && let Some(explicit) = &envelope.explicit
        && !apply_cache_control_to_fallback_tools(
            &mut envelope.extra_fields,
            &mut envelope.config_fields,
            &explicit.cache_control,
        )
    {
        deferred_unsupported.push(format!("{:?}", PromptCacheBreakpoint::ToolsEnd));
    }
    if !deferred_unsupported.is_empty() && envelope.explicit.as_ref().is_some_and(|e| e.required) {
        return Err(CompletionsError::Protocol(format!(
            "provider could not apply required cache breakpoints: {}",
            deferred_unsupported.join(", ")
        )));
    }

    // 7. Compute exact deduplicated item + merged-run admission plan so tool
    //    caching budgets against what will actually be retained.
    let (admitted_upgrades, admitted_positions, admitted_by_ptr, admitted_items_bytes) =
        if append_only {
            let mut upgrades: Vec<(usize, Option<usize>, CachedItem)> = Vec::new();
            let mut extra_slots: Vec<(Option<usize>, PositionSlot)> = Vec::new();
            let mut bytes = cache.items_bytes;
            let mut count = cache.positions.len();
            let mut seen_new: HashSet<usize> = HashSet::new();

            // Upgrade previously Skipped prefix slots (e.g. a cold item whose
            // breakpoint slid forward on this turn) in place without rebuilding.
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

    let mut committed_merged_runs = Vec::new();
    let mut committed_merged_bytes = 0usize;
    for run in active_merged_runs {
        let cost = run.cost();
        if admitted_items_bytes
            .saturating_add(committed_merged_bytes)
            .saturating_add(cost)
            <= cache.max_bytes
        {
            committed_merged_bytes = committed_merged_bytes.saturating_add(cost);
            committed_merged_runs.push(run);
        }
    }
    let committed_prefix_bytes = admitted_items_bytes.saturating_add(committed_merged_bytes);

    // 8. Resolve or encode tools (O(1) whole-toolset hit when unchanged and
    //    unmarked; preserves plain toolset across temporary `ToolsEnd` markers).
    let mut toolset_hit = false;
    let mut next_tools: HashMap<usize, CachedTool> = HashMap::new();
    let mut next_tools_bytes = 0usize;
    let mut next_toolset: Option<CachedToolset> = None;

    let tools_bytes: Option<RawBytes> = if !has_tools {
        None
    } else if !mark_last_tool && toolset_matches_cache {
        toolset_hit = true;
        let ts = cache.toolset.as_ref().expect("matched above");
        Some(RawBytes::Shared(Arc::clone(&ts.bytes)))
    } else {
        let len = request.available_tools.len();
        let last_cache_control = mark_last_tool
            .then(|| {
                envelope
                    .explicit
                    .as_ref()
                    .map(|explicit| &explicit.cache_control)
            })
            .flatten();

        let mut encoded_tools: Vec<RawBytes> = Vec::with_capacity(len);
        let mut total_tools_len = 2usize;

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

            if idx + 1 == len
                && let Some(cc) = last_cache_control
            {
                let def = ToolDefinition {
                    kind: "function",
                    function: ToolFunction {
                        name: spec.name.0.as_str(),
                        description: spec.description.as_str(),
                        parameters: &spec.input_schema,
                    },
                    cache_control: Some(cc),
                };
                let bytes = serde_json::to_vec(&def).map_err(CompletionsError::Serialize)?;
                total_tools_len = total_tools_len.saturating_add(bytes.len() + 1);
                encoded_tools.push(RawBytes::Owned(bytes));
                if let Some(plain) = cached_plain
                    && !next_tools.contains_key(&key)
                    && committed_prefix_bytes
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
                let def = ToolDefinition {
                    kind: "function",
                    function: ToolFunction {
                        name: spec.name.0.as_str(),
                        description: spec.description.as_str(),
                        parameters: &spec.input_schema,
                    },
                    cache_control: None,
                };
                let bytes = serde_json::to_vec(&def).map_err(CompletionsError::Serialize)?;
                CachedTool {
                    weak: Arc::downgrade(spec),
                    bytes: Arc::from(bytes),
                }
            };
            if !next_tools.contains_key(&key)
                && committed_prefix_bytes
                    .saturating_add(next_tools_bytes)
                    .saturating_add(entry.cost())
                    <= cache.max_bytes
            {
                next_tools_bytes = next_tools_bytes.saturating_add(entry.cost());
                next_tools.insert(key, entry.clone());
            }
            total_tools_len = total_tools_len.saturating_add(entry.bytes.len() + 1);
            encoded_tools.push(RawBytes::Shared(entry.bytes));
        }

        let mut array = Vec::with_capacity(total_tools_len);
        array.push(b'[');
        for (i, tool) in encoded_tools.iter().enumerate() {
            if i > 0 {
                array.push(b',');
            }
            array.extend_from_slice(tool.as_slice());
        }
        array.push(b']');

        if !mark_last_tool {
            let ts_cost = ENTRY_OVERHEAD_BYTES.saturating_add(array.len());
            if committed_prefix_bytes
                .saturating_add(next_tools_bytes)
                .saturating_add(ts_cost)
                <= cache.max_bytes
            {
                let shared: Arc<[u8]> = Arc::from(array);
                next_toolset = Some(CachedToolset {
                    weak: Arc::downgrade(&request.available_tools),
                    bytes: Arc::clone(&shared),
                });
                Some(RawBytes::Shared(shared))
            } else {
                Some(RawBytes::Owned(array))
            }
        } else {
            if toolset_matches_cache
                && let Some(existing) = cache.toolset.as_ref()
                && committed_prefix_bytes
                    .saturating_add(next_tools_bytes)
                    .saturating_add(existing.cost())
                    <= cache.max_bytes
            {
                next_toolset = Some(existing.clone());
            }
            Some(RawBytes::Owned(array))
        }
    };

    // 9. Collect raw message byte slices and emit via the shared envelope writer.
    let get_plain_slice = |tx_idx: usize| -> &[u8] {
        match &lookups[tx_idx] {
            ItemLookup::CachedSlot(slot_idx) => match &cache.positions[*slot_idx] {
                PositionSlot::Cached(entry) => &entry.bytes,
                PositionSlot::Skipped(_) => unreachable!(),
            },
            ItemLookup::Cold(_) => cold_encoded[tx_idx]
                .as_ref()
                .map_or(&[][..], |entry| &entry.bytes),
        }
    };

    let mut message_slices: Vec<&[u8]> =
        Vec::with_capacity(if requires_alternation || has_explicit {
            segments.len()
        } else {
            request.transcript.len()
        });
    let mut msg_bytes_est = 0usize;
    if requires_alternation || has_explicit {
        for (seg_idx, seg) in segments.iter().enumerate() {
            let slice = if let Some(ov) = segment_overrides.get(&seg_idx) {
                ov.as_slice()
            } else if let MessageSegment::SingleItem(idx) = seg {
                get_plain_slice(*idx)
            } else {
                &[]
            };
            if !slice.is_empty() {
                msg_bytes_est = msg_bytes_est.saturating_add(slice.len() + 1);
                message_slices.push(slice);
            }
        }
    } else {
        for tx_idx in 0..request.transcript.len() {
            let slice = get_plain_slice(tx_idx);
            if !slice.is_empty() {
                msg_bytes_est = msg_bytes_est.saturating_add(slice.len() + 1);
                message_slices.push(slice);
            }
        }
    }

    let wire_tools = match &tools_bytes {
        Some(raw) => WireTools::Raw(raw.as_slice()),
        None => WireTools::None,
    };
    let capacity = msg_bytes_est
        .saturating_add(tools_bytes.as_ref().map_or(0, |b| b.as_slice().len()))
        .saturating_add(512)
        .min(MAX_CACHE_BYTES);
    let out = write_completions_envelope(
        &envelope,
        request.session_id.as_str(),
        WireMessages::Raw(&message_slices),
        wire_tools,
        capacity,
    )?;

    // 10. Commit generational cache state only after encoding succeeds.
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
    cache.merged_runs = committed_merged_runs;
    cache.merged_runs_bytes = committed_merged_bytes;

    if !has_tools {
        cache.tools.clear();
        cache.tools_bytes = 0;
        cache.toolset = None;
    } else if !toolset_hit {
        cache.tools = next_tools;
        cache.tools_bytes = next_tools_bytes;
        cache.toolset = next_toolset;
    } else {
        let toolset_cost = cache.toolset.as_ref().map_or(0, CachedToolset::cost);
        let prefix_total = cache.items_bytes.saturating_add(cache.merged_runs_bytes);
        if prefix_total
            .saturating_add(cache.tools_bytes)
            .saturating_add(toolset_cost)
            > cache.max_bytes
        {
            cache.tools.clear();
            cache.tools_bytes = 0;
            if prefix_total.saturating_add(toolset_cost) > cache.max_bytes {
                cache.toolset = None;
            }
        }
    }

    Ok(out)
}

fn write_json_key_prefix(out: &mut Vec<u8>, first: &mut bool, key: &str) {
    if !*first {
        out.push(b',');
    }
    *first = false;
    serde_json::to_writer(&mut *out, key).expect("serializing &str to Vec<u8> cannot fail");
    out.push(b':');
}

fn write_json_entry<V: Serialize + ?Sized>(
    out: &mut Vec<u8>,
    first: &mut bool,
    key: &str,
    value: &V,
) -> Result<(), CompletionsError> {
    write_json_key_prefix(out, first, key);
    serde_json::to_writer(out, value).map_err(CompletionsError::Serialize)
}

fn encode_messages_fragment(messages: &[ChatMessage<'_>]) -> Result<Vec<u8>, CompletionsError> {
    if messages.is_empty() {
        return Ok(Vec::new());
    }
    let mut buf = Vec::new();
    for (i, msg) in messages.iter().enumerate() {
        if i > 0 {
            buf.push(b',');
        }
        serde_json::to_writer(&mut buf, msg).map_err(CompletionsError::Serialize)?;
    }
    Ok(buf)
}

fn build_single_item<'a>(
    item: &'a Item,
    track_parts: bool,
) -> Result<(Vec<ChatMessage<'a>>, bool, bool, PartBlockMap), CompletionsError> {
    match item.kind {
        ItemKind::Tool => {
            let mut msgs = Vec::with_capacity(item.parts.len());
            for part in &item.parts {
                let Part::ToolResult(result) = part else {
                    return Err(CompletionsError::UnsupportedPart {
                        role: item.kind,
                        part_kind: part_kind(part),
                    });
                };
                msgs.push(ChatMessage::Tool {
                    tool_call_id: result.call_id.as_str(),
                    content: TextOrParts::Text(tool_output_to_cow(&result.output)),
                });
            }
            Ok((msgs, false, false, PartBlockMap::Empty))
        }
        ItemKind::System | ItemKind::Context => {
            let (content, last_emitted_part) = stringify_parts(&item.parts, item.kind)?;
            Ok((
                vec![ChatMessage::System {
                    content: TextOrParts::Text(content),
                }],
                false,
                false,
                PartBlockMap::Single { last_emitted_part },
            ))
        }
        ItemKind::Developer => {
            let (content, last_emitted_part) = stringify_parts(&item.parts, item.kind)?;
            Ok((
                vec![ChatMessage::Developer {
                    content: TextOrParts::Text(content),
                }],
                false,
                false,
                PartBlockMap::Single { last_emitted_part },
            ))
        }
        ItemKind::User => {
            let (content, parts) = build_user_content(&item.parts, track_parts)?;
            Ok((vec![ChatMessage::User { content }], true, false, parts))
        }
        ItemKind::Notification => {
            let (content, last_emitted_part) = stringify_parts(&item.parts, item.kind)?;
            Ok((
                vec![ChatMessage::User {
                    content: UserContent::Text(Cow::Owned(wrap_notification(&content))),
                }],
                true,
                false,
                PartBlockMap::Single { last_emitted_part },
            ))
        }
        ItemKind::Assistant => {
            if let Some((message, parts)) = build_assistant_message(item, track_parts)? {
                let ends_with_tool_calls = matches!(
                    &message,
                    ChatMessage::Assistant { tool_calls, .. } if !tool_calls.is_empty()
                );
                Ok((vec![message], false, ends_with_tool_calls, parts))
            } else {
                Ok((Vec::new(), false, false, PartBlockMap::Empty))
            }
        }
    }
}

fn build_segment_messages<'a>(
    segment: &MessageSegment,
    transcript: &'a [Arc<Item>],
) -> Result<Vec<ChatMessage<'a>>, CompletionsError> {
    match segment {
        MessageSegment::SingleItem(idx) => {
            let (msgs, _, _, _) = build_single_item(&transcript[*idx], false)?;
            Ok(msgs)
        }
        MessageSegment::MergedUserRun(indices) => {
            let mut msgs = Vec::with_capacity(indices.len());
            for &idx in indices {
                let (item_msgs, _, _, _) = build_single_item(&transcript[idx], false)?;
                msgs.extend(item_msgs);
            }
            let mut empty_map = Vec::new();
            merge_consecutive_user_messages(&mut msgs, &mut empty_map);
            Ok(msgs)
        }
    }
}

fn apply_cache_control_to_fallback_tools(
    extra_fields: &mut Map<String, Value>,
    config_fields: &mut Map<String, Value>,
    cache_control: &CompletionsCacheControl,
) -> bool {
    let wire_tools = extra_fields
        .get_mut("tools")
        .or_else(|| config_fields.get_mut("tools"));
    if let Some(Value::Array(raw_tools)) = wire_tools
        && let Some(Value::Object(last_tool)) = raw_tools.last_mut()
        && let Ok(value) = serde_json::to_value(cache_control)
    {
        last_tool.insert("cache_control".into(), value);
        return true;
    }
    false
}

#[cfg(test)]
pub(crate) fn build_request_body<P: CompletionsProvider>(
    provider: &P,
    request: &TurnRequest,
) -> Result<Value, CompletionsError> {
    let bytes = build_request_bytes(provider, request)?;
    serde_json::from_slice(&bytes).map_err(CompletionsError::Serialize)
}

fn estimate_request_capacity(transcript: &[Arc<Item>], tools: &[Arc<ToolSpec>]) -> usize {
    let mut cap = 256usize;
    for item in transcript {
        cap = cap.saturating_add(48);
        for part in &item.parts {
            let delta = match part {
                Part::Text(t) => t.text.len().saturating_add(16),
                Part::ToolResult(r) => match &r.output {
                    agentkit_core::ToolOutput::Text(s) => s.len().saturating_add(48),
                    _ => 256,
                },
                Part::ToolCall(_) => 192,
                Part::Reasoning(r) => r.summary.as_ref().map_or(0, String::len).saturating_add(16),
                _ => 128,
            };
            cap = cap.saturating_add(delta);
        }
    }
    cap = cap.saturating_add(tools.len().saturating_mul(256));
    cap.min(16 * 1024 * 1024)
}

// ---------------------------------------------------------------------------
// Tool definitions
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct ToolDefinition<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    function: ToolFunction<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<&'a CompletionsCacheControl>,
}

#[derive(Serialize)]
struct ToolFunction<'a> {
    name: &'a str,
    description: &'a str,
    parameters: &'a Value,
}

fn build_tools<'a>(
    tool_specs: &'a [Arc<ToolSpec>],
) -> Result<Vec<ToolDefinition<'a>>, CompletionsError> {
    tool_specs
        .iter()
        .map(|spec| {
            validate_tool_name(&spec.name.0)?;
            Ok(ToolDefinition {
                kind: "function",
                function: ToolFunction {
                    name: spec.name.0.as_str(),
                    description: spec.description.as_str(),
                    parameters: &spec.input_schema,
                },
                cache_control: None,
            })
        })
        .collect()
}

/// Tool names must match `^[a-zA-Z0-9_-]{1,64}$` for OpenAI-compatible
/// chat completions providers — both OpenAI and Anthropic enforce this
/// regex server-side, and OpenAI returns a 400 when violated.
fn validate_tool_name(name: &str) -> Result<(), CompletionsError> {
    if name.is_empty() || name.len() > 64 {
        return Err(CompletionsError::InvalidToolName(name.into()));
    }
    if !name
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err(CompletionsError::InvalidToolName(name.into()));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Messages
// ---------------------------------------------------------------------------

#[derive(Serialize)]
#[serde(tag = "role", rename_all = "lowercase")]
enum ChatMessage<'a> {
    System {
        content: TextOrParts<'a>,
    },
    Developer {
        content: TextOrParts<'a>,
    },
    User {
        content: UserContent<'a>,
    },
    Assistant {
        #[serde(skip_serializing_if = "Option::is_none")]
        content: Option<TextOrParts<'a>>,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        tool_calls: Vec<ToolCall<'a>>,
    },
    Tool {
        tool_call_id: &'a str,
        content: TextOrParts<'a>,
    },
}

#[derive(Serialize)]
#[serde(untagged)]
enum TextOrParts<'a> {
    Text(Cow<'a, str>),
    Parts(Vec<TextPart<'a>>),
}

#[derive(Serialize)]
#[serde(untagged)]
enum UserContent<'a> {
    Text(Cow<'a, str>),
    Parts(Vec<UserPart<'a>>),
}

#[derive(Serialize)]
#[serde(untagged)]
enum UserPart<'a> {
    Text {
        #[serde(rename = "type")]
        kind: &'static str,
        text: Cow<'a, str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<&'a CompletionsCacheControl>,
    },
    Raw(Value),
}

#[derive(Serialize)]
struct TextPart<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    text: Cow<'a, str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<&'a CompletionsCacheControl>,
}

#[derive(Serialize)]
struct ToolCall<'a> {
    id: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    function: ToolCallFunction<'a>,
}

#[derive(Serialize)]
struct ToolCallFunction<'a> {
    name: &'a str,
    arguments: String,
}

/// Exact mapping from source `Part` indices to emitted content blocks for a
/// rendered `ChatMessage`.
#[derive(Clone, Debug)]
enum PartBlockMap {
    /// Message emitted no content blocks (e.g. assistant tool-calls-only).
    Empty,
    /// Message emitted a single content block (as either a string or one block
    /// merged into an adjacent user message). `last_emitted_part` is the source
    /// `Part` index whose boundary equals the end of this rendered block.
    Single { last_emitted_part: Option<usize> },
    /// Message emitted multiple content blocks; `source_parts[i]` is the source
    /// `Part` index that produced block `i`.
    Blocks(Vec<usize>),
}

impl PartBlockMap {
    fn block_count(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Single { .. } => 1,
            Self::Blocks(parts) => parts.len(),
        }
    }

    fn resolve_relative(&self, part_index: Option<usize>) -> Option<usize> {
        match (self, part_index) {
            (Self::Empty, _) => None,
            (Self::Single { .. }, None) => Some(0),
            (
                Self::Single {
                    last_emitted_part: Some(last),
                },
                Some(target),
            ) if *last == target => Some(0),
            (Self::Single { .. }, Some(_)) => None,
            (Self::Blocks(parts), None) => parts.len().checked_sub(1),
            (Self::Blocks(parts), Some(target)) => parts.iter().position(|&p| p == target),
        }
    }
}

/// Mapping from a single transcript `Item` to its rendered `ChatMessage`(s)
/// after empty-assistant omission and optional strict-alternation user merging.
#[derive(Clone, Debug)]
enum ItemMapping {
    Skipped,
    Single {
        message_index: usize,
        /// Starting block index inside `UserContent::Parts` when merged into a
        /// preceding `User` message; `0` otherwise.
        block_offset: usize,
        /// True when the wire message emits `tool_calls` separately after
        /// `content`, so the final content block does not represent the end of
        /// the entire item.
        ends_with_tool_calls: bool,
        parts: PartBlockMap,
    },
    ToolResults {
        /// `(part_index, message_index)` for each `Part::ToolResult` emitted.
        results: Vec<(usize, usize)>,
    },
}

fn build_messages<'a>(
    transcript: &'a [Arc<Item>],
    track_item_map: bool,
) -> Result<(Vec<ChatMessage<'a>>, Vec<ItemMapping>), CompletionsError> {
    let mut messages = Vec::with_capacity(transcript.len());
    let mut item_map = if track_item_map {
        Vec::with_capacity(transcript.len())
    } else {
        Vec::new()
    };

    for item in transcript {
        match item.kind {
            ItemKind::Tool => {
                let mut results = Vec::new();
                for (part_index, part) in item.parts.iter().enumerate() {
                    let Part::ToolResult(result) = part else {
                        return Err(CompletionsError::UnsupportedPart {
                            role: item.kind,
                            part_kind: part_kind(part),
                        });
                    };
                    let message_index = messages.len();
                    messages.push(ChatMessage::Tool {
                        tool_call_id: result.call_id.as_str(),
                        content: TextOrParts::Text(tool_output_to_cow(&result.output)),
                    });
                    if track_item_map {
                        results.push((part_index, message_index));
                    }
                }
                if track_item_map {
                    item_map.push(ItemMapping::ToolResults { results });
                }
            }
            ItemKind::System | ItemKind::Context => {
                let message_index = messages.len();
                let (content, last_emitted_part) = stringify_parts(&item.parts, item.kind)?;
                messages.push(ChatMessage::System {
                    content: TextOrParts::Text(content),
                });
                if track_item_map {
                    item_map.push(ItemMapping::Single {
                        message_index,
                        block_offset: 0,
                        ends_with_tool_calls: false,
                        parts: PartBlockMap::Single { last_emitted_part },
                    });
                }
            }
            ItemKind::Developer => {
                let message_index = messages.len();
                let (content, last_emitted_part) = stringify_parts(&item.parts, item.kind)?;
                messages.push(ChatMessage::Developer {
                    content: TextOrParts::Text(content),
                });
                if track_item_map {
                    item_map.push(ItemMapping::Single {
                        message_index,
                        block_offset: 0,
                        ends_with_tool_calls: false,
                        parts: PartBlockMap::Single { last_emitted_part },
                    });
                }
            }
            ItemKind::User => {
                let message_index = messages.len();
                let (content, parts) = build_user_content(&item.parts, track_item_map)?;
                messages.push(ChatMessage::User { content });
                if track_item_map {
                    item_map.push(ItemMapping::Single {
                        message_index,
                        block_offset: 0,
                        ends_with_tool_calls: false,
                        parts,
                    });
                }
            }
            ItemKind::Notification => {
                let message_index = messages.len();
                let (content, last_emitted_part) = stringify_parts(&item.parts, item.kind)?;
                messages.push(ChatMessage::User {
                    content: UserContent::Text(Cow::Owned(wrap_notification(&content))),
                });
                if track_item_map {
                    item_map.push(ItemMapping::Single {
                        message_index,
                        block_offset: 0,
                        ends_with_tool_calls: false,
                        parts: PartBlockMap::Single { last_emitted_part },
                    });
                }
            }
            ItemKind::Assistant => {
                if let Some((message, parts)) = build_assistant_message(item, track_item_map)? {
                    let message_index = messages.len();
                    let ends_with_tool_calls = matches!(
                        &message,
                        ChatMessage::Assistant { tool_calls, .. } if !tool_calls.is_empty()
                    );
                    messages.push(message);
                    if track_item_map {
                        item_map.push(ItemMapping::Single {
                            message_index,
                            block_offset: 0,
                            ends_with_tool_calls,
                            parts,
                        });
                    }
                } else if track_item_map {
                    item_map.push(ItemMapping::Skipped);
                }
            }
        }
    }

    Ok((messages, item_map))
}

/// Wrap a notification's plain text in `<system-reminder>` so the model
/// reads it as a side-channel signal rather than a user turn. Same
/// convention as Anthropic's reference harness.
fn wrap_notification(text: &str) -> String {
    format!("<system-reminder>\n{text}\n</system-reminder>")
}

/// Build an assistant message, returning `None` when the item collapses to
/// no content and no tool calls. Emitting such an item produces
/// `{"content": null, "tool_calls": []}` which OpenAI rejects with
/// "Either content or tool_calls must be set".
fn build_assistant_message<'a>(
    item: &'a Item,
    track_parts: bool,
) -> Result<Option<(ChatMessage<'a>, PartBlockMap)>, CompletionsError> {
    let mut tool_calls = Vec::new();
    let mut content_parts: Vec<TextPart<'a>> = Vec::new();
    let mut emitted_indices: Vec<usize> = Vec::new();

    for (part_index, part) in item.parts.iter().enumerate() {
        match part {
            Part::Text(text) => {
                if !text.text.is_empty() {
                    content_parts.push(TextPart {
                        kind: "text",
                        text: Cow::Borrowed(text.text.as_str()),
                        cache_control: None,
                    });
                    if track_parts {
                        emitted_indices.push(part_index);
                    }
                }
            }
            Part::Structured(structured) => {
                content_parts.push(TextPart {
                    kind: "text",
                    text: Cow::Owned(
                        serde_json::to_string(&structured.value)
                            .map_err(CompletionsError::Serialize)?,
                    ),
                    cache_control: None,
                });
                if track_parts {
                    emitted_indices.push(part_index);
                }
            }
            Part::Reasoning(reasoning) => {
                if let Some(summary) = &reasoning.summary {
                    content_parts.push(TextPart {
                        kind: "text",
                        text: Cow::Borrowed(summary.as_str()),
                        cache_control: None,
                    });
                    if track_parts {
                        emitted_indices.push(part_index);
                    }
                }
            }
            Part::ToolCall(call) => {
                tool_calls.push(ToolCall {
                    id: call.id.as_str(),
                    kind: "function",
                    function: ToolCallFunction {
                        name: call.name.as_str(),
                        arguments: serde_json::to_string(&call.input)
                            .map_err(CompletionsError::Serialize)?,
                    },
                });
            }
            Part::ToolResult(_) | Part::Media(_) | Part::File(_) | Part::Custom(_) => {
                return Err(CompletionsError::UnsupportedPart {
                    role: item.kind,
                    part_kind: part_kind(part),
                });
            }
        }
    }

    let (content, part_map) = match content_parts.len() {
        0 => (None, PartBlockMap::Empty),
        1 => (
            Some(TextOrParts::Text(
                content_parts.pop().expect("len == 1").text,
            )),
            PartBlockMap::Single {
                last_emitted_part: emitted_indices.first().copied(),
            },
        ),
        _ => (
            Some(TextOrParts::Parts(content_parts)),
            PartBlockMap::Blocks(emitted_indices),
        ),
    };

    if content.is_none() && tool_calls.is_empty() {
        return Ok(None);
    }

    Ok(Some((
        ChatMessage::Assistant {
            content,
            tool_calls,
        },
        part_map,
    )))
}

fn build_user_content<'a>(
    parts: &'a [Part],
    track_parts: bool,
) -> Result<(UserContent<'a>, PartBlockMap), CompletionsError> {
    if let [Part::Text(text)] = parts {
        return Ok((
            UserContent::Text(Cow::Borrowed(text.text.as_str())),
            PartBlockMap::Single {
                last_emitted_part: Some(0),
            },
        ));
    }
    let mut content = Vec::new();
    let mut emitted_indices = Vec::new();

    for (part_index, part) in parts.iter().enumerate() {
        match part {
            Part::Text(text) => {
                content.push(UserPart::Text {
                    kind: "text",
                    text: Cow::Borrowed(text.text.as_str()),
                    cache_control: None,
                });
                if track_parts {
                    emitted_indices.push(part_index);
                }
            }
            Part::Structured(structured) => {
                content.push(UserPart::Text {
                    kind: "text",
                    text: Cow::Owned(
                        serde_json::to_string_pretty(&structured.value)
                            .map_err(CompletionsError::Serialize)?,
                    ),
                    cache_control: None,
                });
                if track_parts {
                    emitted_indices.push(part_index);
                }
            }
            Part::Reasoning(reasoning) => {
                if let Some(summary) = &reasoning.summary {
                    content.push(UserPart::Text {
                        kind: "text",
                        text: Cow::Borrowed(summary.as_str()),
                        cache_control: None,
                    });
                    if track_parts {
                        emitted_indices.push(part_index);
                    }
                }
            }
            Part::Media(media) => {
                content.push(UserPart::Raw(media_to_content(media)?));
                if track_parts {
                    emitted_indices.push(part_index);
                }
            }
            Part::File(file) => {
                match file_to_content(file)? {
                    Value::Object(mut obj)
                        if obj.get("type").and_then(Value::as_str) == Some("text")
                            && matches!(obj.get("text"), Some(Value::String(_))) =>
                    {
                        let Some(Value::String(text)) = obj.remove("text") else {
                            unreachable!();
                        };
                        content.push(UserPart::Text {
                            kind: "text",
                            text: Cow::Owned(text),
                            cache_control: None,
                        });
                    }
                    other => content.push(UserPart::Raw(other)),
                }
                if track_parts {
                    emitted_indices.push(part_index);
                }
            }
            Part::ToolCall(_) | Part::ToolResult(_) | Part::Custom(_) => {
                return Err(CompletionsError::UnsupportedPart {
                    role: ItemKind::User,
                    part_kind: part_kind(part),
                });
            }
        }
    }

    if content.len() == 1
        && matches!(content[0], UserPart::Text { .. })
        && let Some(UserPart::Text { text, .. }) = content.pop()
    {
        Ok((
            UserContent::Text(text),
            PartBlockMap::Single {
                last_emitted_part: emitted_indices.first().copied(),
            },
        ))
    } else if content.is_empty() {
        Ok((UserContent::Parts(content), PartBlockMap::Empty))
    } else {
        Ok((
            UserContent::Parts(content),
            PartBlockMap::Blocks(emitted_indices),
        ))
    }
}

fn stringify_parts<'a>(
    parts: &'a [Part],
    role: ItemKind,
) -> Result<(Cow<'a, str>, Option<usize>), CompletionsError> {
    let mut first: Option<Cow<'a, str>> = None;
    let mut joined: Option<String> = None;
    let mut last_emitted: Option<usize> = None;

    for (part_index, part) in parts.iter().enumerate() {
        let segment: Cow<'a, str> = match part {
            Part::Text(text) => Cow::Borrowed(text.text.as_str()),
            Part::Structured(structured) => Cow::Owned(
                serde_json::to_string_pretty(&structured.value)
                    .map_err(CompletionsError::Serialize)?,
            ),
            Part::Reasoning(reasoning) => {
                let Some(summary) = &reasoning.summary else {
                    continue;
                };
                Cow::Borrowed(summary.as_str())
            }
            _ => {
                return Err(CompletionsError::UnsupportedPart {
                    role,
                    part_kind: part_kind(part),
                });
            }
        };
        last_emitted = Some(part_index);
        if let Some(buf) = &mut joined {
            buf.push_str("\n\n");
            buf.push_str(&segment);
        } else if let Some(prev) = first.take() {
            let mut buf = String::with_capacity(prev.len() + 2 + segment.len());
            buf.push_str(&prev);
            buf.push_str("\n\n");
            buf.push_str(&segment);
            joined = Some(buf);
        } else {
            first = Some(segment);
        }
    }

    let text = match (joined, first) {
        (Some(buf), _) => Cow::Owned(buf),
        (None, Some(single)) => single,
        (None, None) => Cow::Borrowed(""),
    };
    Ok((text, last_emitted))
}

fn tool_output_to_cow(output: &agentkit_core::ToolOutput) -> Cow<'_, str> {
    match output {
        agentkit_core::ToolOutput::Text(text) => Cow::Borrowed(text.as_str()),
        agentkit_core::ToolOutput::Structured(value) => Cow::Owned(value.to_string()),
        agentkit_core::ToolOutput::Parts(parts) => {
            Cow::Owned(serde_json::to_string(parts).unwrap_or_else(|_| "[]".into()))
        }
        agentkit_core::ToolOutput::Files(files) => {
            Cow::Owned(serde_json::to_string(files).unwrap_or_else(|_| "[]".into()))
        }
    }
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

// ---------------------------------------------------------------------------
// Strict alternation: merge adjacent user-role messages
// ---------------------------------------------------------------------------

/// Merge consecutive `user`-role messages into a single message. Required
/// for providers that enforce strict `user`/`assistant` alternation in
/// their chat templates — notably vLLM-served Mistral
/// (https://github.com/vllm-project/vllm/issues/6862) and the Mistral
/// hosted API. Tool messages are left untouched: they participate in the
/// `assistant → tool* → assistant` pattern that those templates do allow.
fn merge_consecutive_user_messages<'a>(
    messages: &mut Vec<ChatMessage<'a>>,
    item_map: &mut [ItemMapping],
) {
    let mut merged: Vec<ChatMessage<'a>> = Vec::with_capacity(messages.len());
    // Maps each pre-merge message index -> `(new_message_index, block_offset)`.
    let mut remap: Vec<(usize, usize)> = Vec::with_capacity(messages.len());

    for message in messages.drain(..) {
        match (merged.last_mut(), message) {
            (Some(ChatMessage::User { content: prev }), ChatMessage::User { content: next }) => {
                let block_offset = merge_user_content(prev, next);
                let new_index = merged.len() - 1;
                remap.push((new_index, block_offset));
            }
            (_, message) => {
                let new_index = merged.len();
                merged.push(message);
                remap.push((new_index, 0));
            }
        }
    }

    *messages = merged;

    for mapping in item_map {
        match mapping {
            ItemMapping::Skipped => {}
            ItemMapping::Single {
                message_index,
                block_offset,
                ..
            } => {
                let (new_idx, added_offset) = remap[*message_index];
                *message_index = new_idx;
                *block_offset += added_offset;
            }
            ItemMapping::ToolResults { results } => {
                for (_, message_index) in results {
                    *message_index = remap[*message_index].0;
                }
            }
        }
    }
}

fn merge_user_content<'a>(prev: &mut UserContent<'a>, next: UserContent<'a>) -> usize {
    let prev_parts =
        take_user_content_as_parts(std::mem::replace(prev, UserContent::Parts(Vec::new())));
    let prev_len = prev_parts.len();
    let next_parts = take_user_content_as_parts(next);
    let mut combined = prev_parts;
    combined.extend(next_parts);
    *prev = UserContent::Parts(combined);
    prev_len
}

fn take_user_content_as_parts<'a>(content: UserContent<'a>) -> Vec<UserPart<'a>> {
    match content {
        UserContent::Text(text) => vec![UserPart::Text {
            kind: "text",
            text,
            cache_control: None,
        }],
        UserContent::Parts(parts) => parts,
    }
}

// ---------------------------------------------------------------------------
// Explicit prompt cache breakpoints (direct typed placement)
// ---------------------------------------------------------------------------

fn apply_explicit_prompt_cache<'a>(
    messages: &mut [ChatMessage<'a>],
    tools: &mut [ToolDefinition<'a>],
    extra_fields: &mut Map<String, Value>,
    config_fields: &mut Map<String, Value>,
    item_map: &[ItemMapping],
    explicit: &'a CompletionsExplicitPromptCache,
) -> Result<(), CompletionsError> {
    let max = explicit.max_breakpoints;
    if max == 0 {
        if explicit.required && !explicit.breakpoints.is_empty() {
            return Err(CompletionsError::Protocol(
                "provider does not support explicit prompt cache breakpoints (max_breakpoints = 0)"
                    .into(),
            ));
        }
        return Ok(());
    }
    let selected = if explicit.breakpoints.len() > max {
        &explicit.breakpoints[explicit.breakpoints.len() - max..]
    } else {
        &explicit.breakpoints[..]
    };

    let mut unsupported = Vec::new();
    for breakpoint in selected {
        let applied = match breakpoint {
            PromptCacheBreakpoint::ToolsEnd => apply_cache_control_to_last_tool(
                tools,
                extra_fields,
                config_fields,
                &explicit.cache_control,
            ),
            PromptCacheBreakpoint::TranscriptItemEnd { index } => {
                resolve_item_target(item_map, *index).is_some_and(|(message_index, block_index)| {
                    apply_cache_control_to_message(
                        messages,
                        message_index,
                        block_index,
                        &explicit.cache_control,
                    )
                })
            }
            PromptCacheBreakpoint::TranscriptPartEnd {
                item_index,
                part_index,
            } => resolve_part_target(item_map, *item_index, *part_index).is_some_and(
                |(message_index, block_index)| {
                    apply_cache_control_to_message(
                        messages,
                        message_index,
                        block_index,
                        &explicit.cache_control,
                    )
                },
            ),
        };
        if !applied {
            unsupported.push(format!("{breakpoint:?}"));
        }
    }

    if !unsupported.is_empty() && explicit.required {
        return Err(CompletionsError::Protocol(format!(
            "provider could not apply required cache breakpoints: {}",
            unsupported.join(", ")
        )));
    }

    Ok(())
}

fn apply_cache_control_to_last_tool<'a>(
    tools: &mut [ToolDefinition<'a>],
    extra_fields: &mut Map<String, Value>,
    config_fields: &mut Map<String, Value>,
    cache_control: &'a CompletionsCacheControl,
) -> bool {
    if let Some(tool) = tools.last_mut() {
        tool.cache_control = Some(cache_control);
        return true;
    }
    let wire_tools = extra_fields
        .get_mut("tools")
        .or_else(|| config_fields.get_mut("tools"));
    if let Some(Value::Array(raw_tools)) = wire_tools
        && let Some(Value::Object(last_tool)) = raw_tools.last_mut()
        && let Ok(value) = serde_json::to_value(cache_control)
    {
        last_tool.insert("cache_control".into(), value);
        return true;
    }
    false
}

/// Resolves an item-end breakpoint to `(message_index, block_index)`.
///
/// When `target_index` emitted no wire message at all (an elided empty
/// assistant or empty tool item), walks backward to the preceding rendered
/// item whose end represents the exact same prompt prefix.
fn resolve_item_target(item_map: &[ItemMapping], target_index: usize) -> Option<(usize, usize)> {
    if target_index >= item_map.len() {
        return None;
    }
    for mapping in item_map[..=target_index].iter().rev() {
        match mapping {
            ItemMapping::Skipped => continue,
            ItemMapping::ToolResults { results } if results.is_empty() => continue,
            ItemMapping::ToolResults { results } => {
                return results.last().map(|&(_, msg_idx)| (msg_idx, 0));
            }
            ItemMapping::Single {
                message_index,
                block_offset,
                ends_with_tool_calls,
                parts,
            } => {
                if *ends_with_tool_calls {
                    return None;
                }
                let relative = parts.resolve_relative(None)?;
                return Some((*message_index, block_offset.checked_add(relative)?));
            }
        }
    }
    None
}

fn resolve_part_target(
    item_map: &[ItemMapping],
    target_item_index: usize,
    target_part_index: usize,
) -> Option<(usize, usize)> {
    match item_map.get(target_item_index)? {
        ItemMapping::Skipped => None,
        ItemMapping::Single {
            message_index,
            block_offset,
            parts,
            ..
        } => {
            if parts.block_count() == 0 {
                return None;
            }
            let relative = parts.resolve_relative(Some(target_part_index))?;
            Some((*message_index, block_offset.checked_add(relative)?))
        }
        ItemMapping::ToolResults { results } => results
            .iter()
            .find(|&&(p_idx, _)| p_idx == target_part_index)
            .map(|&(_, msg_idx)| (msg_idx, 0)),
    }
}

fn apply_cache_control_to_message<'a>(
    messages: &mut [ChatMessage<'a>],
    message_index: usize,
    block_index: usize,
    cache_control: &'a CompletionsCacheControl,
) -> bool {
    let Some(message) = messages.get_mut(message_index) else {
        return false;
    };

    match message {
        ChatMessage::System { content }
        | ChatMessage::Developer { content }
        | ChatMessage::Tool { content, .. }
        | ChatMessage::Assistant {
            content: Some(content),
            ..
        } => apply_cache_control_to_text_or_parts(content, block_index, cache_control),
        ChatMessage::Assistant { content: None, .. } => false,
        ChatMessage::User { content } => {
            apply_cache_control_to_user_content(content, block_index, cache_control)
        }
    }
}

fn apply_cache_control_to_text_or_parts<'a>(
    content: &mut TextOrParts<'a>,
    block_index: usize,
    cache_control: &'a CompletionsCacheControl,
) -> bool {
    match content {
        TextOrParts::Parts(blocks) => {
            let Some(block) = blocks.get_mut(block_index) else {
                return false;
            };
            block.cache_control = Some(cache_control);
            true
        }
        TextOrParts::Text(_) => {
            if block_index != 0 {
                return false;
            }
            let TextOrParts::Text(text) =
                std::mem::replace(content, TextOrParts::Text(Cow::Borrowed("")))
            else {
                unreachable!()
            };
            *content = TextOrParts::Parts(vec![TextPart {
                kind: "text",
                text,
                cache_control: Some(cache_control),
            }]);
            true
        }
    }
}

fn apply_cache_control_to_user_content<'a>(
    content: &mut UserContent<'a>,
    block_index: usize,
    cache_control: &'a CompletionsCacheControl,
) -> bool {
    match content {
        UserContent::Parts(blocks) => {
            let Some(block) = blocks.get_mut(block_index) else {
                return false;
            };
            match block {
                UserPart::Text {
                    cache_control: slot,
                    ..
                } => {
                    *slot = Some(cache_control);
                    true
                }
                UserPart::Raw(Value::Object(obj)) => {
                    if let Ok(value) = serde_json::to_value(cache_control) {
                        obj.insert("cache_control".into(), value);
                        true
                    } else {
                        false
                    }
                }
                UserPart::Raw(_) => false,
            }
        }
        UserContent::Text(_) => {
            if block_index != 0 {
                return false;
            }
            let UserContent::Text(text) =
                std::mem::replace(content, UserContent::Text(Cow::Borrowed("")))
            else {
                unreachable!()
            };
            *content = UserContent::Parts(vec![UserPart::Text {
                kind: "text",
                text,
                cache_control: Some(cache_control),
            }]);
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;

    use agentkit_core::{
        Item, ItemKind, MetadataMap, Part, ReasoningPart, SessionId, TextPart as CoreTextPart,
        ToolCallPart, ToolOutput, ToolResultPart, TurnId,
    };
    use agentkit_loop::{LoopError, PromptCacheRequest, PromptCacheStrategy, TurnRequest};
    use agentkit_tools_core::{ToolName, ToolSpec};
    use serde::Serialize;
    use serde_json::json;

    use super::*;

    #[derive(Clone, Serialize)]
    struct TestConfig {
        model: String,
    }

    #[derive(Clone)]
    struct TestProvider {
        strict_alternation: bool,
        streaming: bool,
    }

    impl TestProvider {
        fn lenient() -> Self {
            Self {
                strict_alternation: false,
                streaming: false,
            }
        }
        fn strict() -> Self {
            Self {
                strict_alternation: true,
                streaming: false,
            }
        }
        fn streaming() -> Self {
            Self {
                strict_alternation: false,
                streaming: true,
            }
        }
    }

    impl CompletionsProvider for TestProvider {
        type Config = TestConfig;

        fn provider_name(&self) -> &str {
            "test"
        }

        fn endpoint_url(&self) -> &str {
            "https://example.test/v1/chat/completions"
        }

        fn config(&self) -> &Self::Config {
            static CONFIG: OnceLock<TestConfig> = OnceLock::new();
            CONFIG.get_or_init(|| TestConfig {
                model: "test-model".into(),
            })
        }

        fn requires_alternating_roles(&self) -> bool {
            self.strict_alternation
        }

        fn streaming(&self) -> bool {
            self.streaming
        }

        fn prompt_cache_plan(
            &self,
            request: &TurnRequest,
        ) -> Result<crate::CompletionsPromptCachePlan, LoopError> {
            let mut plan = crate::CompletionsPromptCachePlan::default();
            if request.cache.is_some() {
                plan.extra_fields
                    .insert("cache_hook".into(), Value::Bool(true));
            }
            Ok(plan)
        }

        fn stream_options(&self) -> Option<CompletionsStreamOptions> {
            Some(CompletionsStreamOptions::include_usage())
        }
    }

    fn turn_request(transcript: Vec<Item>, available_tools: Vec<ToolSpec>) -> TurnRequest {
        TurnRequest {
            session_id: SessionId::new("session"),
            turn_id: TurnId::new("turn-1"),
            transcript: transcript.into_iter().map(std::sync::Arc::new).collect(),
            available_tools: available_tools
                .into_iter()
                .map(std::sync::Arc::new)
                .collect(),
            cache: None,
            metadata: MetadataMap::new(),
        }
    }

    #[test]
    fn applies_provider_cache_hook() {
        let body = build_request_body(
            &TestProvider::lenient(),
            &TurnRequest {
                cache: Some(PromptCacheRequest::best_effort(
                    PromptCacheStrategy::Automatic,
                )),
                ..turn_request(vec![Item::text(ItemKind::User, "hi")], Vec::new())
            },
        )
        .unwrap();

        assert_eq!(body.get("cache_hook"), Some(&Value::Bool(true)));
    }

    #[test]
    fn streaming_provider_sets_stream_true_and_applies_options() {
        let body = build_request_body(
            &TestProvider::streaming(),
            &turn_request(vec![Item::text(ItemKind::User, "hi")], Vec::new()),
        )
        .unwrap();

        assert_eq!(body.get("stream"), Some(&Value::Bool(true)));
        assert_eq!(
            body.get("stream_options"),
            Some(&json!({ "include_usage": true }))
        );
    }

    #[test]
    fn buffered_provider_sets_stream_false() {
        let body = build_request_body(
            &TestProvider::lenient(),
            &turn_request(vec![Item::text(ItemKind::User, "hi")], Vec::new()),
        )
        .unwrap();

        assert_eq!(body.get("stream"), Some(&Value::Bool(false)));
        assert!(body.get("stream_options").is_none());
    }

    #[test]
    fn notification_renders_as_user_role_with_system_reminder() {
        let body = build_request_body(
            &TestProvider::lenient(),
            &turn_request(
                vec![Item::new(
                    ItemKind::Notification,
                    vec![
                        Part::text("background task done: ok"),
                        Part::structured(serde_json::json!({ "typed": true })),
                    ],
                )],
                Vec::new(),
            ),
        )
        .unwrap();

        let messages = body.get("messages").unwrap().as_array().unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0]["role"], "user");
        let text = messages[0]["content"].as_str().unwrap();
        assert!(text.starts_with("<system-reminder>"));
        assert!(text.ends_with("</system-reminder>"));
        assert!(text.contains("background task done: ok"));
        assert!(text.contains("\"typed\": true"));
    }

    #[test]
    fn assistant_text_only_omits_tool_calls_field() {
        // OpenAI rejects assistant messages that include `tool_calls: []`
        // (code: empty_array). Verify we omit the field entirely when
        // there are no tool calls.
        let body = build_request_body(
            &TestProvider::lenient(),
            &turn_request(
                vec![
                    Item::text(ItemKind::User, "hi"),
                    Item::text(ItemKind::Assistant, "hello"),
                ],
                Vec::new(),
            ),
        )
        .unwrap();

        let assistant = &body["messages"][1];
        assert_eq!(assistant["role"], "assistant");
        assert_eq!(assistant["content"], "hello");
        assert!(
            assistant.get("tool_calls").is_none(),
            "tool_calls must be omitted when empty, got {assistant}",
        );
    }

    #[test]
    fn assistant_tool_call_omits_content_field() {
        // Conversely, when there's only a tool call and no text, omit
        // `content` rather than emitting `content: null`. Keeps the wire
        // payload minimal and avoids tripping strict OpenAI-compatible
        // shims that reject explicit-null content.
        let body = build_request_body(
            &TestProvider::lenient(),
            &turn_request(
                vec![
                    Item::text(ItemKind::User, "go"),
                    Item::new(
                        ItemKind::Assistant,
                        vec![Part::ToolCall(ToolCallPart::new(
                            "call-1",
                            "search",
                            json!({ "q": "x" }),
                        ))],
                    ),
                ],
                Vec::new(),
            ),
        )
        .unwrap();

        let assistant = &body["messages"][1];
        assert_eq!(assistant["role"], "assistant");
        assert!(
            assistant.get("content").is_none(),
            "content must be omitted when assistant has only tool calls, got {assistant}",
        );
        assert_eq!(assistant["tool_calls"][0]["id"], "call-1");
        assert_eq!(assistant["tool_calls"][0]["type"], "function");
        assert_eq!(assistant["tool_calls"][0]["function"]["name"], "search");
    }

    #[test]
    fn empty_assistant_item_is_skipped() {
        // An assistant Item whose parts all filter to empty (e.g. blank
        // text + reasoning without summary) would produce `{content:null,
        // tool_calls:[]}` — invalid for OpenAI. Skip the message instead.
        let blank_text = CoreTextPart {
            text: String::new(),
            metadata: MetadataMap::new(),
        };
        let summaryless = ReasoningPart {
            summary: None,
            data: None,
            redacted: false,
            metadata: MetadataMap::new(),
        };

        let body = build_request_body(
            &TestProvider::lenient(),
            &turn_request(
                vec![
                    Item::text(ItemKind::User, "hi"),
                    Item::new(
                        ItemKind::Assistant,
                        vec![Part::Text(blank_text), Part::Reasoning(summaryless)],
                    ),
                    Item::text(ItemKind::User, "still there?"),
                ],
                Vec::new(),
            ),
        )
        .unwrap();

        let messages = body["messages"].as_array().unwrap();
        // empty assistant collapsed away — only the two user messages remain
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0]["role"], "user");
        assert_eq!(messages[1]["role"], "user");
    }

    #[test]
    fn rejects_invalid_tool_name() {
        let err = build_request_body(
            &TestProvider::lenient(),
            &turn_request(
                vec![Item::text(ItemKind::User, "hi")],
                vec![ToolSpec::new(
                    ToolName("bad.name".into()),
                    "",
                    json!({ "type": "object" }),
                )],
            ),
        )
        .unwrap_err();

        assert!(matches!(err, CompletionsError::InvalidToolName(ref name) if name == "bad.name"));
    }

    #[test]
    fn omits_tools_field_when_no_tools() {
        let body = build_request_body(
            &TestProvider::lenient(),
            &turn_request(vec![Item::text(ItemKind::User, "hi")], Vec::new()),
        )
        .unwrap();

        assert!(body.get("tools").is_none());
    }

    #[test]
    fn strict_alternation_merges_adjacent_user_messages() {
        // With strict alternation, the user → notification sequence must
        // collapse into a single user message. Verifies the merge path
        // used for vLLM-served Mistral and Perplexity routes.
        let body = build_request_body(
            &TestProvider::strict(),
            &turn_request(
                vec![
                    Item::text(ItemKind::User, "first"),
                    Item::notification("background event"),
                    Item::text(ItemKind::Assistant, "ack"),
                    Item::text(ItemKind::User, "follow-up A"),
                    Item::text(ItemKind::User, "follow-up B"),
                ],
                Vec::new(),
            ),
        )
        .unwrap();

        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0]["role"], "user");
        assert!(messages[0]["content"].is_array());
        let parts = messages[0]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["text"], "first");
        assert!(
            parts[1]["text"]
                .as_str()
                .unwrap()
                .contains("<system-reminder>")
        );

        assert_eq!(messages[1]["role"], "assistant");
        assert_eq!(messages[2]["role"], "user");
        let parts = messages[2]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["text"], "follow-up A");
        assert_eq!(parts[1]["text"], "follow-up B");
    }

    #[test]
    fn lenient_provider_keeps_consecutive_user_messages_separate() {
        let body = build_request_body(
            &TestProvider::lenient(),
            &turn_request(
                vec![
                    Item::text(ItemKind::User, "one"),
                    Item::text(ItemKind::User, "two"),
                ],
                Vec::new(),
            ),
        )
        .unwrap();

        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 2);
    }

    #[test]
    fn tool_message_round_trips() {
        let body = build_request_body(
            &TestProvider::lenient(),
            &turn_request(
                vec![
                    Item::text(ItemKind::User, "go"),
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
                ],
                Vec::new(),
            ),
        )
        .unwrap();

        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages[2]["role"], "tool");
        assert_eq!(messages[2]["tool_call_id"], "call-1");
        assert_eq!(messages[2]["content"], "hit");
    }

    #[test]
    fn standalone_file_placeholder_collapses_to_string_content() {
        let file = agentkit_core::FilePart::named(
            "report.pdf",
            agentkit_core::DataRef::Uri("https://example.test/report.pdf".into()),
        )
        .with_mime_type("application/pdf");
        let parts = [Part::File(file)];
        let (content, _) = build_user_content(&parts, false).unwrap();
        assert_eq!(
            serde_json::to_value(content).unwrap(),
            json!("Attached file: report.pdf (application/pdf)")
        );
    }

    #[test]
    fn explicit_cache_breakpoints_place_on_tools_skipped_assistant_and_merged_users() {
        #[derive(Clone)]
        struct ExplicitCacheProvider {
            strict: bool,
            breakpoints: Vec<PromptCacheBreakpoint>,
            required: bool,
            max_breakpoints: usize,
            config: Value,
        }
        impl CompletionsProvider for ExplicitCacheProvider {
            type Config = Value;
            fn provider_name(&self) -> &str {
                "explicit"
            }
            fn endpoint_url(&self) -> &str {
                "https://example.test/v1/chat/completions"
            }
            fn config(&self) -> &Self::Config {
                &self.config
            }
            fn requires_alternating_roles(&self) -> bool {
                self.strict
            }
            fn prompt_cache_plan(
                &self,
                _request: &TurnRequest,
            ) -> Result<crate::CompletionsPromptCachePlan, LoopError> {
                Ok(crate::CompletionsPromptCachePlan {
                    explicit: Some(CompletionsExplicitPromptCache {
                        breakpoints: self.breakpoints.clone(),
                        cache_control: CompletionsCacheControl::ephemeral_with_ttl("1h"),
                        required: self.required,
                        max_breakpoints: self.max_breakpoints,
                    }),
                    ..Default::default()
                })
            }
        }

        let tools = vec![
            ToolSpec::new(ToolName::new("alpha"), "a", json!({"type": "object"})),
            ToolSpec::new(ToolName::new("beta"), "b", json!({"type": "object"})),
        ];
        // Item 0: user "first", Item 1: empty assistant (skipped!), Item 2: user "second"
        // With strict alternation, items 0 and 2 merge into messages[0] as 2 blocks.
        let req = turn_request(
            vec![
                Item::text(ItemKind::User, "first"),
                Item::new(ItemKind::Assistant, vec![Part::Text(CoreTextPart::new(""))]),
                Item::text(ItemKind::User, "second"),
            ],
            tools,
        );
        let provider = ExplicitCacheProvider {
            strict: true,
            breakpoints: vec![
                PromptCacheBreakpoint::ToolsEnd,
                PromptCacheBreakpoint::TranscriptItemEnd { index: 2 },
            ],
            required: true,
            max_breakpoints: 4,
            config: json!({"model": "claude-test"}),
        };
        let body = build_request_body(&provider, &req).unwrap();
        assert!(body["tools"][0].get("cache_control").is_none());
        assert_eq!(
            body["tools"][1]["cache_control"],
            json!({"type": "ephemeral", "ttl": "1h"})
        );
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 1);
        assert!(messages[0]["content"][0].get("cache_control").is_none());
        assert_eq!(
            messages[0]["content"][1]["cache_control"],
            json!({"type": "ephemeral", "ttl": "1h"})
        );

        // Elided empty assistant item-end resolves cleanly to the preceding rendered prefix (item 0).
        let elided_prefix = ExplicitCacheProvider {
            strict: false,
            breakpoints: vec![PromptCacheBreakpoint::TranscriptItemEnd { index: 1 }],
            required: true,
            max_breakpoints: 4,
            config: json!({"model": "claude-test"}),
        };
        let body = build_request_body(&elided_prefix, &req).unwrap();
        assert_eq!(
            body["messages"][0]["content"][0]["cache_control"],
            json!({"type": "ephemeral", "ttl": "1h"})
        );
        assert_eq!(body["messages"][1]["content"], "second");

        // Multipart notification merged with a following user message still honors item-end on item 0.
        let notif_req = turn_request(
            vec![
                Item::new(
                    ItemKind::Notification,
                    vec![Part::text("part a"), Part::text("part b")],
                ),
                Item::text(ItemKind::User, "new user"),
            ],
            Vec::new(),
        );
        let notif_provider = ExplicitCacheProvider {
            strict: true,
            breakpoints: vec![PromptCacheBreakpoint::TranscriptItemEnd { index: 0 }],
            required: true,
            max_breakpoints: 4,
            config: json!({"model": "claude-test"}),
        };
        let body = build_request_body(&notif_provider, &notif_req).unwrap();
        assert_eq!(
            body["messages"][0]["content"][0]["cache_control"],
            json!({"type": "ephemeral", "ttl": "1h"})
        );
        assert!(
            body["messages"][0]["content"][1]
                .get("cache_control")
                .is_none()
        );

        // User item with omitted summaryless reasoning followed by text honors TranscriptPartEnd(0, 1) standalone.
        let omitted_reasoning_req = turn_request(
            vec![Item::new(
                ItemKind::User,
                vec![
                    Part::Reasoning(ReasoningPart {
                        summary: None,
                        data: None,
                        redacted: false,
                        metadata: MetadataMap::new(),
                    }),
                    Part::text("kept text"),
                ],
            )],
            Vec::new(),
        );
        let part_provider = ExplicitCacheProvider {
            strict: false,
            breakpoints: vec![PromptCacheBreakpoint::TranscriptPartEnd {
                item_index: 0,
                part_index: 1,
            }],
            required: true,
            max_breakpoints: 4,
            config: json!({"model": "claude-test"}),
        };
        let body = build_request_body(&part_provider, &omitted_reasoning_req).unwrap();
        assert_eq!(
            body["messages"][0]["content"][0]["cache_control"],
            json!({"type": "ephemeral", "ttl": "1h"})
        );

        // ToolsEnd falls back to config-supplied `tools` when `available_tools` is empty.
        let fallback_tools_provider = ExplicitCacheProvider {
            strict: false,
            breakpoints: vec![PromptCacheBreakpoint::ToolsEnd],
            required: true,
            max_breakpoints: 4,
            config: json!({
                "model": "claude-test",
                "tools": [{"type": "function", "function": {"name": "search", "parameters": {}}}]
            }),
        };
        let body = build_request_body(
            &fallback_tools_provider,
            &turn_request(vec![Item::text(ItemKind::User, "hi")], Vec::new()),
        )
        .unwrap();
        assert_eq!(
            body["tools"][0]["cache_control"],
            json!({"type": "ephemeral", "ttl": "1h"})
        );

        // Nonempty required plan with max_breakpoints = 0 must fail cleanly.
        let zero_budget = ExplicitCacheProvider {
            strict: false,
            breakpoints: vec![PromptCacheBreakpoint::ToolsEnd],
            required: true,
            max_breakpoints: 0,
            config: json!({"model": "claude-test"}),
        };
        assert!(build_request_body(&zero_budget, &req).is_err());

        // Assistant item with text + tool call must reject required TranscriptItemEnd
        // because tool calls are emitted separately after content; TranscriptPartEnd(0, 0)
        // on the text part itself still succeeds.
        let assistant_with_call = turn_request(
            vec![Item::new(
                ItemKind::Assistant,
                vec![
                    Part::text("Let me check."),
                    Part::ToolCall(ToolCallPart::new("call-1", "search", json!({"q": "x"}))),
                ],
            )],
            Vec::new(),
        );
        let item_end_on_tool_call = ExplicitCacheProvider {
            strict: false,
            breakpoints: vec![PromptCacheBreakpoint::TranscriptItemEnd { index: 0 }],
            required: true,
            max_breakpoints: 4,
            config: json!({"model": "claude-test"}),
        };
        assert!(build_request_body(&item_end_on_tool_call, &assistant_with_call).is_err());
        let part_end_on_text = ExplicitCacheProvider {
            strict: false,
            breakpoints: vec![PromptCacheBreakpoint::TranscriptPartEnd {
                item_index: 0,
                part_index: 0,
            }],
            required: true,
            max_breakpoints: 4,
            config: json!({"model": "claude-test"}),
        };
        let body = build_request_body(&part_end_on_text, &assistant_with_call).unwrap();
        assert_eq!(
            body["messages"][0]["content"][0]["cache_control"],
            json!({"type": "ephemeral", "ttl": "1h"})
        );
    }

    #[test]
    fn config_stream_options_preserved_and_per_turn_overrides_honored() {
        #[derive(Clone)]
        struct OverrideProvider {
            config: Value,
            extra: Map<String, Value>,
        }
        impl CompletionsProvider for OverrideProvider {
            type Config = Value;
            fn provider_name(&self) -> &str {
                "override"
            }
            fn endpoint_url(&self) -> &str {
                "https://example.test/v1/chat/completions"
            }
            fn config(&self) -> &Self::Config {
                &self.config
            }
            fn streaming(&self) -> bool {
                true
            }
            fn stream_options(&self) -> Option<CompletionsStreamOptions> {
                Some(CompletionsStreamOptions::include_usage())
            }
            fn prompt_cache_plan(
                &self,
                _request: &TurnRequest,
            ) -> Result<crate::CompletionsPromptCachePlan, LoopError> {
                Ok(crate::CompletionsPromptCachePlan {
                    prompt_cache_key: Some("plan-key".into()),
                    extra_fields: self.extra.clone(),
                    ..Default::default()
                })
            }
        }

        let mut extra = Map::new();
        extra.insert("user".into(), json!("tenant-17"));
        extra.insert("custom".into(), json!("ok"));
        let provider = OverrideProvider {
            config: json!({
                "model": "gpt-test",
                "stream_options": { "include_usage": false },
                "user": "stale-user",
                "prompt_cache_key": "stale-key"
            }),
            extra,
        };
        let bytes = build_request_bytes(
            &provider,
            &turn_request(vec![Item::text(ItemKind::User, "hi")], Vec::new()),
        )
        .unwrap();
        let raw = std::str::from_utf8(&bytes).unwrap();
        assert_eq!(raw.matches("\"stream_options\":").count(), 1);
        assert_eq!(raw.matches("\"messages\":").count(), 1);
        assert_eq!(raw.matches("\"user\":").count(), 1);
        assert_eq!(raw.matches("\"prompt_cache_key\":").count(), 1);
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["stream_options"]["include_usage"], false);
        assert_eq!(body["user"], "tenant-17");
        assert_eq!(body["prompt_cache_key"], "plan-key");
        assert_eq!(body["custom"], "ok");

        // Colliding with reserved keys like `messages` must error rather than silently discard.
        let mut bad_extra = Map::new();
        bad_extra.insert("messages".into(), json!("bad"));
        let bad_provider = OverrideProvider {
            config: json!({"model": "gpt-test"}),
            extra: bad_extra,
        };
        assert!(
            build_request_bytes(
                &bad_provider,
                &turn_request(vec![Item::text(ItemKind::User, "hi")], Vec::new()),
            )
            .is_err()
        );
    }

    #[test]
    fn cached_encoding_matches_uncached_across_growing_alternating_and_explicit_cache_turns() {
        #[derive(Clone)]
        struct FullProvider {
            alternating: bool,
            explicit_breakpoints: Vec<PromptCacheBreakpoint>,
        }

        impl CompletionsProvider for FullProvider {
            type Config = serde_json::Value;

            fn provider_name(&self) -> &str {
                "full"
            }

            fn endpoint_url(&self) -> &str {
                "https://example.invalid/v1/chat/completions"
            }

            fn config(&self) -> &Self::Config {
                static CFG: OnceLock<Value> = OnceLock::new();
                CFG.get_or_init(|| json!({ "model": "test-model", "temperature": 0.25 }))
            }

            fn requires_alternating_roles(&self) -> bool {
                self.alternating
            }

            fn stream_options(&self) -> Option<CompletionsStreamOptions> {
                Some(CompletionsStreamOptions::include_usage())
            }

            fn prompt_cache_plan(
                &self,
                _request: &TurnRequest,
            ) -> Result<crate::CompletionsPromptCachePlan, LoopError> {
                let mut plan = crate::CompletionsPromptCachePlan {
                    prompt_cache_key: Some("sess-key".into()),
                    prompt_cache_retention: Some("24h".into()),
                    explicit: None,
                    extra_fields: serde_json::Map::new(),
                };
                if !self.explicit_breakpoints.is_empty() {
                    plan.explicit = Some(CompletionsExplicitPromptCache {
                        breakpoints: self.explicit_breakpoints.clone(),
                        cache_control: CompletionsCacheControl::ephemeral_with_ttl("1h"),
                        required: true,
                        max_breakpoints: 4,
                    });
                }
                Ok(plan)
            }
        }

        let tool_a = Arc::new(ToolSpec::new(
            ToolName::new("read_file"),
            "Read a file",
            json!({"type": "object", "properties": {"path": {"type": "string"}}}),
        ));
        let tool_b = Arc::new(ToolSpec::new(
            ToolName::new("write_file"),
            "Write a file",
            json!({"type": "object", "properties": {"path": {"type": "string"}}}),
        ));
        let tools_one: Arc<[Arc<ToolSpec>]> = Arc::from([Arc::clone(&tool_a)]);
        let tools_two: Arc<[Arc<ToolSpec>]> = Arc::from([Arc::clone(&tool_a), Arc::clone(&tool_b)]);

        let mut transcript: Vec<Arc<Item>> = vec![
            Arc::new(Item::text(ItemKind::System, "Be concise.")),
            Arc::new(Item::text(ItemKind::User, "Hello")),
        ];

        for alternating in [false, true] {
            let mut cache = WireFragmentCache::default();
            let mut tx = transcript.clone();

            // Turn 1: cold cache + 1 tool
            let p1 = FullProvider {
                alternating,
                explicit_breakpoints: vec![
                    PromptCacheBreakpoint::ToolsEnd,
                    PromptCacheBreakpoint::TranscriptItemEnd { index: 1 },
                ],
            };
            let req1 = TurnRequest {
                session_id: SessionId::new("s"),
                turn_id: TurnId::new("t1"),
                transcript: tx.clone(),
                available_tools: Arc::clone(&tools_one),
                cache: None,
                metadata: MetadataMap::new(),
            };
            assert_eq!(
                build_request_bytes_cached(&p1, &req1, &mut cache).unwrap(),
                build_request_bytes(&p1, &req1).unwrap(),
                "turn 1 mismatch (alternating={alternating})"
            );
            // Item 1 was overridden on cold turn 1, so only item 0 cached plain
            // bytes while both transcript positions are tracked.
            assert_eq!(cache.cached_item_count(), 1);
            assert_eq!(cache.cached_position_count(), 2);

            // Turn 2: append assistant (with empty assistant elision + adjacent user/notification
            // to stress strict alternation) and slide breakpoint forward
            tx.push(Arc::new(Item::new(
                ItemKind::Assistant,
                vec![
                    Part::Text(CoreTextPart::new("Calling tool")),
                    Part::ToolCall(ToolCallPart::new(
                        "call-1",
                        "read_file",
                        json!({"path": "lib.rs"}),
                    )),
                ],
            )));
            tx.push(Arc::new(Item::new(
                ItemKind::Tool,
                vec![Part::ToolResult(ToolResultPart::success(
                    "call-1",
                    ToolOutput::text("fn main() {}"),
                ))],
            )));
            tx.push(Arc::new(Item::text(ItemKind::Notification, "file changed")));
            // Empty assistant between Notification and User merges under alternating=true.
            tx.push(Arc::new(Item::new(
                ItemKind::Assistant,
                vec![Part::Reasoning(ReasoningPart {
                    summary: None,
                    data: None,
                    redacted: true,
                    metadata: MetadataMap::new(),
                })],
            )));
            tx.push(Arc::new(Item::text(ItemKind::User, "Now summarize")));

            let p2 = FullProvider {
                alternating,
                explicit_breakpoints: vec![
                    PromptCacheBreakpoint::ToolsEnd,
                    PromptCacheBreakpoint::TranscriptItemEnd { index: 3 },
                    PromptCacheBreakpoint::TranscriptItemEnd { index: 6 },
                ],
            };
            let req2 = TurnRequest {
                session_id: SessionId::new("s"),
                turn_id: TurnId::new("t2"),
                transcript: tx.clone(),
                available_tools: Arc::clone(&tools_two),
                cache: None,
                metadata: MetadataMap::new(),
            };
            assert_eq!(
                build_request_bytes_cached(&p2, &req2, &mut cache).unwrap(),
                build_request_bytes(&p2, &req2).unwrap(),
                "turn 2 mismatch (alternating={alternating})"
            );
            assert_eq!(cache.cached_position_count(), 7);
            assert_eq!(cache.index_rebuilds, 0);

            // Turn 3: mutate item via Arc::make_mut and compact transcript -> old entries pruned
            Arc::make_mut(&mut tx[1]).parts = vec![Part::Text(CoreTextPart::new("Edited hello"))];
            tx.truncate(3);
            let p3 = FullProvider {
                alternating,
                explicit_breakpoints: Vec::new(),
            };
            let req3 = TurnRequest {
                session_id: SessionId::new("s"),
                turn_id: TurnId::new("t3"),
                transcript: tx.clone(),
                available_tools: Arc::clone(&tools_two),
                cache: None,
                metadata: MetadataMap::new(),
            };
            assert_eq!(
                build_request_bytes_cached(&p3, &req3, &mut cache).unwrap(),
                build_request_bytes(&p3, &req3).unwrap(),
                "turn 3 mismatch (alternating={alternating})"
            );
            assert_eq!(cache.cached_item_count(), 3);
            assert_eq!(cache.cached_position_count(), 3);
        }
        transcript.clear();
    }

    #[test]
    fn cached_encoder_bounds_elided_items_preserves_toolset_and_matches_error_order() {
        #[derive(Clone)]
        struct ConfigurableProvider {
            explicit: Option<CompletionsExplicitPromptCache>,
            extra_fields: serde_json::Map<String, Value>,
        }

        impl CompletionsProvider for ConfigurableProvider {
            type Config = serde_json::Value;
            fn provider_name(&self) -> &str {
                "cfg"
            }
            fn endpoint_url(&self) -> &str {
                "https://example.invalid/v1/chat/completions"
            }
            fn config(&self) -> &Self::Config {
                static CFG: OnceLock<Value> = OnceLock::new();
                CFG.get_or_init(|| json!({ "model": "test-model" }))
            }
            fn prompt_cache_plan(
                &self,
                _request: &TurnRequest,
            ) -> Result<crate::CompletionsPromptCachePlan, LoopError> {
                Ok(crate::CompletionsPromptCachePlan {
                    prompt_cache_key: None,
                    prompt_cache_retention: None,
                    explicit: self.explicit.clone(),
                    extra_fields: self.extra_fields.clone(),
                })
            }
        }

        // 1. Distinct zero-byte elided items are bounded by max_items and entry overhead.
        let elided: Vec<Arc<Item>> = (0..12)
            .map(|_| {
                Arc::new(Item::new(
                    ItemKind::Assistant,
                    vec![Part::Reasoning(ReasoningPart {
                        summary: None,
                        data: None,
                        redacted: true,
                        metadata: MetadataMap::new(),
                    })],
                ))
            })
            .collect();
        let plain_provider = ConfigurableProvider {
            explicit: None,
            extra_fields: serde_json::Map::new(),
        };
        let elided_req = TurnRequest {
            session_id: SessionId::new("s"),
            turn_id: TurnId::new("t"),
            transcript: elided,
            available_tools: Arc::from([]),
            cache: None,
            metadata: MetadataMap::new(),
        };
        let mut bounded_cache = WireFragmentCache::with_limits(MAX_CACHE_BYTES, 4);
        build_request_bytes_cached(&plain_provider, &elided_req, &mut bounded_cache).unwrap();
        assert!(bounded_cache.cached_item_count() <= 4);
        assert!(bounded_cache.cached_position_count() <= 4);

        // 2. Temporary ToolsEnd marker preserves an existing valid plain toolset.
        let tools: Arc<[Arc<ToolSpec>]> = Arc::from([Arc::new(ToolSpec::new(
            ToolName::new("lookup"),
            "Lookup",
            json!({"type": "object"}),
        ))]);
        let req_tools = TurnRequest {
            session_id: SessionId::new("s"),
            turn_id: TurnId::new("t"),
            transcript: vec![Arc::new(Item::text(ItemKind::User, "hi"))],
            available_tools: Arc::clone(&tools),
            cache: None,
            metadata: MetadataMap::new(),
        };
        let marked_provider = ConfigurableProvider {
            explicit: Some(CompletionsExplicitPromptCache {
                breakpoints: vec![PromptCacheBreakpoint::ToolsEnd],
                cache_control: CompletionsCacheControl::ephemeral(),
                required: true,
                max_breakpoints: 4,
            }),
            extra_fields: serde_json::Map::new(),
        };
        let mut ts_cache = WireFragmentCache::default();
        build_request_bytes_cached(&plain_provider, &req_tools, &mut ts_cache).unwrap();
        assert!(ts_cache.toolset.is_some());
        build_request_bytes_cached(&marked_provider, &req_tools, &mut ts_cache).unwrap();
        assert!(ts_cache.toolset.is_some());

        // 3. Tool admission budgets against actually retained items (not rejected oversized ones).
        let big_a = Arc::new(Item::text(ItemKind::User, "a".repeat(1200)));
        let big_b = Arc::new(Item::text(ItemKind::User, "b".repeat(800)));
        let req_budget = TurnRequest {
            session_id: SessionId::new("s"),
            turn_id: TurnId::new("t"),
            transcript: vec![big_a, big_b],
            available_tools: Arc::clone(&tools),
            cache: None,
            metadata: MetadataMap::new(),
        };
        // Budget fits big_a (~1350B) + tool (~250B) + toolset (~250B), rejects big_b (~950B).
        let mut budget_cache = WireFragmentCache::with_limits(2100, 32);
        build_request_bytes_cached(&plain_provider, &req_budget, &mut budget_cache).unwrap();
        assert!(budget_cache.toolset.is_some());

        // 4. Validation error ordering matches uncached `build_request_bytes`.
        let bad_tools: Arc<[Arc<ToolSpec>]> = Arc::from([Arc::new(ToolSpec::new(
            ToolName::new("bad name!"),
            "Invalid",
            json!({"type": "object"}),
        ))]);
        let req_both_invalid = TurnRequest {
            session_id: SessionId::new("s"),
            turn_id: TurnId::new("t"),
            transcript: vec![Arc::new(Item::text(ItemKind::User, "hi"))],
            available_tools: bad_tools,
            cache: None,
            metadata: MetadataMap::new(),
        };
        let bad_bp_provider = ConfigurableProvider {
            explicit: Some(CompletionsExplicitPromptCache {
                breakpoints: vec![PromptCacheBreakpoint::TranscriptItemEnd { index: 99 }],
                cache_control: CompletionsCacheControl::ephemeral(),
                required: true,
                max_breakpoints: 4,
            }),
            extra_fields: serde_json::Map::new(),
        };
        let mut err_cache = WireFragmentCache::default();
        let cached_err =
            build_request_bytes_cached(&bad_bp_provider, &req_both_invalid, &mut err_cache)
                .unwrap_err();
        let uncached_err = build_request_bytes(&bad_bp_provider, &req_both_invalid).unwrap_err();
        assert_eq!(cached_err.to_string(), uncached_err.to_string());

        // Invalid transcript part vs reserved extra_fields collision also matches uncached order.
        let mut reserved = serde_json::Map::new();
        reserved.insert("messages".into(), json!([]));
        let reserved_provider = ConfigurableProvider {
            explicit: None,
            extra_fields: reserved,
        };
        let req_bad_tx = TurnRequest {
            session_id: SessionId::new("s"),
            turn_id: TurnId::new("t"),
            transcript: vec![Arc::new(Item::new(
                ItemKind::Tool,
                vec![Part::Text(CoreTextPart::new("invalid for tool"))],
            ))],
            available_tools: Arc::from([]),
            cache: None,
            metadata: MetadataMap::new(),
        };
        let cached_err2 =
            build_request_bytes_cached(&reserved_provider, &req_bad_tx, &mut err_cache)
                .unwrap_err();
        let uncached_err2 = build_request_bytes(&reserved_provider, &req_bad_tx).unwrap_err();
        assert_eq!(cached_err2.to_string(), uncached_err2.to_string());
    }
}
