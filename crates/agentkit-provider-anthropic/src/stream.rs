//! Anthropic SSE-event-to-`ModelTurnEvent` translator.
//!
//! The sibling [`crate::sse`] module turns a chunked response body into
//! `(event_name, data)` records; this module is the stateful translator that
//! consumes those records and emits agentkit-native [`ModelTurnEvent`]s with
//! incremental [`Delta`] payloads. Re-exports [`SseDecoder`] for convenience
//! so the streaming adapter only needs one import.
//!
//! The translator does no I/O — it's driven from the consumer side by the
//! streaming `AnthropicTurn` implementation in the crate root.

use std::borrow::Cow;
use std::collections::{BTreeMap, VecDeque};

use agentkit_core::{
    CustomPart, Delta, FinishReason, Item, ItemKind, MetadataMap, Part, PartId, PartKind,
    ReasoningPart, TextPart, ToolCallPart,
};
use agentkit_loop::{LoopError, ModelTurnEvent, ModelTurnResult, set_provider_finish_reasons};
use serde::Deserialize;
use serde_json::{Value, json};

pub(crate) use crate::sse::{SseDecoder, SseEvent};

struct BorrowedStr<'a>(Cow<'a, str>);

impl<'a> BorrowedStr<'a> {
    fn as_str(&self) -> &str {
        self.0.as_ref()
    }

    fn into_owned(self) -> String {
        self.0.into_owned()
    }
}

impl<'de: 'a, 'a> Deserialize<'de> for BorrowedStr<'a> {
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
                Ok(BorrowedStr(Cow::Borrowed(v)))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(BorrowedStr(Cow::Owned(v.to_owned())))
            }
            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(BorrowedStr(Cow::Owned(v)))
            }
        }
        deserializer.deserialize_str(Visitor)
    }
}

struct ValidJson;

impl<'de> Deserialize<'de> for ValidJson {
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

struct BlockDeltaFrame<'a> {
    index: usize,
    delta: BlockDeltaPayload<'a>,
}

impl<'de: 'a, 'a> Deserialize<'de> for BlockDeltaFrame<'a> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = BlockDeltaFrame<'de>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a content_block_delta object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut index = None;
                let mut delta = None;
                while let Some(key) = map.next_key::<BorrowedStr<'de>>()? {
                    match key.as_str() {
                        "index" => index = Some(map.next_value()?),
                        "delta" => delta = Some(map.next_value()?),
                        _ => {
                            map.next_value::<ValidJson>()?;
                        }
                    }
                }
                let index = index.ok_or_else(|| serde::de::Error::missing_field("index"))?;
                let delta = delta.ok_or_else(|| serde::de::Error::missing_field("delta"))?;
                Ok(BlockDeltaFrame { index, delta })
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

struct BlockDeltaPayload<'a> {
    kind: BorrowedStr<'a>,
    text: Option<BorrowedStr<'a>>,
    thinking: Option<BorrowedStr<'a>>,
    signature: Option<BorrowedStr<'a>>,
    partial_json: Option<BorrowedStr<'a>>,
}

impl<'de: 'a, 'a> Deserialize<'de> for BlockDeltaPayload<'a> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = BlockDeltaPayload<'de>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a content_block_delta payload object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut kind = None;
                let mut text = None;
                let mut thinking = None;
                let mut signature = None;
                let mut partial_json = None;
                while let Some(key) = map.next_key::<BorrowedStr<'de>>()? {
                    match key.as_str() {
                        "type" => kind = Some(map.next_value()?),
                        "text" => text = map.next_value()?,
                        "thinking" => thinking = map.next_value()?,
                        "signature" => signature = map.next_value()?,
                        "partial_json" => partial_json = map.next_value()?,
                        _ => {
                            map.next_value::<ValidJson>()?;
                        }
                    }
                }
                let kind = kind.ok_or_else(|| serde::de::Error::missing_field("type"))?;
                Ok(BlockDeltaPayload {
                    kind,
                    text,
                    thinking,
                    signature,
                    partial_json,
                })
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

/// State tracked per `content_block` index while a block is in flight.
#[derive(Debug)]
enum BlockState {
    Text {
        part_id: PartId,
        buffer: String,
    },
    Reasoning {
        part_id: PartId,
        buffer: String,
        signature: String,
    },
    RedactedReasoning {
        data: String,
    },
    ToolUse {
        id: String,
        name: String,
        partial_input: String,
    },
    /// Server-tool or other block types we round-trip as opaque parts.
    Other {
        kind: String,
        raw: Value,
    },
}

/// Stateful SSE-event-to-`ModelTurnEvent` translator.
///
/// One instance handles a single Messages API turn. Feed it each decoded
/// [`SseEvent`] via [`EventTranslator::handle`]; the returned vector contains
/// the translated `ModelTurnEvent`s (zero, one, or many per SSE event).
pub(crate) struct EventTranslator {
    blocks: BTreeMap<usize, BlockState>,
    /// Parts committed so far, in content-block-index order. Used to assemble
    /// the final `Item` emitted with the `Finished` event.
    committed_parts: Vec<(usize, Part)>,
    /// Accumulated usage. Anthropic sends `input_tokens` in `message_start`
    /// and progressively updates `output_tokens` in `message_delta`.
    usage: Option<crate::usage::UsageSnapshot>,
    /// Message-level metadata harvested from `message_start` / `message_delta`.
    metadata: MetadataMap,
    /// Message id from `message_start`.
    message_id: Option<String>,
    /// Model identifier from `message_start`.
    model: Option<String>,
    /// Final stop reason from `message_delta`.
    stop_reason: Option<String>,
    /// True once a terminal event has been emitted; further SSE events are
    /// ignored defensively.
    finished: bool,
}

impl EventTranslator {
    pub(crate) fn new() -> Self {
        Self {
            blocks: BTreeMap::new(),
            committed_parts: Vec::new(),
            usage: None,
            metadata: MetadataMap::new(),
            message_id: None,
            model: None,
            stop_reason: None,
            finished: false,
        }
    }

    /// Translates a single SSE event into zero or more `ModelTurnEvent`s.
    ///
    /// Protocol errors (malformed JSON, missing required fields) are surfaced
    /// as [`LoopError::Provider`]. Known event kinds we don't care about
    /// (`ping`, unknown names) silently yield an empty vector.
    #[cfg(test)]
    pub(crate) fn handle(&mut self, event: &SseEvent) -> Result<Vec<ModelTurnEvent>, LoopError> {
        let mut out = VecDeque::new();
        self.handle_into(event, &mut out)?;
        Ok(out.into_iter().collect())
    }

    pub(crate) fn handle_into(
        &mut self,
        event: &SseEvent,
        out: &mut VecDeque<ModelTurnEvent>,
    ) -> Result<(), LoopError> {
        if self.finished {
            return Ok(());
        }
        match event.name.as_str() {
            "message_start" => {
                out.extend(self.on_message_start(&event.data)?);
                Ok(())
            }
            "content_block_start" => {
                out.extend(self.on_block_start(&event.data)?);
                Ok(())
            }
            "content_block_delta" => self.on_block_delta_into(&event.data, out),
            "content_block_stop" => {
                out.extend(self.on_block_stop(&event.data)?);
                Ok(())
            }
            "message_delta" => {
                out.extend(self.on_message_delta(&event.data)?);
                Ok(())
            }
            "message_stop" => {
                out.extend(self.on_message_stop()?);
                Ok(())
            }
            "error" => Err(
                crate::context_length_error(&event.data, None).unwrap_or_else(|| {
                    LoopError::Provider(format!("Anthropic stream error: {}", event.data))
                }),
            ),
            "ping" | "" => Ok(()),
            _ => Ok(()),
        }
    }

    pub(crate) fn refused(&self) -> bool {
        self.stop_reason.as_deref() == Some("refusal")
    }

    /// Returns true once the translator has emitted its terminal `Finished`
    /// event and no further events should be dispatched.
    pub(crate) fn is_done(&self) -> bool {
        self.finished
    }

    // --- individual event handlers ---

    fn on_message_start(&mut self, data: &str) -> Result<Vec<ModelTurnEvent>, LoopError> {
        let value: Value = parse_json(data)?;
        let message = value
            .get("message")
            .ok_or_else(|| protocol("message_start missing message"))?;
        if let Some(id) = message.get("id").and_then(Value::as_str) {
            self.message_id = Some(id.to_string());
        }
        if let Some(model) = message.get("model").and_then(Value::as_str) {
            self.model = Some(model.to_string());
            self.metadata
                .insert("anthropic.model".into(), Value::String(model.into()));
        }
        if let Some(container) = message.get("container") {
            self.metadata
                .insert("anthropic.container".into(), container.clone());
        }
        let usage = crate::usage::UsageSnapshot::parse(message.get("usage"));
        self.usage = usage.clone();
        let mut events = Vec::new();
        if let Some(usage) = usage {
            events.push(ModelTurnEvent::Usage(usage.to_usage()));
        }
        Ok(events)
    }

    fn on_block_start(&mut self, data: &str) -> Result<Vec<ModelTurnEvent>, LoopError> {
        let value: Value = parse_json(data)?;
        let index = value
            .get("index")
            .and_then(Value::as_u64)
            .ok_or_else(|| protocol("content_block_start missing index"))?
            as usize;
        let block = value
            .get("content_block")
            .ok_or_else(|| protocol("content_block_start missing content_block"))?;
        let kind = block
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| protocol("content_block_start missing type"))?;
        let part_id = PartId::new(format!("part-{index}"));

        let (state, part_kind) = match kind {
            "text" => {
                let initial = block
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                (
                    BlockState::Text {
                        part_id: part_id.clone(),
                        buffer: initial,
                    },
                    PartKind::Text,
                )
            }
            "thinking" => {
                let initial = block
                    .get("thinking")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let signature = block
                    .get("signature")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                (
                    BlockState::Reasoning {
                        part_id: part_id.clone(),
                        buffer: initial,
                        signature,
                    },
                    PartKind::Reasoning,
                )
            }
            "redacted_thinking" => {
                let data = block
                    .get("data")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                (BlockState::RedactedReasoning { data }, PartKind::Reasoning)
            }
            "tool_use" => {
                let id = block
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| protocol("tool_use block missing id"))?
                    .to_string();
                let name = block
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| protocol("tool_use block missing name"))?
                    .to_string();
                // The start event carries an empty `input: {}` placeholder;
                // the real payload arrives as `input_json_delta` chunks we
                // accumulate into `partial_input` and parse at block stop.
                (
                    BlockState::ToolUse {
                        id,
                        name,
                        partial_input: String::new(),
                    },
                    PartKind::ToolCall,
                )
            }
            other => (
                BlockState::Other {
                    kind: other.to_string(),
                    raw: block.clone(),
                },
                PartKind::Custom,
            ),
        };

        self.blocks.insert(index, state);
        Ok(vec![ModelTurnEvent::Delta(Delta::BeginPart {
            part_id,
            kind: part_kind,
        })])
    }

    fn on_block_delta_into(
        &mut self,
        data: &str,
        out: &mut VecDeque<ModelTurnEvent>,
    ) -> Result<(), LoopError> {
        let has_other_block = self
            .blocks
            .values()
            .any(|state| matches!(state, BlockState::Other { .. }));
        if !has_other_block
            && let Ok(frame) = serde_json::from_str::<BlockDeltaFrame<'_>>(data)
            && matches!(
                frame.delta.kind.as_str(),
                "text_delta"
                    | "thinking_delta"
                    | "signature_delta"
                    | "input_json_delta"
                    | "citations_delta"
            )
        {
            let state = self
                .blocks
                .get_mut(&frame.index)
                .ok_or_else(|| protocol("content_block_delta for unknown index"))?;

            match (frame.delta.kind.as_str(), state) {
                ("text_delta", BlockState::Text { part_id, buffer }) => {
                    if let Some(chunk) = frame.delta.text
                        && !chunk.as_str().is_empty()
                    {
                        buffer.push_str(chunk.as_str());
                        out.push_back(ModelTurnEvent::Delta(Delta::AppendText {
                            part_id: part_id.clone(),
                            chunk: chunk.into_owned(),
                        }));
                    }
                    return Ok(());
                }
                (
                    "thinking_delta",
                    BlockState::Reasoning {
                        part_id, buffer, ..
                    },
                ) => {
                    if let Some(chunk) = frame.delta.thinking
                        && !chunk.as_str().is_empty()
                    {
                        buffer.push_str(chunk.as_str());
                        out.push_back(ModelTurnEvent::Delta(Delta::AppendText {
                            part_id: part_id.clone(),
                            chunk: chunk.into_owned(),
                        }));
                    }
                    return Ok(());
                }
                ("signature_delta", BlockState::Reasoning { signature, .. }) => {
                    if let Some(chunk) = frame.delta.signature {
                        signature.push_str(chunk.as_str());
                    }
                    return Ok(());
                }
                ("input_json_delta", BlockState::ToolUse { partial_input, .. }) => {
                    if let Some(chunk) = frame.delta.partial_json {
                        partial_input.push_str(chunk.as_str());
                    }
                    return Ok(());
                }
                ("citations_delta", _) => return Ok(()),
                _ => return Ok(()),
            }
        }

        let value: Value = parse_json(data)?;
        let index = value
            .get("index")
            .and_then(Value::as_u64)
            .ok_or_else(|| protocol("content_block_delta missing index"))?
            as usize;
        let delta = value
            .get("delta")
            .ok_or_else(|| protocol("content_block_delta missing delta"))?;
        let delta_type = delta
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| protocol("content_block_delta missing delta.type"))?;

        let state = self
            .blocks
            .get_mut(&index)
            .ok_or_else(|| protocol("content_block_delta for unknown index"))?;

        match (delta_type, state) {
            ("text_delta", BlockState::Text { part_id, buffer }) => {
                let chunk = delta
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if !chunk.is_empty() {
                    buffer.push_str(chunk);
                    out.push_back(ModelTurnEvent::Delta(Delta::AppendText {
                        part_id: part_id.clone(),
                        chunk: chunk.to_string(),
                    }));
                }
            }
            (
                "thinking_delta",
                BlockState::Reasoning {
                    part_id, buffer, ..
                },
            ) => {
                let chunk = delta
                    .get("thinking")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if !chunk.is_empty() {
                    buffer.push_str(chunk);
                    out.push_back(ModelTurnEvent::Delta(Delta::AppendText {
                        part_id: part_id.clone(),
                        chunk: chunk.to_string(),
                    }));
                }
            }
            ("signature_delta", BlockState::Reasoning { signature, .. }) => {
                if let Some(chunk) = delta.get("signature").and_then(Value::as_str) {
                    signature.push_str(chunk);
                }
            }
            ("input_json_delta", BlockState::ToolUse { partial_input, .. }) => {
                if let Some(chunk) = delta.get("partial_json").and_then(Value::as_str) {
                    partial_input.push_str(chunk);
                }
            }
            ("citations_delta", _) => {}
            (other, state) => {
                if let BlockState::Other { raw, .. } = state {
                    merge_unknown_delta(raw, other, delta);
                }
            }
        }
        Ok(())
    }

    fn on_block_stop(&mut self, data: &str) -> Result<Vec<ModelTurnEvent>, LoopError> {
        let value: Value = parse_json(data)?;
        let index = value
            .get("index")
            .and_then(Value::as_u64)
            .ok_or_else(|| protocol("content_block_stop missing index"))?
            as usize;
        let Some(state) = self.blocks.remove(&index) else {
            return Ok(Vec::new());
        };

        let mut events = Vec::new();
        let part = match state {
            BlockState::Text { buffer, .. } => Part::Text(TextPart::new(buffer)),
            BlockState::Reasoning {
                buffer, signature, ..
            } => {
                let mut meta = MetadataMap::new();
                meta.insert(
                    "anthropic.thinking_signature".into(),
                    Value::String(signature),
                );
                Part::Reasoning(ReasoningPart::summary(buffer).with_metadata(meta))
            }
            BlockState::RedactedReasoning { data } => {
                let mut meta = MetadataMap::new();
                meta.insert("anthropic.redacted_data".into(), Value::String(data));
                Part::Reasoning(ReasoningPart {
                    summary: None,
                    data: None,
                    redacted: true,
                    metadata: meta,
                })
            }
            BlockState::ToolUse {
                id,
                name,
                partial_input,
            } => {
                // If no input deltas arrived the partial buffer is empty; the
                // Anthropic API treats `{}` as the equivalent empty-object
                // default, so parse that instead of erroring out.
                let input = if partial_input.trim().is_empty() {
                    Value::Object(Default::default())
                } else {
                    serde_json::from_str::<Value>(&partial_input).map_err(|e| {
                        LoopError::Provider(format!(
                            "failed to parse streamed tool_use input JSON: {e}"
                        ))
                    })?
                };
                let call = ToolCallPart::new(id, name, input);
                events.push(ModelTurnEvent::ToolCall(call.clone()));
                Part::ToolCall(call)
            }
            BlockState::Other { kind, raw } => {
                Part::Custom(CustomPart::new(format!("anthropic.{kind}")).with_value(raw))
            }
        };
        self.committed_parts.push((index, part.clone()));
        events.push(ModelTurnEvent::Delta(Delta::commit_part(part)));
        Ok(events)
    }

    fn on_message_delta(&mut self, data: &str) -> Result<Vec<ModelTurnEvent>, LoopError> {
        let value: Value = parse_json(data)?;
        if let Some(delta) = value.get("delta") {
            if let Some(reason) = delta.get("stop_reason").and_then(Value::as_str) {
                self.stop_reason = Some(reason.to_string());
                self.metadata
                    .insert("anthropic.stop_reason".into(), Value::String(reason.into()));
            }
            if let Some(seq) = delta.get("stop_sequence").and_then(Value::as_str) {
                self.metadata
                    .insert("anthropic.stop_sequence".into(), Value::String(seq.into()));
            }
        }
        if let Some(usage) = crate::usage::UsageSnapshot::parse(value.get("usage")) {
            let accumulated = self.usage.get_or_insert_with(Default::default);
            accumulated.merge(usage);
            return Ok(vec![ModelTurnEvent::Usage(accumulated.to_usage())]);
        }
        Ok(Vec::new())
    }

    fn on_message_stop(&mut self) -> Result<Vec<ModelTurnEvent>, LoopError> {
        self.finished = true;
        let finish_reason = map_stop_reason(self.stop_reason.as_deref());
        let mut turn_metadata = self.metadata.clone();
        if let Some(reason) = self.stop_reason.as_deref() {
            set_provider_finish_reasons(&mut turn_metadata, [reason]);
        }
        // Sort committed parts by their content-block index to preserve the
        // author-intended ordering (thinking-before-text-before-tools).
        self.committed_parts.sort_by_key(|(idx, _)| *idx);
        let parts: Vec<Part> = self.committed_parts.drain(..).map(|(_, p)| p).collect();

        let response_id = self.message_id.take();
        let output_items = if parts.is_empty() {
            Vec::new()
        } else {
            vec![std::sync::Arc::new(Item {
                id: response_id.clone().map(Into::into),
                kind: ItemKind::Assistant,
                parts,
                metadata: std::mem::take(&mut self.metadata),
                usage: None,
                finish_reason: None,
                created_at: None,
            })]
        };

        Ok(vec![ModelTurnEvent::finished(ModelTurnResult {
            finish_reason,
            output_items,
            usage: self.usage.as_ref().map(|usage| usage.to_usage()),
            metadata: turn_metadata,
            model: self.model.take(),
            response_id,
        })])
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn parse_json(data: &str) -> Result<Value, LoopError> {
    serde_json::from_str(data)
        .map_err(|e| LoopError::Provider(format!("invalid Anthropic SSE JSON: {e}")))
}

fn protocol(msg: &str) -> LoopError {
    LoopError::Provider(format!("Anthropic SSE protocol error: {msg}"))
}

fn merge_unknown_delta(raw: &mut Value, delta_type: &str, delta: &Value) {
    let obj = match raw.as_object_mut() {
        Some(o) => o,
        None => return,
    };
    // Collect unknown deltas into an `agentkit.deltas` array so the
    // round-tripped Custom part at least carries them.
    let entry = obj
        .entry("agentkit.deltas")
        .or_insert_with(|| Value::Array(Vec::new()));
    if let Some(arr) = entry.as_array_mut() {
        arr.push(json!({ "type": delta_type, "delta": delta.clone() }));
    }
}

fn map_stop_reason(reason: Option<&str>) -> FinishReason {
    match reason {
        Some("end_turn") => FinishReason::Completed,
        Some("tool_use") => FinishReason::ToolCall,
        Some("max_tokens") => FinishReason::MaxTokens,
        Some("stop_sequence") => FinishReason::Completed,
        Some("refusal") => FinishReason::Blocked,
        Some("pause_turn") => FinishReason::Other("pause_turn".into()),
        Some(other) => FinishReason::Other(other.into()),
        None => FinishReason::Completed,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn translate(stream: &str) -> Vec<ModelTurnEvent> {
        let mut decoder = SseDecoder::new();
        let mut translator = EventTranslator::new();
        let mut out = Vec::new();
        for event in decoder.feed(stream) {
            out.extend(translator.handle(&event).expect("translation failed"));
        }
        out
    }

    #[test]
    fn cached_usage_merges_raw_snapshots_before_normalizing() {
        let snapshots = [
            json!({"input_tokens": 10, "output_tokens": 0, "cache_read_input_tokens": 900,
                "cache_creation_input_tokens": 90, "cache_creation": {"ephemeral_5m_input_tokens": 90},
                "service_tier": "standard"}),
            json!({"output_tokens": 5}),
            json!({"output_tokens": 5}), // repeated cumulative report, not another increment
            json!({"cache_read_input_tokens": 910}),
            json!({"input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0}),
            json!({"cache_creation_input_tokens": 0}),
        ];
        let mut stream = String::new();
        for (index, usage) in snapshots.into_iter().enumerate() {
            let (kind, data) = if index == 0 {
                (
                    "message_start",
                    json!({"message": {"id": "msg_cache", "usage": usage}}),
                )
            } else {
                ("message_delta", json!({"usage": usage}))
            };
            stream.push_str(&format!("event: {kind}\ndata: {data}\n\n"));
        }
        stream.push_str("event: message_stop\ndata: {}\n\n");
        let events = translate(&stream);
        let usages: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                ModelTurnEvent::Usage(usage) => Some(usage),
                _ => None,
            })
            .collect();
        let counts: Vec<_> = usages
            .iter()
            .map(|usage| {
                let tokens = usage.tokens.as_ref().unwrap();
                (tokens.input_tokens, tokens.output_tokens)
            })
            .collect();
        assert_eq!(
            counts,
            [(1000, 0), (1000, 5), (1000, 5), (1010, 5), (90, 0), (0, 0)]
        );
        for usage in &usages {
            assert_eq!(
                usage.metadata["anthropic.cache_creation"],
                json!({"ephemeral_5m_input_tokens": 90})
            );
            assert_eq!(usage.metadata["anthropic.service_tier"], "standard");
        }
        let last = usages.last().unwrap();
        let tokens = last.tokens.as_ref().unwrap();
        assert_eq!(tokens.cached_input_tokens, Some(0));
        assert_eq!(tokens.cache_write_input_tokens, Some(0));
        let ModelTurnEvent::Finished(result) = events.last().unwrap() else {
            panic!("expected finished")
        };
        assert_eq!(result.usage.as_ref(), Some(*last));
    }

    #[test]
    fn translates_text_turn_end_to_end() {
        let stream = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-4-7\",\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\", world\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        let events = translate(stream);

        // Expected: Usage, BeginPart, AppendText, AppendText, CommitPart, Usage, Finished
        assert!(matches!(events[0], ModelTurnEvent::Usage(_)));
        match &events[1] {
            ModelTurnEvent::Delta(Delta::BeginPart { part_id, kind }) => {
                assert_eq!(part_id.as_str(), "part-0");
                assert_eq!(*kind, PartKind::Text);
            }
            other => panic!("expected BeginPart, got {other:?}"),
        }
        let appended: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                ModelTurnEvent::Delta(Delta::AppendText { chunk, .. }) => Some(chunk.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(appended, vec!["Hello", ", world"]);

        let finished = events.last().expect("at least one event");
        let ModelTurnEvent::Finished(result) = finished else {
            panic!("last event should be Finished, got {finished:?}");
        };
        assert_eq!(result.finish_reason, FinishReason::Completed);
        assert_eq!(
            result.metadata["agentkit.provider_finish_reasons"],
            serde_json::json!(["end_turn"])
        );
        assert_eq!(result.output_items.len(), 1);
        let item = &result.output_items[0];
        match &item.parts[0] {
            Part::Text(text) => assert_eq!(text.text, "Hello, world"),
            other => panic!("expected text, got {other:?}"),
        }
        // Final usage should carry merged tokens.
        let tokens = result.usage.as_ref().unwrap().tokens.as_ref().unwrap();
        assert_eq!(tokens.input_tokens, 10);
        assert_eq!(tokens.output_tokens, 5);
    }

    #[test]
    fn empty_output_preserves_provider_metadata_on_terminal_result() {
        let stream = concat!(
            "event: message_start\n",
            "data: {\"message\":{\"id\":\"msg-empty\",\"model\":\"claude-test\",\"container\":{\"id\":\"container-1\"},\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n",
            "event: message_delta\n",
            "data: {\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":\"END\"}}\n\n",
            "event: message_stop\n",
            "data: {}\n\n",
        );
        let events = translate(stream);
        let ModelTurnEvent::Finished(result) = events.last().unwrap() else {
            panic!("missing Finished");
        };
        assert!(result.output_items.is_empty());
        assert_eq!(result.metadata["anthropic.model"], "claude-test");
        assert_eq!(result.metadata["anthropic.stop_sequence"], "END");
        assert_eq!(
            result.metadata["anthropic.container"],
            serde_json::json!({ "id": "container-1" })
        );
        assert_eq!(
            result.metadata["agentkit.provider_finish_reasons"],
            serde_json::json!(["end_turn"])
        );
    }

    #[test]
    fn translates_thinking_and_tool_use() {
        let stream = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_2\",\"model\":\"claude-opus-4-7\",\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n",
            "event: content_block_start\n",
            "data: {\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"let me\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\" think\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"sig-\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"abc\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"index\":0}\n\n",
            "event: content_block_start\n",
            "data: {\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tool-1\",\"name\":\"search\",\"input\":{}}}\n\n",
            "event: content_block_delta\n",
            "data: {\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"q\\\":\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"rust\\\"}\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"index\":1}\n\n",
            "event: message_delta\n",
            "data: {\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":20}}\n\n",
            "event: message_stop\n",
            "data: {}\n\n",
        );
        let events = translate(stream);

        // Thinking part committed with signature metadata.
        let reasoning_commit = events
            .iter()
            .find_map(|e| match e {
                ModelTurnEvent::Delta(Delta::CommitPart { part }) => match part.as_ref() {
                    Part::Reasoning(r) => Some(r),
                    _ => None,
                },
                _ => None,
            })
            .expect("reasoning part committed");
        assert_eq!(reasoning_commit.summary.as_deref(), Some("let me think"));
        assert_eq!(
            reasoning_commit.metadata["anthropic.thinking_signature"],
            "sig-abc"
        );

        // Exactly one tool-call event emitted.
        let tool_calls: Vec<&ToolCallPart> = events
            .iter()
            .filter_map(|e| match e {
                ModelTurnEvent::ToolCall(c) => Some(c),
                _ => None,
            })
            .collect();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].name, "search");
        assert_eq!(tool_calls[0].input, serde_json::json!({ "q": "rust" }));

        // Finished carries both parts with tool-use stop reason.
        let ModelTurnEvent::Finished(result) = events.last().unwrap() else {
            panic!("missing Finished");
        };
        assert_eq!(result.finish_reason, FinishReason::ToolCall);
        let item = &result.output_items[0];
        assert_eq!(item.parts.len(), 2);
        assert!(matches!(item.parts[0], Part::Reasoning(_)));
        assert!(matches!(item.parts[1], Part::ToolCall(_)));
    }

    #[test]
    fn server_tool_block_round_trips_as_custom() {
        let stream = concat!(
            "event: message_start\n",
            "data: {\"message\":{\"id\":\"msg_3\",\"model\":\"claude-opus-4-7\",\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n\n",
            "event: content_block_start\n",
            "data: {\"index\":0,\"content_block\":{\"type\":\"server_tool_use\",\"id\":\"s-1\",\"name\":\"web_search\",\"input\":{}}}\n\n",
            "event: content_block_stop\n",
            "data: {\"index\":0}\n\n",
            "event: message_delta\n",
            "data: {\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
            "event: message_stop\n",
            "data: {}\n\n",
        );
        let events = translate(stream);
        let ModelTurnEvent::Finished(result) = events.last().unwrap() else {
            panic!("missing Finished");
        };
        match &result.output_items[0].parts[0] {
            Part::Custom(c) => assert_eq!(c.kind, "anthropic.server_tool_use"),
            other => panic!("expected custom, got {other:?}"),
        }
    }

    #[test]
    fn prompt_size_stream_error_is_typed_and_payload_free() {
        let mut decoder = SseDecoder::new();
        let mut translator = EventTranslator::new();
        let events = decoder.feed("event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"prompt is too long: SECRET-PROMPT\"}}\n\n");
        let error = translator.handle(&events[0]).unwrap_err();
        assert_eq!(
            error.provider_failure().unwrap().upstream.code,
            agentkit_loop::UpstreamErrorKind::ContextLengthExceeded
        );
        assert!(!format!("{error:?} {error}").contains("SECRET-PROMPT"));
    }

    #[test]
    fn error_event_becomes_provider_error() {
        let mut decoder = SseDecoder::new();
        let mut translator = EventTranslator::new();
        let events = decoder.feed("event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"slow down\"}}\n\n");
        assert_eq!(events.len(), 1);
        let err = translator.handle(&events[0]).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("overloaded_error"), "got {msg}");
    }

    #[test]
    fn ping_and_unknown_events_are_ignored() {
        let mut decoder = SseDecoder::new();
        let mut translator = EventTranslator::new();
        for sse in decoder.feed("event: ping\ndata: {}\n\nevent: novel_event\ndata: {}\n\n") {
            let out = translator.handle(&sse).unwrap();
            assert!(out.is_empty());
        }
    }

    #[test]
    fn tool_use_with_empty_input_parses_as_empty_object() {
        let stream = concat!(
            "event: message_start\n",
            "data: {\"message\":{\"id\":\"msg_4\",\"model\":\"m\",\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n",
            "event: content_block_start\n",
            "data: {\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tool-7\",\"name\":\"noop\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"index\":0}\n\n",
            "event: message_delta\n",
            "data: {\"delta\":{\"stop_reason\":\"tool_use\"}}\n\n",
            "event: message_stop\n",
            "data: {}\n\n",
        );
        let events = translate(stream);
        let tool_call = events
            .iter()
            .find_map(|e| match e {
                ModelTurnEvent::ToolCall(c) => Some(c),
                _ => None,
            })
            .unwrap();
        assert_eq!(tool_call.input, serde_json::json!({}));
    }

    #[test]
    fn finished_is_idempotent_after_message_stop() {
        let mut dec = SseDecoder::new();
        let mut tr = EventTranslator::new();
        for e in dec.feed("event: message_stop\ndata: {}\n\n") {
            tr.handle(&e).unwrap();
        }
        assert!(tr.is_done());
        // Further events after terminal stop are silently dropped.
        for e in dec.feed("event: content_block_start\ndata: {\"index\":0,\"content_block\":{\"type\":\"text\"}}\n\n") {
            let out = tr.handle(&e).unwrap();
            assert!(out.is_empty());
        }
    }

    #[test]
    fn fast_delta_borrows_strings_rejects_arrays_and_validates_skipped_fields() {
        let plain: BlockDeltaFrame<'_> =
            serde_json::from_str(r#"{"index":0,"delta":{"type":"text_delta","text":"hi"}}"#)
                .unwrap();
        assert!(matches!(plain.delta.text.unwrap().0, Cow::Borrowed("hi")));
        let escaped: BlockDeltaFrame<'_> =
            serde_json::from_str(r#"{"index":0,"delta":{"type":"text_delta","text":"h\u0069"}}"#)
                .unwrap();
        assert!(matches!(escaped.delta.text.unwrap().0, Cow::Owned(ref s) if s == "hi"));
        assert!(serde_json::from_str::<BlockDeltaFrame<'_>>(r#"[0,["text_delta","hi"]]"#).is_err());

        let mut tr = EventTranslator::new();
        tr.handle(&SseEvent {
            name: "content_block_start".into(),
            data: r#"{"index":0,"content_block":{"type":"text"}}"#.into(),
        })
        .unwrap();
        let err = tr.handle(&SseEvent {
            name: "content_block_delta".into(),
            data: r#"{"index":0,"delta":{"type":"text_delta","text":"hi"},"extra":1e400}"#.into(),
        });
        assert!(err.is_err());
    }
}
