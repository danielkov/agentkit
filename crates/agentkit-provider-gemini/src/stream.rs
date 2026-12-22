//! Stateful Gemini SSE-event-to-`ModelTurnEvent` translator.
//!
//! Gemini's `:streamGenerateContent?alt=sse` endpoint sends a sequence of
//! `GenerateContentResponse` JSON chunks inside `data:` frames. Text and thought
//! chunks arrive incrementally; `functionCall` parts arrive complete; the final
//! chunk carries `finishReason` and cumulative `usageMetadata`.

use std::borrow::Cow;
use std::collections::VecDeque;

use agentkit_core::{
    Delta, FinishReason, Item, ItemKind, MetadataMap, Part, PartId, PartKind, ReasoningPart,
    TextPart,
};
use agentkit_loop::{LoopError, ModelTurnEvent, ModelTurnResult, set_provider_finish_reasons};
use serde::Deserialize;
use serde_json::Value;

use crate::response::{map_finish_reason, next_synthetic_turn_namespace, parse_part};
pub(crate) use crate::sse::{SseDecoder, SseEvent};
use crate::usage::UsageSnapshot;

struct OneOrMany<T> {
    first: Option<T>,
    rest: Vec<T>,
}

impl<T> OneOrMany<T> {
    fn into_iter(self) -> impl Iterator<Item = T> {
        self.first.into_iter().chain(self.rest)
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for OneOrMany<T> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct OneOrManyVisitor<T>(std::marker::PhantomData<T>);
        impl<'de, T: Deserialize<'de>> serde::de::Visitor<'de> for OneOrManyVisitor<T> {
            type Value = OneOrMany<T>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a sequence")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let first = seq.next_element()?;
                let mut rest = Vec::new();
                while let Some(elem) = seq.next_element()? {
                    rest.push(elem);
                }
                Ok(OneOrMany { first, rest })
            }
        }
        deserializer.deserialize_seq(OneOrManyVisitor(std::marker::PhantomData))
    }
}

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

/// Decodes only the first candidate while validating remaining elements without materializing them.
struct FirstCandidate<'a>(Option<GeminiCandidateFast<'a>>);

impl<'de: 'a, 'a> Deserialize<'de> for FirstCandidate<'a> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = FirstCandidate<'de>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a candidates array")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let first = seq.next_element::<GeminiCandidateFast<'de>>()?;
                while seq.next_element::<ValidJson>()?.is_some() {}
                Ok(FirstCandidate(first))
            }
        }
        deserializer.deserialize_seq(Visitor)
    }
}

struct GeminiStreamChunk<'a> {
    response_id: Option<BorrowedStr<'a>>,
    model_version: Option<BorrowedStr<'a>>,
    candidate: Option<GeminiCandidateFast<'a>>,
}

impl<'de: 'a, 'a> Deserialize<'de> for GeminiStreamChunk<'a> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = GeminiStreamChunk<'de>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a Gemini stream chunk object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut response_id = None;
                let mut model_version = None;
                let mut candidate = None;
                while let Some(key) = map.next_key::<BorrowedStr<'de>>()? {
                    match key.as_str() {
                        // Bail immediately before decoding complex or presence-sensitive fallback fields.
                        "error" | "promptFeedback" | "usageMetadata" => {
                            return Err(serde::de::Error::custom("fallback"));
                        }
                        "responseId" => response_id = map.next_value()?,
                        "modelVersion" => model_version = map.next_value()?,
                        "candidates" => {
                            candidate = map
                                .next_value::<Option<FirstCandidate<'de>>>()?
                                .and_then(|c| c.0);
                        }
                        _ => {
                            map.next_value::<ValidJson>()?;
                        }
                    }
                }
                Ok(GeminiStreamChunk {
                    response_id,
                    model_version,
                    candidate,
                })
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

struct GeminiCandidateFast<'a> {
    content: Option<GeminiContentFast<'a>>,
    finish_reason: Option<BorrowedStr<'a>>,
}

impl<'de: 'a, 'a> Deserialize<'de> for GeminiCandidateFast<'a> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = GeminiCandidateFast<'de>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a Gemini candidate object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut content = None;
                let mut finish_reason = None;
                while let Some(key) = map.next_key::<BorrowedStr<'de>>()? {
                    match key.as_str() {
                        // Bail immediately before materializing metadata trees (and preserve explicit null).
                        "groundingMetadata" | "urlContextMetadata" | "safetyRatings"
                        | "citationMetadata" => {
                            return Err(serde::de::Error::custom("fallback"));
                        }
                        "content" => content = map.next_value()?,
                        "finishReason" => finish_reason = map.next_value()?,
                        _ => {
                            map.next_value::<ValidJson>()?;
                        }
                    }
                }
                Ok(GeminiCandidateFast {
                    content,
                    finish_reason,
                })
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

struct GeminiContentFast<'a> {
    parts: Option<OneOrMany<GeminiPartFast<'a>>>,
}

impl<'de: 'a, 'a> Deserialize<'de> for GeminiContentFast<'a> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = GeminiContentFast<'de>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a Gemini content object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut parts = None;
                while let Some(key) = map.next_key::<BorrowedStr<'de>>()? {
                    match key.as_str() {
                        "parts" => parts = map.next_value()?,
                        _ => {
                            map.next_value::<ValidJson>()?;
                        }
                    }
                }
                Ok(GeminiContentFast { parts })
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

struct GeminiPartFast<'a> {
    text: BorrowedStr<'a>,
    thought: bool,
}

impl<'de: 'a, 'a> Deserialize<'de> for GeminiPartFast<'a> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = GeminiPartFast<'de>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a Gemini plain text part object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut text = None;
                let mut thought = false;
                while let Some(key) = map.next_key::<BorrowedStr<'de>>()? {
                    match key.as_str() {
                        // Any presence (even `null`) routes to the Value path without materializing.
                        "thoughtSignature" | "functionCall" => {
                            return Err(serde::de::Error::custom("fallback"));
                        }
                        "text" => text = map.next_value()?,
                        "thought" => thought = map.next_value::<Option<bool>>()?.unwrap_or(false),
                        _ => {
                            map.next_value::<ValidJson>()?;
                        }
                    }
                }
                let text = text.ok_or_else(|| serde::de::Error::custom("fallback"))?;
                Ok(GeminiPartFast { text, thought })
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

enum ActivePart {
    Text { part_id: PartId, buffer: String },
    Reasoning { part_id: PartId, buffer: String },
}

pub(crate) struct EventTranslator {
    active: Option<ActivePart>,
    committed_parts: Vec<Part>,
    next_part_index: usize,
    synthetic_turn_ns: String,
    call_counter: usize,
    usage: Option<UsageSnapshot>,
    metadata: MetadataMap,
    response_id: Option<String>,
    model: Option<String>,
    provider_finish_reason: Option<String>,
    prompt_blocked: bool,
    saw_terminal_signal: bool,
    finished: bool,
}

impl EventTranslator {
    pub(crate) fn new() -> Self {
        Self {
            active: None,
            committed_parts: Vec::new(),
            next_part_index: 0,
            synthetic_turn_ns: next_synthetic_turn_namespace(),
            call_counter: 0,
            usage: None,
            metadata: MetadataMap::new(),
            response_id: None,
            model: None,
            provider_finish_reason: None,
            prompt_blocked: false,
            saw_terminal_signal: false,
            finished: false,
        }
    }

    pub(crate) fn is_done(&self) -> bool {
        self.finished
    }

    pub(crate) fn saw_terminal_signal(&self) -> bool {
        self.saw_terminal_signal
    }

    /// Consumes a single decoded SSE event and produces zero or more `ModelTurnEvent`s.
    #[cfg(test)]
    pub(crate) fn handle(&mut self, event: &SseEvent) -> Result<Vec<ModelTurnEvent>, LoopError> {
        let mut events = VecDeque::new();
        self.handle_into(event, &mut events)?;
        Ok(events.into_iter().collect())
    }

    pub(crate) fn handle_into(
        &mut self,
        event: &SseEvent,
        events: &mut VecDeque<ModelTurnEvent>,
    ) -> Result<(), LoopError> {
        if self.finished {
            return Ok(());
        }
        let trimmed = event.data.trim();
        if trimmed.is_empty() {
            return Ok(());
        }

        if let Ok(chunk) = serde_json::from_str::<GeminiStreamChunk<'_>>(trimmed) {
            self.handle_fast_chunk(chunk, events);
            return Ok(());
        }

        let checkpoint = events.len();
        let res = self.handle_value_chunk(trimmed, events);
        if res.is_err() {
            events.truncate(checkpoint);
        }
        res
    }

    fn handle_value_chunk(
        &mut self,
        trimmed: &str,
        events: &mut VecDeque<ModelTurnEvent>,
    ) -> Result<(), LoopError> {
        let raw: Value = serde_json::from_str(trimmed)
            .map_err(|e| LoopError::Provider(format!("invalid Gemini SSE JSON: {e}")))?;

        // Check for inline error payload inside the SSE stream.
        if raw.get("error").is_some() {
            if let Some(err) = crate::retry::context_length_error(trimmed, None) {
                return Err(err);
            }
            let classification = crate::retry::classify_value(&raw, None);
            return Err(crate::retry::provider_error(
                agentkit_loop::ProviderFailureReason::ResponseFailed,
                classification,
            ));
        }

        if let Some(id) = raw.get("responseId").and_then(Value::as_str)
            && self.response_id.as_deref() != Some(id)
        {
            self.response_id = Some(id.to_string());
        }
        if let Some(model) = raw.get("modelVersion").and_then(Value::as_str)
            && self.model.as_deref() != Some(model)
        {
            self.model = Some(model.to_string());
            self.metadata
                .insert("gemini.model_version".into(), Value::String(model.into()));
        }
        if let Some(feedback) = raw.get("promptFeedback") {
            self.metadata
                .insert("gemini.prompt_feedback".into(), feedback.clone());
            if let Some(block_reason) = feedback.get("blockReason").and_then(Value::as_str) {
                self.prompt_blocked = true;
                self.saw_terminal_signal = true;
                self.provider_finish_reason = Some(block_reason.to_string());
                self.metadata.insert(
                    "gemini.block_reason".into(),
                    Value::String(block_reason.into()),
                );
            }
        }

        if let Some(snapshot) = UsageSnapshot::parse(raw.get("usageMetadata")) {
            match &mut self.usage {
                Some(existing) => existing.merge(snapshot),
                None => self.usage = Some(snapshot),
            }
        }

        if let Some(candidate) = raw
            .get("candidates")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
        {
            for (raw_key, meta_key) in [
                ("groundingMetadata", "gemini.grounding_metadata"),
                ("urlContextMetadata", "gemini.url_context_metadata"),
                ("safetyRatings", "gemini.safety_ratings"),
                ("citationMetadata", "gemini.citation_metadata"),
            ] {
                if let Some(val) = candidate.get(raw_key) {
                    self.metadata.insert(meta_key.into(), val.clone());
                }
            }

            if let Some(parts) = candidate
                .pointer("/content/parts")
                .and_then(Value::as_array)
            {
                for raw_part in parts {
                    self.handle_part(raw_part, events)?;
                }
            }

            if let Some(reason) = candidate.get("finishReason").and_then(Value::as_str)
                && !reason.is_empty()
                && reason != "FINISH_REASON_UNSPECIFIED"
            {
                self.provider_finish_reason = Some(reason.to_string());
                self.metadata
                    .insert("gemini.finish_reason".into(), Value::String(reason.into()));
                self.saw_terminal_signal = true;
            }
        }

        Ok(())
    }

    fn handle_fast_chunk(
        &mut self,
        chunk: GeminiStreamChunk<'_>,
        events: &mut VecDeque<ModelTurnEvent>,
    ) {
        if let Some(id) = chunk.response_id
            && self.response_id.as_deref() != Some(id.as_str())
        {
            self.response_id = Some(id.into_owned());
        }
        if let Some(model) = chunk.model_version
            && self.model.as_deref() != Some(model.as_str())
        {
            let owned = model.into_owned();
            self.metadata
                .insert("gemini.model_version".into(), Value::String(owned.clone()));
            self.model = Some(owned);
        }
        if let Some(candidate) = chunk.candidate {
            if let Some(parts) = candidate.content.and_then(|c| c.parts) {
                for part in parts.into_iter() {
                    self.push_incremental_text(part.thought, part.text.0, events);
                }
            }
            if let Some(reason) = candidate.finish_reason
                && !reason.as_str().is_empty()
                && reason.as_str() != "FINISH_REASON_UNSPECIFIED"
            {
                let owned = reason.into_owned();
                self.metadata
                    .insert("gemini.finish_reason".into(), Value::String(owned.clone()));
                self.provider_finish_reason = Some(owned);
                self.saw_terminal_signal = true;
            }
        }
    }

    fn push_incremental_text(
        &mut self,
        thought: bool,
        chunk: Cow<'_, str>,
        events: &mut VecDeque<ModelTurnEvent>,
    ) {
        if thought {
            if !matches!(self.active, Some(ActivePart::Reasoning { .. })) {
                self.flush_active(events);
                let part_id = self.alloc_part_id();
                events.push_back(ModelTurnEvent::Delta(Delta::BeginPart {
                    part_id: part_id.clone(),
                    kind: PartKind::Reasoning,
                }));
                self.active = Some(ActivePart::Reasoning {
                    part_id,
                    buffer: String::new(),
                });
            }
            if let Some(ActivePart::Reasoning { part_id, buffer }) = &mut self.active
                && !chunk.is_empty()
            {
                buffer.push_str(&chunk);
                events.push_back(ModelTurnEvent::Delta(Delta::AppendText {
                    part_id: part_id.clone(),
                    chunk: chunk.into_owned(),
                }));
            }
        } else {
            if !matches!(self.active, Some(ActivePart::Text { .. })) {
                self.flush_active(events);
                let part_id = self.alloc_part_id();
                events.push_back(ModelTurnEvent::Delta(Delta::BeginPart {
                    part_id: part_id.clone(),
                    kind: PartKind::Text,
                }));
                self.active = Some(ActivePart::Text {
                    part_id,
                    buffer: String::new(),
                });
            }
            if let Some(ActivePart::Text { part_id, buffer }) = &mut self.active
                && !chunk.is_empty()
            {
                buffer.push_str(&chunk);
                events.push_back(ModelTurnEvent::Delta(Delta::AppendText {
                    part_id: part_id.clone(),
                    chunk: chunk.into_owned(),
                }));
            }
        }
    }

    /// Finalizes the stream at EOF once a terminal signal (`finishReason` or
    /// `promptFeedback.blockReason`) has been observed.
    pub(crate) fn finalize(&mut self) -> Vec<ModelTurnEvent> {
        let mut events = VecDeque::new();
        self.finalize_into(&mut events);
        events.into_iter().collect()
    }

    pub(crate) fn finalize_into(&mut self, events: &mut VecDeque<ModelTurnEvent>) {
        if self.finished {
            return;
        }
        self.finished = true;
        self.flush_active(events);

        let usage = self.usage.as_ref().map(UsageSnapshot::to_usage);
        if let Some(u) = usage.clone() {
            events.push_back(ModelTurnEvent::Usage(u));
        }

        let has_tool_calls = self
            .committed_parts
            .iter()
            .any(|p| matches!(p, Part::ToolCall(_)));
        let finish_reason = if self.prompt_blocked && self.committed_parts.is_empty() {
            FinishReason::Blocked
        } else {
            map_finish_reason(self.provider_finish_reason.as_deref(), has_tool_calls)
        };

        let mut turn_metadata = self.metadata.clone();
        if let Some(reason) = &self.provider_finish_reason {
            set_provider_finish_reasons(&mut turn_metadata, [reason.as_str()]);
        }

        let output_items = if self.committed_parts.is_empty() {
            Vec::new()
        } else {
            vec![Item {
                id: self.response_id.clone().map(Into::into),
                kind: ItemKind::Assistant,
                parts: std::mem::take(&mut self.committed_parts),
                metadata: std::mem::take(&mut self.metadata),
                usage: None,
                finish_reason: None,
                created_at: None,
            }]
        };

        events.push_back(ModelTurnEvent::Finished(ModelTurnResult {
            finish_reason,
            output_items,
            usage,
            metadata: turn_metadata,
            model: self.model.take(),
            response_id: self.response_id.take(),
        }));
    }

    fn handle_part(
        &mut self,
        raw_part: &Value,
        events: &mut VecDeque<ModelTurnEvent>,
    ) -> Result<(), LoopError> {
        let thought = raw_part
            .get("thought")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let signature = raw_part.get("thoughtSignature").and_then(Value::as_str);

        // Incremental unsigned reasoning text (coalesced into active part).
        // Signed reasoning parts are kept separate to preserve exact part boundaries.
        if thought
            && signature.is_none()
            && let Some(chunk) = raw_part.get("text").and_then(Value::as_str)
        {
            self.push_incremental_text(true, Cow::Borrowed(chunk), events);
            return Ok(());
        }

        // Incremental unsigned visible text (coalesced into active part).
        // Signed text parts (including empty signed text) are committed separately.
        if !thought
            && signature.is_none()
            && raw_part.get("functionCall").is_none()
            && let Some(chunk) = raw_part.get("text").and_then(Value::as_str)
        {
            self.push_incremental_text(false, Cow::Borrowed(chunk), events);
            return Ok(());
        }

        // Signed text/reasoning or non-streaming part (functionCall, inlineData,
        // toolCall/toolResponse, executableCode, redacted thought, etc.)
        self.flush_active(events);
        if let Some(part) = parse_part(raw_part, &self.synthetic_turn_ns, &mut self.call_counter)
            .map_err(|e| LoopError::Provider(e.to_string()))?
        {
            match &part {
                Part::Text(t) => {
                    let part_id = self.alloc_part_id();
                    events.push_back(ModelTurnEvent::Delta(Delta::BeginPart {
                        part_id: part_id.clone(),
                        kind: PartKind::Text,
                    }));
                    if !t.text.is_empty() {
                        events.push_back(ModelTurnEvent::Delta(Delta::AppendText {
                            part_id,
                            chunk: t.text.clone(),
                        }));
                    }
                }
                Part::Reasoning(r) => {
                    let part_id = self.alloc_part_id();
                    events.push_back(ModelTurnEvent::Delta(Delta::BeginPart {
                        part_id: part_id.clone(),
                        kind: PartKind::Reasoning,
                    }));
                    if let Some(summary) = &r.summary
                        && !summary.is_empty()
                    {
                        events.push_back(ModelTurnEvent::Delta(Delta::AppendText {
                            part_id,
                            chunk: summary.clone(),
                        }));
                    }
                }
                Part::ToolCall(call) => {
                    events.push_back(ModelTurnEvent::ToolCall(call.clone()));
                }
                _ => {}
            }
            events.push_back(ModelTurnEvent::Delta(Delta::CommitPart {
                part: part.clone(),
            }));
            self.committed_parts.push(part);
        }
        Ok(())
    }

    fn flush_active(&mut self, events: &mut VecDeque<ModelTurnEvent>) {
        let Some(active) = self.active.take() else {
            return;
        };
        let part = match active {
            ActivePart::Text { buffer, .. } => Part::Text(TextPart::new(buffer)),
            ActivePart::Reasoning { buffer, .. } => Part::Reasoning(ReasoningPart::summary(buffer)),
        };
        events.push_back(ModelTurnEvent::Delta(Delta::CommitPart {
            part: part.clone(),
        }));
        self.committed_parts.push(part);
    }

    fn alloc_part_id(&mut self) -> PartId {
        let id = PartId::new(format!("part-{}", self.next_part_index));
        self.next_part_index += 1;
        id
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn streams_thoughts_then_text_then_finish() {
        let mut tr = EventTranslator::new();
        let e1 = tr
            .handle(&SseEvent {
                data: json!({
                    "responseId": "r1",
                    "modelVersion": "gemini-2.5-pro",
                    "candidates": [{
                        "content": { "role": "model", "parts": [{ "thought": true, "text": "Step 1. " }] }
                    }]
                })
                .to_string(),
            })
            .unwrap();
        assert!(matches!(
            e1[0],
            ModelTurnEvent::Delta(Delta::BeginPart {
                kind: PartKind::Reasoning,
                ..
            })
        ));
        assert!(matches!(
            e1[1],
            ModelTurnEvent::Delta(Delta::AppendText { ref chunk, .. }) if chunk == "Step 1. "
        ));

        let e2 = tr
            .handle(&SseEvent {
                data: json!({
                    "candidates": [{
                        "content": { "role": "model", "parts": [{ "text": "Hello " }] }
                    }]
                })
                .to_string(),
            })
            .unwrap();
        // Reasoning part committed, Text part begun & appended
        assert!(matches!(
            e2[0],
            ModelTurnEvent::Delta(Delta::CommitPart {
                part: Part::Reasoning(_)
            })
        ));
        assert!(matches!(
            e2[1],
            ModelTurnEvent::Delta(Delta::BeginPart {
                kind: PartKind::Text,
                ..
            })
        ));

        let e3 = tr
            .handle(&SseEvent {
                data: json!({
                    "candidates": [{
                        "content": { "role": "model", "parts": [{ "text": "world!" }] },
                        "finishReason": "STOP"
                    }],
                    "usageMetadata": {
                        "promptTokenCount": 20,
                        "candidatesTokenCount": 5,
                        "thoughtsTokenCount": 8
                    }
                })
                .to_string(),
            })
            .unwrap();
        assert!(matches!(
            e3[0],
            ModelTurnEvent::Delta(Delta::AppendText { ref chunk, .. }) if chunk == "world!"
        ));
        assert!(tr.saw_terminal_signal());

        let final_events = tr.finalize();
        let ModelTurnEvent::Finished(result) = final_events.last().unwrap() else {
            panic!("expected Finished");
        };
        assert_eq!(result.finish_reason, FinishReason::Completed);
        assert_eq!(result.output_items[0].parts.len(), 2);
        assert_eq!(
            result
                .usage
                .as_ref()
                .unwrap()
                .tokens
                .as_ref()
                .unwrap()
                .reasoning_tokens,
            Some(8)
        );
    }

    #[test]
    fn preserves_part_boundaries_for_streamed_thought_signatures() {
        let mut translator = EventTranslator::new();
        let mut events = VecDeque::new();
        translator
            .handle_part(&json!({ "text": "Answer" }), &mut events)
            .unwrap();
        translator
            .handle_part(
                &json!({ "text": "", "thoughtSignature": "sig-1" }),
                &mut events,
            )
            .unwrap();
        translator
            .handle_part(
                &json!({ "text": "", "thoughtSignature": "sig-2" }),
                &mut events,
            )
            .unwrap();
        translator.flush_active(&mut events);
        let [Part::Text(answer), Part::Text(s1), Part::Text(s2)] =
            translator.committed_parts.as_slice()
        else {
            panic!(
                "expected three separate text parts, got {:?}",
                translator.committed_parts
            );
        };
        assert_eq!(answer.text, "Answer");
        assert!(!answer.metadata.contains_key("gemini.thought_signature"));
        assert!(s1.text.is_empty());
        assert_eq!(s1.metadata["gemini.thought_signature"], "sig-1");
        assert!(s2.text.is_empty());
        assert_eq!(s2.metadata["gemini.thought_signature"], "sig-2");
    }

    #[test]
    fn fast_decoder_preserves_null_keys_borrows_strings_and_validates_skipped_fields() {
        let mut translator = EventTranslator::new();
        let mut out = VecDeque::new();

        // Explicit `"error": null` must trigger error handling.
        assert!(
            translator
                .handle_into(
                    &SseEvent {
                        data: r#"{"error":null}"#.into()
                    },
                    &mut out
                )
                .is_err()
        );
        assert!(out.is_empty());

        // Explicit `"functionCall": null` on a text part must fall back to Value parser (not emit text).
        let mut t2 = EventTranslator::new();
        let mut out2 = VecDeque::new();
        let res = t2.handle_into(
            &SseEvent {
                data:
                    r#"{"candidates":[{"content":{"parts":[{"text":"hi","functionCall":null}]}}]}"#
                        .into(),
            },
            &mut out2,
        );
        assert!(res.is_err());
        assert!(out2.is_empty());

        // Out-of-range skipped number must fail frame parsing.
        let mut t3 = EventTranslator::new();
        let mut out3 = VecDeque::new();
        assert!(
            t3.handle_into(
                &SseEvent {
                    data: r#"{"candidates":[{"content":{"parts":[{"text":"hi"}]}}],"extra":1e400}"#
                        .into(),
                },
                &mut out3,
            )
            .is_err()
        );
        assert!(out3.is_empty());

        // Borrowed string check + array rejection.
        let parsed: GeminiStreamChunk<'_> = serde_json::from_str(
            r#"{"responseId":"resp-1","candidates":[{"content":{"parts":[{"text":"hello"}]}}]}"#,
        )
        .unwrap();
        assert!(matches!(
            parsed.response_id.unwrap().0,
            Cow::Borrowed("resp-1")
        ));
        assert!(serde_json::from_str::<GeminiStreamChunk<'_>>(r#"["resp-1"]"#).is_err());
    }
}
