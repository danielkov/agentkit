use std::borrow::Cow;
use std::sync::Arc;

use agentkit_core::{Item, ItemKind, Part, PartKind};
use agentkit_loop::{PromptCacheBreakpoint, TurnRequest};
use agentkit_tools_core::ToolSpec;
use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};
use serde_json::{Map, Value};

use crate::error::CompletionsError;
use crate::media::{file_to_content, media_to_content};
use crate::{
    CompletionsCacheControl, CompletionsExplicitPromptCache, CompletionsProvider,
    CompletionsStreamOptions,
};

pub(crate) fn build_request_bytes<P: CompletionsProvider>(
    provider: &P,
    request: &TurnRequest,
) -> Result<Vec<u8>, CompletionsError> {
    let cache_plan = provider
        .prompt_cache_plan(request)
        .map_err(|error| CompletionsError::Protocol(error.to_string()))?;

    let mut config_fields =
        match serde_json::to_value(provider.config()).map_err(CompletionsError::Serialize)? {
            Value::Object(fields) => fields,
            _ => Map::new(),
        };

    let track_item_map = cache_plan.explicit.is_some();
    let (mut messages, mut item_map) = build_messages(&request.transcript, track_item_map)?;
    if provider.requires_alternating_roles() {
        merge_consecutive_user_messages(&mut messages, &mut item_map);
    }

    let streaming = provider.streaming();
    let stream_options = if streaming
        && !config_fields.contains_key("stream_options")
        && !cache_plan.extra_fields.contains_key("stream_options")
    {
        provider.stream_options()
    } else {
        None
    };

    let mut tools = build_tools(&request.available_tools)?;
    let mut extra_fields = cache_plan.extra_fields;

    // Reject unsupported collisions in `extra_fields` rather than silently
    // discarding a provider's per-turn override.
    for key in extra_fields.keys() {
        let collision = match key.as_str() {
            "messages" | "stream" => true,
            "tools" => !tools.is_empty(),
            "prompt_cache_key" => cache_plan.prompt_cache_key.is_some(),
            "prompt_cache_retention" => cache_plan.prompt_cache_retention.is_some(),
            _ => false,
        };
        if collision {
            return Err(CompletionsError::Protocol(format!(
                "prompt_cache_plan.extra_fields cannot override reserved field `{key}`"
            )));
        }
    }

    // Standard top-level keys and provider cache plan keys take precedence
    // over any matching keys in `provider.config()`, avoiding duplicate JSON
    // object members on the wire.
    config_fields.remove("messages");
    config_fields.remove("stream");
    if !tools.is_empty() {
        config_fields.remove("tools");
    }
    config_fields.remove("user");
    if cache_plan.prompt_cache_key.is_some() {
        config_fields.remove("prompt_cache_key");
    }
    if cache_plan.prompt_cache_retention.is_some() {
        config_fields.remove("prompt_cache_retention");
    }
    for key in extra_fields.keys() {
        config_fields.remove(key);
    }

    if let Some(explicit) = &cache_plan.explicit {
        apply_explicit_prompt_cache(
            &mut messages,
            &mut tools,
            &mut extra_fields,
            &mut config_fields,
            &item_map,
            explicit,
        )?;
    }

    let wire = CompletionsWireBody {
        config_fields: &config_fields,
        messages: &messages,
        stream: streaming,
        stream_options: stream_options.as_ref(),
        tools: &tools,
        user: (!extra_fields.contains_key("user")).then_some(request.session_id.as_str()),
        prompt_cache_key: cache_plan.prompt_cache_key.as_deref(),
        prompt_cache_retention: cache_plan.prompt_cache_retention.as_deref(),
        extra_fields: &extra_fields,
    };

    let estimated = estimate_request_capacity(&request.transcript, &request.available_tools);
    let mut bytes = Vec::with_capacity(estimated);
    serde_json::to_writer(&mut bytes, &wire).map_err(CompletionsError::Serialize)?;
    Ok(bytes)
}

#[cfg(test)]
pub(crate) fn build_request_body<P: CompletionsProvider>(
    provider: &P,
    request: &TurnRequest,
) -> Result<Value, CompletionsError> {
    let bytes = build_request_bytes(provider, request)?;
    serde_json::from_slice(&bytes).map_err(CompletionsError::Serialize)
}

struct CompletionsWireBody<'a> {
    config_fields: &'a Map<String, Value>,
    messages: &'a [ChatMessage<'a>],
    stream: bool,
    stream_options: Option<&'a CompletionsStreamOptions>,
    tools: &'a [ToolDefinition<'a>],
    user: Option<&'a str>,
    prompt_cache_key: Option<&'a str>,
    prompt_cache_retention: Option<&'a str>,
    extra_fields: &'a Map<String, Value>,
}

impl Serialize for CompletionsWireBody<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        for (key, value) in self.config_fields {
            map.serialize_entry(key, value)?;
        }
        map.serialize_entry("messages", self.messages)?;
        map.serialize_entry("stream", &self.stream)?;
        if let Some(options) = self.stream_options {
            map.serialize_entry("stream_options", options)?;
        }
        if !self.tools.is_empty() {
            map.serialize_entry("tools", self.tools)?;
        }
        if let Some(user) = self.user {
            map.serialize_entry("user", user)?;
        }
        if let Some(key) = self.prompt_cache_key {
            map.serialize_entry("prompt_cache_key", key)?;
        }
        if let Some(retention) = self.prompt_cache_retention {
            map.serialize_entry("prompt_cache_retention", retention)?;
        }
        for (key, value) in self.extra_fields {
            map.serialize_entry(key, value)?;
        }
        map.end()
    }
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
}
