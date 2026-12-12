//! Exact official Qwen4-35B-A3B prompt renderer, anchor extractor, and control-token FSM.

use crate::canonical::{gen_id, CanonicalMessage, CanonicalToolCall, CanonicalToolDef};
use crate::json::{parse_json, Json};
use std::collections::HashMap;

// Exact Qwen4-35B-A3B GGUF special control token IDs (type=3)
pub const TOK_ENDOFTEXT: i64 = 248044;
pub const TOK_IM_END: i64 = 248046;
pub const TOK_TOOL_CALL_START: i64 = 248058;
pub const TOK_TOOL_CALL_END: i64 = 248059;
pub const TOK_THINK_START: i64 = 248068;
pub const TOK_THINK_END: i64 = 248069;

pub fn is_stop_token(tok_id: i64) -> bool {
    tok_id == TOK_ENDOFTEXT || tok_id == TOK_IM_END
}

pub fn render_tools(tools: &[CanonicalToolDef]) -> String {
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in tools {
        t.openai_spec.write_to(&mut out);
        out.push('\n');
    }
    out.push_str(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
         <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n\
         {parameter-value}\n</parameter>\n</function>\n</tool_call>",
    );
    out
}

pub fn render_tool_calls(calls: &[CanonicalToolCall]) -> String {
    let mut out = String::new();
    for tc in calls {
        out.push_str("<tool_call>\n<function=");
        out.push_str(&tc.name);
        out.push_str(">\n");
        if let Some(entries) = tc.arguments_obj.as_object() {
            for (k, v) in entries {
                out.push_str("<parameter=");
                out.push_str(k);
                out.push_str(">\n");
                match v {
                    Json::Str(s) => out.push_str(s),
                    other => other.write_to(&mut out),
                }
                out.push_str("\n</parameter>\n");
            }
        } else if !tc.arguments_json.trim().is_empty() && tc.arguments_json.trim() != "{}" {
            out.push_str("<parameter=_raw>\n");
            out.push_str(&tc.arguments_json);
            out.push_str("\n</parameter>\n");
        }
        out.push_str("</function>\n</tool_call>");
    }
    out
}

/// Official Qwen4 tool message reordering: align contiguous `tool` messages with prior `assistant.tool_calls` order.
pub fn reorder_tool_messages(messages: &[CanonicalMessage]) -> Vec<CanonicalMessage> {
    let mut result: Vec<CanonicalMessage> = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<String> = Vec::new();
    let mut pending: Vec<(Option<usize>, CanonicalMessage)> = Vec::new();
    let mut unresolved = false;

    let flush_pending = |pending: &mut Vec<(Option<usize>, CanonicalMessage)>,
                         unresolved: &mut bool,
                         result: &mut Vec<CanonicalMessage>| {
        if !pending.is_empty() {
            if !*unresolved {
                pending.sort_by_key(|(pos, _)| pos.unwrap_or(usize::MAX));
            }
            for (_, m) in pending.drain(..) {
                result.push(m);
            }
            *unresolved = false;
        }
    };

    for m in messages {
        if m.role != "tool" {
            flush_pending(&mut pending, &mut unresolved, &mut result);
            if m.role == "assistant" {
                call_ids = m.tool_calls.iter().map(|c| c.id.clone()).collect();
            }
            result.push(m.clone());
        } else {
            let pos = m
                .tool_call_id
                .as_deref()
                .and_then(|cid| call_ids.iter().position(|id| id == cid));
            if pos.is_none() {
                unresolved = true;
            }
            pending.push((pos, m.clone()));
        }
    }
    flush_pending(&mut pending, &mut unresolved, &mut result);
    result
}

/// Build exact official Qwen4 prompt AND return stable system+tools anchor prefix for prefix-cache pinning.
pub fn build_qwen4_prompt_with_anchor(
    messages: &[CanonicalMessage],
    tools: &[CanonicalToolDef],
    effort: &str,
    preserve_thinking: bool,
) -> (String, String) {
    let ordered = reorder_tool_messages(messages);
    let mut last_user: Option<usize> = None;
    if !preserve_thinking {
        for (i, m) in ordered.iter().enumerate() {
            if m.role == "user" {
                last_user = Some(i);
            }
        }
    }

    let mut prompt = String::with_capacity(4096);
    prompt.push_str("<|im_start|>system\nReasoning effort is set to ");
    prompt.push_str(effort);
    prompt.push('.');
    if !tools.is_empty() {
        prompt.push_str("\n\n");
        prompt.push_str(&render_tools(tools));
    }
    prompt.push_str("<|im_end|>\n");

    let mut anchor_end_byte: Option<usize> = None;
    for (i, m) in ordered.iter().enumerate() {
        let role = if m.role == "developer" { "system" } else { m.role.as_str() };
        if role != "system" && anchor_end_byte.is_none() {
            anchor_end_byte = Some(prompt.len());
        }
        match role {
            "system" | "user" => {
                prompt.push_str("<|im_start|>");
                prompt.push_str(role);
                prompt.push('\n');
                prompt.push_str(&m.content);
                prompt.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let reasoning = if !preserve_thinking && last_user.map_or(false, |lu| i < lu) {
                    ""
                } else {
                    m.reasoning.as_deref().unwrap_or("").trim()
                };
                let content = m.content.trim();
                prompt.push_str("<|im_start|>assistant\n<think>");
                if effort == "off" && reasoning.is_empty() {
                    prompt.push_str("</think>");
                } else {
                    prompt.push_str(reasoning);
                    prompt.push_str("</think>");
                }
                prompt.push_str(content);
                if !m.tool_calls.is_empty() {
                    prompt.push_str(&render_tool_calls(&m.tool_calls));
                }
                prompt.push_str("<|im_end|>\n");
            }
            "tool" => {
                prompt.push_str("<|im_start|>tool\n");
                prompt.push_str(&m.content);
                prompt.push_str("\n<|im_end|>\n");
            }
            _ => {
                prompt.push_str("<|im_start|>user\n");
                prompt.push_str(&m.content);
                prompt.push_str("<|im_end|>\n");
            }
        }
    }

    let anchor = prompt[..anchor_end_byte.unwrap_or(prompt.len())].to_string();
    if effort == "off" {
        prompt.push_str("<|im_start|>assistant\n<think></think>");
    } else {
        prompt.push_str("<|im_start|>assistant\n<think>");
    }
    (prompt, anchor)
}

pub type ToolSchemas = HashMap<String, HashMap<String, Json>>;

pub fn build_tool_param_schemas(tools: &[CanonicalToolDef]) -> ToolSchemas {
    let mut map = HashMap::new();
    for t in tools {
        let mut props_map = HashMap::new();
        if let Some(props) = t.parameters.get("properties").and_then(Json::as_object) {
            for (k, v) in props {
                props_map.insert(k.clone(), v.clone());
            }
        }
        map.insert(t.name.clone(), props_map);
    }
    map
}

fn coerce_param_value(raw_val: &str, prop_schema: Option<&Json>) -> Json {
    let mut ptype: Option<&str> = None;
    if let Some(schema) = prop_schema {
        if let Some(t) = schema.get("type") {
            if let Some(s) = t.as_str() {
                ptype = Some(s);
            } else if let Some(arr) = t.as_array() {
                for cand in arr {
                    if let Some(s) = cand.as_str() {
                        if s != "null" {
                            ptype = Some(s);
                            break;
                        }
                    }
                }
            }
        }
    }

    let st = raw_val.trim();
    match ptype {
        Some("string") => Json::Str(raw_val.to_string()),
        Some("integer") => st
            .parse::<i64>()
            .map(Json::Int)
            .unwrap_or_else(|_| Json::Str(raw_val.to_string())),
        Some("number") => st
            .parse::<i64>()
            .map(Json::Int)
            .or_else(|_| st.parse::<f64>().ok().filter(|f| f.is_finite()).map(Json::Float).ok_or(()))
            .unwrap_or_else(|_| Json::Str(raw_val.to_string())),
        Some("boolean") => match st.to_ascii_lowercase().as_str() {
            "true" => Json::Bool(true),
            "false" => Json::Bool(false),
            _ => Json::Str(raw_val.to_string()),
        },
        Some("array") | Some("object") => {
            parse_json(st).unwrap_or_else(|_| Json::Str(raw_val.to_string()))
        }
        None if st.starts_with('{') || st.starts_with('[') => {
            parse_json(st).unwrap_or_else(|_| Json::Str(raw_val.to_string()))
        }
        _ => Json::Str(raw_val.to_string()),
    }
}

pub fn parse_qwen4_tool_call_body(body: &str, schemas: &ToolSchemas) -> Vec<CanonicalToolCall> {
    let mut calls = Vec::new();
    let mut rest = body;

    while let Some(fn_start) = rest.find("<function=") {
        let after_tag = &rest[fn_start + "<function=".len()..];
        let Some(gt) = after_tag.find('>') else {
            break;
        };
        let fn_name = after_tag[..gt].trim().to_string();
        let after_open = &after_tag[gt + 1..];
        let (fn_inner, next_rest) = match after_open.find("</function>") {
            Some(end_idx) => (&after_open[..end_idx], &after_open[end_idx + "</function>".len()..]),
            None => (after_open, ""),
        };

        let props = schemas.get(&fn_name);
        let mut args_entries: Vec<(String, Json)> = Vec::new();
        let mut p_rest = fn_inner;
        while let Some(p_start) = p_rest.find("<parameter=") {
            let pa = &p_rest[p_start + "<parameter=".len()..];
            let Some(pgt) = pa.find('>') else {
                break;
            };
            let pname = pa[..pgt].trim().to_string();
            let p_after = &pa[pgt + 1..];
            let (raw_inner, p_next) = match p_after.find("</parameter>") {
                Some(pe) => (&p_after[..pe], &p_after[pe + "</parameter>".len()..]),
                None => (p_after, ""),
            };
            // Match regex `>\s*\n?(.*?)\n?</parameter>`: trim one optional leading & trailing newline
            let mut val = raw_inner;
            if let Some(s) = val.strip_prefix("\r\n") {
                val = s;
            } else if let Some(s) = val.strip_prefix('\n') {
                val = s;
            }
            if let Some(s) = val.strip_suffix("\r\n") {
                val = s;
            } else if let Some(s) = val.strip_suffix('\n') {
                val = s;
            }
            let coerced = coerce_param_value(val, props.and_then(|m| m.get(&pname)));
            args_entries.push((pname, coerced));
            p_rest = p_next;
        }

        let args_obj = Json::Object(args_entries);
        let args_json = args_obj.to_json_string();
        calls.push(CanonicalToolCall {
            id: gen_id("call_"),
            name: fn_name,
            arguments_json: args_json,
            arguments_obj: args_obj,
        });
        rest = next_rest;
    }

    // Fallback: JSON inside <tool_call>{...}</tool_call>
    if calls.is_empty() {
        let st = body.trim();
        if st.starts_with('{') {
            if let Ok(obj) = parse_json(st) {
                if let Some(name) = obj.get_str("name") {
                    let args_val = obj.get("arguments").cloned().unwrap_or_else(|| Json::Object(vec![]));
                    let (args_obj, args_json) = match args_val {
                        Json::Str(s) => {
                            let parsed = parse_json(&s).unwrap_or_else(|_| Json::Object(vec![]));
                            (parsed, s)
                        }
                        other => {
                            let s = other.to_json_string();
                            (other, s)
                        }
                    };
                    calls.push(CanonicalToolCall {
                        id: gen_id("call_"),
                        name: name.to_string(),
                        arguments_json: args_json,
                        arguments_obj: args_obj,
                    });
                }
            }
        }
    }

    calls
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Reasoning(String),
    Text(String),
    ToolCall(usize, CanonicalToolCall),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Think,
    Content,
    ToolCall,
}

pub struct Qwen4StreamParser {
    state: ParserState,
    schemas: ToolSchemas,
    tool_buf: String,
    strip_leading_ws_in_content: bool,
    pub tool_calls: Vec<CanonicalToolCall>,
}

impl Qwen4StreamParser {
    pub fn new(initial_thinking: bool, schemas: ToolSchemas) -> Self {
        Self {
            state: if initial_thinking {
                ParserState::Think
            } else {
                ParserState::Content
            },
            schemas,
            tool_buf: String::new(),
            strip_leading_ws_in_content: !initial_thinking,
            tool_calls: Vec::new(),
        }
    }

    pub fn feed(&mut self, tok_id: Option<i64>, piece: &str) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        if let Some(tid) = tok_id {
            if is_stop_token(tid) {
                return events;
            }
            if tid == TOK_THINK_START {
                self.state = ParserState::Think;
                return events;
            }
            if tid == TOK_THINK_END {
                if self.state == ParserState::Think {
                    self.state = ParserState::Content;
                    self.strip_leading_ws_in_content = true;
                }
                return events;
            }
            if tid == TOK_TOOL_CALL_START {
                self.state = ParserState::ToolCall;
                self.tool_buf.clear();
                return events;
            }
            if tid == TOK_TOOL_CALL_END {
                if self.state == ParserState::ToolCall {
                    let parsed = parse_qwen4_tool_call_body(&self.tool_buf, &self.schemas);
                    for tc in parsed {
                        let idx = self.tool_calls.len();
                        self.tool_calls.push(tc.clone());
                        events.push(StreamEvent::ToolCall(idx, tc));
                    }
                    self.tool_buf.clear();
                    self.state = ParserState::Content;
                    self.strip_leading_ws_in_content = true;
                }
                return events;
            }
        }

        if piece.is_empty() {
            return events;
        }

        match self.state {
            ParserState::Think => {
                if let Some(idx) = piece.find("</think>") {
                    let pre = &piece[..idx];
                    let post = &piece[idx + "</think>".len()..];
                    if !pre.is_empty() {
                        events.push(StreamEvent::Reasoning(pre.to_string()));
                    }
                    self.state = ParserState::Content;
                    let trimmed = post.trim_start_matches(|c| c == '\r' || c == '\n');
                    if !trimmed.is_empty() {
                        events.push(StreamEvent::Text(trimmed.to_string()));
                        self.strip_leading_ws_in_content = false;
                    } else {
                        self.strip_leading_ws_in_content = true;
                    }
                } else {
                    events.push(StreamEvent::Reasoning(piece.to_string()));
                }
            }
            ParserState::ToolCall => {
                self.tool_buf.push_str(piece);
            }
            ParserState::Content => {
                let mut text = piece;
                if self.strip_leading_ws_in_content {
                    text = text.trim_start_matches(|c| c == '\r' || c == '\n');
                    if text.is_empty() {
                        return events;
                    }
                    self.strip_leading_ws_in_content = false;
                }
                events.push(StreamEvent::Text(text.to_string()));
            }
        }
        events
    }

    pub fn flush(&mut self) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        if self.state == ParserState::ToolCall && !self.tool_buf.is_empty() {
            let parsed = parse_qwen4_tool_call_body(&self.tool_buf, &self.schemas);
            for tc in parsed {
                let idx = self.tool_calls.len();
                self.tool_calls.push(tc.clone());
                events.push(StreamEvent::ToolCall(idx, tc));
            }
            self.tool_buf.clear();
            self.state = ParserState::Content;
        }
        events
    }
}
