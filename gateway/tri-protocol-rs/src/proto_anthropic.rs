//! Anthropic Messages API protocol adapter (POST /v1/messages & POST /v1/messages/count_tokens).

use crate::canonical::{
    fresh_seed, gen_id, normalize_effort, CanonicalMessage, CanonicalRequest, CanonicalToolCall,
    CanonicalToolDef, FinishReason, ProtocolKind, UpstreamTimings,
};
use crate::config::GatewayConfig;
use crate::http::{send_json, send_sse_event, send_sse_headers};
use crate::json::Json;
use crate::proto_openai_chat::render_content_json;
use std::io;
use std::net::TcpStream;

pub fn parse_anthropic_request(req: &Json, cfg: &GatewayConfig) -> Result<CanonicalRequest, String> {
    let mut messages: Vec<CanonicalMessage> = Vec::new();

    if let Some(sys) = req.get("system") {
        let sys_str = match sys {
            Json::Str(s) => s.clone(),
            Json::Array(arr) => {
                let mut parts = Vec::new();
                for block in arr {
                    if let Some(t) = block.get_str("text") {
                        parts.push(t.to_string());
                    }
                }
                parts.join("\n\n")
            }
            _ => String::new(),
        };
        if !sys_str.is_empty() {
            messages.push(CanonicalMessage {
                role: "system".into(),
                content: sys_str,
                reasoning: None,
                tool_calls: vec![],
                tool_call_id: None,
            });
        }
    }

    let raw_msgs = req
        .get_array("messages")
        .ok_or_else(|| "Missing messages[] in /v1/messages request".to_string())?;
    if raw_msgs.is_empty() {
        return Err("Empty messages[] in /v1/messages request".into());
    }

    for m in raw_msgs {
        let role = m.get_str("role").unwrap_or("user");
        match m.get("content") {
            Some(Json::Str(s)) => {
                messages.push(CanonicalMessage {
                    role: role.to_string(),
                    content: s.clone(),
                    reasoning: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                });
            }
            Some(Json::Array(blocks)) => {
                if role == "assistant" {
                    let mut reasoning_parts = Vec::new();
                    let mut text_parts = Vec::new();
                    let mut tool_calls = Vec::new();
                    for b in blocks {
                        match b.get_str("type") {
                            Some("thinking") => {
                                if let Some(th) = b.get_str("thinking") {
                                    reasoning_parts.push(th.to_string());
                                }
                            }
                            Some("text") => {
                                if let Some(t) = b.get_str("text") {
                                    text_parts.push(t.to_string());
                                }
                            }
                            Some("tool_use") => {
                                let id = b.get_str("id").unwrap_or("").to_string();
                                let name = b.get_str("name").unwrap_or("").to_string();
                                let input_obj = b
                                    .get("input")
                                    .cloned()
                                    .unwrap_or_else(|| Json::Object(vec![]));
                                let input_json = input_obj.to_json_string();
                                tool_calls.push(CanonicalToolCall {
                                    id,
                                    name,
                                    arguments_json: input_json,
                                    arguments_obj: input_obj,
                                });
                            }
                            _ => {}
                        }
                    }
                    let reasoning = if reasoning_parts.is_empty() {
                        None
                    } else {
                        Some(reasoning_parts.join("\n"))
                    };
                    messages.push(CanonicalMessage {
                        role: "assistant".into(),
                        content: text_parts.join(""),
                        reasoning,
                        tool_calls,
                        tool_call_id: None,
                    });
                } else {
                    // User turn may contain tool_result blocks + user text blocks.
                    // Emit tool_result blocks as canonical `tool` messages first, then any remaining text as `user`.
                    let mut user_text = Vec::new();
                    for b in blocks {
                        match b.get_str("type") {
                            Some("tool_result") => {
                                let cid = b.get_str("tool_use_id").map(ToString::to_string);
                                let mut content = render_content_json(b.get("content"));
                                if b.get_bool("is_error") == Some(true) && !content.starts_with("Error:") {
                                    content = format!("Error: {}", content);
                                }
                                messages.push(CanonicalMessage {
                                    role: "tool".into(),
                                    content,
                                    reasoning: None,
                                    tool_calls: vec![],
                                    tool_call_id: cid,
                                });
                            }
                            Some("text") | None => {
                                if let Some(t) = b.get_str("text") {
                                    user_text.push(t.to_string());
                                }
                            }
                            Some("image") => {
                                user_text.push("<|vision_start|><|image_pad|><|vision_end|>".into());
                            }
                            _ => {}
                        }
                    }
                    if !user_text.is_empty() {
                        messages.push(CanonicalMessage {
                            role: "user".into(),
                            content: user_text.join("\n"),
                            reasoning: None,
                            tool_calls: vec![],
                            tool_call_id: None,
                        });
                    }
                }
            }
            other => {
                messages.push(CanonicalMessage {
                    role: role.to_string(),
                    content: render_content_json(other),
                    reasoning: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                });
            }
        }
    }

    let mut tools = Vec::new();
    if let Some(raw_tools) = req.get_array("tools") {
        for t in raw_tools {
            let Some(name) = t.get_str("name") else {
                continue;
            };
            let description = t.get_str("description").unwrap_or("").to_string();
            let parameters = t
                .get("input_schema")
                .or_else(|| t.get("parameters"))
                .cloned()
                .unwrap_or_else(|| Json::obj(vec![("type", Json::s("object"))]));
            let fn_spec = Json::obj(vec![
                ("name", Json::s(name)),
                ("description", Json::s(&description)),
                ("parameters", parameters.clone()),
            ]);
            let openai_spec = Json::obj(vec![("type", Json::s("function")), ("function", fn_spec)]);
            tools.push(CanonicalToolDef {
                name: name.to_string(),
                parameters,
                openai_spec,
            });
        }
    }

    let (enable_thinking, raw_effort) = match req.get("thinking") {
        Some(th) => match th.get_str("type") {
            Some("disabled") => (Some(false), Some("off")),
            Some("enabled") => {
                let budget = th.get_i64("budget_tokens").unwrap_or(8192);
                let eff = if budget <= 2048 { "low" } else { "high" };
                (Some(true), Some(eff))
            }
            Some("adaptive") => (Some(true), Some("high")),
            _ => (None, None),
        },
        None => (None, None),
    };
    let effort = normalize_effort(raw_effort, enable_thinking, &cfg.default_reasoning_effort);

    let (n_predict, clamp_n_predict) = match req.get_i64("max_tokens") {
        Some(v) if v > 0 => (v as usize, false),
        _ => (cfg.default_max_tokens, true),
    };

    let temperature = req.get_f64("temperature").unwrap_or(cfg.default_temperature);
    let top_p = req.get_f64("top_p").unwrap_or(cfg.default_top_p);
    let top_k = req
        .get_i64("top_k")
        .unwrap_or(if temperature > 0.0 { cfg.default_top_k } else { 1 });
    let seed = req
        .get_i64("seed")
        .map(|s| s as u64)
        .unwrap_or_else(fresh_seed);
    let cache_prompt = req.get_bool("cache_prompt").unwrap_or(cfg.default_cache_prompt);
    let stream = req.get_bool("stream").unwrap_or(false);
    let req_model = req
        .get_str("model")
        .filter(|s| !s.is_empty())
        .unwrap_or(&cfg.model_id)
        .to_string();

    let mut stop_sequences = Vec::new();
    if let Some(arr) = req.get_array("stop_sequences") {
        for item in arr {
            if let Some(s) = item.as_str() {
                if !s.is_empty() {
                    stop_sequences.push(s.to_string());
                }
            }
        }
    }

    Ok(CanonicalRequest {
        protocol: ProtocolKind::AnthropicMessages,
        req_model,
        messages,
        tools,
        effort,
        preserve_thinking: cfg.default_preserve_thinking,
        n_predict,
        clamp_n_predict,
        temperature,
        top_p,
        top_k,
        seed,
        cache_prompt,
        stream,
        include_usage: true,
        stop_sequences,
        store_response: false,
    })
}

pub fn build_anthropic_usage(timings: &UpstreamTimings, completion_tokens: u64) -> Json {
    let out_toks = if timings.predicted_n > 0 {
        timings.predicted_n
    } else {
        completion_tokens
    };
    // Anthropic convention: input_tokens = non-cached prompt tokens, cache_read_input_tokens = cached prefix tokens
    Json::obj(vec![
        ("input_tokens", Json::Int(timings.prompt_n as i64)),
        ("cache_creation_input_tokens", Json::Int(0)),
        ("cache_read_input_tokens", Json::Int(timings.cache_n as i64)),
        ("output_tokens", Json::Int(out_toks as i64)),
    ])
}

pub fn send_anthropic_error(sock: &mut TcpStream, code: u16, err_type: &str, msg: &str) -> io::Result<()> {
    let body = Json::obj(vec![
        ("type", Json::s("error")),
        (
            "error",
            Json::obj(vec![("type", Json::s(err_type)), ("message", Json::s(msg))]),
        ),
    ]);
    send_json(sock, code, &body)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveBlock {
    None,
    Thinking,
    Text,
}

pub struct AnthropicStreamWriter<'a> {
    sock: &'a mut TcpStream,
    active: ActiveBlock,
    block_index: i64,
}

impl<'a> AnthropicStreamWriter<'a> {
    pub fn start(sock: &'a mut TcpStream, msg_id: &str, model: &str) -> io::Result<Self> {
        send_sse_headers(sock)?;
        let start_ev = Json::obj(vec![
            ("type", Json::s("message_start")),
            (
                "message",
                Json::obj(vec![
                    ("id", Json::s(msg_id)),
                    ("type", Json::s("message")),
                    ("role", Json::s("assistant")),
                    ("content", Json::Array(vec![])),
                    ("model", Json::s(model)),
                    ("stop_reason", Json::Null),
                    ("stop_sequence", Json::Null),
                    (
                        "usage",
                        Json::obj(vec![
                            ("input_tokens", Json::Int(0)),
                            ("cache_creation_input_tokens", Json::Int(0)),
                            ("cache_read_input_tokens", Json::Int(0)),
                            ("output_tokens", Json::Int(0)),
                        ]),
                    ),
                ]),
            ),
        ]);
        send_sse_event(sock, "message_start", &start_ev)?;
        Ok(Self {
            sock,
            active: ActiveBlock::None,
            block_index: -1,
        })
    }

    fn close_active(&mut self) -> io::Result<()> {
        if self.active == ActiveBlock::None {
            return Ok(());
        }
        if self.active == ActiveBlock::Thinking {
            // Emit lightweight non-empty thinking signature for strict Anthropic SDK round-trip compatibility
            let sig = gen_id("qwen4sig_");
            send_sse_event(
                self.sock,
                "content_block_delta",
                &Json::obj(vec![
                    ("type", Json::s("content_block_delta")),
                    ("index", Json::Int(self.block_index)),
                    (
                        "delta",
                        Json::obj(vec![
                            ("type", Json::s("signature_delta")),
                            ("signature", Json::s(sig)),
                        ]),
                    ),
                ]),
            )?;
        }
        send_sse_event(
            self.sock,
            "content_block_stop",
            &Json::obj(vec![
                ("type", Json::s("content_block_stop")),
                ("index", Json::Int(self.block_index)),
            ]),
        )?;
        self.active = ActiveBlock::None;
        Ok(())
    }

    pub fn emit_reasoning(&mut self, delta: &str) -> io::Result<()> {
        if self.active != ActiveBlock::Thinking {
            self.close_active()?;
            self.block_index += 1;
            self.active = ActiveBlock::Thinking;
            send_sse_event(
                self.sock,
                "content_block_start",
                &Json::obj(vec![
                    ("type", Json::s("content_block_start")),
                    ("index", Json::Int(self.block_index)),
                    (
                        "content_block",
                        Json::obj(vec![
                            ("type", Json::s("thinking")),
                            ("thinking", Json::s("")),
                        ]),
                    ),
                ]),
            )?;
        }
        send_sse_event(
            self.sock,
            "content_block_delta",
            &Json::obj(vec![
                ("type", Json::s("content_block_delta")),
                ("index", Json::Int(self.block_index)),
                (
                    "delta",
                    Json::obj(vec![
                        ("type", Json::s("thinking_delta")),
                        ("thinking", Json::s(delta)),
                    ]),
                ),
            ]),
        )
    }

    pub fn emit_text(&mut self, delta: &str) -> io::Result<()> {
        if self.active != ActiveBlock::Text {
            self.close_active()?;
            self.block_index += 1;
            self.active = ActiveBlock::Text;
            send_sse_event(
                self.sock,
                "content_block_start",
                &Json::obj(vec![
                    ("type", Json::s("content_block_start")),
                    ("index", Json::Int(self.block_index)),
                    (
                        "content_block",
                        Json::obj(vec![("type", Json::s("text")), ("text", Json::s(""))]),
                    ),
                ]),
            )?;
        }
        send_sse_event(
            self.sock,
            "content_block_delta",
            &Json::obj(vec![
                ("type", Json::s("content_block_delta")),
                ("index", Json::Int(self.block_index)),
                (
                    "delta",
                    Json::obj(vec![("type", Json::s("text_delta")), ("text", Json::s(delta))]),
                ),
            ]),
        )
    }

    pub fn emit_tool_call(&mut self, tc: &CanonicalToolCall) -> io::Result<()> {
        self.close_active()?;
        self.block_index += 1;
        let idx = self.block_index;
        send_sse_event(
            self.sock,
            "content_block_start",
            &Json::obj(vec![
                ("type", Json::s("content_block_start")),
                ("index", Json::Int(idx)),
                (
                    "content_block",
                    Json::obj(vec![
                        ("type", Json::s("tool_use")),
                        ("id", Json::s(&tc.id)),
                        ("name", Json::s(&tc.name)),
                        ("input", Json::Object(vec![])),
                    ]),
                ),
            ]),
        )?;
        send_sse_event(
            self.sock,
            "content_block_delta",
            &Json::obj(vec![
                ("type", Json::s("content_block_delta")),
                ("index", Json::Int(idx)),
                (
                    "delta",
                    Json::obj(vec![
                        ("type", Json::s("input_json_delta")),
                        ("partial_json", Json::s(&tc.arguments_json)),
                    ]),
                ),
            ]),
        )?;
        send_sse_event(
            self.sock,
            "content_block_stop",
            &Json::obj(vec![
                ("type", Json::s("content_block_stop")),
                ("index", Json::Int(idx)),
            ]),
        )
    }

    pub fn finish(
        &mut self,
        reason: FinishReason,
        matched_stop: Option<&str>,
        timings: &UpstreamTimings,
        completion_tokens: u64,
    ) -> io::Result<()> {
        self.close_active()?;
        let stop_seq_json = matched_stop.map(Json::s).unwrap_or(Json::Null);
        send_sse_event(
            self.sock,
            "message_delta",
            &Json::obj(vec![
                ("type", Json::s("message_delta")),
                (
                    "delta",
                    Json::obj(vec![
                        ("stop_reason", Json::s(reason.anthropic_str())),
                        ("stop_sequence", stop_seq_json),
                    ]),
                ),
                ("usage", build_anthropic_usage(timings, completion_tokens)),
            ]),
        )?;
        send_sse_event(
            self.sock,
            "message_stop",
            &Json::obj(vec![("type", Json::s("message_stop"))]),
        )
    }
}

pub fn send_anthropic_non_stream(
    sock: &mut TcpStream,
    msg_id: &str,
    model: &str,
    reasoning: &str,
    content: &str,
    tool_calls: &[CanonicalToolCall],
    reason: FinishReason,
    matched_stop: Option<&str>,
    timings: &UpstreamTimings,
    completion_tokens: u64,
) -> io::Result<()> {
    let mut blocks: Vec<Json> = Vec::new();
    let r_trim = reasoning.trim();
    if !r_trim.is_empty() {
        blocks.push(Json::obj(vec![
            ("type", Json::s("thinking")),
            ("thinking", Json::s(r_trim)),
            ("signature", Json::s(gen_id("qwen4sig_"))),
        ]));
    }
    if !content.is_empty() || tool_calls.is_empty() {
        blocks.push(Json::obj(vec![("type", Json::s("text")), ("text", Json::s(content))]));
    }
    for tc in tool_calls {
        blocks.push(Json::obj(vec![
            ("type", Json::s("tool_use")),
            ("id", Json::s(&tc.id)),
            ("name", Json::s(&tc.name)),
            ("input", tc.arguments_obj.clone()),
        ]));
    }

    let stop_seq_json = matched_stop.map(Json::s).unwrap_or(Json::Null);
    let mut resp = Json::obj(vec![
        ("id", Json::s(msg_id)),
        ("type", Json::s("message")),
        ("role", Json::s("assistant")),
        ("model", Json::s(model)),
        ("content", Json::Array(blocks)),
        ("stop_reason", Json::s(reason.anthropic_str())),
        ("stop_sequence", stop_seq_json),
        ("usage", build_anthropic_usage(timings, completion_tokens)),
    ]);
    if let Some(raw_t) = &timings.raw {
        resp.insert("timings", raw_t.clone());
    }
    send_json(sock, 200, &resp)
}
