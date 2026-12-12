//! OpenAI Responses API protocol adapter (POST /v1/responses).

use crate::canonical::{
    fresh_seed, gen_id, normalize_effort, CanonicalMessage, CanonicalRequest, CanonicalToolCall,
    CanonicalToolDef, FinishReason, ProtocolKind, ResponseStore, UpstreamTimings,
};
use crate::config::GatewayConfig;
use crate::http::{send_json, send_sse_event, send_sse_headers};
use crate::json::{parse_json, Json};
use crate::proto_openai_chat::{parse_openai_tool_defs, render_content_json};
use std::io;
use std::net::TcpStream;

pub fn parse_responses_request(
    req: &Json,
    cfg: &GatewayConfig,
    store: &ResponseStore,
) -> Result<CanonicalRequest, String> {
    let mut messages: Vec<CanonicalMessage> = Vec::new();

    if let Some(prev_id) = req.get_str("previous_response_id") {
        if let Some(prev_msgs) = store.get(prev_id) {
            messages = prev_msgs;
        } else {
            return Err(format!("Unknown or expired previous_response_id '{}'", prev_id));
        }
    }

    if let Some(instr) = req.get_str("instructions") {
        if !instr.is_empty() {
            // Replace or prepend top-level system instruction
            if messages.first().map(|m| m.role == "system").unwrap_or(false) {
                messages[0].content = instr.to_string();
            } else {
                messages.insert(
                    0,
                    CanonicalMessage {
                        role: "system".into(),
                        content: instr.to_string(),
                        reasoning: None,
                        tool_calls: vec![],
                        tool_call_id: None,
                    },
                );
            }
        }
    }

    let input = req
        .get("input")
        .ok_or_else(|| "Missing 'input' field in /v1/responses request".to_string())?;
    match input {
        Json::Str(s) => {
            messages.push(CanonicalMessage {
                role: "user".into(),
                content: s.clone(),
                reasoning: None,
                tool_calls: vec![],
                tool_call_id: None,
            });
        }
        Json::Array(items) => {
            let mut pending_reasoning: Option<String> = None;
            for item in items {
                let itype = item.get_str("type").unwrap_or("message");
                match itype {
                    "reasoning" => {
                        let mut parts = Vec::new();
                        if let Some(summary) = item.get_array("summary") {
                            for s in summary {
                                if let Some(t) = s.get_str("text") {
                                    parts.push(t.to_string());
                                }
                            }
                        }
                        if parts.is_empty() {
                            if let Some(content) = item.get_array("content") {
                                for c in content {
                                    if let Some(t) = c.get_str("text") {
                                        parts.push(t.to_string());
                                    }
                                }
                            }
                        }
                        let joined = parts.join("\n");
                        if !joined.is_empty() {
                            pending_reasoning = Some(joined);
                        }
                    }
                    "function_call" => {
                        let call_id = item
                            .get_str("call_id")
                            .or_else(|| item.get_str("id"))
                            .unwrap_or("")
                            .to_string();
                        let name = item.get_str("name").unwrap_or("").to_string();
                        let raw_args = item.get("arguments");
                        let (args_obj, args_json) = match raw_args {
                            Some(Json::Str(s)) => {
                                let parsed = parse_json(s).unwrap_or_else(|_| Json::Object(vec![]));
                                (parsed, s.clone())
                            }
                            Some(Json::Object(_)) => {
                                (raw_args.unwrap().clone(), raw_args.unwrap().to_json_string())
                            }
                            _ => (Json::Object(vec![]), "{}".to_string()),
                        };
                        let tc = CanonicalToolCall {
                            id: call_id,
                            name,
                            arguments_json: args_json,
                            arguments_obj: args_obj,
                        };
                        if let Some(last) = messages.last_mut().filter(|m| m.role == "assistant") {
                            if last.reasoning.is_none() {
                                last.reasoning = pending_reasoning.take();
                            }
                            last.tool_calls.push(tc);
                        } else {
                            messages.push(CanonicalMessage {
                                role: "assistant".into(),
                                content: String::new(),
                                reasoning: pending_reasoning.take(),
                                tool_calls: vec![tc],
                                tool_call_id: None,
                            });
                        }
                    }
                    "function_call_output" => {
                        let call_id = item.get_str("call_id").map(ToString::to_string);
                        let output_str = render_content_json(item.get("output"));
                        messages.push(CanonicalMessage {
                            role: "tool".into(),
                            content: output_str,
                            reasoning: None,
                            tool_calls: vec![],
                            tool_call_id: call_id,
                        });
                    }
                    _ => {
                        let role = item.get_str("role").unwrap_or("user").to_string();
                        let content = render_content_json(item.get("content"));
                        let reasoning = if role == "assistant" {
                            pending_reasoning.take()
                        } else {
                            None
                        };
                        messages.push(CanonicalMessage {
                            role,
                            content,
                            reasoning,
                            tool_calls: vec![],
                            tool_call_id: None,
                        });
                    }
                }
            }
        }
        _ => return Err("'input' must be a string or an array of items".into()),
    }

    if messages.is_empty() {
        return Err("Resolved /v1/responses input produced zero messages".into());
    }

    let tools: Vec<CanonicalToolDef> = parse_openai_tool_defs(req.get_array("tools"));
    let raw_effort = req
        .get("reasoning")
        .and_then(|r| r.get_str("effort"))
        .or_else(|| req.get_str("reasoning_effort"));
    let enable_thinking = req.get_bool("enable_thinking");
    let effort = normalize_effort(raw_effort, enable_thinking, &cfg.default_reasoning_effort);
    let preserve_thinking = req
        .get_bool("preserve_thinking")
        .unwrap_or(cfg.default_preserve_thinking);

    let req_max = req
        .get_i64("max_output_tokens")
        .or_else(|| req.get_i64("max_tokens"));
    let (n_predict, clamp_n_predict) = match req_max {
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
    let store_response = req.get_bool("store").unwrap_or(true);
    let req_model = req
        .get_str("model")
        .filter(|s| !s.is_empty())
        .unwrap_or(&cfg.model_id)
        .to_string();

    Ok(CanonicalRequest {
        protocol: ProtocolKind::OpenAiResponses,
        req_model,
        messages,
        tools,
        effort,
        preserve_thinking,
        n_predict,
        clamp_n_predict,
        temperature,
        top_p,
        top_k,
        seed,
        cache_prompt,
        stream,
        include_usage: true,
        stop_sequences: vec![],
        store_response,
    })
}

fn build_responses_usage(timings: &UpstreamTimings, completion_tokens: u64, reasoning_chars: usize) -> Json {
    let input_tokens = timings.total_prompt_tokens();
    let output_tokens = if timings.predicted_n > 0 {
        timings.predicted_n
    } else {
        completion_tokens
    };
    let approx_reasoning = if reasoning_chars > 0 {
        ((reasoning_chars / 4).max(1) as u64).min(output_tokens)
    } else {
        0
    };
    Json::obj(vec![
        ("input_tokens", Json::Int(input_tokens as i64)),
        (
            "input_tokens_details",
            Json::obj(vec![("cached_tokens", Json::Int(timings.cache_n as i64))]),
        ),
        ("output_tokens", Json::Int(output_tokens as i64)),
        (
            "output_tokens_details",
            Json::obj(vec![("reasoning_tokens", Json::Int(approx_reasoning as i64))]),
        ),
        ("total_tokens", Json::Int((input_tokens + output_tokens) as i64)),
    ])
}

pub fn build_response_object(
    resp_id: &str,
    created: u64,
    model: &str,
    status: &str,
    reasoning_id: Option<&str>,
    reasoning_text: &str,
    msg_id: Option<&str>,
    output_text: &str,
    tool_calls: &[(String, CanonicalToolCall)],
    reason: Option<FinishReason>,
    timings: Option<&UpstreamTimings>,
    completion_tokens: u64,
) -> Json {
    let mut output_items: Vec<Json> = Vec::new();
    let r_trim = reasoning_text.trim();
    if !r_trim.is_empty() {
        let rid = reasoning_id
            .map(ToString::to_string)
            .unwrap_or_else(|| gen_id("rs_"));
        output_items.push(Json::obj(vec![
            ("id", Json::s(rid)),
            ("type", Json::s("reasoning")),
            ("status", Json::s("completed")),
            (
                "summary",
                Json::Array(vec![Json::obj(vec![
                    ("type", Json::s("summary_text")),
                    ("text", Json::s(r_trim)),
                ])]),
            ),
        ]));
    }
    if !output_text.is_empty() || (status != "in_progress" && tool_calls.is_empty()) {
        let mid = msg_id
            .map(ToString::to_string)
            .unwrap_or_else(|| gen_id("msg_"));
        output_items.push(Json::obj(vec![
            ("id", Json::s(mid)),
            ("type", Json::s("message")),
            ("status", Json::s(if status == "in_progress" { "in_progress" } else { "completed" })),
            ("role", Json::s("assistant")),
            (
                "content",
                Json::Array(vec![Json::obj(vec![
                    ("type", Json::s("output_text")),
                    ("text", Json::s(output_text)),
                    ("annotations", Json::Array(vec![])),
                ])]),
            ),
        ]));
    }
    for (fc_item_id, tc) in tool_calls {
        output_items.push(Json::obj(vec![
            ("id", Json::s(fc_item_id)),
            ("type", Json::s("function_call")),
            ("status", Json::s("completed")),
            ("call_id", Json::s(&tc.id)),
            ("name", Json::s(&tc.name)),
            ("arguments", Json::s(&tc.arguments_json)),
        ]));
    }

    let incomplete_details = if reason == Some(FinishReason::Length) {
        Json::obj(vec![("reason", Json::s("max_output_tokens"))])
    } else {
        Json::Null
    };

    let mut obj = Json::obj(vec![
        ("id", Json::s(resp_id)),
        ("object", Json::s("response")),
        ("created_at", Json::Int(created as i64)),
        ("status", Json::s(status)),
        ("error", Json::Null),
        ("incomplete_details", incomplete_details),
        ("model", Json::s(model)),
        ("output", Json::Array(output_items)),
        ("output_text", Json::s(output_text)),
    ]);
    if let Some(t) = timings {
        obj.insert("usage", build_responses_usage(t, completion_tokens, r_trim.len()));
        if let Some(raw_t) = &t.raw {
            obj.insert("timings", raw_t.clone());
        }
    } else {
        obj.insert("usage", Json::Null);
    }
    obj
}

pub struct ResponsesStreamWriter<'a> {
    sock: &'a mut TcpStream,
    resp_id: String,
    created: u64,
    model: String,
    seq: i64,
    next_output_index: i64,
    reasoning_open: bool,
    reasoning_item_id: Option<String>,
    reasoning_output_index: i64,
    reasoning_buf: String,
    msg_open: bool,
    msg_item_id: Option<String>,
    msg_output_index: i64,
    text_buf: String,
    emitted_tools: Vec<(String, CanonicalToolCall)>,
}

impl<'a> ResponsesStreamWriter<'a> {
    fn next_seq(&mut self) -> i64 {
        let s = self.seq;
        self.seq += 1;
        s
    }

    pub fn start(sock: &'a mut TcpStream, resp_id: String, created: u64, model: String) -> io::Result<Self> {
        send_sse_headers(sock)?;
        let mut w = Self {
            sock,
            resp_id,
            created,
            model,
            seq: 0,
            next_output_index: 0,
            reasoning_open: false,
            reasoning_item_id: None,
            reasoning_output_index: 0,
            reasoning_buf: String::new(),
            msg_open: false,
            msg_item_id: None,
            msg_output_index: 0,
            text_buf: String::new(),
            emitted_tools: Vec::new(),
        };
        let skel = build_response_object(
            &w.resp_id,
            w.created,
            &w.model,
            "in_progress",
            None,
            "",
            None,
            "",
            &[],
            None,
            None,
            0,
        );
        let s0 = w.next_seq();
        send_sse_event(
            w.sock,
            "response.created",
            &Json::obj(vec![
                ("type", Json::s("response.created")),
                ("sequence_number", Json::Int(s0)),
                ("response", skel.clone()),
            ]),
        )?;
        let s1 = w.next_seq();
        send_sse_event(
            w.sock,
            "response.in_progress",
            &Json::obj(vec![
                ("type", Json::s("response.in_progress")),
                ("sequence_number", Json::Int(s1)),
                ("response", skel),
            ]),
        )?;
        Ok(w)
    }

    fn close_reasoning(&mut self) -> io::Result<()> {
        if !self.reasoning_open {
            return Ok(());
        }
        self.reasoning_open = false;
        let rid = self.reasoning_item_id.clone().unwrap_or_default();
        let oidx = self.reasoning_output_index;
        let text = self.reasoning_buf.clone();

        let s0 = self.next_seq();
        send_sse_event(
            self.sock,
            "response.reasoning_summary_text.done",
            &Json::obj(vec![
                ("type", Json::s("response.reasoning_summary_text.done")),
                ("sequence_number", Json::Int(s0)),
                ("item_id", Json::s(&rid)),
                ("output_index", Json::Int(oidx)),
                ("summary_index", Json::Int(0)),
                ("text", Json::s(&text)),
            ]),
        )?;
        let part = Json::obj(vec![("type", Json::s("summary_text")), ("text", Json::s(&text))]);
        let s1 = self.next_seq();
        send_sse_event(
            self.sock,
            "response.reasoning_summary_part.done",
            &Json::obj(vec![
                ("type", Json::s("response.reasoning_summary_part.done")),
                ("sequence_number", Json::Int(s1)),
                ("item_id", Json::s(&rid)),
                ("output_index", Json::Int(oidx)),
                ("summary_index", Json::Int(0)),
                ("part", part.clone()),
            ]),
        )?;
        let s2 = self.next_seq();
        send_sse_event(
            self.sock,
            "response.output_item.done",
            &Json::obj(vec![
                ("type", Json::s("response.output_item.done")),
                ("sequence_number", Json::Int(s2)),
                ("output_index", Json::Int(oidx)),
                (
                    "item",
                    Json::obj(vec![
                        ("id", Json::s(&rid)),
                        ("type", Json::s("reasoning")),
                        ("status", Json::s("completed")),
                        ("summary", Json::Array(vec![part])),
                    ]),
                ),
            ]),
        )
    }

    fn close_message(&mut self) -> io::Result<()> {
        if !self.msg_open {
            return Ok(());
        }
        self.msg_open = false;
        let mid = self.msg_item_id.clone().unwrap_or_default();
        let oidx = self.msg_output_index;
        let text = self.text_buf.clone();

        let s0 = self.next_seq();
        send_sse_event(
            self.sock,
            "response.output_text.done",
            &Json::obj(vec![
                ("type", Json::s("response.output_text.done")),
                ("sequence_number", Json::Int(s0)),
                ("item_id", Json::s(&mid)),
                ("output_index", Json::Int(oidx)),
                ("content_index", Json::Int(0)),
                ("text", Json::s(&text)),
            ]),
        )?;
        let part = Json::obj(vec![
            ("type", Json::s("output_text")),
            ("text", Json::s(&text)),
            ("annotations", Json::Array(vec![])),
        ]);
        let s1 = self.next_seq();
        send_sse_event(
            self.sock,
            "response.content_part.done",
            &Json::obj(vec![
                ("type", Json::s("response.content_part.done")),
                ("sequence_number", Json::Int(s1)),
                ("item_id", Json::s(&mid)),
                ("output_index", Json::Int(oidx)),
                ("content_index", Json::Int(0)),
                ("part", part.clone()),
            ]),
        )?;
        let s2 = self.next_seq();
        send_sse_event(
            self.sock,
            "response.output_item.done",
            &Json::obj(vec![
                ("type", Json::s("response.output_item.done")),
                ("sequence_number", Json::Int(s2)),
                ("output_index", Json::Int(oidx)),
                (
                    "item",
                    Json::obj(vec![
                        ("id", Json::s(&mid)),
                        ("type", Json::s("message")),
                        ("status", Json::s("completed")),
                        ("role", Json::s("assistant")),
                        ("content", Json::Array(vec![part])),
                    ]),
                ),
            ]),
        )
    }

    pub fn emit_reasoning(&mut self, delta: &str) -> io::Result<()> {
        if !self.reasoning_open {
            let rid = gen_id("rs_");
            let oidx = self.next_output_index;
            self.next_output_index += 1;
            self.reasoning_item_id = Some(rid.clone());
            self.reasoning_output_index = oidx;
            self.reasoning_open = true;

            let s0 = self.next_seq();
            send_sse_event(
                self.sock,
                "response.output_item.added",
                &Json::obj(vec![
                    ("type", Json::s("response.output_item.added")),
                    ("sequence_number", Json::Int(s0)),
                    ("output_index", Json::Int(oidx)),
                    (
                        "item",
                        Json::obj(vec![
                            ("id", Json::s(&rid)),
                            ("type", Json::s("reasoning")),
                            ("status", Json::s("in_progress")),
                            ("summary", Json::Array(vec![])),
                        ]),
                    ),
                ]),
            )?;
            let s1 = self.next_seq();
            send_sse_event(
                self.sock,
                "response.reasoning_summary_part.added",
                &Json::obj(vec![
                    ("type", Json::s("response.reasoning_summary_part.added")),
                    ("sequence_number", Json::Int(s1)),
                    ("item_id", Json::s(&rid)),
                    ("output_index", Json::Int(oidx)),
                    ("summary_index", Json::Int(0)),
                    (
                        "part",
                        Json::obj(vec![("type", Json::s("summary_text")), ("text", Json::s(""))]),
                    ),
                ]),
            )?;
        }
        self.reasoning_buf.push_str(delta);
        let rid = self.reasoning_item_id.clone().unwrap_or_default();
        let s = self.next_seq();
        send_sse_event(
            self.sock,
            "response.reasoning_summary_text.delta",
            &Json::obj(vec![
                ("type", Json::s("response.reasoning_summary_text.delta")),
                ("sequence_number", Json::Int(s)),
                ("item_id", Json::s(&rid)),
                ("output_index", Json::Int(self.reasoning_output_index)),
                ("summary_index", Json::Int(0)),
                ("delta", Json::s(delta)),
            ]),
        )
    }

    pub fn emit_text(&mut self, delta: &str) -> io::Result<()> {
        self.close_reasoning()?;
        if !self.msg_open {
            let mid = gen_id("msg_");
            let oidx = self.next_output_index;
            self.next_output_index += 1;
            self.msg_item_id = Some(mid.clone());
            self.msg_output_index = oidx;
            self.msg_open = true;

            let s0 = self.next_seq();
            send_sse_event(
                self.sock,
                "response.output_item.added",
                &Json::obj(vec![
                    ("type", Json::s("response.output_item.added")),
                    ("sequence_number", Json::Int(s0)),
                    ("output_index", Json::Int(oidx)),
                    (
                        "item",
                        Json::obj(vec![
                            ("id", Json::s(&mid)),
                            ("type", Json::s("message")),
                            ("status", Json::s("in_progress")),
                            ("role", Json::s("assistant")),
                            ("content", Json::Array(vec![])),
                        ]),
                    ),
                ]),
            )?;
            let s1 = self.next_seq();
            send_sse_event(
                self.sock,
                "response.content_part.added",
                &Json::obj(vec![
                    ("type", Json::s("response.content_part.added")),
                    ("sequence_number", Json::Int(s1)),
                    ("item_id", Json::s(&mid)),
                    ("output_index", Json::Int(oidx)),
                    ("content_index", Json::Int(0)),
                    (
                        "part",
                        Json::obj(vec![
                            ("type", Json::s("output_text")),
                            ("text", Json::s("")),
                            ("annotations", Json::Array(vec![])),
                        ]),
                    ),
                ]),
            )?;
        }
        self.text_buf.push_str(delta);
        let mid = self.msg_item_id.clone().unwrap_or_default();
        let s = self.next_seq();
        send_sse_event(
            self.sock,
            "response.output_text.delta",
            &Json::obj(vec![
                ("type", Json::s("response.output_text.delta")),
                ("sequence_number", Json::Int(s)),
                ("item_id", Json::s(&mid)),
                ("output_index", Json::Int(self.msg_output_index)),
                ("content_index", Json::Int(0)),
                ("delta", Json::s(delta)),
            ]),
        )
    }

    pub fn emit_tool_call(&mut self, tc: &CanonicalToolCall) -> io::Result<()> {
        self.close_reasoning()?;
        self.close_message()?;
        let fc_id = gen_id("fc_");
        let oidx = self.next_output_index;
        self.next_output_index += 1;

        let s0 = self.next_seq();
        send_sse_event(
            self.sock,
            "response.output_item.added",
            &Json::obj(vec![
                ("type", Json::s("response.output_item.added")),
                ("sequence_number", Json::Int(s0)),
                ("output_index", Json::Int(oidx)),
                (
                    "item",
                    Json::obj(vec![
                        ("id", Json::s(&fc_id)),
                        ("type", Json::s("function_call")),
                        ("status", Json::s("in_progress")),
                        ("call_id", Json::s(&tc.id)),
                        ("name", Json::s(&tc.name)),
                        ("arguments", Json::s("")),
                    ]),
                ),
            ]),
        )?;
        let s1 = self.next_seq();
        send_sse_event(
            self.sock,
            "response.function_call_arguments.delta",
            &Json::obj(vec![
                ("type", Json::s("response.function_call_arguments.delta")),
                ("sequence_number", Json::Int(s1)),
                ("item_id", Json::s(&fc_id)),
                ("output_index", Json::Int(oidx)),
                ("delta", Json::s(&tc.arguments_json)),
            ]),
        )?;
        let s2 = self.next_seq();
        send_sse_event(
            self.sock,
            "response.function_call_arguments.done",
            &Json::obj(vec![
                ("type", Json::s("response.function_call_arguments.done")),
                ("sequence_number", Json::Int(s2)),
                ("item_id", Json::s(&fc_id)),
                ("output_index", Json::Int(oidx)),
                ("arguments", Json::s(&tc.arguments_json)),
            ]),
        )?;
        let s3 = self.next_seq();
        send_sse_event(
            self.sock,
            "response.output_item.done",
            &Json::obj(vec![
                ("type", Json::s("response.output_item.done")),
                ("sequence_number", Json::Int(s3)),
                ("output_index", Json::Int(oidx)),
                (
                    "item",
                    Json::obj(vec![
                        ("id", Json::s(&fc_id)),
                        ("type", Json::s("function_call")),
                        ("status", Json::s("completed")),
                        ("call_id", Json::s(&tc.id)),
                        ("name", Json::s(&tc.name)),
                        ("arguments", Json::s(&tc.arguments_json)),
                    ]),
                ),
            ]),
        )?;
        self.emitted_tools.push((fc_id, tc.clone()));
        Ok(())
    }

    pub fn finish(
        &mut self,
        reason: FinishReason,
        timings: &UpstreamTimings,
        completion_tokens: u64,
    ) -> io::Result<()> {
        self.close_reasoning()?;
        self.close_message()?;
        let (status, ev_name) = if reason == FinishReason::Length {
            ("incomplete", "response.incomplete")
        } else {
            ("completed", "response.completed")
        };
        let full = build_response_object(
            &self.resp_id,
            self.created,
            &self.model,
            status,
            self.reasoning_item_id.as_deref(),
            &self.reasoning_buf,
            self.msg_item_id.as_deref(),
            &self.text_buf,
            &self.emitted_tools,
            Some(reason),
            Some(timings),
            completion_tokens,
        );
        let s = self.next_seq();
        send_sse_event(
            self.sock,
            ev_name,
            &Json::obj(vec![
                ("type", Json::s(ev_name)),
                ("sequence_number", Json::Int(s)),
                ("response", full),
            ]),
        )
    }
}

pub fn send_responses_non_stream(
    sock: &mut TcpStream,
    resp_id: &str,
    created: u64,
    model: &str,
    reasoning: &str,
    content: &str,
    tool_calls: &[CanonicalToolCall],
    reason: FinishReason,
    timings: &UpstreamTimings,
    completion_tokens: u64,
) -> io::Result<()> {
    let status = if reason == FinishReason::Length {
        "incomplete"
    } else {
        "completed"
    };
    let fc_pairs: Vec<(String, CanonicalToolCall)> = tool_calls
        .iter()
        .map(|tc| (gen_id("fc_"), tc.clone()))
        .collect();
    let full = build_response_object(
        resp_id,
        created,
        model,
        status,
        None,
        reasoning,
        None,
        content,
        &fc_pairs,
        Some(reason),
        Some(timings),
        completion_tokens,
    );
    send_json(sock, 200, &full)
}
