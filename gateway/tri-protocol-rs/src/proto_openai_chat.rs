//! OpenAI Chat Completions protocol adapter (POST /v1/chat/completions).

use crate::canonical::{
    fresh_seed, normalize_effort, CanonicalMessage, CanonicalRequest, CanonicalToolCall,
    CanonicalToolDef, FinishReason, ProtocolKind, UpstreamTimings,
};
use crate::config::GatewayConfig;
use crate::http::{send_json, send_sse_data, send_sse_done, send_sse_headers};
use crate::json::{parse_json, Json};
use std::io;
use std::net::TcpStream;

pub fn render_content_json(val: Option<&Json>) -> String {
    let Some(v) = val else {
        return String::new();
    };
    match v {
        Json::Null => String::new(),
        Json::Str(s) => s.clone(),
        Json::Array(arr) => {
            let mut out = String::new();
            for item in arr {
                match item {
                    Json::Str(s) => out.push_str(s),
                    Json::Object(_) => match item.get_str("type") {
                        None | Some("text") | Some("input_text") | Some("output_text") => {
                            if let Some(t) = item.get_str("text") {
                                out.push_str(t);
                            }
                        }
                        Some("image") | Some("image_url") => {
                            out.push_str("<|vision_start|><|image_pad|><|vision_end|>");
                        }
                        Some("video") | Some("video_url") => {
                            out.push_str("<|vision_start|><|video_pad|><|vision_end|>");
                        }
                        Some("audio") | Some("audio_url") => {
                            out.push_str("<|audio_start|><|audio_pad|><|audio_end|>");
                        }
                        _ => out.push_str(&item.to_json_string()),
                    },
                    other => out.push_str(&other.to_json_string()),
                }
            }
            out
        }
        other => other.to_json_string(),
    }
}

pub fn render_reasoning_json(val: Option<&Json>) -> Option<String> {
    let v = val?;
    if v.is_null() {
        return None;
    }
    match v {
        Json::Str(s) => Some(s.clone()),
        Json::Array(arr) => {
            let mut out = String::new();
            for item in arr {
                match item {
                    Json::Str(s) => out.push_str(s),
                    Json::Object(_) => {
                        if let Some(t) = item.get_str("text") {
                            out.push_str(t);
                        } else if let Some(t) = item.get_str("thinking") {
                            out.push_str(t);
                        } else {
                            out.push_str(&item.to_json_string());
                        }
                    }
                    other => out.push_str(&other.to_json_string()),
                }
            }
            Some(out)
        }
        other => Some(other.to_json_string()),
    }
}

pub fn parse_openai_tool_defs(tools_json: Option<&[Json]>) -> Vec<CanonicalToolDef> {
    let mut out = Vec::new();
    let Some(arr) = tools_json else {
        return out;
    };
    for t in arr {
        if !matches!(t, Json::Object(_)) {
            continue;
        }
        let fn_obj = match t.get("function") {
            Some(f) if matches!(f, Json::Object(_)) => f,
            _ => t,
        };
        let Some(name) = fn_obj.get_str("name") else {
            continue;
        };
        let parameters = fn_obj
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| Json::obj(vec![("type", Json::s("object"))]));
        let openai_spec = if t.get_str("type") == Some("function") && t.get("function").is_some() {
            t.clone()
        } else {
            Json::obj(vec![("type", Json::s("function")), ("function", fn_obj.clone())])
        };
        out.push(CanonicalToolDef {
            name: name.to_string(),
            parameters,
            openai_spec,
        });
    }
    out
}

pub fn parse_chat_request(req: &Json, cfg: &GatewayConfig) -> Result<CanonicalRequest, String> {
    let raw_msgs = req
        .get_array("messages")
        .ok_or_else(|| "Missing messages[]".to_string())?;
    if raw_msgs.is_empty() {
        return Err("Empty messages[]".into());
    }

    let mut messages = Vec::with_capacity(raw_msgs.len());
    for m in raw_msgs {
        let role = m.get_str("role").unwrap_or("user").to_string();
        let content = render_content_json(m.get("content"));
        let reasoning = render_reasoning_json(m.get("reasoning_content"))
            .or_else(|| render_reasoning_json(m.get("reasoning")));
        let tool_call_id = m.get_str("tool_call_id").map(ToString::to_string);
        let mut tool_calls = Vec::new();
        if let Some(tcs) = m.get_array("tool_calls") {
            for tc in tcs {
                let fn_obj = tc.get("function").unwrap_or(tc);
                let name = fn_obj.get_str("name").unwrap_or("").to_string();
                let id = tc.get_str("id").unwrap_or("").to_string();
                let raw_args = fn_obj.get("arguments");
                let (args_obj, args_json) = match raw_args {
                    Some(Json::Object(_)) => (raw_args.unwrap().clone(), raw_args.unwrap().to_json_string()),
                    Some(Json::Str(s)) => {
                        let parsed = parse_json(s).unwrap_or_else(|_| Json::Object(vec![]));
                        (parsed, s.clone())
                    }
                    _ => (Json::Object(vec![]), "{}".to_string()),
                };
                tool_calls.push(CanonicalToolCall {
                    id,
                    name,
                    arguments_json: args_json,
                    arguments_obj: args_obj,
                });
            }
        }
        messages.push(CanonicalMessage {
            role,
            content,
            reasoning,
            tool_calls,
            tool_call_id,
        });
    }

    let tools = parse_openai_tool_defs(req.get_array("tools"));
    let chat_kw = req.get("chat_template_kwargs");
    let enable_thinking = req
        .get_bool("enable_thinking")
        .or_else(|| chat_kw.and_then(|kw| kw.get_bool("enable_thinking")));
    let raw_effort = req
        .get_str("reasoning_effort")
        .or_else(|| req.get("reasoning").and_then(|r| r.get_str("effort")));
    let effort = normalize_effort(raw_effort, enable_thinking, &cfg.default_reasoning_effort);
    let preserve_thinking = chat_kw
        .and_then(|kw| kw.get_bool("preserve_thinking"))
        .or_else(|| req.get_bool("preserve_thinking"))
        .unwrap_or(cfg.default_preserve_thinking);

    let req_max = req
        .get_i64("max_completion_tokens")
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
    let include_usage = req
        .get("stream_options")
        .and_then(|o| o.get_bool("include_usage"))
        .unwrap_or(false);
    let req_model = req
        .get_str("model")
        .filter(|s| !s.is_empty())
        .unwrap_or(&cfg.model_id)
        .to_string();

    let mut stop_sequences = Vec::new();
    if let Some(st) = req.get("stop") {
        match st {
            Json::Str(s) if !s.is_empty() => stop_sequences.push(s.clone()),
            Json::Array(arr) => {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        if !s.is_empty() {
                            stop_sequences.push(s.to_string());
                        }
                    }
                }
            }
            _ => {}
        }
    }

    Ok(CanonicalRequest {
        protocol: ProtocolKind::OpenAiChat,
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
        include_usage,
        stop_sequences,
        store_response: false,
    })
}

pub fn build_openai_usage(timings: &UpstreamTimings, completion_tokens: u64) -> Json {
    let prompt_tokens = timings.total_prompt_tokens();
    let out_toks = if timings.predicted_n > 0 {
        timings.predicted_n
    } else {
        completion_tokens
    };
    Json::obj(vec![
        ("prompt_tokens", Json::Int(prompt_tokens as i64)),
        ("completion_tokens", Json::Int(out_toks as i64)),
        ("total_tokens", Json::Int((prompt_tokens + out_toks) as i64)),
        (
            "prompt_tokens_details",
            Json::obj(vec![("cached_tokens", Json::Int(timings.cache_n as i64))]),
        ),
    ])
}

pub struct ChatStreamWriter<'a> {
    sock: &'a mut TcpStream,
    cmpl_id: String,
    created: u64,
    model: String,
    include_usage: bool,
}

impl<'a> ChatStreamWriter<'a> {
    pub fn start(
        sock: &'a mut TcpStream,
        cmpl_id: String,
        created: u64,
        model: String,
        include_usage: bool,
    ) -> io::Result<Self> {
        send_sse_headers(sock)?;
        let init = Json::obj(vec![
            ("id", Json::s(&cmpl_id)),
            ("object", Json::s("chat.completion.chunk")),
            ("created", Json::Int(created as i64)),
            ("model", Json::s(&model)),
            (
                "choices",
                Json::Array(vec![Json::obj(vec![
                    ("index", Json::Int(0)),
                    ("delta", Json::obj(vec![("role", Json::s("assistant"))])),
                    ("finish_reason", Json::Null),
                ])]),
            ),
        ]);
        send_sse_data(sock, &init)?;
        Ok(Self {
            sock,
            cmpl_id,
            created,
            model,
            include_usage,
        })
    }

    pub fn emit_reasoning(&mut self, delta: &str) -> io::Result<()> {
        let chunk = Json::obj(vec![
            ("id", Json::s(&self.cmpl_id)),
            ("object", Json::s("chat.completion.chunk")),
            ("created", Json::Int(self.created as i64)),
            ("model", Json::s(&self.model)),
            (
                "choices",
                Json::Array(vec![Json::obj(vec![
                    ("index", Json::Int(0)),
                    ("delta", Json::obj(vec![("reasoning_content", Json::s(delta))])),
                    ("finish_reason", Json::Null),
                ])]),
            ),
        ]);
        send_sse_data(self.sock, &chunk)
    }

    pub fn emit_text(&mut self, delta: &str) -> io::Result<()> {
        let chunk = Json::obj(vec![
            ("id", Json::s(&self.cmpl_id)),
            ("object", Json::s("chat.completion.chunk")),
            ("created", Json::Int(self.created as i64)),
            ("model", Json::s(&self.model)),
            (
                "choices",
                Json::Array(vec![Json::obj(vec![
                    ("index", Json::Int(0)),
                    ("delta", Json::obj(vec![("content", Json::s(delta))])),
                    ("finish_reason", Json::Null),
                ])]),
            ),
        ]);
        send_sse_data(self.sock, &chunk)
    }

    pub fn emit_tool_call(&mut self, tc_idx: usize, tc: &CanonicalToolCall) -> io::Result<()> {
        let tc_json = Json::obj(vec![
            ("index", Json::Int(tc_idx as i64)),
            ("id", Json::s(&tc.id)),
            ("type", Json::s("function")),
            (
                "function",
                Json::obj(vec![
                    ("name", Json::s(&tc.name)),
                    ("arguments", Json::s(&tc.arguments_json)),
                ]),
            ),
        ]);
        let chunk = Json::obj(vec![
            ("id", Json::s(&self.cmpl_id)),
            ("object", Json::s("chat.completion.chunk")),
            ("created", Json::Int(self.created as i64)),
            ("model", Json::s(&self.model)),
            (
                "choices",
                Json::Array(vec![Json::obj(vec![
                    ("index", Json::Int(0)),
                    ("delta", Json::obj(vec![("tool_calls", Json::Array(vec![tc_json]))])),
                    ("finish_reason", Json::Null),
                ])]),
            ),
        ]);
        send_sse_data(self.sock, &chunk)
    }

    pub fn finish(
        &mut self,
        reason: FinishReason,
        timings: &UpstreamTimings,
        completion_tokens: u64,
    ) -> io::Result<()> {
        let mut fin = Json::obj(vec![
            ("id", Json::s(&self.cmpl_id)),
            ("object", Json::s("chat.completion.chunk")),
            ("created", Json::Int(self.created as i64)),
            ("model", Json::s(&self.model)),
            (
                "choices",
                Json::Array(vec![Json::obj(vec![
                    ("index", Json::Int(0)),
                    ("delta", Json::Object(vec![])),
                    ("finish_reason", Json::s(reason.openai_chat_str())),
                ])]),
            ),
        ]);
        if let Some(raw_t) = &timings.raw {
            fin.insert("timings", raw_t.clone());
        }
        send_sse_data(self.sock, &fin)?;
        if self.include_usage {
            let uchunk = Json::obj(vec![
                ("id", Json::s(&self.cmpl_id)),
                ("object", Json::s("chat.completion.chunk")),
                ("created", Json::Int(self.created as i64)),
                ("model", Json::s(&self.model)),
                ("choices", Json::Array(vec![])),
                ("usage", build_openai_usage(timings, completion_tokens)),
            ]);
            send_sse_data(self.sock, &uchunk)?;
        }
        send_sse_done(self.sock)
    }
}

pub fn send_chat_non_stream(
    sock: &mut TcpStream,
    cmpl_id: &str,
    created: u64,
    model: &str,
    reasoning: &str,
    content: &str,
    tool_calls: &[CanonicalToolCall],
    reason: FinishReason,
    timings: &UpstreamTimings,
    completion_tokens: u64,
) -> io::Result<()> {
    let mut msg = Json::obj(vec![
        ("role", Json::s("assistant")),
        (
            "content",
            if !content.is_empty() || tool_calls.is_empty() {
                Json::s(content)
            } else {
                Json::Null
            },
        ),
    ]);
    let r_trim = reasoning.trim();
    if !r_trim.is_empty() {
        msg.insert("reasoning_content", Json::s(r_trim));
    }
    if !tool_calls.is_empty() {
        let tcs: Vec<Json> = tool_calls
            .iter()
            .map(|tc| {
                Json::obj(vec![
                    ("id", Json::s(&tc.id)),
                    ("type", Json::s("function")),
                    (
                        "function",
                        Json::obj(vec![
                            ("name", Json::s(&tc.name)),
                            ("arguments", Json::s(&tc.arguments_json)),
                        ]),
                    ),
                ])
            })
            .collect();
        msg.insert("tool_calls", Json::Array(tcs));
    }

    let mut resp = Json::obj(vec![
        ("id", Json::s(cmpl_id)),
        ("object", Json::s("chat.completion")),
        ("created", Json::Int(created as i64)),
        ("model", Json::s(model)),
        (
            "choices",
            Json::Array(vec![Json::obj(vec![
                ("index", Json::Int(0)),
                ("message", msg),
                ("finish_reason", Json::s(reason.openai_chat_str())),
            ])]),
        ),
        ("usage", build_openai_usage(timings, completion_tokens)),
    ]);
    if let Some(raw_t) = &timings.raw {
        resp.insert("timings", raw_t.clone());
    }
    send_json(sock, 200, &resp)
}
