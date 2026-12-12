//! qwen4-gateway: Zero-dependency, hot-reloadable tri-protocol Rust companion gateway for qwen4-native.
//!
//! Supported APIs:
//!   - OpenAI Chat Completions : POST /v1/chat/completions
//!   - OpenAI Responses API    : POST /v1/responses
//!   - Anthropic Messages API  : POST /v1/messages & POST /v1/messages/count_tokens
//!   - Models / Health / Admin : GET /v1/models, GET /health, GET /metrics, POST /admin/reload

mod canonical;
mod config;
mod http;
mod json;
mod proto_anthropic;
mod proto_openai_chat;
mod proto_openai_resp;
mod qwen4;

use canonical::{
    gen_id, unix_timestamp_secs, CanonicalMessage, CanonicalRequest, FinishReason, ProtocolKind,
    ResponseStore, UpstreamTimings,
};
use config::GatewayConfig;
use http::{
    read_http_request, read_upstream_full_body, send_json, send_response, upstream_request,
    HttpRequest,
};
use json::{parse_json, Json};
use proto_anthropic::{
    parse_anthropic_request, send_anthropic_error, send_anthropic_non_stream, AnthropicStreamWriter,
};
use proto_openai_chat::{parse_chat_request, send_chat_non_stream, ChatStreamWriter};
use proto_openai_resp::{
    parse_responses_request, send_responses_non_stream, ResponsesStreamWriter,
};
use qwen4::{
    build_qwen4_prompt_with_anchor, build_tool_param_schemas, Qwen4StreamParser, StreamEvent,
};

use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Cursor};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::{Duration, SystemTime};

const GATEWAY_VERSION: &str = "0.1.0";

struct AppState {
    config_path: Option<PathBuf>,
    cfg: RwLock<GatewayConfig>,
    config_reload_count: AtomicU64,
    response_store: ResponseStore,
    req_chat_total: AtomicU64,
    req_resp_total: AtomicU64,
    req_anth_total: AtomicU64,
}

impl AppState {
    fn snapshot_cfg(&self) -> GatewayConfig {
        self.cfg.read().unwrap().clone()
    }

    fn reload_config_from_disk(&self) -> Result<String, String> {
        let Some(path) = &self.config_path else {
            return Err("No config file path configured".into());
        };
        let new_cfg = GatewayConfig::load_file(path)?;
        let (old_host, old_port) = {
            let cur = self.cfg.read().unwrap();
            (cur.host.clone(), cur.port)
        };
        let bind_note = if new_cfg.host != old_host || new_cfg.port != old_port {
            format!(
                " (note: listener remains on {}:{}; restart required to change bind address)",
                old_host, old_port
            )
        } else {
            String::new()
        };
        let summary = format!(
            "reloaded '{}' OK: upstream={} model={} ctx={} default_max_tokens={} temp={} protocols=[chat={},resp={},anth={}]{}",
            path.display(),
            new_cfg.upstream_base_url,
            new_cfg.model_id,
            new_cfg.context_length,
            new_cfg.default_max_tokens,
            new_cfg.default_temperature,
            new_cfg.enable_openai_chat,
            new_cfg.enable_openai_responses,
            new_cfg.enable_anthropic_messages,
            bind_note
        );
        {
            let mut w = self.cfg.write().unwrap();
            *w = new_cfg;
        }
        self.config_reload_count.fetch_add(1, Ordering::Relaxed);
        Ok(summary)
    }
}

fn send_openai_error(sock: &mut TcpStream, code: u16, err_type: &str, err_code: Option<&str>, msg: &str) {
    let mut inner = Json::obj(vec![("message", Json::s(msg)), ("type", Json::s(err_type))]);
    if let Some(c) = err_code {
        inner.insert("code", Json::s(c));
    }
    let _ = send_json(sock, code, &Json::obj(vec![("error", inner)]));
}

fn check_auth(req: &HttpRequest, cfg: &GatewayConfig) -> bool {
    if cfg.api_key.is_empty() {
        return true;
    }
    if let Some(auth) = req.header("authorization") {
        if let Some(token) = auth.strip_prefix("Bearer ").or_else(|| auth.strip_prefix("bearer ")) {
            if token.trim() == cfg.api_key {
                return true;
            }
        }
    }
    if let Some(key) = req.header("x-api-key") {
        if key.trim() == cfg.api_key {
            return true;
        }
    }
    false
}

fn handle_health(sock: &mut TcpStream, state: &AppState, cfg: &GatewayConfig) {
    match upstream_request(&cfg.upstream_base_url, "GET", "/health", None, 5) {
        Ok(mut up) => {
            let body = read_upstream_full_body(&mut up, 1024 * 1024).unwrap_or_default();
            let text = String::from_utf8_lossy(&body);
            let mut obj = parse_json(&text).unwrap_or_else(|_| Json::obj(vec![("status", Json::s("ok"))]));
            obj.insert("gateway", Json::s("qwen4-gateway-rust"));
            obj.insert("gateway_version", Json::s(GATEWAY_VERSION));
            obj.insert("context_length", Json::Int(cfg.context_length as i64));
            obj.insert("default_max_tokens", Json::Int(cfg.default_max_tokens as i64));
            obj.insert("model_id", Json::s(&cfg.model_id));
            obj.insert(
                "config_reloads",
                Json::Int(state.config_reload_count.load(Ordering::Relaxed) as i64),
            );
            obj.insert(
                "protocols",
                Json::obj(vec![
                    ("openai_chat", Json::Bool(cfg.enable_openai_chat)),
                    ("openai_responses", Json::Bool(cfg.enable_openai_responses)),
                    ("anthropic_messages", Json::Bool(cfg.enable_anthropic_messages)),
                ]),
            );
            let _ = send_json(sock, up.status, &obj);
        }
        Err(e) => {
            let _ = send_json(
                sock,
                503,
                &Json::obj(vec![
                    ("status", Json::s("upstream_unavailable")),
                    ("gateway", Json::s("qwen4-gateway-rust")),
                    ("error", Json::s(e)),
                ]),
            );
        }
    }
}

fn handle_metrics(sock: &mut TcpStream, state: &AppState, cfg: &GatewayConfig) {
    let mut out = String::new();
    if let Ok(mut up) = upstream_request(&cfg.upstream_base_url, "GET", "/metrics", None, 5) {
        if let Ok(body) = read_upstream_full_body(&mut up, 4 * 1024 * 1024) {
            out.push_str(&String::from_utf8_lossy(&body));
            if !out.ends_with('\n') && !out.is_empty() {
                out.push('\n');
            }
        }
    }
    out.push_str("# TYPE qwen4_gateway_requests_total counter\n");
    out.push_str(&format!(
        "qwen4_gateway_requests_total{{protocol=\"openai_chat\"}} {}\n",
        state.req_chat_total.load(Ordering::Relaxed)
    ));
    out.push_str(&format!(
        "qwen4_gateway_requests_total{{protocol=\"openai_responses\"}} {}\n",
        state.req_resp_total.load(Ordering::Relaxed)
    ));
    out.push_str(&format!(
        "qwen4_gateway_requests_total{{protocol=\"anthropic_messages\"}} {}\n",
        state.req_anth_total.load(Ordering::Relaxed)
    ));
    out.push_str(&format!(
        "qwen4_gateway_config_reloads_total {}\n",
        state.config_reload_count.load(Ordering::Relaxed)
    ));
    let _ = send_response(sock, 200, "text/plain; version=0.0.4; charset=utf-8", out.as_bytes());
}

fn handle_models(sock: &mut TcpStream, cfg: &GatewayConfig) {
    let now = unix_timestamp_secs() as i64;
    let mut data = vec![Json::obj(vec![
        ("id", Json::s(&cfg.model_id)),
        ("object", Json::s("model")),
        ("created", Json::Int(now)),
        ("owned_by", Json::s(&cfg.owned_by)),
        ("context_length", Json::Int(cfg.context_length as i64)),
        ("max_model_len", Json::Int(cfg.context_length as i64)),
    ])];
    for alias in &cfg.model_aliases {
        if alias != &cfg.model_id && !alias.is_empty() {
            data.push(Json::obj(vec![
                ("id", Json::s(alias)),
                ("object", Json::s("model")),
                ("created", Json::Int(now)),
                ("owned_by", Json::s(&cfg.owned_by)),
                ("context_length", Json::Int(cfg.context_length as i64)),
                ("max_model_len", Json::Int(cfg.context_length as i64)),
            ]));
        }
    }
    let _ = send_json(
        sock,
        200,
        &Json::obj(vec![("object", Json::s("list")), ("data", Json::Array(data))]),
    );
}

fn handle_anthropic_count_tokens(sock: &mut TcpStream, req: &Json, cfg: &GatewayConfig) {
    let canonical = match parse_anthropic_request(req, cfg) {
        Ok(c) => c,
        Err(e) => {
            let _ = send_anthropic_error(sock, 400, "invalid_request_error", &e);
            return;
        }
    };
    let (prompt, _) = build_qwen4_prompt_with_anchor(
        &canonical.messages,
        &canonical.tools,
        &canonical.effort,
        canonical.preserve_thinking,
    );
    let tok_req = Json::obj(vec![
        ("content", Json::s(prompt)),
        ("parse_special", Json::Bool(true)),
    ])
    .to_json_string();
    match upstream_request(
        &cfg.upstream_base_url,
        "POST",
        "/tokenize",
        Some(tok_req.as_bytes()),
        30,
    ) {
        Ok(mut up) => {
            let body = read_upstream_full_body(&mut up, 16 * 1024 * 1024).unwrap_or_default();
            if up.status != 200 {
                let _ = send_anthropic_error(
                    sock,
                    up.status,
                    "api_error",
                    &String::from_utf8_lossy(&body),
                );
                return;
            }
            let count = parse_json(&String::from_utf8_lossy(&body))
                .ok()
                .and_then(|j| j.get_array("tokens").map(|a| a.len()))
                .unwrap_or(0);
            let _ = send_json(sock, 200, &Json::obj(vec![("input_tokens", Json::Int(count as i64))]));
        }
        Err(e) => {
            let _ = send_anthropic_error(sock, 502, "api_error", &e);
        }
    }
}

enum StreamSink<'a> {
    None,
    OpenAiChat(ChatStreamWriter<'a>),
    OpenAiResp(ResponsesStreamWriter<'a>),
    Anthropic(AnthropicStreamWriter<'a>),
}

fn execute_canonical_request(
    sock: &mut TcpStream,
    creq: CanonicalRequest,
    state: &AppState,
    cfg: &GatewayConfig,
) {
    match creq.protocol {
        ProtocolKind::OpenAiChat => state.req_chat_total.fetch_add(1, Ordering::Relaxed),
        ProtocolKind::OpenAiResponses => state.req_resp_total.fetch_add(1, Ordering::Relaxed),
        ProtocolKind::AnthropicMessages => state.req_anth_total.fetch_add(1, Ordering::Relaxed),
    };

    let (prompt, anchor) = build_qwen4_prompt_with_anchor(
        &creq.messages,
        &creq.tools,
        &creq.effort,
        creq.preserve_thinking,
    );
    let schemas = build_tool_param_schemas(&creq.tools);

    let mut up_payload = Json::obj(vec![
        ("prompt", Json::s(prompt)),
        ("n_predict", Json::Int(creq.n_predict as i64)),
        ("clamp_n_predict", Json::Bool(creq.clamp_n_predict)),
        ("temperature", Json::Float(creq.temperature)),
        ("top_p", Json::Float(creq.top_p)),
        ("top_k", Json::Int(creq.top_k)),
        ("seed", Json::Int(creq.seed as i64)),
        ("cache_prompt", Json::Bool(creq.cache_prompt)),
        ("stream", Json::Bool(true)),
    ]);
    if creq.cache_prompt && !anchor.is_empty() {
        up_payload.insert("cache_anchor_prefix", Json::s(anchor));
    }
    let up_bytes = up_payload.to_json_string().into_bytes();

    let mut up_resp = match upstream_request(
        &cfg.upstream_base_url,
        "POST",
        "/completion",
        Some(&up_bytes),
        cfg.upstream_timeout_secs,
    ) {
        Ok(r) => r,
        Err(e) => {
            if creq.protocol == ProtocolKind::AnthropicMessages {
                let _ = send_anthropic_error(sock, 502, "api_error", &e);
            } else {
                send_openai_error(sock, 502, "upstream_error", None, &e);
            }
            return;
        }
    };

    if up_resp.status != 200 {
        let raw_err = read_upstream_full_body(&mut up_resp, 1024 * 1024).unwrap_or_default();
        let err_text = String::from_utf8_lossy(&raw_err).to_string();
        if creq.protocol == ProtocolKind::AnthropicMessages {
            let msg = parse_json(&err_text)
                .ok()
                .and_then(|j| j.get("error").and_then(|e| e.get_str("message")).map(ToString::to_string))
                .unwrap_or(err_text);
            let etype = if up_resp.status == 400 {
                "invalid_request_error"
            } else {
                "api_error"
            };
            let _ = send_anthropic_error(sock, up_resp.status, etype, &msg);
        } else if let Ok(parsed) = parse_json(&err_text) {
            if parsed.get("error").map(|e| matches!(e, Json::Object(_))).unwrap_or(false) {
                let _ = send_json(sock, up_resp.status, &parsed);
            } else {
                send_openai_error(sock, up_resp.status, "upstream_error", None, &err_text);
            }
        } else {
            send_openai_error(sock, up_resp.status, "upstream_error", None, &err_text);
        }
        return;
    }

    let req_id = match creq.protocol {
        ProtocolKind::OpenAiChat => gen_id("chatcmpl-"),
        ProtocolKind::OpenAiResponses => gen_id("resp_"),
        ProtocolKind::AnthropicMessages => gen_id("msg_"),
    };
    let created = unix_timestamp_secs();

    let mut sink = if creq.stream {
        match creq.protocol {
            ProtocolKind::OpenAiChat => match ChatStreamWriter::start(
                sock,
                req_id.clone(),
                created,
                creq.req_model.clone(),
                creq.include_usage,
            ) {
                Ok(w) => StreamSink::OpenAiChat(w),
                Err(_) => return,
            },
            ProtocolKind::OpenAiResponses => {
                match ResponsesStreamWriter::start(sock, req_id.clone(), created, creq.req_model.clone()) {
                    Ok(w) => StreamSink::OpenAiResp(w),
                    Err(_) => return,
                }
            }
            ProtocolKind::AnthropicMessages => {
                match AnthropicStreamWriter::start(sock, &req_id, &creq.req_model) {
                    Ok(w) => StreamSink::Anthropic(w),
                    Err(_) => return,
                }
            }
        }
    } else {
        StreamSink::None
    };

    let mut parser = Qwen4StreamParser::new(creq.effort != "off", schemas);
    let mut timings = UpstreamTimings::default();
    let mut completion_tokens: u64 = 0;
    let mut reasoning_acc = String::new();
    let mut content_acc = String::new();
    let mut matched_stop: Option<String> = None;
    let mut client_disconnected = false;

    let mut line_buf = String::new();
    loop {
        line_buf.clear();
        let n = match up_resp.reader.read_line(&mut line_buf) {
            Ok(n) => n,
            Err(_) => break,
        };
        if n == 0 {
            break;
        }
        let line = line_buf.trim();
        if !line.starts_with("data:") {
            continue;
        }
        let payload = line[5..].trim();
        if payload.is_empty() || payload == "[DONE]" {
            break;
        }
        let Ok(ev) = parse_json(payload) else {
            continue;
        };
        if let Some(err_val) = ev.get("error") {
            if !err_val.is_null() {
                break;
            }
        }
        if ev.get_bool("stop") == Some(true) {
            if let Some(t) = ev.get("timings") {
                timings = UpstreamTimings::from_json(t);
            }
            break;
        }

        let tok_id = ev
            .get_array("tokens")
            .and_then(|a| a.first())
            .and_then(Json::as_i64);
        let piece = ev.get_str("content").unwrap_or("");
        if tok_id.is_some() {
            completion_tokens += 1;
        }

        for sev in parser.feed(tok_id, piece) {
            match sev {
                StreamEvent::Reasoning(r) => {
                    reasoning_acc.push_str(&r);
                    let res = match &mut sink {
                        StreamSink::None => Ok(()),
                        StreamSink::OpenAiChat(w) => w.emit_reasoning(&r),
                        StreamSink::OpenAiResp(w) => w.emit_reasoning(&r),
                        StreamSink::Anthropic(w) => w.emit_reasoning(&r),
                    };
                    if res.is_err() {
                        client_disconnected = true;
                        break;
                    }
                }
                StreamEvent::Text(t) => {
                    let prev_len = content_acc.len();
                    content_acc.push_str(&t);
                    let mut emit_owned: Option<String> = None;
                    if !creq.stop_sequences.is_empty() {
                        let mut earliest: Option<(usize, &str)> = None;
                        for sq in &creq.stop_sequences {
                            if let Some(pos) = content_acc.find(sq.as_str()) {
                                if earliest.map_or(true, |(ep, _)| pos < ep) {
                                    earliest = Some((pos, sq.as_str()));
                                }
                            }
                        }
                        if let Some((pos, sq)) = earliest {
                            matched_stop = Some(sq.to_string());
                            let cut = if pos > prev_len {
                                content_acc[prev_len..pos].to_string()
                            } else {
                                String::new()
                            };
                            content_acc.truncate(pos);
                            emit_owned = Some(cut);
                        }
                    }
                    let emit_slice = emit_owned.as_deref().unwrap_or(t.as_str());
                    if !emit_slice.is_empty() {
                        let res = match &mut sink {
                            StreamSink::None => Ok(()),
                            StreamSink::OpenAiChat(w) => w.emit_text(emit_slice),
                            StreamSink::OpenAiResp(w) => w.emit_text(emit_slice),
                            StreamSink::Anthropic(w) => w.emit_text(emit_slice),
                        };
                        if res.is_err() {
                            client_disconnected = true;
                            break;
                        }
                    }
                    if matched_stop.is_some() {
                        break;
                    }
                }
                StreamEvent::ToolCall(idx, tc) => {
                    let res = match &mut sink {
                        StreamSink::None => Ok(()),
                        StreamSink::OpenAiChat(w) => w.emit_tool_call(idx, &tc),
                        StreamSink::OpenAiResp(w) => w.emit_tool_call(&tc),
                        StreamSink::Anthropic(w) => w.emit_tool_call(&tc),
                    };
                    if res.is_err() {
                        client_disconnected = true;
                        break;
                    }
                }
            }
        }
        if client_disconnected || matched_stop.is_some() {
            break;
        }
    }

    // Drop upstream socket immediately on early stop or disconnect so engine abort_flag triggers right away!
    drop(up_resp);
    if client_disconnected {
        return;
    }

    if matched_stop.is_none() {
        for sev in parser.flush() {
            if let StreamEvent::ToolCall(idx, tc) = sev {
                let res = match &mut sink {
                    StreamSink::None => Ok(()),
                    StreamSink::OpenAiChat(w) => w.emit_tool_call(idx, &tc),
                    StreamSink::OpenAiResp(w) => w.emit_tool_call(&tc),
                    StreamSink::Anthropic(w) => w.emit_tool_call(&tc),
                };
                if res.is_err() {
                    return;
                }
            }
        }
    }

    let finish_reason = if !parser.tool_calls.is_empty() {
        FinishReason::ToolCalls
    } else if matched_stop.is_some() {
        FinishReason::StopSequence
    } else if completion_tokens as usize >= creq.n_predict {
        FinishReason::Length
    } else {
        FinishReason::Stop
    };

    // Persist transcript in bounded ring for OpenAI Responses `previous_response_id`
    if creq.protocol == ProtocolKind::OpenAiResponses && creq.store_response {
        let mut hist = creq.messages.clone();
        hist.push(CanonicalMessage {
            role: "assistant".into(),
            content: content_acc.clone(),
            reasoning: if reasoning_acc.trim().is_empty() {
                None
            } else {
                Some(reasoning_acc.trim().to_string())
            },
            tool_calls: parser.tool_calls.clone(),
            tool_call_id: None,
        });
        state.response_store.put(req_id.clone(), hist);
    }

    if cfg.log_requests {
        let tot_in = timings.total_prompt_tokens();
        let hit_pct = if tot_in > 0 {
            100.0 * (timings.cache_n as f64) / (tot_in as f64)
        } else {
            0.0
        };
        let acc_pct = if timings.draft_n > 0 {
            100.0 * (timings.draft_n_accepted as f64) / (timings.draft_n as f64)
        } else {
            0.0
        };
        let out_n = if timings.predicted_n > 0 {
            timings.predicted_n
        } else {
            completion_tokens
        };
        let short_id: String = req_id.chars().take(16).collect();
        eprintln!(
            "[qwen4-gw] [{}] {} in={} cached={}({:.1}%) new={} out={} pf={:.0}ms({:.0}t/s) dec={:.1}t/s mtp={:.0}%({}/{}) ttft={:.0}ms wall={:.0}ms",
            creq.protocol.tag(),
            short_id,
            tot_in,
            timings.cache_n,
            hit_pct,
            timings.prompt_n,
            out_n,
            timings.prefill_ms,
            timings.prompt_per_second,
            timings.predicted_per_second,
            acc_pct,
            timings.draft_n_accepted,
            timings.draft_n,
            timings.ttft_ms,
            timings.e2e_wall_ms
        );
    }

    match sink {
        StreamSink::OpenAiChat(mut w) => {
            let _ = w.finish(finish_reason, &timings, completion_tokens);
        }
        StreamSink::OpenAiResp(mut w) => {
            let _ = w.finish(finish_reason, &timings, completion_tokens);
        }
        StreamSink::Anthropic(mut w) => {
            let _ = w.finish(
                finish_reason,
                matched_stop.as_deref(),
                &timings,
                completion_tokens,
            );
        }
        StreamSink::None => match creq.protocol {
            ProtocolKind::OpenAiChat => {
                let _ = send_chat_non_stream(
                    sock,
                    &req_id,
                    created,
                    &creq.req_model,
                    &reasoning_acc,
                    &content_acc,
                    &parser.tool_calls,
                    finish_reason,
                    &timings,
                    completion_tokens,
                );
            }
            ProtocolKind::OpenAiResponses => {
                let _ = send_responses_non_stream(
                    sock,
                    &req_id,
                    created,
                    &creq.req_model,
                    &reasoning_acc,
                    &content_acc,
                    &parser.tool_calls,
                    finish_reason,
                    &timings,
                    completion_tokens,
                );
            }
            ProtocolKind::AnthropicMessages => {
                let _ = send_anthropic_non_stream(
                    sock,
                    &req_id,
                    &creq.req_model,
                    &reasoning_acc,
                    &content_acc,
                    &parser.tool_calls,
                    finish_reason,
                    matched_stop.as_deref(),
                    &timings,
                    completion_tokens,
                );
            }
        },
    }
}

fn handle_connection(mut sock: TcpStream, state: Arc<AppState>) {
    let _ = sock.set_nodelay(true);
    let _ = sock.set_read_timeout(Some(Duration::from_secs(60)));
    let cfg = state.snapshot_cfg();

    let req = {
        let Ok(cloned) = sock.try_clone() else {
            return;
        };
        let mut reader = BufReader::new(cloned);
        match read_http_request(&mut reader, cfg.max_body_bytes) {
            Ok(Some(r)) => r,
            Ok(None) => return,
            Err(e) => {
                let code = if e.contains("exceeds max_body_bytes") { 413 } else { 400 };
                send_openai_error(&mut sock, code, "invalid_request_error", None, &e);
                return;
            }
        }
    };

    if req.method == "OPTIONS" {
        let _ = send_response(&mut sock, 200, "text/plain", b"");
        return;
    }

    if req.method == "GET" && (req.path == "/health" || req.path == "/v1/health") {
        handle_health(&mut sock, &state, &cfg);
        return;
    }
    if req.method == "GET" && req.path == "/metrics" {
        handle_metrics(&mut sock, &state, &cfg);
        return;
    }

    if !check_auth(&req, &cfg) {
        if req.path.starts_with("/v1/messages") || req.path.starts_with("/messages") {
            let _ = send_anthropic_error(&mut sock, 401, "authentication_error", "Invalid API key");
        } else {
            send_openai_error(&mut sock, 401, "authentication_error", Some("invalid_api_key"), "Invalid API key");
        }
        return;
    }

    if req.method == "POST" && req.path == "/admin/reload" {
        match state.reload_config_from_disk() {
            Ok(msg) => {
                eprintln!("[qwen4-gw] [admin] {}", msg);
                let _ = send_json(
                    &mut sock,
                    200,
                    &Json::obj(vec![("status", Json::s("ok")), ("message", Json::s(msg))]),
                );
            }
            Err(e) => {
                eprintln!("[qwen4-gw] [admin] reload failed: {}", e);
                send_openai_error(&mut sock, 400, "config_error", None, &e);
            }
        }
        return;
    }

    if req.method == "GET" && (req.path == "/v1/models" || req.path == "/models") {
        handle_models(&mut sock, &cfg);
        return;
    }

    if req.method != "POST" {
        send_openai_error(&mut sock, 404, "invalid_request_error", None, &format!("Not found: {} {}", req.method, req.path));
        return;
    }

    let body_str = match std::str::from_utf8(&req.body) {
        Ok(s) => s,
        Err(e) => {
            send_openai_error(&mut sock, 400, "invalid_request_error", None, &format!("Invalid UTF-8: {}", e));
            return;
        }
    };
    let parsed_json = match parse_json(if body_str.trim().is_empty() { "{}" } else { body_str }) {
        Ok(j) if matches!(j, Json::Object(_)) => j,
        Ok(_) => {
            send_openai_error(&mut sock, 400, "invalid_request_error", None, "JSON body must be an object");
            return;
        }
        Err(e) => {
            if req.path.starts_with("/v1/messages") || req.path.starts_with("/messages") {
                let _ = send_anthropic_error(&mut sock, 400, "invalid_request_error", &format!("Invalid JSON: {}", e));
            } else {
                send_openai_error(&mut sock, 400, "invalid_request_error", None, &format!("Invalid JSON: {}", e));
            }
            return;
        }
    };

    match req.path.as_str() {
        "/v1/chat/completions" | "/chat/completions" if cfg.enable_openai_chat => {
            match parse_chat_request(&parsed_json, &cfg) {
                Ok(creq) => execute_canonical_request(&mut sock, creq, &state, &cfg),
                Err(e) => send_openai_error(&mut sock, 400, "invalid_request_error", None, &e),
            }
        }
        "/v1/responses" | "/responses" if cfg.enable_openai_responses => {
            match parse_responses_request(&parsed_json, &cfg, &state.response_store) {
                Ok(creq) => execute_canonical_request(&mut sock, creq, &state, &cfg),
                Err(e) => send_openai_error(&mut sock, 400, "invalid_request_error", None, &e),
            }
        }
        "/v1/messages" | "/messages" if cfg.enable_anthropic_messages => {
            match parse_anthropic_request(&parsed_json, &cfg) {
                Ok(creq) => execute_canonical_request(&mut sock, creq, &state, &cfg),
                Err(e) => {
                    let _ = send_anthropic_error(&mut sock, 400, "invalid_request_error", &e);
                }
            }
        }
        "/v1/messages/count_tokens" | "/messages/count_tokens" if cfg.enable_anthropic_messages => {
            handle_anthropic_count_tokens(&mut sock, &parsed_json, &cfg);
        }
        _ => {
            send_openai_error(
                &mut sock,
                404,
                "invalid_request_error",
                None,
                &format!("Not found: {}", req.path),
            );
        }
    }
}

fn spawn_config_watcher(state: Arc<AppState>, path: PathBuf) {
    let mut last_mtime: Option<SystemTime> = fs::metadata(&path).and_then(|m| m.modified()).ok();
    thread::spawn(move || loop {
        thread::sleep(Duration::from_secs(1));
        let cur_mtime = fs::metadata(&path).and_then(|m| m.modified()).ok();
        if cur_mtime.is_some() && cur_mtime != last_mtime {
            last_mtime = cur_mtime;
            match state.reload_config_from_disk() {
                Ok(msg) => eprintln!("[qwen4-gw] [hot-reload] {}", msg),
                Err(e) => eprintln!("[qwen4-gw] [hot-reload] IGNORED invalid config change (keeping active config): {}", e),
            }
        }
    });
}

fn run_selftest() -> Result<(), String> {
    // 1. JSON round-trip with Unicode & surrogate pairs
    let j = parse_json(r#"{"a":1,"b":2.5,"c":"hi\n\u4e2d\ud83d\ude80","d":[true,false,null]}"#)?;
    assert_eq!(j.get_i64("a"), Some(1));
    assert_eq!(j.get_str("c"), Some("hi\n中🚀"));
    assert_eq!(parse_json(&j.to_json_string())?, j);

    // 2. TOML config parser + validation
    let toml_sample = r#"
        [server]
        host = "127.0.0.1"
        port = 18089
        [upstream]
        base_url = "http://127.0.0.1:18088"
        [model]
        id = "qwen4-35b-a3b"
        aliases = ["Qwen4-35B-A3B", "tony-qwen4-native"]
        context_length = 524288
        [defaults]
        max_tokens = 16384
        temperature = 0.6
        [protocols]
        openai_chat = true
        openai_responses = true
        anthropic_messages = true
    "#;
    let cfg = GatewayConfig::parse_toml(toml_sample)?;
    assert_eq!(cfg.default_max_tokens, 16384);
    assert_eq!(cfg.model_aliases.len(), 2);

    // 3. HTTP chunked body parser
    let raw_http = b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n5\r\n{\"a\":\r\n2\r\n1}\r\n0\r\n\r\n";
    let mut cur = BufReader::new(Cursor::new(&raw_http[..]));
    let hreq = read_http_request(&mut cur, 1024)?.ok_or("Expected HTTP request")?;
    assert_eq!(std::str::from_utf8(&hreq.body).unwrap(), r#"{"a":1}"#);

    // 4. OpenAI Chat request + Qwen4 anchor + token-ID FSM
    let chat_json = parse_json(r#"{
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Check Tokyo weather for 3 days"},
            {"role": "assistant", "reasoning_content": "Need weather tool.", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\",\"days\":3,\"metric\":true}"}}
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "{\"temp\": 18}"}
        ],
        "tools": [{"type": "function", "function": {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "metric": {"type": "boolean"}}}
        }}]
    }"#)?;
    let creq = parse_chat_request(&chat_json, &cfg)?;
    assert_eq!(creq.n_predict, 16384);
    assert!(creq.clamp_n_predict);
    let (prompt, anchor) = build_qwen4_prompt_with_anchor(&creq.messages, &creq.tools, &creq.effort, creq.preserve_thinking);
    assert!(prompt.starts_with(&anchor));
    assert!(anchor.contains("Be helpful.<|im_end|>\n") && !anchor.contains("Check Tokyo weather"));
    assert!(prompt.ends_with("<|im_start|>assistant\n<think>"));

    let mut fsm = Qwen4StreamParser::new(true, build_tool_param_schemas(&creq.tools));
    let seq: &[(Option<i64>, &str)] = &[
        (Some(100), "Let me check."),
        (Some(qwen4::TOK_THINK_END), ""),
        (Some(101), "\n\n"),
        (Some(102), "Calling tool."),
        (Some(qwen4::TOK_TOOL_CALL_START), ""),
        (Some(103), "\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n</function>\n"),
        (Some(qwen4::TOK_TOOL_CALL_END), ""),
        (Some(qwen4::TOK_IM_END), ""),
    ];
    let (mut r_out, mut c_out) = (String::new(), String::new());
    for &(tid, pc) in seq {
        for ev in fsm.feed(tid, pc) {
            match ev {
                StreamEvent::Reasoning(s) => r_out.push_str(&s),
                StreamEvent::Text(s) => c_out.push_str(&s),
                StreamEvent::ToolCall(_, _) => {}
            }
        }
    }
    assert_eq!(r_out, "Let me check.");
    assert_eq!(c_out, "Calling tool.");
    assert_eq!(fsm.tool_calls.len(), 1);
    assert_eq!(fsm.tool_calls[0].arguments_obj.get_i64("days"), Some(3));
    assert_eq!(fsm.tool_calls[0].arguments_obj.get_bool("metric"), Some(true));

    // 5. OpenAI Responses API parser (instructions + input items + function_call_output + flat tools)
    let store = ResponseStore::new(8);
    let resp_json = parse_json(r#"{
        "model": "qwen4-35b-a3b",
        "instructions": "You are Codex.",
        "max_output_tokens": 32768,
        "reasoning": {"effort": "low"},
        "tools": [{"type": "function", "name": "run_cmd", "description": "Run shell", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}],
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "List files"}]},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Should run ls."}]},
            {"type": "function_call", "call_id": "call_1", "name": "run_cmd", "arguments": "{\"cmd\":\"ls\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "a.txt\nb.txt"}
        ]
    }"#)?;
    let rreq = parse_responses_request(&resp_json, &cfg, &store)?;
    assert_eq!(rreq.n_predict, 32768);
    assert!(!rreq.clamp_n_predict);
    assert_eq!(rreq.effort, "low");
    assert_eq!(rreq.messages.len(), 4);
    assert_eq!(rreq.messages[0].role, "system");
    assert_eq!(rreq.messages[2].tool_calls.len(), 1);
    assert_eq!(rreq.messages[3].role, "tool");

    // 6. Anthropic Messages API parser (system array + thinking + tool_use + tool_result + stop_sequences)
    let anth_json = parse_json(r#"{
        "model": "qwen4-35b-a3b",
        "max_tokens": 24576,
        "system": [{"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}}],
        "thinking": {"type": "enabled", "budget_tokens": 4096},
        "tools": [{"name": "read_file", "description": "Read file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}],
        "messages": [
            {"role": "user", "content": "Open main.rs"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Need to read main.rs", "signature": "sig1"},
                {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "main.rs"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "fn main() {}"},
                {"type": "text", "text": "Now explain it."}
            ]}
        ],
        "stop_sequences": ["END_MARKER"]
    }"#)?;
    let areq = parse_anthropic_request(&anth_json, &cfg)?;
    assert_eq!(areq.n_predict, 24576);
    assert!(!areq.clamp_n_predict);
    assert_eq!(areq.effort, "high");
    assert_eq!(areq.messages.len(), 5);
    assert_eq!(areq.messages[0].role, "system");
    assert_eq!(areq.messages[2].reasoning.as_deref(), Some("Need to read main.rs"));
    assert_eq!(areq.messages[3].role, "tool");
    assert_eq!(areq.messages[4].role, "user");
    assert_eq!(areq.stop_sequences, vec!["END_MARKER".to_string()]);

    println!("RUST_GATEWAY_SELFTEST PASS: JSON, TOML, chunked HTTP, Qwen4 FSM, OpenAI Chat, OpenAI Responses, and Anthropic Messages all verified.");
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut config_path: Option<PathBuf> = None;
    let mut check_only = false;
    let mut selftest = false;
    let mut host_override: Option<String> = None;
    let mut port_override: Option<u16> = None;
    let mut upstream_override: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--config" | "-c" if i + 1 < args.len() => {
                config_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--host" if i + 1 < args.len() => {
                host_override = Some(args[i + 1].clone());
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                port_override = args[i + 1].parse::<u16>().ok();
                i += 2;
            }
            "--upstream" if i + 1 < args.len() => {
                upstream_override = Some(args[i + 1].trim_end_matches('/').to_string());
                i += 2;
            }
            "--check-config" => {
                check_only = true;
                i += 1;
            }
            "--selftest" => {
                selftest = true;
                i += 1;
            }
            "--help" | "-h" => {
                println!(
                    "qwen4-gateway v{} — Zero-dependency tri-protocol Rust gateway\n\
                     Usage: qwen4-gateway [--config qwen4-gateway.toml] [--check-config] [--selftest] [--host H] [--port P] [--upstream URL]",
                    GATEWAY_VERSION
                );
                return;
            }
            other => {
                eprintln!("Unknown argument: {}", other);
                std::process::exit(2);
            }
        }
    }

    if selftest {
        if let Err(e) = run_selftest() {
            eprintln!("RUST_GATEWAY_SELFTEST FAIL: {}", e);
            std::process::exit(1);
        }
        return;
    }

    // Auto-discover qwen4-gateway.toml next to binary if --config omitted
    if config_path.is_none() {
        if let Ok(exe) = env::current_exe() {
            if let Some(dir) = exe.parent() {
                let candidate = dir.join("qwen4-gateway.toml");
                if candidate.exists() {
                    config_path = Some(candidate);
                }
            }
        }
        if config_path.is_none() && Path::new("qwen4-gateway.toml").exists() {
            config_path = Some(PathBuf::from("qwen4-gateway.toml"));
        }
    }

    let mut cfg = match &config_path {
        Some(p) => match GatewayConfig::load_file(p) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("[qwen4-gw] FATAL config error: {}", e);
                std::process::exit(1);
            }
        },
        None => GatewayConfig::default(),
    };
    if let Some(h) = host_override {
        cfg.host = h;
    }
    if let Some(p) = port_override {
        cfg.port = p;
    }
    if let Some(u) = upstream_override {
        cfg.upstream_base_url = u;
    }
    if let Err(e) = cfg.validate() {
        eprintln!("[qwen4-gw] FATAL invalid config: {}", e);
        std::process::exit(1);
    }

    if check_only {
        println!(
            "CONFIG OK: bind={}:{} upstream={} model={} ctx={} default_max_tokens={} protocols=[chat={},resp={},anth={}]",
            cfg.host,
            cfg.port,
            cfg.upstream_base_url,
            cfg.model_id,
            cfg.context_length,
            cfg.default_max_tokens,
            cfg.enable_openai_chat,
            cfg.enable_openai_responses,
            cfg.enable_anthropic_messages
        );
        return;
    }

    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = match TcpListener::bind(&bind_addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[qwen4-gw] FATAL bind {} failed: {}", bind_addr, e);
            std::process::exit(1);
        }
    };

    let store_cap = cfg.response_store_cap;
    let startup_banner = format!(
        "[qwen4-gw] Rust tri-protocol gateway v{} listening on http://{} -> upstream {} (model={}, ctx={}, default_max_tokens={}, config={}, hot_reload={})",
        GATEWAY_VERSION,
        bind_addr,
        cfg.upstream_base_url,
        cfg.model_id,
        cfg.context_length,
        cfg.default_max_tokens,
        config_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "<defaults>".into()),
        config_path.is_some()
    );
    eprintln!("{}", startup_banner);

    let state = Arc::new(AppState {
        config_path: config_path.clone(),
        cfg: RwLock::new(cfg),
        config_reload_count: AtomicU64::new(0),
        response_store: ResponseStore::new(store_cap),
        req_chat_total: AtomicU64::new(0),
        req_resp_total: AtomicU64::new(0),
        req_anth_total: AtomicU64::new(0),
    });

    if let Some(p) = config_path {
        spawn_config_watcher(Arc::clone(&state), p);
    }

    for incoming in listener.incoming() {
        match incoming {
            Ok(sock) => {
                let st = Arc::clone(&state);
                thread::spawn(move || handle_connection(sock, st));
            }
            Err(e) => {
                eprintln!("[qwen4-gw] accept error: {}", e);
            }
        }
    }
}
