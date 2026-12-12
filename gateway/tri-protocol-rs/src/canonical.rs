//! Unidirectional stateless canonical IR shared across OpenAI Chat, OpenAI Responses, and Anthropic Messages.

use crate::json::Json;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProtocolKind {
    OpenAiChat,
    OpenAiResponses,
    AnthropicMessages,
}

impl ProtocolKind {
    pub fn tag(self) -> &'static str {
        match self {
            ProtocolKind::OpenAiChat => "chat",
            ProtocolKind::OpenAiResponses => "resp",
            ProtocolKind::AnthropicMessages => "anth",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CanonicalToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
    pub arguments_obj: Json,
}

#[derive(Debug, Clone)]
pub struct CanonicalMessage {
    pub role: String, // "system" | "user" | "assistant" | "tool"
    pub content: String,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<CanonicalToolCall>,
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone)]
pub struct CanonicalToolDef {
    pub name: String,
    pub parameters: Json,
    /// Original OpenAI-shaped function tool JSON for Qwen4 `<tools>` rendering
    pub openai_spec: Json,
}

#[derive(Debug, Clone)]
pub struct CanonicalRequest {
    pub protocol: ProtocolKind,
    pub req_model: String,
    pub messages: Vec<CanonicalMessage>,
    pub tools: Vec<CanonicalToolDef>,
    pub effort: String, // "off" | "low" | "high" | "xhigh"
    pub preserve_thinking: bool,
    pub n_predict: usize,
    pub clamp_n_predict: bool,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: i64,
    pub seed: u64,
    pub cache_prompt: bool,
    pub stream: bool,
    pub include_usage: bool,
    pub stop_sequences: Vec<String>,
    pub store_response: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    StopSequence,
}

impl FinishReason {
    pub fn openai_chat_str(self) -> &'static str {
        match self {
            FinishReason::Stop | FinishReason::StopSequence => "stop",
            FinishReason::Length => "length",
            FinishReason::ToolCalls => "tool_calls",
        }
    }

    pub fn anthropic_str(self) -> &'static str {
        match self {
            FinishReason::Stop => "end_turn",
            FinishReason::Length => "max_tokens",
            FinishReason::ToolCalls => "tool_use",
            FinishReason::StopSequence => "stop_sequence",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct UpstreamTimings {
    pub raw: Option<Json>,
    pub prompt_n: u64,
    pub cache_n: u64,
    pub predicted_n: u64,
    pub draft_n: u64,
    pub draft_n_accepted: u64,
    pub prefill_ms: f64,
    pub prompt_per_second: f64,
    pub predicted_per_second: f64,
    pub ttft_ms: f64,
    pub e2e_wall_ms: f64,
}

impl UpstreamTimings {
    pub fn from_json(j: &Json) -> Self {
        Self {
            raw: Some(j.clone()),
            prompt_n: j.get_i64("prompt_n").unwrap_or(0).max(0) as u64,
            cache_n: j.get_i64("cache_n").unwrap_or(0).max(0) as u64,
            predicted_n: j.get_i64("predicted_n").unwrap_or(0).max(0) as u64,
            draft_n: j.get_i64("draft_n").unwrap_or(0).max(0) as u64,
            draft_n_accepted: j.get_i64("draft_n_accepted").unwrap_or(0).max(0) as u64,
            prefill_ms: j
                .get_f64("prefill_ms")
                .or_else(|| j.get_f64("prompt_ms"))
                .unwrap_or(0.0),
            prompt_per_second: j.get_f64("prompt_per_second").unwrap_or(0.0),
            predicted_per_second: j.get_f64("predicted_per_second").unwrap_or(0.0),
            ttft_ms: j.get_f64("ttft_ms").unwrap_or(0.0),
            e2e_wall_ms: j.get_f64("e2e_wall_ms").unwrap_or(0.0),
        }
    }

    pub fn total_prompt_tokens(&self) -> u64 {
        self.prompt_n + self.cache_n
    }
}

/// Bounded in-memory ring storing recent OpenAI Responses transcripts for `previous_response_id`.
pub struct ResponseStore {
    cap: usize,
    inner: Mutex<(VecDeque<String>, HashMap<String, Vec<CanonicalMessage>>)>,
}

impl ResponseStore {
    pub fn new(cap: usize) -> Self {
        Self {
            cap,
            inner: Mutex::new((VecDeque::new(), HashMap::new())),
        }
    }

    pub fn get(&self, id: &str) -> Option<Vec<CanonicalMessage>> {
        if self.cap == 0 {
            return None;
        }
        let guard = self.inner.lock().ok()?;
        guard.1.get(id).cloned()
    }

    pub fn put(&self, id: String, history: Vec<CanonicalMessage>) {
        if self.cap == 0 {
            return;
        }
        if let Ok(mut guard) = self.inner.lock() {
            if !guard.1.contains_key(&id) {
                while guard.0.len() >= self.cap {
                    if let Some(old) = guard.0.pop_front() {
                        guard.1.remove(&old);
                    }
                }
                guard.0.push_back(id.clone());
            }
            guard.1.insert(id, history);
        }
    }
}

static ID_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

pub fn fresh_entropy_u64() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x517cc1b727220a95);
    let seq = ID_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id() as u64;
    let addr = (&seq as *const u64) as u64;
    mix64(nanos ^ seq.wrapping_mul(0x9e3779b97f4a7c15) ^ (pid << 17) ^ addr)
}

pub fn fresh_seed() -> u64 {
    let v = fresh_entropy_u64() & 0x7FFF_FFFF;
    if v == 0 { 1 } else { v }
}

pub fn gen_id(prefix: &str) -> String {
    let a = fresh_entropy_u64();
    let b = fresh_entropy_u64();
    format!("{}{:012x}{:012x}", prefix, a & 0xFFFF_FFFF_FFFF, b & 0xFFFF_FFFF_FFFF)
}

pub fn normalize_effort(raw: Option<&str>, enable_thinking: Option<bool>, default_effort: &str) -> String {
    if enable_thinking == Some(false) {
        return "off".into();
    }
    let mapped = raw.and_then(|s| match s.trim().to_ascii_lowercase().as_str() {
        "xhigh" => Some("xhigh"),
        "high" | "medium" => Some("high"),
        "low" | "minimal" => Some("low"),
        "off" | "none" | "disabled" => Some("off"),
        _ => None,
    });
    if enable_thinking == Some(true) {
        return match mapped {
            Some("off") | None => "high".into(),
            Some(v) => v.into(),
        };
    }
    mapped.unwrap_or(default_effort).into()
}
