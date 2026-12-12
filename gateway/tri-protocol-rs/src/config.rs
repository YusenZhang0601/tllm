//! Zero-dependency TOML config parser and strongly typed GatewayConfig.

use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct GatewayConfig {
    // [server]
    pub host: String,
    pub port: u16,
    pub max_body_bytes: usize,
    pub upstream_timeout_secs: u64,

    // [upstream]
    pub upstream_base_url: String,
    pub api_key: String,

    // [model]
    pub model_id: String,
    pub model_aliases: Vec<String>,
    pub owned_by: String,
    pub context_length: usize,
    pub template: String,

    // [defaults]
    pub default_max_tokens: usize,
    pub default_temperature: f64,
    pub default_top_p: f64,
    pub default_top_k: i64,
    pub default_reasoning_effort: String,
    pub default_preserve_thinking: bool,
    pub default_cache_prompt: bool,

    // [protocols]
    pub enable_openai_chat: bool,
    pub enable_openai_responses: bool,
    pub enable_anthropic_messages: bool,

    // [telemetry]
    pub log_requests: bool,
    pub response_store_cap: usize,
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 18089,
            max_body_bytes: 64 * 1024 * 1024,
            upstream_timeout_secs: 1800,
            upstream_base_url: "http://127.0.0.1:18088".into(),
            api_key: String::new(),
            model_id: "qwen4-35b-a3b".into(),
            model_aliases: vec!["Qwen4-35B-A3B".into(), "tony-qwen4-native".into()],
            owned_by: "tony-qwen4-native".into(),
            context_length: 524288,
            template: "qwen4".into(),
            default_max_tokens: 16384,
            default_temperature: 0.6,
            default_top_p: 0.95,
            default_top_k: 20,
            default_reasoning_effort: "high".into(),
            default_preserve_thinking: true,
            default_cache_prompt: true,
            enable_openai_chat: true,
            enable_openai_responses: true,
            enable_anthropic_messages: true,
            log_requests: true,
            response_store_cap: 64,
        }
    }
}

impl GatewayConfig {
    pub fn load_file(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read config '{}': {}", path.display(), e))?;
        Self::parse_toml(&text)
    }

    pub fn parse_toml(text: &str) -> Result<Self, String> {
        let mut cfg = Self::default();
        let mut section = String::new();

        for (lineno, raw_line) in text.lines().enumerate() {
            let line = strip_toml_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                section = line[1..line.len() - 1].trim().to_string();
                continue;
            }
            let eq = line
                .find('=')
                .ok_or_else(|| format!("Config line {}: expected 'key = value'", lineno + 1))?;
            let key = line[..eq].trim();
            let val = line[eq + 1..].trim();
            let full_key = if section.is_empty() {
                key.to_string()
            } else {
                format!("{}.{}", section, key)
            };

            match full_key.as_str() {
                "server.host" => cfg.host = parse_toml_str(val, lineno + 1)?,
                "server.port" => cfg.port = parse_toml_u64(val, lineno + 1)? as u16,
                "server.max_body_bytes" => cfg.max_body_bytes = parse_toml_u64(val, lineno + 1)? as usize,
                "server.upstream_timeout_secs" => cfg.upstream_timeout_secs = parse_toml_u64(val, lineno + 1)?,
                "upstream.base_url" => {
                    cfg.upstream_base_url = parse_toml_str(val, lineno + 1)?.trim_end_matches('/').to_string();
                }
                "upstream.api_key" => cfg.api_key = parse_toml_str(val, lineno + 1)?,
                "model.id" => cfg.model_id = parse_toml_str(val, lineno + 1)?,
                "model.aliases" => cfg.model_aliases = parse_toml_str_array(val, lineno + 1)?,
                "model.owned_by" => cfg.owned_by = parse_toml_str(val, lineno + 1)?,
                "model.context_length" => cfg.context_length = parse_toml_u64(val, lineno + 1)? as usize,
                "model.template" => cfg.template = parse_toml_str(val, lineno + 1)?,
                "defaults.max_tokens" => cfg.default_max_tokens = parse_toml_u64(val, lineno + 1)? as usize,
                "defaults.temperature" => cfg.default_temperature = parse_toml_f64(val, lineno + 1)?,
                "defaults.top_p" => cfg.default_top_p = parse_toml_f64(val, lineno + 1)?,
                "defaults.top_k" => cfg.default_top_k = parse_toml_i64(val, lineno + 1)?,
                "defaults.reasoning_effort" => cfg.default_reasoning_effort = parse_toml_str(val, lineno + 1)?,
                "defaults.preserve_thinking" => cfg.default_preserve_thinking = parse_toml_bool(val, lineno + 1)?,
                "defaults.cache_prompt" => cfg.default_cache_prompt = parse_toml_bool(val, lineno + 1)?,
                "protocols.openai_chat" => cfg.enable_openai_chat = parse_toml_bool(val, lineno + 1)?,
                "protocols.openai_responses" => cfg.enable_openai_responses = parse_toml_bool(val, lineno + 1)?,
                "protocols.anthropic_messages" => cfg.enable_anthropic_messages = parse_toml_bool(val, lineno + 1)?,
                "telemetry.log_requests" => cfg.log_requests = parse_toml_bool(val, lineno + 1)?,
                "telemetry.response_store_cap" => cfg.response_store_cap = parse_toml_u64(val, lineno + 1)? as usize,
                _ => {
                    return Err(format!("Config line {}: unknown key '{}'", lineno + 1, full_key));
                }
            }
        }

        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.port == 0 {
            return Err("server.port must be > 0".into());
        }
        if self.context_length < 256 {
            return Err("model.context_length must be >= 256".into());
        }
        if self.default_max_tokens == 0 {
            return Err("defaults.max_tokens must be > 0".into());
        }
        if !self.upstream_base_url.starts_with("http://") {
            return Err("upstream.base_url must start with http://".into());
        }
        if !matches!(self.template.as_str(), "qwen4") {
            return Err(format!("Unsupported model.template '{}'", self.template));
        }
        Ok(())
    }
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_dq = false;
    let mut in_sq = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if in_dq {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_dq = false;
            }
        } else if in_sq {
            if ch == '\'' {
                in_sq = false;
            }
        } else {
            match ch {
                '"' => in_dq = true,
                '\'' => in_sq = true,
                '#' => return &line[..idx],
                _ => {}
            }
        }
    }
    line
}

fn parse_toml_str(val: &str, line: usize) -> Result<String, String> {
    if val.len() >= 2 && val.starts_with('"') && val.ends_with('"') {
        let inner = &val[1..val.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some(other) => out.push(other),
                    None => return Err(format!("Config line {}: trailing backslash", line)),
                }
            } else {
                out.push(c);
            }
        }
        Ok(out)
    } else if val.len() >= 2 && val.starts_with('\'') && val.ends_with('\'') {
        Ok(val[1..val.len() - 1].to_string())
    } else {
        Err(format!("Config line {}: expected quoted string, got '{}'", line, val))
    }
}

fn parse_toml_str_array(val: &str, line: usize) -> Result<Vec<String>, String> {
    if !val.starts_with('[') || !val.ends_with(']') {
        return Err(format!("Config line {}: expected array [...]", line));
    }
    let inner = val[1..val.len() - 1].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let mut items = Vec::new();
    let mut cur = String::new();
    let mut in_q = false;
    let mut esc = false;
    for ch in inner.chars() {
        if in_q {
            cur.push(ch);
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_q = false;
            }
        } else if ch == '"' {
            in_q = true;
            cur.push(ch);
        } else if ch == ',' {
            let t = cur.trim();
            if !t.is_empty() {
                items.push(parse_toml_str(t, line)?);
            }
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    let t = cur.trim();
    if !t.is_empty() {
        items.push(parse_toml_str(t, line)?);
    }
    Ok(items)
}

fn parse_toml_bool(val: &str, line: usize) -> Result<bool, String> {
    match val {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(format!("Config line {}: expected bool, got '{}'", line, val)),
    }
}

fn parse_toml_u64(val: &str, line: usize) -> Result<u64, String> {
    val.replace('_', "")
        .parse::<u64>()
        .map_err(|_| format!("Config line {}: expected unsigned int, got '{}'", line, val))
}

fn parse_toml_i64(val: &str, line: usize) -> Result<i64, String> {
    val.replace('_', "")
        .parse::<i64>()
        .map_err(|_| format!("Config line {}: expected int, got '{}'", line, val))
}

fn parse_toml_f64(val: &str, line: usize) -> Result<f64, String> {
    val.replace('_', "")
        .parse::<f64>()
        .map_err(|_| format!("Config line {}: expected float, got '{}'", line, val))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_example_toml_succeeds() {
        let cfg = GatewayConfig::load_file(Path::new("gateway.example.toml")).unwrap();
        assert!(cfg.enable_openai_chat);
        assert!(cfg.enable_openai_responses);
        assert!(cfg.enable_anthropic_messages);
        assert!(cfg.default_max_tokens >= 16384);
    }

    #[test]
    fn broken_toml_syntax_is_rejected_cleanly() {
        let err = GatewayConfig::parse_toml("[defaults]\nmax_tokens = not_a_number\n").unwrap_err();
        assert!(err.contains("expected unsigned int"), "unexpected err: {}", err);
    }
}
