//! Minimal zero-dependency HTTP/1.1 server parser, SSE writer, and upstream client (pure Rust std).

use crate::json::Json;
use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

#[derive(Debug)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub headers: HashMap<String, String>,
    pub body: Vec<u8>,
}

impl HttpRequest {
    pub fn header(&self, key_lower: &str) -> Option<&str> {
        self.headers.get(key_lower).map(String::as_str)
    }
}

pub fn read_http_request<R: BufRead>(reader: &mut R, max_body_bytes: usize) -> Result<Option<HttpRequest>, String> {
    let mut req_line = String::new();
    let n = reader
        .read_line(&mut req_line)
        .map_err(|e| format!("Failed reading request line: {}", e))?;
    if n == 0 {
        return Ok(None);
    }
    let trimmed = req_line.trim_end_matches(|c| c == '\r' || c == '\n');
    if trimmed.is_empty() {
        return Ok(None);
    }
    let mut parts = trimmed.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| "Malformed HTTP request line".to_string())?
        .to_string();
    let raw_target = parts
        .next()
        .ok_or_else(|| "Missing HTTP target path".to_string())?;
    let path = raw_target.split('?').next().unwrap_or(raw_target).to_string();

    let mut headers = HashMap::new();
    let mut hdr_count = 0usize;
    loop {
        let mut line = String::new();
        let hn = reader
            .read_line(&mut line)
            .map_err(|e| format!("Failed reading header: {}", e))?;
        if hn == 0 {
            break;
        }
        let t = line.trim_end_matches(|c| c == '\r' || c == '\n');
        if t.is_empty() {
            break;
        }
        hdr_count += 1;
        if hdr_count > 256 {
            return Err("Too many HTTP headers".into());
        }
        if let Some(colon) = t.find(':') {
            let k = t[..colon].trim().to_ascii_lowercase();
            let v = t[colon + 1..].trim().to_string();
            headers.insert(k, v);
        }
    }

    let body = read_body_bytes(reader, &headers, max_body_bytes)?;
    Ok(Some(HttpRequest {
        method,
        path,
        headers,
        body,
    }))
}

pub fn read_body_bytes<R: BufRead>(
    reader: &mut R,
    headers: &HashMap<String, String>,
    max_body_bytes: usize,
) -> Result<Vec<u8>, String> {
    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);
    if is_chunked {
        let mut out = Vec::new();
        loop {
            let mut size_line = String::new();
            let n = reader
                .read_line(&mut size_line)
                .map_err(|e| format!("Failed reading chunk size: {}", e))?;
            if n == 0 {
                break;
            }
            let size_str = size_line.split(';').next().unwrap_or("").trim();
            if size_str.is_empty() {
                continue;
            }
            let chunk_size = usize::from_str_radix(size_str, 16)
                .map_err(|_| format!("Invalid chunk size '{}'", size_str))?;
            if chunk_size == 0 {
                // Consume trailer headers until blank line
                loop {
                    let mut tr = String::new();
                    let tn = reader.read_line(&mut tr).unwrap_or(0);
                    if tn == 0 || tr == "\r\n" || tr == "\n" {
                        break;
                    }
                }
                break;
            }
            if out.len() + chunk_size > max_body_bytes {
                return Err(format!("Request body exceeds max_body_bytes ({})", max_body_bytes));
            }
            let start = out.len();
            out.resize(start + chunk_size, 0);
            reader
                .read_exact(&mut out[start..start + chunk_size])
                .map_err(|e| format!("Truncated chunked body: {}", e))?;
            // Consume trailing CRLF after chunk payload
            let mut crlf = String::new();
            let _ = reader.read_line(&mut crlf);
        }
        return Ok(out);
    }

    let clen = headers
        .get("content-length")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    if clen > max_body_bytes {
        return Err(format!("Content-Length {} exceeds max_body_bytes ({})", clen, max_body_bytes));
    }
    let mut buf = vec![0u8; clen];
    if clen > 0 {
        reader
            .read_exact(&mut buf)
            .map_err(|e| format!("Truncated HTTP body: {}", e))?;
    }
    Ok(buf)
}

pub fn status_reason(code: u16) -> &'static str {
    match code {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

pub fn send_response(
    stream: &mut TcpStream,
    code: u16,
    content_type: &str,
    body: &[u8],
) -> io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 {} {}\r\n\
         Content-Type: {}\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Connection: close\r\n\r\n",
        code,
        status_reason(code),
        content_type,
        body.len()
    );
    stream.write_all(hdr.as_bytes())?;
    if !body.is_empty() {
        stream.write_all(body)?;
    }
    stream.flush()
}

pub fn send_json(stream: &mut TcpStream, code: u16, obj: &Json) -> io::Result<()> {
    let raw = obj.to_json_string();
    send_response(stream, code, "application/json; charset=utf-8", raw.as_bytes())
}

pub fn send_sse_headers(stream: &mut TcpStream) -> io::Result<()> {
    let hdr = "HTTP/1.1 200 OK\r\n\
               Content-Type: text/event-stream; charset=utf-8\r\n\
               Cache-Control: no-cache\r\n\
               X-Accel-Buffering: no\r\n\
               Access-Control-Allow-Origin: *\r\n\
               Connection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

pub fn send_sse_data(stream: &mut TcpStream, data: &Json) -> io::Result<()> {
    let mut frame = String::with_capacity(256);
    frame.push_str("data: ");
    data.write_to(&mut frame);
    frame.push_str("\n\n");
    stream.write_all(frame.as_bytes())?;
    stream.flush()
}

pub fn send_sse_event(stream: &mut TcpStream, event_name: &str, data: &Json) -> io::Result<()> {
    let mut frame = String::with_capacity(256);
    frame.push_str("event: ");
    frame.push_str(event_name);
    frame.push_str("\ndata: ");
    data.write_to(&mut frame);
    frame.push_str("\n\n");
    stream.write_all(frame.as_bytes())?;
    stream.flush()
}

pub fn send_sse_done(stream: &mut TcpStream) -> io::Result<()> {
    stream.write_all(b"data: [DONE]\n\n")?;
    stream.flush()
}

/// Parse `http://host:port` into `("host:port", "host:port", base_path)`.
pub fn parse_http_base(base_url: &str) -> Result<(String, String), String> {
    let rest = base_url
        .strip_prefix("http://")
        .ok_or_else(|| format!("Unsupported upstream URL (only http://): {}", base_url))?;
    let (host_port, base_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].trim_end_matches('/')),
        None => (rest, ""),
    };
    let addr = if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{}:80", host_port)
    };
    Ok((addr, base_path.to_string()))
}

pub struct UpstreamResponse {
    pub status: u16,
    pub headers: HashMap<String, String>,
    pub reader: BufReader<TcpStream>,
}

pub fn upstream_request(
    base_url: &str,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    timeout_secs: u64,
) -> Result<UpstreamResponse, String> {
    let (addr, base_path) = parse_http_base(base_url)?;
    let mut sock = TcpStream::connect(&addr)
        .map_err(|e| format!("Failed connecting to upstream {}: {}", addr, e))?;
    let _ = sock.set_nodelay(true);
    let dur = Duration::from_secs(timeout_secs.max(5));
    let _ = sock.set_read_timeout(Some(dur));
    let _ = sock.set_write_timeout(Some(Duration::from_secs(60)));

    let full_path = format!("{}{}", base_path, path);
    let payload = body.unwrap_or(&[]);
    let hdr = if body.is_some() {
        format!(
            "{} {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            method, full_path, addr, payload.len()
        )
    } else {
        format!(
            "{} {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            method, full_path, addr
        )
    };
    sock.write_all(hdr.as_bytes())
        .map_err(|e| format!("Upstream write header failed: {}", e))?;
    if !payload.is_empty() {
        sock.write_all(payload)
            .map_err(|e| format!("Upstream write body failed: {}", e))?;
    }
    sock.flush()
        .map_err(|e| format!("Upstream flush failed: {}", e))?;

    let mut reader = BufReader::new(sock);
    let mut status_line = String::new();
    let n = reader
        .read_line(&mut status_line)
        .map_err(|e| format!("Upstream read status failed: {}", e))?;
    if n == 0 {
        return Err("Upstream closed connection before response".into());
    }
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("Malformed upstream status line: {}", status_line.trim()))?;

    let mut headers = HashMap::new();
    loop {
        let mut line = String::new();
        let hn = reader
            .read_line(&mut line)
            .map_err(|e| format!("Upstream read header failed: {}", e))?;
        if hn == 0 {
            break;
        }
        let t = line.trim_end_matches(|c| c == '\r' || c == '\n');
        if t.is_empty() {
            break;
        }
        if let Some(colon) = t.find(':') {
            headers.insert(
                t[..colon].trim().to_ascii_lowercase(),
                t[colon + 1..].trim().to_string(),
            );
        }
    }

    Ok(UpstreamResponse {
        status,
        headers,
        reader,
    })
}

pub fn read_upstream_full_body(resp: &mut UpstreamResponse, max_bytes: usize) -> Result<Vec<u8>, String> {
    if resp.headers.contains_key("content-length")
        || resp
            .headers
            .get("transfer-encoding")
            .map(|v| v.to_ascii_lowercase().contains("chunked"))
            .unwrap_or(false)
    {
        return read_body_bytes(&mut resp.reader, &resp.headers, max_bytes);
    }
    let mut out = Vec::new();
    resp.reader
        .by_ref()
        .take(max_bytes as u64)
        .read_to_end(&mut out)
        .map_err(|e| format!("Upstream read_to_end failed: {}", e))?;
    Ok(out)
}
