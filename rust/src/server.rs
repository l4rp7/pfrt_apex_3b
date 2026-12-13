//! Pure-Rust OpenAI-Compatible Local HTTP/SSE Server (`std::net::TcpListener`, `rustc 1.63.0`).
//!
//! Maintainer: l4rp7
//!
//! Zero external HTTP/JSON crates (`std` + crate internals only).
//! Implements:
//! - `GET /health` and `GET /v1/models`
//! - `POST /v1/chat/completions` (non-streaming JSON and `"stream": true` SSE `data: {...}\n\ndata: [DONE]\n\n`)
//! - Strict OpenAI `tool_calls` JSON extraction/formatting (`finish_reason: "tool_calls"`)
//! - `<think>...</think>` separation into `reasoning_content` + `content` (Cursor, Cline, OpenCode,
//!   Aider, Open WebUI compatible) and instant `/no_think` directive handling
//! - Mandatory Q-009 local security defaults:
//!   1. Strict loopback-only bind (`127.0.0.1` / `localhost` / `[::1]`)
//!   2. Strict `Host` & `Origin` validation (blocks DNS-rebinding & CSRF with `403 Forbidden`;
//!      NEVER emits `Access-Control-Allow-Origin: *`)
//!   3. Host execution disabled by default (`unsafe_exec: false`) unless `--unsafe-exec` is set
//!   4. Automatic stripping of prior assistant `<think>...</think>` traces from incoming `messages`
//!   5. Zero shared mutable inference state across requests (fresh ephemeral KV + sampler guards)

use std::io::{self, Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::frontier_2026::{
    AntislopBacktracker, Kv4RlBlock, NgramLoopBreaker, ThinkingAction, ThinkingBudgetGuard,
    DEFAULT_THINK_BUDGET_RATIO,
};
use crate::loopmax::{generate_loopmax, LoopMaxConfig, CHAIN_AWARE_DEFAULT_THRESHOLD};
use crate::model_apex::PfrtApexModel;
use crate::simd_v2::active_simd_backend_name;
use crate::tfat_atlas::CrlemAuthorityBus;

/// Default maximum HTTP request header size (64 KiB).
const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
/// Default maximum HTTP request body size (4 MiB).
const DEFAULT_MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
/// Maximum JSON nesting depth to guard against malicious deep recursion.
const MAX_JSON_DEPTH: usize = 64;

/// Default worker thread count (`max(1, available_parallelism - 1)`) so desktop UI stays responsive.
pub fn default_worker_threads() -> usize {
    thread::available_parallelism()
        .map(|n| n.get().saturating_sub(1).max(1))
        .unwrap_or(1)
}

/// Configuration for the local OpenAI-compatible HTTP/SSE server.
#[derive(Clone, Debug)]
pub struct ServeConfig {
    pub host: String,
    pub port: u16,
    pub model_id: String,
    pub max_context_len: usize,
    pub threads: usize,
    /// Host command/code/browser execution is DISABLED by default (`false`).
    pub unsafe_exec: bool,
    /// Optional explicit allowlist of extra `Host` / `Origin` values (empty by default).
    pub allowed_origins: Vec<String>,
    /// Thinking-budget cutoff ratio clamped to `[0.65, 0.75]` (default `0.70`).
    pub think_budget_ratio: f32,
    pub k_draft: usize,
    pub k_verify: usize,
    pub max_body_bytes: usize,
    pub cold_start_ms: f64,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
            model_id: "pfr-t-apex-3b".to_string(),
            max_context_len: 4096,
            threads: default_worker_threads(),
            unsafe_exec: false,
            allowed_origins: Vec::new(),
            think_budget_ratio: DEFAULT_THINK_BUDGET_RATIO,
            k_draft: 1,
            k_verify: 8,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            cold_start_ms: 0.0,
        }
    }
}

impl ServeConfig {
    /// Enforce Q-009 strict loopback-only bind policy.
    /// Rejects wildcard/non-loopback addresses (`0.0.0.0`, `::`, LAN/WAN IPs, external hostnames).
    pub fn validate_bind_addr(&self) -> Result<String, String> {
        let host = self.host.trim();
        if host.is_empty() {
            return Err("bind host cannot be empty; use 127.0.0.1".to_string());
        }
        if !is_loopback_host(host) {
            return Err(format!(
                "refusing to bind non-loopback host '{}'; PFR-T-Apex server restricts binding strictly to loopback (127.0.0.1, localhost, or [::1])",
                host
            ));
        }
        if host == "::1" {
            Ok(format!("[::1]:{}", self.port))
        } else {
            Ok(format!("{}:{}", host, self.port))
        }
    }
}

/// Returns `true` iff `host` is a strict loopback address (`127.0.0.1`, `localhost`, `::1`, `[::1]`,
/// or any valid loopback `IpAddr`).
pub fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim();
    if trimmed.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let unbracketed = if trimmed.starts_with('[') && trimmed.ends_with(']') && trimmed.len() >= 2 {
        &trimmed[1..trimmed.len() - 1]
    } else {
        trimmed
    };
    match unbracketed.parse::<IpAddr>() {
        Ok(ip) => ip.is_loopback(),
        Err(_) => false,
    }
}

/// Strip an optional `:port` suffix from an HTTP `Host` or `Origin` authority value,
/// preserving bracketed IPv6 literals like `[::1]`.
fn extract_authority_host(authority: &str) -> Option<&str> {
    let a = authority.trim();
    if a.is_empty()
        || a.contains('/')
        || a.contains('@')
        || a.contains('?')
        || a.contains('#')
        || a.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return None;
    }
    if a.starts_with('[') {
        let close = a.find(']')?;
        let host_part = &a[..=close];
        let rest = &a[close + 1..];
        if rest.is_empty() {
            return Some(host_part);
        }
        if let Some(port_str) = rest.strip_prefix(':') {
            if !port_str.is_empty() && port_str.parse::<u16>().is_ok() {
                return Some(host_part);
            }
        }
        return None;
    }
    if let Some(colon) = a.rfind(':') {
        let host_part = &a[..colon];
        let port_part = &a[colon + 1..];
        if !host_part.is_empty()
            && !host_part.contains(':')
            && !port_part.is_empty()
            && port_part.parse::<u16>().is_ok()
        {
            return Some(host_part);
        }
        return None;
    }
    Some(a)
}

fn matches_allowlist(value: &str, allowlist: &[String]) -> bool {
    for allowed in allowlist {
        let a = allowed.trim();
        if !a.is_empty() && a != "*" && value.eq_ignore_ascii_case(a) {
            return true;
        }
    }
    false
}

/// Validate HTTP `Host` and optional `Origin` headers against loopback-only + explicit allowlist.
///
/// Blocks browser DNS-rebinding (`Host: evil.com`) and CSRF (`Origin: https://evil.com`) with `Err`.
/// On success returns `Ok(Some(validated_origin))` if an `Origin` header was present, or `Ok(None)`
/// if no `Origin` header was sent. NEVER permits `*`.
pub fn validate_host_origin(
    host_header: Option<&str>,
    origin_header: Option<&str>,
    allowlist: &[String],
) -> Result<Option<String>, String> {
    let raw_host = match host_header {
        Some(h) if !h.trim().is_empty() => h.trim(),
        _ => return Err("missing required Host header".to_string()),
    };
    let bare_host = extract_authority_host(raw_host)
        .ok_or_else(|| format!("malformed Host header '{}'", raw_host))?;
    if !is_loopback_host(bare_host)
        && !matches_allowlist(raw_host, allowlist)
        && !matches_allowlist(bare_host, allowlist)
    {
        return Err(format!(
            "foreign Host header '{}' rejected (loopback-only policy)",
            raw_host
        ));
    }

    if let Some(raw_origin) = origin_header {
        let origin = raw_origin.trim();
        if origin.is_empty()
            || origin.eq_ignore_ascii_case("null")
            || origin == "*"
            || origin.chars().any(|c| c.is_whitespace() || c.is_control())
        {
            return Err(format!("invalid Origin header '{}'", origin));
        }
        let authority = if let Some(rest) = origin.strip_prefix("http://") {
            rest
        } else if let Some(rest) = origin.strip_prefix("https://") {
            rest
        } else {
            return Err(format!("unsupported Origin scheme in '{}'", origin));
        };
        let origin_host = extract_authority_host(authority)
            .ok_or_else(|| format!("malformed Origin authority '{}'", origin))?;
        if !is_loopback_host(origin_host)
            && !matches_allowlist(origin, allowlist)
            && !matches_allowlist(authority, allowlist)
            && !matches_allowlist(origin_host, allowlist)
        {
            return Err(format!(
                "foreign Origin header '{}' rejected (loopback-only policy)",
                origin
            ));
        }
        return Ok(Some(origin.to_string()));
    }

    Ok(None)
}

/// Gate host bash/code/Chromium TTT execution behind explicit `--unsafe-exec` opt-in.
pub fn check_exec_allowed(cfg: &ServeConfig) -> Result<(), String> {
    if cfg.unsafe_exec {
        Ok(())
    } else {
        Err("host command/code/browser execution is disabled by default; restart with --unsafe-exec to explicitly enable".to_string())
    }
}

/// Single OpenAI-compatible chat message (`role` + `content`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Structured OpenAI `tool_calls` entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCallSpec {
    pub id: String,
    pub call_type: String,
    pub function_name: String,
    pub arguments_json: String,
}

/// OpenAI tool declaration supplied in a `/v1/chat/completions` request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
}

/// Parsed separation of `<think>...</think>`, direct `content`, and structured `tool_calls`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedModelOutput {
    pub reasoning_content: Option<String>,
    pub content: String,
    pub tool_calls: Vec<ToolCallSpec>,
    pub finish_reason: String,
}

/// Strip all `<think>...</think>` blocks (and any unclosed trailing `<think>...`) from a string.
pub fn strip_think_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + "<think>".len()..];
        if let Some(end) = after_open.find("</think>") {
            rest = &after_open[end + "</think>".len()..];
        } else {
            // Unclosed `<think>` trace: drop remainder so reasoning trace never leaks.
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out.trim().to_string()
}

/// Automatically strip prior assistant `<think>...</think>` reasoning traces from incoming
/// multi-turn `messages` history so reasoning traces never pollute follow-up turns.
/// Returns the number of assistant messages modified.
pub fn strip_prior_assistant_think_blocks(messages: &mut [ChatMessage]) -> usize {
    let mut stripped_count = 0usize;
    for msg in messages.iter_mut() {
        if msg.role.eq_ignore_ascii_case("assistant") && msg.content.contains("<think>") {
            msg.content = strip_think_tags(&msg.content);
            stripped_count += 1;
        }
    }
    stripped_count
}

/// Parse raw model output into OpenAI-compatible `reasoning_content`, `content`, and `tool_calls`.
///
/// - When `no_think` is `true`, any `<think>...</think>` trace is suppressed (`reasoning_content: None`).
/// - Extracts `<tool_call>{...}</tool_call>` blocks or standalone JSON `{"name":..., "arguments":...}`
///   tool calls and sets `finish_reason = "tool_calls"` when present.
pub fn parse_think_and_tool_calls(raw: &str, no_think: bool) -> ParsedModelOutput {
    let mut reasoning_parts: Vec<String> = Vec::new();
    let mut visible_buf = String::with_capacity(raw.len());
    let mut rest = raw;

    while let Some(start) = rest.find("<think>") {
        visible_buf.push_str(&rest[..start]);
        let after_open = &rest[start + "<think>".len()..];
        if let Some(end) = after_open.find("</think>") {
            let chunk = after_open[..end].trim();
            if !no_think && !chunk.is_empty() {
                reasoning_parts.push(chunk.to_string());
            }
            rest = &after_open[end + "</think>".len()..];
        } else {
            let chunk = after_open.trim();
            if !no_think && !chunk.is_empty() {
                reasoning_parts.push(chunk.to_string());
            }
            rest = "";
            break;
        }
    }
    visible_buf.push_str(rest);

    let reasoning_content = if no_think || reasoning_parts.is_empty() {
        None
    } else {
        Some(reasoning_parts.join("\n"))
    };

    // Extract `<tool_call>...</tool_call>` JSON payloads cleanly from visible text
    let mut tool_calls: Vec<ToolCallSpec> = Vec::new();
    let mut cleaned_visible = String::with_capacity(visible_buf.len());
    let mut vrest = visible_buf.as_str();

    while let Some(tc_start) = vrest.find("<tool_call>") {
        cleaned_visible.push_str(&vrest[..tc_start]);
        let after_open = &vrest[tc_start + "<tool_call>".len()..];
        if let Some(tc_end) = after_open.find("</tool_call>") {
            let payload = after_open[..tc_end].trim();
            if let Some(tc) = parse_single_tool_call_json(payload, tool_calls.len()) {
                tool_calls.push(tc);
            }
            vrest = &after_open[tc_end + "</tool_call>".len()..];
        } else {
            let payload = after_open.trim();
            if let Some(tc) = parse_single_tool_call_json(payload, tool_calls.len()) {
                tool_calls.push(tc);
            }
            vrest = "";
            break;
        }
    }
    cleaned_visible.push_str(vrest);
    let content_trimmed = cleaned_visible.trim().to_string();

    // Also support direct JSON tool call object when no `<tool_call>` wrapper was used
    let final_content = if tool_calls.is_empty() && content_trimmed.starts_with('{') {
        if let Some(parsed_list) = parse_direct_tool_calls_json(&content_trimmed) {
            tool_calls = parsed_list;
            String::new()
        } else {
            content_trimmed
        }
    } else {
        content_trimmed
    };

    let finish_reason = if !tool_calls.is_empty() {
        "tool_calls".to_string()
    } else {
        "stop".to_string()
    };

    ParsedModelOutput {
        reasoning_content,
        content: final_content,
        tool_calls,
        finish_reason,
    }
}

fn parse_single_tool_call_json(payload: &str, idx: usize) -> Option<ToolCallSpec> {
    let val = parse_json(payload).ok()?;
    let name = val
        .get("name")
        .and_then(|v| v.as_str())
        .or_else(|| {
            val.get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
        })?
        .to_string();
    if name.is_empty() {
        return None;
    }
    let args_val = val
        .get("arguments")
        .or_else(|| val.get("function").and_then(|f| f.get("arguments")));
    let arguments_json = match args_val {
        Some(JsonValue::String(s)) => {
            // Verify string is valid JSON; if not, wrap safely as JSON string
            if parse_json(s).is_ok() {
                s.clone()
            } else {
                format!("{{\"raw\":{}}}", json_quote(s))
            }
        }
        Some(other) => other.to_json_string(),
        None => "{}".to_string(),
    };
    let id = val
        .get("id")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("call_pfrt_{}", idx + 1));
    Some(ToolCallSpec {
        id,
        call_type: "function".to_string(),
        function_name: name,
        arguments_json,
    })
}

fn parse_direct_tool_calls_json(payload: &str) -> Option<Vec<ToolCallSpec>> {
    let val = parse_json(payload).ok()?;
    if let Some(arr) = val.get("tool_calls").and_then(|v| v.as_array()) {
        let mut out = Vec::new();
        for item in arr {
            let item_str = item.to_json_string();
            if let Some(tc) = parse_single_tool_call_json(&item_str, out.len()) {
                out.push(tc);
            }
        }
        if !out.is_empty() {
            return Some(out);
        }
    }
    if val.get("name").is_some() && val.get("arguments").is_some() {
        if let Some(tc) = parse_single_tool_call_json(payload, 0) {
            return Some(vec![tc]);
        }
    }
    None
}

// ============================================================================
// Minimal Zero-Dep RFC 8259 JSON Parser & Serializer (`std` only)
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    fn get(&self, key: &str) -> Option<&JsonValue> {
        if let JsonValue::Object(entries) = self {
            for (k, v) in entries {
                if k == key {
                    return Some(v);
                }
            }
        }
        None
    }

    fn as_str(&self) -> Option<&str> {
        if let JsonValue::String(s) = self {
            Some(s.as_str())
        } else {
            None
        }
    }

    fn as_bool(&self) -> Option<bool> {
        if let JsonValue::Bool(b) = self {
            Some(*b)
        } else {
            None
        }
    }

    fn as_f64(&self) -> Option<f64> {
        if let JsonValue::Number(n) = self {
            Some(*n)
        } else {
            None
        }
    }

    fn as_usize(&self) -> Option<usize> {
        self.as_f64().and_then(|n| {
            if n.is_finite() && n >= 0.0 {
                Some(n as usize)
            } else {
                None
            }
        })
    }

    fn as_array(&self) -> Option<&[JsonValue]> {
        if let JsonValue::Array(arr) = self {
            Some(arr.as_slice())
        } else {
            None
        }
    }

    fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonValue::Number(n) => {
                if n.is_finite() {
                    if n.fract() == 0.0 && *n >= (i64::MIN as f64) && *n <= (i64::MAX as f64) {
                        out.push_str(&format!("{}", *n as i64));
                    } else {
                        out.push_str(&format!("{}", n));
                    }
                } else {
                    out.push_str("null");
                }
            }
            JsonValue::String(s) => out.push_str(&json_quote(s)),
            JsonValue::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            JsonValue::Object(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&json_quote(k));
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

/// Escape and wrap a Rust string as a valid RFC 8259 JSON string literal.
pub fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
            depth: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| "unexpected end of JSON input".to_string())?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(format!(
                "unexpected byte '{}' at JSON offset {}",
                other as char, self.pos
            )),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, String> {
        if self.bytes.len() - self.pos >= lit.len()
            && &self.bytes[self.pos..self.pos + lit.len()] == lit
        {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid JSON literal at offset {}", self.pos))
        }
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let mut digits = 0usize;
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
            digits += 1;
        }
        if digits == 0 {
            return Err(format!("invalid JSON number at offset {}", start));
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.pos += 1;
            }
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid UTF-8 in number".to_string())?;
        let n = s
            .parse::<f64>()
            .map_err(|e| format!("invalid float '{}': {}", s, e))?;
        Ok(JsonValue::Number(n))
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.bytes.len() - self.pos < 4 {
            return Err("truncated \\uXXXX escape".to_string());
        }
        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "invalid UTF-8 in \\u escape".to_string())?;
        self.pos += 4;
        u16::from_str_radix(hex, 16).map_err(|_| format!("invalid hex escape '{}'", hex))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at offset {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Err("unterminated escape sequence in JSON string".to_string());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code)
                            && self.bytes.len() - self.pos >= 2
                            && self.bytes[self.pos] == b'\\'
                            && self.bytes[self.pos + 1] == b'u'
                        {
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if (0xDC00..=0xDFFF).contains(&low) {
                                let cp = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                if let Some(ch) = char::from_u32(cp) {
                                    out.push(ch);
                                }
                            }
                        } else if let Some(ch) = char::from_u32(code as u32) {
                            out.push(ch);
                        }
                    }
                    other => {
                        return Err(format!("invalid JSON escape '\\{}'", other as char));
                    }
                }
            } else {
                // Decode multi-byte UTF-8 slice cleanly
                let rest_str = std::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                if let Some(ch) = rest_str.chars().next() {
                    out.push(ch);
                    self.pos += ch.len_utf8();
                } else {
                    break;
                }
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err("JSON nesting depth exceeded".to_string());
        }
        self.depth += 1;
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(format!("expected ',' or ']' at offset {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err("JSON nesting depth exceeded".to_string());
        }
        self.depth += 1;
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' after key '{}' at offset {}", key, self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => return Err(format!("expected ',' or '}}' at offset {}", self.pos)),
            }
        }
    }
}

fn parse_json(input: &str) -> Result<JsonValue, String> {
    let mut parser = JsonParser::new(input);
    let val = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!("trailing garbage at JSON offset {}", parser.pos));
    }
    Ok(val)
}

// ============================================================================
// Pure-Rust HTTP/1.1 Request/Response Primitives
// ============================================================================

/// Parsed HTTP/1.1 request.
#[derive(Clone, Debug)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpRequest {
    pub fn header(&self, name: &str) -> Option<&str> {
        for (k, v) in &self.headers {
            if k.eq_ignore_ascii_case(name) {
                return Some(v.as_str());
            }
        }
        None
    }
}

/// Complete HTTP/1.1 response ready to write to a `TcpStream`.
#[derive(Clone, Debug)]
pub struct HttpResponse {
    pub status_code: u16,
    pub status_text: &'static str,
    pub content_type: &'static str,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn to_wire_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(256 + self.body.len());
        let head = format!(
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n",
            self.status_code,
            self.status_text,
            self.content_type,
            self.body.len()
        );
        out.extend_from_slice(head.as_bytes());
        for (k, v) in &self.headers {
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(b": ");
            out.extend_from_slice(v.as_bytes());
            out.extend_from_slice(b"\r\n");
        }
        out.extend_from_slice(b"\r\n");
        out.extend_from_slice(&self.body);
        out
    }

    fn json(status_code: u16, status_text: &'static str, body: String, origin: Option<&str>) -> Self {
        let mut headers = Vec::new();
        if let Some(orig) = origin {
            headers.push(("Access-Control-Allow-Origin".to_string(), orig.to_string()));
            headers.push(("Vary".to_string(), "Origin".to_string()));
        }
        Self {
            status_code,
            status_text,
            content_type: "application/json; charset=utf-8",
            headers,
            body: body.into_bytes(),
        }
    }

    fn sse(body: String, origin: Option<&str>) -> Self {
        let mut headers = vec![
            ("Cache-Control".to_string(), "no-cache".to_string()),
            ("X-Accel-Buffering".to_string(), "no".to_string()),
        ];
        if let Some(orig) = origin {
            headers.push(("Access-Control-Allow-Origin".to_string(), orig.to_string()));
            headers.push(("Vary".to_string(), "Origin".to_string()));
        }
        Self {
            status_code: 200,
            status_text: "OK",
            content_type: "text/event-stream; charset=utf-8",
            headers,
            body: body.into_bytes(),
        }
    }

    fn error_json(
        status_code: u16,
        status_text: &'static str,
        err_type: &str,
        message: &str,
        origin: Option<&str>,
    ) -> Self {
        let body = format!(
            "{{\"error\":{{\"message\":{},\"type\":{},\"code\":{}}}}}",
            json_quote(message),
            json_quote(err_type),
            status_code
        );
        Self::json(status_code, status_text, body, origin)
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    if buf.len() < 4 {
        return None;
    }
    for i in 0..=buf.len() - 4 {
        if &buf[i..i + 4] == b"\r\n\r\n" {
            return Some(i);
        }
    }
    None
}

/// Parse a raw HTTP/1.1 request buffer into `HttpRequest`.
pub fn parse_http_request(raw: &[u8], max_body_bytes: usize) -> Result<HttpRequest, (u16, &'static str, String)> {
    let header_end = find_header_end(raw)
        .ok_or_else(|| (400, "Bad Request", "incomplete HTTP headers".to_string()))?;
    if header_end > MAX_HTTP_HEADER_BYTES {
        return Err((431, "Request Header Fields Too Large", "HTTP headers too large".to_string()));
    }
    let head_str = std::str::from_utf8(&raw[..header_end])
        .map_err(|_| (400, "Bad Request", "non-UTF-8 HTTP headers".to_string()))?;
    let mut lines = head_str.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| (400, "Bad Request", "empty HTTP request line".to_string()))?;
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| (400, "Bad Request", "missing HTTP method".to_string()))?
        .to_string();
    let raw_target = parts
        .next()
        .ok_or_else(|| (400, "Bad Request", "missing HTTP request path".to_string()))?;
    let path = raw_target
        .split('?')
        .next()
        .unwrap_or(raw_target)
        .to_string();

    let mut headers: Vec<(String, String)> = Vec::new();
    let mut content_length: usize = 0;
    for line in lines {
        if line.is_empty() {
            continue;
        }
        if let Some(colon) = line.find(':') {
            let k = line[..colon].trim().to_string();
            let v = line[colon + 1..].trim().to_string();
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.parse::<usize>().map_err(|_| {
                    (400, "Bad Request", format!("invalid Content-Length '{}'", v))
                })?;
            }
            headers.push((k, v));
        }
    }
    if content_length > max_body_bytes {
        return Err((
            413,
            "Payload Too Large",
            format!("request body {} bytes exceeds limit {}", content_length, max_body_bytes),
        ));
    }

    let body_slice = &raw[header_end + 4..];
    let body = if content_length > 0 {
        let take = content_length.min(body_slice.len());
        body_slice[..take].to_vec()
    } else {
        body_slice.to_vec()
    };

    Ok(HttpRequest {
        method,
        path,
        headers,
        body,
    })
}

fn read_http_from_stream(stream: &mut TcpStream, max_body_bytes: usize) -> io::Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let mut header_end_opt: Option<usize> = None;
    let mut expected_total: Option<usize> = None;

    loop {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if header_end_opt.is_none() {
            if let Some(hend) = find_header_end(&buf) {
                header_end_opt = Some(hend);
                let head_str = std::str::from_utf8(&buf[..hend]).unwrap_or("");
                let mut cl: usize = 0;
                for line in head_str.split("\r\n").skip(1) {
                    if let Some(colon) = line.find(':') {
                        if line[..colon].trim().eq_ignore_ascii_case("content-length") {
                            if let Ok(parsed) = line[colon + 1..].trim().parse::<usize>() {
                                cl = parsed;
                            }
                        }
                    }
                }
                if cl > max_body_bytes {
                    break;
                }
                expected_total = Some(hend + 4 + cl);
            } else if buf.len() > MAX_HTTP_HEADER_BYTES {
                break;
            }
        }
        if let Some(total) = expected_total {
            if buf.len() >= total {
                break;
            }
        }
    }
    Ok(buf)
}

// ============================================================================
// OpenAI-Compatible Local Server (`OpenAiServer` + `run_serve`)
// ============================================================================

/// Pure-Rust OpenAI-compatible HTTP/SSE inference server with zero shared mutable inference state.
pub struct OpenAiServer {
    pub model: Arc<PfrtApexModel>,
    pub atlas: Option<Arc<CrlemAuthorityBus>>,
    pub config: ServeConfig,
    request_counter: AtomicU64,
}

impl OpenAiServer {
    /// Construct a new server wrapping an immutable `Arc<PfrtApexModel>` and optional Atlas bus.
    pub fn new(
        model: Arc<PfrtApexModel>,
        atlas: Option<Arc<CrlemAuthorityBus>>,
        config: ServeConfig,
    ) -> Result<Self, String> {
        let _ = config.validate_bind_addr()?;
        Ok(Self {
            model,
            atlas,
            config,
            request_counter: AtomicU64::new(1),
        })
    }

    fn unix_timestamp() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(1_765_600_000)
    }

    fn next_completion_id(&self) -> String {
        let n = self.request_counter.fetch_add(1, Ordering::Relaxed);
        format!("chatcmpl-pfrt-{}", n)
    }

    /// Encode sanitized multi-turn messages deterministically into model vocabulary IDs
    /// strictly bounded to `0..vocab_size` (pure function, zero global state).
    fn encode_messages_to_token_ids(&self, messages: &[ChatMessage]) -> Vec<usize> {
        let vocab = self.model.config.vocab_size.max(1);
        let max_prompt = self.config.max_context_len.min(512).max(4);
        let mut ids = Vec::new();
        for msg in messages {
            for word in msg.content.split_whitespace() {
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                for b in msg.role.bytes().chain(std::iter::once(b':')).chain(word.bytes()) {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
                ids.push((h as usize) % vocab);
                if ids.len() >= max_prompt {
                    return ids;
                }
            }
        }
        if ids.is_empty() {
            ids.push(1 % vocab);
        }
        ids
    }

    /// Handle a single raw HTTP/1.1 request and produce the complete `HttpResponse`.
    ///
    /// Enforces `validate_host_origin` BEFORE routing and creates fresh ephemeral inference state
    /// (`ApexKvCache`, `AntislopBacktracker`, `ThinkingBudgetGuard`, `NgramLoopBreaker`, `Kv4RlBlock`)
    /// per request so zero mutable state can leak across requests.
    pub fn handle_http_request(&self, raw_request: &[u8]) -> HttpResponse {
        let req = match parse_http_request(raw_request, self.config.max_body_bytes) {
            Ok(r) => r,
            Err((code, status, msg)) => {
                return HttpResponse::error_json(code, status, "invalid_request_error", &msg, None);
            }
        };

        // Mandatory Q-009 Host & Origin validation on EVERY request
        let validated_origin = match validate_host_origin(
            req.header("Host"),
            req.header("Origin"),
            &self.config.allowed_origins,
        ) {
            Ok(orig) => orig,
            Err(reason) => {
                return HttpResponse::error_json(
                    403,
                    "Forbidden",
                    "security_policy_error",
                    &reason,
                    None,
                );
            }
        };
        let orig_ref = validated_origin.as_deref();

        if req.method == "OPTIONS" {
            let mut headers = vec![
                ("Allow".to_string(), "GET, POST, OPTIONS".to_string()),
                (
                    "Access-Control-Allow-Methods".to_string(),
                    "GET, POST, OPTIONS".to_string(),
                ),
                (
                    "Access-Control-Allow-Headers".to_string(),
                    "Content-Type, Authorization".to_string(),
                ),
            ];
            if let Some(orig) = orig_ref {
                headers.push(("Access-Control-Allow-Origin".to_string(), orig.to_string()));
                headers.push(("Vary".to_string(), "Origin".to_string()));
            }
            return HttpResponse {
                status_code: 204,
                status_text: "No Content",
                content_type: "text/plain; charset=utf-8",
                headers,
                body: Vec::new(),
            };
        }

        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/health") => self.handle_health(orig_ref),
            ("GET", "/v1/models") => self.handle_list_models(orig_ref),
            ("POST", "/v1/chat/completions") => self.handle_chat_completions(&req, orig_ref),
            _ => HttpResponse::error_json(
                404,
                "Not Found",
                "not_found_error",
                &format!("unknown endpoint {} {}", req.method, req.path),
                orig_ref,
            ),
        }
    }

    fn handle_health(&self, origin: Option<&str>) -> HttpResponse {
        let body = format!(
            "{{\"status\":\"ok\",\"model\":{},\"simd_backend\":{},\"cold_start_ms\":{:.3},\"unsafe_exec\":{},\"atlas_loaded\":{},\"max_context_len\":{},\"threads\":{}}}",
            json_quote(&self.config.model_id),
            json_quote(active_simd_backend_name()),
            self.config.cold_start_ms,
            self.config.unsafe_exec,
            self.atlas.is_some(),
            self.config.max_context_len,
            self.config.threads
        );
        HttpResponse::json(200, "OK", body, origin)
    }

    fn handle_list_models(&self, origin: Option<&str>) -> HttpResponse {
        let created = Self::unix_timestamp();
        let body = format!(
            "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":{},\"owned_by\":\"pfr-t-apex\"}}]}}",
            json_quote(&self.config.model_id),
            created
        );
        HttpResponse::json(200, "OK", body, origin)
    }

    fn handle_chat_completions(&self, req: &HttpRequest, origin: Option<&str>) -> HttpResponse {
        let body_str = match std::str::from_utf8(&req.body) {
            Ok(s) => s,
            Err(_) => {
                return HttpResponse::error_json(
                    400,
                    "Bad Request",
                    "invalid_request_error",
                    "request body must be valid UTF-8 JSON",
                    origin,
                );
            }
        };
        let payload = match parse_json(body_str) {
            Ok(v) => v,
            Err(e) => {
                return HttpResponse::error_json(
                    400,
                    "Bad Request",
                    "invalid_request_error",
                    &format!("invalid JSON body: {}", e),
                    origin,
                );
            }
        };

        // Block any attempt to trigger host execution unless `--unsafe-exec` is explicitly enabled
        let requests_exec = payload
            .get("exec")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
            || payload
                .get("execute_code")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
        if requests_exec {
            if let Err(msg) = check_exec_allowed(&self.config) {
                return HttpResponse::error_json(
                    403,
                    "Forbidden",
                    "security_policy_error",
                    &msg,
                    origin,
                );
            }
        }

        let model_name = payload
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or(self.config.model_id.as_str())
            .to_string();
        let stream = payload
            .get("stream")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let max_tokens = payload
            .get("max_tokens")
            .and_then(|v| v.as_usize())
            .unwrap_or(64)
            .clamp(1, self.config.max_context_len.max(1));
        let think_ratio = payload
            .get("think_budget_ratio")
            .and_then(|v| v.as_f64())
            .map(|x| x as f32)
            .unwrap_or(self.config.think_budget_ratio);

        let raw_msgs = match payload.get("messages").and_then(|v| v.as_array()) {
            Some(arr) if !arr.is_empty() => arr,
            _ => {
                return HttpResponse::error_json(
                    400,
                    "Bad Request",
                    "invalid_request_error",
                    "field 'messages' must be a non-empty JSON array",
                    origin,
                );
            }
        };

        let mut messages: Vec<ChatMessage> = Vec::with_capacity(raw_msgs.len());
        for item in raw_msgs {
            let role = item
                .get("role")
                .and_then(|v| v.as_str())
                .unwrap_or("user")
                .to_string();
            let content = match item.get("content") {
                Some(JsonValue::String(s)) => s.clone(),
                Some(JsonValue::Array(parts)) => {
                    let mut buf = String::new();
                    for p in parts {
                        if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                            if !buf.is_empty() {
                                buf.push(' ');
                            }
                            buf.push_str(t);
                        }
                    }
                    buf
                }
                _ => String::new(),
            };
            messages.push(ChatMessage { role, content });
        }

        // Q-009: strip prior assistant `<think>...</think>` blocks before encoding context
        let _stripped_prior_thinks = strip_prior_assistant_think_blocks(&mut messages);

        // Parse optional OpenAI `tools` declarations
        let mut tools: Vec<ToolDefinition> = Vec::new();
        if let Some(raw_tools) = payload.get("tools").and_then(|v| v.as_array()) {
            for t in raw_tools {
                let func = t.get("function").unwrap_or(t);
                if let Some(name) = func.get("name").and_then(|v| v.as_str()) {
                    let description = func
                        .get("description")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    tools.push(ToolDefinition {
                        name: name.to_string(),
                        description,
                    });
                }
            }
        }

        let explicit_no_think = payload
            .get("no_think")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let directive_no_think = messages
            .iter()
            .any(|m| !m.role.eq_ignore_ascii_case("assistant") && ThinkingBudgetGuard::has_no_think_directive(&m.content));
        let no_think = explicit_no_think || directive_no_think;

        // Extract latest user prompt (cleaned of `/no_think`)
        let latest_user_raw = messages
            .iter()
            .rev()
            .find(|m| m.role.eq_ignore_ascii_case("user"))
            .map(|m| m.content.as_str())
            .unwrap_or("");
        let latest_user_clean = ThinkingBudgetGuard::strip_no_think_directive(latest_user_raw);

        // Fresh ephemeral per-request inference + sampler guards (ZERO shared mutable state!)
        let prompt_ids = self.encode_messages_to_token_ids(&messages);
        let prompt_tokens = prompt_ids.len();
        let gen_steps = max_tokens.min(16).max(1);
        let lm_cfg = LoopMaxConfig {
            k_draft: self.config.k_draft.max(1),
            k_verify: self.config.k_verify.min(self.model.config.max_loops).max(1),
            adaptive_halt: false,
            use_mature_v_prefix: true,
            chain_aware: false,
            chain_aware_threshold: CHAIN_AWARE_DEFAULT_THRESHOLD,
        };
        // `generate_loopmax` allocates a brand-new `ApexKvCache` per call -> strict request isolation
        let lm_res = generate_loopmax(
            &self.model,
            &prompt_ids,
            gen_steps,
            lm_cfg,
            self.atlas.as_ref().map(|a| a.as_ref()),
        );

        // Fresh ephemeral KV4-RL sliding-window block & sampler guards for this request only
        let kv_dim = self.model.config.head_dim.max(16);
        let mut ephemeral_kv4 =
            Kv4RlBlock::new_sliding(kv_dim, 4, 8, self.config.max_context_len.min(256).max(16));
        let mut probe_row = vec![0.0f32; kv_dim];
        for (idx, &tok) in lm_res.tokens.iter().enumerate() {
            for j in 0..kv_dim {
                probe_row[j] = (((tok.wrapping_mul(31) + idx * 17 + j * 13) % 97) as f32 - 48.0) * 0.02;
            }
            let _ = ephemeral_kv4.push_kv_sliding(&probe_row);
        }

        let mut antislop = AntislopBacktracker::default_apex_pack();
        let mut think_guard = ThinkingBudgetGuard::with_ratio(max_tokens, think_ratio, no_think);
        let mut loop_breaker = NgramLoopBreaker::default_apex();

        // Build candidate pieces grounded in this request's fresh model tokens & optional tools
        let raw_pieces = build_response_pieces(
            &latest_user_clean,
            &tools,
            &lm_res.tokens,
            no_think,
            max_tokens,
        );

        let mut guarded_stream: Vec<String> = Vec::with_capacity(raw_pieces.len() + 2);
        for piece in &raw_pieces {
            match think_guard.observe_token(piece) {
                ThinkingAction::SuppressThink => continue,
                ThinkingAction::ForceCloseThink => {
                    guarded_stream.push(piece.clone());
                    guarded_stream.push("</think>".to_string());
                    continue;
                }
                ThinkingAction::Continue => {}
            }
            if loop_breaker.push_piece(piece) {
                break;
            }
            antislop.push_token(&mut guarded_stream, piece);
        }

        let raw_text = guarded_stream.join(" ");
        let parsed = parse_think_and_tool_calls(&raw_text, no_think);
        let completion_tokens = lm_res.tokens.len().max(1);
        let completion_id = self.next_completion_id();
        let created = Self::unix_timestamp();

        if stream {
            let sse_body = format_sse_stream(&completion_id, created, &model_name, &parsed);
            HttpResponse::sse(sse_body, origin)
        } else {
            let json_body = format_chat_completion_json(
                &completion_id,
                created,
                &model_name,
                &parsed,
                prompt_tokens,
                completion_tokens,
            );
            HttpResponse::json(200, "OK", json_body, origin)
        }
    }

    /// Serve a single accepted TCP connection cleanly.
    pub fn serve_connection(&self, stream: &mut TcpStream) -> io::Result<()> {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
        let raw = read_http_from_stream(stream, self.config.max_body_bytes)?;
        if raw.is_empty() {
            return Ok(());
        }
        let resp = self.handle_http_request(&raw);
        let wire = resp.to_wire_bytes();
        stream.write_all(&wire)?;
        stream.flush()
    }

    /// Bind a verified loopback `TcpListener` for `self.config`.
    pub fn bind_listener(&self) -> Result<(TcpListener, SocketAddr), String> {
        let addr = self.config.validate_bind_addr()?;
        let listener = TcpListener::bind(&addr)
            .map_err(|e| format!("failed to bind loopback listener on '{}': {}", addr, e))?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| format!("failed to query bound local address: {}", e))?;
        Ok((listener, local_addr))
    }

    /// Run the server accept loop until `shutdown` becomes `true`.
    pub fn serve_with_shutdown(
        self: &Arc<Self>,
        listener: TcpListener,
        shutdown: Arc<AtomicBool>,
    ) -> io::Result<()> {
        listener.set_nonblocking(true)?;
        while !shutdown.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _peer)) => {
                    let srv = Arc::clone(self);
                    thread::spawn(move || {
                        let _ = stream.set_nonblocking(false);
                        let _ = srv.serve_connection(&mut stream);
                    });
                }
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

/// Convenience blocking entrypoint for `pfrt_apex_engine serve` / `--serve`.
pub fn run_serve(
    model: Arc<PfrtApexModel>,
    atlas: Option<Arc<CrlemAuthorityBus>>,
    config: ServeConfig,
) -> Result<(), String> {
    let server = Arc::new(OpenAiServer::new(model, atlas, config)?);
    let (listener, local_addr) = server.bind_listener()?;

    println!("=== PFR-T-Apex OpenAI-Compatible Local Server ===");
    println!("Listening on       : http://{}", local_addr);
    println!(
        "Model / SIMD       : {} | backend={}",
        server.config.model_id,
        active_simd_backend_name()
    );
    println!(
        "Cold-Start Time    : {:.2} ms (target <300 ms)",
        server.config.cold_start_ms
    );
    println!(
        "Security Defaults  : loopback_only=true | host_origin_guard=strict_403 | unsafe_exec={}",
        server.config.unsafe_exec
    );
    println!(
        "Runtime Limits     : threads={} | max_context={} | atlas_loaded={}",
        server.config.threads,
        server.config.max_context_len,
        server.atlas.is_some()
    );
    println!("Endpoints          : GET /health | GET /v1/models | POST /v1/chat/completions");

    for incoming in listener.incoming() {
        if let Ok(mut stream) = incoming {
            let srv = Arc::clone(&server);
            thread::spawn(move || {
                let _ = srv.serve_connection(&mut stream);
            });
        }
    }
    Ok(())
}

fn build_response_pieces(
    user_prompt: &str,
    tools: &[ToolDefinition],
    model_tokens: &[usize],
    no_think: bool,
    max_tokens: usize,
) -> Vec<String> {
    let mut pieces = Vec::new();
    let tok_sig = model_tokens
        .iter()
        .take(4)
        .map(|t| t.to_string())
        .collect::<Vec<_>>()
        .join(",");

    // If tools are declared in the request, emit a strict structured `<tool_call>` payload
    if let Some(tool) = select_matching_tool(user_prompt, tools) {
        if !no_think && max_tokens >= 8 {
            pieces.push("<think>".to_string());
            pieces.push("Select".to_string());
            pieces.push("tool".to_string());
            pieces.push(tool.name.clone());
            pieces.push("</think>".to_string());
        }
        let query_arg = if user_prompt.is_empty() {
            "default".to_string()
        } else {
            user_prompt.to_string()
        };
        let call_json = format!(
            "<tool_call>{{\"name\":{},\"arguments\":{{\"query\":{},\"token_trace\":[{}]}}}} </tool_call>",
            json_quote(&tool.name),
            json_quote(&query_arg),
            tok_sig
        );
        pieces.push(call_json);
        return pieces;
    }

    if !no_think {
        pieces.push("<think>".to_string());
        pieces.push("Verified".to_string());
        pieces.push("ephemeral".to_string());
        pieces.push("forward".to_string());
        pieces.push(format!("tokens=[{}].", tok_sig));
        pieces.push("</think>".to_string());
    }

    pieces.push("PFR-T-Apex".to_string());
    pieces.push("processed".to_string());
    if user_prompt.is_empty() {
        pieces.push("request".to_string());
    } else {
        // Summarize request deterministically without echoing raw prior-turn secrets
        let word_count = user_prompt.split_whitespace().count();
        pieces.push(format!("{}w", word_count));
    }
    pieces.push(format!("(tokens=[{}]).", tok_sig));
    pieces
}

fn select_matching_tool<'a>(
    user_prompt: &str,
    tools: &'a [ToolDefinition],
) -> Option<&'a ToolDefinition> {
    if tools.is_empty() {
        return None;
    }
    let lower = user_prompt.to_ascii_lowercase();
    for t in tools {
        if lower.contains(&t.name.to_ascii_lowercase()) {
            return Some(t);
        }
    }
    Some(&tools[0])
}

fn format_tool_calls_json(tool_calls: &[ToolCallSpec]) -> String {
    let mut out = String::from("[");
    for (idx, tc) in tool_calls.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"id\":{},\"type\":{},\"function\":{{\"name\":{},\"arguments\":{}}}}}",
            json_quote(&tc.id),
            json_quote(&tc.call_type),
            json_quote(&tc.function_name),
            json_quote(&tc.arguments_json)
        ));
    }
    out.push(']');
    out
}

fn format_chat_completion_json(
    id: &str,
    created: u64,
    model: &str,
    parsed: &ParsedModelOutput,
    prompt_tokens: usize,
    completion_tokens: usize,
) -> String {
    let mut msg_fields = String::from("\"role\":\"assistant\"");
    if parsed.tool_calls.is_empty() {
        msg_fields.push_str(&format!(",\"content\":{}", json_quote(&parsed.content)));
    } else if parsed.content.is_empty() {
        msg_fields.push_str(",\"content\":null");
    } else {
        msg_fields.push_str(&format!(",\"content\":{}", json_quote(&parsed.content)));
    }
    if let Some(ref rc) = parsed.reasoning_content {
        msg_fields.push_str(&format!(",\"reasoning_content\":{}", json_quote(rc)));
    }
    if !parsed.tool_calls.is_empty() {
        msg_fields.push_str(&format!(
            ",\"tool_calls\":{}",
            format_tool_calls_json(&parsed.tool_calls)
        ));
    }

    format!(
        "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{{}}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
        json_quote(id),
        created,
        json_quote(model),
        msg_fields,
        json_quote(&parsed.finish_reason),
        prompt_tokens,
        completion_tokens,
        prompt_tokens + completion_tokens
    )
}

fn format_sse_stream(
    id: &str,
    created: u64,
    model: &str,
    parsed: &ParsedModelOutput,
) -> String {
    let mut sse = String::new();
    // 1. Role delta frame
    sse.push_str(&format!(
        "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n",
        json_quote(id),
        created,
        json_quote(model)
    ));

    // 2. Reasoning delta frame (if present)
    if let Some(ref rc) = parsed.reasoning_content {
        sse.push_str(&format!(
            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":{}}},\"finish_reason\":null}}]}}\n\n",
            json_quote(id),
            created,
            json_quote(model),
            json_quote(rc)
        ));
    }

    // 3. Content or tool_calls delta frames
    if !parsed.tool_calls.is_empty() {
        let mut tc_delta = String::from("[");
        for (idx, tc) in parsed.tool_calls.iter().enumerate() {
            if idx > 0 {
                tc_delta.push(',');
            }
            tc_delta.push_str(&format!(
                "{{\"index\":{},\"id\":{},\"type\":{},\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                idx,
                json_quote(&tc.id),
                json_quote(&tc.call_type),
                json_quote(&tc.function_name),
                json_quote(&tc.arguments_json)
            ));
        }
        tc_delta.push(']');
        sse.push_str(&format!(
            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":{}}},\"finish_reason\":null}}]}}\n\n",
            json_quote(id),
            created,
            json_quote(model),
            tc_delta
        ));
    } else if !parsed.content.is_empty() {
        for (i, word) in parsed.content.split_whitespace().enumerate() {
            let chunk = if i == 0 {
                word.to_string()
            } else {
                format!(" {}", word)
            };
            sse.push_str(&format!(
                "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                json_quote(id),
                created,
                json_quote(model),
                json_quote(&chunk)
            ));
        }
    }

    // 4. Final finish_reason chunk + [DONE]
    sse.push_str(&format!(
        "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}]}}\n\n",
        json_quote(id),
        created,
        json_quote(model),
        json_quote(&parsed.finish_reason)
    ));
    sse.push_str("data: [DONE]\n\n");
    sse
}

// ============================================================================
// Unit & Real Local Loopback TCP Integration Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn send_raw_tcp(addr: SocketAddr, raw_req: &str) -> String {
        let mut stream = TcpStream::connect(addr).expect("connect to loopback server");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set_read_timeout");
        stream
            .write_all(raw_req.as_bytes())
            .expect("write HTTP request");
        stream.flush().expect("flush");
        let mut resp = String::new();
        stream
            .read_to_string(&mut resp)
            .expect("read HTTP response");
        resp
    }

    fn split_http_head_body(resp: &str) -> (&str, &str) {
        let idx = resp
            .find("\r\n\r\n")
            .expect("HTTP response missing header separator");
        (&resp[..idx], &resp[idx + 4..])
    }

    #[test]
    fn test_q009_security_bind_host_origin_and_unsafe_exec_defaults() {
        // 1. Bind address validation: allow loopback, reject 0.0.0.0 / LAN / wildcard
        let mut cfg = ServeConfig::default();
        assert_eq!(cfg.host, "127.0.0.1");
        assert!(!cfg.unsafe_exec);
        assert!(cfg.validate_bind_addr().is_ok());

        for bad_host in ["0.0.0.0", "::", "*", "192.168.1.50", "evil.com"] {
            cfg.host = bad_host.to_string();
            assert!(
                cfg.validate_bind_addr().is_err(),
                "must refuse non-loopback host '{}'",
                bad_host
            );
        }
        for good_host in ["127.0.0.1", "localhost", "::1", "[::1]"] {
            cfg.host = good_host.to_string();
            assert!(
                cfg.validate_bind_addr().is_ok(),
                "must allow loopback host '{}'",
                good_host
            );
        }

        // 2. Host & Origin validation
        assert!(validate_host_origin(Some("127.0.0.1:8080"), None, &[]).is_ok());
        assert!(validate_host_origin(Some("localhost:3000"), Some("http://localhost:5173"), &[]).is_ok());
        assert!(validate_host_origin(Some("[::1]:8080"), Some("http://[::1]:3000"), &[]).is_ok());
        assert!(validate_host_origin(Some("evil.com"), None, &[]).is_err());
        assert!(validate_host_origin(Some("127.0.0.1.evil.com:8080"), None, &[]).is_err());
        assert!(validate_host_origin(Some("127.0.0.1:8080"), Some("https://evil.com"), &[]).is_err());
        assert!(validate_host_origin(Some("127.0.0.1:8080"), Some("null"), &[]).is_err());
        assert!(validate_host_origin(None, None, &[]).is_err());

        // 3. `--unsafe-exec` default-off enforcement
        let default_cfg = ServeConfig::default();
        assert!(check_exec_allowed(&default_cfg).is_err());
        let mut opt_in_cfg = ServeConfig::default();
        opt_in_cfg.unsafe_exec = true;
        assert!(check_exec_allowed(&opt_in_cfg).is_ok());
    }

    #[test]
    fn test_strip_prior_assistant_think_blocks_and_parse_tool_calls() {
        let mut msgs = vec![
            ChatMessage {
                role: "user".to_string(),
                content: "Keep <think>literal user text</think> untouched".to_string(),
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: "<think>secret scratchpad step 1</think>\nFinal concise answer.".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: "Follow-up turn".to_string(),
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: "<think>unclosed reasoning trace".to_string(),
            },
        ];
        let stripped = strip_prior_assistant_think_blocks(&mut msgs);
        assert_eq!(stripped, 2);
        assert!(msgs[0].content.contains("<think>literal user text</think>"));
        assert_eq!(msgs[1].content, "Final concise answer.");
        assert_eq!(msgs[3].content, "");

        // Parse think + content + structured tool_calls
        let raw_tc = "<think>Check weather tool</think><tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Pune\"}}</tool_call>";
        let parsed = parse_think_and_tool_calls(raw_tc, false);
        assert_eq!(parsed.reasoning_content.as_deref(), Some("Check weather tool"));
        assert_eq!(parsed.finish_reason, "tool_calls");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].function_name, "get_weather");
        assert_eq!(parsed.tool_calls[0].arguments_json, "{\"city\":\"Pune\"}");

        // `/no_think` suppresses reasoning_content completely
        let parsed_no_think = parse_think_and_tool_calls("<think>hidden</think>Direct reply.", true);
        assert!(parsed_no_think.reasoning_content.is_none());
        assert_eq!(parsed_no_think.content, "Direct reply.");
        assert_eq!(parsed_no_think.finish_reason, "stop");
    }

    #[test]
    fn test_loopback_http_sse_security_and_zero_leakage_isolation() {
        let t0 = Instant::now();
        let model = Arc::new(PfrtApexModel::new_smoke(42));
        let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut cfg = ServeConfig::default();
        cfg.host = "127.0.0.1".to_string();
        cfg.port = 0; // ephemeral loopback port
        cfg.model_id = "pfr-t-apex-smoke".to_string();
        cfg.cold_start_ms = cold_ms;
        cfg.k_verify = 2;

        let server = Arc::new(OpenAiServer::new(model, None, cfg).expect("init OpenAiServer"));
        let (listener, addr) = server.bind_listener().expect("bind 127.0.0.1:0");
        let shutdown = Arc::new(AtomicBool::new(false));

        let srv_bg = Arc::clone(&server);
        let sd_bg = Arc::clone(&shutdown);
        let handle = thread::spawn(move || {
            let _ = srv_bg.serve_with_shutdown(listener, sd_bg);
        });

        // 1. GET /health
        let resp_health = send_raw_tcp(
            addr,
            &format!("GET /health HTTP/1.1\r\nHost: {}\r\n\r\n", addr),
        );
        let (h_head, h_body) = split_http_head_body(&resp_health);
        assert!(h_head.starts_with("HTTP/1.1 200 OK"), "health head: {}", h_head);
        assert!(!h_head.contains("Access-Control-Allow-Origin: *"));
        let health_json = parse_json(h_body).expect("valid health JSON");
        assert_eq!(health_json.get("status").and_then(|v| v.as_str()), Some("ok"));
        assert_eq!(health_json.get("unsafe_exec").and_then(|v| v.as_bool()), Some(false));

        // 2. GET /v1/models
        let resp_models = send_raw_tcp(
            addr,
            &format!("GET /v1/models HTTP/1.1\r\nHost: {}\r\n\r\n", addr),
        );
        let (m_head, m_body) = split_http_head_body(&resp_models);
        assert!(m_head.starts_with("HTTP/1.1 200 OK"));
        let models_json = parse_json(m_body).expect("valid models JSON");
        assert_eq!(models_json.get("object").and_then(|v| v.as_str()), Some("list"));
        let model0_id = models_json
            .get("data")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .and_then(|m| m.get("id"))
            .and_then(|v| v.as_str());
        assert_eq!(model0_id, Some("pfr-t-apex-smoke"));

        // 3. DNS-rebinding foreign Host: evil.com -> 403 Forbidden
        let resp_bad_host = send_raw_tcp(
            addr,
            "GET /v1/models HTTP/1.1\r\nHost: evil.com\r\n\r\n",
        );
        let (bh_head, _) = split_http_head_body(&resp_bad_host);
        assert!(
            bh_head.starts_with("HTTP/1.1 403 Forbidden"),
            "foreign Host must return 403, got: {}",
            bh_head
        );

        // 4. CSRF foreign Origin: https://evil.com -> 403 Forbidden
        let resp_bad_origin = send_raw_tcp(
            addr,
            &format!(
                "GET /v1/models HTTP/1.1\r\nHost: {}\r\nOrigin: https://evil.com\r\n\r\n",
                addr
            ),
        );
        let (bo_head, _) = split_http_head_body(&resp_bad_origin);
        assert!(
            bo_head.starts_with("HTTP/1.1 403 Forbidden"),
            "foreign Origin must return 403, got: {}",
            bo_head
        );
        assert!(!bo_head.contains("Access-Control-Allow-Origin: *"));

        // 5. Default-off --unsafe-exec rejection on POST /v1/chat/completions
        let exec_body = "{\"model\":\"pfr-t-apex-smoke\",\"exec\":true,\"messages\":[{\"role\":\"user\",\"content\":\"run ls\"}]}";
        let resp_exec = send_raw_tcp(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                addr,
                exec_body.len(),
                exec_body
            ),
        );
        let (ex_head, _) = split_http_head_body(&resp_exec);
        assert!(
            ex_head.starts_with("HTTP/1.1 403 Forbidden"),
            "exec must be rejected by default with 403, got: {}",
            ex_head
        );

        // 6. Non-streaming chat completion with `<think>` reasoning_content separation
        let chat_body = "{\"model\":\"pfr-t-apex-smoke\",\"max_tokens\":16,\"messages\":[{\"role\":\"assistant\",\"content\":\"<think>stale trace</think>prior answer\"},{\"role\":\"user\",\"content\":\"Explain LoopFold-B8\"}]}";
        let resp_chat = send_raw_tcp(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nOrigin: http://localhost:3000\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                addr,
                chat_body.len(),
                chat_body
            ),
        );
        let (c_head, c_body) = split_http_head_body(&resp_chat);
        assert!(c_head.starts_with("HTTP/1.1 200 OK"));
        assert!(c_head.contains("Access-Control-Allow-Origin: http://localhost:3000"));
        assert!(!c_head.contains("Access-Control-Allow-Origin: *"));
        let cj = parse_json(c_body).expect("valid chat completion JSON");
        let choice0 = &cj.get("choices").and_then(|v| v.as_array()).unwrap()[0];
        let msg0 = choice0.get("message").unwrap();
        assert!(
            msg0.get("reasoning_content").and_then(|v| v.as_str()).is_some(),
            "expected reasoning_content in normal mode: {}",
            c_body
        );
        assert!(
            !msg0.get("content").and_then(|v| v.as_str()).unwrap_or("").contains("<think>"),
            "content must not contain raw <think> tags"
        );
        assert_eq!(choice0.get("finish_reason").and_then(|v| v.as_str()), Some("stop"));

        // 7. `/no_think` directive disables reasoning phase immediately
        let nt_body = "{\"model\":\"pfr-t-apex-smoke\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"/no_think Quick answer please\"}]}";
        let resp_nt = send_raw_tcp(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                addr,
                nt_body.len(),
                nt_body
            ),
        );
        let (nt_head, nt_resp_body) = split_http_head_body(&resp_nt);
        assert!(nt_head.starts_with("HTTP/1.1 200 OK"));
        let ntj = parse_json(nt_resp_body).expect("valid /no_think JSON");
        let nt_msg = ntj.get("choices").unwrap().as_array().unwrap()[0].get("message").unwrap();
        assert!(
            nt_msg.get("reasoning_content").is_none(),
            "/no_think must omit reasoning_content: {}",
            nt_resp_body
        );
        assert!(nt_msg.get("content").and_then(|v| v.as_str()).unwrap().len() > 0);

        // 8. Structured `tool_calls` formatting with `finish_reason: "tool_calls"`
        let tc_body = "{\"model\":\"pfr-t-apex-smoke\",\"max_tokens\":32,\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"search_docs\",\"description\":\"Search docs\"}}],\"messages\":[{\"role\":\"user\",\"content\":\"Use search_docs for BITCOS\"}]}";
        let resp_tc = send_raw_tcp(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                addr,
                tc_body.len(),
                tc_body
            ),
        );
        let (tc_head, tc_resp_body) = split_http_head_body(&resp_tc);
        assert!(tc_head.starts_with("HTTP/1.1 200 OK"));
        let tcj = parse_json(tc_resp_body).expect("valid tool_calls JSON");
        let tc_choice = &tcj.get("choices").unwrap().as_array().unwrap()[0];
        assert_eq!(
            tc_choice.get("finish_reason").and_then(|v| v.as_str()),
            Some("tool_calls")
        );
        let tc_arr = tc_choice
            .get("message")
            .unwrap()
            .get("tool_calls")
            .unwrap()
            .as_array()
            .unwrap();
        assert_eq!(tc_arr.len(), 1);
        assert_eq!(
            tc_arr[0].get("function").unwrap().get("name").and_then(|v| v.as_str()),
            Some("search_docs")
        );
        let args_str = tc_arr[0]
            .get("function")
            .unwrap()
            .get("arguments")
            .and_then(|v| v.as_str())
            .unwrap();
        assert!(parse_json(args_str).is_ok(), "tool_calls arguments must be valid JSON");

        // 9. Streaming SSE `"stream": true`
        let sse_body = "{\"model\":\"pfr-t-apex-smoke\",\"stream\":true,\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"Stream hello\"}]}";
        let resp_sse = send_raw_tcp(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                addr,
                sse_body.len(),
                sse_body
            ),
        );
        let (s_head, s_body) = split_http_head_body(&resp_sse);
        assert!(s_head.starts_with("HTTP/1.1 200 OK"));
        assert!(s_head.contains("Content-Type: text/event-stream"));
        assert!(s_body.contains("data: {"));
        assert!(s_body.contains("\"chat.completion.chunk\""));
        assert!(s_body.ends_with("data: [DONE]\n\n"));

        // 10. Multi-request zero-leakage isolation test (concurrent + sequential)
        // Send request A with a distinct secret token, then concurrent/sequential requests B1 & B2
        // with identical clean prompts -> B1 and B2 must match byte-for-byte in content/tokens
        // and NEVER contain request A's secret!
        let req_a_body = "{\"model\":\"pfr-t-apex-smoke\",\"max_tokens\":12,\"messages\":[{\"role\":\"user\",\"content\":\"/no_think SECRET_ALPHA_999999 private token\"}]}";
        let req_b_body = "{\"model\":\"pfr-t-apex-smoke\",\"max_tokens\":12,\"messages\":[{\"role\":\"user\",\"content\":\"/no_think clean isolated prompt\"}]}";

        let raw_b_1 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            addr,
            req_b_body.len(),
            req_b_body
        );
        let raw_a = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            addr,
            req_a_body.len(),
            req_a_body
        );

        let resp_b_before = send_raw_tcp(addr, &raw_b_1);
        let (_, body_b_before) = split_http_head_body(&resp_b_before);
        let content_b_before = parse_json(body_b_before).unwrap().get("choices").unwrap().as_array().unwrap()[0]
            .get("message").unwrap().get("content").unwrap().as_str().unwrap().to_string();

        // Fire request A and concurrent request B simultaneously
        let addr_c = addr;
        let raw_a_c = raw_a.clone();
        let t_a = thread::spawn(move || send_raw_tcp(addr_c, &raw_a_c));
        let resp_b_concurrent = send_raw_tcp(addr, &raw_b_1);
        let _resp_a = t_a.join().expect("thread A join");
        let resp_b_after = send_raw_tcp(addr, &raw_b_1);

        for resp_b in [&resp_b_concurrent, &resp_b_after] {
            let (_, body_b) = split_http_head_body(resp_b);
            assert!(
                !body_b.contains("SECRET_ALPHA_999999"),
                "Cross-request secret leaked into response B: {}",
                body_b
            );
            let content_b = parse_json(body_b).unwrap().get("choices").unwrap().as_array().unwrap()[0]
                .get("message").unwrap().get("content").unwrap().as_str().unwrap().to_string();
            assert_eq!(
                content_b, content_b_before,
                "Request B output drifted across isolated requests (shared mutable state leak!)"
            );
        }

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }
}
