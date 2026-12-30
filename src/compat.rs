use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::{mpsc, oneshot, OwnedMutexGuard};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt;

use crate::acp::AppError;
use crate::pool::{ExposedModel, PoolManager, StickySession};

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn next_id(prefix: &str) -> String {
    let seq = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    format!("{prefix}-{ts:x}{seq:04x}")
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn hash_str(s: &str) -> u64 {
    fnv1a_update(0xcbf29ce484222325, s.as_bytes())
}

fn hash_turn(role: &str, text: &str, media: &[Value]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    h = fnv1a_update(h, role.as_bytes());
    h = fnv1a_update(h, &[0]);
    h = fnv1a_update(h, text.trim().as_bytes());
    for m in media {
        h = fnv1a_update(h, &[1]);
        if let Ok(s) = serde_json::to_string(m) {
            h = fnv1a_update(h, s.as_bytes());
        }
    }
    h
}

fn extract_bearer(headers: &HeaderMap) -> Option<&str> {
    let raw = headers.get(header::AUTHORIZATION)?.to_str().ok()?.trim();
    raw.strip_prefix("Bearer ")
        .or_else(|| raw.strip_prefix("bearer "))
        .or_else(|| raw.strip_prefix("BEARER "))
        .map(str::trim)
}

fn extract_session_key(headers: &HeaderMap) -> Option<String> {
    let raw = headers
        .get("x-session-key")
        .or_else(|| headers.get("x-agy-session-key"))
        .and_then(|v| v.to_str().ok())
        .map(str::trim)?;
    if raw.is_empty() || raw.len() > 128 || raw.chars().any(|c| c.is_control()) {
        return None;
    }
    Some(raw.to_string())
}

fn is_openai_authorized(headers: &HeaderMap, expected: &str) -> bool {
    if let Some(tok) = extract_bearer(headers) {
        if constant_time_eq(tok.as_bytes(), expected.as_bytes()) {
            return true;
        }
    }
    if let Some(tok) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
        if constant_time_eq(tok.trim().as_bytes(), expected.as_bytes()) {
            return true;
        }
    }
    false
}

fn is_gemini_authorized(headers: &HeaderMap, query_key: Option<&str>, expected: &str) -> bool {
    if let Some(tok) = headers.get("x-goog-api-key").and_then(|v| v.to_str().ok()) {
        if constant_time_eq(tok.trim().as_bytes(), expected.as_bytes()) {
            return true;
        }
    }
    if let Some(k) = query_key {
        if constant_time_eq(k.trim().as_bytes(), expected.as_bytes()) {
            return true;
        }
    }
    if let Some(tok) = extract_bearer(headers) {
        if constant_time_eq(tok.as_bytes(), expected.as_bytes()) {
            return true;
        }
    }
    false
}

fn openai_err(
    status: StatusCode,
    message: impl Into<String>,
    err_type: &str,
    code: Option<&str>,
) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": err_type,
                "param": Value::Null,
                "code": code,
            }
        })),
    )
        .into_response()
}

fn openai_from_app_error(e: AppError) -> Response {
    let status = StatusCode::from_u16(e.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let err_type = match status {
        StatusCode::BAD_REQUEST => "invalid_request_error",
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::NOT_FOUND => "not_found_error",
        StatusCode::GATEWAY_TIMEOUT => "timeout_error",
        _ => "server_error",
    };
    openai_err(status, e.message, err_type, None)
}

fn gemini_status_str(status: StatusCode) -> &'static str {
    match status {
        StatusCode::BAD_REQUEST => "INVALID_ARGUMENT",
        StatusCode::UNAUTHORIZED => "UNAUTHENTICATED",
        StatusCode::FORBIDDEN => "PERMISSION_DENIED",
        StatusCode::NOT_FOUND => "NOT_FOUND",
        StatusCode::TOO_MANY_REQUESTS => "RESOURCE_EXHAUSTED",
        StatusCode::GATEWAY_TIMEOUT => "DEADLINE_EXCEEDED",
        StatusCode::SERVICE_UNAVAILABLE => "UNAVAILABLE",
        StatusCode::NOT_IMPLEMENTED => "UNIMPLEMENTED",
        _ => "INTERNAL",
    }
}

fn gemini_err(status: StatusCode, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "code": status.as_u16(),
                "message": message.into(),
                "status": gemini_status_str(status),
            }
        })),
    )
        .into_response()
}

fn gemini_from_app_error(e: AppError) -> Response {
    let status = StatusCode::from_u16(e.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    gemini_err(status, e.message)
}

fn parse_data_url(url: &str) -> Option<(String, String)> {
    let rest = url.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    if !meta.to_lowercase().contains(";base64") {
        return None;
    }
    let mime = meta.split(';').next().unwrap_or("application/octet-stream").trim();
    if mime.is_empty() || data.trim().is_empty() {
        return None;
    }
    Some((mime.to_string(), data.trim().to_string()))
}

fn normalize_effort(raw: Option<&str>) -> Option<String> {
    let s = raw?.trim().to_lowercase();
    if s.is_empty() {
        return None;
    }
    let mapped = match s.as_str() {
        "minimal" | "none" | "low" => "low",
        "medium" => "medium",
        "high" => "high",
        "xhigh" | "extra" | "max" => "xhigh",
        other => other,
    };
    Some(mapped.to_string())
}

fn budget_to_effort(budget: i64) -> Option<String> {
    let level = if budget <= 2048 {
        "low"
    } else if budget <= 8192 {
        "medium"
    } else if budget <= 24576 {
        "high"
    } else {
        "xhigh"
    };
    Some(level.to_string())
}

#[derive(Debug, Clone, Copy)]
struct UsageStats {
    prompt_tokens: u64,
    uncached_tokens: u64,
    cached_tokens: u64,
    completion_tokens: u64,
    reasoning_tokens: u64,
    total_tokens: u64,
}

fn extract_usage_stats(
    usage: Option<&Value>,
    prompt_chars: usize,
    completion_chars: usize,
) -> UsageStats {
    if let Some(obj) = usage.and_then(Value::as_object) {
        let raw_in = obj
            .get("inputTokens")
            .or_else(|| obj.get("input_tokens"))
            .or_else(|| obj.get("promptTokens"))
            .or_else(|| obj.get("prompt_tokens"))
            .or_else(|| obj.get("promptTokenCount"))
            .and_then(Value::as_u64);
        let cached = obj
            .get("cachedReadTokens")
            .or_else(|| obj.get("cached_read_tokens"))
            .or_else(|| obj.get("cachedTokens"))
            .or_else(|| obj.get("cached_tokens"))
            .or_else(|| obj.get("cachedContentTokenCount"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let out = obj
            .get("outputTokens")
            .or_else(|| obj.get("output_tokens"))
            .or_else(|| obj.get("completionTokens"))
            .or_else(|| obj.get("completion_tokens"))
            .or_else(|| obj.get("candidatesTokenCount"))
            .and_then(Value::as_u64);
        let thought = obj
            .get("thoughtTokens")
            .or_else(|| obj.get("thought_tokens"))
            .or_else(|| obj.get("thoughtsTokenCount"))
            .or_else(|| obj.get("reasoning_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let total_opt = obj
            .get("totalTokens")
            .or_else(|| obj.get("total_tokens"))
            .or_else(|| obj.get("totalTokenCount"))
            .and_then(Value::as_u64);

        if raw_in.is_some() || out.is_some() || total_opt.is_some() || cached > 0 {
            let ri = raw_in.unwrap_or(0);
            let c = out.unwrap_or(0);
            // In Antigravity ACP 1.6.6, inputTokens is uncached input and totalTokens = inputTokens + cachedReadTokens + outputTokens.
            let (prompt_tokens, uncached_tokens) = if cached > 0 {
                let sum_matches_total = total_opt
                    .map(|t| t >= ri.saturating_add(cached))
                    .unwrap_or(true);
                if sum_matches_total {
                    (ri.saturating_add(cached), ri)
                } else {
                    (ri, ri.saturating_sub(cached))
                }
            } else {
                (ri, ri)
            };
            let total_tokens = total_opt.unwrap_or(prompt_tokens.saturating_add(c));
            return UsageStats {
                prompt_tokens,
                uncached_tokens,
                cached_tokens: cached,
                completion_tokens: c,
                reasoning_tokens: thought,
                total_tokens,
            };
        }
    }
    let p = if prompt_chars == 0 {
        0
    } else {
        (prompt_chars as u64).div_ceil(4)
    };
    let c = if completion_chars == 0 {
        0
    } else {
        (completion_chars as u64).div_ceil(4)
    };
    UsageStats {
        prompt_tokens: p,
        uncached_tokens: p,
        cached_tokens: 0,
        completion_tokens: c,
        reasoning_tokens: 0,
        total_tokens: p + c,
    }
}

fn openai_usage_json(u: &UsageStats) -> Value {
    json!({
        "prompt_tokens": u.prompt_tokens,
        "completion_tokens": u.completion_tokens,
        "total_tokens": u.total_tokens,
        "prompt_tokens_details": {
            "cached_tokens": u.cached_tokens,
        },
        "completion_tokens_details": {
            "reasoning_tokens": u.reasoning_tokens,
        },
    })
}

fn gemini_usage_json(u: &UsageStats) -> Value {
    let candidates = u.completion_tokens.saturating_sub(u.reasoning_tokens);
    let mut obj = serde_json::Map::new();
    obj.insert("promptTokenCount".to_string(), json!(u.prompt_tokens));
    obj.insert("candidatesTokenCount".to_string(), json!(candidates));
    if u.reasoning_tokens > 0 {
        obj.insert("thoughtsTokenCount".to_string(), json!(u.reasoning_tokens));
    }
    if u.cached_tokens > 0 {
        obj.insert(
            "cachedContentTokenCount".to_string(),
            json!(u.cached_tokens),
        );
    }
    obj.insert("totalTokenCount".to_string(), json!(u.total_tokens));
    Value::Object(obj)
}

fn log_compat_usage(api: &str, profile: &str, model: &str, mode: &str, u: &UsageStats) {
    let hit_pct = if u.prompt_tokens > 0 {
        (u.cached_tokens as f64 / u.prompt_tokens as f64) * 100.0
    } else {
        0.0
    };
    tracing::info!(
        "[compat] api={api} profile={profile} model={model} mode={mode} prompt={} cached={} ({hit_pct:.1}%) uncached={} out={} thought={}",
        u.prompt_tokens,
        u.cached_tokens,
        u.uncached_tokens,
        u.completion_tokens,
        u.reasoning_tokens
    );
}

fn map_openai_finish_reason(stop_reason: Option<&str>) -> &'static str {
    match stop_reason.unwrap_or("").to_lowercase().as_str() {
        "max_tokens" | "length" => "length",
        "refusal" | "content_filter" | "safety" => "content_filter",
        _ => "stop",
    }
}

fn map_gemini_finish_reason(stop_reason: Option<&str>) -> &'static str {
    match stop_reason.unwrap_or("").to_lowercase().as_str() {
        "max_tokens" | "length" => "MAX_TOKENS",
        "refusal" | "content_filter" | "safety" => "SAFETY",
        _ => "STOP",
    }
}

fn exposed_to_openai_json(m: &ExposedModel, created: u64) -> Value {
    json!({
        "id": m.id,
        "object": "model",
        "created": created,
        "owned_by": m.owned_by,
    })
}

fn exposed_to_gemini_json(m: &ExposedModel) -> Value {
    let desc = m.description.clone().unwrap_or_else(|| match m.profile {
        Some(ref p) => format!("AGY ACP model {} on profile {}", m.model_value, p),
        None => format!("AGY ACP model {}", m.model_value),
    });
    json!({
        "name": format!("models/{}", m.id),
        "baseModelId": m.id,
        "version": "1.0",
        "displayName": m.display_name,
        "description": desc,
        "inputTokenLimit": 1048576,
        "outputTokenLimit": 65536,
        "supportedGenerationMethods": ["generateContent", "streamGenerateContent", "countTokens"],
    })
}

fn is_truthy_param(v: Option<&str>) -> bool {
    matches!(
        v.map(str::trim).map(str::to_lowercase).as_deref(),
        Some("1" | "true" | "yes")
    )
}

// ============================
// Conversation & Sticky Helper
// ============================

struct ConvTurn {
    role: String,
    text: String,
    media: Vec<Value>,
    hash: u64,
}

struct ParsedConversation {
    system_text: String,
    system_hash: u64,
    turns: Vec<ConvTurn>,
    format_suffix: Option<String>,
}

impl ParsedConversation {
    fn build_blocks_slice(
        &self,
        include_system: bool,
        start_idx: usize,
    ) -> Result<(Vec<Value>, usize), AppError> {
        let slice = &self.turns[start_idx..];
        let mut prompt = String::new();
        let mut media_blocks = Vec::new();

        if include_system && !self.system_text.trim().is_empty() {
            prompt.push_str("<system_instructions>\n");
            prompt.push_str(&self.system_text);
            prompt.push_str("\n</system_instructions>\n\n");
        }

        for t in slice {
            media_blocks.extend(t.media.iter().cloned());
        }

        if slice.len() == 1 && slice[0].role == "user" {
            prompt.push_str(&slice[0].text);
        } else if !slice.is_empty() {
            let last_is_user = slice.last().map(|t| t.role == "user").unwrap_or(false);
            if last_is_user && slice.len() > 1 {
                prompt.push_str("[Conversation History]\n");
                for t in &slice[..slice.len() - 1] {
                    let label = match t.role.as_str() {
                        "assistant" => "Assistant",
                        "tool" => "Tool",
                        _ => "User",
                    };
                    prompt.push_str(label);
                    prompt.push_str(": ");
                    prompt.push_str(&t.text);
                    prompt.push_str("\n\n");
                }
                prompt.push_str("[Current User Message]\n");
                prompt.push_str(&slice[slice.len() - 1].text);
            } else {
                for t in slice {
                    let label = match t.role.as_str() {
                        "assistant" => "Assistant",
                        "tool" => "Tool",
                        _ => "User",
                    };
                    prompt.push_str(label);
                    prompt.push_str(": ");
                    prompt.push_str(&t.text);
                    prompt.push_str("\n\n");
                }
            }
        }

        if let Some(ref suffix) = self.format_suffix {
            prompt.push_str(suffix);
        }

        let prompt_chars = prompt.chars().count();
        let mut blocks = Vec::with_capacity(1 + media_blocks.len());
        if !prompt.trim().is_empty() || media_blocks.is_empty() {
            blocks.push(json!({"type": "text", "text": prompt}));
        }
        blocks.extend(media_blocks);
        if blocks.is_empty() {
            return Err(AppError::new(400, "request contains no text or media content"));
        }
        Ok((blocks, prompt_chars))
    }

    fn turn_hashes(&self) -> Vec<u64> {
        self.turns.iter().map(|t| t.hash).collect()
    }
}

struct ExecutionPlan {
    prompt_blocks: Vec<Value>,
    prompt_chars: usize,
    existing_session_id: Option<String>,
    auto_close: bool,
    cache_mode: &'static str,
    sticky_key: Option<String>,
    sticky_guard: Option<OwnedMutexGuard<()>>,
    resolved_profile: String,
    model_value: String,
    effort: Option<String>,
    system_hash: u64,
    incoming_turn_hashes: Vec<u64>,
}

async fn prepare_execution_plan(
    pool: &Arc<PoolManager>,
    conv: &ParsedConversation,
    profile_opt: Option<&str>,
    model_value: &str,
    effort: Option<&str>,
    session_key: Option<String>,
) -> Result<ExecutionPlan, AppError> {
    let resolved_profile = pool.resolved_profile_name(profile_opt).await?;
    let incoming_hashes = conv.turn_hashes();

    let Some(key) = session_key else {
        let (prompt_blocks, prompt_chars) = conv.build_blocks_slice(true, 0)?;
        return Ok(ExecutionPlan {
            prompt_blocks,
            prompt_chars,
            existing_session_id: None,
            auto_close: true,
            cache_mode: "ephemeral",
            sticky_key: None,
            sticky_guard: None,
            resolved_profile,
            model_value: model_value.to_string(),
            effort: effort.map(ToString::to_string),
            system_hash: conv.system_hash,
            incoming_turn_hashes: incoming_hashes,
        });
    };

    let lock = pool.sticky_lock(&key).await;
    let guard = lock.lock_owned().await;

    if let Some(existing) = pool.get_sticky(&key).await {
        let prefix_len = existing.turn_hashes.len();
        let config_matches = existing.profile == resolved_profile
            && existing.model_value == model_value
            && existing.effort.as_deref() == effort
            && existing.system_hash == conv.system_hash
            && existing.last_used.elapsed() < pool.sticky_ttl;
        let prefix_matches = config_matches
            && incoming_hashes.len() > prefix_len
            && incoming_hashes[..prefix_len] == existing.turn_hashes[..];

        if prefix_matches {
            let (prompt_blocks, prompt_chars) = conv.build_blocks_slice(false, prefix_len)?;
            return Ok(ExecutionPlan {
                prompt_blocks,
                prompt_chars,
                existing_session_id: Some(existing.session_id),
                auto_close: false,
                cache_mode: "sticky-hit",
                sticky_key: Some(key),
                sticky_guard: Some(guard),
                resolved_profile,
                model_value: model_value.to_string(),
                effort: effort.map(ToString::to_string),
                system_hash: conv.system_hash,
                incoming_turn_hashes: incoming_hashes,
            });
        }
        // Prefix diverged or config changed or TTL expired -> close stale sticky session cleanly
        pool.evict_sticky(&key).await;
    }

    let (prompt_blocks, prompt_chars) = conv.build_blocks_slice(true, 0)?;
    Ok(ExecutionPlan {
        prompt_blocks,
        prompt_chars,
        existing_session_id: None,
        auto_close: false,
        cache_mode: "sticky-new",
        sticky_key: Some(key),
        sticky_guard: Some(guard),
        resolved_profile,
        model_value: model_value.to_string(),
        effort: effort.map(ToString::to_string),
        system_hash: conv.system_hash,
        incoming_turn_hashes: incoming_hashes,
    })
}

async fn commit_sticky_success(pool: &Arc<PoolManager>, plan: &ExecutionPlan, val: &Value) {
    let Some(ref key) = plan.sticky_key else {
        return;
    };
    let Some(sid) = val.get("sessionId").and_then(Value::as_str) else {
        return;
    };
    let reply_text = val.get("text").and_then(Value::as_str).unwrap_or("");
    let mut hashes = plan.incoming_turn_hashes.clone();
    hashes.push(hash_turn("assistant", reply_text, &[]));
    pool.put_sticky(
        key.clone(),
        StickySession {
            session_id: sid.to_string(),
            profile: plan.resolved_profile.clone(),
            model_value: plan.model_value.clone(),
            effort: plan.effort.clone(),
            system_hash: plan.system_hash,
            turn_hashes: hashes,
            last_used: Instant::now(),
        },
    )
    .await;
}

async fn cleanup_sticky_failure(
    pool: &Arc<PoolManager>,
    plan: &ExecutionPlan,
    created_sid: Option<String>,
) {
    if let Some(ref key) = plan.sticky_key {
        pool.evict_sticky(key).await;
    }
    if let Some(sid) = created_sid {
        pool.close_session(&sid, Some(&plan.resolved_profile)).await;
    }
}

fn attach_cache_mode_header(resp: &mut Response, mode: &'static str) {
    if let Ok(v) = HeaderValue::from_str(mode) {
        resp.headers_mut().insert("x-agy-cache-mode", v);
    }
}

#[derive(Deserialize, Default)]
pub struct ModelsQuery {
    pub refresh: Option<String>,
    pub key: Option<String>,
}

#[derive(Deserialize, Default)]
pub struct GeminiActionQuery {
    pub key: Option<String>,
    pub alt: Option<String>,
}

// ============================
// OpenAI-Compatible Endpoints
// ============================

pub async fn openai_list_models(
    State(pool): State<Arc<PoolManager>>,
    headers: HeaderMap,
    Query(q): Query<ModelsQuery>,
) -> Response {
    if !is_openai_authorized(&headers, &pool.base_cfg.api_token) {
        return openai_err(
            StatusCode::UNAUTHORIZED,
            "Invalid API key provided.",
            "authentication_error",
            Some("invalid_api_key"),
        );
    }
    let models = pool
        .list_exposed_models(is_truthy_param(q.refresh.as_deref()))
        .await;
    let created = now_secs();
    let data: Vec<Value> = models
        .iter()
        .map(|m| exposed_to_openai_json(m, created))
        .collect();
    Json(json!({
        "object": "list",
        "data": data,
    }))
    .into_response()
}

pub async fn openai_get_model(
    State(pool): State<Arc<PoolManager>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if !is_openai_authorized(&headers, &pool.base_cfg.api_token) {
        return openai_err(
            StatusCode::UNAUTHORIZED,
            "Invalid API key provided.",
            "authentication_error",
            Some("invalid_api_key"),
        );
    }
    let models = pool.list_exposed_models(false).await;
    let needle = id.trim();
    if let Some(m) = models.iter().find(|m| m.id == needle) {
        return Json(exposed_to_openai_json(m, now_secs())).into_response();
    }
    if let Ok((prof, model_val, canonical)) = pool.resolve_compat_model(needle).await {
        if let Some(m) = models
            .iter()
            .find(|m| m.id == canonical || (m.profile == prof && m.model_value == model_val))
        {
            return Json(exposed_to_openai_json(m, now_secs())).into_response();
        }
    }
    openai_err(
        StatusCode::NOT_FOUND,
        format!("The model '{needle}' does not exist"),
        "invalid_request_error",
        Some("model_not_found"),
    )
}

#[derive(Deserialize)]
pub struct OpenAiStreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize)]
pub struct OpenAiChatRequest {
    model: Option<String>,
    messages: Option<Vec<Value>>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<OpenAiStreamOptions>,
    reasoning_effort: Option<String>,
    response_format: Option<Value>,
    #[serde(rename = "timeoutMs")]
    timeout_ms: Option<u64>,
}

fn parse_openai_conversation(
    messages: &[Value],
    response_format: Option<&Value>,
) -> Result<ParsedConversation, AppError> {
    if messages.is_empty() {
        return Err(AppError::new(400, "messages must be a non-empty array"));
    }

    let mut system_parts: Vec<String> = Vec::new();
    let mut turns: Vec<ConvTurn> = Vec::new();

    for msg in messages {
        let Some(obj) = msg.as_object() else {
            continue;
        };
        let raw_role = obj
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user")
            .trim()
            .to_lowercase();
        let mut text_buf = String::new();
        let mut media_buf = Vec::new();

        if let Some(content) = obj.get("content") {
            match content {
                Value::String(s) => text_buf.push_str(s),
                Value::Array(parts) => {
                    for part in parts {
                        let Some(po) = part.as_object() else {
                            continue;
                        };
                        let ptype = po.get("type").and_then(Value::as_str).unwrap_or("");
                        match ptype {
                            "text" | "input_text" => {
                                if let Some(t) = po.get("text").and_then(Value::as_str) {
                                    if !text_buf.is_empty() {
                                        text_buf.push('\n');
                                    }
                                    text_buf.push_str(t);
                                }
                            }
                            "image_url" | "input_image" => {
                                let url = po
                                    .get("image_url")
                                    .and_then(|v| {
                                        v.as_str()
                                            .or_else(|| v.get("url").and_then(Value::as_str))
                                    })
                                    .or_else(|| po.get("url").and_then(Value::as_str));
                                if let Some(u) = url {
                                    if let Some((mime, b64)) = parse_data_url(u) {
                                        media_buf.push(json!({
                                            "type": "image",
                                            "data": b64,
                                            "mimeType": mime,
                                        }));
                                    } else {
                                        if !text_buf.is_empty() {
                                            text_buf.push('\n');
                                        }
                                        text_buf.push_str(&format!("[Image URL: {u}]"));
                                    }
                                }
                            }
                            "input_audio" => {
                                if let Some(audio) = po.get("input_audio").and_then(Value::as_object)
                                {
                                    if let Some(data) = audio.get("data").and_then(Value::as_str) {
                                        let fmt = audio
                                            .get("format")
                                            .and_then(Value::as_str)
                                            .unwrap_or("wav");
                                        media_buf.push(json!({
                                            "type": "audio",
                                            "data": data,
                                            "mimeType": format!("audio/{fmt}"),
                                        }));
                                    }
                                }
                            }
                            _ => {
                                if let Some(t) = po.get("text").and_then(Value::as_str) {
                                    if !text_buf.is_empty() {
                                        text_buf.push('\n');
                                    }
                                    text_buf.push_str(t);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if raw_role == "system" || raw_role == "developer" {
            if !text_buf.trim().is_empty() {
                system_parts.push(text_buf);
            }
        } else {
            let norm_role = match raw_role.as_str() {
                "assistant" | "model" => "assistant".to_string(),
                "tool" => "tool".to_string(),
                _ => "user".to_string(),
            };
            let h = hash_turn(&norm_role, &text_buf, &media_buf);
            turns.push(ConvTurn {
                role: norm_role,
                text: text_buf,
                media: media_buf,
                hash: h,
            });
        }
    }

    let format_suffix = response_format.and_then(Value::as_object).and_then(|rf| {
        let rf_type = rf.get("type").and_then(Value::as_str).unwrap_or("");
        if rf_type == "json_object" {
            Some("\n\n[Output Format Requirement]\nRespond with a single valid JSON object only, with no markdown code fences or extra commentary.".to_string())
        } else if rf_type == "json_schema" {
            let schema_str = rf
                .get("json_schema")
                .map(|v| serde_json::to_string(v).unwrap_or_default())
                .unwrap_or_default();
            Some(format!(
                "\n\n[Output Format Requirement]\nRespond strictly with valid JSON matching this schema (no markdown code fences or extra text): {schema_str}"
            ))
        } else {
            None
        }
    });

    let system_text = system_parts.join("\n\n");
    let system_hash = hash_str(system_text.trim());
    Ok(ParsedConversation {
        system_text,
        system_hash,
        turns,
        format_suffix,
    })
}

pub async fn openai_chat_completions(
    State(pool): State<Arc<PoolManager>>,
    headers: HeaderMap,
    Json(body): Json<OpenAiChatRequest>,
) -> Response {
    if !is_openai_authorized(&headers, &pool.base_cfg.api_token) {
        return openai_err(
            StatusCode::UNAUTHORIZED,
            "Invalid API key provided.",
            "authentication_error",
            Some("invalid_api_key"),
        );
    }

    let raw_model = body.model.as_deref().unwrap_or("").trim();
    if raw_model.is_empty() {
        return openai_err(
            StatusCode::BAD_REQUEST,
            "model is required",
            "invalid_request_error",
            Some("invalid_model"),
        );
    }

    let Some(ref messages) = body.messages else {
        return openai_err(
            StatusCode::BAD_REQUEST,
            "messages is required",
            "invalid_request_error",
            None,
        );
    };

    let conv = match parse_openai_conversation(messages, body.response_format.as_ref()) {
        Ok(c) => c,
        Err(e) => return openai_from_app_error(e),
    };

    let (profile_opt, model_value, canonical_model) = match pool.resolve_compat_model(raw_model).await
    {
        Ok(v) => v,
        Err(e) => return openai_from_app_error(e),
    };

    let effort = normalize_effort(body.reasoning_effort.as_deref());
    let session_key = extract_session_key(&headers);
    let plan = match prepare_execution_plan(
        &pool,
        &conv,
        profile_opt.as_deref(),
        &model_value,
        effort.as_deref(),
        session_key,
    )
    .await
    {
        Ok(p) => p,
        Err(e) => return openai_from_app_error(e),
    };

    let completion_id = next_id("chatcmpl");
    let created = now_secs();
    let cache_mode = plan.cache_mode;

    if body.stream {
        let include_usage = body
            .stream_options
            .as_ref()
            .map(|o| o.include_usage)
            .unwrap_or(false);
        let (out_tx, out_rx) = mpsc::unbounded_channel::<String>();
        let (emit_tx, mut emit_rx) = mpsc::unbounded_channel::<(String, Value)>();
        let (sid_tx, mut sid_rx) = oneshot::channel::<String>();

        let pool_c = pool.clone();
        let model_for_stream = canonical_model.clone();
        let cid = completion_id.clone();

        tokio::spawn(async move {
            let _sticky_guard_holder = plan.sticky_guard;
            let plan_meta = ExecutionPlan {
                prompt_blocks: Vec::new(),
                prompt_chars: plan.prompt_chars,
                existing_session_id: plan.existing_session_id.clone(),
                auto_close: plan.auto_close,
                cache_mode: plan.cache_mode,
                sticky_key: plan.sticky_key.clone(),
                sticky_guard: None,
                resolved_profile: plan.resolved_profile.clone(),
                model_value: plan.model_value.clone(),
                effort: plan.effort.clone(),
                system_hash: plan.system_hash,
                incoming_turn_hashes: plan.incoming_turn_hashes,
            };

            let init_chunk = json!({
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_for_stream,
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": Value::Null,
                }]
            });
            if out_tx.send(init_chunk.to_string()).is_err() {
                return;
            }

            let out_tx_fwd = out_tx.clone();
            let cid_fwd = cid.clone();
            let model_fwd = model_for_stream.clone();
            let forwarder = tokio::spawn(async move {
                while let Some((ev, payload)) = emit_rx.recv().await {
                    let delta = match ev.as_str() {
                        "text" => {
                            let t = payload.get("text").and_then(Value::as_str).unwrap_or("");
                            if t.is_empty() {
                                continue;
                            }
                            json!({"content": t})
                        }
                        "thought" => {
                            let t = payload.get("text").and_then(Value::as_str).unwrap_or("");
                            if t.is_empty() {
                                continue;
                            }
                            json!({"reasoning_content": t})
                        }
                        _ => continue,
                    };
                    let chunk = json!({
                        "id": cid_fwd,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_fwd,
                        "choices": [{
                            "index": 0,
                            "delta": delta,
                            "finish_reason": Value::Null,
                        }]
                    });
                    if out_tx_fwd.send(chunk.to_string()).is_err() {
                        break;
                    }
                }
            });

            let ask_fut = pool_c.ask_compat(
                plan.prompt_blocks,
                Some(plan_meta.resolved_profile.clone()),
                plan_meta.model_value.clone(),
                plan_meta.effort.clone(),
                plan_meta.existing_session_id.clone(),
                plan_meta.auto_close,
                body.timeout_ms,
                Some(emit_tx),
                Some(sid_tx),
            );
            tokio::pin!(ask_fut);

            let res = tokio::select! {
                r = &mut ask_fut => r,
                _ = out_tx.closed() => {
                    forwarder.abort();
                    let created_sid = sid_rx.try_recv().ok();
                    cleanup_sticky_failure(&pool_c, &plan_meta, created_sid).await;
                    return;
                }
            };

            let _ = forwarder.await;

            match res {
                Ok(val) => {
                    commit_sticky_success(&pool_c, &plan_meta, &val).await;
                    let finish_reason = map_openai_finish_reason(
                        val.get("stopReason").and_then(Value::as_str),
                    );
                    let comp_chars = val
                        .get("text")
                        .and_then(Value::as_str)
                        .map(|s| s.chars().count())
                        .unwrap_or(0)
                        + val
                            .get("thought")
                            .and_then(Value::as_str)
                            .map(|s| s.chars().count())
                            .unwrap_or(0);
                    let usage_stats =
                        extract_usage_stats(val.get("usage"), plan_meta.prompt_chars, comp_chars);
                    log_compat_usage(
                        "openai-sse",
                        &plan_meta.resolved_profile,
                        &plan_meta.model_value,
                        plan_meta.cache_mode,
                        &usage_stats,
                    );

                    let final_chunk = json!({
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_for_stream,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason,
                        }]
                    });
                    let _ = out_tx.send(final_chunk.to_string());

                    if include_usage {
                        let usage_chunk = json!({
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_for_stream,
                            "choices": [],
                            "usage": openai_usage_json(&usage_stats),
                        });
                        let _ = out_tx.send(usage_chunk.to_string());
                    }
                    let _ = out_tx.send("[DONE]".to_string());
                }
                Err(e) => {
                    let created_sid = sid_rx.try_recv().ok();
                    cleanup_sticky_failure(&pool_c, &plan_meta, created_sid).await;
                    let err_payload = json!({
                        "error": {
                            "message": e.message,
                            "type": "server_error",
                            "code": Value::Null,
                        }
                    });
                    let _ = out_tx.send(err_payload.to_string());
                    let _ = out_tx.send("[DONE]".to_string());
                }
            }
        });

        let stream = UnboundedReceiverStream::new(out_rx)
            .map(|data| Ok::<Event, Infallible>(Event::default().data(data)));
        let mut resp = Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
        resp.headers_mut()
            .insert("x-accel-buffering", "no".parse().unwrap());
        attach_cache_mode_header(&mut resp, cache_mode);
        return resp;
    }

    let (sid_tx, mut sid_rx) = oneshot::channel::<String>();
    let res = pool
        .ask_compat(
            plan.prompt_blocks.clone(),
            Some(plan.resolved_profile.clone()),
            plan.model_value.clone(),
            plan.effort.clone(),
            plan.existing_session_id.clone(),
            plan.auto_close,
            body.timeout_ms,
            None,
            Some(sid_tx),
        )
        .await;

    match res {
        Ok(val) => {
            commit_sticky_success(&pool, &plan, &val).await;
            let text = val.get("text").and_then(Value::as_str).unwrap_or("");
            let thought = val.get("thought").and_then(Value::as_str).unwrap_or("");
            let finish_reason =
                map_openai_finish_reason(val.get("stopReason").and_then(Value::as_str));
            let comp_chars = text.chars().count() + thought.chars().count();
            let usage_stats = extract_usage_stats(val.get("usage"), plan.prompt_chars, comp_chars);
            log_compat_usage(
                "openai",
                &plan.resolved_profile,
                &plan.model_value,
                plan.cache_mode,
                &usage_stats,
            );

            let mut msg_obj = serde_json::Map::new();
            msg_obj.insert("role".to_string(), json!("assistant"));
            msg_obj.insert("content".to_string(), json!(text));
            if !thought.is_empty() {
                msg_obj.insert("reasoning_content".to_string(), json!(thought));
            }

            let mut resp = Json(json!({
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": canonical_model,
                "choices": [{
                    "index": 0,
                    "message": Value::Object(msg_obj),
                    "finish_reason": finish_reason,
                }],
                "usage": openai_usage_json(&usage_stats),
            }))
            .into_response();
            attach_cache_mode_header(&mut resp, cache_mode);
            resp
        }
        Err(e) => {
            let created_sid = sid_rx.try_recv().ok();
            cleanup_sticky_failure(&pool, &plan, created_sid).await;
            openai_from_app_error(e)
        }
    }
}

// ============================
// Gemini-Compatible Endpoints
// ============================

pub async fn gemini_list_models(
    State(pool): State<Arc<PoolManager>>,
    headers: HeaderMap,
    Query(q): Query<ModelsQuery>,
) -> Response {
    if !is_gemini_authorized(&headers, q.key.as_deref(), &pool.base_cfg.api_token) {
        return gemini_err(StatusCode::UNAUTHORIZED, "API key not valid.");
    }
    let models = pool
        .list_exposed_models(is_truthy_param(q.refresh.as_deref()))
        .await;
    let items: Vec<Value> = models.iter().map(exposed_to_gemini_json).collect();
    Json(json!({ "models": items })).into_response()
}

pub async fn gemini_get_model(
    State(pool): State<Arc<PoolManager>>,
    headers: HeaderMap,
    AxumPath(model): AxumPath<String>,
    Query(q): Query<ModelsQuery>,
) -> Response {
    if !is_gemini_authorized(&headers, q.key.as_deref(), &pool.base_cfg.api_token) {
        return gemini_err(StatusCode::UNAUTHORIZED, "API key not valid.");
    }
    let models = pool.list_exposed_models(false).await;
    let needle = model.trim().strip_prefix("models/").unwrap_or(model.trim());
    if let Some(m) = models.iter().find(|m| m.id == needle) {
        return Json(exposed_to_gemini_json(m)).into_response();
    }
    if let Ok((prof, model_val, canonical)) = pool.resolve_compat_model(needle).await {
        if let Some(m) = models
            .iter()
            .find(|m| m.id == canonical || (m.profile == prof && m.model_value == model_val))
        {
            return Json(exposed_to_gemini_json(m)).into_response();
        }
    }
    gemini_err(
        StatusCode::NOT_FOUND,
        format!("models/{needle} is not found."),
    )
}

fn extract_gemini_parts(parts: &[Value], text_out: &mut String, media_out: &mut Vec<Value>) {
    for part in parts {
        let Some(po) = part.as_object() else {
            continue;
        };
        if let Some(t) = po.get("text").and_then(Value::as_str) {
            if !text_out.is_empty() {
                text_out.push('\n');
            }
            text_out.push_str(t);
        }
        if let Some(inline) = po
            .get("inlineData")
            .or_else(|| po.get("inline_data"))
            .and_then(Value::as_object)
        {
            let mime = inline
                .get("mimeType")
                .or_else(|| inline.get("mime_type"))
                .and_then(Value::as_str)
                .unwrap_or("application/octet-stream");
            if let Some(data) = inline.get("data").and_then(Value::as_str) {
                if mime.starts_with("image/") {
                    media_out.push(json!({
                        "type": "image",
                        "data": data,
                        "mimeType": mime,
                    }));
                } else if mime.starts_with("audio/") {
                    media_out.push(json!({
                        "type": "audio",
                        "data": data,
                        "mimeType": mime,
                    }));
                }
            }
        }
        if let Some(file_data) = po
            .get("fileData")
            .or_else(|| po.get("file_data"))
            .and_then(Value::as_object)
        {
            if let Some(uri) = file_data
                .get("fileUri")
                .or_else(|| file_data.get("file_uri"))
                .and_then(Value::as_str)
            {
                if !text_out.is_empty() {
                    text_out.push('\n');
                }
                text_out.push_str(&format!("[File URI: {uri}]"));
            }
        }
    }
}

struct ParsedGeminiRequest {
    conv: ParsedConversation,
    effort: Option<String>,
    include_thoughts: bool,
}

fn parse_gemini_request(body: &Value) -> Result<ParsedGeminiRequest, AppError> {
    let Some(obj) = body.as_object() else {
        return Err(AppError::new(400, "Request body must be a JSON object"));
    };

    let mut sys_text = String::new();
    let mut sys_media = Vec::new();

    if let Some(sys) = obj
        .get("systemInstruction")
        .or_else(|| obj.get("system_instruction"))
    {
        if let Some(parts) = sys.get("parts").and_then(Value::as_array) {
            extract_gemini_parts(parts, &mut sys_text, &mut sys_media);
        } else if let Some(s) = sys.as_str() {
            sys_text.push_str(s);
        }
    }

    let contents = obj
        .get("contents")
        .and_then(Value::as_array)
        .ok_or_else(|| AppError::new(400, "contents must be a non-empty array"))?;
    if contents.is_empty() {
        return Err(AppError::new(400, "contents must be a non-empty array"));
    }

    let mut turns: Vec<ConvTurn> = Vec::new();
    for (idx, item) in contents.iter().enumerate() {
        let Some(co) = item.as_object() else {
            continue;
        };
        let raw_role = co
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user")
            .trim()
            .to_lowercase();
        let norm_role = if raw_role == "model" || raw_role == "assistant" {
            "assistant".to_string()
        } else {
            "user".to_string()
        };
        let mut t = String::new();
        let mut media = Vec::new();
        if idx == 0 && !sys_media.is_empty() {
            media.extend(sys_media.drain(..));
        }
        if let Some(parts) = co.get("parts").and_then(Value::as_array) {
            extract_gemini_parts(parts, &mut t, &mut media);
        } else if let Some(s) = co.get("text").and_then(Value::as_str) {
            t.push_str(s);
        }
        let h = hash_turn(&norm_role, &t, &media);
        turns.push(ConvTurn {
            role: norm_role,
            text: t,
            media,
            hash: h,
        });
    }

    let mut format_suffix = None;
    let mut effort = None;
    let mut include_thoughts = false;
    if let Some(gc) = obj
        .get("generationConfig")
        .or_else(|| obj.get("generation_config"))
        .and_then(Value::as_object)
    {
        let resp_mime = gc
            .get("responseMimeType")
            .or_else(|| gc.get("response_mime_type"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let resp_schema = gc
            .get("responseSchema")
            .or_else(|| gc.get("response_schema"));
        if resp_mime.eq_ignore_ascii_case("application/json") {
            if let Some(schema) = resp_schema {
                let schema_str = serde_json::to_string(schema).unwrap_or_default();
                format_suffix = Some(format!(
                    "\n\n[Output Format Requirement]\nRespond strictly with valid JSON matching this schema (no markdown code fences or extra text): {schema_str}"
                ));
            } else {
                format_suffix = Some("\n\n[Output Format Requirement]\nRespond with valid JSON only, with no markdown code fences or extra commentary.".to_string());
            }
        }

        if let Some(tc) = gc
            .get("thinkingConfig")
            .or_else(|| gc.get("thinking_config"))
            .and_then(Value::as_object)
        {
            include_thoughts = tc
                .get("includeThoughts")
                .or_else(|| tc.get("include_thoughts"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if let Some(lvl) = tc
                .get("thinkingLevel")
                .or_else(|| tc.get("thinking_level"))
                .and_then(Value::as_str)
            {
                effort = normalize_effort(Some(lvl));
            } else if let Some(budget) = tc
                .get("thinkingBudget")
                .or_else(|| tc.get("thinking_budget"))
                .and_then(Value::as_i64)
            {
                effort = budget_to_effort(budget);
            }
        }
    }

    let system_hash = hash_str(sys_text.trim());
    Ok(ParsedGeminiRequest {
        conv: ParsedConversation {
            system_text: sys_text,
            system_hash,
            turns,
            format_suffix,
        },
        effort,
        include_thoughts,
    })
}

pub async fn gemini_model_action(
    State(pool): State<Arc<PoolManager>>,
    headers: HeaderMap,
    AxumPath(model_action): AxumPath<String>,
    Query(q): Query<GeminiActionQuery>,
    Json(body): Json<Value>,
) -> Response {
    if !is_gemini_authorized(&headers, q.key.as_deref(), &pool.base_cfg.api_token) {
        return gemini_err(StatusCode::UNAUTHORIZED, "API key not valid.");
    }

    let Some((raw_model, action)) = model_action.rsplit_once(':') else {
        return gemini_err(
            StatusCode::BAD_REQUEST,
            "Expected path format /v1beta/models/{model}:generateContent or :streamGenerateContent",
        );
    };

    if action == "countTokens" {
        let parsed = match parse_gemini_request(&body) {
            Ok(p) => p,
            Err(e) => return gemini_from_app_error(e),
        };
        let prompt_chars = match parsed.conv.build_blocks_slice(true, 0) {
            Ok((_, c)) => c,
            Err(e) => return gemini_from_app_error(e),
        };
        let tokens = if prompt_chars == 0 {
            0
        } else {
            (prompt_chars as u64).div_ceil(4)
        };
        return Json(json!({ "totalTokens": tokens })).into_response();
    }

    if action != "generateContent" && action != "streamGenerateContent" {
        return gemini_err(
            StatusCode::NOT_FOUND,
            format!("Unsupported model action: {action}"),
        );
    }

    let parsed = match parse_gemini_request(&body) {
        Ok(p) => p,
        Err(e) => return gemini_from_app_error(e),
    };

    let (profile_opt, model_value, canonical_model) = match pool.resolve_compat_model(raw_model).await
    {
        Ok(v) => v,
        Err(e) => return gemini_from_app_error(e),
    };

    let session_key = extract_session_key(&headers);
    let plan = match prepare_execution_plan(
        &pool,
        &parsed.conv,
        profile_opt.as_deref(),
        &model_value,
        parsed.effort.as_deref(),
        session_key,
    )
    .await
    {
        Ok(p) => p,
        Err(e) => return gemini_from_app_error(e),
    };
    let cache_mode = plan.cache_mode;

    if action == "streamGenerateContent" {
        let is_sse = q
            .alt
            .as_deref()
            .map(|s| s.eq_ignore_ascii_case("sse"))
            .unwrap_or(false);

        let (out_tx, out_rx) = mpsc::unbounded_channel::<String>();
        let (emit_tx, mut emit_rx) = mpsc::unbounded_channel::<(String, Value)>();
        let (sid_tx, mut sid_rx) = oneshot::channel::<String>();

        let pool_c = pool.clone();
        let model_ver = canonical_model.clone();
        let include_thoughts = parsed.include_thoughts;

        tokio::spawn(async move {
            let _sticky_guard_holder = plan.sticky_guard;
            let plan_meta = ExecutionPlan {
                prompt_blocks: Vec::new(),
                prompt_chars: plan.prompt_chars,
                existing_session_id: plan.existing_session_id.clone(),
                auto_close: plan.auto_close,
                cache_mode: plan.cache_mode,
                sticky_key: plan.sticky_key.clone(),
                sticky_guard: None,
                resolved_profile: plan.resolved_profile.clone(),
                model_value: plan.model_value.clone(),
                effort: plan.effort.clone(),
                system_hash: plan.system_hash,
                incoming_turn_hashes: plan.incoming_turn_hashes,
            };

            let out_tx_fwd = out_tx.clone();
            let model_fwd = model_ver.clone();
            let forwarder = tokio::spawn(async move {
                while let Some((ev, payload)) = emit_rx.recv().await {
                    let part = match ev.as_str() {
                        "text" => {
                            let t = payload.get("text").and_then(Value::as_str).unwrap_or("");
                            if t.is_empty() {
                                continue;
                            }
                            json!({"text": t})
                        }
                        "thought" if include_thoughts => {
                            let t = payload.get("text").and_then(Value::as_str).unwrap_or("");
                            if t.is_empty() {
                                continue;
                            }
                            json!({"text": t, "thought": true})
                        }
                        _ => continue,
                    };
                    let chunk = json!({
                        "candidates": [{
                            "content": {
                                "role": "model",
                                "parts": [part],
                            },
                            "index": 0,
                        }],
                        "modelVersion": model_fwd,
                    });
                    if out_tx_fwd.send(chunk.to_string()).is_err() {
                        break;
                    }
                }
            });

            let ask_fut = pool_c.ask_compat(
                plan.prompt_blocks,
                Some(plan_meta.resolved_profile.clone()),
                plan_meta.model_value.clone(),
                plan_meta.effort.clone(),
                plan_meta.existing_session_id.clone(),
                plan_meta.auto_close,
                None,
                Some(emit_tx),
                Some(sid_tx),
            );
            tokio::pin!(ask_fut);

            let res = tokio::select! {
                r = &mut ask_fut => r,
                _ = out_tx.closed() => {
                    forwarder.abort();
                    let created_sid = sid_rx.try_recv().ok();
                    cleanup_sticky_failure(&pool_c, &plan_meta, created_sid).await;
                    return;
                }
            };

            let _ = forwarder.await;

            match res {
                Ok(val) => {
                    commit_sticky_success(&pool_c, &plan_meta, &val).await;
                    let finish_reason = map_gemini_finish_reason(
                        val.get("stopReason").and_then(Value::as_str),
                    );
                    let comp_chars = val
                        .get("text")
                        .and_then(Value::as_str)
                        .map(|s| s.chars().count())
                        .unwrap_or(0)
                        + val
                            .get("thought")
                            .and_then(Value::as_str)
                            .map(|s| s.chars().count())
                            .unwrap_or(0);
                    let usage_stats =
                        extract_usage_stats(val.get("usage"), plan_meta.prompt_chars, comp_chars);
                    log_compat_usage(
                        "gemini-stream",
                        &plan_meta.resolved_profile,
                        &plan_meta.model_value,
                        plan_meta.cache_mode,
                        &usage_stats,
                    );

                    let final_chunk = json!({
                        "candidates": [{
                            "content": {
                                "role": "model",
                                "parts": [{"text": ""}],
                            },
                            "finishReason": finish_reason,
                            "index": 0,
                        }],
                        "usageMetadata": gemini_usage_json(&usage_stats),
                        "modelVersion": model_ver,
                    });
                    let _ = out_tx.send(final_chunk.to_string());
                }
                Err(e) => {
                    let created_sid = sid_rx.try_recv().ok();
                    cleanup_sticky_failure(&pool_c, &plan_meta, created_sid).await;
                    let st = StatusCode::from_u16(e.status)
                        .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                    let err_chunk = json!({
                        "error": {
                            "code": st.as_u16(),
                            "message": e.message,
                            "status": gemini_status_str(st),
                        }
                    });
                    let _ = out_tx.send(err_chunk.to_string());
                }
            }
        });

        if is_sse {
            let stream = UnboundedReceiverStream::new(out_rx)
                .map(|data| Ok::<Event, Infallible>(Event::default().data(data)));
            let mut resp = Sse::new(stream)
                .keep_alive(KeepAlive::default())
                .into_response();
            resp.headers_mut()
                .insert("x-accel-buffering", "no".parse().unwrap());
            attach_cache_mode_header(&mut resp, cache_mode);
            return resp;
        }

        // Standard Gemini REST JSON-array streaming when alt=sse is omitted
        let (byte_tx, byte_rx) = mpsc::unbounded_channel::<Result<String, Infallible>>();
        tokio::spawn(async move {
            let mut rx = out_rx;
            if byte_tx.send(Ok("[\n".to_string())).is_err() {
                return;
            }
            let mut first = true;
            loop {
                tokio::select! {
                    _ = byte_tx.closed() => return,
                    maybe_chunk = rx.recv() => {
                        let Some(chunk) = maybe_chunk else { break; };
                        if !first && byte_tx.send(Ok(",\n".to_string())).is_err() {
                            return;
                        }
                        first = false;
                        if byte_tx.send(Ok(chunk)).is_err() {
                            return;
                        }
                    }
                }
            }
            let _ = byte_tx.send(Ok("\n]\n".to_string()));
        });
        let body = Body::from_stream(UnboundedReceiverStream::new(byte_rx));
        let mut resp = Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/json; charset=utf-8")
            .header("x-accel-buffering", "no")
            .body(body)
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
        attach_cache_mode_header(&mut resp, cache_mode);
        return resp;
    }

    // Non-streaming generateContent
    let (sid_tx, mut sid_rx) = oneshot::channel::<String>();
    let res = pool
        .ask_compat(
            plan.prompt_blocks.clone(),
            Some(plan.resolved_profile.clone()),
            plan.model_value.clone(),
            plan.effort.clone(),
            plan.existing_session_id.clone(),
            plan.auto_close,
            None,
            None,
            Some(sid_tx),
        )
        .await;

    match res {
        Ok(val) => {
            commit_sticky_success(&pool, &plan, &val).await;
            let text = val.get("text").and_then(Value::as_str).unwrap_or("");
            let thought = val.get("thought").and_then(Value::as_str).unwrap_or("");
            let finish_reason =
                map_gemini_finish_reason(val.get("stopReason").and_then(Value::as_str));
            let comp_chars = text.chars().count() + thought.chars().count();
            let usage_stats = extract_usage_stats(val.get("usage"), plan.prompt_chars, comp_chars);
            log_compat_usage(
                "gemini",
                &plan.resolved_profile,
                &plan.model_value,
                plan.cache_mode,
                &usage_stats,
            );

            let mut parts = Vec::new();
            if parsed.include_thoughts && !thought.is_empty() {
                parts.push(json!({"text": thought, "thought": true}));
            }
            parts.push(json!({"text": text}));

            let mut resp = Json(json!({
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": parts,
                    },
                    "finishReason": finish_reason,
                    "index": 0,
                }],
                "usageMetadata": gemini_usage_json(&usage_stats),
                "modelVersion": canonical_model,
            }))
            .into_response();
            attach_cache_mode_header(&mut resp, cache_mode);
            resp
        }
        Err(e) => {
            let created_sid = sid_rx.try_recv().ok();
            cleanup_sticky_failure(&pool, &plan, created_sid).await;
            gemini_from_app_error(e)
        }
    }
}
