use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt;

use crate::acp::AppError;
use crate::pool::{ExposedModel, PoolManager};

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

fn extract_bearer(headers: &HeaderMap) -> Option<&str> {
    let raw = headers.get(header::AUTHORIZATION)?.to_str().ok()?.trim();
    raw.strip_prefix("Bearer ")
        .or_else(|| raw.strip_prefix("bearer "))
        .or_else(|| raw.strip_prefix("BEARER "))
        .map(str::trim)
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

fn openai_err(status: StatusCode, message: impl Into<String>, err_type: &str, code: Option<&str>) -> Response {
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

fn extract_usage_counts(usage: Option<&Value>, prompt_chars: usize, completion_chars: usize) -> (u64, u64, u64) {
    if let Some(obj) = usage.and_then(Value::as_object) {
        let prompt = obj
            .get("inputTokens")
            .or_else(|| obj.get("input_tokens"))
            .or_else(|| obj.get("promptTokens"))
            .or_else(|| obj.get("prompt_tokens"))
            .or_else(|| obj.get("promptTokenCount"))
            .and_then(Value::as_u64);
        let completion = obj
            .get("outputTokens")
            .or_else(|| obj.get("output_tokens"))
            .or_else(|| obj.get("completionTokens"))
            .or_else(|| obj.get("completion_tokens"))
            .or_else(|| obj.get("candidatesTokenCount"))
            .and_then(Value::as_u64);
        let total = obj
            .get("totalTokens")
            .or_else(|| obj.get("total_tokens"))
            .or_else(|| obj.get("totalTokenCount"))
            .and_then(Value::as_u64);
        if prompt.is_some() || completion.is_some() || total.is_some() {
            let p = prompt.unwrap_or(0);
            let c = completion.unwrap_or(0);
            let t = total.unwrap_or(p + c);
            return (p, c, t);
        }
    }
    let p = if prompt_chars == 0 { 0 } else { (prompt_chars as u64).div_ceil(4) };
    let c = if completion_chars == 0 { 0 } else { (completion_chars as u64).div_ceil(4) };
    (p, c, p + c)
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
    let models = pool.list_exposed_models(is_truthy_param(q.refresh.as_deref())).await;
    let created = now_secs();
    let data: Vec<Value> = models.iter().map(|m| exposed_to_openai_json(m, created)).collect();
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
        if let Some(m) = models.iter().find(|m| {
            m.id == canonical || (m.profile == prof && m.model_value == model_val)
        }) {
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

fn build_openai_prompt_blocks(
    messages: &[Value],
    response_format: Option<&Value>,
) -> Result<(Vec<Value>, usize), AppError> {
    if messages.is_empty() {
        return Err(AppError::new(400, "messages must be a non-empty array"));
    }

    let mut system_parts: Vec<String> = Vec::new();
    let mut turns: Vec<(String, String)> = Vec::new();
    let mut media_blocks: Vec<Value> = Vec::new();

    for msg in messages {
        let Some(obj) = msg.as_object() else {
            continue;
        };
        let role = obj
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user")
            .trim()
            .to_lowercase();
        let mut text_buf = String::new();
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
                                        media_blocks.push(json!({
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
                                if let Some(audio) = po.get("input_audio").and_then(Value::as_object) {
                                    if let Some(data) = audio.get("data").and_then(Value::as_str) {
                                        let fmt = audio
                                            .get("format")
                                            .and_then(Value::as_str)
                                            .unwrap_or("wav");
                                        media_blocks.push(json!({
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
        if role == "system" || role == "developer" {
            if !text_buf.trim().is_empty() {
                system_parts.push(text_buf);
            }
        } else {
            turns.push((role, text_buf));
        }
    }

    let mut prompt = String::new();
    if !system_parts.is_empty() {
        prompt.push_str("<system_instructions>\n");
        prompt.push_str(&system_parts.join("\n\n"));
        prompt.push_str("\n</system_instructions>\n\n");
    }

    if turns.len() == 1 && turns[0].0 == "user" {
        prompt.push_str(&turns[0].1);
    } else if !turns.is_empty() {
        let last_is_user = turns.last().map(|(r, _)| r == "user").unwrap_or(false);
        if last_is_user && turns.len() > 1 {
            prompt.push_str("[Conversation History]\n");
            for (r, t) in &turns[..turns.len() - 1] {
                let label = match r.as_str() {
                    "assistant" => "Assistant",
                    "tool" => "Tool",
                    _ => "User",
                };
                prompt.push_str(label);
                prompt.push_str(": ");
                prompt.push_str(t);
                prompt.push_str("\n\n");
            }
            prompt.push_str("[Current User Message]\n");
            prompt.push_str(&turns[turns.len() - 1].1);
        } else {
            for (r, t) in &turns {
                let label = match r.as_str() {
                    "assistant" => "Assistant",
                    "tool" => "Tool",
                    _ => "User",
                };
                prompt.push_str(label);
                prompt.push_str(": ");
                prompt.push_str(t);
                prompt.push_str("\n\n");
            }
        }
    }

    if let Some(rf) = response_format.and_then(Value::as_object) {
        let rf_type = rf.get("type").and_then(Value::as_str).unwrap_or("");
        if rf_type == "json_object" {
            prompt.push_str("\n\n[Output Format Requirement]\nRespond with a single valid JSON object only, with no markdown code fences or extra commentary.");
        } else if rf_type == "json_schema" {
            let schema_str = rf
                .get("json_schema")
                .map(|v| serde_json::to_string(v).unwrap_or_default())
                .unwrap_or_default();
            prompt.push_str(&format!(
                "\n\n[Output Format Requirement]\nRespond strictly with valid JSON matching this schema (no markdown code fences or extra text): {schema_str}"
            ));
        }
    }

    let prompt_chars = prompt.chars().count();
    let mut blocks = Vec::with_capacity(1 + media_blocks.len());
    if !prompt.trim().is_empty() || media_blocks.is_empty() {
        blocks.push(json!({"type": "text", "text": prompt}));
    }
    blocks.extend(media_blocks);
    if blocks.is_empty() {
        return Err(AppError::new(400, "messages contain no text or media content"));
    }
    Ok((blocks, prompt_chars))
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

    let (prompt_blocks, prompt_chars) =
        match build_openai_prompt_blocks(messages, body.response_format.as_ref()) {
            Ok(v) => v,
            Err(e) => return openai_from_app_error(e),
        };

    let (profile_opt, model_value, canonical_model) = match pool.resolve_compat_model(raw_model).await {
        Ok(v) => v,
        Err(e) => return openai_from_app_error(e),
    };

    let effort = normalize_effort(body.reasoning_effort.as_deref());
    let completion_id = next_id("chatcmpl");
    let created = now_secs();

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
        let prof_for_cancel = profile_opt.clone();
        let model_for_stream = canonical_model.clone();
        let cid = completion_id.clone();

        tokio::spawn(async move {
            // Send initial role chunk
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
                prompt_blocks,
                profile_opt,
                model_value,
                effort,
                body.timeout_ms,
                Some(emit_tx),
                Some(sid_tx),
            );
            tokio::pin!(ask_fut);

            let res = tokio::select! {
                r = &mut ask_fut => r,
                _ = out_tx.closed() => {
                    forwarder.abort();
                    if let Ok(sid) = sid_rx.try_recv() {
                        pool_c.close_session(&sid, prof_for_cancel.as_deref()).await;
                    }
                    return;
                }
            };

            let _ = forwarder.await;

            match res {
                Ok(val) => {
                    let finish_reason = map_openai_finish_reason(
                        val.get("stopReason").and_then(Value::as_str),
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
                        let (pt, ct, tt) =
                            extract_usage_counts(val.get("usage"), prompt_chars, comp_chars);
                        let usage_chunk = json!({
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_for_stream,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": pt,
                                "completion_tokens": ct,
                                "total_tokens": tt,
                            }
                        });
                        let _ = out_tx.send(usage_chunk.to_string());
                    }
                    let _ = out_tx.send("[DONE]".to_string());
                }
                Err(e) => {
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
        return resp;
    }

    match pool
        .ask_compat(
            prompt_blocks,
            profile_opt,
            model_value,
            effort,
            body.timeout_ms,
            None,
            None,
        )
        .await
    {
        Ok(val) => {
            let text = val.get("text").and_then(Value::as_str).unwrap_or("");
            let thought = val.get("thought").and_then(Value::as_str).unwrap_or("");
            let finish_reason =
                map_openai_finish_reason(val.get("stopReason").and_then(Value::as_str));
            let comp_chars = text.chars().count() + thought.chars().count();
            let (pt, ct, tt) = extract_usage_counts(val.get("usage"), prompt_chars, comp_chars);

            let mut msg_obj = serde_json::Map::new();
            msg_obj.insert("role".to_string(), json!("assistant"));
            msg_obj.insert("content".to_string(), json!(text));
            if !thought.is_empty() {
                msg_obj.insert("reasoning_content".to_string(), json!(thought));
            }

            Json(json!({
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": canonical_model,
                "choices": [{
                    "index": 0,
                    "message": Value::Object(msg_obj),
                    "finish_reason": finish_reason,
                }],
                "usage": {
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": tt,
                }
            }))
            .into_response()
        }
        Err(e) => openai_from_app_error(e),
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
    let models = pool.list_exposed_models(is_truthy_param(q.refresh.as_deref())).await;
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
        if let Some(m) = models.iter().find(|m| {
            m.id == canonical || (m.profile == prof && m.model_value == model_val)
        }) {
            return Json(exposed_to_gemini_json(m)).into_response();
        }
    }
    gemini_err(
        StatusCode::NOT_FOUND,
        format!("models/{needle} is not found."),
    )
}

fn extract_gemini_parts(
    parts: &[Value],
    text_out: &mut String,
    media_out: &mut Vec<Value>,
) {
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
    prompt_blocks: Vec<Value>,
    prompt_chars: usize,
    effort: Option<String>,
    include_thoughts: bool,
}

fn parse_gemini_request(body: &Value) -> Result<ParsedGeminiRequest, AppError> {
    let Some(obj) = body.as_object() else {
        return Err(AppError::new(400, "Request body must be a JSON object"));
    };

    let mut sys_text = String::new();
    let mut media_blocks = Vec::new();

    if let Some(sys) = obj
        .get("systemInstruction")
        .or_else(|| obj.get("system_instruction"))
    {
        if let Some(parts) = sys.get("parts").and_then(Value::as_array) {
            extract_gemini_parts(parts, &mut sys_text, &mut media_blocks);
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

    let mut turns: Vec<(String, String)> = Vec::new();
    for item in contents {
        let Some(co) = item.as_object() else {
            continue;
        };
        let role = co
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user")
            .trim()
            .to_lowercase();
        let mut t = String::new();
        if let Some(parts) = co.get("parts").and_then(Value::as_array) {
            extract_gemini_parts(parts, &mut t, &mut media_blocks);
        } else if let Some(s) = co.get("text").and_then(Value::as_str) {
            t.push_str(s);
        }
        turns.push((role, t));
    }

    let mut prompt = String::new();
    if !sys_text.trim().is_empty() {
        prompt.push_str("<system_instructions>\n");
        prompt.push_str(&sys_text);
        prompt.push_str("\n</system_instructions>\n\n");
    }

    if turns.len() == 1 && turns[0].0 == "user" {
        prompt.push_str(&turns[0].1);
    } else if !turns.is_empty() {
        let last_is_user = turns.last().map(|(r, _)| r == "user").unwrap_or(false);
        if last_is_user && turns.len() > 1 {
            prompt.push_str("[Conversation History]\n");
            for (r, t) in &turns[..turns.len() - 1] {
                let label = if r == "model" || r == "assistant" {
                    "Assistant"
                } else {
                    "User"
                };
                prompt.push_str(label);
                prompt.push_str(": ");
                prompt.push_str(t);
                prompt.push_str("\n\n");
            }
            prompt.push_str("[Current User Message]\n");
            prompt.push_str(&turns[turns.len() - 1].1);
        } else {
            for (r, t) in &turns {
                let label = if r == "model" || r == "assistant" {
                    "Assistant"
                } else {
                    "User"
                };
                prompt.push_str(label);
                prompt.push_str(": ");
                prompt.push_str(t);
                prompt.push_str("\n\n");
            }
        }
    }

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
                prompt.push_str(&format!(
                    "\n\n[Output Format Requirement]\nRespond strictly with valid JSON matching this schema (no markdown code fences or extra text): {schema_str}"
                ));
            } else {
                prompt.push_str("\n\n[Output Format Requirement]\nRespond with valid JSON only, with no markdown code fences or extra commentary.");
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

    let prompt_chars = prompt.chars().count();
    let mut prompt_blocks = Vec::with_capacity(1 + media_blocks.len());
    if !prompt.trim().is_empty() || media_blocks.is_empty() {
        prompt_blocks.push(json!({"type": "text", "text": prompt}));
    }
    prompt_blocks.extend(media_blocks);
    if prompt_blocks.is_empty() {
        return Err(AppError::new(400, "contents contain no text or media parts"));
    }

    Ok(ParsedGeminiRequest {
        prompt_blocks,
        prompt_chars,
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
        let tokens = if parsed.prompt_chars == 0 {
            0
        } else {
            (parsed.prompt_chars as u64).div_ceil(4)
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

    let (profile_opt, model_value, canonical_model) = match pool.resolve_compat_model(raw_model).await {
        Ok(v) => v,
        Err(e) => return gemini_from_app_error(e),
    };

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
        let prof_for_cancel = profile_opt.clone();
        let model_ver = canonical_model.clone();
        let include_thoughts = parsed.include_thoughts;
        let prompt_chars = parsed.prompt_chars;

        tokio::spawn(async move {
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
                parsed.prompt_blocks,
                profile_opt,
                model_value,
                parsed.effort,
                None,
                Some(emit_tx),
                Some(sid_tx),
            );
            tokio::pin!(ask_fut);

            let res = tokio::select! {
                r = &mut ask_fut => r,
                _ = out_tx.closed() => {
                    forwarder.abort();
                    if let Ok(sid) = sid_rx.try_recv() {
                        pool_c.close_session(&sid, prof_for_cancel.as_deref()).await;
                    }
                    return;
                }
            };

            let _ = forwarder.await;

            match res {
                Ok(val) => {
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
                    let (pt, ct, tt) =
                        extract_usage_counts(val.get("usage"), prompt_chars, comp_chars);
                    let final_chunk = json!({
                        "candidates": [{
                            "content": {
                                "role": "model",
                                "parts": [{"text": ""}],
                            },
                            "finishReason": finish_reason,
                            "index": 0,
                        }],
                        "usageMetadata": {
                            "promptTokenCount": pt,
                            "candidatesTokenCount": ct,
                            "totalTokenCount": tt,
                        },
                        "modelVersion": model_ver,
                    });
                    let _ = out_tx.send(final_chunk.to_string());
                }
                Err(e) => {
                    let st = StatusCode::from_u16(e.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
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
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/json; charset=utf-8")
            .header("x-accel-buffering", "no")
            .body(body)
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }

    // Non-streaming generateContent
    match pool
        .ask_compat(
            parsed.prompt_blocks,
            profile_opt,
            model_value,
            parsed.effort,
            None,
            None,
            None,
        )
        .await
    {
        Ok(val) => {
            let text = val.get("text").and_then(Value::as_str).unwrap_or("");
            let thought = val.get("thought").and_then(Value::as_str).unwrap_or("");
            let finish_reason =
                map_gemini_finish_reason(val.get("stopReason").and_then(Value::as_str));
            let comp_chars = text.chars().count() + thought.chars().count();
            let (pt, ct, tt) =
                extract_usage_counts(val.get("usage"), parsed.prompt_chars, comp_chars);

            let mut parts = Vec::new();
            if parsed.include_thoughts && !thought.is_empty() {
                parts.push(json!({"text": thought, "thought": true}));
            }
            parts.push(json!({"text": text}));

            Json(json!({
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": parts,
                    },
                    "finishReason": finish_reason,
                    "index": 0,
                }],
                "usageMetadata": {
                    "promptTokenCount": pt,
                    "candidatesTokenCount": ct,
                    "totalTokenCount": tt,
                },
                "modelVersion": canonical_model,
            }))
            .into_response()
        }
        Err(e) => gemini_from_app_error(e),
    }
}
