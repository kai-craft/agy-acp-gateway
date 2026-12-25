mod acp;

use std::convert::Infallible;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{DefaultBodyLimit, Path as AxumPath, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt;

use acp::{AcpClient, AppError, Config};

const MAX_BODY_BYTES: usize = 5 * 1024 * 1024;

fn parse_args(s: &str) -> Vec<String> {
    let mut args = Vec::new();
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return args;
    }
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for ch in trimmed.chars() {
        if escaped {
            cur.push(ch);
            escaped = false;
            continue;
        }
        if ch == '\\' && quote != Some('\'') {
            escaped = true;
            continue;
        }
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            } else {
                cur.push(ch);
            }
            continue;
        }
        if ch == '"' || ch == '\'' {
            quote = Some(ch);
            continue;
        }
        if ch.is_whitespace() {
            if !cur.is_empty() {
                args.push(std::mem::take(&mut cur));
            }
            continue;
        }
        cur.push(ch);
    }
    if !cur.is_empty() {
        args.push(cur);
    }
    args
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

fn is_authorized(headers: &HeaderMap, expected_token: &str) -> bool {
    let Some(raw) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let trimmed = raw.trim();
    let Some(rest) = trimmed
        .strip_prefix("Bearer ")
        .or_else(|| trimmed.strip_prefix("bearer "))
        .or_else(|| trimmed.strip_prefix("BEARER "))
    else {
        return false;
    };
    constant_time_eq(rest.trim().as_bytes(), expected_token.as_bytes())
}

fn err_response(err: AppError) -> Response {
    let status = StatusCode::from_u16(err.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let mut obj = json!({"error": err.message});
    if let Some(d) = err.details {
        obj.as_object_mut().unwrap().insert("details".to_string(), d);
    }
    (status, Json(obj)).into_response()
}

fn unauthorized() -> Response {
    (StatusCode::UNAUTHORIZED, Json(json!({"error": "Unauthorized"}))).into_response()
}

fn run_healthcheck(port: u16) -> i32 {
    let Ok(addr) = format!("127.0.0.1:{port}").parse() else {
        return 1;
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_secs(3)) else {
        return 1;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));
    if stream
        .write_all(b"GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n")
        .is_err()
    {
        return 1;
    }
    let mut buf = [0u8; 64];
    let Ok(n) = stream.read(&mut buf) else {
        return 1;
    };
    let head = String::from_utf8_lossy(&buf[..n]);
    if head.starts_with("HTTP/1.0 200") || head.starts_with("HTTP/1.1 200") {
        0
    } else {
        1
    }
}

async fn health(State(acp): State<Arc<AcpClient>>) -> impl IntoResponse {
    Json(acp.get_status().await)
}

async fn options(State(acp): State<Arc<AcpClient>>, headers: HeaderMap) -> Response {
    if !is_authorized(&headers, &acp.cfg.api_token) {
        return unauthorized();
    }
    match acp.get_options().await {
        Ok(val) => Json(val).into_response(),
        Err(e) => err_response(e),
    }
}

#[derive(Deserialize)]
struct AskBody {
    prompt: Value,
    #[serde(rename = "sessionId")]
    session_id: Option<Value>,
    cwd: Option<String>,
    model: Option<String>,
    effort: Option<String>,
    mode: Option<String>,
    #[serde(default)]
    stream: bool,
    #[serde(rename = "timeoutMs")]
    timeout_ms: Option<u64>,
}

async fn ask(
    State(acp): State<Arc<AcpClient>>,
    headers: HeaderMap,
    Json(body): Json<AskBody>,
) -> Response {
    if !is_authorized(&headers, &acp.cfg.api_token) {
        return unauthorized();
    }
    let Some(prompt) = body.prompt.as_str().filter(|s| !s.trim().is_empty()) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "prompt must be a non-empty string"})),
        )
            .into_response();
    };
    let session_id = match body.session_id {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            if s.is_empty() { None } else { Some(s) }
        }
        Some(_) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": "sessionId must be a string"})),
            )
                .into_response();
        }
    };

    if body.stream {
        let (tx, rx) = mpsc::unbounded_channel::<(String, Value)>();
        let prompt_s = prompt.to_string();
        let acp_c = acp.clone();
        let sid_watch = session_id.clone();
        let tx_drop = tx.clone();
        tokio::spawn(async move {
            let ask_fut = acp_c.ask(
                prompt_s,
                session_id,
                body.cwd,
                body.model,
                body.effort,
                body.mode,
                body.timeout_ms,
                Some(tx.clone()),
            );
            tokio::pin!(ask_fut);
            let res = tokio::select! {
                r = &mut ask_fut => r,
                _ = tx_drop.closed() => {
                    if let Some(ref sid) = sid_watch {
                        acp_c.cancel_session(sid).await;
                    }
                    return;
                }
            };
            match res {
                Ok(val) => {
                    let _ = tx.send(("done".to_string(), val));
                }
                Err(e) => {
                    let mut payload = json!({"error": e.message, "status": e.status});
                    if let Some(d) = e.details {
                        payload.as_object_mut().unwrap().insert("details".to_string(), d);
                    }
                    let _ = tx.send(("error".to_string(), payload));
                }
            }
        });

        let stream = UnboundedReceiverStream::new(rx).map(|(event, data)| {
            let json_str = serde_json::to_string(&data).unwrap_or_else(|_| "{}".to_string());
            Ok::<Event, Infallible>(Event::default().event(event).data(json_str))
        });

        let mut resp = Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
        resp.headers_mut()
            .insert("x-accel-buffering", "no".parse().unwrap());
        return resp;
    }

    match acp
        .ask(
            prompt.to_string(),
            session_id,
            body.cwd,
            body.model,
            body.effort,
            body.mode,
            body.timeout_ms,
            None,
        )
        .await
    {
        Ok(val) => Json(val).into_response(),
        Err(e) => err_response(e),
    }
}

async fn cancel_session(
    State(acp): State<Arc<AcpClient>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if !is_authorized(&headers, &acp.cfg.api_token) {
        return unauthorized();
    }
    if id.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "Invalid session id"})),
        )
            .into_response();
    }
    let cancelled = acp.cancel_session(&id).await;
    Json(json!({"ok": true, "sessionId": id, "cancelled": cancelled})).into_response()
}

async fn close_session(
    State(acp): State<Arc<AcpClient>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if !is_authorized(&headers, &acp.cfg.api_token) {
        return unauthorized();
    }
    if id.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "Invalid session id"})),
        )
            .into_response();
    }
    acp.close_session(&id).await;
    Json(json!({"ok": true, "sessionId": id, "closed": true})).into_response()
}

#[tokio::main]
async fn main() {
    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(8787);

    if std::env::args().any(|a| a == "--healthcheck") {
        std::process::exit(run_healthcheck(port));
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        .init();

    let api_token = std::env::var("API_TOKEN").unwrap_or_default();
    if api_token.is_empty() {
        tracing::error!("[fatal] API_TOKEN environment variable is required.");
        std::process::exit(1);
    }
    let policy = std::env::var("PERMISSION_POLICY")
        .unwrap_or_else(|_| "reject".to_string())
        .trim()
        .to_lowercase();
    if policy != "reject" && policy != "allow" {
        tracing::error!("[fatal] Invalid PERMISSION_POLICY: {policy} (expected reject or allow)");
        std::process::exit(1);
    }

    let workspace_raw = std::env::var("WORKSPACE_ROOT")
        .unwrap_or_else(|_| "/srv/agy-api-workspace".to_string());
    let workspace_root = std::fs::canonicalize(&workspace_raw).unwrap_or_else(|_| {
        tracing::warn!("[warn] WORKSPACE_ROOT does not exist yet: {workspace_raw}");
        PathBuf::from(&workspace_raw)
    });

    let cfg = Config {
        port,
        host: std::env::var("HOST").unwrap_or_else(|_| "0.0.0.0".to_string()),
        api_token,
        workspace_root,
        timeout_ms: std::env::var("TIMEOUT_MS")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(300_000),
        permission_policy: policy,
        agy_bin: std::env::var("AGY_BIN").unwrap_or_else(|_| "agy".to_string()),
        extra_args: parse_args(&std::env::var("AGY_ACP_EXTRA_ARGS").unwrap_or_default()),
    };

    let acp = AcpClient::new(cfg.clone());
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);

    let app = Router::new()
        .route("/health", get(health))
        .route("/options", get(options))
        .route("/ask", post(ask))
        .route("/sessions/{id}/cancel", post(cancel_session))
        .route("/sessions/{id}", delete(close_session))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(acp.clone());

    let listener = tokio::net::TcpListener::bind(&bind_addr)
        .await
        .expect("Failed to bind listener");
    tracing::info!(
        "[gateway] Listening on http://{bind_addr} (workspace={}, policy={})",
        cfg.workspace_root.display(),
        cfg.permission_policy
    );

    // Pre-warm the persistent agy acp subprocess on startup
    let acp_warm = acp.clone();
    tokio::spawn(async move {
        if let Err(e) = acp_warm.ensure_ready().await {
            tracing::error!("[acp] Initial startup failed (will retry on request): {}", e.message);
        }
    });

    let acp_down = acp.clone();
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            let ctrl_c = async {
                let _ = tokio::signal::ctrl_c().await;
            };
            #[cfg(unix)]
            let terminate = async {
                if let Ok(mut sig) =
                    tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                {
                    sig.recv().await;
                }
            };
            #[cfg(not(unix))]
            let terminate = std::future::pending::<()>();
            tokio::select! {
                _ = ctrl_c => {},
                _ = terminate => {},
            }
            tracing::info!("[gateway] Shutting down...");
            acp_down.shutdown().await;
        })
        .await
        .expect("Server error");
}
