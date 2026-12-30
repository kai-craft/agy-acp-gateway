mod acp;
mod compat;
mod pool;

use std::convert::Infallible;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{DefaultBodyLimit, Path as AxumPath, Query, State};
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

use acp::{AppError, Config};
use pool::PoolManager;

const MAX_BODY_BYTES: usize = 20 * 1024 * 1024;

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

#[derive(Deserialize)]
struct ProfileQuery {
    profile: Option<String>,
}

async fn health(State(pool): State<Arc<PoolManager>>) -> impl IntoResponse {
    Json(pool.get_health().await)
}

async fn list_profiles(State(pool): State<Arc<PoolManager>>, headers: HeaderMap) -> Response {
    if !is_authorized(&headers, &pool.base_cfg.api_token) {
        return unauthorized();
    }
    Json(pool.list_profiles().await).into_response()
}

async fn reload_profiles(State(pool): State<Arc<PoolManager>>, headers: HeaderMap) -> Response {
    if !is_authorized(&headers, &pool.base_cfg.api_token) {
        return unauthorized();
    }
    match pool.reload_profiles().await {
        Ok(val) => Json(val).into_response(),
        Err(e) => err_response(e),
    }
}

async fn options(
    State(pool): State<Arc<PoolManager>>,
    headers: HeaderMap,
    Query(q): Query<ProfileQuery>,
) -> Response {
    if !is_authorized(&headers, &pool.base_cfg.api_token) {
        return unauthorized();
    }
    match pool.get_options(q.profile.as_deref()).await {
        Ok(val) => Json(val).into_response(),
        Err(e) => err_response(e),
    }
}

#[derive(Deserialize)]
struct AskBody {
    prompt: Value,
    #[serde(rename = "sessionId")]
    session_id: Option<Value>,
    profile: Option<String>,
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
    State(pool): State<Arc<PoolManager>>,
    headers: HeaderMap,
    Json(body): Json<AskBody>,
) -> Response {
    if !is_authorized(&headers, &pool.base_cfg.api_token) {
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
        let pool_c = pool.clone();
        let sid_watch = session_id.clone();
        let prof_watch = body.profile.clone();
        let tx_drop = tx.clone();
        tokio::spawn(async move {
            let ask_fut = pool_c.ask(
                prompt_s,
                session_id,
                body.profile,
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
                        pool_c.cancel_session(sid, prof_watch.as_deref()).await;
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

    match pool
        .ask(
            prompt.to_string(),
            session_id,
            body.profile,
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
    State(pool): State<Arc<PoolManager>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Query(q): Query<ProfileQuery>,
) -> Response {
    if !is_authorized(&headers, &pool.base_cfg.api_token) {
        return unauthorized();
    }
    if id.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "Invalid session id"})),
        )
            .into_response();
    }
    let cancelled = pool.cancel_session(&id, q.profile.as_deref()).await;
    Json(json!({"ok": true, "sessionId": id, "cancelled": cancelled})).into_response()
}

async fn close_session(
    State(pool): State<Arc<PoolManager>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Query(q): Query<ProfileQuery>,
) -> Response {
    if !is_authorized(&headers, &pool.base_cfg.api_token) {
        return unauthorized();
    }
    if id.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "Invalid session id"})),
        )
            .into_response();
    }
    pool.close_session(&id, q.profile.as_deref()).await;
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

    let profiles_dir = std::env::var("PROFILES_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let pool_root = PathBuf::from(
        std::env::var("POOL_ROOT").unwrap_or_else(|_| "/home/node/.agy-pool".to_string()),
    );
    let shared_gemini_dir = PathBuf::from(
        std::env::var("SHARED_GEMINI_DIR").unwrap_or_else(|_| "/home/node/.gemini".to_string()),
    );
    let explicit_default = std::env::var("DEFAULT_PROFILE")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let prewarm_all = std::env::var("PREWARM_ALL")
        .map(|v| !matches!(v.trim().to_lowercase().as_str(), "0" | "false" | "no"))
        .unwrap_or(true);
    let shared_sessions = std::env::var("SHARED_SESSIONS")
        .map(|v| !matches!(v.trim().to_lowercase().as_str(), "0" | "false" | "no"))
        .unwrap_or(true);
    let minimal_config = std::env::var("GATEWAY_MINIMAL_CONFIG")
        .map(|v| matches!(v.trim().to_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false);
    let sticky_ttl_secs: u64 = std::env::var("STICKY_SESSION_TTL_SECS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(300);
    let sticky_max: usize = std::env::var("STICKY_SESSION_MAX")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(16);
    let extra_args = parse_args(&std::env::var("AGY_ACP_EXTRA_ARGS").unwrap_or_default());
    let has_extra_pps = extra_args.iter().any(|a| a == "--process-per-session");
    let default_pps = profiles_dir.is_some() && shared_sessions;
    let process_per_session = match std::env::var("PROCESS_PER_SESSION")
        .ok()
        .map(|v| v.trim().to_lowercase())
        .as_deref()
    {
        Some("1" | "true" | "yes") => true,
        Some("0" | "false" | "no") => {
            if has_extra_pps {
                tracing::warn!(
                    "[warn] PROCESS_PER_SESSION=false ignored because AGY_ACP_EXTRA_ARGS contains --process-per-session"
                );
                true
            } else {
                false
            }
        }
        _ => default_pps || has_extra_pps,
    };
    if profiles_dir.is_some() && shared_sessions && !process_per_session {
        tracing::warn!(
            "[warn] PROCESS_PER_SESSION=false with SHARED_SESSIONS=true: A->B->A session handoff may read stale in-memory session state without subprocess isolation"
        );
    }

    let base_cfg = Config {
        port,
        host: std::env::var("HOST").unwrap_or_else(|_| "0.0.0.0".to_string()),
        api_token,
        workspace_root: workspace_root.clone(),
        timeout_ms: std::env::var("TIMEOUT_MS")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(300_000),
        permission_policy: policy.clone(),
        agy_bin: std::env::var("AGY_BIN").unwrap_or_else(|_| "agy".to_string()),
        process_per_session,
        extra_args,
        home_override: None,
        label: "default".to_string(),
    };

    let pool = PoolManager::new(
        base_cfg.clone(),
        profiles_dir.clone(),
        pool_root,
        shared_gemini_dir,
        explicit_default,
        prewarm_all,
        shared_sessions,
        minimal_config,
        sticky_ttl_secs,
        sticky_max,
    );
    let bind_addr = format!("{}:{}", base_cfg.host, base_cfg.port);

    let app = Router::new()
        .route("/health", get(health))
        .route("/profiles", get(list_profiles))
        .route("/profiles/reload", post(reload_profiles))
        .route("/options", get(options))
        .route("/ask", post(ask))
        .route("/sessions/{id}/cancel", post(cancel_session))
        .route("/sessions/{id}", delete(close_session))
        // OpenAI-compatible endpoints
        .route("/v1/models", get(compat::openai_list_models))
        .route(
            "/v1/models/{*id}",
            get(compat::openai_get_model).post(compat::gemini_model_action),
        )
        .route("/v1/chat/completions", post(compat::openai_chat_completions))
        // Gemini-compatible endpoints
        .route("/v1beta/models", get(compat::gemini_list_models))
        .route(
            "/v1beta/models/{*model}",
            get(compat::gemini_get_model).post(compat::gemini_model_action),
        )
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(pool.clone());

    let listener = tokio::net::TcpListener::bind(&bind_addr)
        .await
        .expect("Failed to bind listener");
    tracing::info!(
        "[gateway] Listening on http://{bind_addr} (mode={}, sharedSessions={}, minimalConfig={}, processPerSession={}, stickyTtl={}s, stickyMax={}, workspace={}, policy={})",
        if pool.is_pool_mode() { "pool" } else { "single" },
        shared_sessions,
        minimal_config,
        process_per_session,
        sticky_ttl_secs,
        sticky_max,
        workspace_root.display(),
        policy
    );

    let pool_warm = pool.clone();
    tokio::spawn(async move {
        pool_warm.prewarm().await;
    });

    let pool_reaper = pool.clone();
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(30));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            interval.tick().await;
            pool_reaper.reap_idle_sticky_sessions().await;
        }
    });

    let pool_down = pool.clone();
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
            pool_down.shutdown().await;
        })
        .await
        .expect("Server error");
}
