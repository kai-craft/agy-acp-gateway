use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{mpsc, oneshot, Mutex};

const INIT_TIMEOUT_MS: u64 = 30_000;
const RPC_TIMEOUT_MS: u64 = 60_000;
const OPTIONS_CACHE_TTL_MS: u64 = 10 * 60 * 1000;

#[derive(Debug, Clone)]
pub struct AppError {
    pub status: u16,
    pub message: String,
    pub details: Option<Value>,
}

impl AppError {
    pub fn new(status: u16, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            details: None,
        }
    }

    pub fn with_details(status: u16, message: impl Into<String>, details: Value) -> Self {
        Self {
            status,
            message: message.into(),
            details: Some(details),
        }
    }
}

#[derive(Clone)]
pub struct Config {
    pub port: u16,
    pub host: String,
    pub api_token: String,
    pub workspace_root: PathBuf,
    pub timeout_ms: u64,
    pub permission_policy: String,
    pub agy_bin: String,
    pub process_per_session: bool,
    pub extra_args: Vec<String>,
    pub home_override: Option<PathBuf>,
    pub label: String,
}

fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn is_inside_dir(target: &Path, root: &Path) -> bool {
    target == root || target.starts_with(root)
}

pub fn resolve_workspace_cwd(root: &Path, requested: Option<&str>) -> Result<PathBuf, AppError> {
    let req = match requested {
        None => return Ok(root.to_path_buf()),
        Some(s) if s.is_empty() => return Ok(root.to_path_buf()),
        Some(s) => s,
    };
    if req.contains('\0') {
        return Err(AppError::new(400, "Invalid cwd parameter"));
    }
    let candidate = if Path::new(req).is_absolute() {
        normalize_path(Path::new(req))
    } else {
        normalize_path(&root.join(req))
    };
    if !is_inside_dir(&candidate, root) {
        return Err(AppError::new(
            400,
            format!("cwd must be inside {}", root.display()),
        ));
    }
    let real_target = std::fs::canonicalize(&candidate).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            AppError::new(400, format!("cwd does not exist: {}", candidate.display()))
        } else {
            AppError::new(400, format!("Failed to access cwd: {e}"))
        }
    })?;
    let real_root = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    if !is_inside_dir(&real_target, &real_root) {
        return Err(AppError::new(
            400,
            format!("cwd escapes {}", root.display()),
        ));
    }
    let meta = std::fs::metadata(&real_target)
        .map_err(|e| AppError::new(400, format!("Failed to stat cwd: {e}")))?;
    if !meta.is_dir() {
        return Err(AppError::new(
            400,
            format!("cwd is not a directory: {}", candidate.display()),
        ));
    }
    Ok(candidate)
}

fn flatten_config_options(options: &Value) -> Vec<Value> {
    let Some(arr) = options.as_array() else {
        return Vec::new();
    };
    let mut flat = Vec::new();
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        if let Some(nested) = obj.get("options").and_then(Value::as_array) {
            let group = obj.get("group").or_else(|| obj.get("name")).cloned();
            for n in nested {
                if let Some(no) = n.as_object() {
                    if no.contains_key("value") {
                        let mut copy = no.clone();
                        if let Some(ref g) = group {
                            copy.insert("group".to_string(), g.clone());
                        }
                        flat.push(Value::Object(copy));
                    }
                }
            }
        } else if obj.contains_key("value") {
            flat.push(item.clone());
        }
    }
    flat
}

fn find_config_option_item<'a>(config_options: &'a [Value], kind: &str) -> Option<(usize, &'a Value)> {
    let aliases: &[&str] = match kind {
        "model" => &["model"],
        "thought_level" => &["thought_level", "thoughtlevel", "effort", "reasoning_effort"],
        "mode" => &["mode"],
        _ => &[kind],
    };
    for (idx, item) in config_options.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let cat = obj
            .get("category")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_lowercase();
        let id = obj
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_lowercase();
        if aliases.iter().any(|a| *a == cat || *a == id) {
            return Some((idx, item));
        }
    }
    None
}

fn match_option_value(item: &Value, requested: &str) -> (Option<Value>, Vec<Value>) {
    let flat = item
        .get("options")
        .map(flatten_config_options)
        .unwrap_or_default();
    let needle = requested.trim().to_lowercase();
    if let Some(hit) = flat.iter().find(|o| {
        o.get("value")
            .and_then(val_to_string)
            .map(|s| s.trim().to_lowercase() == needle)
            .unwrap_or(false)
    }) {
        return (Some(hit.clone()), flat);
    }
    if let Some(hit) = flat.iter().find(|o| {
        o.get("name")
            .and_then(val_to_string)
            .map(|s| s.trim().to_lowercase() == needle)
            .unwrap_or(false)
    }) {
        return (Some(hit.clone()), flat);
    }
    (None, flat)
}

fn val_to_string(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn extract_text_content(content: Option<&Value>) -> String {
    let Some(val) = content else {
        return String::new();
    };
    match val {
        Value::String(s) => s.clone(),
        Value::Array(arr) => arr.iter().map(|i| extract_text_content(Some(i))).collect(),
        Value::Object(obj) => {
            if let Some(t) = obj.get("text").and_then(Value::as_str) {
                t.to_string()
            } else {
                extract_text_content(obj.get("content"))
            }
        }
        _ => String::new(),
    }
}

fn is_method_not_found(err_code: Option<i64>, msg: &str) -> bool {
    if err_code == Some(-32601) {
        return true;
    }
    let l = msg.to_lowercase();
    l.contains("method not found")
        || l.contains("not supported")
        || l.contains("unsupported")
        || l.contains("unknown method")
}

fn normalize_options_response(source: &str, config_options: Vec<Value>, modes: Option<Value>) -> Value {
    let simplify = |kind: &str| -> Value {
        let Some((_, item)) = find_config_option_item(&config_options, kind) else {
            return Value::Null;
        };
        let opts: Vec<Value> = item
            .get("options")
            .map(flatten_config_options)
            .unwrap_or_default()
            .into_iter()
            .map(|o| {
                json!({
                    "value": o.get("value").cloned().unwrap_or(Value::Null),
                    "name": o.get("name").cloned().unwrap_or(Value::Null),
                    "description": o.get("description").cloned().unwrap_or(Value::Null),
                    "group": o.get("group").cloned().unwrap_or(Value::Null),
                })
            })
            .collect();
        json!({
            "id": item.get("id").cloned().unwrap_or(Value::Null),
            "name": item.get("name").cloned().unwrap_or(Value::Null),
            "category": item.get("category").cloned().unwrap_or(Value::Null),
            "currentValue": item.get("currentValue").cloned().unwrap_or(Value::Null),
            "options": opts,
        })
    };

    json!({
        "source": source,
        "configOptions": config_options,
        "modes": modes.unwrap_or(Value::Null),
        "models": simplify("model"),
        "thoughtLevels": simplify("thought_level"),
        "modeConfig": simplify("mode"),
    })
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[derive(Debug)]
struct RpcError {
    code: Option<i64>,
    message: String,
    is_timeout: bool,
}

impl From<RpcError> for AppError {
    fn from(e: RpcError) -> Self {
        if e.is_timeout {
            AppError::new(504, e.message)
        } else {
            AppError::new(500, e.message)
        }
    }
}

#[derive(Clone)]
struct SessionState {
    id: String,
    config_options: Vec<Value>,
    modes: Option<Value>,
    last_used_at: u64,
}

pub struct TurnContext {
    text: String,
    thought: String,
    tool_calls: Vec<Value>,
    cancelled: bool,
    timed_out: bool,
    emit: Option<mpsc::UnboundedSender<(String, Value)>>,
}

struct AcpInner {
    ready: bool,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    agent_info: Option<Value>,
    agent_capabilities: Option<Value>,
    pending: HashMap<u64, oneshot::Sender<Result<Value, RpcError>>>,
    sessions: HashMap<String, SessionState>,
    active_turns: HashMap<String, TurnContext>,
    options_cache: Option<(u64, Value)>,
    gen: u64,
}

pub struct AcpClient {
    pub cfg: Config,
    next_id: AtomicU64,
    shutting_down: AtomicBool,
    init_lock: Mutex<()>,
    options_lock: Mutex<()>,
    session_locks: Mutex<HashMap<String, Arc<Mutex<()>>>>,
    inner: Mutex<AcpInner>,
}

impl AcpClient {
    pub fn new(cfg: Config) -> Arc<Self> {
        Arc::new(Self {
            cfg,
            next_id: AtomicU64::new(1),
            shutting_down: AtomicBool::new(false),
            init_lock: Mutex::new(()),
            options_lock: Mutex::new(()),
            session_locks: Mutex::new(HashMap::new()),
            inner: Mutex::new(AcpInner {
                ready: false,
                child: None,
                stdin: None,
                agent_info: None,
                agent_capabilities: None,
                pending: HashMap::new(),
                sessions: HashMap::new(),
                active_turns: HashMap::new(),
                options_cache: None,
                gen: 0,
            }),
        })
    }

    async fn session_lock(&self, session_id: &str) -> Arc<Mutex<()>> {
        let mut map = self.session_locks.lock().await;
        map.entry(session_id.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    }

    pub async fn is_ready(&self) -> bool {
        let mut inner = self.inner.lock().await;
        let alive = match inner.child.as_mut() {
            Some(c) => matches!(c.try_wait(), Ok(None)),
            None => false,
        };
        inner.ready && alive
    }

    pub async fn invalidate_options_cache(&self) {
        self.inner.lock().await.options_cache = None;
    }

    pub async fn get_status(&self) -> Value {
        let mut inner = self.inner.lock().await;
        let alive = match inner.child.as_mut() {
            Some(c) => matches!(c.try_wait(), Ok(None)),
            None => false,
        };
        let mut obj = json!({
            "ok": true,
            "acpReady": inner.ready && alive,
            "activeSessions": inner.sessions.len(),
        });
        if let Some(ref info) = inner.agent_info {
            obj.as_object_mut()
                .unwrap()
                .insert("agentInfo".to_string(), info.clone());
        }
        obj
    }

    async fn has_session_capability(&self, name: &str) -> bool {
        let inner = self.inner.lock().await;
        let Some(caps) = inner.agent_capabilities.as_ref().and_then(Value::as_object) else {
            return false;
        };
        if caps
            .get("sessionCapabilities")
            .and_then(Value::as_object)
            .map(|o| o.contains_key(name))
            .unwrap_or(false)
        {
            return true;
        }
        if caps
            .get("session_capabilities")
            .and_then(Value::as_object)
            .map(|o| o.contains_key(name))
            .unwrap_or(false)
        {
            return true;
        }
        if name == "load" {
            return caps.get("loadSession").and_then(Value::as_bool) == Some(true)
                || caps.get("load_session").and_then(Value::as_bool) == Some(true);
        }
        false
    }

    pub async fn ensure_ready(self: &Arc<Self>) -> Result<(), AppError> {
        {
            let mut inner = self.inner.lock().await;
            let alive = match inner.child.as_mut() {
                Some(c) => matches!(c.try_wait(), Ok(None)),
                None => false,
            };
            if inner.ready && alive {
                return Ok(());
            }
        }
        let _init_guard = self.init_lock.lock().await;
        {
            let mut inner = self.inner.lock().await;
            let alive = match inner.child.as_mut() {
                Some(c) => matches!(c.try_wait(), Ok(None)),
                None => false,
            };
            if inner.ready && alive {
                return Ok(());
            }
        }
        self.start_and_initialize().await
    }

    async fn cleanup_state(&self, reason: &str, only_gen: Option<u64>) {
        let mut inner = self.inner.lock().await;
        if let Some(g) = only_gen {
            if inner.gen != g {
                return;
            }
        }
        inner.ready = false;
        inner.stdin = None;
        if let Some(mut child) = inner.child.take() {
            let _ = child.start_kill();
            tokio::spawn(async move {
                let _ = child.wait().await;
            });
        }
        let pending: Vec<_> = inner.pending.drain().collect();
        for (_, tx) in pending {
            let _ = tx.send(Err(RpcError {
                code: None,
                message: reason.to_string(),
                is_timeout: false,
            }));
        }
        inner.sessions.clear();
        inner.active_turns.clear();
        inner.options_cache = None;
        inner.agent_capabilities = None;
    }

    async fn start_and_initialize(self: &Arc<Self>) -> Result<(), AppError> {
        self.cleanup_state("Restarting ACP process", None).await;

        let mut args = vec!["acp".to_string()];
        if self.cfg.process_per_session
            && !self.cfg.extra_args.iter().any(|a| a == "--process-per-session")
        {
            args.push("--process-per-session".to_string());
        }
        args.extend(self.cfg.extra_args.clone());
        tracing::info!(
            "[acp:{}] Spawning: {} {} (cwd={})",
            self.cfg.label,
            self.cfg.agy_bin,
            args.join(" "),
            self.cfg.workspace_root.display()
        );

        let mut cmd = Command::new(&self.cfg.agy_bin);
        cmd.args(&args)
            .current_dir(&self.cfg.workspace_root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(ref h) = self.cfg.home_override {
            cmd.env("HOME", h);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| AppError::new(500, format!("Failed to spawn {}: {e}", self.cfg.agy_bin)))?;

        let stdin = child.stdin.take().ok_or_else(|| AppError::new(500, "Failed to open ACP stdin"))?;
        let stdout = child.stdout.take().ok_or_else(|| AppError::new(500, "Failed to open ACP stdout"))?;
        let stderr = child.stderr.take().ok_or_else(|| AppError::new(500, "Failed to open ACP stderr"))?;

        let gen = {
            let mut inner = self.inner.lock().await;
            inner.gen += 1;
            inner.stdin = Some(stdin);
            inner.child = Some(child);
            inner.ready = false;
            inner.gen
        };

        // Stderr reader
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if !line.trim().is_empty() {
                    tracing::error!("[acp stderr] {line}");
                }
            }
        });

        // Stdout reader
        let this = self.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                this.handle_line(&line).await;
            }
            if !this.shutting_down.load(Ordering::Relaxed) {
                tracing::warn!("[acp] Stdout closed (gen={gen}); cleaning up ACP state");
            }
            this.cleanup_state("ACP process exited", Some(gen)).await;
        });

        let init_res = self
            .send_request_raw(
                "initialize",
                json!({
                    "protocolVersion": 1,
                    "clientCapabilities": {},
                    "clientInfo": {
                        "name": "agy-acp-gateway",
                        "version": "2.0.0",
                    }
                }),
                INIT_TIMEOUT_MS,
            )
            .await?;

        let agent_info = init_res.get("agentInfo").cloned();
        let agent_caps = init_res.get("agentCapabilities").cloned();
        let name = agent_info
            .as_ref()
            .and_then(|v| v.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        let ver = agent_info
            .as_ref()
            .and_then(|v| v.get("version"))
            .and_then(Value::as_str)
            .unwrap_or("?")
            .to_string();
        let proto = init_res
            .get("protocolVersion")
            .and_then(Value::as_i64)
            .unwrap_or(0);

        {
            let mut inner = self.inner.lock().await;
            if inner.gen == gen {
                inner.agent_info = agent_info;
                inner.agent_capabilities = agent_caps;
                inner.ready = true;
            }
        }
        tracing::info!(
            "[acp:{}] Initialized: {name} v{ver} (protocolVersion={proto})",
            self.cfg.label
        );
        Ok(())
    }

    async fn write_message(&self, msg: &Value) -> Result<(), String> {
        let mut line = serde_json::to_string(msg).map_err(|e| e.to_string())?;
        line.push('\n');
        let mut inner = self.inner.lock().await;
        let stdin = inner
            .stdin
            .as_mut()
            .ok_or_else(|| "ACP stdin is not writable".to_string())?;
        stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|e| format!("ACP stdin write failed: {e}"))?;
        stdin
            .flush()
            .await
            .map_err(|e| format!("ACP stdin flush failed: {e}"))?;
        Ok(())
    }

    async fn send_notification(&self, method: &str, params: Value) -> bool {
        let msg = json!({ "jsonrpc": "2.0", "method": method, "params": params });
        self.write_message(&msg).await.is_ok()
    }

    async fn send_response(&self, id: Value, result: Value) {
        let msg = json!({ "jsonrpc": "2.0", "id": id, "result": result });
        let _ = self.write_message(&msg).await;
    }

    async fn send_error_response(&self, id: Value, code: i64, message: &str) {
        let msg = json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } });
        let _ = self.write_message(&msg).await;
    }

    async fn send_request(
        self: &Arc<Self>,
        method: &str,
        params: Value,
        timeout_ms: u64,
        skip_ready_check: bool,
    ) -> Result<Value, RpcError> {
        if !skip_ready_check {
            self.ensure_ready().await.map_err(|e| RpcError {
                code: None,
                message: e.message,
                is_timeout: false,
            })?;
        }
        self.send_request_raw(method, params, timeout_ms).await
    }

    async fn send_request_raw(
        self: &Arc<Self>,
        method: &str,
        params: Value,
        timeout_ms: u64,
    ) -> Result<Value, RpcError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        {
            let mut inner = self.inner.lock().await;
            inner.pending.insert(id, tx);
        }
        let msg = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        if let Err(e) = self.write_message(&msg).await {
            self.inner.lock().await.pending.remove(&id);
            return Err(RpcError {
                code: None,
                message: e,
                is_timeout: false,
            });
        }
        if timeout_ms > 0 {
            match tokio::time::timeout(Duration::from_millis(timeout_ms), rx).await {
                Ok(Ok(res)) => res,
                Ok(Err(_)) => Err(RpcError {
                    code: None,
                    message: "ACP response channel closed".to_string(),
                    is_timeout: false,
                }),
                Err(_) => {
                    self.inner.lock().await.pending.remove(&id);
                    Err(RpcError {
                        code: None,
                        message: format!("ACP RPC timeout for {method} after {timeout_ms}ms"),
                        is_timeout: true,
                    })
                }
            }
        } else {
            match rx.await {
                Ok(res) => res,
                Err(_) => Err(RpcError {
                    code: None,
                    message: "ACP response channel closed".to_string(),
                    is_timeout: false,
                }),
            }
        }
    }

    async fn handle_line(&self, line: &str) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return;
        }
        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(_) => {
                let snip: String = trimmed.chars().take(200).collect();
                tracing::warn!("[acp] Ignoring non-JSON stdout line: {snip}");
                return;
            }
        };
        let has_id = msg.get("id").is_some();
        let method = msg.get("method").and_then(Value::as_str);

        // Response to our request
        if has_id && method.is_none() {
            let Some(id) = msg.get("id").and_then(Value::as_u64) else {
                return;
            };
            let tx = self.inner.lock().await.pending.remove(&id);
            if let Some(tx) = tx {
                if let Some(err) = msg.get("error") {
                    let code = err.get("code").and_then(Value::as_i64);
                    let m = err
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("ACP error")
                        .to_string();
                    let _ = tx.send(Err(RpcError {
                        code,
                        message: m,
                        is_timeout: false,
                    }));
                } else {
                    let res = msg.get("result").cloned().unwrap_or(Value::Null);
                    let _ = tx.send(Ok(res));
                }
            }
            return;
        }

        // Notification
        if let (Some(m), false) = (method, has_id) {
            self.handle_notification(m, msg.get("params")).await;
            return;
        }

        // Reverse RPC request from agent
        if let (Some(m), true) = (method, has_id) {
            let id = msg.get("id").cloned().unwrap_or(Value::Null);
            self.handle_agent_request(id, m, msg.get("params")).await;
        }
    }

    async fn handle_notification(&self, method: &str, params: Option<&Value>) {
        if method != "session/update" {
            return;
        }
        let Some(p) = params else { return };
        let Some(session_id) = p.get("sessionId").and_then(Value::as_str) else {
            return;
        };
        let Some(update) = p.get("update") else {
            return;
        };
        let kind = update
            .get("sessionUpdate")
            .or_else(|| update.get("type"))
            .and_then(Value::as_str)
            .unwrap_or("");

        let mut inner = self.inner.lock().await;
        if kind == "config_option_update" {
            let next_cfg = update
                .get("configOptions")
                .or_else(|| update.get("config_options"))
                .and_then(Value::as_array)
                .cloned();
            if let (Some(sess), Some(cfg)) = (inner.sessions.get_mut(session_id), next_cfg) {
                sess.config_options = cfg;
            }
            return;
        }
        if kind == "current_mode_update" {
            let next_mode = update
                .get("currentModeId")
                .or_else(|| update.get("modeId"))
                .cloned();
            if let (Some(sess), Some(nm)) = (inner.sessions.get_mut(session_id), next_mode) {
                if let Some(modes) = sess.modes.as_mut().and_then(Value::as_object_mut) {
                    modes.insert("currentModeId".to_string(), nm);
                }
            }
            return;
        }

        let Some(turn) = inner.active_turns.get_mut(session_id) else {
            return;
        };
        match kind {
            "agent_message_chunk" => {
                let chunk = extract_text_content(update.get("content"));
                if !chunk.is_empty() {
                    turn.text.push_str(&chunk);
                    if let Some(ref tx) = turn.emit {
                        let _ = tx.send(("text".to_string(), json!({"text": chunk})));
                    }
                }
            }
            "agent_thought_chunk" => {
                let chunk = extract_text_content(update.get("content"));
                if !chunk.is_empty() {
                    turn.thought.push_str(&chunk);
                    if let Some(ref tx) = turn.emit {
                        let _ = tx.send(("thought".to_string(), json!({"text": chunk})));
                    }
                }
            }
            "tool_call" => {
                turn.tool_calls.push(update.clone());
                if let Some(ref tx) = turn.emit {
                    let _ = tx.send(("tool_call".to_string(), json!({"toolCall": update})));
                }
            }
            "tool_call_update" => {
                let call_id = update.get("toolCallId").and_then(Value::as_str);
                if let Some(cid) = call_id {
                    if let Some(existing) = turn
                        .tool_calls
                        .iter_mut()
                        .find(|t| t.get("toolCallId").and_then(Value::as_str) == Some(cid))
                    {
                        if let (Some(eo), Some(uo)) =
                            (existing.as_object_mut(), update.as_object())
                        {
                            for (k, v) in uo {
                                eo.insert(k.clone(), v.clone());
                            }
                        }
                    } else {
                        turn.tool_calls.push(update.clone());
                    }
                } else {
                    turn.tool_calls.push(update.clone());
                }
                if let Some(ref tx) = turn.emit {
                    let _ = tx.send(("tool_call".to_string(), json!({"toolCall": update})));
                }
            }
            _ => {}
        }
    }

    async fn handle_agent_request(&self, id: Value, method: &str, params: Option<&Value>) {
        if method == "session/request_permission" {
            let sid = params
                .and_then(|p| p.get("sessionId"))
                .and_then(Value::as_str);
            let options = params
                .and_then(|p| p.get("options"))
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let cancelled = match sid {
                Some(s) => self
                    .inner
                    .lock()
                    .await
                    .active_turns
                    .get(s)
                    .map(|t| t.cancelled)
                    .unwrap_or(false),
                None => false,
            };
            if cancelled {
                self.send_response(id, json!({"outcome": {"outcome": "cancelled"}}))
                    .await;
                return;
            }
            let allow = self.cfg.permission_policy == "allow";
            let preferred: &[&str] = if allow {
                &["allow_once", "allow_always"]
            } else {
                &["reject_once", "reject_always"]
            };
            let prefix = if allow { "allow" } else { "reject" };
            let mut chosen: Option<&Value> = None;
            for k in preferred {
                chosen = options
                    .iter()
                    .find(|o| o.get("kind").and_then(Value::as_str) == Some(*k));
                if chosen.is_some() {
                    break;
                }
            }
            if chosen.is_none() {
                chosen = options.iter().find(|o| {
                    o.get("kind")
                        .and_then(Value::as_str)
                        .map(|s| s.starts_with(prefix))
                        .unwrap_or(false)
                });
            }
            if let Some(opt_id) = chosen.and_then(|c| c.get("optionId")) {
                self.send_response(
                    id,
                    json!({"outcome": {"outcome": "selected", "optionId": opt_id}}),
                )
                .await;
            } else {
                self.send_response(id, json!({"outcome": {"outcome": "cancelled"}}))
                    .await;
            }
            return;
        }
        self.send_error_response(
            id,
            -32601,
            &format!("Method not implemented by gateway: {method}"),
        )
        .await;
    }

    pub async fn get_options(self: &Arc<Self>) -> Result<Value, AppError> {
        self.get_options_cached(true).await
    }

    pub async fn get_options_cached(self: &Arc<Self>, force_refresh: bool) -> Result<Value, AppError> {
        self.ensure_ready().await?;
        if !force_refresh {
            let inner = self.inner.lock().await;
            if let Some((ts, ref cached)) = inner.options_cache {
                if now_ms().saturating_sub(ts) < OPTIONS_CACHE_TTL_MS {
                    return Ok(cached.clone());
                }
            }
        }
        let _opt_guard = self.options_lock.lock().await;
        if !force_refresh {
            let inner = self.inner.lock().await;
            if let Some((ts, ref cached)) = inner.options_cache {
                if now_ms().saturating_sub(ts) < OPTIONS_CACHE_TTL_MS {
                    return Ok(cached.clone());
                }
            }
        }
        let cwd = self.cfg.workspace_root.to_string_lossy().to_string();
        match self
            .send_request("session/options", json!({"cwd": cwd}), RPC_TIMEOUT_MS, false)
            .await
        {
            Ok(res) => {
                let cfg_opts = res
                    .get("configOptions")
                    .or_else(|| res.get("config_options"))
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let modes = res.get("modes").cloned();
                let normalized = normalize_options_response("session/options", cfg_opts, modes);
                self.inner.lock().await.options_cache = Some((now_ms(), normalized.clone()));
                return Ok(normalized);
            }
            Err(e) => {
                if !is_method_not_found(e.code, &e.message) {
                    tracing::warn!(
                        "[acp] session/options failed ({}); falling back to session/new probe",
                        e.message
                    );
                }
            }
        }
        let created = self
            .send_request(
                "session/new",
                json!({"cwd": cwd, "mcpServers": []}),
                RPC_TIMEOUT_MS,
                false,
            )
            .await?;
        let probe_id = created.get("sessionId").and_then(Value::as_str).map(ToString::to_string);
        let cfg_opts = created
            .get("configOptions")
            .or_else(|| created.get("config_options"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let modes = created.get("modes").cloned();
        if let Some(pid) = probe_id {
            let _ = self
                .send_request("session/close", json!({"sessionId": pid}), 15_000, false)
                .await;
            self.inner.lock().await.sessions.remove(&pid);
        }
        let normalized = normalize_options_response("session/new-probe", cfg_opts, modes);
        self.inner.lock().await.options_cache = Some((now_ms(), normalized.clone()));
        Ok(normalized)
    }

    async fn create_session(self: &Arc<Self>, cwd: &Path) -> Result<SessionState, AppError> {
        let res = self
            .send_request(
                "session/new",
                json!({"cwd": cwd.to_string_lossy(), "mcpServers": []}),
                RPC_TIMEOUT_MS,
                false,
            )
            .await?;
        let sid = res
            .get("sessionId")
            .and_then(Value::as_str)
            .ok_or_else(|| AppError::new(502, "ACP session/new did not return a sessionId"))?
            .to_string();
        let state = SessionState {
            id: sid.clone(),
            config_options: res
                .get("configOptions")
                .or_else(|| res.get("config_options"))
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default(),
            modes: res.get("modes").cloned(),
            last_used_at: now_ms(),
        };
        self.inner.lock().await.sessions.insert(sid, state.clone());
        Ok(state)
    }

    async fn ensure_session(
        self: &Arc<Self>,
        requested_id: Option<&str>,
        cwd: &Path,
    ) -> Result<SessionState, AppError> {
        let Some(sid) = requested_id.filter(|s| !s.is_empty()) else {
            return self.create_session(cwd).await;
        };
        {
            let mut inner = self.inner.lock().await;
            if let Some(s) = inner.sessions.get_mut(sid) {
                s.last_used_at = now_ms();
                return Ok(s.clone());
            }
        }
        let mut res: Option<Value> = None;
        if self.has_session_capability("resume").await {
            match self
                .send_request(
                    "session/resume",
                    json!({"sessionId": sid, "cwd": cwd.to_string_lossy(), "mcpServers": []}),
                    RPC_TIMEOUT_MS,
                    false,
                )
                .await
            {
                Ok(v) => res = Some(v),
                Err(e) => {
                    if !is_method_not_found(e.code, &e.message) {
                        return Err(e.into());
                    }
                }
            }
        }
        let loaded = match res {
            Some(v) => v,
            None => {
                if self.has_session_capability("load").await {
                    self.send_request(
                        "session/load",
                        json!({"sessionId": sid, "cwd": cwd.to_string_lossy(), "mcpServers": []}),
                        RPC_TIMEOUT_MS,
                        false,
                    )
                    .await?
                } else {
                    return Err(AppError::new(
                        501,
                        "ACP server does not support session/resume or session/load",
                    ));
                }
            }
        };
        let state = SessionState {
            id: sid.to_string(),
            config_options: loaded
                .get("configOptions")
                .or_else(|| loaded.get("config_options"))
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default(),
            modes: loaded.get("modes").cloned(),
            last_used_at: now_ms(),
        };
        self.inner
            .lock()
            .await
            .sessions
            .insert(sid.to_string(), state.clone());
        Ok(state)
    }

    async fn apply_config_options(
        self: &Arc<Self>,
        session: &mut SessionState,
        model: Option<&str>,
        effort: Option<&str>,
        mode: Option<&str>,
        lenient_effort: bool,
    ) -> Result<(), AppError> {
        let updates = [
            ("model", model, "model"),
            ("thought_level", effort, "effort"),
            ("mode", mode, "mode"),
        ];
        for (kind, val_opt, param_name) in updates {
            let Some(val) = val_opt.map(str::trim).filter(|s| !s.is_empty()) else {
                continue;
            };
            if let Some((idx, item)) = find_config_option_item(&session.config_options, kind) {
                let (matched, available) = match_option_value(item, val);
                let Some(hit) = matched else {
                    if kind == "thought_level" && lenient_effort {
                        tracing::debug!(
                            "[acp:{}] Ignoring unsupported thought_level \"{val}\" in compat mode",
                            self.cfg.label
                        );
                        continue;
                    }
                    let avail: Vec<Value> = available
                        .iter()
                        .map(|o| {
                            json!({
                                "value": o.get("value").cloned().unwrap_or(Value::Null),
                                "name": o.get("name").cloned().unwrap_or(Value::Null),
                            })
                        })
                        .collect();
                    return Err(AppError::with_details(
                        400,
                        format!("Unknown {param_name}: \"{val}\""),
                        json!({"available": avail}),
                    ));
                };
                let target_val = hit.get("value").cloned().unwrap_or(Value::Null);
                if item.get("currentValue") == Some(&target_val) {
                    continue;
                }
                let cfg_id = item.get("id").cloned().unwrap_or(Value::Null);
                let res = self
                    .send_request(
                        "session/set_config_option",
                        json!({
                            "sessionId": session.id,
                            "configId": cfg_id,
                            "value": target_val,
                        }),
                        RPC_TIMEOUT_MS,
                        false,
                    )
                    .await?;
                if let Some(next_cfg) = res
                    .get("configOptions")
                    .or_else(|| res.get("config_options"))
                    .and_then(Value::as_array)
                    .cloned()
                {
                    session.config_options = next_cfg;
                } else if let Some(obj) = session.config_options[idx].as_object_mut() {
                    obj.insert("currentValue".to_string(), target_val);
                }
                if let Some(s) = self.inner.lock().await.sessions.get_mut(&session.id) {
                    s.config_options = session.config_options.clone();
                }
            } else if kind == "mode" {
                let mut mode_id = val.to_string();
                let avail_modes = session
                    .modes
                    .as_ref()
                    .and_then(|m| m.get("availableModes"))
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                if !avail_modes.is_empty() {
                    let needle = mode_id.to_lowercase();
                    let hit = avail_modes.iter().find(|m| {
                        m.get("id")
                            .and_then(Value::as_str)
                            .map(|s| s.trim().to_lowercase() == needle)
                            .unwrap_or(false)
                            || m.get("name")
                                .and_then(Value::as_str)
                                .map(|s| s.trim().to_lowercase() == needle)
                                .unwrap_or(false)
                    });
                    let Some(h) = hit else {
                        let av: Vec<Value> = avail_modes
                            .iter()
                            .map(|m| {
                                json!({
                                    "id": m.get("id").cloned().unwrap_or(Value::Null),
                                    "name": m.get("name").cloned().unwrap_or(Value::Null),
                                })
                            })
                            .collect();
                        return Err(AppError::with_details(
                            400,
                            format!("Unknown mode: \"{val}\""),
                            json!({"available": av}),
                        ));
                    };
                    mode_id = h
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or(&mode_id)
                        .to_string();
                }
                let current_mode = session
                    .modes
                    .as_ref()
                    .and_then(|m| m.get("currentModeId"))
                    .and_then(Value::as_str);
                if current_mode == Some(mode_id.as_str()) {
                    continue;
                }
                self.send_request(
                    "session/set_mode",
                    json!({"sessionId": session.id, "modeId": mode_id}),
                    RPC_TIMEOUT_MS,
                    false,
                )
                .await?;
                if let Some(modes) = session.modes.as_mut().and_then(Value::as_object_mut) {
                    modes.insert("currentModeId".to_string(), json!(mode_id));
                }
                if let Some(s) = self.inner.lock().await.sessions.get_mut(&session.id) {
                    s.modes = session.modes.clone();
                }
            } else {
                if kind == "thought_level" && lenient_effort {
                    continue;
                }
                return Err(AppError::new(
                    400,
                    format!("ACP session does not expose config option for \"{param_name}\""),
                ));
            }
        }
        Ok(())
    }

    pub async fn cancel_session(&self, session_id: &str) -> bool {
        if let Some(t) = self.inner.lock().await.active_turns.get_mut(session_id) {
            t.cancelled = true;
        }
        self.send_notification("session/cancel", json!({"sessionId": session_id}))
            .await
    }

    /// Close and drop a session from this client's memory so the next resume
    /// re-reads fresh state from the shared conversations directory.
    /// Returns `true` when the session is no longer open on this client.
    pub async fn evict_session(self: &Arc<Self>, session_id: &str) -> bool {
        let should_cancel = {
            let inner = self.inner.lock().await;
            inner.ready && inner.active_turns.contains_key(session_id)
        };
        if should_cancel {
            self.cancel_session(session_id).await;
        }
        let lock = self.session_lock(session_id).await;
        let _guard = lock.lock().await;
        let should_close = {
            let inner = self.inner.lock().await;
            inner.ready && inner.sessions.contains_key(session_id)
        };
        if !should_close {
            let mut inner = self.inner.lock().await;
            inner.sessions.remove(session_id);
            inner.active_turns.remove(session_id);
            return true;
        }
        let closed_ok = match self
            .send_request("session/close", json!({"sessionId": session_id}), 10_000, false)
            .await
        {
            Ok(_) => true,
            Err(e) if is_method_not_found(e.code, &e.message) => {
                tracing::warn!(
                    "[acp:{}] session/close unsupported during eviction of {session_id}: {}",
                    self.cfg.label,
                    e.message
                );
                true
            }
            Err(e) => {
                tracing::error!(
                    "[acp:{}] session/close failed during eviction of {session_id}: {}",
                    self.cfg.label,
                    e.message
                );
                false
            }
        };
        let mut inner = self.inner.lock().await;
        if closed_ok || !inner.ready {
            inner.sessions.remove(session_id);
            inner.active_turns.remove(session_id);
            true
        } else {
            false
        }
    }

    pub async fn close_session(self: &Arc<Self>, session_id: &str) {
        let has_turn = {
            let inner = self.inner.lock().await;
            inner.active_turns.contains_key(session_id)
        };
        if has_turn {
            self.cancel_session(session_id).await;
        }
        let lock = self.session_lock(session_id).await;
        let _guard = lock.lock().await;
        let is_ready = self.inner.lock().await.ready;
        if is_ready {
            if let Err(e) = self
                .send_request("session/close", json!({"sessionId": session_id}), 15_000, false)
                .await
            {
                if !is_method_not_found(e.code, &e.message) {
                    tracing::warn!("[acp] session/close({session_id}) warning: {}", e.message);
                }
            }
        }
        let mut inner = self.inner.lock().await;
        inner.sessions.remove(session_id);
        inner.active_turns.remove(session_id);
        drop(inner);
        self.session_locks.lock().await.remove(session_id);
    }

    pub async fn ask(
        self: &Arc<Self>,
        prompt: String,
        session_id: Option<String>,
        cwd: Option<String>,
        model: Option<String>,
        effort: Option<String>,
        mode: Option<String>,
        timeout_ms: Option<u64>,
        emit: Option<mpsc::UnboundedSender<(String, Value)>>,
    ) -> Result<Value, AppError> {
        self.ask_blocks(
            vec![json!({"type": "text", "text": prompt})],
            session_id,
            cwd,
            model,
            effort,
            mode,
            timeout_ms,
            emit,
            false,
            false,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn ask_blocks(
        self: &Arc<Self>,
        prompt_blocks: Vec<Value>,
        session_id: Option<String>,
        cwd: Option<String>,
        model: Option<String>,
        effort: Option<String>,
        mode: Option<String>,
        timeout_ms: Option<u64>,
        emit: Option<mpsc::UnboundedSender<(String, Value)>>,
        auto_close: bool,
        lenient_effort: bool,
        session_tx: Option<oneshot::Sender<String>>,
    ) -> Result<Value, AppError> {
        self.ensure_ready().await?;
        let resolved_cwd = resolve_workspace_cwd(&self.cfg.workspace_root, cwd.as_deref())?;
        let effective_timeout = timeout_ms.filter(|&t| t > 0).unwrap_or(self.cfg.timeout_ms);

        let (mut session, _guard) = if let Some(ref sid) = session_id {
            let lock = self.session_lock(sid).await;
            let guard = lock.lock_owned().await;
            let s = self.ensure_session(Some(sid), &resolved_cwd).await?;
            (s, guard)
        } else {
            let s = self.create_session(&resolved_cwd).await?;
            let lock = self.session_lock(&s.id).await;
            let guard = lock.lock_owned().await;
            (s, guard)
        };

        let sid = session.id.clone();
        if let Some(tx) = session_tx {
            let _ = tx.send(sid.clone());
        }

        if let Err(e) = self
            .apply_config_options(
                &mut session,
                model.as_deref(),
                effort.as_deref(),
                mode.as_deref(),
                lenient_effort,
            )
            .await
        {
            if auto_close {
                self.close_session_unlocked(&sid).await;
            }
            return Err(e);
        }

        self.inner.lock().await.active_turns.insert(
            sid.clone(),
            TurnContext {
                text: String::new(),
                thought: String::new(),
                tool_calls: Vec::new(),
                cancelled: false,
                timed_out: false,
                emit,
            },
        );

        let cancel_handle = if effective_timeout > 0 {
            let this = self.clone();
            let sid_c = sid.clone();
            Some(tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(effective_timeout)).await;
                if let Some(t) = this.inner.lock().await.active_turns.get_mut(&sid_c) {
                    t.timed_out = true;
                    t.cancelled = true;
                }
                let _ = this
                    .send_notification("session/cancel", json!({"sessionId": sid_c}))
                    .await;
            }))
        } else {
            None
        };

        let rpc_timeout = if effective_timeout > 0 {
            effective_timeout + 5_000
        } else {
            0
        };
        let prompt_res = self
            .send_request(
                "session/prompt",
                json!({
                    "sessionId": sid,
                    "prompt": prompt_blocks,
                }),
                rpc_timeout,
                false,
            )
            .await;

        if let Some(h) = cancel_handle {
            h.abort();
        }
        let turn = self.inner.lock().await.active_turns.remove(&sid);
        let (text, thought, tool_calls, timed_out) = match turn {
            Some(t) => (t.text, t.thought, t.tool_calls, t.timed_out),
            None => (String::new(), String::new(), Vec::new(), false),
        };

        let result = match prompt_res {
            Ok(res) => {
                if let Some(s) = self.inner.lock().await.sessions.get_mut(&sid) {
                    s.last_used_at = now_ms();
                }
                let stop_reason = res
                    .get("stopReason")
                    .cloned()
                    .unwrap_or_else(|| if timed_out { json!("timeout") } else { Value::Null });
                let mut out = json!({
                    "sessionId": sid,
                    "text": text,
                    "thought": thought,
                    "toolCalls": tool_calls,
                    "stopReason": stop_reason,
                });
                let usage = res
                    .get("usage")
                    .or_else(|| res.get("_meta").and_then(|m| m.get("usage")));
                if let Some(u) = usage {
                    out.as_object_mut()
                        .unwrap()
                        .insert("usage".to_string(), u.clone());
                }
                if timed_out {
                    out.as_object_mut()
                        .unwrap()
                        .insert("timedOut".to_string(), json!(true));
                }
                Ok(out)
            }
            Err(e) => {
                if timed_out || e.is_timeout {
                    let _ = self.cancel_session(&sid).await;
                    Err(AppError::new(
                        504,
                        format!("Request timed out after {effective_timeout}ms"),
                    ))
                } else {
                    Err(e.into())
                }
            }
        };

        if auto_close {
            self.close_session_unlocked(&sid).await;
        }
        result
    }

    async fn close_session_unlocked(self: &Arc<Self>, session_id: &str) {
        let is_ready = self.inner.lock().await.ready;
        if is_ready {
            if let Err(e) = self
                .send_request("session/close", json!({"sessionId": session_id}), 15_000, false)
                .await
            {
                if !is_method_not_found(e.code, &e.message) {
                    tracing::warn!("[acp:{}] session/close({session_id}) warning: {}", self.cfg.label, e.message);
                }
            }
        }
        let mut inner = self.inner.lock().await;
        inner.sessions.remove(session_id);
        inner.active_turns.remove(session_id);
        drop(inner);
        self.session_locks.lock().await.remove(session_id);
    }

    pub async fn shutdown(&self) {
        self.shutting_down.store(true, Ordering::Relaxed);
        self.cleanup_state("Gateway shutting down", None).await;
    }
}
