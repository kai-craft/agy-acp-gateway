use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use tokio::sync::{mpsc, Mutex};

use crate::acp::{AcpClient, AppError, Config};

const AUTH_FILES: &[&str] = &[
    "antigravity-cli/antigravity-oauth-token-unified",
    "antigravity-cli/antigravity-oauth-token-unified-session",
    "antigravity-cli/antigravity-oauth-token",
    "oauth_creds.json",
    "google_accounts.json",
];

const PRIMARY_AUTH_FILES: &[&str] = &[
    "antigravity-cli/antigravity-oauth-token-unified",
    "antigravity-cli/antigravity-oauth-token",
    "oauth_creds.json",
];

const SHARED_GEMINI_ITEMS: &[&str] = &["GEMINI.md", "config"];
const SHARED_SETTINGS_ITEMS: &[&str] = &["settings.json"];
const SHARED_SESSION_ITEMS: &[&str] = &["conversations", "brain", "annotations", "scratch"];

fn is_valid_profile_name(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('.')
        && name.len() <= 64
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

fn file_mtime_secs(path: &Path) -> u64 {
    std::fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn ensure_symlink(link_path: &Path, target: &Path) -> Result<(), String> {
    if !target.exists() {
        return Ok(());
    }
    if let Ok(meta) = std::fs::symlink_metadata(link_path) {
        if meta.file_type().is_symlink() {
            if let Ok(cur) = std::fs::read_link(link_path) {
                if cur == target {
                    return Ok(());
                }
            }
            let _ = std::fs::remove_file(link_path);
        } else {
            // Do not blindly delete an existing real directory/file; warn and leave it
            tracing::warn!(
                "[pool] Skipping symlink {} (real path already exists)",
                link_path.display()
            );
            return Ok(());
        }
    }
    #[cfg(unix)]
    std::os::unix::fs::symlink(target, link_path).map_err(|e| {
        format!(
            "Failed to symlink {} -> {}: {e}",
            link_path.display(),
            target.display()
        )
    })?;
    Ok(())
}

fn sync_profile_home(
    profile_name: &str,
    profiles_dir: &Path,
    pool_root: &Path,
    shared_gemini_dir: &Path,
    shared_sessions: bool,
) -> Result<(PathBuf, bool), String> {
    let src_dir = profiles_dir.join(profile_name);
    let home_dir = pool_root.join(profile_name);
    let pool_gemini = home_dir.join(".gemini");
    let pool_agy = pool_gemini.join("antigravity-cli");
    let shared_agy = shared_gemini_dir.join("antigravity-cli");

    std::fs::create_dir_all(&pool_agy)
        .map_err(|e| format!("Failed to create {}: {e}", pool_agy.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&pool_gemini, std::fs::Permissions::from_mode(0o700));
        let _ = std::fs::set_permissions(&pool_agy, std::fs::Permissions::from_mode(0o700));
    }

    if shared_sessions {
        // Ensure shared directories exist before symlinking
        for d in ["conversations", "brain", "annotations"] {
            let p = shared_agy.join(d);
            if !p.exists() {
                let _ = std::fs::create_dir_all(&p);
            }
        }
    }

    // Copy auth token files only when missing or source is newer
    let mut has_token = false;
    for rel in AUTH_FILES {
        let src = src_dir.join(rel);
        let dst = pool_gemini.join(rel);
        if src.is_file() {
            if let Some(parent) = dst.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let src_m = file_mtime_secs(&src);
            let dst_exists = dst.is_file();
            let dst_m = if dst_exists { file_mtime_secs(&dst) } else { 0 };
            if !dst_exists || src_m > dst_m {
                std::fs::copy(&src, &dst).map_err(|e| {
                    format!(
                        "Failed to copy auth file {} -> {}: {e}",
                        src.display(),
                        dst.display()
                    )
                })?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = std::fs::set_permissions(&dst, std::fs::Permissions::from_mode(0o600));
                }
            }
        }
        if PRIMARY_AUTH_FILES.contains(rel) {
            if let Ok(m) = std::fs::metadata(&dst) {
                if m.is_file() && m.len() > 0 {
                    has_token = true;
                }
            }
        }
    }

    // Copy installation_id once if absent (isolated per profile home otherwise)
    let inst_src = shared_agy.join("installation_id");
    let inst_dst = pool_agy.join("installation_id");
    if inst_src.is_file() && !inst_dst.exists() {
        let _ = std::fs::copy(&inst_src, &inst_dst);
    }

    // Always share rules/config/settings; share session directories only when shared_sessions=true
    for item in SHARED_GEMINI_ITEMS {
        let _ = ensure_symlink(&pool_gemini.join(item), &shared_gemini_dir.join(item));
    }
    for item in SHARED_SETTINGS_ITEMS {
        let _ = ensure_symlink(&pool_agy.join(item), &shared_agy.join(item));
    }
    for item in SHARED_SESSION_ITEMS {
        let link_path = pool_agy.join(item);
        if shared_sessions {
            let _ = ensure_symlink(&link_path, &shared_agy.join(item));
        } else {
            // Isolated mode: unlink symlink (without touching shared data!) and create real per-profile dir
            if let Ok(meta) = std::fs::symlink_metadata(&link_path) {
                if meta.file_type().is_symlink() {
                    let _ = std::fs::remove_file(&link_path);
                }
            }
            if !link_path.exists() {
                let _ = std::fs::create_dir_all(&link_path);
            }
        }
    }

    Ok((home_dir, has_token))
}

fn read_default_profile(profiles_dir: &Path, explicit: Option<&str>, available: &[String]) -> Option<String> {
    if let Some(exp) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        if available.iter().any(|p| p == exp) {
            return Some(exp.to_string());
        }
    }
    let cur_file = profiles_dir.join(".current");
    if let Ok(content) = std::fs::read_to_string(&cur_file) {
        let cur = content.trim();
        if !cur.is_empty() && available.iter().any(|p| p == cur) {
            return Some(cur.to_string());
        }
    }
    available.first().cloned()
}

pub struct PoolManager {
    pub base_cfg: Config,
    pub profiles_dir: Option<PathBuf>,
    pub pool_root: PathBuf,
    pub shared_gemini_dir: PathBuf,
    pub explicit_default: Option<String>,
    pub prewarm_all: bool,
    pub shared_sessions: bool,
    single_client: Option<Arc<AcpClient>>,
    clients: Mutex<HashMap<String, (Arc<AcpClient>, bool)>>, // name -> (client, has_token)
    default_profile: Mutex<Option<String>>,
    session_locks: Mutex<HashMap<String, Arc<Mutex<()>>>>,
    last_profile_by_session: Mutex<HashMap<String, String>>,
    touched_profiles_by_session: Mutex<HashMap<String, HashSet<String>>>,
}

impl PoolManager {
    pub fn new(
        base_cfg: Config,
        profiles_dir: Option<PathBuf>,
        pool_root: PathBuf,
        shared_gemini_dir: PathBuf,
        explicit_default: Option<String>,
        prewarm_all: bool,
        shared_sessions: bool,
    ) -> Arc<Self> {
        let single_client = if profiles_dir.is_none() {
            Some(AcpClient::new(base_cfg.clone()))
        } else {
            None
        };
        Arc::new(Self {
            base_cfg,
            profiles_dir,
            pool_root,
            shared_gemini_dir,
            explicit_default,
            prewarm_all,
            shared_sessions,
            single_client,
            clients: Mutex::new(HashMap::new()),
            default_profile: Mutex::new(None),
            session_locks: Mutex::new(HashMap::new()),
            last_profile_by_session: Mutex::new(HashMap::new()),
            touched_profiles_by_session: Mutex::new(HashMap::new()),
        })
    }

    pub fn is_pool_mode(&self) -> bool {
        self.profiles_dir.is_some()
    }

    async fn session_lock(&self, session_id: &str) -> Arc<Mutex<()>> {
        let mut map = self.session_locks.lock().await;
        map.entry(session_id.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    }

    pub async fn reload_profiles(&self) -> Result<Value, AppError> {
        let Some(ref profiles_dir) = self.profiles_dir else {
            return Ok(json!({"mode": "single", "profiles": []}));
        };
        if !profiles_dir.is_dir() {
            return Err(AppError::new(
                500,
                format!("PROFILES_DIR does not exist: {}", profiles_dir.display()),
            ));
        }
        let mut names = Vec::new();
        let entries = std::fs::read_dir(profiles_dir)
            .map_err(|e| AppError::new(500, format!("Failed to read PROFILES_DIR: {e}")))?;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    if is_valid_profile_name(name) {
                        names.push(name.to_string());
                    }
                }
            }
        }
        names.sort();

        let name_set: HashSet<String> = names.iter().cloned().collect();
        let mut removed = Vec::new();
        let mut added = Vec::new();
        let mut updated = Vec::new();

        // Prepare/sync homes first outside the clients lock
        let mut prepared = Vec::new();
        for name in &names {
            match sync_profile_home(
                name,
                profiles_dir,
                &self.pool_root,
                &self.shared_gemini_dir,
                self.shared_sessions,
            ) {
                Ok((home_dir, has_token)) => prepared.push((name.clone(), home_dir, has_token)),
                Err(e) => {
                    tracing::error!("[pool] Failed to sync profile {name}: {e}");
                }
            }
        }

        let valid_names: Vec<String> = prepared.iter().map(|(n, _, _)| n.clone()).collect();
        let new_default = read_default_profile(
            profiles_dir,
            self.explicit_default.as_deref(),
            &valid_names,
        );

        let to_shutdown = {
            let mut map = self.clients.lock().await;
            let stale: Vec<String> = map
                .keys()
                .filter(|k| !name_set.contains(*k))
                .cloned()
                .collect();
            let mut shutdown_list = Vec::new();
            for k in stale {
                if let Some((c, _)) = map.remove(&k) {
                    shutdown_list.push(c);
                    removed.push(k);
                }
            }
            for (name, home_dir, has_token) in prepared {
                if let Some((_, ht)) = map.get_mut(&name) {
                    *ht = has_token;
                    updated.push(name);
                } else {
                    let mut pcfg = self.base_cfg.clone();
                    pcfg.home_override = Some(home_dir);
                    pcfg.label = name.clone();
                    map.insert(name.clone(), (AcpClient::new(pcfg), has_token));
                    added.push(name);
                }
            }
            shutdown_list
        };

        for c in to_shutdown {
            c.shutdown().await;
        }

        *self.default_profile.lock().await = new_default.clone();
        tracing::info!(
            "[pool] Loaded {} profile(s) (default={:?}, added={:?}, removed={:?})",
            valid_names.len(),
            new_default,
            added,
            removed
        );
        Ok(json!({
            "mode": "pool",
            "defaultProfile": new_default,
            "added": added,
            "removed": removed,
            "profiles": valid_names,
        }))
    }

    pub async fn prewarm(&self) {
        if let Some(ref c) = self.single_client {
            if let Err(e) = c.ensure_ready().await {
                tracing::error!("[acp] Initial startup failed (will retry on request): {}", e.message);
            }
            return;
        }
        if let Err(e) = self.reload_profiles().await {
            tracing::error!("[pool] Initial profile scan failed: {}", e.message);
            return;
        }
        let default_name = self.default_profile.lock().await.clone();
        let targets: Vec<(String, Arc<AcpClient>)> = {
            let map = self.clients.lock().await;
            map.iter()
                .filter(|(name, (_, has_token))| {
                    *has_token && (self.prewarm_all || default_name.as_deref() == Some(name.as_str()))
                })
                .map(|(n, (c, _))| (n.clone(), c.clone()))
                .collect()
        };
        for (name, client) in targets {
            tokio::spawn(async move {
                if let Err(e) = client.ensure_ready().await {
                    tracing::error!("[pool:{name}] Prewarm failed (will retry on request): {}", e.message);
                }
            });
        }
    }

    async fn resolve_client(&self, requested_profile: Option<&str>) -> Result<(String, Arc<AcpClient>), AppError> {
        if let Some(ref c) = self.single_client {
            return Ok(("default".to_string(), c.clone()));
        }
        let target = match requested_profile.map(str::trim).filter(|s| !s.is_empty()) {
            Some(p) => p.to_string(),
            None => self
                .default_profile
                .lock()
                .await
                .clone()
                .ok_or_else(|| AppError::new(503, "No AGY profiles configured in pool"))?,
        };
        let map = self.clients.lock().await;
        if let Some((client, _)) = map.get(&target) {
            Ok((target, client.clone()))
        } else {
            let avail: Vec<String> = {
                let mut v: Vec<String> = map.keys().cloned().collect();
                v.sort();
                v
            };
            Err(AppError::with_details(
                400,
                format!("Unknown profile: \"{target}\""),
                json!({"available": avail}),
            ))
        }
    }

    pub async fn get_health(&self) -> Value {
        if let Some(ref c) = self.single_client {
            let mut st = c.get_status().await;
            st.as_object_mut()
                .unwrap()
                .insert("mode".to_string(), json!("single"));
            return st;
        }
        let default_name = self.default_profile.lock().await.clone();
        let snapshot: Vec<(String, Arc<AcpClient>, bool)> = {
            let map = self.clients.lock().await;
            map.iter()
                .map(|(n, (c, ht))| (n.clone(), c.clone(), *ht))
                .collect()
        };
        let total = snapshot.len();
        let mut online = 0usize;
        let mut total_sessions = 0usize;
        let mut default_ready = false;
        let mut agent_info = None;
        for (name, client, _) in snapshot {
            let st = client.get_status().await;
            let ready = st.get("acpReady").and_then(Value::as_bool).unwrap_or(false);
            if ready {
                online += 1;
            }
            total_sessions += st
                .get("activeSessions")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            if default_name.as_deref() == Some(name.as_str()) {
                default_ready = ready;
                if let Some(info) = st.get("agentInfo") {
                    agent_info = Some(info.clone());
                }
            } else if agent_info.is_none() {
                if let Some(info) = st.get("agentInfo") {
                    agent_info = Some(info.clone());
                }
            }
        }
        let mut out = json!({
            "ok": true,
            "mode": "pool",
            "sharedSessions": self.shared_sessions,
            "acpReady": online > 0 && (default_ready || default_name.is_none() || online > 0),
            "defaultProfile": default_name,
            "onlineProfiles": online,
            "totalProfiles": total,
            "activeSessions": total_sessions,
        });
        if let Some(info) = agent_info {
            out.as_object_mut()
                .unwrap()
                .insert("agentInfo".to_string(), info);
        }
        out
    }

    pub async fn list_profiles(&self) -> Value {
        if let Some(ref c) = self.single_client {
            let st = c.get_status().await;
            return json!({
                "mode": "single",
                "defaultProfile": "default",
                "profiles": [{
                    "name": "default",
                    "isDefault": true,
                    "hasToken": true,
                    "acpReady": st.get("acpReady").cloned().unwrap_or(json!(false)),
                    "activeSessions": st.get("activeSessions").cloned().unwrap_or(json!(0)),
                    "agentInfo": st.get("agentInfo").cloned().unwrap_or(Value::Null),
                }]
            });
        }
        let default_name = self.default_profile.lock().await.clone();
        let mut entries: Vec<(String, Arc<AcpClient>, bool)> = {
            let map = self.clients.lock().await;
            map.iter()
                .map(|(n, (c, ht))| (n.clone(), c.clone(), *ht))
                .collect()
        };
        entries.sort_by(|a, b| a.0.cmp(&b.0));

        let mut list = Vec::new();
        for (name, client, has_token) in entries {
            let st = client.get_status().await;
            list.push(json!({
                "name": name,
                "isDefault": default_name.as_deref() == Some(name.as_str()),
                "hasToken": has_token,
                "acpReady": st.get("acpReady").cloned().unwrap_or(json!(false)),
                "activeSessions": st.get("activeSessions").cloned().unwrap_or(json!(0)),
                "agentInfo": st.get("agentInfo").cloned().unwrap_or(Value::Null),
            }));
        }
        json!({
            "mode": "pool",
            "sharedSessions": self.shared_sessions,
            "defaultProfile": default_name,
            "profiles": list,
        })
    }

    pub async fn get_options(&self, profile: Option<&str>) -> Result<Value, AppError> {
        let (name, client) = self.resolve_client(profile).await?;
        let mut val = client.get_options().await?;
        if let Some(obj) = val.as_object_mut() {
            obj.insert("profile".to_string(), json!(name));
        }
        Ok(val)
    }

    pub async fn ask(
        &self,
        prompt: String,
        session_id: Option<String>,
        profile: Option<String>,
        cwd: Option<String>,
        model: Option<String>,
        effort: Option<String>,
        mode: Option<String>,
        timeout_ms: Option<u64>,
        emit: Option<mpsc::UnboundedSender<(String, Value)>>,
    ) -> Result<Value, AppError> {
        let (prof_name, client) = self.resolve_client(profile.as_deref()).await?;

        // Serialize cross-account access to the same shared sessionId and
        // evict the session from the previous profile so it re-reads from shared disk next time.
        let _global_guard = if let Some(ref sid) = session_id {
            let lock = self.session_lock(sid).await;
            Some(lock)
        } else {
            None
        };
        let _locked = match _global_guard {
            Some(ref l) => Some(l.lock().await),
            None => None,
        };

        if let Some(ref sid) = session_id {
            let prev = self
                .last_profile_by_session
                .lock()
                .await
                .get(sid)
                .cloned();
            if let Some(prev_name) = prev {
                if prev_name != prof_name {
                    if !self.shared_sessions {
                        return Err(AppError::with_details(
                            409,
                            format!(
                                "Session \"{sid}\" belongs to profile \"{prev_name}\" while SHARED_SESSIONS=false"
                            ),
                            json!({"ownerProfile": prev_name, "requestedProfile": prof_name}),
                        ));
                    }
                    let prev_client = self
                        .clients
                        .lock()
                        .await
                        .get(&prev_name)
                        .map(|(c, _)| c.clone());
                    if let Some(pc) = prev_client {
                        tracing::info!(
                            "[pool] Session {sid} handing off from {prev_name} -> {prof_name}"
                        );
                        pc.evict_session(sid).await;
                    }
                    // If the target profile previously cached this session in memory
                    // (e.g. A -> B -> A), restart its idle subprocess so it re-reads the
                    // fresh SQLite WAL from the shared conversations directory.
                    let target_was_stale = self
                        .touched_profiles_by_session
                        .lock()
                        .await
                        .get(sid)
                        .map(|set| set.contains(&prof_name))
                        .unwrap_or(false);
                    if target_was_stale && client.active_turns_count().await == 0 {
                        tracing::info!(
                            "[pool] Refreshing {prof_name} subprocess to load latest shared session {sid}"
                        );
                        let _ = client.restart().await;
                        let mut touched = self.touched_profiles_by_session.lock().await;
                        for set in touched.values_mut() {
                            set.remove(&prof_name);
                        }
                    }
                }
            }
        }

        let mut res = client
            .ask(
                prompt,
                session_id.clone(),
                cwd,
                model,
                effort,
                mode,
                timeout_ms,
                emit,
            )
            .await?;

        if let Some(out_sid) = res.get("sessionId").and_then(Value::as_str) {
            self.last_profile_by_session
                .lock()
                .await
                .insert(out_sid.to_string(), prof_name.clone());
            self.touched_profiles_by_session
                .lock()
                .await
                .entry(out_sid.to_string())
                .or_default()
                .insert(prof_name.clone());
        }
        if let Some(obj) = res.as_object_mut() {
            obj.insert("profile".to_string(), json!(prof_name));
        }
        Ok(res)
    }

    pub async fn cancel_session(&self, session_id: &str, profile: Option<&str>) -> bool {
        if let Some(p) = profile.filter(|s| !s.trim().is_empty()) {
            if let Ok((_, client)) = self.resolve_client(Some(p)).await {
                return client.cancel_session(session_id).await;
            }
            return false;
        }
        if let Some(ref c) = self.single_client {
            return c.cancel_session(session_id).await;
        }
        if let Some(owner) = self
            .last_profile_by_session
            .lock()
            .await
            .get(session_id)
            .cloned()
        {
            let client = self
                .clients
                .lock()
                .await
                .get(&owner)
                .map(|(c, _)| c.clone());
            if let Some(c) = client {
                return c.cancel_session(session_id).await;
            }
        }
        false
    }

    pub async fn close_session(&self, session_id: &str, profile: Option<&str>) {
        if let Some(p) = profile.filter(|s| !s.trim().is_empty()) {
            if let Ok((_, client)) = self.resolve_client(Some(p)).await {
                client.close_session(session_id).await;
            }
            self.last_profile_by_session.lock().await.remove(session_id);
            return;
        }
        if let Some(ref c) = self.single_client {
            c.close_session(session_id).await;
            return;
        }
        let all: Vec<Arc<AcpClient>> = self
            .clients
            .lock()
            .await
            .values()
            .map(|(c, _)| c.clone())
            .collect();
        for c in all {
            c.evict_session(session_id).await;
        }
        self.last_profile_by_session.lock().await.remove(session_id);
        self.touched_profiles_by_session.lock().await.remove(session_id);
    }

    pub async fn shutdown(&self) {
        if let Some(ref c) = self.single_client {
            c.shutdown().await;
            return;
        }
        let all: Vec<Arc<AcpClient>> = self
            .clients
            .lock()
            .await
            .values()
            .map(|(c, _)| c.clone())
            .collect();
        for c in all {
            c.shutdown().await;
        }
    }
}
