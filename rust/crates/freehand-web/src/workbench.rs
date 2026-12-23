pub use crate::pty_terminal::TerminalHub;
pub use crate::sqlite_state::WorkbenchStateStore;

use axum::http::StatusCode;
use freehand_core::auth::{resolve_credential, AuthStore};
use freehand_core::config::{
    default_api_base_for_provider, default_model_for_provider, ensure_dir_0700, find_git_root,
    freehand_home, lookup_model_metadata, write_atomic_0600, SessionConfig, UserConfig, SERVICES,
};
use freehand_core::session::{sessions_root, SessionHandle};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command as StdCommand, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use tokio::sync::broadcast;

/// Optional native desktop hooks provided when `freehand-web` runs embedded inside `freehand-desktop` (Tauri v2).
pub trait DesktopBridge: Send + Sync {
    fn pick_folder(&self) -> Option<String>;
    fn last_folder(&self) -> Option<String>;
    fn remember_folder(&self, folder: Option<String>);
    fn save_as(&self, default_name: &str) -> Option<String>;
    fn start_dragging(&self);
    fn attention(&self);
    fn focus_window(&self);
    fn notify(&self, title: &str, body: &str, session_id: &str);
    fn save_ui_recovery(&self, changes: &Value);
    fn ack_ui_recovery(&self, changes: &Value);
    fn subscribe_commands(&self) -> broadcast::Receiver<Value>;
}

#[derive(Debug, Clone)]
pub struct WorkbenchApiError {
    pub status: StatusCode,
    pub code: String,
    pub message: String,
}

impl WorkbenchApiError {
    pub fn new(status: StatusCode, code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            status,
            code: code.into(),
            message: message.into(),
        }
    }

    pub fn bad_request(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "workbench", msg)
    }

    pub fn forbidden(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::FORBIDDEN, "workbench", msg)
    }

    pub fn not_found(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, "not_found", msg)
    }

    pub fn conflict(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::CONFLICT, "refused", msg)
    }
}

impl fmt::Display for WorkbenchApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for WorkbenchApiError {}

pub const ADVANCED_KEYS: &[&str] = &[
    "provider",
    "model",
    "api_base",
    "api_key_env",
    "auth",
    "reasoning_effort",
    "gateway",
    "request_extra",
    "bash_timeout_s",
    "retry_budget_s",
    "shell_environment_policy",
    "request_max_retries",
    "stream_max_retries",
    "unbounded_connection_retries",
    "stream_idle_timeout_ms",
    "compaction",
    "context_window",
    "max_output_tokens",
    "image_max_bytes",
    "model_options",
    "service_tier",
];

pub const CONNECTION_KEYS: &[&str] = &[
    "provider",
    "model",
    "api_base",
    "api_key_env",
    "auth",
    "reasoning_effort",
    "gateway",
    "request_extra",
    "context_window",
    "max_output_tokens",
    "image_max_bytes",
    "model_options",
    "service_tier",
];

pub fn resolve_inside_root(
    base_root: &Path,
    raw_sub: &str,
    must_exist: bool,
) -> Result<PathBuf, WorkbenchApiError> {
    if raw_sub.chars().any(|c| (c as u32) < 32) {
        return Err(WorkbenchApiError::bad_request("Invalid path."));
    }
    let canon_root = fs::canonicalize(base_root).unwrap_or_else(|_| base_root.to_path_buf());
    if raw_sub.is_empty() || raw_sub == "." {
        if must_exist && !canon_root.exists() {
            return Err(WorkbenchApiError::not_found("That path no longer exists."));
        }
        return Ok(canon_root);
    }
    let rel_p = Path::new(raw_sub);
    for comp in rel_p.components() {
        if matches!(comp, std::path::Component::ParentDir) {
            return Err(WorkbenchApiError::forbidden(
                "That path is outside this working folder.",
            ));
        }
    }
    let joined = canon_root.join(rel_p);
    if must_exist {
        let canon_target = fs::canonicalize(&joined)
            .map_err(|_| WorkbenchApiError::not_found("That path no longer exists."))?;
        if !canon_target.starts_with(&canon_root) {
            return Err(WorkbenchApiError::forbidden(
                "That path is outside this working folder.",
            ));
        }
        Ok(canon_target)
    } else {
        if let Some(parent) = joined.parent() {
            if parent.exists() {
                let canon_parent = fs::canonicalize(parent)
                    .map_err(|_| WorkbenchApiError::bad_request("Invalid path."))?;
                if !canon_parent.starts_with(&canon_root) {
                    return Err(WorkbenchApiError::forbidden(
                        "That path is outside this working folder.",
                    ));
                }
            }
        }
        Ok(joined)
    }
}

pub fn config_problem() -> Option<String> {
    UserConfig::try_load().err().map(|e| e.to_string())
}

pub fn repair_config(confirm: bool) -> Result<Value, WorkbenchApiError> {
    if !confirm || config_problem().is_none() {
        return Err(WorkbenchApiError::bad_request(
            "Only an invalid config can be reset here.",
        ));
    }
    let path = UserConfig::path();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let backup = path.with_file_name(format!("config.recovery-{nanos}.json"));
    fs::rename(&path, &backup)
        .map_err(|e| WorkbenchApiError::conflict(format!("Could not back up config.json: {e}")))?;
    write_atomic_0600(&path, b"{}\n")
        .map_err(|e| WorkbenchApiError::conflict(format!("Could not write config.json: {e}")))?;
    Ok(json!({ "backup": backup.to_string_lossy() }))
}

// =========================================================================
// Multi-Connection CRUD
// =========================================================================

fn flat_connection_config(cfg: &UserConfig) -> Map<String, Value> {
    let mut m = Map::new();
    let provider = cfg
        .provider
        .clone()
        .unwrap_or_else(|| "openai-responses".into());
    m.insert("provider".into(), Value::String(provider));
    if let Some(ref model) = cfg.model {
        m.insert("model".into(), Value::String(model.clone()));
    }
    if let Some(ref base) = cfg.api_base {
        m.insert("api_base".into(), Value::String(base.clone()));
    }
    if let Some(ref env) = cfg.api_key_env {
        m.insert("api_key_env".into(), Value::String(env.clone()));
    }
    if let Some(ref eff) = cfg.reasoning_effort {
        m.insert("reasoning_effort".into(), Value::String(eff.clone()));
    }
    for k in CONNECTION_KEYS {
        if !m.contains_key(*k) {
            if let Some(v) = cfg.extra.get(*k) {
                m.insert((*k).to_string(), v.clone());
            }
        }
    }
    m
}

fn apply_connection_config_to_user(cfg: &mut UserConfig, conn_cfg: &Map<String, Value>) {
    let provider = conn_cfg
        .get("provider")
        .and_then(|v| v.as_str())
        .unwrap_or("openai-responses")
        .to_string();
    cfg.provider = Some(provider);
    cfg.model = conn_cfg
        .get("model")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    cfg.api_base = conn_cfg
        .get("api_base")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    cfg.api_key_env = conn_cfg
        .get("api_key_env")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string());
    if let Some(eff) = conn_cfg.get("reasoning_effort").and_then(|v| v.as_str()) {
        cfg.reasoning_effort = Some(eff.to_string());
    }
    for &k in CONNECTION_KEYS {
        if matches!(
            k,
            "provider" | "model" | "api_base" | "api_key_env" | "reasoning_effort"
        ) {
            continue;
        }
        match conn_cfg.get(k) {
            Some(v) if !v.is_null() => {
                cfg.extra.insert(k.to_string(), v.clone());
            }
            _ => {
                cfg.extra.remove(k);
            }
        }
    }
}

fn connection_label(conn_cfg: &Map<String, Value>) -> String {
    let prov = conn_cfg
        .get("provider")
        .and_then(|v| v.as_str())
        .unwrap_or("openai-responses");
    if prov == "copilot" {
        return "GitHub Copilot".into();
    }
    if conn_cfg.get("gateway").filter(|v| !v.is_null()).is_some() {
        return "Gateway".into();
    }
    let base = conn_cfg
        .get("api_base")
        .and_then(|v| v.as_str())
        .unwrap_or_else(|| default_api_base_for_provider(prov))
        .trim_end_matches('/');
    let env = conn_cfg
        .get("api_key_env")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    for svc in SERVICES {
        if svc.provider == prov
            && svc
                .api_base
                .trim_end_matches('/')
                .eq_ignore_ascii_case(base)
            && svc.api_key_env.unwrap_or("") == env
        {
            return svc.name.to_string();
        }
    }
    "Current connection".into()
}

fn credential_profile(conn_cfg: &Map<String, Value>) -> SessionConfig {
    let mut profile = session_config_from_connection_map("current", conn_cfg);
    if let Some(gateway) = conn_cfg
        .get("gateway")
        .filter(|g| g["api_base"].is_string())
    {
        profile.api_base = gateway["api_base"].as_str().unwrap_or_default().to_owned();
        profile.api_key_env = gateway["api_key_env"].as_str().map(String::from);
        profile.auth = "auto".into();
    }
    profile
}

pub fn compute_connection_credential(conn_cfg: &Map<String, Value>) -> Value {
    let prov = conn_cfg
        .get("provider")
        .and_then(|v| v.as_str())
        .unwrap_or("openai-responses");
    let auth_mode = conn_cfg
        .get("auth")
        .and_then(|v| v.as_str())
        .unwrap_or("auto");

    if auth_mode == "none" {
        return json!({
            "source": "none",
            "variable": "",
            "ready": true,
            "saved": false,
        });
    }

    let store = AuthStore::load();
    let base = conn_cfg
        .get("api_base")
        .and_then(|v| v.as_str())
        .unwrap_or_else(|| default_api_base_for_provider(prov))
        .trim_end_matches('/');
    let explicit_env = conn_cfg
        .get("gateway")
        .and_then(|g| g.get("api_key_env"))
        .and_then(|v| v.as_str())
        .or_else(|| conn_cfg.get("api_key_env").and_then(|v| v.as_str()))
        .filter(|s| !s.is_empty());

    let is_openai_official =
        prov == "openai-responses" && base.eq_ignore_ascii_case("https://api.openai.com/v1");
    if is_openai_official
        && !conn_cfg.contains_key("gateway")
        && (auth_mode == "chatgpt"
            || (auth_mode == "auto" && matches!(explicit_env, None | Some("OPENAI_API_KEY"))))
        && store.active_account().is_some()
    {
        return json!({
            "source": "sign-in",
            "variable": "",
            "ready": true,
            "saved": false,
        });
    }

    let profile = credential_profile(conn_cfg);
    let key = freehand_core::auth::key_env_for_config(&profile);
    let env_var = key.as_deref().unwrap_or("");
    let in_env = !env_var.is_empty()
        && std::env::var(env_var)
            .ok()
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false);
    let in_saved = !env_var.is_empty()
        && store
            .api_keys
            .get(env_var)
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false);

    let source = if in_env {
        "environment"
    } else if in_saved {
        "saved"
    } else if !matches!(auth_mode, "chatgpt" | "google")
        && freehand_core::auth::local_endpoint(&profile.api_base)
    {
        "none"
    } else {
        ""
    };

    json!({
        "source": source,
        "variable": env_var,
        "ready": !source.is_empty(),
        "saved": in_saved,
    })
}

pub fn materialize_connections(cfg: &UserConfig) -> (String, BTreeMap<String, Value>) {
    let mut profiles = cfg.connections.clone();
    let (_, merged_active) = cfg.effective_connection_config();

    let active_cid = match cfg.active_connection.as_ref() {
        Some(cid) if profiles.contains_key(cid) => cid.clone(),
        _ if profiles.contains_key("current") && cfg.active_connection.is_none() => {
            "current".to_string()
        }
        _ => {
            let cid = if !profiles.contains_key("current") {
                "current".to_string()
            } else {
                uuid::Uuid::new_v4().simple().to_string()[..12].to_string()
            };
            profiles.insert(
                cid.clone(),
                json!({
                    "name": connection_label(&merged_active),
                    "config": Value::Object(merged_active.clone()),
                }),
            );
            cid
        }
    };

    if let Some(Value::Object(ref mut active_prof)) = profiles.get_mut(&active_cid) {
        active_prof.insert("config".into(), Value::Object(merged_active));
    }

    (active_cid, profiles)
}

pub fn connections_overview() -> Value {
    let cfg = UserConfig::load();
    let (active_cid, profiles) = materialize_connections(&cfg);

    let mut items = Vec::with_capacity(profiles.len());
    for (cid, prof) in &profiles {
        let name = prof
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or(cid)
            .to_string();
        let conn_cfg = prof
            .get("config")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();
        let prov = conn_cfg
            .get("provider")
            .and_then(|v| v.as_str())
            .unwrap_or("openai-responses");
        let models = prof
            .get("models")
            .filter(|m| m.is_array())
            .cloned()
            .unwrap_or(Value::Null);
        items.push(json!({
            "id": cid,
            "name": name,
            "config": conn_cfg,
            "credential": compute_connection_credential(&conn_cfg),
            "default_model": default_model_for_provider(prov),
            "models": models,
        }));
    }

    let mut presets = vec![
        json!({
            "id": "custom",
            "name": "Custom compatible service",
            "config": { "provider": "openai-chat", "auth": "api_key" }
        }),
        json!({
            "id": "copilot",
            "name": "GitHub Copilot",
            "config": { "provider": "copilot", "auth": "auto" }
        }),
        json!({
            "id": "chatgpt",
            "name": "ChatGPT sign-in",
            "config": { "provider": "openai-responses", "auth": "chatgpt" }
        }),
        json!({
            "id": "ollama",
            "name": "Ollama (local)",
            "config": { "provider": "openai-chat", "api_base": "http://localhost:11434/v1", "auth": "none" }
        }),
        json!({
            "id": "lmstudio",
            "name": "LM Studio (local)",
            "config": { "provider": "openai-chat", "api_base": "http://localhost:1234/v1", "auth": "none" }
        }),
    ];

    for s in SERVICES {
        if matches!(s.id, "copilot" | "chatgpt") {
            continue;
        }
        presets.push(json!({
            "id": s.id,
            "name": s.name,
            "config": {
                "provider": s.provider,
                "api_base": s.api_base,
                "api_key_env": s.api_key_env,
                "auth": if s.api_key_env.is_some() { "api_key" } else { "auto" },
            }
        }));
    }

    json!({
        "active": active_cid,
        "items": items,
        "presets": presets,
    })
}

fn validate_endpoint_url(raw: &str) -> Result<String, WorkbenchApiError> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.contains('{') || trimmed.contains('}') {
        return Err(WorkbenchApiError::bad_request(
            "Fill in the region, resource or project in the service's address.",
        ));
    }
    if !(trimmed.starts_with("https://") || trimmed.starts_with("http://")) {
        return Err(WorkbenchApiError::bad_request(
            "Use an http(s) endpoint URL.",
        ));
    }
    if let Some(rest) = trimmed.strip_prefix("http://") {
        let host_port = rest.split('/').next().unwrap_or("");
        let host = if host_port.starts_with('[') {
            host_port
                .split(']')
                .next()
                .unwrap_or("")
                .trim_start_matches('[')
        } else {
            host_port.split(':').next().unwrap_or("")
        };
        if !matches!(host, "127.0.0.1" | "localhost" | "::1") {
            return Err(WorkbenchApiError::bad_request(
                "Remote endpoints must use HTTPS. HTTP is allowed only on loopback.",
            ));
        }
    }
    Ok(trimmed.to_string())
}

fn is_valid_connection_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 80
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

fn clean_models_list(val: Option<&Value>) -> Result<Vec<String>, WorkbenchApiError> {
    let Some(arr) = val.and_then(|v| v.as_array()) else {
        return Err(WorkbenchApiError::bad_request(
            "models is a list of model IDs.",
        ));
    };
    let mut clean = Vec::new();
    let mut seen = HashSet::new();
    for item in arr {
        let Some(s) = item.as_str() else {
            return Err(WorkbenchApiError::bad_request(
                "models is a list of model IDs.",
            ));
        };
        let t = s.trim();
        if t.is_empty() {
            continue;
        }
        if t.len() > 1000 || t.chars().any(|c| (c as u32) < 32 || c == '\x7f') {
            return Err(WorkbenchApiError::bad_request(
                "Each model ID must be 1-1000 characters without control characters.",
            ));
        }
        if seen.insert(t.to_string()) {
            clean.push(t.to_string());
        }
    }
    if clean.len() > 1000 {
        return Err(WorkbenchApiError::bad_request(
            "models is a list of up to 1000 model IDs.",
        ));
    }
    Ok(clean)
}

pub fn mutate_connection(body: &Value) -> Result<Value, WorkbenchApiError> {
    let operation = body
        .get("operation")
        .and_then(|v| v.as_str())
        .unwrap_or("save");
    let given_cid = body.get("id").and_then(|v| v.as_str());
    if let Some(cid) = given_cid {
        if !is_valid_connection_id(cid) {
            return Err(WorkbenchApiError::bad_request("Invalid connection ID."));
        }
    }

    let mut user_cfg = UserConfig::load();
    let (mut active_cid, mut profiles) = materialize_connections(&user_cfg);

    if let Some(cid) = given_cid {
        if !profiles.contains_key(cid) {
            return Err(WorkbenchApiError::not_found("Connection not found."));
        }
    }

    let mut check_required = false;
    let out_cid = match operation {
        "save" => {
            let name = body
                .get("name")
                .and_then(|v| v.as_str())
                .map(|s| s.trim())
                .filter(|s| !s.is_empty() && s.len() <= 80)
                .ok_or_else(|| {
                    WorkbenchApiError::bad_request("Name the connection (1-80 characters).")
                })?;
            let raw_cfg = body
                .get("config")
                .and_then(|v| v.as_object())
                .ok_or_else(|| WorkbenchApiError::bad_request("Missing connection config."))?;

            let mut clean_cfg = Map::new();
            for (k, v) in raw_cfg {
                if !CONNECTION_KEYS.contains(&k.as_str()) {
                    return Err(WorkbenchApiError::bad_request(format!(
                        "Unknown connection setting '{k}'."
                    )));
                }
                if !v.is_null() {
                    clean_cfg.insert(k.clone(), v.clone());
                }
            }
            if !clean_cfg.contains_key("provider") {
                clean_cfg.insert("provider".into(), Value::String("openai-responses".into()));
            }
            if let Some(base_str) = clean_cfg.get("api_base").and_then(|v| v.as_str()) {
                let valid_base = validate_endpoint_url(base_str)?;
                clean_cfg.insert("api_base".into(), Value::String(valid_base));
            }

            let cid = match given_cid {
                Some(c) => c.to_string(),
                None => {
                    if profiles.len() >= 100 {
                        return Err(WorkbenchApiError::bad_request(
                            "At most 100 connections may be saved.",
                        ));
                    }
                    uuid::Uuid::new_v4().simple().to_string()[..12].to_string()
                }
            };

            let prov = clean_cfg
                .get("provider")
                .and_then(|v| v.as_str())
                .unwrap_or("openai-responses")
                .to_string();
            let auth_mode = clean_cfg
                .get("auth")
                .and_then(|v| v.as_str())
                .unwrap_or("auto")
                .to_string();

            if !clean_cfg.contains_key("api_key_env")
                && !clean_cfg.contains_key("gateway")
                && cid != "current"
                && prov != "copilot"
                && !matches!(auth_mode.as_str(), "google" | "chatgpt" | "none")
            {
                clean_cfg.insert(
                    "api_key_env".into(),
                    Value::String(format!(
                        "FREEHAND_CONNECTION_{}_API_KEY",
                        cid.to_uppercase()
                    )),
                );
            }

            let key = body
                .get("key")
                .and_then(|v| v.as_str())
                .map(|s| s.trim())
                .filter(|s| !s.is_empty());
            let remove_key = body
                .get("remove_key")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if key.is_some() && remove_key {
                return Err(WorkbenchApiError::bad_request(
                    "Choose either replacing or removing the key.",
                ));
            }

            let previous = profiles.get(&cid).cloned();
            check_required = previous.is_none() || key.is_some() || remove_key;

            if key.is_some() || remove_key {
                let profile = credential_profile(&clean_cfg);
                let env_name =
                    freehand_core::auth::key_env_for_config(&profile).ok_or_else(|| {
                        WorkbenchApiError::bad_request(
                            "Name the environment variable that holds the key for this address.",
                        )
                    })?;
                let mut store = AuthStore::try_load()
                    .map_err(|e| WorkbenchApiError::conflict(e.to_string()))?;
                if let Some(secret) = key {
                    store.api_keys.insert(env_name, secret.to_string());
                } else {
                    store.api_keys.remove(&env_name);
                }
                store
                    .save()
                    .map_err(|e| WorkbenchApiError::conflict(e.to_string()))?;
            }

            let mut profile_obj = Map::new();
            profile_obj.insert("name".into(), Value::String(name.to_string()));
            profile_obj.insert("config".into(), Value::Object(clean_cfg.clone()));
            if let Some(prev_models) = previous
                .as_ref()
                .and_then(|p| p.get("models"))
                .filter(|m| m.is_array())
            {
                profile_obj.insert("models".into(), prev_models.clone());
            }
            profiles.insert(cid.clone(), Value::Object(profile_obj));

            let make_default = body
                .get("default")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if make_default || cid == active_cid {
                active_cid = cid.clone();
                apply_connection_config_to_user(&mut user_cfg, &clean_cfg);
            }
            cid
        }
        "activate" => {
            let cid = given_cid
                .ok_or_else(|| WorkbenchApiError::bad_request("Choose a connection."))?
                .to_string();
            let prof = profiles
                .get_mut(&cid)
                .and_then(|p| p.as_object_mut())
                .ok_or_else(|| WorkbenchApiError::not_found("Connection not found."))?;
            let mut conn_cfg = prof
                .get("config")
                .and_then(|c| c.as_object())
                .cloned()
                .unwrap_or_default();
            if let Some(m) = body.get("model").and_then(|v| v.as_str()) {
                let trimmed = m.trim();
                if trimmed.is_empty() || trimmed.len() > 200 {
                    return Err(WorkbenchApiError::bad_request(
                        "Choose a model (1-200 characters).",
                    ));
                }
                conn_cfg.insert("model".into(), Value::String(trimmed.to_string()));
                prof.insert("config".into(), Value::Object(conn_cfg.clone()));
            }
            active_cid = cid.clone();
            apply_connection_config_to_user(&mut user_cfg, &conn_cfg);
            cid
        }
        "models" => {
            let cid = given_cid
                .ok_or_else(|| WorkbenchApiError::bad_request("Choose a connection."))?
                .to_string();
            let models = clean_models_list(body.get("models"))?;
            let prof = profiles
                .get_mut(&cid)
                .and_then(|p| p.as_object_mut())
                .ok_or_else(|| WorkbenchApiError::not_found("Connection not found."))?;
            if models.is_empty() {
                prof.remove("models");
            } else {
                prof.insert("models".into(), json!(models));
            }
            cid
        }
        "delete" => {
            let cid = given_cid
                .ok_or_else(|| WorkbenchApiError::bad_request("Choose a connection."))?
                .to_string();
            if cid == active_cid {
                return Err(WorkbenchApiError::conflict(
                    "Choose another default connection before deleting this one.",
                ));
            }
            if body.get("confirm").and_then(|v| v.as_bool()) != Some(true) {
                return Err(WorkbenchApiError::bad_request(
                    "Confirm connection removal.",
                ));
            }
            profiles.remove(&cid);
            cid
        }
        _ => {
            return Err(WorkbenchApiError::bad_request(
                "Unknown connection operation.",
            ));
        }
    };

    user_cfg.active_connection = Some(active_cid);
    user_cfg.connections = profiles;
    user_cfg
        .save()
        .map_err(|e| WorkbenchApiError::conflict(format!("Could not save connection: {e}")))?;

    Ok(json!({
        "id": out_cid,
        "ok": true,
        "check_required": check_required,
    }))
}

pub fn compute_models_scope(
    connection_id: &str,
    provider: &str,
    api_base: &str,
    api_key_env: Option<&str>,
    auth: &str,
    gateway: Option<&Value>,
) -> String {
    let cid = if connection_id.trim().is_empty() {
        "current"
    } else {
        connection_id.trim()
    };
    let prov = if provider.trim().is_empty() {
        "openai-responses"
    } else {
        provider.trim()
    };
    let base = if api_base.trim().is_empty() {
        default_api_base_for_provider(prov)
    } else {
        api_base.trim()
    }
    .trim_end_matches('/');
    let env_key = api_key_env.unwrap_or("").trim();
    let auth_mode = if auth.trim().is_empty() {
        "auto"
    } else {
        auth.trim()
    };
    let gw_json = gateway
        .filter(|v| !v.is_null())
        .and_then(|v| serde_json::to_string(v).ok())
        .unwrap_or_default();

    let mut hasher = Sha256::new();
    hasher.update(format!("{cid}|{prov}|{base}|{env_key}|{auth_mode}|{gw_json}").as_bytes());
    hex::encode(hasher.finalize())
}

const MODELS_CACHE_TTL: Duration = Duration::from_secs(600);

type LiveModels = Mutex<HashMap<String, (Instant, Vec<String>)>>;
type ModelUpdate = (
    String,
    Option<String>,
    Option<u64>,
    Option<String>,
    Option<Value>,
);

fn live_models_cache() -> &'static LiveModels {
    static CACHE: OnceLock<LiveModels> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn merge_discovered_models_into_disk_cache(entries: &[ModelUpdate]) {
    if entries.is_empty() {
        return;
    }
    let cache_path = freehand_home().join("models.json");
    let mut doc: Value = fs::read_to_string(&cache_path)
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_else(|| json!({}));
    let Some(root) = doc.as_object_mut() else {
        return;
    };
    if !root.get("models").map(|m| m.is_object()).unwrap_or(false) {
        root.insert("models".into(), json!({}));
    }
    if let Some(models_map) = root.get_mut("models").and_then(|m| m.as_object_mut()) {
        for (slug, display_name, cw, vis, modalities) in entries {
            if slug.is_empty() {
                continue;
            }
            let mut entry_obj = models_map
                .get(slug)
                .and_then(|e| e.as_object())
                .cloned()
                .unwrap_or_default();
            if let Some(dn) = display_name {
                entry_obj.insert("display_name".into(), Value::String(dn.clone()));
            }
            if let Some(w) = cw {
                if *w > 0 {
                    entry_obj.insert("context_window".into(), json!(w));
                }
            }
            if let Some(v) = vis {
                entry_obj.insert("visibility".into(), Value::String(v.clone()));
            }
            if let Some(mods) = modalities {
                entry_obj.insert("input_modalities".into(), mods.clone());
            }
            models_map.insert(slug.clone(), Value::Object(entry_obj));
        }
    }
    root.insert("fetched".into(), json!(freehand_core::session::now_unix()));
    if let Ok(bytes) = serde_json::to_vec_pretty(&doc) {
        let _ = write_atomic_0600(&cache_path, &bytes);
    }
}

fn cached_openai_models_from_disk() -> Vec<String> {
    let cache_path = freehand_home().join("models.json");
    let Ok(raw) = fs::read_to_string(cache_path) else {
        return Vec::new();
    };
    let Ok(doc) = serde_json::from_str::<Value>(&raw) else {
        return Vec::new();
    };
    let Some(models_map) = doc.get("models").and_then(|m| m.as_object()) else {
        return Vec::new();
    };
    let mut slugs: Vec<String> = models_map
        .iter()
        .filter_map(|(slug, info)| {
            let vis = info
                .get("visibility")
                .and_then(|v| v.as_str())
                .unwrap_or("list");
            if vis != "list" || slug.is_empty() || slug.contains('/') || slug.starts_with("claude")
            {
                return None;
            }
            Some(slug.clone())
        })
        .collect();
    slugs.sort_by(|a, b| b.cmp(a));
    slugs
}

async fn try_fetch_live_models(cfg: &SessionConfig) -> Option<Vec<String>> {
    if cfg.auth == "google" || cfg.provider == "vertex" || cfg.provider == "vertex-claude" {
        return None;
    }

    let target_cfg = if let Some(gw) = cfg.extra.get("gateway").and_then(|g| g.as_object()) {
        let gw_base = gw
            .get("api_base")
            .and_then(|v| v.as_str())?
            .trim()
            .to_string();
        if gw_base.is_empty() {
            return None;
        }
        let gw_env = gw
            .get("api_key_env")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        SessionConfig {
            provider: "openai-chat".to_string(),
            model: cfg.model.clone(),
            api_base: gw_base,
            api_key_env: gw_env,
            auth: "auto".to_string(),
            ..cfg.clone()
        }
    } else {
        cfg.clone()
    };

    // Never wrap OAuth refresh inside a short timeout: refresh token rotation must complete cleanly.
    let resolved = resolve_credential(&target_cfg).await.ok();
    let token = resolved.as_ref().map(|c| c.token.as_str()).unwrap_or("");

    let can_fetch = !token.is_empty()
        || freehand_core::auth::local_endpoint(&target_cfg.api_base)
        || target_cfg.provider == "openai-chat"
        || target_cfg.auth == "none";
    if !can_fetch {
        return None;
    }

    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(4))
        .build()
        .ok()?;

    let base = target_cfg.api_base.trim_end_matches('/');
    let req = if target_cfg.provider == "anthropic" {
        if token.is_empty() {
            return None;
        }
        let url = if base.ends_with("/v1") {
            format!("{base}/models?limit=1000")
        } else {
            format!("{base}/v1/models?limit=1000")
        };
        client
            .get(&url)
            .header("Accept", "application/json")
            .header("User-Agent", format!("freehand/{}", freehand_core::VERSION))
            .header("x-api-key", token)
            .header("anthropic-version", "2023-06-01")
    } else {
        let url = format!("{base}/models");
        let mut r = client
            .get(&url)
            .header("Accept", "application/json")
            .header("User-Agent", format!("freehand/{}", freehand_core::VERSION));
        if !token.is_empty() {
            r = r.header("Authorization", format!("Bearer {token}"));
        }
        r
    };

    let resp = req.send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let data: Value = resp.json().await.ok()?;

    let mut slugs = Vec::new();
    let mut seen = HashSet::new();
    let mut disk_updates = Vec::new();

    if let Some(arr) = data.get("models").and_then(|m| m.as_array()) {
        for item in arr {
            let Some(slug) = item
                .get("slug")
                .or_else(|| item.get("id"))
                .and_then(|v| v.as_str())
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let vis = item
                .get("visibility")
                .and_then(|v| v.as_str())
                .unwrap_or("list");
            let dn = item
                .get("display_name")
                .or_else(|| item.get("name"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let cw = item.get("context_window").and_then(|v| v.as_u64());
            let mods = item.get("input_modalities").cloned();
            disk_updates.push((slug.to_string(), dn, cw, Some(vis.to_string()), mods));
            if vis == "list" && seen.insert(slug.to_string()) {
                slugs.push(slug.to_string());
            }
        }
    } else if let Some(arr) = data.get("data").and_then(|m| m.as_array()) {
        for item in arr {
            let Some(slug) = item
                .get("id")
                .or_else(|| item.get("slug"))
                .and_then(|v| v.as_str())
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let dn = item
                .get("display_name")
                .or_else(|| item.get("name"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let cw = item
                .get("context_window")
                .or_else(|| item.get("context_length"))
                .or_else(|| item.get("max_model_len"))
                .or_else(|| item.get("input_token_limit"))
                .or_else(|| item.get("max_input_tokens"))
                .and_then(|v| v.as_u64())
                .or_else(|| {
                    item.get("top_provider")
                        .and_then(|tp| tp.get("context_length"))
                        .and_then(|v| v.as_u64())
                });
            disk_updates.push((slug.to_string(), dn, cw, None, None));
            if seen.insert(slug.to_string()) {
                slugs.push(slug.to_string());
            }
        }
    }

    merge_discovered_models_into_disk_cache(&disk_updates);
    if slugs.is_empty() {
        None
    } else {
        Some(slugs)
    }
}

pub async fn discover_models_for_config(
    cfg: &SessionConfig,
    curated_fn: impl Fn(&str, &str) -> Vec<String>,
) -> Vec<String> {
    let cache_key = compute_models_scope(
        "cache",
        &cfg.provider,
        &cfg.api_base,
        cfg.api_key_env.as_deref(),
        &cfg.auth,
        cfg.extra.get("gateway"),
    );

    if let Ok(guard) = live_models_cache().lock() {
        if let Some((ts, cached)) = guard.get(&cache_key) {
            if ts.elapsed() < MODELS_CACHE_TTL && !cached.is_empty() {
                let mut out = cached.clone();
                if !cfg.model.is_empty() && !out.iter().any(|m| m == &cfg.model) {
                    out.insert(0, cfg.model.clone());
                }
                return out;
            }
        }
    }

    if let Some(mut live) = try_fetch_live_models(cfg).await {
        if let Ok(mut guard) = live_models_cache().lock() {
            guard.insert(cache_key, (Instant::now(), live.clone()));
        }
        if !cfg.model.is_empty() && !live.iter().any(|m| m == &cfg.model) {
            live.insert(0, cfg.model.clone());
        }
        return live;
    }

    let mut fallback = Vec::new();
    let is_official_openai = cfg.provider == "openai-responses"
        && cfg
            .api_base
            .trim_end_matches('/')
            .eq_ignore_ascii_case("https://api.openai.com/v1");
    if is_official_openai {
        for m in cached_openai_models_from_disk() {
            if !fallback.contains(&m) {
                fallback.push(m);
            }
        }
    }
    for m in curated_fn(&cfg.provider, &cfg.model) {
        if !fallback.contains(&m) {
            fallback.push(m);
        }
    }
    if !cfg.model.is_empty() && !fallback.iter().any(|m| m == &cfg.model) {
        fallback.insert(0, cfg.model.clone());
    }
    fallback
}

pub fn session_config_from_connection_map(
    cid: &str,
    conn_cfg: &Map<String, Value>,
) -> SessionConfig {
    let prov = conn_cfg
        .get("provider")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("openai-responses")
        .to_string();
    let model = conn_cfg
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| default_model_for_provider(&prov))
        .to_string();
    let api_base = conn_cfg
        .get("api_base")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| default_api_base_for_provider(&prov))
        .to_string();
    let api_key_env = conn_cfg
        .get("api_key_env")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let auth = conn_cfg
        .get("auth")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("auto")
        .to_string();
    let effort = conn_cfg
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("high")
        .to_string();
    let mut extra = Map::new();
    extra.insert("connection_id".into(), Value::String(cid.to_string()));
    if let Some(gw) = conn_cfg.get("gateway") {
        if !gw.is_null() {
            extra.insert("gateway".into(), gw.clone());
        }
    }
    SessionConfig {
        provider: prov,
        model,
        api_base,
        api_key_env,
        auth,
        reasoning_effort: effort,
        extra,
        ..SessionConfig::default()
    }
}

pub async fn connection_models(
    cid: &str,
    curated_fn: impl Fn(&str, &str) -> Vec<String>,
) -> Result<Value, WorkbenchApiError> {
    let cfg = UserConfig::load();
    let (_, profiles) = materialize_connections(&cfg);
    let prof = profiles
        .get(cid)
        .ok_or_else(|| WorkbenchApiError::not_found("Connection not found."))?;
    let conn_cfg = prof
        .get("config")
        .and_then(|c| c.as_object())
        .cloned()
        .unwrap_or_default();
    let sess_cfg = session_config_from_connection_map(cid, &conn_cfg);
    let current = sess_cfg.model.clone();

    let saved: Option<Vec<String>> = prof
        .get("models")
        .and_then(|m| m.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .filter(|s| !s.is_empty())
                .collect()
        })
        .filter(|v: &Vec<String>| !v.is_empty());

    let models = match saved {
        Some(list) => list,
        None => discover_models_for_config(&sess_cfg, curated_fn).await,
    };
    let models_scope = compute_models_scope(
        cid,
        &sess_cfg.provider,
        &sess_cfg.api_base,
        sess_cfg.api_key_env.as_deref(),
        &sess_cfg.auth,
        sess_cfg.extra.get("gateway"),
    );
    let mut metadata = Map::new();
    let mut efforts = Map::new();
    for m in &models {
        let md = lookup_model_metadata(m);
        efforts.insert(m.clone(), json!(md.efforts));
        metadata.insert(
            m.clone(),
            json!({
                "context_window": md.context_window,
                "max_output_tokens": md.max_output_tokens,
                "efforts": md.efforts,
            }),
        );
    }

    Ok(json!({
        "models": models,
        "current": current,
        "models_scope": models_scope,
        "efforts": efforts,
        "metadata": metadata,
    }))
}

// =========================================================================
// CSV / TSV Preview (`GET /api/workbench/csv`)
// =========================================================================

pub fn parse_csv_rows(text: &str, delimiter: u8, max_rows: usize) -> (Vec<Vec<String>>, bool) {
    let clean = text.strip_prefix('\u{feff}').unwrap_or(text);
    let bytes = clean.as_bytes();
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut current_row: Vec<String> = Vec::new();
    let mut field: Vec<u8> = Vec::new();
    let mut in_quotes = false;
    let mut cut = false;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if in_quotes {
            if b == b'"' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                    field.push(b'"');
                    i += 2;
                    continue;
                } else {
                    in_quotes = false;
                    i += 1;
                    continue;
                }
            } else {
                field.push(b);
                i += 1;
            }
        } else if b == b'"' && field.is_empty() {
            in_quotes = true;
            i += 1;
        } else if b == delimiter {
            if current_row.len() < 100 {
                current_row.push(String::from_utf8_lossy(&field).into_owned());
            }
            field.clear();
            i += 1;
        } else if b == b'\r' || b == b'\n' {
            if b == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i += 1;
            }
            if current_row.len() < 100 {
                current_row.push(String::from_utf8_lossy(&field).into_owned());
            }
            field.clear();
            if rows.len() >= max_rows {
                cut = true;
                current_row.clear();
                break;
            }
            rows.push(std::mem::take(&mut current_row));
            i += 1;
        } else {
            field.push(b);
            i += 1;
        }
    }

    if !cut && (!field.is_empty() || !current_row.is_empty()) {
        if current_row.len() < 100 {
            current_row.push(String::from_utf8_lossy(&field).into_owned());
        }
        if rows.len() >= max_rows {
            cut = true;
        } else {
            rows.push(current_row);
        }
    }

    (rows, cut)
}

pub fn read_csv_preview(
    workdir: &Path,
    raw_path: &str,
    max_rows: usize,
) -> Result<Value, WorkbenchApiError> {
    let resolved = resolve_inside_root(workdir, raw_path, true)?;
    let meta = fs::metadata(&resolved)
        .map_err(|_| WorkbenchApiError::not_found("That path no longer exists."))?;
    if !meta.is_file() || meta.len() > 2_000_000 {
        return Err(WorkbenchApiError::bad_request(
            "CSV preview is limited to 2 MB.",
        ));
    }
    let bytes = fs::read(&resolved)
        .map_err(|_| WorkbenchApiError::not_found("Could not read CSV file."))?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|_| WorkbenchApiError::bad_request("CSV must be UTF-8 encoded."))?;
    let is_tsv = resolved
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("tsv"))
        .unwrap_or(false);
    let (rows, cut) = parse_csv_rows(text, if is_tsv { b'\t' } else { b',' }, max_rows);
    Ok(json!({
        "rows": rows,
        "cut": cut,
        "path": resolved.to_string_lossy(),
    }))
}

// =========================================================================
// Project Scripts, Skills, Advanced Settings, Workspaces, Save-As/Promote
// =========================================================================

pub fn get_project_scripts(project: Option<&str>) -> Value {
    let cfg = UserConfig::load();
    let items = project
        .and_then(|p| cfg.extra.get("project_scripts").and_then(|ps| ps.get(p)))
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    json!({
        "items": items,
        "project": project,
    })
}

pub fn save_project_scripts(
    project: &str,
    raw_items: Option<&Value>,
) -> Result<Value, WorkbenchApiError> {
    if project.trim().is_empty() {
        return Err(WorkbenchApiError::conflict(
            "Project scripts belong to a project; this conversation has none.",
        ));
    }
    let arr = raw_items
        .and_then(|v| v.as_array())
        .ok_or_else(|| WorkbenchApiError::bad_request("Save up to 30 scripts."))?;
    if arr.len() > 30 {
        return Err(WorkbenchApiError::bad_request("Save up to 30 scripts."));
    }

    let mut clean = Vec::with_capacity(arr.len());
    for item in arr {
        let obj = item
            .as_object()
            .ok_or_else(|| WorkbenchApiError::bad_request("Invalid script."))?;
        let name = obj
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let command = obj
            .get("command")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if name.is_empty()
            || command.is_empty()
            || name.len() > 60
            || command.len() > 4000
            || command.contains('\n')
        {
            return Err(WorkbenchApiError::bad_request(
                "Each script needs a name (up to 60 characters) and one command line.",
            ));
        }
        let setup = obj.get("setup").and_then(|v| v.as_bool()).unwrap_or(false);
        clean.push(json!({
            "name": name,
            "command": command,
            "setup": setup,
        }));
    }

    let mut cfg = UserConfig::load();
    let mut ps_map = cfg
        .extra
        .get("project_scripts")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    if clean.is_empty() {
        ps_map.remove(project);
    } else {
        ps_map.insert(project.to_string(), Value::Array(clean.clone()));
    }
    if ps_map.is_empty() {
        cfg.extra.remove("project_scripts");
    } else {
        cfg.extra
            .insert("project_scripts".into(), Value::Object(ps_map));
    }
    cfg.save()
        .map_err(|e| WorkbenchApiError::conflict(format!("Could not save scripts: {e}")))?;
    Ok(json!({ "items": clean }))
}

pub fn list_user_skills() -> Value {
    let root = freehand_home().join("skills");
    let mut items = Vec::new();
    if let Ok(entries) = fs::read_dir(&root) {
        let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        dirs.sort();
        for dir in dirs {
            let Ok(dir_meta) = fs::symlink_metadata(&dir) else {
                continue;
            };
            if dir_meta.file_type().is_symlink() || !dir_meta.is_dir() {
                continue;
            }
            let skill_md = dir.join("SKILL.md");
            let Ok(md_meta) = fs::symlink_metadata(&skill_md) else {
                continue;
            };
            if md_meta.file_type().is_symlink() || !md_meta.is_file() || md_meta.len() > 1_000_000 {
                continue;
            }
            if let Ok(text) = fs::read_to_string(&skill_md) {
                let name = dir
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default();
                items.push(json!({
                    "name": name,
                    "text": text,
                    "path": skill_md.to_string_lossy(),
                }));
            }
        }
    }
    json!({ "items": items })
}

pub fn mutate_user_skill(body: &Value) -> Result<Value, WorkbenchApiError> {
    let name = body.get("name").and_then(|v| v.as_str()).unwrap_or("");
    let valid_name = !name.is_empty()
        && name.len() <= 81
        && name
            .chars()
            .next()
            .map(|c| c.is_ascii_alphanumeric())
            .unwrap_or(false)
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'));
    if !valid_name {
        return Err(WorkbenchApiError::bad_request(
            "Use letters, numbers, dots, underscores or dashes for the skill name.",
        ));
    }

    let root = freehand_home().join("skills");
    let _ = ensure_dir_0700(&root);
    let skill_dir = root.join(name);
    if let Ok(m) = fs::symlink_metadata(&skill_dir) {
        if m.file_type().is_symlink() {
            return Err(WorkbenchApiError::bad_request("Invalid skill folder."));
        }
    }
    let target = skill_dir.join("SKILL.md");
    if let Ok(m) = fs::symlink_metadata(&target) {
        if m.file_type().is_symlink() {
            return Err(WorkbenchApiError::bad_request(
                "A linked skill cannot be edited here.",
            ));
        }
    }

    if body
        .get("remove")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        if body.get("confirm").and_then(|v| v.as_bool()) != Some(true) {
            return Err(WorkbenchApiError::bad_request("Confirm removal."));
        }
        if target.exists() {
            fs::remove_file(&target)
                .map_err(|e| WorkbenchApiError::conflict(format!("Could not remove skill: {e}")))?;
        }
        let _ = fs::remove_dir(&skill_dir);
        return Ok(json!({ "ok": true }));
    }

    let text = body
        .get("text")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty() && s.len() <= 1_000_000)
        .ok_or_else(|| WorkbenchApiError::bad_request("Skill text is empty or too large."))?;

    let replace = body
        .get("replace")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if target.exists() && !replace {
        return Err(WorkbenchApiError::conflict(
            "This skill exists. Confirm replacement.",
        ));
    }

    fs::create_dir_all(&skill_dir)
        .map_err(|e| WorkbenchApiError::conflict(format!("Could not create skill folder: {e}")))?;
    write_atomic_0600(&target, text.as_bytes())
        .map_err(|e| WorkbenchApiError::conflict(format!("Could not write SKILL.md: {e}")))?;
    Ok(json!({ "ok": true }))
}

pub fn get_advanced_settings() -> Value {
    let cfg = UserConfig::load();
    let serialized = serde_json::to_value(&cfg).unwrap_or_else(|_| json!({}));
    let mut values = Map::new();
    if let Some(obj) = serialized.as_object() {
        for &k in ADVANCED_KEYS {
            if let Some(v) = obj.get(k) {
                if !v.is_null() {
                    values.insert(k.to_string(), v.clone());
                }
            }
        }
    }
    json!({
        "values": values,
        "defaults": {
            "models": {
                "openai-responses": "gpt-6.1-sol",
                "openai-chat": "gpt-4.1",
                "anthropic": "claude-opus-5-5",
                "copilot": "auto",
            },
            "reasoning_effort": "high",
        },
        "providers": ["openai-responses", "openai-chat", "anthropic", "copilot"],
    })
}

pub fn save_advanced_settings(body: &Value) -> Result<Value, WorkbenchApiError> {
    let values = body
        .get("values")
        .and_then(|v| v.as_object())
        .ok_or_else(|| WorkbenchApiError::bad_request("Missing values object."))?;

    for (k, v) in values {
        if !ADVANCED_KEYS.contains(&k.as_str()) {
            return Err(WorkbenchApiError::bad_request(format!(
                "Unknown advanced setting '{k}'."
            )));
        }
        if v.is_null() {
            continue;
        }
        if k == "api_base" {
            let s = v
                .as_str()
                .ok_or_else(|| WorkbenchApiError::bad_request("api_base must be a URL."))?;
            validate_endpoint_url(s)?;
        } else if k == "auth" {
            let s = v.as_str().unwrap_or("");
            if !matches!(s, "auto" | "chatgpt" | "api_key" | "google" | "none") {
                return Err(WorkbenchApiError::bad_request(
                    "Unknown authentication method.",
                ));
            }
        } else if matches!(k.as_str(), "context_window" | "max_output_tokens") {
            let n = v.as_i64().unwrap_or(0);
            if !(1..=100_000_000).contains(&n) {
                return Err(WorkbenchApiError::bad_request(format!(
                    "Invalid {k} token limit."
                )));
            }
        }
    }

    let mut cfg = UserConfig::load();
    for (k, v) in values {
        match k.as_str() {
            "provider" => cfg.provider = v.as_str().map(|s| s.to_string()),
            "model" => cfg.model = v.as_str().map(|s| s.to_string()),
            "api_base" => {
                cfg.api_base = match v.as_str() {
                    Some(s) => Some(validate_endpoint_url(s)?),
                    None => None,
                }
            }
            "api_key_env" => cfg.api_key_env = v.as_str().map(|s| s.to_string()),
            "reasoning_effort" => cfg.reasoning_effort = v.as_str().map(|s| s.to_string()),
            _ => {
                if v.is_null() {
                    cfg.extra.remove(k);
                } else {
                    cfg.extra.insert(k.clone(), v.clone());
                }
            }
        }
    }

    if let Some(active_cid) = cfg.active_connection.clone() {
        let flat = flat_connection_config(&cfg);
        if let Some(Value::Object(ref mut prof)) = cfg.connections.get_mut(&active_cid) {
            prof.insert("config".into(), Value::Object(flat));
        }
    }

    cfg.save()
        .map_err(|e| WorkbenchApiError::conflict(format!("Could not save settings: {e}")))?;
    Ok(json!({ "ok": true }))
}

pub fn save_as_or_promote(
    is_promote: bool,
    workdir: &Path,
    session_project: Option<&str>,
    body: &Value,
) -> Result<Value, WorkbenchApiError> {
    let sub = body.get("path").and_then(|v| v.as_str()).unwrap_or(".");
    let source = resolve_inside_root(workdir, sub, true)?;
    let canon_workdir = fs::canonicalize(workdir).unwrap_or_else(|_| workdir.to_path_buf());

    let raw_dest = body
        .get("destination")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| WorkbenchApiError::bad_request("Choose an absolute destination path."))?;

    let dest = if let Some(rest) = raw_dest.strip_prefix("~/") {
        let home = dirs::home_dir()
            .ok_or_else(|| WorkbenchApiError::bad_request("Could not resolve home directory."))?;
        home.join(rest)
    } else if raw_dest == "~" {
        dirs::home_dir()
            .ok_or_else(|| WorkbenchApiError::bad_request("Could not resolve home directory."))?
    } else {
        let p = PathBuf::from(raw_dest);
        if !p.is_absolute() {
            return Err(WorkbenchApiError::bad_request(
                "Choose an absolute destination path.",
            ));
        }
        p
    };

    if fs::symlink_metadata(&dest).is_ok() {
        return Err(WorkbenchApiError::conflict(
            "The destination already exists. Choose a new name; nothing was overwritten.",
        ));
    }
    let parent = dest.parent().ok_or_else(|| {
        WorkbenchApiError::bad_request("The destination's parent folder does not exist.")
    })?;
    if !parent.is_dir() {
        return Err(WorkbenchApiError::bad_request(
            "The destination's parent folder does not exist.",
        ));
    }
    let canon_parent = fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
    let resolved_dest = canon_parent.join(
        dest.file_name()
            .ok_or_else(|| WorkbenchApiError::bad_request("Invalid destination file name."))?,
    );

    if resolved_dest == source || resolved_dest.starts_with(&source) {
        return Err(WorkbenchApiError::bad_request(
            "Choose a destination outside the source.",
        ));
    }

    if is_promote {
        if session_project.is_some() {
            return Err(WorkbenchApiError::bad_request(
                "Only No project workspaces can be moved here.",
            ));
        }
        if source != canon_workdir {
            return Err(WorkbenchApiError::bad_request(
                "Move the whole workspace, not a subdirectory.",
            ));
        }
    }

    let do_move = is_promote && body.get("move").and_then(|v| v.as_bool()).unwrap_or(false);
    if do_move {
        if body.get("confirm").and_then(|v| v.as_bool()) != Some(true) {
            return Err(WorkbenchApiError::bad_request(
                "Confirm moving the files; the old conversation stays in place.",
            ));
        }
        let workspace_root = fs::canonicalize(freehand_home().join("workspaces")).ok();
        if canon_workdir.parent() != workspace_root.as_deref()
            || canon_workdir.join(".git").is_file()
        {
            return Err(WorkbenchApiError::conflict(
                "Only standalone workspaces can be moved. Copy this folder instead.",
            ));
        }
        let owners = workspace_owners()?;
        let refs = owners
            .get(&canon_workdir)
            .map(Vec::as_slice)
            .unwrap_or_default();
        if refs.len() != 1 || refs[0]["trash"] != false || refs[0]["id"] != body["session"] {
            return Err(WorkbenchApiError::conflict(
                "Another conversation or a Trash entry may use these files. Copy the workspace instead.",
            ));
        }
        // Moving the directory intact also preserves .git and never deletes an incomplete cross-volume copy.
        fs::rename(&canon_workdir, &resolved_dest).map_err(|e| {
            WorkbenchApiError::conflict(format!(
                "Could not move workspace. Try copying it instead: {e}"
            ))
        })?;
        ensure_dir_0700(&canon_workdir).map_err(|e| {
            WorkbenchApiError::conflict(format!(
                "Files moved to {}, but the empty workspace could not be recreated: {e}",
                resolved_dest.display()
            ))
        })?;
        register_project_in_config(&resolved_dest)?;
        return Ok(json!({
            "path": resolved_dest.to_string_lossy(),
            "needs_trust": true,
            "original_kept": false,
        }));
    }

    if source.is_dir() {
        copy_tree_preserving_symlinks(&source, &resolved_dest)?;
    } else {
        copy_new_file(&source, &resolved_dest)?;
    }

    if is_promote {
        register_project_in_config(&resolved_dest)?;
        Ok(json!({
            "path": resolved_dest.to_string_lossy(),
            "needs_trust": true,
            "original_kept": true,
        }))
    } else {
        Ok(json!({
            "path": resolved_dest.to_string_lossy(),
        }))
    }
}

fn copy_error(e: std::io::Error) -> WorkbenchApiError {
    WorkbenchApiError::conflict(format!("Could not complete the copy: {e}"))
}

fn copy_new_file(src: &Path, dst: &Path) -> Result<(), WorkbenchApiError> {
    let meta = fs::symlink_metadata(src).map_err(copy_error)?;
    if !meta.is_file() {
        return Err(WorkbenchApiError::conflict(format!(
            "Cannot copy special file {}",
            src.display()
        )));
    }
    let mut input = fs::File::open(src).map_err(copy_error)?;
    let mut output = fs::File::create_new(dst).map_err(copy_error)?;
    std::io::copy(&mut input, &mut output).map_err(copy_error)?;
    output
        .set_permissions(meta.permissions())
        .map_err(copy_error)
}

fn copy_tree_preserving_symlinks(src: &Path, dst: &Path) -> Result<(), WorkbenchApiError> {
    fs::create_dir(dst).map_err(copy_error)?;
    for entry in fs::read_dir(src).map_err(copy_error)? {
        let entry = entry.map_err(copy_error)?;
        let name = entry.file_name();
        if name == ".git" {
            continue;
        }
        let s_path = entry.path();
        let d_path = dst.join(&name);
        let meta = entry.file_type().map_err(copy_error)?;
        if meta.is_symlink() {
            #[cfg(unix)]
            std::os::unix::fs::symlink(fs::read_link(&s_path).map_err(copy_error)?, &d_path)
                .map_err(copy_error)?;
            #[cfg(not(unix))]
            return Err(WorkbenchApiError::conflict(
                "Could not preserve a symbolic link.",
            ));
        } else if meta.is_dir() {
            copy_tree_preserving_symlinks(&s_path, &d_path)?;
        } else {
            copy_new_file(&s_path, &d_path)?;
        }
    }
    Ok(())
}

fn register_project_in_config(path: &Path) -> Result<(), WorkbenchApiError> {
    UserConfig::try_load()
        .and_then(|mut cfg| {
            cfg.projects
                .entry(path.to_string_lossy().to_string())
                .or_insert(Value::Null);
            cfg.save()
        })
        .map_err(|e| WorkbenchApiError::conflict(format!("Could not list {}: {e}", path.display())))
}

pub fn open_in_editor(workdir: &Path, body: &Value) -> Result<Value, WorkbenchApiError> {
    let editor = body
        .get("editor")
        .and_then(|v| v.as_str())
        .unwrap_or("code");
    if !matches!(editor, "code" | "cursor" | "windsurf" | "zed") {
        return Err(WorkbenchApiError::bad_request("Choose a supported editor."));
    }
    let sub = body.get("path").and_then(|v| v.as_str()).unwrap_or(".");
    let target = resolve_inside_root(workdir, sub, true)?;
    let line = body
        .get("line")
        .and_then(|v| v.as_u64())
        .unwrap_or(1)
        .max(1);

    let cli_res = if target.is_file() && editor != "zed" {
        StdCommand::new(editor)
            .arg("--goto")
            .arg(format!("{}:{line}", target.display()))
            .current_dir(workdir)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
    } else {
        StdCommand::new(editor)
            .arg(&target)
            .current_dir(workdir)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
    };

    if let Ok(st) = cli_res {
        if st.success() {
            return Ok(json!({ "ok": true }));
        }
    }

    #[cfg(target_os = "macos")]
    {
        let app_name = match editor {
            "code" => "Visual Studio Code",
            "cursor" => "Cursor",
            "windsurf" => "Windsurf",
            "zed" => "Zed",
            _ => editor,
        };
        if let Ok(st) = StdCommand::new("/usr/bin/open")
            .args(["-a", app_name])
            .arg(&target)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
        {
            if st.success() {
                return Ok(json!({ "ok": true }));
            }
        }
    }

    Err(WorkbenchApiError::conflict(format!(
        "Could not start {editor}. Is it installed and on PATH?"
    )))
}

fn workspace_owners() -> Result<HashMap<PathBuf, Vec<Value>>, WorkbenchApiError> {
    let mut owners: HashMap<PathBuf, Vec<Value>> = HashMap::new();
    let home = freehand_home();
    let failed =
        |e| WorkbenchApiError::conflict(format!("Could not check workspace ownership: {e}"));
    for (root, trash) in [(sessions_root(), false), (home.join("trash"), true)] {
        if !root.try_exists().map_err(failed)? {
            continue;
        }
        for entry in fs::read_dir(root).map_err(failed)? {
            let entry = entry.map_err(failed)?;
            if !entry.file_type().map_err(failed)?.is_dir() {
                continue;
            }
            let dir = entry.path();
            let id = entry.file_name().to_string_lossy().to_string();
            let record = SessionHandle::load_dir(&dir).ok();
            let mut locations = HashSet::from([home.join("workspaces").join(&id)]);
            if let Some(s) = &record {
                locations.insert(PathBuf::from(&s.config.workdir));
                if let Some(path) = &s.record.cwd {
                    locations.insert(PathBuf::from(path));
                }
            }
            let mut visited = HashSet::new();
            for path in locations {
                let Ok(path) = fs::canonicalize(path) else {
                    continue;
                };
                if visited.insert(path.clone()) {
                    owners.entry(path).or_default().push(json!({
                        "id": id, "title": record.as_ref().map(|s| &s.record.title), "trash": trash
                    }));
                }
            }
        }
    }
    Ok(owners)
}

pub fn list_workspaces() -> Result<Value, WorkbenchApiError> {
    let ws_root = freehand_home().join("workspaces");
    let mut owners = workspace_owners()?;
    let mut rows = Vec::new();
    if let Ok(entries) = fs::read_dir(&ws_root) {
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            let Ok(meta) = fs::symlink_metadata(&p) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.is_dir() {
                continue;
            }
            let canon = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
            let (bytes, files) = walk_dir_stats(&canon);
            let refs = owners.remove(&canon).unwrap_or_default();
            let id = p
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            rows.push(json!({
                "id": id,
                "path": p.to_string_lossy(),
                "bytes": bytes,
                "files": files,
                "partial": files >= 50_000,
                "owners": refs,
            }));
        }
    }
    Ok(json!({
        "items": rows,
        "free": disk_free_bytes(&freehand_home()),
    }))
}

pub fn cleanup_workspace(body: &Value) -> Result<Value, WorkbenchApiError> {
    let id = body.get("id").and_then(|v| v.as_str()).unwrap_or("");
    if id.is_empty() || id.contains('/') || id.contains('\\') || id == "." || id == ".." {
        return Err(WorkbenchApiError::bad_request("Select a workspace."));
    }
    let confirm = body.get("confirm").and_then(|v| v.as_str()).unwrap_or("");
    if confirm != id {
        return Err(WorkbenchApiError::bad_request(
            "Type the workspace ID to confirm removal.",
        ));
    }
    let target = freehand_home().join("workspaces").join(id);
    if !target.is_dir() || target.is_symlink() {
        return Err(WorkbenchApiError::not_found("Workspace not found."));
    }
    let canon =
        fs::canonicalize(&target).map_err(|e| WorkbenchApiError::conflict(e.to_string()))?;
    if workspace_owners()?.contains_key(&canon) {
        return Err(WorkbenchApiError::conflict(
            "This workspace is still owned by a session, including Trash. Restore or remove it first.",
        ));
    }
    fs::remove_dir_all(&target)
        .map_err(|e| WorkbenchApiError::conflict(format!("Could not remove workspace: {e}")))?;
    Ok(json!({ "ok": true }))
}

fn walk_dir_stats(dir: &Path) -> (u64, u64) {
    let mut bytes = 0u64;
    let mut files = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(rd) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            let Ok(m) = fs::symlink_metadata(&p) else {
                continue;
            };
            if m.file_type().is_symlink() {
                continue;
            }
            if m.is_dir() {
                stack.push(p);
            } else if m.is_file() {
                bytes += m.len();
                files += 1;
                if files >= 50_000 {
                    return (bytes, files);
                }
            }
        }
    }
    (bytes, files)
}

pub fn disk_free_bytes(path: &Path) -> u64 {
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        if let Ok(c_path) = CString::new(path.as_os_str().as_bytes()) {
            let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
            if unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) } == 0 {
                #[allow(clippy::unnecessary_cast)]
                return (stat.f_bavail as u64).saturating_mul(stat.f_frsize as u64);
            }
        }
    }
    50_000_000_000
}

// =========================================================================
// Directory Browser & `@` File Search
// =========================================================================

pub fn list_directory_items(base_root: &Path, sub_path: &str) -> anyhow::Result<Value> {
    let canon_root = fs::canonicalize(base_root).unwrap_or_else(|_| base_root.to_path_buf());
    let clean_sub = sub_path.trim_start_matches('/');
    let target = if clean_sub.is_empty() || clean_sub == "." {
        canon_root.clone()
    } else {
        canon_root.join(clean_sub)
    };
    let canon_target = fs::canonicalize(&target)?;
    if !canon_target.starts_with(&canon_root) {
        anyhow::bail!("path escapes session root");
    }

    let mut items = Vec::new();
    let mut cut = false;
    for (idx, entry) in fs::read_dir(&canon_target)?.flatten().enumerate() {
        if idx >= 2000 {
            cut = true;
            break;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if name == ".git" {
            continue;
        }
        let sym_meta = fs::symlink_metadata(entry.path()).ok();
        let is_symlink = sym_meta
            .as_ref()
            .map(|m| m.file_type().is_symlink())
            .unwrap_or(false);
        let meta = fs::metadata(entry.path()).ok().or(sym_meta);
        let is_dir = meta.as_ref().map(|m| m.is_dir()).unwrap_or(false);
        let bytes = meta.as_ref().map(|m| m.len()).unwrap_or(0);
        let modified = meta
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let rel = entry
            .path()
            .strip_prefix(&canon_root)
            .unwrap_or(&entry.path())
            .to_string_lossy()
            .replace('\\', "/");

        items.push(json!({
            "name": name,
            "path": rel,
            "directory": is_dir,
            "bytes": bytes,
            "modified": modified,
            "symlink": is_symlink,
        }));
    }

    items.sort_by(|a, b| {
        let da = a
            .get("directory")
            .and_then(|d| d.as_bool())
            .unwrap_or(false);
        let db = b
            .get("directory")
            .and_then(|d| d.as_bool())
            .unwrap_or(false);
        let na = a.get("name").and_then(|n| n.as_str()).unwrap_or("");
        let nb = b.get("name").and_then(|n| n.as_str()).unwrap_or("");
        db.cmp(&da)
            .then_with(|| na.to_lowercase().cmp(&nb.to_lowercase()))
    });

    let folder_rel = canon_target
        .strip_prefix(&canon_root)
        .unwrap_or(Path::new(""))
        .to_string_lossy()
        .replace('\\', "/");

    Ok(json!({
        "root": canon_root.to_string_lossy(),
        "folder": folder_rel,
        "items": items,
        "cut": cut,
    }))
}

pub fn search_project_files(cwd: &Path, query: &str) -> Vec<String> {
    let q_lower = query.to_lowercase();
    if let Ok(out) = StdCommand::new("git")
        .args([
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ])
        .current_dir(cwd)
        .output()
    {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            let mut hits: Vec<String> = text
                .split('\0')
                .filter(|l| {
                    !l.is_empty() && (q_lower.is_empty() || l.to_lowercase().contains(&q_lower))
                })
                .take(5000)
                .map(|s| s.to_string())
                .collect();
            hits.sort_by_key(|p| {
                let base = Path::new(p)
                    .file_name()
                    .map(|s| s.to_string_lossy().to_lowercase())
                    .unwrap_or_default();
                (
                    !base.contains(&q_lower),
                    !base.starts_with(&q_lower),
                    p.len(),
                )
            });
            hits.truncate(30);
            return hits;
        }
    }

    let mut results = Vec::new();
    if let Ok(entries) = fs::read_dir(cwd) {
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if !name.starts_with('.')
                && (q_lower.is_empty() || name.to_lowercase().contains(&q_lower))
            {
                results.push(name);
                if results.len() >= 30 {
                    break;
                }
            }
        }
    }
    results
}

// =========================================================================
// Git Summary, Status, Diff, Commit View & Extended Git Actions
// =========================================================================

pub fn git_branch_for_dir(cwd: &Path) -> String {
    run_git_str(cwd, &["branch", "--show-current"])
        .trim()
        .to_string()
}

fn git_default_branch(root: &Path, remote: &str) -> String {
    if !remote.is_empty() {
        let sym = run_git_str(
            root,
            &[
                "symbolic-ref",
                "--quiet",
                "--short",
                &format!("refs/remotes/{remote}/HEAD"),
            ],
        );
        let sym = sym.trim();
        if !sym.is_empty() {
            if let Some((_, b)) = sym.split_once('/') {
                return b.to_string();
            }
        }
    }
    let branches: HashSet<String> = run_git_str(
        root,
        &["for-each-ref", "--format=%(refname:short)", "refs/heads"],
    )
    .lines()
    .map(|s| s.trim().to_string())
    .collect();
    for candidate in ["main", "master", "trunk"] {
        if branches.contains(candidate) {
            return candidate.to_string();
        }
    }
    String::new()
}

fn git_main_worktree(root: &Path) -> PathBuf {
    let wt = run_git_str(root, &["worktree", "list", "--porcelain"]);
    if let Some(first_line) = wt.lines().next() {
        if let Some(p) = first_line.strip_prefix("worktree ") {
            return fs::canonicalize(p).unwrap_or_else(|_| PathBuf::from(p));
        }
    }
    root.to_path_buf()
}

fn remote_web_url(remote_url: &str) -> Option<String> {
    let u = remote_url
        .trim()
        .trim_end_matches('/')
        .trim_end_matches(".git");
    if let Some(rest) = u.strip_prefix("https://") {
        let clean = rest.split('@').next_back().unwrap_or(rest);
        if clean.contains('/') {
            return Some(format!("https://{clean}"));
        }
    }
    if let Some(at_pos) = u.find('@') {
        let after_at = &u[at_pos + 1..];
        if let Some((host, path)) = after_at.split_once(':') {
            if !host.contains('/') && !path.is_empty() {
                return Some(format!("https://{host}/{}", path.trim_start_matches('/')));
            }
        }
    }
    None
}

fn has_executable_in_path(bin: &str) -> bool {
    StdCommand::new(bin)
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn git_status_rows(root: &Path) -> Vec<Value> {
    let output = run_git_str(
        root,
        &[
            "status",
            "--porcelain=v1",
            "-z",
            "--ignore-submodules=dirty",
        ],
    );
    let mut fields = output.split_terminator('\0');
    let mut rows = Vec::new();
    while let Some(row) = fields.next() {
        let Some(path) = row.get(3..) else { continue };
        let index = row.as_bytes()[0] as char;
        let worktree = row.as_bytes()[1] as char;
        let from = if matches!(index, 'R' | 'C') || matches!(worktree, 'R' | 'C') {
            fields.next()
        } else {
            None
        };
        rows.push(json!({ "index": index, "worktree": worktree, "path": path, "from": from }));
    }
    rows
}

fn git_entry(root: &Path, path: &str) -> Result<PathBuf, WorkbenchApiError> {
    let p = Path::new(path);
    if path.is_empty()
        || path.chars().any(|c| c.is_control())
        || p.components()
            .any(|c| !matches!(c, std::path::Component::Normal(_)))
    {
        return Err(WorkbenchApiError::forbidden(
            "Select a path inside the repository.",
        ));
    }
    let full = root.join(p);
    for parent in full.ancestors().skip(1).take_while(|p| *p != root) {
        if parent.is_symlink() {
            return Err(WorkbenchApiError::forbidden(
                "Git does not traverse symbolic links.",
            ));
        }
    }
    Ok(full)
}

fn truncate_patch(patch: &mut String) -> bool {
    if let Some((end, _)) = patch.char_indices().nth(400_000) {
        patch.truncate(end);
        true
    } else {
        false
    }
}

pub fn git_summary_json(cwd: &Path) -> Value {
    let Some(root) = find_git_root(cwd) else {
        return json!({ "repo": false });
    };
    let branch = git_branch_for_dir(&root);
    let changed = git_status_rows(&root);
    let branches: Vec<String> = run_git_str(
        &root,
        &[
            "for-each-ref",
            "--sort=-committerdate",
            "--format=%(refname:short)",
            "refs/heads",
        ],
    )
    .lines()
    .map(|s| s.trim().to_string())
    .filter(|s| !s.is_empty())
    .collect();
    let remotes: Vec<String> = run_git_str(&root, &["remote"])
        .lines()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    let upstream = run_git_str(
        &root,
        &["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"],
    )
    .trim()
    .to_string();

    let (ahead, behind) = if !upstream.is_empty() {
        let lr = run_git_str(
            &root,
            &[
                "rev-list",
                "--left-right",
                "--count",
                &format!("HEAD...{upstream}"),
            ],
        );
        let mut parts = lr.split_whitespace();
        let a = parts
            .next()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let b = parts
            .next()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        (a, b)
    } else if !branch.is_empty() {
        let cnt = run_git_str(&root, &["rev-list", "--count", "HEAD"])
            .trim()
            .parse::<usize>()
            .unwrap_or(0);
        (cnt, 0)
    } else {
        (0, 0)
    };

    let remote = if !upstream.is_empty() {
        upstream.split('/').next().unwrap_or("origin").to_string()
    } else if remotes.iter().any(|r| r == "origin") {
        "origin".to_string()
    } else {
        remotes.first().cloned().unwrap_or_default()
    };

    let default_br = git_default_branch(&root, &remote);
    let main_wt = git_main_worktree(&root);
    let web = if !remote.is_empty() {
        remote_web_url(&run_git_str(&root, &["remote", "get-url", &remote]))
    } else {
        None
    };
    let push_to = push_target(&root, &branch, &remotes, &upstream, None)
        .map(|(remote, into, _)| format!("{remote}/{into}"))
        .unwrap_or_default();

    let gh_installed = has_executable_in_path("gh");
    let on_default = !default_br.is_empty() && branch == default_br;

    let quick_action = if branch.is_empty() {
        json!({ "label": "Commit", "action": null, "hint": "Switch to a branch first (detached HEAD)." })
    } else if !changed.is_empty() {
        if remote.is_empty() || behind > 0 {
            json!({ "label": "Commit", "action": "commit" })
        } else if on_default {
            json!({ "label": "Commit & push", "action": "commit-push" })
        } else {
            json!({ "label": "Commit, push & PR", "action": "commit-push-pr" })
        }
    } else if remote.is_empty() {
        json!({ "label": "Commit", "action": null, "hint": "Nothing to commit, and no remote to push to." })
    } else if behind > 0 && ahead > 0 {
        json!({ "label": "Sync", "action": null, "hint": "Branch and upstream have diverged." })
    } else if behind > 0 {
        json!({ "label": "Pull", "action": "pull" })
    } else if ahead > 0 {
        if on_default {
            json!({ "label": "Push", "action": "push" })
        } else {
            json!({ "label": "Push & create PR", "action": "push-pr" })
        }
    } else if !on_default && !upstream.is_empty() {
        json!({ "label": "Create PR", "action": "pr" })
    } else {
        json!({ "label": "Up to date", "action": null, "hint": "Nothing to commit or push." })
    };

    let changed_preview: Vec<&Value> = changed.iter().take(20).map(|row| &row["path"]).collect();
    json!({
        "repo": true,
        "root": root.to_string_lossy(),
        "branch": branch,
        "changes": changed.len(),
        "upstream": upstream,
        "changed": changed_preview,
        "ahead": ahead,
        "behind": behind,
        "remote": remote,
        "default": default_br,
        "web": web,
        "worktree": main_wt != root,
        "main": main_wt.to_string_lossy(),
        "gh": gh_installed,
        "branches": branches,
        "pr": null,
        "push_to": push_to,
        "quick": quick_action,
    })
}

pub fn git_detailed_json(cwd: &Path) -> Value {
    let Some(root) = find_git_root(cwd) else {
        return json!({
            "root": "",
            "branch": "",
            "branches": [],
            "files": [],
            "log": "",
            "upstream": "",
            "ahead": 0,
            "behind": 0,
            "worktrees": [],
            "push_to": "",
            "remotes": [],
            "stashes": [],
        });
    };
    let branch = git_branch_for_dir(&root);
    let branches: Vec<String> = run_git_str(
        &root,
        &["for-each-ref", "--format=%(refname:short)", "refs/heads"],
    )
    .lines()
    .map(|s| s.trim().to_string())
    .filter(|s| !s.is_empty())
    .collect();
    let files = git_status_rows(&root);
    let log = if !branches.is_empty() {
        run_git_str(&root, &["log", "-30", "--format=%h\t%an\t%ar\t%s"])
    } else {
        String::new()
    };
    let remotes: Vec<String> = run_git_str(&root, &["remote"])
        .lines()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let stashes: Vec<String> = run_git_str(&root, &["stash", "list"])
        .lines()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    let mut worktrees = Vec::new();
    let wt_raw = run_git_str(&root, &["worktree", "list", "--porcelain"]);
    for block in wt_raw.trim().split("\n\n") {
        let mut entry = Map::new();
        for line in block.lines() {
            if let Some((k, v)) = line.split_once(' ') {
                entry.insert(k.to_string(), Value::String(v.to_string()));
            } else if !line.trim().is_empty() {
                entry.insert(line.trim().to_string(), Value::String(String::new()));
            }
        }
        if entry.contains_key("worktree") {
            worktrees.push(Value::Object(entry));
        }
    }

    let upstream = run_git_str(
        &root,
        &["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"],
    )
    .trim()
    .to_string();
    let (ahead, behind) = if !upstream.is_empty() {
        let lr = run_git_str(
            &root,
            &[
                "rev-list",
                "--left-right",
                "--count",
                &format!("HEAD...{upstream}"),
            ],
        );
        let mut parts = lr.split_whitespace();
        let a = parts
            .next()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let b = parts
            .next()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        (a, b)
    } else {
        (0, 0)
    };

    let push_to = push_target(&root, &branch, &remotes, &upstream, None)
        .map(|(remote, into, _)| format!("{remote}/{into}"))
        .unwrap_or_default();
    json!({
        "root": root.to_string_lossy(),
        "branch": branch,
        "branches": branches,
        "files": files,
        "log": log,
        "upstream": upstream,
        "ahead": ahead,
        "behind": behind,
        "worktrees": worktrees,
        "push_to": push_to,
        "remotes": remotes,
        "stashes": stashes,
    })
}

pub fn git_commit_patch_json(cwd: &Path, commit: &str) -> Result<Value, WorkbenchApiError> {
    let valid_sha =
        (4..=64).contains(&commit.len()) && commit.chars().all(|c| c.is_ascii_hexdigit());
    if !valid_sha {
        return Err(WorkbenchApiError::bad_request("Invalid commit ID."));
    }
    let Some(root) = find_git_root(cwd) else {
        return Err(WorkbenchApiError::bad_request("Not a Git repository."));
    };
    let mut patch = run_git_checked(
        &root,
        &[
            "show",
            "--no-ext-diff",
            "--no-textconv",
            "--no-color",
            commit,
            "--",
        ],
    )
    .map_err(|e| WorkbenchApiError::conflict(e.to_string()))?;
    let cut = truncate_patch(&mut patch);
    Ok(json!({ "patch": patch, "cut": cut }))
}

pub fn git_diff_file_json(
    cwd: &Path,
    path: &str,
    staged: bool,
    untracked: bool,
) -> Result<Value, WorkbenchApiError> {
    let root = find_git_root(cwd)
        .ok_or_else(|| WorkbenchApiError::bad_request("Not a Git repository."))?;
    let file = git_entry(&root, path)?;
    let mut patch = if untracked {
        let meta = fs::symlink_metadata(&file)
            .map_err(|_| WorkbenchApiError::not_found("That path no longer exists."))?;
        if meta.is_symlink() {
            let target =
                fs::read_link(&file).map_err(|e| WorkbenchApiError::conflict(e.to_string()))?;
            format!("+{}", target.display())
        } else if !meta.is_file() || meta.len() > 1_000_000 {
            return Err(WorkbenchApiError::bad_request(
                "Select a file of at most 1 MB.",
            ));
        } else {
            match fs::read_to_string(&file) {
                Ok(txt) => txt
                    .lines()
                    .map(|l| format!("+{l}"))
                    .collect::<Vec<_>>()
                    .join("\n"),
                Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
                    "Binary file. Open the file preview.".into()
                }
                Err(e) => return Err(WorkbenchApiError::conflict(e.to_string())),
            }
        }
    } else {
        let mut args = vec![
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--no-color",
            "--ignore-submodules=dirty",
        ];
        if staged {
            args.push("--cached");
        }
        args.extend(["--", path]);
        run_git_str(&root, &args)
    };
    let cut = truncate_patch(&mut patch);
    Ok(json!({ "patch": patch, "cut": cut, "path": path }))
}

pub fn create_new_worktree(cwd: &Path, branch: &str, base: &str) -> anyhow::Result<PathBuf> {
    let root = find_git_root(cwd).ok_or_else(|| anyhow::anyhow!("not a git repository"))?;
    let br = branch.trim();
    if br.is_empty() || br.starts_with('-') || br.len() > 200 {
        anyhow::bail!("Invalid branch name.");
    }
    run_git_checked(&root, &["check-ref-format", "--branch", br])?;

    let repo_slug: String = root
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "repository".into())
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-') {
                c
            } else {
                '-'
            }
        })
        .collect();
    let br_slug: String = br
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-') {
                c
            } else {
                '-'
            }
        })
        .take(60)
        .collect();
    let suffix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| (d.as_nanos() % 0x100_0000) as u32)
        .unwrap_or(0);

    let parent = freehand_home().join("worktrees").join(repo_slug);
    fs::create_dir_all(&parent)?;
    let target = parent.join(format!("{br_slug}-{suffix:06x}"));
    let target_str = target.to_string_lossy().to_string();

    let mut args = vec!["worktree", "add", "-b", br, &target_str];
    let base_trimmed = base.trim();
    if !base_trimmed.is_empty() {
        if base_trimmed.starts_with('-') {
            anyhow::bail!("Invalid base branch.");
        }
        args.push(base_trimmed);
    }
    run_git_checked(&root, &args)?;
    register_project_in_config(&target)?;
    Ok(fs::canonicalize(&target).unwrap_or(target))
}

fn push_target(
    root: &Path,
    branch: &str,
    remotes: &[String],
    upstream: &str,
    requested: Option<&str>,
) -> Option<(String, String, bool)> {
    if branch.is_empty() || branch.starts_with('-') {
        return None;
    }
    let track = upstream.is_empty() || requested.is_some();
    let (remote, into) = if track {
        let remote = requested
            .or_else(|| remotes.iter().find(|r| *r == "origin").map(String::as_str))
            .or_else(|| remotes.first().map(String::as_str))?;
        (remote.to_string(), branch.to_string())
    } else {
        let get = |key: &str| {
            run_git_str(root, &["config", "--get", key])
                .trim()
                .to_owned()
        };
        let base = get(&format!("branch.{branch}.remote"));
        if base.is_empty() || base == "." {
            return None;
        }
        let mut remote = get(&format!("branch.{branch}.pushRemote"));
        if remote.is_empty() {
            remote = get("remote.pushDefault");
        }
        if remote.is_empty() {
            remote = base.clone();
        }
        let into = if remote == base {
            get(&format!("branch.{branch}.merge"))
                .strip_prefix("refs/heads/")?
                .to_owned()
        } else {
            branch.to_string()
        };
        (remote, into)
    };
    if remote.starts_with('-') || into.starts_with('-') || !remotes.contains(&remote) {
        return None;
    }
    Some((remote, into, track))
}

fn push_current_branch(root: &Path, body: &Value) -> anyhow::Result<String> {
    let branch = git_branch_for_dir(root);
    let remotes = run_git_str(root, &["remote"])
        .lines()
        .map(String::from)
        .collect::<Vec<_>>();
    let upstream = run_git_str(
        root,
        &["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"],
    );
    let requested = body["upstream"].as_str().filter(|s| !s.is_empty());
    let (remote, into, track) = push_target(root, &branch, &remotes, upstream.trim(), requested)
        .ok_or_else(|| {
            anyhow::anyhow!("Choose a branch and a configured remote before pushing.")
        })?;
    if let Some(expected) = body.get("expect") {
        if expected != &format!("{remote}/{into}") {
            anyhow::bail!("The push target changed after confirmation. Nothing was pushed.");
        }
    }
    run_git_checked(root, &["check-ref-format", &format!("refs/heads/{into}")])?;
    let refspec = format!("refs/heads/{branch}:refs/heads/{into}");
    let mut args = vec![
        "-c",
        "protocol.ext.allow=never",
        "push",
        "--receive-pack=git-receive-pack",
    ];
    if track {
        args.push("--set-upstream");
    }
    args.extend(["--", &remote, &refspec]);
    run_git_checked(root, &args)
}

pub fn execute_git_action(cwd: &Path, body: &Value) -> anyhow::Result<Value> {
    let Some(root) = find_git_root(cwd) else {
        anyhow::bail!("not a git repository");
    };
    let action = body.get("action").and_then(|a| a.as_str()).unwrap_or("");
    if matches!(
        action,
        "discard"
            | "push"
            | "push-auto"
            | "pull"
            | "fetch"
            | "commit-push"
            | "create-pr"
            | "merge-back"
            | "remote-add"
            | "remote-remove"
            | "worktree-remove"
            | "branch-delete"
    ) && body["confirm"] != true
    {
        anyhow::bail!("Confirm this Git action first.");
    }

    match action {
        "stage" | "unstage" | "discard" => {
            let paths = body["paths"]
                .as_array()
                .filter(|paths| !paths.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Select at least one file."))?;
            let mut args = match action {
                "stage" => vec!["add", "--"],
                "discard" => vec!["restore", "--worktree", "--"],
                _ if run_git_checked(&root, &["rev-parse", "--verify", "HEAD"]).is_ok() => {
                    vec!["restore", "--staged", "--"]
                }
                _ => vec!["rm", "--cached", "--"],
            };
            for raw in paths {
                let path = raw
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("Invalid file path."))?;
                git_entry(&root, path)?;
                args.push(path);
            }
            args.insert(0, "--literal-pathspecs");
            let out = run_git_checked(&root, &args)?;
            Ok(json!({ "output": out }))
        }
        "commit" => {
            let msg = body
                .get("message")
                .and_then(|m| m.as_str())
                .filter(|m| !m.trim().is_empty())
                .ok_or_else(|| anyhow::anyhow!("Write a commit message."))?;
            let out = run_git_checked(&root, &["commit", "-m", msg])?;
            Ok(json!({ "output": out }))
        }
        "commit-all" => {
            let msg = body
                .get("message")
                .and_then(|m| m.as_str())
                .filter(|m| !m.trim().is_empty())
                .ok_or_else(|| anyhow::anyhow!("Write a commit message."))?;
            run_git_checked(&root, &["add", "--all"])?;
            let out = run_git_checked(&root, &["commit", "-m", msg])?;
            Ok(json!({ "output": out }))
        }
        "commit-push" => {
            let msg = body
                .get("message")
                .and_then(|m| m.as_str())
                .filter(|m| !m.trim().is_empty())
                .ok_or_else(|| anyhow::anyhow!("Write a commit message."))?;
            run_git_checked(&root, &["add", "--all"])?;
            let mut out = run_git_checked(&root, &["commit", "-m", msg])?;
            let push_out = push_current_branch(&root, body)?;
            out.push_str(&push_out);
            Ok(json!({ "output": out }))
        }
        "push" | "push-auto" => {
            let out = push_current_branch(&root, body)?;
            Ok(json!({ "output": out }))
        }
        "pull" => {
            let out = run_git_checked(&root, &["pull", "--ff-only"])?;
            Ok(json!({ "output": out }))
        }
        "fetch" => {
            let out = run_git_checked(&root, &["fetch"])?;
            Ok(json!({ "output": out }))
        }
        "checkout" | "switch" => {
            let br = body
                .get("branch")
                .and_then(|b| b.as_str())
                .map(|s| s.trim())
                .filter(|s| !s.is_empty() && !s.starts_with('-'))
                .ok_or_else(|| anyhow::anyhow!("branch required"))?;
            let out = run_git_checked(&root, &["checkout", br])?;
            Ok(json!({ "output": out }))
        }
        "branch-create" | "branch" => {
            let br = body
                .get("branch")
                .and_then(|b| b.as_str())
                .map(|s| s.trim())
                .filter(|s| !s.is_empty() && !s.starts_with('-'))
                .ok_or_else(|| anyhow::anyhow!("branch required"))?;
            run_git_checked(&root, &["check-ref-format", "--branch", br])?;
            let out = run_git_checked(&root, &["checkout", "-b", br])?;
            Ok(json!({ "output": out }))
        }
        "branch-delete" => {
            let br = body
                .get("branch")
                .and_then(|b| b.as_str())
                .map(|s| s.trim())
                .filter(|s| !s.is_empty() && !s.starts_with('-'))
                .ok_or_else(|| anyhow::anyhow!("branch required"))?;
            let out = run_git_checked(&root, &["branch", "--delete", "--", br])?;
            Ok(json!({ "output": out }))
        }
        "merge" => {
            let br = body
                .get("branch")
                .and_then(|b| b.as_str())
                .map(|s| s.trim())
                .filter(|s| !s.is_empty() && !s.starts_with('-'))
                .ok_or_else(|| anyhow::anyhow!("branch required"))?;
            let out = run_git_checked(&root, &["merge", "--no-edit", br])?;
            Ok(json!({ "output": out }))
        }
        "stash" => {
            let out = run_git_checked(&root, &["stash", "push", "-u"])?;
            Ok(json!({ "output": out }))
        }
        "stash-pop" => {
            let out = run_git_checked(&root, &["stash", "pop"])?;
            Ok(json!({ "output": out }))
        }
        "worktree-add" => {
            let br = body
                .get("branch")
                .and_then(|b| b.as_str())
                .ok_or_else(|| anyhow::anyhow!("branch required"))?;
            let base = body.get("base").and_then(|b| b.as_str()).unwrap_or("");
            let target = create_new_worktree(&root, br, base)?;
            Ok(json!({
                "output": format!("Created worktree at {}", target.display()),
                "path": target.to_string_lossy(),
            }))
        }
        "worktree-remove" => {
            let wt_path = body
                .get("path")
                .and_then(|p| p.as_str())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("Select a worktree."))?;
            let target = fs::canonicalize(wt_path).unwrap_or_else(|_| PathBuf::from(wt_path));
            if target == root {
                anyhow::bail!("Cannot remove the current worktree.");
            }
            let t_str = target.to_string_lossy().to_string();
            let out = run_git_checked(&root, &["worktree", "remove", "--", &t_str])?;
            Ok(json!({ "output": out }))
        }
        "remote-add" => {
            let name = body
                .get("name")
                .and_then(|n| n.as_str())
                .filter(|s| !s.is_empty() && !s.starts_with('-'))
                .ok_or_else(|| anyhow::anyhow!("Choose a valid remote name."))?;
            let url = body
                .get("url")
                .and_then(|u| u.as_str())
                .filter(|s| !s.is_empty() && !s.starts_with('-'))
                .ok_or_else(|| anyhow::anyhow!("Provide a remote URL."))?;
            let out = run_git_checked(&root, &["remote", "add", name, url])?;
            Ok(json!({ "output": out }))
        }
        "remote-remove" => {
            let name = body
                .get("name")
                .and_then(|n| n.as_str())
                .filter(|s| !s.is_empty() && !s.starts_with('-'))
                .ok_or_else(|| anyhow::anyhow!("Choose a valid remote name."))?;
            let out = run_git_checked(&root, &["remote", "remove", name])?;
            Ok(json!({ "output": out }))
        }
        "create-pr" => {
            let mut commit_out = String::new();
            if let Some(msg) = body
                .get("message")
                .and_then(|m| m.as_str())
                .filter(|m| !m.trim().is_empty())
            {
                run_git_checked(&root, &["add", "--all"])?;
                commit_out = run_git_checked(&root, &["commit", "-m", msg])?;
            }
            let summary = git_summary_json(&root);
            let branch = summary
                .get("branch")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let default_br = summary
                .get("default")
                .and_then(|v| v.as_str())
                .unwrap_or("main")
                .to_string();
            if branch.is_empty() || branch == default_br {
                anyhow::bail!("Create a feature branch first before opening a pull request.");
            }
            let ahead = summary.get("ahead").and_then(|v| v.as_u64()).unwrap_or(0);
            let upstream = summary
                .get("upstream")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if upstream.is_empty() || ahead > 0 {
                let _ = push_current_branch(&root, body)?;
            }

            let title = body
                .get("title")
                .and_then(|t| t.as_str())
                .unwrap_or("")
                .trim();
            let pr_body = body.get("body").and_then(|b| b.as_str()).unwrap_or("");
            if has_executable_in_path("gh") {
                let mut gh_cmd = StdCommand::new("gh");
                gh_cmd
                    .current_dir(&root)
                    .args(["pr", "create", "--head", &branch]);
                if !default_br.is_empty() {
                    gh_cmd.args(["--base", &default_br]);
                }
                if !title.is_empty() {
                    gh_cmd.args(["--title", title, "--body", pr_body]);
                } else {
                    gh_cmd.arg("--fill");
                }
                let out = gh_cmd.output()?;
                let combined = format!(
                    "{}\n{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                if !out.status.success() {
                    anyhow::bail!("{}", combined.trim());
                }
                let url = combined
                    .split_whitespace()
                    .rev()
                    .find(|w| w.starts_with("https://"))
                    .unwrap_or("")
                    .to_string();
                return Ok(json!({
                    "url": url,
                    "output": combined.trim(),
                    "created": true,
                    "commit": commit_out,
                }));
            }

            if let Some(web) = summary.get("web").and_then(|w| w.as_str()) {
                let url = format!(
                    "{web}/compare/{}...{}?expand=1",
                    urlencoding::encode(&default_br),
                    urlencoding::encode(&branch)
                );
                return Ok(json!({
                    "url": url,
                    "created": false,
                    "commit": commit_out,
                }));
            }
            anyhow::bail!("Install the GitHub CLI (gh), or configure a GitHub remote, to open a pull request.");
        }
        "merge-back" => {
            let main_wt = git_main_worktree(&root);
            if main_wt == root {
                anyhow::bail!("This conversation is not in a linked worktree.");
            }
            let branch = git_branch_for_dir(&root);
            if branch.is_empty() {
                anyhow::bail!("The worktree is not on a branch.");
            }
            let dirty_wt =
                run_git_str(&root, &["status", "--porcelain=v1", "--untracked-files=no"]);
            if !dirty_wt.trim().is_empty() {
                anyhow::bail!("Commit the worktree's changes first: only commits are merged.");
            }
            let target_br = git_branch_for_dir(&main_wt);
            if target_br.is_empty() {
                anyhow::bail!("The main folder is not on a branch.");
            }
            if target_br == branch {
                anyhow::bail!("The main folder already has this branch checked out.");
            }
            let dirty_main = run_git_str(
                &main_wt,
                &["status", "--porcelain=v1", "--untracked-files=no"],
            );
            if !dirty_main.trim().is_empty() {
                anyhow::bail!(
                    "The main folder ({}) has uncommitted changes. Commit or stash them first.",
                    main_wt.display()
                );
            }
            match run_git_checked(&main_wt, &["merge", "--no-ff", "--no-edit", &branch]) {
                Ok(out) => Ok(json!({
                    "output": out,
                    "into": target_br,
                    "main": main_wt.to_string_lossy(),
                    "branch": branch,
                })),
                Err(e) => {
                    let _ = run_git_str(&main_wt, &["merge", "--abort"]);
                    anyhow::bail!(
                        "The merge into {target_br} conflicted and was aborted cleanly: {e}"
                    );
                }
            }
        }
        _ => anyhow::bail!("unsupported git action '{action}'"),
    }
}

fn run_git_str(cwd: &Path, args: &[&str]) -> String {
    let mut cmd = StdCommand::new("git");
    for (k, _) in std::env::vars_os() {
        if k.to_string_lossy().starts_with("GIT_") {
            cmd.env_remove(k);
        }
    }
    cmd.env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_LITERAL_PATHSPECS", "1")
        .args([
            "--no-optional-locks",
            "-c",
            "log.showSignature=false",
            "-c",
            "core.fsmonitor=false",
        ])
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
        .unwrap_or_default()
}

fn run_git_checked(cwd: &Path, args: &[&str]) -> anyhow::Result<String> {
    let mut cmd = StdCommand::new("git");
    for (k, _) in std::env::vars_os() {
        if k.to_string_lossy().starts_with("GIT_") {
            cmd.env_remove(k);
        }
    }
    let out = cmd
        .env("GIT_TERMINAL_PROMPT", "0")
        .args(["-c", "credential.interactive=false"])
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .output()?;
    let mut combined = String::from_utf8_lossy(&out.stdout).to_string();
    let err = String::from_utf8_lossy(&out.stderr);
    if !err.is_empty() {
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str(&err);
    }
    if !out.status.success() {
        anyhow::bail!("{}", combined.trim());
    }
    Ok(combined)
}

pub fn load_trashed_sessions() -> Vec<Value> {
    let mut items = Vec::new();
    if let Ok(rd) = fs::read_dir(freehand_home().join("trash")) {
        for e in rd.flatten() {
            if !e.file_type().is_ok_and(|t| t.is_dir()) || !e.path().join("session.json").is_file()
            {
                continue;
            }
            if let Ok(h) = SessionHandle::load_dir(&e.path()) {
                items.push(json!({
                    "id": h.id,
                    "title": h.record.title,
                    "cwd": h.record.cwd,
                    "updated": h.updated_ts(),
                }));
            }
        }
    }
    items
}
