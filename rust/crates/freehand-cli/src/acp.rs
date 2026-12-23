use anyhow::Result;
use base64::Engine;
use freehand_core::agent::{Agent, AgentEvent, UserTurnInput};
use freehand_core::config::{lookup_model_metadata, write_atomic_0600, UserConfig};
use freehand_core::mcp::McpServerConfig;
use freehand_core::session::{sessions_root, CreateSessionOpts, SessionHandle};
use freehand_core::transcript::TranscriptManager;
use freehand_core::VERSION;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tokio::io::{
    AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader,
};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use url::Url;
use uuid::Uuid;

pub const MAX_ACP_LINE_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_ACP_SESSIONS: usize = 64;
pub const MAX_ACP_IMAGES: usize = 8;
pub const ACP_MCP_MARKER: &str = ".state/acp-mcp.json";

#[derive(Debug, Clone, Default)]
pub struct AcpSessionOverrides {
    pub provider: Option<String>,
    pub model: Option<String>,
    pub effort: Option<String>,
    pub api_base: Option<String>,
    pub api_key_env: Option<String>,
}

#[derive(Debug, Clone)]
pub struct RpcError {
    pub code: i64,
    pub message: String,
}

impl RpcError {
    pub fn new(code: i64, msg: impl Into<String>) -> Self {
        Self {
            code,
            message: msg.into(),
        }
    }

    pub fn invalid_request(msg: impl Into<String>) -> Self {
        Self::new(-32600, msg)
    }

    pub fn method_not_found(msg: impl Into<String>) -> Self {
        Self::new(-32601, msg)
    }

    pub fn invalid_params(msg: impl Into<String>) -> Self {
        Self::new(-32602, msg)
    }

    pub fn internal(msg: impl Into<String>) -> Self {
        Self::new(-32603, msg)
    }

    pub fn server_busy(msg: impl Into<String>) -> Self {
        Self::new(-32000, msg)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AcpMcpBindingFile {
    pub names: Vec<String>,
    #[serde(default)]
    pub removed: Vec<String>,
    #[serde(default)]
    pub servers: BTreeMap<String, McpServerConfig>,
}

/// Reads an active ACP session's MCP binding from `<session_dir>/.state/acp-mcp.json`, if present.
pub fn load_session_acp_mcp_binding(session_dir: &Path) -> Result<Option<AcpMcpBindingFile>> {
    let marker = session_dir.join(ACP_MCP_MARKER);
    if !marker.is_file() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&marker)?;
    let parsed: AcpMcpBindingFile = serde_json::from_str(&raw)?;
    Ok(Some(parsed))
}

struct AcpSessionEntry {
    session: SessionHandle,
    mcp_servers: BTreeMap<String, McpServerConfig>,
    announce_mcp_on_first_turn: bool,
    active_cancel: Option<CancellationToken>,
    cancelled_by_client: bool,
}

struct AcpServerInner {
    initialized: bool,
    overrides: AcpSessionOverrides,
    sessions: HashMap<String, Arc<Mutex<AcpSessionEntry>>>,
    pending_ids: HashSet<String>,
}

#[derive(Clone)]
pub struct AcpServer {
    inner: Arc<Mutex<AcpServerInner>>,
    out_tx: mpsc::UnboundedSender<Value>,
}

impl AcpServer {
    pub fn new(out_tx: mpsc::UnboundedSender<Value>, overrides: AcpSessionOverrides) -> Self {
        Self {
            inner: Arc::new(Mutex::new(AcpServerInner {
                initialized: false,
                overrides,
                sessions: HashMap::new(),
                pending_ids: HashSet::new(),
            })),
            out_tx,
        }
    }

    fn send_wire(&self, msg: Value) {
        let _ = self.out_tx.send(msg);
    }

    fn finish_request(
        &self,
        id_val: Value,
        id_key: Option<&str>,
        payload_key: &str,
        payload: Value,
    ) {
        if let Some(k) = id_key {
            if let Ok(mut g) = self.inner.lock() {
                g.pending_ids.remove(k);
            }
        }
        let mut obj = Map::new();
        obj.insert("jsonrpc".into(), json!("2.0"));
        obj.insert("id".into(), id_val);
        obj.insert(payload_key.into(), payload);
        self.send_wire(Value::Object(obj));
    }

    fn send_session_update(&self, session_id: &str, update: Value) {
        self.send_wire(json!({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": session_id,
                "update": update,
            }
        }));
    }

    /// Processes a single newline-delimited JSON-RPC 2.0 frame.
    pub fn handle_raw_line(&self, raw_line: &str) {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            return;
        }
        if raw_line.len() > MAX_ACP_LINE_BYTES {
            self.send_wire(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": {
                    "code": -32600,
                    "message": "ACP message exceeds 16 MiB."
                }
            }));
            return;
        }

        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(_) => {
                self.send_wire(json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": {
                        "code": -32700,
                        "message": "Parse error"
                    }
                }));
                return;
            }
        };

        let Some(obj) = msg.as_object() else {
            self.send_wire(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": {
                    "code": -32600,
                    "message": "Invalid request"
                }
            }));
            return;
        };

        let valid_version = obj.get("jsonrpc").and_then(|v| v.as_str()) == Some("2.0");
        let method_opt = obj.get("method").and_then(|v| v.as_str());
        let has_id = obj.contains_key("id");
        let id_val = obj.get("id").cloned().unwrap_or(Value::Null);
        let id_type_ok =
            !has_id || id_val.is_null() || id_val.is_string() || id_val.is_i64() || id_val.is_u64();

        if !valid_version || method_opt.is_none() || !id_type_ok {
            self.send_wire(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": {
                    "code": -32600,
                    "message": "Invalid request"
                }
            }));
            return;
        }

        let method = method_opt.unwrap();
        let is_notification = !has_id;
        if is_notification && method != "session/cancel" {
            // Ignore unknown/unhandled notifications per JSON-RPC 2.0 & ACP v1
            return;
        }

        let id_key = if is_notification {
            None
        } else {
            let key = serde_json::to_string(&id_val).unwrap_or_default();
            let mut guard = self.inner.lock().unwrap();
            if guard.pending_ids.contains(&key) {
                drop(guard);
                self.send_wire(json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": {
                        "code": -32600,
                        "message": "Duplicate outstanding request id"
                    }
                }));
                return;
            }
            guard.pending_ids.insert(key.clone());
            Some(key)
        };

        let params_val = obj.get("params").cloned().unwrap_or_else(|| json!({}));
        let Some(params) = params_val.as_object() else {
            if !is_notification {
                self.finish_request(
                    id_val,
                    id_key.as_deref(),
                    "error",
                    json!({
                        "code": -32602,
                        "message": "params must be an object."
                    }),
                );
            }
            return;
        };

        if method == "session/prompt" {
            if is_notification {
                return;
            }
            if let Err(err) = self.start_prompt(params, id_val.clone(), id_key.clone()) {
                self.finish_request(
                    id_val,
                    id_key.as_deref(),
                    "error",
                    json!({
                        "code": err.code,
                        "message": err.message,
                    }),
                );
            }
            return;
        }

        let result = self.dispatch_sync(method, params);
        if !is_notification {
            match result {
                Ok(val) => {
                    self.finish_request(id_val, id_key.as_deref(), "result", val);
                }
                Err(err) => {
                    self.finish_request(
                        id_val,
                        id_key.as_deref(),
                        "error",
                        json!({
                            "code": err.code,
                            "message": err.message,
                        }),
                    );
                }
            }
        }
    }

    fn dispatch_sync(
        &self,
        method: &str,
        params: &Map<String, Value>,
    ) -> std::result::Result<Value, RpcError> {
        if method == "initialize" {
            let mut guard = self.inner.lock().unwrap();
            if guard.initialized {
                return Err(RpcError::invalid_request("Already initialized."));
            }
            let pv = params
                .get("protocolVersion")
                .and_then(|v| if v.is_boolean() { None } else { v.as_i64() })
                .ok_or_else(|| {
                    RpcError::invalid_params("protocolVersion must be a positive integer.")
                })?;
            if pv < 1 {
                return Err(RpcError::invalid_params(
                    "protocolVersion must be a positive integer.",
                ));
            }
            if let Some(cc) = params.get("clientCapabilities") {
                if !cc.is_object() && !cc.is_null() {
                    return Err(RpcError::invalid_params(
                        "clientCapabilities must be an object.",
                    ));
                }
            }
            guard.initialized = true;
            return Ok(json!({
                "protocolVersion": 1,
                "agentInfo": {
                    "name": "freehand",
                    "version": VERSION,
                },
                "agentCapabilities": {
                    "loadSession": true,
                    "promptCapabilities": {
                        "image": true,
                        "embeddedContext": true,
                    },
                    "mcpCapabilities": {
                        "http": true,
                        "sse": true,
                    },
                },
                "authMethods": [],
            }));
        }

        {
            let guard = self.inner.lock().unwrap();
            if !guard.initialized {
                return Err(RpcError::invalid_request(
                    "Initialize the connection first.",
                ));
            }
        }

        match method {
            "authenticate" => Ok(json!({})),
            "session/new" => self.handle_session_open(params, false),
            "session/load" => self.handle_session_open(params, true),
            "session/cancel" => {
                let sid = require_nonempty_string(params, "sessionId")?;
                let entry_arc = self.get_session(&sid)?;
                let mut entry = entry_arc.lock().unwrap();
                if let Some(cancel) = entry.active_cancel.clone() {
                    entry.cancelled_by_client = true;
                    cancel.cancel();
                }
                Ok(json!({}))
            }
            "session/set_model" => {
                let sid = require_nonempty_string(params, "sessionId")?;
                let model_id = params
                    .get("modelId")
                    .or_else(|| params.get("model"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty() && !s.contains('\0'))
                    .ok_or_else(|| RpcError::invalid_params("modelId must be a nonempty string."))?
                    .to_string();

                let entry_arc = self.get_session(&sid)?;
                let mut entry = entry_arc.lock().unwrap();
                if entry.active_cancel.is_some() {
                    return Err(RpcError::server_busy(
                        "Cannot change model while a prompt is running.",
                    ));
                }
                entry.session.config.model = model_id.clone();
                if let Some(cw) = lookup_model_metadata(&model_id).context_window {
                    entry.session.config.context_window = Some(cw);
                }
                if let Some(eff) = params
                    .get("reasoningEffort")
                    .or_else(|| params.get("effort"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                {
                    entry.session.config.reasoning_effort = eff.to_string();
                }
                entry
                    .session
                    .save_config()
                    .map_err(|_| RpcError::internal("Failed saving session configuration."))?;
                Ok(json!({}))
            }
            "session/set_mode" => {
                let sid = require_nonempty_string(params, "sessionId")?;
                let mode_id = params
                    .get("modeId")
                    .or_else(|| params.get("mode"))
                    .or_else(|| params.get("reasoningEffort"))
                    .or_else(|| params.get("effort"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty() && !s.contains('\0'))
                    .ok_or_else(|| RpcError::invalid_params("modeId must be a nonempty string."))?
                    .to_string();

                let entry_arc = self.get_session(&sid)?;
                let mut entry = entry_arc.lock().unwrap();
                if entry.active_cancel.is_some() {
                    return Err(RpcError::server_busy(
                        "Cannot change mode while a prompt is running.",
                    ));
                }
                if matches!(
                    mode_id.as_str(),
                    "none" | "low" | "medium" | "high" | "xhigh" | "max"
                ) {
                    entry.session.config.reasoning_effort = mode_id.clone();
                } else {
                    entry
                        .session
                        .config
                        .extra
                        .insert("acp_mode".into(), Value::String(mode_id));
                }
                if let Some(model_str) = params
                    .get("modelId")
                    .or_else(|| params.get("model"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                {
                    entry.session.config.model = model_str.to_string();
                    if let Some(cw) = lookup_model_metadata(model_str).context_window {
                        entry.session.config.context_window = Some(cw);
                    }
                }
                entry
                    .session
                    .save_config()
                    .map_err(|_| RpcError::internal("Failed saving session configuration."))?;
                Ok(json!({}))
            }
            _ => Err(RpcError::method_not_found("Method not found")),
        }
    }

    fn get_session(&self, sid: &str) -> std::result::Result<Arc<Mutex<AcpSessionEntry>>, RpcError> {
        let guard = self.inner.lock().unwrap();
        guard.sessions.get(sid).cloned().ok_or_else(|| {
            RpcError::invalid_params("Unknown sessionId; create or load the session first.")
        })
    }

    fn handle_session_open(
        &self,
        params: &Map<String, Value>,
        load: bool,
    ) -> std::result::Result<Value, RpcError> {
        let overrides = {
            let guard = self.inner.lock().unwrap();
            let already_open = load
                && params
                    .get("sessionId")
                    .and_then(|v| v.as_str())
                    .map(|sid| guard.sessions.contains_key(sid))
                    .unwrap_or(false);
            if guard.sessions.len() >= MAX_ACP_SESSIONS && !already_open {
                return Err(RpcError::new(
                    -32001,
                    "Too many open sessions; start another ACP connection.",
                ));
            }
            guard.overrides.clone()
        };

        if load {
            let sid = require_nonempty_string(params, "sessionId")?;
            if !is_valid_session_id(&sid) {
                return Err(RpcError::invalid_params("Invalid sessionId."));
            }

            let target_dir = sessions_root().join(&sid);
            let is_symlink = fs::symlink_metadata(&target_dir)
                .map(|m| m.file_type().is_symlink())
                .unwrap_or(false);
            if is_symlink || !target_dir.join("config.json").is_file() {
                return Err(RpcError::invalid_params("Session not found."));
            }

            let mut session = SessionHandle::load_dir(&target_dir)
                .map_err(|_| RpcError::invalid_params("Session not found."))?;

            let session_workdir = PathBuf::from(&session.config.workdir);
            let canon_session_wd =
                fs::canonicalize(&session_workdir).unwrap_or_else(|_| session_workdir.clone());

            let resolved_cwd = if params.contains_key("cwd") {
                let cwd_str = require_nonempty_string(params, "cwd")?;
                let p = PathBuf::from(&cwd_str);
                if !p.is_absolute() || !p.is_dir() {
                    return Err(RpcError::invalid_params(
                        "cwd must be an existing absolute directory.",
                    ));
                }
                let canon_cwd = fs::canonicalize(&p).unwrap_or(p);
                if canon_cwd != canon_session_wd {
                    return Err(RpcError::invalid_params(
                        "cwd does not match the saved session directory.",
                    ));
                }
                canon_cwd
            } else {
                canon_session_wd
            };

            let mcp_servers = parse_acp_mcp_servers(params.get("mcpServers"), &resolved_cwd)?;

            // Check if already open and ensure not currently running a turn
            {
                let mut guard = self.inner.lock().unwrap();
                if let Some(existing_arc) = guard.sessions.get(&session.id) {
                    let existing = existing_arc.lock().unwrap();
                    if existing.active_cancel.is_some() {
                        return Err(RpcError::server_busy(
                            "Cannot load a session while a prompt is running.",
                        ));
                    }
                    let _ = fs::remove_file(existing.session.dir.join(ACP_MCP_MARKER));
                }
                guard.sessions.remove(&session.id);
            }

            write_session_acp_mcp_binding(&mut session, &mcp_servers, true)?;

            let replay_requested = params
                .get("replayHistory")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            if replay_requested {
                self.replay_session_history(&session);
            }

            let sid_final = session.id.clone();
            let entry = Arc::new(Mutex::new(AcpSessionEntry {
                session,
                mcp_servers,
                announce_mcp_on_first_turn: false,
                active_cancel: None,
                cancelled_by_client: false,
            }));
            self.inner.lock().unwrap().sessions.insert(sid_final, entry);
            Ok(json!({}))
        } else {
            let cwd_str = require_nonempty_string(params, "cwd")?;
            let cwd_path = PathBuf::from(&cwd_str);
            if !cwd_path.is_absolute() || !cwd_path.is_dir() {
                return Err(RpcError::invalid_params(
                    "cwd must be an existing absolute directory.",
                ));
            }
            let canon_cwd = fs::canonicalize(&cwd_path).unwrap_or(cwd_path);
            let mcp_servers = parse_acp_mcp_servers(params.get("mcpServers"), &canon_cwd)?;

            let mut session = SessionHandle::create(CreateSessionOpts {
                cwd: Some(canon_cwd),
                no_project: false,
                interactive: true,
                web: false,
                provider: overrides.provider,
                model: overrides.model,
                api_base: overrides.api_base,
                api_key_env: overrides.api_key_env,
                effort: overrides.effort,
            })
            .map_err(|_| RpcError::internal("Could not create session."))?;

            write_session_acp_mcp_binding(&mut session, &mcp_servers, false)?;

            let sid = session.id.clone();
            let has_mcp = !mcp_servers.is_empty();
            let entry = Arc::new(Mutex::new(AcpSessionEntry {
                session,
                mcp_servers,
                announce_mcp_on_first_turn: has_mcp,
                active_cancel: None,
                cancelled_by_client: false,
            }));
            self.inner
                .lock()
                .unwrap()
                .sessions
                .insert(sid.clone(), entry);
            Ok(json!({ "sessionId": sid }))
        }
    }

    fn replay_session_history(&self, session: &SessionHandle) {
        let sid = &session.id;
        for ev in session.read_journal_history() {
            let kind = ev.get("type").and_then(|v| v.as_str()).unwrap_or("");
            match kind {
                "user" | "assistant" | "thought" => {
                    let update_kind = match kind {
                        "user" => "user_message_chunk",
                        "assistant" => "agent_message_chunk",
                        _ => "agent_thought_chunk",
                    };
                    let text = ev.get("text").and_then(|v| v.as_str()).unwrap_or("");
                    if !text.is_empty() {
                        self.send_session_update(
                            sid,
                            json!({
                                "sessionUpdate": update_kind,
                                "content": {
                                    "type": "text",
                                    "text": text,
                                }
                            }),
                        );
                    }
                }
                "tool" => {
                    let tool_id = Uuid::new_v4().simple().to_string();
                    let name = ev.get("name").and_then(|v| v.as_str()).unwrap_or("bash");
                    let args = ev.get("args").cloned().unwrap_or_else(|| json!({}));
                    let title = args
                        .get("description")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or(name);
                    let tool_kind = if name == "bash" { "execute" } else { "other" };
                    let ok = ev.get("ok").and_then(|v| v.as_bool()).unwrap_or(true);
                    let output = ev.get("output").and_then(|v| v.as_str()).unwrap_or("");

                    self.send_session_update(
                        sid,
                        json!({
                            "sessionUpdate": "tool_call",
                            "toolCallId": tool_id,
                            "title": title,
                            "kind": tool_kind,
                            "status": "in_progress",
                            "rawInput": args,
                        }),
                    );
                    self.send_session_update(
                        sid,
                        json!({
                            "sessionUpdate": "tool_call_update",
                            "toolCallId": tool_id,
                            "status": if ok { "completed" } else { "failed" },
                            "content": [{
                                "type": "content",
                                "content": {
                                    "type": "text",
                                    "text": output,
                                }
                            }],
                        }),
                    );
                }
                _ => {}
            }
        }
    }

    fn start_prompt(
        &self,
        params: &Map<String, Value>,
        id_val: Value,
        id_key: Option<String>,
    ) -> std::result::Result<(), RpcError> {
        {
            let guard = self.inner.lock().unwrap();
            if !guard.initialized {
                return Err(RpcError::invalid_request(
                    "Initialize the connection first.",
                ));
            }
        }

        let sid = require_nonempty_string(params, "sessionId")?;
        let mut turn_input = extract_prompt_content(params.get("prompt"))?;
        let entry_arc = self.get_session(&sid)?;

        let (session_snapshot, cancel_tok) = {
            let mut entry = entry_arc.lock().unwrap();
            if entry.active_cancel.is_some() {
                return Err(RpcError::server_busy(
                    "A prompt is already running in this session.",
                ));
            }
            if entry.announce_mcp_on_first_turn && !entry.mcp_servers.is_empty() {
                let names: Vec<String> = entry.mcp_servers.keys().cloned().collect();
                let mcp_note = format!(
                    "<acp_mcp_servers>\nACP client MCP servers available in this session via `freehand mcp tools <server>` and `freehand mcp call <server> <tool> '<JSON>'`:\n{}\n</acp_mcp_servers>\n\n",
                    names
                        .iter()
                        .map(|n| format!("- {n}"))
                        .collect::<Vec<_>>()
                        .join("\n")
                );
                turn_input.text = format!("{mcp_note}{}", turn_input.text);
            }
            let tok = CancellationToken::new();
            entry.active_cancel = Some(tok.clone());
            entry.cancelled_by_client = false;
            (entry.session.clone(), tok)
        };

        let server = self.clone();
        tokio::spawn(async move {
            let authenticated = tokio::select! {
                biased;
                _ = cancel_tok.cancelled() => false,
                result = freehand_core::auth::resolve_credential(&session_snapshot.config) => result.is_ok(),
            };
            if !authenticated || cancel_tok.is_cancelled() {
                {
                    let mut entry = entry_arc.lock().unwrap();
                    entry.active_cancel = None;
                    entry.cancelled_by_client = false;
                }
                if cancel_tok.is_cancelled() {
                    server.finish_request(
                        id_val,
                        id_key.as_deref(),
                        "result",
                        json!({ "stopReason": "cancelled" }),
                    );
                    return;
                }
                server.finish_request(
                    id_val,
                    id_key.as_deref(),
                    "error",
                    json!({
                        "code": -32000,
                        "message": "Authentication required. Run `freehand login` in a terminal first.",
                    }),
                );
                return;
            }

            let mut agent = match Agent::new(session_snapshot) {
                Ok(a) => a,
                Err(_) => {
                    {
                        let mut entry = entry_arc.lock().unwrap();
                        entry.active_cancel = None;
                        entry.cancelled_by_client = false;
                    }
                    server.finish_request(
                        id_val,
                        id_key.as_deref(),
                        "error",
                        json!({
                            "code": -32603,
                            "message": "Freehand could not initialize the session agent.",
                        }),
                    );
                    return;
                }
            };

            let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentEvent>();
            let server_for_events = server.clone();
            let sid_for_events = sid.clone();

            let streamer = tokio::spawn(async move {
                let mut open_tool_id: Option<String> = None;
                let mut open_tool_output = String::new();

                while let Some(ev) = ev_rx.recv().await {
                    match ev {
                        AgentEvent::ReasoningDelta(delta) => {
                            if !delta.is_empty() {
                                server_for_events.send_session_update(
                                    &sid_for_events,
                                    json!({
                                        "sessionUpdate": "agent_thought_chunk",
                                        "content": {
                                            "type": "text",
                                            "text": delta,
                                        }
                                    }),
                                );
                            }
                        }
                        AgentEvent::TextDelta(delta) => {
                            if !delta.is_empty() {
                                server_for_events.send_session_update(
                                    &sid_for_events,
                                    json!({
                                        "sessionUpdate": "agent_message_chunk",
                                        "content": {
                                            "type": "text",
                                            "text": delta,
                                        }
                                    }),
                                );
                            }
                        }
                        AgentEvent::Retry { .. } | AgentEvent::TransportFallback { .. } => {
                            server_for_events.send_session_update(
                                &sid_for_events,
                                json!({
                                    "sessionUpdate": "agent_message_chunk",
                                    "content": {
                                        "type": "text",
                                        "text": "\n\n[Retrying the model request; partial output may repeat.]\n\n",
                                    }
                                }),
                            );
                        }
                        AgentEvent::ToolStart {
                            call_id,
                            name,
                            args,
                        } => {
                            let tid = if call_id.trim().is_empty() {
                                Uuid::new_v4().simple().to_string()
                            } else {
                                call_id
                            };
                            let title = args
                                .get("description")
                                .and_then(|v| v.as_str())
                                .filter(|s| !s.is_empty())
                                .unwrap_or(&name);
                            let kind = if name == "bash" { "execute" } else { "other" };
                            open_tool_id = Some(tid.clone());
                            open_tool_output.clear();
                            server_for_events.send_session_update(
                                &sid_for_events,
                                json!({
                                    "sessionUpdate": "tool_call",
                                    "toolCallId": tid,
                                    "title": title,
                                    "kind": kind,
                                    "status": "in_progress",
                                    "rawInput": args,
                                }),
                            );
                        }
                        AgentEvent::ToolOutput { delta } => {
                            if let Some(ref tid) = open_tool_id {
                                open_tool_output.push_str(&delta);
                                if open_tool_output.len() > 40_000 {
                                    let safe = open_tool_output
                                        .char_indices()
                                        .map(|(i, _)| i)
                                        .find(|&i| i >= open_tool_output.len() - 32_000)
                                        .unwrap_or(0);
                                    open_tool_output.drain(..safe);
                                }
                                server_for_events.send_session_update(
                                    &sid_for_events,
                                    json!({
                                        "sessionUpdate": "tool_call_update",
                                        "toolCallId": tid,
                                        "status": "in_progress",
                                        "content": [{
                                            "type": "content",
                                            "content": {
                                                "type": "text",
                                                "text": open_tool_output,
                                            }
                                        }],
                                    }),
                                );
                            }
                        }
                        AgentEvent::ToolEnd { output, ok, .. } => {
                            if let Some(tid) = open_tool_id.take() {
                                open_tool_output.clear();
                                server_for_events.send_session_update(
                                    &sid_for_events,
                                    json!({
                                        "sessionUpdate": "tool_call_update",
                                        "toolCallId": tid,
                                        "status": if ok { "completed" } else { "failed" },
                                        "content": [{
                                            "type": "content",
                                            "content": {
                                                "type": "text",
                                                "text": output,
                                            }
                                        }],
                                    }),
                                );
                            }
                        }
                        _ => {}
                    }
                }

                // Close any tool call left open when turn ends abruptly
                if let Some(tid) = open_tool_id.take() {
                    server_for_events.send_session_update(
                        &sid_for_events,
                        json!({
                            "sessionUpdate": "tool_call_update",
                            "toolCallId": tid,
                            "status": "failed",
                            "content": [{
                                "type": "content",
                                "content": {
                                    "type": "text",
                                    "text": open_tool_output,
                                }
                            }],
                        }),
                    );
                }
            });

            entry_arc.lock().unwrap().announce_mcp_on_first_turn = false;
            let turn_res = agent
                .run_turn(Some(turn_input), Some(ev_tx), cancel_tok.clone())
                .await;
            let _ = streamer.await;

            let was_cancelled = {
                let mut entry = entry_arc.lock().unwrap();
                entry.session = agent.session;
                entry.active_cancel = None;
                let c = entry.cancelled_by_client || cancel_tok.is_cancelled();
                entry.cancelled_by_client = false;
                c
            };

            match turn_res {
                Ok(tr) => {
                    if was_cancelled || tr.status == "interrupted" {
                        server.finish_request(
                            id_val,
                            id_key.as_deref(),
                            "result",
                            json!({ "stopReason": "cancelled" }),
                        );
                    } else {
                        let stop_reason = match tr.status.as_str() {
                            "replied" | "done" => Some("end_turn"),
                            "stopped_max_turns" => Some("max_turn_requests"),
                            "stopped_refusal" => Some("refusal"),
                            "context_full" => Some("max_tokens"),
                            _ => None,
                        };
                        if let Some(reason) = stop_reason {
                            server.finish_request(
                                id_val,
                                id_key.as_deref(),
                                "result",
                                json!({ "stopReason": reason }),
                            );
                        } else {
                            server.finish_request(
                                id_val,
                                id_key.as_deref(),
                                "error",
                                json!({
                                    "code": -32603,
                                    "message": "The Freehand turn failed or reached a usage limit.",
                                }),
                            );
                        }
                    }
                }
                Err(_) => {
                    if was_cancelled {
                        server.finish_request(
                            id_val,
                            id_key.as_deref(),
                            "result",
                            json!({ "stopReason": "cancelled" }),
                        );
                    } else {
                        server.finish_request(
                            id_val,
                            id_key.as_deref(),
                            "error",
                            json!({
                                "code": -32603,
                                "message": "The Freehand turn failed or reached a usage limit.",
                            }),
                        );
                    }
                }
            }
        });

        Ok(())
    }

    pub fn shutdown(&self) {
        let entries: Vec<Arc<Mutex<AcpSessionEntry>>> = {
            let guard = self.inner.lock().unwrap();
            guard.sessions.values().cloned().collect()
        };
        for entry_arc in entries {
            if let Ok(mut entry) = entry_arc.lock() {
                if let Some(c) = entry.active_cancel.clone() {
                    entry.cancelled_by_client = true;
                    c.cancel();
                }
                let _ = fs::remove_file(entry.session.dir.join(ACP_MCP_MARKER));
            }
        }
    }
}

fn require_nonempty_string(
    obj: &Map<String, Value>,
    key: &str,
) -> std::result::Result<String, RpcError> {
    let s = obj
        .get(key)
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty() && !s.contains('\0'))
        .ok_or_else(|| RpcError::invalid_params(format!("{key} must be a nonempty string.")))?;
    Ok(s.to_string())
}

fn is_valid_session_id(sid: &str) -> bool {
    let mut chars = sid.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_alphanumeric() {
        return false;
    }
    sid.len() <= 128 && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
}

fn is_valid_mcp_name(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_alphanumeric() {
        return false;
    }
    name.len() <= 128 && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
}

fn is_valid_http_header_name(name: &str) -> bool {
    !name.is_empty()
        && name.chars().all(|c| {
            c.is_ascii_alphanumeric()
                || matches!(
                    c,
                    '!' | '#'
                        | '$'
                        | '%'
                        | '&'
                        | '\''
                        | '*'
                        | '+'
                        | '-'
                        | '.'
                        | '^'
                        | '_'
                        | '`'
                        | '|'
                        | '~'
                )
        })
}

fn parse_kv_pairs(
    field_val: Option<&Value>,
    is_http_headers: bool,
) -> std::result::Result<BTreeMap<String, String>, RpcError> {
    let mut out = BTreeMap::new();
    let Some(val) = field_val else {
        return Ok(out);
    };
    if val.is_null() {
        return Ok(out);
    }

    if let Some(arr) = val.as_array() {
        for pair in arr {
            let Some(pobj) = pair.as_object() else {
                return Err(RpcError::invalid_params("Invalid MCP env/header pair."));
            };
            let Some(k) = pobj.get("name").and_then(|v| v.as_str()) else {
                return Err(RpcError::invalid_params("Invalid MCP env/header pair."));
            };
            let Some(v) = pobj.get("value").and_then(|v| v.as_str()) else {
                return Err(RpcError::invalid_params("Invalid MCP env/header pair."));
            };
            if k.is_empty() || k.contains('\0') || v.contains('\0') || out.contains_key(k) {
                return Err(RpcError::invalid_params("Invalid MCP env/header pair."));
            }
            if is_http_headers {
                if !is_valid_http_header_name(k) || v.contains('\r') || v.contains('\n') {
                    return Err(RpcError::invalid_params("Invalid MCP HTTP header."));
                }
            } else if k.contains('=') {
                return Err(RpcError::invalid_params("Invalid MCP env variable name."));
            }
            out.insert(k.to_string(), v.to_string());
        }
        return Ok(out);
    }

    if let Some(map) = val.as_object() {
        for (k, v_val) in map {
            let Some(v) = v_val.as_str() else {
                return Err(RpcError::invalid_params("Invalid MCP env/header value."));
            };
            if k.is_empty() || k.contains('\0') || v.contains('\0') {
                return Err(RpcError::invalid_params("Invalid MCP env/header pair."));
            }
            if is_http_headers {
                if !is_valid_http_header_name(k) || v.contains('\r') || v.contains('\n') {
                    return Err(RpcError::invalid_params("Invalid MCP HTTP header."));
                }
            } else if k.contains('=') {
                return Err(RpcError::invalid_params("Invalid MCP env variable name."));
            }
            out.insert(k.clone(), v.to_string());
        }
        return Ok(out);
    }

    Err(RpcError::invalid_params(
        "MCP env/headers must be lists of name/value pairs.",
    ))
}

pub fn parse_acp_mcp_servers(
    raw: Option<&Value>,
    cwd: &Path,
) -> std::result::Result<BTreeMap<String, McpServerConfig>, RpcError> {
    let Some(val) = raw else {
        return Ok(BTreeMap::new());
    };
    if val.is_null() {
        return Ok(BTreeMap::new());
    }
    let Some(arr) = val.as_array() else {
        return Err(RpcError::invalid_params(
            "mcpServers must be a list of at most 64 servers.",
        ));
    };
    if arr.len() > 64 {
        return Err(RpcError::invalid_params(
            "mcpServers must be a list of at most 64 servers.",
        ));
    }

    let global_cfg = UserConfig::load();
    let mut out = BTreeMap::new();

    for item in arr {
        let Some(obj) = item.as_object() else {
            return Err(RpcError::invalid_params(
                "Each MCP server must be an object.",
            ));
        };
        let name = obj
            .get("name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| RpcError::invalid_params("MCP server requires a name."))?;
        if !is_valid_mcp_name(name) {
            return Err(RpcError::invalid_params(
                "MCP names must use letters, digits, underscore, dot or hyphen.",
            ));
        }
        if out.contains_key(name) || global_cfg.mcp_servers.contains_key(name) {
            return Err(RpcError::invalid_params(
                "MCP server names must be unique and must not shadow global servers.",
            ));
        }

        let kind = obj.get("type").and_then(|v| v.as_str()).unwrap_or_else(|| {
            if obj.contains_key("url") {
                "http"
            } else {
                "stdio"
            }
        });

        match kind {
            "http" | "sse" => {
                let url_str = obj
                    .get("url")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| RpcError::invalid_params("MCP HTTP servers require a URL."))?;
                let parsed = Url::parse(url_str).map_err(|_| {
                    RpcError::invalid_params(
                        "MCP URLs must use HTTP(S), without userinfo or fragments.",
                    )
                })?;
                let valid = matches!(parsed.scheme(), "http" | "https")
                    && parsed.host_str().is_some()
                    && parsed.fragment().is_none()
                    && parsed.username().is_empty()
                    && parsed.password().is_none();
                if !valid {
                    return Err(RpcError::invalid_params(
                        "MCP URLs must use HTTP(S), without userinfo or fragments.",
                    ));
                }
                let headers = parse_kv_pairs(obj.get("headers"), true)?;
                out.insert(
                    name.to_string(),
                    McpServerConfig {
                        url: Some(url_str.to_string()),
                        headers,
                        ..Default::default()
                    },
                );
            }
            "stdio" => {
                let cmd = obj
                    .get("command")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty() && !s.contains('\0'))
                    .ok_or_else(|| {
                        RpcError::invalid_params("MCP stdio servers require a command.")
                    })?;
                let args: Vec<String> = match obj.get("args") {
                    None | Some(Value::Null) => Vec::new(),
                    Some(Value::Array(list)) => {
                        let mut res = Vec::with_capacity(list.len());
                        for a in list {
                            let Some(s) = a.as_str().filter(|s| !s.contains('\0')) else {
                                return Err(RpcError::invalid_params(
                                    "MCP stdio args must be strings.",
                                ));
                            };
                            res.push(s.to_string());
                        }
                        res
                    }
                    _ => {
                        return Err(RpcError::invalid_params(
                            "MCP stdio args must be an array of strings.",
                        ))
                    }
                };
                let env = parse_kv_pairs(obj.get("env"), false)?;
                out.insert(
                    name.to_string(),
                    McpServerConfig {
                        command: Some(cmd.to_string()),
                        args,
                        env,
                        cwd: Some(cwd.to_string_lossy().to_string()),
                        ..Default::default()
                    },
                );
            }
            _ => {
                return Err(RpcError::invalid_params("Unsupported MCP transport type."));
            }
        }
    }

    Ok(out)
}

fn write_session_acp_mcp_binding(
    session: &mut SessionHandle,
    servers: &BTreeMap<String, McpServerConfig>,
    is_load: bool,
) -> std::result::Result<(), RpcError> {
    let mut historic: HashSet<String> = HashSet::new();
    if let Some(arr) = session
        .record
        .extra
        .get("acp_mcp_names")
        .and_then(|v| v.as_array())
    {
        for v in arr {
            if let Some(s) = v.as_str() {
                historic.insert(s.to_string());
            }
        }
    }
    if let Ok(Some(prev)) = load_session_acp_mcp_binding(&session.dir) {
        historic.extend(prev.names);
        historic.extend(prev.removed);
    }

    let current_names: Vec<String> = servers.keys().cloned().collect();
    let mut removed: Vec<String> = historic
        .iter()
        .filter(|n| !servers.contains_key(*n))
        .cloned()
        .collect();
    removed.sort();

    let mut all_known: Vec<String> = historic.into_iter().collect();
    for n in &current_names {
        if !all_known.contains(n) {
            all_known.push(n.clone());
        }
    }
    all_known.sort();

    if !all_known.is_empty() {
        session
            .record
            .extra
            .insert("acp_mcp_names".into(), json!(all_known));
        let _ = session.save_record();

        let binding = AcpMcpBindingFile {
            names: current_names.clone(),
            removed,
            servers: servers.clone(),
        };
        let bytes = serde_json::to_vec_pretty(&binding)
            .map_err(|_| RpcError::internal("Failed serializing ACP MCP binding."))?;
        write_atomic_0600(&session.dir.join(ACP_MCP_MARKER), &bytes)
            .map_err(|_| RpcError::internal("Failed persisting ACP MCP binding."))?;
    }

    if is_load {
        if let Ok(mut tm) = TranscriptManager::load_or_init(&session.dir) {
            if !tm.items.is_empty()
                && (!current_names.is_empty() || session.record.extra.contains_key("acp_mcp_names"))
            {
                let body = if current_names.is_empty() {
                    "No MCP servers.".to_string()
                } else {
                    format!(
                        "Available MCP servers (`freehand mcp tools <server>`, `freehand mcp call <server> <tool> '<JSON>'`): {}",
                        current_names.join(", ")
                    )
                };
                let note = format!(
                    "<context>\nMCP connections have been refreshed for this session. The current server list replaces the earlier list.\n{body}\n</context>"
                );
                tm.push_harness_note(&session.config.provider, &note);
                let _ = tm.save(true);
            }
        }
    }

    Ok(())
}

fn detect_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        Some("image/jpeg")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

pub fn extract_prompt_content(
    blocks_val: Option<&Value>,
) -> std::result::Result<UserTurnInput, RpcError> {
    let Some(arr) = blocks_val.and_then(|v| v.as_array()) else {
        return Err(RpcError::invalid_params(
            "prompt must be a nonempty list of content blocks.",
        ));
    };
    if arr.is_empty() {
        return Err(RpcError::invalid_params(
            "prompt must be a nonempty list of content blocks.",
        ));
    }

    let mut texts: Vec<String> = Vec::new();
    let mut image_data_urls: Vec<String> = Vec::new();

    for block in arr {
        let Some(obj) = block.as_object() else {
            return Err(RpcError::invalid_params("Content blocks must be objects."));
        };
        let kind = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
        match kind {
            "text" => {
                let Some(text) = obj.get("text").and_then(|v| v.as_str()) else {
                    return Err(RpcError::invalid_params("Text content must be a string."));
                };
                texts.push(text.to_string());
            }
            "resource_link" => {
                let name = require_nonempty_string(obj, "name")?;
                let uri = require_nonempty_string(obj, "uri")?;
                texts.push(format!("{name}: {uri}"));
            }
            "image" | "resource" => {
                let res_obj = if kind == "image" {
                    obj
                } else {
                    obj.get("resource")
                        .and_then(|v| v.as_object())
                        .ok_or_else(|| RpcError::invalid_params("resource must be an object."))?
                };
                let label = if kind == "image" {
                    "image".to_string()
                } else {
                    require_nonempty_string(res_obj, "uri")?
                };

                if kind == "resource" {
                    if let Some(txt) = res_obj.get("text").and_then(|v| v.as_str()) {
                        texts.push(format!("{label}:\n{txt}"));
                        continue;
                    }
                }

                let b64_field = if kind == "image" { "data" } else { "blob" };
                let raw_b64 = require_nonempty_string(res_obj, b64_field)?;
                let clean_b64: String = raw_b64.chars().filter(|c| !c.is_whitespace()).collect();
                let decoded = base64::engine::general_purpose::STANDARD
                    .decode(&clean_b64)
                    .map_err(|_| RpcError::invalid_params("Invalid base64 content."))?;

                let mime = res_obj
                    .get("mimeType")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();

                if mime.starts_with("image/") {
                    if let Some(actual_mime) = detect_image_mime(&decoded) {
                        if actual_mime != mime
                            && !(mime == "image/jpg" && actual_mime == "image/jpeg")
                        {
                            return Err(RpcError::invalid_params(
                                "Unsupported image format or mismatched MIME type.",
                            ));
                        }
                        let canonical_b64 =
                            base64::engine::general_purpose::STANDARD.encode(&decoded);
                        image_data_urls.push(format!("data:{actual_mime};base64,{canonical_b64}"));
                    } else {
                        return Err(RpcError::invalid_params(
                            "Unsupported image format or mismatched MIME type.",
                        ));
                    }
                } else if kind == "resource" {
                    let utf8 = String::from_utf8(decoded).map_err(|_| {
                        RpcError::invalid_params(
                            "Binary resources other than images are not supported.",
                        )
                    })?;
                    texts.push(format!("{label}:\n{utf8}"));
                } else {
                    return Err(RpcError::invalid_params(
                        "Image content requires a supported image MIME type.",
                    ));
                }
            }
            _ => {
                return Err(RpcError::invalid_params("Unsupported prompt content type."));
            }
        }
    }

    let combined_text = texts.join("\n\n");
    if image_data_urls.len() > MAX_ACP_IMAGES
        || (combined_text.trim().is_empty() && image_data_urls.is_empty())
    {
        return Err(RpcError::invalid_params(
            "The prompt is empty or contains too many images (maximum 8).",
        ));
    }

    Ok(UserTurnInput {
        text: combined_text,
        image_data_urls,
    })
}

/// Runs the line-delimited JSON-RPC 2.0 ACP v1 loop over arbitrary async streams.
pub async fn run_acp_stream<R, W>(
    mut reader: R,
    mut writer: W,
    overrides: AcpSessionOverrides,
) -> Result<()>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin + Send + 'static,
{
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<Value>();
    let writer_handle = tokio::spawn(async move {
        while let Some(msg) = out_rx.recv().await {
            let mut line = serde_json::to_vec(&msg)?;
            line.push(b'\n');
            writer.write_all(&line).await?;
            writer.flush().await?;
        }
        Ok::<(), anyhow::Error>(())
    });

    let server = AcpServer::new(out_tx, overrides);
    let incoming = async {
        let mut line = Vec::new();
        loop {
            line.clear();
            let n = (&mut reader)
                .take(MAX_ACP_LINE_BYTES as u64 + 1)
                .read_until(b'\n', &mut line)
                .await?;
            if n == 0 {
                return Ok(());
            }
            if n > MAX_ACP_LINE_BYTES {
                server.send_wire(json!({
                    "jsonrpc": "2.0", "id": null,
                    "error": { "code": -32600, "message": "ACP message exceeds 16 MiB." },
                }));
                while !line.ends_with(b"\n") {
                    line.clear();
                    if (&mut reader)
                        .take(8192)
                        .read_until(b'\n', &mut line)
                        .await?
                        == 0
                    {
                        return Ok(());
                    }
                }
                continue;
            }
            match std::str::from_utf8(&line) {
                Ok(text) => server.handle_raw_line(text),
                Err(_) => server.send_wire(json!({
                    "jsonrpc": "2.0", "id": null,
                    "error": { "code": -32700, "message": "Parse error" },
                })),
            }
        }
    };
    let result: Result<()> = tokio::select! {
        result = incoming => result,
        _ = server.out_tx.closed() => Ok(()),
    };
    server.shutdown();
    drop(server);
    writer_handle.await??;
    result
}

/// Runs the ACP v1 JSON-RPC 2.0 server over `stdin` and `stdout` (zero stdout log pollution).
pub async fn run_acp_stdio(overrides: AcpSessionOverrides) -> Result<()> {
    let stdin = BufReader::new(tokio::io::stdin());
    let stdout = tokio::io::stdout();
    run_acp_stream(stdin, stdout, overrides).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn malformed_and_oversized_frames_do_not_discard_the_next_request() {
        let mut input = vec![b'x'; MAX_ACP_LINE_BYTES + 32];
        input.extend_from_slice(b"\n\xff\n");
        input.extend_from_slice(
            br#"{"jsonrpc":"2.0","id":9,"method":"initialize","params":{"protocolVersion":1}}"#,
        );
        let (writer, reader) = tokio::io::duplex(8192);
        run_acp_stream(&input[..], writer, AcpSessionOverrides::default())
            .await
            .unwrap();
        let mut lines = BufReader::new(reader).lines();
        for error in [-32600, -32700] {
            let frame: Value =
                serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
            assert_eq!(frame["error"]["code"], error);
        }
        let init: Value = serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(init["id"], 9);
        assert_eq!(init["result"]["protocolVersion"], 1);
        assert!(lines.next_line().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn writer_failure_finishes_even_when_the_reader_is_still_open() {
        let (mut client, reader) = tokio::io::duplex(128);
        let (writer, output) = tokio::io::duplex(128);
        drop(output);
        client.write_all(b"{}\n").await.unwrap();
        let service = run_acp_stream(
            BufReader::new(reader),
            writer,
            AcpSessionOverrides::default(),
        );
        assert!(
            tokio::time::timeout(std::time::Duration::from_secs(2), service)
                .await
                .unwrap()
                .is_err()
        );
    }
}
