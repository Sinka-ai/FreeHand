use crate::assets::{lookup_static_asset, render_index_html};
use crate::controller::{describe_service_and_account, ControllerHub, SessionController};
use crate::security::{
    api_error, apply_security_headers, bad_host_response, SecurityGate, TICKET_TTL,
};
use crate::workbench::{
    execute_git_action, git_branch_for_dir, git_detailed_json, git_diff_file_json,
    git_summary_json, list_directory_items, search_project_files, DesktopBridge, TerminalHub,
    WorkbenchStateStore,
};
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path as AxumPath, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine;
use freehand_core::auth::{
    list_credential_statuses, remove_service_credential, save_service_api_key, AuthStore,
};
use freehand_core::config::{
    default_api_base_for_provider, default_model_for_provider, find_git_root, find_service,
    freehand_home, lookup_model_icon_slug, lookup_model_metadata, lookup_model_svg, UserConfig,
    SERVICES,
};
use freehand_core::prompt::discover_skills;
use freehand_core::session::{
    list_all_sessions, restore_trashed_session, trash_session, CreateSessionOpts, SessionHandle,
};
use freehand_core::snapshots::SnapshotManager;
use freehand_core::transcript::TranscriptManager;
use freehand_core::VERSION;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::oneshot;

pub struct AppState {
    pub security: SecurityGate,
    pub hub: ControllerHub,
    pub workbench_state: WorkbenchStateStore,
    pub terminals: TerminalHub,
    pub launch_cwd: PathBuf,
    pub started_at: f64,
    pub build_id: String,
    pub background_mode: bool,
    pub shutdown_tx: std::sync::Mutex<Option<oneshot::Sender<()>>>,
    pub desktop: Option<Arc<dyn DesktopBridge>>,
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(handle_index))
        // Core GET routes
        .route("/api/model-icons/{slug}", get(handle_model_icon_svg))
        .route("/api/ticket", get(handle_ticket))
        .route("/api/workbench/bootstrap.js", get(handle_bootstrap_js))
        .route("/api/ping", get(handle_ping))
        .route("/api/state", get(handle_state))
        .route("/api/models", get(handle_models))
        .route("/api/sidebar", get(handle_sidebar))
        .route("/api/archived", get(handle_archived))
        .route("/api/commands", get(handle_commands))
        .route("/api/settings", get(handle_get_settings))
        .route("/api/search", get(handle_search))
        .route("/api/files", get(handle_files))
        // Session GET routes
        .route("/api/sessions/{sid}", get(handle_get_session))
        .route("/api/sessions/{sid}/events", get(handle_session_events))
        .route("/api/sessions/{sid}/changes", get(handle_session_changes))
        .route("/api/sessions/{sid}/context", get(handle_session_context))
        .route("/api/sessions/{sid}/models", get(handle_session_models))
        .route("/api/sessions/{sid}/export", get(handle_session_export))
        .route("/api/sessions/{sid}/file-info", get(handle_file_info))
        .route("/api/sessions/{sid}/file-preview", get(handle_file_preview))
        .route("/api/sessions/{sid}/file", get(handle_raw_file))
        .route("/api/sessions/{sid}/pdf", get(handle_pdf_file))
        .route("/api/sessions/{sid}/download", get(handle_download_file))
        // Workbench GET routes
        .route("/api/workbench/{action}", get(handle_workbench_get).post(handle_workbench_post))
        // Core POST routes
        .route("/api/model-icons", post(handle_post_model_icons))
        .route("/api/shutdown", post(handle_shutdown))
        .route("/api/trust", post(handle_trust))
        .route("/api/sessions", post(handle_create_session))
        .route("/api/projects", post(handle_projects))
        .route("/api/settings", post(handle_post_settings))
        .route("/api/login", post(handle_login))
        .route("/api/provider", post(handle_provider))
        .route("/api/logout", post(handle_logout))
        .route("/api/mcp", post(handle_mcp))
        // Session POST routes
        .route("/api/sessions/{sid}/message", post(handle_session_message))
        .route("/api/sessions/{sid}/shell", post(handle_session_shell))
        .route("/api/sessions/{sid}/interrupt", post(handle_session_interrupt))
        .route("/api/sessions/{sid}/undo", post(handle_session_undo))
        .route("/api/sessions/{sid}/flag", post(handle_session_flag))
        .route("/api/sessions/{sid}/branch", post(handle_session_branch))
        .route("/api/sessions/{sid}/delete", post(handle_session_delete))
        .route("/api/sessions/{sid}/config", post(handle_session_config))
        .route("/api/sessions/{sid}/title", post(handle_session_title))
        .route("/api/sessions/{sid}/unqueue", post(handle_session_unqueue))
        .route("/api/sessions/{sid}/suggestion", post(handle_session_suggestion))
        .route("/api/sessions/{sid}/file-action", post(handle_file_action))
        // Desktop Tauri v2 same-origin bridge routes
        .route("/api/desktop/events", get(handle_desktop_events))
        .route("/api/desktop/{action}", post(handle_desktop_post))
        // Static assets fallback (`/<filename>`)
        .route("/{asset}", get(handle_static_asset))
        .layer(DefaultBodyLimit::max(64_000_000))
        .with_state(state)
}

async fn handle_index(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.security.is_own_host(&headers) {
        return bad_host_response();
    }
    if let Some(given_tok) = q.get("token") {
        if !st.security.token_matches(given_tok) {
            let mut resp = (
                StatusCode::FORBIDDEN,
                "This link is not valid for the running server.\n",
            )
                .into_response();
            apply_security_headers(resp.headers_mut(), false);
            return resp;
        }
    }
    let user_cfg = UserConfig::load();
    let html = render_index_html(user_cfg.web_theme.as_deref());
    let mut resp = (
        StatusCode::OK,
        [("Content-Type", "text/html; charset=utf-8")],
        html,
    )
        .into_response();
    apply_security_headers(resp.headers_mut(), true);
    resp
}

async fn handle_static_asset(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(asset): AxumPath<String>,
) -> Response {
    if !st.security.is_own_host(&headers) {
        return bad_host_response();
    }
    let Some(found) = lookup_static_asset(&asset) else {
        return (StatusCode::NOT_FOUND, "Not found\n").into_response();
    };
    let mut resp = Response::new(Body::from(found.bytes));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut()
        .insert("Content-Type", HeaderValue::from_static(found.content_type));
    apply_security_headers(resp.headers_mut(), true);
    resp
}

async fn handle_model_icon_svg(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(slug_file): AxumPath<String>,
) -> Response {
    if !st.security.is_own_host(&headers) {
        return bad_host_response();
    }
    let slug = slug_file.strip_suffix(".svg").unwrap_or(&slug_file);
    if let Some(svg) = lookup_model_svg(slug) {
        let mut resp = (
            StatusCode::OK,
            [("Content-Type", "image/svg+xml")],
            svg,
        )
            .into_response();
        apply_security_headers(resp.headers_mut(), false);
        resp.headers_mut().insert(
            "Cache-Control",
            HeaderValue::from_static("private, max-age=604800"),
        );
        resp
    } else {
        (StatusCode::NOT_FOUND, "").into_response()
    }
}

async fn handle_post_model_icons(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    let mut icons = Map::new();
    if let Some(arr) = body.get("models").and_then(|m| m.as_array()) {
        for m in arr {
            if let Some(ms) = m.as_str() {
                let slug = lookup_model_icon_slug(ms).unwrap_or_default();
                icons.insert(ms.to_string(), Value::String(slug));
            }
        }
    }
    json_ok(json!({ "icons": icons }))
}

async fn handle_ticket(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if let Err(resp) = st.security.verify_get_api(&headers, "/api/ticket", None) {
        return resp;
    }
    let scope = q.get("scope").map(|s| s.as_str()).unwrap_or("");
    let held = q.get("held").map(|s| s.as_str());
    match st.security.mint_or_renew_ticket(scope, held) {
        Some(ticket) => json_ok(json!({
            "ticket": ticket,
            "expires_in": TICKET_TTL.as_secs_f64(),
        })),
        None => api_error(StatusCode::BAD_REQUEST, "bad_scope", "Invalid ticket scope"),
    }
}

async fn handle_bootstrap_js(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if let Err(resp) = st.security.verify_get_api(
        &headers,
        "/api/workbench/bootstrap.js",
        q.get("ticket").map(|s| s.as_str()),
    ) {
        return resp;
    }
    let js = st.workbench_state.bootstrap_js();
    let mut resp = (
        StatusCode::OK,
        [("Content-Type", "text/javascript; charset=utf-8")],
        js,
    )
        .into_response();
    apply_security_headers(resp.headers_mut(), false);
    resp
}

async fn handle_ping(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Err(resp) = st.security.verify_get_api(&headers, "/api/ping", None) {
        return resp;
    }
    json_ok(json!({
        "build": st.build_id,
        "version": VERSION,
        "busy": st.hub.any_busy(),
        "pid": std::process::id(),
    }))
}

async fn handle_state(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if let Err(resp) = st.security.verify_get_api(&headers, "/api/state", None) {
        return resp;
    }

    let user_cfg = UserConfig::load();
    let no_proj = q.get("no_project").map(|v| v == "1" || v == "true").unwrap_or(false);
    let resolved_cwd: Option<PathBuf> = if no_proj {
        None
    } else if let Some(c) = q.get("cwd").filter(|s| !s.trim().is_empty()) {
        let p = PathBuf::from(c);
        Some(fs::canonicalize(&p).unwrap_or(p))
    } else {
        Some(st.launch_cwd.clone())
    };

    let all_sessions = list_all_sessions();
    let mut pinned = Vec::new();
    let mut no_project_rows = Vec::new();
    let mut no_project_archived = 0usize;
    let mut by_project: BTreeMap<String, (Vec<Value>, usize)> = BTreeMap::new();

    // Seed trusted/configured projects so empty projects still appear in sidebar
    for p in user_cfg.projects.keys() {
        by_project.entry(p.clone()).or_insert_with(|| (Vec::new(), 0));
    }

    for s in &all_sessions {
        let busy = st.hub.is_busy(&s.id);
        let row = session_to_row(s, busy);
        if s.record.pinned && !s.record.archived {
            pinned.push(row.clone());
        }
        match &s.record.project {
            None => {
                if s.record.archived {
                    no_project_archived += 1;
                } else {
                    no_project_rows.push(row);
                }
            }
            Some(proj_path) => {
                let entry = by_project
                    .entry(proj_path.clone())
                    .or_insert_with(|| (Vec::new(), 0));
                if s.record.archived {
                    entry.1 += 1;
                } else {
                    entry.0.push(row);
                }
            }
        }
    }

    let mut project_groups = Vec::new();
    let mut current_sessions = Vec::new();
    let active_proj_path = resolved_cwd
        .as_ref()
        .map(|c| find_git_root(c).unwrap_or_else(|| c.clone()));

    for (path_str, (rows, arch_cnt)) in &by_project {
        let p = Path::new(path_str);
        let name = p
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| path_str.clone());
        if active_proj_path
            .as_ref()
            .map(|ap| ap == p)
            .unwrap_or(false)
        {
            current_sessions = rows.clone();
        }
        project_groups.push(json!({
            "path": path_str,
            "name": name,
            "missing": !p.exists(),
            "sessions": rows,
            "count": rows.len(),
            "archived": arch_cnt,
        }));
    }
    if no_proj {
        current_sessions = no_project_rows.clone();
    }

    let provider = user_cfg
        .provider
        .clone()
        .unwrap_or_else(|| "openai-responses".into());
    let model = user_cfg
        .model
        .clone()
        .unwrap_or_else(|| default_model_for_provider(&provider).into());
    let api_base = user_cfg
        .api_base
        .clone()
        .unwrap_or_else(|| default_api_base_for_provider(&provider).into());
    let effort = user_cfg
        .reasoning_effort
        .clone()
        .unwrap_or_else(|| "high".into());
    let md = lookup_model_metadata(&model);

    let creds = list_credential_statuses();
    let ready = creds.iter().any(|c| c.present);

    let dummy_cfg = freehand_core::config::SessionConfig {
        provider: provider.clone(),
        model: model.clone(),
        api_base: api_base.clone(),
        api_key_env: user_cfg.api_key_env.clone(),
        ..Default::default()
    };
    let (service_name, _) = describe_service_and_account(&dummy_cfg, &AuthStore::load());

    let mut scope_hasher = Sha256::new();
    scope_hasher.update(format!("{provider}:{api_base}").as_bytes());
    let models_scope = hex::encode(scope_hasher.finalize())[..16].to_string();

    let trust = resolved_cwd
        .as_ref()
        .and_then(|c| user_cfg.is_project_trusted(c));
    let is_git = resolved_cwd
        .as_ref()
        .and_then(|c| find_git_root(c))
        .is_some();

    json_ok(json!({
        "version": VERSION,
        "message_modes": ["steer", "queue"],
        "cwd": resolved_cwd.as_ref().map(|p| p.to_string_lossy().to_string()),
        "no_project": {
            "path": null,
            "name": "No project",
            "missing": false,
            "sessions": no_project_rows,
            "count": no_project_rows.len(),
            "archived": no_project_archived,
        },
        "home": freehand_home().to_string_lossy(),
        "sessions": current_sessions,
        "image_input_max": 10,
        "image_max_bytes": 4_000_000,
        "model": model,
        "reasoning_effort": effort,
        "models_scope": models_scope,
        "service": service_name,
        "connection": "current",
        "connection_names": {},
        "projects": project_groups,
        "projects_total": project_groups.len(),
        "pinned": pinned,
        "trust": trust,
        "project": active_proj_path.map(|p| p.to_string_lossy().to_string()),
        "efforts": md.efforts,
        "default_efforts": ["low", "medium", "high"],
        "theme": user_cfg.web_theme.unwrap_or_else(|| "dark".into()),
        "show_thinking": user_cfg.show_thinking.unwrap_or_else(|| "titles".into()),
        "ready": ready,
        "git": is_git,
    }))
}

async fn handle_models(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Err(resp) = st.security.verify_get_api(&headers, "/api/models", None) {
        return resp;
    }
    let user_cfg = UserConfig::load();
    let provider = user_cfg
        .provider
        .unwrap_or_else(|| "openai-responses".into());
    let current = user_cfg
        .model
        .unwrap_or_else(|| default_model_for_provider(&provider).into());
    let models = curated_models_for_provider(&provider, &current);
    let mut efforts = Map::new();
    for m in &models {
        efforts.insert(m.clone(), json!(lookup_model_metadata(m).efforts));
    }
    json_ok(json!({
        "models": models,
        "current": current,
        "models_scope": provider,
        "efforts": efforts,
    }))
}

async fn handle_sidebar(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if let Err(resp) = st.security.verify_get_api(&headers, "/api/sidebar", None) {
        return resp;
    }
    let query = q.get("q").map(|s| s.to_lowercase()).unwrap_or_default();
    let rows: Vec<Value> = list_all_sessions()
        .into_iter()
        .filter(|s| {
            !s.record.archived
                && (query.is_empty()
                    || s.record.title.to_lowercase().contains(&query)
                    || s.id.to_lowercase().contains(&query))
        })
        .map(|s| {
            let busy = st.hub.is_busy(&s.id);
            session_to_row(&s, busy)
        })
        .collect();
    let count = rows.len();
    json_ok(json!({
        "rows": rows,
        "total": count,
        "matches": count,
    }))
}

async fn handle_archived(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if let Err(resp) = st.security.verify_get_api(&headers, "/api/archived", None) {
        return resp;
    }
    let no_proj = q.get("no_project").map(|v| v == "1").unwrap_or(false);
    let target_path = q.get("path").cloned();
    let hits: Vec<Value> = list_all_sessions()
        .into_iter()
        .filter(|s| {
            s.record.archived
                && if no_proj {
                    s.record.project.is_none()
                } else if let Some(ref tp) = target_path {
                    s.record.project.as_deref() == Some(tp.as_str())
                } else {
                    true
                }
        })
        .map(|s| session_to_row(&s, false))
        .collect();
    json_ok(json!({ "hits": hits }))
}

async fn handle_commands(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if let Err(resp) = st.security.verify_get_api(&headers, "/api/commands", None) {
        return resp;
    }
    let cwd = q
        .get("cwd")
        .map(PathBuf::from)
        .unwrap_or_else(|| st.launch_cwd.clone());
    let mut cmds = vec![
        json!({"name": "undo", "description": "Revert file changes from the last turn", "kind": "builtin"}),
        json!({"name": "new", "description": "Start a new conversation", "kind": "builtin"}),
        json!({"name": "model", "description": "Switch active model", "kind": "builtin"}),
        json!({"name": "effort", "description": "Change reasoning effort", "kind": "builtin"}),
        json!({"name": "fork", "description": "Branch this conversation", "kind": "builtin"}),
        json!({"name": "status", "description": "Show session status and credentials", "kind": "builtin"}),
    ];
    for sk in discover_skills(&cwd, true) {
        cmds.push(json!({
            "name": sk.name,
            "description": sk.description,
            "kind": "skill",
        }));
    }
    json_ok(json!({ "commands": cmds }))
}

async fn handle_get_settings(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if let Err(resp) = st.security.verify_get_api(&headers, "/api/settings", None) {
        return resp;
    }
    let cwd = q
        .get("cwd")
        .map(PathBuf::from)
        .unwrap_or_else(|| st.launch_cwd.clone());
    json_ok(build_settings_json(&cwd))
}

fn build_settings_json(cwd: &Path) -> Value {
    let user_cfg = UserConfig::load();
    let provider = user_cfg
        .provider
        .clone()
        .unwrap_or_else(|| "openai-responses".into());
    let model = user_cfg
        .model
        .clone()
        .unwrap_or_else(|| default_model_for_provider(&provider).into());
    let creds = list_credential_statuses();
    let skills: Vec<Value> = discover_skills(cwd, true)
        .into_iter()
        .map(|s| {
            json!({
                "name": s.name,
                "description": s.description,
                "path": s.path.to_string_lossy(),
                "model_invocation": s.model_invocation,
            })
        })
        .collect();
    let mcp: Vec<Value> = user_cfg
        .mcp_servers
        .iter()
        .map(|(name, v)| {
            let url = v.get("url").and_then(|u| u.as_str());
            json!({
                "name": name,
                "target": url.unwrap_or("command"),
                "kind": if url.is_some() { "url" } else { "command" },
            })
        })
        .collect();
    let home = freehand_home();
    let instructions = fs::read_to_string(home.join("AGENTS.md")).ok();

    json!({
        "credentials": creds,
        "signin": {
            "url": null,
            "error": null,
            "done": null,
            "code": null,
            "service": null,
        },
        "provider": provider,
        "model": model,
        "current": model,
        "gateway": false,
        "api_base": user_cfg.api_base,
        "connection_name": null,
        "connection_credential": {
            "source": "auto",
            "variable": user_cfg.api_key_env.clone().unwrap_or_default(),
            "ready": creds.iter().any(|c| c.present),
            "saved": true,
        },
        "values": {
            "show_thinking": user_cfg.show_thinking.unwrap_or_else(|| "titles".into()),
            "web_theme": user_cfg.web_theme.unwrap_or_else(|| "dark".into()),
            "notify": user_cfg.notify.unwrap_or(true),
            "progress_updates": user_cfg.progress_updates.unwrap_or(true),
            "next_question": user_cfg.next_question.unwrap_or(false),
        },
        "mcp": mcp,
        "skills": skills,
        "instructions": instructions,
        "home": home.to_string_lossy(),
        "version": VERSION,
        "paths": {
            "config": UserConfig::path().to_string_lossy(),
            "sessions": freehand_core::session::sessions_root().to_string_lossy(),
        }
    })
}

async fn handle_search(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if let Err(resp) = st.security.verify_get_api(&headers, "/api/search", None) {
        return resp;
    }
    let term = q.get("q").map(|s| s.to_lowercase()).unwrap_or_default();
    let mut hits = Vec::new();
    if !term.is_empty() {
        for s in list_all_sessions() {
            if s.record.title.to_lowercase().contains(&term) {
                let mut r = session_to_row(&s, st.hub.is_busy(&s.id));
                r["line"] = json!(s.record.title);
                hits.push(r);
            }
        }
    }
    json_ok(json!({ "hits": hits, "projects": [] }))
}

async fn handle_files(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if let Err(resp) = st.security.verify_get_api(&headers, "/api/files", None) {
        return resp;
    }
    let cwd = q
        .get("cwd")
        .map(PathBuf::from)
        .unwrap_or_else(|| st.launch_cwd.clone());
    let query = q.get("q").map(|s| s.as_str()).unwrap_or("");
    let files = search_project_files(&cwd, query);
    json_ok(json!({ "files": files }))
}

async fn handle_get_session(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
) -> Response {
    let path_str = format!("/api/sessions/{sid}");
    if let Err(resp) = st.security.verify_get_api(&headers, &path_str, None) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };
    let (history, seq, state_val) = {
        let g = ctrl.inner.lock().unwrap();
        let h = g.session.read_journal_history();
        (h, g.seq, crate::controller::build_controller_state(&g))
    };
    let scope = format!("/api/sessions/{}/", ctrl.id);
    let ticket = st
        .security
        .mint_or_renew_ticket(&scope, None)
        .unwrap_or_default();

    json_ok(json!({
        "state": state_val,
        "history": history,
        "previews": [],
        "older": null,
        "said": "",
        "seq": seq,
        "asset_ticket": ticket,
        "asset_ticket_expires_in": TICKET_TTL.as_secs_f64(),
    }))
}

async fn handle_session_events(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let req_path = format!("/api/sessions/{sid}/events");
    if let Err(resp) = st.security.verify_get_api(
        &headers,
        &req_path,
        q.get("ticket").map(|s| s.as_str()),
    ) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };

    let after_seq: Option<u64> = headers
        .get("last-event-id")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .or_else(|| q.get("after").and_then(|s| s.parse::<u64>().ok()));

    let mut rx = ctrl.broadcast_tx.subscribe();
    let (initial_frames, min_live_seq) = build_sse_handshake(&ctrl, after_seq);

    let stream = async_stream::stream! {
        for frame in initial_frames {
            yield Ok::<_, std::convert::Infallible>(frame);
        }
        let mut ping = tokio::time::interval(Duration::from_secs(15));
        ping.tick().await;
        loop {
            tokio::select! {
                msg = rx.recv() => {
                    match msg {
                        Ok(ev) => {
                            if ev.seq > min_live_seq {
                                let line = serde_json::to_string(&ev.payload).unwrap_or_else(|_| "{}".into());
                                yield Ok(format!("id: {}\ndata: {}\n\n", ev.seq, line));
                            }
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                    }
                }
                _ = ping.tick() => {
                    yield Ok(": ping\n\n".to_string());
                }
            }
        }
    };

    let mut resp = Response::new(Body::from_stream(stream));
    *resp.status_mut() = StatusCode::OK;
    apply_security_headers(resp.headers_mut(), false);
    resp.headers_mut().insert(
        "Content-Type",
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    resp.headers_mut()
        .insert("Connection", HeaderValue::from_static("close"));
    resp
}

fn build_sse_handshake(
    ctrl: &Arc<SessionController>,
    after: Option<u64>,
) -> (Vec<String>, u64) {
    let g = ctrl.inner.lock().unwrap();
    let current_seq = g.seq;
    let st = crate::controller::build_controller_state(&g);
    let mut frames = Vec::new();

    match after {
        None => {
            let hello = json!({
                "type": "hello",
                "resumed": false,
                "seq": current_seq,
                "state": st,
            });
            frames.push(format!("id: {current_seq}\ndata: {hello}\n\n"));
            (frames, current_seq)
        }
        Some(a) => {
            let oldest_in_ring = g.ring.front().map(|e| e.seq).unwrap_or(current_seq + 1);
            if a == current_seq || (a + 1 >= oldest_in_ring && a < current_seq) {
                let hello = json!({
                    "type": "hello",
                    "resumed": true,
                    "seq": current_seq,
                    "state": st,
                });
                frames.push(format!("id: {current_seq}\ndata: {hello}\n\n"));
                for buffered in g.ring.iter().filter(|e| e.seq > a) {
                    let s = serde_json::to_string(&buffered.payload).unwrap_or_default();
                    frames.push(format!("id: {}\ndata: {}\n\n", buffered.seq, s));
                }
                (frames, current_seq)
            } else {
                let history = g.session.read_journal_history();
                let hello = json!({
                    "type": "hello",
                    "resumed": false,
                    "seq": current_seq,
                    "state": st,
                    "snapshot": {
                        "history": history,
                        "previews": [],
                        "older": null,
                        "said": "",
                        "seq": current_seq,
                    }
                });
                frames.push(format!("id: {current_seq}\ndata: {hello}\n\n"));
                (frames, current_seq)
            }
        }
    }
}

async fn handle_session_changes(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let req_path = format!("/api/sessions/{sid}/changes");
    if let Err(resp) = st.security.verify_get_api(&headers, &req_path, None) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };
    let snaps = {
        let g = ctrl.inner.lock().unwrap();
        SnapshotManager::new(
            &PathBuf::from(&g.session.config.workdir),
            &g.session.dir,
            &g.session.id,
        )
    };
    let report = snaps
        .diff_commits(
            q.get("commit").map(|s| s.as_str()),
            q.get("to").map(|s| s.as_str()),
        )
        .unwrap_or_default();
    json_ok(serde_json::to_value(report).unwrap_or_else(|_| json!({ "files": [], "patch": "" })))
}

async fn handle_session_context(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
) -> Response {
    let req_path = format!("/api/sessions/{sid}/context");
    if let Err(resp) = st.security.verify_get_api(&headers, &req_path, None) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };
    let (dir, window, used) = {
        let g = ctrl.inner.lock().unwrap();
        (
            g.session.dir.clone(),
            g.session.config.context_window,
            g.session.meta.last_context_tokens,
        )
    };
    let tm = TranscriptManager::load_or_init(&dir);
    let (items, est) = match &tm {
        Ok(m) => (m.summarize_context(), m.estimated_tokens()),
        Err(_) => (Vec::new(), 0),
    };
    let tokens = if used > 0 { used } else { est };
    json_ok(json!({
        "items": items,
        "tokens": tokens,
        "window": window,
        "path": TranscriptManager::transcript_path(&dir).to_string_lossy(),
    }))
}

async fn handle_session_models(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
) -> Response {
    let req_path = format!("/api/sessions/{sid}/models");
    if let Err(resp) = st.security.verify_get_api(&headers, &req_path, None) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };
    let (provider, current) = {
        let g = ctrl.inner.lock().unwrap();
        (
            g.session.config.provider.clone(),
            g.session.config.model.clone(),
        )
    };
    let models = curated_models_for_provider(&provider, &current);
    let mut efforts = Map::new();
    for m in &models {
        efforts.insert(m.clone(), json!(lookup_model_metadata(m).efforts));
    }
    json_ok(json!({
        "models": models,
        "current": current,
        "models_scope": provider,
        "efforts": efforts,
    }))
}

async fn handle_session_export(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
) -> Response {
    let req_path = format!("/api/sessions/{sid}/export");
    if let Err(resp) = st.security.verify_get_api(&headers, &req_path, None) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };
    let (title, history) = {
        let g = ctrl.inner.lock().unwrap();
        (
            g.session.record.title.clone(),
            g.session.read_journal_history(),
        )
    };
    let mut md = format!("# {}\n\n", if title.is_empty() { &sid } else { &title });
    for ev in history {
        match ev.get("type").and_then(|t| t.as_str()).unwrap_or("") {
            "user" => {
                md.push_str("## User\n\n");
                md.push_str(ev.get("text").and_then(|t| t.as_str()).unwrap_or(""));
                md.push_str("\n\n");
            }
            "assistant" => {
                md.push_str("## Freehand\n\n");
                md.push_str(ev.get("text").and_then(|t| t.as_str()).unwrap_or(""));
                md.push_str("\n\n");
            }
            "tool" => {
                let cmd = ev
                    .get("args")
                    .and_then(|a| a.get("command"))
                    .and_then(|c| c.as_str())
                    .unwrap_or("");
                md.push_str(&format!("```bash\n$ {cmd}\n```\n\n"));
            }
            _ => {}
        }
    }
    let mut resp = (
        StatusCode::OK,
        [("Content-Type", "text/markdown; charset=utf-8")],
        md,
    )
        .into_response();
    apply_security_headers(resp.headers_mut(), false);
    resp
}

async fn handle_file_info(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let req_path = format!("/api/sessions/{sid}/file-info");
    if let Err(resp) = st.security.verify_get_api(&headers, &req_path, None) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };
    let Some(raw_p) = q.get("path") else {
        return api_error(StatusCode::BAD_REQUEST, "missing_path", "Missing path");
    };
    let resolved = resolve_session_file(&ctrl, raw_p);
    json_ok(linked_file_info(&resolved))
}

async fn handle_file_preview(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let req_path = format!("/api/sessions/{sid}/file-preview");
    if let Err(resp) = st.security.verify_get_api(&headers, &req_path, None) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };
    let Some(raw_p) = q.get("path") else {
        return api_error(StatusCode::BAD_REQUEST, "missing_path", "Missing path");
    };
    let resolved = resolve_session_file(&ctrl, raw_p);
    if !resolved.is_file() {
        return api_error(StatusCode::NOT_FOUND, "not_found", "File not found");
    }
    let size = fs::metadata(&resolved).map(|m| m.len()).unwrap_or(0);
    let ext = resolved
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    let mut info = linked_file_info(&resolved);
    info["size"] = json!(size);

    if matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "gif" | "webp" | "svg") {
        info["kind"] = json!("image");
        return json_ok(info);
    }
    if ext == "pdf" {
        info["kind"] = json!("pdf");
        return json_ok(info);
    }
    let raw = fs::read(&resolved).unwrap_or_default();
    let cut = raw.len() > 256_000;
    let slice = if cut { &raw[..256_000] } else { &raw[..] };
    info["kind"] = json!("text");
    info["text"] = json!(String::from_utf8_lossy(slice));
    info["cut"] = json!(cut);
    json_ok(info)
}

async fn handle_raw_file(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let req_path = format!("/api/sessions/{sid}/file");
    if let Err(resp) = st.security.verify_get_api(
        &headers,
        &req_path,
        q.get("ticket").map(|s| s.as_str()),
    ) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return (StatusCode::NOT_FOUND, "Not found").into_response();
    };
    let Some(raw_p) = q.get("path") else {
        return (StatusCode::BAD_REQUEST, "Missing path").into_response();
    };
    let resolved = resolve_session_file(&ctrl, raw_p);
    let Ok(bytes) = fs::read(&resolved) else {
        return (StatusCode::NOT_FOUND, "Not found").into_response();
    };
    let mime = match resolved
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase()
        .as_str()
    {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "svg" => "image/svg+xml",
        _ => "application/octet-stream",
    };
    let mut resp = Response::new(Body::from(bytes));
    resp.headers_mut()
        .insert("Content-Type", HeaderValue::from_static(mime));
    apply_security_headers(resp.headers_mut(), false);
    resp
}

async fn handle_pdf_file(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let req_path = format!("/api/sessions/{sid}/pdf");
    if let Err(resp) = st.security.verify_get_api(
        &headers,
        &req_path,
        q.get("ticket").map(|s| s.as_str()),
    ) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return (StatusCode::NOT_FOUND, "Not found").into_response();
    };
    let Some(raw_p) = q.get("path") else {
        return (StatusCode::BAD_REQUEST, "Missing path").into_response();
    };
    let resolved = resolve_session_file(&ctrl, raw_p);
    let Ok(bytes) = fs::read(&resolved) else {
        return (StatusCode::NOT_FOUND, "Not found").into_response();
    };
    let mut resp = Response::new(Body::from(bytes));
    resp.headers_mut()
        .insert("Content-Type", HeaderValue::from_static("application/pdf"));
    resp.headers_mut()
        .insert("Content-Disposition", HeaderValue::from_static("inline"));
    apply_security_headers(resp.headers_mut(), false);
    resp
}

async fn handle_download_file(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let req_path = format!("/api/sessions/{sid}/download");
    if let Err(resp) = st.security.verify_get_api(&headers, &req_path, None) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return (StatusCode::NOT_FOUND, "Not found").into_response();
    };
    let Some(raw_p) = q.get("path") else {
        return (StatusCode::BAD_REQUEST, "Missing path").into_response();
    };
    let resolved = resolve_session_file(&ctrl, raw_p);
    let Ok(bytes) = fs::read(&resolved) else {
        return (StatusCode::NOT_FOUND, "Not found").into_response();
    };
    let mut resp = Response::new(Body::from(bytes));
    resp.headers_mut().insert(
        "Content-Type",
        HeaderValue::from_static("application/octet-stream"),
    );
    apply_security_headers(resp.headers_mut(), false);
    resp
}

async fn handle_workbench_get(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    uri: Uri,
    AxumPath(action): AxumPath<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if let Err(resp) = st.security.verify_get_api(&headers, uri.path(), None) {
        return resp;
    }

    match action.as_str() {
        "state" => json_ok(st.workbench_state.snapshot_json()),
        "health" => json_ok(json!({
            "version": VERSION,
            "pid": std::process::id(),
            "started": st.started_at,
            "busy": st.hub.any_busy(),
            "build": st.build_id,
            "home": freehand_home().to_string_lossy(),
            "git": true,
            "disk_free": 50_000_000_000_u64,
            "ui_bytes": st.workbench_state.byte_size(),
            "terminals": st.terminals.count(),
            "config_ok": true,
            "config_error": null,
        })),
        "connections" => {
            let presets: Vec<Value> = SERVICES
                .iter()
                .map(|s| {
                    json!({
                        "id": s.id,
                        "name": s.name,
                        "config": {
                            "provider": s.provider,
                            "api_base": s.api_base,
                            "api_key_env": s.api_key_env,
                        }
                    })
                })
                .collect();
            json_ok(json!({
                "active": "default",
                "items": [],
                "presets": presets,
            }))
        }
        "trash" => {
            let mut items = Vec::new();
            if let Ok(rd) = fs::read_dir(freehand_home().join("trash")) {
                for e in rd.flatten() {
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
            json_ok(json!({ "items": items }))
        }
        "workspaces" => json_ok(json!({ "items": [], "free": 50_000_000_000_u64 })),
        "usage" | "tasks" => {
            let items: Vec<Value> = list_all_sessions()
                .into_iter()
                .map(|s| {
                    let busy = st.hub.is_busy(&s.id);
                    let mut row = session_to_row(&s, busy);
                    row["cost"] = json!(s.meta.cost_usd);
                    row["cost_known"] = json!(s.meta.cost_known);
                    row["model"] = json!(s.config.model);
                    row["service"] = json!(s.config.provider);
                    row["plan"] = json!(false);
                    row["input"] = json!(s.meta.input_tokens);
                    row["output"] = json!(s.meta.output_tokens);
                    row["status"] = json!(if busy { "running" } else { "idle" });
                    row["seen"] = json!(s.updated_ts());
                    row["summary"] = json!(s.record.title);
                    row
                })
                .collect();
            json_ok(json!({ "items": items, "note": "" }))
        }
        "limits" => json_ok(json!({ "items": [] })),
        "model-metadata" => {
            let m = q.get("model").map(|s| s.as_str()).unwrap_or("");
            let md = lookup_model_metadata(m);
            json_ok(json!({
                "model": m,
                "metadata": {
                    "context_window": md.context_window,
                    "max_output_tokens": md.max_output_tokens,
                    "efforts": md.efforts,
                }
            }))
        }
        "advanced" => json_ok(json!({
            "values": {},
            "defaults": {
                "models": {
                    "openai-responses": "gpt-6.1-sol",
                    "anthropic": "claude-opus-5-5",
                },
                "reasoning_effort": "high",
            },
            "providers": ["openai-responses", "openai-chat", "anthropic", "copilot"],
        })),
        "skills" => {
            let items: Vec<Value> = discover_skills(&st.launch_cwd, false)
                .into_iter()
                .map(|sk| {
                    let text = fs::read_to_string(&sk.path).unwrap_or_default();
                    json!({
                        "name": sk.name,
                        "text": text,
                        "path": sk.path.to_string_lossy(),
                    })
                })
                .collect();
            json_ok(json!({ "items": items }))
        }
        "scripts" => json_ok(json!({ "items": [], "project": null })),
        "files" => {
            let Some(sid) = q.get("session") else {
                return api_error(StatusCode::BAD_REQUEST, "missing_session", "Missing session");
            };
            let Ok(ctrl) = st.hub.get_or_load(sid) else {
                return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
            };
            let base = {
                let g = ctrl.inner.lock().unwrap();
                if q.get("root").map(|s| s.as_str()) == Some("session") {
                    g.session.dir.clone()
                } else {
                    PathBuf::from(&g.session.config.workdir)
                }
            };
            let sub = q.get("path").map(|s| s.as_str()).unwrap_or("");
            match list_directory_items(&base, sub) {
                Ok(v) => json_ok(v),
                Err(e) => api_error(StatusCode::BAD_REQUEST, "bad_path", e.to_string()),
            }
        }
        "git-summary" => {
            let dir = resolve_workbench_dir(&st, &q);
            json_ok(git_summary_json(&dir))
        }
        "git" => {
            let dir = resolve_workbench_dir(&st, &q);
            json_ok(git_detailed_json(&dir))
        }
        "git-diff" => {
            let dir = resolve_workbench_dir(&st, &q);
            let p = q.get("path").map(|s| s.as_str()).unwrap_or("");
            let staged = q.get("staged").map(|s| s == "1").unwrap_or(false);
            let untracked = q.get("untracked").map(|s| s == "1").unwrap_or(false);
            json_ok(git_diff_file_json(&dir, p, staged, untracked))
        }
        "git-commit" => json_ok(json!({ "patch": "", "cut": false })),
        "terminals" => {
            let sid = q.get("session").map(|s| s.as_str()).unwrap_or("");
            let only_id = q.get("id").map(|s| s.as_str());
            let after = q
                .get("after")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0);
            let items = st.terminals.list_for_session(sid, only_id, after);
            json_ok(json!({ "items": items }))
        }
        _ => api_error(StatusCode::NOT_FOUND, "not_found", "Unknown workbench endpoint"),
    }
}

async fn handle_workbench_post(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(action): AxumPath<String>,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }

    match action.as_str() {
        "state" => {
            if let Some(changes) = body.get("changes").and_then(|c| c.as_object()) {
                let client = body.get("client").and_then(|c| c.as_str());
                let seq = body.get("seq").and_then(|s| s.as_i64());
                st.workbench_state.apply_changes(changes, client, seq);
            }
            json_ok(json!({ "ok": true }))
        }
        "terminal" => {
            let sid = body.get("session").and_then(|s| s.as_str()).unwrap_or("");
            let act = body.get("action").and_then(|a| a.as_str()).unwrap_or("");
            match act {
                "start" => {
                    let cwd = st
                        .hub
                        .get_or_load(sid)
                        .map(|c| PathBuf::from(&c.inner.lock().unwrap().session.config.workdir))
                        .unwrap_or_else(|_| st.launch_cwd.clone());
                    let name = body.get("name").and_then(|v| v.as_str());
                    let cmd = body.get("command").and_then(|v| v.as_str());
                    match st.terminals.start(sid, &cwd, name, cmd).await {
                        Ok(snap) => json_ok(snap),
                        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "term_err", e.to_string()),
                    }
                }
                "input" => {
                    let tid = body.get("id").and_then(|v| v.as_str()).unwrap_or("");
                    let txt = body.get("text").and_then(|v| v.as_str()).unwrap_or("");
                    let _ = st.terminals.write_input(tid, txt).await;
                    json_ok(json!({ "ok": true }))
                }
                "close" => {
                    let tid = body.get("id").and_then(|v| v.as_str()).unwrap_or("");
                    st.terminals.close(tid).await;
                    json_ok(json!({ "ok": true }))
                }
                _ => json_ok(json!({ "ok": true })),
            }
        }
        "git" => {
            let sid = body.get("session").and_then(|s| s.as_str()).unwrap_or("");
            let cwd = st
                .hub
                .get_or_load(sid)
                .map(|c| PathBuf::from(&c.inner.lock().unwrap().session.config.workdir))
                .unwrap_or_else(|_| st.launch_cwd.clone());
            match execute_git_action(&cwd, &body) {
                Ok(v) => json_ok(v),
                Err(e) => api_error(StatusCode::CONFLICT, "refused", e.to_string()),
            }
        }
        "restore" => {
            if let Some(sid) = body.get("id").and_then(|v| v.as_str()) {
                let _ = restore_trashed_session(sid);
                return json_ok(json!({ "id": sid }));
            }
            api_error(StatusCode::BAD_REQUEST, "missing_id", "Missing id")
        }
        "purge" => {
            if let Some(sid) = body.get("id").and_then(|v| v.as_str()) {
                let _ = fs::remove_dir_all(freehand_home().join("trash").join(sid));
            }
            json_ok(json!({ "ok": true }))
        }
        "endpoint-key" => {
            if let Some(name) = body.get("name").and_then(|v| v.as_str()) {
                if let Some(key) = body.get("key").and_then(|v| v.as_str()) {
                    let _ = save_service_api_key(name, key);
                } else {
                    let _ = remove_service_credential(name);
                }
            }
            json_ok(json!({ "ok": true }))
        }
        "open-folder" => {
            if let Some(sid) = body.get("session").and_then(|v| v.as_str()) {
                if let Ok(ctrl) = st.hub.get_or_load(sid) {
                    let wd = ctrl.inner.lock().unwrap().session.config.workdir.clone();
                    let _ = open::that(wd);
                }
            }
            json_ok(json!({ "ok": true }))
        }
        _ => json_ok(json!({ "ok": true })),
    }
}

async fn handle_shutdown(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    if !st.background_mode && st.desktop.is_none() {
        return api_error(StatusCode::NOT_FOUND, "not_daemon", "Foreground server");
    }
    if st.hub.any_busy() {
        return api_error(StatusCode::CONFLICT, "busy", "A session is currently running");
    }
    if let Some(tx) = st.shutdown_tx.lock().unwrap().take() {
        let _ = tx.send(());
    }
    json_ok(json!({ "ok": true }))
}

async fn handle_trust(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    if let Some(cwd_str) = body.get("cwd").and_then(|v| v.as_str()) {
        let trusted = body.get("trusted").and_then(|v| v.as_bool()).unwrap_or(true);
        let mut cfg = UserConfig::load();
        let _ = cfg.set_project_trust(Path::new(cwd_str), trusted);
    }
    json_ok(json!({ "ok": true }))
}

async fn handle_create_session(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    let no_project = body
        .get("no_project")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
        || (body.get("project").map(|v| v.is_null()).unwrap_or(false));

    let cwd_opt = if no_project {
        None
    } else {
        Some(
            body.get("cwd")
                .and_then(|v| v.as_str())
                .map(PathBuf::from)
                .unwrap_or_else(|| st.launch_cwd.clone()),
        )
    };

    if let Some(ref c) = cwd_opt {
        let user_cfg = UserConfig::load();
        if user_cfg.is_project_trusted(c).is_none() {
            let proj = find_git_root(c).unwrap_or_else(|| c.clone());
            let mut resp = (
                StatusCode::CONFLICT,
                Json(json!({
                    "error": "Do you trust the files in this folder?",
                    "code": "needs_trust",
                    "project": proj.to_string_lossy(),
                })),
            )
                .into_response();
            apply_security_headers(resp.headers_mut(), false);
            return resp;
        }
    }

    match SessionHandle::create(CreateSessionOpts {
        cwd: cwd_opt,
        no_project,
        interactive: true,
        web: true,
        ..Default::default()
    }) {
        Ok(handle) => {
            let id = handle.id.clone();
            st.hub.insert(handle);
            json_ok(json!({ "id": id }))
        }
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "create_failed", e.to_string()),
    }
}

async fn handle_projects(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    let path_str = body.get("path").and_then(|v| v.as_str()).unwrap_or("");
    let remove = body.get("remove").and_then(|v| v.as_bool()).unwrap_or(false);
    let canon = fs::canonicalize(path_str).unwrap_or_else(|_| PathBuf::from(path_str));
    let key = canon.to_string_lossy().to_string();
    let mut cfg = UserConfig::load();
    if remove {
        cfg.projects.remove(&key);
    } else {
        cfg.projects.entry(key.clone()).or_insert(true);
    }
    let _ = cfg.save();
    json_ok(json!({ "path": key }))
}

async fn handle_post_settings(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    let mut cfg = UserConfig::load();
    if let Some(key) = body.get("key").and_then(|k| k.as_str()) {
        let val = body.get("value");
        match key {
            "web_theme" => cfg.web_theme = val.and_then(|v| v.as_str()).map(|s| s.to_string()),
            "show_thinking" => {
                cfg.show_thinking = val.and_then(|v| v.as_str()).map(|s| s.to_string())
            }
            "notify" => cfg.notify = val.and_then(|v| v.as_bool()),
            "progress_updates" => cfg.progress_updates = val.and_then(|v| v.as_bool()),
            "next_question" => cfg.next_question = val.and_then(|v| v.as_bool()),
            _ => {}
        }
        let _ = cfg.save();
    }
    json_ok(build_settings_json(&st.launch_cwd))
}

async fn handle_login(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    let svc = body.get("service").and_then(|s| s.as_str()).unwrap_or("openai");
    if let Some(key) = body.get("key").and_then(|k| k.as_str()) {
        if let Err(e) = save_service_api_key(svc, key) {
            return api_error(StatusCode::CONFLICT, "refused", e.to_string());
        }
        if body.get("default").and_then(|d| d.as_bool()).unwrap_or(true) {
            if let Some(preset) = find_service(svc) {
                let mut cfg = UserConfig::load();
                cfg.provider = Some(preset.provider.into());
                cfg.api_base = Some(preset.api_base.into());
                cfg.api_key_env = preset.api_key_env.map(|s| s.into());
                cfg.model = Some(preset.default_model.into());
                let _ = cfg.save();
            }
        }
        return json_ok(build_settings_json(&st.launch_cwd));
    }
    json_ok(json!({
        "signin": {
            "url": null,
            "code": null,
            "error": "For ChatGPT browser OAuth sign-in, run `freehand login` once in terminal or enter an API key below.",
            "done": false,
            "service": svc,
        }
    }))
}

async fn handle_provider(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    if let Some(svc_id) = body.get("service").and_then(|s| s.as_str()) {
        if let Some(preset) = find_service(svc_id) {
            let mut cfg = UserConfig::load();
            cfg.provider = Some(preset.provider.into());
            cfg.api_base = Some(preset.api_base.into());
            cfg.api_key_env = preset.api_key_env.map(|s| s.into());
            cfg.model = Some(preset.default_model.into());
            let _ = cfg.save();
        }
    }
    json_ok(build_settings_json(&st.launch_cwd))
}

async fn handle_logout(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    if let Some(svc) = body.get("service").and_then(|s| s.as_str()) {
        let _ = remove_service_credential(svc);
    }
    json_ok(build_settings_json(&st.launch_cwd))
}

async fn handle_mcp(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    if let Some(name) = body.get("name").and_then(|n| n.as_str()) {
        let mut cfg = UserConfig::load();
        if body.get("remove").and_then(|r| r.as_bool()).unwrap_or(false) {
            cfg.mcp_servers.remove(name);
        } else {
            cfg.mcp_servers.insert(name.to_string(), body.clone());
        }
        let _ = cfg.save();
    }
    json_ok(build_settings_json(&st.launch_cwd))
}

async fn handle_session_message(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };
    let text = body
        .get("text")
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .to_string();
    let mode = body
        .get("mode")
        .and_then(|m| m.as_str())
        .unwrap_or("queue")
        .to_string();
    let mut images = Vec::new();
    if let Some(arr) = body.get("images").and_then(|i| i.as_array()) {
        for img in arr {
            if let Some(b64) = img.get("data").and_then(|d| d.as_str()) {
                if b64.starts_with("data:") {
                    images.push(b64.to_string());
                } else {
                    images.push(format!("data:image/png;base64,{b64}"));
                }
            }
        }
    }
    let result = ctrl.send_or_queue(text, mode, images);
    json_ok(json!({ "result": result }))
}

async fn handle_session_shell(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };
    let cmd = body.get("command").and_then(|c| c.as_str()).unwrap_or("");
    let share = body.get("share").and_then(|s| s.as_bool()).unwrap_or(false);
    let res = ctrl.run_local_shell(cmd, share).await;
    json_ok(res)
}

async fn handle_session_interrupt(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    if let Ok(ctrl) = st.hub.get_or_load(&sid) {
        ctrl.interrupt();
    }
    json_ok(json!({ "ok": true }))
}

async fn handle_session_undo(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };
    let snaps = {
        let g = ctrl.inner.lock().unwrap();
        if g.busy {
            return api_error(StatusCode::CONFLICT, "refused", "Session is currently running");
        }
        SnapshotManager::new(
            &PathBuf::from(&g.session.config.workdir),
            &g.session.dir,
            &g.session.id,
        )
    };
    match snaps.undo(false) {
        Ok(outcome) => json_ok(json!({
            "label": outcome.label,
            "files": outcome.files,
            "state": ctrl.state_json(),
        })),
        Err(e) => api_error(StatusCode::CONFLICT, "refused", e.to_string()),
    }
}

async fn handle_session_flag(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };
    let name = body.get("name").and_then(|n| n.as_str()).unwrap_or("");
    let on = body.get("on").and_then(|b| b.as_bool()).unwrap_or(false);
    {
        let mut g = ctrl.inner.lock().unwrap();
        match name {
            "pinned" => g.session.record.pinned = on,
            "archived" => g.session.record.archived = on,
            _ => {}
        }
        let _ = g.session.save_record();
    }
    let state_val = ctrl.state_json();
    ctrl.emit(json!({ "type": "flags", "state": state_val }));
    json_ok(json!({ "state": state_val }))
}

async fn handle_session_branch(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };
    let forked = {
        let g = ctrl.inner.lock().unwrap();
        g.session.fork()
    };
    match forked {
        Ok(new_sess) => {
            let new_id = new_sess.id.clone();
            st.hub.insert(new_sess);
            json_ok(json!({ "id": new_id }))
        }
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "fork_failed", e.to_string()),
    }
}

async fn handle_session_delete(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    if let Ok(ctrl) = st.hub.get_or_load(&sid) {
        ctrl.interrupt();
        ctrl.emit(json!({ "type": "deleted" }));
    }
    st.hub.remove(&sid);
    let _ = trash_session(&sid);
    json_ok(json!({ "ok": true }))
}

async fn handle_session_config(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };
    if let Some(key) = body.get("key").and_then(|k| k.as_str()) {
        let mut g = ctrl.inner.lock().unwrap();
        match key {
            "model" => {
                if let Some(m) = body.get("value").and_then(|v| v.as_str()) {
                    g.session.config.model = m.to_string();
                    let md = lookup_model_metadata(m);
                    if let Some(cw) = md.context_window {
                        g.session.config.context_window = Some(cw);
                    }
                }
            }
            "reasoning_effort" => {
                if let Some(e) = body.get("value").and_then(|v| v.as_str()) {
                    g.session.config.reasoning_effort = e.to_string();
                }
            }
            "progress_updates" => {
                if let Some(b) = body.get("value").and_then(|v| v.as_bool()) {
                    g.session.config.progress_updates = b;
                }
            }
            "compaction" => {
                g.session.config.compaction = body.get("value").cloned();
            }
            _ => {}
        }
        let _ = g.session.save_config();
    }
    json_ok(json!({ "state": ctrl.state_json() }))
}

async fn handle_session_title(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };
    let title = body
        .get("title")
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    {
        let mut g = ctrl.inner.lock().unwrap();
        g.session.record.title = title.clone();
        let _ = g.session.save_record();
    }
    ctrl.emit(json!({ "type": "title", "title": title }));
    json_ok(json!({ "state": ctrl.state_json() }))
}

async fn handle_session_unqueue(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };
    let qid = body.get("queue_id").and_then(|v| v.as_str());
    let mut removed_text = String::new();
    let mut removed_id = None;
    {
        let mut g = ctrl.inner.lock().unwrap();
        if let Some(target_id) = qid {
            if let Some(pos) = g.queue.iter().position(|m| m.id == target_id) {
                let m = g.queue.remove(pos).unwrap();
                removed_text = m.text;
                removed_id = Some(m.id);
            }
        } else if let Some(m) = g.queue.pop_back() {
            removed_text = m.text;
            removed_id = Some(m.id);
        }
    }
    let state_val = ctrl.state_json();
    ctrl.emit(json!({
        "type": "unqueued",
        "text": removed_text,
        "queue_id": removed_id,
        "state": state_val,
    }));
    json_ok(json!({ "state": state_val }))
}

async fn handle_session_suggestion(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(_sid): AxumPath<String>,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    let turn = body.get("turn").and_then(|t| t.as_str()).unwrap_or("");
    json_ok(json!({
        "turn": turn,
        "status": "disabled",
        "text": "",
    }))
}

async fn handle_file_action(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };
    if let Some(raw_p) = body.get("path").and_then(|p| p.as_str()) {
        let resolved = resolve_session_file(&ctrl, raw_p);
        let action = body.get("action").and_then(|a| a.as_str()).unwrap_or("open");
        if action == "reveal" {
            let dir = resolved.parent().unwrap_or(&resolved);
            let _ = open::that(dir);
        } else {
            let _ = open::that(&resolved);
        }
    }
    json_ok(json!({ "ok": true }))
}

// Same-origin Tauri v2 Desktop Bridge endpoints (`/api/desktop/*`)
async fn handle_desktop_events(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.security.is_own_host(&headers) {
        return bad_host_response();
    }
    let tok_ok = st.security.has_valid_bearer(&headers)
        || q.get("token")
            .map(|t| st.security.token_matches(t))
            .unwrap_or(false);
    if !tok_ok {
        return api_error(StatusCode::FORBIDDEN, "forbidden", "Unauthorized");
    }
    let Some(ref bridge) = st.desktop else {
        return api_error(StatusCode::NOT_FOUND, "no_desktop", "Not running in desktop mode");
    };
    let mut rx = bridge.subscribe_commands();
    let stream = async_stream::stream! {
        let mut ping = tokio::time::interval(Duration::from_secs(15));
        ping.tick().await;
        loop {
            tokio::select! {
                msg = rx.recv() => {
                    match msg {
                        Ok(val) => {
                            let s = serde_json::to_string(&val).unwrap_or_else(|_| "{}".into());
                            yield Ok::<_, std::convert::Infallible>(format!("data: {s}\n\n"));
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                    }
                }
                _ = ping.tick() => {
                    yield Ok(": ping\n\n".to_string());
                }
            }
        }
    };
    let mut resp = Response::new(Body::from_stream(stream));
    apply_security_headers(resp.headers_mut(), false);
    resp.headers_mut().insert(
        "Content-Type",
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    resp
}

async fn handle_desktop_post(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(action): AxumPath<String>,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    let Some(ref bridge) = st.desktop else {
        return api_error(StatusCode::NOT_FOUND, "no_desktop", "Not running in desktop mode");
    };
    match action.as_str() {
        "pick-folder" => {
            let b = Arc::clone(bridge);
            let folder = tokio::task::spawn_blocking(move || b.pick_folder())
                .await
                .unwrap_or(None);
            json_ok(json!({ "folder": folder }))
        }
        "last-folder" => json_ok(json!({ "folder": bridge.last_folder() })),
        "remember-folder" => {
            let folder = body
                .get("folder")
                .and_then(|f| f.as_str())
                .map(|s| s.to_string());
            bridge.remember_folder(folder);
            json_ok(json!({ "ok": true }))
        }
        "save-as" => {
            let name = body
                .get("name")
                .and_then(|n| n.as_str())
                .unwrap_or("artifact")
                .to_string();
            let b = Arc::clone(bridge);
            let path = tokio::task::spawn_blocking(move || b.save_as(&name))
                .await
                .unwrap_or(None);
            json_ok(json!({ "path": path }))
        }
        "drag" => {
            bridge.start_dragging();
            json_ok(json!({ "ok": true }))
        }
        "attention" => {
            bridge.attention();
            json_ok(json!({ "ok": true }))
        }
        "focus" => {
            bridge.focus_window();
            json_ok(json!({ "ok": true }))
        }
        "notify" => {
            let title = body.get("title").and_then(|v| v.as_str()).unwrap_or("Freehand");
            let text = body.get("body").and_then(|v| v.as_str()).unwrap_or("");
            let sid = body.get("id").and_then(|v| v.as_str()).unwrap_or("");
            bridge.notify(title, text, sid);
            json_ok(json!({ "ok": true }))
        }
        "save-ui-state" => {
            bridge.save_ui_recovery(&body);
            json_ok(json!({ "ok": true }))
        }
        "ack-ui-state" => {
            bridge.ack_ui_recovery(&body);
            json_ok(json!({ "ok": true }))
        }
        "stat-file" => {
            let p = body.get("path").and_then(|v| v.as_str()).unwrap_or("");
            let pb = PathBuf::from(p);
            if pb.is_file() {
                let size = fs::metadata(&pb).map(|m| m.len()).unwrap_or(0);
                let name = pb
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_default();
                let data_b64 = if size <= 8_000_000 {
                    fs::read(&pb)
                        .ok()
                        .map(|b| base64::engine::general_purpose::STANDARD.encode(b))
                } else {
                    None
                };
                json_ok(json!({
                    "ok": true,
                    "name": name,
                    "size": size,
                    "data_b64": data_b64,
                }))
            } else {
                json_ok(json!({ "ok": false }))
            }
        }
        "check-updates" => json_ok(json!({
            "message": format!("Freehand Rust + Tauri v{} is up to date.", VERSION)
        })),
        _ => json_ok(json!({ "ok": true })),
    }
}

fn json_ok(val: Value) -> Response {
    let mut resp = (StatusCode::OK, Json(val)).into_response();
    apply_security_headers(resp.headers_mut(), false);
    resp
}

fn session_to_row(s: &SessionHandle, busy: bool) -> Value {
    let proj_name = match &s.record.project {
        Some(p) => Path::new(p)
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| p.clone()),
        None => "No project".into(),
    };
    let branch = s
        .record
        .cwd
        .as_ref()
        .map(|c| git_branch_for_dir(Path::new(c)))
        .unwrap_or_default();
    let updated = s.updated_ts();
    json!({
        "id": s.id,
        "title": if s.record.title.is_empty() { "New conversation" } else { &s.record.title },
        "updated": updated,
        "asked": updated,
        "project": proj_name,
        "branch": branch,
        "calls": s.meta.turn,
        "busy": busy,
        "pinned": s.record.pinned,
        "archived": s.record.archived,
    })
}

fn curated_models_for_provider(provider: &str, current: &str) -> Vec<String> {
    let mut list: Vec<String> = match provider {
        "anthropic" => vec![
            "claude-opus-5-5".into(),
            "claude-sonnet-5-5".into(),
            "claude-opus-4-5".into(),
            "claude-sonnet-4-5".into(),
            "claude-3-7-sonnet-latest".into(),
        ],
        "openai-responses" => vec![
            "gpt-6.1-sol".into(),
            "gpt-6-astra".into(),
            "gpt-5".into(),
            "o3".into(),
            "o4-mini".into(),
            "gpt-4.1".into(),
        ],
        _ => vec![
            current.to_string(),
            "gpt-4.1".into(),
            "deepseek-reasoner".into(),
            "gemini-2.5-pro".into(),
        ],
    };
    if !current.is_empty() && !list.iter().any(|m| m == current) {
        list.insert(0, current.to_string());
    }
    list
}

fn resolve_workbench_dir(st: &AppState, q: &HashMap<String, String>) -> PathBuf {
    if let Some(folder) = q.get("folder").filter(|s| !s.is_empty()) {
        return PathBuf::from(folder);
    }
    if let Some(sid) = q.get("session").filter(|s| !s.is_empty()) {
        if let Ok(ctrl) = st.hub.get_or_load(sid) {
            return PathBuf::from(&ctrl.inner.lock().unwrap().session.config.workdir);
        }
    }
    st.launch_cwd.clone()
}

fn resolve_session_file(ctrl: &SessionController, raw_path: &str) -> PathBuf {
    let p = PathBuf::from(raw_path);
    if p.is_absolute() {
        return p;
    }
    let wd = PathBuf::from(&ctrl.inner.lock().unwrap().session.config.workdir);
    wd.join(p)
}

fn linked_file_info(path: &Path) -> Value {
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| path.to_string_lossy().to_string());
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    let exists = path.is_file();
    let reveal_label = if cfg!(target_os = "macos") {
        "Show in Finder"
    } else {
        "Show in folder"
    };
    json!({
        "path": path.to_string_lossy(),
        "name": name,
        "can_open": exists,
        "can_browse": matches!(ext.as_str(), "html" | "htm"),
        "can_edit": exists,
        "can_preview": exists,
        "reveal_label": reveal_label,
    })
}
