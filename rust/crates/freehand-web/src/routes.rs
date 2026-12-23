use crate::assets::{lookup_static_asset, render_index_html};
use crate::controller::{
    build_rich_history, decode_base64_image_payload, describe_service_and_account, image_budget,
    paginate_session_history, picture_mime_from_filename, ControllerHub, SessionController,
    CHATGPT_PLAN, MAX_IMAGE_BYTES,
};
use crate::html_preview::{is_html_file, HtmlPreviewHub};
use crate::security::{
    api_error, apply_security_headers, bad_host_response, SecurityGate, TICKET_TTL,
};
use crate::workbench::{
    cleanup_workspace, compute_connection_credential, compute_models_scope, config_problem,
    connection_models, connections_overview, create_new_worktree, discover_models_for_config,
    disk_free_bytes, execute_git_action, get_advanced_settings, get_project_scripts,
    git_branch_for_dir, git_commit_patch_json, git_detailed_json, git_diff_file_json,
    git_summary_json, list_directory_items, list_user_skills, list_workspaces,
    load_trashed_sessions, materialize_connections, mutate_connection, mutate_user_skill,
    open_in_editor, parse_csv_rows, read_csv_preview, repair_config, save_advanced_settings,
    save_as_or_promote, save_project_scripts, search_project_files,
    session_config_from_connection_map, DesktopBridge, TerminalHub, WorkbenchApiError,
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
    find_git_root, find_service, freehand_home, lookup_model_icon_slug, lookup_model_metadata,
    lookup_model_svg, UserConfig, DEFAULT_EFFORTS,
};
use freehand_core::export::{export_session_html, export_session_markdown};
use freehand_core::mcp::{
    add_mcp_server, get_mcp_server, list_mcp_servers, list_mcp_tools, remove_mcp_server,
    McpServerConfig,
};
use freehand_core::oauth::{
    logout_chatgpt_oauth, start_chatgpt_oauth_flow, ChatGptOAuthOptions, OAuthFlowHandle,
    OAuthFlowStatus,
};
use freehand_core::prompt::discover_skills;
use freehand_core::session::{
    list_all_sessions, restore_trashed_session, trash_session, CreateSessionOpts, SessionHandle,
};
use freehand_core::snapshots::SnapshotManager;
use freehand_core::transcript::TranscriptManager;
use freehand_core::VERSION;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(target_os = "macos")]
use std::process::{Command as StdCommand, Stdio};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::oneshot;

const MAX_ATTACHED_IMAGES: usize = 8;
const MAX_IMAGE_INPUT_BYTES: usize = 20_000_000;

pub struct AppState {
    pub security: SecurityGate,
    pub hub: ControllerHub,
    pub workbench_state: WorkbenchStateStore,
    pub terminals: TerminalHub,
    pub html_previews: HtmlPreviewHub,
    pub(crate) plan_limits: crate::limits::PlanLimits,
    pub oauth_flow: std::sync::Mutex<Option<OAuthFlowHandle>>,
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
        .route("/api/mcp/{name}/tools", get(handle_mcp_tools))
        // Session GET routes
        .route("/api/sessions/{sid}", get(handle_get_session))
        .route("/api/sessions/{sid}/events", get(handle_session_events))
        .route(
            "/api/sessions/{sid}/images/{name}",
            get(handle_session_image),
        )
        .route(
            "/api/sessions/{sid}/queued-images/{name}",
            get(handle_session_queued_image),
        )
        .route("/api/sessions/{sid}/changes", get(handle_session_changes))
        .route(
            "/api/sessions/{sid}/rewind-preview",
            get(handle_session_rewind_preview),
        )
        .route("/api/sessions/{sid}/context", get(handle_session_context))
        .route("/api/sessions/{sid}/models", get(handle_session_models))
        .route("/api/sessions/{sid}/export", get(handle_session_export))
        .route("/api/sessions/{sid}/file-info", get(handle_file_info))
        .route("/api/sessions/{sid}/file-preview", get(handle_file_preview))
        .route("/api/sessions/{sid}/file", get(handle_raw_file))
        .route("/api/sessions/{sid}/pdf", get(handle_pdf_file))
        .route("/api/sessions/{sid}/download", get(handle_download_file))
        // Workbench GET & POST routes
        .route(
            "/api/workbench/{action}",
            get(handle_workbench_get).post(handle_workbench_post),
        )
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
        .route(
            "/api/sessions/{sid}/interrupt",
            post(handle_session_interrupt),
        )
        .route("/api/sessions/{sid}/undo", post(handle_session_undo))
        .route("/api/sessions/{sid}/rewind", post(handle_session_rewind))
        .route(
            "/api/sessions/{sid}/revert-files",
            post(handle_session_revert_files),
        )
        .route(
            "/api/sessions/{sid}/put-back",
            post(handle_session_put_back),
        )
        .route("/api/sessions/{sid}/flag", post(handle_session_flag))
        .route("/api/sessions/{sid}/branch", post(handle_session_branch))
        .route("/api/sessions/{sid}/delete", post(handle_session_delete))
        .route("/api/sessions/{sid}/config", post(handle_session_config))
        .route("/api/sessions/{sid}/title", post(handle_session_title))
        .route("/api/sessions/{sid}/unqueue", post(handle_session_unqueue))
        .route(
            "/api/sessions/{sid}/suggestion",
            post(handle_session_suggestion),
        )
        .route("/api/sessions/{sid}/file-action", post(handle_file_action))
        // Desktop Tauri v2 same-origin bridge routes
        .route("/api/desktop/events", get(handle_desktop_events))
        .route("/api/desktop/{action}", post(handle_desktop_post))
        // Static assets fallback (`/<filename>`)
        .route("/{asset}", get(handle_static_asset))
        .layer(DefaultBodyLimit::max(64_000_000))
        .with_state(state)
}

fn workbench_err_response(err: WorkbenchApiError) -> Response {
    api_error(err.status, &err.code, err.message)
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
        let mut resp = (StatusCode::OK, [("Content-Type", "image/svg+xml")], svg).into_response();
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
        "busy": st.hub.any_busy() || st.terminals.any_running(),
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
    let no_proj = q
        .get("no_project")
        .map(|v| v == "1" || v == "true")
        .unwrap_or(false);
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

    for p in user_cfg.projects.keys() {
        by_project
            .entry(p.clone())
            .or_insert_with(|| (Vec::new(), 0));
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
        if active_proj_path.as_ref().map(|ap| ap == p).unwrap_or(false) {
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

    let (active_conn, profiles) = materialize_connections(&user_cfg);
    let eff_conn = profiles
        .get(&active_conn)
        .and_then(|p| p.get("config"))
        .and_then(|c| c.as_object())
        .cloned()
        .unwrap_or_else(|| user_cfg.effective_connection_config().1);
    let dummy_cfg = session_config_from_connection_map(&active_conn, &eff_conn);
    let model = dummy_cfg.model.clone();
    let effort = dummy_cfg.reasoning_effort.clone();
    let md = lookup_model_metadata(&model);

    let ready = compute_connection_credential(&eff_conn)["ready"] == true;

    let (service_name, _) = describe_service_and_account(&dummy_cfg, &AuthStore::load());

    let models_scope = compute_models_scope(
        &active_conn,
        &dummy_cfg.provider,
        &dummy_cfg.api_base,
        dummy_cfg.api_key_env.as_deref(),
        &dummy_cfg.auth,
        dummy_cfg.extra.get("gateway"),
    );

    let mut connection_names = Map::new();
    for (cid, prof) in &profiles {
        if let Some(n) = prof.get("name").and_then(|v| v.as_str()) {
            connection_names.insert(cid.clone(), Value::String(n.to_string()));
        }
    }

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
        "image_input_max": MAX_IMAGE_INPUT_BYTES,
        "image_max_bytes": image_budget(eff_conn.get("image_max_bytes")),
        "model": model,
        "reasoning_effort": effort,
        "models_scope": models_scope,
        "service": service_name,
        "connection": active_conn,
        "connection_names": connection_names,
        "projects": project_groups,
        "projects_total": project_groups.len(),
        "pinned": pinned,
        "trust": trust,
        "project": active_proj_path.map(|p| p.to_string_lossy().to_string()),
        "efforts": md.efforts,
        "default_efforts": DEFAULT_EFFORTS,
        "theme": user_cfg.web_theme.unwrap_or_else(|| "dark".into()),
        "show_thinking": user_cfg.show_thinking.unwrap_or_else(|| "titles".into()),
        "ready": ready,
        "git": is_git,
    }))
}

async fn handle_models(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if let Err(resp) = st.security.verify_get_api(&headers, "/api/models", None) {
        return resp;
    }
    if let Some(cid) = q.get("connection").filter(|s| !s.is_empty()) {
        return match connection_models(cid, curated_models_for_provider).await {
            Ok(v) => json_ok(v),
            Err(e) => workbench_err_response(e),
        };
    }

    let user_cfg = UserConfig::load();
    let (active_conn, profiles) = materialize_connections(&user_cfg);
    let eff_conn = profiles
        .get(&active_conn)
        .and_then(|p| p.get("config"))
        .and_then(|c| c.as_object())
        .cloned()
        .unwrap_or_else(|| user_cfg.effective_connection_config().1);
    let sess_cfg = session_config_from_connection_map(&active_conn, &eff_conn);
    let current = sess_cfg.model.clone();
    let saved: Option<Vec<String>> = profiles
        .get(&active_conn)
        .and_then(|p| p.get("models"))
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
        None => discover_models_for_config(&sess_cfg, curated_models_for_provider).await,
    };
    let models_scope = compute_models_scope(
        &active_conn,
        &sess_cfg.provider,
        &sess_cfg.api_base,
        sess_cfg.api_key_env.as_deref(),
        &sess_cfg.auth,
        sess_cfg.extra.get("gateway"),
    );
    let mut efforts = Map::new();
    for m in &models {
        efforts.insert(m.clone(), json!(lookup_model_metadata(m).efforts));
    }
    json_ok(json!({
        "models": models,
        "current": current,
        "models_scope": models_scope,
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
    let query = q
        .get("q")
        .map(|s| s.trim().to_lowercase())
        .unwrap_or_default();
    let kind = q.get("kind").map(|s| s.as_str());
    let offset = q
        .get("offset")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let pages = q
        .get("pages")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    let limit = pages * 60;

    if kind == Some("projects") {
        let user_cfg = UserConfig::load();
        let mut by_proj: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for p in user_cfg.projects.keys() {
            by_proj.entry(p.clone()).or_insert((0, 0));
        }
        for s in list_all_sessions() {
            if let Some(proj) = s.record.project {
                let entry = by_proj.entry(proj).or_insert((0, 0));
                if s.record.archived {
                    entry.1 += 1;
                } else {
                    entry.0 += 1;
                }
            }
        }
        let all_rows: Vec<Value> = by_proj
            .into_iter()
            .map(|(path_str, (cnt, arch))| {
                let p = Path::new(&path_str);
                let name = p
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_else(|| path_str.clone());
                json!({
                    "name": name,
                    "path": path_str,
                    "count": cnt,
                    "missing": !p.is_dir(),
                    "archived": arch,
                })
            })
            .collect();
        let total = all_rows.len();
        let matched: Vec<Value> = all_rows
            .into_iter()
            .filter(|r| {
                query.is_empty()
                    || r.get("name")
                        .and_then(|n| n.as_str())
                        .unwrap_or("")
                        .to_lowercase()
                        .contains(&query)
            })
            .collect();
        let matches = matched.len();
        let page: Vec<Value> = matched.into_iter().skip(offset).take(limit).collect();
        return json_ok(json!({
            "rows": page,
            "total": total,
            "matches": matches,
        }));
    }

    let filter_proj: Option<Option<&str>> = match kind {
        Some("conversations") => Some(None),
        Some("sessions") => Some(q.get("path").map(|s| s.as_str())),
        _ => None,
    };

    let all_rows: Vec<Value> = list_all_sessions()
        .into_iter()
        .filter(|s| {
            if s.record.archived {
                return false;
            }
            match filter_proj {
                Some(None) => s.record.project.is_none(),
                Some(Some(tp)) => s.record.project.as_deref() == Some(tp),
                None => true,
            }
        })
        .map(|s| {
            let busy = st.hub.is_busy(&s.id);
            session_to_row(&s, busy)
        })
        .collect();

    let total = all_rows.len();
    let matched: Vec<Value> = all_rows
        .into_iter()
        .filter(|r| {
            query.is_empty()
                || r.get("title")
                    .and_then(|t| t.as_str())
                    .unwrap_or("")
                    .to_lowercase()
                    .contains(&query)
                || r.get("id")
                    .and_then(|t| t.as_str())
                    .unwrap_or("")
                    .to_lowercase()
                    .contains(&query)
        })
        .collect();
    let matches = matched.len();
    let page: Vec<Value> = matched.into_iter().skip(offset).take(limit).collect();
    json_ok(json!({
        "rows": page,
        "total": total,
        "matches": matches,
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
        json!({"name": "rewind", "description": "Go back to before an earlier message", "kind": "builtin"}),
        json!({"name": "new", "description": "Start a new conversation", "kind": "builtin"}),
        json!({"name": "model", "description": "Switch active model", "kind": "builtin"}),
        json!({"name": "effort", "description": "Change reasoning effort", "kind": "builtin"}),
        json!({"name": "fork", "description": "Branch this conversation", "kind": "builtin"}),
        json!({"name": "export", "description": "Save this conversation as HTML or Markdown", "kind": "builtin"}),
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
    json_ok(build_settings_json(&st, &cwd))
}

fn build_signin_status_json(st: &AppState) -> Value {
    let guard = st.oauth_flow.lock().unwrap();
    let Some(ref handle) = *guard else {
        return json!({
            "url": null,
            "error": null,
            "done": null,
            "code": null,
            "service": null,
        });
    };
    match handle.poll_status() {
        OAuthFlowStatus::Pending => json!({
            "url": handle.auth_url,
            "error": null,
            "done": false,
            "code": null,
            "service": "chatgpt",
        }),
        OAuthFlowStatus::Completed(_) => json!({
            "url": handle.auth_url,
            "error": null,
            "done": true,
            "code": null,
            "service": "chatgpt",
        }),
        OAuthFlowStatus::Failed { error } => json!({
            "url": handle.auth_url,
            "error": error,
            "done": false,
            "code": null,
            "service": "chatgpt",
        }),
    }
}

fn build_settings_json(st: &AppState, cwd: &Path) -> Value {
    let user_cfg = UserConfig::load();
    let (active_cid, profiles) = materialize_connections(&user_cfg);
    let active_prof = profiles.get(&active_cid);
    let conn_name = active_prof
        .and_then(|p| p.get("name"))
        .and_then(|v| v.as_str())
        .map(|s| Value::String(s.to_string()))
        .unwrap_or(Value::Null);
    let conn_cfg = active_prof
        .and_then(|p| p.get("config"))
        .and_then(|c| c.as_object())
        .cloned()
        .unwrap_or_default();
    let sess_cfg = session_config_from_connection_map(&active_cid, &conn_cfg);
    let provider = sess_cfg.provider.clone();
    let model = sess_cfg.model.clone();
    let api_base = conn_cfg
        .get("api_base")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .or_else(|| user_cfg.api_base.clone());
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
    let mcp: Vec<Value> = list_mcp_servers()
        .into_iter()
        .map(|srv| {
            json!({
                "name": srv.name,
                "target": srv.target,
                "kind": if srv.transport == "http" { "url" } else { "command" },
            })
        })
        .collect();

    let conn_cred = compute_connection_credential(&conn_cfg);

    let home = freehand_home();
    let agents_md = home.join("AGENTS.md");
    let instructions = if agents_md.is_file() {
        Some(agents_md.to_string_lossy().to_string())
    } else {
        None
    };

    json!({
        "credentials": creds,
        "signin": build_signin_status_json(st),
        "provider": provider,
        "model": model,
        "current": model,
        "gateway": conn_cfg.contains_key("gateway"),
        "api_base": api_base,
        "connection_name": conn_name,
        "connection_credential": conn_cred,
        "values": {
            "show_thinking": user_cfg.show_thinking.unwrap_or_else(|| "titles".into()),
            "web_theme": user_cfg.web_theme.unwrap_or_else(|| "dark".into()),
            "notify": user_cfg.notify.as_deref().unwrap_or("bell"),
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
    let term = q
        .get("q")
        .map(|s| s.trim().to_lowercase())
        .unwrap_or_default();
    let mut hits = Vec::new();
    if !term.is_empty() {
        for s in list_all_sessions() {
            if hits.len() >= 40 {
                break;
            }
            let mut row = session_to_row(&s, st.hub.is_busy(&s.id));
            let proj_str = row
                .get("project")
                .and_then(|p| p.as_str())
                .unwrap_or("")
                .to_lowercase();
            if s.record.title.to_lowercase().contains(&term) || proj_str.contains(&term) {
                row["line"] = json!(s.record.title);
                hits.push(row);
                continue;
            }
            let j_path = s.dir.join("log").join("journal.jsonl");
            if let Ok(raw) = fs::read_to_string(&j_path) {
                if raw.to_lowercase().contains(&term) {
                    let matched_line = build_rich_history(&s.dir).into_iter().find_map(|ev| {
                        let ty = ev.get("type").and_then(|t| t.as_str()).unwrap_or("");
                        if matches!(ty, "user" | "assistant") {
                            let txt = ev.get("text").and_then(|t| t.as_str())?;
                            txt.lines()
                                .find(|ln| ln.to_lowercase().contains(&term))
                                .map(|ln| ln.trim().chars().take(120).collect::<String>())
                        } else {
                            None
                        }
                    });
                    if let Some(line) = matched_line {
                        row["line"] = json!(line);
                        hits.push(row);
                    }
                }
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

async fn handle_mcp_tools(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Response {
    let req_path = format!("/api/mcp/{name}/tools");
    if let Err(resp) = st.security.verify_get_api(&headers, &req_path, None) {
        return resp;
    }
    if get_mcp_server(&name).is_err() {
        return api_error(StatusCode::NOT_FOUND, "not_found", "No such MCP server.");
    }
    match list_mcp_tools(&name, 30).await {
        Ok(tools) => {
            let formatted: Vec<Value> = tools
                .into_iter()
                .map(|t| {
                    let desc: String = t
                        .description
                        .unwrap_or_default()
                        .trim()
                        .chars()
                        .take(400)
                        .collect();
                    json!({
                        "name": t.name,
                        "description": desc,
                        "inputSchema": t.input_schema,
                    })
                })
                .collect();
            json_ok(json!({ "tools": formatted }))
        }
        Err(e) => api_error(StatusCode::BAD_GATEWAY, "mcp_error", format!("{name}: {e}")),
    }
}

async fn handle_get_session(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let path_str = format!("/api/sessions/{sid}");
    if let Err(resp) = st.security.verify_get_api(&headers, &path_str, None) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };

    let mode = q.get("history").map(|s| s.as_str());
    let before = if matches!(mode, Some("recent" | "sent")) {
        q.get("before").map(|s| s.as_str())
    } else {
        None
    };

    let (sess_dir, seq, said, state_val) = {
        let g = ctrl.inner.lock().unwrap();
        (
            g.session.dir.clone(),
            g.seq,
            g.said.clone(),
            crate::controller::build_controller_state(&g),
        )
    };

    let page = match paginate_session_history(&sess_dir, mode, before) {
        Ok(p) => p,
        Err((code, err_code, msg)) => return api_error(code, err_code, msg),
    };

    if before.filter(|s| !s.trim().is_empty()).is_some() || mode == Some("sent") {
        return json_ok(page);
    }

    let scope = format!("/api/sessions/{}/", ctrl.id);
    let ticket = st
        .security
        .mint_or_renew_ticket(&scope, None)
        .unwrap_or_default();

    let mut out = Map::new();
    out.insert("state".into(), state_val);
    if let Some(obj) = page.as_object() {
        for (k, v) in obj {
            out.insert(k.clone(), v.clone());
        }
    }
    out.insert("said".into(), Value::String(said));
    out.insert("seq".into(), json!(seq));
    out.insert("asset_ticket".into(), Value::String(ticket));
    out.insert(
        "asset_ticket_expires_in".into(),
        json!(TICKET_TTL.as_secs_f64()),
    );
    json_ok(Value::Object(out))
}

async fn handle_session_image(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath((sid, name)): AxumPath<(String, String)>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let req_path = format!("/api/sessions/{sid}/images/{name}");
    if let Err(resp) =
        st.security
            .verify_get_api(&headers, &req_path, q.get("ticket").map(|s| s.as_str()))
    {
        return resp;
    }
    serve_stored_session_picture(&st, &sid, &name, false)
}

async fn handle_session_queued_image(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath((sid, name)): AxumPath<(String, String)>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let req_path = format!("/api/sessions/{sid}/queued-images/{name}");
    if let Err(resp) =
        st.security
            .verify_get_api(&headers, &req_path, q.get("ticket").map(|s| s.as_str()))
    {
        return resp;
    }
    serve_stored_session_picture(&st, &sid, &name, true)
}

fn read_stored_picture(
    session: &Path,
    name: &str,
    queued: bool,
) -> Option<(Vec<u8>, &'static str)> {
    let mime = picture_mime_from_filename(name)?;
    let mut dir = session.to_owned();
    let parts: &[&str] = if queued {
        &[".state", "queue", "images"]
    } else {
        &["images"]
    };
    for part in parts {
        dir.push(part);
        if !fs::symlink_metadata(&dir).ok()?.is_dir() {
            return None;
        }
    }
    let file = dir.join(name);
    let meta = fs::symlink_metadata(&file).ok()?;
    if !meta.is_file() || meta.len() > MAX_IMAGE_BYTES as u64 {
        return None;
    }
    let bytes = fs::read(file).ok()?;
    let (_, actual) = crate::controller::detect_image_ext_and_mime(&bytes)?;
    (actual == mime).then_some((bytes, mime))
}

fn serve_stored_session_picture(st: &AppState, sid: &str, name: &str, queued: bool) -> Response {
    let Ok(ctrl) = st.hub.get_or_load(sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found.");
    };
    let sess_dir = ctrl.inner.lock().unwrap().session.dir.clone();
    let Some((bytes, mime)) = read_stored_picture(&sess_dir, name, queued) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "No such image.");
    };
    let mut resp = Response::new(Body::from(bytes));
    *resp.status_mut() = StatusCode::OK;
    apply_security_headers(resp.headers_mut(), false);
    resp.headers_mut()
        .insert("Content-Type", HeaderValue::from_static(mime));
    resp.headers_mut().insert(
        "Cache-Control",
        HeaderValue::from_static("private, max-age=86400"),
    );
    resp
}

async fn handle_session_events(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let req_path = format!("/api/sessions/{sid}/events");
    if let Err(resp) =
        st.security
            .verify_get_api(&headers, &req_path, q.get("ticket").map(|s| s.as_str()))
    {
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
        .insert("X-Accel-Buffering", HeaderValue::from_static("no"));
    resp
}

fn build_sse_handshake(ctrl: &Arc<SessionController>, after: Option<u64>) -> (Vec<String>, u64) {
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
                let history = build_rich_history(&g.session.dir);
                let hello = json!({
                    "type": "hello",
                    "resumed": false,
                    "seq": current_seq,
                    "state": st,
                    "snapshot": {
                        "history": history,
                        "previews": [],
                        "older": null,
                        "said": g.said,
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

async fn handle_session_rewind_preview(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let req_path = format!("/api/sessions/{sid}/rewind-preview");
    if let Err(resp) = st.security.verify_get_api(&headers, &req_path, None) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };
    let Some(turn_n) = q.get("n").and_then(|s| s.parse::<usize>().ok()) else {
        return api_error(
            StatusCode::CONFLICT,
            "refused",
            "There is no such message to go back to.",
        );
    };

    let (workdir, snaps, messages) = {
        let g = ctrl.inner.lock().unwrap();
        if g.busy {
            return api_error(
                StatusCode::CONFLICT,
                "refused",
                "This waits until the model is done.",
            );
        }
        let wd = PathBuf::from(&g.session.config.workdir);
        let sm = SnapshotManager::new(&wd, &g.session.dir, &g.session.id);
        (wd, sm, g.session.load_messages_index())
    };

    if turn_n >= messages.len() {
        return api_error(
            StatusCode::CONFLICT,
            "refused",
            "There is no such message to go back to.",
        );
    }
    if st.hub.any_busy_in_workdir(&workdir, Some(&ctrl.id)) {
        return json_ok(json!({
            "files": [],
            "off": "Another conversation is working in this folder. Only the conversation will be undone.",
        }));
    }
    if let Some(reason) = snaps.disabled_reason {
        return json_ok(json!({
            "files": [],
            "off": reason,
        }));
    }
    let Some(commit) = messages[turn_n]
        .commit
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    else {
        return json_ok(
            json!({ "files": [], "off": "No saved file checkpoint for this message." }),
        );
    };
    match snaps.rewind_preview_commit(commit) {
        Ok(files) => json_ok(json!({ "files": files })),
        Err(e) => json_ok(json!({
            "files": [],
            "off": e.to_string(),
        })),
    }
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
    let sess_cfg = {
        let g = ctrl.inner.lock().unwrap();
        g.session.config.clone()
    };
    let conn_id = sess_cfg
        .extra
        .get("connection_id")
        .and_then(|v| v.as_str())
        .unwrap_or("current");
    let current = sess_cfg.model.clone();
    let user_cfg = UserConfig::load();
    let (_, profiles) = materialize_connections(&user_cfg);
    let saved: Option<Vec<String>> = profiles
        .get(conn_id)
        .and_then(|p| p.get("models"))
        .and_then(|m| m.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .filter(|s| !s.is_empty())
                .collect()
        })
        .filter(|v: &Vec<String>| !v.is_empty());
    let models = match saved {
        Some(mut list) => {
            if !current.is_empty() && !list.iter().any(|m| m == &current) {
                list.insert(0, current.clone());
            }
            list
        }
        None => discover_models_for_config(&sess_cfg, curated_models_for_provider).await,
    };
    let models_scope = compute_models_scope(
        conn_id,
        &sess_cfg.provider,
        &sess_cfg.api_base,
        sess_cfg.api_key_env.as_deref(),
        &sess_cfg.auth,
        sess_cfg.extra.get("gateway"),
    );
    let mut efforts = Map::new();
    for m in &models {
        efforts.insert(m.clone(), json!(lookup_model_metadata(m).efforts));
    }
    json_ok(json!({
        "models": models,
        "current": current,
        "models_scope": models_scope,
        "efforts": efforts,
    }))
}

async fn handle_session_export(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(sid): AxumPath<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let req_path = format!("/api/sessions/{sid}/export");
    if let Err(resp) = st.security.verify_get_api(&headers, &req_path, None) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };
    let session = ctrl.inner.lock().unwrap().session.clone();
    let is_md = q.get("format").map(|f| f.as_str()) == Some("md");

    let (body, content_type, ext) = if is_md {
        (
            export_session_markdown(&session),
            "text/markdown; charset=utf-8",
            "md",
        )
    } else {
        (
            export_session_html(&session),
            "text/html; charset=utf-8",
            "html",
        )
    };

    let clean_title: String = session
        .record
        .title
        .chars()
        .filter(|c| {
            !matches!(c, '\\' | '/' | ':' | '*' | '?' | '"' | '<' | '>' | '|') && (*c as u32) >= 32
        })
        .map(|c| {
            if c.is_whitespace() || c == '.' {
                '-'
            } else {
                c
            }
        })
        .take(80)
        .collect::<String>()
        .trim_matches(|c| c == '-' || c == '_')
        .to_string();

    let ascii_slug: String = clean_title
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .collect::<String>()
        .trim_matches(|c| c == '-' || c == '_')
        .to_string();

    let plain = if ascii_slug.is_empty() {
        &session.id
    } else {
        &ascii_slug
    };
    let wide_name = if clean_title.is_empty() {
        format!("freehand-{}.{ext}", session.id)
    } else {
        format!("freehand-{clean_title}.{ext}")
    };
    let wide_encoded = urlencoding::encode(&wide_name);
    let disposition =
        format!("attachment; filename=\"freehand-{plain}.{ext}\"; filename*=UTF-8''{wide_encoded}");

    let mut resp = (StatusCode::OK, [("Content-Type", content_type)], body).into_response();
    apply_security_headers(resp.headers_mut(), false);
    if let Ok(hv) = HeaderValue::from_str(&disposition) {
        resp.headers_mut().insert("Content-Disposition", hv);
    }
    resp.headers_mut().insert(
        "Content-Security-Policy",
        HeaderValue::from_static("sandbox"),
    );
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

    if matches!(
        ext.as_str(),
        "png" | "jpg" | "jpeg" | "gif" | "webp" | "svg"
    ) {
        info["kind"] = json!("image");
        return json_ok(info);
    }
    if ext == "pdf" {
        info["kind"] = json!("pdf");
        return json_ok(info);
    }
    if is_html_file(&resolved) {
        let raw = fs::read(&resolved).unwrap_or_default();
        let cut = raw.len() > 2_000_000;
        let slice = if cut { &raw[..2_000_000] } else { &raw[..] };
        let preview_url = match st.html_previews.preview_url(&resolved).await {
            Ok(u) => u,
            Err(e) => {
                return api_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "preview_failed",
                    e.to_string(),
                )
            }
        };
        info["kind"] = json!("html");
        info["text"] = json!(String::from_utf8_lossy(slice));
        info["cut"] = json!(cut);
        info["preview_url"] = json!(preview_url);
        return json_ok(info);
    }
    if matches!(ext.as_str(), "csv" | "tsv") && size <= 2_000_000 {
        if let Ok(text) = fs::read_to_string(&resolved) {
            let (rows, cut) = parse_csv_rows(&text, if ext == "tsv" { b'\t' } else { b',' }, 500);
            info["kind"] = json!("csv");
            info["rows"] = json!(rows);
            info["cut"] = json!(cut);
            return json_ok(info);
        }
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
    if let Err(resp) =
        st.security
            .verify_get_api(&headers, &req_path, q.get("ticket").map(|s| s.as_str()))
    {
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
    if let Err(resp) =
        st.security
            .verify_get_api(&headers, &req_path, q.get("ticket").map(|s| s.as_str()))
    {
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
    let fname = resolved
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "download".into());
    let disp = format!(
        "attachment; filename=download; filename*=UTF-8''{}",
        urlencoding::encode(&fname)
    );
    let mut resp = Response::new(Body::from(bytes));
    resp.headers_mut().insert(
        "Content-Type",
        HeaderValue::from_static("application/octet-stream"),
    );
    apply_security_headers(resp.headers_mut(), false);
    if let Ok(hv) = HeaderValue::from_str(&disp) {
        resp.headers_mut().insert("Content-Disposition", hv);
    }
    resp.headers_mut().insert(
        "Content-Security-Policy",
        HeaderValue::from_static("sandbox; default-src 'none'; frame-ancestors 'none'"),
    );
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
        "health" => {
            let prob = config_problem();
            json_ok(json!({
                "version": VERSION,
                "pid": std::process::id(),
                "started": st.started_at,
                "busy": st.hub.any_busy() || st.terminals.any_running(),
                "build": st.build_id,
                "home": freehand_home().to_string_lossy(),
                "git": true,
                "disk_free": disk_free_bytes(&freehand_home()),
                "ui_bytes": st.workbench_state.byte_size(),
                "terminals": st.terminals.count(),
                "config_ok": prob.is_none(),
                "config_error": prob,
            }))
        }
        "connections" => json_ok(connections_overview()),
        "trash" => json_ok(json!({ "items": load_trashed_sessions() })),
        "workspaces" => match list_workspaces() {
            Ok(data) => json_ok(data),
            Err(err) => workbench_err_response(err),
        },
        "usage" | "tasks" => {
            let auth = AuthStore::load();
            let items: Vec<Value> = list_all_sessions()
                .into_iter()
                .map(|s| {
                    let busy = st.hub.is_busy(&s.id);
                    let mut row = session_to_row(&s, busy);
                    row["cost"] = json!(s.meta.cost_usd);
                    row["cost_known"] = json!(s.meta.cost_known);
                    row["model"] = json!(s.config.model);
                    // Usage opens filtered by the service label from the active session, not the wire protocol.
                    let (service, _) = describe_service_and_account(&s.config, &auth);
                    row["plan"] = json!(service == CHATGPT_PLAN);
                    row["service"] = json!(service);
                    row["input"] = json!(s.meta.input_tokens);
                    row["output"] = json!(s.meta.output_tokens);
                    row["status"] = json!(if busy { "running" } else { "idle" });
                    row["seen"] = json!(s.updated_ts());
                    row["summary"] = json!(s.record.title);
                    row
                })
                .collect();
            json_ok(
                json!({ "items": items, "note": "Local session estimates, not a provider bill or remaining subscription quota." }),
            )
        }
        "limits" => {
            if AuthStore::load().active_account().is_none() {
                return json_ok(json!({ "items": [] }));
            }
            let fresh = q.get("fresh").is_some_and(|v| v == "1");
            let item = st.plan_limits.read(fresh).await;
            json_ok(json!({ "items": [item] }))
        }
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
        "advanced" => json_ok(get_advanced_settings()),
        "skills" => json_ok(list_user_skills()),
        "scripts" => {
            let proj = resolve_workbench_project(&st, &q);
            json_ok(get_project_scripts(proj.as_deref()))
        }
        "csv" => {
            let dir = resolve_workbench_dir(&st, &q);
            let p = q.get("path").map(|s| s.as_str()).unwrap_or("");
            match read_csv_preview(&dir, p, 500) {
                Ok(v) => json_ok(v),
                Err(e) => workbench_err_response(e),
            }
        }
        "files" => {
            let Some(sid) = q.get("session") else {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "missing_session",
                    "Missing session",
                );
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
            match git_diff_file_json(&dir, p, staged, untracked) {
                Ok(v) => json_ok(v),
                Err(e) => workbench_err_response(e),
            }
        }
        "git-commit" => {
            let dir = resolve_workbench_dir(&st, &q);
            let commit = q.get("commit").map(|s| s.as_str()).unwrap_or("");
            match git_commit_patch_json(&dir, commit) {
                Ok(v) => json_ok(v),
                Err(e) => workbench_err_response(e),
            }
        }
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
        _ => api_error(
            StatusCode::NOT_FOUND,
            "not_found",
            "Unknown workbench endpoint",
        ),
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
            let Some(changes) = body.get("changes").and_then(|c| c.as_object()) else {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "workbench",
                    "Invalid UI state patch.",
                );
            };
            let client = body.get("client").and_then(|c| c.as_str());
            let seq = body.get("seq").and_then(|s| s.as_i64());
            match st.workbench_state.try_apply_changes(changes, client, seq) {
                Ok(()) => json_ok(json!({ "ok": true })),
                Err(e) => api_error(StatusCode::BAD_REQUEST, "workbench", e.to_string()),
            }
        }
        "connection" => match mutate_connection(&body) {
            Ok(v) => json_ok(v),
            Err(e) => workbench_err_response(e),
        },
        "connection-models" => {
            let cid = body.get("id").and_then(|v| v.as_str()).unwrap_or("");
            match connection_models(cid, curated_models_for_provider).await {
                Ok(v) => json_ok(v),
                Err(e) => workbench_err_response(e),
            }
        }
        "advanced" => match save_advanced_settings(&body) {
            Ok(v) => json_ok(v),
            Err(e) => workbench_err_response(e),
        },
        "skill" => match mutate_user_skill(&body) {
            Ok(v) => json_ok(v),
            Err(e) => workbench_err_response(e),
        },
        "scripts" => {
            let proj = resolve_workbench_project_from_body(&st, &body);
            let Some(proj_str) = proj else {
                return api_error(
                    StatusCode::CONFLICT,
                    "refused",
                    "Project scripts belong to a project; this conversation has none.",
                );
            };
            match save_project_scripts(&proj_str, body.get("items")) {
                Ok(v) => json_ok(v),
                Err(e) => workbench_err_response(e),
            }
        }
        "repair-config" => {
            let confirm = body
                .get("confirm")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            match repair_config(confirm) {
                Ok(v) => json_ok(v),
                Err(e) => workbench_err_response(e),
            }
        }
        "cleanup" => match cleanup_workspace(&body) {
            Ok(v) => json_ok(v),
            Err(e) => workbench_err_response(e),
        },
        "terminal" => {
            let sid = body.get("session").and_then(|s| s.as_str()).unwrap_or("");
            let act = body.get("action").and_then(|a| a.as_str()).unwrap_or("");
            let tid = body.get("id").and_then(|v| v.as_str()).unwrap_or("");
            if act != "start" && !st.terminals.exists_for_owner(tid, sid) {
                return api_error(
                    StatusCode::NOT_FOUND,
                    "term_err",
                    "No such terminal in this session.",
                );
            }
            match act {
                "start" => {
                    let Ok(ctrl) = st.hub.get_or_load(sid) else {
                        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
                    };
                    let cwd = PathBuf::from(&ctrl.inner.lock().unwrap().session.config.workdir);
                    let name = body.get("name").and_then(|v| v.as_str());
                    let cmd = body.get("command").and_then(|v| v.as_str());
                    match st.terminals.start(sid, &cwd, name, cmd).await {
                        Ok(snap) => json_ok(snap),
                        Err(e) => api_error(StatusCode::CONFLICT, "term_err", e.to_string()),
                    }
                }
                "input" => {
                    let txt = body.get("text").and_then(|v| v.as_str()).unwrap_or("");
                    match st.terminals.write_input(tid, txt).await {
                        Ok(()) => json_ok(json!({ "ok": true })),
                        Err(e) => api_error(StatusCode::BAD_REQUEST, "term_err", e.to_string()),
                    }
                }
                "resize" => {
                    let rows = body.get("rows").and_then(|v| v.as_u64()).unwrap_or(24) as u16;
                    let cols = body.get("cols").and_then(|v| v.as_u64()).unwrap_or(80) as u16;
                    match st.terminals.resize(tid, rows, cols) {
                        Ok(_) => json_ok(json!({ "ok": true })),
                        Err(e) => api_error(StatusCode::NOT_FOUND, "term_err", e.to_string()),
                    }
                }
                "close" => {
                    st.terminals.close(tid).await;
                    json_ok(json!({ "ok": true }))
                }
                _ => api_error(
                    StatusCode::BAD_REQUEST,
                    "workbench",
                    "Unknown terminal operation.",
                ),
            }
        }
        "git" => {
            let cwd = if let Some(sid) = body["session"].as_str().filter(|s| !s.is_empty()) {
                let Ok(ctrl) = st.hub.get_or_load(sid) else {
                    return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
                };
                let path = PathBuf::from(&ctrl.inner.lock().unwrap().session.config.workdir);
                path
            } else if let Some(folder) = body["folder"].as_str().filter(|s| !s.is_empty()) {
                PathBuf::from(folder)
            } else {
                return api_error(StatusCode::CONFLICT, "refused", "Choose a project first.");
            };
            if st.hub.any_busy_in_workdir(&cwd, None) {
                return api_error(
                    StatusCode::CONFLICT,
                    "folder_busy",
                    "A session is working in this folder.",
                );
            }
            match execute_git_action(&cwd, &body) {
                Ok(v) => json_ok(v),
                Err(e) => api_error(StatusCode::CONFLICT, "refused", e.to_string()),
            }
        }
        "editor" => {
            let cwd = resolve_workbench_dir_from_body(&st, &body);
            match open_in_editor(&cwd, &body) {
                Ok(v) => json_ok(v),
                Err(e) => workbench_err_response(e),
            }
        }
        "save-as" | "promote" => {
            let is_promote = action == "promote";
            let sid = body.get("session").and_then(|s| s.as_str()).unwrap_or("");
            let Ok(ctrl) = st.hub.get_or_load(sid) else {
                return api_error(
                    StatusCode::CONFLICT,
                    "workbench",
                    "Open or create a conversation first.",
                );
            };
            let (workdir, proj, busy) = {
                let g = ctrl.inner.lock().unwrap();
                (
                    PathBuf::from(&g.session.config.workdir),
                    g.session.record.project.clone(),
                    g.busy,
                )
            };
            if busy || st.hub.any_busy_in_workdir(&workdir, None) {
                return api_error(
                    StatusCode::CONFLICT,
                    "refused",
                    "This waits until the model is done.",
                );
            }
            if is_promote && body["move"] == true && st.terminals.has_running_for_owner(sid) {
                return api_error(
                    StatusCode::CONFLICT,
                    "refused",
                    "Close the terminal before moving these files.",
                );
            }
            match save_as_or_promote(is_promote, &workdir, proj.as_deref(), &body) {
                Ok(v) => json_ok(v),
                Err(e) => workbench_err_response(e),
            }
        }
        "restore" => {
            if let Some(sid) = body.get("id").and_then(|v| v.as_str()) {
                return match restore_trashed_session(sid) {
                    Ok(()) => json_ok(json!({ "id": sid })),
                    Err(e) => api_error(StatusCode::NOT_FOUND, "not_found", e.to_string()),
                };
            }
            api_error(StatusCode::BAD_REQUEST, "missing_id", "Missing id")
        }
        "purge" => {
            let sid = body["id"].as_str().unwrap_or_default();
            if sid.is_empty()
                || sid == "."
                || sid == ".."
                || sid.contains(['/', '\\'])
                || body["confirm"] != sid
            {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "workbench",
                    "Confirm the session ID to delete it.",
                );
            }
            let target = freehand_home().join("trash").join(sid);
            if target.is_symlink() || !target.join("session.json").is_file() {
                return api_error(
                    StatusCode::NOT_FOUND,
                    "not_found",
                    "No such session in Trash.",
                );
            }
            if let Err(e) = fs::remove_dir_all(target) {
                return api_error(StatusCode::CONFLICT, "refused", e.to_string());
            }
            json_ok(json!({ "ok": true }))
        }
        "endpoint-key" => {
            if let Some(name) = body.get("name").and_then(|v| v.as_str()) {
                let mut store = AuthStore::load();
                if let Some(key) = body
                    .get("key")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                {
                    store
                        .api_keys
                        .insert(name.to_string(), key.trim().to_string());
                } else {
                    store.api_keys.remove(name);
                }
                let _ = store.save();
            }
            json_ok(json!({ "ok": true }))
        }
        "open-folder" => {
            let cwd = resolve_workbench_dir_from_body(&st, &body);
            let _ = open::that(cwd);
            json_ok(json!({ "ok": true }))
        }
        _ => api_error(
            StatusCode::NOT_FOUND,
            "not_found",
            "Unknown workbench action",
        ),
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
        return api_error(
            StatusCode::CONFLICT,
            "busy",
            "A session is currently running",
        );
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
    let (Some(cwd_str), Some(trusted)) = (body["cwd"].as_str(), body["trusted"].as_bool()) else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "bad_setting",
            "Choose whether to trust this project.",
        );
    };
    if !Path::new(cwd_str).is_dir() {
        return api_error(
            StatusCode::NOT_FOUND,
            "not_found",
            "Project folder not found.",
        );
    }
    if let Err(e) = UserConfig::try_load()
        .and_then(|mut cfg| cfg.set_project_trust(Path::new(cwd_str), trusted))
    {
        return api_error(StatusCode::CONFLICT, "refused", e.to_string());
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
    if config_problem().is_some() {
        return api_error(
            StatusCode::CONFLICT,
            "refused",
            "Fix the invalid configuration in Service health before starting a conversation.",
        );
    }

    let no_project = body
        .get("no_project")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
        || (body.get("project").map(|v| v.is_null()).unwrap_or(false));

    let mut cwd_opt = if no_project {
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
        if !c.is_dir() {
            return api_error(
                StatusCode::NOT_FOUND,
                "not_found",
                "Project folder not found.",
            );
        }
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

    if let (Some(wt), Some(base_cwd)) = (body.get("worktree"), cwd_opt.clone()) {
        if !wt.is_null() {
            let Some(wt_obj) = wt.as_object() else {
                return api_error(StatusCode::BAD_REQUEST, "bad_worktree", "Invalid worktree.");
            };
            let branch = wt_obj.get("branch").and_then(|b| b.as_str()).unwrap_or("");
            let base = wt_obj.get("base").and_then(|b| b.as_str()).unwrap_or("");
            match create_new_worktree(&base_cwd, branch, base) {
                Ok(new_wt) => {
                    let mut cfg = UserConfig::load();
                    let trusted = cfg.is_project_trusted(&base_cwd).unwrap_or(false);
                    if let Err(e) = cfg.set_project_trust(&new_wt, trusted) {
                        return api_error(StatusCode::CONFLICT, "refused", e.to_string());
                    }
                    cwd_opt = Some(new_wt);
                }
                Err(e) => return api_error(StatusCode::CONFLICT, "refused", e.to_string()),
            }
        }
    }

    match SessionHandle::create(CreateSessionOpts {
        cwd: cwd_opt,
        no_project,
        interactive: true,
        web: true,
        ..Default::default()
    }) {
        Ok(mut handle) => {
            let user_cfg = UserConfig::load();
            if let Some(ref active_cid) = user_cfg.active_connection {
                handle
                    .config
                    .extra
                    .insert("connection_id".into(), Value::String(active_cid.clone()));
                let _ = handle.save_config();
            }
            let id = handle.id.clone();
            st.hub.insert(handle);
            json_ok(json!({ "id": id }))
        }
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "create_failed",
            e.to_string(),
        ),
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
    let remove = body
        .get("remove")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let canon = fs::canonicalize(path_str).unwrap_or_else(|_| PathBuf::from(path_str));
    if path_str.is_empty() || (!remove && !canon.is_dir()) {
        return api_error(
            StatusCode::NOT_FOUND,
            "not_found",
            "Project folder not found.",
        );
    }
    let key = canon.to_string_lossy().to_string();
    let mut cfg = match UserConfig::try_load() {
        Ok(cfg) => cfg,
        Err(e) => return api_error(StatusCode::CONFLICT, "refused", e.to_string()),
    };
    if remove {
        cfg.projects.remove(&key);
    } else {
        cfg.projects.entry(key.clone()).or_insert(Value::Null);
    }
    if let Err(e) = cfg.save() {
        return api_error(StatusCode::CONFLICT, "refused", e.to_string());
    }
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
    let mut cfg = match UserConfig::try_load() {
        Ok(cfg) => cfg,
        Err(e) => return api_error(StatusCode::CONFLICT, "refused", e.to_string()),
    };
    let key = body["key"].as_str().unwrap_or_default();
    let Some(value) = body.get("value") else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "bad_setting",
            "Missing setting value.",
        );
    };
    let text = value.as_str();
    match key {
        "web_theme" if value.is_null() || matches!(text, Some("light" | "dark" | "system")) => {
            cfg.web_theme = text.map(String::from);
        }
        "show_thinking" if value.is_null() || matches!(text, Some("titles" | "full" | "off")) => {
            cfg.show_thinking = text.map(String::from);
        }
        "notify" if value.is_null() || matches!(text, Some("bell" | "system" | "off")) => {
            cfg.notify = text.map(String::from);
        }
        "notify" if value.is_boolean() => {
            cfg.notify = Some(if value == true { "system" } else { "off" }.to_owned());
        }
        "progress_updates" if value.is_null() || value.is_boolean() => {
            cfg.progress_updates = value.as_bool()
        }
        "next_question" if value.is_null() || value.is_boolean() => {
            cfg.next_question = value.as_bool()
        }
        _ => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "bad_setting",
                "Invalid setting or value.",
            )
        }
    }
    if let Err(e) = cfg.save() {
        return api_error(StatusCode::CONFLICT, "refused", e.to_string());
    }
    json_ok(build_settings_json(&st, &st.launch_cwd))
}

async fn handle_login(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    let svc = body
        .get("service")
        .and_then(|s| s.as_str())
        .unwrap_or("openai");

    if svc == "chatgpt" && body.get("key").is_none() {
        {
            let mut guard = st.oauth_flow.lock().unwrap();
            if let Some(prev) = guard.take() {
                prev.cancel();
            }
        }
        let port = std::env::var("FREEHAND_OAUTH_PORT")
            .ok()
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or_else(|| ChatGptOAuthOptions::default().port);

        return match start_chatgpt_oauth_flow(ChatGptOAuthOptions {
            port,
            open_browser: false,
            ..Default::default()
        })
        .await
        {
            Ok(handle) => {
                let auth_url = handle.auth_url.clone();
                *st.oauth_flow.lock().unwrap() = Some(handle);
                json_ok(json!({
                    "signin": {
                        "url": auth_url,
                        "done": false,
                        "error": null,
                        "code": null,
                        "service": "chatgpt",
                    }
                }))
            }
            Err(e) => json_ok(json!({
                "signin": {
                    "url": null,
                    "done": false,
                    "error": e.to_string(),
                    "code": null,
                    "service": "chatgpt",
                }
            })),
        };
    }

    if let Some(key) = body.get("key").and_then(|k| k.as_str()) {
        if let Err(e) = save_service_api_key(svc, key) {
            return api_error(StatusCode::CONFLICT, "refused", e.to_string());
        }
        if body
            .get("default")
            .and_then(|d| d.as_bool())
            .unwrap_or(true)
        {
            if let Some(preset) = find_service(svc) {
                let mut cfg = UserConfig::load();
                cfg.provider = Some(preset.provider.into());
                cfg.api_base = Some(preset.api_base.into());
                cfg.api_key_env = preset.api_key_env.map(|s| s.into());
                cfg.model = Some(preset.default_model.into());
                let _ = cfg.save();
            }
        }
        return json_ok(build_settings_json(&st, &st.launch_cwd));
    }

    json_ok(json!({
        "signin": {
            "url": null,
            "code": null,
            "error": format!("API key required for '{svc}'."),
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
    json_ok(build_settings_json(&st, &st.launch_cwd))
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
        if svc == "chatgpt" {
            if let Some(h) = st.oauth_flow.lock().unwrap().take() {
                h.cancel();
            }
            let _ = logout_chatgpt_oauth(false).await;
        } else {
            let _ = remove_service_credential(svc);
        }
    }
    json_ok(build_settings_json(&st, &st.launch_cwd))
}

fn split_shell_words(input: &str) -> Result<Vec<String>, String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut token_started = false;

    for ch in input.chars() {
        if escaped {
            cur.push(ch);
            escaped = false;
            token_started = true;
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                cur.push(ch);
            }
            continue;
        }
        if in_double {
            if ch == '"' {
                in_double = false;
            } else if ch == '\\' {
                escaped = true;
            } else {
                cur.push(ch);
            }
            continue;
        }
        match ch {
            '\\' => {
                escaped = true;
                token_started = true;
            }
            '\'' => {
                in_single = true;
                token_started = true;
            }
            '"' => {
                in_double = true;
                token_started = true;
            }
            c if c.is_whitespace() => {
                if token_started {
                    words.push(std::mem::take(&mut cur));
                    token_started = false;
                }
            }
            c => {
                cur.push(c);
                token_started = true;
            }
        }
    }

    if in_single || in_double || escaped {
        return Err("Unclosed quote in command or environment line.".into());
    }
    if token_started {
        words.push(cur);
    }
    Ok(words)
}

fn parse_mcp_spec_from_body(body: &Value) -> Result<McpServerConfig, String> {
    let mut pairs: BTreeMap<String, String> = BTreeMap::new();
    if let Some(obj) = body.get("pairs").and_then(|v| v.as_object()) {
        for (k, v) in obj {
            if let Some(vs) = v.as_str() {
                pairs.insert(k.clone(), vs.to_string());
            }
        }
    }
    if let Some(pline) = body.get("pairs_line").and_then(|v| v.as_str()) {
        for entry in split_shell_words(pline)? {
            let Some((k, v)) = entry.split_once('=') else {
                return Err("Use NAME=VALUE for each entry.".into());
            };
            if k.is_empty() {
                return Err("Use NAME=VALUE for each entry.".into());
            }
            pairs.insert(k.to_string(), v.to_string());
        }
    }

    if let Some(url) = body
        .get("url")
        .and_then(|v| v.as_str())
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
    {
        if !(url.starts_with("http://") || url.starts_with("https://")) {
            return Err("MCP server URL must start with http:// or https://".into());
        }
        let mut headers = pairs;
        if let Some(h_obj) = body.get("headers").and_then(|v| v.as_object()) {
            for (k, v) in h_obj {
                if let Some(vs) = v.as_str() {
                    headers.insert(k.clone(), vs.to_string());
                }
            }
        }
        return Ok(McpServerConfig {
            url: Some(url.to_string()),
            headers,
            persistent: body
                .get("persistent")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            ..Default::default()
        });
    }

    let mut argv: Vec<String> = Vec::new();
    if let Some(cmdline) = body
        .get("command_line")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
    {
        argv = split_shell_words(cmdline)?;
    } else if let Some(arr) = body.get("argv").and_then(|v| v.as_array()) {
        for a in arr {
            if let Some(s) = a.as_str() {
                argv.push(s.to_string());
            }
        }
    } else if let Some(cmd) = body
        .get("command")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
    {
        argv.push(cmd.trim().to_string());
        if let Some(args_arr) = body.get("args").and_then(|v| v.as_array()) {
            for a in args_arr {
                if let Some(s) = a.as_str() {
                    argv.push(s.to_string());
                }
            }
        }
    }

    if argv.is_empty() {
        return Err("Give the command that starts the server, or its http(s) address.".into());
    }

    let mut env = pairs;
    if let Some(env_obj) = body.get("env").and_then(|v| v.as_object()) {
        for (k, v) in env_obj {
            if let Some(vs) = v.as_str() {
                env.insert(k.clone(), vs.to_string());
            }
        }
    }
    let cwd = body
        .get("cwd")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.to_string());

    Ok(McpServerConfig {
        command: Some(argv.remove(0)),
        args: argv,
        env,
        cwd,
        persistent: body
            .get("persistent")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        ..Default::default()
    })
}

async fn handle_mcp(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    let Some(name) = body.get("name").and_then(|n| n.as_str()) else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "missing_name",
            "Missing MCP server name.",
        );
    };

    if body
        .get("remove")
        .and_then(|r| r.as_bool())
        .unwrap_or(false)
    {
        if let Err(e) = remove_mcp_server(name) {
            return api_error(StatusCode::BAD_REQUEST, "bad_mcp", e.to_string());
        }
        return json_ok(build_settings_json(&st, &st.launch_cwd));
    }

    let spec = match parse_mcp_spec_from_body(&body) {
        Ok(s) => s,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "bad_mcp", msg),
    };
    if let Err(e) = add_mcp_server(name, spec) {
        return api_error(StatusCode::BAD_REQUEST, "bad_mcp", e.to_string());
    }
    json_ok(build_settings_json(&st, &st.launch_cwd))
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
    let mut text = body
        .get("text")
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let mode = body
        .get("mode")
        .and_then(|m| m.as_str())
        .unwrap_or("steer")
        .to_string();
    if !matches!(mode.as_str(), "steer" | "queue") {
        return api_error(
            StatusCode::BAD_REQUEST,
            "bad_mode",
            "Message mode must be steer or queue.",
        );
    }

    let mut image_data_urls = Vec::new();
    let mut new_images_to_persist = Vec::new();

    let uploads = body.get("images").and_then(Value::as_array);
    let pictures = body.get("pictures").and_then(Value::as_array);
    if uploads.map_or(0, Vec::len) + pictures.map_or(0, Vec::len) > MAX_ATTACHED_IMAGES {
        return api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "too_many_images",
            format!("At most {MAX_ATTACHED_IMAGES} images per message."),
        );
    }
    let budget = image_budget(
        ctrl.inner
            .lock()
            .unwrap()
            .session
            .config
            .extra
            .get("image_max_bytes"),
    );
    if let Some(arr) = uploads {
        for img in arr {
            let Some(raw_b64) = img.get("data").and_then(|d| d.as_str()) else {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "bad_image",
                    "An image could not be read.",
                );
            };
            let (bytes, data_url) = match decode_base64_image_payload(raw_b64) {
                Ok(pair) => pair,
                Err(_) => {
                    return api_error(
                        StatusCode::BAD_REQUEST,
                        "bad_image",
                        "An image could not be read.",
                    )
                }
            };
            if bytes.len() > budget {
                return api_error(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "image_too_large",
                    format!("Image exceeds the limit of {budget} bytes."),
                );
            }
            let orig_name = img
                .get("name")
                .and_then(|n| n.as_str())
                .unwrap_or("image")
                .to_string();
            image_data_urls.push(data_url);
            new_images_to_persist.push((orig_name, bytes));
        }
    }

    // Re-attach previously stored session pictures (e.g. after rewind + resubmit)
    if let Some(pics_arr) = pictures {
        let sess_dir = ctrl.inner.lock().unwrap().session.dir.clone();
        for pic_val in pics_arr {
            let Some(pic_name) = pic_val.as_str() else {
                return api_error(StatusCode::BAD_REQUEST, "bad_image", "Missing image name.");
            };
            let Some((bytes, mime)) = read_stored_picture(&sess_dir, pic_name, false) else {
                return api_error(
                    StatusCode::NOT_FOUND,
                    "not_found",
                    "An image of that message is no longer there.",
                );
            };
            if bytes.len() > budget {
                return api_error(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "image_too_large",
                    format!("Image exceeds the limit of {budget} bytes."),
                );
            }
            let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
            image_data_urls.push(format!("data:{mime};base64,{b64}"));
            new_images_to_persist.push((pic_name.to_string(), bytes));
        }
    }

    if text.is_empty() && image_data_urls.is_empty() {
        return api_error(StatusCode::CONFLICT, "refused", "The message is empty.");
    }
    if text.is_empty() {
        text = "(see the image)".into();
    }

    let result = ctrl.send_or_queue_with_images(text, mode, image_data_urls, new_images_to_persist);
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
    let share = body.get("share").and_then(|s| s.as_bool()).unwrap_or(true);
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
    ctrl.invalidate_suggestion();
    let (snaps, sess_dir, provider) = {
        let g = ctrl.inner.lock().unwrap();
        if g.busy {
            return api_error(
                StatusCode::CONFLICT,
                "refused",
                "Session is currently running",
            );
        }
        (
            SnapshotManager::new(
                &PathBuf::from(&g.session.config.workdir),
                &g.session.dir,
                &g.session.id,
            ),
            g.session.dir.clone(),
            g.session.config.provider.clone(),
        )
    };
    if st.hub.any_busy_in_workdir(&snaps.workdir, Some(&ctrl.id)) {
        return api_error(
            StatusCode::CONFLICT,
            "folder_busy",
            "Another conversation is working in this folder.",
        );
    }
    match snaps.undo(false) {
        Ok(outcome) => {
            if !outcome.files.is_empty() {
                if let Ok(mut tm) = TranscriptManager::load_or_init(&sess_dir) {
                    let list: Vec<&str> = outcome
                        .files
                        .iter()
                        .take(20)
                        .map(|f| f.path.as_str())
                        .collect();
                    let note = format!(
                        "[harness] the user undid the file changes made since their message \"{}\"; these files are back to their earlier state: {}.",
                        outcome.label,
                        list.join(", ")
                    );
                    tm.push_harness_note(&provider, &note);
                    let _ = tm.save(true);
                }
            }
            json_ok(json!({
                "label": outcome.label,
                "files": outcome.files,
                "state": ctrl.state_json(),
            }))
        }
        Err(e) => api_error(StatusCode::CONFLICT, "refused", e.to_string()),
    }
}

async fn handle_session_rewind(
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

    let Some(turn_n) = body.get("n").and_then(|v| v.as_u64()).map(|n| n as usize) else {
        return api_error(
            StatusCode::CONFLICT,
            "refused",
            "There is no such message to go back to.",
        );
    };
    let what = body.get("what").and_then(|v| v.as_str()).unwrap_or("");
    if !matches!(what, "conversation" | "code" | "both") {
        return api_error(
            StatusCode::CONFLICT,
            "refused",
            "There is no such message to go back to.",
        );
    }
    let force = body.get("force").and_then(|v| v.as_bool()).unwrap_or(false);
    let want_code = matches!(what, "code" | "both");
    let want_conv = matches!(what, "conversation" | "both");

    let (workdir, sess_dir, provider, messages) = {
        let g = ctrl.inner.lock().unwrap();
        if g.busy {
            return api_error(
                StatusCode::CONFLICT,
                "refused",
                "This waits until the model is done.",
            );
        }
        (
            PathBuf::from(&g.session.config.workdir),
            g.session.dir.clone(),
            g.session.config.provider.clone(),
            g.session.load_messages_index(),
        )
    };

    if turn_n >= messages.len() {
        return api_error(
            StatusCode::CONFLICT,
            "refused",
            "There is no such message to go back to.",
        );
    }

    if want_code && st.hub.any_busy_in_workdir(&workdir, Some(&ctrl.id)) {
        return api_error(
            StatusCode::CONFLICT,
            "folder_busy",
            "Another conversation is working in this folder. Uncheck 'Revert file changes' to undo the conversation only, or stop that conversation first.",
        );
    }

    // Capture original user message's stored pictures before rewinding journal
    let prior_history = build_rich_history(&sess_dir);
    let pictures: Vec<String> = prior_history
        .iter()
        .find(|ev| {
            ev.get("type").and_then(|t| t.as_str()) == Some("user")
                && ev.get("n").and_then(|n| n.as_u64()) == Some(turn_n as u64)
        })
        .and_then(|ev| ev.get("pictures").and_then(|p| p.as_array()))
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();

    let target_msg = &messages[turn_n];
    let snaps = SnapshotManager::new(&workdir, &sess_dir, &ctrl.id);

    let mut files_restored = 0usize;
    let mut overwritten: Vec<String> = Vec::new();

    if want_code {
        let target_commit = target_msg.commit.clone().filter(|c| !c.trim().is_empty());

        match target_commit {
            Some(ref commit) if snaps.disabled_reason.is_none() => {
                match snaps.rewind_code_to(commit, force) {
                    Ok(outcome) => {
                        files_restored = outcome.files.len();
                        overwritten = outcome.overwritten_conflicts;
                        if !want_conv && files_restored > 0 {
                            if let Ok(mut tm) = TranscriptManager::load_or_init(&sess_dir) {
                                let list: Vec<&str> = outcome
                                    .files
                                    .iter()
                                    .take(20)
                                    .map(|f| f.path.as_str())
                                    .collect();
                                let note = format!(
                                    "[harness] the user put the files back as they were before their message: {}.",
                                    list.join(", ")
                                );
                                tm.push_harness_note(&provider, &note);
                                let _ = tm.save(true);
                            }
                        }
                    }
                    Err(e) => {
                        return api_error(StatusCode::CONFLICT, "refused", e.to_string());
                    }
                }
            }
            _ => {
                return api_error(
                    StatusCode::CONFLICT,
                    "refused",
                    "No saved file checkpoint for this message.",
                );
            }
        }
    }

    let mut restored_text = String::new();
    if want_conv {
        let conv_res = {
            let mut g = ctrl.inner.lock().unwrap();
            g.session.rewind_conversation(turn_n)
        };
        match conv_res {
            Ok((prompt_txt, _)) => {
                restored_text = prompt_txt;
            }
            Err(e) => {
                return api_error(StatusCode::CONFLICT, "refused", e.to_string());
            }
        }
    }

    ctrl.invalidate_suggestion();
    let state_val = ctrl.state_json();
    let history = build_rich_history(&sess_dir);

    json_ok(json!({
        "text": restored_text,
        "files": files_restored,
        "conversation": want_conv,
        "overwritten": overwritten,
        "pictures": if want_conv { pictures } else { Vec::<String>::new() },
        "state": state_val,
        "history": history,
    }))
}

async fn handle_session_revert_files(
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
    let paths: Vec<String> = body
        .get("paths")
        .and_then(|p| p.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    if paths.is_empty() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "missing_paths",
            "Choose the files to put back.",
        );
    }

    ctrl.invalidate_suggestion();
    let (snaps, sess_dir, provider) = {
        let g = ctrl.inner.lock().unwrap();
        if g.busy {
            return api_error(
                StatusCode::CONFLICT,
                "refused",
                "This waits until the model is done.",
            );
        }
        (
            SnapshotManager::new(
                &PathBuf::from(&g.session.config.workdir),
                &g.session.dir,
                &g.session.id,
            ),
            g.session.dir.clone(),
            g.session.config.provider.clone(),
        )
    };

    if st.hub.any_busy_in_workdir(&snaps.workdir, Some(&ctrl.id)) {
        return api_error(
            StatusCode::CONFLICT,
            "folder_busy",
            "Another conversation is working in this folder.",
        );
    }
    match snaps.revert_specific_files(&paths) {
        Ok(outcome) => {
            if !outcome.files.is_empty() {
                if let Ok(mut tm) = TranscriptManager::load_or_init(&sess_dir) {
                    let list: Vec<&str> = outcome
                        .files
                        .iter()
                        .take(20)
                        .map(|f| f.path.as_str())
                        .collect();
                    let note = format!(
                        "[harness] the user undid the file changes made since their message \"{}\"; these files are back to their earlier state: {}.",
                        outcome.label,
                        list.join(", ")
                    );
                    tm.push_harness_note(&provider, &note);
                    let _ = tm.save(true);
                }
            }
            json_ok(json!({
                "label": outcome.label,
                "files": outcome.files,
                "state": ctrl.state_json(),
            }))
        }
        Err(e) => api_error(StatusCode::CONFLICT, "refused", e.to_string()),
    }
}

async fn handle_session_put_back(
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
    ctrl.invalidate_suggestion();
    let (snaps, sess_dir, provider) = {
        let g = ctrl.inner.lock().unwrap();
        if g.busy {
            return api_error(
                StatusCode::CONFLICT,
                "refused",
                "This waits until the model is done.",
            );
        }
        (
            SnapshotManager::new(
                &PathBuf::from(&g.session.config.workdir),
                &g.session.dir,
                &g.session.id,
            ),
            g.session.dir.clone(),
            g.session.config.provider.clone(),
        )
    };

    if st.hub.any_busy_in_workdir(&snaps.workdir, Some(&ctrl.id)) {
        return api_error(
            StatusCode::CONFLICT,
            "folder_busy",
            "Another conversation is working in this folder.",
        );
    }
    match snaps.put_back() {
        Ok(outcome) => {
            if !outcome.files.is_empty() {
                if let Ok(mut tm) = TranscriptManager::load_or_init(&sess_dir) {
                    let list: Vec<&str> = outcome
                        .files
                        .iter()
                        .take(20)
                        .map(|f| f.path.as_str())
                        .collect();
                    let note = format!(
                        "[harness] the user put back their own changes to these files: {}.",
                        list.join(", ")
                    );
                    tm.push_harness_note(&provider, &note);
                    let _ = tm.save(true);
                }
            }
            json_ok(json!({
                "label": outcome.label,
                "files": outcome.files,
                "state": ctrl.state_json(),
            }))
        }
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
            "archived" => {
                g.session.record.archived = on;
                if on {
                    g.session.record.pinned = false;
                }
            }
            _ => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "bad_flag",
                    "A session is pinned or archived.",
                );
            }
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
    body: Option<Json<Value>>,
) -> Response {
    if let Err(resp) = st.security.verify_post(&headers) {
        return resp;
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };
    let branch_turn = body
        .as_ref()
        .and_then(|Json(v)| v.get("n"))
        .and_then(|n| n.as_i64());

    let (forked, msgs_len) = {
        let g = ctrl.inner.lock().unwrap();
        if g.busy {
            return api_error(
                StatusCode::CONFLICT,
                "refused",
                "This waits until the model is done.",
            );
        }
        (g.session.fork(), g.session.load_messages_index().len())
    };
    match forked {
        Ok(mut new_sess) => {
            if let Some(n) = branch_turn {
                if n >= 0 && ((n as usize) + 1) < msgs_len {
                    let _ = new_sess.rewind_conversation((n as usize) + 1);
                }
            }
            let new_id = new_sess.id.clone();
            st.hub.insert(new_sess);
            json_ok(json!({ "id": new_id }))
        }
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "fork_failed",
            e.to_string(),
        ),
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
    if st.terminals.has_running_for_owner(&sid) {
        return api_error(
            StatusCode::CONFLICT,
            "refused",
            "Close this conversation's integrated terminals before deleting it.",
        );
    }
    let Ok(ctrl) = st.hub.get_or_load(&sid) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", "Session not found");
    };
    if ctrl.inner.lock().unwrap().busy {
        return api_error(
            StatusCode::CONFLICT,
            "busy",
            "Stop the current turn before deleting this session.",
        );
    }
    ctrl.invalidate_suggestion();
    if let Err(e) = trash_session(&sid) {
        return api_error(StatusCode::CONFLICT, "refused", e.to_string());
    }
    ctrl.emit(json!({ "type": "deleted" }));
    st.hub.remove(&sid);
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
        {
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
                "next_question" => {
                    if let Some(b) = body.get("value").and_then(|v| v.as_bool()) {
                        g.session
                            .config
                            .extra
                            .insert("next_question".into(), json!(b));
                        let mut ucfg = UserConfig::load();
                        ucfg.next_question = Some(b);
                        let _ = ucfg.save();
                    }
                }
                "compaction" => {
                    g.session.config.compaction = body.get("value").cloned();
                }
                _ => {}
            }
            let _ = g.session.save_config();
        }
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
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(200)
        .collect::<String>();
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
    let qid = body
        .get("queue_id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty());
    let removed = {
        let mut g = ctrl.inner.lock().unwrap();
        let pos = g.queue.iter().rposition(|m| match qid {
            Some(id) => m.id == id,
            None => body["text"] == m.text,
        });
        pos.and_then(|idx| g.queue.remove(idx))
    };
    let Some(removed) = removed else {
        return api_error(
            StatusCode::CONFLICT,
            "refused",
            "This message is no longer waiting.",
        );
    };
    let state_val = ctrl.state_json();
    ctrl.emit(json!({
        "type": "unqueued",
        "text": removed.text,
        "queue_id": removed.id,
        "state": state_val,
    }));
    json_ok(json!({ "state": state_val }))
}

async fn handle_session_suggestion(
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
    let turn = body.get("turn").and_then(|t| t.as_str()).unwrap_or("");
    let cancel = body
        .get("cancel")
        .and_then(|c| c.as_bool())
        .unwrap_or(false);
    json_ok(ctrl.request_or_cancel_suggestion(turn, cancel))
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
    let Some(raw_p) = body.get("path").and_then(|p| p.as_str()) else {
        return api_error(StatusCode::BAD_REQUEST, "missing_path", "Missing path");
    };
    let resolved = resolve_session_file(&ctrl, raw_p);
    if !resolved.is_file() {
        return api_error(StatusCode::NOT_FOUND, "not_found", "File not found");
    }
    let action = body
        .get("action")
        .and_then(|a| a.as_str())
        .unwrap_or("open");

    match action {
        "browser" => {
            if !is_html_file(&resolved) {
                return api_error(
                    StatusCode::UNSUPPORTED_MEDIA_TYPE,
                    "not_html",
                    "Open in browser is available for HTML pages.",
                );
            }
            let preview_url = match st.html_previews.preview_url(&resolved).await {
                Ok(u) => u,
                Err(e) => {
                    return api_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "preview_failed",
                        e.to_string(),
                    )
                }
            };
            let _ = open::that(&preview_url);
            json_ok(json!({ "ok": true, "url": preview_url }))
        }
        "editor" => {
            let wd = PathBuf::from(&ctrl.inner.lock().unwrap().session.config.workdir);
            let editor = body
                .get("editor")
                .and_then(|e| e.as_str())
                .unwrap_or("code");
            match open_in_editor(
                &wd,
                &json!({
                    "editor": editor,
                    "path": resolved.to_string_lossy(),
                }),
            ) {
                Ok(v) => json_ok(v),
                Err(e) => workbench_err_response(e),
            }
        }
        "reveal" => {
            #[cfg(target_os = "macos")]
            {
                let _ = StdCommand::new("/usr/bin/open")
                    .arg("-R")
                    .arg(&resolved)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
            #[cfg(not(target_os = "macos"))]
            {
                let dir = resolved.parent().unwrap_or(&resolved);
                let _ = open::that(dir);
            }
            json_ok(json!({ "ok": true }))
        }
        "preview" => {
            #[cfg(target_os = "macos")]
            {
                let _ = StdCommand::new("/usr/bin/open")
                    .args(["-a", "Preview"])
                    .arg(&resolved)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = open::that(&resolved);
            }
            json_ok(json!({ "ok": true }))
        }
        "open" => {
            let _ = open::that(&resolved);
            json_ok(json!({ "ok": true }))
        }
        _ => api_error(
            StatusCode::BAD_REQUEST,
            "bad_action",
            "Unknown file action.",
        ),
    }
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
        return api_error(
            StatusCode::NOT_FOUND,
            "no_desktop",
            "Not running in desktop mode",
        );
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
    resp.headers_mut()
        .insert("X-Accel-Buffering", HeaderValue::from_static("no"));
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
        return api_error(
            StatusCode::NOT_FOUND,
            "no_desktop",
            "Not running in desktop mode",
        );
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
            let title = body
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or("Freehand");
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
            "message": format!(
                "Freehand Rust + Tauri v{}. Check for updates at https://github.com/Sinka-ai/FreeHand/releases/latest",
                VERSION
            )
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

pub fn curated_models_for_provider(provider: &str, current: &str) -> Vec<String> {
    let mut list: Vec<String> = match provider {
        "anthropic" | "azure-claude" | "vertex-claude" => vec![
            "claude-opus-5-5".into(),
            "claude-sonnet-5-5".into(),
            "claude-fable-5-2".into(),
            "claude-opus-4-5".into(),
            "claude-sonnet-4-5".into(),
            "claude-3-7-sonnet-latest".into(),
        ],
        "openai-responses" | "azure" => vec![
            "gpt-6.3-astra".into(),
            "gpt-6.2-astra".into(),
            "gpt-6.2-sol".into(),
            "gpt-6.1-sol".into(),
            "gpt-6.1-terra".into(),
            "gpt-6-astra".into(),
            "gpt-6-sol".into(),
            "gpt-6-luna".into(),
            "gpt-5.6-sol".into(),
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
    list.retain(|m| !m.is_empty());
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

fn resolve_workbench_dir_from_body(st: &AppState, body: &Value) -> PathBuf {
    if let Some(folder) = body
        .get("folder")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        return PathBuf::from(folder);
    }
    if let Some(sid) = body
        .get("session")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        if let Ok(ctrl) = st.hub.get_or_load(sid) {
            return PathBuf::from(&ctrl.inner.lock().unwrap().session.config.workdir);
        }
    }
    st.launch_cwd.clone()
}

fn resolve_workbench_project(st: &AppState, q: &HashMap<String, String>) -> Option<String> {
    if let Some(sid) = q.get("session").filter(|s| !s.is_empty()) {
        if let Ok(ctrl) = st.hub.get_or_load(sid) {
            return ctrl.inner.lock().unwrap().session.record.project.clone();
        }
    }
    if let Some(folder) = q.get("folder").filter(|s| !s.is_empty()) {
        let p = PathBuf::from(folder);
        let canon = fs::canonicalize(&p).unwrap_or(p);
        let proj = find_git_root(&canon).unwrap_or(canon);
        return Some(proj.to_string_lossy().to_string());
    }
    let proj = find_git_root(&st.launch_cwd).unwrap_or_else(|| st.launch_cwd.clone());
    Some(proj.to_string_lossy().to_string())
}

fn resolve_workbench_project_from_body(st: &AppState, body: &Value) -> Option<String> {
    if let Some(sid) = body
        .get("session")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        if let Ok(ctrl) = st.hub.get_or_load(sid) {
            return ctrl.inner.lock().unwrap().session.record.project.clone();
        }
    }
    if let Some(folder) = body
        .get("folder")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        let p = PathBuf::from(folder);
        let canon = fs::canonicalize(&p).unwrap_or(p);
        let proj = find_git_root(&canon).unwrap_or(canon);
        return Some(proj.to_string_lossy().to_string());
    }
    None
}

fn resolve_session_file(ctrl: &SessionController, raw_path: &str) -> PathBuf {
    let stripped = raw_path
        .strip_prefix("file://localhost")
        .or_else(|| raw_path.strip_prefix("file://"))
        .unwrap_or(raw_path);
    let decoded = urlencoding::decode(stripped)
        .map(|c| c.into_owned())
        .unwrap_or_else(|_| stripped.to_string());
    let p = PathBuf::from(&decoded);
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
