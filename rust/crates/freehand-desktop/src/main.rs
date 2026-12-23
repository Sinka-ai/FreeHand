#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(voice_input)]
mod voice;

use base64::Engine;
use freehand_core::config::{freehand_home, write_atomic_0600};
use freehand_web::routes::AppState;
use freehand_web::sqlite_state::WorkbenchStateStore;
use freehand_web::workbench::DesktopBridge;
use freehand_web::{start_web_server, WebServerOptions};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tauri::http::{header::CONTENT_TYPE, Response as HttpResponse, StatusCode};
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem, Submenu};
#[cfg(not(target_os = "macos"))]
use tauri::UserAttentionType;
use tauri::{
    AppHandle, Emitter, EventTarget, LogicalPosition, LogicalSize, Manager, State, WebviewUrl,
    WebviewWindow, WebviewWindowBuilder, WindowEvent,
};
use tokio::sync::broadcast;

const NOTICE_HTML_RAW: &str = include_str!("../../../../desktop/notice.html");
const _: &str = include_str!("../../../../desktop/notice.js");
const NOTICE_SOUND_JS: &str = include_str!("../../../../desktop/notice-sound.js");
const NOTICE_ICON_PNG: &[u8] = include_bytes!("../../../../desktop/build/icon.png");

const NOTICE_WIDTH: f64 = 384.0;
const NOTICE_HEIGHT: f64 = 320.0;
const NOTICE_GAP: f64 = 6.0;
const INLINE_FILE_MAX_BYTES: u64 = 16_000_000;
#[cfg(target_os = "macos")]
const THUMBNAIL_MAX_BYTES: u64 = 64_000_000;

const ALLOWED_SHORTCUT_KEYS: &[&str] = &[
    "new", "switcher", "settings", "sidebar", "files", "git", "terminal", "tasks", "health",
    "panel",
];

const RESERVED_SHORTCUT_VALUES: &[&str] = &[
    "Mod+Q", "Mod+W", "Mod+R", "Mod+L", "Mod+T", "Mod+C", "Mod+V", "Mod+X", "Mod+Z", "Mod+A",
];

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct WindowBounds {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y: Option<f64>,
    pub width: f64,
    pub height: f64,
    #[serde(default)]
    pub maximized: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct DesktopPersistedState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub folder: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<WindowBounds>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub shortcuts: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PickedFilePayload {
    pub path: String,
    pub name: String,
    pub size: u64,
    pub mime: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data_b64: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct NoticeLookPayload {
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub dark: bool,
    #[serde(default)]
    pub lang: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct NoticeCardPayload {
    pub title: String,
    pub body: String,
    pub id: String,
    pub ok: bool,
    pub dark: bool,
    pub lang: String,
}

#[derive(Clone)]
struct DesktopAppContext {
    bridge: Arc<TauriDesktopBridge>,
    srv_state: Arc<AppState>,
    boot_url: url::Url,
}

struct TauriDesktopBridge {
    app: Mutex<Option<AppHandle>>,
    state_path: PathBuf,
    recovery_path: PathBuf,
    persisted: Mutex<DesktopPersistedState>,
    recovery: Mutex<Map<String, Value>>,
    cmd_tx: broadcast::Sender<Value>,
    cmd_seq: AtomicU64,
    bounds_save_gen: AtomicU64,
    unseen_turns: AtomicUsize,
    notice_ready: AtomicBool,
    pending_notices: Mutex<Vec<NoticeCardPayload>>,
}

impl TauriDesktopBridge {
    fn new() -> Arc<Self> {
        let home = freehand_home();
        let state_path = home.join("desktop_state.json");
        let recovery_path = home.join("draft-recovery.json");

        let persisted: DesktopPersistedState = fs::read_to_string(&state_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        let recovery: Map<String, Value> = fs::read_to_string(&recovery_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

        let (cmd_tx, _) = broadcast::channel(64);
        Arc::new(Self {
            app: Mutex::new(None),
            state_path,
            recovery_path,
            persisted: Mutex::new(persisted),
            recovery: Mutex::new(recovery),
            cmd_tx,
            cmd_seq: AtomicU64::new(0),
            bounds_save_gen: AtomicU64::new(0),
            unseen_turns: AtomicUsize::new(0),
            notice_ready: AtomicBool::new(false),
            pending_notices: Mutex::new(Vec::new()),
        })
    }

    fn set_app_handle(&self, handle: AppHandle) {
        *self.app.lock().unwrap() = Some(handle);
    }

    fn app_handle(&self) -> Option<AppHandle> {
        self.app.lock().unwrap().clone()
    }

    fn emit_menu_command(&self, name: &str, value: Value) {
        let seq = self.cmd_seq.fetch_add(1, Ordering::SeqCst) + 1;
        let payload = json!({
            "seq": seq,
            "name": name,
            "value": value,
        });
        let _ = self.cmd_tx.send(payload.clone());
        if let Some(app) = self.app_handle() {
            let _ = app.emit_to(
                EventTarget::webview_window("main"),
                "freehand://command",
                payload,
            );
        }
    }

    fn save_persisted(&self) {
        let snap = self.persisted.lock().unwrap().clone();
        if let Ok(bytes) = serde_json::to_vec_pretty(&snap) {
            let _ = write_atomic_0600(&self.state_path, &bytes);
        }
    }

    fn schedule_persisted_flush(self: &Arc<Self>) {
        let gen = self.bounds_save_gen.fetch_add(1, Ordering::SeqCst) + 1;
        let this = Arc::clone(self);
        tauri::async_runtime::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
            if this.bounds_save_gen.load(Ordering::SeqCst) == gen {
                this.save_persisted();
            }
        });
    }

    fn capture_window_bounds(&self, win: &WebviewWindow, flush_now: bool) -> bool {
        if win.is_minimized().unwrap_or(false) || win.is_fullscreen().unwrap_or(false) {
            return false;
        }
        let maximized = win.is_maximized().unwrap_or(false);
        let scale = win.scale_factor().unwrap_or(1.0).max(1.0);
        let Ok(inner_phys) = win.inner_size() else {
            return false;
        };
        let inner_log = inner_phys.to_logical::<f64>(scale);
        let pos_log = win
            .outer_position()
            .ok()
            .map(|p| p.to_logical::<f64>(scale));

        {
            let mut persisted = self.persisted.lock().unwrap();
            if maximized {
                if let Some(ref mut prev) = persisted.bounds {
                    prev.maximized = true;
                } else {
                    persisted.bounds = Some(WindowBounds {
                        x: pos_log.map(|p| p.x.round()),
                        y: pos_log.map(|p| p.y.round()),
                        width: inner_log.width.round().max(420.0),
                        height: inner_log.height.round().max(480.0),
                        maximized: true,
                    });
                }
            } else if inner_log.width >= 300.0 && inner_log.height >= 300.0 {
                persisted.bounds = Some(WindowBounds {
                    x: pos_log.map(|p| p.x.round()),
                    y: pos_log.map(|p| p.y.round()),
                    width: inner_log.width.round().max(420.0),
                    height: inner_log.height.round().max(480.0),
                    maximized: false,
                });
            }
        }

        if flush_now {
            self.bounds_save_gen.fetch_add(1, Ordering::SeqCst);
            self.save_persisted();
        }
        true
    }

    fn record_unseen_turn_if_unfocused(&self) {
        let Some(app) = self.app_handle() else {
            return;
        };
        let unseen_ptr_app = app.clone();
        let _ = app.run_on_main_thread(move || {
            let Some(win) = unseen_ptr_app.get_webview_window("main") else {
                return;
            };
            if win.is_focused().unwrap_or(false) {
                return;
            }
            if let Some(ctx) = unseen_ptr_app.try_state::<DesktopAppContext>() {
                let count = ctx.bridge.unseen_turns.fetch_add(1, Ordering::SeqCst) + 1;
                apply_unseen_badge(&win, count);
            }
        });
    }

    fn clear_unseen_and_notices(&self) {
        self.unseen_turns.store(0, Ordering::SeqCst);
        self.pending_notices.lock().unwrap().clear();
        let Some(app) = self.app_handle() else {
            return;
        };
        let _ = app.emit_to(
            EventTarget::webview_window("notice"),
            "freehand://notice-clear",
            json!({}),
        );
        let app_clone = app.clone();
        let _ = app.run_on_main_thread(move || {
            if let Some(win) = app_clone.get_webview_window("main") {
                clear_unseen_badge(&win);
            }
        });
    }

    fn show_floating_notice(&self, note: NoticeCardPayload) {
        let Some(app) = self.app_handle() else {
            return;
        };
        let app_clone = app.clone();
        let _ = app.run_on_main_thread(move || {
            let Some(main_win) = app_clone.get_webview_window("main") else {
                return;
            };
            if main_win.is_focused().unwrap_or(false) {
                return;
            }
            let Some(ctx) = app_clone.try_state::<DesktopAppContext>() else {
                return;
            };
            let count = ctx.bridge.unseen_turns.fetch_add(1, Ordering::SeqCst) + 1;
            apply_unseen_badge(&main_win, count);

            if app_clone.get_webview_window("notice").is_none() {
                ctx.bridge.notice_ready.store(false, Ordering::SeqCst);
                let _ = create_notice_window(&app_clone);
            }

            if ctx.bridge.notice_ready.load(Ordering::SeqCst) {
                let _ = app_clone.emit_to(
                    EventTarget::webview_window("notice"),
                    "freehand://notice",
                    &note,
                );
            } else {
                ctx.bridge.pending_notices.lock().unwrap().push(note);
            }
        });
    }

    fn save_recovery_changes(&self, changes: &Map<String, Value>) -> Result<(), String> {
        let mut current = self.recovery.lock().unwrap();
        let mut rec = current.clone();
        for (key, value) in changes {
            if !is_allowed_recovery_key(key) || key.len() > 200 {
                return Err("Invalid UI preference key".to_string());
            }
            if let Some(incoming_obj) = value.as_object() {
                let mut merged = rec
                    .get(key)
                    .and_then(|existing| existing.as_object())
                    .cloned()
                    .unwrap_or_default();
                for (sub_k, sub_v) in incoming_obj {
                    merged.insert(sub_k.clone(), sub_v.clone());
                }
                rec.insert(key.clone(), Value::Object(merged));
            } else {
                rec.insert(key.clone(), value.clone());
            }
        }
        let bytes = serde_json::to_vec(&rec).map_err(|e| e.to_string())?;
        if bytes.len() > 96_000_000 {
            return Err("Draft recovery storage exceeds 96 MB".to_string());
        }
        write_atomic_0600(&self.recovery_path, &bytes).map_err(|e| e.to_string())?;
        *current = rec;
        Ok(())
    }

    fn ack_recovery_changes(&self, changes: &Map<String, Value>) {
        let mut rec = self.recovery.lock().unwrap();
        for (key, value) in changes {
            if let Some(ack_obj) = value.as_object() {
                let mut empty_after = false;
                if let Some(Value::Object(ref mut existing_obj)) = rec.get_mut(key) {
                    for (part, entry) in ack_obj {
                        if existing_obj.get(part) == Some(entry) {
                            existing_obj.remove(part);
                        }
                    }
                    empty_after = existing_obj.is_empty();
                }
                if empty_after {
                    rec.remove(key);
                }
            } else if rec.get(key) == Some(value) {
                rec.remove(key);
            }
        }
        if rec.is_empty() {
            let _ = fs::remove_file(&self.recovery_path);
        } else if let Ok(bytes) = serde_json::to_vec(&*rec) {
            let _ = write_atomic_0600(&self.recovery_path, &bytes);
        }
    }

    fn replay_recovery_into(&self, store: &WorkbenchStateStore) {
        let snapshot = self.recovery.lock().unwrap().clone();
        if !snapshot.is_empty() && store.try_apply_changes(&snapshot, None, None).is_ok() {
            self.ack_recovery_changes(&snapshot);
        }
    }
}

fn is_allowed_recovery_key(key: &str) -> bool {
    key.starts_with("freehand.")
        || matches!(
            key,
            "folded" | "next" | "theme" | "sidebar" | "drawer" | "codeWrap" | "wide" | "noside"
        )
}

fn apply_unseen_badge(win: &WebviewWindow, count: usize) {
    #[cfg(target_os = "macos")]
    {
        let _ = win.set_badge_label(Some(count.to_string()));
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = win.set_badge_count(Some(count as i64));
        let _ = win.request_user_attention(Some(UserAttentionType::Informational));
    }
}

fn clear_unseen_badge(win: &WebviewWindow) {
    #[cfg(target_os = "macos")]
    {
        let _ = win.set_badge_label(None);
    }
    let _ = win.set_badge_count(None);
    let _ = win.request_user_attention(None);
}

impl DesktopBridge for TauriDesktopBridge {
    fn pick_folder(&self) -> Option<String> {
        let start_dir = self
            .last_folder()
            .map(PathBuf::from)
            .or_else(|| std::env::current_dir().ok());
        let mut dlg = rfd::FileDialog::new().set_title("Open Project Folder");
        if let Some(d) = start_dir {
            if d.is_dir() {
                dlg = dlg.set_directory(d);
            }
        }
        let picked = dlg.pick_folder()?;
        let path_str = picked.to_string_lossy().to_string();
        self.remember_folder(Some(path_str.clone()));
        Some(path_str)
    }

    fn last_folder(&self) -> Option<String> {
        let g = self.persisted.lock().unwrap();
        g.folder.as_ref().filter(|p| Path::new(p).is_dir()).cloned()
    }

    fn remember_folder(&self, folder: Option<String>) {
        let valid = folder.filter(|p| Path::new(p).is_dir());
        self.persisted.lock().unwrap().folder = valid;
        self.save_persisted();
    }

    fn save_as(&self, default_name: &str) -> Option<String> {
        let fname = Path::new(default_name)
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "artifact".into());
        let mut dlg = rfd::FileDialog::new().set_file_name(fname);
        if let Some(dir) = self.last_folder().map(PathBuf::from) {
            if dir.is_dir() {
                dlg = dlg.set_directory(dir);
            }
        }
        dlg.save_file().map(|p| p.to_string_lossy().to_string())
    }

    fn start_dragging(&self) {
        let Some(app) = self.app_handle() else {
            return;
        };
        let app_clone = app.clone();
        let _ = app.run_on_main_thread(move || {
            if let Some(win) = app_clone.get_webview_window("main") {
                let _ = win.start_dragging();
            }
        });
    }

    fn attention(&self) {
        self.record_unseen_turn_if_unfocused();
    }

    fn focus_window(&self) {
        let Some(app) = self.app_handle() else {
            return;
        };
        let app_clone = app.clone();
        let _ = app.run_on_main_thread(move || {
            if let Some(win) = app_clone.get_webview_window("main") {
                let _ = win.unminimize();
                let _ = win.show();
                let _ = win.set_focus();
                clear_unseen_badge(&win);
            }
        });
        self.clear_unseen_and_notices();
    }

    fn notify(&self, title: &str, body: &str, session_id: &str) {
        let note = sanitize_notice_payload(
            title,
            body,
            session_id,
            NoticeLookPayload {
                ok: body == "The model is done.",
                dark: true,
                lang: "en".to_string(),
            },
        );
        self.show_floating_notice(note);
    }

    fn save_ui_recovery(&self, payload: &Value) {
        if let Some(changes) = payload.get("changes").and_then(|c| c.as_object()) {
            let _ = self.save_recovery_changes(changes);
        }
    }

    fn ack_ui_recovery(&self, payload: &Value) {
        if let Some(changes) = payload.get("changes").and_then(|c| c.as_object()) {
            self.ack_recovery_changes(changes);
        }
    }

    fn subscribe_commands(&self) -> broadcast::Receiver<Value> {
        self.cmd_tx.subscribe()
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

fn sanitize_notice_payload(
    title: &str,
    body: &str,
    session_id: &str,
    look: NoticeLookPayload,
) -> NoticeCardPayload {
    let clean_title = if title.trim().is_empty() {
        "Freehand".to_string()
    } else {
        truncate_chars(title, 200)
    };
    let clean_lang = if look.lang.trim().is_empty() {
        "en".to_string()
    } else {
        truncate_chars(&look.lang, 16)
    };
    NoticeCardPayload {
        title: clean_title,
        body: truncate_chars(body, 500),
        id: truncate_chars(session_id, 200),
        ok: look.ok,
        dark: look.dark,
        lang: clean_lang,
    }
}

fn guess_mime_for_path(path: &Path) -> String {
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();

    match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "svg" => "image/svg+xml",
        "bmp" => "image/bmp",
        "ico" => "image/x-icon",
        "avif" => "image/avif",
        "heic" | "heif" => "image/heic",
        "tif" | "tiff" => "image/tiff",
        "pdf" => "application/pdf",
        "json" | "jsonl" => "application/json",
        "xml" => "application/xml",
        "yaml" | "yml" => "application/x-yaml",
        "toml" => "application/toml",
        "js" | "mjs" | "cjs" | "jsx" => "text/javascript",
        "ts" | "tsx" => "application/typescript",
        "html" | "htm" => "text/html",
        "css" | "scss" | "less" => "text/css",
        "csv" => "text/csv",
        "tsv" => "text/tab-separated-values",
        "md" | "markdown" => "text/markdown",
        "sh" | "bash" | "zsh" | "fish" => "application/x-sh",
        "sql" => "application/sql",
        "txt" | "log" | "rst" | "ini" | "cfg" | "conf" | "env" | "py" | "rb" | "go" | "rs"
        | "java" | "kt" | "kts" | "swift" | "c" | "h" | "cc" | "cpp" | "hpp" | "cs" | "m"
        | "mm" | "php" | "pl" | "lua" | "r" | "ps1" | "bat" | "vue" | "svelte" | "tex" | "bib"
        | "diff" | "patch" | "proto" | "graphql" | "gradle" | "make" | "mk" | "cmake"
        | "dockerfile" | "gitignore" | "lock" => "text/plain",
        "doc" => "application/msword",
        "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "xls" => "application/vnd.ms-excel",
        "xlsx" => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "ppt" => "application/vnd.ms-powerpoint",
        "pptx" => "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "odt" => "application/vnd.oasis.opendocument.text",
        "ods" => "application/vnd.oasis.opendocument.spreadsheet",
        "odp" => "application/vnd.oasis.opendocument.presentation",
        "zip" => "application/zip",
        _ => {
            if matches!(
                file_name.to_ascii_lowercase().as_str(),
                "makefile" | "dockerfile" | "license" | "readme" | "gemfile" | "procfile"
            ) {
                "text/plain"
            } else {
                "application/octet-stream"
            }
        }
    }
    .to_string()
}

fn inspect_local_path(path: &Path) -> Option<PickedFilePayload> {
    let meta = fs::metadata(path).ok()?;
    let abs = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let path_str = abs.to_string_lossy().to_string();
    let name = path
        .file_name()
        .or_else(|| abs.file_name())
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| path_str.clone());

    if meta.is_file() {
        let size = meta.len();
        let mime = guess_mime_for_path(path);
        let data_b64 = if size <= INLINE_FILE_MAX_BYTES {
            fs::read(path)
                .ok()
                .map(|bytes| base64::engine::general_purpose::STANDARD.encode(bytes))
        } else {
            None
        };
        Some(PickedFilePayload {
            path: path_str,
            name,
            size,
            mime,
            data_b64,
        })
    } else if meta.is_dir() {
        Some(PickedFilePayload {
            path: path_str,
            name,
            size: 0,
            mime: String::new(),
            data_b64: None,
        })
    } else {
        None
    }
}

fn is_valid_shortcut_combo(combo: &str) -> bool {
    if !combo.contains('+') || RESERVED_SHORTCUT_VALUES.contains(&combo) {
        return false;
    }
    let mut rest = combo;
    let mut has_mod = false;
    if let Some(after) = rest.strip_prefix("Mod+") {
        rest = after;
        has_mod = true;
    }
    if let Some(after) = rest.strip_prefix("Alt+") {
        rest = after;
        has_mod = true;
    }
    if let Some(after) = rest.strip_prefix("Shift+") {
        rest = after;
        has_mod = true;
    }
    if !has_mod || rest.len() != 1 {
        return false;
    }
    let ch = rest.as_bytes()[0];
    matches!(
        ch,
        b'A'..=b'Z' | b'0'..=b'9' | b',' | b'.' | b'/' | b';' | b'`' | b'=' | b'-'
    )
}

fn validate_shortcuts_map(keys: &BTreeMap<String, String>) -> Result<(), String> {
    let mut seen_values = HashSet::with_capacity(keys.len());
    for (k, v) in keys {
        if !ALLOWED_SHORTCUT_KEYS.contains(&k.as_str()) {
            return Err("Invalid or conflicting shortcut".to_string());
        }
        if !is_valid_shortcut_combo(v) || !seen_values.insert(v.as_str()) {
            return Err("Invalid or conflicting shortcut".to_string());
        }
    }
    Ok(())
}

#[tauri::command]
async fn desktop_pick_files(
    ctx: State<'_, DesktopAppContext>,
) -> Result<Vec<PickedFilePayload>, String> {
    let start_dir = ctx
        .bridge
        .last_folder()
        .map(PathBuf::from)
        .or_else(|| std::env::current_dir().ok());

    tokio::task::spawn_blocking(move || {
        let mut dlg = rfd::FileDialog::new();
        if let Some(d) = start_dir {
            if d.is_dir() {
                dlg = dlg.set_directory(d);
            }
        }
        let Some(files) = dlg.pick_files() else {
            return Vec::new();
        };
        files
            .into_iter()
            .filter_map(|p| inspect_local_path(&p))
            .collect()
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
async fn desktop_stat_paths(paths: Vec<String>) -> Result<Vec<PickedFilePayload>, String> {
    tokio::task::spawn_blocking(move || {
        paths
            .into_iter()
            .filter_map(|raw| {
                if raw.is_empty() || raw.contains('\0') {
                    return None;
                }
                inspect_local_path(Path::new(&raw))
            })
            .collect()
    })
    .await
    .map_err(|e| e.to_string())
}

#[cfg(target_os = "macos")]
fn is_thumbnailable_document(path_str: &str) -> bool {
    if path_str.is_empty()
        || path_str.contains('\0')
        || path_str.starts_with("\\\\")
        || path_str.starts_with("//")
    {
        return false;
    }
    let path = Path::new(path_str);
    if !path.is_absolute() {
        return false;
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    matches!(
        ext.as_str(),
        "pdf"
            | "xls"
            | "xlsx"
            | "ods"
            | "doc"
            | "docx"
            | "odt"
            | "ppt"
            | "pptx"
            | "odp"
            | "pages"
            | "numbers"
            | "key"
            | "rtf"
    )
}

#[tauri::command]
async fn desktop_thumbnail_for(path: String) -> Result<String, String> {
    #[cfg(target_os = "macos")]
    {
        use std::process::Stdio;
        use tokio::process::Command as TokioCommand;

        if !is_thumbnailable_document(&path) {
            return Ok(String::new());
        }
        let pb = PathBuf::from(&path);
        let Ok(meta) = tokio::fs::metadata(&pb).await else {
            return Ok(String::new());
        };
        if !meta.is_file() || meta.len() == 0 || meta.len() > THUMBNAIL_MAX_BYTES {
            return Ok(String::new());
        }
        let Ok(tmp) = tempfile::tempdir() else {
            return Ok(String::new());
        };

        let mut child = match TokioCommand::new("qlmanage")
            .args(["-t", "-s", "320", "-o"])
            .arg(tmp.path())
            .arg(&pb)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
        {
            Ok(c) => c,
            Err(_) => return Ok(String::new()),
        };

        match tokio::time::timeout(std::time::Duration::from_secs(4), child.wait()).await {
            Ok(Ok(_status)) => {}
            _ => {
                let _ = child.kill().await;
                return Ok(String::new());
            }
        }

        let tmp_dir = tmp.path().to_path_buf();
        let png_bytes = tokio::task::spawn_blocking(move || -> Option<Vec<u8>> {
            let entries = fs::read_dir(&tmp_dir).ok()?;
            for entry in entries.flatten() {
                let p = entry.path();
                let is_png = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("png"))
                    .unwrap_or(false);
                if is_png && p.is_file() {
                    if let Ok(bytes) = fs::read(&p) {
                        if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
                            return Some(bytes);
                        }
                    }
                }
            }
            None
        })
        .await
        .ok()
        .flatten();

        if let Some(bytes) = png_bytes {
            let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
            return Ok(format!("data:image/png;base64,{b64}"));
        }
        Ok(String::new())
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = path;
        Ok(String::new())
    }
}

#[tauri::command]
async fn desktop_set_shortcuts(
    keys: BTreeMap<String, String>,
    app: AppHandle,
    ctx: State<'_, DesktopAppContext>,
) -> Result<(), String> {
    validate_shortcuts_map(&keys)?;
    {
        let mut persisted = ctx.bridge.persisted.lock().unwrap();
        persisted.shortcuts = keys.clone();
    }
    ctx.bridge.save_persisted();

    let (tx, rx) = tokio::sync::oneshot::channel::<Result<(), String>>();
    let app_clone = app.clone();
    app.run_on_main_thread(move || {
        let res = rebuild_native_menu(&app_clone, &keys).map_err(|e| e.to_string());
        let _ = tx.send(res);
    })
    .map_err(|e| e.to_string())?;

    rx.await.map_err(|e| e.to_string())?
}

#[tauri::command]
async fn desktop_notify(
    title: String,
    body: String,
    id: String,
    look: Option<NoticeLookPayload>,
    ctx: State<'_, DesktopAppContext>,
) -> Result<(), String> {
    let note = sanitize_notice_payload(&title, &body, &id, look.unwrap_or_default());
    ctx.bridge.show_floating_notice(note);
    Ok(())
}

#[tauri::command]
async fn desktop_restart_service(
    hash: Option<String>,
    app: AppHandle,
    ctx: State<'_, DesktopAppContext>,
) -> Result<Value, String> {
    ctx.bridge
        .replay_recovery_into(&ctx.srv_state.workbench_state);

    let mut reload_url = ctx.boot_url.clone();
    let fragment = hash
        .map(|h| h.trim_start_matches('#').to_string())
        .filter(|h| !h.is_empty());

    let app_clone = app.clone();
    app.run_on_main_thread(move || {
        if let Some(win) = app_clone.get_webview_window("main") {
            let final_frag = fragment.or_else(|| {
                win.url()
                    .ok()
                    .and_then(|u| u.fragment().map(|f| f.to_string()))
                    .filter(|f| !f.is_empty())
            });
            reload_url.set_fragment(final_frag.as_deref());
            let _ = win.navigate(reload_url);
        }
    })
    .map_err(|e| e.to_string())?;

    Ok(json!({ "ok": true }))
}

#[tauri::command]
async fn notice_ready(ctx: State<'_, DesktopAppContext>) -> Result<Vec<NoticeCardPayload>, String> {
    ctx.bridge.notice_ready.store(true, Ordering::SeqCst);
    let queued = std::mem::take(&mut *ctx.bridge.pending_notices.lock().unwrap());
    Ok(queued)
}

#[tauri::command]
async fn notice_resize(height: f64, app: AppHandle) -> Result<(), String> {
    let app_clone = app.clone();
    app.run_on_main_thread(move || {
        let Some(notice_win) = app_clone.get_webview_window("notice") else {
            return;
        };
        if height <= 0.0 {
            let _ = notice_win.hide();
            return;
        }
        if !notice_win.is_visible().unwrap_or(false) {
            place_notice_window(&app_clone, &notice_win);
            let _ = notice_win.show();
        }
    })
    .map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
async fn notice_open(
    id: String,
    app: AppHandle,
    ctx: State<'_, DesktopAppContext>,
) -> Result<(), String> {
    ctx.bridge.unseen_turns.store(0, Ordering::SeqCst);
    let app_clone = app.clone();
    app.run_on_main_thread(move || {
        if let Some(win) = app_clone.get_webview_window("main") {
            let _ = win.unminimize();
            let _ = win.show();
            let _ = win.set_focus();
            clear_unseen_badge(&win);
        }
    })
    .map_err(|e| e.to_string())?;

    if !id.is_empty() {
        ctx.bridge.emit_menu_command("session", json!(id));
    }
    Ok(())
}

#[tauri::command]
async fn notice_pointer(over: bool) -> Result<(), String> {
    let _ = over;
    Ok(())
}

fn render_notice_html() -> String {
    NOTICE_HTML_RAW.replacen(
        "default-src 'none'; style-src 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src file: data:",
        "default-src 'none'; connect-src 'self' ipc: http://ipc.localhost; style-src 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self' file: data:",
        1,
    )
}

fn handle_notice_protocol_request(req: tauri::http::Request<Vec<u8>>) -> HttpResponse<Vec<u8>> {
    let raw_path = req.uri().path();
    let (status, content_type, body): (StatusCode, &'static str, Vec<u8>) = match raw_path {
        "" | "/" | "/notice.html" => (
            StatusCode::OK,
            "text/html; charset=utf-8",
            render_notice_html().into_bytes(),
        ),
        "/notice-sound.js" => (
            StatusCode::OK,
            "text/javascript; charset=utf-8",
            NOTICE_SOUND_JS.as_bytes().to_vec(),
        ),
        "/build/icon.png" => (StatusCode::OK, "image/png", NOTICE_ICON_PNG.to_vec()),
        _ => (
            StatusCode::NOT_FOUND,
            "text/plain; charset=utf-8",
            b"Not found".to_vec(),
        ),
    };

    HttpResponse::builder()
        .status(status)
        .header(CONTENT_TYPE, content_type)
        .header("Cache-Control", "no-store")
        .header("Access-Control-Allow-Origin", "*")
        .body(body)
        .unwrap_or_else(|_| HttpResponse::new(Vec::new()))
}

fn build_notice_preload_init_script() -> String {
    r#"(function() {
  if (window.freehandNotice) return;
  let noticeListener = null;
  let clearListener = null;
  const earlyNotices = [];

  function invokeCmd(cmd, args) {
    const fn = window.__TAURI__?.core?.invoke || window.__TAURI_INTERNALS__?.invoke;
    if (typeof fn === "function") {
      return fn(cmd, args || {}).catch(() => null);
    }
    return Promise.resolve(null);
  }

  function deliverNotice(note) {
    if (!note || typeof note !== "object") return;
    if (typeof noticeListener === "function") {
      noticeListener(note);
    } else {
      earlyNotices.push(note);
    }
  }

  const currentWin = window.__TAURI__?.webviewWindow?.getCurrentWebviewWindow?.();
  const listenFn =
    (currentWin && typeof currentWin.listen === "function"
      ? currentWin.listen.bind(currentWin)
      : null) || window.__TAURI__?.event?.listen;

  if (typeof listenFn === "function") {
    listenFn("freehand://notice", (ev) => {
      if (ev && ev.payload) deliverNotice(ev.payload);
    });
    listenFn("freehand://notice-clear", () => {
      earlyNotices.length = 0;
      if (typeof clearListener === "function") clearListener();
    });
  }

  window.freehandNotice = {
    onNotice: (listener) => {
      if (typeof listener !== "function") return;
      noticeListener = listener;
      while (earlyNotices.length) {
        listener(earlyNotices.shift());
      }
      invokeCmd("notice_ready", {}).then((queued) => {
        if (Array.isArray(queued)) {
          for (const note of queued) listener(note);
        }
      });
    },
    onClear: (listener) => {
      if (typeof listener === "function") clearListener = listener;
    },
    resize: (height) => {
      invokeCmd("notice_resize", { height: Number(height) || 0 });
    },
    open: (id) => {
      invokeCmd("notice_open", { id: String(id || "") });
    },
    pointer: (over) => {
      invokeCmd("notice_pointer", { over: Boolean(over) });
    }
  };
})();"#
        .to_string()
}

fn notice_top_right_position(app: &AppHandle) -> LogicalPosition<f64> {
    let monitor = app.primary_monitor().ok().flatten().or_else(|| {
        app.available_monitors()
            .ok()
            .and_then(|mut m| m.drain(..).next())
    });

    if let Some(mon) = monitor {
        let scale = mon.scale_factor().max(1.0);
        let wa = mon.work_area();
        let wa_x = (wa.position.x as f64) / scale;
        let wa_y = (wa.position.y as f64) / scale;
        let wa_w = (wa.size.width as f64) / scale;
        let x = (wa_x + wa_w - NOTICE_WIDTH - NOTICE_GAP).round();
        let y = (wa_y + NOTICE_GAP).round();
        LogicalPosition::new(x, y)
    } else {
        LogicalPosition::new(960.0, 32.0)
    }
}

fn place_notice_window(app: &AppHandle, notice_win: &WebviewWindow) {
    let pos = notice_top_right_position(app);
    let _ = notice_win.set_size(LogicalSize::new(NOTICE_WIDTH, NOTICE_HEIGHT));
    let _ = notice_win.set_position(pos);
}

fn create_notice_window(app: &AppHandle) -> tauri::Result<WebviewWindow> {
    let notice_url_str = if cfg!(target_os = "windows") {
        "http://freehand-notice.localhost/notice.html"
    } else {
        "freehand-notice://localhost/notice.html"
    };
    let notice_url: url::Url = notice_url_str.parse().expect("valid notice protocol URL");
    let pos = notice_top_right_position(app);
    let init_script = build_notice_preload_init_script();

    WebviewWindowBuilder::new(app, "notice", WebviewUrl::CustomProtocol(notice_url))
        .title("Freehand notice")
        .inner_size(NOTICE_WIDTH, NOTICE_HEIGHT)
        .position(pos.x, pos.y)
        .decorations(false)
        .transparent(true)
        .shadow(false)
        .always_on_top(true)
        .visible_on_all_workspaces(true)
        .focused(false)
        .focusable(false)
        .skip_taskbar(true)
        .resizable(false)
        .minimizable(false)
        .maximizable(false)
        .visible(false)
        .accept_first_mouse(true)
        .initialization_script(&init_script)
        .build()
}

fn build_preload_init_script(auth_token: &str) -> String {
    let has_voice = cfg!(voice_input);
    let platform = if cfg!(target_os = "macos") {
        "darwin"
    } else if cfg!(target_os = "windows") {
        "win32"
    } else {
        "linux"
    };

    let token_json = serde_json::to_string(auth_token).unwrap_or_else(|_| "\"\"".into());

    format!(
        r#"(function() {{
  if (window.freehandDesktop) return;
  const BOOT_TOKEN = {token_json};
  const PLATFORM = "{platform}";
  const filePaths = new WeakMap();
  const cmdListeners = [];
  let lastCmdSeq = 0;
  let shiftDown = false;
  let osFileDragging = false;
  let attentionPending = false;

  function headers() {{
    const base = typeof window.freehandAuthHeaders === "function"
      ? window.freehandAuthHeaders()
      : {{ Authorization: "Bearer " + BOOT_TOKEN }};
    return Object.assign({{ "Content-Type": "application/json" }}, base);
  }}

  async function postDesktop(action, body) {{
    try {{
      const r = await fetch("/api/desktop/" + action, {{
        method: "POST",
        headers: headers(),
        body: JSON.stringify(body || {{}})
      }});
      if (!r.ok) return {{}};
      return await r.json();
    }} catch (_) {{
      return {{}};
    }}
  }}

  function invokeDesktop(cmd, args) {{
    const fn = window.__TAURI__?.core?.invoke || window.__TAURI_INTERNALS__?.invoke;
    if (typeof fn !== "function") {{
      return Promise.reject(new Error("Tauri IPC unavailable"));
    }}
    return fn(cmd, args || {{}});
  }}

  function dispatchCmd(msg) {{
    if (!msg || typeof msg !== "object") return;
    if (typeof msg.seq === "number") {{
      if (msg.seq <= lastCmdSeq) return;
      lastCmdSeq = msg.seq;
    }}
    if (msg.name === "panel") {{
      window.freehandPanels?.togglePanel?.();
      return;
    }}
    for (const fn of cmdListeners) {{
      try {{ fn(msg.name, msg.value); }} catch (_) {{}}
    }}
  }}

  // Subscribe to native application menu accelerators & notifications via Tauri IPC + SSE bridge
  try {{
    const listenMain = (evName, cb) => {{
      const winListen = window.__TAURI__?.webviewWindow?.getCurrentWebviewWindow?.();
      if (winListen && typeof winListen.listen === "function") {{
        return winListen.listen(evName, cb);
      }}
      if (window.__TAURI__?.event?.listen) {{
        return window.__TAURI__.event.listen(evName, cb, {{
          target: {{ kind: "WebviewWindow", label: "main" }}
        }});
      }}
    }};

    listenMain("freehand://command", (ev) => {{
      if (ev && ev.payload) dispatchCmd(ev.payload);
    }});

    const placeholderFile = () => new File([""], "drag", {{ type: "application/octet-stream" }});

    function syncFileListMetadata(fileList, originals) {{
      if (!fileList || !originals) return;
      const n = Math.min(fileList.length || 0, originals.length || 0);
      for (let i = 0; i < n; i++) {{
        const target = fileList[i];
        const orig = originals[i];
        if (!target || !orig) continue;
        const p = filePaths.get(orig);
        if (p && !filePaths.has(target)) filePaths.set(target, p);
        if (target.size !== orig.size) {{
          try {{
            Object.defineProperty(target, "size", {{ value: orig.size, configurable: true }});
          }} catch (_) {{}}
        }}
      }}
    }}

    function makeFileDragEvent(type, files, withShift, pos) {{
      const dt = new DataTransfer();
      for (const f of files) dt.items.add(f);
      syncFileListMetadata(dt.files, files);
      let ev;
      try {{
        ev = new DragEvent(type, {{
          bubbles: true,
          cancelable: true,
          composed: true,
          dataTransfer: dt,
          shiftKey: Boolean(withShift),
          clientX: pos?.x || 0,
          clientY: pos?.y || 0
        }});
      }} catch (_) {{
        ev = new CustomEvent(type, {{ bubbles: true, cancelable: true }});
      }}
      if (!ev.dataTransfer || ![...(ev.dataTransfer.types || [])].includes("Files")) {{
        Object.defineProperty(ev, "dataTransfer", {{ value: dt, configurable: true }});
      }} else {{
        syncFileListMetadata(ev.dataTransfer.files, files);
      }}
      if (Boolean(ev.shiftKey) !== Boolean(withShift)) {{
        Object.defineProperty(ev, "shiftKey", {{ value: Boolean(withShift), configurable: true }});
      }}
      return ev;
    }}

    listenMain("tauri://drag-enter", (ev) => {{
      const paths = ev?.payload?.paths;
      if (!Array.isArray(paths) || !paths.length) return;
      osFileDragging = true;
      document.dispatchEvent(makeFileDragEvent("dragenter", [placeholderFile()], shiftDown, ev?.payload?.position));
    }});

    listenMain("tauri://drag-over", (ev) => {{
      if (!osFileDragging) return;
      document.dispatchEvent(makeFileDragEvent("dragover", [placeholderFile()], shiftDown, ev?.payload?.position));
    }});

    listenMain("tauri://drag-leave", () => {{
      if (!osFileDragging) return;
      osFileDragging = false;
      document.dispatchEvent(makeFileDragEvent("dragleave", [placeholderFile()], shiftDown, null));
    }});

    listenMain("tauri://drag-drop", async (ev) => {{
      const paths = Array.isArray(ev?.payload?.paths) ? ev.payload.paths : [];
      const dropShift = shiftDown;
      const pos = ev?.payload?.position || null;
      const wasDragging = osFileDragging;
      osFileDragging = false;
      if (!paths.length) {{
        if (wasDragging) {{
          document.dispatchEvent(makeFileDragEvent("dragleave", [placeholderFile()], false, pos));
        }}
        return;
      }}
      try {{
        const items = await invokeDesktop("desktop_stat_paths", {{ paths }});
        const files = (Array.isArray(items) ? items : []).map(hydratePickedFile);
        if (files.length) {{
          document.dispatchEvent(makeFileDragEvent("drop", files, dropShift, pos));
        }} else if (wasDragging) {{
          document.dispatchEvent(makeFileDragEvent("dragleave", [placeholderFile()], false, pos));
        }}
      }} catch (_) {{
        if (wasDragging) {{
          document.dispatchEvent(makeFileDragEvent("dragleave", [placeholderFile()], false, pos));
        }}
      }}
    }});
  }} catch (_) {{}}

  try {{
    const es = new EventSource("/api/desktop/events?token=" + encodeURIComponent(BOOT_TOKEN));
    es.onmessage = (ev) => {{
      try {{
        dispatchCmd(JSON.parse(ev.data));
      }} catch (_) {{}}
    }};
  }} catch (_) {{}}

  // Track Shift modifier for OS Shift+Drop (insert local paths) vs normal Drop (attach files)
  window.addEventListener("keydown", (e) => {{
    if (e.key === "Shift" || e.shiftKey) shiftDown = true;
  }}, true);
  window.addEventListener("keyup", (e) => {{
    if (e.key === "Shift") shiftDown = false;
    else shiftDown = Boolean(e.shiftKey);
  }}, true);
  window.addEventListener("mousemove", (e) => {{
    shiftDown = Boolean(e.shiftKey);
  }}, true);
  window.addEventListener("blur", () => {{
    shiftDown = false;
  }});

  function hydratePickedFile(item) {{
    let f;
    if (typeof item.data_b64 === "string") {{
      const bin = atob(item.data_b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      f = new File([bytes], item.name || "file", {{ type: item.mime || "" }});
    }} else {{
      f = new File([""], item.name || "file", {{ type: item.mime || "" }});
      Object.defineProperty(f, "size", {{ value: Number(item.size) || 0, configurable: true }});
    }}
    if (item.path) {{
      filePaths.set(f, String(item.path));
    }}
    return f;
  }}

  // Intercept <input id="file" type="file"> clicks to use native rfd::FileDialog + WeakMap path tracking
  const origInputClick = HTMLInputElement.prototype.click;
  HTMLInputElement.prototype.click = function(...args) {{
    if (this && this.id === "file" && this.type === "file") {{
      const inputEl = this;
      (async () => {{
        try {{
          const picked = await invokeDesktop("desktop_pick_files", {{}});
          if (!Array.isArray(picked) || !picked.length) return;
          const hydrated = picked.map(hydratePickedFile);
          const dt = new DataTransfer();
          for (const f of hydrated) {{
            dt.items.add(f);
          }}
          syncFileListMetadata(dt.files, hydrated);
          inputEl.files = dt.files;
          syncFileListMetadata(inputEl.files, hydrated);
          inputEl.dispatchEvent(new Event("change", {{ bubbles: true }}));
        }} catch (_) {{}}
      }})();
      return;
    }}
    return origInputClick.apply(this, args);
  }};

  document.addEventListener("click", (e) => {{
    const t = e.target;
    if (t && t.tagName === "INPUT" && t.id === "file" && t.type === "file") {{
      e.preventDefault();
      e.stopImmediatePropagation();
      t.click();
    }}
  }}, true);

  window.freehandDesktop = {{
    platform: PLATFORM,
    voice: {has_voice} ? async (action, id, onUpdate) => {{
      const updates = new window.__TAURI__.core.Channel();
      if (onUpdate) updates.onmessage = onUpdate;
      return invokeDesktop("desktop_voice", {{ action, id, updates }});
    }} : null,
    pickFolder: async () => (await postDesktop("pick-folder")).folder || null,
    lastFolder: async () => (await postDesktop("last-folder")).folder || null,
    rememberFolder: (folder) => {{ postDesktop("remember-folder", {{ folder }}); }},
    saveAs: async (name) => (await postDesktop("save-as", {{ name: String(name ?? "") }})).path || null,
    setShortcuts: async (keys) => {{
      await invokeDesktop("desktop_set_shortcuts", {{ keys: keys || {{}} }});
    }},
    restartService: async () => {{
      const hash = location.hash || "";
      try {{ if (typeof keepDraft === "function") keepDraft(); }} catch (_) {{}}
      try {{ if (typeof saveDrafts === "function") saveDrafts(); }} catch (_) {{}}
      try {{ document.body.inert = true; }} catch (_) {{}}
      try {{ if (typeof notice === "function") notice("Reconnecting to the local service…"); }} catch (_) {{}}
      try {{ await window.freehandStorage?.flush?.(); }} catch (_) {{}}
      try {{
        return await invokeDesktop("desktop_restart_service", {{ hash }});
      }} finally {{
        try {{ document.body.inert = false; }} catch (_) {{}}
      }}
    }},
    checkUpdates: async () => ({{
      message: (await postDesktop("check-updates")).message || "Could not check for updates. Visit https://github.com/Sinka-ai/FreeHand/releases/latest"
    }}),
    saveUIState: async (changes) => {{ await postDesktop("save-ui-state", {{ changes }}); }},
    ackUIState: async (changes) => {{ await postDesktop("ack-ui-state", {{ changes }}); }},
    attention: () => {{
      attentionPending = true;
      queueMicrotask(() => {{
        if (attentionPending) {{
          attentionPending = false;
          postDesktop("attention");
        }}
      }});
    }},
    focus: () => {{ postDesktop("focus"); }},
    notify: (title, body, id, look) => {{
      attentionPending = false;
      invokeDesktop("desktop_notify", {{
        title: String(title || "Freehand"),
        body: String(body || ""),
        id: String(id || ""),
        look: {{
          ok: Boolean(look?.ok),
          dark: Boolean(look?.dark),
          lang: String(look?.lang || "")
        }}
      }}).catch(() => {{
        postDesktop("notify", {{ title, body, id }});
      }});
    }},
    pathFor: (file) => (file ? filePaths.get(file) || "" : ""),
    thumbnailFor: async (file) => {{
      try {{
        const path = file ? filePaths.get(file) : "";
        if (!path) return "";
        return (await invokeDesktop("desktop_thumbnail_for", {{ path }})) || "";
      }} catch (_) {{
        return "";
      }}
    }},
    onCommand: (listener) => {{
      if (typeof listener === "function") cmdListeners.push(listener);
    }}
  }};

  // Native WKWebView support for Electron's `-webkit-app-region: drag` titlebar regions on macOS
  if (PLATFORM === "darwin") {{
    document.addEventListener("mousedown", (e) => {{
      if (e.button !== 0 || e.detail > 1) return;
      if (document.querySelector("dialog[open], body > .pop")) return;
      if (!e.target.closest || !e.target.closest(".drag, #head, #drawer > header")) return;
      if (e.target.closest("button, h1, input, textarea, select, a, label, summary, [role='button'], dialog, .pop, #toasts, #scrim")) return;
      postDesktop("drag");
    }}, true);
  }}
}})();"#
    )
}

fn menu_accel(shortcuts: &BTreeMap<String, String>, key: &str, fallback: &str) -> String {
    shortcuts
        .get(key)
        .map(|s| s.as_str())
        .unwrap_or(fallback)
        .replace("Mod", "CmdOrCtrl")
}

fn rebuild_native_menu(app: &AppHandle, shortcuts: &BTreeMap<String, String>) -> tauri::Result<()> {
    let settings_accel = menu_accel(shortcuts, "settings", "Mod+,");
    let new_accel = menu_accel(shortcuts, "new", "Mod+N");
    let switcher_accel = menu_accel(shortcuts, "switcher", "Mod+K");
    let sidebar_accel = menu_accel(shortcuts, "sidebar", "Mod+B");
    let files_accel = menu_accel(shortcuts, "files", "Alt+1");
    let git_accel = menu_accel(shortcuts, "git", "Alt+2");
    let terminal_accel = menu_accel(shortcuts, "terminal", "Mod+J");
    let tasks_accel = menu_accel(shortcuts, "tasks", "Alt+4");
    let health_accel = menu_accel(shortcuts, "health", "Alt+5");
    let panel_accel = menu_accel(shortcuts, "panel", "Mod+Alt+B");

    let app_menu = Submenu::with_items(
        app,
        "Freehand",
        true,
        &[
            &PredefinedMenuItem::about(app, Some("About Freehand"), None)?,
            &PredefinedMenuItem::separator(app)?,
            &MenuItem::with_id(app, "settings", "Settings…", true, Some(&settings_accel))?,
            &PredefinedMenuItem::separator(app)?,
            &PredefinedMenuItem::hide(app, None)?,
            &PredefinedMenuItem::hide_others(app, None)?,
            &PredefinedMenuItem::show_all(app, None)?,
            &PredefinedMenuItem::separator(app)?,
            &PredefinedMenuItem::quit(app, None)?,
        ],
    )?;

    let file_menu = Submenu::with_items(
        app,
        "File",
        true,
        &[
            &MenuItem::with_id(app, "new", "New Session", true, Some(&new_accel))?,
            &MenuItem::with_id(
                app,
                "open_folder",
                "Open Folder…",
                true,
                Some("CmdOrCtrl+O"),
            )?,
            &MenuItem::with_id(app, "switcher", "Go Anywhere…", true, Some(&switcher_accel))?,
            &PredefinedMenuItem::separator(app)?,
            &PredefinedMenuItem::close_window(app, None)?,
        ],
    )?;

    let edit_menu = Submenu::with_items(
        app,
        "Edit",
        true,
        &[
            &PredefinedMenuItem::undo(app, None)?,
            &PredefinedMenuItem::redo(app, None)?,
            &PredefinedMenuItem::separator(app)?,
            &PredefinedMenuItem::cut(app, None)?,
            &PredefinedMenuItem::copy(app, None)?,
            &PredefinedMenuItem::paste(app, None)?,
            &PredefinedMenuItem::select_all(app, None)?,
            &PredefinedMenuItem::separator(app)?,
            &MenuItem::with_id(app, "findtext", "Find…", true, Some("CmdOrCtrl+F"))?,
            &MenuItem::with_id(app, "findnext", "Find Next", true, Some("CmdOrCtrl+G"))?,
            &MenuItem::with_id(
                app,
                "findprev",
                "Find Previous",
                true,
                Some("CmdOrCtrl+Shift+G"),
            )?,
        ],
    )?;

    let view_menu = Submenu::with_items(
        app,
        "View",
        true,
        &[
            &MenuItem::with_id(app, "wb_files", "Files", true, Some(&files_accel))?,
            &MenuItem::with_id(app, "wb_git", "Git", true, Some(&git_accel))?,
            &MenuItem::with_id(app, "wb_terminal", "Terminal", true, Some(&terminal_accel))?,
            &MenuItem::with_id(app, "wb_tasks", "Inbox", true, Some(&tasks_accel))?,
            &MenuItem::with_id(
                app,
                "wb_health",
                "Service Health",
                true,
                Some(&health_accel),
            )?,
            &PredefinedMenuItem::separator(app)?,
            &MenuItem::with_id(app, "sidebar", "Toggle Sidebar", true, Some(&sidebar_accel))?,
            &MenuItem::with_id(app, "panel", "Toggle Side Panel", true, Some(&panel_accel))?,
            &PredefinedMenuItem::separator(app)?,
            &MenuItem::with_id(app, "reload_page", "Reload", true, Some("CmdOrCtrl+R"))?,
            &PredefinedMenuItem::fullscreen(app, None)?,
        ],
    )?;

    let window_menu = Submenu::with_items(
        app,
        "Window",
        true,
        &[
            &PredefinedMenuItem::minimize(app, None)?,
            &PredefinedMenuItem::maximize(app, None)?,
            &PredefinedMenuItem::separator(app)?,
            &PredefinedMenuItem::close_window(app, None)?,
        ],
    )?;

    let help_menu = Submenu::with_items(
        app,
        "Help",
        true,
        &[&MenuItem::with_id(
            app,
            "help_health",
            "Service Health & Recovery",
            true,
            None::<&str>,
        )?],
    )?;

    let menu = Menu::with_items(
        app,
        &[
            &app_menu,
            &file_menu,
            &edit_menu,
            &view_menu,
            &window_menu,
            &help_menu,
        ],
    )?;
    app.set_menu(menu)?;
    Ok(())
}

fn setup_native_menu(app: &AppHandle, bridge: Arc<TauriDesktopBridge>) -> tauri::Result<()> {
    let initial_shortcuts = bridge.persisted.lock().unwrap().shortcuts.clone();
    rebuild_native_menu(app, &initial_shortcuts)?;

    app.on_menu_event(move |app_handle, event| match event.id().as_ref() {
        "new" => bridge.emit_menu_command("new", Value::Null),
        "settings" => bridge.emit_menu_command("settings", Value::Null),
        "switcher" => bridge.emit_menu_command("find", Value::Null),
        "findtext" => bridge.emit_menu_command("findtext", Value::Null),
        "findnext" => bridge.emit_menu_command("findnext", Value::Null),
        "findprev" => bridge.emit_menu_command("findprev", Value::Null),
        "sidebar" => bridge.emit_menu_command("sidebar", Value::Null),
        "panel" => bridge.emit_menu_command("panel", Value::Null),
        "wb_files" => bridge.emit_menu_command("workbench", json!("files")),
        "wb_git" => bridge.emit_menu_command("workbench", json!("git")),
        "wb_terminal" => bridge.emit_menu_command("workbench", json!("terminal")),
        "wb_tasks" => bridge.emit_menu_command("workbench", json!("tasks")),
        "wb_health" | "help_health" => bridge.emit_menu_command("workbench", json!("health")),
        "reload_page" => {
            if let Some(win) = app_handle.get_webview_window("main") {
                let _ = win.eval("location.reload()");
            }
        }
        "open_folder" => {
            let b = Arc::clone(&bridge);
            std::thread::spawn(move || {
                if let Some(folder) = b.pick_folder() {
                    b.emit_menu_command("folder", json!(folder));
                }
            });
        }
        _ => {}
    });

    Ok(())
}

fn position_visible_on_monitors(app: &AppHandle, x: f64, y: f64, w: f64, h: f64) -> bool {
    let Ok(monitors) = app.available_monitors() else {
        return true;
    };
    if monitors.is_empty() {
        return true;
    }
    for mon in monitors {
        let scale = mon.scale_factor().max(1.0);
        let pos = mon.position();
        let size = mon.size();
        let mx = (pos.x as f64) / scale;
        let my = (pos.y as f64) / scale;
        let mw = (size.width as f64) / scale;
        let mh = (size.height as f64) / scale;

        let overlap_x = (x + w).min(mx + mw) - x.max(mx);
        let overlap_y = (y + h).min(my + mh) - y.max(my);
        if overlap_x >= 80.0 && overlap_y >= 80.0 {
            return true;
        }
    }
    false
}

fn main() {
    let bridge = TauriDesktopBridge::new();
    let initial_cwd = bridge
        .last_folder()
        .map(PathBuf::from)
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| dirs::home_dir().unwrap_or_else(|| PathBuf::from(".")));

    // Boot embedded Axum Web Backend on Tauri's async Tokio runtime (<2ms, zero external subprocesses!)
    let bridge_for_server: Arc<dyn DesktopBridge> = bridge.clone();
    let server = tauri::async_runtime::block_on(async move {
        start_web_server(WebServerOptions {
            port: 0,
            cwd: initial_cwd,
            token: None,
            background_mode: true,
            desktop: Some(bridge_for_server),
        })
        .await
    })
    .expect("failed to start embedded Freehand Axum server");

    // Replay any unsynced write-ahead drafts from ~/.freehand/draft-recovery.json on launch
    bridge.replay_recovery_into(&server.state.workbench_state);

    let port = server.port;
    let boot_url: url::Url = server.url.parse().expect("valid loopback URL");
    let init_script = build_preload_init_script(&server.token);
    let srv_state = server.state.clone();

    let app_ctx = DesktopAppContext {
        bridge: Arc::clone(&bridge),
        srv_state: Arc::clone(&srv_state),
        boot_url: boot_url.clone(),
    };

    tauri::Builder::default()
        .manage(app_ctx)
        .register_uri_scheme_protocol("freehand-notice", |_ctx, request| {
            handle_notice_protocol_request(request)
        })
        .invoke_handler(tauri::generate_handler![
            desktop_pick_files,
            #[cfg(voice_input)]
            voice::desktop_voice,
            desktop_stat_paths,
            desktop_thumbnail_for,
            desktop_set_shortcuts,
            desktop_notify,
            desktop_restart_service,
            notice_ready,
            notice_resize,
            notice_open,
            notice_pointer,
        ])
        .setup(move |app| {
            let handle = app.handle().clone();
            bridge.set_app_handle(handle.clone());
            let _ = setup_native_menu(&handle, Arc::clone(&bridge));

            let saved_bounds = bridge.persisted.lock().unwrap().bounds.clone();
            let init_w = saved_bounds
                .as_ref()
                .map(|b| b.width.max(420.0))
                .unwrap_or(1280.0);
            let init_h = saved_bounds
                .as_ref()
                .map(|b| b.height.max(480.0))
                .unwrap_or(860.0);

            let mut win_builder =
                WebviewWindowBuilder::new(app, "main", WebviewUrl::External(boot_url))
                    .title("Freehand")
                    .inner_size(init_w, init_h)
                    .min_inner_size(420.0, 480.0)
                    .initialization_script(&init_script)
                    .on_navigation(move |nav_url| {
                        let is_local = matches!(nav_url.scheme(), "http")
                            && matches!(nav_url.host_str(), Some("127.0.0.1" | "localhost"))
                            && nav_url.port() == Some(port);
                        if is_local {
                            true
                        } else {
                            if matches!(nav_url.scheme(), "http" | "https" | "mailto") {
                                let _ = open::that(nav_url.as_str());
                            }
                            false
                        }
                    });

            if let Some(ref b) = saved_bounds {
                if let (Some(x), Some(y)) = (b.x, b.y) {
                    if position_visible_on_monitors(&handle, x, y, init_w, init_h) {
                        win_builder = win_builder.position(x, y);
                    }
                }
                if b.maximized {
                    win_builder = win_builder.maximized(true);
                }
            }

            #[cfg(target_os = "macos")]
            {
                win_builder = win_builder
                    .title_bar_style(tauri::TitleBarStyle::Overlay)
                    .hidden_title(true);
            }

            #[cfg(voice_input)]
            {
                app.manage(voice::Voice::default());
                win_builder = win_builder.on_page_load(|window, payload| {
                    if matches!(payload.event(), tauri::webview::PageLoadEvent::Started) {
                        window.state::<voice::Voice>().close();
                    }
                });
            }
            let main_win = win_builder.build()?;

            // Pre-create hidden floating notification window (`notice`)
            let _ = create_notice_window(&handle);

            let win_for_events = main_win.clone();
            let bridge_for_events = Arc::clone(&bridge);
            let handle_for_events = handle.clone();
            main_win.on_window_event(move |event| match event {
                WindowEvent::Focused(true) => {
                    bridge_for_events.clear_unseen_and_notices();
                }
                WindowEvent::Resized(_) | WindowEvent::Moved(_) => {
                    if bridge_for_events.capture_window_bounds(&win_for_events, false) {
                        bridge_for_events.schedule_persisted_flush();
                    }
                }
                WindowEvent::CloseRequested { .. } => {
                    #[cfg(voice_input)]
                    handle_for_events.state::<voice::Voice>().close();
                    let _ = bridge_for_events.capture_window_bounds(&win_for_events, true);
                    if let Some(notice_win) = handle_for_events.get_webview_window("notice") {
                        let _ = notice_win.destroy();
                    }
                }
                WindowEvent::Destroyed => {
                    #[cfg(voice_input)]
                    handle_for_events.state::<voice::Voice>().close();
                    if let Some(notice_win) = handle_for_events.get_webview_window("notice") {
                        let _ = notice_win.destroy();
                    }
                }
                _ => {}
            });

            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error building Freehand Tauri v2 desktop app")
        .run(move |_app_handle, event| {
            if matches!(event, tauri::RunEvent::Exit) {
                freehand_web::RunningWebServer::shutdown_state(&srv_state);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shortcut_validation_matches_electron_rules() {
        let mut defaults = BTreeMap::new();
        for (k, v) in [
            ("new", "Mod+N"),
            ("switcher", "Mod+K"),
            ("settings", "Mod+,"),
            ("sidebar", "Mod+B"),
            ("files", "Alt+1"),
            ("git", "Alt+2"),
            ("terminal", "Mod+J"),
            ("tasks", "Alt+4"),
            ("health", "Alt+5"),
            ("panel", "Mod+Alt+B"),
        ] {
            defaults.insert(k.to_string(), v.to_string());
        }
        assert!(validate_shortcuts_map(&defaults).is_ok());

        // Reserved system/editing shortcut rejected
        let mut reserved = defaults.clone();
        reserved.insert("new".to_string(), "Mod+Q".to_string());
        assert!(validate_shortcuts_map(&reserved).is_err());

        // Conflicting duplicate shortcut rejected
        let mut dup = defaults.clone();
        dup.insert("git".to_string(), "Alt+1".to_string());
        assert!(validate_shortcuts_map(&dup).is_err());

        // Unknown action key rejected
        let mut unknown = defaults.clone();
        unknown.insert("quit".to_string(), "Alt+9".to_string());
        assert!(validate_shortcuts_map(&unknown).is_err());

        // Unmodified single key rejected
        let mut unmod = defaults;
        unmod.insert("new".to_string(), "N".to_string());
        assert!(validate_shortcuts_map(&unmod).is_err());
    }

    #[tokio::test]
    async fn test_stat_paths_small_and_large_files() {
        let tmp = tempfile::tempdir().unwrap();
        let small = tmp.path().join("notes.md");
        fs::write(&small, b"# Hello Freehand\n").unwrap();

        let large = tmp.path().join("archive.pdf");
        let f = fs::File::create(&large).unwrap();
        f.set_len(INLINE_FILE_MAX_BYTES + 1024).unwrap();

        let items = desktop_stat_paths(vec![
            small.to_string_lossy().to_string(),
            large.to_string_lossy().to_string(),
            tmp.path().join("missing.txt").to_string_lossy().to_string(),
        ])
        .await
        .unwrap();

        assert_eq!(items.len(), 2);
        assert_eq!(items[0].name, "notes.md");
        assert_eq!(items[0].mime, "text/markdown");
        assert_eq!(items[0].size, 17);
        assert!(items[0].data_b64.is_some());

        assert_eq!(items[1].name, "archive.pdf");
        assert_eq!(items[1].mime, "application/pdf");
        assert_eq!(items[1].size, INLINE_FILE_MAX_BYTES + 1024);
        assert!(items[1].data_b64.is_none());
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn test_thumbnail_for_pdf_and_rejections() {
        let tmp = tempfile::tempdir().unwrap();
        let txt = tmp.path().join("plain.txt");
        fs::write(&txt, b"hello").unwrap();
        assert_eq!(
            desktop_thumbnail_for(txt.to_string_lossy().to_string())
                .await
                .unwrap(),
            ""
        );
        assert_eq!(
            desktop_thumbnail_for("//remote-server/share/doc.pdf".to_string())
                .await
                .unwrap(),
            ""
        );

        // Minimal valid 1-page PDF for QuickLook thumbnail test
        let pdf_path = tmp.path().join("sample.pdf");
        let minimal_pdf = b"%PDF-1.4\n\
1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n\
2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n\
3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 200]/Contents 4 0 R>>endobj\n\
4 0 obj<</Length 44>>stream\n\
0.2 0.4 0.8 rg 20 20 260 160 re f\n\
endstream\nendobj\n\
xref\n0 5\n\
0000000000 65535 f \n\
0000000009 00000 n \n\
0000000052 00000 n \n\
0000000101 00000 n \n\
0000000178 00000 n \n\
trailer<</Size 5/Root 1 0 R>>\n\
startxref\n271\n%%EOF\n";
        fs::write(&pdf_path, minimal_pdf).unwrap();

        let data_url = desktop_thumbnail_for(pdf_path.to_string_lossy().to_string())
            .await
            .unwrap();
        if !data_url.is_empty() {
            assert!(data_url.starts_with("data:image/png;base64,"));
            let b64 = data_url.trim_start_matches("data:image/png;base64,");
            let png = base64::engine::general_purpose::STANDARD
                .decode(b64)
                .unwrap();
            assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        }
    }

    #[test]
    fn test_persisted_state_and_notice_protocol() {
        let state = DesktopPersistedState {
            folder: Some("/tmp/project".to_string()),
            bounds: Some(WindowBounds {
                x: Some(120.0),
                y: Some(80.0),
                width: 1440.0,
                height: 900.0,
                maximized: false,
            }),
            shortcuts: BTreeMap::from([("new".to_string(), "Mod+N".to_string())]),
        };
        let encoded = serde_json::to_string(&state).unwrap();
        let decoded: DesktopPersistedState = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.folder.as_deref(), Some("/tmp/project"));
        assert_eq!(decoded.bounds.unwrap().width, 1440.0);
        assert_eq!(
            decoded.shortcuts.get("new").map(String::as_str),
            Some("Mod+N")
        );

        // Notice protocol responses
        let req_html = tauri::http::Request::builder()
            .uri("freehand-notice://localhost/notice.html")
            .body(Vec::new())
            .unwrap();
        let resp_html = handle_notice_protocol_request(req_html);
        assert_eq!(resp_html.status(), StatusCode::OK);
        let html_str = String::from_utf8_lossy(resp_html.body());
        assert!(html_str.contains("connect-src 'self' ipc: http://ipc.localhost"));
        assert!(html_str.contains("window.freehandNotice"));

        let req_js = tauri::http::Request::builder()
            .uri("freehand-notice://localhost/notice-sound.js")
            .body(Vec::new())
            .unwrap();
        assert_eq!(
            handle_notice_protocol_request(req_js).status(),
            StatusCode::OK
        );

        let req_icon = tauri::http::Request::builder()
            .uri("freehand-notice://localhost/build/icon.png")
            .body(Vec::new())
            .unwrap();
        let resp_icon = handle_notice_protocol_request(req_icon);
        assert_eq!(resp_icon.status(), StatusCode::OK);
        assert!(resp_icon.body().starts_with(b"\x89PNG\r\n\x1a\n"));
    }

    #[test]
    fn test_recovery_merge_ack_and_replay() {
        let tmp = tempfile::tempdir().unwrap();
        let state_path = tmp.path().join("desktop_state.json");
        let recovery_path = tmp.path().join("draft-recovery.json");
        let (cmd_tx, _) = broadcast::channel(16);
        let bridge = TauriDesktopBridge {
            app: Mutex::new(None),
            state_path,
            recovery_path: recovery_path.clone(),
            persisted: Mutex::new(DesktopPersistedState::default()),
            recovery: Mutex::new(Map::new()),
            cmd_tx,
            cmd_seq: AtomicU64::new(0),
            bounds_save_gen: AtomicU64::new(0),
            unseen_turns: AtomicUsize::new(0),
            notice_ready: AtomicBool::new(false),
            pending_notices: Mutex::new(Vec::new()),
        };

        // Nested dictionary deltas merge rather than clobber
        bridge.save_ui_recovery(&json!({
            "changes": { "freehand.drafts": { "s1": "draft one" } }
        }));
        bridge.save_ui_recovery(&json!({
            "changes": { "freehand.drafts": { "s2": "draft two" }, "noside": "true" }
        }));

        // Partial ack removes s1 while keeping s2
        bridge.ack_ui_recovery(&json!({
            "changes": { "freehand.drafts": { "s1": "draft one" } }
        }));
        let saved: Value =
            serde_json::from_str(&fs::read_to_string(&recovery_path).unwrap()).unwrap();
        assert!(saved["freehand.drafts"].get("s1").is_none());
        assert_eq!(saved["freehand.drafts"]["s2"], "draft two");

        let before = bridge.recovery.lock().unwrap().clone();
        let invalid = json!({"freehand.a": "not saved", "invalid": 5});
        assert!(bridge
            .save_recovery_changes(invalid.as_object().unwrap())
            .is_err());
        assert_eq!(*bridge.recovery.lock().unwrap(), before);
        let store = WorkbenchStateStore::open_at(tmp.path().join("test.sqlite3")).unwrap();
        let mut too_many = Map::new();
        for n in 0..101 {
            too_many.insert(format!("freehand.key{n}"), json!("value"));
        }
        bridge.save_recovery_changes(&too_many).unwrap();
        assert!(store.try_apply_changes(&too_many, None, None).is_err());
        bridge.replay_recovery_into(&store);
        assert!(recovery_path.is_file());
        assert!(bridge
            .recovery
            .lock()
            .unwrap()
            .contains_key("freehand.drafts"));
        bridge.ack_recovery_changes(&too_many);
        bridge.replay_recovery_into(&store);
        assert!(!recovery_path.exists());
        assert!(store.bootstrap_js().contains("draft two"));
        bridge.save_ui_recovery(&json!({"changes": {"freehand.drafts": null}}));
        bridge.replay_recovery_into(&store);
        assert!(!store.bootstrap_js().contains("draft two"));
    }

    #[test]
    fn test_js_initialization_scripts_syntax_and_bridge_behavior() {
        let preload_js = build_preload_init_script("test-boot-token");
        let notice_js = build_notice_preload_init_script();

        let has_node = std::process::Command::new("node")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !has_node {
            return;
        }

        let harness = format!(
            r#"
const assert = require("node:assert");
const listeners = new Map();
const invoked = [];

global.window = global;
global.EventSource = class {{ constructor() {{}} }};
global.HTMLInputElement = class {{
  constructor() {{ this.id = "file"; this.type = "file"; this.files = []; this._handlers = {{}}; }}
  click() {{}}
  addEventListener(ev, fn) {{ this._handlers[ev] = fn; }}
  dispatchEvent(ev) {{ if (this._handlers[ev.type]) this._handlers[ev.type]({{ target: this }}); }}
}};
global.DataTransfer = class {{
  constructor() {{
    const arr = [];
    this.files = arr;
    this.types = [];
    this.items = {{
      add: (f) => {{ arr.push(f); if (!this.types.includes("Files")) this.types.push("Files"); }}
    }};
  }}
}};
global.DragEvent = class extends Event {{
  constructor(type, init = {{}}) {{
    super(type, init);
    this.dataTransfer = init.dataTransfer || null;
    this.shiftKey = Boolean(init.shiftKey);
  }}
}};
const docListeners = {{}};
const winListeners = {{}};
global.document = {{
  addEventListener: (t, fn) => {{ (docListeners[t] ||= []).push(fn); }},
  dispatchEvent: (ev) => {{ for (const fn of (docListeners[ev.type] || [])) fn(ev); return true; }},
  querySelector: () => null
}};
global.window.addEventListener = (t, fn) => {{ (winListeners[t] ||= []).push(fn); }};

global.window.__TAURI__ = {{
  core: {{
    Channel: class {{}},
    invoke: async (cmd, args) => {{
      invoked.push([cmd, args]);
      if (cmd === "desktop_voice") {{
        assert.strictEqual(args.id, 12);
        assert.strictEqual(args.action, "start");
        args.updates.onmessage({{ listening: true }});
        return {{ text: "Привет" }};
      }}
      if (cmd === "desktop_pick_files") {{
        return [
          {{ path: "/tmp/a.txt", name: "a.txt", size: 5, mime: "text/plain", data_b64: Buffer.from("hello").toString("base64") }},
          {{ path: "/tmp/huge.pdf", name: "huge.pdf", size: 32000000, mime: "application/pdf" }}
        ];
      }}
      if (cmd === "desktop_stat_paths") {{
        return args.paths.map((p) => ({{ path: p, name: "drop.pdf", size: 1024, mime: "application/pdf" }}));
      }}
      if (cmd === "desktop_thumbnail_for") {{
        return "data:image/png;base64,iVBORw0KGgo=";
      }}
      if (cmd === "notice_ready") {{
        return [{{ title: "Queued", body: "Done", id: "s1", ok: true, dark: true, lang: "en" }}];
      }}
      return {{ ok: true }};
    }}
  }},
  event: {{
    listen: async (ev, cb) => {{ (listeners.get(ev) || listeners.set(ev, []).get(ev)).push(cb); return () => {{}}; }}
  }}
}};

// 1. Evaluate main preload script
{preload_js}

// 2. Evaluate notice preload script
{notice_js}

(async () => {{
  if (window.freehandDesktop.voice) {{
    let listening = false;
    const result = await window.freehandDesktop.voice("start", 12, msg => listening = msg.listening);
    assert(listening);
    assert.strictEqual(result.text, "Привет");
  }}
  assert.strictEqual(typeof window.freehandDesktop.pathFor, "function");
  assert.strictEqual(typeof window.freehandNotice.onNotice, "function");

  // Test <input id="file" type="file"> click interception + synchronous pathFor + large file size
  const inp = new HTMLInputElement();
  let pickedFiles = null;
  inp.addEventListener("change", (e) => {{ pickedFiles = [...e.target.files]; }});
  inp.click();
  await new Promise((r) => setTimeout(r, 20));
  assert.strictEqual(pickedFiles.length, 2);
  assert.strictEqual(window.freehandDesktop.pathFor(pickedFiles[0]), "/tmp/a.txt");
  assert.strictEqual(await pickedFiles[0].text(), "hello");
  assert.strictEqual(window.freehandDesktop.pathFor(pickedFiles[1]), "/tmp/huge.pdf");
  assert.strictEqual(pickedFiles[1].size, 32000000);
  assert.strictEqual(await window.freehandDesktop.thumbnailFor(pickedFiles[1]), "data:image/png;base64,iVBORw0KGgo=");

  // Test Shift+Drop via Tauri drag events
  let dropped = null;
  document.addEventListener("drop", (ev) => {{ dropped = ev; }});
  for (const fn of (winListeners["keydown"] || [])) fn({{ key: "Shift", shiftKey: true }});
  for (const fn of (listeners.get("tauri://drag-enter") || [])) fn({{ payload: {{ paths: ["/tmp/drop.pdf"], position: {{ x: 10, y: 20 }} }} }});
  for (const fn of (listeners.get("tauri://drag-drop") || [])) await fn({{ payload: {{ paths: ["/tmp/drop.pdf"], position: {{ x: 10, y: 20 }} }} }});
  assert(dropped, "drop event should fire");
  assert.strictEqual(dropped.shiftKey, true);
  assert.strictEqual(window.freehandDesktop.pathFor(dropped.dataTransfer.files[0]), "/tmp/drop.pdf");

  // Test notice preload bridge
  const seenNotices = [];
  window.freehandNotice.onNotice((n) => seenNotices.push(n));
  await new Promise((r) => setTimeout(r, 20));
  assert.strictEqual(seenNotices.length, 1);
  assert.strictEqual(seenNotices[0].id, "s1");
  window.freehandNotice.open("s1");
  assert(invoked.some(([c, a]) => c === "notice_open" && a.id === "s1"));
}})().catch((err) => {{ console.error(err); process.exit(1); }});
"#
        );

        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&harness)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "JS preload harness failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
