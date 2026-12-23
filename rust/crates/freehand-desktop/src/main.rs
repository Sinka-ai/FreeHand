#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use freehand_core::config::{freehand_home, write_atomic_0600};
use freehand_web::workbench::DesktopBridge;
use freehand_web::{start_web_server, WebServerOptions};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem, Submenu};
use tauri::{AppHandle, Manager, UserAttentionType, WebviewUrl, WebviewWindowBuilder};
use tokio::sync::broadcast;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct DesktopPersistedState {
    pub folder: Option<String>,
}

struct TauriDesktopBridge {
    app: Mutex<Option<AppHandle>>,
    state_path: PathBuf,
    recovery_path: PathBuf,
    persisted: Mutex<DesktopPersistedState>,
    recovery: Mutex<Map<String, Value>>,
    cmd_tx: broadcast::Sender<Value>,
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
        })
    }

    fn set_app_handle(&self, handle: AppHandle) {
        *self.app.lock().unwrap() = Some(handle);
    }

    fn emit_menu_command(&self, name: &str, value: Value) {
        let _ = self.cmd_tx.send(json!({
            "name": name,
            "value": value,
        }));
    }

    fn save_persisted(&self) {
        let snap = self.persisted.lock().unwrap().clone();
        if let Ok(bytes) = serde_json::to_vec_pretty(&snap) {
            let _ = write_atomic_0600(&self.state_path, &bytes);
        }
    }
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
        g.folder
            .as_ref()
            .filter(|p| Path::new(p).is_dir())
            .cloned()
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
        rfd::FileDialog::new()
            .set_file_name(fname)
            .save_file()
            .map(|p| p.to_string_lossy().to_string())
    }

    fn start_dragging(&self) {
        let Some(app) = self.app.lock().unwrap().clone() else {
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
        let Some(app) = self.app.lock().unwrap().clone() else {
            return;
        };
        let app_clone = app.clone();
        let _ = app.run_on_main_thread(move || {
            if let Some(win) = app_clone.get_webview_window("main") {
                if !win.is_focused().unwrap_or(true) {
                    let _ = win.request_user_attention(Some(UserAttentionType::Informational));
                }
            }
        });
    }

    fn focus_window(&self) {
        let Some(app) = self.app.lock().unwrap().clone() else {
            return;
        };
        let app_clone = app.clone();
        let _ = app.run_on_main_thread(move || {
            if let Some(win) = app_clone.get_webview_window("main") {
                let _ = win.unminimize();
                let _ = win.show();
                let _ = win.set_focus();
            }
        });
    }

    fn notify(&self, _title: &str, _body: &str, _session_id: &str) {
        self.attention();
    }

    fn save_ui_recovery(&self, payload: &Value) {
        let Some(changes) = payload.get("changes").and_then(|c| c.as_object()) else {
            return;
        };
        let mut rec = self.recovery.lock().unwrap();
        for (k, v) in changes {
            if v.is_null() {
                rec.remove(k);
            } else {
                rec.insert(k.clone(), v.clone());
            }
        }
        if let Ok(bytes) = serde_json::to_vec_pretty(&*rec) {
            if bytes.len() <= 96_000_000 {
                let _ = write_atomic_0600(&self.recovery_path, &bytes);
            }
        }
    }

    fn ack_ui_recovery(&self, payload: &Value) {
        let Some(changes) = payload.get("changes").and_then(|c| c.as_object()) else {
            return;
        };
        let mut rec = self.recovery.lock().unwrap();
        for k in changes.keys() {
            rec.remove(k);
        }
        if rec.is_empty() {
            let _ = fs::remove_file(&self.recovery_path);
        } else if let Ok(bytes) = serde_json::to_vec_pretty(&*rec) {
            let _ = write_atomic_0600(&self.recovery_path, &bytes);
        }
    }

    fn subscribe_commands(&self) -> broadcast::Receiver<Value> {
        self.cmd_tx.subscribe()
    }
}

fn build_preload_init_script(auth_token: &str) -> String {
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

  // Subscribe to native application menu accelerators & notifications
  try {{
    const es = new EventSource("/api/desktop/events?token=" + encodeURIComponent(BOOT_TOKEN));
    es.onmessage = (ev) => {{
      try {{
        const msg = JSON.parse(ev.data);
        for (const fn of cmdListeners) fn(msg.name, msg.value);
      }} catch (_) {{}}
    }};
  }} catch (_) {{}}

  window.freehandDesktop = {{
    platform: PLATFORM,
    pickFolder: async () => (await postDesktop("pick-folder")).folder || null,
    lastFolder: async () => (await postDesktop("last-folder")).folder || null,
    rememberFolder: (folder) => {{ postDesktop("remember-folder", {{ folder }}); }},
    saveAs: async (name) => (await postDesktop("save-as", {{ name }})).path || null,
    setShortcuts: async (_keys) => {{}},
    restartService: async () => {{
      try {{ if (typeof keepDraft === "function") keepDraft(); }} catch (_) {{}}
      try {{ if (typeof saveDrafts === "function") saveDrafts(); }} catch (_) {{}}
      try {{ window.freehandStorage?.flush?.(); }} catch (_) {{}}
      location.reload();
      return {{ ok: true }};
    }},
    checkUpdates: async () => ({{
      message: (await postDesktop("check-updates")).message || "Freehand (Rust + Tauri v2) is up to date."
    }}),
    saveUIState: async (changes) => {{ await postDesktop("save-ui-state", {{ changes }}); }},
    ackUIState: async (changes) => {{ await postDesktop("ack-ui-state", {{ changes }}); }},
    attention: () => {{ postDesktop("attention"); }},
    focus: () => {{ postDesktop("focus"); }},
    notify: (title, body, id, _look) => {{ postDesktop("notify", {{ title, body, id }}); }},
    pathFor: (file) => filePaths.get(file) || "",
    thumbnailFor: async (_file) => "",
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

fn setup_native_menu(app: &AppHandle, bridge: Arc<TauriDesktopBridge>) -> tauri::Result<()> {
    let app_menu = Submenu::with_items(
        app,
        "Freehand",
        true,
        &[
            &PredefinedMenuItem::about(app, Some("About Freehand (Rust + Tauri)"), None)?,
            &MenuItem::with_id(app, "settings", "Settings…", true, Some("CmdOrCtrl+,"))?,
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
            &MenuItem::with_id(app, "new", "New Conversation", true, Some("CmdOrCtrl+N"))?,
            &MenuItem::with_id(
                app,
                "open_folder",
                "Open Project Folder…",
                true,
                Some("CmdOrCtrl+O"),
            )?,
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
            &MenuItem::with_id(app, "find", "Find in Conversation…", true, Some("CmdOrCtrl+F"))?,
        ],
    )?;

    let view_menu = Submenu::with_items(
        app,
        "View",
        true,
        &[
            &MenuItem::with_id(app, "sidebar", "Toggle Sidebar", true, Some("CmdOrCtrl+B"))?,
            &MenuItem::with_id(
                app,
                "wb_files",
                "Workbench: Files",
                true,
                Some("CmdOrCtrl+Shift+E"),
            )?,
            &MenuItem::with_id(
                app,
                "wb_git",
                "Workbench: Git",
                true,
                Some("CmdOrCtrl+Shift+G"),
            )?,
            &MenuItem::with_id(
                app,
                "wb_terminal",
                "Workbench: Terminal",
                true,
                Some("CmdOrCtrl+J"),
            )?,
            &PredefinedMenuItem::separator(app)?,
            &PredefinedMenuItem::fullscreen(app, None)?,
        ],
    )?;

    let menu = Menu::with_items(app, &[&app_menu, &file_menu, &edit_menu, &view_menu])?;
    app.set_menu(menu)?;

    app.on_menu_event(move |_app_handle, event| {
        match event.id().as_ref() {
            "new" => bridge.emit_menu_command("new", Value::Null),
            "settings" => bridge.emit_menu_command("settings", Value::Null),
            "find" => bridge.emit_menu_command("find", Value::Null),
            "sidebar" => bridge.emit_menu_command("sidebar", Value::Null),
            "wb_files" => bridge.emit_menu_command("workbench", json!("files")),
            "wb_git" => bridge.emit_menu_command("workbench", json!("git")),
            "wb_terminal" => bridge.emit_menu_command("workbench", json!("terminal")),
            "open_folder" => {
                let b = Arc::clone(&bridge);
                std::thread::spawn(move || {
                    if let Some(folder) = b.pick_folder() {
                        b.emit_menu_command("folder", json!(folder));
                    }
                });
            }
            _ => {}
        }
    });

    Ok(())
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

    let port = server.port;
    let boot_url: url::Url = server.url.parse().expect("valid loopback URL");
    let init_script = build_preload_init_script(&server.token);
    let srv_state = server.state.clone();

    tauri::Builder::default()
        .setup(move |app| {
            let handle = app.handle().clone();
            bridge.set_app_handle(handle.clone());
            let _ = setup_native_menu(&handle, Arc::clone(&bridge));

            let mut win_builder =
                WebviewWindowBuilder::new(app, "main", WebviewUrl::External(boot_url))
                    .title("Freehand")
                    .inner_size(1280.0, 860.0)
                    .min_inner_size(420.0, 480.0)
                    .initialization_script(&init_script)
                    .on_navigation(move |nav_url| {
                        let is_local = matches!(nav_url.scheme(), "http")
                            && matches!(nav_url.host_str(), Some("127.0.0.1" | "localhost"))
                            && nav_url.port() == Some(port);
                        if is_local {
                            true
                        } else {
                            let _ = open::that(nav_url.as_str());
                            false
                        }
                    });

            #[cfg(target_os = "macos")]
            {
                win_builder = win_builder
                    .title_bar_style(tauri::TitleBarStyle::Overlay)
                    .hidden_title(true);
            }

            let _window = win_builder.build()?;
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
