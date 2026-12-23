pub mod assets;
pub mod controller;
pub mod html_preview;
mod limits;
pub mod pty_terminal;
pub mod routes;
pub mod security;
pub mod sqlite_state;
pub mod workbench;

use crate::controller::ControllerHub;
use crate::html_preview::HtmlPreviewHub;
use crate::routes::{build_router, AppState};
use crate::security::{random_urlsafe_token, SecurityGate};
use crate::workbench::{DesktopBridge, TerminalHub, WorkbenchStateStore};
use anyhow::Result;
use freehand_core::session::now_unix;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

pub struct WebServerOptions {
    pub port: u16,
    pub cwd: PathBuf,
    pub token: Option<String>,
    pub background_mode: bool,
    pub desktop: Option<Arc<dyn DesktopBridge>>,
}

impl Default for WebServerOptions {
    fn default() -> Self {
        Self {
            port: 0,
            cwd: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            token: None,
            background_mode: false,
            desktop: None,
        }
    }
}

pub struct RunningWebServer {
    pub addr: SocketAddr,
    pub port: u16,
    pub token: String,
    pub url: String,
    pub state: Arc<AppState>,
    server_task: tokio::task::JoinHandle<Result<()>>,
}

impl RunningWebServer {
    pub async fn wait(self) -> Result<()> {
        self.server_task.await?
    }

    pub fn shutdown_state(state: &Arc<AppState>) {
        if let Some(h) = state.oauth_flow.lock().unwrap().take() {
            h.cancel();
        }
        state.html_previews.shutdown();
        state.terminals.close_all_sync();
        if let Some(tx) = state.shutdown_tx.lock().unwrap().take() {
            let _ = tx.send(());
        }
    }
}

pub async fn start_web_server(opts: WebServerOptions) -> Result<RunningWebServer> {
    let bind_addr = SocketAddr::from(([127, 0, 0, 1], opts.port));
    let listener = TcpListener::bind(bind_addr).await?;
    let local_addr = listener.local_addr()?;
    let port = local_addr.port();

    let security = SecurityGate::new(port, opts.token);
    let token = security.token.clone();
    let url = format!("http://127.0.0.1:{port}/?token={token}");

    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let build_id = random_urlsafe_token(8);
    let launch_cwd = std::fs::canonicalize(&opts.cwd).unwrap_or(opts.cwd);

    let state = Arc::new(AppState {
        security,
        hub: ControllerHub::default(),
        workbench_state: WorkbenchStateStore::load(),
        terminals: TerminalHub::default(),
        html_previews: HtmlPreviewHub::default(),
        oauth_flow: Mutex::new(None),
        plan_limits: limits::PlanLimits::default(),
        launch_cwd,
        started_at: now_unix(),
        build_id,
        background_mode: opts.background_mode,
        shutdown_tx: Mutex::new(Some(shutdown_tx)),
        desktop: opts.desktop,
    });

    let router = build_router(Arc::clone(&state));
    let server_task = tokio::spawn(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                let _ = shutdown_rx.await;
            })
            .await?;
        Ok(())
    });

    Ok(RunningWebServer {
        addr: local_addr,
        port,
        token,
        url,
        state,
        server_task,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::html_preview::PREVIEW_CSP;
    use crate::sqlite_state::WorkbenchStateStore;
    use base64::Engine;
    use freehand_core::agent::AgentEvent;
    use freehand_core::snapshots::SnapshotManager;
    use freehand_core::transcript::TranscriptManager;
    use serde_json::{json, Map, Value};
    use std::fs;
    use std::process::Command as StdCommand;
    use std::sync::OnceLock;
    use std::time::Duration;
    use tokio::sync::{mpsc, Mutex as AsyncMutex};

    pub(crate) fn env_lock() -> &'static AsyncMutex<()> {
        static LOCK: OnceLock<AsyncMutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| AsyncMutex::new(()))
    }

    const TINY_PNG: &[u8] = &[
        0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, b'I', b'H', b'D',
        b'R', 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1f,
        0x15, 0xc4, 0x89, 0x00, 0x00, 0x00, 0x0a, b'I', b'D', b'A', b'T', 0x78, 0x9c, 0x63, 0x00,
        0x01, 0x00, 0x00, 0x05, 0x00, 0x01, 0x0d, 0x0a, 0x2d, 0xb4, 0x00, 0x00, 0x00, 0x00, b'I',
        b'E', b'N', b'D', 0xae, 0x42, 0x60, 0x82,
    ];

    #[tokio::test]
    async fn test_web_server_security_bootstrap_assets_and_sse() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", tmp.path().join("home"));
        let work = tmp.path().join("proj");
        fs::create_dir_all(&work).unwrap();

        let srv = start_web_server(WebServerOptions {
            port: 0,
            cwd: work.clone(),
            token: None,
            background_mode: true,
            desktop: None,
        })
        .await
        .unwrap();

        let client = reqwest::Client::new();
        let base = format!("http://127.0.0.1:{}", srv.port);

        // 1. Foreign Host header is rejected (DNS rebinding defense)
        let bad_host = client
            .get(format!("{base}/"))
            .header("Host", "evil.example.com")
            .send()
            .await
            .unwrap();
        assert_eq!(bad_host.status().as_u16(), 403);

        // 2. Valid GET /?token=... serves themed index.html + CSP
        let idx_resp = client.get(&srv.url).send().await.unwrap();
        assert_eq!(idx_resp.status().as_u16(), 200);
        assert!(idx_resp.headers().get("content-security-policy").is_some());
        let html = idx_resp.text().await.unwrap();
        assert!(html.contains("data-theme=\"dark\""));

        // 3. Embedded static frontend JS asset (`app.js`) loads zero-config
        let js_resp = client.get(format!("{base}/app.js")).send().await.unwrap();
        assert_eq!(js_resp.status().as_u16(), 200);
        let js_bytes = js_resp.bytes().await.unwrap();
        assert!(js_bytes.len() > 100_000);

        // 4. Ticket minting, `held` renewal invariance, and synchronous bootstrap.js
        let t1: Value = client
            .get(format!(
                "{base}/api/ticket?scope=%2Fapi%2Fworkbench%2Fbootstrap.js"
            ))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let ticket = t1["ticket"].as_str().unwrap().to_string();

        let t2: Value = client
            .get(format!(
                "{base}/api/ticket?scope=%2Fapi%2Fworkbench%2Fbootstrap.js&held={ticket}"
            ))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(t2["ticket"].as_str().unwrap(), ticket);

        let boot_js = client
            .get(format!("{base}/api/workbench/bootstrap.js?ticket={ticket}"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(boot_js.starts_with("window.freehandSavedState="));

        // 5. Trust project + create session + verify SSE `hello` frame
        client
            .post(format!("{base}/api/trust"))
            .bearer_auth(&srv.token)
            .json(&json!({ "cwd": work.to_string_lossy(), "trusted": true }))
            .send()
            .await
            .unwrap();

        let created: Value = client
            .post(format!("{base}/api/sessions"))
            .bearer_auth(&srv.token)
            .json(&json!({ "cwd": work.to_string_lossy() }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let sid = created["id"].as_str().unwrap();

        let opened: Value = client
            .get(format!("{base}/api/sessions/{sid}"))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let asset_ticket = opened["asset_ticket"].as_str().unwrap();

        let mut sse_resp = client
            .get(format!(
                "{base}/api/sessions/{sid}/events?ticket={asset_ticket}"
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(sse_resp.status().as_u16(), 200);
        let first_chunk = sse_resp.chunk().await.unwrap().unwrap();
        let first_str = String::from_utf8_lossy(&first_chunk);
        assert!(first_str.contains("id: 0\ndata: "));
        assert!(first_str.contains("\"type\":\"hello\""));

        RunningWebServer::shutdown_state(&srv.state);
    }

    #[tokio::test]
    async fn test_sqlite_state_wal_revisions_and_subkey_merging() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home_sqlite");
        std::env::set_var("FREEHAND_HOME", &home);

        let store = WorkbenchStateStore::load();
        let db_path = home.join("workbench.sqlite3");
        assert!(db_path.is_file());
        assert!(store.byte_size() > 0);

        // Verify WAL mode is active on the SQLite database
        {
            let check_conn = rusqlite::Connection::open(&db_path).unwrap();
            let mode: String = check_conn
                .query_row("PRAGMA journal_mode", [], |r| r.get(0))
                .unwrap();
            assert_eq!(mode.to_lowercase(), "wal");
        }

        // 1. Monotonic (key, client, seq) revision guard on scalar keys
        let mut c1 = Map::new();
        c1.insert("theme".into(), json!("light"));
        store.apply_changes(&c1, Some("tab-1"), Some(5));
        assert_eq!(store.snapshot_json()["theme"], "light");

        // Stale (seq=4) and duplicate (seq=5) from tab-1 are ignored
        let mut c_stale = Map::new();
        c_stale.insert("theme".into(), json!("dark"));
        store.apply_changes(&c_stale, Some("tab-1"), Some(4));
        assert_eq!(store.snapshot_json()["theme"], "light");
        store.apply_changes(&c_stale, Some("tab-1"), Some(5));
        assert_eq!(store.snapshot_json()["theme"], "light");

        // Higher seq (seq=6) applies
        store.apply_changes(&c_stale, Some("tab-1"), Some(6));
        assert_eq!(store.snapshot_json()["theme"], "dark");

        // 2. Per-subkey dictionary merging across `freehand.drafts`, `freehand.seen`, etc.
        let mut d1 = Map::new();
        d1.insert(
            "freehand.drafts".into(),
            json!({ "sess-a": "hello <script>", "sess-b": "initial b" }),
        );
        d1.insert("freehand.seen".into(), json!({ "sess-a": 100 }));
        store.apply_changes(&d1, Some("tab-1"), Some(10));

        // Tab-2 updates `sess-c` independently without clobbering `sess-a` or `sess-b`
        let mut d2 = Map::new();
        d2.insert("freehand.drafts".into(), json!({ "sess-c": "from tab 2" }));
        store.apply_changes(&d2, Some("tab-2"), Some(1));

        // Stale seq=9 from tab-1 cannot overwrite `sess-a`, CAN write untouched subkey `sess-d`
        let mut d3 = Map::new();
        d3.insert(
            "freehand.drafts".into(),
            json!({ "sess-a": "stale overwrite", "sess-d": "new subkey" }),
        );
        store.apply_changes(&d3, Some("tab-1"), Some(9));

        // Delete `sess-b` with seq=11
        let mut d4 = Map::new();
        d4.insert("freehand.drafts".into(), json!({ "sess-b": null }));
        store.apply_changes(&d4, Some("tab-1"), Some(11));

        let snap = store.snapshot_json();
        let drafts_parsed: Value =
            serde_json::from_str(snap["freehand.drafts"].as_str().unwrap()).unwrap();
        assert_eq!(drafts_parsed["sess-a"], "hello <script>");
        assert!(drafts_parsed.get("sess-b").is_none());
        assert_eq!(drafts_parsed["sess-c"], "from tab 2");
        assert_eq!(drafts_parsed["sess-d"], "new subkey");

        // XSS-safe `<` escaping in bootstrap_js()
        let boot = store.bootstrap_js();
        assert!(!boot.contains("<script>"));
        assert!(boot.contains("\\u003cscript>"));

        // Unknown top-level key rejected by try_apply_changes
        let mut bad = Map::new();
        bad.insert("evil_key".into(), json!("nope"));
        assert!(store.try_apply_changes(&bad, None, None).is_err());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_pty_terminal_real_posix_tty_and_tiocswinsz_resize() {
        let tmp = tempfile::tempdir().unwrap();
        let hub = TerminalHub::default();

        let started = hub
            .start("sess-pty", tmp.path(), Some("Dev Shell"), None)
            .await
            .unwrap();
        let tid = started["id"].as_str().unwrap().to_string();
        assert_eq!(hub.dimensions(&tid), Some((24, 80)));

        // Query TTY check + initial window size (`24 80`) inside the live PTY
        hub.write_input(
            &tid,
            "python3 -c 'import os,fcntl,termios,struct; r,c,_,_=struct.unpack(\"HHHH\",fcntl.ioctl(0,termios.TIOCGWINSZ,b\"\\0\"*8)); print(f\"PTY_CHECK:{os.isatty(0)}:{r}x{c}\")'\r",
        )
        .await
        .unwrap();

        let mut saw_initial = false;
        let mut cursor = 0usize;
        let mut accumulated = String::new();
        for _ in 0..120 {
            tokio::time::sleep(Duration::from_millis(50)).await;
            let list = hub.list_for_session("sess-pty", Some(&tid), cursor);
            let item = &list[0];
            accumulated.push_str(item["output"].as_str().unwrap_or(""));
            cursor = item["cursor"].as_u64().unwrap() as usize;
            if accumulated.contains("PTY_CHECK:True:24x80") {
                saw_initial = true;
                break;
            }
        }
        assert!(saw_initial, "timed out waiting for initial 24x80 PTY size");

        // Resize dynamically via TIOCSWINSZ to 42x132 and verify inside the running shell
        let resized = hub.resize(&tid, 42, 132).unwrap();
        assert_eq!(resized, (42, 132));

        hub.write_input(
            &tid,
            "python3 -c 'import fcntl,termios,struct; r,c,_,_=struct.unpack(\"HHHH\",fcntl.ioctl(0,termios.TIOCGWINSZ,b\"\\0\"*8)); print(f\"RESIZED_TO:{r}x{c}\")'\r",
        )
        .await
        .unwrap();

        let mut saw_resized = false;
        for _ in 0..120 {
            tokio::time::sleep(Duration::from_millis(50)).await;
            let list = hub.list_for_session("sess-pty", Some(&tid), cursor);
            let item = &list[0];
            accumulated.push_str(item["output"].as_str().unwrap_or(""));
            cursor = item["cursor"].as_u64().unwrap() as usize;
            if accumulated.contains("RESIZED_TO:42x132") {
                saw_resized = true;
                break;
            }
        }
        assert!(saw_resized, "timed out waiting for updated 42x132 PTY size");

        hub.close(&tid).await;
        assert_eq!(hub.count(), 0);
    }

    #[tokio::test]
    async fn test_html_preview_separate_origin_grants_security_and_routes() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", tmp.path().join("home_preview"));
        let work = tmp.path().join("site");
        let outside = tmp.path().join("outside");
        fs::create_dir_all(&work).unwrap();
        fs::create_dir_all(&outside).unwrap();

        fs::write(
            work.join("index.html"),
            "<!doctype html><html><link rel='stylesheet' href='app.css'><body>Hello Preview</body></html>",
        )
        .unwrap();
        fs::write(work.join("app.css"), "body { color: teal; }").unwrap();
        fs::write(work.join(".env"), "SECRET_KEY=do_not_leak").unwrap();
        fs::write(outside.join("leak.html"), "<h1>Outside Root</h1>").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(outside.join("leak.html"), work.join("escape.html")).unwrap();

        let srv = start_web_server(WebServerOptions {
            port: 0,
            cwd: work.clone(),
            token: None,
            background_mode: true,
            desktop: None,
        })
        .await
        .unwrap();

        let client = reqwest::Client::new();
        let base = format!("http://127.0.0.1:{}", srv.port);

        client
            .post(format!("{base}/api/trust"))
            .bearer_auth(&srv.token)
            .json(&json!({ "cwd": work.to_string_lossy(), "trusted": true }))
            .send()
            .await
            .unwrap();

        let created: Value = client
            .post(format!("{base}/api/sessions"))
            .bearer_auth(&srv.token)
            .json(&json!({ "cwd": work.to_string_lossy() }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let sid = created["id"].as_str().unwrap();

        // Request file-preview on index.html -> mints separate-origin preview_url
        let preview_meta: Value = client
            .get(format!(
                "{base}/api/sessions/{sid}/file-preview?path=index.html"
            ))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(preview_meta["kind"], "html");
        let preview_url = preview_meta["preview_url"].as_str().unwrap();
        let preview_port = srv.state.html_previews.port().await.unwrap();
        assert_ne!(
            preview_port, srv.port,
            "preview server MUST run on a separate port/origin"
        );
        assert!(preview_url.starts_with(&format!("http://127.0.0.1:{preview_port}/")));

        // 1. Fetch HTML over preview origin -> 200 + sandbox CSP
        let html_resp = client.get(preview_url).send().await.unwrap();
        assert_eq!(html_resp.status().as_u16(), 200);
        assert_eq!(
            html_resp
                .headers()
                .get("content-security-policy")
                .unwrap()
                .to_str()
                .unwrap(),
            PREVIEW_CSP
        );
        assert!(html_resp.text().await.unwrap().contains("Hello Preview"));

        // 2. Sibling static asset under same grant works
        let base_grant_url = preview_url.trim_end_matches("index.html");
        let css_resp = client
            .get(format!("{base_grant_url}app.css"))
            .send()
            .await
            .unwrap();
        assert_eq!(css_resp.status().as_u16(), 200);
        assert!(css_resp
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("text/css"));

        // 3. Host header mismatch (`localhost:<preview_port>` or `evil.com`) is blocked with 403
        let bad_host = client
            .get(preview_url)
            .header("Host", format!("localhost:{preview_port}"))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_host.status().as_u16(), 403);

        // 4. Dotfiles (`.env`) and symlinks escaping root (`escape.html`) are blocked with 404
        let dot_resp = client
            .get(format!("{base_grant_url}.env"))
            .send()
            .await
            .unwrap();
        assert_eq!(dot_resp.status().as_u16(), 404);

        #[cfg(unix)]
        {
            let sym_resp = client
                .get(format!("{base_grant_url}escape.html"))
                .send()
                .await
                .unwrap();
            assert_eq!(sym_resp.status().as_u16(), 404);
        }

        RunningWebServer::shutdown_state(&srv.state);
    }

    #[tokio::test]
    async fn test_rewind_revert_files_put_back_and_export_routes() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", tmp.path().join("home_rewind"));
        let work = tmp.path().join("repo");
        fs::create_dir_all(&work).unwrap();
        fs::write(work.join("main.txt"), "line 1\nline 2\nline 3\n").unwrap();

        let srv = start_web_server(WebServerOptions {
            port: 0,
            cwd: work.clone(),
            token: None,
            background_mode: true,
            desktop: None,
        })
        .await
        .unwrap();

        let client = reqwest::Client::new();
        let base = format!("http://127.0.0.1:{}", srv.port);

        client
            .post(format!("{base}/api/trust"))
            .bearer_auth(&srv.token)
            .json(&json!({ "cwd": work.to_string_lossy(), "trusted": true }))
            .send()
            .await
            .unwrap();

        let created: Value = client
            .post(format!("{base}/api/sessions"))
            .bearer_auth(&srv.token)
            .json(&json!({ "cwd": work.to_string_lossy() }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let sid = created["id"].as_str().unwrap().to_string();

        // Populate 2 turns with real shadow-git snapshots, transcript, messages.json, and journal
        {
            let ctrl = srv.state.hub.get_or_load(&sid).unwrap();
            let mut g = ctrl.inner.lock().unwrap();
            g.session.record.title = "Refactor Session".into();
            g.session.save_record().unwrap();

            let snaps = SnapshotManager::new(&work, &g.session.dir, &sid);
            let mut tm = TranscriptManager::load_or_init(&g.session.dir).unwrap();

            // Turn 0
            let cp0 = snaps.checkpoint("First prompt").unwrap().unwrap();
            g.session
                .append_message_index(tm.items.len(), Some(cp0.commit.clone()), "First prompt")
                .unwrap();
            tm.push_user_message("openai-responses", "First prompt", &[]);
            tm.items.push(json!({
                "type": "message",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": "Edited main.txt in turn 0." }]
            }));
            tm.save(true).unwrap();
            g.session.append_journal(
                "user",
                1,
                json!({"text": "First prompt", "images": 0, "n": 0}),
            );
            g.session.append_journal(
                "assistant",
                1,
                json!({"text": "Edited main.txt in turn 0."}),
            );
            fs::write(work.join("main.txt"), "agent turn 0\nline 2\nline 3\n").unwrap();
            snaps.finish_checkpoint().unwrap();

            // Turn 1
            let cp1 = snaps.checkpoint("Second prompt").unwrap().unwrap();
            g.session
                .append_message_index(tm.items.len(), Some(cp1.commit.clone()), "Second prompt")
                .unwrap();
            tm.push_user_message("openai-responses", "Second prompt", &[]);
            tm.items.push(json!({
                "type": "message",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": "Added extra.txt in turn 1." }]
            }));
            tm.save(true).unwrap();
            g.session.append_journal(
                "user",
                2,
                json!({"text": "Second prompt", "images": 0, "n": 1}),
            );
            g.session.append_journal(
                "assistant",
                2,
                json!({"text": "Added extra.txt in turn 1."}),
            );
            fs::write(work.join("extra.txt"), "created by turn 1\n").unwrap();
            fs::write(work.join("keep.txt"), "created by turn 1 too\n").unwrap();
            snaps.finish_checkpoint().unwrap();
        }

        let ctrl = srv.state.hub.get_or_load(&sid).unwrap();
        let messages_path = ctrl.inner.lock().unwrap().session.dir.join("messages.json");
        let original = fs::read(&messages_path).unwrap();
        let mut missing: Value = serde_json::from_slice(&original).unwrap();
        missing[0]["commit"] = Value::Null;
        fs::write(&messages_path, serde_json::to_vec(&missing).unwrap()).unwrap();
        let unavailable = client
            .get(format!("{base}/api/sessions/{sid}/rewind-preview?n=0"))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap();
        assert!(unavailable["off"].is_string());
        post_json(
            &srv,
            &format!("sessions/{sid}/rewind"),
            json!({"n":0,"what":"both"}),
            409,
        )
        .await;
        assert!(work.join("extra.txt").exists());
        assert_eq!(
            ctrl.inner
                .lock()
                .unwrap()
                .session
                .load_messages_index()
                .len(),
            2
        );
        fs::write(messages_path, original).unwrap();

        // 1. Standalone HTML & Markdown export
        let html_exp = client
            .get(format!("{base}/api/sessions/{sid}/export"))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap();
        assert_eq!(html_exp.status().as_u16(), 200);
        assert!(html_exp
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("text/html"));
        assert!(html_exp
            .headers()
            .get("content-disposition")
            .unwrap()
            .to_str()
            .unwrap()
            .contains("attachment"));
        let html_body = html_exp.text().await.unwrap();
        assert!(html_body.contains("<!doctype html>"));
        assert!(html_body.contains("First prompt"));
        assert!(html_body.contains("Added extra.txt in turn 1."));

        let md_exp = client
            .get(format!("{base}/api/sessions/{sid}/export?format=md"))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap();
        assert_eq!(md_exp.status().as_u16(), 200);
        assert!(md_exp
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("text/markdown"));
        let md_body = md_exp.text().await.unwrap();
        assert!(md_body.contains("# Refactor Session"));
        assert!(md_body.contains("## You"));
        assert!(md_body.contains("Second prompt"));

        // 2. Selective file revert (`POST /api/sessions/{sid}/revert-files`)
        let rev_res: Value = client
            .post(format!("{base}/api/sessions/{sid}/revert-files"))
            .bearer_auth(&srv.token)
            .json(&json!({ "paths": ["extra.txt"] }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(rev_res["files"].as_array().unwrap().len(), 1);
        assert!(!work.join("extra.txt").exists());
        assert!(work.join("keep.txt").exists());

        // 3. Simulate conflicting post-turn user edit on `main.txt`, check `rewind-preview`
        fs::write(
            work.join("main.txt"),
            "USER CONFLICTING EDIT\nline 2\nline 3\n",
        )
        .unwrap();

        let preview: Value = client
            .get(format!("{base}/api/sessions/{sid}/rewind-preview?n=0"))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let files_arr = preview["files"].as_array().unwrap();
        let main_prev = files_arr
            .iter()
            .find(|f| f["path"] == "main.txt")
            .expect("main.txt in rewind preview");
        assert_eq!(main_prev["conflict"], true);

        // Non-forced rewind refuses to overwrite user conflict (409)
        let refused = client
            .post(format!("{base}/api/sessions/{sid}/rewind"))
            .bearer_auth(&srv.token)
            .json(&json!({ "n": 0, "what": "both", "force": false }))
            .send()
            .await
            .unwrap();
        assert_eq!(refused.status().as_u16(), 409);
        assert_eq!(
            fs::read_to_string(work.join("main.txt")).unwrap(),
            "USER CONFLICTING EDIT\nline 2\nline 3\n"
        );

        // Forced rewind (`force: true, what: "both"`) rewinds code & conversation and records backup
        let rewound: Value = client
            .post(format!("{base}/api/sessions/{sid}/rewind"))
            .bearer_auth(&srv.token)
            .json(&json!({ "n": 0, "what": "both", "force": true }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(rewound["text"], "First prompt");
        assert_eq!(rewound["conversation"], true);
        assert_eq!(rewound["overwritten"], json!(["main.txt"]));
        assert_eq!(rewound["history"].as_array().unwrap().len(), 0);
        assert_eq!(
            fs::read_to_string(work.join("main.txt")).unwrap(),
            "line 1\nline 2\nline 3\n"
        );
        assert!(!work.join("keep.txt").exists());

        // 4. `put-back` restores the user's overwritten changes!
        let put_back: Value = client
            .post(format!("{base}/api/sessions/{sid}/put-back"))
            .bearer_auth(&srv.token)
            .json(&json!({}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(put_back["files"].as_array().unwrap().len(), 1);
        assert_eq!(
            fs::read_to_string(work.join("main.txt")).unwrap(),
            "USER CONFLICTING EDIT\nline 2\nline 3\n"
        );

        RunningWebServer::shutdown_state(&srv.state);
    }

    #[tokio::test]
    async fn test_events_steer_images_pagination_oauth_mcp_and_workbench_routes() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", tmp.path().join("home_full"));
        std::env::set_var("FREEHAND_OAUTH_PORT", "0");
        let work = tmp.path().join("gitproj");
        fs::create_dir_all(&work).unwrap();

        // Initialize a real git repo for extended git route tests
        StdCommand::new("git")
            .args(["init", "-q"])
            .current_dir(&work)
            .status()
            .unwrap();
        StdCommand::new("git")
            .args(["config", "user.email", "test@example.com"])
            .current_dir(&work)
            .status()
            .unwrap();
        StdCommand::new("git")
            .args(["config", "user.name", "Test"])
            .current_dir(&work)
            .status()
            .unwrap();
        fs::write(
            work.join("data.csv"),
            "name,score\n\"Alice, A.\",95\nBob,88\n",
        )
        .unwrap();
        StdCommand::new("git")
            .args(["add", "data.csv"])
            .current_dir(&work)
            .status()
            .unwrap();
        StdCommand::new("git")
            .args(["commit", "-q", "-m", "initial"])
            .current_dir(&work)
            .status()
            .unwrap();

        let srv = start_web_server(WebServerOptions {
            port: 0,
            cwd: work.clone(),
            token: None,
            background_mode: true,
            desktop: None,
        })
        .await
        .unwrap();

        let client = reqwest::Client::new();
        let base = format!("http://127.0.0.1:{}", srv.port);

        client
            .post(format!("{base}/api/trust"))
            .bearer_auth(&srv.token)
            .json(&json!({ "cwd": work.to_string_lossy(), "trusted": true }))
            .send()
            .await
            .unwrap();

        let created: Value = client
            .post(format!("{base}/api/sessions"))
            .bearer_auth(&srv.token)
            .json(&json!({ "cwd": work.to_string_lossy() }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let sid = created["id"].as_str().unwrap().to_string();

        // 1. Verify 3 new AgentEvent variants + live steer channel delivery on SessionController
        let ctrl = srv.state.hub.get_or_load(&sid).unwrap();
        let mut broadcast_rx = ctrl.broadcast_tx.subscribe();

        ctrl.handle_agent_event(AgentEvent::CompactionStart);
        assert_eq!(ctrl.state_json()["doing"]["kind"], "compacting");
        let ev1 = broadcast_rx.recv().await.unwrap();
        assert_eq!(ev1.payload["type"], "compaction_start");

        ctrl.handle_agent_event(AgentEvent::Compaction {
            note: "Compacted 10k -> 2k tokens".into(),
        });
        let ev2 = broadcast_rx.recv().await.unwrap();
        assert_eq!(ev2.payload["type"], "compaction");
        assert_eq!(ev2.payload["note"], "Compacted 10k -> 2k tokens");
        assert!(ev2.payload["state"].is_object());

        ctrl.handle_agent_event(AgentEvent::TransportFallback {
            message: "WebSocket unavailable; using HTTPS SSE".into(),
            detail: "HTTP 400".into(),
        });
        let ev3 = broadcast_rx.recv().await.unwrap();
        assert_eq!(ev3.payload["type"], "transport_fallback");
        assert_eq!(
            ctrl.state_json()["transport_notice"]["message"],
            "WebSocket unavailable; using HTTPS SSE"
        );

        let usage = freehand_core::session::TokenTotals {
            input_tokens: 300,
            cached_tokens: 100,
            output_tokens: 40,
        };
        ctrl.handle_agent_event(AgentEvent::Usage(usage));
        let event = broadcast_rx.recv().await.unwrap();
        assert_eq!(event.payload["type"], "usage");
        assert_eq!(event.payload["usage"], json!(usage));
        assert_eq!(ctrl.state_json()["usage"], json!(usage));

        // Attach a live steer channel while busy + test queued image storage + live steer delivery
        let (steer_tx, mut steer_rx) = mpsc::unbounded_channel::<String>();
        {
            let mut g = ctrl.inner.lock().unwrap();
            g.busy = true;
            g.steer_tx = Some(steer_tx);
        }

        let steer_resp: Value = client
            .post(format!("{base}/api/sessions/{sid}/message"))
            .bearer_auth(&srv.token)
            .json(&json!({ "text": "Focus on edge cases!", "mode": "steer" }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(steer_resp["result"], "queued");
        assert_eq!(steer_rx.recv().await.unwrap(), "Focus on edge cases!");

        // Queue a message with a base64 PNG image while busy -> stored in queued-images/0001.png
        let b64_png = base64::engine::general_purpose::STANDARD.encode(TINY_PNG);
        assert_eq!(ctrl.state_json()["image_max_bytes"], 4_000_000);
        let too_many = client
            .post(format!("{base}/api/sessions/{sid}/message"))
            .bearer_auth(&srv.token)
            .json(&json!({"images": vec![json!({"data": b64_png}); 8], "pictures": ["0001.png"]}))
            .send()
            .await
            .unwrap();
        assert_eq!(too_many.status().as_u16(), 413);
        ctrl.inner
            .lock()
            .unwrap()
            .session
            .config
            .extra
            .insert("image_max_bytes".into(), json!(16));
        assert_eq!(ctrl.state_json()["image_max_bytes"], 16);
        let over_budget = client
            .post(format!("{base}/api/sessions/{sid}/message"))
            .bearer_auth(&srv.token)
            .json(&json!({"images": [{"data": b64_png}]}))
            .send()
            .await
            .unwrap();
        assert_eq!(over_budget.status().as_u16(), 413);
        ctrl.inner
            .lock()
            .unwrap()
            .session
            .config
            .extra
            .remove("image_max_bytes");
        let invalid = client
            .post(format!("{base}/api/sessions/{sid}/message"))
            .bearer_auth(&srv.token)
            .json(&json!({"images": [{"name": "invalid.png", "data": "dGV4dA=="}]}))
            .send()
            .await
            .unwrap();
        assert_eq!(invalid.status().as_u16(), 400);
        let q_resp: Value = client
            .post(format!("{base}/api/sessions/{sid}/message"))
            .bearer_auth(&srv.token)
            .json(&json!({
                "text": "Check this screenshot",
                "mode": "queue",
                "images": [{ "name": "shot.png", "data": b64_png }]
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(q_resp["result"], "queued");

        let opened: Value = client
            .get(format!("{base}/api/sessions/{sid}?history=recent"))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let ticket = opened["asset_ticket"].as_str().unwrap().to_string();

        // Fetch queued image using asset ticket
        let q_img_resp = client
            .get(format!(
                "{base}/api/sessions/{sid}/queued-images/0001.png?ticket={ticket}"
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(q_img_resp.status().as_u16(), 200);
        assert_eq!(q_img_resp.bytes().await.unwrap().as_ref(), TINY_PNG);
        let stale_id = json!({"queue_id":"already-consumed", "text":"Check this screenshot"});
        post_json(&srv, &format!("sessions/{sid}/unqueue"), stale_id, 409).await;
        assert_eq!(ctrl.inner.lock().unwrap().queue.len(), 1);

        // Store a direct session image & verify `/images/0001.png` + history pagination
        {
            let mut g = ctrl.inner.lock().unwrap();
            g.busy = false;
            g.steer_tx = None;
            g.queue.clear();
            crate::controller::store_session_image(&g.session.dir, TINY_PNG).unwrap();
            g.session.append_journal(
                "user",
                1,
                json!({ "text": "Turn with image", "images": 1, "n": 0 }),
            );
            g.session
                .append_journal("assistant", 1, json!({ "text": "Looks good!" }));
        }

        let img_resp = client
            .get(format!(
                "{base}/api/sessions/{sid}/images/0001.png?ticket={ticket}"
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(img_resp.status().as_u16(), 200);
        assert_eq!(img_resp.bytes().await.unwrap().as_ref(), TINY_PNG);

        let sent_page: Value = client
            .get(format!("{base}/api/sessions/{sid}?history=sent"))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(sent_page["sent"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s == "Turn with image"));

        // 2. Suggestion returns "disabled" when `next_question` is false
        let sug_off: Value = client
            .post(format!("{base}/api/sessions/{sid}/suggestion"))
            .bearer_auth(&srv.token)
            .json(&json!({ "turn": "turn-123" }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(sug_off["status"], "disabled");

        // 3. ChatGPT OAuth Live Browser Sign-In (`POST /api/login` + `GET /api/settings`)
        let login_res: Value = client
            .post(format!("{base}/api/login"))
            .bearer_auth(&srv.token)
            .json(&json!({ "service": "chatgpt" }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let auth_url = login_res["signin"]["url"].as_str().unwrap();
        assert!(auth_url.contains("/api/accounts/authorize?"));
        assert_eq!(login_res["signin"]["done"], false);
        assert_eq!(login_res["signin"]["service"], "chatgpt");

        let settings_res: Value = client
            .get(format!("{base}/api/settings"))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(settings_res["signin"]["url"], auth_url);
        assert_eq!(settings_res["signin"]["done"], false);

        // 4. MCP add / remove
        let mcp_added: Value = client
            .post(format!("{base}/api/mcp"))
            .bearer_auth(&srv.token)
            .json(&json!({
                "name": "demo-mcp",
                "command_line": "echo hello",
                "pairs_line": "FOO=bar"
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(mcp_added["mcp"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["name"] == "demo-mcp"));

        let mcp_removed: Value = client
            .post(format!("{base}/api/mcp"))
            .bearer_auth(&srv.token)
            .json(&json!({ "name": "demo-mcp", "remove": true }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(!mcp_removed["mcp"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["name"] == "demo-mcp"));

        // 5. Workbench Multi-Connection CRUD, CSV, Scripts, Skill, Advanced, Save-As, Extended Git
        let offline_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let offline_addr = offline_listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(offline_listener, axum::Router::new()).await;
        });
        let conn_saved: Value = client
            .post(format!("{base}/api/workbench/connection"))
            .bearer_auth(&srv.token)
            .json(&json!({
                "operation": "save",
                "name": "Local Ollama",
                "config": {
                    "provider": "openai-chat",
                    "api_base": format!("http://{offline_addr}/v1"),
                    "auth": "none",
                    "model": "qwen3-coder"
                }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let cid = conn_saved["id"].as_str().unwrap().to_string();
        assert_eq!(conn_saved["ok"], true);

        let conn_models_res: Value = client
            .post(format!("{base}/api/workbench/connection-models"))
            .bearer_auth(&srv.token)
            .json(&json!({ "id": cid }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(conn_models_res["current"], "qwen3-coder");

        let conns_list: Value = client
            .get(format!("{base}/api/workbench/connections"))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(conns_list["items"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["id"] == cid));

        let csv_res: Value = client
            .get(format!(
                "{base}/api/workbench/csv?session={sid}&path=data.csv"
            ))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            csv_res["rows"],
            json!([["name", "score"], ["Alice, A.", "95"], ["Bob", "88"]])
        );

        let scripts_saved: Value = client
            .post(format!("{base}/api/workbench/scripts"))
            .bearer_auth(&srv.token)
            .json(&json!({
                "session": sid,
                "items": [{ "name": "Test", "command": "cargo test", "setup": false }]
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(scripts_saved["items"].as_array().unwrap().len(), 1);

        let skill_saved: Value = client
            .post(format!("{base}/api/workbench/skill"))
            .bearer_auth(&srv.token)
            .json(&json!({
                "name": "rust-audit",
                "text": "---\ndescription: Audit Rust\n---\nCheck unsafe blocks."
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(skill_saved["ok"], true);

        let skills_list: Value = client
            .get(format!("{base}/api/workbench/skills"))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(skills_list["items"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s["name"] == "rust-audit"));

        let adv_saved: Value = client
            .post(format!("{base}/api/workbench/advanced"))
            .bearer_auth(&srv.token)
            .json(&json!({ "values": { "bash_timeout_s": 180 } }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(adv_saved["ok"], true);

        let dest_copy = tmp.path().join("exported_data.csv");
        let save_as_res: Value = client
            .post(format!("{base}/api/workbench/save-as"))
            .bearer_auth(&srv.token)
            .json(&json!({
                "session": sid,
                "path": "data.csv",
                "destination": dest_copy.to_string_lossy()
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(dest_copy.is_file());
        assert!(save_as_res["path"].as_str().is_some());

        // Extended Git actions: branch-create, stash, stash-pop
        let br_res = client
            .post(format!("{base}/api/workbench/git"))
            .bearer_auth(&srv.token)
            .json(&json!({ "session": sid, "action": "branch-create", "branch": "feat/test" }))
            .send()
            .await
            .unwrap();
        assert_eq!(br_res.status().as_u16(), 200);

        fs::write(work.join("wip.txt"), "work in progress\n").unwrap();
        let stash_res = client
            .post(format!("{base}/api/workbench/git"))
            .bearer_auth(&srv.token)
            .json(&json!({ "session": sid, "action": "stash" }))
            .send()
            .await
            .unwrap();
        assert_eq!(stash_res.status().as_u16(), 200);
        assert!(!work.join("wip.txt").exists());

        let pop_res = client
            .post(format!("{base}/api/workbench/git"))
            .bearer_auth(&srv.token)
            .json(&json!({ "session": sid, "action": "stash-pop" }))
            .send()
            .await
            .unwrap();
        assert_eq!(pop_res.status().as_u16(), 200);
        assert!(work.join("wip.txt").is_file());

        std::env::remove_var("FREEHAND_OAUTH_PORT");
        RunningWebServer::shutdown_state(&srv.state);
    }

    #[tokio::test]
    async fn test_live_async_suggestion_and_mcp_tools_discovery() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", tmp.path().join("home_async"));
        std::env::set_var("OPENAI_API_KEY", "sk-test-local-mock");
        let work = tmp.path().join("proj_async");
        fs::create_dir_all(&work).unwrap();

        // Spin up a local mock OpenAI Chat Completions SSE endpoint for next-question suggestion generation
        let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_port = mock_listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            use axum::{routing::post, Router};
            let app = Router::new().route(
                "/v1/chat/completions",
                post(|| async {
                    let sse = concat!(
                        "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Run the integration tests now\"}}]}\n\n",
                        "data: [DONE]\n\n"
                    );
                    (
                        [("Content-Type", "text/event-stream; charset=utf-8")],
                        sse,
                    )
                }),
            );
            let _ = axum::serve(mock_listener, app).await;
        });

        let srv = start_web_server(WebServerOptions {
            port: 0,
            cwd: work.clone(),
            token: None,
            background_mode: true,
            desktop: None,
        })
        .await
        .unwrap();

        let client = reqwest::Client::new();
        let base = format!("http://127.0.0.1:{}", srv.port);

        // 1. Register a minimal Python stdio MCP server and query `GET /api/mcp/echo-mcp/tools`
        let mcp_script = tmp.path().join("mock_mcp.py");
        fs::write(
            &mcp_script,
            r#"import sys, json
for line in sys.stdin:
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"protocolVersion":"2025-06-18","capabilities":{},"serverInfo":{"name":"mock","version":"1.0"}}}) + "\n")
        sys.stdout.flush()
    elif method == "tools/list":
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"tools":[{"name":"ping_tool","description":"Pings target host","inputSchema":{"type":"object"}}]}} ) + "\n")
        sys.stdout.flush()
"#,
        )
        .unwrap();

        client
            .post(format!("{base}/api/mcp"))
            .bearer_auth(&srv.token)
            .json(&json!({
                "name": "echo-mcp",
                "command": "python3",
                "args": [mcp_script.to_string_lossy()]
            }))
            .send()
            .await
            .unwrap();

        let tools_res: Value = client
            .get(format!("{base}/api/mcp/echo-mcp/tools"))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(tools_res["tools"][0]["name"], "ping_tool");
        assert_eq!(tools_res["tools"][0]["description"], "Pings target host");

        // 2. Enable `next_question` and verify async `POST /api/sessions/{sid}/suggestion` emits SSE `"suggestion"`
        client
            .post(format!("{base}/api/trust"))
            .bearer_auth(&srv.token)
            .json(&json!({ "cwd": work.to_string_lossy(), "trusted": true }))
            .send()
            .await
            .unwrap();

        let created: Value = client
            .post(format!("{base}/api/sessions"))
            .bearer_auth(&srv.token)
            .json(&json!({ "cwd": work.to_string_lossy() }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let sid = created["id"].as_str().unwrap().to_string();

        let ctrl = srv.state.hub.get_or_load(&sid).unwrap();
        {
            let mut g = ctrl.inner.lock().unwrap();
            g.session.config.provider = "openai-chat".into();
            g.session.config.api_base = format!("http://127.0.0.1:{mock_port}/v1");
            g.session.config.api_key_env = Some("OPENAI_API_KEY".into());
            g.session.config.model = "gpt-4.1".into();
            g.session
                .config
                .extra
                .insert("next_question".into(), json!(true));
            g.session.save_config().unwrap();
            g.session.append_journal(
                "user",
                1,
                json!({ "text": "I just implemented the new parser.", "images": 0, "n": 0 }),
            );
            g.session.append_journal(
                "assistant",
                1,
                json!({ "text": "The parser module compiles cleanly." }),
            );
            g.suggestion_turn = Some("turn-abc".into());
        }

        let mut rx = ctrl.broadcast_tx.subscribe();
        let pending_sug: Value = client
            .post(format!("{base}/api/sessions/{sid}/suggestion"))
            .bearer_auth(&srv.token)
            .json(&json!({ "turn": "turn-abc" }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(pending_sug["status"], "pending");

        let emitted = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let ev = rx.recv().await.unwrap();
                if ev.payload["type"] == "suggestion" {
                    return ev.payload;
                }
            }
        })
        .await
        .expect("timed out waiting for SSE suggestion event");

        assert_eq!(emitted["status"], "ready");
        assert_eq!(emitted["turn"], "turn-abc");
        assert_eq!(emitted["text"], "Run the integration tests now");

        std::env::remove_var("OPENAI_API_KEY");
        RunningWebServer::shutdown_state(&srv.state);
    }

    #[tokio::test]
    async fn explicit_chatgpt_does_not_fall_back_to_a_gateway_key() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", tmp.path());
        // Use an already populated test variable without needing any real provider credentials.
        let mut profile = json!({
            "auth": "chatgpt",
            "gateway": {"api_base": "https://example.invalid/v1", "api_key_env": "FREEHAND_HOME"},
        });
        let status = workbench::compute_connection_credential(profile.as_object().unwrap());
        assert_eq!(status["ready"], false);
        assert_eq!(status["variable"], "");

        profile["auth"] = json!("auto");
        let status = workbench::compute_connection_credential(profile.as_object().unwrap());
        assert_eq!(status["ready"], true);
        assert_eq!(status["source"], "environment");
    }

    #[tokio::test]
    async fn test_python_sessions_models_scope_and_live_discovery() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        let fh_home = tmp.path().join("home_py_compat");
        fs::create_dir_all(fh_home.join("sessions")).unwrap();
        std::env::set_var("FREEHAND_HOME", &fh_home);

        // Mock OpenAI-compatible /models server for secondary connection
        let models_app = axum::Router::new().route(
            "/v1/models",
            axum::routing::get(|| async {
                axum::Json(json!({
                    "data": [
                        { "id": "router-model-alpha", "context_window": 200000 },
                        { "id": "router-model-beta", "context_length": 128000 }
                    ]
                }))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let _ = axum::serve(listener, models_app).await;
        });
        let local = freehand_core::config::SessionConfig {
            provider: "openai-responses".into(),
            api_base: format!("http://127.0.0.1:{mock_port}/v1"),
            auth: "auto".into(),
            model: "router-model-alpha".into(),
            ..Default::default()
        };
        let models =
            workbench::discover_models_for_config(&local, routes::curated_models_for_provider)
                .await;
        assert_eq!(models, ["router-model-alpha", "router-model-beta"]);

        let work = tmp.path().join("proj");
        fs::create_dir_all(&work).unwrap();
        // A checkout above the system temp directory must not become this session's active project.
        assert!(StdCommand::new("git")
            .args(["init", "-q"])
            .current_dir(&work)
            .status()
            .unwrap()
            .success());
        let work_canon = fs::canonicalize(&work).unwrap();
        let work_str = work_canon.to_string_lossy().to_string();

        // Write Python-style config.json with string trust & two connections
        fs::write(
            fh_home.join("config.json"),
            serde_json::to_string_pretty(&json!({
                "projects": { work_str.clone(): "trusted" },
                "reasoning_effort": "max",
                "model": "gpt-6.3-astra",
                "connections": {
                    "current": {
                        "name": "OpenAI",
                        "config": { "reasoning_effort": "max", "model": "gpt-6.3-astra" }
                    },
                    "gigalegal": {
                        "name": "GigaLegal",
                        "config": {
                            "provider": "openai-chat",
                            "auth": "none",
                            "api_base": format!("http://127.0.0.1:{mock_port}/v1")
                        }
                    }
                },
                "active_connection": "current"
            }))
            .unwrap(),
        )
        .unwrap();

        // Write Python-style session directory
        let sid = "20261218-163706-e101cf";
        let sdir = fh_home.join("sessions").join(sid);
        fs::create_dir_all(sdir.join("log").join("outputs")).unwrap();
        fs::create_dir_all(sdir.join(".state")).unwrap();
        fs::write(
            sdir.join("session.json"),
            serde_json::to_string_pretty(&json!({
                "id": sid,
                "cwd": work_str,
                "project": work_str,
                "created": "2026-12-18T16:37:06+0300",
                "interactive": true,
                "title": "Existing Python Chat"
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            sdir.join("config.json"),
            serde_json::to_string_pretty(&json!({
                "provider": "openai-responses",
                "model": "gpt-6.3-astra",
                "api_base": "https://api.openai.com/v1",
                "auth": "auto",
                "workdir": work_str,
                "reasoning_effort": "max",
                "max_turns": null,
                "connection_id": "current"
            }))
            .unwrap(),
        )
        .unwrap();
        let usage = json!({"input_tokens": 2400, "cached_tokens": 1024, "output_tokens": 57});
        fs::write(sdir.join(".state/meta.json"), usage.to_string()).unwrap();
        let out_txt = sdir.join("log").join("outputs").join("t001_c1.txt");
        fs::write(&out_txt, "$ echo hi\nhi from python\n").unwrap();
        fs::write(
            sdir.join("log").join("journal.jsonl"),
            format!(
                "{}\n{}\n{}\n{}\n",
                json!({"ts": 1766000001.0, "turn": 1, "kind": "user", "text": "Run echo"}),
                json!({"ts": 1766000002.0, "turn": 1, "kind": "tool_call", "tool": "bash", "args": "{\"command\":\"echo hi\"}"}),
                json!({"ts": 1766000002.2, "turn": 1, "kind": "tool_result", "tool": "bash", "exit_code": 0, "killed": false, "duration_s": 0.2, "output": out_txt.to_string_lossy()}),
                json!({"ts": 1766000003.0, "turn": 1, "kind": "assistant", "text": "Done!"})
            ),
        )
        .unwrap();

        let srv = start_web_server(WebServerOptions {
            port: 0,
            cwd: work_canon.clone(),
            token: None,
            background_mode: true,
            desktop: None,
        })
        .await
        .unwrap();

        let client = reqwest::Client::new();
        let base = format!("http://127.0.0.1:{}", srv.port);

        // 1. Overview state must load Python config, trust, and Python session!
        let st_json: Value = client
            .get(format!("{base}/api/state"))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(st_json["trust"], true);
        assert_eq!(st_json["image_input_max"], 20_000_000);
        assert_eq!(st_json["image_max_bytes"], 4_000_000);
        assert_eq!(st_json["model"], "gpt-6.3-astra");
        assert_eq!(st_json["reasoning_effort"], "max");
        assert_eq!(st_json["sessions"].as_array().unwrap().len(), 1);
        assert_eq!(st_json["sessions"][0]["id"], sid);
        let overview_scope = st_json["models_scope"].as_str().unwrap().to_string();

        // 2. GET /api/models MUST return exact matching models_scope so app.js never discards models!
        let models_json: Value = client
            .get(format!("{base}/api/models"))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(models_json["models_scope"], overview_scope);
        assert!(models_json["models"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m == "gpt-6.3-astra"));

        // 3. Opening existing Python session returns matching models_scope AND renders paired tool_call/tool_result!
        let open_json: Value = client
            .get(format!("{base}/api/sessions/{sid}?history=recent"))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(open_json["state"]["usage"], usage);
        let stats: Value = client
            .get(format!("{base}/api/workbench/usage"))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let row = &stats["items"][0];
        assert_eq!(row["service"], open_json["state"]["service"]);
        assert_eq!(row["service"], st_json["service"]);
        assert_eq!(row["input"], 2400);
        assert_eq!(row["output"], 57);

        let sess_scope = open_json["state"]["models_scope"]
            .as_str()
            .unwrap()
            .to_string();
        let hist = open_json["history"].as_array().unwrap();
        assert_eq!(hist.len(), 3);
        assert_eq!(hist[1]["type"], "tool");
        assert_eq!(hist[1]["output"], "hi from python");

        let sess_models: Value = client
            .get(format!("{base}/api/sessions/{sid}/models"))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(sess_models["models_scope"], sess_scope);

        // 4. Secondary connection live discovery (`GET /api/models?connection=gigalegal`) + activation scope match!
        let conn_models: Value = client
            .get(format!("{base}/api/models?connection=gigalegal"))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let gigalegal_scope = conn_models["models_scope"].as_str().unwrap().to_string();
        let discovered = conn_models["models"].as_array().unwrap();
        assert!(discovered.iter().any(|m| m == "router-model-alpha"));
        assert!(discovered.iter().any(|m| m == "router-model-beta"));

        // Activate gigalegal connection and verify overview scope matches gigalegal_scope
        client
            .post(format!("{base}/api/workbench/connection"))
            .bearer_auth(&srv.token)
            .json(&json!({ "operation": "activate", "id": "gigalegal", "model": "router-model-alpha" }))
            .send()
            .await
            .unwrap();
        let st_after: Value = client
            .get(format!("{base}/api/state"))
            .bearer_auth(&srv.token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(st_after["connection"], "gigalegal");
        assert_eq!(st_after["model"], "router-model-alpha");
        assert_eq!(st_after["models_scope"], gigalegal_scope);

        RunningWebServer::shutdown_state(&srv.state);
    }

    #[tokio::test]
    async fn draft_save_requires_durable_sqlite_and_can_retry() {
        let _guard = env_lock().lock().await;
        let home = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", home.path());
        let db_path = home.path().join("workbench.sqlite3");
        fs::create_dir(&db_path).unwrap();
        let db = WorkbenchStateStore::load();
        let changes = Map::from_iter([("freehand.drafts".into(), json!({"a":"черновик"}))]);
        assert!(db
            .try_apply_changes(&changes, Some("tab"), Some(1))
            .is_err());
        fs::remove_dir(&db_path).unwrap();
        db.try_apply_changes(&changes, Some("tab"), Some(1))
            .unwrap();
        let saved = WorkbenchStateStore::open_at(db_path)
            .unwrap()
            .snapshot_json();
        assert_eq!(
            saved["freehand.drafts"],
            json!({"a":"черновик"}).to_string()
        );
    }

    async fn post_json(srv: &RunningWebServer, path: &str, body: Value, status: u16) -> Value {
        let resp = reqwest::Client::new()
            .post(format!("http://{}/api/{path}", srv.addr))
            .bearer_auth(&srv.token)
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status().as_u16(), status, "{path}");
        resp.json().await.unwrap()
    }

    #[tokio::test]
    async fn settings_preserve_notification_modes_and_project_trust() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", tmp.path().join("home"));
        let work = tmp.path().join("project");
        fs::create_dir(&work).unwrap();
        let srv = start_web_server(WebServerOptions {
            cwd: work.clone(),
            ..Default::default()
        })
        .await
        .unwrap();
        for (value, expected) in [
            (json!("system"), "system"),
            (json!("off"), "off"),
            (json!(null), "bell"),
            (json!(true), "system"),
            (json!(false), "off"),
        ] {
            let data =
                post_json(&srv, "settings", json!({"key":"notify","value":value}), 200).await;
            assert_eq!(data["values"]["notify"], expected);
        }
        post_json(&srv, "settings", json!({"key":"notify","value":"bad"}), 400).await;
        post_json(&srv, "projects", json!({"path":work}), 200).await;
        let needs_trust = post_json(&srv, "sessions", json!({"cwd":work}), 409).await;
        assert_eq!(needs_trust["code"], "needs_trust");
        post_json(&srv, "trust", json!({"cwd":work,"trusted":false}), 200).await;
        post_json(&srv, "projects", json!({"path":work}), 200).await;
        post_json(&srv, "sessions", json!({"cwd":work}), 200).await;
        let cfg = freehand_core::config::UserConfig::try_load().unwrap();
        assert_eq!(cfg.is_project_trusted(&work), Some(false));
        assert_eq!(cfg.notify.as_deref(), Some("off"));
        RunningWebServer::shutdown_state(&srv.state);
    }

    #[tokio::test]
    async fn web_readiness_checks_the_selected_profile_only() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", tmp.path());
        let srv = start_web_server(WebServerOptions {
            cwd: tmp.path().into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let mut cfg = freehand_core::config::UserConfig::default();
        let remove = json!({
            "operation":"save", "id":"current", "remove_key":true, "name":"Test endpoint",
            "config":{"provider":"openai-chat","api_base":"https://example.invalid/v1"}
        });
        post_json(&srv, "workbench/connection", remove, 400).await;
        assert!(!freehand_core::auth::AuthStore::path().exists());
        let mut keys = freehand_core::auth::AuthStore::default();
        keys.api_keys
            .insert("ANTHROPIC_API_KEY".into(), "fixture".into());
        keys.save().unwrap();
        for (base, auth, ready) in [
            ("http://127.0.0.1:4040/v1", "auto", true),
            ("http://[::1]:4040/v1", "auto", true),
            ("https://localhost.example.invalid/v1", "auto", false),
            ("https://example.invalid/v1", "none", true),
        ] {
            cfg.active_connection = Some("selected".into());
            cfg.connections.insert(
                "selected".into(),
                json!({
                    "config":{"provider":"openai-chat","api_base":base,"auth":auth}
                }),
            );
            cfg.save().unwrap();
            let state: Value = reqwest::Client::new()
                .get(format!("http://{}/api/state", srv.addr))
                .bearer_auth(&srv.token)
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            assert_eq!(state["ready"], ready, "{base}");
        }
        RunningWebServer::shutdown_state(&srv.state);
    }

    #[tokio::test]
    async fn trashed_and_shared_workspaces_keep_files_until_confirmed_purge() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", tmp.path().join("home"));
        let srv = start_web_server(WebServerOptions {
            cwd: tmp.path().into(),
            ..Default::default()
        })
        .await
        .unwrap();
        let made = post_json(&srv, "sessions", json!({"project":null}), 200).await;
        let sid = &made["id"];
        let ctrl = srv.state.hub.get_or_load(sid.as_str().unwrap()).unwrap();
        let work = PathBuf::from(&ctrl.inner.lock().unwrap().session.config.workdir);
        fs::write(work.join("asset"), "preserve").unwrap();
        fs::create_dir(work.join(".git")).unwrap();
        fs::write(work.join(".git/HEAD"), "ref: refs/heads/main").unwrap();
        let dest = tmp.path().join("project");
        let promote = json!({"session":sid, "destination":dest, "move":true, "confirm":true});
        let cleanup = json!({"id":sid,"confirm":sid});
        let forked = ctrl.inner.lock().unwrap().session.fork().unwrap();
        post_json(&srv, "workbench/promote", promote.clone(), 409).await;
        post_json(
            &srv,
            &format!("sessions/{}/delete", forked.id),
            json!({}),
            200,
        )
        .await;
        post_json(&srv, "workbench/promote", promote.clone(), 409).await;
        assert!(!dest.exists());
        let delete = format!("sessions/{}/delete", sid.as_str().unwrap());
        post_json(&srv, &delete, json!({}), 200).await;
        let rows = workbench::list_workspaces().unwrap();
        let owners = rows["items"][0]["owners"].as_array().unwrap();
        assert_eq!(owners.len(), 2);
        assert!(owners.iter().all(|owner| owner["trash"] == true));
        post_json(&srv, "workbench/cleanup", cleanup.clone(), 409).await;
        post_json(
            &srv,
            "workbench/purge",
            json!({"id":sid, "confirm":"wrong"}),
            400,
        )
        .await;
        post_json(
            &srv,
            "workbench/purge",
            json!({"id":forked.id,"confirm":forked.id}),
            200,
        )
        .await;
        post_json(&srv, "workbench/restore", json!({"id":sid}), 200).await;
        assert_eq!(fs::read_to_string(work.join("asset")).unwrap(), "preserve");
        post_json(&srv, "workbench/promote", promote, 200).await;
        assert_eq!(fs::read_to_string(dest.join("asset")).unwrap(), "preserve");
        assert!(dest.join(".git/HEAD").exists());
        assert_eq!(fs::read_dir(&work).unwrap().count(), 0);
        let cfg = freehand_core::config::UserConfig::try_load().unwrap();
        assert_eq!(cfg.is_project_trusted(&dest), None);
        post_json(&srv, &delete, json!({}), 200).await;
        post_json(&srv, "workbench/purge", cleanup.clone(), 200).await;
        post_json(&srv, "workbench/cleanup", cleanup, 200).await;
        assert!(!work.exists());
        RunningWebServer::shutdown_state(&srv.state);
    }

    #[test]
    fn git_panel_operates_only_on_literal_selected_paths() {
        use workbench::{execute_git_action, git_detailed_json, git_diff_file_json};
        let tmp = tempfile::tempdir().unwrap();
        let work = tmp.path();
        assert!(StdCommand::new("git")
            .current_dir(work)
            .args(["init", "-q"])
            .status()
            .unwrap()
            .success());
        assert!(StdCommand::new("git")
            .current_dir(work)
            .args(["remote", "add", "origin", "./missing-local-repo"])
            .status()
            .unwrap()
            .success());
        let push = json!({"action":"push-auto","confirm":true,"expect":"stale/branch"});
        let error = execute_git_action(work, &push).unwrap_err().to_string();
        assert!(error.contains("target changed"));
        let first = "путь -> отчёт [1].txt";
        let other = "путь -> отчёт 1.txt";
        fs::write(work.join(first), "first").unwrap();
        fs::write(work.join(other), "other").unwrap();
        let stage = json!({"action":"stage", "paths":[first]});
        execute_git_action(work, &stage).unwrap();
        let status = git_detailed_json(work);
        let rows = status["files"].as_array().unwrap();
        assert!(rows
            .iter()
            .any(|r| r["path"] == first && r["index"] == "A" && r["from"].is_null()));
        assert!(rows.iter().any(|r| r["path"] == other && r["index"] == "?"));
        assert!(execute_git_action(work, &json!({"action":"stage", "paths":[]})).is_err());
        fs::write(work.join(first), "updated").unwrap();
        assert!(execute_git_action(work, &json!({"action":"discard","paths":[first]})).is_err());
        assert_eq!(fs::read_to_string(work.join(first)).unwrap(), "updated");
        execute_git_action(
            work,
            &json!({"action":"discard","paths":[first],"confirm":true}),
        )
        .unwrap();
        assert_eq!(fs::read_to_string(work.join(first)).unwrap(), "first");
        assert!(execute_git_action(
            work,
            &json!({"action":"discard","paths":[other],"confirm":true})
        )
        .is_err());
        assert_eq!(fs::read_to_string(work.join(other)).unwrap(), "other");
        fs::write(work.join(other), "я".repeat(420_000)).unwrap();
        let diff = git_diff_file_json(work, other, false, true).unwrap();
        assert_eq!(diff["cut"], true);
        assert_eq!(diff["patch"].as_str().unwrap().chars().count(), 400_000);
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(first, work.join("link")).unwrap();
            let diff = git_diff_file_json(work, "link", false, true).unwrap();
            assert_eq!(diff["patch"], format!("+{first}"));
        }
    }
}
