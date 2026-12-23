pub mod assets;
pub mod controller;
pub mod routes;
pub mod security;
pub mod workbench;

use crate::controller::ControllerHub;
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
    use serde_json::{json, Value};

    #[tokio::test]
    async fn test_web_server_security_bootstrap_assets_and_sse() {
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", tmp.path().join("home"));
        let work = tmp.path().join("proj");
        std::fs::create_dir_all(&work).unwrap();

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
        assert!(idx_resp
            .headers()
            .get("content-security-policy")
            .is_some());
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
            .get(format!(
                "{base}/api/workbench/bootstrap.js?ticket={ticket}"
            ))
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
}
