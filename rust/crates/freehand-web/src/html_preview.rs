use crate::security::random_urlsafe_token;
use anyhow::{anyhow, Result};
use axum::body::Body;
use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::Response;
use axum::routing::get;
use axum::Router;
use std::collections::VecDeque;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

pub const PREVIEW_ASSET_MAX_BYTES: u64 = 30_000_000;
pub const MAX_PREVIEW_GRANTS: usize = 128;
pub const PREVIEW_CSP: &str =
    "sandbox allow-scripts; default-src 'self' 'unsafe-inline' data: blob: https: http:";

pub fn is_html_file(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref(),
        Some("html" | "htm")
    )
}

fn preview_mime_type(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    let mime = match ext.as_str() {
        "html" | "htm" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "json" => "application/json",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "svg" => "image/svg+xml",
        "ico" => "image/x-icon",
        "avif" => "image/avif",
        "woff" => "font/woff",
        "woff2" => "font/woff2",
        "ttf" => "font/ttf",
        "otf" => "font/otf",
        "mp4" => "video/mp4",
        "webm" => "video/webm",
        "mp3" => "audio/mpeg",
        "wav" => "audio/wav",
        "wasm" => "application/wasm",
        "txt" => "text/plain; charset=utf-8",
        _ => return None,
    };
    Some(mime)
}

#[derive(Default)]
struct GrantsLru {
    entries: VecDeque<(String, PathBuf)>,
}

impl GrantsLru {
    fn get_or_mint(&mut self, canon_root: PathBuf) -> String {
        if let Some(pos) = self.entries.iter().position(|(_, r)| *r == canon_root) {
            let pair = self.entries.remove(pos).unwrap();
            let grant = pair.0.clone();
            self.entries.push_back(pair);
            return grant;
        }
        let grant = random_urlsafe_token(24);
        if self.entries.len() >= MAX_PREVIEW_GRANTS {
            self.entries.pop_front();
        }
        self.entries.push_back((grant.clone(), canon_root));
        grant
    }

    fn lookup(&mut self, grant: &str) -> Option<PathBuf> {
        if let Some(pos) = self.entries.iter().position(|(g, _)| g == grant) {
            let pair = self.entries.remove(pos).unwrap();
            let root = pair.1.clone();
            self.entries.push_back(pair);
            Some(root)
        } else {
            None
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

struct RunningPreviewServer {
    port: u16,
    shutdown_tx: Option<oneshot::Sender<()>>,
}

#[derive(Clone)]
struct PreviewRouterState {
    port: u16,
    grants: Arc<Mutex<GrantsLru>>,
}

/// Read-only loopback HTML preview server running on a separate port (`127.0.0.1:0`) so
/// model-generated HTML runs on an isolated browser origin and can never touch `localStorage.freehandAuthToken`.
#[derive(Default)]
pub struct HtmlPreviewHub {
    grants: Arc<Mutex<GrantsLru>>,
    server: tokio::sync::Mutex<Option<RunningPreviewServer>>,
}

impl HtmlPreviewHub {
    pub async fn preview_url(&self, html_path: &Path) -> Result<String> {
        let parent = html_path
            .parent()
            .ok_or_else(|| anyhow!("HTML file has no parent directory"))?;
        let canon_root = fs::canonicalize(parent)?;
        let file_name = html_path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| anyhow!("invalid HTML file name"))?;

        let port = self.ensure_server_started().await?;
        let grant = self.grants.lock().unwrap().get_or_mint(canon_root);
        let encoded_name = urlencoding::encode(file_name);
        Ok(format!("http://127.0.0.1:{port}/{grant}/{encoded_name}"))
    }

    pub async fn port(&self) -> Option<u16> {
        self.server.lock().await.as_ref().map(|s| s.port)
    }

    async fn ensure_server_started(&self) -> Result<u16> {
        let mut guard = self.server.lock().await;
        if let Some(ref srv) = *guard {
            return Ok(srv.port);
        }

        let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0))).await?;
        let port = listener.local_addr()?.port();
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

        let rstate = PreviewRouterState {
            port,
            grants: Arc::clone(&self.grants),
        };
        let router = Router::new()
            .route("/{grant}/{*rel_path}", get(handle_preview_asset))
            .fallback(get(handle_preview_fallback))
            .with_state(rstate);

        tokio::spawn(async move {
            let _ = axum::serve(listener, router)
                .with_graceful_shutdown(async move {
                    let _ = shutdown_rx.await;
                })
                .await;
        });

        *guard = Some(RunningPreviewServer {
            port,
            shutdown_tx: Some(shutdown_tx),
        });
        Ok(port)
    }

    pub fn shutdown(&self) {
        self.grants.lock().unwrap().clear();
        if let Ok(mut guard) = self.server.try_lock() {
            if let Some(mut srv) = guard.take() {
                if let Some(tx) = srv.shutdown_tx.take() {
                    let _ = tx.send(());
                }
            }
        }
    }
}

fn preview_response(status: StatusCode, content_type: &'static str, body: Vec<u8>) -> Response {
    let mut resp = Response::new(Body::from(body));
    *resp.status_mut() = status;
    let h = resp.headers_mut();
    h.insert("Content-Type", HeaderValue::from_static(content_type));
    h.insert("Cache-Control", HeaderValue::from_static("no-store"));
    h.insert(
        "X-Content-Type-Options",
        HeaderValue::from_static("nosniff"),
    );
    h.insert("Referrer-Policy", HeaderValue::from_static("no-referrer"));
    h.insert("Access-Control-Allow-Origin", HeaderValue::from_static("*"));
    h.insert(
        "Content-Security-Policy",
        HeaderValue::from_static(PREVIEW_CSP),
    );
    resp
}

fn check_preview_host(headers: &HeaderMap, port: u16) -> bool {
    let Some(host) = headers.get("host").and_then(|h| h.to_str().ok()) else {
        return false;
    };
    host == format!("127.0.0.1:{port}")
}

async fn handle_preview_fallback(
    State(st): State<PreviewRouterState>,
    headers: HeaderMap,
) -> Response {
    if !check_preview_host(&headers, st.port) {
        return preview_response(
            StatusCode::FORBIDDEN,
            "text/plain; charset=utf-8",
            b"Not a local preview address.".to_vec(),
        );
    }
    preview_response(
        StatusCode::NOT_FOUND,
        "text/plain; charset=utf-8",
        b"Preview file not found.".to_vec(),
    )
}

async fn handle_preview_asset(
    State(st): State<PreviewRouterState>,
    headers: HeaderMap,
    AxumPath((grant, rel_path)): AxumPath<(String, String)>,
) -> Response {
    if !check_preview_host(&headers, st.port) {
        return preview_response(
            StatusCode::FORBIDDEN,
            "text/plain; charset=utf-8",
            b"Not a local preview address.".to_vec(),
        );
    }

    let Some(canon_root) = st.grants.lock().unwrap().lookup(&grant) else {
        return preview_response(
            StatusCode::NOT_FOUND,
            "text/plain; charset=utf-8",
            b"Preview file not found.".to_vec(),
        );
    };

    let raw_segments: Vec<&str> = rel_path.split('/').collect();
    if raw_segments.is_empty() {
        return preview_response(
            StatusCode::NOT_FOUND,
            "text/plain; charset=utf-8",
            b"Preview file not found.".to_vec(),
        );
    }

    let mut target = canon_root.clone();
    for raw_seg in raw_segments {
        let Ok(decoded) = urlencoding::decode(raw_seg) else {
            return preview_response(
                StatusCode::NOT_FOUND,
                "text/plain; charset=utf-8",
                b"Preview file not found.".to_vec(),
            );
        };
        let seg = decoded.as_ref();
        if seg.is_empty()
            || seg.starts_with('.')
            || seg.contains('\\')
            || seg.contains('/')
            || seg.chars().any(|c| (c as u32) < 32)
        {
            return preview_response(
                StatusCode::NOT_FOUND,
                "text/plain; charset=utf-8",
                b"Preview file not found.".to_vec(),
            );
        }
        target.push(seg);
    }

    let Ok(canon_file) = fs::canonicalize(&target) else {
        return preview_response(
            StatusCode::NOT_FOUND,
            "text/plain; charset=utf-8",
            b"Preview file not found.".to_vec(),
        );
    };

    // Block symlinks escaping root or hidden path segments revealed after canonicalization
    if !canon_file.starts_with(&canon_root) || canon_file == canon_root || !canon_file.is_file() {
        return preview_response(
            StatusCode::NOT_FOUND,
            "text/plain; charset=utf-8",
            b"Preview file not found.".to_vec(),
        );
    }
    if let Ok(rel_canon) = canon_file.strip_prefix(&canon_root) {
        for comp in rel_canon.components() {
            if comp.as_os_str().to_string_lossy().starts_with('.') {
                return preview_response(
                    StatusCode::NOT_FOUND,
                    "text/plain; charset=utf-8",
                    b"Preview file not found.".to_vec(),
                );
            }
        }
    }

    let Some(mime) = preview_mime_type(&canon_file) else {
        return preview_response(
            StatusCode::NOT_FOUND,
            "text/plain; charset=utf-8",
            b"Preview file not found.".to_vec(),
        );
    };

    let Ok(meta) = fs::metadata(&canon_file) else {
        return preview_response(
            StatusCode::NOT_FOUND,
            "text/plain; charset=utf-8",
            b"Preview file not found.".to_vec(),
        );
    };
    if meta.len() > PREVIEW_ASSET_MAX_BYTES {
        return preview_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            "text/plain; charset=utf-8",
            b"This preview asset is too large.".to_vec(),
        );
    }

    let Ok(bytes) = fs::read(&canon_file) else {
        return preview_response(
            StatusCode::NOT_FOUND,
            "text/plain; charset=utf-8",
            b"Preview file not found.".to_vec(),
        );
    };
    if (bytes.len() as u64) > PREVIEW_ASSET_MAX_BYTES {
        return preview_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            "text/plain; charset=utf-8",
            b"This preview asset is too large.".to_vec(),
        );
    }

    preview_response(StatusCode::OK, mime, bytes)
}
