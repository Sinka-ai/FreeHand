use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use rand::RngCore;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};
use subtle::ConstantTimeEq;

pub const TICKET_TTL: Duration = Duration::from_secs(1800);

pub const STATIC_CSP: &str = "default-src 'self'; connect-src 'self' ipc: http://ipc.localhost; img-src 'self' data: blob: https://www.google.com https://*.gstatic.com; frame-src 'self' blob: http://localhost:* http://127.0.0.1:*; frame-ancestors 'none'";

#[derive(Debug)]
struct TicketRecord {
    scope: String,
    expires_at: Instant,
}

#[derive(Debug)]
pub struct SecurityGate {
    pub port: u16,
    pub token: String,
    tickets: Mutex<HashMap<String, TicketRecord>>,
}

impl SecurityGate {
    pub fn new(port: u16, custom_token: Option<String>) -> Self {
        let token = custom_token.unwrap_or_else(|| random_urlsafe_token(24));
        Self {
            port,
            token,
            tickets: Mutex::new(HashMap::new()),
        }
    }

    pub fn is_own_host(&self, headers: &HeaderMap) -> bool {
        let Some(host) = headers.get("host").and_then(|h| h.to_str().ok()) else {
            return false;
        };
        let expected_ip = format!("127.0.0.1:{}", self.port);
        let expected_lh = format!("localhost:{}", self.port);
        host.eq_ignore_ascii_case(&expected_ip) || host.eq_ignore_ascii_case(&expected_lh)
    }

    pub fn is_valid_origin(&self, headers: &HeaderMap) -> bool {
        let Some(origin) = headers.get("origin").and_then(|o| o.to_str().ok()) else {
            return true;
        };
        let expected_ip = format!("http://127.0.0.1:{}", self.port);
        let expected_lh = format!("http://localhost:{}", self.port);
        origin.eq_ignore_ascii_case(&expected_ip) || origin.eq_ignore_ascii_case(&expected_lh)
    }

    pub fn token_matches(&self, candidate: &str) -> bool {
        let a = self.token.as_bytes();
        let b = candidate.as_bytes();
        a.len() == b.len() && bool::from(a.ct_eq(b))
    }

    pub fn has_valid_bearer(&self, headers: &HeaderMap) -> bool {
        let Some(auth) = headers.get("authorization").and_then(|v| v.to_str().ok()) else {
            return false;
        };
        let Some(tok) = auth.strip_prefix("Bearer ") else {
            return false;
        };
        self.token_matches(tok.trim())
    }

    pub fn verify_post(&self, headers: &HeaderMap) -> Result<(), Response> {
        if !self.is_own_host(headers) || !self.is_valid_origin(headers) {
            return Err(forbidden_post_response());
        }
        let ct_ok = headers
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .map(|ct| {
                ct.split(';')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .eq_ignore_ascii_case("application/json")
            })
            .unwrap_or(false);
        if !ct_ok || !self.has_valid_bearer(headers) {
            return Err(forbidden_post_response());
        }
        Ok(())
    }

    pub fn verify_get_api(
        &self,
        headers: &HeaderMap,
        path: &str,
        ticket: Option<&str>,
    ) -> Result<(), Response> {
        if !self.is_own_host(headers) {
            return Err(bad_host_response());
        }
        if !self.is_valid_origin(headers) {
            return Err(unauthorized_get_response());
        }
        if self.has_valid_bearer(headers) {
            return Ok(());
        }
        if let Some(t) = ticket {
            if self.ticket_allows(t, path) {
                return Ok(());
            }
        }
        Err(unauthorized_get_response())
    }

    /// Mints or renews (`held`) a short-lived path-scoped ticket (TTL 1800s).
    /// Note: renewing `held` MUST return the exact same ticket string so `app.js` knows no sleep-expiry occurred.
    pub fn mint_or_renew_ticket(&self, scope: &str, held: Option<&str>) -> Option<String> {
        if !is_allowed_ticket_scope(scope) {
            return None;
        }
        let mut map = self.tickets.lock().unwrap();
        let now = Instant::now();
        map.retain(|_, rec| rec.expires_at > now);

        if let Some(existing) = held {
            if let Some(rec) = map.get_mut(existing) {
                if rec.scope == scope && rec.expires_at > now {
                    rec.expires_at = now + TICKET_TTL;
                    return Some(existing.to_string());
                }
            }
        }

        let new_ticket = random_urlsafe_token(24);
        map.insert(
            new_ticket.clone(),
            TicketRecord {
                scope: scope.to_string(),
                expires_at: now + TICKET_TTL,
            },
        );
        Some(new_ticket)
    }

    pub fn ticket_allows(&self, ticket: &str, req_path: &str) -> bool {
        let map = self.tickets.lock().unwrap();
        let now = Instant::now();
        let Some(rec) = map.get(ticket) else {
            return false;
        };
        if rec.expires_at <= now {
            return false;
        }
        if rec.scope == "/api/workbench/bootstrap.js" {
            return req_path == "/api/workbench/bootstrap.js";
        }
        if rec.scope.starts_with("/api/sessions/") && rec.scope.ends_with('/') {
            if let Some(rest) = req_path.strip_prefix(&rec.scope) {
                let first_seg = rest.split('/').next().unwrap_or("");
                return matches!(
                    first_seg,
                    "images" | "queued-images" | "file" | "pdf" | "events"
                );
            }
        }
        false
    }
}

fn is_allowed_ticket_scope(scope: &str) -> bool {
    if scope == "/api/workbench/bootstrap.js" {
        return true;
    }
    if let Some(rest) = scope.strip_prefix("/api/sessions/") {
        if let Some(sid) = rest.strip_suffix('/') {
            return !sid.is_empty()
                && sid
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'));
        }
    }
    false
}

pub fn random_urlsafe_token(n_bytes: usize) -> String {
    use base64::Engine;
    let mut buf = vec![0u8; n_bytes];
    rand::thread_rng().fill_bytes(&mut buf);
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(&buf)
}

pub fn apply_security_headers(headers: &mut HeaderMap, is_static: bool) {
    headers.insert("Cache-Control", HeaderValue::from_static("no-store"));
    headers.insert(
        "X-Content-Type-Options",
        HeaderValue::from_static("nosniff"),
    );
    headers.insert("Referrer-Policy", HeaderValue::from_static("no-referrer"));
    if is_static {
        headers.insert(
            "Content-Security-Policy",
            HeaderValue::from_static(STATIC_CSP),
        );
    }
}

pub fn bad_host_response() -> Response {
    let mut resp = (StatusCode::FORBIDDEN, "Not this server's host.\n").into_response();
    apply_security_headers(resp.headers_mut(), false);
    resp
}

pub fn unauthorized_get_response() -> Response {
    let mut resp = (
        StatusCode::FORBIDDEN,
        "Open Freehand with the address `freehand web` printed; this one carries no sign-in.\n",
    )
        .into_response();
    apply_security_headers(resp.headers_mut(), false);
    resp
}

pub fn forbidden_post_response() -> Response {
    let body = json!({
        "error": "This request did not come from Freehand's own page.",
        "code": "forbidden"
    });
    let mut resp = (StatusCode::FORBIDDEN, axum::Json(body)).into_response();
    apply_security_headers(resp.headers_mut(), false);
    resp.headers_mut()
        .insert("Connection", HeaderValue::from_static("close"));
    resp
}

pub fn api_error(status: StatusCode, code: &str, msg: impl Into<String>) -> Response {
    let body: Value = json!({
        "error": msg.into(),
        "code": code,
    });
    let mut resp = (status, axum::Json(body)).into_response();
    apply_security_headers(resp.headers_mut(), false);
    resp
}
