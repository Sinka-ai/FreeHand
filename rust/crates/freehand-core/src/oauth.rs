use crate::auth::{AuthStore, OAuthAccount};
use crate::config::{freehand_home, write_atomic_0600};
use crate::VERSION;
use anyhow::{anyhow, bail, Context, Result};
use base64::engine::general_purpose::{URL_SAFE, URL_SAFE_NO_PAD};
use base64::Engine;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use url::Url;
use uuid::Uuid;

pub const DEFAULT_AUTH_BASE: &str = "https://auth.openai.com";
pub const AGENT_NAME: &str = "Freehand";
pub const DYNAMIC_CLIENT_ID: &str = "dynamic_agent_client";
pub const OPENAI_RESOURCE: &str = "https://api.openai.com/v1";
pub const PLAN_SCOPE: &str = "chatgpt.tokens.use.direct";
pub const OAUTH_SCOPE: &str =
    "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct";
pub const CALLBACK_PATH: &str = "/auth/callback";
pub const DEFAULT_OAUTH_PORT: u16 = 1455;

const TERMINAL_REFRESH_ERRORS: &[&str] = &[
    "invalid_grant",
    "invalid_refresh_token",
    "token_expired",
    "refresh_token_expired",
    "refresh_token_invalidated",
    "refresh_token_reused",
];

/// Resolves the OAuth issuer base URL from `FREEHAND_AUTH_BASE` (default `https://auth.openai.com`).
pub fn auth_base_url() -> String {
    std::env::var("FREEHAND_AUTH_BASE")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_AUTH_BASE.to_string())
}

/// Path to `~/.freehand/host_id`.
pub fn host_id_path() -> PathBuf {
    freehand_home().join("host_id")
}

/// Returns a stable per-install `urn:uuid:<uuid4>` identifier stored at `~/.freehand/host_id` (`0600`).
pub fn get_or_create_host_id() -> Result<String> {
    let path = host_id_path();
    if let Ok(raw) = fs::read_to_string(&path) {
        let trimmed = raw.trim();
        if let Some(rest) = trimmed.strip_prefix("urn:uuid:") {
            if Uuid::parse_str(rest).is_ok() {
                return Ok(trimmed.to_string());
            }
        }
    }
    let id = format!("urn:uuid:{}", Uuid::new_v4());
    write_atomic_0600(&path, format!("{id}\n").as_bytes())?;
    Ok(id)
}

/// Base64url encoding without `=` padding (RFC 7636).
pub fn b64url_nopad(bytes: &[u8]) -> String {
    URL_SAFE_NO_PAD.encode(bytes)
}

/// Computes RFC 7636 `S256` PKCE `code_challenge = BASE64URL-ENCODE(SHA256(ASCII(code_verifier)))`.
pub fn pkce_s256_challenge(code_verifier: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(code_verifier.as_bytes());
    b64url_nopad(&hasher.finalize())
}

/// Generates a random 32-byte `(code_verifier, code_challenge)` PKCE S256 pair.
pub fn generate_pkce_pair() -> (String, String) {
    let mut buf = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut buf);
    let verifier = b64url_nopad(&buf);
    let challenge = pkce_s256_challenge(&verifier);
    (verifier, challenge)
}

fn random_urlsafe_token() -> String {
    let mut buf = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut buf);
    b64url_nopad(&buf)
}

/// Decodes the payload claims of a JWT without signature verification (validated over direct TLS token exchange per OIDC Core 3.1.3.7).
pub fn decode_jwt_claims(token: &str) -> Result<Value> {
    let parts: Vec<&str> = token.split('.').collect();
    if parts.len() < 2 {
        bail!("malformed JWT: expected header.payload.signature");
    }
    let payload_b64 = parts[1].trim();
    let decoded = URL_SAFE_NO_PAD
        .decode(payload_b64)
        .or_else(|_| {
            let mut padded = payload_b64.to_string();
            while !padded.len().is_multiple_of(4) {
                padded.push('=');
            }
            URL_SAFE.decode(padded)
        })
        .context("failed base64url-decoding JWT payload")?;
    let val: Value = serde_json::from_slice(&decoded).context("invalid JSON in JWT payload")?;
    if !val.is_object() {
        bail!("JWT payload must be a JSON object");
    }
    Ok(val)
}

/// Validates ID token claims (`iss`, `aud`, `exp`, `nonce`, `sub`).
pub fn validate_id_token_claims(
    id_token: &str,
    expected_issuer: &str,
    expected_client_id: &str,
    expected_nonce: Option<&str>,
) -> Result<Value> {
    let claims = decode_jwt_claims(id_token)?;
    let issuer = claims
        .get("iss")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if issuer.is_empty() || issuer.trim_end_matches('/') != expected_issuer.trim_end_matches('/') {
        bail!("ID token issuer does not match expected issuer");
    }
    let aud_matches = match claims.get("aud") {
        Some(Value::String(s)) => s == expected_client_id,
        Some(Value::Array(arr)) => arr.iter().any(|v| v.as_str() == Some(expected_client_id)),
        _ => false,
    };
    if !aud_matches || expected_client_id.is_empty() {
        bail!("ID token audience does not match issued client_id");
    }
    let exp = claims
        .get("exp")
        .and_then(Value::as_f64)
        .context("ID token is missing expiration")?;
    if exp < chrono::Utc::now().timestamp() as f64 - 60.0 {
        bail!("ID token has expired");
    }
    if expected_nonce.is_some() && claims.get("nonce").and_then(Value::as_str) != expected_nonce {
        bail!("ID token nonce does not match pending sign-in");
    }
    let sub = claims
        .get("sub")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if sub.is_empty() {
        bail!("ID token is missing 'sub' claim");
    }
    Ok(claims)
}

fn oauth_http_client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(20))
        .timeout(Duration::from_secs(60))
        .user_agent(format!("freehand/{VERSION}"))
        .build()?)
}

fn encode_form(fields: &[(&str, &str)]) -> String {
    fields
        .iter()
        .map(|(k, v)| format!("{}={}", urlencoding::encode(k), urlencoding::encode(v)))
        .collect::<Vec<_>>()
        .join("&")
}

fn extract_oauth_error_code(body: &str) -> Option<String> {
    let val: Value = serde_json::from_str(body).ok()?;
    let obj = val.as_object()?;
    if let Some(err) = obj.get("error") {
        if let Some(s) = err.as_str() {
            return Some(s.to_string());
        }
        if let Some(eobj) = err.as_object() {
            if let Some(code) = eobj
                .get("code")
                .or_else(|| eobj.get("type"))
                .and_then(|v| v.as_str())
            {
                return Some(code.to_string());
            }
        }
    }
    obj.get("code")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
}

/// Optional RFC 7591 dynamic client registration helper against an OIDC issuer's `registration_endpoint`.
/// OpenAI's SIWC flow registers inline during `/api/accounts/authorize` with `client_id=dynamic_agent_client`,
/// returning `DYNAMIC_CLIENT_ID` when no separate RFC 7591 endpoint is advertised.
pub async fn register_client(issuer: &str, redirect_uri: &str, host_id: &str) -> Result<String> {
    if let Ok(explicit) = std::env::var("FREEHAND_OAUTH_CLIENT_ID") {
        if !explicit.trim().is_empty() {
            return Ok(explicit.trim().to_string());
        }
    }
    let client = oauth_http_client()?;
    let discovery_url = format!(
        "{}/.well-known/openid-configuration",
        issuer.trim_end_matches('/')
    );
    if let Ok(resp) = client
        .get(&discovery_url)
        .header("Accept", "application/json")
        .send()
        .await
    {
        if resp.status().is_success() {
            if let Ok(doc) = resp.json::<Value>().await {
                if let Some(reg_ep) = doc.get("registration_endpoint").and_then(|v| v.as_str()) {
                    let reg_resp = client
                        .post(reg_ep)
                        .header("Content-Type", "application/json")
                        .header("Accept", "application/json")
                        .json(&serde_json::json!({
                            "client_name": AGENT_NAME,
                            "redirect_uris": [redirect_uri],
                            "grant_types": ["authorization_code", "refresh_token"],
                            "response_types": ["code"],
                            "token_endpoint_auth_method": "none",
                            "ext_agent_host_id": host_id,
                        }))
                        .send()
                        .await;
                    if let Ok(r) = reg_resp {
                        if r.status().is_success() {
                            if let Ok(reg_json) = r.json::<Value>().await {
                                if let Some(cid) =
                                    reg_json.get("client_id").and_then(|v| v.as_str())
                                {
                                    if !cid.trim().is_empty() {
                                        return Ok(cid.trim().to_string());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(DYNAMIC_CLIENT_ID.to_string())
}

#[derive(Debug, Clone)]
pub struct ChatGptOAuthOptions {
    pub port: u16,
    pub new_account: bool,
    pub open_browser: bool,
    pub timeout_s: u64,
}

impl Default for ChatGptOAuthOptions {
    fn default() -> Self {
        Self {
            port: DEFAULT_OAUTH_PORT,
            new_account: false,
            open_browser: true,
            timeout_s: 600,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OAuthLoginOutcome {
    pub account: OAuthAccount,
    pub first_sign_in: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
#[allow(clippy::large_enum_variant)]
pub enum OAuthFlowStatus {
    Pending,
    Completed(OAuthLoginOutcome),
    Failed { error: String },
}

/// Asynchronous handle for an in-flight ChatGPT PKCE OAuth flow.
/// Cloneable and `Send + Sync` so both CLI (`handle.wait().await`) and Web (`POST /api/login` + status polling)
/// can drive and observe completion cleanly.
#[derive(Clone)]
pub struct OAuthFlowHandle {
    pub auth_url: String,
    pub redirect_uri: String,
    pub port: u16,
    pub state: String,
    status_rx: watch::Receiver<OAuthFlowStatus>,
    cancel: CancellationToken,
}

impl OAuthFlowHandle {
    /// Non-blocking snapshot of the current OAuth login status.
    pub fn poll_status(&self) -> OAuthFlowStatus {
        self.status_rx.borrow().clone()
    }

    /// Cancels the loopback callback listener if still waiting.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    /// Awaits completion of the browser callback + token exchange.
    pub async fn wait(&self) -> Result<OAuthLoginOutcome> {
        let mut rx = self.status_rx.clone();
        loop {
            match rx.borrow().clone() {
                OAuthFlowStatus::Pending => {}
                OAuthFlowStatus::Completed(outcome) => return Ok(outcome),
                OAuthFlowStatus::Failed { error } => return Err(anyhow!(error)),
            }
            if rx.changed().await.is_err() {
                return match rx.borrow().clone() {
                    OAuthFlowStatus::Completed(outcome) => Ok(outcome),
                    OAuthFlowStatus::Failed { error } => Err(anyhow!(error)),
                    OAuthFlowStatus::Pending => Err(anyhow!("OAuth login flow ended unexpectedly")),
                };
            }
        }
    }
}

/// Starts the ChatGPT PKCE S256 OAuth flow:
/// 1. Ensures stable `~/.freehand/host_id` (`0600`).
/// 2. Binds loopback listener on `127.0.0.1:<port>` (falling back to an ephemeral loopback port if `1455` is busy).
/// 3. Builds the authorization URL (reusing issued `client_id` on re-auth or `dynamic_agent_client` / DCR on first login).
/// 4. Optionally launches the user's browser (`opts.open_browser`).
/// 5. Spawns background callback handler that validates `state`, exchanges `code` + `code_verifier`, validates JWT claims,
///    and persists `OAuthAccount` to `~/.freehand/auth.json` (`0600`) as `active`.
pub async fn start_chatgpt_oauth_flow(opts: ChatGptOAuthOptions) -> Result<OAuthFlowHandle> {
    let issuer = auth_base_url();
    let host_id = get_or_create_host_id()?;
    let store = AuthStore::try_load()?;
    let existing = if opts.new_account {
        None
    } else {
        store.selected_account().cloned()
    };

    let listener = match TcpListener::bind(("127.0.0.1", opts.port)).await {
        Ok(l) => l,
        Err(e) => {
            if opts.port == 0 {
                return Err(e.into());
            }
            TcpListener::bind(("127.0.0.1", 0))
                .await
                .context("failed binding loopback OAuth callback listener")?
        }
    };
    let bound_port = listener.local_addr()?.port();
    let redirect_uri = format!("http://127.0.0.1:{bound_port}{CALLBACK_PATH}");

    let reauth = existing
        .as_ref()
        .map(|a| !a.client_id.trim().is_empty() && a.client_id != DYNAMIC_CLIENT_ID)
        .unwrap_or(false);

    let initial_client_id = if reauth {
        existing.as_ref().unwrap().client_id.clone()
    } else if issuer != DEFAULT_AUTH_BASE {
        // Check if custom/test issuer advertises an RFC 7591 registration endpoint; falls back to DYNAMIC_CLIENT_ID
        register_client(&issuer, &redirect_uri, &host_id)
            .await
            .unwrap_or_else(|_| DYNAMIC_CLIENT_ID.to_string())
    } else {
        std::env::var("FREEHAND_OAUTH_CLIENT_ID")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DYNAMIC_CLIENT_ID.to_string())
    };

    let (code_verifier, code_challenge) = generate_pkce_pair();
    let state = random_urlsafe_token();
    let nonce = random_urlsafe_token();

    let mut query_pairs: Vec<(&str, String)> = vec![
        ("client_id", initial_client_id.clone()),
        ("response_type", "code".into()),
        ("redirect_uri", redirect_uri.clone()),
        ("scope", OAUTH_SCOPE.into()),
        ("resource", OPENAI_RESOURCE.into()),
        ("state", state.clone()),
        ("nonce", nonce.clone()),
        ("code_challenge", code_challenge),
        ("code_challenge_method", "S256".into()),
        ("ext_agent_host_id", host_id.clone()),
    ];
    if reauth {
        if let Some(email) = existing.as_ref().and_then(|a| a.email.as_ref()) {
            if !email.trim().is_empty() {
                query_pairs.push(("login_hint", email.clone()));
            }
        }
    } else {
        query_pairs.push(("agent_name_hint", AGENT_NAME.into()));
    }

    let query_str = query_pairs
        .iter()
        .map(|(k, v)| format!("{}={}", urlencoding::encode(k), urlencoding::encode(v)))
        .collect::<Vec<_>>()
        .join("&");
    let auth_url = format!("{issuer}/api/accounts/authorize?{query_str}");

    if opts.open_browser {
        let _ = open::that_detached(&auth_url);
    }

    let (status_tx, status_rx) = watch::channel(OAuthFlowStatus::Pending);
    let cancel = CancellationToken::new();
    let cancel_bg = cancel.clone();
    let state_bg = state.clone();
    let redirect_bg = redirect_uri.clone();

    tokio::spawn(async move {
        let flow_res = run_oauth_callback_and_exchange(
            listener,
            &issuer,
            &host_id,
            existing,
            reauth,
            &initial_client_id,
            &redirect_bg,
            &state_bg,
            &nonce,
            &code_verifier,
            opts.timeout_s,
            cancel_bg,
        )
        .await;

        match flow_res {
            Ok(outcome) => {
                let _ = status_tx.send(OAuthFlowStatus::Completed(outcome));
            }
            Err(err) => {
                let _ = status_tx.send(OAuthFlowStatus::Failed {
                    error: err.to_string(),
                });
            }
        }
    });

    Ok(OAuthFlowHandle {
        auth_url,
        redirect_uri,
        port: bound_port,
        state,
        status_rx,
        cancel,
    })
}

/// Runs the complete ChatGPT PKCE OAuth login flow and awaits completion.
pub async fn login_chatgpt_oauth(opts: ChatGptOAuthOptions) -> Result<OAuthLoginOutcome> {
    let handle = start_chatgpt_oauth_flow(opts).await?;
    handle.wait().await
}

#[allow(clippy::too_many_arguments)]
async fn run_oauth_callback_and_exchange(
    listener: TcpListener,
    issuer: &str,
    host_id: &str,
    existing: Option<OAuthAccount>,
    reauth: bool,
    initial_client_id: &str,
    redirect_uri: &str,
    expected_state: &str,
    expected_nonce: &str,
    code_verifier: &str,
    timeout_s: u64,
    cancel: CancellationToken,
) -> Result<OAuthLoginOutcome> {
    let deadline = tokio::time::sleep(Duration::from_secs(timeout_s.max(5)));
    tokio::pin!(deadline);

    let callback_params: BTreeMap<String, String> = loop {
        let accept_res = tokio::select! {
            r = listener.accept() => r,
            _ = &mut deadline => bail!("timed out waiting for ChatGPT browser sign-in"),
            _ = cancel.cancelled() => bail!("ChatGPT sign-in cancelled"),
        };
        let (mut stream, _) = accept_res.context("failed accepting loopback OAuth connection")?;
        let mut buf = vec![0u8; 16_384];
        let n = match tokio::time::timeout(Duration::from_secs(5), stream.read(&mut buf)).await {
            Ok(Ok(n)) if n > 0 => n,
            _ => continue,
        };
        let req_text = String::from_utf8_lossy(&buf[..n]);
        let first_line = req_text.lines().next().unwrap_or("");
        let raw_target = first_line.split_whitespace().nth(1).unwrap_or("/");
        let full_url = format!("http://127.0.0.1{raw_target}");
        let Ok(parsed_url) = Url::parse(&full_url) else {
            let _ = write_html_page(&mut stream, 400, "Malformed callback request.").await;
            continue;
        };

        if parsed_url.path() != CALLBACK_PATH {
            let _ = write_html_page(&mut stream, 404, "Not found.").await;
            continue;
        }

        let q: BTreeMap<String, String> = parsed_url.query_pairs().into_owned().collect();
        if q.get("state").map(|s| s.as_str()) != Some(expected_state) {
            let _ = write_html_page(
                &mut stream,
                400,
                "This sign-in link does not match the pending Freehand sign-in.",
            )
            .await;
            continue;
        }

        if let Some(err) = q.get("error") {
            let _ = write_html_page(
                &mut stream,
                400,
                "ChatGPT was not connected. You can close this window.",
            )
            .await;
            bail!("ChatGPT sign-in was not completed ({err})");
        }

        if q.get("code").map(|s| s.trim().is_empty()).unwrap_or(true) {
            let _ = write_html_page(
                &mut stream,
                400,
                "The callback did not contain an authorization code.",
            )
            .await;
            bail!("ChatGPT callback did not contain an authorization code");
        }

        let _ = write_html_page(
            &mut stream,
            200,
            "Signed in. You can close this window and return to Freehand.",
        )
        .await;
        break q;
    };

    let code = callback_params
        .get("code")
        .cloned()
        .ok_or_else(|| anyhow!("missing authorization code"))?;
    let callback_cid = callback_params
        .get("client_id")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let issued_client_id = if reauth {
        if let Some(ref got_cid) = callback_cid {
            if got_cid != initial_client_id {
                bail!("callback returned a different client ID than this registration; not saved");
            }
        }
        initial_client_id.to_string()
    } else if let Some(got_cid) = callback_cid {
        if got_cid == DYNAMIC_CLIENT_ID {
            bail!("registration incomplete: callback returned dynamic_agent_client instead of issued client_id");
        }
        got_cid
    } else if initial_client_id != DYNAMIC_CLIENT_ID {
        initial_client_id.to_string()
    } else if issuer != DEFAULT_AUTH_BASE {
        // Allow mock/local OIDC test servers that accept client_id without issuing a new one in callback query
        initial_client_id.to_string()
    } else {
        bail!("registration incomplete: callback did not contain an issued client ID");
    };

    let token_json = exchange_authorization_code(
        issuer,
        &issued_client_id,
        &code,
        code_verifier,
        redirect_uri,
    )
    .await?;

    let id_token = token_json
        .get("id_token")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string());

    let claims = validate_id_token_claims(
        id_token
            .as_deref()
            .context("token response did not contain an ID token")?,
        issuer,
        &issued_client_id,
        Some(expected_nonce),
    )?;

    let subject = claims
        .get("sub")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| anyhow!("JWT payload is missing 'sub'"))?
        .to_string();
    let email = claims
        .get("email")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.to_string());
    let token_issuer = claims
        .get("iss")
        .and_then(|v| v.as_str())
        .unwrap_or(issuer)
        .to_string();

    if reauth {
        if let Some(ref prev) = existing {
            if !prev.subject.is_empty() && prev.subject != subject {
                bail!(
                    "signed in as a different account ({}); use --new-account to add it",
                    email.as_deref().unwrap_or(&subject)
                );
            }
        }
    }

    let _lock = lock_oauth_store().await?;
    let mut store = AuthStore::try_load()?;
    let first_sign_in = store
        .accounts
        .get(&subject)
        .map(|a| a.client_id.trim().is_empty())
        .unwrap_or(true);
    let mut account = OAuthAccount {
        subject: subject.clone(),
        email,
        issuer: token_issuer,
        client_id: issued_client_id,
        ext_agent_host_id: Some(host_id.to_string()),
        ..store.accounts.remove(&subject).unwrap_or_default()
    };
    apply_token_response(&mut account, &token_json)?;

    store.accounts.insert(subject.clone(), account.clone());
    store.active = Some(subject);
    store.save()?;

    Ok(OAuthLoginOutcome {
        account,
        first_sign_in,
    })
}

async fn write_html_page(
    stream: &mut tokio::net::TcpStream,
    status: u16,
    message: &str,
) -> Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Error",
    };
    let body = format!(
        "<!doctype html><meta charset=utf-8><title>Freehand</title>\
         <body style='font-family:system-ui;padding:3em'><p>{message}</p></body>"
    );
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes()).await?;
    let _ = stream.shutdown().await;
    Ok(())
}

async fn exchange_authorization_code(
    issuer: &str,
    client_id: &str,
    code: &str,
    code_verifier: &str,
    redirect_uri: &str,
) -> Result<Value> {
    let client = oauth_http_client()?;
    let base = issuer.trim_end_matches('/');
    let form_body = encode_form(&[
        ("grant_type", "authorization_code"),
        ("client_id", client_id),
        ("code", code),
        ("code_verifier", code_verifier),
        ("redirect_uri", redirect_uri),
        ("resource", OPENAI_RESOURCE),
    ]);

    let primary_url = format!("{base}/api/accounts/oauth/token");
    let mut resp = client
        .post(&primary_url)
        .header("Content-Type", "application/x-www-form-urlencoded")
        .header("Accept", "application/json")
        .body(form_body.clone())
        .send()
        .await?;

    if resp.status().as_u16() == 404 {
        let fallback_url = format!("{base}/oauth/token");
        resp = client
            .post(&fallback_url)
            .header("Content-Type", "application/x-www-form-urlencoded")
            .header("Accept", "application/json")
            .body(form_body)
            .send()
            .await?;
    }

    let status = resp.status().as_u16();
    let text = resp.text().await.unwrap_or_default();
    if !(200..300).contains(&status) {
        let code_hint = extract_oauth_error_code(&text).unwrap_or_else(|| "no error code".into());
        bail!(
            "code exchange failed (HTTP {}, {}); run `freehand login` again",
            status,
            code_hint
        );
    }
    serde_json::from_str(&text).context("invalid JSON from OAuth token endpoint")
}

fn apply_token_response(account: &mut OAuthAccount, body: &Value) -> Result<()> {
    let required = |key: &str| {
        body.get(key)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .with_context(|| format!("token response is missing {key}"))
    };
    let access = required("access_token")?;
    let refresh = required("refresh_token")?;
    let expiry = body
        .get("expires_in")
        .and_then(Value::as_f64)
        .filter(|n| *n > 0.0)
        .context("token response is missing expires_in")?;
    account.access_token = access.to_owned();
    account.refresh_token = Some(refresh.to_owned());
    account.expires_at = chrono::Utc::now().timestamp() as f64 + expiry;
    account.token_type = body["token_type"].as_str().unwrap_or("Bearer").into();
    if let Some(id) = body["id_token"].as_str().filter(|s| !s.is_empty()) {
        account.id_token = Some(id.to_owned());
    }
    if let Some(scope) = body["scope"].as_str().filter(|s| !s.trim().is_empty()) {
        account.scopes = scope.split_whitespace().map(str::to_owned).collect();
    }
    account.plan_usage = account.scopes.iter().any(|s| s == PLAN_SCOPE);
    account.saved_at = Some(chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string());
    Ok(())
}

async fn lock_oauth_store() -> Result<fs::File> {
    let path = freehand_home().join("auth.lock");
    tokio::task::spawn_blocking(move || {
        let file = fs::OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(path)?;
        file.lock()?;
        Ok(file)
    })
    .await?
}

fn refresh_target<'a>(
    store: &'a mut AuthStore,
    acc: &OAuthAccount,
) -> Option<&'a mut OAuthAccount> {
    store.accounts.get_mut(&acc.subject).filter(|target| {
        target.client_id == acc.client_id && target.refresh_token == acc.refresh_token
    })
}

/// Refreshes an expired/near-expiry ChatGPT OAuth account token, persisting rotated refresh tokens
/// and clearing unusable credentials on terminal OAuth errors (`invalid_grant`, etc.).
pub async fn refresh_chatgpt_oauth_account(acc: &OAuthAccount) -> Result<String> {
    let _lock = lock_oauth_store().await?;
    let latest = AuthStore::try_load()?;
    let current = latest
        .active_account()
        .filter(|a| a.subject == acc.subject && a.client_id == acc.client_id)
        .context("ChatGPT account changed; retry with the active sign-in")?;
    if current.refresh_token != acc.refresh_token || current.access_token != acc.access_token {
        if current.expires_at > chrono::Utc::now().timestamp() as f64
            && !current.access_token.is_empty()
        {
            return Ok(current.access_token.clone());
        }
        bail!("ChatGPT sign-in changed; retry with the active sign-in");
    }
    let refresh_tok = acc
        .refresh_token
        .as_deref()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("no refresh_token available; run `freehand login`"))?;
    let issuer = if acc.issuer.trim().is_empty() {
        auth_base_url()
    } else {
        acc.issuer.trim().trim_end_matches('/').to_string()
    };

    let client = oauth_http_client()?;
    let form_body = encode_form(&[
        ("grant_type", "refresh_token"),
        ("client_id", &acc.client_id),
        ("refresh_token", refresh_tok),
        ("resource", OPENAI_RESOURCE),
    ]);

    let primary_url = format!("{issuer}/api/accounts/oauth/token");
    let mut resp = client
        .post(&primary_url)
        .header("Content-Type", "application/x-www-form-urlencoded")
        .header("Accept", "application/json")
        .body(form_body.clone())
        .send()
        .await?;

    if resp.status().as_u16() == 404 {
        let fallback_url = format!("{issuer}/oauth/token");
        resp = client
            .post(&fallback_url)
            .header("Content-Type", "application/x-www-form-urlencoded")
            .header("Accept", "application/json")
            .body(form_body)
            .send()
            .await?;
    }

    let status = resp.status().as_u16();
    let text = resp.text().await.unwrap_or_default();
    if !(200..300).contains(&status) {
        if let Some(code) = extract_oauth_error_code(&text) {
            if TERMINAL_REFRESH_ERRORS.contains(&code.as_str()) {
                let mut store = AuthStore::try_load()?;
                if let Some(target) = refresh_target(&mut store, acc) {
                    target.access_token.clear();
                    target.refresh_token = None;
                    target.id_token = None;
                    target.expires_at = 0.0;
                    store.save()?;
                }
                bail!(
                    "ChatGPT sign-in is no longer valid ({}); run `freehand login`",
                    code
                );
            }
        }
        bail!("OAuth token refresh failed (HTTP {})", status);
    }

    let body: Value = serde_json::from_str(&text)?;
    let mut store = AuthStore::try_load()?;
    if let Some(target) = refresh_target(&mut store, acc) {
        apply_token_response(target, &body)?;
        let new_access = target.access_token.clone();
        let usable = target.plan_usage && store.active.as_deref() == Some(acc.subject.as_str());
        store.save()?;
        if usable {
            return Ok(new_access);
        }
    }

    bail!("ChatGPT account or plan access changed during token refresh")
}

/// Revokes the active ChatGPT OAuth refresh token (or access token) via OIDC discovery `revocation_endpoint`
/// and clears stored tokens in `~/.freehand/auth.json` (`0600`).
/// When `remove_account` is false, preserves `client_id` and `ext_agent_host_id` for seamless re-login (matching `auth.py`).
/// Returns `Ok(true)` if remote revocation succeeded (or no token was present), `Ok(false)` if cleared locally after remote error.
pub async fn logout_chatgpt_oauth(remove_account: bool) -> Result<bool> {
    let _lock = lock_oauth_store().await?;
    let store = AuthStore::try_load()?;
    let Some(active_key) = store.active.clone() else {
        return Ok(true);
    };
    let Some(acc) = store.accounts.get(&active_key).cloned() else {
        return Ok(true);
    };

    let (token_to_revoke, hint) = if let Some(ref rt) = acc.refresh_token {
        if !rt.is_empty() {
            (Some(rt.clone()), "refresh_token")
        } else if !acc.access_token.is_empty() {
            (Some(acc.access_token.clone()), "access_token")
        } else {
            (None, "refresh_token")
        }
    } else if !acc.access_token.is_empty() {
        (Some(acc.access_token.clone()), "access_token")
    } else {
        (None, "refresh_token")
    };

    let mut revoked = token_to_revoke.is_none();
    if let Some(tok) = token_to_revoke {
        let issuer = if acc.issuer.trim().is_empty() {
            auth_base_url()
        } else {
            acc.issuer.trim().trim_end_matches('/').to_string()
        };
        if let Ok(client) = oauth_http_client() {
            for attempt in 0..3u64 {
                let mut rev_endpoint = format!("{issuer}/oauth/revoke");
                let disc_url = format!("{issuer}/.well-known/openid-configuration");
                if let Ok(dresp) = client
                    .get(&disc_url)
                    .header("Accept", "application/json")
                    .send()
                    .await
                {
                    if dresp.status().is_success() {
                        if let Ok(doc) = dresp.json::<Value>().await {
                            if let Some(ep) =
                                doc.get("revocation_endpoint").and_then(|v| v.as_str())
                            {
                                if !ep.trim().is_empty() {
                                    rev_endpoint = ep.trim().to_string();
                                }
                            }
                        }
                    }
                }

                let form = encode_form(&[
                    ("token", &tok),
                    ("token_type_hint", hint),
                    ("client_id", &acc.client_id),
                ]);
                match client
                    .post(&rev_endpoint)
                    .header("Content-Type", "application/x-www-form-urlencoded")
                    .header("Accept", "application/json")
                    .body(form)
                    .send()
                    .await
                {
                    Ok(resp) if resp.status().is_success() => {
                        revoked = true;
                        break;
                    }
                    Ok(resp) if resp.status().as_u16() < 500 => {
                        break;
                    }
                    _ => {}
                }
                tokio::time::sleep(Duration::from_secs(attempt + 1)).await;
            }
        }
    }

    let mut store = AuthStore::try_load()?;
    if refresh_target(&mut store, &acc).is_none() {
        bail!("ChatGPT account changed during logout");
    }
    if remove_account {
        store.accounts.remove(&active_key);
        if store.active.as_deref() == Some(active_key.as_str()) {
            store.active = None;
        }
    } else if let Some(target) = store.accounts.get_mut(&active_key) {
        target.access_token.clear();
        target.refresh_token = None;
        target.id_token = None;
        target.expires_at = 0.0;
    }
    store.save()?;
    Ok(revoked)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn incomplete_oauth_claims_are_rejected() {
        let claims = json!({
            "iss": "https://issuer.example",
            "aud": ["client"], "exp": chrono::Utc::now().timestamp() + 60,
            "nonce": "request", "sub": "account",
        });
        let validate = |payload: &Value| {
            let encoded = b64url_nopad(payload.to_string().as_bytes());
            validate_id_token_claims(
                &format!("header.{encoded}.unused"),
                "https://issuer.example",
                "client",
                Some("request"),
            )
        };
        assert!(validate(&claims).is_ok());
        for key in ["iss", "aud", "exp", "nonce", "sub"] {
            let mut partial = claims.clone();
            partial.as_object_mut().unwrap().remove(key);
            assert!(validate(&partial).is_err());
        }
    }

    #[test]
    fn refresh_must_not_modify_a_different_or_newer_sign_in() {
        let account = OAuthAccount {
            subject: "first".into(),
            client_id: "one".into(),
            ..Default::default()
        };
        let mut store = AuthStore {
            active: Some("second".into()),
            ..Default::default()
        };
        store.accounts.insert("first".into(), account.clone());
        store
            .accounts
            .insert("second".into(), OAuthAccount::default());
        let target = refresh_target(&mut store, &account).unwrap();
        assert_eq!(target.subject, "first");
        target.client_id = "next".into();
        assert!(refresh_target(&mut store, &account).is_none());
    }
}
