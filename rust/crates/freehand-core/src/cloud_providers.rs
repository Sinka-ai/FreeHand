use crate::auth::{AuthStore, CredentialSource, ResolvedCredential};
use crate::config::SessionConfig;
use crate::providers::{
    build_anthropic_payload, build_openai_chat_payload, build_openai_responses_payload,
    classify_http_error, merge_anthropic_messages, parse_anthropic_sse_response,
    parse_openai_chat_sse_response, parse_openai_responses_sse_response, ProviderError,
    ProviderTurnOutput, StreamDelta,
};
use anyhow::{anyhow, Context, Result};
use base64::Engine;
use chrono::{DateTime, Utc};
use futures_util::StreamExt;
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;
use tokio::process::Command;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use url::Url;

type HmacSha256 = Hmac<Sha256>;

pub const COPILOT_INTEGRATION_ID: &str = "vscode-chat";
pub const COPILOT_EDITOR_VERSION: &str = "vscode/1.99.0";
pub const COPILOT_PLUGIN_VERSION: &str = "copilot-chat/0.26.0";
pub const DEFAULT_AZURE_API_VERSION: &str = "2025-04-01-preview";

// =========================================================================
// 1. GitHub Copilot (`provider = "copilot"`)
// =========================================================================

#[derive(Clone)]
struct CachedCopilotToken {
    gh_token: String,
    api_token: String,
    expires_at: i64,
}

static COPILOT_TOKEN_CACHE: OnceLock<Mutex<Option<CachedCopilotToken>>> = OnceLock::new();

/// Resolves a GitHub or Copilot token from `COPILOT_GITHUB_TOKEN` / `GH_TOKEN` / `GITHUB_TOKEN`,
/// saved key in `~/.freehand/auth.json`, or `gh auth token`.
pub async fn resolve_copilot_raw_token(store: &AuthStore) -> Result<(String, String)> {
    for env_name in ["COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"] {
        if let Ok(val) = std::env::var(env_name) {
            if !val.trim().is_empty() {
                return Ok((val.trim().to_string(), format!("${env_name}")));
            }
        }
    }
    if let Some(saved) = store.api_keys.get("COPILOT_GITHUB_TOKEN") {
        if !saved.trim().is_empty() {
            return Ok((
                saved.trim().to_string(),
                "COPILOT_GITHUB_TOKEN (saved)".to_string(),
            ));
        }
    }

    // Fallback: query GitHub CLI (`gh auth token`)
    let gh_res = tokio::time::timeout(
        Duration::from_secs(5),
        Command::new("gh").args(["auth", "token"]).output(),
    )
    .await;
    if let Ok(Ok(out)) = gh_res {
        if out.status.success() {
            let tok = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !tok.is_empty() {
                return Ok((tok, "gh auth token".to_string()));
            }
        }
    }

    Err(anyhow!(
        "No GitHub Copilot credentials found. Set $COPILOT_GITHUB_TOKEN or sign in with `gh auth login`."
    ))
}

fn needs_copilot_token_exchange(raw_token: &str) -> bool {
    raw_token.starts_with("gho_")
        || raw_token.starts_with("ghu_")
        || raw_token.starts_with("ghp_")
        || raw_token.starts_with("github_pat_")
}

/// Exchanges a GitHub OAuth/PAT token for a short-lived Copilot API bearer token
/// (`https://api.github.com/copilot_internal/v2/token`), or returns `raw_token` directly
/// if it is already a Copilot bearer token.
pub async fn exchange_copilot_bearer_token(
    client: &reqwest::Client,
    raw_token: &str,
) -> std::result::Result<String, ProviderError> {
    if !needs_copilot_token_exchange(raw_token) {
        return Ok(raw_token.to_string());
    }

    let now = Utc::now().timestamp();
    let cache_mutex = COPILOT_TOKEN_CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = cache_mutex.lock() {
        if let Some(ref entry) = *guard {
            if entry.gh_token == raw_token && entry.expires_at - 120 > now {
                return Ok(entry.api_token.clone());
            }
        }
    }

    let gh_api_base = std::env::var("FREEHAND_GITHUB_API_BASE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "https://api.github.com".to_string());
    let exchange_url = format!(
        "{}/copilot_internal/v2/token",
        gh_api_base.trim_end_matches('/')
    );

    let resp = client
        .get(&exchange_url)
        .header("Authorization", format!("token {raw_token}"))
        .header("Accept", "application/json")
        .header("Editor-Version", COPILOT_EDITOR_VERSION)
        .header("Editor-Plugin-Version", COPILOT_PLUGIN_VERSION)
        .header("User-Agent", "GithubCopilot/1.250.0")
        .send()
        .await
        .map_err(|e| ProviderError::Transport(format!("Copilot token exchange failed: {e}")))?;

    let status = resp.status().as_u16();
    let text = resp.text().await.unwrap_or_default();
    if !(200..300).contains(&status) {
        return Err(ProviderError::Http {
            status,
            body: format!("Copilot token exchange HTTP {status}: {text}"),
            retryable: status == 429 || status >= 500,
        });
    }

    let body: Value = serde_json::from_str(&text)
        .map_err(|e| ProviderError::Transport(format!("invalid Copilot token JSON: {e}")))?;
    let api_tok = body
        .get("token")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ProviderError::Transport("Copilot token response missing 'token'".into()))?
        .to_string();
    let expires_at = body
        .get("expires_at")
        .and_then(|v| v.as_i64())
        .unwrap_or(now + 1500);

    if let Ok(mut guard) = cache_mutex.lock() {
        *guard = Some(CachedCopilotToken {
            gh_token: raw_token.to_string(),
            api_token: api_tok.clone(),
            expires_at,
        });
    }

    Ok(api_tok)
}

fn items_contain_images(items: &[Value]) -> bool {
    items.iter().any(|it| {
        it.get("content")
            .and_then(|c| c.as_array())
            .map(|arr| {
                arr.iter().any(|part| {
                    matches!(
                        part.get("type").and_then(|t| t.as_str()),
                        Some("image_url" | "input_image" | "image")
                    )
                })
            })
            .unwrap_or(false)
    })
}

#[allow(clippy::too_many_arguments)]
pub async fn call_copilot_chat(
    client: &reqwest::Client,
    cfg: &SessionConfig,
    cred: &ResolvedCredential,
    system_prompt: &str,
    wire_items: &[Value],
    tool_spec: &Value,
    session_id: &str,
    delta_tx: &mpsc::UnboundedSender<StreamDelta>,
    cancel: &CancellationToken,
) -> std::result::Result<ProviderTurnOutput, ProviderError> {
    let bearer = exchange_copilot_bearer_token(client, &cred.token).await?;
    let base = if cfg.api_base.trim().is_empty() {
        "https://api.githubcopilot.com"
    } else {
        cfg.api_base.trim().trim_end_matches('/')
    };
    let url = format!("{base}/chat/completions");

    let mut payload = build_openai_chat_payload(cfg, system_prompt, wire_items, tool_spec);
    if cfg.model == "auto" {
        payload["model"] = json!("gpt-4.1");
    }

    let mut req = client
        .post(&url)
        .header("Content-Type", "application/json")
        .header("Accept", "text/event-stream")
        .header("Copilot-Integration-Id", COPILOT_INTEGRATION_ID)
        .header("Editor-Version", COPILOT_EDITOR_VERSION)
        .header("Editor-Plugin-Version", COPILOT_PLUGIN_VERSION)
        .header("Openai-Intent", "conversation-panel")
        .header("x-session-id", session_id);
    if !bearer.is_empty() {
        req = req.bearer_auth(&bearer);
    }
    if items_contain_images(wire_items) {
        req = req.header("Copilot-Vision-Request", "true");
    }

    let resp = tokio::select! {
        r = req.json(&payload).send() => r.map_err(|e| ProviderError::Transport(e.to_string()))?,
        _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
    };

    let status = resp.status().as_u16();
    if !resp.status().is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(classify_http_error(status, body));
    }

    parse_openai_chat_sse_response(resp, delta_tx, cancel).await
}

// =========================================================================
// 2. Amazon Bedrock (`bedrock` / `bedrock-openai`) — Bearer & AWS SigV4
// =========================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AwsSigV4Credentials {
    pub access_key_id: String,
    pub secret_access_key: String,
    pub session_token: Option<String>,
}

impl AwsSigV4Credentials {
    pub fn from_env_or_profile() -> Option<Self> {
        let ak = std::env::var("AWS_ACCESS_KEY_ID")
            .ok()
            .filter(|s| !s.trim().is_empty());
        let sk = std::env::var("AWS_SECRET_ACCESS_KEY")
            .ok()
            .filter(|s| !s.trim().is_empty());
        if let (Some(access_key_id), Some(secret_access_key)) = (ak, sk) {
            let session_token = std::env::var("AWS_SESSION_TOKEN")
                .ok()
                .filter(|s| !s.trim().is_empty());
            return Some(Self {
                access_key_id: access_key_id.trim().to_string(),
                secret_access_key: secret_access_key.trim().to_string(),
                session_token: session_token.map(|s| s.trim().to_string()),
            });
        }

        // Fallback: parse ~/.aws/credentials INI for [default] or $AWS_PROFILE
        let profile = std::env::var("AWS_PROFILE")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "default".to_string());
        let cred_file = std::env::var("AWS_SHARED_CREDENTIALS_FILE")
            .ok()
            .map(PathBuf::from)
            .or_else(|| dirs::home_dir().map(|h| h.join(".aws").join("credentials")))?;
        let raw = fs::read_to_string(cred_file).ok()?;
        parse_aws_credentials_ini(&raw, &profile)
    }
}

pub fn parse_aws_credentials_ini(raw: &str, profile: &str) -> Option<AwsSigV4Credentials> {
    let mut current_section = String::new();
    let mut ak = None;
    let mut sk = None;
    let mut st = None;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
            continue;
        }
        if let Some(sec) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            current_section = sec.trim().to_string();
            continue;
        }
        if current_section == profile {
            if let Some((k, v)) = trimmed.split_once('=') {
                let val = v.trim().trim_matches('"').trim_matches('\'').to_string();
                match k.trim() {
                    "aws_access_key_id" if !val.is_empty() => ak = Some(val),
                    "aws_secret_access_key" if !val.is_empty() => sk = Some(val),
                    "aws_session_token" if !val.is_empty() => st = Some(val),
                    _ => {}
                }
            }
        }
    }
    Some(AwsSigV4Credentials {
        access_key_id: ak?,
        secret_access_key: sk?,
        session_token: st,
    })
}

pub fn resolve_bedrock_region(cfg: &SessionConfig) -> String {
    if let Some(r) = cfg.extra.get("region").and_then(|v| v.as_str()) {
        if !r.trim().is_empty() {
            return r.trim().to_string();
        }
    }
    if let Ok(u) = Url::parse(&cfg.api_base) {
        if let Some(host) = u.host_str() {
            // bedrock-runtime.<region>.amazonaws.com
            let parts: Vec<&str> = host.split('.').collect();
            if parts.len() >= 4 && parts[0].starts_with("bedrock") {
                return parts[1].to_string();
            }
        }
    }
    std::env::var("AWS_REGION")
        .or_else(|_| std::env::var("AWS_DEFAULT_REGION"))
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "us-east-1".to_string())
}

pub fn expand_bedrock_api_base(cfg: &SessionConfig) -> String {
    let region = resolve_bedrock_region(cfg);
    let base = if cfg.api_base.trim().is_empty() {
        "https://bedrock-runtime.{region}.amazonaws.com".to_string()
    } else {
        cfg.api_base.trim().trim_end_matches('/').to_string()
    };
    base.replace("{region}", &region)
}

fn hmac_sha256(key: &[u8], data: &[u8]) -> Vec<u8> {
    let mut mac = HmacSha256::new_from_slice(key).expect("HMAC accepts any key size");
    mac.update(data);
    mac.finalize().into_bytes().to_vec()
}

fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    hex::encode(h.finalize())
}

/// URI-encodes an RFC 3986 unreserved string (`A-Za-z0-9-._~` unescaped; `/` preserved only if `encode_slash == false`).
fn aws_uri_encode(input: &str, encode_slash: bool) -> String {
    let mut out = String::with_capacity(input.len() + 8);
    for b in input.bytes() {
        let unreserved = b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~');
        if unreserved || (!encode_slash && b == b'/') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Computes AWS Signature Version 4 (`AWS4-HMAC-SHA256`) headers for an HTTP request.
/// Returns a sorted map of headers to attach (`Authorization`, `x-amz-date`, `x-amz-content-sha256`, and optional `x-amz-security-token`).
#[allow(clippy::too_many_arguments)]
pub fn sign_aws_sigv4_headers(
    method: &str,
    full_url: &str,
    region: &str,
    service: &str,
    creds: &AwsSigV4Credentials,
    content_type: &str,
    body: &[u8],
    now: DateTime<Utc>,
) -> Result<BTreeMap<String, String>> {
    let parsed = Url::parse(full_url).with_context(|| format!("invalid AWS URL: {full_url}"))?;
    let host_only = parsed
        .host_str()
        .ok_or_else(|| anyhow!("AWS URL missing host: {full_url}"))?;
    let host_header = match parsed.port() {
        Some(port) => format!("{host_only}:{port}"),
        None => host_only.to_string(),
    };

    let amz_date = now.format("%Y%m%dT%H%M%SZ").to_string();
    let date_stamp = now.format("%Y%m%d").to_string();
    let payload_hash = sha256_hex(body);

    // Canonical URI: decode each segment once then RFC 3986 encode so `:` in Bedrock model IDs becomes `%3A` without double-encoding `%3A`.
    let raw_path = if parsed.path().is_empty() {
        "/"
    } else {
        parsed.path()
    };
    let canonical_uri = if raw_path == "/" {
        "/".to_string()
    } else {
        raw_path
            .split('/')
            .map(|seg| {
                let decoded = urlencoding::decode(seg)
                    .map(|c| c.into_owned())
                    .unwrap_or_else(|_| seg.to_string());
                aws_uri_encode(&decoded, true)
            })
            .collect::<Vec<_>>()
            .join("/")
    };

    let mut query_pairs: Vec<(String, String)> = parsed
        .query_pairs()
        .map(|(k, v)| (aws_uri_encode(&k, true), aws_uri_encode(&v, true)))
        .collect();
    query_pairs.sort();
    let canonical_query = query_pairs
        .into_iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join("&");

    let mut canon_headers: BTreeMap<String, String> = BTreeMap::new();
    canon_headers.insert("content-type".into(), content_type.trim().to_string());
    canon_headers.insert("host".into(), host_header);
    canon_headers.insert("x-amz-content-sha256".into(), payload_hash.clone());
    canon_headers.insert("x-amz-date".into(), amz_date.clone());
    if let Some(ref st) = creds.session_token {
        if !st.is_empty() {
            canon_headers.insert("x-amz-security-token".into(), st.clone());
        }
    }

    let canonical_headers_str = canon_headers
        .iter()
        .map(|(k, v)| format!("{k}:{v}\n"))
        .collect::<String>();
    let signed_headers_list = canon_headers.keys().cloned().collect::<Vec<_>>().join(";");

    let canonical_request = format!(
        "{}\n{}\n{}\n{}\n{}\n{}",
        method.to_uppercase(),
        canonical_uri,
        canonical_query,
        canonical_headers_str,
        signed_headers_list,
        payload_hash
    );
    let canonical_request_hash = sha256_hex(canonical_request.as_bytes());
    let credential_scope = format!("{date_stamp}/{region}/{service}/aws4_request");
    let string_to_sign =
        format!("AWS4-HMAC-SHA256\n{amz_date}\n{credential_scope}\n{canonical_request_hash}");

    let k_secret = format!("AWS4{}", creds.secret_access_key);
    let k_date = hmac_sha256(k_secret.as_bytes(), date_stamp.as_bytes());
    let k_region = hmac_sha256(&k_date, region.as_bytes());
    let k_service = hmac_sha256(&k_region, service.as_bytes());
    let k_signing = hmac_sha256(&k_service, b"aws4_request");
    let signature = hex::encode(hmac_sha256(&k_signing, string_to_sign.as_bytes()));

    let authorization = format!(
        "AWS4-HMAC-SHA256 Credential={}/{credential_scope}, SignedHeaders={signed_headers_list}, Signature={signature}",
        creds.access_key_id
    );

    let mut out = BTreeMap::new();
    out.insert("Authorization".into(), authorization);
    out.insert("x-amz-date".into(), amz_date);
    out.insert("x-amz-content-sha256".into(), payload_hash);
    if let Some(ref st) = creds.session_token {
        if !st.is_empty() {
            out.insert("x-amz-security-token".into(), st.clone());
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub async fn call_bedrock_openai(
    client: &reqwest::Client,
    cfg: &SessionConfig,
    cred: &ResolvedCredential,
    system_prompt: &str,
    wire_items: &[Value],
    tool_spec: &Value,
    delta_tx: &mpsc::UnboundedSender<StreamDelta>,
    cancel: &CancellationToken,
) -> std::result::Result<ProviderTurnOutput, ProviderError> {
    let region = resolve_bedrock_region(cfg);
    let base = expand_bedrock_api_base(cfg);
    let url = if base.ends_with("/v1") {
        format!("{base}/chat/completions")
    } else {
        format!("{base}/openai/v1/chat/completions")
    };

    let payload = build_openai_chat_payload(cfg, system_prompt, wire_items, tool_spec);
    let body_bytes =
        serde_json::to_vec(&payload).map_err(|e| ProviderError::Transport(e.to_string()))?;

    let mut req = client
        .post(&url)
        .header("Content-Type", "application/json")
        .header("Accept", "text/event-stream");

    if !cred.token.is_empty() {
        req = req.bearer_auth(&cred.token);
    } else if matches!(cred.source, CredentialSource::CloudAuth { .. }) {
        let aws_creds = AwsSigV4Credentials::from_env_or_profile()
            .ok_or_else(|| ProviderError::Transport("AWS credentials unavailable".into()))?;
        let sig_headers = sign_aws_sigv4_headers(
            "POST",
            &url,
            &region,
            "bedrock",
            &aws_creds,
            "application/json",
            &body_bytes,
            Utc::now(),
        )
        .map_err(|e| ProviderError::Transport(e.to_string()))?;
        for (k, v) in sig_headers {
            req = req.header(k, v);
        }
    }

    let resp = tokio::select! {
        r = req.body(body_bytes).send() => r.map_err(|e| ProviderError::Transport(e.to_string()))?,
        _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
    };

    let status = resp.status().as_u16();
    if !resp.status().is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(classify_http_error(status, body));
    }
    parse_openai_chat_sse_response(resp, delta_tx, cancel).await
}

#[allow(clippy::too_many_arguments)]
pub async fn call_bedrock_anthropic(
    client: &reqwest::Client,
    cfg: &SessionConfig,
    cred: &ResolvedCredential,
    system_prompt: &str,
    wire_items: &[Value],
    tool_spec: &Value,
    delta_tx: &mpsc::UnboundedSender<StreamDelta>,
    cancel: &CancellationToken,
) -> std::result::Result<ProviderTurnOutput, ProviderError> {
    let region = resolve_bedrock_region(cfg);
    let base = expand_bedrock_api_base(cfg);
    let use_bearer = !cred.token.is_empty();

    let (url, body_bytes) = if use_bearer {
        let target = if base.ends_with("/v1") {
            format!("{base}/messages")
        } else if base.ends_with("/anthropic") {
            format!("{base}/v1/messages")
        } else {
            format!("{base}/anthropic/v1/messages")
        };
        let payload = build_anthropic_payload(cfg, system_prompt, wire_items, tool_spec);
        let bytes =
            serde_json::to_vec(&payload).map_err(|e| ProviderError::Transport(e.to_string()))?;
        (target, bytes)
    } else {
        // Native Bedrock Runtime SigV4 `invoke-with-response-stream`
        let runtime_root = base
            .strip_suffix("/anthropic/v1")
            .or_else(|| base.strip_suffix("/anthropic"))
            .unwrap_or(&base);
        let encoded_model = urlencoding::encode(&cfg.model);
        let target = format!("{runtime_root}/model/{encoded_model}/invoke-with-response-stream");

        let mut payload = build_anthropic_payload(cfg, system_prompt, wire_items, tool_spec);
        if let Some(obj) = payload.as_object_mut() {
            obj.remove("model");
            obj.remove("stream");
            obj.insert("anthropic_version".into(), json!("bedrock-2023-05-31"));
        }
        let bytes =
            serde_json::to_vec(&payload).map_err(|e| ProviderError::Transport(e.to_string()))?;
        (target, bytes)
    };

    let mut req = client.post(&url).header("Content-Type", "application/json");
    if use_bearer {
        req = req
            .bearer_auth(&cred.token)
            .header("anthropic-version", "2023-06-01");
    } else if matches!(cred.source, CredentialSource::CloudAuth { .. }) {
        let aws_creds = AwsSigV4Credentials::from_env_or_profile()
            .ok_or_else(|| ProviderError::Transport("AWS credentials unavailable".into()))?;
        let sig_headers = sign_aws_sigv4_headers(
            "POST",
            &url,
            &region,
            "bedrock",
            &aws_creds,
            "application/json",
            &body_bytes,
            Utc::now(),
        )
        .map_err(|e| ProviderError::Transport(e.to_string()))?;
        for (k, v) in sig_headers {
            req = req.header(k, v);
        }
    }

    let resp = tokio::select! {
        r = req.body(body_bytes).send() => r.map_err(|e| ProviderError::Transport(e.to_string()))?,
        _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
    };

    let status = resp.status().as_u16();
    if !resp.status().is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(classify_http_error(status, body));
    }

    let ctype = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_lowercase();
    if ctype.contains("amazon.eventstream") {
        parse_bedrock_eventstream_anthropic(resp, delta_tx, cancel).await
    } else {
        parse_anthropic_sse_response(resp, delta_tx, cancel).await
    }
}

/// Decodes AWS `application/vnd.amazon.eventstream` binary framing (`[total_len:4][headers_len:4][prelude_crc:4][headers][payload][msg_crc:4]`)
/// where each chunk payload is `{"bytes": "<base64 Anthropic Messages JSON event>"}`.
async fn parse_bedrock_eventstream_anthropic(
    resp: reqwest::Response,
    delta_tx: &mpsc::UnboundedSender<StreamDelta>,
    cancel: &CancellationToken,
) -> std::result::Result<ProviderTurnOutput, ProviderError> {
    let mut buf: Vec<u8> = Vec::new();
    let mut synthetic_sse: Vec<u8> = Vec::new();
    let mut stream = resp.bytes_stream();

    loop {
        let chunk_opt = tokio::select! {
            c = stream.next() => c,
            _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
        };
        let Some(chunk_res) = chunk_opt else {
            break;
        };
        let chunk = chunk_res.map_err(|e| ProviderError::Transport(e.to_string()))?;
        buf.extend_from_slice(&chunk);

        while buf.len() >= 12 {
            let total_len = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
            let headers_len = u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]) as usize;
            if total_len < 16 || headers_len + 16 > total_len {
                return Err(ProviderError::Transport(
                    "malformed Bedrock eventstream frame".into(),
                ));
            }
            if buf.len() < total_len {
                break;
            }
            let frame: Vec<u8> = buf.drain(..total_len).collect();
            let payload_start = 12 + headers_len;
            let payload_end = total_len - 4;
            if let Ok(wrapper) = serde_json::from_slice::<Value>(&frame[payload_start..payload_end])
            {
                if let Some(b64) = wrapper.get("bytes").and_then(|v| v.as_str()) {
                    if let Ok(decoded) = base64::engine::general_purpose::STANDARD.decode(b64) {
                        synthetic_sse.extend_from_slice(b"data: ");
                        synthetic_sse.extend_from_slice(&decoded);
                        synthetic_sse.extend_from_slice(b"\n\n");
                    }
                } else if let Some(msg) = wrapper.get("message").and_then(|v| v.as_str()) {
                    return Err(ProviderError::Http {
                        status: 500,
                        body: msg.to_string(),
                        retryable: true,
                    });
                }
            }
        }
    }

    crate::providers::parse_anthropic_sse_bytes(&synthetic_sse, delta_tx)
}

// =========================================================================
// 3. Azure OpenAI & Azure Foundry Claude (`azure` / `azure-claude`)
// =========================================================================

pub fn expand_azure_api_base(cfg: &SessionConfig) -> String {
    let resource = cfg
        .extra
        .get("resource")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .or_else(|| std::env::var("AZURE_OPENAI_RESOURCE").ok())
        .unwrap_or_else(|| "resource".to_string());
    cfg.api_base
        .trim()
        .trim_end_matches('/')
        .replace("{resource}", resource.trim())
}

pub fn azure_api_version(cfg: &SessionConfig) -> Option<String> {
    cfg.extra
        .get("api_version")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            std::env::var("AZURE_OPENAI_API_VERSION")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
}

/// Formats an Azure OpenAI endpoint URL:
/// - Unified v1 route (`https://<resource>.openai.azure.com/openai/v1`) -> `.../openai/v1/responses` (with optional `?api-version=...`).
/// - Classic deployment route (`https://<resource>.openai.azure.com` or `.../openai/deployments/<dep>`) ->
///   `https://<resource>.openai.azure.com/openai/deployments/<deployment>/responses?api-version=<ver>` (or `/chat/completions?api-version=<ver>`).
pub fn format_azure_openai_url(cfg: &SessionConfig, use_chat_completions: bool) -> String {
    let base = expand_azure_api_base(cfg);
    let suffix = if use_chat_completions {
        "chat/completions"
    } else {
        "responses"
    };
    let explicit_ver = azure_api_version(cfg);

    if base.ends_with("/openai/v1") || base.ends_with("/v1") {
        if let Some(ver) = explicit_ver {
            format!("{base}/{suffix}?api-version={}", urlencoding::encode(&ver))
        } else {
            format!("{base}/{suffix}")
        }
    } else if base.contains("/openai/deployments/") {
        let ver = explicit_ver.unwrap_or_else(|| DEFAULT_AZURE_API_VERSION.to_string());
        if base.ends_with(&format!("/{suffix}")) {
            format!("{base}?api-version={}", urlencoding::encode(&ver))
        } else {
            format!("{base}/{suffix}?api-version={}", urlencoding::encode(&ver))
        }
    } else {
        let deployment = cfg
            .extra
            .get("deployment")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&cfg.model);
        let ver = explicit_ver.unwrap_or_else(|| DEFAULT_AZURE_API_VERSION.to_string());
        format!(
            "{base}/openai/deployments/{}/{suffix}?api-version={}",
            urlencoding::encode(deployment),
            urlencoding::encode(&ver)
        )
    }
}

pub fn format_azure_claude_url(cfg: &SessionConfig) -> String {
    let base = expand_azure_api_base(cfg);
    let path = if base.ends_with("/messages") {
        base
    } else if base.ends_with("/v1") {
        format!("{base}/messages")
    } else if base.ends_with("/anthropic") {
        format!("{base}/v1/messages")
    } else {
        format!("{base}/anthropic/v1/messages")
    };
    if let Some(ver) = azure_api_version(cfg) {
        format!("{path}?api-version={}", urlencoding::encode(&ver))
    } else {
        path
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn call_azure_openai(
    client: &reqwest::Client,
    cfg: &SessionConfig,
    cred: &ResolvedCredential,
    system_prompt: &str,
    wire_items: &[Value],
    tool_spec: &Value,
    session_id: &str,
    delta_tx: &mpsc::UnboundedSender<StreamDelta>,
    cancel: &CancellationToken,
) -> std::result::Result<ProviderTurnOutput, ProviderError> {
    let use_chat = cfg.provider == "openai-chat"
        || cfg
            .extra
            .get("azure_mode")
            .and_then(|v| v.as_str())
            .map(|s| s == "chat")
            .unwrap_or(false);
    let url = format_azure_openai_url(cfg, use_chat);

    let payload = if use_chat {
        build_openai_chat_payload(cfg, system_prompt, wire_items, tool_spec)
    } else {
        build_openai_responses_payload(cfg, cred, system_prompt, wire_items, tool_spec)
    };

    let mut req = client
        .post(&url)
        .header("Content-Type", "application/json")
        .header("Accept", "text/event-stream")
        .header("session_id", session_id);
    if !cred.token.is_empty() {
        req = req.header("api-key", &cred.token);
    }

    let resp = tokio::select! {
        r = req.json(&payload).send() => r.map_err(|e| ProviderError::Transport(e.to_string()))?,
        _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
    };

    let status = resp.status().as_u16();
    if !resp.status().is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(classify_http_error(status, body));
    }

    if use_chat {
        parse_openai_chat_sse_response(resp, delta_tx, cancel).await
    } else {
        parse_openai_responses_sse_response(resp, delta_tx, cancel).await
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn call_azure_claude(
    client: &reqwest::Client,
    cfg: &SessionConfig,
    cred: &ResolvedCredential,
    system_prompt: &str,
    wire_items: &[Value],
    tool_spec: &Value,
    delta_tx: &mpsc::UnboundedSender<StreamDelta>,
    cancel: &CancellationToken,
) -> std::result::Result<ProviderTurnOutput, ProviderError> {
    let url = format_azure_claude_url(cfg);
    let payload = build_anthropic_payload(cfg, system_prompt, wire_items, tool_spec);

    let mut req = client
        .post(&url)
        .header("Content-Type", "application/json")
        .header("anthropic-version", "2023-06-01");
    if !cred.token.is_empty() {
        req = req
            .header("api-key", &cred.token)
            .header("x-api-key", &cred.token);
    }

    let resp = tokio::select! {
        r = req.json(&payload).send() => r.map_err(|e| ProviderError::Transport(e.to_string()))?,
        _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
    };

    let status = resp.status().as_u16();
    if !resp.status().is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(classify_http_error(status, body));
    }

    parse_anthropic_sse_response(resp, delta_tx, cancel).await
}

// =========================================================================
// 4. Google Vertex AI (`vertex` / `vertex-claude`)
// =========================================================================

#[derive(Clone)]
struct CachedGoogleToken {
    access_token: String,
    source: String,
    expires_at: i64,
}

static GOOGLE_ADC_CACHE: OnceLock<Mutex<Option<CachedGoogleToken>>> = OnceLock::new();

pub fn google_adc_file_path() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("GOOGLE_APPLICATION_CREDENTIALS") {
        if !explicit.trim().is_empty() {
            return Some(PathBuf::from(explicit.trim()));
        }
    }
    let root = if let Ok(sdk_cfg) = std::env::var("CLOUDSDK_CONFIG") {
        PathBuf::from(sdk_cfg)
    } else if cfg!(windows) {
        dirs::config_dir()?.join("gcloud")
    } else {
        dirs::home_dir()?.join(".config").join("gcloud")
    };
    let candidate = root.join("application_default_credentials.json");
    if candidate.is_file() {
        Some(candidate)
    } else {
        None
    }
}

/// Resolves a Google Cloud Application Default Credentials (ADC) OAuth2 access token via:
/// 1. `GOOGLE_OAUTH_ACCESS_TOKEN` / `CLOUDSDK_AUTH_ACCESS_TOKEN` / saved key
/// 2. `GOOGLE_APPLICATION_CREDENTIALS` (or `~/.config/gcloud/application_default_credentials.json`) `authorized_user` token refresh
/// 3. `gcloud auth application-default print-access-token`
/// 4. GCE metadata server (`GCE_METADATA_HOST`)
pub async fn resolve_google_vertex_token(store: &AuthStore) -> Result<(String, String)> {
    for env_var in ["GOOGLE_OAUTH_ACCESS_TOKEN", "CLOUDSDK_AUTH_ACCESS_TOKEN"] {
        if let Ok(val) = std::env::var(env_var) {
            if !val.trim().is_empty() {
                return Ok((val.trim().to_string(), format!("${env_var}")));
            }
        }
    }
    if let Some(saved) = store.api_keys.get("GOOGLE_OAUTH_ACCESS_TOKEN") {
        if !saved.trim().is_empty() {
            return Ok((
                saved.trim().to_string(),
                "GOOGLE_OAUTH_ACCESS_TOKEN (saved)".to_string(),
            ));
        }
    }

    let now = Utc::now().timestamp();
    let cache_mutex = GOOGLE_ADC_CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = cache_mutex.lock() {
        if let Some(ref cached) = *guard {
            if cached.expires_at - 120 > now {
                return Ok((cached.access_token.clone(), cached.source.clone()));
            }
        }
    }

    // Try refreshing `authorized_user` ADC JSON file directly over HTTPS
    if let Some(adc_path) = google_adc_file_path() {
        if let Ok(raw) = fs::read_to_string(&adc_path) {
            if let Ok(doc) = serde_json::from_str::<Value>(&raw) {
                if doc.get("type").and_then(|v| v.as_str()) == Some("authorized_user") {
                    if let (Some(cid), Some(csec), Some(rtok)) = (
                        doc.get("client_id").and_then(|v| v.as_str()),
                        doc.get("client_secret").and_then(|v| v.as_str()),
                        doc.get("refresh_token").and_then(|v| v.as_str()),
                    ) {
                        let token_uri = doc
                            .get("token_uri")
                            .and_then(|v| v.as_str())
                            .unwrap_or("https://oauth2.googleapis.com/token");
                        let form = format!(
                            "grant_type=refresh_token&client_id={}&client_secret={}&refresh_token={}",
                            urlencoding::encode(cid),
                            urlencoding::encode(csec),
                            urlencoding::encode(rtok)
                        );
                        if let Ok(client) = crate::providers::http_client() {
                            if let Ok(resp) = client
                                .post(token_uri)
                                .header("Content-Type", "application/x-www-form-urlencoded")
                                .body(form)
                                .send()
                                .await
                            {
                                if resp.status().is_success() {
                                    if let Ok(tbody) = resp.json::<Value>().await {
                                        if let Some(at) =
                                            tbody.get("access_token").and_then(|v| v.as_str())
                                        {
                                            let exp_in = tbody
                                                .get("expires_in")
                                                .and_then(|v| v.as_i64())
                                                .unwrap_or(3600);
                                            let src = "Google ADC".to_string();
                                            if let Ok(mut guard) = cache_mutex.lock() {
                                                *guard = Some(CachedGoogleToken {
                                                    access_token: at.to_string(),
                                                    source: src.clone(),
                                                    expires_at: now + exp_in,
                                                });
                                            }
                                            return Ok((at.to_string(), src));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Fallback: `gcloud auth application-default print-access-token`
    let gcloud_res = tokio::time::timeout(
        Duration::from_secs(10),
        Command::new("gcloud")
            .args(["auth", "application-default", "print-access-token"])
            .output(),
    )
    .await;
    if let Ok(Ok(out)) = gcloud_res {
        if out.status.success() {
            let tok = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !tok.is_empty() {
                let src = "gcloud ADC".to_string();
                if let Ok(mut guard) = cache_mutex.lock() {
                    *guard = Some(CachedGoogleToken {
                        access_token: tok.clone(),
                        source: src.clone(),
                        expires_at: now + 3000,
                    });
                }
                return Ok((tok, src));
            }
        }
    }

    // Optional GCE metadata server fallback when GCE_METADATA_HOST is configured
    if let Ok(meta_host) = std::env::var("GCE_METADATA_HOST") {
        if !meta_host.trim().is_empty() {
            let murl = format!(
                "http://{}/computeMetadata/v1/instance/service-accounts/default/token",
                meta_host.trim()
            );
            if let Ok(client) = crate::providers::http_client() {
                if let Ok(resp) = client
                    .get(&murl)
                    .header("Metadata-Flavor", "Google")
                    .send()
                    .await
                {
                    if resp.status().is_success() {
                        if let Ok(tbody) = resp.json::<Value>().await {
                            if let Some(at) = tbody.get("access_token").and_then(|v| v.as_str()) {
                                return Ok((at.to_string(), "GCE Metadata ADC".into()));
                            }
                        }
                    }
                }
            }
        }
    }

    Err(anyhow!(
        "No Google Cloud credentials found for Vertex AI. Run `gcloud auth application-default login` or set $GOOGLE_OAUTH_ACCESS_TOKEN."
    ))
}

pub fn expand_vertex_api_base(cfg: &SessionConfig) -> String {
    let project = cfg
        .extra
        .get("project")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .or_else(|| std::env::var("GOOGLE_CLOUD_PROJECT").ok())
        .or_else(|| std::env::var("GCLOUD_PROJECT").ok())
        .or_else(|| std::env::var("CLOUDSDK_CORE_PROJECT").ok())
        .unwrap_or_else(|| "my-project".to_string());
    let location = cfg
        .extra
        .get("location")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .or_else(|| std::env::var("GOOGLE_CLOUD_LOCATION").ok())
        .unwrap_or_else(|| "global".to_string());

    cfg.api_base
        .trim()
        .trim_end_matches('/')
        .replace("{project}", project.trim())
        .replace("{location}", location.trim())
}

pub fn format_vertex_claude_url(cfg: &SessionConfig) -> String {
    let base = expand_vertex_api_base(cfg);
    if base.contains(":streamRawPredict") {
        return base;
    }
    let clean_model = cfg.model.rsplit('/').next().unwrap_or(&cfg.model);
    if base.contains("/publishers/anthropic/models/") {
        format!("{base}:streamRawPredict")
    } else {
        format!("{base}/publishers/anthropic/models/{clean_model}:streamRawPredict")
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn call_vertex_gemini_chat(
    client: &reqwest::Client,
    cfg: &SessionConfig,
    cred: &ResolvedCredential,
    system_prompt: &str,
    wire_items: &[Value],
    tool_spec: &Value,
    delta_tx: &mpsc::UnboundedSender<StreamDelta>,
    cancel: &CancellationToken,
) -> std::result::Result<ProviderTurnOutput, ProviderError> {
    let base = expand_vertex_api_base(cfg);
    let url = if base.ends_with("/chat/completions") {
        base
    } else if base.ends_with("/endpoints/openapi") {
        format!("{base}/chat/completions")
    } else {
        format!("{base}/endpoints/openapi/chat/completions")
    };

    let payload = build_openai_chat_payload(cfg, system_prompt, wire_items, tool_spec);
    let mut req = client
        .post(&url)
        .header("Content-Type", "application/json")
        .header("Accept", "text/event-stream");
    if !cred.token.is_empty() {
        req = req.bearer_auth(&cred.token);
    }

    let resp = tokio::select! {
        r = req.json(&payload).send() => r.map_err(|e| ProviderError::Transport(e.to_string()))?,
        _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
    };

    let status = resp.status().as_u16();
    if !resp.status().is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(classify_http_error(status, body));
    }

    parse_openai_chat_sse_response(resp, delta_tx, cancel).await
}

#[allow(clippy::too_many_arguments)]
pub async fn call_vertex_claude(
    client: &reqwest::Client,
    cfg: &SessionConfig,
    cred: &ResolvedCredential,
    system_prompt: &str,
    wire_items: &[Value],
    tool_spec: &Value,
    delta_tx: &mpsc::UnboundedSender<StreamDelta>,
    cancel: &CancellationToken,
) -> std::result::Result<ProviderTurnOutput, ProviderError> {
    let url = format_vertex_claude_url(cfg);
    let messages = merge_anthropic_messages(wire_items);
    let max_tokens = cfg.max_output_tokens.unwrap_or(32_000);

    let mut payload = json!({
        "anthropic_version": "vertex-2023-10-16",
        "max_tokens": max_tokens,
        "system": [{
            "type": "text",
            "text": system_prompt,
            "cache_control": { "type": "ephemeral" }
        }],
        "messages": messages,
        "stream": true,
    });

    if !tool_spec.is_null() {
        payload["tools"] = json!([{
            "name": tool_spec["name"],
            "description": tool_spec["description"],
            "input_schema": tool_spec["parameters"],
        }]);
    }

    if cfg.reasoning_effort != "none"
        && (cfg.model.contains("3-7") || cfg.model.contains("4") || cfg.model.contains("5"))
    {
        let budget = match cfg.reasoning_effort.as_str() {
            "low" => 2048,
            "medium" => 8192,
            _ => 16000,
        };
        if max_tokens > budget {
            payload["thinking"] = json!({
                "type": "enabled",
                "budget_tokens": budget
            });
        }
    }

    let mut req = client
        .post(&url)
        .header("Content-Type", "application/json")
        .header("Accept", "text/event-stream");
    if !cred.token.is_empty() {
        req = req.bearer_auth(&cred.token);
    }

    let resp = tokio::select! {
        r = req.json(&payload).send() => r.map_err(|e| ProviderError::Transport(e.to_string()))?,
        _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
    };

    let status = resp.status().as_u16();
    if !resp.status().is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(classify_http_error(status, body));
    }

    parse_anthropic_sse_response(resp, delta_tx, cancel).await
}
