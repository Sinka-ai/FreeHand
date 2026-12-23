use crate::config::{
    find_service, freehand_home, load_settings, save_settings, SessionConfig, SERVICES,
};
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;
use url::{Host, Url};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct OAuthAccount {
    #[serde(default)]
    pub subject: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub email: Option<String>,
    #[serde(default)]
    pub issuer: String,
    #[serde(default)]
    pub client_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ext_agent_host_id: Option<String>,
    #[serde(default)]
    pub access_token: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refresh_token: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id_token: Option<String>,
    #[serde(default = "default_bearer")]
    pub token_type: String,
    #[serde(default)]
    pub expires_at: f64,
    #[serde(default)]
    pub scopes: Vec<String>,
    #[serde(default)]
    pub plan_usage: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub saved_at: Option<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

fn default_bearer() -> String {
    "Bearer".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AuthStore {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active: Option<String>,
    #[serde(default)]
    pub accounts: BTreeMap<String, OAuthAccount>,
    #[serde(default)]
    pub api_keys: BTreeMap<String, String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl AuthStore {
    pub fn path() -> PathBuf {
        freehand_home().join("auth.json")
    }

    pub fn try_load() -> Result<Self> {
        load_settings(&Self::path())
    }

    pub fn load() -> Self {
        Self::try_load().unwrap_or_default()
    }

    pub fn save(&self) -> Result<()> {
        save_settings(&Self::path(), self)
    }

    pub(crate) fn selected_account(&self) -> Option<&OAuthAccount> {
        self.accounts.get(self.active.as_ref()?)
    }

    pub fn active_account(&self) -> Option<&OAuthAccount> {
        self.selected_account().filter(|acc| {
            acc.plan_usage && acc.refresh_token.as_ref().is_some_and(|s| !s.is_empty())
        })
    }
    // Use the same rule for requests, the connection picker and the session label.
    pub fn chatgpt_account_for(&self, cfg: &SessionConfig) -> Option<&OAuthAccount> {
        let is_official_openai = cfg.provider == "openai-responses"
            && cfg
                .api_base
                .trim_end_matches('/')
                .eq_ignore_ascii_case("https://api.openai.com/v1");
        let use_plan = cfg.auth == "chatgpt"
            || (cfg.auth == "auto" && matches!(explicit_key(cfg), None | Some("OPENAI_API_KEY")));
        if is_official_openai && use_plan && !cfg.extra.get("gateway").is_some_and(|g| !g.is_null())
        {
            self.active_account()
        } else {
            None
        }
    }
}

#[derive(Debug, Clone)]
pub enum CredentialSource {
    ChatGptOAuth { email: Option<String> },
    Environment { var: String },
    SavedKey { var: String },
    CloudAuth { label: String },
    LocalUnauthenticated,
}

#[derive(Debug, Clone)]
pub struct ResolvedCredential {
    pub token: String,
    pub source: CredentialSource,
    pub is_chatgpt_plan: bool,
}

impl ResolvedCredential {
    pub fn account_label(&self) -> String {
        match &self.source {
            CredentialSource::ChatGptOAuth { email } => {
                email.clone().unwrap_or_else(|| "ChatGPT sign-in".into())
            }
            CredentialSource::Environment { var } => format!("${var}"),
            CredentialSource::SavedKey { var } => format!("{var} (saved)"),
            CredentialSource::CloudAuth { label } => label.clone(),
            CredentialSource::LocalUnauthenticated => "local endpoint".into(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CloudEndpoint {
    Bedrock,
    Azure,
    AzureClaude,
    Vertex,
    Copilot,
}

pub(crate) fn cloud_endpoint(base: &str) -> Option<CloudEndpoint> {
    let url = Url::parse(base).ok()?;
    if url.scheme() != "https"
        || url.port().is_some()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return None;
    }
    let host = url.domain()?;
    let named_host = |suffix: &str| {
        host.strip_suffix(suffix)
            .is_some_and(|name| !name.is_empty() && !name.contains('.'))
    };
    if host.starts_with("bedrock-runtime.")
        && host.ends_with(".amazonaws.com")
        && host.split('.').count() == 4
    {
        Some(CloudEndpoint::Bedrock)
    } else if named_host(".openai.azure.com") {
        Some(CloudEndpoint::Azure)
    } else if named_host(".services.ai.azure.com") {
        Some(CloudEndpoint::AzureClaude)
    } else if host == "aiplatform.googleapis.com" || named_host("-aiplatform.googleapis.com") {
        Some(CloudEndpoint::Vertex)
    } else if host == "api.githubcopilot.com" {
        Some(CloudEndpoint::Copilot)
    } else {
        None
    }
}

pub fn local_endpoint(base: &str) -> bool {
    let Ok(url) = Url::parse(base) else {
        return false;
    };
    match url.host() {
        Some(Host::Domain("localhost")) => true,
        Some(Host::Ipv4(ip)) => ip.is_loopback(),
        Some(Host::Ipv6(ip)) => ip.is_loopback(),
        _ => false,
    }
}

fn explicit_key(cfg: &SessionConfig) -> Option<&str> {
    cfg.api_key_env
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

pub fn key_env_for_config(cfg: &SessionConfig) -> Option<String> {
    if matches!(cfg.auth.as_str(), "none" | "chatgpt") {
        return None;
    }
    if let Some(explicit) = explicit_key(cfg) {
        return Some(explicit.to_string());
    }
    let base = cfg.api_base.trim_end_matches('/');
    for svc in SERVICES {
        if let Some(env_name) = svc.api_key_env {
            if svc
                .api_base
                .trim_end_matches('/')
                .eq_ignore_ascii_case(base)
            {
                return Some(env_name.to_string());
            }
        }
    }
    let env_name = match cloud_endpoint(base)? {
        CloudEndpoint::Bedrock => "AWS_BEARER_TOKEN_BEDROCK",
        CloudEndpoint::Azure => "AZURE_OPENAI_API_KEY",
        CloudEndpoint::AzureClaude => "ANTHROPIC_FOUNDRY_API_KEY",
        CloudEndpoint::Vertex => "GOOGLE_OAUTH_ACCESS_TOKEN",
        CloudEndpoint::Copilot => "COPILOT_GITHUB_TOKEN",
    };
    Some(env_name.to_string())
}

fn unauthenticated() -> ResolvedCredential {
    ResolvedCredential {
        token: String::new(),
        source: CredentialSource::LocalUnauthenticated,
        is_chatgpt_plan: false,
    }
}

pub async fn resolve_credential(cfg: &SessionConfig) -> Result<ResolvedCredential> {
    if cfg.auth == "none" {
        return Ok(unauthenticated());
    }
    let store = AuthStore::try_load()?;
    let endpoint = cloud_endpoint(&cfg.api_base);
    let local = local_endpoint(&cfg.api_base);
    if let Some(acc) = store.chatgpt_account_for(cfg) {
        let now = chrono::Utc::now().timestamp() as f64;
        let token = if acc.access_token.is_empty() || acc.expires_at - now < 300.0 {
            crate::oauth::refresh_chatgpt_oauth_account(acc).await?
        } else {
            acc.access_token.clone()
        };
        return Ok(ResolvedCredential {
            token,
            source: CredentialSource::ChatGptOAuth {
                email: acc.email.clone(),
            },
            is_chatgpt_plan: true,
        });
    }
    if cfg.auth == "chatgpt" {
        return Err(anyhow!(
            "ChatGPT requires a valid sign-in and the official OpenAI Responses endpoint."
        ));
    }

    let explicit_key = explicit_key(cfg);
    let copilot_base = endpoint == Some(CloudEndpoint::Copilot)
        || (local
            && std::env::var("FREEHAND_GITHUB_API_BASE").as_deref() == Ok(cfg.api_base.as_str()));
    if cfg.provider == "copilot"
        && copilot_base
        && matches!(explicit_key, None | Some("COPILOT_GITHUB_TOKEN"))
    {
        if let Ok((tok, label)) = crate::cloud_providers::resolve_copilot_raw_token(&store).await {
            return Ok(ResolvedCredential {
                token: tok,
                source: CredentialSource::CloudAuth { label },
                is_chatgpt_plan: false,
            });
        }
    }

    if endpoint == Some(CloudEndpoint::Vertex)
        && (cfg.auth == "google"
            || matches!(explicit_key, None | Some("GOOGLE_OAUTH_ACCESS_TOKEN")))
    {
        let (token, label) = crate::cloud_providers::resolve_google_vertex_token(&store).await?;
        return Ok(ResolvedCredential {
            token,
            source: CredentialSource::CloudAuth { label },
            is_chatgpt_plan: false,
        });
    }
    if cfg.auth == "google" {
        return Err(anyhow!(
            "Google Cloud sign-in requires a Vertex AI endpoint."
        ));
    }

    // 2. Check environment variable or saved API key
    if let Some(env_var) = key_env_for_config(cfg) {
        if let Ok(val) = std::env::var(&env_var) {
            if !val.trim().is_empty() {
                return Ok(ResolvedCredential {
                    token: val.trim().to_string(),
                    source: CredentialSource::Environment { var: env_var },
                    is_chatgpt_plan: false,
                });
            }
        }
        if let Some(saved) = store.api_keys.get(&env_var) {
            if !saved.trim().is_empty() {
                return Ok(ResolvedCredential {
                    token: saved.trim().to_string(),
                    source: CredentialSource::SavedKey { var: env_var },
                    is_chatgpt_plan: false,
                });
            }
        }
    }

    // 2b. Amazon Bedrock AWS SigV4 fallback (`AWS_ACCESS_KEY_ID` + `AWS_SECRET_ACCESS_KEY`)
    if endpoint == Some(CloudEndpoint::Bedrock)
        && matches!(explicit_key, None | Some("AWS_BEARER_TOKEN_BEDROCK"))
        && crate::cloud_providers::AwsSigV4Credentials::from_env_or_profile().is_some()
    {
        return Ok(ResolvedCredential {
            token: String::new(),
            source: CredentialSource::CloudAuth {
                label: "AWS SigV4".into(),
            },
            is_chatgpt_plan: false,
        });
    }

    // 2c. Azure Foundry secondary `AZURE_API_KEY` env check
    if endpoint == Some(CloudEndpoint::AzureClaude)
        && matches!(explicit_key, None | Some("ANTHROPIC_FOUNDRY_API_KEY"))
    {
        if let Ok(val) = std::env::var("AZURE_API_KEY") {
            if !val.trim().is_empty() {
                return Ok(ResolvedCredential {
                    token: val.trim().to_string(),
                    source: CredentialSource::Environment {
                        var: "AZURE_API_KEY".into(),
                    },
                    is_chatgpt_plan: false,
                });
            }
        }
    }

    // 3. Allow unauthenticated localhost endpoints (e.g. Ollama / llama.cpp / vLLM / local test mocks)
    if local {
        return Ok(unauthenticated());
    }

    let hint = key_env_for_config(cfg).unwrap_or_else(|| "API key (--api-key-env)".into());
    Err(anyhow!(
        "No credentials found for provider '{}' ({}). Set ${} or run `freehand login`.",
        cfg.provider,
        cfg.api_base,
        hint
    ))
}

pub fn save_service_api_key(service_or_env: &str, key: &str) -> Result<String> {
    let env_name = if let Some(svc) = find_service(service_or_env) {
        svc.api_key_env
            .ok_or_else(|| anyhow!("service '{}' uses OAuth sign-in, not an API key", svc.id))?
            .to_string()
    } else {
        service_or_env.to_string()
    };
    let mut store = AuthStore::try_load()?;
    store
        .api_keys
        .insert(env_name.clone(), key.trim().to_string());
    store.save()?;
    Ok(env_name)
}

pub fn remove_service_credential(service_or_env: &str) -> Result<()> {
    let mut store = AuthStore::try_load()?;
    if service_or_env.eq_ignore_ascii_case("chatgpt") {
        if let Some(act) = store.active.take() {
            store.accounts.remove(&act);
        }
    } else if let Some(svc) = find_service(service_or_env) {
        if let Some(env_name) = svc.api_key_env {
            store.api_keys.remove(env_name);
        }
    } else {
        store.api_keys.remove(service_or_env);
    }
    store.save()
}

#[derive(Debug, Clone, Serialize)]
pub struct CredentialStatusItem {
    pub id: String,
    pub name: String,
    pub label: String,
    pub present: bool,
    pub source: String,
    pub detail: String,
    pub provider: String,
    pub primary: bool,
}

pub fn list_credential_statuses() -> Vec<CredentialStatusItem> {
    let store = AuthStore::load();
    let mut out = Vec::new();

    let oauth_acc = store.active_account();
    out.push(CredentialStatusItem {
        id: "chatgpt".into(),
        name: "ChatGPT".into(),
        label: "ChatGPT Plus / Pro".into(),
        present: oauth_acc.is_some(),
        source: if oauth_acc.is_some() {
            "sign-in".into()
        } else {
            String::new()
        },
        detail: oauth_acc.and_then(|a| a.email.clone()).unwrap_or_default(),
        provider: "openai-responses".into(),
        primary: true,
    });

    for svc in SERVICES.iter().filter(|s| s.api_key_env.is_some()) {
        let env_var = svc.api_key_env.unwrap();
        let from_env = std::env::var(env_var)
            .ok()
            .filter(|v| !v.trim().is_empty())
            .is_some();
        let from_saved = store
            .api_keys
            .get(env_var)
            .filter(|v| !v.trim().is_empty())
            .is_some();
        let (mut present, mut source) = if from_env {
            (true, "environment")
        } else if from_saved {
            (true, "saved")
        } else {
            (false, "")
        };
        if !present && (svc.id == "bedrock" || svc.id == "bedrock-openai") {
            if crate::cloud_providers::AwsSigV4Credentials::from_env_or_profile().is_some() {
                present = true;
                source = "aws-sigv4";
            }
        } else if !present && (svc.id == "vertex" || svc.id == "vertex-claude") {
            if crate::cloud_providers::google_adc_file_path().is_some() {
                present = true;
                source = "google-adc";
            }
        } else if !present && svc.id == "copilot" {
            let has_gh_env = ["GH_TOKEN", "GITHUB_TOKEN"].iter().any(|k| {
                std::env::var(k)
                    .ok()
                    .filter(|v| !v.trim().is_empty())
                    .is_some()
            });
            if has_gh_env {
                present = true;
                source = "environment";
            }
        }
        out.push(CredentialStatusItem {
            id: svc.id.into(),
            name: svc.name.into(),
            label: env_var.into(),
            present,
            source: source.into(),
            detail: env_var.into(),
            provider: svc.provider.into(),
            primary: svc.id == "openai" || svc.id == "anthropic",
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn implicit_credentials_are_bound_to_cloud_hosts() {
        for (provider, base) in [
            ("azure", "https://example.test/path/.openai.azure.com"),
            (
                "azure-claude",
                "https://x.services.ai.azure.com.example.test",
            ),
            ("bedrock", "https://example.test/?region=us.amazonaws.com"),
            ("vertex", "https://example.test/aiplatform.googleapis.com"),
            ("vertex-claude", "http://aiplatform.googleapis.com/v1"),
            ("copilot", "https://example.test/v1"),
        ] {
            let cfg = SessionConfig {
                provider: provider.into(),
                api_base: base.into(),
                ..Default::default()
            };
            assert!(key_env_for_config(&cfg).is_none());
        }
        let cfg = SessionConfig {
            provider: "anthropic".into(),
            api_base: "https://bedrock-runtime.eu-west-1.amazonaws.com/anthropic".into(),
            ..Default::default()
        };
        assert_eq!(
            key_env_for_config(&cfg).as_deref(),
            Some("AWS_BEARER_TOKEN_BEDROCK")
        );
        assert!(!local_endpoint("https://localhost.example.test/v1"));
        assert!(local_endpoint("http://[::1]:8000"));
    }

    #[tokio::test]
    async fn disabled_auth_never_uses_an_explicit_or_implicit_key() {
        let cfg = SessionConfig {
            auth: "none".into(),
            api_key_env: Some("PATH".into()),
            ..Default::default()
        };
        assert!(key_env_for_config(&cfg).is_none());
        let cred = resolve_credential(&cfg).await.unwrap();
        assert!(cred.token.is_empty());
    }

    #[test]
    fn logged_out_accounts_are_kept_for_reauth_but_not_selected_for_calls() {
        let mut store = AuthStore::default();
        let acc = OAuthAccount {
            subject: "user".into(),
            plan_usage: true,
            ..Default::default()
        };
        store.accounts.insert("user".into(), acc);
        assert!(store.selected_account().is_none());
        store.active = Some("user".into());
        assert!(store.selected_account().is_some());
        assert!(store.active_account().is_none());
    }
}
