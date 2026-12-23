use crate::config::{
    default_api_base_for_provider, find_service, freehand_home, write_atomic_0600, SessionConfig,
    SERVICES,
};
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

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

    pub fn load() -> Self {
        match fs::read_to_string(Self::path()) {
            Ok(raw) => serde_json::from_str(&raw).unwrap_or_default(),
            Err(_) => Self::default(),
        }
    }

    pub fn save(&self) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(self)?;
        write_atomic_0600(&Self::path(), &bytes)
    }

    pub fn active_account(&self) -> Option<&OAuthAccount> {
        if let Some(sub) = &self.active {
            if let Some(acc) = self.accounts.get(sub) {
                return Some(acc);
            }
        }
        self.accounts.values().next()
    }

    pub fn chatgpt_account_for(&self, cfg: &SessionConfig) -> Option<&OAuthAccount> {
        // Python can give a ChatGPT profile a generated key variable. Only auto mode
        // should interpret that variable as a request to use an API key instead.
        let use_sign_in = cfg.auth == "chatgpt" || (cfg.auth == "auto" && cfg.api_key_env.is_none());
        if !use_sign_in
            || cfg.provider != "openai-responses"
            || !cfg
                .api_base
                .trim_end_matches('/')
                .eq_ignore_ascii_case(default_api_base_for_provider("openai-responses"))
            || cfg.extra.get("gateway").is_some_and(|g| !g.is_null())
        {
            return None;
        }
        self.active_account().filter(|a| !a.access_token.is_empty())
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

/// Determines which env var holds the API key for `cfg`, respecting Freehand's host-isolation rule:
/// default provider env vars (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) are only sent to their official `api_base`.
pub fn key_env_for_config(cfg: &SessionConfig) -> Option<String> {
    if let Some(explicit) = &cfg.api_key_env {
        if !explicit.trim().is_empty() {
            return Some(explicit.trim().to_string());
        }
    }
    let base = cfg.api_base.trim_end_matches('/');
    for svc in SERVICES {
        if let Some(env_name) = svc.api_key_env {
            if svc.api_base.trim_end_matches('/').eq_ignore_ascii_case(base) {
                return Some(env_name.to_string());
            }
        }
    }
    let lower_base = base.to_lowercase();
    if cfg.provider == "bedrock"
        || cfg.provider == "bedrock-openai"
        || lower_base.contains(".amazonaws.com")
    {
        return Some("AWS_BEARER_TOKEN_BEDROCK".into());
    }
    if cfg.provider == "azure" || lower_base.contains(".openai.azure.com") {
        return Some("AZURE_OPENAI_API_KEY".into());
    }
    if cfg.provider == "azure-claude" || lower_base.contains(".services.ai.azure.com") {
        return Some("ANTHROPIC_FOUNDRY_API_KEY".into());
    }
    if cfg.provider == "vertex"
        || cfg.provider == "vertex-claude"
        || cfg.auth == "google"
        || lower_base.contains("aiplatform.googleapis.com")
    {
        return Some("GOOGLE_OAUTH_ACCESS_TOKEN".into());
    }
    if cfg.provider == "copilot" {
        return Some("COPILOT_GITHUB_TOKEN".into());
    }

    let official = default_api_base_for_provider(&cfg.provider).trim_end_matches('/');
    if base.eq_ignore_ascii_case(official) {
        return match cfg.provider.as_str() {
            "openai-responses" | "openai-chat" => Some("OPENAI_API_KEY".into()),
            "anthropic" => Some("ANTHROPIC_API_KEY".into()),
            "copilot" => Some("COPILOT_GITHUB_TOKEN".into()),
            _ => None,
        };
    }
    None
}

pub async fn resolve_credential(cfg: &SessionConfig) -> Result<ResolvedCredential> {
    let store = AuthStore::load();
    let lower_base = cfg.api_base.to_lowercase();

    if let Some(acc) = store.chatgpt_account_for(cfg) {
        let mut token = acc.access_token.clone();
        let now = chrono::Utc::now().timestamp() as f64;
        if acc.expires_at > 0.0 && (acc.expires_at - now) < 300.0 {
            if let Ok(refreshed) = crate::oauth::refresh_chatgpt_oauth_account(acc).await {
                token = refreshed;
            }
        }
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
            "ChatGPT sign-in requires the official OpenAI Responses endpoint and an active `freehand login`."
        ));
    }

    // 1b. GitHub Copilot (`provider = "copilot"`)
    if cfg.provider == "copilot" {
        if let Ok((tok, label)) = crate::cloud_providers::resolve_copilot_raw_token(&store).await {
            return Ok(ResolvedCredential {
                token: tok,
                source: CredentialSource::CloudAuth { label },
                is_chatgpt_plan: false,
            });
        }
        if lower_base.contains("://localhost") || lower_base.contains("://127.0.0.1") {
            return Ok(ResolvedCredential {
                token: String::new(),
                source: CredentialSource::LocalUnauthenticated,
                is_chatgpt_plan: false,
            });
        }
    }

    // 1c. Google Vertex AI (`vertex` / `vertex-claude` / `auth == "google"` / `aiplatform.googleapis.com`)
    if cfg.provider == "vertex"
        || cfg.provider == "vertex-claude"
        || cfg.auth == "google"
        || lower_base.contains("aiplatform.googleapis.com")
    {
        if let Ok((tok, label)) = crate::cloud_providers::resolve_google_vertex_token(&store).await
        {
            return Ok(ResolvedCredential {
                token: tok,
                source: CredentialSource::CloudAuth { label },
                is_chatgpt_plan: false,
            });
        }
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
    if cfg.provider == "bedrock"
        || cfg.provider == "bedrock-openai"
        || lower_base.contains(".amazonaws.com")
    {
        if let Some(sigv4) = crate::cloud_providers::AwsSigV4Credentials::from_env_or_profile() {
            return Ok(ResolvedCredential {
                // Empty bearer token signals `call_bedrock_*` to sign the request with AWS SigV4
                token: String::new(),
                source: CredentialSource::CloudAuth {
                    label: format!("AWS SigV4 ({})", sigv4.access_key_id),
                },
                is_chatgpt_plan: false,
            });
        }
    }

    // 2c. Azure Foundry secondary `AZURE_API_KEY` env check
    if cfg.provider == "azure-claude" || lower_base.contains(".services.ai.azure.com") {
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
    if lower_base.contains("://localhost")
        || lower_base.contains("://127.0.0.1")
        || lower_base.starts_with("ws://127.0.0.1")
        || lower_base.starts_with("ws://localhost")
    {
        return Ok(ResolvedCredential {
            token: String::new(),
            source: CredentialSource::LocalUnauthenticated,
            is_chatgpt_plan: false,
        });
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
    let mut store = AuthStore::load();
    store.api_keys.insert(env_name.clone(), key.trim().to_string());
    store.save()?;
    Ok(env_name)
}

pub fn remove_service_credential(service_or_env: &str) -> Result<()> {
    let mut store = AuthStore::load();
    if service_or_env.eq_ignore_ascii_case("chatgpt") {
        if let Some(act) = store.active.take() {
            store.accounts.remove(&act);
        } else {
            store.accounts.clear();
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
        detail: oauth_acc
            .and_then(|a| a.email.clone())
            .unwrap_or_default(),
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
            let has_gh_env = ["GH_TOKEN", "GITHUB_TOKEN"]
                .iter()
                .any(|k| std::env::var(k).ok().filter(|v| !v.trim().is_empty()).is_some());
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
