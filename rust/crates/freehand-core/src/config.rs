use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub const EMBEDDED_MODEL_METADATA: &str =
    include_str!("../../../../src/freehand/model-metadata.json");
pub const EMBEDDED_MODEL_ICONS: &str = include_str!("../../../../src/freehand/model-icons.json");
pub const DEFAULT_EFFORTS: &[&str] = &["low", "medium", "high", "xhigh", "max"];
pub const CONNECTION_CONFIG_KEYS: &[&str] = &[
    "provider",
    "model",
    "api_base",
    "api_key_env",
    "auth",
    "reasoning_effort",
    "context_window",
    "max_output_tokens",
    "pricing_per_token",
    "compaction",
    "gateway",
    "model_defaults",
    "model_options",
    "service_tier",
    "request_extra",
];

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TokenPricing {
    pub input: f64,
    #[serde(default)]
    pub cached_input: f64,
    #[serde(default)]
    pub cache_write: f64,
    pub output: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct UserConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_base: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub web_theme: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub show_thinking: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub notify: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress_updates: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_question: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_connection: Option<String>,
    #[serde(default)]
    pub connections: BTreeMap<String, Value>,
    #[serde(default)]
    pub projects: BTreeMap<String, Value>,
    #[serde(default)]
    pub mcp_servers: BTreeMap<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instruction_fallbacks: Option<Vec<String>>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionConfig {
    #[serde(default = "default_provider", deserialize_with = "de_provider")]
    pub provider: String,
    #[serde(default = "default_model", deserialize_with = "de_model")]
    pub model: String,
    #[serde(default = "default_api_base", deserialize_with = "de_api_base")]
    pub api_base: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    #[serde(default = "default_auth", deserialize_with = "de_auth")]
    pub auth: String,
    #[serde(default = "default_workdir", deserialize_with = "de_workdir")]
    pub workdir: String,
    #[serde(default = "default_effort", deserialize_with = "de_effort")]
    pub reasoning_effort: String,
    #[serde(default = "default_bash_timeout", deserialize_with = "de_bash_timeout")]
    pub bash_timeout_s: u64,
    #[serde(
        default = "default_tool_output_max",
        deserialize_with = "de_tool_output_max"
    )]
    pub tool_output_max_chars: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u64>,
    #[serde(default = "default_true", deserialize_with = "de_bool_true")]
    pub status_line: bool,
    #[serde(default, deserialize_with = "de_bool_false")]
    pub progress_updates: bool,
    #[serde(default, deserialize_with = "de_bool_false")]
    pub interactive: bool,
    #[serde(default, deserialize_with = "de_bool_false")]
    pub web: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compaction: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pricing_per_token: Option<TokenPricing>,
    #[serde(default = "default_max_turns", deserialize_with = "de_max_turns")]
    pub max_turns: u64,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

fn default_provider() -> String {
    "openai-responses".to_string()
}
fn default_model() -> String {
    "gpt-6.1-sol".to_string()
}
fn default_api_base() -> String {
    "https://api.openai.com/v1".to_string()
}
fn default_auth() -> String {
    "auto".to_string()
}
fn default_workdir() -> String {
    std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .to_string_lossy()
        .to_string()
}
fn default_effort() -> String {
    "high".to_string()
}
fn default_bash_timeout() -> u64 {
    120
}
fn default_tool_output_max() -> usize {
    40_000
}
fn default_true() -> bool {
    true
}
fn default_max_turns() -> u64 {
    500
}

fn de_provider<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<String, D::Error> {
    Ok(Option::<String>::deserialize(d)?
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(default_provider))
}
fn de_model<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<String, D::Error> {
    Ok(Option::<String>::deserialize(d)?
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(default_model))
}
fn de_api_base<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<String, D::Error> {
    Ok(Option::<String>::deserialize(d)?
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(default_api_base))
}
fn de_auth<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<String, D::Error> {
    Ok(Option::<String>::deserialize(d)?
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(default_auth))
}
fn de_workdir<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<String, D::Error> {
    Ok(Option::<String>::deserialize(d)?
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(default_workdir))
}
fn de_effort<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<String, D::Error> {
    Ok(Option::<String>::deserialize(d)?
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(default_effort))
}
fn de_bash_timeout<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<u64, D::Error> {
    Ok(Option::<u64>::deserialize(d)?.unwrap_or_else(default_bash_timeout))
}
fn de_tool_output_max<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<usize, D::Error> {
    Ok(Option::<usize>::deserialize(d)?.unwrap_or_else(default_tool_output_max))
}
fn de_bool_true<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<bool, D::Error> {
    Ok(Option::<bool>::deserialize(d)?.unwrap_or(true))
}
fn de_bool_false<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<bool, D::Error> {
    Ok(Option::<bool>::deserialize(d)?.unwrap_or(false))
}
fn de_max_turns<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<u64, D::Error> {
    Ok(Option::<u64>::deserialize(d)?.unwrap_or_else(default_max_turns))
}

impl Default for SessionConfig {
    fn default() -> Self {
        let cwd = std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .to_string_lossy()
            .to_string();
        Self {
            provider: "openai-responses".to_string(),
            model: "gpt-6.1-sol".to_string(),
            api_base: "https://api.openai.com/v1".to_string(),
            api_key_env: None,
            auth: "auto".to_string(),
            workdir: cwd,
            reasoning_effort: "high".to_string(),
            bash_timeout_s: 120,
            tool_output_max_chars: 40_000,
            context_window: Some(272_000),
            max_output_tokens: None,
            status_line: true,
            progress_updates: false,
            interactive: false,
            web: false,
            compaction: None,
            pricing_per_token: None,
            max_turns: 500,
            extra: Map::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ServicePreset {
    pub id: &'static str,
    pub name: &'static str,
    pub provider: &'static str,
    pub api_base: &'static str,
    pub api_key_env: Option<&'static str>,
    pub default_model: &'static str,
}

pub const SERVICES: &[ServicePreset] = &[
    ServicePreset {
        id: "chatgpt",
        name: "ChatGPT plan",
        provider: "openai-responses",
        api_base: "https://api.openai.com/v1",
        api_key_env: None,
        default_model: "gpt-6.1-sol",
    },
    ServicePreset {
        id: "openai",
        name: "OpenAI API",
        provider: "openai-responses",
        api_base: "https://api.openai.com/v1",
        api_key_env: Some("OPENAI_API_KEY"),
        default_model: "gpt-6.1-sol",
    },
    ServicePreset {
        id: "anthropic",
        name: "Anthropic API",
        provider: "anthropic",
        api_base: "https://api.anthropic.com",
        api_key_env: Some("ANTHROPIC_API_KEY"),
        default_model: "claude-opus-5-5",
    },
    ServicePreset {
        id: "openrouter",
        name: "OpenRouter",
        provider: "openai-chat",
        api_base: "https://openrouter.ai/api/v1",
        api_key_env: Some("OPENROUTER_API_KEY"),
        default_model: "anthropic/claude-opus-4.5",
    },
    ServicePreset {
        id: "gemini",
        name: "Google Gemini API",
        provider: "openai-chat",
        api_base: "https://generativelanguage.googleapis.com/v1beta/openai",
        api_key_env: Some("GEMINI_API_KEY"),
        default_model: "gemini-2.5-pro",
    },
    ServicePreset {
        id: "deepseek",
        name: "DeepSeek",
        provider: "openai-chat",
        api_base: "https://api.deepseek.com/v1",
        api_key_env: Some("DEEPSEEK_API_KEY"),
        default_model: "deepseek-reasoner",
    },
    ServicePreset {
        id: "xai",
        name: "xAI Grok",
        provider: "openai-chat",
        api_base: "https://api.x.ai/v1",
        api_key_env: Some("XAI_API_KEY"),
        default_model: "grok-4",
    },
    ServicePreset {
        id: "groq",
        name: "Groq",
        provider: "openai-chat",
        api_base: "https://api.groq.com/openai/v1",
        api_key_env: Some("GROQ_API_KEY"),
        default_model: "llama-3.3-70b-versatile",
    },
    ServicePreset {
        id: "mistral",
        name: "Mistral",
        provider: "openai-chat",
        api_base: "https://api.mistral.ai/v1",
        api_key_env: Some("MISTRAL_API_KEY"),
        default_model: "codestral-latest",
    },
    ServicePreset {
        id: "copilot",
        name: "GitHub Copilot",
        provider: "copilot",
        api_base: "https://api.githubcopilot.com",
        api_key_env: Some("COPILOT_GITHUB_TOKEN"),
        default_model: "gpt-4.1",
    },
    ServicePreset {
        id: "bedrock",
        name: "Amazon Bedrock",
        provider: "bedrock",
        api_base: "https://bedrock-runtime.us-east-1.amazonaws.com/anthropic",
        api_key_env: Some("AWS_BEARER_TOKEN_BEDROCK"),
        default_model: "global.anthropic.claude-opus-5-5",
    },
    ServicePreset {
        id: "bedrock-openai",
        name: "Bedrock (OpenAI API)",
        provider: "bedrock-openai",
        api_base: "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1",
        api_key_env: Some("AWS_BEARER_TOKEN_BEDROCK"),
        default_model: "openai.gpt-oss-120b-1:0",
    },
    ServicePreset {
        id: "azure",
        name: "Azure OpenAI",
        provider: "azure",
        api_base: "https://resource.openai.azure.com/openai/v1",
        api_key_env: Some("AZURE_OPENAI_API_KEY"),
        default_model: "gpt-6.1-sol",
    },
    ServicePreset {
        id: "azure-claude",
        name: "Azure Foundry Claude",
        provider: "azure-claude",
        api_base: "https://resource.services.ai.azure.com/anthropic",
        api_key_env: Some("ANTHROPIC_FOUNDRY_API_KEY"),
        default_model: "claude-opus-5-5",
    },
    ServicePreset {
        id: "vertex",
        name: "Google Vertex AI",
        provider: "vertex",
        api_base: "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/endpoints/openapi",
        api_key_env: Some("GOOGLE_OAUTH_ACCESS_TOKEN"),
        default_model: "google/gemini-4-neon",
    },
    ServicePreset {
        id: "vertex-claude",
        name: "Vertex AI Claude",
        provider: "vertex-claude",
        api_base: "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global",
        api_key_env: Some("GOOGLE_OAUTH_ACCESS_TOKEN"),
        default_model: "claude-opus-5-5",
    },
];

pub fn find_service(id: &str) -> Option<&'static ServicePreset> {
    SERVICES.iter().find(|s| s.id.eq_ignore_ascii_case(id))
}

pub fn default_model_for_provider(provider: &str) -> &'static str {
    match provider {
        "anthropic" | "azure-claude" | "vertex-claude" => "claude-opus-5-5",
        "bedrock" => "global.anthropic.claude-opus-5-5",
        "bedrock-openai" => "openai.gpt-oss-120b-1:0",
        "openai-responses" | "azure" => "gpt-6.1-sol",
        "vertex" => "google/gemini-4-neon",
        "copilot" => "auto",
        _ => "gpt-4.1",
    }
}

pub fn default_api_base_for_provider(provider: &str) -> &'static str {
    match provider {
        "anthropic" => "https://api.anthropic.com",
        "openai-responses" => "https://api.openai.com/v1",
        "copilot" => "https://api.githubcopilot.com",
        "bedrock" => "https://bedrock-runtime.us-east-1.amazonaws.com/anthropic",
        "bedrock-openai" => "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1",
        "azure" => "https://resource.openai.azure.com/openai/v1",
        "azure-claude" => "https://resource.services.ai.azure.com/anthropic",
        "vertex" => "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/endpoints/openapi",
        "vertex-claude" => "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global",
        _ => "https://api.openai.com/v1",
    }
}

pub fn freehand_home() -> PathBuf {
    if let Ok(custom) = std::env::var("FREEHAND_HOME") {
        if !custom.trim().is_empty() {
            let p = PathBuf::from(custom);
            let _ = ensure_dir_0700(&p);
            return p;
        }
    }
    let base = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
    let p = base.join(".freehand");
    let _ = ensure_dir_0700(&p);
    p
}

pub fn ensure_dir_0700(path: &Path) -> Result<()> {
    if !path.exists() {
        fs::create_dir_all(path)
            .with_context(|| format!("failed to create directory {}", path.display()))?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

pub fn write_atomic_0600(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        ensure_dir_0700(parent)?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    fs::write(&tmp, bytes).with_context(|| format!("failed writing {}", tmp.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
    }
    fs::rename(&tmp, path).with_context(|| format!("failed renaming to {}", path.display()))?;
    Ok(())
}

impl UserConfig {
    pub fn path() -> PathBuf {
        freehand_home().join("config.json")
    }

    pub fn load() -> Self {
        let p = Self::path();
        match fs::read_to_string(&p) {
            Ok(raw) => serde_json::from_str(&raw).unwrap_or_default(),
            Err(_) => Self::default(),
        }
    }

    pub fn save(&self) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(self)?;
        write_atomic_0600(&Self::path(), &bytes)
    }

    pub fn project_value_is_trusted(v: &Value) -> Option<bool> {
        match v {
            Value::Bool(b) => Some(*b),
            Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                "trusted" | "true" | "1" | "yes" => Some(true),
                "untrusted" | "false" | "0" | "no" => Some(false),
                _ => None,
            },
            _ => None,
        }
    }

    pub fn is_project_trusted(&self, cwd: &Path) -> Option<bool> {
        let canon = fs::canonicalize(cwd).unwrap_or_else(|_| cwd.to_path_buf());
        let key = canon.to_string_lossy().to_string();
        if let Some(v) = self.projects.get(&key) {
            if let Some(b) = Self::project_value_is_trusted(v) {
                return Some(b);
            }
        }
        if let Some(root) = find_git_root(&canon) {
            let rkey = root.to_string_lossy().to_string();
            if let Some(v) = self.projects.get(&rkey) {
                if let Some(b) = Self::project_value_is_trusted(v) {
                    return Some(b);
                }
            }
        }
        None
    }

    pub fn set_project_trust(&mut self, cwd: &Path, trusted: bool) -> Result<()> {
        let canon = fs::canonicalize(cwd).unwrap_or_else(|_| cwd.to_path_buf());
        let target = find_git_root(&canon).unwrap_or(canon);
        let label = if trusted { "trusted" } else { "untrusted" };
        self.projects.insert(
            target.to_string_lossy().to_string(),
            Value::String(label.to_string()),
        );
        self.save()
    }

    /// Merges the active connection profile (`connections[active_connection].config`) with
    /// top-level `UserConfig` fields without clobbering profile fields when top-level fields are omitted.
    pub fn effective_connection_config(&self) -> (String, Map<String, Value>) {
        let active_cid = self
            .active_connection
            .as_ref()
            .filter(|cid| self.connections.contains_key(*cid))
            .cloned()
            .unwrap_or_else(|| "current".to_string());

        let mut merged = self
            .connections
            .get(&active_cid)
            .and_then(|p| p.get("config"))
            .and_then(|c| c.as_object())
            .cloned()
            .unwrap_or_default();

        if let Some(ref p) = self.provider {
            if !p.trim().is_empty() {
                merged.insert("provider".into(), Value::String(p.clone()));
            }
        }
        if let Some(ref m) = self.model {
            if !m.trim().is_empty() {
                merged.insert("model".into(), Value::String(m.clone()));
            }
        }
        if let Some(ref b) = self.api_base {
            if !b.trim().is_empty() {
                merged.insert("api_base".into(), Value::String(b.clone()));
            }
        }
        if let Some(ref e) = self.api_key_env {
            if !e.trim().is_empty() {
                merged.insert("api_key_env".into(), Value::String(e.clone()));
            }
        }
        if let Some(ref eff) = self.reasoning_effort {
            if !eff.trim().is_empty() {
                merged.insert("reasoning_effort".into(), Value::String(eff.clone()));
            }
        }
        for &k in CONNECTION_CONFIG_KEYS {
            if !merged.contains_key(k) {
                if let Some(v) = self.extra.get(k) {
                    if !v.is_null() {
                        merged.insert(k.to_string(), v.clone());
                    }
                }
            }
        }
        if !merged
            .get("provider")
            .and_then(|v| v.as_str())
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false)
        {
            merged.insert("provider".into(), Value::String("openai-responses".into()));
        }

        (active_cid, merged)
    }
}

pub fn find_git_root(start: &Path) -> Option<PathBuf> {
    let mut cur = fs::canonicalize(start).ok()?;
    loop {
        if cur.join(".git").exists() {
            return Some(cur);
        }
        if !cur.pop() {
            return None;
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelMetadata {
    pub context_window: Option<u64>,
    pub max_output_tokens: Option<u64>,
    pub efforts: Vec<String>,
}

static PARSED_METADATA: OnceLock<Value> = OnceLock::new();
static PARSED_ICONS: OnceLock<Value> = OnceLock::new();

pub fn metadata_json() -> &'static Value {
    PARSED_METADATA.get_or_init(|| {
        serde_json::from_str(EMBEDDED_MODEL_METADATA).unwrap_or_else(|_| serde_json::json!({}))
    })
}

pub fn icons_json() -> &'static Value {
    PARSED_ICONS.get_or_init(|| {
        serde_json::from_str(EMBEDDED_MODEL_ICONS).unwrap_or_else(|_| serde_json::json!({}))
    })
}

pub fn lookup_model_metadata(model: &str) -> ModelMetadata {
    let root = metadata_json();
    let clean = model.split('/').next_back().unwrap_or(model);

    // Prefer synced ~/.freehand/models.json overrides if present
    let synced_cache: Option<Value> = fs::read_to_string(freehand_home().join("models.json"))
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok());
    let synced_entry = synced_cache
        .as_ref()
        .and_then(|c| c.get("models"))
        .and_then(|m| m.get(model).or_else(|| m.get(clean)));

    let entry = root
        .get("models")
        .and_then(|m| m.get(model).or_else(|| m.get(clean)));

    let context_window = synced_entry
        .and_then(|e| e.get("context_window"))
        .and_then(|v| v.as_u64())
        .or_else(|| {
            entry
                .and_then(|e| e.get("context_window"))
                .and_then(|v| v.as_u64())
        });
    let max_output_tokens = synced_entry
        .and_then(|e| e.get("max_output_tokens"))
        .and_then(|v| v.as_u64())
        .or_else(|| {
            entry
                .and_then(|e| e.get("max_output_tokens"))
                .and_then(|v| v.as_u64())
        });

    let mut efforts = Vec::new();
    let mut found_efforts = false;
    for eff_source in [
        synced_cache.as_ref().and_then(|c| c.get("efforts")),
        root.get("efforts"),
    ]
    .into_iter()
    .flatten()
    {
        if let Some(eff_map) = eff_source.as_object() {
            for (_svc, models) in eff_map {
                if let Some(s) = models
                    .get(model)
                    .or_else(|| models.get(clean))
                    .and_then(|v| v.as_str())
                {
                    found_efforts = true;
                    efforts = s.split_whitespace().map(|x| x.to_string()).collect();
                    break;
                }
            }
        }
        if found_efforts {
            break;
        }
    }
    if !found_efforts {
        efforts = DEFAULT_EFFORTS.iter().map(|s| (*s).to_string()).collect();
    }

    ModelMetadata {
        context_window,
        max_output_tokens,
        efforts,
    }
}

pub fn lookup_model_icon_slug(model: &str) -> Option<String> {
    let root = icons_json();
    let lower = model.to_lowercase();
    if let Some(rules) = root.get("rules").and_then(|r| r.as_array()) {
        for rule in rules {
            if let (Some(pat), Some(icon)) = (
                rule.get("match")
                    .or_else(|| rule.get("prefix"))
                    .and_then(|v| v.as_str()),
                rule.get("icon")
                    .or_else(|| rule.get("slug"))
                    .and_then(|v| v.as_str()),
            ) {
                if lower.contains(&pat.to_lowercase()) {
                    return Some(icon.to_string());
                }
            }
        }
    }
    if lower.contains("claude") || lower.contains("anthropic") {
        Some("anthropic".into())
    } else if lower.contains("gpt")
        || lower.starts_with("o1")
        || lower.starts_with("o3")
        || lower.starts_with("o4")
    {
        Some("openai".into())
    } else if lower.contains("gemini") {
        Some("gemini".into())
    } else if lower.contains("deepseek") {
        Some("deepseek".into())
    } else {
        None
    }
}

pub fn lookup_model_svg(slug: &str) -> Option<String> {
    let root = icons_json();
    root.get("svgs")
        .or_else(|| root.get("icons"))
        .and_then(|m| m.get(slug))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
}

/// Returns per-token USD rates for well-known frontier models, or user overrides.
pub fn lookup_pricing(cfg: &SessionConfig, input_tokens: u64) -> Option<TokenPricing> {
    if let Some(custom) = &cfg.pricing_per_token {
        return Some(custom.clone());
    }
    let m = cfg
        .model
        .split('/')
        .next_back()
        .unwrap_or(&cfg.model)
        .to_lowercase();
    let per_million = |inp: f64, cached: f64, write: f64, out: f64| TokenPricing {
        input: inp / 1_000_000.0,
        cached_input: cached / 1_000_000.0,
        cache_write: write / 1_000_000.0,
        output: out / 1_000_000.0,
    };

    if m.starts_with("gpt-6") || m.starts_with("gpt-5") {
        if input_tokens > 272_000 {
            Some(per_million(2.50, 0.25, 0.0, 15.0))
        } else {
            Some(per_million(1.25, 0.125, 0.0, 10.0))
        }
    } else if m.starts_with("gpt-4.1-mini") || m.starts_with("gpt-4o-mini") {
        Some(per_million(0.40, 0.10, 0.0, 1.60))
    } else if m.starts_with("gpt-4.1") || m.starts_with("gpt-4o") || m.starts_with("o3") {
        Some(per_million(2.00, 0.50, 0.0, 8.00))
    } else if m.starts_with("o4-mini") {
        Some(per_million(1.10, 0.275, 0.0, 4.40))
    } else if m.contains("claude-opus-5")
        || m.contains("claude-opus-4-5")
        || m.contains("claude-opus-4.5")
    {
        Some(per_million(5.00, 0.50, 6.25, 25.0))
    } else if m.contains("claude-opus") {
        Some(per_million(15.0, 1.50, 18.75, 75.0))
    } else if m.contains("claude-sonnet")
        || m.contains("claude-3-7")
        || m.contains("claude-3-5-sonnet")
    {
        Some(per_million(3.00, 0.30, 3.75, 15.0))
    } else if m.contains("claude-haiku") {
        Some(per_million(0.80, 0.08, 1.00, 4.00))
    } else if m.contains("gemini-2.5-pro") || m.contains("gemini-3") || m.contains("gemini-4") {
        Some(per_million(1.25, 0.31, 0.0, 10.0))
    } else if m.contains("deepseek") {
        Some(per_million(0.55, 0.14, 0.0, 2.19))
    } else {
        // Check ~/.freehand/models.json if synced
        let models_file = freehand_home().join("models.json");
        if let Ok(raw) = fs::read_to_string(models_file) {
            if let Ok(v) = serde_json::from_str::<Value>(&raw) {
                if let Some(p) = v
                    .get("models")
                    .and_then(|mm| mm.get(&cfg.model).or_else(|| mm.get(&m)))
                    .and_then(|entry| entry.get("pricing"))
                {
                    if let Ok(tp) = serde_json::from_value::<TokenPricing>(p.clone()) {
                        return Some(tp);
                    }
                }
            }
        }
        None
    }
}
