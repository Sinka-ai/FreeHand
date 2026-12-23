mod acp;
mod daemon;
mod headless;
mod tui;
mod usercommands;

use crate::acp::{load_session_acp_mcp_binding, AcpSessionOverrides};
use anyhow::{anyhow, bail, Context, Result};
use chrono::{Local, TimeZone};
use clap::{Parser, Subcommand};
use freehand_core::agent::{fmt_commas, Agent, AgentEvent, UserTurnInput};
use freehand_core::auth::{
    list_credential_statuses, remove_service_credential, resolve_credential, save_service_api_key,
    AuthStore,
};
use freehand_core::calltrace::{inspect_trace, trace_dir_for_path, verify_trace};
use freehand_core::cloud_providers::{resolve_copilot_raw_token, resolve_google_vertex_token};
use freehand_core::config::{
    default_api_base_for_provider, default_model_for_provider, find_service, freehand_home,
    lookup_model_metadata, metadata_json, UserConfig, SERVICES,
};
use freehand_core::export::{export_session_html, export_session_markdown};
use freehand_core::mcp::{
    add_mcp_server, call_mcp_tool, call_mcp_tool_with_config, list_mcp_servers, list_mcp_tools,
    list_mcp_tools_with_config, remove_mcp_server, McpServerConfig, DEFAULT_MCP_TIMEOUT_S,
};
use freehand_core::oauth::{
    host_id_path, logout_chatgpt_oauth, start_chatgpt_oauth_flow, ChatGptOAuthOptions,
    DEFAULT_OAUTH_PORT,
};
use freehand_core::prompt::discover_skills;
use freehand_core::session::{
    list_all_sessions, trash_session, CreateSessionOpts, SessionHandle, TokenTotals,
};
use freehand_core::stats_gc::{
    collect_usage_stats, format_bytes_human, run_garbage_collection, sync_models_catalog,
};
use freehand_core::VERSION;
use freehand_web::{start_web_server, WebServerOptions};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

fn format_token_usage(usage: TokenTotals) -> String {
    format!(
        "in {} · out {} · cached {} · {} tokens",
        fmt_commas(usage.input_tokens),
        fmt_commas(usage.output_tokens),
        fmt_commas(usage.cached_tokens),
        fmt_commas(usage.total()),
    )
}

#[derive(Parser, Debug)]
#[command(
    name = "freehand",
    version = VERSION,
    group = clap::ArgGroup::new("source_session").args(["resume", "continue_last"]),
    about = "Freehand (Rust): An agent harness that leaves the decisions to the model."
)]
struct Cli {
    /// Run headlessly: activity on stderr, final summary on stdout (`-p -` reads stdin)
    #[arg(short = 'p', long = "print", conflicts_with = "first_message")]
    print_task: Option<String>,

    /// With `-p`, emit NDJSON structured events on stdout
    #[arg(long, requires = "print_task")]
    json: bool,

    /// Continue most recent session in current working directory
    #[arg(short = 'c', long = "continue")]
    continue_last: bool,

    /// Resume a specific session by ID or prefix (omit ID to open picker in TUI)
    #[arg(long, num_args = 0..=1, default_missing_value = "")]
    resume: Option<String>,

    /// Fork/branch a resumed session into a new copy
    #[arg(
        long = "fork",
        visible_alias = "fork-session",
        requires = "source_session"
    )]
    fork: bool,

    /// Override model for this session
    #[arg(long)]
    model: Option<String>,

    /// Override reasoning effort (`none`, `low`, `medium`, `high`, `xhigh`, `max`)
    #[arg(long)]
    effort: Option<String>,

    /// Override provider (`openai-responses`, `openai-chat`, `anthropic`, `copilot`, `bedrock`, `bedrock-openai`, `azure`, `azure-claude`, `vertex`, `vertex-claude`)
    #[arg(long)]
    provider: Option<String>,

    /// Override API base URL
    #[arg(long = "api-base")]
    api_base: Option<String>,

    /// Environment variable name holding the API key
    #[arg(long = "api-key-env")]
    api_key_env: Option<String>,

    #[command(subcommand)]
    command: Option<Commands>,

    /// Optional initial message for interactive session
    first_message: Option<String>,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Sign in with ChatGPT OAuth (default), Copilot, Vertex AI, or save an API key for a service
    Login {
        /// Service (`chatgpt`, `copilot`, `openai`, `anthropic`, `openrouter`, `gemini`, `deepseek`, `xai`, `groq`, `mistral`, `bedrock`, `bedrock-openai`, `azure`, `azure-claude`, `vertex`, `vertex-claude`)
        #[arg(default_value = "chatgpt")]
        service: String,
        /// Provide API key non-interactively
        #[arg(long)]
        key: Option<String>,
        /// Custom env var name to store the API key under
        #[arg(long = "key-env")]
        key_env: Option<String>,
        /// Cloud region (e.g. `us-east-1` for Bedrock, or `global` / `us-central1` for Vertex)
        #[arg(long)]
        region: Option<String>,
        /// Azure resource name (`azure`, `azure-claude`)
        #[arg(long)]
        resource: Option<String>,
        /// Azure deployment / model name
        #[arg(long)]
        deployment: Option<String>,
        /// Google Cloud project ID (`vertex`, `vertex-claude`)
        #[arg(long)]
        project: Option<String>,
        /// Make this service the default provider for new sessions
        #[arg(long = "default")]
        make_default: bool,
        /// Local loopback callback port for ChatGPT OAuth
        #[arg(long, default_value_t = DEFAULT_OAUTH_PORT)]
        port: u16,
        /// Print the authorization URL instead of launching a browser
        #[arg(long = "no-browser")]
        no_browser: bool,
        /// Register an additional ChatGPT account instead of re-authenticating active account
        #[arg(long = "new-account")]
        new_account: bool,
        /// Acknowledge local file storage for Copilot token when saving directly
        #[arg(long = "allow-plaintext")]
        allow_plaintext: bool,
    },
    /// Revoke ChatGPT OAuth sign-in or remove a stored API key
    Logout {
        #[arg(default_value = "chatgpt")]
        service: String,
        /// Remove the API key saved under this environment variable name
        #[arg(long = "key-env")]
        key_env: Option<String>,
    },
    /// Display configured credentials, active provider, and default model
    Status,
    /// List curated/synced models for a provider, or sync `models.json` from catalog
    Models {
        #[arg(long)]
        provider: Option<String>,
        /// Refresh `~/.freehand/models.json` capabilities & pricing from the model catalog
        #[arg(long)]
        sync: bool,
        /// Override catalog JSON URL for `--sync` (default `https://models.dev/api.json`)
        #[arg(long = "catalog-url")]
        catalog_url: Option<String>,
    },
    /// List, export, or remove local sessions (`list`, `export`, `rm`)
    Sessions {
        /// Action: `list`, `export`, or `rm`
        #[arg(default_value = "list")]
        action: String,
        /// Session ID or unique prefix (for `export` or `rm`)
        id: Option<String>,
        /// List sessions across all directories instead of current directory only
        #[arg(long)]
        all: bool,
        /// Maximum number of sessions to list
        #[arg(long, default_value_t = 30)]
        limit: usize,
        /// Write exported session to file instead of stdout (`.html` selects HTML export)
        #[arg(short = 'o', long = "output")]
        output: Option<PathBuf>,
        /// Export as standalone self-contained HTML5 instead of Markdown
        #[arg(long)]
        html: bool,
        /// Do not prompt before moving session to trash
        #[arg(short = 'y', long = "yes")]
        yes: bool,
    },
    /// Inspect or verify a session's lossless content-addressed model call trace
    Trace {
        /// Session ID or prefix (defaults to latest session in current working directory)
        id: Option<String>,
        /// Reconstruct and print exact request #N JSON body
        #[arg(long)]
        request: Option<usize>,
        /// Verify every recorded request rebuilds byte-for-byte to its wire SHA-256 hash
        #[arg(long)]
        verify: bool,
        /// Write reconstructed `--request N` JSON to file instead of stdout
        #[arg(short = 'o', long = "output")]
        output: Option<PathBuf>,
    },
    /// List discovered global and project `SKILL.md` skills
    Skills,
    /// Manage configured MCP servers and invoke MCP tools (`list`, `add`, `remove`, `tools`, `call`)
    Mcp {
        #[command(subcommand)]
        action: Option<McpSubcommand>,
    },
    /// Run Agent Client Protocol (ACP v1) server over stdio (`stdin`/`stdout`)
    Acp {
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        effort: Option<String>,
        #[arg(long)]
        provider: Option<String>,
        #[arg(long = "api-base")]
        api_base: Option<String>,
        #[arg(long = "api-key-env")]
        api_key_env: Option<String>,
    },
    /// Launch the local Web UI server (`127.0.0.1`) or reuse/start background daemon
    Web {
        /// Port to bind on 127.0.0.1 (0 picks an ephemeral free port)
        #[arg(long, default_value_t = 0)]
        port: u16,
        /// Do not open the system browser automatically
        #[arg(long = "no-open")]
        no_open: bool,
        /// Reuse or spawn a detached background web daemon (`~/.freehand/web.json`)
        #[arg(long)]
        background: bool,
        /// Print startup connection info as JSON
        #[arg(long)]
        json: bool,
        /// Internal flag: run as the detached idle-monitored background web daemon
        #[arg(long, hide = true)]
        daemon: bool,
    },
    /// Display cross-tool token usage & estimated API cost over recent days
    Stats {
        /// Lookback window in days
        #[arg(long, default_value_t = 7)]
        days: u32,
        /// Break down rows by tool and model
        #[arg(long = "by-model")]
        by_model: bool,
    },
    /// Reclaim disk space under `~/.freehand` (old trash, orphan traces, stale snapshots, logs)
    Gc {
        /// Clean items older than this many days
        #[arg(long, default_value_t = 30)]
        days: u32,
        /// Report what would be removed without deleting files
        #[arg(long = "dry-run")]
        dry_run: bool,
    },
    /// Run a temporary 1-turn live headless connectivity & bash tool verification
    Check {
        /// Optional service preset (`chatgpt`, `openai`, `anthropic`, `gemini`, `deepseek`, etc.)
        service: Option<String>,
        #[arg(long)]
        provider: Option<String>,
        #[arg(long = "api-base")]
        api_base: Option<String>,
        #[arg(long = "api-key-env")]
        api_key_env: Option<String>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long, default_value = "low")]
        effort: String,
    },
    /// Run zero-cost offline environment, permissions & security self-check
    Doctor,
}

#[derive(Subcommand, Debug)]
enum McpSubcommand {
    /// List configured MCP servers
    List,
    /// Add or update an MCP server (`add <NAME> --url <URL>` or `add <NAME> -- <CMD> [ARGS...]`)
    Add {
        /// Server identifier
        name: String,
        /// Streamable HTTP endpoint URL
        #[arg(long)]
        url: Option<String>,
        /// HTTP header `NAME=VALUE` (repeatable; `${VAR}` expands from env at connect time)
        #[arg(long = "header")]
        headers: Vec<String>,
        /// Stdio process environment variable `NAME=VALUE` (repeatable; `${VAR}` expands from env)
        #[arg(long = "env")]
        envs: Vec<String>,
        /// Mark stdio server persistent across calls
        #[arg(long)]
        persistent: bool,
        /// Stdio command and arguments (pass after `--`)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        argv: Vec<String>,
    },
    /// Remove a configured MCP server
    Remove { name: String },
    /// List tools advertised by an MCP server (or inspect one tool's schema)
    Tools {
        name: String,
        /// Optional specific tool name to inspect
        tool: Option<String>,
        /// Output full tool list and JSON schemas as JSON
        #[arg(long)]
        json: bool,
        /// Request timeout in seconds
        #[arg(long, default_value_t = DEFAULT_MCP_TIMEOUT_S)]
        timeout: u64,
    },
    /// Call a tool on an MCP server (`JSON_OR_-` defaults to `{}`; `-` reads stdin)
    Call {
        name: String,
        tool: String,
        #[arg(default_value = "{}")]
        arguments: String,
        /// Request timeout in seconds
        #[arg(long, default_value_t = DEFAULT_MCP_TIMEOUT_S)]
        timeout: u64,
    },
}

#[derive(Clone, Debug)]
struct ResumeOptions {
    fork: bool,
    model: Option<String>,
    effort: Option<String>,
}

impl ResumeOptions {
    fn apply(&self, mut session: SessionHandle) -> Result<SessionHandle> {
        if self.fork {
            session = session.fork()?;
        }
        if let Some(model) = &self.model {
            session.config.model = model.clone();
            if let Some(window) = lookup_model_metadata(model).context_window {
                session.config.context_window = Some(window);
            }
        }
        if let Some(effort) = &self.effort {
            session.config.reasoning_effort = effort.clone();
        }
        if self.model.is_some() || self.effort.is_some() {
            session.save_config()?;
        }
        Ok(session)
    }
}

fn read_task(raw: &str, mut input: impl Read) -> Result<String> {
    let mut buf = String::new();
    let task = if raw.trim() == "-" {
        input.read_to_string(&mut buf)?;
        buf.trim()
    } else {
        raw.trim()
    };
    if task.is_empty() {
        bail!("No task. Supply text after -p or pipe it to `freehand -p -`.");
    }
    Ok(task.to_owned())
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    let top_overrides = AcpSessionOverrides {
        provider: cli.provider.clone(),
        model: cli.model.clone(),
        effort: cli.effort.clone(),
        api_base: cli.api_base.clone(),
        api_key_env: cli.api_key_env.clone(),
    };

    if let Some(sub) = cli.command {
        let code = handle_subcommand(sub, top_overrides).await?;
        if code != 0 {
            std::process::exit(code);
        }
        return Ok(());
    }

    let task = match cli.print_task {
        Some(raw) => match read_task(&raw, io::stdin()) {
            Ok(task) => Some(task),
            Err(error) => {
                eprintln!("{error}");
                std::process::exit(2);
            }
        },
        None if !io::stdin().is_terminal() || !io::stdout().is_terminal() => {
            eprintln!(
                "Interactive mode requires a terminal. Use `freehand -p <task>` for scripts."
            );
            std::process::exit(2);
        }
        None => None,
    };
    let is_headless = task.is_some();
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut picker = None;
    let previous = match cli.resume.as_deref().map(str::trim) {
        Some(id) if !id.is_empty() => Some(SessionHandle::load_by_id_or_prefix(id)?),
        _ if cli.continue_last || cli.resume.is_some() => match SessionHandle::latest_for_cwd(&cwd)
        {
            Ok(session) => Some(session),
            Err(err) if cli.fork => return Err(err),
            Err(err) => {
                eprintln!("{err}. Starting a new session.");
                None
            }
        },
        _ => None,
    };
    let resumed = previous.is_some();
    let session = if let Some(previous) = previous {
        if cli.provider.is_some() || cli.api_base.is_some() || cli.api_key_env.is_some() {
            eprintln!("Resumed sessions keep their saved provider, API base and key source.");
        }
        let options = ResumeOptions {
            fork: cli.fork,
            model: cli.model,
            effort: cli.effort,
        };
        if cli.resume.as_deref().is_some_and(|id| id.trim().is_empty()) && !is_headless {
            picker = Some(options);
            previous
        } else {
            options.apply(previous)?
        }
    } else {
        SessionHandle::create(CreateSessionOpts {
            cwd: Some(cwd),
            interactive: !is_headless,
            provider: cli.provider,
            model: cli.model,
            api_base: cli.api_base,
            api_key_env: cli.api_key_env,
            effort: cli.effort,
            ..Default::default()
        })?
    };

    if let Some(task) = task {
        let code = headless::run_headless(session, task, cli.json, resumed).await?;
        if code != 0 {
            std::process::exit(code);
        }
        return Ok(());
    }

    tui::run_interactive_tui(session, cli.first_message, picker).await?;
    Ok(())
}

async fn handle_subcommand(cmd: Commands, top_overrides: AcpSessionOverrides) -> Result<i32> {
    match cmd {
        Commands::Web {
            port,
            no_open,
            background,
            json: json_out,
            daemon: is_daemon,
        } => {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            if is_daemon {
                daemon::run_web_daemon(cwd, port).await?;
                return Ok(0);
            }
            if background {
                daemon::ensure_background_web(&cwd, port, no_open, json_out).await?;
                return Ok(0);
            }

            let srv = start_web_server(WebServerOptions {
                port,
                cwd,
                token: None,
                background_mode: false,
                desktop: None,
            })
            .await?;

            if json_out {
                println!(
                    "{}",
                    serde_json::to_string(&json!({
                        "url": srv.url,
                        "port": srv.port,
                        "version": VERSION,
                    }))?
                );
            } else {
                println!("Freehand Web (Rust · axum) listening on:");
                println!("  {}", srv.url);
                println!("Press Ctrl+C to stop.");
            }

            if daemon::should_open_browser(no_open, json_out) {
                let _ = open::that(&srv.url);
            }

            let srv_state = srv.state.clone();
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {
                    freehand_web::RunningWebServer::shutdown_state(&srv_state);
                }
                res = srv.wait() => {
                    res?;
                }
            }
            Ok(0)
        }

        Commands::Login {
            service,
            key,
            key_env,
            region,
            resource,
            deployment,
            project,
            make_default,
            port,
            no_browser,
            new_account,
            allow_plaintext,
        } => {
            handle_login(
                &service,
                key,
                key_env,
                region,
                resource,
                deployment,
                project,
                make_default,
                port,
                no_browser,
                new_account,
                allow_plaintext,
            )
            .await
        }

        Commands::Logout { service, key_env } => {
            if let Some(env_name) = key_env {
                remove_service_credential(&env_name)?;
                println!("Removed saved API key '{env_name}'.");
                return Ok(0);
            }
            if service.eq_ignore_ascii_case("chatgpt") {
                let store = AuthStore::load();
                if store.active_account().is_none() {
                    println!("Not currently signed in with ChatGPT.");
                    return Ok(0);
                }
                let revoked = logout_chatgpt_oauth(true).await?;
                if revoked {
                    println!("Signed out of ChatGPT; refresh token revoked.");
                } else {
                    println!(
                        "Signed out of ChatGPT locally (remote revocation could not be confirmed)."
                    );
                }
                return Ok(0);
            }
            remove_service_credential(&service)?;
            println!("Removed stored credentials for '{service}'.");
            Ok(0)
        }

        Commands::Status => {
            let cfg = UserConfig::try_load()?;
            let (provider, model, api_base) = configured_defaults(&cfg);

            println!("Freehand v{VERSION} (Rust)");
            println!("Home:     {}", freehand_home().display());
            println!("Provider: {provider}");
            println!("Model:    {model}");
            println!("API Base: {api_base}");

            let store = AuthStore::load();
            if let Some(acc) = store.active_account() {
                let who = acc.email.as_deref().unwrap_or(&acc.subject);
                let now = chrono::Utc::now().timestamp() as f64;
                let exp_note = if acc.expires_at > now {
                    format!("valid for {:.0} min", (acc.expires_at - now) / 60.0)
                } else {
                    "expired (auto-refreshes)".into()
                };
                println!("\nChatGPT OAuth: signed in as {who} ({exp_note})");
            }

            println!("\nCredentials:");
            for item in list_credential_statuses() {
                let mark = if item.present { "✓" } else { "·" };
                let src = if item.present {
                    if !item.detail.is_empty() && item.id == "chatgpt" {
                        format!(" [{} · {}]", item.source, item.detail)
                    } else {
                        format!(" [{}]", item.source)
                    }
                } else {
                    String::new()
                };
                println!("  {mark} {:<22} {:<26}{src}", item.name, item.label);
            }

            let mcps = list_mcp_servers();
            if !mcps.is_empty() {
                println!("\nMCP Servers: {} configured", mcps.len());
            }
            Ok(0)
        }

        Commands::Models {
            provider,
            sync,
            catalog_url,
        } => {
            if sync {
                let count = sync_models_catalog(catalog_url.as_deref()).await?;
                if count > 0 {
                    println!(
                        "Synced {count} model entries into {}.",
                        freehand_home().join("models.json").display()
                    );
                } else {
                    println!("Model catalog sync returned 0 entries.");
                }
                return Ok(0);
            }

            let active_provider = provider
                .or(top_overrides.provider)
                .unwrap_or_else(|| configured_defaults(&UserConfig::load()).0);
            println!("Preset services & default models (active provider: {active_provider}):");
            for svc in SERVICES {
                println!(
                    "  {:<16} {:<18} default: {}",
                    svc.id, svc.provider, svc.default_model
                );
            }

            let synced_path = freehand_home().join("models.json");
            let cache_doc: Option<Value> = fs::read_to_string(&synced_path)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok());
            let models_map = cache_doc
                .as_ref()
                .and_then(|d| d.get("models"))
                .and_then(|m| m.as_object())
                .or_else(|| metadata_json().get("models").and_then(|m| m.as_object()));

            if let Some(map) = models_map {
                let filtered: Vec<(&String, &Value)> = map
                    .iter()
                    .filter(|(slug, _)| model_matches_provider_hint(slug, &active_provider))
                    .take(40)
                    .collect();
                if !filtered.is_empty() {
                    println!("\nKnown models for '{active_provider}':");
                    for (slug, info) in filtered {
                        let ctx = info
                            .get("context_window")
                            .and_then(|v| v.as_u64())
                            .map(|w| format!("ctx {}", fmt_commas(w)))
                            .unwrap_or_default();
                        println!("  {:<36} {ctx}", slug);
                    }
                }
            }
            Ok(0)
        }

        Commands::Sessions {
            action,
            id,
            all,
            limit,
            output,
            html,
            yes,
        } => {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            match action.as_str() {
                "rm" | "delete" => {
                    let Some(sid) = id else {
                        bail!("Usage: freehand sessions rm <SESSION_ID>");
                    };
                    let resolved_id = SessionHandle::load_by_id_or_prefix(&sid)?.id;
                    if !yes {
                        eprint!("Move session {resolved_id} to trash? [y/N] ");
                        io::stderr().flush()?;
                        if !confirmed(io::stdin().lock())? {
                            eprintln!("No session was moved. Use --yes to skip this prompt.");
                            return Ok(1);
                        }
                    }
                    trash_session(&resolved_id)?;
                    println!("Moved session {resolved_id} to trash.");
                    Ok(0)
                }
                "export" => {
                    let sess = match id {
                        Some(ref sid) => SessionHandle::load_by_id_or_prefix(sid)?,
                        None => SessionHandle::latest_for_cwd(&cwd)?,
                    };
                    let use_html = html
                        || output
                            .as_ref()
                            .and_then(|p| p.extension())
                            .and_then(|e| e.to_str())
                            .map(|ext| {
                                ext.eq_ignore_ascii_case("html") || ext.eq_ignore_ascii_case("htm")
                            })
                            .unwrap_or(false);
                    let rendered = if use_html {
                        export_session_html(&sess)
                    } else {
                        export_session_markdown(&sess)
                    };
                    if let Some(out_path) = output {
                        if let Some(parent) = out_path.parent() {
                            if !parent.as_os_str().is_empty() {
                                fs::create_dir_all(parent)?;
                            }
                        }
                        fs::write(&out_path, rendered)?;
                        println!("Exported session {} to {}", sess.id, out_path.display());
                    } else {
                        print!("{rendered}");
                        io::stdout().flush()?;
                    }
                    Ok(0)
                }
                "list" => {
                    let mut sessions = list_all_sessions();
                    if !all {
                        let canon_cwd = fs::canonicalize(&cwd)
                            .unwrap_or_else(|_| cwd.clone())
                            .to_string_lossy()
                            .to_string();
                        sessions.retain(|s| {
                            let scwd = s.record.cwd.as_deref().unwrap_or(&s.config.workdir);
                            let scanon = fs::canonicalize(scwd)
                                .unwrap_or_else(|_| PathBuf::from(scwd))
                                .to_string_lossy()
                                .to_string();
                            scanon == canon_cwd
                        });
                    }
                    if sessions.is_empty() {
                        if all {
                            println!(
                                "No sessions in {}.",
                                freehand_home().join("sessions").display()
                            );
                        } else {
                            println!(
                                "No sessions in {} (pass `--all` to list all folders).",
                                cwd.display()
                            );
                        }
                        return Ok(0);
                    }
                    println!(
                        "{:<24} {:<16} {:<18} {:>5} {:>10}  TITLE",
                        "SESSION ID", "UPDATED", "MODEL", "TURNS", "IN TOKENS"
                    );
                    for s in sessions.into_iter().take(limit) {
                        let title = if s.record.title.trim().is_empty() {
                            "(untitled)"
                        } else {
                            s.record.title.trim()
                        };
                        let when = format_local_ts(s.updated_ts());
                        let suffix = if all {
                            let wd = s.record.cwd.as_deref().unwrap_or(&s.config.workdir);
                            format!("  [{wd}]")
                        } else {
                            String::new()
                        };
                        println!(
                            "{:<24} {:<16} {:<18} {:>5} {:>10}  {}{}",
                            s.id,
                            when,
                            s.config.model,
                            s.meta.turn,
                            fmt_commas(s.meta.input_tokens),
                            title,
                            suffix
                        );
                    }
                    Ok(0)
                }
                other => {
                    bail!("Unknown sessions action '{other}'. Expected `list`, `export`, or `rm`.")
                }
            }
        }

        Commands::Trace {
            id,
            request,
            verify,
            output,
        } => {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let target_id = match id {
                Some(sid) => sid,
                None => {
                    SessionHandle::latest_for_cwd(&cwd)
                        .context("no session found in current directory (pass a session ID)")?
                        .id
                }
            };

            if verify {
                let rep = verify_trace(&target_id)?;
                if rep.all_valid {
                    println!(
                        "{} of {} requests in session {} rebuild byte-for-byte identically to their recorded SHA-256 hash.",
                        rep.valid_requests, rep.total_requests, rep.session_id
                    );
                    return Ok(0);
                } else {
                    let bad_list: Vec<String> = rep
                        .invalid_request_numbers
                        .iter()
                        .map(|n| n.to_string())
                        .collect();
                    eprintln!(
                        "{} of {} requests valid; mismatched hashes on request(s): {}",
                        rep.valid_requests,
                        rep.total_requests,
                        bad_list.join(", ")
                    );
                    return Ok(1);
                }
            }

            let rep = inspect_trace(&target_id, request)?;
            if let Some(req_n) = request {
                let body = rep
                    .selected_request_body
                    .ok_or_else(|| anyhow!("request #{req_n} body unavailable"))?;
                let pretty = format!("{}\n", serde_json::to_string_pretty(&body)?);
                if let Some(out_path) = output {
                    if let Some(parent) = out_path.parent() {
                        if !parent.as_os_str().is_empty() {
                            fs::create_dir_all(parent)?;
                        }
                    }
                    fs::write(&out_path, &pretty)?;
                    let valid_note = if rep.selected_hash_valid == Some(false) {
                        " (WARNING: hash mismatch)"
                    } else {
                        ""
                    };
                    println!(
                        "Request #{req_n} written to {}{valid_note}",
                        out_path.display()
                    );
                } else {
                    print!("{pretty}");
                    io::stdout().flush()?;
                }
                return Ok(0);
            }

            println!(
                "{} · {} requests ({} failed) · {} context edits · trace {}",
                rep.session_id,
                rep.total_requests,
                rep.failed_requests,
                rep.edits.len(),
                format_bytes_human(rep.trace_bytes)
            );
            println!(
                "{:>4}  {:>4}  {:>5}  {:>4}  {:>8}  OUTCOME",
                "#", "TURN", "ITEMS", "NEW", "LATENCY"
            );
            for r in &rep.requests {
                let lat = r
                    .latency_s
                    .map(|s| format!("{s:.2}s"))
                    .unwrap_or_else(|| "-".into());
                let outcome = match r.ok {
                    Some(true) => format!(
                        "ok · {} in, {} out",
                        fmt_commas(r.input_tokens),
                        fmt_commas(r.output_tokens)
                    ),
                    Some(false) => {
                        if let Some(code) = r.status {
                            format!(
                                "failed (HTTP {code}): {}",
                                r.error.as_deref().unwrap_or("error")
                            )
                        } else {
                            format!("failed: {}", r.error.as_deref().unwrap_or("error"))
                        }
                    }
                    None => "incomplete".into(),
                };
                println!(
                    "{:>4}  {:>4}  {:>5}  {:>4}  {:>8}  {}",
                    r.n, r.turn, r.items, r.new_items, lat, outcome
                );
            }
            if !rep.edits.is_empty() {
                println!("\nContext edits:");
                for ed in &rep.edits {
                    println!(
                        "  turn {} ({}) · -{} removed, +{} added -> {} items",
                        ed.turn, ed.when, ed.removed_count, ed.added_count, ed.after_count
                    );
                }
            }
            Ok(0)
        }

        Commands::Skills => {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let trusted = UserConfig::load().is_project_trusted(&cwd).unwrap_or(false);
            let skills = discover_skills(&cwd, trusted);
            if skills.is_empty() {
                println!("No SKILL.md skills found.");
                println!("Searched directories:");
                println!("  {}", freehand_home().join("skills").display());
                if trusted {
                    println!("  {}", cwd.join(".agents").join("skills").display());
                    println!("  {}", cwd.join(".freehand").join("skills").display());
                } else {
                    println!("  (Current folder is untrusted; project skills omitted.)");
                }
                return Ok(0);
            }
            for sk in skills {
                let inv = if sk.model_invocation {
                    ""
                } else {
                    " [manual-only]"
                };
                println!("{}{}  {}", sk.name, inv, sk.description);
                println!("    {}", sk.path.display());
            }
            Ok(0)
        }

        Commands::Mcp { action } => {
            handle_mcp_subcommand(action.unwrap_or(McpSubcommand::List)).await
        }

        Commands::Acp {
            model,
            effort,
            provider,
            api_base,
            api_key_env,
        } => {
            let overrides = AcpSessionOverrides {
                model: model.or(top_overrides.model),
                effort: effort.or(top_overrides.effort),
                provider: provider.or(top_overrides.provider),
                api_base: api_base.or(top_overrides.api_base),
                api_key_env: api_key_env.or(top_overrides.api_key_env),
            };
            acp::run_acp_stdio(overrides).await?;
            Ok(0)
        }

        Commands::Stats { days, by_model } => {
            let rep = collect_usage_stats(days, by_model);
            println!(
                "Token usage in the last {} day(s) (Freehand, Codex, Claude Code local logs):",
                rep.days
            );
            if rep.rows.is_empty() {
                println!("Nothing recorded in this period.");
            } else {
                println!("{}", rep.formatted_table);
            }
            Ok(0)
        }

        Commands::Gc { days, dry_run } => {
            let rep = run_garbage_collection(days, dry_run);
            let failed = rep
                .actions
                .iter()
                .any(|action| action.skipped_reason.is_some());
            if rep.summary_lines.is_empty() {
                println!("Nothing to clean (threshold: {days} day(s)).");
            } else {
                for line in &rep.summary_lines {
                    println!("{line}");
                }
                println!(
                    "{} {}.",
                    if dry_run { "Would free" } else { "Freed" },
                    format_bytes_human(rep.freed_bytes)
                );
            }
            Ok(i32::from(failed))
        }

        Commands::Check {
            service,
            provider,
            api_base,
            api_key_env,
            model,
            effort,
        } => {
            handle_check(
                service,
                provider.or(top_overrides.provider),
                api_base.or(top_overrides.api_base),
                api_key_env.or(top_overrides.api_key_env),
                model.or(top_overrides.model),
                effort,
            )
            .await
        }

        Commands::Doctor => handle_doctor(),
    }
}

#[allow(clippy::too_many_arguments)]
async fn handle_login(
    service: &str,
    key: Option<String>,
    key_env: Option<String>,
    region: Option<String>,
    resource: Option<String>,
    deployment: Option<String>,
    project: Option<String>,
    make_default: bool,
    port: u16,
    no_browser: bool,
    new_account: bool,
    allow_plaintext: bool,
) -> Result<i32> {
    // 1. ChatGPT PKCE OAuth flow (`service == "chatgpt"` without custom `--key-env`)
    if key_env.is_none() && service.eq_ignore_ascii_case("chatgpt") {
        let remote_hint = detect_remote_oauth_hint(port);
        if let Some(ref hint) = remote_hint {
            eprintln!("{hint}");
        }
        let open_browser = !no_browser && remote_hint.is_none();
        let handle = start_chatgpt_oauth_flow(ChatGptOAuthOptions {
            port,
            new_account,
            open_browser,
            timeout_s: 600,
        })
        .await?;

        println!("Sign in with ChatGPT in your browser:");
        println!("  {}", handle.auth_url);
        io::stdout().flush()?;

        let outcome = handle.wait().await?;
        let who = outcome
            .account
            .email
            .as_deref()
            .unwrap_or(&outcome.account.subject);
        println!("Signed in with ChatGPT as {who}.");
        if !outcome.account.plan_usage {
            eprintln!(
                "Warning: ChatGPT plan usage scope was not granted. Re-run `freehand login` and allow plan access, or use `freehand login openai`."
            );
            return Ok(1);
        }

        let mut cfg = UserConfig::try_load()?;
        if make_default || !has_default_connection(&cfg) {
            set_login_auth(&mut cfg, "chatgpt");
            cfg.provider = Some("openai-responses".into());
            cfg.api_base = Some("https://api.openai.com/v1".into());
            cfg.api_key_env = None;
            if cfg.model.is_none() || make_default {
                cfg.model = Some("gpt-6.1-sol".into());
            }
            cfg.save()?;
        }
        return Ok(0);
    }

    // 2. Google Vertex AI (`vertex` / `vertex-claude`) using ADC or optional `--key`
    if key_env.is_none()
        && (service.eq_ignore_ascii_case("vertex") || service.eq_ignore_ascii_case("vertex-claude"))
        && key.is_none()
    {
        let preset = find_service(service).unwrap();
        let resolved_proj = match project
            .or_else(|| std::env::var("GOOGLE_CLOUD_PROJECT").ok())
            .or_else(|| std::env::var("GCLOUD_PROJECT").ok())
        {
            Some(p) if !p.trim().is_empty() => p.trim().to_string(),
            _ => prompt_line(&format!("{} project ID: ", preset.name))?,
        };
        if resolved_proj.is_empty() {
            bail!("Google Cloud project ID is required (`--project <ID>`).");
        }
        let loc = region
            .or_else(|| std::env::var("GOOGLE_CLOUD_LOCATION").ok())
            .unwrap_or_else(|| "global".into());
        let api_base = if service.eq_ignore_ascii_case("vertex") {
            format!(
                "https://aiplatform.googleapis.com/v1/projects/{resolved_proj}/locations/{loc}/endpoints/openapi"
            )
        } else {
            format!("https://aiplatform.googleapis.com/v1/projects/{resolved_proj}/locations/{loc}")
        };

        let mut cfg = UserConfig::try_load()?;
        set_login_auth(&mut cfg, "google");
        cfg.provider = Some(preset.provider.into());
        cfg.api_base = Some(api_base.clone());
        cfg.api_key_env = preset.api_key_env.map(|s| s.into());
        cfg.model = Some(
            deployment
                .clone()
                .unwrap_or_else(|| preset.default_model.into()),
        );
        cfg.extra
            .insert("project".into(), Value::String(resolved_proj.clone()));
        cfg.extra
            .insert("location".into(), Value::String(loc.clone()));
        cfg.save()?;

        println!(
            "Configured {} for project '{}' (location '{}') at {}.",
            preset.name, resolved_proj, loc, api_base
        );
        if let Err(e) = resolve_google_vertex_token(&AuthStore::load()).await {
            eprintln!("Note: {e}");
        }
        return Ok(0);
    }

    // 3. GitHub Copilot (`copilot`) without custom `--key-env`
    if key_env.is_none() && service.eq_ignore_ascii_case("copilot") && key.is_none() {
        let store = AuthStore::load();
        if let Ok((_, src)) = resolve_copilot_raw_token(&store).await {
            println!("GitHub Copilot credentials ready via {src}.");
        } else {
            confirm_copilot_storage(allow_plaintext)?;
            let secret = prompt_secret("Enter GitHub / Copilot token (COPILOT_GITHUB_TOKEN): ")?;
            if secret.is_empty() {
                bail!("Token cannot be empty.");
            }
            save_service_api_key("COPILOT_GITHUB_TOKEN", &secret)?;
            println!(
                "Saved COPILOT_GITHUB_TOKEN in {} (0600).",
                AuthStore::path().display()
            );
        }
        let mut cfg = UserConfig::try_load()?;
        if make_default || !has_default_connection(&cfg) {
            set_login_auth(&mut cfg, "auto");
            cfg.provider = Some("copilot".into());
            cfg.api_base = Some("https://api.githubcopilot.com".into());
            cfg.api_key_env = Some("COPILOT_GITHUB_TOKEN".into());
            cfg.model = Some("gpt-4.1".into());
            cfg.save()?;
            println!("Set GitHub Copilot as default provider for new sessions.");
        }
        return Ok(0);
    }

    // 4. API-key services (`openai`, `anthropic`, `openrouter`, `gemini`, `deepseek`, `xai`, `groq`, `mistral`,
    //    `bedrock`, `bedrock-openai`, `azure`, `azure-claude`, `copilot --key`, `vertex --key`, or custom `--key-env`)
    if key_env.is_none() && find_service(service).is_none() {
        let valid_ids: Vec<&str> = SERVICES.iter().map(|s| s.id).collect();
        bail!(
            "Unknown service '{service}'. Supported services: {} (or pass `--key-env <VAR_NAME>`).",
            valid_ids.join(", ")
        );
    }

    let target = key_env.as_deref().unwrap_or(service);
    if target.eq_ignore_ascii_case("copilot") || target.eq_ignore_ascii_case("COPILOT_GITHUB_TOKEN")
    {
        confirm_copilot_storage(allow_plaintext)?;
    }
    let secret = match key {
        Some(k) => k.trim().to_string(),
        None => prompt_secret(&format!("Enter API key for '{target}': "))?,
    };
    if secret.is_empty() {
        bail!("API key cannot be empty.");
    }

    let saved_var = save_service_api_key(target, &secret)?;
    println!(
        "Saved {} in {} (0600).",
        saved_var,
        AuthStore::path().display()
    );

    if key_env.is_none() {
        if let Some(preset) = find_service(service) {
            let computed_base = compute_service_api_base(
                preset.id,
                preset.api_base,
                region.as_deref(),
                resource.as_deref(),
                project.as_deref(),
            )?;
            let computed_model = deployment.unwrap_or_else(|| preset.default_model.to_string());

            let mut cfg = UserConfig::try_load()?;
            if make_default || !has_default_connection(&cfg) {
                set_login_auth(
                    &mut cfg,
                    if preset.id == "copilot" {
                        "auto"
                    } else {
                        "api_key"
                    },
                );
                cfg.provider = Some(preset.provider.into());
                cfg.api_base = Some(computed_base);
                cfg.api_key_env = Some(saved_var);
                cfg.model = Some(computed_model);
                if let Some(reg) = region {
                    cfg.extra.insert("region".into(), Value::String(reg));
                }
                if let Some(proj) = project {
                    cfg.extra.insert("project".into(), Value::String(proj));
                }
                cfg.save()?;
                println!("Default provider for new sessions set to {}.", preset.name);
            } else {
                println!(
                    "Tip: Pass `--default` to make {} the default for new sessions, or run `freehand --provider {} --api-base {}`.",
                    preset.name, preset.provider, computed_base
                );
            }
        }
    }

    Ok(0)
}

fn compute_service_api_base(
    service_id: &str,
    default_base: &str,
    region: Option<&str>,
    resource: Option<&str>,
    project: Option<&str>,
) -> Result<String> {
    match service_id {
        "bedrock" => {
            let reg = region
                .map(|s| s.to_string())
                .or_else(|| std::env::var("AWS_REGION").ok())
                .or_else(|| std::env::var("AWS_DEFAULT_REGION").ok())
                .unwrap_or_else(|| "us-east-1".into());
            Ok(format!(
                "https://bedrock-runtime.{}.amazonaws.com/anthropic",
                reg.trim()
            ))
        }
        "bedrock-openai" => {
            let reg = region
                .map(|s| s.to_string())
                .or_else(|| std::env::var("AWS_REGION").ok())
                .or_else(|| std::env::var("AWS_DEFAULT_REGION").ok())
                .unwrap_or_else(|| "us-east-1".into());
            Ok(format!(
                "https://bedrock-runtime.{}.amazonaws.com/openai/v1",
                reg.trim()
            ))
        }
        "azure" => {
            if let Some(res) = resource.filter(|s| !s.trim().is_empty()) {
                Ok(format!("https://{}.openai.azure.com/openai/v1", res.trim()))
            } else {
                Ok(default_base.to_string())
            }
        }
        "azure-claude" => {
            if let Some(res) = resource.filter(|s| !s.trim().is_empty()) {
                Ok(format!(
                    "https://{}.services.ai.azure.com/anthropic",
                    res.trim()
                ))
            } else {
                Ok(default_base.to_string())
            }
        }
        "vertex" => {
            let proj = project
                .map(|s| s.to_string())
                .or_else(|| std::env::var("GOOGLE_CLOUD_PROJECT").ok())
                .unwrap_or_else(|| "my-project".into());
            let loc = region
                .map(|s| s.to_string())
                .or_else(|| std::env::var("GOOGLE_CLOUD_LOCATION").ok())
                .unwrap_or_else(|| "global".into());
            Ok(format!(
                "https://aiplatform.googleapis.com/v1/projects/{}/locations/{}/endpoints/openapi",
                proj.trim(),
                loc.trim()
            ))
        }
        "vertex-claude" => {
            let proj = project
                .map(|s| s.to_string())
                .or_else(|| std::env::var("GOOGLE_CLOUD_PROJECT").ok())
                .unwrap_or_else(|| "my-project".into());
            let loc = region
                .map(|s| s.to_string())
                .or_else(|| std::env::var("GOOGLE_CLOUD_LOCATION").ok())
                .unwrap_or_else(|| "global".into());
            Ok(format!(
                "https://aiplatform.googleapis.com/v1/projects/{}/locations/{}",
                proj.trim(),
                loc.trim()
            ))
        }
        _ => Ok(default_base.to_string()),
    }
}

fn has_default_connection(cfg: &UserConfig) -> bool {
    let (active, _) = cfg.effective_connection_config();
    cfg.provider.is_some() || cfg.api_base.is_some() || cfg.connections.contains_key(&active)
}

fn set_login_auth(cfg: &mut UserConfig, auth: &str) {
    cfg.extra.insert("auth".into(), Value::String(auth.into()));
    // Explicit null overrides stale gateway options even when inherited from a saved profile.
    for key in ["gateway", "request_extra"] {
        cfg.extra.insert(key.into(), Value::Null);
    }
}

fn configured_defaults(cfg: &UserConfig) -> (String, String, String) {
    let (_, connection) = cfg.effective_connection_config();
    let field = |key: &str| {
        connection
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    };
    let provider = field("provider").unwrap_or("openai-responses");
    let model = field("model").unwrap_or_else(|| default_model_for_provider(provider));
    let base = field("api_base").unwrap_or_else(|| default_api_base_for_provider(provider));
    (provider.to_owned(), model.to_owned(), base.to_owned())
}

fn confirmed(mut input: impl io::BufRead) -> io::Result<bool> {
    let mut line = String::new();
    input.read_line(&mut line)?;
    Ok(matches!(
        line.trim().to_ascii_lowercase().as_str(),
        "y" | "yes"
    ))
}

fn confirm_copilot_storage(allow_plaintext: bool) -> Result<()> {
    if allow_plaintext {
        return Ok(());
    }
    if !io::stdin().is_terminal() {
        bail!("To store the Copilot token locally in plain text, pass --allow-plaintext.");
    }
    eprint!(
        "Store the Copilot token in plain text in {}? [y/N] ",
        AuthStore::path().display()
    );
    io::stderr().flush()?;
    if !confirmed(io::stdin().lock())? {
        bail!("Nothing was saved.");
    }
    Ok(())
}

fn prompt_secret(prompt: &str) -> Result<String> {
    use crossterm::event::{read, Event, KeyCode, KeyEventKind, KeyModifiers};
    use crossterm::terminal::{disable_raw_mode, enable_raw_mode};

    if !io::stdin().is_terminal() {
        return prompt_line(prompt);
    }
    struct RestoreTerminal;
    impl Drop for RestoreTerminal {
        fn drop(&mut self) {
            let _ = disable_raw_mode();
            eprintln!();
        }
    }
    eprint!("{prompt}");
    io::stderr().flush()?;
    enable_raw_mode()?;
    let _restore = RestoreTerminal;
    let mut line = String::new();
    loop {
        let Event::Key(key) = read()? else { continue };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        match key.code {
            KeyCode::Enter => return Ok(line.trim().to_string()),
            KeyCode::Esc => bail!("Cancelled."),
            KeyCode::Char('c' | 'd') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                bail!("Cancelled.")
            }
            KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => line.clear(),
            KeyCode::Backspace => {
                line.pop();
            }
            KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => line.push(c),
            _ => {}
        }
    }
}

fn prompt_line(prompt: &str) -> Result<String> {
    print!("{prompt}");
    io::stdout().flush()?;
    let mut line = String::new();
    io::stdin().read_line(&mut line)?;
    Ok(line.trim().to_string())
}

fn detect_remote_oauth_hint(port: u16) -> Option<String> {
    if std::env::var("SSH_CONNECTION").is_ok() || std::env::var("SSH_TTY").is_ok() {
        return Some(format!(
            "Remote SSH session detected: forward loopback port {port} (`ssh -L {port}:127.0.0.1:{port} <host>`) before opening the link locally."
        ));
    }
    if Path::new("/.dockerenv").exists() || Path::new("/run/.containerenv").exists() {
        return Some(format!(
            "Container environment detected: publish port 127.0.0.1:{port} so the browser callback reaches Freehand."
        ));
    }
    None
}

async fn handle_mcp_subcommand(action: McpSubcommand) -> Result<i32> {
    let acp_binding = std::env::var("FREEHAND_SESSION")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .and_then(|dir| load_session_acp_mcp_binding(Path::new(&dir)).ok().flatten());

    match action {
        McpSubcommand::List => {
            let mut printed_any = false;
            let mut shadowed: std::collections::HashSet<String> = std::collections::HashSet::new();

            if let Some(ref binding) = acp_binding {
                for r in &binding.removed {
                    shadowed.insert(r.clone());
                }
                for (name, spec) in &binding.servers {
                    shadowed.insert(name.clone());
                    let desc = if let Some(ref u) = spec.url {
                        format!("[http · ACP session] {u}")
                    } else {
                        let cmd = spec.command.as_deref().unwrap_or("");
                        format!("[stdio · ACP session] {cmd} {}", spec.args.join(" "))
                    };
                    println!("{name}  {}", desc.trim());
                    printed_any = true;
                }
            }

            for s in list_mcp_servers() {
                if shadowed.contains(&s.name) {
                    continue;
                }
                let persist = if s.config.persistent {
                    " (persistent)"
                } else {
                    ""
                };
                println!("{}  [{}] {}{persist}", s.name, s.transport, s.target);
                printed_any = true;
            }

            if !printed_any {
                println!(
                    "No MCP servers configured. Add one with `freehand mcp add <NAME> -- <CMD> [ARGS...]` or `freehand mcp add <NAME> --url <URL>`."
                );
            }
            Ok(0)
        }

        McpSubcommand::Add {
            name,
            url,
            headers,
            envs,
            persistent,
            argv,
        } => {
            let has_url = url
                .as_deref()
                .map(|s| !s.trim().is_empty())
                .unwrap_or(false);
            let has_cmd = !argv.is_empty();
            if has_url == has_cmd {
                bail!(
                    "Specify either `--url <URL>` (HTTP) OR `-- <CMD> [ARGS...]` (stdio), not both or neither."
                );
            }
            let header_map = parse_cli_kv_pairs(&headers, "--header")?;
            let env_map = parse_cli_kv_pairs(&envs, "--env")?;

            let spec = if has_url {
                McpServerConfig {
                    url: url.map(|u| u.trim().to_string()),
                    headers: header_map,
                    ..Default::default()
                }
            } else {
                McpServerConfig {
                    command: Some(argv[0].clone()),
                    args: argv[1..].to_vec(),
                    env: env_map,
                    persistent,
                    ..Default::default()
                }
            };

            add_mcp_server(&name, spec)?;
            println!(
                "Added MCP server '{name}'. Run `freehand mcp tools {name}` to verify connectivity."
            );
            Ok(0)
        }

        McpSubcommand::Remove { name } => {
            if remove_mcp_server(&name)? {
                println!("Removed MCP server '{name}'.");
                Ok(0)
            } else {
                eprintln!("No MCP server named '{name}' is configured.");
                Ok(1)
            }
        }

        McpSubcommand::Tools {
            name,
            tool,
            json: as_json,
            timeout,
        } => {
            let tools = if let Some(ref binding) = acp_binding {
                if binding.removed.contains(&name) {
                    bail!("MCP server '{name}' is no longer supplied by the ACP client.");
                }
                if let Some(spec) = binding.servers.get(&name) {
                    list_mcp_tools_with_config(&name, spec, timeout).await?
                } else {
                    list_mcp_tools(&name, timeout).await?
                }
            } else {
                list_mcp_tools(&name, timeout).await?
            };

            if as_json {
                println!("{}", serde_json::to_string_pretty(&tools)?);
                return Ok(0);
            }

            if let Some(wanted) = tool {
                let Some(found) = tools.into_iter().find(|t| t.name == wanted) else {
                    eprintln!("MCP server '{name}' has no tool named '{wanted}'.");
                    return Ok(1);
                };
                println!("{}", found.name);
                if let Some(desc) = found.description {
                    if !desc.trim().is_empty() {
                        println!("{}", desc.trim());
                    }
                }
                println!(
                    "\nInput schema:\n{}",
                    serde_json::to_string_pretty(&found.input_schema)?
                );
                return Ok(0);
            }

            if tools.is_empty() {
                println!("MCP server '{name}' advertises no tools.");
            } else {
                for t in tools {
                    let first_line = t
                        .description
                        .as_deref()
                        .and_then(|d| d.trim().lines().next())
                        .unwrap_or("");
                    println!("{:<24} {}", t.name, first_line);
                }
            }
            Ok(0)
        }

        McpSubcommand::Call {
            name,
            tool,
            arguments,
            timeout,
        } => {
            let raw_args = if arguments.trim() == "-" {
                let mut buf = String::new();
                io::stdin().read_to_string(&mut buf)?;
                buf
            } else {
                arguments
            };

            let res = if let Some(ref binding) = acp_binding {
                if binding.removed.contains(&name) {
                    bail!("MCP server '{name}' is no longer supplied by the ACP client.");
                }
                if let Some(spec) = binding.servers.get(&name) {
                    let trimmed = raw_args.trim();
                    let parsed: Value = if trimmed.is_empty() {
                        json!({})
                    } else {
                        serde_json::from_str(trimmed)
                            .with_context(|| format!("invalid JSON arguments: {trimmed}"))?
                    };
                    if !parsed.is_object() {
                        bail!("MCP tool arguments must be a JSON object ({{...}})");
                    }
                    call_mcp_tool_with_config(&name, spec, &tool, parsed, timeout).await?
                } else {
                    call_mcp_tool(&name, &tool, &raw_args, timeout).await?
                }
            } else {
                call_mcp_tool(&name, &tool, &raw_args, timeout).await?
            };

            if !res.text.is_empty() {
                println!("{}", res.text);
            } else {
                println!("{}", serde_json::to_string_pretty(&res.raw)?);
            }
            Ok(if res.is_error { 1 } else { 0 })
        }
    }
}

fn parse_cli_kv_pairs(items: &[String], flag_name: &str) -> Result<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    for item in items {
        let Some((k, v)) = item.split_once('=') else {
            bail!("Invalid {flag_name} '{item}': expected NAME=VALUE");
        };
        let key = k.trim();
        if key.is_empty() {
            bail!("Invalid {flag_name} '{item}': variable/header name cannot be empty");
        }
        map.insert(key.to_string(), v.to_string());
    }
    Ok(map)
}

async fn handle_check(
    service: Option<String>,
    provider: Option<String>,
    api_base: Option<String>,
    api_key_env: Option<String>,
    model: Option<String>,
    effort: String,
) -> Result<i32> {
    let preset = match service.as_deref() {
        Some(svc_name) => Some(
            find_service(svc_name).ok_or_else(|| anyhow!("unknown service preset '{svc_name}'"))?,
        ),
        None => None,
    };

    let resolved_provider = provider.or_else(|| preset.map(|p| p.provider.to_string()));
    let resolved_base = api_base.or_else(|| preset.map(|p| p.api_base.to_string()));
    let resolved_key_env =
        api_key_env.or_else(|| preset.and_then(|p| p.api_key_env.map(|s| s.to_string())));
    let resolved_model = model.or_else(|| preset.map(|p| p.default_model.to_string()));

    let tmp_work = tempfile::tempdir().context("failed creating temporary check workspace")?;
    let mut session = SessionHandle::create(CreateSessionOpts {
        cwd: Some(tmp_work.path().to_path_buf()),
        no_project: false,
        interactive: false,
        web: false,
        provider: resolved_provider,
        model: resolved_model,
        api_base: resolved_base,
        api_key_env: resolved_key_env,
        effort: Some(effort),
    })?;
    session.config.max_turns = 4;
    let _ = session.save_config();

    let sess_dir = session.dir.clone();
    let trace_dir = trace_dir_for_path(&sess_dir);
    let cleanup = || {
        let _ = fs::remove_dir_all(&sess_dir);
        let _ = fs::remove_dir_all(&trace_dir);
    };

    println!(
        "Freehand v{VERSION} live check — provider={} model={} effort={} api_base={}",
        session.config.provider,
        session.config.model,
        session.config.reasoning_effort,
        session.config.api_base
    );

    match resolve_credential(&session.config).await {
        Ok(cred) => {
            println!("  [PASS] credentials resolved ({})", cred.account_label());
        }
        Err(e) => {
            println!("  [FAIL] credentials: {e}");
            cleanup();
            return Ok(1);
        }
    }

    let started = Instant::now();
    let mut agent = match Agent::new(session) {
        Ok(a) => a,
        Err(e) => {
            println!("  [FAIL] agent init: {e}");
            cleanup();
            return Ok(1);
        }
    };

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentEvent>();
    let observer = tokio::spawn(async move {
        let mut saw_bash_ok = false;
        while let Some(ev) = ev_rx.recv().await {
            if let AgentEvent::ToolEnd { output, ok, .. } = ev {
                if ok && output.contains("check_ok") {
                    saw_bash_ok = true;
                }
            }
        }
        saw_bash_ok
    });

    let prompt = "Connectivity check: execute `echo check_ok` using the bash tool right now, then reply with `check_ok`.";
    let turn_res = agent
        .run_turn(
            Some(UserTurnInput {
                text: prompt.to_string(),
                image_data_urls: Vec::new(),
            }),
            Some(ev_tx),
            CancellationToken::new(),
        )
        .await;

    let latency_s = started.elapsed().as_secs_f64();
    let saw_bash_ok = observer.await.unwrap_or(false);
    let meta = agent.session.meta.clone();
    cleanup();

    match turn_res {
        Ok(tr) => {
            let turn_ok = tr.status == "replied" || tr.status == "done";
            println!(
                "  [{}] bash tool execution (`echo check_ok`)",
                if saw_bash_ok { "PASS" } else { "FAIL" }
            );
            println!(
                "  [{}] turn completion (status={}, turns={}, latency={:.2}s)",
                if turn_ok { "PASS" } else { "FAIL" },
                tr.status,
                meta.turn,
                latency_s
            );
            println!(
                "  tokens: in {} (cached {}), out {}",
                fmt_commas(meta.input_tokens),
                fmt_commas(meta.cached_tokens),
                fmt_commas(meta.output_tokens)
            );
            if turn_ok && saw_bash_ok {
                println!("Check PASSED in {latency_s:.2}s.");
                Ok(0)
            } else {
                if !tr.final_reply.is_empty() {
                    eprintln!("  detail: {}", tr.final_reply);
                }
                println!("Check FAILED ({latency_s:.2}s).");
                Ok(1)
            }
        }
        Err(e) => {
            println!("  [FAIL] turn error after {latency_s:.2}s: {e}");
            Ok(1)
        }
    }
}

fn handle_doctor() -> Result<i32> {
    let mut all_ok = true;
    println!("Freehand Doctor — v{VERSION} (Rust native)");

    // 1. bash
    let bash_out = Command::new("bash").args(["-c", "echo ok"]).output();
    let bash_ok = bash_out
        .as_ref()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !bash_ok {
        all_ok = false;
    }
    println!(
        "  [{}] bash shell available",
        if bash_ok { "OK" } else { "FAIL" }
    );

    // 2. git
    let git_ver = Command::new("git")
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    match git_ver {
        Some(ver) => println!("  [OK] git available ({ver})"),
        None => {
            all_ok = false;
            println!("  [FAIL] git not found on PATH (/undo shadow snapshots disabled)");
        }
    }

    // 3. 0600 permissions on auth.json, host_id, and web.json
    let home = freehand_home();
    println!("  [OK] home directory: {}", home.display());
    for (label, path) in [
        ("auth.json", AuthStore::path()),
        ("host_id", host_id_path()),
        ("web.json", daemon::daemon_state_path()),
    ] {
        if path.exists() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if let Ok(meta) = fs::metadata(&path) {
                    let mode = meta.permissions().mode() & 0o777;
                    let safe = (mode & 0o077) == 0;
                    if !safe {
                        all_ok = false;
                    }
                    println!(
                        "  [{}] {} permissions ({:04o}{})",
                        if safe { "OK" } else { "FAIL" },
                        label,
                        mode,
                        if safe {
                            String::new()
                        } else {
                            format!(" — too open! run `chmod 600 {}`", path.display())
                        }
                    );
                }
            }
            #[cfg(not(unix))]
            {
                println!("  [OK] {} present ({})", label, path.display());
            }
        } else {
            println!("  [OK] {} (not created yet)", label);
        }
    }

    // 4. Credentials
    let creds = list_credential_statuses();
    let active_creds: Vec<String> = creds
        .iter()
        .filter(|c| c.present)
        .map(|c| format!("{} [{}]", c.name, c.source))
        .collect();
    if active_creds.is_empty() {
        println!(
            "  [WARN] model credentials (none found; run `freehand login` or set $OPENAI_API_KEY / $ANTHROPIC_API_KEY)"
        );
    } else {
        println!("  [OK] model credentials ({})", active_creds.join(", "));
    }

    // 5. Configured MCP servers
    let mcps = list_mcp_servers();
    if mcps.is_empty() {
        println!("  [OK] MCP servers: none configured");
    } else {
        let names: Vec<String> = mcps
            .iter()
            .map(|m| format!("{} ({})", m.name, m.transport))
            .collect();
        println!(
            "  [OK] MCP servers ({} configured: {})",
            mcps.len(),
            names.join(", ")
        );
    }

    // 6. Total ~/.freehand disk usage
    let subdirs = ["sessions", "trace", "snapshots", "trash", "web.log"];
    let mut parts = Vec::new();
    let mut total_bytes = 0u64;
    for name in subdirs {
        let sz = dir_bytes(&home.join(name));
        total_bytes += sz;
        if sz > 0 {
            parts.push(format!("{name} {}", format_bytes_human(sz)));
        }
    }
    let breakdown = if parts.is_empty() {
        "empty".into()
    } else {
        parts.join(", ")
    };
    let gc_hint = if total_bytes > 1_000_000_000 {
        " — tip: run `freehand gc` to reclaim space"
    } else {
        ""
    };
    println!(
        "  [OK] ~/.freehand disk usage: {} ({breakdown}){gc_hint}",
        format_bytes_human(total_bytes)
    );

    Ok(if all_ok { 0 } else { 1 })
}

fn dir_bytes(path: &Path) -> u64 {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.file_type().is_symlink() {
        return 0;
    }
    if meta.is_file() {
        return meta.len();
    }
    if meta.is_dir() {
        let mut total = 0u64;
        if let Ok(entries) = fs::read_dir(path) {
            for e in entries.flatten() {
                total += dir_bytes(&e.path());
            }
        }
        return total;
    }
    0
}

fn format_local_ts(ts: f64) -> String {
    let secs = ts as i64;
    if secs > 0 {
        if let Some(dt) = Local.timestamp_opt(secs, 0).single() {
            return dt.format("%Y-%m-%d %H:%M").to_string();
        }
    }
    "unknown".into()
}

fn model_matches_provider_hint(slug: &str, provider: &str) -> bool {
    let s = slug.to_lowercase();
    match provider {
        "anthropic" | "azure-claude" | "vertex-claude" | "bedrock" => s.contains("claude"),
        "openai-responses" | "azure" => {
            s.starts_with("gpt-")
                || s.starts_with("o1")
                || s.starts_with("o3")
                || s.starts_with("o4")
                || s.starts_with("codex")
        }
        "vertex" => s.contains("gemini"),
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acp::{extract_prompt_content, parse_acp_mcp_servers, run_acp_stream};
    use crate::tui::fuzzy_match_files;
    use crate::usercommands::{
        detect_at_path_token, expand_template_arguments, expand_user_slash_command,
    };
    use std::sync::OnceLock;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::sync::Mutex as AsyncMutex;

    pub(crate) fn test_env_lock() -> &'static AsyncMutex<()> {
        static LOCK: OnceLock<AsyncMutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| AsyncMutex::new(()))
    }

    #[tokio::test]
    async fn test_acp_jsonrpc_framing_initialize_and_session_methods() {
        let _guard = test_env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", tmp.path().join("fh_home"));
        let workdir = tmp.path().join("project");
        fs::create_dir_all(&workdir).unwrap();

        let (mut client_w, server_r) = tokio::io::duplex(65_536);
        let (server_w, client_r) = tokio::io::duplex(65_536);
        let mut client_lines = BufReader::new(client_r).lines();

        let server_task = tokio::spawn(async move {
            run_acp_stream(
                BufReader::new(server_r),
                server_w,
                AcpSessionOverrides::default(),
            )
            .await
            .unwrap();
        });

        // 1. Malformed JSON -> -32700 Parse error
        client_w.write_all(b"{not valid json\n").await.unwrap();
        let resp_str = client_lines.next_line().await.unwrap().unwrap();
        let resp: Value = serde_json::from_str(&resp_str).unwrap();
        assert_eq!(resp["error"]["code"], -32700);

        // 2. Request before initialize -> -32600
        client_w
            .write_all(
                b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"authenticate\",\"params\":{}}\n",
            )
            .await
            .unwrap();
        let resp: Value =
            serde_json::from_str(&client_lines.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(resp["id"], 1);
        assert_eq!(resp["error"]["code"], -32600);

        // 3. `initialize` negotiates protocolVersion 1 and advertises capabilities & agentInfo
        let init_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "initialize",
            "params": {
                "protocolVersion": 1,
                "clientCapabilities": {}
            }
        });
        client_w
            .write_all(format!("{init_req}\n").as_bytes())
            .await
            .unwrap();
        let init_resp: Value =
            serde_json::from_str(&client_lines.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(init_resp["id"], 2);
        assert_eq!(init_resp["result"]["protocolVersion"], 1);
        assert_eq!(init_resp["result"]["agentInfo"]["name"], "freehand");
        assert_eq!(init_resp["result"]["agentInfo"]["version"], VERSION);
        assert_eq!(
            init_resp["result"]["agentCapabilities"]["loadSession"],
            true
        );
        assert_eq!(
            init_resp["result"]["agentCapabilities"]["promptCapabilities"]["image"],
            true
        );
        assert_eq!(
            init_resp["result"]["agentCapabilities"]["promptCapabilities"]["embeddedContext"],
            true
        );
        assert_eq!(
            init_resp["result"]["agentCapabilities"]["mcpCapabilities"]["http"],
            true
        );
        assert_eq!(
            init_resp["result"]["agentCapabilities"]["mcpCapabilities"]["sse"],
            true
        );

        // 4. `authenticate` returns `{}`
        client_w
            .write_all(
                b"{\"jsonrpc\":\"2.0\",\"id\":\"auth-1\",\"method\":\"authenticate\",\"params\":{}}\n",
            )
            .await
            .unwrap();
        let auth_resp: Value =
            serde_json::from_str(&client_lines.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(auth_resp["id"], "auth-1");
        assert_eq!(auth_resp["result"], json!({}));

        // 5. `session/new` creates session and binds ACP mcpServers
        let new_req = json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/new",
            "params": {
                "cwd": workdir.to_string_lossy(),
                "mcpServers": [
                    {
                        "name": "docs-http",
                        "type": "http",
                        "url": "https://example.com/mcp",
                        "headers": [{"name": "X-Custom", "value": "abc"}]
                    }
                ]
            }
        });
        client_w
            .write_all(format!("{new_req}\n").as_bytes())
            .await
            .unwrap();
        let new_resp: Value =
            serde_json::from_str(&client_lines.next_line().await.unwrap().unwrap()).unwrap();
        let sid = new_resp["result"]["sessionId"]
            .as_str()
            .expect("sessionId string")
            .to_string();
        assert!(!sid.is_empty());

        // 6. `session/set_model` and `session/set_mode` update session configuration
        let set_model_req = json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "session/set_model",
            "params": {
                "sessionId": sid,
                "modelId": "claude-opus-5-5"
            }
        });
        client_w
            .write_all(format!("{set_model_req}\n").as_bytes())
            .await
            .unwrap();
        let sm_resp: Value =
            serde_json::from_str(&client_lines.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(sm_resp["result"], json!({}));

        let set_mode_req = json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "session/set_mode",
            "params": {
                "sessionId": sid,
                "modeId": "low"
            }
        });
        client_w
            .write_all(format!("{set_mode_req}\n").as_bytes())
            .await
            .unwrap();
        let mode_resp: Value =
            serde_json::from_str(&client_lines.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(mode_resp["result"], json!({}));

        let reloaded = SessionHandle::load_by_id_or_prefix(&sid).unwrap();
        assert_eq!(reloaded.config.model, "claude-opus-5-5");
        assert_eq!(reloaded.config.reasoning_effort, "low");

        // 7. `session/load` reloads existing session
        let load_req = json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "session/load",
            "params": {
                "sessionId": sid,
                "cwd": workdir.to_string_lossy(),
                "mcpServers": []
            }
        });
        client_w
            .write_all(format!("{load_req}\n").as_bytes())
            .await
            .unwrap();
        let load_resp: Value =
            serde_json::from_str(&client_lines.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(load_resp["id"], 6);
        assert_eq!(load_resp["result"], json!({}));

        drop(client_w);
        server_task.await.unwrap();
    }

    #[test]
    fn test_acp_prompt_content_and_mcp_validation() {
        let blocks = json!([
            { "type": "text", "text": "Fix this module" },
            {
                "type": "resource",
                "resource": {
                    "uri": "file:///repo/src/lib.rs",
                    "text": "pub fn add(a: i32, b: i32) -> i32 { a - b }"
                }
            },
            {
                "type": "resource_link",
                "name": "Spec",
                "uri": "https://example.com/spec"
            }
        ]);
        let parsed = extract_prompt_content(Some(&blocks)).unwrap();
        assert!(parsed.text.contains("Fix this module"));
        assert!(parsed.text.contains("file:///repo/src/lib.rs:\npub fn add"));
        assert!(parsed.text.contains("Spec: https://example.com/spec"));
        assert!(parsed.image_data_urls.is_empty());

        let tmp = tempfile::tempdir().unwrap();
        let servers = parse_acp_mcp_servers(
            Some(&json!([
                {
                    "name": "local-stdio",
                    "type": "stdio",
                    "command": "npx",
                    "args": ["-y", "@modelcontextprotocol/server-memory"],
                    "env": [{"name": "NODE_ENV", "value": "production"}]
                }
            ])),
            tmp.path(),
        )
        .unwrap();
        assert_eq!(servers["local-stdio"].command.as_deref(), Some("npx"));
        assert_eq!(
            servers["local-stdio"]
                .env
                .get("NODE_ENV")
                .map(|s| s.as_str()),
            Some("production")
        );
    }

    #[tokio::test]
    async fn test_custom_command_arguments_template_and_skill_expansion() {
        let _guard = test_env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("fh_home");
        std::env::set_var("FREEHAND_HOME", &home);

        // 1. Pure template `$ARGUMENTS` substitution with YAML frontmatter
        let tmpl_with_placeholder = "---\ndescription: Explain module\n---\nPlease explain $ARGUMENTS in concise bullet points.";
        assert_eq!(
            expand_template_arguments(tmpl_with_placeholder, "src/acp.rs"),
            "Please explain src/acp.rs in concise bullet points."
        );

        // 2. Template without `$ARGUMENTS` appends trailing arguments
        let tmpl_no_placeholder = "---\ndescription: Run audit\n---\nAudit security boundaries.";
        assert_eq!(
            expand_template_arguments(tmpl_no_placeholder, "focus on auth.rs"),
            "Audit security boundaries.\n\nfocus on auth.rs"
        );
        assert_eq!(
            expand_template_arguments(tmpl_no_placeholder, "   "),
            "Audit security boundaries."
        );

        // 3. Project `.freehand/commands/<name>.md` + `SKILL.md` + built-in `/review`
        let repo = tmp.path().join("repo");
        fs::create_dir_all(repo.join(".freehand").join("commands")).unwrap();
        fs::write(
            repo.join(".freehand")
                .join("commands")
                .join("deploy-check.md"),
            "---\ndescription: Check deploy readiness\n---\nVerify release target: $ARGUMENTS",
        )
        .unwrap();

        let skill_dir = repo.join(".freehand").join("skills").join("rust-perf");
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: rust-perf\ndescription: Optimize Rust hot loops\n---\nProfile before optimizing.\n",
        )
        .unwrap();

        let expanded_custom = expand_user_slash_command(
            &repo,
            true,
            "/deploy-check staging-eu",
            tui::BUILTIN_TUI_COMMANDS,
        )
        .unwrap();
        assert_eq!(expanded_custom, "Verify release target: staging-eu");

        let expanded_skill = expand_user_slash_command(
            &repo,
            true,
            "/rust-perf parser.rs",
            tui::BUILTIN_TUI_COMMANDS,
        )
        .unwrap();
        assert!(expanded_skill.contains("Use the `rust-perf` skill: read "));
        assert!(expanded_skill.ends_with("\n\nparser.rs"));

        let expanded_review = expand_user_slash_command(
            &repo,
            true,
            "/review check edge cases",
            tui::BUILTIN_TUI_COMMANDS,
        )
        .unwrap();
        assert!(expanded_review.contains("git diff --staged"));
        assert!(expanded_review.ends_with("check edge cases"));
    }

    #[test]
    fn test_at_path_token_detection_and_fuzzy_matching() {
        // Token at start of input
        assert_eq!(
            detect_at_path_token("@src/main", 9),
            Some((0, 9, "src/main".into()))
        );
        // Bare `@` right before cursor opens live file list
        assert_eq!(
            detect_at_path_token("Inspect @", 9),
            Some((8, 9, "".into()))
        );
        // Mid-sentence token before cursor
        let line = "Compare @crates/freehand-cli/src/acp.rs with Python";
        assert_eq!(
            detect_at_path_token(line, 39),
            Some((8, 39, "crates/freehand-cli/src/acp.rs".into()))
        );
        // Preceded by opening paren
        assert_eq!(
            detect_at_path_token("see (@Cargo.toml)", 16),
            Some((5, 16, "Cargo.toml".into()))
        );
        // Email address must NOT trigger `@path` autocomplete
        assert_eq!(detect_at_path_token("contact dev@example.com", 23), None);
        // Cursor after space following token must NOT trigger
        assert_eq!(detect_at_path_token("check @README.md ", 17), None);

        // Fuzzy matching prioritizes basename prefix, then path prefix, then subsequence
        let files = vec![
            "README.md".to_string(),
            "crates/freehand-cli/src/acp.rs".to_string(),
            "crates/freehand-cli/src/main.rs".to_string(),
            "crates/freehand-core/src/agent.rs".to_string(),
        ];
        let matched = fuzzy_match_files(&files, "acp", 5);
        assert_eq!(
            matched.first().map(|s| s.as_str()),
            Some("crates/freehand-cli/src/acp.rs")
        );
    }

    #[test]
    fn cli_rejects_conflicting_session_sources_and_missing_tasks() {
        assert!(Cli::try_parse_from(["freehand", "--json"]).is_err());
        assert!(Cli::try_parse_from(["freehand", "--fork"]).is_err());
        assert!(Cli::try_parse_from(["freehand", "-p", "one", "two"]).is_err());
        assert!(Cli::try_parse_from(["freehand", "-c", "--resume", "id"]).is_err());
        assert!(Cli::try_parse_from(["freehand", "-c", "--fork"]).is_ok());
        assert!(Cli::try_parse_from(["freehand", "--resume", "--fork"]).is_ok());
        assert!(Cli::try_parse_from(["freehand", "-p", "-", "--json"]).is_ok());
        assert!(read_task("   ", io::empty()).is_err());
        assert!(read_task("-", &b" \n"[..]).is_err());
        assert_eq!(read_task("-", " привет\n".as_bytes()).unwrap(), "привет");
    }

    #[test]
    fn session_trashing_requires_an_affirmative_answer() {
        for answer in ["", "\n", "No\n", "yesterday\n"] {
            assert!(!confirmed(answer.as_bytes()).unwrap());
        }
        for answer in ["y\n", " YES \n"] {
            assert!(confirmed(answer.as_bytes()).unwrap());
        }
    }

    #[test]
    fn web_json_launch_never_opens_a_browser() {
        assert!(daemon::should_open_browser(false, false));
        assert!(!daemon::should_open_browser(false, true));
        assert!(!daemon::should_open_browser(true, false));
        assert!(!daemon::should_open_browser(true, true));
    }

    #[test]
    fn status_uses_the_effective_connection_profile() {
        let mut cfg: UserConfig = serde_json::from_value(json!({
            "active_connection": "gateway",
            "connections": {"gateway": {"config": {
                "gateway": {"name": "local"}, "auth": "none",
                "provider": "openai-chat", "model": "local-model", "api_base": "http://127.0.0.1:8000/v1"
            }}}
        })).unwrap();
        assert!(has_default_connection(&cfg));
        assert_eq!(
            configured_defaults(&cfg),
            (
                "openai-chat".into(),
                "local-model".into(),
                "http://127.0.0.1:8000/v1".into()
            )
        );
        set_login_auth(&mut cfg, "api_key");
        let (_, effective) = cfg.effective_connection_config();
        assert_eq!(effective["auth"], "api_key");
        assert!(!effective.contains_key("gateway"));
        assert_eq!(cfg.connections["gateway"]["config"]["auth"], "none");
    }

    #[test]
    fn test_cli_clap_all_subcommands_parse_cleanly() {
        use clap::CommandFactory;
        Cli::command().debug_assert();

        // Default login -> chatgpt
        let c = Cli::try_parse_from(["freehand", "login"]).unwrap();
        match c.command {
            Some(Commands::Login { service, port, .. }) => {
                assert_eq!(service, "chatgpt");
                assert_eq!(port, 1455);
            }
            other => panic!("unexpected: {other:?}"),
        }

        // Cloud login flags
        let c = Cli::try_parse_from([
            "freehand",
            "login",
            "azure",
            "--key",
            "k123",
            "--resource",
            "myres",
            "--deployment",
            "gpt-6.1-sol",
            "--default",
        ])
        .unwrap();
        assert!(matches!(
            c.command,
            Some(Commands::Login {
                make_default: true,
                ..
            })
        ));

        // MCP add with `-- CMD ARGS...`
        let c = Cli::try_parse_from([
            "freehand",
            "mcp",
            "add",
            "mem",
            "--env",
            "FOO=BAR",
            "--persistent",
            "--",
            "npx",
            "-y",
            "@modelcontextprotocol/server-memory",
        ])
        .unwrap();
        match c.command {
            Some(Commands::Mcp {
                action:
                    Some(McpSubcommand::Add {
                        name,
                        argv,
                        persistent,
                        ..
                    }),
            }) => {
                assert_eq!(name, "mem");
                assert!(persistent);
                assert_eq!(
                    argv,
                    vec!["npx", "-y", "@modelcontextprotocol/server-memory"]
                );
            }
            other => panic!("unexpected: {other:?}"),
        }

        // Web --background & hidden --daemon
        assert!(
            Cli::try_parse_from(["freehand", "web", "--background", "--json", "--no-open"]).is_ok()
        );
        assert!(Cli::try_parse_from(["freehand", "web", "--daemon", "--port", "0"]).is_ok());

        // Sessions, trace, models --sync, stats, gc, check, doctor, acp, skills
        assert!(Cli::try_parse_from([
            "freehand", "sessions", "export", "abc", "--html", "-o", "out.html"
        ])
        .is_ok());
        assert!(
            Cli::try_parse_from(["freehand", "trace", "--request", "1", "-o", "req.json"]).is_ok()
        );
        assert!(Cli::try_parse_from(["freehand", "trace", "--verify"]).is_ok());
        assert!(Cli::try_parse_from([
            "freehand",
            "models",
            "--sync",
            "--catalog-url",
            "https://models.dev/api.json"
        ])
        .is_ok());
        assert!(Cli::try_parse_from(["freehand", "stats", "--days", "14", "--by-model"]).is_ok());
        assert!(Cli::try_parse_from(["freehand", "gc", "--days", "30", "--dry-run"]).is_ok());
        assert!(Cli::try_parse_from(["freehand", "check", "openai", "--effort", "low"]).is_ok());
        assert!(Cli::try_parse_from(["freehand", "doctor"]).is_ok());
        assert!(Cli::try_parse_from(["freehand", "acp"]).is_ok());
        assert!(Cli::try_parse_from(["freehand", "skills"]).is_ok());
    }

    #[tokio::test]
    async fn test_acp_prompt_streaming_updates_and_cancel() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use tokio::io::AsyncReadExt;
        use tokio::net::TcpListener;

        let _guard = test_env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", tmp.path().join("fh_acp_stream"));
        let workdir = tmp.path().join("work");
        fs::create_dir_all(&workdir).unwrap();

        // Mock OpenAI Responses SSE server:
        // Call #1 -> reasoning + bash tool call (`echo acp_stream_ok`)
        // Call #2 -> final assistant message (`All done!`)
        // Call #3 -> hangs so `session/cancel` cancels it cleanly!
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let call_num = Arc::new(AtomicUsize::new(0));
        let call_num_bg = Arc::clone(&call_num);

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let call_counter = Arc::clone(&call_num_bg);
                tokio::spawn(async move {
                    let mut req_buf = vec![0u8; 32_768];
                    let _ = sock.read(&mut req_buf).await;
                    let req_str = String::from_utf8_lossy(&req_buf);
                    if req_str.starts_with("GET ") {
                        // WebSocket upgrade probe -> return 404 so Agent falls back to HTTP SSE cleanly
                        let _ = sock
                            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                            .await;
                        return;
                    }
                    let n = call_counter.fetch_add(1, Ordering::SeqCst) + 1;

                    if n == 1 {
                        let sse = concat!(
                            "data: {\"type\":\"response.reasoning_summary_text.delta\",\"delta\":\"Thinking step\"}\n\n",
                            "data: {\"type\":\"response.completed\",\"response\":{\"output\":[",
                            "{\"type\":\"reasoning\",\"id\":\"rs_1\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"Thinking step\"}]},",
                            "{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_acp_1\",\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"echo acp_stream_ok\\\",\\\"description\\\":\\\"Echo test\\\"}\"}",
                            "],\"usage\":{\"input_tokens\":50,\"output_tokens\":20}}}\n\n"
                        );
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            sse.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        let _ = sock.write_all(sse.as_bytes()).await;
                    } else if n == 2 {
                        let sse = concat!(
                            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"All done!\"}\n\n",
                            "data: {\"type\":\"response.completed\",\"response\":{\"output\":[",
                            "{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"All done!\"}]}",
                            "],\"usage\":{\"input_tokens\":80,\"output_tokens\":10}}}\n\n"
                        );
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            sse.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        let _ = sock.write_all(sse.as_bytes()).await;
                    } else {
                        // Slow response for cancellation test
                        let _ = sock
                            .write_all(
                                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
                            )
                            .await;
                        tokio::time::sleep(std::time::Duration::from_secs(30)).await;
                    }
                });
            }
        });

        let (mut client_w, server_r) = tokio::io::duplex(131_072);
        let (server_w, client_r) = tokio::io::duplex(131_072);
        let mut client_lines = BufReader::new(client_r).lines();

        let overrides = AcpSessionOverrides {
            provider: Some("openai-responses".into()),
            api_base: Some(format!("http://127.0.0.1:{port}/v1")),
            model: Some("gpt-6.1-sol".into()),
            ..Default::default()
        };
        let server_task = tokio::spawn(async move {
            run_acp_stream(BufReader::new(server_r), server_w, overrides)
                .await
                .unwrap();
        });

        // Initialize + session/new
        client_w
            .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":1}}\n")
            .await
            .unwrap();
        let _ = client_lines.next_line().await.unwrap().unwrap();

        let new_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/new",
            "params": { "cwd": workdir.to_string_lossy() }
        });
        client_w
            .write_all(format!("{new_req}\n").as_bytes())
            .await
            .unwrap();
        let new_resp: Value =
            serde_json::from_str(&client_lines.next_line().await.unwrap().unwrap()).unwrap();
        let sid = new_resp["result"]["sessionId"]
            .as_str()
            .unwrap()
            .to_string();

        // Run prompt #1 and collect streaming session/update notifications until id=10 completes
        let prompt_req = json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "session/prompt",
            "params": {
                "sessionId": sid,
                "prompt": [{ "type": "text", "text": "Run echo test" }]
            }
        });
        client_w
            .write_all(format!("{prompt_req}\n").as_bytes())
            .await
            .unwrap();

        let mut saw_thought = false;
        let mut saw_tool_call = false;
        let mut saw_tool_completed = false;
        let mut saw_message = false;

        loop {
            let line = client_lines.next_line().await.unwrap().unwrap();
            let v: Value = serde_json::from_str(&line).unwrap();
            if v.get("method").and_then(|m| m.as_str()) == Some("session/update") {
                let upd = &v["params"]["update"];
                match upd["sessionUpdate"].as_str().unwrap_or("") {
                    "agent_thought_chunk" => saw_thought = true,
                    "tool_call" => {
                        assert_eq!(upd["kind"], "execute");
                        assert_eq!(upd["status"], "in_progress");
                        saw_tool_call = true;
                    }
                    "tool_call_update" => {
                        if upd["status"] == "completed" {
                            let txt = upd["content"][0]["content"]["text"].as_str().unwrap_or("");
                            if txt.contains("acp_stream_ok") {
                                saw_tool_completed = true;
                            }
                        }
                    }
                    "agent_message_chunk"
                        if upd["content"]["text"]
                            .as_str()
                            .is_some_and(|text| text.contains("All done!")) =>
                    {
                        saw_message = true;
                    }
                    _ => {}
                }
            } else if v.get("id") == Some(&json!(10)) {
                assert_eq!(v["result"]["stopReason"], "end_turn");
                break;
            }
        }

        assert!(saw_thought, "expected agent_thought_chunk");
        assert!(saw_tool_call, "expected tool_call");
        assert!(saw_tool_completed, "expected completed tool_call_update");
        assert!(saw_message, "expected agent_message_chunk");

        // Now start slow prompt #2 and send `session/cancel` notification -> must return `stopReason: "cancelled"`!
        let slow_req = json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "session/prompt",
            "params": {
                "sessionId": sid,
                "prompt": [{ "type": "text", "text": "Slow turn" }]
            }
        });
        client_w
            .write_all(format!("{slow_req}\n").as_bytes())
            .await
            .unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(120)).await;

        let cancel_notif = json!({
            "jsonrpc": "2.0",
            "method": "session/cancel",
            "params": { "sessionId": sid }
        });
        client_w
            .write_all(format!("{cancel_notif}\n").as_bytes())
            .await
            .unwrap();

        loop {
            let line = client_lines.next_line().await.unwrap().unwrap();
            let v: Value = serde_json::from_str(&line).unwrap();
            if v.get("id") == Some(&json!(11)) {
                assert_eq!(v["result"]["stopReason"], "cancelled");
                break;
            }
        }

        drop(client_w);
        server_task.await.unwrap();
    }
}
