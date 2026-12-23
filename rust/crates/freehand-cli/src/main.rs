mod headless;
mod tui;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use freehand_core::auth::{
    list_credential_statuses, remove_service_credential, save_service_api_key, AuthStore,
};
use freehand_core::config::{
    default_model_for_provider, find_service, freehand_home, UserConfig, SERVICES,
};
use freehand_core::session::{
    list_all_sessions, trash_session, CreateSessionOpts, SessionHandle,
};
use freehand_core::VERSION;
use freehand_web::{start_web_server, WebServerOptions};
use serde_json::json;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::Command;

#[derive(Parser, Debug)]
#[command(
    name = "freehand",
    version = VERSION,
    about = "Freehand (Rust Rewrite): An agent harness that leaves the decisions to the model."
)]
struct Cli {
    /// Run headlessly: activity on stderr, final summary on stdout (`-p -` reads stdin)
    #[arg(short = 'p', long = "print")]
    print_task: Option<String>,

    /// With `-p`, emit NDJSON structured events on stdout
    #[arg(long)]
    json: bool,

    /// Continue most recent session in current working directory
    #[arg(short = 'c', long = "continue")]
    continue_last: bool,

    /// Resume a specific session by ID or prefix
    #[arg(long)]
    resume: Option<String>,

    /// Fork/branch a resumed session into a new copy
    #[arg(long = "fork", visible_alias = "fork-session")]
    fork: bool,

    /// Override model for this session
    #[arg(long)]
    model: Option<String>,

    /// Override reasoning effort (`none`, `low`, `medium`, `high`, `xhigh`, `max`)
    #[arg(long)]
    effort: Option<String>,

    /// Override provider (`openai-responses`, `openai-chat`, `anthropic`)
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
    /// Launch the local Web UI server (`127.0.0.1`) serving Freehand's browser interface
    Web {
        /// Port to bind on 127.0.0.1 (0 picks an ephemeral free port)
        #[arg(long, default_value_t = 0)]
        port: u16,
        /// Do not open the system browser automatically
        #[arg(long = "no-open")]
        no_open: bool,
        /// Print startup connection info as JSON
        #[arg(long)]
        json: bool,
    },
    /// Save an API key for a service (`openai`, `anthropic`, `openrouter`, `gemini`, `deepseek`, `xai`, `groq`, `mistral`)
    Login {
        #[arg(default_value = "openai")]
        service: String,
        /// Provide API key non-interactively (otherwise reads from terminal prompt)
        #[arg(long)]
        key: Option<String>,
        /// Custom env var name
        #[arg(long = "key-env")]
        key_env: Option<String>,
    },
    /// Remove stored credentials for a service
    Logout {
        #[arg(default_value = "chatgpt")]
        service: String,
    },
    /// Display configured credentials, active provider, and default model
    Status,
    /// List curated models for a provider
    Models {
        #[arg(long)]
        provider: Option<String>,
    },
    /// List or remove local sessions
    Sessions {
        /// Action: `list` or `rm`
        #[arg(default_value = "list")]
        action: String,
        /// Session ID (for `rm`)
        id: Option<String>,
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Run zero-cost offline environment & security self-check
    Doctor,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    if let Some(sub) = cli.command {
        return handle_subcommand(sub).await;
    }

    let is_headless = cli.print_task.is_some();
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));

    let mut session = if let Some(ref sid) = cli.resume {
        SessionHandle::load_by_id_or_prefix(sid)?
    } else if cli.continue_last {
        SessionHandle::latest_for_cwd(&cwd)?
    } else {
        SessionHandle::create(CreateSessionOpts {
            cwd: Some(cwd),
            no_project: false,
            interactive: !is_headless,
            web: false,
            provider: cli.provider.clone(),
            model: cli.model.clone(),
            api_base: cli.api_base.clone(),
            api_key_env: cli.api_key_env.clone(),
            effort: cli.effort.clone(),
        })?
    };

    if cli.fork && (cli.resume.is_some() || cli.continue_last) {
        session = session.fork()?;
    }

    if let Some(m) = &cli.model {
        session.config.model = m.clone();
        let _ = session.save_config();
    }
    if let Some(e) = &cli.effort {
        session.config.reasoning_effort = e.clone();
        let _ = session.save_config();
    }

    if let Some(raw_task) = cli.print_task {
        let task = if raw_task == "-" {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            buf
        } else {
            raw_task
        };
        let code = headless::run_headless(session, task, cli.json).await?;
        if code != 0 {
            std::process::exit(code);
        }
        return Ok(());
    }

    tui::run_interactive_tui(session, cli.first_message).await
}

async fn handle_subcommand(cmd: Commands) -> Result<()> {
    match cmd {
        Commands::Web {
            port,
            no_open,
            json: json_out,
        } => {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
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

            if !no_open {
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
            Ok(())
        }
        Commands::Login {
            service,
            key,
            key_env,
        } => {
            let target = key_env.as_deref().unwrap_or(&service);
            let secret = match key {
                Some(k) => k,
                None => {
                    print!("Enter API key for '{target}': ");
                    io::stdout().flush()?;
                    let mut line = String::new();
                    io::stdin().read_line(&mut line)?;
                    line.trim().to_string()
                }
            };
            if secret.is_empty() {
                bail!("API key cannot be empty.");
            }
            let saved_var = save_service_api_key(target, &secret)?;
            if let Some(preset) = find_service(&service) {
                let mut cfg = UserConfig::load();
                cfg.provider = Some(preset.provider.into());
                cfg.api_base = Some(preset.api_base.into());
                cfg.api_key_env = preset.api_key_env.map(|s| s.into());
                cfg.model = Some(preset.default_model.into());
                cfg.save()?;
            }
            println!(
                "Saved {} in {} (0600).",
                saved_var,
                AuthStore::path().display()
            );
            Ok(())
        }
        Commands::Logout { service } => {
            remove_service_credential(&service)?;
            println!("Removed stored credentials for '{service}'.");
            Ok(())
        }
        Commands::Status => {
            let cfg = UserConfig::load();
            let provider = cfg
                .provider
                .unwrap_or_else(|| "openai-responses".into());
            let model = cfg
                .model
                .unwrap_or_else(|| default_model_for_provider(&provider).into());
            println!("Freehand v{VERSION} (Rust)");
            println!("Home:     {}", freehand_home().display());
            println!("Provider: {provider}");
            println!("Model:    {model}");
            println!("\nCredentials:");
            for item in list_credential_statuses() {
                let mark = if item.present { "✓" } else { "·" };
                let src = if item.present {
                    format!(" [{}]", item.source)
                } else {
                    String::new()
                };
                println!("  {mark} {:<20} {:<22}{src}", item.name, item.label);
            }
            Ok(())
        }
        Commands::Models { provider } => {
            let p = provider.unwrap_or_else(|| {
                UserConfig::load()
                    .provider
                    .unwrap_or_else(|| "openai-responses".into())
            });
            println!("Preset services & default models (active provider: {p}):");
            for svc in SERVICES {
                println!(
                    "  {:<12} {:<18} default: {}",
                    svc.id, svc.provider, svc.default_model
                );
            }
            Ok(())
        }
        Commands::Sessions { action, id, limit } => {
            if action == "rm" {
                let Some(sid) = id else {
                    bail!("Usage: freehand sessions rm <SESSION_ID>");
                };
                trash_session(&sid)?;
                println!("Moved session {sid} to trash.");
                return Ok(());
            }
            let sessions = list_all_sessions();
            if sessions.is_empty() {
                println!("No sessions in {}.", freehand_home().join("sessions").display());
                return Ok(());
            }
            println!(
                "{:<24} {:<18} {:<6} {}",
                "SESSION ID", "MODEL", "TURNS", "TITLE"
            );
            for s in sessions.into_iter().take(limit) {
                let title = if s.record.title.is_empty() {
                    "(untitled)"
                } else {
                    &s.record.title
                };
                println!(
                    "{:<24} {:<18} {:<6} {}",
                    s.id, s.config.model, s.meta.turn, title
                );
            }
            Ok(())
        }
        Commands::Doctor => {
            println!("Freehand Doctor — v{VERSION} (Rust native)");
            let bash_ok = Command::new("bash")
                .args(["-c", "echo ok"])
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            let git_ok = Command::new("git")
                .arg("--version")
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            let creds = list_credential_statuses();
            let any_cred = creds.iter().any(|c| c.present);

            println!(
                "  [{}] bash shell available",
                if bash_ok { "OK" } else { "FAIL" }
            );
            println!(
                "  [{}] git available (for /undo shadow snapshots)",
                if git_ok { "OK" } else { "FAIL" }
            );
            println!(
                "  [{}] home directory: {}",
                "OK",
                freehand_home().display()
            );
            println!(
                "  [{}] model credentials ({})",
                if any_cred { "OK" } else { "WARN" },
                if any_cred {
                    "configured"
                } else {
                    "none found; run `freehand login` or set $OPENAI_API_KEY / $ANTHROPIC_API_KEY"
                }
            );
            Ok(())
        }
    }
}
