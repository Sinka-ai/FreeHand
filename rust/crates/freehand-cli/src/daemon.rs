use anyhow::{bail, Context, Result};
use freehand_core::config::{ensure_dir_0700, freehand_home, write_atomic_0600};
use freehand_core::VERSION;
use freehand_web::{start_web_server, RunningWebServer, WebServerOptions};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::{self, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command as StdCommand, Stdio};
use std::time::{Duration, Instant};

const DEFAULT_IDLE_TIMEOUT_S: f64 = 600.0;
const START_TIMEOUT_S: u64 = 45;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonState {
    pub url: String,
    pub token: String,
    pub pid: u32,
    pub build: String,
    pub version: String,
    pub started: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnsureDaemonOutcome {
    pub url: String,
    pub version: String,
    pub reused: bool,
    pub stale: bool,
}

pub fn daemon_state_path() -> PathBuf {
    freehand_home().join("web.json")
}

pub fn compute_build_id() -> String {
    if let Ok(explicit) = std::env::var("FREEHAND_WEB_BUILD") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    let mut hasher = Sha256::new();
    hasher.update(VERSION.as_bytes());
    if let Ok(exe_path) = std::env::current_exe() {
        if let Ok(mut file) = fs::File::open(&exe_path) {
            let mut buf = [0u8; 65_536];
            while let Ok(n) = file.read(&mut buf) {
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
            }
        }
    }
    let hex_digest = hex::encode(hasher.finalize());
    hex_digest[..16].to_string()
}

pub fn read_daemon_state() -> Option<DaemonState> {
    let raw = fs::read_to_string(daemon_state_path()).ok()?;
    let st: DaemonState = serde_json::from_str(&raw).ok()?;
    if st.url.trim().is_empty() || st.token.trim().is_empty() {
        return None;
    }
    Some(st)
}

fn base_url_from_state(state: &DaemonState) -> String {
    state
        .url
        .split("/?")
        .next()
        .unwrap_or(&state.url)
        .trim_end_matches('/')
        .to_string()
}

fn daemon_http_client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .timeout(Duration::from_secs(3))
        .connect_timeout(Duration::from_secs(2))
        .no_proxy()
        .build()?)
}

pub async fn ping_daemon(client: &reqwest::Client, state: &DaemonState) -> Option<Value> {
    let url = format!("{}/api/ping", base_url_from_state(state));
    let resp = client
        .get(&url)
        .bearer_auth(&state.token)
        .header("Accept", "application/json")
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    resp.json::<Value>().await.ok()
}

async fn request_shutdown(client: &reqwest::Client, state: &DaemonState) -> Option<u16> {
    let url = format!("{}/api/shutdown", base_url_from_state(state));
    let resp = client
        .post(&url)
        .bearer_auth(&state.token)
        .header("Content-Type", "application/json")
        .json(&json!({}))
        .send()
        .await
        .ok()?;
    Some(resp.status().as_u16())
}

fn open_rotated_log_0600() -> Result<(PathBuf, fs::File)> {
    let home = freehand_home();
    ensure_dir_0700(&home)?;
    let log_path = home.join("web.log");
    if let Ok(meta) = fs::metadata(&log_path) {
        if meta.len() > 5_000_000 {
            let _ = fs::rename(&log_path, home.join("web.log.1"));
        }
    }
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts
        .open(&log_path)
        .with_context(|| format!("failed opening {}", log_path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&log_path, fs::Permissions::from_mode(0o600));
    }
    Ok((log_path, file))
}

fn spawn_detached_daemon(cwd: &Path, port: u16) -> Result<PathBuf> {
    let (log_path, log_out) = open_rotated_log_0600()?;
    let log_err = log_out.try_clone()?;
    let exe = std::env::current_exe().context("failed resolving current freehand binary path")?;

    let mut cmd = StdCommand::new(exe);
    cmd.args(["web", "--daemon", "--port", &port.to_string()])
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_out))
        .stderr(Stdio::from(log_err));

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        unsafe {
            cmd.pre_exec(|| {
                libc::setsid();
                Ok(())
            });
        }
    }

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        cmd.creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP);
    }

    cmd.spawn()
        .context("failed spawning detached background web daemon")?;
    Ok(log_path)
}

/// Ensures a background web daemon is running (`freehand web --background`), reusing an alive
/// matching server, replacing an idle stale one, or spawning a detached `--daemon` process.
pub async fn ensure_background_web(
    cwd: &Path,
    port: u16,
    no_open: bool,
    json_out: bool,
) -> Result<EnsureDaemonOutcome> {
    let client = daemon_http_client()?;
    let current_build = compute_build_id();
    let mut retired_pid: Option<u32> = None;

    if let Some(existing) = read_daemon_state() {
        if let Some(ping) = ping_daemon(&client, &existing).await {
            let ping_version = ping
                .get("version")
                .and_then(|v| v.as_str())
                .unwrap_or(&existing.version)
                .to_string();
            let port_matches =
                port == 0 || existing.url.contains(&format!("127.0.0.1:{port}/"));
            let same_version_and_build =
                ping_version == VERSION && existing.build == current_build && port_matches;

            if same_version_and_build {
                let outcome = EnsureDaemonOutcome {
                    url: existing.url.clone(),
                    version: VERSION.to_string(),
                    reused: true,
                    stale: false,
                };
                report_and_maybe_open(&outcome, no_open, json_out)?;
                return Ok(outcome);
            }

            let busy = ping
                .get("busy")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if busy {
                let outcome = EnsureDaemonOutcome {
                    url: existing.url.clone(),
                    version: ping_version,
                    reused: true,
                    stale: true,
                };
                report_and_maybe_open(&outcome, no_open, json_out)?;
                return Ok(outcome);
            }

            // Stale & idle: request graceful shutdown
            retired_pid = Some(existing.pid);
            if let Some(status) = request_shutdown(&client, &existing).await {
                if status == 409 {
                    // A turn started right after our ping; keep running daemon rather than cutting it
                    let outcome = EnsureDaemonOutcome {
                        url: existing.url.clone(),
                        version: ping_version,
                        reused: true,
                        stale: true,
                    };
                    report_and_maybe_open(&outcome, no_open, json_out)?;
                    return Ok(outcome);
                }
            }

            let shutdown_deadline = Instant::now() + Duration::from_secs(10);
            while Instant::now() < shutdown_deadline {
                if ping_daemon(&client, &existing).await.is_none() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
    }

    let log_path = spawn_detached_daemon(cwd, port)?;
    let start_deadline = Instant::now() + Duration::from_secs(START_TIMEOUT_S);

    while Instant::now() < start_deadline {
        if let Some(state) = read_daemon_state() {
            let not_retired = retired_pid.map(|old| state.pid != old).unwrap_or(true);
            if not_retired
                && state.version == VERSION
                && state.build == current_build
                && ping_daemon(&client, &state).await.is_some()
            {
                let outcome = EnsureDaemonOutcome {
                    url: state.url,
                    version: VERSION.to_string(),
                    reused: false,
                    stale: false,
                };
                report_and_maybe_open(&outcome, no_open, json_out)?;
                return Ok(outcome);
            }
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    let mut detail = String::new();
    if let Ok(raw_log) = fs::read_to_string(&log_path) {
        let tail: Vec<&str> = raw_log
            .lines()
            .rev()
            .take(5)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        if !tail.is_empty() {
            detail = format!(": {}", tail.join(" | "));
        }
    }
    bail!(
        "the background web server did not start within {}s; see {}{}",
        START_TIMEOUT_S,
        log_path.display(),
        detail
    )
}

fn report_and_maybe_open(
    outcome: &EnsureDaemonOutcome,
    no_open: bool,
    json_out: bool,
) -> Result<()> {
    if !no_open && !json_out {
        let _ = open::that(&outcome.url);
    } else if !no_open && json_out {
        // When --background is invoked with --json and without --no-open, only open if explicitly interactive;
        // desktop launchers pass --json --no-open or --background --json. Keep --no-open honored strictly:
        let _ = open::that(&outcome.url);
    }

    if json_out {
        println!("{}", serde_json::to_string(outcome)?);
    } else {
        let status = if outcome.reused && outcome.stale {
            "reused busy older daemon"
        } else if outcome.reused {
            "reused running daemon"
        } else {
            "started background daemon"
        };
        println!(
            "Freehand Web v{} ({status}) listening on:\n  {}",
            outcome.version, outcome.url
        );
    }
    Ok(())
}

fn remove_own_daemon_state() {
    let my_pid = std::process::id();
    if let Some(cur) = read_daemon_state() {
        if cur.pid == my_pid {
            let _ = fs::remove_file(daemon_state_path());
        }
    }
}

/// Entrypoint for hidden `freehand web --daemon`: binds server in background mode, writes
/// `~/.freehand/web.json` (`0600`), watches idle timeout (`FREEHAND_WEB_IDLE_S`, default 600s),
/// and cleans up `web.json` on exit.
pub async fn run_web_daemon(cwd: PathBuf, port: u16) -> Result<()> {
    let srv = start_web_server(WebServerOptions {
        port,
        cwd,
        token: None,
        background_mode: true,
        desktop: None,
    })
    .await?;

    let state_doc = DaemonState {
        url: srv.url.clone(),
        token: srv.token.clone(),
        pid: std::process::id(),
        build: compute_build_id(),
        version: VERSION.to_string(),
        started: srv.state.started_at,
    };
    write_atomic_0600(&daemon_state_path(), &serde_json::to_vec_pretty(&state_doc)?)?;

    let idle_limit_s: f64 = std::env::var("FREEHAND_WEB_IDLE_S")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|&v| v > 0.0)
        .unwrap_or(DEFAULT_IDLE_TIMEOUT_S);

    let poll_interval = Duration::from_secs_f64((idle_limit_s / 4.0).clamp(0.05, 15.0));
    let watch_state = srv.state.clone();
    tokio::spawn(async move {
        let mut idle_since = Instant::now();
        loop {
            tokio::time::sleep(poll_interval).await;
            let active = watch_state.hub.any_busy() || watch_state.terminals.count() > 0;
            if active {
                idle_since = Instant::now();
            } else if idle_since.elapsed().as_secs_f64() >= idle_limit_s {
                RunningWebServer::shutdown_state(&watch_state);
                break;
            }
        }
    });

    let sig_state = srv.state.clone();
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let term_state = srv.state.clone();
        if let Ok(mut sigterm) = signal(SignalKind::terminate()) {
            tokio::spawn(async move {
                sigterm.recv().await;
                RunningWebServer::shutdown_state(&term_state);
            });
        }
    }

    tokio::select! {
        _ = tokio::signal::ctrl_c() => {
            RunningWebServer::shutdown_state(&sig_state);
        }
        res = srv.wait() => {
            let _ = res;
        }
    }

    remove_own_daemon_state();
    Ok(())
}
