use crate::config::{SessionConfig, UserConfig};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;
use tokio::process::Command;

pub const DEFAULT_HOOK_TIMEOUT_S: f64 = 30.0;
pub const MAX_HOOK_TIMEOUT_S: f64 = 120.0;
const MAX_HOOK_STREAM_BYTES: usize = 64 * 1024;
const MAX_REASON_CHARS: usize = 1000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HookSpec {
    pub command: String,
    pub timeout_s: f64,
}

#[derive(Debug, Clone)]
pub struct HookRunResult {
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub timed_out: bool,
}

fn clamp_timeout(raw: Option<&Value>, default_s: f64) -> f64 {
    let val = raw
        .and_then(|v| v.as_f64().or_else(|| v.as_i64().map(|i| i as f64)))
        .unwrap_or(default_s);
    val.clamp(1.0, MAX_HOOK_TIMEOUT_S)
}

fn parse_hook_entries_from_map(hooks_obj: &Map<String, Value>, event: &str) -> Vec<HookSpec> {
    let Some(entries_val) = hooks_obj.get(event) else {
        return Vec::new();
    };
    let list: Vec<&Value> = match entries_val {
        Value::Array(arr) => arr.iter().collect(),
        single @ (Value::String(_) | Value::Object(_)) => vec![single],
        _ => return Vec::new(),
    };

    let mut out = Vec::new();
    for item in list {
        match item {
            Value::String(s) if !s.trim().is_empty() => {
                out.push(HookSpec {
                    command: s.trim().to_string(),
                    timeout_s: DEFAULT_HOOK_TIMEOUT_S,
                });
            }
            Value::Object(obj) => {
                if let Some(cmd) = obj.get("command").and_then(|c| c.as_str()) {
                    if !cmd.trim().is_empty() {
                        out.push(HookSpec {
                            command: cmd.trim().to_string(),
                            timeout_s: clamp_timeout(obj.get("timeout_s"), DEFAULT_HOOK_TIMEOUT_S),
                        });
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Collects configured lifecycle hooks for `event` from global `~/.freehand/config.json`
/// and optional session `config.json` (also lives under `~/.freehand/sessions/<id>/config.json`, never in repo).
/// For `"turn_end"`, also checks `"post_turn"` for full parity with Python `hooks.py`.
pub fn configured_hooks(
    event: &str,
    user_cfg: &UserConfig,
    session_cfg: Option<&SessionConfig>,
) -> Vec<HookSpec> {
    let mut specs = Vec::new();
    let event_names: &[&str] = if event == "turn_end" || event == "post_turn" {
        &["turn_end", "post_turn"]
    } else {
        std::slice::from_ref(&event)
    };

    if let Some(hooks_obj) = user_cfg.extra.get("hooks").and_then(|v| v.as_object()) {
        for ev in event_names {
            specs.extend(parse_hook_entries_from_map(hooks_obj, ev));
        }
    }
    if let Some(scfg) = session_cfg {
        if let Some(hooks_obj) = scfg.extra.get("hooks").and_then(|v| v.as_object()) {
            for ev in event_names {
                for cand in parse_hook_entries_from_map(hooks_obj, ev) {
                    if !specs.iter().any(|s| s.command == cand.command) {
                        specs.push(cand);
                    }
                }
            }
        }
    }
    specs
}

fn read_temp_file_capped(file: &mut std::fs::File, trim: bool) -> String {
    if file.seek(SeekFrom::Start(0)).is_err() {
        return String::new();
    }
    let mut buf = vec![0u8; MAX_HOOK_STREAM_BYTES];
    let Ok(n) = file.read(&mut buf) else {
        return String::new();
    };
    let s = String::from_utf8_lossy(&buf[..n]).to_string();
    if trim {
        s.trim().to_string()
    } else {
        s
    }
}

/// Runs one shell hook command with `payload` serialized as JSON on `stdin`, using temporary files
/// (not pipes) for stdio so background processes spawned by a hook never block EOF.
pub async fn run_single_hook(
    spec: &HookSpec,
    payload: &Value,
    cwd: Option<&Path>,
) -> std::io::Result<HookRunResult> {
    let mut stdin_file = tempfile::tempfile()?;
    let mut stdout_file = tempfile::tempfile()?;
    let mut stderr_file = tempfile::tempfile()?;

    let mut body = serde_json::to_vec(payload).unwrap_or_else(|_| b"{}".to_vec());
    body.push(b'\n');
    stdin_file.write_all(&body)?;
    stdin_file.flush()?;
    stdin_file.seek(SeekFrom::Start(0))?;

    let stdout_child = stdout_file.try_clone()?;
    let stderr_child = stderr_file.try_clone()?;

    let shell_bin = std::env::var("FREEHAND_BASH").unwrap_or_else(|_| "bash".to_string());
    let mut cmd = Command::new(&shell_bin);
    cmd.arg("-lc")
        .arg(&spec.command)
        .stdin(Stdio::from(stdin_file))
        .stdout(Stdio::from(stdout_child))
        .stderr(Stdio::from(stderr_child));

    if let Some(dir) = cwd {
        if dir.is_dir() {
            cmd.current_dir(dir);
        }
    }

    #[cfg(unix)]
    {
        cmd.process_group(0);
    }

    let mut child = cmd.spawn()?;
    let child_pid = child.id();

    let timeout_dur = Duration::from_secs_f64(spec.timeout_s.clamp(1.0, MAX_HOOK_TIMEOUT_S));
    let mut timed_out = false;
    let mut exit_code = None;

    match tokio::time::timeout(timeout_dur, child.wait()).await {
        Ok(Ok(status)) => {
            exit_code = status.code();
        }
        Ok(Err(e)) => return Err(e),
        Err(_) => {
            timed_out = true;
            #[cfg(unix)]
            if let Some(p) = child_pid {
                unsafe {
                    let _ = libc::killpg(p as libc::pid_t, libc::SIGKILL);
                }
            }
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
    }

    let stdout = read_temp_file_capped(&mut stdout_file, false);
    let stderr = read_temp_file_capped(&mut stderr_file, true);

    Ok(HookRunResult {
        exit_code,
        stdout,
        stderr,
        timed_out,
    })
}

/// Runs all hooks for `event`. When `blocking` is true (e.g. `pre_bash`), the first hook that exits
/// non-zero, times out, or fails to launch halts execution and returns `Some(reason)`.
pub async fn run_hook_event(
    event: &str,
    payload_fields: Value,
    cwd: Option<&Path>,
    user_cfg: &UserConfig,
    session_cfg: Option<&SessionConfig>,
    blocking: bool,
) -> Option<String> {
    let specs = configured_hooks(event, user_cfg, session_cfg);
    if specs.is_empty() {
        return None;
    }

    let mut full_obj = match payload_fields {
        Value::Object(m) => m,
        _ => Map::new(),
    };
    full_obj.insert("event".into(), json!(event));
    let payload = Value::Object(full_obj);

    for spec in &specs {
        match run_single_hook(spec, &payload, cwd).await {
            Ok(res) if res.timed_out => {
                if blocking {
                    return Some(format!("hook timed out after {:.0}s", spec.timeout_s));
                }
            }
            Ok(res) => {
                let code = res.exit_code.unwrap_or(-1);
                if blocking && code != 0 {
                    let raw_reason = if !res.stderr.is_empty() {
                        res.stderr
                    } else {
                        res.stdout.trim().to_string()
                    };
                    let reason: String = raw_reason.chars().take(MAX_REASON_CHARS).collect();
                    if reason.is_empty() {
                        return Some(format!("hook exited with status {code}"));
                    }
                    return Some(reason);
                }
            }
            Err(err) => {
                if blocking {
                    return Some(format!("hook could not run ({err})"));
                }
            }
        }
    }
    None
}

/// Runs `pre_bash` hooks. Returns `Some(refusal_reason)` if any hook vetoes the command (non-zero exit).
pub async fn run_pre_bash_hooks(
    user_cfg: &UserConfig,
    session_cfg: &SessionConfig,
    session_id: &str,
    cwd: &Path,
    command: &str,
) -> Option<String> {
    run_hook_event(
        "pre_bash",
        json!({
            "session": session_id,
            "cwd": cwd.to_string_lossy(),
            "command": command,
        }),
        Some(cwd),
        user_cfg,
        Some(session_cfg),
        true,
    )
    .await
}

/// Runs observational `post_bash` hooks.
pub async fn run_post_bash_hooks(
    user_cfg: &UserConfig,
    session_cfg: &SessionConfig,
    session_id: &str,
    cwd: &Path,
    command: &str,
    exit_code: i32,
    duration_s: f64,
) {
    let _ = run_hook_event(
        "post_bash",
        json!({
            "session": session_id,
            "cwd": cwd.to_string_lossy(),
            "command": command,
            "exit_code": exit_code,
            "duration_s": (duration_s * 1000.0).round() / 1000.0,
        }),
        Some(cwd),
        user_cfg,
        Some(session_cfg),
        false,
    )
    .await;
}

/// Runs observational `turn_end` (and `post_turn`) hooks at the completion of a turn.
#[allow(clippy::too_many_arguments)]
pub async fn run_turn_end_hooks(
    user_cfg: &UserConfig,
    session_cfg: &SessionConfig,
    session_id: &str,
    cwd: &Path,
    status: &str,
    turn: u64,
    summary: &str,
    elapsed_s: f64,
) {
    let _ = run_hook_event(
        "turn_end",
        json!({
            "session": session_id,
            "cwd": cwd.to_string_lossy(),
            "status": status,
            "turn": turn,
            "summary": summary,
            "elapsed_s": (elapsed_s * 1000.0).round() / 1000.0,
        }),
        Some(cwd),
        user_cfg,
        Some(session_cfg),
        false,
    )
    .await;
}
