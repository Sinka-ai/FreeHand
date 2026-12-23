use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::process::Command;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Builds the exact Freehand single-tool `bash` specification.
pub fn bash_tool_spec(user: &str, interactive: bool) -> Value {
    let desc = format!(
        "Run a bash command (bash -lc) as {user} in the workdir from config.json. \
         Returns combined stdout+stderr and the exit code; the process group is killed after timeout_s seconds \
         (default from config.json). For a job that should keep running, start it detached and log to a file: \
         nohup CMD > LOG 2>&1 &  then read LOG later."
    );
    if interactive {
        json!({
            "type": "function",
            "name": "bash",
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {
                    "command": { "type": "string" },
                    "description": {
                        "type": "string",
                        "description": "Required: a clear, concise description of what this command does, in active voice and in the person's language."
                    },
                    "timeout_s": {
                        "type": "integer",
                        "description": "seconds before the command is killed"
                    }
                },
                "required": ["command", "description"],
                "additionalProperties": false
            }
        })
    } else {
        json!({
            "type": "function",
            "name": "bash",
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {
                    "command": { "type": "string" },
                    "timeout_s": {
                        "type": "integer",
                        "description": "seconds before the command is killed"
                    }
                },
                "required": ["command"],
                "additionalProperties": false
            }
        })
    }
}

#[derive(Debug, Clone)]
pub struct BashArgs {
    pub command: String,
    pub description: Option<String>,
    pub timeout_s: u64,
}

pub fn parse_bash_args(raw_json: &str, default_timeout_s: u64) -> Result<BashArgs> {
    let v: Value = serde_json::from_str(raw_json)
        .with_context(|| format!("invalid JSON arguments for bash tool: {raw_json}"))?;
    let command = v
        .get("command")
        .and_then(|c| c.as_str())
        .ok_or_else(|| anyhow::anyhow!("missing required string field 'command'"))?
        .to_string();
    let description = v
        .get("description")
        .and_then(|d| d.as_str())
        .map(|s| s.to_string());
    let timeout_s = match v.get("timeout_s") {
        Some(val) if !val.is_null() => {
            let n = val
                .as_i64()
                .or_else(|| val.as_f64().map(|f| f as i64))
                .ok_or_else(|| anyhow::anyhow!("'timeout_s' must be an integer"))?;
            if !(1..=86_400).contains(&n) {
                anyhow::bail!("'timeout_s' must be between 1 and 86400 seconds");
            }
            n as u64
        }
        _ => default_timeout_s.clamp(1, 86_400),
    };
    Ok(BashArgs {
        command,
        description,
        timeout_s,
    })
}

#[derive(Debug, Clone)]
pub struct BashOutcome {
    pub output_for_model: String,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub interrupted: bool,
    pub duration_s: f64,
    pub output_file: PathBuf,
    pub ok: bool,
    pub status_label: String,
}

const MAX_READ_BYTES: u64 = 4_000_000;
const HALF_READ_BYTES: usize = 2_000_000;

/// Executes `bash -lc <command>` with file-backed stdout/stderr (so detached `nohup CMD > LOG 2>&1 &` jobs
/// return immediately without holding pipes open), process-group `SIGKILL` on timeout/cancel, live output tailing,
/// and Freehand's exact 2-stage middle truncation.
#[allow(clippy::too_many_arguments)]
pub async fn execute_bash(
    args: &BashArgs,
    workdir: &Path,
    session_dir: &Path,
    turn: u64,
    call_index: usize,
    max_chars: usize,
    live_tx: Option<mpsc::UnboundedSender<String>>,
    cancel: CancellationToken,
) -> Result<BashOutcome> {
    if cancel.is_cancelled() {
        anyhow::bail!("interrupted before bash execution");
    }
    let outputs_dir = session_dir.join("log").join("outputs");
    fs::create_dir_all(&outputs_dir)?;
    let out_path = outputs_dir.join(format!("t{turn:03}_c{call_index}.txt"));

    let mut out_file = File::create(&out_path)
        .with_context(|| format!("failed creating {}", out_path.display()))?;
    let header = format!("$ {}\n", args.command);
    out_file.write_all(header.as_bytes())?;
    out_file.flush()?;
    let header_len = header.len() as u64;

    let stdout_file = out_file.try_clone()?;
    let stderr_file = out_file.try_clone()?;

    let shell_bin = std::env::var("FREEHAND_BASH").unwrap_or_else(|_| "bash".to_string());
    let mut cmd = Command::new(&shell_bin);
    cmd.arg("-lc")
        .arg(&args.command)
        .current_dir(workdir)
        .env("FREEHAND_SESSION", session_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file));

    #[cfg(unix)]
    {
        cmd.process_group(0);
    }

    let started = Instant::now();
    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed spawning `{shell_bin} -lc` in {}", workdir.display()))?;
    let child_pid = child.id();

    // Live file tailer for streaming terminal chunks to TUI / Web SSE
    let mut read_offset = header_len;
    let mut ticker = tokio::time::interval(Duration::from_millis(60));
    let timeout_sleep = tokio::time::sleep(Duration::from_secs(args.timeout_s));
    tokio::pin!(timeout_sleep);

    let mut timed_out = false;
    let mut interrupted = false;
    let mut exit_code: Option<i32> = None;

    loop {
        tokio::select! {
            res = child.wait() => {
                if let Ok(status) = res {
                    exit_code = status.code();
                }
                break;
            }
            _ = &mut timeout_sleep => {
                timed_out = true;
                kill_process_group(child_pid);
                let _ = child.kill().await;
                let _ = child.wait().await;
                break;
            }
            _ = cancel.cancelled() => {
                interrupted = true;
                kill_process_group(child_pid);
                let _ = child.kill().await;
                let _ = child.wait().await;
                break;
            }
            _ = ticker.tick() => {
                if let Some(tx) = &live_tx {
                    if let Some(delta) = poll_new_output(&out_path, &mut read_offset) {
                        let _ = tx.send(delta);
                    }
                }
            }
        }
    }

    if let Some(tx) = &live_tx {
        if let Some(delta) = poll_new_output(&out_path, &mut read_offset) {
            let _ = tx.send(delta);
        }
    }

    let duration_s = started.elapsed().as_secs_f64();
    let body_text = read_and_truncate_output(&out_path, header_len, max_chars)?;

    let tail_line = if timed_out {
        format!("[killed after {}s timeout]", args.timeout_s)
    } else if interrupted {
        format!("[interrupted after {duration_s:.1}s]")
    } else {
        let rc = exit_code.unwrap_or(-1);
        format!("[exit {rc}, {duration_s:.1}s]")
    };

    let output_for_model = if body_text.trim().is_empty() {
        tail_line
    } else {
        format!("{}\n{}", body_text.trim_end_matches('\n'), tail_line)
    };

    let ok = !timed_out && !interrupted && exit_code == Some(0);
    let status_label = if timed_out {
        format!("killed after {:.1}s", args.timeout_s as f64)
    } else if interrupted {
        format!("interrupted · {duration_s:.1}s")
    } else if exit_code == Some(0) {
        format!("{duration_s:.1}s")
    } else {
        format!("exit {} · {duration_s:.1}s", exit_code.unwrap_or(-1))
    };

    Ok(BashOutcome {
        output_for_model,
        exit_code,
        timed_out,
        interrupted,
        duration_s,
        output_file: out_path,
        ok,
        status_label,
    })
}

fn kill_process_group(pid: Option<u32>) {
    #[cfg(unix)]
    if let Some(p) = pid {
        unsafe {
            let _ = libc::killpg(p as libc::pid_t, libc::SIGKILL);
        }
    }
    #[cfg(not(unix))]
    let _ = pid;
}

fn poll_new_output(path: &Path, offset: &mut u64) -> Option<String> {
    let mut f = File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    if len <= *offset {
        return None;
    }
    f.seek(SeekFrom::Start(*offset)).ok()?;
    let to_read = ((len - *offset) as usize).min(65_536);
    let mut buf = vec![0u8; to_read];
    let n = f.read(&mut buf).ok()?;
    if n == 0 {
        return None;
    }
    *offset += n as u64;
    Some(String::from_utf8_lossy(&buf[..n]).to_string())
}

pub fn read_and_truncate_output(
    out_path: &Path,
    header_len: u64,
    max_chars: usize,
) -> Result<String> {
    let mut f = File::open(out_path)?;
    let total_len = f.metadata()?.len();
    let payload_len = total_len.saturating_sub(header_len);

    // Stage 1: 4 MB byte cap
    let stage1 = if payload_len <= MAX_READ_BYTES {
        f.seek(SeekFrom::Start(header_len))?;
        let mut buf = Vec::with_capacity(payload_len as usize);
        f.take(payload_len).read_to_end(&mut buf)?;
        String::from_utf8_lossy(&buf).to_string()
    } else {
        let mut head = vec![0u8; HALF_READ_BYTES];
        f.seek(SeekFrom::Start(header_len))?;
        f.read_exact(&mut head)?;

        let mut tail = vec![0u8; HALF_READ_BYTES];
        f.seek(SeekFrom::End(-(HALF_READ_BYTES as i64)))?;
        f.read_exact(&mut tail)?;

        let omitted = payload_len - MAX_READ_BYTES;
        format!(
            "{}\n…[{} bytes omitted here; full output: {}]…\n{}",
            String::from_utf8_lossy(&head),
            omitted,
            out_path.display(),
            String::from_utf8_lossy(&tail)
        )
    };

    // Stage 2: Character middle truncation (default 40,000 chars)
    Ok(truncate_middle(&stage1, max_chars, out_path))
}

pub fn truncate_middle(text: &str, max_chars: usize, full_output_path: &Path) -> String {
    let total_chars = text.chars().count();
    if max_chars == 0 || total_chars <= max_chars {
        return text.to_string();
    }
    let head_len = max_chars / 2;
    let tail_len = max_chars - head_len;
    let removed = total_chars - head_len - tail_len;

    let head: String = text.chars().take(head_len).collect();
    let tail: String = text.chars().skip(total_chars - tail_len).collect();
    format!(
        "{head}\n…[{removed} chars truncated; full output: {}]…\n{tail}",
        full_output_path.display()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn cancellation_before_launch_leaves_output_files_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let cancel = CancellationToken::new();
        cancel.cancel();
        let args = parse_bash_args(r#"{"command":"true"}"#, 1).unwrap();
        let result = execute_bash(&args, dir.path(), dir.path(), 1, 1, 100, None, cancel).await;
        assert!(result.is_err());
        assert!(!dir.path().join("log").exists());
    }
}
