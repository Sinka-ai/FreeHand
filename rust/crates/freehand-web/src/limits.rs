//! The Freehand sign-in doesn't report plan limits. Ask the local Codex app server,
//! which reports the limits of its own signed-in account, without reading its credentials.
use crate::controller::CHATGPT_PLAN;
use freehand_core::session::now_unix;
use freehand_core::VERSION;
use serde_json::{json, Value};
use std::io;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::sync::Mutex;
use tokio::time::timeout;

#[derive(Default)]
pub(crate) struct PlanLimits(Mutex<Option<(Instant, Value)>>);

impl PlanLimits {
    pub(crate) async fn read(&self, fresh: bool) -> Value {
        self.read_from(fresh, find_codex).await
    }

    async fn read_from(&self, fresh: bool, locate: impl FnOnce() -> Option<PathBuf>) -> Value {
        // The sidebar and Settings can ask concurrently. Only start one app server.
        let mut cache = self.0.lock().await;
        if let Some((at, item)) = cache.as_ref() {
            if !fresh && at.elapsed() < Duration::from_secs(60) {
                return item.clone();
            }
        }
        let mut item = match locate() {
            Some(path) => match timeout(Duration::from_secs(15), query(&path)).await {
                Ok(Ok(reply)) => parse_limits(&reply),
                Ok(Err(_)) => {
                    json!({"state": "error", "detail": "Could not read the Codex response."})
                }
                Err(_) => json!({"state": "error", "detail": "Codex did not respond in time."}),
            },
            None => {
                json!({"state": "missing", "install": "npm install -g @openai/codex", "login": "codex login"})
            }
        };
        item["id"] = json!("chatgpt");
        item["name"] = json!("ChatGPT");
        item["service"] = json!(CHATGPT_PLAN);
        item["source"] = json!("Codex CLI");
        item["manage"] = json!("https://chatgpt.com/settings/usage");
        item["checked"] = json!(now_unix());
        *cache = Some((Instant::now(), item.clone()));
        item
    }
}

fn find_codex() -> Option<PathBuf> {
    // Graphical launches often omit the standalone install directory from PATH.
    let mut dirs: Vec<_> =
        std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()).collect();
    #[cfg(unix)]
    {
        if let Some(home) = std::env::var_os("HOME") {
            dirs.push(PathBuf::from(home).join(".local/bin"));
        }
        dirs.extend([
            PathBuf::from("/opt/homebrew/bin"),
            PathBuf::from("/usr/local/bin"),
        ]);
    }
    #[cfg(windows)]
    if let Some(app_data) = std::env::var_os("APPDATA") {
        dirs.push(PathBuf::from(app_data).join("npm"));
    }
    let names: &[&str] = if cfg!(windows) {
        &["codex.exe", "codex.cmd"]
    } else {
        &["codex"]
    };
    for dir in dirs.into_iter().filter(|dir| dir.is_absolute()) {
        for name in names {
            let path = dir.join(name);
            let Ok(meta) = path.metadata() else { continue };
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if meta.permissions().mode() & 0o111 == 0 {
                    continue;
                }
            }
            if meta.is_file() {
                return Some(path);
            }
        }
    }
    None
}

async fn query(program: &Path) -> io::Result<Value> {
    let mut child = Command::new(program)
        .arg("app-server")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()?;
    let mut input = child.stdin.take().unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let requests = [
        json!({"id": 0, "method": "initialize", "params": {
            "clientInfo": {"name": "freehand", "title": "Freehand", "version": VERSION}
        }}),
        json!({"method": "initialized"}),
        // Let Codex refresh its own sign-in before requesting the snapshot.
        json!({"id": 1, "method": "account/read", "params": {"refreshToken": true}}),
        json!({"id": 2, "method": "account/rateLimits/read"}),
    ];
    let mut result = Value::Null;
    for request in requests {
        input.write_all(format!("{request}\n").as_bytes()).await?;
        let Some(id) = request.get("id") else {
            continue;
        };
        loop {
            let line = lines
                .next_line()
                .await?
                .ok_or(io::ErrorKind::UnexpectedEof)?;
            let Ok(reply) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            if reply.get("id") != Some(id) {
                continue;
            }
            result = reply;
            break;
        }
    }
    let _ = child.kill().await;
    Ok(result)
}

fn parse_limits(reply: &Value) -> Value {
    // Never pass through provider error bodies or unrelated account data.
    if let Some(message) = reply["error"]["message"].as_str() {
        let message = message.to_ascii_lowercase();
        if ["401", "unauthorized", "not logged in", "auth", "sign in"]
            .iter()
            .any(|s| message.contains(s))
        {
            return json!({"state": "signed_out", "login": "codex login"});
        }
        return json!({"state": "error"});
    }
    let result = &reply["result"];
    let snapshot = result["rateLimitsByLimitId"]
        .get("codex")
        .filter(|s| s.is_object())
        .unwrap_or(&result["rateLimits"]);
    let mut windows = Vec::new();
    for id in ["primary", "secondary"] {
        let w = &snapshot[id];
        let Some(used) = w["usedPercent"].as_f64() else {
            continue;
        };
        windows.push(json!({
            "id": id, "used_percent": used.clamp(0.0, 100.0),
            "minutes": w["windowDurationMins"].as_u64().filter(|n| *n > 0),
            "resets_at": w["resetsAt"].as_f64().filter(|n| *n > 0.0),
        }));
    }
    if windows.is_empty() {
        return json!({"state": "error", "detail": "Codex returned no limits for this account."});
    }
    json!({"state": "ok", "plan": snapshot["planType"].as_str().unwrap_or(""), "windows": windows})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[tokio::test]
    async fn codex_plan_uses_rpc_and_caches_only_the_public_snapshot() {
        use std::fs;
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("codex");
        fs::write(
            &path,
            r#"#!/bin/sh
[ "$1" = app-server ] || exit 1
for method in initialize initialized account/read account/rateLimits/read; do
  read -r line || exit 2
  case "$line" in *\"method\":\"$method\"*) ;; *) exit 3;; esac
  echo '{"method":"notification"}'
  case "$method" in
    initialize) echo '{"id":0,"result":{}}';;
    account/read) echo '{"id":1,"result":{}}';;
    account/rateLimits/read) cat <<'END'
{"id":2,"result":{"rateLimitsByLimitId":{"codex":{"planType":"plus","primary":{"usedPercent":4}}}}}
END
    ;;
  esac
done
"#,
        )
        .unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        let limits = PlanLimits::default();
        let item = limits.read_from(false, || Some(path)).await;
        assert_eq!(item["state"], "ok");
        assert_eq!(item["service"], "ChatGPT plan");
        assert_eq!(item["plan"], "plus");
        assert_eq!(item["windows"][0]["used_percent"], 4.0);
        assert_eq!(limits.read_from(false, || None).await, item);
        let missing = limits.read_from(true, || None).await;
        assert_eq!(missing["state"], "missing");
        assert_eq!(missing["login"], "codex login");
        assert!(missing.get("windows").is_none());
    }

    #[test]
    fn legacy_snapshot_keeps_window_durations_and_resets() {
        let result = parse_limits(&json!({"result": {"rateLimits": {
            "primary": {"usedPercent": 4, "windowDurationMins": 300, "resetsAt": 1796487151},
            "secondary": {"usedPercent": 41.5, "windowDurationMins": 10080}
        }}}));
        assert_eq!(
            result["windows"],
            json!([
                {"id":"primary", "minutes":300, "used_percent":4.0, "resets_at":1796487151.0},
                {"id":"secondary", "minutes":10080, "used_percent":41.5, "resets_at":null}
            ])
        );
    }

    #[test]
    fn unavailable_limits_never_invent_quota_or_forward_errors() {
        let signed_out = parse_limits(&json!({"error":{"message":"401 Unauthorized; body=..."}}));
        assert_eq!(
            signed_out,
            json!({"state":"signed_out", "login":"codex login"})
        );
        let empty = parse_limits(&json!({"result":{"rateLimits":{}}}));
        assert_eq!(empty["state"], "error");
        assert!(empty.get("windows").is_none());
    }
}
