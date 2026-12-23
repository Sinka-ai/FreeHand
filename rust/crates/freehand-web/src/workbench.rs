use freehand_core::config::{find_git_root, freehand_home, write_atomic_0600};
use freehand_core::session::now_unix;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command as StdCommand, Stdio};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin, Command as TokioCommand};
use tokio::sync::broadcast;

/// Optional native desktop hooks provided when `freehand-web` runs embedded inside `freehand-desktop` (Tauri v2).
pub trait DesktopBridge: Send + Sync {
    fn pick_folder(&self) -> Option<String>;
    fn last_folder(&self) -> Option<String>;
    fn remember_folder(&self, folder: Option<String>);
    fn save_as(&self, default_name: &str) -> Option<String>;
    fn start_dragging(&self);
    fn attention(&self);
    fn focus_window(&self);
    fn notify(&self, title: &str, body: &str, session_id: &str);
    fn save_ui_recovery(&self, changes: &Value);
    fn ack_ui_recovery(&self, changes: &Value);
    fn subscribe_commands(&self) -> broadcast::Receiver<Value>;
}

/// Persistent Workbench UI state store (`~/.freehand/workbench_ui_state.json`).
/// Supports per-subkey dictionary merging and monotonic `(key, client, seq)` revision guards.
pub struct WorkbenchStateStore {
    path: PathBuf,
    data: Mutex<BTreeMap<String, Value>>,
    revisions: Mutex<HashMap<(String, String), i64>>,
}

impl WorkbenchStateStore {
    pub fn load() -> Self {
        let path = freehand_home().join("workbench_ui_state.json");
        let data: BTreeMap<String, Value> = fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        Self {
            path,
            data: Mutex::new(data),
            revisions: Mutex::new(HashMap::new()),
        }
    }

    pub fn snapshot_json(&self) -> Value {
        let map = self.data.lock().unwrap();
        let mut out = Map::new();
        for (k, v) in map.iter() {
            match v {
                Value::String(s) => {
                    out.insert(k.clone(), Value::String(s.clone()));
                }
                other => {
                    out.insert(
                        k.clone(),
                        Value::String(serde_json::to_string(other).unwrap_or_else(|_| "{}".into())),
                    );
                }
            }
        }
        Value::Object(out)
    }

    pub fn bootstrap_js(&self) -> String {
        let snap = self.snapshot_json();
        let raw = serde_json::to_string(&snap).unwrap_or_else(|_| "{}".into());
        let safe = raw.replace('<', "\\u003c");
        format!("window.freehandSavedState={safe};\n")
    }

    pub fn apply_changes(&self, changes: &Map<String, Value>, client: Option<&str>, seq: Option<i64>) {
        let mut data = self.data.lock().unwrap();
        let mut revs = self.revisions.lock().unwrap();

        for (key, patch) in changes {
            if let (Some(cid), Some(s)) = (client, seq) {
                let rk = (key.clone(), cid.to_string());
                if let Some(&prev_seq) = revs.get(&rk) {
                    if s < prev_seq {
                        continue;
                    }
                }
                revs.insert(rk, s);
            }

            match patch {
                Value::Null => {
                    data.remove(key);
                }
                Value::String(s) => {
                    data.insert(key.clone(), Value::String(s.clone()));
                }
                Value::Object(submap) => {
                    let mut current_obj: Map<String, Value> = match data.get(key) {
                        Some(Value::Object(m)) => m.clone(),
                        Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_default(),
                        _ => Map::new(),
                    };
                    for (sk, sv) in submap {
                        if sv.is_null() {
                            current_obj.remove(sk);
                        } else {
                            current_obj.insert(sk.clone(), sv.clone());
                        }
                    }
                    data.insert(
                        key.clone(),
                        Value::String(
                            serde_json::to_string(&Value::Object(current_obj))
                                .unwrap_or_else(|_| "{}".into()),
                        ),
                    );
                }
                other => {
                    data.insert(
                        key.clone(),
                        Value::String(serde_json::to_string(other).unwrap_or_default()),
                    );
                }
            }
        }

        if let Ok(bytes) = serde_json::to_vec_pretty(&*data) {
            let _ = write_atomic_0600(&self.path, &bytes);
        }
    }

    pub fn byte_size(&self) -> u64 {
        fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0)
    }
}

/// Interactive background shell session for Workbench Terminals (`GET /api/workbench/terminals` & `POST /api/workbench/terminal`).
struct ManagedTerminal {
    id: String,
    owner: String,
    cwd: String,
    name: String,
    started: f64,
    output_buf: Arc<Mutex<Vec<u8>>>,
    exit_code: Arc<Mutex<Option<i32>>>,
    stdin: Arc<tokio::sync::Mutex<Option<ChildStdin>>>,
    child_kill: Arc<tokio::sync::Mutex<Option<Child>>>,
}

#[derive(Default)]
pub struct TerminalHub {
    terms: Mutex<HashMap<String, Arc<ManagedTerminal>>>,
}

impl TerminalHub {
    pub fn count(&self) -> usize {
        self.terms.lock().unwrap().len()
    }

    pub async fn start(
        &self,
        owner: &str,
        cwd: &Path,
        name: Option<&str>,
        initial_cmd: Option<&str>,
    ) -> anyhow::Result<Value> {
        let id = uuid::Uuid::new_v4().simple().to_string()[..12].to_string();
        let shell = std::env::var("SHELL").unwrap_or_else(|_| "/bin/bash".into());
        let mut child = TokioCommand::new(&shell)
            .arg("-i")
            .current_dir(cwd)
            .env("TERM", "xterm-256color")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let mut stdin_opt = child.stdin.take();
        if let (Some(cmd_text), Some(ref mut sin)) = (initial_cmd, stdin_opt.as_mut()) {
            let mut line = cmd_text.to_string();
            if !line.ends_with('\n') {
                line.push('\n');
            }
            let _ = sin.write_all(line.as_bytes()).await;
        }

        let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
        let exit_code = Arc::new(Mutex::new(None));

        if let Some(mut stdout) = child.stdout.take() {
            let b = Arc::clone(&out_buf);
            tokio::spawn(async move {
                let mut tmp = [0u8; 4096];
                while let Ok(n) = stdout.read(&mut tmp).await {
                    if n == 0 {
                        break;
                    }
                    let mut g = b.lock().unwrap();
                    g.extend_from_slice(&tmp[..n]);
                    if g.len() > 512_000 {
                        let drop_n = g.len() - 384_000;
                        g.drain(..drop_n);
                    }
                }
            });
        }
        if let Some(mut stderr) = child.stderr.take() {
            let b = Arc::clone(&out_buf);
            tokio::spawn(async move {
                let mut tmp = [0u8; 4096];
                while let Ok(n) = stderr.read(&mut tmp).await {
                    if n == 0 {
                        break;
                    }
                    let mut g = b.lock().unwrap();
                    g.extend_from_slice(&tmp[..n]);
                    if g.len() > 512_000 {
                        let drop_n = g.len() - 384_000;
                        g.drain(..drop_n);
                    }
                }
            });
        }

        let child_arc = Arc::new(tokio::sync::Mutex::new(Some(child)));
        let child_watch = Arc::clone(&child_arc);
        let exit_watch = Arc::clone(&exit_code);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_millis(250)).await;
                let mut cg = child_watch.lock().await;
                let Some(ch) = cg.as_mut() else {
                    break;
                };
                if let Ok(Some(status)) = ch.try_wait() {
                    *exit_watch.lock().unwrap() = Some(status.code().unwrap_or(0));
                    break;
                }
            }
        });

        let term = Arc::new(ManagedTerminal {
            id: id.clone(),
            owner: owner.to_string(),
            cwd: cwd.to_string_lossy().to_string(),
            name: name.unwrap_or("Terminal").to_string(),
            started: now_unix(),
            output_buf: out_buf,
            exit_code,
            stdin: Arc::new(tokio::sync::Mutex::new(stdin_opt)),
            child_kill: child_arc,
        });

        let snap = read_terminal_snapshot(&term, 0);
        self.terms.lock().unwrap().insert(id, term);
        Ok(snap)
    }

    pub async fn write_input(&self, id: &str, text: &str) -> anyhow::Result<()> {
        let term = self
            .terms
            .lock()
            .unwrap()
            .get(id)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("terminal not found"))?;
        let mut guard = term.stdin.lock().await;
        if let Some(sin) = guard.as_mut() {
            sin.write_all(text.as_bytes()).await?;
            sin.flush().await?;
        }
        Ok(())
    }

    pub async fn close(&self, id: &str) {
        let removed = self.terms.lock().unwrap().remove(id);
        if let Some(term) = removed {
            *term.stdin.lock().await = None;
            if let Some(mut ch) = term.child_kill.lock().await.take() {
                let _ = ch.kill().await;
            }
        }
    }

    pub fn list_for_session(&self, owner: &str, only_id: Option<&str>, after: usize) -> Vec<Value> {
        let map = self.terms.lock().unwrap();
        let mut items = Vec::new();
        for t in map.values() {
            if t.owner != owner {
                continue;
            }
            if let Some(fid) = only_id {
                if t.id != fid {
                    continue;
                }
            }
            items.push(read_terminal_snapshot(t, after));
        }
        items.sort_by(|a, b| {
            let sa = a.get("started").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let sb = b.get("started").and_then(|v| v.as_f64()).unwrap_or(0.0);
            sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
        });
        items
    }
}

fn read_terminal_snapshot(t: &ManagedTerminal, after: usize) -> Value {
    let buf = t.output_buf.lock().unwrap();
    let total = buf.len();
    let (slice, reset) = if after > total {
        (&buf[..], true)
    } else {
        (&buf[after..], false)
    };
    let output = String::from_utf8_lossy(slice).to_string();
    let exit = *t.exit_code.lock().unwrap();
    json!({
        "id": t.id,
        "cwd": t.cwd,
        "owner": t.owner,
        "started": t.started,
        "name": t.name,
        "output": output,
        "reset": reset,
        "cursor": total,
        "exit": exit,
    })
}

/// Lists directory contents for Workbench Files tab (`GET /api/workbench/files`).
pub fn list_directory_items(base_root: &Path, sub_path: &str) -> anyhow::Result<Value> {
    let clean_sub = sub_path.trim_start_matches('/');
    let target = if clean_sub.is_empty() {
        base_root.to_path_buf()
    } else {
        base_root.join(clean_sub)
    };
    let canon_root = fs::canonicalize(base_root).unwrap_or_else(|_| base_root.to_path_buf());
    let canon_target = fs::canonicalize(&target)?;
    if !canon_target.starts_with(&canon_root) {
        anyhow::bail!("path escapes session root");
    }

    let mut items = Vec::new();
    let mut cut = false;
    for (idx, entry) in fs::read_dir(&canon_target)?.flatten().enumerate() {
        if idx >= 500 {
            cut = true;
            break;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if name == ".git" {
            continue;
        }
        let sym_meta = fs::symlink_metadata(entry.path()).ok();
        let is_symlink = sym_meta
            .as_ref()
            .map(|m| m.file_type().is_symlink())
            .unwrap_or(false);
        let meta = fs::metadata(entry.path()).ok().or(sym_meta);
        let is_dir = meta.as_ref().map(|m| m.is_dir()).unwrap_or(false);
        let bytes = meta.as_ref().map(|m| m.len()).unwrap_or(0);
        let modified = meta
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let rel = entry
            .path()
            .strip_prefix(&canon_root)
            .unwrap_or(&entry.path())
            .to_string_lossy()
            .replace('\\', "/");

        items.push(json!({
            "name": name,
            "path": rel,
            "directory": is_dir,
            "bytes": bytes,
            "modified": modified,
            "symlink": is_symlink,
        }));
    }

    items.sort_by(|a, b| {
        let da = a.get("directory").and_then(|d| d.as_bool()).unwrap_or(false);
        let db = b.get("directory").and_then(|d| d.as_bool()).unwrap_or(false);
        let na = a.get("name").and_then(|n| n.as_str()).unwrap_or("");
        let nb = b.get("name").and_then(|n| n.as_str()).unwrap_or("");
        db.cmp(&da).then_with(|| na.to_lowercase().cmp(&nb.to_lowercase()))
    });

    let folder_rel = canon_target
        .strip_prefix(&canon_root)
        .unwrap_or(Path::new(""))
        .to_string_lossy()
        .replace('\\', "/");

    Ok(json!({
        "root": canon_root.to_string_lossy(),
        "folder": folder_rel,
        "items": items,
        "cut": cut,
    }))
}

/// Fast `@` file-mention fuzzy search in `cwd` (`GET /api/files`).
pub fn search_project_files(cwd: &Path, query: &str) -> Vec<String> {
    let q_lower = query.to_lowercase();
    if let Ok(out) = StdCommand::new("git")
        .args(["ls-files", "--cached", "--others", "--exclude-standard"])
        .current_dir(cwd)
        .output()
    {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            return text
                .lines()
                .filter(|l| q_lower.is_empty() || l.to_lowercase().contains(&q_lower))
                .take(30)
                .map(|s| s.to_string())
                .collect();
        }
    }

    let mut results = Vec::new();
    if let Ok(entries) = fs::read_dir(cwd) {
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if !name.starts_with('.')
                && (q_lower.is_empty() || name.to_lowercase().contains(&q_lower))
            {
                results.push(name);
                if results.len() >= 30 {
                    break;
                }
            }
        }
    }
    results
}

pub fn git_branch_for_dir(cwd: &Path) -> String {
    StdCommand::new("git")
        .args(["rev-parse", "--abbrev-ref", "HEAD"])
        .current_dir(cwd)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

pub fn git_summary_json(cwd: &Path) -> Value {
    let Some(root) = find_git_root(cwd) else {
        return json!({ "repo": false });
    };
    let branch = git_branch_for_dir(&root);
    let status_out = run_git_str(&root, &["status", "--porcelain"]);
    let changed: Vec<String> = status_out
        .lines()
        .filter_map(|l| l.get(3..).map(|s| s.trim().to_string()))
        .collect();
    let branches: Vec<String> = run_git_str(&root, &["branch", "--format=%(refname:short)"])
        .lines()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let upstream = run_git_str(
        &root,
        &["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"],
    )
    .trim()
    .to_string();
    let (ahead, behind) = if !upstream.is_empty() {
        let lr = run_git_str(
            &root,
            &["rev-list", "--left-right", "--count", &format!("HEAD...{upstream}")],
        );
        let mut parts = lr.split_whitespace();
        let a = parts.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
        let b = parts.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
        (a, b)
    } else {
        (0, 0)
    };

    let quick_action = if !changed.is_empty() {
        json!({ "label": "Commit", "action": "commit" })
    } else if ahead > 0 {
        json!({ "label": "Push", "action": "push" })
    } else if behind > 0 {
        json!({ "label": "Pull", "action": "pull" })
    } else {
        json!({ "label": "", "action": null })
    };

    json!({
        "repo": true,
        "root": root.to_string_lossy(),
        "branch": branch,
        "changes": changed.len(),
        "upstream": upstream,
        "changed": changed,
        "ahead": ahead,
        "behind": behind,
        "remote": "origin",
        "default": "main",
        "web": null,
        "worktree": false,
        "main": "main",
        "gh": true,
        "branches": branches,
        "pr": null,
        "push_to": upstream,
        "quick": quick_action,
    })
}

pub fn git_detailed_json(cwd: &Path) -> Value {
    let Some(root) = find_git_root(cwd) else {
        return json!({
            "root": "",
            "branch": "",
            "branches": [],
            "files": [],
            "log": "",
            "upstream": "",
            "ahead": 0,
            "behind": 0,
            "worktrees": [],
            "push_to": "",
            "remotes": [],
            "stashes": [],
        });
    };
    let branch = git_branch_for_dir(&root);
    let branches: Vec<String> = run_git_str(&root, &["branch", "--format=%(refname:short)"])
        .lines()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let status_out = run_git_str(&root, &["status", "--porcelain"]);
    let mut files = Vec::new();
    for line in status_out.lines() {
        if line.len() >= 3 {
            let idx_ch = line.chars().next().unwrap_or(' ').to_string();
            let wt_ch = line.chars().nth(1).unwrap_or(' ').to_string();
            let p = line[3..].trim().to_string();
            files.push(json!({
                "index": idx_ch,
                "worktree": wt_ch,
                "path": p,
                "from": null,
            }));
        }
    }
    let log = run_git_str(&root, &["log", "-n", "25", "--oneline"]);
    let remotes: Vec<String> = run_git_str(&root, &["remote"])
        .lines()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    json!({
        "root": root.to_string_lossy(),
        "branch": branch,
        "branches": branches,
        "files": files,
        "log": log,
        "upstream": "",
        "ahead": 0,
        "behind": 0,
        "worktrees": [],
        "push_to": "",
        "remotes": remotes,
        "stashes": [],
    })
}

pub fn git_diff_file_json(cwd: &Path, path: &str, staged: bool, untracked: bool) -> Value {
    let Some(root) = find_git_root(cwd) else {
        return json!({ "patch": "", "cut": false, "path": path });
    };
    let mut patch = if untracked {
        fs::read_to_string(root.join(path)).unwrap_or_default()
    } else if staged {
        run_git_str(&root, &["diff", "--cached", "--", path])
    } else {
        run_git_str(&root, &["diff", "--", path])
    };
    let mut cut = false;
    if patch.len() > 200_000 {
        patch.truncate(200_000);
        cut = true;
    }
    json!({
        "patch": patch,
        "cut": cut,
        "path": path,
    })
}

pub fn execute_git_action(cwd: &Path, body: &Value) -> anyhow::Result<Value> {
    let Some(root) = find_git_root(cwd) else {
        anyhow::bail!("not a git repository");
    };
    let action = body.get("action").and_then(|a| a.as_str()).unwrap_or("");
    let paths: Vec<String> = body
        .get("paths")
        .and_then(|p| p.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();

    let output = match action {
        "stage" => {
            if paths.is_empty() {
                run_git_checked(&root, &["add", "-A"])?
            } else {
                let mut args = vec!["add", "--"];
                let refs: Vec<&str> = paths.iter().map(|s| s.as_str()).collect();
                args.extend(refs);
                run_git_checked(&root, &args)?
            }
        }
        "unstage" => {
            if paths.is_empty() {
                run_git_checked(&root, &["reset"])?
            } else {
                let mut args = vec!["reset", "--"];
                let refs: Vec<&str> = paths.iter().map(|s| s.as_str()).collect();
                args.extend(refs);
                run_git_checked(&root, &args)?
            }
        }
        "commit" => {
            let msg = body
                .get("message")
                .and_then(|m| m.as_str())
                .filter(|m| !m.trim().is_empty())
                .ok_or_else(|| anyhow::anyhow!("commit message required"))?;
            run_git_checked(&root, &["commit", "-m", msg])?
        }
        "push" => run_git_checked(&root, &["push"])?,
        "pull" => run_git_checked(&root, &["pull"])?,
        "checkout" => {
            let br = body
                .get("branch")
                .and_then(|b| b.as_str())
                .ok_or_else(|| anyhow::anyhow!("branch required"))?;
            run_git_checked(&root, &["checkout", br])?
        }
        _ => anyhow::bail!("unsupported git action '{action}'"),
    };
    Ok(json!({ "output": output }))
}

fn run_git_str(cwd: &Path, args: &[&str]) -> String {
    StdCommand::new("git")
        .args(args)
        .current_dir(cwd)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
        .unwrap_or_default()
}

fn run_git_checked(cwd: &Path, args: &[&str]) -> anyhow::Result<String> {
    let out = StdCommand::new("git")
        .args(args)
        .current_dir(cwd)
        .output()?;
    let mut combined = String::from_utf8_lossy(&out.stdout).to_string();
    let err = String::from_utf8_lossy(&out.stderr);
    if !err.is_empty() {
        if !combined.is_empty() {
            combined.push('\n');
        }
        combined.push_str(&err);
    }
    if !out.status.success() {
        anyhow::bail!("{}", combined.trim());
    }
    Ok(combined)
}
