use crate::config::{ensure_dir_0700, freehand_home, write_atomic_0600};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const MAX_FILE_BYTES: u64 = 1_048_576; // 1 MiB
const ALWAYS_LEFT_OUT: &[&str] = &[
    "node_modules/",
    ".venv/",
    "venv/",
    "__pycache__/",
    "*.pyc",
    ".mypy_cache/",
    ".pytest_cache/",
    ".ruff_cache/",
    ".tox/",
    ".DS_Store",
    "target/",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotEntry {
    pub commit: String,
    pub label: String,
    pub time: f64,
    pub owner: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_time: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChangedFileInfo {
    pub path: String,
    pub status: String,
    pub binary: bool,
    pub added: usize,
    pub deleted: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DiffReport {
    pub commit: Option<String>,
    pub to: Option<String>,
    pub files: Vec<ChangedFileInfo>,
    pub patch: String,
    pub cut: bool,
    pub label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UndoFileAction {
    pub status: String,
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UndoOutcome {
    pub label: String,
    pub files: Vec<UndoFileAction>,
}

#[derive(Debug, Clone)]
pub struct SnapshotManager {
    pub workdir: PathBuf,
    pub session_dir: PathBuf,
    pub session_id: String,
    pub shadow_git: Option<PathBuf>,
    pub disabled_reason: Option<String>,
}

impl SnapshotManager {
    pub fn new(workdir: &Path, session_dir: &Path, session_id: &str) -> Self {
        let canon = fs::canonicalize(workdir).unwrap_or_else(|_| workdir.to_path_buf());
        let home = dirs::home_dir();
        if canon == Path::new("/") || home.as_deref() == Some(canon.as_path()) {
            return Self {
                workdir: canon,
                session_dir: session_dir.to_path_buf(),
                session_id: session_id.to_string(),
                shadow_git: None,
                disabled_reason: Some(
                    "Undo snapshots are disabled in root or home directory.".into(),
                ),
            };
        }

        // Legacy per-session snapshots.git check
        let legacy = session_dir.join("snapshots.git");
        let shadow = if legacy.join("HEAD").exists() {
            legacy
        } else {
            store_for_workdir(&canon)
        };

        Self {
            workdir: canon,
            session_dir: session_dir.to_path_buf(),
            session_id: session_id.to_string(),
            shadow_git: Some(shadow),
            disabled_reason: None,
        }
    }

    pub fn snapshots_json_path(&self) -> PathBuf {
        self.session_dir.join("snapshots.json")
    }

    pub fn load_entries(&self) -> Vec<SnapshotEntry> {
        match fs::read_to_string(self.snapshots_json_path()) {
            Ok(raw) => serde_json::from_str(&raw).unwrap_or_default(),
            Err(_) => Vec::new(),
        }
    }

    pub fn save_entries(&self, entries: &[SnapshotEntry]) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(entries)?;
        write_atomic_0600(&self.snapshots_json_path(), &bytes)
    }

    fn ensure_repo(&self) -> Result<PathBuf> {
        let Some(shadow) = &self.shadow_git else {
            bail!(
                "{}",
                self.disabled_reason
                    .as_deref()
                    .unwrap_or("Snapshots disabled")
            );
        };
        if !shadow.join("HEAD").exists() {
            ensure_dir_0700(shadow)?;
            self.run_git(shadow, &["init", "-q"])?;
            fs::write(
                shadow.join("workdir"),
                self.workdir.to_string_lossy().as_bytes(),
            )?;

            let info_dir = shadow.join("info");
            fs::create_dir_all(&info_dir)?;
            let mut exclude = ALWAYS_LEFT_OUT.join("\n");
            exclude.push('\n');
            fs::write(info_dir.join("exclude"), exclude)?;

            // Borrow project git object store zero-copy if inside a git repo
            if let Ok(common_dir) = project_git_common_dir(&self.workdir) {
                let obj_dir = common_dir.join("objects");
                if obj_dir.is_dir() {
                    let alt_dir = shadow.join("objects").join("info");
                    fs::create_dir_all(&alt_dir)?;
                    fs::write(
                        alt_dir.join("alternates"),
                        format!("{}\n", obj_dir.display()),
                    )?;
                }
            }
        }
        Ok(shadow.clone())
    }

    fn git_cmd(&self, shadow: &Path) -> Command {
        let mut cmd = Command::new("git");
        for (k, _) in std::env::vars_os() {
            if k.to_string_lossy().starts_with("GIT_") {
                cmd.env_remove(k);
            }
        }
        cmd.args([
            "-c",
            "core.fsmonitor=false",
            "-c",
            "core.quotePath=false",
            "-c",
            "core.autocrlf=false",
            "-c",
            "user.name=freehand",
            "-c",
            "user.email=freehand@localhost",
            "-c",
            "commit.gpgsign=false",
        ])
        .arg(format!("--git-dir={}", shadow.display()))
        .arg(format!("--work-tree={}", self.workdir.display()))
        .current_dir(&self.workdir);
        cmd
    }

    fn run_git(&self, shadow: &Path, args: &[&str]) -> Result<Vec<u8>> {
        let out = self
            .git_cmd(shadow)
            .args(args)
            .output()
            .with_context(|| format!("failed running git {:?}", args))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            bail!("git {:?} failed: {}", args, stderr.trim());
        }
        Ok(out.stdout)
    }

    fn exclude_oversized_untracked(&self, shadow: &Path) -> Result<()> {
        let out = self.run_git(
            shadow,
            &["ls-files", "--others", "--exclude-standard", "-z"],
        )?;
        let exclude_path = shadow.join("info").join("exclude");
        let mut existing = fs::read_to_string(&exclude_path).unwrap_or_default();
        let mut changed = false;

        for raw_rel in out.split(|b| *b == 0) {
            if raw_rel.is_empty() {
                continue;
            }
            let rel = String::from_utf8_lossy(raw_rel);
            let full = self.workdir.join(rel.as_ref());
            if let Ok(meta) = fs::symlink_metadata(&full) {
                if meta.is_file() && meta.len() > MAX_FILE_BYTES {
                    let rule = format!("/{rel}");
                    if !existing.lines().any(|l| l == rule) {
                        if !existing.ends_with('\n') {
                            existing.push('\n');
                        }
                        existing.push_str(&rule);
                        existing.push('\n');
                        changed = true;
                    }
                }
            }
        }
        if changed {
            fs::write(&exclude_path, existing)?;
        }
        Ok(())
    }

    fn stage_and_commit(&self, shadow: &Path, msg: &str) -> Result<String> {
        self.exclude_oversized_untracked(shadow)?;
        self.run_git(shadow, &["add", "-A", "--", "."])?;
        self.run_git(
            shadow,
            &["commit", "-q", "--allow-empty", "--no-verify", "-m", msg],
        )?;
        let head = self.run_git(shadow, &["rev-parse", "HEAD"])?;
        Ok(String::from_utf8_lossy(&head).trim().to_string())
    }

    pub fn checkpoint(&self, label: &str) -> Result<Option<SnapshotEntry>> {
        if self.shadow_git.is_none() {
            return Ok(None);
        }
        let shadow = self.ensure_repo()?;
        let short_label: String = label.chars().take(200).collect();
        let commit = self.stage_and_commit(&shadow, &format!("before: {short_label}"))?;
        let now = now_f64();
        let entry = SnapshotEntry {
            commit,
            label: short_label,
            time: now,
            owner: self.session_id.clone(),
            end: None,
            end_time: None,
        };
        let mut entries = self.load_entries();
        entries.push(entry.clone());
        self.save_entries(&entries)?;
        Ok(Some(entry))
    }

    pub fn finish_checkpoint(&self) -> Result<Option<(String, String)>> {
        if self.shadow_git.is_none() {
            return Ok(None);
        }
        let shadow = self.ensure_repo()?;
        let mut entries = self.load_entries();
        let Some(last) = entries.last_mut() else {
            return Ok(None);
        };
        let end_sha = self.stage_and_commit(&shadow, "after turn")?;
        let start_sha = last.commit.clone();
        last.end = Some(end_sha.clone());
        last.end_time = Some(now_f64());
        self.save_entries(&entries)?;
        Ok(Some((start_sha, end_sha)))
    }

    pub fn diff_commits(
        &self,
        from_commit: Option<&str>,
        to_commit: Option<&str>,
    ) -> Result<DiffReport> {
        let Some(shadow) = &self.shadow_git else {
            return Ok(DiffReport::default());
        };
        if !shadow.join("HEAD").exists() {
            return Ok(DiffReport::default());
        }
        let entries = self.load_entries();
        let Some(last) = entries.last() else {
            return Ok(DiffReport::default());
        };
        let from = from_commit.unwrap_or(&last.commit);
        let to_owned: Option<String> = match to_commit {
            Some(t) => Some(t.to_string()),
            None => last.end.clone(),
        };

        let mut status_args = vec!["diff", "--name-status", "--no-renames", from];
        if let Some(ref t) = to_owned {
            status_args.push(t);
        }
        let status_out = String::from_utf8_lossy(&self.run_git(shadow, &status_args)?).to_string();

        let mut numstat_args = vec!["diff", "--numstat", "--no-renames", from];
        if let Some(ref t) = to_owned {
            numstat_args.push(t);
        }
        let numstat_out =
            String::from_utf8_lossy(&self.run_git(shadow, &numstat_args)?).to_string();

        let mut stats_map: BTreeMap<String, (bool, usize, usize)> = BTreeMap::new();
        for line in numstat_out.lines() {
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() >= 3 {
                let binary = parts[0] == "-" || parts[1] == "-";
                let added = parts[0].parse::<usize>().unwrap_or(0);
                let deleted = parts[1].parse::<usize>().unwrap_or(0);
                stats_map.insert(parts[2].to_string(), (binary, added, deleted));
            }
        }

        let mut files = Vec::new();
        for line in status_out.lines() {
            if let Some((st, path)) = line.split_once('\t') {
                let code = st.chars().next().unwrap_or('M').to_string();
                let (binary, added, deleted) =
                    stats_map.get(path).copied().unwrap_or((false, 0, 0));
                files.push(ChangedFileInfo {
                    path: path.to_string(),
                    status: code,
                    binary,
                    added,
                    deleted,
                });
            }
        }

        let mut patch_args = vec!["diff", from];
        if let Some(ref t) = to_owned {
            patch_args.push(t);
        }
        let mut patch = String::from_utf8_lossy(&self.run_git(shadow, &patch_args)?).to_string();
        let mut cut = false;
        if patch.len() > 200_000 {
            patch.truncate(200_000);
            cut = true;
        }

        Ok(DiffReport {
            commit: Some(from.to_string()),
            to: to_owned,
            files,
            patch,
            cut,
            label: last.label.clone(),
        })
    }

    /// Reverts the last turn's file changes, preserving post-turn user edits via 3-way `git merge-file`
    /// and refusing cleanly on overlapping conflicts unless `force = true`.
    pub fn undo(&self, force: bool) -> Result<UndoOutcome> {
        let shadow = self.ensure_repo()?;
        let mut entries = self.load_entries();
        let Some(entry) = entries.pop() else {
            bail!("Nothing to undo in this session.");
        };

        let now_commit = self.stage_and_commit(&shadow, "before safe restore")?;
        let end_commit = entry.end.clone().unwrap_or_else(|| now_commit.clone());

        let diff_out = String::from_utf8_lossy(&self.run_git(
            &shadow,
            &[
                "diff",
                "--name-status",
                "--no-renames",
                &entry.commit,
                &end_commit,
            ],
        )?)
        .to_string();

        enum Plan {
            Delete(String),
            Checkout(String, String), // (status, path)
            WriteMerged(String, Vec<u8>),
        }

        let mut plans = Vec::new();
        let mut conflicts = Vec::new();

        for line in diff_out.lines() {
            let Some((st, rel_path)) = line.split_once('\t') else {
                continue;
            };
            validate_safe_rel_path(&self.workdir, rel_path)?;
            let status_char = st.chars().next().unwrap_or('M');
            let end_oid = self.blob_oid(&shadow, &end_commit, rel_path);
            let now_oid = self.blob_oid(&shadow, &now_commit, rel_path);

            if now_oid == end_oid {
                // Untouched since turn finished
                if status_char == 'A' {
                    plans.push(Plan::Delete(rel_path.to_string()));
                } else {
                    plans.push(Plan::Checkout("M".into(), rel_path.to_string()));
                }
            } else if force {
                if status_char == 'A' {
                    plans.push(Plan::Delete(rel_path.to_string()));
                } else {
                    plans.push(Plan::Checkout("M".into(), rel_path.to_string()));
                }
            } else {
                // File changed after turn ended -> attempt 3-way merge-file
                match (
                    self.read_blob(&shadow, &now_commit, rel_path),
                    self.read_blob(&shadow, &end_commit, rel_path),
                    self.read_blob(&shadow, &entry.commit, rel_path),
                ) {
                    (Some(cur_b), Some(end_b), Some(start_b))
                        if !cur_b.contains(&0) && !end_b.contains(&0) && !start_b.contains(&0) =>
                    {
                        match self.merge_three_blobs(&shadow, &cur_b, &end_b, &start_b) {
                            Ok(Some(merged)) => {
                                plans.push(Plan::WriteMerged(rel_path.to_string(), merged))
                            }
                            _ => conflicts.push(rel_path.to_string()),
                        }
                    }
                    _ => conflicts.push(rel_path.to_string()),
                }
            }
        }

        if !conflicts.is_empty() {
            bail!(
                "{} changed after the agent edited {}, in the same places. Nothing was restored.",
                conflicts.join(", "),
                if conflicts.len() > 1 { "them" } else { "it" }
            );
        }

        let mut actions = Vec::new();
        for plan in plans {
            match plan {
                Plan::Delete(rel) => {
                    let target = self.workdir.join(&rel);
                    if target.exists() {
                        let _ = fs::remove_file(&target);
                    }
                    actions.push(UndoFileAction {
                        status: "D".into(),
                        path: rel,
                    });
                }
                Plan::Checkout(st, rel) => {
                    let lit = format!(":(literal){rel}");
                    self.run_git(&shadow, &["checkout", &entry.commit, "--", &lit])?;
                    actions.push(UndoFileAction {
                        status: st,
                        path: rel,
                    });
                }
                Plan::WriteMerged(rel, bytes) => {
                    let target = self.workdir.join(&rel);
                    if let Some(parent) = target.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    fs::write(&target, bytes)?;
                    actions.push(UndoFileAction {
                        status: "K".into(),
                        path: rel,
                    });
                }
            }
        }

        self.save_entries(&entries)?;
        Ok(UndoOutcome {
            label: entry.label,
            files: actions,
        })
    }

    fn blob_oid(&self, shadow: &Path, commit: &str, rel_path: &str) -> Option<String> {
        let spec = format!("{commit}:{rel_path}");
        let out = self.git_cmd(shadow).args(["rev-parse", &spec]).output().ok()?;
        if out.status.success() {
            Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
        } else {
            None
        }
    }

    fn read_blob(&self, shadow: &Path, commit: &str, rel_path: &str) -> Option<Vec<u8>> {
        let spec = format!("{commit}:{rel_path}");
        let out = self
            .git_cmd(shadow)
            .args(["cat-file", "blob", &spec])
            .output()
            .ok()?;
        if out.status.success() {
            Some(out.stdout)
        } else {
            None
        }
    }

    fn merge_three_blobs(
        &self,
        shadow: &Path,
        current: &[u8],
        turn_end: &[u8],
        turn_start: &[u8],
    ) -> Result<Option<Vec<u8>>> {
        let dir = tempfile::tempdir()?;
        let p_cur = dir.path().join("current");
        let p_end = dir.path().join("end");
        let p_start = dir.path().join("start");
        fs::write(&p_cur, current)?;
        fs::write(&p_end, turn_end)?;
        fs::write(&p_start, turn_start)?;

        let out = self
            .git_cmd(shadow)
            .args(["merge-file", "-p"])
            .arg(&p_cur)
            .arg(&p_end)
            .arg(&p_start)
            .output()?;
        if out.status.success() {
            Ok(Some(out.stdout))
        } else {
            Ok(None)
        }
    }
}

pub fn store_for_workdir(canon_workdir: &Path) -> PathBuf {
    let base_name = canon_workdir
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "work".into());
    let safe_name: String = base_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(40)
        .collect();
    let mut hasher = Sha256::new();
    hasher.update(canon_workdir.to_string_lossy().as_bytes());
    let hex_hash = hex::encode(hasher.finalize());
    freehand_home()
        .join("snapshots")
        .join(format!("{}-{}", safe_name, &hex_hash[..16]))
}

fn project_git_common_dir(workdir: &Path) -> Result<PathBuf> {
    let out = Command::new("git")
        .args(["rev-parse", "--git-common-dir"])
        .current_dir(workdir)
        .output()?;
    if !out.status.success() {
        return Err(anyhow!("not a git repository"));
    }
    let raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let p = PathBuf::from(&raw);
    if p.is_absolute() {
        Ok(p)
    } else {
        Ok(workdir.join(p))
    }
}

fn validate_safe_rel_path(workdir: &Path, rel: &str) -> Result<()> {
    let p = Path::new(rel);
    if p.is_absolute() {
        bail!("refusing absolute path in snapshot: {rel}");
    }
    for comp in p.components() {
        match comp {
            std::path::Component::ParentDir => bail!("refusing '..' path in snapshot: {rel}"),
            std::path::Component::Normal(os) if os == ".git" => {
                bail!("refusing nested .git path in snapshot: {rel}")
            }
            _ => {}
        }
    }
    let full = workdir.join(p);
    if let Some(parent) = full.parent() {
        if parent.exists() {
            let canon_parent = fs::canonicalize(parent)?;
            if !canon_parent.starts_with(workdir) {
                bail!("refusing symlink escape outside workdir: {rel}");
            }
        }
    }
    Ok(())
}

fn now_f64() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}
