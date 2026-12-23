use crate::config::{
    freehand_home, lookup_pricing, write_atomic_0600, SessionConfig, TokenPricing, UserConfig,
};
use crate::providers::http_client;
use crate::session::{now_unix, sessions_root, SessionHandle};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use url::Url;

pub const DEFAULT_MODELS_CATALOG_URL: &str = "https://models.dev/api.json";
const EFFORT_LEVELS: &[&str] = &["none", "low", "medium", "high", "xhigh", "max"];

// =========================================================================
// 1. Cross-tool Token Usage Stats (Freehand, Codex, Claude Code)
// =========================================================================

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct UsageStatsRow {
    pub label: String,
    pub source: String,
    pub model: Option<String>,
    pub sessions: usize,
    pub calls: u64,
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    pub output_tokens: u64,
    pub estimated_cost_usd: f64,
    pub unpriced_input_tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct UsageStatsReport {
    pub days: u32,
    pub by_model: bool,
    pub rows: Vec<UsageStatsRow>,
    pub total_sessions: usize,
    pub total_calls: u64,
    pub total_input_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_output_tokens: u64,
    pub total_cost_usd: f64,
    pub formatted_table: String,
}

#[derive(Default)]
struct AccumTotals {
    sessions: HashSet<String>,
    calls: u64,
    input: u64,
    cached: u64,
    written: u64,
    output: u64,
    cost: f64,
    unpriced: u64,
}

impl AccumTotals {
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        sid: &str,
        model: Option<&str>,
        calls: u64,
        inp: u64,
        cached: u64,
        written: u64,
        out: u64,
        explicit_cost: Option<f64>,
    ) {
        self.sessions.insert(sid.to_string());
        self.calls += calls;
        self.input += inp;
        self.cached += cached;
        self.written += written;
        self.output += out;

        let resolved_cost =
            explicit_cost.or_else(|| estimate_tokens_cost(model, inp, cached, written, out));
        match resolved_cost {
            Some(c) => self.cost += c,
            None => self.unpriced += inp,
        }
    }
}

fn estimate_tokens_cost(
    model: Option<&str>,
    inp: u64,
    cached: u64,
    written: u64,
    out: u64,
) -> Option<f64> {
    let m = model?.trim();
    if m.is_empty() {
        return None;
    }
    let dummy_cfg = SessionConfig {
        model: m.to_string(),
        ..SessionConfig::default()
    };
    let rates: TokenPricing = lookup_pricing(&dummy_cfg, inp)?;
    let uncached = inp.saturating_sub(cached).saturating_sub(written);
    let cache_write_rate = if rates.cache_write > 0.0 {
        rates.cache_write
    } else {
        rates.input
    };
    Some(
        (uncached as f64) * rates.input
            + (cached as f64) * rates.cached_input
            + (written as f64) * cache_write_rate
            + (out as f64) * rates.output,
    )
}

fn file_mtime_unix(path: &Path) -> f64 {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn collect_freehand_sessions(
    fh_sessions_dir: &Path,
    since: f64,
    by_key: &mut BTreeMap<(String, String), AccumTotals>,
) {
    let Ok(entries) = fs::read_dir(fh_sessions_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_dir() {
            continue;
        }
        let Ok(sess) = SessionHandle::load_dir(&p) else {
            continue;
        };
        if sess.updated_ts() < since {
            continue;
        }
        let m = &sess.meta;
        if m.turn == 0 && m.input_tokens == 0 && m.output_tokens == 0 {
            continue;
        }
        let calls = m
            .extra
            .get("model_calls")
            .and_then(|v| v.as_u64())
            .unwrap_or(m.turn);
        let written = m
            .extra
            .get("cache_write_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let cost = if m.cost_known { Some(m.cost_usd) } else { None };
        let model = sess.config.model.clone();
        by_key
            .entry(("Freehand".into(), model.clone()))
            .or_default()
            .add(
                &sess.id,
                Some(&model),
                calls,
                m.input_tokens,
                m.cached_tokens,
                written,
                m.output_tokens,
                cost,
            );
    }
}

fn walk_rollout_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            walk_rollout_files(&p, out);
        } else if let Some(fname) = p.file_name().and_then(|n| n.to_str()) {
            if fname.starts_with("rollout-") && fname.ends_with(".jsonl") {
                out.push(p);
            }
        }
    }
}

fn collect_codex_sessions(
    codex_root: &Path,
    since: f64,
    by_key: &mut BTreeMap<(String, String), AccumTotals>,
) {
    if !codex_root.is_dir() {
        return;
    }
    let mut files = Vec::new();
    walk_rollout_files(codex_root, &mut files);
    for path in files {
        if file_mtime_unix(&path) < since {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let mut model: Option<String> = None;
        let mut last_total: Option<Value> = None;
        let mut calls = 0u64;

        for line in raw.lines() {
            let Ok(ev) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            let ev_type = ev.get("type").and_then(|t| t.as_str()).unwrap_or("");
            let payload = ev.get("payload");
            if ev_type == "turn_context" {
                if let Some(m) = payload
                    .and_then(|p| p.get("model"))
                    .and_then(|v| v.as_str())
                {
                    if !m.is_empty() {
                        model = Some(m.to_string());
                    }
                }
            } else if ev_type == "event_msg"
                && payload.and_then(|p| p.get("type")).and_then(|t| t.as_str())
                    == Some("token_count")
            {
                if let Some(info) = payload.and_then(|p| p.get("info")) {
                    if !info.is_null() {
                        calls += 1;
                        if let Some(tot) = info.get("total_token_usage") {
                            if !tot.is_null() {
                                last_total = Some(tot.clone());
                            }
                        }
                    }
                }
            }
        }

        if let Some(tot) = last_total {
            let sid = path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "codex".into());
            let model_str = model.clone().unwrap_or_else(|| "unknown".into());
            let inp = tot
                .get("input_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let cached = tot
                .get("cached_input_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let written = tot
                .get("cache_write_input_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let out = tot
                .get("output_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            by_key.entry(("Codex".into(), model_str)).or_default().add(
                &sid,
                model.as_deref(),
                calls,
                inp,
                cached,
                written,
                out,
                None,
            );
        }
    }
}

fn collect_claude_code_sessions(
    claude_projects_root: &Path,
    since: f64,
    by_key: &mut BTreeMap<(String, String), AccumTotals>,
) {
    let Ok(proj_dirs) = fs::read_dir(claude_projects_root) else {
        return;
    };
    for proj in proj_dirs.flatten() {
        if !proj.path().is_dir() {
            continue;
        }
        let Ok(files) = fs::read_dir(proj.path()) else {
            continue;
        };
        for fentry in files.flatten() {
            let path = fentry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
                continue;
            }
            if file_mtime_unix(&path) < since {
                continue;
            }
            let Ok(raw) = fs::read_to_string(&path) else {
                continue;
            };
            let sid = path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "claude".into());
            let mut seen_msgs: HashSet<(String, String)> = HashSet::new();

            for line in raw.lines() {
                let Ok(ev) = serde_json::from_str::<Value>(line) else {
                    continue;
                };
                if ev.get("type").and_then(|t| t.as_str()) != Some("assistant") {
                    continue;
                }
                let Some(msg) = ev.get("message") else {
                    continue;
                };
                let Some(u) = msg.get("usage") else {
                    continue;
                };
                let msg_id = msg
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let req_id = ev
                    .get("requestId")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if (!msg_id.is_empty() || !req_id.is_empty()) && !seen_msgs.insert((msg_id, req_id))
                {
                    continue;
                }

                let cache_read = u
                    .get("cache_read_input_tokens")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let cache_write = u
                    .get("cache_creation_input_tokens")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let raw_in = u.get("input_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                let out_tok = u.get("output_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                let model_opt = msg.get("model").and_then(|v| v.as_str());
                let model_label = model_opt.unwrap_or("unknown").to_string();

                by_key
                    .entry(("Claude Code".into(), model_label))
                    .or_default()
                    .add(
                        &sid,
                        model_opt,
                        1,
                        raw_in + cache_read + cache_write,
                        cache_read,
                        cache_write,
                        out_tok,
                        None,
                    );
            }
        }
    }
}

/// Scans `~/.freehand/sessions`, `~/.codex/sessions`, and `~/.claude/projects` JSONL logs
/// over the last `days` days and returns aggregated token usage and estimated API costs.
pub fn collect_usage_stats(days: u32, by_model: bool) -> UsageStatsReport {
    let user_home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
    let fh_dir = sessions_root();
    let codex_dir = std::env::var("FREEHAND_CODEX_SESSIONS_DIR")
        .ok()
        .map(PathBuf::from)
        .unwrap_or_else(|| user_home.join(".codex").join("sessions"));
    let claude_dir = std::env::var("FREEHAND_CLAUDE_PROJECTS_DIR")
        .ok()
        .map(PathBuf::from)
        .unwrap_or_else(|| user_home.join(".claude").join("projects"));

    collect_usage_stats_from_roots(days, by_model, &fh_dir, &codex_dir, &claude_dir)
}

pub fn collect_usage_stats_from_roots(
    days: u32,
    by_model: bool,
    fh_sessions_dir: &Path,
    codex_sessions_dir: &Path,
    claude_projects_dir: &Path,
) -> UsageStatsReport {
    let since = now_unix() - (days as f64) * 86_400.0;
    let mut raw_map: BTreeMap<(String, String), AccumTotals> = BTreeMap::new();

    collect_freehand_sessions(fh_sessions_dir, since, &mut raw_map);
    collect_codex_sessions(codex_sessions_dir, since, &mut raw_map);
    collect_claude_code_sessions(claude_projects_dir, since, &mut raw_map);

    let mut grouped: BTreeMap<String, (String, Option<String>, AccumTotals)> = BTreeMap::new();
    for ((source, model), acc) in raw_map {
        let (label, row_model) = if by_model {
            (format!("{source} · {model}"), Some(model))
        } else {
            (source.clone(), None)
        };
        let entry = grouped
            .entry(label)
            .or_insert_with(|| (source, row_model, AccumTotals::default()));
        entry.2.sessions.extend(acc.sessions);
        entry.2.calls += acc.calls;
        entry.2.input += acc.input;
        entry.2.cached += acc.cached;
        entry.2.written += acc.written;
        entry.2.output += acc.output;
        entry.2.cost += acc.cost;
        entry.2.unpriced += acc.unpriced;
    }

    let mut rows: Vec<UsageStatsRow> = grouped
        .into_iter()
        .map(|(label, (source, model, g))| UsageStatsRow {
            label,
            source,
            model,
            sessions: g.sessions.len(),
            calls: g.calls,
            input_tokens: g.input,
            cached_tokens: g.cached,
            cache_write_tokens: g.written,
            output_tokens: g.output,
            estimated_cost_usd: g.cost,
            unpriced_input_tokens: g.unpriced,
        })
        .collect();

    rows.sort_by_key(|row| std::cmp::Reverse(row.input_tokens));

    let width = rows
        .iter()
        .map(|r| r.label.chars().count())
        .max()
        .unwrap_or(8)
        .max(8);

    let mut table_lines = Vec::new();
    table_lines.push(format!(
        "{:width$}  sessions   calls     input  cached    output  est. cost at API prices",
        "",
        width = width
    ));
    for r in &rows {
        let cached_pct = if r.input_tokens > 0 {
            format!(
                "{:.0}%",
                (r.cached_tokens as f64 * 100.0) / (r.input_tokens as f64)
            )
        } else {
            "-".into()
        };
        let mut cost_str = format!("${:.2}", r.estimated_cost_usd);
        if r.unpriced_input_tokens > 0 {
            cost_str.push_str(" + unpriced");
        }
        table_lines.push(format!(
            "{:width$}  {:>8}  {:>6}  {:>7.2}M  {:>6}  {:>7.3}M  {}",
            r.label,
            r.sessions,
            r.calls,
            (r.input_tokens as f64) / 1_000_000.0,
            cached_pct,
            (r.output_tokens as f64) / 1_000_000.0,
            cost_str,
            width = width
        ));
    }

    let total_sessions = rows.iter().map(|r| r.sessions).sum();
    let total_calls = rows.iter().map(|r| r.calls).sum();
    let total_input_tokens = rows.iter().map(|r| r.input_tokens).sum();
    let total_cached_tokens = rows.iter().map(|r| r.cached_tokens).sum();
    let total_output_tokens = rows.iter().map(|r| r.output_tokens).sum();
    let total_cost_usd = rows.iter().map(|r| r.estimated_cost_usd).sum();

    UsageStatsReport {
        days,
        by_model,
        rows,
        total_sessions,
        total_calls,
        total_input_tokens,
        total_cached_tokens,
        total_output_tokens,
        total_cost_usd,
        formatted_table: table_lines.join("\n"),
    }
}

// =========================================================================
// 2. Garbage Collection (`run_garbage_collection`)
// =========================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GcAction {
    pub category: String,
    pub label: String,
    pub path: PathBuf,
    pub bytes: u64,
    pub removed: bool,
    pub skipped_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct GcReport {
    pub days: u32,
    pub dry_run: bool,
    pub freed_bytes: u64,
    pub git_gc_repos: usize,
    pub actions: Vec<GcAction>,
    pub summary_lines: Vec<String>,
}

fn is_symlink(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
}

fn check_real_path_within(root: &Path, candidate: &Path) -> bool {
    let Ok(canon_root) = fs::canonicalize(root) else {
        return false;
    };
    let Some(parent) = candidate.parent() else {
        return false;
    };
    let Ok(canon_parent) = fs::canonicalize(parent) else {
        return false;
    };
    if !canon_parent.starts_with(&canon_root) {
        return false;
    }
    // Check no intermediate component between root and candidate is a symlink
    if let Ok(rel) = candidate.strip_prefix(root) {
        let mut cur = root.to_path_buf();
        let comps: Vec<_> = rel.components().collect();
        for (i, comp) in comps.iter().enumerate() {
            cur.push(comp);
            if i + 1 < comps.len() && is_symlink(&cur) {
                return false;
            }
        }
    }
    true
}

fn compute_dir_or_file_bytes(path: &Path) -> u64 {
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
        let mut sum = 0u64;
        if let Ok(entries) = fs::read_dir(path) {
            for e in entries.flatten() {
                sum += compute_dir_or_file_bytes(&e.path());
            }
        }
        return sum;
    }
    0
}

fn remove_path_safely(path: &Path) -> std::io::Result<()> {
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() || meta.is_file() {
        fs::remove_file(path)
    } else if meta.is_dir() {
        fs::remove_dir_all(path)
    } else {
        Ok(())
    }
}

pub fn format_bytes_human(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

fn list_gc_dirs(root: &Path) -> std::io::Result<Vec<PathBuf>> {
    match fs::symlink_metadata(root) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Ok(meta) if meta.is_dir() => {}
        _ => return Err(std::io::Error::other("cannot enumerate session directory")),
    }
    let mut dirs = Vec::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_symlink() {
            return Err(std::io::Error::other("linked session directory"));
        }
        if kind.is_dir() {
            dirs.push(entry.path());
        }
    }
    Ok(dirs)
}

/// Prunes old `~/.freehand/trash`, orphaned `trace/`, old session `log/outputs`,
/// missing-workdir `snapshots/` (running `git gc --auto` on active snapshot repos), and rotated `web.log.*`.
pub fn run_garbage_collection(days: u32, dry_run: bool) -> GcReport {
    let home = freehand_home();
    let cutoff = now_unix() - (days as f64) * 86_400.0;
    let mut freed_bytes = 0u64;
    let mut git_gc_repos = 0usize;
    let mut actions = Vec::new();
    let mut summary_lines = Vec::new();

    let mut record_removal = |category: &str, label: String, target: PathBuf| {
        if !check_real_path_within(&home, &target) {
            let msg = format!(
                "  skipped {label}: reached through a symlink or outside {}",
                home.display()
            );
            summary_lines.push(msg.clone());
            actions.push(GcAction {
                category: category.into(),
                label,
                path: target,
                bytes: 0,
                removed: false,
                skipped_reason: Some(msg),
            });
            return false;
        }
        let size = compute_dir_or_file_bytes(&target);
        let verb = if dry_run { "would remove" } else { "removed" };
        let mut removed = dry_run;
        let mut skipped_reason = None;

        if !dry_run {
            match remove_path_safely(&target) {
                Ok(()) => {
                    removed = true;
                }
                Err(e) => {
                    removed = false;
                    skipped_reason = Some(e.to_string());
                }
            }
        }

        if removed {
            freed_bytes += size;
            summary_lines.push(format!("  {verb} {label} ({})", format_bytes_human(size)));
        } else if let Some(ref err) = skipped_reason {
            summary_lines.push(format!("  could not remove {label}: {err}"));
        }

        actions.push(GcAction {
            category: category.into(),
            label,
            path: target,
            bytes: size,
            removed: !dry_run && removed,
            skipped_reason,
        });
        removed
    };

    // 1. Old `~/.freehand/trash` entries
    let trash_dir = home.join("trash");
    let mut kept_trashed_ids: HashSet<String> = HashSet::new();
    let trash_paths = list_gc_dirs(&trash_dir);
    let mut can_prune_traces = trash_paths.is_ok();
    if let Ok(mut paths) = trash_paths {
        paths.sort();
        for entry in paths {
            let name = entry
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            let trashed_marker = entry.join(".trashed-at");
            let trashed_at = fs::read_to_string(&trashed_marker)
                .ok()
                .and_then(|s| s.trim().parse::<f64>().ok())
                .filter(|&ts| ts > 1_000_000.0)
                .unwrap_or_else(|| {
                    if trashed_marker.exists() {
                        file_mtime_unix(&trashed_marker)
                    } else {
                        file_mtime_unix(&entry)
                    }
                });

            if !(trashed_at > 0.0
                && trashed_at < cutoff
                && record_removal("trash", format!("trash/{name}"), entry))
            {
                kept_trashed_ids.insert(name.clone());
                if let Some((head, tail)) = name.rsplit_once('-') {
                    if tail.len() == 10 && tail.chars().all(|c| c.is_ascii_digit()) {
                        kept_trashed_ids.insert(head.to_string());
                    }
                }
            }
        }
    }

    let sess_dir = home.join("sessions");
    let mut known_session_ids: HashSet<String> = kept_trashed_ids;
    match list_gc_dirs(&sess_dir) {
        Ok(dirs) => {
            for path in dirs {
                if let Some(id) = path.file_name() {
                    known_session_ids.insert(id.to_string_lossy().to_string());
                }
            }
        }
        Err(_) => can_prune_traces = false,
    }
    let trace_root = home.join("trace");
    if can_prune_traces && trace_root.is_dir() && !is_symlink(&trace_root) {
        if let Ok(entries) = fs::read_dir(&trace_root) {
            let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            paths.sort();
            for entry in paths {
                if entry.is_dir() {
                    let name = entry
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_default();
                    if !known_session_ids.contains(&name) && !is_symlink(&entry) {
                        record_removal("trace", format!("trace/{name} (orphaned)"), entry);
                    }
                }
            }
        }
    }

    // 3. Old `sessions/*/log/outputs`
    if sess_dir.is_dir() && !is_symlink(&sess_dir) {
        if let Ok(entries) = fs::read_dir(&sess_dir) {
            let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            paths.sort();
            for entry in paths {
                let out_dir = entry.join("log").join("outputs");
                if !out_dir.is_dir() {
                    continue;
                }
                let has_files = fs::read_dir(&out_dir)
                    .ok()
                    .and_then(|mut it| it.next())
                    .is_some();
                if !has_files {
                    continue;
                }
                let meta_file = entry.join(".state").join("meta.json");
                let mtime = if meta_file.exists() {
                    file_mtime_unix(&meta_file)
                } else {
                    file_mtime_unix(&entry)
                };
                if mtime > 0.0 && mtime < cutoff {
                    let name = entry
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_default();
                    record_removal("outputs", format!("sessions/{name}/log/outputs"), out_dir);
                }
            }
        }
    }

    // 4. Stale `snapshots/*` with missing workdir + `git gc --auto` on live repos
    let snaps_dir = home.join("snapshots");
    if snaps_dir.is_dir() && !is_symlink(&snaps_dir) {
        if let Ok(entries) = fs::read_dir(&snaps_dir) {
            let mut repos: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            repos.sort();
            for repo in repos {
                if is_symlink(&repo) || !repo.is_dir() {
                    continue;
                }
                let name = repo
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default();
                let wf = repo.join("workdir");
                if wf.is_file() && !is_symlink(&wf) {
                    if let Ok(raw_target) = fs::read_to_string(&wf) {
                        let target = PathBuf::from(raw_target.trim());
                        let age = file_mtime_unix(&repo);
                        if target.is_absolute()
                            && matches!(target.try_exists(), Ok(false))
                            && age > 0.0
                            && age < cutoff
                        {
                            record_removal(
                                "snapshots",
                                format!("snapshots/{name} (missing workdir)"),
                                repo,
                            );
                            continue;
                        }
                    }
                }
                if !dry_run && repo.join("HEAD").exists() {
                    let gc_status = Command::new("git")
                        .arg(format!("--git-dir={}", repo.display()))
                        .args(["gc", "--auto", "--quiet"])
                        .output();
                    if matches!(gc_status, Ok(out) if out.status.success()) {
                        git_gc_repos += 1;
                    }
                }
            }
        }
    }

    // 5. Rotated `web.log.*` files
    if let Ok(entries) = fs::read_dir(&home) {
        let mut logs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                fs::symlink_metadata(p).is_ok_and(|meta| meta.is_file())
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .and_then(|s| s.strip_prefix("web.log."))
                        .is_some_and(|suffix| {
                            !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit())
                        })
            })
            .collect();
        logs.sort();
        for old_log in logs {
            let name = old_log
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            record_removal("logs", name, old_log);
        }
    }

    if !can_prune_traces {
        let msg = "Skipped trace cleanup: could not safely enumerate sessions and trash.";
        summary_lines.push(msg.to_owned());
        actions.push(GcAction {
            category: "trace".into(),
            label: "trace".into(),
            path: trace_root,
            bytes: 0,
            removed: false,
            skipped_reason: Some(msg.into()),
        });
    }
    GcReport {
        days,
        dry_run,
        freed_bytes,
        git_gc_repos,
        actions,
        summary_lines,
    }
}

// =========================================================================
// 3. Model Catalog Sync (`sync_models_catalog` from models.dev/api.json)
// =========================================================================

fn parse_effort_levels(options: Option<&Value>) -> Option<String> {
    let arr = options?.as_array()?;
    if arr.is_empty() {
        return Some(String::new());
    }
    let mut levels: BTreeSet<&str> = BTreeSet::new();
    let mut known = false;
    let mut toggle = false;

    for opt in arr {
        let kind = opt.get("type").and_then(|t| t.as_str()).unwrap_or("");
        if kind == "effort" {
            if let Some(vals) = opt.get("values").and_then(|v| v.as_array()) {
                known = true;
                for v in vals {
                    if let Some(s) = v.as_str() {
                        if let Some(&canon) = EFFORT_LEVELS.iter().find(|&&l| l == s) {
                            levels.insert(canon);
                        }
                    }
                }
            }
        } else if kind == "toggle" {
            known = true;
            toggle = true;
        }
    }
    if !known {
        return None;
    }
    if toggle {
        levels.insert("none");
        if levels.len() == 1 {
            levels.insert("high");
        }
    }
    let ordered: Vec<&str> = EFFORT_LEVELS
        .iter()
        .copied()
        .filter(|l| levels.contains(l))
        .collect();
    Some(ordered.join(" "))
}

/// Fetches the model catalog JSON from `catalog_url` (default `https://models.dev/api.json`)
/// and writes capabilities (`context_window`, `max_output_tokens`, `input_modalities`, `reasoning`),
/// per-service `efforts`, and per-token `pricing` to `~/.freehand/models.json` (`0600`).
/// Returns the number of synced model entries.
pub async fn sync_models_catalog(catalog_url: Option<&str>) -> Result<usize> {
    let user_cfg = UserConfig::load();
    let resolved_url = match catalog_url {
        Some(u) => u.trim().to_string(),
        None => user_cfg
            .extra
            .get("model_catalog_url")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|| DEFAULT_MODELS_CATALOG_URL.to_string()),
    };
    if resolved_url.is_empty() {
        return Ok(0);
    }

    let client = http_client()?;
    let resp = client
        .get(&resolved_url)
        .header("Accept", "application/json")
        .send()
        .await
        .with_context(|| format!("failed fetching model catalog from {resolved_url}"))?;
    if !resp.status().is_success() {
        anyhow::bail!(
            "model catalog {} returned HTTP {}",
            resolved_url,
            resp.status()
        );
    }
    let catalog: Value = resp
        .json()
        .await
        .context("invalid JSON in model catalog response")?;
    sync_models_catalog_from_value(&catalog)
}

/// Parses a `models.dev/api.json`-shaped catalog object and merges it into `~/.freehand/models.json`.
pub fn sync_models_catalog_from_value(catalog: &Value) -> Result<usize> {
    let Some(root_map) = catalog.as_object() else {
        return Ok(0);
    };

    #[derive(Clone, Default)]
    struct RawCap {
        context_window: Option<u64>,
        max_output_tokens: Option<u64>,
        input_modalities: Option<BTreeSet<String>>,
        reasoning: Option<bool>,
    }

    let mut groups: BTreeMap<String, Vec<RawCap>> = BTreeMap::new();
    let mut efforts_by_service: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    let mut pricing_and_names: BTreeMap<String, Map<String, Value>> = BTreeMap::new();

    for (prov_name, prov_val) in root_map {
        let Some(models_obj) = prov_val.get("models").and_then(|m| m.as_object()) else {
            continue;
        };
        let service_key = prov_val
            .get("api")
            .and_then(|a| a.as_str())
            .and_then(|u| Url::parse(u).ok())
            .and_then(|u| u.host_str().map(|h| h.to_string()))
            .unwrap_or_else(|| prov_name.clone());

        for (slug, info) in models_obj {
            if slug.trim().is_empty() || !info.is_object() {
                continue;
            }
            let limits = info.get("limit");
            let ctx = limits
                .and_then(|l| l.get("context"))
                .and_then(|v| v.as_u64())
                .filter(|&n| n > 0 && n <= 100_000_000);
            let max_out = limits
                .and_then(|l| l.get("output"))
                .and_then(|v| v.as_u64())
                .filter(|&n| n > 0 && n <= 100_000_000);
            let modalities = info
                .get("modalities")
                .and_then(|m| m.get("input"))
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().filter(|s| !s.is_empty()).map(|s| s.to_string()))
                        .collect::<BTreeSet<String>>()
                })
                .filter(|set| !set.is_empty());
            let reasoning = info.get("reasoning").and_then(|v| v.as_bool());

            if ctx.is_some() || max_out.is_some() || modalities.is_some() || reasoning.is_some() {
                groups.entry(slug.clone()).or_default().push(RawCap {
                    context_window: ctx,
                    max_output_tokens: max_out,
                    input_modalities: modalities,
                    reasoning,
                });
            }

            if let Some(levels) = parse_effort_levels(info.get("reasoning_options")) {
                let svc_entry = efforts_by_service.entry(service_key.clone()).or_default();
                if let Some(prev) = svc_entry.get(slug) {
                    let prev_set: HashSet<&str> = prev.split_whitespace().collect();
                    let next_vec: Vec<&str> = levels
                        .split_whitespace()
                        .filter(|l| prev_set.contains(l))
                        .collect();
                    svc_entry.insert(slug.clone(), next_vec.join(" "));
                } else {
                    svc_entry.insert(slug.clone(), levels);
                }
            }

            let mut extra = Map::new();
            if let Some(disp) = info.get("name").and_then(|v| v.as_str()) {
                if !disp.trim().is_empty() {
                    extra.insert("display_name".into(), json!(disp.trim()));
                }
            }
            if let Some(cost) = info.get("cost").and_then(|c| c.as_object()) {
                if let (Some(inp), Some(out)) = (
                    cost.get("input").and_then(|v| v.as_f64()),
                    cost.get("output").and_then(|v| v.as_f64()),
                ) {
                    let inp_tok = inp / 1_000_000.0;
                    let out_tok = out / 1_000_000.0;
                    let cr_tok = cost
                        .get("cache_read")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0)
                        / 1_000_000.0;
                    let cw_tok = cost
                        .get("cache_write")
                        .and_then(|v| v.as_f64())
                        .map(|w| w / 1_000_000.0)
                        .unwrap_or(inp_tok);
                    extra.insert(
                        "pricing".into(),
                        json!({
                            "input": inp_tok,
                            "cached_input": cr_tok,
                            "cache_write": cw_tok,
                            "output": out_tok,
                        }),
                    );
                }
            }
            if !extra.is_empty() {
                let bare = slug.rsplit('/').next().unwrap_or(slug).to_string();
                for key in [slug.clone(), bare] {
                    let slot = pricing_and_names.entry(key).or_default();
                    for (k, v) in &extra {
                        slot.insert(k.clone(), v.clone());
                    }
                }
            }
        }
    }

    // Add bare aliases for capabilities when they don't shadow an exact slug
    let mut aliases: BTreeMap<String, Vec<RawCap>> = BTreeMap::new();
    for (name, entries) in &groups {
        let bare = name.rsplit('/').next().unwrap_or(name);
        if !bare.is_empty() && !groups.contains_key(bare) {
            aliases
                .entry(bare.to_string())
                .or_default()
                .extend(entries.iter().cloned());
        }
    }
    for (alias, entries) in aliases {
        groups.insert(alias, entries);
    }

    let mut updates: BTreeMap<String, Map<String, Value>> = BTreeMap::new();
    for (name, entries) in groups {
        let mut obj = Map::new();
        if let Some(min_ctx) = entries.iter().filter_map(|e| e.context_window).min() {
            obj.insert("context_window".into(), json!(min_ctx));
        }
        if let Some(min_out) = entries.iter().filter_map(|e| e.max_output_tokens).min() {
            obj.insert("max_output_tokens".into(), json!(min_out));
        }
        let mod_sets: Vec<&BTreeSet<String>> = entries
            .iter()
            .filter_map(|e| e.input_modalities.as_ref())
            .collect();
        if let Some(first_set) = mod_sets.first() {
            let intersection: Vec<String> = (*first_set)
                .iter()
                .filter(|m| mod_sets[1..].iter().all(|s| s.contains(*m)))
                .cloned()
                .collect();
            if !intersection.is_empty() {
                obj.insert("input_modalities".into(), json!(intersection));
            }
        }
        let r_flags: Vec<bool> = entries.iter().filter_map(|e| e.reasoning).collect();
        if !r_flags.is_empty() {
            obj.insert("reasoning".into(), json!(r_flags.iter().all(|&b| b)));
        }
        updates.insert(name, obj);
    }

    for (name, extra) in pricing_and_names {
        let slot = updates.entry(name).or_default();
        for (k, v) in extra {
            slot.insert(k, v);
        }
    }

    if updates.is_empty() {
        return Ok(0);
    }

    let models_path = freehand_home().join("models.json");
    let existing_cache: Value = fs::read_to_string(&models_path)
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_else(|| json!({}));

    let mut known_models: Map<String, Value> = existing_cache
        .get("models")
        .and_then(|m| m.as_object())
        .cloned()
        .unwrap_or_default();

    let updated_count = updates.len();
    for (slug, new_fields) in updates {
        let mut merged = known_models
            .get(&slug)
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();
        for (k, v) in new_fields {
            merged.insert(k, v);
        }
        known_models.insert(slug, Value::Object(merged));
    }

    efforts_by_service.retain(|_, m| !m.is_empty());
    let efforts_val = if efforts_by_service.is_empty() {
        existing_cache
            .get("efforts")
            .cloned()
            .unwrap_or_else(|| json!({}))
    } else {
        serde_json::to_value(&efforts_by_service)?
    };

    let now = now_unix();
    let doc = json!({
        "fetched": now,
        "catalog_synced": now,
        "models": known_models,
        "efforts": efforts_val,
    });
    write_atomic_0600(&models_path, &serde_json::to_vec_pretty(&doc)?)?;
    Ok(updated_count)
}
