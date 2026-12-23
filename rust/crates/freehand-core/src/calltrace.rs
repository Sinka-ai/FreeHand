use crate::config::{ensure_dir_0700, freehand_home};
use crate::providers::TokenUsage;
use crate::session::{now_unix, SessionHandle};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

pub const FRAME_ITEMS_HOLE: &str = "<items>";

/// Returns `~/.freehand/trace/<session_id>`, strictly outside the model's session directory.
pub fn trace_dir_for_session(session_id: &str) -> PathBuf {
    freehand_home().join("trace").join(session_id)
}

/// Matches Python `calltrace.trace_dir(root)`: `~/.freehand/trace/<id>` when under `sessions/`,
/// else a hidden sibling `.<name>.trace`.
pub fn trace_dir_for_path(session_dir: &Path) -> PathBuf {
    let parent_is_sessions = session_dir
        .parent()
        .and_then(|p| p.file_name())
        .map(|n| n == "sessions")
        .unwrap_or(false);
    let name = session_dir
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "session".into());
    if parent_is_sessions {
        if let Some(grand) = session_dir.parent().and_then(|p| p.parent()) {
            return grand.join("trace").join(name);
        }
    }
    session_dir
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(format!(".{name}.trace"))
}

fn sha256_str(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

fn round_ts() -> f64 {
    (now_unix() * 1000.0).round() / 1000.0
}

/// Out-of-session lossless content-addressed call tracer (`blobs.jsonl` + `requests.jsonl`).
pub struct CallTrace {
    pub dir: PathBuf,
    pub blobs_path: PathBuf,
    pub requests_path: PathBuf,
    seen: HashSet<String>,
    pub n: usize,
    last_hashes: Vec<String>,
}

impl CallTrace {
    pub fn open(session_id: &str) -> Result<Self> {
        Self::open_at(&trace_dir_for_session(session_id))
    }

    pub fn open_for_session_dir(session_dir: &Path) -> Result<Self> {
        Self::open_at(&trace_dir_for_path(session_dir))
    }

    pub fn open_at(dir: &Path) -> Result<Self> {
        ensure_dir_0700(dir)?;
        let blobs_path = dir.join("blobs.jsonl");
        let requests_path = dir.join("requests.jsonl");
        let mut seen = HashSet::new();

        if let Ok(raw) = fs::read_to_string(&blobs_path) {
            for line in raw.lines() {
                if let Ok(v) = serde_json::from_str::<Value>(line) {
                    if let Some(h) = v.get("h").and_then(|x| x.as_str()) {
                        seen.insert(h.to_string());
                    }
                }
            }
        }

        let mut n = 0usize;
        let mut last_hashes: Vec<String> = Vec::new();
        if let Ok(raw) = fs::read_to_string(&requests_path) {
            for line in raw.lines() {
                let Ok(rec) = serde_json::from_str::<Value>(line) else {
                    continue;
                };
                if rec.get("kind").and_then(|k| k.as_str()) == Some("request") {
                    if let Some(req_n) = rec.get("n").and_then(|v| v.as_u64()) {
                        n = req_n as usize;
                    }
                    let keep = rec
                        .get("keep")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0) as usize;
                    let mut next_list: Vec<String> =
                        last_hashes.iter().take(keep.min(last_hashes.len())).cloned().collect();
                    if let Some(add_arr) = rec.get("add").and_then(|v| v.as_array()) {
                        for item_h in add_arr {
                            if let Some(hs) = item_h.as_str() {
                                next_list.push(hs.to_string());
                            }
                        }
                    }
                    last_hashes = next_list;
                }
            }
        }

        Ok(Self {
            dir: dir.to_path_buf(),
            blobs_path,
            requests_path,
            seen,
            n,
            last_hashes,
        })
    }

    /// Content-addresses any JSON value into `blobs.jsonl` once, returning its SHA-256 hex digest.
    pub fn put_blob(&mut self, value: &Value) -> Result<String> {
        let canonical = serde_json::to_string(value)?;
        let hash = sha256_str(canonical.as_bytes());
        if !self.seen.contains(&hash) {
            let mut f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.blobs_path)
                .with_context(|| format!("failed opening {}", self.blobs_path.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&self.blobs_path, fs::Permissions::from_mode(0o600));
            }
            writeln!(f, "{{\"h\":\"{hash}\",\"v\":{canonical}}}")?;
            self.seen.insert(hash.clone());
        }
        Ok(hash)
    }

    fn append_record(&self, rec: &Value) -> Result<()> {
        let line = serde_json::to_string(rec)?;
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.requests_path)
            .with_context(|| format!("failed opening {}", self.requests_path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&self.requests_path, fs::Permissions::from_mode(0o600));
        }
        writeln!(f, "{line}")?;
        Ok(())
    }

    /// Logs an outgoing model request body whose item array lives under `items_key` (`"input"` or `"messages"`).
    /// Returns the sequential 1-based request number `n`.
    pub fn record_request(&mut self, body: &Value, items_key: &str, turn: u64) -> Result<usize> {
        let Some(body_obj) = body.as_object() else {
            bail!("request body must be a JSON object");
        };
        let items_slice: &[Value] = body_obj
            .get(items_key)
            .and_then(|v| v.as_array())
            .map(|v| v.as_slice())
            .unwrap_or(&[]);

        let mut hs = Vec::with_capacity(items_slice.len());
        for it in items_slice {
            hs.push(self.put_blob(it)?);
        }

        let mut keep = 0usize;
        let common_cap = hs.len().min(self.last_hashes.len());
        while keep < common_cap && hs[keep] == self.last_hashes[keep] {
            keep += 1;
        }

        let mut frame_obj = body_obj.clone();
        frame_obj.insert(items_key.to_string(), Value::String(FRAME_ITEMS_HOLE.into()));
        let frame_val = Value::Object(frame_obj);
        let frame_hash = self.put_blob(&frame_val)?;

        // Compute SHA-256 over the exact serialized request JSON
        let mut exact_obj = body_obj.clone();
        exact_obj.insert(items_key.to_string(), Value::Array(items_slice.to_vec()));
        let raw_bytes = serde_json::to_vec(&Value::Object(exact_obj))?;
        let sha = sha256_str(&raw_bytes);

        self.n += 1;
        let req_n = self.n;
        let add_slice = &hs[keep..];
        let rec = json!({
            "n": req_n,
            "kind": "request",
            "ts": round_ts(),
            "turn": turn,
            "frame": frame_hash,
            "key": items_key,
            "keep": keep,
            "add": add_slice,
            "items": hs.len(),
            "sha": sha,
            "bytes": raw_bytes.len(),
        });
        self.append_record(&rec)?;
        self.last_hashes = hs;
        Ok(req_n)
    }

    /// Logs a successful model response for request `n`.
    pub fn record_response_ok(
        &mut self,
        n: usize,
        latency_s: f64,
        output_items: &[Value],
        usage: &TokenUsage,
    ) -> Result<()> {
        let mut out_hashes = Vec::with_capacity(output_items.len());
        for it in output_items {
            out_hashes.push(self.put_blob(it)?);
        }
        let rec = json!({
            "n": n,
            "kind": "response",
            "ts": round_ts(),
            "ok": true,
            "latency_s": (latency_s * 1000.0).round() / 1000.0,
            "output": out_hashes,
            "usage": {
                "input_tokens": usage.input_tokens,
                "cached_tokens": usage.cached_tokens,
                "cache_write_tokens": usage.cache_write_tokens,
                "output_tokens": usage.output_tokens,
            }
        });
        self.append_record(&rec)
    }

    /// Logs a failed model response attempt for request `n`.
    pub fn record_response_err(
        &mut self,
        n: usize,
        latency_s: f64,
        status: Option<u16>,
        error: &str,
    ) -> Result<()> {
        let rec = json!({
            "n": n,
            "kind": "response",
            "ts": round_ts(),
            "ok": false,
            "latency_s": (latency_s * 1000.0).round() / 1000.0,
            "status": status,
            "error": error,
        });
        self.append_record(&rec)
    }

    /// Logs a `transcript_edit` (or `compaction`) event with full content-addressed before/after blob refs.
    pub fn record_edit(
        &mut self,
        turn: u64,
        when: &str,
        before_items: &[Value],
        after_items: &[Value],
    ) -> Result<()> {
        let mut before_hashes = Vec::with_capacity(before_items.len());
        for it in before_items {
            before_hashes.push(self.put_blob(it)?);
        }
        let mut after_hashes = Vec::with_capacity(after_items.len());
        for it in after_items {
            after_hashes.push(self.put_blob(it)?);
        }
        let before_set: HashSet<&str> = before_hashes.iter().map(|s| s.as_str()).collect();
        let after_set: HashSet<&str> = after_hashes.iter().map(|s| s.as_str()).collect();

        let removed: Vec<String> = before_hashes
            .iter()
            .filter(|h| !after_set.contains(h.as_str()))
            .cloned()
            .collect();
        let added: Vec<String> = after_hashes
            .iter()
            .filter(|h| !before_set.contains(h.as_str()))
            .cloned()
            .collect();

        let rec = json!({
            "kind": "edit",
            "ts": round_ts(),
            "turn": turn,
            "when": when,
            "before": before_hashes,
            "removed": removed,
            "added": added,
            "after": after_hashes,
        });
        self.append_record(&rec)
    }

    /// Logs an auxiliary note (e.g. streamed reasoning summary) attached to request `n`.
    pub fn record_note(&mut self, n: Option<usize>, kind: &str, payload: Value) -> Result<()> {
        let mut obj = match payload {
            Value::Object(m) => m,
            other => {
                let mut m = serde_json::Map::new();
                m.insert("data".into(), other);
                m
            }
        };
        obj.insert("n".into(), json!(n));
        obj.insert("kind".into(), json!(kind));
        obj.insert("ts".into(), json!(round_ts()));
        self.append_record(&Value::Object(obj))
    }
}

/// Reconstructs exact model requests, responses, and context edits from `~/.freehand/trace/<session_id>/`.
pub struct TraceReader {
    pub dir: PathBuf,
    pub blobs: HashMap<String, Value>,
    pub requests: BTreeMap<usize, Value>,
    pub request_item_lists: BTreeMap<usize, Vec<String>>,
    pub responses: BTreeMap<usize, Vec<Value>>,
    pub edits: Vec<Value>,
    pub notes: Vec<Value>,
}

impl TraceReader {
    pub fn open_at(dir: &Path) -> Result<Self> {
        let mut blobs = HashMap::new();
        let blobs_path = dir.join("blobs.jsonl");
        if let Ok(raw) = fs::read_to_string(&blobs_path) {
            for line in raw.lines() {
                let Ok(rec) = serde_json::from_str::<Value>(line) else {
                    continue;
                };
                if let (Some(h), Some(v)) = (rec.get("h").and_then(|x| x.as_str()), rec.get("v")) {
                    blobs.insert(h.to_string(), v.clone());
                }
            }
        }

        let mut requests = BTreeMap::new();
        let mut request_item_lists = BTreeMap::new();
        let mut responses: BTreeMap<usize, Vec<Value>> = BTreeMap::new();
        let mut edits = Vec::new();
        let mut notes = Vec::new();
        let mut last: Vec<String> = Vec::new();

        let req_path = dir.join("requests.jsonl");
        if let Ok(raw) = fs::read_to_string(&req_path) {
            for line in raw.lines() {
                let Ok(rec) = serde_json::from_str::<Value>(line) else {
                    continue;
                };
                match rec.get("kind").and_then(|k| k.as_str()).unwrap_or("") {
                    "request" => {
                        let Some(n) = rec.get("n").and_then(|v| v.as_u64()).map(|v| v as usize)
                        else {
                            continue;
                        };
                        let keep = rec
                            .get("keep")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0) as usize;
                        let mut cur: Vec<String> =
                            last.iter().take(keep.min(last.len())).cloned().collect();
                        if let Some(add) = rec.get("add").and_then(|a| a.as_array()) {
                            for h in add {
                                if let Some(hs) = h.as_str() {
                                    cur.push(hs.to_string());
                                }
                            }
                        }
                        last = cur.clone();
                        request_item_lists.insert(n, cur);
                        requests.insert(n, rec);
                    }
                    "response" => {
                        if let Some(n) = rec.get("n").and_then(|v| v.as_u64()).map(|v| v as usize)
                        {
                            responses.entry(n).or_default().push(rec);
                        }
                    }
                    "edit" => edits.push(rec),
                    _ => notes.push(rec),
                }
            }
        }

        Ok(Self {
            dir: dir.to_path_buf(),
            blobs,
            requests,
            request_item_lists,
            responses,
            edits,
            notes,
        })
    }

    /// Rebuilds request `n` exactly as sent over the wire.
    pub fn rebuild_request_body(&self, n: usize) -> Result<Value> {
        let rec = self
            .requests
            .get(&n)
            .ok_or_else(|| anyhow!("request #{n} not found in trace"))?;
        let frame_hash = rec
            .get("frame")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("request #{n} missing frame hash"))?;
        let key = rec
            .get("key")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("request #{n} missing items key"))?;
        let frame_val = self
            .blobs
            .get(frame_hash)
            .ok_or_else(|| anyhow!("missing frame blob {frame_hash}"))?
            .clone();
        let mut frame_obj = frame_val
            .as_object()
            .cloned()
            .ok_or_else(|| anyhow!("frame blob is not a JSON object"))?;

        let item_hashes = self
            .request_item_lists
            .get(&n)
            .ok_or_else(|| anyhow!("missing item list for request #{n}"))?;
        let mut items = Vec::with_capacity(item_hashes.len());
        for h in item_hashes {
            let item = self
                .blobs
                .get(h)
                .ok_or_else(|| anyhow!("missing item blob {h}"))?
                .clone();
            items.push(item);
        }

        if let Some(points) = rec.get("cache_points").and_then(|v| v.as_array()) {
            for pt in points {
                if let Some(idx) = pt.as_u64().map(|u| u as usize) {
                    if let Some(msg_obj) = items.get_mut(idx).and_then(|m| m.as_object_mut()) {
                        if let Some(arr) = msg_obj.get_mut("content").and_then(|c| c.as_array_mut())
                        {
                            if let Some(last_blk) = arr.last_mut().and_then(|b| b.as_object_mut()) {
                                last_blk
                                    .insert("cache_control".into(), json!({"type": "ephemeral"}));
                            }
                        }
                    }
                }
            }
        }

        frame_obj.insert(key.to_string(), Value::Array(items));
        Ok(Value::Object(frame_obj))
    }

    /// Checks whether the rebuilt JSON of request `n` matches the recorded wire SHA-256 hash.
    pub fn check_request_hash(&self, n: usize) -> Result<bool> {
        let rec = self
            .requests
            .get(&n)
            .ok_or_else(|| anyhow!("request #{n} not found in trace"))?;
        let expected_sha = rec
            .get("sha")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("request #{n} missing sha"))?;
        let rebuilt = self.rebuild_request_body(n)?;
        let raw = serde_json::to_vec(&rebuilt)?;
        Ok(sha256_str(&raw) == expected_sha)
    }

    /// Reconstructs output items from a successful response to request `n`, if any.
    pub fn response_output(&self, n: usize) -> Option<Vec<Value>> {
        let list = self.responses.get(&n)?;
        for resp in list.iter().rev() {
            if resp.get("ok").and_then(|v| v.as_bool()) == Some(true) {
                if let Some(arr) = resp.get("output").and_then(|v| v.as_array()) {
                    let mut out = Vec::with_capacity(arr.len());
                    for h in arr {
                        let hs = h.as_str()?;
                        out.push(self.blobs.get(hs)?.clone());
                    }
                    return Some(out);
                }
            }
        }
        None
    }
}

fn resolve_session_trace_dir(session_id_or_prefix: &str) -> Result<(String, PathBuf)> {
    let direct = trace_dir_for_session(session_id_or_prefix);
    if direct.is_dir() {
        return Ok((session_id_or_prefix.to_string(), direct));
    }
    if let Ok(sess) = SessionHandle::load_by_id_or_prefix(session_id_or_prefix) {
        let tdir = trace_dir_for_path(&sess.dir);
        return Ok((sess.id, tdir));
    }
    // Prefix search directly in ~/.freehand/trace/
    let trace_root = freehand_home().join("trace");
    if let Ok(entries) = fs::read_dir(&trace_root) {
        let mut matches: Vec<(String, PathBuf)> = entries
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().to_string();
                if name.starts_with(session_id_or_prefix) && e.path().is_dir() {
                    Some((name, e.path()))
                } else {
                    None
                }
            })
            .collect();
        matches.sort_by(|a, b| a.0.cmp(&b.0));
        if let Some(found) = matches.pop() {
            return Ok(found);
        }
    }
    Err(anyhow!(
        "no call trace found for session '{session_id_or_prefix}'"
    ))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceRequestSummary {
    pub n: usize,
    pub turn: u64,
    pub ts: f64,
    pub items: usize,
    pub new_items: usize,
    pub bytes: usize,
    pub sha: String,
    pub ok: Option<bool>,
    pub status: Option<u16>,
    pub error: Option<String>,
    pub latency_s: Option<f64>,
    pub input_tokens: u64,
    pub output_tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceEditSummary {
    pub turn: u64,
    pub ts: f64,
    pub when: String,
    pub removed_count: usize,
    pub added_count: usize,
    pub after_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceInspectReport {
    pub session_id: String,
    pub trace_dir: PathBuf,
    pub trace_bytes: u64,
    pub total_requests: usize,
    pub failed_requests: usize,
    pub requests: Vec<TraceRequestSummary>,
    pub edits: Vec<TraceEditSummary>,
    pub selected_request: Option<usize>,
    pub selected_request_body: Option<Value>,
    pub selected_response_output: Option<Vec<Value>>,
    pub selected_hash_valid: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceVerifyReport {
    pub session_id: String,
    pub total_requests: usize,
    pub valid_requests: usize,
    pub invalid_request_numbers: Vec<usize>,
    pub all_valid: bool,
}

/// Inspects a session's lossless call trace (overall summary + optional reconstructed request `request_n`).
pub fn inspect_trace(session_id: &str, request_n: Option<usize>) -> Result<TraceInspectReport> {
    let (resolved_id, tdir) = resolve_session_trace_dir(session_id)?;
    let reader = TraceReader::open_at(&tdir)?;
    if reader.requests.is_empty() {
        bail!("session '{resolved_id}' has no recorded call trace requests");
    }

    let trace_bytes: u64 = fs::read_dir(&tdir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.metadata().ok().map(|m| m.len()))
        .sum();

    let mut failed_requests = 0usize;
    let mut req_summaries = Vec::with_capacity(reader.requests.len());

    for (&n, rec) in &reader.requests {
        let turn = rec.get("turn").and_then(|v| v.as_u64()).unwrap_or(0);
        let ts = rec.get("ts").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let items = rec.get("items").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let new_items = rec
            .get("add")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        let bytes = rec.get("bytes").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let sha = rec
            .get("sha")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let last_resp = reader.responses.get(&n).and_then(|v| v.last());
        if let Some(resps) = reader.responses.get(&n) {
            failed_requests += resps
                .iter()
                .filter(|r| r.get("ok").and_then(|b| b.as_bool()) == Some(false))
                .count();
        }
        let ok = last_resp.and_then(|r| r.get("ok").and_then(|b| b.as_bool()));
        let status = last_resp
            .and_then(|r| r.get("status").and_then(|s| s.as_u64()))
            .map(|s| s as u16);
        let error = last_resp
            .and_then(|r| r.get("error").and_then(|s| s.as_str()))
            .map(|s| s.to_string());
        let latency_s = last_resp.and_then(|r| r.get("latency_s").and_then(|f| f.as_f64()));
        let usage = last_resp.and_then(|r| r.get("usage"));
        let input_tokens = usage
            .and_then(|u| u.get("input_tokens").and_then(|v| v.as_u64()))
            .unwrap_or(0);
        let output_tokens = usage
            .and_then(|u| u.get("output_tokens").and_then(|v| v.as_u64()))
            .unwrap_or(0);

        req_summaries.push(TraceRequestSummary {
            n,
            turn,
            ts,
            items,
            new_items,
            bytes,
            sha,
            ok,
            status,
            error,
            latency_s,
            input_tokens,
            output_tokens,
        });
    }

    let edits = reader
        .edits
        .iter()
        .map(|ev| TraceEditSummary {
            turn: ev.get("turn").and_then(|v| v.as_u64()).unwrap_or(0),
            ts: ev.get("ts").and_then(|v| v.as_f64()).unwrap_or(0.0),
            when: ev
                .get("when")
                .and_then(|v| v.as_str())
                .unwrap_or("mid-turn")
                .to_string(),
            removed_count: ev
                .get("removed")
                .and_then(|v| v.as_array())
                .map(|a| a.len())
                .unwrap_or(0),
            added_count: ev
                .get("added")
                .and_then(|v| v.as_array())
                .map(|a| a.len())
                .unwrap_or(0),
            after_count: ev
                .get("after")
                .and_then(|v| v.as_array())
                .map(|a| a.len())
                .unwrap_or(0),
        })
        .collect();

    let (selected_request_body, selected_response_output, selected_hash_valid) =
        if let Some(n) = request_n {
            let body = reader.rebuild_request_body(n)?;
            let out = reader.response_output(n);
            let valid = reader.check_request_hash(n)?;
            (Some(body), out, Some(valid))
        } else {
            (None, None, None)
        };

    Ok(TraceInspectReport {
        session_id: resolved_id,
        trace_dir: tdir,
        trace_bytes,
        total_requests: reader.requests.len(),
        failed_requests,
        requests: req_summaries,
        edits,
        selected_request: request_n,
        selected_request_body,
        selected_response_output,
        selected_hash_valid,
    })
}

/// Verifies every recorded request in `~/.freehand/trace/<session_id>/` rebuilds byte-for-byte identically to its SHA-256 hash.
pub fn verify_trace(session_id: &str) -> Result<TraceVerifyReport> {
    let (resolved_id, tdir) = resolve_session_trace_dir(session_id)?;
    let reader = TraceReader::open_at(&tdir)?;
    if reader.requests.is_empty() {
        bail!("session '{resolved_id}' has no recorded call trace requests");
    }

    let mut invalid = Vec::new();
    for &n in reader.requests.keys() {
        match reader.check_request_hash(n) {
            Ok(true) => {}
            _ => invalid.push(n),
        }
    }
    let total = reader.requests.len();
    let valid = total - invalid.len();
    Ok(TraceVerifyReport {
        session_id: resolved_id,
        total_requests: total,
        valid_requests: valid,
        all_valid: invalid.is_empty(),
        invalid_request_numbers: invalid,
    })
}
