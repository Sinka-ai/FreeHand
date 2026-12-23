use crate::config::write_atomic_0600;
use anyhow::{anyhow, Context, Result};
use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub enum TranscriptEditOutcome {
    Unchanged,
    Invalid {
        error: String,
    },
    Adopted {
        before_items: usize,
        after_items: usize,
        tail_items: usize,
        tokens_before: u64,
        tokens_after: u64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextItemInfo {
    pub kind: String,
    pub chars: usize,
    pub preview: String,
    pub images: usize,
    pub tokens: u64,
}

#[derive(Debug, Clone)]
pub struct TranscriptManager {
    pub session_dir: PathBuf,
    pub items: Vec<Value>,
    pub transcript_sha: String,
    pub saved_len: usize,
    pub edited_pending: bool,
    last_saved_items: Vec<Value>,
    last_edit_pair: Option<(Vec<Value>, Vec<Value>)>,
}

impl TranscriptManager {
    pub fn transcript_path(session_dir: &Path) -> PathBuf {
        session_dir.join("transcript.json")
    }

    pub fn last_good_path(session_dir: &Path) -> PathBuf {
        session_dir.join(".state").join("transcript.last_good.json")
    }

    pub fn load_or_init(session_dir: &Path) -> Result<Self> {
        let t_path = Self::transcript_path(session_dir);
        let lg_path = Self::last_good_path(session_dir);
        fs::create_dir_all(session_dir.join(".state"))?;

        let (items, sha, restore) = match fs::read(&t_path) {
            Ok(raw) => match parse_transcript_bytes(&raw) {
                Ok(items) => (items, sha256_hex(&raw), false),
                Err(err) => {
                    let backup = fs::read(&lg_path)
                        .context(err)
                        .context("invalid transcript and no readable backup")?;
                    let items = parse_transcript_bytes(&backup)
                        .context("invalid transcript and backup; both files have been preserved")?;
                    (items, String::new(), true)
                }
            },
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                let items = match fs::read(&lg_path) {
                    Ok(raw) => parse_transcript_bytes(&raw).context("invalid transcript backup")?,
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => Vec::new(),
                    Err(err) => return Err(err.into()),
                };
                (items, String::new(), true)
            }
            Err(err) => return Err(err.into()),
        };
        let mut mgr = Self {
            session_dir: session_dir.to_path_buf(),
            saved_len: items.len(),
            last_saved_items: items.clone(),
            items,
            transcript_sha: sha,
            edited_pending: false,
            last_edit_pair: None,
        };
        if restore {
            mgr.save(true)?;
        }
        Ok(mgr)
    }

    pub fn save(&mut self, good: bool) -> Result<()> {
        self.capture_local_images();
        let envelope = json!({ "items": self.items });
        let bytes = serde_json::to_vec_pretty(&envelope)?;
        let t_path = Self::transcript_path(&self.session_dir);
        write_atomic_0600(&t_path, &bytes)?;
        self.transcript_sha = sha256_hex(&bytes);
        self.saved_len = self.items.len();
        self.last_saved_items = self.items.clone();

        if good && !self.edited_pending {
            let lg_path = Self::last_good_path(&self.session_dir);
            write_atomic_0600(&lg_path, &bytes)?;
        }
        Ok(())
    }

    /// Detects if the model (via `bash`) or user (via `/context`) edited `transcript.json` on disk.
    /// Preserves any `tail` items added during the current turn after `self.saved_len`.
    pub fn load_if_edited(&mut self) -> TranscriptEditOutcome {
        let t_path = Self::transcript_path(&self.session_dir);
        let Ok(raw) = fs::read(&t_path) else {
            return TranscriptEditOutcome::Unchanged;
        };
        let disk_sha = sha256_hex(&raw);
        if disk_sha == self.transcript_sha {
            return TranscriptEditOutcome::Unchanged;
        }

        match parse_transcript_bytes(&raw) {
            Err(e) => {
                // Suppress repeated error notifications for the exact same broken bytes
                self.transcript_sha = disk_sha;
                TranscriptEditOutcome::Invalid {
                    error: e.to_string(),
                }
            }
            Ok(disk_items) => {
                let before_items = self.saved_len.min(self.items.len());
                let before_slice = if !self.last_saved_items.is_empty() {
                    self.last_saved_items.clone()
                } else {
                    self.items[..before_items].to_vec()
                };
                let tokens_before = estimate_items_tokens(&self.items[..before_items]);
                let tokens_after = estimate_items_tokens(&disk_items);
                let tail: Vec<Value> = if self.saved_len < self.items.len() {
                    self.items[self.saved_len..].to_vec()
                } else {
                    Vec::new()
                };
                let after_items = disk_items.len();
                let tail_items = tail.len();
                self.last_edit_pair = Some((before_slice, disk_items.clone()));
                let mut merged = disk_items;
                merged.extend(tail);
                self.items = merged;
                self.edited_pending = true;
                self.capture_local_images();
                let _ = self.save(false);

                TranscriptEditOutcome::Adopted {
                    before_items,
                    after_items,
                    tail_items,
                    tokens_before,
                    tokens_after,
                }
            }
        }
    }

    /// Takes the `(before_items, after_items)` pair captured by the most recent `load_if_edited()`, if any.
    pub fn take_last_edit_pair(&mut self) -> Option<(Vec<Value>, Vec<Value>)> {
        self.last_edit_pair.take()
    }

    /// Restores `.state/transcript.last_good.json` when an API provider rejects the model's edited transcript.
    pub fn revert_to_last_good(&mut self) -> Result<()> {
        let lg_path = Self::last_good_path(&self.session_dir);
        let raw = fs::read(&lg_path)?;
        let items = parse_transcript_bytes(&raw)?;
        self.items = items;
        self.edited_pending = false;
        self.save(true)?;
        Ok(())
    }

    pub fn mark_call_accepted(&mut self) -> Result<()> {
        if self.edited_pending {
            self.edited_pending = false;
            self.save(true)?;
        }
        Ok(())
    }

    /// Freezes any local image file paths referenced in `transcript.json` into `<session_dir>/image-blobs/<sha256>`
    /// so subsequent working-tree edits or deletions never break conversation replay.
    fn capture_local_images(&mut self) {
        let mut workdir = None;
        for item in &mut self.items {
            if item["role"] == "user" {
                visit_images(&mut item["content"], &mut |url| {
                    if url.starts_with("data:")
                        || url.starts_with("freehand-image:")
                        || url.starts_with("http://")
                        || url.starts_with("https://")
                    {
                        return None;
                    }
                    let project = workdir.get_or_insert_with(|| {
                        let cfg: Value = crate::session::read_optional_json(
                            &self.session_dir.join("config.json"),
                        )
                        .ok()
                        .flatten()
                        .unwrap_or_default();
                        cfg["workdir"]
                            .as_str()
                            .map(PathBuf::from)
                            .unwrap_or_else(|| self.session_dir.clone())
                    });
                    freeze_path(url, &self.session_dir, project)
                });
            }
        }
    }

    pub fn materialize_for_wire(&self) -> Vec<Value> {
        let blobs = self.session_dir.join("image-blobs");
        let mut items = self.items.clone();
        for item in &mut items {
            if item["role"] == "user" {
                visit_images(&mut item["content"], &mut |url| {
                    let digest = url.strip_prefix("freehand-image:")?;
                    let bytes = verified_image_blob(&blobs, digest)?;
                    let mime = image_mime(&bytes)?;
                    let data = base64::engine::general_purpose::STANDARD.encode(bytes);
                    Some(format!("data:{mime};base64,{data}"))
                });
            }
        }
        items
    }

    pub fn push_user_message(&mut self, provider: &str, text: &str, image_data_urls: &[String]) {
        match provider {
            "openai-responses" | "azure" => {
                let mut content = vec![json!({ "type": "input_text", "text": text })];
                for url in image_data_urls {
                    content.push(json!({
                        "type": "input_image",
                        "image_url": url,
                        "detail": "auto"
                    }));
                }
                self.items.push(json!({
                    "type": "message",
                    "role": "user",
                    "content": content
                }));
            }
            "anthropic" | "bedrock" | "azure-claude" | "vertex-claude" => {
                let mut content = Vec::new();
                for url in image_data_urls {
                    if let Some((mime, b64)) = parse_data_url(url) {
                        content.push(json!({
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": mime,
                                "data": b64
                            }
                        }));
                    }
                }
                content.push(json!({ "type": "text", "text": text }));
                self.items.push(json!({
                    "role": "user",
                    "content": content
                }));
            }
            _ => {
                if image_data_urls.is_empty() {
                    self.items.push(json!({
                        "role": "user",
                        "content": text
                    }));
                } else {
                    let mut content = vec![json!({ "type": "text", "text": text })];
                    for url in image_data_urls {
                        content.push(json!({
                            "type": "image_url",
                            "image_url": { "url": url }
                        }));
                    }
                    self.items.push(json!({
                        "role": "user",
                        "content": content
                    }));
                }
            }
        }
    }

    pub fn push_harness_note(&mut self, provider: &str, note: &str) {
        match provider {
            "openai-responses" | "azure" => {
                self.items.push(json!({
                    "type": "message",
                    "role": "developer",
                    "content": [{ "type": "input_text", "text": note }]
                }));
            }
            "anthropic" | "bedrock" | "azure-claude" | "vertex-claude" => {
                self.items.push(json!({
                    "role": "user",
                    "content": [{ "type": "text", "text": note }]
                }));
            }
            _ => {
                self.items.push(json!({
                    "role": "user",
                    "content": note
                }));
            }
        }
    }

    pub fn push_tool_result(&mut self, provider: &str, call_id: &str, output: &str) {
        match provider {
            "openai-responses" | "azure" => {
                self.items.push(json!({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": output
                }));
            }
            "anthropic" | "bedrock" | "azure-claude" | "vertex-claude" => {
                self.items.push(json!({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": call_id,
                        "content": output
                    }]
                }));
            }
            _ => {
                self.items.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": output
                }));
            }
        }
    }

    pub fn summarize_context(&self) -> Vec<ContextItemInfo> {
        self.items.iter().map(classify_context_item).collect()
    }

    pub fn estimated_tokens(&self) -> u64 {
        estimate_items_tokens(&self.items)
    }
}

pub fn parse_transcript_bytes(raw: &[u8]) -> Result<Vec<Value>> {
    let v: Value = serde_json::from_slice(raw)?;
    let arr = if let Some(items) = v.get("items").and_then(|i| i.as_array()) {
        items.clone()
    } else if let Some(items) = v.as_array() {
        items.clone()
    } else {
        return Err(anyhow!(
            "transcript.json must be an object {{\"items\": [...]}} or a JSON array"
        ));
    };
    for (idx, el) in arr.iter().enumerate() {
        if !el.is_object() {
            return Err(anyhow!("transcript item #{idx} must be a JSON object"));
        }
    }
    Ok(arr)
}

pub fn estimate_items_tokens(items: &[Value]) -> u64 {
    let bytes: usize = items
        .iter()
        .map(|v| serde_json::to_string(v).map(|s| s.len()).unwrap_or(0))
        .sum();
    ((bytes as u64) / 4).max(1)
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

fn parse_data_url(url: &str) -> Option<(String, String)> {
    let rest = url.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(";base64,")?;
    Some((meta.to_string(), data.to_string()))
}

pub(crate) fn image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        Some("image/jpeg")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        Some("image/webp")
    } else {
        None
    }
}

fn visit_images(content: &mut Value, convert: &mut impl FnMut(&str) -> Option<String>) {
    let Some(blocks) = content.as_array_mut() else {
        return;
    };
    for block in blocks {
        if block["type"] == "tool_result" {
            visit_images(&mut block["content"], convert);
            continue;
        }
        let source = match block["type"].as_str() {
            Some("input_image" | "image_url") => &mut block["image_url"],
            Some("image") if block["source"]["type"] == "url" => &mut block["source"],
            _ => continue,
        };
        let Some(url) = source.as_str().or_else(|| source["url"].as_str()) else {
            continue;
        };
        let Some(new_url) = convert(url) else {
            continue;
        };
        if source.is_string() {
            *source = Value::String(new_url);
        } else if source["type"] == "url" && new_url.starts_with("data:") {
            if let Some((mime, data)) = parse_data_url(&new_url) {
                *source = json!({"type":"base64", "media_type":mime, "data":data});
            }
        } else {
            source["url"] = Value::String(new_url);
        }
    }
}

fn read_local_image(path: &Path) -> Option<Vec<u8>> {
    let meta = fs::symlink_metadata(path).ok()?;
    if !meta.is_file() || meta.len() > 20_000_000 {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    image_mime(&bytes)?;
    Some(bytes)
}

pub(crate) fn verified_image_blob(dir: &Path, digest: &str) -> Option<Vec<u8>> {
    if digest.len() != 64
        || !digest.bytes().all(|b| b.is_ascii_hexdigit())
        || !fs::symlink_metadata(dir).ok()?.is_dir()
    {
        return None;
    }
    let bytes = read_local_image(&dir.join(digest))?;
    (sha256_hex(&bytes) == digest).then_some(bytes)
}

fn freeze_path(raw: &str, session: &Path, workdir: &Path) -> Option<String> {
    let path = if raw.starts_with("file:") {
        url::Url::parse(raw).ok()?.to_file_path().ok()?
    } else {
        workdir.join(raw)
    };
    let path = path.canonicalize().ok()?;
    let uploads = session.join("images");
    let mut allowed = vec![workdir.to_owned(), std::env::temp_dir()];
    #[cfg(unix)]
    allowed.push(PathBuf::from("/tmp"));
    if fs::symlink_metadata(&uploads).is_ok_and(|m| m.is_dir()) {
        allowed.push(uploads);
    }
    if !allowed
        .iter()
        .any(|root| root.canonicalize().is_ok_and(|p| path.starts_with(p)))
    {
        return None;
    }
    let bytes = read_local_image(&path)?;
    let digest = sha256_hex(&bytes);
    let blobs = session.join("image-blobs");
    fs::create_dir_all(&blobs).ok()?;
    if !fs::symlink_metadata(&blobs).ok()?.is_dir() {
        return None;
    }
    if verified_image_blob(&blobs, &digest).is_none() {
        write_atomic_0600(&blobs.join(&digest), &bytes).ok()?;
    }
    Some(format!("freehand-image:{digest}"))
}

fn classify_context_item(item: &Value) -> ContextItemInfo {
    let raw = serde_json::to_string(item).unwrap_or_default();
    let chars = raw.chars().count();
    let tokens = ((raw.len() as u64) / 4).max(1);
    let item_type = item.get("type").and_then(|t| t.as_str()).unwrap_or("");
    let role = item.get("role").and_then(|r| r.as_str()).unwrap_or("");

    let (kind, preview, images) = if item_type == "reasoning" {
        ("reasoning", "[reasoning]".to_string(), 0)
    } else if item_type == "function_call" {
        let args = item.get("arguments").and_then(|a| a.as_str()).unwrap_or("");
        ("call", format!("bash {args}"), 0)
    } else if item_type == "function_call_output" || role == "tool" {
        let out = item
            .get("output")
            .or_else(|| item.get("content"))
            .and_then(|o| o.as_str())
            .unwrap_or("");
        ("result", first_line_preview(out), 0)
    } else {
        let text = extract_item_text(item);
        let imgs = count_images_in_item(item);
        let k = if role == "developer" || role == "system" || text.starts_with("[harness]") {
            "note"
        } else if role == "assistant" {
            if item.get("tool_calls").is_some()
                || item
                    .get("content")
                    .and_then(|c| c.as_array())
                    .map(|a| {
                        a.iter()
                            .any(|b| b.get("type").and_then(|t| t.as_str()) == Some("tool_use"))
                    })
                    .unwrap_or(false)
            {
                "call"
            } else {
                "assistant"
            }
        } else if item
            .get("content")
            .and_then(|c| c.as_array())
            .map(|a| {
                a.iter()
                    .any(|b| b.get("type").and_then(|t| t.as_str()) == Some("tool_result"))
            })
            .unwrap_or(false)
        {
            "result"
        } else {
            "user"
        };
        (k, first_line_preview(&text), imgs)
    };

    ContextItemInfo {
        kind: kind.to_string(),
        chars,
        preview,
        images,
        tokens,
    }
}

pub fn extract_item_text(item: &Value) -> String {
    if let Some(s) = item.get("content").and_then(|c| c.as_str()) {
        return s.to_string();
    }
    if let Some(arr) = item.get("content").and_then(|c| c.as_array()) {
        let mut parts = Vec::new();
        for block in arr {
            if let Some(t) = block.get("text").and_then(|v| v.as_str()) {
                parts.push(t);
            } else if let Some(t) = block.get("content").and_then(|v| v.as_str()) {
                parts.push(t);
            }
        }
        return parts.join("\n");
    }
    String::new()
}

fn count_images_in_item(item: &Value) -> usize {
    let Some(arr) = item.get("content").and_then(|c| c.as_array()) else {
        return 0;
    };
    arr.iter()
        .filter(|b| {
            matches!(
                b.get("type").and_then(|t| t.as_str()),
                Some("input_image" | "image" | "image_url")
            )
        })
        .count()
}

fn first_line_preview(s: &str) -> String {
    let trimmed = s.trim();
    let line = trimmed.lines().next().unwrap_or("");
    if line.chars().count() > 140 {
        let head: String = line.chars().take(140).collect();
        format!("{head}…")
    } else {
        line.to_string()
    }
}
