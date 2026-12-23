use crate::agent::fmt_commas;
use crate::session::SessionHandle;
use crate::VERSION;
use base64::Engine;
use chrono::{Local, TimeZone};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};

const MAX_HTML_OUTPUT_LINES: usize = 400;
const MAX_MD_OUTPUT_LINES: usize = 80;
const MAX_EMBED_IMAGE_BYTES: usize = 8_000_000;

const EXPORT_HTML_CSS: &str = r#"
:root { --bg:#ffffff; --fg:#1f2328; --dim:#6e7781; --card:#f6f8fa; --line:#d8dee4; --accent:#0e8a7e; --ok:#1a7f37;
  --err:#cf222e; --think:#6e56cf; --add:#dafbe1; --del:#ffebe9; --code:#eff1f3; --you:#eef6f5; }
@media (prefers-color-scheme: dark) { :root { --bg:#0d1117; --fg:#e6edf3; --dim:#8b949e; --card:#161b22; --line:#30363d;
  --accent:#4fd1c5; --ok:#4eba65; --err:#ff6b6b; --think:#a78bfa; --add:#12301d; --del:#3d1a20; --code:#1f242c; --you:#122624; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",
  Helvetica,Arial,sans-serif; }
main { max-width:880px; margin:0 auto; padding:40px 20px 80px; }
header h1 { font-size:24px; line-height:1.3; margin:0 0 8px; }
.meta { color:var(--dim); font-size:13px; }
.stats { display:flex; flex-wrap:wrap; gap:8px; margin:16px 0 32px; }
.stat { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:6px 12px; font-size:13px; }
.stat b { display:block; font-size:16px; }
.entry { margin:18px 0; }
.you { background:var(--you); border-left:3px solid var(--accent); border-radius:6px; padding:10px 14px;
  white-space:pre-wrap; overflow-wrap:anywhere; }
.label { font-size:12px; color:var(--dim); text-transform:uppercase; letter-spacing:.04em; margin-bottom:4px; }
.reply > :first-child { margin-top:0; } .reply > :last-child { margin-bottom:0; }
.reply pre, pre.out { background:var(--code); border-radius:6px; padding:10px 12px; overflow-x:auto; font-size:13px;
  line-height:1.45; }
code { font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:.92em; }
.reply :not(pre) > code { background:var(--code); padding:1px 5px; border-radius:4px; }
.reply blockquote { border-left:3px solid var(--line); margin:12px 0; padding:2px 14px; color:var(--dim); }
.reply table { border-collapse:collapse; margin:12px 0; } .reply td, .reply th { border:1px solid var(--line); padding:4px 10px; }
details.tool { border:1px solid var(--line); border-radius:8px; background:var(--card); }
details.tool > summary { cursor:pointer; padding:8px 12px; list-style:none; display:flex; gap:8px; align-items:baseline;
  font-size:14px; }
details.tool > summary::-webkit-details-marker { display:none; }
details.tool[open] > summary { border-bottom:1px solid var(--line); }
.dot { color:var(--ok); } .bad .dot { color:var(--err); } .thinking .dot { color:var(--think); }
.name { font-weight:600; } .arg { font-family:ui-monospace,Menlo,monospace; font-size:13px; overflow:hidden;
  text-overflow:ellipsis; white-space:nowrap; flex:1; min-width:0; } .side { color:var(--dim); font-size:12px; white-space:nowrap; }
details.tool .body { padding:4px 12px 12px; }
pre.out { margin:8px 0 0; white-space:pre-wrap; overflow-wrap:anywhere; }
.note { color:var(--dim); font-size:13px; text-align:center; margin:22px 0; }
.note::before, .note::after { content:"—"; margin:0 8px; color:var(--line); }
img.att { max-width:100%; border-radius:6px; border:1px solid var(--line); margin-top:8px; display:block; }
footer { color:var(--dim); font-size:12px; margin-top:48px; text-align:center; }
"#;

#[derive(Debug, Clone)]
enum ExportItem {
    User {
        text: String,
        images: usize,
        queued: bool,
    },
    SharedShell {
        command: String,
        output: String,
        rc: i64,
    },
    Thinking {
        text: String,
    },
    Assistant {
        text: String,
    },
    Bash {
        command: String,
        description: Option<String>,
        output: String,
        ok: bool,
        status: String,
    },
    ContextNote {
        note: String,
    },
}

fn strip_leading_context_block(text: &str) -> String {
    if text.starts_with("<context>") {
        if let Some((_, rest)) = text.split_once("</context>") {
            return rest.trim().to_string();
        }
        return String::new();
    }
    text.trim().to_string()
}

fn detect_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        Some("image/jpeg")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

fn file_to_data_url(path: &Path) -> Option<String> {
    let bytes = fs::read(path).ok()?;
    if bytes.is_empty() || bytes.len() > MAX_EMBED_IMAGE_BYTES {
        return None;
    }
    let mime = detect_image_mime(&bytes)?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
    Some(format!("data:{mime};base64,{b64}"))
}

/// Collects user-attached session image data URLs in chronological order from:
/// 1. `<session_dir>/images/*` (sorted by filename, Python & Web uploads)
/// 2. `transcript.json` user items (`data:image/...` or `freehand-image:<sha256>` in `<session_dir>/image-blobs/`)
fn collect_session_image_data_urls(session_dir: &Path) -> Vec<String> {
    let mut urls = Vec::new();

    let images_dir = session_dir.join("images");
    if images_dir.is_dir() {
        if let Ok(entries) = fs::read_dir(&images_dir) {
            let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            paths.sort();
            for p in paths {
                if let Some(u) = file_to_data_url(&p) {
                    urls.push(u);
                }
            }
        }
    }

    if !urls.is_empty() {
        return urls;
    }

    let blobs_dir = session_dir.join("image-blobs");
    let t_path = session_dir.join("transcript.json");
    if let Ok(raw) = fs::read_to_string(t_path) {
        if let Ok(doc) = serde_json::from_str::<Value>(&raw) {
            let arr = doc
                .get("items")
                .and_then(|i| i.as_array())
                .or_else(|| doc.as_array());
            if let Some(items) = arr {
                for item in items {
                    extract_data_urls_from_item(item, &blobs_dir, &mut urls);
                }
            }
        }
    }

    // Fallback: any blobs directly inside image-blobs/ if transcript was compacted
    if urls.is_empty() && blobs_dir.is_dir() {
        if let Ok(entries) = fs::read_dir(&blobs_dir) {
            let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            paths.sort();
            for p in paths {
                if let Some(u) = file_to_data_url(&p) {
                    urls.push(u);
                }
            }
        }
    }

    urls
}

fn extract_data_urls_from_item(val: &Value, blobs_dir: &Path, out: &mut Vec<String>) {
    match val {
        Value::Object(map) => {
            let kind = map.get("type").and_then(|t| t.as_str()).unwrap_or("");
            if kind == "input_image" {
                if let Some(u) = map.get("image_url").and_then(|v| v.as_str()) {
                    if let Some(resolved) = resolve_stored_image_ref(u, blobs_dir) {
                        out.push(resolved);
                    }
                }
            } else if kind == "image_url" {
                if let Some(u) = map.get("image_url").and_then(|iu| {
                    iu.get("url")
                        .and_then(|v| v.as_str())
                        .or_else(|| iu.as_str())
                }) {
                    if let Some(resolved) = resolve_stored_image_ref(u, blobs_dir) {
                        out.push(resolved);
                    }
                }
            } else if kind == "image" {
                if let Some(src) = map.get("source").and_then(|s| s.as_object()) {
                    if src.get("type").and_then(|t| t.as_str()) == Some("base64") {
                        if let (Some(mt), Some(d)) = (
                            src.get("media_type").and_then(|v| v.as_str()),
                            src.get("data").and_then(|v| v.as_str()),
                        ) {
                            out.push(format!("data:{mt};base64,{d}"));
                        }
                    } else if let Some(u) = src.get("url").and_then(|v| v.as_str()) {
                        if let Some(resolved) = resolve_stored_image_ref(u, blobs_dir) {
                            out.push(resolved);
                        }
                    }
                }
            } else {
                for v in map.values() {
                    extract_data_urls_from_item(v, blobs_dir, out);
                }
            }
        }
        Value::Array(arr) => {
            for v in arr {
                extract_data_urls_from_item(v, blobs_dir, out);
            }
        }
        _ => {}
    }
}

fn resolve_stored_image_ref(url_or_ref: &str, blobs_dir: &Path) -> Option<String> {
    if url_or_ref.starts_with("data:image/") {
        return Some(url_or_ref.to_string());
    }
    if let Some(hash) = url_or_ref.strip_prefix("freehand-image:") {
        return file_to_data_url(&blobs_dir.join(hash));
    }
    let p = Path::new(url_or_ref.strip_prefix("file://").unwrap_or(url_or_ref));
    if p.is_file() {
        return file_to_data_url(p);
    }
    None
}

/// Builds a unified chronological timeline from `<session_dir>/log/journal.jsonl`
/// (supporting both Rust and Python journal event schemas and rewinding cleanly on `"rewind"` entries).
fn load_export_timeline(session: &SessionHandle) -> Vec<ExportItem> {
    let j_path = session.dir.join("log").join("journal.jsonl");
    let Ok(raw) = fs::read_to_string(j_path) else {
        return Vec::new();
    };

    let mut items: Vec<ExportItem> = Vec::new();
    let mut pending_py_tool: Option<(String, Option<String>)> = None;

    for line in raw.lines() {
        let Ok(ev) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let kind = ev.get("kind").and_then(|k| k.as_str()).unwrap_or("");

        if matches!(kind, "user" | "assistant" | "rewind" | "interrupt") {
            if let Some((cmd, desc)) = pending_py_tool.take() {
                items.push(ExportItem::Bash {
                    command: cmd,
                    description: desc,
                    output: String::new(),
                    ok: false,
                    status: "interrupted".into(),
                });
            }
        }

        match kind {
            "rewind" => {
                let keep_users = ev.get("users").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let user_positions: Vec<usize> = items
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, it)| match it {
                        ExportItem::User { queued: false, .. } => Some(idx),
                        _ => None,
                    })
                    .collect();
                if keep_users < user_positions.len() {
                    items.truncate(user_positions[keep_users]);
                }
            }
            "user" => {
                let raw_txt = ev.get("text").and_then(|t| t.as_str()).unwrap_or("");
                if ev.get("context_only").and_then(|b| b.as_bool()) == Some(true) {
                    items.push(ExportItem::SharedShell {
                        command: String::new(),
                        output: raw_txt.to_string(),
                        rc: 0,
                    });
                } else {
                    items.push(ExportItem::User {
                        text: strip_leading_context_block(raw_txt),
                        images: ev.get("images").and_then(|i| i.as_u64()).unwrap_or(0) as usize,
                        queued: ev.get("queued").and_then(|b| b.as_bool()).unwrap_or(false),
                    });
                }
            }
            "shell" => {
                items.push(ExportItem::SharedShell {
                    command: ev
                        .get("command")
                        .and_then(|s| s.as_str())
                        .unwrap_or("")
                        .to_string(),
                    output: ev
                        .get("output")
                        .and_then(|s| s.as_str())
                        .unwrap_or("")
                        .to_string(),
                    rc: ev.get("rc").and_then(|i| i.as_i64()).unwrap_or(0),
                });
            }
            "thought" | "reasoning" => {
                let t = ev.get("text").and_then(|s| s.as_str()).unwrap_or("").trim();
                if !t.is_empty() {
                    items.push(ExportItem::Thinking {
                        text: t.to_string(),
                    });
                }
            }
            "assistant" => {
                let t = ev.get("text").and_then(|s| s.as_str()).unwrap_or("").trim();
                if !t.is_empty() {
                    items.push(ExportItem::Assistant {
                        text: t.to_string(),
                    });
                }
            }
            "tool" => {
                let args = ev.get("args");
                let cmd = args
                    .and_then(|a| a.get("command").and_then(|c| c.as_str()))
                    .unwrap_or("")
                    .to_string();
                let desc = args
                    .and_then(|a| a.get("description").and_then(|d| d.as_str()))
                    .map(|s| s.to_string());
                let ok = ev.get("ok").and_then(|b| b.as_bool()).unwrap_or(true);
                let status = ev
                    .get("status")
                    .and_then(|s| s.as_str())
                    .unwrap_or("")
                    .to_string();
                let output = ev
                    .get("output")
                    .and_then(|s| s.as_str())
                    .unwrap_or("")
                    .to_string();
                items.push(ExportItem::Bash {
                    command: cmd,
                    description: desc,
                    output,
                    ok,
                    status,
                });
            }
            "tool_call" => {
                let raw_args = ev.get("args").and_then(|s| s.as_str()).unwrap_or("{}");
                let parsed: Value = serde_json::from_str(raw_args).unwrap_or(Value::Null);
                let cmd = parsed
                    .get("command")
                    .and_then(|c| c.as_str())
                    .unwrap_or(raw_args)
                    .to_string();
                let desc = parsed
                    .get("description")
                    .and_then(|d| d.as_str())
                    .map(|s| s.to_string());
                pending_py_tool = Some((cmd, desc));
            }
            "tool_result" => {
                if let Some((cmd, desc)) = pending_py_tool.take() {
                    let exit_code = ev.get("exit_code").and_then(|v| v.as_i64()).unwrap_or(0);
                    let killed = ev.get("killed").and_then(|b| b.as_bool()).unwrap_or(false);
                    let dur = ev.get("duration_s").and_then(|f| f.as_f64());
                    let ok = exit_code == 0 && !killed;
                    let mut status = if killed {
                        "killed (timeout)".to_string()
                    } else {
                        format!("exit {exit_code}")
                    };
                    if let Some(d) = dur {
                        status.push_str(&format!(" · {d:.1}s"));
                    }
                    let mut out_text = String::new();
                    if let Some(out_file) = ev.get("output").and_then(|s| s.as_str()) {
                        if let Ok(file_str) = fs::read_to_string(out_file) {
                            let prefix = format!("$ {cmd}\n");
                            out_text = file_str
                                .strip_prefix(&prefix)
                                .unwrap_or(&file_str)
                                .to_string();
                        }
                    }
                    items.push(ExportItem::Bash {
                        command: cmd,
                        description: desc,
                        output: out_text,
                        ok,
                        status,
                    });
                }
            }
            "context_edit" | "transcript_edit" => {
                let note = if let Some(n) = ev.get("note").and_then(|s| s.as_str()) {
                    n.to_string()
                } else {
                    let b = ev.get("items_before").and_then(|v| v.as_u64()).unwrap_or(0);
                    let a = ev.get("items_after").and_then(|v| v.as_u64()).unwrap_or(0);
                    format!("Context edited ({b} → {a} items)")
                };
                items.push(ExportItem::ContextNote { note });
            }
            "compaction" => {
                let note = ev
                    .get("note")
                    .and_then(|s| s.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| {
                        let b = ev
                            .get("tokens_before")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0);
                        let a = ev
                            .get("estimated_tokens_after")
                            .or_else(|| ev.get("tokens_after"))
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0);
                        format!(
                            "Compacted context ({} → {} tokens)",
                            fmt_commas(b),
                            fmt_commas(a)
                        )
                    });
                items.push(ExportItem::ContextNote { note });
            }
            "interrupt" => {
                items.push(ExportItem::ContextNote {
                    note: "Turn interrupted".into(),
                });
            }
            _ => {}
        }
    }

    if let Some((cmd, desc)) = pending_py_tool {
        items.push(ExportItem::Bash {
            command: cmd,
            description: desc,
            output: String::new(),
            ok: false,
            status: "incomplete".into(),
        });
    }

    items
}

fn middle_truncate_lines(text: &str, max_lines: usize) -> String {
    let lines: Vec<&str> = text.trim_end_matches('\n').lines().collect();
    if lines.len() <= max_lines {
        return lines.join("\n");
    }
    let half = max_lines / 2;
    let omitted = lines.len() - max_lines;
    let mut out = Vec::with_capacity(max_lines + 1);
    out.extend_from_slice(&lines[..half]);
    out.push("");
    let marker = format!("… {omitted} lines omitted …");
    let mut joined = out.join("\n");
    joined.push_str(&marker);
    joined.push('\n');
    joined.push_str(&lines[lines.len() - (max_lines - half)..].join("\n"));
    joined
}

fn format_created_ts(created: f64) -> String {
    let secs = created as i64;
    if secs > 0 {
        if let Some(dt) = Local.timestamp_opt(secs, 0).single() {
            return dt.format("%Y-%m-%d %H:%M").to_string();
        }
    }
    "unknown".into()
}

/// Exports the full session timeline and usage metrics as clean standalone Markdown.
pub fn export_session_markdown(session: &SessionHandle) -> String {
    let title = if session.record.title.trim().is_empty() {
        &session.id
    } else {
        session.record.title.trim()
    };
    let cwd = session
        .record
        .cwd
        .as_deref()
        .unwrap_or(&session.config.workdir);
    let started = format_created_ts(session.record.created);

    let mut out: Vec<String> = vec![
        format!("# {title}"),
        String::new(),
        format!(
            "Freehand session `{}` · `{}` · {} `{}` · started {}",
            session.id, cwd, session.config.provider, session.config.model, started
        ),
        String::new(),
    ];

    let fence = "````";
    for item in load_export_timeline(session) {
        match item {
            ExportItem::User {
                text,
                images,
                queued,
            } => {
                let mut heading = "## You".to_string();
                if queued {
                    heading.push_str(" (queued while model worked)");
                }
                out.push(heading);
                out.push(String::new());
                out.push(text);
                if images > 0 {
                    out.push(String::new());
                    out.push(format!("*[{images} image attachment(s)]*"));
                }
                out.push(String::new());
            }
            ExportItem::SharedShell {
                command,
                output,
                rc,
            } => {
                out.push("## You (shared shell)".into());
                out.push(String::new());
                out.push(format!("{fence}console"));
                if !command.is_empty() {
                    out.push(format!("$ {command}"));
                }
                if !output.trim().is_empty() {
                    out.push(middle_truncate_lines(&output, MAX_MD_OUTPUT_LINES));
                }
                out.push(format!("[exit {rc}]"));
                out.push(fence.into());
                out.push(String::new());
            }
            ExportItem::Thinking { text } => {
                out.push("<details><summary>Thinking</summary>".into());
                out.push(String::new());
                out.push(text);
                out.push(String::new());
                out.push("</details>".into());
                out.push(String::new());
            }
            ExportItem::Assistant { text } => {
                out.push("## Assistant".into());
                out.push(String::new());
                out.push(text);
                out.push(String::new());
            }
            ExportItem::Bash {
                command,
                description,
                output,
                status,
                ..
            } => {
                if let Some(desc) = description.filter(|d| !d.trim().is_empty()) {
                    out.push(format!("**Bash:** {desc}"));
                    out.push(String::new());
                }
                out.push(format!("{fence}console"));
                out.push(format!("$ {command}"));
                if !output.trim().is_empty() {
                    out.push(middle_truncate_lines(&output, MAX_MD_OUTPUT_LINES));
                } else if !status.is_empty() {
                    out.push(format!("[{status}]"));
                }
                out.push(fence.into());
                out.push(String::new());
            }
            ExportItem::ContextNote { note } => {
                out.push(format!("> ✂ {note}"));
                out.push(String::new());
            }
        }
    }

    let m = &session.meta;
    let cached_pct = if m.input_tokens > 0 {
        (m.cached_tokens as f64 * 100.0) / (m.input_tokens as f64)
    } else {
        0.0
    };
    let cost_str = if m.cost_known {
        format!("${:.2}", m.cost_usd)
    } else {
        "cost unknown".into()
    };

    out.push("---".into());
    out.push(String::new());
    out.push(format!(
        "{} model calls · {} commands · input {} tokens ({cached_pct:.0}% cached) · output {} tokens · {cost_str}",
        m.turn,
        m.commands_run,
        fmt_commas(m.input_tokens),
        fmt_commas(m.output_tokens),
    ));
    out.push(String::new());

    out.join("\n")
}

/// Escapes untrusted text for HTML text nodes and attribute values.
pub fn html_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 16);
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

fn render_inline_markdown(line: &str, workdir: &Path, session_dir: &Path) -> String {
    let mut out = String::new();
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0;

    while i < chars.len() {
        // Inline code `...`
        if chars[i] == '`' {
            if let Some(end_offset) = chars[i + 1..].iter().position(|&c| c == '`') {
                let code_text: String = chars[i + 1..i + 1 + end_offset].iter().collect();
                out.push_str("<code>");
                out.push_str(&html_escape(&code_text));
                out.push_str("</code>");
                i += end_offset + 2;
                continue;
            }
        }

        // Inline image ![alt](src)
        if chars[i] == '!' && i + 1 < chars.len() && chars[i + 1] == '[' {
            if let Some((alt, src, consumed)) = parse_bracket_paren(&chars[i + 1..]) {
                if let Some(data_url) = resolve_local_markdown_image(&src, workdir, session_dir) {
                    out.push_str(&format!(
                        "<img class=\"att\" alt=\"{}\" src=\"{}\">",
                        html_escape(&alt),
                        html_escape(&data_url)
                    ));
                } else if src.starts_with("https://")
                    || src.starts_with("http://")
                    || src.starts_with("data:image/")
                {
                    out.push_str(&format!(
                        "<img class=\"att\" alt=\"{}\" src=\"{}\">",
                        html_escape(&alt),
                        html_escape(&src)
                    ));
                } else {
                    out.push_str(&format!(
                        "<code>![{}]({})</code>",
                        html_escape(&alt),
                        html_escape(&src)
                    ));
                }
                i += 1 + consumed;
                continue;
            }
        }

        // Link [label](href)
        if chars[i] == '[' {
            if let Some((label, href, consumed)) = parse_bracket_paren(&chars[i..]) {
                let safe_scheme = href.starts_with("https://")
                    || href.starts_with("http://")
                    || href.starts_with("mailto:")
                    || href.starts_with('#');
                if safe_scheme {
                    out.push_str(&format!(
                        "<a href=\"{}\" rel=\"noopener noreferrer\">{}</a>",
                        html_escape(&href),
                        html_escape(&label)
                    ));
                } else {
                    out.push_str(&html_escape(&label));
                }
                i += consumed;
                continue;
            }
        }

        // Bold **...**
        if i + 1 < chars.len() && chars[i] == '*' && chars[i + 1] == '*' {
            let rest: String = chars[i + 2..].iter().collect();
            if let Some(byte_end) = rest.find("**") {
                let inner = &rest[..byte_end];
                if !inner.is_empty() {
                    out.push_str("<strong>");
                    out.push_str(&render_inline_markdown(inner, workdir, session_dir));
                    out.push_str("</strong>");
                    i += 2 + inner.chars().count() + 2;
                    continue;
                }
            }
        }

        match chars[i] {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
        i += 1;
    }

    out
}

fn parse_bracket_paren(chars: &[char]) -> Option<(String, String, usize)> {
    if chars.first() != Some(&'[') {
        return None;
    }
    let close_bracket = chars[1..].iter().position(|&c| c == ']')? + 1;
    if chars.get(close_bracket + 1) != Some(&'(') {
        return None;
    }
    let close_paren =
        chars[close_bracket + 2..].iter().position(|&c| c == ')')? + close_bracket + 2;
    let label: String = chars[1..close_bracket].iter().collect();
    let target: String = chars[close_bracket + 2..close_paren].iter().collect();
    Some((label, target.trim().to_string(), close_paren + 1))
}

fn resolve_local_markdown_image(src: &str, workdir: &Path, session_dir: &Path) -> Option<String> {
    let clean = src.strip_prefix("file://").unwrap_or(src);
    let p = Path::new(clean);
    let candidate = if p.is_absolute() {
        p.to_path_buf()
    } else if workdir.join(p).is_file() {
        workdir.join(p)
    } else {
        session_dir.join(p)
    };
    let canon = fs::canonicalize(&candidate).ok()?;
    let canon_work = fs::canonicalize(workdir).unwrap_or_else(|_| workdir.to_path_buf());
    let canon_sess = fs::canonicalize(session_dir).unwrap_or_else(|_| session_dir.to_path_buf());
    let canon_tmp = fs::canonicalize(std::env::temp_dir()).unwrap_or_else(|_| std::env::temp_dir());
    if !canon.starts_with(&canon_work)
        && !canon.starts_with(&canon_sess)
        && !canon.starts_with(&canon_tmp)
    {
        return None;
    }
    file_to_data_url(&canon)
}

fn render_markdown_to_html(md: &str, workdir: &Path, session_dir: &Path) -> String {
    let mut html_out = Vec::new();
    let mut in_code_fence: Option<String> = None;
    let mut code_lines: Vec<String> = Vec::new();
    let mut list_items: Vec<String> = Vec::new();
    let mut para_lines: Vec<String> = Vec::new();

    let flush_para = |para: &mut Vec<String>, out: &mut Vec<String>| {
        if !para.is_empty() {
            let joined = para
                .iter()
                .map(|l| render_inline_markdown(l, workdir, session_dir))
                .collect::<Vec<_>>()
                .join("<br>");
            out.push(format!("<p>{joined}</p>"));
            para.clear();
        }
    };
    let flush_list = |items: &mut Vec<String>, out: &mut Vec<String>| {
        if !items.is_empty() {
            let lis = items
                .iter()
                .map(|it| {
                    format!(
                        "<li>{}</li>",
                        render_inline_markdown(it, workdir, session_dir)
                    )
                })
                .collect::<String>();
            out.push(format!("<ul>{lis}</ul>"));
            items.clear();
        }
    };

    for raw_line in md.lines() {
        if let Some(ref fence_marker) = in_code_fence {
            if raw_line.trim_start().starts_with(fence_marker) {
                html_out.push(format!(
                    "<pre><code>{}</code></pre>",
                    html_escape(&code_lines.join("\n"))
                ));
                code_lines.clear();
                in_code_fence = None;
            } else {
                code_lines.push(raw_line.to_string());
            }
            continue;
        }

        let trimmed = raw_line.trim_start();
        if trimmed.starts_with("```") {
            flush_para(&mut para_lines, &mut html_out);
            flush_list(&mut list_items, &mut html_out);
            let ticks: String = trimmed.chars().take_while(|&c| c == '`').collect();
            in_code_fence = Some(ticks);
            continue;
        }

        if trimmed.is_empty() {
            flush_para(&mut para_lines, &mut html_out);
            flush_list(&mut list_items, &mut html_out);
            continue;
        }

        if let Some(rest) = trimmed.strip_prefix("### ") {
            flush_para(&mut para_lines, &mut html_out);
            flush_list(&mut list_items, &mut html_out);
            html_out.push(format!(
                "<h3>{}</h3>",
                render_inline_markdown(rest.trim(), workdir, session_dir)
            ));
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("## ") {
            flush_para(&mut para_lines, &mut html_out);
            flush_list(&mut list_items, &mut html_out);
            html_out.push(format!(
                "<h2>{}</h2>",
                render_inline_markdown(rest.trim(), workdir, session_dir)
            ));
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("# ") {
            flush_para(&mut para_lines, &mut html_out);
            flush_list(&mut list_items, &mut html_out);
            html_out.push(format!(
                "<h1>{}</h1>",
                render_inline_markdown(rest.trim(), workdir, session_dir)
            ));
            continue;
        }

        if let Some(rest) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
        {
            flush_para(&mut para_lines, &mut html_out);
            list_items.push(rest.to_string());
            continue;
        }

        if let Some(rest) = trimmed.strip_prefix("> ") {
            flush_para(&mut para_lines, &mut html_out);
            flush_list(&mut list_items, &mut html_out);
            html_out.push(format!(
                "<blockquote>{}</blockquote>",
                render_inline_markdown(rest, workdir, session_dir)
            ));
            continue;
        }

        flush_list(&mut list_items, &mut html_out);
        para_lines.push(raw_line.to_string());
    }

    if in_code_fence.is_some() {
        html_out.push(format!(
            "<pre><code>{}</code></pre>",
            html_escape(&code_lines.join("\n"))
        ));
    }
    flush_para(&mut para_lines, &mut html_out);
    flush_list(&mut list_items, &mut html_out);

    html_out.join("\n")
}

fn render_tool_card(
    extra_cls: &str,
    name: &str,
    summary_arg: &str,
    side_note: &str,
    body_html: &str,
    open_by_default: bool,
) -> String {
    let cls = if extra_cls.is_empty() {
        "tool".to_string()
    } else {
        format!("tool {extra_cls}")
    };
    let open_attr = if open_by_default { " open" } else { "" };
    format!(
        "<details class=\"{cls}\"{open_attr}><summary><span class=\"dot\">●</span>\
         <span class=\"name\">{}</span><span class=\"arg\">{}</span>\
         <span class=\"side\">{}</span></summary><div class=\"body\">{body_html}</div></details>",
        html_escape(name),
        html_escape(summary_arg),
        html_escape(side_note),
    )
}

/// Exports the session as a standalone, self-contained HTML5 document with dark/light mode CSS,
/// collapsible thinking & bash tool cards, metadata header, and base64-embedded session images.
pub fn export_session_html(session: &SessionHandle) -> String {
    let title = if session.record.title.trim().is_empty() {
        session.id.as_str()
    } else {
        session.record.title.trim()
    };
    let cwd_str = session
        .record
        .cwd
        .as_deref()
        .unwrap_or(&session.config.workdir);
    let workdir = PathBuf::from(&session.config.workdir);
    let started = format_created_ts(session.record.created);

    let mut image_iter = collect_session_image_data_urls(&session.dir).into_iter();
    let mut entries_html: Vec<String> = Vec::new();

    for item in load_export_timeline(session) {
        match item {
            ExportItem::User {
                text,
                images,
                queued,
            } => {
                let mut imgs_html = String::new();
                for _ in 0..images {
                    if let Some(data_url) = image_iter.next() {
                        imgs_html.push_str(&format!(
                            "<img class=\"att\" alt=\"attachment\" src=\"{}\">",
                            html_escape(&data_url)
                        ));
                    }
                }
                let label = if queued {
                    "You · sent while the model worked"
                } else {
                    "You"
                };
                entries_html.push(format!(
                    "<div class=\"entry\"><div class=\"label\">{label}</div><div class=\"you\">{}</div>{imgs_html}</div>",
                    html_escape(&text)
                ));
            }
            ExportItem::SharedShell {
                command,
                output,
                rc,
            } => {
                let mut block = String::new();
                if !command.is_empty() {
                    block.push_str(&format!("$ {command}\n"));
                }
                block.push_str(&middle_truncate_lines(&output, MAX_HTML_OUTPUT_LINES));
                entries_html.push(format!(
                    "<div class=\"entry\"><div class=\"label\">You · shared shell (exit {rc})</div><pre class=\"out\">{}</pre></div>",
                    html_escape(&block)
                ));
            }
            ExportItem::Thinking { text } => {
                let first_line = text
                    .lines()
                    .find(|l| !l.trim().is_empty())
                    .unwrap_or("Reasoning");
                let preview: String = first_line.chars().take(100).collect();
                let body = format!("<pre class=\"out\">{}</pre>", html_escape(&text));
                let card = render_tool_card(
                    "thinking",
                    "Thinking",
                    &preview,
                    &format!("{} chars", text.chars().count()),
                    &body,
                    false,
                );
                entries_html.push(format!("<div class=\"entry\">{card}</div>"));
            }
            ExportItem::Assistant { text } => {
                let rendered = render_markdown_to_html(&text, &workdir, &session.dir);
                entries_html.push(format!("<div class=\"entry reply\">{rendered}</div>"));
            }
            ExportItem::Bash {
                command,
                description,
                output,
                ok,
                status,
            } => {
                let summary = description
                    .as_deref()
                    .filter(|d| !d.trim().is_empty())
                    .unwrap_or_else(|| command.lines().next().unwrap_or("bash"));
                let truncated_out = middle_truncate_lines(&output, MAX_HTML_OUTPUT_LINES);
                let mut body = format!(
                    "<pre class=\"out\"><code>$ {}</code></pre>",
                    html_escape(&command)
                );
                if !truncated_out.trim().is_empty() {
                    body.push_str(&format!(
                        "<pre class=\"out\">{}</pre>",
                        html_escape(&truncated_out)
                    ));
                }
                let card = render_tool_card(
                    if ok { "" } else { "bad" },
                    "Bash",
                    summary,
                    &status,
                    &body,
                    false,
                );
                entries_html.push(format!("<div class=\"entry\">{card}</div>"));
            }
            ExportItem::ContextNote { note } => {
                entries_html.push(format!(
                    "<div class=\"note\">✂ {}</div>",
                    html_escape(&note)
                ));
            }
        }
    }

    let m = &session.meta;
    let cached_str = if m.input_tokens > 0 {
        format!(
            "{:.0}%",
            (m.cached_tokens as f64 * 100.0) / (m.input_tokens as f64)
        )
    } else {
        "–".into()
    };
    let cost_str = if m.cost_known {
        format!("${:.2}", m.cost_usd)
    } else {
        "unknown".into()
    };

    let stats = [
        ("Model calls", m.turn.to_string()),
        ("Tool calls", m.commands_run.to_string()),
        ("Input tokens", fmt_commas(m.input_tokens)),
        ("Cached", cached_str),
        ("Output tokens", fmt_commas(m.output_tokens)),
        ("Cost", cost_str),
        ("Context edits", m.transcript_edits.to_string()),
    ];
    let stats_html: String = stats
        .iter()
        .map(|(k, v)| {
            format!(
                "<div class=\"stat\"><b>{}</b>{}</div>",
                html_escape(v),
                html_escape(k)
            )
        })
        .collect();

    let exported_at = Local::now().format("%Y-%m-%d %H:%M").to_string();

    format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\
         <title>{title_esc} · Freehand</title><style>{EXPORT_HTML_CSS}</style></head>\
         <body><main>\
         <header><h1>{title_esc}</h1>\
         <div class=\"meta\">{model_esc} · {effort_esc} · {cwd_esc} · started {started_esc}</div></header>\
         <div class=\"stats\">{stats_html}</div>\
         {body_entries}\
         <footer>Exported from Freehand {VERSION} on {exported_at} · session {id_esc}</footer>\
         </main></body></html>\n",
        title_esc = html_escape(title),
        model_esc = html_escape(&session.config.model),
        effort_esc = html_escape(&session.config.reasoning_effort),
        cwd_esc = html_escape(cwd_str),
        started_esc = html_escape(&started),
        body_entries = entries_html.join("\n"),
        id_esc = html_escape(&session.id),
    )
}
