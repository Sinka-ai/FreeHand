use freehand_core::config::{find_git_root, freehand_home};
use freehand_core::prompt::discover_skills;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

pub const BUILTIN_INIT_DESC: &str = "write an AGENTS.md for this repository";
pub const BUILTIN_INIT_TEMPLATE: &str = "Look through this repository and write an AGENTS.md at its root for coding agents that work here: how to set it up, build, lint and run the tests (the exact commands), how the code is laid out, and the conventions and rules that matter here. Keep it short and specific to this repository. If there is an AGENTS.md already, improve it rather than starting over.\n\n$ARGUMENTS";

pub const BUILTIN_REVIEW_DESC: &str = "review the uncommitted changes";
pub const BUILTIN_REVIEW_TEMPLATE: &str = "Review my uncommitted changes (`git diff` and `git diff --staged`, and new files) as a careful reviewer would: bugs, missed cases, and anything that does not do what it seems to mean, most important first, each with the file and line. Do not change any file.\n\n$ARGUMENTS";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UserCommandKind {
    BuiltinPrompt,
    MarkdownFile,
    Skill,
}

#[derive(Debug, Clone)]
pub struct UserCommandSpec {
    pub name: String,
    pub description: String,
    pub kind: UserCommandKind,
    pub path: Option<PathBuf>,
    pub template: Option<String>,
}

pub fn is_valid_command_name(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_lowercase() || first.is_ascii_digit()) {
        return false;
    }
    name.len() <= 40
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
}

/// Strips YAML frontmatter (`---\n...\n---`) if present, returning `(optional_description, body)`.
pub fn split_frontmatter(raw: &str) -> (Option<String>, String) {
    let mut lines = raw.lines();
    if lines.next().map(|l| l.trim()) == Some("---") {
        let mut desc = None;
        let mut body_start_found = false;
        let mut rest_lines = Vec::new();
        for line in lines {
            if !body_start_found {
                if line.trim() == "---" {
                    body_start_found = true;
                } else if let Some((k, v)) = line.split_once(':') {
                    if k.trim().eq_ignore_ascii_case("description") {
                        let clean = v.trim().trim_matches('"').trim_matches('\'').to_string();
                        if !clean.is_empty() {
                            desc = Some(clean);
                        }
                    }
                }
            } else {
                rest_lines.push(line);
            }
        }
        if body_start_found {
            return (desc, rest_lines.join("\n"));
        }
    }
    (None, raw.to_string())
}

/// Expands `$ARGUMENTS` in a command Markdown template body.
/// - Strips optional YAML frontmatter (`--- ... ---`).
/// - Replaces `$ARGUMENTS` with `args` when `$ARGUMENTS` appears in the template.
/// - Otherwise appends `args` separated by `\n\n` when `args` is non-empty.
pub fn expand_template_arguments(raw_template: &str, args: &str) -> String {
    let (_desc, body) = split_frontmatter(raw_template);
    let trimmed_args = args.trim();
    let expanded = if body.contains("$ARGUMENTS") {
        body.replace("$ARGUMENTS", trimmed_args)
    } else if !trimmed_args.is_empty() {
        format!("{}\n\n{}", body.trim_end(), trimmed_args)
    } else {
        body
    };
    expanded.trim().to_string()
}

fn first_summary_line(body: &str) -> String {
    for line in body.lines() {
        let t = line.trim().trim_start_matches('#').trim();
        if !t.is_empty() {
            return t.chars().take(160).collect();
        }
    }
    "custom command".to_string()
}

pub fn command_search_dirs(cwd: &Path, project_trusted: bool) -> Vec<PathBuf> {
    let mut dirs = vec![freehand_home().join("commands")];
    if project_trusted {
        let canon = fs::canonicalize(cwd).unwrap_or_else(|_| cwd.to_path_buf());
        if let Some(root) = find_git_root(&canon) {
            let root_cmds = root.join(".freehand").join("commands");
            dirs.push(root_cmds);
            if root != canon {
                dirs.push(canon.join(".freehand").join("commands"));
            }
        } else {
            dirs.push(canon.join(".freehand").join("commands"));
        }
    }
    dirs
}

/// Discovers all user prompt slash commands (`/init`, `/review`, skills, and `.freehand/commands/*.md`),
/// excluding names reserved by `reserved_builtins` (like `help`, `quit`, `undo`, etc.).
pub fn discover_user_commands(
    cwd: &Path,
    project_trusted: bool,
    reserved_builtins: &[&str],
) -> Vec<UserCommandSpec> {
    let reserved: HashSet<String> = reserved_builtins
        .iter()
        .map(|s| s.trim_start_matches('/').to_lowercase())
        .collect();

    let mut map: BTreeMap<String, UserCommandSpec> = BTreeMap::new();

    // 1. Built-in prompt expansions (/init, /review)
    for (name, desc, tmpl) in [
        ("init", BUILTIN_INIT_DESC, BUILTIN_INIT_TEMPLATE),
        ("review", BUILTIN_REVIEW_DESC, BUILTIN_REVIEW_TEMPLATE),
    ] {
        if !reserved.contains(name) {
            map.insert(
                name.to_string(),
                UserCommandSpec {
                    name: name.to_string(),
                    description: desc.to_string(),
                    kind: UserCommandKind::BuiltinPrompt,
                    path: None,
                    template: Some(tmpl.to_string()),
                },
            );
        }
    }

    // 2. Discovered SKILL.md skills
    for skill in discover_skills(cwd, project_trusted) {
        let name = skill.name.to_lowercase();
        if is_valid_command_name(&name) && !reserved.contains(&name) {
            let desc = if skill.description.trim().is_empty() {
                "skill".to_string()
            } else {
                skill.description.chars().take(200).collect()
            };
            map.insert(
                name.clone(),
                UserCommandSpec {
                    name,
                    description: desc,
                    kind: UserCommandKind::Skill,
                    path: Some(skill.path),
                    template: None,
                },
            );
        }
    }

    // 3. Markdown command files (~/.freehand/commands/*.md and trusted <repo>/.freehand/commands/*.md)
    for dir in command_search_dirs(cwd, project_trusted) {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut files: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .map(|e| e.eq_ignore_ascii_case("md"))
                        .unwrap_or(false)
            })
            .collect();
        files.sort();
        for fpath in files {
            let Some(stem) = fpath.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let name = stem.to_lowercase();
            if !is_valid_command_name(&name) || reserved.contains(&name) {
                continue;
            }
            let Ok(raw) = fs::read_to_string(&fpath) else {
                continue;
            };
            let (fm_desc, body) = split_frontmatter(&raw);
            let description = fm_desc.unwrap_or_else(|| first_summary_line(&body));
            map.insert(
                name.clone(),
                UserCommandSpec {
                    name,
                    description,
                    kind: UserCommandKind::MarkdownFile,
                    path: Some(fpath),
                    template: Some(raw),
                },
            );
        }
    }

    map.into_values().collect()
}

/// Expands a leading `/command [ARGS]` into the full prompt text for the agent, if `raw_input` matches
/// `/init`, `/review`, a custom `.freehand/commands/<name>.md` template, or a discovered `SKILL.md` skill.
pub fn expand_user_slash_command(
    cwd: &Path,
    project_trusted: bool,
    raw_input: &str,
    reserved_builtins: &[&str],
) -> Option<String> {
    let trimmed = raw_input.trim();
    if !trimmed.starts_with('/') {
        return None;
    }
    let without_slash = &trimmed[1..];
    let mut parts = without_slash.splitn(2, char::is_whitespace);
    let name = parts.next()?.to_lowercase();
    if !is_valid_command_name(&name) {
        return None;
    }
    let args = parts.next().map(|s| s.trim()).unwrap_or("");

    let cmds = discover_user_commands(cwd, project_trusted, reserved_builtins);
    let found = cmds.into_iter().find(|c| c.name == name)?;

    match found.kind {
        UserCommandKind::BuiltinPrompt | UserCommandKind::MarkdownFile => {
            let tmpl = found.template?;
            Some(expand_template_arguments(&tmpl, args))
        }
        UserCommandKind::Skill => {
            let path = found.path?;
            let note = format!(
                "Use the `{}` skill: read {} first and follow it.",
                found.name,
                path.display()
            );
            if args.is_empty() {
                Some(note)
            } else {
                Some(format!("{note}\n\n{args}"))
            }
        }
    }
}

/// Detects an `@path` file-mention token immediately preceding `cursor_chars`.
/// Returns `Some((token_start_char_idx, cursor_char_idx, query_after_at))` when the token
/// starts with `@` at start-of-input or right after whitespace / opening delimiter (`(`, `[`, `"`, `'`).
pub fn detect_at_path_token(input: &str, cursor_chars: usize) -> Option<(usize, usize, String)> {
    let chars: Vec<char> = input.chars().collect();
    let end = cursor_chars.min(chars.len());
    if end == 0 {
        return None;
    }

    // Walk backwards from `end` until whitespace or opening delimiter
    let mut pos = end;
    while pos > 0 {
        let ch = chars[pos - 1];
        if ch.is_whitespace() || matches!(ch, '(' | '[' | '{' | '"' | '\'') {
            break;
        }
        pos -= 1;
    }

    if pos >= end || chars[pos] != '@' {
        return None;
    }

    // Verify `@` is at start of input or preceded by whitespace / delimiter (not `user@domain.com`)
    if pos > 0 {
        let prev = chars[pos - 1];
        if !(prev.is_whitespace() || matches!(prev, '(' | '[' | '{' | '"' | '\'')) {
            return None;
        }
    }

    let query: String = chars[pos + 1..end].iter().collect();
    Some((pos, end, query))
}
