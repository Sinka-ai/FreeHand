use anyhow::Result;
use chrono::{Local, TimeZone};
use crossterm::event::{
    DisableMouseCapture, EnableMouseCapture, Event, EventStream, KeyCode, KeyEvent, KeyEventKind,
    KeyModifiers, MouseEventKind,
};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use freehand_core::agent::{fmt_commas, Agent, AgentEvent, UserTurnInput};
use freehand_core::auth::list_credential_statuses;
use freehand_core::bash::{execute_bash, BashArgs};
use freehand_core::config::{lookup_model_metadata, UserConfig};
use freehand_core::export::{export_session_html, export_session_markdown};
use freehand_core::mcp::{list_mcp_servers, list_mcp_tools};
use freehand_core::prompt::discover_skills;
use freehand_core::session::{
    list_all_sessions, trash_session, CreateSessionOpts, MessageTurnIndex, SessionHandle,
    SessionMeta,
};
use freehand_core::snapshots::{RewindFilePreview, SnapshotManager};
use freehand_core::stats_gc::collect_usage_stats;
use freehand_core::transcript::{TranscriptEditOutcome, TranscriptManager};
use freehand_core::VERSION;
use futures_util::StreamExt;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};
use ratatui::{Frame, Terminal};
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command as StdCommand, Stdio};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::usercommands::{
    detect_at_path_token, discover_user_commands, expand_user_slash_command, UserCommandKind,
};
use crate::ResumeOptions;

pub const BUILTIN_TUI_COMMANDS: &[&str] = &[
    "quit", "exit", "q", "help", "h", "undo", "diff", "model", "effort", "new", "clear", "fork",
    "branch", "rename", "thinking", "context", "status", "resume", "vim", "compact", "export",
    "copy", "mcp", "skills", "usage", "theme",
];

#[derive(Debug, Clone)]
enum ChatEntry {
    User(String),
    Thinking(String),
    Assistant(String),
    Tool {
        command: String,
        description: Option<String>,
        output: String,
        status: Option<(bool, String)>,
    },
    ContextSpark {
        note: String,
        before: Option<u64>,
        after: Option<u64>,
    },
    Notice(String),
    Error(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ThinkingMode {
    Titles,
    Full,
    Off,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ThemeMode {
    Dark,
    Light,
}

#[derive(Debug, Clone, Copy)]
struct ThemePalette {
    bg: Color,
    bar_bg: Color,
    fg: Color,
    fg_bold: Color,
    muted: Color,
    dim: Color,
    accent: Color,
    accent_fg: Color,
    cyan: Color,
    code_fg: Color,
    heading_fg: Color,
    ok: Color,
    warn: Color,
    err: Color,
    spark: Color,
    modal_bg: Color,
    modal_border: Color,
    selected_bg: Color,
    selected_fg: Color,
}

impl ThemeMode {
    fn palette(self) -> ThemePalette {
        match self {
            ThemeMode::Dark => ThemePalette {
                bg: Color::Reset,
                bar_bg: Color::Rgb(18, 18, 22),
                fg: Color::Rgb(230, 230, 235),
                fg_bold: Color::White,
                muted: Color::Gray,
                dim: Color::DarkGray,
                accent: Color::Rgb(255, 138, 42),
                accent_fg: Color::Black,
                cyan: Color::Cyan,
                code_fg: Color::Rgb(166, 226, 46),
                heading_fg: Color::Rgb(255, 180, 84),
                ok: Color::Green,
                warn: Color::Yellow,
                err: Color::Red,
                spark: Color::Rgb(255, 200, 50),
                modal_bg: Color::Rgb(24, 25, 32),
                modal_border: Color::Rgb(255, 138, 42),
                selected_bg: Color::Rgb(55, 62, 82),
                selected_fg: Color::White,
            },
            ThemeMode::Light => ThemePalette {
                bg: Color::Rgb(250, 250, 252),
                bar_bg: Color::Rgb(232, 235, 240),
                fg: Color::Rgb(31, 35, 40),
                fg_bold: Color::Rgb(15, 18, 22),
                muted: Color::Rgb(87, 96, 106),
                dim: Color::Rgb(110, 119, 129),
                accent: Color::Rgb(210, 95, 15),
                accent_fg: Color::White,
                cyan: Color::Rgb(9, 105, 218),
                code_fg: Color::Rgb(26, 127, 55),
                heading_fg: Color::Rgb(154, 103, 0),
                ok: Color::Rgb(26, 127, 55),
                warn: Color::Rgb(154, 103, 0),
                err: Color::Rgb(207, 34, 46),
                spark: Color::Rgb(154, 103, 0),
                modal_bg: Color::Rgb(244, 246, 249),
                modal_border: Color::Rgb(210, 95, 15),
                selected_bg: Color::Rgb(216, 228, 248),
                selected_fg: Color::Rgb(15, 18, 22),
            },
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            ThemeMode::Dark => "dark",
            ThemeMode::Light => "light",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RewindMode {
    Both,
    CodeOnly,
    ConversationOnly,
}

impl RewindMode {
    fn all() -> [RewindMode; 3] {
        [
            RewindMode::Both,
            RewindMode::CodeOnly,
            RewindMode::ConversationOnly,
        ]
    }

    fn label(self) -> &'static str {
        match self {
            RewindMode::Both => "Both: Conversation + Code",
            RewindMode::CodeOnly => "Code Only",
            RewindMode::ConversationOnly => "Conversation Only",
        }
    }

    fn next(self) -> Self {
        match self {
            RewindMode::Both => RewindMode::CodeOnly,
            RewindMode::CodeOnly => RewindMode::ConversationOnly,
            RewindMode::ConversationOnly => RewindMode::Both,
        }
    }

    fn prev(self) -> Self {
        match self {
            RewindMode::Both => RewindMode::ConversationOnly,
            RewindMode::CodeOnly => RewindMode::Both,
            RewindMode::ConversationOnly => RewindMode::CodeOnly,
        }
    }

    fn includes_code(self) -> bool {
        matches!(self, RewindMode::Both | RewindMode::CodeOnly)
    }

    fn includes_conversation(self) -> bool {
        matches!(self, RewindMode::Both | RewindMode::ConversationOnly)
    }
}

struct RewindModalState {
    messages: Vec<MessageTurnIndex>,
    selected_idx: usize,
    mode: RewindMode,
    preview: std::result::Result<Vec<RewindFilePreview>, String>,
    awaiting_force_confirm: bool,
}

struct ResumeModalState {
    all_folders: bool,
    sessions: Vec<SessionHandle>,
    selected_idx: usize,
    startup: Option<ResumeOptions>,
}

enum ActiveModal {
    Rewind(RewindModalState),
    Resume(ResumeModalState),
}

enum WorkerDone {
    Finished {
        session: SessionHandle,
        status: String,
        error: Option<String>,
    },
    CompactionFinished {
        session: SessionHandle,
        compacted: bool,
        error: Option<String>,
    },
    NoticeMessage(String),
    ErrorMessage(String),
    ShellFinished(Result<ChatEntry>),
}

struct TuiApp {
    session: SessionHandle,
    entries: Vec<ChatEntry>,
    input: String,
    cursor_chars: usize,
    history: Vec<String>,
    history_pos: Option<usize>,
    scroll_from_bottom: u16,
    busy: bool,
    activity: String,
    spinner_idx: usize,
    thinking_mode: ThinkingMode,
    theme: ThemeMode,
    vim_enabled: bool,
    vim_normal: bool,
    vim_pending_d: bool,
    last_esc_at: Option<Instant>,
    modal: Option<ActiveModal>,
    project_files: Vec<String>,
    project_files_workdir: String,
    project_files_loaded_at: Option<Instant>,
    at_popup_matches: Vec<String>,
    at_popup_selected: usize,
    at_popup_dismissed: Option<(usize, String)>,
    pending_context_editor: bool,
    cancel: Option<CancellationToken>,
    slam_until: Option<Instant>,
    should_quit: bool,
}

const SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const EIGHTHS: &[char] = &[' ', '▏', '▎', '▍', '▌', '▋', '▊', '▉', '█'];
const ESC_ESC_WINDOW: Duration = Duration::from_millis(450);

fn hydrate_entries(session: &SessionHandle) -> Vec<ChatEntry> {
    let mut entries = vec![ChatEntry::Notice(format!(
        "Freehand v{VERSION} (Rust · ratatui) — one bash tool, ~200-word prompt, model-owned transcript.json. Type /help for commands."
    ))];

    for ev in session.read_journal_history() {
        match ev.get("type").and_then(|t| t.as_str()).unwrap_or("") {
            "user" => {
                if let Some(t) = ev.get("text").and_then(|s| s.as_str()) {
                    entries.push(ChatEntry::User(t.to_string()));
                }
            }
            "thought" => {
                if let Some(t) = ev.get("text").and_then(|s| s.as_str()) {
                    entries.push(ChatEntry::Thinking(t.to_string()));
                }
            }
            "assistant" => {
                if let Some(t) = ev.get("text").and_then(|s| s.as_str()) {
                    entries.push(ChatEntry::Assistant(t.to_string()));
                }
            }
            "tool" => {
                let cmd = ev
                    .get("args")
                    .and_then(|a| a.get("command"))
                    .and_then(|c| c.as_str())
                    .unwrap_or("")
                    .to_string();
                let desc = ev
                    .get("args")
                    .and_then(|a| a.get("description"))
                    .and_then(|c| c.as_str())
                    .map(|s| s.to_string());
                let out = ev
                    .get("output")
                    .and_then(|o| o.as_str())
                    .unwrap_or("")
                    .to_string();
                let ok = ev.get("ok").and_then(|b| b.as_bool()).unwrap_or(true);
                let st = ev
                    .get("status")
                    .and_then(|s| s.as_str())
                    .unwrap_or("")
                    .to_string();
                entries.push(ChatEntry::Tool {
                    command: cmd,
                    description: desc,
                    output: out,
                    status: Some((ok, st)),
                });
            }
            "shell" => {
                let cmd = ev
                    .get("command")
                    .and_then(|c| c.as_str())
                    .unwrap_or("")
                    .to_string();
                let out = ev
                    .get("output")
                    .and_then(|o| o.as_str())
                    .unwrap_or("")
                    .to_string();
                let rc = ev.get("rc").and_then(|r| r.as_i64()).unwrap_or(0);
                let shared = ev.get("shared").and_then(|b| b.as_bool()).unwrap_or(false);
                entries.push(ChatEntry::Tool {
                    command: cmd,
                    description: Some(if shared {
                        "!shell (shared)".into()
                    } else {
                        "!!shell (local)".into()
                    }),
                    output: out,
                    status: Some((
                        rc == 0,
                        if shared {
                            format!("exit {rc} · shared in context")
                        } else {
                            format!("exit {rc} · local only")
                        },
                    )),
                });
            }
            "context_edit" | "compaction" => {
                let note = ev
                    .get("note")
                    .and_then(|s| s.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("Context updated")
                    .to_string();
                entries.push(ChatEntry::ContextSpark {
                    note,
                    before: ev.get("tokens_before").and_then(|v| v.as_u64()),
                    after: ev.get("tokens_after").and_then(|v| v.as_u64()),
                });
            }
            _ => {}
        }
    }
    entries
}

impl TuiApp {
    fn new(session: SessionHandle) -> Self {
        let user_cfg = UserConfig::load();
        let theme = match user_cfg.web_theme.as_deref() {
            Some(t) if t.eq_ignore_ascii_case("light") => ThemeMode::Light,
            _ => ThemeMode::Dark,
        };
        let thinking_mode = match user_cfg.show_thinking.as_deref() {
            Some("full") => ThinkingMode::Full,
            Some("off") => ThinkingMode::Off,
            _ => ThinkingMode::Titles,
        };
        let vim_enabled = user_cfg
            .extra
            .get("editor_mode")
            .and_then(|v| v.as_str())
            .map(|s| s.eq_ignore_ascii_case("vim"))
            .unwrap_or(false);

        let entries = hydrate_entries(&session);
        Self {
            session,
            entries,
            input: String::new(),
            cursor_chars: 0,
            history: Vec::new(),
            history_pos: None,
            scroll_from_bottom: 0,
            busy: false,
            activity: "Ready".into(),
            spinner_idx: 0,
            thinking_mode,
            theme,
            vim_enabled,
            vim_normal: false,
            vim_pending_d: false,
            last_esc_at: None,
            modal: None,
            project_files: Vec::new(),
            project_files_workdir: String::new(),
            project_files_loaded_at: None,
            at_popup_matches: Vec::new(),
            at_popup_selected: 0,
            at_popup_dismissed: None,
            pending_context_editor: false,
            cancel: None,
            slam_until: None,
            should_quit: false,
        }
    }

    fn ensure_project_files(&mut self) {
        let wd = self.session.config.workdir.clone();
        let stale = self
            .project_files_loaded_at
            .map(|t| t.elapsed() > Duration::from_secs(12))
            .unwrap_or(true);
        if self.project_files_workdir != wd || stale {
            self.project_files = collect_project_files(Path::new(&wd));
            self.project_files_workdir = wd;
            self.project_files_loaded_at = Some(Instant::now());
        }
    }

    fn refresh_at_popup(&mut self, force_undismiss: bool) {
        let Some((start_c, _end_c, query)) = detect_at_path_token(&self.input, self.cursor_chars)
        else {
            self.at_popup_matches.clear();
            self.at_popup_selected = 0;
            self.at_popup_dismissed = None;
            return;
        };

        if force_undismiss {
            self.at_popup_dismissed = None;
        } else if let Some((d_start, ref d_q)) = self.at_popup_dismissed {
            if d_start == start_c && d_q == &query {
                self.at_popup_matches.clear();
                return;
            } else {
                self.at_popup_dismissed = None;
            }
        }

        self.ensure_project_files();
        self.at_popup_matches = fuzzy_match_files(&self.project_files, &query, 10);
        if self.at_popup_selected >= self.at_popup_matches.len() {
            self.at_popup_selected = 0;
        }
    }

    fn complete_selected_at_path(&mut self) -> bool {
        let Some((start_c, end_c, _query)) = detect_at_path_token(&self.input, self.cursor_chars)
        else {
            return false;
        };
        let Some(chosen) = self.at_popup_matches.get(self.at_popup_selected).cloned() else {
            return false;
        };

        let start_b = char_to_byte_idx(&self.input, start_c);
        let end_b = char_to_byte_idx(&self.input, end_c);
        let replacement = format!("@{chosen} ");
        let rep_chars = replacement.chars().count();
        self.input.replace_range(start_b..end_b, &replacement);
        self.cursor_chars = start_c + rep_chars;
        self.at_popup_matches.clear();
        self.at_popup_selected = 0;
        self.at_popup_dismissed = None;
        true
    }

    fn open_rewind_modal(&mut self) {
        if self.busy {
            self.entries.push(ChatEntry::Notice(
                "Cannot rewind while a turn is running — press Esc to interrupt first.".into(),
            ));
            return;
        }
        let messages = self.session.load_messages_index();
        if messages.is_empty() {
            self.entries.push(ChatEntry::Notice(
                "Nothing to rewind yet (no recorded user turns in this session).".into(),
            ));
            return;
        }
        let selected_idx = messages.len() - 1;
        let preview = compute_rewind_preview(&self.session, selected_idx);
        self.modal = Some(ActiveModal::Rewind(RewindModalState {
            messages,
            selected_idx,
            mode: RewindMode::Both,
            preview,
            awaiting_force_confirm: false,
        }));
    }

    fn open_resume_modal(&mut self, startup: Option<ResumeOptions>) {
        if self.busy {
            self.entries.push(ChatEntry::Notice(
                "Interrupt the running turn before switching sessions.".into(),
            ));
            return;
        }
        let mut sessions = filter_sessions_for_resume(&self.session.config.workdir, false);
        let mut all_folders = false;
        if sessions.is_empty() {
            sessions = filter_sessions_for_resume(&self.session.config.workdir, true);
            all_folders = true;
        }
        let selected_idx = sessions
            .iter()
            .position(|s| s.id == self.session.id)
            .unwrap_or(0);
        self.modal = Some(ActiveModal::Resume(ResumeModalState {
            all_folders,
            sessions,
            selected_idx,
            startup,
        }));
    }

    fn apply_agent_event(&mut self, ev: AgentEvent) {
        match ev {
            AgentEvent::User { text, .. } => {
                self.entries.push(ChatEntry::User(text));
                self.scroll_from_bottom = 0;
            }
            AgentEvent::ModelCall { turn } => {
                self.activity = format!("Turn {turn} · Thinking…");
            }
            AgentEvent::Usage(usage) => {
                // The worker's final session can arrive before the last queued event.
                if self.busy {
                    self.session.meta.set_token_totals(usage);
                }
            }
            AgentEvent::ReasoningDelta(d) => {
                self.activity = "Reasoning…".into();
                if let Some(ChatEntry::Thinking(buf)) = self.entries.last_mut() {
                    buf.push_str(&d);
                } else {
                    self.entries.push(ChatEntry::Thinking(d));
                }
            }
            AgentEvent::TextDelta(d) => {
                self.activity = "Writing…".into();
                if let Some(ChatEntry::Assistant(buf)) = self.entries.last_mut() {
                    buf.push_str(&d);
                } else {
                    self.entries.push(ChatEntry::Assistant(d));
                }
            }
            AgentEvent::BlockEnd => {}
            AgentEvent::ToolStart { args, .. } => {
                let cmd = args
                    .get("command")
                    .and_then(|c| c.as_str())
                    .unwrap_or("")
                    .to_string();
                let desc = args
                    .get("description")
                    .and_then(|d| d.as_str())
                    .map(|s| s.to_string());
                self.activity = format!(
                    "Running bash · {}",
                    desc.as_deref()
                        .unwrap_or_else(|| cmd.lines().next().unwrap_or("bash"))
                );
                self.entries.push(ChatEntry::Tool {
                    command: cmd,
                    description: desc,
                    output: String::new(),
                    status: None,
                });
            }
            AgentEvent::ToolOutput { delta } => {
                if let Some(ChatEntry::Tool { output, .. }) = self.entries.last_mut() {
                    output.push_str(&delta);
                    if output.len() > 16_000 {
                        let drop_at = output.len() - 12_000;
                        let safe = output
                            .char_indices()
                            .map(|(i, _)| i)
                            .find(|&i| i >= drop_at)
                            .unwrap_or(0);
                        output.drain(..safe);
                    }
                }
            }
            AgentEvent::ToolEnd {
                output, ok, status, ..
            } => {
                if let Some(ChatEntry::Tool {
                    output: ref mut out_buf,
                    status: ref mut st_slot,
                    ..
                }) = self.entries.last_mut()
                {
                    *out_buf = output;
                    *st_slot = Some((ok, status));
                }
            }
            AgentEvent::ContextEdit {
                note,
                tokens_before,
                tokens_after,
                ..
            } => {
                self.slam_until = Some(Instant::now() + Duration::from_secs(5));
                self.entries.push(ChatEntry::ContextSpark {
                    note,
                    before: tokens_before,
                    after: tokens_after,
                });
            }
            AgentEvent::CompactionStart => {
                self.activity = "Compacting context…".into();
                self.entries.push(ChatEntry::Notice(
                    "⏳ Compacting conversation context…".into(),
                ));
            }
            AgentEvent::Compaction { note } => {
                self.slam_until = Some(Instant::now() + Duration::from_secs(5));
                self.entries.push(ChatEntry::ContextSpark {
                    note,
                    before: None,
                    after: None,
                });
            }
            AgentEvent::TransportFallback { message, detail } => {
                self.activity = format!("Fallback · {message}");
                self.entries.push(ChatEntry::Notice(format!(
                    "Transport fallback: {message} ({detail})"
                )));
            }
            AgentEvent::Changes { files, .. } => {
                if !files.is_empty() {
                    let summary: Vec<String> = files
                        .iter()
                        .take(6)
                        .map(|f| format!("{} {}", f.status, f.path))
                        .collect();
                    self.entries.push(ChatEntry::Notice(format!(
                        "Changed {} file(s): {} (/undo to revert, Esc Esc to rewind)",
                        files.len(),
                        summary.join(", ")
                    )));
                    // Invalidate file list cache so newly created files appear in @path popup
                    self.project_files_loaded_at = None;
                }
            }
            AgentEvent::Retry {
                attempt,
                wait_s,
                reason,
                ..
            } => {
                self.activity = format!("Retry #{attempt} in {wait_s:.1}s…");
                self.entries.push(ChatEntry::Notice(format!(
                    "Retry #{attempt} in {wait_s:.1}s: {reason}"
                )));
            }
            AgentEvent::Title { title } => {
                self.session.record.title = title;
            }
            AgentEvent::TurnEnd {
                status, summary, ..
            } => {
                if status == "error" {
                    self.entries.push(ChatEntry::Error(summary));
                } else if status == "interrupted" {
                    self.entries
                        .push(ChatEntry::Notice("Turn interrupted.".into()));
                }
            }
        }
    }
}

fn compute_rewind_preview(
    session: &SessionHandle,
    turn_idx: usize,
) -> std::result::Result<Vec<RewindFilePreview>, String> {
    let snaps = SnapshotManager::new(
        &PathBuf::from(&session.config.workdir),
        &session.dir,
        &session.id,
    );
    if let Some(reason) = snaps.disabled_reason {
        return Err(reason);
    }
    snaps.rewind_preview(turn_idx).map_err(|e| e.to_string())
}

fn filter_sessions_for_resume(workdir: &str, all_folders: bool) -> Vec<SessionHandle> {
    let all = list_all_sessions();
    if all_folders {
        return all;
    }
    let canon = fs::canonicalize(workdir)
        .unwrap_or_else(|_| PathBuf::from(workdir))
        .to_string_lossy()
        .to_string();
    all.into_iter()
        .filter(|s| {
            let s_cwd = s.record.cwd.as_deref().unwrap_or(&s.config.workdir);
            let s_canon = fs::canonicalize(s_cwd)
                .unwrap_or_else(|_| PathBuf::from(s_cwd))
                .to_string_lossy()
                .to_string();
            s_canon == canon
        })
        .collect()
}

pub async fn run_interactive_tui(
    session: SessionHandle,
    initial_message: Option<String>,
    picker: Option<ResumeOptions>,
) -> Result<()> {
    let orig_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen, DisableMouseCapture);
        orig_hook(info);
    }));

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let res = run_event_loop(&mut terminal, session, initial_message, picker).await;

    let _ = disable_raw_mode();
    let _ = execute!(
        terminal.backend_mut(),
        LeaveAlternateScreen,
        DisableMouseCapture
    );
    let _ = terminal.show_cursor();
    res
}

async fn run_event_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    session: SessionHandle,
    initial_message: Option<String>,
    picker: Option<ResumeOptions>,
) -> Result<()> {
    let mut app = TuiApp::new(session);
    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentEvent>();
    let (done_tx, mut done_rx) = mpsc::unbounded_channel::<WorkerDone>();

    if let Some(options) = picker {
        app.open_resume_modal(Some(options));
    } else if let Some(first_msg) = initial_message.filter(|s| !s.trim().is_empty()) {
        submit_or_expand_input(&mut app, &first_msg, &ev_tx, &done_tx).await;
    }

    let mut term_events = EventStream::new();
    let mut frame_tick = tokio::time::interval(Duration::from_millis(33));

    loop {
        if app.pending_context_editor {
            app.pending_context_editor = false;
            open_transcript_in_editor(terminal, &mut app)?;
            // Recreate EventStream after raw mode resume so crossterm reads cleanly
            term_events = EventStream::new();
        }

        terminal.draw(|f| draw_ui(f, &app))?;

        if app.should_quit {
            if let Some(c) = &app.cancel {
                c.cancel();
                app.activity = "Stopping…".into();
            } else {
                break;
            }
        }

        tokio::select! {
            _ = frame_tick.tick() => {
                if app.busy {
                    app.spinner_idx = (app.spinner_idx + 1) % SPINNER.len();
                }
            }
            Some(aev) = ev_rx.recv() => {
                app.apply_agent_event(aev);
            }
            Some(done_msg) = done_rx.recv() => {
                // Drain the previous turn before accepting input for a different session.
                while let Ok(event) = ev_rx.try_recv() {
                    app.apply_agent_event(event);
                }
                match done_msg {
                    WorkerDone::Finished { session: updated, status, error } => {
                        app.session = updated;
                        app.busy = false;
                        app.cancel = None;
                        app.activity = format!("Ready ({status})");
                        if let Some(err_msg) = error {
                            app.entries.push(ChatEntry::Error(err_msg));
                        }
                    }
                    WorkerDone::CompactionFinished { session: updated, compacted, error } => {
                        app.session = updated;
                        app.busy = false;
                        app.cancel = None;
                        app.activity = "Ready".into();
                        if let Some(err_msg) = error {
                            app.entries.push(ChatEntry::Error(format!("Compaction failed: {err_msg}")));
                        } else if !compacted {
                            app.entries.push(ChatEntry::Notice(
                                "Context is already compact (nothing old enough to summarize).".into(),
                            ));
                        }
                    }
                    WorkerDone::NoticeMessage(msg) => {
                        app.entries.push(ChatEntry::Notice(msg));
                    }
                    WorkerDone::ErrorMessage(err) => {
                        app.entries.push(ChatEntry::Error(err));
                    }
                    WorkerDone::ShellFinished(result) => {
                        app.busy = false;
                        app.cancel = None;
                        app.activity = "Ready".into();
                        app.project_files_loaded_at = None;
                        app.entries.push(result.unwrap_or_else(|e| ChatEntry::Error(e.to_string())));
                    }
                }
            }
            event = term_events.next(), if !app.should_quit => {
                match event {
                    Some(Ok(ct_ev)) => handle_crossterm_event(&mut app, ct_ev, &ev_tx, &done_tx).await,
                    Some(Err(_)) | None => app.should_quit = true,
                }
            }
        }
    }

    Ok(())
}

fn open_transcript_in_editor(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    app: &mut TuiApp,
) -> Result<()> {
    let Some(editor) = std::env::var("VISUAL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("EDITOR")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
    else {
        app.entries.push(ChatEntry::Error(
            "Neither $VISUAL nor $EDITOR is set.".into(),
        ));
        return Ok(());
    };

    let mut tm = TranscriptManager::load_or_init(&app.session.dir)?;
    let t_path = TranscriptManager::transcript_path(&app.session.dir);

    let _ = disable_raw_mode();
    let _ = execute!(
        terminal.backend_mut(),
        LeaveAlternateScreen,
        DisableMouseCapture
    );
    let _ = terminal.show_cursor();

    let status_res = StdCommand::new("sh")
        .args(["-c", &format!("{editor} \"$1\""), "--"])
        .arg(&t_path)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status();

    enable_raw_mode()?;
    execute!(
        terminal.backend_mut(),
        EnterAlternateScreen,
        EnableMouseCapture
    )?;
    terminal.clear()?;

    match status_res {
        Err(e) => {
            app.entries.push(ChatEntry::Error(format!(
                "Failed launching editor '{editor}': {e}"
            )));
        }
        Ok(st) if !st.success() => {
            app.entries.push(ChatEntry::Error(format!(
                "Editor '{editor}' exited with status {st}; transcript changes check follows."
            )));
        }
        Ok(_) => {}
    }

    match tm.load_if_edited() {
        TranscriptEditOutcome::Unchanged => {
            app.entries
                .push(ChatEntry::Notice("transcript.json is unchanged.".into()));
        }
        TranscriptEditOutcome::Invalid { error } => {
            app.entries.push(ChatEntry::Error(format!(
                "Invalid transcript.json edit (not adopted): {error}"
            )));
        }
        TranscriptEditOutcome::Adopted {
            before_items,
            after_items,
            tokens_before,
            tokens_after,
            ..
        } => {
            let _ = tm.mark_call_accepted();
            app.session.meta.last_context_tokens = tokens_after;
            app.session.meta.transcript_edits += 1;
            let _ = app.session.save_meta();
            let note = format!("Edited in $EDITOR ({before_items} → {after_items} items)");
            app.session.append_journal(
                "context_edit",
                app.session.meta.turn,
                serde_json::json!({
                    "you": true,
                    "note": note,
                    "tokens_before": tokens_before,
                    "tokens_after": tokens_after,
                }),
            );
            app.slam_until = Some(Instant::now() + Duration::from_secs(5));
            app.entries.push(ChatEntry::ContextSpark {
                note,
                before: Some(tokens_before),
                after: Some(tokens_after),
            });
        }
    }

    Ok(())
}

fn start_agent_turn(
    app: &mut TuiApp,
    user_text: String,
    ev_tx: mpsc::UnboundedSender<AgentEvent>,
    done_tx: mpsc::UnboundedSender<WorkerDone>,
) {
    let tok = CancellationToken::new();
    app.cancel = Some(tok.clone());
    app.busy = true;
    app.activity = "Starting turn…".into();
    let sess = app.session.clone();

    tokio::spawn(async move {
        let mut agent = match Agent::new(sess.clone()) {
            Ok(a) => a,
            Err(e) => {
                let _ = done_tx.send(WorkerDone::Finished {
                    session: sess,
                    status: "error".into(),
                    error: Some(e.to_string()),
                });
                return;
            }
        };

        let res = agent
            .run_turn(
                Some(UserTurnInput {
                    text: user_text,
                    image_data_urls: Vec::new(),
                }),
                Some(ev_tx),
                tok,
            )
            .await;

        match res {
            Ok(tr) => {
                let _ = done_tx.send(WorkerDone::Finished {
                    session: agent.session,
                    status: tr.status,
                    error: None,
                });
            }
            Err(e) => {
                let _ = done_tx.send(WorkerDone::Finished {
                    session: agent.session,
                    status: "error".into(),
                    error: Some(e.to_string()),
                });
            }
        }
    });
}

fn start_compaction_task(
    app: &mut TuiApp,
    ev_tx: mpsc::UnboundedSender<AgentEvent>,
    done_tx: mpsc::UnboundedSender<WorkerDone>,
) {
    let tok = CancellationToken::new();
    app.cancel = Some(tok.clone());
    app.busy = true;
    app.activity = "Compacting context…".into();
    let sess = app.session.clone();

    tokio::spawn(async move {
        let mut agent = match Agent::new(sess.clone()) {
            Ok(a) => a,
            Err(e) => {
                let _ = done_tx.send(WorkerDone::CompactionFinished {
                    session: sess,
                    compacted: false,
                    error: Some(e.to_string()),
                });
                return;
            }
        };

        match agent.compact_now(Some(ev_tx), tok).await {
            Ok(outcome) => {
                let _ = done_tx.send(WorkerDone::CompactionFinished {
                    session: agent.session,
                    compacted: outcome.is_some(),
                    error: None,
                });
            }
            Err(e) => {
                let _ = done_tx.send(WorkerDone::CompactionFinished {
                    session: agent.session,
                    compacted: false,
                    error: Some(e.to_string()),
                });
            }
        }
    });
}

async fn submit_or_expand_input(
    app: &mut TuiApp,
    submitted: &str,
    ev_tx: &mpsc::UnboundedSender<AgentEvent>,
    done_tx: &mpsc::UnboundedSender<WorkerDone>,
) {
    if submitted.starts_with('/') {
        if let Some(expanded_prompt) =
            handle_slash_command(app, submitted, ev_tx.clone(), done_tx.clone())
        {
            if app.busy {
                app.entries.push(ChatEntry::Notice(
                    "Agent is currently busy — press Esc or Ctrl+C to interrupt first.".into(),
                ));
            } else {
                start_agent_turn(app, expanded_prompt, ev_tx.clone(), done_tx.clone());
            }
        }
    } else if let Some(priv_cmd) = submitted.strip_prefix("!!") {
        start_inline_shell(app, priv_cmd.trim(), false, done_tx.clone());
    } else if let Some(shared_cmd) = submitted.strip_prefix('!') {
        start_inline_shell(app, shared_cmd.trim(), true, done_tx.clone());
    } else if app.busy {
        app.entries.push(ChatEntry::Notice(
            "Agent is currently busy — press Esc or Ctrl+C to interrupt first.".into(),
        ));
    } else {
        start_agent_turn(app, submitted.to_string(), ev_tx.clone(), done_tx.clone());
    }
}

async fn handle_crossterm_event(
    app: &mut TuiApp,
    ev: Event,
    ev_tx: &mpsc::UnboundedSender<AgentEvent>,
    done_tx: &mpsc::UnboundedSender<WorkerDone>,
) {
    match ev {
        Event::Mouse(me) => match me.kind {
            MouseEventKind::ScrollUp => {
                app.scroll_from_bottom = app.scroll_from_bottom.saturating_add(3);
            }
            MouseEventKind::ScrollDown => {
                app.scroll_from_bottom = app.scroll_from_bottom.saturating_sub(3);
            }
            _ => {}
        },
        Event::Key(key) if key.kind == KeyEventKind::Press => {
            if app.modal.is_some() {
                handle_modal_key(app, key);
                return;
            }

            if key.modifiers.contains(KeyModifiers::CONTROL) {
                match key.code {
                    KeyCode::Char('c') => {
                        if app.busy {
                            if let Some(c) = &app.cancel {
                                c.cancel();
                                app.activity = "Stopping…".into();
                            }
                        } else if !app.input.is_empty() {
                            app.input.clear();
                            app.cursor_chars = 0;
                            app.refresh_at_popup(false);
                        } else {
                            app.should_quit = true;
                        }
                        return;
                    }
                    KeyCode::Char('d') => {
                        if app.input.is_empty() {
                            app.should_quit = true;
                        }
                        return;
                    }
                    KeyCode::Char('u') => {
                        app.input.clear();
                        app.cursor_chars = 0;
                        app.refresh_at_popup(false);
                        return;
                    }
                    KeyCode::Char('l') => {
                        app.scroll_from_bottom = 0;
                        return;
                    }
                    _ => {}
                }
            }

            // Handle Esc (interrupt when busy, dismiss @path popup, Vim NORMAL mode, and Esc Esc within 450ms -> Rewind modal!)
            if key.code == KeyCode::Esc {
                app.vim_pending_d = false;
                if app.busy {
                    if let Some(c) = &app.cancel {
                        c.cancel();
                        app.activity = "Stopping…".into();
                    }
                    return;
                }

                let is_double_esc = app
                    .last_esc_at
                    .map(|prev| prev.elapsed() <= ESC_ESC_WINDOW)
                    .unwrap_or(false);

                if is_double_esc {
                    app.last_esc_at = None;
                    app.at_popup_matches.clear();
                    app.open_rewind_modal();
                    return;
                }

                app.last_esc_at = Some(Instant::now());

                if !app.at_popup_matches.is_empty() {
                    if let Some((start_c, _, q)) =
                        detect_at_path_token(&app.input, app.cursor_chars)
                    {
                        app.at_popup_dismissed = Some((start_c, q));
                    }
                    app.at_popup_matches.clear();
                    return;
                }

                if app.vim_enabled && !app.vim_normal {
                    app.vim_normal = true;
                    let len = app.input.chars().count();
                    if len > 0 && app.cursor_chars >= len {
                        app.cursor_chars = len - 1;
                    }
                    return;
                }

                app.scroll_from_bottom = 0;
                return;
            }

            // Any non-Esc key resets Esc-Esc timer
            app.last_esc_at = None;

            // @path autocomplete popup navigation & completion
            if key.code == KeyCode::Tab {
                if !app.at_popup_matches.is_empty() {
                    app.complete_selected_at_path();
                    return;
                }
                if detect_at_path_token(&app.input, app.cursor_chars).is_some() {
                    app.refresh_at_popup(true);
                    if app.at_popup_matches.len() == 1 {
                        app.complete_selected_at_path();
                    }
                    return;
                }
            }

            if !app.at_popup_matches.is_empty() {
                match key.code {
                    KeyCode::Up => {
                        if app.at_popup_selected > 0 {
                            app.at_popup_selected -= 1;
                        } else {
                            app.at_popup_selected = app.at_popup_matches.len() - 1;
                        }
                        return;
                    }
                    KeyCode::Down => {
                        app.at_popup_selected =
                            (app.at_popup_selected + 1) % app.at_popup_matches.len();
                        return;
                    }
                    KeyCode::Enter => {
                        app.complete_selected_at_path();
                        return;
                    }
                    _ => {}
                }
            }

            // Optional Vim NORMAL mode handling in composer
            if app.vim_enabled && app.vim_normal && key.code != KeyCode::Enter {
                handle_vim_normal_key(app, key.code);
                app.refresh_at_popup(false);
                return;
            }

            match key.code {
                KeyCode::PageUp => {
                    app.scroll_from_bottom = app.scroll_from_bottom.saturating_add(10);
                }
                KeyCode::PageDown => {
                    app.scroll_from_bottom = app.scroll_from_bottom.saturating_sub(10);
                }
                KeyCode::Up => {
                    if !app.history.is_empty() {
                        let next_idx = match app.history_pos {
                            None => app.history.len() - 1,
                            Some(0) => 0,
                            Some(i) => i - 1,
                        };
                        app.history_pos = Some(next_idx);
                        app.input = app.history[next_idx].clone();
                        app.cursor_chars = app.input.chars().count();
                        app.refresh_at_popup(false);
                    }
                }
                KeyCode::Down => {
                    if let Some(i) = app.history_pos {
                        if i + 1 < app.history.len() {
                            app.history_pos = Some(i + 1);
                            app.input = app.history[i + 1].clone();
                        } else {
                            app.history_pos = None;
                            app.input.clear();
                        }
                        app.cursor_chars = app.input.chars().count();
                        app.refresh_at_popup(false);
                    }
                }
                KeyCode::Left => {
                    app.cursor_chars = app.cursor_chars.saturating_sub(1);
                    app.refresh_at_popup(false);
                }
                KeyCode::Right => {
                    let max_c = app.input.chars().count();
                    if app.cursor_chars < max_c {
                        app.cursor_chars += 1;
                    }
                    app.refresh_at_popup(false);
                }
                KeyCode::Home => {
                    app.cursor_chars = 0;
                    app.refresh_at_popup(false);
                }
                KeyCode::End => {
                    app.cursor_chars = app.input.chars().count();
                    app.scroll_from_bottom = 0;
                    app.refresh_at_popup(false);
                }
                KeyCode::Backspace => {
                    if app.cursor_chars > 0 {
                        let byte_idx = char_to_byte_idx(&app.input, app.cursor_chars - 1);
                        app.input.remove(byte_idx);
                        app.cursor_chars -= 1;
                        app.refresh_at_popup(false);
                    }
                }
                KeyCode::Delete => {
                    let max_c = app.input.chars().count();
                    if app.cursor_chars < max_c {
                        let byte_idx = char_to_byte_idx(&app.input, app.cursor_chars);
                        app.input.remove(byte_idx);
                        app.refresh_at_popup(false);
                    }
                }
                KeyCode::Enter => {
                    let submitted = app.input.trim().to_string();
                    if app.busy && !matches!(submitted.as_str(), "/quit" | "/exit" | "/q") {
                        app.activity = "Busy. Draft retained. Press Esc to interrupt.".into();
                        return;
                    }
                    app.input.clear();
                    app.cursor_chars = 0;
                    app.history_pos = None;
                    app.vim_pending_d = false;
                    app.at_popup_matches.clear();
                    app.at_popup_dismissed = None;
                    if submitted.is_empty() {
                        return;
                    }
                    app.history.push(submitted.clone());
                    app.scroll_from_bottom = 0;
                    submit_or_expand_input(app, &submitted, ev_tx, done_tx).await;
                }
                KeyCode::Char(ch) => {
                    let byte_idx = char_to_byte_idx(&app.input, app.cursor_chars);
                    app.input.insert(byte_idx, ch);
                    app.cursor_chars += 1;
                    app.refresh_at_popup(false);
                }
                _ => {}
            }
        }
        _ => {}
    }
}

fn handle_vim_normal_key(app: &mut TuiApp, code: KeyCode) {
    if code == KeyCode::Char('d') {
        if app.vim_pending_d {
            app.input.clear();
            app.cursor_chars = 0;
            app.vim_pending_d = false;
        } else {
            app.vim_pending_d = true;
        }
        return;
    }
    app.vim_pending_d = false;

    let char_len = app.input.chars().count();
    match code {
        KeyCode::Char('i') => {
            app.vim_normal = false;
        }
        KeyCode::Char('a') => {
            if app.cursor_chars < char_len {
                app.cursor_chars += 1;
            }
            app.vim_normal = false;
        }
        KeyCode::Char('I') => {
            app.cursor_chars = app
                .input
                .chars()
                .position(|c| !c.is_whitespace())
                .unwrap_or(0);
            app.vim_normal = false;
        }
        KeyCode::Char('A') => {
            app.cursor_chars = char_len;
            app.vim_normal = false;
        }
        KeyCode::Char('h') | KeyCode::Left => {
            app.cursor_chars = app.cursor_chars.saturating_sub(1);
        }
        KeyCode::Char('l') | KeyCode::Right => {
            if app.cursor_chars + 1 < char_len {
                app.cursor_chars += 1;
            }
        }
        KeyCode::Char('0') | KeyCode::Home => {
            app.cursor_chars = 0;
        }
        KeyCode::Char('$') | KeyCode::End => {
            app.cursor_chars = char_len.saturating_sub(1);
        }
        KeyCode::Char('w') => {
            app.cursor_chars = vim_next_word_pos(&app.input, app.cursor_chars);
        }
        KeyCode::Char('b') => {
            app.cursor_chars = vim_prev_word_pos(&app.input, app.cursor_chars);
        }
        KeyCode::Char('x') | KeyCode::Delete => {
            if app.cursor_chars < char_len {
                let b = char_to_byte_idx(&app.input, app.cursor_chars);
                app.input.remove(b);
                let new_len = app.input.chars().count();
                if new_len > 0 && app.cursor_chars >= new_len {
                    app.cursor_chars = new_len - 1;
                } else if new_len == 0 {
                    app.cursor_chars = 0;
                }
            }
        }
        KeyCode::Char('C') => {
            let b = char_to_byte_idx(&app.input, app.cursor_chars);
            app.input.truncate(b);
            app.vim_normal = false;
        }
        KeyCode::PageUp => {
            app.scroll_from_bottom = app.scroll_from_bottom.saturating_add(10);
        }
        KeyCode::PageDown => {
            app.scroll_from_bottom = app.scroll_from_bottom.saturating_sub(10);
        }
        _ => {}
    }
}

fn vim_next_word_pos(s: &str, cur: usize) -> usize {
    let chars: Vec<char> = s.chars().collect();
    if chars.is_empty() {
        return 0;
    }
    let mut i = cur.min(chars.len() - 1);
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    if is_word(chars[i]) {
        while i < chars.len() && is_word(chars[i]) {
            i += 1;
        }
    } else if !chars[i].is_whitespace() {
        while i < chars.len() && !is_word(chars[i]) && !chars[i].is_whitespace() {
            i += 1;
        }
    }
    while i < chars.len() && chars[i].is_whitespace() {
        i += 1;
    }
    i.min(chars.len().saturating_sub(1))
}

fn vim_prev_word_pos(s: &str, cur: usize) -> usize {
    let chars: Vec<char> = s.chars().collect();
    if chars.is_empty() || cur == 0 {
        return 0;
    }
    let mut i = cur.min(chars.len()) - 1;
    while i > 0 && chars[i].is_whitespace() {
        i -= 1;
    }
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    if is_word(chars[i]) {
        while i > 0 && is_word(chars[i - 1]) {
            i -= 1;
        }
    } else {
        while i > 0 && !is_word(chars[i - 1]) && !chars[i - 1].is_whitespace() {
            i -= 1;
        }
    }
    i
}

fn handle_modal_key(app: &mut TuiApp, key: KeyEvent) {
    let Some(mut modal) = app.modal.take() else {
        return;
    };

    match &mut modal {
        ActiveModal::Rewind(st) => match key.code {
            KeyCode::Esc => {
                return;
            }
            KeyCode::Up | KeyCode::Char('k') => {
                if st.selected_idx > 0 {
                    st.selected_idx -= 1;
                    st.preview = compute_rewind_preview(&app.session, st.selected_idx);
                    st.awaiting_force_confirm = false;
                }
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if st.selected_idx + 1 < st.messages.len() {
                    st.selected_idx += 1;
                    st.preview = compute_rewind_preview(&app.session, st.selected_idx);
                    st.awaiting_force_confirm = false;
                }
            }
            KeyCode::Tab | KeyCode::Right | KeyCode::Char('l') => {
                st.mode = st.mode.next();
                st.awaiting_force_confirm = false;
            }
            KeyCode::BackTab | KeyCode::Left | KeyCode::Char('h') => {
                st.mode = st.mode.prev();
                st.awaiting_force_confirm = false;
            }
            KeyCode::Enter => {
                let target_idx = st.selected_idx;
                let mode = st.mode;
                let has_conflict = st
                    .preview
                    .as_ref()
                    .map(|list| list.iter().any(|f| f.conflict))
                    .unwrap_or(false);

                if mode.includes_code() && has_conflict && !st.awaiting_force_confirm {
                    st.awaiting_force_confirm = true;
                    app.modal = Some(modal);
                    return;
                }

                let mut summary_parts = Vec::new();
                if mode.includes_code() {
                    let snaps = SnapshotManager::new(
                        &PathBuf::from(&app.session.config.workdir),
                        &app.session.dir,
                        &app.session.id,
                    );
                    let commit_opt = st
                        .messages
                        .get(target_idx)
                        .and_then(|m| m.commit.clone())
                        .filter(|commit| !commit.trim().is_empty());

                    match commit_opt {
                        Some(commit) => {
                            match snaps.rewind_code_to(&commit, st.awaiting_force_confirm) {
                                Ok(code_out) => {
                                    summary_parts
                                        .push(format!("{} file(s) restored", code_out.files.len()));
                                    app.project_files_loaded_at = None;
                                }
                                Err(e) => {
                                    app.entries
                                        .push(ChatEntry::Error(format!("Code rewind failed: {e}")));
                                    return;
                                }
                            }
                        }
                        None => {
                            app.entries.push(ChatEntry::Error(
                                "No file checkpoint for this turn. Select Conversation to rewind only the chat.".into(),
                            ));
                            return;
                        }
                    }
                }

                if mode.includes_conversation() {
                    match app.session.rewind_conversation(target_idx) {
                        Ok((rewound_prompt, _cut)) => {
                            app.entries = hydrate_entries(&app.session);
                            app.input = rewound_prompt;
                            app.cursor_chars = app.input.chars().count();
                            if app.vim_enabled {
                                app.vim_normal = false;
                            }
                            app.refresh_at_popup(false);
                            summary_parts.push(format!(
                                "conversation rewound to before turn #{}",
                                target_idx + 1
                            ));
                        }
                        Err(e) => {
                            app.entries
                                .push(ChatEntry::Error(format!("Conversation rewind failed: {e}")));
                            return;
                        }
                    }
                }

                app.entries.push(ChatEntry::Notice(format!(
                    "Rewind ({}) complete: {}.",
                    mode.label(),
                    summary_parts.join(", ")
                )));
                return;
            }
            _ => {}
        },
        ActiveModal::Resume(st) => {
            if key.modifiers.contains(KeyModifiers::CONTROL) {
                match key.code {
                    KeyCode::Char('a') => {
                        st.all_folders = !st.all_folders;
                        st.sessions =
                            filter_sessions_for_resume(&app.session.config.workdir, st.all_folders);
                        if st.selected_idx >= st.sessions.len() {
                            st.selected_idx = st.sessions.len().saturating_sub(1);
                        }
                        app.modal = Some(modal);
                        return;
                    }
                    KeyCode::Char('d') => {
                        if let Some(target) = st.sessions.get(st.selected_idx).cloned() {
                            let deleting_current = target.id == app.session.id;
                            if let Err(e) = trash_session(&target.id) {
                                app.entries.push(ChatEntry::Error(format!(
                                    "Failed trashing session {}: {e}",
                                    target.id
                                )));
                            } else {
                                if deleting_current {
                                    if let Ok(fresh) = SessionHandle::create(CreateSessionOpts {
                                        cwd: Some(PathBuf::from(&app.session.config.workdir)),
                                        interactive: true,
                                        provider: Some(app.session.config.provider.clone()),
                                        model: Some(app.session.config.model.clone()),
                                        api_base: Some(app.session.config.api_base.clone()),
                                        api_key_env: app.session.config.api_key_env.clone(),
                                        effort: Some(app.session.config.reasoning_effort.clone()),
                                        ..Default::default()
                                    }) {
                                        app.session = fresh;
                                        app.entries = hydrate_entries(&app.session);
                                    }
                                }
                                st.sessions = filter_sessions_for_resume(
                                    &app.session.config.workdir,
                                    st.all_folders,
                                );
                                if st.selected_idx >= st.sessions.len() {
                                    st.selected_idx = st.sessions.len().saturating_sub(1);
                                }
                            }
                        }
                        app.modal = Some(modal);
                        return;
                    }
                    _ => {}
                }
            }

            match key.code {
                KeyCode::Esc => {
                    app.should_quit = st.startup.is_some();
                    return;
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    st.selected_idx = st.selected_idx.saturating_sub(1);
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    if !st.sessions.is_empty() && st.selected_idx + 1 < st.sessions.len() {
                        st.selected_idx += 1;
                    }
                }
                KeyCode::Enter => {
                    if let Some(chosen) = st.sessions.get(st.selected_idx) {
                        let loaded = SessionHandle::load_dir(&chosen.dir).and_then(|session| {
                            match &st.startup {
                                Some(options) => options.apply(session),
                                None => Ok(session),
                            }
                        });
                        match loaded {
                            Ok(loaded) => {
                                let title = if loaded.record.title.is_empty() {
                                    loaded.id.clone()
                                } else {
                                    format!("{} ({})", loaded.record.title, loaded.id)
                                };
                                app.session = loaded;
                                app.entries = hydrate_entries(&app.session);
                                app.scroll_from_bottom = 0;
                                app.project_files_loaded_at = None;
                                app.entries
                                    .push(ChatEntry::Notice(format!("Resumed session {title}.")));
                                return;
                            }
                            Err(e) => {
                                app.entries.push(ChatEntry::Error(format!(
                                    "Could not load session {}: {e}",
                                    chosen.id
                                )));
                                if st.startup.is_some() {
                                    app.modal = Some(modal);
                                }
                                return;
                            }
                        }
                    }
                    app.modal = Some(modal);
                    return;
                }
                _ => {}
            }
        }
    }

    app.modal = Some(modal);
}

fn start_inline_shell(
    app: &mut TuiApp,
    command: &str,
    shared: bool,
    done_tx: mpsc::UnboundedSender<WorkerDone>,
) {
    if command.is_empty() || app.busy {
        return;
    }
    let cancel = CancellationToken::new();
    app.cancel = Some(cancel.clone());
    app.busy = true;
    app.activity = "Running shell…".into();
    let session = app.session.clone();
    let command = command.to_string();
    tokio::spawn(async move {
        let result = run_inline_shell(&session, command, shared, cancel).await;
        let _ = done_tx.send(WorkerDone::ShellFinished(result));
    });
}

async fn run_inline_shell(
    session: &SessionHandle,
    command: String,
    shared: bool,
    cancel: CancellationToken,
) -> Result<ChatEntry> {
    let args = BashArgs {
        command,
        description: None,
        timeout_s: session.config.bash_timeout_s.clamp(1, 86_400),
    };
    // Local-only shell output must stay out of the session, including its on-disk logs.
    let private_dir = (!shared).then(tempfile::tempdir).transpose()?;
    let output_root = private_dir
        .as_ref()
        .map_or(session.dir.as_path(), |dir| dir.path());
    let outcome = execute_bash(
        &args,
        Path::new(&session.config.workdir),
        output_root,
        session.meta.turn,
        uuid::Uuid::new_v4().as_u128() as usize,
        session.config.tool_output_max_chars,
        None,
        cancel,
    )
    .await?;
    if outcome.interrupted {
        return Ok(ChatEntry::Notice("Shell command interrupted.".into()));
    }
    let rc = outcome.exit_code.unwrap_or(-1);
    let text = outcome
        .output_for_model
        .rsplit_once('\n')
        .map(|(body, _)| body)
        .unwrap_or("");
    let visibility = if shared {
        let mut tm = TranscriptManager::load_or_init(&session.dir)?;
        let note = format!("[user ran `$ {}` (exit {rc})]\n{text}", args.command);
        tm.push_harness_note(&session.config.provider, &note);
        tm.save(true)?;
        session.append_journal(
            "shell",
            session.meta.turn,
            serde_json::json!({ "command": args.command, "rc": rc, "output": text, "shared": true }),
        );
        "shared in context"
    } else {
        "local only"
    };
    Ok(ChatEntry::Tool {
        command: args.command,
        description: Some(
            if shared {
                "!shell (shared)"
            } else {
                "!!shell (local)"
            }
            .into(),
        ),
        output: text.to_string(),
        status: Some((
            outcome.ok,
            format!("{} · {visibility}", outcome.status_label),
        )),
    })
}

/// Executes a built-in slash command or expands a custom Markdown command / skill into `Some(prompt_to_send)`.
fn handle_slash_command(
    app: &mut TuiApp,
    raw: &str,
    ev_tx: mpsc::UnboundedSender<AgentEvent>,
    done_tx: mpsc::UnboundedSender<WorkerDone>,
) -> Option<String> {
    let mut parts = raw.trim_start_matches('/').splitn(2, char::is_whitespace);
    let cmd = parts.next().unwrap_or("").to_lowercase();
    let arg = parts.next().map(|s| s.trim()).unwrap_or("");

    match cmd.as_str() {
        "quit" | "exit" | "q" => {
            app.should_quit = true;
        }
        "help" | "h" => {
            let workdir = PathBuf::from(&app.session.config.workdir);
            let trusted = UserConfig::load().project_instructions_enabled(&app.session.config);
            let custom = discover_user_commands(&workdir, trusted, BUILTIN_TUI_COMMANDS);
            let mut msg = String::from(
                "Commands:\n  \
                 Conversation: /undo [force|put-back] · /diff · /compact · /context [edit] · /copy [code] · /export [PATH] · /fork · /thinking <titles|full|off>\n  \
                 Session:      /new (/clear) · /resume · /rename <title> · /status · /usage · /quit\n  \
                 Model/Setup:  /model <id> · /effort <none|low|medium|high|xhigh|max> · /mcp [server] · /skills · /theme [dark|light] · /vim [on|off]\n  \
                 Keys/Shell:   Esc Esc (rewind modal) · @path + Tab (file autocomplete) · !cmd (shared shell) · !!cmd (local shell)",
            );
            if !custom.is_empty() {
                msg.push_str("\n  Prompt commands & skills:");
                for c in custom.iter().take(12) {
                    let kind_tag = match c.kind {
                        UserCommandKind::Skill => " (skill)",
                        _ => "",
                    };
                    msg.push_str(&format!(
                        "\n    /{}{} — {}",
                        c.name, kind_tag, c.description
                    ));
                }
            }
            app.entries.push(ChatEntry::Notice(msg));
        }
        "undo" => {
            if app.busy {
                app.entries.push(ChatEntry::Error(
                    "Cannot /undo while a turn is running.".into(),
                ));
                return None;
            }
            let snaps = SnapshotManager::new(
                &PathBuf::from(&app.session.config.workdir),
                &app.session.dir,
                &app.session.id,
            );
            let res = if arg.eq_ignore_ascii_case("put-back") || arg.eq_ignore_ascii_case("putback")
            {
                snaps.put_back()
            } else {
                snaps.undo(arg == "force")
            };
            match res {
                Ok(out) => {
                    let list: Vec<String> = out
                        .files
                        .iter()
                        .map(|f| format!("{} {}", f.status, f.path))
                        .collect();
                    app.entries.push(ChatEntry::Notice(format!(
                        "Undid '{}': {}",
                        out.label,
                        if list.is_empty() {
                            "no file modifications".into()
                        } else {
                            list.join(", ")
                        }
                    )));
                    app.project_files_loaded_at = None;
                }
                Err(e) => app.entries.push(ChatEntry::Error(format!("Undo: {e}"))),
            }
        }
        "diff" => {
            let snaps = SnapshotManager::new(
                &PathBuf::from(&app.session.config.workdir),
                &app.session.dir,
                &app.session.id,
            );
            match snaps.diff_commits(None, None) {
                Ok(rep) if !rep.patch.trim().is_empty() => {
                    app.entries.push(ChatEntry::Tool {
                        command: "git diff (last turn)".into(),
                        description: Some(format!("{} changed file(s)", rep.files.len())),
                        output: rep.patch,
                        status: Some((true, rep.label)),
                    });
                }
                _ => app
                    .entries
                    .push(ChatEntry::Notice("No turn file diff recorded yet.".into())),
            }
        }
        "model" => {
            if arg.is_empty() {
                app.entries.push(ChatEntry::Notice(format!(
                    "Active model: {} (provider: {}, effort: {}). Usage: /model <model_id>",
                    app.session.config.model,
                    app.session.config.provider,
                    app.session.config.reasoning_effort
                )));
            } else {
                app.session.config.model = arg.to_string();
                if let Some(cw) = lookup_model_metadata(arg).context_window {
                    app.session.config.context_window = Some(cw);
                }
                let _ = app.session.save_config();
                app.entries
                    .push(ChatEntry::Notice(format!("Switched model to '{arg}'.")));
            }
        }
        "effort" => {
            if arg.is_empty() {
                app.entries.push(ChatEntry::Notice(format!(
                    "Active reasoning effort: {}. Options: none, low, medium, high, xhigh, max",
                    app.session.config.reasoning_effort
                )));
            } else {
                app.session.config.reasoning_effort = arg.to_string();
                let _ = app.session.save_config();
                app.entries.push(ChatEntry::Notice(format!(
                    "Set reasoning effort to '{arg}'."
                )));
            }
        }
        "new" | "clear" => {
            if app.busy {
                app.entries
                    .push(ChatEntry::Error("Interrupt current turn first.".into()));
                return None;
            }
            if let Ok(fresh) = SessionHandle::create(CreateSessionOpts {
                cwd: Some(PathBuf::from(&app.session.config.workdir)),
                interactive: true,
                provider: Some(app.session.config.provider.clone()),
                model: Some(app.session.config.model.clone()),
                api_base: Some(app.session.config.api_base.clone()),
                api_key_env: app.session.config.api_key_env.clone(),
                effort: Some(app.session.config.reasoning_effort.clone()),
                ..Default::default()
            }) {
                let id = fresh.id.clone();
                app.session = fresh;
                app.entries.clear();
                app.entries
                    .push(ChatEntry::Notice(format!("Started new session {id}.")));
            }
        }
        "resume" => {
            if app.busy {
                app.entries
                    .push(ChatEntry::Error("Interrupt current turn first.".into()));
                return None;
            }
            if arg.is_empty() {
                app.open_resume_modal(None);
            } else {
                match SessionHandle::load_by_id_or_prefix(arg) {
                    Ok(loaded) => {
                        let id = loaded.id.clone();
                        app.session = loaded;
                        app.entries = hydrate_entries(&app.session);
                        app.scroll_from_bottom = 0;
                        app.project_files_loaded_at = None;
                        app.entries
                            .push(ChatEntry::Notice(format!("Resumed session {id}.")));
                    }
                    Err(e) => app
                        .entries
                        .push(ChatEntry::Error(format!("Resume failed: {e}"))),
                }
            }
        }
        "fork" | "branch" => match app.session.fork() {
            Ok(forked) => {
                let id = forked.id.clone();
                app.session = forked;
                app.entries.push(ChatEntry::Notice(format!(
                    "Branched into forked session {id}."
                )));
            }
            Err(e) => app.entries.push(ChatEntry::Error(e.to_string())),
        },
        "rename" => {
            if !arg.is_empty() {
                app.session.record.title = arg.to_string();
                let _ = app.session.save_record();
                app.entries
                    .push(ChatEntry::Notice(format!("Renamed session to '{arg}'.")));
            } else {
                app.entries
                    .push(ChatEntry::Notice("Usage: /rename <title>".into()));
            }
        }
        "thinking" => {
            app.thinking_mode = match arg {
                "full" => ThinkingMode::Full,
                "off" => ThinkingMode::Off,
                _ => ThinkingMode::Titles,
            };
            let mut cfg = UserConfig::load();
            cfg.show_thinking = Some(match app.thinking_mode {
                ThinkingMode::Full => "full".into(),
                ThinkingMode::Off => "off".into(),
                ThinkingMode::Titles => "titles".into(),
            });
            let _ = cfg.save();
            app.entries.push(ChatEntry::Notice(format!(
                "Thinking display set to {:?}.",
                app.thinking_mode
            )));
        }
        "compact" => {
            if app.busy {
                app.entries.push(ChatEntry::Error(
                    "Cannot /compact while a turn is running.".into(),
                ));
                return None;
            }
            start_compaction_task(app, ev_tx, done_tx);
        }
        "export" => {
            let workdir = PathBuf::from(&app.session.config.workdir);
            let target_path = if arg.is_empty() {
                workdir.join(format!("freehand-{}.html", app.session.id))
            } else {
                let p = PathBuf::from(arg);
                if p.is_absolute() {
                    p
                } else {
                    workdir.join(p)
                }
            };

            let is_html = target_path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("html") || e.eq_ignore_ascii_case("htm"))
                .unwrap_or(arg.is_empty());

            let content = if is_html {
                export_session_html(&app.session)
            } else {
                export_session_markdown(&app.session)
            };

            if let Some(parent) = target_path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            match fs::write(&target_path, content) {
                Ok(()) => {
                    app.entries.push(ChatEntry::Notice(format!(
                        "Exported {} to {}",
                        if is_html { "HTML" } else { "Markdown" },
                        target_path.display()
                    )));
                }
                Err(e) => {
                    app.entries.push(ChatEntry::Error(format!(
                        "Failed writing export to {}: {e}",
                        target_path.display()
                    )));
                }
            }
        }
        "copy" => {
            let want_code = arg.eq_ignore_ascii_case("code");
            let assistant_msgs: Vec<&str> = app
                .entries
                .iter()
                .filter_map(|e| match e {
                    ChatEntry::Assistant(t) if !t.trim().is_empty() => Some(t.as_str()),
                    _ => None,
                })
                .collect();

            if assistant_msgs.is_empty() {
                app.entries.push(ChatEntry::Notice(
                    "No assistant reply available to copy yet.".into(),
                ));
                return None;
            }

            let target_text: Option<String> = if want_code {
                assistant_msgs
                    .iter()
                    .rev()
                    .find_map(|msg| extract_last_fenced_code_block(msg))
            } else if let Ok(nth) = arg.parse::<usize>() {
                let idx = nth.max(1);
                assistant_msgs
                    .iter()
                    .rev()
                    .nth(idx - 1)
                    .map(|s| (*s).to_string())
            } else {
                assistant_msgs.last().map(|s| (*s).to_string())
            };

            let Some(text_to_copy) = target_text else {
                app.entries.push(ChatEntry::Notice(
                    "No fenced code block found in assistant replies.".into(),
                ));
                return None;
            };

            let char_count = text_to_copy.chars().count();
            let line_count = text_to_copy.lines().count().max(1);
            match arboard::Clipboard::new().and_then(|mut cb| cb.set_text(text_to_copy)) {
                Ok(()) => {
                    app.entries.push(ChatEntry::Notice(format!(
                        "Copied {} ({} line{}, {} chars) to system clipboard.",
                        if want_code {
                            "last code block"
                        } else {
                            "assistant message"
                        },
                        line_count,
                        if line_count == 1 { "" } else { "s" },
                        fmt_commas(char_count as u64)
                    )));
                }
                Err(e) => {
                    app.entries.push(ChatEntry::Error(format!(
                        "System clipboard unavailable: {e}"
                    )));
                }
            }
        }
        "context" => {
            let has_editor = std::env::var("VISUAL")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .is_some()
                || std::env::var("EDITOR")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .is_some();

            if arg.eq_ignore_ascii_case("edit") && has_editor {
                if app.busy {
                    app.entries.push(ChatEntry::Error(
                        "Cannot edit transcript.json while a turn is running.".into(),
                    ));
                } else {
                    app.pending_context_editor = true;
                }
                return None;
            }

            if let Ok(tm) = TranscriptManager::load_or_init(&app.session.dir) {
                let items = tm.summarize_context();
                let est = tm.estimated_tokens();
                let t_path = TranscriptManager::transcript_path(&app.session.dir);

                let mut by_kind: BTreeMap<String, (usize, u64)> = BTreeMap::new();
                for it in &items {
                    let slot = by_kind.entry(it.kind.clone()).or_insert((0, 0));
                    slot.0 += 1;
                    slot.1 += it.tokens;
                }

                let mut lines = vec![format!(
                    "transcript.json: {} items (~{} tokens) at {}",
                    items.len(),
                    fmt_commas(est),
                    t_path.display()
                )];
                if !by_kind.is_empty() {
                    let breakdown: Vec<String> = by_kind
                        .iter()
                        .map(|(k, (cnt, tok))| format!("{k}: {cnt} (~{} tok)", fmt_commas(*tok)))
                        .collect();
                    lines.push(format!("  By kind: {}", breakdown.join(" · ")));
                }
                let start = items.len().saturating_sub(15);
                if start > 0 {
                    lines.push(format!("  … ({start} earlier items omitted)"));
                }
                for (offset, it) in items[start..].iter().enumerate() {
                    let idx = start + offset + 1;
                    let img_tag = if it.images > 0 {
                        format!(" [+{} img]", it.images)
                    } else {
                        String::new()
                    };
                    let prev: String = it.preview.chars().take(72).collect();
                    lines.push(format!(
                        "  #{idx:<3} [{:<9}] ~{:>6} tok{img_tag}: {prev}",
                        it.kind,
                        fmt_commas(it.tokens)
                    ));
                }
                if arg.eq_ignore_ascii_case("edit") && !has_editor {
                    lines.push(
                        "  Note: Set $EDITOR or $VISUAL to open transcript.json with `/context edit`."
                            .into(),
                    );
                } else if has_editor {
                    lines.push(
                        "  Tip: Run `/context edit` to edit transcript.json in $EDITOR.".into(),
                    );
                }
                app.entries.push(ChatEntry::Notice(lines.join("\n")));
            }
        }
        "mcp" => {
            let servers = list_mcp_servers();
            if servers.is_empty() {
                app.entries.push(ChatEntry::Notice(
                    "No MCP servers configured. Add one from CLI: `freehand mcp add <NAME> -- <CMD> [ARGS...]` or `freehand mcp add <NAME> --url <URL>`."
                        .into(),
                ));
                return None;
            }
            if arg.is_empty() {
                let mut lines = vec![format!("Configured MCP servers ({}):", servers.len())];
                for s in &servers {
                    let persist = if s.config.persistent {
                        " (persistent)"
                    } else {
                        ""
                    };
                    lines.push(format!(
                        "  • {:<16} [{}] {}{persist}",
                        s.name, s.transport, s.target
                    ));
                }
                lines.push("  Tip: `/mcp <name>` queries live tools from a server.".into());
                app.entries.push(ChatEntry::Notice(lines.join("\n")));
            } else {
                let server_name = arg.to_string();
                app.entries.push(ChatEntry::Notice(format!(
                    "Querying tools from MCP server '{server_name}'…"
                )));
                tokio::spawn(async move {
                    match list_mcp_tools(&server_name, 30).await {
                        Ok(tools) => {
                            let mut lines = vec![format!(
                                "MCP server '{server_name}' ({} tool{}):",
                                tools.len(),
                                if tools.len() == 1 { "" } else { "s" }
                            )];
                            for t in tools {
                                let desc = t
                                    .description
                                    .as_deref()
                                    .and_then(|d| d.lines().next())
                                    .unwrap_or("");
                                lines.push(format!("  • {:<22} {}", t.name, desc));
                            }
                            let _ = done_tx.send(WorkerDone::NoticeMessage(lines.join("\n")));
                        }
                        Err(e) => {
                            let _ = done_tx.send(WorkerDone::ErrorMessage(format!(
                                "MCP '{server_name}': {e}"
                            )));
                        }
                    }
                });
            }
        }
        "skills" => {
            let workdir = PathBuf::from(&app.session.config.workdir);
            let trusted = UserConfig::load().project_instructions_enabled(&app.session.config);
            let skills = discover_skills(&workdir, trusted);
            if skills.is_empty() {
                app.entries.push(ChatEntry::Notice(
                    "No SKILL.md skills found in ~/.freehand/skills or project .agents/skills / .freehand/skills."
                        .into(),
                ));
            } else {
                let mut lines = vec![format!("Discovered skills ({}):", skills.len())];
                for sk in skills {
                    lines.push(format!(
                        "  • /{:<18} {} ({})",
                        sk.name,
                        sk.description,
                        sk.path.display()
                    ));
                }
                app.entries.push(ChatEntry::Notice(lines.join("\n")));
            }
        }
        "usage" => {
            let m = &app.session.meta;
            let cached_pct = if m.input_tokens > 0 {
                format!(
                    " ({:.0}% cached)",
                    (m.cached_tokens as f64 * 100.0) / (m.input_tokens as f64)
                )
            } else {
                String::new()
            };
            let sess_cost = if m.cost_known {
                format!(" · ${:.4}", m.cost_usd)
            } else {
                " · cost n/a".into()
            };
            let mut lines = vec![format!(
                "This session ({}): {} model calls · {} bash calls · in {}{cached_pct} · out {}{sess_cost}",
                app.session.id,
                m.turn,
                m.commands_run,
                fmt_commas(m.input_tokens),
                fmt_commas(m.output_tokens)
            )];

            let stats_7d = collect_usage_stats(7, false);
            if stats_7d.rows.is_empty() {
                lines.push("7-day usage: no completed sessions recorded yet.".into());
            } else {
                lines.push("Last 7 days (local logs):".into());
                for l in stats_7d.formatted_table.lines() {
                    lines.push(format!("  {l}"));
                }
            }
            app.entries.push(ChatEntry::Notice(lines.join("\n")));
        }
        "theme" => {
            let next_theme = if arg.is_empty() {
                match app.theme {
                    ThemeMode::Dark => ThemeMode::Light,
                    ThemeMode::Light => ThemeMode::Dark,
                }
            } else if arg.eq_ignore_ascii_case("dark") {
                ThemeMode::Dark
            } else if arg.eq_ignore_ascii_case("light") {
                ThemeMode::Light
            } else {
                app.entries
                    .push(ChatEntry::Error("Usage: /theme [dark|light]".into()));
                return None;
            };
            app.theme = next_theme;
            let mut cfg = UserConfig::load();
            cfg.web_theme = Some(next_theme.as_str().to_string());
            let _ = cfg.save();
            app.entries.push(ChatEntry::Notice(format!(
                "Switched TUI theme to '{}'.",
                next_theme.as_str()
            )));
        }
        "vim" => {
            let enable = if arg.is_empty() {
                !app.vim_enabled
            } else if arg.eq_ignore_ascii_case("on") {
                true
            } else if arg.eq_ignore_ascii_case("off") {
                false
            } else {
                app.entries
                    .push(ChatEntry::Error("Usage: /vim [on|off]".into()));
                return None;
            };
            app.vim_enabled = enable;
            app.vim_normal = false;
            app.vim_pending_d = false;
            let mut cfg = UserConfig::load();
            cfg.extra.insert(
                "editor_mode".into(),
                serde_json::Value::String(if enable { "vim".into() } else { "emacs".into() }),
            );
            let _ = cfg.save();
            app.entries.push(ChatEntry::Notice(if enable {
                "Vim modal editing enabled (Esc enters NORMAL mode; i/a/I/A enter INSERT; h/l/0/$/w/b move; x/dd/C edit)."
                    .into()
            } else {
                "Vim modal editing disabled (standard keybindings active).".into()
            }));
        }
        "status" => {
            let creds: Vec<String> = list_credential_statuses()
                .into_iter()
                .filter(|c| c.present)
                .map(|c| format!("{} ({})", c.name, c.source))
                .collect();
            app.entries.push(ChatEntry::Notice(format!(
                "Session {} | provider={} model={} effort={} | theme={} vim={} | workdir={} | active credentials: {}",
                app.session.id,
                app.session.config.provider,
                app.session.config.model,
                app.session.config.reasoning_effort,
                app.theme.as_str(),
                if app.vim_enabled { "on" } else { "off" },
                app.session.config.workdir,
                if creds.is_empty() {
                    "none".into()
                } else {
                    creds.join(", ")
                }
            )));
        }
        _ => {
            // Check custom Markdown commands (/init, /review, ~/.freehand/commands/*.md, <repo>/.freehand/commands/*.md) & SKILL.md skills!
            let workdir = PathBuf::from(&app.session.config.workdir);
            let trusted = UserConfig::load().project_instructions_enabled(&app.session.config);
            if let Some(expanded) =
                expand_user_slash_command(&workdir, trusted, raw, BUILTIN_TUI_COMMANDS)
            {
                return Some(expanded);
            }

            app.entries.push(ChatEntry::Error(format!(
                "Unknown command '/{cmd}'. Type /help for available commands."
            )));
        }
    }
    None
}

fn extract_last_fenced_code_block(markdown: &str) -> Option<String> {
    let mut blocks: Vec<String> = Vec::new();
    let mut in_fence = false;
    let mut fence_marker = String::new();
    let mut cur_lines: Vec<&str> = Vec::new();

    for line in markdown.lines() {
        let trimmed = line.trim_start();
        if !in_fence {
            if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
                let ch = trimmed.chars().next().unwrap();
                let count = trimmed.chars().take_while(|&c| c == ch).count();
                fence_marker = std::iter::repeat_n(ch, count).collect();
                in_fence = true;
                cur_lines.clear();
            }
        } else if trimmed.starts_with(&fence_marker)
            && trimmed[fence_marker.len()..].trim().is_empty()
        {
            blocks.push(cur_lines.join("\n"));
            in_fence = false;
            cur_lines.clear();
        } else {
            cur_lines.push(line);
        }
    }

    if in_fence && !cur_lines.is_empty() {
        blocks.push(cur_lines.join("\n"));
    }

    blocks.pop()
}

fn collect_project_files(workdir: &Path) -> Vec<String> {
    if let Ok(out) = StdCommand::new("git")
        .args([
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ])
        .current_dir(workdir)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    {
        if out.status.success() {
            let mut files: Vec<String> = String::from_utf8_lossy(&out.stdout)
                .split('\0')
                .map(str::to_owned)
                .filter(|s| !s.is_empty())
                .take(10_000)
                .collect();
            files.sort();
            files.dedup();
            return files;
        }
    }

    let mut out = Vec::new();
    walk_dir_files(workdir, workdir, 0, &mut out);
    out.sort();
    out
}

fn walk_dir_files(root: &Path, cur: &Path, depth: usize, out: &mut Vec<String>) {
    if depth > 7 || out.len() >= 5_000 {
        return;
    }
    let Ok(entries) = fs::read_dir(cur) else {
        return;
    };
    for entry in entries.flatten() {
        if out.len() >= 5_000 {
            break;
        }
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if matches!(
            name_str.as_ref(),
            ".git"
                | "target"
                | "node_modules"
                | ".venv"
                | "venv"
                | "__pycache__"
                | ".mypy_cache"
                | ".pytest_cache"
                | ".DS_Store"
        ) {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            walk_dir_files(root, &path, depth + 1, out);
        } else if meta.is_file() {
            if let Ok(rel) = path.strip_prefix(root) {
                out.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
    }
}

pub fn fuzzy_match_files(files: &[String], query: &str, limit: usize) -> Vec<String> {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return files.iter().take(limit).cloned().collect();
    }
    let q_chars: Vec<char> = q.chars().collect();
    let mut scored: Vec<(u8, usize, &String)> = Vec::new();

    for f in files {
        let fl = f.to_lowercase();
        let base = fl.rsplit('/').next().unwrap_or(&fl);
        let tier = if base.starts_with(&q) {
            0
        } else if fl.starts_with(&q) {
            1
        } else if base.contains(&q) {
            2
        } else if fl.contains(&q) {
            3
        } else if is_subsequence(&q_chars, &fl) {
            4
        } else {
            continue;
        };
        scored.push((tier, f.len(), f));
    }

    scored.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(b.2))
    });
    scored
        .into_iter()
        .take(limit)
        .map(|(_, _, s)| s.clone())
        .collect()
}

fn is_subsequence(needle: &[char], haystack: &str) -> bool {
    let mut idx = 0;
    for ch in haystack.chars() {
        if idx < needle.len() && ch == needle[idx] {
            idx += 1;
            if idx == needle.len() {
                return true;
            }
        }
    }
    idx == needle.len()
}

fn draw_ui(f: &mut Frame, app: &TuiApp) {
    let area = f.area();
    let pal = app.theme.palette();

    if pal.bg != Color::Reset {
        f.render_widget(Block::default().style(Style::default().bg(pal.bg)), area);
    }

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1), // Header bar
            Constraint::Min(5),    // Conversation stream
            Constraint::Length(1), // 1/8th-block context & cost meter bar
            Constraint::Length(3), // Input composer
        ])
        .split(area);

    draw_header(f, chunks[0], app, &pal);
    draw_timeline(f, chunks[1], app, &pal);
    draw_meter(f, chunks[2], app, &pal);
    draw_composer(f, chunks[3], app, &pal);

    if !app.at_popup_matches.is_empty() && app.modal.is_none() {
        draw_at_popup(f, area, chunks[3], app, &pal);
    }

    if let Some(ref modal) = app.modal {
        match modal {
            ActiveModal::Rewind(st) => draw_rewind_modal(f, area, st, &pal),
            ActiveModal::Resume(st) => draw_resume_modal(f, area, st, &app.session.id, &pal),
        }
    }
}

fn draw_header(f: &mut Frame, area: Rect, app: &TuiApp, pal: &ThemePalette) {
    let spin = if app.busy {
        format!("{} ", SPINNER[app.spinner_idx])
    } else {
        "● ".to_string()
    };
    let status_color = if app.busy { pal.warn } else { pal.ok };
    let title_part = if app.session.record.title.is_empty() {
        &app.session.id
    } else {
        &app.session.record.title
    };

    let line = Line::from(vec![
        Span::styled(
            " FREEHAND ",
            Style::default()
                .fg(pal.accent_fg)
                .bg(pal.accent)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(format!(" rs v{VERSION} "), Style::default().fg(pal.dim)),
        Span::styled(
            format!(
                "{} ({}) ",
                app.session.config.model, app.session.config.reasoning_effort
            ),
            Style::default().fg(pal.cyan).add_modifier(Modifier::BOLD),
        ),
        Span::styled("│ ", Style::default().fg(pal.dim)),
        Span::styled(format!("{title_part} "), Style::default().fg(pal.fg_bold)),
        Span::styled("│ ", Style::default().fg(pal.dim)),
        Span::styled(spin, Style::default().fg(status_color)),
        Span::styled(&app.activity, Style::default().fg(status_color)),
    ]);

    f.render_widget(
        Paragraph::new(line).style(Style::default().bg(pal.bar_bg)),
        area,
    );
}

fn draw_timeline(f: &mut Frame, area: Rect, app: &TuiApp, pal: &ThemePalette) {
    let mut lines: Vec<Line> = Vec::new();
    for entry in &app.entries {
        match entry {
            ChatEntry::User(text) => {
                lines.push(Line::from(""));
                for (i, l) in text.lines().enumerate() {
                    let prefix = if i == 0 { "  You ▸ " } else { "        " };
                    lines.push(Line::from(vec![
                        Span::styled(
                            prefix,
                            Style::default().fg(pal.cyan).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            l.to_string(),
                            Style::default()
                                .fg(pal.fg_bold)
                                .add_modifier(Modifier::BOLD),
                        ),
                    ]));
                }
            }
            ChatEntry::Thinking(text) => match app.thinking_mode {
                ThinkingMode::Off => {}
                ThinkingMode::Titles => {
                    let first = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("…");
                    let preview: String = first.chars().take(100).collect();
                    lines.push(Line::from(vec![
                        Span::styled("  💭 ", Style::default().fg(pal.dim)),
                        Span::styled(
                            preview,
                            Style::default().fg(pal.dim).add_modifier(Modifier::ITALIC),
                        ),
                    ]));
                }
                ThinkingMode::Full => {
                    for l in text.lines() {
                        lines.push(Line::from(vec![
                            Span::styled("  💭 ", Style::default().fg(pal.dim)),
                            Span::styled(
                                l.to_string(),
                                Style::default().fg(pal.dim).add_modifier(Modifier::ITALIC),
                            ),
                        ]));
                    }
                }
            },
            ChatEntry::Assistant(text) => {
                lines.push(Line::from(""));
                let mut in_code = false;
                for l in text.lines() {
                    if l.trim_start().starts_with("```") {
                        in_code = !in_code;
                        lines.push(Line::from(Span::styled(
                            format!("  {l}"),
                            Style::default().fg(pal.dim),
                        )));
                        continue;
                    }
                    let style = if in_code {
                        Style::default().fg(pal.code_fg)
                    } else if l.starts_with('#') {
                        Style::default()
                            .fg(pal.heading_fg)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(pal.fg)
                    };
                    lines.push(Line::from(Span::styled(format!("  {l}"), style)));
                }
            }
            ChatEntry::Tool {
                command,
                description,
                output,
                status,
            } => {
                lines.push(Line::from(""));
                let title = description
                    .as_deref()
                    .unwrap_or_else(|| command.lines().next().unwrap_or("bash"));
                let badge = match status {
                    Some((true, st)) => {
                        Span::styled(format!(" ✓ {st}"), Style::default().fg(pal.ok))
                    }
                    Some((false, st)) => {
                        Span::styled(format!(" ✗ {st}"), Style::default().fg(pal.err))
                    }
                    None => Span::styled(" ⋯ running", Style::default().fg(pal.warn)),
                };
                lines.push(Line::from(vec![
                    Span::styled(
                        "  ┌─ bash ",
                        Style::default().fg(pal.accent).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(title.to_string(), Style::default().fg(pal.muted)),
                    badge,
                ]));
                for cl in command.lines().take(4) {
                    lines.push(Line::from(vec![
                        Span::styled("  │ $ ", Style::default().fg(pal.dim)),
                        Span::styled(cl.to_string(), Style::default().fg(pal.cyan)),
                    ]));
                }
                let out_lines: Vec<&str> = output.lines().collect();
                let start_idx = out_lines.len().saturating_sub(12);
                if start_idx > 0 {
                    lines.push(Line::from(Span::styled(
                        format!("  │   … ({start_idx} earlier lines)"),
                        Style::default().fg(pal.dim),
                    )));
                }
                for ol in &out_lines[start_idx..] {
                    lines.push(Line::from(vec![
                        Span::styled("  │ ", Style::default().fg(pal.dim)),
                        Span::styled((*ol).to_string(), Style::default().fg(pal.dim)),
                    ]));
                }
            }
            ChatEntry::ContextSpark {
                note,
                before,
                after,
            } => {
                lines.push(Line::from(""));
                let delta_str = match (before, after) {
                    (Some(b), Some(a)) if *b > 0 => {
                        let pct = ((*a as f64 - *b as f64) / (*b as f64)) * 100.0;
                        format!(
                            " · {} → ≈{} tokens ({:+.0}%)",
                            fmt_commas(*b),
                            fmt_commas(*a),
                            pct
                        )
                    }
                    _ => String::new(),
                };
                lines.push(Line::from(vec![
                    Span::styled("  ⚡ ", Style::default().fg(pal.spark)),
                    Span::styled(
                        format!("Context updated: {note}{delta_str}"),
                        Style::default().fg(pal.spark).add_modifier(Modifier::BOLD),
                    ),
                ]));
            }
            ChatEntry::Notice(msg) => {
                for (i, nl) in msg.lines().enumerate() {
                    let bullet = if i == 0 { "  • " } else { "    " };
                    lines.push(Line::from(vec![
                        Span::styled(bullet, Style::default().fg(pal.dim)),
                        Span::styled(nl.to_string(), Style::default().fg(pal.muted)),
                    ]));
                }
            }
            ChatEntry::Error(err) => {
                lines.push(Line::from(vec![
                    Span::styled(
                        "  ✖ Error: ",
                        Style::default().fg(pal.err).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(err.clone(), Style::default().fg(pal.err)),
                ]));
            }
        }
    }

    let inner_width = area.width.max(20) as usize;
    let estimated_wrapped: usize = lines
        .iter()
        .map(|l| {
            let w = l.width();
            if w == 0 {
                1
            } else {
                w.div_ceil(inner_width)
            }
        })
        .sum();
    let view_h = area.height as usize;
    let max_scroll = estimated_wrapped.saturating_sub(view_h) as u16;
    let scroll_y = max_scroll.saturating_sub(app.scroll_from_bottom);

    let paragraph = Paragraph::new(lines)
        .style(Style::default().bg(pal.bg))
        .wrap(Wrap { trim: false })
        .scroll((scroll_y, 0));
    f.render_widget(paragraph, area);
}

fn draw_meter(f: &mut Frame, area: Rect, app: &TuiApp, pal: &ThemePalette) {
    let window = app.session.config.context_window.unwrap_or(272_000).max(1);
    let highlight = app.slam_until.is_some_and(|t| Instant::now() < t);
    let line = meter_line(
        &app.session.meta,
        window,
        highlight,
        pal,
        area.width as usize,
    );
    f.render_widget(
        Paragraph::new(line).style(Style::default().bg(pal.bar_bg)),
        area,
    );
}

fn meter_line(
    m: &SessionMeta,
    window: u64,
    highlight: bool,
    pal: &ThemePalette,
    width: usize,
) -> Line<'static> {
    let used = m.last_context_tokens;
    let ratio = ((used as f64) / (window as f64)).clamp(0.0, 1.0);

    let bar_cells = 20usize;
    let total_eighths = (ratio * (bar_cells as f64) * 8.0).round() as usize;
    let mut bar = String::with_capacity(bar_cells * 3);
    for cell in 0..bar_cells {
        let rem = total_eighths.saturating_sub(cell * 8);
        let idx = rem.min(8);
        bar.push(EIGHTHS[idx]);
    }

    let bar_color = if highlight {
        pal.spark
    } else if ratio < 0.5 {
        pal.ok
    } else if ratio < 0.8 {
        pal.warn
    } else {
        pal.err
    };

    let cost_txt = if m.cost_known {
        format!("${:.2}", m.cost_usd)
    } else {
        "n/a".into()
    };

    let dim = Style::default().fg(pal.dim);
    let muted = Style::default().fg(pal.muted);
    let usage = crate::format_token_usage(m.token_totals());
    let cost = format!("  │  cost {cost_txt}");
    let mut line = Line::from(vec![
        Span::styled(" ctx ▕", dim),
        Span::styled(bar, Style::default().fg(bar_color)),
        Span::styled("▏ ", dim),
        Span::styled(
            format!(
                "{} / {} ({:.1}%)",
                fmt_commas(used),
                fmt_commas(window),
                ratio * 100.0
            ),
            muted,
        ),
        Span::styled("  │  ", dim),
    ]);
    // Prioritize session totals over the graph when the terminal is narrow.
    let remaining = width.saturating_sub(usage.chars().count());
    if line.width() + cost.chars().count() > remaining {
        line = Line::styled(
            format!(" ctx {:.0}%  │  ", ratio * 100.0),
            Style::default().fg(bar_color),
        );
        if line.width() > remaining {
            line = Line::default();
        }
    }
    line.push_span(Span::styled(usage, muted));
    if line.width() + cost.chars().count() <= width {
        line.push_span(Span::styled(cost, Style::default().fg(pal.heading_fg)));
    }
    let activity = format!(
        "  │  turns {} · bash {} · ctx-edits {}",
        m.turn, m.commands_run, m.transcript_edits
    );
    if line.width() + activity.chars().count() <= width {
        line.push_span(Span::styled(activity, dim));
    }
    line
}

fn draw_composer(f: &mut Frame, area: Rect, app: &TuiApp, pal: &ThemePalette) {
    let vim_badge = if app.vim_enabled {
        if app.vim_normal {
            " [NORMAL] "
        } else {
            " [INSERT] "
        }
    } else {
        ""
    };

    let title_str = if app.busy {
        format!("{vim_badge} Running (Esc / Ctrl+C to interrupt) ")
    } else {
        format!("{vim_badge} Message (/help, @file, Esc Esc rewind, !shell, Ctrl+D quit) ")
    };

    let border_color = if app.busy {
        pal.dim
    } else if app.vim_enabled && app.vim_normal {
        pal.cyan
    } else {
        pal.accent
    };

    let block = Block::default()
        .title(title_str)
        .borders(Borders::ALL)
        .border_style(Style::default().fg(border_color))
        .style(Style::default().bg(pal.bg));
    let inner = block.inner(area);
    f.render_widget(block, area);

    let p = Paragraph::new(app.input.as_str()).style(Style::default().fg(pal.fg_bold).bg(pal.bg));
    f.render_widget(p, inner);

    if app.modal.is_none() {
        let prefix: String = app.input.chars().take(app.cursor_chars).collect();
        let col_offset = unicode_width::UnicodeWidthStr::width(prefix.as_str()) as u16;
        let cx = (inner.x + col_offset).min(inner.x + inner.width.saturating_sub(1));
        f.set_cursor_position((cx, inner.y));
    }
}

fn draw_at_popup(
    f: &mut Frame,
    screen: Rect,
    composer_area: Rect,
    app: &TuiApp,
    pal: &ThemePalette,
) {
    let visible = app.at_popup_matches.len().min(8);
    let height = (visible as u16) + 2;
    if composer_area.y < height + 1 {
        return;
    }
    let width = screen.width.saturating_sub(4).clamp(24, 76);
    let popup_rect = Rect {
        x: composer_area.x + 1,
        y: composer_area.y.saturating_sub(height),
        width,
        height,
    };

    f.render_widget(Clear, popup_rect);
    let block = Block::default()
        .title(" @path File Autocomplete (Tab/Enter complete · ↑/↓ select · Esc close) ")
        .borders(Borders::ALL)
        .border_style(Style::default().fg(pal.modal_border))
        .style(Style::default().bg(pal.modal_bg));
    let inner = block.inner(popup_rect);
    f.render_widget(block, popup_rect);

    let start = if app.at_popup_selected >= visible {
        app.at_popup_selected + 1 - visible
    } else {
        0
    };

    let mut lines = Vec::with_capacity(visible);
    for (idx, item) in app
        .at_popup_matches
        .iter()
        .enumerate()
        .skip(start)
        .take(visible)
    {
        let is_sel = idx == app.at_popup_selected;
        let prefix = if is_sel { " ▸ @" } else { "   @" };
        let style = if is_sel {
            Style::default()
                .fg(pal.selected_fg)
                .bg(pal.selected_bg)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(pal.fg).bg(pal.modal_bg)
        };
        lines.push(Line::from(Span::styled(format!("{prefix}{item}"), style)));
    }
    f.render_widget(Paragraph::new(lines), inner);
}

fn centered_rect(area: Rect, width_pct: u16, height_pct: u16) -> Rect {
    let w = ((area.width as u32 * width_pct as u32) / 100)
        .clamp(36, area.width.saturating_sub(2) as u32) as u16;
    let h = ((area.height as u32 * height_pct as u32) / 100)
        .clamp(12, area.height.saturating_sub(2) as u32) as u16;
    let x = area.x + (area.width.saturating_sub(w)) / 2;
    let y = area.y + (area.height.saturating_sub(h)) / 2;
    Rect {
        x,
        y,
        width: w,
        height: h,
    }
}

fn format_ts_short(ts: f64) -> String {
    let secs = ts as i64;
    if secs > 0 {
        if let Some(dt) = Local.timestamp_opt(secs, 0).single() {
            return dt.format("%m-%d %H:%M").to_string();
        }
    }
    "--:--".into()
}

fn draw_rewind_modal(f: &mut Frame, screen: Rect, st: &RewindModalState, pal: &ThemePalette) {
    let rect = centered_rect(screen, 84, 78);
    f.render_widget(Clear, rect);

    let block = Block::default()
        .title(" Rewind Session (↑/↓ select message · Tab/←/→ mode · Enter rewind · Esc cancel) ")
        .borders(Borders::ALL)
        .border_style(Style::default().fg(pal.modal_border))
        .style(Style::default().bg(pal.modal_bg));
    let inner = block.inner(rect);
    f.render_widget(block, rect);

    let sections = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(2), // Mode selector tabs
            Constraint::Min(4),    // User messages list
            Constraint::Length(7), // Affected files preview
        ])
        .split(inner);

    // 1. Mode tabs
    let mut mode_spans = vec![Span::styled(" Mode: ", Style::default().fg(pal.dim))];
    for m in RewindMode::all() {
        let active = m == st.mode;
        let label = format!(" {} ", m.label());
        let style = if active {
            Style::default()
                .fg(pal.accent_fg)
                .bg(pal.accent)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(pal.muted).bg(pal.modal_bg)
        };
        mode_spans.push(Span::styled(label, style));
        mode_spans.push(Span::raw("  "));
    }
    f.render_widget(Paragraph::new(Line::from(mode_spans)), sections[0]);

    // 2. Prior user messages list
    let list_h = sections[1].height.max(1) as usize;
    let start = if st.selected_idx >= list_h {
        st.selected_idx + 1 - list_h
    } else {
        0
    };
    let mut msg_lines = Vec::new();
    for (idx, m) in st.messages.iter().enumerate().skip(start).take(list_h) {
        let is_sel = idx == st.selected_idx;
        let first_line = m
            .text
            .lines()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("(empty message)");
        let snippet: String = first_line.chars().take(68).collect();
        let prefix = if is_sel { " ▸ " } else { "   " };
        let style = if is_sel {
            Style::default()
                .fg(pal.selected_fg)
                .bg(pal.selected_bg)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(pal.fg)
        };
        msg_lines.push(Line::from(Span::styled(
            format!(
                "{prefix}#{:<2} [{}] {}",
                idx + 1,
                format_ts_short(m.time),
                snippet
            ),
            style,
        )));
    }
    f.render_widget(Paragraph::new(msg_lines), sections[1]);

    // 3. File preview pane
    let mut prev_lines = Vec::new();
    if st.awaiting_force_confirm {
        prev_lines.push(Line::from(Span::styled(
            " ⚠ Overlapping user edits detected! Press Enter again to force overwrite (restorable via `/undo put-back`), or Esc.",
            Style::default().fg(pal.err).add_modifier(Modifier::BOLD),
        )));
    }
    if !st.mode.includes_code() {
        prev_lines.push(Line::from(Span::styled(
            " Files preview: Conversation Only selected — working tree files will not be modified.",
            Style::default().fg(pal.dim),
        )));
    } else {
        match &st.preview {
            Ok(files) if files.is_empty() => {
                prev_lines.push(Line::from(Span::styled(
                    " Affected files: none (working tree matches checkpoint).",
                    Style::default().fg(pal.dim),
                )));
            }
            Ok(files) => {
                prev_lines.push(Line::from(Span::styled(
                    format!(" Affected files ({}):", files.len()),
                    Style::default()
                        .fg(pal.heading_fg)
                        .add_modifier(Modifier::BOLD),
                )));
                for fp in files.iter().take(5) {
                    let tag = if fp.conflict {
                        " [CONFLICT]"
                    } else if fp.kept {
                        " [3-way kept your edits]"
                    } else {
                        ""
                    };
                    let color = if fp.conflict {
                        pal.err
                    } else if fp.kept {
                        pal.cyan
                    } else {
                        pal.muted
                    };
                    prev_lines.push(Line::from(Span::styled(
                        format!(
                            "   {} {} (+{}/-{ }){tag}",
                            fp.status, fp.path, fp.added, fp.deleted
                        ),
                        Style::default().fg(color),
                    )));
                }
                if files.len() > 5 {
                    prev_lines.push(Line::from(Span::styled(
                        format!("   … and {} more file(s)", files.len() - 5),
                        Style::default().fg(pal.dim),
                    )));
                }
            }
            Err(reason) => {
                prev_lines.push(Line::from(Span::styled(
                    format!(" File preview unavailable: {reason}"),
                    Style::default().fg(pal.dim),
                )));
            }
        }
    }
    f.render_widget(Paragraph::new(prev_lines), sections[2]);
}

fn draw_resume_modal(
    f: &mut Frame,
    screen: Rect,
    st: &ResumeModalState,
    active_session_id: &str,
    pal: &ThemePalette,
) {
    let rect = centered_rect(screen, 84, 74);
    f.render_widget(Clear, rect);

    let scope_label = if st.all_folders {
        "All Folders"
    } else {
        "Current Folder"
    };
    let title = format!(
        " Resume Session [{scope_label}] (↑/↓ select · Enter open · Ctrl+A toggle all folders · Ctrl+D trash · Esc close) "
    );

    let block = Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_style(Style::default().fg(pal.modal_border))
        .style(Style::default().bg(pal.modal_bg));
    let inner = block.inner(rect);
    f.render_widget(block, rect);

    if st.sessions.is_empty() {
        let msg = if st.all_folders {
            " No saved sessions found."
        } else {
            " No saved sessions in this folder. Press Ctrl+A to view all folders."
        };
        f.render_widget(
            Paragraph::new(msg).style(Style::default().fg(pal.dim)),
            inner,
        );
        return;
    }

    let view_h = inner.height.max(1) as usize;
    let start = if st.selected_idx >= view_h {
        st.selected_idx + 1 - view_h
    } else {
        0
    };

    let mut lines = Vec::with_capacity(view_h);
    for (idx, s) in st.sessions.iter().enumerate().skip(start).take(view_h) {
        let is_sel = idx == st.selected_idx;
        let is_cur = s.id == active_session_id;
        let title_txt = if s.record.title.trim().is_empty() {
            "(untitled)"
        } else {
            s.record.title.trim()
        };
        let cur_badge = if is_cur { " [active]" } else { "" };
        let folder_suffix = if st.all_folders {
            let wd = s.record.cwd.as_deref().unwrap_or(&s.config.workdir);
            format!(" · {wd}")
        } else {
            String::new()
        };
        let prefix = if is_sel { " ▸ " } else { "   " };
        let style = if is_sel {
            Style::default()
                .fg(pal.selected_fg)
                .bg(pal.selected_bg)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(pal.fg)
        };
        let row_str = format!(
            "{prefix}{:<22} {:<11} {:>3}t {:<18} {}{}{}",
            s.id,
            format_ts_short(s.updated_ts()),
            s.meta.turn,
            s.config.model,
            title_txt,
            cur_badge,
            folder_suffix
        );
        lines.push(Line::from(Span::styled(row_str, style)));
    }

    f.render_widget(Paragraph::new(lines), inner);
}

fn char_to_byte_idx(s: &str, char_pos: usize) -> usize {
    s.char_indices()
        .nth(char_pos)
        .map(|(i, _)| i)
        .unwrap_or(s.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::test_env_lock;

    fn session(root: &Path) -> SessionHandle {
        std::env::set_var("FREEHAND_HOME", root.join("home"));
        let project = root.join("project");
        fs::create_dir_all(&project).unwrap();
        SessionHandle::create(CreateSessionOpts {
            cwd: Some(project),
            interactive: true,
            ..Default::default()
        })
        .unwrap()
    }

    #[tokio::test]
    async fn startup_picker_forks_the_selected_session_without_modifying_the_source() {
        let _guard = test_env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        let first = session(tmp.path());
        let second = session(tmp.path());
        let mut app = TuiApp::new(first.clone());
        app.open_resume_modal(Some(ResumeOptions {
            fork: true,
            model: Some("selected-model".into()),
            effort: Some("low".into()),
        }));
        let Some(ActiveModal::Resume(picker)) = app.modal.as_mut() else {
            panic!()
        };
        picker.selected_idx = picker
            .sessions
            .iter()
            .position(|s| s.id == second.id)
            .unwrap();
        handle_modal_key(&mut app, KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_ne!(app.session.id, first.id);
        assert_ne!(app.session.id, second.id);
        assert_eq!(app.session.config.model, "selected-model");
        assert_eq!(app.session.config.reasoning_effort, "low");
        for original in [first, second] {
            assert_eq!(
                SessionHandle::load_dir(&original.dir).unwrap().config.model,
                original.config.model
            );
        }
    }

    #[tokio::test]
    async fn busy_enter_retains_draft_and_cannot_fork_or_share_a_shell() {
        let _guard = test_env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        let mut app = TuiApp::new(session(tmp.path()));
        app.busy = true;
        let (events, _) = mpsc::unbounded_channel();
        let (done, _) = mpsc::unbounded_channel();
        for message in ["следующий вопрос", "/fork", "/model other", "!echo busy"] {
            app.input = message.into();
            let enter = Event::Key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
            handle_crossterm_event(&mut app, enter, &events, &done).await;
            assert_eq!(app.input, message);
        }
        assert!(app.history.is_empty());
        assert_eq!(list_all_sessions().len(), 1);
    }

    #[tokio::test]
    async fn local_shell_stays_private_and_a_cancelled_command_is_not_shared() {
        let _guard = test_env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        let session = session(tmp.path());
        let transcript = session.dir.join("transcript.json");
        let original = fs::read(&transcript).unwrap();
        let result = run_inline_shell(
            &session,
            "echo private".into(),
            false,
            CancellationToken::new(),
        )
        .await
        .unwrap();
        assert!(matches!(result, ChatEntry::Tool { output, .. } if output == "private"));
        let cancel = CancellationToken::new();
        let job = run_inline_shell(&session, "sleep 15".into(), true, cancel.clone());
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            cancel.cancel();
        });
        let result = tokio::time::timeout(Duration::from_secs(3), job)
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(result, ChatEntry::Notice(_)));
        assert_eq!(fs::read(transcript).unwrap(), original);
        assert!(session.read_journal_history().is_empty());
    }

    #[test]
    fn git_autocomplete_preserves_utf8_and_respects_an_empty_ignored_tree() {
        let tmp = tempfile::tempdir().unwrap();
        let project = tmp.path();
        let status = StdCommand::new("git")
            .args(["init", "-q"])
            .current_dir(project)
            .status()
            .unwrap();
        assert!(status.success());
        fs::write(project.join(".git/info/exclude"), "*.txt\n").unwrap();
        fs::write(project.join("ignored.txt"), "").unwrap();
        assert!(collect_project_files(project).is_empty());
        fs::write(project.join("проекты с пробелами.md"), "").unwrap();
        assert_eq!(collect_project_files(project), ["проекты с пробелами.md"]);
    }

    #[test]
    fn meter_keeps_session_totals_separate_from_context_on_narrow_terminals() {
        let mut meta = SessionMeta::new("session");
        meta.input_tokens = 123_456;
        meta.cached_tokens = 40_000;
        meta.output_tokens = 789;
        meta.last_context_tokens = 20_000;
        let pal = ThemeMode::Dark.palette();
        for width in [80, 180] {
            let line = meter_line(&meta, 100_000, false, &pal, width);
            assert!(line.width() <= width);
            let text = line.to_string();
            assert!(text.contains("in 123,456 · out 789 · cached 40,000 · 124,245 tokens"));
            assert!(text.contains(if width == 80 {
                "ctx 20%"
            } else {
                "20,000 / 100,000"
            }));
        }
    }
}
