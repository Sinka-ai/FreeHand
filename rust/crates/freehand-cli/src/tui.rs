use anyhow::Result;
use crossterm::event::{
    DisableMouseCapture, EnableMouseCapture, Event, EventStream, KeyCode, KeyEventKind,
    KeyModifiers, MouseEventKind,
};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use freehand_core::agent::{fmt_commas, Agent, AgentEvent, UserTurnInput};
use freehand_core::auth::list_credential_statuses;
use freehand_core::config::lookup_model_metadata;
use freehand_core::session::{CreateSessionOpts, SessionHandle};
use freehand_core::snapshots::SnapshotManager;
use freehand_core::transcript::TranscriptManager;
use freehand_core::VERSION;
use futures_util::StreamExt;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use ratatui::{Frame, Terminal};
use std::io;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::process::Command;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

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

enum WorkerDone {
    Finished {
        session: SessionHandle,
        status: String,
        error: Option<String>,
    },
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
    cancel: Option<CancellationToken>,
    slam_until: Option<Instant>,
    should_quit: bool,
}

const SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const EIGHTHS: &[char] = &[' ', '▏', '▎', '▍', '▌', '▋', '▊', '▉', '█'];

impl TuiApp {
    fn new(session: SessionHandle) -> Self {
        let mut entries = vec![ChatEntry::Notice(format!(
            "Freehand v{VERSION} (Rust · ratatui) — one bash tool, ~200-word prompt, model-owned transcript.json. Type /help for commands."
        ))];

        // Hydrate previous conversation history if resuming a session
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
                "context_edit" => {
                    let note = ev
                        .get("note")
                        .and_then(|s| s.as_str())
                        .unwrap_or("Context edited")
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
            thinking_mode: ThinkingMode::Titles,
            cancel: None,
            slam_until: None,
            should_quit: false,
        }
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
            AgentEvent::Changes { files, .. } => {
                if !files.is_empty() {
                    let summary: Vec<String> = files
                        .iter()
                        .take(6)
                        .map(|f| format!("{} {}", f.status, f.path))
                        .collect();
                    self.entries.push(ChatEntry::Notice(format!(
                        "Changed {} file(s): {} (/undo to revert)",
                        files.len(),
                        summary.join(", ")
                    )));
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
            AgentEvent::TurnEnd { status, summary, .. } => {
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

pub async fn run_interactive_tui(
    session: SessionHandle,
    initial_message: Option<String>,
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

    let res = run_event_loop(&mut terminal, session, initial_message).await;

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
) -> Result<()> {
    let mut app = TuiApp::new(session);
    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentEvent>();
    let (done_tx, mut done_rx) = mpsc::unbounded_channel::<WorkerDone>();

    if let Some(first_msg) = initial_message.filter(|s| !s.trim().is_empty()) {
        start_agent_turn(&mut app, first_msg, ev_tx.clone(), done_tx.clone());
    }

    let mut term_events = EventStream::new();
    let mut frame_tick = tokio::time::interval(Duration::from_millis(33)); // ~30-60fps

    loop {
        terminal.draw(|f| draw_ui(f, &app))?;

        if app.should_quit {
            if let Some(c) = &app.cancel {
                c.cancel();
            }
            break;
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
            Some(WorkerDone::Finished { session: updated, status, error }) = done_rx.recv() => {
                app.session = updated;
                app.busy = false;
                app.cancel = None;
                app.activity = format!("Ready ({status})");
                if let Some(err_msg) = error {
                    app.entries.push(ChatEntry::Error(err_msg));
                }
            }
            Some(Ok(ct_ev)) = term_events.next() => {
                handle_crossterm_event(&mut app, ct_ev, &ev_tx, &done_tx).await;
            }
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
                        return;
                    }
                    KeyCode::Char('l') => {
                        app.scroll_from_bottom = 0;
                        return;
                    }
                    _ => {}
                }
            }

            match key.code {
                KeyCode::Esc => {
                    if app.busy {
                        if let Some(c) = &app.cancel {
                            c.cancel();
                            app.activity = "Stopping…".into();
                        }
                    } else {
                        app.scroll_from_bottom = 0;
                    }
                }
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
                    }
                }
                KeyCode::Left => {
                    app.cursor_chars = app.cursor_chars.saturating_sub(1);
                }
                KeyCode::Right => {
                    let max_c = app.input.chars().count();
                    if app.cursor_chars < max_c {
                        app.cursor_chars += 1;
                    }
                }
                KeyCode::Home => {
                    app.cursor_chars = 0;
                }
                KeyCode::End => {
                    app.cursor_chars = app.input.chars().count();
                    app.scroll_from_bottom = 0;
                }
                KeyCode::Backspace => {
                    if app.cursor_chars > 0 {
                        let byte_idx = char_to_byte_idx(&app.input, app.cursor_chars - 1);
                        app.input.remove(byte_idx);
                        app.cursor_chars -= 1;
                    }
                }
                KeyCode::Delete => {
                    let max_c = app.input.chars().count();
                    if app.cursor_chars < max_c {
                        let byte_idx = char_to_byte_idx(&app.input, app.cursor_chars);
                        app.input.remove(byte_idx);
                    }
                }
                KeyCode::Enter => {
                    let submitted = app.input.trim().to_string();
                    app.input.clear();
                    app.cursor_chars = 0;
                    app.history_pos = None;
                    if submitted.is_empty() {
                        return;
                    }
                    app.history.push(submitted.clone());
                    app.scroll_from_bottom = 0;

                    if submitted.starts_with('/') {
                        handle_slash_command(app, &submitted);
                    } else if let Some(priv_cmd) = submitted.strip_prefix("!!") {
                        run_inline_shell(app, priv_cmd.trim(), false).await;
                    } else if let Some(shared_cmd) = submitted.strip_prefix('!') {
                        run_inline_shell(app, shared_cmd.trim(), true).await;
                    } else if app.busy {
                        app.entries.push(ChatEntry::Notice(
                            "Agent is currently busy — press Esc or Ctrl+C to interrupt first."
                                .into(),
                        ));
                    } else {
                        start_agent_turn(app, submitted, ev_tx.clone(), done_tx.clone());
                    }
                }
                KeyCode::Char(ch) => {
                    let byte_idx = char_to_byte_idx(&app.input, app.cursor_chars);
                    app.input.insert(byte_idx, ch);
                    app.cursor_chars += 1;
                }
                _ => {}
            }
        }
        _ => {}
    }
}

async fn run_inline_shell(app: &mut TuiApp, cmd_str: &str, share_with_model: bool) {
    if cmd_str.is_empty() {
        return;
    }
    let workdir = PathBuf::from(&app.session.config.workdir);
    let out = Command::new("bash")
        .arg("-lc")
        .arg(cmd_str)
        .current_dir(&workdir)
        .stdin(Stdio::null())
        .output()
        .await;

    match out {
        Ok(o) => {
            let mut text = String::from_utf8_lossy(&o.stdout).to_string();
            let err = String::from_utf8_lossy(&o.stderr);
            if !err.is_empty() {
                if !text.is_empty() && !text.ends_with('\n') {
                    text.push('\n');
                }
                text.push_str(&err);
            }
            let rc = o.status.code().unwrap_or(-1);
            if share_with_model {
                if let Ok(mut tm) = TranscriptManager::load_or_init(&app.session.dir) {
                    let note = format!("[user ran `$ {cmd_str}` (exit {rc})]\n{text}");
                    tm.push_harness_note(&app.session.config.provider, &note);
                    let _ = tm.save(true);
                }
            }
            let label = if share_with_model {
                format!("exit {rc} · shared in context")
            } else {
                format!("exit {rc} · local only")
            };
            app.entries.push(ChatEntry::Tool {
                command: cmd_str.to_string(),
                description: Some(if share_with_model {
                    "!shell (shared)".into()
                } else {
                    "!!shell (local)".into()
                }),
                output: text,
                status: Some((rc == 0, label)),
            });
        }
        Err(e) => {
            app.entries
                .push(ChatEntry::Error(format!("Failed running shell: {e}")));
        }
    }
}

fn handle_slash_command(app: &mut TuiApp, raw: &str) {
    let mut parts = raw.trim_start_matches('/').splitn(2, char::is_whitespace);
    let cmd = parts.next().unwrap_or("").to_lowercase();
    let arg = parts.next().map(|s| s.trim()).unwrap_or("");

    match cmd.as_str() {
        "quit" | "exit" | "q" => {
            app.should_quit = true;
        }
        "help" | "h" => {
            app.entries.push(ChatEntry::Notice(
                "Commands: /undo · /diff · /model <name> · /effort <low|medium|high|xhigh> · /new (/clear) · /fork · /rename <title> · /context · /thinking <full|titles|off> · /status · !cmd (share shell) · !!cmd (private shell) · /quit"
                    .into(),
            ));
        }
        "undo" => {
            if app.busy {
                app.entries
                    .push(ChatEntry::Error("Cannot /undo while a turn is running.".into()));
                return;
            }
            let snaps = SnapshotManager::new(
                &PathBuf::from(&app.session.config.workdir),
                &app.session.dir,
                &app.session.id,
            );
            match snaps.undo(arg == "force") {
                Ok(out) => {
                    let list: Vec<String> = out
                        .files
                        .iter()
                        .map(|f| format!("{} {}", f.status, f.path))
                        .collect();
                    app.entries.push(ChatEntry::Notice(format!(
                        "Undid turn '{}': {}",
                        out.label,
                        if list.is_empty() {
                            "no file modifications".into()
                        } else {
                            list.join(", ")
                        }
                    )));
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
                return;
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
                app.entries.push(ChatEntry::Notice(format!(
                    "Started new session {id}."
                )));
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
            }
        }
        "thinking" => {
            app.thinking_mode = match arg {
                "full" => ThinkingMode::Full,
                "off" => ThinkingMode::Off,
                _ => ThinkingMode::Titles,
            };
            app.entries.push(ChatEntry::Notice(format!(
                "Thinking display set to {:?}.",
                app.thinking_mode
            )));
        }
        "context" => {
            if let Ok(tm) = TranscriptManager::load_or_init(&app.session.dir) {
                let items = tm.summarize_context();
                let est = tm.estimated_tokens();
                app.entries.push(ChatEntry::Notice(format!(
                    "transcript.json: {} items (~{} tokens) at {}",
                    items.len(),
                    fmt_commas(est),
                    TranscriptManager::transcript_path(&app.session.dir).display()
                )));
            }
        }
        "status" => {
            let creds: Vec<String> = list_credential_statuses()
                .into_iter()
                .filter(|c| c.present)
                .map(|c| format!("{} ({})", c.name, c.source))
                .collect();
            app.entries.push(ChatEntry::Notice(format!(
                "Session {} | provider={} model={} effort={} | workdir={} | active credentials: {}",
                app.session.id,
                app.session.config.provider,
                app.session.config.model,
                app.session.config.reasoning_effort,
                app.session.config.workdir,
                if creds.is_empty() {
                    "none".into()
                } else {
                    creds.join(", ")
                }
            )));
        }
        _ => {
            app.entries.push(ChatEntry::Error(format!(
                "Unknown command '/{cmd}'. Type /help for available commands."
            )));
        }
    }
}

fn draw_ui(f: &mut Frame, app: &TuiApp) {
    let area = f.area();
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1), // Header bar
            Constraint::Min(5),    // Conversation stream
            Constraint::Length(1), // 1/8th-block context & cost meter bar
            Constraint::Length(3), // Input composer
        ])
        .split(area);

    draw_header(f, chunks[0], app);
    draw_timeline(f, chunks[1], app);
    draw_meter(f, chunks[2], app);
    draw_composer(f, chunks[3], app);
}

fn draw_header(f: &mut Frame, area: Rect, app: &TuiApp) {
    let spin = if app.busy {
        format!("{} ", SPINNER[app.spinner_idx])
    } else {
        "● ".to_string()
    };
    let status_color = if app.busy {
        Color::Yellow
    } else {
        Color::Green
    };
    let title_part = if app.session.record.title.is_empty() {
        &app.session.id
    } else {
        &app.session.record.title
    };

    let line = Line::from(vec![
        Span::styled(
            " FREEHAND ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::Rgb(255, 138, 42))
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" rs v{VERSION} "),
            Style::default().fg(Color::DarkGray),
        ),
        Span::styled(
            format!("{} ({}) ", app.session.config.model, app.session.config.reasoning_effort),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled("│ ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            format!("{title_part} "),
            Style::default().fg(Color::White),
        ),
        Span::styled("│ ", Style::default().fg(Color::DarkGray)),
        Span::styled(spin, Style::default().fg(status_color)),
        Span::styled(&app.activity, Style::default().fg(status_color)),
    ]);

    f.render_widget(
        Paragraph::new(line).style(Style::default().bg(Color::Rgb(18, 18, 22))),
        area,
    );
}

fn draw_timeline(f: &mut Frame, area: Rect, app: &TuiApp) {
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
                            Style::default()
                                .fg(Color::Cyan)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(
                            l.to_string(),
                            Style::default()
                                .fg(Color::White)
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
                        Span::styled("  💭 ", Style::default().fg(Color::DarkGray)),
                        Span::styled(
                            preview,
                            Style::default()
                                .fg(Color::DarkGray)
                                .add_modifier(Modifier::ITALIC),
                        ),
                    ]));
                }
                ThinkingMode::Full => {
                    for l in text.lines() {
                        lines.push(Line::from(vec![
                            Span::styled("  💭 ", Style::default().fg(Color::DarkGray)),
                            Span::styled(
                                l.to_string(),
                                Style::default()
                                    .fg(Color::DarkGray)
                                    .add_modifier(Modifier::ITALIC),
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
                            Style::default().fg(Color::DarkGray),
                        )));
                        continue;
                    }
                    let style = if in_code {
                        Style::default().fg(Color::Rgb(166, 226, 46))
                    } else if l.starts_with('#') {
                        Style::default()
                            .fg(Color::Rgb(255, 180, 84))
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(Color::Rgb(230, 230, 235))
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
                    Some((true, st)) => Span::styled(
                        format!(" ✓ {st}"),
                        Style::default().fg(Color::Green),
                    ),
                    Some((false, st)) => Span::styled(
                        format!(" ✗ {st}"),
                        Style::default().fg(Color::Red),
                    ),
                    None => Span::styled(" ⋯ running", Style::default().fg(Color::Yellow)),
                };
                lines.push(Line::from(vec![
                    Span::styled(
                        "  ┌─ bash ",
                        Style::default()
                            .fg(Color::Rgb(255, 138, 42))
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(title.to_string(), Style::default().fg(Color::Gray)),
                    badge,
                ]));
                for cl in command.lines().take(4) {
                    lines.push(Line::from(vec![
                        Span::styled("  │ $ ", Style::default().fg(Color::DarkGray)),
                        Span::styled(cl.to_string(), Style::default().fg(Color::Cyan)),
                    ]));
                }
                let out_lines: Vec<&str> = output.lines().collect();
                let start_idx = out_lines.len().saturating_sub(12);
                if start_idx > 0 {
                    lines.push(Line::from(Span::styled(
                        format!("  │   … ({start_idx} earlier lines)"),
                        Style::default().fg(Color::DarkGray),
                    )));
                }
                for ol in &out_lines[start_idx..] {
                    lines.push(Line::from(vec![
                        Span::styled("  │ ", Style::default().fg(Color::DarkGray)),
                        Span::styled((*ol).to_string(), Style::default().fg(Color::DarkGray)),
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
                    Span::styled(
                        "  ⚡ ",
                        Style::default().fg(Color::Rgb(255, 200, 50)),
                    ),
                    Span::styled(
                        format!("The model edited its own context: {note}{delta_str}"),
                        Style::default()
                            .fg(Color::Rgb(255, 200, 50))
                            .add_modifier(Modifier::BOLD),
                    ),
                ]));
            }
            ChatEntry::Notice(msg) => {
                lines.push(Line::from(vec![
                    Span::styled("  • ", Style::default().fg(Color::DarkGray)),
                    Span::styled(msg.clone(), Style::default().fg(Color::Gray)),
                ]));
            }
            ChatEntry::Error(err) => {
                lines.push(Line::from(vec![
                    Span::styled(
                        "  ✖ Error: ",
                        Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(err.clone(), Style::default().fg(Color::Red)),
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
        .wrap(Wrap { trim: false })
        .scroll((scroll_y, 0));
    f.render_widget(paragraph, area);
}

fn draw_meter(f: &mut Frame, area: Rect, app: &TuiApp) {
    let m = &app.session.meta;
    let window = app.session.config.context_window.unwrap_or(272_000).max(1);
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

    let bar_color = if app
        .slam_until
        .map(|t| Instant::now() < t)
        .unwrap_or(false)
    {
        Color::Rgb(255, 210, 60)
    } else if ratio < 0.5 {
        Color::Rgb(64, 210, 130)
    } else if ratio < 0.8 {
        Color::Rgb(255, 180, 60)
    } else {
        Color::Rgb(255, 90, 90)
    };

    let cost_txt = if m.cost_known {
        format!("${:.2}", m.cost_usd)
    } else {
        "n/a".into()
    };

    let line = Line::from(vec![
        Span::styled(" ctx ", Style::default().fg(Color::DarkGray)),
        Span::styled("▕", Style::default().fg(Color::DarkGray)),
        Span::styled(bar, Style::default().fg(bar_color)),
        Span::styled("▏ ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            format!(
                "{} / {} ({:.1}%)",
                fmt_commas(used),
                fmt_commas(window),
                ratio * 100.0
            ),
            Style::default().fg(Color::Gray),
        ),
        Span::styled("  │  cached ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            fmt_commas(m.cached_tokens),
            Style::default().fg(Color::Gray),
        ),
        Span::styled("  │  cost ", Style::default().fg(Color::DarkGray)),
        Span::styled(cost_txt, Style::default().fg(Color::Rgb(255, 180, 84))),
        Span::styled(
            format!(
                "  │  turns {} · bash {} · ctx-edits {}",
                m.turn, m.commands_run, m.transcript_edits
            ),
            Style::default().fg(Color::DarkGray),
        ),
    ]);

    f.render_widget(
        Paragraph::new(line).style(Style::default().bg(Color::Rgb(18, 18, 22))),
        area,
    );
}

fn draw_composer(f: &mut Frame, area: Rect, app: &TuiApp) {
    let title = if app.busy {
        " Running (Esc / Ctrl+C to interrupt) "
    } else {
        " Message (/help, /undo, !shell, Ctrl+D quit) "
    };
    let border_color = if app.busy {
        Color::DarkGray
    } else {
        Color::Rgb(255, 138, 42)
    };

    let block = Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_style(Style::default().fg(border_color));
    let inner = block.inner(area);
    f.render_widget(block, area);

    let p = Paragraph::new(app.input.as_str()).style(Style::default().fg(Color::White));
    f.render_widget(p, inner);

    // Compute visible cursor X column with unicode display width
    let prefix: String = app.input.chars().take(app.cursor_chars).collect();
    let col_offset = unicode_width::UnicodeWidthStr::width(prefix.as_str()) as u16;
    let cx = (inner.x + col_offset).min(inner.x + inner.width.saturating_sub(1));
    f.set_cursor_position((cx, inner.y));
}

fn char_to_byte_idx(s: &str, char_pos: usize) -> usize {
    s.char_indices()
        .nth(char_pos)
        .map(|(i, _)| i)
        .unwrap_or(s.len())
}
