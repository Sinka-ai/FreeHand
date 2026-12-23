use anyhow::Result;
use freehand_core::agent::{Agent, AgentEvent, TurnResult, UserTurnInput};
use freehand_core::config::UserConfig;
use freehand_core::session::SessionHandle;
use serde_json::json;
use std::io::{self, Write};
use std::path::PathBuf;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::usercommands::expand_user_slash_command;

const HEADLESS_RESERVED_COMMANDS: &[&str] = &[
    "quit", "exit", "q", "help", "h", "undo", "diff", "model", "effort", "new", "clear", "fork",
    "branch", "rename", "thinking", "context", "status", "resume", "vim", "compact", "export",
    "copy", "mcp", "skills", "usage", "theme",
];

fn exit_code(status: &str) -> i32 {
    match status {
        "replied" | "done" => 0,
        "interrupted" => 130,
        _ => 1,
    }
}

fn final_output(
    res: &TurnResult,
    mut stdout: impl Write,
    mut stderr: impl Write,
) -> io::Result<i32> {
    let code = exit_code(&res.status);
    if code == 0 {
        if !res.final_reply.is_empty() {
            writeln!(stdout, "{}", res.final_reply)?;
            stdout.flush()?;
        }
    } else if res.final_reply.is_empty() {
        writeln!(stderr, "Turn ended: {}", res.status)?;
    } else {
        writeln!(stderr, "{}", res.final_reply)?;
    }
    Ok(code)
}

fn report_error(error: anyhow::Error, json_mode: bool) -> i32 {
    if json_mode {
        println!(
            "{}",
            json!({ "type": "result", "status": "error", "summary": error.to_string() })
        );
    } else {
        eprintln!("{error}");
    }
    1
}

pub async fn run_headless(
    session: SessionHandle,
    task_text: String,
    json_mode: bool,
    resumed: bool,
) -> Result<i32> {
    let sid = session.id.clone();
    let model = session.config.model.clone();
    let provider = session.config.provider.clone();
    let workdir = session.config.workdir.clone();

    let workdir_path = PathBuf::from(&workdir);
    let trusted = UserConfig::load().project_instructions_enabled(&session.config);
    let expanded_task = expand_user_slash_command(
        &workdir_path,
        trusted,
        &task_text,
        HEADLESS_RESERVED_COMMANDS,
    )
    .unwrap_or(task_text);

    if json_mode {
        println!(
            "{}",
            serde_json::to_string(&json!({
                "schema": 1,
                "type": "session",
                "session_id": sid,
                "id": sid,
                "path": session.dir,
                "version": freehand_core::VERSION,
                "resumed": resumed,
                "provider": provider,
                "model": model,
                "workdir": workdir,
            }))?
        );
    }

    let mut agent = match Agent::new(session) {
        Ok(agent) => agent,
        Err(error) => return Ok(report_error(error, json_mode)),
    };
    let cancel = CancellationToken::new();
    let cancel_ctrlc = cancel.clone();
    let interrupt = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            cancel_ctrlc.cancel();
        }
    });

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentEvent>();
    let printer = tokio::spawn(async move {
        while let Some(ev) = ev_rx.recv().await {
            if json_mode {
                let line_val = match ev {
                    AgentEvent::ModelCall { turn } => {
                        Some(json!({ "type": "model_call", "turn": turn }))
                    }
                    AgentEvent::ReasoningDelta(delta) => {
                        Some(json!({ "type": "reasoning", "delta": delta }))
                    }
                    AgentEvent::TextDelta(delta) => Some(json!({ "type": "text", "delta": delta })),
                    AgentEvent::ToolStart {
                        call_id,
                        name,
                        args,
                    } => Some(json!({
                        "type": "tool_start",
                        "call_id": call_id,
                        "name": name,
                        "args": args,
                    })),
                    AgentEvent::ToolEnd {
                        call_id,
                        name,
                        output,
                        ok,
                        status,
                    } => Some(json!({
                        "type": "tool_end",
                        "call_id": call_id,
                        "name": name,
                        "ok": ok,
                        "status": status,
                        "output": output,
                    })),
                    AgentEvent::ContextEdit {
                        note,
                        tokens_before,
                        tokens_after,
                        by_user,
                    } => Some(json!({
                        "type": "context_edit",
                        "you": by_user,
                        "note": note,
                        "tokens_before": tokens_before,
                        "tokens_after": tokens_after,
                    })),
                    AgentEvent::CompactionStart => Some(json!({
                        "type": "compaction_start",
                    })),
                    AgentEvent::Compaction { note } => Some(json!({
                        "type": "compaction",
                        "note": note,
                    })),
                    AgentEvent::TransportFallback { message, detail } => Some(json!({
                        "type": "transport_fallback",
                        "message": message,
                        "detail": detail,
                    })),
                    AgentEvent::Retry {
                        reason,
                        status,
                        wait_s,
                        attempt,
                    } => Some(json!({
                        "type": "retry",
                        "reason": reason,
                        "status": status,
                        "wait_s": wait_s,
                        "attempt": attempt,
                    })),
                    _ => None,
                };
                if let Some(v) = line_val {
                    if let Ok(s) = serde_json::to_string(&v) {
                        println!("{s}");
                    }
                }
            } else {
                match ev {
                    AgentEvent::ModelCall { turn } => {
                        eprintln!("\x1b[2m[turn {turn}] calling model…\x1b[0m");
                    }
                    AgentEvent::ToolStart { args, .. } => {
                        let cmd = args
                            .get("command")
                            .and_then(|c| c.as_str())
                            .unwrap_or("<bash>");
                        let first = cmd.lines().next().unwrap_or(cmd);
                        eprintln!("\x1b[36m$ {first}\x1b[0m");
                    }
                    AgentEvent::ToolEnd { ok, status, .. } => {
                        let color = if ok { "\x1b[32m" } else { "\x1b[31m" };
                        eprintln!("{color}  ↳ {status}\x1b[0m");
                    }
                    AgentEvent::ContextEdit { note, .. } => {
                        eprintln!("\x1b[33m⚡ {note}\x1b[0m");
                    }
                    AgentEvent::CompactionStart => {
                        eprintln!("\x1b[33m⏳ compacting context…\x1b[0m");
                    }
                    AgentEvent::Compaction { note } => {
                        eprintln!("\x1b[33m✂ {note}\x1b[0m");
                    }
                    AgentEvent::TransportFallback { message, detail } => {
                        eprintln!("\x1b[33m[fallback] {message} ({detail})\x1b[0m");
                    }
                    AgentEvent::Retry {
                        attempt,
                        wait_s,
                        reason,
                        ..
                    } => {
                        eprintln!("\x1b[33m[retry #{attempt} in {wait_s:.1}s] {reason}\x1b[0m");
                    }
                    _ => {}
                }
            }
        }
    });

    let res = agent
        .run_turn(
            Some(UserTurnInput {
                text: expanded_task,
                image_data_urls: Vec::new(),
            }),
            Some(ev_tx),
            cancel,
        )
        .await;
    interrupt.abort();
    printer.await?;
    let res = match res {
        Ok(res) => res,
        Err(error) => return Ok(report_error(error, json_mode)),
    };
    if !json_mode {
        let usage = agent.session.meta.token_totals();
        if usage.total() > 0 {
            eprintln!("Session: {}", crate::format_token_usage(usage));
        }
        return Ok(final_output(&res, io::stdout(), io::stderr())?);
    }
    let meta = &agent.session.meta;
    println!(
        "{}",
        json!({
            "type": "result",
            "status": res.status,
            "summary": res.final_reply,
            "elapsed_s": res.elapsed_s,
            "session": agent.session.dir,
            "model": model,
            "usage": {
                "model_calls": meta.turn,
                "tool_calls": meta.commands_run,
                "input_tokens": meta.input_tokens,
                "cached_tokens": meta.cached_tokens,
                "output_tokens": meta.output_tokens,
                "cost_usd": meta.cost_usd,
            },
        })
    );
    Ok(exit_code(&res.status))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_and_interruptions_cannot_be_mistaken_for_answers() {
        for (status, code) in [
            ("interrupted", 130),
            ("stopped_max_turns", 1),
            ("error", 1),
            ("replied", 0),
        ] {
            let result = TurnResult {
                status: status.into(),
                final_reply: status.into(),
                elapsed_s: 0.1,
                turns_used: 1,
            };
            let mut out = Vec::new();
            let mut err = Vec::new();
            assert_eq!(final_output(&result, &mut out, &mut err).unwrap(), code);
            assert_eq!(out.is_empty(), code != 0);
            assert_eq!(err.is_empty(), code == 0);
        }
    }
}
