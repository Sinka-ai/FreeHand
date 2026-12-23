use anyhow::Result;
use freehand_core::agent::{Agent, AgentEvent, UserTurnInput};
use freehand_core::session::SessionHandle;
use serde_json::json;
use std::io::{self, Write};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

pub async fn run_headless(
    session: SessionHandle,
    task_text: String,
    json_mode: bool,
) -> Result<i32> {
    let sid = session.id.clone();
    let model = session.config.model.clone();
    let provider = session.config.provider.clone();
    let workdir = session.config.workdir.clone();

    if json_mode {
        println!(
            "{}",
            serde_json::to_string(&json!({
                "schema": 1,
                "type": "session",
                "session_id": sid,
                "provider": provider,
                "model": model,
                "workdir": workdir,
            }))?
        );
    }

    let mut agent = Agent::new(session)?;
    let cancel = CancellationToken::new();
    let cancel_ctrlc = cancel.clone();
    tokio::spawn(async move {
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
                    AgentEvent::TextDelta(delta) => {
                        Some(json!({ "type": "text", "delta": delta }))
                    }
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
                    AgentEvent::TurnEnd {
                        status,
                        summary,
                        elapsed_s,
                    } => Some(json!({
                        "type": "result",
                        "status": status,
                        "summary": summary,
                        "elapsed_s": elapsed_s,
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
                    AgentEvent::Retry {
                        attempt,
                        wait_s,
                        reason,
                        ..
                    } => {
                        eprintln!(
                            "\x1b[33m[retry #{attempt} in {wait_s:.1}s] {reason}\x1b[0m"
                        );
                    }
                    _ => {}
                }
            }
        }
    });

    let res = agent
        .run_turn(
            Some(UserTurnInput {
                text: task_text,
                image_data_urls: Vec::new(),
            }),
            Some(ev_tx),
            cancel,
        )
        .await?;

    let _ = printer.await;

    if !json_mode {
        if !res.final_reply.is_empty() {
            println!("{}", res.final_reply);
            let _ = io::stdout().flush();
        }
    }

    if res.status == "error" {
        Ok(1)
    } else {
        Ok(0)
    }
}
