use crate::auth::resolve_credential;
use crate::bash::{bash_tool_spec, execute_bash, parse_bash_args};
use crate::calltrace::CallTrace;
use crate::compaction::{
    archive_pre_compaction_items, build_compacted_transcript_items, build_summary_prompt,
    effective_compaction_threshold, estimate_compaction_tokens, is_context_overflow_error,
    prepare_compaction, resolve_compaction_settings, CompactionOutcome, COMPACTION_SYSTEM_PROMPT,
};
use crate::config::{lookup_pricing, UserConfig};
use crate::hooks::{run_post_bash_hooks, run_pre_bash_hooks, run_turn_end_hooks};
use crate::prompt::{build_context_block, render_runtime_prompt};
use crate::providers::{
    call_provider_with_options, ProviderError, StreamDelta, TokenUsage, ToolCallRequest,
};
use crate::session::{SessionHandle, TokenTotals};
use crate::snapshots::{ChangedFileInfo, SnapshotManager};
use crate::transcript::{TranscriptEditOutcome, TranscriptManager};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AgentEvent {
    User {
        text: String,
        images: usize,
        turn_index: usize,
    },
    ModelCall {
        turn: u64,
    },
    Usage(TokenTotals),
    TextDelta(String),
    ReasoningDelta(String),
    BlockEnd,
    ToolStart {
        call_id: String,
        name: String,
        args: Value,
    },
    ToolOutput {
        delta: String,
    },
    ToolEnd {
        call_id: String,
        name: String,
        output: String,
        ok: bool,
        status: String,
    },
    ContextEdit {
        note: String,
        tokens_before: Option<u64>,
        tokens_after: Option<u64>,
        by_user: bool,
    },
    CompactionStart,
    Compaction {
        note: String,
    },
    TransportFallback {
        message: String,
        detail: String,
    },
    Changes {
        files: Vec<ChangedFileInfo>,
        commit: Option<String>,
        to: Option<String>,
    },
    Retry {
        reason: String,
        status: Option<u16>,
        wait_s: f64,
        attempt: u32,
    },
    Title {
        title: String,
    },
    TurnEnd {
        status: String,
        summary: String,
        elapsed_s: f64,
    },
}

#[derive(Debug, Clone, Default)]
pub struct UserTurnInput {
    pub text: String,
    pub image_data_urls: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct TurnResult {
    pub status: String,
    pub final_reply: String,
    pub elapsed_s: f64,
    pub turns_used: u64,
}

pub struct Agent {
    pub session: SessionHandle,
    pub transcript: TranscriptManager,
    pub snapshots: SnapshotManager,
    steer_rx: Option<mpsc::UnboundedReceiver<String>>,
    ws_disabled: bool,
}

impl Agent {
    pub fn new(session: SessionHandle) -> Result<Self> {
        let transcript = TranscriptManager::load_or_init(&session.dir)?;
        let workdir = PathBuf::from(&session.config.workdir);
        let snapshots = SnapshotManager::new(&workdir, &session.dir, &session.id);
        Ok(Self {
            session,
            transcript,
            snapshots,
            steer_rx: None,
            ws_disabled: false,
        })
    }

    pub fn reload_snapshots(&mut self) {
        let workdir = PathBuf::from(&self.session.config.workdir);
        self.snapshots = SnapshotManager::new(&workdir, &self.session.dir, &self.session.id);
    }

    /// Attaches a live mid-turn user steering channel (`response.steer` over WebSocket Responses).
    pub fn attach_steer_channel(&mut self) -> mpsc::UnboundedSender<String> {
        let (tx, rx) = mpsc::unbounded_channel();
        self.steer_rx = Some(rx);
        tx
    }

    pub fn take_pending_steers(&mut self) -> Vec<String> {
        let Some(mut rx) = self.steer_rx.take() else {
            return Vec::new();
        };
        rx.close();
        std::iter::from_fn(|| rx.try_recv().ok()).collect()
    }

    /// Explicitly compacts the conversation context now, archiving the full pre-compaction transcript
    /// to `<session_dir>/log/outputs/compaction-<turn:04>-<hex>.json`, summarizing older items via the model,
    /// keeping recent items intact, updating `transcript.json`, and emitting `CompactionStart` + `Compaction`.
    pub async fn compact_now(
        &mut self,
        events_tx: Option<mpsc::UnboundedSender<AgentEvent>>,
        cancel: CancellationToken,
    ) -> Result<Option<CompactionOutcome>> {
        let emit = |ev: AgentEvent| {
            if let Some(tx) = &events_tx {
                let _ = tx.send(ev);
            }
        };
        let _guard = crate::session::lock_session(&self.session.dir)?;
        let mut trace = CallTrace::open_for_session_dir(&self.session.dir).ok();
        self.compact_internal(true, "manual", trace.as_mut(), &emit, cancel)
            .await
    }

    /// Executes one full interactive or headless user turn (potentially many ReAct model+bash iterations)
    /// until the model replies without calling `bash`, hits `max_turns`, errors, or is interrupted.
    pub async fn run_turn(
        &mut self,
        user_input: Option<UserTurnInput>,
        events_tx: Option<mpsc::UnboundedSender<AgentEvent>>,
        cancel: CancellationToken,
    ) -> Result<TurnResult> {
        let _guard = crate::session::lock_session(&self.session.dir)?;
        let turn_started = Instant::now();
        let emit = |ev: AgentEvent| {
            if let Some(tx) = &events_tx {
                let _ = tx.send(ev);
            }
        };

        let mut trace = CallTrace::open_for_session_dir(&self.session.dir).ok();
        let user_cfg = UserConfig::try_load()?;

        // 1. Check for external/user edits to transcript.json between turns
        self.process_transcript_edit(true, trace.as_mut(), &emit);

        // 2. Take shadow-git pre-turn snapshot and push user message
        let mut checkpoint_commit = None;
        if let Some(input) = user_input {
            if let Ok(Some(cp)) = self.snapshots.checkpoint(&input.text) {
                checkpoint_commit = Some(cp.commit);
            }

            // Auto-title session from first user message if untitled
            if self.session.record.title.trim().is_empty() && !input.text.trim().is_empty() {
                let title = derive_title(&input.text);
                self.session.record.title = title.clone();
                let _ = self.session.save_record();
                emit(AgentEvent::Title { title });
            }

            let is_fresh = self.transcript.items.is_empty();
            let wire_user_text = if is_fresh {
                let workdir = PathBuf::from(&self.session.config.workdir);
                let trusted = user_cfg.project_instructions_enabled(&self.session.config);
                let ctx = build_context_block(&workdir, trusted, &user_cfg);
                let combined = format!("{ctx}{}", input.text);
                if !self.session.config.interactive {
                    let _ = fs::write(self.session.dir.join("task.md"), &combined);
                }
                combined
            } else {
                input.text.clone()
            };

            let turn_idx = self.session.append_message_index(
                self.transcript.items.len(),
                checkpoint_commit.clone(),
                &input.text,
            )?;

            self.transcript.push_user_message(
                &self.session.config.provider,
                &wire_user_text,
                &input.image_data_urls,
            );
            self.transcript.save(true)?;

            self.session.append_journal(
                "user",
                self.session.meta.turn,
                json!({
                    "text": input.text,
                    "images": input.image_data_urls.len(),
                    "n": turn_idx,
                }),
            );
            emit(AgentEvent::User {
                text: input.text,
                images: input.image_data_urls.len(),
                turn_index: turn_idx,
            });
        }

        self.session.meta.status = "running".into();
        let _ = self.session.save_meta();

        let current_user = std::env::var("USER")
            .or_else(|_| std::env::var("USERNAME"))
            .unwrap_or_else(|_| "user".into());

        let mut step_turns = 0u64;
        let mut final_reply = String::new();
        let mut overflow_compacted_this_step = false;
        let end_status: String;

        loop {
            if cancel.is_cancelled() {
                end_status = "interrupted".into();
                break;
            }
            if step_turns >= self.session.config.max_turns {
                end_status = "stopped_max_turns".into();
                break;
            }

            // Detect any transcript.json edit right before model call
            self.process_transcript_edit(false, trace.as_mut(), &emit);

            // Automatic threshold compaction check before calling the model
            {
                let comp_settings = resolve_compaction_settings(&self.session.config);
                let allow_edge = self.session.config.compaction.is_some();
                if let Some(limit) =
                    effective_compaction_threshold(&self.session.config, &comp_settings, allow_edge)
                {
                    let cur_tokens = self
                        .session
                        .meta
                        .last_context_tokens
                        .max(self.transcript.estimated_tokens());
                    if cur_tokens > limit {
                        let _ = self
                            .compact_internal(
                                false,
                                "threshold",
                                trace.as_mut(),
                                &emit,
                                cancel.clone(),
                            )
                            .await;
                    }
                }
            }

            let cred = match resolve_credential(&self.session.config).await {
                Ok(c) => c,
                Err(e) => {
                    end_status = "error".into();
                    final_reply = e.to_string();
                    break;
                }
            };

            let system_prompt = render_runtime_prompt(
                &self.session.dir,
                &self.session.config.provider,
                self.session.config.progress_updates,
            );
            let tool_spec = bash_tool_spec(&current_user, self.session.config.interactive);
            let wire_items = self.transcript.materialize_for_wire();

            let next_turn_no = self.session.meta.turn + 1;
            emit(AgentEvent::ModelCall { turn: next_turn_no });

            let (delta_tx, mut delta_rx) = mpsc::unbounded_channel::<StreamDelta>();
            let events_clone = events_tx.clone();
            let forward_handle = tokio::spawn(async move {
                while let Some(d) = delta_rx.recv().await {
                    if let Some(tx) = &events_clone {
                        let ev = match d {
                            StreamDelta::Text(s) => AgentEvent::TextDelta(s),
                            StreamDelta::Reasoning(s) => AgentEvent::ReasoningDelta(s),
                            StreamDelta::BlockEnd => AgentEvent::BlockEnd,
                        };
                        let _ = tx.send(ev);
                    }
                }
            });

            let retry_tx = events_tx.clone();
            let fallback_tx = events_tx.clone();
            let provider_res = call_provider_with_options(
                &self.session.config,
                &cred,
                &system_prompt,
                &wire_items,
                &tool_spec,
                &self.session.id,
                next_turn_no,
                trace.as_mut(),
                self.steer_rx.as_mut(),
                &mut self.ws_disabled,
                delta_tx,
                |attempt, status, wait_s, detail| {
                    if let Some(tx) = &retry_tx {
                        let _ = tx.send(AgentEvent::Retry {
                            reason: detail.chars().take(200).collect(),
                            status,
                            wait_s,
                            attempt,
                        });
                    }
                },
                |msg, detail| {
                    if let Some(tx) = &fallback_tx {
                        let _ = tx.send(AgentEvent::TransportFallback {
                            message: msg.to_string(),
                            detail: detail.to_string(),
                        });
                    }
                },
                cancel.clone(),
            )
            .await;

            let _ = forward_handle.await;

            let turn_out = match provider_res {
                Ok(out) => {
                    overflow_compacted_this_step = false;
                    let _ = self.transcript.mark_call_accepted();
                    out
                }
                Err(ProviderError::Cancelled) => {
                    end_status = "interrupted".into();
                    break;
                }
                Err(ref err) if is_context_overflow_error(err) && !overflow_compacted_this_step => {
                    overflow_compacted_this_step = true;
                    if let Ok(Some(_)) = self
                        .compact_internal(true, "overflow", trace.as_mut(), &emit, cancel.clone())
                        .await
                    {
                        continue;
                    }
                    end_status = "error".into();
                    final_reply = err.to_string();
                    break;
                }
                Err(ProviderError::TranscriptRejected { status, body })
                    if self.transcript.edited_pending =>
                {
                    if let Err(error) = self.transcript.revert_to_last_good() {
                        end_status = "error".into();
                        final_reply =
                            format!("Could not restore the last accepted transcript: {error}");
                        break;
                    }
                    let short_err: String = body.chars().take(1500).collect();
                    let note = format!(
                        "[harness] the API rejected your edited transcript (HTTP {status}); \
                         the last accepted transcript was restored. Error: {short_err}"
                    );
                    self.transcript
                        .push_harness_note(&self.session.config.provider, &note);
                    let _ = self.transcript.save(true);
                    self.session.append_journal(
                        "context_edit",
                        self.session.meta.turn,
                        json!({ "you": false, "note": note }),
                    );
                    emit(AgentEvent::ContextEdit {
                        note,
                        tokens_before: None,
                        tokens_after: None,
                        by_user: false,
                    });
                    continue;
                }
                Err(e) => {
                    end_status = "error".into();
                    final_reply = e.to_string();
                    break;
                }
            };

            // Update counters & cost
            self.session.meta.turn += 1;
            step_turns += 1;
            self.apply_usage(&turn_out.usage, cred.is_chatgpt_plan);
            let _ = self.session.save_meta();
            emit(AgentEvent::Usage(self.session.meta.token_totals()));

            // Record thought & assistant text in journal
            if !turn_out.reasoning_text.trim().is_empty() {
                self.session.append_journal(
                    "thought",
                    self.session.meta.turn,
                    json!({ "text": turn_out.reasoning_text }),
                );
            }
            if !turn_out.assistant_text.trim().is_empty() {
                self.session.append_journal(
                    "assistant",
                    self.session.meta.turn,
                    json!({ "text": turn_out.assistant_text }),
                );
                final_reply = turn_out.assistant_text.clone();
            }

            // Append model output items to transcript
            self.transcript.items.extend(turn_out.new_transcript_items);
            self.transcript.save(true)?;

            // If model made no tool calls, the turn is complete!
            if turn_out.tool_calls.is_empty() {
                end_status = "replied".into();
                break;
            }

            // Execute each `bash` tool call (with `pre_bash` & `post_bash` lifecycle hooks)
            let workdir = PathBuf::from(&self.session.config.workdir);
            for (idx, tc) in turn_out.tool_calls.iter().enumerate() {
                if cancel.is_cancelled() {
                    self.close_cancelled_calls(&turn_out.tool_calls[idx..]);
                    break;
                }

                let parsed_args =
                    parse_bash_args(&tc.arguments, self.session.config.bash_timeout_s);
                let args_val: Value = serde_json::from_str(&tc.arguments)
                    .unwrap_or_else(|_| json!({ "raw": tc.arguments }));

                emit(AgentEvent::ToolStart {
                    call_id: tc.call_id.clone(),
                    name: tc.name.clone(),
                    args: args_val.clone(),
                });

                let (output_for_model, ok, status_label) = if tc.name != "bash" {
                    let msg = format!(
                        "[harness] unknown tool '{}'; only 'bash' is available.",
                        tc.name
                    );
                    (msg, false, "invalid tool".to_string())
                } else {
                    match parsed_args {
                        Err(err) => {
                            let msg = format!("[harness] invalid bash arguments: {err}");
                            (msg, false, "invalid args".to_string())
                        }
                        Ok(bargs) => {
                            if let Some(veto_reason) = run_pre_bash_hooks(
                                &user_cfg,
                                &self.session.config,
                                &self.session.id,
                                &workdir,
                                &bargs.command,
                            )
                            .await
                            {
                                (
                                    format!(
                                        "[harness] command blocked by pre_bash hook: {veto_reason}"
                                    ),
                                    false,
                                    "blocked by hook".to_string(),
                                )
                            } else {
                                let (live_tx, mut live_rx) = mpsc::unbounded_channel::<String>();
                                let ev_clone = events_tx.clone();
                                let tail_handle = tokio::spawn(async move {
                                    while let Some(delta) = live_rx.recv().await {
                                        if let Some(tx) = &ev_clone {
                                            let _ = tx.send(AgentEvent::ToolOutput { delta });
                                        }
                                    }
                                });

                                let exec_res = execute_bash(
                                    &bargs,
                                    &workdir,
                                    &self.session.dir,
                                    self.session.meta.turn,
                                    idx + 1,
                                    self.session.config.tool_output_max_chars,
                                    Some(live_tx),
                                    cancel.clone(),
                                )
                                .await;

                                let _ = tail_handle.await;

                                match exec_res {
                                    Ok(outcome) => {
                                        self.session.meta.commands_run += 1;
                                        run_post_bash_hooks(
                                            &user_cfg,
                                            &self.session.config,
                                            &self.session.id,
                                            &workdir,
                                            &bargs.command,
                                            outcome.exit_code.unwrap_or(-1),
                                            outcome.duration_s,
                                        )
                                        .await;
                                        (outcome.output_for_model, outcome.ok, outcome.status_label)
                                    }
                                    Err(err) => (
                                        format!("[harness] failed running bash: {err}"),
                                        false,
                                        "spawn error".to_string(),
                                    ),
                                }
                            }
                        }
                    }
                };

                self.transcript.push_tool_result(
                    &self.session.config.provider,
                    &tc.call_id,
                    &output_for_model,
                );

                self.session.append_journal(
                    "tool",
                    self.session.meta.turn,
                    json!({
                        "name": tc.name,
                        "args": args_val,
                        "ok": ok,
                        "status": status_label,
                        "output": output_for_model,
                    }),
                );

                emit(AgentEvent::ToolEnd {
                    call_id: tc.call_id.clone(),
                    name: tc.name.clone(),
                    output: output_for_model,
                    ok,
                    status: status_label,
                });
            }

            self.process_transcript_edit(false, trace.as_mut(), &emit);
            if cancel.is_cancelled() {
                self.transcript.save(true)?;
                end_status = "interrupted".into();
                break;
            }

            // Append Freehand's signature post-turn meter line!
            if self.session.config.status_line {
                let meter = self.format_status_line();
                self.transcript
                    .push_harness_note(&self.session.config.provider, &meter);
            }

            self.transcript.save(true)?;
            let _ = self.session.save_meta();
        }

        // Finalize shadow-git turn snapshot & emit file changes summary
        if checkpoint_commit.is_some() {
            if let Ok(Some((start_sha, end_sha))) = self.snapshots.finish_checkpoint() {
                if let Ok(diff) = self
                    .snapshots
                    .diff_commits(Some(&start_sha), Some(&end_sha))
                {
                    if !diff.files.is_empty() {
                        emit(AgentEvent::Changes {
                            files: diff.files,
                            commit: Some(start_sha),
                            to: Some(end_sha),
                        });
                    }
                }
            }
        }

        let elapsed_s = turn_started.elapsed().as_secs_f64();
        self.session.meta.status = "idle".into();
        let _ = self.session.save_meta();

        if !self.session.config.interactive && !final_reply.is_empty() {
            let _ = fs::write(self.session.dir.join("log").join("result.md"), &final_reply);
        }

        self.session.append_journal(
            "turn_end",
            self.session.meta.turn,
            json!({
                "status": end_status,
                "summary": final_reply,
                "elapsed_s": elapsed_s,
            }),
        );

        let workdir = PathBuf::from(&self.session.config.workdir);
        run_turn_end_hooks(
            &user_cfg,
            &self.session.config,
            &self.session.id,
            &workdir,
            &end_status,
            self.session.meta.turn,
            &final_reply,
            elapsed_s,
        )
        .await;

        emit(AgentEvent::TurnEnd {
            status: end_status.clone(),
            summary: final_reply.clone(),
            elapsed_s,
        });

        Ok(TurnResult {
            status: end_status,
            final_reply,
            elapsed_s,
            turns_used: step_turns,
        })
    }

    fn close_cancelled_calls(&mut self, pending: &[ToolCallRequest]) {
        for call in pending {
            self.transcript.push_tool_result(
                &self.session.config.provider,
                &call.call_id,
                "[interrupted by the user before this finished]",
            );
        }
    }

    async fn compact_internal(
        &mut self,
        force: bool,
        reason: &str,
        mut trace: Option<&mut CallTrace>,
        emit: &impl Fn(AgentEvent),
        cancel: CancellationToken,
    ) -> Result<Option<CompactionOutcome>> {
        let settings = resolve_compaction_settings(&self.session.config);
        let tokens_before = self
            .session
            .meta
            .last_context_tokens
            .max(self.transcript.estimated_tokens());

        if !force {
            let allow_edge = self.session.config.compaction.is_some();
            let Some(limit) =
                effective_compaction_threshold(&self.session.config, &settings, allow_edge)
            else {
                return Ok(None);
            };
            if tokens_before <= limit {
                return Ok(None);
            }
        }

        let Some(prepared) =
            prepare_compaction(&self.transcript.items, settings.keep_recent_tokens, force)
        else {
            return Ok(None);
        };

        let original_items = self.transcript.items.clone();
        let original_sha = self.transcript.transcript_sha.clone();
        let saved_last_ctx = self.session.meta.last_context_tokens;

        emit(AgentEvent::CompactionStart);

        let cred = resolve_credential(&self.session.config).await?;
        let mut summary_parts: Vec<String> = Vec::new();
        let mut tasks: Vec<(&[Value], &str, bool)> = Vec::new();
        if !prepared.history.is_empty() {
            tasks.push((&prepared.history, &prepared.previous_summary, false));
        }
        if !prepared.split_prefix.is_empty() {
            tasks.push((&prepared.split_prefix, "", true));
        }
        if tasks.is_empty() {
            return Ok(None);
        }

        let mut ws_off = true; // Summarization uses tool-free single-turn HTTP SSE
        for (slice, prev, is_split) in tasks {
            let prompt_text = build_summary_prompt(slice, prev, is_split);
            let mut tmp_tm = TranscriptManager::load_or_init(&self.session.dir)?;
            tmp_tm.items.clear();
            tmp_tm.push_user_message(&self.session.config.provider, &prompt_text, &[]);
            let sum_wire = tmp_tm.items;

            let (dummy_tx, _dummy_rx) = mpsc::unbounded_channel();
            let out = call_provider_with_options(
                &self.session.config,
                &cred,
                COMPACTION_SYSTEM_PROMPT,
                &sum_wire,
                &Value::Null,
                &self.session.id,
                self.session.meta.turn,
                trace.as_deref_mut(),
                None,
                &mut ws_off,
                dummy_tx,
                |_, _, _, _| {},
                |_, _| {},
                cancel.clone(),
            )
            .await?;

            self.apply_usage(&out.usage, cred.is_chatgpt_plan);
            self.session.meta.last_context_tokens = saved_last_ctx;
            emit(AgentEvent::Usage(self.session.meta.token_totals()));
            if !out.assistant_text.trim().is_empty() {
                summary_parts.push(out.assistant_text.trim().to_string());
            }
        }

        let summary = summary_parts.join("\n\n");
        if summary.trim().is_empty() {
            return Ok(None);
        }

        // Ensure no concurrent manual edit happened while summarizing
        let _ = self.transcript.load_if_edited();
        if self.transcript.transcript_sha != original_sha {
            return Ok(None);
        }

        let replacement = build_compacted_transcript_items(
            &self.session.config.provider,
            &summary,
            &prepared.kept,
        );

        let est_before = estimate_compaction_tokens(&Value::Array(original_items.clone()));
        let est_after = estimate_compaction_tokens(&Value::Array(replacement.clone()));
        if !force && est_after >= est_before {
            return Ok(None);
        }

        let archive_path = archive_pre_compaction_items(
            &self.session.dir,
            self.session.meta.turn,
            &original_items,
        )?;

        if let Some(tr) = trace {
            let _ = tr.record_edit(
                self.session.meta.turn,
                "compaction",
                &original_items,
                &replacement,
            );
        }

        let old_items = original_items.len();
        let new_items = replacement.len();
        self.transcript.items = replacement;
        self.transcript.edited_pending = true;
        self.transcript.save(false)?;

        let tokens_after = self.transcript.estimated_tokens();
        self.session.meta.last_context_tokens = tokens_after;
        self.session.meta.transcript_edits += 1;
        let _ = self.session.save_meta();

        let note = format!(
            "Compacted context ({old_items} → {new_items} items, ~{} → ~{} tokens)",
            fmt_commas(tokens_before),
            fmt_commas(tokens_after),
        );

        self.session.append_journal(
            "compaction",
            self.session.meta.turn,
            json!({
                "note": note,
                "reason": reason,
                "tokens_before": tokens_before,
                "tokens_after": tokens_after,
                "estimated_tokens_after": tokens_after,
                "old_items": old_items,
                "new_items": new_items,
                "archive": archive_path.to_string_lossy(),
            }),
        );

        emit(AgentEvent::Compaction { note: note.clone() });

        Ok(Some(CompactionOutcome {
            tokens_before,
            tokens_after,
            old_items,
            new_items,
            archive_path,
            summary,
            note,
        }))
    }

    fn process_transcript_edit(
        &mut self,
        by_user: bool,
        trace: Option<&mut CallTrace>,
        emit: &impl Fn(AgentEvent),
    ) {
        match self.transcript.load_if_edited() {
            TranscriptEditOutcome::Unchanged => {}
            TranscriptEditOutcome::Invalid { error } => {
                let note = format!(
                    "[harness] transcript.json was edited but could not be loaded ({error}); \
                     the previous transcript is used."
                );
                self.transcript
                    .push_harness_note(&self.session.config.provider, &note);
                emit(AgentEvent::ContextEdit {
                    note,
                    tokens_before: None,
                    tokens_after: None,
                    by_user,
                });
            }
            TranscriptEditOutcome::Adopted {
                before_items,
                after_items,
                tail_items,
                tokens_before,
                tokens_after,
            } => {
                if let (Some(tr), Some((before_vec, after_vec))) =
                    (trace, self.transcript.take_last_edit_pair())
                {
                    let when = if by_user { "between turns" } else { "mid-turn" };
                    let _ = tr.record_edit(self.session.meta.turn, when, &before_vec, &after_vec);
                }
                self.session.meta.transcript_edits += 1;
                self.session.meta.last_context_tokens = tokens_after;
                let tail_clause = if tail_items > 0 {
                    format!("; the {tail_items} items of the current turn were appended after them")
                } else {
                    String::new()
                };
                let harness_note = format!(
                    "[harness] loaded your edited transcript.json ({before_items} -> {after_items} items{tail_clause})."
                );
                if !by_user {
                    self.transcript
                        .push_harness_note(&self.session.config.provider, &harness_note);
                }
                let ui_note = format!("Edited context ({before_items} → {after_items} items)");
                self.session.append_journal(
                    "context_edit",
                    self.session.meta.turn,
                    json!({
                        "you": by_user,
                        "note": ui_note,
                        "tokens_before": tokens_before,
                        "tokens_after": tokens_after,
                    }),
                );
                emit(AgentEvent::ContextEdit {
                    note: ui_note,
                    tokens_before: Some(tokens_before),
                    tokens_after: Some(tokens_after),
                    by_user,
                });
            }
        }
    }

    fn apply_usage(&mut self, usage: &TokenUsage, is_chatgpt_plan: bool) {
        self.session.meta.input_tokens += usage.input_tokens;
        self.session.meta.cached_tokens += usage.cached_tokens;
        self.session.meta.output_tokens += usage.output_tokens;
        if usage.input_tokens > 0 {
            self.session.meta.last_context_tokens = usage.input_tokens;
        } else {
            self.session.meta.last_context_tokens = self.transcript.estimated_tokens();
        }

        if is_chatgpt_plan {
            // ChatGPT Plus/Pro plan calls carry no per-token API bill
            return;
        }

        if let Some(direct) = usage.direct_cost_usd {
            self.session.meta.cost_usd += direct;
        } else if let Some(rates) = lookup_pricing(&self.session.config, usage.input_tokens) {
            let uncached = usage
                .input_tokens
                .saturating_sub(usage.cached_tokens)
                .saturating_sub(usage.cache_write_tokens);
            let turn_cost = (uncached as f64) * rates.input
                + (usage.cached_tokens as f64) * rates.cached_input
                + (usage.cache_write_tokens as f64) * rates.cache_write
                + (usage.output_tokens as f64) * rates.output;
            self.session.meta.cost_usd += turn_cost;
        } else {
            self.session.meta.cost_known = false;
        }
    }

    pub fn format_status_line(&self) -> String {
        let m = &self.session.meta;
        let used = fmt_commas(m.last_context_tokens);
        let window = match self.session.config.context_window {
            Some(w) if w > 0 => format!(" / {}", fmt_commas(w)),
            _ => String::new(),
        };
        let cost = if m.cost_known {
            format!(" | ${:.2}", m.cost_usd)
        } else {
            String::new()
        };
        let now = crate::session::now_unix();
        let elapsed_min = ((now - m.t0).max(0.0)) / 60.0;
        format!(
            "[harness] turn {} | context {used}{window} tokens | total in {} (cached {}) out {}{cost} | {elapsed_min:.1} min elapsed",
            m.turn,
            fmt_commas(m.input_tokens),
            fmt_commas(m.cached_tokens),
            fmt_commas(m.output_tokens),
        )
    }
}

pub fn fmt_commas(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

fn derive_title(text: &str) -> String {
    let first_line = text
        .lines()
        .map(|l| l.trim())
        .find(|l| !l.is_empty())
        .unwrap_or("New conversation");
    if first_line.chars().count() > 64 {
        let head: String = first_line.chars().take(64).collect();
        format!("{head}…")
    } else {
        first_line.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_tools_and_unread_steers_survive_turn_end() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("config.json"), r#"{"workdir":"/"}"#).unwrap();
        let mut agent = Agent::new(SessionHandle::load_dir(dir.path()).unwrap()).unwrap();
        let tx = agent.attach_steer_channel();
        tx.send("one".into()).unwrap();
        tx.send("two".into()).unwrap();
        assert_eq!(agent.take_pending_steers(), ["one", "two"]);
        assert!(tx.send("after".into()).is_err());
        assert!(agent.take_pending_steers().is_empty());

        agent.close_cancelled_calls(&[ToolCallRequest {
            call_id: "id".into(),
            name: "bash".into(),
            arguments: "{}".into(),
        }]);
        agent.transcript.save(true).unwrap();
        let saved = TranscriptManager::load_or_init(dir.path()).unwrap();
        assert_eq!(saved.items[0]["type"], "function_call_output");
        assert_eq!(saved.items[0]["call_id"], "id");
    }
}
