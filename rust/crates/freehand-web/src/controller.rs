use freehand_core::agent::{Agent, AgentEvent, UserTurnInput};
use freehand_core::auth::AuthStore;
use freehand_core::config::{find_service, lookup_model_metadata, SERVICES};
use freehand_core::session::{now_unix, SessionHandle};
use freehand_core::snapshots::SnapshotManager;
use freehand_core::transcript::TranscriptManager;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use tokio::process::Command;
use tokio::sync::{broadcast, mpsc};
use tokio_util::sync::CancellationToken;

const RING_BUFFER_MAX: usize = 500;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueuedMessage {
    pub id: String,
    pub text: String,
    pub mode: String,
    pub image_data_urls: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct SequencedEvent {
    pub seq: u64,
    pub payload: Value,
}

pub struct ControllerInner {
    pub session: SessionHandle,
    pub busy: bool,
    pub stopping: bool,
    pub since: f64,
    pub seq: u64,
    pub ring: VecDeque<SequencedEvent>,
    pub queue: VecDeque<QueuedMessage>,
    pub cancel: Option<CancellationToken>,
    pub doing: Option<Value>,
}

pub struct SessionController {
    pub id: String,
    pub inner: Mutex<ControllerInner>,
    pub broadcast_tx: broadcast::Sender<SequencedEvent>,
    worker_lock: tokio::sync::Mutex<()>,
}

impl SessionController {
    pub fn new(session: SessionHandle) -> Arc<Self> {
        let id = session.id.clone();
        let (broadcast_tx, _) = broadcast::channel(512);
        Arc::new(Self {
            id,
            inner: Mutex::new(ControllerInner {
                session,
                busy: false,
                stopping: false,
                since: now_unix(),
                seq: 0,
                ring: VecDeque::with_capacity(RING_BUFFER_MAX),
                queue: VecDeque::new(),
                cancel: None,
                doing: None,
            }),
            broadcast_tx,
            worker_lock: tokio::sync::Mutex::new(()),
        })
    }

    pub fn emit(&self, mut payload: Value) -> u64 {
        let mut guard = self.inner.lock().unwrap();
        guard.seq += 1;
        let seq = guard.seq;
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("seq".into(), json!(seq));
        }
        let ev = SequencedEvent {
            seq,
            payload,
        };
        if guard.ring.len() >= RING_BUFFER_MAX {
            guard.ring.pop_front();
        }
        guard.ring.push_back(ev.clone());
        let _ = self.broadcast_tx.send(ev);
        seq
    }

    pub fn state_json(&self) -> Value {
        let guard = self.inner.lock().unwrap();
        build_controller_state(&guard)
    }

    pub fn send_or_queue(
        self: &Arc<Self>,
        text: String,
        mode: String,
        image_data_urls: Vec<String>,
    ) -> &'static str {
        let should_spawn = {
            let mut guard = self.inner.lock().unwrap();
            let qmsg = QueuedMessage {
                id: uuid::Uuid::new_v4().simple().to_string(),
                text,
                mode,
                image_data_urls,
            };
            guard.queue.push_back(qmsg);
            if guard.busy {
                false
            } else {
                guard.busy = true;
                guard.stopping = false;
                guard.since = now_unix();
                true
            }
        };

        if !should_spawn {
            let st = self.state_json();
            self.emit(json!({
                "type": "queue_changed",
                "state": st,
            }));
            return "queued";
        }

        let this = Arc::clone(self);
        tokio::spawn(async move {
            this.run_worker_loop().await;
        });
        "started"
    }

    async fn run_worker_loop(self: Arc<Self>) {
        let _wguard = self.worker_lock.lock().await;
        let mut last_problem: Option<String> = None;

        loop {
            let next_msg = {
                let mut guard = self.inner.lock().unwrap();
                match guard.queue.pop_front() {
                    Some(m) => {
                        let tok = CancellationToken::new();
                        guard.cancel = Some(tok.clone());
                        guard.stopping = false;
                        guard.since = now_unix();
                        Some((m, guard.session.clone(), tok))
                    }
                    None => {
                        guard.busy = false;
                        guard.stopping = false;
                        guard.cancel = None;
                        guard.doing = None;
                        None
                    }
                }
            };

            let Some((msg, sess_snapshot, cancel_tok)) = next_msg else {
                break;
            };

            let mut agent = match Agent::new(sess_snapshot) {
                Ok(a) => a,
                Err(e) => {
                    last_problem = Some(e.to_string());
                    let mut guard = self.inner.lock().unwrap();
                    guard.busy = false;
                    guard.cancel = None;
                    break;
                }
            };

            let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentEvent>();
            let ctrl_for_events = Arc::clone(&self);
            let relay = tokio::spawn(async move {
                while let Some(aev) = ev_rx.recv().await {
                    ctrl_for_events.handle_agent_event(aev);
                }
            });

            let turn_res = agent
                .run_turn(
                    Some(UserTurnInput {
                        text: msg.text,
                        image_data_urls: msg.image_data_urls,
                    }),
                    Some(ev_tx),
                    cancel_tok,
                )
                .await;

            let _ = relay.await;

            {
                let mut guard = self.inner.lock().unwrap();
                guard.session = agent.session;
                guard.doing = None;
            }

            if let Err(err) = turn_res {
                last_problem = Some(err.to_string());
                let st = self.state_json();
                self.emit(json!({
                    "type": "turn_end",
                    "status": "error",
                    "summary": err.to_string(),
                    "state": st,
                }));
                let mut guard = self.inner.lock().unwrap();
                guard.busy = false;
                guard.cancel = None;
                break;
            }
        }

        let st = self.state_json();
        let mut idle_ev = json!({
            "type": "idle",
            "state": st,
        });
        if let Some(prob) = last_problem {
            idle_ev["problem"] = json!(prob);
        }
        self.emit(idle_ev);
    }

    fn handle_agent_event(&self, ev: AgentEvent) {
        match ev {
            AgentEvent::User {
                text,
                images,
                turn_index,
            } => {
                self.emit(json!({
                    "type": "user",
                    "text": text,
                    "images": images,
                    "n": turn_index,
                }));
            }
            AgentEvent::ModelCall { turn } => {
                {
                    let mut g = self.inner.lock().unwrap();
                    g.doing = Some(json!({ "kind": "thinking" }));
                }
                self.emit(json!({
                    "type": "model_call",
                    "turn": turn,
                }));
            }
            AgentEvent::TextDelta(delta) => {
                {
                    let mut g = self.inner.lock().unwrap();
                    g.doing = Some(json!({ "kind": "writing" }));
                }
                self.emit(json!({
                    "type": "text",
                    "delta": delta,
                }));
            }
            AgentEvent::ReasoningDelta(delta) => {
                self.emit(json!({
                    "type": "reasoning",
                    "delta": delta,
                }));
            }
            AgentEvent::BlockEnd => {
                self.emit(json!({ "type": "block_end" }));
            }
            AgentEvent::ToolStart { name, args, .. } => {
                let desc = args
                    .get("description")
                    .or_else(|| args.get("command"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("bash")
                    .to_string();
                {
                    let mut g = self.inner.lock().unwrap();
                    g.doing = Some(json!({ "kind": "command", "label": desc }));
                }
                self.emit(json!({
                    "type": "tool_start",
                    "name": name,
                    "args": args,
                }));
            }
            AgentEvent::ToolOutput { delta } => {
                self.emit(json!({
                    "type": "tool_output",
                    "delta": delta,
                }));
            }
            AgentEvent::ToolEnd {
                name,
                output,
                ok,
                status,
                ..
            } => {
                self.emit(json!({
                    "type": "tool_end",
                    "name": name,
                    "output": output,
                    "ok": ok,
                    "status": status,
                }));
            }
            AgentEvent::ContextEdit {
                note,
                tokens_before,
                tokens_after,
                by_user,
            } => {
                let st = self.state_json();
                self.emit(json!({
                    "type": "context_edit",
                    "you": by_user,
                    "note": note,
                    "tokens_before": tokens_before,
                    "tokens_after": tokens_after,
                    "state": st,
                }));
            }
            AgentEvent::Changes { files, commit, to } => {
                self.emit(json!({
                    "type": "changes",
                    "files": files,
                    "commit": commit,
                    "to": to,
                }));
            }
            AgentEvent::Retry {
                reason,
                status,
                wait_s,
                attempt,
            } => {
                let retry_at = now_unix() + wait_s;
                self.emit(json!({
                    "type": "retry",
                    "reason": reason,
                    "status": status,
                    "wait_s": wait_s,
                    "attempt": attempt,
                    "detail": "",
                    "layer": "request",
                    "max_retries": 4,
                    "retry_at": retry_at,
                    "waiting_for_network": false,
                }));
            }
            AgentEvent::Title { title } => {
                {
                    let mut g = self.inner.lock().unwrap();
                    g.session.record.title = title.clone();
                }
                self.emit(json!({
                    "type": "title",
                    "title": title,
                }));
            }
            AgentEvent::TurnEnd {
                status,
                summary,
                elapsed_s,
            } => {
                // Reload updated meta from disk before building state
                {
                    let mut g = self.inner.lock().unwrap();
                    if let Ok(reloaded) = SessionHandle::load_dir(&g.session.dir) {
                        g.session = reloaded;
                    }
                }
                let st = self.state_json();
                self.emit(json!({
                    "type": "turn_end",
                    "status": status,
                    "summary": summary,
                    "elapsed_s": elapsed_s,
                    "state": st,
                }));
            }
        }
    }

    pub fn interrupt(&self) {
        let should_emit = {
            let mut g = self.inner.lock().unwrap();
            if let Some(tok) = g.cancel.clone() {
                g.stopping = true;
                tok.cancel();
                true
            } else {
                false
            }
        };
        if should_emit {
            self.emit(json!({ "type": "stopping" }));
        }
    }

    pub async fn run_local_shell(&self, command: &str, share: bool) -> Value {
        self.emit(json!({
            "type": "shell_start",
            "command": command,
        }));

        let (workdir, session_dir, provider) = {
            let g = self.inner.lock().unwrap();
            (
                PathBuf::from(&g.session.config.workdir),
                g.session.dir.clone(),
                g.session.config.provider.clone(),
            )
        };

        let out = Command::new("bash")
            .arg("-lc")
            .arg(command)
            .current_dir(&workdir)
            .stdin(Stdio::null())
            .output()
            .await;

        let (rc, text) = match out {
            Ok(o) => {
                let mut combined = String::from_utf8_lossy(&o.stdout).to_string();
                let err = String::from_utf8_lossy(&o.stderr);
                if !err.is_empty() {
                    if !combined.is_empty() && !combined.ends_with('\n') {
                        combined.push('\n');
                    }
                    combined.push_str(&err);
                }
                (o.status.code().unwrap_or(-1), combined)
            }
            Err(e) => (-1, format!("failed running bash: {e}")),
        };

        if share {
            if let Ok(mut tm) = TranscriptManager::load_or_init(&session_dir) {
                let note = format!("[user ran `$ {command}` (exit {rc})]\n{text}");
                tm.push_harness_note(&provider, &note);
                let _ = tm.save(true);
            }
        }

        {
            let g = self.inner.lock().unwrap();
            g.session.append_journal(
                "shell",
                g.session.meta.turn,
                json!({
                    "command": command,
                    "rc": rc,
                    "output": text,
                    "shared": share,
                }),
            );
        }

        let ev = json!({
            "type": "shell",
            "command": command,
            "rc": rc,
            "output": text,
            "shared": share,
        });
        self.emit(ev.clone());
        ev
    }
}

pub fn build_controller_state(inner: &ControllerInner) -> Value {
    let s = &inner.session;
    let md = lookup_model_metadata(&s.config.model);
    let window = s.config.context_window.or(md.context_window).unwrap_or(272_000);
    let used = s.meta.last_context_tokens;
    let share = if window > 0 {
        ((used as f64) / (window as f64)).min(1.0)
    } else {
        0.0
    };

    let auth_store = AuthStore::load();
    let (service_label, account_label) = describe_service_and_account(&s.config, &auth_store);

    let cost_str = if s.meta.cost_usd > 0.0 && s.meta.cost_known {
        format!("${:.2}", s.meta.cost_usd)
    } else {
        String::new()
    };

    let items_count = TranscriptManager::load_or_init(&s.dir)
        .map(|t| t.items.len())
        .unwrap_or(0);

    let snaps = SnapshotManager::new(
        &PathBuf::from(&s.config.workdir),
        &s.dir,
        &s.id,
    );

    let mut scope_hasher = Sha256::new();
    scope_hasher.update(format!("{}:{}", s.config.provider, s.config.api_base).as_bytes());
    let models_scope = hex::encode(scope_hasher.finalize())[..16].to_string();

    let queued_texts: Vec<String> = inner.queue.iter().map(|q| q.text.clone()).collect();
    let queued_msgs: Vec<Value> = inner
        .queue
        .iter()
        .map(|q| {
            json!({
                "id": q.id,
                "text": q.text,
                "mode": q.mode,
                "images": [],
            })
        })
        .collect();

    json!({
        "id": s.id,
        "title": s.record.title,
        "cwd": s.config.workdir,
        "busy": inner.busy,
        "project": s.record.project,
        "stopping": inner.stopping,
        "retry": null,
        "transport_notice": null,
        "elsewhere": false,
        "pinned": s.record.pinned,
        "archived": s.record.archived,
        "image_max_bytes": 4_000_000,
        "model": s.config.model,
        "reasoning_effort": s.config.reasoning_effort,
        "efforts": md.efforts,
        "compaction": s.config.compaction,
        "progress_updates": s.config.progress_updates,
        "next_question": false,
        "suggestion_turn": null,
        "provider": s.config.provider,
        "models_scope": models_scope,
        "connection": "current",
        "account": account_label,
        "service": service_label,
        "context_tokens": used,
        "context_window": window,
        "context_share": share,
        "cost": cost_str,
        "model_calls": s.meta.turn,
        "since": inner.since,
        "steer": false,
        "commands": s.meta.commands_run,
        "items": items_count,
        "undo_off": snaps.disabled_reason,
        "queued": queued_texts,
        "queued_messages": queued_msgs,
        "pending": {},
    })
}

pub fn describe_service_and_account(
    cfg: &freehand_core::config::SessionConfig,
    store: &AuthStore,
) -> (String, String) {
    if cfg.provider == "openai-responses"
        && cfg
            .api_base
            .trim_end_matches('/')
            .eq_ignore_ascii_case("https://api.openai.com/v1")
        && cfg.api_key_env.is_none()
    {
        if let Some(acc) = store.active_account() {
            return (
                "ChatGPT plan".into(),
                acc.email.clone().unwrap_or_else(|| "ChatGPT".into()),
            );
        }
    }
    for svc in SERVICES {
        if svc
            .api_base
            .trim_end_matches('/')
            .eq_ignore_ascii_case(cfg.api_base.trim_end_matches('/'))
        {
            let detail = svc.api_key_env.unwrap_or(svc.name).to_string();
            return (svc.name.to_string(), detail);
        }
    }
    if let Some(svc) = find_service(&cfg.provider) {
        return (svc.name.to_string(), cfg.api_base.clone());
    }
    (cfg.provider.clone(), cfg.api_base.clone())
}

#[derive(Default)]
pub struct ControllerHub {
    controllers: Mutex<HashMap<String, Arc<SessionController>>>,
}

impl ControllerHub {
    pub fn get_or_load(&self, sid: &str) -> anyhow::Result<Arc<SessionController>> {
        let mut map = self.controllers.lock().unwrap();
        if let Some(existing) = map.get(sid) {
            return Ok(Arc::clone(existing));
        }
        let handle = SessionHandle::load_by_id_or_prefix(sid)?;
        let real_id = handle.id.clone();
        if let Some(existing) = map.get(&real_id) {
            return Ok(Arc::clone(existing));
        }
        let ctrl = SessionController::new(handle);
        map.insert(real_id, Arc::clone(&ctrl));
        Ok(ctrl)
    }

    pub fn insert(&self, handle: SessionHandle) -> Arc<SessionController> {
        let mut map = self.controllers.lock().unwrap();
        let id = handle.id.clone();
        let ctrl = SessionController::new(handle);
        map.insert(id, Arc::clone(&ctrl));
        ctrl
    }

    pub fn remove(&self, sid: &str) {
        let mut map = self.controllers.lock().unwrap();
        map.remove(sid);
    }

    pub fn is_busy(&self, sid: &str) -> bool {
        let map = self.controllers.lock().unwrap();
        map.get(sid)
            .map(|c| c.inner.lock().unwrap().busy)
            .unwrap_or(false)
    }

    pub fn any_busy(&self) -> bool {
        let map = self.controllers.lock().unwrap();
        map.values().any(|c| c.inner.lock().unwrap().busy)
    }
}
