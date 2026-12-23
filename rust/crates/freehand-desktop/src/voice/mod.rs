mod audio;
mod gigaam;
mod weights;

use super::{freehand_home, DesktopAppContext};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use tauri::{ipc::Channel, State, WebviewWindow};
use tokio_util::sync::CancellationToken;

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Action {
    Start,
    Install,
    Finish,
    Cancel,
}

#[derive(Default)]
struct Job {
    id: u32,
    finish: AtomicBool,
    cancel: CancellationToken,
}

#[derive(Default)]
pub struct Voice(Mutex<Option<Arc<Job>>>);

impl Voice {
    pub fn close(&self) {
        if let Some(job) = self.0.lock().unwrap().as_ref() {
            job.cancel.cancel();
        }
    }

    fn begin(&self, id: u32) -> Result<Arc<Job>> {
        let mut current = self.0.lock().unwrap();
        ensure!(current.is_none(), "Voice input is still busy");
        let job = Arc::new(Job {
            id,
            ..Job::default()
        });
        *current = Some(job.clone());
        Ok(job)
    }

    fn stop(&self, id: u32, cancel: bool) {
        let current = self.0.lock().unwrap();
        if let Some(job) = current.as_ref().filter(|j| j.id == id) {
            if cancel {
                job.cancel.cancel();
            } else {
                job.finish.store(true, Ordering::Relaxed);
            }
        }
    }

    async fn run(&self, action: Action, id: u32, updates: Channel<Value>) -> Result<Value> {
        if matches!(action, Action::Finish | Action::Cancel) {
            self.stop(id, matches!(action, Action::Cancel));
            return Ok(Value::Null);
        }
        let job = self.begin(id)?;
        let result = execute(action, job, updates).await;
        self.0.lock().unwrap().take();
        result
    }
}

async fn execute(action: Action, job: Arc<Job>, updates: Channel<Value>) -> Result<Value> {
    let dir = freehand_home().join("models/gigaam-v4-rnnt-stream-int8");
    if matches!(action, Action::Install) {
        tokio::select! {
            _ = job.cancel.cancelled() => return Ok(Value::Null),
            result = weights::install(&dir, |percent| Ok(updates.send(json!({"percent": percent}))?)) => {
                result.context("Could not install GigaAM. Check your connection and free space")?;
                return Ok(json!({"installed": true}));
            }
        }
    }
    tokio::task::spawn_blocking(move || {
        if !weights::installed(&dir) {
            return Ok(json!({"missing": true}));
        }
        if job.cancel.is_cancelled() {
            return Ok(Value::Null);
        }
        let model = gigaam::Recognizer::load(&dir)
            .map_err(|err| anyhow::anyhow!("Could not load GigaAM: {err:#}"))?;
        if job.cancel.is_cancelled() {
            return Ok(Value::Null);
        }
        audio::listen(model, &job, updates)
    })
    .await?
}

#[tauri::command]
pub async fn desktop_voice(
    window: WebviewWindow,
    ctx: State<'_, DesktopAppContext>,
    voice: State<'_, Voice>,
    action: Action,
    id: u32,
    updates: Channel<Value>,
) -> Result<Value, String> {
    if window.label() != "main"
        || !window
            .url()
            .is_ok_and(|url| url.origin() == ctx.boot_url.origin())
    {
        return Err("Voice input is only available in the main window".into());
    }
    voice
        .run(action, id, updates)
        .await
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_current_recording_can_be_stopped() {
        let voice = Voice::default();
        let job = voice.begin(7).unwrap();
        assert!(voice.begin(8).is_err());
        voice.stop(6, true);
        assert!(!job.cancel.is_cancelled());
        voice.stop(7, false);
        assert!(job.finish.load(Ordering::Relaxed));
        assert!(!job.cancel.is_cancelled());
        voice.close();
        assert!(job.cancel.is_cancelled());
    }
}
