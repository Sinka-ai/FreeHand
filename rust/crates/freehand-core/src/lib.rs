pub mod agent;
pub mod auth;
pub mod bash;
pub mod config;
pub mod prompt;
pub mod providers;
pub mod session;
pub mod snapshots;
pub mod transcript;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use crate::bash::{execute_bash, parse_bash_args, truncate_middle};
    use crate::snapshots::SnapshotManager;
    use crate::transcript::{TranscriptEditOutcome, TranscriptManager};
    use serde_json::json;
    use std::fs;
    use std::path::Path;
    use tokio_util::sync::CancellationToken;

    #[test]
    fn test_middle_truncation_exact() {
        let text = "A".repeat(100) + &"B".repeat(100) + &"C".repeat(100);
        let truncated = truncate_middle(&text, 100, Path::new("/tmp/out.txt"));
        assert!(truncated.starts_with(&"A".repeat(50)));
        assert!(truncated.ends_with(&"C".repeat(50)));
        assert!(truncated.contains("[200 chars truncated; full output: /tmp/out.txt]"));
    }

    #[tokio::test]
    async fn test_bash_exec_and_detached_background_job() {
        let tmp = tempfile::tempdir().unwrap();
        let workdir = tmp.path().join("work");
        let sessdir = tmp.path().join("sess");
        fs::create_dir_all(&workdir).unwrap();
        fs::create_dir_all(&sessdir).unwrap();

        // Detached job should NOT block execute_bash because stdout/stderr are file-backed, not pipes!
        let args = parse_bash_args(
            r#"{"command": "nohup sleep 5 >/dev/null 2>&1 & echo detached_ok", "timeout_s": 3}"#,
            10,
        )
        .unwrap();
        let outcome = execute_bash(
            &args,
            &workdir,
            &sessdir,
            1,
            1,
            40_000,
            None,
            CancellationToken::new(),
        )
        .await
        .unwrap();

        assert!(outcome.ok);
        assert!(outcome.duration_s < 2.0, "detached job blocked! took {}s", outcome.duration_s);
        assert!(outcome.output_for_model.contains("detached_ok"));
        assert!(outcome.output_for_model.contains("[exit 0,"));
    }

    #[test]
    fn test_transcript_self_edit_tail_preservation_and_revert() {
        let tmp = tempfile::tempdir().unwrap();
        let mut mgr = TranscriptManager::load_or_init(tmp.path()).unwrap();
        mgr.push_user_message("openai-responses", "step 1", &[]);
        mgr.push_user_message("openai-responses", "stale big log", &[]);
        mgr.save(true).unwrap();

        // Simulate current turn adding assistant tool call + output after saved_len
        mgr.items.push(json!({"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{}"}));
        mgr.push_tool_result("openai-responses", "c1", "edited transcript");

        // Model edits transcript.json on disk, pruning "stale big log"
        let edited_on_disk = json!({
            "items": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "step 1 (compacted)"}]}
            ]
        });
        fs::write(
            TranscriptManager::transcript_path(tmp.path()),
            serde_json::to_vec_pretty(&edited_on_disk).unwrap(),
        )
        .unwrap();

        match mgr.load_if_edited() {
            TranscriptEditOutcome::Adopted {
                before_items,
                after_items,
                tail_items,
                ..
            } => {
                assert_eq!(before_items, 2);
                assert_eq!(after_items, 1);
                assert_eq!(tail_items, 2);
                assert_eq!(mgr.items.len(), 3); // 1 edited + 2 preserved current-turn tail items
            }
            other => panic!("expected Adopted, got {other:?}"),
        }

        // Now simulate API rejecting the edit -> rollback to last_good
        mgr.revert_to_last_good().unwrap();
        assert_eq!(mgr.items.len(), 2);
        assert!(!mgr.edited_pending);
    }

    #[test]
    fn test_shadow_git_snapshot_and_three_way_undo() {
        let tmp = tempfile::tempdir().unwrap();
        let home_dir = tmp.path().join("home");
        std::env::set_var("FREEHAND_HOME", &home_dir);

        let work = tmp.path().join("project");
        let sess = tmp.path().join("session");
        fs::create_dir_all(&work).unwrap();
        fs::create_dir_all(&sess).unwrap();

        let file_a = work.join("hello.txt");
        fs::write(&file_a, "line1\nline2\nline3\n").unwrap();

        let snaps = SnapshotManager::new(&work, &sess, "sess-1");
        snaps.checkpoint("edit line 1").unwrap();

        // Agent edits line 1 and creates temp.txt
        fs::write(&file_a, "AGENT_LINE1\nline2\nline3\n").unwrap();
        fs::write(work.join("added.txt"), "new file").unwrap();
        snaps.finish_checkpoint().unwrap();

        // User subsequently edits line 3 after turn finishes!
        fs::write(&file_a, "AGENT_LINE1\nline2\nUSER_LINE3\n").unwrap();

        // Undo should revert AGENT_LINE1 -> line1, remove added.txt, AND preserve USER_LINE3!
        let undone = snaps.undo(false).unwrap();
        assert_eq!(undone.label, "edit line 1");
        assert!(!work.join("added.txt").exists());
        let restored = fs::read_to_string(&file_a).unwrap();
        assert_eq!(restored, "line1\nline2\nUSER_LINE3\n");
    }

    #[tokio::test]
    async fn test_end_to_end_agent_react_loop_with_mock_sse_and_undo() {
        use crate::agent::{Agent, UserTurnInput};
        use crate::session::{CreateSessionOpts, SessionHandle};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let tmp = tempfile::tempdir().unwrap();
        let home_dir = tmp.path().join("fh_home");
        std::env::set_var("FREEHAND_HOME", &home_dir);
        let work_dir = tmp.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();

        // Spin up minimal mock OpenAI Responses SSE HTTP server on 127.0.0.1:0
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let call_counter = Arc::new(AtomicUsize::new(0));
        let counter_clone = Arc::clone(&call_counter);

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let n = counter_clone.fetch_add(1, Ordering::SeqCst);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 32_768];
                    let _ = sock.read(&mut buf).await;

                    let sse_body = if n == 0 {
                        // Turn 1: model calls `bash` to create `rust_works.txt`
                        concat!(
                            "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"printf 'rewritten_in_rust' > rust_works.txt\\\"}\"}}\n\n",
                            "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":350,\"input_tokens_details\":{\"cached_tokens\":0},\"output_tokens\":40}}}\n\n"
                        )
                    } else {
                        // Turn 2: model sees bash output + meter status line and replies without tool call
                        concat!(
                            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Created rust_works.txt successfully!\"}\n\n",
                            "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"Created rust_works.txt successfully!\"}]}}\n\n",
                            "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":420,\"input_tokens_details\":{\"cached_tokens\":300},\"output_tokens\":12}}}\n\n"
                        )
                    };

                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        sse_body.len(),
                        sse_body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.shutdown().await;
                });
            }
        });

        let session = SessionHandle::create(CreateSessionOpts {
            cwd: Some(work_dir.clone()),
            interactive: false,
            provider: Some("openai-responses".into()),
            model: Some("gpt-6-astra".into()),
            api_base: Some(format!("http://127.0.0.1:{port}/v1")),
            ..Default::default()
        })
        .unwrap();

        let mut agent = Agent::new(session).unwrap();
        let res = agent
            .run_turn(
                Some(UserTurnInput {
                    text: "Create rust_works.txt".into(),
                    image_data_urls: vec![],
                }),
                None,
                CancellationToken::new(),
            )
            .await
            .unwrap();

        assert_eq!(res.status, "replied");
        assert_eq!(res.turns_used, 2);
        assert_eq!(res.final_reply, "Created rust_works.txt successfully!");
        assert_eq!(
            fs::read_to_string(work_dir.join("rust_works.txt")).unwrap(),
            "rewritten_in_rust"
        );
        assert_eq!(agent.session.meta.commands_run, 1);

        // And `/undo` reverts the agent's file creation cleanly!
        agent.snapshots.undo(false).unwrap();
        assert!(!work_dir.join("rust_works.txt").exists());
    }
}
