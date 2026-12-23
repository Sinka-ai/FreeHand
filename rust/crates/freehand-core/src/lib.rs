pub mod agent;
pub mod auth;
pub mod bash;
pub mod calltrace;
pub mod cloud_providers;
pub mod compaction;
pub mod config;
pub mod export;
pub mod hooks;
pub mod mcp;
pub mod oauth;
pub mod prompt;
pub mod providers;
pub mod session;
pub mod snapshots;
pub mod stats_gc;
pub mod transcript;
pub mod ws_responses;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use crate::agent::{Agent, AgentEvent, UserTurnInput};
    use crate::auth::AuthStore;
    use crate::bash::{execute_bash, parse_bash_args, truncate_middle};
    use crate::calltrace::{inspect_trace, verify_trace, CallTrace};
    use crate::cloud_providers::{
        format_azure_claude_url, format_azure_openai_url, format_vertex_claude_url,
        sign_aws_sigv4_headers, AwsSigV4Credentials,
    };
    use crate::config::SessionConfig;
    use crate::export::{export_session_html, export_session_markdown};
    use crate::mcp::{call_mcp_tool_with_config, list_mcp_tools_with_config, McpServerConfig};
    use crate::oauth::{
        b64url_nopad, decode_jwt_claims, get_or_create_host_id, logout_chatgpt_oauth,
        pkce_s256_challenge, start_chatgpt_oauth_flow, ChatGptOAuthOptions,
    };
    use crate::providers::TokenUsage;
    use crate::session::{trash_session, CreateSessionOpts, SessionHandle};
    use crate::snapshots::SnapshotManager;
    use crate::stats_gc::{
        collect_usage_stats_from_roots, run_garbage_collection, sync_models_catalog_from_value,
    };
    use crate::transcript::{TranscriptEditOutcome, TranscriptManager};
    use chrono::TimeZone;
    use futures_util::{SinkExt, StreamExt};
    use serde_json::{json, Value};
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, OnceLock};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::{mpsc, Mutex as AsyncMutex};
    use tokio_tungstenite::tungstenite::Message;
    use tokio_util::sync::CancellationToken;
    use url::Url;

    async fn read_full_http_request(sock: &mut tokio::net::TcpStream) -> String {
        let mut buf = Vec::with_capacity(8192);
        let mut chunk = [0u8; 8192];
        let mut header_end = None;
        let mut content_len = 0usize;

        loop {
            let Ok(Ok(n)) =
                tokio::time::timeout(std::time::Duration::from_secs(3), sock.read(&mut chunk))
                    .await
            else {
                break;
            };
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
            if header_end.is_none() {
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    let hend = pos + 4;
                    header_end = Some(hend);
                    let hdr_str = String::from_utf8_lossy(&buf[..hend]);
                    for line in hdr_str.lines() {
                        if let Some((k, v)) = line.split_once(':') {
                            if k.trim().eq_ignore_ascii_case("content-length") {
                                content_len = v.trim().parse::<usize>().unwrap_or(0);
                            }
                        }
                    }
                }
            }
            if let Some(hend) = header_end {
                if buf.len() >= hend + content_len {
                    break;
                }
            }
        }
        String::from_utf8_lossy(&buf).to_string()
    }

    fn env_lock() -> &'static AsyncMutex<()> {
        static LOCK: OnceLock<AsyncMutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| AsyncMutex::new(()))
    }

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
        assert!(
            outcome.duration_s < 2.0,
            "detached job blocked! took {}s",
            outcome.duration_s
        );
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

        mgr.items.push(
            json!({"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{}"}),
        );
        mgr.push_tool_result("openai-responses", "c1", "edited transcript");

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
                assert_eq!(mgr.items.len(), 3);
            }
            other => panic!("expected Adopted, got {other:?}"),
        }

        mgr.revert_to_last_good().unwrap();
        assert_eq!(mgr.items.len(), 2);
        assert!(!mgr.edited_pending);
    }

    #[tokio::test]
    async fn test_shadow_git_snapshot_and_three_way_undo() {
        let _guard = env_lock().lock().await;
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

        fs::write(&file_a, "AGENT_LINE1\nline2\nline3\n").unwrap();
        fs::write(work.join("added.txt"), "new file").unwrap();
        snaps.finish_checkpoint().unwrap();

        fs::write(&file_a, "AGENT_LINE1\nline2\nUSER_LINE3\n").unwrap();

        let undone = snaps.undo(false).unwrap();
        assert_eq!(undone.label, "edit line 1");
        assert!(!work.join("added.txt").exists());
        let restored = fs::read_to_string(&file_a).unwrap();
        assert_eq!(restored, "line1\nline2\nUSER_LINE3\n");
    }

    #[tokio::test]
    async fn test_snapshots_rewind_preview_conflict_force_put_back_and_revert_files() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", tmp.path().join("fh_home"));

        let work = tmp.path().join("work");
        fs::create_dir_all(&work).unwrap();
        let file_a = work.join("a.txt");
        let file_b = work.join("b.txt");
        fs::write(&file_a, "orig_a1\norig_a2\norig_a3\n").unwrap();
        fs::write(&file_b, "orig_b\n").unwrap();

        let mut sess = SessionHandle::create(CreateSessionOpts {
            cwd: Some(work.clone()),
            interactive: true,
            ..Default::default()
        })
        .unwrap();
        let snaps = SnapshotManager::new(&work, &sess.dir, &sess.id);

        // Turn 0
        let cp0 = snaps.checkpoint("turn 0 prompt").unwrap().unwrap();
        sess.append_message_index(0, Some(cp0.commit.clone()), "turn 0 prompt")
            .unwrap();
        let mut tm = TranscriptManager::load_or_init(&sess.dir).unwrap();
        tm.push_user_message("openai-responses", "turn 0 prompt", &[]);
        tm.items.push(json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done 0"}]}));
        tm.save(true).unwrap();

        fs::write(&file_a, "AGENT_A1\norig_a2\norig_a3\n").unwrap();
        fs::write(&file_b, "AGENT_B\n").unwrap();
        snaps.finish_checkpoint().unwrap();

        // Turn 1
        let cp1 = snaps.checkpoint("turn 1 prompt").unwrap().unwrap();
        sess.append_message_index(tm.items.len(), Some(cp1.commit.clone()), "turn 1 prompt")
            .unwrap();
        tm.push_user_message("openai-responses", "turn 1 prompt", &[]);
        tm.save(true).unwrap();
        fs::write(work.join("extra.txt"), "turn1_extra").unwrap();
        snaps.finish_checkpoint().unwrap();

        // Revert only extra.txt from latest turn while keeping checkpoint
        let rev = snaps
            .revert_specific_files(&["extra.txt".to_string()])
            .unwrap();
        assert_eq!(rev.files.len(), 1);
        assert!(!work.join("extra.txt").exists());

        // User edits line 1 of a.txt (conflicting with Turn 0!) and line 3 (non-conflicting)
        fs::write(&file_a, "USER_CONFLICT_A1\norig_a2\n orig_a3\n").unwrap();

        let preview = snaps.rewind_preview(0).unwrap();
        let a_prev = preview.iter().find(|p| p.path == "a.txt").unwrap();
        assert!(a_prev.conflict);

        // Non-forced rewind_code_to must refuse due to conflict
        assert!(snaps.rewind_code_to(&cp0.commit, false).is_err());
        assert_eq!(
            fs::read_to_string(&file_a).unwrap(),
            "USER_CONFLICT_A1\norig_a2\n orig_a3\n"
        );

        // Forced rewind_code_to succeeds and stores overwritten backup for put_back()
        let outcome = snaps.rewind_code_to(&cp0.commit, true).unwrap();
        assert_eq!(outcome.overwritten_conflicts, vec!["a.txt".to_string()]);
        assert_eq!(
            fs::read_to_string(&file_a).unwrap(),
            "orig_a1\norig_a2\norig_a3\n"
        );
        assert_eq!(fs::read_to_string(&file_b).unwrap(), "orig_b\n");

        // put_back restores the user's overwritten version of a.txt!
        let put_back_res = snaps.put_back().unwrap();
        assert_eq!(put_back_res.files.len(), 1);
        assert_eq!(
            fs::read_to_string(&file_a).unwrap(),
            "USER_CONFLICT_A1\norig_a2\n orig_a3\n"
        );

        // Rewind conversation back to turn 1 -> returns ("turn 1 prompt", 2)
        let (prompt_txt, remaining) = sess.rewind_conversation(1).unwrap();
        assert_eq!(prompt_txt, "turn 1 prompt");
        assert_eq!(remaining, 2);
        assert_eq!(sess.load_messages_index().len(), 1);
    }

    #[tokio::test]
    async fn test_oauth_pkce_s256_host_id_and_full_loopback_flow() {
        // RFC 7636 Appendix B official test vector!
        let rfc_verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";
        assert_eq!(
            pkce_s256_challenge(rfc_verifier),
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
        );

        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", tmp.path().join("oauth_home"));

        let hid1 = get_or_create_host_id().unwrap();
        let hid2 = get_or_create_host_id().unwrap();
        assert_eq!(hid1, hid2);
        assert!(hid1.starts_with("urn:uuid:"));

        // Mock OAuth OIDC server handling token exchange, discovery, and revocation
        let auth_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let auth_port = auth_listener.local_addr().unwrap().port();
        let issuer = format!("http://127.0.0.1:{auth_port}");
        std::env::set_var("FREEHAND_AUTH_BASE", &issuer);

        let revoked_count = Arc::new(AtomicUsize::new(0));
        let rev_clone = Arc::clone(&revoked_count);
        let nonce = Arc::new(OnceLock::<String>::new());
        let nonce_server = Arc::clone(&nonce);
        let grants = Arc::new(AtomicUsize::new(0));
        let grants_server = Arc::clone(&grants);
        let issuer_clone = issuer.clone();

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = auth_listener.accept().await else {
                    break;
                };
                let iss = issuer_clone.clone();
                let rc = Arc::clone(&rev_clone);
                let nonce = Arc::clone(&nonce_server);
                let grants = Arc::clone(&grants_server);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 16_384];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let first = req.lines().next().unwrap_or("");
                    let path = first.split_whitespace().nth(1).unwrap_or("/");

                    let body_json = if path.contains("/.well-known/openid-configuration") {
                        json!({
                            "issuer": iss,
                            "revocation_endpoint": format!("{iss}/oauth/revoke"),
                        })
                        .to_string()
                    } else if path.contains("/oauth/token") {
                        let header = b64url_nopad(br#"{"alg":"none","typ":"JWT"}"#);
                        grants.fetch_add(1, Ordering::SeqCst);
                        let exp = chrono::Utc::now().timestamp() + 3600;
                        let claims = b64url_nopad(
                            json!({
                                "iss": iss,
                                "nonce": nonce.get().unwrap(),
                                "sub": "user_sub_42",
                                "aud": "issued_client_abc",
                                "email": "dev@example.com",
                                "exp": exp,
                            })
                            .to_string()
                            .as_bytes(),
                        );
                        let id_token = format!("{header}.{claims}.sig");
                        json!({
                            "access_token": uuid::Uuid::new_v4().to_string(),
                            "refresh_token": uuid::Uuid::new_v4().to_string(),
                            "id_token": id_token,
                            "expires_in": 3600,
                            "scope": "openid profile email offline_access chatgpt.tokens.use.direct"
                        })
                        .to_string()
                    } else if path.contains("/oauth/revoke") {
                        rc.fetch_add(1, Ordering::SeqCst);
                        "{}".to_string()
                    } else {
                        "{}".to_string()
                    };

                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body_json.len(),
                        body_json
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.shutdown().await;
                });
            }
        });

        let handle = start_chatgpt_oauth_flow(ChatGptOAuthOptions {
            port: 0,
            new_account: true,
            open_browser: false,
            timeout_s: 15,
        })
        .await
        .unwrap();

        let parsed_auth = Url::parse(&handle.auth_url).unwrap();
        let auth_q: BTreeMap<String, String> = parsed_auth.query_pairs().into_owned().collect();
        assert_eq!(
            auth_q.get("code_challenge_method").map(|s| s.as_str()),
            Some("S256")
        );

        nonce.set(auth_q["nonce"].clone()).unwrap();

        // Simulate browser redirect hitting loopback callback
        let cb_url = format!(
            "{}?code=test_auth_code&state={}&client_id=issued_client_abc",
            handle.redirect_uri, handle.state
        );
        let cb_resp = reqwest::get(&cb_url).await.unwrap();
        assert_eq!(cb_resp.status().as_u16(), 200);

        let login_out = handle.wait().await.unwrap();
        assert!(login_out.first_sign_in);
        assert_eq!(login_out.account.subject, "user_sub_42");
        assert_eq!(login_out.account.email.as_deref(), Some("dev@example.com"));
        assert!(login_out.account.plan_usage);

        let claims = decode_jwt_claims(login_out.account.id_token.as_deref().unwrap()).unwrap();
        assert_eq!(claims["sub"], "user_sub_42");

        let saved_store = AuthStore::load();
        assert_eq!(saved_store.active.as_deref(), Some("user_sub_42"));

        let mut stale = saved_store;
        stale.accounts.get_mut("user_sub_42").unwrap().expires_at = 1.0;
        stale.save().unwrap();
        let account = stale.active_account().unwrap();
        let (first, second) = tokio::join!(
            crate::oauth::refresh_chatgpt_oauth_account(account),
            crate::oauth::refresh_chatgpt_oauth_account(account)
        );
        let rotated = first.unwrap();
        assert!(rotated == second.unwrap());
        assert!(rotated != account.access_token);
        assert_eq!(grants.load(Ordering::SeqCst), 2);

        let revoked = logout_chatgpt_oauth(false).await.unwrap();
        assert!(revoked);
        assert!(AuthStore::load().active_account().is_none());
        assert_eq!(revoked_count.load(Ordering::SeqCst), 1);
        std::env::remove_var("FREEHAND_AUTH_BASE");
    }

    #[test]
    fn test_cloud_providers_aws_sigv4_and_azure_vertex_urls() {
        let creds = AwsSigV4Credentials {
            access_key_id: "AKIAIOSFODNN7EXAMPLE".into(),
            secret_access_key: "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY".into(),
            session_token: Some("AQoDYXdzEJr...".into()),
        };
        let fixed_time = chrono::Utc.with_ymd_and_hms(2026, 5, 1, 12, 0, 0).unwrap();
        let headers = sign_aws_sigv4_headers(
            "POST",
            "https://bedrock-runtime.us-east-1.amazonaws.com/model/anthropic.claude-opus-5-5-v1:0/invoke-with-response-stream",
            "us-east-1",
            "bedrock",
            &creds,
            "application/json",
            br#"{"max_tokens":1024}"#,
            fixed_time,
        )
        .unwrap();

        let auth = headers.get("Authorization").unwrap();
        assert!(auth.starts_with(
            "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20260501/us-east-1/bedrock/aws4_request"
        ));
        assert!(auth.contains(
            "SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date;x-amz-security-token"
        ));
        assert_eq!(headers.get("x-amz-date").unwrap(), "20260501T120000Z");

        // Azure classic deployment URL vs v1 URL
        let mut az_cfg = SessionConfig {
            provider: "azure".into(),
            model: "my-gpt6-deploy".into(),
            api_base: "https://{resource}.openai.azure.com".into(),
            ..Default::default()
        };
        az_cfg.extra.insert("resource".into(), json!("contoso"));
        az_cfg
            .extra
            .insert("api_version".into(), json!("2025-04-01-preview"));
        assert_eq!(
            format_azure_openai_url(&az_cfg, false),
            "https://contoso.openai.azure.com/openai/deployments/my-gpt6-deploy/responses?api-version=2025-04-01-preview"
        );

        let mut az_claude = SessionConfig {
            provider: "azure-claude".into(),
            model: "claude-opus-5-5".into(),
            api_base: "https://{resource}.services.ai.azure.com/anthropic".into(),
            ..Default::default()
        };
        az_claude.extra.insert("resource".into(), json!("foundry1"));
        assert_eq!(
            format_azure_claude_url(&az_claude),
            "https://foundry1.services.ai.azure.com/anthropic/v1/messages"
        );

        let mut vx_claude = SessionConfig {
            provider: "vertex-claude".into(),
            model: "claude-opus-5-5".into(),
            api_base:
                "https://aiplatform.googleapis.com/v1/projects/{project}/locations/{location}"
                    .into(),
            ..Default::default()
        };
        vx_claude.extra.insert("project".into(), json!("demo-proj"));
        vx_claude.extra.insert("location".into(), json!("us-east5"));
        assert_eq!(
            format_vertex_claude_url(&vx_claude),
            "https://aiplatform.googleapis.com/v1/projects/demo-proj/locations/us-east5/publishers/anthropic/models/claude-opus-5-5:streamRawPredict"
        );
    }

    #[tokio::test]
    async fn test_ws_responses_live_steer_and_https_fallback() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", tmp.path().join("ws_home"));
        let work = tmp.path().join("work");
        fs::create_dir_all(&work).unwrap();

        // 1. Live WebSocket server accepting `response.create` + mid-turn `response.steer`
        let ws_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let ws_port = ws_listener.local_addr().unwrap().port();

        tokio::spawn(async move {
            let (sock, _) = ws_listener.accept().await.unwrap();
            let mut ws = tokio_tungstenite::accept_async(sock).await.unwrap();

            // Read `response.create`
            let first = ws.next().await.unwrap().unwrap().into_text().unwrap();
            let create_ev: Value = serde_json::from_str(&first).unwrap();
            assert_eq!(create_ev["type"], "response.create");

            ws.send(Message::Text(
                json!({"type": "response.created", "response": {"id": "resp_1"}})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();

            // Expect `response.steer`
            let second = ws.next().await.unwrap().unwrap().into_text().unwrap();
            let steer_ev: Value = serde_json::from_str(&second).unwrap();
            assert_eq!(steer_ev["type"], "response.steer");
            assert_eq!(steer_ev["previous_response_id"], "resp_1");
            assert_eq!(steer_ev["input"], "also add exclamation");

            ws.send(Message::Text(
                json!({"type": "response.steer.accepted"})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
            ws.send(Message::Text(
                json!({"type": "response.completed", "response": {"output": [], "usage": {"input_tokens": 10, "output_tokens": 5}}})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();

            // Chained continuation response incorporating steered user message
            ws.send(Message::Text(
                json!({"type": "response.created", "response": {"id": "resp_2"}})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
            ws.send(Message::Text(
                json!({"type": "response.output_text.delta", "delta": "Steered reply!"})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
            ws.send(Message::Text(
                json!({"type": "response.output_item.done", "output_index": 0, "item": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Steered reply!"}]}})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
            ws.send(Message::Text(
                json!({"type": "response.completed", "response": {"usage": {"input_tokens": 15, "output_tokens": 6}}})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
        });

        let mut sess = SessionHandle::create(CreateSessionOpts {
            cwd: Some(work.clone()),
            provider: Some("openai-responses".into()),
            model: Some("gpt-6.1-sol".into()),
            api_base: Some(format!("ws://127.0.0.1:{ws_port}/v1")),
            ..Default::default()
        })
        .unwrap();
        sess.config
            .extra
            .insert("mid_turn_steering".into(), json!(true));
        sess.save_config().unwrap();

        let mut agent = Agent::new(sess).unwrap();
        let steer_tx = agent.attach_steer_channel();
        steer_tx.send("also add exclamation".into()).unwrap();

        let res = agent
            .run_turn(
                Some(UserTurnInput {
                    text: "say hi".into(),
                    image_data_urls: vec![],
                }),
                None,
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(res.final_reply, "Steered reply!");
        assert_eq!(agent.session.meta.input_tokens, 25);

        // 2. Server that refuses WebSocket upgrade (HTTP 200 SSE directly) -> emits TransportFallback & succeeds via HTTP SSE!
        let http_only_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let http_port = http_only_listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = http_only_listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 16_384];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    if req.to_lowercase().contains("upgrade: websocket") {
                        let deny = "HTTP/1.1 426 Upgrade Refused\r\nContent-Length: 7\r\nConnection: close\r\n\r\nno_ws!!";
                        let _ = sock.write_all(deny.as_bytes()).await;
                    } else {
                        let sse = concat!(
                            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Fallback HTTP worked\"}\n\n",
                            "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":12,\"output_tokens\":4}}}\n\n"
                        );
                        let ok = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            sse.len(),
                            sse
                        );
                        let _ = sock.write_all(ok.as_bytes()).await;
                    }
                    let _ = sock.shutdown().await;
                });
            }
        });

        let mut sess2 = SessionHandle::create(CreateSessionOpts {
            cwd: Some(work),
            provider: Some("openai-responses".into()),
            model: Some("gpt-6.1-sol".into()),
            api_base: Some(format!("http://127.0.0.1:{http_port}/v1")),
            ..Default::default()
        })
        .unwrap();
        sess2
            .config
            .extra
            .insert("mid_turn_steering".into(), json!(true));
        sess2.save_config().unwrap();

        let mut agent2 = Agent::new(sess2).unwrap();
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
        let res2 = agent2
            .run_turn(
                Some(UserTurnInput {
                    text: "test fallback".into(),
                    image_data_urls: vec![],
                }),
                Some(ev_tx),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(res2.final_reply, "Fallback HTTP worked");

        let mut saw_fallback = false;
        while let Ok(ev) = ev_rx.try_recv() {
            if matches!(ev, AgentEvent::TransportFallback { .. }) {
                saw_fallback = true;
            }
        }
        assert!(saw_fallback, "expected AgentEvent::TransportFallback");
    }

    #[tokio::test]
    async fn test_hooks_pre_bash_veto_and_calltrace_verify_and_compaction_and_export() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        let home_dir = tmp.path().join("fh_home_full");
        std::env::set_var("FREEHAND_HOME", &home_dir);
        let work_dir = tmp.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();

        // Write a tiny valid 1x1 PNG file to attach to the session for HTML export verification
        let png_bytes: &[u8] = &[
            0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, b'I', b'H',
            b'D', b'R', 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00,
            0x00, 0x1f, 0x15, 0xc4, 0x89, 0x00, 0x00, 0x00, 0x0a, b'I', b'D', b'A', b'T', 0x78,
            0x9c, 0x63, 0x00, 0x01, 0x00, 0x00, 0x05, 0x00, 0x01, 0x0d, 0x0a, 0x2d, 0xb4, 0x00,
            0x00, 0x00, 0x00, b'I', b'E', b'N', b'D', 0xae, 0x42, 0x60, 0x82,
        ];

        // Mock SSE server:
        // Call 0: tries dangerous `rm -rf` -> vetoed by pre_bash hook!
        // Call 1: sees hook veto message -> runs safe `echo safe_ok > safe.txt`
        // Call 2: replies cleanly
        // Call 3: responds to explicit `compact_now` summarization call!
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let call_counter = Arc::new(AtomicUsize::new(0));
        let counter_clone = Arc::clone(&call_counter);
        let saw_hook_veto_in_wire = Arc::new(AtomicUsize::new(0));
        let saw_veto_clone = Arc::clone(&saw_hook_veto_in_wire);

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let n = counter_clone.fetch_add(1, Ordering::SeqCst);
                let veto_flag = Arc::clone(&saw_veto_clone);
                tokio::spawn(async move {
                    let req_str = read_full_http_request(&mut sock).await;
                    if req_str.contains("Forbidden rm command by policy") {
                        veto_flag.store(1, Ordering::SeqCst);
                    }

                    let sse_body = match n {
                        0 => concat!(
                            "data: {\"type\":\"response.reasoning_summary_text.delta\",\"delta\":\"Checking files...\"}\n\n",
                            "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"call_id\":\"c_bad\",\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"rm -rf forbidden_target\\\"}\"}}\n\n",
                            "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":200,\"output_tokens\":25}}}\n\n"
                        ),
                        1 => concat!(
                            "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"call_id\":\"c_good\",\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"printf 'safe_ok' > safe.txt\\\"}\"}}\n\n",
                            "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":260,",
                            "\"input_tokens_details\":{\"cached_tokens\":100},\"output_tokens\":22}}}\n\n"
                        ),
                        2 => concat!(
                            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Completed **safely**!\"}\n\n",
                            "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"Completed **safely**!\"}]}}\n\n",
                            "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":310,\"output_tokens\":14}}}\n\n"
                        ),
                        _ => concat!(
                            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"## Goal\\nCreate safe.txt while respecting policy hooks.\"}\n\n",
                            "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":120,\"output_tokens\":18}}}\n\n"
                        ),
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

        let hook_marker = work_dir.join("turn_ended.json");
        let mut session = SessionHandle::create(CreateSessionOpts {
            cwd: Some(work_dir.clone()),
            interactive: false,
            provider: Some("openai-responses".into()),
            model: Some("gpt-6-astra".into()),
            api_base: Some(format!("http://127.0.0.1:{port}/v1")),
            ..Default::default()
        })
        .unwrap();

        // Save PNG image into session images/ dir for HTML export test
        fs::create_dir_all(session.dir.join("images")).unwrap();
        fs::write(session.dir.join("images").join("0001.png"), png_bytes).unwrap();

        // Configure pre_bash veto hook + turn_end audit hook
        let pre_hook_cmd = r#"python3 -c 'import sys,json; d=json.load(sys.stdin); sys.exit("Forbidden rm command by policy") if "rm -rf" in d.get("command","") else sys.exit(0)'"#;
        let end_hook_cmd = format!(
            "cat > '{}'",
            hook_marker.to_string_lossy().replace('\'', "'\\''")
        );
        session.config.extra.insert(
            "hooks".into(),
            json!({
                "pre_bash": [{ "command": pre_hook_cmd, "timeout_s": 10 }],
                "turn_end": [end_hook_cmd],
            }),
        );
        session.save_config().unwrap();

        let session_id = session.id.clone();
        let mut agent = Agent::new(session).unwrap();
        let b64_img = format!(
            "data:image/png;base64,{}",
            base64::Engine::encode(&base64::engine::general_purpose::STANDARD, png_bytes)
        );
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
        let res = agent
            .run_turn(
                Some(UserTurnInput {
                    text: "Run task safely".into(),
                    image_data_urls: vec![b64_img],
                }),
                Some(ev_tx),
                CancellationToken::new(),
            )
            .await
            .unwrap();

        assert_eq!(res.status, "replied");
        assert_eq!(res.turns_used, 3);
        let mut totals = Vec::new();
        while let Ok(event) = ev_rx.try_recv() {
            if let AgentEvent::Usage(u) = event {
                totals.push((u.input_tokens, u.cached_tokens, u.output_tokens, u.total()));
            }
        }
        assert_eq!(
            totals,
            [(200, 0, 25, 225), (460, 100, 47, 507), (770, 100, 61, 831)]
        );
        assert_eq!(saw_hook_veto_in_wire.load(Ordering::SeqCst), 1);
        assert_eq!(
            fs::read_to_string(work_dir.join("safe.txt")).unwrap(),
            "safe_ok"
        );
        assert!(
            hook_marker.is_file(),
            "turn_end hook did not write payload!"
        );

        // Explicit compaction test (`compact_now`)
        let (comp_tx, mut comp_rx) = mpsc::unbounded_channel();
        let comp_out = agent
            .compact_now(Some(comp_tx), CancellationToken::new())
            .await
            .unwrap()
            .expect("expected compaction outcome");
        assert!(comp_out.archive_path.is_file());
        assert!(comp_out
            .archive_path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("compaction-0003-"));

        let mut saw_comp_start = false;
        let mut saw_comp_done = false;
        while let Ok(ev) = comp_rx.try_recv() {
            match ev {
                AgentEvent::CompactionStart => saw_comp_start = true,
                AgentEvent::Compaction { .. } => saw_comp_done = true,
                _ => {}
            }
        }
        assert!(saw_comp_start && saw_comp_done);

        // Verify CallTrace reconstruction & SHA-256 verification!
        let verify_rep = verify_trace(&session_id).unwrap();
        assert!(verify_rep.all_valid);
        assert_eq!(verify_rep.total_requests, 4); // 3 turn calls + 1 compaction summary call

        let inspect_rep = inspect_trace(&session_id, Some(2)).unwrap();
        assert_eq!(inspect_rep.selected_hash_valid, Some(true));
        assert!(inspect_rep.selected_request_body.is_some());
        assert_eq!(inspect_rep.edits.len(), 1); // Compaction edit recorded in trace!

        // Verify HTML & Markdown export (dark/light CSS, thinking & bash cards, base64 image)
        let html = export_session_html(&agent.session);
        assert!(html.contains("<!doctype html>"));
        assert!(html.contains("prefers-color-scheme: dark"));
        assert!(html.contains("details class=\"tool thinking\""));
        assert!(html.contains("details class=\"tool bad\""));
        assert!(html.contains("data:image/png;base64,"));
        assert!(html.contains("<strong>safely</strong>"));

        let md = export_session_markdown(&agent.session);
        assert!(md.contains("## You"));
        assert!(md.contains("printf 'safe_ok' > safe.txt"));
        assert!(md.contains("Compacted context"));
    }

    #[tokio::test]
    async fn test_mcp_stdio_and_streamable_http_clients() {
        // 1. Mock stdio MCP server implemented via inline python3 script
        let py_mcp = r#"
import sys, json
for raw in sys.stdin:
    msg = json.loads(raw)
    m = msg.get("method")
    if m == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":msg["id"],"result":{"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"mock","version":"1.0"}}}) + "\n")
        sys.stdout.flush()
    elif m == "tools/list":
        # Send a server-to-client ping first to verify client answers pings mid-request!
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":99,"method":"ping"}) + "\n")
        sys.stdout.flush()
        pong = json.loads(sys.stdin.readline())
        assert pong.get("id") == 99
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":msg["id"],"result":{"tools":[{"name":"echo_upper","description":"Uppercases text","inputSchema":{"type":"object","properties":{"text":{"type":"string"}}}}]}}) + "\n")
        sys.stdout.flush()
    elif m == "tools/call":
        txt = msg["params"]["arguments"].get("text", "")
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":msg["id"],"result":{"content":[{"type":"text","text":txt.upper()}]}}) + "\n")
        sys.stdout.flush()
"#;
        let stdio_spec = McpServerConfig {
            command: Some("python3".into()),
            args: vec!["-u".into(), "-c".into(), py_mcp.into()],
            ..Default::default()
        };

        let tools = list_mcp_tools_with_config("mock-stdio", &stdio_spec, 10)
            .await
            .unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "echo_upper");

        let call_res = call_mcp_tool_with_config(
            "mock-stdio",
            &stdio_spec,
            "echo_upper",
            json!({ "text": "freehand rust" }),
            10,
        )
        .await
        .unwrap();
        assert_eq!(call_res.text, "FREEHAND RUST");
        assert!(!call_res.is_error);

        // 2. Mock Streamable-HTTP (`text/event-stream`) MCP server
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 16_384];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let raw = String::from_utf8_lossy(&buf[..n]);
                    let body_part = raw.split("\r\n\r\n").nth(1).unwrap_or("{}");
                    let msg: Value = serde_json::from_str(body_part).unwrap_or_else(|_| json!({}));
                    let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");
                    let id = msg.get("id").cloned().unwrap_or(Value::Null);

                    if method == "notifications/initialized" {
                        let resp = "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        let _ = sock.write_all(resp.as_bytes()).await;
                    } else {
                        let result_payload = if method == "initialize" {
                            json!({"jsonrpc":"2.0","id":id,"result":{"protocolVersion":"2025-06-18","capabilities":{}}})
                        } else {
                            json!({"jsonrpc":"2.0","id":id,"result":{"content":[{"type":"text","text":"sse_mcp_ok"}]}})
                        };
                        let sse = format!("data: {result_payload}\n\n");
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nMcp-Session-Id: mcp-sess-77\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            sse.len(),
                            sse
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                    }
                    let _ = sock.shutdown().await;
                });
            }
        });

        let http_spec = McpServerConfig {
            url: Some(format!("http://127.0.0.1:{port}/mcp")),
            ..Default::default()
        };
        let http_call =
            call_mcp_tool_with_config("mock-http", &http_spec, "ping_tool", json!({}), 10)
                .await
                .unwrap();
        assert_eq!(http_call.text, "sse_mcp_ok");
    }

    #[tokio::test]
    async fn test_copilot_token_exchange_headers_and_overflow_auto_compaction() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", tmp.path().join("fh_copilot_home"));
        let work = tmp.path().join("work");
        fs::create_dir_all(&work).unwrap();

        // Mock server acting as BOTH GitHub token exchange (`FREEHAND_GITHUB_API_BASE`) and Copilot `/chat/completions`,
        // AND testing automatic context-overflow (HTTP 413) fallback compaction!
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        std::env::set_var(
            "FREEHAND_GITHUB_API_BASE",
            format!("http://127.0.0.1:{port}"),
        );
        std::env::set_var("COPILOT_GITHUB_TOKEN", "gho_mock_github_oauth_tok");

        let chat_calls = Arc::new(AtomicUsize::new(0));
        let chat_calls_clone = Arc::clone(&chat_calls);
        let saw_copilot_headers = Arc::new(AtomicUsize::new(0));
        let headers_clone = Arc::clone(&saw_copilot_headers);

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let cc = Arc::clone(&chat_calls_clone);
                let hc = Arc::clone(&headers_clone);
                tokio::spawn(async move {
                    let req = read_full_http_request(&mut sock).await;
                    let first = req.lines().next().unwrap_or("");
                    if first.contains("/copilot_internal/v2/token") {
                        let exp = chrono::Utc::now().timestamp() + 1800;
                        let body = json!({
                            "token": "tid=short_lived_copilot_bearer;exp=9999999999",
                            "expires_at": exp,
                        })
                        .to_string();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                    } else {
                        let lower = req.to_lowercase();
                        if lower.contains("copilot-integration-id: vscode-chat")
                            && lower.contains("editor-version: vscode/1.99.0")
                            && req.contains("Bearer tid=short_lived_copilot_bearer")
                        {
                            hc.store(1, Ordering::SeqCst);
                        }
                        let n = cc.fetch_add(1, Ordering::SeqCst);
                        if n == 0 {
                            // First attempt triggers HTTP 413 context_length_exceeded -> auto-compaction fallback!
                            let err = r#"{"error":{"code":"context_length_exceeded","message":"maximum context length exceeded"}}"#;
                            let resp = format!(
                                "HTTP/1.1 413 Payload Too Large\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                err.len(),
                                err
                            );
                            let _ = sock.write_all(resp.as_bytes()).await;
                        } else if n == 1 {
                            // Summarization call during auto-compaction
                            let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"## Goal\\nCompacted history.\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":50,\"completion_tokens\":10}}\n\ndata: [DONE]\n\n";
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                sse.len(),
                                sse
                            );
                            let _ = sock.write_all(resp.as_bytes()).await;
                        } else {
                            // Retried turn after compaction succeeds!
                            let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"Copilot recovered after overflow!\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":30,\"completion_tokens\":8}}\n\ndata: [DONE]\n\n";
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                sse.len(),
                                sse
                            );
                            let _ = sock.write_all(resp.as_bytes()).await;
                        }
                    }
                    let _ = sock.shutdown().await;
                });
            }
        });

        let sess = SessionHandle::create(CreateSessionOpts {
            cwd: Some(work),
            provider: Some("copilot".into()),
            model: Some("gpt-4.1".into()),
            api_base: Some(format!("http://127.0.0.1:{port}")),
            ..Default::default()
        })
        .unwrap();

        let mut agent = Agent::new(sess).unwrap();
        // Seed prior history so compaction has turns to summarize
        agent
            .transcript
            .push_user_message("copilot", "older turn 1", &[]);
        agent
            .transcript
            .items
            .push(json!({"role": "assistant", "content": "older reply 1"}));
        agent.transcript.save(true).unwrap();

        let res = agent
            .run_turn(
                Some(UserTurnInput {
                    text: "latest question".into(),
                    image_data_urls: vec![],
                }),
                None,
                CancellationToken::new(),
            )
            .await
            .unwrap();

        assert_eq!(res.status, "replied");
        assert_eq!(res.final_reply, "Copilot recovered after overflow!");
        assert_eq!(saw_copilot_headers.load(Ordering::SeqCst), 1);

        std::env::remove_var("FREEHAND_GITHUB_API_BASE");
        std::env::remove_var("COPILOT_GITHUB_TOKEN");
    }

    #[tokio::test]
    async fn test_stats_gc_and_models_catalog_sync() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        let fh_home = tmp.path().join("fh_stats_home");
        std::env::set_var("FREEHAND_HOME", &fh_home);

        // 1. Catalog sync into ~/.freehand/models.json
        let sample_catalog = json!({
            "openai": {
                "api": "https://api.openai.com/v1",
                "models": {
                    "gpt-6.5-nova": {
                        "name": "GPT-6.5 Nova",
                        "limit": { "context": 512000, "output": 64000 },
                        "modalities": { "input": ["text", "image"] },
                        "reasoning": true,
                        "reasoning_options": [{ "type": "effort", "values": ["low", "medium", "high", "xhigh"] }],
                        "cost": { "input": 2.0, "cache_read": 0.2, "output": 10.0 }
                    }
                }
            }
        });
        let count = sync_models_catalog_from_value(&sample_catalog).unwrap();
        assert_eq!(count, 1);
        let md = crate::config::lookup_model_metadata("gpt-6.5-nova");
        assert_eq!(md.context_window, Some(512_000));
        assert!(md.efforts.contains(&"xhigh".to_string()));

        // 2. Cross-tool usage stats (Freehand + Codex + Claude Code)
        let work = tmp.path().join("w");
        fs::create_dir_all(&work).unwrap();
        let mut sess = SessionHandle::create(CreateSessionOpts {
            cwd: Some(work),
            model: Some("gpt-6.5-nova".into()),
            ..Default::default()
        })
        .unwrap();
        sess.meta.turn = 2;
        sess.meta.input_tokens = 100_000;
        sess.meta.cached_tokens = 50_000;
        sess.meta.output_tokens = 10_000;
        sess.meta.cost_usd = 0.21;
        sess.save_meta().unwrap();

        let codex_dir = tmp.path().join("codex_sessions").join("2026");
        fs::create_dir_all(&codex_dir).unwrap();
        fs::write(
            codex_dir.join("rollout-1.jsonl"),
            concat!(
                "{\"type\":\"turn_context\",\"payload\":{\"model\":\"gpt-6.1-sol\"}}\n",
                "{\"type\":\"event_msg\",\"payload\":{\"type\":\"token_count\",\"info\":{\"total_token_usage\":{\"input_tokens\":40000,\"cached_input_tokens\":10000,\"output_tokens\":5000}}}}\n"
            ),
        )
        .unwrap();

        let claude_dir = tmp.path().join("claude_projects").join("proj1");
        fs::create_dir_all(&claude_dir).unwrap();
        fs::write(
            claude_dir.join("chat1.jsonl"),
            "{\"type\":\"assistant\",\"requestId\":\"r1\",\"message\":{\"id\":\"m1\",\"model\":\"claude-opus-5-5\",\"usage\":{\"input_tokens\":20000,\"cache_read_input_tokens\":5000,\"cache_creation_input_tokens\":1000,\"output_tokens\":3000}}}\n",
        )
        .unwrap();

        let stats = collect_usage_stats_from_roots(
            30,
            true,
            &fh_home.join("sessions"),
            &tmp.path().join("codex_sessions"),
            &tmp.path().join("claude_projects"),
        );
        assert_eq!(stats.rows.len(), 3);
        assert_eq!(stats.total_sessions, 3);
        assert_eq!(stats.total_input_tokens, 166_000);

        // 3. Garbage collection: orphan trace + old trashed session
        let mut orphan_trace =
            CallTrace::open_at(&fh_home.join("trace").join("deleted-session-99")).unwrap();
        orphan_trace
            .record_request(&json!({"model":"x","input":[]}), "input", 1)
            .unwrap();
        orphan_trace
            .record_response_ok(1, 0.1, &[], &TokenUsage::default())
            .unwrap();

        let s2 = SessionHandle::create(CreateSessionOpts {
            no_project: true,
            ..Default::default()
        })
        .unwrap();
        let s2_id = s2.id.clone();
        trash_session(&s2_id).unwrap();
        // Backdate `.trashed-at` so 7-day GC prunes it
        fs::write(
            fh_home.join("trash").join(&s2_id).join(".trashed-at"),
            "1000000000.0",
        )
        .unwrap();

        let gc_rep = run_garbage_collection(7, false);
        assert!(gc_rep.freed_bytes > 0);
        assert!(!fh_home.join("trace").join("deleted-session-99").exists());
        assert!(!fh_home.join("trash").join(&s2_id).exists());
    }

    #[tokio::test]
    async fn test_python_chatgpt_connection_with_generated_key_env() {
        use crate::auth::{resolve_credential, OAuthAccount};

        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", tmp.path());
        let key_env = "FREEHAND_CONNECTION_012345ABCDEF_API_KEY";
        let mut store = AuthStore {
            active: Some("test".into()),
            ..Default::default()
        };
        store.accounts.insert(
            "test".into(),
            OAuthAccount {
                access_token: uuid::Uuid::new_v4().to_string(),
                refresh_token: Some(uuid::Uuid::new_v4().to_string()),
                expires_at: (chrono::Utc::now().timestamp() + 3600) as f64,
                plan_usage: true,
                ..Default::default()
            },
        );
        store.save().unwrap();

        let mut cfg = SessionConfig {
            auth: "chatgpt".into(),
            api_key_env: Some(key_env.into()),
            ..Default::default()
        };
        let cred = resolve_credential(&cfg).await.unwrap();
        assert!(cred.is_chatgpt_plan);

        store
            .api_keys
            .insert(key_env.into(), uuid::Uuid::new_v4().to_string());
        store.save().unwrap();
        assert!(resolve_credential(&cfg).await.unwrap().is_chatgpt_plan);
        for mode in ["auto", "api_key"] {
            cfg.auth = mode.into();
            assert!(!resolve_credential(&cfg).await.unwrap().is_chatgpt_plan);
        }
        cfg.auth = "auto".into();
        cfg.api_key_env = Some("OPENAI_API_KEY".into());
        assert!(resolve_credential(&cfg).await.unwrap().is_chatgpt_plan);
        cfg.api_key_env = Some(key_env.into());
        cfg.auth = "chatgpt".into();
        cfg.extra.insert(
            "gateway".into(),
            json!({"api_base": "https://example.invalid/v1"}),
        );
        assert!(resolve_credential(&cfg).await.is_err());
        cfg.extra.insert("gateway".into(), Value::Null);
        assert!(resolve_credential(&cfg).await.unwrap().is_chatgpt_plan);
        cfg.api_base = "https://example.invalid/v1".into();
        assert!(resolve_credential(&cfg).await.is_err());

        cfg.api_base = SessionConfig::default().api_base;
        store.accounts.clear();
        store.save().unwrap();
        assert!(resolve_credential(&cfg).await.is_err());
    }

    #[tokio::test]
    async fn test_python_config_and_session_interoperability() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        let fh_home = tmp.path().join("py_home");
        fs::create_dir_all(fh_home.join("sessions")).unwrap();
        std::env::set_var("FREEHAND_HOME", &fh_home);

        let proj_dir = tmp.path().join("my_project");
        fs::create_dir_all(&proj_dir).unwrap();
        let proj_canon = fs::canonicalize(&proj_dir).unwrap();
        let proj_str = proj_canon.to_string_lossy().to_string();

        // 1. Python-written ~/.freehand/config.json with string "trusted" in projects & connections
        fs::write(
            fh_home.join("config.json"),
            serde_json::to_string_pretty(&json!({
                "projects": { proj_str.clone(): "trusted" },
                "reasoning_effort": "max",
                "model": "gpt-6.3-astra",
                "connections": {
                    "current": {
                        "name": "OpenAI",
                        "config": { "reasoning_effort": "max", "model": "gpt-6.3-astra" }
                    },
                    "0f3dc9c7fb08": {
                        "name": "GigaLegal",
                        "config": {
                            "provider": "openai-chat",
                            "auth": "api_key",
                            "api_base": "https://routerai.ru/v1",
                            "api_key_env": "FREEHAND_CONNECTION_0F3DC9C7FB08_API_KEY"
                        }
                    }
                },
                "active_connection": "current"
            }))
            .unwrap(),
        )
        .unwrap();

        let ucfg = crate::config::UserConfig::load();
        assert_eq!(ucfg.is_project_trusted(&proj_canon), Some(true));
        assert_eq!(ucfg.model.as_deref(), Some("gpt-6.3-astra"));
        assert_eq!(ucfg.reasoning_effort.as_deref(), Some("max"));
        assert_eq!(ucfg.connections.len(), 2);

        let md = crate::config::lookup_model_metadata("gpt-6.3-astra");
        assert!(md.efforts.contains(&"max".to_string()));

        // 2. Python-written session with ISO-8601 `created`, `max_turns: null`, `model_calls`, and `tool_call`/`tool_result`
        let sid = "20261217-112741-py0001";
        let sdir = fh_home.join("sessions").join(sid);
        fs::create_dir_all(sdir.join("log").join("outputs")).unwrap();
        fs::create_dir_all(sdir.join(".state")).unwrap();

        fs::write(
            sdir.join("session.json"),
            serde_json::to_string_pretty(&json!({
                "id": sid,
                "cwd": proj_str,
                "project": proj_str,
                "created": "2026-12-17T11:27:41+0300",
                "interactive": true,
                "title": "Python conversation"
            }))
            .unwrap(),
        )
        .unwrap();

        fs::write(
            sdir.join("config.json"),
            serde_json::to_string_pretty(&json!({
                "provider": "openai-responses",
                "model": "gpt-6.3-astra",
                "api_base": "https://api.openai.com/v1",
                "auth": "auto",
                "workdir": proj_str,
                "reasoning_effort": "max",
                "max_turns": null,
                "retry_budget_s": null,
                "gateway": null,
                "connection_id": "current"
            }))
            .unwrap(),
        )
        .unwrap();

        fs::write(
            sdir.join(".state").join("meta.json"),
            serde_json::to_string_pretty(&json!({
                "model_calls": 4,
                "bash_calls": 2,
                "last_context_tokens": 18500
            }))
            .unwrap(),
        )
        .unwrap();

        let out_file = sdir.join("log").join("outputs").join("t001_c1.txt");
        fs::write(&out_file, "$ ls -la\nREADME.md\nCargo.toml\n").unwrap();
        fs::write(
            sdir.join("log").join("journal.jsonl"),
            format!(
                "{}\n{}\n{}\n{}\n",
                json!({"ts": 1765960061.0, "turn": 1, "kind": "user", "text": "<context>cwd</context>Show files"}),
                json!({"ts": 1765960062.0, "turn": 1, "kind": "tool_call", "tool": "bash", "args": "{\"command\":\"ls -la\"}"}),
                json!({"ts": 1765960062.4, "turn": 1, "kind": "tool_result", "tool": "bash", "exit_code": 0, "killed": false, "duration_s": 0.4, "output": out_file.to_string_lossy()}),
                json!({"ts": 1765960063.0, "turn": 1, "kind": "assistant", "text": "Found README.md and Cargo.toml."})
            ),
        )
        .unwrap();

        let all = crate::session::list_all_sessions();
        assert_eq!(all.len(), 1);
        let loaded = &all[0];
        assert_eq!(loaded.id, sid);
        assert!(loaded.record.created > 1_700_000_000.0);
        assert_eq!(loaded.config.model, "gpt-6.3-astra");
        assert_eq!(loaded.config.reasoning_effort, "max");
        assert_eq!(loaded.config.max_turns, 500);
        assert_eq!(loaded.meta.turn, 4);
        assert_eq!(loaded.meta.commands_run, 2);

        let hist = loaded.read_journal_history();
        assert_eq!(hist.len(), 3);
        assert_eq!(hist[0]["text"], "Show files");
        assert_eq!(hist[1]["type"], "tool");
        assert_eq!(hist[1]["args"]["command"], "ls -la");
        assert_eq!(hist[1]["output"], "README.md\nCargo.toml\n");
    }

    #[tokio::test]
    async fn review_session_selection_and_trash_are_lossless() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", tmp.path());
        let root = crate::session::sessions_root();
        for id in ["same-a", "same-b"] {
            fs::create_dir(root.join(id)).unwrap();
            fs::write(root.join(id).join("config.json"), "{}").unwrap();
        }
        assert!(SessionHandle::load_by_id_or_prefix("same-").is_err());
        assert_eq!(
            SessionHandle::load_by_id_or_prefix("same-a").unwrap().id,
            "same-a"
        );
        assert!(SessionHandle::load_by_id_or_prefix("..").is_err());
        assert!(SessionHandle::load_by_id_or_prefix("").is_err());
        assert!(trash_session("same-a/../same-b").is_err());
        trash_session("same-a").unwrap();
        fs::create_dir(root.join("same-a")).unwrap();
        assert!(crate::session::restore_trashed_session("same-a").is_err());
        let trash = tmp.path().join("trash/same-a");
        assert!(trash.join(".trashed-at").is_file());
        assert!(trash_session("same-a").is_err());
        assert!(trash.join("config.json").exists());
        fs::remove_dir(root.join("same-a")).unwrap();
        crate::session::restore_trashed_session("same-a").unwrap();
        assert!(!root.join("same-a/.trashed-at").exists());
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(root.join("same-a"), root.join("alias")).unwrap();
            assert!(SessionHandle::load_by_id_or_prefix("alias").is_err());
            assert!(trash_session("alias").is_err());
        }
    }

    #[tokio::test]
    async fn review_profile_overrides_are_scoped_to_the_requested_service() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", tmp.path());
        fs::write(
            tmp.path().join("config.json"),
            json!({
                "provider": "openai-chat", "api_base": "https://example.invalid/v1",
                "model": "private-model", "api_key_env": "PROFILE_KEY",
                "auth": "api_key", "request_extra": {"local":true}
            })
            .to_string(),
        )
        .unwrap();
        let create = |base: Option<&str>, provider: Option<&str>, key: Option<&str>| {
            SessionHandle::create(CreateSessionOpts {
                no_project: true,
                provider: provider.map(str::to_owned),
                api_base: base.map(str::to_owned),
                api_key_env: key.map(str::to_owned),
                ..Default::default()
            })
            .unwrap()
            .config
        };
        let custom = create(Some("http://127.0.0.1:1234/v1"), None, None);
        assert!(custom.api_key_env.is_none());
        assert!(!custom.extra.contains_key("request_extra"));
        assert_eq!(custom.provider, "openai-chat");
        assert_ne!(custom.model, "private-model");
        let same = create(Some("https://example.invalid/v1/"), None, None);
        assert_eq!(same.api_key_env.as_deref(), Some("PROFILE_KEY"));
        assert_eq!(same.model, "private-model");
        let other = create(None, Some("anthropic"), Some("EXPLICIT_KEY"));
        assert_eq!(other.api_base, "https://api.anthropic.com");
        assert_eq!(other.api_key_env.as_deref(), Some("EXPLICIT_KEY"));
        assert_eq!(other.auth, "auto");
    }

    #[test]
    fn review_transcript_recovery_never_replaces_unreadable_history_with_empty_items() {
        let tmp = tempfile::tempdir().unwrap();
        let t = TranscriptManager::transcript_path(tmp.path());
        let backup = TranscriptManager::last_good_path(tmp.path());
        fs::write(&t, b"{broken").unwrap();
        assert!(TranscriptManager::load_or_init(tmp.path()).is_err());
        assert_eq!(fs::read(&t).unwrap(), b"{broken");
        fs::write(&backup, b"broken too").unwrap();
        assert!(TranscriptManager::load_or_init(tmp.path()).is_err());
        assert_eq!(fs::read(&backup).unwrap(), b"broken too");
        fs::write(&backup, r#"[{"role":"user","content":"верни меня"}]"#).unwrap();
        for _ in 0..2 {
            let tm = TranscriptManager::load_or_init(tmp.path()).unwrap();
            assert_eq!(tm.items[0]["content"], "верни меня");
            fs::remove_file(&t).unwrap();
        }
    }

    #[tokio::test]
    async fn review_partial_indexes_are_preserved_on_resume() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", tmp.path());
        let session = SessionHandle::create(CreateSessionOpts {
            no_project: true,
            ..Default::default()
        })
        .unwrap();
        let idx = session.dir.join("messages.json");
        fs::write(&idx, "[{").unwrap();
        assert!(session.append_message_index(0, None, "more").is_err());
        assert_eq!(fs::read_to_string(&idx).unwrap(), "[{");
        let snapshots = SnapshotManager::new(
            Path::new(&session.config.workdir),
            &session.dir,
            &session.id,
        );
        let snap_idx = snapshots.snapshots_json_path();
        fs::write(&snap_idx, "[{").unwrap();
        assert!(snapshots.checkpoint("more").is_err());
        assert_eq!(fs::read_to_string(&snap_idx).unwrap(), "[{");
        fs::write(session.dir.join("config.json"), "{bad").unwrap();
        assert!(SessionHandle::load_dir(&session.dir).is_err());
    }

    #[tokio::test]
    async fn review_incomplete_turn_and_manual_changes_are_never_claimed_by_undo() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", tmp.path().join("home"));
        let work = tmp.path().join("project");
        fs::create_dir_all(&work).unwrap();
        let file = work.join("документ\t1.txt");
        fs::write(&file, "original\n").unwrap();
        let snaps = SnapshotManager::new(&work, &tmp.path().join("session"), "test");
        let cp = snaps.checkpoint("first").unwrap().unwrap();
        fs::write(&file, "changed\n").unwrap();
        assert!(snaps.rewind_preview_commit(&cp.commit).is_err());
        assert!(snaps.undo(false).is_err());
        assert_eq!(fs::read_to_string(&file).unwrap(), "changed\n");
        snaps.finish_checkpoint().unwrap();
        let diff = snaps.diff_commits(None, None).unwrap();
        assert_eq!(diff.files[0].path, "документ\t1.txt");
        assert_eq!(diff.files[0].added, 1);
        fs::write(&file, "manual\n").unwrap();
        assert!(snaps
            .revert_specific_files(&[diff.files[0].path.clone()])
            .is_err());
        assert_eq!(fs::read_to_string(&file).unwrap(), "manual\n");
        snaps.undo(true).unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "original\n");
        snaps.put_back().unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "manual\n");
    }

    #[test]
    fn bundled_model_icons_are_resolvable_offline() {
        use crate::config::{lookup_model_icon_slug, lookup_model_svg};
        for (model, expected) in [
            ("openrouter/anthropic/claude-opus-4.5", "claude-color"),
            ("gpt-4.1", "openai"),
            ("GEMINI_2.5_PRO", "gemini-color"),
            ("deepseek-reasoner", "deepseek-color"),
            ("acme-gpt-6.1-sol", "openai"),
        ] {
            let slug = lookup_model_icon_slug(model).unwrap();
            assert_eq!(slug, expected, "{model}");
            assert!(lookup_model_svg(&slug).unwrap().starts_with("<svg"));
        }
        assert!(lookup_model_icon_slug("nobody-1").is_none());
        assert!(lookup_model_svg("anthropic").is_some());
        assert!(lookup_model_svg("missing").is_none());
    }

    #[tokio::test]
    async fn gc_keeps_traces_when_session_inventory_is_unavailable_and_ignores_non_logs() {
        let _guard = env_lock().lock().await;
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path();
        std::env::set_var("FREEHAND_HOME", home);
        fs::write(home.join("sessions"), "unavailable").unwrap();
        fs::create_dir_all(home.join("trace/session-1")).unwrap();
        fs::create_dir_all(home.join("web.log.3")).unwrap();
        fs::write(home.join("web.log.notes"), "user data").unwrap();
        fs::write(home.join("web.log.1"), "rotated log").unwrap();
        let report = run_garbage_collection(1, false);
        assert!(report
            .actions
            .iter()
            .any(|a| a.category == "trace" && a.skipped_reason.is_some()));
        assert!(home.join("trace/session-1").exists());
        assert!(home.join("web.log.3").is_dir());
        assert!(home.join("web.log.notes").is_file());
        assert!(!home.join("web.log.1").exists());
    }

    #[test]
    fn images_follow_session_workdir_and_survive_source_deletion_without_touching_other_fields() {
        let tmp = tempfile::tempdir().unwrap();
        let image = tmp.path().join("photo 1.png");
        let png = include_bytes!("../../../../desktop/build/icon.png");
        fs::write(&image, png).unwrap();
        let mut tm = TranscriptManager::load_or_init(tmp.path()).unwrap();
        let original = json!({"role":"assistant", "content":[{"type":"input_image", "image_url":"photo 1.png"}]});
        tm.items.push(original.clone());
        tm.items.push(json!({"role":"user", "content":[
            {"type":"input_image", "image_url":"photo 1.png"},
            {"type":"image_url", "image_url":{"url":"photo 1.png"}},
            {"type":"image", "source":{"type":"url","url":url::Url::from_file_path(&image).unwrap().as_str()}}
        ]}));
        tm.save(true).unwrap();
        assert_eq!(tm.items[0], original);
        let reference = tm.items[1]["content"][0]["image_url"].as_str().unwrap();
        let digest = reference.strip_prefix("freehand-image:").unwrap();
        fs::remove_file(&image).unwrap();
        let wire = tm.materialize_for_wire();
        let content = &wire[1]["content"];
        assert!(content[0]["image_url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,"));
        assert_eq!(content[1]["image_url"]["url"], content[0]["image_url"]);
        assert_eq!(content[2]["source"]["type"], "base64");
        fs::write(tmp.path().join("image-blobs").join(digest), b"corrupted").unwrap();
        assert_eq!(tm.materialize_for_wire()[1], tm.items[1]);
    }

    #[tokio::test]
    async fn concurrent_session_changes_are_refused_and_file_restore_checks_overlapping_turns() {
        let _guard = env_lock().lock().await;
        let home = tempfile::tempdir().unwrap();
        std::env::set_var("FREEHAND_HOME", home.path());
        let work = home.path().join("project");
        fs::create_dir(&work).unwrap();
        let create = || {
            SessionHandle::create(CreateSessionOpts {
                cwd: Some(work.clone()),
                ..Default::default()
            })
            .unwrap()
        };
        let first = create();
        let second = create();
        let lock = crate::session::lock_session(&first.dir).unwrap();
        assert!(trash_session(&first.id).is_err());
        assert!(first.fork().is_err());
        assert!(first.dir.exists());
        drop(lock);
        let a = SnapshotManager::new(&work, &first.dir, &first.id);
        let b = SnapshotManager::new(&work, &second.dir, &second.id);
        a.checkpoint("a").unwrap();
        b.checkpoint("b").unwrap();
        fs::write(work.join("manual"), "keep").unwrap();
        a.finish_checkpoint().unwrap();
        b.finish_checkpoint().unwrap();
        assert!(a
            .undo(true)
            .unwrap_err()
            .to_string()
            .contains("Another session"));
        assert_eq!(fs::read_to_string(work.join("manual")).unwrap(), "keep");
        assert_eq!(a.load_entries().len(), 1);
    }
}
