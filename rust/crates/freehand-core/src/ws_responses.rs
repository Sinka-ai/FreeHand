use crate::auth::ResolvedCredential;
use crate::config::SessionConfig;
use crate::providers::{
    build_openai_responses_payload, finalize_openai_responses_items, ProviderError,
    ProviderTurnOutput, StreamDelta, TokenUsage,
};
use crate::VERSION;
use anyhow::{bail, Result};
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::tungstenite::{Error as WsError, Message};
use tokio_util::sync::CancellationToken;
use url::Url;

/// Converts an HTTP(S) or WS(S) `api_base` into a `ws://` or `wss://.../responses` endpoint URL.
pub fn http_to_ws_responses_url(api_base: &str) -> Result<String> {
    let trimmed = api_base.trim().trim_end_matches('/');
    let endpoint = if trimmed.ends_with("/responses") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/responses")
    };
    if endpoint.starts_with("wss://") || endpoint.starts_with("ws://") {
        return Ok(endpoint);
    }
    if let Some(rest) = endpoint.strip_prefix("https://") {
        return Ok(format!("wss://{rest}"));
    }
    if let Some(rest) = endpoint.strip_prefix("http://") {
        return Ok(format!("ws://{rest}"));
    }
    bail!("unsupported scheme in api_base for WebSocket Responses: {api_base}");
}

/// Determines whether this `openai-responses` call should attempt WebSocket transport first.
pub fn should_use_ws_responses(
    cfg: &SessionConfig,
    has_steer_rx: bool,
    ws_disabled_for_session: bool,
) -> bool {
    if ws_disabled_for_session {
        return false;
    }
    if cfg.api_base.starts_with("ws://") || cfg.api_base.starts_with("wss://") {
        return true;
    }
    match cfg.extra.get("mid_turn_steering") {
        Some(Value::Bool(false)) => return false,
        Some(Value::String(s))
            if s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false") =>
        {
            return false;
        }
        Some(Value::Bool(true)) => return true,
        Some(Value::String(s))
            if s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true") =>
        {
            return true;
        }
        _ => {}
    }
    if !has_steer_rx {
        return false;
    }
    let host = Url::parse(&cfg.api_base)
        .ok()
        .and_then(|u| u.host_str().map(|h| h.to_lowercase()))
        .unwrap_or_default();
    let slug = cfg
        .model
        .rsplit('/')
        .next()
        .unwrap_or(&cfg.model)
        .to_lowercase();
    let is_gpt6_or_newer = slug
        .strip_prefix("gpt-")
        .and_then(|rest| {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            digits.parse::<u32>().ok()
        })
        .map(|major| major >= 6)
        .unwrap_or(false);
    host == "api.openai.com" && is_gpt6_or_newer
}

pub enum WsConnectAttempt {
    Success(ProviderTurnOutput),
    /// Connect or WebSocket upgrade failed in a way that warrants graceful HTTPS SSE fallback.
    FallbackToHttp {
        message: String,
        detail: String,
    },
    /// Fatal or retryable API status (401, 429, 5xx) or post-stream error.
    Fatal(ProviderError),
}

async fn next_steer_msg(rx_opt: &mut Option<&mut mpsc::UnboundedReceiver<String>>) -> String {
    match rx_opt {
        Some(rx) => match rx.recv().await {
            Some(msg) => msg,
            None => std::future::pending().await,
        },
        None => std::future::pending().await,
    }
}

/// Executes an OpenAI Responses turn over `wss://.../responses` (or `ws://`), sending `response.create`
/// and forwarding live mid-turn user steer messages (`response.steer`) from `steer_rx`.
#[allow(clippy::too_many_arguments)]
pub async fn try_openai_responses_ws(
    cfg: &SessionConfig,
    cred: &ResolvedCredential,
    system_prompt: &str,
    wire_items: &[Value],
    tool_spec: &Value,
    session_id: &str,
    delta_tx: &mpsc::UnboundedSender<StreamDelta>,
    mut steer_rx: Option<&mut mpsc::UnboundedReceiver<String>>,
    cancel: &CancellationToken,
) -> WsConnectAttempt {
    let ws_url = match http_to_ws_responses_url(&cfg.api_base) {
        Ok(u) => u,
        Err(e) => {
            return WsConnectAttempt::FallbackToHttp {
                message: "WebSocket URL unsupported; falling back to HTTPS SSE.".into(),
                detail: e.to_string(),
            };
        }
    };

    let mut req = match ws_url.as_str().into_client_request() {
        Ok(r) => r,
        Err(e) => {
            return WsConnectAttempt::FallbackToHttp {
                message: "WebSocket request invalid; falling back to HTTPS SSE.".into(),
                detail: e.to_string(),
            };
        }
    };

    {
        let headers = req.headers_mut();
        if let Ok(ua) = HeaderValue::from_str(&format!("freehand-rs/{VERSION}")) {
            headers.insert("User-Agent", ua);
        }
        if let Ok(sid) = HeaderValue::from_str(session_id) {
            headers.insert("session_id", sid);
        }
        if !cred.token.is_empty() {
            if let Ok(auth) = HeaderValue::from_str(&format!("Bearer {}", cred.token)) {
                headers.insert("Authorization", auth);
            }
        }
    }

    let connect_fut = tokio_tungstenite::connect_async_with_config(req, None, false);
    let ws_res = tokio::select! {
        r = tokio::time::timeout(Duration::from_secs(15), connect_fut) => r,
        _ = cancel.cancelled() => return WsConnectAttempt::Fatal(ProviderError::Cancelled),
    };

    let (mut ws_stream, _resp) = match ws_res {
        Err(_) => {
            return WsConnectAttempt::FallbackToHttp {
                message: "WebSocket handshake timed out; falling back to HTTPS SSE.".into(),
                detail: format!("timed out connecting to {ws_url}"),
            };
        }
        Ok(Err(WsError::Http(http_resp))) => {
            let code = http_resp.status().as_u16();
            let body_str = http_resp
                .body()
                .as_ref()
                .map(|b| String::from_utf8_lossy(b).to_string())
                .unwrap_or_default();
            if code == 401 || code == 429 || code >= 500 {
                return WsConnectAttempt::Fatal(ProviderError::Http {
                    status: code,
                    body: body_str,
                    retryable: code == 429 || code >= 500,
                });
            }
            return WsConnectAttempt::FallbackToHttp {
                message: format!(
                    "WebSocket mode refused (HTTP {code}); falling back to HTTPS SSE."
                ),
                detail: body_str,
            };
        }
        Ok(Err(other_err)) => {
            return WsConnectAttempt::FallbackToHttp {
                message: "WebSocket connection failed; falling back to HTTPS SSE.".into(),
                detail: other_err.to_string(),
            };
        }
        Ok(Ok(pair)) => pair,
    };

    let mut create_payload =
        build_openai_responses_payload(cfg, cred, system_prompt, wire_items, tool_spec);
    if let Some(obj) = create_payload.as_object_mut() {
        obj.remove("stream");
        obj.remove("background");
        obj.insert("type".into(), json!("response.create"));
    }

    let create_text = match serde_json::to_string(&create_payload) {
        Ok(s) => s,
        Err(e) => return WsConnectAttempt::Fatal(ProviderError::Transport(e.to_string())),
    };

    if let Err(e) = ws_stream.send(Message::Text(create_text.into())).await {
        return WsConnectAttempt::FallbackToHttp {
            message: "WebSocket closed before sending request; falling back to HTTPS SSE.".into(),
            detail: e.to_string(),
        };
    }

    let mut current_response_id: Option<String> = None;
    let mut early_steers: VecDeque<String> = VecDeque::new();
    let mut pending_steers: VecDeque<String> = VecDeque::new();
    let mut accepted_steers: VecDeque<String> = VecDeque::new();

    let mut chained_output_items: Vec<Value> = Vec::new();
    let mut current_items_by_idx: BTreeMap<usize, Value> = BTreeMap::new();
    let mut assistant_text = String::new();
    let mut reasoning_text = String::new();
    let mut total_usage = TokenUsage::default();
    let mut streaming = true;

    loop {
        tokio::select! {
            _ = cancel.cancelled() => {
                let _ = ws_stream.close(None).await;
                return WsConnectAttempt::Fatal(ProviderError::Cancelled);
            }
            steer_msg = next_steer_msg(&mut steer_rx) => {
                if steer_msg.trim().is_empty() {
                    continue;
                }
                if let Some(ref rid) = current_response_id {
                    let frame = json!({
                        "type": "response.steer",
                        "previous_response_id": rid,
                        "input": steer_msg,
                    });
                    if let Ok(txt) = serde_json::to_string(&frame) {
                        if ws_stream.send(Message::Text(txt.into())).await.is_ok() {
                            pending_steers.push_back(steer_msg);
                        }
                    }
                } else {
                    early_steers.push_back(steer_msg);
                }
            }
            frame_opt = ws_stream.next() => {
                let Some(frame_res) = frame_opt else {
                    return WsConnectAttempt::Fatal(ProviderError::Transport(
                        "WebSocket closed before response completed".into()
                    ));
                };
                let msg = match frame_res {
                    Ok(m) => m,
                    Err(e) => {
                        return WsConnectAttempt::Fatal(ProviderError::Transport(format!(
                            "WebSocket stream error: {e}"
                        )));
                    }
                };
                match msg {
                    Message::Ping(payload) => {
                        let _ = ws_stream.send(Message::Pong(payload)).await;
                    }
                    Message::Pong(_) => {}
                    Message::Close(_) => {
                        return WsConnectAttempt::Fatal(ProviderError::Transport(
                            "WebSocket closed by server before response completed".into()
                        ));
                    }
                    Message::Text(txt) => {
                        let Ok(ev) = serde_json::from_str::<Value>(&txt) else {
                            continue;
                        };
                        let ev_type = ev.get("type").and_then(|t| t.as_str()).unwrap_or("");
                        let mut ended = false;

                        match ev_type {
                            "response.steer.accepted" => {
                                if let Some(s) = pending_steers.pop_front() {
                                    accepted_steers.push_back(s);
                                }
                            }
                            "response.steer.failed" => {
                                let _ = pending_steers.pop_front();
                            }
                            "response.created" => {
                                if current_response_id.is_some() {
                                    while let Some(steered_text) = accepted_steers.pop_front() {
                                        chained_output_items.push(json!({
                                            "type": "message",
                                            "role": "user",
                                            "content": [{ "type": "input_text", "text": steered_text }]
                                        }));
                                    }
                                }
                                current_response_id = ev
                                    .get("response")
                                    .and_then(|r| r.get("id"))
                                    .and_then(|i| i.as_str())
                                    .map(|s| s.to_string());
                                current_items_by_idx.clear();
                                streaming = true;

                                if let Some(ref rid) = current_response_id {
                                    while let Some(early) = early_steers.pop_front() {
                                        let frame = json!({
                                            "type": "response.steer",
                                            "previous_response_id": rid,
                                            "input": early,
                                        });
                                        if let Ok(ftxt) = serde_json::to_string(&frame) {
                                            if ws_stream.send(Message::Text(ftxt.into())).await.is_ok() {
                                                pending_steers.push_back(early);
                                            }
                                        }
                                    }
                                }
                            }
                            "response.output_text.delta" => {
                                if let Some(d) = ev.get("delta").and_then(|d| d.as_str()) {
                                    assistant_text.push_str(d);
                                    let _ = delta_tx.send(StreamDelta::Text(d.to_string()));
                                }
                            }
                            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                                if let Some(d) = ev.get("delta").and_then(|d| d.as_str()) {
                                    reasoning_text.push_str(d);
                                    let _ = delta_tx.send(StreamDelta::Reasoning(d.to_string()));
                                }
                            }
                            "response.output_item.done" => {
                                let idx = ev
                                    .get("output_index")
                                    .and_then(|i| i.as_u64())
                                    .unwrap_or(current_items_by_idx.len() as u64)
                                    as usize;
                                if let Some(item) = ev.get("item") {
                                    current_items_by_idx.insert(idx, item.clone());
                                }
                                let _ = delta_tx.send(StreamDelta::BlockEnd);
                            }
                            "response.completed" | "response.incomplete" => {
                                if let Some(resp_obj) = ev.get("response") {
                                    if current_items_by_idx.is_empty() {
                                        if let Some(arr) = resp_obj.get("output").and_then(|o| o.as_array()) {
                                            for (i, it) in arr.iter().enumerate() {
                                                current_items_by_idx.insert(i, it.clone());
                                            }
                                        }
                                    }
                                    if let Some(u) = resp_obj.get("usage") {
                                        total_usage.input_tokens += u
                                            .get("input_tokens")
                                            .and_then(|v| v.as_u64())
                                            .unwrap_or(0);
                                        total_usage.cached_tokens += u
                                            .get("input_tokens_details")
                                            .and_then(|d| d.get("cached_tokens"))
                                            .and_then(|v| v.as_u64())
                                            .unwrap_or(0);
                                        total_usage.output_tokens += u
                                            .get("output_tokens")
                                            .and_then(|v| v.as_u64())
                                            .unwrap_or(0);
                                    }
                                }
                                chained_output_items.extend(
                                    std::mem::take(&mut current_items_by_idx).into_values(),
                                );
                                streaming = false;
                                ended = true;
                            }
                            "response.failed" | "error" => {
                                let msg_str = ev.to_string();
                                let _ = ws_stream.close(None).await;
                                if msg_str.to_lowercase().contains("no tool call found") {
                                    return WsConnectAttempt::Fatal(
                                        ProviderError::TranscriptRejected {
                                            status: 400,
                                            body: msg_str,
                                        },
                                    );
                                }
                                return WsConnectAttempt::Fatal(ProviderError::Http {
                                    status: 500,
                                    body: msg_str,
                                    retryable: true,
                                });
                            }
                            _ => {}
                        }

                        if !streaming && (ended || ev_type.starts_with("response.steer.")) {
                            let has_tool_calls = chained_output_items.iter().any(|it| {
                                it.get("type").and_then(|t| t.as_str()) == Some("function_call")
                            });
                            if has_tool_calls
                                || (pending_steers.is_empty() && accepted_steers.is_empty())
                            {
                                break;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let _ = ws_stream.close(None).await;
    let out = finalize_openai_responses_items(
        chained_output_items,
        assistant_text,
        reasoning_text,
        total_usage,
    );
    WsConnectAttempt::Success(out)
}
