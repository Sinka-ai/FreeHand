use crate::auth::ResolvedCredential;
use crate::config::SessionConfig;
use crate::VERSION;
use anyhow::Result;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::Duration;
use thiserror::Error;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone)]
pub enum StreamDelta {
    Text(String),
    Reasoning(String),
    BlockEnd,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallRequest {
    pub call_id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    pub output_tokens: u64,
    pub direct_cost_usd: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct ProviderTurnOutput {
    pub new_transcript_items: Vec<Value>,
    pub assistant_text: String,
    pub reasoning_text: String,
    pub tool_calls: Vec<ToolCallRequest>,
    pub usage: TokenUsage,
}

#[derive(Debug, Error)]
pub enum ProviderError {
    #[error("interrupted")]
    Cancelled,
    #[error("API rejected transcript (HTTP {status}): {body}")]
    TranscriptRejected { status: u16, body: String },
    #[error("HTTP {status}: {body}")]
    Http {
        status: u16,
        body: String,
        retryable: bool,
    },
    #[error("transport error: {0}")]
    Transport(String),
}

pub fn http_client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(600))
        .user_agent(format!("freehand-rs/{VERSION}"))
        .build()?)
}

pub async fn call_provider_with_retries(
    cfg: &SessionConfig,
    cred: &ResolvedCredential,
    system_prompt: &str,
    wire_items: &[Value],
    tool_spec: &Value,
    session_id: &str,
    delta_tx: mpsc::UnboundedSender<StreamDelta>,
    on_retry: impl Fn(u32, Option<u16>, f64, &str),
    cancel: CancellationToken,
) -> std::result::Result<ProviderTurnOutput, ProviderError> {
    let client = http_client().map_err(|e| ProviderError::Transport(e.to_string()))?;
    let max_retries = 4u32;
    let mut attempt = 0u32;

    loop {
        if cancel.is_cancelled() {
            return Err(ProviderError::Cancelled);
        }
        let res = match cfg.provider.as_str() {
            "openai-responses" => {
                call_openai_responses(
                    &client,
                    cfg,
                    cred,
                    system_prompt,
                    wire_items,
                    tool_spec,
                    session_id,
                    &delta_tx,
                    &cancel,
                )
                .await
            }
            "anthropic" => {
                call_anthropic_messages(
                    &client,
                    cfg,
                    cred,
                    system_prompt,
                    wire_items,
                    tool_spec,
                    &delta_tx,
                    &cancel,
                )
                .await
            }
            _ => {
                call_openai_chat(
                    &client,
                    cfg,
                    cred,
                    system_prompt,
                    wire_items,
                    tool_spec,
                    session_id,
                    &delta_tx,
                    &cancel,
                )
                .await
            }
        };

        match res {
            Ok(out) => return Ok(out),
            Err(ProviderError::Cancelled) => return Err(ProviderError::Cancelled),
            Err(ProviderError::TranscriptRejected { status, body }) => {
                return Err(ProviderError::TranscriptRejected { status, body });
            }
            Err(err) => {
                let (retryable, status, detail) = match &err {
                    ProviderError::Http {
                        status,
                        body,
                        retryable,
                    } => (*retryable, Some(*status), body.clone()),
                    ProviderError::Transport(msg) => (true, None, msg.clone()),
                    _ => (false, None, err.to_string()),
                };
                if !retryable || attempt >= max_retries {
                    return Err(err);
                }
                attempt += 1;
                let wait_s = (1.5_f64.powi(attempt as i32)).min(15.0);
                on_retry(attempt, status, wait_s, &detail);
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs_f64(wait_s)) => {}
                    _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
                }
            }
        }
    }
}

fn classify_http_error(status: u16, body: String) -> ProviderError {
    let lower = body.to_lowercase();
    if status == 400
        || (status == 422
            && (lower.contains("messages[")
                || lower.contains("input[")
                || lower.contains("tool_call")
                || lower.contains("tool_use")
                || lower.contains("missing field")
                || lower.contains("invalid type")))
        || lower.contains("no tool call found for function call output")
    {
        return ProviderError::TranscriptRejected { status, body };
    }
    let retryable = matches!(status, 408 | 409 | 425 | 429 | 500 | 502 | 503 | 504 | 529);
    ProviderError::Http {
        status,
        body,
        retryable,
    }
}

#[allow(clippy::too_many_arguments)]
async fn call_openai_responses(
    client: &reqwest::Client,
    cfg: &SessionConfig,
    cred: &ResolvedCredential,
    system_prompt: &str,
    wire_items: &[Value],
    tool_spec: &Value,
    session_id: &str,
    delta_tx: &mpsc::UnboundedSender<StreamDelta>,
    cancel: &CancellationToken,
) -> std::result::Result<ProviderTurnOutput, ProviderError> {
    let url = format!("{}/responses", cfg.api_base.trim_end_matches('/'));

    // Strip server-assigned `id` from sendable items so edited transcripts never trip ID ownership checks
    let clean_input: Vec<Value> = wire_items
        .iter()
        .map(|item| {
            let mut c = item.clone();
            if let Some(obj) = c.as_object_mut() {
                obj.remove("id");
                obj.remove("status");
            }
            c
        })
        .collect();

    let mut payload = json!({
        "model": cfg.model,
        "instructions": system_prompt,
        "input": clean_input,
        "tools": [tool_spec],
        "parallel_tool_calls": true,
        "store": false,
        "include": ["reasoning.encrypted_content"],
        "stream": true,
    });

    if !cfg.reasoning_effort.is_empty() && cfg.reasoning_effort != "none" {
        payload["reasoning"] = json!({
            "effort": cfg.reasoning_effort,
            "summary": "auto"
        });
    }
    if !cred.is_chatgpt_plan {
        if let Some(max_out) = cfg.max_output_tokens {
            payload["max_output_tokens"] = json!(max_out);
        }
    }

    let mut req = client
        .post(&url)
        .header("Content-Type", "application/json")
        .header("Accept", "text/event-stream")
        .header("session_id", session_id);
    if !cred.token.is_empty() {
        req = req.bearer_auth(&cred.token);
    }

    let resp = tokio::select! {
        r = req.json(&payload).send() => r.map_err(|e| ProviderError::Transport(e.to_string()))?,
        _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
    };

    let status = resp.status().as_u16();
    if !resp.status().is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(classify_http_error(status, body));
    }

    let mut items_by_idx: BTreeMap<usize, Value> = BTreeMap::new();
    let mut assistant_text = String::new();
    let mut reasoning_text = String::new();
    let mut usage = TokenUsage::default();

    let mut sse = SseLineParser::default();
    let mut stream = resp.bytes_stream();

    loop {
        let chunk_opt = tokio::select! {
            c = stream.next() => c,
            _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
        };
        let Some(chunk_res) = chunk_opt else {
            break;
        };
        let chunk = chunk_res.map_err(|e| ProviderError::Transport(e.to_string()))?;
        for (_event_name, data) in sse.feed(&chunk) {
            if data == "[DONE]" || data.is_empty() {
                continue;
            }
            let Ok(ev) = serde_json::from_str::<Value>(&data) else {
                continue;
            };
            let ev_type = ev.get("type").and_then(|t| t.as_str()).unwrap_or("");
            match ev_type {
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
                        .unwrap_or(items_by_idx.len() as u64) as usize;
                    if let Some(item) = ev.get("item") {
                        items_by_idx.insert(idx, item.clone());
                    }
                    let _ = delta_tx.send(StreamDelta::BlockEnd);
                }
                "response.completed" | "response.incomplete" => {
                    if let Some(resp_obj) = ev.get("response") {
                        if items_by_idx.is_empty() {
                            if let Some(arr) = resp_obj.get("output").and_then(|o| o.as_array()) {
                                for (i, it) in arr.iter().enumerate() {
                                    items_by_idx.insert(i, it.clone());
                                }
                            }
                        }
                        if let Some(u) = resp_obj.get("usage") {
                            usage.input_tokens = u
                                .get("input_tokens")
                                .and_then(|v| v.as_u64())
                                .unwrap_or(0);
                            usage.cached_tokens = u
                                .get("input_tokens_details")
                                .and_then(|d| d.get("cached_tokens"))
                                .and_then(|v| v.as_u64())
                                .unwrap_or(0);
                            usage.output_tokens = u
                                .get("output_tokens")
                                .and_then(|v| v.as_u64())
                                .unwrap_or(0);
                        }
                    }
                }
                "response.failed" | "error" => {
                    let msg = ev.to_string();
                    if msg.to_lowercase().contains("no tool call found") {
                        return Err(ProviderError::TranscriptRejected {
                            status: 400,
                            body: msg,
                        });
                    }
                    return Err(ProviderError::Http {
                        status: 500,
                        body: msg,
                        retryable: true,
                    });
                }
                _ => {}
            }
        }
    }

    let mut new_items = Vec::new();
    let mut tool_calls = Vec::new();
    for item in items_by_idx.into_values() {
        let item_type = item.get("type").and_then(|t| t.as_str()).unwrap_or("");
        if item_type == "function_call" {
            let call_id = item
                .get("call_id")
                .or_else(|| item.get("id"))
                .and_then(|v| v.as_str())
                .unwrap_or("call_0")
                .to_string();
            let name = item
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("bash")
                .to_string();
            let arguments = item
                .get("arguments")
                .and_then(|v| v.as_str())
                .unwrap_or("{}")
                .to_string();
            tool_calls.push(ToolCallRequest {
                call_id,
                name,
                arguments,
            });
        } else if item_type == "message" && assistant_text.is_empty() {
            if let Some(arr) = item.get("content").and_then(|c| c.as_array()) {
                for part in arr {
                    if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                        assistant_text.push_str(t);
                    }
                }
            }
        }
        new_items.push(item);
    }

    if new_items.is_empty() && !assistant_text.is_empty() {
        new_items.push(json!({
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": assistant_text }]
        }));
    }

    Ok(ProviderTurnOutput {
        new_transcript_items: new_items,
        assistant_text,
        reasoning_text,
        tool_calls,
        usage,
    })
}

#[allow(clippy::too_many_arguments)]
async fn call_openai_chat(
    client: &reqwest::Client,
    cfg: &SessionConfig,
    cred: &ResolvedCredential,
    system_prompt: &str,
    wire_items: &[Value],
    tool_spec: &Value,
    session_id: &str,
    delta_tx: &mpsc::UnboundedSender<StreamDelta>,
    cancel: &CancellationToken,
) -> std::result::Result<ProviderTurnOutput, ProviderError> {
    let url = format!("{}/chat/completions", cfg.api_base.trim_end_matches('/'));
    let chat_tool = json!({
        "type": "function",
        "function": {
            "name": tool_spec["name"],
            "description": tool_spec["description"],
            "parameters": tool_spec["parameters"],
        }
    });

    let mut messages = Vec::with_capacity(wire_items.len() + 1);
    messages.push(json!({ "role": "system", "content": system_prompt }));
    messages.extend(wire_items.iter().cloned());

    let mut payload = json!({
        "model": cfg.model,
        "messages": messages,
        "tools": [chat_tool],
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    if let Some(max_out) = cfg.max_output_tokens {
        payload["max_completion_tokens"] = json!(max_out);
    }

    let mut req = client
        .post(&url)
        .header("Content-Type", "application/json")
        .header("x-session-id", session_id);
    if !cred.token.is_empty() {
        req = req.bearer_auth(&cred.token);
    }

    let mut resp = tokio::select! {
        r = req.json(&payload).send() => r.map_err(|e| ProviderError::Transport(e.to_string()))?,
        _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
    };

    // Fallback if endpoint dislikes `stream_options`
    if resp.status().as_u16() == 400 {
        let body = resp.text().await.unwrap_or_default();
        if body.contains("stream_options") {
            if let Some(obj) = payload.as_object_mut() {
                obj.remove("stream_options");
            }
            let mut req2 = client
                .post(&url)
                .header("Content-Type", "application/json");
            if !cred.token.is_empty() {
                req2 = req2.bearer_auth(&cred.token);
            }
            resp = req2
                .json(&payload)
                .send()
                .await
                .map_err(|e| ProviderError::Transport(e.to_string()))?;
        } else {
            return Err(classify_http_error(400, body));
        }
    }

    let status = resp.status().as_u16();
    if !resp.status().is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(classify_http_error(status, body));
    }

    #[derive(Default)]
    struct PartialCall {
        id: String,
        name: String,
        arguments: String,
    }

    let mut assistant_text = String::new();
    let mut reasoning_text = String::new();
    let mut calls_by_idx: BTreeMap<usize, PartialCall> = BTreeMap::new();
    let mut usage = TokenUsage::default();
    let mut sse = SseLineParser::default();
    let mut stream = resp.bytes_stream();

    loop {
        let chunk_opt = tokio::select! {
            c = stream.next() => c,
            _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
        };
        let Some(chunk_res) = chunk_opt else {
            break;
        };
        let chunk = chunk_res.map_err(|e| ProviderError::Transport(e.to_string()))?;
        for (_ev_name, data) in sse.feed(&chunk) {
            if data == "[DONE]" || data.is_empty() {
                continue;
            }
            let Ok(ev) = serde_json::from_str::<Value>(&data) else {
                continue;
            };
            if let Some(u) = ev.get("usage") {
                usage.input_tokens = u
                    .get("prompt_tokens")
                    .or_else(|| u.get("input_tokens"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(usage.input_tokens);
                usage.cached_tokens = u
                    .get("prompt_tokens_details")
                    .and_then(|d| d.get("cached_tokens"))
                    .or_else(|| u.get("prompt_cache_hit_tokens"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(usage.cached_tokens);
                usage.output_tokens = u
                    .get("completion_tokens")
                    .or_else(|| u.get("output_tokens"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(usage.output_tokens);
                if let Some(c) = u.get("cost").and_then(|v| v.as_f64()) {
                    usage.direct_cost_usd = Some(c);
                }
            }
            let Some(choice) = ev
                .get("choices")
                .and_then(|c| c.as_array())
                .and_then(|a| a.first())
            else {
                continue;
            };
            let Some(delta) = choice.get("delta") else {
                continue;
            };
            if let Some(r) = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(|v| v.as_str())
            {
                if !r.is_empty() {
                    reasoning_text.push_str(r);
                    let _ = delta_tx.send(StreamDelta::Reasoning(r.to_string()));
                }
            }
            if let Some(c) = delta.get("content").and_then(|v| v.as_str()) {
                if !c.is_empty() {
                    assistant_text.push_str(c);
                    let _ = delta_tx.send(StreamDelta::Text(c.to_string()));
                }
            }
            if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                for (pos, tc) in tcs.iter().enumerate() {
                    let idx = tc.get("index").and_then(|i| i.as_u64()).unwrap_or(pos as u64) as usize;
                    let entry = calls_by_idx.entry(idx).or_default();
                    if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                        if !id.is_empty() {
                            entry.id = id.to_string();
                        }
                    }
                    if let Some(f) = tc.get("function") {
                        if let Some(n) = f.get("name").and_then(|v| v.as_str()) {
                            entry.name.push_str(n);
                        }
                        if let Some(a) = f.get("arguments").and_then(|v| v.as_str()) {
                            entry.arguments.push_str(a);
                        }
                    }
                }
            }
        }
    }
    let _ = delta_tx.send(StreamDelta::BlockEnd);

    let mut tool_calls = Vec::new();
    let mut wire_tool_calls = Vec::new();
    for (idx, pc) in calls_by_idx {
        let call_id = if pc.id.is_empty() {
            format!("call_{idx}")
        } else {
            pc.id
        };
        let name = if pc.name.is_empty() {
            "bash".into()
        } else {
            pc.name
        };
        let args = if pc.arguments.is_empty() {
            "{}".into()
        } else {
            pc.arguments
        };
        wire_tool_calls.push(json!({
            "id": call_id,
            "type": "function",
            "function": {
                "name": name,
                "arguments": args,
            }
        }));
        tool_calls.push(ToolCallRequest {
            call_id,
            name,
            arguments: args,
        });
    }

    let mut msg = json!({
        "role": "assistant",
        "content": assistant_text,
    });
    if !reasoning_text.is_empty() {
        msg["reasoning_content"] = json!(reasoning_text);
    }
    if !wire_tool_calls.is_empty() {
        msg["tool_calls"] = json!(wire_tool_calls);
    }

    Ok(ProviderTurnOutput {
        new_transcript_items: vec![msg],
        assistant_text,
        reasoning_text,
        tool_calls,
        usage,
    })
}

#[allow(clippy::too_many_arguments)]
async fn call_anthropic_messages(
    client: &reqwest::Client,
    cfg: &SessionConfig,
    cred: &ResolvedCredential,
    system_prompt: &str,
    wire_items: &[Value],
    tool_spec: &Value,
    delta_tx: &mpsc::UnboundedSender<StreamDelta>,
    cancel: &CancellationToken,
) -> std::result::Result<ProviderTurnOutput, ProviderError> {
    let base = cfg.api_base.trim_end_matches('/');
    let url = if base.ends_with("/v1") {
        format!("{base}/messages")
    } else {
        format!("{base}/v1/messages")
    };

    let anth_tool = json!({
        "name": tool_spec["name"],
        "description": tool_spec["description"],
        "input_schema": tool_spec["parameters"],
    });

    let messages = merge_anthropic_messages(wire_items);
    let max_tokens = cfg.max_output_tokens.unwrap_or(32_000);

    let mut payload = json!({
        "model": cfg.model,
        "max_tokens": max_tokens,
        "system": [{
            "type": "text",
            "text": system_prompt,
            "cache_control": { "type": "ephemeral" }
        }],
        "messages": messages,
        "tools": [anth_tool],
        "stream": true,
    });

    if cfg.reasoning_effort != "none"
        && (cfg.model.contains("3-7")
            || cfg.model.contains("4")
            || cfg.model.contains("5"))
    {
        let budget = match cfg.reasoning_effort.as_str() {
            "low" => 2048,
            "medium" => 8192,
            _ => 16000,
        };
        if max_tokens > budget {
            payload["thinking"] = json!({
                "type": "enabled",
                "budget_tokens": budget
            });
        }
    }

    let resp = tokio::select! {
        r = client
            .post(&url)
            .header("Content-Type", "application/json")
            .header("x-api-key", &cred.token)
            .header("anthropic-version", "2023-06-01")
            .json(&payload)
            .send() => r.map_err(|e| ProviderError::Transport(e.to_string()))?,
        _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
    };

    let status = resp.status().as_u16();
    if !resp.status().is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(classify_http_error(status, body));
    }

    struct AnthBlock {
        kind: String,
        text: String,
        thinking: String,
        signature: String,
        id: String,
        name: String,
        input_json: String,
    }

    let mut blocks: BTreeMap<usize, AnthBlock> = BTreeMap::new();
    let mut assistant_text = String::new();
    let mut reasoning_text = String::new();
    let mut raw_in = 0u64;
    let mut cache_read = 0u64;
    let mut cache_create = 0u64;
    let mut out_tok = 0u64;

    let mut sse = SseLineParser::default();
    let mut stream = resp.bytes_stream();

    loop {
        let chunk_opt = tokio::select! {
            c = stream.next() => c,
            _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
        };
        let Some(chunk_res) = chunk_opt else {
            break;
        };
        let chunk = chunk_res.map_err(|e| ProviderError::Transport(e.to_string()))?;
        for (_ev_name, data) in sse.feed(&chunk) {
            if data.is_empty() {
                continue;
            }
            let Ok(ev) = serde_json::from_str::<Value>(&data) else {
                continue;
            };
            let ev_type = ev.get("type").and_then(|t| t.as_str()).unwrap_or("");
            match ev_type {
                "message_start" => {
                    if let Some(u) = ev.get("message").and_then(|m| m.get("usage")) {
                        raw_in = u.get("input_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                        cache_read = u
                            .get("cache_read_input_tokens")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0);
                        cache_create = u
                            .get("cache_creation_input_tokens")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0);
                        out_tok = u.get("output_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                    }
                }
                "content_block_start" => {
                    let idx = ev.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;
                    if let Some(cb) = ev.get("content_block") {
                        let kind = cb
                            .get("type")
                            .and_then(|t| t.as_str())
                            .unwrap_or("text")
                            .to_string();
                        blocks.insert(
                            idx,
                            AnthBlock {
                                kind,
                                text: cb
                                    .get("text")
                                    .and_then(|t| t.as_str())
                                    .unwrap_or("")
                                    .to_string(),
                                thinking: cb
                                    .get("thinking")
                                    .and_then(|t| t.as_str())
                                    .unwrap_or("")
                                    .to_string(),
                                signature: cb
                                    .get("signature")
                                    .and_then(|t| t.as_str())
                                    .unwrap_or("")
                                    .to_string(),
                                id: cb
                                    .get("id")
                                    .and_then(|t| t.as_str())
                                    .unwrap_or("")
                                    .to_string(),
                                name: cb
                                    .get("name")
                                    .and_then(|t| t.as_str())
                                    .unwrap_or("bash")
                                    .to_string(),
                                input_json: String::new(),
                            },
                        );
                    }
                }
                "content_block_delta" => {
                    let idx = ev.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;
                    if let (Some(blk), Some(d)) = (blocks.get_mut(&idx), ev.get("delta")) {
                        match d.get("type").and_then(|t| t.as_str()).unwrap_or("") {
                            "text_delta" => {
                                if let Some(t) = d.get("text").and_then(|v| v.as_str()) {
                                    blk.text.push_str(t);
                                    assistant_text.push_str(t);
                                    let _ = delta_tx.send(StreamDelta::Text(t.to_string()));
                                }
                            }
                            "thinking_delta" => {
                                if let Some(t) = d.get("thinking").and_then(|v| v.as_str()) {
                                    blk.thinking.push_str(t);
                                    reasoning_text.push_str(t);
                                    let _ = delta_tx.send(StreamDelta::Reasoning(t.to_string()));
                                }
                            }
                            "signature_delta" => {
                                if let Some(s) = d.get("signature").and_then(|v| v.as_str()) {
                                    blk.signature.push_str(s);
                                }
                            }
                            "input_json_delta" => {
                                if let Some(p) = d.get("partial_json").and_then(|v| v.as_str()) {
                                    blk.input_json.push_str(p);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                "content_block_stop" => {
                    let _ = delta_tx.send(StreamDelta::BlockEnd);
                }
                "message_delta" => {
                    if let Some(u) = ev.get("usage") {
                        if let Some(o) = u.get("output_tokens").and_then(|v| v.as_u64()) {
                            out_tok = o;
                        }
                    }
                }
                "error" => {
                    return Err(classify_http_error(400, ev.to_string()));
                }
                _ => {}
            }
        }
    }

    let mut content_arr = Vec::new();
    let mut tool_calls = Vec::new();
    for blk in blocks.into_values() {
        match blk.kind.as_str() {
            "thinking" => {
                content_arr.push(json!({
                    "type": "thinking",
                    "thinking": blk.thinking,
                    "signature": blk.signature,
                }));
            }
            "tool_use" => {
                let args_str = if blk.input_json.trim().is_empty() {
                    "{}".to_string()
                } else {
                    blk.input_json
                };
                let parsed_input: Value =
                    serde_json::from_str(&args_str).unwrap_or_else(|_| json!({}));
                content_arr.push(json!({
                    "type": "tool_use",
                    "id": blk.id,
                    "name": blk.name,
                    "input": parsed_input,
                }));
                tool_calls.push(ToolCallRequest {
                    call_id: blk.id,
                    name: blk.name,
                    arguments: args_str,
                });
            }
            _ => {
                if !blk.text.is_empty() {
                    content_arr.push(json!({
                        "type": "text",
                        "text": blk.text,
                    }));
                }
            }
        }
    }

    let usage = TokenUsage {
        input_tokens: raw_in + cache_read + cache_create,
        cached_tokens: cache_read,
        cache_write_tokens: cache_create,
        output_tokens: out_tok,
        direct_cost_usd: None,
    };

    Ok(ProviderTurnOutput {
        new_transcript_items: vec![json!({
            "role": "assistant",
            "content": content_arr
        })],
        assistant_text,
        reasoning_text,
        tool_calls,
        usage,
    })
}

/// Anthropic requires consecutive `user` messages (such as multiple `tool_result`s + post-turn status line)
/// to be merged into a single `role: "user"` message on the wire.
fn merge_anthropic_messages(items: &[Value]) -> Vec<Value> {
    let mut merged: Vec<Value> = Vec::new();
    for item in items {
        let role = item
            .get("role")
            .and_then(|r| r.as_str())
            .map(|r| if r == "system" { "user" } else { r })
            .unwrap_or("user");
        let blocks: Vec<Value> = if let Some(arr) = item.get("content").and_then(|c| c.as_array()) {
            arr.clone()
        } else if let Some(s) = item.get("content").and_then(|c| c.as_str()) {
            vec![json!({ "type": "text", "text": s })]
        } else {
            continue;
        };

        if let Some(last) = merged.last_mut() {
            if last.get("role").and_then(|r| r.as_str()) == Some(role) {
                if let Some(arr) = last.get_mut("content").and_then(|c| c.as_array_mut()) {
                    arr.extend(blocks);
                    continue;
                }
            }
        }
        merged.push(json!({
            "role": role,
            "content": blocks,
        }));
    }
    // Add ephemeral cache breakpoint to final block of last message
    if let Some(last_msg) = merged.last_mut() {
        if let Some(arr) = last_msg.get_mut("content").and_then(|c| c.as_array_mut()) {
            if let Some(last_blk) = arr.last_mut().and_then(|b| b.as_object_mut()) {
                last_blk.insert("cache_control".into(), json!({ "type": "ephemeral" }));
            }
        }
    }
    merged
}

#[derive(Default)]
struct SseLineParser {
    buf: Vec<u8>,
    current_event: Option<String>,
    data_lines: Vec<String>,
}

impl SseLineParser {
    fn feed(&mut self, chunk: &[u8]) -> Vec<(Option<String>, String)> {
        self.buf.extend_from_slice(chunk);
        let mut out = Vec::new();
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let mut line_bytes: Vec<u8> = self.buf.drain(..=pos).collect();
            while matches!(line_bytes.last(), Some(b'\n' | b'\r')) {
                line_bytes.pop();
            }
            let line = String::from_utf8_lossy(&line_bytes);
            if line.is_empty() {
                if !self.data_lines.is_empty() {
                    let payload = self.data_lines.join("\n");
                    self.data_lines.clear();
                    out.push((self.current_event.take(), payload));
                } else {
                    self.current_event = None;
                }
            } else if line.starts_with(':') {
                // SSE comment / keepalive
            } else if let Some(ev) = line.strip_prefix("event:") {
                self.current_event = Some(ev.trim().to_string());
            } else if let Some(d) = line.strip_prefix("data:") {
                let trimmed = d.strip_prefix(' ').unwrap_or(d);
                self.data_lines.push(trimmed.to_string());
            }
        }
        out
    }
}
