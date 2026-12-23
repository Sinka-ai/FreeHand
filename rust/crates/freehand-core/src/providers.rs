use crate::auth::{cloud_endpoint, CloudEndpoint, ResolvedCredential};
use crate::calltrace::CallTrace;
use crate::cloud_providers::{
    call_azure_claude, call_azure_openai, call_bedrock_anthropic, call_bedrock_openai,
    call_copilot_chat, call_vertex_claude, call_vertex_gemini_chat,
};
use crate::config::SessionConfig;
use crate::ws_responses::{should_use_ws_responses, try_openai_responses_ws, WsConnectAttempt};
use crate::VERSION;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};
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

/// Calls the configured LLM provider with exponential backoff retries (100% backward-compatible entry point).
#[allow(clippy::too_many_arguments)]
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
    let mut ws_disabled = false;
    call_provider_with_options(
        cfg,
        cred,
        system_prompt,
        wire_items,
        tool_spec,
        session_id,
        0,
        None,
        None,
        &mut ws_disabled,
        delta_tx,
        on_retry,
        |_, _| {},
        cancel,
    )
    .await
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResolvedRoute {
    OpenAiResponses,
    OpenAiChat,
    Anthropic,
    Copilot,
    BedrockAnthropic,
    BedrockOpenAi,
    AzureOpenAi,
    AzureClaude,
    VertexGemini,
    VertexClaude,
}

fn resolve_provider_route(cfg: &SessionConfig) -> ResolvedRoute {
    let endpoint = cloud_endpoint(&cfg.api_base);
    match cfg.provider.as_str() {
        "copilot" => ResolvedRoute::Copilot,
        "bedrock" => ResolvedRoute::BedrockAnthropic,
        "bedrock-openai" => ResolvedRoute::BedrockOpenAi,
        "azure" => ResolvedRoute::AzureOpenAi,
        "azure-claude" => ResolvedRoute::AzureClaude,
        "vertex" => ResolvedRoute::VertexGemini,
        "vertex-claude" => ResolvedRoute::VertexClaude,
        "openai-responses" => {
            if endpoint == Some(CloudEndpoint::Azure) {
                ResolvedRoute::AzureOpenAi
            } else {
                ResolvedRoute::OpenAiResponses
            }
        }
        "anthropic" => {
            if endpoint == Some(CloudEndpoint::Bedrock) {
                ResolvedRoute::BedrockAnthropic
            } else if endpoint == Some(CloudEndpoint::AzureClaude) {
                ResolvedRoute::AzureClaude
            } else if cfg.auth == "google" || endpoint == Some(CloudEndpoint::Vertex) {
                ResolvedRoute::VertexClaude
            } else {
                ResolvedRoute::Anthropic
            }
        }
        _ => {
            if endpoint == Some(CloudEndpoint::Bedrock) {
                ResolvedRoute::BedrockOpenAi
            } else if endpoint == Some(CloudEndpoint::Azure) {
                ResolvedRoute::AzureOpenAi
            } else if cfg.auth == "google" || endpoint == Some(CloudEndpoint::Vertex) {
                ResolvedRoute::VertexGemini
            } else {
                ResolvedRoute::OpenAiChat
            }
        }
    }
}

fn build_trace_request_body(
    route: ResolvedRoute,
    cfg: &SessionConfig,
    cred: &ResolvedCredential,
    system_prompt: &str,
    wire_items: &[Value],
    tool_spec: &Value,
) -> (Value, &'static str) {
    match route {
        ResolvedRoute::OpenAiResponses => (
            build_openai_responses_payload(cfg, cred, system_prompt, wire_items, tool_spec),
            "input",
        ),
        ResolvedRoute::AzureOpenAi if cfg.provider != "openai-chat" => (
            build_openai_responses_payload(cfg, cred, system_prompt, wire_items, tool_spec),
            "input",
        ),
        ResolvedRoute::Anthropic
        | ResolvedRoute::BedrockAnthropic
        | ResolvedRoute::AzureClaude
        | ResolvedRoute::VertexClaude => (
            build_anthropic_payload(cfg, system_prompt, wire_items, tool_spec),
            "messages",
        ),
        ResolvedRoute::OpenAiChat
        | ResolvedRoute::Copilot
        | ResolvedRoute::BedrockOpenAi
        | ResolvedRoute::AzureOpenAi
        | ResolvedRoute::VertexGemini => (
            build_openai_chat_payload(cfg, system_prompt, wire_items, tool_spec),
            "messages",
        ),
    }
}

/// Full-featured provider dispatcher supporting WebSocket Responses + mid-turn steering + HTTPS SSE fallback,
/// cloud providers (Copilot, Bedrock SigV4/Bearer, Azure, Vertex AI), and lossless `CallTrace` recording.
#[allow(clippy::too_many_arguments)]
pub async fn call_provider_with_options(
    cfg: &SessionConfig,
    cred: &ResolvedCredential,
    system_prompt: &str,
    wire_items: &[Value],
    tool_spec: &Value,
    session_id: &str,
    turn: u64,
    mut trace: Option<&mut CallTrace>,
    mut steer_rx: Option<&mut mpsc::UnboundedReceiver<String>>,
    ws_disabled: &mut bool,
    delta_tx: mpsc::UnboundedSender<StreamDelta>,
    on_retry: impl Fn(u32, Option<u16>, f64, &str),
    mut on_transport_fallback: impl FnMut(&str, &str),
    cancel: CancellationToken,
) -> std::result::Result<ProviderTurnOutput, ProviderError> {
    let client = http_client().map_err(|e| ProviderError::Transport(e.to_string()))?;
    let max_retries = 4u32;
    let mut attempt = 0u32;
    let route = resolve_provider_route(cfg);

    loop {
        if cancel.is_cancelled() {
            return Err(ProviderError::Cancelled);
        }

        let req_trace_n = if let Some(ref mut tr) = trace {
            let (trace_body, items_key) =
                build_trace_request_body(route, cfg, cred, system_prompt, wire_items, tool_spec);
            tr.record_request(&trace_body, items_key, turn).ok()
        } else {
            None
        };
        let call_started = Instant::now();

        let res = match route {
            ResolvedRoute::OpenAiResponses => {
                if should_use_ws_responses(cfg, steer_rx.is_some(), *ws_disabled) {
                    let srx = steer_rx.as_deref_mut();
                    match try_openai_responses_ws(
                        cfg,
                        cred,
                        system_prompt,
                        wire_items,
                        tool_spec,
                        session_id,
                        &delta_tx,
                        srx,
                        &cancel,
                    )
                    .await
                    {
                        WsConnectAttempt::Success(out) => Ok(out),
                        WsConnectAttempt::Fatal(err) => Err(err),
                        WsConnectAttempt::FallbackToHttp { message, detail } => {
                            *ws_disabled = true;
                            on_transport_fallback(&message, &detail);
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
                    }
                } else {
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
            }
            ResolvedRoute::Anthropic => {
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
            ResolvedRoute::Copilot => {
                call_copilot_chat(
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
            ResolvedRoute::BedrockAnthropic => {
                call_bedrock_anthropic(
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
            ResolvedRoute::BedrockOpenAi => {
                call_bedrock_openai(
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
            ResolvedRoute::AzureOpenAi => {
                call_azure_openai(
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
            ResolvedRoute::AzureClaude => {
                call_azure_claude(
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
            ResolvedRoute::VertexGemini => {
                call_vertex_gemini_chat(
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
            ResolvedRoute::VertexClaude => {
                call_vertex_claude(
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
            ResolvedRoute::OpenAiChat => {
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

        let latency_s = call_started.elapsed().as_secs_f64();

        match res {
            Ok(out) => {
                if let (Some(ref mut tr), Some(n)) = (&mut trace, req_trace_n) {
                    let _ =
                        tr.record_response_ok(n, latency_s, &out.new_transcript_items, &out.usage);
                }
                return Ok(out);
            }
            Err(ProviderError::Cancelled) => {
                if let (Some(ref mut tr), Some(n)) = (&mut trace, req_trace_n) {
                    let _ = tr.record_response_err(n, latency_s, None, "interrupted");
                }
                return Err(ProviderError::Cancelled);
            }
            Err(ProviderError::TranscriptRejected { status, body }) => {
                if let (Some(ref mut tr), Some(n)) = (&mut trace, req_trace_n) {
                    let _ = tr.record_response_err(n, latency_s, Some(status), &body);
                }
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
                if let (Some(ref mut tr), Some(n)) = (&mut trace, req_trace_n) {
                    let _ = tr.record_response_err(n, latency_s, status, &detail);
                }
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

pub(crate) fn classify_http_error(status: u16, body: String) -> ProviderError {
    let lower = body.to_lowercase();
    // Do not misclassify context-length-exceeded HTTP 400 as a broken transcript syntax edit
    let is_context_overflow = status == 413
        || lower.contains("context_length_exceeded")
        || lower.contains("maximum context length")
        || lower.contains("prompt is too long")
        || lower.contains("context window exceed");

    if !is_context_overflow
        && (status == 400
            || (status == 422
                && (lower.contains("messages[")
                    || lower.contains("input[")
                    || lower.contains("tool_call")
                    || lower.contains("tool_use")
                    || lower.contains("missing field")
                    || lower.contains("invalid type")))
            || lower.contains("no tool call found for function call output"))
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

pub(crate) fn build_openai_responses_payload(
    cfg: &SessionConfig,
    cred: &ResolvedCredential,
    system_prompt: &str,
    wire_items: &[Value],
    tool_spec: &Value,
) -> Value {
    // Strip server-assigned `id` from sendable items so edited transcripts never trip ID ownership checks
    let clean_input: Vec<Value> = wire_items
        .iter()
        .filter(|item| {
            item["type"] != "reasoning"
                || item["encrypted_content"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty())
        })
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
        "store": false,
        "include": ["reasoning.encrypted_content"],
        "stream": true,
    });

    if !tool_spec.is_null() {
        payload["tools"] = json!([tool_spec]);
        payload["parallel_tool_calls"] = json!(true);
    }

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
    payload
}

pub(crate) fn finalize_openai_responses_items(
    items: Vec<Value>,
    mut assistant_text: String,
    reasoning_text: String,
    usage: TokenUsage,
) -> ProviderTurnOutput {
    let mut new_items = Vec::new();
    let mut tool_calls = Vec::new();
    let mut message_text = String::new();
    for item in items {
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
        } else if item_type == "message"
            && item.get("role").and_then(|r| r.as_str()) == Some("assistant")
        {
            if let Some(arr) = item.get("content").and_then(|c| c.as_array()) {
                for part in arr {
                    if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                        message_text.push_str(t);
                    }
                }
            }
        }
        new_items.push(item);
    }

    if !message_text.is_empty() {
        assistant_text = message_text;
    } else if !assistant_text.is_empty() {
        new_items.push(json!({
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": assistant_text }]
        }));
    }

    ProviderTurnOutput {
        new_transcript_items: new_items,
        assistant_text,
        reasoning_text,
        tool_calls,
        usage,
    }
}

pub(crate) async fn parse_openai_responses_sse_response(
    resp: reqwest::Response,
    delta_tx: &mpsc::UnboundedSender<StreamDelta>,
    cancel: &CancellationToken,
) -> std::result::Result<ProviderTurnOutput, ProviderError> {
    let mut items_by_idx: BTreeMap<usize, Value> = BTreeMap::new();
    let mut assistant_text = String::new();
    let mut reasoning_text = String::new();
    let mut usage = TokenUsage::default();

    let mut sse = SseLineParser::default();
    let mut resp = resp;
    'stream: loop {
        let Some(events) = sse.read_events(&mut resp, cancel).await? else {
            return Err(ProviderError::Transport(
                "stream ended before response.completed".into(),
            ));
        };
        for (event_name, data) in events {
            if data.trim() == "[DONE]" {
                return Err(ProviderError::Transport(
                    "stream ended before response.completed".into(),
                ));
            }
            let Ok(mut ev) = serde_json::from_str::<Value>(&data) else {
                continue;
            };
            if matches!(ev["status"].as_str(), Some("completed" | "incomplete"))
                && ev["output"].is_array()
            {
                ev = json!({"type": "response.completed", "response": ev});
            }
            let ev_type = ev
                .get("type")
                .and_then(Value::as_str)
                .or(event_name.as_deref())
                .unwrap_or("");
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
                    let idx =
                        ev.get("output_index")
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
                            usage.input_tokens =
                                u.get("input_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                            usage.cached_tokens = u
                                .get("input_tokens_details")
                                .and_then(|d| d.get("cached_tokens"))
                                .and_then(|v| v.as_u64())
                                .unwrap_or(0);
                            usage.output_tokens =
                                u.get("output_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                        }
                    }
                    break 'stream;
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

    Ok(finalize_openai_responses_items(
        items_by_idx.into_values().collect(),
        assistant_text,
        reasoning_text,
        usage,
    ))
}

fn http_responses_url(api_base: &str) -> String {
    let base = api_base.trim_end_matches('/');
    let base = base.strip_suffix("/responses").unwrap_or(base);
    let base = if let Some(rest) = base.strip_prefix("wss://") {
        format!("https://{rest}")
    } else if let Some(rest) = base.strip_prefix("ws://") {
        format!("http://{rest}")
    } else {
        base.to_string()
    };
    format!("{base}/responses")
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
    let url = http_responses_url(&cfg.api_base);
    let payload = build_openai_responses_payload(cfg, cred, system_prompt, wire_items, tool_spec);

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

    parse_openai_responses_sse_response(resp, delta_tx, cancel).await
}

pub(crate) fn build_openai_chat_payload(
    cfg: &SessionConfig,
    system_prompt: &str,
    wire_items: &[Value],
    tool_spec: &Value,
) -> Value {
    let mut messages = Vec::with_capacity(wire_items.len() + 1);
    messages.push(json!({ "role": "system", "content": system_prompt }));
    messages.extend(wire_items.iter().cloned());

    let mut payload = json!({
        "model": cfg.model,
        "messages": messages,
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    if !tool_spec.is_null() {
        let chat_tool = json!({
            "type": "function",
            "function": {
                "name": tool_spec["name"],
                "description": tool_spec["description"],
                "parameters": tool_spec["parameters"],
            }
        });
        payload["tools"] = json!([chat_tool]);
    }
    if let Some(max_out) = cfg.max_output_tokens {
        payload["max_completion_tokens"] = json!(max_out);
    }
    payload
}

pub(crate) async fn parse_openai_chat_sse_response(
    resp: reqwest::Response,
    delta_tx: &mpsc::UnboundedSender<StreamDelta>,
    cancel: &CancellationToken,
) -> std::result::Result<ProviderTurnOutput, ProviderError> {
    #[derive(Default)]
    struct PartialCall {
        id: String,
        name: String,
        arguments: String,
        extra: serde_json::Map<String, Value>,
    }

    let mut assistant_text = String::new();
    let mut reasoning_text = String::new();
    let mut calls_by_idx: BTreeMap<usize, PartialCall> = BTreeMap::new();
    let mut usage = TokenUsage::default();
    let mut sse = SseLineParser::default();
    let mut resp = resp;
    let mut finished = false;

    'stream: while let Some(events) = sse.read_events(&mut resp, cancel).await? {
        for (_ev_name, data) in events {
            if data.trim() == "[DONE]" {
                finished = true;
                break 'stream;
            }
            let Ok(ev) = serde_json::from_str::<Value>(&data) else {
                continue;
            };
            if !ev["error"].is_null() {
                let status = ev["error"]["code"]
                    .as_u64()
                    .and_then(|n| u16::try_from(n).ok())
                    .unwrap_or(500);
                return Err(classify_http_error(status, ev.to_string()));
            }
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
            finished |= !choice["finish_reason"].is_null();
            let Some(delta) = choice.get("delta").or_else(|| choice.get("message")) else {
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
                    let idx = tc
                        .get("index")
                        .and_then(|i| i.as_u64())
                        .unwrap_or(pos as u64) as usize;
                    let entry = calls_by_idx.entry(idx).or_default();
                    if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                        if !id.is_empty() {
                            entry.id = id.to_string();
                        }
                    }
                    if let Some(fields) = tc.as_object() {
                        for (k, v) in fields {
                            if !matches!(k.as_str(), "index" | "id" | "function" | "type")
                                && !v.is_null()
                            {
                                entry.extra.insert(k.clone(), v.clone());
                            }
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
    if !finished {
        return Err(ProviderError::Transport(
            "stream ended before the final chat chunk".into(),
        ));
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
        let mut call = json!({
            "id": call_id,
            "type": "function",
            "function": {
                "name": name,
                "arguments": args,
            }
        });
        if let Some(fields) = call.as_object_mut() {
            fields.extend(pc.extra);
        }
        wire_tool_calls.push(call);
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
    let mut payload = build_openai_chat_payload(cfg, system_prompt, wire_items, tool_spec);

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
            let mut req2 = client.post(&url).header("Content-Type", "application/json");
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

    parse_openai_chat_sse_response(resp, delta_tx, cancel).await
}

pub(crate) fn build_anthropic_payload(
    cfg: &SessionConfig,
    system_prompt: &str,
    wire_items: &[Value],
    tool_spec: &Value,
) -> Value {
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
        "stream": true,
    });

    if !tool_spec.is_null() {
        let anth_tool = json!({
            "name": tool_spec["name"],
            "description": tool_spec["description"],
            "input_schema": tool_spec["parameters"],
        });
        payload["tools"] = json!([anth_tool]);
    }

    if cfg.reasoning_effort != "none"
        && (cfg.model.contains("3-7") || cfg.model.contains("4") || cfg.model.contains("5"))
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
    payload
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

#[derive(Default)]
struct AnthStreamAccumulator {
    finished: bool,
    blocks: BTreeMap<usize, AnthBlock>,
    assistant_text: String,
    reasoning_text: String,
    raw_in: u64,
    cache_read: u64,
    cache_create: u64,
    out_tok: u64,
}

impl AnthStreamAccumulator {
    fn feed_event(
        &mut self,
        ev: &Value,
        delta_tx: &mpsc::UnboundedSender<StreamDelta>,
    ) -> std::result::Result<(), ProviderError> {
        let ev_type = ev.get("type").and_then(|t| t.as_str()).unwrap_or("");
        match ev_type {
            "message_start" => {
                if let Some(u) = ev.get("message").and_then(|m| m.get("usage")) {
                    self.raw_in = u.get("input_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                    self.cache_read = u
                        .get("cache_read_input_tokens")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    self.cache_create = u
                        .get("cache_creation_input_tokens")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    self.out_tok = u.get("output_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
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
                    self.blocks.insert(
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
                if let (Some(blk), Some(d)) = (self.blocks.get_mut(&idx), ev.get("delta")) {
                    match d.get("type").and_then(|t| t.as_str()).unwrap_or("") {
                        "text_delta" => {
                            if let Some(t) = d.get("text").and_then(|v| v.as_str()) {
                                blk.text.push_str(t);
                                self.assistant_text.push_str(t);
                                let _ = delta_tx.send(StreamDelta::Text(t.to_string()));
                            }
                        }
                        "thinking_delta" => {
                            if let Some(t) = d.get("thinking").and_then(|v| v.as_str()) {
                                blk.thinking.push_str(t);
                                self.reasoning_text.push_str(t);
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
            "message_stop" => self.finished = true,
            "message_delta" => {
                self.finished |= ev["delta"]["stop_reason"].is_string();
                if let Some(u) = ev.get("usage") {
                    if let Some(o) = u.get("output_tokens").and_then(|v| v.as_u64()) {
                        self.out_tok = o;
                    }
                }
            }
            "error" => {
                return Err(classify_http_error(400, ev.to_string()));
            }
            _ => {}
        }
        Ok(())
    }

    fn finish(self) -> std::result::Result<ProviderTurnOutput, ProviderError> {
        if !self.finished {
            return Err(ProviderError::Transport(
                "stream ended before message_stop".into(),
            ));
        }
        let mut content_arr = Vec::new();
        let mut tool_calls = Vec::new();
        for blk in self.blocks.into_values() {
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
            input_tokens: self.raw_in + self.cache_read + self.cache_create,
            cached_tokens: self.cache_read,
            cache_write_tokens: self.cache_create,
            output_tokens: self.out_tok,
            direct_cost_usd: None,
        };

        Ok(ProviderTurnOutput {
            new_transcript_items: vec![json!({
                "role": "assistant",
                "content": content_arr
            })],
            assistant_text: self.assistant_text,
            reasoning_text: self.reasoning_text,
            tool_calls,
            usage,
        })
    }
}

pub(crate) fn parse_anthropic_sse_bytes(
    raw_sse: &[u8],
    delta_tx: &mpsc::UnboundedSender<StreamDelta>,
) -> std::result::Result<ProviderTurnOutput, ProviderError> {
    let mut sse = SseLineParser::default();
    let mut acc = AnthStreamAccumulator::default();
    for (_ev_name, data) in sse.feed(raw_sse) {
        if data.is_empty() {
            continue;
        }
        if let Ok(ev) = serde_json::from_str::<Value>(&data) {
            acc.feed_event(&ev, delta_tx)?;
        }
    }
    acc.finish()
}

pub(crate) async fn parse_anthropic_sse_response(
    resp: reqwest::Response,
    delta_tx: &mpsc::UnboundedSender<StreamDelta>,
    cancel: &CancellationToken,
) -> std::result::Result<ProviderTurnOutput, ProviderError> {
    let mut acc = AnthStreamAccumulator::default();
    let mut sse = SseLineParser::default();
    let mut resp = resp;
    while let Some(events) = sse.read_events(&mut resp, cancel).await? {
        for (_ev_name, data) in events {
            if data.is_empty() {
                continue;
            }
            let Ok(ev) = serde_json::from_str::<Value>(&data) else {
                continue;
            };
            acc.feed_event(&ev, delta_tx)?;
            if ev["type"] == "message_stop" {
                return acc.finish();
            }
        }
    }

    acc.finish()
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
    let payload = build_anthropic_payload(cfg, system_prompt, wire_items, tool_spec);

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

    parse_anthropic_sse_response(resp, delta_tx, cancel).await
}

/// Anthropic requires consecutive `user` messages (such as multiple `tool_result`s + post-turn status line)
/// to be merged into a single `role: "user"` message on the wire.
pub(crate) fn merge_anthropic_messages(items: &[Value]) -> Vec<Value> {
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
pub(crate) struct SseLineParser {
    buf: Vec<u8>,
    current_event: Option<String>,
    data_lines: Vec<String>,
    eof: bool,
}

impl SseLineParser {
    async fn read_events(
        &mut self,
        resp: &mut reqwest::Response,
        cancel: &CancellationToken,
    ) -> std::result::Result<Option<Vec<(Option<String>, String)>>, ProviderError> {
        if self.eof {
            return Ok(None);
        }
        if resp
            .headers()
            .get("content-type")
            .and_then(|h| h.to_str().ok())
            .is_some_and(|s| s.starts_with("application/json"))
        {
            let mut raw = Vec::new();
            while let Some(chunk) = tokio::select! {
                c = resp.chunk() => c.map_err(|e| ProviderError::Transport(e.to_string()))?,
                _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
            } {
                raw.extend_from_slice(&chunk);
            }
            self.eof = true;
            let data =
                String::from_utf8(raw).map_err(|e| ProviderError::Transport(e.to_string()))?;
            return Ok(Some(vec![(None, data)]));
        }
        let chunk = tokio::select! {
            c = resp.chunk() => c.map_err(|e| ProviderError::Transport(e.to_string()))?,
            _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
        };
        self.eof = chunk.is_none();
        Ok(Some(self.feed(chunk.as_deref().unwrap_or(b"\n\n"))))
    }

    pub(crate) fn feed(&mut self, chunk: &[u8]) -> Vec<(Option<String>, String)> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use tokio_tungstenite::tungstenite::http::Response;

    fn response(content_type: &str, body: &str) -> reqwest::Response {
        Response::builder()
            .header("content-type", content_type)
            .body(body.to_owned())
            .unwrap()
            .into()
    }

    fn sse(body: &str) -> reqwest::Response {
        response("text/event-stream", body)
    }

    #[tokio::test]
    async fn unfinished_streams_never_return_partial_tool_calls() {
        let (tx, _) = mpsc::unbounded_channel();
        let cancel = CancellationToken::new();
        let item =
            json!({"type": "function_call", "name": "bash", "call_id": "c1", "arguments": "{}"});
        let event = json!({"type": "response.output_item.done", "output_index": 0, "item": item});
        let body = format!("data: {event}\n\ndata: [DONE]\n\n");
        assert!(matches!(
            parse_openai_responses_sse_response(sse(&body), &tx, &cancel).await,
            Err(ProviderError::Transport(_))
        ));
        let chat =
            json!({"choices": [{"delta": {"tool_calls": [{"id": "c1", "function": item}]}}]});
        let body = format!("data: {chat}\n\n");
        assert!(matches!(
            parse_openai_chat_sse_response(sse(&body), &tx, &cancel).await,
            Err(ProviderError::Transport(_))
        ));
        let event = json!({"type": "content_block_start", "content_block": {"id": "c1", "type": "tool_use"}});
        let body = format!("data: {event}\n\n");
        assert!(matches!(
            parse_anthropic_sse_response(sse(&body), &tx, &cancel).await,
            Err(ProviderError::Transport(_))
        ));
        assert!(parse_anthropic_sse_bytes(body.as_bytes(), &tx).is_err());
    }

    #[tokio::test]
    async fn terminal_event_at_eof_and_event_field_are_recognized() {
        let (tx, _) = mpsc::unbounded_channel();
        let cancel = CancellationToken::new();
        let body = concat!(
            "event: response.output_text.delta\r\ndata: {\"delta\":\"ответ\"}\r\n\r\n",
            "event: response.completed\r\ndata: {\"response\":{\"usage\":{\"output_tokens\":5}}}"
        );
        let out = parse_openai_responses_sse_response(sse(body), &tx, &cancel)
            .await
            .unwrap();
        assert_eq!(out.assistant_text, "ответ");
        assert_eq!(out.usage.output_tokens, 5);
        let body = "data: {\"type\":\"message_stop\"}";
        assert!(parse_anthropic_sse_response(sse(body), &tx, &cancel)
            .await
            .is_ok());
    }

    #[tokio::test]
    async fn chat_errors_inside_successful_http_responses_are_propagated() {
        let (tx, _) = mpsc::unbounded_channel();
        let cancel = CancellationToken::new();
        let body = "data: {\"error\":{\"code\":429}}\n\ndata: [DONE]\n\n";
        assert!(matches!(
            parse_openai_chat_sse_response(sse(body), &tx, &cancel).await,
            Err(ProviderError::Http {
                status: 429,
                retryable: true,
                ..
            })
        ));
    }

    #[tokio::test]
    async fn non_streamed_compatible_endpoints_keep_complete_answers_and_vendor_tool_fields() {
        let (tx, _) = mpsc::unbounded_channel();
        let cancel = CancellationToken::new();
        let calls = json!([{
            "id": "c1", "function": {"name": "bash", "arguments": "{}"},
            "extra_content": {"google": {"thought_signature": "example"}}
        }]);
        let body =
            json!({"choices": [{"message": {"tool_calls": calls}, "finish_reason": "tool_calls"}]});
        let resp = response("application/json; charset=utf-8", &body.to_string());
        let out = parse_openai_chat_sse_response(resp, &tx, &cancel)
            .await
            .unwrap();
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(
            out.new_transcript_items[0]["tool_calls"][0]["extra_content"],
            calls[0]["extra_content"]
        );

        let body = json!({"status": "completed", "output": [
            {"type": "message", "role": "assistant", "content": [{"text": "один "}]},
            {"type": "message", "role": "assistant", "content": [{"text": "два"}]}
        ]});
        let resp = response("application/json", &body.to_string());
        let out = parse_openai_responses_sse_response(resp, &tx, &cancel)
            .await
            .unwrap();
        assert_eq!(out.assistant_text, "один два");
    }

    #[test]
    fn fallback_url_works_for_later_turns_and_existing_response_suffix() {
        assert_eq!(
            http_responses_url("wss://example.test/v1/responses/"),
            "https://example.test/v1/responses"
        );
        assert_eq!(
            http_responses_url("ws://localhost:9000"),
            "http://localhost:9000/responses"
        );
    }
}
