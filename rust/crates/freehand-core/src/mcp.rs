use crate::config::UserConfig;
use crate::VERSION;
use anyhow::{anyhow, bail, Context, Result};
use base64::Engine;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fs;
use std::path::Path;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

pub const MCP_PROTOCOL_VERSION: &str = "2025-06-18";
pub const DEFAULT_MCP_TIMEOUT_S: u64 = 120;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct McpServerConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub persistent: bool,
}

fn is_false(b: &bool) -> bool {
    !*b
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerInfo {
    pub name: String,
    pub transport: String,
    pub target: String,
    pub config: McpServerConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolInfo {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(rename = "inputSchema", default = "empty_object")]
    pub input_schema: Value,
}

fn empty_object() -> Value {
    json!({})
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpCallResult {
    pub raw: Value,
    pub text: String,
    pub is_error: bool,
}

/// Expands `${VAR_NAME}` placeholders from the current process environment (unset variables expand to `""`).
pub fn expand_env_placeholders(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if i + 2 < bytes.len() && bytes[i] == b'$' && bytes[i + 1] == b'{' {
            if let Some(rel_end) = raw[i + 2..].find('}') {
                let var_name = &raw[i + 2..i + 2 + rel_end];
                let valid = !var_name.is_empty()
                    && var_name
                        .chars()
                        .next()
                        .map(|c| c.is_ascii_alphabetic() || c == '_')
                        .unwrap_or(false)
                    && var_name
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_');
                if valid {
                    if let Ok(val) = std::env::var(var_name) {
                        out.push_str(&val);
                    }
                    i += 3 + rel_end;
                    continue;
                }
            }
        }
        let ch = raw[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn validate_server_name(name: &str) -> Result<()> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        bail!("MCP server name cannot be empty");
    }
    let mut chars = trimmed.chars();
    let first = chars.next().unwrap();
    if !first.is_ascii_alphanumeric() {
        bail!("MCP server name must start with an ASCII letter or digit");
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-')) {
        bail!("MCP server name may only contain letters, digits, '_', '.', and '-'");
    }
    Ok(())
}

/// Adds or updates an MCP server definition in `~/.freehand/config.json`.
pub fn add_mcp_server(name: &str, spec: McpServerConfig) -> Result<()> {
    validate_server_name(name)?;
    let has_cmd = spec
        .command
        .as_deref()
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false);
    let has_url = spec
        .url
        .as_deref()
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false);
    if !has_cmd && !has_url {
        bail!("MCP server '{name}' requires either a 'command' (stdio) or 'url' (HTTP)");
    }
    if has_cmd && has_url {
        bail!("MCP server '{name}' cannot specify both 'command' and 'url'");
    }
    let mut cfg = UserConfig::load();
    cfg.mcp_servers
        .insert(name.trim().to_string(), serde_json::to_value(&spec)?);
    cfg.save()
}

/// Removes an MCP server from `~/.freehand/config.json`. Returns `Ok(true)` if it existed.
pub fn remove_mcp_server(name: &str) -> Result<bool> {
    let mut cfg = UserConfig::load();
    let existed = cfg.mcp_servers.remove(name.trim()).is_some();
    if existed {
        cfg.save()?;
    }
    Ok(existed)
}

/// Lists all valid configured MCP servers from `~/.freehand/config.json`.
pub fn list_mcp_servers() -> Vec<McpServerInfo> {
    let cfg = UserConfig::load();
    let mut out = Vec::new();
    for (name, val) in &cfg.mcp_servers {
        let Ok(spec) = serde_json::from_value::<McpServerConfig>(val.clone()) else {
            continue;
        };
        if let Some(ref url) = spec.url {
            if !url.trim().is_empty() {
                out.push(McpServerInfo {
                    name: name.clone(),
                    transport: "http".into(),
                    target: url.trim().to_string(),
                    config: spec,
                });
                continue;
            }
        }
        if let Some(ref cmd) = spec.command {
            if !cmd.trim().is_empty() {
                let target = if spec.args.is_empty() {
                    cmd.trim().to_string()
                } else {
                    format!("{} {}", cmd.trim(), spec.args.join(" "))
                };
                out.push(McpServerInfo {
                    name: name.clone(),
                    transport: "stdio".into(),
                    target,
                    config: spec,
                });
            }
        }
    }
    out
}

pub fn get_mcp_server(name: &str) -> Result<McpServerConfig> {
    let cfg = UserConfig::load();
    let val = cfg
        .mcp_servers
        .get(name.trim())
        .ok_or_else(|| anyhow!("unknown MCP server '{name}'"))?;
    let spec: McpServerConfig = serde_json::from_value(val.clone())
        .with_context(|| format!("invalid MCP config for '{name}'"))?;
    if spec.command.is_none() && spec.url.is_none() {
        bail!("MCP server '{name}' has neither 'command' nor 'url'");
    }
    Ok(spec)
}

// =========================================================================
// Transports (Stdio & Streamable HTTP)
// =========================================================================

struct StdioTransport {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout_lines: tokio::io::Lines<BufReader<ChildStdout>>,
    diagnostics: Arc<Mutex<VecDeque<String>>>,
}

impl StdioTransport {
    fn spawn(spec: &McpServerConfig) -> Result<Self> {
        let cmd_str = spec
            .command
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| anyhow!("stdio MCP server missing 'command'"))?;

        let mut cmd = Command::new(cmd_str);
        cmd.args(&spec.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        for (k, v) in &spec.env {
            cmd.env(k, expand_env_placeholders(v));
        }
        if let Some(ref dir) = spec.cwd {
            if !dir.trim().is_empty() {
                cmd.current_dir(dir.trim());
            }
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("could not start MCP server `{cmd_str}`"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow!("failed opening MCP child stdin"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("failed opening MCP child stdout"))?;
        let stderr = child.stderr.take();

        let diagnostics: Arc<Mutex<VecDeque<String>>> =
            Arc::new(Mutex::new(VecDeque::with_capacity(40)));
        if let Some(err_pipe) = stderr {
            let diag_clone = Arc::clone(&diagnostics);
            tokio::spawn(async move {
                let mut lines = BufReader::new(err_pipe).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    if let Ok(mut g) = diag_clone.lock() {
                        if g.len() >= 40 {
                            g.pop_front();
                        }
                        g.push_back(line);
                    }
                }
            });
        }

        Ok(Self {
            child,
            stdin: Some(stdin),
            stdout_lines: BufReader::new(stdout).lines(),
            diagnostics,
        })
    }

    fn diag_suffix(&self) -> String {
        let Ok(g) = self.diagnostics.lock() else {
            return String::new();
        };
        if g.is_empty() {
            return String::new();
        }
        let joined: Vec<&str> = g.iter().map(|s| s.as_str()).collect();
        let tail = joined.join("\n");
        if tail.trim().is_empty() {
            String::new()
        } else {
            let start = tail.len().saturating_sub(2000);
            let safe = tail
                .char_indices()
                .map(|(i, _)| i)
                .find(|&i| i >= start)
                .unwrap_or(0);
            format!("; server stderr:\n{}", &tail[safe..])
        }
    }

    async fn send(&mut self, msg: &Value) -> Result<()> {
        if self.stdin.is_none() {
            bail!("MCP server stdin is closed{}", self.diag_suffix());
        }
        let mut line = serde_json::to_vec(msg)?;
        line.push(b'\n');
        let write_res = match self.stdin.as_mut() {
            Some(stdin) => match stdin.write_all(&line).await {
                Ok(()) => stdin.flush().await,
                Err(e) => Err(e),
            },
            None => unreachable!(),
        };
        write_res.with_context(|| format!("MCP server stopped{}", self.diag_suffix()))?;
        Ok(())
    }

    async fn receive(&mut self, timeout_s: u64) -> Result<Value> {
        let dur = Duration::from_secs(timeout_s.max(1));
        loop {
            let line_res = tokio::time::timeout(dur, self.stdout_lines.next_line()).await;
            match line_res {
                Err(_) => {
                    bail!(
                        "no answer from MCP server in {}s{}",
                        timeout_s,
                        self.diag_suffix()
                    );
                }
                Ok(Err(e)) => {
                    bail!("error reading MCP server output: {e}{}", self.diag_suffix());
                }
                Ok(Ok(None)) => {
                    let status =
                        tokio::time::timeout(Duration::from_millis(200), self.child.wait())
                            .await
                            .ok()
                            .and_then(|r| r.ok())
                            .and_then(|s| s.code());
                    match status {
                        Some(code) => bail!(
                            "MCP server stopped (exit status {code}){}",
                            self.diag_suffix()
                        ),
                        None => bail!(
                            "MCP server closed stdout before replying{}",
                            self.diag_suffix()
                        ),
                    }
                }
                Ok(Ok(Some(raw))) => {
                    let trimmed = raw.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    match serde_json::from_str::<Value>(trimmed) {
                        Ok(v) if v.is_object() => return Ok(v),
                        _ => {
                            if let Ok(mut g) = self.diagnostics.lock() {
                                if g.len() >= 40 {
                                    g.pop_front();
                                }
                                g.push_back(trimmed.to_string());
                            }
                        }
                    }
                }
            }
        }
    }

    async fn close(&mut self) {
        self.stdin.take();
        if tokio::time::timeout(Duration::from_secs(2), self.child.wait())
            .await
            .is_err()
        {
            let _ = self.child.kill().await;
            let _ = self.child.wait().await;
        }
    }
}

struct HttpTransport {
    client: reqwest::Client,
    url: String,
    headers: BTreeMap<String, String>,
    session_id: Option<String>,
    protocol_version: Option<String>,
    inbox: VecDeque<Value>,
}

impl HttpTransport {
    fn new(spec: &McpServerConfig, timeout_s: u64) -> Result<Self> {
        let url = spec
            .url
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| anyhow!("HTTP MCP server missing 'url'"))?
            .trim()
            .to_string();
        let mut headers = BTreeMap::new();
        for (k, v) in &spec.headers {
            headers.insert(k.clone(), expand_env_placeholders(v));
        }
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(20))
            .timeout(Duration::from_secs(timeout_s.max(5)))
            .user_agent(format!("freehand/{VERSION}"))
            .build()?;

        Ok(Self {
            client,
            url,
            headers,
            session_id: None,
            protocol_version: None,
            inbox: VecDeque::new(),
        })
    }

    fn ingest_json_text(&mut self, text: &str) {
        let Ok(parsed) = serde_json::from_str::<Value>(text) else {
            return;
        };
        match parsed {
            Value::Array(arr) => {
                for item in arr {
                    if item.is_object() {
                        self.inbox.push_back(item);
                    }
                }
            }
            obj @ Value::Object(_) => {
                self.inbox.push_back(obj);
            }
            _ => {}
        }
    }

    fn has_wanted_reply(&self, wanted_id: Option<u64>) -> bool {
        let Some(wid) = wanted_id else {
            return true;
        };
        self.inbox.iter().any(|m| {
            m.get("id").and_then(|v| v.as_u64()) == Some(wid)
                && m.get("method").is_none()
                && (m.get("result").is_some() || m.get("error").is_some())
        })
    }

    async fn send(&mut self, msg: &Value, timeout_s: u64) -> Result<()> {
        let wanted_id = if msg.get("method").is_some() {
            msg.get("id").and_then(|v| v.as_u64())
        } else {
            None
        };

        let mut req = self
            .client
            .post(&self.url)
            .timeout(Duration::from_secs(timeout_s.max(1)))
            .header("Content-Type", "application/json")
            .header("Accept", "application/json, text/event-stream");

        for (k, v) in &self.headers {
            req = req.header(k, v);
        }
        if let Some(ref sid) = self.session_id {
            req = req.header("Mcp-Session-Id", sid);
        }
        if let Some(ref ver) = self.protocol_version {
            req = req.header("MCP-Protocol-Version", ver);
        }

        let resp = req
            .json(msg)
            .send()
            .await
            .with_context(|| format!("could not reach MCP server at {}", self.url))?;

        let status = resp.status().as_u16();
        if matches!(status, 301 | 302 | 303 | 307 | 308) {
            let loc = resp
                .headers()
                .get("location")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("another address");
            bail!(
                "MCP server redirected (HTTP {status}) to {loc}; redirects are not followed to protect configured headers"
            );
        }
        if !(200..300).contains(&status) {
            let detail = resp.text().await.unwrap_or_default();
            let short: String = detail.trim().chars().take(500).collect();
            if short.is_empty() {
                bail!("MCP server answered HTTP {status}");
            } else {
                bail!("MCP server answered HTTP {status}: {short}");
            }
        }

        if let Some(sid) = resp
            .headers()
            .get("mcp-session-id")
            .and_then(|v| v.to_str().ok())
            .filter(|s| !s.trim().is_empty())
        {
            self.session_id = Some(sid.trim().to_string());
        }

        let content_type = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_lowercase();

        if content_type == "text/event-stream" {
            let mut stream = resp.bytes_stream();
            let mut line_buf: Vec<u8> = Vec::new();
            let mut data_lines: Vec<String> = Vec::new();

            'outer: while let Some(chunk_res) = stream.next().await {
                let chunk = chunk_res.context("error reading MCP SSE stream")?;
                line_buf.extend_from_slice(&chunk);
                while let Some(pos) = line_buf.iter().position(|&b| b == b'\n') {
                    let mut raw_line: Vec<u8> = line_buf.drain(..=pos).collect();
                    while matches!(raw_line.last(), Some(b'\n' | b'\r')) {
                        raw_line.pop();
                    }
                    let line = String::from_utf8_lossy(&raw_line);
                    if line.is_empty() {
                        if !data_lines.is_empty() {
                            let joined = data_lines.join("\n");
                            data_lines.clear();
                            self.ingest_json_text(&joined);
                            if self.has_wanted_reply(wanted_id) {
                                break 'outer;
                            }
                        }
                    } else if let Some(d) = line.strip_prefix("data:") {
                        data_lines.push(d.trim_start().to_string());
                    }
                }
            }
            if !data_lines.is_empty() {
                self.ingest_json_text(&data_lines.join("\n"));
            }
        } else {
            let body = resp.text().await.unwrap_or_default();
            if !body.trim().is_empty() {
                self.ingest_json_text(&body);
            }
        }

        Ok(())
    }

    fn receive(&mut self) -> Result<Value> {
        self.inbox.pop_front().ok_or_else(|| {
            anyhow!("MCP server response did not contain the expected JSON-RPC reply")
        })
    }
}

enum McpTransport {
    Stdio(StdioTransport),
    Http(HttpTransport),
}

/// Connected MCP JSON-RPC 2.0 client session supporting both `stdio` and Streamable `HTTP` servers.
pub struct McpClient {
    pub name: String,
    timeout_s: u64,
    next_id: u64,
    transport: McpTransport,
}

impl McpClient {
    pub async fn connect(name: &str, spec: &McpServerConfig, timeout_s: u64) -> Result<Self> {
        let eff_timeout = if timeout_s == 0 {
            DEFAULT_MCP_TIMEOUT_S
        } else {
            timeout_s
        };
        let transport = if spec
            .url
            .as_deref()
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false)
        {
            McpTransport::Http(HttpTransport::new(spec, eff_timeout)?)
        } else {
            McpTransport::Stdio(StdioTransport::spawn(spec)?)
        };

        let mut client = Self {
            name: name.to_string(),
            timeout_s: eff_timeout,
            next_id: 0,
            transport,
        };

        match client.initialize_handshake().await {
            Ok(()) => Ok(client),
            Err(err) => {
                client.close().await;
                Err(err)
            }
        }
    }

    async fn initialize_handshake(&mut self) -> Result<()> {
        let hello = self
            .request(
                "initialize",
                Some(json!({
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {
                        "name": "freehand",
                        "version": VERSION,
                    }
                })),
            )
            .await?;

        if let McpTransport::Http(ref mut http) = self.transport {
            let negotiated = hello
                .get("protocolVersion")
                .and_then(|v| v.as_str())
                .unwrap_or(MCP_PROTOCOL_VERSION);
            http.protocol_version = Some(negotiated.to_string());
        }

        self.send_raw(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }))
        .await
    }

    async fn send_raw(&mut self, msg: &Value) -> Result<()> {
        match self.transport {
            McpTransport::Stdio(ref mut s) => s.send(msg).await,
            McpTransport::Http(ref mut h) => h.send(msg, self.timeout_s).await,
        }
    }

    async fn recv_raw(&mut self) -> Result<Value> {
        match self.transport {
            McpTransport::Stdio(ref mut s) => s.receive(self.timeout_s).await,
            McpTransport::Http(ref mut h) => h.receive(),
        }
    }

    /// Sends a JSON-RPC 2.0 request and waits for its matching response, answering server `ping`s
    /// and rejecting unsupported server-to-client calls (`-32601`).
    pub async fn request(&mut self, method: &str, params: Option<Value>) -> Result<Value> {
        self.next_id += 1;
        let wanted = self.next_id;
        let mut req_obj = json!({
            "jsonrpc": "2.0",
            "id": wanted,
            "method": method,
        });
        if let Some(p) = params {
            req_obj["params"] = p;
        }
        self.send_raw(&req_obj).await?;

        loop {
            let msg = self.recv_raw().await?;
            if let Some(srv_method) = msg.get("method").and_then(|m| m.as_str()) {
                if let Some(srv_id) = msg.get("id") {
                    let reply = if srv_method == "ping" {
                        json!({
                            "jsonrpc": "2.0",
                            "id": srv_id,
                            "result": {}
                        })
                    } else {
                        json!({
                            "jsonrpc": "2.0",
                            "id": srv_id,
                            "error": {
                                "code": -32601,
                                "message": "not supported by this client"
                            }
                        })
                    };
                    self.send_raw(&reply).await?;
                }
                continue;
            }

            if msg.get("id").and_then(|v| v.as_u64()) != Some(wanted) {
                continue;
            }

            if let Some(err) = msg.get("error") {
                if !err.is_null() {
                    let err_msg = err
                        .get("message")
                        .and_then(|m| m.as_str())
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| err.to_string());
                    bail!("MCP error from '{}': {}", self.name, err_msg);
                }
            }

            return Ok(msg.get("result").cloned().unwrap_or_else(|| json!({})));
        }
    }

    /// Lists all tools advertised by the MCP server, following `nextCursor` pagination up to 50 pages.
    pub async fn list_tools(&mut self) -> Result<Vec<McpToolInfo>> {
        let mut tools = Vec::new();
        let mut cursor: Option<String> = None;
        let mut seen_cursors: HashSet<String> = HashSet::new();

        for _ in 0..50 {
            let params = cursor.as_ref().map(|c| json!({ "cursor": c }));
            let page = self.request("tools/list", params).await?;
            if let Some(arr) = page.get("tools").and_then(|t| t.as_array()) {
                for item in arr {
                    let Some(tname) = item.get("name").and_then(|n| n.as_str()) else {
                        continue;
                    };
                    if tname.trim().is_empty() {
                        continue;
                    }
                    let desc = item
                        .get("description")
                        .and_then(|d| d.as_str())
                        .map(|s| s.to_string());
                    let schema = item
                        .get("inputSchema")
                        .cloned()
                        .unwrap_or_else(|| json!({ "type": "object" }));
                    tools.push(McpToolInfo {
                        name: tname.to_string(),
                        description: desc,
                        input_schema: schema,
                    });
                }
            }

            match page.get("nextCursor") {
                None | Some(Value::Null) => return Ok(tools),
                Some(Value::String(s)) if s.is_empty() => return Ok(tools),
                Some(Value::String(next_c)) => {
                    if !seen_cursors.insert(next_c.clone()) {
                        bail!(
                            "MCP server '{}' returned a repeated tools/list cursor",
                            self.name
                        );
                    }
                    cursor = Some(next_c.clone());
                }
                _ => bail!(
                    "MCP server '{}' returned an invalid tools/list nextCursor",
                    self.name
                ),
            }
        }
        bail!("MCP server '{}' tool list exceeded 50 pages", self.name);
    }

    /// Invokes `tools/call` on the connected MCP server and renders content parts to text.
    pub async fn call_tool(&mut self, tool: &str, arguments: Value) -> Result<McpCallResult> {
        let raw = self
            .request(
                "tools/call",
                Some(json!({
                    "name": tool,
                    "arguments": arguments,
                })),
            )
            .await?;
        let is_error = raw
            .get("isError")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let text = format_mcp_result_text(&raw, None);
        Ok(McpCallResult {
            raw,
            text,
            is_error,
        })
    }

    pub async fn close(mut self) {
        if let McpTransport::Stdio(ref mut s) = self.transport {
            s.close().await;
        }
    }
}

/// Converts an MCP `tools/call` result object (`content` blocks / `structuredContent`) into human/model-readable text.
pub fn format_mcp_result_text(result: &Value, save_dir: Option<&Path>) -> String {
    let mut out: Vec<String> = Vec::new();
    if let Some(parts) = result.get("content").and_then(|c| c.as_array()) {
        for part in parts {
            let kind = part.get("type").and_then(|t| t.as_str()).unwrap_or("");
            match kind {
                "text" => {
                    out.push(
                        part.get("text")
                            .and_then(|t| t.as_str())
                            .unwrap_or("")
                            .to_string(),
                    );
                }
                "image" | "audio" if part.get("data").and_then(|d| d.as_str()).is_some() => {
                    let b64 = part.get("data").and_then(|d| d.as_str()).unwrap();
                    let mime = part
                        .get("mimeType")
                        .and_then(|m| m.as_str())
                        .unwrap_or("application/octet-stream");
                    let subtype = mime.split('/').nth(1).unwrap_or(mime);
                    let raw_ext = subtype
                        .split('+')
                        .next()
                        .unwrap_or(subtype)
                        .split(';')
                        .next()
                        .unwrap_or(subtype)
                        .trim()
                        .to_lowercase();
                    let ext = if !raw_ext.is_empty()
                        && raw_ext.len() <= 10
                        && raw_ext.chars().all(|c| c.is_ascii_alphanumeric())
                    {
                        raw_ext
                    } else {
                        "bin".to_string()
                    };
                    let folder = match save_dir {
                        Some(d) => d.to_path_buf(),
                        None => std::env::temp_dir()
                            .join(format!("freehand-mcp-{}", std::process::id())),
                    };
                    let _ = fs::create_dir_all(&folder);
                    let file_path = folder.join(format!("{kind}-{}.{ext}", out.len() + 1));
                    match base64::engine::general_purpose::STANDARD.decode(b64) {
                        Ok(bytes) => match fs::write(&file_path, bytes) {
                            Ok(()) => out.push(format!(
                                "[{kind} ({mime}) saved to {}]",
                                file_path.display()
                            )),
                            Err(e) => {
                                out.push(format!("[{kind} ({mime}) could not be saved: {e}]"))
                            }
                        },
                        Err(e) => out.push(format!("[{kind} ({mime}) invalid base64: {e}]")),
                    }
                }
                "resource" => {
                    if let Some(res) = part.get("resource").and_then(|r| r.as_object()) {
                        if let Some(t) = res.get("text").and_then(|v| v.as_str()) {
                            out.push(t.to_string());
                        } else {
                            let uri = res.get("uri").and_then(|v| v.as_str()).unwrap_or("");
                            out.push(format!("[resource {uri}]"));
                        }
                    } else {
                        out.push(part.to_string());
                    }
                }
                "resource_link" => {
                    let uri = part.get("uri").and_then(|v| v.as_str()).unwrap_or("");
                    out.push(format!("[resource {uri}]"));
                }
                _ => out.push(part.to_string()),
            }
        }
    }

    if out.is_empty() {
        if let Some(sc) = result.get("structuredContent") {
            if !sc.is_null() {
                if let Ok(pretty) = serde_json::to_string_pretty(sc) {
                    out.push(pretty);
                }
            }
        }
    }

    out.join("\n")
}

/// Connects to configured MCP server `name`, lists all its tools, and shuts down cleanly.
pub async fn list_mcp_tools(name: &str, timeout_s: u64) -> Result<Vec<McpToolInfo>> {
    let spec = get_mcp_server(name)?;
    list_mcp_tools_with_config(name, &spec, timeout_s).await
}

pub async fn list_mcp_tools_with_config(
    name: &str,
    spec: &McpServerConfig,
    timeout_s: u64,
) -> Result<Vec<McpToolInfo>> {
    let mut client = McpClient::connect(name, spec, timeout_s).await?;
    let res = client.list_tools().await;
    client.close().await;
    res
}

/// Connects to configured MCP server `name`, invokes `tool` with JSON arguments `args_json` (defaults to `{}` when empty),
/// and shuts down cleanly.
pub async fn call_mcp_tool(
    name: &str,
    tool: &str,
    args_json: &str,
    timeout_s: u64,
) -> Result<McpCallResult> {
    let trimmed = args_json.trim();
    let parsed_args: Value = if trimmed.is_empty() {
        json!({})
    } else {
        serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSON arguments for MCP tool '{tool}': {trimmed}"))?
    };
    if !parsed_args.is_object() {
        bail!("MCP tool arguments must be a JSON object ({{...}})");
    }
    let spec = get_mcp_server(name)?;
    call_mcp_tool_with_config(name, &spec, tool, parsed_args, timeout_s).await
}

pub async fn call_mcp_tool_with_config(
    name: &str,
    spec: &McpServerConfig,
    tool: &str,
    arguments: Value,
    timeout_s: u64,
) -> Result<McpCallResult> {
    let mut client = McpClient::connect(name, spec, timeout_s).await?;
    let res = client.call_tool(tool, arguments).await;
    client.close().await;
    res
}
