use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::process::Command;

#[test]
fn headless_keeps_stdout_clean_and_reports_session_usage_on_resume() {
    let tmp = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for mut socket in listener.incoming().take(2).flatten() {
            let mut reader = BufReader::new(&socket);
            let mut length = 0;
            for line in reader.by_ref().lines().map_while(Result::ok) {
                if line.is_empty() {
                    break;
                }
                if let Some(size) = line.to_lowercase().strip_prefix("content-length:") {
                    length = size.trim().parse().unwrap();
                }
            }
            reader.read_exact(&mut vec![0; length]).unwrap();
            let text = json!({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]});
            let counts = json!({"choices": [], "usage": {
                "prompt_tokens": 1200, "prompt_tokens_details": {"cached_tokens": 500}, "completion_tokens": 4
            }});
            let body = format!("data: {text}\n\ndata: {counts}\n\ndata: [DONE]\n\n");
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        }
    });

    let run = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_freehand"))
            .current_dir(tmp.path())
            .env("FREEHAND_HOME", tmp.path().join("home"))
            .env_remove("OPENAI_API_KEY")
            .args(["-p", "reply ok"])
            .args(args)
            .output()
            .unwrap();
        assert!(output.status.success());
        output
    };
    let plain = run(&["--provider", "openai-chat", "--api-base", &base]);
    assert_eq!(plain.stdout, b"ok\n");
    assert!(String::from_utf8_lossy(&plain.stderr)
        .contains("in 1,200 · out 4 · cached 500 · 1,204 tokens"));

    let resumed = run(&["-c", "--json"]);
    let events: Vec<Value> = serde_json::Deserializer::from_slice(&resumed.stdout)
        .into_iter()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(events.iter().filter(|e| e["type"] == "result").count(), 1);
    let result = events.last().unwrap();
    assert_eq!(result["summary"], "ok");
    let usage = &result["usage"];
    assert_eq!(usage["input_tokens"], 2400);
    assert_eq!(usage["cached_tokens"], 1000);
    assert_eq!(usage["output_tokens"], 8);
    assert_eq!(usage["model_calls"], 2);
    assert_eq!(usage["tool_calls"], 0);
    assert!(usage["cost_usd"].is_number());
}
