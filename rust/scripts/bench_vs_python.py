#!/usr/bin/env python3
"""Head-to-head benchmark: Original Python Freehand vs Rust Rewrite (`freehand-cli`, `freehand-web`, `freehand-desktop`).

Measures on the same machine:
1. Cold-start CLI latency (`--version`, `status`, `doctor` — 15 runs each: median ms)
2. Pure Harness End-to-End ReAct Loop (`freehand -p` -> 1 bash tool call -> final reply against a 0ms localhost mock OpenAI Responses SSE server)
3. Web server boot-to-first-HTTP-200 latency + live RSS memory (`freehand web`)
4. Disk footprint (`.venv` vs standalone Rust CLI binary & native Tauri v2 `Freehand.app`)
"""
from __future__ import annotations

import http.server
import json
import os
import signal
import socketserver
import statistics
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PY_BIN = REPO_ROOT / ".venv" / "bin" / "freehand"
RS_CLI = REPO_ROOT / "rust" / "target" / "release" / "freehand"
RS_DESKTOP = REPO_ROOT / "rust" / "target" / "release" / "freehand-desktop"
RS_APP = REPO_ROOT / "rust" / "target" / "release" / "bundle" / "macos" / "Freehand.app"


def bench_cmd(argv: list[str], env: dict[str, str], runs: int = 15) -> tuple[float, float]:
    subprocess.run(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, check=False)
    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        subprocess.run(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, check=False)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times_ms), min(times_ms)


def rss_kb(pid: int) -> int:
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
    return int(out) if out else 0


def bench_web_server(argv: list[str], env: dict[str, str]) -> tuple[float, float]:
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline().strip()
        info = json.loads(line)
        url = info["url"]
        with urllib.request.urlopen(url, timeout=5) as resp:
            _ = resp.read()
        boot_ms = (time.perf_counter() - t0) * 1000.0
        time.sleep(0.15)
        mem_mb = rss_kb(proc.pid) / 1024.0
        return boot_ms, mem_mb
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


class MockResponsesServer:
    """Zero-latency local OpenAI Responses SSE server that triggers 1 `bash` call then finishes."""

    def __init__(self) -> None:
        self.calls = 0
        self.lock = threading.Lock()
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args: object) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    _ = self.rfile.read(length)
                with outer.lock:
                    n = outer.calls
                    outer.calls += 1

                if n % 2 == 0:
                    sse = (
                        'event: response.output_item.done\n'
                        'data: {"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"bash","arguments":"{\\"command\\":\\"echo ok\\"}"}}\n\n'
                        'event: response.completed\n'
                        'data: {"type":"response.completed","response":{"id":"resp_1","status":"completed","output":[{"type":"function_call","id":"fc_1","call_id":"call_1","name":"bash","arguments":"{\\"command\\":\\"echo ok\\"}"}],"usage":{"input_tokens":300,"input_tokens_details":{"cached_tokens":0},"output_tokens":20}}}\n\n'
                    ).encode()
                else:
                    sse = (
                        'event: response.output_text.delta\n'
                        'data: {"type":"response.output_text.delta","delta":"BENCH_OK"}\n\n'
                        'event: response.output_item.done\n'
                        'data: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"BENCH_OK"}]}}\n\n'
                        'event: response.completed\n'
                        'data: {"type":"response.completed","response":{"id":"resp_2","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"BENCH_OK"}]}],"usage":{"input_tokens":350,"input_tokens_details":{"cached_tokens":250},"output_tokens":5}}}\n\n'
                    ).encode()

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse)))
                self.end_headers()
                self.wfile.write(sse)

        self.httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def dir_size_mb(path: Path) -> float:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            fp = Path(root) / f
            if not fp.is_symlink():
                total += fp.stat().st_size
    return total / (1024.0 * 1024.0)


def main() -> None:
    assert PY_BIN.exists(), f"Missing Python binary at {PY_BIN}"
    assert RS_CLI.exists(), f"Missing Rust binary at {RS_CLI}"

    mock = MockResponsesServer()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            env = os.environ.copy()
            env["FREEHAND_HOME"] = str(Path(tmp) / "fh_home")
            env["BENCH_API_KEY"] = "sk-bench-key"
            env["OPENAI_API_KEY"] = "sk-bench-key"

            py_ver_med, _ = bench_cmd([str(PY_BIN), "--version"], env)
            rs_ver_med, _ = bench_cmd([str(RS_CLI), "--version"], env)

            py_st_med, _ = bench_cmd([str(PY_BIN), "status"], env)
            rs_st_med, _ = bench_cmd([str(RS_CLI), "status"], env)

            py_doc_med, _ = bench_cmd([str(PY_BIN), "doctor"], env)
            rs_doc_med, _ = bench_cmd([str(RS_CLI), "doctor"], env)

            api_base = f"http://127.0.0.1:{mock.port}/v1"
            py_loop_args = [
                str(PY_BIN),
                "--provider", "openai-responses",
                "--api-base", api_base,
                "--api-key-env", "BENCH_API_KEY",
                "--model", "gpt-6-astra",
                "-p", "run echo ok",
            ]
            rs_loop_args = [
                str(RS_CLI),
                "--provider", "openai-responses",
                "--api-base", api_base,
                "--api-key-env", "BENCH_API_KEY",
                "--model", "gpt-6-astra",
                "-p", "run echo ok",
            ]

            # Verify both produce BENCH_OK and benchmark 5 end-to-end 2-turn ReAct runs
            py_out = subprocess.check_output(py_loop_args, cwd=work, env=env, stderr=subprocess.DEVNULL, text=True).strip()
            rs_out = subprocess.check_output(rs_loop_args, cwd=work, env=env, stderr=subprocess.DEVNULL, text=True).strip()
            assert "BENCH_OK" in py_out, f"Unexpected Python output: {py_out}"
            assert "BENCH_OK" in rs_out, f"Unexpected Rust output: {rs_out}"

            py_loop_times = []
            rs_loop_times = []
            for _ in range(5):
                t0 = time.perf_counter()
                subprocess.run(py_loop_args, cwd=work, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                py_loop_times.append((time.perf_counter() - t0) * 1000.0)

                t0 = time.perf_counter()
                subprocess.run(rs_loop_args, cwd=work, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                rs_loop_times.append((time.perf_counter() - t0) * 1000.0)

            py_web_ms, py_web_mb = bench_web_server([str(PY_BIN), "web", "--no-open", "--json"], env)
            rs_web_ms, rs_web_mb = bench_web_server([str(RS_CLI), "web", "--no-open", "--json"], env)
    finally:
        mock.close()

    venv_mb = dir_size_mb(REPO_ROOT / ".venv")
    rs_cli_mb = RS_CLI.stat().st_size / (1024.0 * 1024.0)
    rs_desk_mb = RS_DESKTOP.stat().st_size / (1024.0 * 1024.0) if RS_DESKTOP.exists() else 0.0
    rs_app_mb = dir_size_mb(RS_APP) if RS_APP.exists() else 0.0

    py_loop_med = statistics.median(py_loop_times)
    rs_loop_med = statistics.median(rs_loop_times)

    report = {
        "cli_version_median_ms": {
            "python": round(py_ver_med, 2),
            "rust": round(rs_ver_med, 2),
            "speedup_x": round(py_ver_med / rs_ver_med, 1),
        },
        "cli_status_median_ms": {
            "python": round(py_st_med, 2),
            "rust": round(rs_st_med, 2),
            "speedup_x": round(py_st_med / rs_st_med, 1),
        },
        "cli_doctor_median_ms": {
            "python": round(py_doc_med, 2),
            "rust": round(rs_doc_med, 2),
            "speedup_x": round(py_doc_med / rs_doc_med, 1),
        },
        "e2e_headless_2turn_react_loop_0ms_mock_llm_ms": {
            "python": round(py_loop_med, 2),
            "rust": round(rs_loop_med, 2),
            "speedup_x": round(py_loop_med / rs_loop_med, 1),
        },
        "web_boot_to_first_http200_ms": {
            "python": round(py_web_ms, 2),
            "rust": round(rs_web_ms, 2),
            "speedup_x": round(py_web_ms / rs_web_ms, 1),
        },
        "web_server_rss_memory_mb": {
            "python": round(py_web_mb, 2),
            "rust": round(rs_web_mb, 2),
            "reduction_x": round(py_web_mb / max(rs_web_mb, 0.1), 1),
        },
        "disk_footprint_mb": {
            "python_venv_mb": round(venv_mb, 2),
            "rust_cli_single_binary_mb": round(rs_cli_mb, 2),
            "rust_tauri_desktop_binary_mb": round(rs_desk_mb, 2),
            "rust_tauri_macos_app_bundle_mb": round(rs_app_mb, 2),
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
