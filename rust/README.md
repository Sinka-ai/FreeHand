# Freehand — Rust + Ratatui + Axum + Tauri v2 Rewrite (`rust/`)

> *"Rewrite it in Rust"* — applied to [Microsoft Freehand](https://github.com/microsoft/FreeHand), preserving 100% of Freehand's **Bitter Lesson** design (~200-word runtime prompt, a single `bash` tool, model-edited `transcript.json`, post-turn token/cost/time meter, and shadow-git `/undo`) while replacing `Python + rich/prompt_toolkit + ThreadingHTTPServer + Electron 45` with a native Rust workspace.

---

## Workspace Architecture

```text
rust/
├── Cargo.toml
├── scripts/
│   ├── bundle_macos_app.sh     # Packages native Tauri v2 macOS Freehand.app (~16 MB)
│   └── bench_vs_python.py      # Reproducible side-by-side benchmark vs Python Freehand
└── crates/
    ├── freehand-core/          # Core ReAct loop, single `bash` tool (process groups + file-backed FDs for detached jobs + 2-stage truncation), SHA-256 `transcript.json` self-edit adoption & rollback, OpenAI Responses / Chat Completions / Anthropic SSE providers, `~/.freehand/` session & OAuth/API-key compatibility, shadow-git 3-way `/undo`
    ├── freehand-web/           # Loopback `axum` HTTP + SSE backend embedding all 25 assets from `src/freehand/web/`, Host/Origin CSRF defense, path-scoped tickets with `held` renewal, and Workbench APIs (files, git, integrated terminals)
    ├── freehand-cli/           # Single 8.6 MB `freehand` binary: headless (`-p`, `--json`), 60fps `ratatui` TUI (1/8-block meter bar, live context-edit spark banner, `/undo`, `/diff`, `/model`, `!cmd`), `freehand web`, `login`, `status`, `sessions`, `doctor`
    └── freehand-desktop/       # Native Tauri v2 desktop shell (`Freehand.app`, ~16 MB) booting `freehand-web` in-process on `127.0.0.1:0` with full `window.freehandDesktop` preload emulation & macOS `Overlay` hidden-inset titlebar
```

All crates read and write the exact same `~/.freehand/` directory (`config.json`, `auth.json`, `sessions/<id>/transcript.json`, `snapshots/`) as the Python implementation, so sessions started in Python resume seamlessly in Rust and vice versa.

---

## Real Benchmarks: Python vs Rust (Apple Silicon, macOS `aarch64`)

Reproduce anytime with `./.venv/bin/python rust/scripts/bench_vs_python.py`:

| Metric | Python (`0.1.6`) | Rust (`--release`, thin LTO) | Gain |
|---|---:|---:|---:|
| `freehand --version` (median cold start) | `63.96 ms` | **`6.24 ms`** | **10.2× faster** |
| `freehand status` (median cold start) | `66.87 ms` | **`5.98 ms`** | **11.2× faster** |
| `freehand doctor` (offline self-check) | `82.89 ms` | **`17.30 ms`** | **4.8× faster** |
| `freehand web` boot → first HTTP `200 OK` | `228.64 ms` | **`7.31 ms`** | **31.3× faster** |
| `freehand web` server RSS memory | `59.14 MB` | **`8.41 MB`** | **7.0× less RAM** |
| 2-turn headless ReAct loop (`0 ms` local mock SSE + `bash` + shadow `git`) | `321.87 ms` | **`140.78 ms`** | **2.3× faster** |
| CLI runtime footprint on disk | `41.61 MB` (`.venv`) + Python | **`8.64 MB`** (single binary, Web UI embedded) | **~5× smaller, 0 deps** |
| Desktop app bundle on disk | ~`400+ MB` (Electron 45 + Python) | **`15.98 MB`** (`Freehand.app`, Tauri v2) | **~25× smaller** |

### Does Rust make the AI agent solve benchmark tasks faster?
- **End-to-end LLM benchmark wall-clock time:** **~0% difference.** On real frontier tasks (mean `31.7 min` in the paper), 99% of wall-clock time is spent waiting on remote LLM token streaming over HTTPS and child `bash` processes (`pytest`, compilers, `git`). Shaving ~180 ms of harness overhead per turn is noise against multi-minute model inference.
- **Developer UX, memory, TUI responsiveness & distribution:** **Massive win.** Instant `<7 ms` CLI startup, `8.4 MB` RAM for the web server (down from `59 MB`), a `60 fps` zero-GIL `ratatui` terminal UI, and a standalone **`16 MB` Tauri v2 `Freehand.app`** replacing Electron 45 + bundled Python + `uv`.

---

## Build & Run

```bash
cd rust

# Run unit + end-to-end mock SSE & Web security tests
cargo test --workspace

# Build optimized release binaries (`freehand` + `freehand-desktop`)
cargo build --release --workspace

# Interactive 60fps Ratatui TUI
./target/release/freehand

# Headless mode (activity on stderr, final answer on stdout; add --json for NDJSON)
./target/release/freehand -p "explain the repository layout"

# Browser Web UI (serves embedded Freehand Web UI + Workbench on 127.0.0.1)
./target/release/freehand web

# Package & open native macOS Tauri v2 Desktop App (`Freehand.app`)
./scripts/bundle_macos_app.sh
open ./target/release/bundle/macos/Freehand.app
```
