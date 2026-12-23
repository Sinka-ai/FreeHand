# Freehand Rust Edition

Версия Freehand на Rust включает CLI, терминальный интерфейс Ratatui, веб-сервер Axum и приложение Tauri для macOS.
[Релизы для Apple Silicon](https://github.com/Sinka-ai/FreeHand/releases/latest) содержат DMG, PKG, ZIP, архив CLI
и контрольные суммы SHA-256. Собирать из корня каталога `rust/`, сохраняя исходные каталоги репозитория.
Интерфейс и ресурсы входят в бинарные файлы во время сборки.

Профиль и сеансы по умолчанию общие с [исходным Freehand](https://github.com/microsoft/FreeHand).
Для отдельного профиля задайте `FREEHAND_HOME`. Веб-интерфейс запрашивает доверие при первом сообщении
в новой папке. CLI учитывает этот выбор при загрузке инструкций проекта.

## Голосовой ввод в приложении Tauri

На Linux (glibc, x86-64 и ARM64) и macOS (Apple Silicon) нажмите микрофон рядом с кнопкой вложений
или `Ctrl+Shift+D` (`⌘⇧D` на Mac). При первом запуске подтвердите загрузку
[потоковой версии GigaAM v4 RNN-T INT8](https://huggingface.co/pdasilem/gigaam-v4-rnnt-stream-int8-onnx)
с Hugging Face (251 МБ). Приложение проверяет SHA-256 файлов и хранит их в
`~/.freehand/models/gigaam-v4-rnnt-stream-int8/` (или в `models/` внутри `FREEHAND_HOME`).

После установки нажмите микрофон ещё раз и дождитесь индикатора записи. Используется системный микрофон
по умолчанию. Русская и английская речь распознаются локально на CPU. Аудио не сохраняется и не отправляется.
Нажмите галочку или повторите сочетание клавиш, чтобы вставить текст в позицию курсора или заменить выделение.
`Esc` отменяет запись. Через пять минут диктовка завершается автоматически. Сообщение не отправляется:
получившийся текст остаётся обычным редактируемым черновиком.

Для сборки `freehand-desktop` на Linux дополнительно нужны заголовки ALSA (`libasound2-dev` в Debian/Ubuntu).
При первой сборке `ort` загружает нативную библиотеку ONNX Runtime. Python для диктовки не нужен.

---

## Workspace Architecture

```text
rust/
├── Cargo.toml
├── scripts/
│   ├── bundle_macos_app.sh     # Packages native Tauri v2 macOS Freehand.app
│   └── bench_vs_python.py      # Reproducible side-by-side benchmark vs Python Freehand
└── crates/
    ├── freehand-core/          # Core runtime, OAuth, all cloud providers, WS steer, MCP, compaction, hooks, calltrace, HTML export, stats/gc, shadow-git /undo & rewind
    ├── freehand-web/           # Axum HTTP+SSE server, WAL SQLite workbench.sqlite3, POSIX openpty terminals, separate-origin HTML preview sandbox, embedded Web UI
    ├── freehand-cli/           # Single 13 MB `freehand` binary: headless (-p/--json), ACP v1 stdio server, background web daemon, all CLI subcommands, full 60fps ratatui TUI
    └── freehand-desktop/       # Tauri v2 desktop app: notifications, QuickLook, file picker, local dictation
```

### Features
- **Core Runtime (`freehand-core`)**:
  - Original 7-line `prompt.md` + `<context>` block (`AGENTS.md`, `CLAUDE.md`, `SKILL.md` frontmatter, MCP server notes).
  - Single `bash` tool (`bash.rs`): process groups (`setpgid`/`killpg`), file-backed `stdout`/`stderr` (detached `nohup ... &` jobs return without pipe hangs), live file-tail streaming, 2-stage middle truncation (`4 MB` byte cap + `40K` char cap).
  - Self-edited `transcript.json` (`transcript.rs`): SHA-256 disk edit detection, current-turn tail preservation, `image-blobs/<sha256>` freezing, and automatic `.state/transcript.last_good.json` rollback on HTTP `400`/`422`.
  - **ChatGPT PKCE S256 OAuth (`oauth.rs`)**: `~/.freehand/host_id`, dynamic OIDC client registration, loopback `:1455/auth/callback`, automatic token refresh, and token revocation on logout.
  - **All Providers (`providers.rs`, `ws_responses.rs`, `cloud_providers.rs`)**:
    - OpenAI Responses over **WebSocket (`wss://`) with live mid-turn `response.steer`** + automatic HTTPS SSE fallback,
    - OpenAI Chat Completions (OpenRouter, Gemini, DeepSeek, Groq, xAI, Mistral, local endpoints),
    - Anthropic Messages API with ephemeral prompt-cache breakpoints,
    - **GitHub Copilot** (token exchange + VS Code integration headers),
    - **Amazon Bedrock** (Bearer + **AWS SigV4** + binary `amazon.eventstream` & SSE),
    - **Azure OpenAI & Azure Foundry Claude**,
    - **Google Vertex AI** (ADC / `gcloud` token resolution for Gemini & Vertex Claude).
  - **Context Compaction (`compaction.rs`)**: manual `/compact`, threshold compaction, and context-overflow fallback with pre-compaction archiving to `log/outputs/compaction-*.json`.
  - **Hooks & Lossless CallTrace (`hooks.rs`, `calltrace.rs`)**: `pre_bash` (with command veto), `post_bash`, and `turn_end` hooks; out-of-session content-addressed `~/.freehand/trace/<sid>/{blobs,requests}.jsonl` + `freehand trace --verify`.
  - **MCP Client (`mcp.rs`)**: JSON-RPC 2.0 client for both `stdio` child servers and Streamable-HTTP/SSE MCP servers (`freehand mcp list|add|remove|tools|call`).
  - **Shadow-Git `/undo` & Rewind (`snapshots.rs`)**: zero-copy `objects/info/alternates`, 3-way `git merge-file` preserving post-turn user edits, `rewind_preview`, `rewind_code_to`, `revert_specific_files`, and `put_back`.
  - **Exports, Stats & GC (`export.rs`, `stats_gc.rs`)**: standalone self-contained HTML & Markdown session exports, token/cost aggregation across Freehand/Codex/Claude logs (`freehand stats`), `freehand gc`, and `freehand models --sync` (`models.dev/api.json`).

- **CLI, ACP v1 & Ratatui TUI (`freehand-cli`)**:
  - **`freehand acp` (`acp.rs`)**: full Agent Client Protocol v1 stdio JSON-RPC 2.0 server (`initialize`, `session/new`, `session/load`, streaming `session/prompt`, `session/cancel`, ACP MCP bindings) for Zed and ACP editors.
  - **`freehand web --background` (`daemon.rs`)**: detached background daemon managing `~/.freehand/web.json` with `/api/ping` reuse and `600s` idle auto-shutdown.
  - **Full CLI subcommands**: `login`, `logout`, `status`, `models [--sync]`, `sessions {list,export,rm} [--html]`, `trace [--verify]`, `skills`, `mcp {list,add,remove,tools,call}`, `acp`, `web`, `stats`, `gc`, `check`, `doctor`.
  - **60fps `ratatui` TUI (`tui.rs`)**: `1/8`-block context/cost meter, context-edit spark banner, **`Esc Esc` interactive rewind modal** (`Both` / `Code` / `Conversation`), **`/resume` session picker modal**, **`@path` fuzzy file autocomplete popup**, **`/vim` modal editing**, custom `~/.freehand/commands/*.md` & `.freehand/commands/*.md` (`$ARGUMENTS`), `/init`, `/review`, `/compact`, `/export`, `/copy` (`arboard` clipboard), `/context` (`$EDITOR` live reload), `/theme`, `!cmd`, `!!cmd`.

- **Axum Web & Workbench (`freehand-web`)**:
  - All 25 files of `src/freehand/web/` embedded in the binary (`assets.rs`) with `Host`/`Origin`/CSP defense and path-scoped tickets (`held` renewal).
  - **WAL-mode SQLite (`sqlite_state.rs`)**: drop-in `~/.freehand/workbench.sqlite3` with monotonic `(key, client, seq)` revisions and subkey dict merging.
  - **Real POSIX PTY Terminals (`pty_terminal.rs`)**: `libc::openpty` + `setsid` + `TIOCSCTTY` + `TIOCSWINSZ` dynamic resize & `SIGWINCH`.
  - **Separate-Origin HTML Preview Sandbox (`html_preview.rs`)**: isolated loopback port with 24-byte grants so previewed HTML never shares origin with `freehandAuthToken`.
  - Complete `/api/*` & `/api/workbench/*` route coverage (live `steer`, rewind/revert/put-back, HTML export, live browser ChatGPT OAuth sign-in in Settings, MCP tool discovery, multi-connections, CSV, scripts, skills, full `gitflow` worktrees & `gh pr`, async follow-up `suggestions`).

- **Tauri v2 Native Desktop (`freehand-desktop`)**:
  - `Freehand.app` boots `freehand-web` in-process on `127.0.0.1:0` (`TitleBarStyle::Overlay` on macOS).
  - Secondary frameless non-focus-stealing floating notification card (`freehand-notice://` serving `desktop/notice.html` + `notice-sound.js`) + macOS Dock badge count on unseen turns.
  - Synchronous `window.freehandDesktop.pathFor(file)` `WeakMap` across native file picker and OS Finder drag-and-drop (`Drop` & `Shift+Drop`), plus macOS QuickLook `qlmanage` thumbnails (`thumbnailFor`), window bounds persistence, dynamic `setShortcuts` menu rebuilds, and `draft-recovery.json` crash replay.

---

## Real Benchmarks: Python vs Rust (Apple Silicon, macOS `aarch64`)

Desktop bundle size below predates the addition of ONNX Runtime. Speech weights are a separate download.

Reproduce anytime with `./.venv/bin/python rust/scripts/bench_vs_python.py`:

| Metric | Python (`0.1.6`) | Rust (`--release`, thin LTO, bundled SQLite) | Gain |
|---|---:|---:|---:|
| `freehand --version` (median cold start) | `61.01 ms` | **`7.47 ms`** | **8.2× faster** |
| `freehand status` (median cold start) | `70.26 ms` | **`8.49 ms`** | **8.3× faster** |
| `freehand doctor` (offline self-check) | `89.93 ms` | **`20.36 ms`** | **4.4× faster** |
| `freehand web` boot → first HTTP `200 OK` | `208.09 ms` | **`12.65 ms`** | **16.4× faster** |
| `freehand web` server RSS memory | `52.56 MB` | **`13.47 MB`** | **3.9× less RAM** |
| 2-turn headless ReAct loop (`0 ms` local mock SSE + `bash` + shadow `git`) | `304.18 ms` | **`139.51 ms`** | **2.2× faster** |
| CLI runtime footprint on disk | `41.61 MB` (`.venv`) + Python | **`13.07 MB`** (single binary, Web UI + SQLite embedded) | **3.2× smaller, 0 deps** |
| Desktop app bundle on disk | ~`400+ MB` (Electron 45 + Python) | **`20.03 MB`** (`Freehand.app`, Tauri v2) | **~20× smaller** |

---

## Build & Run

```bash
cd rust

# Локальные тесты и статический анализ без подключения к реальным моделям
cargo test --locked --workspace
cargo clippy --locked --workspace --all-targets -- -D warnings

# Build optimized release binaries (`freehand` + `freehand-desktop`)
cargo build --release --locked --workspace

# Interactive 60fps Ratatui TUI
./target/release/freehand

# Headless mode (or `--json` for NDJSON; `freehand acp` for ACP v1 editors)
./target/release/freehand -p "explain the repository layout"

# Browser Web UI (foreground or `--background` daemon)
./target/release/freehand web

# Package & open native macOS Tauri v2 Desktop App (`Freehand.app`)
./scripts/bundle_macos_app.sh
open ./target/release/bundle/macos/Freehand.app

# Полный набор дистрибутивов для текущей архитектуры macOS
./scripts/build_macos_release.sh
(cd target/release/macos-dist && shasum -a 256 -c SHA256SUMS.txt)
```
