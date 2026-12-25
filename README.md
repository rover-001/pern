# Pern — Fast Voice Desktop Assistant (Bring Your Own Harness)

[![Rust](https://img.shields.io/badge/Rust-2024-orange?logo=rust&style=flat-square)](https://www.rust-lang.org/)
[![GPUI](https://img.shields.io/badge/UI-gpui--kit-blue?style=flat-square)](gpui-app/README.md)
[![Platform](https://img.shields.io/badge/Platform-Linux%20(Wayland%20%2F%20Hyprland)-green?style=flat-square)](#supported-harnesses)
[![License](https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square)](LICENSE)

Pern is a fast, compact desktop voice assistant built as a movable **GPUI pill**
(`gpui-app/`). Instead of relying on slow or weak local LLMs for reasoning, Pern
hooks directly into the AI harnesses already installed on your machine —
**Codex**, **Antigravity**, and **OpenCode** (including open/free models and
local Ollama endpoints via OpenCode) — while keeping voice transcription local and
executing desktop actions directly in Rust.

An optional **Local LLM** mode (`llama-server` + Stella + Cactus) remains
available for completely offline use.

---

## Supported Harnesses

Pern automatically detects installed CLIs on startup and lets you switch
harness and model live from the 3-dot settings menu:

| Harness | CLI | Model Discovery | Session Reuse & Speed |
| :--- | :--- | :--- | :--- |
| **Codex** (default when installed) | `codex` | `codex debug models` | `codex exec resume <thread_id>` with `--json`, `--ignore-user-config`, `--disable apps`, and `model_reasoning_effort="low"` |
| **Antigravity** | `agy` | `agy models` | `--conversation <id>` with `--output-format stream-json`, `--mode plan`, and `--effort low` |
| **OpenCode** | `opencode` | `opencode models` | `opencode run --format json --session <id>` — connects open/free models or Ollama |
| **Local LLM** | `llama-server` | Local `.gguf` picker | Offline fallback using Stella + Cactus + llama.cpp |

Model lists are cached under `~/.local/share/pern/harness-models-<id>.json` and
your active choice is saved in `~/.local/share/pern/harness.json`.

---

## Why It's Fast

- **No cold local model startup** — When a CLI harness is selected, Pern skips
  launching `llama-server`, Stella, and Cactus completely.
- **Persistent sessions** — Pern keeps the same harness session/thread ID alive
  across turns and only sends the short updated desktop context + transcript
  after the first turn (no full prompt reset every time you speak).
- **Low-latency planning flags** — Uses `low` reasoning effort and disables
  unnecessary MCP/config loading in Codex so planning returns fast.
- **Deterministic Rust execution** — The harness returns only a compact JSON
  plan (`actions` + `reply`); Pern executes desktop actions directly via
  Hyprland (`hyprctl`), CDP, AT-SPI, and `anarc-os`.

---

## Capabilities

- **Dynamic app launch & close** — Discovers installed `.desktop` applications
  automatically (Anarc, T3 Code, Discord, Chromium, WhatsApp, Steam, Zed, etc.)
  and closes apps cleanly via Hyprland Lua dispatch (`hl.dsp.window.close`) with
  graceful `SIGTERM` fallback for apps that ignore close.
- **Browser control** — Supports **Chromium**, **Anarc**, and **Firefox**: open
  URLs, search Google/YouTube/Reddit (including `new_tab`), scroll, select
  numbered results, and open YouTube videos by title.
- **WhatsApp automation** — Search contacts (`Chats` prioritized over `Messages`
  previews), open chats, and send naturally phrased messages (rewriting
  third-person prompts like *"ask Rahul how he is doing"* into *"How are you
  doing?"*).
- **Direct UI actions** — Click visible accessible controls by label and type
  into focused or explicitly targeted inputs.
- **Click-through overlay** — Collapses to `580×62` when idle so clicks below
  the pill pass straight through, and locks its top-left corner when expanding
  the settings popup so the pill never shifts upward.

---

## Quick Start

```sh
# 1. Install or sign in to at least one harness: codex, agy, or opencode
# 2. Build & install Pern + desktop launcher entry
./scripts/install.sh

# 3. Launch from your app launcher or run:
pern
```

For development:

```sh
npm run gpui:dev
cargo test --manifest-path gpui-app/Cargo.toml --offline
```

See [`gpui-app/README.md`](gpui-app/README.md) for detailed configuration,
microphone selection, logs, and offline local-model setup.

---

## Logs & Diagnostics

Each run overwrites `~/.local/share/pern/voice.log` with structured timing and
failure details. Set `PERN_VERBOSE_LOG=1` for full debug output.
