# Pern GPUI desktop app

Pern is a compact, movable GPUI voice assistant pill built with the same
`gpui-kit` release as Anarc. It stays docked near the top-center of your screen,
collapses to a thin click-through strip (`580×62`) when idle, and expands cleanly
without shifting the pill upward when you open the 3-dot settings menu.

## How it works

1. **Local voice capture & transcription** — Click the mic or toggle active
   listening. Audio is captured from your selected PipeWire/ALSA microphone and
   transcribed locally.
2. **Bring-your-own AI harness (persistent sessions)** — Instead of forcing a
   small local LLM, Pern directly calls the agent harness CLIs you already have
   installed and signed into:
   - **Codex** (`codex exec` / `codex exec resume` with `--json`,
     `--ignore-user-config`, `--disable apps`, and `model_reasoning_effort="low"`
     for fast low-latency planning)
   - **Antigravity** (`agy --output-format stream-json --mode plan --effort low`
     with `--conversation` session reuse)
   - **OpenCode** (`opencode run --format json` with `--session` reuse — great
     for connecting open/free models such as DeepSeek, Nemotron, Qwen, or Ollama)
   - **Local LLM** (optional offline `llama-server` + Stella + Cactus fallback)
3. **Direct desktop execution** — The harness returns a single structured JSON
   action plan (`actions` + `reply`). Pern executes those actions itself through
   Hyprland, CDP, AT-SPI, and `anarc-os`:
   - Open/close any installed `.desktop` app (dynamic discovery across
     `~/.local/share/applications` and `/usr/share/applications`)
   - Open URLs, search Google/YouTube/Reddit (including `new_tab`), scroll, and
     pick videos/links in **Chromium**, **Anarc**, and **Firefox**
   - Search WhatsApp chats, open contacts, and send naturally phrased messages
   - Click visible accessible controls and type into focused/target inputs

## Persistent sessions & speed

- Pern reuses the active harness session/thread ID across consecutive voice
  commands instead of resetting on every utterance, sending only the short
  updated context + transcript after the first turn.
- Switching harness or model resets the session cleanly. If a resumed session
  expires or fails, Pern automatically resets and retries once.
- When a CLI harness is selected, Pern skips spawning `llama-server`, Stella,
  and Cactus at startup for instant launch and minimal RAM/CPU usage.

## Settings menu (3-dot handle)

- **Harness** — Switch between detected CLIs (`Codex`, `Antigravity`,
  `OpenCode`, or `Local LLM`).
- **Model** — Discovered directly from the selected CLI (`codex debug models`,
  `agy models`, `opencode models`) and cached for 6 hours under
  `~/.local/share/pern/harness-models-<harness>.json`.
- **Microphone** — Pick a specific capture device or follow `System default`.

Configuration is persisted in:
- `~/.local/share/pern/harness.json`
- `~/.local/share/pern/microphone.json`
- `~/.local/share/pern/voice.log` (overwritten on each launch; set
  `PERN_VERBOSE_LOG=1` for debug-level logs)

## Install & run

```sh
./scripts/install.sh   # builds release binary to ~/.local/bin/pern + desktop entry
pern
```

For development & testing:

```sh
npm run gpui:dev
cargo test --manifest-path gpui-app/Cargo.toml --offline
```

For the optional offline Local LLM fallback:

```sh
./scripts/setup-local-models.sh
```
