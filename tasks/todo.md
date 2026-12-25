# Pern GPUI Migration

## Phase 1: Foundation
- [x] Add a runnable GPUI desktop crate and root development command.
- [x] Build the desktop navigation shell around Anarc's stable navigation and clear-action patterns.
- [x] Reduce first-run setup to three stages: model and storage, engine, ready.

## Checkpoint: Foundation
- [x] GPUI crate resolves and builds on Linux.
- [x] Existing Tauri and Android targets remain available during migration.

## Phase 2: Backend Boundary
- [x] Connect the GPUI assistant to Stella route selection, Cactus Needle tool-call parsing, the default local Qwen model, llama-server lifecycle, and Anarc OS.
- [x] Require a user confirmation before a proposed desktop app launch.
- [ ] Extract config, model lifecycle, and chat streaming from Tauri commands.
- [ ] Connect GPUI setup, model lifecycle, and streaming chat to extracted services.
- [ ] Port settings and integration workflows.

## Phase 3: Desktop Cutover
- [ ] Port remaining desktop behavior.
- [ ] Make GPUI the desktop launch and packaging path.
- [ ] Remove Tauri desktop packaging after parity review.
