# Implementation Plan: Pern GPUI Desktop Migration

## Overview

Move Pern's desktop experience from the Tauri webview to GPUI, simplify first run, and carry across the useful Anarc interaction principles: a stable navigation rail, quiet content surfaces, a clear primary action, and explicit progress and recovery states. Keep the existing Tauri target available until the GPUI app has feature parity; GPUI is the desktop target in this plan.

## Architecture Decisions

- Build the GPUI desktop app as a separate crate first. This lets it become runnable before Tauri's command layer is untangled.
- Separate app services from window and event APIs before migrating integrations. Tauri commands currently own both backend behavior and UI transport.
- Use one persistent desktop shell with focused destinations and progressive disclosure, rather than a chain of welcome and platform warning pages.
- Keep Android's current target in place during desktop migration; GPUI does not replace the existing mobile path.

## Task List

### Phase 1: Foundation
- [x] Create a runnable GPUI desktop crate and add a root development command.
- [x] Establish the desktop shell and navigation hierarchy using Anarc's interaction principles.
- [x] Reduce first-run setup to model/storage, engine, and ready stages.

### Checkpoint: Foundation
- [x] GPUI crate resolves and builds on the current Linux development environment.
- [x] Existing Tauri desktop and Android projects remain available during transition.

### Phase 2: Backend Boundary
- [x] Add a GPUI local assistant service using Stella for route selection, Cactus Needle for app-call arguments, and the default Qwen model through llama-server for chat.
- [x] Download the default Qwen model and let GPUI start a local llama-server when one is not already running.
- [x] Add Anarc OS window launching behind an explicit confirmation step.
- [ ] Extract the remaining config, model lifecycle, and chat streaming from Tauri command wrappers into a reusable Pern service crate.
- [ ] Add GPUI adapters for model setup, streaming, cancellation, and app events.
- [ ] Port existing settings and integration workflows onto the service boundary.

### Checkpoint: Core Features
- [ ] First-run setup, local chat, and desktop app launching work from the GPUI app.
- [ ] Existing persisted config and model files continue to load.

### Phase 3: Desktop Cutover
- [ ] Port the remaining desktop destinations and system integration behavior.
- [ ] Make GPUI the desktop launch/build path and retire Tauri desktop packaging.
- [ ] Document the retained Android path and remaining platform-specific differences.

### Checkpoint: Complete
- [ ] Desktop feature parity is reviewed.
- [ ] Tauri desktop code can be removed without losing the Android app.

## Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Backend commands mix service logic with Tauri state, windows, and events | High | Extract a service boundary before migrating integration screens |
| Existing Android support depends on Tauri | High | Keep the mobile target until an explicit replacement is available |
| GPUI and Anarc's `gpui-kit` versioning can drift | Medium | Pin the same `gpui-kit` release used by Anarc and keep this crate isolated |

## Open Questions

- Whether the Android app should remain on Tauri after the desktop cutover.
- Which Pern destinations need to be in the first GPUI parity release beyond setup and chat.
