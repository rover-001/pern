use gpui_kit::assets::IconName;
use gpui_kit::component::Icon;
use gpui_kit::component::Sizable as _;
use gpui_kit::component::ThemeMode;
use gpui_kit::component::button::{Button, ButtonCustomVariant, ButtonVariants as _};
use gpui_kit::prelude::*;
use gpui_kit::{
    Animation, AnimationExt, AppContext, Bounds, Context, Entity, FontWeight, MouseButton,
    MouseDownEvent, MouseMoveEvent, PathPromptOptions, Render, SpringAnimation, SpringConfig,
    Subscription, Window, WindowBackgroundAppearance, WindowBounds, WindowDecorations, WindowKind,
    WindowOptions, div, point, px, rgb, rgba, size, svg,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

mod anarc_mcp;
mod custom_tools;
mod harness;
mod local_stack;
mod voice;

const OVERLAY_WIDTH: f32 = 580.0;
const OVERLAY_COLLAPSED_HEIGHT: f32 = 76.0;
const OVERLAY_HEIGHT: f32 = 460.0;
const SETTINGS_TOP: f32 = 66.0;
const SETTINGS_WIDTH: f32 = 264.0;

fn sync_hyprland_overlay_height(height: f32) {
    if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_none() {
        return;
    }
    std::thread::spawn(move || {
        // Hyprland resizes floating windows around their center; lock the
        // current top-left corner so expanding/collapsing never shifts the pill.
        let top_left = hyprland_json(&["clients", "-j"])
            .and_then(|value| value.as_array().cloned())
            .and_then(|clients| {
                clients.into_iter().find(|client| {
                    client
                        .get("class")
                        .and_then(serde_json::Value::as_str)
                        .is_some_and(|class| class == "com.pern.desktop")
                })
            })
            .and_then(|client| {
                let at = client.get("at")?.as_array()?;
                let x = at.first()?.as_f64()?;
                let y = at.get(1)?.as_f64()?;
                Some((x, y))
            });
        let lua = if let Some((x, y)) = top_left {
            format!(
                "hl.dispatch(hl.dsp.window.resize({{ x = {OVERLAY_WIDTH}, y = {height}, relative = false, window = \"class:com.pern.desktop\" }})); hl.dispatch(hl.dsp.window.move({{ x = {x}, y = {y}, relative = false, window = \"class:com.pern.desktop\" }}))"
            )
        } else {
            format!(
                "hl.dispatch(hl.dsp.window.resize({{ x = {OVERLAY_WIDTH}, y = {height}, relative = false, window = \"class:com.pern.desktop\" }}))"
            )
        };
        let _ = std::process::Command::new("hyprctl")
            .args(["eval", &lua])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    });
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PillState {
    Starting,
    Ready,
    Listening,
    Working,
}

impl PillState {}

struct PernPill {
    state: PillState,
    stack: Arc<Mutex<Option<local_stack::LocalStack>>>,
    listen_stop: Option<Arc<AtomicBool>>,
    bubbles: Vec<(u64, String)>,
    bubble_generation: u64,
    settings_open: bool,
    harness_menu_open: bool,
    harness_model_menu_open: bool,
    microphone_menu_open: bool,
    available_harnesses: Vec<harness::HarnessKind>,
    selected_harness: harness::HarnessKind,
    harness_models: Vec<harness::HarnessModel>,
    selected_harness_model: Option<String>,
    harness_models_loading: bool,
    microphones: Vec<voice::CaptureDevice>,
    selected_microphone: Option<String>,
    settings_activation_subscription: Option<Subscription>,
    handle_press_origin: Option<(f32, f32)>,
    handle_dragged: bool,
    model_busy: bool,
    model_feedback: Option<String>,
}

impl PernPill {
    fn new(stack: Arc<Mutex<Option<local_stack::LocalStack>>>) -> Self {
        let model_path = local_stack::selected_model_path();
        let model_feedback =
            (!model_path.is_file()).then(|| "Choose a local model file".to_owned());
        let harness_cfg = harness::load_config();
        let cached_models = harness::load_cached_models(harness_cfg.harness);
        Self {
            state: PillState::Starting,
            stack,
            listen_stop: None,
            bubbles: Vec::new(),
            bubble_generation: 0,
            settings_open: false,
            harness_menu_open: false,
            harness_model_menu_open: false,
            microphone_menu_open: false,
            available_harnesses: harness::available_harnesses(),
            selected_harness: harness_cfg.harness,
            harness_models: cached_models,
            selected_harness_model: harness_cfg.model,
            harness_models_loading: false,
            microphones: voice::list_capture_devices(),
            selected_microphone: voice::selected_capture_device_id(),
            settings_activation_subscription: None,
            handle_press_origin: None,
            handle_dragged: false,
            model_busy: false,
            model_feedback,
        }
    }

    fn refresh_harness_models(
        &mut self,
        kind: harness::HarnessKind,
        force: bool,
        cx: &mut Context<Self>,
    ) {
        if kind == harness::HarnessKind::Local {
            self.harness_models.clear();
            self.harness_models_loading = false;
            cx.notify();
            return;
        }
        self.harness_models_loading = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let models = cx
                .background_executor()
                .spawn(async move { harness::discover_models(kind, force) })
                .await;
            let _ = this.update(cx, |this, cx| {
                if this.selected_harness == kind {
                    this.harness_models = models;
                    this.harness_models_loading = false;
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn choose_harness(&mut self, kind: harness::HarnessKind, cx: &mut Context<Self>) {
        self.selected_harness = kind;
        self.selected_harness_model = None;
        self.harness_menu_open = false;
        self.harness_model_menu_open = false;
        self.harness_models = harness::load_cached_models(kind);
        let stack = Arc::clone(&self.stack);
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move {
                    let mut shared = stack
                        .lock()
                        .map_err(|error| format!("Pern is unavailable right now. ({error})"))?;
                    if let Some(stack) = shared.as_mut() {
                        stack.set_harness(kind, None)
                    } else {
                        harness::save_config(&harness::HarnessConfig {
                            harness: kind,
                            model: None,
                        })
                    }
                })
                .await;
            let _ = this.update(cx, |this, cx| match result {
                Ok(()) => {
                    this.refresh_harness_models(kind, false, cx);
                    this.show_bubble(format!("Using {}", kind.label()), cx);
                }
                Err(error) => this.show_bubble(error, cx),
            });
        })
        .detach();
    }

    fn choose_harness_model(&mut self, model: Option<String>, cx: &mut Context<Self>) {
        let kind = self.selected_harness;
        self.selected_harness_model = model.clone();
        self.harness_model_menu_open = false;
        let display_label = model
            .as_deref()
            .and_then(|id| {
                self.harness_models
                    .iter()
                    .find(|item| item.id == id)
                    .map(|item| item.label.clone())
            })
            .or_else(|| model.clone())
            .unwrap_or_else(|| "Default".to_owned());
        let stack = Arc::clone(&self.stack);
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move {
                    let mut shared = stack
                        .lock()
                        .map_err(|error| format!("Pern is unavailable right now. ({error})"))?;
                    if let Some(stack) = shared.as_mut() {
                        stack.set_harness(kind, model)
                    } else {
                        harness::save_config(&harness::HarnessConfig {
                            harness: kind,
                            model,
                        })
                    }
                })
                .await;
            let _ = this.update(cx, |this, cx| match result {
                Ok(()) => this.show_bubble(format!("Model: {display_label}"), cx),
                Err(error) => this.show_bubble(error, cx),
            });
        })
        .detach();
    }

    fn selected_harness_model_label(&self) -> String {
        if let Some(selected) = self.selected_harness_model.as_deref() {
            if let Some(found) = self.harness_models.iter().find(|item| item.id == selected) {
                return found.label.clone();
            }
            return selected.to_owned();
        }
        if self.harness_models_loading {
            "Loading models…".to_owned()
        } else {
            "Default model".to_owned()
        }
    }

    fn refresh_microphones(&mut self) {
        self.microphones = voice::list_capture_devices();
        self.selected_microphone = voice::selected_capture_device_id();
    }

    fn selected_microphone_label(&self) -> String {
        if let Some(selected) = self.selected_microphone.as_deref() {
            return self
                .microphones
                .iter()
                .find(|device| device.id == selected)
                .map(|device| device.label.clone())
                .unwrap_or_else(|| "Microphone unavailable".to_owned());
        }
        match self.microphones.iter().find(|device| device.is_default) {
            Some(device) => format!("Default · {}", device.label),
            None => "System default".to_owned(),
        }
    }

    fn choose_microphone(&mut self, device: Option<String>, cx: &mut Context<Self>) {
        match voice::save_selected_capture_device(device.as_deref()) {
            Ok(()) => {
                self.selected_microphone = device;
                self.microphone_menu_open = false;
                self.microphones = voice::list_capture_devices();
                cx.notify();
            }
            Err(error) => self.show_bubble(error, cx),
        }
    }

    fn close_settings(&mut self, cx: &mut Context<Self>) {
        if self.settings_open {
            self.settings_open = false;
            self.harness_menu_open = false;
            self.harness_model_menu_open = false;
            self.microphone_menu_open = false;
            sync_hyprland_overlay_height(OVERLAY_COLLAPSED_HEIGHT);
            cx.notify();
        }
    }

    fn show_bubble(&mut self, message: impl Into<String>, cx: &mut Context<Self>) {
        let message = message.into();
        let message = concise_reply(&message);
        self.bubble_generation = self.bubble_generation.wrapping_add(1);
        self.bubbles.push((self.bubble_generation, message));
        if self.bubbles.len() > 4 {
            let excess = self.bubbles.len() - 4;
            self.bubbles.drain(0..excess);
        }
        let generations = self.bubbles.iter().map(|(id, _)| *id).collect::<Vec<_>>();
        cx.notify();
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(std::time::Duration::from_secs(9))
                .await;
            let _ = this.update(cx, |this, cx| {
                this.bubbles.retain(|(id, _)| !generations.contains(id));
                cx.notify();
            });
        })
        .detach();
    }

    fn toggle_active_listening(&mut self, cx: &mut Context<Self>) {
        if let Some(stop) = self.listen_stop.take() {
            stop.store(true, Ordering::SeqCst);
            voice::log_event(format!(
                "listening_stopped action_in_flight={}",
                self.state == PillState::Working
            ));
            self.state = PillState::Ready;
            self.show_bubble("Active listening is off", cx);
            return;
        }
        if self.state == PillState::Starting {
            voice::log_debug("listening_start_ignored reason=stack_starting");
            return;
        }
        voice::log_event("listening_started");
        let stop = Arc::new(AtomicBool::new(false));
        self.listen_stop = Some(Arc::clone(&stop));
        self.state = PillState::Listening;
        self.show_bubble("Listening…", cx);
        cx.spawn(async move |this, cx| {
            loop {
                if stop.load(Ordering::SeqCst) {
                    break;
                }
                let wait_stop = Arc::clone(&stop);
                let captured = cx
                    .background_executor()
                    .spawn(async move {
                        let capture = voice::VoiceCapture::start()?;
                        capture.wait_for_utterance(&wait_stop)
                    })
                    .await;
                let samples = match captured {
                    Ok(Some(samples)) => samples,
                    Ok(None) if !stop.load(Ordering::SeqCst) => {
                        voice::log_debug("listening_no_speech_detected");
                        let _ = this.update(cx, |this, cx| {
                            if this.listen_stop.is_some() {
                                this.show_bubble("No voice heard — check your microphone", cx);
                            }
                        });
                        continue;
                    }
                    Ok(None) => {
                        voice::log_debug("listening_cancelled_before_speech");
                        break;
                    }
                    Err(error) => {
                        voice::log_event(format!("listening_failed stage=capture error={error}"));
                        let _ = this.update(cx, |this, cx| {
                            this.listen_stop = None;
                            this.state = PillState::Ready;
                            this.show_bubble(error, cx);
                        });
                        return;
                    }
                };
                let _ = this.update(cx, |this, cx| {
                    this.state = PillState::Working;
                    this.show_bubble("Working…", cx);
                });
                let transcript = cx
                    .background_executor()
                    .spawn(async move { voice::transcribe(&samples) })
                    .await;
                let transcript = match transcript {
                    Ok(transcript) => transcript,
                    Err(error) if error.starts_with("No speech was detected") => {
                        voice::log_event(format!(
                            "transcription_failed stage=speech_check error={error}"
                        ));
                        let _ = this.update(cx, |this, cx| {
                            this.state = PillState::Listening;
                            this.show_bubble("Listening…", cx);
                        });
                        continue;
                    }
                    Err(error) => {
                        voice::log_event(format!(
                            "transcription_failed stage=transcribe error={error}"
                        ));
                        let _ = this.update(cx, |this, cx| {
                            this.state = PillState::Listening;
                            this.show_bubble(error, cx);
                        });
                        continue;
                    }
                };
                let _ = this.update(cx, |this, cx| {
                    this.state = PillState::Working;
                    cx.notify();
                });
                let stack = this
                    .read_with(cx, |this, _| Arc::clone(&this.stack))
                    .unwrap();
                let spoken = transcript.clone();
                let wait_stop = Arc::clone(&stop);
                voice::log_event(format!("action_start transcript={transcript}"));
                let result = cx
                    .background_executor()
                    .spawn(async move {
                        let started = std::time::Instant::now();
                        loop {
                            if wait_stop.load(Ordering::SeqCst) {
                                return Err("Request cancelled.".to_owned());
                            }
                            let mut shared = stack.lock().map_err(|error| {
                                format!("Pern is unavailable right now. ({error})")
                            })?;
                            if let Some(stack) = shared.as_mut() {
                                return stack.handle(&transcript);
                            }
                            drop(shared);
                            if started.elapsed() >= std::time::Duration::from_secs(60) {
                                return Err(
                                    "Pern is still starting up. Please try again.".to_owned()
                                );
                            }
                            std::thread::sleep(std::time::Duration::from_millis(100));
                        }
                    })
                    .await;
                match &result {
                    Ok(response) => voice::log_event(format!("action_end response={response}")),
                    Err(error) => voice::log_event(format!("action_end error={error}")),
                }
                let _ = this.update(cx, |this, cx| {
                    if this.listen_stop.is_some() {
                        this.state = PillState::Listening;
                    } else {
                        this.state = PillState::Ready;
                    }
                    let reply = result.unwrap_or_else(|error| error);
                    this.show_bubble(avoid_transcript_echo(reply, &spoken), cx);
                });
            }
            let _ = this.update(cx, |this, cx| {
                if this.listen_stop.is_some() {
                    this.listen_stop = None;
                    this.state = PillState::Ready;
                    this.show_bubble("Active listening is off", cx);
                }
            });
        })
        .detach();
    }

    fn browse_model(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.model_busy {
            return;
        }
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Choose a local model file".into()),
        });
        self.settings_open = false;
        self.microphone_menu_open = false;
        cx.notify();
        cx.spawn_in(window, async move |this, cx| {
            if let Ok(Ok(Some(paths))) = receiver.await
                && let Some(path) = paths.first()
            {
                let path = path.to_string_lossy().into_owned();
                let selected_path = path.clone();
                voice::log_debug(format!("model_selection_requested path={path}"));
                let stack = this.read_with(cx, |this, _| Arc::clone(&this.stack)).ok();
                if let Some(stack) = stack {
                    let _ = this.update_in(cx, |this, _, cx| {
                        this.model_busy = true;
                        this.model_feedback = None;
                        this.state = PillState::Working;
                        this.show_bubble("Loading local model…", cx);
                    });
                    let result = cx
                        .background_executor()
                        .spawn(async move {
                            let mut shared = stack.lock().map_err(|error| {
                                format!("Pern is unavailable right now. ({error})")
                            })?;
                            let stack = shared
                                .as_mut()
                                .ok_or_else(|| "Pern is still starting up.".to_owned())?;
                            stack.set_model_path(&path)
                        })
                        .await;
                    match &result {
                        Ok(()) => voice::log_debug(format!(
                            "model_selection_succeeded path={selected_path}"
                        )),
                        Err(error) => voice::log_event(format!(
                            "model_selection_failed path={selected_path} error={error}"
                        )),
                    }
                    let _ = this.update(cx, |this, cx| {
                        this.model_busy = false;
                        this.state = if this.listen_stop.is_some() {
                            PillState::Listening
                        } else {
                            PillState::Ready
                        };
                        this.model_feedback = Some(if result.is_ok() {
                            "Local model ready".to_owned()
                        } else {
                            "Model could not be loaded".to_owned()
                        });
                        this.show_bubble(
                            result.map_or_else(|error| error, |_| "Local model ready".to_owned()),
                            cx,
                        );
                    });
                }
            }
        })
        .detach();
    }

    fn settings_view(&self, pill_left: f32, cx: &mut Context<Self>) -> gpui_kit::AnyElement {
        let model_button = Button::new("choose-local-model")
            .small()
            .h(px(36.0))
            .w_full()
            .label(if self.model_busy {
                "Loading…"
            } else {
                "Choose local model"
            })
            .icon(IconName::Settings)
            .custom(
                ButtonCustomVariant::new(cx)
                    .color(rgba(0x00000000).into())
                    .foreground(rgb(0xf2f4f7).into())
                    .hover(rgba(0x33333340).into())
                    .active(rgba(0x44444455).into()),
            )
            .on_click(cx.listener(|this, _, window, cx| this.browse_model(window, cx)));

        let microphone_trigger = div()
            .id("pern-microphone-trigger")
            .h(px(36.0))
            .w_full()
            .flex()
            .items_center()
            .gap_2()
            .px(px(10.0))
            .rounded(px(8.0))
            .border_1()
            .border_color(rgb(0x30363d))
            .bg(rgb(0x22262b))
            .cursor_pointer()
            .hover(|style| style.bg(rgb(0x2b3036)))
            .on_click(cx.listener(|this, _, _, cx| {
                this.microphone_menu_open = !this.microphone_menu_open;
                this.harness_menu_open = false;
                this.harness_model_menu_open = false;
                if this.microphone_menu_open {
                    this.refresh_microphones();
                }
                cx.notify();
            }))
            .child(
                Icon::new(IconName::Mic)
                    .size(px(15.0))
                    .text_color(rgb(0xc4c9cf)),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_size(px(12.0))
                    .text_color(rgb(0xf2f4f7))
                    .child(self.selected_microphone_label()),
            )
            .child(
                Icon::new(IconName::ChevronDown)
                    .size(px(14.0))
                    .text_color(rgb(0x8f969e)),
            );

        let microphone_menu = if self.microphone_menu_open {
            let system_selected = self.selected_microphone.is_none();
            let mut rows = vec![
                div()
                    .id("pern-microphone-system-default")
                    .h(px(32.0))
                    .w_full()
                    .flex()
                    .items_center()
                    .gap_2()
                    .px(px(8.0))
                    .rounded(px(6.0))
                    .cursor_pointer()
                    .when(system_selected, |row| row.bg(rgb(0x2b3036)))
                    .hover(|style| style.bg(rgb(0x252a30)))
                    .on_click(cx.listener(|this, _, _, cx| this.choose_microphone(None, cx)))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .text_size(px(12.0))
                            .text_color(if system_selected {
                                rgb(0xd7eaff)
                            } else {
                                rgb(0xd0d5db)
                            })
                            .child("System default"),
                    )
                    .when(system_selected, |row| {
                        row.child(
                            Icon::new(IconName::Check)
                                .size(px(14.0))
                                .text_color(rgb(0xd7eaff)),
                        )
                    })
                    .into_any_element(),
            ];
            for (index, device) in self.microphones.iter().enumerate() {
                let selected = self.selected_microphone.as_deref() == Some(device.id.as_str());
                let label = if device.is_default {
                    format!("{} (default)", device.label)
                } else {
                    device.label.clone()
                };
                let device_id = device.id.clone();
                rows.push(
                    div()
                        .id(format!("pern-microphone-option-{index}"))
                        .h(px(32.0))
                        .w_full()
                        .flex()
                        .items_center()
                        .gap_2()
                        .px(px(8.0))
                        .rounded(px(6.0))
                        .cursor_pointer()
                        .when(selected, |row| row.bg(rgb(0x2b3036)))
                        .hover(|style| style.bg(rgb(0x252a30)))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.choose_microphone(Some(device_id.clone()), cx)
                        }))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .truncate()
                                .text_size(px(12.0))
                                .text_color(if selected {
                                    rgb(0xd7eaff)
                                } else {
                                    rgb(0xd0d5db)
                                })
                                .child(label),
                        )
                        .when(selected, |row| {
                            row.child(
                                Icon::new(IconName::Check)
                                    .size(px(14.0))
                                    .text_color(rgb(0xd7eaff)),
                            )
                        })
                        .into_any_element(),
                );
            }
            if self.microphones.is_empty() {
                rows.push(
                    div()
                        .px(px(8.0))
                        .py(px(6.0))
                        .text_size(px(11.0))
                        .text_color(rgb(0x8f969e))
                        .child("No microphones found")
                        .into_any_element(),
                );
            }
            Some(
                div()
                    .id("pern-microphone-menu")
                    .w_full()
                    .max_h(px(176.0))
                    .overflow_y_scroll()
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .p(px(4.0))
                    .rounded(px(8.0))
                    .bg(rgb(0x15181c))
                    .border_1()
                    .border_color(rgb(0x2c3238))
                    .children(rows),
            )
        } else {
            None
        };

        let harness_trigger = div()
            .id("pern-harness-trigger")
            .h(px(34.0))
            .w_full()
            .flex()
            .items_center()
            .gap_2()
            .px(px(10.0))
            .rounded(px(8.0))
            .border_1()
            .border_color(rgb(0x30363d))
            .bg(rgb(0x22262b))
            .cursor_pointer()
            .hover(|style| style.bg(rgb(0x2b3036)))
            .on_click(cx.listener(|this, _, _, cx| {
                this.harness_menu_open = !this.harness_menu_open;
                this.harness_model_menu_open = false;
                this.microphone_menu_open = false;
                if this.harness_menu_open {
                    this.available_harnesses = harness::available_harnesses();
                }
                cx.notify();
            }))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_size(px(12.0))
                    .text_color(rgb(0xf2f4f7))
                    .child(self.selected_harness.label()),
            )
            .child(
                Icon::new(IconName::ChevronDown)
                    .size(px(14.0))
                    .text_color(rgb(0x8f969e)),
            );

        let harness_menu = if self.harness_menu_open {
            let rows = self
                .available_harnesses
                .iter()
                .enumerate()
                .map(|(index, kind)| {
                    let kind = *kind;
                    let selected = self.selected_harness == kind;
                    div()
                        .id(format!("pern-harness-option-{index}"))
                        .h(px(30.0))
                        .w_full()
                        .flex()
                        .items_center()
                        .gap_2()
                        .px(px(8.0))
                        .rounded(px(6.0))
                        .cursor_pointer()
                        .when(selected, |row| row.bg(rgb(0x2b3036)))
                        .hover(|style| style.bg(rgb(0x252a30)))
                        .on_click(cx.listener(move |this, _, _, cx| this.choose_harness(kind, cx)))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .truncate()
                                .text_size(px(12.0))
                                .text_color(if selected {
                                    rgb(0xd7eaff)
                                } else {
                                    rgb(0xd0d5db)
                                })
                                .child(kind.label()),
                        )
                        .when(selected, |row| {
                            row.child(
                                Icon::new(IconName::Check)
                                    .size(px(14.0))
                                    .text_color(rgb(0xd7eaff)),
                            )
                        })
                        .into_any_element()
                })
                .collect::<Vec<_>>();
            Some(
                div()
                    .id("pern-harness-menu")
                    .w_full()
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .p(px(4.0))
                    .rounded(px(8.0))
                    .bg(rgb(0x15181c))
                    .border_1()
                    .border_color(rgb(0x2c3238))
                    .children(rows),
            )
        } else {
            None
        };

        let harness_model_section = if self.selected_harness != harness::HarnessKind::Local {
            let model_trigger = div()
                .id("pern-harness-model-trigger")
                .h(px(34.0))
                .w_full()
                .flex()
                .items_center()
                .gap_2()
                .px(px(10.0))
                .rounded(px(8.0))
                .border_1()
                .border_color(rgb(0x30363d))
                .bg(rgb(0x22262b))
                .cursor_pointer()
                .hover(|style| style.bg(rgb(0x2b3036)))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.harness_model_menu_open = !this.harness_model_menu_open;
                    this.harness_menu_open = false;
                    this.microphone_menu_open = false;
                    if this.harness_model_menu_open && this.harness_models.is_empty() {
                        this.refresh_harness_models(this.selected_harness, false, cx);
                    }
                    cx.notify();
                }))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .text_size(px(12.0))
                        .text_color(rgb(0xf2f4f7))
                        .child(self.selected_harness_model_label()),
                )
                .child(
                    Icon::new(IconName::ChevronDown)
                        .size(px(14.0))
                        .text_color(rgb(0x8f969e)),
                );
            let model_menu = if self.harness_model_menu_open {
                let default_selected = self.selected_harness_model.is_none();
                let mut rows = vec![
                    div()
                        .id("pern-harness-model-default")
                        .h(px(30.0))
                        .w_full()
                        .flex()
                        .items_center()
                        .gap_2()
                        .px(px(8.0))
                        .rounded(px(6.0))
                        .cursor_pointer()
                        .when(default_selected, |row| row.bg(rgb(0x2b3036)))
                        .hover(|style| style.bg(rgb(0x252a30)))
                        .on_click(cx.listener(|this, _, _, cx| this.choose_harness_model(None, cx)))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .truncate()
                                .text_size(px(12.0))
                                .text_color(if default_selected {
                                    rgb(0xd7eaff)
                                } else {
                                    rgb(0xd0d5db)
                                })
                                .child("Default model"),
                        )
                        .when(default_selected, |row| {
                            row.child(
                                Icon::new(IconName::Check)
                                    .size(px(14.0))
                                    .text_color(rgb(0xd7eaff)),
                            )
                        })
                        .into_any_element(),
                ];
                for (index, item) in self.harness_models.iter().enumerate() {
                    let selected = self.selected_harness_model.as_deref() == Some(item.id.as_str());
                    let model_id = item.id.clone();
                    let label = item.label.clone();
                    rows.push(
                        div()
                            .id(format!("pern-harness-model-option-{index}"))
                            .h(px(30.0))
                            .w_full()
                            .flex()
                            .items_center()
                            .gap_2()
                            .px(px(8.0))
                            .rounded(px(6.0))
                            .cursor_pointer()
                            .when(selected, |row| row.bg(rgb(0x2b3036)))
                            .hover(|style| style.bg(rgb(0x252a30)))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.choose_harness_model(Some(model_id.clone()), cx)
                            }))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .truncate()
                                    .text_size(px(12.0))
                                    .text_color(if selected {
                                        rgb(0xd7eaff)
                                    } else {
                                        rgb(0xd0d5db)
                                    })
                                    .child(label),
                            )
                            .when(selected, |row| {
                                row.child(
                                    Icon::new(IconName::Check)
                                        .size(px(14.0))
                                        .text_color(rgb(0xd7eaff)),
                                )
                            })
                            .into_any_element(),
                    );
                }
                if self.harness_models.is_empty() {
                    rows.push(
                        div()
                            .px(px(8.0))
                            .py(px(6.0))
                            .text_size(px(11.0))
                            .text_color(rgb(0x8f969e))
                            .child(if self.harness_models_loading {
                                "Fetching models…"
                            } else {
                                "No models found"
                            })
                            .into_any_element(),
                    );
                }
                Some(
                    div()
                        .id("pern-harness-model-menu")
                        .w_full()
                        .max_h(px(164.0))
                        .overflow_y_scroll()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .p(px(4.0))
                        .rounded(px(8.0))
                        .bg(rgb(0x15181c))
                        .border_1()
                        .border_color(rgb(0x2c3238))
                        .children(rows),
                )
            } else {
                None
            };
            Some((model_trigger, model_menu))
        } else {
            None
        };

        let menu = div()
            .id("pern-settings-popup")
            .absolute()
            .top(px(SETTINGS_TOP))
            .left(px(pill_left))
            .w(px(SETTINGS_WIDTH))
            .flex()
            .flex_col()
            .gap(px(6.0))
            .p(px(8.0))
            .rounded(px(12.0))
            .bg(rgb(0x1b1e22))
            .border_1()
            .border_color(rgb(0x30363d))
            .shadow_lg()
            .occlude()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(
                div()
                    .px(px(2.0))
                    .text_size(px(11.0))
                    .text_color(rgb(0x8f969e))
                    .child("Harness"),
            )
            .child(harness_trigger)
            .when_some(harness_menu, |menu, harness_menu| menu.child(harness_menu))
            .when_some(
                harness_model_section,
                |menu, (model_trigger, model_menu)| {
                    menu.child(
                        div()
                            .px(px(2.0))
                            .text_size(px(11.0))
                            .text_color(rgb(0x8f969e))
                            .child("Model"),
                    )
                    .child(model_trigger)
                    .when_some(model_menu, |menu, model_menu| menu.child(model_menu))
                },
            )
            .when(
                self.selected_harness == harness::HarnessKind::Local,
                |menu| menu.child(model_button),
            )
            .child(
                div()
                    .px(px(2.0))
                    .text_size(px(11.0))
                    .text_color(rgb(0x8f969e))
                    .child("Microphone"),
            )
            .child(microphone_trigger)
            .when_some(microphone_menu, |menu, microphone_menu| {
                menu.child(microphone_menu)
            });
        menu.into_any_element()
    }
}

impl Render for PernPill {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if self.settings_activation_subscription.is_none() {
            self.settings_activation_subscription =
                Some(cx.observe_window_activation(window, |this, window, cx| {
                    if !window.is_window_active() {
                        this.close_settings(cx);
                    }
                }));
        }
        let state = self.state;
        let is_listening = self.listen_stop.is_some();
        let microphone = if is_listening {
            div()
                .size(px(12.0))
                .rounded(px(2.0))
                .bg(rgb(0xff3038))
                .into_any_element()
        } else {
            Icon::new(IconName::Mic)
                .size(px(18.0))
                .text_color(rgb(0xc4c9cf))
                .into_any_element()
        };
        let response = self
            .bubbles
            .last()
            .map(|(_, message)| message.as_str())
            .unwrap_or(match state {
                PillState::Starting => "Starting…",
                PillState::Ready => "Pern",
                PillState::Listening => "Listening…",
                PillState::Working => "Working…",
            });
        let transient_status = matches!(response, "Starting…" | "Pern" | "Listening…" | "Working…");
        let pill_width = if transient_status {
            330.0
        } else {
            (330.0 + response.chars().count() as f32 * 2.4).clamp(330.0, 500.0)
        };
        let pill_height = 54.0;
        let pill_left = (OVERLAY_WIDTH - pill_width) / 2.0;
        let input_regions = if self.settings_open {
            vec![Bounds::new(
                point(px(0.0), px(0.0)),
                size(px(OVERLAY_WIDTH), px(OVERLAY_HEIGHT)),
            )]
        } else {
            vec![Bounds::new(
                point(px(pill_left), px(4.0)),
                size(px(pill_width), px(pill_height)),
            )]
        };
        window.set_input_region(Some(&input_regions));
        div()
            .id("pern-overlay-root")
            .size_full()
            .bg(rgba(0x00000000))
            .relative()
            .flex()
            .flex_col()
            .items_start()
            .gap_2()
            .pt_1()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| this.close_settings(cx)),
            )
            .child(
                div()
                    .id("pern-pill-card")
                    .w(px(pill_width))
                    .ml(px(pill_left))
                    .h(px(pill_height))
                    .rounded(px(pill_height / 2.0))
                    .bg(rgb(0x15181c))
                    .border_1()
                    .border_color(rgba(0xffffff1a))
                    .shadow_lg()
                    .flex()
                    .items_center()
                    .gap_2()
                    .px_2()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(
                        div()
                            .id("pern-pill-drag-handle")
                            .w(px(28.0))
                            .h(px(38.0))
                            .flex()
                            .items_center()
                            .justify_center()
                            .cursor_grab()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, event: &MouseDownEvent, _, _| {
                                    this.handle_press_origin = Some((
                                        f32::from(event.position.x),
                                        f32::from(event.position.y),
                                    ));
                                    this.handle_dragged = false;
                                }),
                            )
                            .on_mouse_move(cx.listener(
                                |this, event: &MouseMoveEvent, window, _| {
                                    if event.pressed_button != Some(MouseButton::Left)
                                        || this.handle_dragged
                                    {
                                        return;
                                    }
                                    let Some((start_x, start_y)) = this.handle_press_origin else {
                                        return;
                                    };
                                    let dx = f32::from(event.position.x) - start_x;
                                    let dy = f32::from(event.position.y) - start_y;
                                    if dx.abs().max(dy.abs()) > 4.0 {
                                        this.handle_dragged = true;
                                        window.start_window_move();
                                    }
                                },
                            ))
                            .on_mouse_up(
                                MouseButton::Left,
                                cx.listener(|this, _, window, cx| {
                                    let was_dragged = this.handle_dragged;
                                    let was_pressed = this.handle_press_origin.take().is_some();
                                    this.handle_dragged = false;
                                    if was_dragged {
                                        clamp_overlay_to_screen();
                                        cx.notify();
                                        return;
                                    }
                                    if !was_pressed {
                                        return;
                                    }
                                    this.settings_open = !this.settings_open;
                                    this.harness_menu_open = false;
                                    this.harness_model_menu_open = false;
                                    this.microphone_menu_open = false;
                                    sync_hyprland_overlay_height(if this.settings_open {
                                        OVERLAY_HEIGHT
                                    } else {
                                        OVERLAY_COLLAPSED_HEIGHT
                                    });
                                    if this.settings_open {
                                        window.activate_window();
                                        this.refresh_microphones();
                                        if this.harness_models.is_empty() {
                                            this.refresh_harness_models(
                                                this.selected_harness,
                                                false,
                                                cx,
                                            );
                                        }
                                    }
                                    cx.notify();
                                }),
                            )
                            .child(
                                div().flex().flex_col().gap(px(3.0)).children(
                                    (0..3).map(|_| {
                                        div().size(px(3.0)).rounded_full().bg(rgb(0x8f969e))
                                    }),
                                ),
                            ),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .h(px(38.0))
                            .pl_2()
                            .flex()
                            .items_center()
                            .justify_center()
                            .gap_2()
                            .when(transient_status, |content| {
                                content.justify_center().child(animated_eyes())
                            })
                            .when(!transient_status, |content| {
                                content.child(
                                    div()
                                        .text_size(px(14.0))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(rgb(0xf2f4f7))
                                        .flex_1()
                                        .min_w_0()
                                        .child(response.to_owned())
                                        .with_animation(
                                            format!("pern-reply-{response}"),
                                            Animation::new(std::time::Duration::from_millis(240))
                                                .with_easing(gpui_kit::ease_out_quint()),
                                            |reply, progress| reply.opacity(progress),
                                        ),
                                )
                            }),
                    )
                    .child(
                        Button::new("active-listening")
                            .small()
                            .h(px(38.0))
                            .child(microphone)
                            .accessibility_label(if is_listening {
                                "Turn off active listening"
                            } else {
                                "Turn on active listening"
                            })
                            .custom(
                                ButtonCustomVariant::new(cx)
                                    .color(rgba(0x00000000).into())
                                    .foreground(
                                        rgb(if is_listening { 0xd7eaff } else { 0xc4c9cf }).into(),
                                    )
                                    .hover(rgba(0xffffff20).into())
                                    .active(rgba(0xffffff30).into()),
                            )
                            .on_click(
                                cx.listener(|this, _, _, cx| this.toggle_active_listening(cx)),
                            ),
                    )
                    .with_spring(
                        "pern-pill-width",
                        SpringAnimation::new(SpringConfig::new(170.0, 24.0, 1.0))
                            .to(px(pill_width))
                            .with_epsilon(0.5),
                        |pill, width| pill.w(width),
                    ),
            )
            .when(self.settings_open, |pill| {
                pill.child(self.settings_view(pill_left, cx))
            })
    }
}

fn clamp_overlay_to_screen() {
    if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_none() {
        return;
    }
    let Some(clients) = hyprland_json(&["clients", "-j"]) else {
        return;
    };
    let Some(overlay) = clients.as_array().and_then(|clients| {
        clients.iter().find(|client| {
            client.get("class").and_then(serde_json::Value::as_str) == Some("com.pern.desktop")
        })
    }) else {
        return;
    };
    let monitor_index = overlay
        .get("monitor")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0) as usize;
    let Some(monitor) = hyprland_json(&["monitors", "-j"])
        .and_then(|monitors| monitors.as_array()?.get(monitor_index).cloned())
    else {
        return;
    };
    let Some(at) = overlay.get("at").and_then(serde_json::Value::as_array) else {
        return;
    };
    let Some(size) = overlay.get("size").and_then(serde_json::Value::as_array) else {
        return;
    };
    let Some(monitor_x) = monitor.get("x").and_then(serde_json::Value::as_f64) else {
        return;
    };
    let Some(monitor_y) = monitor.get("y").and_then(serde_json::Value::as_f64) else {
        return;
    };
    let Some(monitor_width) = monitor.get("width").and_then(serde_json::Value::as_f64) else {
        return;
    };
    let Some(monitor_height) = monitor.get("height").and_then(serde_json::Value::as_f64) else {
        return;
    };
    let (Some(x), Some(y), Some(width), Some(height)) = (
        at.first().and_then(serde_json::Value::as_f64),
        at.get(1).and_then(serde_json::Value::as_f64),
        size.first().and_then(serde_json::Value::as_f64),
        size.get(1).and_then(serde_json::Value::as_f64),
    ) else {
        return;
    };
    let x = x.clamp(monitor_x, monitor_x + (monitor_width - width).max(0.0));
    let y = y.clamp(monitor_y, monitor_y + (monitor_height - height).max(0.0));
    let lua = format!(
        "hl.dispatch(hl.dsp.window.move({{ x = {x}, y = {y}, relative = false, window = \"class:com.pern.desktop\" }}))"
    );
    let _ = std::process::Command::new("hyprctl")
        .args(["eval", &lua])
        .output();
}

fn place_overlay_top_center() {
    let Some(monitor) = hyprland_json(&["monitors", "-j"])
        .and_then(|monitors| monitors.as_array()?.first().cloned())
    else {
        return;
    };
    let (Some(x), Some(y), Some(width)) = (
        monitor.get("x").and_then(serde_json::Value::as_f64),
        monitor.get("y").and_then(serde_json::Value::as_f64),
        monitor.get("width").and_then(serde_json::Value::as_f64),
    ) else {
        return;
    };
    let target_x = x + (width - OVERLAY_WIDTH as f64) / 2.0;
    let target_y = y + 100.0;
    let lua = format!(
        "hl.dispatch(hl.dsp.window.move({{ x = {target_x}, y = {target_y}, relative = false, window = \\\"class:com.pern.desktop\\\" }}))"
    );
    let _ = std::process::Command::new("hyprctl")
        .args(["eval", &lua])
        .output();
}

fn hyprland_json(arguments: &[&str]) -> Option<serde_json::Value> {
    let output = std::process::Command::new("hyprctl")
        .args(arguments)
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| serde_json::from_slice(&output.stdout).ok())?
}

fn concise_reply(message: &str) -> String {
    let trimmed = message
        .split_whitespace()
        .take(12)
        .collect::<Vec<_>>()
        .join(" ");
    if trimmed.is_empty() {
        "Done.".to_owned()
    } else {
        trimmed
    }
}

fn avoid_transcript_echo(reply: String, transcript: &str) -> String {
    let normalize = |text: &str| {
        text.chars()
            .filter(|character| character.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect::<String>()
    };
    let spoken = normalize(transcript);
    let answer = normalize(&reply);
    if spoken.len() >= 8 && (answer == spoken || answer.contains(&spoken)) {
        "Done.".to_owned()
    } else {
        reply
    }
}

fn animated_eyes() -> impl IntoElement {
    div().with_animation(
        "pern-animated-eyes",
        Animation::new(std::time::Duration::from_millis(2_800))
            .repeat_synced()
            .with_max_fps(30.0),
        |_, phase| {
            let blink = |offset: f32| {
                let point = (phase + offset) % 1.0;
                (0.84..0.91).contains(&point)
            };
            div()
                .flex()
                .items_center()
                .gap(px(8.0))
                .child(animated_dot(blink(0.0)))
                .child(animated_dot(blink(0.035)))
        },
    )
}

fn animated_dot(blinking: bool) -> impl IntoElement {
    let dot = if blinking {
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"9\" height=\"3\" viewBox=\"0 0 9 3\"><rect x=\"0\" y=\"0.5\" width=\"9\" height=\"2\" rx=\"1\"/></svg>"
    } else {
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"9\" height=\"9\" viewBox=\"0 0 9 9\"><circle cx=\"4.5\" cy=\"4.5\" r=\"4.5\"/></svg>"
    };
    svg()
        .data(dot.as_bytes())
        .w(px(9.0))
        .h(px(if blinking { 3.0 } else { 9.0 }))
        .text_color(rgb(0xf1f4f6))
}

fn main() {
    voice::init_run_log();
    voice::log_event("app_start");
    gpui_kit::application()
        .with_assets(gpui_kit::assets::AllAssets)
        .run(|cx| {
            gpui_kit::init(cx);
            gpui_kit::component::Theme::change(ThemeMode::Dark, None, cx);
            gpui_kit::component::Theme::update(cx, |theme| {
                theme.font_family = "Inter".into();
                theme.mono_font_family = "Inter".into();
            });
            cx.activate(true);

            let overlay_size = size(px(OVERLAY_WIDTH), px(OVERLAY_COLLAPSED_HEIGHT));
            let display_bounds = hyprland_json(&["monitors", "-j"])
                .and_then(|monitors| monitors.as_array()?.first()?.as_object().cloned())
                .and_then(|monitor| {
                    Some(Bounds::new(
                        point(
                            px(monitor.get("x")?.as_f64()? as f32),
                            px(monitor.get("y")?.as_f64()? as f32),
                        ),
                        size(
                            px(monitor.get("width")?.as_f64()? as f32),
                            px(monitor.get("height")?.as_f64()? as f32),
                        ),
                    ))
                })
                .or_else(|| cx.primary_display().map(|display| display.bounds()))
                .unwrap_or_else(|| Bounds::centered(None, overlay_size, cx));
            let position = point(
                display_bounds.origin.x + (display_bounds.size.width - overlay_size.width) / 2.0,
                display_bounds.origin.y + px(100.0),
            );
            let overlay_bounds = Bounds::new(position, overlay_size);
            let initial_x = f32::from(position.x);
            let initial_y = f32::from(position.y);
            let stack = Arc::new(Mutex::new(None));
            let window_stack = Arc::clone(&stack);
            let view = cx.new(|_| PernPill::new(Arc::clone(&window_stack)));
            let window_view = view.clone();
            if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
                let _ = std::process::Command::new("hyprctl")
                    .args([
                        "eval",
                        "hl.window_rule({ match = { class = \"com.pern.desktop\" }, no_blur = true, no_shadow = true, border_size = 0, decorate = false, rounding = 0 })",
                    ])
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .status();
            }
            cx.open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(overlay_bounds)),
                    kind: WindowKind::Normal,
                    focus: false,
                    show: true,
                    is_movable: true,
                    is_resizable: false,
                    is_minimizable: false,
                    app_id: Some("com.pern.desktop".into()),
                    titlebar: None,
                    window_background: WindowBackgroundAppearance::Transparent,
                    window_decorations: Some(WindowDecorations::Client),
                    ..Default::default()
                },
                move |_, _| window_view.clone(),
            )
            .expect("failed to open Pern pill");

            if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
                std::thread::spawn(move || {
                    std::thread::sleep(std::time::Duration::from_millis(250));
                    let move_to = format!("hl.dispatch(hl.dsp.window.move({{ x = {initial_x}, y = {initial_y}, relative = false, window = \"class:com.pern.desktop\" }}))");
                    for lua in [
                        "hl.dispatch(hl.dsp.window.float({ action = \"set\", window = \"class:com.pern.desktop\" }))",
                        "hl.dispatch(hl.dsp.window.pin({ action = \"on\", window = \"class:com.pern.desktop\" }))",
                        &format!("hl.dispatch(hl.dsp.window.resize({{ x = {}, y = {}, relative = false, window = \"class:com.pern.desktop\" }}))", OVERLAY_WIDTH, OVERLAY_COLLAPSED_HEIGHT),
                        &move_to,
                        "hl.dispatch(hl.dsp.window.alter_zorder({ mode = \"top\", window = \"class:com.pern.desktop\" }))",
                    ] {
                        let _ = std::process::Command::new("hyprctl")
                            .args(["eval", lua])
                            .stdout(std::process::Stdio::null())
                            .stderr(std::process::Stdio::null())
                            .status();
                    }
                    place_overlay_top_center();
                    clamp_overlay_to_screen();
                });
            }

            let _ = view.update(cx, |this, cx| {
                this.state = PillState::Ready;
                this.toggle_active_listening(cx);
            });
            let loading_view: Entity<PernPill> = view.clone();
            cx.spawn(async move |cx| {
                let result = cx
                    .background_executor()
                    .spawn(async move { local_stack::LocalStack::load() })
                    .await;
                match &result {
                    Ok(_) => voice::log_debug("stack_load_succeeded"),
                    Err(error) => voice::log_event(format!("stack_load_failed error={error}")),
                }
                let _ = loading_view.update(cx, |this, cx| match result {
                    Ok(stack) => {
                        if let Ok(mut shared) = this.stack.lock() {
                            *shared = Some(stack);
                        }
                        let listening = this.listen_stop.is_some();
                        this.state = if listening {
                            PillState::Listening
                        } else {
                            PillState::Ready
                        };
                        this.show_bubble(if listening { "Listening…" } else { "Ready" }, cx);
                    }
                    Err(error) => {
                        if let Some(stop) = this.listen_stop.take() {
                            stop.store(true, Ordering::SeqCst);
                        }
                        this.state = PillState::Ready;
                        voice::log_event(format!("listening_stopped reason=stack_load_failed error={error}"));
                        this.show_bubble("Pern could not start. Check the local setup.", cx);
                    }
                });
            })
            .detach();
        });
}
