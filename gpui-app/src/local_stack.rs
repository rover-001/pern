use candle_core::Device;
use ctl::ActionStep;
use reqwest::blocking::Client;
use serde_json::{Value, json};
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, Instant};
use stella::inference::{InferenceEngine, InferenceEngineConfig, QuantizationMode};
use stella::schema::{CandidateOption, DecisionInputV1, ReinforcementSignals, TaskType};

const MAIN_MODEL_URL: &str = "http://127.0.0.1:4891/v1/chat/completions";
const MODEL_HEALTH_URL: &str = "http://127.0.0.1:4891/health";
const CDP_PORT: u16 = 9222;
const DEFAULT_MODEL_FILENAME: &str = "qwen1_5-1_8b-chat-q4_k_m.gguf";
const STELLA_CONFIDENCE: f32 = 0.55;
const STELLA_CHOICE: f32 = 0.65;
const MAX_CHAT_PROMPT_BYTES: usize = 2800;

pub struct LocalStack {
    stella: Option<InferenceEngine>,
    stella_loader: Option<thread::JoinHandle<Result<InferenceEngine, String>>>,
    cactus: Option<CactusRouter>,
    os: Option<OsBridge>,
    model_server: ModelServer,
    model_path: PathBuf,
    model_ready: bool,
    last_app: Option<String>,
    last_site: Option<String>,
    last_app_search: Option<String>,
    last_tool_output: Option<String>,
    harness: crate::harness::HarnessConfig,
    harness_session: crate::harness::HarnessSession,
    http: Client,
}

impl LocalStack {
    pub fn load() -> Result<Self, String> {
        let harness = crate::harness::load_config();
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let model_path = selected_model_path();
        crate::voice::log_event(format!(
            "stack_load_start harness={} model={} local_model={}",
            harness.harness.id(),
            harness.model.as_deref().unwrap_or("default"),
            model_path.display()
        ));

        let use_local = harness.harness == crate::harness::HarnessKind::Local;
        // Only spawn local llama-server + Stella + Cactus when Local LLM is selected.
        let (model_server, model_ready) = if use_local {
            match ModelServer::start(&model_path) {
                Ok(server) => {
                    crate::voice::log_debug(format!(
                        "model_server_ready path={} spawned={}",
                        model_path.display(),
                        server.process.is_some()
                    ));
                    (server, true)
                }
                Err(error) => {
                    crate::voice::log_event(format!(
                        "model_server_start_failed path={} error={error}",
                        model_path.display()
                    ));
                    (ModelServer::default(), false)
                }
            }
        } else {
            (ModelServer::default(), false)
        };

        let stella_loader = if use_local {
            match thread::Builder::new()
                .name("pern-stella-warmup".to_owned())
                .spawn(load_stella_engine)
            {
                Ok(loader) => Some(loader),
                Err(error) => {
                    crate::voice::log_event(format!("stella_warmup_spawn_failed error={error}"));
                    None
                }
            }
        } else {
            None
        };

        let cactus = if use_local {
            match CactusRouter::start(&manifest) {
                Ok(cactus) => {
                    crate::voice::log_debug("cactus_router_started");
                    Some(cactus)
                }
                Err(error) => {
                    crate::voice::log_event(format!(
                        "cactus_router_start_failed manifest={} error={error}",
                        manifest.display()
                    ));
                    None
                }
            }
        } else {
            None
        };
        let os = match OsBridge::start() {
            Ok(os) => {
                crate::voice::log_debug(format!(
                    "os_bridge_started socket={}",
                    os.socket.display()
                ));
                Some(os)
            }
            Err(error) => {
                crate::voice::log_event(format!("os_bridge_start_failed error={error}"));
                None
            }
        };
        let (last_app, last_site) = load_context();
        crate::voice::log_debug(format!(
            "stack_components harness={} cactus={} os_bridge={} model_ready={} last_app={} last_site={}",
            harness.harness.id(),
            cactus.is_some(),
            if os.is_some() { "ready" } else { "unavailable" },
            model_ready,
            last_app.as_deref().unwrap_or("none"),
            last_site.as_deref().unwrap_or("none")
        ));
        Ok(Self {
            stella: None,
            stella_loader,
            cactus,
            os,
            model_server,
            model_path,
            model_ready,
            last_app,
            last_site,
            last_app_search: None,
            last_tool_output: None,
            harness,
            harness_session: crate::harness::HarnessSession::default(),
            http: Client::new(),
        })
    }

    pub fn set_harness(
        &mut self,
        kind: crate::harness::HarnessKind,
        model: Option<String>,
    ) -> Result<(), String> {
        let config = crate::harness::HarnessConfig {
            harness: kind,
            model,
        };
        crate::harness::save_config(&config)?;
        self.harness = config;
        self.harness_session.reset();
        if kind == crate::harness::HarnessKind::Local && !self.model_ready {
            if let Ok(server) = ModelServer::start(&self.model_path) {
                self.model_server = server;
                self.model_ready = true;
            }
        }
        crate::voice::log_event(format!(
            "harness_changed harness={} model={}",
            self.harness.harness.id(),
            self.harness.model.as_deref().unwrap_or("default")
        ));
        Ok(())
    }

    fn ensure_stella(&mut self) -> Result<&mut InferenceEngine, String> {
        if self.stella.is_none() {
            let engine = match self.stella_loader.take() {
                Some(loader) => loader.join().map_err(|_| {
                    crate::voice::log_event("stella_warmup_failed reason=loader_panicked");
                    "Pern's action router stopped while loading.".to_owned()
                })??,
                None => load_stella_engine()?,
            };
            self.stella = Some(engine);
        }
        Ok(self.stella.as_mut().expect("Stella was initialized above"))
    }

    pub fn set_model_path(&mut self, path: &str) -> Result<(), String> {
        let path = PathBuf::from(path.trim());
        crate::voice::log_debug(format!(
            "model_change_start path={} previous={} model_ready={}",
            path.display(),
            self.model_path.display(),
            self.model_ready
        ));
        validate_model_path(&path).inspect_err(|error| {
            crate::voice::log_event(format!(
                "model_change_failed path={} stage=validate error={error} exists={}",
                path.display(),
                path.is_file()
            ));
        })?;
        if path == self.model_path && self.model_ready {
            crate::voice::log_debug(format!(
                "model_change_skipped path={} reason=already_ready",
                path.display()
            ));
            return Ok(());
        }
        if self.model_server.process.is_none() {
            let health = Client::builder()
                .timeout(Duration::from_millis(500))
                .build()
                .map_err(|error| {
                    crate::voice::log_event(format!(
                        "model_change_failed path={} stage=health_client error={error}",
                        path.display()
                    ));
                    "Could not check whether the selected model can be changed.".to_owned()
                })?;
            if model_is_ready(&health) {
                crate::voice::log_event(format!(
                    "model_change_failed path={} error=an external llama-server is already ready on port 4891",
                    path.display()
                ));
                return Err(
                    "Stop the current model server before changing the selected file.".to_owned(),
                );
            }
        }

        let previous_path = self.model_path.clone();
        self.model_server.stop();
        match ModelServer::start(&path) {
            Ok(server) => {
                if let Err(error) = save_selected_model_path(&path) {
                    crate::voice::log_event(format!(
                        "model_change_save_failed path={} error={error}",
                        path.display()
                    ));
                    drop(server);
                    self.model_server = ModelServer::start(&previous_path).unwrap_or_default();
                    self.model_ready =
                        self.model_server.process.is_some() || model_is_ready(&Client::new());
                    crate::voice::log_event(format!(
                        "model_change_rollback previous={} model_ready={}",
                        previous_path.display(),
                        self.model_ready
                    ));
                    return Err(error);
                }
                self.model_server = server;
                self.model_path = path;
                self.model_ready = true;
                crate::voice::log_debug("model_change_succeeded");
                Ok(())
            }
            Err(error) => {
                crate::voice::log_event(format!(
                    "model_change_failed path={} stage=start_model error={error}",
                    path.display()
                ));
                match ModelServer::start(&previous_path) {
                    Ok(server) => {
                        self.model_server = server;
                        self.model_ready = true;
                        crate::voice::log_event(format!(
                            "model_change_rollback_succeeded previous={}",
                            previous_path.display()
                        ));
                    }
                    Err(rollback_error) => {
                        self.model_server = ModelServer::default();
                        self.model_ready = false;
                        crate::voice::log_event(format!(
                            "model_change_rollback_failed previous={} error={rollback_error}",
                            previous_path.display()
                        ));
                    }
                }
                Err("Pern could not start that model file.".to_owned())
            }
        }
    }

    pub fn handle(&mut self, prompt: &str) -> Result<String, String> {
        crate::voice::log_event(format!("request_start prompt={prompt:?}"));
        let result = self.handle_request(prompt);
        match &result {
            Ok(response) => {
                crate::voice::log_debug(format!("request_end ok response={response}"));
            }
            Err(error) => {
                crate::voice::log_event(format!(
                    "request_end failed prompt={prompt} error={error}"
                ));
            }
        }
        result
    }

    fn handle_request(&mut self, prompt: &str) -> Result<String, String> {
        let action_prompt = normalize_voice_transcript(prompt);
        if is_incomplete_voice_fragment(&action_prompt) {
            crate::voice::log_event(format!(
                "transcription_ignored reason=incomplete_fragment prompt={action_prompt:?}"
            ));
            return Ok("I only caught a fragment. Please say that again.".to_owned());
        }
        let (foreground_app, foreground_site) = foreground_context();
        let contextual_app_value = foreground_app.clone().or_else(|| self.last_app.clone());
        let foreground_is_non_browser = foreground_app
            .as_deref()
            .is_some_and(|app| !is_browser_app(app));
        let contextual_app_is_browser = contextual_app_value.as_deref().is_none_or(is_browser_app);
        let contextual_site_value = if foreground_is_non_browser || !contextual_app_is_browser {
            foreground_site.clone()
        } else {
            foreground_site.clone().or_else(|| self.last_site.clone())
        };
        let contextual_app = contextual_app_value.as_deref();
        let contextual_site = contextual_site_value.as_deref();
        let open_windows = self.open_window_context();
        if self.harness.harness != crate::harness::HarnessKind::Local {
            if let Some(reply) = self.try_fast_command(
                &action_prompt,
                contextual_app,
                contextual_site,
                &open_windows,
            )? {
                return Ok(reply);
            }
            return self.handle_with_harness(
                prompt,
                contextual_app,
                contextual_site,
                &open_windows,
            );
        }
        let tools = available_tools(contextual_app, contextual_site, &open_windows);
        let tool_context = format!(
            "Active app: {}. Current site: {}. Open windows: {}. Available tools: {}.",
            contextual_app.unwrap_or("none"),
            contextual_site.unwrap_or("none"),
            if open_windows.is_empty() {
                "none".to_owned()
            } else {
                open_windows.join("; ")
            },
            tools.join(", ")
        );
        crate::voice::log_debug(format!(
            "request_context normalized={action_prompt:?} active_app={} current_site={} open_windows={} tools={}",
            contextual_app.unwrap_or("none"),
            contextual_site.unwrap_or("none"),
            if open_windows.is_empty() {
                "none".to_owned()
            } else {
                open_windows.join("; ")
            },
            tools.join(",")
        ));
        let deterministic_launch_targets = explicit_launch_targets(&action_prompt);
        let explicit_non_whatsapp_launch = has_launch_intent(&action_prompt)
            && !deterministic_launch_targets.is_empty()
            && !deterministic_launch_targets
                .iter()
                .any(|(label, _)| label.eq_ignore_ascii_case("whatsapp"));
        let deterministic_action = is_close_request(&action_prompt)
            || type_text_request(&action_prompt).is_some()
            || app_message_request_with_context(
                &action_prompt,
                contextual_app,
                &open_windows,
                self.last_app_search.as_deref(),
            )
            .is_some()
            || is_incomplete_app_message_request(&action_prompt, contextual_app, &open_windows)
            || ui_click_request(&action_prompt).is_some()
            || app_search_correction_request(
                &action_prompt,
                contextual_app,
                &open_windows,
                self.last_app_search.as_deref(),
            )
            .is_some()
            || (!explicit_non_whatsapp_launch
                && app_search_request(&action_prompt, contextual_app, &open_windows).is_some())
            || browser_action_plan(&action_prompt, contextual_app, contextual_site).is_some()
            || !deterministic_launch_targets.is_empty();
        let cactus_proposals = if looks_like_action_request(&action_prompt) && !deterministic_action
        {
            match self.cactus.as_mut() {
                Some(cactus) => match cactus.propose(&action_prompt, &tool_context) {
                    Ok(proposals) => {
                        crate::voice::log_debug(format!(
                            "cactus_propose_succeeded count={}",
                            proposals.len()
                        ));
                        proposals
                    }
                    Err(error) => {
                        crate::voice::log_event(format!(
                            "cactus_propose_failed prompt={action_prompt:?} context={tool_context:?} error={error}"
                        ));
                        Vec::new()
                    }
                },
                None => {
                    crate::voice::log_debug("cactus_propose_skipped reason=router_unavailable");
                    Vec::new()
                }
            }
        } else {
            crate::voice::log_debug("cactus_propose_skipped reason=not_action_request");
            Vec::new()
        };
        if is_close_request(&action_prompt) {
            let target = app_named_after_action(&action_prompt, &["close", "quit", "exit"])
                .or_else(|| contextual_app.map(str::to_owned))
                .ok_or_else(|| "I don't know which app to close yet.".to_owned())?;
            self.close_app(&target)?;
            if self.last_app.as_deref() == Some(target.as_str()) {
                self.last_app = None;
            }
            let opened = app_named_after_action(&action_prompt, &["open", "launch", "start"])
                .filter(|app| app != &target);
            if let Some(app) = &opened {
                self.ensure_window(app)?;
                self.last_app = Some(app.clone());
            }
            save_context(self.last_app.as_deref(), self.last_site.as_deref());
            return Ok(opened.map_or_else(
                || format!("Closed {target}."),
                |app| format!("Closed {target} and opened {app}."),
            ));
        }
        if let Some((app, recipient, message)) = app_message_request_with_context(
            &action_prompt,
            contextual_app,
            &open_windows,
            self.last_app_search.as_deref(),
        ) {
            self.last_app_search = Some(recipient.clone());
            self.last_app = Some(app.clone());
            self.send_app_message(&app, &recipient, &message)?;
            save_context(self.last_app.as_deref(), self.last_site.as_deref());
            return Ok(format!("Sent a message to {recipient}."));
        }
        if let Some(label) = ui_click_request(&action_prompt) {
            let requested_app = requested_app_name(&action_prompt);
            let target = requested_app
                .clone()
                .or_else(|| contextual_app.map(str::to_owned))
                .or_else(|| contextual_site.map(|_| "Chromium".to_owned()))
                .ok_or_else(|| {
                    "Focus the app with that button first, or say which app to use.".to_owned()
                })?;
            if requested_app.is_some() {
                self.ensure_window(&target)?;
            }
            self.click_visible_element(&target, &label)?;
            self.last_app = Some(target.clone());
            save_context(self.last_app.as_deref(), self.last_site.as_deref());
            return Ok(format!("Clicked {label} in {target}."));
        }
        if is_incomplete_app_message_request(&action_prompt, contextual_app, &open_windows) {
            crate::voice::log_event(format!(
                "action_needs_clarification reason=incomplete_whatsapp_message prompt={action_prompt:?}"
            ));
            return Ok(
                "I heard a WhatsApp message request, but not the exact message text. Please say: “send a message to Rahul saying hi.”"
                    .to_owned(),
            );
        }
        if let Some((text, target_input)) = type_text_request(&action_prompt) {
            let launched_target = type_request_launch_target(&action_prompt);
            let target = launched_target.as_deref().or(contextual_app);
            if let Some(target) = launched_target.as_deref() {
                self.ensure_window(target)?;
                self.last_app = Some(target.to_owned());
            }
            self.type_into_focused_or_input(target, &text, target_input)?;
            save_context(self.last_app.as_deref(), self.last_site.as_deref());
            return Ok(format!("Typed {text:?}."));
        }
        if let Some((app, query)) = app_search_correction_request(
            &action_prompt,
            contextual_app,
            &open_windows,
            self.last_app_search.as_deref(),
        ) {
            self.search_app(&app, &query)?;
            self.last_app_search = Some(query.clone());
            self.last_app = Some(app.clone());
            save_context(self.last_app.as_deref(), self.last_site.as_deref());
            return Ok(format!("Searching {app} for {query}."));
        }
        if (is_open_recent_app_result(&action_prompt, contextual_app)
            || self.last_app_search.as_deref().is_some_and(|search| {
                is_recent_whatsapp_contact_followup(
                    &action_prompt,
                    contextual_app,
                    &open_windows,
                    search,
                )
            }))
            && let Some(query) = self.last_app_search.clone()
        {
            self.open_app_search_result("WhatsApp", &query)?;
            return Ok(format!("Opening the WhatsApp chat for {query}."));
        }
        if !explicit_non_whatsapp_launch
            && let Some((app, query)) =
                app_search_request(&action_prompt, contextual_app, &open_windows)
        {
            self.search_app(&app, &query)?;
            self.last_app_search = Some(query.clone());
            self.last_app = Some(app.clone());
            save_context(self.last_app.as_deref(), self.last_site.as_deref());
            if should_open_app_search_result(&action_prompt) {
                self.open_app_search_result(&app, &query)?;
                return Ok(format!("Opened the WhatsApp chat for {query}."));
            }
            return Ok(format!("Searching {app} for {query}."));
        }
        if let Some(mut plan) = browser_action_plan(&action_prompt, contextual_app, contextual_site)
        {
            let proposed = plan.actions.len();
            plan.actions = deduplicate_browser_actions(plan.actions);
            if plan.actions.len() != proposed {
                crate::voice::log_event(format!(
                    "browser_duplicate_actions_collapsed proposed={proposed} dispatched={}",
                    plan.actions.len()
                ));
            }
            if plan.launch_browser {
                self.last_site = None;
            }
            if plan.launch_browser {
                // Wait until the window is registered before running the first
                // navigation action. The old fire-and-forget launch raced the
                // search_browser ensure_window call and could start Chromium twice.
                self.ensure_window(&plan.target)?;
            }
            let mut navigation_started = false;
            let mut completed = 0;
            for action in &plan.actions {
                crate::voice::log_event(format!(
                    "browser_action_dispatch index={} total={} target={:?} action={action:?}",
                    completed + 1,
                    plan.actions.len(),
                    plan.target
                ));
                if navigation_started
                    && matches!(
                        action,
                        BrowserAction::SelectResult(_) | BrowserAction::SelectVideoTitle(_)
                    )
                {
                    std::thread::sleep(Duration::from_millis(900));
                }
                let result = match action {
                    BrowserAction::Search(query) => {
                        let result = self.search_browser(&plan.target, query);
                        navigation_started = true;
                        result
                    }
                    BrowserAction::Visit(url) => {
                        let result = self.search_browser(&plan.target, url);
                        navigation_started = true;
                        result
                    }
                    BrowserAction::Scroll { down, pages } => {
                        self.scroll_browser(&plan.target, *down, *pages)
                    }
                    BrowserAction::SelectResult(index) => {
                        self.select_browser_result(&plan.target, *index)
                    }
                    BrowserAction::SelectVideoTitle(title) => {
                        self.select_browser_video_title(&plan.target, title)
                    }
                };
                if let Err(error) = result {
                    return Err(format!(
                        "{completed} actions completed; action {} failed: {error}",
                        completed + 1
                    ));
                }
                completed += 1;
                if let BrowserAction::Visit(url) = action {
                    self.last_site = Some(url.clone());
                }
            }
            self.last_app = Some(plan.target.clone());
            save_context(self.last_app.as_deref(), self.last_site.as_deref());
            return Ok(match plan.actions.last() {
                Some(BrowserAction::Search(query)) => {
                    format!("Searching for {}.", concise_action_label(query))
                }
                Some(BrowserAction::Visit(url)) => {
                    if url.contains("youtube.com/results?search_query=") {
                        "Searching YouTube.".to_owned()
                    } else {
                        format!("Opening {}.", concise_action_label(url))
                    }
                }
                Some(BrowserAction::Scroll { down, .. }) => if *down {
                    "Scrolled down."
                } else {
                    "Scrolled up."
                }
                .to_owned(),
                Some(BrowserAction::SelectResult(index)) => {
                    format!("Opening result {index}.")
                }
                Some(BrowserAction::SelectVideoTitle(title)) => {
                    format!("Opening the YouTube video {title}.")
                }
                None => format!("Ready in {}.", plan.target),
            });
        }
        if let Some((application, query)) = cactus_proposals.iter().find_map(|proposal| {
            if let CactusProposal::AppSearch { application, query } = proposal {
                Some((application.as_str(), query.as_str()))
            } else {
                None
            }
        }) && (application.eq_ignore_ascii_case(contextual_app.unwrap_or_default())
            || open_windows.iter().any(|window| {
                window
                    .to_ascii_lowercase()
                    .contains(&application.to_ascii_lowercase())
            }))
        {
            self.search_app(application, query)?;
            self.last_app_search = Some(query.to_owned());
            self.last_app = Some(application.to_owned());
            if should_open_app_search_result(&action_prompt) {
                self.open_app_search_result(application, query)?;
                return Ok(format!("Opened the WhatsApp chat for {query}."));
            }
            return Ok(format!("Searching {application} for {query}."));
        }
        if let Some((application, recipient, message)) =
            cactus_proposals.iter().find_map(|proposal| {
                if let CactusProposal::AppMessage {
                    application,
                    recipient,
                    message,
                } = proposal
                {
                    Some((application.as_str(), recipient.as_str(), message.as_str()))
                } else {
                    None
                }
            })
            && (application.eq_ignore_ascii_case(contextual_app.unwrap_or_default())
                || open_windows.iter().any(|window| {
                    window
                        .to_ascii_lowercase()
                        .contains(&application.to_ascii_lowercase())
                }))
        {
            self.last_app_search = Some(recipient.to_owned());
            self.last_app = Some(application.to_owned());
            self.send_app_message(application, recipient, message)?;
            save_context(self.last_app.as_deref(), self.last_site.as_deref());
            return Ok(format!("Sent a message to {recipient}."));
        }
        if let Some(label) = cactus_proposals.iter().find_map(|proposal| {
            if let CactusProposal::UiClickElement(label) = proposal {
                Some(label.as_str())
            } else {
                None
            }
        }) && let Some(target) =
            contextual_app.or_else(|| contextual_site.is_some().then_some("Chromium"))
        {
            self.click_visible_element(target, label)?;
            self.last_app = Some(target.to_owned());
            save_context(self.last_app.as_deref(), self.last_site.as_deref());
            return Ok(format!("Clicked {label} in {target}."));
        }
        if is_browser_context(contextual_app, contextual_site) {
            let actions = cactus_proposals
                .iter()
                .filter_map(|proposal| match proposal {
                    CactusProposal::BrowserSearch(query) => {
                        Some(BrowserAction::Search(query.clone()))
                    }
                    CactusProposal::BrowserScroll { down, pages } => Some(BrowserAction::Scroll {
                        down: *down,
                        pages: *pages,
                    }),
                    CactusProposal::BrowserSelectResult(index) => {
                        Some(BrowserAction::SelectResult(*index))
                    }
                    _ => None,
                })
                .collect::<Vec<_>>();
            let proposal_action_count = actions.len();
            let actions = deduplicate_browser_actions(actions);
            if actions.len() != proposal_action_count {
                crate::voice::log_event(format!(
                    "browser_duplicate_actions_collapsed proposed={proposal_action_count} dispatched={}",
                    actions.len()
                ));
            }
            if !actions.is_empty() {
                let target = contextual_app.unwrap_or("Chromium");
                let mut completed = 0;
                for action in &actions {
                    crate::voice::log_event(format!(
                        "browser_action_dispatch index={} total={} target={target:?} action={action:?}",
                        completed + 1,
                        actions.len()
                    ));
                    let result = match action {
                        BrowserAction::Search(query) => self.search_browser(target, query),
                        BrowserAction::Visit(url) => self.search_browser(target, url),
                        BrowserAction::Scroll { down, pages } => {
                            self.scroll_browser(target, *down, *pages)
                        }
                        BrowserAction::SelectResult(index) => {
                            self.select_browser_result(target, *index)
                        }
                        BrowserAction::SelectVideoTitle(title) => {
                            self.select_browser_video_title(target, title)
                        }
                    };
                    if let Err(error) = result {
                        return Err(format!(
                            "{completed} actions completed; action {} failed: {error}",
                            completed + 1
                        ));
                    }
                    completed += 1;
                }
                self.last_app = Some(target.to_owned());
                save_context(self.last_app.as_deref(), self.last_site.as_deref());
                return Ok("Done.".to_owned());
            }
        }
        let mut explicit_targets = deterministic_launch_targets;
        if explicit_targets.is_empty() && has_launch_intent(&action_prompt) {
            if let Some(target) = self.choose_fuzzy_app_target(&action_prompt)? {
                explicit_targets.push(target);
            }
        }
        let explicit_url = explicit_url(&action_prompt);
        let route = if has_launch_intent(&action_prompt) || explicit_url.is_some() {
            RouteChoice {
                id: "open_application".to_owned(),
                choice_probability: 1.0,
                confidence: 1.0,
            }
        } else if !looks_like_action_request(&action_prompt) {
            // Ordinary conversation has no tool-routing ambiguity. Calling the
            // CPU route model here added several seconds before every first reply.
            RouteChoice {
                id: "chat".to_owned(),
                choice_probability: 1.0,
                confidence: 1.0,
            }
        } else {
            match self.choose_route(prompt, &tool_context, &tools) {
                Ok(route) => route,
                Err(error) if !looks_like_action_request(&action_prompt) => {
                    crate::voice::log_event(format!(
                        "stella_route_fallback_to_chat prompt={prompt:?} error={error}"
                    ));
                    return self.chat(prompt);
                }
                Err(error) => {
                    crate::voice::log_event(format!(
                        "stella_route_failed prompt={prompt:?} error={error}"
                    ));
                    return Err(error);
                }
            }
        };
        crate::voice::log_debug(format!(
            "stella_route_selected id={} probability={:.3} confidence={:.3}",
            route.id, route.choice_probability, route.confidence
        ));
        if route.id != "chat"
            && route.id != "open_application"
            && route.choice_probability >= STELLA_CHOICE
            && route.confidence >= STELLA_CONFIDENCE
        {
            match route.id.as_str() {
                "browser_scroll_up_down" if is_browser_context(contextual_app, contextual_site) => {
                    if let Some((down, pages)) = browser_scroll_request(&action_prompt) {
                        self.scroll_browser(contextual_app.unwrap_or("Chromium"), down, pages)?;
                        return Ok(if down {
                            "Scrolled down."
                        } else {
                            "Scrolled up."
                        }
                        .to_owned());
                    }
                }
                "browser_open_numbered_result"
                    if is_browser_context(contextual_app, contextual_site) =>
                {
                    if let Some(index) = select_result_index(&action_prompt) {
                        self.select_browser_result(contextual_app.unwrap_or("Chromium"), index)?;
                        return Ok(format!("Opening result {index}."));
                    }
                }
                "browser_search" if is_browser_context(contextual_app, contextual_site) => {
                    if let Some(query) = browser_search_query(&action_prompt) {
                        self.search_browser(contextual_app.unwrap_or("Chromium"), &query)?;
                        return Ok(format!("Searching for {}.", concise_action_label(&query)));
                    }
                }
                "browser_open_link_by_url"
                    if is_browser_context(contextual_app, contextual_site) =>
                {
                    if let Some(url) = explicit_url.clone() {
                        self.search_browser(contextual_app.unwrap_or("Chromium"), &url)?;
                        return Ok(format!("Opening {}.", concise_action_label(&url)));
                    }
                }
                "whatsapp_search_contact_or_chat" => {
                    if let Some((app, query)) =
                        app_search_request(&action_prompt, contextual_app, &open_windows)
                    {
                        self.search_app(&app, &query)?;
                        if should_open_app_search_result(&action_prompt) {
                            self.open_app_search_result(&app, &query)?;
                            return Ok(format!("Opened the WhatsApp chat for {query}."));
                        }
                        return Ok(format!("Searching {app} for {query}."));
                    }
                }
                _ => {}
            }
        }
        if route.id == "open_application"
            && route.choice_probability >= STELLA_CHOICE
            && route.confidence >= STELLA_CONFIDENCE
        {
            let mut actions = explicit_targets;
            if let Some(url) = explicit_url {
                actions.push((url.clone(), vec!["chromium".to_owned(), url]));
            }
            let has_explicit_actions = !actions.is_empty();
            for proposal in cactus_proposals
                .into_iter()
                .filter_map(|proposal| match proposal {
                    CactusProposal::OpenApplication(label) => {
                        if has_explicit_actions
                            || !proposal_matches_prompt(&action_prompt, &label)
                        {
                            crate::voice::log_debug(format!(
                                "cactus_open_application_ignored label={label:?} prompt={action_prompt:?}"
                            ));
                            return None;
                        }
                        app_argv(&label).map(|argv| (label, argv))
                    }
                    CactusProposal::OpenUrl(url) => {
                        safe_url(&url).then(|| (url.clone(), vec!["chromium".to_owned(), url]))
                    }
                    _ => None,
                })
            {
                if !actions
                    .iter()
                    .any(|(_, existing_argv)| existing_argv == &proposal.1)
                {
                    actions.push(proposal);
                }
            }
            if actions.is_empty() {
                return Err("I couldn't match that app. Say the app name again.".to_owned());
            }
            let mut opened = Vec::new();
            for (label, argv) in actions {
                if !valid_action_argv(&label, &argv) {
                    continue;
                }
                if safe_url(&label) {
                    self.search_browser("Chromium", &label)?;
                } else {
                    self.ensure_window(&label)?;
                }
                opened.push(label);
            }
            if opened.is_empty() {
                Err("Pern could not find a supported app or site to open.".to_owned())
            } else {
                self.last_app = opened.last().cloned();
                save_context(self.last_app.as_deref(), self.last_site.as_deref());
                Ok(format!("Opened {}.", opened.join(" and ")))
            }
        } else {
            self.chat(prompt)
        }
    }

    fn try_fast_command(
        &mut self,
        action_prompt: &str,
        contextual_app: Option<&str>,
        _contextual_site: Option<&str>,
        open_windows: &[String],
    ) -> Result<Option<String>, String> {
        let trimmed = action_prompt
            .trim()
            .trim_end_matches(|ch: char| matches!(ch, '.' | '!' | '?'))
            .trim();
        let lowered = trimmed.to_ascii_lowercase();
        // Only fast-path simple single-intent commands with no chaining.
        if [" and ", " then ", ",", " but ", " also ", " after "]
            .iter()
            .any(|sep| lowered.contains(sep))
        {
            return Ok(None);
        }
        // Simple tab/browser/media shortcuts
        fn strip_prefix_courtesy(text: &str) -> &str {
            let mut s = text.trim();
            for p in [
                "hey ",
                "okay ",
                "ok ",
                "uh ",
                "um ",
                "please ",
                "can you ",
                "could you ",
                "would you ",
                "just ",
            ] {
                if let Some(rest) = s.strip_prefix(p) {
                    s = rest.trim();
                }
            }
            s
        }
        let core = strip_prefix_courtesy(&lowered);
        match core {
            "close all tabs" | "close all the tabs" => {
                if let Some(browser) = contextual_app.filter(|app| is_browser_app(app)) {
                    crate::voice::log_debug("fast_path action=close_all_tabs");
                    self.close_app(browser)?;
                    if self.last_app.as_deref() == Some(browser) {
                        self.last_app = None;
                    }
                    save_context(self.last_app.as_deref(), self.last_site.as_deref());
                    return Ok(Some(format!("Closed all tabs ({browser}).")));
                }
            }
            "close tab" | "close this tab" | "close the tab" => {
                if let Some(browser) = contextual_app.filter(|app| is_browser_app(app)) {
                    crate::voice::log_debug("fast_path action=close_tab");
                    self.send_shortcut(Some(browser), "CTRL+W", 1)?;
                    return Ok(Some("Closed tab.".to_owned()));
                }
            }
            "new tab" | "open a new tab" | "open new tab" => {
                if let Some(browser) = contextual_app.filter(|app| is_browser_app(app)) {
                    crate::voice::log_debug("fast_path action=new_tab");
                    self.send_shortcut(Some(browser), "CTRL+T", 1)?;
                    return Ok(Some("Opened a new tab.".to_owned()));
                }
            }
            "refresh" | "reload" | "refresh page" | "reload page" | "refresh the page" => {
                if let Some(browser) = contextual_app.filter(|app| is_browser_app(app)) {
                    crate::voice::log_debug("fast_path action=refresh");
                    self.send_shortcut(Some(browser), "CTRL+R", 1)?;
                    return Ok(Some("Refreshed.".to_owned()));
                }
            }
            "go back" | "back" => {
                if let Some(app) = contextual_app {
                    crate::voice::log_debug(format!("fast_path action=go_back target={app:?}"));
                    self.send_shortcut(Some(app), "ALT+LEFT", 1)?;
                    return Ok(Some("Went back.".to_owned()));
                }
            }
            "go forward" | "forward" => {
                if let Some(app) = contextual_app {
                    crate::voice::log_debug(format!("fast_path action=go_forward target={app:?}"));
                    self.send_shortcut(Some(app), "ALT+RIGHT", 1)?;
                    return Ok(Some("Went forward.".to_owned()));
                }
            }
            "scroll down" => {
                let target = contextual_app;
                crate::voice::log_debug(format!("fast_path action=scroll_down target={target:?}"));
                self.send_shortcut(target, "PAGEDOWN", 2)?;
                return Ok(Some("Scrolled down.".to_owned()));
            }
            "scroll up" => {
                let target = contextual_app;
                crate::voice::log_debug(format!("fast_path action=scroll_up target={target:?}"));
                self.send_shortcut(target, "PAGEUP", 2)?;
                return Ok(Some("Scrolled up.".to_owned()));
            }
            _ => {}
        }
        // Simple close app: "close Discord", "Okay, close Discord."
        if is_close_request(action_prompt)
            && let Some(target) = app_named_after_action(action_prompt, &["close", "quit", "exit"])
            && !core.contains("tab")
        {
            crate::voice::log_debug(format!("fast_path action=close_app target={target:?}"));
            self.close_app(&target)?;
            if self.last_app.as_deref() == Some(target.as_str()) {
                self.last_app = None;
            }
            save_context(self.last_app.as_deref(), self.last_site.as_deref());
            return Ok(Some(format!("Closed {target}.")));
        }
        // Simple open app: "open Discord", "open Anarc", "open T3 code", "go back to T3"
        if has_launch_intent(action_prompt)
            && !lowered.contains("search")
            && !lowered.contains("message")
            && !lowered.contains("send")
            && !lowered.contains("ask ")
            && !lowered.contains("chat")
            && !lowered.contains("tab")
            && !lowered.contains("video")
            && !lowered.contains("youtube")
            && !lowered.contains("reddit")
            && !lowered.contains("linkedin")
            && !lowered.contains("google")
            && !lowered.contains("http")
            && app_search_request(action_prompt, contextual_app, open_windows).is_none()
        {
            let targets = explicit_launch_targets(action_prompt);
            if targets.len() == 1 {
                let target = canonical_app_name(&targets[0].0);
                // Ensure the command is really just "open <app>" (few extra words)
                let word_count = core.split_whitespace().count();
                if word_count <= 5 {
                    crate::voice::log_debug(format!("fast_path action=open_app target={target:?}"));
                    self.ensure_window(target)?;
                    self.last_app = Some(target.to_owned());
                    save_context(self.last_app.as_deref(), self.last_site.as_deref());
                    return Ok(Some(format!("Opened {target}.")));
                }
            }
        }
        Ok(None)
    }

    fn send_shortcut(
        &mut self,
        target: Option<&str>,
        chord: &str,
        repeat: u8,
    ) -> Result<(), String> {
        let mut steps = Vec::new();
        if let Some(app) = target {
            steps.push(ActionStep::WinFocus {
                target: compositor_target(app).to_owned(),
            });
            steps.push(ActionStep::Sleep { ms: 100 });
        }
        for _ in 0..repeat.clamp(1, 10) {
            steps.push(ActionStep::Key {
                chord: chord.to_owned(),
            });
            if repeat > 1 {
                steps.push(ActionStep::Sleep { ms: 60 });
            }
        }
        self.send_key_action(steps)
    }

    fn quick_switch_app(&mut self, app: &str, query: &str) -> Result<(), String> {
        let target = canonical_app_name(app);
        self.ensure_window(target)?;
        let shortcut = match target.to_ascii_lowercase().as_str() {
            "visual studio code" | "vs code" | "vscode" | "code" | "zed" => "CTRL+P",
            _ => "CTRL+K",
        };
        self.send_key_action(vec![
            ActionStep::WinFocus {
                target: compositor_target(target).to_owned(),
            },
            ActionStep::Sleep { ms: 120 },
            ActionStep::Key {
                chord: shortcut.to_owned(),
            },
            ActionStep::Sleep { ms: 200 },
            ActionStep::TypeText {
                text: query.to_owned(),
            },
            ActionStep::Sleep { ms: 260 },
            ActionStep::Key {
                chord: "ENTER".to_owned(),
            },
        ])?;
        self.last_app = Some(target.to_owned());
        Ok(())
    }

    fn handle_with_harness(
        &mut self,
        prompt: &str,
        contextual_app: Option<&str>,
        contextual_site: Option<&str>,
        open_windows: &[String],
    ) -> Result<String, String> {
        let context = format!(
            "Active app: {}. Current site: {}. Recent WhatsApp search: {}. Open windows: {}.",
            contextual_app.unwrap_or("none"),
            contextual_site.unwrap_or("none"),
            self.last_app_search.as_deref().unwrap_or("none"),
            if open_windows.is_empty() {
                "none".to_owned()
            } else {
                open_windows.join("; ")
            }
        );
        let installed_apps = installed_desktop_apps()
            .iter()
            .map(|app| app.name.clone())
            .collect::<Vec<_>>();
        let custom_tools = crate::custom_tools::list_tools();
        let custom_tools_summary = if custom_tools.is_empty() {
            "none".to_owned()
        } else {
            custom_tools
                .iter()
                .map(|tool| format!("{} ({}): {}", tool.name, tool.kind, tool.description))
                .collect::<Vec<_>>()
                .join("; ")
        };
        let mut decision = crate::harness::plan_actions_with_session(
            self.harness.harness,
            self.harness.model.as_deref(),
            prompt,
            &context,
            &installed_apps,
            &custom_tools_summary,
            &mut self.harness_session,
            Duration::from_secs(30),
        )?;
        let mut total_completed = 0usize;
        for round in 0..3 {
            crate::voice::log_event(format!(
                "harness_decision round={round} harness={} actions={} continue={} reply={:?}",
                self.harness.harness.id(),
                decision.actions.len(),
                decision.continue_loop,
                decision.reply
            ));
            let mut round_outputs = Vec::new();
            for action in &decision.actions {
                match self.execute_planned_action(action, contextual_app) {
                    Ok(output) => {
                        if let Some(text) = output {
                            self.last_tool_output = Some(text.clone());
                            round_outputs.push(text);
                        }
                        total_completed += 1;
                    }
                    Err(error) => {
                        return Err(format!(
                            "{total_completed} actions completed; action {} failed: {error}",
                            total_completed + 1
                        ));
                    }
                }
            }
            if !decision.continue_loop || round_outputs.is_empty() || round == 2 {
                break;
            }
            let combined_output = round_outputs.join("\n---\n");
            decision = crate::harness::continue_with_tool_output(
                self.harness.harness,
                self.harness.model.as_deref(),
                prompt,
                &combined_output,
                &mut self.harness_session,
                Duration::from_secs(30),
            )?;
        }
        save_context(self.last_app.as_deref(), self.last_site.as_deref());
        let reply = decision.reply.trim();
        if reply.is_empty() {
            Ok(if total_completed == 0 {
                "Done.".to_owned()
            } else {
                format!("Done ({total_completed}).")
            })
        } else {
            Ok(reply.to_owned())
        }
    }

    fn execute_planned_action(
        &mut self,
        action: &crate::harness::PlannedAction,
        contextual_app: Option<&str>,
    ) -> Result<Option<String>, String> {
        use crate::harness::PlannedAction;
        match action {
            PlannedAction::OpenApp { app } => {
                let target = canonical_app_name(app);
                self.ensure_window(target)?;
                self.last_app = Some(target.to_owned());
                Ok(None)
            }
            PlannedAction::CloseApp { app } => {
                let target = canonical_app_name(app);
                self.close_app(target)?;
                if self.last_app.as_deref() == Some(target) {
                    self.last_app = None;
                }
                Ok(None)
            }
            PlannedAction::BrowserOpen {
                browser,
                url,
                new_tab,
            } => {
                let target = browser
                    .as_deref()
                    .or_else(|| contextual_app.filter(|app| is_browser_app(app)))
                    .unwrap_or("Chromium");
                self.search_browser_in_tab(target, url, *new_tab)?;
                self.last_app = Some(canonical_app_name(target).to_owned());
                self.last_site = Some(url.clone());
                Ok(None)
            }
            PlannedAction::BrowserSearch {
                browser,
                query,
                site,
                new_tab,
            } => {
                let target = browser
                    .as_deref()
                    .or_else(|| contextual_app.filter(|app| is_browser_app(app)))
                    .unwrap_or("Chromium");
                let url = match site.as_deref().map(str::to_ascii_lowercase).as_deref() {
                    Some("youtube") => youtube_search_url(query),
                    Some("reddit") => format!(
                        "https://www.reddit.com/search/?q={}",
                        encode_query_component(query)
                    ),
                    Some("google") => format!(
                        "https://www.google.com/search?q={}",
                        encode_query_component(query)
                    ),
                    _ => query.clone(),
                };
                self.search_browser_in_tab(target, &url, *new_tab)?;
                self.last_app = Some(canonical_app_name(target).to_owned());
                if url.starts_with("http") {
                    self.last_site = Some(url);
                }
                Ok(None)
            }
            PlannedAction::BrowserScroll {
                browser,
                down,
                pages,
            } => {
                let target = browser.as_deref().or(contextual_app);
                let chord = if *down { "PAGEDOWN" } else { "PAGEUP" };
                self.send_shortcut(target, chord, (*pages).clamp(1, 12))?;
                Ok(None)
            }
            PlannedAction::BrowserSelectResult { browser, index } => {
                let target = browser
                    .as_deref()
                    .or_else(|| contextual_app.filter(|app| is_browser_app(app)))
                    .unwrap_or("Chromium");
                self.select_browser_result(target, *index)?;
                Ok(None)
            }
            PlannedAction::BrowserSelectVideoTitle { browser, title } => {
                let target = browser
                    .as_deref()
                    .or_else(|| contextual_app.filter(|app| is_browser_app(app)))
                    .unwrap_or("Chromium");
                self.select_browser_video_title(target, title)?;
                Ok(None)
            }
            PlannedAction::ClickControl { app, label } => {
                let target = app.as_deref().or(contextual_app).unwrap_or("Anarc");
                self.click_visible_element(target, label)?;
                Ok(None)
            }
            PlannedAction::TypeText {
                app,
                text,
                explicit_input,
                submit,
            } => {
                let target = app.as_deref().or(contextual_app);
                self.type_into_focused_or_input(target, text, *explicit_input)?;
                if *submit {
                    self.send_shortcut(target, "ENTER", 1)?;
                }
                Ok(None)
            }
            PlannedAction::KeyChord { app, chord, repeat } => {
                let target = app.as_deref().or(contextual_app);
                self.send_shortcut(target, chord, *repeat)?;
                Ok(None)
            }
            PlannedAction::CloseTab { browser, all } => {
                let target = browser
                    .as_deref()
                    .or_else(|| contextual_app.filter(|app| is_browser_app(app)))
                    .unwrap_or("Chromium");
                if *all {
                    self.close_app(target)?;
                    if self.last_app.as_deref() == Some(canonical_app_name(target)) {
                        self.last_app = None;
                    }
                } else {
                    self.send_shortcut(Some(target), "CTRL+W", 1)?;
                }
                Ok(None)
            }
            PlannedAction::QuickSwitch { app, query } => {
                self.quick_switch_app(app, query)?;
                Ok(None)
            }
            PlannedAction::ReadScreen { app } => {
                let target = app.as_deref().or(contextual_app).unwrap_or("WhatsApp");
                let (_, snapshot) = self.app_ui_snapshot(target, None, None)?;
                let text = snapshot
                    .elements
                    .iter()
                    .filter(|el| !el.name.trim().is_empty())
                    .take(40)
                    .map(|el| format!("{}: {}", el.role, el.name))
                    .collect::<Vec<_>>()
                    .join("\n");
                crate::voice::log_event(format!(
                    "read_screen target={target:?} count={} bytes={}",
                    snapshot.elements.len(),
                    text.len()
                ));
                Ok(Some(text))
            }
            PlannedAction::AnarcSee { scope, tab_id } => {
                let mut args = serde_json::Map::new();
                if let Some(scope) = scope {
                    args.insert("scope".to_owned(), json!(scope));
                }
                if let Some(tab_id) = tab_id {
                    args.insert("tab_id".to_owned(), json!(tab_id));
                }
                let out = crate::anarc_mcp::call_tool("see", Value::Object(args))?;
                Ok(Some(out))
            }
            PlannedAction::AnarcDo { ops, tab_id } => {
                let mut args = serde_json::Map::new();
                args.insert("ops".to_owned(), json!(ops));
                if let Some(tab_id) = tab_id {
                    args.insert("tab_id".to_owned(), json!(tab_id));
                }
                let out = crate::anarc_mcp::call_tool("do", Value::Object(args))?;
                Ok(Some(out))
            }
            PlannedAction::AnarcRead {
                target,
                mode,
                max,
                tab_id,
            } => {
                let mut args = serde_json::Map::new();
                args.insert(
                    "target".to_owned(),
                    json!(target.as_deref().unwrap_or("page")),
                );
                args.insert("mode".to_owned(), json!(mode.as_deref().unwrap_or("text")));
                args.insert("max".to_owned(), json!(max.unwrap_or(4000)));
                if let Some(tab_id) = tab_id {
                    args.insert("tab_id".to_owned(), json!(tab_id));
                }
                let out = crate::anarc_mcp::call_tool("read", Value::Object(args))?;
                Ok(Some(out))
            }
            PlannedAction::AnarcFind { q, tab_id } => {
                let mut args = serde_json::Map::new();
                args.insert("q".to_owned(), json!(q));
                if let Some(tab_id) = tab_id {
                    args.insert("tab_id".to_owned(), json!(tab_id));
                }
                let out = crate::anarc_mcp::call_tool("find", Value::Object(args))?;
                Ok(Some(out))
            }
            PlannedAction::AnarcEval { script, tab_id } => {
                let mut args = serde_json::Map::new();
                args.insert("script".to_owned(), json!(script));
                if let Some(tab_id) = tab_id {
                    args.insert("tab_id".to_owned(), json!(tab_id));
                }
                let out = crate::anarc_mcp::call_tool("eval", Value::Object(args))?;
                Ok(Some(out))
            }
            PlannedAction::AnarcTabs => {
                let out = crate::anarc_mcp::call_tool("tabs", json!({}))?;
                Ok(Some(out))
            }
            PlannedAction::ClipboardPaste { app, text } => {
                let payload = text
                    .as_deref()
                    .or(self.last_tool_output.as_deref())
                    .ok_or_else(|| "Nothing was read or copied to paste yet.".to_owned())?
                    .to_owned();
                let mut wl = Command::new("wl-copy")
                    .stdin(Stdio::piped())
                    .spawn()
                    .map_err(|error| format!("Could not run wl-copy: {error}"))?;
                if let Some(mut stdin) = wl.stdin.take() {
                    let _ = stdin.write_all(payload.as_bytes());
                }
                let _ = wl.wait();
                let target = app.as_deref().or(contextual_app);
                if let Some(target) = target {
                    self.ensure_window(canonical_app_name(target))?;
                    self.last_app = Some(canonical_app_name(target).to_owned());
                }
                self.send_shortcut(target, "CTRL+V", 1)?;
                Ok(None)
            }
            PlannedAction::CreateTool {
                name,
                description,
                language,
                script,
            } => {
                let saved =
                    crate::custom_tools::save_script_tool(name, description, language, script)?;
                Ok(Some(format!("Created tool {saved:?}.")))
            }
            PlannedAction::RunTool { name, args } => {
                let out = crate::custom_tools::run_tool(name, args)?;
                Ok(Some(out))
            }
            PlannedAction::WhatsappSearch { contact, open_chat } => {
                self.search_app("WhatsApp", contact)?;
                self.last_app_search = Some(contact.clone());
                self.last_app = Some("WhatsApp".to_owned());
                if *open_chat {
                    self.open_app_search_result("WhatsApp", contact)?;
                }
                Ok(None)
            }
            PlannedAction::WhatsappSend { contact, message } => {
                self.last_app_search = Some(contact.clone());
                self.last_app = Some("WhatsApp".to_owned());
                self.send_app_message("WhatsApp", contact, message)?;
                Ok(None)
            }
        }
    }

    fn ensure_os_bridge(&mut self) -> Result<PathBuf, String> {
        if self.os.is_none() {
            self.os = Some(OsBridge::start().map_err(|error| {
                crate::voice::log_event(format!("os_bridge_retry_failed={error}"));
                "Desktop actions are unavailable right now.".to_owned()
            })?);
        }
        Ok(self.os.as_ref().unwrap().socket.clone())
    }

    fn send_key_action(&mut self, steps: Vec<ActionStep>) -> Result<(), String> {
        let socket = self.ensure_os_bridge()?;
        let reply = ctl::send_request(
            &socket,
            &ctl::Request::Do {
                steps,
                confirmed: true,
                target: None,
            },
        )
        .map_err(|error| format!("Pern could not send the keyboard action: {error}"))?;
        if reply.ok {
            Ok(())
        } else {
            Err(reply
                .error
                .unwrap_or_else(|| "Anarc OS could not perform the keyboard action.".to_owned()))
        }
    }

    fn close_app(&mut self, target: &str) -> Result<(), String> {
        let windows = matching_hyprland_windows(target);
        if !windows.is_empty() {
            for (address, _) in &windows {
                let lua_cmd = format!("hl.dsp.window.close(\"address:{address}\")");
                let lua_output = Command::new("hyprctl")
                    .args(["dispatch", &lua_cmd])
                    .output()
                    .map_err(|error| format!("Could not close {target}: {error}"))?;
                let lua_stdout = String::from_utf8_lossy(&lua_output.stdout)
                    .trim()
                    .to_owned();
                let lua_ok = lua_output.status.success() && !lua_stdout.starts_with("error:");
                if !lua_ok {
                    let output = Command::new("hyprctl")
                        .args(["dispatch", "closewindow", &format!("address:{address}")])
                        .output()
                        .map_err(|error| format!("Could not close {target}: {error}"))?;
                    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
                    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_owned();
                    if !output.status.success() || stdout.starts_with("error:") {
                        crate::voice::log_event(format!(
                            "close_app_dispatch_failed target={target:?} address={address} lua_stdout={lua_stdout:?} stderr={stderr:?} stdout={stdout:?}"
                        ));
                        return Err(format!("Could not close {target}."));
                    }
                }
            }
            for _ in 0..8 {
                if matching_hyprland_windows(target).is_empty() {
                    crate::voice::log_debug(format!(
                        "close_app_succeeded target={target:?} closed_count={}",
                        windows.len()
                    ));
                    return Ok(());
                }
                thread::sleep(Duration::from_millis(120));
            }
            // Some Electron apps (like Discord) ignore compositor close or hide to tray.
            let remaining = matching_hyprland_windows(target);
            let mut signaled = 0usize;
            for (_, pid) in &remaining {
                if let Some(pid) = pid
                    && *pid > 1
                {
                    let status = Command::new("kill")
                        .args(["-TERM", &pid.to_string()])
                        .status();
                    if status.is_ok_and(|s| s.success()) {
                        signaled += 1;
                    }
                }
            }
            if signaled > 0 {
                crate::voice::log_debug(format!(
                    "close_app_sigterm_sent target={target:?} signaled={signaled}"
                ));
                for _ in 0..12 {
                    if matching_hyprland_windows(target).is_empty() {
                        crate::voice::log_debug(format!(
                            "close_app_succeeded_via_sigterm target={target:?}"
                        ));
                        return Ok(());
                    }
                    thread::sleep(Duration::from_millis(120));
                }
            }
            let still_open = matching_hyprland_windows(target);
            crate::voice::log_event(format!(
                "close_app_still_open target={target:?} remaining={:?}",
                still_open
                    .iter()
                    .map(|(addr, _)| addr.as_str())
                    .collect::<Vec<_>>()
            ));
            return Err(format!(
                "I asked {target} to close, but its window is still open."
            ));
        }
        crate::voice::log_event(format!("close_app_no_window_found target={target:?}"));
        Err(format!("I couldn't find an open {target} window to close."))
    }

    fn type_into_focused_or_input(
        &mut self,
        contextual_app: Option<&str>,
        text: &str,
        explicit_input: bool,
    ) -> Result<(), String> {
        let Some(target) = contextual_app else {
            crate::voice::log_event(format!(
                "type_text_refused reason=no_target_window explicit_input={explicit_input} text_bytes={}",
                text.len()
            ));
            return Err(
                "I'm not sure which app you want me to type into. Focus that app first.".to_owned(),
            );
        };
        if target.to_ascii_lowercase().contains("pern") {
            crate::voice::log_event("type_text_refused reason=target_is_pern");
            return Err("Focus the app you want me to type into first.".to_owned());
        }
        crate::voice::log_debug(format!(
            "type_text_start target={target:?} explicit_input={explicit_input} text_bytes={}",
            text.len()
        ));
        if explicit_input {
            let inspected = if matches!(target, "Chromium" | "Chrome") {
                let hint = cdp_target_hint(self.last_site.as_deref());
                if let Some(hint) = hint {
                    ctl::cdp::snapshot(CDP_PORT, Some(&hint), None)
                        .map(|snapshot| (AppUiBackend::Cdp(hint), snapshot))
                        .or_else(|_| self.app_ui_snapshot(target, None, None))
                } else {
                    self.app_ui_snapshot(target, None, None)
                }
            } else {
                self.app_ui_snapshot(target, None, None)
            };
            let inspected_pair = match inspected {
                Ok(pair) => Some(pair),
                Err(error) => {
                    crate::voice::log_event(format!(
                        "type_text_input_inspection_failed target={target:?} error={error}"
                    ));
                    if error.contains("absent from AT-SPI")
                        || error.contains("--force-renderer-accessibility")
                    {
                        crate::voice::log_event(format!(
                            "type_text_atspi_unavailable_fallback target={target:?}"
                        ));
                        None
                    } else {
                        return Err(format!(
                            "I couldn't inspect {target}'s inputs, so I didn't type anything."
                        ));
                    }
                }
            };
            if let Some((backend, snapshot)) = inspected_pair {
                let Some(input) = focused_or_unique_input_ref(&snapshot) else {
                    let inputs = snapshot
                        .elements
                        .iter()
                        .filter(|element| matches!(element.role.as_str(), "inp" | "text"))
                        .map(|element| {
                            format!(
                                "{}:{:?}:focused={}",
                                element.role, element.name, element.focused
                            )
                        })
                        .collect::<Vec<_>>();
                    crate::voice::log_event(format!(
                        "type_text_input_not_found target={target:?} window={:?} candidates={inputs:?}",
                        snapshot.window
                    ));
                    return Err(format!(
                        "I couldn't identify a focused or unique input in {target}, so I didn't type anything."
                    ));
                };
                crate::voice::log_debug(format!(
                    "type_text_input_selected target={target:?} ref={input} backend={}",
                    match &backend {
                        AppUiBackend::Cdp(_) => "cdp",
                        AppUiBackend::Atspi => "atspi",
                    }
                ));
                let mut steps = Vec::new();
                if matches!(&backend, AppUiBackend::Atspi) {
                    steps.push(ActionStep::Focus {
                        r#ref: input.clone(),
                    });
                }
                steps.push(ActionStep::Type {
                    r#ref: input,
                    text: text.to_owned(),
                });
                return self.app_ui_action(target, &backend, steps);
            }
        }
        let steps = vec![
            ActionStep::WinFocus {
                target: compositor_target(target).to_owned(),
            },
            ActionStep::Sleep { ms: 120 },
            ActionStep::TypeText {
                text: text.to_owned(),
            },
        ];
        self.send_key_action(steps)
    }

    fn search_browser(&mut self, target: &str, query: &str) -> Result<(), String> {
        self.search_browser_in_tab(target, query, false)
    }

    fn search_browser_in_tab(
        &mut self,
        target: &str,
        query: &str,
        new_tab: bool,
    ) -> Result<(), String> {
        let window_target = compositor_target(target);
        self.ensure_window(window_target)?;
        let shortcut = if new_tab { "CTRL+T" } else { "CTRL+L" };
        let settle_ms = if new_tab { 220 } else { 120 };
        self.send_key_action(vec![
            ActionStep::WinFocus {
                target: window_target.to_owned(),
            },
            ActionStep::Sleep { ms: 100 },
            ActionStep::Key {
                chord: shortcut.to_owned(),
            },
            ActionStep::Sleep { ms: settle_ms },
            ActionStep::TypeText {
                text: query.to_owned(),
            },
            ActionStep::Key {
                chord: "ENTER".to_owned(),
            },
        ])
    }

    fn scroll_browser(&mut self, target: &str, down: bool, pages: u8) -> Result<(), String> {
        let window_target = compositor_target(target);
        self.ensure_window(window_target)?;
        let mut steps = vec![ActionStep::WinFocus {
            target: window_target.to_owned(),
        }];
        steps.extend((0..pages).map(|_| ActionStep::Key {
            chord: if down { "PAGEDOWN" } else { "PAGEUP" }.to_owned(),
        }));
        self.send_key_action(steps)
    }

    fn select_browser_result(&mut self, target: &str, index: u8) -> Result<(), String> {
        let window_target = compositor_target(target);
        self.ensure_window(window_target)?;
        if !matches!(target, "Chromium" | "Chrome") {
            return Err(format!(
                "I can only pick numbered video results precisely in Chromium, not {target}."
            ));
        }
        let current_site = foreground_context().1.or_else(|| self.last_site.clone());
        crate::voice::log_debug(format!(
            "browser_result_select_start index={index} site={current_site:?} cdp_port={CDP_PORT}"
        ));
        let started = Instant::now();
        loop {
            let hint = cdp_target_hint(current_site.as_deref());
            let last_error = match ctl::cdp::snapshot(CDP_PORT, hint.as_deref(), None) {
                Ok(snapshot) => {
                    let videos = snapshot
                        .elements
                        .iter()
                        .filter(|element| {
                            element.role == "link" && looks_like_video_link(&element.name)
                        })
                        .collect::<Vec<_>>();
                    if videos.len() >= index as usize {
                        let chosen = videos[index as usize - 1];
                        crate::voice::log_debug(format!(
                            "browser_result_selected index={index} ref={} name={:?}",
                            chosen.r#ref, chosen.name
                        ));
                        return ctl::cdp::do_steps(
                            CDP_PORT,
                            hint.as_deref(),
                            &[ActionStep::Click {
                                r#ref: chosen.r#ref.clone(),
                            }],
                        )
                        .map(|_| ())
                        .map_err(|error| {
                            crate::voice::log_event(format!(
                                "browser_result_click_failed index={index} ref={} error={error}",
                                chosen.r#ref
                            ));
                            format!("Pern could not click video {index}: {error}")
                        });
                    }
                    format!(
                        "found {} playable video result(s) for video number {index}",
                        videos.len()
                    )
                }
                Err(error) => {
                    format!("could not inspect the browser over CDP on port {CDP_PORT}: {error}")
                }
            };
            if started.elapsed() >= Duration::from_secs(6) {
                crate::voice::log_event(format!(
                    "browser_result_failed index={index} target={target} hint={hint:?} elapsed_ms={} error={last_error}",
                    started.elapsed().as_millis()
                ));
                let hint = if last_error.contains("cannot connect to CDP") {
                    " Reopen Chromium once from Pern so I can inspect the video results."
                } else {
                    ""
                };
                return Err(format!(
                    "I couldn't pick video {index}: {last_error}.{hint}"
                ));
            }
            thread::sleep(Duration::from_millis(250));
        }
    }

    fn select_browser_video_title(&mut self, target: &str, title: &str) -> Result<(), String> {
        self.ensure_window(target)?;
        let is_chromium = matches!(canonical_app_name(target), "Chromium" | "Chrome");
        if !is_chromium {
            if canonical_app_name(target).eq_ignore_ascii_case("Anarc") {
                let search_url = youtube_search_url(title);
                self.search_browser(target, &search_url)?;
                self.last_site = Some(search_url);
                return Err(format!(
                    "Searched YouTube for {title:?} in Anarc, but Anarc does not expose CDP on port {CDP_PORT} for direct video clicking yet."
                ));
            }
            return Err(format!(
                "I can only open a YouTube video by title in Chromium or Anarc, not {target}."
            ));
        }
        let wanted = normalize_voice_transcript(title)
            .trim_matches(|character: char| {
                character.is_ascii_punctuation() || character.is_whitespace()
            })
            .to_owned();
        if wanted.is_empty() {
            return Err("I didn't hear a video title to open.".to_owned());
        }
        let current_site = foreground_context().1.or_else(|| self.last_site.clone());
        let mut target_hint_site = current_site
            .as_deref()
            .filter(|site| site.to_ascii_lowercase().contains("youtube.com"))
            .map(str::to_owned);
        let mut searched_by_title = false;
        let started = Instant::now();
        let search_url = youtube_search_url(title);
        loop {
            let hint_site = target_hint_site.as_deref().or(Some("youtube.com"));
            let hint = cdp_target_hint(hint_site);
            let exact_snapshot = ctl::cdp::snapshot(CDP_PORT, hint.as_deref(), Some(&wanted));
            let snapshot_result = match exact_snapshot {
                Ok(snapshot)
                    if snapshot
                        .elements
                        .iter()
                        .any(|element| element.role == "link") =>
                {
                    Ok(snapshot)
                }
                Ok(_) => ctl::cdp::snapshot(CDP_PORT, hint.as_deref(), None),
                Err(error) => Err(error),
            };
            let last_error = match snapshot_result {
                Ok(snapshot) => {
                    let candidates = snapshot
                        .elements
                        .iter()
                        .filter(|element| element.role == "link")
                        .filter_map(|element| {
                            video_title_match_score(&wanted, &element.name)
                                .map(|score| (score, element))
                        })
                        .collect::<Vec<_>>();
                    if let Some((score, chosen)) = candidates.iter().max_by(|left, right| {
                        let left_video = looks_like_video_link(&left.1.name);
                        let right_video = looks_like_video_link(&right.1.name);
                        (left.0 + if left_video { 0.08 } else { 0.0 })
                            .total_cmp(&(right.0 + if right_video { 0.08 } else { 0.0 }))
                    }) {
                        crate::voice::log_event(format!(
                            "browser_video_title_match title={title:?} score={score:.3} video_metadata={} candidate_count={} ref={} name={:?} searched_by_title={searched_by_title}",
                            looks_like_video_link(&chosen.name),
                            candidates.len(),
                            chosen.r#ref,
                            chosen.name
                        ));
                        return ctl::cdp::do_steps(
                            CDP_PORT,
                            hint.as_deref(),
                            &[ActionStep::Click {
                                r#ref: chosen.r#ref.clone(),
                            }],
                        )
                        .map(|_| ())
                        .map_err(|error| {
                            crate::voice::log_event(format!(
                                "browser_video_title_click_failed title={title:?} ref={} error={error}",
                                chosen.r#ref
                            ));
                            format!("I couldn't open the YouTube video {title:?}: {error}")
                        });
                    }
                    format!(
                        "no sufficiently close video link for {title:?}; inspected {} links",
                        snapshot
                            .elements
                            .iter()
                            .filter(|element| element.role == "link")
                            .count()
                    )
                }
                Err(error) => {
                    format!("could not inspect YouTube over CDP on port {CDP_PORT}: {error}")
                }
            };
            if !searched_by_title {
                searched_by_title = true;
                crate::voice::log_event(format!(
                    "browser_video_title_fallback_search title={title:?} reason={last_error}"
                ));
                self.search_browser(target, &search_url)?;
                target_hint_site = Some(search_url.clone());
                self.last_site = Some(search_url.clone());
                thread::sleep(Duration::from_millis(600));
                continue;
            }
            if started.elapsed() >= Duration::from_secs(10) {
                crate::voice::log_event(format!(
                    "browser_video_title_failed title={title:?} target={target} hint={hint:?} elapsed_ms={} searched_by_title={searched_by_title} error={last_error}",
                    started.elapsed().as_millis()
                ));
                return Err(format!(
                    "I couldn't find a YouTube result close enough to {title:?}. I left the results open."
                ));
            }
            thread::sleep(Duration::from_millis(400));
        }
    }

    fn ensure_window(&mut self, target: &str) -> Result<(), String> {
        let target = canonical_app_name(target);
        if self.window_is_open(target) {
            return self.send_key_action(vec![ActionStep::WinFocus {
                target: compositor_target(target).to_owned(),
            }]);
        }
        self.launch_app(target)?;
        self.wait_for_window(target)
    }

    fn window_is_open(&mut self, target: &str) -> bool {
        let Ok(socket) = self.ensure_os_bridge() else {
            return false;
        };
        ctl::send_request(&socket, &ctl::Request::WindowList)
            .ok()
            .and_then(|reply| reply.data)
            .and_then(|data| match data {
                ctl::Payload::Windows { windows } => Some(windows),
                _ => None,
            })
            .is_some_and(|windows| {
                windows
                    .iter()
                    .any(|window| window_matches_target(&window.app, &window.title, target))
            })
    }

    fn open_window_context(&mut self) -> Vec<String> {
        let Ok(socket) = self.ensure_os_bridge() else {
            return Vec::new();
        };
        let Ok(reply) = ctl::send_request(&socket, &ctl::Request::WindowList) else {
            return Vec::new();
        };
        let Some(ctl::Payload::Windows { windows }) = reply.data else {
            return Vec::new();
        };
        windows
            .into_iter()
            .filter(|window| {
                !window.app.to_ascii_lowercase().contains("pern")
                    && !window.title.to_ascii_lowercase().contains("pern")
            })
            .take(12)
            .map(|window| format!("{} ({})", window.title, window.app))
            .collect()
    }

    fn app_ui_snapshot(
        &mut self,
        target: &str,
        backend: Option<&AppUiBackend>,
        query: Option<&str>,
    ) -> Result<(AppUiBackend, ctl::Snapshot), String> {
        if let Some(backend) = backend {
            let snapshot = match backend {
                AppUiBackend::Cdp(hint) => ctl::cdp::snapshot(CDP_PORT, Some(hint), query),
                AppUiBackend::Atspi => {
                    self.ensure_window(target)?;
                    let socket = self.ensure_os_bridge()?;
                    let reply = ctl::send_request(
                        &socket,
                        &ctl::Request::See {
                            query: query.map(str::to_owned),
                            target: None,
                        },
                    )
                    .map_err(|error| format!("could not inspect {target}: {error}"))?;
                    match reply.data {
                        Some(ctl::Payload::Snapshot { snapshot }) if reply.ok => Ok(snapshot),
                        _ => Err(reply.error.unwrap_or_else(|| {
                            format!("Anarc OS did not return an accessibility view for {target}.")
                        })),
                    }
                }
            }?;
            return Ok((backend.clone(), snapshot));
        }

        if target.eq_ignore_ascii_case("WhatsApp")
            && let Ok(targets) = ctl::cdp::list_targets(CDP_PORT)
            && targets.iter().any(|page| {
                page.title.to_ascii_lowercase().contains("whatsapp")
                    || page.url.to_ascii_lowercase().contains("whatsapp")
            })
        {
            let backend = AppUiBackend::Cdp("web.whatsapp.com".to_owned());
            match self.app_ui_snapshot(target, Some(&backend), query) {
                Ok(result) => return Ok(result),
                Err(error) => {
                    crate::voice::log_event(format!(
                        "whatsapp_accessibility_retry backend=cdp stage=snapshot error={error}"
                    ));
                    thread::sleep(Duration::from_millis(120));
                    match self.app_ui_snapshot(target, Some(&backend), query) {
                        Ok(result) => return Ok(result),
                        Err(retry_error) => crate::voice::log_event(format!(
                            "whatsapp_accessibility_failed backend=cdp stage=snapshot error={retry_error}"
                        )),
                    }
                }
            }
        }

        let backend = AppUiBackend::Atspi;
        self.app_ui_snapshot(target, Some(&backend), query)
    }

    fn app_ui_action(
        &mut self,
        target: &str,
        backend: &AppUiBackend,
        steps: Vec<ActionStep>,
    ) -> Result<(), String> {
        match backend {
            AppUiBackend::Cdp(hint) => ctl::cdp::do_steps(CDP_PORT, Some(hint), &steps)
                .map(|_| ())
                .map_err(|error| format!("WhatsApp UI action failed: {error}")),
            AppUiBackend::Atspi => {
                self.ensure_window(target)?;
                let socket = self.ensure_os_bridge()?;
                let reply = ctl::send_request(
                    &socket,
                    &ctl::Request::Do {
                        steps,
                        confirmed: true,
                        target: None,
                    },
                )
                .map_err(|error| format!("could not control {target}: {error}"))?;
                if reply.ok {
                    Ok(())
                } else {
                    Err(reply
                        .error
                        .unwrap_or_else(|| format!("Anarc OS could not control {target}.")))
                }
            }
        }
    }

    fn click_visible_element(&mut self, target: &str, label: &str) -> Result<(), String> {
        let started = Instant::now();
        let mut last_window = String::new();
        let mut last_candidates = Vec::new();
        let mut last_error;
        loop {
            let snapshot_result = if matches!(canonical_app_name(target), "Chromium" | "Chrome") {
                if let Some(hint) = cdp_target_hint(self.last_site.as_deref()) {
                    ctl::cdp::snapshot(CDP_PORT, Some(&hint), None)
                        .map(|snapshot| (AppUiBackend::Cdp(hint), snapshot))
                        .or_else(|_| self.app_ui_snapshot(target, None, None))
                } else {
                    self.app_ui_snapshot(target, None, None)
                }
            } else {
                self.app_ui_snapshot(target, None, None)
            };
            match snapshot_result {
                Ok((backend, snapshot)) => {
                    last_window = snapshot.window.clone();
                    last_candidates = snapshot
                        .elements
                        .iter()
                        .filter(|element| matches!(element.role.as_str(), "btn" | "link" | "item"))
                        .filter(|element| !element.name.trim().is_empty())
                        .take(20)
                        .map(|element| element.name.chars().take(70).collect::<String>())
                        .collect();
                    if let Some((reference, candidate)) = matching_ui_element(&snapshot, label) {
                        crate::voice::log_event(format!(
                            "ui_click_selected app={target:?} label={label:?} candidate={candidate:?} ref={reference} backend={}",
                            match &backend {
                                AppUiBackend::Cdp(_) => "cdp",
                                AppUiBackend::Atspi => "atspi",
                            }
                        ));
                        return self.app_ui_action(
                            target,
                            &backend,
                            vec![ActionStep::Click { r#ref: reference }],
                        );
                    }
                    last_error =
                        "no visible clickable element matched the requested label".to_owned();
                }
                Err(error) => last_error = error,
            }
            if started.elapsed() >= Duration::from_secs(5) {
                crate::voice::log_event(format!(
                    "ui_click_failed app={target:?} label={label:?} window={last_window:?} elapsed_ms={} candidates={last_candidates:?} error={last_error}",
                    started.elapsed().as_millis()
                ));
                return Err(format!(
                    "I couldn't find a visible {label} control in {target}. I left the app unchanged."
                ));
            }
            thread::sleep(Duration::from_millis(150));
        }
    }

    fn wait_for_app_snapshot(
        &mut self,
        target: &str,
        backend: Option<&AppUiBackend>,
        timeout: Duration,
    ) -> Result<(AppUiBackend, ctl::Snapshot), String> {
        let started = Instant::now();
        let mut last_error;
        loop {
            match self.app_ui_snapshot(target, backend, None) {
                Ok((resolved_backend, snapshot)) if !snapshot.elements.is_empty() => {
                    crate::voice::log_debug(format!(
                        "app_ui_ready target={target} backend={} elapsed_ms={} elements={}",
                        match &resolved_backend {
                            AppUiBackend::Cdp(_) => "cdp",
                            AppUiBackend::Atspi => "atspi",
                        },
                        started.elapsed().as_millis(),
                        snapshot.elements.len()
                    ));
                    return Ok((resolved_backend, snapshot));
                }
                Ok(_) => last_error = "accessibility tree has no interactive elements".to_owned(),
                Err(error) => last_error = error,
            }
            if started.elapsed() >= timeout {
                crate::voice::log_event(format!(
                    "app_ui_wait_failed target={target} elapsed_ms={} error={last_error}",
                    started.elapsed().as_millis()
                ));
                return Err(format!(
                    "{target} is still loading; I couldn't inspect its controls. {last_error}"
                ));
            }
            thread::sleep(Duration::from_millis(200));
        }
    }

    fn wait_for_app_search_field(
        &mut self,
        target: &str,
        backend: &AppUiBackend,
        timeout: Duration,
    ) -> Result<String, String> {
        let started = Instant::now();
        let mut last_error;
        let mut last_window = String::new();
        let mut last_input_count = 0;
        loop {
            match self.app_ui_snapshot(target, Some(backend), None) {
                Ok((_, snapshot)) => {
                    last_window = snapshot.window.clone();
                    last_input_count = snapshot
                        .elements
                        .iter()
                        .filter(|element| element.role == "inp" && !element.secret)
                        .count();
                    if let Some(reference) = app_search_field_ref(&snapshot, true) {
                        crate::voice::log_debug(format!(
                            "whatsapp_search_field_ready elapsed_ms={} input_count={} ref={reference}",
                            started.elapsed().as_millis(),
                            last_input_count
                        ));
                        return Ok(reference);
                    }
                    last_error = "no named, focused, or unique search input is visible".to_owned();
                }
                Err(error) => last_error = error,
            }
            if started.elapsed() >= timeout {
                crate::voice::log_event(format!(
                    "whatsapp_search_failed stage=wait_for_search_field window={last_window:?} input_count={last_input_count} elapsed_ms={} error={last_error}",
                    started.elapsed().as_millis()
                ));
                return Err(
                    "I couldn't find WhatsApp's search box after waiting for it to load. I left the page untouched."
                        .to_owned(),
                );
            }
            thread::sleep(Duration::from_millis(150));
        }
    }

    fn search_app(&mut self, target: &str, query: &str) -> Result<(), String> {
        match target {
            "WhatsApp" => {}
            _ => return Err(format!("I don’t know how to search inside {target} yet.")),
        }
        let was_open = self.window_is_open(target);
        self.ensure_window(target)?;
        let (backend, snapshot) = self.wait_for_app_snapshot(
            target,
            None,
            if was_open {
                Duration::from_secs(6)
            } else {
                Duration::from_secs(12)
            },
        )?;
        let search_ref = if let Some(reference) = app_search_field_ref(&snapshot, false) {
            reference
        } else {
            self.send_key_action(vec![
                ActionStep::WinFocus {
                    target: compositor_target(target).to_owned(),
                },
                ActionStep::Sleep { ms: 100 },
                ActionStep::Key {
                    chord: "CTRL+K".to_owned(),
                },
            ])?;
            self.wait_for_app_search_field(target, &backend, Duration::from_secs(6))?
        };
        let mut steps = vec![
            ActionStep::Click {
                r#ref: search_ref.clone(),
            },
            ActionStep::Key {
                chord: "CTRL+A".to_owned(),
            },
            ActionStep::Key {
                chord: "BACKSPACE".to_owned(),
            },
        ];
        if matches!(backend, AppUiBackend::Cdp(_)) {
            steps.push(ActionStep::Type {
                r#ref: search_ref,
                text: query.to_owned(),
            });
        } else {
            steps.push(ActionStep::TypeText {
                text: query.to_owned(),
            });
        }
        self.app_ui_action(target, &backend, steps)?;
        thread::sleep(Duration::from_millis(500));
        Ok(())
    }

    fn open_app_search_result(&mut self, target: &str, query: &str) -> Result<(), String> {
        self.ensure_window(target)?;
        let started = Instant::now();
        let mut last_candidates = Vec::new();
        let mut last_window = String::new();
        let query_token = query
            .split_whitespace()
            .filter(|word| word.len() >= 3)
            .max_by_key(|word| word.len());
        let (backend, result, selected) = loop {
            if let Some(token) = query_token
                && let Ok((backend, snapshot)) = self.app_ui_snapshot(target, None, Some(token))
            {
                last_window = snapshot.window.clone();
                last_candidates = snapshot
                    .elements
                    .iter()
                    .filter(|element| matches!(element.role.as_str(), "btn" | "link" | "item"))
                    .filter(|element| !element.name.trim().is_empty())
                    .map(|element| format!("{}:{:?}", element.role, element.name))
                    .collect();
                if let Some(result) = matching_app_contact(&snapshot, query) {
                    let selected = contact_candidate_prefix(&snapshot, &result);
                    break (backend, result, selected);
                }
            }
            match self.app_ui_snapshot(target, None, None) {
                Ok((backend, snapshot)) => {
                    last_window = snapshot.window.clone();
                    last_candidates = snapshot
                        .elements
                        .iter()
                        .filter(|element| matches!(element.role.as_str(), "btn" | "link" | "item"))
                        .filter(|element| !element.name.trim().is_empty())
                        .map(|element| format!("{}:{:?}", element.role, element.name))
                        .collect();
                    if let Some(result) = matching_app_contact(&snapshot, query) {
                        let selected = contact_candidate_prefix(&snapshot, &result);
                        break (backend, result, selected);
                    }
                    let candidate_count = snapshot
                        .elements
                        .iter()
                        .filter(|element| matches!(element.role.as_str(), "btn" | "link" | "item"))
                        .count();
                    crate::voice::log_debug(format!(
                        "whatsapp_contact_not_visible query={query:?} candidate_count={candidate_count}"
                    ));
                }
                Err(error) => {
                    crate::voice::log_event(format!(
                        "whatsapp_contact_lookup_failed query={query:?} error={error}"
                    ));
                    if started.elapsed() >= Duration::from_secs(8) {
                        return Err(format!(
                            "I couldn't inspect WhatsApp's search results for {query}. {error}"
                        ));
                    }
                }
            }
            if started.elapsed() >= Duration::from_secs(8) {
                crate::voice::log_event(format!(
                    "whatsapp_contact_match_failed query={query:?} window={last_window:?} elapsed_ms={} candidates={last_candidates:?}",
                    started.elapsed().as_millis()
                ));
                return Err(format!(
                    "WhatsApp did not show a single clear contact matching {query}. I left the search open and did not send anything."
                ));
            }
            thread::sleep(Duration::from_millis(150));
        };
        crate::voice::log_event(format!(
            "whatsapp_contact_selected query={query:?} candidate_prefix={selected:?} ref={} backend={}",
            result,
            match &backend {
                AppUiBackend::Cdp(_) => "cdp",
                AppUiBackend::Atspi => "atspi",
            }
        ));
        self.app_ui_action(target, &backend, vec![ActionStep::Click { r#ref: result }])
    }

    fn send_app_message(
        &mut self,
        target: &str,
        recipient: &str,
        message: &str,
    ) -> Result<(), String> {
        if target != "WhatsApp" {
            return Err(format!("I don’t know how to message inside {target} yet."));
        }
        crate::voice::log_event(format!(
            "whatsapp_message_start recipient={recipient:?} message_bytes={}",
            message.len()
        ));
        if let Err(error) = self.search_app(target, recipient) {
            crate::voice::log_event(format!(
                "whatsapp_message_failed recipient={recipient:?} stage=search_input error={error}"
            ));
            return Err(error);
        }
        crate::voice::log_event(format!(
            "whatsapp_message_stage recipient={recipient:?} stage=search_dispatched"
        ));
        if let Err(error) = self.open_app_search_result(target, recipient) {
            crate::voice::log_event(format!(
                "whatsapp_message_failed recipient={recipient:?} stage=open_contact error={error}"
            ));
            return Err(error);
        }
        crate::voice::log_event(format!(
            "whatsapp_message_stage recipient={recipient:?} stage=contact_opened"
        ));
        thread::sleep(Duration::from_millis(350));
        let (backend, snapshot) = self.app_ui_snapshot(target, None, None)?;
        let Some(composer) = message_composer_ref(&snapshot) else {
            crate::voice::log_event(format!(
                "whatsapp_message_failed recipient={recipient:?} stage=find_composer window={:?} elements={:?}",
                snapshot.window,
                snapshot
                    .elements
                    .iter()
                    .map(|element| &element.role)
                    .collect::<Vec<_>>()
            ));
            return Err(format!(
                "I opened {recipient}'s WhatsApp chat, but couldn't verify the message box. I did not send the message."
            ));
        };
        crate::voice::log_event(format!(
            "whatsapp_message_composer_found recipient={recipient:?} ref={composer}"
        ));
        let result = self.app_ui_action(
            target,
            &backend,
            whatsapp_send_message_steps(composer, message),
        );
        match result {
            Ok(()) => {
                crate::voice::log_event(format!(
                    "whatsapp_message_action_dispatched recipient={recipient:?}"
                ));
                Ok(())
            }
            Err(error) => {
                crate::voice::log_event(format!(
                    "whatsapp_message_failed recipient={recipient:?} stage=send_action error={error}"
                ));
                Err(error)
            }
        }
    }

    fn launch_app(&mut self, target: &str) -> Result<(), String> {
        let target = canonical_app_name(target);
        let argv = launch_argv(target).ok_or_else(|| format!("I can't open {target} yet."))?;
        let socket = self.ensure_os_bridge()?;
        let reply = ctl::send_request(
            &socket,
            &ctl::Request::WindowLaunch {
                argv,
                confirmed: true,
            },
        )
        .map_err(|error| format!("Pern could not open {target}: {error}"))?;
        if !reply.ok {
            return Err(reply
                .error
                .unwrap_or_else(|| format!("Pern could not open {target}.")));
        }
        self.last_app = Some(target.to_owned());
        Ok(())
    }

    fn wait_for_window(&mut self, target: &str) -> Result<(), String> {
        let socket = self.ensure_os_bridge()?;
        for _ in 0..80 {
            if let Ok(reply) = ctl::send_request(&socket, &ctl::Request::WindowList)
                && let Some(ctl::Payload::Windows { windows }) = reply.data
                && windows
                    .iter()
                    .any(|window| window_matches_target(&window.app, &window.title, target))
            {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(150));
        }
        Err(format!("I couldn't find an open {target} window."))
    }

    fn choose_route(
        &mut self,
        prompt: &str,
        tool_context: &str,
        tools: &[&str],
    ) -> Result<RouteChoice, String> {
        let mut candidates = vec![
            CandidateOption {
                id: "chat".to_owned(),
                description: "Answer or handle a request without a desktop action.".to_owned(),
                parameters_schema: None,
            },
            CandidateOption {
                id: "open_application".to_owned(),
                description: "Open an explicitly requested supported desktop app.".to_owned(),
                parameters_schema: None,
            },
        ];
        for tool in tools.iter().copied() {
            if candidates.iter().any(|candidate| candidate.id == tool) {
                continue;
            }
            candidates.push(CandidateOption {
                id: tool.to_owned(),
                description: format!("Use the available {tool} action in the current app context."),
                parameters_schema: None,
            });
        }
        let available_actions = candidates
            .iter()
            .map(|candidate| candidate.id.clone())
            .collect::<Vec<_>>();
        let input = DecisionInputV1 {
            schema_version: "v1".to_owned(),
            request_id: format!("pern-{}", std::process::id()),
            task_type: TaskType::ToolSelection,
            instructions: format!(
                "Use the available app tools when the request asks for an action in the active app. Choose open_application only for an explicitly requested app launch. Runtime tools and context: {tool_context}. Request: {prompt}"
            ),
            state: json!({
                "available_actions": available_actions,
                "runtime_tools": tool_context,
            }),
            candidates,
            reinforcement_signals: ReinforcementSignals::default(),
            feedback_info: None,
        };
        let output = self.ensure_stella()?.infer(&input).map_err(|error| {
            crate::voice::log_event(format!(
                "stella_infer_failed stage=route prompt={prompt:?} error={error}"
            ));
            "Pern could not decide how to handle that request.".to_owned()
        })?;
        Ok(RouteChoice {
            id: output.choice.selected_id,
            choice_probability: output.choice.probability,
            confidence: output.confidence,
        })
    }

    fn choose_fuzzy_app_target(
        &mut self,
        prompt: &str,
    ) -> Result<Option<(String, Vec<String>)>, String> {
        let candidates = fuzzy_app_candidates(prompt);
        if candidates.is_empty() {
            return Ok(None);
        }
        let input = DecisionInputV1 {
            schema_version: "v1".to_owned(),
            request_id: format!("pern-app-{}", std::process::id()),
            task_type: TaskType::ToolSelection,
            instructions: format!(
                "Choose the app whose spoken name best matches the request. Choose chat if the request does not clearly name one app. Request: {prompt}"
            ),
            state: json!({
                "available_actions": candidates.iter().map(|(label, _, score)| json!({
                    "id": app_choice_id(label),
                    "application": label,
                    "name_match_score": score,
                })).collect::<Vec<_>>()
            }),
            candidates: candidates
                .iter()
                .map(|(label, _, score)| CandidateOption {
                    id: app_choice_id(label),
                    description: format!("Open {label}; spoken-name similarity score {:.2}", score),
                    parameters_schema: None,
                })
                .chain(std::iter::once(CandidateOption {
                    id: "chat".to_owned(),
                    description: "Do not launch an application".to_owned(),
                    parameters_schema: None,
                }))
                .collect(),
            reinforcement_signals: ReinforcementSignals::default(),
            feedback_info: None,
        };
        let output = self.ensure_stella()?.infer(&input).map_err(|error| {
            crate::voice::log_event(format!(
                "stella_infer_failed stage=fuzzy_app prompt={prompt:?} error={error}"
            ));
            "Pern could not verify the app name.".to_owned()
        })?;
        if output.choice.selected_id == "chat"
            || output.choice.probability < STELLA_CHOICE
            || output.confidence < STELLA_CONFIDENCE
        {
            return Ok(None);
        }
        Ok(candidates
            .into_iter()
            .find(|(label, _, _)| app_choice_id(label) == output.choice.selected_id)
            .map(|(label, argv, _)| (label, argv)))
    }

    fn chat(&self, prompt: &str) -> Result<String, String> {
        crate::voice::log_event(format!(
            "chat_start prompt={prompt:?} prompt_bytes={} model_ready={} endpoint={MAIN_MODEL_URL}",
            prompt.len(),
            self.model_ready
        ));
        if prompt.len() > MAX_CHAT_PROMPT_BYTES {
            crate::voice::log_event(format!(
                "chat_failed stage=prompt_too_long bytes={} maximum={MAX_CHAT_PROMPT_BYTES}",
                prompt.len()
            ));
            return Err("That request is too long for Pern's safe context window.".to_owned());
        }
        if !self.model_ready {
            crate::voice::log_event(format!(
                "chat_failed stage=model_not_ready model_path={} model_server_spawned={}",
                self.model_path.display(),
                self.model_server.process.is_some()
            ));
            return Err(
                "Pern is not ready to answer yet. Choose a model file in Settings.".to_owned(),
            );
        }
        let response = self
            .http
            .post(MAIN_MODEL_URL)
            .json(&json!({
                "model": "local",
                "messages": [
                    {"role": "system", "content": "Reply in one short sentence of at most 12 words. Never use paragraphs or repeat/paraphrase the user's request. Make reasonable assumptions and act without follow-up questions."},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.3,
                "max_tokens": 96,
                "stream": false
            }))
            .send()
            .map_err(|error| {
                crate::voice::log_event(format!(
                    "chat_failed stage=request endpoint={MAIN_MODEL_URL} error={error}"
                ));
                "Pern could not reach your selected model.".to_owned()
            })?;
        let status = response.status();
        if !status.is_success() {
            let body = response
                .text()
                .unwrap_or_else(|error| format!("<unreadable: {error}>"));
            let body = body.replace(['\n', '\r'], " ");
            crate::voice::log_event(format!(
                "chat_failed stage=http_status endpoint={MAIN_MODEL_URL} status={status} body={}",
                body.chars().take(500).collect::<String>()
            ));
            return Err("Your selected model returned an error.".to_owned());
        }
        let response = response.json::<Value>().map_err(|error| {
            crate::voice::log_event(format!(
                "chat_failed stage=decode_response endpoint={MAIN_MODEL_URL} error={error}"
            ));
            "Pern could not read the model’s reply.".to_owned()
        })?;
        let reply = response
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .map(compact_chat_response)
            .ok_or_else(|| {
                crate::voice::log_event(format!(
                    "chat_failed stage=missing_reply field=choices.0.message.content response={}",
                    response.to_string().chars().take(500).collect::<String>()
                ));
                "Pern did not get a reply from the selected model.".to_owned()
            })?;
        crate::voice::log_debug(format!("chat_succeeded response={reply}"));
        Ok(reply)
    }
}

fn load_stella_engine() -> Result<InferenceEngine, String> {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let checkpoint = manifest.join("../../stella/checkpoints_base/stella-base-v1.safetensors");
    let started = Instant::now();
    crate::voice::log_event(format!(
        "stella_warmup_start checkpoint={} exists={}",
        checkpoint.display(),
        checkpoint.is_file()
    ));
    let engine = InferenceEngine::load(
        InferenceEngineConfig {
            checkpoint_path: Some(checkpoint.clone()),
            quant_mode: QuantizationMode::Int8,
            ..Default::default()
        },
        Device::Cpu,
    )
    .map_err(|error| {
        crate::voice::log_event(format!(
            "stella_load_failed checkpoint={} error={error}",
            checkpoint.display()
        ));
        "Pern could not start its action router.".to_owned()
    })?;
    crate::voice::log_event(format!(
        "stella_warmup_ready elapsed_ms={}",
        started.elapsed().as_millis()
    ));
    Ok(engine)
}

#[derive(Default)]
struct ModelServer {
    process: Option<Child>,
}

impl ModelServer {
    fn start(model: &Path) -> Result<Self, String> {
        crate::voice::log_event(format!(
            "model_server_start path={} exists={}",
            model.display(),
            model.is_file()
        ));
        validate_model_path(model).map_err(|error| {
            crate::voice::log_event(format!(
                "model_server_start_failed path={} stage=validate_model error={error}",
                model.display()
            ));
            error
        })?;
        let health = Client::builder()
            .timeout(Duration::from_millis(500))
            .build()
            .map_err(|error| {
                let message = format!("could not prepare the health check: {error}");
                crate::voice::log_event(format!(
                    "model_server_start_failed path={} stage=health_client error={error}",
                    model.display()
                ));
                message
            })?;
        if model_is_ready(&health) {
            crate::voice::log_event(format!(
                "model_server_reused endpoint={MODEL_HEALTH_URL} reason=already_ready"
            ));
            return Ok(Self::default());
        }

        let app_dir = app_data_dir();

        let server = find_llama_server(&app_dir).ok_or_else(|| {
            let configured = env::var_os("PERN_LLAMA_SERVER")
                .map(|path| PathBuf::from(path).display().to_string())
                .unwrap_or_else(|| "unset".to_owned());
            let path_dirs = env::var_os("PATH")
                .map(|path| {
                    env::split_paths(&path)
                        .map(|directory| directory.join("llama-server").display().to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_else(|| "unset".to_owned());
            crate::voice::log_event(format!(
                "model_server_start_failed path={} stage=find_llama_server app_dir={} PERN_LLAMA_SERVER={configured} PATH_candidates=[{path_dirs}]",
                model.display(),
                app_dir.display()
            ));
            "llama-server is not installed".to_owned()
        })?;
        let mut command = Command::new(&server);
        command
            .arg("--model")
            .arg(model)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg("4891")
            .arg("--ctx-size")
            .arg("4096")
            .arg("--threads")
            .arg("4");
        if model.file_name().and_then(|name| name.to_str()) == Some(DEFAULT_MODEL_FILENAME) {
            command
                .arg("--override-kv")
                .arg("tokenizer.ggml.pre=str:qwen2");
        }
        crate::voice::log_event(format!(
            "model_server_spawn server={} model={}",
            server.display(),
            model.display()
        ));
        let mut process = command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|error| {
                crate::voice::log_event(format!(
                    "model_server_start_failed path={} stage=spawn server={} error={error}",
                    model.display(),
                    server.display()
                ));
                format!("could not start {}: {error}", server.display())
            })?;

        for attempt in 0..60 {
            if let Some(status) = process.try_wait().map_err(|error| {
                let message = format!("could not check llama-server: {error}");
                crate::voice::log_event(format!(
                    "model_server_start_failed path={} stage=process_check error={error}",
                    model.display()
                ));
                message
            })? {
                crate::voice::log_event(format!(
                    "model_server_start_failed path={} stage=process_exit exit_status={status}",
                    model.display()
                ));
                return Err(format!(
                    "llama-server stopped while loading the model (exit status: {status})"
                ));
            }
            if model_is_ready(&health) {
                crate::voice::log_event(format!(
                    "model_server_ready path={} attempts={}",
                    model.display(),
                    attempt + 1
                ));
                return Ok(Self {
                    process: Some(process),
                });
            }
            thread::sleep(Duration::from_millis(500));
        }

        crate::voice::log_event(format!(
            "model_server_start_failed path={} stage=health_timeout endpoint={MODEL_HEALTH_URL} attempts=60",
            model.display()
        ));
        let _ = process.kill();
        let _ = process.wait();
        Err("llama-server did not become ready on port 4891".to_owned())
    }
}

impl Drop for ModelServer {
    fn drop(&mut self) {
        self.stop();
    }
}

impl ModelServer {
    fn stop(&mut self) {
        if let Some(mut process) = self.process.take() {
            let _ = process.kill();
            let _ = process.wait();
        }
    }
}

fn app_data_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("pern")
}

pub fn selected_model_path() -> PathBuf {
    let settings_path = app_data_dir().join("model.json");
    if let Ok(settings) = fs::read(&settings_path)
        && let Ok(value) = serde_json::from_slice::<Value>(&settings)
        && let Some(path) = value.get("path").and_then(Value::as_str)
    {
        return PathBuf::from(path);
    }
    app_data_dir().join("models").join(DEFAULT_MODEL_FILENAME)
}

fn save_selected_model_path(path: &Path) -> Result<(), String> {
    let directory = app_data_dir();
    fs::create_dir_all(&directory).map_err(|error| {
        crate::voice::log_event(format!(
            "model_settings_save_failed path={} stage=create_dir directory={} error={error}",
            path.display(),
            directory.display()
        ));
        "Could not save the model choice.".to_owned()
    })?;
    let settings_path = directory.join("model.json");
    let temporary_path = directory.join("model.json.tmp");
    fs::write(&temporary_path, json!({ "path": path }).to_string()).map_err(|error| {
        crate::voice::log_event(format!(
            "model_settings_save_failed path={} stage=write temporary={} error={error}",
            path.display(),
            temporary_path.display()
        ));
        "Could not save the model choice.".to_owned()
    })?;
    fs::rename(&temporary_path, &settings_path).map_err(|error| {
        crate::voice::log_event(format!(
            "model_settings_save_failed path={} stage=rename temporary={} target={} error={error}",
            path.display(),
            temporary_path.display(),
            settings_path.display()
        ));
        "Could not save the model choice.".to_owned()
    })
}

fn validate_model_path(path: &Path) -> Result<(), String> {
    let is_gguf = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"));
    if !is_gguf || !path.is_file() {
        crate::voice::log_event(format!(
            "model_validation_failed path={} is_gguf={is_gguf} is_file={}",
            path.display(),
            path.is_file()
        ));
        return Err("Choose an existing GGUF model file.".to_owned());
    }
    Ok(())
}

fn model_is_ready(client: &Client) -> bool {
    client
        .get(MODEL_HEALTH_URL)
        .send()
        .is_ok_and(|response| response.status().is_success())
}

fn find_llama_server(app_dir: &Path) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(configured) = env::var_os("PERN_LLAMA_SERVER") {
        candidates.push(PathBuf::from(configured));
    }
    candidates.push(app_dir.join("llama.cpp-build/bin/llama-server"));
    candidates.push(app_dir.join("bin/llama-server"));
    if let Some(path) = env::var_os("PATH") {
        candidates.extend(env::split_paths(&path).map(|directory| directory.join("llama-server")));
    }
    candidates.into_iter().find(|candidate| candidate.is_file())
}

struct RouteChoice {
    id: String,
    choice_probability: f32,
    confidence: f32,
}

#[derive(Debug, PartialEq, Eq)]
enum BrowserAction {
    Search(String),
    Visit(String),
    Scroll { down: bool, pages: u8 },
    SelectResult(u8),
    SelectVideoTitle(String),
}

struct BrowserActionPlan {
    target: String,
    launch_browser: bool,
    actions: Vec<BrowserAction>,
}

enum CactusProposal {
    OpenApplication(String),
    OpenUrl(String),
    BrowserSearch(String),
    BrowserScroll {
        down: bool,
        pages: u8,
    },
    BrowserSelectResult(u8),
    UiClickElement(String),
    AppSearch {
        application: String,
        query: String,
    },
    AppMessage {
        application: String,
        recipient: String,
        message: String,
    },
}

struct CactusRouter {
    _process: Child,
    input: BufWriter<ChildStdin>,
    output: BufReader<ChildStdout>,
}

impl CactusRouter {
    fn start(manifest: &Path) -> Result<Self, String> {
        let python = manifest.join(".venv/bin/python");
        let script = manifest.join("src/cactus_router.py");
        let weights = manifest.join("models/needle3-2l.cact");
        if !python.is_file() || !weights.is_file() {
            crate::voice::log_event(format!(
                "cactus_router_start_failed stage=missing_files python={} python_exists={} weights={} weights_exists={} script={} script_exists={}",
                python.display(),
                python.is_file(),
                weights.display(),
                weights.is_file(),
                script.display(),
                script.is_file()
            ));
            return Err(format!(
                "not installed (python={} exists={}, weights={} exists={})",
                python.display(),
                python.is_file(),
                weights.display(),
                weights.is_file()
            ));
        }
        let mut process = Command::new(&python)
            .arg(&script)
            .env("PERN_NEEDLE_WEIGHTS", &weights)
            .env("CACTUS_TELEMETRY", "0")
            .env("DO_NOT_TRACK", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|error| {
                crate::voice::log_event(format!(
                    "cactus_router_start_failed stage=spawn python={} script={} error={error}",
                    python.display(),
                    script.display()
                ));
                format!("could not start: {error}")
            })?;
        let input = process.stdin.take().ok_or_else(|| {
            crate::voice::log_event("cactus_router_start_failed stage=stdin_missing");
            "could not open its input".to_owned()
        })?;
        let output = process.stdout.take().ok_or_else(|| {
            crate::voice::log_event("cactus_router_start_failed stage=stdout_missing");
            "could not open its output".to_owned()
        })?;
        let mut output = BufReader::new(output);
        let mut ready = String::new();
        output.read_line(&mut ready).map_err(|error| {
            crate::voice::log_event(format!(
                "cactus_router_start_failed stage=read_ready error={error}"
            ));
            format!("could not read the startup response: {error}")
        })?;
        let ready: Value = serde_json::from_str(&ready).map_err(|error| {
            crate::voice::log_event(format!(
                "cactus_router_start_failed stage=parse_ready response={ready:?} error={error}"
            ));
            format!("could not start: {error}")
        })?;
        if ready.get("ready").and_then(Value::as_bool) != Some(true) {
            crate::voice::log_event(format!(
                "cactus_router_start_failed stage=not_ready response={ready}"
            ));
            return Err("did not report that it is ready".to_owned());
        }
        Ok(Self {
            _process: process,
            input: BufWriter::new(input),
            output,
        })
    }

    fn propose(&mut self, prompt: &str, context: &str) -> Result<Vec<CactusProposal>, String> {
        serde_json::to_writer(
            &mut self.input,
            &json!({ "query": prompt, "context": context }),
        )
        .map_err(|error| {
            crate::voice::log_event(format!(
                "cactus_propose_failed stage=serialize error={error}"
            ));
            "Pern could not prepare the app action.".to_owned()
        })?;
        self.input
            .write_all(b"\n")
            .and_then(|_| self.input.flush())
            .map_err(|error| {
                crate::voice::log_event(format!("cactus_propose_failed stage=send error={error}"));
                "Pern could not send the app action.".to_owned()
            })?;
        let mut line = String::new();
        let read = self.output.read_line(&mut line).map_err(|error| {
            crate::voice::log_event(format!(
                "cactus_propose_failed stage=read_response error={error}"
            ));
            "Pern could not read the app action.".to_owned()
        })?;
        if read == 0 {
            crate::voice::log_event(
                "cactus_propose_failed stage=read_response error=router closed stdout",
            );
            return Err("Pern could not read the app action.".to_owned());
        }
        let response: Value = serde_json::from_str(&line).map_err(|error| {
            crate::voice::log_event(format!(
                "cactus_propose_failed stage=parse_response response={line:?} error={error}"
            ));
            "Pern could not read the app action.".to_owned()
        })?;
        parse_cactus_proposals(&response)
    }
}

fn parse_cactus_proposals(response: &Value) -> Result<Vec<CactusProposal>, String> {
    if let Some(error) = response.get("error") {
        crate::voice::log_event(format!(
            "cactus_parse_failed stage=response_error response={response}"
        ));
        return Err(format!("Pern could not prepare that action: {error}"));
    }
    let calls = response
        .get("function_calls")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            crate::voice::log_event(format!(
                "cactus_parse_failed stage=missing_function_calls response={response}"
            ));
            "Pern could not prepare that action.".to_owned()
        })?;
    let mut proposals = Vec::new();
    for call in calls {
        let name = call.get("name").and_then(Value::as_str).unwrap_or_default();
        let args = match call.get("arguments") {
            Some(Value::String(value)) => {
                serde_json::from_str::<Value>(value).map_err(|error| {
                    crate::voice::log_event(format!(
                        "cactus_parse_failed stage=parse_arguments call={call} error={error}"
                    ));
                    "Pern could not prepare that action.".to_owned()
                })?
            }
            Some(value) => value.clone(),
            None => Value::Null,
        };
        match name {
            "open_application" => {
                if let Some(application) = args.get("application").and_then(Value::as_str) {
                    proposals.push(CactusProposal::OpenApplication(application.to_owned()));
                }
            }
            "open_url" => {
                if let Some(url) = args.get("url").and_then(Value::as_str)
                    && safe_url(url)
                {
                    proposals.push(CactusProposal::OpenUrl(url.to_owned()));
                }
            }
            "search_browser" => {
                if let Some(query) = args.get("query").and_then(Value::as_str)
                    && !query.trim().is_empty()
                {
                    proposals.push(CactusProposal::BrowserSearch(query.to_owned()));
                }
            }
            "scroll_browser" => {
                let direction = args
                    .get("direction")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                if direction == "down" || direction == "up" {
                    proposals.push(CactusProposal::BrowserScroll {
                        down: direction == "down",
                        pages: args
                            .get("pages")
                            .and_then(Value::as_u64)
                            .unwrap_or(1)
                            .clamp(1, 8) as u8,
                    });
                }
            }
            "select_browser_result" => {
                if let Some(index) = args.get("index").and_then(Value::as_u64)
                    && (1..=10).contains(&index)
                {
                    proposals.push(CactusProposal::BrowserSelectResult(index as u8));
                }
            }
            "click_visible_element" => {
                if let Some(label) = args.get("label").and_then(Value::as_str)
                    && !label.trim().is_empty()
                    && label.len() <= 200
                {
                    proposals.push(CactusProposal::UiClickElement(label.to_owned()));
                }
            }
            "search_in_app" => {
                if let (Some(application), Some(query)) = (
                    args.get("application").and_then(Value::as_str),
                    args.get("query").and_then(Value::as_str),
                ) && !query.trim().is_empty()
                {
                    proposals.push(CactusProposal::AppSearch {
                        application: application.to_owned(),
                        query: query.to_owned(),
                    });
                }
            }
            "send_message_in_app" => {
                if let (Some(application), Some(recipient), Some(message)) = (
                    args.get("application").and_then(Value::as_str),
                    args.get("recipient").and_then(Value::as_str),
                    args.get("message").and_then(Value::as_str),
                ) && !recipient.trim().is_empty()
                    && !message.trim().is_empty()
                {
                    proposals.push(CactusProposal::AppMessage {
                        application: application.to_owned(),
                        recipient: recipient.to_owned(),
                        message: message.to_owned(),
                    });
                }
            }
            _ => {}
        }
    }
    Ok(proposals)
}

impl Drop for CactusRouter {
    fn drop(&mut self) {
        let _ = self._process.kill();
        let _ = self._process.wait();
    }
}

struct OsBridge {
    socket: PathBuf,
}

#[derive(Clone)]
enum AppUiBackend {
    Cdp(String),
    Atspi,
}

impl OsBridge {
    fn start() -> Result<Self, String> {
        let runtime = env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .ok_or_else(|| "XDG_RUNTIME_DIR is not set".to_owned())?;
        let directory = runtime.join("pern");
        fs::create_dir_all(&directory).map_err(|error| error.to_string())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&directory, fs::Permissions::from_mode(0o700))
                .map_err(|error| error.to_string())?;
        }
        let socket = directory.join(format!("ctld-{}.sock", std::process::id()));
        match ctl::send_request(&socket, &ctl::Request::Ping) {
            Ok(reply) if reply.ok => return Ok(Self { socket }),
            Err(error) if error.kind() == std::io::ErrorKind::ConnectionRefused => {
                if let Ok(metadata) = fs::symlink_metadata(&socket) {
                    use std::os::unix::fs::FileTypeExt;
                    if metadata.file_type().is_socket() {
                        fs::remove_file(&socket).map_err(|error| {
                            format!("could not clear Pern's stale OS socket: {error}")
                        })?;
                    }
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(format!("could not check the OS bridge: {error}")),
            Ok(_) => return Err("Anarc OS rejected the local ping".to_owned()),
        }

        let daemon_socket = socket.clone();
        let (error_sender, error_receiver) = std::sync::mpsc::channel();
        thread::Builder::new()
            .name("pern-anarc-os".to_owned())
            .spawn(move || {
                if let Err(error) = ctl::serve(&daemon_socket, false, true, None) {
                    let _ = error_sender.send(error.to_string());
                }
            })
            .map_err(|error| format!("could not start the OS bridge: {error}"))?;
        for _ in 0..40 {
            if ctl::send_request(&socket, &ctl::Request::Ping).is_ok_and(|reply| reply.ok) {
                return Ok(Self { socket });
            }
            match error_receiver.try_recv() {
                Ok(error) => {
                    return Err(format!(
                        "Anarc OS could not start its local bridge: {error}"
                    ));
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    return Err("Anarc OS bridge stopped during startup".to_owned());
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
            thread::sleep(Duration::from_millis(25));
        }
        Err("Anarc OS did not open its local socket".to_owned())
    }
}

fn app_argv(label: &str) -> Option<Vec<String>> {
    let normalized = label
        .to_lowercase()
        .chars()
        .filter(|character| character.is_ascii_alphanumeric() || character.is_whitespace())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let executable = if normalized.contains("firefox") {
        "firefox"
    } else if normalized.contains("chrom") || normalized.contains("browser") {
        "chromium"
    } else if normalized.contains("visual studio code")
        || normalized == "vs code"
        || normalized == "vscode"
        || normalized == "code"
    {
        "code"
    } else if normalized.contains("files")
        || normalized.contains("file manager")
        || normalized == "nautilus"
    {
        "nautilus"
    } else if normalized.contains("terminal") {
        "foot"
    } else if normalized == "discord" {
        "discord"
    } else if ["whatsapp", "whats app", "whats up", "what is app"].contains(&normalized.as_str()) {
        return Some(vec!["gtk-launch".to_owned(), "Whatsapp".to_owned()]);
    } else if normalized == "steam" {
        return Some(vec!["gtk-launch".to_owned(), "steam".to_owned()]);
    } else if normalized == "bitwarden" {
        return Some(vec!["gtk-launch".to_owned(), "bitwarden".to_owned()]);
    } else if normalized == "zed" {
        return Some(vec!["gtk-launch".to_owned(), "dev.zed.Zed".to_owned()]);
    } else if normalized == "ghostty" {
        return Some(vec![
            "gtk-launch".to_owned(),
            "com.mitchellh.ghostty".to_owned(),
        ]);
    } else if normalized == "anarc" {
        "anarc"
    } else if let Some(app) = resolve_installed_app(&normalized) {
        return Some(vec!["gtk-launch".to_owned(), app.id.clone()]);
    } else {
        return None;
    };
    Some(vec![executable.to_owned()])
}

#[derive(Clone, Debug)]
struct InstalledApp {
    id: String,
    name: String,
    wm_class: Option<String>,
    aliases: Vec<String>,
}

fn normalize_app_key(text: &str) -> String {
    text.to_lowercase()
        .chars()
        .filter(|character| character.is_ascii_alphanumeric() || character.is_whitespace())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn strip_parentheticals(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut depth = 0usize;
    for ch in text.chars() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(ch),
            _ => {}
        }
    }
    out
}

fn installed_desktop_apps() -> &'static [InstalledApp] {
    static APPS: OnceLock<Vec<InstalledApp>> = OnceLock::new();
    APPS.get_or_init(|| {
        let mut dirs_to_scan = Vec::new();
        if let Some(home) = env::var_os("HOME") {
            dirs_to_scan.push(PathBuf::from(home).join(".local/share/applications"));
        }
        dirs_to_scan.push(PathBuf::from("/usr/share/applications"));
        dirs_to_scan.push(PathBuf::from("/usr/local/share/applications"));

        let mut apps: Vec<InstalledApp> = Vec::new();
        let mut seen_ids = std::collections::HashSet::new();
        for dir in dirs_to_scan {
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            let mut paths = entries
                .filter_map(Result::ok)
                .map(|entry| entry.path())
                .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("desktop"))
                .collect::<Vec<_>>();
            paths.sort();
            for path in paths {
                let Some(id) = path.file_stem().and_then(|stem| stem.to_str()) else {
                    continue;
                };
                if !seen_ids.insert(id.to_owned()) {
                    continue;
                }
                let Ok(content) = fs::read_to_string(&path) else {
                    continue;
                };
                let mut in_desktop_entry = false;
                let mut entry_type = String::new();
                let mut name = String::new();
                let mut wm_class = None;
                let mut no_display = false;
                let mut hidden = false;
                let mut has_exec = false;
                for line in content.lines() {
                    let trimmed = line.trim();
                    if trimmed.starts_with('[') && trimmed.ends_with(']') {
                        in_desktop_entry = trimmed == "[Desktop Entry]";
                        continue;
                    }
                    if !in_desktop_entry || trimmed.starts_with('#') {
                        continue;
                    }
                    let Some((key, value)) = trimmed.split_once('=') else {
                        continue;
                    };
                    let value = value.trim();
                    match key.trim() {
                        "Type" => entry_type = value.to_owned(),
                        "Name" => {
                            if name.is_empty() {
                                name = value.to_owned();
                            }
                        }
                        "StartupWMClass" if !value.is_empty() => wm_class = Some(value.to_owned()),
                        "NoDisplay" => no_display = value.eq_ignore_ascii_case("true"),
                        "Hidden" => hidden = value.eq_ignore_ascii_case("true"),
                        "Exec" => has_exec = !value.is_empty(),
                        _ => {}
                    }
                }
                if entry_type != "Application"
                    || no_display
                    || hidden
                    || !has_exec
                    || name.is_empty()
                {
                    continue;
                }
                let clean_name = strip_parentheticals(&name).trim().to_owned();
                let display_name = if clean_name.is_empty() {
                    name.clone()
                } else {
                    clean_name
                };
                let mut aliases = Vec::new();
                let mut push_alias = |raw: &str| {
                    let norm = normalize_app_key(raw);
                    if norm.len() >= 2
                        && !matches!(
                            norm.as_str(),
                            "open" | "app" | "application" | "the" | "url" | "handler"
                        )
                        && !aliases.contains(&norm)
                    {
                        aliases.push(norm);
                    }
                };
                push_alias(&display_name);
                push_alias(&name);
                // Add short prefix for names like "T3 Code" -> "t3"
                if let Some(first_word) = normalize_app_key(&display_name).split_whitespace().next()
                    && (first_word.len() >= 3
                        || (first_word.len() == 2
                            && first_word.chars().any(|ch| ch.is_ascii_digit())))
                    && display_name
                        .split_whitespace()
                        .nth(1)
                        .is_some_and(|second| {
                            matches!(
                                second.to_ascii_lowercase().as_str(),
                                "code" | "app" | "browser" | "player" | "launcher" | "editor"
                            )
                        })
                {
                    push_alias(first_word);
                }
                if let Some(class) = &wm_class {
                    push_alias(class);
                    if let Some(last) = class.rsplit('.').next() {
                        push_alias(last);
                    }
                }
                if !id.contains("appimagekit_") {
                    push_alias(id);
                }
                apps.push(InstalledApp {
                    id: id.to_owned(),
                    name: display_name,
                    wm_class,
                    aliases,
                });
            }
        }
        apps
    })
}

fn resolve_installed_app(query: &str) -> Option<&'static InstalledApp> {
    let key = normalize_app_key(query);
    if key.is_empty() {
        return None;
    }
    let compact = key.replace(' ', "");
    installed_desktop_apps().iter().find(|app| {
        app.aliases
            .iter()
            .any(|alias| alias == &key || alias.replace(' ', "") == compact)
    })
}

fn window_matches_target(window_app: &str, window_title: &str, target: &str) -> bool {
    let canonical = canonical_app_name(target);
    let target_lower = canonical.to_ascii_lowercase();
    let app_lower = window_app.to_ascii_lowercase();
    let title_lower = window_title.to_ascii_lowercase();
    if app_lower.contains(&target_lower) || title_lower.contains(&target_lower) {
        return true;
    }
    if let Some(installed) = resolve_installed_app(canonical) {
        if let Some(wm_class) = &installed.wm_class {
            let class_lower = wm_class.to_ascii_lowercase();
            if app_lower.contains(&class_lower) || title_lower.contains(&class_lower) {
                return true;
            }
        }
        let name_lower = installed.name.to_ascii_lowercase();
        if app_lower.contains(&name_lower) || title_lower.contains(&name_lower) {
            return true;
        }
        let id_lower = installed.id.to_ascii_lowercase();
        if app_lower.contains(&id_lower) {
            return true;
        }
    }
    false
}

fn matching_hyprland_windows(target: &str) -> Vec<(String, Option<u32>)> {
    let Ok(output) = Command::new("hyprctl").args(["clients", "-j"]).output() else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    let Ok(Value::Array(clients)) = serde_json::from_slice::<Value>(&output.stdout) else {
        return Vec::new();
    };
    clients
        .into_iter()
        .filter_map(|client| {
            let address = client.get("address").and_then(Value::as_str)?;
            let pid = client
                .get("pid")
                .and_then(Value::as_u64)
                .and_then(|value| u32::try_from(value).ok());
            let class = client
                .get("class")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let initial_class = client
                .get("initialClass")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let title = client
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if class.to_ascii_lowercase().contains("pern")
                || title.to_ascii_lowercase().contains("pern")
            {
                return None;
            }
            let matched = window_matches_target(class, title, target)
                || window_matches_target(initial_class, title, target);
            matched.then(|| (address.to_owned(), pid))
        })
        .collect()
}

fn proposal_matches_prompt(prompt: &str, label: &str) -> bool {
    let normalized = normalize_app_key(prompt);
    let label_key = normalize_app_key(label);
    if label_key.is_empty() {
        return false;
    }
    let label_compact = label_key.replace(' ', "");
    if normalized.contains(&label_key) || normalized.replace(' ', "").contains(&label_compact) {
        return true;
    }
    let words = normalized.split_whitespace().collect::<Vec<_>>();
    let mut best = 0.0f32;
    for word in &words {
        best = best.max(similarity(word, &label_compact));
    }
    for pair in words.windows(2) {
        let joined = format!("{}{}", pair[0], pair[1]);
        best = best.max(similarity(&joined, &label_compact));
    }
    best >= 0.72
}

fn launch_argv(label: &str) -> Option<Vec<String>> {
    let normalized = label
        .to_lowercase()
        .chars()
        .filter(|character| character.is_ascii_alphanumeric() || character.is_whitespace())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if ["whatsapp", "whats app", "whats up", "what is app"].contains(&normalized.as_str()) {
        return Some(vec![
            "chromium".to_owned(),
            format!("--remote-debugging-port={CDP_PORT}"),
            "--app=https://web.whatsapp.com/".to_owned(),
        ]);
    }
    let argv = app_argv(label)?;
    if argv == ["chromium"] {
        return Some(vec![
            "chromium".to_owned(),
            format!("--remote-debugging-port={CDP_PORT}"),
        ]);
    }
    if argv == ["discord"] {
        return Some(vec![
            "discord".to_owned(),
            "--force-renderer-accessibility".to_owned(),
        ]);
    }
    Some(argv)
}

fn site_hint(url: &str) -> Option<String> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return None;
    }
    let without_scheme = trimmed.split_once("://").map_or(trimmed, |(_, rest)| rest);
    let host = without_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default()
        .split(':')
        .next()
        .unwrap_or_default()
        .trim_start_matches("www.")
        .to_ascii_lowercase();
    (!host.is_empty() && host.contains('.')).then_some(host)
}

fn cdp_target_hint(current_site: Option<&str>) -> Option<String> {
    let preferred = current_site.and_then(site_hint);
    let Ok(targets) = ctl::cdp::list_targets(CDP_PORT) else {
        return preferred;
    };
    let matches = |needle: &str| {
        let needle = needle.to_ascii_lowercase();
        targets.iter().any(|target| {
            target.title.to_ascii_lowercase().contains(&needle)
                || target.url.to_ascii_lowercase().contains(&needle)
        })
    };
    if let Some(preferred) = &preferred
        && matches(preferred)
    {
        return Some(preferred.clone());
    }
    targets
        .iter()
        .find(|target| {
            let title = target.title.to_ascii_lowercase();
            let url = target.url.to_ascii_lowercase();
            url.contains("youtube.com") || title.contains("youtube")
        })
        .map(|target| target.id.clone())
        .or(preferred)
}

fn looks_like_video_link(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let tokens = lower
        .split(|character: char| !character.is_ascii_alphanumeric() && character != ':')
        .filter(|token| !token.is_empty())
        .collect::<Vec<_>>();
    let has_duration_unit = tokens.windows(2).any(|pair| {
        let numeric = pair[0]
            .chars()
            .all(|character| character.is_ascii_digit() || character == ':')
            && pair[0].chars().any(|character| character.is_ascii_digit());
        numeric
            && matches!(
                pair[1],
                "second" | "seconds" | "minute" | "minutes" | "hour" | "hours"
            )
    });
    if has_duration_unit {
        return true;
    }
    tokens.iter().any(|token| {
        let parts = token.split(':').collect::<Vec<_>>();
        if !matches!(parts.len(), 2 | 3) {
            return false;
        }
        parts.iter().all(|part| {
            !part.is_empty()
                && part.len() <= 2
                && part.chars().all(|character| character.is_ascii_digit())
        })
    })
}

fn video_title_match_score(query: &str, link_name: &str) -> Option<f32> {
    let query = normalize_voice_transcript(query)
        .trim_matches(|character: char| {
            character.is_ascii_punctuation() || character.is_whitespace()
        })
        .to_owned();
    let name = normalize_voice_transcript(link_name)
        .trim_matches(|character: char| {
            character.is_ascii_punctuation() || character.is_whitespace()
        })
        .to_owned();
    if query.is_empty() || name.is_empty() {
        return None;
    }
    let lower_name = name.to_ascii_lowercase();
    if [
        "search for ",
        "search youtube for ",
        "search results for ",
        "go to channel ",
        "watch later",
        "add to queue",
        "share",
        "more actions",
    ]
    .iter()
    .any(|prefix| lower_name.starts_with(prefix) || lower_name == *prefix)
    {
        return None;
    }
    if name.contains(&query) {
        return Some(1.0);
    }
    let title_stop_words = ["a", "an", "and", "the", "of", "in", "on", "to", "for"];
    let tokens = |text: &str| {
        text.split(|character: char| !character.is_ascii_alphanumeric())
            .filter(|token| token.len() > 1 && !title_stop_words.contains(token))
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };
    let query_tokens = tokens(&query);
    let name_tokens = tokens(&name);
    if query_tokens.is_empty() || name_tokens.is_empty() {
        return None;
    }
    if query_tokens.len() == 1 {
        return (name_tokens.len() == 1 && query_tokens[0] == name_tokens[0]).then_some(1.0);
    }
    let matched = query_tokens
        .iter()
        .map(|wanted| {
            name_tokens
                .iter()
                .map(|candidate| {
                    if wanted == candidate {
                        1.0
                    } else if wanted.len() >= 5 && candidate.len() >= 5 {
                        similarity(wanted, candidate)
                    } else {
                        0.0
                    }
                })
                .fold(0.0f32, f32::max)
        })
        .collect::<Vec<_>>();
    let score = matched.iter().sum::<f32>() / matched.len() as f32;
    let covered = matched.iter().filter(|score| **score >= 0.72).count();
    let coverage = covered as f32 / matched.len() as f32;
    (coverage >= 0.72 && score >= 0.76).then_some(score)
}

fn app_choice_id(label: &str) -> String {
    format!(
        "open_{}",
        label
            .to_lowercase()
            .chars()
            .filter(|character| character.is_ascii_alphanumeric())
            .collect::<String>()
    )
}

fn fuzzy_app_candidates(prompt: &str) -> Vec<(String, Vec<String>, f32)> {
    const APP_NAMES: &[&str] = &[
        "Discord",
        "WhatsApp",
        "Firefox",
        "Chromium",
        "Chrome",
        "VS Code",
        "Files",
        "Terminal",
        "Anarc",
        "Steam",
        "Bitwarden",
        "Zed",
        "Ghostty",
    ];
    const FILLER: &[&str] = &[
        "open",
        "launch",
        "start",
        "run",
        "the",
        "app",
        "application",
        "please",
        "can",
        "you",
        "could",
        "would",
        "will",
        "i",
        "me",
        "my",
        "for",
        "now",
        "quick",
        "quickly",
        "really",
        "just",
        "up",
        "to",
        "right",
        "away",
    ];
    let lowered = prompt.to_lowercase();
    let words = lowered
        .split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty() && !FILLER.contains(word))
        .collect::<Vec<_>>();
    let mut search_terms = words
        .iter()
        .map(|word| (*word).to_owned())
        .collect::<Vec<_>>();
    for pair in words.windows(2) {
        search_terms.push(format!("{}{}", pair[0], pair[1]));
    }
    let mut all_names = APP_NAMES
        .iter()
        .map(|name| (*name).to_owned())
        .collect::<Vec<_>>();
    for app in installed_desktop_apps() {
        if !all_names
            .iter()
            .any(|existing| normalize_app_key(existing) == normalize_app_key(&app.name))
        {
            all_names.push(app.name.clone());
        }
    }
    let mut matches = all_names
        .into_iter()
        .filter_map(|label| {
            let argv = app_argv(&label)?;
            let target = label
                .to_lowercase()
                .chars()
                .filter(char::is_ascii_alphanumeric)
                .collect::<String>();
            let score = search_terms
                .iter()
                .map(|word| similarity(word, &target))
                .fold(0.0f32, f32::max);
            let alias_score = resolve_installed_app(&label).map_or(0.0f32, |app| {
                app.aliases
                    .iter()
                    .flat_map(|alias| {
                        let compact = alias.replace(' ', "");
                        search_terms
                            .iter()
                            .map(move |term| similarity(term, &compact))
                    })
                    .fold(0.0f32, f32::max)
            });
            let best = score.max(alias_score);
            (best >= 0.72).then(|| (label, argv, best))
        })
        .collect::<Vec<_>>();
    matches.sort_by(|left, right| right.2.total_cmp(&left.2));
    matches.truncate(3);
    matches
}

fn similarity(left: &str, right: &str) -> f32 {
    let left = left.as_bytes();
    let right = right.as_bytes();
    let mut previous = (0..=right.len()).collect::<Vec<_>>();
    for (left_index, left_byte) in left.iter().enumerate() {
        let mut current = Vec::with_capacity(right.len() + 1);
        current.push(left_index + 1);
        for (right_index, right_byte) in right.iter().enumerate() {
            current.push(
                (previous[right_index + 1] + 1)
                    .min(current[right_index] + 1)
                    .min(previous[right_index] + usize::from(left_byte != right_byte)),
            );
        }
        previous = current;
    }
    let length = left.len().max(right.len()).max(1);
    1.0 - previous[right.len()] as f32 / length as f32
}

fn explicit_launch_targets(prompt: &str) -> Vec<(String, Vec<String>)> {
    let words: Vec<String> = prompt
        .to_lowercase()
        .split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_owned)
        .collect();
    let has_phrase = |phrase: &str| {
        let phrase: Vec<&str> = phrase.split_whitespace().collect();
        !phrase.is_empty()
            && words
                .windows(phrase.len())
                .any(|window| window.iter().map(String::as_str).eq(phrase.iter().copied()))
    };

    let asks_for_instructions = ["how to", "how do i", "how can i", "tell me how", "steps to"]
        .iter()
        .any(|phrase| has_phrase(phrase));
    if asks_for_instructions
        || ![
            "open",
            "launch",
            "start",
            "run",
            "focus",
            "switch to",
            "go back to",
            "bring up",
        ]
        .iter()
        .any(|verb| has_phrase(verb))
    {
        return Vec::new();
    }

    let label_rules = [
        ("visual studio code", "Visual Studio Code"),
        ("vs code", "VS Code"),
        ("file manager", "Files"),
        ("nautilus", "Files"),
        ("firefox", "Firefox"),
        ("discord", "Discord"),
        ("whatsapp", "WhatsApp"),
        ("steam", "Steam"),
        ("bitwarden", "Bitwarden"),
        ("zed", "Zed"),
        ("ghostty", "Ghostty"),
        ("chromium", "Chromium"),
        ("chrome", "Chrome"),
        ("browser", "Browser"),
        ("terminal", "Terminal"),
        ("files", "Files"),
        ("code", "Code"),
        ("anarc", "Anarc"),
    ];
    let mut labels = label_rules
        .iter()
        .filter_map(|(phrase, label)| {
            let phrase_words: Vec<&str> = phrase.split_whitespace().collect();
            let start = words.windows(phrase_words.len()).position(|window| {
                window
                    .iter()
                    .map(String::as_str)
                    .eq(phrase_words.iter().copied())
            })?;
            let end = start + phrase_words.len();
            let label = (*label).to_owned();
            app_argv(&label).map(|argv| (start, end, label, argv))
        })
        .collect::<Vec<_>>();
    for app in installed_desktop_apps() {
        for alias in &app.aliases {
            let phrase_words: Vec<&str> = alias.split_whitespace().collect();
            if phrase_words.is_empty() {
                continue;
            }
            let span = words
                .windows(phrase_words.len())
                .position(|window| {
                    window
                        .iter()
                        .map(String::as_str)
                        .eq(phrase_words.iter().copied())
                })
                .map(|start| (start, start + phrase_words.len()))
                .or_else(|| {
                    if phrase_words.len() == 1 {
                        let compact = phrase_words[0];
                        if compact.len() >= 4 {
                            return words
                                .windows(2)
                                .position(|pair| format!("{}{}", pair[0], pair[1]) == compact)
                                .map(|start| (start, start + 2));
                        }
                    }
                    None
                });
            if let Some((start, end)) = span
                && let Some(argv) = app_argv(&app.name)
                && !labels.iter().any(|(_, _, _, seen_argv)| seen_argv == &argv)
            {
                labels.push((start, end, app.name.clone(), argv));
            }
        }
    }
    // Prefer longer phrase matches so "Open T3 code" matches "T3 Code" and not "Code" (VS Code).
    labels.sort_by(|left, right| {
        (right.1 - right.0)
            .cmp(&(left.1 - left.0))
            .then_with(|| left.0.cmp(&right.0))
    });
    let mut covered = vec![false; words.len()];
    let mut selected = Vec::new();
    for (start, end, label, argv) in labels {
        if covered[start..end].iter().any(|used| *used) {
            continue;
        }
        if !selected
            .iter()
            .any(|(_, _, seen_argv): &(usize, String, Vec<String>)| seen_argv == &argv)
        {
            for used in &mut covered[start..end] {
                *used = true;
            }
            selected.push((start, label, argv));
        }
    }
    selected.sort_by_key(|(start, _, _)| *start);
    selected
        .into_iter()
        .map(|(_, label, argv)| (label, argv))
        .collect()
}

fn requested_app_name(prompt: &str) -> Option<String> {
    let lowered = prompt.to_ascii_lowercase();
    let words = lowered
        .split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>();
    let app_names = [
        ("visual studio code", "Visual Studio Code"),
        ("whatsapp", "WhatsApp"),
        ("discord", "Discord"),
        ("chromium", "Chromium"),
        ("chrome", "Chrome"),
        ("firefox", "Firefox"),
        ("bitwarden", "Bitwarden"),
        ("ghostty", "Ghostty"),
        ("steam", "Steam"),
        ("zed", "Zed"),
        ("files", "Files"),
        ("terminal", "Terminal"),
        ("anarc", "Anarc"),
    ];
    if let Some(found) = app_names.iter().find_map(|(phrase, label)| {
        let phrase_words = phrase.split_whitespace().collect::<Vec<_>>();
        words
            .windows(phrase_words.len())
            .any(|window| window.iter().copied().eq(phrase_words.iter().copied()))
            .then(|| (*label).to_owned())
    }) {
        return Some(found);
    }
    for app in installed_desktop_apps() {
        for alias in &app.aliases {
            let phrase_words = alias.split_whitespace().collect::<Vec<_>>();
            if !phrase_words.is_empty()
                && words
                    .windows(phrase_words.len())
                    .any(|window| window.iter().copied().eq(phrase_words.iter().copied()))
            {
                return Some(app.name.clone());
            }
        }
    }
    None
}

fn compositor_target(app: &str) -> &str {
    let canonical = canonical_app_name(app);
    if canonical.eq_ignore_ascii_case("chromium") {
        return "chromium";
    }
    if let Some(installed) = resolve_installed_app(canonical)
        && let Some(wm_class) = installed.wm_class.as_deref()
        && !wm_class.is_empty()
    {
        return wm_class;
    }
    app
}

fn canonical_app_name(app: &str) -> &str {
    if app.eq_ignore_ascii_case("chrome") {
        "Chromium"
    } else {
        app
    }
}

fn foreground_context() -> (Option<String>, Option<String>) {
    let output = Command::new("hyprctl")
        .args(["activewindow", "-j"])
        .output()
        .ok();
    let Some(value) = output
        .filter(|output| output.status.success())
        .and_then(|output| serde_json::from_slice::<Value>(&output.stdout).ok())
    else {
        return (None, None);
    };
    let class = value
        .get("class")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_ascii_lowercase();
    let title = value
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_ascii_lowercase();
    let app = if class.contains("pern.desktop") || class.is_empty() {
        None
    } else if title.contains("whatsapp") || class.contains("whatsapp") {
        Some("WhatsApp")
    } else if class.contains("chromium") || class.contains("chrome") {
        Some("Chromium")
    } else if class.contains("anarc") {
        Some("Anarc")
    } else if class.contains("firefox") {
        Some("Firefox")
    } else if class.contains("discord") {
        Some("Discord")
    } else if let Some(installed) = installed_desktop_apps().iter().find(|app| {
        app.wm_class
            .as_deref()
            .is_some_and(|wm| class.contains(&wm.to_ascii_lowercase()))
            || class.contains(&app.id.to_ascii_lowercase())
    }) {
        return (
            Some(installed.name.clone()),
            title
                .contains("youtube")
                .then(|| "https://www.youtube.com".to_owned()),
        );
    } else {
        None
    }
    .map(str::to_owned);
    let site = title
        .contains("youtube")
        .then(|| "https://www.youtube.com".to_owned());
    (app, site)
}

fn is_browser_app(app: &str) -> bool {
    matches!(app, "Chromium" | "Chrome" | "Firefox" | "Anarc")
}

fn is_browser_context(app: Option<&str>, site: Option<&str>) -> bool {
    site.is_some() || app.is_some_and(is_browser_app)
}

fn ui_click_request(prompt: &str) -> Option<String> {
    let normalized = normalize_voice_transcript(prompt);
    let new_chat_markers = [
        "open a new chat",
        "open the new chat",
        "open new chat",
        "open a new chart",
        "open the new chart",
        "open new chart",
        "start a new chat",
        "start new chat",
        "create a new chat",
        "create new chat",
        "start a new conversation",
        "create a new conversation",
        "new chat",
    ];
    if command_marker_offset(&normalized, &new_chat_markers).is_some() {
        return Some("new chat".to_owned());
    }
    let markers = [
        "click on the button labeled ",
        "click the button labeled ",
        "click on the button named ",
        "click the button named ",
        "click on the button called ",
        "click the button called ",
        "click on the button ",
        "click the button ",
        "click button ",
        "click on ",
        "click ",
        "press the button ",
        "press button ",
        "press ",
        "select the button ",
        "select button ",
        "select ",
    ];
    let (marker, offset) = command_marker_offset(&normalized, &markers)?;
    let mut label = normalized[offset + marker.len()..].trim().to_owned();
    for suffix in [
        " in anarc",
        " on anarc",
        " in chromium",
        " on chromium",
        " in firefox",
        " on firefox",
        " in this app",
        " on this page",
        " in the browser",
        " on the page",
    ] {
        if let Some(index) = label.rfind(suffix) {
            label.truncate(index);
        }
    }
    Some(clean_ui_label(&label)).filter(|label| !label.is_empty() && label.len() <= 200)
}

fn clean_ui_label(label: &str) -> String {
    let mut label = normalize_voice_transcript(label)
        .trim_matches(|character: char| {
            character.is_ascii_punctuation() || character.is_whitespace()
        })
        .to_owned();
    for prefix in ["the ", "a ", "an "] {
        if let Some(rest) = label.strip_prefix(prefix) {
            label = rest.to_owned();
            break;
        }
    }
    for suffix in [" button", " link", " menu item", " tab"] {
        if let Some(rest) = label.strip_suffix(suffix) {
            label = rest.trim().to_owned();
            break;
        }
    }
    label
        .trim_matches(|character: char| {
            character.is_ascii_punctuation() || character.is_whitespace()
        })
        .to_owned()
}

fn matching_ui_element(snapshot: &ctl::Snapshot, label: &str) -> Option<(String, String)> {
    let wanted = clean_ui_label(label);
    if wanted.is_empty() {
        return None;
    }
    let mut candidates = snapshot
        .elements
        .iter()
        .filter(|element| matches!(element.role.as_str(), "btn" | "link" | "item"))
        .filter_map(|element| {
            let candidate = normalize_voice_transcript(&element.name)
                .trim_matches(|character: char| {
                    character.is_ascii_punctuation() || character.is_whitespace()
                })
                .to_owned();
            ui_element_match_score(&wanted, &candidate)
                .map(|score| (score, element.r#ref.clone(), element.name.clone()))
        })
        .collect::<Vec<_>>();
    candidates.sort_by(|left, right| right.0.total_cmp(&left.0));
    let best = candidates.first()?;
    if best.0 < 0.82
        || candidates
            .get(1)
            .is_some_and(|second| best.0 - second.0 < 0.1)
    {
        return None;
    }
    Some((best.1.clone(), best.2.clone()))
}

fn ui_element_match_score(wanted: &str, candidate: &str) -> Option<f32> {
    if wanted == candidate {
        return Some(1.0);
    }
    if candidate.starts_with(&format!("{wanted} ")) {
        return Some(0.96);
    }
    let wanted_tokens = wanted.split_whitespace().collect::<Vec<_>>();
    let candidate_tokens = candidate.split_whitespace().collect::<Vec<_>>();
    if wanted_tokens.is_empty() || candidate_tokens.len() < wanted_tokens.len() {
        return None;
    }
    let prefix_score = wanted_tokens
        .iter()
        .zip(candidate_tokens.iter())
        .map(|(wanted, candidate)| {
            if wanted == candidate {
                1.0
            } else if wanted.len() >= 4 && candidate.len() >= 4 {
                similarity(wanted, candidate)
            } else {
                0.0
            }
        })
        .collect::<Vec<_>>();
    let average = prefix_score.iter().sum::<f32>() / prefix_score.len() as f32;
    (prefix_score.iter().all(|score| *score >= 0.78) && average >= 0.82).then_some(0.88 * average)
}

fn available_tools(
    app: Option<&str>,
    site: Option<&str>,
    open_windows: &[String],
) -> Vec<&'static str> {
    let mut tools = vec!["open_application", "navigate_to_url"];
    if app.is_some() || site.is_some() {
        tools.push("click_visible_element");
    }
    if is_browser_context(app, site) {
        tools.extend([
            "browser_search",
            "browser_scroll_up_down",
            "browser_open_numbered_result",
            "browser_open_link_by_url",
        ]);
    }
    if app == Some("WhatsApp")
        || open_windows
            .iter()
            .any(|window| window.to_lowercase().contains("whatsapp"))
    {
        tools.push("whatsapp_search_contact_or_chat");
        tools.push("whatsapp_send_message");
    }
    tools
}

fn looks_like_action_request(prompt: &str) -> bool {
    let prompt = normalize_voice_transcript(prompt);
    command_marker_offset(
        &prompt,
        &[
            "open ",
            "launch ",
            "go to ",
            "navigate ",
            "search ",
            "find ",
            "scroll ",
            "click ",
            "play ",
            "select ",
            "close ",
        ],
    )
    .is_some()
        || ["scroll down", "scroll up", "go down", "go up"]
            .iter()
            .any(|marker| command_marker_offset(&prompt, &[*marker]).is_some())
}

fn command_marker_offset<'a>(prompt: &str, markers: &'a [&'a str]) -> Option<(&'a str, usize)> {
    markers
        .iter()
        .filter_map(|marker| {
            prompt
                .match_indices(marker)
                .find(|(offset, _)| is_direct_action_prefix(&prompt[..*offset]))
                .map(|(offset, _)| (*marker, offset))
        })
        .min_by_key(|(_, offset)| *offset)
}

fn is_direct_action_prefix(prefix: &str) -> bool {
    let mut prefix = prefix
        .trim_matches(|character: char| {
            character.is_ascii_punctuation() || character.is_whitespace()
        })
        .replace(',', " ");
    prefix = prefix.split_whitespace().collect::<Vec<_>>().join(" ");
    for courtesy in [
        "uh",
        "um",
        "so",
        "well",
        "hey sir",
        "hey",
        "okay",
        "all right",
        "alright",
        "i said",
        "please",
    ] {
        if prefix == courtesy {
            prefix.clear();
        } else if let Some(rest) = prefix.strip_prefix(courtesy)
            && rest.starts_with(' ')
        {
            prefix = rest.trim_start().to_owned();
        }
    }
    if prefix.is_empty()
        || [
            "can you",
            "could you",
            "would you",
            "will you",
            "i want you to",
            "i need you to",
            "i would like you to",
            "i want to",
            "i need to",
            "please",
        ]
        .contains(&prefix.as_str())
    {
        return true;
    }
    for wrapper in [
        "can you ",
        "could you ",
        "would you ",
        "will you ",
        "i want you to ",
        "i need you to ",
        "i would like you to ",
        "i want to ",
        "i need to ",
    ] {
        if let Some(rest) = prefix.strip_prefix(wrapper) {
            prefix = rest.to_owned();
            break;
        }
    }
    if prefix.is_empty() {
        return true;
    }
    if prefix.split_whitespace().count() <= 5
        && [
            "open ",
            "launch ",
            "start ",
            "go to ",
            "navigate to ",
            "visit ",
            "search ",
            "click ",
            "scroll ",
            "play ",
            "select ",
            "type ",
        ]
        .iter()
        .any(|verb| prefix.starts_with(verb))
    {
        return true;
    }
    let Some((previous_action, _conjunction)) =
        [" and then", " then", " and"].iter().find_map(|suffix| {
            prefix
                .strip_suffix(suffix)
                .map(|previous| (previous, *suffix))
        })
    else {
        return false;
    };
    let previous_action = previous_action.trim();
    [
        "open ",
        "launch ",
        "start ",
        "go to ",
        "navigate to ",
        "visit ",
        "search ",
    ]
    .iter()
    .any(|verb| previous_action.starts_with(verb))
}

fn context_path() -> PathBuf {
    app_data_dir().join("context.json")
}

fn encode_query_component(query: &str) -> String {
    let mut encoded = String::with_capacity(query.len());
    for byte in query.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                encoded.push(byte as char);
            }
            b' ' => encoded.push('+'),
            _ => {
                encoded.push('%');
                encoded.push_str(&format!("{byte:02X}"));
            }
        }
    }
    encoded
}

fn load_context() -> (Option<String>, Option<String>) {
    let Ok(text) = fs::read_to_string(context_path()) else {
        return (None, None);
    };
    let Ok(value) = serde_json::from_str::<Value>(&text) else {
        return (None, None);
    };
    (
        value.get("app").and_then(Value::as_str).map(str::to_owned),
        value.get("site").and_then(Value::as_str).map(str::to_owned),
    )
}

fn save_context(app: Option<&str>, site: Option<&str>) {
    let path = context_path();
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let _ = fs::write(path, json!({ "app": app, "site": site }).to_string());
}

fn is_close_request(prompt: &str) -> bool {
    let lowered = prompt.replace('’', "'").to_ascii_lowercase();
    let words = lowered
        .split(|character: char| !character.is_ascii_alphanumeric() && character != '\'')
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>();
    let close_verbs = ["close", "quit", "exit"];
    let Some(index) = words.iter().position(|word| close_verbs.contains(word)) else {
        return false;
    };
    let prev = words.get(index.saturating_sub(3)..index).unwrap_or(&[]);
    if prev.iter().any(|word| {
        matches!(
            *word,
            "didn't"
                | "didnt"
                | "wasn't"
                | "wasnt"
                | "not"
                | "never"
                | "couldn't"
                | "couldnt"
                | "haven't"
                | "havent"
                | "won't"
                | "wont"
                | "wouldn't"
                | "wouldnt"
                | "shouldn't"
                | "shouldnt"
        )
    }) {
        return false;
    }
    true
}

fn app_named_after_action(prompt: &str, verbs: &[&str]) -> Option<String> {
    let lowered = normalize_voice_transcript(prompt);
    let words = lowered
        .split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>();
    let close_index = words.iter().position(|word| verbs.contains(word))?;
    let remaining = words.get(close_index + 1..)?;
    if verbs.contains(&"close")
        && remaining
            .first()
            .is_some_and(|word| matches!(*word, "it" | "this" | "that"))
    {
        return None;
    }
    let app_names = [
        ("visual studio code", "Visual Studio Code"),
        ("whatsapp", "WhatsApp"),
        ("discord", "Discord"),
        ("chromium", "Chromium"),
        ("chrome", "Chrome"),
        ("firefox", "Firefox"),
        ("bitwarden", "Bitwarden"),
        ("ghostty", "Ghostty"),
        ("steam", "Steam"),
        ("zed", "Zed"),
        ("files", "Files"),
        ("terminal", "Terminal"),
        ("anarc", "Anarc"),
    ];
    if let Some((_, label)) = app_names
        .iter()
        .filter_map(|(phrase, label)| {
            let phrase_words = phrase.split_whitespace().collect::<Vec<_>>();
            remaining
                .windows(phrase_words.len())
                .position(|window| window.iter().copied().eq(phrase_words.iter().copied()))
                .map(|position| (position, *label))
        })
        .min_by_key(|(position, _)| *position)
    {
        return Some(label.to_owned());
    }
    installed_desktop_apps()
        .iter()
        .filter_map(|app| {
            app.aliases
                .iter()
                .filter_map(|alias| {
                    let phrase_words = alias.split_whitespace().collect::<Vec<_>>();
                    (!phrase_words.is_empty())
                        .then(|| {
                            remaining
                                .windows(phrase_words.len())
                                .position(|window| {
                                    window.iter().copied().eq(phrase_words.iter().copied())
                                })
                                .map(|position| (position, app.name.clone()))
                        })
                        .flatten()
                })
                .min_by_key(|(position, _)| *position)
        })
        .min_by_key(|(position, _)| *position)
        .map(|(_, label)| label)
}

fn clean_contact_name(query: &str) -> String {
    let mut text = query
        .replace('’', "'")
        .to_ascii_lowercase()
        .trim_matches(|character: char| {
            character.is_ascii_punctuation() || character.is_whitespace()
        })
        .to_owned();
    for suffix in [" in there", " on whatsapp", " in whatsapp"] {
        if let Some(index) = text.rfind(suffix) {
            text.truncate(index);
        }
    }
    for phrase in [" and send ", " and message ", " and text "] {
        if let Some(index) = text.find(phrase) {
            text.truncate(index);
        }
    }
    let mut had_chat_suffix = false;
    loop {
        let before = text.clone();
        for suffix in [" chat", " conversation", " contact"] {
            if let Some(stripped) = text.strip_suffix(suffix) {
                text = stripped.trim().to_owned();
                had_chat_suffix = true;
            }
        }
        if text == before {
            break;
        }
    }
    if let Some(stripped) = text.strip_prefix("the ") {
        text = stripped.to_owned();
    }
    text = text
        .trim_matches(|character: char| {
            character.is_ascii_punctuation() || character.is_whitespace()
        })
        .to_owned();
    if let Some(stripped) = text.strip_suffix("'s") {
        text = stripped.trim().to_owned();
    } else if had_chat_suffix
        && text.ends_with('s')
        && !["ss", "es", "is", "us"]
            .iter()
            .any(|ending| text.ends_with(ending))
    {
        text.pop();
    }
    text.trim_matches(|character: char| {
        character.is_ascii_punctuation() || character.is_whitespace()
    })
    .to_owned()
}

fn is_contextual_recipient(value: &str) -> bool {
    let mut words = value.split_whitespace();
    let Some(first) = words.next() else {
        return true;
    };
    matches!(
        first,
        "him"
            | "her"
            | "them"
            | "himself"
            | "herself"
            | "me"
            | "it"
            | "this"
            | "that"
            | "his"
            | "their"
    )
}

fn app_search_request(
    prompt: &str,
    last_app: Option<&str>,
    open_windows: &[String],
) -> Option<(String, String)> {
    let normalized = normalize_voice_transcript(prompt);
    let prompt = normalized.as_str();
    let explicit_app = requested_app_name(prompt);
    if explicit_app
        .as_deref()
        .is_some_and(|name| name != "WhatsApp")
    {
        return None;
    }
    let explicitly_whatsapp = explicit_app.as_deref() == Some("WhatsApp");
    let target = explicit_app
        .filter(|name| name == "WhatsApp")
        .or_else(|| {
            last_app
                .filter(|name| *name == "WhatsApp")
                .map(str::to_owned)
        })
        .or_else(|| {
            (last_app.is_none()
                && open_windows
                    .iter()
                    .any(|window| window.to_ascii_lowercase().contains("whatsapp")))
            .then(|| "WhatsApp".to_owned())
        })?;
    let mut primary_markers = vec!["search for ", "find ", "look for "];
    let fallback_markers = vec!["search ", "open "];
    if target == "WhatsApp" {
        primary_markers.extend([
            "open the chat with ",
            "open chat with ",
            "open the conversation with ",
            "open conversation with ",
            "chat with ",
            "go to ",
        ]);
    }
    let (marker, offset) = command_marker_offset(prompt, &primary_markers)
        .or_else(|| command_marker_offset(prompt, &fallback_markers))?;
    let mut query = prompt[offset + marker.len()..].trim().to_owned();
    for suffix in [" in whatsapp", " on whatsapp", " in there"] {
        if let Some(index) = query.rfind(suffix) {
            query.truncate(index);
        }
    }
    let query = clean_contact_name(&query);
    let app_launch_only_query = target == "WhatsApp"
        && query.split_whitespace().any(|word| word == "whatsapp")
        && query.split_whitespace().all(|word| {
            matches!(
                word,
                "whatsapp"
                    | "app"
                    | "real"
                    | "quick"
                    | "quickly"
                    | "please"
                    | "now"
                    | "right"
                    | "away"
                    | "again"
                    | "once"
                    | "more"
                    | "time"
                    | "back"
                    | "the"
                    | "open"
                    | "launch"
                    | "start"
                    | "up"
                    | "for"
                    | "me"
                    | "just"
                    | "can"
                    | "could"
                    | "you"
                    | "it"
                    | "one"
            )
        });
    if query.is_empty()
        || app_launch_only_query
        || query.split_whitespace().all(|word| {
            matches!(
                word,
                "the" | "a" | "an" | "contact" | "chat" | "him" | "her" | "them"
            )
        })
        || (explicitly_whatsapp && matches!(query.as_str(), "whatsapp" | "whatsapp app"))
    {
        return None;
    }
    Some((target, query))
}

fn app_search_correction_request(
    prompt: &str,
    last_app: Option<&str>,
    open_windows: &[String],
    last_search: Option<&str>,
) -> Option<(String, String)> {
    last_search?;
    let normalized = normalize_voice_transcript(prompt);
    let explicit_app = requested_app_name(&normalized);
    if explicit_app
        .as_deref()
        .is_some_and(|name| name != "WhatsApp")
    {
        return None;
    }
    let whatsapp_context = explicit_app.as_deref() == Some("WhatsApp")
        || last_app == Some("WhatsApp")
        || open_windows
            .iter()
            .any(|window| window.to_ascii_lowercase().contains("whatsapp"));
    if !whatsapp_context {
        return None;
    }
    let (marker, offset) = [
        "i said ",
        "i meant ",
        "no, it was ",
        "no it was ",
        "it's ",
        "it is ",
        "actually ",
        "the name is ",
    ]
    .iter()
    .filter_map(|marker| normalized.rfind(marker).map(|offset| (*marker, offset)))
    .max_by_key(|(_, offset)| *offset)?;
    let mut query = normalized[offset + marker.len()..].trim().to_owned();
    if [
        "open ",
        "search ",
        "search for ",
        "go to ",
        "chat with ",
        "open the chat with ",
        "open chat with ",
    ]
    .iter()
    .any(|action| query.starts_with(action))
    {
        return None;
    }
    for suffix in [" actually", " instead", " on whatsapp", " in whatsapp"] {
        if let Some(index) = query.rfind(suffix) {
            query.truncate(index);
        }
    }
    let query = clean_contact_name(&query);
    (!query.is_empty()).then(|| ("WhatsApp".to_owned(), query))
}

fn should_open_app_search_result(prompt: &str) -> bool {
    let prompt = normalize_voice_transcript(prompt);
    [
        "go to ",
        "open ",
        "open chat with ",
        "open conversation with ",
        "chat with ",
    ]
    .iter()
    .any(|marker| prompt.contains(marker))
}

fn matching_app_contact(snapshot: &ctl::Snapshot, query: &str) -> Option<String> {
    let query = normalize_voice_transcript(&clean_contact_name(query));
    if query.is_empty() {
        return None;
    }
    let mut in_messages_section = false;
    let mut matches = Vec::new();
    for element in &snapshot.elements {
        if !matches!(element.role.as_str(), "btn" | "link" | "item") {
            continue;
        }
        let name = normalize_voice_transcript(&element.name)
            .trim_matches(|character: char| {
                character.is_ascii_punctuation() || character.is_whitespace()
            })
            .to_owned();
        if element.role == "item" {
            if name == "messages" {
                in_messages_section = true;
                continue;
            }
            if name == "chats" || name == "contacts" {
                in_messages_section = false;
                continue;
            }
        }
        if !query
            .split_whitespace()
            .any(|word| matches!(word, "group" | "groups" | "community" | "communities"))
            && app_contact_looks_like_group(&name)
        {
            continue;
        }
        if let Some(mut score) = app_contact_match_score(&query, &name) {
            if in_messages_section {
                score *= 0.65;
            }
            matches.push((score, name, element.r#ref.clone()));
        }
    }
    matches.sort_by(|left, right| right.0.total_cmp(&left.0));
    let mut distinct = Vec::<(f32, String, String)>::new();
    for candidate in matches {
        let identity = app_contact_identity(&candidate.1, &query);
        if !distinct
            .iter()
            .any(|(_, existing, _)| *existing == identity)
        {
            distinct.push((candidate.0, identity, candidate.2));
        }
    }
    let best = distinct.first()?;
    if best.0 < 0.72
        || distinct
            .get(1)
            .is_some_and(|second| best.0 - second.0 < 0.08)
    {
        return None;
    }
    Some(best.2.clone())
}

fn contact_candidate_prefix(snapshot: &ctl::Snapshot, reference: &str) -> String {
    snapshot
        .elements
        .iter()
        .find(|element| element.r#ref == reference)
        .map(|element| {
            element
                .name
                .split_whitespace()
                .take(4)
                .collect::<Vec<_>>()
                .join(" ")
        })
        .filter(|candidate| !candidate.is_empty())
        .unwrap_or_else(|| "<unnamed>".to_owned())
}

fn app_contact_match_score(query: &str, candidate: &str) -> Option<f32> {
    if candidate == query {
        return Some(1.0);
    }
    if candidate.starts_with(&format!("{query} ")) {
        return Some(0.98);
    }
    let query_tokens = query.split_whitespace().collect::<Vec<_>>();
    let candidate_tokens = candidate.split_whitespace().collect::<Vec<_>>();
    if query_tokens.is_empty() || candidate_tokens.is_empty() {
        return None;
    }
    let prefix_scores = query_tokens
        .iter()
        .enumerate()
        .map(|(index, wanted)| {
            candidate_tokens.get(index).map_or(0.0f32, |name| {
                if wanted == name {
                    1.0
                } else if wanted.len() >= 4 && name.len() >= 4 {
                    contact_word_similarity(wanted, name)
                } else {
                    0.0
                }
            })
        })
        .collect::<Vec<_>>();
    let prefix_avg = prefix_scores.iter().sum::<f32>() / prefix_scores.len() as f32;
    if prefix_scores.iter().all(|score| *score >= 0.72) && prefix_avg >= 0.72 {
        return Some(0.95 * prefix_avg);
    }
    // WhatsApp result names can include message previews. A query matching
    // anywhere in the preview can select a group that merely mentions the
    // requested person, so only accept a fuzzy match against leading name
    // tokens above.
    None
}

fn app_contact_looks_like_group(candidate: &str) -> bool {
    candidate
        .split_whitespace()
        .take(4)
        .map(|word| {
            word.trim_matches(|character: char| !character.is_ascii_alphanumeric())
                .to_ascii_lowercase()
        })
        .any(|word| {
            matches!(
                word.as_str(),
                "group" | "groups" | "community" | "communities" | "participants" | "members"
            )
        })
}

fn app_contact_identity(candidate: &str, query: &str) -> String {
    let candidate_tokens = candidate.split_whitespace().collect::<Vec<_>>();
    let query_tokens = query.split_whitespace().collect::<Vec<_>>();
    let prefix_matches = query_tokens.iter().enumerate().all(|(index, wanted)| {
        candidate_tokens
            .get(index)
            .is_some_and(|name| *name == *wanted || similarity(name, wanted) >= 0.72)
    });
    if prefix_matches {
        candidate_tokens
            .iter()
            .take(query_tokens.len().max(2))
            .copied()
            .collect::<Vec<_>>()
            .join(" ")
    } else {
        candidate.to_owned()
    }
}

fn app_search_field_ref(snapshot: &ctl::Snapshot, allow_unique_unnamed: bool) -> Option<String> {
    let inputs = snapshot
        .elements
        .iter()
        .filter(|element| element.role == "inp" && !element.secret)
        .collect::<Vec<_>>();
    inputs
        .iter()
        .find(|element| {
            let name = element.name.to_ascii_lowercase();
            name.contains("search") || name.contains("start a new chat")
        })
        .or_else(|| inputs.iter().find(|element| element.focused))
        .or_else(|| (allow_unique_unnamed && inputs.len() == 1).then(|| &inputs[0]))
        .map(|element| element.r#ref.clone())
}

fn message_composer_ref(snapshot: &ctl::Snapshot) -> Option<String> {
    snapshot
        .elements
        .iter()
        .find(|element| {
            matches!(element.role.as_str(), "inp" | "text")
                && element.name.to_ascii_lowercase().contains("message")
                && !element.name.to_ascii_lowercase().contains("search")
                && !element.secret
        })
        .map(|element| element.r#ref.clone())
}

fn whatsapp_send_message_steps(composer: String, message: &str) -> Vec<ActionStep> {
    vec![
        ActionStep::Click { r#ref: composer },
        ActionStep::Key {
            chord: "CTRL+A".to_owned(),
        },
        ActionStep::Key {
            chord: "BACKSPACE".to_owned(),
        },
        ActionStep::TypeText {
            text: message.to_owned(),
        },
        ActionStep::Key {
            chord: "ENTER".to_owned(),
        },
    ]
}

fn is_incomplete_voice_fragment(prompt: &str) -> bool {
    let words = prompt
        .split_whitespace()
        .map(|word| {
            word.trim_matches(|character: char| !character.is_ascii_alphanumeric())
                .to_ascii_lowercase()
        })
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>();
    words.len() == 1
        && matches!(
            words[0].as_str(),
            "a" | "an"
                | "the"
                | "and"
                | "or"
                | "but"
                | "so"
                | "to"
                | "of"
                | "for"
                | "with"
                | "i"
                | "uh"
                | "um"
                | "erm"
                | "hmm"
        )
}

fn extract_message_recipient(before: &str) -> Option<String> {
    let cleaned = |raw: &str| {
        let name = clean_contact_name(raw);
        (!name.is_empty() && !is_contextual_recipient(&name)).then_some(name)
    };
    if let Some(start) = before.rfind("open ") {
        let tail = &before[start + "open ".len()..];
        if let Some(chat_end) = tail.find(" chat") {
            let candidate = &tail[..chat_end + " chat".len()];
            let lowered = candidate.to_ascii_lowercase();
            if !candidate.contains(" and ")
                && !lowered.contains("whatsapp")
                && !["a chat", "the chat", "a conversation", "the conversation"]
                    .iter()
                    .any(|generic| lowered.starts_with(generic))
                && let Some(name) = cleaned(candidate)
            {
                return Some(name);
            }
        }
    }
    if let Some(start) = before.rfind("go to ") {
        let tail = &before[start + "go to ".len()..];
        let tail = tail
            .rsplit_once(" and go to ")
            .map_or(tail, |(_, latest_target)| latest_target);
        let candidate = tail
            .find(" chat")
            .map(|index| &tail[..index + " chat".len()])
            .or_else(|| tail.split(" and ").next())
            .unwrap_or(tail);
        if let Some(name) = cleaned(candidate) {
            return Some(name);
        }
    }
    for marker in ["search for ", "find ", "look for "] {
        if let Some(start) = before.rfind(marker) {
            let tail = &before[start + marker.len()..];
            let candidate = tail.split(" and ").next().unwrap_or(tail);
            if let Some(name) = cleaned(candidate) {
                return Some(name);
            }
        }
    }
    for marker in [
        "open the chat with ",
        "open a chat with ",
        "open chat with ",
        "open the conversation with ",
        "open conversation with ",
        "send a message to ",
        "send message to ",
        "a message to ",
        "message to ",
        "text to ",
        "send to ",
    ] {
        if let Some(start) = before.rfind(marker) {
            let tail = &before[start + marker.len()..];
            let candidate = tail.split(" and ").next().unwrap_or(tail);
            if let Some(name) = cleaned(candidate) {
                return Some(name);
            }
        }
    }
    for marker in ["text ", "message ", "send "] {
        if let Some(start) = before.rfind(marker) {
            let tail = &before[start + marker.len()..];
            if ["to ", "a message ", "message to ", "a text ", "text to "]
                .iter()
                .any(|prefix| tail.trim_start().starts_with(prefix))
            {
                continue;
            }
            let candidate = tail.split(" and ").next().unwrap_or(tail);
            if let Some(name) = cleaned(candidate) {
                return Some(name);
            }
        }
    }
    None
}

fn app_message_request_with_context(
    prompt: &str,
    last_app: Option<&str>,
    open_windows: &[String],
    last_search: Option<&str>,
) -> Option<(String, String, String)> {
    let normalized = normalize_voice_transcript(prompt);
    let prompt = normalized.as_str();
    let explicit_app = requested_app_name(prompt);
    if explicit_app
        .as_deref()
        .is_some_and(|name| name != "WhatsApp")
    {
        return None;
    }
    let app = explicit_app
        .filter(|name| name == "WhatsApp")
        .or_else(|| {
            last_app
                .filter(|name| *name == "WhatsApp")
                .map(str::to_owned)
        })
        .or_else(|| {
            (last_app.is_none()
                && open_windows
                    .iter()
                    .any(|window| window.to_ascii_lowercase().contains("whatsapp")))
            .then(|| "WhatsApp".to_owned())
        })?;
    if let Some((recipient, message)) = app_ask_message_request(prompt, last_search) {
        return Some((app, recipient, message));
    }
    if let Some((marker, offset)) = [" and send ", " then send "]
        .iter()
        .filter_map(|marker| prompt.find(marker).map(|offset| (*marker, offset)))
        .min_by_key(|(_, offset)| *offset)
    {
        let before = &prompt[..offset];
        let mut message = prompt[offset + marker.len()..].trim().to_owned();
        let is_full_message_clause = [
            "a message ",
            "message ",
            "him a message ",
            "her a message ",
            "them a message ",
        ]
        .iter()
        .any(|prefix| message.starts_with(prefix));
        if !is_full_message_clause {
            for pronoun in ["him ", "her ", "them "] {
                if let Some(rest) = message.strip_prefix(pronoun) {
                    message = rest.trim().to_owned();
                    break;
                }
            }
            let message = message
                .trim_matches(|character: char| {
                    character.is_ascii_punctuation() || character.is_whitespace()
                })
                .to_owned();
            if !message.is_empty() {
                let recipient = extract_message_recipient(before).or_else(|| {
                    last_search
                        .map(clean_contact_name)
                        .filter(|name| !name.is_empty() && !is_contextual_recipient(name))
                })?;
                return Some((app, recipient, message));
            }
        }
    }
    let connectors = [
        " a message saying ",
        " a message of ",
        " message saying ",
        " message of ",
        " message that says ",
        " message to say ",
        " saying ",
        " that says ",
        " and say ",
    ];
    let connector = connectors
        .iter()
        .filter_map(|marker| prompt.find(marker).map(|offset| (offset, *marker)))
        .min_by_key(|(offset, _)| *offset)?;
    let before = &prompt[..connector.0];
    let message = prompt[connector.0 + connector.1.len()..]
        .trim()
        .trim_matches(|character: char| {
            character.is_ascii_punctuation() || character.is_whitespace()
        })
        .to_owned();
    if message.is_empty() {
        return None;
    }
    let trailing = message.rsplit_once(" to ").map(|(text, raw_name)| {
        let name = clean_contact_name(raw_name);
        (text.trim().to_owned(), name)
    });
    let prefix_recipient = extract_message_recipient(before);
    let (message, recipient) = match trailing {
        Some((message, recipient))
            if !message.is_empty()
                && !recipient.is_empty()
                && !is_contextual_recipient(&recipient) =>
        {
            (message, recipient)
        }
        Some((message, pronoun)) if !message.is_empty() && is_contextual_recipient(&pronoun) => {
            let recipient = prefix_recipient.or_else(|| {
                last_search
                    .map(clean_contact_name)
                    .filter(|name| !name.is_empty() && !is_contextual_recipient(name))
            })?;
            (message, recipient)
        }
        _ => {
            let recipient = prefix_recipient.or_else(|| {
                last_search
                    .map(clean_contact_name)
                    .filter(|name| !name.is_empty() && !is_contextual_recipient(name))
            })?;
            (message, recipient)
        }
    };
    Some((app, recipient, message))
}

fn is_incomplete_app_message_request(
    prompt: &str,
    last_app: Option<&str>,
    open_windows: &[String],
) -> bool {
    let normalized = normalize_voice_transcript(prompt);
    let explicit_app = requested_app_name(&normalized);
    if explicit_app
        .as_deref()
        .is_some_and(|name| name != "WhatsApp")
    {
        return false;
    }
    let whatsapp_context = explicit_app.as_deref() == Some("WhatsApp")
        || last_app == Some("WhatsApp")
        || open_windows
            .iter()
            .any(|window| window.to_ascii_lowercase().contains("whatsapp"));
    whatsapp_context
        && ([
            "send a message",
            "send message",
            "message to ",
            "text to ",
            "send to ",
        ]
        .iter()
        .any(|marker| normalized.contains(marker))
            || ask_command_offset(&normalized).is_some())
}

fn ask_command_offset(prompt: &str) -> Option<usize> {
    if prompt.starts_with("ask ") {
        Some(0)
    } else {
        prompt.rfind(" ask ").map(|offset| offset + 1)
    }
}

fn app_ask_message_request(prompt: &str, last_search: Option<&str>) -> Option<(String, String)> {
    let normalized = normalize_voice_transcript(prompt);
    let ask_offset = ask_command_offset(&normalized)?;
    let tail = normalized[ask_offset + "ask ".len()..].trim();
    let question_markers = [
        " what ",
        " who ",
        " where ",
        " when ",
        " why ",
        " how ",
        " whether ",
        " if ",
        " which ",
        " can ",
        " could ",
        " do ",
        " does ",
        " did ",
        " is ",
        " are ",
        " was ",
        " were ",
        " has ",
        " have ",
        " will ",
        " would ",
        " should ",
        " tell me ",
        " to say ",
    ];
    let (message_start, _) = question_markers
        .iter()
        .filter_map(|marker| tail.find(marker).map(|offset| (offset, *marker)))
        .min_by_key(|(offset, _)| *offset)?;
    let raw_recipient = clean_contact_name(&tail[..message_start]);
    let recipient = if raw_recipient.is_empty() || is_contextual_recipient(&raw_recipient) {
        extract_message_recipient(&normalized[..ask_offset]).or_else(|| {
            last_search
                .map(clean_contact_name)
                .filter(|name| !name.is_empty() && !is_contextual_recipient(name))
        })?
    } else {
        raw_recipient
    };
    let message = tail[message_start..]
        .trim()
        .trim_matches(|character: char| matches!(character, ',' | ':'))
        .trim()
        .to_owned();
    (!recipient.is_empty() && !message.is_empty())
        .then(|| (recipient, naturalize_contact_question(&message)))
}

fn naturalize_contact_question(message: &str) -> String {
    let lowered = message.trim().to_ascii_lowercase();
    let substitutions = [
        ("how he is he", "how are you"),
        ("how is he he", "how are you"),
        ("how she is she", "how are you"),
        ("how is she she", "how are you"),
        ("what he is he", "what are you"),
        ("what is he he", "what are you"),
        ("where he is he", "where are you"),
        ("where is he he", "where are you"),
        ("how he is", "how are you"),
        ("how she is", "how are you"),
        ("how they are", "how are you"),
        ("what he is", "what are you"),
        ("what she is", "what are you"),
        ("what they are", "what are you"),
        ("where he is", "where are you"),
        ("where she is", "where are you"),
        ("where they are", "where are you"),
        ("when he is", "when are you"),
        ("when she is", "when are you"),
        ("when they are", "when are you"),
        ("why he is", "why are you"),
        ("why she is", "why are you"),
        ("why they are", "why are you"),
        ("how he does", "how do you"),
        ("how she does", "how do you"),
        ("how they do", "how do you"),
        ("what he does", "what do you"),
        ("what she does", "what do you"),
        ("what they do", "what do you"),
        ("how is he", "how are you"),
        ("how is she", "how are you"),
        ("how are they", "how are you"),
        ("how's he", "how are you"),
        ("how's she", "how are you"),
        ("how's they", "how are you"),
        ("what is he", "what are you"),
        ("what is she", "what are you"),
        ("what are they", "what are you"),
        ("where is he", "where are you"),
        ("where is she", "where are you"),
        ("where are they", "where are you"),
        ("when is he", "when are you"),
        ("when is she", "when are you"),
        ("when are they", "when are you"),
        ("why is he", "why are you"),
        ("why is she", "why are you"),
        ("why are they", "why are you"),
        ("how does he", "how do you"),
        ("how does she", "how do you"),
        ("how do they", "how do you"),
        ("what does he", "what do you"),
        ("what does she", "what do you"),
        ("what do they", "what do you"),
        ("where does he", "where do you"),
        ("where does she", "where do you"),
        ("where do they", "where do you"),
        ("if he is", "are you"),
        ("if she is", "are you"),
        ("if they are", "are you"),
        ("if he can", "can you"),
        ("if she can", "can you"),
        ("if they can", "can you"),
        ("does he", "do you"),
        ("does she", "do you"),
        ("do they", "do you"),
        ("is he", "are you"),
        ("is she", "are you"),
        ("are they", "are you"),
        ("was he", "were you"),
        ("was she", "were you"),
        ("were they", "were you"),
        ("has he", "have you"),
        ("has she", "have you"),
        ("have they", "have you"),
        ("can he", "can you"),
        ("can she", "can you"),
        ("can they", "can you"),
        ("could he", "could you"),
        ("could she", "could you"),
        ("could they", "could you"),
        ("will he", "will you"),
        ("will she", "will you"),
        ("will they", "will you"),
        ("would he", "would you"),
        ("would she", "would you"),
        ("would they", "would you"),
    ];
    let mut direct = substitutions
        .iter()
        .find_map(|(from, to)| {
            if lowered == *from {
                Some((*to).to_owned())
            } else {
                lowered
                    .strip_prefix(from)
                    .filter(|rest| rest.starts_with(' '))
                    .map(|rest| format!("{to}{rest}"))
            }
        })
        .unwrap_or_else(|| message.trim().to_owned());
    direct = direct.trim().trim_end_matches('.').trim().to_owned();
    if !direct.ends_with('?') {
        direct.push('?');
    }
    if let Some(first) = direct.get_mut(0..1) {
        first.make_ascii_uppercase();
    }
    direct
}

#[cfg(test)]
fn app_message_request(
    prompt: &str,
    last_app: Option<&str>,
    open_windows: &[String],
) -> Option<(String, String, String)> {
    app_message_request_with_context(prompt, last_app, open_windows, None)
}

fn is_open_recent_app_result(prompt: &str, app: Option<&str>) -> bool {
    if app != Some("WhatsApp") {
        return false;
    }
    let normalized = normalize_voice_transcript(prompt);
    for marker in ["open the chat with ", "open the conversation with "] {
        if let Some(name) = normalized.split_once(marker).map(|(_, name)| name.trim())
            && !name.is_empty()
            && !is_contextual_recipient(&clean_contact_name(name))
        {
            return false;
        }
    }
    [
        "open his chat",
        "open her chat",
        "open their chat",
        "open chat with him",
        "open the chat with him",
        "open chat with her",
        "open the chat with her",
        "open chat with them",
        "open the chat with them",
        "open the chat",
        "open that chat",
        "open this chat",
        "open his conversation",
        "open the conversation",
        "open the first result",
        "open first result",
        "click the first result",
        "click first result",
        "open it",
        "go into the chat",
        "enter the chat",
    ]
    .iter()
    .any(|phrase| normalized.contains(phrase))
}

fn phonetic_contact_key(word: &str) -> String {
    let s = word
        .to_ascii_lowercase()
        .replace("ch", "j")
        .replace("sh", "j")
        .replace("gh", "g")
        .replace("ph", "f");
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        let mapped = match ch {
            'c' | 'q' | 'k' => 'k',
            'g' | 'j' => 'j',
            'd' | 't' => 't',
            'o' | 'u' => 'o',
            'e' | 'i' | 'y' => 'i',
            _ if ch.is_ascii_alphanumeric() => ch,
            _ => continue,
        };
        if out.chars().last() != Some(mapped) {
            out.push(mapped);
        }
    }
    if out.len() >= 5 && out.ends_with('t') {
        out.pop();
    }
    out
}

fn contact_word_similarity(left: &str, right: &str) -> f32 {
    let raw = similarity(left, right);
    let phon = similarity(&phonetic_contact_key(left), &phonetic_contact_key(right));
    raw.max(phon)
}

fn is_recent_whatsapp_contact_followup(
    prompt: &str,
    app: Option<&str>,
    open_windows: &[String],
    last_search: &str,
) -> bool {
    let whatsapp_open = app == Some("WhatsApp")
        || open_windows
            .iter()
            .any(|window| window.to_ascii_lowercase().contains("whatsapp"));
    if !whatsapp_open {
        return false;
    }
    if !should_open_app_search_result(prompt) {
        return false;
    }
    let Some((_, query)) = app_search_request(prompt, Some("WhatsApp"), open_windows) else {
        return false;
    };
    let search_words = clean_contact_name(last_search)
        .split_whitespace()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    if search_words.is_empty() {
        return false;
    }
    query
        .split_whitespace()
        .map(|word| {
            search_words
                .iter()
                .map(|candidate| contact_word_similarity(word, candidate))
                .fold(0.0f32, f32::max)
        })
        .fold(0.0f32, f32::max)
        >= 0.72
}

fn type_text_request(prompt: &str) -> Option<(String, bool)> {
    let normalized = normalize_voice_transcript(prompt);
    let trimmed = normalized.trim_end_matches(|ch: char| matches!(ch, '.' | '!' | '?'));
    let (marker, offset) = command_marker_offset(
        trimmed,
        &[
            "type on the input ",
            "type into the input ",
            "type in the input ",
            "type on input ",
            "type into input ",
            "type in input ",
            "type into the search box ",
            "type in the search box ",
            "type into the text box ",
            "type in the text box ",
            "type ",
        ],
    )?;
    let explicit_input = marker.contains("input") || marker.contains("box");
    let mut text = trimmed[offset + marker.len()..].trim().to_owned();
    if text.is_empty() || text.starts_with("of ") || text.starts_with("about ") {
        return None;
    }
    for suffix in [
        " into the input",
        " in the input",
        " on the input",
        " into input",
        " in input",
        " on input",
        " into the search box",
        " in the search box",
        " into the text box",
        " in the text box",
    ] {
        if let Some(stripped) = text.strip_suffix(suffix) {
            text = stripped.trim().to_owned();
            return (!text.is_empty()).then_some((text, true));
        }
    }
    Some((text, explicit_input))
}

fn type_request_launch_target(prompt: &str) -> Option<String> {
    let normalized = normalize_voice_transcript(prompt);
    let normalized = normalized.trim_end_matches(|ch: char| matches!(ch, '.' | '!' | '?'));
    let (_, offset) = command_marker_offset(
        normalized,
        &[
            "type on the input ",
            "type into the input ",
            "type in the input ",
            "type on input ",
            "type into input ",
            "type in input ",
            "type into the search box ",
            "type in the search box ",
            "type into the text box ",
            "type in the text box ",
            "type ",
        ],
    )?;
    explicit_launch_targets(&normalized[..offset])
        .into_iter()
        .next()
        .map(|(label, _)| label)
}

fn focused_or_unique_input_ref(snapshot: &ctl::Snapshot) -> Option<String> {
    let inputs = snapshot
        .elements
        .iter()
        .filter(|element| matches!(element.role.as_str(), "inp" | "text") && !element.secret)
        .collect::<Vec<_>>();
    let focused = inputs
        .iter()
        .filter(|element| element.focused)
        .collect::<Vec<_>>();
    if focused.len() == 1 {
        return Some(focused[0].r#ref.clone());
    }
    (inputs.len() == 1).then(|| inputs[0].r#ref.clone())
}

fn browser_action_plan(
    prompt: &str,
    last_app: Option<&str>,
    last_site: Option<&str>,
) -> Option<BrowserActionPlan> {
    let normalized = normalize_voice_transcript(prompt);
    let prompt = normalized.as_str();
    let requested_target = requested_app_name(prompt);
    let last_browser = last_app.filter(|name| is_browser_app(name));
    let target = requested_target
        .as_ref()
        .filter(|name| is_browser_app(name))
        .cloned()
        .or_else(|| last_browser.map(str::to_owned))
        .unwrap_or_else(|| "Chromium".to_owned());
    let explicitly_youtube = {
        let lowered = prompt.to_lowercase();
        lowered.contains(" on youtube") || lowered.contains(" in youtube")
    };
    let browser_context = requested_target.as_deref().is_some_and(is_browser_app)
        || last_browser.is_some()
        || last_site.is_some()
        || explicitly_youtube;
    let mut actions = Vec::new();
    let youtube_context = explicitly_youtube
        || last_site.is_some_and(|site| site.to_ascii_lowercase().contains("youtube.com"));
    if browser_context
        && youtube_context
        && let Some(query) = youtube_video_title_request(prompt)
    {
        let explicit_browser_launch =
            has_launch_intent(prompt) && requested_target.as_deref().is_some_and(is_browser_app);
        return Some(BrowserActionPlan {
            target,
            launch_browser: explicit_browser_launch || last_browser.is_none(),
            actions: vec![BrowserAction::SelectVideoTitle(query)],
        });
    }
    let markers = [
        "search for ",
        "look up ",
        "google ",
        "search ",
        "find ",
        "type ",
    ];
    if browser_context && let Some((marker, offset)) = command_marker_offset(prompt, &markers) {
        let type_has_browser_target =
            requested_target.as_deref().is_some_and(is_browser_app) || last_browser.is_some();
        if marker != "type " || type_has_browser_target {
            let mut query = prompt[offset + marker.len()..].trim().to_owned();
            if let Some(without_about) = query.strip_prefix("about ") {
                query = without_about.trim().to_owned();
            }
            let play_after_search = [" and play", " then play", " and click", " then click"]
                .iter()
                .any(|connector| query.contains(connector));
            let explicit_browser_launch = has_launch_intent(prompt)
                && requested_target.as_deref().is_some_and(is_browser_app);
            for connector in [
                " and go to ",
                " then go to ",
                " and visit ",
                " then visit ",
                " and open ",
                " then open ",
                " and play ",
                " then play ",
                " and click ",
                " then click ",
                " and scroll ",
                " then scroll ",
                " and then scroll ",
            ] {
                if let Some(index) = query.find(connector) {
                    query.truncate(index);
                }
            }
            for suffix in [
                " in chromium",
                " on chromium",
                " in chrome",
                " on chrome",
                " in firefox",
                " on firefox",
                " into the browser",
                " into browser",
                " in the browser",
                " in browser",
                " on youtube",
                " in youtube",
            ] {
                if let Some(index) = query.to_lowercase().rfind(suffix) {
                    query.truncate(index);
                    break;
                }
            }
            query = query
                .trim_matches(|character: char| {
                    character.is_ascii_punctuation() || character.is_whitespace()
                })
                .to_owned();
            if !query.is_empty() && query.len() <= 4096 {
                if let Some(url) = site_search_url(&query) {
                    actions.push(BrowserAction::Visit(url));
                } else if explicitly_youtube
                    || (!explicit_browser_launch
                        && last_site.is_some_and(|site| site.contains("youtube.com")))
                {
                    actions.push(BrowserAction::Visit(youtube_search_url(&query)));
                } else {
                    actions.push(BrowserAction::Search(query));
                }
            }
            if play_after_search {
                actions.push(BrowserAction::SelectResult(
                    select_result_index(prompt).unwrap_or(1),
                ));
            }
        }
    }
    if browser_context && let Some((down, pages)) = browser_scroll_request(prompt) {
        actions.push(BrowserAction::Scroll { down, pages });
    }
    if browser_context
        && let Some(index) = select_result_index(prompt)
        && !actions.iter().any(|action| {
            matches!(
                action,
                BrowserAction::SelectResult(_) | BrowserAction::SelectVideoTitle(_)
            )
        })
    {
        actions.push(BrowserAction::SelectResult(index));
    }
    if let Some(url) = explicit_url(prompt) {
        actions.push(BrowserAction::Visit(url));
    } else if let Some(url) = requested_site_url(prompt) {
        actions.push(BrowserAction::Visit(url));
    }
    if actions.is_empty() {
        return None;
    }
    let explicit_browser_launch =
        has_launch_intent(prompt) && requested_target.as_deref().is_some_and(is_browser_app);
    Some(BrowserActionPlan {
        target,
        launch_browser: explicit_browser_launch || last_browser.is_none(),
        actions,
    })
}

fn deduplicate_browser_actions(actions: Vec<BrowserAction>) -> Vec<BrowserAction> {
    let mut deduplicated = Vec::with_capacity(actions.len());
    for action in actions {
        match action {
            BrowserAction::Scroll { down, pages } => {
                if let Some(BrowserAction::Scroll {
                    down: previous_down,
                    pages: previous_pages,
                }) = deduplicated.last_mut()
                    && *previous_down == down
                {
                    *previous_pages = previous_pages.saturating_add(pages).min(20);
                } else {
                    deduplicated.push(BrowserAction::Scroll { down, pages });
                }
            }
            action => {
                if deduplicated.last() != Some(&action) {
                    deduplicated.push(action);
                }
            }
        }
    }
    deduplicated
}

fn youtube_video_title_request(prompt: &str) -> Option<String> {
    let normalized = normalize_voice_transcript(prompt);
    let markers = [
        "open the video with the title named ",
        "open video with the title named ",
        "open the video with the title ",
        "open video with the title ",
        "open the video with title named ",
        "open video with title named ",
        "open the video with title ",
        "open video with title ",
        "play the video with the title named ",
        "play video with the title named ",
        "play the video with the title ",
        "play video with the title ",
        "play the video with title named ",
        "play video with title named ",
        "open the video titled ",
        "open video titled ",
        "play the video with title ",
        "play video with title ",
        "play the short with the title ",
        "play short with the title ",
        "play the short titled ",
        "play short titled ",
        "open the short with the title ",
        "open short with the title ",
        "open the video named ",
        "open video named ",
        "play the video titled ",
        "play video titled ",
        "play the video named ",
        "play video named ",
        "open the one with ",
        "open one with ",
        "play the one with ",
        "play one with ",
        "open the one which says ",
        "open one which says ",
        "open the one that says ",
        "open one that says ",
        "play the one which says ",
        "play one which says ",
        "play the one that says ",
        "play one that says ",
        "open the video which says ",
        "open video which says ",
        "open the video that says ",
        "open video that says ",
        "play the video which says ",
        "play video which says ",
        "play the video that says ",
        "play video that says ",
        "open the video called ",
        "open video called ",
        "play the video called ",
        "play video called ",
        "click on the video saying ",
        "click the video saying ",
        "open the video saying ",
        "play the video saying ",
        "click on the video named ",
        "click the video named ",
        "click on the video titled ",
        "click the video titled ",
        "click on the video that says ",
        "click on the video which says ",
        "click on the one saying ",
        "open the one saying ",
        "play the one saying ",
    ];
    let (marker, offset) = command_marker_offset(&normalized, &markers)?;
    let mut query = normalized[offset + marker.len()..].trim().to_owned();
    for suffix in [
        " on youtube",
        " in youtube",
        " on chromium",
        " in chromium",
        " on anarc",
        " in anarc",
    ] {
        if let Some(index) = query.rfind(suffix) {
            query.truncate(index);
        }
    }
    query = query
        .trim_matches(|character: char| {
            character.is_ascii_punctuation() || character.is_whitespace()
        })
        .to_owned();
    if let Some(without_article) = query.strip_prefix("the ") {
        query = without_article.trim().to_owned();
    }
    (!query.is_empty() && query.len() <= 300).then_some(query)
}

fn site_search_url(query: &str) -> Option<String> {
    let lower = query.to_ascii_lowercase();
    let (_, site, offset) = [
        (" on reddit", "reddit"),
        (" in reddit", "reddit"),
        (" on youtube", "youtube"),
        (" in youtube", "youtube"),
        (" on google", "google"),
        (" in google", "google"),
        (" on github", "github"),
        (" in github", "github"),
    ]
    .iter()
    .filter_map(|(suffix, site)| lower.rfind(suffix).map(|offset| (*suffix, *site, offset)))
    .max_by_key(|(_, _, offset)| *offset)?;
    let search = query[..offset].trim();
    if search.is_empty() {
        return None;
    }
    let encoded = encode_query(search);
    Some(match site {
        "reddit" => format!("https://www.reddit.com/search/?q={encoded}"),
        "youtube" => youtube_search_url(search),
        "google" => format!("https://www.google.com/search?q={encoded}"),
        "github" => format!("https://github.com/search?q={encoded}"),
        _ => return None,
    })
}

fn browser_scroll_request(prompt: &str) -> Option<(bool, u8)> {
    let normalized = normalize_voice_transcript(prompt);
    let prompt = normalized.as_str();
    let markers = [
        ("scroll down", true),
        ("scroll up", false),
        ("go down", true),
        ("go up", false),
        ("move down", true),
        ("move up", false),
    ];
    let (marker, down, offset) = markers
        .iter()
        .filter_map(|(marker, down)| {
            command_marker_offset(prompt, &[*marker]).map(|(_, offset)| (*marker, *down, offset))
        })
        .min_by_key(|(_, _, offset)| *offset)?;
    let direction_offset = (down, offset + marker.len());
    let remainder = &prompt[direction_offset.1..];
    let counts = remainder
        .split_whitespace()
        .filter_map(spoken_count)
        .collect::<Vec<_>>();
    let count = if remainder.contains(" to ") || remainder.contains(" through ") {
        counts.into_iter().max().unwrap_or(1)
    } else {
        counts.into_iter().next().unwrap_or(1)
    };
    let video_count = remainder.split_whitespace().any(|word| {
        matches!(
            word.trim_matches(|c: char| !c.is_ascii_alphabetic()),
            "video" | "videos"
        )
    });
    let pages = if video_count {
        ((u16::from(count) + 4) / 5) as u8
    } else {
        count
    };
    Some((direction_offset.0, pages.clamp(1, 8)))
}

fn spoken_count(word: &str) -> Option<u8> {
    let word = word.trim_matches(|character: char| !character.is_ascii_alphanumeric());
    word.parse::<u8>().ok().or_else(|| {
        Some(match word {
            "one" => 1,
            "two" => 2,
            "three" => 3,
            "four" => 4,
            "five" => 5,
            "six" => 6,
            "seven" => 7,
            "eight" => 8,
            "nine" => 9,
            "ten" => 10,
            "eleven" => 11,
            "twelve" => 12,
            "thirteen" => 13,
            "fourteen" => 14,
            "fifteen" => 15,
            "sixteen" => 16,
            "seventeen" => 17,
            "eighteen" => 18,
            "nineteen" => 19,
            "twenty" => 20,
            _ => return None,
        })
    })
}

fn browser_search_query(prompt: &str) -> Option<String> {
    let normalized = normalize_voice_transcript(prompt);
    let prompt = normalized.as_str();
    let markers = ["search for ", "look up ", "google ", "search ", "find "];
    let (marker, offset) = command_marker_offset(prompt, &markers)?;
    let mut query = prompt[offset + marker.len()..].trim().to_owned();
    if let Some(without_about) = query.strip_prefix("about ") {
        query = without_about.trim().to_owned();
    }
    for suffix in [
        " on youtube",
        " in youtube",
        " in chromium",
        " in chrome",
        " in firefox",
    ] {
        if let Some(index) = query.to_lowercase().rfind(suffix) {
            query.truncate(index);
        }
    }
    let query = query
        .trim_matches(|character: char| {
            character.is_ascii_punctuation() || character.is_whitespace()
        })
        .to_owned();
    (!query.is_empty()).then_some(query)
}

fn select_result_index(prompt: &str) -> Option<u8> {
    let normalized = normalize_voice_transcript(prompt);
    let prompt = normalized.as_str();
    let has_action_verb = ["click", "open", "play", "select", "choose"]
        .iter()
        .any(|verb| prompt.split_whitespace().any(|word| word == *verb));
    let has_result_noun = ["result", "video", "song", "link"]
        .iter()
        .any(|noun| prompt.split_whitespace().any(|word| word == *noun));
    let has_ordinal = ["first", "1st", "second", "2nd", "third", "3rd"]
        .iter()
        .any(|ordinal| prompt.split_whitespace().any(|word| word == *ordinal));
    if !has_action_verb && !(has_result_noun && has_ordinal) {
        return None;
    }
    if prompt.contains("first") || prompt.contains("1st") {
        Some(1)
    } else if prompt.contains("second") || prompt.contains("2nd") {
        Some(2)
    } else if prompt.contains("third") || prompt.contains("3rd") {
        Some(3)
    } else {
        None
    }
}

fn youtube_search_url(query: &str) -> String {
    format!(
        "https://www.youtube.com/results?search_query={}",
        encode_query(query)
    )
}

fn encode_query(query: &str) -> String {
    query
        .bytes()
        .map(|byte| {
            if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
                (byte as char).to_string()
            } else {
                format!("%{byte:02X}")
            }
        })
        .collect::<String>()
}

fn requested_site_url(prompt: &str) -> Option<String> {
    let action_start = ["go to ", "navigate to ", "visit ", "open "]
        .iter()
        .filter_map(|marker| prompt.rfind(marker).map(|start| start + marker.len()))
        .max()?;
    let site = prompt[action_start..]
        .split(" in there")
        .next()
        .unwrap_or_default()
        .split(" in chromium")
        .next()
        .unwrap_or_default()
        .split(" in chrome")
        .next()
        .unwrap_or_default()
        .trim_matches(|character: char| {
            character.is_ascii_punctuation() || character.is_whitespace()
        })
        .split_whitespace()
        .next()?
        .trim_end_matches('.')
        .to_ascii_lowercase();
    let known_site = match site.as_str() {
        "youtube" | "youtube.com" => Some("https://www.youtube.com".to_owned()),
        "google" | "google.com" => Some("https://www.google.com".to_owned()),
        "reddit" | "reddit.com" => Some("https://www.reddit.com".to_owned()),
        "github" | "github.com" => Some("https://github.com".to_owned()),
        "chatgpt" | "chatgpt.com" => Some("https://chatgpt.com".to_owned()),
        "wikipedia" | "wikipedia.org" => Some("https://www.wikipedia.org".to_owned()),
        "spotify" | "spotify.com" => Some("https://open.spotify.com".to_owned()),
        _ => None,
    };
    known_site.or_else(|| {
        let domain = site.strip_prefix("www.").unwrap_or(&site);
        (domain.contains('.')
            && domain.split('.').all(|part| {
                !part.is_empty() && part.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
            }))
        .then(|| format!("https://{domain}"))
    })
}

fn compact_chat_response(response: &str) -> String {
    let mut words = response.split_whitespace();
    let reply = words.by_ref().take(12).collect::<Vec<_>>().join(" ");
    if words.next().is_some() {
        format!(
            "{}…",
            reply.trim_end_matches(['.', ',', ';', ':', '!', '?'])
        )
    } else {
        reply
    }
}

fn concise_action_label(value: &str) -> String {
    let label = value
        .strip_prefix("https://")
        .or_else(|| value.strip_prefix("http://"))
        .unwrap_or(value);
    let label = label.split('/').next().unwrap_or(label);
    label.chars().take(32).collect()
}

fn explicit_url(prompt: &str) -> Option<String> {
    let words: Vec<String> = prompt
        .split_whitespace()
        .map(|word| {
            word.trim_matches(|character: char| {
                matches!(character, ')' | ']' | '}' | ',' | '.' | ';' | '!' | '?')
            })
            .to_owned()
        })
        .collect();
    let direct = words
        .iter()
        .any(|word| matches!(word.as_str(), "open" | "visit" | "go" | "navigate"));
    if !direct {
        return None;
    }
    words
        .into_iter()
        .find(|word| safe_url(word))
        .map(|word| word.trim_end_matches(['.', ',', ';', '!', '?']).to_owned())
}

fn normalize_voice_transcript(prompt: &str) -> String {
    let mut normalized = prompt.to_lowercase();
    for (heard, intended) in [
        ("an arc", "anarc"),
        ("an ark", "anarc"),
        ("t 3 code", "t3 code"),
        ("t three code", "t3 code"),
        ("t 3", "t3"),
        ("t three", "t3"),
        ("this court", "discord"),
        ("this cord", "discord"),
        ("the card", "discord"),
        ("this code", "discord"),
        ("the score", "discord"),
        ("the scord", "discord"),
        ("dis chord", "discord"),
        ("what's up", "whatsapp"),
        ("whats up", "whatsapp"),
        ("what is app", "whatsapp"),
        ("whats app", "whatsapp"),
        ("what sapp", "whatsapp"),
        ("water app", "whatsapp"),
        ("wide app", "whatsapp"),
        ("wats app", "whatsapp"),
        ("fire fox", "firefox"),
        ("visual studio coat", "visual studio code"),
        ("open the score", "open discord"),
        ("launch the score", "launch discord"),
        (
            "search for and share in song",
            "search for songs and play the first song",
        ),
        (
            "you put a vigna chat on what's up",
            "open avinya chat on whatsapp",
        ),
        ("open his chart", "open his chat"),
        ("open his jar", "open his chat"),
        ("open her chart", "open her chat"),
        ("open her jar", "open her chat"),
        ("open their jar", "open their chat"),
        ("open the jar", "open the chat"),
        ("open the chat by ", "open the chat with "),
        ("open chat by ", "open chat with "),
        (
            "open the chart with the round on whatsapp",
            "open chat with rahul on whatsapp",
        ),
        ("open a chart with ", "open a chat with "),
        ("open the chart with ", "open the chat with "),
        ("open chart with ", "open chat with "),
        ("open the conversation by ", "open the conversation with "),
        ("open conversation by ", "open conversation with "),
    ] {
        normalized = normalized.replace(heard, intended);
    }
    normalized
}

fn has_launch_intent(prompt: &str) -> bool {
    let lowered = prompt.to_lowercase();
    let words: Vec<&str> = lowered
        .split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .collect();
    let has_verb = ["open", "launch", "start", "run", "focus"]
        .iter()
        .any(|verb| words.contains(verb))
        || ["go back to", "switch to", "bring up"]
            .iter()
            .any(|phrase| lowered.contains(phrase));
    has_verb
        && !["how to", "how do i", "how can i", "tell me how", "steps to"]
            .iter()
            .any(|phrase| lowered.contains(phrase))
}

fn safe_url(url: &str) -> bool {
    (url.starts_with("https://") || url.starts_with("http://"))
        && url.len() <= 2048
        && !url.chars().any(char::is_whitespace)
        && url[if url.starts_with("https://") { 8 } else { 7 }..].contains('.')
}

fn valid_action_argv(label: &str, argv: &[String]) -> bool {
    if let Some(allowed) = app_argv(label) {
        return argv == allowed;
    }
    argv.len() == 2 && argv[0] == "chromium" && argv[1] == label && safe_url(label)
}

#[cfg(test)]
mod tests {
    use super::{
        BrowserAction, CactusProposal, app_argv, app_message_request,
        app_message_request_with_context, app_named_after_action, app_search_request,
        available_tools, browser_action_plan, clean_contact_name, compact_chat_response,
        deduplicate_browser_actions, explicit_launch_targets, explicit_url, fuzzy_app_candidates,
        has_launch_intent, is_close_request, is_incomplete_app_message_request,
        is_open_recent_app_result, is_recent_whatsapp_contact_followup, launch_argv,
        looks_like_action_request, looks_like_video_link, matching_ui_element,
        normalize_voice_transcript, parse_cactus_proposals, requested_site_url, safe_url,
        select_result_index, site_hint, ui_click_request, valid_action_argv, validate_model_path,
    };
    use std::fs;
    use std::path::PathBuf;

    #[test]
    fn voice_log_regressions_are_handled() {
        assert_eq!(
            normalize_voice_transcript("Can you open an arc"),
            "can you open anarc"
        );
        assert_eq!(
            normalize_voice_transcript("I said, Open an ark"),
            "i said, open anarc"
        );
        assert!(!is_close_request(
            "I didn't even close this for it. It's not able to recognize which apps to open."
        ));
        assert!(is_close_request("Close Discord."));
        let anarc_targets =
            explicit_launch_targets(&normalize_voice_transcript("Can you open an arc"));
        assert!(
            anarc_targets
                .iter()
                .any(|(label, _)| label.eq_ignore_ascii_case("anarc"))
        );
        assert!(!super::proposal_matches_prompt(
            "can you open t3",
            "Discord"
        ));
        assert!(super::proposal_matches_prompt(
            "can you open discord",
            "Discord"
        ));
        assert_eq!(
            super::type_text_request("Can you type Hello World?"),
            Some(("hello world".to_owned(), false))
        );
        assert_eq!(
            super::type_text_request("I said type on the input hello world."),
            Some(("hello world".to_owned(), true))
        );
        assert_eq!(
            super::type_request_launch_target("Open Chromium and type hello into the input"),
            Some("Chromium".to_owned())
        );
        let input_snapshot: ctl::Snapshot = serde_json::from_value(serde_json::json!({
            "window": "cdp:9222:example.com",
            "more": false,
            "diff": null,
            "elements": [
                { "ref": "search", "role": "inp", "name": "Search", "focused": false, "secret": false },
                { "ref": "message", "role": "inp", "name": "Type a message", "focused": true, "secret": false }
            ]
        }))
        .unwrap();
        assert_eq!(
            super::focused_or_unique_input_ref(&input_snapshot),
            Some("message".to_owned())
        );
        assert!(is_recent_whatsapp_contact_followup(
            "Can you open the chat with Girard?",
            Some("WhatsApp"),
            &["WhatsApp (chrome-web.whatsapp.com)".to_owned()],
            "chirag",
        ));
        assert!(is_recent_whatsapp_contact_followup(
            "I said open the chat with the chirag.",
            Some("WhatsApp"),
            &["WhatsApp (chrome-web.whatsapp.com)".to_owned()],
            "chirag",
        ));
        assert_eq!(super::compositor_target("T3 Code"), "com.t3tools.T3Code");
        let anarc_yt = browser_action_plan("open YouTube inside Anarc", None, None).unwrap();
        assert_eq!(anarc_yt.target, "Anarc");
        assert_eq!(
            anarc_yt.actions,
            vec![BrowserAction::Visit("https://www.youtube.com".to_owned())]
        );
        assert!(super::is_browser_context(Some("Anarc"), None));
        assert_eq!(
            super::youtube_video_title_request(
                "Uh can you click on the video saying GDS6 and Scratch"
            ),
            Some("gds6 and scratch".to_owned())
        );
        let snap: ctl::Snapshot = serde_json::from_value(serde_json::json!({
            "window": "cdp:9222:web.whatsapp.com",
            "more": false,
            "diff": null,
            "elements": [
                { "ref": "e1", "role": "item", "name": "Chats", "focused": false, "secret": false },
                { "ref": "e2", "role": "item", "name": "Alice Smith 10:22 am https://example.com", "focused": false, "secret": false },
                { "ref": "e3", "role": "item", "name": "Messages", "focused": false, "secret": false },
                { "ref": "e4", "role": "item", "name": "Group Chat 02/12/2026 ask alice later", "focused": false, "secret": false }
            ]
        }))
        .unwrap();
        assert_eq!(
            super::matching_app_contact(&snap, "alice"),
            Some("e2".to_owned())
        );
    }

    #[test]
    fn complex_and_batched_tasks_parse_cleanly() {
        let chart_transcript = normalize_voice_transcript(
            "Open a chart with Rahul on WhatsApp and say I'm working on porn",
        );
        assert_eq!(
            chart_transcript,
            "open a chat with rahul on whatsapp and say i'm working on porn"
        );
        assert_eq!(
            app_message_request_with_context(&chart_transcript, None, &[], None),
            Some((
                "WhatsApp".to_owned(),
                "rahul".to_owned(),
                "i'm working on porn".to_owned()
            ))
        );
        // Batched WhatsApp commands (using allowed chat "rahul")
        assert_eq!(
            app_message_request_with_context(
                "Can you open WhatsApp and go to Rahul and send a message of hi?",
                None,
                &[],
                None,
            ),
            Some(("WhatsApp".to_owned(), "rahul".to_owned(), "hi".to_owned()))
        );
        assert_eq!(
            app_message_request_with_context(
                "open whatsapp and go to rahuls chat and send him a message of hi",
                None,
                &[],
                None,
            ),
            Some(("WhatsApp".to_owned(), "rahul".to_owned(), "hi".to_owned()))
        );
        assert_eq!(
            app_message_request_with_context(
                "go to rahul and send hi",
                Some("WhatsApp"),
                &["WhatsApp (chrome-web.whatsapp.com)".to_owned()],
                None,
            ),
            Some(("WhatsApp".to_owned(), "rahul".to_owned(), "hi".to_owned()))
        );
        assert_eq!(
            app_message_request_with_context(
                "send a message of hi to rahul",
                Some("WhatsApp"),
                &["WhatsApp (chrome-web.whatsapp.com)".to_owned()],
                None,
            ),
            Some(("WhatsApp".to_owned(), "rahul".to_owned(), "hi".to_owned()))
        );
        assert_eq!(
            app_message_request_with_context(
                "Send a message to him saying hello, how are you?",
                Some("WhatsApp"),
                &[],
                Some("pabble"),
            ),
            Some((
                "WhatsApp".to_owned(),
                "pabble".to_owned(),
                "hello, how are you".to_owned()
            ))
        );
        assert_eq!(
            app_search_request(
                "open the chat with rahul",
                Some("WhatsApp"),
                &["WhatsApp (chrome-web.whatsapp.com)".to_owned()],
            ),
            Some(("WhatsApp".to_owned(), "rahul".to_owned()))
        );

        // WhatsApp contact list prefers Chats header over Messages preview mentioning Rahul
        let rahul_snap: ctl::Snapshot = serde_json::from_value(serde_json::json!({
            "window": "cdp:9222:web.whatsapp.com",
            "more": false,
            "diff": null,
            "elements": [
                { "ref": "c0", "role": "item", "name": "Chats", "focused": false, "secret": false },
                { "ref": "c1", "role": "item", "name": "Rahul 10:15 am Hey", "focused": false, "secret": false },
                { "ref": "m0", "role": "item", "name": "Messages", "focused": false, "secret": false },
                { "ref": "m1", "role": "item", "name": "Group Chat 09:00 am ask rahul about the build", "focused": false, "secret": false }
            ]
        }))
        .unwrap();
        assert_eq!(
            super::matching_app_contact(&rahul_snap, "rahul"),
            Some("c1".to_owned())
        );

        let ambiguous_whatsapp_results: ctl::Snapshot = serde_json::from_value(serde_json::json!({
            "window": "cdp:9222:web.whatsapp.com",
            "more": false,
            "diff": null,
            "elements": [
                { "ref": "c0", "role": "item", "name": "Chats", "focused": false, "secret": false },
                { "ref": "g1", "role": "item", "name": "OS Group 10:14 am Rahul asked about access", "focused": false, "secret": false },
                { "ref": "g2", "role": "item", "name": "Rahul Study Group 10:15 am Meeting moved", "focused": false, "secret": false },
                { "ref": "c1", "role": "item", "name": "Rahul Sharma 10:16 am Hello", "focused": false, "secret": false },
                { "ref": "m0", "role": "item", "name": "Messages", "focused": false, "secret": false },
                { "ref": "m1", "role": "item", "name": "Rahul 10:17 am Message mentioning Rahul", "focused": false, "secret": false }
            ]
        }))
        .unwrap();
        assert_eq!(
            super::matching_app_contact(&ambiguous_whatsapp_results, "rahul"),
            Some("c1".to_owned()),
            "a group title or message preview mentioning Rahul must not outrank Rahul's own chat"
        );
        let group_only_results: ctl::Snapshot = serde_json::from_value(serde_json::json!({
            "window": "cdp:9222:web.whatsapp.com",
            "more": false,
            "diff": null,
            "elements": [
                { "ref": "c0", "role": "item", "name": "Chats", "focused": false, "secret": false },
                { "ref": "g1", "role": "item", "name": "OS Group 10:14 am Rahul asked about access", "focused": false, "secret": false }
            ]
        }))
        .unwrap();
        assert_eq!(
            super::matching_app_contact(&group_only_results, "rahul"),
            None,
            "do not open a group just because its message preview mentions Rahul"
        );

        // Typing requests & non-action guard
        assert_eq!(
            super::type_text_request("type hello into the search box"),
            Some(("hello".to_owned(), true))
        );
        assert_eq!(
            super::type_text_request("what type of phone is that?"),
            None
        );

        // Close request guards
        assert!(is_close_request(&normalize_voice_transcript(
            "Close what's up"
        )));
        assert_eq!(
            app_named_after_action(&normalize_voice_transcript("Close what's up"), &["close"]),
            Some("WhatsApp".to_owned())
        );
        assert!(!is_close_request("I didn't close Discord yet"));

        // YouTube title variants & Anarc browser plans
        assert_eq!(
            super::youtube_video_title_request("Open the video named Rust in 100 Seconds"),
            Some("rust in 100 seconds".to_owned())
        );
        for (spoken, expected) in [
            (
                "Uh play the video with the title Design YouTube.",
                "design youtube",
            ),
            (
                "I said play the video with the title named Design YouTube",
                "design youtube",
            ),
            (
                "Play the video with title named Design YouTube",
                "design youtube",
            ),
        ] {
            assert_eq!(
                super::youtube_video_title_request(spoken),
                Some(expected.to_owned()),
                "spoken form: {spoken}"
            );
            let plan = browser_action_plan(
                spoken,
                Some("Chromium"),
                Some("https://www.youtube.com/results?search_query=system%20design"),
            )
            .expect("title selection should be a browser action");
            assert_eq!(
                plan.actions,
                vec![BrowserAction::SelectVideoTitle(expected.to_owned())],
                "spoken form: {spoken}"
            );
        }
        let anarc_plan =
            browser_action_plan("Uh can you open YouTube?", Some("Anarc"), None).unwrap();
        assert_eq!(anarc_plan.target, "Anarc");
        assert_eq!(
            anarc_plan.actions,
            vec![BrowserAction::Visit("https://www.youtube.com".to_owned())]
        );
        let t3_targets = explicit_launch_targets(&normalize_voice_transcript("Open T3 code"));
        assert_eq!(
            t3_targets
                .iter()
                .map(|(label, _)| label.as_str())
                .collect::<Vec<_>>(),
            vec!["T3 Code"]
        );
        assert!(has_launch_intent("Can you go back to T3?"));
        assert_eq!(
            normalize_voice_transcript("Open his jar."),
            "open his chat."
        );
        assert!(is_open_recent_app_result("Open his jar.", Some("WhatsApp")));
    }

    #[test]
    #[ignore = "Live desktop end-to-end test; opens apps and sends a test message to Rahul"]
    fn live_e2e_desktop_and_whatsapp_rahul() {
        crate::voice::init_run_log();
        let mut stack = super::LocalStack::load().expect("LocalStack::load failed");
        let commands = [
            "Open Discord",
            "Close Discord",
            "Open T3 code",
            "Uh can you open Chromium and go to YouTube?",
            "Scroll down 5 videos",
            "Close Chromium",
            "Open Anarc",
            "Open YouTube inside Anarc",
            "Can you open WhatsApp and go to Rahul and send a message of hi?",
            "Close WhatsApp",
        ];
        let mut failures = Vec::new();
        for cmd in commands {
            let started = std::time::Instant::now();
            let result = stack.handle(cmd);
            let elapsed_ms = started.elapsed().as_millis();
            println!("[LIVE {elapsed_ms}ms] {cmd:?} => {result:?}");
            if let Err(err) = result {
                failures.push(format!("{cmd:?}: {err}"));
            }
            std::thread::sleep(std::time::Duration::from_millis(600));
        }
        assert!(
            failures.is_empty(),
            "live E2E failures:\n{}",
            failures.join("\n")
        );
    }

    #[test]
    fn app_launch_targets_are_limited_to_known_apps() {
        assert_eq!(app_argv("Firefox"), Some(vec!["firefox".to_owned()]));
        assert_eq!(app_argv("Google Chrome"), Some(vec!["chromium".to_owned()]));
        assert_eq!(app_argv("VS Code"), Some(vec!["code".to_owned()]));
        assert_eq!(
            app_argv("WhatsApp"),
            Some(vec!["gtk-launch".to_owned(), "Whatsapp".to_owned()])
        );
        assert_eq!(app_argv("shell; rm -rf /"), None);
    }

    #[test]
    fn selected_model_must_be_an_existing_gguf_file() {
        let file =
            std::env::temp_dir().join(format!("pern-model-path-test-{}.gguf", std::process::id()));
        fs::write(&file, b"test model file").expect("create temporary model file");
        assert!(validate_model_path(&file).is_ok());
        let _ = fs::remove_file(&file);

        let wrong_extension = PathBuf::from("missing-model.bin");
        assert!(validate_model_path(&wrong_extension).is_err());
        let missing_gguf = PathBuf::from("missing-model.gguf");
        assert!(validate_model_path(&missing_gguf).is_err());
    }

    #[test]
    fn direct_app_requests_run_without_confirmation_and_can_target_multiple_apps() {
        assert_eq!(
            explicit_launch_targets("hello can you open discord"),
            vec![("Discord".to_owned(), vec!["discord".to_owned()])]
        );
        assert_eq!(
            explicit_launch_targets("Please launch Firefox and VS Code"),
            vec![
                ("Firefox".to_owned(), vec!["firefox".to_owned()]),
                ("VS Code".to_owned(), vec!["code".to_owned()])
            ]
        );
        assert!(explicit_launch_targets("How can I open Discord?").is_empty());
        assert!(explicit_launch_targets("Can you tell me about Discord?").is_empty());
        assert_eq!(
            explicit_launch_targets(&normalize_voice_transcript(
                "Can you open what's up really quick?"
            )),
            vec![(
                "WhatsApp".to_owned(),
                vec!["gtk-launch".to_owned(), "Whatsapp".to_owned()]
            )]
        );
    }

    #[test]
    fn cactus_function_calls_parse_as_a_multi_action_request() {
        let proposals = parse_cactus_proposals(&serde_json::json!({
            "function_calls": [
                {"name": "open_application", "arguments": {"application": "Discord"}},
                {"name": "open_url", "arguments": {"url": "https://example.com"}}
            ]
        }))
        .expect("parse Cactus function calls");
        assert!(
            matches!(proposals[0], CactusProposal::OpenApplication(ref app) if app == "Discord")
        );
        assert!(
            matches!(proposals[1], CactusProposal::OpenUrl(ref url) if url == "https://example.com")
        );
        let actions = parse_cactus_proposals(&serde_json::json!({
            "function_calls": [
                { "name": "scroll_browser", "arguments": { "direction": "down", "pages": 2 } },
                { "name": "select_browser_result", "arguments": { "index": 2 } },
                { "name": "search_in_app", "arguments": { "application": "WhatsApp", "query": "Avinya" } }
            ]
        }))
        .expect("parse contextual action tools");
        assert!(matches!(
            actions[0],
            CactusProposal::BrowserScroll {
                down: true,
                pages: 2
            }
        ));
        assert!(matches!(actions[1], CactusProposal::BrowserSelectResult(2)));
        assert!(matches!(
            actions[2],
            CactusProposal::AppSearch { ref application, ref query }
                if application == "WhatsApp" && query == "Avinya"
        ));
        let messages = parse_cactus_proposals(&serde_json::json!({
            "function_calls": [{
                "name": "send_message_in_app",
                "arguments": {
                    "application": "WhatsApp",
                    "recipient": "Rahul",
                    "message": "hello"
                }
            }]
        }))
        .expect("parse app message function call");
        assert!(matches!(
            &messages[0],
            CactusProposal::AppMessage { application, recipient, message }
                if application == "WhatsApp" && recipient == "Rahul" && message == "hello"
        ));
        let click = parse_cactus_proposals(&serde_json::json!({
            "function_calls": [{
                "name": "click_visible_element",
                "arguments": { "label": "New Chat" }
            }]
        }))
        .expect("parse visible-element click");
        assert!(matches!(
            &click[0],
            CactusProposal::UiClickElement(label) if label == "New Chat"
        ));
    }

    #[test]
    fn url_actions_are_restricted_to_http_urls() {
        assert_eq!(
            explicit_url("open https://example.com/hello"),
            Some("https://example.com/hello".to_owned())
        );
        assert!(safe_url("https://example.com"));
        assert!(!safe_url("file:///etc/passwd"));
        assert!(!valid_action_argv(
            "shell",
            &["sh".to_owned(), "-c".to_owned()]
        ));
    }

    #[test]
    fn common_voice_misrecognitions_still_route_to_the_requested_app() {
        for heard in [
            "open this court",
            "open this cord",
            "open the score",
            "open the card",
            "launch dis chord",
        ] {
            let normalized = normalize_voice_transcript(heard);
            assert_eq!(
                explicit_launch_targets(&normalized),
                vec![("Discord".to_owned(), vec!["discord".to_owned()])],
                "transcript: {heard}"
            );
        }
        assert!(has_launch_intent("open the card"));
        let fuzzy = fuzzy_app_candidates("please open disord");
        assert_eq!(
            fuzzy.first().map(|(label, _, _)| label.as_str()),
            Some("Discord")
        );
        let fuzzy_whatsapp = fuzzy_app_candidates("please open whatsap");
        assert_eq!(
            fuzzy_whatsapp.first().map(|(label, _, _)| label.as_str()),
            Some("WhatsApp")
        );
    }

    #[test]
    fn incomplete_speech_fragments_do_not_reach_chat() {
        assert!(super::is_incomplete_voice_fragment("The"));
        assert!(super::is_incomplete_voice_fragment("and..."));
        assert!(!super::is_incomplete_voice_fragment("Hi"));
        assert!(!super::is_incomplete_voice_fragment("Open WhatsApp"));
    }

    #[test]
    fn whatsapp_message_send_replaces_any_existing_draft_text() {
        let steps = super::whatsapp_send_message_steps("composer".to_owned(), "hello");
        assert!(matches!(
            steps.first(),
            Some(ctl::ActionStep::Click { r#ref }) if r#ref == "composer"
        ));
        assert!(matches!(
            steps.get(1),
            Some(ctl::ActionStep::Key { chord }) if chord == "CTRL+A"
        ));
        assert!(matches!(
            steps.get(2),
            Some(ctl::ActionStep::Key { chord }) if chord == "BACKSPACE"
        ));
        assert!(matches!(
            steps.get(3),
            Some(ctl::ActionStep::TypeText { text }) if text == "hello"
        ));
        assert!(matches!(
            steps.get(4),
            Some(ctl::ActionStep::Key { chord }) if chord == "ENTER"
        ));
    }

    #[test]
    fn browser_voice_plans_support_launch_search_and_navigation_sequences() {
        assert!(is_close_request("close it"));
        let search = browser_action_plan("search for weather in chromium", None, None).unwrap();
        assert_eq!(search.target, "Chromium");
        assert_eq!(
            search.actions,
            vec![BrowserAction::Search("weather".to_owned())]
        );
        let chained = browser_action_plan(
            "open Chromium and search for YouTube and go to Reddit",
            None,
            None,
        )
        .unwrap();
        assert!(chained.launch_browser);
        assert_eq!(
            chained.actions,
            vec![
                BrowserAction::Search("youtube".to_owned()),
                BrowserAction::Visit("https://www.reddit.com".to_owned())
            ]
        );
        let explicit_chrome_search = browser_action_plan(
            "Open Chromium and Search for Python",
            None,
            Some("https://www.youtube.com"),
        )
        .unwrap();
        assert_eq!(
            explicit_chrome_search.actions,
            vec![BrowserAction::Search("python".to_owned())]
        );
        let chained_link = browser_action_plan(
            "Open Chromium, search for Python, then open the first result",
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            chained_link.actions,
            vec![
                BrowserAction::Search("python".to_owned()),
                BrowserAction::SelectResult(1)
            ]
        );
        let navigate =
            browser_action_plan("open YouTube in there", Some("Chromium"), None).unwrap();
        assert!(!navigate.launch_browser);
        assert_eq!(
            navigate.actions,
            vec![BrowserAction::Visit("https://www.youtube.com".to_owned())]
        );
        assert!(
            browser_action_plan("type a message in WhatsApp", Some("WhatsApp"), None).is_none()
        );
        let youtube_search = browser_action_plan(
            "search family friendly on YouTube",
            Some("Chromium"),
            Some("https://www.youtube.com"),
        )
        .unwrap();
        assert!(!youtube_search.launch_browser);
        assert_eq!(
            youtube_search.actions,
            vec![BrowserAction::Visit(
                "https://www.youtube.com/results?search_query=family%20friendly".to_owned()
            )]
        );
        let play = browser_action_plan(
            "search for songs on YouTube and play the first song",
            Some("Chromium"),
            Some("https://www.youtube.com"),
        )
        .unwrap();
        assert_eq!(
            play.actions,
            vec![
                BrowserAction::Visit(
                    "https://www.youtube.com/results?search_query=songs".to_owned()
                ),
                BrowserAction::SelectResult(1),
            ]
        );
        let voice_corrected = browser_action_plan(
            "Open Chromium and search for and share in song",
            None,
            Some("https://www.youtube.com"),
        )
        .unwrap();
        assert_eq!(
            voice_corrected.actions,
            vec![
                BrowserAction::Search("songs".to_owned()),
                BrowserAction::SelectResult(1)
            ]
        );
        let scroll = browser_action_plan("scroll down 3 times", Some("Chromium"), None).unwrap();
        assert_eq!(
            scroll.actions,
            vec![BrowserAction::Scroll {
                down: true,
                pages: 3
            }]
        );
        assert_eq!(
            deduplicate_browser_actions(vec![
                BrowserAction::Search("weather".to_owned()),
                BrowserAction::Search("weather".to_owned()),
                BrowserAction::Scroll {
                    down: true,
                    pages: 1,
                },
                BrowserAction::Scroll {
                    down: true,
                    pages: 1,
                },
                BrowserAction::SelectResult(3),
                BrowserAction::SelectResult(3),
            ]),
            vec![
                BrowserAction::Search("weather".to_owned()),
                BrowserAction::Scroll {
                    down: true,
                    pages: 2,
                },
                BrowserAction::SelectResult(3),
            ]
        );
        let second_result =
            browser_action_plan("click the second song", Some("Chromium"), Some("youtube"))
                .unwrap();
        assert_eq!(second_result.actions, vec![BrowserAction::SelectResult(2)]);
        assert_eq!(select_result_index("Please a second video"), Some(2));
        assert!(browser_action_plan("search for Avinya", Some("Discord"), None).is_none());
        let explicit_youtube =
            browser_action_plan("search family friendly on YouTube", None, None).unwrap();
        assert_eq!(explicit_youtube.actions, youtube_search.actions);
        assert_eq!(
            app_search_request("search for Girag", Some("WhatsApp"), &[]),
            Some(("WhatsApp".to_owned(), "girag".to_owned()))
        );
        assert_eq!(
            app_search_request("go to Rahul Shadd", Some("WhatsApp"), &[]),
            Some(("WhatsApp".to_owned(), "rahul shadd".to_owned()))
        );
        assert_eq!(
            app_search_request("open Avenia", Some("WhatsApp"), &[]),
            Some(("WhatsApp".to_owned(), "avenia".to_owned()))
        );
        assert_eq!(
            app_search_request(
                "I said open the chart with the round on what's up",
                None,
                &[]
            ),
            Some(("WhatsApp".to_owned(), "rahul".to_owned()))
        );
        assert_eq!(app_search_request("open WhatsApp", None, &[]), None);
        assert_eq!(
            app_message_request("And a message to Rahul on WhatsApp saying hello", None, &[]),
            Some((
                "WhatsApp".to_owned(),
                "rahul".to_owned(),
                "hello".to_owned()
            ))
        );
        assert_eq!(
            app_message_request(
                "Open WhatsApp and ask Rahul what is he doing right now",
                None,
                &[]
            ),
            Some((
                "WhatsApp".to_owned(),
                "rahul".to_owned(),
                "What are you doing right now?".to_owned()
            ))
        );
        assert_eq!(
            app_message_request("Ask Rahul how is he doing right now", Some("WhatsApp"), &[]),
            Some((
                "WhatsApp".to_owned(),
                "rahul".to_owned(),
                "How are you doing right now?".to_owned()
            ))
        );
        assert_eq!(
            app_message_request("Ask Rahul if he is free today", Some("WhatsApp"), &[]),
            Some((
                "WhatsApp".to_owned(),
                "rahul".to_owned(),
                "Are you free today?".to_owned()
            ))
        );
        assert_eq!(
            app_message_request(
                "He said go to WhatsApp and open Rahul's chat and ask him how he is doing",
                None,
                &[]
            ),
            Some((
                "WhatsApp".to_owned(),
                "rahul".to_owned(),
                "How are you doing?".to_owned()
            ))
        );
        assert_eq!(
            app_message_request(
                "He so can you open WhatsApp and ask Rahul how he is he doing right now",
                None,
                &[]
            ),
            Some((
                "WhatsApp".to_owned(),
                "rahul".to_owned(),
                "How are you doing right now?".to_owned()
            ))
        );
        assert!(is_incomplete_app_message_request(
            "Open WhatsApp and ask Rahul",
            None,
            &[]
        ));
        assert_eq!(clean_contact_name("rahuls chat"), "rahul");
        assert_eq!(clean_contact_name("rahul's chat on WhatsApp"), "rahul");
        assert_eq!(
            app_search_request("go to rahuls chat", Some("WhatsApp"), &[]),
            Some(("WhatsApp".to_owned(), "rahul".to_owned()))
        );
        assert_eq!(
            app_search_request("open whatsapp and go to rahuls chat", None, &[]),
            Some(("WhatsApp".to_owned(), "rahul".to_owned()))
        );
        assert_eq!(
            app_message_request(
                "hey can you open whatsapp and go to rahuls chat and send him a message of hi",
                None,
                &[]
            ),
            Some(("WhatsApp".to_owned(), "rahul".to_owned(), "hi".to_owned()))
        );
        assert_eq!(
            app_message_request_with_context(
                "send him a message of hi",
                Some("WhatsApp"),
                &[],
                Some("rahul")
            ),
            Some(("WhatsApp".to_owned(), "rahul".to_owned(), "hi".to_owned()))
        );
        assert_eq!(
            app_message_request_with_context(
                "send her a message saying hello",
                Some("WhatsApp"),
                &[],
                Some("rahul")
            ),
            Some((
                "WhatsApp".to_owned(),
                "rahul".to_owned(),
                "hello".to_owned()
            ))
        );
        assert!(looks_like_video_link(
            "SHE GOT REJECTED BY AN ARAB BILLIONAIRE!!! 4 minutes, 28 seconds"
        ));
        assert!(looks_like_video_link("KHUSHKHABRI DI PARTY 19 minutes"));
        assert!(looks_like_video_link("Some video 4:28"));
        assert!(!looks_like_video_link(
            "Eggchan @Eggchanofficial•99 subscribers"
        ));
        assert!(!looks_like_video_link("Go to channel Sharan Nair"));
        assert_eq!(
            site_hint("https://www.youtube.com/results?search_query=songs"),
            Some("youtube.com".to_owned())
        );
        assert_eq!(
            site_hint("https://web.whatsapp.com/"),
            Some("web.whatsapp.com".to_owned())
        );
        assert_eq!(
            launch_argv("Chromium"),
            Some(vec![
                "chromium".to_owned(),
                "--remote-debugging-port=9222".to_owned()
            ])
        );
        assert_eq!(
            launch_argv("Google Chrome"),
            Some(vec![
                "chromium".to_owned(),
                "--remote-debugging-port=9222".to_owned()
            ])
        );
        assert_eq!(
            launch_argv("WhatsApp"),
            Some(vec![
                "chromium".to_owned(),
                "--remote-debugging-port=9222".to_owned(),
                "--app=https://web.whatsapp.com/".to_owned()
            ])
        );
        assert_eq!(launch_argv("Firefox"), Some(vec!["firefox".to_owned()]));
        assert!(is_open_recent_app_result(
            "Open his chart",
            Some("WhatsApp")
        ));
        assert!(is_recent_whatsapp_contact_followup(
            "open Rahuls chat",
            Some("WhatsApp"),
            &[],
            "rahul"
        ));
        assert!(is_recent_whatsapp_contact_followup(
            "I said open Raoul Chag",
            Some("WhatsApp"),
            &[],
            "rahul"
        ));
        assert!(!is_recent_whatsapp_contact_followup(
            "search for Avinya",
            Some("WhatsApp"),
            &[],
            "rahul"
        ));
        assert_eq!(
            app_search_request(
                "search for Avinya",
                None,
                &["Avinya chat — WhatsApp".to_owned()]
            ),
            Some(("WhatsApp".to_owned(), "avinya".to_owned()))
        );
        assert_eq!(
            app_search_request(
                "search for Avinya",
                Some("Chromium"),
                &["WhatsApp".to_owned()]
            ),
            None,
            "an open WhatsApp window must not steal a search from the active browser"
        );
        assert_eq!(
            app_named_after_action(
                "close Chromium and open WhatsApp",
                &["close", "quit", "exit"]
            )
            .as_deref(),
            Some("Chromium")
        );
        assert_eq!(
            app_named_after_action(
                "close Chromium and open WhatsApp",
                &["open", "launch", "start"]
            )
            .as_deref(),
            Some("WhatsApp")
        );
    }

    #[test]
    fn browser_navigation_accepts_spoken_generic_domains() {
        assert_eq!(
            requested_site_url("open example.org in there").as_deref(),
            Some("https://example.org")
        );
        assert_eq!(
            requested_site_url("go to docs.example.com").as_deref(),
            Some("https://docs.example.com")
        );
        assert_eq!(requested_site_url("open not-a-domain"), None);
    }

    #[test]
    fn runtime_tool_catalog_tracks_open_app_context() {
        let whatsapp = available_tools(None, None, &["WhatsApp — Chromium".to_owned()]);
        assert!(whatsapp.contains(&"whatsapp_search_contact_or_chat"));
        assert!(whatsapp.contains(&"whatsapp_send_message"));
        assert!(!whatsapp.contains(&"browser_search"));

        let youtube = available_tools(Some("Chromium"), Some("https://www.youtube.com"), &[]);
        assert!(youtube.contains(&"browser_search"));
        assert!(youtube.contains(&"browser_scroll_up_down"));
        assert!(youtube.contains(&"browser_open_numbered_result"));
        assert!(youtube.contains(&"click_visible_element"));
        let anarc = available_tools(Some("Anarc"), None, &[]);
        assert!(anarc.contains(&"click_visible_element"));
    }

    #[test]
    fn visible_ui_clicks_parse_new_chat_and_match_accessible_controls() {
        assert_eq!(
            ui_click_request("Open Anarc and then open a new chat."),
            Some("new chat".to_owned())
        );
        assert_eq!(
            ui_click_request("Open a new chart"),
            Some("new chat".to_owned())
        );
        assert_eq!(
            ui_click_request("Click the New Chat button in Anarc"),
            Some("new chat".to_owned())
        );

        let snapshot: ctl::Snapshot = serde_json::from_value(serde_json::json!({
            "window": "Anarc",
            "more": false,
            "diff": null,
            "elements": [
                { "ref": "new-chat", "role": "btn", "name": "New Chat", "focused": false, "secret": false },
                { "ref": "agent", "role": "btn", "name": "Agents", "focused": false, "secret": false }
            ]
        }))
        .unwrap();
        assert_eq!(
            matching_ui_element(&snapshot, "new chat"),
            Some(("new-chat".to_owned(), "New Chat".to_owned()))
        );

        let ambiguous: ctl::Snapshot = serde_json::from_value(serde_json::json!({
            "window": "Anarc",
            "more": false,
            "diff": null,
            "elements": [
                { "ref": "new-chat-1", "role": "btn", "name": "New Chat", "focused": false, "secret": false },
                { "ref": "new-chat-2", "role": "link", "name": "New Chat", "focused": false, "secret": false }
            ]
        }))
        .unwrap();
        assert_eq!(matching_ui_element(&ambiguous, "new chat"), None);
    }

    #[test]
    fn non_action_chat_does_not_get_misclassified_as_a_desktop_command() {
        assert!(!looks_like_action_request(
            "go ahead and watch how I interact with this thing and see what it is lacking"
        ));
        assert!(looks_like_action_request("search for songs on YouTube"));
        assert_eq!(
            compact_chat_response(
                "one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
            ),
            "one two three four five six seven eight nine ten eleven twelve…"
        );
    }
}
