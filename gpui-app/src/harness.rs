use serde_json::{Value, json};
use std::env;
use std::fs;
use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MODEL_CACHE_TTL_SECS: u64 = 6 * 60 * 60;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HarnessKind {
    Antigravity,
    Codex,
    OpenCode,
    Local,
}

impl HarnessKind {
    pub fn id(self) -> &'static str {
        match self {
            Self::Antigravity => "antigravity",
            Self::Codex => "codex",
            Self::OpenCode => "opencode",
            Self::Local => "local",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        match id {
            "antigravity" => Some(Self::Antigravity),
            "codex" => Some(Self::Codex),
            "opencode" => Some(Self::OpenCode),
            "local" => Some(Self::Local),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Antigravity => "Antigravity",
            Self::Codex => "Codex",
            Self::OpenCode => "OpenCode",
            Self::Local => "Local LLM",
        }
    }

    pub fn binary(self) -> Option<&'static str> {
        match self {
            Self::Antigravity => Some("agy"),
            Self::Codex => Some("codex"),
            Self::OpenCode => Some("opencode"),
            Self::Local => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HarnessModel {
    pub id: String,
    pub label: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HarnessConfig {
    pub harness: HarnessKind,
    pub model: Option<String>,
}

impl Default for HarnessConfig {
    fn default() -> Self {
        let harness = available_harnesses()
            .into_iter()
            .find(|kind| *kind != HarnessKind::Local)
            .unwrap_or(HarnessKind::Local);
        Self {
            harness,
            model: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlannedAction {
    OpenApp {
        app: String,
    },
    CloseApp {
        app: String,
    },
    BrowserOpen {
        browser: Option<String>,
        url: String,
        new_tab: bool,
    },
    BrowserSearch {
        browser: Option<String>,
        query: String,
        site: Option<String>,
        new_tab: bool,
    },
    BrowserScroll {
        browser: Option<String>,
        down: bool,
        pages: u8,
    },
    BrowserSelectResult {
        browser: Option<String>,
        index: u8,
    },
    BrowserSelectVideoTitle {
        browser: Option<String>,
        title: String,
    },
    ClickControl {
        app: Option<String>,
        label: String,
    },
    TypeText {
        app: Option<String>,
        text: String,
        explicit_input: bool,
        submit: bool,
    },
    KeyChord {
        app: Option<String>,
        chord: String,
        repeat: u8,
    },
    CloseTab {
        browser: Option<String>,
        all: bool,
    },
    QuickSwitch {
        app: String,
        query: String,
    },
    ReadScreen {
        app: Option<String>,
    },
    AnarcSee {
        scope: Option<String>,
        tab_id: Option<String>,
    },
    AnarcDo {
        ops: String,
        tab_id: Option<String>,
    },
    AnarcRead {
        target: Option<String>,
        mode: Option<String>,
        max: Option<u32>,
        tab_id: Option<String>,
    },
    AnarcFind {
        q: String,
        tab_id: Option<String>,
    },
    AnarcEval {
        script: String,
        tab_id: Option<String>,
    },
    AnarcTabs,
    ClipboardPaste {
        app: Option<String>,
        text: Option<String>,
    },
    CreateTool {
        name: String,
        description: String,
        language: String,
        script: String,
    },
    RunTool {
        name: String,
        args: Vec<String>,
    },
    WhatsappSearch {
        contact: String,
        open_chat: bool,
    },
    WhatsappSend {
        contact: String,
        message: String,
    },
}

#[derive(Clone, Debug, Default)]
pub struct HarnessSession {
    pub session_id: Option<String>,
    pub primed: bool,
}

impl HarnessSession {
    pub fn reset(&mut self) {
        self.session_id = None;
        self.primed = false;
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HarnessDecision {
    pub actions: Vec<PlannedAction>,
    pub reply: String,
    pub continue_loop: bool,
}

fn data_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("pern")
}

fn config_path() -> PathBuf {
    data_dir().join("harness.json")
}

fn model_cache_path(kind: HarnessKind) -> PathBuf {
    data_dir().join(format!("harness-models-{}.json", kind.id()))
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

pub fn load_config() -> HarnessConfig {
    let Ok(raw) = fs::read_to_string(config_path()) else {
        return HarnessConfig::default();
    };
    let Ok(value) = serde_json::from_str::<Value>(&raw) else {
        return HarnessConfig::default();
    };
    let Some(harness) = value
        .get("harness")
        .and_then(Value::as_str)
        .and_then(HarnessKind::from_id)
    else {
        return HarnessConfig::default();
    };
    let model = value
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .map(str::to_owned);
    if harness != HarnessKind::Local && resolve_binary(harness).is_none() {
        return HarnessConfig::default();
    }
    HarnessConfig { harness, model }
}

pub fn save_config(config: &HarnessConfig) -> Result<(), String> {
    let path = config_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("Could not create config directory: {error}"))?;
    }
    let payload = json!({
        "harness": config.harness.id(),
        "model": config.model,
    });
    let json = serde_json::to_string_pretty(&payload)
        .map_err(|error| format!("Could not encode harness config: {error}"))?;
    fs::write(&path, json).map_err(|error| format!("Could not save harness config: {error}"))
}

pub fn resolve_binary(kind: HarnessKind) -> Option<PathBuf> {
    let binary = kind.binary()?;
    if let Some(path_var) = env::var_os("PATH") {
        for dir in env::split_paths(&path_var) {
            let candidate = dir.join(binary);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    if let Some(home) = dirs::home_dir() {
        for rel in [".local/bin", ".bun/bin", ".cargo/bin", ".npm-global/bin"] {
            let candidate = home.join(rel).join(binary);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    for dir in ["/usr/local/bin", "/usr/bin"] {
        let candidate = PathBuf::from(dir).join(binary);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

pub fn available_harnesses() -> Vec<HarnessKind> {
    let mut list = Vec::new();
    for kind in [
        HarnessKind::Antigravity,
        HarnessKind::Codex,
        HarnessKind::OpenCode,
    ] {
        if resolve_binary(kind).is_some() {
            list.push(kind);
        }
    }
    list.push(HarnessKind::Local);
    list
}

fn harness_command(kind: HarnessKind) -> Result<Command, String> {
    let path = resolve_binary(kind)
        .ok_or_else(|| format!("{} CLI is not installed on this system.", kind.label()))?;
    let mut command = Command::new(path);
    if let Some(home) = dirs::home_dir() {
        let existing_path = env::var("PATH").unwrap_or_default();
        let extra = format!(
            "{}:{}:{existing_path}",
            home.join(".local/bin").display(),
            home.join(".bun/bin").display()
        );
        command.env("PATH", extra);
    }
    Ok(command)
}

fn read_cached_models_json(kind: HarnessKind) -> Option<(u64, Vec<HarnessModel>)> {
    let raw = fs::read_to_string(model_cache_path(kind)).ok()?;
    let value: Value = serde_json::from_str(&raw).ok()?;
    let cached_at = value.get("cached_at")?.as_u64()?;
    let models = value
        .get("models")?
        .as_array()?
        .iter()
        .filter_map(|item| {
            let id = item.get("id")?.as_str()?.to_owned();
            let label = item
                .get("label")
                .and_then(Value::as_str)
                .unwrap_or(&id)
                .to_owned();
            Some(HarnessModel { id, label })
        })
        .collect::<Vec<_>>();
    Some((cached_at, models))
}

pub fn load_cached_models(kind: HarnessKind) -> Vec<HarnessModel> {
    read_cached_models_json(kind)
        .map(|(_, models)| models)
        .unwrap_or_default()
}

pub fn model_cache_is_fresh(kind: HarnessKind) -> bool {
    let Some((cached_at, models)) = read_cached_models_json(kind) else {
        return false;
    };
    now_unix_secs().saturating_sub(cached_at) < MODEL_CACHE_TTL_SECS && !models.is_empty()
}

fn save_cached_models(kind: HarnessKind, models: &[HarnessModel]) {
    let path = model_cache_path(kind);
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let payload = json!({
        "cached_at": now_unix_secs(),
        "models": models.iter().map(|m| json!({ "id": m.id, "label": m.label })).collect::<Vec<_>>(),
    });
    if let Ok(raw) = serde_json::to_string_pretty(&payload) {
        let _ = fs::write(path, raw);
    }
}

pub fn discover_models(kind: HarnessKind, force_refresh: bool) -> Vec<HarnessModel> {
    if kind == HarnessKind::Local {
        return Vec::new();
    }
    if !force_refresh && model_cache_is_fresh(kind) {
        return load_cached_models(kind);
    }
    let args: &[&str] = match kind {
        HarnessKind::Antigravity => &["models"],
        HarnessKind::Codex => &["debug", "models"],
        HarnessKind::OpenCode => &["models"],
        HarnessKind::Local => return Vec::new(),
    };
    let Ok(mut command) = harness_command(kind) else {
        return load_cached_models(kind);
    };
    command.args(args);
    let output = match run_command_with_timeout(command, Duration::from_secs(15)) {
        Ok(text) => text,
        Err(error) => {
            crate::voice::log_event(format!(
                "harness_models_failed harness={} error={error}",
                kind.id()
            ));
            return load_cached_models(kind);
        }
    };
    let models = match kind {
        HarnessKind::Codex => parse_codex_models(&output).unwrap_or_default(),
        HarnessKind::Antigravity | HarnessKind::OpenCode => parse_model_lines(&output),
        HarnessKind::Local => Vec::new(),
    };
    let models = dedup_models(models);
    if !models.is_empty() {
        save_cached_models(kind, &models);
    }
    models
}

fn parse_codex_models(output: &str) -> Option<Vec<HarnessModel>> {
    let catalog: Value = serde_json::from_str(output.trim()).ok()?;
    let entries = catalog.get("models")?.as_array()?;
    Some(
        entries
            .iter()
            .filter_map(|entry| {
                let id = entry.get("slug")?.as_str()?;
                if id.is_empty()
                    || id.contains("auto-review")
                    || entry.get("visibility").and_then(Value::as_str) == Some("hide")
                {
                    return None;
                }
                let label = entry
                    .get("display_name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .unwrap_or_else(|| humanize_model_id(id));
                Some(HarnessModel {
                    id: id.to_owned(),
                    label,
                })
            })
            .collect(),
    )
}

fn is_model_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && !id.contains("...")
        && id.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'/' | b':')
        })
        && id.bytes().any(|byte| byte.is_ascii_alphanumeric())
}

fn humanize_model_id(id: &str) -> String {
    id.rsplit('/')
        .next()
        .unwrap_or(id)
        .replace(['-', '_'], " ")
        .split_whitespace()
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn parse_model_lines(output: &str) -> Vec<HarnessModel> {
    output
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            if line.is_empty() {
                return None;
            }
            let (id, label) = if let Some((id, label)) = line.split_once('\t') {
                (id.trim(), label.trim())
            } else {
                let mut parts = line.split_whitespace();
                let id = parts.next()?.trim();
                let second = parts.next();
                if parts.next().is_some() {
                    return None;
                }
                (id, second.unwrap_or_default())
            };
            if !is_model_id(id) {
                return None;
            }
            let label = if label.is_empty() {
                humanize_model_id(id)
            } else {
                label.to_owned()
            };
            Some(HarnessModel {
                id: id.to_owned(),
                label,
            })
        })
        .collect()
}

fn dedup_models(models: Vec<HarnessModel>) -> Vec<HarnessModel> {
    let mut seen = std::collections::HashSet::new();
    models
        .into_iter()
        .filter(|model| seen.insert(model.id.clone()))
        .collect()
}

fn run_command_with_timeout(mut command: Command, timeout: Duration) -> Result<String, String> {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command
        .spawn()
        .map_err(|error| format!("Could not spawn CLI: {error}"))?;
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_handle = std::thread::spawn(move || {
        let mut buf = String::new();
        if let Some(mut pipe) = stdout_pipe {
            let _ = pipe.read_to_string(&mut buf);
        }
        buf
    });
    let stderr_handle = std::thread::spawn(move || {
        let mut buf = String::new();
        if let Some(mut pipe) = stderr_pipe {
            let _ = pipe.read_to_string(&mut buf);
        }
        buf
    });
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if started.elapsed() >= timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("CLI timed out after {}s", timeout.as_secs()));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(40)),
            Err(error) => return Err(format!("Failed waiting for CLI: {error}")),
        }
    };
    let stdout = stdout_handle.join().unwrap_or_default();
    let stderr = stderr_handle.join().unwrap_or_default();
    if !status.success() {
        let detail = stderr.trim();
        let detail = if detail.is_empty() {
            stdout.trim()
        } else {
            detail
        };
        let snippet: String = detail.chars().take(240).collect();
        return Err(format!("CLI exited with {status}: {snippet}"));
    }
    Ok(stdout)
}

pub fn run_prompt_with_session(
    kind: HarnessKind,
    model: Option<&str>,
    prompt: &str,
    session: &mut HarnessSession,
    timeout: Duration,
) -> Result<String, String> {
    let mut command = harness_command(kind)?;
    let model = model.map(str::trim).filter(|m| !m.is_empty());
    let resume_id = session.session_id.clone();
    let resumed = resume_id.is_some();
    match kind {
        HarnessKind::Antigravity => {
            command.args([
                "--output-format",
                "stream-json",
                "--print-timeout",
                "0",
                "--mode",
                "plan",
                "--effort",
                "low",
            ]);
            if let Some(model) = model {
                command.args(["--model", model]);
            }
            if let Some(id) = resume_id.as_deref() {
                command.args(["--conversation", id]);
            }
            command.arg(format!("--print={prompt}"));
        }
        HarnessKind::Codex => {
            command.args(["exec"]);
            if resumed {
                command.arg("resume");
            } else {
                command.args(["--color", "never", "--sandbox", "read-only"]);
            }
            command.args([
                "--skip-git-repo-check",
                "--ignore-user-config",
                "--disable",
                "apps",
                "--json",
                "-c",
                "model_reasoning_effort=\"low\"",
            ]);
            if let Some(model) = model {
                command.args(["-m", model]);
            }
            if let Some(id) = resume_id.as_deref() {
                command.arg(id);
            }
            command.arg(prompt);
        }
        HarnessKind::OpenCode => {
            command.args(["run", "--format", "json"]);
            if let Some(model) = model {
                command.args(["-m", model]);
            }
            if let Some(id) = resume_id.as_deref() {
                command.args(["--session", id]);
            }
            command.arg(prompt);
        }
        HarnessKind::Local => return Err("Local LLM does not use CLI harness.".to_owned()),
    }
    let started = Instant::now();
    let result = run_command_with_timeout(command, timeout);
    let elapsed_ms = started.elapsed().as_millis();
    match result {
        Ok(raw) => {
            let (new_session_id, text) = extract_stream_response(kind, &raw);
            if let Some(id) = new_session_id {
                session.session_id = Some(id);
            }
            session.primed = true;
            crate::voice::log_debug(format!(
                "harness_call_ok harness={} model={} resumed={resumed} session={} elapsed_ms={} bytes={}",
                kind.id(),
                model.unwrap_or("default"),
                session.session_id.as_deref().unwrap_or("none"),
                elapsed_ms,
                text.len()
            ));
            Ok(text)
        }
        Err(error) => {
            crate::voice::log_event(format!(
                "harness_call_failed harness={} model={} resumed={resumed} elapsed_ms={} error={error}",
                kind.id(),
                model.unwrap_or("default"),
                elapsed_ms
            ));
            Err(error)
        }
    }
}

fn extract_stream_response(kind: HarnessKind, raw: &str) -> (Option<String>, String) {
    let mut session_id = None;
    let mut final_text = String::new();
    let mut text_parts = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        if session_id.is_none() {
            session_id = value
                .get("thread_id")
                .or_else(|| value.get("session_id"))
                .or_else(|| value.get("sessionID"))
                .or_else(|| value.get("conversation_id"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
        }
        match kind {
            HarnessKind::Codex => {
                if value.get("type").and_then(Value::as_str) == Some("item.completed")
                    && let Some(item) = value.get("item")
                    && item.get("type").and_then(Value::as_str) == Some("agent_message")
                    && let Some(text) = item.get("text").and_then(Value::as_str)
                {
                    final_text = text.to_owned();
                }
            }
            HarnessKind::Antigravity => {
                if let Some(text) = value
                    .get("result")
                    .or_else(|| value.get("text"))
                    .and_then(Value::as_str)
                {
                    final_text = text.to_owned();
                } else if let Some(delta) = value.get("delta").and_then(Value::as_str) {
                    text_parts.push(delta.to_owned());
                }
            }
            HarnessKind::OpenCode => {
                if let Some(part) = value.get("part")
                    && part.get("type").and_then(Value::as_str) == Some("text")
                    && let Some(text) = part.get("text").and_then(Value::as_str)
                {
                    text_parts.push(text.to_owned());
                } else if let Some(text) = value.get("text").and_then(Value::as_str) {
                    final_text = text.to_owned();
                }
            }
            HarnessKind::Local => {}
        }
    }
    if !final_text.is_empty() {
        (session_id, final_text)
    } else if !text_parts.is_empty() {
        (session_id, text_parts.join(""))
    } else {
        (session_id, raw.to_owned())
    }
}

pub fn plan_actions_with_session(
    kind: HarnessKind,
    model: Option<&str>,
    user_prompt: &str,
    desktop_context: &str,
    installed_apps: &[String],
    custom_tools_summary: &str,
    session: &mut HarnessSession,
    timeout: Duration,
) -> Result<HarnessDecision, String> {
    let prompt = if session.primed && session.session_id.is_some() {
        format!(
            "Reply ONLY with the JSON object (no markdown fences).\nContext: {desktop_context}\nTranscript: {user_prompt}"
        )
    } else {
        build_system_prompt(
            user_prompt,
            desktop_context,
            installed_apps,
            custom_tools_summary,
        )
    };
    let had_session = session.session_id.is_some();
    match run_prompt_with_session(kind, model, &prompt, session, timeout)
        .and_then(|raw| parse_decision(&raw))
    {
        Ok(decision) => Ok(decision),
        Err(first_error) if had_session => {
            crate::voice::log_event(format!(
                "harness_session_reset_retry harness={} error={first_error}",
                kind.id()
            ));
            session.reset();
            let fresh_prompt = build_system_prompt(
                user_prompt,
                desktop_context,
                installed_apps,
                custom_tools_summary,
            );
            let raw = run_prompt_with_session(kind, model, &fresh_prompt, session, timeout)?;
            parse_decision(&raw)
        }
        Err(error) => Err(error),
    }
}

pub fn continue_with_tool_output(
    kind: HarnessKind,
    model: Option<&str>,
    original_request: &str,
    tool_output: &str,
    session: &mut HarnessSession,
    timeout: Duration,
) -> Result<HarnessDecision, String> {
    let snippet: String = tool_output.chars().take(6000).collect();
    let prompt = format!(
        "Tool output from your previous step:\n{snippet}\n\nOriginal request: {original_request}\nNow either return \"actions\": [] with the exact grounded \"reply\" answering the user, or emit the next actions (e.g. clipboard_paste into Zed) with \"continue\": false. Reply ONLY with JSON."
    );
    let raw = run_prompt_with_session(kind, model, &prompt, session, timeout)?;
    parse_decision(&raw)
}

fn build_system_prompt(
    user_prompt: &str,
    desktop_context: &str,
    installed_apps: &[String],
    custom_tools_summary: &str,
) -> String {
    let apps_list = if installed_apps.is_empty() {
        "none".to_owned()
    } else {
        installed_apps.join(", ")
    };
    let anarc_status = if crate::anarc_mcp::is_available() {
        "connected"
    } else {
        "unavailable"
    };
    format!(
        r#"You are Pern, a fast Linux desktop voice assistant planner.
Do NOT run any shell commands or read/edit files directly inside your CLI. Reply with ONLY a single JSON object and no extra text or markdown fences.

Schema:
{{
  "actions": [ ...optional list of desktop actions in execution order... ],
  "reply": "short spoken confirmation or grounded answer (max 18 words)",
  "continue": false
}}
Set "continue": true whenever you need to SEE the result of a read/query action (anarc_read, anarc_see, anarc_eval, anarc_tabs, read_screen, run_tool) before answering the user or performing the next action.

Allowed action objects:
- {{"type":"open_app","app":"<exact installed app name>"}}
- {{"type":"close_app","app":"<app name>"}}
- {{"type":"browser_open","browser":"Chromium|Anarc|Firefox","url":"https://...","new_tab":false}}
- {{"type":"browser_search","browser":"Chromium|Anarc|Firefox","query":"...","site":"youtube|google|reddit","new_tab":false}}
- {{"type":"browser_scroll","browser":"Chromium|Anarc|Firefox","down":true,"pages":2}}
- {{"type":"browser_select_result","browser":"Chromium|Anarc|Firefox","index":1}}
- {{"type":"browser_select_video_title","browser":"Chromium|Anarc|Firefox","title":"..."}}
- {{"type":"click_control","app":"<optional app>","label":"<visible button/link label>"}}
- {{"type":"type_text","app":"<optional app>","text":"...","explicit_input":false,"submit":false}}
- {{"type":"key_chord","app":"<optional app>","chord":"CTRL+W","repeat":1}}
- {{"type":"close_tab","browser":"Chromium|Anarc|Firefox","all":false}}
- {{"type":"quick_switch","app":"Discord|VS Code|Zed|Slack|WhatsApp","query":"<server/channel/file/chat>"}}
- {{"type":"read_screen","app":"<optional app>"}}
- {{"type":"anarc_see","scope":"view|all|main","tab_id":"<optional>"}}  (Anarc built-in MCP: {anarc_status})
- {{"type":"anarc_do","ops":"<DSL ops separated by ;>","tab_id":"<optional>"}}
- {{"type":"anarc_read","target":"page|last","mode":"text|table|links|outline","max":4000,"tab_id":"<optional>"}}
- {{"type":"anarc_find","q":"<query>","tab_id":"<optional>"}}
- {{"type":"anarc_eval","script":"<JS expression>","tab_id":"<optional>"}}
- {{"type":"anarc_tabs"}}
- {{"type":"clipboard_paste","app":"<target app e.g. Zed>","text":"<optional text; if omitted pastes last read output>"}}
- {{"type":"create_tool","name":"<snake_case>","description":"<what it does>","language":"bash|python","script":"<reusable script>"}}
- {{"type":"run_tool","name":"<tool name>","args":["..."]}}
- {{"type":"whatsapp_search","contact":"<name>","open_chat":true}}
- {{"type":"whatsapp_send","contact":"<name>","message":"<natural direct message>"}}

Rules:
1. Fix obvious speech-to-text errors: "an arc"/"an ark" -> "Anarc", "T3"/"T three" -> "T3 Code", "ZID"/"ZIDE"/"zid" -> "Zed", "what's up" -> "WhatsApp", "his jar"/"his chart" -> "his chat", "new chart" -> "New Chat", "the score"/"this cord" -> "Discord".
2. Decide clearly: if the user asks a pure question/conversation, return "actions": [] and answer in "reply". If the user asks you to DO a task on the desktop or in an app, emit the actions. If you need to READ data from an app/Anarc first (e.g. "did Rahul reply?" or "get the ChatGPT answer from Anarc and paste it into Zed"), emit the read action with "continue": true so Pern sends you the real content before you reply or paste!
3. For Anarc browser tasks, prefer Anarc's built-in MCP tools (anarc_tabs, anarc_see, anarc_read, anarc_do, anarc_find, anarc_eval) — they are far faster and return real page text.
4. For whatsapp_send, rewrite third-person requests into natural second-person messages addressed directly to the contact (e.g. "ask Rahul how he is doing" -> "How are you doing?"). Do NOT add a separate open_app("WhatsApp") before whatsapp_send or whatsapp_search.
5. For Discord servers/channels or VS Code/Zed files, use quick_switch (Ctrl+K / Ctrl+P). If the user corrects a name (e.g. "not Cube Society, Cooked Society"), use ONLY the corrected name. Never claim you opened a server/channel or sent a message unless you actually targeted the requested app.
6. NEVER launch a browser (Chromium/Anarc/Firefox) just to scroll up/down or go back/forward — always target the active app from Context (e.g. Discord, T3 Code, Zed) with key_chord (PAGEUP/PAGEDOWN/ALT+LEFT).
7. For repeated/specialized tasks not covered by built-in actions, use create_tool to save a reusable bash/python helper and then run_tool to execute it.
8. Prefer exact app names from Installed apps. Use "new_tab": true for new tabs. Do not duplicate actions.

Context:
{desktop_context}
Custom tools: {custom_tools_summary}
Installed apps: {apps_list}

User voice transcript:
{user_prompt}"#
    )
}

fn extract_json_object(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}'))
        && end > start
    {
        return Some(&trimmed[start..=end]);
    }
    None
}

pub fn parse_decision(raw: &str) -> Result<HarnessDecision, String> {
    let json_text = extract_json_object(raw).ok_or_else(|| {
        format!(
            "Harness reply did not contain JSON: {}",
            raw.chars().take(160).collect::<String>()
        )
    })?;
    let value: Value = serde_json::from_str(json_text)
        .map_err(|error| format!("Could not parse harness JSON decision: {error}"))?;
    let reply = value
        .get("reply")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let mut actions = Vec::new();
    if let Some(entries) = value.get("actions").and_then(Value::as_array) {
        for entry in entries {
            if let Some(action) = parse_action_value(entry) {
                actions.push(action);
            }
        }
    }
    let continue_loop = value
        .get("continue")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    Ok(HarnessDecision {
        actions,
        reply,
        continue_loop,
    })
}

fn opt_string(value: &Value, key: &str) -> Option<String> {
    value
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn parse_action_value(entry: &Value) -> Option<PlannedAction> {
    let kind = entry.get("type")?.as_str()?;
    match kind {
        "open_app" => Some(PlannedAction::OpenApp {
            app: opt_string(entry, "app")?,
        }),
        "close_app" => Some(PlannedAction::CloseApp {
            app: opt_string(entry, "app")?,
        }),
        "browser_open" => Some(PlannedAction::BrowserOpen {
            browser: opt_string(entry, "browser"),
            url: opt_string(entry, "url")?,
            new_tab: entry
                .get("new_tab")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        }),
        "browser_search" => Some(PlannedAction::BrowserSearch {
            browser: opt_string(entry, "browser"),
            query: opt_string(entry, "query")?,
            site: opt_string(entry, "site"),
            new_tab: entry
                .get("new_tab")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        }),
        "browser_scroll" => Some(PlannedAction::BrowserScroll {
            browser: opt_string(entry, "browser"),
            down: entry.get("down").and_then(Value::as_bool).unwrap_or(true),
            pages: entry
                .get("pages")
                .and_then(Value::as_u64)
                .and_then(|v| u8::try_from(v).ok())
                .unwrap_or(1)
                .clamp(1, 12),
        }),
        "browser_select_result" => Some(PlannedAction::BrowserSelectResult {
            browser: opt_string(entry, "browser"),
            index: entry
                .get("index")
                .and_then(Value::as_u64)
                .and_then(|v| u8::try_from(v).ok())?,
        }),
        "browser_select_video_title" => Some(PlannedAction::BrowserSelectVideoTitle {
            browser: opt_string(entry, "browser"),
            title: opt_string(entry, "title")?,
        }),
        "click_control" => Some(PlannedAction::ClickControl {
            app: opt_string(entry, "app"),
            label: opt_string(entry, "label")?,
        }),
        "type_text" => Some(PlannedAction::TypeText {
            app: opt_string(entry, "app"),
            text: opt_string(entry, "text")?,
            explicit_input: entry
                .get("explicit_input")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            submit: entry
                .get("submit")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        }),
        "key_chord" => Some(PlannedAction::KeyChord {
            app: opt_string(entry, "app"),
            chord: opt_string(entry, "chord")?,
            repeat: entry
                .get("repeat")
                .and_then(Value::as_u64)
                .and_then(|v| u8::try_from(v).ok())
                .unwrap_or(1)
                .clamp(1, 10),
        }),
        "close_tab" => Some(PlannedAction::CloseTab {
            browser: opt_string(entry, "browser"),
            all: entry.get("all").and_then(Value::as_bool).unwrap_or(false),
        }),
        "quick_switch" => Some(PlannedAction::QuickSwitch {
            app: opt_string(entry, "app")?,
            query: opt_string(entry, "query")?,
        }),
        "read_screen" => Some(PlannedAction::ReadScreen {
            app: opt_string(entry, "app"),
        }),
        "anarc_see" => Some(PlannedAction::AnarcSee {
            scope: opt_string(entry, "scope"),
            tab_id: opt_string(entry, "tab_id"),
        }),
        "anarc_do" => Some(PlannedAction::AnarcDo {
            ops: opt_string(entry, "ops")?,
            tab_id: opt_string(entry, "tab_id"),
        }),
        "anarc_read" => Some(PlannedAction::AnarcRead {
            target: opt_string(entry, "target"),
            mode: opt_string(entry, "mode"),
            max: entry
                .get("max")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok()),
            tab_id: opt_string(entry, "tab_id"),
        }),
        "anarc_find" => Some(PlannedAction::AnarcFind {
            q: opt_string(entry, "q")?,
            tab_id: opt_string(entry, "tab_id"),
        }),
        "anarc_eval" => Some(PlannedAction::AnarcEval {
            script: opt_string(entry, "script")?,
            tab_id: opt_string(entry, "tab_id"),
        }),
        "anarc_tabs" => Some(PlannedAction::AnarcTabs),
        "clipboard_paste" => Some(PlannedAction::ClipboardPaste {
            app: opt_string(entry, "app"),
            text: opt_string(entry, "text"),
        }),
        "create_tool" => Some(PlannedAction::CreateTool {
            name: opt_string(entry, "name")?,
            description: opt_string(entry, "description").unwrap_or_default(),
            language: opt_string(entry, "language").unwrap_or_else(|| "bash".to_owned()),
            script: opt_string(entry, "script")?,
        }),
        "run_tool" => Some(PlannedAction::RunTool {
            name: opt_string(entry, "name")?,
            args: entry
                .get("args")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default(),
        }),
        "whatsapp_search" => Some(PlannedAction::WhatsappSearch {
            contact: opt_string(entry, "contact")?,
            open_chat: entry
                .get("open_chat")
                .and_then(Value::as_bool)
                .unwrap_or(true),
        }),
        "whatsapp_send" => Some(PlannedAction::WhatsappSend {
            contact: opt_string(entry, "contact")?,
            message: opt_string(entry, "message")?,
        }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_agy_and_opencode_model_lines() {
        let agy_out = "Fetching available models...\ngemini-helium-medium\tGemini Helium (Medium)\ngemini-4-hydrogen-high\tGemini Hydrogen (High)\n";
        let models = parse_model_lines(agy_out);
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].id, "gemini-helium-medium");
        assert_eq!(models[0].label, "Gemini Helium (Medium)");

        let oc_out = "opencode/big-pickle\nopencode/deepseek-v4.1-flash-free\n";
        let models = parse_model_lines(oc_out);
        assert_eq!(models.len(), 2);
        assert_eq!(models[1].id, "opencode/deepseek-v4.1-flash-free");
    }

    #[test]
    fn parses_codex_models_json() {
        let raw = r#"{"models":[{"slug":"gpt-6.3-astra","display_name":"GPT-6.3-Astra","visibility":"list"},{"slug":"hidden-auto-review","display_name":"Hidden"}]}"#;
        let models = parse_codex_models(raw).unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "gpt-6.3-astra");
        assert_eq!(models[0].label, "GPT-6.3-Astra");
    }

    #[test]
    fn parses_harness_decision_json_with_fences() {
        let raw = "```json\n{\"actions\":[{\"type\":\"whatsapp_send\",\"contact\":\"Rahul\",\"message\":\"How are you doing right now?\"}],\"reply\":\"Sent to Rahul.\"}\n```";
        let decision = parse_decision(raw).unwrap();
        assert_eq!(decision.actions.len(), 1);
        assert_eq!(
            decision.actions[0],
            PlannedAction::WhatsappSend {
                contact: "Rahul".to_owned(),
                message: "How are you doing right now?".to_owned()
            }
        );
        assert_eq!(decision.reply, "Sent to Rahul.");
    }

    #[test]
    fn extracts_codex_thread_id_and_agent_message() {
        let raw = concat!(
            "{\"type\":\"thread.started\",\"thread_id\":\"thr-123\"}\n",
            "{\"type\":\"item.completed\",\"item\":{\"type\":\"agent_message\",\"text\":\"{\\\"actions\\\":[],\\\"reply\\\":\\\"Hi!\\\"}\"}}\n"
        );
        let (sid, text) = extract_stream_response(HarnessKind::Codex, raw);
        assert_eq!(sid.as_deref(), Some("thr-123"));
        let decision = parse_decision(&text).unwrap();
        assert_eq!(decision.reply, "Hi!");
    }

    #[test]
    fn parses_new_actions_quick_switch_close_tab_key_chord_and_submit() {
        let raw = r#"{
            "actions": [
                {"type":"close_tab","browser":"Chromium","all":true},
                {"type":"quick_switch","app":"Discord","query":"hooked society"},
                {"type":"key_chord","app":"Chromium","chord":"CTRL+R","repeat":1},
                {"type":"type_text","app":"T3 Code","text":"hello","explicit_input":false,"submit":true},
                {"type":"read_screen","app":"WhatsApp"}
            ],
            "reply": "Done."
        }"#;
        let decision = parse_decision(raw).unwrap();
        assert_eq!(decision.actions.len(), 5);
        assert_eq!(
            decision.actions[0],
            PlannedAction::CloseTab {
                browser: Some("Chromium".to_owned()),
                all: true,
            }
        );
        assert_eq!(
            decision.actions[1],
            PlannedAction::QuickSwitch {
                app: "Discord".to_owned(),
                query: "hooked society".to_owned(),
            }
        );
        assert_eq!(
            decision.actions[2],
            PlannedAction::KeyChord {
                app: Some("Chromium".to_owned()),
                chord: "CTRL+R".to_owned(),
                repeat: 1,
            }
        );
        assert_eq!(
            decision.actions[3],
            PlannedAction::TypeText {
                app: Some("T3 Code".to_owned()),
                text: "hello".to_owned(),
                explicit_input: false,
                submit: true,
            }
        );
        assert_eq!(
            decision.actions[4],
            PlannedAction::ReadScreen {
                app: Some("WhatsApp".to_owned()),
            }
        );
    }
}
