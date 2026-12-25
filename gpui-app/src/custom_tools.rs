use serde_json::{Value, json};
use std::fs;
use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct CustomToolSummary {
    pub name: String,
    pub description: String,
    pub kind: String,
}

fn tools_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("pern")
        .join("tools")
}

fn sanitize_tool_name(raw: &str) -> Option<String> {
    let cleaned = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
                ch
            } else {
                '_'
            }
        })
        .collect::<String>();
    let cleaned = cleaned.trim_matches('_').to_owned();
    (!cleaned.is_empty() && cleaned.len() <= 64).then_some(cleaned)
}

pub fn list_tools() -> Vec<CustomToolSummary> {
    let Ok(entries) = fs::read_dir(tools_dir()) else {
        return Vec::new();
    };
    let mut tools = Vec::new();
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(value) = serde_json::from_str::<Value>(&raw) else {
            continue;
        };
        let Some(name) = value.get("name").and_then(Value::as_str) else {
            continue;
        };
        let description = value
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let kind = value
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or("shell")
            .to_owned();
        tools.push(CustomToolSummary {
            name: name.to_owned(),
            description,
            kind,
        });
    }
    tools.sort_by(|a, b| a.name.cmp(&b.name));
    tools
}

pub fn save_script_tool(
    raw_name: &str,
    description: &str,
    language: &str,
    script: &str,
) -> Result<String, String> {
    let name =
        sanitize_tool_name(raw_name).ok_or_else(|| format!("Invalid tool name: {raw_name:?}"))?;
    let dir = tools_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("Could not create tools dir: {e}"))?;
    let ext = match language.to_ascii_lowercase().as_str() {
        "python" | "python3" | "py" => "py",
        _ => "sh",
    };
    let script_path = dir.join(format!("{name}.{ext}"));
    fs::write(&script_path, script)
        .map_err(|e| format!("Could not save tool script {name}: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&script_path, fs::Permissions::from_mode(0o700));
    }
    let manifest = json!({
        "name": name,
        "description": description,
        "kind": ext,
        "script_path": script_path.to_string_lossy(),
    });
    fs::write(
        dir.join(format!("{name}.json")),
        serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("Could not save tool manifest {name}: {e}"))?;
    crate::voice::log_event(format!("custom_tool_created name={name} kind={ext}"));
    Ok(name)
}

pub fn run_tool(raw_name: &str, args: &[String]) -> Result<String, String> {
    let name =
        sanitize_tool_name(raw_name).ok_or_else(|| format!("Invalid tool name: {raw_name:?}"))?;
    let manifest_path = tools_dir().join(format!("{name}.json"));
    let raw = fs::read_to_string(&manifest_path)
        .map_err(|_| format!("Custom tool {name:?} does not exist."))?;
    let value: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("Invalid tool manifest for {name:?}: {e}"))?;
    let kind = value.get("kind").and_then(Value::as_str).unwrap_or("sh");
    let script_path = value
        .get("script_path")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("Tool {name:?} is missing script_path."))?;
    let mut command = match kind {
        "py" => {
            let mut cmd = Command::new("python3");
            cmd.arg(script_path);
            cmd
        }
        _ => {
            let mut cmd = Command::new("bash");
            cmd.arg(script_path);
            cmd
        }
    };
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command
        .spawn()
        .map_err(|e| format!("Could not run tool {name:?}: {e}"))?;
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
    let timeout = Duration::from_secs(20);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if started.elapsed() >= timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("Custom tool {name:?} timed out after 20s."));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(30)),
            Err(e) => return Err(format!("Failed waiting for tool {name:?}: {e}")),
        }
    };
    let stdout = stdout_handle.join().unwrap_or_default();
    let stderr = stderr_handle.join().unwrap_or_default();
    if !status.success() {
        let detail = if stderr.trim().is_empty() {
            stdout.trim()
        } else {
            stderr.trim()
        };
        let snippet: String = detail.chars().take(300).collect();
        return Err(format!("Custom tool {name:?} failed ({status}): {snippet}"));
    }
    Ok(stdout.trim().to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizes_tool_names() {
        assert_eq!(
            sanitize_tool_name("Get ChatGPT Answer!"),
            Some("get_chatgpt_answer".to_owned())
        );
        assert_eq!(sanitize_tool_name("   "), None);
    }
}
