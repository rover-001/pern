use reqwest::blocking::Client;
use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;
use std::time::Duration;

struct AnarcMcpEndpoint {
    url: String,
    auth_header: Option<String>,
}

fn mcp_config_path() -> Option<PathBuf> {
    dirs::home_dir().map(|home| home.join(".gemini/config/mcp_config.json"))
}

fn load_endpoint() -> Option<AnarcMcpEndpoint> {
    let path = mcp_config_path()?;
    let raw = fs::read_to_string(path).ok()?;
    let value: Value = serde_json::from_str(&raw).ok()?;
    let server = value.get("mcpServers")?.get("anarc")?;
    let url = server.get("serverUrl")?.as_str()?.to_owned();
    let auth_header = server
        .get("headers")
        .and_then(|headers| headers.get("Authorization"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    Some(AnarcMcpEndpoint { url, auth_header })
}

pub fn is_available() -> bool {
    load_endpoint().is_some()
}

pub fn call_tool(tool_name: &str, arguments: Value) -> Result<String, String> {
    let endpoint = load_endpoint().ok_or_else(|| {
        "Anarc MCP is not configured in ~/.gemini/config/mcp_config.json.".to_owned()
    })?;
    let client = Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .map_err(|error| format!("Could not create HTTP client for Anarc MCP: {error}"))?;
    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": tool_name,
            "arguments": arguments,
        }
    });
    let mut req = client
        .post(&endpoint.url)
        .header("Content-Type", "application/json")
        .header("Accept", "application/json, text/event-stream")
        .json(&body);
    if let Some(auth) = &endpoint.auth_header {
        req = req.header("Authorization", auth);
    }
    let response = req
        .send()
        .map_err(|error| format!("Anarc MCP request to {tool_name} failed: {error}"))?;
    let status = response.status();
    let text = response
        .text()
        .map_err(|error| format!("Failed reading Anarc MCP response: {error}"))?;
    if !status.is_success() {
        let snippet: String = text.chars().take(240).collect();
        return Err(format!(
            "Anarc MCP {tool_name} returned {status}: {snippet}"
        ));
    }
    extract_mcp_text(&text)
}

fn extract_mcp_text(raw: &str) -> Result<String, String> {
    let json_text = raw
        .lines()
        .find_map(|line| line.strip_prefix("data:").map(str::trim))
        .unwrap_or_else(|| raw.trim());
    let value: Value = serde_json::from_str(json_text).map_err(|error| {
        format!(
            "Could not parse Anarc MCP JSON ({error}): {}",
            json_text.chars().take(200).collect::<String>()
        )
    })?;
    if let Some(err) = value.get("error") {
        let message = err
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("unknown MCP error");
        return Err(format!("Anarc MCP error: {message}"));
    }
    let result = value.get("result").unwrap_or(&value);
    if let Some(content) = result.get("content").and_then(Value::as_array) {
        let parts = content
            .iter()
            .filter_map(|item| item.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>();
        if !parts.is_empty() {
            let joined = parts.join("\n");
            if result.get("isError").and_then(Value::as_bool) == Some(true) {
                return Err(joined);
            }
            return Ok(joined);
        }
    }
    Ok(result.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_json_and_sse_mcp_text_responses() {
        let plain = r#"{"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"two sum answer"}]}}"#;
        assert_eq!(extract_mcp_text(plain).unwrap(), "two sum answer");

        let sse = "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"ok\"}]}}\n";
        assert_eq!(extract_mcp_text(sse).unwrap(), "ok");
    }
}
