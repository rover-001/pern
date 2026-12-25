import json
import os
import sys

import cactus


@cactus.tool(triggers=[r"\b(open|launch|start|run)\b"])
def open_application(application: str):
    """Open a desktop application by its common name."""
    return {"application": application}


@cactus.tool(triggers=[r"\b(open|visit|go to|navigate to)\b"])
def open_url(url: str):
    """Open a web address in the desktop browser."""
    return {"url": url}


@cactus.tool(triggers=[r"\b(search|look up|find)\b"])
def search_browser(query: str):
    """Search the current browser or the website named in context."""
    return {"query": query}


@cactus.tool(triggers=[r"\b(scroll|page down|page up)\b"])
def scroll_browser(direction: str, pages: int = 1):
    """Scroll the current browser page up or down."""
    return {"direction": direction, "pages": pages}


@cactus.tool(triggers=[r"\b(click|open|play|select)\b"])
def select_browser_result(index: int = 1):
    """Open a numbered visible browser result or link."""
    return {"index": index}


@cactus.tool(triggers=[r"\b(click|open|press|select)\b"])
def click_visible_element(label: str):
    """Click a visible button, link, or item by its accessible label."""
    return {"label": label}


@cactus.tool(triggers=[r"\b(search|find|look for)\b"])
def search_in_app(application: str, query: str):
    """Search inside the named app using the app-specific tool shown in context."""
    return {"application": application, "query": query}


@cactus.tool(triggers=[r"\b(message|send|text)\b"])
def send_message_in_app(application: str, recipient: str, message: str):
    """Send a message to a recipient in the named active app."""
    return {"application": application, "recipient": recipient, "message": message}


weights = os.environ.get("PERN_NEEDLE_WEIGHTS")
agent = cactus.Cactus(
    tools=[
        open_application,
        open_url,
        search_browser,
        scroll_browser,
        select_browser_result,
        click_visible_element,
        search_in_app,
        send_message_in_app,
    ],
    weights=weights,
    stateless=True,
)
print(json.dumps({"ready": True}), flush=True)

for line in sys.stdin:
    try:
        request = json.loads(line)
        context = request.get("context", "")
        query = request.get("query", "")
        result = agent.complete(f"{context}\nRequest: {query}", max_new_tokens=128)
        print(json.dumps({
            "function_calls": result.get("function_calls", []),
            "confidence": result.get("confidence", 0.0),
        }), flush=True)
    except Exception as error:
        print(json.dumps({"error": str(error)}), flush=True)
