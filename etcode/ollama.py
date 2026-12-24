"""Small client for a local Ollama server. Standard library only, no settings of its own."""
from __future__ import annotations

import json
import urllib.error
import urllib.request

EMBEDDING_HINTS = ("embed", "minilm", "bge-")   # models that cannot chat
# Ollama is on this computer or the local network, so a system-wide web proxy must not be used.
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

TEST_TOOL = {"type": "function", "function": {
    "name": "list_files", "description": "List the files in a folder.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}


class OllamaError(RuntimeError):
    """Ollama refused a request or could not be reached."""


def _open(base: str, path: str, body: dict | None = None, timeout: float = 1.0):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(base.rstrip("/") + path, data=data,
                                     headers={"Content-Type": "application/json"})
    try:
        return _opener.open(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        try:
            message = json.loads(error.read()).get("error")
        except (ValueError, AttributeError, OSError):
            message = None
        raise OllamaError(message or f"Ollama answered with error {error.code}.") from error
    except (OSError, ValueError) as error:   # URLError is an OSError; ValueError is a malformed address
        raise OllamaError(f"Cannot reach Ollama at {base}.") from error


def models(base: str) -> list[str] | None:
    """Names of all downloaded models, or None when Ollama is not running."""
    try:
        with _open(base, "/api/tags") as response:
            data = json.loads(response.read())
        return [m["name"] for m in data.get("models") or []]
    except (OllamaError, OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def is_running(base: str) -> bool:
    return models(base) is not None


def chat_models(base: str) -> list[str] | None:
    """Downloaded models that can chat, or None when Ollama is not running."""
    found = models(base)
    if found is None:
        return None
    return [name for name in found if not any(hint in name.lower() for hint in EMBEDDING_HINTS)]


def has_model(name: str, installed: list[str]) -> bool:
    """Ollama stores a name without a tag as name:latest."""
    tagged = name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"
    return name in installed or tagged in installed


def context_length(base: str, model: str) -> int | None:
    """Tokens a loaded model has room for. None when it is not loaded or Ollama does not say."""
    try:
        with _open(base, "/api/ps") as response:
            for entry in json.loads(response.read()).get("models") or []:
                if has_model(model, [entry.get("name")]):
                    return entry.get("context_length") or None
    except (OllamaError, OSError, ValueError, TypeError, AttributeError):
        pass
    return None


def pull(base: str, model: str, on_progress=None) -> None:
    """Download a model. on_progress(status, completed_bytes, total_bytes) is called as it goes."""
    finished = False
    try:
        with _open(base, "/api/pull", {"model": model}, timeout=300) as response:
            for line in response:
                if not line.strip():
                    continue
                event = json.loads(line)
                if event.get("error"):
                    raise OllamaError(event["error"])
                finished = event.get("status") == "success"
                if on_progress:
                    on_progress(event.get("status", ""), event.get("completed") or 0, event.get("total") or 0)
    except (OSError, ValueError) as error:
        raise OllamaError(f"The download was interrupted: {error}") from error
    if not finished:
        raise OllamaError("The download stopped before it was complete. Run it again to continue.")


def check(base: str, model: str) -> bool:
    """Ask the model one question. Returns True when it can also use tools, which Etcode
    needs to read and change files. Raises OllamaError when it does not answer."""
    body = {"model": model, "stream": False, "tools": [TEST_TOOL],
            "messages": [{"role": "user", "content": "Use the list_files tool to list the folder 'src'."}]}
    try:
        with _open(base, "/api/chat", body, timeout=600) as response:
            message = json.loads(response.read()).get("message") or {}
    except OllamaError as error:
        if "does not support tools" in str(error):
            return False
        raise
    except (OSError, ValueError) as error:
        raise OllamaError(f"The model did not answer: {error}") from error
    return bool(message.get("tool_calls"))
