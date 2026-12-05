"""Finds out whether the local Ollama server is running and whether a model is installed.

Only the Python standard library is used. Requests never go through an HTTP proxy,
because this traffic is meant to stay on this computer."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from . import config

CHECK_TIMEOUT = 1.5     # seconds; a local server answers at once, so a longer wait only slows startup
CACHE_SECONDS = 5.0     # a menu or a /provider call right after startup does not ask the server again
MAX_REPLY_BYTES = 10_000_000

_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_cache: dict = {}


class OllamaError(RuntimeError):
    """The Ollama server could not be reached or gave an answer Etcode cannot use."""


@dataclass
class Status:
    running: bool
    base: str
    model: str                       # the model Etcode would use, without the LiteLLM prefix
    models: list = field(default_factory=list)   # names of the installed models
    model_installed: bool | None = None          # None when the server could not be asked
    error: str = ""


def clear_cache() -> None:
    _cache.clear()


def _url(path: str) -> str:
    base = config.OLLAMA_API_BASE.strip().rstrip("/")
    if not base.lower().startswith(("http://", "https://")):
        raise OllamaError(f"ETCODE_OLLAMA_API_BASE must start with http:// or https:// (it is {base!r}).")
    return base + path


def request_json(path: str, payload: dict | None = None, timeout: float = CHECK_TIMEOUT) -> dict:
    """GET (or POST, when a payload is given) a JSON endpoint of the Ollama server."""
    url = _url(path)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    request = urllib.request.Request(url, data=data, headers=headers,
                                     method="POST" if payload is not None else "GET")
    try:
        with _opener.open(request, timeout=timeout) as response:
            body = response.read(MAX_REPLY_BYTES)
    except urllib.error.HTTPError as error:
        raise OllamaError(f"Ollama answered {path} with HTTP {error.code}.") from None
    except (urllib.error.URLError, OSError, TimeoutError) as error:
        reason = getattr(error, "reason", error)
        raise OllamaError(f"Cannot reach Ollama at {config.OLLAMA_API_BASE}: {reason}") from None
    try:
        parsed = json.loads(body)
    except ValueError:
        raise OllamaError(f"Ollama sent an answer for {path} that is not JSON.") from None
    if not isinstance(parsed, dict):
        raise OllamaError(f"Ollama sent an unexpected answer for {path}.")
    return parsed


def model_name(model: str) -> str:
    """'ollama_chat/qwen2.5-coder:7b' -> 'qwen2.5-coder:7b' (the name Ollama itself uses)."""
    for prefix in ("ollama_chat/", "ollama/"):
        if model.startswith(prefix):
            return model[len(prefix):]
    return model


def _is_installed(wanted: str, installed: list) -> bool:
    if wanted in installed:
        return True
    # Ollama treats a name without a tag as ":latest".
    return ":" not in wanted and f"{wanted}:latest" in installed


def check(model: str | None = None, *, force: bool = False, timeout: float = CHECK_TIMEOUT) -> Status:
    """Ask the server what is installed. Never raises; read the result instead.
    Results are kept for a few seconds so that menus do not wait on the network twice."""
    wanted = model_name(model or config.model_for("ollama"))
    key = (config.OLLAMA_API_BASE, wanted)
    cached = _cache.get(key)
    if cached and not force and time.monotonic() - cached[0] < CACHE_SECONDS:
        return cached[1]

    try:
        tags = request_json("/api/tags", timeout=timeout)
        names = [m.get("name") or m.get("model") for m in tags.get("models", []) if isinstance(m, dict)]
        names = [n for n in names if isinstance(n, str)]
        status = Status(True, config.OLLAMA_API_BASE, wanted, names, _is_installed(wanted, names))
    except OllamaError as error:
        status = Status(False, config.OLLAMA_API_BASE, wanted, [], None, str(error))
    _cache[key] = (time.monotonic(), status)
    return status


def is_running() -> bool:
    return check().running


def describe(status: Status) -> str:
    """A message that tells the person what to do. Empty when everything is fine."""
    if not status.running:
        return (f"Ollama is not running at {status.base}. Start it with `ollama serve` "
                "(or open the Ollama app) and try again.")
    if status.model_installed is False:
        text = f"Ollama is running, but the model {status.model} is not installed. Install it with: ollama pull {status.model}"
        if status.models:
            shown = ", ".join(status.models[:5]) + (", ..." if len(status.models) > 5 else "")
            text += f"\nInstalled models: {shown}. To use one of them, set ETCODE_MODEL_OLLAMA=ollama_chat/<name>."
        else:
            text += "\nNo models are installed yet."
        return text
    return ""
