"""Finds and checks an Ollama server, on this computer or another one."""
from __future__ import annotations

import json
import urllib.request
from urllib.parse import urlsplit

DEFAULT_PORT = 11434


class OllamaError(Exception):
    pass


def normalize_url(address: str) -> str:
    """Accept "192.168.1.20", "my-pc:11434" or a full URL; return http://host:port."""
    text = address.strip()
    if "://" not in text:
        text = "http://" + text
    try:
        parts = urlsplit(text)
        host, port = parts.hostname, parts.port
    except ValueError:
        host = port = None
    if not host or parts.scheme not in ("http", "https"):
        raise OllamaError(f"Not a valid address: {address}. Try something like 192.168.1.20")
    if ":" in host:
        host = f"[{host}]"
    if port is None:
        port = 443 if parts.scheme == "https" else DEFAULT_PORT
    return f"{parts.scheme}://{host}:{port}"


def list_models(url: str, timeout: float = 10) -> list[str]:
    try:
        with urllib.request.urlopen(url + "/api/tags", timeout=timeout) as response:
            return [m["name"] for m in json.load(response).get("models") or []]
    except OSError as error:
        raise OllamaError(
            f"Could not reach Ollama at {url} ({error}). Check that it is running there, that OLLAMA_HOST "
            f"is 0.0.0.0 on that computer, and that its firewall allows the port.") from error
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise OllamaError(f"{url} answered, but it does not look like Ollama.") from error
