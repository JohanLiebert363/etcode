"""Settings and API keys for the Etcode terminal app."""
from __future__ import annotations

import ipaddress
import json
import os
from pathlib import Path
from urllib.parse import urlparse

def config_dir() -> Path:
    """Per-user folder for settings: %APPDATA%\\etcode on Windows, ~/.config/etcode elsewhere."""
    if os.name == "nt":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "etcode"


SETTINGS_FILE = config_dir() / "settings.json"
KEY_FILE = Path(os.environ.get("ETCODE_KEY_FILE") or config_dir() / "api.json")


def load_settings() -> dict:
    """Load non-secret preferences; missing or damaged files count as empty."""
    try:
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(updates: dict) -> None:
    """Merge preferences without touching API keys or unrelated settings."""
    if not isinstance(updates, dict):
        raise TypeError("settings updates must be a dictionary")
    data = load_settings()
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(data.get(key), dict):
            data[key].update(value)
        else:
            data[key] = value
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = SETTINGS_FILE.with_name(SETTINGS_FILE.name + ".tmp")
    try:
        temporary.write_text(json.dumps(data, indent=2) + "\\n", encoding="utf-8")
        if os.name != "nt":
            temporary.chmod(0o600)
        os.replace(temporary, SETTINGS_FILE)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def setup_completed() -> bool:
    return load_settings().get("setup_completed") is True


def preferred_provider() -> str | None:
    value = load_settings().get("default_provider")
    return value if isinstance(value, str) and value in PROVIDERS else None

# Model names can be changed without editing code, for example:
#   ETCODE_MODEL_CLAUDE=anthropic/claude-opus-5-5
PROVIDERS = {
    "openai": {"label": "OpenAI", "env": "OPENAI_API_KEY", "model": "openai/gpt-4o"},
    "gemini": {"label": "Google Gemini", "env": "GEMINI_API_KEY", "model": "gemini/gemini-3.5-flash"},
    "claude": {"label": "Anthropic Claude", "env": "ANTHROPIC_API_KEY", "model": "anthropic/claude-sonnet-5-5"},
    "ollama": {
        "label": "Ollama (Local)",
        "env": "OLLAMA_API_KEY",
        "model": "ollama_chat/qwen2.5-coder:7b",
    },
}
_saved_ollama = load_settings().get("ollama", {})
if not isinstance(_saved_ollama, dict):
    _saved_ollama = {}
OLLAMA_API_BASE = os.environ.get(
    "ETCODE_OLLAMA_API_BASE",
    _saved_ollama.get("api_base", "http://localhost:11434")
)


def is_loopback_url(url: str) -> bool:
    """True when the address points at this computer (localhost, 127.x.x.x, ::1)."""
    try:
        host = urlparse(url).hostname
    except ValueError:
        return False
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def can_receive_local_context(provider: str) -> bool:
    """The privacy rule for retrieved local code (RAG): only a model running on THIS computer
    may receive it. That is Ollama, and only while its address is this computer.
    Cloud providers never receive it. There is no setting that changes this."""
    return provider == "ollama" and is_loopback_url(OLLAMA_API_BASE)

def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off", "")


EFFORT_LEVELS = ("low", "medium", "high")
_effort = os.environ.get("ETCODE_EFFORT", "").strip().lower()
EFFORT = _effort if _effort in EFFORT_LEVELS else None   # how hard the AI thinks (/effort)
STREAM = _flag("ETCODE_STREAM", True)                # show replies as they are written
AUTO_FALLBACK = _flag("ETCODE_AUTO_FALLBACK", False)  # switch AI on a rate limit without asking
SAFE_COMMANDS = _flag("ETCODE_SAFE_COMMANDS", True)  # run read-only commands without asking
AUTOSAVE = _flag("ETCODE_AUTOSAVE", True)            # save the conversation after each reply
MAX_INSTRUCTION_CHARS = 20_000                       # size cap for ETCODE.md
REQUEST_TIMEOUT = _int_env("ETCODE_TIMEOUT", 120)            # seconds per request
MAX_CONTEXT_TOKENS = _int_env("ETCODE_MAX_CONTEXT_TOKENS", 120_000)  # history budget
MAX_STEPS = _int_env("ETCODE_MAX_STEPS", 25)                  # requests per turn
REQUESTS_PER_MINUTE = _int_env("ETCODE_REQUESTS_PER_MINUTE", 0)  # 0 = no pacing


def sessions_dir() -> Path:
    return config_dir() / "sessions"


def model_for(provider: str) -> str:
    """Environment overrides win, followed by the saved choice and built-in default."""
    override = os.environ.get(f"ETCODE_MODEL_{provider.upper()}")
    if override:
        return override
    saved = load_settings().get("models", {})
    model = saved.get(provider) if isinstance(saved, dict) else None
    return model if isinstance(model, str) and model.strip() else PROVIDERS[provider]["model"]


def load_key_file() -> dict:
    """Read the key file. A missing or damaged file counts as empty."""
    try:
        data = json.loads(KEY_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def get_key(provider: str) -> str:
    """Environment variables win over the key file. Read on every call, so keys
    saved in the web page work without restarting the terminal app."""
    env_value = os.environ.get(PROVIDERS[provider]["env"], "").strip()
    if env_value:
        return env_value
    value = load_key_file().get(provider, "")
    return value.strip() if isinstance(value, str) else ""


def configured_providers() -> list[str]:
    """Return providers that are ready to use. Cloud providers need a key; Ollama needs a
    running server (one quick, cached check, so an offline Ollama never hides the others)."""
    from . import ollama  # imported here because ollama.py imports this module

    local = ["ollama"] if ollama.is_running() else []
    return local + [
        name for name in PROVIDERS
        if name != "ollama" and get_key(name)
    ]
