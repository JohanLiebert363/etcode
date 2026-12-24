"""Settings and API keys for the Etcode terminal app."""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

from . import ollama


def config_dir() -> Path:
    """Per-user folder for settings: %APPDATA%\\etcode on Windows, ~/.config/etcode elsewhere."""
    if os.name == "nt":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "etcode"


KEY_FILE = Path(os.environ.get("ETCODE_KEY_FILE") or config_dir() / "api.json")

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
OLLAMA_API_BASE = os.environ.get(
    "ETCODE_OLLAMA_API_BASE",
    "http://localhost:11434"
)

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
LIVE_INPUT = _flag("ETCODE_LIVE_INPUT", True)        # keep the input box on screen while the AI works
STREAM = _flag("ETCODE_STREAM", True)                # show replies as they are written
AUTO_FALLBACK = _flag("ETCODE_AUTO_FALLBACK", False)  # switch AI on a rate limit without asking
SAFE_COMMANDS = _flag("ETCODE_SAFE_COMMANDS", True)  # run read-only commands without asking
AUTOSAVE = _flag("ETCODE_AUTOSAVE", True)            # save the conversation after each reply
MAX_INSTRUCTION_CHARS = 20_000                       # size cap for ETCODE.md
REQUEST_TIMEOUT = _int_env("ETCODE_TIMEOUT", 120)            # seconds per request
MAX_CONTEXT_TOKENS = _int_env("ETCODE_MAX_CONTEXT_TOKENS", 120_000)  # history budget
# Room for text that Etcode asks Ollama for. Ollama's own default is often 4,096, half of which Etcode's rules and
# tools need; what does not fit is silently cut off. 0 leaves it to Ollama.
OLLAMA_CONTEXT = _int_env("ETCODE_OLLAMA_CONTEXT", _int_env("OLLAMA_CONTEXT_LENGTH", 16_384))
MAX_STEPS = _int_env("ETCODE_MAX_STEPS", 25)                  # requests per turn
WEB = _flag("ETCODE_WEB", True)                      # let the AI open web pages, asking for each site
PROJECT_MAP = _flag("ETCODE_PROJECT_MAP", True)      # tell the AI about the project in every request (/map)
PROJECT_MAP_CHARS = 6_000                            # about 1,700 tokens
PROJECT_MAP_CHARS_LOCAL = 2_000                      # Ollama models often have room for only 4,096 tokens
SUBAGENTS = _flag("ETCODE_SUBAGENTS", True)          # let the AI hand off research (/agents)
SUBAGENT_MAX_STEPS = max(1, _int_env("ETCODE_SUBAGENT_MAX_STEPS", 12))   # requests per subagent
REQUESTS_PER_MINUTE = _int_env("ETCODE_REQUESTS_PER_MINUTE", 0)  # 0 = no pacing


def sessions_dir() -> Path:
    return config_dir() / "sessions"


MODEL_OVERRIDES: dict[str, str] = {}   # models chosen with /model, for this session only


def context_limit(provider: str) -> int:
    """Tokens that one request to this provider may have."""
    if provider == "ollama" and OLLAMA_CONTEXT > 0:
        return min(OLLAMA_CONTEXT, MAX_CONTEXT_TOKENS)
    return MAX_CONTEXT_TOKENS


def model_for(provider: str) -> str:
    """The model in use: /model, then the environment, then (Ollama) what is downloaded, then the default."""
    chosen = MODEL_OVERRIDES.get(provider) or os.environ.get(f"ETCODE_MODEL_{provider.upper()}")
    if chosen:
        return chosen
    if provider == "ollama":
        return _default_ollama_model()
    return PROVIDERS[provider]["model"]


def _default_ollama_model() -> str:
    default = PROVIDERS["ollama"]["model"].split("/", 1)[1]
    saved = load_settings().get("ollama_model")
    wanted = [name for name in (saved, default) if isinstance(name, str) and name]
    installed = ollama_models()
    downloaded = [name for name in wanted if ollama.has_model(name, installed)]
    return qualified_model("ollama", (downloaded or installed or wanted)[0])


def qualified_model(provider: str, name: str) -> str:
    """Add the prefix LiteLLM needs: gpt-4o -> openai/gpt-4o."""
    prefix = PROVIDERS[provider]["model"].split("/", 1)[0] + "/"
    return name if name.startswith(prefix) else prefix + name


def parse_model_ref(text: str) -> tuple[str, str | None]:
    """'claude' -> ('claude', None); 'ollama:qwen3:8b' -> ('ollama', 'ollama_chat/qwen3:8b')."""
    provider, colon, name = text.strip().partition(":")
    provider = provider.lower()
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown AI: {text or '(nothing)'}. Use {', '.join(PROVIDERS)}, or provider:model.")
    if colon and not name.strip():
        raise ValueError(f"Add a model name after {provider}:")
    return provider, qualified_model(provider, name.strip()) if colon else None


_ollama_cache: tuple[float, list[str]] | None = None


def ollama_models() -> list[str]:
    """Downloaded Ollama chat models; empty when Ollama is not running. Remembered for a few seconds."""
    global _ollama_cache
    now = time.monotonic()
    if _ollama_cache is None or now - _ollama_cache[0] > 10:
        _ollama_cache = (now, ollama.chat_models(OLLAMA_API_BASE) or [])
    return _ollama_cache[1]


def forget_ollama_models() -> None:
    global _ollama_cache
    _ollama_cache = None


def load_settings() -> dict:
    """Choices Etcode remembers. A missing or damaged file counts as empty."""
    try:
        data = json.loads((config_dir() / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_setting(name: str, value) -> None:
    write_json(config_dir() / "settings.json", {**load_settings(), name: value})


def write_json(path: Path, data) -> None:
    """Replace a file in one step. Only you can read it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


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
    """Providers that are ready to use: a key is saved, or (Ollama) it is running with a chat model."""
    ready = [name for name in PROVIDERS if name != "ollama" and get_key(name)]
    return ready + (["ollama"] if ollama_models() else [])


def how_to_set_up(provider: str) -> str:
    if provider == "ollama":
        return "Run `etcode local` in another terminal to set it up or start it."
    return "Run `etcode keys` in another terminal to add its API key."
