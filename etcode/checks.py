"""/check: one command (usually the tests) that runs after the AI changes files.

The command is stored in the user's own settings, per folder. It is never read from the project,
so opening someone else's project cannot make Etcode run anything."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from . import config

MAX_TRIES = 3          # times the AI is asked to fix a failing check in one turn
TIMEOUT = 300
MAX_OUTPUT = 8_000


def _all() -> dict:
    saved = config.load_settings().get("checks")
    return saved if isinstance(saved, dict) else {}


def _key(root) -> str:
    """One spelling per folder: links and Windows short names lead to the same entry."""
    return str(Path(root).resolve())


def get(root) -> str | None:
    command = _all().get(_key(root))
    return command if isinstance(command, str) and command.strip() else None


def save(root, command: str | None) -> None:
    saved = {key: value for key, value in _all().items() if key != _key(root)}
    if command:
        saved[_key(root)] = command
    config.save_setting("checks", saved)


def run(ws, command: str) -> tuple[bool, str]:
    """Returns (passed, output). The end of long output is kept, because failures are summed up there."""
    result = ws.run_command(command, timeout_seconds=TIMEOUT)
    passed = result.startswith("exit code: 0\n")
    return passed, result if len(result) <= MAX_OUTPUT else "... (start cut)\n" + result[-MAX_OUTPUT:]


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def suggest(root) -> list[str]:
    """Likely test commands for this project."""
    root = Path(root)
    found = []
    try:
        script = json.loads(_read(root / "package.json"))["scripts"]["test"]
        if "no test specified" not in script:
            found.append("npm test")
    except (ValueError, KeyError, TypeError):
        pass
    python = "python" if shutil.which("python") else "python3"
    config_text = _read(root / "pyproject.toml") + _read(root / "requirements-dev.txt") + _read(root / "requirements.txt")
    if "pytest" in config_text or any((root / n).exists() for n in ("pytest.ini", "conftest.py", "tests/conftest.py")):
        found.append(f"{python} -m pytest -q")
    elif any((root / "tests").glob("test_*.py")):
        found.append(f"{python} -m unittest discover -s tests")
    if (root / "Cargo.toml").exists():
        found.append("cargo test")
    if (root / "go.mod").exists():
        found.append("go test ./...")
    if any(root.glob("*.sln")) or any(root.glob("*.csproj")):
        found.append("dotnet test")
    if re.search(r"^test\s*:", _read(root / "Makefile"), re.MULTILINE):
        found.append("make test")
    return found
