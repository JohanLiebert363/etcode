"""`etcode local`: set up a local AI with Ollama, one confirmed step at a time."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit

from . import config, ollama

INSTALL_SCRIPT = "https://ollama.com/install.sh"
DOWNLOAD_PAGE = "https://ollama.com/download"


class Model(NamedTuple):
    name: str
    size_gb: float     # download size
    memory_gb: int     # smallest computer it is suggested for
    note: str


MODELS = [
    Model("qwen3:1.7b", 1.4, 0, "very small, simple questions only"),
    Model("qwen3:4b", 2.5, 8, "small, for computers with little memory"),
    Model("qwen3:8b", 5.2, 16, "good balance"),
    Model("qwen3:14b", 9.3, 24, "stronger, slower"),
    Model("qwen3-coder:30b", 19.0, 40, "best at coding, needs a powerful computer"),
]


def total_memory_gb() -> float | None:
    """Installed memory, or None when it cannot be found out."""
    try:
        if os.name == "nt":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in
                    ("total", "free", "page_total", "page_free", "virtual_total", "virtual_free", "extended")]

            status = Status()
            status.length = ctypes.sizeof(Status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return status.total / 1024 ** 3
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1024 ** 3
    except (OSError, ValueError, AttributeError):
        return None


def recommend(memory_gb: float | None) -> Model:
    """The largest listed model that fits. Systems report a little less memory than is fitted."""
    fitting = [m for m in MODELS if m.memory_gb <= (memory_gb or 0) * 1.08]
    return fitting[-1] if fitting else MODELS[0]


def find_ollama() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    # A fresh install is not on this terminal's PATH yet.
    for path in (Path(os.environ.get("LOCALAPPDATA", "/nonexistent")) / "Programs" / "Ollama" / "ollama.exe",
                 Path("/Applications/Ollama.app/Contents/Resources/ollama"),
                 Path("/opt/homebrew/bin/ollama"), Path("/usr/local/bin/ollama")):
        if path.is_file():
            return str(path)
    return None


def install_command(system: str) -> list[str] | None:
    """The command that installs Ollama here, or None when it has to be done by hand."""
    if system == "Linux":
        return ["sh", INSTALL_SCRIPT]    # install_ollama downloads the script first
    if system == "Darwin" and shutil.which("brew"):
        return ["brew", "install", "ollama"]
    if system == "Windows" and shutil.which("winget"):
        return ["winget", "install", "--id", "Ollama.Ollama", "--exact"]
    return None


def install_ollama(command: list[str]) -> bool:
    script = None
    try:
        if command[-1] == INSTALL_SCRIPT:
            with urllib.request.urlopen(INSTALL_SCRIPT, timeout=60) as response:
                data = response.read()
            if not data.startswith(b"#!"):
                return False
            handle, script = tempfile.mkstemp(suffix=".sh")
            with os.fdopen(handle, "wb") as file:
                file.write(data)
            command = command[:-1] + [script]
        return subprocess.run(command).returncode == 0
    except OSError:
        return False
    finally:
        if script:
            os.unlink(script)


def start_server(binary: str, base: str, wait: float = 30) -> bool:
    """Start Ollama in the background and wait until it answers. It keeps running after Etcode closes."""
    options = ({"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP}
               if os.name == "nt" else {"start_new_session": True})
    try:
        subprocess.Popen([binary, "serve"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, env={**os.environ, "OLLAMA_HOST": base}, **options)
    except OSError:
        return False
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if ollama.is_running(base):
            return True
        time.sleep(0.5)
    return False


def _get_running(ui, base: str) -> bool:
    if ollama.is_running(base):
        return True
    if urlsplit(base).hostname not in ("localhost", "127.0.0.1", "::1"):
        ui.warn(f"Ollama does not answer at {base} (ETCODE_OLLAMA_API_BASE). Start it on that computer.")
        return False
    binary = find_ollama()
    if binary is None:
        command = install_command(platform.system())
        if command is None:
            ui.warn(f"Ollama is not installed. Download it from {DOWNLOAD_PAGE}, then run `etcode local` again.")
            return False
        ui.info("Ollama is not installed. It is a free program that runs AI models on your own computer.")
        ui.info("Command: " + " ".join(command) +
                ("  (the official install script; it may ask for your password)" if command[0] == "sh" else ""))
        if not ui.confirm("Install Ollama now?"):
            ui.info("Nothing was installed.")
            return False
        installed = install_ollama(command)
        binary = find_ollama()
        if binary is None:
            ui.warn("Ollama was installed but is not found yet. Open a new terminal and run `etcode local` again."
                    if installed else "The installation failed. Fix the problem shown above and run `etcode local` again, "
                         f"or install Ollama from {DOWNLOAD_PAGE}.")
            return False
    if ollama.is_running(base):      # some installers start it themselves
        return True
    ui.info("Starting Ollama...")
    if start_server(binary, base):
        return True
    ui.warn("Ollama did not start. Run `ollama serve` in another terminal to see why.")
    return False


def _choose_model(ui, installed: list[str]) -> str:
    memory = total_memory_gb()
    best = recommend(memory)
    if memory:
        ui.info(f"This computer has about {memory:.0f} GB of memory.")
    options = [(name, f"{name}  (already downloaded)") for name in installed]
    options += [(m.name, f"{m.name}  {m.size_gb} GB, {m.note}" + ("  <- suggested" if m is best else ""))
                for m in MODELS if m.memory_gb <= best.memory_gb and m.name not in installed]
    options.append(("", "Cancel"))
    return ui.pick_option(options, default=best.name, message="Which model?")


def _download(ui, base: str, model: str) -> bool:
    size = next((m.size_gb for m in MODELS if m.name == model), None)
    question = f"Download {model}" + (f" ({size} GB)" if size else "") + "?"
    free = shutil.disk_usage(Path.home()).free / 1024 ** 3
    if size and free < size + 1:
        ui.warn(f"Only {free:.1f} GB of disk space is free, which may not be enough.")
    if not ui.confirm(question):
        ui.info("Nothing was downloaded.")
        return False
    try:
        with ui.download_progress(f"Downloading {model}") as update:
            ollama.pull(base, model, update)
    except ollama.OllamaError as error:
        ui.warn(f"Could not download {model}: {error}")
        return False
    return True


def run(ui, model: str | None = None) -> int:
    """Returns a process exit code."""
    if not ui.interactive:
        ui.warn("`etcode local` asks before each step, so run it in a terminal.")
        return 1
    base = config.OLLAMA_API_BASE
    if not _get_running(ui, base):
        return 1
    installed = ollama.chat_models(base) or []
    model = model or _choose_model(ui, installed)
    if not model:
        ui.info("Cancelled.")
        return 1
    if not ollama.has_model(model, installed) and not _download(ui, base, model):
        return 1
    try:
        with ui.status(f"Testing {model} (the first answer can take a minute)..."):
            uses_tools = ollama.check(base, model)
    except ollama.OllamaError as error:
        ui.warn(f"{model} is downloaded, but the test failed: {error}")
        return 1
    try:
        config.save_setting("ollama_model", model)
    except OSError as error:
        ui.warn(f"Could not save the choice: {error}")
        return 1
    config.forget_ollama_models()
    if uses_tools:
        ui.info(f"{model} works and can use Etcode's file tools.")
    else:
        ui.warn(f"{model} answers, but did not use a tool in the test. It can chat, but may not be able to "
                "read or change files. Try another model if that is a problem.")
    ui.info("Start it with `etcode -p ollama`, or choose it in a chat with /model.")
    return 0
