"""First-run hardware and local-model setup for Etcode.

The wizard never installs Ollama or downloads a model without explicit consent.
It uses only the standard library and Rich, which Etcode already depends on.
"""
from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

from . import config, ollama


def _memory_info() -> tuple[float | None, float | None]:
    """Return (total GiB, currently available GiB) without requiring psutil."""
    system = platform.system()
    try:
        if system == "Linux":
            values = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    values[key] = int(rest.split()[0]) / 1024 / 1024
            return values.get("MemTotal"), values.get("MemAvailable")
        if system == "Windows":
            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return (status.ullTotalPhys / (1024 ** 3),
                        status.ullAvailPhys / (1024 ** 3))
        if system == "Darwin":
            result = subprocess.run(
                ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=3
            )
            if result.returncode == 0:
                total = int(result.stdout.strip()) / (1024 ** 3)
                return total, None
    except (OSError, ValueError, IndexError, AttributeError, subprocess.SubprocessError):
        pass
    return None, None


def detect_hardware() -> dict:
    """Collect a best-effort hardware summary; NVIDIA VRAM is detected when nvidia-smi exists."""
    gpu_name = None
    vram_gb = None
    vram_free_gb = None
    if shutil.which("nvidia-smi"):
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            if result.returncode == 0 and result.stdout.strip():
                first = result.stdout.strip().splitlines()[0].split(",")
                gpu_name = first[0].strip()
                vram_gb = float(first[1].strip()) / 1024
                vram_free_gb = float(first[2].strip()) / 1024
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            pass

    try:
        disk_gb = shutil.disk_usage(Path.home()).free / (1024 ** 3)
    except OSError:
        disk_gb = None
    ram_gb, ram_available_gb = _memory_info()
    return {
        "os": f"{platform.system()} {platform.release()}",
        "architecture": platform.machine(),
        "cpu": platform.processor() or platform.machine(),
        "logical_cpus": os.cpu_count() or 1,
        "ram_gb": ram_gb,
        "ram_available_gb": ram_available_gb,
        "gpu": gpu_name or "Not detected (NVIDIA GPU detection only)",
        "vram_gb": vram_gb,
        "vram_free_gb": vram_free_gb,
        "disk_free_gb": disk_gb,
    }


def recommend_model(hardware: dict) -> tuple[str, str]:
    """Choose a conservative Qwen2.5-Coder size using available memory when known."""
    ram = hardware.get("ram_gb") or 0
    ram_available = hardware.get("ram_available_gb")
    usable_ram = min(ram, ram_available) if ram_available is not None else ram
    vram = hardware.get("vram_gb") or 0
    vram_free = hardware.get("vram_free_gb")
    usable_vram = min(vram, vram_free) if vram_free is not None else vram
    disk = hardware.get("disk_free_gb")

    if vram >= 16 and usable_vram >= 12 and ram >= 24 and usable_ram >= 12:
        model = "qwen2.5-coder:14b"
        reason = "Your GPU memory and available system RAM should leave room for a 14B quantized model."
    elif vram >= 8 and usable_vram >= 6 and ram >= 12 and usable_ram >= 6:
        model = "qwen2.5-coder:7b"
        reason = "A 7B quantized model is a sensible balance for your GPU and available RAM."
    elif ram >= 16 and usable_ram >= 8:
        model = "qwen2.5-coder:7b"
        reason = "You have enough system RAM for a 7B model; without sufficient free GPU memory, expect slower CPU inference."
    elif ram >= 8 and usable_ram >= 4:
        model = "qwen2.5-coder:3b"
        reason = "A 3B model is a safer fit for your available system RAM."
    else:
        model = "qwen2.5-coder:1.5b"
        reason = "A 1.5B model is the conservative option for limited memory."
    if disk is not None and disk < 10:
        reason += " Warning: less than 10 GiB of free disk space was detected; free space before downloading."
    return model, reason


def _ollama_command() -> str | None:
    command = shutil.which("ollama")
    if command:
        return command
    if platform.system() == "Windows":
        candidates = [
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe",
            Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Ollama" / "ollama.exe",
        ]
        return next((str(path) for path in candidates if path.is_file()), None)
    return None


def _install_ollama(console: Console) -> bool:
    system = platform.system()
    if system == "Windows":
        winget = shutil.which("winget")
        if not winget:
            console.print("[yellow]Windows Package Manager (winget) was not found.[/]")
            console.print("Install Ollama from https://ollama.com/download/windows, then rerun etcode --setup.")
            return False
        console.print("Starting the official Ollama package install through winget...")
        result = subprocess.run(
            [winget, "install", "--id", "Ollama.Ollama", "-e",
             "--accept-source-agreements", "--accept-package-agreements"],
            check=False,
        )
        return result.returncode == 0 and _ollama_command() is not None

    if system == "Linux":
        script_path = None
        try:
            with urllib.request.urlopen("https://ollama.com/install.sh", timeout=20) as response:
                script = response.read(1_000_000).decode("utf-8")
            if not script.startswith("#!") or "ollama" not in script.lower():
                console.print("[red]The downloaded installer did not look like the expected Ollama script.[/]")
                return False
            handle = tempfile.NamedTemporaryFile("w", suffix=".sh", encoding="utf-8", delete=False)
            script_path = Path(handle.name)
            with handle:
                handle.write(script)
            console.print("Running the official Ollama Linux installer. It may ask for your password.")
            result = subprocess.run(["sh", str(script_path)], check=False)
            return result.returncode == 0 and _ollama_command() is not None
        except (OSError, UnicodeError, subprocess.SubprocessError) as error:
            console.print(f"[red]Ollama installation failed: {error}[/]")
            return False
        finally:
            if script_path:
                try:
                    script_path.unlink()
                except OSError:
                    pass

    console.print("Automatic installation is not supported on this operating system.")
    console.print("Install Ollama from https://ollama.com/download, then rerun etcode --setup.")
    return False


def _start_server(console: Console) -> bool:
    if ollama.check(force=True).running:
        return True
    command = _ollama_command()
    if not command:
        return False
    try:
        subprocess.Popen(
            [command, "serve"], stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=(os.name != "nt"),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        )
    except OSError as error:
        console.print(f"[yellow]Could not start Ollama automatically: {error}[/]")
        return False
    for _ in range(20):
        time.sleep(1)
        if ollama.check(force=True, timeout=1).running:
            return True
    return False


def _show_hardware(console: Console, hardware: dict) -> None:
    table = Table(title="Hardware detected")
    table.add_column("Component", style="cyan")
    table.add_column("Detected")
    table.add_row("Operating system", hardware["os"])
    table.add_row("Architecture", hardware["architecture"])
    table.add_row("CPU", f'{hardware["cpu"]} ({hardware["logical_cpus"]} logical cores)')
    table.add_row("System RAM", f'{hardware["ram_gb"]:.1f} GiB' if hardware["ram_gb"] else "Unknown")
    if hardware.get("ram_available_gb") is not None:
        table.add_row("Available RAM", f'{hardware["ram_available_gb"]:.1f} GiB')
    table.add_row("GPU", hardware["gpu"])
    table.add_row("GPU memory", f'{hardware["vram_gb"]:.1f} GiB total' if hardware["vram_gb"] else "Not detected")
    if hardware.get("vram_free_gb") is not None:
        table.add_row("Free GPU memory", f'{hardware["vram_free_gb"]:.1f} GiB')
    table.add_row("Free disk space", f'{hardware["disk_free_gb"]:.1f} GiB' if hardware["disk_free_gb"] is not None else "Unknown")
    console.print(table)


def run_setup(console: Console | None = None) -> bool:
    """Run the interactive setup and persist preferences. Returns False if cancelled."""
    console = console or Console()
    console.print(Panel.fit(
        "[bold cyan]ETCODE FIRST-RUN SETUP[/]\nHardware check • Local AI • Model selection",
        border_style="cyan",
    ))
    try:
        hardware = detect_hardware()
        _show_hardware(console, hardware)
        model, reason = recommend_model(hardware)
        console.print(f"\n[bold]Recommended model:[/] [cyan]{model}[/]")
        console.print(reason)

        status = ollama.check(force=True)
        if not status.running:
            console.print("\\nOllama is not currently reachable.")
            needs_install = _ollama_command() is None
            question = "Install Ollama now?" if needs_install else "Start the installed Ollama server now?"
            if not Confirm.ask(question, default=False):
                cloud = [p for p in ("openai", "gemini", "claude") if config.get_key(p)]
                config.save_settings({"setup_completed": True,
                                      "default_provider": cloud[0] if cloud else None})
                console.print("You can set up Ollama later and run etcode --setup.")
                return True
            if needs_install and not _install_ollama(console):
                console.print("[yellow]Ollama was not installed. You can retry with etcode --setup.[/]")
                config.save_settings({"setup_completed": True})
                return True
            if not _start_server(console):
                console.print("[yellow]Ollama was installed, but its server did not start.[/]")
                console.print("Open the Ollama app or run ollama serve, then use etcode --setup.")
                config.save_settings({"setup_completed": True})
                return True
        else:
            console.print("\n[green]Ollama is already running.[/]")

        status = ollama.check(force=True)
        installed = status.models if status.running else []
        if installed:
            console.print("Installed models: " + ", ".join(installed[:8]))
        choices = list(dict.fromkeys([model, *installed, "qwen2.5-coder:3b",
                                      "qwen2.5-coder:1.5b", "qwen2.5-coder:14b"]))
        selected = Prompt.ask("Choose a model", choices=choices, default=model)
        if not ollama._is_installed(selected, installed):
            disk = hardware.get("disk_free_gb")
            if disk is not None and disk < 10:
                console.print("[yellow]Low free disk space. The model download may fail.[/]")
            if not Confirm.ask(
                f"Download {selected} now? This can take several gigabytes.", default=False
            ):
                cloud = [p for p in ("openai", "gemini", "claude") if config.get_key(p)]
                config.save_settings({"setup_completed": True,
                                      "default_provider": cloud[0] if cloud else None})
                console.print("Model download skipped. Run ollama pull " + selected + " later.")
                return True
            console.print(f"\n[bold]Downloading {selected}...[/]")
            command = _ollama_command() or "ollama"
            result = subprocess.run([command, "pull", selected], check=False)
            if result.returncode != 0 or not ollama.check(selected, force=True).model_installed:
                console.print("[red]Model download failed or could not be verified. You can retry with ollama pull " + selected + ".[/]")
                config.save_settings({"setup_completed": True})
                return True

        config.save_settings({
            "setup_completed": True,
            "default_provider": "ollama",
            "models": {"ollama": "ollama_chat/" + selected},
            "ollama": {"api_base": config.OLLAMA_API_BASE},
        })
        ollama.clear_cache()
        console.print(f"\n[green]Setup complete. Etcode will use Ollama with {selected} by default.[/]")
        return True
    except KeyboardInterrupt:
        console.print("\n[yellow]Setup cancelled. Run etcode --setup when you are ready.[/]")
        return False
