"""Plug-in tools through MCP servers (Model Context Protocol).

Servers are listed in mcp.json in the user's Etcode folder, in the format other tools use:
  {"mcpServers": {"NAME": {"command": "npx", "args": ["-y", "..."], "env": {"TOKEN": "${MY_TOKEN}"}},
                  "OTHER": {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ${KEY}"}}}}
A server is a program that runs on this computer, so a project can never add one."""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field

from . import config
from .tools import ToolError, _clip

NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,29}")
MAX_TOOLS = 80               # providers refuse very long tool lists
CALL_TIMEOUT = 180
# Servers get a nearly empty environment, so they cannot see your keys. These let them get online.
NETWORK_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR",
                     "NODE_EXTRA_CA_CERTS", "REQUESTS_CA_BUNDLE")


def available() -> bool:
    return sys.version_info >= (3, 11)      # what version 2 of the mcp package needs


# ---- the list of servers -------------------------------------------------------

def path():
    return config.config_dir() / "mcp.json"


def _load_file() -> dict:
    """The whole file. Raises ValueError when it is damaged, so that it is never overwritten by mistake."""
    try:
        data = json.loads(path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"mcpServers": {}}
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read {path()}: {error}") from error
    if not isinstance(data, dict) or not isinstance(data.setdefault("mcpServers", {}), dict):
        raise ValueError(f"{path()} must contain an object called mcpServers.")
    return data


def load() -> dict[str, dict]:
    return _load_file()["mcpServers"]


def add(name: str, target: str, args: list[str]) -> None:
    if not NAME_RE.fullmatch(name):
        raise ValueError("Use 1 to 30 lowercase letters, numbers, dashes or underscores for the name.")
    data = _load_file()
    if target.startswith(("http://", "https://")):
        data["mcpServers"][name] = {"url": target}
    else:
        data["mcpServers"][name] = {"command": target, "args": list(args)}
    config.write_json(path(), data)


def remove(name: str) -> None:
    data = _load_file()
    if name not in data["mcpServers"]:
        raise ValueError(f"There is no server called {name}.")
    del data["mcpServers"][name]
    config.write_json(path(), data)


def trusted(server: str, tool: str) -> bool:
    try:
        entry = load().get(server)
    except ValueError:
        return False
    names = entry.get("trusted") if isinstance(entry, dict) else None
    return isinstance(names, list) and tool in names


def set_trusted(server: str, tool: str, on: bool) -> None:
    data = _load_file()
    entry = data["mcpServers"].get(server)
    if not isinstance(entry, dict):
        raise ValueError(f"There is no server called {server}.")
    names = [n for n in entry.get("trusted") or [] if n != tool]
    entry["trusted"] = names + [tool] if on else names
    config.write_json(path(), data)


def expand(text) -> str:
    """Replace ${NAME} with the environment variable, so keys need not be written in the file."""
    def value(match):
        found = os.environ.get(match.group(1))
        if found is None:
            raise ValueError(f"The environment variable {match.group(1)} is not set.")
        return found
    return re.sub(r"\$\{(\w+)\}", value, str(text))


# ---- running servers -------------------------------------------------------------

@dataclass
class Server:
    name: str
    settings: dict
    status: str = "connecting"      # "connecting", "ready", "failed" or "closed"
    error: str = ""
    tools: list = field(default_factory=list)
    client: object = None
    stop: object = None             # asyncio.Event, made inside the loop
    done: threading.Event = field(default_factory=threading.Event)      # connected or failed
    ended: threading.Event = field(default_factory=threading.Event)     # fully shut down


def _network_settings() -> dict[str, str]:
    return {name: value for name, value in os.environ.items() if name.upper() in NETWORK_VARIABLES}


def _last_words(log) -> str:
    """The last line a server printed before it stopped, which usually says why."""
    log.seek(0)
    lines = [line.strip() for line in log.read()[-4000:].splitlines() if line.strip()]
    return lines[-1][:200] if lines else ""


def _reason(error: BaseException) -> str:
    while isinstance(error, BaseExceptionGroup) and error.exceptions:      # noqa: F821 (Python 3.11+)
        error = error.exceptions[0]
    return f"{type(error).__name__}: {error}"[:300]


class Manager:
    """Keeps servers running on one background thread. Every public method is called from the main thread."""

    def __init__(self):
        self.servers: dict[str, Server] = {}
        self._loop = None
        self._names: dict[str, tuple[str, str]] = {}     # name the AI uses -> (server, tool)

    def _submit(self, coroutine):
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
            threading.Thread(target=self._loop.run_forever, daemon=True).start()
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop)

    def connect(self, wait: float = 15) -> None:
        """Start every listed server that is not running. A slow one keeps connecting in the background,
        and its tools appear when it is ready. Raises ValueError when mcp.json is damaged."""
        started = []
        for name, settings in load().items():
            if name in self.servers and self.servers[name].status in ("connecting", "ready"):
                continue
            server = self.servers[name] = Server(name, settings)
            started.append(server)
            self._submit(self._serve(server))
        deadline = time.monotonic() + wait
        for server in started:
            while not server.done.wait(0.2) and time.monotonic() < deadline:
                pass

    async def _serve(self, server: Server) -> None:
        """Connects, then stays inside the connection until it is told to stop."""
        server.stop = asyncio.Event()
        # Kept out of the terminal, where it would garble the screen.
        log = tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace")
        try:
            from mcp import Client, StdioServerParameters, stdio_client

            settings = server.settings
            if isinstance(settings, dict) and settings.get("url"):
                from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
                headers = {k: expand(v) for k, v in (settings.get("headers") or {}).items()}
                transport = streamable_http_client(expand(settings["url"]),
                                                   http_client=create_mcp_http_client(headers=headers))
            elif isinstance(settings, dict) and settings.get("command"):
                transport = stdio_client(StdioServerParameters(
                    command=expand(settings["command"]), args=[expand(a) for a in settings.get("args") or []],
                    env={**_network_settings(),
                         **{k: expand(v) for k, v in (settings.get("env") or {}).items()}}), errlog=log)
            else:
                raise ValueError("it needs a command or a url")
            async with Client(transport) as client:
                cursor = None
                while True:
                    page = await client.list_tools(cursor=cursor)
                    server.tools += page.tools
                    cursor = page.next_cursor
                    if not cursor:
                        break
                server.client, server.status = client, "ready"
                server.done.set()
                await server.stop.wait()
            server.status = "closed"
        except BaseException as error:      # one broken server must not affect the others
            said = _last_words(log)
            server.status, server.error = "failed", _reason(error) + (f" It said: {said}" if said else "")
        finally:
            server.client = None
            log.close()
            server.done.set()
            server.ended.set()

    def _stop(self, servers) -> None:
        for server in servers:
            if server.stop is not None and self._loop is not None:
                self._loop.call_soon_threadsafe(server.stop.set)
        for server in servers:
            if server.status == "ready":
                server.ended.wait(5)
                server.client = None
                server.status = "closed"

    def disconnect(self, name: str) -> None:
        server = self.servers.pop(name, None)
        if server:
            self._stop([server])

    def close(self) -> None:
        self._stop(list(self.servers.values()))

    # ---- tools for the AI ----------------------------------------------------------

    def specs(self) -> list[dict]:
        self._names = {}
        specs = []
        for server in self.servers.values():
            if server.status != "ready":
                continue
            for tool in server.tools:
                if len(specs) >= MAX_TOOLS:
                    return specs
                name = base = re.sub(r"[^a-zA-Z0-9_-]", "_", f"mcp__{server.name}__{tool.name}")[:60]
                number = 2
                while name in self._names:
                    name, number = f"{base}_{number}", number + 1
                self._names[name] = (server.name, tool.name)
                specs.append({"type": "function", "function": {
                    "name": name, "description": (tool.description or tool.name)[:1000],
                    "parameters": tool.input_schema or {"type": "object", "properties": {}}}})
        return specs

    def find(self, name: str) -> tuple[str, str] | None:
        """(server, tool) for a name the AI used."""
        if name not in self._names:
            self.specs()
        return self._names.get(name)

    def call(self, server_name: str, tool: str, args: dict) -> str:
        server = self.servers.get(server_name)
        if server is None or server.client is None:
            raise ToolError(f"The MCP server {server_name} is not connected.")
        future = self._submit(server.client.call_tool(tool, args, read_timeout_seconds=CALL_TIMEOUT))
        try:
            while True:                    # short waits keep Ctrl+C working on Windows
                try:
                    result = future.result(timeout=0.2)
                    break
                except TimeoutError:
                    if future.done():      # the tool itself timed out
                        raise ToolError(f"{tool} did not answer in time.") from None
        except KeyboardInterrupt:
            future.cancel()
            raise
        except ToolError:
            raise
        except Exception as error:
            raise ToolError(_reason(error)) from error
        parts = [getattr(item, "text", None) or f"[{item.type} content, not shown]" for item in result.content]
        text = _clip("\n".join(parts)) or "(no output)"
        if result.is_error:
            raise ToolError(text)
        return text
