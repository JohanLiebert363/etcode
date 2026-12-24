"""/context: what fills the AI's memory right now, and how much room is left."""
from __future__ import annotations

import json

from rich.console import Group
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import ai, config, ollama, rag, theme

BAR_WIDTH = 50
BLOCK = "\u2588"
FREE_COLOR = "grey30"

COLORS = {   # fixed, so a part keeps its colour as others come and go
    "Etcode's rules": "grey62",
    "Your ETCODE.md": "gold1",
    "Project map": "dark_orange",
    "Tools": "steel_blue1",
    "Plug-in tools (MCP)": "medium_purple1",
    "Local code references": "hot_pink",
    "Your messages and attached files": "spring_green3",
    "AI replies": "cyan1",
    "Files read and command output": "indian_red1",
    "Waiting for your next message": "khaki3",
}
CONVERSATION = {"Your messages and attached files", "AI replies", "Files read and command output",
                "Waiting for your next message"}


def _tokens(text: str) -> int:
    return ai.estimate_tokens([{"content": text}])


def measure(agent, pending=()) -> list[tuple[str, int]]:
    """(what, estimated tokens) for every part of the next request."""
    instructions, project_map = agent.instructions(), agent.project_map(agent.provider)
    system = agent.system_prompt()["content"]
    by_role = {role: ai.estimate_tokens([m for m in agent.messages if m["role"] == role])
               for role in ("user", "assistant", "tool")}
    own, plugin = [], []
    mcp_specs = agent.mcp.specs() if agent.mcp else []
    for spec in agent._tool_specs():
        (plugin if spec in mcp_specs else own).append(spec)
    return [
        ("Etcode's rules", max(0, _tokens(system) - _tokens(instructions) - _tokens(project_map))),
        ("Your ETCODE.md", _tokens(instructions)),
        ("Project map", _tokens(project_map)),
        ("Tools", _tokens(json.dumps(own))),
        ("Plug-in tools (MCP)", _tokens(json.dumps(plugin)) if plugin else 0),
        ("Local code references", _tokens(rag.context_for(agent.provider, agent._rag_context) or "")),
        ("Your messages and attached files", by_role["user"]),
        ("AI replies", by_role["assistant"]),
        ("Files read and command output", by_role["tool"]),
        ("Waiting for your next message", _tokens("\n\n".join(pending))),
    ]


def model_window(provider: str) -> int | None:
    """How many tokens the model can take, or None when that is not known."""
    model = config.model_for(provider)
    if provider == "ollama":
        return ollama.context_length(config.OLLAMA_API_BASE, model.split("/", 1)[1])
    try:
        import litellm

        return litellm.get_model_info(model).get("max_input_tokens")
    except Exception:
        return None   # a model litellm does not know


def _bar(parts: list[tuple[str, int]], limit: int) -> Text:
    """One coloured strip. Every part gets at least one cell, so small ones can be seen."""
    bar, used, scale = Text(), 0, max(limit, sum(count for _, count in parts), 1)
    for label, count in parts:
        cells = min(max(1, round(count / scale * BAR_WIDTH)), BAR_WIDTH - used)
        bar.append(BLOCK * cells, style=COLORS[label])
        used += cells
    return bar.append(BLOCK * (BAR_WIDTH - used), style=FREE_COLOR)


def view(agent, pending=()) -> Panel:
    """The whole /context screen."""
    agent.refresh_project_map()
    parts = [(label, count) for label, count in measure(agent, pending) if count]
    total = sum(count for _, count in parts)
    window = model_window(agent.provider)
    limit = max(1, min(window or config.context_limit(agent.provider), config.MAX_CONTEXT_TOKENS))
    share = total / limit
    level = "red" if share >= 0.9 else "yellow" if share >= 0.7 else "green"

    table = Table(box=None, show_header=False, padding=(0, 1), pad_edge=False)
    table.add_column()
    table.add_column()
    table.add_column(justify="right")
    table.add_column(justify="right", style="dim")
    for label, count in parts:
        table.add_row(Text(BLOCK, style=COLORS[label]), label, f"{count:,}", f"{count / limit:.1%}")
    free = max(0, limit - total)
    table.add_row(Text(BLOCK, style=FREE_COLOR), "Free", f"{free:,}", f"{free / limit:.1%}", style="dim")

    body = [Text.from_markup(f"[bold {level}]{share:.0%} full[/]  about {total:,} of {limit:,} tokens"),
            _bar(parts, limit), Text(), table]
    if agent.provider == "ollama" and window is None and config.OLLAMA_CONTEXT <= 0:
        body += [Text(), Text("The real limit of this local model is not known until it has been used, and may be much "
                              "lower (often 4,096). Set ETCODE_OLLAMA_CONTEXT to choose it.",
                              style="yellow")]
    if share >= 0.7:
        body += [Text(), Text("Nearly full. /compact replaces the conversation with a summary, /clear forgets it.",
                              style=level)]
    return Panel(Group(*body), title=f"[bold]Context[/] [dim]{escape(config.model_for(agent.provider))}[/]",
                 title_align="left", border_style=theme.now.accent, padding=(1, 2), expand=False)
