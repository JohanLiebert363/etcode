"""/context: what fills the AI's memory right now, and how much room is left."""
from __future__ import annotations

import json

from . import ai, config, ollama, rag

BAR_WIDTH = 30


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


def report(agent, pending=()) -> str:
    agent.refresh_project_map()
    parts = [(label, count) for label, count in measure(agent, pending) if count]
    total = sum(count for _, count in parts)
    window = model_window(agent.provider)
    limit = min(window or config.MAX_CONTEXT_TOKENS, config.MAX_CONTEXT_TOKENS)
    share = total / limit if limit > 0 else 1.0
    filled = min(BAR_WIDTH, round(share * BAR_WIDTH))
    lines = [f"{agent.provider} ({config.model_for(agent.provider)})",
             f"[{'#' * filled}{'-' * (BAR_WIDTH - filled)}] about {total:,} of {limit:,} tokens ({share:.0%})", ""]
    lines += [f"{label:<34}{count:>9,}" for label, count in parts]
    lines.append(f"{'Free':<34}{max(0, limit - total):>9,}")
    if agent.provider == "ollama" and window is None:
        lines += ["", "The real limit of this local model is not known until it has been used, and may be much lower "
                      "(often 4,096). Set OLLAMA_CONTEXT_LENGTH when you start Ollama to raise it."]
    if share >= 0.7:
        lines += ["", "Nearly full. /compact replaces the conversation with a summary, /clear forgets it."]
    return "\n".join(lines)
