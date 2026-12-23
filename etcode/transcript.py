"""The conversation as plain text: for models without tools, for /compact and for /export."""
from __future__ import annotations

import time
from pathlib import Path

from . import ai, config

COMPACT_PROMPT = (
    "Summarise the conversation above so that work can continue from your summary alone. Include: what the user "
    "wants, decisions made and why, files read or changed and what matters in them, commands run and their "
    "results, anything the user declined, and what is still open. Keep exact names, paths and error messages. "
    "Write only the summary."
)


class TranscriptError(Exception):
    pass


def flatten(messages: list[dict]) -> list[dict]:
    """The same conversation as alternating user and assistant text. Providers reject tool calls in the
    history when the request offers no tools."""
    flat: list[dict] = []
    for message in messages:
        role, text = message["role"], str(message.get("content") or "")
        if role == "tool":
            role, text = "user", f"[Result of {message.get('name', 'a tool')}]\n{text}"
        for call in message.get("tool_calls") or []:
            function = call["function"]
            text += f"\n[Used {function['name']} {function['arguments']}]"
        text = text.strip()
        if not text:
            continue
        if flat and flat[-1]["role"] == role:
            flat[-1]["content"] += "\n\n" + text
        else:
            flat.append({"role": role, "content": text})
    return flat


def compact(agent) -> tuple[int, int]:
    """Replace the conversation with a summary written by the current AI.
    Returns (tokens before, tokens after). On any failure the conversation is left as it was."""
    if not agent.messages:
        raise TranscriptError("There is nothing to compact yet.")
    before = agent.estimated_tokens()
    history, _ = ai.trim_history(flatten(agent.messages), config.MAX_CONTEXT_TOKENS)
    reply = ai.chat(agent.provider,
                    [{"role": "system", "content": "You summarise conversations between a user and a coding assistant."}]
                    + flatten(history + [{"role": "user", "content": COMPACT_PROMPT}]),
                    notify=agent.ui.warn)
    agent.record_usage(reply.usage)
    summary = (reply.content or "").strip()
    if not summary:
        raise TranscriptError("The AI sent an empty summary, so the conversation was kept.")
    compacted = [{"role": "user", "content": f"[Summary of our conversation so far]\n{summary}"},
                 {"role": "assistant", "content": "Understood. I will continue from this summary."}]
    after = ai.estimate_tokens(compacted)
    if after >= before:
        raise TranscriptError("The conversation is already short, so it was kept.")
    agent.messages = compacted
    return before, after


def to_markdown(messages: list[dict]) -> str:
    parts = [f"# Etcode conversation\n\nExported {time.strftime('%Y-%m-%d %H:%M')}"]
    for message in messages:
        text = str(message.get("content") or "").strip()
        if message["role"] == "user" and text:
            parts.append(f"## You\n\n{text}")
        elif message["role"] == "assistant":
            used = ", ".join(call["function"]["name"] for call in message.get("tool_calls") or [])
            if text:
                parts.append(f"## Etcode\n\n{text}")
            if used:
                parts.append(f"*Used: {used}*")
    return "\n\n".join(parts) + "\n"


def export(agent, name: str = "") -> Path:
    """Save the conversation as Markdown inside the workspace. Never overwrites a file."""
    if not agent.messages:
        raise TranscriptError("Nothing to export yet.")
    path = agent.ws.resolve(name.strip() or time.strftime("etcode-chat-%Y%m%d-%H%M%S.md"))
    try:
        with open(path, "x", encoding="utf-8") as file:
            file.write(to_markdown(agent.messages))
    except FileExistsError:
        raise TranscriptError(f"{agent.ws.rel(path)} already exists. Choose another name.") from None
    except OSError as error:
        raise TranscriptError(f"Could not write the file: {error}") from error
    return path
