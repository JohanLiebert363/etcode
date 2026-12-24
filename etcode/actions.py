"""Small local models often describe work instead of doing it: they show a file and tell you to save it, or
make up what a command printed. This asks the same model to turn such a reply into real steps. Ollama can force
the answer into a fixed shape, which works where instructions alone do not. Every step is approved as usual."""
from __future__ import annotations

import json
import platform
from types import SimpleNamespace

from . import ai

MAX_STEPS = 12
MAX_PER_TURN = 2         # how often one request may be turned into steps


def _object(properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


_TEXT = {"type": "string"}
SCHEMA = _object({
    "wants": {"type": "string", "enum": ["action", "explanation"]},
    "steps": {"type": "array", "maxItems": MAX_STEPS, "items": {"anyOf": [
        _object({"tool": {"type": "string", "const": "write_file"}, "path": _TEXT, "content": _TEXT}),
        _object({"tool": {"type": "string", "const": "run_command"}, "command": _TEXT})]}}})

RULES = """You turn a chat between a user and a coding assistant into actions. The assistant's last reply is only text: \
it created no file and ran no command.
Decide what the user wants from the last message:
- "action": the user wants something created, changed, run or tested, or tells the assistant to go ahead \
("you do it", "yes", "test it").
- "explanation": the user asked how something works, what something means, or for an example. Then steps is empty.
For an action, list the steps that do the work: write_file with the complete file content, or run_command. \
Create files with write_file, never with echo or touch, and folders with mkdir. Only non-interactive commands: when a program reads input, \
pipe the input in, for example: echo 5 | python app.py
To test several inputs, use one run_command step for each input.
"""


def _excerpt(messages: list[dict]) -> str:
    parts = []
    for message in messages[-8:]:
        text = str(message.get("content") or "")
        for call in message.get("tool_calls") or []:
            text += f"\n(used {call['function']['name']}: {call['function']['arguments'][:300]})"
        limit = 12_000 if message is messages[-1] else 2_000
        parts.append(f"[{'result' if message['role'] == 'tool' else message['role']}]\n{text.strip()[:limit]}")
    return "\n\n".join(parts)


def from_text(agent, typed: str) -> list:
    """Tool calls for what the last reply only described. Empty when the user wanted an explanation."""
    system = f"{RULES}Workspace: {agent.ws.root}. Paths are relative to it. System: {platform.system()}" + (
        ", commands run in cmd.exe." if platform.system() == "Windows" else ".")
    prompt = f"{_excerpt(agent.messages)}\n\n[end of chat]\n\nThe last thing the user said: {typed[:2000]}"
    reply = ai.chat(agent.provider, [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                    on_text=lambda piece: None, schema=SCHEMA)
    agent.record_usage(reply.usage)
    data = json.loads(reply.content)
    if data["wants"] != "action":
        return []
    calls = []
    for number, step in enumerate(data["steps"][:MAX_STEPS]):
        name = step.pop("tool")
        # A model that has not read a file must not replace it.
        if name == "write_file" and not agent.may_replace(step["path"]):
            name, step = "read_file", {"path": step["path"]}
        calls.append(SimpleNamespace(id=f"call_step_{len(agent.messages)}_{number}", type="function",
                                     function=SimpleNamespace(name=name, arguments=json.dumps(step))))
    return calls
