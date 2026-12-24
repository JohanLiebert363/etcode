"""The menu of commands that opens when you type / at the start of a message."""
from __future__ import annotations

from prompt_toolkit.completion import Completer, Completion


def is_command_start(text: str) -> bool:
    """True while the first word of a message is a command that is still being typed."""
    return text.startswith("/") and not any(c.isspace() for c in text)


def matches(text: str, commands: dict[str, str]) -> list[str]:
    """Commands that start with the text, then those that contain it."""
    if not is_command_start(text):
        return []
    typed = text.lower()
    first = [name for name in commands if name.startswith(typed)]
    return first + [name for name in commands if typed[1:] in name and name not in first]


class CommandCompleter(Completer):
    def __init__(self):
        self.commands: dict[str, str] = {}    # "/name" -> description

    def get_completions(self, document, complete_event):
        if document.text_after_cursor:
            return
        for name in matches(document.text, self.commands):
            yield Completion(name, start_position=-len(document.text), display_meta=self.commands[name])
