"""The menu that opens while you type: commands after /, their arguments, and files after @."""
from __future__ import annotations

import re

from prompt_toolkit.completion import Completer, Completion

MAX_FILES = 50
MENTION = re.compile(r"(?<![\w@/.])@([^\s@]*)$")


def is_command_start(text: str) -> bool:
    """True while the first word of a message is a command that is still being typed."""
    return text.startswith("/") and not any(c.isspace() for c in text)


def _rank(typed: str, names) -> list[str]:
    """Names that start with the text, then those that contain it."""
    typed = typed.lower()
    first = [name for name in names if name.lower().startswith(typed)]
    seen = set(first)
    return first + [name for name in names if name not in seen and typed.lstrip("/") in name.lower()]


def matches(text: str, commands: dict[str, str]) -> list[str]:
    return _rank(text, commands) if is_command_start(text) else []


def match_files(typed: str, files: list[str]) -> list[str]:
    """Best first: the file name starts with the text, the path does, the path contains it."""
    typed = typed.lower()

    def rank(path):
        lowered = path.lower()
        name = lowered.rsplit("/", 1)[-1]
        return 0 if name.startswith(typed) else 1 if lowered.startswith(typed) else 2 if typed in lowered else 3

    ranked = sorted((rank(path), path.count("/"), path) for path in files if not re.search(r"[\s@]", path))
    return [path for score, _, path in ranked if score < 3][:MAX_FILES]


def may_have_menu(text: str) -> bool:
    """Whether typing here can open a menu. Quick, because it is asked on every key."""
    return text.startswith("/") and "\n" not in text or bool(MENTION.search(text))


class EtcodeCompleter(Completer):
    """commands: {"/name": description}. options(command, words before, word) gives [(whole word, description)].
    files() lists the project's files; it is asked once per message."""

    def __init__(self):
        self.setup()

    def setup(self, commands=None, options=None, files=None) -> None:
        self.commands, self.options, self.files, self._found = commands or {}, options, files, None

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        mention = MENTION.search(text)
        if mention and self.files:
            if self._found is None:
                self._found = self.files()
            for path in match_files(mention.group(1), self._found):
                yield Completion("@" + path, start_position=-len(mention.group(0)))
        elif document.text_after_cursor or not text.startswith("/") or "\n" in text:
            return
        elif is_command_start(text):
            for name in matches(text, self.commands):
                yield Completion(name, start_position=-len(text), display_meta=self.commands[name])
        elif self.options:
            command, *words = text.split(" ")
            word = words.pop()
            found = dict(self.options(command.lower(), [w for w in words if w], word))
            for value in _rank(word, found):
                if value != word:
                    yield Completion(value, start_position=-len(word), display_meta=found[value])
