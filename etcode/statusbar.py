"""The line under the input box: model, how full the AI's memory is, cost, and what needs your approval."""
from __future__ import annotations

import sys
import threading

from . import config, context

CELLS = 10


class StatusBar:
    def __init__(self, agent):
        self.agent = agent
        self._known = (None, 0, None)     # (AI it belongs to, tokens besides the conversation, model's limit)
        self._thread: threading.Thread | None = None

    def refresh(self) -> None:
        """Measure what is slow to measure in the background. Called before every message."""
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._measure, daemon=True)
            self._thread.start()

    def _measure(self) -> None:
        try:
            provider = self.agent.provider
            model = config.model_for(provider)
            fixed = sum(count for label, count in context.measure(self.agent) if label not in context.CONVERSATION)
            # litellm takes seconds to load, so do not load it for this; it is there after the first message.
            window = context.model_window(provider) if provider == "ollama" or "litellm" in sys.modules else None
            self._known = ((provider, model), fixed, window)
        except Exception:       # a decoration must never cause a failure
            pass

    def share(self) -> float:
        """How full the memory is: 0 to 1, or more."""
        owner, fixed, window = self._known
        if owner is None or owner[0] != self.agent.provider:
            window = None
        limit = min(window or config.context_limit(self.agent.provider), config.MAX_CONTEXT_TOKENS)
        return (fixed + self.agent.estimated_tokens()) / max(1, limit)

    def _spent(self) -> str:
        usage = self.agent.usage
        mark = "~" if usage["estimated"] else ""
        if usage["cost_known"] and usage["cost"] > 0:
            return f"{mark}${usage['cost']:.4f}"
        total = usage["prompt"] + usage["completion"]
        return "" if not total else f"{mark}{total / 1000:.1f}k tokens" if total >= 1000 else f"{mark}{total} tokens"

    def fragments(self, busy: bool, width: int) -> list[tuple[str, str]]:
        """Styled text for prompt_toolkit. Parts that do not fit are left out, the least important first."""
        agent, share = self.agent, self.share()
        model = (self._known[0] or (None, ""))[1] if (self._known[0] or (None,))[0] == agent.provider else ""
        filled = min(CELLS, max(0, round(share * CELLS)))
        level = "class:bar.full" if share >= 0.9 else "class:bar.warn" if share >= 0.7 else "class:bar.ok"
        parts = [[("class:bar.strong", model.rsplit("/", 1)[-1] or agent.provider)],
                 [(level, "\u2588" * filled), ("", "\u2591" * (CELLS - filled) + f" {share:.0%}")]]
        if busy:
            parts.append([("", "Enter: send next, Ctrl+C: stop")])
        if agent.auto_approve:
            parts.append([("class:bar.warn", "auto-approve ON")])
        if self._spent():
            parts.append([("", self._spent())])
        if not busy:
            parts += [[("", "/ commands")], [("", "@ files")], [("", "Alt+Enter new line")]]
        shown, used = [("", " ")], 1
        for number, part in enumerate(parts):
            gap = " \u2502 " if number else ""
            size = len(gap) + sum(len(text) for _, text in part)
            if used + size > width - 1:
                break
            shown += [("", gap), *part]
            used += size
        return shown
