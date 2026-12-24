"""Colours. `now` is the theme in use; /theme changes it and remembers the choice."""
from __future__ import annotations

from dataclasses import dataclass

from . import config


@dataclass(frozen=True)
class Theme:
    name: str
    about: str
    accent: str      # lines, names, the logo
    soft: str        # descriptions in menus, waiting messages
    quiet: str       # status bar
    menu: str        # background of menus
    on_accent: str   # text on an accent background
    logo: tuple      # colours of the logo from top to bottom

    def prompt_style(self) -> dict:
        """The same colours for the input box."""
        return {
            "bottom-toolbar": f"noreverse fg:{self.quiet} bg:default",
            "bar.strong": f"bold fg:{self.accent}",
            "bar.ok": "fg:ansigreen",
            "bar.warn": "bold fg:ansiyellow",
            "bar.full": "bold fg:ansired",
            "prompt-mark": f"bold fg:{self.accent}",
            "input-line": f"bold fg:{self.accent}",
            "status": f"bold fg:{self.accent}",
            "queued": f"fg:{self.soft}",
            "completion-menu.completion": f"fg:{self.soft} bg:{self.menu}",
            "completion-menu.completion.current": f"noreverse bold fg:{self.on_accent} bg:{self.accent}",
            "completion-menu.meta.completion": f"fg:{self.quiet} bg:{self.menu}",
            "completion-menu.meta.completion.current": f"noreverse fg:{self.on_accent} bg:{self.soft}",
        }

    def picker_style(self) -> dict:
        """The same colours for arrow-key menus."""
        strong = f"{self.accent} bold"
        return {"question": self.soft, "questionmark": self.accent, "pointer": strong, "answer": strong}


THEMES = {theme.name: theme for theme in (
    Theme("orange", "the original", "#ff8c00", "#efb679", "#a09080", "#2a2420", "#1a1410",
          ("#ffb347", "#ffa42e", "#ff9615", "#ff8c00", "#e67e00", "#cc7000")),
    Theme("ocean", "blue and teal", "#38bdf8", "#a5d8f3", "#8a9aa8", "#1b2630", "#0b1620",
          ("#7dd3fc", "#5cc8fa", "#38bdf8", "#22aee8", "#1499d1", "#0e84b8")),
    Theme("forest", "green", "#4ade80", "#b4e3c3", "#8a9c8f", "#1c2820", "#0c1a10",
          ("#a7f3c0", "#7ceaa0", "#4ade80", "#34cc6c", "#27b35b", "#1f994d")),
    Theme("violet", "purple", "#b794f6", "#d6c6f5", "#978fa8", "#262033", "#150f20",
          ("#d9c7fb", "#c9b0f9", "#b794f6", "#a67df2", "#9466e6", "#8153d1")),
    Theme("mono", "no colour", "#d0d0d0", "#b0b0b0", "#909090", "#262626", "#101010",
          ("#f0f0f0", "#e0e0e0", "#d0d0d0", "#c0c0c0", "#b0b0b0", "#a0a0a0")),
    Theme("light", "for a light terminal background", "#b45309", "#7c4a12", "#6b6259", "#f1e7da", "#ffffff",
          ("#d97706", "#c96a06", "#b45309", "#a34a08", "#923f07", "#7f3606")),
)}

now = THEMES["orange"]


def use(name: str) -> None:
    global now
    now = THEMES[name]


def load() -> None:
    """Use the remembered theme, if there is one."""
    saved = config.load_settings().get("theme")
    use(saved if isinstance(saved, str) and saved in THEMES else "orange")


def choose(name: str) -> None:
    use(name)
    config.save_setting("theme", name)
