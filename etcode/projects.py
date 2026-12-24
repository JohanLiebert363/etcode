"""The folders you work in, so that starting Etcode in your home folder can offer them."""
from __future__ import annotations

import re
from pathlib import Path

from . import config

MAX_RECENT = 10
NEW, OTHER, STAY = ":new", ":other", ""        # not possible as full paths


def home() -> Path:
    return Path.home().resolve()


def recent() -> list[Path]:
    """Folders used before that still exist, newest first."""
    saved = config.load_settings().get("projects")
    found = [Path(text) for text in saved if isinstance(text, str)] if isinstance(saved, list) else []
    return [path for path in found if path.is_absolute() and path.is_dir()]


def remember(ws) -> None:
    """Put the folder of this workspace on top of the list."""
    folder = ws.home if ws.home != home() else ws.root      # the AI may have gone into a folder of your home folder
    paths = recent()
    if folder == home() or paths[:1] == [folder]:
        return
    try:
        config.save_setting("projects", [str(p) for p in [folder, *(p for p in paths if p != folder)]][:MAX_RECENT])
    except OSError:
        pass        # the list is a convenience


def shorten(path: Path) -> str:
    return f"~/{path.relative_to(home()).as_posix()}" if home() in path.parents else str(path)


def create(name: str) -> Path:
    """Make a project folder. A plain name goes into the Projects folder in your home folder; a path is used as it is.
    Raises ValueError when that is not possible."""
    name = name.strip().strip("\"'")
    if not name.strip(". "):
        raise ValueError("A project needs a name.")
    if "/" in name or "\\" in name:
        target = home() / Path(name).expanduser()
    elif re.search(r'[<>:"|?*]', name):
        raise ValueError('A folder name cannot have any of these: < > : " | ? *')
    else:
        target = home() / "Projects" / name
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise ValueError(f"Could not make {target}: {error.strerror or error}") from None
    return target.resolve()


def choose(ui, stay: Path) -> Path | None:
    """Let the user pick a project. None means: stay in this folder."""
    folders = [path for path in recent() if path != stay]
    options = [(str(path), f"{path.name}  ({shorten(path)})") for path in folders]
    options += [(NEW, "New project"), (OTHER, "Another folder"),
                (STAY, "Stay in my home folder" if stay == home() else f"Stay in {stay.name or stay}")]
    choice = ui.pick_option(options, default=options[0][0], message="Which project?")
    while choice in (NEW, OTHER):
        text = ui.ask_text("Name of the new project" if choice == NEW else "Path of the folder").strip().strip("\"'")
        if not text:
            return None
        try:
            if choice == NEW:
                return create(text)
            folder = (home() / Path(text).expanduser()).resolve()
            if folder.is_dir():
                return folder
            ui.warn(f"There is no folder {folder}.")
        except (ValueError, OSError) as error:
            ui.warn(str(error))
    return Path(choice) if choice else None
