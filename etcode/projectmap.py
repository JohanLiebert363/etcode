"""A short description of the project for the AI: what it is, how to run it, and what each file holds.

It is part of every request, so it has a strict size limit and the most useful files come first.
Built from names, the first line of docstrings and the start of the README; never from secrets."""
from __future__ import annotations

import ast
import json
import os
import re
from pathlib import Path

from .codeindex import _is_test_path, build_index
from .scanner import IGNORED_DIRS, ScanError, scan_project
from .tools import is_sensitive

MAX_FILES = 3_000          # stop scanning here, so starting in a huge folder stays quick
MAX_DEPTH = 10
MAX_OUTLINED = 200         # source files that are opened to list what they define
MAX_SOURCE_BYTES = 128 * 1024
MAX_NAMES = 12             # names listed per file
README_CHARS = 900

# What other languages define at the start of a line. A rough outline is enough here.
_MODIFIERS = r"^\s{0,4}(?:(?:export|default|public|private|protected|internal|static|abstract|final|sealed|async|pub(?:\([^)]*\))?|open|data|partial|override)\s+)*"
_DEFINITION = re.compile(
    _MODIFIERS + r"(?:function\*?|class|interface|struct|enum|trait|record|object|module|def|fn|func(?:\s*\([^)]*\))?"
                 r"|fun|type)\s+([A-Za-z_$][\w$]*)", re.MULTILINE)
_ARROW = re.compile(r"^export\s+(?:const|let)\s+([A-Za-z_$][\w$]*)", re.MULTILINE)
_NOT_CODE = {"HTML", "CSS", "SCSS", "JSON", "YAML", "TOML", "INI", "XML", "Markdown", "Text", "reStructuredText"}


def _read(path: Path, limit: int = MAX_SOURCE_BYTES) -> str:
    try:
        if path.stat().st_size > limit:
            return ""
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _readme(root: Path, paths: list[str], limit: int) -> str:
    """The start of the README, without images, badges and HTML."""
    name = next((p for p in paths if "/" not in p and p.lower().startswith("readme")), None)
    if name is None:
        return ""
    lines = []
    for line in _read(root / name).splitlines():
        line = re.sub(r"\[?!\[[^\]]*\]\([^)]*\)(?:\]\([^)]*\))?|<[^>]+>", "", line).strip()
        if line:
            lines.append(line)
    text = "\n".join(lines)
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."


def _commands(root: Path) -> list[str]:
    """Commands the project defines for itself."""
    found = []
    try:
        scripts = json.loads(_read(root / "package.json")).get("scripts")
        found += [f"npm run {name}" for name in scripts]
    except (ValueError, AttributeError, TypeError):
        pass
    found += [f"make {name}" for name in re.findall(r"^([A-Za-z][\w-]*)\s*:(?!=)", _read(root / "Makefile"), re.MULTILINE)]
    return found[:15]


def _doc_line(text: str) -> str:
    try:
        doc = ast.get_docstring(ast.parse(text)) or ""
    except (SyntaxError, ValueError, RecursionError):
        return ""
    return doc.strip().split("\n")[0][:100]


def signature(root) -> int:
    """Changes when a file the map could describe is added, removed or edited. Much quicker than build."""
    seen = []
    for folder, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
        for name in names:
            path = os.path.join(folder, name)
            try:
                info = os.lstat(path)
            except OSError:
                continue
            seen.append((path, info.st_mtime_ns, info.st_size))
        if len(seen) >= MAX_FILES:
            break
    return hash(tuple(seen))


def build(root, limit: int = 6_000) -> str:
    """The map as text of at most `limit` characters, or "" when there is nothing to describe."""
    try:
        scan = scan_project(root, max_files=MAX_FILES, max_depth=MAX_DEPTH)
    except ScanError:
        return ""
    base = Path(scan.root)
    scan.files = [f for f in scan.files if not is_sensitive(f.path.rsplit("/", 1)[-1])]
    if not scan.files:
        return ""
    paths = [f.path for f in scan.files]

    head = []
    readme = _readme(base, paths, min(README_CHARS, limit // 5))
    if readme:
        head.append(f"README (start):\n{readme}")
    if scan.languages:
        top = sorted(scan.languages.items(), key=lambda item: (-item[1], item[0]))[:6]
        head.append("Languages: " + ", ".join(f"{name} ({count} files)" for name, count in top))
    for title, values in (("Starts at", scan.entry_points), ("Config files", scan.config_files),
                          ("Commands", _commands(base))):
        if values:
            head.append(f"{title}: " + ", ".join(values[:15]))
    for source, names in sorted(scan.dependencies.items())[:4]:
        head.append(f"Dependencies ({source}): " + ", ".join(names[:30]))

    # Files near the top of the tree matter most when there are too many to open.
    source_files = sorted((f for f in scan.files if f.kind == "source" and f.language not in _NOT_CODE),
                          key=lambda f: (_is_test_path(f.path), f.path.count("/"), f.path))
    outlined = source_files[:MAX_OUTLINED]
    scan.files = outlined
    index = build_index(scan, MAX_SOURCE_BYTES)
    starts = set(scan.entry_points)

    def rank(info):
        used_by = sum(not _is_test_path(p) for p in index.importers.get(info.path, ()))
        return _is_test_path(info.path), -(used_by + 2 * (info.path in starts)), info.path.count("/"), info.path

    lines = []
    for info in sorted(outlined, key=rank):
        text = _read(base / info.path)
        if info.path in index.modules:
            names = [s.name for s in index.modules[info.path].symbols if s.kind != "method"]
            public = [name for name in names if not name.startswith("_")]
            names, about = public or names, _doc_line(text)
        else:
            names, about = _DEFINITION.findall(text) + _ARROW.findall(text), ""
        if not text.strip():
            continue
        names = list(dict.fromkeys(names))
        shown = ", ".join(names[:MAX_NAMES]) + (", ..." if len(names) > MAX_NAMES else "")
        lines.append(f"- {info.path}" + (f": {about}" if about else "") + (f" [{shown}]" if shown else ""))
    if not lines:       # no code: the file names are still worth knowing
        lines = [f"- {path}" for path in paths]

    text = "\n".join(head)
    if len(text) > limit // 2:
        text = text[:limit // 2].rsplit("\n", 1)[0]
    text += "\nFiles and what they define, most used first:"
    left_out = len(source_files) - len(outlined)
    reserve = 60     # room for the "more files" line
    for number, line in enumerate(lines):
        if len(text) + len(line) + 1 > limit - reserve:
            left_out += len(lines) - number
            break
        text += "\n" + line
    if left_out:
        text += f"\n... and {left_out} more files (use list_files or search_files)."
    return text.strip()
