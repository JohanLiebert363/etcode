"""Change validation and application (Phase 2.4).

Nothing reaches disk until every proposed change has passed validation. Each
change records the SHA-256 of the file as it was when the change was made, so
an edit made in between is refused, not overwritten. Writes go to a temporary
file and are swapped in with os.replace. If any write fails, the files already
written are restored from memory. Originals are also kept under
<workspace>/.etcode/backups/ before they are replaced.

Standard library only. Paths are always relative to the workspace.
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import os
import time
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path

from .scanner import IGNORED_DIRS, SENSITIVE_EXEMPT, SENSITIVE_PATTERNS

MAX_NEW_BYTES = 512 * 1024
BACKUP_DIR = Path(".etcode") / "backups"
PROTECTED_TOP_LEVEL = frozenset({".git", ".etcode"})
VALID_ACTIONS = ("create", "modify", "delete")


class ApplyError(Exception):
    """Validation failed or a write could not be completed. Nothing was changed."""

    def __init__(self, problems: list[tuple[str, str]]):
        self.problems = problems
        super().__init__("; ".join(f"{path}: {msg}" for path, msg in problems))


@dataclass
class FileChange:
    path: str                       # POSIX, relative to the workspace
    action: str                     # "create", "modify" or "delete"
    new_content: str | None = None  # None for delete
    base_sha256: str | None = None  # file hash when the change was made; None for create


@dataclass
class FileDiff:
    path: str
    action: str
    added: int
    removed: int
    text: str                       # unified diff, possibly empty


@dataclass
class ValidationReport:
    problems: list[tuple[str, str]] = field(default_factory=list)
    diffs: list[FileDiff] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def summary(self) -> str:
        lines = [f"{d.action} {d.path}: +{d.added} -{d.removed}" for d in self.diffs]
        lines += [f"REFUSED {path}: {msg}" for path, msg in self.problems]
        return "\n".join(lines) or "No changes."


@dataclass
class ApplyResult:
    written: list[str]
    backup_dir: str | None


# ---- path rules ---------------------------------------------------------------

def _is_sensitive(name: str) -> bool:
    if name in SENSITIVE_EXEMPT:
        return False
    return any(fnmatch(name, pattern) for pattern in SENSITIVE_PATTERNS)


def _resolve_target(root: Path, rel: str) -> Path | str:
    """Return the absolute target path, or a string explaining why it is not allowed."""
    if not rel or rel.startswith(("/", "\\")) or ":" in rel.split("/")[0]:
        return "must be a relative path"
    parts = rel.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return "path segments must be plain names"
    if parts[0] in PROTECTED_TOP_LEVEL:
        return f"{parts[0]} is protected"
    if any(p in IGNORED_DIRS for p in parts[:-1]):
        return "lives in an ignored folder"
    if _is_sensitive(parts[-1]):
        return "sensitive file: changes must be made by hand"

    target = root.joinpath(*parts)
    # Every existing component must be a real directory inside the root, not a symlink.
    current = root
    for part in parts[:-1]:
        current = current / part
        if current.is_symlink():
            return "goes through a symlink"
    if target.is_symlink():
        return "is a symlink"
    if os.path.commonpath([os.path.realpath(root), os.path.realpath(target.parent)]) != os.path.realpath(root):
        return "resolves outside the workspace"
    return target


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_change(root: str | os.PathLike, path: str, action: str,
                new_content: str | None = None) -> FileChange:
    """Record a change against the file's current state, so later edits are detected."""
    if action not in VALID_ACTIONS:
        raise ApplyError([(path, f"unknown action '{action}'")])
    base = None
    if action != "create":
        target = _resolve_target(Path(root).resolve(), path)
        if isinstance(target, str):
            raise ApplyError([(path, target)])
        try:
            base = _sha256(target.read_bytes())
        except OSError as error:
            raise ApplyError([(path, f"cannot read current file: {error}")]) from error
    return FileChange(path=path, action=action, new_content=new_content, base_sha256=base)


# ---- validation ----------------------------------------------------------------

def _diff(change: FileChange, old: str) -> FileDiff:
    new = change.new_content or ""
    old_lines = old.splitlines(keepends=True)
    new_lines = new.splitlines(keepends=True)
    text = "".join(difflib.unified_diff(old_lines, new_lines, f"a/{change.path}", f"b/{change.path}"))
    added = sum(1 for line in text.splitlines() if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in text.splitlines() if line.startswith("-") and not line.startswith("---"))
    return FileDiff(change.path, change.action, added, removed, text)


def validate(root: str | os.PathLike, changes: list[FileChange]) -> ValidationReport:
    """Check every change without touching disk. Problems are collected for all changes,
    not just the first one, so the user sees everything that needs fixing at once."""
    base = Path(root).resolve()
    report = ValidationReport()
    seen: set[str] = set()

    for change in changes:
        if change.path in seen:
            report.problems.append((change.path, "appears more than once in this change set"))
            continue
        seen.add(change.path)

        if change.action not in VALID_ACTIONS:
            report.problems.append((change.path, f"unknown action '{change.action}'"))
            continue
        target = _resolve_target(base, change.path)
        if isinstance(target, str):
            report.problems.append((change.path, target))
            continue

        exists = target.exists()
        if change.action == "create":
            if exists:
                report.problems.append((change.path, "already exists; use modify"))
                continue
            if change.new_content is None:
                report.problems.append((change.path, "create needs new content"))
                continue
            old = ""
        else:
            if not exists or not target.is_file():
                report.problems.append((change.path, "file does not exist"))
                continue
            current = target.read_bytes()
            if change.base_sha256 is not None and _sha256(current) != change.base_sha256:
                report.problems.append((change.path, "changed since the plan was made; refusing to overwrite"))
                continue
            old = current.decode("utf-8", errors="replace") if b"\x00" not in current else None
            if old is None:
                report.problems.append((change.path, "binary file"))
                continue

        if change.action == "delete":
            report.diffs.append(FileDiff(change.path, "delete", 0, len(old.splitlines()), ""))
            continue

        new = change.new_content or ""
        if "\x00" in new:
            report.problems.append((change.path, "new content contains NUL bytes"))
            continue
        if len(new.encode("utf-8")) > MAX_NEW_BYTES:
            report.problems.append((change.path, f"new content is larger than {MAX_NEW_BYTES} bytes"))
            continue
        if change.path.endswith(".py"):
            try:
                ast.parse(new, filename=change.path)
            except SyntaxError as error:
                report.problems.append((change.path, f"Python syntax error at line {error.lineno}: {error.msg}"))
                continue

        report.diffs.append(_diff(change, old))
    return report


# ---- application ----------------------------------------------------------------

def apply(root: str | os.PathLike, changes: list[FileChange]) -> ApplyResult:
    """Validate, then apply all changes or none. Raises ApplyError if validation fails."""
    base = Path(root).resolve()
    report = validate(base, changes)
    if not report.ok:
        raise ApplyError(report.problems)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    backup_root = base / BACKUP_DIR / stamp
    originals: dict[Path, bytes | None] = {}
    written: list[str] = []
    try:
        for change in changes:
            target = base.joinpath(*change.path.split("/"))
            originals[target] = target.read_bytes() if target.exists() else None
            if change.action == "delete":
                if originals[target] is not None:
                    _keep_backup(backup_root, base, target, originals[target])
                target.unlink()
            else:
                if originals[target] is not None:
                    _keep_backup(backup_root, base, target, originals[target])
                target.parent.mkdir(parents=True, exist_ok=True)
                _atomic_write(target, (change.new_content or "").encode("utf-8"))
            written.append(change.path)
    except OSError as error:
        for target, data in originals.items():   # restore everything already touched
            try:
                if data is None:
                    if target.exists():
                        target.unlink()
                else:
                    _atomic_write(target, data)
            except OSError:
                pass
        raise ApplyError([("(apply)", f"write failed and was rolled back: {error}")]) from error

    return ApplyResult(written=written,
                       backup_dir=str(backup_root.relative_to(base)) if backup_root.exists() else None)


def _keep_backup(backup_root: Path, base: Path, target: Path, data: bytes) -> None:
    dest = backup_root.joinpath(*target.relative_to(base).parts)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)


def _atomic_write(target: Path, data: bytes) -> None:
    tmp = target.with_name(f".{target.name}.etcode-tmp")
    tmp.write_bytes(data)
    os.replace(tmp, target)
