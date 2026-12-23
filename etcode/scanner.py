"""Project scanner (Phase 2.1).

Walks a project folder and returns structured information about it: files and
their languages, a directory tree, entry points, configuration files and
declared dependencies. It never follows symlinks, never leaves the root,
never reads secrets or binary files and never reads files above a size limit.
Standard library only.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path

try:  # Python 3.11+; on 3.10 the tomli package is the same thing
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - depends on interpreter
    try:
        import tomli as tomllib
    except ModuleNotFoundError:     # pyproject parsing is skipped and filenames are still reported
        tomllib = None  # type: ignore[assignment]


IGNORED_DIRS = frozenset({
    ".git", ".venv", "venv", "node_modules", "__pycache__", "dist", "build",
    ".idea", ".pytest_cache", ".etcode",
})

# Files whose contents must never be read or shown. Names are shown, contents are not.
SENSITIVE_PATTERNS = (
    ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "*.keystore",
    "id_rsa", "id_rsa.*", "id_dsa", "id_ecdsa", "id_ed25519", "id_ed25519.*",
    ".netrc", ".npmrc", ".pypirc", ".git-credentials", "credentials", "credentials.*",
    "secrets.*", "*.secret", "*.secrets",
)
SENSITIVE_EXEMPT = frozenset({".env.example", ".env.sample", ".env.template"})

BINARY_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".tiff", ".psd",
    ".mp3", ".mp4", ".wav", ".ogg", ".flac", ".mov", ".avi", ".mkv", ".webm",
    ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar", ".jar", ".war", ".whl",
    ".exe", ".dll", ".so", ".dylib", ".o", ".a", ".lib", ".obj", ".class", ".pyc",
    ".pyo", ".wasm", ".bin", ".dat", ".db", ".sqlite", ".sqlite3", ".pdf",
    ".ttf", ".otf", ".woff", ".woff2", ".eot", ".iso", ".img", ".parquet", ".pkl",
})

LANGUAGES = {
    ".py": "Python", ".pyi": "Python", ".js": "JavaScript", ".jsx": "JavaScript",
    ".mjs": "JavaScript", ".cjs": "JavaScript", ".ts": "TypeScript", ".tsx": "TypeScript",
    ".c": "C", ".h": "C", ".cc": "C++", ".cpp": "C++", ".cxx": "C++", ".hpp": "C++",
    ".hh": "C++", ".cs": "C#", ".java": "Java", ".kt": "Kotlin", ".go": "Go", ".rs": "Rust",
    ".rb": "Ruby", ".php": "PHP", ".swift": "Swift", ".m": "Objective-C", ".dart": "Dart",
    ".gd": "GDScript", ".lua": "Lua", ".sh": "Shell", ".bash": "Shell", ".ps1": "PowerShell",
    ".html": "HTML", ".htm": "HTML", ".css": "CSS", ".scss": "SCSS", ".vue": "Vue",
    ".svelte": "Svelte", ".sql": "SQL", ".md": "Markdown", ".rst": "reStructuredText",
    ".txt": "Text", ".json": "JSON", ".yaml": "YAML", ".yml": "YAML", ".toml": "TOML",
    ".ini": "INI", ".cfg": "INI", ".xml": "XML", ".proto": "Protocol Buffers",
}

CONFIG_NAMES = frozenset({
    "pyproject.toml", "setup.py", "setup.cfg", "tox.ini", "pytest.ini", "Pipfile",
    "poetry.lock", "package.json", "package-lock.json", "tsconfig.json", "vite.config.js",
    "vite.config.ts", "webpack.config.js", "Cargo.toml", "go.mod", "go.sum", "Makefile",
    "CMakeLists.txt", "Dockerfile", "docker-compose.yml", "docker-compose.yaml",
    ".gitignore", ".editorconfig", "ETCODE.md", "README.md", "LICENSE",
})
CONFIG_PATTERNS = ("requirements*.txt", "*.csproj", ".github/workflows/*.yml",
                   ".github/workflows/*.yaml")

ENTRY_NAMES = frozenset({
    "__main__.py", "main.py", "app.py", "manage.py", "server.py", "run.py",
    "index.js", "index.ts", "main.js", "main.ts", "main.go", "main.rs", "Main.java",
    "Program.cs",
})
MAIN_GUARD = re.compile(r"^if\s+__name__\s*==\s*['\"]__main__['\"]\s*:", re.MULTILINE)

BINARY_SNIFF_BYTES = 8192
DEFAULT_MAX_FILE_BYTES = 512 * 1024      # files above this are listed but never read
DEFAULT_MAX_FILES = 20_000               # stop walking after this many files
DEFAULT_MAX_DEPTH = 24                   # do not descend deeper than this
MAX_CONFIG_BYTES = 256 * 1024            # config/manifest files are parsed only below this
MAX_TREE_LINES = 400


class ScanError(Exception):
    """The project folder cannot be scanned at all (missing, not a folder, outside limits)."""


@dataclass
class FileInfo:
    path: str            # POSIX path relative to the project root
    size: int
    language: str | None
    kind: str            # "source", "config", "doc", "binary", "sensitive", "other"
    is_entry_point: bool = False


@dataclass
class ProjectScan:
    root: str
    files: list[FileInfo] = field(default_factory=list)
    languages: dict[str, int] = field(default_factory=dict)   # language -> file count
    tree: str = ""
    entry_points: list[str] = field(default_factory=list)
    config_files: list[str] = field(default_factory=list)
    dependencies: dict[str, list[str]] = field(default_factory=dict)  # source file -> names
    sensitive_files: list[str] = field(default_factory=list)          # names only, never contents
    skipped: list[tuple[str, str]] = field(default_factory=list)      # (path, reason)
    truncated: bool = False

    def to_dict(self) -> dict:
        return {
            "root": self.root,
            "files": [f.__dict__ for f in self.files],
            "languages": self.languages,
            "tree": self.tree,
            "entry_points": self.entry_points,
            "config_files": self.config_files,
            "dependencies": self.dependencies,
            "sensitive_files": self.sensitive_files,
            "skipped": [list(s) for s in self.skipped],
            "truncated": self.truncated,
        }

    def summary(self) -> str:
        """Compact plain-text overview for the agent. Contains no file contents."""
        lines = [f"Project: {self.root}", f"Files: {len(self.files)}"]
        if self.languages:
            top = sorted(self.languages.items(), key=lambda kv: (-kv[1], kv[0]))
            lines.append("Languages: " + ", ".join(f"{name} ({count})" for name, count in top))
        if self.entry_points:
            lines.append("Entry points: " + ", ".join(self.entry_points))
        if self.config_files:
            lines.append("Config files: " + ", ".join(self.config_files))
        for source, names in sorted(self.dependencies.items()):
            if names:
                lines.append(f"Dependencies ({source}): " + ", ".join(names))
        if self.sensitive_files:
            lines.append("Sensitive files present, contents not read: " + ", ".join(self.sensitive_files))
        if self.truncated:
            lines.append("Scan stopped early because of a size or file-count limit.")
        return "\n".join(lines)


# ---- helpers ----------------------------------------------------------------

def _is_sensitive(name: str) -> bool:
    if name in SENSITIVE_EXEMPT:
        return False
    return any(fnmatch(name, pattern) for pattern in SENSITIVE_PATTERNS)


def _looks_binary(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            chunk = handle.read(BINARY_SNIFF_BYTES)
    except OSError:
        return True
    return b"\x00" in chunk


def _classify(name: str, rel: str) -> str:
    suffix = Path(name).suffix.lower()
    if _is_sensitive(name):
        return "sensitive"
    if suffix in BINARY_EXTENSIONS:
        return "binary"
    if name in CONFIG_NAMES or any(fnmatch(rel, p) for p in CONFIG_PATTERNS):
        return "config"
    if suffix in (".md", ".rst", ".txt"):
        return "doc"
    if suffix in LANGUAGES:
        return "source"
    return "other"


def _inside(root_real: str, candidate: str) -> bool:
    try:
        return os.path.commonpath([root_real, candidate]) == root_real
    except ValueError:      # different drives on Windows
        return False


def _read_small_text(path: Path, limit: int) -> str | None:
    try:
        if path.stat().st_size > limit:
            return None
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


# ---- dependency and entry point extraction ----------------------------------

def _pyproject_info(text: str) -> tuple[list[str], list[str]]:
    """Return (dependency names, script entry points) from pyproject.toml."""
    if tomllib is None:
        return [], []
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return [], []
    project = data.get("project", {}) if isinstance(data, dict) else {}
    deps = [_requirement_name(d) for d in project.get("dependencies", []) if isinstance(d, str)]
    scripts = [f"{name} -> {target}" for name, target in project.get("scripts", {}).items()
               if isinstance(target, str)]
    return [d for d in deps if d], scripts


def _requirement_name(spec: str) -> str:
    match = re.match(r"\s*([A-Za-z0-9_.\-]+)", spec)
    return match.group(1) if match else ""


def _requirements_names(text: str) -> list[str]:
    names = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith(("-", "git+", "http")):
            continue
        name = _requirement_name(line)
        if name:
            names.append(name)
    return names


def _package_json_names(text: str) -> list[str]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []
    if not isinstance(data, dict):
        return []
    names: list[str] = []
    for key in ("dependencies", "devDependencies"):
        block = data.get(key)
        if isinstance(block, dict):
            names.extend(str(name) for name in block)
    return names


# ---- tree --------------------------------------------------------------------

def _build_tree(paths: list[str]) -> str:
    """Render a sorted, indented tree from relative POSIX paths, capped in length."""
    root: dict = {}
    for rel in paths:
        node = root
        parts = rel.split("/")
        for part in parts[:-1]:
            node = node.setdefault(part + "/", {})
        node[parts[-1]] = None

    lines: list[str] = []

    def walk(node: dict, prefix: str) -> None:
        if len(lines) >= MAX_TREE_LINES:
            return
        keys = sorted(node, key=lambda k: (node[k] is None, k.lower()))
        for index, key in enumerate(keys):
            if len(lines) >= MAX_TREE_LINES:
                lines.append(prefix + "... (tree truncated)")
                return
            last = index == len(keys) - 1
            lines.append(prefix + ("└── " if last else "├── ") + key)
            if node[key] is not None:
                walk(node[key], prefix + ("    " if last else "│   "))

    walk(root, "")
    return "\n".join(lines)


# ---- public API --------------------------------------------------------------

def scan_project(
    root: str | os.PathLike,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_files: int = DEFAULT_MAX_FILES,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> ProjectScan:
    """Scan a project folder. Raises ScanError if the folder itself is unusable.

    Problems with individual files or folders are recorded in ``skipped`` and do
    not stop the scan.
    """
    base = Path(root).expanduser()
    if not base.exists():
        raise ScanError(f"Folder does not exist: {base}")
    if not base.is_dir():
        raise ScanError(f"Not a folder: {base}")

    root_real = os.path.realpath(base)
    result = ProjectScan(root=root_real)
    rel_paths: list[str] = []
    count = 0

    for current, dirs, names in os.walk(root_real, topdown=True, followlinks=False):
        rel_dir = os.path.relpath(current, root_real)
        depth = 0 if rel_dir == "." else rel_dir.count(os.sep) + 1

        kept = []
        for d in sorted(dirs):
            full = os.path.join(current, d)
            rel = os.path.relpath(full, root_real).replace(os.sep, "/")
            if d in IGNORED_DIRS or d.endswith(".egg-info"):
                continue
            if os.path.islink(full):
                result.skipped.append((rel, "symlink not followed"))
                continue
            if depth + 1 > max_depth:
                result.skipped.append((rel, "deeper than the depth limit"))
                result.truncated = True
                continue
            kept.append(d)
        dirs[:] = kept

        for name in sorted(names):
            full = os.path.join(current, name)
            rel = os.path.relpath(full, root_real).replace(os.sep, "/")

            if os.path.islink(full):
                result.skipped.append((rel, "symlink not followed"))
                continue
            if not _inside(root_real, os.path.realpath(full)):
                result.skipped.append((rel, "resolves outside the project"))
                continue
            if count >= max_files:
                result.truncated = True
                break

            try:
                size = os.path.getsize(full)
            except OSError:
                result.skipped.append((rel, "cannot be read"))
                continue

            kind = _classify(name, rel)
            if kind == "sensitive":
                result.sensitive_files.append(rel)
                result.skipped.append((rel, "sensitive: contents never read"))
                continue

            language = LANGUAGES.get(Path(name).suffix.lower()) if kind in ("source", "doc", "config") else None
            if kind == "binary" or (kind in ("source", "other", "config") and size > 0 and _looks_binary(Path(full))):
                kind = "binary"
                result.skipped.append((rel, "binary file"))
                info = FileInfo(rel, size, None, "binary")
            elif size > max_file_bytes and kind == "source":
                result.skipped.append((rel, f"larger than {max_file_bytes} bytes; listed only"))
                info = FileInfo(rel, size, language, kind)
            else:
                info = FileInfo(rel, size, language, kind)

            if kind == "config":
                result.config_files.append(rel)
            result.files.append(info)
            rel_paths.append(rel)
            count += 1
        else:
            continue
        break   # the file limit was reached

    if result.truncated:
        result.skipped.append(("(scan)", f"stopped after {max_files} files"))

    _finish(result, root_real, max_file_bytes)
    return result


def _finish(result: ProjectScan, root_real: str, max_file_bytes: int) -> None:
    """Fill in languages, entry points, dependencies and the tree from the file list."""
    for info in result.files:
        if info.kind == "source" and info.language:
            result.languages[info.language] = result.languages.get(info.language, 0) + 1

        name = info.path.rsplit("/", 1)[-1]
        full = os.path.join(root_real, *info.path.split("/"))

        if info.kind == "source" and name in ENTRY_NAMES:
            info.is_entry_point = True
        elif (info.kind == "source" and info.language == "Python" and info.size <= max_file_bytes
              and not info.path.startswith("tests/") and "/tests/" not in info.path):
            text = _read_small_text(Path(full), max_file_bytes)
            if text and MAIN_GUARD.search(text):
                info.is_entry_point = True
        if info.is_entry_point:
            result.entry_points.append(info.path)

        config_limit = min(MAX_CONFIG_BYTES, max_file_bytes)
        if info.kind != "config" or info.size > config_limit:
            continue
        text = _read_small_text(Path(full), config_limit)
        if text is None:
            continue
        names_found: list[str] = []
        if name == "pyproject.toml":
            names_found, scripts = _pyproject_info(text)
            result.entry_points.extend(f"{info.path}: {s}" for s in scripts)
        elif name.startswith("requirements") and name.endswith(".txt"):
            names_found = _requirements_names(text)
        elif name == "package.json":
            names_found = _package_json_names(text)
        if names_found:
            result.dependencies[info.path] = names_found

    result.entry_points.sort()
    result.tree = _build_tree([f.path for f in result.files])
