"""Codebase intelligence (Phase 2.2).

Builds a lightweight index of a scanned project: which functions and classes
each Python file defines, and how project files import one another. From that,
it selects the code most relevant to a request, following imports one step,
inside a fixed character budget. Only the selected snippets are read again;
the index itself keeps metadata and never file contents.

Python only in this stage. Other languages are reported by the scanner but not
indexed. Standard library only. This is separate from the Chroma RAG store,
which holds training examples rather than the project being worked on.
"""
from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from .scanner import ProjectScan

MAX_SYMBOL_CHARS = 2_000        # one function or class never contributes more than this
DEFAULT_CONTEXT_CHARS = 12_000  # total budget for one context plan
DEFAULT_MAX_SNIPPETS = 8
HEAD_LINES = 40                 # used for a file with no matching symbol

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "what", "when", "where", "why",
    "how", "does", "did", "are", "was", "were", "not", "but", "its", "into", "after",
    "before", "should", "would", "could", "can", "will", "fix", "make", "add", "use",
    "about", "there", "here", "some", "any", "all", "our", "your", "you", "they", "them",
})
TEST_PATH_PENALTY = 0.5     # test files rank below the code they test unless asked for


@dataclass
class Symbol:
    name: str
    kind: str           # "function", "class" or "method"
    file: str
    start: int         # 1-based, inclusive
    end: int           # 1-based, inclusive


@dataclass
class ModuleInfo:
    path: str                          # POSIX path relative to the project root
    module: str | None                 # dotted module name, e.g. "pkg.core"
    imports: list[str] = field(default_factory=list)    # resolved project files
    external: list[str] = field(default_factory=list)   # top-level names of other packages
    symbols: list[Symbol] = field(default_factory=list)
    parse_error: str | None = None


@dataclass
class CodeIndex:
    root: str
    modules: dict[str, ModuleInfo] = field(default_factory=dict)
    importers: dict[str, set[str]] = field(default_factory=dict)  # file -> files that import it

    def symbols_named(self, token: str) -> list[Symbol]:
        return [s for m in self.modules.values() for s in m.symbols if s.name.lower() == token]


@dataclass
class Snippet:
    path: str
    reason: str
    text: str


@dataclass
class ContextPlan:
    request: str
    snippets: list[Snippet] = field(default_factory=list)
    used_chars: int = 0
    budget_chars: int = DEFAULT_CONTEXT_CHARS

    def render(self) -> str:
        """Text for the model. Each block names its file and why it was chosen."""
        blocks = [f"--- {s.path} ({s.reason})\n{s.text}" for s in self.snippets]
        return "\n\n".join(blocks)


# ---- indexing ----------------------------------------------------------------

def _module_name(rel: str) -> str | None:
    if not rel.endswith(".py"):
        return None
    parts = rel[:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if parts else None


def _resolve(dotted: str, known: dict[str, str]) -> str | None:
    """Map a dotted module name to a project file, trying the longest prefix first."""
    parts = dotted.split(".")
    for length in range(len(parts), 0, -1):
        candidate = ".".join(parts[:length])
        if candidate in known:
            return known[candidate]
    return None


def _relative_base(rel: str, level: int) -> str | None:
    """Package a relative import is anchored to, from the importing file's path."""
    package = rel.split("/")[:-1]
    if level - 1 > len(package):
        return None
    base = package[: len(package) - (level - 1)]
    return ".".join(base) if base else ""


def _collect_symbols(tree: ast.Module, rel: str) -> list[Symbol]:
    symbols: list[Symbol] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols.append(Symbol(node.name, "function", rel, node.lineno, node.end_lineno or node.lineno))
        elif isinstance(node, ast.ClassDef):
            symbols.append(Symbol(node.name, "class", rel, node.lineno, node.end_lineno or node.lineno))
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    symbols.append(Symbol(f"{node.name}.{child.name}", "method", rel,
                                          child.lineno, child.end_lineno or child.lineno))
    return symbols


def build_index(scan: ProjectScan, max_file_bytes: int = 512 * 1024) -> CodeIndex:
    """Parse every indexed Python file in the scan. Files are read one at a time, and
    only metadata is kept. A file that fails to parse is recorded, not fatal."""
    index = CodeIndex(root=scan.root)
    py_files = [f.path for f in scan.files
                if f.kind == "source" and f.language == "Python" and f.size <= max_file_bytes]

    known: dict[str, str] = {}
    for rel in py_files:
        dotted = _module_name(rel)
        if dotted:
            known[dotted] = rel

    raw_imports: dict[str, tuple[list[str], list[str]]] = {}
    for rel in py_files:
        info = ModuleInfo(path=rel, module=_module_name(rel))
        index.modules[rel] = info
        full = os.path.join(scan.root, *rel.split("/"))
        try:
            source = Path(full).read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source, filename=rel)
        except (OSError, SyntaxError, ValueError) as error:
            info.parse_error = f"{type(error).__name__}: {error}"
            continue
        info.symbols = _collect_symbols(tree, rel)
        internal: list[str] = []
        external: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target = _resolve(alias.name, known)
                    (internal if target else external).append(target or alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = _relative_base(rel, node.level)
                    if base is None:
                        continue
                    prefix = ".".join(p for p in (base, node.module or "") if p)
                else:
                    prefix = node.module or ""
                    if prefix and _resolve(prefix, known) is None:
                        external.append(prefix.split(".")[0])
                target = _resolve(prefix, known) if prefix else None
                if target:
                    internal.append(target)
                for alias in node.names:  # "from pkg import submodule"
                    sub = _resolve(f"{prefix}.{alias.name}".strip("."), known)
                    if sub and sub != target:
                        internal.append(sub)
        raw_imports[rel] = (sorted({t for t in internal if t != rel}), sorted(set(external)))

    for rel, (internal, external) in raw_imports.items():
        index.modules[rel].imports = internal
        index.modules[rel].external = external
        for target in internal:
            index.importers.setdefault(target, set()).add(rel)
    return index


# ---- selection ---------------------------------------------------------------

def _tokens(text: str) -> set[str]:
    words = {w.lower() for w in _WORD.findall(text)} - STOPWORDS
    for word in list(words):           # snake_case and CamelCase parts also count
        words.update(p.lower() for p in word.split("_") if len(p) >= 3)
    return words


def _is_test_path(rel: str) -> bool:
    parts = rel.split("/")
    name = parts[-1]
    return "tests" in parts[:-1] or name.startswith("test_") or name.endswith("_test.py")


def _matched_symbols(info: ModuleInfo, words: set[str]) -> list[Symbol]:
    """Symbols the request refers to: a whole name, or two or more of its name parts."""
    matches = []
    for symbol in info.symbols:
        short = symbol.name.split(".")[-1].lower()
        if symbol.name.lower() in words or short in words:
            matches.append(symbol)
        elif len({part for part in short.split("_") if len(part) >= 3} & words) >= 2:
            matches.append(symbol)
    return matches


def _score_modules(index: CodeIndex, request: str) -> dict[str, tuple[float, str]]:
    """Score each module against the request. Returns {path: (score, reason)}."""
    words = _tokens(request)
    scores: dict[str, tuple[float, str]] = {}
    for rel, info in index.modules.items():
        hits: list[str] = []
        score = 0.0
        stem = rel.rsplit("/", 1)[-1][:-3].lower()
        if stem in words or (info.module and info.module.lower() in words):
            score += 3
            hits.append(f"name '{stem}'")
        for symbol in _matched_symbols(info, words):
            hits.append(f"'{symbol.name}'")
            score += 4
        for part in rel.split("/")[:-1]:
            if part.lower() in words:
                score += 1
                hits.append(f"folder '{part}'")
                break
        if score and _is_test_path(rel) and "test" not in words:
            score *= TEST_PATH_PENALTY
        if score:
            scores[rel] = (score, ", ".join(hits[:3]))
    return scores


def select_context(
    index: CodeIndex,
    request: str,
    *,
    budget_chars: int = DEFAULT_CONTEXT_CHARS,
    max_snippets: int = DEFAULT_MAX_SNIPPETS,
    max_matches: int = 4,
) -> ContextPlan:
    """Choose the code most relevant to ``request`` within ``budget_chars``.

    Direct matches come first. Their direct imports and importers follow as
    supporting context. Each file is read only when it is actually selected.
    """
    plan = ContextPlan(request=request, budget_chars=budget_chars)
    scores = _score_modules(index, request)
    if not scores:
        return plan

    primary = sorted(scores.items(), key=lambda kv: (-kv[1][0], kv[0]))[:max_matches]
    chosen: dict[str, str] = {}
    for rel, (_, reason) in primary:
        chosen.setdefault(rel, f"matches: {reason}")
    for rel, _ in primary:
        info = index.modules[rel]
        for neighbour in info.imports + sorted(index.importers.get(rel, ())):
            chosen.setdefault(neighbour, f"related to {rel}")

    for rel, reason in chosen.items():
        if len(plan.snippets) >= max_snippets:
            break
        pieces = _snippets_for(index, rel, request)
        for text in pieces:
            if len(plan.snippets) >= max_snippets:
                break
            if plan.used_chars + len(text) > budget_chars:
                return plan
            plan.snippets.append(Snippet(rel, reason, text))
            plan.used_chars += len(text)
    return plan


def _snippets_for(index: CodeIndex, rel: str, request: str) -> list[str]:
    """Source text for the symbols in ``rel`` that the request names; a short head
    of the file when none are named. Reads only this one file."""
    info = index.modules[rel]
    full = os.path.join(index.root, *rel.split("/"))
    try:
        lines = Path(full).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []

    words = _tokens(request)
    named = _matched_symbols(info, words)
    if not named:
        head = "\n".join(lines[:HEAD_LINES])
        return [f"{rel} (first {min(HEAD_LINES, len(lines))} lines)\n{head}"] if head else []

    pieces = []
    for symbol in named:
        body = "\n".join(lines[symbol.start - 1: symbol.end])
        if len(body) > MAX_SYMBOL_CHARS:
            body = body[:MAX_SYMBOL_CHARS] + "\n... (truncated)"
        pieces.append(f"{symbol.kind} {symbol.name} (lines {symbol.start}-{symbol.end})\n{body}")
    return pieces
