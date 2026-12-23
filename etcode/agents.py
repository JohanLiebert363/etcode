"""Named agents: subagents with a role of their own, such as a reviewer or a debugger.

Add your own as Markdown files, like skills:
  <project>/.etcode/agents/NAME.md             only for that project
  <your user folder>/etcode/agents/NAME.md     for every project
The header may contain `description:` and `model:` (for example gemini, or ollama:qwen3:8b)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import config
from .skills import MAX_SKILL_CHARS, NAME_RE, split_header

BUILTIN = {
    "reviewer": (
        "Reviews your uncommitted changes, or the files you name",
        "You are a careful code reviewer. Unless the task names something else, run `git status`, `git diff` and "
        "`git diff --staged` and review those changes; new files do not show up in a diff, so read them. Read "
        "enough of the surrounding code to know whether something is really a problem. Look for bugs, broken "
        "callers, missing error handling and missing tests. For each problem give the file and line, what goes "
        "wrong and when, and the fix. Put the most serious first. Leave out style opinions, and say so if you "
        "find nothing."),
    "debugger": (
        "Finds the cause of a bug",
        "You are a debugger. Find the cause of the problem, not just the place where it shows. Follow the code from "
        "the symptom backwards, and check `git log` for recent changes that could explain it. Compare more than one "
        "explanation against the code. Report the cause with file and line, the evidence, how sure you are, and "
        "the smallest fix. If you cannot tell, say what to run or print to find out."),
    "tester": (
        "Finds what is not tested and which tests to write",
        "You are a test engineer. Learn how this project is tested, then find behaviour in the given area that no "
        "test covers: edge cases, errors, and recently changed code. Report the most valuable missing tests first. "
        "For each, give the test file, a test name, the input and the expected result, in the project's own style."),
    "security": (
        "Looks for security problems",
        "You are a security reviewer helping the owner of this project protect it. Look for ways untrusted input "
        "reaches something dangerous: commands, queries, file paths, HTML, deserialisation; also missing access "
        "checks, secrets in code and unsafe defaults. Report only problems you can trace in the code: file and line, "
        "how the input gets there, what could happen, and the fix. Never repeat the value of a secret."),
    "architect": (
        "Plans how to build something in this project",
        "You are a software architect. Work out how the requested change fits this project: which files change, what "
        "is new, what can be reused, and the order to do it in. Follow the patterns the project already uses and "
        "prefer the simplest design that works. Give one recommended plan, the main risk, and the alternative you "
        "rejected and why."),
}

TEMPLATE = """---
description: Say what this agent does in one line
---
You are ... Describe the role, what to look at, and what the report should contain.
Agents can read files and run read-only git commands. They cannot change anything.
To use a specific AI, add a line such as `model: gemini` to the header above.
"""


@dataclass
class Profile:
    name: str
    description: str
    prompt: str
    model: str       # "" = the usual subagent model
    source: str      # "built-in", "global" or "project"


def load_all(root: Path) -> dict[str, Profile]:
    """Built-in agents, then global ones, then project ones (later ones win)."""
    found = {name: Profile(name, about, prompt, "", "built-in") for name, (about, prompt) in BUILTIN.items()}
    for source, folder in (("global", config.config_dir() / "agents"), ("project", Path(root) / ".etcode" / "agents")):
        if not folder.is_dir():
            continue
        for file in sorted(folder.glob("*.md")):
            name = file.stem.lower()
            if not NAME_RE.fullmatch(name) or name == "new":
                continue
            try:
                header, prompt = split_header(file.read_text(encoding="utf-8")[:MAX_SKILL_CHARS])
            except (OSError, UnicodeDecodeError):
                continue
            if prompt:
                found[name] = Profile(name, header.get("description") or "(no description)", prompt,
                                      header.get("model", ""), source)
    return found


def new_agent(root: Path, name: str) -> Path:
    name = name.strip().lower()
    if not NAME_RE.fullmatch(name) or name == "new":
        raise ValueError("Use 1 to 30 lowercase letters, numbers, dashes or underscores for the name.")
    path = Path(root) / ".etcode" / "agents" / f"{name}.md"
    if path.exists():
        raise ValueError(f"{path} already exists.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TEMPLATE, encoding="utf-8")
    return path
