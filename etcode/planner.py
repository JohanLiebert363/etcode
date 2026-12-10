"""Project planner (Phase 2.3).

Turns a coding request into a reviewable plan. The flow is fixed and runs once:
scan the project, index it, select the relevant code, make one model call that
asks for a structured plan, and check the plan's file paths against what the
scanner actually found. Nothing is written to disk here. Applying changes is
Phase 2.4, and it goes through validation.

Privacy: the selected source snippets are sent to the provider in use, the same
as the normal agent does when it reads files. Sensitive and binary files are
never selected (see scanner.py). Local RAG context is not used here.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from . import ai
from .codeindex import ContextPlan, build_index, select_context
from .scanner import ProjectScan, scan_project

VALID_ACTIONS = ("modify", "create", "delete", "review")

SYSTEM_PROMPT = """You are Etcode's planner. You plan code changes. You do not write code and you do not
claim that anything has been changed.

Reply with one JSON object and nothing else (no Markdown fences, no text before or after). Keys:
- "summary": one or two sentences saying what the request needs.
- "steps": ordered list of short strings describing the implementation plan.
- "files": list of {"path": string, "reason": string} for files that matter to the change.
- "changes": list of {"path": string, "action": "modify" | "create" | "delete" | "review",
  "description": string} describing each proposed change in plain words.
- "risks": list of strings (what could break, what to test).
- "questions": list of strings (anything you need the user to decide or confirm).

Only use paths that appear in the project summary or the code excerpts. Use "create" only for a
new file. If the excerpts are not enough to decide, say so in "questions" instead of guessing."""


class PlanError(Exception):
    """Planning cannot run at all (for example the folder cannot be scanned)."""


@dataclass
class Plan:
    request: str
    summary: str = ""
    steps: list[str] = field(default_factory=list)
    files: list[dict] = field(default_factory=list)
    changes: list[dict] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    unknown_paths: list[str] = field(default_factory=list)  # paths the model invented
    raw: str = ""                                            # kept when the reply was not JSON
    parse_error: str | None = None

    def render(self) -> str:
        if self.parse_error:
            return (f"The model's reply was not a valid plan ({self.parse_error}). "
                    f"Its reply, unchanged:\n\n{self.raw}")
        lines = [f"Request: {self.request}", "", self.summary or "(no summary)"]
        if self.steps:
            lines += ["", "Steps:"] + [f"{i}. {s}" for i, s in enumerate(self.steps, 1)]
        if self.files:
            lines += ["", "Files that matter:"] + [f"- {f['path']}: {f['reason']}" for f in self.files]
        if self.changes:
            lines += ["", "Proposed changes (not applied):"]
            lines += [f"- [{c['action']}] {c['path']}: {c['description']}" for c in self.changes]
        if self.risks:
            lines += ["", "Risks:"] + [f"- {r}" for r in self.risks]
        if self.questions:
            lines += ["", "Questions:"] + [f"- {q}" for q in self.questions]
        if self.unknown_paths:
            lines += ["", "Ignored paths that are not in the project: " + ", ".join(self.unknown_paths)]
        return "\n".join(lines)


def _strip_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    return re.sub(r"\s*```$", "", text).strip()


def _as_str_list(value) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def parse_plan(text: str, request: str, known_paths: set[str]) -> Plan:
    """Turn the model's reply into a Plan. A reply that is not valid JSON is kept
    as raw text so nothing the model said is lost. Paths that are not in the project
    are removed from the plan and listed, so the user can see them."""
    try:
        data = json.loads(_strip_fences(text))
    except (json.JSONDecodeError, ValueError) as error:
        return Plan(request=request, raw=text, parse_error=str(error))
    if not isinstance(data, dict):
        return Plan(request=request, raw=text, parse_error="reply is not a JSON object")

    unknown: list[str] = []

    def known(path: str) -> bool:
        if path in known_paths:
            return True
        if path not in unknown:
            unknown.append(path)
        return False

    files = []
    for item in data.get("files", []) if isinstance(data.get("files"), list) else []:
        if isinstance(item, dict) and isinstance(item.get("path"), str) and known(item["path"]):
            files.append({"path": item["path"], "reason": str(item.get("reason", ""))})

    changes = []
    for item in data.get("changes", []) if isinstance(data.get("changes"), list) else []:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            continue
        action = str(item.get("action", "")).lower()
        if action not in VALID_ACTIONS:
            action = "review"
        # "create" is the only action allowed to name a file that does not exist yet.
        if action != "create" and not known(item["path"]):
            continue
        changes.append({"path": item["path"], "action": action,
                        "description": str(item.get("description", ""))})

    return Plan(
        request=request,
        summary=str(data.get("summary", "")).strip(),
        steps=_as_str_list(data.get("steps")),
        files=files,
        changes=changes,
        risks=_as_str_list(data.get("risks")),
        questions=_as_str_list(data.get("questions")),
        unknown_paths=unknown,
    )


def build_messages(scan: ProjectScan, context: ContextPlan, request: str) -> list[dict]:
    project = scan.summary()
    excerpts = context.render() or "(no matching code found; plan from the project summary only)"
    user = (f"Project summary:\n{project}\n\n"
            f"Relevant code excerpts:\n{excerpts}\n\n"
            f"Request:\n{request}")
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


def make_plan(provider: str, root: str, request: str) -> Plan:
    """Run the planning flow once. Raises PlanError if the folder cannot be scanned.
    A failed model call propagates so the caller can report it."""
    request = request.strip()
    if not request:
        raise PlanError("Describe what you want changed.")
    try:
        scan = scan_project(root)
    except Exception as error:   # ScanError and anything unexpected from the filesystem
        raise PlanError(str(error)) from error

    index = build_index(scan)
    context = select_context(index, request)
    known_paths = {f.path for f in scan.files}

    reply = ai.chat(provider, build_messages(scan, context, request))
    return parse_plan(reply.content or "", request, known_paths)
