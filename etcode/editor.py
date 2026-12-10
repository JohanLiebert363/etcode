"""Proposed edits (Phase 2.5).

Takes a Plan from the planner and asks the model for the complete new content of
each file the plan changes. Each result becomes a FileChange and goes through the
Phase 2.4 validation, so a proposal can be reviewed (diff, syntax check, path
checks) before anything is applied. Proposing writes nothing. Applying is a
separate step (apply_proposal) that checks the files again first.

Privacy: the current content of each file the plan touches is sent to the
provider in use, the same as the normal agent does when it edits files.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from . import ai, changes
from .changes import ApplyError, FileChange, ValidationReport
from .planner import Plan

MAX_EDIT_SOURCE_BYTES = 256 * 1024      # files larger than this are not sent for editing

EDIT_SYSTEM_PROMPT = """You edit one file for Etcode. Reply with the complete new content of the file
and nothing else: no explanation, no Markdown fences, no text before or after. Make only the change
described. Keep everything else in the file exactly as it is. If the change cannot be made safely
from the file alone, reply with exactly: CANNOT_EDIT"""


@dataclass
class Proposal:
    request: str
    plan: Plan
    report: ValidationReport
    changes: list[FileChange] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)   # (path, reason)

    def render(self) -> str:
        lines = [f"Proposal for: {self.request}", ""]
        if self.report.diffs:
            lines.append(self.report.summary())
            for diff in self.report.diffs:
                if diff.text:
                    lines += ["", diff.text.rstrip()]
        if self.report.problems:
            lines += ["", "Refused by validation:"]
            lines += [f"- {path}: {msg}" for path, msg in self.report.problems]
        if self.skipped:
            lines += ["", "Not proposed:"] + [f"- {path}: {why}" for path, why in self.skipped]
        if not self.changes:
            lines += ["", "Nothing to apply."]
        else:
            lines += ["", "Nothing has been written. Type /apply to apply the proposal that is valid."]
        return "\n".join(lines)


def _clean_reply(text: str) -> str:
    text = (text or "").strip()
    fenced = re.fullmatch(r"```[a-zA-Z0-9_+-]*\n(.*?)\n?```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    return text


def _ask_for_content(provider: str, path: str, action: str, description: str, current: str) -> str | None:
    """Return the new file content, or None when the model declines."""
    if action == "create":
        user = f"Create the new file {path}.\nChange: {description}"
    else:
        user = f"File: {path}\nChange: {description}\n\nCurrent content:\n{current}"
    reply = ai.chat(provider, [{"role": "system", "content": EDIT_SYSTEM_PROMPT},
                               {"role": "user", "content": user}])
    text = _clean_reply(reply.content)
    if not text or text == "CANNOT_EDIT":
        return None
    return text if text.endswith("\n") else text + "\n"


def propose(provider: str, root: str | Path, request: str, plan: Plan) -> Proposal:
    """Build validated file changes for a plan. Model failures propagate to the caller."""
    base = Path(root).resolve()
    proposal = Proposal(request=request, plan=plan, report=ValidationReport())
    candidates: list[FileChange] = []
    early_problems: list[tuple[str, str]] = []   # found before validation; merged in below

    for item in plan.changes:
        path, action, description = item["path"], item["action"], item["description"]
        if action == "review":
            proposal.skipped.append((path, "marked for review; not edited automatically"))
            continue
        if action == "delete":
            try:
                candidates.append(changes.make_change(base, path, "delete"))
            except ApplyError as error:
                early_problems.extend(error.problems)
            continue

        if action == "modify":
            target = base.joinpath(*path.split("/"))
            if not target.is_file():
                early_problems.append((path, "file does not exist"))
                continue
            if target.stat().st_size > MAX_EDIT_SOURCE_BYTES:
                proposal.skipped.append((path, f"larger than {MAX_EDIT_SOURCE_BYTES} bytes; edit by hand"))
                continue
            try:
                current = target.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                proposal.skipped.append((path, "not readable as UTF-8 text"))
                continue
        else:
            current = ""

        content = _ask_for_content(provider, path, action, description, current)
        if content is None:
            proposal.skipped.append((path, "the model declined to edit this file"))
            continue
        if content == current:
            proposal.skipped.append((path, "no change needed"))
            continue
        try:
            candidates.append(changes.make_change(base, path, action, content))
        except ApplyError as error:
            early_problems.extend(error.problems)

    proposal.report = changes.validate(base, candidates)
    proposal.report.problems = early_problems + proposal.report.problems
    # Only changes that passed validation can be applied.
    refused = {path for path, _ in proposal.report.problems}
    proposal.changes = [c for c in candidates if c.path not in refused]
    return proposal


def apply_proposal(root: str | Path, proposal: Proposal) -> changes.ApplyResult:
    """Apply a proposal. Validation runs again inside changes.apply, so a file edited
    after the proposal was made is refused, not overwritten."""
    if not proposal.changes:
        raise ApplyError([("(proposal)", "nothing valid to apply")])
    return changes.apply(root, proposal.changes)
