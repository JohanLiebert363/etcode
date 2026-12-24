"""/team: a Planner, a Builder, a Critic and a Boss work on one task in turn, sharing one text log.

The chat's own AI does most of the work. The Critic is another AI when one is ready, because a model is a
poor judge of its own mistakes. Claude Code (the `claude` program) can take part without an API key."""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from . import agents, ai, config, multi, subagents

CLAUDE_CODE = "claude-code"
CLAUDE_CODE_MODEL = "sonnet"
CLAUDE_CODE_TIMEOUT = 300
CRITICS = ("claude", CLAUDE_CODE, "openai", "gemini")   # best first; a small local model is a weak critic
ROLES = {
    "planner": "Give a short numbered plan for the team. Do not do the task itself.",
    "builder": "Follow the plan and produce the complete result, not only the first step.",
    "critic": "List the real mistakes and weak points in the Builder's work, most important first. "
              "Say so if you find none.",
    "boss": "Apply the Critic's fixes where they are right and write the complete final answer. "
            "The user keeps only your reply, so it must make sense without the log.",
}
SPECIALIST_ROLES = ("planner", "critic")   # specialists send short reports, too short for a complete result
USAGE = "Usage: /team your task  (or choose who does what: /team critic=claude builder=ollama:qwen3:8b your task)"


class TeamError(Exception):
    pass


@dataclass(frozen=True)
class Member:
    """Who does a role: an AI, Claude Code, or one of the specialists from /agent."""
    provider: str = ""
    model: str | None = None
    specialist: str = ""

    @property
    def label(self) -> str:
        if self.specialist:
            return f"{self.specialist} agent"
        if self.provider == CLAUDE_CODE:
            return f"Claude Code ({self.model or CLAUDE_CODE_MODEL})"
        return multi.label((self.provider, self.model))


def claude_code_path(root: Path) -> str | None:
    """The installed `claude` program. Windows also looks in the current folder, and a program that came
    with a project must not be started."""
    found = shutil.which("claude")
    if not found or Path(found).resolve().parent in (Path.cwd().resolve(), Path(root).resolve()):
        return None
    return found


def available(root: Path) -> list[str]:
    return config.configured_providers() + ([CLAUDE_CODE] if claude_code_path(root) else [])


def _parse_member(agent, role: str, text: str, ready: list[str]) -> Member:
    name, colon, model = text.partition(":")
    if name.lower() == CLAUDE_CODE:
        if CLAUDE_CODE not in ready:
            raise ValueError("Claude Code is not installed: there is no `claude` program in your PATH.")
        if colon and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", model):   # goes on a command line
            raise ValueError(f"Not a Claude Code model name: {model or '(nothing)'}")
        return Member(CLAUDE_CODE, model or None)
    if name.lower() not in config.PROVIDERS and text.lower() in agents.load_all(agent.ws.root):
        if role not in SPECIALIST_ROLES:
            raise ValueError(f"The {text.lower()} agent can only be the {' or the '.join(SPECIALIST_ROLES)}.")
        return Member(specialist=text.lower())
    try:
        provider, model = config.parse_model_ref(text)
    except ValueError as error:
        raise ValueError(f"{role}: {error} You can also use {CLAUDE_CODE}"
                         f"{', or a name from /agent' if role in SPECIALIST_ROLES else ''}.") from None
    if provider not in ready:
        raise ValueError(f"{provider} is not ready. {config.how_to_set_up(provider)}")
    return Member(provider, model)


def parse(agent, text: str) -> tuple[dict[str, Member], str]:
    """'critic=claude fix it' -> ({'critic': Member('claude')}, 'fix it')"""
    ready, chosen = available(agent.ws.root), {}
    while match := re.match(rf"\s*({'|'.join(ROLES)})=(\S*)\s*", text, re.IGNORECASE):
        role = match.group(1).lower()
        chosen[role] = _parse_member(agent, role, match.group(2), ready)
        text = text[match.end():]
    return chosen, text.strip()


def lineup(agent, chosen: dict[str, Member]) -> dict[str, Member]:
    """Fill the roles the user did not choose."""
    main = Member(agent.provider)
    ready = available(agent.ws.root)
    same = ("claude", CLAUDE_CODE) if agent.provider == "claude" else (agent.provider,)
    critic = next((Member(name) for name in CRITICS if name in ready and name not in same), main)
    return {role: chosen.get(role) or (critic if role == "critic" else main) for role in ROLES}


def _ask_claude_code(root: Path, model: str | None, system: str, prompt: str) -> str:
    program = claude_code_path(root)
    if not program:
        raise TeamError("Claude Code is not installed.")
    try:   # only the fixed role text is an argument; everything else goes through stdin
        done = subprocess.run([program, "-p", "--model", model or CLAUDE_CODE_MODEL, "--system-prompt", system,
                               "--no-session-persistence", "--strict-mcp-config", "--tools", ""], input=prompt, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=CLAUDE_CODE_TIMEOUT, cwd=tempfile.gettempdir())
    except subprocess.TimeoutExpired:
        raise TeamError(f"Claude Code did not answer within {CLAUDE_CODE_TIMEOUT} seconds.") from None
    if done.returncode != 0:
        raise TeamError((done.stderr.strip() or done.stdout.strip() or "Claude Code failed.")[:400])
    return done.stdout


def _ask(agent, role: str, member: Member, log: str) -> str:
    title = role.capitalize()
    system = (f"You are the {title} in a team of AI agents: {', '.join(r.capitalize() for r in ROLES)}. "
              f"You all work in one shared text log. Reply only as the {title}. {ROLES[role]} "
              "You have no tools: you cannot open or change files. If you need a file that is not in the log, "
              "say which one. Replies are shown as Markdown in a terminal.")
    if member.specialist:
        task = (f"You are the {title} of a team. {ROLES[role]} Work on the log below, not on the uncommitted "
                f"changes. Read project files where that helps.\n\n{log}")
        result = subagents.run_jobs(agent, [{"task": task, "agent": member.specialist}])[0]
        if isinstance(result, BaseException):
            raise result
        return result
    context = ""
    if agent.instructions():
        context += "Project instructions from the user (follow them):\n" + agent.instructions() + "\n\n"
    local = member.provider == "ollama"
    project = agent.project_map("ollama" if local else "claude").strip()
    if project:
        context += project + "\n\n"
    if member.provider == CLAUDE_CODE:
        return _ask_claude_code(agent.ws.root, member.model, system, context + log)
    kwargs = {"model": member.model} if member.model else {}
    if agent.effort:
        kwargs["effort"] = agent.effort
    # Streamed, so that a slow local model does not run into the time limit for a whole reply.
    reply = ai.chat(member.provider, [{"role": "system", "content": system}, {"role": "user", "content": context + log}],
                    notify=agent.ui.warn, on_text=lambda piece: None, **kwargs)
    agent.record_usage(reply.usage)
    return reply.content


def run(agent, members: dict[str, Member], task: str) -> str:
    """Let every member add to the log in turn. Returns the final answer and stores it in the conversation.
    When one AI fails, another one from the same team takes over, so no new provider sees the task."""
    agent.refresh_project_map()
    log, answers = f"[Task from the user]\n{task}", {}
    for role in ROLES:
        if role == "boss" and "critic" not in answers:
            agent.ui.warn("There is no criticism to apply, so the Builder's work is the result.")
            break
        others = [m for m in members.values() if not m.specialist and m != members[role]]
        for member in dict.fromkeys([members[role], *others]):
            try:
                with agent.ui.status(f"{role.capitalize()} is working: {member.label}..."):
                    answer = _ask(agent, role, member, log).strip()
                if not answer:
                    raise TeamError("empty reply")
            except Exception as error:
                agent.ui.warn(f"{role.capitalize()}: {member.label} failed: {str(error)[:400]}")
                continue
            answers[role] = answer
            log += f"\n\n[{role.capitalize()}]\n{answer}"
            agent.ui.show_model_answer(f"{role.capitalize()}: {member.label}", answer)
            break
        if role == "builder" and role not in answers:
            raise TeamError("Nobody could do the Builder's work. Your task was not added to the conversation.")
    if "critic" in answers and "boss" not in answers:
        agent.ui.warn("The Boss did not finish. The Builder's work and the criticism were kept.")
        final = f"{answers['builder']}\n\n[Criticism that is not applied yet]\n{answers['critic']}"
    else:
        final = answers.get("boss") or answers["builder"]
    agent.messages += [{"role": "user", "content": f"[I gave the team this task] {task}"},
                       {"role": "assistant", "content": f"[Result from the team; no files were changed]\n{final}"}]
    return final
