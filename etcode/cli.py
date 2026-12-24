"""Command line entry point: `etcode` and `etcode keys`."""
from __future__ import annotations

import argparse
import atexit
import os
import re
import shlex
import sys
from pathlib import Path

from rich.markup import escape

import time

from . import (__version__, agents, ai, checks, config, context, mcp_tools, multi, ollama, sessions, skills, subagents,
               team, theme, transcript)
from .agent import Agent, add_usage, describe_usage, new_totals
from .attach import expand_mentions
from .tools import IGNORED_DIRS, Change, ToolError, Workspace, diff_stats
from .statusbar import StatusBar
from .ui import HELP_TEXT, TerminalUI

COMMANDS = {   # name -> what the / menu says about it
    "/help": "show all commands",
    "/ask": "several models answer side by side",
    "/team": "planner, builder, critic and boss do a task",
    "/agent": "run a specialist, such as reviewer or debugger",
    "/agents": "what subagents did, and their settings",
    "/model": "switch model",
    "/provider": "switch AI",
    "/effort": "how hard the AI thinks",
    "/context": "what fills the AI's memory",
    "/compact": "replace the conversation with a summary",
    "/clear": "forget the conversation",
    "/status": "provider, workspace and token use",
    "/map": "what the AI is told about this project",
    "/check": "run your tests after every change",
    "/plan": "plan a change without making it",
    "/propose": "show the diffs for a change",
    "/apply": "apply the last proposal",
    "/diff": "everything the AI changed",
    "/undo": "undo the last file change",
    "/rewind": "go back to an earlier message",
    "/auto": "apply file changes without asking",
    "/theme": "change the colours",
    "/skills": "list or make reusable prompts",
    "/mcp": "plug-in tools",
    "/scan": "scan the project",
    "/cd": "change the working folder",
    "/ls": "list files",
    "/run": "run a shell command yourself",
    "/save": "save this conversation",
    "/load": "restore a saved conversation",
    "/sessions": "list saved conversations",
    "/export": "save the conversation as Markdown",
    "/stream": "show replies as they are written",
    "/exit": "quit",
    "/quit": "quit",
}
APPLY_PROMPT = ("Put the team's result into the project files now. Read a file before you change it, create new files where "
                "the result says so, and change nothing else.")
RESERVED = {c[1:] for c in COMMANDS} | {"init"}

INIT_PROMPT = (
    "Look at this project: list the files, then read the main config files and a few key source files. "
    "Then create a concise ETCODE.md in the workspace root for future AI sessions. It should say what the "
    "project is, how to install, run and test it, the coding conventions you can see, and anything that "
    "should never be changed. Keep it under 60 lines and do not invent facts."
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="etcode", description="Etcode: an AI coding assistant for your terminal.")
    parser.add_argument("--version", action="version", version=f"etcode {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="[command]")
    keys = commands.add_parser("keys", help="open the page where you save your API keys")
    keys.add_argument("--port", type=int, default=5000)
    keys.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    local = commands.add_parser("local", help="set up an AI that runs on your own computer (Ollama)")
    local.add_argument("model", nargs="?", help="model to download, like qwen3:8b (default: choose from a list)")
    parser.add_argument("-w", "--workspace", default=".", help="folder the AI may read and change (default: current folder)")
    parser.add_argument("-p", "--provider", choices=list(config.PROVIDERS), help="skip the provider question")
    parser.add_argument("-c", "--continue", dest="continue_", action="store_true",
                        help="pick up your last conversation")
    parser.add_argument("--auto", action="store_true", help="apply file changes without asking (use /undo to revert)")
    parser.add_argument("--allow-commands", action="store_true",
                        help="let the AI run shell commands without asking (risky; commands are not sandboxed)")
    return parser.parse_args(argv)


def provider_options(names: list[str]) -> list[tuple[str, str]]:
    return [(name, f"{config.PROVIDERS[name]['label']}  ({config.model_for(name)})") for name in names]


def explain_error(error: BaseException, provider: str) -> str:
    """Turn a long provider error into something a person can act on."""
    text = str(error)
    lowered = text.lower()
    if ai.is_rate_limit(error):
        label = config.PROVIDERS.get(provider, {}).get("label", provider)
        lines = [f"{label} refused the request: rate limit or quota reached."]
        wait = ai.suggested_wait(error)
        if "perday" in lowered.replace(" ", "") or "insufficient_quota" in lowered:
            lines.append("This looks like a daily limit or an unpaid quota, so waiting a few minutes will not help.")
        elif wait:
            lines.append(f"It asked for a wait of about {wait:.0f} seconds.")
        lines.append("Etcode makes one request per step, and free plans allow only a few per minute "
                     "(Gemini's free tier allows 5).")
        lines.append("Options: wait a minute and press the up arrow to resend; set ETCODE_REQUESTS_PER_MINUTE=4 "
                     "so Etcode paces itself; switch AI with /provider; or turn on billing with the provider.")
        return "\n".join(lines)
    if (type(error).__name__ == "AuthenticationError" or "401" in text
            or "invalid api key" in lowered or "api key not valid" in lowered):
        return "The provider rejected your API key. Run `etcode keys` and paste it again."
    if len(text) > 800:
        text = text[:800] + "..."
    return f"{type(error).__name__}: {text}"


def _fence(text: str) -> str:
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


def for_windows(command: str) -> str:
    """ls, cat and pwd as the Windows command prompt knows them. Anything less simple is left as it is."""
    program, *words = command.split()
    paths = [word.replace("/", "\\") for word in words if not word.startswith("-")]
    flags = "".join(word[1:] for word in words if word.startswith("-"))
    if re.search(r"[\"'|<>&^%$*]", command) or set(flags) - set("lah"):
        return command
    if program == "ls":
        return " ".join(["dir"] + (["/a"] if "a" in flags else []) + paths)
    if program == "cat" and paths and not flags:
        return " ".join(["type"] + paths)
    return "cd" if command.strip() == "pwd" else command


def run_user_command(command: str, agent: Agent, ui: TerminalUI, pending: list, timeout: int = 120) -> None:
    """You typed !command: run it now and send its output with your next message."""
    if not command:
        ui.warn("Usage: !COMMAND  (for example: !git status)")
        return
    if os.name == "nt":
        command = for_windows(command)
    try:
        with ui.status("Running..."):
            result = agent.ws.run_command(command, timeout_seconds=timeout)
    except ToolError as error:
        ui.warn(str(error))
        return
    ui.show_command_output(command, result)
    fence = _fence(result)
    pending.append(f"[Output of a command I ran: {command}]\n{fence}\n{result}\n{fence}")
    ui.info("This output will be sent with your next message.")


def model_command(argument: str, agent: Agent, ui: TerminalUI) -> None:
    if argument.lower() == "default":
        config.MODEL_OVERRIDES.pop(agent.provider, None)
        ui.info(f"Now using {agent.provider} ({config.model_for(agent.provider)}).")
        return
    if not argument:
        def short(provider):
            return f"{provider}:{config.model_for(provider).split('/', 1)[-1]}"

        ready = config.configured_providers()
        values = [short(name) for name in ready]
        values += [f"ollama:{name}" for name in config.ollama_models()]
        options = [(value, value) for value in dict.fromkeys(values)]
        if not options:
            ui.warn("No AI is ready. Run `etcode keys` or `etcode local` in another terminal.")
            return
        ui.info("For a model that is not listed, type /model NAME or /model provider:NAME.")
        current = short(agent.provider)
        argument = ui.pick_option(options, default=current if agent.provider in ready else None, message="Model:")
    # A name without "provider:" belongs to the current provider. Ollama names contain colons too.
    if argument.split(":", 1)[0].lower() not in config.PROVIDERS:
        argument = f"{agent.provider}:{argument}"
    try:
        provider, model = config.parse_model_ref(argument)
    except ValueError as error:
        ui.warn(str(error))
        return
    if provider not in config.configured_providers():
        ui.warn(f"{provider} is not ready. {config.how_to_set_up(provider)}")
        return
    if provider == "ollama" and model:
        name = model.split("/", 1)[1]
        if not ollama.has_model(name, config.ollama_models()):
            ui.warn(f"{name} is not downloaded. Run `etcode local {name}` in another terminal first.")
            return
    if model:
        config.MODEL_OVERRIDES[provider] = model
    agent.provider = provider
    ui.info(f"Now using {provider} ({config.model_for(provider)}).")


def ask_command(argument: str, agent: Agent, ui: TerminalUI, pending: list) -> None:
    try:
        targets, question = multi.parse_targets(argument)
    except ValueError as error:
        ui.warn(str(error))
        return
    question, attached, notes = expand_mentions(question, agent.ws)
    ui.show_attachments(attached, notes)
    if pending:
        question += "\n\n" + "\n\n".join(pending)
    spent = dict(agent.usage)
    try:
        multi.ask(agent, targets, question)
    except KeyboardInterrupt:
        ui.warn("Cancelled.")
        return
    except multi.AskError as error:
        ui.warn(str(error))
        return
    pending.clear()
    ui.show_usage(f"This question: {agent.usage['prompt'] - spent['prompt']:,} in, "
                  f"{agent.usage['completion'] - spent['completion']:,} out. Session: {describe_usage(agent.usage)}.")
    autosave(agent, ui)


def agents_command(argument: str, agent: Agent, ui: TerminalUI) -> None:
    word, _, name = argument.partition(" ")
    word, name = word.lower(), name.strip()
    if word in ("on", "off") and not name:
        agent.subagents_on = word == "on"
    elif word == "model" and name:
        try:
            target = None if name.lower() == "same" else config.parse_model_ref(name)
        except ValueError as error:
            ui.warn(str(error))
            return
        if target and target[0] not in config.configured_providers():
            ui.warn(f"{target[0]} is not ready. {config.how_to_set_up(target[0])}")
            return
        agent.subagent_model = target
    elif argument:
        ui.warn("Usage: /agents  |  /agents on|off  |  /agents model claude|provider:model|same")
        return
    using = multi.label(agent.subagent_model) if agent.subagent_model else "the same AI as the chat"
    ui.info(f"Subagents are {'ON' if agent.subagents_on else 'OFF'} and use {using}.")
    if argument:
        return
    if not agent.subagent_runs:
        ui.info("None have run yet. The AI starts them for broad research, or ask it to.")
    for number, entry in enumerate(agent.subagent_runs, 1):
        totals = new_totals()
        for usage in entry["usage"]:
            add_usage(totals, usage)
        role = f"{entry['agent']}: " if entry.get("agent") else ""
        ui.info(f"{number}. [{entry['status']}] {role}{' '.join(entry['task'].split())[:80]}\n"
                f"   {entry['model']}, {entry['steps']} steps, {describe_usage(totals)}")


def agent_command(argument: str, agent: Agent, ui: TerminalUI, pending: list) -> None:
    """/agent NAME task: run one specialist and keep its report in the conversation."""
    name, _, task = argument.partition(" ")
    name, task = name.lower(), task.strip()
    if not name:
        for profile in agents.load_all(agent.ws.root).values():
            model = f", {profile.model}" if profile.model else ""
            ui.console.print(f"[bold {theme.now.accent}]{profile.name}[/]  {escape(profile.description)}  "
                             f"[dim]({profile.source}{escape(model)})[/dim]", highlight=False)
        ui.info("Run one with /agent NAME what to do. Make your own with /agent new NAME.")
        return
    if name == "new":
        try:
            path = agents.new_agent(agent.ws.root, task)
        except (ValueError, OSError) as error:
            ui.warn(str(error))
        else:
            ui.info(f"Created {path}. Edit it, then run it with /agent {path.stem}.")
        return
    question, attached, notes = expand_mentions(task or "Do your usual job on this project.", agent.ws)
    ui.show_attachments(attached, notes)
    if pending:
        question += "\n\n" + "\n\n".join(pending)
    agent.refresh_project_map()
    try:
        report = subagents.run_jobs(agent, [{"task": question, "agent": name}])[0]
    except KeyboardInterrupt:
        ui.warn("Cancelled.")
        return
    except ToolError as error:
        ui.warn(str(error))
        return
    if isinstance(report, BaseException):
        ui.warn(f"The {name} agent failed: {explain_error(report, agent.provider)}")
        return
    pending.clear()
    ui.show_model_answer(name, report)
    agent.messages += [{"role": "user", "content": f"[I asked the {name} agent] {question}"},
                       {"role": "assistant", "content": f"[Report from the {name} agent]\n{report}"}]
    autosave(agent, ui)
    ui.info(f"Session: {describe_usage(agent.usage)}. The report is in the chat, so you can say \"fix these\".")


def team_command(argument: str, agent: Agent, ui: TerminalUI, pending: list) -> None:
    """/team task: Planner, Builder, Critic and Boss work on one task in turn."""
    try:
        chosen, rounds, task = team.parse(agent, argument)
    except ValueError as error:
        ui.warn(str(error))
        return
    members = team.lineup(agent, chosen)
    if not task:
        ui.info("\n".join(f"{role.capitalize()}: {member.label}" for role, member in members.items()))
        ui.info(f"Available: {', '.join(team.available(agent.ws.root)) or 'none'}. "
                f"As planner or critic also: {', '.join(agents.load_all(agent.ws.root))}.\n{team.USAGE}")
        return
    # The user picked a local AI for this chat, so ask before a cloud critic they did not name sees the work.
    if agent.provider == "ollama" and "critic" not in chosen and members["critic"].provider != "ollama":
        if not ui.confirm(f"Send this task and the team's work to {members['critic'].label} for criticism? "
                          "(no = stay on your local AI)"):
            members["critic"] = team.Member(agent.provider)
    task, attached, notes = expand_mentions(task, agent.ws)
    ui.show_attachments(attached, notes)
    if pending:
        task += "\n\n" + "\n\n".join(pending)
    spent = dict(agent.usage)
    try:
        result = team.run(agent, members, task, rounds)
    except KeyboardInterrupt:
        ui.warn("Cancelled.")
        return
    except team.TeamError as error:
        ui.warn(str(error))
        return
    pending.clear()
    ui.show_usage(f"This task: {agent.usage['prompt'] - spent['prompt']:,} in, "
                  f"{agent.usage['completion'] - spent['completion']:,} out. Session: {describe_usage(agent.usage)}.")
    autosave(agent, ui)
    if "```" not in result or not ui.confirm("Have the AI put this result into your files? You approve each change."):
        ui.info("The result is in the chat. No files were changed; say \"apply this\" to have the AI do it later.")
        return
    try:
        agent.run_turn(APPLY_PROMPT)
    except Exception as error:   # model or network failure: the result is still in the chat
        ui.warn(f"Not finished: {explain_error(error, agent.provider)}")
    autosave(agent, ui)


def diff_command(argument: str, agent: Agent, ui: TerminalUI) -> None:
    """/diff: everything the AI changed since Etcode started in this folder."""
    changes = agent.ws.net_changes()
    if argument:
        wanted = argument.replace("\\", "/").removeprefix("./")
        changes = [c for c in changes if c.rel == wanted or c.rel.startswith(wanted.rstrip("/") + "/")]
    if not changes:
        ui.info(f"The AI has not changed {argument or 'any files'} in this session.")
        return
    ui.show_diffs(changes, [agent.ws.diff(change) for change in changes])
    added, removed = map(sum, zip(*(diff_stats(c.old, c.new) for c in changes)))
    ui.info(f"{len(changes)} file{'s' if len(changes) != 1 else ''}, +{added} -{removed}. "
            "/undo takes back the last change, /rewind goes back to an earlier message.")


def rewind_command(agent: Agent, ui: TerminalUI) -> None:
    """/rewind: pick an earlier message and go back to just before it."""
    points = agent.checkpoints()
    if not points:
        ui.info("There is no message to go back to. /rewind works for messages sent since Etcode was started "
                "or the conversation was compacted.")
        return

    def label(point) -> str:
        files = len(agent.ws.net_changes(point.changes))
        text = " ".join(point.typed.split())
        return (text if len(text) <= 60 else text[:57] + "...") + (
            f"  ({files} file{'s' if files != 1 else ''} changed since)" if files else "")

    options = [(str(number), label(point)) for number, point in enumerate(points)][::-1][:20]
    choice = ui.pick_option(options + [("", "Cancel")], default=options[0][0], message="Go back to before which message?")
    if not choice:
        return
    point = points[int(choice)]
    files = agent.ws.net_changes(point.changes)
    if files:
        names = ", ".join(c.rel for c in files[:5]) + (f" and {len(files) - 5} more" if len(files) > 5 else "")
        what = ui.pick_option([("both", f"The chat and the files ({names})"), ("chat", "Only the chat, keep the files"),
                               ("", "Cancel")], default="both", message="What should go back?")
        if not what:
            return
    else:
        what = "chat"
    done, kept = agent.rewind(point, files=what == "both")
    if done:
        ui.info(f"Files as they were before: {', '.join(done)}")
    if kept:
        ui.warn(f"Left alone, because they were changed after the AI's last edit: {', '.join(kept)}")
    if agent.commands_run > point.commands:
        ui.warn("The AI also ran commands since then. What those did is not undone.")
    if agent.messages:
        autosave(agent, ui)
    else:
        sessions.delete("last")
    ui.put_back(point.typed)
    ui.info("Your message is back in the input box. Change it and send it again, or delete it.")


def theme_command(argument: str, ui: TerminalUI) -> None:
    name = argument.lower() or ui.pick_option([(t.name, f"{t.name}: {t.about}") for t in theme.THEMES.values()],
                                              default=theme.now.name, message="Colours:")
    if name not in theme.THEMES:
        ui.warn(f"Choose one of: {', '.join(theme.THEMES)}")
        return
    theme.choose(name)
    ui.console.print(f"[bold {theme.now.accent}]This is the {name} theme.[/]")


def check_command(argument: str, agent: Agent, ui: TerminalUI, pending: list) -> None:
    root = agent.ws.root
    current = checks.get(root)
    if not argument and current:
        run_user_command(current, agent, ui, pending, timeout=checks.TIMEOUT)
        return
    if not argument:
        found = checks.suggest(root)
        if not found or not ui.interactive:
            ui.info("No check is set. Give the command that tests this project, for example: /check npm test")
            return
        argument = ui.pick_option([(c, c) for c in found] + [("", "Cancel")], default=found[0],
                                  message="Run which command after each change?")
        if not argument:
            return
    try:
        checks.save(root, None if argument.lower() == "off" else argument)
    except OSError as error:
        ui.warn(f"Could not save that: {error}")
        return
    if argument.lower() == "off":
        ui.info("Automatic checks are off for this folder.")
        return
    ui.info(f"After the AI changes files in this folder, `{argument}` runs without asking, and the AI gets up to "
            f"{checks.MAX_TRIES} tries to fix a failure. /check runs it now, /check off stops it.")
    if agent.auto_approve:
        ui.warn("Auto-approve is on too, so code the AI writes will run in this check before you have seen it.")


def mcp_command(argument: str, agent: Agent, ui: TerminalUI) -> None:
    if not mcp_tools.available():
        ui.warn("Plug-in tools need Python 3.11 or newer. Everything else works with this version.")
        return
    try:
        words = shlex.split(argument, posix=os.name != "nt")      # keep backslashes in Windows paths
        if os.name == "nt":
            words = [word.strip('"') for word in words]
        action, rest = (words[0].lower(), words[1:]) if words else ("", [])
        if action == "add" and len(rest) >= 2:
            mcp_tools.add(rest[0], rest[1], rest[2:])
            if agent.mcp:
                agent.mcp.disconnect(rest[0])
        elif action == "remove" and len(rest) == 1:
            mcp_tools.remove(rest[0])
            if agent.mcp:
                agent.mcp.disconnect(rest[0])
            ui.info(f"Removed {rest[0]}.")
            return
        elif action in ("trust", "untrust") and len(rest) == 2:
            mcp_tools.set_trusted(rest[0], rest[1], action == "trust")
            ui.info(f"{rest[1]} " + ("runs without asking now." if action == "trust" else "asks again."))
            return
        elif action == "reconnect":
            if agent.mcp:
                for name in list(agent.mcp.servers):
                    agent.mcp.disconnect(name)
        elif action:
            ui.warn("Usage: /mcp  |  /mcp add NAME COMMAND [ARGS]  |  /mcp add NAME https://...  |  /mcp remove NAME  |  "
                    "/mcp trust|untrust NAME TOOL  |  /mcp reconnect")
            return
        connect_mcp(agent, ui)
        servers = agent.mcp.servers if agent.mcp else {}
    except (ValueError, OSError) as error:
        ui.warn(str(error))
        return
    if not servers:
        ui.info("No plug-in tools yet. Add a server with /mcp add NAME COMMAND, for example:\n"
                "/mcp add files npx -y @modelcontextprotocol/server-filesystem .")
    for server in servers.values():
        names = [t.name + (" (trusted)" if mcp_tools.trusted(server.name, t.name) else "") for t in server.tools]
        ui.info(f"{server.name}: {server.status}" + (f", {server.error}" if server.error else "")
                + (f"\n   {', '.join(names)}" if names else ""))
    ui.info(f"Settings, including keys for servers: {mcp_tools.path()}")


def connect_mcp(agent: Agent, ui: TerminalUI) -> None:
    """Start the servers in mcp.json. Raises ValueError when that file is damaged."""
    if not mcp_tools.load():
        return
    if agent.mcp is None:
        agent.mcp = mcp_tools.Manager()
        atexit.register(agent.mcp.close)
    with ui.status("Connecting plug-in tools..."):
        agent.mcp.connect()


def _as_change(ws: Workspace, change) -> Change:
    """A proposed change as an entry for the undo stack. Called before it is applied."""
    path = ws.root / change.path
    old, _ = ws.load(path) if path.is_file() else (None, False)
    crlf = path.is_file() and b"\r\n" in path.read_bytes()
    new = None if change.new_content is None else change.new_content.replace("\r\n", "\n")
    return Change(path, change.path, old, new, crlf)


def handle_command(text: str, agent: Agent, ui: TerminalUI, pending: list) -> bool:
    """Run a slash command. Returns True when the program should exit."""
    command, _, argument = text.partition(" ")
    command, argument = command.lower(), argument.strip()

    if command in ("/exit", "/quit"):
        ui.console.print(f"[bold {theme.now.accent}]Goodbye![/]")
        return True
    if command == "/help":
        ui.console.print(HELP_TEXT)
    elif command == "/clear":
        agent.clear()
        pending.clear()
        sessions.delete("last")
        ui.info("Conversation cleared.")
    elif command == "/provider":
        if not argument:
            available = config.configured_providers()
            if len(available) < 2:
                ui.info("Only one provider is ready. Run `etcode keys` (cloud) or `etcode local` (your computer) "
                        "in another terminal to add another.")
            else:
                agent.provider = ui.pick_provider(provider_options(available), default=agent.provider)
                ui.info(f"Now using {agent.provider} ({config.model_for(agent.provider)}).")
        elif argument not in config.PROVIDERS:
            ui.warn("Usage: /provider openai | gemini | claude | ollama")
        elif argument not in config.configured_providers():
            ui.warn(f"{argument} is not ready. {config.how_to_set_up(argument)}")
        else:
            agent.provider = argument
            ui.info(f"Now using {argument} ({config.model_for(argument)}).")
    elif command == "/model":
        model_command(argument, agent, ui)
    elif command == "/ask":
        ask_command(argument, agent, ui, pending)
    elif command == "/agent":
        agent_command(argument, agent, ui, pending)
    elif command == "/team":
        team_command(argument, agent, ui, pending)
    elif command == "/diff":
        diff_command(argument, agent, ui)
    elif command == "/rewind":
        rewind_command(agent, ui)
    elif command == "/theme":
        theme_command(argument, ui)
    elif command == "/check":
        check_command(argument, agent, ui, pending)
    elif command == "/mcp":
        mcp_command(argument, agent, ui)
    elif command == "/agents":
        agents_command(argument, agent, ui)
    elif command == "/map":
        agent.refresh_project_map()
        text = agent.project_map(agent.provider).strip()
        ui.console.print(escape(text or "No project map: the folder is empty, or ETCODE_PROJECT_MAP=0 is set."))
    elif command == "/context":
        with ui.status("Measuring..."):
            view = context.view(agent, pending)
        ui.console.print(view)
    elif command == "/compact":
        try:
            with ui.status("Summarising..."):
                before, after = transcript.compact(agent)
        except KeyboardInterrupt:
            ui.warn("Cancelled. The conversation was kept.")
        except transcript.TranscriptError as error:
            ui.warn(str(error))
        except Exception as error:   # model or network failure: report, keep the session
            ui.warn(f"Not compacted: {explain_error(error, agent.provider)}")
        else:
            autosave(agent, ui)
            ui.info(f"Compacted from about {before:,} to {after:,} tokens.")
    elif command == "/export":
        try:
            path = transcript.export(agent, argument)
        except (transcript.TranscriptError, ToolError) as error:
            ui.warn(str(error))
        else:
            ui.info(f"Saved {agent.ws.rel(path)}. It includes anything you pasted into this conversation.")
    elif command == "/auto":
        if argument in ("on", "off"):
            agent.auto_approve = argument == "on"
        elif argument == "":
            agent.auto_approve = not agent.auto_approve
        else:
            ui.warn("Usage: /auto on | off")
            return False
        ui.info("Auto-approve is " + ("ON: file changes apply without asking (commands still ask)."
                                      if agent.auto_approve else "OFF: you approve each change."))
        if agent.auto_approve and checks.get(agent.ws.root):
            ui.warn("Your /check runs after each change, so code the AI writes will run before you have seen it.")
    elif command == "/undo":
        try:
            ui.info(agent.undo())
        except ToolError as error:
            ui.warn(str(error))
    elif command == "/cd":
        if not argument:
            ui.info(f"Workspace: {agent.ws.root}")
        else:
            target = Path(argument.strip("\"'")).expanduser()
            if not target.is_absolute():
                target = agent.ws.root / target
            try:
                new_ws = Workspace(target)
            except ToolError as error:
                ui.warn(str(error))
            else:
                agent.ws = new_ws
                ui.info(f"Workspace is now {new_ws.root}. Undo history from the old folder is no longer available.")
    elif command == "/ls":
        try:
            ui.console.print(escape(agent.ws.list_files(argument or ".", max_depth=1)))
        except ToolError as error:
            ui.warn(str(error))
    elif command == "/scan":
        from .scanner import ScanError, scan_project
        try:
            result = scan_project(argument or agent.ws.root)
        except ScanError as error:
            ui.warn(str(error))
        else:
            ui.console.print(escape(result.summary()))
    elif command == "/plan":
        from .planner import PlanError, make_plan
        if not argument:
            ui.warn("Usage: /plan <what you want changed>  (nothing is changed; the plan is only shown)")
        else:
            try:
                with ui.status("Planning..."):
                    plan = make_plan(agent.provider, str(agent.ws.root), argument)
            except PlanError as error:
                ui.warn(str(error))
            except Exception as error:   # model or network failure: report, keep the session
                ui.warn(f"Planning failed: {explain_error(error, agent.provider)}")
            else:
                ui.console.print(escape(plan.render()))
    elif command == "/propose":
        from .editor import propose
        from .planner import PlanError, make_plan
        if not argument:
            ui.warn("Usage: /propose <what you want changed>  (shows the diffs; nothing is written)")
        else:
            try:
                with ui.status("Planning..."):
                    plan = make_plan(agent.provider, str(agent.ws.root), argument)
                if plan.parse_error:
                    ui.console.print(escape(plan.render()))
                    agent.pending_proposal = None
                else:
                    with ui.status("Writing the changes..."):
                        proposal = propose(agent.provider, agent.ws.root, argument, plan)
                    agent.pending_proposal = proposal if proposal.changes else None
                    ui.console.print(escape(proposal.render()))
            except PlanError as error:
                ui.warn(str(error))
            except Exception as error:
                ui.warn(f"Proposing failed: {explain_error(error, agent.provider)}")
    elif command == "/apply":
        from .changes import ApplyError
        from .editor import apply_proposal
        proposal = getattr(agent, "pending_proposal", None)
        if proposal is None:
            ui.warn("Nothing to apply. Run /propose first.")
        else:
            applied = [_as_change(agent.ws, change) for change in proposal.changes]
            try:
                result = apply_proposal(agent.ws.root, proposal)
            except ApplyError as error:
                ui.warn(f"Not applied: {error}")
            else:
                agent.pending_proposal = None
                agent.ws.undo_stack += applied       # for /undo, /diff and /rewind
                note = f"Applied {len(result.written)} file(s): " + ", ".join(result.written)
                if result.backup_dir:
                    note += f". Originals kept in {result.backup_dir}"
                ui.console.print(escape(note))
    elif command == "/run":
        run_user_command(argument, agent, ui, pending)
    elif command == "/stream":
        if argument in ("on", "off"):
            agent.streaming = argument == "on"
        elif argument == "":
            agent.streaming = not agent.streaming
        else:
            ui.warn("Usage: /stream on | off")
            return False
        ui.info("Streaming is " + ("ON: replies appear as they are written." if agent.streaming
                                   else "OFF: replies appear when complete."))
    elif command == "/effort":
        levels = list(config.EFFORT_LEVELS)
        if argument.lower() in levels + ["default", "off"]:
            choice = argument.lower()
        elif argument == "":
            choice = ui.pick_option(
                [("default", "Default (the model decides)"), ("low", "Low: fastest, least thinking"),
                 ("medium", "Medium"), ("high", "High: slowest, most thinking")],
                default=agent.effort or "default", message="Reasoning effort:")
        else:
            ui.warn("Usage: /effort low | medium | high | default")
            return False
        agent.effort = choice if choice in levels else None
        ui.info("Effort: " + (agent.effort or "default"))
        if agent.effort and agent.provider not in ai.EFFORT_PROVIDERS:
            ui.warn(f"{agent.provider} ignores this for now. It works with Gemini and OpenAI.")
    elif command == "/skills":
        sub, _, name = argument.partition(" ")
        if sub.lower() == "new":
            try:
                path = skills.new_skill(agent.ws.root, name, RESERVED)
            except (ValueError, OSError) as error:
                ui.warn(str(error))
            else:
                ui.info(f"Created {path}. Edit it, then run it with /{path.stem}.")
        else:
            for skill in skills.load_all(agent.ws.root, RESERVED).values():
                ui.console.print(f"[bold {theme.now.accent}]/{skill.name}[/]  {escape(skill.description)}  "
                                 f"[dim]({skill.source})[/dim]", highlight=False)
            ui.info("Make your own with /skills new NAME. Project skills live in .etcode/skills/.")
    elif command == "/save":
        name = argument or time.strftime("session-%Y%m%d-%H%M")
        if not agent.messages:
            ui.warn("Nothing to save yet.")
        else:
            try:
                sessions.save(name, agent)
                ui.info(f"Saved as {name}. Restore it with /load {name}. It is stored on this computer "
                        "and includes everything in this conversation.")
            except (OSError, sessions.SessionError) as error:
                ui.warn(f"Could not save: {error}")
    elif command == "/load":
        if not argument:
            ui.warn("Usage: /load NAME  (see /sessions)")
        else:
            try:
                data = sessions.load(argument)
            except sessions.SessionError as error:
                ui.warn(str(error))
            else:
                restore_session(agent, ui, data)
    elif command == "/sessions":
        found = sessions.list_sessions()
        if not found:
            ui.info("No saved sessions yet. Use /save NAME.")
        for name, saved_at, count in found:
            ui.info(f"{name}  ({saved_at}, {count} messages)")
    elif command == "/status":
        ui.console.print(
            f"[dim]Provider: {agent.provider} ({escape(config.model_for(agent.provider))})\n"
            f"Workspace: {escape(str(agent.ws.root))}\n"
            f"Messages: {len(agent.messages)}, about {agent.estimated_tokens():,} tokens "
            f"(limit {config.MAX_CONTEXT_TOKENS:,})\n"
            f"Files changed: {agent.changes_applied}, commands run by the AI: {agent.commands_run}\n"
            f"Auto-approve files: {'on' if agent.auto_approve else 'off'}, "
            f"AI commands without asking: {'on' if agent.allow_commands else 'off'}, "
            f"streaming: {'on' if agent.streaming else 'off'}, effort: {agent.effort or 'default'}\n"
            f"Project instructions: {'ETCODE.md loaded' if agent.instructions() else 'none (try /init)'}\n"
            f"Tokens this session: {escape(describe_usage(agent.usage))}[/dim]"
        )
    return False


def menu_commands(agent: Agent) -> dict[str, str]:
    """Everything the / menu offers: commands, /init and skills."""
    found = {name: about for name, about in COMMANDS.items() if name != "/quit"}
    found["/init"] = "write an ETCODE.md for this project"
    for skill in skills.load_all(agent.ws.root, RESERVED).values():
        found[f"/{skill.name}"] = skill.description
    return found


def argument_options(agent: Agent, command: str, before: list[str], word: str) -> list[tuple[str, str]]:
    """What can follow a command, for the menu: [(whole word, description)]. `before` holds the words in between."""
    def ais(names=None) -> list[tuple[str, str]]:
        ready = config.configured_providers() if names is None else names
        found = [(name, config.PROVIDERS[name]["label"]) for name in ready]
        return found + ([(f"ollama:{name}", "on this computer") for name in config.ollama_models()]
                        if "ollama" in ready else [])

    def specialists():
        return [(p.name, p.description) for p in agents.load_all(agent.ws.root).values()]

    if command == "/team":
        role, equals, _ = word.partition("=")
        if any("=" not in earlier for earlier in before):
            return []           # the task has begun
        if not equals:
            return [(f"{name}=", "choose who does this") for name in team.ROLES] + [("rounds=", "how often to improve")]
        if role == "rounds":
            return [(f"rounds={n}", "") for n in range(1, team.MAX_ROUNDS + 1)]
        members = ais() + ([(team.CLAUDE_CODE, "Claude Code")] if team.claude_code_path(agent.ws.root) else [])
        return [(f"{role}={name}", about) for name, about in
                members + (specialists() if role in team.SPECIALIST_ROLES else [])]
    if command == "/agents" and before == ["model"]:
        return [("same", "the same AI as the chat")] + ais()
    if command == "/mcp" and len(before) == 1 and before[0] in ("remove", "trust", "untrust") and agent.mcp:
        return [(name, "") for name in agent.mcp.servers]
    if before:
        return []
    if command == "/ask":
        chosen, comma, _ = word.rpartition(",")
        used = chosen.split(",")
        return [(chosen + comma + name, about) for name, about in ais() if name not in used] + (
            [] if comma else [("all", "every AI you have set up")])
    if command == "/model":
        return ais() + [("default", "the usual model")]
    if command == "/provider":
        return [(name, config.model_for(name)) for name in config.configured_providers()]
    if command == "/agent":
        return specialists() + [("new", "make your own")]
    if command == "/load":
        return [(name, f"{saved_at}, {count} messages") for name, saved_at, count in sessions.list_sessions()]
    if command == "/check":
        return [(name, "") for name in checks.suggest(agent.ws.root)] + [("off", "stop checking")]
    if command == "/diff":
        return [(change.rel, change.summary) for change in agent.ws.net_changes()]
    if command == "/theme":
        return [(t.name, t.about) for t in theme.THEMES.values()]
    if command in ("/cd", "/ls"):
        head = word[:word.rfind("/") + 1]
        try:
            folders = sorted(entry.name for entry in (agent.ws.root / head).iterdir()
                             if entry.is_dir() and entry.name not in IGNORED_DIRS and " " not in entry.name)
        except OSError:
            return []
        return [(f"{head}{name}", "") for name in folders]
    fixed = {"/effort": [*config.EFFORT_LEVELS, "default"], "/auto": ["on", "off"], "/stream": ["on", "off"],
             "/agents": ["on", "off", "model"], "/skills": ["new"], "/mcp": ["add", "remove", "trust", "untrust"]}
    return [(name, "") for name in fixed.get(command, [])]


def start_facts(agent: Agent) -> list[tuple[str, str]]:
    """Lines for the start screen."""
    facts = [("AI", f"{config.PROVIDERS[agent.provider]['label']}, {config.model_for(agent.provider)}"),
             ("Folder", str(agent.ws.root))]
    try:
        head = (agent.ws.root / ".git" / "HEAD").read_text(encoding="utf-8").strip()
        facts.append(("Branch", head.removeprefix("ref: refs/heads/") if head.startswith("ref:") else head[:10]))
    except (OSError, UnicodeDecodeError):
        pass
    command = checks.get(agent.ws.root)
    if command:
        facts.append(("Check", command))
    facts.append(("Rules", "ETCODE.md" if agent.instructions() else "none yet, /init writes an ETCODE.md"))
    return facts


def expand_skill(text: str, agent: Agent, ui: TerminalUI):
    """If text is /skillname [details], return the prompt to send. Returns None if it is not a skill."""
    first, _, args = text.partition(" ")
    if not re.fullmatch(r"/[a-z0-9][a-z0-9_-]*", first.lower()):
        return None
    skill = skills.load_all(agent.ws.root, RESERVED).get(first[1:].lower())
    if skill is None:
        return None
    ui.info(f"Running skill /{skill.name}: {skill.description}")
    return skills.render(skill, args)


def restore_session(agent: Agent, ui: TerminalUI, data: dict) -> None:
    sessions.restore(agent, data)
    ui.info(f"Restored {len(data['messages'])} messages from {data.get('saved_at', 'an earlier session')}.")
    if data.get("workspace") and data["workspace"] != str(agent.ws.root):
        ui.warn(f"That conversation was in {data['workspace']}. You are in {agent.ws.root}. "
                "Use /cd to go back if you want the same files.")


def autosave(agent: Agent, ui: TerminalUI) -> None:
    if not config.AUTOSAVE or not agent.messages:
        return
    try:
        sessions.save("last", agent)
    except OSError as error:
        ui.warn(f"Could not autosave the conversation: {error}")


def run_once(agent: Agent, ui: TerminalUI, text: str, pending: list | None = None) -> None:
    typed = text
    ui.show_received(text)
    text, attached, notes = expand_mentions(text, agent.ws)
    ui.show_attachments(attached, notes)
    if pending:
        text = text + "\n\n" + "\n\n".join(pending)
    estimate = ai.estimate_tokens([{"content": text}])
    if estimate > config.MAX_CONTEXT_TOKENS:
        ui.warn(f"This input is about {estimate:,} tokens, more than the {config.MAX_CONTEXT_TOKENS:,} "
                "limit. The provider may reject it.")
    agent.run_turn(text, typed)
    if pending:
        pending.clear()


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.command == "keys":
        from .web import serve
        serve(port=args.port, open_browser=not args.no_browser)
        return 0
    interactive = sys.stdin.isatty()
    ui = TerminalUI(interactive)
    if args.command == "local":
        from . import localsetup
        try:
            return localsetup.run(ui, args.model)
        except KeyboardInterrupt:
            ui.warn("Stopped. Run `etcode local` again to continue; finished downloads are kept.")
            return 130

    try:
        ws = Workspace(args.workspace)
    except ToolError as error:
        ui.error(error)
        return 2

    configured = config.configured_providers()
    if not configured:
        ui.warn("No AI is ready. Run `etcode keys` to add an API key (or set OPENAI_API_KEY, GEMINI_API_KEY or "
                "ANTHROPIC_API_KEY), or run `etcode local` for a free AI on your own computer.")
        return 1
    if args.provider and args.provider not in configured:
        ui.warn(f"{args.provider} is not ready. {config.how_to_set_up(args.provider)}")
        return 1

    if interactive:
        theme.load()
        ui.banner()
    provider = args.provider
    if not provider:
        if len(configured) == 1 or not interactive:
            provider = configured[0]
        else:
            provider = ui.pick_provider(provider_options(configured), default=configured[0])
    agent = Agent(provider, ws, ui, auto_approve=args.auto, allow_commands=args.allow_commands,
                  streaming=config.STREAM and interactive)
    pending: list[str] = []
    if mcp_tools.available():
        try:
            connect_mcp(agent, ui)
        except ValueError as error:
            ui.warn(str(error))
        for server in agent.mcp.servers.values() if agent.mcp else ():
            if server.status != "ready":
                ui.warn(f"Plug-in tools from {server.name}: {server.status}. {server.error}")

    # Piped input: `cat big.txt | etcode`
    if not interactive:
        text = sys.stdin.read()
        if not text.strip():
            ui.warn("No input received.")
            return 1
        try:
            run_once(agent, ui, text)
        except Exception as error:
            ui.error(error, explain_error(error, provider))
            return 1
        return 0

    if args.continue_:
        try:
            restore_session(agent, ui, sessions.load("last"))
        except sessions.SessionError as error:
            ui.warn(f"{error} Starting a new conversation.")

    ui.start_screen(start_facts(agent))
    bar = StatusBar(agent)

    def toolbar(busy: bool):
        return bar.fragments(busy, ui.console.width)

    def options(command, before, word):
        return argument_options(agent, command, before, word)

    while True:
        try:
            bar.refresh()
            text = ui.read_input(toolbar, menu_commands(agent), options, agent.ws.file_names).strip()
        except (EOFError, KeyboardInterrupt):
            ui.console.print(f"\n[bold {theme.now.accent}]Goodbye![/]")
            return 0
        if not text:
            continue
        if text.startswith("!") and "\n" not in text:
            try:
                with ui.working():
                    run_user_command(text[1:].strip(), agent, ui, pending)
            except KeyboardInterrupt:
                ui.warn("Cancelled.")
            continue
        first_word = text.split(None, 1)[0].lower()
        if first_word == "/init" and "\n" not in text:
            text = INIT_PROMPT
        elif first_word not in COMMANDS and "\n" not in text and re.fullmatch(r"/[a-z0-9][a-z0-9_-]*", first_word):
            expanded = expand_skill(text, agent, ui)
            if expanded is None:
                ui.warn(f"Unknown command {first_word}. Type /help for commands or /skills for skills.")
                continue
            text = expanded
        elif first_word in COMMANDS and ("\n" not in text or first_word in ("/ask", "/agent", "/team")):
            try:
                with ui.working():
                    leave = handle_command(text, agent, ui, pending)
            except KeyboardInterrupt:
                ui.warn("Cancelled.")
                continue
            if leave:
                return 0
            continue
        changes_before = agent.changes_applied
        try:
            with ui.working():
                run_once(agent, ui, text, pending)
                autosave(agent, ui)
        except KeyboardInterrupt:
            ui.warn("Cancelled.")
        except Exception as error:
            ui.error(error, explain_error(error, agent.provider))
            if agent.changes_applied > changes_before:
                ui.info("Some file changes were applied before the error. Use /undo to revert them.")
            else:
                ui.info("Your message was not sent. Press the up arrow to bring it back.")


def run() -> None:
    """Console-script entry point."""
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nEtcode terminated.")
        sys.exit(130)
