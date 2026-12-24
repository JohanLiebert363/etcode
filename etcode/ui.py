"""Everything the user sees and types in the terminal."""
from __future__ import annotations

import json
import time
from contextlib import contextmanager

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn
from rich.prompt import Prompt
from rich.rule import Rule
from rich.syntax import Syntax
from rich.text import Text

ACCENT = "dark_orange"
MAX_DIFF_LINES = 150
COLLAPSE_PASTE_LINES = 25      # pastes longer than this show as a short label
COLLAPSE_PASTE_CHARS = 2_000
BOLD = "bold dark_orange"

ETCODE_ASCII = """
███████╗████████╗ ██████╗  ██████╗ ██████╗ ███████╗
██╔════╝╚══██╔══╝██╔════╝ ██╔═══██╗██╔══██╗██╔════╝
█████╗     ██║   ██║      ██║   ██║██║  ██║█████╗
██╔══╝     ██║   ██║      ██║   ██║██║  ██║██╔══╝
███████╗   ██║   ╚██████╗ ╚██████╔╝██████╔╝███████╗
╚══════╝   ╚═╝    ╚═════╝  ╚═════╝ ╚══════╝
"""

HELP_TEXT = """\
[bold]Typing[/bold]
  Enter            send your message
  Alt+Enter        new line (Ctrl+J also works)
  Paste            any amount of text is fine and nothing is sent until you press Enter.
                   Big pastes show as [Pasted text #1: N lines]; the full text is sent.
  /                opens a menu of commands: keep typing to narrow it, Tab or the arrow keys pick,
                   Enter fills it in, Enter again sends
  @path/to/file    attach a file's contents to your message
  etcode --continue   pick up your last conversation
  cat big.txt | etcode      send a very large input without the prompt

[bold]Commands[/bold]
  /help            show this help
  /clear           forget the conversation
  /provider [NAME] switch AI: pick from a menu, or name it (openai, gemini, claude, ollama)
  /model [NAME]    switch model: menu, or name it (/model claude:claude-opus-5-5, /model default)
  /ask AI,AI TEXT  several models answer side by side (/ask claude,gemini why is this slow?)
  /agent NAME TEXT run a specialist: reviewer, debugger, tester, security, architect
                   /agent lists them, /agent new NAME makes your own
  /team TASK       Planner, Builder, Critic and Boss do a task in turn (/team critic=claude TASK);
                   /team alone shows who does what
  /check [COMMAND] run your tests after every change by the AI; /check runs them now, /check off stops
  /mcp             plug-in tools: /mcp add NAME COMMAND, /mcp remove NAME, /mcp trust|untrust NAME TOOL
  /agents          what subagents did; /agents on|off, /agents model NAME|same
  /map             show what the AI is told about this project
  /context         what fills the AI's memory and how much room is left
  /compact         replace a long conversation with a summary to free up space
  /export [FILE]   save the conversation as Markdown
  /stream \\[on|off] show replies as they are written
  /save [NAME]     save this conversation; /load NAME restores it; /sessions lists them
  /init            have the AI write an ETCODE.md with instructions for this project
  /effort [LEVEL]  how hard the AI thinks: low, medium, high, or default (Gemini and OpenAI)
  /skills          list skills (reusable prompts); run one with /NAME, make one with /skills new NAME
                   built in: /review /explain /fix /test /commit /plan
  /auto \\[on|off]   apply file changes without asking (commands still ask)
  /undo            undo the last file change
  /cd FOLDER       change the folder the AI works in
  /ls [FOLDER]     list files
  !COMMAND         run a shell command yourself; its output goes with your next message
                   (/run COMMAND does the same)
  /status          show provider, model, workspace, context size and token use
  /exit            quit"""


MENU_ROWS = 8      # room made above the input for the / menu


def _pin_to_bottom(session, menu_open) -> None:
    """Keep the input on the last lines of the terminal: free rows go above it, not below, so the / menu
    opens upwards and the input does not move. Adds the line above the input too."""
    from prompt_toolkit.filters import is_done
    from prompt_toolkit.layout import ConditionalContainer, Dimension, FloatContainer, Window, walk

    window = session.layout.current_window
    area = next((c for c in walk(session.layout.container) if isinstance(c, FloatContainer)), None)
    line = Window(height=1, char="\u2500", style="class:input-line")
    spacer = Window(height=lambda: Dimension(min=0, preferred=MENU_ROWS if menu_open() else 0))
    area.content.children[:0] = [ConditionalContainer(spacer, filter=~is_done), line]
    window.dont_extend_height = lambda: True


class _StreamView:
    """Shows the AI's text while it is being written. A spinner runs until the first word."""

    def __init__(self, ui):
        self.ui = ui
        self.text = ""
        self.shown = False
        self._status = ui.status("Thinking...")
        self._live = None
        self._last_draw = 0.0

    def __enter__(self):
        self._status.start()
        return self

    def write(self, piece: str) -> None:
        if not self.shown:
            self.shown = True
            self._status.stop()
            self.ui.console.print()
            self.ui.console.print(Rule(f"[bold {ACCENT}]ETCODE[/]", style=ACCENT, align="left"))
            self._live = Live(Markdown(""), console=self.ui.console, refresh_per_second=10,
                              vertical_overflow="visible")
            self._live.start()
        self.text += piece
        now = time.monotonic()
        if now - self._last_draw > 0.1:       # re-parsing Markdown on every word would be slow
            self._live.update(Markdown(self.text))
            self._last_draw = now

    def __exit__(self, *exc):
        if self._live is not None:
            self._live.update(Markdown(self.text))
            self._live.stop()
            self.ui.console.print(Rule(style=ACCENT))
        else:
            self._status.stop()
        return False


class TerminalUI:
    def __init__(self, interactive: bool = True):
        self.console = Console()
        self.interactive = interactive
        self._session = None
        self._pastes: dict[str, str] = {}
        self._paste_count = 0

    # ---- output ------------------------------------------------------------

    def banner(self, workspace) -> None:
        self.console.clear()
        self.console.print(ETCODE_ASCII, style=f"bold {ACCENT}", markup=False)
        self.console.print(f"[bold {ACCENT}]In terminal ai provider[/]")
        self.console.print(f"[dim]Made by Edin Tahiri.[/dim]")
        self.console.print(f"[dim]Workspace: {escape(str(workspace))}[/dim]")
        self.console.print(Rule(style=ACCENT))

    def status(self, text: str):
        return self.console.status(f"[bold {ACCENT}]{escape(text)}[/]", spinner="dots")

    def info(self, text: str) -> None:
        self.console.print(f"[dim]{escape(text)}[/dim]")

    def warn(self, text: str) -> None:
        self.console.print(f"[yellow]{escape(text)}[/yellow]")

    def error(self, error: BaseException, message: str | None = None) -> None:
        self.console.print("\n[bold red]ETCODE ERROR[/bold red]")
        text = message or f"{type(error).__name__}: {error}"
        self.console.print(f"[red]{escape(text)}[/red]")

    def show_answer(self, text: str) -> None:
        self.console.print()
        self.console.print(Rule(f"[bold {ACCENT}]ETCODE[/]", style=ACCENT, align="left"))
        self.console.print(Markdown(text))
        self.console.print(Rule(style=ACCENT))

    def show_model_answer(self, label: str, text: str) -> None:
        """One of several side-by-side answers."""
        self.console.print()
        self.console.print(Rule(f"[bold {ACCENT}]{escape(label)}[/]", style=ACCENT, align="left"))
        self.console.print(Markdown(text))

    def show_note(self, text: str) -> None:
        self.console.print(Markdown(text), style="dim")

    def show_received(self, text: str) -> None:
        lines = text.count("\n") + 1
        if lines > 1 or len(text) > 500:
            self.info(f"Received {lines:,} lines, {len(text):,} characters.")

    def show_attachments(self, attached, notes) -> None:
        for path, chars in attached:
            self.info(f"Attached {path} ({chars:,} characters)")
        for note in notes:
            self.warn(note)

    def tool_log(self, name: str, args: dict) -> None:
        target = args.get("path") or args.get("pattern") or args.get("command") or args.get("url") or ""
        self.console.print(f"[dim]  > {escape(name)} {escape(str(target))}[/dim]")

    def tool_error(self, text: str) -> None:
        self.console.print(f"[red]    {escape(text)}[/red]")

    def confirm(self, message: str) -> bool:
        return self.interactive and Prompt.ask(f"[bold {ACCENT}]{escape(message)}[/]", choices=["y", "n"],
                                               default="n", console=self.console) == "y"

    @contextmanager
    def download_progress(self, title: str):
        """Use as `with ui.download_progress(title) as update:` then call update(status, done, total)."""
        with Progress(TextColumn("{task.description}"), BarColumn(), DownloadColumn(), TransferSpeedColumn(),
                      console=self.console) as progress:
            task = progress.add_task(title, total=None)

            def update(status, done, total):
                if total:      # a model has several parts; show the one being downloaded
                    progress.update(task, completed=done, total=total)
            yield update

    # ---- commands ----------------------------------------------------------

    def show_command(self, command: str, auto: bool = False) -> None:
        note = "  (read-only, ran without asking)" if auto else ""
        self.console.print(f"[dim]  $ {escape(command)}{escape(note)}[/dim]")

    def show_usage(self, text: str) -> None:
        self.console.print(f"[dim]{escape(text)}[/dim]")

    def stream_reply(self):
        """Use as `with ui.stream_reply() as s:` then call s.write(text) as text arrives."""
        return _StreamView(self)

    def offer_fallback(self, current_label: str, options: list[tuple[str, str]], reason: str = "its limit"):
        """After a rate limit: pick another AI to continue with, or None to stop."""
        if not self.interactive:
            return None
        self.warn(f"{current_label} has reached {reason}.")
        choice = self.pick_provider(options + [("", "Stop here (I will try again later)")],
                                    default=options[0][0], message="Continue with another AI?")
        return choice or None

    def show_command_output(self, command: str, output: str) -> None:
        self.console.print(Panel(Text(output.rstrip() or "(no output)"), title=Text(f"$ {command}"),
                                 title_align="left", border_style="dim"))

    def confirm_command(self, command: str, folder: str):
        """Return ("yes" | "no", note). Commands are never auto-approved by /auto."""
        body = Syntax(command, "bash", theme="ansi_dark", word_wrap=True)
        self.console.print(Panel(body, title="Run command", title_align="left", border_style=ACCENT,
                                 subtitle=escape(f"in {folder}. Commands are not sandboxed."), subtitle_align="right"))
        if not self.interactive:
            self.warn("Not run: no terminal to ask for approval. Use --allow-commands to allow commands.")
            return "no", "Approval was not possible in non-interactive mode."
        answer = Prompt.ask(f"[bold {ACCENT}]Run this command?[/]", choices=["y", "n"], default="n",
                            console=self.console)
        if answer == "y":
            return "yes", ""
        note = Prompt.ask("What should the AI do instead? (Enter to skip)", default="",
                          show_default=False, console=self.console)
        return "no", note.strip()

    def confirm_tool(self, server: str, tool: str, args: dict):
        """A plug-in tool wants to run. Return ("yes" | "no" | "always", note)."""
        body = Syntax(json.dumps(args, indent=2, ensure_ascii=False), "json", theme="ansi_dark", word_wrap=True)
        self.console.print(Panel(body, title=f"{escape(server)}: {escape(tool)}", title_align="left", border_style=ACCENT,
                                 subtitle="plug-in tool (MCP)", subtitle_align="right"))
        if not self.interactive:
            self.warn("Not run: no terminal to ask for approval.")
            return "no", "Approval was not possible in non-interactive mode."
        self.console.print("[dim]y = run it   n = skip   a = always trust this tool, whatever it is given[/dim]")
        answer = Prompt.ask(f"[bold {ACCENT}]Run this tool?[/]", choices=["y", "n", "a"], default="n",
                            console=self.console)
        if answer != "n":
            return ("yes" if answer == "y" else "always"), ""
        note = Prompt.ask("What should the AI do instead? (Enter to skip)", default="",
                          show_default=False, console=self.console)
        return "no", note.strip()

    def confirm_site(self, host: str, url: str) -> bool:
        self.info(f"The AI wants to open {url}")
        if not self.interactive:
            self.warn("Not opened: no terminal to ask for approval.")
        return self.confirm(f"Allow {host} for this session?")

    # ---- file changes ------------------------------------------------------

    def show_change(self, change, diff: str) -> None:
        title = {"create": "Create file", "edit": "Edit file", "delete": "Delete file"}[change.kind]
        lines = diff.splitlines()
        shown = "\n".join(lines[:MAX_DIFF_LINES])
        if len(lines) > MAX_DIFF_LINES:
            shown += f"\n... {len(lines) - MAX_DIFF_LINES} more diff lines not shown"
        body = Syntax(shown, "diff", theme="ansi_dark", word_wrap=True)
        self.console.print(Panel(body, title=f"{title}: {escape(change.rel)}", title_align="left",
                                 border_style=ACCENT, subtitle=escape(change.summary), subtitle_align="right"))

    def confirm_change(self, change, diff: str):
        """Return ("yes" | "no" | "always", note)."""
        self.show_change(change, diff)
        if not self.interactive:
            self.warn("Not applied: no terminal to ask for approval. Use --auto to allow changes.")
            return "no", "Approval was not possible in non-interactive mode."
        self.console.print("[dim]y = apply   n = skip   a = apply this and all later changes[/dim]")
        answer = Prompt.ask(f"[bold {ACCENT}]Apply this change?[/]", choices=["y", "n", "a"],
                            default="n", console=self.console)
        if answer == "y":
            return "yes", ""
        if answer == "a":
            self.warn("Auto-approve is on for this session. Use /undo to revert changes.")
            return "always", ""
        note = Prompt.ask("What should the AI do instead? (Enter to skip)", default="",
                          show_default=False, console=self.console)
        return "no", note.strip()

    # ---- input -------------------------------------------------------------

    def pick_provider(self, options: list[tuple[str, str]], default: str | None = None,
                      message: str = "Select provider:") -> str:
        return self.pick_option(options, default, message)

    def pick_option(self, options: list[tuple[str, str]], default: str | None = None,
                    message: str = "Choose:") -> str:
        """Arrow-key menu. options is [(value, label), ...]. If the menu cannot run
        (library missing), fall back to typing the name."""
        try:
            from InquirerPy import inquirer
            from InquirerPy.base.control import Choice
            from InquirerPy.utils import get_style
        except ImportError:
            typed = Prompt.ask(f"[bold {ACCENT}]{escape(message)}[/]", choices=[v or "stop" for v, _ in options],
                               default=default or options[0][0], console=self.console)
            return "" if typed == "stop" else typed

        style = get_style({"question": "#efb679", "questionmark": "#ff8c00", "pointer": "#ff8c00 bold",
                           "answer": "#ff8c00 bold", }, style_override=False)
        return inquirer.select(
            message=message,
            choices=[Choice(value=value, name=label) for value, label in options],
            default=default,
            pointer=">",
            instruction="(arrow keys, Enter to confirm)",
            style=style,
        ).execute()

    def read_input(self, toolbar=None, commands=None) -> str:
        """Multi-line prompt. Enter sends, Alt+Enter adds a line. Big pastes are collapsed to a
        label while typing (redrawing thousands of lines freezes the terminal) and expanded on send.
        Typing / opens a menu of commands ({"/name": description})."""
        if self._session is None:
            from prompt_toolkit import PromptSession
            from prompt_toolkit.application import get_app
            from prompt_toolkit.filters import Condition
            from prompt_toolkit.keys import Keys
            from prompt_toolkit.key_binding import KeyBindings
            from prompt_toolkit.styles import Style

            from .complete import CommandCompleter, is_command_start, matches

            keys = KeyBindings()
            self._completer = CommandCompleter()
            typing_command = Condition(lambda: is_command_start(get_app().current_buffer.text))

            @keys.add("enter")
            def _send(event):
                buffer = event.current_buffer
                menu = buffer.complete_state
                picked = menu.current_completion if menu else None
                if picked is None and menu and buffer.text.lower() not in self._completer.commands:
                    picked = next(iter(menu.completions), None)     # /sta + Enter means the first match
                if picked:    # fill it in only: the command may need text, and /clear should not run by a slip
                    buffer.apply_completion(picked)
                    buffer.insert_text(" ")
                else:
                    buffer.validate_and_handle()

            @keys.add("backspace", filter=typing_command)
            def _backspace(event):     # deleting closes the menu, so open it again
                buffer = event.current_buffer
                buffer.delete_before_cursor(event.arg)
                if matches(buffer.text, self._completer.commands):
                    buffer.start_completion(select_first=False)

            @keys.add("escape", "enter")
            @keys.add("c-j")
            def _newline(event):
                event.current_buffer.insert_text("\n")

            @keys.add(Keys.BracketedPaste)
            def _paste(event):
                data = event.data.replace("\r\n", "\n").replace("\r", "\n")
                lines = data.count("\n") + 1
                if lines > COLLAPSE_PASTE_LINES or len(data) > COLLAPSE_PASTE_CHARS:
                    self._paste_count += 1
                    label = f"[Pasted text #{self._paste_count}: {lines:,} lines]"
                    self._pastes[label] = data
                    event.current_buffer.insert_text(label)
                else:
                    event.current_buffer.insert_text(data)

            self._session = PromptSession(
                message=[("fg:#ff8c00 bold", "> ")],
                multiline=True,
                key_bindings=keys,
                completer=self._completer,
                complete_while_typing=typing_command,
                reserve_space_for_menu=0,               # _pin_to_bottom makes the room instead
                prompt_continuation=lambda width, line, wrap: "  ",
                style=Style.from_dict({
                    "bottom-toolbar": "noreverse fg:#8a7a6a bg:default",
                    "input-line": "bold fg:#ff8c00",
                    "completion-menu.completion": "fg:#efb679 bg:#2a2420",
                    "completion-menu.completion.current": "noreverse bold fg:#1a1410 bg:#ff8c00",
                    "completion-menu.meta.completion": "fg:#a09080 bg:#2a2420",
                    "completion-menu.meta.completion.current": "noreverse fg:#1a1410 bg:#efb679",
                }),
                mouse_support=False,
            )
            _pin_to_bottom(self._session, typing_command)
        self._completer.commands = commands or {}
        self.console.print()
        text = self._session.prompt(bottom_toolbar=toolbar)
        for label, data in self._pastes.items():
            text = text.replace(label, data)
        return text
