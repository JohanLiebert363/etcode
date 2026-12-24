"""Everything the user sees and types in the terminal."""
from __future__ import annotations

import io
import json
import os
import time
from contextlib import contextmanager
from functools import lru_cache

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn
from rich.prompt import Prompt
from rich.rule import Rule
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from . import __version__, config, livebox, theme

MAX_DIFF_LINES = 150
COLLAPSE_PASTE_LINES = 25      # pastes longer than this show as a short label
COLLAPSE_PASTE_CHARS = 2_000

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
  Enter            send your message (while the AI works: send it after this reply)
  Ctrl+C           stop the AI while it works
  Alt+Enter        new line (Ctrl+J also works)
  Paste            any amount of text is fine and nothing is sent until you press Enter.
                   Big pastes show as [Pasted text #1: N lines]; the full text is sent.
  /                opens a menu of commands: keep typing to narrow it, Tab or the arrow keys pick,
                   Enter fills it in, Enter again sends
  @path/to/file    attach a file's contents to your message; @ opens a menu of files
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
  /team TASK       Planner, Builder, Critic and Boss do a task (/team critic=claude rounds=3 TASK);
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
  /diff [FILE]     everything the AI changed in this session
  /rewind          go back to an earlier message, with or without the files
  /theme [NAME]    change the colours
  /undo            undo the last file change
  /projects        switch to a recent project or make a new one
  /cd FOLDER       change the folder the AI works in
  /ls [FOLDER]     list files
  !COMMAND         run a shell command yourself; its output goes with your next message
                   (/run COMMAND does the same)
  /status          show provider, model, workspace, context size and token use
  /exit            quit"""


MENU_ROWS = 8      # room made above the input for the / menu


@lru_cache(maxsize=None)
def _prompt_style(chosen: theme.Theme):
    from prompt_toolkit.styles import Style

    return Style.from_dict(chosen.prompt_style())


def _pin_to_bottom(session, menu_open, preview, status, queued) -> None:
    """Keep the input on the last lines of the terminal: free rows go above it, not below, so the / menu
    opens upwards and the input does not move. Adds the line above the input too, and what is shown while
    the AI works: preview() is the end of its reply, status() the spinner, queued() the waiting messages."""
    from prompt_toolkit.filters import Condition, is_done
    from prompt_toolkit.formatted_text import ANSI
    from prompt_toolkit.layout import (ConditionalContainer, Dimension, FloatContainer, FormattedTextControl,
                                       Window, walk)

    def block(text, style="", ansi=False):
        def height():
            lines = text().count("\n") + 1
            return Dimension(min=0, preferred=lines, max=lines)
        control = FormattedTextControl(lambda: ANSI(text()) if ansi else text())
        return ConditionalContainer(Window(control, height=height, style=style),
                                    filter=~is_done & Condition(lambda: bool(text())))

    window = session.layout.current_window
    area = next((c for c in walk(session.layout.container) if isinstance(c, FloatContainer)), None)
    line = Window(height=1, char="\u2500", style="class:input-line")
    spacer = Window(height=lambda: Dimension(min=0, preferred=MENU_ROWS if menu_open() else 0))
    area.content.children[:0] = [block(preview, ansi=True), ConditionalContainer(spacer, filter=~is_done),
                                 block(status, "class:status"), block(queued, "class:queued"), line]
    window.dont_extend_height = lambda: True


class _Status:
    """A spinner: next to the input box when that can stay on screen, otherwise on its own."""

    def __init__(self, ui, text: str):
        self.ui, self.text = ui, text
        self._box = self._alone = None

    def start(self) -> None:
        self._box = self.ui._show_box()
        if self._box:
            self._box.statuses.append(self)
        else:
            self._alone = self.ui.console.status(f"[bold {theme.now.accent}]{escape(self.text)}[/]", spinner="dots")
            self._alone.start()

    def stop(self) -> None:
        if self._alone:
            self._alone.stop()
        elif self._box and self in self._box.statuses:
            self._box.statuses.remove(self)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False


class _StreamView:
    """Shows the AI's text while it is being written. A spinner runs until the first word. With the input
    box on screen, the end of the text is shown above the box and the whole reply is printed when complete."""

    def __init__(self, ui):
        self.ui = ui
        self.text = ""
        self.shown = False
        self._status = ui.status("Thinking...")
        self._live = self._box = None
        self._next_draw = 0.0

    def __enter__(self):
        self._status.start()
        return self

    def write(self, piece: str) -> None:
        if not self.shown:
            self.shown = True
            self._status.stop()
            self._box = self.ui._box
            if self._box:
                self._status = self.ui.status("Writing...")
                self._status.start()
            else:
                self._title()
                self._live = Live(Markdown(""), console=self.ui.console, refresh_per_second=10,
                                  vertical_overflow="visible")
                self._live.start()
        self.text += piece
        started = time.monotonic()
        if started < self._next_draw:       # re-parsing Markdown on every word would be slow
            return
        if self._box:
            self._box.preview = self.ui._last_lines(self.text)
        else:
            self._live.update(Markdown(self.text))
        now = time.monotonic()
        self._next_draw = now + max(0.1, 4 * (now - started))    # long replies are drawn less often

    def replace(self, text: str) -> None:
        """Show this instead of what was streamed."""
        self.text = text

    def _title(self) -> None:
        self.ui.console.print()
        self.ui.console.print(Rule(f"[bold {theme.now.accent}]ETCODE[/]", style=theme.now.accent, align="left"))

    def __exit__(self, *exc):
        self._status.stop()
        if self._box:
            self._box.preview = ""
            if not self.text.strip():
                return False
            self._title()
            self.ui.console.print(Markdown(self.text))
        elif self._live:
            self._live.update(Markdown(self.text))
            self._live.stop()
        if self.shown:
            self.ui.console.print(Rule(style=theme.now.accent))
        return False


class TerminalUI:
    def __init__(self, interactive: bool = True):
        self.console = Console()
        self.interactive = interactive
        self._session = None
        self._pastes: dict[str, str] = {}
        self._paste_count = 0
        self._working = False              # the AI is busy, so the input box may stay on screen
        self._box: livebox.LiveBox | None = None
        self._box_failed = False
        self._interrupted = False          # Ctrl+C was pressed in the box
        self._queue: list[str] = []        # messages sent while the AI was busy
        self._draft = ""                   # typed but not sent yet
        self._toolbar = None

    # ---- output ------------------------------------------------------------

    def banner(self) -> None:
        self.console.clear()
        logo = ETCODE_ASCII.strip("\n").split("\n")
        self.console.print()
        if self.console.width > max(map(len, logo)) + 2:
            for line, color in zip(logo, theme.now.logo):
                self.console.print(Text("  " + line, style=f"bold {color}"))
        else:
            self.console.print(f"  [bold {theme.now.accent}]ETCODE[/]")
        self.console.print(f"  [dim]AI in your terminal. Made by Edin Tahiri. Version {__version__}[/dim]\n")

    def start_screen(self, facts: list[tuple[str, str]]) -> None:
        """What you are working with, and how to begin."""
        table = Table.grid(padding=(0, 2))
        table.add_column(style=f"bold {theme.now.accent}", no_wrap=True)
        table.add_column(overflow="fold")
        for name, value in facts:
            table.add_row("  " + name, Text(value))
        self.console.print(table)
        self.console.print("\n  [dim]Type what you want to do. / opens the commands, @ attaches a file, "
                           "! runs a command.[/dim]")

    def status(self, text: str):
        return _Status(self, text)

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
        self.console.print(Rule(f"[bold {theme.now.accent}]ETCODE[/]", style=theme.now.accent, align="left"))
        self.console.print(Markdown(text))
        self.console.print(Rule(style=theme.now.accent))

    def show_model_answer(self, label: str, text: str) -> None:
        """One of several side-by-side answers."""
        self.console.print()
        self.console.print(Rule(f"[bold {theme.now.accent}]{escape(label)}[/]", style=theme.now.accent, align="left"))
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

    def ask_text(self, message: str) -> str:
        """One line of text; empty to cancel."""
        return self._ask(f"[bold {theme.now.accent}]{escape(message)}[/] [dim](Enter alone cancels)[/dim]", default="",
                         show_default=False, console=self.console)

    def confirm(self, message: str) -> bool:
        return self.interactive and self._ask(f"[bold {theme.now.accent}]{escape(message)}[/]", choices=["y", "n"],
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

    def show_result(self, result: str, limit: int = 12) -> None:
        """The start of what a command of the AI printed."""
        lines = [line for line in result.splitlines() if line.strip() and line != "--- stdout ---"]
        if lines[:1] == ["exit code: 0"]:
            lines = lines[1:]
        more = len(lines) - limit
        for line in lines[:limit]:
            self.console.print(Text("    " + line[:300], style="dim"))
        if more > 0:
            self.console.print(Text(f"    ... {more} more lines", style="dim"))

    def show_command_output(self, command: str, output: str) -> None:
        self.console.print(Panel(Text(output.rstrip() or "(no output)"), title=Text(f"$ {command}"),
                                 title_align="left", border_style="dim"))

    def confirm_command(self, command: str, folder: str):
        """Return ("yes" | "no", note). Commands are never auto-approved by /auto."""
        body = Syntax(command, "bash", theme="ansi_dark", word_wrap=True)
        self.console.print(Panel(body, title="Run command", title_align="left", border_style=theme.now.accent,
                                 subtitle=escape(f"in {folder}. Commands are not sandboxed."), subtitle_align="right"))
        if not self.interactive:
            self.warn("Not run: no terminal to ask for approval. Use --allow-commands to allow commands.")
            return "no", "Approval was not possible in non-interactive mode."
        answer = self._ask(f"[bold {theme.now.accent}]Run this command?[/]", choices=["y", "n"], default="n",
                            console=self.console)
        if answer == "y":
            return "yes", ""
        note = self._ask("What should the AI do instead? (Enter to skip)", default="",
                          show_default=False, console=self.console)
        return "no", note.strip()

    def confirm_tool(self, server: str, tool: str, args: dict):
        """A plug-in tool wants to run. Return ("yes" | "no" | "always", note)."""
        body = Syntax(json.dumps(args, indent=2, ensure_ascii=False), "json", theme="ansi_dark", word_wrap=True)
        self.console.print(Panel(body, title=f"{escape(server)}: {escape(tool)}", title_align="left", border_style=theme.now.accent,
                                 subtitle="plug-in tool (MCP)", subtitle_align="right"))
        if not self.interactive:
            self.warn("Not run: no terminal to ask for approval.")
            return "no", "Approval was not possible in non-interactive mode."
        self.console.print("[dim]y = run it   n = skip   a = always trust this tool, whatever it is given[/dim]")
        answer = self._ask(f"[bold {theme.now.accent}]Run this tool?[/]", choices=["y", "n", "a"], default="n",
                            console=self.console)
        if answer != "n":
            return ("yes" if answer == "y" else "always"), ""
        note = self._ask("What should the AI do instead? (Enter to skip)", default="",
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
                                 border_style=theme.now.accent, subtitle=escape(change.summary), subtitle_align="right"))

    def show_diffs(self, changes, diffs: list[str]) -> None:
        """Everything the AI changed, for /diff."""
        for change, diff in zip(changes, diffs):
            self.show_change(change, diff)

    def confirm_change(self, change, diff: str):
        """Return ("yes" | "no" | "always", note)."""
        self.show_change(change, diff)
        if not self.interactive:
            self.warn("Not applied: no terminal to ask for approval. Use --auto to allow changes.")
            return "no", "Approval was not possible in non-interactive mode."
        self.console.print("[dim]y = apply   n = skip   a = apply this and all later changes[/dim]")
        answer = self._ask(f"[bold {theme.now.accent}]Apply this change?[/]", choices=["y", "n", "a"],
                            default="n", console=self.console)
        if answer == "y":
            return "yes", ""
        if answer == "a":
            self.warn("Auto-approve is on for this session. Use /undo to revert changes.")
            return "always", ""
        note = self._ask("What should the AI do instead? (Enter to skip)", default="",
                          show_default=False, console=self.console)
        return "no", note.strip()

    # ---- the input box while the AI works ----------------------------------

    @contextmanager
    def working(self):
        """Use around everything the AI does for one message. The input box comes back with the first
        spinner. What you send in it waits for the next read_input; after Ctrl+C or an error it goes
        back into the box instead, because it may no longer fit."""
        self._working, self._interrupted, finished = True, False, False
        try:
            yield
            finished = True
        finally:
            self._working = False
            try:
                self._hide_box()
            finally:
                if self._queue and (self._interrupted or not finished):
                    self._draft = "\n".join(self._queue + ([self._draft] if self._draft else []))
                    self._queue.clear()

    def put_back(self, text: str) -> None:
        """Put text into the input box, so that it can be changed and sent again."""
        self._draft = text

    def _show_box(self):
        """The box, or None when it cannot be on screen now."""
        if self._box or not self._working or self._box_failed:
            return self._box
        if (not config.LIVE_INPUT or self._session is None or not self.console.is_terminal
                or self.console.legacy_windows or os.environ.get("TERM") == "dumb"):
            return None
        self._box = livebox.LiveBox(self._session, self._draft, self._toolbar)
        if not self._box.start():
            self._box, self._box_failed = None, True
        return self._box

    def _hide_box(self) -> None:
        if self._box:
            try:
                self._box.stop()
            finally:
                self._draft, self._box = self._box.draft, None

    def _stop_from_box(self) -> None:
        self._interrupted = True
        livebox.interrupt_main()

    def _queue_text(self) -> str:
        shown = [f"  Next: {' '.join(text.split())[:self.console.width - 10]}" for text in self._queue[-3:]]
        more = [f"  and {len(self._queue) - 3} before that"] if len(self._queue) > 3 else []
        return "\n".join(more + shown)

    def _last_lines(self, text: str) -> str:
        """The end of a Markdown text as it will look, as much as fits above the box."""
        width, height = self.console.size
        page = Console(file=io.StringIO(), width=width, force_terminal=True, legacy_windows=False,
                       color_system=self.console.color_system)
        page.print(Rule(f"[bold {theme.now.accent}]ETCODE[/]", style=theme.now.accent, align="left"))
        page.print(Markdown(text, hyperlinks=False))
        return "\n".join(page.file.getvalue().rstrip("\n").split("\n")[-max(3, height - 12):])

    @contextmanager
    def _keyboard(self):
        """Take the keyboard for a question. If you are typing a message, the question waits until you pause,
        so that the message does not become the answer."""
        if self._box:
            with self.status("Waiting for you to stop typing: there is a question"):
                self._box.wait_until_not_typing()
            self._hide_box()
            livebox.flush_keyboard()
        yield

    def _ask(self, *args, **kwargs) -> str:
        with self._keyboard():
            return Prompt.ask(*args, **kwargs)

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
            typed = self._ask(f"[bold {theme.now.accent}]{escape(message)}[/]", choices=[v or "stop" for v, _ in options],
                               default=default or options[0][0], console=self.console)
            return "" if typed == "stop" else typed

        style = get_style(theme.now.picker_style(), style_override=False)
        menu = inquirer.select(
            message=message,
            choices=[Choice(value=value, name=label) for value, label in options],
            default=default,
            pointer=">",
            instruction="(arrow keys, Enter to confirm)",
            style=style,
        )
        with self._keyboard():
            return menu.execute()

    def read_input(self, toolbar=None, commands=None, options=None, files=None) -> str:
        """Multi-line prompt. Enter sends, Alt+Enter adds a line. Big pastes are collapsed to a
        label while typing (redrawing thousands of lines freezes the terminal) and expanded on send.
        Typing / opens a menu of commands ({"/name": description}), then of their options, and @ one of
        files; see EtcodeCompleter. toolbar(busy) gives the line under the box. Messages that were sent while the AI
        was busy are returned first."""
        if self._session is None:
            from prompt_toolkit import PromptSession
            from prompt_toolkit.application import get_app
            from prompt_toolkit.filters import Condition
            from prompt_toolkit.keys import Keys
            from prompt_toolkit.key_binding import KeyBindings
            from prompt_toolkit.styles import DynamicStyle

            from .complete import EtcodeCompleter, is_command_start, may_have_menu

            keys = KeyBindings()
            self._completer = EtcodeCompleter()
            busy = Condition(lambda: self._box is not None)
            can_complete = Condition(lambda: may_have_menu(get_app().current_buffer.document.text_before_cursor))
            menu_open = Condition(lambda: get_app().current_buffer.complete_state is not None)

            @keys.add("enter")
            def _send(event):
                buffer = event.current_buffer
                menu = buffer.complete_state
                picked = menu.current_completion if menu else None
                if picked is None and menu and is_command_start(buffer.text) and buffer.text.lower() not in self._completer.commands:
                    picked = next(iter(menu.completions), None)     # /sta + Enter means the first match
                if picked:    # fill it in only: the command may need text, and /clear should not run by a slip
                    buffer.apply_completion(picked)
                    if not picked.text.endswith("="):
                        buffer.insert_text(" ")
                elif self._box is None:
                    buffer.validate_and_handle()
                elif buffer.text.strip():
                    self._queue.append(buffer.text)
                    buffer.reset(append_to_history=True)

            @keys.add("c-c", filter=busy)
            def _stop(event):
                self._stop_from_box()

            @keys.add("c-d", filter=busy)
            def _ignore(event):
                pass

            @keys.add("backspace", filter=can_complete)
            def _backspace(event):     # deleting closes the menu, so open it again
                buffer = event.current_buffer
                buffer.delete_before_cursor(event.arg)
                if may_have_menu(buffer.document.text_before_cursor):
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
                message=[("class:prompt-mark", "> ")],
                multiline=True,
                key_bindings=keys,
                completer=self._completer,
                complete_while_typing=can_complete,
                complete_in_thread=True,                # listing files or models may take a moment
                reserve_space_for_menu=0,               # _pin_to_bottom makes the room instead
                prompt_continuation=lambda width, line, wrap: "  ",
                style=DynamicStyle(lambda: _prompt_style(theme.now)),
                mouse_support=False,
            )
            _pin_to_bottom(self._session, menu_open,
                           preview=lambda: self._box.preview if self._box else "",
                           status=lambda: self._box.status_line() if self._box else "",
                           queued=self._queue_text)
        self._completer.setup(commands, options, files)
        self._toolbar = toolbar
        self.console.print()
        if self._queue:
            text = self._queue.pop(0)
            self.console.print(Rule(style=f"bold {theme.now.accent}"))
            self.console.print(Text("> " + (text if len(text) <= 1_000 else text[:1_000] + "...")))
        else:
            draft, self._draft = self._draft, ""
            text = self._session.prompt(bottom_toolbar=(lambda: toolbar(False)) if toolbar else None, default=draft, refresh_interval=0)
        for label, data in self._pastes.items():
            text = text.replace(label, data)
        return text
