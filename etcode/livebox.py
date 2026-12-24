"""The input box that stays on screen while the AI works.

The AI runs in the main thread, as always. The box is the normal prompt, running in a second thread. While it
is on screen, everything that is printed has to go above it, so sys.stdout is replaced by an object that
hands complete lines to the prompt. Anything that moves (spinner, half-written reply) is drawn by the box."""
from __future__ import annotations

import asyncio
import contextvars
import os
import signal
import sys
import threading
import time
from concurrent.futures import TimeoutError as FutureTimeout   # not the built-in one before Python 3.11

FRAMES = "\u280b\u2819\u2839\u2838\u283c\u2834\u2826\u2827\u2807\u280f"
TYPING_PAUSE = 1.0     # a question waits until you have not typed for this long (seconds)


def interrupt_main() -> None:
    """Do what Ctrl+C normally does. The box reads the keyboard itself, so the terminal does not do it.
    Like the real key, this also reaches commands that Etcode is running, so they do not carry on alone."""
    if os.name == "nt":
        os.kill(0, signal.CTRL_C_EVENT)
    else:
        os.killpg(os.getpgrp(), signal.SIGINT)


def flush_keyboard() -> None:
    """Throw away keys that were typed but not read yet."""
    if os.name == "nt":
        import msvcrt

        while msvcrt.kbhit():
            msvcrt.getwch()
        return
    import termios

    try:
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except (termios.error, OSError, ValueError):    # not a terminal
        pass


class _Above:
    """Stands in for sys.stdout or sys.stderr and prints above the box."""

    def __init__(self, box, stream):
        self._box, self._stream, self._text, self._lock = box, stream, "", threading.Lock()

    def write(self, text: str) -> int:
        with self._lock:
            self._text += text
        return len(text)

    def flush(self) -> None:
        """Only whole lines: the box is redrawn from the first column. The rest waits."""
        with self._lock:
            lines, newline, self._text = self._text.rpartition("\n")
        if newline:
            self._box.print_above(self._stream, lines + newline)

    def finish(self) -> None:
        with self._lock:
            text, self._text = self._text, ""
        self._stream.write(text)
        self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


class LiveBox:
    """One appearance of the box: start() ... stop(). `session` is a PromptSession."""

    def __init__(self, session, draft: str = "", toolbar=None):
        self.session, self.draft, self._toolbar = session, draft, toolbar
        self.statuses: list = []          # texts next to the spinner; the last one is shown
        self.preview: str = ""            # end of the reply being written, with ANSI colours
        self.last_typed = 0.0
        self._started = time.monotonic()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._streams = None

    # ---- called from the main thread ---------------------------------------

    def start(self) -> bool:
        context = contextvars.copy_context()     # so the thread finds the same terminal
        self._thread = threading.Thread(target=context.run, args=(self._run,), daemon=True)
        self._thread.start()
        while not self._ready.wait(0.1):
            if not self._thread.is_alive():
                return False
        self._streams = (sys.stdout, sys.stderr)
        sys.stdout, sys.stderr = _Above(self, sys.stdout), _Above(self, sys.stderr)
        return True

    def stop(self) -> None:
        """Take the box away and keep what was typed in self.draft. Ctrl+C during this is raised at the end."""
        interrupted = False
        while self._thread is not None and self._thread.is_alive():
            try:
                self._call(self._exit)
                self._thread.join(0.2)
            except KeyboardInterrupt:
                interrupted = True
        if self._streams:
            ours, (sys.stdout, sys.stderr), self._streams = (sys.stdout, sys.stderr), self._streams, None
            for stream in ours:
                if isinstance(stream, _Above):
                    stream.finish()
        if interrupted:
            raise KeyboardInterrupt

    def wait_until_not_typing(self) -> None:
        while time.monotonic() - self.last_typed < TYPING_PAUSE:
            time.sleep(0.05)

    def print_above(self, stream, text: str) -> None:
        def write():
            stream.write(text)
            stream.flush()

        async def job():
            from prompt_toolkit.application import run_in_terminal

            await run_in_terminal(write)

        if not self._thread.is_alive() or threading.current_thread() is self._thread:
            write()
            return
        work = job()
        try:
            future = asyncio.run_coroutine_threadsafe(work, self.session.app.loop)
        except (RuntimeError, AttributeError):    # the box closed at this moment
            work.close()
            write()
            return
        while self._thread.is_alive():
            try:
                future.result(0.2)                # short waits keep Ctrl+C working on Windows
                return
            except FutureTimeout:
                continue

    # ---- the thread --------------------------------------------------------

    def _run(self) -> None:
        app, typed = self.session.app, self.session.default_buffer.on_text_changed
        app.erase_when_done = True
        typed += self._typed
        try:
            self.session.prompt(bottom_toolbar=lambda: self._toolbar(True) if self._toolbar else " Ctrl+C: stop",
                                default=self.draft, handle_sigint=False, refresh_interval=0.12,
                                pre_run=self._on_ready)
        except (EOFError, KeyboardInterrupt):
            pass
        finally:
            typed -= self._typed
            app.erase_when_done = False

    def _on_ready(self) -> None:
        self.last_typed = 0.0      # putting the draft back is not typing
        self._ready.set()

    def _typed(self, _buffer) -> None:
        self.last_typed = time.monotonic()

    def _exit(self) -> None:
        app = self.session.app
        if app.is_running and app.future and not app.future.done():
            self.draft = self.session.default_buffer.text
            app.exit(result="")

    def _call(self, function) -> None:
        try:
            self.session.app.loop.call_soon_threadsafe(function)
        except (RuntimeError, AttributeError):    # not running yet, or not any more
            pass

    # ---- what the box shows --------------------------------------------------

    def status_line(self) -> str:
        if not self.statuses:
            return ""
        now = time.monotonic()
        return f"{FRAMES[int(now * 8) % len(FRAMES)]} {self.statuses[-1].text}  {now - self._started:.0f}s"

