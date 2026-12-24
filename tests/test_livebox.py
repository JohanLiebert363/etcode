"""The input box that stays on screen while the AI works."""
import io
import sys
import threading
import time
import unittest
from unittest import mock

from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from test_multimodel import Base

from etcode import config, livebox, ui


def until(condition, seconds=10):
    end = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > end:
            raise AssertionError("timed out")
        time.sleep(0.01)


class LiveBoxTests(Base):
    def setUp(self):
        super().setUp()
        self.screen = io.StringIO()
        for patch in (mock.patch.object(sys, "stdout", self.screen), mock.patch.object(livebox, "TYPING_PAUSE", 0.1),
                      mock.patch.dict("os.environ", {"TERM": "xterm"}), mock.patch.object(config, "LIVE_INPUT", True)):
            patch.start()
            self.addCleanup(patch.stop)
        pipe = create_pipe_input()
        self.pipe = pipe.__enter__()
        self.addCleanup(pipe.__exit__, None, None, None)
        session = create_app_session(input=self.pipe, output=DummyOutput())
        session.__enter__()
        self.addCleanup(session.__exit__, None, None, None)
        self.ui = ui.TerminalUI()
        self.ui.console = Console(force_terminal=True, legacy_windows=False, color_system=None, width=80, height=24)
        self.pipe.send_text("first\r")
        self.assertEqual(self.ui.read_input(), "first")

    def text(self):
        return self.ui._session.default_buffer.text

    def type(self, keys, result):
        self.pipe.send_text(keys)
        until(lambda: self.text() == result)

    def test_messages_wait_and_the_draft_is_kept(self):
        with self.ui.working():
            with self.ui.status("Thinking..."):
                self.assertIsNotNone(self.ui._box)
                self.assertIn("Thinking...", self.ui._box.status_line())
                self.pipe.send_text("one\r")
                until(lambda: self.ui._queue == ["one"])
                self.assertIn("Next: one", self.ui._queue_text())
                self.type("dra", "dra")
            self.assertEqual(self.ui._box.status_line(), "")
        self.assertIsNone(self.ui._box)
        self.assertEqual(self.ui.read_input(), "one")
        self.pipe.send_text("ft\r")
        self.assertEqual(self.ui.read_input(), "draft")
        self.assertEqual(self.ui._draft, "")

    def test_output_goes_above_the_box_in_order(self):
        with self.ui.working(), self.ui.status("x"):
            self.assertIsNot(sys.stdout, self.screen)
            for number in range(20):
                self.ui.info(f"line {number}.")
            self.assertIn("line 19.", self.screen.getvalue())      # already there, not only at the end
            threads = [threading.Thread(target=self.ui.warn, args=(f"thread {n}.",)) for n in range(5)]
            [t.start() for t in threads]
            [t.join(10) for t in threads]
            sys.stdout.write("no newline")
        self.assertIs(sys.stdout, self.screen)
        shown = self.screen.getvalue()
        places = [shown.index(f"line {n}.") for n in range(20)]
        self.assertEqual(places, sorted(places))
        for part in [f"thread {n}." for n in range(5)] + ["no newline"]:
            self.assertEqual(shown.count(part), 1)

    def test_reply_is_previewed_and_then_printed_once(self):
        with self.ui.working(), self.ui.stream_reply() as stream:
            stream.write("Hello **there**\n\n" + "- item\n" * 100)
            self.assertIn("item", self.ui._box.preview)
            self.assertLess(self.ui._box.preview.count("\n"), 20)
            self.assertNotIn("there", self.screen.getvalue())
        self.assertEqual(self.screen.getvalue().count("there"), 1)
        self.assertEqual(self.screen.getvalue().count("item"), 100)

    def test_ctrl_c_gives_waiting_messages_back(self):
        pressed = threading.Event()
        with mock.patch.object(livebox, "interrupt_main", side_effect=pressed.set):
            with self.assertRaises(KeyboardInterrupt):
                with self.ui.working(), self.ui.status("x"):
                    self.pipe.send_text("one\r")
                    until(lambda: self.ui._queue)
                    self.type("two", "two")
                    self.pipe.send_text("\x03")
                    self.assertTrue(pressed.wait(10))
                    raise KeyboardInterrupt
        self.assertEqual((self.ui._queue, self.ui._draft), ([], "one\ntwo"))
        self.assertIs(sys.stdout, self.screen)

    def test_ctrl_c_that_a_command_handled_also_gives_them_back(self):
        pressed = threading.Event()
        with mock.patch.object(livebox, "interrupt_main", side_effect=pressed.set):
            with self.ui.working(), self.ui.status("x"):
                self.pipe.send_text("one\r\x03")
                self.assertTrue(pressed.wait(10))
        self.assertEqual((self.ui._queue, self.ui._draft), ([], "one"))

    def test_a_question_gets_the_keyboard_and_not_the_message(self):
        def answer(*args, **kwargs):
            self.assertIsNone(self.ui._box)
            self.assertIs(sys.stdout, self.screen)
            return "n"

        with mock.patch.object(ui.Prompt, "ask", side_effect=answer), \
                mock.patch.object(livebox, "flush_keyboard") as flush:
            with self.ui.working():
                with self.ui.status("x"):
                    self.type("y", "y")
                self.assertFalse(self.ui.confirm("Sure?"))
                flush.assert_called_once()
                with self.ui.status("x"):                   # the box is back, with the text
                    until(lambda: self.text() == "y")

    def test_no_box_outside_work_or_when_turned_off(self):
        with self.ui.status("x"):
            self.assertIsNone(self.ui._box)
        with mock.patch.object(config, "LIVE_INPUT", False), self.ui.working(), self.ui.status("x"):
            self.assertIsNone(self.ui._box)


if __name__ == "__main__":
    unittest.main()
