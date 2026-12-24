"""/diff, /rewind, /theme, the start screen, the status bar and what the menu offers after a command."""
import io
import sys
import unittest
from unittest import mock

from rich.console import Console

from test_devtools import ToolUI
from test_multimodel import Base, make_agent, reply
from test_v04 import tool_call

from etcode import ai, cli, config, context, statusbar, team, theme, ui
from etcode.changes import make_change


class UI(ToolUI):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.diffs, self.draft = [], None

    def show_diffs(self, changes, diffs): self.diffs = diffs
    def put_back(self, text): self.draft = text


class HistoryBase(Base):
    def setUp(self):
        super().setUp()
        self.root, self.agent = make_agent(ui=UI())
        self.ui = self.agent.ui
        (self.root / "a.txt").write_text("one\n", encoding="utf-8")

    def write(self, message, path, text):
        steps = [reply("", [tool_call("write_file", {"path": path, "content": text}, "1")]), reply("done")]
        with mock.patch.object(ai, "chat", side_effect=steps):
            self.agent.run_turn(message + " [attached]", message)

    def command(self, text, picks=()):
        self.ui.picks = list(picks)
        cli.handle_command(text, self.agent, self.ui, [])

    def read(self, name="a.txt"):
        return (self.root / name).read_text(encoding="utf-8")


class DiffTests(HistoryBase):
    def test_one_diff_per_file(self):
        self.write("m1", "a.txt", "two\n")
        self.write("m2", "a.txt", "three\n")
        self.write("m3", "sub/new.txt", "n\n")
        self.command("/diff")
        self.assertEqual(len(self.ui.diffs), 2)
        self.assertIn("-one\n+three", self.ui.diffs[0])
        self.assertNotIn("two", self.ui.diffs[0])
        self.assertIn("2 files, +2 -1", self.ui.infos[-1])
        self.command("/diff sub")
        self.assertEqual(len(self.ui.diffs), 1)
        self.write("m4", "a.txt", "one\n")                     # back to how it was: no change left
        self.assertEqual([c.rel for c in self.agent.ws.net_changes()], ["sub/new.txt"])

    def test_nothing_changed(self):
        self.command("/diff")
        self.assertIn("has not changed", self.ui.infos[-1])

    def test_applied_proposals_count(self):
        change = make_change(self.root, "a.txt", "modify", "two\n")
        self.agent.pending_proposal = mock.Mock(changes=[change])
        with mock.patch("etcode.editor.apply_proposal", return_value=mock.Mock(written=["a.txt"], backup_dir="")):
            self.command("/apply")
        self.assertEqual([(c.old, c.new) for c in self.agent.ws.undo_stack], [("one\n", "two\n")])


class RewindTests(HistoryBase):
    def test_chat_and_files_go_back(self):
        self.write("first", "a.txt", "two\n")
        self.write("second", "a.txt", "three\n")
        self.write("third", "new.txt", "n\n")
        self.command("/rewind", ["1", "both"])
        self.assertEqual(self.read(), "two\n")
        self.assertFalse((self.root / "new.txt").exists())
        self.assertEqual([p.typed for p in self.agent.checkpoints()], ["first"])
        self.assertEqual(self.agent.messages[-1]["content"], "done")
        self.assertEqual(self.ui.draft, "second")              # what was typed, without the attached files
        self.command("/rewind", ["0", "both"])
        self.assertEqual((self.read(), self.agent.messages, self.agent.ws.undo_stack), ("one\n", [], []))

    def test_only_the_chat(self):
        self.write("first", "a.txt", "two\n")
        self.command("/rewind", ["0", "chat"])
        self.assertEqual((self.read(), self.agent.messages), ("two\n", []))
        self.assertEqual(len(self.agent.ws.undo_stack), 1)

    def test_cancel(self):
        self.write("first", "a.txt", "two\n")
        for picks in ([""], ["0", ""]):
            self.command("/rewind", picks)
            self.assertEqual(len(self.agent.messages), 4)
        self.assertIsNone(self.ui.draft)

    def test_your_own_later_edits_are_kept(self):
        self.write("first", "a.txt", "two\n")
        self.write("second", "b.txt", "b\n")
        (self.root / "a.txt").write_text("mine\n", encoding="utf-8")
        self.command("/rewind", ["0", "both"])
        self.assertEqual(self.read(), "mine\n")
        self.assertFalse((self.root / "b.txt").exists())
        self.assertTrue(any("Left alone" in w and "a.txt" in w for w in self.ui.warnings))
        self.assertEqual([c.rel for c in self.agent.ws.undo_stack], ["a.txt"])

    def test_undo_before_rewind(self):
        self.write("first", "a.txt", "two\n")
        self.write("second", "a.txt", "three\n")
        self.command("/undo")
        self.command("/undo")
        self.write("third", "a.txt", "four\n")
        self.command("/rewind", ["1", "both"])                 # before "second", whose change was undone
        self.assertEqual(self.read(), "one\n")

    def test_line_endings_survive(self):
        (self.root / "a.txt").write_bytes(b"one\r\nx\r\n")
        self.write("first", "a.txt", "two\n")
        self.command("/rewind", ["0", "both"])
        self.assertEqual((self.root / "a.txt").read_bytes(), b"one\r\nx\r\n")

    def test_nothing_to_go_back_to(self):
        self.write("first", "a.txt", "two\n")
        self.agent.messages = [{"role": "user", "content": "summary"}]      # as /compact and /load do
        self.command("/rewind")
        self.assertIn("no message", self.ui.infos[-1])


class LookTests(HistoryBase):
    def setUp(self):
        super().setUp()
        self.addCleanup(theme.use, "orange")

    def test_theme_is_remembered(self):
        self.command("/theme ocean")
        theme.use("orange")
        theme.load()
        self.assertEqual(theme.now.name, "ocean")
        self.command("/theme nope")
        self.assertEqual(theme.now.name, "ocean")
        config.save_setting("theme", ["damaged"])
        theme.load()
        self.assertEqual(theme.now.name, "orange")

    def test_every_theme_works_everywhere(self):
        for name in theme.THEMES:
            theme.use(name)
            ui._prompt_style(theme.now)
            for width in (30, 100):
                terminal = ui.TerminalUI()
                terminal.console = Console(file=io.StringIO(), width=width, force_terminal=True)
                terminal.banner()
                terminal.start_screen(cli.start_facts(self.agent))
                terminal.show_answer("x")
                self.assertIn("Edin Tahiri", terminal.console.file.getvalue().replace("\n", " "))

    def test_status_bar(self):
        bar = statusbar.StatusBar(self.agent)
        with mock.patch.object(context, "model_window", return_value=1000), \
                mock.patch.dict(sys.modules, {"litellm": mock.Mock()}):
            bar._measure()
        fixed = bar.share()
        self.agent.messages = [{"role": "user", "content": "x" * 3500}]
        self.assertAlmostEqual(bar.share() - fixed, 1.0, places=2)
        self.agent.auto_approve = True
        self.agent.usage.update(cost=0.5)
        text = "".join(part for _, part in bar.fragments(False, 200))
        for part in ("gemini-3.5-flash", "%", "auto-approve ON", "$0.5000", "@ files"):
            self.assertIn(part, text)
        self.assertIn("Ctrl+C: stop", "".join(part for _, part in bar.fragments(True, 200)))
        self.agent.usage.update(cost=0.0, prompt=40, completion=2)
        self.assertIn("42 tokens", "".join(part for _, part in bar.fragments(False, 200)))
        self.agent.provider = "claude"                         # the old AI's limit does not count any more
        self.assertLess(bar.share(), 0.5)
        for width in range(5, 120, 5):
            self.assertLess(sum(len(part) for _, part in bar.fragments(False, width)), width)

    def test_status_bar_never_fails(self):
        bar = statusbar.StatusBar(self.agent)
        with mock.patch.object(context, "measure", side_effect=RuntimeError):
            bar._measure()
        self.assertTrue(bar.fragments(False, 80))


class OptionTests(HistoryBase):
    def options(self, command, *words):
        *before, word = words or ("",)
        return [name for name, _ in cli.argument_options(self.agent, command, before, word)]

    def test_options(self):
        self.assertEqual(self.options("/provider"), ["openai", "gemini", "claude", "ollama"])
        self.assertIn("ollama:qwen3:8b", self.options("/model"))
        self.assertIn("security", self.options("/agent"))
        self.assertEqual(self.options("/agent", "security", ""), [])
        self.assertIn("claude,gemini", self.options("/ask", "claude,g"))
        self.assertNotIn("claude,claude", self.options("/ask", "claude,"))
        self.assertIn("critic=", self.options("/team"))
        with mock.patch.object(team, "claude_code_path", return_value="/x/claude"):
            self.assertLessEqual({"critic=claude-code", "critic=security"}, set(self.options("/team", "critic=")))
            self.assertNotIn("boss=security", self.options("/team", "rounds=2", "boss="))
        self.assertEqual(self.options("/team", "fix", "critic="), [])
        self.assertIn("same", self.options("/agents", "model", ""))
        self.assertIn("ocean", self.options("/theme"))
        (self.root / "src" / "deep").mkdir(parents=True)
        self.assertEqual(self.options("/cd", "s"), ["src"])
        self.assertEqual(self.options("/ls", "src/"), ["src/deep"])
        self.assertEqual(self.options("/cd", "nowhere/"), [])

    def test_no_command_breaks(self):
        for command in [*cli.COMMANDS, "/unknown"]:
            for words in ([""], ["x"], ["x", ""], ["model", "x"], ["remove", ""]):
                self.options(command, *words)

    def test_files_leave_out_secrets(self):
        (self.root / ".env").write_text("x", encoding="utf-8")
        self.assertEqual(self.agent.ws.file_names(), ["a.txt"])


if __name__ == "__main__":
    unittest.main()
