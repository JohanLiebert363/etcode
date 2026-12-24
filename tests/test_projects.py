"""The project menu: shown in the home folder, remembers where you worked, makes new folders."""
import os
import unittest
from pathlib import Path
from unittest import mock

from test_multimodel import Base, make_agent, reply, tmpdir
from test_v04 import FakeUI

from etcode import ai, cli, config, projects
from etcode.tools import Workspace


class UI(FakeUI):
    def __init__(self, picks=(), texts=()):
        super().__init__()
        self.picks, self.texts, self.options = list(picks), list(texts), []

    def pick_option(self, options, default=None, message=""):
        self.options.append(options)
        return self.picks.pop(0)

    def ask_text(self, message): return self.texts.pop(0)
    def show_received(self, text): pass
    def show_attachments(self, attached, notes): pass


class ProjectBase(Base):
    def setUp(self):
        super().setUp()
        self.home = Path(tmpdir()).resolve()
        patch = mock.patch.object(Path, "home", return_value=self.home)
        patch.start()
        self.addCleanup(patch.stop)

    def folder(self, name):
        path = self.home / name
        path.mkdir(parents=True)
        return path


class RememberTests(ProjectBase):
    def test_newest_first_without_home_or_missing_folders(self):
        a, b = self.folder("a"), self.folder("b")
        for path in (a, b, a, self.home):
            projects.remember(Workspace(path))
        self.assertEqual(projects.recent(), [a, b])
        os.rmdir(a)
        self.assertEqual(projects.recent(), [b])

    def test_the_folder_you_chose_counts_not_where_the_ai_went(self):
        a = self.folder("a/src").parent
        ws = Workspace(a)
        ws.move("src")
        projects.remember(ws)
        ws = Workspace(self.home)               # but from the home folder, where it went is the project
        ws.move("a/src")
        projects.remember(ws)
        self.assertEqual(projects.recent(), [a / "src", a])

    def test_damaged_settings(self):
        for value in ("x", [1, None, "relative"], {"a": 1}):
            config.save_setting("projects", value)
            self.assertEqual(projects.recent(), [])

    def test_sending_a_message_remembers(self):
        root, agent = make_agent("gemini", UI())
        with mock.patch.object(ai, "chat", return_value=reply("hi")):
            cli.run_once(agent, agent.ui, "hello")
        self.assertEqual(projects.recent(), [Path(root).resolve()])


class ChooseTests(ProjectBase):
    def test_pick_stay_or_new(self):
        a = self.folder("a")
        projects.remember(Workspace(a))
        ui = UI([str(a), "", projects.NEW])
        ui.texts = ["my game"]
        self.assertEqual(projects.choose(ui, self.home), a)
        self.assertIn("(~/a)", ui.options[0][0][1])
        self.assertIsNone(projects.choose(ui, self.home))
        self.assertEqual(projects.choose(ui, self.home), self.home / "Projects" / "my game")
        self.assertTrue((self.home / "Projects" / "my game").is_dir())

    def test_mistakes_are_asked_again(self):
        a = self.folder("a")
        ui = UI([projects.NEW, projects.OTHER, projects.NEW], ["what?", "..", "ok", "nope", '"~/a"', ""])
        self.assertEqual(projects.choose(ui, self.home).name, "ok")
        with mock.patch.object(Path, "expanduser", lambda p: self.home / str(p)[2:] if str(p)[:1] == "~" else p):
            self.assertEqual(projects.choose(ui, self.home), a)
        self.assertEqual(len(ui.warnings), 3)
        self.assertIsNone(projects.choose(ui, self.home))      # Enter alone cancels

    def test_an_existing_folder_is_opened_as_it_is(self):
        (self.folder("Projects/x") / "f").write_text("1", encoding="utf-8")
        self.assertTrue((projects.create("x") / "f").exists())
        self.assertEqual(projects.create("deep/er"), self.home / "deep" / "er")

    def test_command_switches_folder(self):
        _, agent = make_agent("gemini", UI([projects.NEW], ["with space"]))
        cli.handle_command("/projects", agent, agent.ui, [])
        self.assertEqual(agent.ws.root, self.home / "Projects" / "with space")
        self.assertEqual(projects.recent(), [agent.ws.root])


class StartTests(ProjectBase):
    def start(self, folder, *args):
        with mock.patch.object(cli.TerminalUI, "pick_option", return_value="") as menu, \
                mock.patch.object(cli.sys.stdin, "isatty", return_value=True), \
                mock.patch.object(cli.TerminalUI, "banner"), mock.patch.object(cli.TerminalUI, "start_screen"), \
                mock.patch.object(cli.TerminalUI, "read_input", side_effect=EOFError), \
                mock.patch.object(cli.StatusBar, "refresh"):
            before = os.getcwd()
            os.chdir(folder)
            try:
                self.assertEqual(cli.main(["-p", "gemini", *args]), 0)
            finally:
                os.chdir(before)
        return menu.call_count

    def test_only_in_the_home_folder(self):
        self.assertEqual(self.start(self.home), 1)
        self.assertEqual(self.start(self.folder("a")), 0)
        self.assertEqual(self.start(self.home, "-w", str(self.home)), 0)
        self.assertEqual(self.start(self.home, "-c"), 0)


if __name__ == "__main__":
    unittest.main()
