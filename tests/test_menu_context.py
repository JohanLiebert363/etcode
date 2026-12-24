"""The / menu and /context."""
import asyncio
import io
import re
import unittest
from pathlib import Path
from unittest import mock

from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from rich.panel import Panel

from test_multimodel import UI, Base, make_agent

from etcode import cli, complete, config, context, ollama, ui

COMMANDS = {"/status": "s", "/stream": "t", "/context": "c", "/clear": "x"}


FILES = ["src/app.py", "src/apple/readme.md", "README.md", "my file.txt"]


def OPTIONS(command, before, word):
    return [("claude", "c"), ("gemini", "g")] if command == "/context" and not before else []


def type_keys(*keys):
    """Type into the real prompt, with time for the menu to open, and return what is sent."""
    async def feed(pipe):
        for key in keys:
            await asyncio.sleep(0.15)
            pipe.send_text(key)

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        terminal = ui.TerminalUI()
        terminal.console = mock.MagicMock()
        with mock.patch("prompt_toolkit.PromptSession.prompt", autospec=True) as prompt:
            def run(session, **kw):
                async def both():
                    feeder = asyncio.ensure_future(feed(pipe))
                    try:
                        return await asyncio.wait_for(session.prompt_async(**kw), 10)
                    finally:
                        feeder.cancel()
                return asyncio.run(both())
            prompt.side_effect = run
            return terminal.read_input(None, COMMANDS, OPTIONS, lambda: FILES)


class MenuTests(Base):
    def test_matches(self):
        self.assertEqual(complete.matches("/", COMMANDS), list(COMMANDS))
        self.assertEqual(complete.matches("/ST", COMMANDS), ["/status", "/stream"])
        self.assertEqual(complete.matches("/text", COMMANDS), ["/context"])
        for text in ("", "hi /st", "/status now", "/a\nb", "/zzz"):
            self.assertEqual(complete.matches(text, COMMANDS), [])

    def test_keys(self):
        enter, tab, down, backspace = "\r", "\t", "\x1b[B", "\x7f"
        self.assertEqual(type_keys("/con", enter, enter), "/context ")            # first match, then send
        self.assertEqual(type_keys("/st", down, down, enter, "on", enter), "/stream on")
        self.assertEqual(type_keys("/st", tab, enter, enter), "/status ")
        self.assertEqual(type_keys("/clear", enter), "/clear")                    # a complete name is sent at once
        self.assertEqual(type_keys("/conx", backspace, enter, enter), "/context ")
        self.assertEqual(type_keys("/zzz", enter), "/zzz")
        self.assertEqual(type_keys("hello", enter), "hello")

    def test_options_and_files(self):
        enter, tab = "\r", "\t"
        self.assertEqual(type_keys("/context ", "g", tab, enter, enter), "/context gemini ")
        self.assertEqual(type_keys("/context ", "g", enter), "/context g")         # nothing picked: sent as typed
        self.assertEqual(type_keys("fix @app", tab, enter, "now", enter), "fix @src/app.py now")
        self.assertEqual(type_keys("mail a@app", enter), "mail a@app")
        self.assertEqual(complete.match_files("rea", FILES), ["README.md", "src/apple/readme.md"])
        self.assertNotIn("my file.txt", complete.match_files("", FILES))

    def test_menu_has_commands_and_own_skills(self):
        root, agent = make_agent()
        folder = root / ".etcode" / "skills"
        folder.mkdir(parents=True)
        (folder / "deploy.md").write_text("---\ndescription: Ship it\n---\nDo it", encoding="utf-8")
        menu = cli.menu_commands(agent)
        self.assertEqual(menu["/deploy"], "Ship it")
        self.assertTrue({"/context", "/init", "/review"} <= set(menu))
        self.assertTrue(all(menu.values()))

    def test_every_command_is_handled(self):
        source = Path(cli.__file__).read_text(encoding="utf-8")
        handled = set(re.findall(r'"(/[a-z]+)"', source[source.index("def handle_command"):source.index("def menu_commands")]))
        self.assertEqual(handled, set(cli.COMMANDS))


class ContextTests(Base):
    def test_parts(self):
        root, agent = make_agent()
        (root / "ETCODE.md").write_text("i" * 3500, encoding="utf-8")
        agent.messages = [{"role": "user", "content": "u" * 700}, {"role": "assistant", "content": "a" * 350},
                          {"role": "tool", "tool_call_id": "1", "name": "read_file", "content": "f" * 7000}]
        parts = dict(context.measure(agent, ["p" * 35]))
        self.assertEqual((parts["Your messages and attached files"], parts["AI replies"],
                          parts["Files read and command output"], parts["Waiting for your next message"]),
                         (200, 100, 2000, 10))
        self.assertAlmostEqual(parts["Your ETCODE.md"], 1000, delta=20)
        self.assertGreater(parts["Tools"], 100)
        self.assertGreater(parts["Etcode's rules"], 100)
        self.assertEqual(parts["Plug-in tools (MCP)"], 0)

    def shown(self, agent, window, width=80):
        console = Console(width=width, file=io.StringIO())
        with mock.patch.object(context, "model_window", return_value=window):
            console.print(context.view(agent))
        return console.file.getvalue()

    def test_view(self):
        _, agent = make_agent("gemini", UI())
        with mock.patch.object(context, "model_window", return_value=None):
            cli.handle_command("/context", agent, agent.ui, [])
        self.assertIsInstance(agent.ui.console.print.call_args.args[0], Panel)
        shown = self.shown(agent, None)
        self.assertIn(f"of {config.MAX_CONTEXT_TOKENS:,} tokens", shown)
        self.assertNotIn("/compact", shown)
        agent.provider = "ollama"
        self.assertIn(f"of {config.OLLAMA_CONTEXT:,} tokens", self.shown(agent, None))
        with mock.patch.object(config, "OLLAMA_CONTEXT", 0):         # left to Ollama, so not known
            self.assertIn("ETCODE_OLLAMA_CONTEXT", self.shown(agent, None))
        self.assertNotIn("ETCODE_OLLAMA_CONTEXT", self.shown(agent, 8192))
        full = self.shown(agent, 1000)
        self.assertIn("of 1,000 tokens", full)
        self.assertIn("/compact", full)
        self.assertRegex(full, r"Free +0")

    def test_bar_is_always_the_same_length(self):
        labels = list(context.COLORS)
        for parts in ([], [(labels[0], 1)], [(name, 1) for name in labels], [(name, 900) for name in labels]):
            bar = context._bar(parts, 1000)
            self.assertEqual(len(bar), context.BAR_WIDTH)
        self.assertEqual(context._bar([(labels[0], 1)], 10 ** 6).spans[0].end, 1)   # small, but visible

    def test_every_part_has_a_colour(self):
        _, agent = make_agent()
        self.assertEqual([label for label, _ in context.measure(agent)], list(context.COLORS))

    def test_ollama_window(self):
        answer = mock.MagicMock()
        answer.__enter__.return_value.read.return_value = b'{"models": [{"name": "a:latest", "context_length": 8192}]}'
        with mock.patch.object(ollama, "_open", return_value=answer):
            self.assertEqual(ollama.context_length("x", "a"), 8192)
            self.assertIsNone(ollama.context_length("x", "b"))
        with mock.patch.object(ollama, "_open", side_effect=ollama.OllamaError("down")):
            self.assertIsNone(ollama.context_length("x", "a"))


if __name__ == "__main__":
    unittest.main()
