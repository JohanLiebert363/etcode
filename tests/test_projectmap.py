"""The project map: what the AI knows about a project before it opens a file."""
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from etcode import agent as agent_module  # noqa: E402
from etcode import ai, cli, config, multi, projectmap, tools  # noqa: E402

from test_multimodel import UI, reply  # noqa: E402
from test_v04 import tmpdir  # noqa: E402

FILES = {
    "README.md": "# Shop\n\n![logo](x.png)\nSells green widgets online.\n",
    "pyproject.toml": '[project]\nname = "shop"\ndependencies = ["flask"]\n',
    "package.json": '{"scripts": {"dev": "vite"}, "dependencies": {"react": "1"}}',
    "Makefile": "VERSION := 1\ntest:\n\tpytest\n",
    "shop/__init__.py": "",
    "shop/db.py": '"""Stores orders in SQLite."""\nclass Store:\n    def save(self): pass\ndef connect(): pass\n',
    "shop/web.py": "from . import db\ndef checkout(): pass\n",
    "shop/admin.py": "from .db import Store\ndef report(): pass\n",
    "web/cart.ts": "export function addItem() {}\nexport class Cart {}\nexport const total = () => 1\n",
    "tests/test_db.py": "def test_save(): pass\n",
    ".env": "TOKEN_VALUE=1",
    "api.json": '{"openai": "KEY_VALUE"}',
}


def project(files=FILES):
    root = tmpdir()
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


class MapTests(unittest.TestCase):
    def test_describes_the_project(self):
        text = projectmap.build(project())
        for part in ("Sells green widgets", "flask", "react", "npm run dev", "make test", "shop/db.py",
                     "Stores orders in SQLite", "Store", "connect", "web/cart.ts", "addItem", "Cart", "total"):
            self.assertIn(part, text)
        self.assertNotIn("logo", text)
        self.assertNotIn("make VERSION", text)

    def test_most_used_code_comes_first_and_tests_last(self):
        text = projectmap.build(project())
        self.assertLess(text.index("- shop/db.py"), text.index("- shop/admin.py"))
        self.assertLess(text.index("- web/cart.ts"), text.index("- tests/test_db.py"))

    def test_never_contains_secrets(self):
        text = projectmap.build(project())
        for part in ("TOKEN_VALUE", "KEY_VALUE", "api.json", ".env"):
            self.assertNotIn(part, text)

    def test_stays_inside_the_limit(self):
        files = {f"pkg/mod_{i}.py": "def a_function_name(): pass\n" * 30 for i in range(200)}
        root = project({**FILES, **files})
        for limit in (800, 2000, 6000):
            text = projectmap.build(root, limit)
            self.assertLessEqual(len(text), limit)
            self.assertIn("Sells green widgets", text)
        self.assertIn("more files", text)

    def test_odd_projects(self):
        self.assertEqual(projectmap.build(tmpdir()), "")
        self.assertEqual(projectmap.build(tmpdir() / "missing"), "")
        text = projectmap.build(project({"bad.py": "def broken(:\n", "package.json": "[1", "ok.py": "def fine(): pass"}))
        self.assertIn("fine", text)
        self.assertIn("bad.py", text)


class AgentMapTests(unittest.TestCase):
    def agent(self, provider="gemini"):
        root = project()
        return root, agent_module.Agent(provider, tools.Workspace(root), UI())

    def system(self, agent):
        with mock.patch.object(ai, "chat", return_value=reply("ok")) as chat:
            agent.run_turn("hi")
        return chat.call_args.args[1][0]["content"]

    def test_the_ai_gets_the_map_and_it_follows_changes(self):
        root, agent = self.agent()
        self.assertIn("Stores orders", self.system(agent))
        (root / "shop" / "refunds.py").write_text("def refund(): pass", encoding="utf-8")
        self.assertIn("refunds.py", self.system(agent))
        agent.ws = tools.Workspace(project({"other.py": "def elsewhere(): pass"}))
        text = self.system(agent)
        self.assertIn("elsewhere", text)
        self.assertNotIn("Stores orders", text)

    def test_is_built_again_only_after_a_change(self):
        root, agent = self.agent()
        with mock.patch.object(projectmap, "build", wraps=projectmap.build) as build:
            self.system(agent)
            self.system(agent)
            self.assertEqual(build.call_count, 1)
            (root / "shop" / "db.py").write_text("def renamed_function(): pass", encoding="utf-8")
            self.assertIn("renamed_function", self.system(agent))
            self.assertEqual(build.call_count, 2)

    def test_local_models_get_a_smaller_map(self):
        _, agent = self.agent()
        self.assertLessEqual(len(agent.project_map("ollama")), config.PROJECT_MAP_CHARS_LOCAL)
        self.assertLess(config.PROJECT_MAP_CHARS_LOCAL, config.PROJECT_MAP_CHARS)

    def test_can_be_turned_off(self):
        with mock.patch.object(config, "PROJECT_MAP", False):
            _, agent = self.agent()
            self.assertNotIn("Stores orders", self.system(agent))

    def test_ask_and_subagents_get_it_too(self):
        _, agent = self.agent()
        with mock.patch.object(ai, "chat", return_value=reply("ok")) as chat:
            multi.ask(agent, [("claude", None)], "q")
            agent._run_call({"id": "1", "function": {"name": "run_subagents",
                                                     "arguments": json.dumps({"tasks": [{"task": "t"}]})}})
        self.assertEqual(chat.call_count, 2)
        for call in chat.call_args_list:
            self.assertIn("Stores orders", call.args[1][0]["content"])

    def test_map_command_shows_it(self):
        _, agent = self.agent()
        cli.handle_command("/map", agent, agent.ui, [])
        self.assertIn("Stores orders", str(agent.ui.console.print.call_args))


if __name__ == "__main__":
    unittest.main()
