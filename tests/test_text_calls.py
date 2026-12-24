"""Small local models: tool calls written as text, and what Windows users type."""
import json
import unittest
from types import SimpleNamespace as NS
from unittest import mock

from test_multimodel import Base, make_agent
from test_v04 import FakeUI

from etcode import ai, cli, rag

NAMES = {"run_command", "read_file"}
MKDIR = '{ "name": "run_command", "arguments": { "command": "mkdir etcworks" } }'


class ParseTests(unittest.TestCase):
    def calls(self, text):
        rest, calls = ai.calls_in_text(text, NAMES)
        return rest, [(c.function.name, json.loads(c.function.arguments)) for c in calls]

    def test_forms_that_models_write(self):
        want = [("run_command", {"command": "mkdir etcworks"})]
        for text in (MKDIR, f"```json\n{MKDIR}\n```", f"<tool_call>\n{MKDIR}\n</tool_call>", f"<tool_call>{MKDIR}", f"[{MKDIR}]",
                     '{"name": "run_command", "parameters": {"command": "mkdir etcworks"}}',
                     '{"name": "run_command", "arguments": "{\\"command\\": \\"mkdir etcworks\\"}"}',
                     '{"type": "function", "function": ' + MKDIR + "}"):
            self.assertEqual(self.calls(text), ("", want), text)
        self.assertEqual(self.calls(f"{MKDIR}\n{MKDIR}"), ("", want * 2))
        self.assertEqual(self.calls(f"I will make it:\n```json\n{MKDIR}\n```"), ("I will make it:", want))

    def test_file_text_between_backticks(self):
        code = 'package main\n\nfunc main() {\n\tfmt.Println("a\\n", `raw`)\n}'
        call = '{\n  "name": "read_file",\n  "arguments": {\n    "path": "a.go",\n    "content": `' + code + '`\n  }\n}'
        want = [("read_file", {"path": "a.go", "content": code})]
        self.assertEqual(self.calls(call), ("", want))
        self.assertEqual(self.calls(f"Let's create it.\n\n```json\n{call}\n```"), ("Let's create it.", want))
        for text in ("Use `x`, then `y`.", '{"name": "read_file", "arguments": {"path": `a}}', '{"a": `b`}'):
            self.assertEqual(self.calls(text), (text, []))

    def test_other_text_is_left_alone(self):
        for text in ("", "Hello", '{"name": "Ann", "arguments": {}}', '{"name": "run_command"}', "[]", "3", '"x"',
                     f"Write {MKDIR} to call it", '```json\n{"name": "etcode", "version": 1}\n```',
                     '{"name": ["run_command"], "arguments": {}}', '{"name": "run_command", "arguments": "x"}', "```\nx\n```"):
            self.assertEqual(self.calls(text), (text, []), text)


class ChatTests(Base):
    def run_turn(self, provider, answers):
        import litellm
        root, agent = make_agent(provider, FakeUI())
        done = [NS(choices=[NS(message=NS(content=text, tool_calls=None))], usage=None) for text in answers]
        with mock.patch.object(litellm, "completion", side_effect=done), \
                mock.patch.dict("os.environ", {"GEMINI_API_KEY": "k"}), \
                mock.patch.object(agent, "_retrieve_rag_context"), \
                mock.patch.object(agent.ui, "confirm_command", create=True, return_value=("yes", "")) as asked:
            agent.run_turn("make a folder")
        return root, agent, asked

    def test_the_folder_is_made_after_asking(self):
        root, agent, asked = self.run_turn("ollama", [MKDIR, "Done."])
        asked.assert_called_once()
        self.assertTrue((root / "etcworks").is_dir())
        self.assertEqual([m["role"] for m in agent.messages], ["user", "assistant", "tool", "assistant"])

    def test_cloud_models_are_taken_at_their_word(self):
        root, _, asked = self.run_turn("gemini", [MKDIR])
        asked.assert_not_called()
        self.assertFalse((root / "etcworks").exists())


class SmallThingsTests(Base):
    def test_commands_for_windows(self):
        for typed, want in (("ls", "dir"), ("ls -la src/a", "dir /a src\\a"), ("cat a/b.txt", "type a\\b.txt"),
                            ("pwd", "cd"), ("git status", "git status"), ("ls | sort", "ls | sort"), ("ls -R", "ls -R"),
                            ("cat", "cat")):
            self.assertEqual(cli.for_windows(typed), want)

    def test_no_warning_about_rag_that_was_never_set_up(self):
        _, agent = make_agent("ollama")
        with mock.patch.object(rag, "search_code", side_effect=rag.RAGNotSetUp("no chromadb")):
            agent._retrieve_rag_context("x")
        self.assertEqual(agent.ui.warnings, [])
        with mock.patch.object(rag, "search_code", side_effect=rag.RAGUnavailable("broken")):
            agent._retrieve_rag_context("x")
        self.assertEqual(len(agent.ui.warnings), 1)


if __name__ == "__main__":
    unittest.main()
