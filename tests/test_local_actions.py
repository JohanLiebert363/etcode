"""Local models that describe work instead of doing it, moving between folders, and room for text."""
import json
import unittest
from types import SimpleNamespace as NS
from unittest import mock

from test_multimodel import Base, make_agent, reply
from test_team import UI as TeamUI
from test_v04 import FakeUI, tool_call

from etcode import ai, cli, config, team, tools

TALK = "Save this as a.py:\n```python\nprint(1)\n```\nThen run it."


class UI(FakeUI):
    answer = ("yes", "")

    def confirm_command(self, command, folder): return self.answer
    def confirm_change(self, change, diff): return self.answer


def steps(*found, wants="action"):
    return reply(json.dumps({"wants": wants, "steps": list(found)}))


def write(path, content): return {"tool": "write_file", "path": path, "content": content}
def run(command): return {"tool": "run_command", "command": command}


class DescribedWorkTests(Base):
    def turn(self, *replies, provider="ollama", text="make a script", before=None, answer=("yes", "")):
        self.root, self.agent = make_agent(provider, UI())
        self.agent.ui.answer = answer
        if before:
            before(self.root)
        with mock.patch.object(ai, "chat", side_effect=replies) as self.chat, \
                mock.patch.object(self.agent, "_retrieve_rag_context"):
            self.agent.run_turn(text)

    def test_described_work_is_done(self):
        self.turn(reply(TALK), steps(write("a.py", "print(1)\n"), run("echo ran")), reply("Done."))
        self.assertEqual((self.root / "a.py").read_text(encoding="utf-8"), "print(1)\n")
        self.assertEqual([m["role"] for m in self.agent.messages], ["user", "assistant", "tool", "tool", "assistant"])
        self.assertIn("ran", self.agent.messages[3]["content"])
        asked = self.chat.call_args_list[1]
        self.assertTrue(asked.kwargs["schema"])
        self.assertTrue(asked.args[1][1]["content"].endswith("The last thing the user said: make a script"))

    def test_explanations_and_failures_leave_the_reply(self):
        for second in (steps(wants="explanation"), reply("not json"), reply('{"wants": "action"}'), RuntimeError("x")):
            self.turn(reply(TALK), second)
            self.assertEqual([m["role"] for m in self.agent.messages], ["user", "assistant"])
            self.assertEqual(self.agent.messages[-1]["content"], TALK)

    def test_only_local_models_and_only_replies_with_code(self):
        self.turn(reply(TALK), provider="gemini")
        self.assertEqual(self.chat.call_count, 1)
        self.turn(reply("Hello!"))
        self.assertEqual(self.chat.call_count, 1)

    def test_commands_as_inline_code(self):
        self.turn(reply("I will run `echo 1`. Please approve."), steps(run("echo 1")), reply("`echo 1` was run."))
        self.assertEqual((self.agent.commands_run, self.chat.call_count), (1, 3))

    def test_no_endless_repeats(self):
        again = steps(write("a.py", "x"))
        self.turn(reply(TALK), again, reply(TALK), again)                   # the same step is not done twice
        self.assertEqual(self.agent.changes_applied, 1)
        self.turn(reply(TALK), steps(run("echo 1")), reply(TALK), steps(run("echo 2")), reply(TALK))
        self.assertEqual(self.agent.commands_run, 2)

    def test_a_file_is_written_once_per_request(self):
        self.turn(reply(TALK), steps(write("a.py", "x")), reply(TALK), steps(write("a.py", "y"), run("echo hi")), reply("ok"))
        self.assertEqual((self.root / "a.py").read_text(encoding="utf-8"), "x")
        self.assertEqual(self.agent.commands_run, 1)

    def test_a_folder_is_not_an_empty_file(self):
        call = reply("", [tool_call("write_file", {"path": "stuff", "content": ""}, "1")])
        self.turn(call, reply("ok"))
        self.assertIn("mkdir", self.agent.messages[2]["content"])
        self.assertFalse((self.root / "stuff").exists())

    def test_you_see_what_a_command_printed(self):
        import io
        from rich.console import Console
        from etcode.ui import TerminalUI
        terminal = TerminalUI(interactive=False)
        terminal.console = Console(file=io.StringIO(), width=80)
        terminal.show_result("exit code: 0\n--- stdout ---\n" + "\n".join(f"line {n}" for n in range(20)))
        terminal.show_result("exit code: 1\n--- stderr ---\n[red]bad")
        out = terminal.console.file.getvalue()
        for part in ("line 0", "8 more lines", "exit code: 1", "[red]bad"):
            self.assertIn(part, out)
        self.assertNotIn("exit code: 0", out)

    def test_a_direct_write_must_read_first_too(self):
        write_it = reply("", [tool_call("write_file", {"path": "a.py", "content": "new"}, "1")])
        read_it = reply("", [tool_call("read_file", {"path": "a.py"}, "2")])
        there = lambda root: (root / "a.py").write_text("yours", encoding="utf-8")
        self.turn(write_it, reply("ok"), before=there)
        self.assertEqual((self.root / "a.py").read_text(encoding="utf-8"), "yours")
        self.turn(read_it, write_it, reply("ok"), before=there)
        self.assertEqual((self.root / "a.py").read_text(encoding="utf-8"), "new")

    def test_no_means_no(self):
        self.turn(reply(TALK), steps(write("a.py", "x")), reply(TALK), answer=("no", ""))
        self.assertFalse((self.root / "a.py").exists())
        self.assertEqual(self.chat.call_count, 3)

    def test_a_file_it_has_not_read_is_read_instead_of_replaced(self):
        self.turn(reply(TALK), steps(write("a.py", "x")), reply("ok"),
                  before=lambda root: (root / "a.py").write_text("yours", encoding="utf-8"))
        self.assertEqual((self.root / "a.py").read_text(encoding="utf-8"), "yours")
        self.assertIn("yours", self.agent.messages[2]["content"])


class FolderTests(Base):
    def setUp(self):
        super().setUp()
        self.root, self.agent = make_agent("ollama", UI())
        (self.root / "sub" / "deep").mkdir(parents=True)

    def ai_does(self, name, **args):
        with mock.patch.object(ai, "chat", side_effect=[reply("", [tool_call(name, args, "1")]), reply("ok")]), \
                mock.patch.object(self.agent, "_retrieve_rag_context"):
            self.agent.run_turn("go")
        return self.agent.messages[-2]["content"]

    def test_cd_target(self):
        for command, want in (("cd sub", "sub"), ('cd /d "my dir"', "my dir"), ("CD ..", ".."), ("cd 'a b'", "a b"),
                              ("cd sub && dir", None), ("cd", None), ("cd $HOME", None), ("cdx a", None),
                              ("cd %TEMP%", None), ("cd a; b", None)):
            self.assertEqual(tools.cd_target(command), want, command)

    def test_the_ai_can_go_into_a_folder_and_back(self):
        self.assertIn("workspace is now", self.ai_does("run_command", command="cd sub"))
        self.assertEqual(self.agent.ws.root, (self.root / "sub").resolve())
        self.ai_does("write_file", path="new.txt", content="x")
        self.assertTrue((self.root / "sub" / "new.txt").exists())
        self.ai_does("run_command", command="cd ..")
        self.assertEqual(self.agent.ws.root, self.root.resolve())
        self.assertEqual([c.rel for c in self.agent.ws.net_changes()], ["sub/new.txt"])
        point = self.agent.checkpoints()[1]
        self.agent.ws.move("sub/deep")
        self.assertEqual(self.agent.rewind(point), (["../new.txt"], []))
        self.assertFalse((self.root / "sub" / "new.txt").exists())

    def test_not_out_of_the_folder_you_chose(self):
        for target in ("..", "/", "sub/../.."):
            self.assertIn("Error", self.ai_does("run_command", command=f"cd {target}"))
        self.assertIn("no folder", self.ai_does("run_command", command="cd nope"))
        self.assertEqual(self.agent.ws.root, self.root.resolve())

    def test_declined(self):
        self.agent.ui.answer = ("no", "")
        self.assertIn("declined", self.ai_does("run_command", command="cd sub"))
        self.assertEqual(self.agent.ws.root, self.root.resolve())

    def test_you_can_type_it_too(self):
        cli.run_user_command("cd sub", self.agent, self.agent.ui, [])
        self.assertEqual(self.agent.ws.root, (self.root / "sub").resolve())


class RoomTests(Base):
    def test_ollama_is_asked_for_enough_room(self):
        import litellm
        done = NS(choices=[NS(message=NS(content="x", tool_calls=None))], usage=None)
        with mock.patch.object(litellm, "completion", return_value=done) as call:
            ai.chat("ollama", [{"role": "user", "content": "x"}])
            self.assertEqual(call.call_args.kwargs["num_ctx"], config.OLLAMA_CONTEXT)
            with mock.patch.object(config, "OLLAMA_CONTEXT", 0):
                ai.chat("ollama", [{"role": "user", "content": "x"}])
            self.assertNotIn("num_ctx", call.call_args.kwargs)
            with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "k"}):
                ai.chat("gemini", [{"role": "user", "content": "x"}])
            self.assertNotIn("num_ctx", call.call_args.kwargs)

    def test_old_messages_go_before_the_rules_do(self):
        _, agent = make_agent("ollama", UI())
        agent.messages = [{"role": "user", "content": "x" * 20_000} for _ in range(5)]
        agent._trim()
        rules = ai.estimate_tokens([agent.system_prompt(), {"content": json.dumps(agent._tool_specs())}])
        self.assertLess(rules + agent.estimated_tokens(), config.OLLAMA_CONTEXT)
        self.assertTrue(agent.messages)


class TeamTests(Base):
    def test_nothing_is_not_a_task(self):
        _, agent = make_agent("ollama", TeamUI())
        with mock.patch.object(team, "run") as go:
            cli.handle_command("/team \\", agent, agent.ui, [])
        go.assert_not_called()
        self.assertIn("not a task", agent.ui.warnings[-1])

    def test_a_bad_key_fails_once_and_says_what_to_do(self):
        _, agent = make_agent("ollama", TeamUI())
        members = team.lineup(agent, {"critic": team.Member("claude")})
        AuthenticationError = type("AuthenticationError", (Exception,), {})
        asked = []

        def chat(provider, *a, **k):
            asked.append(provider)
            if provider == "claude":
                raise AuthenticationError("invalid x-api-key")
            return reply("[Boss] text\n\n[Critic]\nVERDICT: FIX")
        with mock.patch.object(ai, "chat", side_effect=chat):
            result = team.run(agent, members, "x")
        self.assertEqual(asked.count("claude"), 1)
        self.assertIn("etcode keys", agent.ui.warnings[0])
        self.assertEqual(result, "text")

    def test_call_as_a_list_item(self):
        rest, calls = ai.calls_in_text('1. {"name": "list_files", "arguments": {"path": "."}}', {"list_files"})
        self.assertEqual((rest, len(calls)), ("", 1))


if __name__ == "__main__":
    unittest.main()
