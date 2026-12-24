"""/team: planner, builder, critic and boss."""
import subprocess
import unittest
from types import SimpleNamespace as NS
from unittest import mock

from test_multimodel import UI as BaseUI
from test_multimodel import Base, make_agent, reply
from test_v04 import tool_call

from etcode import ai, cli, config, team


class UI(BaseUI):
    def show_attachments(self, attached, notes): pass
    def show_usage(self, text): pass


class TeamBase(Base):
    program = None

    def setUp(self):
        super().setUp()
        for patch in (mock.patch.object(team.shutil, "which", side_effect=lambda name: self.program),
                      mock.patch.object(config, "AUTOSAVE", False)):
            patch.start()
            self.addCleanup(patch.stop)

    def play(self, text, provider="gemini", fail=(), confirms=(), pending=None, texts={}):
        """Run /team with fake AIs. Returns the agent and the (provider, role, log) of every request."""
        _, agent = make_agent(provider, UI(confirms=confirms))
        calls = []

        def chat(name, messages, **kw):
            role = messages[0]["content"].split("You are the ")[1].split()[0]
            calls.append((name, role, messages[1]["content"]))
            if (name, role) in fail or role in fail:
                raise RuntimeError("boom")
            return reply(texts.get(role, f"{role} text"))

        with mock.patch.object(ai, "chat", side_effect=chat):
            cli.handle_command(text, agent, agent.ui, [] if pending is None else pending)
        return agent, calls


class LineupTests(TeamBase):
    def critic(self, provider, ready, program=None):
        self.program = program
        with mock.patch.object(config, "configured_providers", return_value=ready):
            _, agent = make_agent(provider)
            return team.lineup(agent, {})["critic"].provider

    def test_critic_is_another_ai_when_there_is_one(self):
        self.assertEqual(self.critic("ollama", ["openai", "claude", "ollama"]), "claude")
        self.assertEqual(self.critic("ollama", ["ollama"], "/opt/x/claude"), "claude-code")
        self.assertEqual(self.critic("claude", ["claude", "gemini"], "/opt/x/claude"), "gemini")
        self.assertEqual(self.critic("claude", ["claude", "ollama"], "/opt/x/claude"), "claude")
        self.assertEqual(self.critic("ollama", ["ollama"]), "ollama")

    def test_parse(self):
        self.program = "/opt/x/claude"
        _, agent = make_agent()
        chosen, rounds, task = team.parse(agent, "critic=claude-code:opus rounds=3 builder=ollama:qwen3:8b set x=1\nplease")
        self.assertEqual(rounds, 3)
        self.assertEqual(chosen, {"critic": team.Member("claude-code", "opus"),
                                  "builder": team.Member("ollama", "ollama_chat/qwen3:8b")})
        self.assertEqual(task, "set x=1\nplease")
        self.assertEqual(team.parse(agent, "critic=security x")[0]["critic"].specialist, "security")
        for bad in ("critic=nope x", "critic= x", "builder=security x", "critic=claude-code:a&b x", "critic=claude-code: x", "rounds=0 x", "rounds=9 x"):
            with self.assertRaises(ValueError, msg=bad):
                team.parse(agent, bad)
        self.program = None
        with self.assertRaisesRegex(ValueError, "not installed"):
            team.parse(agent, "critic=claude-code x")

    def test_a_program_in_the_project_is_not_claude_code(self):
        root, _ = make_agent()
        self.program = str(root / "claude")
        self.assertIsNone(team.claude_code_path(root))


class RunTests(TeamBase):
    def test_everyone_sees_the_log_and_the_final_answer_is_kept(self):
        pending = ["OUTPUT"]
        agent, calls = self.play("/team rounds=1 do it", pending=pending)
        self.assertEqual([(p, r) for p, r, _ in calls],
                         [("gemini", "Planner"), ("gemini", "Builder"), ("claude", "Critic"), ("gemini", "Boss")])
        for part in ("do it", "OUTPUT", "Planner text", "Builder text", "Critic text"):
            self.assertIn(part, calls[-1][2])
        self.assertEqual([m["role"] for m in agent.messages], ["user", "assistant"])
        self.assertIn("Boss text", agent.messages[1]["content"])
        self.assertNotIn("Critic text", agent.messages[1]["content"])
        self.assertEqual((agent.usage["prompt"], pending), (40, []))

    def test_another_member_takes_over(self):
        agent, calls = self.play("/team rounds=1 x", fail=[("claude", "Critic")])
        self.assertEqual([p for p, r, _ in calls if r == "Critic"], ["claude", "gemini"])
        self.assertIn("Boss text", agent.messages[1]["content"])

    def test_failures(self):
        agent, _ = self.play("/team x", fail=["Builder"])
        self.assertEqual(agent.messages, [])
        agent, calls = self.play("/team x", fail=["Critic"])
        self.assertNotIn("Boss", [r for _, r, _ in calls])
        self.assertIn("Builder text", agent.messages[1]["content"])
        agent, _ = self.play("/team x", fail=["Boss"])
        self.assertIn("Builder text", agent.messages[1]["content"])
        self.assertIn("Critic text", agent.messages[1]["content"])

    def test_local_chat_asks_before_using_a_cloud_critic(self):
        agent, calls = self.play("/team x", "ollama", confirms=[False])
        self.assertEqual({p for p, _, _ in calls}, {"ollama"})
        agent, calls = self.play("/team x", "ollama", confirms=[True])
        self.assertEqual(calls[2][0], "claude")
        agent, calls = self.play("/team critic=gemini x", "ollama")
        self.assertEqual((calls[2][0], agent.ui.asked), ("gemini", []))

    def test_rounds_stop_when_the_critic_is_satisfied(self):
        agent, calls = self.play("/team x", texts={"Critic": "Fine.\n\n**VERDICT: OK**"})
        self.assertEqual([r for _, r, _ in calls], ["Planner", "Builder", "Critic"])
        self.assertIn("Builder text", agent.messages[1]["content"])
        agent, calls = self.play("/team x", texts={"Critic": "VERDICT: FIX"})
        self.assertEqual([r for _, r, _ in calls], ["Planner", "Builder"] + ["Critic", "Boss"] * 2)
        self.assertIn("[Boss]\nBoss text", calls[4][2])          # the second round is about the Boss's version
        self.assertNotIn("Builder text", calls[4][2])
        self.assertTrue(any("not seen the last fixes" in i for i in agent.ui.infos))

    def test_verdict(self):
        self.assertTrue(team.is_satisfied("Say VERDICT: FIX if bad.\nVERDICT: OK"))
        for text in ("", "all good", "VERDICT: OK or not\nVerdict - FIX"):
            self.assertFalse(team.is_satisfied(text))

    def test_members_can_read_files_but_not_secrets_or_write(self):
        root, agent = make_agent(ui=UI())
        (root / "a.py").write_text("SECRET_OF_A = 1", encoding="utf-8")
        (root / ".env").write_text("K=hidden", encoding="utf-8")
        steps = [reply("", [tool_call("read_file", {"path": "a.py"}, "1"), tool_call("read_file", {"path": ".env"}, "2"),
                            tool_call("write_file", {"path": "b", "content": "x"}, "3")]),
                 reply('```json\n{"name": "list_files", "arguments": {}}\n```'), reply("DONE")]
        with mock.patch.object(ai, "chat", side_effect=steps) as chat:
            self.assertEqual(team._ask(agent, "builder", team.Member("gemini"), "log"), "DONE")
        results = [m["content"] for m in chat.call_args.args[1] if m["role"] == "tool"]
        self.assertIn("SECRET_OF_A", results[0])
        self.assertTrue(results[1].startswith("Error") and "hidden" not in results[1])
        self.assertTrue(results[2].startswith("Error"))
        self.assertIn("a.py", results[3])                       # a call that was written as text
        self.assertFalse((root / "b").exists())

    def test_model_without_tools_and_endless_reading(self):
        _, agent = make_agent(ui=UI())
        with mock.patch.object(ai, "chat", side_effect=[RuntimeError("x does not support tools"), reply("OK")]) as chat:
            self.assertEqual(team._ask(agent, "boss", team.Member("ollama"), "log"), "OK")
        self.assertNotIn("tools", chat.call_args.kwargs)
        again = lambda *a, **k: reply("so far", [tool_call("list_files", {}, "1")])
        with mock.patch.object(ai, "chat", side_effect=again) as chat:
            self.assertEqual(team._ask(agent, "boss", team.Member("gemini"), "log"), "so far")
        self.assertEqual(chat.call_count, team.MAX_READ_STEPS + 1)

    def test_offers_to_apply_code(self):
        code = {"Critic": "VERDICT: OK", "Builder": "```\nx\n```"}
        with mock.patch.object(cli.Agent, "run_turn") as turn:
            self.play("/team x", texts=code, confirms=[False])
            turn.assert_not_called()
            self.play("/team x", texts=code, confirms=[True])
            turn.assert_called_once()

    def test_no_task_shows_the_lineup(self):
        agent, calls = self.play("/team")
        self.assertEqual(calls, [])
        self.assertIn("Critic: Anthropic Claude", agent.ui.infos[0])

    def test_specialist_critic(self):
        _, agent = make_agent(ui=UI())
        with mock.patch.object(ai, "chat", return_value=reply("TEXT")) as chat:
            cli.handle_command("/team critic=security x", agent, agent.ui, [])
        self.assertEqual(agent.subagent_runs[0]["agent"], "security")
        critic = chat.call_args_list[2]
        self.assertIn("security reviewer", critic.args[1][0]["content"])
        self.assertIn("[Builder]", critic.args[1][1]["content"])

    def test_claude_code(self):
        self.program = "/opt/x/claude"
        done = NS(returncode=0, stdout=" CC TEXT\n", stderr="")
        with mock.patch.object(team.subprocess, "run", return_value=done) as run:
            _, calls = self.play("/team critic=claude-code rounds=1 TASKTEXT")
        args, kwargs = run.call_args.args[0], run.call_args.kwargs
        self.assertEqual(args[:4], ["/opt/x/claude", "-p", "--model", "sonnet"])
        self.assertEqual(args[-2:], ["--tools", ""])
        self.assertNotIn("TASKTEXT", " ".join(args))
        self.assertNotIn("\n", " ".join(args))
        self.assertIn("TASKTEXT", kwargs["input"])
        self.assertIn("CC TEXT", calls[-1][2])
        for problem in ({"return_value": NS(returncode=1, stdout="", stderr="not signed in")},
                        {"side_effect": subprocess.TimeoutExpired("claude", 300)}):
            with mock.patch.object(team.subprocess, "run", **problem):
                agent, calls = self.play("/team critic=claude-code rounds=1 x")
            self.assertEqual([p for p, r, _ in calls if r == "Critic"], ["gemini"])


if __name__ == "__main__":
    unittest.main()
