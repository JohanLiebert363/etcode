"""Several models in one chat, subagents, /compact, /export and the local AI setup."""
import json
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from etcode import agent as agent_module  # noqa: E402
from etcode import (ai, cli, config, localsetup, multi, ollama, parallel, rag,  # noqa: E402
                    subagents, tools, transcript)

from test_v04 import FakeUI, tmpdir, tool_call  # noqa: E402

USAGE = {"prompt": 10, "completion": 5, "estimated": False, "cost": 0.001}


class UI(FakeUI):
    interactive = True

    def __init__(self, picks=(), confirms=()):
        super().__init__()
        self.model_answers, self.infos, self.logs = [], [], []
        self.picks, self.confirms, self.asked = list(picks), list(confirms), []
        self.console = mock.MagicMock()

    def info(self, t): self.infos.append(t)
    def show_model_answer(self, label, text): self.model_answers.append((label, text))
    def tool_log(self, n, a): self.logs.append((n, a))
    def pick_option(self, options, default=None, message=""):
        self.options = options
        return self.picks.pop(0)

    def confirm(self, message):
        self.asked.append(message)
        return self.confirms.pop(0)

    def download_progress(self, title):
        return mock.MagicMock()


def reply(text="", calls=None):
    return ai.Reply(text, calls or [], dict(USAGE))


def make_agent(provider="gemini", ui=None):
    root = tmpdir()
    return root, agent_module.Agent(provider, tools.Workspace(root), ui or UI())


class Base(unittest.TestCase):
    def setUp(self):
        for patch in (mock.patch.dict(config.MODEL_OVERRIDES, {}, clear=True),
                      mock.patch.object(config, "config_dir", return_value=tmpdir()),
                      mock.patch.object(config, "ollama_models", return_value=["qwen3:8b"]),
                      mock.patch.object(config, "configured_providers", return_value=["openai", "gemini", "claude", "ollama"])):
            patch.start()
            self.addCleanup(patch.stop)


class ConfigTests(unittest.TestCase):
    def setUp(self):
        for patch in (mock.patch.dict(config.MODEL_OVERRIDES, {}, clear=True),
                      mock.patch.object(config, "config_dir", return_value=tmpdir())):
            patch.start()
            self.addCleanup(patch.stop)

    def test_ollama_is_ready_only_with_a_model(self):
        with mock.patch.object(config, "get_key", return_value=""):
            with mock.patch.object(config, "ollama_models", return_value=[]):
                self.assertEqual(config.configured_providers(), [])
            with mock.patch.object(config, "ollama_models", return_value=["qwen3:8b"]):
                self.assertEqual(config.configured_providers(), ["ollama"])

    def test_cloud_providers_come_before_ollama(self):
        with mock.patch.object(config, "get_key", return_value="k"), \
                mock.patch.object(config, "ollama_models", return_value=["qwen3:8b"]):
            self.assertEqual(config.configured_providers()[-1], "ollama")

    def test_ollama_model_choice(self):
        with mock.patch.object(config, "ollama_models", return_value=["llama3.2:3b", "qwen3:8b"]):
            self.assertEqual(config.model_for("ollama"), "ollama_chat/llama3.2:3b")   # default is not installed
            config.save_setting("ollama_model", "qwen3:8b")
            self.assertEqual(config.model_for("ollama"), "ollama_chat/qwen3:8b")
            with mock.patch.dict("os.environ", {"ETCODE_MODEL_OLLAMA": "ollama_chat/env:1b"}):
                self.assertEqual(config.model_for("ollama"), "ollama_chat/env:1b")
        with mock.patch.object(config, "ollama_models", return_value=["qwen2.5-coder:7b", "a:1b"]):
            (config.config_dir() / "settings.json").unlink()
            self.assertEqual(config.model_for("ollama"), "ollama_chat/qwen2.5-coder:7b")

    def test_parse_model_ref(self):
        self.assertEqual(config.parse_model_ref("claude"), ("claude", None))
        self.assertEqual(config.parse_model_ref("claude:claude-opus-5-5"), ("claude", "anthropic/claude-opus-5-5"))
        self.assertEqual(config.parse_model_ref("openai:openai/gpt-4o"), ("openai", "openai/gpt-4o"))
        self.assertEqual(config.parse_model_ref("ollama:qwen3:8b"), ("ollama", "ollama_chat/qwen3:8b"))
        self.assertEqual(config.parse_model_ref("ollama:hf.co/a/b:Q4"), ("ollama", "ollama_chat/hf.co/a/b:Q4"))
        for bad in ("", "nope", "nope:x", "claude:"):
            with self.assertRaises(ValueError):
                config.parse_model_ref(bad)

    def test_damaged_settings_count_as_empty(self):
        (config.config_dir() / "settings.json").write_text("[1", encoding="utf-8")
        self.assertEqual(config.load_settings(), {})


class PaceTests(unittest.TestCase):
    def test_parallel_requests_each_get_their_own_slot(self):
        sleeps = []
        with mock.patch.object(config, "REQUESTS_PER_MINUTE", 6), \
                mock.patch.object(ai, "_last_request", [95.0]), \
                mock.patch.object(ai.time, "monotonic", return_value=100.0), \
                mock.patch.object(ai.time, "sleep", side_effect=sleeps.append):
            for _ in range(3):
                ai._pace(None, "gemini")
        self.assertEqual(sleeps, [5.0, 15.0, 25.0])

    def test_chat_uses_the_given_model(self):
        import litellm
        done = NS(choices=[NS(message=NS(content="ok", tool_calls=None))], usage=None)
        with mock.patch.dict("os.environ", {"OPENAI_API_KEY": "k"}), \
                mock.patch.object(litellm, "completion", return_value=done) as call:
            ai.chat("openai", [], model="openai/other")
        self.assertEqual(call.call_args.kwargs["model"], "openai/other")


    def test_local_models_get_more_time(self):
        import litellm
        done = NS(choices=[NS(message=NS(content="ok", tool_calls=None))], usage=None)
        with mock.patch.object(config, "ollama_models", return_value=["qwen3:8b"]), \
                mock.patch.dict("os.environ", {"OPENAI_API_KEY": "k"}), \
                mock.patch.object(litellm, "completion", return_value=done) as call:
            ai.chat("openai", [])
            ai.chat("ollama", [])
        times = [c.kwargs["timeout"] for c in call.call_args_list]
        self.assertEqual(times, [config.REQUEST_TIMEOUT, config.LOCAL_REQUEST_TIMEOUT])
        self.assertGreater(times[1], times[0])


class ParallelTests(unittest.TestCase):
    def test_runs_together_and_keeps_order_and_errors(self):
        barrier = threading.Barrier(2, timeout=5)
        seen = []

        def good(cancel):
            barrier.wait()
            return "a"

        def bad(cancel):
            barrier.wait()
            raise ValueError("b")

        results = parallel.run_all([good, bad], lambda i, r: seen.append(i))
        self.assertEqual(results[0], "a")
        self.assertIsInstance(results[1], ValueError)
        self.assertEqual(sorted(seen), [0, 1])

    def test_ctrl_c_cancels_without_waiting(self):
        events = []

        def slow(cancel):
            events.append(cancel)
            cancel.wait(10)

        def interrupt(cancel):
            return None

        def on_done(index, result):
            raise KeyboardInterrupt

        start = time.monotonic()
        with self.assertRaises(KeyboardInterrupt):
            parallel.run_all([slow, interrupt], on_done)
        self.assertLess(time.monotonic() - start, 5)
        self.assertTrue(events[0].is_set())


HISTORY = [
    {"role": "user", "content": "look"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}]},
    {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "A_CONTENT"},
    {"role": "assistant", "content": "It is a file."},
]


class TranscriptTests(Base):
    def test_flatten_has_only_plain_alternating_text(self):
        flat = transcript.flatten(HISTORY)
        self.assertEqual([m["role"] for m in flat], ["user", "assistant", "user", "assistant"])
        self.assertTrue(all(set(m) == {"role", "content"} and m["content"] for m in flat))
        self.assertIn("read_file", flat[1]["content"])
        self.assertIn("A_CONTENT", flat[2]["content"])

    def test_compact_replaces_the_history(self):
        _, agent = make_agent()
        agent.messages = HISTORY + [{"role": "user", "content": "x" * 5000}, {"role": "assistant", "content": "ok"}]
        with mock.patch.object(ai, "chat", return_value=reply("SHORT")) as chat:
            before, after = transcript.compact(agent)
        self.assertLess(after, before)
        self.assertNotIn("tools", chat.call_args.kwargs)
        self.assertEqual([m["role"] for m in agent.messages], ["user", "assistant"])
        self.assertIn("SHORT", agent.messages[0]["content"])
        self.assertEqual(agent.usage["prompt"], 10)

    def test_failed_compact_keeps_the_history(self):
        _, agent = make_agent()
        agent.messages = list(HISTORY)
        for result in (reply(""), reply("much longer " * 500)):
            with mock.patch.object(ai, "chat", return_value=result):
                with self.assertRaises(transcript.TranscriptError):
                    transcript.compact(agent)
            self.assertEqual(agent.messages, HISTORY)

    def test_export(self):
        root, agent = make_agent()
        agent.messages = list(HISTORY)
        path = transcript.export(agent, "chat.md")
        text = path.read_text(encoding="utf-8")
        self.assertIn("It is a file.", text)
        self.assertIn("read_file", text)
        self.assertNotIn("A_CONTENT", text)
        for bad in ("chat.md", "../out.md", ".env"):   # exists, outside, secret name
            with self.assertRaises((transcript.TranscriptError, tools.ToolError)):
                transcript.export(agent, bad)
        self.assertEqual(transcript.export(agent, "").suffix, ".md")


class AskTests(Base):
    def test_parse_targets(self):
        self.assertEqual(multi.parse_targets("claude,gemini why?"),
                         ([("claude", None), ("gemini", None)], "why?"))
        self.assertEqual(multi.parse_targets("claude, gemini why?")[1], "why?")
        self.assertEqual(multi.parse_targets("claude,claude\nmulti\nline"), ([("claude", None)], "multi\nline"))
        self.assertEqual(len(multi.parse_targets("all hi")[0]), 4)
        for bad in ("", "claude", "nope hi", "claude,"):
            with self.assertRaises(ValueError):
                multi.parse_targets(bad)
        with mock.patch.object(config, "configured_providers", return_value=["gemini"]):
            with self.assertRaisesRegex(ValueError, "not ready"):
                multi.parse_targets("claude hi")

    def test_answers_are_shown_and_stored(self):
        _, agent = make_agent()
        agent.messages = list(HISTORY)
        sent = {}

        def chat(provider, messages, **kw):
            sent[provider] = (messages, kw)
            return reply(f"from {provider}")

        with mock.patch.object(ai, "chat", side_effect=chat):
            multi.ask(agent, [("claude", None), ("ollama", "ollama_chat/x")], "why?")
        self.assertEqual({t for _, t in agent.ui.model_answers}, {"from claude", "from ollama"})
        self.assertEqual([m["role"] for m in agent.messages[-2:]], ["user", "assistant"])
        self.assertIn("from claude", agent.messages[-1]["content"])
        self.assertIn("from ollama", agent.messages[-1]["content"])
        for messages, kw in sent.values():
            self.assertNotIn("tools", kw)
            self.assertFalse(any("tool_calls" in m or m["role"] == "tool" for m in messages))
            self.assertEqual(messages[-1]["content"], "why?")
        self.assertEqual(sent["ollama"][1]["model"], "ollama_chat/x")
        self.assertEqual(agent.usage["prompt"], 20)

    def test_one_failure_keeps_the_other_answer(self):
        _, agent = make_agent()

        def chat(provider, messages, **kw):
            if provider == "claude":
                raise RuntimeError("boom")
            return reply("fine")

        with mock.patch.object(ai, "chat", side_effect=chat):
            multi.ask(agent, [("claude", None), ("gemini", None)], "q")
        self.assertIn("fine", agent.messages[-1]["content"])
        self.assertTrue(any("boom" in w for w in agent.ui.warnings))

    def test_all_failing_leaves_history_alone(self):
        _, agent = make_agent()
        with mock.patch.object(ai, "chat", side_effect=RuntimeError("boom")):
            with self.assertRaises(multi.AskError):
                multi.ask(agent, [("claude", None), ("gemini", None)], "q")
        self.assertEqual(agent.messages, [])

    def test_ask_never_uses_local_rag_text(self):
        _, agent = make_agent("ollama")
        with mock.patch.object(ai, "chat", return_value=reply("x")), \
                mock.patch.object(rag, "search_code") as search:
            multi.ask(agent, [("ollama", None), ("claude", None)], "q")
        search.assert_not_called()


class ModelCommandTests(Base):
    def run_command(self, text, provider="gemini", picks=()):
        ui = UI(picks)
        _, agent = make_agent(provider, ui)
        cli.handle_command(text, agent, ui, [])
        return agent, ui

    def test_model_for_the_current_provider(self):
        self.run_command("/model gemini-x")
        self.assertEqual(config.model_for("gemini"), "gemini/gemini-x")
        self.run_command("/model default")
        self.assertEqual(config.model_for("gemini"), config.PROVIDERS["gemini"]["model"])

    def test_model_can_switch_provider(self):
        agent, _ = self.run_command("/model ollama:qwen3:8b")
        self.assertEqual((agent.provider, config.model_for("ollama")), ("ollama", "ollama_chat/qwen3:8b"))

    def test_ollama_model_must_be_downloaded(self):
        agent, ui = self.run_command("/model missing:1b", "ollama")
        self.assertTrue(any("etcode local missing:1b" in w for w in ui.warnings))
        self.assertNotIn("ollama", config.MODEL_OVERRIDES)

    def test_menu(self):
        agent, ui = self.run_command("/model", picks=["ollama:qwen3:8b"])
        self.assertEqual(agent.provider, "ollama")
        self.assertIn("ollama:qwen3:8b", [value for value, _ in ui.options])


class SubagentTests(Base):
    def call(self, agent, tasks, chat):
        with mock.patch.object(ai, "chat", side_effect=chat):
            return agent._run_call({"id": "1", "function": {
                "name": "run_subagents", "arguments": json.dumps({"tasks": tasks})}})

    def test_reports_come_back_and_context_is_clean(self):
        root, agent = make_agent()
        (root / "a.py").write_text("FILE_A", encoding="utf-8")
        (root / "ETCODE.md").write_text("RULES", encoding="utf-8")
        agent.messages = [{"role": "user", "content": "PRIVATE_CHAT"}]
        sent = []

        def chat(provider, messages, **kw):
            sent.append((json.dumps(messages), kw))
            return reply("REPORT")

        result = self.call(agent, [{"task": "T1", "files": ["a.py"]}, {"task": "T2"}], chat)
        self.assertEqual(result.count("REPORT"), 2)
        self.assertTrue(all("PRIVATE_CHAT" not in text and "RULES" in text for text, _ in sent))
        self.assertEqual(sum("FILE_A" in text for text, _ in sent), 1)
        self.assertEqual(agent.usage["prompt"], 20)
        self.assertEqual(len(agent.subagent_runs), 2)
        names = {t["function"]["name"] for t in sent[0][1]["tools"]}
        self.assertEqual(names, {"list_files", "read_file", "search_files"})

    def test_cannot_write_run_commands_nest_or_read_secrets(self):
        root, agent = make_agent()
        (root / ".env").write_text("TOKEN", encoding="utf-8")
        steps = [reply("", [tool_call("write_file", {"path": "x", "content": "y"}, "1"),
                            tool_call("run_command", {"command": "touch z"}, "2"),
                            tool_call("run_subagents", {"tasks": [{"task": "t"}]}, "3"),
                            tool_call("read_file", {"path": ".env"}, "4")]), reply("done")]
        sent = []

        def chat(provider, messages, **kw):
            sent.append([dict(m) for m in messages])
            return steps.pop(0)

        self.call(agent, [{"task": "t", "files": [".env"]}], chat)
        results = [m["content"] for m in sent[1] if m["role"] == "tool"]
        self.assertEqual(len(results), 4)
        self.assertTrue(all(r.startswith("Error:") for r in results), results)
        self.assertNotIn("TOKEN", json.dumps(sent))
        self.assertEqual(sorted(p.name for p in root.iterdir()), [".env"])

    def test_step_limit_asks_for_a_report(self):
        root, agent = make_agent()
        seen = []

        def chat(provider, messages, **kw):
            seen.append(messages[-1])
            if messages[-1]["role"] == "user" and "report now" in messages[-1]["content"]:
                return reply("LATE REPORT")
            return reply("", [tool_call("list_files", {})])

        with mock.patch.object(config, "SUBAGENT_MAX_STEPS", 3):
            result = self.call(agent, [{"task": "t"}], chat)
        self.assertIn("LATE REPORT", result)
        self.assertEqual(len(seen), 3)

    def test_bad_tasks_and_failures_are_reported(self):
        _, agent = make_agent()
        for bad in ([], "x", [{"task": ""}], [{"task": "t"}] * 4, [{"nope": 1}]):
            self.assertTrue(self.call(agent, bad, None).startswith("Error:"), bad)
        self.assertIn("boom", self.call(agent, [{"task": "t"}], RuntimeError("boom")))

    def test_model_choice_and_rag_gate(self):
        used = []

        def chat(provider, messages, **kw):
            used.append((provider, kw.get("model")))
            return reply("r")

        _, agent = make_agent("ollama")
        agent.subagent_model = ("claude", "anthropic/x")
        self.call(agent, [{"task": "t"}], chat)
        agent._rag_context = "LOCAL"          # the main AI may have quoted it in the task
        self.call(agent, [{"task": "t"}], chat)
        self.assertEqual(used, [("claude", "anthropic/x"), ("ollama", None)])
        self.assertTrue(agent.ui.warnings)

    def test_main_ai_is_offered_the_tool_unless_off(self):
        _, agent = make_agent()
        for on in (True, False):
            agent.subagents_on = on
            with mock.patch.object(ai, "chat", return_value=reply("x")) as chat:
                agent.run_turn("hi")
            names = {t["function"]["name"] for t in chat.call_args.kwargs["tools"]}
            self.assertEqual("run_subagents" in names, on)
            self.assertEqual("run_subagents" in chat.call_args.args[1][0]["content"], on)
        self.assertTrue(self.call(agent, [{"task": "t"}], None).startswith("Error:"))

    def test_agents_command(self):
        ui = UI()
        _, agent = make_agent(ui=ui)
        cli.handle_command("/agents model claude:x", agent, ui, [])
        self.assertEqual(agent.subagent_model, ("claude", "anthropic/x"))
        cli.handle_command("/agents model same", agent, ui, [])
        self.assertIsNone(agent.subagent_model)
        cli.handle_command("/agents off", agent, ui, [])
        self.assertFalse(agent.subagents_on)
        self.call(agent, [{"task": "t"}], None)
        cli.handle_command("/agents", agent, ui, [])


class UnfinishedReplyTests(Base):
    def turn(self, *replies):
        root, agent = make_agent()
        sent = []

        def chat(provider, messages, **kw):
            sent.append([dict(m) for m in messages])
            return replies[min(len(sent), len(replies)) - 1]

        with mock.patch.object(ai, "chat", side_effect=chat):
            agent.run_turn("go")
        return agent, sent

    def test_an_empty_reply_is_asked_again_and_not_kept(self):
        agent, sent = self.turn(reply(""), reply("done"))
        self.assertEqual(len(sent), 2)
        self.assertEqual([m["content"] for m in agent.messages], ["go", "done"])

    def test_an_announced_step_is_followed_up(self):
        agent, sent = self.turn(reply("Let me edit the file:"), reply("done"))
        self.assertEqual(sent[1][-1], {"role": "user", "content": ai.GO_ON})
        self.assertEqual([m["role"] for m in agent.messages], ["user", "assistant", "user", "assistant"])

    def test_gives_up_after_two_tries(self):
        for text in ("", "Next:"):
            _, sent = self.turn(reply(text))
            self.assertEqual(len(sent), 1 + ai.MAX_NUDGES)

    def test_normal_replies_are_left_alone(self):
        _, sent = self.turn(reply("All done."))
        self.assertEqual(len(sent), 1)

    def test_announced_steps_without_a_colon(self):
        for text in ("Let me read the file first.", "It is wrong.\n\nLet me fix that by adding a check.",
                     "Let\u2019s check the `invoice.py` file."):
            self.assertTrue(ai.is_unfinished(reply(text), "ollama"), text)
            self.assertFalse(ai.is_unfinished(reply(text), "claude"), text)

    def test_questions_and_summaries_are_not_pushed_on(self):
        for text in ("I'll add it if you agree.", "Let me know if I should change more.", "Shall I fix it?",
                     "I'll wait for your answer before I change it.", "Let me check it. All done: it returns 0.",
                     "I added the check."):
            self.assertFalse(ai.is_unfinished(reply(text), "ollama"), text)

    def test_subagents_do_the_same(self):
        _, agent = make_agent()
        with mock.patch.object(ai, "chat", side_effect=[reply(""), reply("REPORT")]):
            self.assertEqual(subagents.run_jobs(agent, [{"task": "t"}]), ["REPORT"])


class FakeOllama(BaseHTTPRequestHandler):
    models = ["qwen3:8b", "nomic-embed-text:latest"]
    pull_lines = [{"status": "downloading", "total": 10, "completed": 5}, {"status": "success"}]
    chat = {"message": {"content": "", "tool_calls": [{"function": {"name": "list_files", "arguments": {}}}]}}

    def log_message(self, *a): pass

    def _send(self, body, code=200):
        self.send_response(code)
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self):
        self._send(json.dumps({"models": [{"name": m} for m in self.models]}))

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/api/pull":
            self._send("\n".join(json.dumps(line) for line in self.pull_lines))
        else:
            self._send(json.dumps(self.chat))


class OllamaClientTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def test_lists_chat_models_only(self):
        self.assertEqual(ollama.chat_models(self.base), ["qwen3:8b"])

    def test_not_running(self):
        self.assertIsNone(ollama.chat_models("http://127.0.0.1:9"))

    def test_pull_reports_progress_and_errors(self):
        seen = []
        ollama.pull(self.base, "m", lambda status, done, total: seen.append((status, done, total)))
        self.assertEqual(seen[0], ("downloading", 5, 10))
        with mock.patch.object(FakeOllama, "pull_lines", [{"error": "file does not exist"}]):
            with self.assertRaisesRegex(ollama.OllamaError, "does not exist"):
                ollama.pull(self.base, "m")
        with mock.patch.object(FakeOllama, "pull_lines", [{"status": "downloading"}]):   # cut off half way
            with self.assertRaises(ollama.OllamaError):
                ollama.pull(self.base, "m")

    def test_check_tells_whether_tools_work(self):
        self.assertTrue(ollama.check(self.base, "m"))
        with mock.patch.object(FakeOllama, "chat", {"message": {"content": "hi"}}):
            self.assertFalse(ollama.check(self.base, "m"))


class LocalSetupTests(unittest.TestCase):
    def setUp(self):
        for patch in (mock.patch.object(config, "config_dir", return_value=tmpdir()),
                      mock.patch.object(localsetup, "total_memory_gb", return_value=16.0),
                      mock.patch.object(ollama, "check", return_value=True)):
            patch.start()
            self.addCleanup(patch.stop)
        self.pull = self.patch(ollama, "pull")
        self.start = self.patch(localsetup, "start_server", return_value=True)
        self.install = self.patch(localsetup, "install_ollama", return_value=True)

    def patch(self, target, name, **kw):
        p = mock.patch.object(target, name, **kw)
        self.addCleanup(p.stop)
        return p.start()

    def test_recommendation_grows_with_memory(self):
        sizes = [localsetup.recommend(gb).size_gb for gb in (4, 8, 16, 32, 64)]
        self.assertEqual(sizes, sorted(sizes))
        for gb in (4, 8, 16, 32, 64):
            self.assertLess(localsetup.recommend(gb).size_gb, gb * 0.6)
        self.assertEqual(localsetup.recommend(None), localsetup.MODELS[0])

    def test_nothing_is_installed_without_a_yes(self):
        self.patch(ollama, "is_running", return_value=False)
        self.patch(localsetup, "find_ollama", return_value=None)
        self.patch(localsetup, "install_command", return_value=["x"])
        ui = UI(confirms=[False])
        self.assertEqual(localsetup.run(ui), 1)
        self.install.assert_not_called()
        self.pull.assert_not_called()

    def test_nothing_is_downloaded_without_a_yes(self):
        self.patch(ollama, "chat_models", return_value=[])
        self.patch(ollama, "is_running", return_value=True)
        ui = UI(picks=["qwen3:8b"], confirms=[False])
        self.assertEqual(localsetup.run(ui), 1)
        self.pull.assert_not_called()
        self.assertEqual(config.load_settings(), {})

    def test_full_setup(self):
        self.patch(ollama, "chat_models", return_value=None)
        self.patch(localsetup, "find_ollama", side_effect=[None, "/usr/bin/ollama"])
        self.patch(localsetup, "install_command", return_value=["x"])
        ui = UI(picks=["qwen3:8b"], confirms=[True, True])
        with mock.patch.object(ollama, "is_running", side_effect=[False, False]):
            self.assertEqual(localsetup.run(ui), 0)
        self.install.assert_called_once()
        self.start.assert_called_once()
        self.pull.assert_called_once()
        self.assertEqual(config.load_settings(), {"ollama_model": "qwen3:8b"})

    def test_a_downloaded_model_is_not_downloaded_again(self):
        self.patch(ollama, "chat_models", return_value=["mine:1b"])
        self.patch(ollama, "is_running", return_value=True)
        self.assertEqual(localsetup.run(UI(), "mine:1b"), 0)
        self.pull.assert_not_called()

    def test_failed_download(self):
        self.patch(ollama, "chat_models", return_value=[])
        self.patch(ollama, "is_running", return_value=True)
        self.pull.side_effect = ollama.OllamaError("no space")
        self.assertEqual(localsetup.run(UI(confirms=[True]), "x:1b"), 1)
        self.assertEqual(config.load_settings(), {})

    def test_needs_a_terminal(self):
        ui = UI()
        ui.interactive = False
        self.assertEqual(localsetup.run(ui), 1)

    def test_install_command_per_system(self):
        def which(*found):
            return mock.patch.object(localsetup.shutil, "which", side_effect=lambda n: n if n in found else None)
        with which("winget"):
            self.assertIn("Ollama.Ollama", localsetup.install_command("Windows"))
        with which("brew"):
            self.assertEqual(localsetup.install_command("Darwin"), ["brew", "install", "ollama"])
        with which():
            self.assertIsNone(localsetup.install_command("Windows"))
            self.assertIsNone(localsetup.install_command("Darwin"))


if __name__ == "__main__":
    unittest.main()
