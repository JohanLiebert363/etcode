"""Tests for RAG privacy, RAG formatting, optional RAG dependencies and Ollama detection.

Nothing here needs an API key, the internet, a real Ollama or ChromaDB. The only network use is
a throw-away HTTP server on 127.0.0.1 that pretends to be Ollama.
Run with:  python -m unittest discover -s tests -v"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from etcode import agent as agent_module  # noqa: E402
from etcode import ai, cli, config, ollama, rag, tools  # noqa: E402

CLOUD = ("openai", "gemini", "claude")
SECRET = "def my_private_function(): return 'RAG-SECRET-SNIPPET-12345'"
MATCH = {"code": SECRET, "source": "private/app.py", "repository": "my-repo", "title": "t",
         "functions": "", "classes": "", "start_line": 1, "end_line": 2, "distance": 0.1}

_DIRS = []


def tmpdir() -> Path:
    d = tempfile.TemporaryDirectory()
    _DIRS.append(d)
    return Path(d.name)


def tearDownModule():
    for d in _DIRS:
        try:
            d.cleanup()
        except OSError:
            pass


class UI:
    """Collects what the agent shows. Has just the methods the agent needs."""
    def __init__(self):
        self.warnings, self.notes, self.answers = [], [], []

    def status(self, text): return mock.MagicMock()
    def info(self, t): pass
    def warn(self, t): self.warnings.append(t)
    def show_note(self, t): self.notes.append(t)
    def show_answer(self, t): self.answers.append(t)
    def show_received(self, t): pass
    def show_attachments(self, attached, notes): pass
    def show_usage(self, t): pass
    def error(self, error, message=None): self.warnings.append(message or str(error))


def make_agent(provider, ui=None):
    return agent_module.Agent(provider, tools.Workspace(tmpdir()), ui or UI())


def ok_reply(text="done"):
    return NS(content=text, tool_calls=None, usage={"prompt": 1, "completion": 1, "estimated": False, "cost": None})


class RateLimitError(Exception):
    pass


# ---------------------------------------------------------------------------------------------
# RAG privacy
# ---------------------------------------------------------------------------------------------

class RagPrivacyTests(unittest.TestCase):
    def run_turn(self, provider, text="how does it work?"):
        """Run one agent turn and return (agent, ui, search_mock, messages sent to ai.chat)."""
        sent = []

        def fake_chat(prov, messages, **kw):
            sent.append((prov, json.dumps(messages)))
            return ok_reply()

        ui = UI()
        agent = make_agent(provider, ui)
        with mock.patch.object(rag, "search_code", return_value=[MATCH]) as search, \
                mock.patch.object(ai, "chat", side_effect=fake_chat):
            agent.run_turn(text)
        return agent, ui, search, sent

    def test_ollama_receives_rag_context(self):
        agent, ui, search, sent = self.run_turn("ollama")
        search.assert_called_once()
        self.assertEqual(len(sent), 1)
        self.assertIn("RAG-SECRET-SNIPPET-12345", sent[0][1])
        self.assertIn(rag.CONTEXT_MARKER, sent[0][1])
        self.assertTrue(any("RAG: retrieved 1" in n for n in ui.notes))

    def test_cloud_providers_do_not_receive_rag_context(self):
        for provider in CLOUD:
            with self.subTest(provider=provider):
                agent, ui, search, sent = self.run_turn(provider)
                search.assert_not_called()   # nothing is even looked up
                self.assertEqual(len(sent), 1)
                self.assertNotIn("RAG-SECRET-SNIPPET-12345", sent[0][1])
                self.assertNotIn(rag.CONTEXT_MARKER, sent[0][1])
                self.assertEqual(ui.notes, [])

    def test_cloud_request_payload_is_clean_all_the_way_to_litellm(self):
        """End to end through the real ai.chat: what litellm would put on the wire."""
        import litellm
        for provider in CLOUD:
            with self.subTest(provider=provider):
                seen = []

                def fake_completion(**kw):
                    seen.append(json.dumps(kw["messages"]))
                    return NS(choices=[NS(message=NS(content="ok", tool_calls=None))], usage=None)

                agent = make_agent(provider)
                with mock.patch.object(rag, "search_code", return_value=[MATCH]), \
                        mock.patch.object(config, "get_key", return_value="not-a-real-key"), \
                        mock.patch.object(litellm, "completion", side_effect=fake_completion):
                    agent.run_turn("explain this")
                self.assertEqual(len(seen), 1)
                self.assertNotIn("RAG-SECRET-SNIPPET-12345", seen[0])
                self.assertNotIn(rag.CONTEXT_MARKER, seen[0])

    def test_fallback_from_ollama_to_cloud_drops_the_context(self):
        """The provider can change in the middle of a turn. The context must not follow."""
        calls = []

        def fake_chat(prov, messages, **kw):
            calls.append((prov, json.dumps(messages)))
            if prov == "ollama":
                raise RateLimitError("429 rate limit")
            return ok_reply()

        agent = make_agent("ollama")
        with mock.patch.object(rag, "search_code", return_value=[MATCH]), \
                mock.patch.object(ai, "chat", side_effect=fake_chat), \
                mock.patch.object(config, "configured_providers", return_value=["claude"]), \
                mock.patch.object(config, "AUTO_FALLBACK", True):
            agent.run_turn("hi")
        self.assertEqual([c[0] for c in calls], ["ollama", "claude"])
        self.assertIn("RAG-SECRET-SNIPPET-12345", calls[0][1])
        self.assertNotIn("RAG-SECRET-SNIPPET-12345", calls[1][1])
        self.assertNotIn(rag.CONTEXT_MARKER, calls[1][1])

    def test_switching_provider_between_turns_follows_the_new_provider(self):
        sent = []
        agent = make_agent("ollama")
        with mock.patch.object(rag, "search_code", return_value=[MATCH]), \
                mock.patch.object(ai, "chat", side_effect=lambda p, m, **kw: (sent.append((p, json.dumps(m))), ok_reply())[1]):
            agent.run_turn("one")
            agent.provider = "openai"
            agent.run_turn("two")
            agent.provider = "ollama"
            agent.run_turn("three")
        self.assertEqual([p for p, _ in sent], ["ollama", "openai", "ollama"])
        self.assertIn(rag.CONTEXT_MARKER, sent[0][1])
        self.assertNotIn(rag.CONTEXT_MARKER, sent[1][1])
        self.assertIn(rag.CONTEXT_MARKER, sent[2][1])

    def test_context_is_never_stored_in_the_conversation_history(self):
        agent, ui, search, sent = self.run_turn("ollama")
        self.assertNotIn("RAG-SECRET-SNIPPET-12345", json.dumps(agent.messages))

    def test_ai_chat_refuses_context_for_cloud_providers_even_if_the_agent_slips(self):
        import litellm
        leaking = [{"role": "system", "content": f"base\n\nLOCAL CODE REFERENCES {rag.CONTEXT_MARKER}\n{SECRET}"},
                   {"role": "user", "content": "hi"}]
        for provider in CLOUD:
            with self.subTest(provider=provider), \
                    mock.patch.object(config, "get_key", return_value="k"), \
                    mock.patch.object(litellm, "completion") as completion:
                with self.assertRaises(ai.PrivacyError):
                    ai.chat(provider, leaking)
                completion.assert_not_called()   # nothing left the process

    def test_guard_ignores_marker_text_in_files_the_ai_read(self):
        """Reading Etcode's own source (which contains the marker) must keep working on cloud."""
        import litellm
        messages = [{"role": "system", "content": "base"},
                    {"role": "tool", "name": "read_file", "content": f'CONTEXT_MARKER = "{rag.CONTEXT_MARKER}"'}]
        with mock.patch.object(config, "get_key", return_value="k"), \
                mock.patch.object(litellm, "completion",
                                  return_value=NS(choices=[NS(message=NS(content="ok", tool_calls=None))], usage=None)):
            self.assertEqual(ai.chat("claude", messages).content, "ok")

    def test_ollama_on_another_machine_is_not_local(self):
        for url, expected in (("http://localhost:11434", True), ("http://127.0.0.1:11434", True),
                              ("http://[::1]:11434", True), ("http://192.168.1.20:11434", False),
                              ("http://my-server.example:11434", False), ("not a url", False)):
            with self.subTest(url=url), mock.patch.object(config, "OLLAMA_API_BASE", url):
                self.assertEqual(config.can_receive_local_context("ollama"), expected)
        for provider in CLOUD:
            self.assertFalse(config.can_receive_local_context(provider))

    def test_remote_ollama_gets_no_context_and_the_user_is_told(self):
        ui = UI()
        agent = make_agent("ollama", ui)
        sent = []
        with mock.patch.object(config, "OLLAMA_API_BASE", "http://192.168.1.20:11434"), \
                mock.patch.object(rag, "is_configured", return_value=True), \
                mock.patch.object(rag, "search_code", return_value=[MATCH]) as search, \
                mock.patch.object(ai, "chat", side_effect=lambda p, m, **kw: (sent.append(json.dumps(m)), ok_reply())[1]):
            agent.run_turn("hi")
            agent.run_turn("again")
        search.assert_not_called()
        self.assertNotIn(rag.CONTEXT_MARKER, "".join(sent))
        self.assertEqual(sum("does not point at this computer" in w for w in ui.warnings), 1)  # said once


# ---------------------------------------------------------------------------------------------
# RAG formatting
# ---------------------------------------------------------------------------------------------

class RagFormattingTests(unittest.TestCase):
    def system_text(self):
        sent = []
        agent = make_agent("ollama")
        with mock.patch.object(rag, "search_code", return_value=[MATCH]), \
                mock.patch.object(ai, "chat", side_effect=lambda p, m, **kw: (sent.append(m), ok_reply())[1]):
            agent.run_turn("hi")
        return sent[0][0]["content"]

    def test_context_is_joined_with_real_newlines(self):
        text = self.system_text()
        self.assertNotIn("\\n", text)                       # no literal backslash-n anywhere
        self.assertIn("\n\nLOCAL CODE REFERENCES", text)    # a blank line before the block
        self.assertGreater(text.count("\n"), 10)

    def test_context_block_layout(self):
        block = rag.format_context([MATCH])
        lines = block.split("\n")
        self.assertTrue(lines[0].startswith("LOCAL CODE REFERENCES"))
        self.assertIn(rag.CONTEXT_MARKER, lines[0])
        self.assertIn("File: private/app.py", lines)
        self.assertIn("Lines: 1-2", lines)
        self.assertEqual(rag.format_context([]), "")


# ---------------------------------------------------------------------------------------------
# Optional RAG dependencies
# ---------------------------------------------------------------------------------------------

class MissingRagDependencyTests(unittest.TestCase):
    def test_importing_etcode_does_not_need_chromadb(self):
        code = ("import sys; sys.modules['chromadb'] = None; sys.modules['requests'] = None; "
                "import etcode.rag, etcode.agent, etcode.cli; print('imported')")
        root = Path(__file__).resolve().parent.parent
        result = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("imported", result.stdout)

    def test_database_present_but_chromadb_missing_warns_once_and_etcode_still_works(self):
        db = tmpdir()
        ui = UI()
        agent = make_agent("ollama", ui)
        sent = []
        with mock.patch.object(rag, "RAG_DB_PATH", db), mock.patch.object(rag, "_collection", None), \
                mock.patch.dict(sys.modules, {"chromadb": None}), \
                mock.patch.object(ai, "chat", side_effect=lambda p, m, **kw: (sent.append(m), ok_reply("fine"))[1]):
            agent.run_turn("first")
            agent.run_turn("second")
        self.assertEqual(ui.answers, ["fine", "fine"])                  # normal operation
        self.assertEqual(len(sent), 2)
        self.assertNotIn(rag.CONTEXT_MARKER, sent[0][0]["content"])
        hints = [w for w in ui.warnings if "ChromaDB is not installed" in w]
        self.assertEqual(len(hints), 1)                                  # not repeated every turn
        self.assertIn("pipx inject etcode chromadb", hints[0])

    def test_no_database_means_silence(self):
        ui = UI()
        agent = make_agent("ollama", ui)
        with mock.patch.object(rag, "RAG_DB_PATH", tmpdir() / "does-not-exist"), mock.patch.object(rag, "_collection", None), \
                mock.patch.object(ai, "chat", return_value=ok_reply()):
            agent.run_turn("hi")
        self.assertEqual(ui.warnings, [])
        self.assertEqual(ui.notes, [])

    def test_unexpected_rag_failure_does_not_stop_the_turn(self):
        ui = UI()
        agent = make_agent("ollama", ui)
        with mock.patch.object(rag, "search_code", side_effect=ValueError("corrupt index")), \
                mock.patch.object(ai, "chat", return_value=ok_reply("still works")):
            agent.run_turn("hi")
        self.assertEqual(ui.answers, ["still works"])
        self.assertTrue(any("corrupt index" in w for w in ui.warnings))

    def test_embedding_server_down_is_reported_as_rag_problem(self):
        with mock.patch.object(ollama, "request_json", side_effect=ollama.OllamaError("Cannot reach Ollama")):
            with self.assertRaises(rag.RagUnavailable):
                rag.embed_query("hello")


# ---------------------------------------------------------------------------------------------
# Ollama availability
# ---------------------------------------------------------------------------------------------

class FakeOllama:
    """A tiny HTTP server on 127.0.0.1 that answers like Ollama. Use as a context manager."""
    def __init__(self, models=(), delay=0.0, embed=None):
        outer = self
        self.models, self.delay, self.embed, self.requests = list(models), delay, embed, []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass

            def _send(self, payload):
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass          # the client gave up (timeout test); not an error here

            def do_GET(self):
                outer.requests.append(("GET", self.path))
                time.sleep(outer.delay)
                if self.path == "/api/tags":
                    self._send({"models": [{"name": n} for n in outer.models]})
                else:
                    self.send_error(404)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                outer.requests.append(("POST", self.path, body))
                if self.path == "/api/embed":
                    self._send({"embeddings": [outer.embed or [0.1, 0.2]]})
                else:
                    self.send_error(404)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self._patch = mock.patch.object(config, "OLLAMA_API_BASE", self.url)
        self._patch.start()
        ollama.clear_cache()
        return self

    def __exit__(self, *exc):
        self._patch.stop()
        self.server.shutdown()
        self.server.server_close()
        ollama.clear_cache()


def closed_port_url() -> str:
    import socket
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()                      # nothing listens here any more
    return f"http://127.0.0.1:{port}"


class OllamaDetectionTests(unittest.TestCase):
    def setUp(self):
        ollama.clear_cache()

    tearDown = setUp

    def test_running_server_and_installed_model(self):
        with FakeOllama(models=["qwen2.5-coder:7b", "llama3:latest"]):
            status = ollama.check("ollama_chat/qwen2.5-coder:7b")
        self.assertTrue(status.running)
        self.assertTrue(status.model_installed)
        self.assertEqual(status.model, "qwen2.5-coder:7b")
        self.assertEqual(ollama.describe(status), "")

    def test_model_name_without_tag_matches_latest(self):
        with FakeOllama(models=["llama3:latest"]):
            self.assertTrue(ollama.check("ollama_chat/llama3").model_installed)

    def test_missing_model_gives_pull_command_and_lists_installed(self):
        with FakeOllama(models=["llama3:latest"]):
            status = ollama.check("ollama_chat/qwen2.5-coder:7b")
        self.assertTrue(status.running)
        self.assertFalse(status.model_installed)
        message = ollama.describe(status)
        self.assertIn("ollama pull qwen2.5-coder:7b", message)
        self.assertIn("llama3:latest", message)

    def test_no_models_installed(self):
        with FakeOllama(models=[]):
            self.assertIn("No models are installed", ollama.describe(ollama.check("x")))

    def test_offline_server_is_reported_with_a_useful_message(self):
        with mock.patch.object(config, "OLLAMA_API_BASE", closed_port_url()):
            started = time.monotonic()
            status = ollama.check()
            elapsed = time.monotonic() - started
        self.assertFalse(status.running)
        self.assertIsNone(status.model_installed)
        self.assertIn("ollama serve", ollama.describe(status))
        self.assertLess(elapsed, 2.0)

    def test_hanging_server_hits_the_timeout(self):
        with FakeOllama(models=["m"], delay=1.0):
            started = time.monotonic()
            status = ollama.check(timeout=0.3)
            elapsed = time.monotonic() - started
        self.assertFalse(status.running)
        self.assertLess(elapsed, 0.9)

    def test_result_is_cached_briefly(self):
        with FakeOllama(models=["m"]) as server:
            ollama.check()
            ollama.check()
            self.assertEqual(len(server.requests), 1)
            ollama.check(force=True)
            self.assertEqual(len(server.requests), 2)

    def test_requests_ignore_http_proxy_settings(self):
        """Traffic to Ollama stays on this computer even when a proxy is configured."""
        with FakeOllama(models=["m"]), mock.patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:9", "http_proxy": "http://127.0.0.1:9"}):
            self.assertTrue(ollama.check(force=True).running)

    def test_bad_base_url_is_an_error_not_a_crash(self):
        with mock.patch.object(config, "OLLAMA_API_BASE", "file:///etc/passwd"):
            status = ollama.check(force=True)
        self.assertFalse(status.running)
        self.assertIn("http", status.error)

    def test_embedding_goes_to_the_ollama_server(self):
        with FakeOllama(embed=[1.0, 2.0, 3.0]) as server:
            self.assertEqual(rag.embed_query("find this"), [1.0, 2.0, 3.0])
        method, path, body = server.requests[0]
        self.assertEqual((method, path), ("POST", "/api/embed"))
        self.assertEqual(body["input"], "find this")


class OfflineOllamaDoesNotBreakOtherProvidersTests(unittest.TestCase):
    def setUp(self):
        ollama.clear_cache()

    tearDown = setUp

    def keys(self, **given):
        return mock.patch.object(config, "get_key", side_effect=lambda name: given.get(name, ""))

    def test_offline_ollama_is_not_listed_but_cloud_providers_are(self):
        with mock.patch.object(ollama, "request_json", side_effect=ollama.OllamaError("down")), \
                self.keys(openai="k", claude="k"):
            self.assertEqual(config.configured_providers(), ["openai", "claude"])

    def test_running_ollama_is_listed_first(self):
        with mock.patch.object(ollama, "request_json", return_value={"models": []}), self.keys(gemini="k"):
            self.assertEqual(config.configured_providers(), ["ollama", "gemini"])

    def test_nothing_available_returns_empty_list(self):
        with mock.patch.object(ollama, "request_json", side_effect=ollama.OllamaError("down")), self.keys():
            self.assertEqual(config.configured_providers(), [])

    def test_cloud_agent_turn_works_while_ollama_is_offline(self):
        ui = UI()
        agent = make_agent("claude", ui)
        with mock.patch.object(ollama, "request_json", side_effect=ollama.OllamaError("down")), \
                mock.patch.object(ai, "chat", return_value=ok_reply("hello")):
            agent.run_turn("hi")
        self.assertEqual(ui.answers, ["hello"])
        self.assertEqual(ui.warnings, [])

    def test_cli_starts_with_cloud_provider_when_ollama_is_offline(self):
        ui = UI()
        ui.console = mock.MagicMock()
        sent = []
        with mock.patch.object(ollama, "request_json", side_effect=ollama.OllamaError("down")), \
                self.keys(openai="k"), mock.patch.object(cli, "TerminalUI", return_value=ui), \
                mock.patch.object(sys, "stdin", NS(isatty=lambda: False, read=lambda: "hello")), \
                mock.patch.object(ai, "chat", side_effect=lambda p, m, **kw: (sent.append(p), ok_reply())[1]):
            code = cli.main(["-w", str(tmpdir())])
        self.assertEqual(code, 0)
        self.assertEqual(sent, ["openai"])

    def test_cli_explains_why_ollama_cannot_be_chosen(self):
        ui = UI()
        with mock.patch.object(ollama, "request_json", side_effect=ollama.OllamaError("down")), \
                self.keys(openai="k"), mock.patch.object(cli, "TerminalUI", return_value=ui), \
                mock.patch.object(sys, "stdin", NS(isatty=lambda: False, read=lambda: "x")):
            code = cli.main(["-p", "ollama", "-w", str(tmpdir())])
        self.assertEqual(code, 1)
        self.assertTrue(any("ollama serve" in w for w in ui.warnings))
        self.assertFalse(any("No API key for ollama" in w for w in ui.warnings))

    def test_cli_with_no_ai_at_all_mentions_both_options(self):
        ui = UI()
        with mock.patch.object(ollama, "request_json", side_effect=ollama.OllamaError("down")), \
                self.keys(), mock.patch.object(cli, "TerminalUI", return_value=ui):
            code = cli.main(["-w", str(tmpdir())])
        self.assertEqual(code, 1)
        joined = " ".join(ui.warnings)
        self.assertIn("etcode keys", joined)
        self.assertIn("ollama serve", joined)

    def test_cli_warns_when_the_ollama_model_is_missing(self):
        ui = UI()
        with mock.patch.object(ollama, "request_json", return_value={"models": [{"name": "other:1b"}]}):
            cli.warn_if_model_missing(ui, "ollama")
            cli.warn_if_model_missing(ui, "openai")        # other providers: nothing to check
        self.assertEqual(len(ui.warnings), 1)
        self.assertIn("ollama pull", ui.warnings[0])

    def test_error_messages_for_ollama_failures(self):
        class APIConnectionError(Exception):
            pass
        offline = cli.explain_error(APIConnectionError("Connection refused"), "ollama")
        self.assertIn("ollama serve", offline)
        missing = cli.explain_error(Exception("model 'qwen2.5-coder:7b' not found, try pulling it first"), "ollama")
        self.assertIn("ollama pull", missing)
        # The same words from a cloud provider are not blamed on Ollama.
        self.assertNotIn("Ollama", cli.explain_error(Exception("connection error"), "openai"))


if __name__ == "__main__":
    unittest.main()
