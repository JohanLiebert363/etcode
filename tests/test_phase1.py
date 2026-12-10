"""Phase 1: RAG privacy (cloud providers never get local context) and backend reliability."""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from etcode import agent as agent_module  # noqa: E402
from etcode import ai, config, rag, tools  # noqa: E402

from test_v04 import FakeUI, tmpdir  # noqa: E402

MARKER = "SECRET_LOCAL_SNIPPET_7f3a"
CLOUD = ("openai", "gemini", "claude")


class RateLimitError(Exception):
    pass


def connection_error(text):
    import litellm
    return litellm.APIConnectionError(message=text, llm_provider="test", model="test")


def match():
    return [{"code": f"def f(): return '{MARKER}'", "source": "private/app.py", "repository": "private",
             "title": "f", "functions": "f", "classes": "", "start_line": 1, "end_line": 2, "distance": 0.1}]


def make_agent(provider, ui=None):
    return agent_module.Agent(provider, tools.Workspace(tmpdir()), ui or FakeUI())


def sent_text(messages) -> str:
    return "\n".join(str(m.get("content") or "") for m in messages)


class GateTests(unittest.TestCase):
    def test_only_ollama_may_receive_context(self):
        self.assertTrue(rag.provider_may_receive_context("ollama"))
        for provider in (*CLOUD, "anthropic", "", "OLLAMA", "unknown"):
            self.assertFalse(rag.provider_may_receive_context(provider), provider)

    def test_context_for(self):
        self.assertEqual(rag.context_for("ollama", "ctx"), "ctx")
        self.assertEqual(rag.context_for("ollama", ""), "")
        for provider in CLOUD:
            self.assertEqual(rag.context_for(provider, "ctx"), "")

    def test_format_context_uses_real_newlines(self):
        text = rag.format_context(match())
        self.assertIn("\n", text)
        self.assertNotIn("\\n", text)   # no literal backslash-n sequences
        self.assertEqual(rag.format_context([]), "")


class AgentPrivacyTests(unittest.TestCase):
    def run_turn(self, provider):
        agent = make_agent(provider)
        sent = []

        def fake_chat(p, messages, **kw):
            sent.append((p, sent_text(messages), messages))
            return ai.Reply("done")

        with mock.patch.object(rag, "search_code", return_value=match()) as search, \
                mock.patch.object(ai, "chat", side_effect=fake_chat):
            agent.run_turn("explain f")
        return agent, sent, search

    def test_cloud_providers_never_receive_or_search_local_context(self):
        for provider in CLOUD:
            agent, sent, search = self.run_turn(provider)
            self.assertTrue(sent, provider)
            for _, text, _ in sent:
                self.assertNotIn(MARKER, text, provider)
            search.assert_not_called()
            self.assertEqual(agent._rag_context, "")

    def test_ollama_receives_context_with_real_newlines(self):
        agent, sent, _ = self.run_turn("ollama")
        system = sent[0][2][0]["content"]
        self.assertIn(MARKER, system)
        self.assertIn("\n\nLOCAL CODE REFERENCES", system)
        self.assertNotIn("\\n\\n", system)

    def test_context_is_not_stored_in_the_conversation_history(self):
        agent, _, _ = self.run_turn("ollama")
        self.assertNotIn(MARKER, sent_text(agent.messages))

    def test_rate_limit_fallback_from_ollama_to_cloud_drops_context(self):
        agent = make_agent("ollama")
        calls = []

        def fake_chat(provider, messages, **kw):
            calls.append((provider, sent_text(messages)))
            if provider == "ollama":
                raise RateLimitError("429 slow down")
            return ai.Reply("ok")

        with mock.patch.object(rag, "search_code", return_value=match()), \
                mock.patch.object(ai, "chat", side_effect=fake_chat), \
                mock.patch.object(config, "AUTO_FALLBACK", True), \
                mock.patch.object(config, "configured_providers", return_value=["ollama", "openai"]):
            agent.run_turn("explain f")

        self.assertEqual([c[0] for c in calls], ["ollama", "openai"])
        self.assertIn(MARKER, calls[0][1])
        self.assertNotIn(MARKER, calls[1][1])

    def test_switching_provider_between_turns_applies_the_gate_again(self):
        agent = make_agent("ollama")
        sent = []
        with mock.patch.object(rag, "search_code", return_value=match()), \
                mock.patch.object(ai, "chat", side_effect=lambda p, m, **kw: (sent.append(sent_text(m)), ai.Reply("ok"))[1]):
            agent.run_turn("first")
            agent.provider = "claude"
            agent.run_turn("second")
        self.assertIn(MARKER, sent[0])
        self.assertNotIn(MARKER, sent[1])


class RagReliabilityTests(unittest.TestCase):
    def test_failing_rag_does_not_break_the_turn_and_warns_once(self):
        ui = FakeUI()
        agent = make_agent("ollama", ui)
        with mock.patch.object(rag, "search_code", side_effect=rag.RAGUnavailable("no db")), \
                mock.patch.object(ai, "chat", return_value=ai.Reply("fine")) as chat:
            agent.run_turn("one")
            agent.run_turn("two")
        self.assertEqual(chat.call_count, 2)
        warnings = [w for w in ui.warnings if "RAG" in w]
        self.assertEqual(len(warnings), 1)
        self.assertIn("no db", warnings[0])

    def test_missing_chromadb_is_a_clear_error(self):
        with mock.patch.object(rag, "_collection", None), mock.patch.dict(sys.modules, {"chromadb": None}):
            with self.assertRaises(rag.RAGUnavailable) as caught:
                rag.get_collection()
        self.assertIn("chromadb", str(caught.exception))

    def test_missing_database_is_a_clear_error(self):
        fake_chroma = NS(PersistentClient=mock.MagicMock())
        with mock.patch.object(rag, "_collection", None), \
                mock.patch.dict(sys.modules, {"chromadb": fake_chroma}), \
                mock.patch.object(rag, "RAG_DB_PATH", tmpdir() / "nope"):
            with self.assertRaises(rag.RAGUnavailable) as caught:
                rag.get_collection()
        self.assertIn("not found", str(caught.exception))

    def test_empty_query_searches_nothing(self):
        self.assertEqual(rag.search_code("   "), [])

    def test_ollama_down_during_embedding_is_reported_as_unavailable(self):
        try:
            import requests
        except ImportError:
            self.skipTest("requests not installed")
        with mock.patch.object(requests, "post", side_effect=requests.ConnectionError("refused")):
            with self.assertRaises(rag.RAGUnavailable):
                rag.embed_query("hello")


class OllamaFailFastTests(unittest.TestCase):
    def test_ollama_not_running_fails_immediately_with_a_clear_message(self):
        import litellm
        with mock.patch.object(litellm, "completion", side_effect=connection_error("Connection refused")) as completion, \
                mock.patch.object(ai.time, "sleep") as sleep:
            with self.assertRaises(ai.OllamaUnavailableError) as caught:
                ai.chat("ollama", [{"role": "user", "content": "hi"}])
        self.assertEqual(completion.call_count, 1)
        sleep.assert_not_called()
        self.assertIn("ollama serve", str(caught.exception))

    def test_cloud_connection_errors_are_still_retried(self):
        import litellm
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}), \
                mock.patch.object(litellm, "completion", side_effect=connection_error("boom")) as completion, \
                mock.patch.object(ai.time, "sleep"):
            with self.assertRaises(Exception) as caught:
                ai.chat("gemini", [{"role": "user", "content": "hi"}])
        self.assertNotIsInstance(caught.exception, ai.OllamaUnavailableError)
        self.assertEqual(completion.call_count, ai.MAX_ATTEMPTS)


if __name__ == "__main__":
    unittest.main()
