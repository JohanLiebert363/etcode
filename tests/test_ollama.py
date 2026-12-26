"""Tests for using an Ollama server on another computer, against a fake server."""
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console  # noqa: E402

from etcode import ai, cli, config, ollama  # noqa: E402
from etcode.ui import TerminalUI  # noqa: E402


class FakeOllama(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, body, kind="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(json.dumps({"models": [{"name": "qwen3:latest"}, {"name": "llama3.1:8b"}]}).encode())

    def do_POST(self):
        sent = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append((self.path, sent))
        call = {"index": 0, "id": "c1", "type": "function",
                "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}
        chunks = [{"role": "assistant", "content": "Hi"}, {"tool_calls": [call]}]
        lines = [json.dumps({"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m",
                             "choices": [{"index": 0, "delta": d, "finish_reason": None}]}) for d in chunks]
        self._send("".join(f"data: {line}\n\n" for line in lines + ["[DONE]"]).encode(), "text/event-stream")


class OllamaTests(unittest.TestCase):
    def setUp(self):
        self.server = HTTPServer(("127.0.0.1", 0), FakeOllama)
        self.server.seen = []
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.address = f"127.0.0.1:{self.server.server_port}"
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        env = {k: v for k, v in os.environ.items() if k not in ("ETCODE_OLLAMA_URL", "ETCODE_MODEL_OLLAMA")}
        for patch in (mock.patch.object(config, "KEY_FILE", Path(folder.name) / "api.json"),
                      mock.patch.dict(os.environ, env, clear=True)):
            patch.start()
            self.addCleanup(patch.stop)
        self.ui = TerminalUI(interactive=False)
        self.ui.console = Console(file=io.StringIO(), width=200)

    def test_addresses(self):
        for given, expected in (("192.168.1.20", "http://192.168.1.20:11434"), ("my-pc:9", "http://my-pc:9"),
                                ("http://my-pc:11434/", "http://my-pc:11434"), ("https://x.y", "https://x.y:443")):
            self.assertEqual(ollama.normalize_url(given), expected)
        for bad in ("", "ftp://x", "pc:notaport"):
            with self.assertRaises(ollama.OllamaError):
                ollama.normalize_url(bad)

    def test_setup_then_streamed_chat_with_tool_call(self):
        self.assertEqual(cli.setup_ollama(self.address, "llama3.1:8b", self.ui), 0)
        self.assertIn("ollama", config.configured_providers())
        text = []
        tool = {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}
        reply = ai.chat("ollama", [{"role": "user", "content": "x"}], tools=[tool], on_text=text.append)
        path, sent = self.server.seen[0]
        self.assertEqual((path, sent["model"]), ("/v1/chat/completions", "llama3.1:8b"))
        self.assertTrue(sent["tools"])
        self.assertEqual("".join(text), "Hi")
        self.assertEqual(reply.tool_calls[0].function.name, "read_file")

    def test_setup_rejects_missing_model_and_dead_server(self):
        self.assertEqual(cli.setup_ollama(self.address, "nope", self.ui), 1)
        self.assertEqual(cli.setup_ollama("127.0.0.1:1", None, self.ui), 1)
        self.assertEqual(config.get_key("ollama"), "")

    def test_starting_without_a_server_says_how_to_set_one(self):
        with mock.patch.object(cli, "TerminalUI", return_value=self.ui), \
                mock.patch.dict(os.environ, {"OPENAI_API_KEY": "x"}):
            self.assertEqual(cli.main(["-p", "ollama"]), 1)
        self.assertIn("etcode ollama ADDRESS", self.ui.console.file.getvalue())


if __name__ == "__main__":
    unittest.main()
