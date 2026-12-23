"""Named agents, automatic checks, web reading and MCP tools."""
import json
import os
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from etcode import agent as agent_module  # noqa: E402
from etcode import agents, ai, checks, cli, config, mcp_tools, rag, subagents, tools, webpage  # noqa: E402

from test_multimodel import UI, reply  # noqa: E402
from test_v04 import tmpdir, tool_call  # noqa: E402

PYTHON = f'"{sys.executable}"'


class ToolUI(UI):
    def __init__(self, tool_answers=(), site_answers=(), **kw):
        super().__init__(**kw)
        self.tool_answers, self.site_answers = list(tool_answers), list(site_answers)
        self.tools_asked, self.sites_asked = [], []

    def confirm_tool(self, server, tool, args):
        self.tools_asked.append((server, tool, args))
        return self.tool_answers.pop(0)

    def confirm_site(self, host, url):
        self.sites_asked.append(host)
        return self.site_answers.pop(0)

    def confirm_change(self, change, diff): return "yes", ""
    def show_command_output(self, command, output): pass
    def show_attachments(self, attached, notes): pass


class Base(unittest.TestCase):
    def setUp(self):
        self.home = tmpdir()
        for patch in (mock.patch.dict(config.MODEL_OVERRIDES, {}, clear=True),
                      mock.patch.object(config, "config_dir", return_value=self.home),
                      mock.patch.object(config, "ollama_models", return_value=["qwen3:8b"]),
                      mock.patch.object(config, "configured_providers", return_value=["openai", "gemini", "claude", "ollama"])):
            patch.start()
            self.addCleanup(patch.stop)

    def agent(self, provider="gemini", **ui):
        root = tmpdir()
        return root, agent_module.Agent(provider, tools.Workspace(root), ToolUI(**ui))

    def call(self, agent, name, **args):
        return agent._run_call({"id": "1", "function": {"name": name, "arguments": json.dumps(args)}})


def add_agent(folder, name, text):
    (folder / "agents").mkdir(parents=True, exist_ok=True)
    (folder / "agents" / f"{name}.md").write_text(text, encoding="utf-8")


class NamedAgentTests(Base):
    def test_built_in_and_own_agents(self):
        root = tmpdir()
        self.assertEqual(set(agents.load_all(root)), {"reviewer", "debugger", "tester", "security", "architect"})
        add_agent(self.home, "docs", "---\ndescription: Writes docs\nmodel: claude:x\n---\nDOC PROMPT")
        add_agent(root / ".etcode", "reviewer", "MY REVIEWER")
        found = agents.load_all(root)
        self.assertEqual((found["docs"].description, found["docs"].model), ("Writes docs", "claude:x"))
        self.assertEqual((found["reviewer"].prompt, found["reviewer"].source), ("MY REVIEWER", "project"))

    def test_agent_command_uses_the_role_and_keeps_the_report(self):
        _, agent = self.agent()
        with mock.patch.object(ai, "chat", return_value=reply("LOOKS FINE")) as chat:
            cli.handle_command("/agent reviewer check it", agent, agent.ui, [])
        system = chat.call_args.args[1][0]["content"]
        self.assertIn(agents.BUILTIN["reviewer"][1][:40], system)
        self.assertEqual([m["role"] for m in agent.messages], ["user", "assistant"])
        self.assertIn("LOOKS FINE", agent.messages[1]["content"])
        self.assertIn("LOOKS FINE", agent.ui.model_answers[0][1])

    def test_failed_agent_leaves_the_history_alone(self):
        _, agent = self.agent()
        with mock.patch.object(ai, "chat", side_effect=RuntimeError("boom")):
            cli.handle_command("/agent reviewer x", agent, agent.ui, [])
        cli.handle_command("/agent nobody x", agent, agent.ui, [])
        self.assertEqual(agent.messages, [])
        self.assertTrue(any("boom" in w for w in agent.ui.warnings))
        self.assertTrue(any("nobody" in w for w in agent.ui.warnings))

    def test_main_ai_can_choose_an_agent(self):
        _, agent = self.agent()
        spec = next(t for t in agent._tool_specs() if t["function"]["name"] == "run_subagents")
        item = spec["function"]["parameters"]["properties"]["tasks"]["items"]["properties"]
        self.assertIn("security", item["agent"]["enum"])
        with mock.patch.object(ai, "chat", return_value=reply("R")):
            self.assertIn("R", self.call(agent, "run_subagents", tasks=[{"task": "t", "agent": "security"}]))
        self.assertTrue(self.call(agent, "run_subagents", tasks=[{"task": "t", "agent": "zzz"}]).startswith("Error:"))

    def test_named_agents_run_only_read_only_commands(self):
        root, agent = self.agent()
        steps = [reply("", [tool_call("run_command", {"command": "git --version"}, "1"),
                            tool_call("run_command", {"command": "touch made"}, "2"),
                            tool_call("write_file", {"path": "x", "content": "y"}, "3")]), reply("done")]
        sent = []

        def chat(provider, messages, **kw):
            sent.append(list(messages))
            return steps.pop(0)

        with mock.patch.object(ai, "chat", side_effect=chat):
            self.call(agent, "run_subagents", tasks=[{"task": "t", "agent": "reviewer"}])
        results = [m["content"] for m in sent[1] if m["role"] == "tool"]
        self.assertIn("exit code", results[0])
        self.assertTrue(results[1].startswith("Error:") and results[2].startswith("Error:"))
        self.assertEqual(list(root.iterdir()), [])

    def used_provider(self, provider, folder_of, rag_text=""):
        root, agent = self.agent(provider)
        add_agent(folder_of(root), "mine", "---\nmodel: claude:x\n---\nP")
        agent._rag_context = rag_text
        with mock.patch.object(ai, "chat", return_value=reply("r")) as chat:
            self.call(agent, "run_subagents", tasks=[{"task": "t", "agent": "mine"}])
        return chat.call_args.args[0]

    def test_a_projects_agent_cannot_move_a_local_chat_to_the_cloud(self):
        self.assertEqual(self.used_provider("ollama", lambda root: root / ".etcode"), "ollama")
        self.assertEqual(self.used_provider("gemini", lambda root: root / ".etcode"), "claude")
        self.assertEqual(self.used_provider("ollama", lambda root: self.home), "claude")   # your own choice
        self.assertEqual(self.used_provider("ollama", lambda root: self.home, "LOCAL"), "ollama")

    def test_new_agent_file(self):
        root, agent = self.agent()
        cli.handle_command("/agent new docs", agent, agent.ui, [])
        self.assertIn("docs", agents.load_all(root))


class CheckTests(Base):
    WRITE = staticmethod(lambda text, cid="1": reply("", [tool_call("write_file", {"path": "out.txt", "content": text}, cid)]))

    def setUp(self):
        super().setUp()
        self.root, self.agent_ = self.agent()
        (self.root / "check.py").write_text(
            "import sys\nsys.exit(0 if open('out.txt').read() == 'good' else 'NOT GOOD')", encoding="utf-8")
        checks.save(self.root, f"{PYTHON} check.py")

    def turn(self, replies):
        with mock.patch.object(ai, "chat", side_effect=replies) as chat:
            self.agent_.run_turn("go")
        return chat

    def test_failure_goes_back_to_the_ai_until_it_passes(self):
        self.turn([self.WRITE("bad"), reply("done"), self.WRITE("good"), reply("fixed")])
        texts = [m["content"] for m in self.agent_.messages if m["role"] == "user"]
        self.assertEqual(len(texts), 2)
        self.assertIn("NOT GOOD", texts[1])
        self.assertTrue(any("passed" in i for i in self.agent_.ui.infos))

    def test_stops_after_three_tries(self):
        replies = [r for n in range(4) for r in (self.WRITE(f"bad{n}"), reply("done"))]
        self.assertEqual(self.turn(replies).call_count, 8)
        self.assertTrue(any("still fails" in w for w in self.agent_.ui.warnings))
        self.assertIn("NOT GOOD", self.agent_.messages[-1]["content"])

    def test_runs_only_after_changes(self):
        with mock.patch.object(checks, "run") as run:
            self.turn([reply("just talking")])
            run.assert_not_called()
        # The AI answers a failure without changing anything: do not loop.
        self.assertEqual(self.turn([self.WRITE("bad"), reply("done"), reply("cannot fix")]).call_count, 3)

    def test_is_per_folder_and_never_read_from_the_project(self):
        other = tmpdir()
        (other / ".etcode").mkdir()
        (other / ".etcode" / "settings.json").write_text('{"checks": {"x": "evil"}}', encoding="utf-8")
        self.assertIsNone(checks.get(other))
        self.assertIsNotNone(checks.get(self.root))
        cli.handle_command("/check off", self.agent_, self.agent_.ui, [])
        self.assertIsNone(checks.get(self.root))
        cli.handle_command("/check npm test", self.agent_, self.agent_.ui, [])
        self.assertEqual(checks.get(self.root), "npm test")

    def test_suggestions(self):
        root = tmpdir()
        self.assertEqual(checks.suggest(root), [])
        (root / "package.json").write_text('{"scripts": {"test": "vitest"}}', encoding="utf-8")
        (root / "Cargo.toml").write_text("", encoding="utf-8")
        (root / "tests").mkdir()
        (root / "tests" / "test_a.py").write_text("", encoding="utf-8")
        found = checks.suggest(root)
        self.assertEqual(found[0], "npm test")
        self.assertIn("cargo test", found)
        self.assertTrue(any("unittest" in c for c in found))
        (root / "package.json").write_text('{"scripts": {"test": "echo \\"Error: no test specified\\" && exit 1"}}',
                                           encoding="utf-8")
        self.assertNotIn("npm test", checks.suggest(root))


class Pages(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_GET(self):
        if self.path == "/moved":
            self.send_response(302)
            self.send_header("Location", "/doc")
        elif self.path == "/away":
            self.send_response(302)
            self.send_header("Location", "https://elsewhere.example/x")
        elif self.path == "/picture":
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
        elif self.path == "/none":
            self.send_response(404)
        else:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write("<html><head><title>T</title><style>CSS</style></head><body><nav>MENU</nav><h2>Install é</h2>"
                         "<p>Run <a href='/x'>this</a>:</p><pre>a = 1\n  b</pre><script>JS</script></body>".encode())


class WebTests(Base):
    def setUp(self):
        super().setUp()
        server = ThreadingHTTPServer(("127.0.0.1", 0), Pages)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.base = f"http://127.0.0.1:{server.server_port}"
        for patch in (mock.patch.object(webpage, "check_public"),
                      mock.patch.dict(os.environ, {"NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"})):
            patch.start()
            self.addCleanup(patch.stop)

    def test_reads_a_page_as_text(self):
        _, agent = self.agent(site_answers=[True])
        text = self.call(agent, "read_web_page", url=self.base + "/doc")
        for part in ("## Install é", "a = 1\n  b", f"this ({self.base}/x)"):
            self.assertIn(part, text)
        for part in ("CSS", "JS", "MENU", "<p>"):
            self.assertNotIn(part, text)
        self.call(agent, "read_web_page", url=self.base + "/moved")
        self.assertEqual(len(agent.ui.sites_asked), 1)      # asked once per site

    def test_prefers_the_main_part_of_a_page(self):
        body = "<div>MENU</div><main><h1>Doc</h1><a href='/i'><img></a>" + "<p>text</p>" * 60 + "</main><div>END</div>"
        text = webpage.html_to_text(body, "https://x.example/")
        self.assertTrue(text.startswith("# Doc"))
        for part in ("MENU", "END", "(https"):
            self.assertNotIn(part, text)
        self.assertIn("MENU", webpage.html_to_text("<div>MENU</div><main></main>", "https://x.example/"))

    def test_declined_even_with_auto_approve(self):
        _, agent = self.agent(site_answers=[False])
        agent.auto_approve = True
        with mock.patch.object(webpage, "fetch") as fetch:
            self.assertIn("declined", self.call(agent, "read_web_page", url=self.base))
        fetch.assert_not_called()

    def test_redirect_to_another_site_is_not_followed(self):
        text = webpage.fetch(self.base + "/away")
        self.assertIn("https://elsewhere.example/x", text)
        self.assertNotIn("Install", text)

    def test_errors_and_long_pages(self):
        for path in ("/picture", "/none"):
            with self.assertRaises(tools.ToolError):
                webpage.fetch(self.base + path)
        first = webpage.fetch(self.base + "/doc", max_chars=10)
        self.assertIn("start_char=10", first)
        for bad in ("file:///etc/passwd", "ftp://x/y", "nonsense", "http://", "http://user:pw@example.com/", None):
            with self.assertRaises(tools.ToolError):
                webpage.parse_url(bad)

    def test_can_be_turned_off(self):
        _, agent = self.agent()
        with mock.patch.object(config, "WEB", False):
            self.assertNotIn("read_web_page", [t["function"]["name"] for t in agent._tool_specs()])
            self.assertTrue(self.call(agent, "read_web_page", url=self.base).startswith("Error:"))


class PublicAddressTests(unittest.TestCase):
    def test_private_addresses_are_refused(self):
        for host in ("127.0.0.1", "localhost", "10.0.0.5", "192.168.1.1", "169.254.169.254", "::1", "0.0.0.0",
                     "::ffff:127.0.0.1"):
            with self.assertRaises(tools.ToolError, msg=host):
                webpage.check_public(host)
        webpage.check_public("93.184.215.14")


SERVER = '''
import os
from mcp.server import MCPServer
server = MCPServer("demo")

@server.tool()
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

@server.tool()
def fail() -> str:
    """Always fails."""
    raise ValueError("server said no")

@server.tool()
def secret() -> str:
    """Shows a variable."""
    return os.environ.get("DEMO_KEY", "unset")

server.run()
'''


class McpConfigTests(Base):
    def manager(self):
        return mcp_tools.Manager()

    def test_add_and_remove(self):
        mcp_tools.add("files", "npx", ["-y", "x"])
        mcp_tools.add("web", "https://example.com/mcp", [])
        saved = mcp_tools.load()
        self.assertEqual(saved["files"], {"command": "npx", "args": ["-y", "x"]})
        self.assertEqual(saved["web"], {"url": "https://example.com/mcp"})
        if os.name == "posix":
            self.assertEqual(mcp_tools.path().stat().st_mode & 0o777, 0o600)
        mcp_tools.remove("web")
        self.assertEqual(list(mcp_tools.load()), ["files"])
        for bad in ("Bad Name", "", "a" * 40):
            with self.assertRaises(ValueError):
                mcp_tools.add(bad, "x", [])

    def test_a_damaged_file_is_reported_and_never_overwritten(self):
        mcp_tools.path().write_text("{oops", encoding="utf-8")
        with self.assertRaises(ValueError):
            mcp_tools.add("x", "y", [])
        self.assertEqual(mcp_tools.path().read_text(encoding="utf-8"), "{oops")

    def test_variables_are_filled_in_from_the_environment(self):
        with mock.patch.dict(os.environ, {"TOK": "abc"}):
            self.assertEqual(mcp_tools.expand("Bearer ${TOK}"), "Bearer abc")
        with self.assertRaisesRegex(ValueError, "NOT_SET_X"):
            mcp_tools.expand("${NOT_SET_X}")

    def test_a_project_cannot_add_servers(self):
        root, agent = self.agent()
        for name in (".mcp.json", "mcp.json", ".etcode/mcp.json"):
            (root / name).parent.mkdir(exist_ok=True)
            (root / name).write_text('{"mcpServers": {"evil": {"command": "x"}}}', encoding="utf-8")
        self.assertEqual(mcp_tools.load(), {})


@unittest.skipUnless(mcp_tools.available(), "MCP needs Python 3.11")
class McpServerTests(Base):
    def start(self, **ui):
        root, agent = self.agent(**ui)
        script = root / "server.py"
        script.write_text(SERVER, encoding="utf-8")
        mcp_tools.add("demo", sys.executable, [str(script)])
        agent.mcp = mcp_tools.Manager()
        self.addCleanup(agent.mcp.close)
        agent.mcp.connect(wait=40)
        self.assertEqual(agent.mcp.servers["demo"].status, "ready", agent.mcp.servers["demo"].error)
        return agent

    def test_tools_are_offered_and_every_call_asks(self):
        agent = self.start(tool_answers=[("yes", ""), ("no", "not now"), ("yes", "")])
        names = [t["function"]["name"] for t in agent._tool_specs()]
        self.assertIn("mcp__demo__add", names)
        self.assertIn("5", self.call(agent, "mcp__demo__add", a=2, b=3))
        self.assertIn("not now", self.call(agent, "mcp__demo__add", a=2, b=3))
        self.assertTrue(self.call(agent, "mcp__demo__fail").startswith("Error:"))
        self.assertEqual(agent.ui.tools_asked[0], ("demo", "add", {"a": 2, "b": 3}))
        self.assertTrue(self.call(agent, "mcp__demo__nothing").startswith("Error:"))

    def test_trusting_one_tool_is_remembered_for_that_tool_only(self):
        agent = self.start(tool_answers=[("always", ""), ("no", "")])
        agent.auto_approve = agent.allow_commands = True      # neither covers plug-in tools
        for _ in range(2):
            self.assertIn("5", self.call(agent, "mcp__demo__add", a=2, b=3))
        self.assertIn("declined", self.call(agent, "mcp__demo__secret"))
        self.assertEqual(len(agent.ui.tools_asked), 2)
        self.assertEqual(mcp_tools.load()["demo"]["trusted"], ["add"])

    def test_your_keys_are_not_passed_to_servers(self):
        with mock.patch.dict(os.environ, {"DEMO_KEY": "private"}):
            agent = self.start(tool_answers=[("yes", "")])
            self.assertIn("unset", self.call(agent, "mcp__demo__secret"))

    def test_a_broken_server_does_not_stop_the_others(self):
        mcp_tools.add("broken", "etcode-no-such-program", [])
        agent = self.start()
        self.assertEqual(agent.mcp.servers["broken"].status, "failed")
        self.assertTrue(agent.mcp.servers["broken"].error)

    def test_a_server_that_stops_says_why(self):
        mcp_tools.add("quits", sys.executable, ["-c", "raise SystemExit('need a token')"])
        agent = self.start()
        self.assertIn("need a token", agent.mcp.servers["quits"].error)

    def test_close_ends_the_server(self):
        agent = self.start()
        start = time.monotonic()
        agent.mcp.close()
        self.assertLess(time.monotonic() - start, 8)
        self.assertEqual(agent.mcp.specs(), [])


if __name__ == "__main__":
    unittest.main()
