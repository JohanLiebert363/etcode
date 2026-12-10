"""Tests for the Phase 2.3 planner. The model is replaced by a fake; nothing calls a provider."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from etcode import ai, planner  # noqa: E402
from etcode.planner import PlanError, make_plan, parse_plan  # noqa: E402

KNOWN = {"app.py", "pkg/core.py"}


def valid_reply(**overrides):
    data = {
        "summary": "Add a retry to the core job.",
        "steps": ["Wrap run_job in a retry", "Add a test"],
        "files": [{"path": "pkg/core.py", "reason": "contains run_job"}],
        "changes": [{"path": "pkg/core.py", "action": "modify", "description": "add retry"}],
        "risks": ["retries could hide real failures"],
        "questions": ["How many retries?"],
    }
    data.update(overrides)
    return json.dumps(data)


class ParseTests(unittest.TestCase):
    def test_valid_reply_becomes_a_plan(self):
        plan = parse_plan(valid_reply(), "add retry", KNOWN)
        self.assertIsNone(plan.parse_error)
        self.assertEqual(plan.summary, "Add a retry to the core job.")
        self.assertEqual(plan.steps[0], "Wrap run_job in a retry")
        self.assertEqual(plan.changes[0]["action"], "modify")
        self.assertEqual(plan.unknown_paths, [])

    def test_markdown_fences_are_removed(self):
        text = "```json\n" + valid_reply() + "\n```"
        self.assertIsNone(parse_plan(text, "x", KNOWN).parse_error)

    def test_non_json_reply_is_kept_raw_and_rendered_honestly(self):
        plan = parse_plan("Sure! I would change core.py.", "x", KNOWN)
        self.assertIsNotNone(plan.parse_error)
        self.assertIn("I would change core.py", plan.render())
        self.assertIn("not a valid plan", plan.render())

    def test_json_that_is_not_an_object_is_rejected(self):
        plan = parse_plan("[1, 2, 3]", "x", KNOWN)
        self.assertEqual(plan.parse_error, "reply is not a JSON object")

    def test_empty_reply_is_rejected_not_crashing(self):
        self.assertIsNotNone(parse_plan("", "x", KNOWN).parse_error)

    def test_wrong_types_are_ignored_not_crashing(self):
        reply = json.dumps({"summary": 5, "steps": "one step", "files": "x", "changes": None,
                            "risks": [None, "keep"], "questions": {}})
        plan = parse_plan(reply, "x", KNOWN)
        self.assertEqual(plan.summary, "5")
        self.assertEqual(plan.steps, [])
        self.assertEqual(plan.risks, ["keep"])
        self.assertEqual(plan.questions, [])


class PathValidationTests(unittest.TestCase):
    def test_invented_paths_are_dropped_and_listed(self):
        reply = valid_reply(
            files=[{"path": "made/up.py", "reason": "x"}, {"path": "app.py", "reason": "entry"}],
            changes=[{"path": "ghost.py", "action": "modify", "description": "x"}])
        plan = parse_plan(reply, "x", KNOWN)
        self.assertEqual([f["path"] for f in plan.files], ["app.py"])
        self.assertEqual(plan.changes, [])
        self.assertEqual(set(plan.unknown_paths), {"made/up.py", "ghost.py"})
        self.assertIn("Ignored paths", plan.render())

    def test_create_may_name_a_new_file(self):
        reply = valid_reply(changes=[{"path": "pkg/new_module.py", "action": "create", "description": "x"}])
        plan = parse_plan(reply, "x", KNOWN)
        self.assertEqual(plan.changes[0]["path"], "pkg/new_module.py")
        self.assertEqual(plan.unknown_paths, [])

    def test_unknown_action_becomes_review(self):
        reply = valid_reply(changes=[{"path": "app.py", "action": "rm -rf", "description": "x"}])
        self.assertEqual(parse_plan(reply, "x", KNOWN).changes[0]["action"], "review")

    def test_path_traversal_is_never_accepted_as_a_known_path(self):
        reply = valid_reply(changes=[{"path": "../../etc/passwd", "action": "modify", "description": "x"}])
        plan = parse_plan(reply, "x", KNOWN)
        self.assertEqual(plan.changes, [])
        self.assertIn("../../etc/passwd", plan.unknown_paths)


class MakePlanTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "proj"
        (self.root / "pkg").mkdir(parents=True)
        (self.root / "pkg" / "core.py").write_text("def run_job(task):\n    return task\n", encoding="utf-8")
        (self.root / "app.py").write_text("from pkg.core import run_job\n", encoding="utf-8")
        (self.root / ".env").write_text("SECRET_KEY=hunter2\n", encoding="utf-8")

    def _fake_chat(self, reply_text, sent):
        def fake(provider, messages, **kwargs):
            sent.append((provider, messages, kwargs))
            return ai.Reply(content=reply_text)
        return fake

    def test_one_model_call_with_no_tools(self):
        sent = []
        with mock.patch.object(ai, "chat", side_effect=self._fake_chat(valid_reply(), sent)):
            make_plan("openai", str(self.root), "add retry to run_job")
        self.assertEqual(len(sent), 1)
        provider, messages, kwargs = sent[0]
        self.assertEqual(provider, "openai")
        self.assertNotIn("tools", kwargs)

    def test_context_sent_includes_relevant_code_and_never_secrets(self):
        sent = []
        with mock.patch.object(ai, "chat", side_effect=self._fake_chat(valid_reply(), sent)):
            make_plan("ollama", str(self.root), "add retry to run_job")
        text = "\n".join(m["content"] for m in sent[0][1])
        self.assertIn("def run_job", text)
        self.assertIn("pkg/core.py", text)
        self.assertNotIn("hunter2", text)
        self.assertNotIn("SECRET_KEY", text)

    def test_planning_writes_nothing_to_the_project(self):
        before = sorted(p.relative_to(self.root) for p in self.root.rglob("*"))
        contents = (self.root / "pkg" / "core.py").read_text()
        with mock.patch.object(ai, "chat", side_effect=self._fake_chat(valid_reply(), [])):
            make_plan("ollama", str(self.root), "add retry to run_job")
        self.assertEqual(sorted(p.relative_to(self.root) for p in self.root.rglob("*")), before)
        self.assertEqual((self.root / "pkg" / "core.py").read_text(), contents)

    def test_empty_request_is_refused_without_calling_the_model(self):
        with mock.patch.object(ai, "chat") as chat:
            with self.assertRaises(PlanError):
                make_plan("ollama", str(self.root), "   ")
        chat.assert_not_called()

    def test_missing_folder_is_a_plan_error(self):
        with mock.patch.object(ai, "chat") as chat:
            with self.assertRaises(PlanError):
                make_plan("ollama", str(self.root / "nope"), "do something")
        chat.assert_not_called()

    def test_model_failure_propagates_to_the_caller(self):
        with mock.patch.object(ai, "chat", side_effect=RuntimeError("provider down")):
            with self.assertRaises(RuntimeError):
                make_plan("ollama", str(self.root), "add retry to run_job")

    def test_project_with_no_matching_code_still_plans(self):
        sent = []
        with mock.patch.object(ai, "chat", side_effect=self._fake_chat(valid_reply(), sent)):
            plan = make_plan("ollama", str(self.root), "zzz unrelated thing")
        self.assertIn("no matching code found", sent[0][1][1]["content"])
        self.assertIsNone(plan.parse_error)


if __name__ == "__main__":
    unittest.main()
