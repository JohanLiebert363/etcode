"""Tests for the Phase 2.5 proposal flow. The model is replaced by a fake."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from etcode import ai, editor  # noqa: E402
from etcode.changes import ApplyError  # noqa: E402
from etcode.editor import apply_proposal, propose  # noqa: E402
from etcode.planner import Plan  # noqa: E402


def plan_with(*changes, files=None):
    return Plan(request="r", summary="s", changes=list(changes), files=files or [])


class EditorTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "proj"
        self.root.mkdir()
        (self.root / "app.py").write_text("x = 1\n", encoding="utf-8")
        (self.root / "notes.txt").write_text("hello\n", encoding="utf-8")

    def reply(self, text):
        return mock.patch.object(ai, "chat", return_value=ai.Reply(content=text))

    def read(self, rel):
        return (self.root / rel).read_text(encoding="utf-8")


class ProposeTests(EditorTestCase):
    def test_modify_produces_a_validated_diff_and_writes_nothing(self):
        with self.reply("x = 2\n"):
            proposal = propose("ollama", self.root, "bump x",
                               plan_with({"path": "app.py", "action": "modify", "description": "x to 2"}))
        self.assertEqual(len(proposal.changes), 1)
        self.assertEqual(proposal.report.diffs[0].added, 1)
        self.assertEqual(self.read("app.py"), "x = 1\n")
        self.assertIn("Nothing has been written", proposal.render())

    def test_create_proposes_a_new_file(self):
        with self.reply("y = 3\n"):
            proposal = propose("ollama", self.root, "add y",
                               plan_with({"path": "new.py", "action": "create", "description": "define y"}))
        self.assertEqual(proposal.changes[0].action, "create")
        self.assertFalse((self.root / "new.py").exists())

    def test_fenced_model_reply_is_unwrapped(self):
        with self.reply("```python\nx = 2\n```"):
            proposal = propose("ollama", self.root, "r",
                               plan_with({"path": "app.py", "action": "modify", "description": "d"}))
        self.assertEqual(proposal.changes[0].new_content, "x = 2\n")

    def test_model_declining_is_reported_not_applied(self):
        with self.reply("CANNOT_EDIT"):
            proposal = propose("ollama", self.root, "r",
                               plan_with({"path": "app.py", "action": "modify", "description": "d"}))
        self.assertEqual(proposal.changes, [])
        self.assertIn("declined", proposal.skipped[0][1])
        self.assertIn("Nothing to apply", proposal.render())

    def test_model_output_with_a_python_syntax_error_is_refused(self):
        with self.reply("def broken(:\n"):
            proposal = propose("ollama", self.root, "r",
                               plan_with({"path": "app.py", "action": "modify", "description": "d"}))
        self.assertEqual(proposal.changes, [])
        self.assertIn("syntax error", proposal.report.problems[0][1])

    def test_no_op_edit_is_skipped(self):
        with self.reply("x = 1\n"):
            proposal = propose("ollama", self.root, "r",
                               plan_with({"path": "app.py", "action": "modify", "description": "d"}))
        self.assertIn("no change needed", proposal.skipped[0][1])

    def test_review_actions_are_never_auto_edited(self):
        with self.reply("should not be used") as chat:
            proposal = propose("ollama", self.root, "r",
                               plan_with({"path": "app.py", "action": "review", "description": "d"}))
        chat.assert_not_called()
        self.assertIn("not edited automatically", proposal.skipped[0][1])

    def test_invented_modify_target_is_refused_without_calling_the_model(self):
        with self.reply("x") as chat:
            proposal = propose("ollama", self.root, "r",
                               plan_with({"path": "ghost.py", "action": "modify", "description": "d"}))
        chat.assert_not_called()
        self.assertIn("does not exist", proposal.report.problems[0][1])

    def test_sensitive_file_cannot_be_edited_even_if_the_model_asks(self):
        (self.root / ".env").write_text("K=1\n", encoding="utf-8")
        with self.reply("K=2\n"):
            proposal = propose("ollama", self.root, "r",
                               plan_with({"path": ".env", "action": "modify", "description": "d"}))
        self.assertEqual(proposal.changes, [])
        self.assertIn("sensitive", proposal.report.problems[0][1])

    def test_oversized_source_is_skipped_not_sent(self):
        big = "x = 1\n" * (editor.MAX_EDIT_SOURCE_BYTES // 6 + 10)
        (self.root / "big.py").write_text(big, encoding="utf-8")
        with self.reply("x") as chat:
            proposal = propose("ollama", self.root, "r",
                               plan_with({"path": "big.py", "action": "modify", "description": "d"}))
        chat.assert_not_called()
        self.assertIn("edit by hand", proposal.skipped[0][1])

    def test_model_failure_propagates(self):
        with mock.patch.object(ai, "chat", side_effect=RuntimeError("provider down")):
            with self.assertRaises(RuntimeError):
                propose("ollama", self.root, "r",
                        plan_with({"path": "app.py", "action": "modify", "description": "d"}))

    def test_current_file_content_is_what_the_model_sees(self):
        with self.reply("x = 2\n") as chat:
            propose("ollama", self.root, "r",
                    plan_with({"path": "app.py", "action": "modify", "description": "d"}))
        prompt = chat.call_args[0][1][1]["content"]
        self.assertIn("x = 1", prompt)


class ApplyProposalTests(EditorTestCase):
    def test_apply_writes_the_proposed_content(self):
        with self.reply("x = 2\n"):
            proposal = propose("ollama", self.root, "r",
                               plan_with({"path": "app.py", "action": "modify", "description": "d"}))
        apply_proposal(self.root, proposal)
        self.assertEqual(self.read("app.py"), "x = 2\n")

    def test_file_changed_after_proposal_is_refused_not_overwritten(self):
        with self.reply("x = 2\n"):
            proposal = propose("ollama", self.root, "r",
                               plan_with({"path": "app.py", "action": "modify", "description": "d"}))
        (self.root / "app.py").write_text("x = 'user edit'\n", encoding="utf-8")
        with self.assertRaises(ApplyError):
            apply_proposal(self.root, proposal)
        self.assertIn("user edit", self.read("app.py"))

    def test_empty_proposal_cannot_be_applied(self):
        with self.reply("CANNOT_EDIT"):
            proposal = propose("ollama", self.root, "r",
                               plan_with({"path": "app.py", "action": "modify", "description": "d"}))
        with self.assertRaises(ApplyError):
            apply_proposal(self.root, proposal)
        self.assertEqual(self.read("app.py"), "x = 1\n")


if __name__ == "__main__":
    unittest.main()
