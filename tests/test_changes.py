"""Tests for the Phase 2.4 change validation and application."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from etcode import changes  # noqa: E402
from etcode.changes import ApplyError, FileChange, apply, make_change, validate  # noqa: E402


class ChangeTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "proj"
        (self.root / "pkg").mkdir(parents=True)
        (self.root / "app.py").write_text("x = 1\n", encoding="utf-8")
        (self.root / "pkg" / "core.py").write_text("def run():\n    return 1\n", encoding="utf-8")

    def read(self, rel):
        return (self.root / rel).read_text(encoding="utf-8")

    def snapshot(self):
        return {str(p.relative_to(self.root)): p.read_bytes()
                for p in self.root.rglob("*") if p.is_file()}


class ValidationTests(ChangeTestCase):
    def test_valid_modify_has_a_diff_and_no_problems(self):
        change = make_change(self.root, "app.py", "modify", "x = 2\n")
        report = validate(self.root, [change])
        self.assertTrue(report.ok, report.problems)
        self.assertEqual((report.diffs[0].added, report.diffs[0].removed), (1, 1))
        self.assertIn("-x = 1", report.diffs[0].text)
        self.assertIn("+x = 2", report.diffs[0].text)

    def test_create_of_a_new_file_is_valid(self):
        change = make_change(self.root, "pkg/new.py", "create", "y = 3\n")
        self.assertTrue(validate(self.root, [change]).ok)

    def test_create_refuses_an_existing_file(self):
        change = FileChange("app.py", "create", "x = 9\n")
        report = validate(self.root, [change])
        self.assertIn("already exists", report.problems[0][1])

    def test_modify_refuses_a_missing_file(self):
        change = FileChange("nope.py", "modify", "x = 1\n", base_sha256=None)
        self.assertIn("does not exist", validate(self.root, [change]).problems[0][1])

    def test_delete_is_validated_and_diffed(self):
        change = make_change(self.root, "app.py", "delete")
        report = validate(self.root, [change])
        self.assertTrue(report.ok)
        self.assertEqual(report.diffs[0].removed, 1)

    def test_python_syntax_error_is_refused(self):
        change = make_change(self.root, "app.py", "modify", "def broken(:\n")
        problem = validate(self.root, [change]).problems[0][1]
        self.assertIn("syntax error", problem)

    def test_non_python_files_are_not_syntax_checked(self):
        (self.root / "notes.txt").write_text("a\n", encoding="utf-8")
        change = make_change(self.root, "notes.txt", "modify", "def broken(:\n")
        self.assertTrue(validate(self.root, [change]).ok)

    def test_new_content_over_the_size_limit_is_refused(self):
        big = "x = 1\n" * (changes.MAX_NEW_BYTES // 3)
        change = make_change(self.root, "app.py", "modify", big)
        self.assertIn("larger than", validate(self.root, [change]).problems[0][1])

    def test_nul_bytes_in_new_content_are_refused(self):
        change = make_change(self.root, "notes.txt", "create", "a\x00b")
        self.assertIn("NUL", validate(self.root, [change]).problems[0][1])

    def test_duplicate_paths_in_one_set_are_refused(self):
        a = make_change(self.root, "app.py", "modify", "x = 2\n")
        b = make_change(self.root, "app.py", "modify", "x = 3\n")
        report = validate(self.root, [a, b])
        self.assertIn("more than once", report.problems[0][1])

    def test_all_problems_are_reported_together(self):
        good = make_change(self.root, "app.py", "modify", "x = 2\n")
        bad_syntax = make_change(self.root, "pkg/core.py", "modify", "def (:\n")
        missing = FileChange("gone.py", "modify", "x\n", base_sha256=None)
        report = validate(self.root, [good, bad_syntax, missing])
        self.assertEqual(len(report.problems), 2)
        self.assertEqual(len(report.diffs), 1)


class PathSafetyTests(ChangeTestCase):
    def test_absolute_and_traversal_paths_are_refused(self):
        for bad in ("/etc/passwd", "../outside.py", "pkg/../../outside.py", "", "a//b.py", "./app.py"):
            with self.subTest(path=bad):
                report = validate(self.root, [FileChange(bad, "create", "x = 1\n")])
                self.assertFalse(report.ok)

    def test_git_and_etcode_folders_are_protected(self):
        for bad in (".git/config", ".etcode/backups/x.py"):
            with self.subTest(path=bad):
                report = validate(self.root, [FileChange(bad, "create", "x = 1\n")])
                self.assertIn("protected", report.problems[0][1])

    def test_ignored_folders_are_refused(self):
        report = validate(self.root, [FileChange("node_modules/x.py", "create", "x = 1\n")])
        self.assertIn("ignored folder", report.problems[0][1])

    def test_sensitive_files_can_never_be_written(self):
        for bad in (".env", ".env.production", "keys/server.pem", "id_rsa"):
            with self.subTest(path=bad):
                report = validate(self.root, [FileChange(bad, "create", "SECRET=1\n")])
                self.assertIn("sensitive", report.problems[0][1])

    def test_env_example_is_allowed(self):
        report = validate(self.root, [FileChange(".env.example", "create", "KEY=changeme\n")])
        self.assertTrue(report.ok)

    def test_symlinked_target_is_refused(self):
        outside = Path(self._tmp.name) / "outside.py"
        outside.write_text("x = 1\n", encoding="utf-8")
        try:
            (self.root / "link.py").symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks not available")
        change = FileChange("link.py", "modify", "x = 9\n", base_sha256=None)
        self.assertIn("symlink", validate(self.root, [change]).problems[0][1])
        self.assertEqual(outside.read_text(encoding="utf-8"), "x = 1\n")

    def test_write_through_a_symlinked_folder_is_refused(self):
        outside = Path(self._tmp.name) / "elsewhere"
        outside.mkdir()
        try:
            (self.root / "linked").symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks not available")
        report = validate(self.root, [FileChange("linked/evil.py", "create", "x = 1\n")])
        self.assertIn("symlink", report.problems[0][1])
        self.assertEqual(list(outside.iterdir()), [])


class StaleEditTests(ChangeTestCase):
    def test_change_is_refused_if_the_file_changed_after_the_plan(self):
        change = make_change(self.root, "app.py", "modify", "x = 2\n")
        (self.root / "app.py").write_text("x = 'someone else edited this'\n", encoding="utf-8")
        report = validate(self.root, [change])
        self.assertIn("changed since the plan", report.problems[0][1])
        with self.assertRaises(ApplyError):
            apply(self.root, [change])
        self.assertIn("someone else", self.read("app.py"))

    def test_unchanged_file_passes_the_base_check(self):
        change = make_change(self.root, "app.py", "modify", "x = 2\n")
        self.assertTrue(validate(self.root, [change]).ok)


class ApplyTests(ChangeTestCase):
    def test_apply_writes_and_keeps_a_backup_of_the_original(self):
        change = make_change(self.root, "app.py", "modify", "x = 2\n")
        result = apply(self.root, [change])
        self.assertEqual(self.read("app.py"), "x = 2\n")
        self.assertEqual(result.written, ["app.py"])
        backup = self.root / result.backup_dir / "app.py"
        self.assertEqual(backup.read_text(encoding="utf-8"), "x = 1\n")

    def test_create_and_delete_both_apply(self):
        create = make_change(self.root, "pkg/new.py", "create", "y = 3\n")
        delete = make_change(self.root, "pkg/core.py", "delete")
        apply(self.root, [create, delete])
        self.assertEqual(self.read("pkg/new.py"), "y = 3\n")
        self.assertFalse((self.root / "pkg" / "core.py").exists())

    def test_one_bad_change_means_nothing_is_written(self):
        before = self.snapshot()
        good = make_change(self.root, "app.py", "modify", "x = 2\n")
        bad = make_change(self.root, "pkg/core.py", "modify", "def (:\n")
        with self.assertRaises(ApplyError):
            apply(self.root, [good, bad])
        self.assertEqual(self.snapshot(), before)

    def test_failure_during_writes_rolls_everything_back(self):
        before = self.snapshot()
        first = make_change(self.root, "app.py", "modify", "x = 2\n")
        second = make_change(self.root, "pkg/core.py", "modify", "def run():\n    return 2\n")
        real_replace = os.replace
        calls = {"n": 0}

        def flaky_replace(src, dst):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("disk full")
            return real_replace(src, dst)

        with mock.patch.object(changes.os, "replace", side_effect=flaky_replace):
            with self.assertRaises(ApplyError) as caught:
                apply(self.root, [first, second])
        self.assertIn("rolled back", str(caught.exception))
        after = self.snapshot()
        self.assertEqual({k: v for k, v in after.items() if not k.startswith(".etcode")}, before)

    def test_no_temporary_files_are_left_behind(self):
        apply(self.root, [make_change(self.root, "app.py", "modify", "x = 2\n")])
        self.assertEqual([p for p in self.root.rglob("*") if "etcode-tmp" in p.name], [])

    def test_empty_change_set_is_a_no_op(self):
        before = self.snapshot()
        result = apply(self.root, [])
        self.assertEqual(result.written, [])
        self.assertEqual(self.snapshot(), before)

    def test_apply_refuses_unknown_action_before_writing(self):
        before = self.snapshot()
        with self.assertRaises(ApplyError):
            make_change(self.root, "app.py", "rewrite", "x")
        self.assertEqual(self.snapshot(), before)


if __name__ == "__main__":
    unittest.main()
