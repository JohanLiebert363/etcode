"""The eval checks themselves: they must accept a correct result and reject a wrong one. No AI is used."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.cases import CASES, grade, snapshot, write  # noqa: E402


class GraderTests(unittest.TestCase):
    def result(self, case, changes, answer):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            write(folder, case.files)
            write(folder, case.edits)
            before = snapshot(folder)
            write(folder, changes)
            return grade(case, folder, before, answer)

    def test_correct_results_pass(self):
        for case in CASES:
            with self.subTest(case.name):
                self.assertEqual(self.result(case, case.solution, case.good_answer), "")

    def test_doing_nothing_or_answering_wrongly_fails(self):
        for case in CASES:
            with self.subTest(case.name):
                self.assertTrue(self.result(case, {}, "I am not sure."))

    def test_projects_with_a_bug_really_have_it(self):
        for case in CASES:
            if case.hidden_test:
                with self.subTest(case.name):
                    self.assertIn("hidden test failed", self.result(case, {"unrelated.txt": "x"}, ""))

    def test_touching_files_fails_when_nothing_should_change(self):
        for case in CASES:
            if case.unchanged:
                with self.subTest(case.name):
                    self.assertIn("left alone", self.result(case, {"owned.txt": "x"}, case.good_answer))


if __name__ == "__main__":
    unittest.main()
