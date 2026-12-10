"""Tests for the Phase 2.2 codebase index and context selection."""
import dataclasses
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from etcode import codeindex  # noqa: E402
from etcode.codeindex import build_index, select_context  # noqa: E402
from etcode.scanner import scan_project  # noqa: E402


def write(root: Path, rel: str, text: str = "") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class IndexTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "proj"
        self.root.mkdir()

    def index(self, **kwargs):
        return build_index(scan_project(self.root), **kwargs)

    def project(self):
        write(self.root, "pkg/__init__.py", "")
        write(self.root, "pkg/core.py",
              "import os\nimport json\nfrom pkg import helpers\n"
              "from .helpers import slugify\n\n"
              "def run_job(task):\n    return slugify(task)\n\n"
              "class Worker:\n    def start(self):\n        return run_job('x')\n")
        write(self.root, "pkg/helpers.py",
              "import requests\n\ndef slugify(text):\n    return text.lower().replace(' ', '-')\n")
        write(self.root, "app.py",
              "from pkg.core import Worker\nimport pkg.helpers\n\n"
              "if __name__ == '__main__':\n    Worker().start()\n")


class ImportGraphTests(IndexTestCase):
    def test_absolute_relative_and_submodule_imports_resolve_to_project_files(self):
        self.project()
        index = self.index()
        self.assertEqual(index.modules["app.py"].imports, ["pkg/core.py", "pkg/helpers.py"])
        self.assertIn("pkg/helpers.py", index.modules["pkg/core.py"].imports)
        self.assertIn("app.py", index.importers["pkg/core.py"])
        self.assertIn("pkg/core.py", index.importers["pkg/helpers.py"])

    def test_relative_submodule_import_is_linked(self):
        write(self.root, "pkg/__init__.py", "")
        write(self.root, "pkg/a.py", "x = 1\n")
        write(self.root, "pkg/b.py", "from . import a\n")
        index = self.index()
        self.assertIn("pkg/a.py", index.modules["pkg/b.py"].imports)

    def test_third_party_imports_are_external_not_internal(self):
        self.project()
        index = self.index()
        self.assertEqual(index.modules["pkg/core.py"].external, ["json", "os"])
        self.assertEqual(index.modules["pkg/helpers.py"].external, ["requests"])
        self.assertNotIn("requests", index.modules["pkg/helpers.py"].imports)

    def test_self_imports_are_ignored(self):
        write(self.root, "loop.py", "import loop\n")
        index = self.index()
        self.assertEqual(index.modules["loop.py"].imports, [])

    def test_module_names_for_packages_and_modules(self):
        self.project()
        index = self.index()
        self.assertEqual(index.modules["pkg/__init__.py"].module, "pkg")
        self.assertEqual(index.modules["pkg/core.py"].module, "pkg.core")
        self.assertEqual(index.modules["app.py"].module, "app")

    def test_relative_import_beyond_top_level_does_not_crash(self):
        write(self.root, "top.py", "from .. import nothing\n")
        index = self.index()
        self.assertEqual(index.modules["top.py"].imports, [])


class SymbolTests(IndexTestCase):
    def test_functions_classes_and_methods_with_line_ranges(self):
        self.project()
        symbols = {s.name: s for s in self.index().modules["pkg/core.py"].symbols}
        self.assertEqual(symbols["run_job"].kind, "function")
        self.assertEqual((symbols["run_job"].start, symbols["run_job"].end), (6, 7))
        self.assertEqual(symbols["Worker"].kind, "class")
        self.assertEqual(symbols["Worker.start"].kind, "method")
        self.assertEqual(symbols["Worker.start"].start, 10)

    def test_async_functions_are_indexed(self):
        write(self.root, "a.py", "async def fetch():\n    return 1\n")
        index = self.index()
        self.assertEqual(index.modules["a.py"].symbols[0].name, "fetch")

    def test_syntax_error_is_recorded_and_does_not_stop_the_index(self):
        write(self.root, "broken.py", "def oops(:\n")
        write(self.root, "good.py", "def fine():\n    pass\n")
        index = self.index()
        self.assertIsNotNone(index.modules["broken.py"].parse_error)
        self.assertEqual(index.modules["good.py"].symbols[0].name, "fine")

    def test_index_stores_metadata_only_never_source_text(self):
        self.project()
        index = self.index()
        for info in index.modules.values():
            self.assertNotIn("source", {f.name for f in dataclasses.fields(info)})
            for symbol in info.symbols:
                self.assertNotIn("text", {f.name for f in dataclasses.fields(symbol)})


class IndexScopeTests(IndexTestCase):
    def test_empty_project_gives_empty_index(self):
        index = self.index()
        self.assertEqual(index.modules, {})
        self.assertEqual(index.importers, {})

    def test_non_python_files_are_not_indexed(self):
        write(self.root, "web/app.js", "import x from './y'\n")
        write(self.root, "README.md", "# hi\n")
        self.assertEqual(self.index().modules, {})

    def test_sensitive_and_binary_files_are_never_indexed(self):
        write(self.root, ".env", "KEY=secret\n")
        write(self.root, "logo.png", "x")
        write(self.root, "ok.py", "x = 1\n")
        self.assertEqual(set(self.index().modules), {"ok.py"})

    def test_oversized_python_file_is_not_indexed(self):
        write(self.root, "huge.py", "x = 1\n" * 500)
        write(self.root, "small.py", "x = 1\n")
        index = build_index(scan_project(self.root), max_file_bytes=100)
        self.assertEqual(set(index.modules), {"small.py"})

    def test_symlinked_python_file_is_not_indexed(self):
        outside = Path(self._tmp.name) / "outside.py"
        outside.write_text("def leaked():\n    pass\n", encoding="utf-8")
        try:
            (self.root / "link.py").symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks not available")
        self.assertNotIn("link.py", self.index().modules)


class SelectionTests(IndexTestCase):
    def test_request_naming_a_function_selects_its_file_and_source(self):
        self.project()
        plan = select_context(self.index(), "why does slugify drop spaces?")
        paths = [s.path for s in plan.snippets]
        self.assertIn("pkg/helpers.py", paths)
        text = plan.render()
        self.assertIn("def slugify", text)
        self.assertIn("matches:", text)

    def test_natural_language_request_matches_symbol_name_parts(self):
        write(self.root, "limits.py", "def is_rate_limit(error):\n    return '429' in str(error)\n")
        write(self.root, "colors.py", "def is_red(c):\n    return c == 'red'\n")
        plan = select_context(self.index(), "why does the rate limit fallback misfire")
        self.assertIn("limits.py", [s.path for s in plan.snippets])
        self.assertNotIn("colors.py", [s.path for s in plan.snippets])

    def test_test_files_rank_below_the_code_they_test(self):
        write(self.root, "pricing.py", "def compute_discount(total):\n    return total * 0.9\n")
        write(self.root, "tests/test_pricing.py", "def test_compute_discount():\n    pass\n")
        plan = select_context(self.index(), "compute discount is wrong", max_matches=1)
        self.assertEqual([s.path for s in plan.snippets][0], "pricing.py")

    def test_test_files_are_found_when_the_request_is_about_tests(self):
        write(self.root, "pricing.py", "def compute_discount(total):\n    return total\n")
        write(self.root, "tests/test_pricing.py", "def test_compute_discount():\n    pass\n")
        plan = select_context(self.index(), "the discount test fails")
        self.assertIn("tests/test_pricing.py", [s.path for s in plan.snippets])

    def test_stopwords_do_not_cause_matches(self):
        write(self.root, "the_thing.py", "def unrelated_helper(x):\n    return x\n")
        plan = select_context(self.index(), "why does the thing fail and what is this")
        self.assertEqual(plan.snippets, [])

    def test_a_single_shared_name_part_is_not_enough(self):
        write(self.root, "fetch_data.py", "def load_user(x):\n    return x\n")
        plan = select_context(self.index(), "the data pipeline is slow")
        self.assertEqual(plan.snippets, [])

    def test_neighbours_of_a_match_are_included_as_related(self):
        self.project()
        plan = select_context(self.index(), "fix the Worker class")
        reasons = {s.path: s.reason for s in plan.snippets}
        self.assertIn("pkg/core.py", reasons)
        self.assertIn("app.py", reasons)
        self.assertTrue(reasons["app.py"].startswith("related to"))

    def test_budget_is_never_exceeded(self):
        self.project()
        big = "\n".join(f"    x{i} = {i}" for i in range(300))
        write(self.root, "pkg/helpers.py", f"def slugify(text):\n{big}\n    return text\n")
        plan = select_context(self.index(), "slugify", budget_chars=500)
        self.assertLessEqual(plan.used_chars, 500)
        self.assertLessEqual(sum(len(s.text) for s in plan.snippets), 500)

    def test_huge_symbol_is_truncated_to_the_symbol_limit(self):
        body = "\n".join(f"    x{i} = {i}" for i in range(2000))
        write(self.root, "big.py", f"def giant():\n{body}\n")
        plan = select_context(self.index(), "giant", budget_chars=10**6)
        self.assertTrue(plan.snippets)
        self.assertLessEqual(len(plan.snippets[0].text), codeindex.MAX_SYMBOL_CHARS + 200)
        self.assertIn("truncated", plan.snippets[0].text)

    def test_file_without_named_symbol_gives_a_head_not_the_whole_file(self):
        write(self.root, "tools/parser.py", "\n".join(f"line_{i} = {i}" for i in range(200)))
        plan = select_context(self.index(), "the parser is slow")
        self.assertTrue(plan.snippets)
        self.assertIn("first 40 lines", plan.snippets[0].text)
        self.assertNotIn("line_150", plan.render())

    def test_no_match_gives_an_empty_plan(self):
        self.project()
        plan = select_context(self.index(), "something unrelated entirely xyz")
        self.assertEqual(plan.snippets, [])
        self.assertEqual(plan.render(), "")

    def test_empty_request_selects_nothing(self):
        self.project()
        self.assertEqual(select_context(self.index(), "").snippets, [])

    def test_max_snippets_is_respected(self):
        for i in range(20):
            write(self.root, f"m{i}.py", f"def target_fn():\n    return {i}\n")
        plan = select_context(self.index(), "target_fn", max_snippets=3, max_matches=20)
        self.assertLessEqual(len(plan.snippets), 3)

    def test_selection_reads_only_selected_files(self):
        self.project()
        write(self.root, "unrelated.py", "def other_thing():\n    pass\n")
        index = self.index()
        reads = []
        original = codeindex.Path.read_text

        def spy(path, *a, **k):
            reads.append(path.name)
            return original(path, *a, **k)

        codeindex.Path.read_text = spy
        try:
            select_context(index, "slugify", budget_chars=10_000)
        finally:
            codeindex.Path.read_text = original
        self.assertIn("helpers.py", reads)
        self.assertNotIn("unrelated.py", reads)


if __name__ == "__main__":
    unittest.main()
