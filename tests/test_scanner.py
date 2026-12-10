"""Tests for the Phase 2.1 project scanner."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from etcode import scanner  # noqa: E402
from etcode.scanner import ScanError, scan_project  # noqa: E402

SECRET = "TOP_SECRET_VALUE_42"


def write(root: Path, rel: str, text: str = "") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def paths(scan) -> set:
    return {f.path for f in scan.files}


class ScannerTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "project"
        self.root.mkdir()


class NormalProjectTests(ScannerTestCase):
    def test_python_project_languages_entry_points_and_config(self):
        write(self.root, "pyproject.toml",
              '[project]\nname = "demo"\ndependencies = ["requests>=2", "rich"]\n'
              '[project.scripts]\ndemo = "demo.cli:main"\n')
        write(self.root, "demo/__init__.py", "")
        write(self.root, "demo/cli.py", "def main():\n    pass\n\nif __name__ == '__main__':\n    main()\n")
        write(self.root, "demo/core.py", "x = 1\n")
        write(self.root, "README.md", "# demo\n")

        scan = scan_project(self.root)

        self.assertEqual(scan.languages["Python"], 3)
        self.assertIn("demo/cli.py", scan.entry_points)
        self.assertIn("pyproject.toml: demo -> demo.cli:main", scan.entry_points)
        self.assertIn("pyproject.toml", scan.config_files)
        self.assertEqual(scan.dependencies["pyproject.toml"], ["requests", "rich"])
        self.assertIn("demo/", scan.tree)
        self.assertIn("cli.py", scan.tree)
        self.assertIn("Python (3)", scan.summary())

    def test_main_py_and_dunder_main_are_entry_points(self):
        write(self.root, "main.py", "print('hi')\n")
        write(self.root, "pkg/__main__.py", "print('hi')\n")
        scan = scan_project(self.root)
        self.assertIn("main.py", scan.entry_points)
        self.assertIn("pkg/__main__.py", scan.entry_points)

    def test_requirements_and_package_json_dependencies(self):
        write(self.root, "requirements.txt", "# pinned\nflask==3.0\n-r other.txt\nhttps://x/y.whl\nmcp>=1\n")
        write(self.root, "package.json", '{"dependencies": {"react": "18"}, "devDependencies": {"vite": "5"}}')
        scan = scan_project(self.root)
        self.assertEqual(scan.dependencies["requirements.txt"], ["flask", "mcp"])
        self.assertEqual(sorted(scan.dependencies["package.json"]), ["react", "vite"])

    def test_broken_config_files_do_not_stop_the_scan(self):
        write(self.root, "pyproject.toml", "this is = not [valid toml")
        write(self.root, "package.json", "{not json")
        write(self.root, "app.py", "x = 1\n")
        scan = scan_project(self.root)
        self.assertNotIn("pyproject.toml", scan.dependencies)
        self.assertNotIn("package.json", scan.dependencies)
        self.assertIn("app.py", paths(scan))


class NestedAndEmptyTests(ScannerTestCase):
    def test_deeply_nested_files_are_found_with_posix_paths(self):
        write(self.root, "a/b/c/d/deep.py", "x = 1\n")
        scan = scan_project(self.root)
        self.assertIn("a/b/c/d/deep.py", paths(scan))
        self.assertTrue(all("\\" not in p for p in paths(scan)))

    def test_depth_limit_is_enforced(self):
        write(self.root, "a/b/c/deep.py", "x = 1\n")
        scan = scan_project(self.root, max_depth=2)
        self.assertNotIn("a/b/c/deep.py", paths(scan))
        self.assertTrue(scan.truncated)
        self.assertTrue(any("depth" in reason for _, reason in scan.skipped))

    def test_empty_project(self):
        scan = scan_project(self.root)
        self.assertEqual(scan.files, [])
        self.assertEqual(scan.languages, {})
        self.assertEqual(scan.entry_points, [])
        self.assertEqual(scan.tree, "")
        self.assertIn("Files: 0", scan.summary())

    def test_zero_byte_file_is_not_treated_as_binary(self):
        write(self.root, "empty.py", "")
        scan = scan_project(self.root)
        self.assertEqual(scan.files[0].kind, "source")


class MissingFolderTests(ScannerTestCase):
    def test_missing_folder_raises_scan_error(self):
        with self.assertRaises(ScanError) as caught:
            scan_project(self.root / "nope")
        self.assertIn("does not exist", str(caught.exception))

    def test_file_instead_of_folder_raises_scan_error(self):
        target = write(self.root, "file.txt", "x")
        with self.assertRaises(ScanError) as caught:
            scan_project(target)
        self.assertIn("Not a folder", str(caught.exception))


class IgnoredDirectoryTests(ScannerTestCase):
    def test_all_default_ignored_directories_are_skipped(self):
        for directory in scanner.IGNORED_DIRS:
            write(self.root, f"{directory}/inside.py", "x = 1\n")
        write(self.root, "keep.py", "x = 1\n")
        scan = scan_project(self.root)
        self.assertEqual(paths(scan), {"keep.py"})
        self.assertNotIn("node_modules", scan.tree)

    def test_ignored_directory_nested_deeper_is_also_skipped(self):
        write(self.root, "src/app/__pycache__/x.py", "x = 1\n")
        write(self.root, "src/app/real.py", "x = 1\n")
        scan = scan_project(self.root)
        self.assertEqual(paths(scan), {"src/app/real.py"})


class BuildArtifactTests(ScannerTestCase):
    def test_egg_info_directories_are_ignored(self):
        write(self.root, "etcode.egg-info/PKG-INFO", "x")
        write(self.root, "app.py", "x = 1\n")
        self.assertEqual(paths(scan_project(self.root)), {"app.py"})

    def test_test_files_with_main_guard_are_not_entry_points(self):
        write(self.root, "tests/test_x.py", "if __name__ == '__main__':\n    pass\n")
        write(self.root, "app.py", "if __name__ == '__main__':\n    pass\n")
        scan = scan_project(self.root)
        self.assertEqual(scan.entry_points, ["app.py"])


class BinaryFileTests(ScannerTestCase):
    def test_binary_extension_is_skipped_and_not_read(self):
        write(self.root, "logo.png", "not really a png")
        scan = scan_project(self.root)
        info = next(f for f in scan.files if f.path == "logo.png")
        self.assertEqual(info.kind, "binary")
        self.assertIsNone(info.language)

    def test_null_bytes_mark_an_unknown_extension_as_binary(self):
        path = self.root / "blob.xyz"
        path.write_bytes(b"\x00\x01\x02 data")
        scan = scan_project(self.root)
        self.assertEqual(scan.files[0].kind, "binary")
        self.assertIn(("blob.xyz", "binary file"), scan.skipped)

    def test_binary_files_do_not_count_as_languages(self):
        write(self.root, "a.py", "x = 1\n")
        write(self.root, "b.pyc", "")
        scan = scan_project(self.root)
        self.assertEqual(scan.languages, {"Python": 1})


class LargeFileTests(ScannerTestCase):
    def test_large_source_file_is_listed_but_not_read_for_entry_points(self):
        big = "if __name__ == '__main__':\n" + ("x = 1\n" * 400)
        write(self.root, "big.py", big)
        scan = scan_project(self.root, max_file_bytes=1000)
        info = next(f for f in scan.files if f.path == "big.py")
        self.assertEqual(info.kind, "source")
        self.assertFalse(info.is_entry_point)
        self.assertTrue(any(p == "big.py" and "larger" in r for p, r in scan.skipped))

    def test_oversized_config_is_not_parsed(self):
        write(self.root, "requirements.txt", "flask\n" * 1000)
        scan = scan_project(self.root, max_file_bytes=10)
        self.assertNotIn("requirements.txt", scan.dependencies)

    def test_file_count_limit_stops_the_walk(self):
        for index in range(10):
            write(self.root, f"f{index:02}.py", "x = 1\n")
        scan = scan_project(self.root, max_files=4)
        self.assertEqual(len(scan.files), 4)
        self.assertTrue(scan.truncated)
        self.assertIn("Scan stopped early", scan.summary())


class SensitiveFileTests(ScannerTestCase):
    def test_env_files_are_listed_by_name_but_never_read(self):
        write(self.root, ".env", f"API_KEY={SECRET}\n")
        write(self.root, ".env.production", f"API_KEY={SECRET}\n")
        write(self.root, "keys/server.pem", f"{SECRET}\n")
        write(self.root, "id_rsa", f"{SECRET}\n")
        write(self.root, "app.py", "x = 1\n")
        scan = scan_project(self.root)

        self.assertEqual(paths(scan), {"app.py"} | set())
        self.assertEqual(sorted(scan.sensitive_files),
                         sorted([".env", ".env.production", "keys/server.pem", "id_rsa"]))
        self.assertNotIn(SECRET, scan.to_dict().__repr__())
        self.assertNotIn(SECRET, scan.summary())
        self.assertNotIn(SECRET, scan.tree)

    def test_env_example_is_not_sensitive(self):
        write(self.root, ".env.example", "API_KEY=changeme\n")
        scan = scan_project(self.root)
        self.assertEqual(scan.sensitive_files, [])
        self.assertIn(".env.example", paths(scan))

    def test_secret_values_in_config_are_never_reported(self):
        write(self.root, ".npmrc", f"//registry:_authToken={SECRET}\n")
        write(self.root, "package.json", '{"dependencies": {"left-pad": "1"}}')
        scan = scan_project(self.root)
        self.assertIn(".npmrc", scan.sensitive_files)
        self.assertNotIn(SECRET, scan.summary() + scan.tree + repr(scan.to_dict()))


class SymlinkAndTraversalTests(ScannerTestCase):
    def setUp(self):
        super().setUp()
        self.outside = Path(self._tmp.name) / "outside"
        self.outside.mkdir()
        write(self.outside, "stolen.py", f"SECRET = '{SECRET}'\n")
        write(self.outside, ".env", f"KEY={SECRET}\n")

    def _symlink(self, target, link):
        try:
            os.symlink(target, link, target_is_directory=target.is_dir())
        except (OSError, NotImplementedError):
            self.skipTest("symlinks not available on this platform")

    def test_symlinked_file_pointing_outside_is_not_followed(self):
        self._symlink(self.outside / "stolen.py", self.root / "link.py")
        scan = scan_project(self.root)
        self.assertNotIn("link.py", paths(scan))
        self.assertIn(("link.py", "symlink not followed"), scan.skipped)
        self.assertNotIn(SECRET, repr(scan.to_dict()))

    def test_symlinked_directory_is_not_descended(self):
        self._symlink(self.outside, self.root / "outside_link")
        scan = scan_project(self.root)
        self.assertFalse(any(p.startswith("outside_link") for p in paths(scan)))
        self.assertNotIn(SECRET, repr(scan.to_dict()))

    def test_symlinked_env_file_is_never_read(self):
        self._symlink(self.outside / ".env", self.root / "config.py")
        scan = scan_project(self.root)
        self.assertNotIn(SECRET, repr(scan.to_dict()))

    def test_scan_root_that_is_itself_a_symlink_resolves_inside_its_target(self):
        real = Path(self._tmp.name) / "real_project"
        write(real, "ok.py", "x = 1\n")
        link = Path(self._tmp.name) / "linked_project"
        self._symlink(real, link)
        scan = scan_project(link)
        self.assertEqual(scan.root, os.path.realpath(real))
        self.assertIn("ok.py", paths(scan))

    def test_dot_dot_in_root_is_resolved_and_contained(self):
        write(self.root, "inside.py", "x = 1\n")
        (self.root / "sub").mkdir()
        scan = scan_project(self.root / "sub" / "..")
        self.assertIn("inside.py", paths(scan))

    def test_all_reported_paths_are_relative_and_inside_root(self):
        write(self.root, "a/b.py", "x = 1\n")
        scan = scan_project(self.root)
        for info in scan.files:
            self.assertFalse(os.path.isabs(info.path))
            self.assertNotIn("..", info.path.split("/"))


class OutputShapeTests(ScannerTestCase):
    def test_to_dict_is_json_serialisable(self):
        import json
        write(self.root, "pyproject.toml", '[project]\ndependencies = ["rich"]\n')
        write(self.root, "app.py", "x = 1\n")
        json.dumps(scan_project(self.root).to_dict())

    def test_tree_is_capped(self):
        for index in range(scanner.MAX_TREE_LINES + 50):
            write(self.root, f"f{index:04}.txt", "x")
        scan = scan_project(self.root)
        self.assertLessEqual(len(scan.tree.splitlines()), scanner.MAX_TREE_LINES + 1)
        self.assertIn("tree truncated", scan.tree)


if __name__ == "__main__":
    unittest.main()
