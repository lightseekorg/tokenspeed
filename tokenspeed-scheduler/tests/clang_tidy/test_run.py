# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().with_name("run.py")


def _load_runner():
    spec = importlib.util.spec_from_file_location("scheduler_tidy_run", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


runner = _load_runner()


class SchedulerTidyRunnerTest(unittest.TestCase):
    def test_plugin_sources_and_fixtures_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("foo.cpp", "foo_test.cpp", "bar.cpp", "common.h", "notes.md"):
                (root / name).write_text("", encoding="utf-8")
            self.assertEqual(
                [p.name for p in runner.plugin_sources(root)],
                ["bar.cpp", "foo.cpp"],
            )
            self.assertEqual(
                [p.name for p in runner.fixture_files(root)],
                ["foo_test.cpp"],
            )
            self.assertEqual(
                [p.name for p in runner.plugin_headers(root)],
                ["common.h"],
            )
            self.assertEqual(
                runner.fixture_check_name(Path("widen_before_multiply_test.cpp")),
                "tokenspeed-widen-before-multiply",
            )
            with self.assertRaises(ValueError):
                runner.fixture_check_name(Path("ceil_div.cpp"))

    def test_build_stamp_tracks_sources_headers_and_toolchain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "check.cpp"
            hdr = root / "common.h"
            src.write_text("int x = 1;\n", encoding="utf-8")
            hdr.write_text("#pragma once\n", encoding="utf-8")
            tc1 = runner.LlvmToolchain(
                llvm_config=root / "llvm-config",
                version="18.1.8",
                cxxflags=("-I/inc",),
                clangxx=root / "clang++",
                clang_tidy=root / "clang-tidy",
                filecheck=root / "FileCheck",
            )
            tc2 = runner.LlvmToolchain(
                llvm_config=root / "llvm-config",
                version="19.1.0",
                cxxflags=("-I/inc",),
                clangxx=root / "clang++",
                clang_tidy=root / "clang-tidy",
                filecheck=root / "FileCheck",
            )

            s1 = runner.compute_build_stamp([src], [hdr], tc1)
            self.assertEqual(s1, runner.compute_build_stamp([src], [hdr], tc1))
            self.assertNotEqual(s1, runner.compute_build_stamp([src], [hdr], tc2))

            hdr.write_text("#pragma once\nint y = 2;\n", encoding="utf-8")
            self.assertNotEqual(s1, runner.compute_build_stamp([src], [hdr], tc1))

    def test_resolve_explicit_files_rejects_missing_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.cpp"
            with self.assertRaises(SystemExit):
                runner.resolve_explicit_files([missing])

    def test_collect_changed_files_filters_plugin_and_non_cpp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            plugin_dir = repo / "tokenspeed-scheduler" / "tests" / "clang_tidy"
            csrc_dir = repo / "tokenspeed-scheduler" / "csrc"
            plugin_dir.mkdir(parents=True)
            csrc_dir.mkdir(parents=True)

            base_cpp = csrc_dir / "base.cpp"
            base_cpp.write_text("int base() { return 0; }\n", encoding="utf-8")
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(
                ["git", "config", "user.email", "test@example.com"],
                cwd=repo,
                check=True,
            )
            subprocess.run(
                ["git", "config", "user.name", "Test"],
                cwd=repo,
                check=True,
            )
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(
                ["git", "commit", "-q", "-m", "init"],
                cwd=repo,
                check=True,
            )

            # Modify tracked C++, add untracked header, non-C++ file, and plugin file.
            base_cpp.write_text("int base() { return 1; }\n", encoding="utf-8")
            new_h = csrc_dir / "added.h"
            new_h.write_text("#pragma once\n", encoding="utf-8")
            (csrc_dir / "notes.md").write_text("doc\n", encoding="utf-8")
            (plugin_dir / "extra.cpp").write_text("int p = 0;\n", encoding="utf-8")

            collected = runner.collect_changed_files("HEAD", repo_root=repo)
            self.assertEqual(collected, [new_h.resolve(), base_cpp.resolve()])


if __name__ == "__main__":
    unittest.main()
