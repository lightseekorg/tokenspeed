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
import json
import shutil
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

            all_tus = runner.collect_all_translation_units(repo_root=repo)
            self.assertEqual(all_tus, [base_cpp.resolve()])

    def test_parse_depfile_handles_continuations_and_escapes(self) -> None:
        depfile = (
            "foo\\ bar.o: /src/a.cpp \\\n"
            "  /dir\\ with\\ spaces/inc.h \\\n"
            "  /dir/hash\\#file.h /dir/dollar$$file.h \\\n"
            "  /dir/bs\\\\\\ space.h\n"
        )
        self.assertEqual(
            runner.parse_depfile(depfile),
            [
                "/src/a.cpp",
                "/dir with spaces/inc.h",
                "/dir/hash#file.h",
                "/dir/dollar$file.h",
                "/dir/bs\\ space.h",
            ],
        )
        with self.assertRaises(ValueError):
            runner.parse_depfile("no_colon_here\n")

    def test_normalize_compile_args_strips_output_and_normalizes_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = (Path(tmp) / "repo").resolve()
            build = (repo / "tokenspeed-scheduler" / "build").resolve()
            roots = runner._path_roots(repo, build)
            raw = [
                "/usr/bin/c++",
                "-std=gnu++20",
                f"-I{repo}/tokenspeed-scheduler/csrc",
                "-isystem",
                f"{build}/_deps/googletest-src/include",
                f"-I{repo}2/other",
                "-MD",
                "-MT",
                "target.o",
                "-MF",
                "target.o.d",
                "-o",
                "target.o",
                "-c",
                f"{repo}/tokenspeed-scheduler/csrc/a.cpp",
            ]
            self.assertEqual(
                runner.normalize_compile_args(raw, roots),
                (
                    "c++",
                    "-std=gnu++20",
                    "-I<REPO_ROOT>/tokenspeed-scheduler/csrc",
                    "-isystem",
                    "<BUILD_DIR>/_deps/googletest-src/include",
                    f"-I{repo}2/other",
                    "<REPO_ROOT>/tokenspeed-scheduler/csrc/a.cpp",
                ),
            )

    def test_clang_tidy_cache_hits_and_invalidates_across_real_inputs(self) -> None:
        clangxx = shutil.which("clang++")
        if clangxx is None:
            self.skipTest("clang++ not available on PATH")

        def write_fake_clang_tidy(
            path: Path,
            version: str,
            invocations_log: Path,
            fail_stem: str = "",
            stdout_stem: str = "",
        ) -> None:
            path.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "from pathlib import Path\n"
                f"VERSION = {version!r}\n"
                f"LOG = Path({str(invocations_log)!r})\n"
                f"FAIL_STEM = {fail_stem!r}\n"
                f"STDOUT_STEM = {stdout_stem!r}\n"
                "if '--version' in sys.argv:\n"
                "    print(VERSION)\n"
                "    raise SystemExit(0)\n"
                "target = Path(sys.argv[-1])\n"
                "with LOG.open('a', encoding='utf-8') as f:\n"
                "    f.write(target.name + '\\n')\n"
                "if STDOUT_STEM and target.stem == STDOUT_STEM:\n"
                "    print(f'{target}:1:1: warning: simulated diagnostic')\n"
                "if FAIL_STEM and target.stem == FAIL_STEM:\n"
                "    print(f'{target}:1:1: error: simulated failure')\n"
                "    raise SystemExit(1)\n",
                encoding="utf-8",
            )
            path.chmod(0o755)

        def setup_workspace(
            root: Path,
            *,
            header_val: int = 1,
            define_flag: str = "-DVAL=1",
            cfg_body: str = "Checks: 'bugprone-*'\n",
            plugin_bytes: bytes = b"plugin-v1",
        ) -> tuple[Path, Path, Path, Path, Path, Path]:
            repo = root / "repo"
            csrc = repo / "tokenspeed-scheduler" / "csrc"
            build = repo / "tokenspeed-scheduler" / "build"
            csrc.mkdir(parents=True)
            build.mkdir(parents=True)

            (repo / "tokenspeed-scheduler" / ".clang-tidy").write_text(
                cfg_body, encoding="utf-8"
            )
            hdr = csrc / "shared.h"
            hdr.write_text(
                f"#pragma once\ninline int Shared() {{ return {header_val}; }}\n",
                encoding="utf-8",
            )
            src_a = csrc / "a.cpp"
            src_a.write_text(
                '#include "shared.h"\nint A() { return Shared() + VAL; }\n',
                encoding="utf-8",
            )
            src_b = csrc / "b.cpp"
            src_b.write_text("int B() { return 42; }\n", encoding="utf-8")

            compile_db = [
                {
                    "directory": str(build),
                    "file": str(src_a),
                    "arguments": [
                        "/usr/bin/c++",
                        "-std=c++20",
                        "-Wall",
                        "-Wno-dangling-reference",
                        define_flag,
                        f"-I{csrc}",
                        "-MD",
                        "-MT",
                        "a.cpp.o",
                        "-MF",
                        "a.cpp.o.d",
                        "-o",
                        "a.cpp.o",
                        "-c",
                        str(src_a),
                    ],
                },
                {
                    "directory": str(build),
                    "file": str(src_b),
                    "arguments": [
                        "/usr/bin/c++",
                        "-std=c++20",
                        f"-I{csrc}",
                        "-o",
                        "b.cpp.o",
                        "-c",
                        str(src_b),
                    ],
                },
            ]
            (build / "compile_commands.json").write_text(
                json.dumps(compile_db), encoding="utf-8"
            )
            plugin = build / "scheduler_tidy.so"
            plugin.write_bytes(plugin_bytes)
            return repo, build, plugin, hdr, src_a, src_b

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cache_dir = base / "cache"
            log_file = base / "invocations.log"
            fake_tidy = base / "fake-clang-tidy"
            write_fake_clang_tidy(fake_tidy, "LLVM version 18.1.8", log_file)

            repo1, build1, plugin1, hdr1, src_a1, src_b1 = setup_workspace(base / "ws1")
            tc = runner.LlvmToolchain(
                llvm_config=base / "llvm-config",
                version="18.1.8",
                cxxflags=(),
                clangxx=Path(clangxx),
                clang_tidy=fake_tidy,
                filecheck=base / "FileCheck",
            )

            def invoked() -> list[str]:
                if not log_file.exists():
                    return []
                lines = log_file.read_text(encoding="utf-8").splitlines()
                log_file.write_text("", encoding="utf-8")
                return sorted(lines)

            # Cold run analyzes both files and populates the cache.
            rc = runner.run_clang_tidy(
                files=[src_a1, src_b1],
                plugin_path=plugin1,
                build_dir=build1,
                toolchain=tc,
                all_checks=True,
                jobs=2,
                cache_dir=cache_dir,
                prune_cache=True,
                repo_root=repo1,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(invoked(), ["a.cpp", "b.cpp"])

            # Warm run in a DIFFERENT workspace path still hits cache for both TUs!
            repo2, build2, plugin2, hdr2, src_a2, src_b2 = setup_workspace(
                base / "relocated_ws2"
            )
            rc = runner.run_clang_tidy(
                files=[src_a2, src_b2],
                plugin_path=plugin2,
                build_dir=build2,
                toolchain=tc,
                all_checks=True,
                jobs=2,
                cache_dir=cache_dir,
                prune_cache=False,
                repo_root=repo2,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(invoked(), [])

            # Editing shared.h invalidates ONLY a.cpp (which includes it), not b.cpp.
            hdr2.write_text(
                "#pragma once\ninline int Shared() { return 2; }\n",
                encoding="utf-8",
            )
            rc = runner.run_clang_tidy(
                files=[src_a2, src_b2],
                plugin_path=plugin2,
                build_dir=build2,
                toolchain=tc,
                all_checks=True,
                jobs=2,
                cache_dir=cache_dir,
                prune_cache=False,
                repo_root=repo2,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(invoked(), ["a.cpp"])

            # Editing .clang-tidy invalidates both TUs.
            (repo2 / "tokenspeed-scheduler" / ".clang-tidy").write_text(
                "Checks: 'bugprone-*,performance-*'\n", encoding="utf-8"
            )
            rc = runner.run_clang_tidy(
                files=[src_a2, src_b2],
                plugin_path=plugin2,
                build_dir=build2,
                toolchain=tc,
                all_checks=True,
                jobs=2,
                cache_dir=cache_dir,
                prune_cache=True,
                repo_root=repo2,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(invoked(), ["a.cpp", "b.cpp"])
            # Pruned cache retains exactly the 2 verified entries.
            self.assertEqual(len(runner.load_pass_cache(cache_dir)), 2)

            # Updating the plugin binary invalidates both TUs.
            plugin2.write_bytes(b"plugin-v2")
            rc = runner.run_clang_tidy(
                files=[src_a2, src_b2],
                plugin_path=plugin2,
                build_dir=build2,
                toolchain=tc,
                all_checks=True,
                jobs=2,
                cache_dir=cache_dir,
                prune_cache=False,
                repo_root=repo2,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(invoked(), ["a.cpp", "b.cpp"])

            # Changing compile_commands flags invalidates only the affected TU.
            db = json.loads(
                (build2 / "compile_commands.json").read_text(encoding="utf-8")
            )
            db[0]["arguments"] = [
                "-DVAL=2" if a == "-DVAL=1" else a for a in db[0]["arguments"]
            ]
            (build2 / "compile_commands.json").write_text(
                json.dumps(db), encoding="utf-8"
            )
            rc = runner.run_clang_tidy(
                files=[src_a2, src_b2],
                plugin_path=plugin2,
                build_dir=build2,
                toolchain=tc,
                all_checks=True,
                jobs=2,
                cache_dir=cache_dir,
                prune_cache=False,
                repo_root=repo2,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(invoked(), ["a.cpp"])

            # Changing clang-tidy version invalidates both TUs.
            write_fake_clang_tidy(fake_tidy, "LLVM version 19.1.0", log_file)
            rc = runner.run_clang_tidy(
                files=[src_a2, src_b2],
                plugin_path=plugin2,
                build_dir=build2,
                toolchain=tc,
                all_checks=True,
                jobs=2,
                cache_dir=cache_dir,
                prune_cache=True,
                repo_root=repo2,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(invoked(), ["a.cpp", "b.cpp"])

            # A corrupt cache file fails open to full analysis without error.
            (cache_dir / runner.CACHE_FILE_NAME).write_text(
                "{corrupt", encoding="utf-8"
            )
            rc = runner.run_clang_tidy(
                files=[src_a2, src_b2],
                plugin_path=plugin2,
                build_dir=build2,
                toolchain=tc,
                all_checks=True,
                jobs=2,
                cache_dir=cache_dir,
                prune_cache=True,
                repo_root=repo2,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(invoked(), ["a.cpp", "b.cpp"])

            # Diagnostics on stdout (even with exit 0) and failing runs must NOT be cached.
            write_fake_clang_tidy(
                fake_tidy,
                "LLVM version 19.1.0",
                log_file,
                fail_stem="b",
                stdout_stem="a",
            )
            src_a2.write_text(
                '#include "shared.h"\nint A() { return Shared() + VAL + 1; }\n',
                encoding="utf-8",
            )
            src_b2.write_text("int B() { return 43; }\n", encoding="utf-8")
            before_fail = runner.load_pass_cache(cache_dir)
            rc = runner.run_clang_tidy(
                files=[src_a2, src_b2],
                plugin_path=plugin2,
                build_dir=build2,
                toolchain=tc,
                all_checks=True,
                jobs=2,
                cache_dir=cache_dir,
                prune_cache=True,
                repo_root=repo2,
            )
            self.assertEqual(rc, 1)
            self.assertEqual(invoked(), ["a.cpp", "b.cpp"])
            # Neither a.cpp (stdout warning) nor b.cpp (exit 1) was cached,
            # and prune_cache=True did not wipe prior entries on failure.
            self.assertEqual(runner.load_pass_cache(cache_dir), before_fail)

            # Conflicting duplicate entries in compile_commands.json run uncached.
            write_fake_clang_tidy(fake_tidy, "LLVM version 19.1.0", log_file)
            dup_entry = dict(db[1])
            dup_entry["arguments"] = [*db[1]["arguments"], "-DEXTRA=1"]
            db.append(dup_entry)
            (build2 / "compile_commands.json").write_text(
                json.dumps(db), encoding="utf-8"
            )
            rc = runner.run_clang_tidy(
                files=[src_a2, src_b2],
                plugin_path=plugin2,
                build_dir=build2,
                toolchain=tc,
                all_checks=True,
                jobs=2,
                cache_dir=cache_dir,
                prune_cache=False,
                repo_root=repo2,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(invoked(), ["a.cpp", "b.cpp"])
            # On rerun, a.cpp hits cache while ambiguous b.cpp still runs uncached.
            rc = runner.run_clang_tidy(
                files=[src_a2, src_b2],
                plugin_path=plugin2,
                build_dir=build2,
                toolchain=tc,
                all_checks=True,
                jobs=2,
                cache_dir=cache_dir,
                prune_cache=False,
                repo_root=repo2,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(invoked(), ["b.cpp"])

            # -Wp,... preprocessor pass-through flags fail open as uncacheable.
            db_wp = [dict(db[0]), dict(db[1])]
            db_wp[0]["arguments"] = [*db_wp[0]["arguments"], "-Wp,-DEXTRA_PP=1"]
            (build2 / "compile_commands.json").write_text(
                json.dumps(db_wp), encoding="utf-8"
            )
            rc = runner.run_clang_tidy(
                files=[src_a2],
                plugin_path=plugin2,
                build_dir=build2,
                toolchain=tc,
                all_checks=True,
                jobs=1,
                cache_dir=cache_dir,
                prune_cache=False,
                repo_root=repo2,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(invoked(), ["a.cpp"])
            rc = runner.run_clang_tidy(
                files=[src_a2],
                plugin_path=plugin2,
                build_dir=build2,
                toolchain=tc,
                all_checks=True,
                jobs=1,
                cache_dir=cache_dir,
                prune_cache=False,
                repo_root=repo2,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(invoked(), ["a.cpp"])

    def test_build_depfile_command_preserves_wp_and_strips_warnings(self) -> None:
        cmd = runner.build_depfile_command(
            [
                "/usr/bin/c++",
                "-std=c++20",
                "-Wall",
                "-Wno-dangling-reference",
                "-Wa,--noexecstack",
                "-Wl,--as-needed",
                "-Wp,-DFOO=1",
                "-o",
                "a.o",
                "-c",
                "a.cpp",
            ],
            clangxx=Path("/usr/bin/clang++"),
            depfile_path=Path("/tmp/a.d"),
        )
        self.assertEqual(
            cmd,
            [
                "/usr/bin/clang++",
                "-std=c++20",
                "-Wp,-DFOO=1",
                "a.cpp",
                "-Qunused-arguments",
                "-M",
                "-MF",
                "/tmp/a.d",
            ],
        )

    def test_save_pass_cache_preserves_recency_order_when_capping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            # Lexicographically smallest key ("0000") is active and refreshed,
            # while "ffff" is older and untouched.
            runner.save_pass_cache(
                cache_dir,
                existing={},
                verified={"0000": "a.cpp", "ffff": "b.cpp", "8888": "c.cpp"},
                prune=False,
                max_entries=3,
            )
            loaded = runner.load_pass_cache(cache_dir)
            self.assertEqual(list(loaded.keys()), ["0000", "ffff", "8888"])

            # Refresh "0000" and add "4444": "ffff" (oldest unrefreshed) must be
            # evicted, not "0000".
            runner.save_pass_cache(
                cache_dir,
                existing=loaded,
                verified={"0000": "a.cpp", "4444": "d.cpp"},
                prune=False,
                max_entries=3,
            )
            after = runner.load_pass_cache(cache_dir)
            self.assertEqual(list(after.keys()), ["8888", "0000", "4444"])


if __name__ == "__main__":
    unittest.main()
