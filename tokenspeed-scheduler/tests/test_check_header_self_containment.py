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

import contextlib
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().with_name("check_header_self_containment.py")


def _load_checker():
    spec = importlib.util.spec_from_file_location(
        "check_header_self_containment", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


checker = _load_checker()


def _write(root: Path, rel_path: str, content: str) -> Path:
    target = root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def _find_cxx_compiler() -> str | None:
    for candidate in ("c++", "g++", "clang++"):
        resolved = shutil.which(candidate)
        if resolved is not None:
            return resolved
    return None


class HeaderSelfContainmentCheckerTest(unittest.TestCase):
    def test_build_syntax_check_command_strips_launcher_and_output_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            build = root / "build"
            csrc = root / "csrc"
            build.mkdir()
            csrc.mkdir()
            src = csrc / "core" / "token_container.cpp"

            cmd = checker.build_syntax_check_command(
                raw_args=[
                    "/usr/bin/ccache",
                    "/usr/bin/c++",
                    "-DOPENSSL_SUPPRESS_DEPRECATED",
                    "-I",
                    str(csrc),
                    "-isystem",
                    "/opt/spdlog/include",
                    "-isysroot",
                    "/SDK",
                    "-arch",
                    "arm64",
                    "-std=gnu++20",
                    "-Wall",
                    "-Wextra",
                    "-Wnon-virtual-dtor",
                    "-Woverloaded-virtual",
                    "-Werror",
                    "-MD",
                    "-MT",
                    "target.o",
                    "-MFtarget.o.d",
                    "-o",
                    "target.o",
                    "-x",
                    "c++",
                    "-c",
                    str(src),
                ],
                raw_file=str(src),
                directory=build,
            )

            self.assertEqual(cmd.directory, build)
            self.assertEqual(
                cmd.arguments,
                (
                    "/usr/bin/c++",
                    "-DOPENSSL_SUPPRESS_DEPRECATED",
                    "-I",
                    str(csrc),
                    "-isystem",
                    "/opt/spdlog/include",
                    "-isysroot",
                    "/SDK",
                    "-arch",
                    "arm64",
                    "-std=gnu++20",
                    "-Wall",
                    "-Wextra",
                    "-Wnon-virtual-dtor",
                    "-Woverloaded-virtual",
                    "-Werror",
                    "-fsyntax-only",
                    "-x",
                    "c++",
                    "-",
                ),
            )

    def test_load_syntax_check_command_prefers_core_target_and_parses_command_string(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            build = root / "build"
            csrc = root / "csrc"
            build.mkdir()
            src = _write(csrc, "core/a.cpp", "int a() { return 0; }\n")
            other = _write(root, "tests/t.cpp", "int main() { return 0; }\n")

            compile_db = build / "compile_commands.json"
            compile_db.write_text(
                json.dumps(
                    [
                        {
                            "directory": str(build),
                            "file": str(other),
                            "command": f"/usr/bin/c++ -DTEST_ONLY=1 -I{csrc} -c {other} -o t.o",
                        },
                        {
                            "directory": str(build),
                            "file": str(src),
                            "command": f"/usr/bin/c++ -DFROM_BENCH=1 -I{csrc} -c {src} -o bench.o",
                        },
                        {
                            "directory": str(build),
                            "file": str(src),
                            "output": "CMakeFiles/tokenspeed_scheduler_core.dir/csrc/core/a.cpp.o",
                            "command": (
                                f"ccache /usr/bin/c++ -DFROM_CORE=1 -I{csrc} "
                                f"-c {src} -o CMakeFiles/tokenspeed_scheduler_core.dir/csrc/core/a.cpp.o"
                            ),
                        },
                    ]
                ),
                encoding="utf-8",
            )

            cmd = checker.load_syntax_check_command(compile_db, csrc)
            self.assertIn("-DFROM_CORE=1", cmd.arguments)
            self.assertNotIn("-DFROM_BENCH=1", cmd.arguments)
            self.assertNotIn("-DTEST_ONLY=1", cmd.arguments)
            self.assertEqual(cmd.arguments[0], "/usr/bin/c++")

    def test_discover_and_explicit_header_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            csrc = root / "csrc"
            h_b = _write(csrc, "sub/b.h", "#pragma once\n")
            h_a = _write(csrc, "a.hpp", "#pragma once\n")
            _write(csrc, "a.cpp", "int a() { return 0; }\n")
            outside = _write(root, "outside.h", "#pragma once\n")

            self.assertEqual(checker.discover_headers(csrc), [h_a, h_b])
            self.assertEqual(
                checker.resolve_explicit_headers([h_b, h_a, h_b], csrc),
                [h_a, h_b],
            )
            with self.assertRaises(ValueError):
                checker.resolve_explicit_headers([outside], csrc)
            with self.assertRaises(ValueError):
                checker.resolve_explicit_headers([csrc / "a.cpp"], csrc)

    def test_real_compiler_enforces_self_containment_guards_and_virtual_warnings(
        self,
    ) -> None:
        compiler = _find_cxx_compiler()
        self.assertIsNotNone(compiler, "No C++ compiler (c++/g++/clang++) on PATH")
        assert compiler is not None

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            csrc = root / "csrc"
            build = root / "build"
            build.mkdir()

            dummy_cpp = _write(csrc, "dummy.cpp", "int dummy() { return 0; }\n")
            _write(
                csrc,
                "good.h",
                "#pragma once\n#include <cstdint>\nstruct Good { std::int32_t value{0}; };\n",
            )
            _write(
                csrc,
                "nested/uses_good.h",
                '#pragma once\n#include "good.h"\ninline Good MakeGood() { return Good{1}; }\n',
            )
            (build / "compile_commands.json").write_text(
                json.dumps(
                    [
                        {
                            "directory": str(build),
                            "file": str(dummy_cpp),
                            "arguments": [
                                compiler,
                                "-std=c++20",
                                "-Wall",
                                "-Wextra",
                                "-Wnon-virtual-dtor",
                                "-Woverloaded-virtual",
                                "-Wshadow",
                                "-Werror",
                                f"-I{csrc}",
                                "-c",
                                str(dummy_cpp),
                                "-o",
                                "CMakeFiles/tokenspeed_scheduler_core.dir/dummy.cpp.o",
                            ],
                        }
                    ]
                ),
                encoding="utf-8",
            )

            def run_main(*extra_args: str) -> tuple[int, str, str]:
                out = io.StringIO()
                err = io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    rc = checker.main(
                        [
                            "--build-dir",
                            str(build),
                            "--csrc-root",
                            str(csrc),
                            "-j",
                            "2",
                            *extra_args,
                        ]
                    )
                return rc, out.getvalue(), err.getvalue()

            rc, stdout, stderr = run_main()
            self.assertEqual(rc, 0, msg=stderr)
            self.assertIn("Checked 2 headers", stdout)
            self.assertEqual(stderr, "")

            # Missing #include must fail standalone compilation.
            broken = _write(
                csrc,
                "broken_missing_include.h",
                "#pragma once\nstruct Broken { std::vector<int> values; };\n",
            )
            rc, _, stderr = run_main(str(broken))
            self.assertEqual(rc, 1)
            self.assertIn("FAIL broken_missing_include.h", stderr)
            broken.unlink()

            # Missing header guard must fail double-inclusion check.
            unguarded = _write(
                csrc,
                "unguarded.h",
                "#include <cstdint>\nstruct Unguarded { std::int32_t v{0}; };\n",
            )
            rc, _, stderr = run_main(str(unguarded))
            self.assertEqual(rc, 1)
            self.assertIn("FAIL unguarded.h", stderr)
            unguarded.unlink()

            # Non-virtual destructor on polymorphic base must fail under -Werror.
            bad_dtor = _write(
                csrc,
                "bad_non_virtual_dtor.h",
                "#pragma once\nclass BadBase { public: virtual void Run() {} };\n",
            )
            rc, _, stderr = run_main(str(bad_dtor))
            self.assertEqual(rc, 1)
            self.assertIn("FAIL bad_non_virtual_dtor.h", stderr)
            bad_dtor.unlink()

            # Hidden virtual overload must fail under -Werror.
            bad_overload = _write(
                csrc,
                "bad_overloaded_virtual.h",
                "#pragma once\n"
                "class Base { public: virtual ~Base() = default; virtual void Handle(int) {} };\n"
                "class Derived : public Base { public: void Handle(double) {} };\n",
            )
            rc, _, stderr = run_main(str(bad_overload))
            self.assertEqual(rc, 1)
            self.assertIn("FAIL bad_overloaded_virtual.h", stderr)
            bad_overload.unlink()

            # Shadowing declaration in a header must fail under -Wshadow -Werror.
            bad_shadow = _write(
                csrc,
                "bad_shadow.h",
                "#pragma once\n"
                "inline int BadShadow(int value) { int value_copy = value; { int value = 1; value_copy += value; } return value_copy; }\n",
            )
            rc, _, stderr = run_main(str(bad_shadow))
            self.assertEqual(rc, 1)
            self.assertIn("FAIL bad_shadow.h", stderr)
            bad_shadow.unlink()


if __name__ == "__main__":
    unittest.main()
