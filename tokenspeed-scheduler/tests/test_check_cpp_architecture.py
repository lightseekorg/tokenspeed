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
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().with_name("check_cpp_architecture.py")


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_cpp_architecture", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


checker = _load_checker()


def _write(root: Path, rel_path: str, content: str) -> None:
    target = root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def test_layer_include_rejects_reverse_and_matcher_boundary_edges(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "utils.h", "#pragma once\n")
    _write(tmp_path, "cache/core/cache_types.h", '#include "utils.h"\n')
    _write(
        tmp_path,
        "cache/prefix/boundary_tree.h",
        '#include "cache/core/cache_types.h"\n',
    )
    _write(
        tmp_path,
        "cache/prefix/prefix_matcher.h",
        '#include "cache/prefix/boundary_tree.h"\n',
    )
    _write(
        tmp_path,
        "cache/tier/peer.h",
        '#include "cache/core/cache_types.h"\n',
    )
    _write(
        tmp_path,
        "cache/coordinator/cache_coordinator.cpp",
        '#include "cache/tier/peer.h"\n',
    )

    findings = checker.scan_csrc(tmp_path)
    keys = {f.baseline_key for f in findings}
    assert (
        "layer-include|cache/prefix/prefix_matcher.h|cache/prefix/boundary_tree.h"
        in keys
    )
    assert (
        "layer-include|cache/coordinator/cache_coordinator.cpp|cache/tier/peer.h"
        in keys
    )
    assert len(findings) == 2


def test_hand_rolled_ceil_div_flags_code_only_and_allows_utils(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "utils.h",
        "constexpr int CeilDiv(int a, int b) { return (a + b - 1) / b; }\n",
    )
    _write(
        tmp_path,
        "scheduler/foo.cpp",
        "// comment: (a + b - 1) / b is unsafe\n"
        'const char* msg = "(a + b - 1) / b";\n'
        "int ok(int a, int b) { return CeilDiv(a, b); }\n"
        "int ok_sub(int n, int g) { return (n - 1) / g; }\n"
        "int bad(int a, int b) { return (a + b - 1) / b; }\n"
        "std::int64_t bad_cast(std::vector<int>& v, int g) {\n"
        "  return (static_cast<std::int64_t>(v.size()) + g - 1) /\n"
        "         g;\n"
        "}\n"
        "int bad_multiline(int a, int b) {\n"
        "  return (foo(a, b) +\n"
        "          b - 1) / b;\n"
        "}\n",
    )

    findings = checker.scan_csrc(tmp_path)
    assert [(f.rule, f.rel_path, f.line) for f in findings] == [
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 5),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 7),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 11),
    ]


def test_pointer_unordered_iteration_requires_order_independent_marker(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "cache/coordinator/sample.cpp",
        "void f() {\n"
        "  std::unordered_set<const Node*> unannotated;\n"
        "  for (const auto* n : unannotated) {}\n"
        "  std::unordered_map<const Node*, int> annotated;\n"
        "  // ORDER_INDEPENDENT: accumulates commutative count\n"
        "  for (const auto& [n, c] : annotated) {}\n"
        "}\n",
    )

    findings = checker.scan_csrc(tmp_path)
    assert len(findings) == 1
    assert findings[0].rule == "pointer-unordered-iteration"
    assert findings[0].symbol == "unannotated"
    assert findings[0].line == 3


def test_request_mutable_escape_distinguishes_const_and_fsm(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "fsm/events.cpp",
        "void f(Request* r) {\n"
        "  auto* a = r->GetIf<Submitted>();\n"
        "  auto* p = r->AdmissionResourcesPtr();\n"
        "}\n",
    )
    _write(
        tmp_path,
        "scheduler/foo.cpp",
        "void f(Request* r) {\n"
        "  const auto* ok1 = r->GetIf<Submitted>();\n"
        "  const fsm::Submitted* ok2 = r->GetIf<fsm::Submitted>();\n"
        "  auto* bad1 = r->GetIf<Submitted>();\n"
        "  auto* bad2 = r->AdmissionResourcesPtr();\n"
        "}\n",
    )

    findings = checker.scan_csrc(tmp_path)
    keys = {(f.rule, f.rel_path, f.symbol, f.line) for f in findings}
    assert keys == {
        ("request-mutable-escape", "scheduler/foo.cpp", "GetIf-non-const", 4),
        (
            "request-mutable-escape",
            "scheduler/foo.cpp",
            "AdmissionResourcesPtr",
            5,
        ),
    }


def test_ratchet_allows_baseline_catches_regressions_and_reports_shrink(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "scheduler/foo.cpp",
        "int a(int x, int y) { return (x + y - 1) / y; }\n",
    )
    findings = checker.scan_csrc(tmp_path)
    baseline = checker.count_by_key(findings)

    regressions, shrunk = checker.evaluate(findings, baseline)
    assert regressions == []
    assert shrunk == {}

    # Adding a second violation exceeds the baseline and fails.
    _write(
        tmp_path,
        "scheduler/foo.cpp",
        "int a(int x, int y) { return (x + y - 1) / y; }\n"
        "int b(int x, int y) { return (x + y - 1) / y; }\n",
    )
    regressions, shrunk = checker.evaluate(checker.scan_csrc(tmp_path), baseline)
    assert len(regressions) == 2
    assert shrunk == {}

    # Fixing the violation reports a shrink so the ratchet can be tightened.
    _write(
        tmp_path,
        "scheduler/foo.cpp",
        "int a(int x, int y) { return CeilDiv(x, y); }\n",
    )
    regressions, shrunk = checker.evaluate(checker.scan_csrc(tmp_path), baseline)
    assert regressions == []
    assert shrunk == {"hand-rolled-ceil-div|scheduler/foo.cpp|ceil-div": (0, 1)}


def test_repository_csrc_passes_checked_in_baseline() -> None:
    assert checker.main([]) == 0
