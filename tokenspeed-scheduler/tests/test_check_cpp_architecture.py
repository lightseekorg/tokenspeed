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


def test_allowed_layer_deps_is_strict_dag() -> None:
    # Verify ALLOWED_LAYER_DEPS contains no dependency cycles via DFS.
    deps = checker.ALLOWED_LAYER_DEPS
    state: dict[str, int] = {}  # 0/missing=unvisited, 1=visiting, 2=done

    def visit(node: str) -> None:
        state[node] = 1
        for nxt in deps[node]:
            assert nxt in deps, f"Unknown layer target {nxt} referenced by {node}"
            assert (
                state.get(nxt, 0) != 1
            ), f"Cycle detected in ALLOWED_LAYER_DEPS at {node} -> {nxt}"
            if state.get(nxt, 0) == 0:
                visit(nxt)
        state[node] = 2

    for layer in deps:
        if state.get(layer, 0) == 0:
            visit(layer)

    assert checker.classify_layer("scheduler/operations/forward.cpp") == "scheduler"
    assert (
        checker.classify_layer("scheduler/outside_events/pd.h")
        == "scheduler/outside_events"
    )


def test_layer_include_rejects_reverse_relative_unknown_and_matcher_boundary_edges(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "utils.h", "#pragma once\n")
    _write(tmp_path, "cache/core/cache_types.h", '#include "utils.h"\n')
    _write(
        tmp_path,
        "cache/core/bad_relative.h",
        '#include "../tier/peer.h"\n',
    )
    _write(
        tmp_path,
        "cache/prefix/boundary_tree.h",
        '#include "cache/core/cache_types.h"\n',
    )
    _write(
        tmp_path,
        "cache/prefix/prefix_matcher.h",
        '#include "boundary_tree.h"\n',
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
    _write(
        tmp_path,
        "new_layer/foo.h",
        '#include "utils.h"\n',
    )

    findings = checker.scan_csrc(tmp_path)
    keys = {f.baseline_key for f in findings}
    assert keys == {
        "layer-include|cache/core/bad_relative.h|cache/tier/peer.h",
        "layer-include|cache/prefix/prefix_matcher.h|cache/prefix/boundary_tree.h",
        "layer-include|cache/coordinator/cache_coordinator.cpp|cache/tier/peer.h",
        "layer-include|new_layer/foo.h|new_layer",
    }


def test_hand_rolled_ceil_div_flags_round_up_and_allows_non_ceil_divisions(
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
        + 'const char* msg = "(a + b - 1) / b";\n'
        + "int ok(int a, int b) { return CeilDiv(a, b); }\n"
        + "int ok_sub(int n, int g) { return (n - 1) / g; }\n"
        + "int ok_last_page(int offset, int length, int page_size) {\n"
        + "  return (offset + length - 1) / page_size;\n"
        + "}\n"
        + "int ok_call(int a, int b) { return foo(a + b - 1) / b; }\n"
        + "int ok_chained_div(int total, int a, int b) {\n"
        + "  return total / (a + b - 1) / b;\n"
        + "}\n"
        + "int ok_scaled_div(int scale, int a, int b) {\n"
        + "  return scale * (a + b - 1) / b;\n"
        + "}\n"
        + "int ok_sub_only_1(int page_size, int offset) {\n"
        + "  return (page_size - offset - 1) / page_size;\n"
        + "}\n"
        + "int ok_sub_only_2(int page_size, int offset) {\n"
        + "  return (page_size - 1 - offset) / page_size;\n"
        + "}\n"
        + "int ok_abs(int a, int b) { return std::abs(a + b - 1) / b; }\n"
        + "int ok_cast_chained_div(int total, int a, int b) {\n"
        + "  return total / static_cast<std::int64_t>(a + b - 1) / b;\n"
        + "}\n"
        + "int ok_cast_scaled_div(int scale, int a, int b) {\n"
        + "  return scale * std::int64_t(a + b - 1) / b;\n"
        + "}\n"
        + "int ok_grouped_minus_one(int a, int b) {\n"
        + "  return (a + (b - 1)) / (b - 1);\n"
        + "}\n"
        + "int ok_unparenthesized_shift(int n, int b, int shift) {\n"
        + "  return (n + b << shift - 1) / (b << shift);\n"
        + "}\n"
        + "std::int64_t ok_cast_grouping(std::int64_t n, int a, int b, int c) {\n"
        + "  return (n + std::int64_t(a + b) * c - 1) / (a + b * c);\n"
        + "}\n"
        + "std::int64_t ok_cast_shift_grouping(std::int64_t n, int a, int b, int c) {\n"
        + "  return (n + std::int64_t(a << b) * c - 1) / (a << b * c);\n"
        + "}\n"
        + "int ok_long_gap(int scale, int a, int b) {\n"
        + "  return scale *\n"
        + (" " * 140)
        + "\n"
        + "  (a + b - 1) / b;\n"
        + "}\n"
        + "int bad(int a, int b) { return (a + b - 1) / b; }\n"
        + "std::int64_t bad_cast(std::vector<int>& v, int g) {\n"
        + "  return (static_cast<std::int64_t>(v.size()) + g - 1) /\n"
        + "         g;\n"
        + "}\n"
        + "int bad_multiline(int a, int b) {\n"
        + "  return (foo(a, b) +\n"
        + "          b - 1) / b;\n"
        + "}\n"
        + "int bad_extra_parens(int a, int b) { return ((a + b - 1)) / b; }\n"
        + "int bad_paren_one(int a, int b) { return (a + b - (1)) / b; }\n"
        + "int bad_grouped_sum(int a, int b) { return ((a + b) - 1) / b; }\n"
        + "int bad_grouped_tail(int a, int b) { return (a + (b - 1)) / b; }\n"
        + "std::int64_t bad_cast_div(std::int64_t n, int g) {\n"
        + "  return (n + g - 1) / static_cast<std::int64_t>(g);\n"
        + "}\n"
        + "int bad_shift(int n, int shift) {\n"
        + "  return (n + (1 << shift) - 1) / (1 << shift);\n"
        + "}\n"
        + "int bad_cmp(int a, int b, int p) {\n"
        + "  return ((a < b ? a : b) + p - 1) / p;\n"
        + "}\n"
        + "int bad_dup_addend(int b) { return (b + b - 1) / b; }\n"
        + "int bad_commuted(int n, int p) { return (p + n - 1) / p; }\n"
        + "int bad_compound_div(int n, int payload, int header) {\n"
        + "  return (n + (payload + header) - 1) / (payload + header);\n"
        + "}\n"
        + "int bad_compound_sub_div(int n, int p) {\n"
        + "  return (n + (p - 1) - 1) / (p - 1);\n"
        + "}\n"
        + "std::int64_t bad_widened_prod(std::int64_t n, int a, std::vector<int>& b) {\n"
        + "  return (n + static_cast<std::int64_t>(a) * b.size() - 1) / (a * b.size());\n"
        + "}\n"
        + "std::int64_t bad_cast_shift_prod(std::int64_t n, int a, int b, int c) {\n"
        + "  return (n + std::int64_t(a << b) * c - 1) / ((a << b) * c);\n"
        + "}\n"
        + "int bad_template_div(int n, std::tuple<int> sizes) {\n"
        + "  return (n + std::get<0>(sizes) - 1) / std::get<0>(sizes);\n"
        + "}\n"
        + "std::size_t bad_nested_template(std::tuple<std::vector<int>>& data, std::size_t p) {\n"
        + "  return (std::get<std::vector<int>>(data).size() + p - 1) / p;\n"
        + "}\n"
        + "std::size_t bad_nested_template_div(std::size_t n, std::tuple<std::vector<int>>& data) {\n"
        + "  return (n + std::get<std::vector<int>>(data).size() - 1) / std::get<std::vector<int>>(data).size();\n"
        + "}\n"
        + "std::int64_t bad_ctor_cast(int a, int b) {\n"
        + "  return std::int64_t(a + b - 1) / b;\n"
        + "}\n"
        + "int bad_ternary_and_case(bool c, int a, int b) {\n"
        + "  switch (c?(a+b-1)/b:0) {\n"
        + "    case (a + b - 1) / b: return 1;\n"
        + "  }\n"
        + "  return 0;\n"
        + "}\n",
    )

    findings = checker.scan_csrc(tmp_path)
    assert [(f.rule, f.rel_path, f.line) for f in findings] == [
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 45),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 47),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 51),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 54),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 55),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 56),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 57),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 59),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 62),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 65),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 67),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 68),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 70),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 73),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 76),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 79),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 82),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 85),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 88),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 91),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 94),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 95),
    ]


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
        + "int b(int x, int y) { return (x + y - 1) / y; }\n",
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

    # main() succeeds and prints a tighten note even if baseline shrinks.
    baseline_path = tmp_path / "baseline.json"
    checker.write_baseline(baseline_path, baseline)
    assert (
        checker.main(["--csrc-root", str(tmp_path), "--baseline", str(baseline_path)])
        == 0
    )


def test_repository_csrc_passes_checked_in_baseline() -> None:
    assert checker.main([]) == 0
