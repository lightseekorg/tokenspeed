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


def test_layer_include_rejects_reverse_relative_and_matcher_boundary_edges(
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

    findings = checker.scan_csrc(tmp_path)
    keys = {f.baseline_key for f in findings}
    assert keys == {
        "layer-include|cache/core/bad_relative.h|cache/tier/peer.h",
        "layer-include|cache/prefix/prefix_matcher.h|cache/prefix/boundary_tree.h",
        "layer-include|cache/coordinator/cache_coordinator.cpp|cache/tier/peer.h",
    }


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
        + 'const char* msg = "(a + b - 1) / b";\n'
        + "int ok(int a, int b) { return CeilDiv(a, b); }\n"
        + "int ok_sub(int n, int g) { return (n - 1) / g; }\n"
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
        + "int bad_paren_one(int a, int b) { return (a + b - (1)) / b; }\n",
    )

    findings = checker.scan_csrc(tmp_path)
    assert [(f.rule, f.rel_path, f.line) for f in findings] == [
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 5),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 7),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 11),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 14),
        ("hand-rolled-ceil-div", "scheduler/foo.cpp", 15),
    ]


def test_pointer_unordered_iteration_handles_templates_aliases_nested_and_views(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "cache/coordinator/sample.cpp",
        "struct Holder {\n"
        + "  void run(const std::unordered_set<const Node*>& ref_set) {\n"
        + "    std::unordered_map<int, Node*> value_ptr_only;\n"
        + "    for (const auto& [id, node] : value_ptr_only) {}\n"
        + "    std::unordered_map<const Node*, std::vector<int>> nested_val;\n"
        + "    for (int x : nested_val[nullptr]) {}\n"
        + "    for (const auto& [n, vec] : nested_val) {}\n"
        + "    for (const auto* n : std::views::keys(nested_val)) {}\n"
        + "    for (const auto& v : nested_val | std::views::values) {}\n"
        + "    for (const auto* n : this->member_map_) {}\n"
        + "    for (const auto* n : ref_set) {}\n"
        + "    using PtrMap = std::unordered_map<const Node*, int>;\n"
        + "    PtrMap alias_map;\n"
        + "    for (const auto& [n, c] : alias_map) {}\n"
        + "    for (const Node* n : aged_[0][1]) {}\n"
        + "    for (auto& row : aged_) {\n"
        + "      for (auto& cell : row) {\n"
        + "        cell.clear();\n"
        + "      }\n"
        + "    }\n"
        + "    // ORDER_INDEPENDENT: commutative count\n"
        + "    for (const auto& [n, c] : alias_map) {}\n"
        + "  }\n"
        + "  void vec_scope() {\n"
        + "    std::array<std::vector<Node*>, 4> levels;\n"
        + "    for (auto& level : levels) {\n"
        + "      for (Node* n : level) {}\n"
        + "    }\n"
        + "  }\n"
        + "  void set_scope() {\n"
        + "    std::array<std::unordered_set<const Node*>, 4> levels;\n"
        + "    for (auto& level : levels) {\n"
        + "      for (const auto* n : level) {}\n"
        + "    }\n"
        + "  }\n"
        + "  std::unordered_map<const Node*, int> member_map_;\n"
        + "  std::array<std::array<std::unordered_set<const Node*>, 4>, 2> aged_;\n"
        + "};\n",
    )

    findings = checker.scan_csrc(tmp_path)
    assert [(f.rule, f.symbol, f.line) for f in findings] == [
        ("pointer-unordered-iteration", "nested_val", 7),
        ("pointer-unordered-iteration", "nested_val", 8),
        ("pointer-unordered-iteration", "nested_val", 9),
        ("pointer-unordered-iteration", "member_map_", 10),
        ("pointer-unordered-iteration", "ref_set", 11),
        ("pointer-unordered-iteration", "alias_map", 14),
        ("pointer-unordered-iteration", "aged_", 15),
        ("pointer-unordered-iteration", "level", 33),
    ]


def test_request_mutable_escape_distinguishes_const_multiline_and_scopes(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "fsm/events.cpp",
        "void f(Request* r) {\n"
        + "  auto* a = r->GetIf<Submitted>();\n"
        + "  auto* p = r->AdmissionResourcesPtr();\n"
        + "}\n",
    )
    _write(
        tmp_path,
        "scheduler/foo.cpp",
        "void read_only(const Request* r, const Request& ref) {\n"
        + "  auto* ok_const_ptr_recv = r->GetIf<Submitted>();\n"
        + "  auto* ok_const_ref_recv = ref.AdmissionResourcesPtr();\n"
        + "}\n"
        + "void mixed(Request* r) {\n"
        + "  const auto* ok1 = r->GetIf<Submitted>();\n"
        + "  const fsm::Submitted* ok2 = r->GetIf<fsm::Submitted>();\n"
        + "  const auto* ok3 =\n"
        + "      r->GetIf<Submitted>();\n"
        + "  const auto* ok4 = r->AdmissionResourcesPtr();\n"
        + "  const bool ok5 =\n"
        + "      r->GetIf<Submitted>()->admission.age >= 2;\n"
        + "  const auto bad_top_const = r->GetIf<Submitted>();\n"
        + "  const auto bad_top_const_adm = r->AdmissionResourcesPtr();\n"
        + "  auto* bad1 = r->GetIf<Submitted>();\n"
        + "  auto* bad2 = r->AdmissionResourcesPtr();\n"
        + "  r->GetIf<Submitted>()->flag = true;\n"
        + "}\n",
    )

    findings = checker.scan_csrc(tmp_path)
    keys = [(f.rule, f.rel_path, f.symbol, f.line) for f in findings]
    assert keys == [
        ("request-mutable-escape", "scheduler/foo.cpp", "GetIf-non-const", 13),
        (
            "request-mutable-escape",
            "scheduler/foo.cpp",
            "AdmissionResourcesPtr",
            14,
        ),
        ("request-mutable-escape", "scheduler/foo.cpp", "GetIf-non-const", 15),
        (
            "request-mutable-escape",
            "scheduler/foo.cpp",
            "AdmissionResourcesPtr",
            16,
        ),
        ("request-mutable-escape", "scheduler/foo.cpp", "GetIf-non-const", 17),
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


def test_repository_csrc_passes_checked_in_baseline() -> None:
    assert checker.main([]) == 0
