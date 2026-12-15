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

"""Deterministic C++ architecture and anti-pattern checks for tokenspeed-scheduler.

Checks enforced on ``tokenspeed-scheduler/csrc``:
1. ``layer-include``: enforces the unidirectional layer DAG across ``csrc/``
   and keeps ``prefix_matcher.h`` independent of ``boundary_tree.h``.
2. ``hand-rolled-ceil-div``: rejects ``(a + b - 1) / b`` outside ``utils.h``
   in favor of overflow-safe ``CeilDiv``.
3. ``pointer-unordered-iteration``: rejects range-for iteration over
   pointer-keyed ``unordered_map`` / ``unordered_set`` unless justified with
   an ``ORDER_INDEPENDENT:`` comment (protects mirrored-rank determinism).
4. ``request-mutable-escape``: ratchets non-const ``GetIf<...>`` and
   ``AdmissionResourcesPtr()`` outside ``request.h`` and ``fsm/``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

SCHEDULER_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSRC_ROOT = SCHEDULER_ROOT / "csrc"
DEFAULT_BASELINE_PATH = (
    Path(__file__).resolve().with_name("cpp_architecture_baseline.json")
)

CPP_SUFFIXES = frozenset({".h", ".hpp", ".cc", ".cpp"})

ALLOWED_LAYER_DEPS: dict[str, frozenset[str]] = {
    "root": frozenset(),
    "core": frozenset({"root"}),
    "resource": frozenset({"core", "root"}),
    "cache/core": frozenset({"core", "root"}),
    "cache/prefix": frozenset({"cache/core", "core", "root"}),
    "cache/allocator": frozenset({"cache/core", "cache/prefix", "core", "root"}),
    "cache/group": frozenset(
        {"cache/allocator", "cache/core", "cache/prefix", "core", "root"}
    ),
    "cache/coordinator": frozenset(
        {
            "cache/allocator",
            "cache/core",
            "cache/group",
            "cache/prefix",
            "core",
            "root",
        }
    ),
    "cache/tier": frozenset(
        {
            "cache/allocator",
            "cache/coordinator",
            "cache/core",
            "cache/group",
            "cache/prefix",
            "core",
            "resource",
            "root",
        }
    ),
    "fsm": frozenset(
        {
            "cache/allocator",
            "cache/coordinator",
            "cache/core",
            "cache/group",
            "cache/prefix",
            "cache/tier",
            "core",
            "resource",
            "root",
        }
    ),
    "scheduler/outside_events": frozenset({"cache/core", "cache/tier", "core", "root"}),
    "scheduler": frozenset(
        {
            "cache/allocator",
            "cache/coordinator",
            "cache/core",
            "cache/group",
            "cache/prefix",
            "cache/tier",
            "core",
            "fsm",
            "resource",
            "root",
            "scheduler/operations",
            "scheduler/outside_events",
        }
    ),
    "scheduler/operations": frozenset(
        {
            "cache/allocator",
            "cache/coordinator",
            "cache/core",
            "cache/group",
            "cache/prefix",
            "cache/tier",
            "core",
            "fsm",
            "resource",
            "root",
            "scheduler",
            "scheduler/outside_events",
        }
    ),
}

INCLUDE_RE = re.compile(r'^\s*#include\s+"([^"]+)"')
CEIL_DIV_MINUS_ONE_RE = re.compile(r"(?<!-)-\s*1(?:[uUlL]*)\s*$")
PTR_UNORDERED_DECL_RE = re.compile(
    r"\b(?:std::(?:pmr::)?)?unordered_(?:map|set)\s*<[^;>]*\*[^;>]*>\s+"
    r"([A-Za-z_][A-Za-z0-9_]*)"
)
ADMISSION_PTR_RE = re.compile(r"\bAdmissionResourcesPtr\s*\(")
GET_IF_RE = re.compile(r"\bGetIf\s*<")
CONST_PREFIX_RE = re.compile(r"\bconst\b")


@dataclass(frozen=True)
class Finding:
    rule: str
    rel_path: str
    line: int
    symbol: str
    snippet: str
    guidance: str

    @property
    def baseline_key(self) -> str:
        return f"{self.rule}|{self.rel_path}|{self.symbol}"


def classify_layer(rel_path: str) -> str:
    """Map a csrc-relative path to its architectural layer."""
    parts = Path(rel_path).parts
    if len(parts) == 1:
        return "root"
    if parts[0] == "cache":
        if len(parts) == 2:
            return "cache/group"
        return f"cache/{parts[1]}"
    if parts[0] == "scheduler" and len(parts) > 2:
        return f"scheduler/{parts[1]}"
    return parts[0]


def strip_line_comments(lines: list[str]) -> list[str]:
    """Return code-only text per line with // and /* */ comments blanked out."""
    code_lines: list[str] = []
    in_block = False
    for line in lines:
        out: list[str] = []
        i = 0
        n = len(line)
        in_string = False
        while i < n:
            if in_block:
                if i + 1 < n and line[i : i + 2] == "*/":
                    in_block = False
                    i += 2
                else:
                    i += 1
                continue
            ch = line[i]
            if in_string:
                out.append(ch)
                if ch == "\\" and i + 1 < n:
                    out.append(line[i + 1])
                    i += 2
                    continue
                if ch == '"':
                    in_string = False
                i += 1
                continue
            if ch == '"':
                in_string = True
                out.append(ch)
                i += 1
                continue
            if i + 1 < n and line[i : i + 2] == "//":
                break
            if i + 1 < n and line[i : i + 2] == "/*":
                in_block = True
                i += 2
                continue
            out.append(ch)
            i += 1
        code_lines.append("".join(out))
    return code_lines


def find_hand_rolled_ceil_div_lines(code_text: str) -> list[int]:
    """Return 1-based line numbers of hand-rolled ``(a + b - 1) / b`` expressions.

    Uses a balanced-parenthesis scan so nested calls/casts such as
    ``(static_cast<std::int64_t>(n) + grain - 1) / grain`` and multi-line
    formatted expressions are caught without regex backtracking.
    """
    matched_lines: list[int] = []
    # Each entry: [open_index, open_line, has_top_level_plus, is_single_expr]
    stack: list[list[int | bool]] = []
    line = 1
    i = 0
    n = len(code_text)
    in_string = False
    in_char = False

    while i < n:
        ch = code_text[i]
        if ch == "\n":
            line += 1
            in_string = False
            in_char = False
            i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                if code_text[i + 1] == "\n":
                    line += 1
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if in_char:
            if ch == "\\" and i + 1 < n:
                if code_text[i + 1] == "\n":
                    line += 1
                i += 2
                continue
            if ch == "'":
                in_char = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            i += 1
            continue
        if ch == "'":
            prev_ch = code_text[i - 1] if i > 0 else ""
            # Ignore C++14 digit separators such as 1'000'000.
            if not (prev_ch.isalnum() or prev_ch == "_"):
                in_char = True
            i += 1
            continue

        if ch == "(":
            stack.append([i, line, False, True])
        elif ch in {",", ";"} and stack:
            stack[-1][3] = False
        elif ch == "+" and stack:
            prev_ch = code_text[i - 1] if i > 0 else ""
            next_ch = code_text[i + 1] if i + 1 < n else ""
            if prev_ch != "+" and next_ch not in {"+", "="}:
                stack[-1][2] = True
        elif ch == ")" and stack:
            open_idx, open_line, has_plus, is_single_expr = stack.pop()
            if has_plus and is_single_expr:
                inner = code_text[int(open_idx) + 1 : i]
                if CEIL_DIV_MINUS_ONE_RE.search(inner):
                    j = i + 1
                    while j < n and code_text[j].isspace():
                        j += 1
                    if j < n and code_text[j] == "/":
                        matched_lines.append(int(open_line))
        i += 1

    return matched_lines


def _is_non_const_get_if(code_line: str) -> bool:
    match = GET_IF_RE.search(code_line)
    if match is None:
        return False
    prefix = code_line[: match.start()]
    return CONST_PREFIX_RE.search(prefix) is None


def scan_csrc(csrc_root: Path) -> list[Finding]:
    """Scan all C++ sources under ``csrc_root`` and return deterministic findings."""
    findings: list[Finding] = []
    files = sorted(
        path
        for path in csrc_root.rglob("*")
        if path.is_file() and path.suffix in CPP_SUFFIXES
    )
    for path in files:
        rel_path = path.relative_to(csrc_root).as_posix()
        src_layer = classify_layer(rel_path)
        raw_lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        code_lines = strip_line_comments(raw_lines)
        code_text = "\n".join(code_lines)

        ptr_unordered_vars = sorted(set(PTR_UNORDERED_DECL_RE.findall(code_text)))
        ptr_iter_patterns = [
            (
                var,
                re.compile(rf"\bfor\s*\([^)]*:\s*\*?{re.escape(var)}\b"),
            )
            for var in ptr_unordered_vars
        ]

        # Rule 2: forbid hand-rolled (a + b - 1) / b outside utils.h.
        if rel_path != "utils.h":
            for ceil_lineno in find_hand_rolled_ceil_div_lines(code_text):
                findings.append(
                    Finding(
                        rule="hand-rolled-ceil-div",
                        rel_path=rel_path,
                        line=ceil_lineno,
                        symbol="ceil-div",
                        snippet=raw_lines[ceil_lineno - 1].strip(),
                        guidance=(
                            "Do not hand-write `(a + b - 1) / b`, which can overflow "
                            "near INT32_MAX / INT64_MAX. Use `CeilDiv(a, b)` from "
                            "csrc/utils.h."
                        ),
                    )
                )

        for lineno, (raw_line, code_line) in enumerate(
            zip(raw_lines, code_lines), start=1
        ):
            snippet = raw_line.strip()

            # Rule 1: unidirectional layer include graph + BoundaryTree match guard.
            inc_match = INCLUDE_RE.match(code_line)
            if inc_match is not None:
                include_rel = inc_match.group(1)
                if (csrc_root / include_rel).is_file():
                    if (
                        rel_path == "cache/prefix/prefix_matcher.h"
                        and include_rel == "cache/prefix/boundary_tree.h"
                    ):
                        findings.append(
                            Finding(
                                rule="layer-include",
                                rel_path=rel_path,
                                line=lineno,
                                symbol=include_rel,
                                snippet=snippet,
                                guidance=(
                                    "Prefix matching must never read BoundaryTree "
                                    "(see csrc/cache/prefix/boundary_tree.h). "
                                    "Query the flat PrefixCacheIndex instead."
                                ),
                            )
                        )
                    else:
                        dst_layer = classify_layer(include_rel)
                        allowed = ALLOWED_LAYER_DEPS.get(src_layer)
                        if (
                            dst_layer != src_layer
                            and allowed is not None
                            and dst_layer not in allowed
                        ):
                            allowed_list = ", ".join(sorted(allowed)) or "(none)"
                            findings.append(
                                Finding(
                                    rule="layer-include",
                                    rel_path=rel_path,
                                    line=lineno,
                                    symbol=include_rel,
                                    snippet=snippet,
                                    guidance=(
                                        f"Layer '{src_layer}' may not depend on "
                                        f"'{dst_layer}' (allowed: {allowed_list}). "
                                        "Move shared pure types/constants down to "
                                        "cache/core/ or core/, or invert control via "
                                        "an explicit interface."
                                    ),
                                )
                            )

            # Rule 3: guard range-for over pointer-keyed unordered containers.
            for var, iter_re in ptr_iter_patterns:
                if iter_re.search(code_line):
                    prev_raw = raw_lines[lineno - 2] if lineno >= 2 else ""
                    if (
                        "ORDER_INDEPENDENT:" not in raw_line
                        and "ORDER_INDEPENDENT:" not in prev_raw
                    ):
                        findings.append(
                            Finding(
                                rule="pointer-unordered-iteration",
                                rel_path=rel_path,
                                line=lineno,
                                symbol=var,
                                snippet=snippet,
                                guidance=(
                                    f"Iterating over pointer-keyed unordered "
                                    f"container '{var}' depends on heap address order "
                                    "and can diverge across mirrored ranks. Iterate an "
                                    "insertion-ordered container or document why order "
                                    "cannot affect outcomes with "
                                    "`// ORDER_INDEPENDENT: <reason>`."
                                ),
                            )
                        )

            # Rule 4: ratchet mutable Request backdoors outside request.h and fsm/.
            if rel_path != "scheduler/request.h" and not rel_path.startswith("fsm/"):
                if ADMISSION_PTR_RE.search(code_line):
                    findings.append(
                        Finding(
                            rule="request-mutable-escape",
                            rel_path=rel_path,
                            line=lineno,
                            symbol="AdmissionResourcesPtr",
                            snippet=snippet,
                            guidance=(
                                "Avoid mutating Request resources through "
                                "`AdmissionResourcesPtr()` outside csrc/fsm/. Express "
                                "state transitions as explicit FSM events via "
                                "`request.Apply(...)`."
                            ),
                        )
                    )
                if _is_non_const_get_if(code_line):
                    findings.append(
                        Finding(
                            rule="request-mutable-escape",
                            rel_path=rel_path,
                            line=lineno,
                            symbol="GetIf-non-const",
                            snippet=snippet,
                            guidance=(
                                "Avoid non-const `GetIf<State>()` outside csrc/fsm/. "
                                "Bind to `const auto*` for read-only inspection, or "
                                "route mutations through an explicit FSM event via "
                                "`request.Apply(...)`."
                            ),
                        )
                    )

    return findings


def count_by_key(findings: list[Finding]) -> dict[str, int]:
    counts = Counter(f.baseline_key for f in findings)
    return dict(sorted(counts.items()))


def load_baseline(path: Path) -> dict[str, int]:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Baseline file {path} must contain a JSON object")
    return {str(k): int(v) for k, v in raw.items()}


def write_baseline(path: Path, counts: dict[str, int]) -> None:
    path.write_text(
        json.dumps(counts, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def evaluate(
    findings: list[Finding], baseline: dict[str, int]
) -> tuple[list[Finding], dict[str, tuple[int, int]]]:
    """Compare findings against a ratchet baseline.

    Returns ``(regressions, shrunk_entries)`` where ``regressions`` lists all
    findings whose baseline key exceeded its allowed count, and
    ``shrunk_entries`` maps keys whose count dropped below baseline to
    ``(actual, allowed)``.
    """
    actual_counts = count_by_key(findings)
    exceeded_keys = {
        key for key, actual in actual_counts.items() if actual > baseline.get(key, 0)
    }
    regressions = [f for f in findings if f.baseline_key in exceeded_keys]
    shrunk: dict[str, tuple[int, int]] = {}
    for key, allowed in sorted(baseline.items()):
        actual = actual_counts.get(key, 0)
        if actual < allowed:
            shrunk[key] = (actual, allowed)
    return regressions, shrunk


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check tokenspeed-scheduler C++ architecture invariants."
    )
    parser.add_argument(
        "--csrc-root",
        type=Path,
        default=DEFAULT_CSRC_ROOT,
        help="Path to tokenspeed-scheduler/csrc directory.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=DEFAULT_BASELINE_PATH,
        help="Path to JSON ratchet baseline file.",
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Overwrite the baseline file with current findings.",
    )
    args = parser.parse_args(argv)

    findings = scan_csrc(args.csrc_root)
    if args.update_baseline:
        counts = count_by_key(findings)
        write_baseline(args.baseline, counts)
        print(
            f"Updated {args.baseline} with {sum(counts.values())} findings "
            f"across {len(counts)} baseline keys."
        )
        return 0

    baseline = load_baseline(args.baseline)
    regressions, shrunk = evaluate(findings, baseline)

    if regressions:
        actual_counts = count_by_key(regressions)
        print(
            "tokenspeed-scheduler C++ architecture check failed:",
            file=sys.stderr,
        )
        for finding in regressions:
            allowed = baseline.get(finding.baseline_key, 0)
            actual = actual_counts[finding.baseline_key]
            print(
                f"  [{finding.rule}] {finding.rel_path}:{finding.line} "
                f"(count {actual} > baseline {allowed})\n"
                f"    code: {finding.snippet}\n"
                f"    fix:  {finding.guidance}",
                file=sys.stderr,
            )
        return 1

    if shrunk:
        print(
            f"Note: {len(shrunk)} architecture baseline entries improved. "
            f"Run `python3 {Path(__file__).relative_to(SCHEDULER_ROOT.parent)} "
            "--update-baseline` to tighten the ratchet.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
