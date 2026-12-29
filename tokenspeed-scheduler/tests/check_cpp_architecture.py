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

"""Check direct, quoted includes between scheduler C++ layers.

Resolve includes relative to the including file first, then to csrc. The
baseline counts existing violations by source and target. When removing a
dependency, run with --update-baseline and review the removed entries.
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

# Strict DAG of allowed cross-layer include edges. ``scheduler/operations/`` is
# classified into ``scheduler`` because its ``.cpp`` files define ``Scheduler``
# member functions directly.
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
            "scheduler/outside_events",
        }
    ),
}

INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"')


@dataclass(frozen=True)
class Finding:
    rel_path: str
    line: int
    target: str
    snippet: str
    guidance: str
    rule: str = "layer-include"

    @property
    def baseline_key(self) -> str:
        return f"{self.rule}|{self.rel_path}|{self.target}"


def classify_layer(rel_path: str) -> str:
    """Map a csrc-relative path to its architectural layer.

    Unlisted directories (including nested subdirectories under existing
    layers) return their directory path so they fail the registered-layer check
    instead of silently inheriting a parent layer's permissions.
    """
    if rel_path == "cache/cache_group.h":
        return "cache/group"
    parent = Path(rel_path).parent.as_posix()
    if parent == ".":
        return "root"
    if parent == "scheduler/operations":
        return "scheduler"
    if parent == "resource/allocator":
        return "resource"
    return parent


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


def resolve_quote_include(
    include_rel: str, src_path: Path, csrc_root: Path
) -> str | None:
    """Resolve a C++ quote include to a csrc-relative POSIX path, or None.

    Quote includes search the including file's directory first and then the
    include search root (``csrc_root``).
    """
    resolved_root = csrc_root.resolve()
    candidates = (src_path.parent / include_rel, resolved_root / include_rel)
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_file() and resolved.is_relative_to(resolved_root):
            return resolved.relative_to(resolved_root).as_posix()
    return None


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
        allowed = ALLOWED_LAYER_DEPS.get(src_layer)
        if allowed is None:
            findings.append(
                Finding(
                    rel_path=rel_path,
                    line=1,
                    target=src_layer,
                    snippet=raw_lines[0].strip() if raw_lines else "",
                    guidance=(
                        f"Layer '{src_layer}' is not registered in ALLOWED_LAYER_DEPS. "
                        "Add it to tokenspeed-scheduler/tests/check_cpp_architecture.py "
                        "with its allowed outgoing layer edges."
                    ),
                    rule="unregistered-layer",
                )
            )
        else:
            for lineno, (raw_line, code_line) in enumerate(
                zip(raw_lines, code_lines), start=1
            ):
                inc_match = INCLUDE_RE.match(code_line)
                if inc_match is None:
                    continue
                include_rel = resolve_quote_include(inc_match.group(1), path, csrc_root)
                if include_rel is None:
                    continue
                snippet = raw_line.strip()
                dst_layer = classify_layer(include_rel)
                if dst_layer != src_layer and dst_layer not in allowed:
                    allowed_list = ", ".join(sorted(allowed)) or "(none)"
                    findings.append(
                        Finding(
                            rel_path=rel_path,
                            line=lineno,
                            target=include_rel,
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

    return findings


def count_by_key(findings: list[Finding]) -> dict[str, int]:
    counts = Counter(f.baseline_key for f in findings)
    return dict(sorted(counts.items()))


def load_baseline(path: Path) -> dict[str, int]:
    if not path.is_file():
        raise FileNotFoundError(f"Baseline file not found: {path}")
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
        description="Check scheduler C++ include dependencies."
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
    unregistered = [f for f in findings if f.rule == "unregistered-layer"]
    edge_findings = [f for f in findings if f.rule != "unregistered-layer"]

    if unregistered:
        print(
            "tokenspeed-scheduler C++ architecture check failed "
            "(unregistered layers cannot be baselined):",
            file=sys.stderr,
        )
        for finding in unregistered:
            print(
                f"  [unregistered-layer] {finding.rel_path}:{finding.line}\n"
                f"    fix:  {finding.guidance}",
                file=sys.stderr,
            )
        return 1

    if args.update_baseline:
        previous = load_baseline(args.baseline) if args.baseline.is_file() else {}
        counts = count_by_key(edge_findings)
        write_baseline(args.baseline, counts)
        print(
            f"Updated {args.baseline} with {sum(counts.values())} findings "
            f"across {len(counts)} baseline keys."
        )
        for key in sorted(set(previous) | set(counts)):
            old_val = previous.get(key, 0)
            new_val = counts.get(key, 0)
            if old_val != new_val:
                print(f"  {key}: {old_val} -> {new_val}")
        return 0

    try:
        baseline = load_baseline(args.baseline)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    regressions, shrunk = evaluate(edge_findings, baseline)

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
                f"  [layer-include] {finding.rel_path}:{finding.line} "
                f"(count {actual} > baseline {allowed})\n"
                f"    code: {finding.snippet}\n"
                f"    fix:  {finding.guidance}",
                file=sys.stderr,
            )
        return 1

    if shrunk:
        script_rel = Path(__file__).resolve().relative_to(SCHEDULER_ROOT.parent)
        print(
            "tokenspeed-scheduler C++ architecture baseline has stale entries:",
            file=sys.stderr,
        )
        for key, (actual, allowed) in shrunk.items():
            print(
                f"  {key} (actual {actual} < baseline {allowed})",
                file=sys.stderr,
            )
        print(
            f"Run `python3 {script_rel} --update-baseline` and commit the "
            "tightened baseline.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
