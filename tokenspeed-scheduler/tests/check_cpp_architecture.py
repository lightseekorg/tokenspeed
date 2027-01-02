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

"""Check quoted includes in scheduler C++ sources.

Enforces the cross-layer include DAG (direct edges) plus declarative file-level
forbidden-include rules (evaluated over transitive quoted includes, with
ratcheted source-target allowlist entries). Resolve includes relative to the
including file first, then to csrc. The baseline counts existing layer
violations by source and target; unregistered layers, forbidden-include rules,
and stale allowlist entries cannot be baselined. When removing a baselined
dependency, run with --update-baseline and review the removed entries.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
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
    "cache/store": frozenset(
        {
            "cache/allocator",
            "cache/core",
            "cache/group",
            "cache/prefix",
            "core",
            "root",
        }
    ),
    "cache/coordinator": frozenset(
        {
            "cache/allocator",
            "cache/core",
            "cache/group",
            "cache/prefix",
            "cache/store",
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
            "cache/store",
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
            "cache/store",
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
            "cache/store",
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


def matches_glob(rel_path: str, pattern: str) -> bool:
    """Match a csrc-relative POSIX path against a segment-aware glob pattern.

    ``*`` and ``?`` match within a single path segment (never across ``/``),
    while ``**`` matches zero or more complete path segments.
    """
    path_parts = rel_path.split("/")
    pat_parts = pattern.split("/")

    def _match(pi: int, qi: int) -> bool:
        while qi < len(pat_parts):
            if pat_parts[qi] == "**":
                while qi + 1 < len(pat_parts) and pat_parts[qi + 1] == "**":
                    qi += 1
                if qi == len(pat_parts) - 1:
                    return True
                return any(
                    _match(next_pi, qi + 1)
                    for next_pi in range(pi, len(path_parts) + 1)
                )
            if pi >= len(path_parts) or not fnmatchcase(path_parts[pi], pat_parts[qi]):
                return False
            pi += 1
            qi += 1
        return pi == len(path_parts)

    return _match(0, 0)


@dataclass(frozen=True)
class ForbiddenIncludeRule:
    """Declarative file-level ban on direct or transitive quoted includes.

    Patterns use csrc-relative POSIX paths matched via :func:`matches_glob`.
    Transitive walks follow quoted includes across scanned C++ files
    (``.h``, ``.hpp``, ``.cc``, ``.cpp``).
    ``allowlist`` names exact ``(source_rel, direct_target_rel)`` include pairs
    exempt from the rule (traversal stops at an allowlisted direct include and
    also skips that target if reached by another path from the same source,
    while any other source including either file is still checked). Every
    allowlist pair must match a live direct include in the scanned tree; stale
    entries fail the check.
    """

    name: str
    source_globs: tuple[str, ...]
    forbidden_target_globs: tuple[str, ...]
    guidance: str
    allowlist: frozenset[tuple[str, str]] = frozenset()

    def matches_source(self, rel_path: str) -> bool:
        return any(matches_glob(rel_path, pat) for pat in self.source_globs)

    def matches_target(self, include_rel: str) -> bool:
        return any(
            matches_glob(include_rel, pat) for pat in self.forbidden_target_globs
        )


# Declarative file-level bans for boundaries finer than the directory layer DAG.
# Add new rules once main satisfies them; violations and stale allowlist entries
# cannot be baselined.
FORBIDDEN_INCLUDE_RULES: tuple[ForbiddenIncludeRule, ...] = (
    ForbiddenIncludeRule(
        name="tier-headers-no-coordinator",
        source_globs=("cache/tier/**/*.h", "cache/tier/**/*.hpp"),
        forbidden_target_globs=(
            "cache/coordinator/cache_coordinator.h",
            "cache/coordinator/storage_queries.h",
        ),
        # shared_l2_pool.h owns CacheCoordinator by value.
        allowlist=frozenset(
            {
                (
                    "cache/tier/shared_l2_pool.h",
                    "cache/coordinator/cache_coordinator.h",
                ),
            }
        ),
        guidance=(
            "Headers under cache/tier/ must not include (directly or "
            "transitively) cache/coordinator/cache_coordinator.h or "
            "cache/coordinator/storage_queries.h. Forward-declare "
            "CacheCoordinator or include narrow coordinator value headers "
            "instead, and keep full includes in the .cpp file."
        ),
    ),
    ForbiddenIncludeRule(
        name="prefix-no-gds",
        source_globs=("cache/prefix/**",),
        forbidden_target_globs=("**/gds_*",),
        guidance=(
            "Files under cache/prefix/ must remain policy-neutral and must not "
            "include (directly or transitively) any gds_* header. Route prefix "
            "mutations through neutral interfaces such as "
            "cache/prefix/prefix_mutation.h."
        ),
    ),
)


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


def is_non_baselineable(finding: Finding) -> bool:
    return finding.rule == "unregistered-layer" or finding.rule.startswith(
        ("forbidden-include:", "stale-allowlist:")
    )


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


def _check_forbidden_rules(
    direct_includes: dict[str, list[tuple[int, str, str]]],
    forbidden_rules: Sequence[ForbiddenIncludeRule],
) -> list[Finding]:
    """Evaluate file-level forbidden-include rules over transitive include edges."""
    findings: list[Finding] = []
    for rule in forbidden_rules:
        used_allowlist: set[tuple[str, str]] = set()
        for rel_path, edges in direct_includes.items():
            if not rule.matches_source(rel_path):
                continue
            # Check direct edges first (recording exact allowlist usage), then
            # BFS non-allowlisted edges for transitive violations.
            seen_targets: set[str] = set()
            bfs_queue: deque[tuple[str, int, str, tuple[str, ...]]] = deque()
            visited: set[str] = {rel_path}
            for lineno, include_rel, snippet in edges:
                if (rel_path, include_rel) in rule.allowlist and rule.matches_target(
                    include_rel
                ):
                    used_allowlist.add((rel_path, include_rel))
                    seen_targets.add(include_rel)
                    visited.add(include_rel)
                    continue
                if rule.matches_target(include_rel):
                    findings.append(
                        Finding(
                            rel_path=rel_path,
                            line=lineno,
                            target=include_rel,
                            snippet=snippet,
                            guidance=rule.guidance,
                            rule=f"forbidden-include:{rule.name}",
                        )
                    )
                    seen_targets.add(include_rel)
                    continue
                if include_rel not in visited:
                    visited.add(include_rel)
                    bfs_queue.append(
                        (include_rel, lineno, snippet, (rel_path, include_rel))
                    )
            while bfs_queue:
                cur, origin_line, origin_snippet, chain = bfs_queue.popleft()
                for _, next_rel, _ in direct_includes.get(cur, ()):
                    if next_rel in seen_targets:
                        continue
                    if rule.matches_target(next_rel):
                        via = " -> ".join((*chain, next_rel))
                        findings.append(
                            Finding(
                                rel_path=rel_path,
                                line=origin_line,
                                target=next_rel,
                                snippet=f"{origin_snippet} (via {via})",
                                guidance=rule.guidance,
                                rule=f"forbidden-include:{rule.name}",
                            )
                        )
                        seen_targets.add(next_rel)
                    elif next_rel not in visited:
                        visited.add(next_rel)
                        bfs_queue.append(
                            (next_rel, origin_line, origin_snippet, (*chain, next_rel))
                        )
        for src, dst in sorted(rule.allowlist - used_allowlist):
            findings.append(
                Finding(
                    rel_path=src,
                    line=1,
                    target=dst,
                    snippet="",
                    guidance=(
                        f"Allowlist entry ({src!r}, {dst!r}) for rule "
                        f"'{rule.name}' is stale (no matching direct "
                        "include). Remove it from FORBIDDEN_INCLUDE_RULES "
                        "in tokenspeed-scheduler/tests/check_cpp_architecture.py."
                    ),
                    rule=f"stale-allowlist:{rule.name}",
                )
            )
    return findings


def scan_csrc(
    csrc_root: Path,
    forbidden_rules: Sequence[ForbiddenIncludeRule] = FORBIDDEN_INCLUDE_RULES,
) -> list[Finding]:
    """Scan all C++ sources under ``csrc_root`` and return deterministic findings."""
    findings: list[Finding] = []
    direct_includes: dict[str, list[tuple[int, str, str]]] = {}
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
        edges: list[tuple[int, str, str]] = []
        direct_includes[rel_path] = edges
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
            edges.append((lineno, include_rel, snippet))
            if allowed is not None:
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

    findings.extend(_check_forbidden_rules(direct_includes, forbidden_rules))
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


def main(
    argv: list[str] | None = None,
    *,
    forbidden_rules: Sequence[ForbiddenIncludeRule] = FORBIDDEN_INCLUDE_RULES,
) -> int:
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

    findings = scan_csrc(args.csrc_root, forbidden_rules=forbidden_rules)
    hard_failures = [f for f in findings if is_non_baselineable(f)]
    edge_findings = [f for f in findings if not is_non_baselineable(f)]

    if hard_failures:
        print(
            "tokenspeed-scheduler C++ architecture check failed "
            "(these rules cannot be baselined):",
            file=sys.stderr,
        )
        for finding in hard_failures:
            code_line = (
                f"\n    code: {finding.snippet}"
                if finding.rule != "unregistered-layer" and finding.snippet
                else ""
            )
            print(
                f"  [{finding.rule}] {finding.rel_path}:{finding.line}"
                f"{code_line}\n"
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
                f"  [{finding.rule}] {finding.rel_path}:{finding.line} "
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
