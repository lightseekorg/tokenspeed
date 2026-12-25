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

"""Report scheduler functions absent from the Linux release host.

Compare the actual CXX bridge and scheduler core archives with lib_host.so.
An absent definition may have been discarded by linker GC or never selected
from its archive. It can still serve tests, the standalone module or other
callers. This report is advisory and never changes the link.
"""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

BRIDGE = re.compile(r"ts_scheduler\$cxxbridge\d+\$\d+\$(\w+)")
CPP = re.compile(r"tokenspeed::(?:\w+::)*(\w+)(?:\[abi:\w+\])*\(")
ROOTS = {
    "PyInit__host",
    "PyInit_tokenspeed_scheduler_ext",
    "ts_scheduler_plan_into_python",
}


def definitions(path: Path) -> set[str]:
    # The host localizes bridge functions, so the dynamic symbol table is insufficient.
    output = subprocess.check_output(["nm", "-C", "--defined-only", path], text=True)
    return set(re.findall(r"^[0-9a-fA-F]+ [Tt] (.+)$", output, re.MULTILINE))


def candidates(facade: set[str], core: set[str], host: set[str]) -> set[str]:
    if missing := ROOTS - host:
        raise ValueError(f"Missing host roots: {sorted(missing)}")
    bridges = {s for s in facade if BRIDGE.fullmatch(s)}
    functions = {
        s
        for s in core
        if CPP.match(s)
        and " [clone " not in s
        and ")::" not in s
        and " (.cold." not in s
    }
    if not bridges & host or not functions & host:
        raise ValueError("No matching CXX bridge or scheduler core symbols in host")
    # Keep overloads distinct, but omit the generated CXX version from comparisons.
    return {f"ffi::{s.split('$')[-1]}" for s in bridges - host} | (functions - host)


def scan(release: Path) -> set[str]:
    build = release / "build"
    # Cargo has used both crate-hash/ and crate/hash/ for build script outputs.
    archives = [
        path
        for pattern in ("tokenspeed-scheduler-*", "tokenspeed-scheduler/*")
        for path in build.glob(f"{pattern}/out/libts_scheduler_facade.a")
    ]
    if not archives:
        raise ValueError(f"No scheduler facade in {build}")
    host = definitions(release / "lib_host.so")
    # A restored Cargo cache can have more than one release output. Never
    # attribute a stale archive's candidates to this host.
    results = [
        candidates(
            definitions(facade),
            definitions(
                facade.parent / "build/scheduler/libtokenspeed_scheduler_core.a"
            ),
            host,
        )
        for facade in archives
    ]
    if any(result != results[0] for result in results[1:]):
        raise ValueError("Ambiguous scheduler release archives, skipping comparison")
    return results[0]


def source_name(symbol: str) -> str:
    if match := CPP.match(symbol):
        return match[1]
    return symbol.removeprefix("ffi::")


def additions(current: set[str], base: str, snapshot: Path) -> set[str]:
    if snapshot.is_file():
        return current - set(json.loads(snapshot.read_text()))
    # A cold cache can only identify new names, not lost callers or new overloads.
    if not current:
        return set()
    names = {source_name(s) for s in current}
    result = subprocess.run(
        [
            "git",
            "grep",
            "-h",
            "-w",
            "-F",
            "-f",
            "-",
            base,
            "--",
            ":/tokenspeed-engine/crates/ts-scheduler/src",
            ":/tokenspeed-scheduler/csrc",
        ],
        input="\n".join(sorted(names)) + "\n",
        stdout=subprocess.PIPE,
        text=True,
    )
    if result.returncode not in (0, 1):
        result.check_returncode()
    existing = set(re.findall(r"\w+", result.stdout))
    return {s for s in current if source_name(s) not in existing}


def source_hints(root: Path, symbols: set[str]) -> dict[str, list[str]]:
    """Collect name matches, not claims about public reachability or test coverage."""
    hints = {s: [] for s in symbols}
    if not symbols:
        return hints
    crates = root / "tokenspeed-engine/crates"
    names = {s: {source_name(s)} for s in symbols}
    # Look for function values as well as calls, e.g. map_or(0, ffi::foo).
    for path in (crates / "ts-scheduler/src").rglob("*.rs"):
        for block in re.finditer(
            r"^( *)(pub )?(?:unsafe )?fn (\w+)\b[^;{]*\{([^\n]*\}|.*?^\1\})",
            path.read_text(),
            re.M | re.S,
        ):
            for symbol in set(re.findall(r"\bffi::\w+", block[4])) & symbols:
                names[symbol].add(block[3])
                hints[symbol].append(f"{block[2] or ''}fn {block[3]}")
    tests = set()
    for path in crates.rglob("*.rs"):
        text = path.read_text()
        if "tests" not in path.relative_to(crates).parts:
            text = "\n".join(
                re.findall(r"(?ms)^#\[cfg\(test\)\]\s*mod \w+ \{.*?^}", text)
            )
        tests.update(re.findall(r"(?:\.|::)(\w+)\s*\(", text))
    cpp_tests = set()
    for path in (root / "tokenspeed-scheduler/tests/cpp").glob("*.cpp"):
        cpp_tests.update(re.findall(r"\b\w+(?=\s*\()", path.read_text()))
    for symbol, aliases in names.items():
        if aliases & (tests if symbol.startswith("ffi::") else cpp_tests):
            hints[symbol].append("test name match")
    return hints


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--base")
    parser.add_argument("--comment-data", type=Path)
    args = parser.parse_args()
    current = scan(Path(os.environ.get("CARGO_TARGET_DIR", "target")) / "release")
    ffi_count = sum(s.startswith("ffi::") for s in current)
    print(
        f"Absent from the host: {ffi_count} CXX bridges, {len(current)-ffi_count} C++ definitions"
    )
    if not args.base:
        args.snapshot.write_text(json.dumps(sorted(current)))
        print(f"Recorded {len(current)} scheduler link candidates")
        return

    added = additions(current, args.base, args.snapshot)
    if args.snapshot.is_file():
        comparison = "Compared with the matching main build."
    else:
        comparison = (
            "No matching main build. Only names absent from base sources are shown."
        )
    hints = source_hints(Path.cwd().parent, added)
    if args.comment_data:
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        args.comment_data.write_text(
            json.dumps(
                {
                    "pr": event["pull_request"]["number"],
                    "snapshot": args.snapshot.is_file(),
                    "current": sorted(current),
                    "added": hints,
                }
            )
        )
    lines = [
        "### Scheduler link report (advisory)",
        f"{len(added)} new candidates. {comparison}",
        "These definitions are absent from the release host. Check other consumers before removal.",
        "",
    ]
    for symbol in sorted(added):
        note = ", ".join(hints[symbol]) or "no source hints found"
        lines.append(f"- `{symbol}` — {note}")
    report = "\n".join(lines)
    print(report)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary).open("a") as stream:
            print(report, file=stream)


if __name__ == "__main__":
    main()
