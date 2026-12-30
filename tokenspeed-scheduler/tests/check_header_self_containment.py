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

"""Verify every scheduler C++ header compiles cleanly as the sole #include.

Reads the core target's compiler flags from ``compile_commands.json`` and runs
``-fsyntax-only`` on a synthetic translation unit that includes each header
twice (testing both self-containment and include-guard idempotence).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

SCHEDULER_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUILD_DIR = SCHEDULER_ROOT / "build"
DEFAULT_CSRC_ROOT = SCHEDULER_ROOT / "csrc"

HEADER_SUFFIXES = frozenset({".h", ".hpp"})
COMPILER_LAUNCHERS = frozenset({"ccache", "sccache", "distcc"})

_STRIP_NO_ARG_FLAGS = frozenset(
    {
        "-c",
        "-S",
        "-E",
        "-fsyntax-only",
        "-M",
        "-MM",
        "-MD",
        "-MMD",
        "-MP",
        "-MG",
        "-MV",
    }
)
_STRIP_WITH_ARG_FLAGS = frozenset({"-o", "-MF", "-MT", "-MQ", "-x"})
_KEEP_WITH_ARG_FLAGS = frozenset(
    {
        "-I",
        "-isystem",
        "-iquote",
        "-idirafter",
        "-include",
        "-imacros",
        "-D",
        "-U",
        "-F",
        "-iframework",
        "-isysroot",
        "--sysroot",
        "-arch",
        "-target",
        "--target",
        "-Xclang",
        "-Xpreprocessor",
        "-mllvm",
    }
)


@dataclass(frozen=True)
class SyntaxCheckCommand:
    directory: Path
    arguments: tuple[str, ...]


@dataclass(frozen=True)
class HeaderCheckResult:
    rel_path: str
    ok: bool
    returncode: int
    output: str


def discover_headers(csrc_root: Path) -> list[Path]:
    """Return all C++ headers under ``csrc_root`` in deterministic order."""
    resolved_root = csrc_root.resolve()
    if not resolved_root.is_dir():
        raise FileNotFoundError(f"csrc directory not found: {csrc_root}")
    headers = [
        path
        for path in resolved_root.rglob("*")
        if path.is_file() and path.suffix in HEADER_SUFFIXES
    ]
    headers.sort(key=lambda path: path.relative_to(resolved_root).as_posix())
    return headers


def resolve_explicit_headers(paths: Sequence[Path], csrc_root: Path) -> list[Path]:
    """Validate explicit header arguments and return them in sorted order."""
    resolved_root = csrc_root.resolve()
    if not resolved_root.is_dir():
        raise FileNotFoundError(f"csrc directory not found: {csrc_root}")
    selected: dict[str, Path] = {}
    for raw in paths:
        resolved = raw.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Header file not found: {raw}")
        if resolved.suffix not in HEADER_SUFFIXES:
            raise ValueError(f"Not a C++ header file: {raw}")
        if not resolved.is_relative_to(resolved_root):
            raise ValueError(f"Header {raw} is outside csrc root {csrc_root}")
        selected[resolved.relative_to(resolved_root).as_posix()] = resolved
    return [selected[key] for key in sorted(selected)]


def strip_compiler_launcher(args: Sequence[str]) -> tuple[str, ...]:
    """Drop leading compiler cache/distribution wrappers (ccache, sccache, ...)."""
    items = list(args)
    while (
        len(items) >= 2
        and Path(items[0]).name in COMPILER_LAUNCHERS
        and not items[1].startswith("-")
    ):
        items.pop(0)
    return tuple(items)


def _extract_output_arg(args: Sequence[str]) -> str:
    index = 1
    while index < len(args):
        arg = args[index]
        if arg == "-o" and index + 1 < len(args):
            return args[index + 1]
        if arg.startswith("-o") and len(arg) > 2:
            return arg[2:]
        index += 1
    return ""


def build_syntax_check_command(
    raw_args: Sequence[str],
    raw_file: str,
    directory: Path,
) -> SyntaxCheckCommand:
    """Convert a compile_commands entry into a ``-fsyntax-only -x c++ -`` command."""
    stripped = strip_compiler_launcher(raw_args)
    if not stripped:
        raise ValueError("compile_commands.json entry has empty arguments")

    resolved_dir = directory.resolve()
    raw_file_path = Path(raw_file)
    resolved_file = (
        raw_file_path.resolve()
        if raw_file_path.is_absolute()
        else (resolved_dir / raw_file_path).resolve()
    )

    cmd: list[str] = [stripped[0]]
    index = 1
    while index < len(stripped):
        arg = stripped[index]
        if arg.startswith("@"):
            raise ValueError(f"Unsupported compiler response file argument: {arg}")
        if arg in _STRIP_NO_ARG_FLAGS:
            index += 1
            continue
        if arg in _STRIP_WITH_ARG_FLAGS:
            index += 2
            continue
        if any(
            arg.startswith(prefix) and len(arg) > len(prefix)
            for prefix in _STRIP_WITH_ARG_FLAGS
        ):
            index += 1
            continue
        if arg in _KEEP_WITH_ARG_FLAGS and index + 1 < len(stripped):
            cmd.append(arg)
            cmd.append(stripped[index + 1])
            index += 2
            continue
        if arg == "--" and index + 1 < len(stripped):
            next_arg = stripped[index + 1]
            next_path = Path(next_arg)
            next_resolved = (
                next_path.resolve()
                if next_path.is_absolute()
                else (resolved_dir / next_path).resolve()
            )
            if next_arg == raw_file or next_resolved == resolved_file:
                index += 2
                continue
        if not arg.startswith("-"):
            candidate = Path(arg)
            candidate_resolved = (
                candidate.resolve()
                if candidate.is_absolute()
                else (resolved_dir / candidate).resolve()
            )
            if arg == raw_file or candidate_resolved == resolved_file:
                index += 1
                continue
        cmd.append(arg)
        index += 1

    cmd.extend(["-fsyntax-only", "-x", "c++", "-"])
    return SyntaxCheckCommand(directory=resolved_dir, arguments=tuple(cmd))


def load_syntax_check_command(compile_db: Path, csrc_root: Path) -> SyntaxCheckCommand:
    """Load the base syntax-check command from a core TU in ``compile_commands.json``."""
    if not compile_db.is_file():
        raise FileNotFoundError(
            f"compile_commands.json not found at {compile_db}. "
            "Configure the scheduler build with CMake first."
        )
    raw_entries = json.loads(compile_db.read_text(encoding="utf-8"))
    if not isinstance(raw_entries, list):
        raise ValueError(f"Expected JSON list in {compile_db}")

    resolved_root = csrc_root.resolve()
    candidates: list[tuple[bool, str, Path, str, tuple[str, ...]]] = []
    for item in raw_entries:
        if not isinstance(item, dict):
            continue
        if "directory" not in item or "file" not in item:
            continue
        directory = Path(str(item["directory"])).resolve()
        raw_file = str(item["file"])
        raw_file_path = Path(raw_file)
        file_path = (
            raw_file_path.resolve()
            if raw_file_path.is_absolute()
            else (directory / raw_file_path).resolve()
        )
        if not file_path.is_relative_to(resolved_root):
            continue
        if "arguments" in item:
            args = tuple(str(a) for a in item["arguments"])
        elif "command" in item:
            args = tuple(shlex.split(str(item["command"])))
        else:
            continue
        if not args:
            continue
        output_hint = str(item.get("output", "")) or _extract_output_arg(args)
        is_core = "tokenspeed_scheduler_core" in output_hint
        candidates.append(
            (
                is_core,
                file_path.relative_to(resolved_root).as_posix(),
                directory,
                raw_file,
                args,
            )
        )

    if not candidates:
        raise ValueError(
            f"No compilation entries under {resolved_root} found in {compile_db}"
        )

    core_candidates = [entry for entry in candidates if entry[0]]
    pool = core_candidates if core_candidates else candidates
    pool.sort(key=lambda entry: entry[1])
    _, _, directory, raw_file, args = pool[0]
    return build_syntax_check_command(args, raw_file, directory)


def check_header(
    header_path: Path,
    csrc_root: Path,
    base_cmd: SyntaxCheckCommand,
) -> HeaderCheckResult:
    """Compile one header standalone and return the result."""
    rel_path = header_path.resolve().relative_to(csrc_root.resolve()).as_posix()
    # Include twice to also verify header guards / #pragma once idempotence.
    probe_source = f'#include "{rel_path}"\n#include "{rel_path}"\n'
    proc = subprocess.run(
        base_cmd.arguments,
        input=probe_source,
        cwd=base_cmd.directory,
        capture_output=True,
        text=True,
        check=False,
    )
    output_parts = [part.strip() for part in (proc.stdout, proc.stderr) if part.strip()]
    return HeaderCheckResult(
        rel_path=rel_path,
        ok=proc.returncode == 0,
        returncode=proc.returncode,
        output="\n".join(output_parts),
    )


def check_headers(
    headers: Sequence[Path],
    csrc_root: Path,
    base_cmd: SyntaxCheckCommand,
    jobs: int,
) -> list[HeaderCheckResult]:
    """Check every header in ``headers`` and return results sorted by path."""
    if jobs < 1:
        raise ValueError(f"Expected positive job count, got {jobs}")
    if jobs == 1 or len(headers) <= 1:
        results = [check_header(header, csrc_root, base_cmd) for header in headers]
    else:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(jobs, len(headers))
        ) as pool:
            futures = [
                pool.submit(check_header, header, csrc_root, base_cmd)
                for header in headers
            ]
            results = [future.result() for future in futures]
    results.sort(key=lambda item: item.rel_path)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Check that every scheduler C++ header compiles standalone as the sole #include."
        )
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=DEFAULT_BUILD_DIR,
        help="CMake build directory containing compile_commands.json.",
    )
    parser.add_argument(
        "--csrc-root",
        type=Path,
        default=DEFAULT_CSRC_ROOT,
        help="Path to tokenspeed-scheduler/csrc directory.",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=os.cpu_count() or 1,
        help="Maximum number of parallel compiler invocations.",
    )
    parser.add_argument(
        "headers",
        nargs="*",
        type=Path,
        help="Optional subset of header files under --csrc-root to check.",
    )
    args = parser.parse_args(argv)

    if args.jobs < 1:
        print(f"Expected positive --jobs, got {args.jobs}", file=sys.stderr)
        return 1

    try:
        headers = (
            resolve_explicit_headers(args.headers, args.csrc_root)
            if args.headers
            else discover_headers(args.csrc_root)
        )
        if not headers:
            print(f"No C++ headers found under {args.csrc_root}", file=sys.stderr)
            return 1
        base_cmd = load_syntax_check_command(
            args.build_dir / "compile_commands.json",
            args.csrc_root,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    start = time.monotonic()
    results = check_headers(headers, args.csrc_root, base_cmd, jobs=args.jobs)
    elapsed = time.monotonic() - start
    failures = [result for result in results if not result.ok]

    if failures:
        print(
            f"Header self-containment check failed for {len(failures)}/{len(results)} headers:",
            file=sys.stderr,
        )
        for result in failures:
            print(
                f"\nFAIL {result.rel_path} (exit {result.returncode}):",
                file=sys.stderr,
            )
            if result.output:
                print(result.output, file=sys.stderr)
        return 1

    print(
        f"Checked {len(results)} headers in {elapsed:.2f}s: all self-contained.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
