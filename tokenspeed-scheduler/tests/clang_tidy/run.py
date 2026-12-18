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

"""Build, cache, test, and run the scheduler clang-tidy plugin locally or in CI.

Examples:
  python3 tokenspeed-scheduler/tests/clang_tidy/run.py --test
  python3 tokenspeed-scheduler/tests/clang_tidy/run.py --changed
  python3 tokenspeed-scheduler/tests/clang_tidy/run.py --changed --base origin/main
  python3 tokenspeed-scheduler/tests/clang_tidy/run.py tokenspeed-scheduler/csrc/scheduler/scheduler.cpp
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent
SCHEDULER_ROOT = PLUGIN_DIR.parents[1]
REPO_ROOT = SCHEDULER_ROOT.parent
DEFAULT_BUILD_DIR = SCHEDULER_ROOT / "build"
DEFAULT_PLUGIN_NAME = "scheduler_tidy.so"

CPP_SUFFIXES = frozenset({".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"})
LLVM_CONFIG_CANDIDATES = (
    "llvm-config",
    "llvm-config-20",
    "llvm-config-19",
    "llvm-config-18",
    "/opt/homebrew/opt/llvm@18/bin/llvm-config",
    "/opt/homebrew/opt/llvm/bin/llvm-config",
    "/usr/local/opt/llvm@18/bin/llvm-config",
    "/usr/local/opt/llvm/bin/llvm-config",
)


@dataclass(frozen=True)
class LlvmToolchain:
    llvm_config: Path
    version: str
    cxxflags: tuple[str, ...]
    clangxx: Path
    clang_tidy: Path
    filecheck: Path


def _run_capture(cmd: list[str], cwd: Path | None = None) -> str:
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def find_llvm_toolchain() -> LlvmToolchain:
    """Locate llvm-config and derive matching clang++, clang-tidy, and FileCheck."""
    env_override = os.environ.get("LLVM_CONFIG")
    llvm_config_path: Path | None = None
    if env_override:
        resolved = shutil.which(env_override)
        candidate = Path(resolved) if resolved else Path(env_override)
        if not candidate.is_file():
            raise SystemExit(f"LLVM_CONFIG does not point to a file: {env_override}")
        llvm_config_path = candidate.resolve()
    else:
        for candidate_name in LLVM_CONFIG_CANDIDATES:
            resolved = shutil.which(candidate_name)
            if resolved:
                llvm_config_path = Path(resolved).resolve()
                break
            candidate = Path(candidate_name)
            if candidate.is_file():
                llvm_config_path = candidate.resolve()
                break

    if llvm_config_path is None:
        raise SystemExit(
            "Unable to find llvm-config. Install matching Clang/LLVM development "
            "packages (e.g. clang, clang-tidy, libclang-dev, llvm-dev) or set "
            "LLVM_CONFIG=/path/to/llvm-config."
        )

    bin_dir = Path(_run_capture([str(llvm_config_path), "--bindir"]))
    version = _run_capture([str(llvm_config_path), "--version"])
    cxxflags = tuple(shlex.split(_run_capture([str(llvm_config_path), "--cxxflags"])))
    clangxx = bin_dir / "clang++"
    clang_tidy = bin_dir / "clang-tidy"
    filecheck = bin_dir / "FileCheck"
    for tool in (clangxx, clang_tidy):
        if not tool.is_file():
            raise SystemExit(
                f"Expected {tool.name} next to {llvm_config_path}, "
                f"but {tool} does not exist."
            )
    return LlvmToolchain(
        llvm_config=llvm_config_path,
        version=version,
        cxxflags=cxxflags,
        clangxx=clangxx,
        clang_tidy=clang_tidy,
        filecheck=filecheck,
    )


def plugin_sources(plugin_dir: Path = PLUGIN_DIR) -> list[Path]:
    """Return all C++ implementation files compiled into scheduler_tidy.so."""
    return sorted(
        path for path in plugin_dir.glob("*.cpp") if not path.name.endswith("_test.cpp")
    )


def plugin_headers(plugin_dir: Path = PLUGIN_DIR) -> list[Path]:
    """Return plugin header files that affect cache invalidation."""
    return sorted(
        path
        for path in plugin_dir.iterdir()
        if path.is_file() and path.suffix in {".h", ".hpp"}
    )


def fixture_files(plugin_dir: Path = PLUGIN_DIR) -> list[Path]:
    """Return all FileCheck fixture files under the plugin directory."""
    return sorted(plugin_dir.glob("*_test.cpp"))


def compute_build_stamp(
    sources: list[Path], headers: list[Path], toolchain: LlvmToolchain
) -> str:
    digest = hashlib.sha256()
    digest.update(f"platform={sys.platform}\n".encode())
    digest.update(f"llvm={toolchain.version}\n".encode())
    digest.update(f"cxxflags={' '.join(toolchain.cxxflags)}\n".encode())
    for path in [*sources, *headers]:
        digest.update(f"file={path.name}\n".encode())
        digest.update(path.read_bytes())
        digest.update(b"\n")
    return digest.hexdigest()


def build_plugin(
    plugin_path: Path, toolchain: LlvmToolchain, plugin_dir: Path = PLUGIN_DIR
) -> bool:
    """Build scheduler_tidy.so if missing or out of date; return True if rebuilt."""
    sources = plugin_sources(plugin_dir)
    if not sources:
        raise SystemExit(f"No plugin sources found under {plugin_dir}")
    headers = plugin_headers(plugin_dir)
    stamp_path = plugin_path.with_name(f"{plugin_path.name}.stamp")
    expected_stamp = compute_build_stamp(sources, headers, toolchain)
    if (
        plugin_path.is_file()
        and stamp_path.is_file()
        and stamp_path.read_text(encoding="utf-8").strip() == expected_stamp
    ):
        return False

    plugin_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{plugin_path.name}.", suffix=".tmp", dir=plugin_path.parent
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    cmd = [
        str(toolchain.clangxx),
        *toolchain.cxxflags,
        "-O2",
        "-fPIC",
        "-shared",
        *(["-undefined", "dynamic_lookup"] if sys.platform == "darwin" else []),
        *(str(src) for src in sources),
        "-o",
        str(tmp_path),
    ]
    try:
        subprocess.run(cmd, check=True)
        os.replace(tmp_path, plugin_path)
        stamp_path.write_text(f"{expected_stamp}\n", encoding="utf-8")
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return True


def fixture_check_name(fixture_path: Path) -> str:
    """Derive the clang-tidy check name tested by a *_test.cpp fixture."""
    stem = fixture_path.stem
    if not stem.endswith("_test"):
        raise ValueError(f"Expected *_test.cpp fixture, got {fixture_path.name}")
    return f"tokenspeed-{stem.removesuffix('_test').replace('_', '-')}"


def run_filecheck_tests(
    plugin_path: Path, toolchain: LlvmToolchain, plugin_dir: Path = PLUGIN_DIR
) -> int:
    """Run FileCheck against all *_test.cpp fixtures."""
    if not toolchain.filecheck.is_file():
        raise SystemExit(
            f"FileCheck not found at {toolchain.filecheck}. "
            "Install llvm-dev / llvm tools matching clang-tidy."
        )
    fixtures = fixture_files(plugin_dir)
    if not fixtures:
        raise SystemExit(f"No *_test.cpp fixtures found under {plugin_dir}")

    for fixture_src in fixtures:
        check_name = fixture_check_name(fixture_src)
        with tempfile.TemporaryDirectory(prefix="scheduler-tidy-test-") as tmp_dir:
            staged = Path(tmp_dir) / "tokenspeed-scheduler" / "csrc" / fixture_src.name
            staged.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fixture_src, staged)
            tidy_proc = subprocess.run(
                [
                    str(toolchain.clang_tidy),
                    f"--load={plugin_path}",
                    "--config={}",
                    f"--checks=-*,{check_name}",
                    str(staged),
                    "--",
                    "-std=c++20",
                ],
                capture_output=True,
                text=True,
            )
            if tidy_proc.returncode != 0:
                sys.stderr.write(
                    f"clang-tidy failed on fixture {fixture_src.name} "
                    f"(exit {tidy_proc.returncode}):\n"
                )
                if tidy_proc.stdout:
                    sys.stderr.write(tidy_proc.stdout)
                if tidy_proc.stderr:
                    sys.stderr.write(tidy_proc.stderr)
                return 1
            fc_proc = subprocess.run(
                [
                    str(toolchain.filecheck),
                    str(staged),
                    f"--implicit-check-not=[{check_name}]",
                ],
                input=tidy_proc.stdout,
                capture_output=True,
                text=True,
            )
            if fc_proc.returncode != 0:
                sys.stderr.write(f"FileCheck failed on {fixture_src.name}:\n")
                if fc_proc.stderr:
                    sys.stderr.write(fc_proc.stderr)
                if tidy_proc.stdout:
                    sys.stderr.write("--- clang-tidy output ---\n")
                    sys.stderr.write(tidy_proc.stdout)
                return 1
        print(f"PASS {fixture_src.name}")
    return 0


def collect_changed_files(base_ref: str, repo_root: Path = REPO_ROOT) -> list[Path]:
    """Return changed/untracked scheduler C++ files relative to merge-base(base_ref, HEAD)."""
    try:
        merge_base = _run_capture(
            ["git", "merge-base", base_ref, "HEAD"], cwd=repo_root
        )
        diff_out = _run_capture(
            [
                "git",
                "diff",
                "--name-only",
                "--diff-filter=ACMR",
                merge_base,
                "--",
                "tokenspeed-scheduler",
            ],
            cwd=repo_root,
        )
        untracked_out = _run_capture(
            [
                "git",
                "ls-files",
                "--others",
                "--exclude-standard",
                "--",
                "tokenspeed-scheduler",
            ],
            cwd=repo_root,
        )
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip() or str(exc)
        raise SystemExit(
            f"Failed to list changed files against {base_ref}: {detail}"
        ) from exc
    candidates = sorted(
        {line for line in (*diff_out.splitlines(), *untracked_out.splitlines()) if line}
    )
    return filter_changed_files(
        [repo_root / rel for rel in candidates],
        repo_root=repo_root,
        plugin_dir=repo_root / "tokenspeed-scheduler" / "tests" / "clang_tidy",
    )


def filter_changed_files(
    paths: list[Path],
    repo_root: Path = REPO_ROOT,
    plugin_dir: Path = PLUGIN_DIR,
) -> list[Path]:
    """Keep existing scheduler C++ files outside tests/clang_tidy/."""
    plugin_prefix = plugin_dir.resolve()
    repo_prefix = repo_root.resolve()
    result: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        resolved = raw.resolve()
        if resolved in seen or not resolved.is_file():
            continue
        if resolved.suffix not in CPP_SUFFIXES:
            continue
        if resolved.is_relative_to(plugin_prefix):
            continue
        if not resolved.is_relative_to(repo_prefix):
            continue
        seen.add(resolved)
        result.append(resolved)
    return result


def resolve_explicit_files(paths: list[Path]) -> list[Path]:
    """Validate and resolve explicitly requested file arguments."""
    result: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        resolved = raw.resolve()
        if not resolved.is_file():
            raise SystemExit(f"Target file does not exist: {raw}")
        if resolved not in seen:
            seen.add(resolved)
            result.append(resolved)
    return result


def run_clang_tidy(
    files: list[Path],
    plugin_path: Path,
    build_dir: Path,
    toolchain: LlvmToolchain,
    all_checks: bool,
    jobs: int,
) -> int:
    compile_db = build_dir / "compile_commands.json"
    if not compile_db.is_file():
        raise SystemExit(
            f"Compile database not found at {compile_db}.\n"
            "Generate it first with:\n"
            f"  cmake -S tokenspeed-scheduler -B {build_dir} -G Ninja \\\n"
            "    -DTOKENSPEED_SCHEDULER_BUILD_TESTS=ON \\\n"
            "    -DTOKENSPEED_SCHEDULER_BUILD_PYTHON=ON \\\n"
            "    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON"
        )

    checks_arg = "--checks=tokenspeed-*" if all_checks else "--checks=-*,tokenspeed-*"

    def check_one(path: Path) -> tuple[Path, int, str, str]:
        proc = subprocess.run(
            [
                str(toolchain.clang_tidy),
                f"--load={plugin_path}",
                checks_arg,
                "-p",
                str(build_dir),
                str(path),
            ],
            capture_output=True,
            text=True,
        )
        return path, proc.returncode, proc.stdout, proc.stderr

    failed = False
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        results = list(pool.map(check_one, files))

    repo_prefix = REPO_ROOT.resolve()
    for path, returncode, stdout, stderr in results:
        rel = (
            path.relative_to(repo_prefix).as_posix()
            if path.is_relative_to(repo_prefix)
            else str(path)
        )
        if stdout:
            sys.stdout.write(stdout)
        if returncode != 0:
            failed = True
            if stderr:
                sys.stderr.write(stderr)
            sys.stderr.write(f"FAILED {rel} (exit {returncode})\n")
        else:
            print(f"OK {rel}")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build, cache, test, and run the scheduler clang-tidy plugin."
    )
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        help="Scheduler C++ files to check.",
    )
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="Build/refresh the cached plugin and exit.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run FileCheck tests against all *_test.cpp fixtures.",
    )
    parser.add_argument(
        "--changed",
        action="store_true",
        help="Check changed and untracked scheduler C++ files relative to --base.",
    )
    parser.add_argument(
        "--base",
        default="HEAD",
        help="Git ref used with --changed (default: HEAD; e.g. origin/main).",
    )
    parser.add_argument(
        "--all-checks",
        action="store_true",
        help="Run all .clang-tidy checks in addition to tokenspeed-*.",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=DEFAULT_BUILD_DIR,
        help="Scheduler CMake build directory containing compile_commands.json.",
    )
    parser.add_argument(
        "--plugin",
        type=Path,
        default=None,
        help="Output path for scheduler_tidy.so (default: <build-dir>/scheduler_tidy.so).",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=os.cpu_count() or 1,
        help="Number of parallel clang-tidy workers.",
    )
    args = parser.parse_args(argv)

    if not (args.build_only or args.test or args.changed or args.files):
        parser.error("specify --test, --build-only, --changed, or one or more files")

    build_dir = args.build_dir
    plugin_path = (
        args.plugin if args.plugin is not None else build_dir / DEFAULT_PLUGIN_NAME
    )

    toolchain = find_llvm_toolchain()
    rebuilt = build_plugin(plugin_path, toolchain)
    status = "Built" if rebuilt else "Using cached"
    print(f"{status} {plugin_path} (LLVM {toolchain.version})")

    if args.test:
        rc = run_filecheck_tests(plugin_path, toolchain)
        if rc != 0:
            return rc

    if args.build_only and not (args.changed or args.files):
        return 0

    targets: list[Path] = []
    if args.changed:
        targets.extend(collect_changed_files(args.base))
    if args.files:
        targets.extend(resolve_explicit_files(args.files))

    if args.changed or args.files:
        deduped = list(dict.fromkeys(targets))
        if not deduped:
            print("No matching scheduler C++ files to check.")
            return 0
        return run_clang_tidy(
            files=deduped,
            plugin_path=plugin_path,
            build_dir=build_dir,
            toolchain=toolchain,
            all_checks=args.all_checks,
            jobs=args.jobs,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
