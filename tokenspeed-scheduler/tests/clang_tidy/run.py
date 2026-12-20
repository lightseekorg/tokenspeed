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
  python3 tokenspeed-scheduler/tests/clang_tidy/run.py --all-files --all-checks --cache-dir tokenspeed-scheduler/build/tidy-cache
  python3 tokenspeed-scheduler/tests/clang_tidy/run.py tokenspeed-scheduler/csrc/scheduler/scheduler.cpp
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent
SCHEDULER_ROOT = PLUGIN_DIR.parents[1]
REPO_ROOT = SCHEDULER_ROOT.parent
DEFAULT_BUILD_DIR = SCHEDULER_ROOT / "build"
DEFAULT_PLUGIN_NAME = "scheduler_tidy.so"
CACHE_FILE_NAME = "clang_tidy_cache.json"
CACHE_FORMAT_VERSION = 1
MAX_CACHE_ENTRIES = 4096

CPP_SUFFIXES = frozenset({".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"})
TU_SUFFIXES = frozenset({".c", ".cc", ".cpp", ".cxx"})
_ATTACHED_PATH_PREFIXES = (
    "-I",
    "-isystem",
    "-iquote",
    "-idirafter",
    "-include",
    "--sysroot=",
    "-F",
    "-iframework",
)
_DEP_FLAGS_NO_ARG = frozenset({"-c", "-M", "-MM", "-MD", "-MMD", "-MP", "-MG", "-MV"})
_DEP_FLAGS_WITH_ARG = frozenset({"-o", "-MF", "-MT", "-MQ"})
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


def collect_all_translation_units(
    repo_root: Path = REPO_ROOT,
    plugin_dir: Path | None = None,
) -> list[Path]:
    """Return all tracked scheduler C++ translation units outside tests/clang_tidy/."""
    effective_plugin_dir = (
        plugin_dir
        if plugin_dir is not None
        else repo_root / "tokenspeed-scheduler" / "tests" / "clang_tidy"
    )
    try:
        tracked_out = _run_capture(
            ["git", "ls-files", "--", "tokenspeed-scheduler"],
            cwd=repo_root,
        )
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip() or str(exc)
        raise SystemExit(
            f"Failed to list tracked scheduler files under {repo_root}: {detail}"
        ) from exc
    candidates = [repo_root / rel for rel in tracked_out.splitlines() if rel]
    return [
        path
        for path in filter_changed_files(
            candidates, repo_root=repo_root, plugin_dir=effective_plugin_dir
        )
        if path.suffix in TU_SUFFIXES
    ]


@dataclass(frozen=True)
class CompileEntry:
    directory: Path
    arguments: tuple[str, ...]


class _FileHashCache:
    """Thread-safe SHA-256 memoization for header and source files within one run."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._digests: dict[Path, str] = {}

    def digest(self, path: Path) -> str:
        with self._lock:
            cached = self._digests.get(path)
        if cached is not None:
            return cached
        value = hashlib.sha256(path.read_bytes()).hexdigest()
        with self._lock:
            self._digests[path] = value
        return value


def _path_roots(repo_root: Path, build_dir: Path) -> tuple[tuple[Path, str], ...]:
    pairs: list[tuple[Path, str]] = []
    seen: set[Path] = set()
    for raw_root, token in ((build_dir, "<BUILD_DIR>"), (repo_root, "<REPO_ROOT>")):
        for candidate in (raw_root.resolve(), Path(os.path.abspath(raw_root))):
            if candidate not in seen:
                seen.add(candidate)
                pairs.append((candidate, token))
    pairs.sort(key=lambda item: len(item[0].parts), reverse=True)
    return tuple(pairs)


def normalize_path(path: Path, roots: Sequence[tuple[Path, str]]) -> str:
    """Normalize a resolved path against repo/build roots for portable cache keys."""
    resolved = path.resolve()
    for root, token in roots:
        if resolved.is_relative_to(root):
            rel = resolved.relative_to(root).as_posix()
            return token if rel == "." else f"{token}/{rel}"
    return resolved.as_posix()


def _replace_path_prefix(text: str, roots: Sequence[tuple[Path, str]]) -> str:
    for root, token in roots:
        root_str = root.as_posix()
        if text == root_str:
            return token
        if text.startswith(f"{root_str}/"):
            return f"{token}{text[len(root_str):]}"
    return text


def _normalize_compile_arg(arg: str, roots: Sequence[tuple[Path, str]]) -> str:
    for prefix in _ATTACHED_PATH_PREFIXES:
        if arg.startswith(prefix) and len(arg) > len(prefix):
            rest = arg[len(prefix) :]
            normalized = _replace_path_prefix(rest, roots)
            if normalized != rest:
                return f"{prefix}{normalized}"
    return _replace_path_prefix(arg, roots)


def normalize_compile_args(
    args: Sequence[str], roots: Sequence[tuple[Path, str]]
) -> tuple[str, ...]:
    """Normalize compile command arguments for content-addressed cache keys."""
    if not args:
        return ()
    normalized: list[str] = [Path(args[0]).name]
    index = 1
    while index < len(args):
        arg = args[index]
        if arg in _DEP_FLAGS_NO_ARG:
            index += 1
            continue
        if arg in _DEP_FLAGS_WITH_ARG:
            index += 2
            continue
        if any(
            arg.startswith(prefix) and len(arg) > len(prefix)
            for prefix in _DEP_FLAGS_WITH_ARG
        ):
            index += 1
            continue
        normalized.append(_normalize_compile_arg(arg, roots))
        index += 1
    return tuple(normalized)


def build_depfile_command(
    raw_args: Sequence[str], clangxx: Path, depfile_path: Path
) -> list[str]:
    """Build a clang++ -M -MF invocation from a compile_commands entry."""
    cmd: list[str] = [str(clangxx)]
    index = 1
    while index < len(raw_args):
        arg = raw_args[index]
        if arg in _DEP_FLAGS_NO_ARG:
            index += 1
            continue
        if arg in _DEP_FLAGS_WITH_ARG:
            index += 2
            continue
        if any(
            arg.startswith(prefix) and len(arg) > len(prefix)
            for prefix in _DEP_FLAGS_WITH_ARG
        ):
            index += 1
            continue
        # Warning (-W...), assembler (-Wa,...), and linker (-Wl,...) flags do
        # not affect preprocessing or header resolution, and stripping them
        # avoids GCC-only warning errors when extracting dependencies with
        # clang++. Never strip -Wp,... (preprocessor pass-through flags); the
        # full original flags are still hashed into the cache key.
        if arg.startswith("-W") and not arg.startswith("-Wp,"):
            index += 1
            continue
        cmd.append(arg)
        index += 1
    cmd.extend(["-Qunused-arguments", "-M", "-MF", str(depfile_path)])
    return cmd


def parse_depfile(text: str) -> list[str]:
    """Parse prerequisite file paths from a GNU Make dependency file (.d)."""
    joined = text.replace("\\\r\n", " ").replace("\\\n", " ")
    # Locate the first unescaped ':' separating target(s) from prerequisites.
    colon_index = -1
    i = 0
    length = len(joined)
    while i < length:
        ch = joined[i]
        if ch == "\\" and i + 1 < length:
            i += 2
            continue
        if ch == ":":
            colon_index = i
            break
        i += 1
    if colon_index < 0:
        raise ValueError("dependency file missing ':' separator")

    deps: list[str] = []
    current: list[str] = []
    i = colon_index + 1
    while i < length:
        ch = joined[i]
        if ch in (" ", "\t", "\r", "\n"):
            if current:
                deps.append("".join(current))
                current.clear()
            i += 1
            continue
        if ch == "\\" and i + 1 < length:
            # Clang's Make depfile escaping doubles backslashes immediately
            # preceding space or '#' and escapes space and '#' with a backslash.
            bs_count = 0
            while i + bs_count < length and joined[i + bs_count] == "\\":
                bs_count += 1
            next_index = i + bs_count
            if next_index < length and joined[next_index] in (" ", "#"):
                current.append("\\" * (bs_count // 2))
                if bs_count % 2 == 1:
                    current.append(joined[next_index])
                    i = next_index + 1
                else:
                    i = next_index
            else:
                current.append("\\" * bs_count)
                i = next_index
            continue
        if ch == "$" and i + 1 < length and joined[i + 1] == "$":
            current.append("$")
            i += 2
            continue
        current.append(ch)
        i += 1
    if current:
        deps.append("".join(current))
    return deps


def load_compile_database(
    compile_db: Path,
) -> dict[Path, CompileEntry | None]:
    """Index compile_commands.json by resolved source path.

    Files with conflicting duplicate entries map to None so they run uncached.
    """
    raw_entries = json.loads(compile_db.read_text(encoding="utf-8"))
    if not isinstance(raw_entries, list):
        raise ValueError(f"Expected JSON list in {compile_db}")
    index: dict[Path, CompileEntry | None] = {}
    for item in raw_entries:
        if not isinstance(item, dict):
            continue
        directory = Path(item["directory"]).resolve()
        raw_file = Path(item["file"])
        file_path = (
            raw_file.resolve()
            if raw_file.is_absolute()
            else (directory / raw_file).resolve()
        )
        if "arguments" in item:
            args = tuple(str(a) for a in item["arguments"])
        elif "command" in item:
            args = tuple(shlex.split(str(item["command"])))
        else:
            continue
        entry = CompileEntry(directory=directory, arguments=args)
        if file_path not in index:
            index[file_path] = entry
        elif index[file_path] != entry:
            index[file_path] = None
    return index


def collect_clang_tidy_configs(tu_path: Path, repo_root: Path) -> list[Path]:
    """Return ancestor .clang-tidy files affecting tu_path, nearest first."""
    resolved_tu = tu_path.resolve()
    resolved_root = repo_root.resolve()
    configs: list[Path] = []
    current = resolved_tu.parent
    within_repo = resolved_tu.is_relative_to(resolved_root)
    while True:
        candidate = current / ".clang-tidy"
        if candidate.is_file():
            configs.append(candidate)
        if not within_repo or current == resolved_root or current.parent == current:
            break
        current = current.parent
    return configs


def compute_tu_cache_key(
    tu_path: Path,
    compile_index: dict[Path, CompileEntry | None],
    toolchain: LlvmToolchain,
    clang_tidy_version: str,
    plugin_sha256: str,
    checks_arg: str,
    repo_root: Path,
    build_dir: Path,
    file_hashes: _FileHashCache,
    depfile_dir: Path,
    depfile_id: int,
) -> tuple[str | None, str | None]:
    """Compute a content-addressed cache key for one translation unit.

    Returns (digest, None) on success or (None, reason) when the file should
    run uncached.
    """
    resolved_tu = tu_path.resolve()
    if resolved_tu not in compile_index:
        return None, "not in compile_commands.json"
    entry = compile_index[resolved_tu]
    if entry is None:
        return None, "multiple conflicting compile_commands.json entries"
    if not entry.arguments or any(
        arg.startswith(("@", "-Wp,")) for arg in entry.arguments
    ):
        return None, "unsupported response file, -Wp, option, or empty compile command"

    depfile_path = depfile_dir / f"tu_{depfile_id}.d"
    dep_cmd = build_depfile_command(entry.arguments, toolchain.clangxx, depfile_path)
    proc = subprocess.run(
        dep_cmd,
        cwd=entry.directory,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not depfile_path.is_file():
        return None, f"dependency extraction failed (exit {proc.returncode})"

    try:
        raw_deps = parse_depfile(depfile_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"unparseable depfile ({exc})"

    roots = _path_roots(repo_root, build_dir)
    resolved_deps: dict[str, Path] = {}
    saw_tu = False
    for raw_dep in raw_deps:
        dep_path = Path(raw_dep)
        resolved_dep = (
            dep_path.resolve()
            if dep_path.is_absolute()
            else (entry.directory / dep_path).resolve()
        )
        if not resolved_dep.is_file():
            return None, f"missing dependency {raw_dep}"
        if resolved_dep == resolved_tu:
            saw_tu = True
        resolved_deps[normalize_path(resolved_dep, roots)] = resolved_dep
    if not saw_tu:
        return None, "depfile omitted translation unit"

    digest = hashlib.sha256()
    digest.update(f"format={CACHE_FORMAT_VERSION}\n".encode())
    digest.update(f"clang_tidy_version={clang_tidy_version}\n".encode())
    digest.update(f"plugin_sha256={plugin_sha256}\n".encode())
    digest.update(f"checks={checks_arg}\n".encode())
    digest.update(f"tu={normalize_path(resolved_tu, roots)}\n".encode())
    digest.update(f"cwd={normalize_path(entry.directory, roots)}\n".encode())
    for arg in normalize_compile_args(entry.arguments, roots):
        digest.update(f"arg={arg}\n".encode())
    for cfg in collect_clang_tidy_configs(resolved_tu, repo_root):
        digest.update(
            f"cfg={normalize_path(cfg, roots)}:{file_hashes.digest(cfg)}\n".encode()
        )
    for norm_dep in sorted(resolved_deps):
        dep_path = resolved_deps[norm_dep]
        digest.update(f"dep={norm_dep}:{file_hashes.digest(dep_path)}\n".encode())
    return digest.hexdigest(), None


def load_pass_cache(cache_dir: Path) -> dict[str, str]:
    """Load passing TU digests from cache_dir.

    A corrupt or incompatible cache file is treated as empty so linting fails
    open to full analysis rather than masking diagnostics or breaking CI.
    """
    cache_file = cache_dir / CACHE_FILE_NAME
    if not cache_file.is_file():
        return {}
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        if (
            not isinstance(data, dict)
            or data.get("format_version") != CACHE_FORMAT_VERSION
            or not isinstance(data.get("entries"), dict)
        ):
            raise ValueError("incompatible cache schema")
        entries: dict[str, str] = {}
        for key, value in data["entries"].items():
            if isinstance(key, str) and isinstance(value, str):
                entries[key] = value
        return entries
    except (OSError, ValueError, TypeError) as exc:
        sys.stderr.write(
            f"Ignoring unreadable clang-tidy cache at {cache_file}: {exc}\n"
        )
        return {}


def save_pass_cache(
    cache_dir: Path,
    existing: dict[str, str],
    verified: dict[str, str],
    prune: bool,
    max_entries: int = MAX_CACHE_ENTRIES,
) -> None:
    """Atomically write passing TU digests to cache_dir.

    Preserves insertion/recency order in JSON (without sort_keys) and refreshes
    re-verified digests to the tail so unpruned caches evict oldest entries
    rather than lexicographically smallest digests.
    """
    if prune:
        merged = dict(verified)
    else:
        merged = {k: v for k, v in existing.items() if k not in verified}
        merged.update(verified)
        if len(merged) > max_entries:
            keys = list(merged.keys())[-max_entries:]
            merged = {k: merged[k] for k in keys}

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / CACHE_FILE_NAME
    payload = json.dumps(
        {"format_version": CACHE_FORMAT_VERSION, "entries": merged},
        indent=2,
    )
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{CACHE_FILE_NAME}.", suffix=".tmp", dir=cache_dir
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(f"{payload}\n", encoding="utf-8")
        os.replace(tmp_path, cache_file)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _display_path(path: Path, repo_root: Path) -> str:
    resolved = path.resolve()
    repo_prefix = repo_root.resolve()
    return (
        resolved.relative_to(repo_prefix).as_posix()
        if resolved.is_relative_to(repo_prefix)
        else str(resolved)
    )


def run_clang_tidy(
    files: list[Path],
    plugin_path: Path,
    build_dir: Path,
    toolchain: LlvmToolchain,
    all_checks: bool,
    jobs: int,
    cache_dir: Path | None = None,
    prune_cache: bool = False,
    repo_root: Path = REPO_ROOT,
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

    # Run the largest translation units first so the slowest files do not sit
    # alone in the tail when parallel workers drain.
    ordered_files = sorted(
        files,
        key=lambda path: (-path.stat().st_size, _display_path(path, repo_root)),
    )
    checks_arg = "--checks=tokenspeed-*" if all_checks else "--checks=-*,tokenspeed-*"
    workers = max(1, jobs)
    wall_start = time.monotonic()

    existing_cache: dict[str, str] = {}
    verified_keys: dict[str, str] = {}
    cached_hits: list[Path] = []
    to_run: list[tuple[Path, str | None]] = []
    uncacheable_count = 0

    if cache_dir is not None:
        existing_cache = load_pass_cache(cache_dir)
        compile_index = load_compile_database(compile_db)
        clang_tidy_version = _run_capture([str(toolchain.clang_tidy), "--version"])
        plugin_sha256 = hashlib.sha256(plugin_path.read_bytes()).hexdigest()
        file_hashes = _FileHashCache()

        key_start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="scheduler-tidy-deps-") as dep_tmp:
            dep_dir = Path(dep_tmp)

            def key_one(
                item: tuple[int, Path],
            ) -> tuple[Path, str | None, str | None]:
                idx, path = item
                key, reason = compute_tu_cache_key(
                    tu_path=path,
                    compile_index=compile_index,
                    toolchain=toolchain,
                    clang_tidy_version=clang_tidy_version,
                    plugin_sha256=plugin_sha256,
                    checks_arg=checks_arg,
                    repo_root=repo_root,
                    build_dir=build_dir,
                    file_hashes=file_hashes,
                    depfile_dir=dep_dir,
                    depfile_id=idx,
                )
                return path, key, reason

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                keyed = list(pool.map(key_one, enumerate(ordered_files)))

        for path, key, reason in keyed:
            rel = _display_path(path, repo_root)
            if key is None:
                uncacheable_count += 1
                to_run.append((path, None))
                print(
                    f"UNCACHED {rel} ({reason})",
                    flush=True,
                )
            elif key in existing_cache:
                cached_hits.append(path)
                verified_keys[key] = rel
            else:
                to_run.append((path, key))
        key_elapsed = time.monotonic() - key_start
        print(
            f"clang-tidy cache: {len(cached_hits)} hit, "
            f"{len(to_run) - uncacheable_count} miss, {uncacheable_count} uncacheable "
            f"across {len(ordered_files)} files ({key_elapsed:.1f}s)",
            flush=True,
        )
    else:
        to_run = [(path, None) for path in ordered_files]

    output_lock = threading.Lock()

    def check_one(
        item: tuple[Path, str | None],
    ) -> tuple[Path, str | None, int, str, str, float]:
        path, cache_key = item
        rel = _display_path(path, repo_root)
        with output_lock:
            print(f"clang-tidy: {rel}", flush=True)
        started = time.monotonic()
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
        return (
            path,
            cache_key,
            proc.returncode,
            proc.stdout,
            proc.stderr,
            time.monotonic() - started,
        )

    failed = False
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(check_one, to_run))

    for path, cache_key, returncode, stdout, stderr, elapsed in results:
        rel = _display_path(path, repo_root)
        if stdout:
            sys.stdout.write(stdout)
        if returncode != 0:
            failed = True
            if stderr:
                sys.stderr.write(stderr)
            sys.stderr.write(f"FAILED {rel} (exit {returncode}, {elapsed:.1f}s)\n")
        else:
            print(f"OK {rel} ({elapsed:.1f}s)")
            # Only cache strictly clean passes with zero stdout diagnostics.
            if cache_key is not None and not stdout.strip():
                verified_keys[cache_key] = rel

    if cache_dir is not None and (verified_keys or (prune_cache and not failed)):
        # Never prune away existing entries after a partial failure.
        save_pass_cache(
            cache_dir=cache_dir,
            existing=existing_cache,
            verified=verified_keys,
            prune=prune_cache and not failed,
        )

    total_elapsed = time.monotonic() - wall_start
    print(
        f"clang-tidy summary: {len(ordered_files)} files "
        f"({len(cached_hits)} cached, {len(to_run)} analyzed, "
        f"{'FAILED' if failed else 'PASSED'}) in {total_elapsed:.1f}s",
        flush=True,
    )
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
        "--all-files",
        action="store_true",
        help="Check all tracked scheduler C++ translation units outside tests/clang_tidy/.",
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
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional directory for the per-TU content-addressed clang-tidy pass cache.",
    )
    parser.add_argument(
        "--prune-cache",
        action="store_true",
        help="Replace the saved cache with only the digests verified by this run (requires --cache-dir).",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=os.cpu_count() or 1,
        help="Number of parallel clang-tidy workers.",
    )
    args = parser.parse_args(argv)

    if args.prune_cache and args.cache_dir is None:
        parser.error("--prune-cache requires --cache-dir")

    has_lint_targets = bool(args.all_files or args.changed or args.files)
    if not (args.build_only or args.test or has_lint_targets):
        parser.error(
            "specify --test, --build-only, --changed, --all-files, or one or more files"
        )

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

    if args.build_only and not has_lint_targets:
        return 0

    targets: list[Path] = []
    if args.all_files:
        targets.extend(collect_all_translation_units())
    if args.changed:
        targets.extend(collect_changed_files(args.base))
    if args.files:
        targets.extend(resolve_explicit_files(args.files))

    if has_lint_targets:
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
            cache_dir=args.cache_dir,
            prune_cache=args.prune_cache,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
