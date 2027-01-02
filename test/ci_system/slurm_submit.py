#!/usr/bin/env python3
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

"""Select and submit existing TokenSpeed CI YAML tasks through Slurm/Pyxis."""

from __future__ import annotations

import argparse
import contextlib
import filecmp
import html
import json
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Iterable

from pipeline import (
    build_matrix,
    get_default_runner_env,
    normalize_task,
    resolve_optional_for_label,
    validate_gb300_runner_alias,
)
from slurm_pack_admission import BORROW_COMMENT, gb300_pack_slot, pack_started

GPU_RE = re.compile(r"(?:^|-)([1-9]\d*)gpu(?:-|$)")
SNAPSHOT_RE = re.compile(
    r"^(?P<commit>[0-9a-f]{40})(?:-(?P<base>[0-9a-f]{40})-repository)?\.tar$"
)
TASK_TYPES = {"ut", "eval", "perf"}
DEFAULT_TASK_TYPES = {"eval", "perf"}
PR_RE = re.compile(
    r"^(?:https://github\.com/"
    r"(?P<owner>[A-Za-z0-9._-]+)/(?P<repo>[A-Za-z0-9._-]+)/pull/)?"
    r"(?P<number>\d+)/?$"
)
REPOSITORY_RE = re.compile(r"^(?P<owner>[A-Za-z0-9._-]+)/(?P<repo>[A-Za-z0-9._-]+)$")
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
PYTEST_SUMMARY_RE = re.compile(r"=+ short test summary info =+")
# pytest puts one space before the test name. Captured log records pad the level
# ("ERROR    module:file.py:12 message") and do not say which test failed.
PYTEST_FAILURE_RE = re.compile(r"(?:FAILED|ERROR) \S")
# `run_unittest_files` in ci_utils.py prints this line before a file's output.
SUITE_OUTPUT_RE = re.compile(r"Output \(\d+/\d+\): (.+)")
MAX_REPORTED_FAILURES = 10
TERMINAL_STATES = frozenset(
    {
        "BOOT_FAIL",
        "CANCELLED",
        "COMPLETED",
        "DEADLINE",
        "FAILED",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "PREEMPTED",
        "TIMEOUT",
    }
)


@dataclass(frozen=True)
class Task:
    config: str
    name: str
    task_type: str
    runner: str
    gpus: int
    nodes: int = 1
    declared_runner: str | None = None


@dataclass(frozen=True)
class Submission:
    task: Task
    job_id: str
    log: Path
    slot: int | None = None
    optional: bool = False


@dataclass(frozen=True)
class PackedTask:
    task: Task
    optional: bool
    changed_paths: str | None


def load_task_pack(repo: Path, manifest: Path) -> list[PackedTask]:
    entries = json.loads(manifest.read_text())
    if not isinstance(entries, list) or not 1 <= len(entries) <= 4:
        raise ValueError("a GB200 task pack must contain 1..4 unit tests")
    packed = []
    for entry in entries:
        task = load_task(repo, entry["config"], entry["runner"])
        data = normalize_task(repo / task.config, repo)
        if (
            task.runner not in {"b200-1gpu", "b200-2gpu"}
            or task.task_type != "ut"
            or task.nodes != 1
            or data.get("workflow_stage") != "unit-test"
        ):
            raise ValueError(
                "only single-node B200 1-GPU or 2-GPU unit tests can be packed"
            )
        changed_paths = entry.get("changed_paths")
        if changed_paths is not None and not isinstance(changed_paths, str):
            raise ValueError("changed_paths must be a string")
        packed.append(
            PackedTask(
                task,
                resolve_optional_for_label(data.get("optional"), task.runner),
                changed_paths,
            )
        )
    if len({item.task.gpus for item in packed}) != 1:
        raise ValueError("a task pack must use the same GPU count for every task")
    if sum(item.task.gpus for item in packed) > 4:
        raise ValueError("a task pack must not exceed four GPUs")
    if len({item.task.config for item in packed}) != len(packed):
        raise ValueError("a task pack must not repeat a task")
    return packed


def gpu_count(runner: str) -> int:
    matches = GPU_RE.findall(runner)
    if len(matches) != 1:
        raise ValueError(f"runner {runner!r} must contain one '<N>gpu' segment")
    return int(matches[0])


def parse_snapshot_name(name: str) -> tuple[str, str | None]:
    match = SNAPSHOT_RE.fullmatch(name)
    if not match:
        raise ValueError("invalid retained snapshot path")
    return match.group("commit"), match.group("base")


def kernel_benchmark_required_sm(repo: Path, data: dict) -> str | None:
    if data.get("workflow_stage") != "kernel-benchmark":
        return None
    command = str(data.get("perf", {}).get("command", ""))
    match = re.search(r"--suite\s+([^\s'\"\\]+)", command)
    if not match:
        return None
    suite_path = (repo / match.group(1)).resolve()
    try:
        suite_path.relative_to(repo.resolve())
    except ValueError:
        return None
    if not suite_path.is_file():
        return None
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    environment = suite.get("environment") or {}
    if environment.get("vendor") != "nvidia":
        return None
    arch = environment.get("arch")
    if not isinstance(arch, str) or not re.fullmatch(r"\d+\.\d+", arch):
        return None
    return f"sm{arch.replace('.', '')}"


def kernel_benchmark_runner_error(
    repo: Path,
    relative: str,
    data: dict,
    declared_runner: str,
    effective_runner: str,
) -> str | None:
    if data.get("workflow_stage") != "kernel-benchmark":
        return None
    effective_sm = get_default_runner_env(effective_runner).get("SM")
    required_sm = kernel_benchmark_required_sm(repo, data)
    if required_sm is not None and effective_sm != required_sm:
        return (
            f"{relative}: kernel benchmark requires {required_sm}, "
            f"not {effective_runner!r} ({effective_sm or 'unknown'})"
        )
    declared_sm = get_default_runner_env(declared_runner).get("SM")
    if (
        effective_runner != declared_runner
        and declared_sm is not None
        and effective_sm != declared_sm
    ):
        return (
            f"{relative}: kernel benchmark runner {declared_runner!r} ({declared_sm}) "
            f"cannot run on {effective_runner!r} ({effective_sm or 'unknown'})"
        )
    return None


def load_task(
    repo: Path,
    config: str,
    runner: str | None = None,
    effective_runner: str | None = None,
) -> Task:
    path = (repo / config).resolve()
    try:
        relative = path.relative_to(repo).as_posix()
    except ValueError as exc:
        raise ValueError("--config must be inside the repository") from exc
    data = normalize_task(path, repo)
    if data["type"] not in TASK_TYPES:
        raise ValueError(f"unsupported task type {data['type']!r}")
    labels = list(data["runner"]["labels"])
    if runner is None:
        if len(labels) != 1:
            raise ValueError("task has multiple runners; pass --runner")
        runner = labels[0]
    if runner not in labels:
        raise ValueError(f"{runner!r} is not declared by {relative}")
    declared_runner = runner
    if effective_runner is not None:
        runner = validate_gb300_runner_alias(declared_runner, effective_runner)
    benchmark_error = kernel_benchmark_runner_error(
        repo, relative, data, declared_runner, runner
    )
    if benchmark_error is not None:
        raise ValueError(benchmark_error)
    gpus = gpu_count(runner)
    slurm = data.get("slurm", {})
    nodes = int(slurm.get("nodes", 1))
    gpus_per_node = int(slurm.get("gpus_per_node", gpus))
    if gpus_per_node != gpus:
        raise ValueError(
            f"{relative}: slurm.gpus_per_node={gpus_per_node} does not match "
            f"runner {runner!r} ({gpus} GPUs)"
        )
    return Task(
        relative,
        str(data["name"]),
        str(data["type"]),
        runner,
        gpus,
        nodes,
        declared_runner if effective_runner is not None else None,
    )


def parse_runner_alias(value: str) -> tuple[str, str]:
    declared, separator, effective = value.partition("=")
    if not separator or not declared or not effective:
        raise ValueError("--runner-alias must be DECLARED=EFFECTIVE")
    return declared, effective


def task_matches(repo: Path, task: Task, patterns: list[str]) -> bool:
    if not patterns:
        return True
    data = normalize_task(repo / task.config, repo)
    commands = [
        str(data.get(stage, {}).get("command", ""))
        for stage in ("server", "ut", "eval", "perf")
    ]
    haystack = "\n".join([task.config, task.name, *commands]).lower()
    return any(pattern.lower() in haystack for pattern in patterns)


def select_tasks(args: argparse.Namespace, repo: Path) -> list[Task]:
    runners = args.runner or []
    runner_aliases = getattr(args, "runner_alias", None) or []
    task_types = set(args.task_types or DEFAULT_TASK_TYPES)
    patterns = args.match or []
    excluded_patterns = getattr(args, "exclude_match", None) or []

    def matches_filters(task: Task) -> bool:
        return task_matches(repo, task, patterns) and (
            not excluded_patterns or not task_matches(repo, task, excluded_patterns)
        )

    if args.config:
        if runners and runner_aliases:
            raise ValueError("--runner and --runner-alias cannot be combined")
        if runner_aliases:
            parsed_aliases = [parse_runner_alias(value) for value in runner_aliases]
            declared_runners = [declared for declared, _ in parsed_aliases]
            if len(declared_runners) != len(set(declared_runners)):
                raise ValueError("duplicate declared runner in --runner-alias")
            tasks = [
                load_task(repo, args.config, *runner_alias)
                for runner_alias in parsed_aliases
            ]
        else:
            tasks = (
                [load_task(repo, args.config, runner) for runner in runners]
                if runners
                else [load_task(repo, args.config)]
            )
        tasks = [
            task
            for task in tasks
            if task.task_type in task_types and matches_filters(task)
        ]
        if not tasks:
            raise ValueError("the selected config does not match the task filters")
        return tasks
    if runners and runner_aliases:
        raise ValueError("--runner and --runner-alias cannot be combined")
    aliases: dict[str, str] = {}
    for value in runner_aliases:
        declared, effective = parse_runner_alias(value)
        if declared in aliases:
            raise ValueError(f"duplicate runner alias for {declared!r}")
        aliases[declared] = effective
    selected_runners = runners or list(aliases)
    if not selected_runners:
        raise ValueError("--all requires --runner or --runner-alias")
    matrix = build_matrix(repo / "test/ci", repo, args.trigger, "all", None, "all")
    tasks = []
    for item in matrix["include"]:
        if item["type"] not in task_types or item["runner"] not in selected_runners:
            continue
        effective = aliases.get(item["runner"])
        data = normalize_task(repo / item["config"], repo)
        if (
            kernel_benchmark_runner_error(
                repo,
                item["config"],
                data,
                item["runner"],
                effective or item["runner"],
            )
            is not None
        ):
            continue
        tasks.append(load_task(repo, item["config"], item["runner"], effective))
    tasks = [task for task in tasks if matches_filters(task)]
    if not tasks:
        raise ValueError("no tasks match the requested runners and filters")
    return tasks


def parse_pr_number(value: str) -> int:
    match = PR_RE.fullmatch(value)
    if not match:
        raise ValueError(
            "--pr must be a pull request number or GitHub pull request URL"
        )
    return int(match.group("number"))


def source_pr_url(value: str) -> str | None:
    match = PR_RE.fullmatch(value)
    if not match:
        raise ValueError(
            "--pr must be a pull request number or GitHub pull request URL"
        )
    owner = match.group("owner")
    repo = match.group("repo")
    if owner is None or repo is None:
        repository_match = REPOSITORY_RE.fullmatch(
            os.environ.get("GITHUB_REPOSITORY", "")
        )
        if repository_match:
            owner = repository_match.group("owner")
            repo = repository_match.group("repo")
    if owner is not None and repo is not None:
        return f"https://github.com/{owner}/{repo}/pull/{match.group('number')}"
    return None


def source_pr_summary(value: str) -> str:
    number = parse_pr_number(value)
    url = source_pr_url(value)
    if url is not None:
        return f"**Target PR:** [#{number}]({url})"
    return f"**Target PR:** #{number}"


def print_target(repo: Path, source_pr: str | None, test_commit: str) -> None:
    if source_pr is None:
        print("Target: current checkout", flush=True)
        print(f"Target commit: {test_commit}", flush=True)
        return

    number = parse_pr_number(source_pr)
    print(f"Target: PR #{number}", flush=True)
    url = source_pr_url(source_pr)
    if url is not None:
        print(f"Link: {url}", flush=True)
    try:
        target_commit = git(repo, "rev-parse", "HEAD^2")
        base_commit = git(repo, "rev-parse", "HEAD^1")
    except subprocess.CalledProcessError:
        print(f"Target commit: {test_commit}", flush=True)
        return
    print(f"Target commit: {target_commit}", flush=True)
    print(f"Merged test commit: {test_commit}", flush=True)
    print(f"Base commit: {base_commit}", flush=True)


@contextlib.contextmanager
def pr_worktree(repo: Path, value: str):
    number = parse_pr_number(value)
    if git(repo, "rev-parse", "--is-shallow-repository") == "true":
        raise ValueError(
            "cannot merge a pull request from a shallow checkout; "
            "use actions/checkout with fetch-depth: 0 or unshallow the repository"
        )
    temporary = Path(tempfile.mkdtemp(prefix=f"tokenspeed-pr-{number}-"))
    reference = f"refs/tokenspeed-slurm/pr-{number}-{os.getpid()}"
    try:
        git(repo, "fetch", "origin", f"refs/pull/{number}/head:{reference}")
        git(repo, "worktree", "add", "--detach", str(temporary), "HEAD")
        environment = os.environ.copy()
        environment.setdefault("GIT_AUTHOR_NAME", "TokenSpeed Slurm")
        environment.setdefault("GIT_AUTHOR_EMAIL", "slurm@tokenspeed.local")
        environment.setdefault("GIT_COMMITTER_NAME", environment["GIT_AUTHOR_NAME"])
        environment.setdefault("GIT_COMMITTER_EMAIL", environment["GIT_AUTHOR_EMAIL"])
        subprocess.run(
            ["git", "-C", str(temporary), "merge", "--no-ff", "--no-edit", reference],
            check=True,
            capture_output=True,
            text=True,
            env=environment,
        )
        yield temporary
    finally:
        subprocess.run(
            ["git", "-C", str(repo), "worktree", "remove", "--force", str(temporary)],
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["git", "-C", str(repo), "update-ref", "-d", reference],
            capture_output=True,
            text=True,
        )
        shutil.rmtree(temporary, ignore_errors=True)


def print_tasks(tasks: list[Task]) -> None:
    print("TYPE\tRUNNER\tNODES\tGPUS/NODE\tCONFIG\tNAME")
    for task in tasks:
        print(
            f"{task.task_type}\t{task.runner}\t{task.nodes}\t{task.gpus}\t"
            f"{task.config}\t{task.name}"
        )


def git(repo: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def snapshot(repo: Path, artifact_root: Path, commit: str) -> Path:
    if git(repo, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("commit tracked changes before submitting")
    target = artifact_root / "snapshots" / f"{commit}.tar"
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        dir=target.parent, prefix=f"{commit}.", suffix=".tmp"
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        subprocess.run(
            ["git", "-C", str(repo), "archive", f"--output={temporary}", commit],
            check=True,
        )
        try:
            # Never replace an inode that another NFS client may be reading.
            os.link(temporary, target)
        except FileExistsError as error:
            if not stat.S_ISREG(target.lstat().st_mode) or not filecmp.cmp(
                temporary, target, shallow=False
            ):
                raise ValueError(
                    f"Existing snapshot does not match {commit}: {target}"
                ) from error
    finally:
        temporary.unlink(missing_ok=True)
    return target


def comparison_snapshot_path(
    artifact_root: Path, commit: str, base_revision: str
) -> Path:
    return artifact_root / "snapshots" / f"{commit}-{base_revision}-repository.tar"


def _streams_equal(first, second) -> bool:
    while True:
        chunk_a = first.read(65536)
        chunk_b = second.read(65536)
        if chunk_a != chunk_b:
            return False
        if not chunk_a:
            return True


def _git_failure_detail(action: str, result: subprocess.CompletedProcess[str]) -> str:
    detail = (result.stderr or result.stdout or "").strip()
    if detail:
        return f"git {action} failed: {detail}"
    return f"git {action} exited with {result.returncode}"


def _verify_comparison_snapshot(
    target: Path,
    expected_tree: Path,
    commit: str,
    base_revision: str,
    base_ref: str,
) -> str | None:
    try:
        if not stat.S_ISREG(target.lstat().st_mode):
            return "not a regular file"
        with (
            tarfile.open(target) as actual,
            tarfile.open(expected_tree) as expected,
        ):
            if actual.pax_headers.get("comment") != commit:
                return "archive commit header mismatch"
            expected_members = expected.getmembers()
            actual_members = actual.getmembers()
            if len(actual_members) != len(expected_members) + 2:
                return "archive member count mismatch"
            bundle_member, revision_member = actual_members[-2], actual_members[-1]
            if (
                bundle_member.name != ".slurm/repository.bundle"
                or not bundle_member.isreg()
                or revision_member.name != ".slurm/base-revision"
                or not revision_member.isreg()
            ):
                return "missing repository metadata members"
            for expected_member, actual_member in zip(
                expected_members, actual_members[:-2]
            ):
                if (
                    actual_member.name,
                    actual_member.type,
                    actual_member.size,
                    actual_member.mode,
                    actual_member.linkname,
                ) != (
                    expected_member.name,
                    expected_member.type,
                    expected_member.size,
                    expected_member.mode,
                    expected_member.linkname,
                ):
                    return f"archive member mismatch: {expected_member.name}"
                if expected_member.isreg():
                    expected_stream = expected.extractfile(expected_member)
                    actual_stream = actual.extractfile(actual_member)
                    if (
                        expected_stream is None
                        or actual_stream is None
                        or not _streams_equal(expected_stream, actual_stream)
                    ):
                        return f"archive content mismatch: {expected_member.name}"
            revision_stream = actual.extractfile(revision_member)
            if (
                revision_stream is None
                or revision_stream.read() != f"{base_revision}\n".encode()
            ):
                return "base revision metadata mismatch"
            bundle_stream = actual.extractfile(bundle_member)
            if bundle_stream is None:
                return "missing repository bundle stream"
            with tempfile.TemporaryDirectory() as directory:
                bundle_path = Path(directory) / "repository.bundle"
                with bundle_path.open("wb") as output:
                    shutil.copyfileobj(bundle_stream, output)
                listed = subprocess.run(
                    ["git", "bundle", "list-heads", str(bundle_path)],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if listed.returncode != 0:
                    return _git_failure_detail("bundle list-heads", listed)
                heads = {}
                for line in listed.stdout.splitlines():
                    sha, _, ref = line.partition(" ")
                    if ref:
                        heads[ref] = sha
                if heads.get("HEAD") != commit or heads.get(base_ref) != base_revision:
                    return "bundle heads mismatch"
                bare = Path(directory) / "bare"
                init = subprocess.run(
                    ["git", "init", "-q", "--bare", str(bare)],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if init.returncode != 0:
                    return _git_failure_detail("init --bare", init)
                unbundle = subprocess.run(
                    [
                        "git",
                        f"--git-dir={bare}",
                        "bundle",
                        "unbundle",
                        str(bundle_path),
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if unbundle.returncode != 0:
                    return _git_failure_detail("bundle unbundle", unbundle)
                rev_list = subprocess.run(
                    [
                        "git",
                        f"--git-dir={bare}",
                        "rev-list",
                        "--objects",
                        commit,
                        base_revision,
                    ],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                if rev_list.returncode != 0:
                    return _git_failure_detail("rev-list --objects", rev_list)
    except (OSError, tarfile.TarError) as exc:
        return str(exc)
    return None


def comparison_snapshot(repo: Path, artifact_root: Path, commit: str) -> Path:
    if git(repo, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("commit tracked changes before submitting")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("commit must be a 40-hex commit SHA")
    if git(repo, "rev-parse", "HEAD") != commit:
        raise ValueError("comparison snapshot commit must match HEAD")
    base_revision = git(repo, "rev-parse", "origin/main")
    base_ref = git(repo, "rev-parse", "--symbolic-full-name", "origin/main")
    target = comparison_snapshot_path(artifact_root, commit, base_revision)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        dir=target.parent, prefix=f"{commit}.", suffix=".tmp"
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        subprocess.run(
            ["git", "-C", str(repo), "archive", f"--output={temporary}", commit],
            check=True,
        )
        if target.exists() or target.is_symlink():
            mismatch = _verify_comparison_snapshot(
                target, temporary, commit, base_revision, base_ref
            )
            if mismatch is not None:
                raise ValueError(
                    f"Existing snapshot does not match {commit}: {target} ({mismatch})"
                )
            return target
        with tempfile.TemporaryDirectory(dir=target.parent) as directory:
            bundle = Path(directory) / "repository.bundle"
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo),
                    "bundle",
                    "create",
                    str(bundle),
                    "HEAD",
                    "origin/main",
                ],
                check=True,
            )
            revision = Path(directory) / "base-revision"
            revision.write_text(base_revision + "\n")

            def normalize_member(info: tarfile.TarInfo) -> tarfile.TarInfo:
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                info.mtime = 0
                info.mode = 0o644
                return info

            with tarfile.open(temporary, "a") as archive:
                archive.add(
                    bundle,
                    arcname=".slurm/repository.bundle",
                    filter=normalize_member,
                )
                archive.add(
                    revision,
                    arcname=".slurm/base-revision",
                    filter=normalize_member,
                )
        try:
            # Never replace an inode that another NFS client may be reading.
            os.link(temporary, target)
        except FileExistsError as error:
            with tempfile.TemporaryDirectory(dir=target.parent) as directory:
                expected_tree = Path(directory) / "tree.tar"
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(repo),
                        "archive",
                        f"--output={expected_tree}",
                        commit,
                    ],
                    check=True,
                )
                mismatch = _verify_comparison_snapshot(
                    target, expected_tree, commit, base_revision, base_ref
                )
                if mismatch is not None:
                    raise ValueError(
                        f"Existing snapshot does not match {commit}: {target} "
                        f"({mismatch})"
                    ) from error
    finally:
        temporary.unlink(missing_ok=True)
    return target


def shell_array(name: str, values: list[str]) -> str:
    body = "\n".join(f"  {shlex.quote(value)}" for value in values)
    return f"{name}=(\n{body}\n)"


def harden_bootstrap(script: str) -> str:
    """Update only the download step in a retained Slurm script."""
    original = (
        "python3 -m pip install --no-cache-dir "
        '--target=/tmp/tokenspeed-ci-python "PyYAML>=6,<7"; '
    )
    # No single quotes: this text is inside a shlex-quoted bash command.
    hardened = (
        "for pip_attempt in 1 2 3; do "
        "python3 -m pip install --timeout 120 --progress-bar off "
        '--target=/tmp/tokenspeed-ci-python "PyYAML>=6,<7" && break; '
        'echo "PyYAML install failed ($pip_attempt/3)" >&2; '
        '[ "$pip_attempt" = 3 ] && exit 1; sleep 10; done; '
    )
    if original not in script and hardened not in script:
        print(
            "Unrecognized PyYAML bootstrap; retained script left unchanged.",
            file=sys.stderr,
        )
    return script.replace(original, hardened)


def render_script(
    task: Task,
    source: Path,
    run_root: Path,
    cache: Path,
    image: str,
    *,
    source_sha: str,
    comparison: bool,
    slot: int | None = None,
    changed_paths: str | None = None,
    pr_number: str | None = None,
    merge_sha: str | None = None,
) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", source_sha):
        raise ValueError(f"source_sha must be a 40-hex commit SHA, got {source_sha!r}")
    suffix = "" if slot is None else f"-{slot}"
    result_suffix = "" if slot is None else f"/{slot}"
    task_env = (
        ""
        if changed_paths is None
        else (f"export TOKENSPEED_CI_CHANGED_PATHS={shlex.quote(changed_paths)}\n")
    )
    if comparison:
        if task.nodes != 1:
            raise ValueError("kernel benchmark comparisons require one Slurm node")
        task_env += "export BASE_REF=origin/main\nexport CANDIDATE_REF=HEAD\n"
        if pr_number is not None:
            task_env += f"export PR_NUMBER={shlex.quote(pr_number)}\n"
        if merge_sha is not None:
            task_env += f"export MERGE_SHA={shlex.quote(merge_sha)}\n"
    pipeline = [
        "python3",
        "test/ci_system/pipeline.py",
        "execute",
        f"--config={task.config}",
        f"--runner={task.declared_runner or task.runner}",
        "--work-dir=/workspace",
        "--setup-mode=slurm",
        "--print-plan",
    ]
    if task.declared_runner is not None:
        pipeline.append(f"--runner-override={task.runner}")
    # Compile caches are per node. Nodes share the cache mount over NFS, so a
    # kernel that two nodes compile at once is rewritten under the other
    # node's reader, which fails with ESTALE or a bus error on a mapped file.
    bootstrap = (
        'node_cache="/home/runner/.cache/nodes/'
        '${SLURMD_NODENAME:?Slurm sets SLURMD_NODENAME on every node}"; '
        # FlashInfer appends .cache/flashinfer to this base, ignoring
        # XDG_CACHE_HOME.
        'export FLASHINFER_WORKSPACE_BASE="$node_cache"; '
        # Triton otherwise caches in the discarded container home.
        'export TRITON_CACHE_DIR="$node_cache/triton"; '
        'export LD_LIBRARY_PATH="/opt/tokenspeed-cuda-runtime'
        '${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"; '
        'if ! python3 -c "import yaml" >/dev/null 2>&1; then '
        "python3 -m pip install --no-cache-dir "
        '--target=/tmp/tokenspeed-ci-python "PyYAML>=6,<7"; '
        'export PYTHONPATH="/tmp/tokenspeed-ci-python'
        '${PYTHONPATH:+:${PYTHONPATH}}"; fi; exec "$@"'
    )
    container_args = [
        "--unbuffered",
        "--kill-on-bad-exit=1",
        "--export=ALL",
        f"--container-image={image}",
        "--container-workdir=/workspace",
        "--no-container-entrypoint",
        "--no-container-mount-home",
        "--container-writable",
        "--container-remap-root",
        "--container-env=SLURM_JOB_ID,RUNNER_NAME,HF_TOKEN,"
        "HUGGING_FACE_HUB_TOKEN,HF_HOME,XDG_CACHE_HOME,SLURMD_NODENAME,"
        "INSTALL_TOKENSPEED_MLA_FROM_SOURCE,TOKENSPEED_CI_SOURCE_SHA,"
        "TOKENSPEED_KERNEL_TEST_PART,"
        "TOKENSPEED_CI_CHANGED_PATHS,MAX_JOBS,CMAKE_BUILD_PARALLEL_LEVEL,CARGO_BUILD_JOBS,"
        "BASE_REF,CANDIDATE_REF,PR_NUMBER,MERGE_SHA,"
        "GITHUB_REPOSITORY,GITHUB_RUN_ID,GITHUB_RUN_ATTEMPT,"
        "SLURM_STEP_ID,SLURM_STEP_NUM_NODES,SLURM_STEP_NODELIST,SLURM_NODEID,"
        "SLURM_PROCID,SLURM_LOCALID",
    ]
    gpu_device_mounts = ""
    local_model_mounts = ""
    if task.runner.startswith(("gb300-", "slurm-gb300-")):
        local_model_mounts = r"""
# GB300 nodes keep large model snapshots on their local RAID.  Keep the
# source configurable for other coordinators while exposing one stable path
# to server containers.
local_user="${USER:-$(id -un)}"
local_model_root="${TS_CI_LOCAL_MODEL_ROOT:-/scratch/${local_user}-models}"
if [ -d "$local_model_root" ]; then
  model_mounts+=("$local_model_root:/models:ro")
fi
"""
        gpu_device_mounts = r"""
# The GB300 Pyxis hook does not expose allocated device nodes.
gpu_ids="${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}"
IFS=',' read -ra visible_gpus <<< "$gpu_ids"
mounted_gpu_count=0
for token in "${visible_gpus[@]}"; do
  if [[ "$token" =~ ^[0-9]+$ ]]; then
    first_gpu=$((10#$token))
    last_gpu=$first_gpu
  elif [[ "$token" =~ ^([0-9]+)-([0-9]+)$ ]]; then
    first_gpu=$((10#${BASH_REMATCH[1]}))
    last_gpu=$((10#${BASH_REMATCH[2]}))
  else
    continue
  fi
  for ((gpu = first_gpu; gpu <= last_gpu; gpu++)); do
    device="/dev/nvidia$gpu"
    if [ -e "$device" ]; then
      gpu_mounts+=("$device:$device")
      mounted_gpu_count=$((mounted_gpu_count + 1))
    fi
  done
done
if ((mounted_gpu_count == 0)); then
  echo "No NVIDIA device nodes matched Slurm GPU allocation: ${gpu_ids:-<unset>}" >&2
  exit 2
fi
for device in \
  /dev/nvidiactl \
  /dev/nvidia-uvm \
  /dev/nvidia-uvm-tools \
  /dev/nvidia-nvswitchctl \
  /dev/nvidia-caps \
  /dev/nvidia-caps-imex-channels; do
  [ ! -e "$device" ] || gpu_mounts+=("$device:$device")
done
"""
    common = f"""#!/usr/bin/env bash
set -euo pipefail

export RUNNER_NAME="slurm-${{SLURM_JOB_ID}}{suffix}"
export TOKENSPEED_CI_SOURCE_SHA={shlex.quote(source_sha)}
export HF_HOME=/home/runner/.cache/huggingface
export XDG_CACHE_HOME=/home/runner/.cache
# Slurm uses declared task labels, not the ARC runner family alias.
unset TOKENSPEED_B200_RUNNER_LABEL
unset GITHUB_STEP_SUMMARY GITHUB_OUTPUT GITHUB_ENV GITHUB_PATH GITHUB_STATE \
  GITHUB_EVENT_PATH

{task_env}
scratch={"/tmp" if task.nodes > 1 else '"${SLURM_TMPDIR:-/tmp}"'}/tokenspeed-${{SLURM_JOB_ID}}{suffix}
src="$scratch/src"
tmp="$scratch/tmp"
run={shlex.quote(str(run_root))}/"${{SLURM_JOB_ID}}{result_suffix}"
source_archive={shlex.quote(str(source))}
mkdir -p "$run"

mounts=(
  "$run:/workspace/.ci-artifacts"
  {shlex.quote(str(cache) + ":/home/runner/.cache")}
)
model_mounts=()
gpu_mounts=()

{local_model_mounts}
{gpu_device_mounts}

# The cluster Pyxis hooks omit driver libraries and tools.
driver_dir=""
for lib in libcuda.so.1 libnvidia-ml.so.1 libnvidia-ptxjitcompiler.so.1 libnvidia-nvvm.so.4; do
  link="$(ldconfig -p 2>/dev/null | awk -v name="$lib" \
    '$1 == name && !found {{ print $NF; found = 1 }}')"
  if [ -n "$link" ] && [ -e "$link" ]; then
    path="$(readlink -f "$link")"
    [ -n "$driver_dir" ] || driver_dir="$(dirname "$path")"
    mounts+=("$path:$driver_dir/$lib:ro")
  fi
done

cudart="$(ldconfig -p 2>/dev/null | awk \
  '$1 == "libcudart.so.13" && !found {{ print $NF; found = 1 }}')"
if [ -n "$cudart" ] && [ -e "$cudart" ]; then
  mounts+=("$(dirname "$(readlink -f "$cudart")"):/opt/tokenspeed-cuda-runtime:ro")
fi
nvidia_smi="$(command -v nvidia-smi 2>/dev/null || true)"
[ -z "$nvidia_smi" ] || mounts+=("$nvidia_smi:/usr/bin/nvidia-smi:ro")
"""
    if task.nodes == 1:
        packed_resources = ""
        if slot is not None:
            timeout = 90 if task.name.startswith("ut-tokenspeed-kernel") else 60
            packed_resources = f"""
srun_args+=(--exclusive --exact --cpus-per-task="$pack_cpus_per_task"
  --mem="$pack_mem_per_task" --time={timeout} --job-name={pack_step_name(slot)})
export MAX_JOBS="$pack_cpus_per_task"
export CMAKE_BUILD_PARALLEL_LEVEL="$pack_cpus_per_task"
export CARGO_BUILD_JOBS="$pack_cpus_per_task"
"""
        srun = [
            "--nodes=1",
            "--ntasks=1",
            f"--gres=gpu:{task.gpus}",
            *container_args,
        ]
        command = [
            "bash",
            "-c",
            bootstrap,
            "tokenspeed-pipeline",
            *pipeline,
            "--result-json=/workspace/.ci-artifacts/result.json",
        ]
        comparison_checkout = (
            ""
            if not comparison
            else """
git clone --quiet "$src/.slurm/repository.bundle" "$src/repository"
git -C "$src/repository" branch -f origin/main "$(cat "$src/.slurm/base-revision")"
src="$src/repository"
mkdir -p "$src/.ci-artifacts"
"""
        )
        return common + f"""
trap 'rm -rf -- "$scratch"' EXIT
mkdir -p "$src/.ci-artifacts" "$tmp"
tar -xf "$source_archive" -C "$src"
{comparison_checkout}
mounts=("$src:/workspace" "$tmp:/tmp" "${{gpu_mounts[@]}}" "${{model_mounts[@]}}" "${{mounts[@]}}")
container_mounts="$(IFS=,; printf '%s' "${{mounts[*]}}")"
{shell_array("srun_args", srun)}
srun_args+=(--container-mounts="$container_mounts")
{packed_resources}
{shell_array("container_command", command)}
srun "${{srun_args[@]}}" "${{container_command[@]}}"
"""

    prepare_args = [
        "--overlap",
        f"--nodes={task.nodes}",
        f"--ntasks={task.nodes}",
        "--ntasks-per-node=1",
        "--gres=none",
        "--unbuffered",
        "--kill-on-bad-exit=1",
    ]
    client_prepare_args = [
        "--overlap",
        "--nodes=1",
        "--ntasks=1",
        "--gres=none",
        "--unbuffered",
        "--kill-on-bad-exit=1",
    ]
    image_prepare_args = [
        "--overlap",
        "--nodes=1",
        "--ntasks=1",
        "--gres=none",
        "--unbuffered",
        "--kill-on-bad-exit=1",
        "--export=ALL",
        f"--container-image={image}",
        "--no-container-entrypoint",
        "--no-container-mount-home",
        "--container-remap-root",
    ]
    server_srun = [
        "--overlap",
        "--label",
        f"--nodes={task.nodes}",
        f"--ntasks={task.nodes}",
        "--ntasks-per-node=1",
        f"--gres=gpu:{task.gpus}",
        *container_args,
    ]
    client_srun = [
        "--overlap",
        "--nodes=1",
        "--ntasks=1",
        "--gres=none",
        *container_args,
    ]
    cleanup_args = [
        "--overlap",
        f"--nodes={task.nodes}",
        f"--ntasks={task.nodes}",
        "--ntasks-per-node=1",
        "--gres=none",
    ]
    server_command = [
        "bash",
        "-c",
        bootstrap,
        "tokenspeed-server",
        *pipeline,
        "--serve-only",
    ]
    client_command = [
        "bash",
        "-c",
        bootstrap,
        "tokenspeed-client",
        *pipeline,
        "--external-server",
        "--result-json=/workspace/.ci-artifacts/result.json",
    ]
    return common + f"""
{shell_array("prepare_args", prepare_args)}
{shell_array("client_prepare_args", client_prepare_args)}
{shell_array("image_prepare_args", image_prepare_args)}
{shell_array("cleanup_args", cleanup_args)}

server_src="$scratch/server-src"
client_src="$scratch/client-src"
server_tmp="$scratch/server-tmp"
client_tmp="$scratch/client-tmp"
# Full-node server allocations use the same GPU device IDs on every node.
server_mounts=("$server_src:/workspace" "$server_tmp:/tmp" "${{gpu_mounts[@]}}" "${{model_mounts[@]}}" "${{mounts[@]}}")
client_mounts=("$client_src:/workspace" "$client_tmp:/tmp" "${{mounts[@]}}")
server_container_mounts="$(IFS=,; printf '%s' "${{server_mounts[*]}}")"
client_container_mounts="$(IFS=,; printf '%s' "${{client_mounts[*]}}")"
head_node="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n '1p')"
client_prepare_args+=(--nodelist="$head_node")
image_prepare_args+=(--nodelist="$head_node")

server_step_pid=""
client_step_pid=""
cleanup() {{
  status=$?
  trap - EXIT INT TERM
  for pid in "$client_step_pid" "$server_step_pid"; do
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  [ -z "$client_step_pid" ] || wait "$client_step_pid" 2>/dev/null || true
  [ -z "$server_step_pid" ] || wait "$server_step_pid" 2>/dev/null || true
  srun "${{cleanup_args[@]}}" bash -c 'rm -rf -- "$1"' tokenspeed-cleanup "$scratch" || true
  exit "$status"
}}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Import a new image digest once before every node opens the shared Enroot
# cache. Concurrent first-use imports race on the cache's final rename.
srun "${{image_prepare_args[@]}}" true

srun "${{prepare_args[@]}}" \
  bash -c 'set -euo pipefail; mkdir -p "$1/.ci-artifacts" "$2"; tar -xf "$3" -C "$1"' \
  tokenspeed-prepare "$server_src" "$server_tmp" "$source_archive"
srun "${{client_prepare_args[@]}}" \
  bash -c 'set -euo pipefail; mkdir -p "$1/.ci-artifacts" "$2"; tar -xf "$3" -C "$1"' \
  tokenspeed-client-prepare "$client_src" "$client_tmp" "$source_archive"

{shell_array("server_srun_args", server_srun)}
server_srun_args+=(--container-mounts="$server_container_mounts")
{shell_array("server_command", server_command)}
# The client step reads the server's startup spans from server.log, which
# reaches it through the shared $run mount; tee keeps them in the job log too.
srun "${{server_srun_args[@]}}" "${{server_command[@]}}" \
  > >(tee "$run/server.log") 2>&1 &
server_step_pid=$!

{shell_array("client_srun_args", client_srun)}
client_srun_args+=(--nodelist="$head_node")
client_srun_args+=(--container-mounts="$client_container_mounts")
{shell_array("client_command", client_command)}
srun "${{client_srun_args[@]}}" "${{client_command[@]}}" &
client_step_pid=$!

while kill -0 "$server_step_pid" 2>/dev/null && \
      kill -0 "$client_step_pid" 2>/dev/null; do
  sleep 2
done

set +e
if ! kill -0 "$server_step_pid" 2>/dev/null; then
  wait "$server_step_pid"
  status=$?
  [ "$status" -ne 0 ] || status=1
  echo "multi-node server step exited before the client step" >&2
else
  wait "$client_step_pid"
  status=$?
fi
set -e
exit "$status"
"""


def render_pack_script(
    packed: list[PackedTask],
    source: Path,
    run_root: Path,
    cache: Path,
    image: str,
    *,
    source_sha: str,
) -> str:
    # CPU and memory shares follow the GPU count, even for an incomplete pack.
    slots_per_node = 4 // packed[0].task.gpus
    script = f"""#!/usr/bin/env bash
set -euo pipefail
run={shlex.quote(str(run_root))}/"$SLURM_JOB_ID"
mkdir -p "$run"
touch "$run/started"
export pack_cpus_per_task=$((SLURM_CPUS_ON_NODE / {slots_per_node}))
node_memory=$(scontrol show node "$SLURMD_NODENAME" -o | awk '
  {{ for (i=1; i<=NF; i++) if ($i ~ /^RealMemory=/) {{ split($i, a, "="); print a[2] }} }}')
export pack_mem_per_task=$((node_memory / {slots_per_node}))
((pack_cpus_per_task > 0 && pack_mem_per_task > 0))
pids=()
"""
    if packed[0].task.runner.startswith("gb300-"):
        # Concurrent cold imports race in the GB300 Enroot cache. Populate it
        # once on this exclusive node before starting the independent steps.
        script += f"""
srun --nodes=1 --ntasks=1 --gres=none --kill-on-bad-exit=1 \\
  --container-image={shlex.quote(image)} --no-container-entrypoint \\
  --no-container-mount-home --container-remap-root true
"""
    for slot, item in enumerate(packed):
        child = render_script(
            item.task,
            source,
            run_root,
            cache,
            image,
            source_sha=source_sha,
            comparison=False,
            slot=slot,
            changed_paths=item.changed_paths,
        )
        script += f"""
mkdir -p "$run/{slot}"
printf '%s' {shlex.quote(child)} > "$run/{slot}/run.sh"
bash "$run/{slot}/run.sh" > "$run/{slot}/task.log" 2>&1 &
pids+=("$!")
"""
    script += "\nstatus=0\n"
    for slot, item in enumerate(packed):
        script += f"""
if wait "${{pids[{slot}]}}"; then code=0; else code=$?; fi
if [ "$code" -eq 0 ] && ! python3 -c 'import json,sys; sys.exit(json.load(open(sys.argv[1])).get("ok") is not True)' "$run/{slot}/result.json"; then code=1; fi
printf '%s\\n' "$code" > "$run/{slot}/exit-code"
"""
        if not item.optional:
            script += 'if [ "$code" -ne 0 ]; then status=1; fi\n'
    return script + 'exit "$status"\n'


def submit(
    task: Task,
    script: str,
    artifact_root: Path,
    args: argparse.Namespace,
    commit: str,
    *,
    comment: str | None = None,
) -> Submission:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", task.name).strip("-")
    unique = f"{commit[:12]}-{time.time_ns()}"
    script_path = artifact_root / "scripts" / f"{stem}-{unique}.sbatch"
    log_pattern = artifact_root / "logs" / f"{stem}-{unique}-%j.out"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    log_pattern.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(script)
    script_path.chmod(0o755)

    command = [
        "sbatch",
        "--parsable",
        "--export=ALL",
        f"--job-name=ts-{stem}",
        f"--partition={args.partition}",
        f"--nodes={task.nodes}",
        f"--ntasks={task.nodes}",
        "--ntasks-per-node=1",
        f"--gres=gpu:{task.gpus}",
        "--exclusive",
        "--mem=0",
        f"--output={log_pattern}",
        "--chdir=/tmp",
    ]
    if args.time:
        command.append(f"--time={args.time}")
    if args.nodelist:
        command.append(f"--nodelist={args.nodelist}")
    if comment is not None:
        command.extend([f"--comment={comment}", "--no-requeue"])
    command.append(f"--wrap={shlex.join(['bash', str(script_path)])}")

    if args.render:
        print(f"$ {shlex.join(command)}")
        print(script, end="")
        return Submission(task, "", log_pattern)
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    job_id = result.stdout.strip().split(";", 1)[0]
    log = Path(str(log_pattern).replace("%j", job_id))
    print(f"Submitted {job_id}: {task.config}", flush=True)
    print(f"Log: {log}", flush=True)
    return Submission(task, job_id, log)


def follow(job_id: str, log: Path) -> None:
    tail: subprocess.Popen[str] | None = None
    try:
        while True:
            if tail is None and log.exists():
                tail = subprocess.Popen(["tail", "-n", "+1", "-F", str(log)])
            queued = subprocess.run(
                ["squeue", "-h", "-j", job_id], capture_output=True, text=True
            )
            if not queued.stdout.strip():
                return
            time.sleep(2)
    finally:
        if tail is not None:
            tail.terminate()


def slurm_states(job_ids: list[str]) -> dict[str, dict[str, str]]:
    result = subprocess.run(
        [
            "sacct",
            "-X",
            "-n",
            "-P",
            "-j",
            ",".join(job_ids),
            "--format=JobIDRaw,State,Elapsed,ExitCode",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    states = {}
    for line in result.stdout.splitlines():
        fields = line.split("|")
        if len(fields) >= 4 and fields[0] in job_ids:
            states[fields[0]] = {
                # Parseable output names who cancelled a job, e.g.
                # "CANCELLED by 4009", and never truncates it with "+".
                "state": fields[1].split(" ", 1)[0],
                "elapsed": fields[2],
                "exit_code": fields[3],
            }
    return states


def pack_step_name(slot: int) -> str:
    """Return the Slurm step name of a packed task's container step."""
    return f"tokenspeed-slot-{slot}"


def pack_step_states(job_ids: list[str]) -> dict[str, dict[int, dict[str, str]]]:
    """Return the accounted container step of each packed slot, by job and slot.

    A job has an entry only when accounting holds a record of it; a job it has
    not recorded yet is absent, since its steps are unknown. Within a recorded
    job, a slot is absent when Slurm recorded no step for it, for example
    because its script failed before `srun`.
    """
    result = subprocess.run(
        [
            "sacct",
            "-n",
            "-P",
            "-j",
            ",".join(job_ids),
            "--format=JobIDRaw,JobName,State,ExitCode",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    requested = set(job_ids)
    steps: dict[str, dict[int, dict[str, str]]] = {}
    for line in result.stdout.splitlines():
        fields = line.split("|")
        if len(fields) < 4:
            continue
        job_id = fields[0].split(".", 1)[0]
        if job_id not in requested:
            continue
        job_steps = steps.setdefault(job_id, {})
        match = re.fullmatch(r"tokenspeed-slot-([0-9]+)", fields[1])
        if match:
            job_steps[int(match.group(1))] = {
                "state": fields[2].split(" ", 1)[0],
                "exit_code": fields[3],
            }
    return steps


def scontrol_states(job_ids: list[str]) -> dict[str, dict[str, str]]:
    states = {}
    for job_id in job_ids:
        result = subprocess.run(
            ["scontrol", "show", "job", "-o", job_id],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            continue

        def field(name: str) -> str | None:
            match = re.search(rf"(?:^|\s){re.escape(name)}=(\S+)", result.stdout)
            return match.group(1) if match else None

        observed_id = field("JobId")
        raw_state = field("JobState")
        elapsed = field("RunTime")
        exit_code = field("ExitCode")
        if None in {observed_id, raw_state, elapsed, exit_code}:
            continue
        if observed_id.split("+", 1)[0] != job_id:
            continue
        state = raw_state.split("+", 1)[0].upper()
        if state not in TERMINAL_STATES:
            continue
        states[job_id] = {
            "state": state,
            "elapsed": elapsed,
            "exit_code": exit_code,
        }
    return states


def queued_states(job_ids: list[str]) -> dict[str, dict[str, str]]:
    """Return live state for only the explicitly submitted Slurm jobs."""
    requested = set(job_ids)
    result = subprocess.run(
        [
            "squeue",
            "--noheader",
            f"--jobs={','.join(job_ids)}",
            "--format=%i|%T|%M|%R",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    states = {}
    for line in result.stdout.splitlines():
        fields = line.split("|", 3)
        if len(fields) != 4 or fields[0] not in requested:
            continue
        job_id, state, elapsed, reason = fields
        states[job_id] = {
            "state": state.upper(),
            "elapsed": elapsed,
            "exit_code": "",
            "reason": reason if state.upper() == "PENDING" else "",
        }
    return states


def slurm_queue_times(job_ids: list[str]) -> dict[str, dict[str, object]]:
    """Return when each job was submitted and started, and its queue wait.

    Times are Slurm's local timestamps. ``queue_s`` is None for a job that
    never started, such as one cancelled while pending.
    """
    result = subprocess.run(
        [
            "sacct",
            "-X",
            "-n",
            "-P",
            "-j",
            ",".join(job_ids),
            "--format=JobIDRaw,Submit,Start",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    times: dict[str, dict[str, object]] = {}
    for line in result.stdout.splitlines():
        fields = line.split("|")
        if len(fields) != 3 or fields[0] not in job_ids:
            continue
        job_id, submitted, started = fields
        times[job_id] = {
            "submitted": submitted,
            "started": started,
            "queue_s": slurm_seconds_between(submitted, started),
        }
    return times


def slurm_seconds_between(earlier: str, later: str) -> int | None:
    """Seconds between two sacct timestamps, or None if either is unset."""
    try:
        return int(
            (
                datetime.fromisoformat(later) - datetime.fromisoformat(earlier)
            ).total_seconds()
        )
    except ValueError:
        # sacct prints Unknown or None for a time that has not happened.
        return None


def with_queue_times(
    states: dict[str, dict[str, str]], times: dict[str, dict[str, object]]
) -> dict[str, dict[str, object]]:
    """Add each job's queue times to its final state for the report."""
    return {
        job_id: {**state, **times.get(job_id, {})} for job_id, state in states.items()
    }


def read_task_result(directory: Path) -> tuple[dict, str] | None:
    try:
        result = json.loads((directory / "result.json").read_text())
        exit_code = (directory / "exit-code").read_text().strip()
    except (OSError, ValueError):
        return None
    return result, exit_code


def task_state(
    submission: Submission,
    state: dict[str, str],
    run_root: Path,
    step: dict[str, str] | None,
) -> dict[str, str]:
    """Return a task's own state.

    `step` is the packed task's accounted Slurm step: None when step accounting
    was not read, and empty when Slurm recorded no step for the task.
    """
    if submission.slot is None:
        return state
    task_result = read_task_result(run_root / submission.job_id / str(submission.slot))
    if task_result is None:
        if state["state"] not in TERMINAL_STATES:
            return state
        reason = f"Allocation {state['state']}; task result or exit code missing"
        exit_code = ""
        if step == {}:
            reason += "; Slurm recorded no step for this task"
        elif step is not None:
            reason += f"; its Slurm step ended {step['state']}"
            exit_code = step["exit_code"]
        return {
            **state,
            "state": "FAILED" if state["state"] == "COMPLETED" else state["state"],
            "exit_code": exit_code,
            "reason": reason,
        }
    result, exit_code = task_result
    # A sibling's failure must not overwrite this task's own result. The exit
    # code is recorded after waiting for earlier slots, so progress may lag.
    return {
        **state,
        "state": (
            "COMPLETED" if result.get("ok") is True and exit_code == "0" else "FAILED"
        ),
        "exit_code": f"{exit_code}:0",
        "reason": "",
    }


def print_progress(
    submissions: list[Submission],
    states: dict[str, dict[str, str]],
    run_root: Path,
) -> None:
    print(f"\nSlurm progress ({time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())})")
    for submission in submissions:
        state = states.get(submission.job_id) or {
            "state": "UNKNOWN",
            "elapsed": "",
            "reason": "",
        }
        state = task_state(submission, state, run_root, None)
        status = {
            "COMPLETED": "PASS",
            "FAILED": "FAIL",
            "RUNNING": "RUN ",
            "PENDING": "WAIT",
        }.get(state["state"], state["state"])
        suffix = f" ({state['reason']})" if state.get("reason") else ""
        print(
            f"[{status:4}] {submission.job_id:>8} "
            f"{submission.task.runner:<12} {submission.task.name} "
            f"{state.get('elapsed', '')}{suffix}",
        )
    print(flush=True)


def result_detail(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return "invalid result.json"
    if data.get("eval_score_check"):
        check = data["eval_score_check"]
        return f"score={check['score']:g}, threshold={check['threshold']}"
    if data.get("perf_reference_check"):
        check = data["perf_reference_check"]
        return f"perf={'pass' if check['passed'] else 'fail'}"
    command_results = data.get("command_results", [])
    for command_result in reversed(command_results):
        if not isinstance(command_result, dict):
            continue
        if command_result.get("stage") != "eval":
            continue
        for key in ("evalscope_score", "inspect_score"):
            score = command_result.get(key)
            if score is not None:
                try:
                    return f"score={float(score):g}"
                except (TypeError, ValueError):
                    continue
    if command_results and command_results[-1].get("pytest_summary"):
        return str(command_results[-1]["pytest_summary"])
    return str(data.get("error", ""))


def clean_report_text(value: object) -> str:
    return CONTROL_RE.sub("", ANSI_ESCAPE_RE.sub("", str(value)))


def table_cell(value: object, limit: int = 120) -> str:
    text = clean_report_text(value)
    line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if len(line) > limit:
        line = line[: limit - 3].rstrip() + "..."
    return line.replace("\\", "\\\\").replace("|", "\\|")


def pytest_failures(lines: Iterable[str]) -> list[str]:
    """Return the failed-test lines of a task log, the most relevant first.

    A test may run pytest, or the suite runner, itself and print failures that
    are not the task's. Such output comes before the summary of the pytest run
    it belongs to, so the last summary of a run names the tests that failed.

    `run_unittest_files` prints each test file's output as one block and then
    whether the file failed. Only failed files count, each with its own last
    summary. Outside those blocks a later summary goes first, and earlier ones
    stay, because they may come from separate pytest commands.
    """
    failures: list[str] = []
    position = 0  # where the current summary's next failure goes
    block: str | None = None  # the test file whose output is being read
    finished: str | None = None  # the last test file whose output ended
    block_failures: list[str] = []
    for line in lines:
        if block is None and (output := SUITE_OUTPUT_RE.fullmatch(line)):
            block = output.group(1)
            block_failures = []
        elif block is not None and line.startswith(f"filename={block!r}, "):
            finished, block = block, None
        elif block is None and line.startswith(
            (
                f"✗ FAILED: {finished} returned exit code ",
                f"✗ TIMEOUT: {finished} after ",
            )
        ):
            # A killed or crashed file never printed its own summary.
            killed = "✗ TIMEOUT" in line or "returned exit code -" in line
            failures.extend([line] if killed or not block_failures else block_failures)
        elif PYTEST_SUMMARY_RE.fullmatch(line):
            if block is None:
                position = 0
            else:
                block_failures = []
        elif PYTEST_FAILURE_RE.match(line):
            if block is not None:
                if len(block_failures) < MAX_REPORTED_FAILURES:
                    block_failures.append(line)
            elif position < MAX_REPORTED_FAILURES:
                failures.insert(position, line)
                position += 1
    return failures[:MAX_REPORTED_FAILURES]


def failure_excerpt(log: Path) -> tuple[str, bool]:
    """Return a bounded log excerpt and whether it names an explicit error."""
    if not log.exists():
        return "No task log was produced.", False

    def cleaned(stream: Iterable[str]) -> Iterable[str]:
        return (clean_report_text(raw).rstrip()[:1000] for raw in stream)

    with log.open(encoding="utf-8", errors="replace") as stream:
        failures = pytest_failures(cleaned(stream))
    # Keep memory and output bounded even when compilation logs are large.
    tail: deque[str] = deque(maxlen=40)
    errors: list[str] = []
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in cleaned(stream):
            if line:
                tail.append(line)
            if (line.startswith("error: ") or re.match(r"^E\s{3,}", line)) and len(
                errors
            ) < 20:
                errors.append(line)
    if failures or errors:
        return "\n".join(dict.fromkeys(failures + errors)), True
    return "\n".join(tail), False


def detail_block(artifact_id: str, task_name: str, detail: str) -> list[str]:
    text = clean_report_text(detail)
    lines = text.splitlines()[:40]
    body = "\n".join(lines)
    truncated = len(text.splitlines()) > 40 or len(body) > 4000
    if len(body) > 4000:
        body = body[:4000].rstrip()
    if truncated:
        body += f"\n[truncated; see {artifact_id}.log in the artifact]"
    longest_tilde_run = max((len(run) for run in re.findall(r"~+", body)), default=0)
    fence = "~" * max(3, longest_tilde_run + 1)
    title = html.escape(f"{task_name} — {artifact_id}.log")
    return [
        "<details>",
        f"<summary>{title}</summary>",
        "",
        f"{fence}text",
        body,
        fence,
        "</details>",
        "",
    ]


def _copy_published_fd(dir_fd: int, dest_dir: Path) -> None:
    subdirs: list[str] = []
    with os.scandir(dir_fd) as entries:
        for entry in entries:
            try:
                entry_stat = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISDIR(entry_stat.st_mode):
                subdirs.append(entry.name)
            elif stat.S_ISREG(entry_stat.st_mode):
                try:
                    file_fd = os.open(
                        entry.name,
                        os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                        dir_fd=dir_fd,
                    )
                except OSError:
                    continue
                try:
                    if not stat.S_ISREG(os.fstat(file_fd).st_mode):
                        continue
                    with (
                        os.fdopen(file_fd, "rb", closefd=False) as src,
                        (dest_dir / entry.name).open("wb") as dst,
                    ):
                        shutil.copyfileobj(src, dst)
                finally:
                    os.close(file_fd)
    for name in subdirs:
        try:
            child_fd = os.open(
                name,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=dir_fd,
            )
        except OSError:
            continue
        try:
            child_dest = dest_dir / name
            child_dest.mkdir(exist_ok=True)
            _copy_published_fd(child_fd, child_dest)
        finally:
            os.close(child_fd)


def _copy_published_dir(source_dir: Path, target_dir: Path) -> bool:
    """Copy regular files and real subdirectories without following symlinks."""
    try:
        source_fd = os.open(
            source_dir,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
        )
    except OSError:
        return False
    try:
        if target_dir.is_symlink() or target_dir.is_file():
            target_dir.unlink()
        elif target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        _copy_published_fd(source_fd, target_dir)
    finally:
        os.close(source_fd)
    return True


def write_report(
    submissions: list[Submission],
    states: dict[str, dict[str, str]],
    run_root: Path,
    report_dir: Path,
    source_pr: str | None = None,
    step_states: dict[str, dict[int, dict[str, str]]] | None = None,
) -> bool:
    """Write task results and return whether every required task passed.

    `step_states` holds `pack_step_states` for jobs with a missing task
    result; None means step accounting was not read.
    """
    report_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    summary = [
        "## Slurm validation",
        "",
    ]
    if source_pr:
        summary.extend([source_pr_summary(source_pr), ""])
    summary.extend(
        [
            "| Job | Type | Runner | Task | State | Elapsed | Result | Log file |",
            "|---:|---|---|---|---|---:|---|---|",
        ]
    )
    details = []
    published_summaries: list[str] = []
    for submission in submissions:
        state = states.get(
            submission.job_id,
            {"state": "UNKNOWN", "elapsed": "", "exit_code": ""},
        )
        result_dir = run_root / submission.job_id
        artifact_id = submission.job_id
        if submission.slot is not None:
            result_dir /= str(submission.slot)
            artifact_id += f"-{submission.slot}"
        result_path = result_dir / "result.json"
        job_steps = (step_states or {}).get(submission.job_id)
        step = (
            None
            if job_steps is None or submission.slot is None
            else job_steps.get(submission.slot, {})
        )
        state = task_state(submission, state, run_root, step)
        detail = result_detail(result_path)
        failed = state["state"] in TERMINAL_STATES and state["state"] != "COMPLETED"
        if failed:
            reason = state.get("reason", "")
            excerpt, has_error = failure_excerpt(submission.log)
            # The annotation and table show only the first line, so an explicit
            # error comes before the reason, and the reason before plain output.
            parts = (excerpt, reason) if has_error else (reason, excerpt)
            detail = "\n".join(part for part in (*parts, detail) if part)
            if os.environ.get("GITHUB_ACTIONS") == "true":
                message = (
                    f"{submission.task.name}: {state['state']} "
                    f"(exit {state.get('exit_code') or 'unknown'}). "
                    f"{table_cell(detail, limit=1000)} See {artifact_id}.log in the artifact."
                )
                message = clean_report_text(message).replace("%", "%25")
                message = message.replace("\r", "%0D").replace("\n", "%0A")
                level = "warning" if submission.optional else "error"
                print(f"::{level} title=Slurm task failed::{message}", flush=True)
        row = {
            "job_id": submission.job_id,
            "task": {
                "config": submission.task.config,
                "name": submission.task.name,
                "task_type": submission.task.task_type,
                "runner": submission.task.runner,
                "gpus": submission.task.gpus,
                "nodes": submission.task.nodes,
            },
            "log": str(submission.log),
            "result": str(result_path),
            **state,
            "detail": detail,
        }
        rows.append(row)
        display_state = {
            "COMPLETED": "✅",
            "FAILED": "❌",
        }.get(state["state"], state["state"])
        cells = [
            submission.job_id,
            submission.task.task_type,
            submission.task.runner,
            submission.task.name,
            display_state,
            state["elapsed"],
            detail,
            f"{artifact_id}.log",
        ]
        summary.append("| " + " | ".join(table_cell(cell) for cell in cells) + " |")
        if failed or table_cell(detail) != detail:
            details.extend(detail_block(artifact_id, submission.task.name, detail))
        if submission.log.exists():
            shutil.copy2(submission.log, report_dir / f"{artifact_id}.log")
        if result_path.exists():
            shutil.copy2(result_path, report_dir / f"{artifact_id}-result.json")
        published_dir = result_dir / "published"
        published_target = report_dir / f"{artifact_id}-published"
        if _copy_published_dir(published_dir, published_target):
            published_summary = published_target / "summary.md"
            if not published_summary.is_symlink() and published_summary.is_file():
                body = clean_report_text(
                    published_summary.read_text(encoding="utf-8", errors="replace")
                ).strip()
                if body:
                    published_summaries.extend(
                        [
                            "",
                            f"### {submission.task.name} ({artifact_id}-published)",
                            "",
                            body,
                        ]
                    )
    (report_dir / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n")
    if details:
        summary.extend(["", "## Details", "", *details])
    if published_summaries:
        summary.extend(published_summaries)
    (report_dir / "summary.md").write_text("\n".join(summary) + "\n")
    return all(
        submission.optional or row["state"] == "COMPLETED"
        for submission, row in zip(submissions, rows)
    )


def wait_all(
    submissions: list[Submission],
    run_root: Path,
    report_dir: Path,
    source_pr: str | None = None,
) -> bool:
    job_ids = list(dict.fromkeys(submission.job_id for submission in submissions))
    previous_handlers = {}

    def cancel_jobs(signum, _frame):
        subprocess.run(["scancel", *job_ids], check=False)
        raise SystemExit(128 + signum)

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[signum] = signal.signal(signum, cancel_jobs)
    try:
        previous_snapshot = None
        last_update = 0.0
        while True:
            active = queued_states(job_ids)
            accounting = slurm_states(job_ids)
            states = {
                job_id: active.get(job_id, accounting.get(job_id, {}))
                for job_id in job_ids
            }
            snapshot = tuple(
                (
                    job_id,
                    state.get("state", "UNKNOWN"),
                    state.get("reason", ""),
                )
                for job_id, state in states.items()
            )
            now = time.monotonic()
            if snapshot != previous_snapshot or now - last_update >= 60:
                print_progress(submissions, states, run_root)
                previous_snapshot = snapshot
                last_update = now
            if not active:
                break
            time.sleep(10)
        states = {}
        for _ in range(6):
            states = slurm_states(job_ids)
            missing = [job_id for job_id in job_ids if job_id not in states]
            states.update(scontrol_states(missing))
            if len(states) == len(job_ids):
                break
            time.sleep(2)
        # Shared result files may become visible after accounting is terminal.
        # COMPLETED and FAILED mean the pack script exited by itself, so it
        # normally recorded every slot. An interrupted one may never have.
        pending = [
            run_root / submission.job_id / str(submission.slot)
            for submission in submissions
            if submission.slot is not None
            and states.get(submission.job_id, {}).get("state")
            in {"COMPLETED", "FAILED"}
        ]
        for attempt in range(31):
            pending = [path for path in pending if read_task_result(path) is None]
            if not pending or attempt == 30:
                break
            time.sleep(2)
        # Slurm's step record says whether a task without a result failed,
        # was killed or never started.
        missing_jobs = list(
            dict.fromkeys(
                submission.job_id
                for submission in submissions
                if submission.slot is not None
                and states.get(submission.job_id, {}).get("state") in TERMINAL_STATES
                and read_task_result(
                    run_root / submission.job_id / str(submission.slot)
                )
                is None
            )
        )
        step_states = pack_step_states(missing_jobs) if missing_jobs else None
        states = with_queue_times(states, slurm_queue_times(job_ids))
        report_ok = write_report(
            submissions,
            states,
            run_root,
            report_dir,
            source_pr,
            step_states=step_states,
        )
        return (
            report_ok
            and all(item.get("state") == "COMPLETED" for item in states.values())
            and len(states) == len(job_ids)
        )
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config")
    source.add_argument("--all", action="store_true")
    source.add_argument(
        "--task-pack",
        type=Path,
        help="JSON list of up to four B200 1-GPU or two B200 2-GPU unit tests per GB200 node.",
    )
    parser.add_argument(
        "--pack-cluster",
        choices=("gb200", "gb300"),
        default="gb200",
        help="GB300 packs borrow idle capacity with a shared two-node limit.",
    )
    parser.add_argument("--runner", action="append")
    parser.add_argument(
        "--runner-alias",
        action="append",
        help="Map a declared B200/GB200 runner to an effective GB300 runner.",
    )
    parser.add_argument(
        "--type", dest="task_types", action="append", choices=sorted(TASK_TYPES)
    )
    parser.add_argument(
        "--match",
        action="append",
        help="Case-insensitive task/config/model substring; repeat for OR matching.",
    )
    parser.add_argument(
        "--exclude-match",
        action="append",
        help="Exclude a case-insensitive task/config/model substring; repeat for OR.",
    )
    pull_request = parser.add_mutually_exclusive_group()
    pull_request.add_argument(
        "--pr", help="PR number or GitHub pull request URL to merge."
    )
    pull_request.add_argument(
        "--source-pr",
        help="PR number or GitHub pull request URL for the current checkout.",
    )
    pull_request.add_argument("--commit", help="Exact full commit SHA; no merge.")
    parser.add_argument("--require-idle", action="store_true")
    parser.add_argument("--list", action="store_true", help="List matching tasks only.")
    parser.add_argument(
        "--trigger", choices=("per-commit", "manual", "nightly", "debug", "slurm")
    )
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--artifact-root", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--container-image", required=True)
    parser.add_argument("--partition", default="batch")
    parser.add_argument("--time", default="12:00:00")
    parser.add_argument("--nodelist")
    parser.add_argument("--follow", action="store_true")
    parser.add_argument(
        "--wait", action="store_true", help="Wait for every submitted job."
    )
    parser.add_argument(
        "--report-dir", help="Write aggregate manifest, summary, logs, and results."
    )
    parser.add_argument("--render", action="store_true")
    return parser.parse_args(argv)


@contextlib.contextmanager
def commit_worktree(repo: Path, commit: str):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("commit must be a full lowercase SHA")
    git(repo, "fetch", "origin", commit)
    if git(repo, "rev-parse", "FETCH_HEAD") != commit:
        raise ValueError("resolved source differs from commit")
    with tempfile.TemporaryDirectory(prefix="tokenspeed-slurm-sha-") as directory:
        checkout = Path(directory) / "source"
        git(repo, "worktree", "add", "--detach", str(checkout), commit)
        try:
            yield checkout
        finally:
            git(repo, "worktree", "remove", "--force", str(checkout))


def capacity_available(
    tasks: list[Task], args: argparse.Namespace, *, estimate_start: bool = True
) -> bool:
    # Deduplicate nodes repeated across partitions. A scheduler probe also checks
    # account/QOS/reservations without allocating or submitting a real job.
    rows = subprocess.run(
        ["sinfo", "-N", "-h", "-p", args.partition, "-o", "%N|%t|%G"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    idle = {}
    for row in rows:
        node, state, gres = row.split("|", 2)
        counts = re.findall(r"gpu(?::[^,:()]+)?:([0-9]+)", gres)
        if (
            state == "idle"
            and counts
            and (not args.nodelist or node in args.nodelist.split(","))
        ):
            idle[node] = sum(map(int, counts))
    for task in tasks:
        suitable = [n for n, gpus in idle.items() if gpus >= task.gpus]
        if len(suitable) < task.nodes:
            return False
        for node in suitable[: task.nodes]:
            del idle[node]
        if not estimate_start:
            continue
        probe = subprocess.run(
            [
                "sbatch",
                "--test-only",
                f"--partition={args.partition}",
                f"--nodes={task.nodes}",
                f"--gres=gpu:{task.gpus}",
                "--exclusive",
                f"--time={args.time}",
                "--wrap=true",
            ],
            capture_output=True,
            text=True,
        )
        if probe.returncode:
            return False
        start = re.search(r"to start at (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)", probe.stderr)
        if (
            not start
            or time.mktime(time.strptime(start[1], "%Y-%m-%dT%H:%M:%S"))
            > time.time() + 60
        ):
            return False
    return True


def main(argv: Iterable[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        repo = Path(args.repo_root).resolve()
        artifact_root = Path(args.artifact_root).expanduser().resolve()
        cache = Path(args.cache_dir).expanduser().resolve()
        if args.pr:
            with pr_worktree(repo, args.pr) as checkout:
                return run(args, checkout, artifact_root, cache)
        if args.commit:
            with commit_worktree(repo, args.commit) as checkout:
                return run(args, checkout, artifact_root, cache)
        return run(args, repo, artifact_root, cache)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def run(args: argparse.Namespace, repo: Path, artifact_root: Path, cache: Path) -> int:
    if args.task_pack and any(
        (
            args.runner,
            args.runner_alias,
            args.task_types,
            args.match,
            args.exclude_match,
            args.trigger,
        )
    ):
        raise ValueError("--task-pack cannot be combined with task selection filters")
    packed = load_task_pack(repo, args.task_pack) if args.task_pack else None
    borrow = args.pack_cluster == "gb300"
    if borrow:
        if not packed or not args.wait or args.render:
            raise ValueError("GB300 borrowing requires --task-pack and --wait")
        packed = [
            replace(
                item,
                task=load_task(
                    repo,
                    item.task.config,
                    item.task.runner,
                    f"gb300-{item.task.gpus}gpu",
                ),
            )
            for item in packed
        ]
    tasks = [item.task for item in packed] if packed else select_tasks(args, repo)
    if packed:
        allocation = Task(
            "task-pack",
            f"ut-{packed[0].task.gpus}gpu-pack",
            "ut",
            f"{args.pack_cluster}-4gpu",
            4,
        )
    if args.list:
        print_tasks(tasks)
        return 0
    commit = git(repo, "rev-parse", "HEAD")
    source_pr = args.pr or args.source_pr
    pr_number = str(parse_pr_number(source_pr)) if source_pr else None
    merge_sha = commit if args.pr else None
    benchmark_configs = {
        task.config
        for task in tasks
        if normalize_task(repo / task.config, repo).get("workflow_stage")
        == "kernel-benchmark"
    }
    report_dir = Path(args.report_dir).resolve() if args.report_dir else None
    if report_dir:
        report_dir.mkdir(parents=True, exist_ok=True)
        provenance = {"source_sha": commit}
        if args.pr:
            provenance.update(
                head=git(repo, "rev-parse", "HEAD^2"),
                base=git(repo, "rev-parse", "HEAD^1"),
            )
        report_dir.joinpath("source.json").write_text(json.dumps(provenance))

    def unavailable() -> int:
        print(
            "No opportunistic capacity; continue through the fallback routes.",
            flush=True,
        )
        if report_dir:
            report_dir.joinpath("availability.json").write_text(
                json.dumps({"source_sha": commit, "availability": "unavailable"})
            )
        return 0

    if (
        args.require_idle
        and not borrow
        and not capacity_available(
            [allocation] if packed else tasks, args, estimate_start=not packed
        )
    ):
        return unavailable()
    print_target(repo, source_pr, commit)
    print(f"Selected tasks: {len(tasks)}", flush=True)
    for task in tasks:
        print(
            f"- {task.runner:<12} {task.task_type:<12} {task.name} " f"({task.config})",
            flush=True,
        )
    needs_standard_snapshot = bool(packed) or any(
        task.config not in benchmark_configs for task in tasks
    )
    needs_comparison_snapshot = not packed and bool(benchmark_configs)
    source: Path | None = None
    comparison_source: Path | None = None
    if args.render:
        if needs_standard_snapshot:
            source = artifact_root / "snapshots" / f"{commit}.tar"
        if needs_comparison_snapshot:
            comparison_source = comparison_snapshot_path(
                artifact_root, commit, git(repo, "rev-parse", "origin/main")
            )
    else:
        if needs_standard_snapshot:
            source = snapshot(repo, artifact_root, commit)
        if needs_comparison_snapshot:
            comparison_source = comparison_snapshot(repo, artifact_root, commit)
        cache.mkdir(parents=True, exist_ok=True)
    if packed:
        assert source is not None
        with (
            gb300_pack_slot(artifact_root) if borrow else contextlib.nullcontext(True)
        ) as slot:
            # Slurm's test-only estimate can be hours late even when a real
            # submission starts in the next backfill cycle. Use idle nodes and
            # a bounded real admission window for borrowed packs instead.
            if not slot or (
                borrow
                and not capacity_available([allocation], args, estimate_start=False)
            ):
                return unavailable()
            allocation_job = submit(
                allocation,
                render_pack_script(
                    packed,
                    source,
                    artifact_root / "runs",
                    cache,
                    args.container_image,
                    source_sha=commit,
                ),
                artifact_root,
                args,
                commit,
                comment=BORROW_COMMENT if borrow else None,
            )
        if (
            (borrow or args.require_idle)
            and not args.render
            and not pack_started(
                allocation_job.job_id, artifact_root / "runs", timeout=60
            )
        ):
            return unavailable()
        submitted = [
            Submission(
                item.task,
                allocation_job.job_id,
                artifact_root / "runs" / allocation_job.job_id / str(slot) / "task.log",
                slot,
                item.optional,
            )
            for slot, item in enumerate(packed)
        ]
    else:
        submitted = []
        for task in tasks:
            is_comparison = task.config in benchmark_configs
            task_source = comparison_source if is_comparison else source
            assert task_source is not None
            submitted.append(
                submit(
                    task,
                    render_script(
                        task,
                        task_source,
                        artifact_root / "runs",
                        cache,
                        args.container_image,
                        source_sha=commit,
                        comparison=is_comparison,
                        pr_number=pr_number if is_comparison else None,
                        merge_sha=merge_sha if is_comparison else None,
                    ),
                    artifact_root,
                    args,
                    commit,
                )
            )
    if args.wait:
        if args.render:
            raise ValueError("--wait cannot be combined with --render")
        report_dir = (
            Path(args.report_dir).expanduser().resolve()
            if args.report_dir
            else artifact_root / "reports" / f"{commit[:12]}-{time.time_ns()}"
        )
        completed = wait_all(
            submitted, artifact_root / "runs", report_dir, source_pr=source_pr
        )
        print(f"Report: {report_dir}", flush=True)
        return 0 if completed else 1
    if args.follow:
        for submission in submitted:
            if submission.job_id:
                follow(submission.job_id, submission.log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
