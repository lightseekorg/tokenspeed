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

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import textwrap
from pathlib import Path

import pytest
from slurm_submit import (
    Submission,
    Task,
    comparison_snapshot,
    gpu_count,
    harden_bootstrap,
    load_task,
    main,
    pack_step_states,
    parse_args,
    parse_pr_number,
    parse_runner_alias,
    pr_worktree,
    print_progress,
    print_target,
    pytest_failures,
    queued_states,
    render_script,
    result_detail,
    scontrol_states,
    select_tasks,
    slurm_queue_times,
    slurm_states,
    snapshot,
    source_pr_url,
    submit,
    task_state,
    wait_all,
    write_report,
)

TEST_SHA = "a" * 40


def write_task(
    repo: Path,
    runner: str = "gb200-1gpu",
    task_type: str = "eval",
    model: str = "example/model",
    nodes: int | None = None,
    gpus_per_node: int | None = None,
) -> str:
    workflow_stage = "unit-test" if task_type == "ut" else "model-test"
    trigger = "slurm" if nodes and nodes > 1 else "manual"
    relative = Path(f"test/ci/{task_type}/example.yaml")
    path = repo / relative
    path.parent.mkdir(parents=True)
    lines = [
        "api_version: ci.tokenspeed.io/v1",
        "name: example",
        f"type: {task_type}",
        f"workflow_stage: {workflow_stage}",
        f"triggers: [{trigger}]",
    ]
    if nodes is not None:
        lines.extend(
            [
                "slurm:",
                f"  nodes: {nodes}",
                f"  gpus_per_node: {gpus_per_node}",
            ]
        )
    lines.extend(
        [
            "runner:",
            f"  labels: [{runner}]",
            "server:",
            f"  command: ts serve --model {model}",
            "  ready:",
            "    url: http://127.0.0.1:8000/readiness",
            f"{task_type}:",
            "  command: run-eval",
        ]
    )
    path.write_text("\n".join(lines) + "\n")
    return relative.as_posix()


def write_kernel_benchmark(repo: Path) -> str:
    relative = write_task(repo, task_type="perf")
    path = repo / relative
    path.write_text(
        path.read_text().replace(
            "workflow_stage: model-test", "workflow_stage: kernel-benchmark"
        )
    )
    return relative


def test_run_slurm_without_user(monkeypatch):
    for name in ("USER", "TS_CI_ARTIFACT_ROOT", "TS_CI_CACHE_DIR"):
        monkeypatch.delenv(name, raising=False)
    script = Path(__file__).resolve().parents[1] / "ci" / "run_slurm.sh"
    result = subprocess.run(
        ["bash", str(script), "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "usage: slurm_submit.py" in result.stdout


def test_gpu_count():
    assert gpu_count("gb200-4gpu") == 4
    with pytest.raises(ValueError):
        gpu_count("gb200")


def test_load_task(tmp_path):
    config = write_task(tmp_path)
    assert load_task(tmp_path, config) == Task(
        config, "example", "eval", "gb200-1gpu", 1
    )


def test_load_task_reads_multi_node_topology(tmp_path):
    config = write_task(
        tmp_path,
        runner="slurm-gb200-4node-4gpu",
        nodes=4,
        gpus_per_node=4,
    )

    assert load_task(tmp_path, config) == Task(
        config, "example", "eval", "slurm-gb200-4node-4gpu", 4, 4
    )


def test_load_task_rejects_gpu_topology_mismatch(tmp_path):
    config = write_task(
        tmp_path,
        runner="slurm-gb200-4node-4gpu",
        nodes=4,
        gpus_per_node=2,
    )

    with pytest.raises(ValueError, match="does not match runner"):
        load_task(tmp_path, config)


def test_load_task_checks_runner(tmp_path):
    config = write_task(tmp_path)
    with pytest.raises(ValueError, match="not declared"):
        load_task(tmp_path, config, "gb200-4gpu")


def test_load_task_supports_multi_node_gb300_runner(tmp_path):
    config = write_task(
        tmp_path,
        runner="slurm-gb300-4gpu",
        nodes=2,
        gpus_per_node=4,
    )

    assert load_task(tmp_path, config, "slurm-gb300-4gpu") == Task(
        config,
        "example",
        "eval",
        "slurm-gb300-4gpu",
        4,
        2,
    )


@pytest.mark.parametrize("declared", ["b200-4gpu", "gb200-4gpu"])
def test_load_task_maps_logical_blackwell_runner_to_gb300(tmp_path, declared):
    config = write_task(tmp_path, runner=declared)

    assert load_task(tmp_path, config, declared, "gb300-4gpu") == Task(
        config,
        "example",
        "eval",
        "gb300-4gpu",
        4,
        1,
        declared,
    )


def test_load_task_maps_multinode_gb200_runner_to_gb300(tmp_path):
    config = write_task(
        tmp_path,
        runner="slurm-gb200-4node-4gpu",
        nodes=4,
        gpus_per_node=4,
    )

    assert load_task(
        tmp_path,
        config,
        "slurm-gb200-4node-4gpu",
        "slurm-gb300-4node-4gpu",
    ) == Task(
        config,
        "example",
        "eval",
        "slurm-gb300-4node-4gpu",
        4,
        4,
        "slurm-gb200-4node-4gpu",
    )


def test_parse_runner_alias_rejects_incomplete_value():
    with pytest.raises(ValueError, match="DECLARED=EFFECTIVE"):
        parse_runner_alias("b200-4gpu")


def test_select_config_rejects_duplicate_runner_alias(tmp_path):
    config = write_task(tmp_path, runner="gb300-4gpu")
    args = argparse.Namespace(
        config=config,
        runner=[],
        runner_alias=[
            "gb300-4gpu=gb300-4gpu",
            "gb300-4gpu=gb300-4gpu",
        ],
        task_types=["eval"],
        match=None,
        trigger=None,
    )

    with pytest.raises(ValueError, match="duplicate declared runner"):
        select_tasks(args, tmp_path)


def test_render_script_passes_declared_gb300_runner_unchanged():
    script = render_script(
        Task(
            "test/ci/ut/example.yaml",
            "example",
            "ut",
            "gb300-1gpu",
            1,
        ),
        Path("/shared/source.tar"),
        Path("/shared/runs"),
        Path("/shared/cache"),
        "ghcr.io/example/image@sha256:abc",
        source_sha=TEST_SHA,
        comparison=False,
    )

    assert "--runner=gb300-1gpu" in script
    assert "--runner-override" not in script
    assert 'gpu_ids="${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}"' in script


def test_render_script_passes_declared_and_effective_runners():
    script = render_script(
        Task(
            "test/ci/eval/example.yaml",
            "example",
            "eval",
            "gb300-4gpu",
            4,
            declared_runner="b200-4gpu",
        ),
        Path("/shared/source.tar"),
        Path("/shared/runs"),
        Path("/shared/cache"),
        "ghcr.io/example/image@sha256:abc",
        source_sha=TEST_SHA,
        comparison=False,
    )

    assert "--runner=b200-4gpu" in script
    assert "--runner-override=gb300-4gpu" in script
    assert 'gpu_ids="${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}"' in script


def test_render_script_clones_comparison_revisions():
    base_sha = "b" * 40
    script = render_script(
        Task("test/ci/perf/example.yaml", "example", "perf", "gb200-1gpu", 1),
        Path(f"/shared/{TEST_SHA}-{base_sha}-repository.tar"),
        Path("/shared/runs"),
        Path("/shared/cache"),
        "ghcr.io/example/image@sha256:abc",
        source_sha=TEST_SHA,
        comparison=True,
        pr_number="884",
        merge_sha=TEST_SHA,
    )

    assert f"export TOKENSPEED_CI_SOURCE_SHA={TEST_SHA}" in script
    assert (
        'git clone --quiet "$src/.slurm/repository.bundle" "$src/repository"' in script
    )
    assert 'src="$src/repository"' in script
    assert "export BASE_REF=origin/main" in script
    assert "export CANDIDATE_REF=HEAD" in script
    assert "export PR_NUMBER=884" in script
    assert f"export MERGE_SHA={TEST_SHA}" in script
    assert "GITHUB_REPOSITORY,GITHUB_RUN_ID,GITHUB_RUN_ATTEMPT" in script
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)


def test_select_all_filters_exact_runner(monkeypatch, tmp_path):
    config = write_task(tmp_path)
    monkeypatch.setattr(
        "slurm_submit.build_matrix",
        lambda *_: {
            "include": [
                {
                    "config": config,
                    "type": "eval",
                    "runner": "gb200-1gpu",
                }
            ]
        },
    )
    args = argparse.Namespace(
        config=None,
        runner=["gb200-1gpu"],
        task_types=None,
        match=None,
        trigger="manual",
    )
    assert select_tasks(args, tmp_path) == [
        Task(config, "example", "eval", "gb200-1gpu", 1)
    ]


def test_select_all_includes_kernel_benchmarks(monkeypatch, tmp_path):
    config = write_task(tmp_path)
    benchmark = write_kernel_benchmark(tmp_path)
    monkeypatch.setattr(
        "slurm_submit.build_matrix",
        lambda *_: {
            "include": [
                {
                    "config": config,
                    "type": "eval",
                    "runner": "gb200-1gpu",
                    "workflow_stage": "model-test",
                },
                {
                    "config": benchmark,
                    "type": "perf",
                    "runner": "gb200-1gpu",
                    "workflow_stage": "kernel-benchmark",
                },
            ]
        },
    )
    args = argparse.Namespace(
        config=None,
        runner=["gb200-1gpu"],
        task_types=["eval", "perf"],
        match=None,
        trigger="all",
    )

    assert select_tasks(args, tmp_path) == [
        Task(config, "example", "eval", "gb200-1gpu", 1),
        Task(benchmark, "example", "perf", "gb200-1gpu", 1),
    ]


def test_select_config_accepts_kernel_benchmark(tmp_path):
    benchmark = write_kernel_benchmark(tmp_path)
    args = argparse.Namespace(
        config=benchmark,
        runner=[],
        task_types=["perf"],
        match=None,
        trigger=None,
    )

    assert select_tasks(args, tmp_path) == [
        Task(benchmark, "example", "perf", "gb200-1gpu", 1)
    ]


def test_select_config_rejects_sm100_kernel_benchmark_on_gb300():
    repo_root = Path(__file__).resolve().parents[2]
    args = argparse.Namespace(
        config="test/ci/perf/kernel-benchmark-nvidia-sm100.yaml",
        runner=[],
        runner_alias=["gb200-1gpu=gb300-1gpu"],
        task_types=["perf"],
        match=None,
        trigger=None,
    )

    with pytest.raises(ValueError, match="requires sm100"):
        select_tasks(args, repo_root)


def test_select_all_excludes_incompatible_kernel_benchmark_on_gb300(
    monkeypatch, tmp_path
):
    config = write_task(tmp_path, runner="gb200-1gpu", task_type="eval")
    benchmark = write_kernel_benchmark(tmp_path)
    monkeypatch.setattr(
        "slurm_submit.build_matrix",
        lambda *_: {
            "include": [
                {
                    "config": config,
                    "type": "eval",
                    "runner": "gb200-1gpu",
                    "workflow_stage": "model-test",
                },
                {
                    "config": benchmark,
                    "type": "perf",
                    "runner": "gb200-1gpu",
                    "workflow_stage": "kernel-benchmark",
                },
            ]
        },
    )
    args = argparse.Namespace(
        config=None,
        runner=[],
        runner_alias=["gb200-1gpu=gb300-1gpu"],
        task_types=["eval", "perf"],
        match=None,
        trigger="all",
    )

    assert select_tasks(args, tmp_path) == [
        Task(config, "example", "eval", "gb300-1gpu", 1, 1, "gb200-1gpu")
    ]


def test_select_all_keeps_logical_tasks_and_maps_only_effective_runners(
    monkeypatch, tmp_path
):
    config = write_task(tmp_path, "gb200-1gpu", "eval")
    unit_config = write_task(tmp_path, "b200-2gpu", "ut")
    monkeypatch.setattr(
        "slurm_submit.build_matrix",
        lambda *_: {
            "include": [
                {"config": config, "type": "eval", "runner": "gb200-1gpu"},
                {"config": unit_config, "type": "ut", "runner": "b200-2gpu"},
            ]
        },
    )
    args = argparse.Namespace(
        config=None,
        runner=[],
        runner_alias=[
            "gb200-1gpu=gb300-1gpu",
            "b200-2gpu=gb300-2gpu",
        ],
        task_types=["eval", "ut"],
        match=None,
        trigger=None,
    )

    assert select_tasks(args, tmp_path) == [
        Task(config, "example", "eval", "gb300-1gpu", 1, 1, "gb200-1gpu"),
        Task(unit_config, "example", "ut", "gb300-2gpu", 2, 1, "b200-2gpu"),
    ]


def test_select_all_rejects_duplicate_runner_alias(monkeypatch, tmp_path):
    monkeypatch.setattr("slurm_submit.build_matrix", lambda *_: {"include": []})
    args = argparse.Namespace(
        config=None,
        runner=[],
        runner_alias=["b200-4gpu=gb300-4gpu", "b200-4gpu=gb300-4gpu"],
        task_types=["eval"],
        match=None,
        trigger=None,
    )

    with pytest.raises(ValueError, match="duplicate runner alias"):
        select_tasks(args, tmp_path)


def test_select_all_supports_multiple_runners_types_and_model_match(
    monkeypatch, tmp_path
):
    config = write_task(tmp_path, model="moonshotai/Kimi-K2")
    unit_config = write_task(tmp_path, "b200-2gpu", "ut")
    monkeypatch.setattr(
        "slurm_submit.build_matrix",
        lambda *_: {
            "include": [
                {"config": config, "type": "eval", "runner": "gb200-1gpu"},
                {"config": unit_config, "type": "ut", "runner": "b200-2gpu"},
            ]
        },
    )
    args = argparse.Namespace(
        config=None,
        runner=["gb200-1gpu", "b200-2gpu"],
        task_types=["eval", "ut"],
        match=["kimi"],
        trigger=None,
    )
    assert select_tasks(args, tmp_path) == [
        Task(config, "example", "eval", "gb200-1gpu", 1)
    ]


def test_select_all_supports_exclude_match(monkeypatch, tmp_path):
    config = write_task(tmp_path, model="example/mmlu")
    monkeypatch.setattr(
        "slurm_submit.build_matrix",
        lambda *_: {
            "include": [
                {"config": config, "type": "eval", "runner": "gb200-1gpu"},
            ]
        },
    )
    args = argparse.Namespace(
        config=None,
        runner=["gb200-1gpu"],
        task_types=["eval"],
        match=None,
        exclude_match=["mmlu"],
        trigger=None,
    )
    with pytest.raises(ValueError, match="no tasks match"):
        select_tasks(args, tmp_path)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("795", 795),
        ("https://github.com/lightseekorg/tokenspeed/pull/795", 795),
        ("https://github.com/lightseekorg/tokenspeed/pull/795/", 795),
    ],
)
def test_parse_pr_number(value, expected):
    assert parse_pr_number(value) == expected


def test_parse_pr_number_rejects_other_urls():
    with pytest.raises(ValueError, match="pull request"):
        parse_pr_number("https://example.com/pull/795")


def test_source_pr_url_uses_repository_environment(monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", "lightseekorg/tokenspeed")
    assert source_pr_url("884") == "https://github.com/lightseekorg/tokenspeed/pull/884"


def test_print_target_distinguishes_pr_head_from_merge(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("GITHUB_REPOSITORY", "lightseekorg/tokenspeed")
    commits = {"HEAD^2": "pr-head", "HEAD^1": "base-head"}
    monkeypatch.setattr("slurm_submit.git", lambda _repo, *_args: commits[_args[-1]])

    print_target(tmp_path, "884", "merged-test")

    assert capsys.readouterr().out.splitlines() == [
        "Target: PR #884",
        "Link: https://github.com/lightseekorg/tokenspeed/pull/884",
        "Target commit: pr-head",
        "Merged test commit: merged-test",
        "Base commit: base-head",
    ]


def test_print_target_without_pr_uses_current_checkout(capsys, tmp_path):
    print_target(tmp_path, None, "branch-commit")

    assert capsys.readouterr().out.splitlines() == [
        "Target: current checkout",
        "Target commit: branch-commit",
    ]


def test_print_target_accepts_non_merge_checkout(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(
        "slurm_submit.git",
        lambda *_args: (_ for _ in ()).throw(subprocess.CalledProcessError(1, "git")),
    )

    print_target(tmp_path, "884", "pr-head")

    assert capsys.readouterr().out.splitlines()[-1] == "Target commit: pr-head"


def test_pr_and_source_pr_are_mutually_exclusive(tmp_path):
    with pytest.raises(SystemExit):
        parse_args(
            [
                "--config=example.yaml",
                "--pr=884",
                "--source-pr=884",
                f"--artifact-root={tmp_path}",
                f"--cache-dir={tmp_path}",
                "--container-image=example",
            ]
        )


def test_source_pr_uses_current_checkout(monkeypatch, tmp_path):
    captured = {}

    def reject_worktree(*_args):
        raise AssertionError("--source-pr must not create a PR worktree")

    def capture_run(args, repo, _artifact_root, _cache):
        captured.update(repo=repo, source_pr=args.source_pr)
        return 0

    monkeypatch.setattr("slurm_submit.pr_worktree", reject_worktree)
    monkeypatch.setattr("slurm_submit.run", capture_run)

    assert (
        main(
            [
                "--config=example.yaml",
                "--source-pr=884",
                f"--repo-root={tmp_path}",
                f"--artifact-root={tmp_path}",
                f"--cache-dir={tmp_path}",
                "--container-image=example",
            ]
        )
        == 0
    )
    assert captured == {"repo": tmp_path.resolve(), "source_pr": "884"}


@pytest.mark.parametrize("corrupt", [False, True])
def test_snapshot_preserves_published_archive(tmp_path, corrupt):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", repo], check=True)
    subprocess.run(["git", "-C", repo, "config", "user.name", "Test"], check=True)
    subprocess.run(
        ["git", "-C", repo, "config", "user.email", "test@example.com"],
        check=True,
    )
    (repo / "README.md").write_text("test\n")
    subprocess.run(["git", "-C", repo, "add", "README.md"], check=True)
    subprocess.run(["git", "-C", repo, "commit", "-qm", "initial"], check=True)
    commit = subprocess.run(
        ["git", "-C", repo, "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    target = tmp_path / "artifacts" / "snapshots" / f"{commit}.tar"
    snapshot(repo, tmp_path / "artifacts", commit)
    if corrupt:
        target.write_bytes(b"stale")
    original = target.read_bytes()
    inode = target.stat().st_ino
    with target.open("rb") as reader:
        if corrupt:
            with pytest.raises(ValueError, match="Existing snapshot does not match"):
                snapshot(repo, tmp_path / "artifacts", commit)
        else:
            assert snapshot(repo, tmp_path / "artifacts", commit) == target
        assert target.stat().st_ino == inode
        assert os.fstat(reader.fileno()).st_nlink == 1
        assert reader.read() == original == target.read_bytes()
    assert not list(target.parent.glob("*.tmp"))


def test_snapshot_repository_supports_offline_comparison_worktrees(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", repo], check=True)
    subprocess.run(["git", "-C", repo, "config", "user.name", "Test"], check=True)
    subprocess.run(
        ["git", "-C", repo, "config", "user.email", "test@example.com"],
        check=True,
    )
    (repo / "README.md").write_text("base\n")
    subprocess.run(["git", "-C", repo, "add", "README.md"], check=True)
    subprocess.run(["git", "-C", repo, "commit", "-qm", "base"], check=True)
    subprocess.run(
        ["git", "-C", repo, "update-ref", "refs/remotes/origin/main", "HEAD"],
        check=True,
    )
    (repo / "README.md").write_text("candidate\n")
    subprocess.run(["git", "-C", repo, "commit", "-qam", "candidate"], check=True)
    commit = subprocess.run(
        ["git", "-C", repo, "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    expected_base = subprocess.run(
        ["git", "-C", repo, "rev-parse", "origin/main"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    artifacts = tmp_path / "artifacts"
    archive_path = comparison_snapshot(repo, artifacts, commit)

    assert archive_path.name == f"{commit}-{expected_base}-repository.tar"
    # Repeating comparison_snapshot for the same (commit, base) reuses the inode.
    inode = archive_path.stat().st_ino
    with archive_path.open("rb") as reader:
        assert comparison_snapshot(repo, artifacts, commit) == archive_path
        assert archive_path.stat().st_ino == inode
        assert os.fstat(reader.fileno()).st_nlink == 1

    # Advancing origin/main produces a distinct snapshot archive.
    subprocess.run(
        ["git", "-C", repo, "update-ref", "refs/remotes/origin/main", commit],
        check=True,
    )
    advanced_path = comparison_snapshot(repo, artifacts, commit)
    assert advanced_path.name == f"{commit}-{commit}-repository.tar"
    assert advanced_path != archive_path
    subprocess.run(
        ["git", "-C", repo, "update-ref", "refs/remotes/origin/main", expected_base],
        check=True,
    )

    bundle = tmp_path / "repository.bundle"
    with tarfile.open(archive_path) as archive:
        archive.extract(".slurm/repository.bundle", tmp_path, filter="data")
        archive.extract(".slurm/base-revision", tmp_path, filter="data")
    os.replace(tmp_path / ".slurm/repository.bundle", bundle)
    checkout = tmp_path / "checkout"
    subprocess.run(["git", "clone", "-q", bundle, checkout], check=True)
    base_revision = (tmp_path / ".slurm/base-revision").read_text().strip()
    subprocess.run(
        ["git", "-C", checkout, "branch", "-f", "origin/main", base_revision],
        check=True,
    )
    head = subprocess.run(
        ["git", "-C", checkout, "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    base = subprocess.run(
        ["git", "-C", checkout, "rev-parse", "origin/main"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert head == commit
    assert base == expected_base
    assert (checkout / "README.md").read_text() == "candidate\n"
    subprocess.run(
        ["git", "-C", checkout, "worktree", "add", "--detach", tmp_path / "base", base],
        check=True,
    )
    assert (tmp_path / "base" / "README.md").read_text() == "base\n"

    # A corrupted comparison snapshot is rejected without replacing its inode.
    archive_path.write_bytes(b"stale")
    with pytest.raises(ValueError, match="Existing snapshot does not match"):
        comparison_snapshot(repo, artifacts, commit)
    assert not list(archive_path.parent.glob("*.tmp"))


def test_comparison_snapshot_verifies_bundle_contents_and_explicit_bare_config(
    monkeypatch, tmp_path
):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", repo], check=True)
    subprocess.run(["git", "-C", repo, "config", "user.name", "Test"], check=True)
    subprocess.run(
        ["git", "-C", repo, "config", "user.email", "test@example.com"],
        check=True,
    )
    (repo / "README.md").write_text("base\n")
    subprocess.run(["git", "-C", repo, "add", "README.md"], check=True)
    subprocess.run(["git", "-C", repo, "commit", "-qm", "base"], check=True)
    subprocess.run(
        ["git", "-C", repo, "update-ref", "refs/remotes/origin/main", "HEAD"],
        check=True,
    )
    (repo / "README.md").write_text("candidate\n")
    subprocess.run(["git", "-C", repo, "commit", "-qam", "candidate"], check=True)
    commit = subprocess.run(
        ["git", "-C", repo, "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    base = subprocess.run(
        ["git", "-C", repo, "rev-parse", "origin/main"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    gitconfig = tmp_path / "gitconfig"
    gitconfig.write_text("[safe]\n\tbareRepository = explicit\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(gitconfig))

    artifacts = tmp_path / "artifacts"
    archive_path = comparison_snapshot(repo, artifacts, commit)
    # Reuse must succeed even when safe.bareRepository=explicit is set.
    assert comparison_snapshot(repo, artifacts, commit) == archive_path

    def rewrite_bundle(mutated_bundle: bytes) -> None:
        rebuilt = tmp_path / "rebuilt.tar"
        subprocess.run(
            ["git", "-C", str(repo), "archive", f"--output={rebuilt}", commit],
            check=True,
        )
        bundle_file = tmp_path / "mutated.bundle"
        bundle_file.write_bytes(mutated_bundle)
        revision_file = tmp_path / "base-revision"
        revision_file.write_text(f"{base}\n")
        with tarfile.open(rebuilt, "a") as archive:
            archive.add(bundle_file, arcname=".slurm/repository.bundle")
            archive.add(revision_file, arcname=".slurm/base-revision")
        os.replace(rebuilt, archive_path)

    with tarfile.open(archive_path) as archive:
        bundle_stream = archive.extractfile(".slurm/repository.bundle")
        assert bundle_stream is not None
        original_bundle = bundle_stream.read()

    # Truncated packfile after a valid bundle header must be rejected with git stderr.
    header_end = original_bundle.index(b"\n\n") + 2
    rewrite_bundle(original_bundle[: header_end + 10])
    with pytest.raises(
        ValueError,
        match=r"Existing snapshot does not match.*git bundle unbundle failed:",
    ):
        comparison_snapshot(repo, artifacts, commit)

    # Valid packfile that omits the advertised candidate commit must be rejected.
    base_only_bundle = tmp_path / "base-only.bundle"
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "bundle",
            "create",
            "-q",
            str(base_only_bundle),
            "origin/main",
        ],
        check=True,
    )
    base_only_raw = base_only_bundle.read_bytes()
    base_pack = base_only_raw[base_only_raw.index(b"\n\n") + 2 :]
    rewrite_bundle(original_bundle[:header_end] + base_pack)
    with pytest.raises(
        ValueError,
        match=r"Existing snapshot does not match.*git rev-list --objects failed:.*bad object",
    ):
        comparison_snapshot(repo, artifacts, commit)


def test_run_isolates_comparison_and_standard_snapshots_in_mixed_selection(
    monkeypatch, tmp_path
):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", repo], check=True)
    subprocess.run(["git", "-C", repo, "config", "user.name", "Test"], check=True)
    subprocess.run(
        ["git", "-C", repo, "config", "user.email", "test@example.com"],
        check=True,
    )
    eval_config = write_task(repo, runner="gb200-1gpu", task_type="eval")
    bench_config = write_kernel_benchmark(repo)
    subprocess.run(["git", "-C", repo, "add", "."], check=True)
    subprocess.run(["git", "-C", repo, "commit", "-qm", "initial"], check=True)
    subprocess.run(
        ["git", "-C", repo, "update-ref", "refs/remotes/origin/main", "HEAD"],
        check=True,
    )
    commit = subprocess.run(
        ["git", "-C", repo, "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    monkeypatch.setattr(
        "slurm_submit.build_matrix",
        lambda *_: {
            "include": [
                {
                    "config": eval_config,
                    "type": "eval",
                    "runner": "gb200-1gpu",
                    "workflow_stage": "model-test",
                },
                {
                    "config": bench_config,
                    "type": "perf",
                    "runner": "gb200-1gpu",
                    "workflow_stage": "kernel-benchmark",
                },
            ]
        },
    )
    submitted: dict[str, str] = {}

    def capture_submit(task, script, artifact_root, args, submit_commit, **_kwargs):
        assert submit_commit == commit
        submitted[task.config] = script
        return Submission(task, "1", tmp_path / "job.log")

    monkeypatch.setattr("slurm_submit.submit", capture_submit)
    artifacts = tmp_path / "artifacts"
    assert (
        main(
            [
                "--all",
                "--runner=gb200-1gpu",
                "--type=eval",
                "--type=perf",
                f"--repo-root={repo}",
                f"--artifact-root={artifacts}",
                f"--cache-dir={tmp_path / 'cache'}",
                "--container-image=ghcr.io/example/image@sha256:abc",
            ]
        )
        == 0
    )
    assert f"export TOKENSPEED_CI_SOURCE_SHA={commit}\n" in submitted[eval_config]
    assert f"export TOKENSPEED_CI_SOURCE_SHA={commit}\n" in submitted[bench_config]
    assert f"/snapshots/{commit}.tar\n" in submitted[eval_config]
    assert "repository.bundle" not in submitted[eval_config]
    assert f"/snapshots/{commit}-{commit}-repository.tar\n" in submitted[bench_config]
    assert "repository.bundle" in submitted[bench_config]


def test_pr_worktree_rejects_shallow_checkout(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    subprocess.run(["git", "init", "-q", source], check=True)
    subprocess.run(["git", "-C", source, "config", "user.name", "Test"], check=True)
    subprocess.run(
        ["git", "-C", source, "config", "user.email", "test@example.com"], check=True
    )
    (source / "README.md").write_text("test\n")
    subprocess.run(["git", "-C", source, "add", "README.md"], check=True)
    subprocess.run(["git", "-C", source, "commit", "-qm", "initial"], check=True)
    shallow = tmp_path / "shallow"
    subprocess.run(
        ["git", "clone", "-q", "--depth=1", f"file://{source}", shallow],
        check=True,
    )

    with pytest.raises(ValueError, match="fetch-depth: 0"):
        with pr_worktree(shallow, "794"):
            pass


def test_render_script_contains_cluster_requirements():
    script = render_script(
        Task("test/ci/eval/example.yaml", "example", "eval", "gb200-1gpu", 1),
        Path("/shared/source.tar"),
        Path("/shared/runs"),
        Path("/shared/cache"),
        "ghcr.io/example/image@sha256:abc",
        source_sha=TEST_SHA,
        comparison=False,
    )
    assert "--setup-mode=slurm" in script
    assert "--container-remap-root" in script
    container_env = next(
        line for line in script.splitlines() if "--container-env=" in line
    )
    assert "TOKENSPEED_KERNEL_TEST_PART," in container_env
    assert 'gpu_ids="${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}"' not in script
    assert "libcuda.so.1" in script
    assert "libcudart.so.13" in script
    assert "/usr/bin/nvidia-smi" in script
    assert "/shared/cache:/home/runner/.cache" in script
    unset = (
        "unset GITHUB_STEP_SUMMARY GITHUB_OUTPUT GITHUB_ENV GITHUB_PATH "
        "GITHUB_STATE   GITHUB_EVENT_PATH"
    )
    assert unset in script
    assert script.index(unset) < script.index('srun "${srun_args[@]}"')
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)


@pytest.mark.parametrize("nodes", [1, 2])
@pytest.mark.parametrize(
    "yaml_status,failures,attempts,status",
    [(0, 0, 0, 0), (1, 2, 3, 0), (1, 3, 3, 1)],
)
def test_retained_bootstrap_retries_and_stops_before_evaluation(
    tmp_path, monkeypatch, nodes, yaml_status, failures, attempts, status
):
    original = render_script(
        Task("test/ci/eval/example.yaml", "example", "eval", "gb200-4gpu", 4, nodes),
        Path("/shared/original.tar"),
        Path("/shared/runs"),
        Path("/shared/cache"),
        "ghcr.io/example/original@sha256:abc",
        source_sha=TEST_SHA,
        comparison=False,
    )
    script = harden_bootstrap(original)
    assert harden_bootstrap(script) == script
    pattern = r"^(?:container|server|client)_command=\(\n(.*?)\n\)$"
    old_commands = [shlex.split(s) for s in re.findall(pattern, original, re.M | re.S)]
    commands = [shlex.split(s) for s in re.findall(pattern, script, re.M | re.S)]
    assert len(commands) == (1 if nodes == 1 else 2)
    for old, new in zip(old_commands, commands):
        assert old[:2] + old[3:] == new[:2] + new[3:]
        assert new[2] == commands[0][2]
    for before, after in zip(original.splitlines(), script.splitlines()):
        if "python3 -m pip install" not in before:
            assert before == after
    pip_log, sleep_log, pipeline_log = (
        tmp_path / name for name in ("pip", "sleep-log", "pipeline")
    )
    (tmp_path / "python3").write_text(textwrap.dedent("""\
        #!/bin/bash
        if [ "$1" = -c ]; then exit "$YAML_STATUS"; fi
        if [ "$1" = -m ] && [ "$2" = pip ]; then
          printf '%s\\n' "$*" >> "$PIP_LOG"
          [ "$(wc -l < "$PIP_LOG")" -le "$PIP_FAILURES" ] && exit 7
          exit 0
        fi
        printf '%s\\n' "$*" >> "$PIPELINE_LOG"
        exit 0
        """))
    (tmp_path / "sleep").write_text(
        '#!/bin/bash\nprintf "%s\\n" "$1" >> "$SLEEP_LOG"\n'
    )
    for name in ("python3", "sleep"):
        (tmp_path / name).chmod(0o755)
    for name, value in {
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "YAML_STATUS": str(yaml_status),
        "PIP_FAILURES": str(failures),
        "PIP_LOG": str(pip_log),
        "SLEEP_LOG": str(sleep_log),
        "PIPELINE_LOG": str(pipeline_log),
        "SLURMD_NODENAME": "node",
    }.items():
        monkeypatch.setenv(name, value)
    result = subprocess.run(commands[0], capture_output=True, text=True)
    assert result.returncode == status
    calls = pip_log.read_text().splitlines() if pip_log.exists() else []
    assert len(calls) == attempts
    for call in calls:
        assert "--timeout 120" in call and "--progress-bar off" in call
        assert "--target=/tmp/tokenspeed-ci-python PyYAML>=6,<7" in call
        assert "--no-cache-dir" not in call
    sleeps = sleep_log.read_text().splitlines() if sleep_log.exists() else []
    assert sleeps == ["10"] * max(0, attempts - 1)
    assert pipeline_log.exists() == (status == 0)


def test_render_script_carries_the_tokenspeed_mla_override_into_the_container():
    script = render_script(
        Task("test/ci/eval/example.yaml", "example", "eval", "gb300-4gpu", 4, nodes=2),
        Path("/shared/source.tar"),
        Path("/shared/runs"),
        Path("/shared/cache"),
        "ghcr.io/example/image@sha256:abc",
        source_sha=TEST_SHA,
        comparison=False,
    )

    container_env = [line for line in script.splitlines() if "--container-env=" in line]
    assert len(container_env) == 2
    assert all("INSTALL_TOKENSPEED_MLA_FROM_SOURCE," in line for line in container_env)


def test_render_script_mounts_only_allocated_gb300_devices():
    script = render_script(
        Task("test/ci/ut/example.yaml", "example", "ut", "gb300-1gpu", 1),
        Path("/shared/source.tar"),
        Path("/shared/runs"),
        Path("/shared/cache"),
        "ghcr.io/example/image@sha256:abc",
        source_sha=TEST_SHA,
        comparison=False,
    )

    assert 'gpu_ids="${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}"' in script
    assert 'device="/dev/nvidia$gpu"' in script
    assert 'elif [[ "$token" =~ ^([0-9]+)-([0-9]+)$ ]]' in script
    assert "No NVIDIA device nodes matched Slurm GPU allocation" in script
    assert "\n  /dev/nvidiactl \\\n" in script
    assert "\n  /dev/nvidia-uvm \\\n" in script
    assert "\n  /dev/nvidia-uvm-tools \\\n" in script
    assert "\n  /dev/nvidia-nvswitchctl \\\n" in script
    assert "\n  /dev/nvidia-caps \\\n" in script
    assert "\n  /dev/nvidia-caps-imex-channels; do\n" in script
    assert 'local_user="${USER:-$(id -un)}"' in script
    assert (
        'local_model_root="${TS_CI_LOCAL_MODEL_ROOT:-/scratch/${local_user}-models}"'
        in script
    )
    assert 'model_mounts+=("$local_model_root:/models:ro")' in script
    assert '"${gpu_mounts[@]}" "${model_mounts[@]}" "${mounts[@]}"' in script
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)

    multinode_script = render_script(
        Task(
            "test/ci/eval/example.yaml",
            "example",
            "eval",
            "slurm-gb300-4node-4gpu",
            16,
            nodes=4,
        ),
        Path("/shared/source.tar"),
        Path("/shared/runs"),
        Path("/shared/cache"),
        "ghcr.io/example/image@sha256:abc",
        source_sha=TEST_SHA,
        comparison=False,
    )
    assert 'gpu_ids="${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}"' in multinode_script


def test_render_multinode_gb300_keeps_devices_out_of_client_step():
    script = render_script(
        Task(
            "test/ci/eval/example.yaml",
            "example",
            "eval",
            "gb300-4gpu",
            4,
            nodes=2,
        ),
        Path("/shared/source.tar"),
        Path("/shared/runs"),
        Path("/shared/cache"),
        "ghcr.io/example/image@sha256:abc",
        source_sha=TEST_SHA,
        comparison=False,
    )

    assert (
        'server_mounts=("$server_src:/workspace" "$server_tmp:/tmp" '
        '"${gpu_mounts[@]}" "${model_mounts[@]}" "${mounts[@]}")' in script
    )
    assert (
        'client_mounts=("$client_src:/workspace" "$client_tmp:/tmp" '
        '"${mounts[@]}")' in script
    )
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)


def test_multi_node_client_step_reads_server_output_from_shared_run_dir(
    tmp_path, monkeypatch
):
    script = render_script(
        Task("test/ci/eval/example.yaml", "example", "eval", "gb200-4gpu", 4, 2),
        tmp_path / "source.tar",
        tmp_path / "runs",
        tmp_path / "cache",
        "ghcr.io/example/image@sha256:abc",
        source_sha=TEST_SHA,
        comparison=False,
    )
    # The server step logs a line and keeps serving; the client step passes
    # only once that line reaches server.log in the job's run directory,
    # which the client container mounts as /workspace/.ci-artifacts.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "srun").write_text(textwrap.dedent("""\
        #!/bin/bash
        for arg; do
          case "$arg" in
            tokenspeed-server) echo "0: startup_timing {}"; exec sleep 30 ;;
            tokenspeed-client)
              for _ in $(seq 100); do
                grep -q startup_timing "$RUN/server.log" 2>/dev/null && exit 0
                sleep 0.1
              done
              exit 3 ;;
          esac
        done
        exit 0
        """))
    (bin_dir / "scontrol").write_text("#!/bin/bash\necho node-1\n")
    (bin_dir / "ldconfig").write_text("#!/bin/bash\nexit 0\n")
    for name in ("srun", "scontrol", "ldconfig"):
        (bin_dir / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("SLURM_JOB_ID", "7")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node-[1-2]")
    monkeypatch.setenv("RUN", str(tmp_path / "runs" / "7"))

    result = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=60
    )

    assert result.returncode == 0, result.stderr
    # The job log keeps the server output as well.
    assert "0: startup_timing {}" in result.stdout


def test_render_script_orchestrates_multi_node_server_and_head_client():
    script = render_script(
        Task(
            "test/ci/eval/example.yaml",
            "example",
            "eval",
            "slurm-gb200-4node-4gpu",
            4,
            4,
        ),
        Path("/shared/source.tar"),
        Path("/shared/runs"),
        Path("/shared/cache"),
        "ghcr.io/example/image@sha256:abc",
        source_sha=TEST_SHA,
        comparison=False,
    )

    assert "--nodes=4" in script
    assert "--ntasks=4" in script
    assert "--ntasks-per-node=1" in script
    assert "--gres=gpu:4" in script
    assert (
        'head_node="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n \'1p\')"'
        in script
    )
    assert 'client_prepare_args+=(--nodelist="$head_node")' in script
    assert 'image_prepare_args+=(--nodelist="$head_node")' in script
    image_prepare_block = script.split("image_prepare_args=(", 1)[1].split(")", 1)[0]
    assert "--container-image=" in image_prepare_block
    assert 'client_srun_args+=(--nodelist="$head_node")' in script
    assert "--serve-only" in script
    assert "--external-server" in script
    assert "SLURM_STEP_NUM_NODES" in script
    assert "tokenspeed-prepare" in script
    assert "tokenspeed-client-prepare" in script
    assert 'server_src="$scratch/server-src"' in script
    assert 'client_src="$scratch/client-src"' in script
    assert "tokenspeed-cleanup" in script
    assert "trap cleanup EXIT" in script
    assert 'srun "${image_prepare_args[@]}" true' in script
    assert script.index('srun "${image_prepare_args[@]}" true') < script.index(
        'srun "${server_srun_args[@]}"'
    )
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)


def test_submit_requests_multi_node_allocation(capsys, tmp_path):
    task = Task(
        "test/ci/eval/example.yaml",
        "example",
        "eval",
        "slurm-gb200-4node-4gpu",
        4,
        4,
    )
    args = argparse.Namespace(
        partition="batch",
        time="01:00:00",
        nodelist=None,
        render=True,
    )

    submit(task, "#!/bin/bash\n", tmp_path, args, "a" * 40)

    command = capsys.readouterr().out.splitlines()[0]
    assert "--nodes=4" in command
    assert "--ntasks=4" in command
    assert "--ntasks-per-node=1" in command
    assert "--gres=gpu:4" in command


def test_result_detail_reports_eval_score(tmp_path):
    result = tmp_path / "result.json"
    result.write_text(
        '{"eval_score_check": {"score": 0.95, "threshold": 0.9, "passed": true}}'
    )
    assert result_detail(result) == "score=0.95, threshold=0.9"


def test_write_report_collects_logs_and_results(monkeypatch, tmp_path):
    monkeypatch.setenv("GITHUB_REPOSITORY", "lightseekorg/tokenspeed")
    log = tmp_path / "job.log"
    log.write_text("task output\n")
    run_root = tmp_path / "runs"
    result = run_root / "123" / "result.json"
    result.parent.mkdir(parents=True)
    result.write_text('{"error": ""}')
    task = Task("test/ci/eval/example.yaml", "example", "eval", "gb200-1gpu", 1)

    report = tmp_path / "report"
    write_report(
        [Submission(task, "123", log)],
        {
            "123": {
                "state": "COMPLETED",
                "elapsed": "00:01:00",
                "exit_code": "0:0",
            }
        },
        run_root,
        report,
        source_pr="884",
    )

    assert (report / "123.log").read_text() == "task output\n"
    assert (report / "123-result.json").exists()
    manifest_task = json.loads((report / "manifest.json").read_text())[0]["task"]
    assert manifest_task == {
        "config": "test/ci/eval/example.yaml",
        "name": "example",
        "task_type": "eval",
        "runner": "gb200-1gpu",
        "gpus": 1,
        "nodes": 1,
    }
    assert (
        "| 123 | eval | gb200-1gpu | example | ✅ |"
        in (report / "summary.md").read_text()
    )
    assert (
        "**Target PR:** [#884](https://github.com/lightseekorg/tokenspeed/pull/884)"
        in (report / "summary.md").read_text()
    )


def test_write_report_copies_published_artifacts_and_summary(tmp_path):
    log = tmp_path / "job.log"
    log.write_text("benchmark output\n")
    run_root = tmp_path / "runs"
    published = run_root / "123" / "published"
    (published / "logs").mkdir(parents=True)
    (published / "comparison.json").write_text('{"suite_id": "sm100"}\n')
    (published / "logs" / "setup.log").write_text("ok\n")
    (published / "summary.md").write_text(
        "# NVIDIA kernel benchmark comparison\n\n**Passed:** all cases passed.\n"
    )
    (run_root / "123" / "result.json").write_text('{"ok": true}')
    task = Task(
        "test/ci/perf/kernel-benchmark-nvidia-sm100.yaml",
        "kernel-benchmark-nvidia-sm100",
        "perf",
        "gb200-1gpu",
        1,
    )

    report = tmp_path / "report"
    assert write_report(
        [Submission(task, "123", log)],
        {
            "123": {
                "state": "COMPLETED",
                "elapsed": "00:10:00",
                "exit_code": "0:0",
            }
        },
        run_root,
        report,
    )

    copied = report / "123-published"
    assert json.loads((copied / "comparison.json").read_text()) == {"suite_id": "sm100"}
    assert (copied / "logs" / "setup.log").read_text() == "ok\n"
    summary_text = (report / "summary.md").read_text()
    assert "### kernel-benchmark-nvidia-sm100 (123-published)" in summary_text
    assert "# NVIDIA kernel benchmark comparison" in summary_text
    assert "**Passed:** all cases passed." in summary_text


def test_write_report_skips_published_symlinks(tmp_path):
    secret_file = tmp_path / "host-secret.txt"
    secret_file.write_text("TOP_SECRET_FILE\n")
    secret_dir = tmp_path / "host-secret-dir"
    secret_dir.mkdir()
    (secret_dir / "nested.txt").write_text("TOP_SECRET_DIR\n")
    (secret_dir / "summary.md").write_text("TOP_SECRET_SUMMARY\n")

    run_root = tmp_path / "runs"
    log_a = tmp_path / "job-a.log"
    log_a.write_text("ok\n")
    published_a = run_root / "123" / "published"
    (published_a / "logs").mkdir(parents=True)
    (published_a / "comparison.json").write_text('{"suite_id": "sm100"}\n')
    (published_a / "escape.txt").symlink_to(secret_file)
    (published_a / "escape-dir").symlink_to(secret_dir)
    (published_a / "logs" / "dangling.log").symlink_to("/nonexistent/container/path")
    (published_a / "summary.md").symlink_to(secret_file)
    (run_root / "123" / "result.json").write_text('{"ok": true}')

    log_b = tmp_path / "job-b.log"
    log_b.write_text("ok\n")
    (run_root / "124").mkdir(parents=True)
    (run_root / "124" / "published").symlink_to(secret_dir)
    (run_root / "124" / "result.json").write_text('{"ok": true}')

    task = Task(
        "test/ci/perf/kernel-benchmark-nvidia-sm100.yaml",
        "kernel-benchmark-nvidia-sm100",
        "perf",
        "gb200-1gpu",
        1,
    )
    report = tmp_path / "report"
    assert write_report(
        [Submission(task, "123", log_a), Submission(task, "124", log_b)],
        {
            "123": {"state": "COMPLETED", "elapsed": "00:01:00", "exit_code": "0:0"},
            "124": {"state": "COMPLETED", "elapsed": "00:01:00", "exit_code": "0:0"},
        },
        run_root,
        report,
    )

    copied_a = report / "123-published"
    assert json.loads((copied_a / "comparison.json").read_text()) == {
        "suite_id": "sm100"
    }
    assert not (copied_a / "escape.txt").exists()
    assert not (copied_a / "escape-dir").exists()
    assert not (copied_a / "logs" / "dangling.log").exists()
    assert not (copied_a / "summary.md").exists()
    assert not (report / "124-published").exists()

    summary_text = (report / "summary.md").read_text()
    assert "TOP_SECRET_FILE" not in summary_text
    assert "TOP_SECRET_DIR" not in summary_text
    assert "TOP_SECRET_SUMMARY" not in summary_text
    assert len(json.loads((report / "manifest.json").read_text())) == 2


def test_report_surfaces_eval_threshold_failure(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    failure = "eval score 0.9 does not satisfy threshold >= 0.93"
    runs = tmp_path / "runs"
    directory = runs / "123"
    directory.mkdir(parents=True)
    (directory / "result.json").write_text(
        json.dumps(
            {
                "ok": False,
                "error": failure,
                "eval_score_check": {
                    "score": 0.9,
                    "threshold": ">= 0.93",
                    "passed": False,
                },
            }
        )
    )
    log = directory / "task.log"
    log.write_text(
        "evalscope - INFO: evaluation finished\n"
        f"error: {failure}\n" + "cleanup noise\n" * 50
    )
    task = Task("eval.yaml", "example-eval", "eval", "b200-4gpu", 4)
    states = {"123": {"state": "FAILED", "elapsed": "1s", "exit_code": "1:0"}}
    report = tmp_path / "report"

    write_report([Submission(task, "123", log)], states, runs, report)

    assert f"FAILED (exit 1:0). error: {failure}" in capsys.readouterr().out
    row = next(
        line
        for line in (report / "summary.md").read_text().splitlines()
        if line.startswith("| 123 |")
    )
    assert f"| error: {failure} |" in row


def test_pack_report_surfaces_failed_test_without_failing_sibling(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    runs = tmp_path / "runs"
    submissions = []
    failure = "FAILED test/example.py::test_output - ValueError: 100% invalid backend"
    for slot in range(2):
        directory = runs / "123" / str(slot)
        directory.mkdir(parents=True)
        (directory / "result.json").write_text(json.dumps({"ok": slot == 0}))
        (directory / "exit-code").write_text("0" if slot == 0 else "1")
        log = directory / "task.log"
        log.write_text(
            "passed\n"
            if slot == 0
            else f"\x1b[31m{failure}\x1b[0m\nE   100% invalid ~~~ </details>\n"
            + "::error::untrusted log command\n"
            + "warning noise\n" * 100
        )
        submissions.append(
            Submission(
                Task("ut.yaml", f"ut-{slot}", "ut", "b200-1gpu", 1), "123", log, slot
            )
        )
    states = {"123": {"state": "FAILED", "elapsed": "1s", "exit_code": "1:0"}}
    print_progress(submissions, states, runs)
    progress = capsys.readouterr().out
    assert "[PASS]" in progress and "ut-0" in progress
    assert progress.count("[FAIL]") == 1

    report = tmp_path / "report"
    write_report(submissions, states, runs, report)
    output = capsys.readouterr().out
    assert output.count("::error title=Slurm task failed::") == 1
    assert "ut-1" in output and failure.replace("%", "%25") in output
    assert "::error::untrusted log command" not in output
    summary = (report / "summary.md").read_text()
    assert failure in summary and "123-1.log" in summary
    assert "warning noise" not in summary and "\x1b" not in summary
    assert "~~~~text" in summary  # Log text cannot close its Markdown fence.
    rows = json.loads((report / "manifest.json").read_text())
    assert [row["state"] for row in rows] == ["COMPLETED", "FAILED"]
    assert states["123"]["state"] == "FAILED"  # Allocation result is unchanged.


def test_pack_report_distinguishes_incomplete_task_from_timeout(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    runs = tmp_path / "runs"
    directory = runs / "123" / "0"
    directory.mkdir(parents=True)
    (directory / "result.json").write_text('{"ok": true}')
    log = directory / "task.log"
    log.write_text("setup failed: 100%\n::error::not a workflow command\n")
    submission = Submission(
        Task("ut.yaml", "optional-ut", "ut", "b200-1gpu", 1), "123", log, 0, True
    )
    states = {"123": {"state": "RUNNING", "elapsed": "1s", "exit_code": ""}}
    print_progress([submission], states, runs)
    assert "[RUN ]" in capsys.readouterr().out
    states["123"]["state"] = "TIMEOUT"
    report = tmp_path / "report"
    write_report([submission], states, runs, report)
    output = capsys.readouterr().out
    assert "::warning title=Slurm task failed::" in output
    assert "::error::" not in output
    summary = (report / "summary.md").read_text()
    assert "Allocation TIMEOUT; task result or exit code missing" in summary
    assert json.loads((report / "manifest.json").read_text())[0]["state"] == "TIMEOUT"


def test_queued_states_queries_only_requested_jobs(monkeypatch):
    def fake_run(command, **kwargs):
        assert command == [
            "squeue",
            "--noheader",
            "--jobs=123,456",
            "--format=%i|%T|%M|%R",
        ]
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=(
                "123|RUNNING|00:01|node-a\n"
                "456|PENDING|00:00|Resources\n"
                "999|RUNNING|12:00|node-private\n"
            ),
            stderr="",
        )

    monkeypatch.setattr("slurm_submit.subprocess.run", fake_run)
    assert queued_states(["123", "456"]) == {
        "123": {
            "state": "RUNNING",
            "elapsed": "00:01",
            "exit_code": "",
            "reason": "",
        },
        "456": {
            "state": "PENDING",
            "elapsed": "00:00",
            "exit_code": "",
            "reason": "Resources",
        },
    }


def test_slurm_states_reports_cancelled_job_as_terminal(monkeypatch, tmp_path):
    def fake_run(command, **kwargs):
        assert command[0] == "sacct"
        return subprocess.CompletedProcess(
            command, 0, stdout="123|CANCELLED by 4009|00:00:05|0:0\n", stderr=""
        )

    monkeypatch.setattr("slurm_submit.subprocess.run", fake_run)
    states = slurm_states(["123"])
    assert states == {
        "123": {"state": "CANCELLED", "elapsed": "00:00:05", "exit_code": "0:0"}
    }
    # A cancelled pack reports its task's missing result instead of hiding it.
    submission = Submission(
        Task("ut.yaml", "ut-0", "ut", "b200-1gpu", 1), "123", tmp_path / "log", 0
    )
    assert task_state(submission, states["123"], tmp_path, None)["reason"] == (
        "Allocation CANCELLED; task result or exit code missing"
    )


def test_scontrol_states_parses_terminal_job(monkeypatch):
    outputs = iter(
        [
            "JobId=123 JobState=COMPLETED RunTime=00:37:01 "
            "DerivedExitCode=9:0 ExitCode=0:0\n",
            "JobId=123 JobState=COMPLETING RunTime=00:37:01 ExitCode=0:0\n",
        ]
    )

    def fake_run(command, **kwargs):
        assert command == ["scontrol", "show", "job", "-o", "123"]
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=next(outputs),
            stderr="",
        )

    monkeypatch.setattr("slurm_submit.subprocess.run", fake_run)

    assert scontrol_states(["123"]) == {
        "123": {
            "state": "COMPLETED",
            "elapsed": "00:37:01",
            "exit_code": "0:0",
        }
    }
    assert scontrol_states(["123"]) == {}


def test_slurm_queue_times_reports_wait_and_unstarted_jobs(monkeypatch):
    def fake_run(command, **kwargs):
        assert command[-1] == "--format=JobIDRaw,Submit,Start"
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=(
                "123|2026-12-18T09:00:00|2026-12-18T09:31:15\n"
                "456|2026-12-18T09:05:00|Unknown\n"
                "999|2026-12-18T08:00:00|2026-12-18T08:00:01\n"
            ),
            stderr="",
        )

    monkeypatch.setattr("slurm_submit.subprocess.run", fake_run)

    assert slurm_queue_times(["123", "456"]) == {
        "123": {
            "submitted": "2026-12-18T09:00:00",
            "started": "2026-12-18T09:31:15",
            "queue_s": 1875,
        },
        "456": {
            "submitted": "2026-12-18T09:05:00",
            "started": "Unknown",
            "queue_s": None,
        },
    }


def test_wait_all_reports_each_jobs_queue_time(monkeypatch, tmp_path):
    monkeypatch.setattr("slurm_submit.queued_states", lambda _ids: {})
    monkeypatch.setattr(
        "slurm_submit.slurm_states",
        lambda _ids: {
            "123": {"state": "COMPLETED", "elapsed": "00:01:00", "exit_code": "0:0"}
        },
    )
    monkeypatch.setattr(
        "slurm_submit.slurm_queue_times",
        lambda _ids: {
            "123": {
                "submitted": "2026-12-18T09:00:00",
                "started": "2026-12-18T09:02:00",
                "queue_s": 120,
            }
        },
    )
    submission = Submission(
        Task("test/ci/eval/example.yaml", "example", "eval", "gb300-4gpu", 4),
        "123",
        tmp_path / "123.log",
    )
    report = tmp_path / "report"

    assert wait_all([submission], tmp_path / "runs", report)
    (row,) = json.loads((report / "manifest.json").read_text())
    assert (row["state"], row["queue_s"], row["started"]) == (
        "COMPLETED",
        120,
        "2026-12-18T09:02:00",
    )


def test_wait_all_uses_scontrol_when_accounting_is_empty(monkeypatch, tmp_path):
    monkeypatch.setattr("slurm_submit.queued_states", lambda _ids: {})
    monkeypatch.setattr("slurm_submit.slurm_states", lambda _ids: {})
    monkeypatch.setattr("slurm_submit.slurm_queue_times", lambda _ids: {})
    monkeypatch.setattr(
        "slurm_submit.scontrol_states",
        lambda _ids: {
            "123": {
                "state": "COMPLETED",
                "elapsed": "00:01:00",
                "exit_code": "0:0",
            }
        },
    )

    submission = Submission(
        Task("test/ci/eval/example.yaml", "example", "eval", "gb300-4gpu", 4),
        "123",
        tmp_path / "123.log",
    )
    assert wait_all([submission], tmp_path / "runs", tmp_path / "report")


def test_wait_all_rejects_missing_required_pack_results(monkeypatch, tmp_path):
    states = {"123": {"state": "COMPLETED", "elapsed": "1s", "exit_code": "0:0"}}
    monkeypatch.setattr("slurm_submit.queued_states", lambda _ids: {})
    monkeypatch.setattr("slurm_submit.slurm_states", lambda _ids: states)
    monkeypatch.setattr("slurm_submit.slurm_queue_times", lambda _ids: {})
    monkeypatch.setattr("slurm_submit.scontrol_states", lambda _ids: {})
    monkeypatch.setattr("slurm_submit.time.sleep", lambda _seconds: None)
    monkeypatch.setattr("slurm_submit.pack_step_states", lambda job_ids: {"123": {}})
    submission = Submission(
        Task("ut.yaml", "kernel-ut", "ut", "b200-1gpu", 1),
        "123",
        tmp_path / "task.log",
        0,
    )
    report = tmp_path / "report"
    assert not wait_all([submission], tmp_path / "runs", report)
    assert json.loads((report / "manifest.json").read_text())[0]["state"] == "FAILED"


def test_wait_all_collects_delayed_pack_results(monkeypatch, tmp_path):
    states = {"123": {"state": "COMPLETED", "elapsed": "1s", "exit_code": "0:0"}}
    monkeypatch.setattr("slurm_submit.queued_states", lambda _ids: {})
    monkeypatch.setattr("slurm_submit.slurm_states", lambda _ids: states)
    monkeypatch.setattr("slurm_submit.slurm_queue_times", lambda _ids: {})
    monkeypatch.setattr("slurm_submit.scontrol_states", lambda _ids: {})
    runs = tmp_path / "runs"
    submissions = []
    for slot in range(2):
        directory = runs / "123" / str(slot)
        directory.mkdir(parents=True)
        (directory / "result.json").write_text("{" if slot == 0 else '{"ok": false}')
        if slot == 1:
            (directory / "exit-code").write_text("1")
        submissions.append(
            Submission(
                Task("ut.yaml", f"ut-{slot}", "ut", "b200-1gpu", 1),
                "123",
                directory / "task.log",
                slot,
                optional=slot == 1,
            )
        )

    def publish_result(_seconds):
        directory = runs / "123" / "0"
        (directory / "result.json").write_text('{"ok": true}')
        (directory / "exit-code").write_text("0")

    monkeypatch.setattr("slurm_submit.time.sleep", publish_result)
    report = tmp_path / "report"
    assert wait_all(submissions, runs, report)
    rows = json.loads((report / "manifest.json").read_text())
    assert [row["state"] for row in rows] == ["COMPLETED", "FAILED"]
    assert json.loads((report / "123-0-result.json").read_text())["ok"] is True


def make_pack(runs, slots):
    submissions = []
    for slot in range(slots):
        directory = runs / "123" / str(slot)
        directory.mkdir(parents=True)
        submissions.append(
            Submission(
                Task("ut.yaml", f"ut-{slot}", "ut", "b200-1gpu", 1),
                "123",
                directory / "task.log",
                slot,
            )
        )
    return submissions


def test_failed_pack_waits_for_delayed_sibling_results(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    states = {"123": {"state": "FAILED", "elapsed": "1s", "exit_code": "1:0"}}
    monkeypatch.setattr("slurm_submit.queued_states", lambda _ids: {})
    monkeypatch.setattr("slurm_submit.slurm_states", lambda _ids: states)
    monkeypatch.setattr("slurm_submit.slurm_queue_times", lambda _ids: {})
    runs = tmp_path / "runs"
    submissions = make_pack(runs, 3)
    failure = "FAILED test/example.py::test_output - TypeError: missing argument"
    for slot, submission in enumerate(submissions):
        directory = submission.log.parent
        (directory / "result.json").write_text(json.dumps({"ok": slot != 1}))
        submission.log.write_text(f"{failure}\n" if slot == 1 else "passed\n")
    (runs / "123" / "0" / "exit-code").write_text("0")

    def publish_exit_codes(_seconds):
        (runs / "123" / "1" / "exit-code").write_text("1")
        (runs / "123" / "2" / "exit-code").write_text("0")

    monkeypatch.setattr("slurm_submit.time.sleep", publish_exit_codes)
    report = tmp_path / "report"
    assert not wait_all(submissions, runs, report)
    rows = json.loads((report / "manifest.json").read_text())
    assert [row["state"] for row in rows] == ["COMPLETED", "FAILED", "COMPLETED"]
    output = capsys.readouterr().out
    assert output.count("::error title=Slurm task failed::") == 1
    assert f"ut-1: FAILED (exit 1:0). {failure}" in output


def test_failed_pack_reports_test_error_when_exit_code_never_arrives(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    states = {"123": {"state": "FAILED", "elapsed": "1s", "exit_code": "1:0"}}
    monkeypatch.setattr("slurm_submit.queued_states", lambda _ids: {})
    monkeypatch.setattr("slurm_submit.slurm_states", lambda _ids: states)
    monkeypatch.setattr("slurm_submit.slurm_queue_times", lambda _ids: {})
    monkeypatch.setattr("slurm_submit.time.sleep", lambda _seconds: None)
    # Slot 0's step failed; slot 1's script never reached its step.
    monkeypatch.setattr(
        "slurm_submit.pack_step_states",
        lambda job_ids: {
            job_id: {0: {"state": "FAILED", "exit_code": "1:0"}} for job_id in job_ids
        },
    )
    runs = tmp_path / "runs"
    submissions = make_pack(runs, 2)
    failure = "FAILED test/example.py::test_output - TypeError: missing argument"
    submissions[0].log.write_text(f"{failure}\n")
    submissions[1].log.write_text("collecting tests\n")
    report = tmp_path / "report"
    assert not wait_all(submissions, runs, report)
    rows = json.loads((report / "manifest.json").read_text())
    assert [row["state"] for row in rows] == ["FAILED", "FAILED"]
    assert [row["exit_code"] for row in rows] == ["1:0", ""]
    missing = "Allocation FAILED; task result or exit code missing"
    failed_step = f"{missing}; its Slurm step ended FAILED"
    no_step = f"{missing}; Slurm recorded no step for this task"
    # The test error leads when the log has one; the missing file stays visible.
    assert rows[0]["detail"].splitlines() == [failure, failed_step]
    assert rows[1]["detail"].splitlines() == [no_step, "collecting tests"]
    output = capsys.readouterr().out
    assert f"ut-0: FAILED (exit 1:0). {failure}" in output
    assert f"ut-1: FAILED (exit unknown). {no_step}" in output


def test_failed_task_annotation_names_the_test_pytest_reports(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    # The failing test logs an error and runs pytest on a file that fails too,
    # so its captured output holds both before pytest's own summary.
    (tmp_path / "inner.py").write_text("def test_inner():\n    assert not True\n")
    (tmp_path / "outer.py").write_text(textwrap.dedent("""
            import logging
            import subprocess
            import sys


            def test_outer():
                logging.getLogger("cache").error("expected cleanup error")
                command = [sys.executable, "-m", "pytest", "inner.py"]
                subprocess.run(command, check=False)
                raise ValueError("real cause")
            """))
    runs = tmp_path / "runs"
    submissions = make_pack(runs, 1)
    directory = submissions[0].log.parent
    (directory / "result.json").write_text('{"ok": false}')
    (directory / "exit-code").write_text("1")
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "outer.py"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 1, completed.stdout + completed.stderr
    assert re.search(r"^ERROR +cache:outer.py", completed.stdout, re.MULTILINE)
    assert re.search(r"^FAILED inner.py::test_inner", completed.stdout, re.MULTILINE)
    submissions[0].log.write_text(completed.stdout)

    states = {"123": {"state": "FAILED", "elapsed": "1s", "exit_code": "1:0"}}
    assert not write_report(submissions, states, runs, tmp_path / "report")
    failure = "FAILED outer.py::test_outer - ValueError: real cause"
    assert f"ut-0: FAILED (exit 1:0). {failure}" in capsys.readouterr().out


SUMMARY = "=========== short test summary info ==========="
NESTED = [SUMMARY, "FAILED ../tmp/test_f.py::test_it - assert not True"]


def suite_block(name, output, outcome=None):
    """The lines `run_unittest_files` prints for one finished test file."""
    return [
        f"Output (0/1): {name}",
        *output,
        "End (0/1):",
        f"filename={name!r}, elapsed=1, estimated_time=1",
        *([f"✗ {outcome}"] if outcome else []),
    ]


def test_passing_suite_file_does_not_replace_a_failed_one():
    failure = "FAILED test/a.py::test_a - ValueError: real cause"
    failed = suite_block(
        "test/a.py", [SUMMARY, failure], "FAILED: test/a.py returned exit code 1"
    )
    # The passing file runs the suite runner itself, on a file that fails.
    nested = suite_block(
        "/tmp/test_f.py", NESTED, "FAILED: /tmp/test_f.py returned exit code 1"
    )
    passed = suite_block("test/runner.py", nested)
    assert pytest_failures(failed + passed) == [failure]
    assert pytest_failures(passed + failed) == [failure]


def test_every_failed_suite_file_is_reported():
    lines = []
    failures = []
    for name in ("test/a.py", "test/b.py"):
        failures.append(f"FAILED {name}::test_it - ValueError: {name}")
        lines += suite_block(
            name,
            [*NESTED, SUMMARY, failures[-1]],
            f"FAILED: {name} returned exit code 1",
        )
    assert pytest_failures(lines) == failures


@pytest.mark.parametrize(
    "outcome",
    [
        "TIMEOUT: test/a.py after 60 seconds",
        "FAILED: test/a.py returned exit code -11",
    ],
)
def test_killed_suite_file_is_not_blamed_on_a_nested_test(outcome):
    lines = suite_block("test/a.py", NESTED, outcome)
    assert pytest_failures(lines) == [f"✗ {outcome}"]


def test_later_summary_keeps_failures_of_earlier_pytest_commands():
    first = "FAILED test/a.py::test_a - ValueError: a"
    second = "FAILED test/b.py::test_b - ValueError: b"
    skipped = [SUMMARY, "SKIPPED [1] test/c.py:3: needs a GPU"]
    assert pytest_failures([SUMMARY, first, *skipped]) == [first]
    assert pytest_failures([SUMMARY, first, SUMMARY, second]) == [second, first]


def test_interrupted_pack_reports_without_waiting(monkeypatch, tmp_path):
    states = {"123": {"state": "TIMEOUT", "elapsed": "1s", "exit_code": "0:0"}}
    monkeypatch.setattr("slurm_submit.queued_states", lambda _ids: {})
    monkeypatch.setattr("slurm_submit.slurm_states", lambda _ids: states)
    monkeypatch.setattr("slurm_submit.slurm_queue_times", lambda _ids: {})
    waits = []
    monkeypatch.setattr("slurm_submit.time.sleep", waits.append)
    monkeypatch.setattr(
        "slurm_submit.pack_step_states",
        lambda job_ids: {
            job_id: {0: {"state": "CANCELLED", "exit_code": "0:15"}}
            for job_id in job_ids
        },
    )
    report = tmp_path / "report"
    assert not wait_all(make_pack(tmp_path / "runs", 1), tmp_path / "runs", report)
    assert waits == []
    row = json.loads((report / "manifest.json").read_text())[0]
    assert row["state"] == "TIMEOUT"
    assert row["exit_code"] == "0:15"
    assert row["detail"].splitlines()[0] == (
        "Allocation TIMEOUT; task result or exit code missing; "
        "its Slurm step ended CANCELLED"
    )


def test_pack_without_accounting_record_reports_steps_unknown(monkeypatch, tmp_path):
    # Terminal state came from scontrol because accounting has no row yet.
    states = {"123": {"state": "FAILED", "elapsed": "1s", "exit_code": "1:0"}}
    monkeypatch.setattr("slurm_submit.queued_states", lambda _ids: {})
    monkeypatch.setattr("slurm_submit.slurm_states", lambda _ids: {})
    monkeypatch.setattr("slurm_submit.slurm_queue_times", lambda _ids: {})
    monkeypatch.setattr("slurm_submit.scontrol_states", lambda _ids: states)
    monkeypatch.setattr("slurm_submit.time.sleep", lambda _seconds: None)

    def fake_run(command, **kwargs):
        assert command[0] == "sacct"
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr("slurm_submit.subprocess.run", fake_run)
    report = tmp_path / "report"
    assert not wait_all(make_pack(tmp_path / "runs", 1), tmp_path / "runs", report)
    row = json.loads((report / "manifest.json").read_text())[0]
    assert row["detail"].splitlines()[0] == (
        "Allocation FAILED; task result or exit code missing"
    )


def test_failed_pack_waits_for_delayed_optional_result(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    states = {"123": {"state": "FAILED", "elapsed": "1s", "exit_code": "1:0"}}
    monkeypatch.setattr("slurm_submit.queued_states", lambda _ids: {})
    monkeypatch.setattr("slurm_submit.slurm_states", lambda _ids: states)
    monkeypatch.setattr("slurm_submit.slurm_queue_times", lambda _ids: {})
    runs = tmp_path / "runs"
    required, optional = make_pack(runs, 2)
    optional = Submission(optional.task, "123", optional.log, 1, optional=True)
    for slot, ok in ((0, False), (1, True)):
        (runs / "123" / str(slot) / "result.json").write_text(json.dumps({"ok": ok}))
    (runs / "123" / "0" / "exit-code").write_text("1")

    def publish_optional_exit_code(_seconds):
        (runs / "123" / "1" / "exit-code").write_text("0")

    monkeypatch.setattr("slurm_submit.time.sleep", publish_optional_exit_code)
    report = tmp_path / "report"
    assert not wait_all([required, optional], runs, report)
    rows = json.loads((report / "manifest.json").read_text())
    assert [row["state"] for row in rows] == ["FAILED", "COMPLETED"]
    assert "::warning" not in capsys.readouterr().out


def test_pack_step_states_maps_named_steps_to_slots(monkeypatch):
    script = render_script(
        Task("test/ci/ut/example.yaml", "example", "ut", "gb200-1gpu", 1),
        Path("/shared/source.tar"),
        Path("/shared/runs"),
        Path("/shared/cache"),
        "ghcr.io/example/image@sha256:abc",
        source_sha=TEST_SHA,
        comparison=False,
        slot=2,
    )
    step_name = re.search(r"--job-name=([\w-]+)", script).group(1)

    def fake_run(command, **kwargs):
        assert command == [
            "sacct",
            "-n",
            "-P",
            "-j",
            "123,456",
            "--format=JobIDRaw,JobName,State,ExitCode",
        ]
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=(
                "123|ts-ut-1gpu-pack|FAILED|1:0\n"
                "123.batch|batch|FAILED|1:0\n"
                "123.0|bash|COMPLETED|0:0\n"
                f"123.1|{step_name}|CANCELLED by 1000|0:15\n"
                "999.0|tokenspeed-slot-0|FAILED|1:0\n"
            ),
            stderr="",
        )

    monkeypatch.setattr("slurm_submit.subprocess.run", fake_run)
    # Job 456 has no accounting record yet, so its steps are unknown, not absent.
    assert pack_step_states(["123", "456"]) == {
        "123": {2: {"state": "CANCELLED", "exit_code": "0:15"}},
    }


def test_print_progress_omits_running_node(capsys, tmp_path):
    submission = Submission(
        Task("test/ci/eval/example.yaml", "example", "eval", "gb200-1gpu", 1),
        "123",
        tmp_path / "job.log",
    )
    print_progress(
        [submission],
        {
            "123": {
                "state": "RUNNING",
                "elapsed": "00:01",
                "exit_code": "",
                "reason": "",
            }
        },
        tmp_path,
    )
    output = capsys.readouterr().out
    assert "123" in output
    assert "example" in output
    assert "node" not in output


def test_print_progress_handles_accounting_delay(capsys, tmp_path):
    submission = Submission(
        Task("test/ci/ut/example.yaml", "example", "ut", "gb300-1gpu", 1),
        "123",
        tmp_path / "job.log",
    )

    print_progress([submission], {"123": {}}, tmp_path)

    output = capsys.readouterr().out
    assert "UNKNOWN" in output
    assert "123" in output


@pytest.mark.parametrize("nodes", [1, 4])
def test_each_node_compiles_into_its_own_cache(tmp_path, nodes):
    """Nodes share the cache mount, so concurrent compiles must not share files."""
    script = render_script(
        Task("test/ci/eval/example.yaml", "example", "eval", "gb300-4gpu", 4, nodes),
        Path("/shared/source.tar"),
        Path("/shared/runs"),
        Path("/shared/cache"),
        "ghcr.io/example/image@sha256:abc",
        source_sha=TEST_SHA,
        comparison=False,
    )
    pattern = r"^(?:container|server)_command=\(\n(.*?)\n\)$"
    [command] = [shlex.split(s) for s in re.findall(pattern, script, re.M | re.S)]
    # Stand in for the pipeline at the container boundary: report the caches.
    (tmp_path / "python3").write_text(
        '#!/bin/bash\n[ "$1" = -c ] && exit 0\n'
        'printf "%s\\n" "$TRITON_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE"\n'
    )
    (tmp_path / "python3").chmod(0o755)
    env = {"PATH": f"{tmp_path}:{os.environ['PATH']}"}

    caches = []
    for node in ("gb300-r01-c001", "gb300-r01-c002"):
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            env={**env, "SLURMD_NODENAME": node},
            check=True,
        )
        triton, flashinfer = result.stdout.splitlines()
        # Both stay on the shared mount, so a node reuses its kernels later.
        assert Path(triton).is_relative_to("/home/runner/.cache")
        assert Path(flashinfer).is_relative_to("/home/runner/.cache")
        caches.append((triton, flashinfer))
    assert caches[0] == tuple(value.replace("c002", "c001") for value in caches[1])
    assert set(caches[0]).isdisjoint(caches[1])

    missing = subprocess.run(command, capture_output=True, text=True, env=env)
    assert missing.returncode != 0
    assert "SLURMD_NODENAME" in missing.stderr
