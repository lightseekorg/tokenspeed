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

"""Plan the CI tasks that one test workflow runs for its GitHub event."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import ci_path_filter
import npu.changes
import pr_test_scope
import ut_gpu_routing

PIPELINE = Path(__file__).resolve().with_name("pipeline.py")
STAGES = ("import-check", "unit-test", "model-test", "kernel-benchmark")
RUNNER_GROUPS = (*ci_path_filter.RUNNER_GROUPS, "npu")
# Slurm per-commit tasks come from the NVIDIA ARM task list, one cluster each.
SLURM_RUNNER_PREFIXES = {
    "nvidia-gb200-slurm": "slurm-gb200-",
    "nvidia-gb300-slurm": "slurm-gb300-",
}


class UnitTestRouting(NamedTuple):
    """How to split unit tests between B200 runners and packed GB200 jobs.

    Attributes:
        backend_1gpu: ``b200`` or ``gb200`` for 1-GPU unit tests.
        backend_2gpu: ``b200`` or ``gb200`` for 2-GPU unit tests.
        b200_runner_label: The B200 runner family, such as ``b200v2``.
        gb200_dispatchers: Idle GB200 Slurm dispatchers.
        gb300_dispatchers: Idle GB300 Slurm dispatchers a pack may borrow.
        b200_fallback: True when a pack may fall back to B200 runners.
    """

    backend_1gpu: str
    backend_2gpu: str
    b200_runner_label: str
    gb200_dispatchers: int
    gb300_dispatchers: int
    b200_fallback: bool


def gh_lines(*args: str) -> list[str]:
    output = subprocess.check_output(["gh", "api", *args], text=True)
    return [line for line in output.splitlines() if line]


def changed_paths(event_name: str, event: dict[str, Any], repository: str) -> list[str]:
    """List the paths an event changes, through ``gh api``.

    Args:
        event_name: The GitHub event name.
        event: The GitHub event payload.
        repository: The repository as ``owner/name``.

    Returns:
        For ``pull_request`` events, every changed path and the previous path
        of each renamed file. For ``push`` events the same, but the compare
        endpoint returns at most 300 files; ``ci_path_filter.should_run`` and
        ``pipeline.py scan`` treat 300 or more paths as a full run. An empty
        list for other events.
    """
    files = ".filename, (.previous_filename // empty)"
    if event_name == "pull_request":
        number = event["pull_request"]["number"]
        return gh_lines(
            f"/repos/{repository}/pulls/{number}/files",
            "--paginate",
            "-q",
            f".[] | {files}",
        )
    if event_name == "push":
        compare = f"{event['before']}...{event['after']}"
        return gh_lines(
            f"/repos/{repository}/compare/{compare}", "-q", f".files[] | {files}"
        )
    return []


def pull_request_scope(
    event: dict[str, Any], repository: str
) -> tuple[bool, list[str]]:
    """Read a reviewer's request to widen the pull request's tests.

    Fetches the pull request through ``gh api`` instead of reading the event,
    so a re-run sees a label or description added after the event.

    Args:
        event: The ``pull_request`` event payload.
        repository: The repository as ``owner/name``.

    Returns:
        A tuple ``(full_tests, extra_paths)``. ``full_tests`` is True when the
        pull request has the ``ci-full-tests`` label. ``extra_paths`` lists the
        paths of the description's ``CI-Extra-Changes:`` lines.
    """
    number = event["pull_request"]["number"]
    pull_request = json.loads(
        subprocess.check_output(
            ["gh", "api", f"/repos/{repository}/pulls/{number}"], text=True
        )
    )
    labels = {label["name"] for label in pull_request["labels"]}
    return pr_test_scope.FULL_TESTS_LABEL in labels, pr_test_scope.extra_changes(
        pull_request["body"] or ""
    )


def trigger(event_name: str, event: dict[str, Any]) -> str:
    if event_name == "workflow_dispatch":
        return (event.get("inputs") or {}).get("trigger") or "manual"
    if event_name == "push":
        return "post-submit"
    return "per-commit"


def scan(
    stage: str,
    runner_group: str,
    event_trigger: str,
    paths: Sequence[str],
    full_tests: bool,
    repo_root: Path,
    multi_node: str,
) -> dict[str, Any]:
    """Run ``pipeline.py scan`` for one stage in a subprocess.

    Args:
        stage: The workflow stage to scan, such as ``unit-test``.
        runner_group: The runner group whose tasks to keep.
        event_trigger: The task trigger, such as ``per-commit``.
        paths: The changed paths that narrow the matrix.
        full_tests: True when a reviewer asked for every test.
        repo_root: The checkout to scan; the subprocess runs there.
        multi_node: ``exclude`` or ``only`` multi-node Slurm tasks.

    Returns:
        The task matrix, a dict whose ``include`` list holds one entry per task.
    """
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as changed:
        changed.write("".join(f"{path}\n" for path in paths))
        changed.flush()
        command = [
            sys.executable,
            str(PIPELINE),
            "scan",
            "--root",
            "test/ci",
            "--repo-root",
            str(repo_root),
            "--changed-files",
            changed.name,
            "--trigger",
            event_trigger,
            "--runner-group",
            runner_group,
            "--workflow-stage",
            stage,
            "--multi-node",
            multi_node,
        ]
        if full_tests:
            command.append("--full-tests")
        return json.loads(subprocess.check_output(command, cwd=repo_root, text=True))


def plan(
    runner_group: str,
    stages: Sequence[str],
    event_name: str,
    event: dict[str, Any],
    paths: Sequence[str],
    full_tests: bool,
    repo_root: Path,
    unit_test_routing: UnitTestRouting | None,
    run_tests: dict[str, bool] | None,
    model_multi_node: str,
) -> dict[str, str]:
    """Plan the tasks of each stage for one runner group.

    A stage runs when the changed paths require the runner group (or the
    import check for ``import-check``), or for a ``workflow_dispatch`` run.
    ``full_tests`` also runs every stage except ``import-check``. No stage
    runs for a draft pull request.
    Prints a summary to stderr.

    The Slurm runner groups (``nvidia-gb200-slurm``, ``nvidia-gb300-slurm``)
    take their cluster's tasks from the ``nvidia-arm`` task list. They plan
    no task for a fork pull request.

    Args:
        runner_group: The runner group of the calling workflow.
        stages: The workflow stages to plan, such as ``unit-test``.
        event_name: The GitHub event name, such as ``pull_request``.
        event: The GitHub event payload.
        paths: The changed paths, including any ``CI-Extra-Changes:`` paths.
        full_tests: True when a reviewer asked for every test.
        repo_root: The checkout to classify and scan.
        unit_test_routing: When not None, moves unit tests that run on packed GB200
            jobs out of ``unit_test_matrix`` into ``gb200_unit_test_matrix``.
        run_tests: When set, maps each stage to whether it runs instead of
            the changed-path classification, for groups that select their
            tasks another way. A stage it does not list does not run. None
            classifies the changed paths.
        model_multi_node: ``exclude`` or ``only`` multi-node Slurm tasks for
            ``model-test``; the other stages always exclude them.

    Returns:
        The GITHUB_OUTPUT values, all strings: ``<stage>_matrix`` (JSON) and
        ``<stage>_has_tasks`` (``true`` or ``false``) for each stage, with
        ``_`` in place of ``-``, the same two keys for ``gb200_unit_test``
        when ``unit_test_routing`` is set, and
        ``install_tokenspeed_mla_from_source`` (``0`` or ``1``).

    Raises:
        ValueError: ``run_tests`` selected a stage that has no task, outside
            a draft pull request.
    """
    changed = set(paths)
    selected_elsewhere = run_tests is not None
    # A path that requires no task of this group must not keep the scan from
    # narrowing. The list may be truncated at 300 paths, so leave that one alone.
    group_paths = paths
    if (
        event_name == "pull_request"
        and not selected_elsewhere
        and not full_tests
        and len(changed) < 300
    ):
        group_paths = [
            path
            for path in paths
            if ci_path_filter.path_requires_group(path, runner_group, repo_root)
        ]
    if run_tests is None:
        tests = full_tests or ci_path_filter.should_run(
            changed, runner_group, event_name, repo_root
        )
        run_tests = {stage: tests for stage in stages}
        # The unit tests no longer see the paths left out of group_paths, so check
        # on their own whether those need an import check.
        run_tests["import-check"] = any(
            ci_path_filter.should_run_import_check(
                candidates, runner_group, event_name, repo_root
            )
            for candidates in (changed, changed - set(group_paths))
        )
    slurm_prefix = SLURM_RUNNER_PREFIXES.get(runner_group)
    draft = event_name == "pull_request" and event["pull_request"].get("draft", False)
    pull_request = event.get("pull_request") or {}
    head_repository = (pull_request.get("head") or {}).get("repo") or {}
    base_repository = (pull_request.get("base") or {}).get("repo") or {}
    fork = event_name == "pull_request" and head_repository.get(
        "full_name"
    ) != base_repository.get("full_name")
    if slurm_prefix and fork:
        print("Slurm runs no task for a fork pull request.", file=sys.stderr)
        run_tests = {}
    print(
        f"{runner_group}: run={run_tests} draft={draft} "
        f"full_tests={full_tests} changed_paths={len(changed)}",
        file=sys.stderr,
    )
    outputs = {
        "install_tokenspeed_mla_from_source": str(
            int(
                runner_group.startswith("nvidia")
                and ci_path_filter.touches_directory(changed, "tokenspeed-mla")
            )
        )
    }
    matrices = {}
    for stage in stages:
        enabled = run_tests.get(stage, False)
        matrix = {"include": []}
        if enabled and not draft:
            matrix = scan(
                stage,
                "nvidia-arm" if slurm_prefix else runner_group,
                trigger(event_name, event),
                # Import-check task files require no group; filtering drops them.
                paths if stage == "import-check" else group_paths,
                full_tests,
                repo_root,
                model_multi_node if stage == "model-test" else "exclude",
            )
        if selected_elsewhere and enabled and not draft and not matrix["include"]:
            raise ValueError(f"Selected stage has no task: {runner_group=}, {stage=}")
        if slurm_prefix:
            matrix["include"] = [
                entry
                for entry in matrix["include"]
                if entry["runner"].startswith(slurm_prefix)
            ]
        if stage == "unit-test" and unit_test_routing is not None:
            local, packed = ut_gpu_routing.route_unit_tests(
                matrix,
                unit_test_routing.backend_1gpu,
                unit_test_routing.backend_2gpu,
                unit_test_routing.b200_runner_label,
            )
            packed["include"] = ut_gpu_routing.route_pack_dispatchers(
                packed["include"],
                unit_test_routing.gb200_dispatchers,
                unit_test_routing.gb300_dispatchers,
                unit_test_routing.b200_fallback,
            )
            matrices["unit_test"] = local
            matrices["gb200_unit_test"] = packed
        else:
            matrices[stage.replace("-", "_")] = matrix

    # The MI350 model stage already waits for unit tests. Share only when both
    # sides survived path filtering and runner exclusions.
    if (
        runner_group == "amd-mi350"
        and (
            event_name != "pull_request"
            or (head_repository.get("full_name") and not fork)
        )
        and "unit_test" in matrices
        and "model_test" in matrices
    ):
        producers = [
            row
            for row in matrices["unit_test"]["include"]
            if row["name"] == "ut-runtime-1gpu-part-i"
            and row["runner"] == "amd-mi350-1gpu"
        ]
        consumers = [
            row
            for row in matrices["model_test"]["include"]
            if row["type"] == "eval" and row["runner"].startswith("amd-mi350-")
        ]
        if len(producers) == 1 and consumers:
            for row in producers + consumers:
                row["share_engine_wheel"] = True

    for key, matrix in matrices.items():
        outputs[f"{key}_matrix"] = json.dumps(matrix, separators=(",", ":"))
        outputs[f"{key}_has_tasks"] = str(bool(matrix["include"])).lower()
        print(f"  {key}: {len(matrix['include'])} tasks", file=sys.stderr)
    return outputs


def main() -> None:
    """Plan the tasks for the GitHub event of the current workflow run.

    Reads the event from ``GITHUB_EVENT_NAME``, ``GITHUB_EVENT_PATH`` and
    ``GITHUB_REPOSITORY``, and the checkout from ``GITHUB_WORKSPACE``. ``gh``
    needs ``GH_TOKEN``. Unit-test routing (``--ut-backend-1gpu`` or
    ``--ut-backend-2gpu``) also reads ``TOKENSPEED_B200_RUNNER_LABEL``.
    Appends the planned outputs to the ``GITHUB_OUTPUT`` file.

    ``--selector`` decides whether the stages run: ``path-filter`` classifies
    the changed paths with ``ci_path_filter.py``. ``npu`` runs ``unit-test``
    when the changed paths match ``test/ci/npu/manifest.json`` and
    ``model-test`` when they match the NPU model paths, both through
    ``npu/changes.py``, and scans every task, unnarrowed by the changed paths.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runner-group", choices=RUNNER_GROUPS, required=True)
    parser.add_argument("--stages", nargs="+", choices=STAGES, required=True)
    parser.add_argument("--ut-backend-1gpu", choices=("b200", "gb200"))
    parser.add_argument("--ut-backend-2gpu", choices=("b200", "gb200"))
    parser.add_argument("--gb200-dispatchers", type=int, default=0)
    parser.add_argument("--gb300-dispatchers", type=int, default=0)
    parser.add_argument("--b200-fallback", choices=("true", "false"), default="false")
    parser.add_argument(
        "--selector",
        choices=("path-filter", "npu"),
        required=True,
    )
    parser.add_argument(
        "--model-multi-node", choices=("exclude", "only"), required=True
    )
    args = parser.parse_args()
    unit_test_routing = None
    if args.ut_backend_1gpu or args.ut_backend_2gpu:
        unit_test_routing = UnitTestRouting(
            args.ut_backend_1gpu or "b200",
            args.ut_backend_2gpu or "b200",
            os.environ["TOKENSPEED_B200_RUNNER_LABEL"],
            args.gb200_dispatchers,
            args.gb300_dispatchers,
            args.b200_fallback == "true",
        )

    event_name = os.environ["GITHUB_EVENT_NAME"]
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    repository = os.environ["GITHUB_REPOSITORY"]
    repo_root = Path(os.environ.get("GITHUB_WORKSPACE", ".")).resolve()

    paths: list[str] = []
    full_tests = False
    run_tests = None
    if args.selector == "path-filter":
        paths = changed_paths(event_name, event, repository)
        if event_name == "pull_request":
            full_tests, extra = pull_request_scope(event, repository)
            paths += extra
    else:
        watch_paths = {
            "unit-test": npu.changes.load_manifest(
                repo_root / "test/ci/npu/manifest.json"
            ),
            "model-test": {
                "watch_paths": [
                    "python/**",
                    "tokenspeed-engine/**",
                    "tokenspeed-scheduler/**",
                    "tokenspeed-kernel/python/**",
                    "tokenspeed-kernel-npu/**",
                    "test/ci/eval/*-npu.yaml",
                    "test/ci_system/**",
                    ".github/workflows/ascend-npu-tests.yml",
                    ".github/actions/run-npu/**",
                ]
            },
        }
        unsupported = [stage for stage in args.stages if stage not in watch_paths]
        if unsupported:
            parser.error(
                f"--selector npu plans only unit-test and model-test, not "
                f"{' '.join(unsupported)}"
            )
        changed = npu.changes.changed_paths(repository, event_name, event)
        run_tests = {}
        for stage in args.stages:
            selection = npu.changes.select_suite(
                watch_paths[stage], event_name, changed
            )
            print(f"{stage}: {json.dumps(selection, indent=2)}", file=sys.stderr)
            run_tests[stage] = selection["should_run"]

    outputs = plan(
        args.runner_group,
        args.stages,
        event_name,
        event,
        paths,
        full_tests,
        repo_root,
        unit_test_routing,
        run_tests,
        args.model_multi_node,
    )
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        output.write("".join(f"{key}={value}\n" for key, value in outputs.items()))


if __name__ == "__main__":
    main()
