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
from typing import Any

import ci_path_filter
import pr_test_scope

PIPELINE = Path(__file__).resolve().with_name("pipeline.py")
STAGES = ("import-check", "unit-test", "model-test", "kernel-benchmark")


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
) -> dict[str, Any]:
    """Run ``pipeline.py scan`` for one stage in a subprocess.

    Args:
        stage: The workflow stage to scan, such as ``unit-test``.
        runner_group: The runner group whose tasks to keep.
        event_trigger: The task trigger, such as ``per-commit``.
        paths: The changed paths that narrow the matrix.
        full_tests: True when a reviewer asked for every test.
        repo_root: The checkout to scan; the subprocess runs there.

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
) -> dict[str, str]:
    """Plan the tasks of each stage for one runner group.

    A stage runs when the changed paths require the runner group (or the
    import check for ``import-check``), or for a ``workflow_dispatch`` run.
    ``full_tests`` also runs every stage except ``import-check``. No stage
    runs for a draft pull request.
    Prints a summary to stderr.

    Args:
        runner_group: The runner group of the calling workflow.
        stages: The workflow stages to plan, such as ``unit-test``.
        event_name: The GitHub event name, such as ``pull_request``.
        event: The GitHub event payload.
        paths: The changed paths, including any ``CI-Extra-Changes:`` paths.
        full_tests: True when a reviewer asked for every test.
        repo_root: The checkout to classify and scan.

    Returns:
        The GITHUB_OUTPUT values, all strings: ``<stage>_matrix`` (JSON) and
        ``<stage>_has_tasks`` (``true`` or ``false``) for each stage, with
        ``_`` in place of ``-``, and ``install_tokenspeed_mla_from_source``
        (``0`` or ``1``).
    """
    changed = set(paths)
    run_tests = full_tests or ci_path_filter.should_run(
        changed, runner_group, event_name, repo_root
    )
    run_import_check = ci_path_filter.should_run_import_check(
        changed, runner_group, event_name, repo_root
    )
    draft = event_name == "pull_request" and event["pull_request"].get("draft", False)
    print(
        f"{runner_group}: tests={run_tests} import_check={run_import_check} "
        f"draft={draft} full_tests={full_tests} changed_paths={len(changed)}",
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
    for stage in stages:
        enabled = run_import_check if stage == "import-check" else run_tests
        matrix = {"include": []}
        if enabled and not draft:
            matrix = scan(
                stage,
                runner_group,
                trigger(event_name, event),
                paths,
                full_tests,
                repo_root,
            )
        key = stage.replace("-", "_")
        outputs[f"{key}_matrix"] = json.dumps(matrix, separators=(",", ":"))
        outputs[f"{key}_has_tasks"] = str(bool(matrix["include"])).lower()
        print(f"  {stage}: {len(matrix['include'])} tasks", file=sys.stderr)
    return outputs


def main() -> None:
    """Plan the tasks for the GitHub event of the current workflow run.

    Reads the event from ``GITHUB_EVENT_NAME``, ``GITHUB_EVENT_PATH`` and
    ``GITHUB_REPOSITORY``, and the checkout from ``GITHUB_WORKSPACE``. ``gh``
    needs ``GH_TOKEN``. Appends the planned outputs to the ``GITHUB_OUTPUT``
    file.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--runner-group", choices=ci_path_filter.RUNNER_GROUPS, required=True
    )
    parser.add_argument("--stages", nargs="+", choices=STAGES, required=True)
    args = parser.parse_args()

    event_name = os.environ["GITHUB_EVENT_NAME"]
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    repository = os.environ["GITHUB_REPOSITORY"]
    repo_root = Path(os.environ.get("GITHUB_WORKSPACE", ".")).resolve()

    paths = changed_paths(event_name, event, repository)
    full_tests = False
    if event_name == "pull_request":
        full_tests, extra = pull_request_scope(event, repository)
        paths += extra

    outputs = plan(
        args.runner_group,
        args.stages,
        event_name,
        event,
        paths,
        full_tests,
        repo_root,
    )
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        output.write("".join(f"{key}={value}\n" for key, value in outputs.items()))


if __name__ == "__main__":
    main()
