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

import fnmatch
import json
import os
import shlex
import subprocess
import sys
from collections import Counter
from pathlib import Path

import ci_path_filter
import plan
import pytest
import yaml
from pipeline import build_matrix, merge_env, shell_run

REPO_ROOT = Path(__file__).resolve().parents[2]
K8S_RUNNER_PREFIXES = ("b200-", "amd-", "gb200-", "b300-")
SLURM_RUNNER_PREFIXES = (
    "b200-",
    "gb200-",
    "slurm-b200-",
    "slurm-gb200-",
    "slurm-gb300-",
)
PR_TEST_WORKFLOWS = (
    "amd-mi350-tests.yml",
    "amd-mi450-tests.yml",
    "nvidia-b200-tests.yml",
    "nvidia-arm-tests.yml",
)
MI450_STACK_KEYS = (
    "ROCM_NIGHTLY_INDEX",
    "ROCM_SDK_VERSION",
    "TORCH_DEVICE_PACKAGE",
    "TORCH_INDEX_URL",
    "TORCH_VERSION",
    "TORCHVISION_VERSION",
)


def workflow_dispatch_inputs(name: str) -> dict:
    path = REPO_ROOT / ".github" / "workflows" / name
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    triggers = workflow.get("on") or workflow.get(True)
    return triggers["workflow_dispatch"]["inputs"]


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def action_steps(name: str) -> list:
    return load_yaml(REPO_ROOT / ".github/actions" / name / "action.yml")["runs"][
        "steps"
    ]


def action_step_script(step: dict, values: dict) -> tuple[str, dict]:
    """Return a step's script and env with ``${{ <expression> }}`` filled in.

    Args:
        step: An action step with a ``run`` script and an optional ``env``.
        values: Maps expression names, such as ``inputs.name``, to their
            replacement strings. An ``env`` entry whose expression is not in
            ``values`` becomes an empty string.
    """
    script = step["run"]
    env = {}
    for key, expression in (step.get("env") or {}).items():
        env[key] = values.get(expression.removeprefix("${{ ").removesuffix(" }}"), "")
    for expression, value in values.items():
        script = script.replace(f"${{{{ {expression} }}}}", value)
    return script, env


def plan_arguments(name: str) -> dict:
    """Parse the plan.py command of a workflow's plan step.

    Args:
        name: The workflow file name under ``.github/workflows``, with its
            suffix, such as ``amd-mi350-tests.yml``.

    Returns:
        A dict keyed by option name without its leading dashes and with ``_``
        in place of ``-``. ``stages`` maps to a list of stages; every other
        option maps to its values joined into one string.
    """
    workflow = load_yaml(REPO_ROOT / ".github/workflows" / name)
    step = next(
        step for step in workflow["jobs"]["plan"]["steps"] if step.get("id") == "plan"
    )
    tokens = shlex.split(step["run"])
    assert tokens[:2] == ["python3", "test/ci_system/plan.py"]
    arguments = {}
    for token in tokens[2:]:
        if token.startswith("--"):
            key = token[2:].replace("-", "_")
            arguments[key] = []
        else:
            arguments[key].append(token)
    return {
        key: values if key == "stages" else " ".join(values)
        for key, values in arguments.items()
    }


@pytest.mark.parametrize(
    "name",
    (
        "amd-kernel-benchmark.yml",
        "amd-mi350-tests.yml",
        "amd-mi450-tests.yml",
        "nvidia-b200-tests.yml",
        "nvidia-gb200-tests.yml",
        "nvidia-gb300-tests.yml",
        "ascend-npu-tests.yml",
        "nvidia-arm-tests.yml",
    ),
)
def test_test_workflows_cancel_only_pull_request_runs(name: str):
    workflow = load_yaml(REPO_ROOT / ".github" / "workflows" / name)

    assert (
        workflow["concurrency"]["cancel-in-progress"]
        == "${{ github.event_name == 'pull_request' }}"
    )


@pytest.mark.parametrize("name", PR_TEST_WORKFLOWS)
def test_pr_workflow_can_classify_pull_request_files(name: str):
    workflow = load_yaml(REPO_ROOT / ".github" / "workflows" / name)

    assert workflow["permissions"] == {
        "contents": "read",
        "pull-requests": "read",
    }


@pytest.mark.parametrize("group", ["amd-mi350", "amd-mi450"])
@pytest.mark.parametrize(
    ("paths", "full_groups", "import_groups"),
    [
        (
            {
                "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/mha/prefill.py"
            },
            {"amd-mi450"},
            {"amd-mi350"},
        ),
        (
            {"tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/mhc.py"},
            {"amd-mi350"},
            {"amd-mi450"},
        ),
        (
            {"tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/_triton.py"},
            {"amd-mi350", "amd-mi450"},
            set(),
        ),
        (
            {
                "tokenspeed-kernel/test/amd/gfx1250/ops/attention/test_gluon_mha_prefill_gfx1250.py"
            },
            {"amd-mi450"},
            set(),
        ),
        (
            {"test/ci/ut/import-tokenspeed-kernel-mi350.yaml"},
            set(),
            {"amd-mi350"},
        ),
        (
            {"test/ci_system/mi450_sim_env.sh"},
            {"amd-mi450"},
            {"amd-mi450"},
        ),
    ],
)
def test_amd_workflow_builds_architecture_matrices(
    monkeypatch, group, paths, full_groups, import_groups
):
    arguments = plan_arguments(f"{group}-tests.yml")
    assert arguments["runner_group"] == group
    stages = arguments["stages"]
    assert stages == ["import-check", "unit-test", "model-test"]
    monkeypatch.setenv("TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS", "")
    values = plan.plan(
        group,
        stages,
        "pull_request",
        {"pull_request": {"number": 1, "draft": False}},
        sorted(paths),
        False,
        REPO_ROOT,
        None,
        None,
        "exclude",
    )
    full = group in full_groups
    imports = group in import_groups
    matrices = {
        stage: json.loads(values[f"{stage.replace('-', '_')}_matrix"])["include"]
        for stage in stages
    }
    assert bool(matrices["unit-test"]) == full
    if not full:
        assert matrices["model-test"] == []
    assert bool(matrices["import-check"]) == imports
    assert all(
        entry["workflow_stage"] == "unit-test" for entry in matrices["unit-test"]
    )
    assert all(
        entry["workflow_stage"] == "model-test" for entry in matrices["model-test"]
    )
    if imports:
        suffix = "mi350" if group == "amd-mi350" else "mi450-sim"
        assert [entry["config"] for entry in matrices["import-check"]] == [
            f"test/ci/ut/import-tokenspeed-kernel-{suffix}.yaml"
        ]


def plan_pull_request(group: str, stages: list[str], paths: list[str]) -> dict:
    """Return the task configs planned for each stage of a pull request."""
    values = plan.plan(
        group,
        stages,
        "pull_request",
        {"pull_request": {"number": 1, "draft": False}},
        paths,
        False,
        REPO_ROOT,
        None,
        None,
        "exclude",
    )
    return {
        stage: {
            entry["config"]
            for entry in json.loads(values[f"{stage.replace('-', '_')}_matrix"])[
                "include"
            ]
        }
        for stage in stages
    }


def test_another_vendors_paths_do_not_widen_a_groups_tasks(monkeypatch):
    monkeypatch.setenv("TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS", "")
    group = "nvidia-gb200-slurm"
    stages = ["unit-test", "model-test"]
    shared = plan_pull_request(group, stages, ["python/tokenspeed/runtime/new.py"])
    task = min(shared["model-test"])
    amd = "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/mhc.py"
    assert len(shared["model-test"]) > 1

    planned = plan_pull_request(group, stages, [task, amd])

    assert planned == {"unit-test": set(), "model-test": {task}}
    # 300 paths may be a truncated list, so nothing narrows.
    truncated = [task] + [f"tokenspeed-kernel-amd/{i}.py" for i in range(299)]
    assert plan_pull_request(group, stages, truncated) == shared


@pytest.mark.parametrize(
    ("group", "other_arch", "suffix"),
    [("amd-mi350", "gfx1250", "mi350"), ("amd-mi450", "gfx950", "mi450-sim")],
)
def test_other_architecture_keeps_its_import_check_next_to_shared_changes(
    monkeypatch, group, other_arch, suffix
):
    monkeypatch.setenv("TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS", "")
    ops = "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops"
    shared = "python/tokenspeed/runtime/new.py"
    stages = ["import-check", "unit-test"]

    planned = plan_pull_request(group, stages, [f"{ops}/{other_arch}/mhc.py", shared])

    # The unit tests are narrowed as if only the shared file had changed.
    alone = plan_pull_request(group, stages, [shared])
    assert alone["import-check"] == set()
    assert planned == {
        "import-check": {f"test/ci/ut/import-tokenspeed-kernel-{suffix}.yaml"},
        "unit-test": alone["unit-test"],
    }


def test_changed_import_check_runs_next_to_another_changed_task(monkeypatch):
    monkeypatch.setenv("TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS", "")
    import_check = "test/ci/ut/import-tokenspeed-kernel-mi350.yaml"
    other = "test/ci/perf/kernel-benchmark-amd-gfx950.yaml"

    planned = plan_pull_request("amd-mi350", ["import-check"], [import_check, other])

    assert planned["import-check"] == {import_check}


def run_slurm_dispatch_script(
    tmp_path: Path, **overrides: str
) -> subprocess.CompletedProcess[str]:
    workflow = load_yaml(REPO_ROOT / ".github/workflows/slurm-dispatch.yml")
    step = next(
        step
        for step in workflow["jobs"]["dispatch"]["steps"]
        if step.get("name") == "Submit and wait for Slurm tasks"
    )
    original_script = step["run"]
    script = original_script.replace(
        'exec test/ci/run_slurm.sh "${args[@]}"',
        """printf 'arg=%s\\n' "${args[@]}"
printf 'artifact=%s\\n' "${TS_CI_ARTIFACT_ROOT-}"
printf 'cache=%s\\n' "${TS_CI_CACHE_DIR-}"
printf 'image=%s\\n' "${TS_CI_CONTAINER_IMAGE-}"
""",
    )
    script = script.replace(
        "repo = Path.cwd()",
        'repo = Path(__import__("os").environ.get("TOKENSPEED_TEST_REPO_ROOT", Path.cwd()))',
    )
    assert script != original_script
    env = {
        **os.environ,
        "PR": "",
        "CONTAINER_IMAGE": "",
        "CLUSTER": "gb200",
        "YAML_SELECTION": "off",
        "RUNNERS": workflow_dispatch_inputs("slurm-dispatch.yml")["runners"]["default"],
        "TASK_TYPES": "eval,perf",
        "MATCH": "",
        "INCLUDE_MMLU": "false",
        "TRIGGER": "all",
        "RUNNER_TEMP": str(tmp_path),
        "USER": "test-coordinator",
        **overrides,
    }
    env.pop("TS_CI_ARTIFACT_ROOT", None)
    env.pop("TS_CI_CACHE_DIR", None)
    env.pop("TS_CI_CONTAINER_IMAGE", None)
    return subprocess.run(
        ["bash", "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def run_k8s_resolve_source_script(
    tmp_path: Path,
    *,
    pr: str = "",
    commit: str = "",
    pr_files: str = "README.md",
) -> tuple[subprocess.CompletedProcess[str], str, str, str]:
    workflow = load_yaml(REPO_ROOT / ".github/workflows/k8s-dispatch.yml")
    step = next(
        step
        for step in workflow["jobs"]["scan"]["steps"]
        if step.get("name") == "Resolve source"
    )
    script = step["run"].replace("${{ github.repository }}", "lightseekorg/tokenspeed")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "gh-calls"
    output = tmp_path / "github-output"
    summary = tmp_path / "step-summary"
    gh = bin_dir / "gh"
    gh.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
printf '%s\\n' "$*" >> "$GH_CALLS"
endpoint=${2:-}
case "$endpoint" in
  repos/lightseekorg/tokenspeed/commits/main)
    printf '%s\\n' "$GH_MAIN_SHA"
    ;;
  repos/lightseekorg/tokenspeed/commits/*)
    printf '{"sha":"%s","html_url":"https://github.com/lightseekorg/tokenspeed/commit/%s"}\\n' \
      "$GH_COMMIT_SHA" "$GH_COMMIT_SHA"
    ;;
  repos/lightseekorg/tokenspeed/pulls/*/files)
    printf '%s\\n' "$GH_PR_FILES"
    ;;
  repos/lightseekorg/tokenspeed/pulls/*)
    printf '{"base":{"sha":"%s"},"head":{"sha":"%s"},"html_url":"https://github.com/lightseekorg/tokenspeed/pull/123"}\\n' \
      "$GH_PR_BASE_SHA" "$GH_PR_SHA"
    ;;
  *)
    echo "Unexpected gh call: $*" >&2
    exit 1
    ;;
esac
""",
        encoding="utf-8",
    )
    gh.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "GH_TOKEN": "test-token",
        "GH_CALLS": str(calls),
        "GH_MAIN_SHA": "1" * 40,
        "GH_COMMIT_SHA": commit.strip().lower(),
        "GH_PR_BASE_SHA": "3" * 40,
        "GH_PR_SHA": "2" * 40,
        "GH_PR_FILES": pr_files,
        "GITHUB_OUTPUT": str(output),
        "GITHUB_STEP_SUMMARY": str(summary),
        "PR": pr,
        "COMMIT": commit,
    }
    result = subprocess.run(
        ["bash", "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return (
        result,
        output.read_text(encoding="utf-8") if output.exists() else "",
        summary.read_text(encoding="utf-8") if summary.exists() else "",
        calls.read_text(encoding="utf-8") if calls.exists() else "",
    )


def run_deepswe_resolve_script(tmp_path: Path, *, pr: str, pr_files: str) -> str:
    workflow = load_yaml(REPO_ROOT / ".github/workflows/nvidia-b300-deepswe.yml")
    step = next(
        step
        for step in workflow["jobs"]["source"]["steps"]
        if step.get("name") == "Resolve trusted source"
    )
    script = step["run"].replace("${{ github.repository }}", "lightseekorg/tokenspeed")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
case "${2:-}" in
  repos/lightseekorg/tokenspeed/commits/main)
    printf '%s\\n' "$GH_MAIN_SHA"
    ;;
  repos/lightseekorg/tokenspeed/pulls/*/files)
    printf '%s\\n' "$GH_PR_FILES"
    ;;
  repos/lightseekorg/tokenspeed/pulls/*)
    printf '{"head":{"sha":"%s","repo":{"full_name":"%s"}},"html_url":"%s"}\\n' \
      "$GH_PR_SHA" lightseekorg/tokenspeed "https://example.invalid/pull/7"
    ;;
  *)
    echo "Unexpected gh call: $*" >&2
    exit 1
    ;;
esac
""",
        encoding="utf-8",
    )
    gh.chmod(0o755)
    output = tmp_path / "github-output"
    result = subprocess.run(
        ["bash", "-c", script],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "GH_TOKEN": "test-token",
            "GH_MAIN_SHA": "1" * 40,
            "GH_PR_SHA": "2" * 40,
            "GH_PR_FILES": pr_files,
            "GITHUB_OUTPUT": str(output),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "step-summary"),
            "PR": pr,
            "TASK_COUNT": "1",
            "SAMPLE_SEED": "1",
            "CONCURRENCY": "1",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return output.read_text(encoding="utf-8")


def eligible_config_paths(runner_prefixes: tuple[str, ...]) -> set[str]:
    paths = set()
    for path in (REPO_ROOT / "test" / "ci").rglob("*.yaml"):
        task = yaml.safe_load(path.read_text(encoding="utf-8"))
        labels = task["runner"]["labels"]
        if any(label.startswith(runner_prefixes) for label in labels):
            paths.add(path.relative_to(REPO_ROOT).as_posix())
    return paths


def eligible_slurm_config_paths() -> set[str]:
    paths = eligible_config_paths(SLURM_RUNNER_PREFIXES)
    for path in (REPO_ROOT / "test" / "ci").rglob("*.yaml"):
        task = yaml.safe_load(path.read_text(encoding="utf-8"))
        labels = task["runner"]["labels"]
        if task["type"] != "perf" and any(
            label.startswith("b300-") for label in labels
        ):
            paths.add(path.relative_to(REPO_ROOT).as_posix())
    return paths


def configured_yaml_choices(workflow_name: str) -> set[str]:
    choices = workflow_dispatch_inputs(workflow_name)["yaml"]["options"]
    return {choice for choice in choices if choice.startswith("test/ci/")}


def test_k8s_dispatch_lists_every_supported_ci_yaml():
    choices = configured_yaml_choices("k8s-dispatch.yml")
    assert eligible_config_paths(K8S_RUNNER_PREFIXES) <= choices
    assert all((REPO_ROOT / choice).is_file() for choice in choices)


def test_k8s_dispatch_applies_repository_excluded_runners(tmp_path):
    workflow = load_yaml(REPO_ROOT / ".github/workflows/k8s-dispatch.yml")
    step = next(
        step
        for step in workflow["jobs"]["scan"]["steps"]
        if step.get("name") == "Build task matrix"
    )
    replacements = {
        "${{ inputs.yaml }}": "all",
        "${{ inputs.runner }}": "",
        "${{ inputs.runner_pool }}": "all",
        "${{ inputs.task_types }}": "eval,perf,ut",
        "${{ inputs.match }}": "",
        "${{ inputs.include_mmlu }}": "false",
        "${{ inputs.trigger }}": "all",
        "${{ vars.TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS }}": "b300,gb200",
    }
    output = tmp_path / "github-output"
    env = {**os.environ, "GITHUB_OUTPUT": str(output)}
    for name, value in step["env"].items():
        for expression, replacement in replacements.items():
            value = value.replace(expression, replacement)
        env[name] = value

    result = subprocess.run(
        ["bash", "-c", step["run"]],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    matrix_line = next(
        line
        for line in output.read_text(encoding="utf-8").splitlines()
        if line.startswith("matrix=")
    )
    matrix = json.loads(matrix_line.removeprefix("matrix="))
    runners = {task["runner"] for task in matrix["include"]}
    assert "b200v2-1gpu" in runners
    assert all(
        not runner.startswith(("h100-", "gb200-", "gb300-", "b300-"))
        for runner in runners
    )


def test_kernel_ut_tasks_cover_every_test_once_per_runner():
    # Include the remainder partitions and post-submit so future files cannot
    # silently fall out of coverage or run twice on the same runner.
    root = REPO_ROOT / "tokenspeed-kernel/test"
    files = {
        path
        for path in root.rglob("*.py")
        if path.name.startswith("test_") or path.name.endswith("_test.py")
    }
    assert files
    tasks = [
        load_yaml(REPO_ROOT / f"test/ci/ut/ut-tokenspeed-kernel{suffix}.yaml")
        for suffix in (
            "-part-i",
            "-part-ii",
            "-part-iii",
            "-part-iv",
            "-part-v",
            "-post-submit",
            "",
            "-part-amd-monokernel",
            "-part-amd-ops",
        )
    ]
    labels = {label for task in tasks for label in task["runner"]["labels"]}
    # Pin the runner set so dropping a runner from every task fails here.
    assert labels == {
        "h100-1gpu",
        "b200-1gpu",
        "gb200-1gpu",
        "b300-1gpu",
        "amd-mi350-1gpu",
    }
    for label in labels:
        executions = Counter()
        for task in tasks:
            if label not in task["runner"]["labels"]:
                continue
            for command in task["ut"]["commands"]:
                tokens = shlex.split(command)
                arguments = tokens[tokens.index("pytest") + 1 :]
                targets = [
                    path
                    for arg in arguments
                    if not arg.startswith("-")
                    for path in REPO_ROOT.glob(arg.rstrip("/"))
                ]
                ignores = [
                    REPO_ROOT / arg.removeprefix("--ignore=")
                    for arg in arguments
                    if arg.startswith("--ignore=")
                ]
                patterns = [
                    arg.removeprefix("--ignore-glob=")
                    for arg in arguments
                    if arg.startswith("--ignore-glob=")
                ]
                executions.update(
                    path
                    for path in files
                    if any(path.is_relative_to(target) for target in targets)
                    and not any(path.is_relative_to(ignore) for ignore in ignores)
                    and not any(
                        fnmatch.fnmatch(str(path), pattern) for pattern in patterns
                    )
                )

        assert executions == Counter({path: 1 for path in files}), label


def test_runtime_1gpu_tasks_run_every_partition_once_per_runner():
    # Every runner splits the runtime-1gpu suite across part-i and part-ii.
    partitions = {}
    for suffix in ("-part-i", "-part-ii"):
        task = load_yaml(REPO_ROOT / f"test/ci/ut/ut-runtime-1gpu{suffix}.yaml")
        for command in task["ut"]["commands"]:
            tokens = shlex.split(command)
            if "run_ci_suite.py" not in command:
                continue
            partition = (0, 1)
            if "--auto-partition-size" in tokens:
                partition = (
                    int(tokens[tokens.index("--auto-partition-id") + 1]),
                    int(tokens[tokens.index("--auto-partition-size") + 1]),
                )
            for label in task["runner"]["labels"]:
                partitions.setdefault(label, []).append(partition)

    # Pin the runner set so dropping a runner from every task fails here.
    assert partitions.keys() == {
        "h100-1gpu",
        "b200-1gpu",
        "gb200-1gpu",
        "amd-mi350-1gpu",
    }
    for label, parts in partitions.items():
        size = parts[0][1]
        assert sorted(parts) == [(i, size) for i in range(size)], label


def test_plan_rejects_stages_the_npu_selector_cannot_select(
    tmp_path, monkeypatch, capsys
):
    event = tmp_path / "event.json"
    event.write_text("{}")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setenv("GITHUB_REPOSITORY", "lightseekorg/tokenspeed")
    monkeypatch.setenv("GITHUB_WORKSPACE", str(REPO_ROOT))
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "plan.py",
            "--runner-group",
            "npu",
            "--stages",
            "unit-test",
            "import-check",
            "--selector",
            "npu",
            "--model-multi-node",
            "exclude",
        ],
    )
    with pytest.raises(SystemExit):
        plan.main()
    assert "not import-check" in capsys.readouterr().err
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize(
    ("event_name", "event", "raises"),
    [
        ("workflow_dispatch", {"inputs": {"trigger": "manual"}}, True),
        ("pull_request", {"pull_request": {"number": 1, "draft": True}}, False),
    ],
)
def test_plan_fails_when_an_external_selection_finds_no_task(event_name, event, raises):
    arguments = (
        "npu",
        ["kernel-benchmark"],
        event_name,
        event,
        [],
        False,
        REPO_ROOT,
        None,
        {"kernel-benchmark": True},
        "exclude",
    )
    if raises:
        with pytest.raises(ValueError, match="has no task"):
            plan.plan(*arguments)
    else:
        assert plan.plan(*arguments)["kernel_benchmark_has_tasks"] == "false"


def test_amd_kernel_benchmarks_run_in_their_own_workflow():
    # AMD Tests keeps unit and model tests; the benchmark lives in a separate
    # workflow so it starts alongside unit tests and completes on its own.
    tests = load_yaml(REPO_ROOT / ".github/workflows/amd-mi350-tests.yml")["jobs"]
    assert "kernel-benchmark" not in tests
    assert "kernel-benchmark" not in tests["finish"]["needs"]
    assert "kernel-benchmark" not in plan_arguments("amd-mi350-tests.yml")["stages"]

    workflow = load_yaml(REPO_ROOT / ".github/workflows/amd-kernel-benchmark.yml")
    assert workflow["name"] == "AMD Kernel Benchmark"
    triggers = workflow.get("on") or workflow.get(True)
    assert "labeled" not in triggers["pull_request"]["types"]
    # Main Tests calls it for pushes to main.
    assert "push" not in triggers
    assert "workflow_call" in triggers
    jobs = workflow["jobs"]
    assert plan_arguments("amd-kernel-benchmark.yml") == {
        "runner_group": "amd-mi350",
        "stages": ["kernel-benchmark"],
        "selector": "path-filter",
        "model_multi_node": "exclude",
    }
    benchmark = jobs["kernel-benchmark"]
    assert benchmark["needs"] == "plan"
    run = benchmark["steps"][-1]
    assert run["uses"] == "./.github/actions/run-arc"
    assert "github.event.pull_request.base.sha" in run["with"]["comparison-base-ref"]
    assert (
        "github.event.pull_request.head.sha" in run["with"]["comparison-candidate-ref"]
    )
    assert "always()" in jobs["finish"]["if"]


TEST_WORKFLOWS = [
    "amd-mi350-tests.yml",
    "amd-mi450-tests.yml",
    "amd-kernel-benchmark.yml",
    "nvidia-b200-tests.yml",
    "nvidia-gb200-tests.yml",
    "nvidia-gb300-tests.yml",
    "nvidia-kernel-benchmark.yml",
    "ascend-npu-tests.yml",
]


@pytest.mark.parametrize("name", TEST_WORKFLOWS)
@pytest.mark.parametrize(
    ("plan_result", "stage_result", "passes"),
    [
        ("success", "true:success", True),
        ("success", "false:skipped", True),
        ("skipped", ":skipped", True),
        ("success", "true:skipped", False),
        ("success", "true:failure", False),
        ("success", "false:cancelled", False),
        ("failure", ":skipped", False),
        ("cancelled", ":skipped", False),
    ],
)
def test_finish_checks_every_planned_stage(
    tmp_path, name, plan_result, stage_result, passes
):
    workflow = load_yaml(REPO_ROOT / ".github/workflows" / name)
    # The default-branch ruleset requires a check named `finish`; a renamed
    # gate job would stop blocking merges.
    finish = workflow["jobs"]["finish"]
    assert "name" not in finish
    stages = [job for job in workflow["jobs"] if job not in ("plan", "finish")]
    assert finish["needs"] == ["plan", *stages]
    (step,) = finish["steps"]
    env = {key: stage_result for key in step["env"] if key != "PLAN"}
    assert len(env) == len(stages)
    completed = subprocess.run(
        ["bash", "-c", step["run"]],
        cwd=tmp_path,
        env={**os.environ, **env, "PLAN": plan_result},
        capture_output=True,
        text=True,
    )
    assert (completed.returncode == 0) == passes, completed.stdout


@pytest.mark.parametrize("name", TEST_WORKFLOWS)
def test_plan_outputs_match_the_stage_jobs(monkeypatch, name):
    jobs = load_yaml(REPO_ROOT / ".github/workflows" / name)["jobs"]
    arguments = plan_arguments(name)
    stages = arguments["stages"]
    routing = None
    if "ut_backend_1gpu" in arguments:
        routing = plan.UnitTestRouting("gb200", "gb200", "b200v2", 1, 0, False)
    monkeypatch.setenv("TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS", "")
    values = plan.plan(
        arguments["runner_group"],
        stages,
        "workflow_dispatch",
        {"inputs": {"trigger": "manual"}},
        [],
        False,
        REPO_ROOT,
        routing,
        (
            None
            if arguments["selector"] == "path-filter"
            else {stage: True for stage in stages}
        ),
        arguments["model_multi_node"],
    )
    assert set(jobs["plan"]["outputs"]) == set(values)
    for key in values:
        assert jobs["plan"]["outputs"][key] == f"${{{{ steps.plan.outputs.{key} }}}}"
    finish = jobs["finish"]["steps"][0]["env"]
    keys = [key[: -len("_has_tasks")] for key in values if key.endswith("_has_tasks")]
    assert len(keys) == len(jobs) - 2
    for key in keys:
        job_name = (
            "packed-unit-test" if key == "gb200_unit_test" else key.replace("_", "-")
        )
        job = jobs[job_name]
        assert f"needs.plan.outputs.{key}_has_tasks == 'true'" in job["if"]
        assert f"needs.plan.outputs.{key}_matrix" in json.dumps(job)
        assert finish[job_name.upper().replace("-", "_")] == (
            f"${{{{ needs.plan.outputs.{key}_has_tasks }}}}:"
            f"${{{{ needs.{job_name}.result }}}}"
        )


@pytest.mark.parametrize(
    "head,excluded,models,share",
    [
        ("org/repo", "", True, True),
        (None, "", True, True),
        ("fork/repo", "", True, False),
        ("org/repo", "amd-mi350-1gpu", True, False),
        ("org/repo", "", False, False),
    ],
)
def test_mi350_wheel_sharing(monkeypatch, head, excluded, models, share):
    monkeypatch.setenv("TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS", excluded)
    event = {
        "pull_request": {
            "base": {"repo": {"full_name": "org/repo"}},
            "head": {"repo": {"full_name": head}},
        }
    }
    values = plan.plan(
        "amd-mi350",
        ["unit-test", "model-test"],
        "pull_request" if head else "push",
        event if head else {},
        [],
        True,
        REPO_ROOT,
        None,
        {"unit-test": True, "model-test": models},
        "exclude",
    )
    units = json.loads(values["unit_test_matrix"])["include"]
    tasks = json.loads(values["model_test_matrix"])["include"]
    producers = [row["name"] for row in units if row.get("share_engine_wheel")]
    consumers = [row for row in tasks if row.get("share_engine_wheel")]
    if share:
        assert producers == ["ut-runtime-1gpu-part-i"]
        assert consumers
        assert consumers == [
            row
            for row in tasks
            if row["type"] == "eval" and row["runner"].startswith("amd-mi350-")
        ]
    else:
        assert not producers
        assert not consumers


def test_kernel_benchmark_task_uses_shared_ci_contract():
    task = load_yaml(REPO_ROOT / "test/ci/perf/kernel-benchmark-amd-gfx950.yaml")

    assert task["type"] == "perf"
    assert task["workflow_stage"] == "kernel-benchmark"
    assert task["triggers"] == ["per-commit", "manual"]
    assert task["runner"]["labels"] == ["amd-mi355-1gpu"]
    assert task["env"]["TOKENSPEED_KERNEL_BENCHMARK_PROFILER"] == "none"
    assert ".ci-artifacts/published" in task["perf"]["command"]
    for variable in ("BASE_REF", "CANDIDATE_REF", "PR_NUMBER", "MERGE_SHA"):
        assert variable in task["perf"]["command"]


NVIDIA_KERNEL_BENCHMARK = "test/ci/perf/kernel-benchmark-nvidia-sm100.yaml"
NVIDIA_KERNEL_SUITE = "tokenspeed-kernel/benchmarks/nvidia/sm100.json"


def test_nvidia_kernel_benchmark_command_drives_the_coordinator(tmp_path):
    task = load_yaml(REPO_ROOT / NVIDIA_KERNEL_BENCHMARK)
    assert task["env"]["FLASHINFER_CUDA_ARCH_LIST"] == "10.0a"
    coordinator = REPO_ROOT / "test/ci_system/kernel_benchmark_ci.py"
    # Stand in for the coordinator: record its arguments, publish a summary
    # and fail the way a regression does.
    stub = tmp_path / coordinator.relative_to(REPO_ROOT)
    stub.parent.mkdir(parents=True)
    stub.write_text(
        "import json, pathlib, sys\n"
        "output = pathlib.Path(sys.argv[sys.argv.index('--output-dir') + 1])\n"
        "(output / 'arguments.json').write_text(json.dumps(sys.argv[1:]))\n"
        "(output / 'summary.md').write_text('report\\n')\n"
        "raise SystemExit(1)\n"
    )
    summary = tmp_path / "step-summary"
    env = {
        **os.environ,
        "BASE_REF": "1" * 40,
        "CANDIDATE_REF": "2" * 40,
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_REPOSITORY": "lightseekorg/tokenspeed",
        "GITHUB_RUN_ID": "7",
        "GITHUB_RUN_ATTEMPT": "2",
        "PR_NUMBER": "5532",
        "MERGE_SHA": "3" * 40,
        "GITHUB_STEP_SUMMARY": str(summary),
    }

    result = shell_run(
        task["perf"]["command"], env=env, cwd=tmp_path, dry_run=False, check=False
    )

    # run-arc uploads this directory with the task result.
    published = tmp_path / ".ci-artifacts/published"
    arguments = json.loads((published / "arguments.json").read_text())
    options = dict(zip(arguments[::2], arguments[1::2]))
    assert result["returncode"] == 1
    assert summary.read_text() == "report\n"
    assert options["--suite"] == NVIDIA_KERNEL_SUITE
    assert options["--base-ref"] == "1" * 40
    assert options["--candidate-ref"] == "2" * 40
    assert options["--pull-request-number"] == "5532"
    assert options["--merge-sha"] == "3" * 40
    assert Path(options["--output-dir"]).resolve() == published.resolve()
    # The coordinator itself accepts these arguments: it fails on the missing
    # revisions, not on its command line, and reports the run it was given.
    subprocess.run([sys.executable, str(coordinator), *arguments], cwd=tmp_path)
    report = json.loads((published / "comparison.json").read_text())
    assert report["repository"] == "lightseekorg/tokenspeed"
    assert (report["github_run_id"], report["github_run_attempt"]) == (7, 2)
    assert report["pull_request_number"] == 5532
    assert report["merge_sha"] == "3" * 40


@pytest.mark.parametrize("event_name", ["pull_request", "push"])
@pytest.mark.parametrize("group", ci_path_filter.RUNNER_GROUPS)
def test_nvidia_kernel_benchmark_changes_start_no_automatic_task(
    monkeypatch, group, event_name
):
    # The sm100 limits are uncalibrated, so neither the NVIDIA task nor, for an
    # NVIDIA-only change, the AMD benchmark may gate a pull request or a push.
    monkeypatch.setenv("TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS", "")

    values = plan.plan(
        group,
        ["kernel-benchmark"],
        event_name,
        {"pull_request": {"number": 1, "draft": False}},
        [NVIDIA_KERNEL_SUITE, NVIDIA_KERNEL_BENCHMARK],
        False,
        REPO_ROOT,
        None,
        None,
        "exclude",
    )

    assert values["kernel_benchmark_has_tasks"] == "false"


def test_nvidia_kernel_benchmark_workflow_is_manual_and_runs_on_b200(monkeypatch):
    workflow = load_yaml(REPO_ROOT / ".github/workflows/nvidia-kernel-benchmark.yml")
    triggers = workflow.get("on") or workflow.get(True)
    assert list(triggers) == ["workflow_dispatch"]
    arguments = plan_arguments("nvidia-kernel-benchmark.yml")
    assert arguments == {
        "runner_group": "nvidia-x86",
        "stages": ["kernel-benchmark"],
        "selector": "path-filter",
        "model_multi_node": "exclude",
    }
    monkeypatch.setenv("TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS", "h100,b300")
    monkeypatch.setenv("TOKENSPEED_B200_RUNNER_LABEL", "b200v2")

    values = plan.plan(
        arguments["runner_group"],
        arguments["stages"],
        "workflow_dispatch",
        {},
        [],
        False,
        REPO_ROOT,
        None,
        None,
        arguments["model_multi_node"],
    )

    assert [
        (entry["config"], entry["runner"])
        for entry in json.loads(values["kernel_benchmark_matrix"])["include"]
    ] == [(NVIDIA_KERNEL_BENCHMARK, "b200v2-1gpu")]
    # A manual run measures the dispatched commit on both sides.
    run = workflow["jobs"]["kernel-benchmark"]["steps"][-1]["with"]
    assert run["comparison-base-ref"] == run["comparison-candidate-ref"]
    assert run["comparison-candidate-ref"] == "${{ github.sha }}"


@pytest.mark.parametrize(
    ("runner_pool", "runners"),
    [
        ("b200v2", ["b200v2-1gpu"]),
        ("gb200", ["gb200-1gpu"]),
        ("all", ["b200v2-1gpu", "gb200-1gpu"]),
        ("amd", []),
    ],
)
def test_k8s_dispatch_routes_the_nvidia_kernel_benchmark(
    tmp_path, runner_pool, runners
):
    workflow = load_yaml(REPO_ROOT / ".github/workflows/k8s-dispatch.yml")
    step = next(
        step
        for step in workflow["jobs"]["scan"]["steps"]
        if step.get("name") == "Build task matrix"
    )
    # Every other input keeps the default of the dispatch form.
    inputs = {
        name: "true" if value["default"] is True else str(value["default"]).lower()
        for name, value in workflow_dispatch_inputs("k8s-dispatch.yml").items()
    }
    inputs.update(yaml=NVIDIA_KERNEL_BENCHMARK, runner_pool=runner_pool)
    script, env = action_step_script(
        step, {f"inputs.{name}": value for name, value in inputs.items()}
    )
    env.update({key: value for key, value in step["env"].items() if "${{" not in value})
    output = tmp_path / "output"

    subprocess.run(
        ["bash", "-c", script],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            **env,
            "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
            "GITHUB_OUTPUT": str(output),
        },
        capture_output=True,
        check=False,
    )

    matrix = next(
        json.loads(line.removeprefix("matrix="))
        for line in output.read_text().splitlines()
        if line.startswith("matrix=")
    )
    assert [
        (entry["runner"], entry["workflow_stage"]) for entry in matrix["include"]
    ] == [(runner, "kernel-benchmark") for runner in runners]


def test_k8s_dispatch_accepts_full_commit_sha(tmp_path):
    requested = "A" * 40

    result, output, summary, calls = run_k8s_resolve_source_script(
        tmp_path, commit=f"  {requested}  "
    )

    assert result.returncode == 0, result.stderr
    assert f"sha={'a' * 40}" in output
    assert f"comparison_base_ref={'1' * 40}" in output
    assert f"comparison_candidate_ref={'a' * 40}" in output
    assert "install_mla=1" in output
    assert "- Mode: commit" in summary
    assert f"api repos/lightseekorg/tokenspeed/commits/{'a' * 40}" in calls


def test_k8s_dispatch_defaults_to_latest_main(tmp_path):
    result, output, summary, calls = run_k8s_resolve_source_script(tmp_path)

    assert result.returncode == 0, result.stderr
    assert f"sha={'1' * 40}" in output
    assert f"comparison_base_ref={'1' * 40}" in output
    assert f"comparison_candidate_ref={'1' * 40}" in output
    assert "install_mla=0" in output
    assert "- Mode: main" in summary
    assert "api repos/lightseekorg/tokenspeed/commits/main --jq .sha" in calls


@pytest.mark.parametrize(
    ("pr_files", "expected_install_mla"),
    [("README.md", "0"), ("tokenspeed-mla/src/kernel.py", "1")],
)
def test_k8s_dispatch_preserves_pr_resolution(tmp_path, pr_files, expected_install_mla):
    result, output, summary, calls = run_k8s_resolve_source_script(
        tmp_path,
        pr=" https://github.com/lightseekorg/tokenspeed/pull/123 ",
        pr_files=pr_files,
    )

    assert result.returncode == 0, result.stderr
    assert f"sha={'2' * 40}" in output
    assert f"comparison_base_ref={'3' * 40}" in output
    assert f"comparison_candidate_ref={'2' * 40}" in output
    assert f"install_mla={expected_install_mla}" in output
    assert "- Mode: pr" in summary
    assert "api repos/lightseekorg/tokenspeed/pulls/123" in calls


def test_k8s_dispatch_rejects_pr_and_commit_together(tmp_path):
    result, output, _, calls = run_k8s_resolve_source_script(
        tmp_path, pr="123", commit="a" * 40
    )

    assert result.returncode == 2
    assert "Set only one of pr or commit" in result.stderr
    assert output == ""
    assert calls == ""


@pytest.mark.parametrize("commit", ["a" * 39, "feature-branch", "a" * 41])
def test_k8s_dispatch_rejects_non_full_commit_sha(tmp_path, commit):
    result, output, _, calls = run_k8s_resolve_source_script(tmp_path, commit=commit)

    assert result.returncode == 2
    assert "expected exactly 40 hexadecimal characters" in result.stderr
    assert output == ""
    assert calls == ""


def test_k8s_dispatch_commit_input_is_optional():
    workflow = load_yaml(REPO_ROOT / ".github/workflows/k8s-dispatch.yml")
    commit_input = workflow_dispatch_inputs("k8s-dispatch.yml")["commit"]

    assert commit_input["required"] is False
    assert commit_input["default"] == ""
    assert "full commit SHA" in commit_input["description"]
    assert (
        "${{ inputs.commit || inputs.pr || 'main' }}"
        in workflow["concurrency"]["group"]
    )


def test_k8s_dispatch_passes_comparison_revisions_to_tasks():
    workflow = load_yaml(REPO_ROOT / ".github/workflows/k8s-dispatch.yml")
    run_inputs = workflow["jobs"]["run"]["steps"][-1]["with"]

    assert run_inputs["comparison-base-ref"] == (
        "${{ needs.scan.outputs.comparison_base_ref }}"
    )
    assert run_inputs["comparison-candidate-ref"] == (
        "${{ needs.scan.outputs.comparison_candidate_ref }}"
    )


def test_slurm_dispatch_lists_every_supported_ci_yaml():
    assert (
        configured_yaml_choices("slurm-dispatch.yml") == eligible_slurm_config_paths()
    )


def test_slurm_dispatch_lists_every_supported_trigger():
    choices = workflow_dispatch_inputs("slurm-dispatch.yml")["trigger"]["options"]
    assert set(choices) == {
        "all",
        "per-commit",
        "manual",
        "nightly",
        "debug",
        "slurm",
    }


def test_slurm_dispatch_lists_every_supported_cluster():
    cluster = workflow_dispatch_inputs("slurm-dispatch.yml")["cluster"]

    assert cluster["default"] == "gb200"
    assert set(cluster["options"]) == {"gb200", "gb300"}


def test_slurm_dispatch_accepts_immutable_tokenspeed_image_override(tmp_path):
    image = (
        "ghcr.io/lightseekorg/tokenspeed-runner:flashinfer-0.6.18@sha256:" + "d" * 64
    )

    result = run_slurm_dispatch_script(tmp_path, CONTAINER_IMAGE=image)

    assert result.returncode == 0, result.stderr
    assert f"image={image}" in result.stdout


@pytest.mark.parametrize(
    "image",
    [
        "ghcr.io/lightseekorg/tokenspeed-runner:flashinfer-0.6.18",
        "ghcr.io/other/tokenspeed-runner:flashinfer-0.6.18@sha256:" + "d" * 64,
        "docker.io/lightseekorg/tokenspeed-runner:flashinfer-0.6.18@sha256:" + "d" * 64,
    ],
)
def test_slurm_dispatch_rejects_unsafe_image_override(tmp_path, image):
    result = run_slurm_dispatch_script(tmp_path, CONTAINER_IMAGE=image)

    assert result.returncode == 2
    assert "container_image must be an immutable" in result.stderr


def test_slurm_dispatch_routes_gb300_to_its_coordinator():
    workflow = load_yaml(REPO_ROOT / ".github/workflows/slurm-dispatch.yml")
    checkout = next(
        step
        for step in workflow["jobs"]["dispatch"]["steps"]
        if step.get("name") == "Checkout trusted dispatcher"
    )
    dispatch_script = next(
        step["run"]
        for step in workflow["jobs"]["dispatch"]["steps"]
        if step.get("name") == "Submit and wait for Slurm tasks"
    )

    assert workflow["jobs"]["dispatch"]["runs-on"] == (
        "${{ inputs.cluster == 'gb300' && "
        "'slurm-dispatch-gb300' || 'slurm-dispatch' }}"
    )
    assert "${{ inputs.cluster }}" in workflow["concurrency"]["group"]
    assert checkout["with"]["ref"] == "${{ inputs.pr && 'main' || github.sha }}"
    assert "${{ github.ref }}" in workflow["concurrency"]["group"]
    assert 'python3 - "$YAML_SELECTION" "$CLUSTER" "$PR"' in dispatch_script
    assert "from slurm_submit import pr_worktree" in dispatch_script
    assert "with pr_worktree(repo, pr) as checkout:" in dispatch_script


@pytest.mark.parametrize("runners", ["b200-4gpu,gb200-4gpu", "b200-4gpu, gb200-4gpu"])
def test_slurm_dispatch_uses_declared_gb300_runner_and_shared_paths(tmp_path, runners):
    result = run_slurm_dispatch_script(
        tmp_path,
        CLUSTER="gb300",
        YAML_SELECTION=(
            "test/ci/eval/"
            "kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml"
        ),
        RUNNERS=runners,
    )

    assert result.returncode == 0, result.stderr
    assert (
        "arg=--runner-alias\n"
        "arg=slurm-gb300-4gpu=slurm-gb300-4gpu\n" in result.stdout
    )
    assert "arg=b200-4gpu" not in result.stdout
    assert "arg=gb200-4gpu" not in result.stdout
    assert "artifact=/data/home/test-coordinator/tokenspeed-slurm" in result.stdout
    assert "cache=/data/home/test-coordinator/tokenspeed-cache" in result.stdout


def test_slurm_dispatch_preserves_gb200_defaults(tmp_path):
    result = run_slurm_dispatch_script(tmp_path)

    assert result.returncode == 0, result.stderr
    assert "arg=--runner\narg=b200-4gpu\n" in result.stdout
    assert "arg=--runner\narg=gb200-4gpu\n" in result.stdout
    assert "arg=--runner\narg=slurm-gb200-4gpu\n" in result.stdout
    assert "artifact=\n" in result.stdout
    assert "cache=\n" in result.stdout
    assert "image=\n" in result.stdout


def test_slurm_dispatch_maps_gb300_defaults_without_changing_filters(tmp_path):
    result = run_slurm_dispatch_script(tmp_path, CLUSTER="gb300")

    assert result.returncode == 0, result.stderr
    assert "arg=--all\n" in result.stdout
    assert "arg=--runner-alias\narg=b200-4gpu=gb300-4gpu\n" in result.stdout
    assert "arg=--runner-alias\narg=gb200-4gpu=gb300-4gpu\n" in result.stdout
    assert (
        "arg=--runner-alias\narg=slurm-gb200-4gpu=slurm-gb300-4gpu\n" in result.stdout
    )
    assert "arg=--type\narg=eval\n" in result.stdout
    assert "arg=--type\narg=perf\n" in result.stdout
    assert "arg=--exclude-match\narg=mmlu\n" in result.stdout
    assert "artifact=/data/home/test-coordinator/tokenspeed-slurm" in result.stdout
    assert "cache=/data/home/test-coordinator/tokenspeed-cache" in result.stdout


def test_slurm_dispatch_resolves_missing_coordinator_user(tmp_path):
    result = run_slurm_dispatch_script(
        tmp_path,
        CLUSTER="gb300",
        YAML_SELECTION=(
            "test/ci/eval/"
            "kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml"
        ),
        USER="",
    )
    coordinator_user = subprocess.run(
        ["id", "-un"], capture_output=True, text=True, check=True
    ).stdout.strip()

    assert result.returncode == 0, result.stderr
    assert f"artifact=/data/home/{coordinator_user}/tokenspeed-slurm" in result.stdout
    assert f"cache=/data/home/{coordinator_user}/tokenspeed-cache" in result.stdout


def test_slurm_dispatch_rejects_runner_for_another_cluster(tmp_path):
    result = run_slurm_dispatch_script(
        tmp_path,
        CLUSTER="gb300",
        YAML_SELECTION=(
            "test/ci/eval/"
            "kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml"
        ),
        RUNNERS="b200-4gpu",
    )

    assert result.returncode == 2
    assert "does not identify exactly one runner declared" in result.stderr


def test_slurm_dispatch_maps_b200_yaml_to_gb300_runners(tmp_path):
    result = run_slurm_dispatch_script(
        tmp_path,
        CLUSTER="gb300",
        YAML_SELECTION="test/ci/ut/ut-tokenspeed-kernel-part-i.yaml",
    )

    assert result.returncode == 0, result.stderr
    assert "arg=--runner-alias\narg=b200-1gpu=gb300-1gpu\n" in result.stdout
    assert "arg=--runner-alias\narg=gb200-1gpu=gb300-1gpu\n" in result.stdout


def test_slurm_dispatch_rejects_sm100_kernel_benchmark_on_gb300(tmp_path):
    gb300 = run_slurm_dispatch_script(
        tmp_path,
        CLUSTER="gb300",
        YAML_SELECTION=NVIDIA_KERNEL_BENCHMARK,
    )
    assert gb300.returncode == 2
    assert "No supported Slurm runners declared" in gb300.stderr

    gb200 = run_slurm_dispatch_script(
        tmp_path,
        CLUSTER="gb200",
        YAML_SELECTION=NVIDIA_KERNEL_BENCHMARK,
    )
    assert gb200.returncode == 0, gb200.stderr
    assert "arg=--runner\narg=b200-1gpu\n" in gb200.stdout
    assert "arg=--runner\narg=gb200-1gpu\n" in gb200.stdout


def test_slurm_dispatch_accepts_one_explicit_matching_gb300_runner(tmp_path):
    result = run_slurm_dispatch_script(
        tmp_path,
        CLUSTER="gb300",
        YAML_SELECTION=(
            "test/ci/eval/"
            "kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml"
        ),
        RUNNERS="slurm-gb300-4gpu",
    )

    assert result.returncode == 0, result.stderr
    assert (
        "arg=--runner-alias\n"
        "arg=slurm-gb300-4gpu=slurm-gb300-4gpu\n" in result.stdout
    )


def test_slurm_dispatch_passes_multi_node_gb300_runner_unchanged(tmp_path):
    result = run_slurm_dispatch_script(
        tmp_path,
        CLUSTER="gb300",
        YAML_SELECTION=(
            "test/ci/eval/"
            "kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml"
        ),
    )

    assert result.returncode == 0, result.stderr
    assert (
        "arg=--runner-alias\n"
        "arg=slurm-gb300-4gpu=slurm-gb300-4gpu\n" in result.stdout
    )


@pytest.mark.parametrize(
    ("runners", "message"),
    [
        ("gb300-4gpu", "does not identify exactly one runner declared"),
        ("slurm-gb300-4gpu,slurm-gb300-4gpu", "more than once"),
    ],
)
def test_slurm_dispatch_rejects_mismatched_or_multiple_gb300_runners(
    tmp_path, runners, message
):
    result = run_slurm_dispatch_script(
        tmp_path,
        CLUSTER="gb300",
        YAML_SELECTION=(
            "test/ci/eval/"
            "kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml"
        ),
        RUNNERS=runners,
    )

    assert result.returncode == 2
    assert message in result.stderr


def test_slurm_dispatch_accepts_multiple_native_gb300_runners(tmp_path):
    task = load_yaml(REPO_ROOT / "test/ci/ut/ut-tokenspeed-kernel-part-i.yaml")
    task["runner"]["labels"] = ["gb300-1gpu", "gb300-4gpu"]
    config = tmp_path / "ambiguous.yaml"
    config.write_text(yaml.safe_dump(task))

    result = run_slurm_dispatch_script(
        tmp_path,
        CLUSTER="gb300",
        YAML_SELECTION=str(config),
        TOKENSPEED_TEST_REPO_ROOT=str(tmp_path),
    )

    assert result.returncode == 0, result.stderr
    assert "arg=--runner-alias\narg=gb300-1gpu=gb300-1gpu\n" in result.stdout
    assert "arg=--runner-alias\narg=gb300-4gpu=gb300-4gpu\n" in result.stdout


def test_only_dedicated_tasks_declare_gb300():
    configs = []
    for path in (REPO_ROOT / "test/ci").rglob("*.yaml"):
        if any("gb300-" in label for label in load_yaml(path)["runner"]["labels"]):
            configs.append(path.name)

    assert sorted(configs) == [
        "deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml",
        "kimi-k3-mxfp4-dspark-tp8-two-node-kvv-mmmu-pro-vision-gb300-slurm.yaml",
        "kimi-k3-mxfp4-dspark-tp8-two-node-kvv-ocr-bench-gb300-slurm.yaml",
        "kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml",
        "kimi-k3-nvfp4-dflash2-tp8-two-node-evalscope-aime26-gb300-slurm.yaml",
        "kimi-k3-nvfp4-dp16-four-node-evalscope-aime26-gb300-slurm.yaml",
        "kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml",
        "kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml",
        "qwen3.8-flash-next-nvfp4-tp4ep4-evalscope-agentic.yaml",
        "ut-bf16-tp-projection-gb300-slurm.yaml",
    ]


def test_mi35x_tasks_use_the_labels_of_their_gpu_pool():
    # MI350X pools (amd-mi350-<n>gpu) run eval and unit-test tasks. MI355X
    # pools (amd-mi355-<n>gpu) run perf tasks only. The old MI350X labels
    # (amd-mi35x-<n>gpu-test) stay accepted on the runners during the move,
    # but tasks must not use them.
    for path in (REPO_ROOT / "test/ci").rglob("*.yaml"):
        task = load_yaml(path)
        for label in task["runner"]["labels"]:
            assert not label.startswith("amd-mi35x-"), (path.name, label)
            if label.startswith("amd-mi355-"):
                assert task["type"] == "perf", (path.name, label)


def test_kimi_k3_gb300_is_two_node_nightly_tp8():
    task = load_yaml(
        REPO_ROOT / "test/ci/eval/"
        "kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml"
    )

    assert task["triggers"] == ["nightly"]
    assert task["runner"]["labels"] == ["slurm-gb300-4gpu"]
    assert task["slurm"] == {"nodes": 2, "gpus_per_node": 4}
    assert "--tensor-parallel-size 8" in task["server"]["command"]


def test_kimi_k3_nvfp4_gb300_uses_pinned_local_models():
    target_path = (
        "/models/nvidia--Kimi-K3-NVFP4/" "f8c5234a0a880bcc6cbf779a315e7ee2f405b812"
    )
    draft_path = (
        "/models/Inferact--Kimi-K3-DSpark/" "cf6b8244620e7ea4b0651d214f28e89eac75bed6"
    )
    plain = load_yaml(
        REPO_ROOT / "test/ci/eval/"
        "kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml"
    )
    dspark = load_yaml(
        REPO_ROOT / "test/ci/eval/"
        "kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml"
    )

    assert target_path in plain["server"]["command"]
    assert target_path in dspark["server"]["command"]
    assert draft_path in dspark["server"]["command"]
    assert dspark["env"]["TOKENSPEED_DFLASH_AUX_STREAM"] == "attn_res"


def test_kimi_k3_dflash2_gb300_uses_a_window_aware_drafter_backend():
    task = load_yaml(
        REPO_ROOT / "test/ci/eval/"
        "kimi-k3-nvfp4-dflash2-tp8-two-node-evalscope-aime26-gb300-slurm.yaml"
    )
    command = task["server"]["command"]

    assert task["slurm"] == {"nodes": 2, "gpus_per_node": 4}
    assert "/models/nvidia--Kimi-K3-NVFP4/" in command
    assert "--speculative-draft-model-path lightseekorg/kimi-k3-dflash2" in command
    assert "--speculative-algorithm DFLASH" in command
    # The draft's sliding_attention layers need a backend that masks with them.
    assert "--drafter-attention-backend mla" in command


def test_gb300_slurm_nightly_workflow_is_scheduled_and_isolated():
    workflow = load_yaml(REPO_ROOT / ".github/workflows/nvidia-gb300-nightly-tests.yml")
    triggers = workflow.get("on") or workflow.get(True)
    scan = workflow["jobs"]["scan"]
    submit = workflow["jobs"]["submit"]
    gate = next(
        step for step in scan["steps"] if step.get("name") == "Check trusted source"
    )
    matrix_step = next(
        step
        for step in scan["steps"]
        if step.get("name") == "Build nightly GB300 task matrix"
    )
    submit_script = next(
        step["run"]
        for step in submit["steps"]
        if step.get("name") == "Submit and wait for nightly GB300 Slurm task"
    )
    checkout = next(
        step for step in submit["steps"] if step.get("name") == "Checkout dispatcher"
    )

    assert set(triggers) == {"schedule", "workflow_dispatch"}
    assert triggers["schedule"] == [{"cron": "17 18 * * *"}]
    assert "github.repository == 'lightseekorg/tokenspeed'" in gate["env"]["ALLOWED"]
    assert "vars.TOKENSPEED_CI_REPOSITORY" in gate["env"]["ALLOWED"]
    assert "github.ref == 'refs/heads/main'" in gate["env"]["ALLOWED"]
    assert gate["env"]["ENABLED"] == (
        "${{ vars.TOKENSPEED_CI_GB300_SLURM_NIGHTLY_ENABLED == 'true' }}"
    )
    gate_condition = (
        "steps.gate.outputs.allowed == 'true' && "
        "steps.gate.outputs.enabled == 'true'"
    )
    for step_name in (
        "Checkout code",
        "Install scan dependency",
        "Build nightly GB300 task matrix",
    ):
        step = next(step for step in scan["steps"] if step.get("name") == step_name)
        assert step["if"] == gate_condition
    assert workflow["concurrency"] == {
        "group": "gb300-slurm-nightly",
        "cancel-in-progress": False,
    }
    assert submit["name"] == "${{ matrix.name }}"
    assert submit["runs-on"] == "slurm-dispatch-gb300"
    assert "needs.scan.outputs.allowed == 'true'" in submit["if"]
    assert "needs.scan.outputs.enabled == 'true'" in submit["if"]
    assert "needs.scan.outputs.has_tasks == 'true'" in submit["if"]
    assert "--trigger nightly" in matrix_step["run"]
    assert "--runner-group nvidia-arm" in matrix_step["run"]
    assert "--workflow-stage model-test" in matrix_step["run"]
    assert "--multi-node only" in matrix_step["run"]
    assert "startswith('slurm-gb300-')" in matrix_step["run"]
    assert '--runner "$RUNNER"' in submit_script
    assert "--source-pr" not in submit_script
    assert "secrets.HF_TOKEN" not in str(submit)
    assert "unset HF_TOKEN HUGGING_FACE_HUB_TOKEN" in submit_script
    scan_checkout = next(
        step for step in scan["steps"] if step.get("name") == "Checkout code"
    )
    assert scan_checkout["with"]["ref"] == "${{ github.sha }}"
    assert scan_checkout["with"]["persist-credentials"] is False
    assert checkout["with"]["ref"] == "${{ github.sha }}"
    assert checkout["with"]["fetch-depth"] == 0
    assert checkout["with"]["persist-credentials"] is False


def test_gb300_slurm_nightly_matrix_selects_all_nightly_kimi_k3_tasks(monkeypatch):
    monkeypatch.delenv("TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS", raising=False)

    matrix = build_matrix(
        REPO_ROOT / "test/ci",
        REPO_ROOT,
        trigger="nightly",
        runner_group="nvidia-arm",
        workflow_stage="model-test",
        multi_node="only",
    )

    assert {(entry["config"], entry["runner"]) for entry in matrix["include"]} == {
        (
            "test/ci/eval/"
            "kimi-k3-mxfp4-dspark-tp8-two-node-kvv-mmmu-pro-vision-"
            "gb300-slurm.yaml",
            "slurm-gb300-4gpu",
        ),
        (
            "test/ci/eval/"
            "kimi-k3-mxfp4-dspark-tp8-two-node-kvv-ocr-bench-gb300-slurm.yaml",
            "slurm-gb300-4gpu",
        ),
        (
            "test/ci/eval/"
            "kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml",
            "slurm-gb300-4gpu",
        ),
        (
            "test/ci/eval/"
            "kimi-k3-nvfp4-dflash2-tp8-two-node-evalscope-aime26-gb300-slurm.yaml",
            "slurm-gb300-4gpu",
        ),
        (
            "test/ci/eval/"
            "kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml",
            "slurm-gb300-4gpu",
        ),
    }


def test_gb300_slurm_per_commit_workflow_is_isolated_and_automatic():
    workflow = load_yaml(REPO_ROOT / ".github/workflows/nvidia-gb300-tests.yml")
    triggers = workflow.get("on") or workflow.get(True)
    jobs = workflow["jobs"]
    executor = action_steps("run-slurm")
    submit_script = next(
        step["run"]
        for step in executor
        if step.get("name") == "Submit and wait for Slurm task"
    )
    checkout = next(
        step
        for step in jobs["unit-test"]["steps"]
        if step.get("name") == "Checkout dispatcher"
    )

    assert set(triggers) == {"workflow_call", "pull_request"}
    assert plan_arguments("nvidia-gb300-tests.yml") == {
        "runner_group": "nvidia-gb300-slurm",
        "stages": ["unit-test", "model-test"],
        "selector": "path-filter",
        "model_multi_node": "only",
    }
    assert "vars.TOKENSPEED_CI_GB300_SLURM_PER_COMMIT_ENABLED == 'true'" in (
        jobs["plan"]["if"]
    )
    assert "github.repository == 'lightseekorg/tokenspeed'" in jobs["plan"]["if"]
    assert "github.event_name == 'pull_request'" not in jobs["plan"]["if"]
    assert '--runner "$RUNNER"' in submit_script
    assert "--runner-alias" not in submit_script
    assert '--source-pr "$PR_NUMBER"' in submit_script
    assert '--pr "$PR_NUMBER"' not in submit_script
    assert "secrets.HF_TOKEN" not in str(executor)
    assert "unset HF_TOKEN HUGGING_FACE_HUB_TOKEN" in submit_script
    assert checkout["with"]["ref"] == "${{ github.sha }}"
    assert checkout["with"]["fetch-depth"] == 0
    assert checkout["with"]["persist-credentials"] is False
    for stage in ("unit-test", "model-test"):
        assert jobs[stage]["name"] == f"{stage} / ${{{{ matrix.name }}}}"
        assert jobs[stage]["runs-on"] == "slurm-dispatch-gb300"
        run = jobs[stage]["steps"][-1]
        assert run["uses"] == "./.github/actions/run-slurm"
        assert run["with"]["cluster"] == "gb300"
        assert (
            "github.event.pull_request.head.repo.full_name == github.repository"
            in jobs[stage]["if"]
        )
        assert "secrets." not in str(jobs[stage])
    plan_env = next(step for step in jobs["plan"]["steps"] if step.get("id") == "plan")[
        "env"
    ]
    assert "TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS" not in plan_env


def test_gb300_slurm_per_commit_matrix_excludes_nightly_tp8_tasks(monkeypatch):
    monkeypatch.delenv("TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS", raising=False)

    matrix = build_matrix(
        REPO_ROOT / "test/ci",
        REPO_ROOT,
        trigger="per-commit",
        runner_group="nvidia-arm",
        workflow_stage="model-test",
        multi_node="only",
    )

    assert matrix["include"] == [
        {
            "name": "eval-deepseek-v4.1-flash-pd-1p1d-dspark-gsm8k-gb300-slurm",
            "type": "eval",
            "config": (
                "test/ci/eval/"
                "deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml"
            ),
            "runner": "slurm-gb300-4gpu",
            "priority": "normal",
            "optional": False,
            "workflow_stage": "model-test",
        },
        {
            "name": "eval-kimi-k3-nvfp4-dp16-four-node-aime26-gb300-slurm",
            "type": "eval",
            "config": (
                "test/ci/eval/"
                "kimi-k3-nvfp4-dp16-four-node-evalscope-aime26-gb300-slurm.yaml"
            ),
            "runner": "slurm-gb300-4gpu",
            "priority": "normal",
            "optional": False,
            "workflow_stage": "model-test",
        },
        {
            "name": "eval-kimi-k3-nvfp4-dspark-tp8-two-node-aime26-gb300-slurm",
            "type": "eval",
            "config": (
                "test/ci/eval/"
                "kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml"
            ),
            "runner": "slurm-gb300-4gpu",
            "priority": "normal",
            "optional": False,
            "workflow_stage": "model-test",
        },
    ]


def test_nvidia_arm_workflow_excludes_multi_node_tasks():
    workflow = load_yaml(REPO_ROOT / ".github/workflows/nvidia-arm-tests.yml")
    scan_script = next(
        step["run"]
        for step in workflow["jobs"]["scan"]["steps"]
        if step.get("name") == "Build task matrix"
    )

    assert "--multi-node exclude" in scan_script


def test_qwen35_agentic_allows_declared_80k_context():
    task = load_yaml(
        REPO_ROOT / "test/ci/perf/qwen3.5-397b-a17b-nvfp4-evalscope-agentic.yaml"
    )

    assert "--max-model-len 80000" in task["server"]["command"]
    assert task["env"]["TOKENSPEED_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN"] == "1"


def test_nvidia_arm_model_tests_allow_runner_wait_time():
    workflow = load_yaml(REPO_ROOT / ".github/workflows/nvidia-arm-tests.yml")

    assert workflow["jobs"]["model-test"]["timeout-minutes"] >= 120


def test_mi450_sim_uses_direct_runner_and_bounded_timeout():
    jobs = load_yaml(REPO_ROOT / ".github/workflows/amd-mi450-tests.yml")["jobs"]

    for stage in ("import-check", "unit-test", "model-test"):
        assert jobs[stage]["runs-on"] == "${{ matrix.runner }}"
        assert jobs[stage]["timeout-minutes"] == (
            "${{ matrix.runner == 'amd-mi45x-cpu-test' && 30 || 60 }}"
        )


@pytest.mark.parametrize(
    ("task_type", "runner", "task_name", "job_local_triton_cache"),
    [
        # AMD kernel unit tests share the warm Triton cache; AMD runtime unit
        # tests, NVIDIA unit tests and eval jobs compile into a job-local one.
        ("ut", "amd-mi350-1gpu", "ut-tokenspeed-kernel", False),
        ("ut", "amd-mi350-1gpu", "ut-tokenspeed-kernel-part-amd-ops", False),
        ("ut", "amd-mi350-1gpu", "import-tokenspeed-kernel-mi350", False),
        ("ut", "amd-mi355-1gpu", "ut-runtime-1gpu-part-i", True),
        ("ut", "b200-1gpu", "ut-tokenspeed-kernel", True),
        ("eval", "amd-mi355-1gpu", "ut-tokenspeed-kernel", True),
        ("perf", "amd-mi355-1gpu", "kernel-benchmark-amd-gfx950", False),
    ],
)
def test_triton_cache_is_shared_only_for_amd_kernel_unit_tests(
    tmp_path, task_type, runner, task_name, job_local_triton_cache
):
    setup = next(
        step for step in action_steps("run-arc") if step["name"] == "Set work directory"
    )
    script, step_env = action_step_script(
        setup,
        {
            "inputs.name": task_name,
            "inputs.runner": runner,
            "inputs.workflow-stage": "unit-test",
            "inputs.type": task_type,
        },
    )
    env_file = tmp_path / "env"
    subprocess.run(
        ["bash", "-c", script],
        env={
            **os.environ,
            **step_env,
            "GITHUB_ENV": str(env_file),
            "GITHUB_WORKSPACE": str(tmp_path),
            "GITHUB_RUN_ID": "1234",
            "GITHUB_RUN_ATTEMPT": "1",
        },
        check=True,
    )
    job_env = dict(line.split("=", 1) for line in env_file.read_text().splitlines())
    assert job_env["TOKENSPEED_CI_FORK_PR"] == step_env["FORK_PR"]
    assert job_env["BASE_REF"] == step_env["BASE_REF"]
    assert job_env["CANDIDATE_REF"] == step_env["CANDIDATE_REF"]
    if job_local_triton_cache:
        assert Path(job_env["TRITON_CACHE_DIR"]).is_relative_to(
            Path(job_env["WORK_DIR"])
        )
    else:
        assert "TRITON_CACHE_DIR" not in job_env


@pytest.mark.parametrize(
    ("action_name", "workflow_stage", "task_type"),
    [
        ("run-arc", "unit-test", "ut"),
        ("run-arc", "kernel-benchmark", "perf"),
        ("run-arc", "model-test", "eval"),
        ("run-arc", "model-test", "perf"),
        ("run-npu", "model-test", "eval"),
        ("run-npu", "model-test", "perf"),
    ],
)
def test_pr_task_caches_are_isolated_and_cleaned_with_their_job(
    tmp_path, action_name, workflow_stage, task_type
):
    steps = action_steps(action_name)
    setup = next(step for step in steps if step["name"] == "Set work directory")
    cleanup = next(step for step in steps if step["name"] == "Cleanup work directory")
    assert cleanup["if"] == "always()"
    shared_cache = tmp_path / "shared-uv"
    shared_cache.mkdir()
    persistent_hf_home = tmp_path / "shared-huggingface"
    persistent_hf_home.mkdir()
    sentinel = shared_cache / "another-job"
    sentinel.touch()
    cache_variables = ("UV_CACHE_DIR", "TRITON_CACHE_DIR")
    if action_name == "run-arc":
        cache_variables += ("MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR")
    isolated_variables = tuple(
        variable
        for variable in cache_variables
        if variable != "TRITON_CACHE_DIR" or task_type == "eval"
    )
    job_envs = []
    for attempt in (1, 2):
        env_file = tmp_path / f"env-{attempt}"
        script, step_env = action_step_script(
            setup,
            {
                "inputs.name": "eval-cache-test",
                "inputs.runner": "model-runner",
                "inputs.workflow-stage": workflow_stage,
                "inputs.type": task_type,
            },
        )
        # run-npu takes its work directory from the runner check step.
        npu_work = tmp_path / f"npu-run-{attempt}"
        subprocess.run(
            ["bash", "-c", script],
            env={
                **os.environ,
                **step_env,
                "GITHUB_ENV": str(env_file),
                "GITHUB_WORKSPACE": str(tmp_path / "workspace with spaces"),
                "GITHUB_RUN_ID": "1234",
                "GITHUB_RUN_ATTEMPT": str(attempt),
                "HF_HOME": str(persistent_hf_home),
                "NPU_CI_WORK": str(npu_work),
                **{variable: str(shared_cache) for variable in cache_variables},
            },
            check=True,
        )
        job_env = dict(line.split("=", 1) for line in env_file.read_text().splitlines())
        job_env["NPU_CI_WORK"] = str(npu_work)
        assert "MIOPEN_SYSTEM_DB_PATH" not in job_env
        assert "MIOPEN_FIND_MODE" not in job_env
        assert "MIOPEN_FIND_ENFORCE" not in job_env
        if workflow_stage != "model-test":
            job_local = {"TRITON_CACHE_DIR"} if task_type == "ut" else set()
            for variable in job_local:
                assert Path(job_env[variable]).is_relative_to(Path(job_env["WORK_DIR"]))
            assert all(
                variable not in job_env
                for variable in cache_variables
                if variable not in job_local
            )
            assert "EVALSCOPE_UV_CACHE_DIR" not in job_env
            continue
        assert job_env["EVALSCOPE_UV_CACHE_DIR"] == str(
            persistent_hf_home / ".uv-cache" / "evalscope"
        )
        if task_type == "perf":
            assert "TRITON_CACHE_DIR" not in job_env
        for variable in isolated_variables:
            cache = Path(job_env[variable])
            assert cache.is_relative_to(Path(job_env["WORK_DIR"]))
            assert cache != shared_cache
            cache.mkdir(parents=True, exist_ok=True)
            (cache / "download").touch()
        job_envs.append(job_env)

    if workflow_stage != "model-test":
        assert sentinel.exists()
        return
    first, second = job_envs
    assert all(first[variable] != second[variable] for variable in isolated_variables)
    script = cleanup["run"].replace("${{ env.WORK_DIR }}", first["WORK_DIR"])
    script = script.replace("${{ matrix.runner }}", "model-runner")
    subprocess.run(
        ["bash", "-c", script],
        env={
            **os.environ,
            "NPU_CI_WORK": first["NPU_CI_WORK"],
            "WORK_DIR": first["WORK_DIR"],
            "TASK_RUNNER": "model-runner",
        },
        check=True,
    )
    for variable in isolated_variables:
        assert not Path(first[variable]).exists()
        assert (Path(second[variable]) / "download").exists()
    assert sentinel.exists()


def test_gb300_per_commit_forwards_the_tokenspeed_mla_override():
    jobs = load_yaml(REPO_ROOT / ".github/workflows/nvidia-gb300-tests.yml")["jobs"]
    step = next(
        step
        for step in action_steps("run-slurm")
        if step.get("name") == "Submit and wait for Slurm task"
    )

    for stage in ("unit-test", "model-test"):
        run = jobs[stage]["steps"][-1]
        assert run["with"]["install-tokenspeed-mla-from-source"] == (
            "${{ needs.plan.outputs.install_tokenspeed_mla_from_source }}"
        )
    assert step["env"]["INSTALL_TOKENSPEED_MLA_FROM_SOURCE"] == (
        "${{ inputs.install-tokenspeed-mla-from-source }}"
    )


def test_slurm_dispatch_takes_a_dispatched_pr_from_its_own_tree():
    workflow = load_yaml(REPO_ROOT / ".github/workflows/slurm-dispatch.yml")
    step = next(
        step
        for step in workflow["jobs"]["dispatch"]["steps"]
        if step.get("name") == "Submit and wait for Slurm tasks"
    )

    assert step["env"]["INSTALL_TOKENSPEED_MLA_FROM_SOURCE"] == (
        "${{ (inputs.pr || inputs.commit) && '1' || '0' }}"
    )


@pytest.mark.parametrize(
    ("pr", "pr_files", "expected"),
    [
        ("", "", "install_mla=0"),
        ("7", "README.md", "install_mla=0"),
        ("7", "tokenspeed-mla/python/tokenspeed_mla/mla_decode.py", "install_mla=1"),
    ],
)
def test_b300_deepswe_resolves_the_tokenspeed_mla_source(
    tmp_path, pr, pr_files, expected
):
    workflow = load_yaml(REPO_ROOT / ".github/workflows/nvidia-b300-deepswe.yml")
    assert workflow["jobs"]["run"]["env"]["INSTALL_TOKENSPEED_MLA_FROM_SOURCE"] == (
        "${{ needs.source.outputs.install_mla }}"
    )

    assert expected in run_deepswe_resolve_script(tmp_path, pr=pr, pr_files=pr_files)


def test_mi450_sim_runs_on_the_cpu_only_pool():
    task = load_yaml(REPO_ROOT / "test/ci/ut/ut-tokenspeed-kernel-mi450-sim.yaml")

    assert task["runner"]["labels"] == ["amd-mi45x-cpu-test"]


def test_mi450_sim_uses_bounded_smoke_suite():
    task = load_yaml(REPO_ROOT / "test/ci/ut/ut-tokenspeed-kernel-mi450-sim.yaml")
    setup_script = (REPO_ROOT / "test/ci_system/setup_mi450_sim.sh").read_text()
    parallel_script = (
        REPO_ROOT / "test/ci_system/run_mi450_rocjitsu_parallel.sh"
    ).read_text()

    assert task["env"]["MI450_SIM_RUN_TIMEOUT"] == "600"
    assert task["env"]["MI450_SIM_THREADS_PER_WORKER"] == "2"
    assert 'config["max_ticks"] = 0' in setup_script
    assert "rocm-systems" not in setup_script
    assert "UV_CACHE_DIR=${UV_CACHE_DIR:-${PIP_CACHE_DIR}/uv}" in setup_script
    assert 'threads_per_emulator="${MI450_SIM_THREADS_PER_WORKER:-2}"' in (
        parallel_script
    )
    assert '-n "${workers}"' in parallel_script
    assert "--tx" not in parallel_script
    assert "/sys/fs/cgroup/cpu.max" in parallel_script
    assert task["env"]["MI450_SIM_TEST_ROOT"] != "tokenspeed-kernel/test"
    assert "tokenspeed-kernel/test/amd/ops/attention" in task["env"]["MI450_SIM_TESTS"]


def mi450_env_dump_command():
    code = (
        "import json, os; "
        f"print(json.dumps({{key: os.environ[key] for key in {MI450_STACK_KEYS!r}}}))"
    )
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"


def read_mi450_sim_env(path):
    result = subprocess.run(
        ["sh", "-c", f'. "$1"\n{mi450_env_dump_command()}', "mi450-env", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


@pytest.mark.parametrize(
    "task_name", ["import-tokenspeed-kernel", "ut-tokenspeed-kernel"]
)
@pytest.mark.parametrize("case", ["success", "missing-env", "setup-failure"])
def test_mi450_installers_receive_shared_stack(tmp_path, task_name, case):
    task = load_yaml(REPO_ROOT / f"test/ci/ut/{task_name}-mi450-sim.yaml")
    scripts = tmp_path / "test/ci_system"
    scripts.mkdir(parents=True)
    profile = scripts / "mi450_sim_env.sh"
    if case != "missing-env":
        # A shared-file edit must reach both installers without task YAML edits.
        profile.write_text(
            (REPO_ROOT / "test/ci_system/mi450_sim_env.sh").read_text()
            + "\nexport ROCM_SDK_VERSION=test-shared-version\n"
        )
    # Replace only the installers that need root and external package downloads.
    (scripts / "setup_mi450_sim.sh").write_text(
        f"{mi450_env_dump_command()} > setup-env.json\n"
        f"exit {73 if case == 'setup-failure' else 0}\n"
    )
    (scripts / "install_kernel_deps_rocm.sh").write_text(
        'test "$WORKSPACE" = "$PWD" || exit 1\n'
        'test "$GFX_ARCH" = gfx1250 || exit 1\n'
        f"{mi450_env_dump_command()} > deps-env.json\n"
    )
    env = merge_env(task["env"])
    env.update({key: "stale-runner-value" for key in MI450_STACK_KEYS})
    for command in task["install"]:
        result = shell_run(command, env=env, cwd=tmp_path, dry_run=False, check=False)
        if result["returncode"]:
            break

    if case == "missing-env":
        assert result["returncode"] != 0
        assert not (tmp_path / "setup-env.json").exists()
    else:
        expected = read_mi450_sim_env(profile)
        assert json.loads((tmp_path / "setup-env.json").read_text()) == expected
        assert result["returncode"] == (73 if case == "setup-failure" else 0)
    if case == "success":
        assert json.loads((tmp_path / "deps-env.json").read_text()) == expected
    else:
        assert not (tmp_path / "deps-env.json").exists()


def test_standalone_mi450_setup_loads_shared_stack(tmp_path):
    scripts = tmp_path / "setup with spaces"
    scripts.mkdir()
    for name in ("setup_mi450_sim.sh", "mi450_sim_env.sh"):
        (scripts / name).write_text((REPO_ROOT / "test/ci_system" / name).read_text())
    # Stop at the first privileged operation; no packages or GPU are accessed.
    sudo = scripts / "sudo"
    sudo.write_text(f"#!/bin/sh\n{mi450_env_dump_command()}\nexit 73\n")
    sudo.chmod(0o755)
    env = {**os.environ, **{key: "stale-runner-value" for key in MI450_STACK_KEYS}}
    env["PATH"] = f"{scripts}:{env['PATH']}"
    result = subprocess.run(
        ["bash", str(scripts / "setup_mi450_sim.sh")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 73, result.stderr
    assert json.loads(result.stdout) == read_mi450_sim_env(scripts / "mi450_sim_env.sh")


def test_mi450_sim_pins_one_rocm_nightly():
    env = read_mi450_sim_env(REPO_ROOT / "test/ci_system/mi450_sim_env.sh")

    assert env["ROCM_SDK_VERSION"] == "10.4.0a20261216"
    assert env["TORCH_VERSION"] == "2.14.0+rocm10.4.0a20261216"
    assert env["TORCHVISION_VERSION"] == "0.29.0+rocm10.4.0a20261216"

    # PyTorch requires the exact ROCm SDK build it was built against.
    rocm_build = f"+rocm{env['ROCM_SDK_VERSION']}"
    for name in ("TORCH_VERSION", "TORCHVISION_VERSION", "TORCH_DEVICE_PACKAGE"):
        assert env[name].endswith(rocm_build), name
    assert env["TORCH_INDEX_URL"] == env["ROCM_NIGHTLY_INDEX"]


def test_mi450_sim_uses_stock_mirage_and_triton_compatible_libhip_path():
    script = (REPO_ROOT / "test/ci_system/run_mi450_rocjitsu.sh").read_text()

    assert 'mirage="${rocm_root}/bin/mirage"' in script
    assert "run --in-process" in script
    assert "--cpu-thread-budget" in script
    assert 'libhip_path="${rocm_root}/lib/libamdhip64.so"' in script
    assert 'test -f "${libhip_path}"' in script
    assert 'export TRITON_LIBHIP_PATH="${libhip_path}"' in script


@pytest.mark.parametrize(
    "name",
    [
        "amd-mi350-tests.yml",
        "amd-mi450-tests.yml",
        "amd-kernel-benchmark.yml",
        "nvidia-b200-tests.yml",
        "nvidia-gb200-tests.yml",
        "nvidia-gb300-tests.yml",
        "ascend-npu-tests.yml",
    ],
)
def test_pipeline_workflows_report_finish_for_every_pull_request(name):
    workflow = load_yaml(REPO_ROOT / ".github/workflows" / name)
    triggers = workflow.get("on") or workflow.get(True)

    assert "paths" not in triggers["pull_request"]
    assert "paths-ignore" not in triggers["pull_request"]
    assert "finish" in workflow["jobs"]
