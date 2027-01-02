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

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import kernel_benchmark_ci as benchmark_ci
import pytest
import yaml
from kernel_benchmark_ci import (
    CoordinatorError,
    _baseline_supports_suite,
    _prepare_python_environment,
    compare_runs,
    comparison_exit_code,
    render_summary,
    validate_run_document,
)

BASE_SHA = "1" * 40
CANDIDATE_SHA = "2" * 40
TARGET_SHA = "3" * 40
MERGE_SHA = "4" * 40
REPO_ROOT = Path(__file__).resolve().parents[2]


def _samples(
    center: float,
    spread: float = 0.02,
    measurement_blocks: int = 9,
) -> list[float]:
    midpoint = (measurement_blocks - 1) / 2
    return [center + spread * (index - midpoint) for index in range(measurement_blocks)]


def _result(
    center: float,
    *,
    status: str = "success",
    spread: float = 0.02,
    validated: bool = True,
    measurement_blocks: int = 9,
) -> dict:
    if status != "success":
        return {
            "status": status,
            "error_phase": "measurement",
            "error_type": "RuntimeError",
            "error_message": "test failure",
        }
    samples = _samples(center, spread, measurement_blocks)
    return {
        "status": "success",
        "samples_us": samples,
        "correctness": {"passed": True} if validated else None,
        "registration_name": "gluon_bmm_a16w16_gfx950",
        "timing_mode": "graph_replay",
        "metric": "device_time_per_invocation",
        "unit": "us",
    }


def _policy(
    *,
    relative: float = 0.10,
    absolute_us: float = 0.5,
) -> dict:
    return {
        "max_regression_relative": relative,
        "max_regression_absolute_us": absolute_us,
    }


def _case(
    center: float,
    *,
    case_id: str = "amd.gfx950.gemm.bmm.bf16.b12-m1-n512-k128.gluon",
    comparison_epoch: int = 1,
    status: str = "success",
    spread: float = 0.02,
    policy: dict | None = None,
    validated: bool = True,
    measurement_blocks: int | None = None,
) -> dict:
    definition = {
        "family": "gemm",
        "mode": "bmm",
        "parameters": {
            "batch": 12,
            "M": 1,
            "N": 512,
            "K": 128,
            "dtype": "bfloat16",
        },
        "registration": "gluon_bmm_a16w16_gfx950",
        "seed": 42,
    }
    if validated:
        definition["parameters"]["validation"] = {
            "runs": 5,
            "atol": 0.015,
            "rtol": 0.015,
        }
    case = {
        "id": case_id,
        "comparison_epoch": comparison_epoch,
        "definition": definition,
        "policy": policy or _policy(),
        "result": _result(
            center,
            status=status,
            spread=spread,
            validated=validated,
            measurement_blocks=measurement_blocks or 9,
        ),
    }
    if measurement_blocks is not None:
        case["measurement_blocks"] = measurement_blocks
    return case


def _run(revision: str, cases: list[dict]) -> dict:
    return {
        "schema_version": 1,
        "suite_id": "amd-gfx950-kernel-pr",
        "revision": revision,
        "environment": {
            "vendor": "amd",
            "arch": "9.5",
            "device_name": "AMD Instinct MI350X",
        },
        "timer": {
            "eager_warmup_iterations": 5,
            "replay_warmup_iterations": 3,
            "measurement_blocks": 9,
        },
        "cases": cases,
    }


def _compare(base: dict | None, candidate: dict, **overrides) -> dict:
    arguments = {
        "repository": "lightseekorg/tokenspeed",
        "pull_request_number": 123,
        "github_run_id": 456,
        "github_run_attempt": 1,
        "target_sha": TARGET_SHA,
        "merge_base_sha": BASE_SHA,
        "candidate_sha": CANDIDATE_SHA,
        "merge_sha": MERGE_SHA,
        "confirmation_rounds": (),
    }
    arguments.update(overrides)
    return compare_runs(base, candidate, **arguments)


def _round(base_time: float, candidate_time: float, case_id: str) -> tuple:
    return (
        _run(BASE_SHA, [_case(base_time, case_id=case_id)]),
        _run(CANDIDATE_SHA, [_case(candidate_time, case_id=case_id)]),
    )


def test_compare_reports_regression_with_minimal_schema():
    report = _compare(
        _run(BASE_SHA, [_case(10.0)]),
        _run(CANDIDATE_SHA, [_case(12.0)]),
    )

    assert set(report) == {
        "schema_version",
        "suite_id",
        "repository",
        "pull_request_number",
        "github_run_id",
        "github_run_attempt",
        "target_sha",
        "merge_base_sha",
        "candidate_sha",
        "merge_sha",
        "comparisons",
    }
    comparison = report["comparisons"][0]
    assert set(comparison) == {
        "id",
        "classification",
        "base_median_us",
        "candidate_median_us",
        "delta_us",
        "delta_percent",
        "rounds",
        "detail",
        "base_profile",
        "candidate_profile",
    }
    assert comparison["classification"] == "regression"
    assert comparison["delta_percent"] == pytest.approx(20.0)
    assert len(comparison["rounds"]) == 1
    assert comparison_exit_code(report) == 1


def test_compare_passes_through_profiles_without_affecting_classification():
    base_case = _case(10.0)
    candidate_case = _case(10.0)
    base_case["profile"] = {"provider": "base", "data": {"anything": [1, None]}}
    candidate_case["profile"] = {
        "provider": "candidate",
        "data": [{"kernel": "example", "tflops": 42.0}],
    }

    comparison = _compare(
        _run(BASE_SHA, [base_case]),
        _run(CANDIDATE_SHA, [candidate_case]),
    )["comparisons"][0]

    assert comparison["classification"] == "within_budget"
    assert comparison["base_profile"] == base_case["profile"]
    assert comparison["candidate_profile"] == candidate_case["profile"]


@pytest.mark.parametrize(
    ("base_time", "candidate_time", "classification"),
    [
        (10.0, 8.0, "improvement"),
        (2.0, 2.4, "within_budget"),
    ],
)
def test_compare_classifies_non_regressions(base_time, candidate_time, classification):
    report = _compare(
        _run(BASE_SHA, [_case(base_time)]),
        _run(CANDIDATE_SHA, [_case(candidate_time)]),
    )

    assert report["comparisons"][0]["classification"] == classification
    assert comparison_exit_code(report) == 0


@pytest.mark.parametrize(
    ("round_times", "classification", "candidate_median", "detail"),
    [
        (
            [(10.0, 10.0), (10.0, 10.1)],
            "within_budget",
            10.1,
            "first round's regression did not reproduce",
        ),
        # A large regression stays decisive however widely its rounds spread.
        (
            [(10.0, 15.0), (10.0, 18.0)],
            "regression",
            15.0,
            "median of 3 measurement rounds",
        ),
        (
            [(10.0, 7.0), (10.0, 12.5)],
            "inconclusive",
            12.0,
            "both a regression and an improvement",
        ),
        (
            [(10.0, 10.6), (10.0, 12.5)],
            "inconclusive",
            12.0,
            "regression in only 2 of 3 measurement rounds",
        ),
    ],
)
def test_compare_judges_remeasured_cases_on_the_median_round(
    round_times, classification, candidate_median, detail
):
    case_id = _case(10.0)["id"]
    report = _compare(
        _run(BASE_SHA, [_case(10.0)]),
        _run(CANDIDATE_SHA, [_case(12.0)]),
        confirmation_rounds=[_round(*times, case_id) for times in round_times],
    )

    comparison = report["comparisons"][0]
    assert comparison["classification"] == classification
    assert comparison["candidate_median_us"] == pytest.approx(candidate_median)
    assert detail in comparison["detail"]
    assert [item["candidate_median_us"] for item in comparison["rounds"]] == [
        pytest.approx(12.0),
        *(pytest.approx(candidate) for _, candidate in round_times),
    ]


def test_compare_rejects_unusable_measurement_rounds():
    case_id = _case(10.0)["id"]
    base = _run(BASE_SHA, [_case(10.0)])
    candidate = _run(CANDIDATE_SHA, [_case(12.0)])

    with pytest.raises(CoordinatorError, match="must be odd"):
        _compare(base, candidate, confirmation_rounds=[_round(10.0, 12.0, case_id)])

    failed_round = _round(10.0, 12.0, case_id)
    failed_round[1]["cases"][0]["result"] = _result(0.0, status="execution_failure")
    report = _compare(
        base,
        candidate,
        confirmation_rounds=[_round(10.0, 12.0, case_id), failed_round],
    )
    assert report["comparisons"][0]["classification"] == "invalid"
    assert "round 3 candidate benchmark returned execution_failure" in (
        report["comparisons"][0]["detail"]
    )


def test_compare_uses_merge_base_policy():
    base_case = _case(10.0, policy=_policy(relative=0.10, absolute_us=0.5))
    candidate_case = _case(12.0, policy=_policy(relative=0.50, absolute_us=5.0))

    report = _compare(
        _run(BASE_SHA, [base_case]),
        _run(CANDIDATE_SHA, [candidate_case]),
    )

    comparison = report["comparisons"][0]
    assert comparison["classification"] == "regression"
    assert "baseline policy was used" in comparison["detail"]


@pytest.mark.parametrize(
    ("base_status", "classification"),
    [
        (None, "added"),
        ("success", "within_budget"),
        ("not_applicable", "inconclusive"),
        ("registration_missing", "inconclusive"),
        ("invalid_case", "inconclusive"),
        ("setup_failure", "inconclusive"),
        ("capture_failure", "inconclusive"),
        ("execution_failure", "inconclusive"),
        ("correctness_failure", "inconclusive"),
        ("environment_invalid", "invalid"),
        ("unknown", "invalid"),
    ],
)
def test_compare_requires_candidate_success(base_status, classification):
    base = (
        _run(BASE_SHA, [_case(10.0, status=base_status)])
        if base_status is not None
        else None
    )
    report = _compare(base, _run(CANDIDATE_SHA, [_case(10.0)]), merge_sha=None)

    comparison = report["comparisons"][0]
    assert comparison["classification"] == classification
    if classification == "invalid":
        assert comparison_exit_code(report) == 2
    else:
        assert comparison["candidate_median_us"] == 10.0
        assert comparison_exit_code(report) == 0
    if classification == "inconclusive":
        assert comparison["base_median_us"] is None
        assert comparison["delta_us"] is None
        assert comparison["delta_percent"] is None
        assert f"baseline benchmark returned {base_status}" in comparison["detail"]
        assert "candidate succeeded" in comparison["detail"]
        assert "**Inconclusive:**" in render_summary(report, vendor="amd")

    failed = _run(
        CANDIDATE_SHA,
        [_case(10.0, status="capture_failure")],
    )
    failed_report = _compare(base, failed, merge_sha=None)
    assert failed_report["comparisons"][0]["classification"] == "invalid"
    assert "candidate benchmark returned capture_failure" in (
        failed_report["comparisons"][0]["detail"]
    )
    assert comparison_exit_code(failed_report) == 2


def test_compare_reports_added_changed_and_missing_cases():
    report = _compare(
        _run(
            BASE_SHA,
            [
                _case(10.0, case_id="removed"),
                _case(10.0, case_id="changed"),
            ],
        ),
        _run(
            CANDIDATE_SHA,
            [
                _case(10.0, case_id="changed", comparison_epoch=2),
                _case(10.0, case_id="added"),
            ],
        ),
    )

    assert {item["classification"] for item in report["comparisons"]} == {
        "added",
        "changed",
        "missing",
    }
    assert comparison_exit_code(report) == 0


@pytest.mark.parametrize("context", ["environment", "timer"])
@pytest.mark.parametrize("base_status", ["success", "setup_failure"])
def test_compare_requires_matching_measurement_context(context, base_status):
    base = _run(BASE_SHA, [_case(10.0, status=base_status)])
    candidate = _run(CANDIDATE_SHA, [_case(10.0)])
    if context == "environment":
        candidate["environment"]["device_name"] = "AMD Instinct MI355X"
    else:
        candidate["timer"]["eager_warmup_iterations"] += 1

    report = _compare(base, candidate)

    expected = "changed" if context == "timer" else "invalid"
    assert report["comparisons"][0]["classification"] == expected


def test_compare_allows_registration_and_measurement_count_changes():
    base = _run(BASE_SHA, [_case(10.0, measurement_blocks=10)])
    candidate = _run(CANDIDATE_SHA, [_case(10.0, measurement_blocks=50)])
    candidate["cases"][0]["result"]["registration_name"] = "new_registration"

    report = _compare(base, candidate)

    comparison = report["comparisons"][0]
    assert comparison["classification"] == "within_budget"
    assert "selected registration changed" in comparison["detail"]


def test_validate_run_requires_identity_and_unique_case_ids():
    run = _run(CANDIDATE_SHA, [_case(10.0)])
    with pytest.raises(CoordinatorError, match="does not match"):
        validate_run_document(run, expected_revision=BASE_SHA)

    duplicate = copy.deepcopy(run["cases"][0])
    run["cases"].append(duplicate)
    with pytest.raises(CoordinatorError, match="duplicate"):
        validate_run_document(run)

    run = _run(CANDIDATE_SHA, [_case(10.0)])
    run["schema_version"] = 2
    with pytest.raises(CoordinatorError, match="schema version"):
        validate_run_document(run)

    run = _run(CANDIDATE_SHA, [_case(10.0)])
    run["cases"][0]["id"] = 1
    with pytest.raises(CoordinatorError, match="benchmark id"):
        validate_run_document(run)


def test_validate_run_preserves_environment_failure_results():
    run = _run(
        CANDIDATE_SHA,
        [_case(10.0, status="environment_invalid")],
    )
    run["environment"] = {
        "vendor": "",
        "arch": "",
        "device_name": "",
        "detection_error": {"type": "RuntimeError", "message": "probe failed"},
    }

    validated = validate_run_document(run)
    assert validated["cases"] == run["cases"]
    assert not any(validated["environment"].values())


def test_validate_run_allows_opt_out_and_ignores_unknown_metadata():
    run = _run(CANDIDATE_SHA, [_case(10.0, validated=False)])
    run["producer_metadata"] = {"new": "field"}
    run["timer"]["future_setting"] = 10
    run["cases"][0]["result"]["median_us"] = -1000.0

    validated = validate_run_document(run)
    assert validated["producer_metadata"] == {"new": "field"}
    assert validated["cases"][0]["result"]["median_us"] == -1000.0


def test_render_summary_prioritizes_regressions_and_bounds_rows():
    base_cases = [_case(10.0, case_id=f"case-{index:02d}") for index in range(60)]
    candidate_cases = [
        _case(12.0 if index == 59 else 10.0, case_id=f"case-{index:02d}")
        for index in range(60)
    ]
    summary = render_summary(
        _compare(_run(BASE_SHA, base_cases), _run(CANDIDATE_SHA, candidate_cases))
    )

    assert summary.startswith("# AMD kernel benchmark comparison\n")
    assert summary.index("case-59") < summary.index("case-00")
    assert summary.count("| `case-") == 50
    assert "10 additional results" in summary


def test_bootstrap_when_merge_base_lacks_the_suite(tmp_path):
    suite = Path("tokenspeed-kernel/benchmarks/amd/gfx950.json")

    assert _baseline_supports_suite(tmp_path, suite) is False

    (tmp_path / suite).parent.mkdir(parents=True)
    (tmp_path / suite).touch()
    assert _baseline_supports_suite(tmp_path, suite) is True


def _orchestrate(monkeypatch, tmp_path, candidate_times: dict[str, float]):
    """Run the coordinator with fake revisions whose baseline times are 10 us."""
    suite = Path("tokenspeed-kernel/benchmarks/amd/gfx950.json")
    calls: list[tuple[str, str, list[str] | None]] = []

    def add_worktree(repo, path, revision):
        del repo, revision
        (path / suite).parent.mkdir(parents=True)
        (path / suite).touch()

    def run_revision(checkout, python, **kwargs):
        del python
        case_ids = kwargs["case_ids"]
        calls.append((checkout.name, kwargs["output_path"].name, case_ids))
        times = (
            candidate_times
            if checkout.name == "candidate"
            else dict.fromkeys(candidate_times, 10.0)
        )
        return _run(
            kwargs["revision"],
            [
                _case(time, case_id=case_id)
                for case_id, time in times.items()
                if case_ids is None or case_id in case_ids
            ],
        )

    monkeypatch.setattr(benchmark_ci, "_add_worktree", add_worktree)
    monkeypatch.setattr(benchmark_ci, "_remove_worktree", lambda *args: None)
    monkeypatch.setattr(benchmark_ci, "_run_revision", run_revision)
    args = SimpleNamespace(
        repo=tmp_path,
        output_dir=tmp_path / "output",
        base_ref=BASE_SHA,
        candidate_ref=CANDIDATE_SHA,
        suite=suite,
        measurement_rounds=3,
        work_dir=None,
        environment_mode="current",
        repository="lightseekorg/tokenspeed",
        pull_request_number=123,
        github_run_id=456,
        github_run_attempt=1,
        merge_sha=None,
    )
    report = benchmark_ci.orchestrate(
        args, revisions=(TARGET_SHA, BASE_SHA, CANDIDATE_SHA)
    )
    return report, calls


def test_orchestrate_runs_each_revision_once(monkeypatch, tmp_path):
    report, calls = _orchestrate(monkeypatch, tmp_path, {"steady": 10.0})

    assert report["comparisons"][0]["classification"] == "within_budget"
    assert calls == [
        ("base", "base.json", None),
        ("candidate", "candidate.json", None),
    ]


def test_orchestrate_remeasures_flagged_cases_in_alternating_order(
    monkeypatch, tmp_path
):
    report, calls = _orchestrate(
        monkeypatch, tmp_path, {"slower": 12.0, "steady": 10.0}
    )

    classifications = {
        item["id"]: item["classification"] for item in report["comparisons"]
    }
    assert classifications == {"slower": "regression", "steady": "within_budget"}
    assert calls == [
        ("base", "base.json", None),
        ("candidate", "candidate.json", None),
        ("candidate", "candidate-round2.json", ["slower"]),
        ("base", "base-round2.json", ["slower"]),
        ("base", "base-round3.json", ["slower"]),
        ("candidate", "candidate-round3.json", ["slower"]),
    ]


def test_run_revision_selects_exact_case_ids(monkeypatch, tmp_path):
    commands: list[list[str]] = []
    monkeypatch.setattr(
        benchmark_ci,
        "_run_logged",
        lambda command, **kwargs: commands.append(list(command)),
    )
    monkeypatch.setattr(benchmark_ci, "_load_json", lambda path: {})

    benchmark_ci._run_revision(
        tmp_path,
        Path("python"),
        suite_relative=Path("suite.json"),
        revision=CANDIDATE_SHA,
        output_path=tmp_path / "out.json",
        log_path=tmp_path / "log",
        cache_dir=tmp_path / "cache",
        case_ids=["kimi_k3.gemm.mm/m1-n7168+x_0"],
    )

    command = commands[0]
    assert command[command.index("--case-filter") + 1] == (
        r"^kimi_k3\.gemm\.mm/m1\-n7168\+x_0$"
    )


def test_measurement_rounds_must_be_odd():
    arguments = ["--base-ref", "a", "--candidate-ref", "b", "--output-dir", "out"]

    args = benchmark_ci._parse_args([*arguments, "--measurement-rounds", "3"])
    assert args.measurement_rounds == 3
    with pytest.raises(SystemExit):
        benchmark_ci._parse_args([*arguments, "--measurement-rounds", "2"])


def test_revision_environment_inherits_and_pins_prepared_rocm(monkeypatch, tmp_path):
    checkout = tmp_path / "checkout"
    requirements = checkout / "tokenspeed-kernel/python/requirements/rocm.txt"
    requirements.parent.mkdir(parents=True)
    requirements.write_text("torch\nnumpy\n", encoding="utf-8")
    inherited = tmp_path / "prepared/site-packages"
    inherited.mkdir(parents=True)
    environment_dir = tmp_path / "revision-venv"
    calls: list[list[str]] = []

    def run_logged(command, **kwargs):
        del kwargs
        calls.append(list(command))
        if command[1:3] == ["-m", "venv"]:
            (environment_dir / "bin").mkdir(parents=True)
            (environment_dir / "bin/python").touch()
            (environment_dir / "lib/python3.13/site-packages").mkdir(parents=True)

    monkeypatch.setattr(benchmark_ci, "_run_logged", run_logged)
    monkeypatch.setattr(benchmark_ci.sys, "path", [str(inherited)])
    monkeypatch.setattr(
        benchmark_ci.importlib.metadata, "version", lambda package: "2.13.0+rocm7.2"
    )

    python = _prepare_python_environment(
        checkout, environment_dir, tmp_path / "setup.log", "amd"
    )

    assert python == environment_dir / "bin/python"
    overlay = environment_dir / (
        "lib/python3.13/site-packages/tokenspeed-benchmark-base.pth"
    )
    assert overlay.read_text(encoding="utf-8") == f"{inherited.resolve()}\n"
    constraint = environment_dir / "benchmark-constraints.txt"
    assert constraint.read_text(encoding="utf-8") == "torch==2.13.0+rocm7.2\n"
    pip_call = next(command for command in calls if "pip" in command)
    assert pip_call[pip_call.index("--constraint") + 1] == str(constraint)
    assert sum("torch.cuda.is_available" in " ".join(command) for command in calls) == 2


# vendor: (suite, arch, kernel requirements, torch runtime version, runtime name)
_VENDOR_SUITES = {
    "amd": (
        "tokenspeed-kernel/benchmarks/amd/gfx950.json",
        "9.5",
        "rocm.txt",
        "torch.version.hip",
        "ROCm",
    ),
    "nvidia": (
        "tokenspeed-kernel/benchmarks/nvidia/sm100.json",
        "10.0",
        "cuda.txt",
        "torch.version.cuda",
        "CUDA",
    ),
}
_REQUIREMENTS_DIR = "tokenspeed-kernel/python/requirements"


def _suite_repository(
    repo: Path, suite: str, environment: dict, *, with_requirements: bool
) -> Path:
    """Commit a suite twice so that HEAD~1 and HEAD are base and candidate."""
    files = {suite: json.dumps({"environment": environment})}
    if with_requirements:
        # Both vendors' files exist, so the suite alone decides which is used.
        files[f"{_REQUIREMENTS_DIR}/rocm.txt"] = "torch\n"
        files[f"{_REQUIREMENTS_DIR}/cuda.txt"] = "torch\n"
    for name, content in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(content, encoding="utf-8")
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    identity += ["-c", "commit.gpgsign=false"]
    for arguments in (
        ["init", "--quiet"],
        ["add", "--all"],
        [*identity, "commit", "--quiet", "--message", "base"],
        [*identity, "commit", "--quiet", "--allow-empty", "--message", "candidate"],
    ):
        subprocess.run(["git", *arguments], cwd=repo, check=True)
    return repo


def _main(monkeypatch, tmp_path, repo: Path, suite: str, environment: dict):
    """Run the coordinator on real worktrees, faking only the child processes."""
    calls: list[tuple[list[str], Path, dict | None]] = []

    def run_logged(command, *, cwd, log_path, env=None, attempts=1):
        del log_path, attempts
        command = list(command)
        calls.append((command, cwd, env))
        if command[1:3] == ["-m", "venv"]:
            (Path(command[-1]) / "lib/python3/site-packages").mkdir(parents=True)
        elif "--output" in command:
            run = _run(command[command.index("--revision") + 1], [_case(10.0)])
            run["environment"].update(environment)
            output_path = Path(command[command.index("--output") + 1])
            output_path.write_text(json.dumps(run), encoding="utf-8")

    monkeypatch.setattr(benchmark_ci, "_run_logged", run_logged)
    monkeypatch.setattr(
        benchmark_ci.importlib.metadata, "version", lambda package: "2.14.0"
    )
    output_dir = tmp_path / "output"
    arguments = ["--repo", str(repo), "--base-ref", "HEAD~1", "--candidate-ref", "HEAD"]
    arguments += ["--suite", suite, "--output-dir", str(output_dir)]
    arguments += ["--measurement-rounds", "1", "--work-dir", str(tmp_path / "work")]
    status = benchmark_ci.main(arguments)
    summary = (output_dir / "summary.md").read_text(encoding="utf-8")
    report = json.loads((output_dir / "comparison.json").read_text(encoding="utf-8"))
    return status, summary, report, calls


@pytest.mark.parametrize("vendor", ["amd", "nvidia"])
def test_main_sets_up_both_revisions_for_the_suite_vendor(
    monkeypatch, tmp_path, vendor
):
    suite, arch, requirements_name, runtime_version, _ = _VENDOR_SUITES[vendor]
    environment = {"vendor": vendor, "arch": arch}
    repo = _suite_repository(
        tmp_path / "repo", suite, environment, with_requirements=True
    )

    status, summary, report, calls = _main(
        monkeypatch, tmp_path, repo, suite, environment
    )

    assert status == 0
    assert report["comparisons"][0]["classification"] == "within_budget"
    assert summary.startswith(f"# {vendor.upper()} kernel benchmark comparison\n")
    requirement_installs = [
        (command, cwd) for command, cwd, _ in calls if "-r" in command
    ]
    assert [cwd.name for _, cwd in requirement_installs] == ["candidate", "base"]
    for command, cwd in requirement_installs:
        assert command[command.index("-r") + 1] == str(
            cwd / _REQUIREMENTS_DIR / requirements_name
        )
    native_builds = [(command, cwd) for command, cwd, _ in calls if "-e" in command]
    if vendor == "nvidia":
        assert [cwd.name for _, cwd in native_builds] == ["candidate", "base"]
        for command, cwd in native_builds:
            assert "--no-build-isolation" in command
            assert command[command.index("--constraint") + 1] == str(
                cwd.parent / f"{cwd.name}-venv/benchmark-constraints.txt"
            )
            assert command[command.index("-e") + 1] == str(
                cwd / "tokenspeed-kernel/python"
            )
    else:
        assert native_builds == []
    probes = [command[2] for command, _, _ in calls if command[1] == "-c"]
    assert len(probes) == 4  # before and after each revision's install
    for probe in probes:
        assert "assert torch.cuda.is_available(); " in probe
        assert f"assert {runtime_version}; " in probe
        assert probe.count("torch.version.") == 2
    base_env, candidate_env = (
        env for command, _, env in calls if "--output" in command
    )
    for name in ("TRITON_CACHE_DIR", "CUTE_DSL_CACHE_DIR"):
        assert base_env[name] != candidate_env[name]


@pytest.mark.parametrize("vendor", ["amd", "nvidia"])
def test_main_names_the_vendor_when_revision_setup_fails(monkeypatch, tmp_path, vendor):
    suite, arch, requirements_name, _, runtime = _VENDOR_SUITES[vendor]
    environment = {"vendor": vendor, "arch": arch}
    repo = _suite_repository(
        tmp_path / "repo", suite, environment, with_requirements=False
    )

    status, summary, report, _ = _main(monkeypatch, tmp_path, repo, suite, environment)

    assert status == 2
    assert summary.startswith(f"# {vendor.upper()} kernel benchmark comparison\n")
    detail = report["comparisons"][0]["detail"]
    assert f"{runtime} requirements are missing" in detail
    assert requirements_name in detail


@pytest.mark.parametrize(
    ("suite", "environment", "error"),
    [
        ("missing.json", None, "candidate revision must contain the benchmark suite"),
        ("suite.json", {"vendor": "ascend", "arch": "9.1"}, "unsupported vendor"),
        ("suite.json", {"arch": "10.0"}, "Invalid benchmark suite suite.json"),
    ],
)
def test_main_rejects_a_suite_without_a_supported_vendor(
    monkeypatch, tmp_path, suite, environment, error
):
    repo = _suite_repository(
        tmp_path / "repo", "suite.json", environment or {}, with_requirements=True
    )

    status, summary, report, calls = _main(monkeypatch, tmp_path, repo, suite, {})

    assert status == 2
    assert summary.startswith("# Kernel benchmark comparison\n")
    assert error in report["comparisons"][0]["detail"]
    assert calls == []


def test_worker_environment_isolates_jit_caches_per_revision(monkeypatch, tmp_path):
    for name in ("TRITON_CACHE_DIR", "CUTE_DSL_CACHE_DIR"):
        monkeypatch.setenv(name, str(tmp_path / "inherited"))

    environments = {
        side: benchmark_ci._worker_environment(
            tmp_path / side, tmp_path / f"{side}-cache"
        )
        for side in ("base", "candidate")
    }

    directories = {
        (side, name): Path(environment[name])
        for side, environment in environments.items()
        for name in ("TRITON_CACHE_DIR", "CUTE_DSL_CACHE_DIR")
    }
    assert len(set(directories.values())) == 4
    for (side, _), directory in directories.items():
        assert directory.parent == tmp_path / f"{side}-cache"
        assert directory.is_dir()


def test_shared_task_runner_preserves_paired_benchmark_outputs():
    path = REPO_ROOT / ".github/actions/run-arc/action.yml"
    action = yaml.safe_load(path.read_text(encoding="utf-8"))
    inputs = action["inputs"]
    steps = action["runs"]["steps"]
    setup = next(step for step in steps if step.get("name") == "Set work directory")

    for name, environment_name in (
        ("comparison-base-ref", "BASE_REF"),
        ("comparison-candidate-ref", "CANDIDATE_REF"),
    ):
        assert name in inputs
        assert setup["env"][environment_name] == f"${{{{ inputs.{name} }}}}"
    assert "github.event.pull_request.number" in setup["env"]["PR_NUMBER"]
    assert "github.sha" in setup["env"]["MERGE_SHA"]

    checkout = next(step for step in steps if step.get("name") == "Checkout code")
    assert checkout["with"]["fetch-depth"] == (
        "${{ inputs.workflow-stage == 'kernel-benchmark' && '0' || '1' }}"
    )
    assert checkout["with"]["persist-credentials"] == (
        "${{ inputs.workflow-stage != 'kernel-benchmark' }}"
    )

    upload = next(step for step in steps if step.get("name") == "Upload task result")
    assert ".ci-artifacts/result.json" in upload["with"]["path"]
    assert ".ci-artifacts/published/" in upload["with"]["path"]
    assert upload["with"]["include-hidden-files"] is True

    assert not (REPO_ROOT / ".github/workflows/kernel-benchmark-amd.yml").exists()

    cancel_workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/cancel-pr-tests-on-close.yml").read_text(
            encoding="utf-8"
        )
    )
    groups = {
        item["group"]
        for item in cancel_workflow["jobs"]["cancel"]["strategy"]["matrix"]["include"]
    }
    assert "kernel-benchmark-amd" not in groups
