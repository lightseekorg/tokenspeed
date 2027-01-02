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

"""Run and compare registration-level kernel benchmarks across two revisions."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

COMPARISON_SCHEMA_VERSION = 1
RUN_SCHEMA_VERSION = 1

CLASSIFICATIONS = (
    "regression",
    "improvement",
    "within_budget",
    "inconclusive",
    "added",
    "missing",
    "changed",
    "invalid",
)

_TIMER_FIELDS = (
    "eager_warmup_iterations",
    "replay_warmup_iterations",
    "measurement_blocks",
)
_SUITE_TIMER_FIELDS = (
    "eager_warmup_iterations",
    "replay_warmup_iterations",
    "_sample_contract",
)


@dataclass(frozen=True)
class _VendorSetup:
    """How to prepare and check a revision's environment for one GPU vendor."""

    label: str  # vendor name in the summary title
    runtime: str  # torch GPU runtime, named in errors
    requirements: Path  # kernel requirements, relative to a checkout
    torch_version_field: str  # torch.version field only this runtime's build sets


# Keyed by the suite's ``environment.vendor``.
_VENDOR_SETUPS = {
    "amd": _VendorSetup(
        label="AMD",
        runtime="ROCm",
        requirements=Path("tokenspeed-kernel/python/requirements/rocm.txt"),
        torch_version_field="hip",
    ),
    "nvidia": _VendorSetup(
        label="NVIDIA",
        runtime="CUDA",
        requirements=Path("tokenspeed-kernel/python/requirements/cuda.txt"),
        torch_version_field="cuda",
    ),
}


class CoordinatorError(RuntimeError):
    """A failure to produce a valid two-revision benchmark comparison."""


def _load_json(path: Path) -> Any:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CoordinatorError(f"Invalid benchmark result {path}: {exc}") from exc
    return value


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def _write_json(path: Path, value: object) -> None:
    _atomic_write(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def validate_run_document(
    value: object,
    *,
    expected_revision: str | None = None,
) -> dict[str, Any]:
    """Check the revision-local facts needed for a meaningful comparison.

    The worker guarantees the shape of each result; this only checks what the
    coordinator itself keys on.
    """

    try:
        run = dict(value)
        if run["schema_version"] != RUN_SCHEMA_VERSION:
            raise CoordinatorError(
                f"benchmark run schema version must be {RUN_SCHEMA_VERSION}"
            )
        if expected_revision is not None and run["revision"] != expected_revision:
            raise CoordinatorError(
                f"benchmark run revision {run['revision']} does not match "
                f"{expected_revision}"
            )
        raw_timer = run["timer"]
        timer = {field: raw_timer[field] for field in _TIMER_FIELDS}
        legacy_calls = raw_timer.get("calls_per_graph")
        timer["_sample_contract"] = (
            "single_operation_graph_replay"
            if legacy_calls in (None, 1)
            else f"legacy_{legacy_calls}_operation_graph_replay"
        )
        environment = {
            field: run["environment"][field]
            for field in ("vendor", "arch", "device_name")
        }
        cases = run["cases"]
        if not cases:
            raise CoordinatorError("benchmark run has no cases")

        seen: set[str] = set()
        for case in cases:
            case_id = case["id"]
            if not isinstance(case_id, str) or not case_id or case_id in seen:
                raise CoordinatorError(f"invalid or duplicate benchmark id {case_id!r}")
            seen.add(case_id)

        run["timer"] = timer
        run["environment"] = environment
        return run
    except CoordinatorError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise CoordinatorError(f"malformed benchmark run: {exc}") from exc


def _empty_comparison(case_id: str, classification: str, detail: str) -> dict[str, Any]:
    return {
        "id": case_id,
        "classification": classification,
        "base_median_us": None,
        "candidate_median_us": None,
        "delta_us": None,
        "delta_percent": None,
        "rounds": None,
        "detail": detail,
    }


def _result_median(case: Mapping[str, Any]) -> float | None:
    result = case.get("result")
    if not isinstance(result, dict) or result.get("status") != "success":
        return None
    return float(statistics.median(result["samples_us"]))


def _round_measurement(
    base_result: Mapping[str, Any],
    candidate_result: Mapping[str, Any],
) -> dict[str, float]:
    base_median = float(statistics.median(base_result["samples_us"]))
    candidate_median = float(statistics.median(candidate_result["samples_us"]))
    return {
        "base_median_us": base_median,
        "candidate_median_us": candidate_median,
        "delta_us": candidate_median - base_median,
        "delta_percent": (candidate_median / base_median - 1.0) * 100.0,
    }


def _classify(policy: Mapping[str, Any], measurement: Mapping[str, float]) -> str:
    delta_relative = (
        measurement["candidate_median_us"] / measurement["base_median_us"] - 1.0
    )
    delta_us = measurement["delta_us"]
    if (
        delta_relative > policy["max_regression_relative"]
        and delta_us > policy["max_regression_absolute_us"]
    ):
        return "regression"
    if (
        delta_relative < -policy["max_regression_relative"]
        and delta_us < -policy["max_regression_absolute_us"]
    ):
        return "improvement"
    return "within_budget"


_CLASSIFICATION_DETAILS = {
    "regression": "slowdown exceeds both the relative and absolute budgets",
    "improvement": "speedup exceeds both the relative and absolute budgets",
    "within_budget": "change does not exceed both regression budgets",
}


def _measurement_comparison(
    case_id: str,
    base_case: Mapping[str, Any],
    candidate_case: Mapping[str, Any],
    confirmation_cases: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
) -> dict[str, Any]:
    base_result = base_case["result"]
    candidate_result = candidate_case["result"]
    policy = base_case["policy"]
    candidate_policy = candidate_case["policy"]

    if candidate_result.get("status") != "success":
        return _empty_comparison(
            case_id,
            "invalid",
            f"candidate benchmark returned {candidate_result.get('status', 'unknown')}",
        )
    base_status = base_result.get("status", "unknown")
    if base_status != "success":
        if base_status in {
            "not_applicable",
            "registration_missing",
            "invalid_case",
            "setup_failure",
            "capture_failure",
            "execution_failure",
            "correctness_failure",
        }:
            comparison = _empty_comparison(
                case_id,
                "inconclusive",
                f"baseline benchmark returned {base_status}; candidate succeeded, "
                "but no successful baseline measurement is available",
            )
            comparison["candidate_median_us"] = _result_median(candidate_case)
            return comparison
        return _empty_comparison(
            case_id,
            "invalid",
            f"baseline benchmark returned {base_status}",
        )

    if any(
        base_result[field] != candidate_result[field]
        for field in ("timing_mode", "metric", "unit")
    ):
        return _empty_comparison(
            case_id,
            "invalid",
            "timing result formats differ between revisions",
        )

    for number, (round_base, round_candidate) in enumerate(confirmation_cases, 2):
        for side, round_case in (
            ("baseline", round_base),
            ("candidate", round_candidate),
        ):
            status = round_case["result"].get("status", "unknown")
            if status != "success":
                return _empty_comparison(
                    case_id,
                    "invalid",
                    f"measurement round {number} {side} benchmark returned {status}",
                )

    rounds = [_round_measurement(base_result, candidate_result)] + [
        _round_measurement(round_base["result"], round_candidate["result"])
        for round_base, round_candidate in confirmation_cases
    ]
    # Each round pairs fresh baseline and candidate processes, so a one-off
    # process-level shift moves only its own round. The round with the median
    # relative change decides; an odd round count makes it unique.
    verdict_round = sorted(rounds, key=lambda item: item["delta_percent"])[
        len(rounds) // 2
    ]
    classification = _classify(policy, verdict_round)
    detail = _CLASSIFICATION_DETAILS[classification]
    if len(rounds) > 1:
        first_classification = _classify(policy, rounds[0])
        round_classifications = {_classify(policy, item) for item in rounds}
        # Only rounds on opposite sides of the budgets void the median. The
        # width of the spread alone does not: noise grows with the change, so
        # a large regression measured in every round can still spread widely.
        if {"regression", "improvement"} <= round_classifications:
            low = min(item["delta_percent"] for item in rounds)
            high = max(item["delta_percent"] for item in rounds)
            classification = "inconclusive"
            detail = (
                f"changes across {len(rounds)} measurement rounds range from "
                f"{low:+.2f}% to {high:+.2f}%, both a regression and an "
                "improvement beyond the budgets"
            )
        elif classification != first_classification:
            detail = (
                f"the first round's {first_classification} did not reproduce; "
                f"median of {len(rounds)} measurement rounds: {detail}"
            )
        elif classification != "within_budget" and len(round_classifications) > 1:
            # Noise on a shared GPU comes in windows of minutes, so it can
            # move most rounds the same way. A real change moves every round.
            low = min(item["delta_percent"] for item in rounds)
            high = max(item["delta_percent"] for item in rounds)
            reproduced = sum(
                _classify(policy, item) == classification for item in rounds
            )
            detail = (
                f"{classification} in only {reproduced} of {len(rounds)} "
                f"measurement rounds (changes from {low:+.2f}% to {high:+.2f}%)"
            )
            classification = "inconclusive"
        else:
            detail = f"median of {len(rounds)} measurement rounds: {detail}"

    if base_result["registration_name"] != candidate_result["registration_name"]:
        detail += (
            "; selected registration changed from "
            f"{base_result['registration_name']} to "
            f"{candidate_result['registration_name']}"
        )
    if policy != candidate_policy:
        detail += "; candidate policy changed, so the baseline policy was used"

    return {
        "id": case_id,
        "classification": classification,
        **verdict_round,
        "rounds": rounds,
        "detail": detail,
    }


def _case_map(run: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(case["id"]): case for case in run["cases"]}


def _case_succeeded(case: Mapping[str, Any]) -> bool:
    result = case.get("result")
    return isinstance(result, dict) and result.get("status") == "success"


def compare_runs(
    base_run: Mapping[str, Any] | None,
    candidate_run: Mapping[str, Any],
    *,
    repository: str,
    pull_request_number: int | None,
    github_run_id: int | None,
    github_run_attempt: int | None,
    target_sha: str,
    merge_base_sha: str,
    candidate_sha: str,
    merge_sha: str | None,
    confirmation_rounds: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    bootstrap_reason: str | None = None,
) -> dict[str, Any]:
    """Compare one merge-base run with one candidate run.

    ``confirmation_rounds`` holds later (baseline, candidate) run pairs that
    re-measured a subset of cases. Each case present in them is judged on all
    its rounds instead of on the first pair alone.
    """

    candidate = validate_run_document(candidate_run, expected_revision=candidate_sha)
    base = (
        validate_run_document(base_run, expected_revision=merge_base_sha)
        if base_run is not None
        else None
    )
    confirmations = [
        (
            validate_run_document(base_round, expected_revision=merge_base_sha),
            validate_run_document(candidate_round, expected_revision=candidate_sha),
        )
        for base_round, candidate_round in confirmation_rounds
    ]
    if confirmations and base is None:
        raise CoordinatorError("measurement rounds require a baseline run")
    if len(confirmations) % 2:
        raise CoordinatorError("the total number of measurement rounds must be odd")
    for base_round, candidate_round in confirmations:
        if (
            base_round["environment"] != base["environment"]
            or candidate_round["environment"] != candidate["environment"]
        ):
            raise CoordinatorError("measurement rounds ran on different hardware")
    confirmation_maps = [
        (_case_map(base_round), _case_map(candidate_round))
        for base_round, candidate_round in confirmations
    ]
    candidate_cases = _case_map(candidate)
    base_cases = _case_map(base) if base is not None else {}
    comparisons: list[dict[str, Any]] = []

    if base is None:
        reason = (
            bootstrap_reason or "the baseline does not contain this benchmark suite"
        )
        for case_id, candidate_case in candidate_cases.items():
            if _case_succeeded(candidate_case):
                comparison = _empty_comparison(
                    case_id, "added", f"{reason}; not compared"
                )
                comparison["candidate_median_us"] = _result_median(candidate_case)
            else:
                comparison = _empty_comparison(
                    case_id,
                    "invalid",
                    "candidate benchmark returned "
                    f"{candidate_case['result'].get('status', 'unknown')}",
                )
            comparisons.append(comparison)
    else:
        if base["suite_id"] != candidate["suite_id"]:
            raise CoordinatorError(
                "baseline and candidate suite_id values do not match: "
                f"{base['suite_id']!r} != {candidate['suite_id']!r}"
            )

        environments_match = base["environment"] == candidate["environment"]
        suite_timers_match = all(
            base["timer"][field] == candidate["timer"][field]
            for field in _SUITE_TIMER_FIELDS
        )

        for case_id in sorted(candidate_cases.keys() | base_cases.keys()):
            base_case = base_cases.get(case_id)
            candidate_case = candidate_cases.get(case_id)
            if base_case is None:
                assert candidate_case is not None
                classification = (
                    "added" if _case_succeeded(candidate_case) else "invalid"
                )
                detail = (
                    "new candidate benchmark; no baseline entry"
                    if classification == "added"
                    else "new candidate benchmark did not complete successfully"
                )
                comparison = _empty_comparison(case_id, classification, detail)
                comparison["candidate_median_us"] = _result_median(candidate_case)
                comparisons.append(comparison)
                continue
            if candidate_case is None:
                comparison = _empty_comparison(
                    case_id,
                    "missing",
                    "baseline benchmark is absent from the candidate suite",
                )
                comparison["base_median_us"] = _result_median(base_case)
                comparisons.append(comparison)
                continue
            # The epoch separates performance-relevant operation semantics
            # that intentionally retain the same stable case identity.
            if (
                base_case["comparison_epoch"] != candidate_case["comparison_epoch"]
                or base_case["definition"] != candidate_case["definition"]
                or not suite_timers_match
            ):
                classification = (
                    "changed" if _case_succeeded(candidate_case) else "invalid"
                )
                detail = (
                    "comparison epoch, benchmark definition, or timing "
                    "configuration changed; "
                    "measurements were not compared"
                    if classification == "changed"
                    else "changed candidate benchmark did not complete successfully"
                )
                comparison = _empty_comparison(case_id, classification, detail)
                comparison["base_median_us"] = _result_median(base_case)
                comparison["candidate_median_us"] = _result_median(candidate_case)
                comparisons.append(comparison)
                continue
            if not environments_match:
                comparisons.append(
                    _empty_comparison(
                        case_id,
                        "invalid",
                        "baseline and candidate hardware environments differ",
                    )
                )
                continue
            confirmation_cases = [
                (base_map[case_id], candidate_map[case_id])
                for base_map, candidate_map in confirmation_maps
                if case_id in base_map and case_id in candidate_map
            ]
            if confirmation_cases and len(confirmation_cases) != len(confirmation_maps):
                raise CoordinatorError(
                    f"{case_id} is missing from some measurement rounds"
                )
            comparisons.append(
                _measurement_comparison(
                    case_id, base_case, candidate_case, confirmation_cases
                )
            )

    for comparison in comparisons:
        case_id = comparison["id"]
        base_case = base_cases.get(case_id)
        candidate_case = candidate_cases.get(case_id)
        comparison["base_profile"] = (
            base_case.get("profile") if base_case is not None else None
        )
        comparison["candidate_profile"] = (
            candidate_case.get("profile") if candidate_case is not None else None
        )

    return {
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "suite_id": candidate["suite_id"],
        "repository": repository,
        "pull_request_number": pull_request_number,
        "github_run_id": github_run_id,
        "github_run_attempt": github_run_attempt,
        "target_sha": target_sha,
        "merge_base_sha": merge_base_sha,
        "candidate_sha": candidate_sha,
        "merge_sha": merge_sha,
        "comparisons": comparisons,
    }


def _comparison_counts(report: Mapping[str, Any]) -> dict[str, int]:
    counts = {classification: 0 for classification in CLASSIFICATIONS}
    for comparison in report.get("comparisons", []):
        classification = comparison.get("classification")
        if classification in counts:
            counts[classification] += 1
    return counts


def _comparison_status(report: Mapping[str, Any]) -> str:
    counts = _comparison_counts(report)
    if counts["invalid"]:
        return "invalid"
    if counts["regression"]:
        return "regression"
    if counts["added"] and sum(counts.values()) == counts["added"]:
        return "bootstrap"
    comparable = sum(
        counts[classification]
        for classification in (
            "regression",
            "improvement",
            "within_budget",
            "inconclusive",
        )
    )
    if (
        counts["inconclusive"]
        or counts["changed"]
        or counts["missing"]
        or not comparable
    ):
        return "inconclusive"
    return "passed"


def _summary_text(status: str, counts: Mapping[str, int]) -> str:
    if status == "invalid":
        return "The required benchmark comparison was invalid."
    if status == "regression":
        return f"Detected {counts['regression']} performance regression(s)."
    if status == "bootstrap":
        return "Candidate smoke benchmarks succeeded; no baseline suite was available."
    if status == "inconclusive":
        return "No regressions found; some benchmarks could not be compared."
    return "No kernel performance regressions were found."


def comparison_exit_code(report: Mapping[str, Any]) -> int:
    status = _comparison_status(report)
    if status in {"passed", "bootstrap", "inconclusive"}:
        return 0
    if status == "regression":
        return 1
    return 2


def render_summary(report: Mapping[str, Any], *, vendor: str | None = "amd") -> str:
    """Render a bounded GitHub job summary from a comparison report.

    ``vendor`` is the suite's ``environment.vendor``, or ``None`` when the run
    failed before the suite could be read. The default preserves the AMD title
    used before NVIDIA support was added.
    """

    status = _comparison_status(report)
    counts = _comparison_counts(report)
    status_labels = {
        "passed": "Passed",
        "regression": "Regression detected",
        "bootstrap": "Bootstrap run",
        "inconclusive": "Inconclusive",
        "invalid": "Invalid comparison",
    }
    title = "Kernel benchmark comparison"
    if vendor is not None:
        title = f"{_VENDOR_SETUPS[vendor].label} kernel benchmark comparison"
    lines = [
        f"# {title}",
        "",
        f"**{status_labels[status]}:** {_summary_text(status, counts)}",
        "",
        f"- Target branch head: `{str(report['target_sha'])[:12]}`",
        f"- Merge base: `{str(report['merge_base_sha'])[:12]}`",
        f"- Candidate: `{str(report['candidate_sha'])[:12]}`",
        f"- Suite: `{report['suite_id']}`",
        "",
        "| Benchmark | Result | Base (us) | Candidate (us) | Change |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    comparisons = list(report.get("comparisons", []))
    priority = {
        "regression": 0,
        "invalid": 1,
        "missing": 2,
        "inconclusive": 3,
        "improvement": 4,
        "changed": 5,
        "added": 6,
        "within_budget": 7,
    }
    comparisons.sort(
        key=lambda item: (priority.get(item["classification"], 99), item["id"])
    )
    for item in comparisons[:50]:
        lines.append(
            f"| `{item['id']}` | {item['classification']} | "
            f"{_format_number(item.get('base_median_us'))} | "
            f"{_format_number(item.get('candidate_median_us'))} | "
            f"{_format_percent(item.get('delta_percent'))} |"
        )
    if len(comparisons) > 50:
        lines.extend(
            ["", f"{len(comparisons) - 50} additional results are in the artifact."]
        )
    lines.extend(
        [
            "",
            (
                "Comparisons require matching comparison epochs, benchmark "
                "definitions, timing settings, and hardware. The merge-base "
                "policy supplies the regression budgets. Benchmarks outside "
                "their budgets in the first round are re-measured in fresh "
                "processes and must stay outside them in every round."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def _format_number(value: object) -> str:
    return "-" if value is None else f"{float(value):.3f}"


def _format_percent(value: object) -> str:
    return "-" if value is None else f"{float(value):+.2f}%"


def _git(repo: Path, *args: str) -> str:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        message = (exc.stderr or exc.stdout or str(exc)).strip()
        raise CoordinatorError(f"git {' '.join(args)} failed: {message}") from exc
    return completed.stdout.strip()


def resolve_revisions(
    repo: Path, base_ref: str, candidate_ref: str
) -> tuple[str, str, str]:
    target_sha = _git(
        repo,
        "rev-parse",
        "--verify",
        "--end-of-options",
        f"{base_ref}^{{commit}}",
    )
    candidate_sha = _git(
        repo,
        "rev-parse",
        "--verify",
        "--end-of-options",
        f"{candidate_ref}^{{commit}}",
    )
    merge_base_sha = _git(repo, "merge-base", target_sha, candidate_sha)
    return target_sha, merge_base_sha, candidate_sha


def _run_logged(
    command: Sequence[str],
    *,
    cwd: Path,
    log_path: Path,
    env: Mapping[str, str] | None = None,
    attempts: int = 1,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    for attempt in range(1, attempts + 1):
        completed = subprocess.run(
            list(command),
            cwd=cwd,
            env=dict(env) if env is not None else None,
            check=False,
            capture_output=True,
            text=True,
        )
        transcript = (
            f"attempt {attempt}/{attempts}\n"
            f"command: {' '.join(command)}\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}\n"
        )
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(transcript)
        if completed.returncode == 0:
            return
        failures.append(
            (completed.stderr or completed.stdout or f"exit {completed.returncode}")[
                -2000:
            ]
        )
    raise CoordinatorError(
        f"Command failed after {attempts} attempt(s); see {log_path}: "
        + failures[-1].strip()
    )


def _prepare_python_environment(
    checkout: Path,
    environment_dir: Path,
    log_path: Path,
    vendor: str,
) -> Path:
    setup = _VENDOR_SETUPS[vendor]
    _run_logged(
        [sys.executable, "-m", "venv", "--system-site-packages", str(environment_dir)],
        cwd=checkout,
        log_path=log_path,
    )
    python = environment_dir / "bin" / "python"
    site_directories = list((environment_dir / "lib").glob("python*/site-packages"))
    if len(site_directories) != 1:
        raise CoordinatorError(
            f"Cannot locate the Python package directory in {environment_dir}"
        )
    inherited_packages: list[Path] = []
    for entry in sys.path:
        if not entry:
            continue
        path = Path(entry).resolve()
        if path.is_dir() and any(
            part in {"site-packages", "dist-packages"} for part in path.parts
        ):
            inherited_packages.append(path)
    inherited_packages = list(dict.fromkeys(inherited_packages))
    if not inherited_packages:
        raise CoordinatorError("The prepared Python environment has no package paths")
    overlay = site_directories[0] / "tokenspeed-benchmark-base.pth"
    _atomic_write(
        overlay,
        "".join(f"{path}\n" for path in inherited_packages),
    )
    try:
        torch_version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError as exc:
        raise CoordinatorError(
            "The prepared Python environment does not contain PyTorch"
        ) from exc
    constraint = environment_dir / "benchmark-constraints.txt"
    _atomic_write(constraint, f"torch=={torch_version}\n")
    # A ROCm build of torch sets only torch.version.hip and a CUDA build only
    # torch.version.cuda, so the field tells the two apart.
    torch_runtime_version = f"torch.version.{setup.torch_version_field}"
    torch_probe = [
        str(python),
        "-c",
        (
            "import torch; "
            "assert torch.cuda.is_available(); "
            f"assert {torch_runtime_version}; "
            f"print(torch.__version__, {torch_runtime_version})"
        ),
    ]
    _run_logged(torch_probe, cwd=checkout, log_path=log_path)
    requirements = checkout / setup.requirements
    if not requirements.is_file():
        raise CoordinatorError(
            f"{setup.runtime} requirements are missing: {requirements}"
        )
    _run_logged(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-input",
            "--constraint",
            str(constraint),
            "-r",
            str(requirements),
        ],
        cwd=checkout,
        log_path=log_path,
        attempts=3,
    )
    if vendor == "nvidia":
        # The worker imports the revision's source tree, so its native modules
        # must be built inside that checkout rather than only in the outer one.
        _run_logged(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-input",
                "--no-build-isolation",
                "--constraint",
                str(constraint),
                "-e",
                str(checkout / "tokenspeed-kernel/python"),
            ],
            cwd=checkout,
            log_path=log_path,
            attempts=3,
        )
    _run_logged(torch_probe, cwd=checkout, log_path=log_path)
    return python


def _worker_environment(checkout: Path, cache_dir: Path) -> dict[str, str]:
    environment = dict(os.environ)
    for name in (
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
    ):
        environment.pop(name, None)
    environment["PYTHONPATH"] = os.pathsep.join(
        [
            str(checkout / "tokenspeed-kernel/python"),
            str(checkout / "tokenspeed-kernel-amd/python"),
        ]
    )
    environment["PYTHONNOUSERSITE"] = "1"
    environment["PYTHONHASHSEED"] = "0"
    environment["TRITON_CACHE_DIR"] = str(cache_dir / "triton")
    environment["CUTE_DSL_CACHE_DIR"] = str(cache_dir / "cute_dsl")
    environment["TORCH_EXTENSIONS_DIR"] = str(cache_dir / "torch-extensions")
    environment["XDG_CACHE_HOME"] = str(cache_dir / "xdg")
    for directory in (
        environment["TRITON_CACHE_DIR"],
        environment["CUTE_DSL_CACHE_DIR"],
        environment["TORCH_EXTENSIONS_DIR"],
        environment["XDG_CACHE_HOME"],
    ):
        Path(directory).mkdir(parents=True, exist_ok=True)
    return environment


def _run_revision(
    checkout: Path,
    python: Path,
    *,
    suite_relative: Path,
    revision: str,
    output_path: Path,
    log_path: Path,
    cache_dir: Path,
    case_ids: Sequence[str] | None,
) -> dict[str, Any]:
    """Run the suite at one checkout, or only ``case_ids`` when given."""

    suite = checkout / suite_relative
    command = [
        str(python),
        "-m",
        "tokenspeed_kernel.benchmark.ci",
        "--suite",
        str(suite),
        "--revision",
        revision,
        "--output",
        str(output_path),
    ]
    if case_ids is not None:
        for case_id in case_ids:
            command.extend(["--case-filter", f"^{re.escape(case_id)}$"])
    _run_logged(
        command,
        cwd=checkout,
        log_path=log_path,
        env=_worker_environment(checkout, cache_dir),
    )
    return _load_json(output_path)


def _add_worktree(repo: Path, path: Path, revision: str) -> None:
    _git(repo, "worktree", "add", "--detach", "--force", str(path), revision)


def _remove_worktree(repo: Path, path: Path) -> None:
    if path.exists():
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(path)],
            cwd=repo,
            check=False,
            capture_output=True,
            text=True,
        )


def _invalid_report(
    *,
    args: argparse.Namespace,
    target_sha: str,
    merge_base_sha: str,
    candidate_sha: str,
    error: BaseException,
) -> dict[str, Any]:
    case = _empty_comparison(
        "infrastructure",
        "invalid",
        f"{type(error).__name__}: {str(error)[:1000]}",
    )
    return {
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "suite_id": "unknown",
        "repository": args.repository,
        "pull_request_number": args.pull_request_number,
        "github_run_id": args.github_run_id,
        "github_run_attempt": args.github_run_attempt,
        "target_sha": target_sha,
        "merge_base_sha": merge_base_sha,
        "candidate_sha": candidate_sha,
        "merge_sha": args.merge_sha,
        "comparisons": [case],
    }


def _validate_suite_path(path: Path) -> Path:
    if path.is_absolute() or path == Path(".") or ".." in path.parts:
        raise CoordinatorError("suite must be a relative path within each checkout")
    return path


def _suite_vendor(repo: Path, candidate_sha: str, suite_relative: Path) -> str:
    """Return the ``environment.vendor`` of the suite at the candidate revision."""

    try:
        content = _git(repo, "show", f"{candidate_sha}:{suite_relative.as_posix()}")
    except CoordinatorError as exc:
        raise CoordinatorError(
            f"candidate revision must contain the benchmark suite: {exc}"
        ) from exc
    try:
        vendor = json.loads(content)["environment"]["vendor"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise CoordinatorError(
            f"Invalid benchmark suite {suite_relative}: {exc!r}"
        ) from exc
    if not isinstance(vendor, str) or vendor not in _VENDOR_SETUPS:
        raise CoordinatorError(
            f"benchmark suite {suite_relative} requires unsupported vendor "
            f"{vendor!r}; supported: {', '.join(_VENDOR_SETUPS)}"
        )
    return vendor


def _baseline_supports_suite(checkout: Path, suite_relative: Path) -> bool:
    return (checkout / suite_relative).is_file()


def orchestrate(
    args: argparse.Namespace,
    *,
    vendor: str = "amd",
    revisions: tuple[str, str, str] | None = None,
) -> dict[str, Any]:
    """Run both revisions; ``vendor`` selects their environment setup."""

    repo = args.repo.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    target_sha, merge_base_sha, candidate_sha = revisions or resolve_revisions(
        repo,
        args.base_ref,
        args.candidate_ref,
    )
    suite_relative = _validate_suite_path(args.suite)
    temporary_parent = args.work_dir.resolve() if args.work_dir else None
    if temporary_parent is not None:
        temporary_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="tokenspeed-kernel-benchmark-",
        dir=temporary_parent,
    ) as temporary_name:
        temporary = Path(temporary_name)
        base_checkout = temporary / "base"
        candidate_checkout = temporary / "candidate"
        _add_worktree(repo, base_checkout, merge_base_sha)
        try:
            _add_worktree(repo, candidate_checkout, candidate_sha)
            try:
                if not (candidate_checkout / suite_relative).is_file():
                    raise CoordinatorError(
                        "candidate revision must contain the benchmark suite"
                    )

                base_supported = _baseline_supports_suite(base_checkout, suite_relative)
                if args.environment_mode == "venv":
                    candidate_python = _prepare_python_environment(
                        candidate_checkout,
                        temporary / "candidate-venv",
                        output_dir / "candidate-setup.log",
                        vendor,
                    )
                    base_python = (
                        _prepare_python_environment(
                            base_checkout,
                            temporary / "base-venv",
                            output_dir / "base-setup.log",
                            vendor,
                        )
                        if base_supported
                        else None
                    )
                else:
                    candidate_python = Path(sys.executable)
                    base_python = Path(sys.executable) if base_supported else None

                sides = {
                    "base": (base_checkout, base_python, merge_base_sha),
                    "candidate": (candidate_checkout, candidate_python, candidate_sha),
                }

                def run_side(
                    side: str, output_name: str, case_ids: Sequence[str] | None
                ) -> dict[str, Any]:
                    checkout, python, revision = sides[side]
                    return _run_revision(
                        checkout,
                        python,
                        suite_relative=suite_relative,
                        revision=revision,
                        output_path=output_dir / output_name,
                        log_path=output_dir / f"{side}.log",
                        cache_dir=temporary / f"{side}-cache",
                        case_ids=case_ids,
                    )

                base_run = (
                    run_side("base", "base.json", None)
                    if base_python is not None
                    else None
                )
                candidate_run = run_side("candidate", "candidate.json", None)
                comparison_arguments = {
                    "repository": args.repository,
                    "pull_request_number": args.pull_request_number,
                    "github_run_id": args.github_run_id,
                    "github_run_attempt": args.github_run_attempt,
                    "target_sha": target_sha,
                    "merge_base_sha": merge_base_sha,
                    "candidate_sha": candidate_sha,
                    "merge_sha": args.merge_sha,
                    "bootstrap_reason": (
                        None
                        if base_supported
                        else "the merge base does not contain the benchmark suite"
                    ),
                }
                report = compare_runs(
                    base_run,
                    candidate_run,
                    confirmation_rounds=(),
                    **comparison_arguments,
                )
                flagged = [
                    comparison["id"]
                    for comparison in report["comparisons"]
                    if comparison["classification"] in {"regression", "improvement"}
                ]
                if not flagged or args.measurement_rounds == 1:
                    return report

                # Re-measure flagged cases in fresh processes. The first round
                # runs the baseline first; alternating the order afterwards
                # keeps slow drift in device state from favoring one side.
                confirmation_rounds = []
                for number in range(2, args.measurement_rounds + 1):
                    order = (
                        ("candidate", "base")
                        if number % 2 == 0
                        else ("base", "candidate")
                    )
                    round_runs = {
                        side: run_side(side, f"{side}-round{number}.json", flagged)
                        for side in order
                    }
                    confirmation_rounds.append(
                        (round_runs["base"], round_runs["candidate"])
                    )
                return compare_runs(
                    base_run,
                    candidate_run,
                    confirmation_rounds=confirmation_rounds,
                    **comparison_arguments,
                )
            finally:
                _remove_worktree(repo, candidate_checkout)
        finally:
            _remove_worktree(repo, base_checkout)


def _odd_round_count(value: str) -> int:
    count = int(value)
    if count < 1 or count % 2 == 0:
        raise argparse.ArgumentTypeError("must be a positive odd integer")
    return count


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--base-ref", required=True)
    parser.add_argument("--candidate-ref", required=True)
    parser.add_argument(
        "--suite",
        type=Path,
        default=Path("tokenspeed-kernel/benchmarks/amd/gfx950.json"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--measurement-rounds",
        type=_odd_round_count,
        required=True,
        help=(
            "Total baseline/candidate rounds for benchmarks the first round "
            "finds outside their budgets; odd so that a median round exists"
        ),
    )
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument(
        "--environment-mode",
        choices=("venv", "current"),
        default="venv",
        help="Use isolated virtual environments or the invoking Python environment",
    )
    parser.add_argument("--repository", default="")
    parser.add_argument("--pull-request-number", type=int)
    parser.add_argument("--github-run-id", type=int)
    parser.add_argument("--github-run-attempt", type=int)
    parser.add_argument("--merge-sha")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    target_sha = "0" * 40
    merge_base_sha = "0" * 40
    candidate_sha = "0" * 40
    vendor: str | None = None
    try:
        repo = args.repo.resolve()
        target_sha, merge_base_sha, candidate_sha = resolve_revisions(
            repo, args.base_ref, args.candidate_ref
        )
        # The suite's vendor selects how each revision's environment is set up.
        vendor = _suite_vendor(repo, candidate_sha, _validate_suite_path(args.suite))
        report = orchestrate(
            args,
            vendor=vendor,
            revisions=(target_sha, merge_base_sha, candidate_sha),
        )
    except Exception as exc:  # noqa: BLE001 - failures must become CI artifacts
        report = _invalid_report(
            args=args,
            target_sha=target_sha,
            merge_base_sha=merge_base_sha,
            candidate_sha=candidate_sha,
            error=exc,
        )
    summary = render_summary(report, vendor=vendor)
    _write_json(output_dir / "comparison.json", report)
    _atomic_write(output_dir / "summary.md", summary)
    print(summary, end="")
    return comparison_exit_code(report)


if __name__ == "__main__":
    raise SystemExit(main())
