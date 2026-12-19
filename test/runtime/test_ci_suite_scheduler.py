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

"""The CI suite runner's scheduling of test files, on tiny CPU-only files."""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# slurm_submit imports its sibling modules by their bare names.
sys.path.insert(1, os.path.join(sys.path[0], "ci_system"))
from ci_system.ci_register import (  # noqa: E402
    CIRegistry,
    DeviceBackend,
    register_cuda_ci,
    ut_parse_one_file,
)
from ci_system.ci_utils import (  # noqa: E402
    TEST_FILE_CPU_THREADS,
    host_resources,
    run_unittest_files,
)
from ci_system.runtime_suite import (  # noqa: E402
    max_parallel_files,
    parse_suite_arguments,
)
from ci_system.slurm_submit import failure_excerpt  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-1gpu")


@pytest.fixture(autouse=True)
def _isolated_from_the_ci_job(monkeypatch):
    # These runs happen inside a CI job; keep them out of its summary and dumps.
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("TOKENSPEED_CUDA_COREDUMP", "0")


def _file(
    tmp_path: Path,
    name: str,
    seconds: float,
    *,
    fail: bool = False,
    est_time: float = 10,
    exclusive_gpu: str | None = None,
    exclusive_group: str | None = None,
) -> CIRegistry:
    """A test file that logs its run interval to ``runs.log`` after sleeping."""
    path = tmp_path / f"test_{name}.py"
    path.write_text(
        "import time\n"
        "def test_it():\n"
        "    start = time.time()\n"
        f"    print('marker-{name}')\n"
        f"    time.sleep({seconds})\n"
        f"    with open({str(tmp_path / 'runs.log')!r}, 'a') as log:\n"
        f"        log.write(f'{name} {{start}} {{time.time()}}\\n')\n"
        f"    assert not {fail}\n"
    )
    return CIRegistry(
        backend=DeviceBackend.CUDA,
        filename=str(path),
        est_time=est_time,
        suite="runtime-1gpu",
        exclusive_gpu=exclusive_gpu,
        exclusive_group=exclusive_group,
    )


def _intervals(tmp_path: Path) -> dict[str, tuple[float, float]]:
    log = tmp_path / "runs.log"
    if not log.exists():
        return {}
    runs = {}
    for line in log.read_text().splitlines():
        name, start, end = line.split()
        runs[name] = (float(start), float(end))
    return runs


def _overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _max_concurrency(runs: dict[str, tuple[float, float]]) -> int:
    events = sorted(
        [(start, 1) for start, _ in runs.values()]
        + [(end, -1) for _, end in runs.values()]
    )
    level = peak = 0
    for _, step in events:
        level += step
        peak = max(peak, level)
    return peak


def _run(files: list[CIRegistry], max_parallel_files: int, **kwargs) -> int:
    return run_unittest_files(
        files,
        timeout_per_file=kwargs.pop("timeout_per_file", 120),
        max_parallel_files=max_parallel_files,
        **kwargs,
    )


def test_shared_files_run_up_to_the_parallel_limit(tmp_path):
    files = [_file(tmp_path, f"s{i}", 2) for i in range(4)]

    assert _run(files, max_parallel_files=2) == 0
    runs = _intervals(tmp_path)
    assert set(runs) == {"s0", "s1", "s2", "s3"}
    assert _max_concurrency(runs) == 2


def test_one_parallel_file_runs_them_serially(tmp_path):
    files = [_file(tmp_path, f"s{i}", 0.5) for i in range(3)]

    assert _run(files, max_parallel_files=1) == 0
    assert _max_concurrency(_intervals(tmp_path)) == 1


def test_exclusive_file_runs_alone_and_first(tmp_path):
    shared = [_file(tmp_path, f"s{i}", 1.5, est_time=100) for i in range(3)]
    exclusive = _file(
        tmp_path, "x", 1.5, est_time=1, exclusive_gpu="reads device memory"
    )

    assert _run([*shared, exclusive], max_parallel_files=4) == 0
    runs = _intervals(tmp_path)
    assert not any(_overlap(runs["x"], runs[f"s{i}"]) for i in range(3))
    assert all(runs["x"][1] <= runs[f"s{i}"][0] for i in range(3))
    assert _max_concurrency(runs) == 3


def test_one_group_runs_one_file_at_a_time_next_to_other_files(tmp_path):
    grouped = [
        _file(tmp_path, f"g{i}", 1.5, est_time=100, exclusive_group="pg")
        for i in range(2)
    ]
    shared = [_file(tmp_path, f"s{i}", 1.5, est_time=50) for i in range(2)]

    assert _run([*grouped, *shared], max_parallel_files=4) == 0
    runs = _intervals(tmp_path)
    assert not _overlap(runs["g0"], runs["g1"])
    assert any(_overlap(runs["g0"], runs[f"s{i}"]) for i in range(2))


def test_a_file_waiting_for_its_group_lets_later_files_start(tmp_path):
    grouped = [
        _file(tmp_path, f"g{i}", 2, est_time=100 - i, exclusive_group="pg")
        for i in range(2)
    ]
    later = _file(tmp_path, "s", 0.5, est_time=1)

    assert _run([*grouped, later], max_parallel_files=4) == 0
    runs = _intervals(tmp_path)
    assert runs["s"][1] <= runs["g1"][0]


def test_a_failure_starts_no_new_file(tmp_path):
    failing = _file(tmp_path, "f", 0.2, fail=True, est_time=100)
    later = [_file(tmp_path, f"s{i}", 0.2, est_time=1) for i in range(2)]

    assert _run([failing, *later], max_parallel_files=1) == -1
    assert set(_intervals(tmp_path)) == {"f"}


def test_continue_on_error_runs_the_rest(tmp_path):
    failing = _file(tmp_path, "f", 0.2, fail=True, est_time=100)
    later = [_file(tmp_path, f"s{i}", 0.2, est_time=1) for i in range(2)]

    assert _run([failing, *later], max_parallel_files=1, continue_on_error=True) == -1
    assert set(_intervals(tmp_path)) == {"f", "s0", "s1"}


def test_a_file_past_its_timeout_is_killed(tmp_path):
    slow = _file(tmp_path, "slow", 60)
    started = time.perf_counter()

    assert _run([slow], max_parallel_files=2, timeout_per_file=5) == -1
    assert time.perf_counter() - started < 30
    assert _intervals(tmp_path) == {}


def test_a_retriable_failure_reruns_the_file(tmp_path):
    flag = tmp_path / "failed-once"
    path = tmp_path / "test_flaky.py"
    path.write_text(
        "from pathlib import Path\n"
        "def test_it():\n"
        f"    flag = Path({str(flag)!r})\n"
        "    if not flag.exists():\n"
        "        flag.touch()\n"
        "        assert 0.5 > 0.9, 'accuracy too low'\n"
    )
    flaky = CIRegistry(
        backend=DeviceBackend.CUDA,
        filename=str(path),
        est_time=1,
        suite="runtime-1gpu",
    )

    assert (
        _run(
            [flaky],
            max_parallel_files=2,
            enable_retry=True,
            retry_wait_seconds=0,
        )
        == 0
    )


def _counted(tmp_path: Path, name: str, seconds: float, error: str) -> CIRegistry:
    """A file that counts its runs in ``<name>.runs``, then fails with ``error``."""
    path = tmp_path / f"test_{name}.py"
    path.write_text(
        "import time\n"
        "def test_it():\n"
        f"    with open({str(tmp_path / f'{name}.runs')!r}, 'a') as runs:\n"
        "        runs.write('run\\n')\n"
        f"    time.sleep({seconds})\n"
        f"    {error}\n"
    )
    return CIRegistry(
        backend=DeviceBackend.CUDA,
        filename=str(path),
        est_time=seconds,
        suite="runtime-1gpu",
    )


def _runs(tmp_path: Path, name: str) -> int:
    path = tmp_path / f"{name}.runs"
    return len(path.read_text().splitlines()) if path.exists() else 0


_RETRIABLE = "assert 0.5 > 0.9, 'accuracy too low'"
_HARD = "raise RuntimeError('broken')"


def test_a_failure_drops_a_queued_retry_and_reports_it(tmp_path, caplog):
    flaky = _counted(tmp_path, "flaky", 0.2, _RETRIABLE)
    broken = _counted(tmp_path, "broken", 3, _HARD)

    with caplog.at_level(logging.INFO, logger="ci_system.ci_utils"):
        result = _run(
            [flaky, broken],
            max_parallel_files=2,
            enable_retry=True,
            retry_wait_seconds=30,
        )
    assert result == -1
    assert _runs(tmp_path, "flaky") == 1
    log = "\n".join(r.getMessage() for r in caplog.records)
    assert f"{flaky.filename} (retry not run after another failure)" in log


def test_no_retry_starts_after_a_failure(tmp_path):
    broken = _counted(tmp_path, "broken", 0.2, _HARD)
    flaky = _counted(tmp_path, "flaky", 3, _RETRIABLE)

    result = _run(
        [broken, flaky], max_parallel_files=2, enable_retry=True, retry_wait_seconds=0
    )
    assert result == -1
    assert _runs(tmp_path, "flaky") == 1


def test_each_file_output_is_printed_as_one_block(tmp_path, caplog):
    files = [_file(tmp_path, f"s{i}", 1) for i in range(3)]

    with caplog.at_level(logging.INFO, logger="ci_system.ci_utils"):
        assert _run(files, max_parallel_files=3) == 0
    blocks = [r.getMessage() for r in caplog.records if "Output (" in r.getMessage()]
    for i, test in enumerate(files):
        (block,) = [b for b in blocks if test.filename in b]
        assert f"marker-s{i}" in block
        assert all(f"marker-s{j}" not in block for j in range(3) if j != i)


def test_slurm_report_names_only_the_files_that_failed(tmp_path, caplog):
    nested = tmp_path / "nested.py"
    nested.write_text("def test_nested():\n    assert False\n")
    first = _file(tmp_path, "first", 0, fail=True)
    last = _file(tmp_path, "last", 8, fail=True)
    passing = _file(tmp_path, "passing", 0)
    # Finishes between the two failed files and prints a failed pytest run.
    Path(passing.filename).write_text(
        "import subprocess, sys, time\n"
        "def test_it():\n"
        "    time.sleep(3)\n"
        f"    command = [sys.executable, '-m', 'pytest', {str(nested)!r}]\n"
        "    assert subprocess.run(command).returncode == 1\n"
    )

    with caplog.at_level(logging.INFO, logger="ci_system.ci_utils"):
        assert _run([first, passing, last], max_parallel_files=3) == -1
    log = tmp_path / "task.log"
    log.write_text("\n".join(r.getMessage() for r in caplog.records))
    assert "nested.py::test_nested" in log.read_text()

    excerpt, has_error = failure_excerpt(log)
    assert has_error
    failed = [line for line in excerpt.splitlines() if line.startswith("FAILED ")]
    assert [line.split("::")[0].rsplit("/", 1)[-1] for line in failed] == [
        "test_first.py",
        "test_last.py",
    ]


def _thread_setting_file(tmp_path: Path) -> CIRegistry:
    """A test file that writes its ``OMP_NUM_THREADS`` to ``threads.log``."""
    path = tmp_path / "test_threads.py"
    path.write_text(
        "import os\n"
        "def test_it():\n"
        f"    with open({str(tmp_path / 'threads.log')!r}, 'w') as log:\n"
        "        log.write(os.environ.get('OMP_NUM_THREADS', 'unset'))\n"
    )
    return CIRegistry(
        backend=DeviceBackend.CUDA,
        filename=str(path),
        est_time=1,
        suite="runtime-1gpu",
    )


def test_files_run_with_a_capped_cpu_thread_pool(tmp_path, monkeypatch):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)

    assert _run([_thread_setting_file(tmp_path)], max_parallel_files=1) == 0
    assert (tmp_path / "threads.log").read_text() == str(TEST_FILE_CPU_THREADS)


def test_the_runner_thread_setting_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "3")

    assert _run([_thread_setting_file(tmp_path)], max_parallel_files=1) == 0
    assert (tmp_path / "threads.log").read_text() == "3"


def _registration(tmp_path: Path, arguments: str) -> Path:
    path = tmp_path / "test_registered.py"
    path.write_text(
        f'register_cuda_ci(est_time=5, suite="runtime-1gpu", {arguments})\n'
    )
    return path


def test_registration_reads_exclusive_gpu(tmp_path):
    (exclusive,) = ut_parse_one_file(
        str(_registration(tmp_path, 'exclusive_gpu="reads device memory"'))
    )
    (shared,) = ut_parse_one_file(str(_registration(tmp_path, "nightly=False")))

    assert exclusive.exclusive_gpu == "reads device memory"
    assert shared.exclusive_gpu is None


def test_registration_reads_exclusive_group(tmp_path):
    (grouped,) = ut_parse_one_file(
        str(_registration(tmp_path, 'exclusive_group="process-groups"'))
    )

    assert grouped.exclusive_group == "process-groups"
    assert grouped.exclusive_gpu is None


@pytest.mark.parametrize(
    "arguments",
    [
        'exclusive_gpu=""',
        "exclusive_gpu=True",
        "exclusive_gpu=1",
        'exclusive_group=""',
        "exclusive_group=1",
        'exclusive_gpu="reads device memory", exclusive_group="process-groups"',
    ],
)
def test_registration_rejects_invalid_gpu_sharing_fields(tmp_path, arguments):
    with pytest.raises(ValueError):
        ut_parse_one_file(str(_registration(tmp_path, arguments)))


def _suite_args(*extra: str):
    return parse_suite_arguments(
        ["--device", "cuda", "--suite", "runtime-1gpu", "--max-parallel-files", "4"]
        + list(extra)
    )


def test_runner_limits_replace_the_file_limit_on_matching_runners():
    args = _suite_args("--runner-max-parallel-files", "b200-1gpu=16,gb*-1gpu=8")

    assert max_parallel_files(args, "b200-1gpu") == 16
    assert max_parallel_files(args, "gb300-1gpu") == 8
    assert max_parallel_files(args, "amd-mi355-1gpu") == 4
    assert max_parallel_files(_suite_args(), "b200-1gpu") == 4


@pytest.mark.parametrize("limits", ["b200-1gpu", "b200-1gpu=0", "=16", "b200=x"])
def test_runner_limits_reject_malformed_items(limits):
    with pytest.raises(SystemExit):
        _suite_args("--runner-max-parallel-files", limits)


def _cgroup_tree(tmp_path: Path, files: dict[str, str]) -> Path:
    for name, text in {
        "proc/meminfo": "MemTotal:       67108864 kB\nMemFree:  1 kB\n",
        "proc/self/cgroup": "0::/job/step\n",
        **files,
    }.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return tmp_path


def test_host_resources_apply_the_tightest_cgroup_limits(tmp_path):
    root = _cgroup_tree(
        tmp_path,
        {
            "sys/fs/cgroup/memory.max": "max\n",
            "sys/fs/cgroup/job/memory.max": f"{8 << 30}\n",
            "sys/fs/cgroup/job/step/memory.max": "max\n",
            "sys/fs/cgroup/job/step/cpu.max": "350000 100000\n",
        },
    )

    cpus, memory = host_resources(root)
    assert cpus == min(len(os.sched_getaffinity(0)), 4)
    assert memory == 8 << 30


def test_host_resources_without_limits_report_the_machine(tmp_path):
    root = _cgroup_tree(tmp_path, {"sys/fs/cgroup/job/step/cpu.max": "max 100000\n"})

    cpus, memory = host_resources(root)
    assert cpus == len(os.sched_getaffinity(0))
    assert memory == 64 << 30
