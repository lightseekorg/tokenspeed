# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team

import contextlib
import logging
import os
import re
import subprocess
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from ci_system import cuda_coredump
from ci_system.ci_register import CIRegistry

from tokenspeed.runtime.utils.process import kill_process_tree

# Configure logger to output to stdout
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


# Patterns that indicate retriable accuracy/performance failures
RETRIABLE_PATTERNS = [
    r"AssertionError:.*not greater than",
    r"AssertionError:.*not less than",
    r"AssertionError:.*not equal to",
    r"AssertionError:.*!=.*expected",
    r"accuracy",
    r"score",
    r"latency",
    r"throughput",
    r"timeout",
]

# Patterns that indicate non-retriable failures (real code errors)
NON_RETRIABLE_PATTERNS = [
    r"SyntaxError",
    r"ImportError",
    r"ModuleNotFoundError",
    r"NameError",
    r"TypeError",
    r"AttributeError",
    r"RuntimeError",
    r"CUDA out of memory",
    r"OOM",
    r"Segmentation fault",
    r"core dumped",
    r"ConnectionRefusedError",
    r"FileNotFoundError",
]


def host_resources(root: Path = Path("/")) -> tuple[int, int]:
    """CPUs and bytes of memory this process may use.

    Starts from its CPU affinity and the machine's memory, then applies the
    cgroup v2 limits of its own group and every ancestor, so a Slurm step or
    a container reports its share rather than the node.

    Args:
        root: Filesystem root holding ``proc`` and ``sys/fs/cgroup``; the
            default reads this host's.

    Returns:
        The CPU count and the memory in bytes.
    """
    cpus = len(os.sched_getaffinity(0))
    meminfo = (root / "proc/meminfo").read_text()
    memory = int(re.search(r"^MemTotal:\s+(\d+) kB$", meminfo, re.M).group(1)) << 10
    entry = re.search(r"^0::(\S*)$", (root / "proc/self/cgroup").read_text(), re.M)
    if entry is None:
        return cpus, memory
    top = root / "sys/fs/cgroup"
    group = top / entry.group(1).lstrip("/")
    for level in (group, *[p for p in group.parents if p.is_relative_to(top)]):
        memory_max = level / "memory.max"
        limit = memory_max.read_text().strip() if memory_max.exists() else "max"
        if limit != "max":
            memory = min(memory, int(limit))
        cpu_max = level / "cpu.max"
        if cpu_max.exists():
            quota, period = cpu_max.read_text().split()
            if quota != "max":
                cpus = min(cpus, -(-int(quota) // int(period)))
    return cpus, memory


def is_retriable_failure(output: str) -> tuple[bool, str]:
    """
    Determine if a test failure is retriable based on output patterns.

    Returns:
        tuple: (is_retriable, reason)
    """
    # Check for non-retriable patterns first
    for pattern in NON_RETRIABLE_PATTERNS:
        if re.search(pattern, output, re.IGNORECASE):
            return False, f"non-retriable error: {pattern}"

    # Check for retriable patterns
    for pattern in RETRIABLE_PATTERNS:
        if re.search(pattern, output, re.IGNORECASE):
            return True, f"retriable pattern: {pattern}"

    # Assume remaining assertion failures are retriable.
    if re.search(r"AssertionError|^E\s+assert\s", output, re.MULTILINE):
        return True, "assertion failure (assuming retriable)"

    # Default: not retriable
    return False, "unknown failure type"


def write_github_step_summary(content: str):
    """Write content to GitHub Step Summary if available."""
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a") as f:
            f.write(content)


# The CPU thread pool size of each test file's process. By default PyTorch
# starts an intra-op thread per host core, hundreds on GPU hosts, and runtime
# tests run many small CPU tensor ops (synthetic checkpoints, weight loading,
# fixtures) where waking that many threads costs far more than the work, while
# several files run at once. A few threads keep CPU reference math parallel.
TEST_FILE_CPU_THREADS = 8


def file_process_env(runner_env: Mapping[str, str]) -> dict[str, str]:
    """The environment of one test file's process.

    It is ``runner_env`` with ``OMP_NUM_THREADS``, which PyTorch, OpenMP and
    BLAS libraries read at startup to size their thread pools, set to
    ``TEST_FILE_CPU_THREADS`` unless ``runner_env`` already sets it.
    """
    return {"OMP_NUM_THREADS": str(TEST_FILE_CPU_THREADS), **runner_env}


@dataclass
class _Attempt:
    """One run of one test file."""

    index: int
    test: CIRegistry
    attempt: int
    process: subprocess.Popen
    output: IO[str]
    started: float


def _can_start(
    test: CIRegistry, running: list[_Attempt], max_parallel_files: int
) -> bool:
    """Whether ``test`` may start next to the files already running."""
    if not running:
        return True
    if test.exclusive_gpu is not None or any(
        r.test.exclusive_gpu is not None for r in running
    ):
        return False
    return not _waits_for_group(test, running) and len(running) < max_parallel_files


def _waits_for_group(test: CIRegistry, running: list[_Attempt]) -> bool:
    """Whether another file of ``test``'s exclusive group is running."""
    return test.exclusive_group is not None and any(
        r.test.exclusive_group == test.exclusive_group for r in running
    )


def run_unittest_files(
    files: list[CIRegistry],
    timeout_per_file: float,
    max_parallel_files: int,
    continue_on_error: bool = False,
    enable_retry: bool = False,
    max_attempts: int = 2,
    retry_wait_seconds: int = 60,
):
    """
    Run test files, each in its own pytest process, up to
    ``max_parallel_files`` at once on the runner's GPUs.

    Files declaring ``exclusive_gpu`` run first, one at a time and alone; the
    rest start longest first, at most one file of each ``exclusive_group`` at
    a time. Each file's output is printed as one block when it finishes.

    Args:
        files: Registered test files to run.
        timeout_per_file: Timeout in seconds for each test file
        max_parallel_files: Most files running at once; 1 runs them serially.
        continue_on_error: If True, continue running remaining tests even if one fails.
                          If False, start no new file after the first failure.
        enable_retry: If True, retry failed tests that appear to be accuracy/performance
                     assertion failures (not code errors).
        max_attempts: Maximum number of attempts per file including initial run (default: 2).
        retry_wait_seconds: Seconds to wait between retries (default: 60).
    """
    coredump_enabled = cuda_coredump.is_enabled()
    if coredump_enabled:
        cuda_coredump.cleanup_dump_dir()

    tic = time.perf_counter()
    success = True
    passed_tests = []
    failed_tests = []
    retried_tests = []  # Track which tests were retried

    ordered = [t for t in files if t.exclusive_gpu is not None] + sorted(
        (t for t in files if t.exclusive_gpu is None), key=lambda t: -t.est_time
    )
    last = len(ordered) - 1
    # (index, test, attempt, earliest start)
    pending = [(i, test, 1, 0.0) for i, test in enumerate(ordered)]
    running: list[_Attempt] = []
    attempts = max_attempts if enable_retry else 1
    # Set by a failure without continue_on_error; no file or retry starts after it.
    stopped = False

    def start(index: int, test: CIRegistry, attempt: int) -> _Attempt:
        command = [
            "python3",
            "-m",
            "pytest",
            os.path.join(os.getcwd(), test.filename),
            "-v",
            "-s",
            "--log-cli-level=INFO",
        ]
        if attempt > 1:
            logger.info(
                "\n[CI Retry] Attempt %d/%d for %s\n",
                attempt,
                max_attempts,
                test.filename,
            )
        logger.info(
            ".\n.\nBegin (%d/%d):\n%s\n.\n.\n",
            index,
            last,
            " ".join(command),
        )
        # The stack closes the output if Popen fails; the attempt owns it after.
        with contextlib.ExitStack() as stack:
            # Ignore non-UTF-8 bytes to prevent UnicodeDecodeError.
            output = stack.enter_context(
                tempfile.TemporaryFile(mode="w+", errors="ignore")
            )
            process = subprocess.Popen(
                command,
                stdout=output,
                stderr=subprocess.STDOUT,
                env=file_process_env(os.environ),
            )
            stack.pop_all()
        return _Attempt(index, test, attempt, process, output, time.perf_counter())

    def finish(run: _Attempt, timed_out: bool) -> bool:
        """Print the run's output and record its result.

        Returns True if the run passed or a retry of it is scheduled.
        """
        nonlocal success
        filename = run.test.filename
        elapsed = time.perf_counter() - run.started
        run.output.seek(0)
        output = run.output.read()
        run.output.close()
        logger.info(".\n.\nOutput (%d/%d): %s\n%s", run.index, last, filename, output)
        logger.info(
            ".\n.\nEnd (%d/%d):\nfilename=%r, elapsed=%.0f, "
            "estimated_time=%s\n.\n.\n",
            run.index,
            last,
            filename,
            elapsed,
            run.test.est_time,
        )
        if timed_out:
            logger.info(
                "\n✗ TIMEOUT: %s after %s seconds\n", filename, timeout_per_file
            )
            if run.attempt > 1:
                retried_tests.append((filename, run.attempt, "timeout"))
            failed_tests.append((filename, f"timeout after {timeout_per_file}s"))
            success = False
            return False
        ret_code = run.process.returncode
        if ret_code == 0:
            if run.attempt > 1:
                logger.info(
                    "\n✓ PASSED on retry (attempt %d): %s\n", run.attempt, filename
                )
                retried_tests.append((filename, run.attempt, "passed"))
            passed_tests.append(filename)
            return True
        if enable_retry and ret_code == 1 and run.attempt < attempts and not stopped:
            is_retriable, reason = is_retriable_failure(output)
            if is_retriable:
                logger.info("\n[CI Retry] %s failed with %s", filename, reason)
                logger.info(
                    "[CI Retry] Waiting %ss before retry...\n", retry_wait_seconds
                )
                pending.insert(
                    0,
                    (
                        run.index,
                        run.test,
                        run.attempt + 1,
                        time.perf_counter() + retry_wait_seconds,
                    ),
                )
                return True
            logger.info(
                "\n[CI Retry] %s failed with %s - not retrying\n", filename, reason
            )
        logger.info("\n✗ FAILED: %s returned exit code %d\n", filename, ret_code)
        if run.attempt > 1:
            retried_tests.append((filename, run.attempt, "failed"))
        failed_tests.append((filename, f"exit code {ret_code}"))
        success = False
        return False

    try:
        while running or pending:
            now = time.perf_counter()
            for run in list(running):
                timed_out = run.process.poll() is None
                if timed_out:
                    if now - run.started <= timeout_per_file:
                        continue
                    kill_process_tree(run.process.pid)
                    run.process.wait()
                running.remove(run)
                if not finish(run, timed_out) and not continue_on_error:
                    # Let the running files finish; start no new one.
                    stopped = True
                    for _, test, attempt, _ in pending:
                        if attempt > 1:
                            failed_tests.append(
                                (test.filename, "retry not run after another failure")
                            )
                    pending.clear()
            # Start due files in order; one waiting for its group lets later ones pass.
            for entry in [p for p in pending if p[3] <= now]:
                index, test, attempt, _ = entry
                if _waits_for_group(test, running):
                    continue
                if not _can_start(test, running, max_parallel_files):
                    break
                pending.remove(entry)
                running.append(start(index, test, attempt))
            time.sleep(0.5)
    finally:
        for run in running:
            kill_process_tree(run.process.pid)
            run.output.close()

    elapsed_total = time.perf_counter() - tic

    if coredump_enabled and not success:
        cuda_coredump.report()

    if success:
        logger.info("Success. Time elapsed: %.2fs", elapsed_total)
    else:
        logger.info("Fail. Time elapsed: %.2fs", elapsed_total)

    # Print summary
    logger.info("\n%s", "=" * 60)
    logger.info("Test Summary: %d/%d passed", len(passed_tests), len(files))
    if enable_retry and retried_tests:
        logger.info("Retries: %d test(s) were retried", len(retried_tests))
    logger.info("%s", "=" * 60)
    if passed_tests:
        logger.info("✓ PASSED:")
        for test in passed_tests:
            logger.info("  %s", test)
    if failed_tests:
        logger.info("\n✗ FAILED:")
        for test, reason in failed_tests:
            logger.info("  %s (%s)", test, reason)
    if retried_tests:
        logger.info("\n↻ RETRIED:")
        for test, attempts, result in retried_tests:
            logger.info("  %s (%d attempts, %s)", test, attempts, result)
    logger.info("%s\n", "=" * 60)

    # Write GitHub Step Summary only if retries occurred
    if retried_tests:
        passed_on_retry = [t for t, _, r in retried_tests if r == "passed"]
        failed_after_retry = [t for t, _, r in retried_tests if r != "passed"]
        summary = f"**↻ Retried {len(retried_tests)} test(s):**\n"
        if passed_on_retry:
            summary += f"- ✓ Passed on retry: {', '.join(passed_on_retry)}\n"
        if failed_after_retry:
            summary += f"- ✗ Still failed: {', '.join(failed_after_retry)}\n"
        write_github_step_summary(summary)

    return 0 if success else -1
