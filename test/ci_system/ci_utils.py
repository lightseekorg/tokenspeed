# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team

import logging
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import IO, List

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


@dataclass
class _Attempt:
    """One run of one test file."""

    index: int
    test: CIRegistry
    attempt: int
    process: subprocess.Popen
    output: IO[str]
    started: float


def _memory_share_mib(
    test: CIRegistry, max_parallel_files: int, device_memory_mib: int
) -> int:
    """GPU memory the scheduler reserves for ``test`` while it runs."""
    if test.exclusive_gpu is not None:
        return device_memory_mib
    if test.gpu_memory_gb is not None:
        return int(test.gpu_memory_gb * 1024)
    return device_memory_mib // max_parallel_files


def _can_start(
    test: CIRegistry,
    running: List[_Attempt],
    max_parallel_files: int,
    device_memory_mib: int,
) -> bool:
    """Whether ``test`` fits next to the files already running.

    An exclusive file reserves all device memory, so it runs alone.
    """
    if not running:
        return True
    reserved = sum(
        _memory_share_mib(r.test, max_parallel_files, device_memory_mib)
        for r in running
    )
    return (
        len(running) < max_parallel_files
        and reserved + _memory_share_mib(test, max_parallel_files, device_memory_mib)
        <= device_memory_mib
    )


def run_unittest_files(
    files: List[CIRegistry],
    timeout_per_file: float,
    max_parallel_files: int,
    device_memory_mib: int,
    continue_on_error: bool = False,
    enable_retry: bool = False,
    max_attempts: int = 2,
    retry_wait_seconds: int = 60,
):
    """
    Run test files, each in its own pytest process, up to
    ``max_parallel_files`` at once on the runner's GPUs.

    Files declaring ``exclusive_gpu`` run first, one at a time and alone. The
    rest start longest first while their memory shares fit the device. Each
    file's output is printed as one block when it finishes.

    Args:
        files: Registered test files to run.
        timeout_per_file: Timeout in seconds for each test file
        max_parallel_files: Most files running at once; 1 runs them serially.
        device_memory_mib: Memory of the smallest GPU a file runs on.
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
    running: List[_Attempt] = []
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
                f"\n[CI Retry] Attempt {attempt}/{max_attempts} for {test.filename}\n"
            )
        logger.info(f".\n.\nBegin ({index}/{last}):\n{' '.join(command)}\n.\n.\n")
        # Ignore non-UTF-8 bytes to prevent UnicodeDecodeError.
        output = tempfile.TemporaryFile(mode="w+", errors="ignore")
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
        return _Attempt(index, test, attempt, process, output, time.perf_counter())

    def finish(run: _Attempt, timed_out: bool) -> bool:
        """Print the run's output and record its result; True if it passed."""
        nonlocal success
        filename = run.test.filename
        elapsed = time.perf_counter() - run.started
        run.output.seek(0)
        output = run.output.read()
        run.output.close()
        logger.info(f".\n.\nOutput ({run.index}/{last}): {filename}\n{output}")
        logger.info(
            f".\n.\nEnd ({run.index}/{last}):\n{filename=}, {elapsed=:.0f}, "
            f"estimated_time={run.test.est_time}\n.\n.\n"
        )
        if timed_out:
            logger.info(f"\n✗ TIMEOUT: {filename} after {timeout_per_file} seconds\n")
            if run.attempt > 1:
                retried_tests.append((filename, run.attempt, "timeout"))
            failed_tests.append((filename, f"timeout after {timeout_per_file}s"))
            success = False
            return False
        ret_code = run.process.returncode
        if ret_code == 0:
            if run.attempt > 1:
                logger.info(
                    f"\n✓ PASSED on retry (attempt {run.attempt}): {filename}\n"
                )
                retried_tests.append((filename, run.attempt, "passed"))
            passed_tests.append(filename)
            return True
        if enable_retry and ret_code == 1 and run.attempt < attempts and not stopped:
            is_retriable, reason = is_retriable_failure(output)
            if is_retriable:
                logger.info(f"\n[CI Retry] {filename} failed with {reason}")
                logger.info(
                    f"[CI Retry] Waiting {retry_wait_seconds}s before retry...\n"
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
                f"\n[CI Retry] {filename} failed with {reason} - not retrying\n"
            )
        logger.info(f"\n✗ FAILED: {filename} returned exit code {ret_code}\n")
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
            # Start the next files in order; a retry waits out its delay.
            while pending:
                due = [p for p in pending if p[3] <= now]
                if not due:
                    break
                index, test, attempt, _ = due[0]
                if not _can_start(test, running, max_parallel_files, device_memory_mib):
                    break
                pending.remove(due[0])
                running.append(start(index, test, attempt))
            time.sleep(0.5)
    finally:
        for run in running:
            kill_process_tree(run.process.pid)

    elapsed_total = time.perf_counter() - tic

    if coredump_enabled and not success:
        cuda_coredump.report()

    if success:
        logger.info(f"Success. Time elapsed: {elapsed_total:.2f}s")
    else:
        logger.info(f"Fail. Time elapsed: {elapsed_total:.2f}s")

    # Print summary
    logger.info(f"\n{'='*60}")
    logger.info(f"Test Summary: {len(passed_tests)}/{len(files)} passed")
    if enable_retry and retried_tests:
        logger.info(f"Retries: {len(retried_tests)} test(s) were retried")
    logger.info(f"{'='*60}")
    if passed_tests:
        logger.info("✓ PASSED:")
        for test in passed_tests:
            logger.info(f"  {test}")
    if failed_tests:
        logger.info("\n✗ FAILED:")
        for test, reason in failed_tests:
            logger.info(f"  {test} ({reason})")
    if retried_tests:
        logger.info("\n↻ RETRIED:")
        for test, attempts, result in retried_tests:
            logger.info(f"  {test} ({attempts} attempts, {result})")
    logger.info(f"{'='*60}\n")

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
