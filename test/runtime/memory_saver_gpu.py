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

"""Shared pieces of the GPU memory release/resume regression tests.

A release/resume check runs in a child process started under the memory
saver's preload hooks (they must be installed before CUDA initializes), asserts
there, and reports success through its exit status. The helpers below build that
child, measure Torch's ordinary allocator segments, and skip when the installed
saver cannot release memory on this stack.
"""

import subprocess
import sys
from pathlib import Path

import pytest
import torch

# Child exit status for "this stack's memory saver does not release memory".
SAVER_UNAVAILABLE = 77
# Child exit status for "this platform's kernels do not take the path under test".
CHECK_NOT_APPLICABLE = 78


def ordinary_bytes() -> int:
    """Bytes held by ordinary Torch CUDA allocator segments on this device."""
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == torch.cuda.current_device()
        and tuple(segment["segment_pool_id"]) == (0, 0)
    )


def segment_pools(pointers: list[int]) -> set[tuple[int, int]]:
    """Allocator pool ids of the segments holding ``pointers`` on this device."""
    pools = set()
    for segment in torch.cuda.memory_snapshot():
        if segment["device"] != torch.cuda.current_device():
            continue
        first = segment["address"]
        last = first + segment["total_size"]
        if any(first <= pointer < last for pointer in pointers):
            pools.add(tuple(segment["segment_pool_id"]))
    return pools


def require_saver_that_releases() -> None:
    """Exit the child with ``SAVER_UNAVAILABLE`` unless a pause returns device memory.

    A preload hook that never intercepts the platform's allocation calls
    (the CUDA-named hooks on a HIP runtime) leaves every region resident, which
    would make each assertion below fail for a reason the checks do not cover.
    """
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with saver.region(tag="release_probe", enable_cpu_backup=False):
        probe = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
    probe.fill_(1)
    torch.cuda.synchronize()
    free_before = torch.cuda.mem_get_info()[0]
    saver.pause("release_probe")
    torch.cuda.synchronize()
    released = torch.cuda.mem_get_info()[0] - free_before
    saver.resume("release_probe")
    del probe
    torch.cuda.empty_cache()
    if released < 32 << 20:
        sys.exit(SAVER_UNAVAILABLE)


def run_in_saver_child(check: str, *, timeout: int = 1200) -> None:
    """Run ``check`` (``"module:function(args)"``) in a child under the saver hooks.

    Skips the calling test when the saver's hooks are not installed or do not
    release memory here, or when the check exits with
    ``CHECK_NOT_APPLICABLE``; fails it when the check fails.
    """
    memory_saver = pytest.importorskip("torch_memory_saver")
    module, call = check.split(":", 1)
    program = (
        "from test.runtime.memory_saver_gpu import require_saver_that_releases; "
        "require_saver_that_releases(); "
        f"from {module} import {call.split('(')[0]}; {call}"
    )
    try:
        # Preload hooks must be installed before CUDA initializes in the child.
        hooks = memory_saver.configure_subprocess()
        hooks.__enter__()
    except Exception as error:  # the wheel ships no hooks for this platform
        pytest.skip(f"memory saver hooks are unavailable: {error}")
    try:
        result = subprocess.run(
            [sys.executable, "-c", program],
            cwd=Path(__file__).resolve().parents[2],
            timeout=timeout,
            check=False,
        )
    finally:
        hooks.__exit__(None, None, None)
    if result.returncode == SAVER_UNAVAILABLE:
        pytest.skip("the installed memory saver does not release device memory here")
    if result.returncode == CHECK_NOT_APPLICABLE:
        pytest.skip("the selected kernels do not take the path this check covers")
    assert result.returncode == 0, f"{check} failed with status {result.returncode}"
