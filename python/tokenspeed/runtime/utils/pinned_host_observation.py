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

"""Optional pinned allocator observations at known Host KV allocation boundaries."""

import json
import logging
import os
import socket
import time
from contextlib import contextmanager

import torch

logger = logging.getLogger(__name__)


def pinned_host_observation():
    """Read CUDA/ROCm allocator statistics without initializing a device context.

    Allocated bytes include allocator rounding; reserved bytes also include
    reusable cached allocations. Neither statistic is process RSS or PSS.
    """
    if torch.version.cuda is None and torch.version.hip is None:
        return {"status": "unsupported_platform"}
    if not torch.cuda.is_initialized():
        return {"status": "cuda_not_initialized"}
    try:
        return {"status": "ok", "stats": torch.cuda.memory.host_memory_stats()}
    except Exception as error:
        return {"status": "error", "error": f"{type(error).__name__}: {error}"}


def emit_host_observation(log: logging.Logger, marker: str, row: dict) -> None:
    """Diagnostics must not mask allocation failures or block release/resume."""
    try:
        log.info("%s %s", marker, json.dumps(row, separators=(",", ":")))
    except Exception as error:
        # Third-party snapshots may contain non-JSON values. Publish an explicit
        # loss record without those values; logging itself may also be unavailable.
        try:
            failure = {
                "event": "observation_error",
                "error": f"{type(error).__name__}: {error}",
            }
            log.warning("%s %s", marker, json.dumps(failure, separators=(",", ":")))
        except Exception:
            pass


@contextmanager
def trace_pinned_host_allocation(owner: str, payload_bytes: int):
    """Observe a startup allocation scope; propagate allocation failures.

    Deltas are attributable to this owner only while other pinned allocation
    work in this process is idle. The caller provides the payload separately
    from allocator rounding, cache reuse and process-wide totals.
    """
    if os.environ.get("TOKENSPEED_MEMORY_SAVER_TRACE") != "1":
        yield
        return
    row = {
        "event": "pinned_host_allocation",
        "owner": owner,
        "payload_bytes": payload_bytes,
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "before_time_ns": time.time_ns(),
        "before": pinned_host_observation(),
        "allocation_succeeded": False,
    }
    try:
        yield
        row["allocation_succeeded"] = True
    finally:
        row["after"] = pinned_host_observation()
        row["after_time_ns"] = time.time_ns()
        emit_host_observation(logger, "TOKENSPEED_PINNED_HOST", row)
