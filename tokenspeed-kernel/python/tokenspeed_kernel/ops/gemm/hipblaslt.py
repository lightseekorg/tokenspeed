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

"""Offline-tuned BLAS solutions (TunableOp) for dense GEMMs on ROCm.

The runtime entry point. The committed tuned files (in ``_hipblaslt/configs/``,
one per GPU architecture), loading, the stack checks and the tuning tool live
in ``tokenspeed_kernel.ops.gemm._hipblaslt.tuning``; this module makes the
calls no-ops on non-ROCm builds.

With ``TOKENSPEED_HIPBLASLT_AUTOTUNE=1`` (off by default), serving also tunes
the GEMMs of its warmup decode steps that the loaded file does not list,
before graph capture, and keeps the picks in the process
(``hipblaslt_online_tuning``).
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
from contextlib import AbstractContextManager

import torch
from tokenspeed_kernel.ops.gemm._hipblaslt import tuning

__all__ = [
    "AUTOTUNE_ENV",
    "hipblaslt_autotune_enabled",
    "hipblaslt_online_tuning",
    "hipblaslt_replays_tuned_mm",
    "load_hipblaslt_tuned_solutions",
]

logger = logging.getLogger(__name__)

AUTOTUNE_ENV = "TOKENSPEED_HIPBLASLT_AUTOTUNE"


def load_hipblaslt_tuned_solutions(path: str | None = None) -> bool:
    """Replay the BLAS solutions (hipBLASLt or rocBLAS) in TunableOp results files.

    See ``tokenspeed_kernel.ops.gemm._hipblaslt.tuning.load_hipblaslt_tuned_solutions``.

    Args:
        path: Tuned file for the GPU architecture, with a section made on
            the running software stack. When omitted, the committed file of
            the current GPU's architecture is loaded, at most once per
            process; on a non-ROCm build or an architecture without a file
            this is a no-op.

    Returns:
        Whether a section was loaded. False on a non-ROCm build or when the
        implementation rejects the file.
    """
    if path is None:
        return _load_default()
    if torch.version.hip is None:
        logger.warning("Ignoring tuned BLAS solutions %s: not a ROCm build", path)
        return False
    return tuning.load_hipblaslt_tuned_solutions(path)


@functools.cache
def _load_default() -> bool:
    # Cached: every executor of a process calls this, and the outcome
    # (including a skipped file's log line) should appear once.
    if torch.version.hip is None:
        return False
    return tuning.load_hipblaslt_tuned_solutions()


_TUNABLE_OPS = {
    torch.bfloat16: "GemmTunableOp_BFloat16_TN",
    torch.float16: "GemmTunableOp_Half_TN",
}


def hipblaslt_replays_tuned_mm(
    m: int, n: int, k: int, dtype: torch.dtype = torch.bfloat16
) -> bool:
    """Whether ``torch.mm(x, weight.t())`` replays a tuned BLAS solution here.

    Args:
        m: Rows of ``x`` (``m x k``, row-major).
        n: Rows of ``weight`` (``n x k``, row-major).
        k: Shared dimension.
        dtype: Operand dtype.

    Returns:
        True when this process loaded (``load_hipblaslt_tuned_solutions``) or
        tuned online (``hipblaslt_online_tuning``) a solution for that GEMM.
        False on a non-ROCm build.
    """
    op = _TUNABLE_OPS.get(dtype)
    if torch.version.hip is None or op is None:
        return False
    return tuning.replays_hipblaslt_tuned_solution(op, f"tn_{n}_{m}_{k}_ld_{k}_{k}_{n}")


def hipblaslt_autotune_enabled() -> bool:
    """Whether ``TOKENSPEED_HIPBLASLT_AUTOTUNE=1`` on a ROCm build."""
    return torch.version.hip is not None and os.environ.get(AUTOTUNE_ENV, "0") == "1"


def hipblaslt_online_tuning() -> AbstractContextManager[None]:
    """Tune, inside the block, the GEMMs no loaded file lists (ROCm only).

    See ``tokenspeed_kernel.ops.gemm._hipblaslt.tuning.hipblaslt_online_tuning``.
    Run it outside graph capture. A no-op context off ROCm.
    """
    if torch.version.hip is None:
        return contextlib.nullcontext()
    return tuning.hipblaslt_online_tuning()
