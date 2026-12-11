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

"""Tune the merged BF16 GDN projection encountered during graph warmup."""

import os
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import torch
from tokenspeed_kernel.selection import resolve_kernel_override
from tokenspeed_kernel.workspace import persistent_workspace_region

_projection_rows: ContextVar[tuple[int, ...]] = ContextVar(
    "gdn_projection_rows", default=()
)


@contextmanager
def gdn_projection_warmup(capture_rows: Iterable[int]) -> Iterator[None]:
    """Offer the measured row counts in this rank's decode capture plan to GDN."""
    rows = ()
    if (
        torch.version.cuda is not None
        and os.environ.get("TOKENSPEED_CUBLASLT_TUNED") == "1"
    ):
        rows = tuple(sorted({160, 192, 288}.intersection(capture_rows)))
    token = _projection_rows.set(rows)
    try:
        yield
    finally:
        _projection_rows.reset(token)


def warmup_gdn_projection(x: torch.Tensor, weight: torch.Tensor) -> tuple[int, ...]:
    """Tune [M,K] x [N,K].T for this merged GDN layer; return rows searched."""
    rows = _projection_rows.get()
    if (
        not rows
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or not weight.is_cuda
    ):
        return ()
    if not weight.is_contiguous() or not x.is_contiguous():
        return ()
    if (weight.shape != (16480, 2560)) and 288 in rows:
        rows = tuple(m for m in rows if m != 288)
        if not rows:
            return ()
    _projection_rows.set(())
    if (
        torch.cuda.get_device_capability(weight.device) != (10, 7)
        or resolve_kernel_override("gemm", "mm", None) is not None
    ):
        return ()

    with torch.cuda.device(weight.device):
        tune = torch.cuda.tunable
        if (
            any(key.startswith("PYTORCH_TUNABLEOP_") for key in os.environ)
            or tune.is_enabled()
            or not tune.tuning_is_enabled()
            or tune.record_untuned_is_enabled()
            or tune.get_filename()
            or Path(f"tunableop_results{weight.device.index}.csv").is_file()
        ):
            return ()
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("cuBLASLt tuning must precede capture")
        if x.shape[0] < max(rows):
            x = x.new_zeros((max(rows), x.shape[1]))
        out = x.new_empty((max(rows), weight.shape[0]))
        count = tune.get_cublaslt_requested_algo_count()
        duration = tune.get_max_tuning_duration()
        iterations = tune.get_max_tuning_iterations()
        tune.set_filename(os.devnull, insert_device_ordinal=False)
        try:
            tune.set_cublaslt_requested_algo_count(min(count, 8))
            tune.set_max_tuning_duration(min(duration or 30, 30))
            tune.set_max_tuning_iterations(min(iterations or 6, 6))
            if 288 in rows:
                from tokenspeed_kernel.thirdparty.cuda.cublaslt_tuning import (
                    tune_projection,
                )

                with torch.no_grad(), persistent_workspace_region():
                    tune_projection(
                        x[:288], weight, neighbor_rows=256, count=min(count, 8)
                    )
            tune.enable(True)
            # Only these GEMMs execute with search on. A BLAS workspace lazily
            # allocated on this stream must survive the rank's release/resume.
            with torch.no_grad(), persistent_workspace_region():
                for m in rows:
                    if m == 288:
                        continue  # Already measured with neighboring heuristic candidates.
                    torch.mm(x[:m], weight.T, out=out[:m])
        except BaseException:
            tune.enable(False)
            raise
        else:
            tune.tuning_enable(False)
        finally:
            tune.set_max_tuning_iterations(iterations)
            tune.set_max_tuning_duration(duration)
            tune.set_cublaslt_requested_algo_count(count)
    return rows
