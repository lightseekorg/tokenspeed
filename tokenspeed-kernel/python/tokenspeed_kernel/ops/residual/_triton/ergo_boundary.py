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

"""Triton kernels for Amazon Ergo's decoder-layer boundaries."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures


@triton.jit(do_not_specialize=["rows"])
def _ergo_boundary_kernel(
    branch_ptr,
    shared_ptr,
    shared_weight_ptr,
    post_weight_ptr,
    branch_coef_ptr,
    residual_coef_ptr,
    residual_ptr,
    next_weight_ptr,
    residual_out_ptr,
    next_input_ptr,
    tap_ptr,
    rows,
    eps,
    WIDTH: tl.constexpr,
    HAS_BRANCH: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    STORE_TAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Update rows of the FP32 residual and normalize them for the next branch.

    Each program walks rows pid, pid + grid, ... and, per row, in FP32:
    with HAS_SHARED the shared rows are RMS-normalized, scaled and rounded to
    BF16, then added to the BF16-rounded branch with a second BF16 rounding;
    with HAS_BRANCH the branch is RMS-normalized and scaled by post_weight,
    and the residual becomes branch_coef * branch + residual_coef * residual;
    the (new) residual is finally RMS-normalized and scaled by next_weight
    into next_input. STORE_TAP also stores the new residual rounded to BF16.
    """
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < WIDTH
    next_weight = tl.load(next_weight_ptr + cols, mask=mask, other=0.0)
    if HAS_BRANCH:
        post_weight = tl.load(post_weight_ptr + cols, mask=mask, other=0.0)
        branch_coef = tl.load(branch_coef_ptr + cols, mask=mask, other=0.0)
        residual_coef = tl.load(residual_coef_ptr + cols, mask=mask, other=0.0)
    if HAS_SHARED:
        shared_weight = tl.load(shared_weight_ptr + cols, mask=mask, other=0.0)
    for row in range(pid, rows, step):
        offs = row.to(tl.int64) * WIDTH + cols
        residual = tl.load(residual_ptr + offs, mask=mask, other=0.0)
        if HAS_BRANCH:
            branch = tl.load(branch_ptr + offs, mask=mask, other=0.0)
            branch = branch.to(tl.bfloat16).to(tl.float32)
            if HAS_SHARED:
                shared = tl.load(shared_ptr + offs, mask=mask, other=0.0)
                shared = shared.to(tl.float32)
                rstd = tl.rsqrt(tl.sum(shared * shared, axis=0) / WIDTH + eps)
                shared = (shared * rstd * shared_weight).to(tl.bfloat16)
                branch = (branch + shared.to(tl.float32)).to(tl.bfloat16)
                branch = branch.to(tl.float32)
            rstd = tl.rsqrt(tl.sum(branch * branch, axis=0) / WIDTH + eps)
            branch = branch * rstd * post_weight
            residual = branch_coef * branch + residual_coef * residual
            tl.store(residual_out_ptr + offs, residual, mask=mask)
            if STORE_TAP:
                tl.store(tap_ptr + offs, residual.to(tl.bfloat16), mask=mask)
        rstd = tl.rsqrt(tl.sum(residual * residual, axis=0) / WIDTH + eps)
        tl.store(
            next_input_ptr + offs,
            (residual * rstd * next_weight).to(next_input_ptr.dtype.element_ty),
            mask=mask,
        )


def _num_warps(width: int) -> int:
    # Triton requires a power of two; widths that are not still round up.
    return max(4, min(16, triton.next_power_of_2(width) // 512))


@register_kernel(
    "residual",
    "ergo_residual_norm",
    name="triton_ergo_residual_norm",
    solution="triton",
    signatures=format_signatures("residual", "dense", {torch.float32}),
    priority=Priority.PORTABLE,
)
def triton_ergo_residual_norm(
    residual: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    branch: torch.Tensor | None,
    post_weight: torch.Tensor | None,
    branch_coef: torch.Tensor | None,
    residual_coef: torch.Tensor | None,
    shared: torch.Tensor | None,
    shared_weight: torch.Tensor | None,
    tap: bool,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run one Ergo boundary; see ``ergo_residual_norm`` for the contract."""
    rows, width = residual.shape
    has_branch = branch is not None
    residual_out = torch.empty_like(residual) if has_branch else residual
    next_input = torch.empty_like(residual, dtype=out_dtype)
    taps = (
        torch.empty_like(residual, dtype=torch.bfloat16) if has_branch and tap else None
    )
    if rows:
        # One program per compute unit keeps the row-invariant vectors in
        # registers across its rows; on MI355X this beat one program per row
        # from 288 rows (10.0 vs 12.2 us) through 8192 (167 vs 197 us).
        grid = min(rows, current_platform().sm_count)
        _ergo_boundary_kernel[(grid,)](
            branch,
            shared,
            shared_weight,
            post_weight,
            branch_coef,
            residual_coef,
            residual,
            next_weight,
            residual_out,
            next_input,
            taps,
            rows,
            eps,
            WIDTH=width,
            HAS_BRANCH=has_branch,
            HAS_SHARED=shared is not None,
            STORE_TAP=taps is not None,
            BLOCK=triton.next_power_of_2(width),
            num_warps=_num_warps(width),
            enable_fp_fusion=False,
        )
    return residual_out, next_input, taps
