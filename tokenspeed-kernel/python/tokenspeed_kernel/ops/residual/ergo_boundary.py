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

"""Amazon Ergo decoder-layer boundary entry point."""

from __future__ import annotations

import torch
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_format_signature


def ergo_residual_norm(
    residual: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    *,
    branch: torch.Tensor | None,
    post_weight: torch.Tensor | None,
    branch_coef: torch.Tensor | None,
    residual_coef: torch.Tensor | None,
    shared: torch.Tensor | None,
    shared_weight: torch.Tensor | None,
    tap: bool,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fuse an Ergo boundary: [shared norm and add], post-norm, gate, next norm.

    Per row and in FP32, with every product rounded separately (no FMA):

    * with ``shared``: ``branch = bf16(bf16(branch) +
      bf16(rms_norm(shared) * shared_weight))``, the MoE output of a routed
      branch plus the normalized shared expert;
    * with ``branch``: ``residual = branch_coef * (rms_norm(branch) *
      post_weight) + residual_coef * residual``;
    * ``next_input = out_dtype(rms_norm(residual) * next_weight)``.

    Without ``branch`` only the last step runs, which normalizes the
    embedding for the first layer. ``rms_norm(x) = x * rsqrt(mean(x**2) +
    eps)``; every norm uses ``eps``.

    Args:
        residual: FP32 residual stream ``[rows, width]``.
        next_weight: FP32 gain ``[width]`` of the norm producing the next input.
        eps: Term added to each mean square.
        branch: BF16 or FP32 branch output with ``residual``'s shape, or None.
            FP32 rounds to BF16 first.
        post_weight: FP32 post-norm gain ``[width]``; required with ``branch``.
        branch_coef, residual_coef: FP32 gate coefficients ``[width]``;
            required with ``branch``.
        shared: Shared-expert output before its norm, with ``residual``'s
            shape, or None. Requires ``branch``.
        shared_weight: FP32 shared-expert norm gain ``[width]``; required
            with ``shared``.
        tap: Also return the new residual rounded to BF16 (requires ``branch``).
        out_dtype: Dtype of the next input.

    Returns:
        ``(residual_out, next_input, residual_bf16)``: the new FP32 residual
        (``residual`` itself without ``branch``), the next branch input, and
        the BF16 residual when ``tap`` is set or else None.
    """
    rows_shape = residual.shape
    if residual.ndim != 2 or residual.dtype != torch.float32:
        raise ValueError("Ergo residual must be a 2-D FP32 tensor")
    vectors = [next_weight]
    if branch is not None:
        if branch.shape != rows_shape or branch.dtype not in (
            torch.bfloat16,
            torch.float32,
        ):
            raise ValueError("Ergo branch must match the residual in BF16 or FP32")
        if post_weight is None or branch_coef is None or residual_coef is None:
            raise ValueError("A branch requires its post-norm and gate coefficients")
        vectors += [post_weight, branch_coef, residual_coef]
    elif shared is not None or tap:
        raise ValueError("A shared expert or a tap requires a branch")
    if shared is not None:
        if shared.shape != rows_shape or shared_weight is None:
            raise ValueError("Shared expert rows must match the residual with a gain")
        vectors.append(shared_weight)
    if any(v.shape != rows_shape[1:] or v.dtype != torch.float32 for v in vectors):
        raise ValueError("Ergo boundary gains and coefficients must be FP32 [width]")
    rows = [t for t in (residual, branch, shared) if t is not None]
    if not all(t.is_contiguous() and t.device == residual.device for t in rows):
        raise ValueError("Ergo boundary rows must be contiguous on one device")
    kernel = select_kernel(
        "residual",
        "ergo_residual_norm",
        dense_format_signature(("residual",), (residual.dtype,)),
    )
    return kernel(
        residual,
        next_weight,
        eps,
        branch,
        post_weight,
        branch_coef,
        residual_coef,
        shared,
        shared_weight,
        tap,
        out_dtype,
    )
