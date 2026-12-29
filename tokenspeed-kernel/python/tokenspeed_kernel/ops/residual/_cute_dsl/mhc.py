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

"""CuTe DSL implementation of the shifted mHC boundary for V4.1 decode."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from threading import Lock

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

_FORMAT = format_signature(
    residual=dense_tensor_format(torch.bfloat16),
    packed_weight=dense_tensor_format(torch.int32),
)
# Compiled functions only. Canonical and packed weights belong to the model.
_plans: dict[tuple[torch.device, int, int, bool], tuple[Callable, ...]] = {}
_compile_lock = Lock()


@cache
def _supports_device(device: torch.device) -> bool:
    if not (
        device.type == "cuda"
        and current_platform().is_nvidia
        and torch.cuda.get_device_capability(device) in ((10, 0), (10, 3), (10, 7))
        and has_optional_package("cutlass", "cutlass.cute", "tvm_ffi")
    ):
        return False
    from cutlass.utils.hardware_info import HardwareInfo
    from tokenspeed_kernel.thirdparty.cute_dsl.mhc_boundary import CLUSTER

    with torch.cuda.device(device):
        return HardwareInfo(device.index).get_max_active_clusters(CLUSTER) > 0


def prepare_mhc_decode_weight(
    weight: torch.Tensor,
    sinkhorn_iters: int,
    *,
    out: torch.Tensor | None,
) -> torch.Tensor | None:
    """Pack a mixer and warm the single-wave decode kernels.

    Args:
        weight: FP32 mixer of shape [24, 4 * 5120] on a supported CUDA device.
        sinkhorn_iters: Positive number of Sinkhorn iterations.
        out: Packed buffer to refresh in place for CUDA Graph replay, or None
            for first-time preparation.

    Returns:
        The packed buffer, or None for unsupported inputs when out is None.

    Raises:
        ValueError: If a refresh has unsupported inputs or an incompatible out
            buffer.
    """
    if (
        weight.shape != (24, 4 * 5120)
        or weight.dtype != torch.float32
        or sinkhorn_iters < 1
        or not _supports_device(weight.device)
    ):
        if out is not None:
            raise ValueError("The loaded mHC mixer no longer fits its captured layout")
        return None
    from tokenspeed_kernel.thirdparty.cute_dsl import mhc_boundary

    hidden = weight.shape[1] // mhc_boundary.MULT
    enable_pdl = pdl_enabled()
    key = (weight.device, hidden, sinkhorn_iters, enable_pdl)
    if key not in _plans:
        with _compile_lock, torch.cuda.device(weight.device):
            if key not in _plans:
                _plans[key] = tuple(
                    mhc_boundary.compile_mhc_boundary(
                        hidden, sinkhorn_iters, tile, enable_pdl
                    )
                    for tile in range(1, mhc_boundary.TILE + 1)
                )
    packed = mhc_boundary.prepare_boundary_weight(weight)
    if out is None:
        return packed
    if (
        out.shape != packed.shape
        or out.dtype != packed.dtype
        or out.device != packed.device
    ):
        raise ValueError("The loaded mHC mixer no longer fits its captured layout")
    out.copy_(packed)
    return out


def try_mhc_decode_boundary(
    x: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Complete the post, normalize with the carried pre-mix, and derive the consumer mixes.

    Inputs and output order match try_mhc_shifted_post_pre_norm, with the
    canonical FP32 mixer replaced by the fragments from prepare_mhc_decode_weight.
    Returns None when this row layout is outside the fused kernel's contract.
    """
    if x.ndim != 2:
        return None
    rows, hidden = x.shape
    if (x.device, hidden, sinkhorn_iters, pdl_enabled()) not in _plans:
        return None
    from tokenspeed_kernel.thirdparty.cute_dsl import mhc_boundary

    if not 0 < rows <= mhc_boundary.SINGLE_WAVE_ROWS:
        return None
    operands = (
        (x, (rows, hidden), torch.bfloat16),
        (residual, (rows, 4, hidden), torch.bfloat16),
        (pre, (rows, 4), torch.float32),
        (post, (rows, 4), torch.float32),
        (comb, (rows, 4, 4), torch.float32),
        (packed_weight, mhc_boundary.boundary_weight_shape(hidden), torch.int32),
        (scale, (3,), torch.float32),
        (base, (24,), torch.float32),
        (norm_weight, (hidden,), torch.bfloat16),
    )
    if any(
        t.shape != shape
        or t.dtype != dtype
        or t.device != x.device
        or not t.is_contiguous()
        or t.data_ptr() % 16
        for t, shape, dtype in operands
    ):
        return None
    try:
        kernel = select_kernel(
            "residual",
            "mhc_shifted_post_pre_norm",
            _FORMAT,
            traits=None,
            override=None,
            solution=None,
        )
    except NoKernelFoundError:
        return None
    return kernel(
        x,
        residual,
        pre,
        post,
        comb,
        packed_weight,
        scale,
        base,
        rms_eps,
        hc_eps,
        sinkhorn_iters,
        norm_weight,
        norm_eps,
    )


@register_kernel(
    "residual",
    "mhc_shifted_post_pre_norm",
    name="cute_dsl_mhc_shifted_post_pre_norm",
    solution="cute_dsl",
    features={"cuda_graph"},
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(10, 0),
        max_arch_version=ArchVersion(10, 7),
        vendors=frozenset({"nvidia"}),
    ),
    signatures=frozenset({_FORMAT}),
    priority=Priority.SPECIALIZED,
)
def cute_dsl_mhc_shifted_post_pre_norm(
    x,
    residual,
    pre,
    post,
    comb,
    weight,
    scale,
    base,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    norm_weight,
    norm_eps,
):
    from tokenspeed_kernel.thirdparty.cute_dsl.mhc_boundary import boundary_tile

    rows, hidden = x.shape
    plan = _plans[x.device, hidden, sinkhorn_iters, pdl_enabled()][
        boundary_tile(rows) - 1
    ]
    new_residual = torch.empty_like(residual)
    normalized = torch.empty_like(x)
    new_pre = torch.empty_like(pre)
    new_post = torch.empty_like(post)
    new_comb = torch.empty_like(comb)
    with torch.cuda.device(x.device):
        plan(
            x,
            residual,
            post,
            comb.view(rows, 16),
            pre,
            weight,
            scale,
            base,
            norm_weight,
            new_residual,
            normalized,
            new_pre,
            new_post,
            new_comb.view(rows, 16),
            rms_eps,
            hc_eps,
            hc_eps,
            2.0,
            norm_eps,
        )
    return new_residual, normalized, new_pre, new_post, new_comb
