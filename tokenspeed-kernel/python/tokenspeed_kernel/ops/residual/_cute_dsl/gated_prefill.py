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
#
"""Fused branch injection and gated residual mixing for large prefills."""

import torch
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import resolve_kernel_override, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

_MODE = "gated_residual_prefill"
_NAME = "cute_dsl_gated_residual_prefill"
_SIGNATURE = format_signature(residual=dense_tensor_format(torch.bfloat16))
_SUPPORTED_CAPABILITIES = frozenset({(10, 0), (10, 3), (10, 7)})
_BRANCHES = 4
_SUPPORTED_RANKS = (256, 320)


def _packed_rows(rank: int) -> int:
    # Both ranks fill whole 32-column MMA tiles. Four inject logits need one more.
    return rank + 32


def _enabled_on(device: torch.device) -> bool:
    return (
        resolve_kernel_override("residual", _MODE, None) == _NAME
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device) in _SUPPORTED_CAPABILITIES
    )


def _supports_hidden_size(hidden: int) -> bool:
    # Each of the two transform warp groups preloads one 64-column K tile.
    return hidden >= 128 and hidden % 64 == 0


def gated_residual_prefill_packed_rows(
    projection_weight: torch.Tensor, hc_count: int, hidden_size: int, hc_lowrank: int
) -> int | None:
    """Return the packed row count for an opted-in projection, or None.

    The BF16 source contains the down and injection projections for
    `hc_count` branches with width `hidden_size` and rank `hc_lowrank`.
    """
    if (
        hc_count != _BRANCHES
        or hc_lowrank not in _SUPPORTED_RANKS
        or not _supports_hidden_size(hidden_size)
        or projection_weight.shape[1:] != (hc_count * hidden_size,)
        or projection_weight.shape[0] < hc_lowrank + hc_count
        or projection_weight.dtype != torch.bfloat16
        or not _enabled_on(projection_weight.device)
    ):
        return None
    return _packed_rows(hc_lowrank)


def try_gated_residual_prefill(
    block_output: torch.Tensor,
    hyper_input: torch.Tensor,
    inject_logits: torch.Tensor,
    previous_gate: torch.Tensor | None,
    packed_projection: torch.Tensor,
    norm_weight: torch.Tensor,
    packed_norm: torch.Tensor,
    up_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Inject the block output into the residual branches and mix the next input.

    Takes BF16 block output [T,H], residual [T,C*H] and inject logits [T,C].
    A previous fused site can supply its FP32 gate directly. Packed weights
    come from model initialization, including the raw and offset norm vectors,
    the unscaled down/inject projection and the ordinary up projection [C*H,R].
    Returns the mixed input, updated residual, FP32 gate and BF16 inject logits.
    Returns None when the row count or tensor layout calls for the standard mixer.
    """
    if block_output.ndim != 2 or up_weight.ndim != 2:
        return None
    rows, hidden = block_output.shape
    rank = up_weight.shape[1]
    # At small row counts the first projection needs enough work and four-way
    # split-K: each part gets an even number of 64-column tiles.
    min_rows = 1536 if hidden >= 2048 and hidden % 512 == 0 else 3072
    if (
        rows < min_rows
        or rank not in _SUPPORTED_RANKS
        or not _supports_hidden_size(hidden)
        or not _enabled_on(block_output.device)
    ):
        return None
    width = hidden * _BRANCHES
    # Both projections pass raw addresses to TMA and vector loads.
    device = block_output.device

    def matches(tensor, shape, dtype):
        return (
            tensor.device == device
            and tensor.dtype == dtype
            and tensor.shape == shape
            and tensor.is_contiguous()
            and tensor.data_ptr() % 16 == 0
        )

    if not (
        matches(block_output, (rows, hidden), torch.bfloat16)
        and matches(hyper_input, (rows, width), torch.bfloat16)
        and matches(packed_projection, (_packed_rows(rank), width), torch.bfloat16)
        and matches(norm_weight, (width,), torch.bfloat16)
        and matches(packed_norm, (width,), torch.float32)
        and matches(up_weight, (width, rank), torch.bfloat16)
        and inject_logits.shape == (rows, _BRANCHES)
        and inject_logits.device == device
        and inject_logits.dtype == torch.bfloat16
        and (
            previous_gate is None
            or matches(previous_gate, (rows, _BRANCHES), torch.float32)
        )
    ):
        return None
    kernel = select_kernel("residual", _MODE, _SIGNATURE)
    return kernel(
        block_output,
        hyper_input,
        inject_logits,
        previous_gate,
        packed_projection,
        norm_weight,
        packed_norm,
        up_weight,
        eps,
    )


@register_kernel(
    "residual",
    _MODE,
    name=_NAME,
    solution="cute_dsl",
    capability=CapabilityRequirement(
        vendors=frozenset({"nvidia"}),
        min_arch_version=ArchVersion(10, 0),
        max_arch_version=ArchVersion(10, 7),
    ),
    signatures=frozenset({_SIGNATURE}),
    priority=Priority.SPECIALIZED,
)
def cute_dsl_gated_residual_prefill(
    block_output,
    hyper_input,
    inject_logits,
    previous_gate,
    packed_projection,
    norm_weight,
    packed_norm,
    up_weight,
    eps,
):
    from tokenspeed_kernel.thirdparty.cute_dsl.hyperconnection.first import (
        first_projection,
    )
    from tokenspeed_kernel.thirdparty.cute_dsl.hyperconnection.up import up_gate_mean

    gate = previous_gate
    if gate is None:
        # The first projection reads a row-major gate through its raw pointer.
        gate = inject_logits.to(torch.float32, memory_format=torch.contiguous_format)
        gate.sigmoid_().mul_(2)
    combined, low, totals, rstd, next_gate = first_projection(
        block_output,
        hyper_input,
        gate,
        packed_projection,
        norm_weight,
        eps,
        up_weight.shape[1],
    )
    mixed = up_gate_mean(low, up_weight.t(), combined, rstd, packed_norm, gate.shape[1])
    return mixed, combined, next_gate, (totals * (1.0 / gate.shape[1])).bfloat16()
