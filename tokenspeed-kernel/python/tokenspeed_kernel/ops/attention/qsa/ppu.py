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

"""PPU FlashAttention adapter for direct-slot QSA."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from tokenspeed_kernel.thirdparty.sail_attention import available, qsa_attention

_COMMON_TRAITS = {
    "head_dim": frozenset({256}),
    "value_head_dim": frozenset({256}),
    "equal_head_dims": frozenset({True}),
    "q_heads_per_kv": frozenset(range(1, 33)),
    "scalar_scales": frozenset({True}),
    "kv_aligned_16": frozenset({True}),
}
PPU_QSA_CAPABILITY = CapabilityRequirement(
    vendors=frozenset({"thead"}), min_arch_version=ArchVersion(1, 5)
)


@register_kernel(
    "attention",
    "qsa_sparse_attention",
    name="ppu_flash_attention_qsa_fp8",
    solution="ppu",
    capability=PPU_QSA_CAPABILITY,
    signatures=frozenset(
        {
            format_signature(
                q=dense_tensor_format(query_dtype),
                k_cache=dense_tensor_format(torch.float8_e4m3fn),
                v_cache=dense_tensor_format(torch.float8_e4m3fn),
            )
            for query_dtype in (torch.bfloat16, torch.float8_e4m3fn)
        }
    ),
    traits=_COMMON_TRAITS,
    availability=available,
    features={"cuda_graph", "q_scale"},
    priority=Priority.PERFORMANT,
)
@register_kernel(
    "attention",
    "qsa_sparse_attention",
    name="ppu_flash_attention_qsa_bf16",
    solution="ppu",
    capability=PPU_QSA_CAPABILITY,
    signatures=frozenset(
        {
            format_signature(
                q=dense_tensor_format(torch.bfloat16),
                k_cache=dense_tensor_format(torch.bfloat16),
                v_cache=dense_tensor_format(torch.bfloat16),
            )
        }
    ),
    traits={**_COMMON_TRAITS, "unscaled_kv": frozenset({True})},
    availability=available,
    features={"cuda_graph"},
    priority=Priority.PERFORMANT,
)
def ppu_flash_attention_qsa(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    selected_slots: torch.Tensor,
    *,
    scale: float,
    max_seqlen_q: int,
    metadata_capacity_rows: int | None,
    k_scale: float | None,
    v_scale: float | None,
    q_scale: float | None = None,
) -> torch.Tensor:
    """Run SDK QSA on independent query rows, including compact MTP rows.

    Non-positive selected slots are padding. FP8 K/V use scalar descales and
    also round Q to E4M3FN with unit scale before native attention.
    """
    del max_seqlen_q, metadata_capacity_rows
    if q_scale is not None:
        scale *= q_scale
    if selected_slots.dtype not in (torch.int32, torch.int64):
        raise TypeError("PPU QSA slots must be int32 or int64")
    rows, width = selected_slots.shape
    if rows == 0 or width == 0:
        dtype = torch.bfloat16 if q.dtype is torch.float8_e4m3fn else q.dtype
        return torch.zeros_like(q, dtype=dtype)
    from tokenspeed_kernel_ppu.ops.attention.qsa.metadata import (
        prepare_metadata,
        sparse_decode_splits,
    )

    slots, counts, cu_seqlens_q, q_descale, k_descale, v_descale = prepare_metadata(
        q,
        k_cache,
        selected_slots,
        k_scale=k_scale,
        v_scale=v_scale,
        warming_up=is_warming_up(),
    )
    return qsa_attention(
        q,
        k_cache,
        v_cache,
        slots,
        counts,
        scale=scale,
        cu_seqlens_q=cu_seqlens_q,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        num_splits=sparse_decode_splits(q, k_cache, width),
    )
