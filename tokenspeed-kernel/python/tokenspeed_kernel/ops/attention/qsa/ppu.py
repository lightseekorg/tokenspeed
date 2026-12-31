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

"""PPU QSA registration and bridges to shared kernel selection and workspace."""

from __future__ import annotations

from functools import partial

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel._triton import _IS_PPU
from tokenspeed_kernel.import_ref import ImportRef
from tokenspeed_kernel.ops.tuning import get_decode_warmup_bounds, is_warming_up
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    max_active_ctas,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import (
    resolve_kernel_override,
    select_kernel,
    spec_matches_traits,
)
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from tokenspeed_kernel.workspace import zeroed_state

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


sparse_override = partial(resolve_kernel_override, "attention", "qsa_sparse_attention")


def resolve_ppu_qsa_backend(backend: str, kv_dtype: torch.dtype) -> str | None:
    """Resolve a service-level QSA backend once for each target or draft leaf."""
    if backend == "auto":
        return None
    if backend == "tilelang":
        name = "ppu_tilelang_sparse_qsa"
    elif backend == "fa3" and kv_dtype in (torch.float8_e4m3fn, torch.bfloat16):
        suffix = "fp8" if kv_dtype == torch.float8_e4m3fn else "bf16"
        name = f"ppu_flash_attention_qsa_{suffix}"
    else:
        raise ValueError(f"Unsupported QSA backend {backend!r} for KV dtype {kv_dtype}")
    effective = sparse_override(name)
    if effective != name:
        raise ValueError(
            f"--qsa-backend {backend} conflicts with kernel override {effective!r}"
        )
    return name


def _flash_available():
    return has_optional_package("flash_attn_interface")


def _sparse_signature(q, kv):
    return format_signature(
        q=dense_tensor_format(q),
        k_cache=dense_tensor_format(kv),
        v_cache=dense_tensor_format(kv),
    )


_FP8_SIGNATURES = frozenset(
    _sparse_signature(q, torch.float8_e4m3fn)
    for q in (torch.bfloat16, torch.float8_e4m3fn)
)
_BF16_SIGNATURES = frozenset({_sparse_signature(torch.bfloat16, torch.bfloat16)})


_register_sparse = partial(
    register_kernel,
    "attention",
    "qsa_sparse_attention",
    solution="ppu",
    capability=PPU_QSA_CAPABILITY,
)


@_register_sparse(
    name="ppu_flash_attention_qsa_fp8",
    signatures=_FP8_SIGNATURES,
    traits=_COMMON_TRAITS,
    availability=_flash_available,
    features={"cuda_graph", "q_scale"},
    priority=Priority.PERFORMANT,
)
@_register_sparse(
    name="ppu_flash_attention_qsa_bf16",
    signatures=_BF16_SIGNATURES,
    traits={**_COMMON_TRAITS, "unscaled_kv": frozenset({True})},
    availability=_flash_available,
    features={"cuda_graph"},
    priority=Priority.PERFORMANT,
)
def ppu_flash_attention_qsa(*args, **kwargs):
    from tokenspeed_kernel_ppu.ops.attention.qsa.metadata import flash_attention

    return flash_attention(*args, warming_up=is_warming_up(), **kwargs)


def _tilelang_available():
    if not current_platform().is_ppu:
        return False
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.common import is_available

    return is_available()


ppu_tilelang_sparse_qsa = _register_sparse(
    name="ppu_tilelang_sparse_qsa",
    signatures=_FP8_SIGNATURES | _BF16_SIGNATURES,
    traits={
        **_COMMON_TRAITS,
        "ppu_tilelang_layout": frozenset({True}),
        "prefer_ppu_tilelang": frozenset({True}),
    },
    availability=_tilelang_available,
    features={"cuda_graph", "qsa_sparse_metadata", "q_scale"},
    priority=Priority.PERFORMANT + 1,
)(
    partial(
        ImportRef(
            "tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.op",
            "run_sparse_attention",
        ),
        zeroed_state=zeroed_state,
        flash_attention=ppu_flash_attention_qsa,
    )
)


_TOPK_CAPABILITY = CapabilityRequirement(vendors=frozenset({"thead"}))
_register_blocks = partial(
    register_kernel, "attention", solution="ppu", priority=Priority.SPECIALIZED
)
_register_blocks(
    "qsa_block_topk_select",
    name="ppu_qsa_block_topk_select",
    capability=_TOPK_CAPABILITY,
    signatures=frozenset({format_signature(logits=dense_tensor_format(torch.float32))}),
    traits={"topk": frozenset({512})},
    features={"logits"},
)(
    ImportRef(
        "tokenspeed_kernel_ppu.ops.attention.qsa.topk", "ppu_qsa_block_topk_select"
    )
)


def score_blocks_into(inputs, logits, page_size, queries_per_request):
    """Fill a PPU score tile supplied by the logits or streaming path."""
    from tokenspeed_kernel.ops.attention.qsa.triton import _score_grid
    from tokenspeed_kernel_ppu.ops.attention.qsa.scores import (
        score_blocks_into as launch,
    )

    launch(
        *inputs,
        logits,
        page_size=page_size,
        queries_per_request=queries_per_request,
        score_grid=_score_grid,
        max_active_ctas=max_active_ctas,
        sm_count=current_platform().sm_count,
        warming=is_warming_up(),
    )
    return logits


def _index_signature(dtype):
    return format_signature(
        query=dense_tensor_format(dtype), key_cache=dense_tensor_format(dtype)
    )


_register_blocks(
    "qsa_block_scores",
    name="ppu_qsa_block_scores",
    capability=PPU_QSA_CAPABILITY,
    signatures=frozenset({_index_signature(torch.float8_e4m3fn)}),
    traits={"ppu_grouped_scores": frozenset({True})},
    features={"logits"},
)(
    partial(
        ImportRef("tokenspeed_kernel_ppu.ops.attention.qsa.topk", "grouped_scores"),
        current_platform=current_platform,
        is_warming_up=is_warming_up,
        warmup_score=score_blocks_into,
    )
)
_register_blocks(
    "qsa_block_topk_stream",
    name="ppu_qsa_block_topk_stream",
    capability=_TOPK_CAPABILITY,
    signatures=frozenset(
        _index_signature(dtype)
        for dtype in (torch.bfloat16, torch.float16, torch.float8_e4m3fn)
    ),
    traits={"block_topk": frozenset({512}), "ppu_stream_fits": frozenset({True})},
    features={"stream"},
)(
    partial(
        ImportRef("tokenspeed_kernel_ppu.ops.attention.qsa.topk", "stream_topk"),
        score_tile_into=score_blocks_into,
    )
)


def _select_stream(inputs, **options):
    query, key_cache = inputs[:2]
    return select_kernel(
        "attention",
        "qsa_block_topk_stream",
        format_signature(
            query=dense_tensor_format(query.dtype),
            key_cache=dense_tensor_format(key_cache.dtype),
        ),
        **options,
    )


def _supports_native():
    return PPU_QSA_CAPABILITY.satisfied_by(current_platform())


if _IS_PPU:
    from tokenspeed_kernel.ops.attention.qsa import select_qsa_sparse_attention_kernel
    from tokenspeed_kernel_ppu.ops.attention import qsa
    from tokenspeed_kernel_ppu.ops.attention.qsa import dispatch

    sparse_layout_traits = qsa.sparse_layout_traits
    validate_sparse_override = partial(
        qsa.validate_sparse_override, matches=spec_matches_traits
    )
    warmup_sparse = partial(
        ImportRef(
            "tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.op", "warmup_decode"
        ),
        select_kernel=select_qsa_sparse_attention_kernel,
        warmup_bounds=get_decode_warmup_bounds,
        sparse_override=sparse_override,
        zeroed_state=zeroed_state,
    )
    can_group_scores = partial(
        dispatch.can_group_scores,
        resolve_override=resolve_kernel_override,
        supports_native=_supports_native,
    )
    stream_blocks = partial(
        dispatch.stream_blocks,
        select_kernel=_select_stream,
        resolve_override=resolve_kernel_override,
        supports_native=_supports_native,
        is_warming_up=is_warming_up,
    )
