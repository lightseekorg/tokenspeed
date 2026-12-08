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

"""Shared fused MLA context-KV projection and scatter helpers for draft models.

Both ``K3DSparkModel`` and MLA ``DFlash2DraftModel`` project target context
rows into every draft layer's latent KV cache in one GEMM (or aligned per-layer
GEMMs when quantized) followed by one ``mla_latent_norm_rope_scatter`` launch.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from tokenspeed_kernel.ops.gemm import mm as kernel_mm
from tokenspeed_kernel.ops.kvcache.triton import (
    LatentPlanes,
    check_mla_latent_geometry,
    mla_latent_norm_rope_scatter,
)

from tokenspeed.runtime.layers.attention.dcp.placement import resolve_cache_slots
from tokenspeed.runtime.layers.dense.unquant import UnquantizedLinearMethod
from tokenspeed.runtime.model_loader.weight_utils import bind_or_copy
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
    TorchMemorySaverAdapter,
)


def stack_mla_latent_norms(
    attns: Sequence[Any],
    existing_weight: torch.Tensor | None,
    existing_eps: torch.Tensor | None,
    *,
    strict: bool,
    label: str,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Stack per-layer ``kv_a_layernorm`` weights and eps for fused writes.

    Updates ``existing_weight`` and ``existing_eps`` in place via
    ``bind_or_copy`` so captured graphs keep valid addresses across reloads.

    Args:
        attns: Attention modules for every draft layer in layer order.
        existing_weight: Previously stacked norm weights, or ``None``.
        existing_eps: Previously stacked norm epsilons, or ``None``.
        strict: If true, raise ``ValueError`` when layers do not share a RoPE
            table. If false, return ``(None, None)`` for unsupported geometry
            or mismatched tables so callers can fall back per layer.
        label: Model name included in validation error messages.

    Returns:
        Tuple ``(weight, eps)`` of stacked tensors, or ``(None, None)`` when
        ``strict`` is false and the layers are ineligible for fused scatter.
    """
    first = attns[0]
    rotary = first.rotary_emb
    shared_rope = rotary is not None and all(
        attn.rotary_emb is not None
        and attn.rotary_emb.cos_sin_cache.data_ptr() == rotary.cos_sin_cache.data_ptr()
        for attn in attns
    )
    if strict:
        if not shared_rope:
            raise ValueError(f"{label} draft layers must share one RoPE table")
    else:
        if (
            not shared_rope
            or int(rotary.cos_sin_cache.shape[-1]) != int(first.qk_rope_head_dim)
            or any(
                attn.kv_lora_scale is not None
                or int(attn.kv_lora_rank) != int(first.kv_lora_rank)
                or int(attn.qk_rope_head_dim) != int(first.qk_rope_head_dim)
                for attn in attns
            )
        ):
            return None, None
        try:
            check_mla_latent_geometry(
                int(first.kv_lora_rank), int(first.qk_rope_head_dim)
            )
        except ValueError:
            return None, None
    weight = torch.stack([attn.kv_a_layernorm.weight.detach() for attn in attns])
    eps = torch.tensor(
        [float(attn.kv_a_layernorm.variance_epsilon) for attn in attns],
        dtype=torch.float32,
        device=weight.device,
    )
    return (
        bind_or_copy(existing_weight, weight),
        bind_or_copy(existing_eps, eps),
    )


def stack_mla_latent_kv_rows(
    attns: Sequence[Any],
    existing_weight: torch.Tensor | None,
) -> torch.Tensor | None:
    """Stack unquantized KV rows of ``fused_qkv_a_proj_with_mqa``.

    Only unquantized BF16/FP16 fused weights stack; quantized layers return
    ``None`` and keep aligned per-layer projections. When ``existing_weight``
    is already bound, it is updated in place via ``bind_or_copy``.

    Args:
        attns: Attention modules for every draft layer in layer order.
        existing_weight: Previously stacked KV weight matrix, or ``None``.

    Returns:
        Stacked ``[L * (kv_lora_rank + qk_rope_head_dim), hidden]`` tensor, or
        ``None`` when any layer is not an unquantized BF16/FP16 fused linear.
    """
    weights: list[torch.Tensor] = []
    for attn in attns:
        fused = attn.fused_qkv_a_proj_with_mqa
        if fused is None:
            return None
        quant_method = getattr(fused, "quant_method", None)
        weight = getattr(fused, "weight", None)
        if (
            weight is None
            or weight.dtype not in (torch.bfloat16, torch.float16)
            or (
                quant_method is not None
                and not isinstance(quant_method, UnquantizedLinearMethod)
            )
        ):
            return None
        weights.append(weight)
    width = int(attns[0].kv_lora_rank) + int(attns[0].qk_rope_head_dim)
    stacked = torch.cat(
        [
            weight.detach()[attn.q_lora_rank : attn.q_lora_rank + width]
            for attn, weight in zip(attns, weights, strict=True)
        ]
    )
    return bind_or_copy(existing_weight, stacked)


def resolve_mla_latent_planes(
    buffers: Sequence[torch.Tensor],
    *,
    cached_planes: LatentPlanes | None,
    cached_key: tuple | None,
    label: str,
) -> tuple[LatentPlanes, tuple]:
    """Return a cached ``LatentPlanes`` pointer table for dense cache buffers.

    Allocates in the memory saver's CPU-backed ``cache_layout`` region so the
    pointer table survives ``weights`` pause/resume without pinning an ordinary
    Torch CUDA allocator segment.

    Args:
        buffers: One dense KV-cache buffer tensor per draft layer.
        cached_planes: Previously built ``LatentPlanes``, or ``None``.
        cached_key: Key matching ``cached_planes``, or ``None``.
        label: Model name included in error messages.

    Returns:
        Tuple ``(planes, key)`` to cache on the caller.

    Raises:
        RuntimeError: If cache buffer addresses change during CUDA graph
            capture.
    """
    if not all(isinstance(buffer, torch.Tensor) for buffer in buffers):
        raise ValueError(f"{label} context writes need dense latent planes")
    key = tuple(
        (buffer.data_ptr(), buffer.dtype, tuple(buffer.shape), buffer.stride())
        for buffer in buffers
    )
    if key == cached_key and cached_planes is not None:
        return cached_planes, key
    device_type = buffers[0].device.type
    if device_type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"The {label} draft cache changed during graph capture; "
            "the eager warmup must write context into the bound pool first."
        )
    saver = TorchMemorySaverAdapter.create(
        enable=device_type != "cpu" and global_server_args_dict["enable_memory_saver"],
        device=device_type,
    )
    with saver.named_region("cache_layout"):
        planes = LatentPlanes.from_buffers(list(buffers))
    return planes, key


def can_fuse_mla_context_write(
    ctx_hidden: torch.Tensor,
    token_to_kv_pool: Any,
    attns: Sequence[Any],
    attn_backend: Any,
    *,
    kv_norm_weight: torch.Tensor | None,
    kv_norm_eps: torch.Tensor | None,
) -> bool:
    """Return whether MLA draft layers can take the fused context-write path.

    Args:
        ctx_hidden: Context hidden states ``[rows, hidden]``.
        token_to_kv_pool: Draft KV cache pool.
        attns: Attention modules for every draft layer in layer order.
        attn_backend: Draft attention backend supplying cache placements.
        kv_norm_weight: Stacked ``kv_a_layernorm`` weights, or ``None``.
        kv_norm_eps: Stacked ``kv_a_layernorm`` epsilons, or ``None``.

    Returns:
        True when CUDA/BF16, stacked norms, compatible cache quant method, and
        uniform layer placement all hold.
    """
    if (
        not ctx_hidden.is_cuda
        or ctx_hidden.dtype != torch.bfloat16
        or kv_norm_weight is None
        or kv_norm_eps is None
        or kv_norm_weight.device != ctx_hidden.device
        or attns[0].rotary_emb.cos_sin_cache.device != ctx_hidden.device
        or token_to_kv_pool.quant_method == "per_token_head"
    ):
        return False
    placement = attn_backend.cache_placement(attns[0].attn_mqa)
    return all(
        attn_backend.cache_placement(attn.attn_mqa) == placement for attn in attns[1:]
    )


def project_mla_context_latent(
    ctx_hidden: torch.Tensor,
    attns: Sequence[Any],
    stacked_weight: torch.Tensor | None,
) -> torch.Tensor:
    """Project pre-norm, pre-RoPE context latents ``[rows, L, W]``.

    Args:
        ctx_hidden: Context hidden states ``[rows, hidden]``.
        attns: Attention modules for every draft layer in layer order.
        stacked_weight: Stacked KV weight matrix, or ``None`` for per-layer
            aligned projections.

    Returns:
        Projected latent tensor of shape ``[rows, len(attns), width]``.
    """
    rows = ctx_hidden.shape[0]
    width = int(attns[0].kv_lora_rank) + int(attns[0].qk_rope_head_dim)
    if (
        stacked_weight is not None
        and stacked_weight.dtype == ctx_hidden.dtype
        and stacked_weight.device == ctx_hidden.device
    ):
        return kernel_mm(ctx_hidden.contiguous(), stacked_weight).view(
            rows, len(attns), width
        )
    # Each layer's rows start 512-byte aligned like a fresh allocation,
    # so cuBLAS gets the problem the per-layer F.linear gave it.
    layer_stride = -(-rows * width // 256) * 256
    latent = ctx_hidden.new_empty((len(attns), layer_stride))
    latent = latent[:, : rows * width]
    for index, attn in enumerate(attns):
        attn.project_latent_rows(ctx_hidden, latent[index].view(rows, width))
    return latent.view(len(attns), rows, width).transpose(0, 1)


def write_fused_mla_context_kv(
    ctx_hidden: torch.Tensor,
    positions: torch.Tensor,
    cache_locs: torch.Tensor,
    token_to_kv_pool: Any,
    attns: Sequence[Any],
    *,
    attn_backend: Any,
    kv_a_weight: torch.Tensor | None,
    kv_norm_weight: torch.Tensor,
    kv_norm_eps: torch.Tensor,
    cached_planes: LatentPlanes | None,
    cached_key: tuple | None,
    label: str,
) -> tuple[LatentPlanes, tuple]:
    """Project, normalize, rotate, and scatter context KV in one fused launch.

    Args:
        ctx_hidden: Context hidden states ``[rows, hidden]``.
        positions: Token positions ``[rows]``.
        cache_locs: Logical KV cache slots ``[rows]``.
        token_to_kv_pool: Draft KV cache pool.
        attns: Attention modules for every draft layer in layer order.
        attn_backend: Draft attention backend supplying cache placements.
        kv_a_weight: Optional stacked KV projection matrix.
        kv_norm_weight: Stacked ``kv_a_layernorm`` weights.
        kv_norm_eps: Stacked ``kv_a_layernorm`` epsilons.
        cached_planes: Previously built ``LatentPlanes``, or ``None``.
        cached_key: Key matching ``cached_planes``, or ``None``.
        label: Model name included in cache validation errors.

    Returns:
        Updated ``(planes, key)`` pair for the caller to cache.
    """
    first = attns[0]
    latent = project_mla_context_latent(ctx_hidden, attns, kv_a_weight)
    placement = attn_backend.cache_placement(first.attn_mqa)
    local_locs, write_mask = resolve_cache_slots(cache_locs, placement)
    targets = [
        token_to_kv_pool.kv_write_target(attn.attn_mqa.layer_id, local_locs, write_mask)
        for attn in attns
    ]
    planes, key = resolve_mla_latent_planes(
        [target.kv_cache for target in targets],
        cached_planes=cached_planes,
        cached_key=cached_key,
        label=label,
    )
    rotary = first.rotary_emb
    # Called directly: the kvcache family's one portable Triton solution
    # has no registry entry.
    mla_latent_norm_rope_scatter(
        latent,
        kv_norm_weight,
        kv_norm_eps,
        rotary.cos_sin_cache,
        positions,
        local_locs,
        planes,
        write_mask=write_mask,
        is_neox=rotary.is_neox_style,
        sanitize=targets[0].sanitize,
    )
    return planes, key
