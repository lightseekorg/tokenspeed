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

import torch

FA3_KERNELS = ("ppu_flash_attention_qsa_bf16", "ppu_flash_attention_qsa_fp8")


def _kv_aligned_16(cache: torch.Tensor) -> bool:
    return (
        cache.stride(-1) == 1
        and cache.data_ptr() % 16 == 0
        and all(
            stride * cache.element_size() % 16 == 0 for stride in cache.stride()[:-1]
        )
    )


def sparse_layout_traits(
    inputs, max_seqlen_q, sparse_metadata, scales, scalar_scales, forced
):
    """A forced FA3 kernel does not need TileLang or its workspace checks."""
    q, k_cache, v_cache, selected_slots = inputs
    traits = {"kv_aligned_16": _kv_aligned_16(k_cache) and _kv_aligned_16(v_cache)}
    if forced in FA3_KERNELS:
        return traits
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.heuristics import (
        layout_support,
    )

    scale, k_scale, v_scale = scales
    unit_scales = scalar_scales and k_scale in (None, 1.0) and v_scale in (None, 1.0)
    prefer, supported = layout_support(
        q,
        k_cache,
        v_cache,
        selected_slots,
        max_seqlen_q=max_seqlen_q,
        sparse_metadata=sparse_metadata,
        scale=scale,
    )
    traits["prefer_ppu_tilelang"] = prefer
    traits["ppu_tilelang_layout"] = supported and unit_scales
    return traits


def validate_sparse_override(spec, forced, signature, traits, *, matches):
    """Named overrides bypass registry filtering. Only preference is optional."""
    if spec.name == "ppu_tilelang_sparse_qsa":
        error = "PPU TileLang QSA cannot consume this KV or slot layout"
        if not traits.get("ppu_tilelang_layout"):
            raise ValueError(error)
        traits = {**traits, "prefer_ppu_tilelang": True}
    elif forced in FA3_KERNELS:
        error = "PPU FA3 QSA cannot consume this KV or query layout"
    else:
        return
    if signature not in spec.format_signatures or not matches(spec, traits):
        raise ValueError(error)
