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


"""Ascend TileKernels for unjoined hyper-connection stages."""

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.import_ref import ImportRef
from tokenspeed_kernel.platform import CapabilityRequirement, current_platform
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import (
    dense_tensor_format,
    format_signature,
    format_signatures,
)

if current_platform().is_ascend_950 and all(
    has_optional_package(lib) for lib in ("tile_kernels", "deep_gemm")
):
    bf16 = dense_tensor_format(torch.bfloat16)
    fp32 = dense_tensor_format(torch.float32)
    for mode, signature, traits in (
        (
            "mhc_post",
            format_signature(hidden_states=bf16, residual=bf16, post=fp32, comb=fp32),
            {"hc_mult": frozenset({4})},
        ),
        (
            "mhc_apply_pre",
            format_signature(residual=bf16, pre=fp32),
            {"hc_mult": frozenset({4})},
        ),
        (
            "mhc_apply_pre_fp8_group32",
            format_signature(residual=bf16, pre=fp32),
            {"hc_mult": frozenset({4}), "scale_layout": frozenset({"canonical"})},
        ),
        (
            "mhc_mixes",
            format_signature(residual=bf16),
            # Prenorm projects four streams in whole 256-element K blocks.
            {"hidden_size_align": frozenset({64})},
        ),
        (
            "normalized_dot_gate",
            format_signature(residual=bf16),
            {"hidden_size_align": frozenset({128})},
        ),
    ):
        name = f"ascend_tile_{mode}"
        register_kernel(
            "residual",
            mode,
            name=name,
            solution="tile_kernels",
            signatures=frozenset({signature}),
            traits=traits,
            capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
            priority=Priority.PERFORMANT,
        )(ImportRef("tokenspeed_kernel.thirdparty.ascend.mhc", name))


@triton.jit(do_not_specialize=["N", "S0", "S1", "VOCAB", "ID_STRIDE"])
def _ascend_mhc_init_kernel(
    X,
    Ids,
    VOCAB,
    ID_STRIDE,
    Y,
    Pre,
    N,
    S0,
    S1,
    H: tl.constexpr,
    HC: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    lane = tl.arange(0, COLS)
    # Each input tile stays in local memory while all residual streams are
    # written. Batch the small input-mix writes separately for contiguous DMA.
    width_tiles = tl.cdiv(H, COLS)
    for tile in range(
        tl.program_id(0).to(tl.int64),
        tl.cdiv(N.to(tl.int64), ROWS) * width_tiles,
        tl.num_programs(0),
    ):
        r = tile // width_tiles * ROWS + tl.arange(0, ROWS)
        h = (tile % width_tiles) * COLS + lane
        live = (r[:, None] < N) & (h[None, :] < H)
        src = r
        if Ids is not None:
            token = tl.load(Ids + r * ID_STRIDE, r < N, 0).to(tl.int64)
            src = tl.minimum(tl.maximum(token, 0), VOCAB - 1)
        emb = tl.load(X + src[:, None] * S0 + h[None, :] * S1, live, 0)
        for c in tl.static_range(HC):
            tl.store(Y + (r[:, None] * HC + c) * H + h[None, :], emb, live)
    mix_elements = N.to(tl.int64) * HC
    for mix_tile in range(
        tl.program_id(0).to(tl.int64), tl.cdiv(mix_elements, 128), tl.num_programs(0)
    ):
        offset = mix_tile * 128 + tl.arange(0, 128)
        tl.store(Pre + offset, (offset % HC == 0).to(tl.float32), offset < mix_elements)


@register_kernel(
    "residual",
    "mhc_init",
    name="ascend_triton_mhc_init",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
    signatures=format_signatures(
        ("hidden",), "dense", {torch.bfloat16, torch.float16, torch.float32}
    ),
    priority=Priority.PORTABLE,
)
def ascend_triton_mhc_init(hidden, hc_mult):
    """Initialize all residual streams and their one-hot input mix in one launch."""
    return _ascend_init_streams(hidden, None, hc_mult, hidden.shape[0])


@register_kernel(
    "residual",
    "mhc_embedding",
    name="ascend_triton_mhc_embedding",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
    signatures=format_signatures(
        ("hidden",), "dense", {torch.bfloat16, torch.float16, torch.float32}
    ),
    priority=Priority.PORTABLE,
)
def ascend_triton_mhc_embedding(hidden, ids, hc_mult, vocab):
    return _ascend_init_streams(hidden, ids, hc_mult, vocab)


def _ascend_init_streams(hidden, ids, hc_mult, vocab):
    rows = hidden.shape[0] if ids is None else ids.numel()
    width = hidden.shape[1]
    residual = hidden.new_empty((rows, hc_mult, width))
    pre = torch.empty((rows, hc_mult), dtype=torch.float32, device=hidden.device)
    if rows:
        cols = min(8192, triton.next_power_of_2(width))
        row_tile = min(32, 65536 // (cols * hidden.element_size()))
        tiles = triton.cdiv(rows, row_tile) * triton.cdiv(width, cols)
        cores = torch.npu.get_device_properties(hidden.device).vector_core_num
        _ascend_mhc_init_kernel[(min(tiles, cores),)](
            hidden,
            ids,
            vocab,
            0 if ids is None else ids.stride(0),
            residual,
            pre,
            rows,
            *hidden.stride(),
            width,
            hc_mult,
            row_tile,
            cols,
        )
    return residual, pre
