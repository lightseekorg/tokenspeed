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

"""Run both sparse attention cores of a repeat visit in one launch, then its value launch."""

import torch
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.attention import (
    _copy_kv_to_shared,
    _dsa_online_softmax,
    _dsa_score_4x128,
    _dsa_store_output,
    _dsa_value_4x128,
    _kv_needs_wide_offsets,
    _value_output_layout,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import dims
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop.repeat_value import (
    SPLITS,
    launch_gluon_glm_loop_repeat_value_gfx950,
)

_TILE_K = 32


def _launch_metadata(grid, kernel, args):
    """Count a full selection per token and one query per program."""
    tokens, heads = args["num_tokens"], args["HEADS"]
    width = args["D_V"] + args["D_ROPE"]
    slots = args["HISTORY_SLOTS"] + args["WINDOW_SLOTS"]
    outputs = ("partial_out", "partial_lse", "window_out", "window_lse")
    return {
        "name": f"{kernel.name} (rows={tokens})",
        "flops": 2 * tokens * heads * slots * (width + args["D_V"]),
        "bytes": tokens * slots * (width * args["history_kv"].element_size() + 4)
        + grid[0] * heads * width * args["query"].element_size()
        + sum(args[name].nbytes for name in outputs),
    }


# Mixed batches can offset the selection tensors.
@gluon.jit(
    launch_metadata=_launch_metadata,
    do_not_specialize=("num_tokens",),
    do_not_specialize_on_alignment=(
        "history_slots",
        "history_lens",
        "window_slots",
        "window_lens",
    ),
)
def gluon_glm_loop_repeat_core_gfx950(
    query,
    history_kv,
    history_slots,
    history_lens,
    window_kv,
    window_slots,
    window_lens,
    partial_out,
    partial_lse,
    window_out,
    window_lse,
    scale,
    num_tokens,
    HEADS: gl.constexpr,
    D_V: gl.constexpr,
    D_ROPE: gl.constexpr,
    HISTORY_SLOTS: gl.constexpr,
    WINDOW_SLOTS: gl.constexpr,
    SPLITS: gl.constexpr,
    TILE_K: gl.constexpr,
    KV_WIDE: gl.constexpr,
):
    """The BF16 dense core of the regular decode, bit for bit, over two key sources.

    Programs ``[0, num_tokens)`` attend a token's window without a split. The others attend one of ``SPLITS`` parts of a
    token's history. All tensors are contiguous. ``partial_out`` is FP32 ``[tokens, HEADS, SPLITS, D_V]``, ``window_out``
    BF16 ``[tokens, HEADS, D_V]``. The LSEs have the same leading dimensions.
    """
    BLOCK_H: gl.constexpr = 16
    D_KV: gl.constexpr = D_V + D_ROPE
    mfma_qk: gl.constexpr = gl.amd.cdna4.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 16], transposed=True, warps_per_cta=[1, 4]
    )
    mfma_s: gl.constexpr = gl.amd.cdna4.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 16], transposed=True, warps_per_cta=[4, 1]
    )
    mfma_acc: gl.constexpr = gl.amd.cdna4.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 16],
        transposed=True,
        warps_per_cta=[1, 4],
        tiles_per_warp=[1, 2],
    )
    scalar_layout: gl.constexpr = gl.SliceLayout(1, mfma_qk)
    out_layout: gl.constexpr = _value_output_layout(BLOCK_H)
    dot_q: gl.constexpr = gl.DotOperandLayout(0, mfma_qk, k_width=8)
    dot_k: gl.constexpr = gl.DotOperandLayout(1, mfma_qk, k_width=8)
    dot_p: gl.constexpr = gl.DotOperandLayout(0, mfma_acc, k_width=4)
    dot_v: gl.constexpr = gl.DotOperandLayout(1, mfma_acc, k_width=4)

    blk_qlora: gl.constexpr = gl.BlockedLayout([1, 8], [1, 64], [4, 1], [1, 0])
    blk_qrope: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [4, 1], [1, 0])
    blk_klora: gl.constexpr = gl.BlockedLayout([8, 1], [64, 1], [1, 4], [0, 1])
    blk_krope: gl.constexpr = gl.BlockedLayout([2, 1], [32, 2], [1, 4], [0, 1])
    sh_qlora: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[512, 16]], [BLOCK_H, D_V], [1, 0]
    )
    sh_klora: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[512, 16]], [D_V, TILE_K], [0, 1]
    )
    sh_qrope: gl.constexpr = gl.SwizzledSharedLayout(
        vec=8, per_phase=2, max_phase=8, order=[1, 0]
    )
    sh_krope: gl.constexpr = gl.SwizzledSharedLayout(
        vec=8, per_phase=2, max_phase=8, order=[0, 1]
    )
    sh_probs: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[TILE_K, 8]], [BLOCK_H, TILE_K], [1, 0]
    )
    sh_index: gl.constexpr = gl.SwizzledSharedLayout(
        vec=1, per_phase=1, max_phase=1, order=[0]
    )

    pid = gl.program_id(0)
    in_window = pid < num_tokens
    token = pid % num_tokens
    split = gl.where(in_window, 0, pid // num_tokens - 1)
    row_splits = gl.where(in_window, 1, SPLITS)
    width = gl.where(in_window, WINDOW_SLOTS, HISTORY_SLOTS)
    kv = gl.where(in_window, window_kv, history_kv)
    slots = gl.where(in_window, window_slots, history_slots) + token * width
    valid_len = gl.load(gl.where(in_window, window_lens, history_lens) + token)
    total_tiles = gl.cdiv(gl.minimum(gl.maximum(valid_len, 0), width), TILE_K)
    tile_start = (split * total_tiles) // row_splits
    tile_end = ((split + 1) * total_tiles) // row_splits
    has_tiles = tile_start < tile_end
    num_tiles = gl.maximum(tile_end - tile_start, 1)

    smem_qlora = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_H, D_V], sh_qlora)
    smem_qrope = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_H, D_ROPE], sh_qrope)
    q_base = token * (HEADS * D_KV)
    offs_h = gl.arange(0, BLOCK_H, layout=gl.SliceLayout(1, blk_qlora))
    offs_v = gl.arange(0, D_V, layout=gl.SliceLayout(0, blk_qlora))
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        smem_qlora,
        query,
        q_base + offs_h[:, None] * D_KV + offs_v[None, :],
        mask=(offs_h < HEADS)[:, None],
    )
    offs_h = gl.arange(0, BLOCK_H, layout=gl.SliceLayout(1, blk_qrope))
    offs_v = gl.arange(0, D_ROPE, layout=gl.SliceLayout(0, blk_qrope))
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        smem_qrope,
        query,
        q_base + offs_h[:, None] * D_KV + D_V + offs_v[None, :],
        mask=(offs_h < HEADS)[:, None],
    )
    gl.amd.cdna4.async_copy.commit_group()

    smem_krope = gl.allocate_shared_memory(gl.bfloat16, [2, D_ROPE, TILE_K], sh_krope)
    smem_klora = gl.allocate_shared_memory(gl.bfloat16, [2, D_V, TILE_K], sh_klora)
    smem_probs = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_H, TILE_K], sh_probs)
    smem_index = gl.allocate_shared_memory(gl.int32, [2, 64], sh_index)
    lora_keys = gl.arange(0, TILE_K, layout=gl.SliceLayout(0, blk_klora))
    rope_keys = gl.arange(0, TILE_K, layout=gl.SliceLayout(0, blk_krope))
    score_keys = gl.arange(0, TILE_K, layout=gl.SliceLayout(0, mfma_qk))
    index_keys = gl.arange(0, 64, layout=gl.BlockedLayout([1], [64], [4], [0]))
    lora_dims = gl.arange(0, D_V, layout=gl.SliceLayout(1, blk_klora))
    rope_dims = gl.arange(0, D_ROPE, layout=gl.SliceLayout(1, blk_krope))

    base = tile_start * TILE_K
    lora_slot = gl.amd.cdna4.buffer_load(
        slots, base + lora_keys, mask=has_tiles & (base + lora_keys < width), other=-1
    )
    rope_slot = gl.amd.cdna4.buffer_load(
        slots, base + rope_keys, mask=has_tiles & (base + rope_keys < width), other=-1
    )
    score_slot = gl.amd.cdna4.buffer_load(
        slots, base + score_keys, mask=has_tiles & (base + score_keys < width), other=-1
    )
    lora_ok = has_tiles & (base + lora_keys < valid_len) & (lora_slot >= 0)
    rope_ok = has_tiles & (base + rope_keys < valid_len) & (rope_slot >= 0)
    valid = has_tiles & (base + score_keys < valid_len) & (score_slot >= 0)
    lora_row = gl.where(lora_ok, lora_slot, 0)[None, :].to(gl.int64) * D_KV
    rope_row = gl.where(rope_ok, rope_slot, 0)[None, :].to(gl.int64) * D_KV
    _copy_kv_to_shared(
        smem_klora.index(0),
        kv,
        lora_row + lora_dims[:, None],
        lora_ok[None, :],
        KV_WIDE,
    )
    _copy_kv_to_shared(
        smem_krope.index(0),
        kv,
        rope_row + (D_V + rope_dims[:, None]),
        rope_ok[None, :],
        KV_WIDE,
    )
    following = base + TILE_K + index_keys
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        smem_index.index(1), slots, following, mask=following < width
    )
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.wait_group(1)
    q_rope = smem_qrope.load(dot_q)

    peak = gl.full([BLOCK_H], -float("inf"), gl.float32, scalar_layout)
    total = gl.full([BLOCK_H], 0.0, gl.float32, scalar_layout)
    acc0 = gl.zeros([BLOCK_H, 128], gl.float32, out_layout)
    acc1 = gl.zeros([BLOCK_H, 128], gl.float32, out_layout)
    acc2 = gl.zeros([BLOCK_H, 128], gl.float32, out_layout)
    acc3 = gl.zeros([BLOCK_H, 128], gl.float32, out_layout)
    live = gl.arange(0, BLOCK_H, layout=scalar_layout) < HEADS
    buf = 0
    for tile in range(num_tiles - 1):
        base = (tile_start + tile + 1) * TILE_K
        next_buf = 1 - buf
        # This tile's keys and the next tile's indices.
        gl.amd.cdna4.async_copy.wait_group(0)
        staged = smem_index.index(next_buf).slice(0, TILE_K)
        lora_slot = staged.load(gl.SliceLayout(0, blk_klora))
        rope_slot = staged.load(gl.SliceLayout(0, blk_krope))
        score_slot = staged.load(gl.SliceLayout(0, mfma_qk))
        lora_ok = (base + lora_keys < valid_len) & (lora_slot >= 0)
        rope_ok = (base + rope_keys < valid_len) & (rope_slot >= 0)
        next_valid = (base + score_keys < valid_len) & (score_slot >= 0)
        lora_row = gl.where(lora_ok, lora_slot, 0)[None, :].to(gl.int64) * D_KV
        rope_row = gl.where(rope_ok, rope_slot, 0)[None, :].to(gl.int64) * D_KV
        _copy_kv_to_shared(
            smem_klora.index(next_buf),
            kv,
            lora_row + lora_dims[:, None],
            lora_ok[None, :],
            KV_WIDE,
        )
        _copy_kv_to_shared(
            smem_krope.index(next_buf),
            kv,
            rope_row + (D_V + rope_dims[:, None]),
            rope_ok[None, :],
            KV_WIDE,
        )
        following = base + TILE_K + index_keys
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            smem_index.index(buf), slots, following, mask=following < width
        )
        gl.amd.cdna4.async_copy.commit_group()

        keys = smem_klora.index(buf)
        k_rope = smem_krope.index(buf).load(dot_k)
        scores = _dsa_score_4x128(
            smem_qlora, keys, dot_q, dot_k, mfma_qk, BLOCK_H, TILE_K
        )
        scores = gl.amd.cdna4.mfma(q_rope, k_rope, scores)
        probs, alpha, peak, total = _dsa_online_softmax(
            scores, valid, live, peak, total, scale, False
        )
        acc0, acc1, acc2, acc3 = _dsa_value_4x128(
            smem_probs,
            keys,
            acc0,
            acc1,
            acc2,
            acc3,
            alpha,
            probs,
            dot_p,
            dot_v,
            mfma_acc,
            out_layout,
            BLOCK_H,
            gl.bfloat16,
        )
        buf = next_buf
        valid = next_valid

    gl.amd.cdna4.async_copy.wait_group(0)
    keys = smem_klora.index(buf)
    k_rope = smem_krope.index(buf).load(dot_k)
    scores = _dsa_score_4x128(smem_qlora, keys, dot_q, dot_k, mfma_qk, BLOCK_H, TILE_K)
    scores = gl.amd.cdna4.mfma(q_rope, k_rope, scores)
    probs, alpha, peak, total = _dsa_online_softmax(
        scores, valid, live, peak, total, scale, False
    )
    acc0, acc1, acc2, acc3 = _dsa_value_4x128(
        smem_probs,
        keys,
        acc0,
        acc1,
        acc2,
        acc3,
        alpha,
        probs,
        dot_p,
        dot_v,
        mfma_acc,
        out_layout,
        BLOCK_H,
        gl.bfloat16,
    )

    lse = gl.where(total > 0.0, peak + gl.log(total), -float("inf"))
    lse = gl.convert_layout(lse, gl.SliceLayout(1, mfma_s))
    rows = gl.arange(0, BLOCK_H, layout=gl.SliceLayout(1, mfma_s))
    # The regular window core divides into BF16. The split core multiplies FP32 by the reciprocal.
    if in_window:
        _dsa_store_output(
            window_out,
            acc0,
            acc1,
            acc2,
            acc3,
            total,
            token.to(gl.int64) * (HEADS * D_V),
            D_V,
            0,
            HEADS,
            out_layout,
            BLOCK_H,
            0,
            0,
        )
        gl.amd.cdna4.buffer_store(
            lse, window_lse, token * HEADS + rows, mask=rows < HEADS
        )
    else:
        _dsa_store_output(
            partial_out,
            acc0,
            acc1,
            acc2,
            acc3,
            total,
            (token.to(gl.int64) * (HEADS * SPLITS) + split) * D_V,
            SPLITS * D_V,
            0,
            HEADS,
            out_layout,
            BLOCK_H,
            0,
            0,
        )
        gl.amd.cdna4.buffer_store(
            lse,
            partial_lse,
            (token * HEADS + rows) * SPLITS + split,
            mask=rows < HEADS,
        )


def launch_gluon_glm_loop_repeat_core_gfx950(
    query: torch.Tensor,
    history: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    window: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Attend ``query [tokens, heads, 576]`` to the history and to the window, each ``(cache rows, slots, lens)``.

    Return the history's split partials and LSEs, then the window's output and LSE."""
    tokens, device = query.shape[0], query.device
    heads, latent, width = dims.HEADS, dims.KV_LORA, dims.KV_LORA + dims.ROPE
    # The row offsets are int32.
    if not 1 <= tokens <= 16:
        raise ValueError(f"repeat attention requires 1 to 16 rows, got {tokens}")
    for name, tensor, shape, dtype in (
        ("query", query, (tokens, heads, width), torch.bfloat16),
        ("history cache", history[0], (len(history[0]), width), torch.bfloat16),
        ("history slots", history[1], (tokens, dims.INDEX_TOP_K), torch.int32),
        ("history lens", history[2], (tokens,), torch.int32),
        ("window cache", window[0], (len(window[0]), width), torch.bfloat16),
        ("window slots", window[1], (tokens, dims.WINDOW_SLOTS), torch.int32),
        ("window lens", window[2], (tokens,), torch.int32),
    ):
        if tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError(f"requires contiguous {name} {shape} {dtype}")
    partial_out = torch.empty(
        (tokens, heads, SPLITS, latent), dtype=torch.float32, device=device
    )
    partial_lse = partial_out.new_empty((tokens, heads, SPLITS))
    window_out = query.new_empty((tokens, heads, latent))
    window_lse = partial_out.new_empty((tokens, heads))
    gluon_glm_loop_repeat_core_gfx950[(tokens * (SPLITS + 1),)](
        query,
        *history,
        *window,
        partial_out,
        partial_lse,
        window_out,
        window_lse,
        float(softmax_scale),
        tokens,
        HEADS=heads,
        D_V=latent,
        D_ROPE=dims.ROPE,
        HISTORY_SLOTS=dims.INDEX_TOP_K,
        WINDOW_SLOTS=dims.WINDOW_SLOTS,
        SPLITS=SPLITS,
        TILE_K=_TILE_K,
        KV_WIDE=_kv_needs_wide_offsets(history[0]) or _kv_needs_wide_offsets(window[0]),
        num_warps=4,
        # Unbounded SLP splits the in-loop KV prefetch around an LDS wait.
        llvm_cl_opts="slp-schedule-budget=100",
    )
    return partial_out, partial_lse, window_out, window_lse


def launch_gluon_glm_loop_repeat_attn_gfx950(
    query: torch.Tensor,
    history: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    window: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    weight: torch.Tensor,
    *,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return a repeat visit's values with the codes and scales its output projection reads."""
    return launch_gluon_glm_loop_repeat_value_gfx950(
        *launch_gluon_glm_loop_repeat_core_gfx950(
            query, history, window, softmax_scale=softmax_scale
        ),
        weight,
    )
