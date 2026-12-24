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

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.op_profile import OpProfile, profile_function
from tokenspeed_kernel.platform import pdl_enabled


def _autotune_configs():
    # BLOCK_SIZE is always next_power_of_2(qkv_dim) — only num_warps/num_stages tuned.
    return [
        triton.Config({}, num_warps=nw, num_stages=ns)
        for nw in [4, 8]
        for ns in [2, 3, 4]
    ]


@triton.autotune(
    configs=_autotune_configs(), key=["ENABLE_PDL", "qkv_dim", "HAS_REPLAY_PAYLOAD"]
)
@triton.jit
def _fused_qkv_split_kernel(
    q,
    k,
    v,
    mixed_qkv,
    replay_payload,
    replay_a,
    replay_b,
    stride_t,
    stride_d: tl.constexpr,
    replay_stride_t: tl.constexpr,
    replay_stride_d: tl.constexpr,
    replay_a_stride_t: tl.constexpr,
    replay_a_stride_d: tl.constexpr,
    replay_b_stride_t: tl.constexpr,
    replay_b_stride_d: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    NUM_V_HEADS: tl.constexpr,
    HEAD_Q: tl.constexpr,
    HEAD_K: tl.constexpr,
    HEAD_V: tl.constexpr,
    qkv_dim,
    BLOCK_SIZE: tl.constexpr,
    GATE_BLOCK: tl.constexpr,
    valid_tokens,
    HAS_VALID_TOKENS: tl.constexpr,
    HAS_REPLAY_PAYLOAD: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        # Release successor setup; its wait still guards all dependent reads.
        tl.extra.cuda.gdc_launch_dependents()
    i_t = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)

    q_dim: tl.constexpr = NUM_Q_HEADS * HEAD_Q
    k_dim: tl.constexpr = NUM_K_HEADS * HEAD_K
    v_dim: tl.constexpr = NUM_V_HEADS * HEAD_V
    qk_dim: tl.constexpr = q_dim + k_dim

    mask = offsets < qkv_dim
    if HAS_VALID_TOKENS:
        mask = mask & (i_t < tl.load(valid_tokens))
    values = tl.load(
        mixed_qkv + i_t * stride_t + offsets * stride_d,
        mask=mask,
        other=0.0,
    )

    tl.store(q + i_t * q_dim + offsets, values, mask=offsets < q_dim)

    k_offsets = offsets - q_dim
    tl.store(
        k + i_t * k_dim + k_offsets,
        values,
        mask=(offsets >= q_dim) & (offsets < qk_dim),
    )

    v_offsets = offsets - qk_dim
    tl.store(
        v + i_t * v_dim + v_offsets,
        values,
        mask=(offsets >= qk_dim) & (offsets < qkv_dim),
    )

    if HAS_REPLAY_PAYLOAD:
        replay_row = replay_payload + i_t * replay_stride_t
        tl.store(
            replay_row + k_offsets * replay_stride_d,
            values,
            mask=(offsets >= q_dim) & (offsets < qk_dim),
        )
        tl.store(
            replay_row + (k_dim + v_offsets) * replay_stride_d,
            values,
            mask=(offsets >= qk_dim) & (offsets < qkv_dim),
        )

        gate_offsets = tl.arange(0, GATE_BLOCK)
        gate_mask = gate_offsets < NUM_V_HEADS
        replay_a_values = tl.load(
            replay_a + i_t * replay_a_stride_t + gate_offsets * replay_a_stride_d,
            mask=gate_mask,
        )
        replay_b_values = tl.load(
            replay_b + i_t * replay_b_stride_t + gate_offsets * replay_b_stride_d,
            mask=gate_mask,
        )
        gate_base: tl.constexpr = k_dim + v_dim
        tl.store(
            replay_row + (gate_base + gate_offsets) * replay_stride_d,
            replay_a_values,
            mask=gate_mask,
        )
        tl.store(
            replay_row + (gate_base + NUM_V_HEADS + gate_offsets) * replay_stride_d,
            replay_b_values,
            mask=gate_mask,
        )


@triton.autotune(
    configs=_autotune_configs(), key=["ENABLE_PDL", "qkv_dim", "HAS_REPLAY_PAYLOAD"]
)
@triton.jit
def _fused_qkv_split_l2norm_kernel(  # noqa: E501
    q,
    k,
    v,
    mixed_qkv,
    replay_payload,
    replay_a,
    replay_b,
    stride_t,
    stride_d: tl.constexpr,
    replay_stride_t: tl.constexpr,
    replay_stride_d: tl.constexpr,
    replay_a_stride_t: tl.constexpr,
    replay_a_stride_d: tl.constexpr,
    replay_b_stride_t: tl.constexpr,
    replay_b_stride_d: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    NUM_V_HEADS: tl.constexpr,
    HEAD_Q: tl.constexpr,
    HEAD_K: tl.constexpr,
    HEAD_V: tl.constexpr,
    qkv_dim,
    BLOCK_SIZE: tl.constexpr,
    GATE_BLOCK: tl.constexpr,
    valid_tokens,
    HAS_VALID_TOKENS: tl.constexpr,
    HAS_REPLAY_PAYLOAD: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Split + per-head L2 normalisation of Q and K in one pass.

    Used only when the sm100 GDN fast-path is active — the caller omits the
    separate l2norm_fwd(query) / l2norm_fwd(key) passes.  V is written as-is.
    One program per token; per-head reduction is done inside BLOCK_SIZE.
    HEAD_Q must fit within BLOCK_SIZE (true for all Qwen3.5 configs).
    """
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        # Release successor setup; its wait still guards all dependent reads.
        tl.extra.cuda.gdc_launch_dependents()
    i_t = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)

    q_dim: tl.constexpr = NUM_Q_HEADS * HEAD_Q
    k_dim: tl.constexpr = NUM_K_HEADS * HEAD_K
    v_dim: tl.constexpr = NUM_V_HEADS * HEAD_V
    qk_dim: tl.constexpr = q_dim + k_dim

    mask = offsets < qkv_dim
    if HAS_VALID_TOKENS:
        mask = mask & (i_t < tl.load(valid_tokens))
    values = tl.load(
        mixed_qkv + i_t * stride_t + offsets * stride_d,
        mask=mask,
        other=0.0,
    )

    # ── Q: per-head l2norm ──
    for h in tl.static_range(NUM_Q_HEADS):
        h_start = h * HEAD_Q
        h_end = h_start + HEAD_Q
        h_mask = (offsets >= h_start) & (offsets < h_end)
        q_vals = tl.where(h_mask, values, 0.0).to(tl.float32)
        norm = tl.sqrt(tl.sum(q_vals * q_vals) + 1e-6)
        q_vals_normed = (q_vals / norm).to(values.dtype)
        tl.store(q + i_t * q_dim + offsets, q_vals_normed, mask=h_mask)

    # ── K: per-head l2norm ──
    for h in tl.static_range(NUM_K_HEADS):
        h_start = q_dim + h * HEAD_K
        h_end = h_start + HEAD_K
        h_mask = (offsets >= h_start) & (offsets < h_end)
        k_vals = tl.where(h_mask, values, 0.0).to(tl.float32)
        norm = tl.sqrt(tl.sum(k_vals * k_vals) + 1e-6)
        k_vals_normed = (k_vals / norm).to(values.dtype)
        tl.store(k + i_t * k_dim + (offsets - q_dim), k_vals_normed, mask=h_mask)

    # ── V: passthrough ──
    v_offsets = offsets - qk_dim
    tl.store(
        v + i_t * v_dim + v_offsets,
        values,
        mask=(offsets >= qk_dim) & (offsets < qkv_dim),
    )

    if HAS_REPLAY_PAYLOAD:
        # ReplaySSM normalizes K inside the recurrence kernel, so retain the
        # raw post-convolution K even when this split normalizes the verify K.
        replay_row = replay_payload + i_t * replay_stride_t
        k_offsets = offsets - q_dim
        tl.store(
            replay_row + k_offsets * replay_stride_d,
            values,
            mask=(offsets >= q_dim) & (offsets < qk_dim),
        )
        tl.store(
            replay_row + (k_dim + v_offsets) * replay_stride_d,
            values,
            mask=(offsets >= qk_dim) & (offsets < qkv_dim),
        )

        gate_offsets = tl.arange(0, GATE_BLOCK)
        gate_mask = gate_offsets < NUM_V_HEADS
        replay_a_values = tl.load(
            replay_a + i_t * replay_a_stride_t + gate_offsets * replay_a_stride_d,
            mask=gate_mask,
        )
        replay_b_values = tl.load(
            replay_b + i_t * replay_b_stride_t + gate_offsets * replay_b_stride_d,
            mask=gate_mask,
        )
        gate_base: tl.constexpr = k_dim + v_dim
        tl.store(
            replay_row + (gate_base + gate_offsets) * replay_stride_d,
            replay_a_values,
            mask=gate_mask,
        )
        tl.store(
            replay_row + (gate_base + NUM_V_HEADS + gate_offsets) * replay_stride_d,
            replay_b_values,
            mask=gate_mask,
        )


@profile_function(
    "attention",
    "qkv_split",
    implementation="triton_fused_qkv_split_gdn_prefill",
    profile=OpProfile(
        "qkv_split.v1",
        scalar_args=("fuse_l2norm",),
        integer_tensor_args=("valid_tokens",),
    ),
)
def fused_qkv_split_gdn_prefill(
    mixed_qkv: torch.Tensor,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_q: int,
    head_k: int,
    head_v: int,
    fuse_l2norm: bool = False,
    replay: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    *,
    valid_tokens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split packed post-conv GDN QKV into contiguous FLA prefill tensors.

    Replaces ``torch.split + view`` with a single Triton launch.
    Row-strided inputs (unit inner stride, e.g. a slice of a wider projection)
    are read in place unless their rows span past int32 offsets; other layouts
    are made contiguous first.

    Args:
        mixed_qkv: ``[T, qkv_dim]``, possibly strided.
        fuse_l2norm: when True, Q and K are L2-normalised per head inside the
            kernel (sm100 fast-path only — caller must not call l2norm_fwd
            separately).
        valid_tokens: Optional device integer scalar containing the live token
            count. Rows beyond it are written as zero without reading the input.
            None means every row is live. The scalar may change during graph replay.
        replay: Optional ``(payload, a, b)`` tuple. ``payload`` is a contiguous
            ``[T, K_width + V_width + 2 * num_v_heads]`` destination; ``a`` and
            ``b`` are scalar gate inputs shaped ``[T, num_v_heads]``.

    Returns:
        (q, k, v) each shaped ``[1, T, H, D]``.
    """
    if valid_tokens is not None and (
        valid_tokens.numel() != 1
        or valid_tokens.device != mixed_qkv.device
        or valid_tokens.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("valid_tokens must be a device int32/int64 scalar")
    enable_pdl = pdl_enabled()
    qkv_dim = num_q_heads * head_q + num_k_heads * head_k + num_v_heads * head_v
    span = mixed_qkv.stride(0) * (mixed_qkv.shape[0] - 1) + qkv_dim
    # A transposed layout would make every row read uncoalesced.
    if mixed_qkv.stride(-1) != 1 or span > 2**31 - 1:
        mixed_qkv = mixed_qkv.contiguous()

    seq_len = mixed_qkv.shape[0]
    q = torch.empty(
        (1, seq_len, num_q_heads, head_q),
        dtype=mixed_qkv.dtype,
        device=mixed_qkv.device,
    )
    k = torch.empty(
        (1, seq_len, num_k_heads, head_k),
        dtype=mixed_qkv.dtype,
        device=mixed_qkv.device,
    )
    v = torch.empty(
        (1, seq_len, num_v_heads, head_v),
        dtype=mixed_qkv.dtype,
        device=mixed_qkv.device,
    )

    has_replay = replay is not None
    if has_replay:
        replay_payload, replay_a, replay_b = replay
        replay_width = num_k_heads * head_k + num_v_heads * head_v + 2 * num_v_heads
        if replay_payload.shape != (seq_len, replay_width):
            raise ValueError(
                "replay_payload must have shape "
                f"{(seq_len, replay_width)}, got {tuple(replay_payload.shape)}"
            )
        if not replay_payload.is_contiguous():
            raise ValueError("replay_payload must be contiguous")
        expected_gate_shape = (seq_len, num_v_heads)
        if (
            replay_a.shape != expected_gate_shape
            or replay_b.shape != expected_gate_shape
        ):
            raise ValueError(
                f"replay_a and replay_b must have shape {expected_gate_shape}"
            )
        if any(
            tensor.device != mixed_qkv.device or tensor.dtype != mixed_qkv.dtype
            for tensor in replay
        ):
            raise ValueError(
                "ReplaySSM payload and gate inputs must match mixed_qkv device/dtype"
            )
        replay_strides = (
            *replay_payload.stride(),
            *replay_a.stride(),
            *replay_b.stride(),
        )
    else:
        # Triton removes every replay access at compile time; valid tensor
        # placeholders keep the no-replay call ABI uniform.
        replay_payload = replay_a = replay_b = q
        replay_strides = (0,) * 6

    block_size = triton.next_power_of_2(qkv_dim)
    gate_block = triton.next_power_of_2(num_v_heads) if has_replay else 1
    kernel = _fused_qkv_split_l2norm_kernel if fuse_l2norm else _fused_qkv_split_kernel
    has_valid_tokens = valid_tokens is not None
    valid_tokens_arg = valid_tokens if has_valid_tokens else q
    kernel[(seq_len,)](
        q,
        k,
        v,
        mixed_qkv,
        replay_payload,
        replay_a,
        replay_b,
        mixed_qkv.stride(0),
        mixed_qkv.stride(1),
        *replay_strides,
        num_q_heads,
        num_k_heads,
        num_v_heads,
        head_q,
        head_k,
        head_v,
        qkv_dim,
        BLOCK_SIZE=block_size,
        GATE_BLOCK=gate_block,
        HAS_REPLAY_PAYLOAD=has_replay,
        ENABLE_PDL=enable_pdl,
        valid_tokens=valid_tokens_arg,
        HAS_VALID_TOKENS=has_valid_tokens,
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    return q, k, v


@triton.jit
def _pack_gdn_projection_kernel(
    qkv_out,
    a_out,
    b_out,
    qkv,
    a,
    b,
    stride_qkv,
    stride_a,
    stride_b,
    QKV_DIM: tl.constexpr,
    NUM_A_COLS: tl.constexpr,
    NUM_B_COLS: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_B: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        # Release successor setup; its wait still guards all dependent reads.
        tl.extra.cuda.gdc_launch_dependents()
    # Row offsets in int64: the views' row stride spans the whole projection.
    row, tile = tl.program_id(0).to(tl.int64), tl.program_id(1)
    offsets = tile * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < QKV_DIM
    tl.store(
        qkv_out + row * QKV_DIM + offsets,
        tl.load(qkv + row * stride_qkv + offsets, mask=mask),
        mask=mask,
    )
    # One tile owns each row's gates.
    if tile == 0:
        a_cols = tl.arange(0, BLOCK_A)
        a_mask = a_cols < NUM_A_COLS
        tl.store(
            a_out + row * NUM_A_COLS + a_cols,
            tl.load(a + row * stride_a + a_cols, mask=a_mask),
            mask=a_mask,
        )
        b_cols = tl.arange(0, BLOCK_B)
        b_mask = b_cols < NUM_B_COLS
        tl.store(
            b_out + row * NUM_B_COLS + b_cols,
            tl.load(b + row * stride_b + b_cols, mask=b_mask),
            mask=b_mask,
        )


def pack_gdn_projection(
    mixed_qkv: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dense copies of a GDN/GDP input projection's row-strided views, in one launch.

    Args:
        mixed_qkv: ``[T, qkv_dim]`` conv input, unit inner stride.
        a: ``[T, num_v_heads]`` decay input, unit inner stride.
        b: ``[T, num_v_heads * num_householder]`` beta gate input, unit inner stride.

    Returns:
        Contiguous ``(mixed_qkv, a, b)`` with the inputs' shapes and dtypes.
    """
    if any(t.stride(-1) != 1 for t in (mixed_qkv, a, b)):
        raise ValueError("pack_gdn_projection needs unit inner strides")
    rows, qkv_dim = mixed_qkv.shape
    num_a_cols = a.shape[1]
    num_b_cols = b.shape[1]
    if a.shape != (rows, num_a_cols) or b.shape != (rows, num_b_cols):
        raise ValueError("pack_gdn_projection needs 2D [T, cols] gates")
    outputs = tuple(
        torch.empty(t.shape, dtype=t.dtype, device=t.device) for t in (mixed_qkv, a, b)
    )
    if rows == 0:
        return outputs
    enable_pdl = pdl_enabled()
    block = 2048
    _pack_gdn_projection_kernel[(rows, triton.cdiv(qkv_dim, block))](
        *outputs,
        mixed_qkv,
        a,
        b,
        mixed_qkv.stride(0),
        a.stride(0),
        b.stride(0),
        QKV_DIM=qkv_dim,
        NUM_A_COLS=num_a_cols,
        NUM_B_COLS=num_b_cols,
        BLOCK=block,
        BLOCK_A=triton.next_power_of_2(num_a_cols),
        BLOCK_B=triton.next_power_of_2(num_b_cols),
        ENABLE_PDL=enable_pdl,
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    return outputs
