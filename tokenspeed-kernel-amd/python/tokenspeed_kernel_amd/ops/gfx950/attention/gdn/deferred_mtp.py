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

"""GFX950 Gluon GDN chain verify that first commits the previous cycle's
accepted tokens (deferred ReplaySSM accepted state)."""

from __future__ import annotations

import functools

import torch
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.attention.gdn.decode_mtp import (
    _NUM_WARPS_BY_STATE_BYTES,
    _gdn_bf16_parts,
    _gdn_exact_mfma,
    _gdn_gate_logits,
    _gdn_gate_values,
    _gdn_merge_rows,
    _gdn_small_mm,
    _gdn_token_rows,
)

cdna4 = gl.amd.cdna4

# The deferred contract is a four-token chain with K = V = 128.
GDN_DEFERRED_MTP_TOKENS = 4
GDN_DEFERRED_MTP_KEY_DIM = 128
GDN_DEFERRED_MTP_VALUE_DIM = 128
GDN_DEFERRED_MTP_STATE_DTYPES = frozenset({torch.bfloat16, torch.float32})

# The replay keeps each state row in the ReplaySSM commit's layout (four rows
# of 16-byte K runs per lane, eight lanes per row), so the stored state is the
# commit's bit for bit; one wave covers 32 rows of a chunk.
_ROWS_PER_LANE = 4


@functools.cache
def _compute_units(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _num_warps(device: torch.device, items: int, state_bytes: int) -> int:
    """Waves per (request, value head) program.

    One wave per head holds the fewest registers per head (240 VGPRs for a
    BF16 pool: eight resident programs per CU) and runs the T x T algebra
    once, so it keeps the most heads in flight; that wins once the batch
    fills the GPU. Below that its four sequential chunk replays are exposed,
    and more waves per head split them (measurements in the ops README). An
    FP32 pool keeps the committed-state verify's four waves: its fused norm
    sums across them.
    """
    if state_bytes == 4:
        return 4
    heads_per_cu = items / _compute_units(device)
    return 4 if heads_per_cu <= 2 else 2 if heads_per_cu <= 4 else 1


# Every waves-per-head choice of ``_num_warps``, by pool element bytes.
_WAVE_CHOICES = {2: (1, 2, 4), 4: (4,)}


def _gdn_deferred_mtp_launch_metadata(grid, kernel, args):
    """Report the verify's state traffic (read, and written back for every
    pending request: an upper bound) and FLOPs to Proton."""
    q = args["q"]
    batch, tokens = q.shape[0], 4
    heads, value_dim, key_dim = args["HV"], args["V"], args["K"]
    state_bytes = heads * value_dim * key_dim * args["state"].element_size()
    activations = (
        2
        * batch
        * tokens
        * (args["H"] * key_dim + heads * value_dim)
        * q.element_size()
    )
    return {
        "name": kernel.name,
        # Verify products of S with 2T rows, plus up to T replayed tokens
        # (decay, prediction and rank-1 update per entry).
        "flops": 2 * batch * 2 * tokens * heads * value_dim * key_dim,
        "flops32": 6 * batch * tokens * heads * value_dim * key_dim,
        "bytes": batch * 2 * state_bytes + 2 * activations,
    }


@gluon.jit(
    launch_metadata=_gdn_deferred_mtp_launch_metadata,
    do_not_specialize=("capacity", "T", "pages_bank_stride", "pages_layer_offset"),
)
def gluon_gdn_deferred_mtp_gfx950(
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    o,
    state,
    read_indices,
    payload,
    pending_rows,
    pending_steps,
    pending_pages,
    scale,
    capacity,
    T,
    payload_bank_stride,
    pages_bank_stride,
    pages_layer_offset,
    q_batch_stride,
    q_token_stride,
    k_batch_stride,
    k_token_stride,
    v_batch_stride,
    v_token_stride,
    a_batch_stride,
    a_token_stride,
    a_head_stride,
    b_batch_stride,
    b_token_stride,
    b_head_stride,
    state_row_stride,
    norm_gate,
    norm_weight,
    norm_eps,
    norm_gate_row_stride,
    H: gl.constexpr,
    HV: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    PAYLOAD_WIDTH: gl.constexpr,
    STATE_BYTES: gl.constexpr,
    ROWS_PER_LANE: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    USE_QK_L2NORM: gl.constexpr,
    OUTPUT_NORM: gl.constexpr,
    ROWS_ALIGNED: gl.constexpr,
    NORM_IN_ONE_WAVE: gl.constexpr,
):
    """Commit request ``n``'s pending accepted tokens, then verify its chain.

    Program ``pid`` covers value head ``pid % HV`` of request ``pid // HV``.
    ``pending_rows[n]`` is -1 (the state is committed) or the flat bank/row
    ``code`` of the previous cycle's payload: bank ``code // capacity``, row
    ``r = code % capacity``. Its ``pending_steps[code]`` (clamped to [0, 4])
    accepted tokens are rows ``r * 4 + t`` of ``payload`` (this layer's
    ``[2, C * 4, width]`` banks of raw ``[k | v | a | b]`` rows), replayed
    onto the state of read row ``read_indices[n]`` when that row is positive
    and equals the saved page ``pending_pages[bank, layer, r]`` (at
    ``pages_layer_offset`` within its bank; the state is live and in place).
    The replay is the ReplaySSM commit's sequential FP32 delta rule with one
    rounding to the pool dtype, stored in place. A negative read row starts
    from a zero state and is never written.

    The outputs follow ``gluon_gdn_decode_mtp_gfx950``'s chunk (WY) form over
    the rounded accepted state, so they equal a commit followed by a verify
    bit for bit. q/k: ``[B, 4, H, K]``; v: ``[B, 4, HV, V]``; a/b:
    ``[B, 4, HV]``; o: contiguous ``[B, 4, HV, V]``; ``state`` a K-last
    ``[rows, HV, V, K]`` pool. OUTPUT_NORM as in the verify kernel; with
    NORM_IN_ONE_WAVE its row sums run in one wave, in the one-wave verify's
    order.

    State rows evolve independently, so the head is replayed in chunks of
    ``32 * NUM_WARPS`` rows, two chunks in flight: each chunk is replayed,
    rounded, stored back and multiplied into its rows of ``Y = S [q | k]^T``
    while the next chunk streams in.
    """
    # T (always 4) stays a runtime value as in the verify kernel: a
    # compile-time T folds the token masks, and the compiler then orders the
    # cumulative-decay sums differently, changing the outputs' last bits.
    TB: gl.constexpr = 4
    LOG2_TB: gl.constexpr = 2
    NCOL: gl.constexpr = 16
    KEY_WIDTH: gl.constexpr = H * K
    VALUE_WIDTH: gl.constexpr = HV * V
    CHUNK: gl.constexpr = ROWS_PER_LANE * 8 * NUM_WARPS
    CHUNKS: gl.constexpr = V // CHUNK
    INFLIGHT: gl.constexpr = 2 if CHUNKS > 2 else CHUNKS
    # Verify layouts (see gluon_gdn_decode_mtp_gfx950).
    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=False,
        warps_per_cta=[NUM_WARPS, 1],
    )  # fmt: skip
    a_layout: gl.constexpr = gl.DotOperandLayout(0, mfma_layout, 8)
    b_layout: gl.constexpr = gl.DotOperandLayout(1, mfma_layout, 8)
    L3: gl.constexpr = gl.BlockedLayout(
        [1, TB, TB], [64, 1, 1], [NUM_WARPS, 1, 1], [2, 1, 0]
    )
    rows_t: gl.constexpr = gl.SliceLayout(2, L3)
    rows_i: gl.constexpr = gl.SliceLayout(1, L3)
    pairs: gl.constexpr = gl.SliceLayout(0, L3)
    by_t: gl.constexpr = gl.SliceLayout(1, pairs)
    by_i: gl.constexpr = gl.SliceLayout(0, pairs)
    L3_pairs: gl.constexpr = gl.BlockedLayout(
        [TB, TB, TB], [64, 1, 1], [NUM_WARPS, 1, 1], [2, 1, 0]
    )
    # Replay layouts (see gluon_gdn_replay_commit_gfx950).
    VEC: gl.constexpr = 16 // STATE_BYTES
    state_layout: gl.constexpr = gl.BlockedLayout(
        [ROWS_PER_LANE, VEC], [8, 8], [NUM_WARPS, 1], [1, 0]
    )
    row_layout: gl.constexpr = gl.SliceLayout(1, state_layout)
    key_layout: gl.constexpr = gl.SliceLayout(0, state_layout)
    norm_layout: gl.constexpr = gl.BlockedLayout(
        [1, 4], [2, 32], [NUM_WARPS, 1], [1, 0]
    )
    smem_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    one_wave_rows: gl.constexpr = gl.BlockedLayout(
        [1, 1], [64, 1], [1, NUM_WARPS], [0, 1]
    )
    out_layout: gl.constexpr = one_wave_rows if NORM_IN_ONE_WAVE else rows_t

    sequence_head = gl.program_id(0)
    seq = sequence_head // HV
    head_v = sequence_head % HV
    head_k = head_v // (HV // H)
    read_idx = gl.load(read_indices + seq).to(gl.int64)
    code = gl.load(pending_rows + seq)

    # This cycle's activations first (loads complete in order, so the verify
    # algebra waits on them alone), then the state, then the payload, whose
    # addresses wait on the pending code.
    seq64 = seq.to(gl.int64)
    q_head = q + seq64 * q_batch_stride + head_k * K
    k_head = k + seq64 * k_batch_stride + head_k * K
    v_head = v + seq64 * v_batch_stride + head_v * V
    a_head = a + seq64 * a_batch_stride + head_v * a_head_stride
    b_head = b + seq64 * b_batch_stride + head_v * b_head_stride
    x_a = _gdn_token_rows(
        q_head, k_head, T, q_token_stride, k_token_stride,
        gl.arange(0, NCOL, layout=gl.SliceLayout(1, a_layout)),
        gl.arange(0, K, layout=gl.SliceLayout(0, a_layout)), TB, True,
    )  # fmt: skip
    x_b = _gdn_token_rows(
        q_head, k_head, T, q_token_stride, k_token_stride,
        gl.arange(0, NCOL, layout=gl.SliceLayout(0, b_layout)),
        gl.arange(0, K, layout=gl.SliceLayout(1, b_layout)), TB, False,
    )  # fmt: skip
    a_raw, b_raw, live = _gdn_gate_logits(
        a_head, b_head, T, a_token_stride, b_token_stride, TB, by_t
    )
    value_rows = gl.arange(0, V, layout=gl.SliceLayout(1, rows_i))
    value_tokens = gl.arange(0, TB, layout=gl.SliceLayout(0, rows_i))
    v_tokens = cdna4.buffer_load(
        v_head,
        value_rows[:, None] + value_tokens[None, :] * v_token_stride,
        mask=(value_rows >= 0)[:, None] & (value_tokens < T)[None, :],
    )
    out_rows = gl.arange(0, V, layout=gl.SliceLayout(1, rows_t))
    out_tokens = gl.arange(0, TB, layout=gl.SliceLayout(0, rows_t))
    out_mask = (out_tokens < T)[None, :] & (out_rows >= 0)[:, None]
    gl.amd.hint.sched_barrier()

    # A negative read row starts from zero; row 0 is read in its place.
    # Streaming (nt) loads and stores: the state is touched once per cycle.
    chunk_rows = gl.arange(0, CHUNK, layout=row_layout)
    tile_offsets = chunk_rows[:, None] * K + gl.arange(0, K, layout=key_layout)[None, :]
    src = state + gl.maximum(read_idx, 0) * state_row_stride + head_v * (V * K)
    if ROWS_ALIGNED:
        src = gl.multiple_of(src, 16)
    chunks = ()
    for c in gl.static_range(INFLIGHT):
        chunks += (gl.load(src + c * CHUNK * K + tile_offsets, cache_modifier=".cg"),)
    gl.amd.hint.sched_barrier()

    # The pending prefix, replayed only onto its own live, in-place page. The
    # lookups are unmasked (a clamped code reads a valid row), so they take no
    # branch; so are the payload rows (all four: rows past the accepted count
    # are never used).
    pending = code >= 0
    code = gl.maximum(code, 0)
    bank = code // capacity
    row = code - bank * capacity
    page = gl.load(
        pending_pages + bank.to(gl.int64) * pages_bank_stride + pages_layer_offset + row
    )
    steps = gl.minimum(gl.maximum(gl.load(pending_steps + code), 0), TB)
    steps = gl.where(pending & (read_idx > 0) & (page == read_idx), steps, 0)
    previous = (
        payload
        + bank.to(gl.int64) * payload_bank_stride
        + row.to(gl.int64) * (TB * PAYLOAD_WIDTH)
    )
    norm_tokens = gl.arange(0, TB, layout=gl.SliceLayout(1, norm_layout))
    norm_keys = gl.arange(0, K, layout=gl.SliceLayout(0, norm_layout))
    replay_keys = gl.load(
        previous + head_k * K + norm_tokens[:, None] * PAYLOAD_WIDTH
        + norm_keys[None, :]
    )  # fmt: skip
    replay_values = ()
    replay_a = ()
    replay_b = ()
    for t in gl.static_range(TB):
        token = previous + t * PAYLOAD_WIDTH
        values_t = ()
        for c in gl.static_range(CHUNKS):
            values_t += (
                gl.load(token + KEY_WIDTH + head_v * V + c * CHUNK + chunk_rows),
            )
        replay_values += (values_t,)
        gate = token + KEY_WIDTH + VALUE_WIDTH + head_v
        replay_a += (gl.load(gate),)
        replay_b += (gl.load(gate + HV),)
    gl.amd.hint.sched_barrier()

    # The T x T verify algebra needs no state; it runs while the state streams in.
    neg_a = -gl.exp(gl.load(A_log + head_v).to(gl.float32))
    bias = gl.load(dt_bias + head_v).to(gl.float32)
    log_decay_t, beta_t = _gdn_gate_values(a_raw, b_raw, live, neg_a, bias)
    log_decay_i = gl.convert_layout(log_decay_t, by_i)
    x_a = _gdn_bf16_parts(_gdn_merge_rows(x_a))
    x_b = _gdn_bf16_parts(_gdn_merge_rows(x_b))
    smem_gram = gl.allocate_shared_memory(gl.float32, [NCOL, NCOL], smem_layout)
    smem_gram.store(
        _gdn_exact_mfma(
            x_a, x_b, gl.zeros([NCOL, NCOL], gl.float32, layout=mfma_layout)
        )
    )
    qq = smem_gram.slice(0, TB).slice(0, TB, dim=1).load(pairs)
    qk = smem_gram.slice(0, TB).slice(TB, TB, dim=1).load(pairs)
    kk = smem_gram.slice(TB, TB).slice(TB, TB, dim=1).load(pairs)
    tt = gl.arange(0, TB, layout=by_t)[:, None]
    ii = gl.arange(0, TB, layout=by_i)[None, :]
    query_scale_t = gl.full([TB], scale, gl.float32, layout=by_t)
    key_scale_t = gl.full([TB], 1.0, gl.float32, layout=by_t)
    key_scale_i = gl.full([TB], 1.0, gl.float32, layout=by_i)
    if USE_QK_L2NORM:
        query_scale_t = query_scale_t * gl.rsqrt(
            gl.sum(gl.where(ii == tt, qq, 0.0), axis=1) + 1e-6
        )
        key_scale_t = gl.rsqrt(gl.sum(gl.where(ii == tt, kk, 0.0), axis=1) + 1e-6)
        key_scale_i = gl.rsqrt(gl.sum(gl.where(ii == tt, kk, 0.0), axis=0) + 1e-6)
    cum_t = gl.sum(gl.where(ii <= tt, log_decay_i[None, :], 0.0), axis=1)
    cum_i = gl.sum(gl.where(tt <= ii, log_decay_t[:, None], 0.0), axis=0)
    ratio = gl.where(ii <= tt, gl.exp2(cum_t[:, None] - cum_i[None, :]), 0.0)
    lower = gl.where(
        ii < tt,
        (beta_t * key_scale_t)[:, None] * ratio * kk * key_scale_i[None, :],
        0.0,
    )
    eye = gl.where(ii == tt, 1.0, 0.0)
    inverse = eye - lower
    power = lower
    for _ in gl.static_range(1, LOG2_TB):
        power = _gdn_small_mm(power, power, L3_pairs, pairs)
        inverse = _gdn_small_mm(inverse, eye + power, L3_pairs, pairs)
    mix = _gdn_small_mm(
        query_scale_t[:, None] * ratio * qk * key_scale_i[None, :],
        inverse,
        L3_pairs,
        pairs,
    )
    smem_mix = gl.allocate_shared_memory(gl.float32, [TB, TB], smem_layout)
    smem_vectors = gl.allocate_shared_memory(gl.float32, [4, TB], smem_layout)
    vectors = smem_vectors.reinterpret(
        layout=gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    )
    smem_mix.store(mix)
    decay = gl.exp2(cum_t)
    vectors.index(0).store(decay * query_scale_t)
    vectors.index(1).store(decay * key_scale_t)
    vectors.index(2).store(beta_t)

    # Replay keys, normalized once per program and shared through LDS.
    keys_raw = replay_keys.to(gl.float32)
    smem_keys = gl.allocate_shared_memory(gl.float32, [TB, K], smem_layout)
    smem_keys.store(
        keys_raw / gl.sqrt(gl.sum(keys_raw * keys_raw, axis=1) + 1e-6)[:, None]
    )
    key_rows = smem_keys.reinterpret(layout=gl.SwizzledSharedLayout(1, 1, 1, order=[0]))
    gl.amd.hint.sched_barrier()
    gl.barrier()
    if OUTPUT_NORM:
        gate_raw = cdna4.buffer_load(
            norm_gate + seq64 * T * norm_gate_row_stride + head_v * V,
            out_tokens[None, :] * norm_gate_row_stride + out_rows[:, None],
            mask=out_mask,
        )
        weight_raw = gl.load(norm_weight + out_rows)

    # Per chunk: the ReplaySSM commit's arithmetic in its order, one rounding,
    # the store back, then the chunk's rows of Y = S [q | k]^T as in the
    # verify kernel. Each chunk's store follows the load of the chunk two
    # ahead, so the loads stay ahead of the stores.
    smem_y = gl.allocate_shared_memory(gl.float32, [V, NCOL], smem_layout)
    for c in gl.static_range(CHUNKS):
        if c + INFLIGHT < CHUNKS:
            chunks += (
                gl.load(
                    src + (c + INFLIGHT) * CHUNK * K + tile_offsets,
                    cache_modifier=".cg",
                ),
            )
        accepted = gl.where(read_idx >= 0, chunks[c], gl.zeros_like(chunks[c])).to(
            gl.float32
        )
        for t in gl.static_range(TB):
            if t < steps:
                k_t = key_rows.index(t).load(key_layout)
                x = replay_a[t].to(gl.float32) + bias
                softplus = gl.where(x <= 20.0, gl.log(1.0 + gl.exp(x)), x)
                replay_decay = gl.exp(neg_a * softplus)
                replay_beta = 1.0 / (1.0 + gl.exp(-replay_b[t].to(gl.float32)))
                accepted = accepted * replay_decay
                delta = replay_values[t][c].to(gl.float32) - gl.sum(
                    accepted * k_t[None, :], axis=1
                )
                accepted += k_t[None, :] * (delta * replay_beta)[:, None]
        accepted = accepted.to(state.dtype.element_ty)
        if steps > 0:
            gl.store(src + c * CHUNK * K + tile_offsets, accepted, cache_modifier=".cs")
        smem_y.slice(c * CHUNK, CHUNK).store(
            _gdn_exact_mfma(
                _gdn_bf16_parts(gl.convert_layout(accepted, a_layout)), x_b,
                gl.zeros([CHUNK, NCOL], gl.float32, layout=mfma_layout),
            )  # fmt: skip
        )
    proj_q = smem_y.slice(0, TB, dim=1).load(rows_t)
    proj_k = smem_y.slice(TB, TB, dim=1).load(rows_i)
    decay_t = vectors.index(0).load(gl.SliceLayout(0, rows_t))
    decay_i = vectors.index(1).load(gl.SliceLayout(0, rows_i))
    beta_rows = vectors.index(2).load(gl.SliceLayout(0, rows_i))
    mix = smem_mix.load(pairs)
    update = beta_rows[None, :] * (v_tokens.to(gl.float32) - decay_i[None, :] * proj_k)
    out = decay_t[None, :] * proj_q + gl.sum(
        gl.expand_dims(update, 1) * gl.expand_dims(mix, 0), axis=2
    )
    # The fused norm sums each token's rows in the committed-state verify's
    # order: with several waves per head, the rows move into one wave with the
    # verify's row-to-lane mapping (the waves split the tokens instead), as a
    # cross-wave sum would round differently.
    out = gl.convert_layout(out, out_layout)
    store_rows = gl.arange(0, V, layout=gl.SliceLayout(1, out_layout))
    store_tokens = gl.arange(0, TB, layout=gl.SliceLayout(0, out_layout))
    if OUTPUT_NORM:
        LOG2E: gl.constexpr = 1.4426950408889634
        inv_rms = gl.rsqrt(gl.sum(out * out, axis=0) / V + norm_eps)
        gate = 1.0 / (
            1.0
            + gl.exp2(gl.convert_layout(gate_raw, out_layout).to(gl.float32) * -LOG2E)
        )
        weight = gl.convert_layout(weight_raw, gl.SliceLayout(1, out_layout))
        out = out * inv_rms[None, :] * weight.to(gl.float32)[:, None] * gate
    gl.store(
        o + (seq64 * T * HV + head_v) * V
        + (store_tokens[None, :] * (HV * V) + store_rows[:, None]),
        out.to(o.dtype.element_ty),
        mask=(store_tokens < T)[None, :] & (store_rows >= 0)[:, None],
    )  # fmt: skip


def launch_gluon_gdn_deferred_mtp_gfx950(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    state: torch.Tensor,
    read_indices: torch.Tensor,
    payload: torch.Tensor,
    layer: int,
    pending_rows: torch.Tensor,
    pending_steps: torch.Tensor,
    pending_pages: torch.Tensor,
    scale: float,
    use_qk_l2norm: bool,
    norm_gate: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    warm_variants: bool,
) -> torch.Tensor:
    """Commit each request's pending accepted tokens and verify its 4-token chain.

    Args:
        q, k: ``[B, 4, H, 128]`` with contiguous heads (any batch/token strides).
        v: ``[B, 4, HV, 128]`` with contiguous heads.
        a, b: ``[B, 4, HV]`` decay and beta logits (any strides).
        A_log, dt_bias: ``[HV]`` per-head decay parameters.
        state: K-last ``[rows, HV, 128, 128]`` BF16 or FP32 pool.
        read_indices: int32/int64 ``[B]`` rows of ``state`` (negative: zero
            state, nothing stored).
        payload: Contiguous ``[2, L, capacity * 4, H*128 + HV*128 + 2*HV]``
            payload banks of raw ``[k | v | a | b]`` rows.
        layer: This layer's index into the banks.
        pending_rows: int32 ``[B]`` flat bank/row codes, -1 for none.
        pending_steps: Contiguous int32 ``[2, capacity]`` accepted lengths.
        pending_pages: Contiguous int32 ``[2, L, capacity]`` pages the
            pending replays belong to.
        scale: Query scale applied after the optional L2 norm.
        use_qk_l2norm: Whether to L2-normalize q and k over K.
        norm_gate, norm_weight, norm_eps: The fused gated RMSNorm, as for
            ``launch_gluon_gdn_decode_mtp_gfx950``, or all ``None``.
        warm_variants: Also compile the waves-per-head variants other batch
            sizes pick, for startup warmup.

    Returns the ``[B, 4, HV, 128]`` output in q's dtype. Each replayed
    request's accepted state is stored in place, rounded once to the pool
    dtype, exactly as ``gluon_gdn_replay_commit_gfx950`` stores it.
    """
    batch, tokens, heads, key_dim = q.shape
    value_heads, value_dim = v.shape[2], v.shape[3]
    if (
        tokens != GDN_DEFERRED_MTP_TOKENS
        or key_dim != GDN_DEFERRED_MTP_KEY_DIM
        or value_dim != GDN_DEFERRED_MTP_VALUE_DIM
    ):
        raise ValueError("the deferred GDN verify runs 4-token K128/V128 chains")
    if value_heads % heads:
        raise ValueError("value heads must be a multiple of key heads")
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        if tensor.stride(3) != 1 or tensor.stride(2) != tensor.shape[3]:
            raise ValueError(f"{name} heads must be contiguous")
    if (
        state.shape[1:] != (value_heads, value_dim, key_dim)
        or not state[0].is_contiguous()
        or state.dtype not in GDN_DEFERRED_MTP_STATE_DTYPES
    ):
        raise ValueError("state must be a BF16/FP32 K-last [rows, HV, V, K] pool")
    capacity = pending_steps.shape[1]
    payload_width = heads * key_dim + value_heads * value_dim + 2 * value_heads
    if (
        payload.ndim != 4
        or payload.shape[0] != 2
        or payload.shape[2:] != (capacity * tokens, payload_width)
        or not payload.is_contiguous()
        or pending_steps.shape != (2, capacity)
        or pending_pages.shape != (2, payload.shape[1], capacity)
        or not pending_steps.is_contiguous()
        or not pending_pages.is_contiguous()
        or pending_rows.shape != (batch,)
        or not 0 <= layer < payload.shape[1]
    ):
        raise ValueError("pending payload banks and metadata do not match")
    output_norm = norm_gate is not None
    if output_norm != (norm_weight is not None) or output_norm != (
        norm_eps is not None
    ):
        raise ValueError("norm_gate, norm_weight and norm_eps go together")
    if output_norm and (
        norm_gate.shape != (batch * tokens, value_heads * value_dim)
        or norm_gate.stride(1) != 1
        or norm_weight.shape != (value_dim,)
        or not norm_weight.is_contiguous()
    ):
        raise ValueError(
            "norm_gate must be [B * T, HV * V] with unit inner stride and "
            "norm_weight a contiguous [V]"
        )
    out = q.new_empty(batch, tokens, value_heads, value_dim)
    if batch == 0:
        return out
    args = (
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        out,
        state,
        read_indices,
        payload[:, layer],
        pending_rows,
        pending_steps,
        pending_pages,
        scale,
        capacity,
        tokens,
        payload.stride(0),
        pending_pages.stride(0),
        layer * pending_pages.stride(1),
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        a.stride(0),
        a.stride(1),
        a.stride(2),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        state.stride(0),
        out if norm_gate is None else norm_gate,
        A_log if norm_weight is None else norm_weight,
        0.0 if norm_eps is None else norm_eps,
        0 if norm_gate is None else norm_gate.stride(0),
    )
    constants = dict(
        H=heads,
        HV=value_heads,
        K=key_dim,
        V=value_dim,
        PAYLOAD_WIDTH=payload_width,
        STATE_BYTES=state.element_size(),
        ROWS_PER_LANE=_ROWS_PER_LANE,
        USE_QK_L2NORM=use_qk_l2norm,
        OUTPUT_NORM=output_norm,
        ROWS_ALIGNED=(
            state.data_ptr() % 16 == 0
            and state.stride(0) * state.element_size() % 16 == 0
        ),
    )
    # The committed-state verify's waves per head, whose norm order the
    # outputs keep (see the kernel).
    verify_warps = _NUM_WARPS_BY_STATE_BYTES[state.element_size()]

    def variant(num_warps: int) -> dict:
        return dict(
            NUM_WARPS=num_warps,
            NORM_IN_ONE_WAVE=output_norm and verify_warps == 1 and num_warps > 1,
            num_warps=num_warps,
        )

    num_warps = _num_warps(q.device, batch * value_heads, state.element_size())
    gluon_gdn_deferred_mtp_gfx950[(batch * value_heads,)](
        *args, **constants, **variant(num_warps)
    )
    if warm_variants:
        for other in _WAVE_CHOICES[state.element_size()]:
            if other != num_warps:
                compile_ahead(
                    gluon_gdn_deferred_mtp_gfx950,
                    *args,
                    **constants,
                    **variant(other),
                )
    return out
