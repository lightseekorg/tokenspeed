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

"""GFX950 Gluon ReplaySSM commit: replay accepted GDN tokens into the state pool."""

from __future__ import annotations

import functools

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton

# Head dims, pool dtypes and verify widths the launcher accepts; the
# registration declares the same sets so selection routes other shapes to
# another solution. Programs cover 16-row multiples of V.
GDN_REPLAY_COMMIT_KEY_DIM = 128
GDN_REPLAY_COMMIT_VALUE_DIMS = frozenset(range(16, 257, 16))
GDN_REPLAY_COMMIT_STATE_DTYPES = frozenset(
    {torch.float16, torch.bfloat16, torch.float32}
)
GDN_REPLAY_COMMIT_MAX_TOKENS = 8

# Each lane holds ROWS_PER_LANE state rows by 16-byte K runs (8 lanes per row),
# so every state access fills whole 128-byte lines and a row reduction is 16
# in-register FMAs plus a three-step butterfly. Four rows per lane amortize the
# per-token key and gate work best (BF16 Qwen4 commit, 64 requests, cold-cache
# graph replay: 2 rows ~915 us, 4 rows ~820 us); four waves cover a 128-row
# head in one program.
_ROW_LANES = 8
_MAX_ROWS_PER_LANE = 4
_MAX_WARPS = 4
# Resident waves per SIMD, capped through each program's LDS footprint (the
# key buffer): two four-wave programs per CU. The serving commit rewrites each
# state row in place soon after the verify read it; with fewer programs in
# flight each tile's store follows its load sooner. Eager Proton profiles of
# Qwen4 decode at 64 requests, by four-wave programs per CU: BF16 pool 1139,
# 806, 849 and 919 us for one to four (four is the register limit); FP32 pool
# 1840, 1760 and 1792 us for one, two and four.
_WAVES_PER_SIMD = 2
_SIMDS_PER_CU = 4


def _launch_shape(head_v_dim: int) -> tuple[int, int]:
    """The largest (rows per lane, waves) whose program rows divide V."""
    rows_per_lane = _MAX_ROWS_PER_LANE
    while head_v_dim % (_ROW_LANES * rows_per_lane):
        rows_per_lane //= 2
    num_warps = _MAX_WARPS
    while head_v_dim % (_ROW_LANES * rows_per_lane * num_warps):
        num_warps //= 2
    return rows_per_lane, num_warps


@functools.cache
def _key_rows(
    device: torch.device, token_block: int, key_dim: int, num_warps: int
) -> int:
    """Rows of the FP32 key buffer: the token block, padded so the buffer
    alone keeps about ``_WAVES_PER_SIMD`` waves per SIMD (power-of-two
    buffers: at most that many programs of four waves, slightly more for
    smaller programs)."""
    properties = torch.cuda.get_device_properties(device)
    lds_bytes = properties.shared_memory_per_multiprocessor
    programs = max(1, _WAVES_PER_SIMD * _SIMDS_PER_CU // num_warps)
    reserve = 1 << ((lds_bytes // programs).bit_length() - 1)
    return max(token_block, reserve // (4 * key_dim))


# Programs per CU of a selection's grid. The deferred-state runtime issues
# four selections per decode cycle that almost always select nothing, and
# selections of every live request when a prefill flushes pending replays.
# A full grid that tests and exits costs 47 us empty at a 64-request capacity
# (Qwen4-35B-A3B, 30 layers); with 2/4/16/32 programs per CU the empty
# launch takes 11/11/15/24 us and an all-selected one 1051/1017/946/941 us
# against 887 us for the full grid (cold-cache graph replay, in place).
_SELECTION_PROGRAMS_PER_CU = 16


@functools.cache
def _selection_programs(device: torch.device) -> int:
    """Programs of a selection's grid (see ``_SELECTION_PROGRAMS_PER_CU``)."""
    properties = torch.cuda.get_device_properties(device)
    return _SELECTION_PROGRAMS_PER_CU * properties.multi_processor_count


_GL_STATE_DTYPES = {
    torch.bfloat16: gl.bfloat16,
    torch.float16: gl.float16,
    torch.float32: gl.float32,
}


def _gdn_replay_commit_launch_metadata(grid, kernel, args):
    """Report the commit's state and payload traffic to Proton."""
    batch, layers, tokens = args["B"], args["L"], args["T"]
    heads, value_dim, key_dim = args["HV"], args["V"], args["K"]
    state_bytes = heads * value_dim * key_dim * args["STATE_BYTES"]
    payload_bytes = tokens * args["PAYLOAD_WIDTH"] * args["payload"].element_size()
    return {
        "name": kernel.name,
        # Decay, prediction and rank-1 update per entry and token, at most T.
        "flops32": 6 * layers * batch * tokens * heads * value_dim * key_dim,
        "bytes": layers * batch * (2 * state_bytes + payload_bytes),
    }


@gluon.jit
def _gdn_replay_commit_block(payload, parameters, state_addresses, state_row_strides, read_indices, write_indices, accepted_length, seq, layer, head_v, value_block, B, T, payload_layer_stride, H: gl.constexpr, HV: gl.constexpr, K: gl.constexpr, V: gl.constexpr, PAYLOAD_WIDTH: gl.constexpr, STATE_DTYPE: gl.constexpr, ROWS_ALIGNED: gl.constexpr, PAYLOAD_ALIGNED: gl.constexpr, NUM_WARPS: gl.constexpr, TB: gl.constexpr, KEY_ROWS: gl.constexpr, BV: gl.constexpr, state_layout: gl.constexpr):  # fmt: skip
    """Replay one request's accepted tokens on one ``[BV, K]`` block of one
    layer's state head; a negative write row skips it."""
    row_layout: gl.constexpr = gl.SliceLayout(1, state_layout)
    key_layout: gl.constexpr = gl.SliceLayout(0, state_layout)
    KEY_WIDTH: gl.constexpr = H * K
    VALUE_WIDTH: gl.constexpr = HV * V
    head_k = head_v // (HV // H)
    layer_request = layer * B + seq
    write_idx = gl.load(write_indices + layer_request).to(gl.int64)
    if write_idx >= 0:
        read_idx = gl.load(read_indices + layer_request).to(gl.int64)
        steps = gl.minimum(gl.maximum(gl.load(accepted_length + seq), 0), T)
        pool = gl.load(state_addresses + layer).to(gl.pointer_type(STATE_DTYPE))
        row_stride = gl.load(state_row_strides + layer)

        value_rows = value_block * BV + gl.arange(0, BV, layout=row_layout)
        keys = gl.arange(0, K, layout=key_layout)
        tile_offsets = value_rows[:, None] * K + keys[None, :]
        head_offset = head_v * (V * K)
        src = pool + gl.maximum(read_idx, 0) * row_stride + head_offset
        dst = pool + write_idx * row_stride + head_offset
        if ROWS_ALIGNED:
            src = gl.multiple_of(src, 16)
            dst = gl.multiple_of(dst, 16)

        # Accepted tokens' rows: raw keys, values and gate logits.
        rows = (
            payload
            + layer.to(gl.int64) * payload_layer_stride
            + seq.to(gl.int64) * T * PAYLOAD_WIDTH
        )
        if PAYLOAD_ALIGNED:
            rows = gl.multiple_of(rows, 8)
        # Keys are normalized once per program, a few per lane, and shared
        # through LDS: per lane per row-group they would cost a division for
        # each of its 16 keys and token.
        norm_layout: gl.constexpr = gl.BlockedLayout(
            [1, 4], [2, 32], [NUM_WARPS, 1], [1, 0]
        )
        # Tokens past T re-read row T - 1 (never used): unmasked loads keep
        # the issue free of branches.
        norm_tokens = gl.minimum(
            gl.arange(0, TB, layout=gl.SliceLayout(1, norm_layout)), T - 1
        )
        norm_keys = gl.arange(0, K, layout=gl.SliceLayout(0, norm_layout))
        key_tokens = gl.load(
            rows
            + head_k * K
            + norm_tokens[:, None] * PAYLOAD_WIDTH
            + norm_keys[None, :]
        )
        value_tokens = ()
        a_raw = ()
        b_raw = ()
        for t in gl.static_range(TB):
            token = rows + gl.minimum(t, T - 1) * PAYLOAD_WIDTH
            value_tokens += (gl.load(token + KEY_WIDTH + head_v * V + value_rows),)
            gate = token + KEY_WIDTH + VALUE_WIDTH + head_v
            a_raw += (gl.load(gate),)
            b_raw += (gl.load(gate + HV),)

        # Keep the payload loads ahead of the state's: loads complete in
        # order, so the key normalization waits on them alone.
        gl.amd.hint.sched_barrier()
        # A negative read row starts from zero; row 0 is read in its place.
        # Streaming (nt) loads and stores: the state is touched once per cycle,
        # and in serving the plain versions measured ~10% slower.
        state = gl.load(src + tile_offsets, cache_modifier=".cg")
        gl.amd.hint.sched_barrier()
        state = gl.where(read_idx >= 0, state, gl.zeros_like(state))

        keys_raw = key_tokens.to(gl.float32)
        # KEY_ROWS >= TB rows: the rows past TB only reserve LDS, which caps
        # the resident programs (see _WAVES_PER_SIMD).
        smem_keys = gl.allocate_shared_memory(
            gl.float32, [KEY_ROWS, K], gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
        )
        smem_keys.slice(0, TB).store(
            keys_raw / gl.sqrt(gl.sum(keys_raw * keys_raw, axis=1) + 1e-6)[:, None]
        )
        key_rows = smem_keys.reinterpret(
            layout=gl.SwizzledSharedLayout(1, 1, 1, order=[0])
        )
        # The state conversion must not be hoisted into the key setup, where
        # it would wait on the state.
        gl.amd.hint.sched_barrier()
        # Orders the normalized-key LDS stores above before every token's
        # key_rows reads below, once, ahead of the token branches. Without
        # it the membar pass places one barrier inside each `t < steps`
        # branch, one per unrolled token, which measured up to 3% slower on
        # BF16 pools at 8 tokens (same results).
        gl.barrier()
        state = state.to(gl.float32)
        neg_a = -gl.exp(gl.load(parameters + layer * 2 * HV + head_v).to(gl.float32))
        bias = gl.load(parameters + layer * 2 * HV + HV + head_v).to(gl.float32)
        for t in gl.static_range(TB):
            if t < steps:
                k_t = key_rows.index(t).load(key_layout)
                x = a_raw[t].to(gl.float32) + bias
                softplus = gl.where(x <= 20.0, gl.log(1.0 + gl.exp(x)), x)
                decay = gl.exp(neg_a * softplus)
                beta = 1.0 / (1.0 + gl.exp(-b_raw[t].to(gl.float32)))
                state = state * decay
                delta = value_tokens[t].to(gl.float32) - gl.sum(
                    state * k_t[None, :], axis=1
                )
                state += k_t[None, :] * (delta * beta)[:, None]

        gl.store(dst + tile_offsets, state.to(STATE_DTYPE), cache_modifier=".cs")


@gluon.jit
def _gdn_selected_count(request_mask, B, BLOCK: gl.constexpr, layout: gl.constexpr):
    """How many requests ``request_mask[:B]`` selects."""
    offsets = gl.arange(0, BLOCK, layout=layout)
    count = gl.sum(gl.zeros([BLOCK], gl.int32, layout=layout), axis=0)
    for start in range(0, B, BLOCK):
        rows = start + offsets
        count += gl.sum(
            gl.load(request_mask + rows, mask=rows < B, other=0).to(gl.int32), axis=0
        )
    return count


@gluon.jit
def _gdn_selected_request(request_mask, B, j, BLOCK: gl.constexpr, layout: gl.constexpr):  # fmt: skip
    """The index of the ``j``-th request ``request_mask[:B]`` selects."""
    offsets = gl.arange(0, BLOCK, layout=layout)
    zero = gl.sum(gl.zeros([BLOCK], gl.int32, layout=layout), axis=0)
    seq = zero
    before = zero
    for start in range(0, B, BLOCK):
        rows = start + offsets
        flags = gl.load(request_mask + rows, mask=rows < B, other=0).to(gl.int32)
        rank = gl.cumsum(flags, axis=0) + before
        seq += gl.sum(gl.where((flags != 0) & (rank == j + 1), rows, 0), axis=0)
        before += gl.sum(flags, axis=0)
    return seq


@gluon.jit(
    launch_metadata=_gdn_replay_commit_launch_metadata,
    do_not_specialize=("B", "T", "payload_layer_stride", "L"),
    do_not_specialize_on_alignment=("read_indices", "write_indices", "accepted_length"),
)
def gluon_gdn_replay_commit_gfx950(
    payload,
    parameters,
    state_addresses,
    state_row_strides,
    read_indices,
    write_indices,
    accepted_length,
    request_mask,
    selected_requests,
    B,
    T,
    payload_layer_stride,
    L,
    H: gl.constexpr,
    HV: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    PAYLOAD_WIDTH: gl.constexpr,
    STATE_DTYPE: gl.constexpr,
    STATE_BYTES: gl.constexpr,
    ROWS_ALIGNED: gl.constexpr,
    PAYLOAD_ALIGNED: gl.constexpr,
    ROWS_PER_LANE: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    TB: gl.constexpr,
    HAS_MASK: gl.constexpr,
    HAS_SELECTION: gl.constexpr,
    KEY_ROWS: gl.constexpr,
):
    """Replay up to T accepted tokens of ``[BV, K]`` blocks of state heads.

    Without a selection, program ``pid`` covers value block ``pid % NVB`` of
    head ``(pid // NVB) % HV`` of layer ``(pid // (NVB * HV)) % L`` for
    request ``pid // (NVB * HV * L)``. With ``selected_requests`` (request
    rows, their count at offset B) or ``request_mask``, a capped grid splits
    the blocks of the selected requests into contiguous shares, so a
    selection of few or no requests costs a few programs rather than a full
    grid. A negative
    write row skips the request; a negative read row starts from a zero
    state.

    The recurrence is the sequential FP32 delta rule of the portable kernel,
    in the same operation order: ``S = g S; d = v - S k; S += k (beta d)``
    with L2-normalized keys, then one rounding to the pool dtype.
    """
    VEC: gl.constexpr = 16 // STATE_BYTES
    state_layout: gl.constexpr = gl.BlockedLayout(
        [ROWS_PER_LANE, VEC], [8, 8], [NUM_WARPS, 1], [1, 0]
    )
    BV: gl.constexpr = ROWS_PER_LANE * 8 * NUM_WARPS
    NVB: gl.constexpr = V // BV

    pid = gl.program_id(0)
    if HAS_MASK or HAS_SELECTION:
        SELECT_BLOCK: gl.constexpr = 64 * NUM_WARPS
        select_layout: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
        blocks = NVB * HV * L
        if HAS_SELECTION:
            count = gl.load(selected_requests + B)
        else:
            count = _gdn_selected_count(request_mask, B, SELECT_BLOCK, select_layout)
        # Each program takes a contiguous share of the selected requests'
        # blocks, so it looks a request up only when its share reaches the
        # next one (about once), not per block.
        total = count * blocks
        share = gl.cdiv(total, gl.num_programs(0))
        first = pid * share
        current = pid * 0 - 1
        seq = pid * 0
        for item in range(first, gl.minimum(first + share, total)):
            selected = item // blocks
            if selected != current:
                if HAS_SELECTION:
                    seq = gl.load(selected_requests + selected)
                else:
                    seq = _gdn_selected_request(
                        request_mask, B, selected, SELECT_BLOCK, select_layout
                    )
                current = selected
            block = item - selected * blocks
            _gdn_replay_commit_block(
                payload, parameters, state_addresses, state_row_strides,
                read_indices, write_indices, accepted_length, seq,
                block // (NVB * HV), (block // NVB) % HV, block % NVB, B, T,
                payload_layer_stride, H, HV, K, V, PAYLOAD_WIDTH, STATE_DTYPE,
                ROWS_ALIGNED, PAYLOAD_ALIGNED, NUM_WARPS, TB, KEY_ROWS, BV,
                state_layout,
            )  # fmt: skip
    else:
        _gdn_replay_commit_block(
            payload, parameters, state_addresses, state_row_strides,
            read_indices, write_indices, accepted_length,
            pid // (NVB * HV * L), (pid // (NVB * HV)) % L, (pid // NVB) % HV,
            pid % NVB, B, T, payload_layer_stride, H, HV, K, V, PAYLOAD_WIDTH,
            STATE_DTYPE, ROWS_ALIGNED, PAYLOAD_ALIGNED, NUM_WARPS, TB, KEY_ROWS,
            BV, state_layout,
        )  # fmt: skip


def launch_gluon_gdn_replay_commit_gfx950(
    payload: torch.Tensor,
    parameters: torch.Tensor,
    *,
    state_addresses: torch.Tensor,
    state_row_strides: torch.Tensor,
    read_indices: torch.Tensor,
    write_indices: torch.Tensor,
    accepted_length: torch.Tensor,
    request_mask: torch.Tensor | None,
    selected_requests: torch.Tensor | None,
    draft_token_num: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    state_dtype: torch.dtype,
    rows_aligned: bool,
) -> None:
    """Replay every layer's accepted GDN tokens and write the final states.

    Args:
        payload: Contiguous ``[L, rows, H*K + HV*V + 2*HV]`` raw K/V/a/b rows;
            request ``n``'s token ``t`` is row ``n * T + t`` of each layer.
        parameters: FP32 ``[L, 2, HV]`` A_log / dt_bias table.
        state_addresses: uint64 ``[L]`` K-last ``[rows, HV, V, K]`` pool bases.
        state_row_strides: int64 ``[L]`` pool row strides in elements.
        read_indices: int32 ``[L, B]`` committed-state rows (negative: zero).
        write_indices: int32 ``[L, B]`` destination rows (negative: skipped).
        accepted_length: int32 ``[B]`` tokens to replay, clamped to ``[0, T]``.
        request_mask: Optional bool ``[B]``; false requests are skipped
            (the kernel finds the selected ones itself).
        selected_requests: Optional int32 ``[B + 1]`` request rows followed by
            their count. At most one of mask and selection is given.
        draft_token_num: Verify width ``T`` (at most 8).
        num_k_heads, num_v_heads, head_k_dim, head_v_dim: GDN geometry
            (``K = 128``, ``V`` a multiple of 16 up to 256).
        state_dtype: Pool dtype (BF16, FP16 or FP32).
        rows_aligned: Whether every pool base and row stride is a multiple of
            16 bytes, enabling 16-byte state accesses.
    """
    if head_k_dim != GDN_REPLAY_COMMIT_KEY_DIM or (
        head_v_dim not in GDN_REPLAY_COMMIT_VALUE_DIMS
    ):
        raise ValueError(f"unsupported GDN head dims K={head_k_dim} V={head_v_dim}")
    if state_dtype not in GDN_REPLAY_COMMIT_STATE_DTYPES:
        raise ValueError(f"unsupported GDN replay state dtype {state_dtype}")
    if not 1 <= draft_token_num <= GDN_REPLAY_COMMIT_MAX_TOKENS:
        raise ValueError(f"unsupported GDN replay width {draft_token_num}")
    if num_v_heads % num_k_heads:
        raise ValueError("value heads must be a multiple of key heads")
    if request_mask is not None and selected_requests is not None:
        raise ValueError("give at most one of request_mask and selected_requests")
    num_layers = payload.shape[0]
    batch = accepted_length.numel()
    payload_width = (
        num_k_heads * head_k_dim + num_v_heads * head_v_dim + 2 * num_v_heads
    )
    if payload.shape[-1] != payload_width or payload.stride(1) != payload_width:
        raise ValueError("payload rows must be contiguous K/V/a/b rows")
    rows_per_lane, num_warps = _launch_shape(head_v_dim)
    # Tokens solved per program, bucketed so a server's fixed T compiles once.
    token_block = triton.next_power_of_2(draft_token_num)
    value_blocks = head_v_dim // (_ROW_LANES * rows_per_lane * num_warps)
    programs = batch * num_layers * num_v_heads * value_blocks
    if request_mask is not None or selected_requests is not None:
        # A capped grid splits the selected requests' blocks; a full grid
        # would mostly test and exit.
        programs = min(programs, _selection_programs(payload.device))
    if programs == 0:
        return
    gluon_gdn_replay_commit_gfx950[(programs,)](
        payload,
        parameters,
        state_addresses,
        state_row_strides,
        read_indices,
        write_indices,
        accepted_length,
        request_mask,
        selected_requests,
        batch,
        draft_token_num,
        payload.stride(0),
        num_layers,
        H=num_k_heads,
        HV=num_v_heads,
        K=head_k_dim,
        V=head_v_dim,
        PAYLOAD_WIDTH=payload_width,
        STATE_DTYPE=_GL_STATE_DTYPES[state_dtype],
        STATE_BYTES=state_dtype.itemsize,
        ROWS_ALIGNED=rows_aligned,
        # 16-byte token rows let the key loads vectorize.
        PAYLOAD_ALIGNED=(
            payload.data_ptr() % 16 == 0
            and (payload.stride(0) * payload.element_size()) % 16 == 0
            and (payload_width * payload.element_size()) % 16 == 0
        ),
        ROWS_PER_LANE=rows_per_lane,
        NUM_WARPS=num_warps,
        TB=token_block,
        HAS_MASK=request_mask is not None,
        HAS_SELECTION=selected_requests is not None,
        KEY_ROWS=_key_rows(payload.device, token_block, head_k_dim, num_warps),
        num_warps=num_warps,
    )
