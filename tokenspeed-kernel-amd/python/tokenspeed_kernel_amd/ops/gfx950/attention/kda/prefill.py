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

"""Chunk-parallel KDA prefill for GFX950.

The production ``kda_recurrent`` runs a serial token-by-token scan that is
optimal for decode but leaves the machine idle during long prefills. This module
provides a chunk-parallel prefill built on the gated delta-rule (WY) chunking
scheme (Yang et al., DeltaNet-2). For each chunk the intra-chunk work is a set of
matmuls (parallel across all chunks); only the inter-chunk state carry stays
sequential:

    bg = cumsum(g)                              # per-channel gate
    Akk = tril(diag(beta) . Kd . Ki^T, -1)       # state-independent
    T   = (I + Akk)^{-1}                         # FP32, by band
    u   = T . (beta.V) , W = T . (beta.Kd)
    Aqk = tril(scale.Qd.Ki^T, 0), Kg = Kn.e^(bg_last-bg)
    -- sequential over chunks --
    v_new = u - W . H
    o     = Qd . H + tril(Qd Ki^T, 0) . v_new
    H     = exp(bg_last) . H + (Kn.exp(bg_last-bg))^T . v_new

with Kd = Kn.e^{bg}, Ki = Kn.e^{-bg}, Qd = scale . Qn.e^{bg}.

Variable-length prefill: multiple requests are packed into one flat token buffer
and delimited by ``cu_seqlens`` (a prefix-sum of per-sequence lengths).
Each prepare program finds its global chunk's ``(sequence, local-chunk)``
from the device bounds (``_program_chunk``), so chunks never span a sequence
boundary, the chunk-local cumsum resets per sequence, and the sequential scan
restarts ``H`` from each sequence's own initial state. A single sequence is
just the ``N = 1`` case (``cu_seqlens = [0, T]``). Every kernel reads the live
bounds on device, so a launch sized for capacity bounds (a captured graph's)
serves any live lengths within them; programs past the live chunks exit.

With checkpoints, the walk also stores the state at every whole multiple of
an interval (a multiple of the chunk size) into each sequence: the in-forward
State checkpoints a prefix cache resumes from, without a second scan.

One program prepares each (chunk, head). It holds the chunk as four 16-token
bands, so pairwise gates are split at band boundaries: each exponential spans
at most one band, or decays between bands. Akk and Aqk come from batched band
MFMAs, I + Akk is inverted in FP32 by band, and W, U, Qg, Kg, Aqk and the
chunk's decay go to memory. The walk then carries the state across chunks.
When too few sequences would idle the GPU, it splits each sequence into time
groups that are summarized, chained and walked in parallel.
"""

from __future__ import annotations

import functools
import itertools
from typing import NamedTuple

import torch
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon
from tokenspeed_kernel_amd.launch_cache import cached_launch

_CHUNK_SIZE = 64
_SUBCHUNK_SIZE = 16
_PREPARE_WARPS = 4
cdna4 = gl.amd.cdna4


class PrefillConv(NamedTuple):
    """The causal conv (with SiLU) a prefill applies to its q, k and v inputs.

    Attributes:
        weight: ``[3*H*K, width]`` taps over the packed ``[q | k | v]``
            channels.
        states: Channel-major ``[blocks, 3*H*K, >= width - 1]`` windows, the
            inputs just before each block's sequence, oldest first.
        blocks: ``[N]`` window block of each sequence; below 0 for none.
        has_history: ``[N]`` whether a sequence's block holds its window
            (else the window is zeros).
    """

    weight: torch.Tensor
    states: torch.Tensor
    blocks: torch.Tensor
    has_history: torch.Tensor


class PrefillGateProjection(NamedTuple):
    """The low-rank decay-gate projection the prepare kernel applies itself.

    The raw gate is ``f_a f_b^T``, rounded to the activation dtype, as a
    separate projection would produce it.

    Attributes:
        f_a: ``[T, R]`` low-rank gate activations; rows may be strided (such
            as columns of a wider projection output), columns contiguous.
        f_b: ``[H * K, R]`` contiguous up-projection weight.
    """

    f_a: torch.Tensor
    f_b: torch.Tensor


class PrefillCapacity(NamedTuple):
    """Planning bounds of a launch whose live bounds are read on device.

    A captured graph replays one launch for any live lengths within them:
    the grid covers every chunk ``num_sequences`` sequences of
    ``token_capacity`` packed tokens can hold, and programs past the live
    chunks exit.

    Attributes:
        token_capacity: Packed token rows of the inputs.
        num_sequences: Sequence slots of ``cu_seqlens``.
    """

    token_capacity: int
    num_sequences: int


class PrefillCheckpoints(NamedTuple):
    """Recurrent states the scan stores from inside its walk.

    Sequence ``i`` stores ``length_i // every`` states, the ``j``-th (the
    state after ``(j + 1) * every`` of its tokens) at row
    ``starts[i] + j`` of ``states``.

    Attributes:
        every: Interval in tokens, a positive multiple of the chunk size.
        states: ``[rows, H, V, K]`` V-major states (FP32 or BF16).
        starts: ``[N + 1]`` int32 cumulative per-sequence counts.
    """

    every: int
    states: torch.Tensor
    starts: torch.Tensor


def _prefill_launch_metadata(grid, kernel, args):
    return {"name": kernel.name}


@gluon.jit
def _band_index(n: gl.constexpr, axis: gl.constexpr, layout: gl.constexpr):
    """arange(n) along ``axis`` of a rank-3 tensor in ``layout``."""
    if axis == 0:
        index = gl.arange(0, n, layout=gl.SliceLayout(1, gl.SliceLayout(2, layout)))
        index = index[:, None, None]
    elif axis == 1:
        index = gl.arange(0, n, layout=gl.SliceLayout(0, gl.SliceLayout(2, layout)))
        index = index[None, :, None]
    else:
        index = gl.arange(0, n, layout=gl.SliceLayout(0, gl.SliceLayout(1, layout)))
        index = index[None, None, :]
    return index


@gluon.jit
def _mm_f32(
    lhs, rhs, layout: gl.constexpr, a_layout: gl.constexpr, b_layout: gl.constexpr
):
    acc = gl.zeros(lhs.shape, gl.float32, layout)
    return cdna4.mfma(
        gl.convert_layout(lhs, a_layout), gl.convert_layout(rhs, b_layout), acc
    )


@gluon.jit
def _shift_bands(
    diagonal, s: gl.constexpr, NB: gl.constexpr, BC: gl.constexpr, layout: gl.constexpr
):
    """The [NB * BC, BC] blocks in LDS ``diagonal`` moved down ``s`` bands, as [NB, BC, BC].

    Bands below s are zero.
    """
    band = _band_index(NB, 0, layout)
    shifted = gl.zeros([NB, BC, BC], gl.float32, layout)
    for b in gl.static_range(s, NB):
        part = diagonal.slice((b - s) * BC, BC, dim=0).load(gl.SliceLayout(0, layout))
        shifted = gl.where(band == b, part[None, :, :], shifted)
    return shifted


@gluon.jit
def _reciprocal(x):
    """Approximate 1 / x (1 ULP); 0 for infinite x."""
    return gl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1", "=v,v", [x], dtype=gl.float32, is_pure=True, pack=1
    )


@gluon.constexpr_function
def _conv_rows_layout(NB, BC):
    """A thread holds a band's BC rows of two adjacent channels, so each input
    row is loaded once and every tap's shifted row is already a register."""
    return gl.BlockedLayout([1, BC, 2], [1, 1, 64], [NB, 1, 1], [2, 1, 0])


@gluon.jit
def _conv_load(
    x,
    window,
    weight,
    channel,
    rows_left,
    token0,
    history,
    x_stride,
    weight_strides,
    window_strides,
    NB: gl.constexpr,
    BC: gl.constexpr,
    D: gl.constexpr,
    WIDTH: gl.constexpr,
):
    """Issue the loads of one conv tile: its taps and its input rows.

    ``x`` points at the chunk's first token in these channels, and the
    ``WIDTH - 1`` tokens before it, if any, are in the same sequence. Inputs
    before the sequence come from its ``window`` (zeros without ``history``).
    Returns the taps (FP32, one per tap) and the ``BC + WIDTH - 1`` input
    rows of each band, for ``_conv_finish``; loading every tile before
    finishing any keeps all their loads in flight at once.
    """
    rows: gl.constexpr = _conv_rows_layout(NB, BC)
    row_layout: gl.constexpr = gl.SliceLayout(1, rows)
    band = gl.arange(0, NB, layout=gl.SliceLayout(1, row_layout))[:, None]
    col = gl.arange(0, D, layout=gl.SliceLayout(0, row_layout))[None, :]
    taps_layout: gl.constexpr = gl.BlockedLayout([2, WIDTH], [64, 1], [1, NB], [1, 0])
    tap_index = gl.arange(0, WIDTH, layout=gl.SliceLayout(0, taps_layout))[None, :]
    taps = gl.load(
        weight
        + (channel + gl.arange(0, D, layout=gl.SliceLayout(1, taps_layout)))[:, None]
        * weight_strides[0]
        + tap_index * weight_strides[1]
    ).to(gl.float32)
    tap = ()
    for j in gl.static_range(WIDTH):
        tap_j = gl.sum(gl.where(tap_index == j, taps, 0.0), axis=1)
        tap = tap + (gl.convert_layout(tap_j, gl.SliceLayout(0, row_layout))[None, :],)

    # Buffer offsets are unsigned, so they start at the earliest input read.
    lead = gl.minimum(token0, WIDTH - 1)
    x -= lead.to(gl.int64) * x_stride
    inputs = ()
    for i in gl.static_range(BC + WIDTH - 1):
        source = band * BC + i - (WIDTH - 1)
        value = cdna4.buffer_load(
            x,
            (source + lead) * x_stride + col,
            mask=(source + token0 >= 0) & (source < rows_left),
        )
        if i < WIDTH - 1:
            before = source + token0 < 0
            old = gl.load(
                window
                + (channel + col) * window_strides[0]
                + (WIDTH - 1 + token0 + source) * window_strides[1],
                mask=before & history,
                other=0.0,
            )
            value = gl.where(before, old, value)
        inputs = inputs + (value,)
    return tap, inputs


@gluon.jit
def _conv_finish(
    tap,
    inputs,
    dtype: gl.constexpr,
    NB: gl.constexpr,
    BC: gl.constexpr,
    D: gl.constexpr,
    WIDTH: gl.constexpr,
    layout: gl.constexpr,
):
    """The chunk's [NB, BC, D] rows after the causal conv and SiLU, from
    ``_conv_load``'s taps and inputs.

    The taps accumulate in FP32 and SiLU divides approximately; the output is
    rounded once to ``dtype``. Needs one warp per band.
    """
    LOG2E: gl.constexpr = 1.4426950408889634
    rows: gl.constexpr = _conv_rows_layout(NB, BC)
    row_layout: gl.constexpr = gl.SliceLayout(1, rows)
    row = gl.arange(0, BC, layout=gl.SliceLayout(0, gl.SliceLayout(2, rows)))
    row = row[None, :, None]
    out = gl.zeros([NB, BC, D], dtype, rows)
    for i in gl.static_range(BC):
        acc = gl.zeros([NB, D], gl.float32, row_layout)
        for j in gl.static_range(WIDTH):
            acc = gl.fma(inputs[i + j].to(gl.float32), tap[j], acc)
        silu = acc * _reciprocal(1.0 + gl.exp2(-LOG2E * acc))
        out = gl.where(row == i, silu.to(dtype)[:, None, :], out)
    return gl.convert_layout(out, layout)


@gluon.jit
def _store_conv_window(
    x,
    window,
    head,
    seqlen,
    history,
    valid,
    x_stride,
    window_strides,
    H: gl.constexpr,
    D: gl.constexpr,
    WIDTH: gl.constexpr,
    NW: gl.constexpr,
):
    """Replace a head's q/k/v windows with the sequence's last WIDTH - 1 inputs.

    ``x`` points at the sequence's first token. A sequence shorter than the
    window keeps the newest inputs of its old window. Nothing is written
    unless ``valid``.
    """
    layout: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [NW, 1], [1, 0])
    position = gl.arange(0, NW, layout=gl.SliceLayout(1, layout))[:, None]
    col = gl.arange(0, D, layout=gl.SliceLayout(0, layout))[None, :]
    live = position < WIDTH - 1
    source = seqlen - (WIDTH - 1) + position
    channels = (head * D + col, H * D + head * D + col, 2 * H * D + head * D + col)
    news = ()
    for part in gl.static_range(3):
        from_x = gl.load(
            x + source.to(gl.int64) * x_stride + channels[part],
            mask=live & (source >= 0),
            other=0.0,
        )
        from_window = gl.load(
            window
            + channels[part] * window_strides[0]
            + (WIDTH - 1 + source) * window_strides[1],
            mask=live & (source < 0) & history,
            other=0.0,
        )
        news = news + (gl.where(source >= 0, from_x, from_window),)
    # Every read of the old window precedes the first write of the new one.
    gl.barrier()
    for part in gl.static_range(3):
        gl.store(
            window + channels[part] * window_strides[0] + position * window_strides[1],
            news[part],
            mask=live & valid,
        )


@gluon.jit
def _program_chunk(cu_seqlens, num_sequences, chunk, BT: gl.constexpr):
    """The sequence and local chunk of packed chunk ``chunk``.

    Chunks number every sequence's ``ceil(length / BT)`` chunks in sequence
    order, read from the device bounds, so a launch sized for more chunks
    than the live bounds hold needs no host plan. Past the last chunk the
    sequence is -1.
    """
    sequence = -1
    local_chunk = 0
    first = 0
    end = gl.load(cu_seqlens).to(gl.int32)
    for row in range(num_sequences):
        begin = end
        end = gl.load(cu_seqlens + row + 1).to(gl.int32)
        count = gl.cdiv(end - begin, BT)
        hit = (sequence < 0) & (chunk < first + count)
        sequence = gl.where(hit, row, sequence)
        local_chunk = gl.where(hit, chunk - first, local_chunk)
        first += count
    return sequence, local_chunk


@cached_launch
@gluon.jit(
    launch_metadata=_prefill_launch_metadata, do_not_specialize=("num_sequences",)
)
def gluon_kda_paged_prefill_prepare_gfx950(
    q,
    k,
    v,
    raw_g,
    raw_beta,
    a_log,
    dt_bias,
    qg,
    w,
    u,
    kg,
    aqk,
    decay,
    cu_seqlens,
    num_sequences,
    beta_stride,
    conv_weight,
    conv_states,
    conv_blocks,
    conv_history,
    qkv_stride,
    conv_weight_stride0,
    conv_weight_stride1,
    conv_state_stride0,
    conv_state_stride1,
    conv_state_stride2,
    f_a,
    f_b,
    f_a_stride,
    SCALE: gl.constexpr,
    H: gl.constexpr,
    D: gl.constexpr,
    BT: gl.constexpr,
    BC: gl.constexpr,
    NW: gl.constexpr,
    HAS_LOWER_BOUND: gl.constexpr,
    LOWER_BOUND: gl.constexpr,
    CONV: gl.constexpr,
    CONV_WIDTH: gl.constexpr,
    PROJECT_GATE: gl.constexpr,
    R: gl.constexpr,
    F_A_ALIGNED: gl.constexpr,
):
    """Everything the walk reads for one (chunk, head), in one program.

    The chunk is held as [NB, BC, D] bands, one per warp, so the band-local
    gate cumsum and every [BC, BC] block product run batched over bands. Akk
    never leaves registers: block (b, J) of every band comes from one batched
    MFMA per column band J, each band's diagonal block is inverted by repeated
    squaring, and the off-diagonal inverse blocks are built a diagonal at a
    time from band-shifted copies read back from LDS.

    With ``CONV``, ``q``, ``k`` and ``v`` are the packed ``[q | k | v]``
    inputs of the causal conv, whose outputs the program forms itself; the
    first chunk of each sequence also writes the sequence's new conv window.
    """
    NB: gl.constexpr = BT // BC
    LOG2E: gl.constexpr = 1.4426950408889634
    chunk = gl.program_id(0)
    head = gl.program_id(1)
    sequence, local_chunk = _program_chunk(cu_seqlens, num_sequences, chunk, BT)
    # A launch sized by capacity holds more programs than live chunks.
    if sequence < 0:
        return
    begin = gl.load(cu_seqlens + sequence).to(gl.int32)
    token0 = local_chunk * BT
    rows_left = gl.load(cu_seqlens + sequence + 1).to(gl.int32) - begin - token0

    mb: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[NW, 1, 1]
    )
    a3: gl.constexpr = gl.DotOperandLayout(0, mb, k_width=8)
    b3: gl.constexpr = gl.DotOperandLayout(1, mb, k_width=8)
    mf: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 4], transposed=True, warps_per_cta=[NW, 1, 1]
    )
    af: gl.constexpr = gl.DotOperandLayout(0, mf, k_width=1)
    bf: gl.constexpr = gl.DotOperandLayout(1, mf, k_width=1)
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[NW, 1]
    )
    a_op: gl.constexpr = gl.DotOperandLayout(0, mma, k_width=8)
    b_op: gl.constexpr = gl.DotOperandLayout(1, mma, k_width=8)
    gate_mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[1, NW]
    )
    gate_a: gl.constexpr = gl.DotOperandLayout(0, gate_mma, k_width=8)
    gate_b: gl.constexpr = gl.DotOperandLayout(1, gate_mma, k_width=8)
    # [NB, D] per-band rows, with the bands in each thread.
    band_layout: gl.constexpr = gl.BlockedLayout([NB, 1], [1, 64], [1, NW], [1, 0])

    # [NB, BC, D] tiles live in the FP32 MFMA result layout, a band per warp:
    # the in-band cumsum is a lower-triangular product, which yields it there.
    tile_base = ((begin + token0) * H + head) * D
    row = _band_index(NB, 0, mf) * BC + _band_index(BC, 1, mf)
    tile_offsets = row * (H * D) + _band_index(D, 2, mf)
    tile_mask = row < rows_left
    if PROJECT_GATE:
        # Start the gate projection's loads before the convolution. The f_a
        # rows every warp reads wait in LDS when 16-byte copies can fetch them.
        if F_A_ALIGNED:
            rank_copy: gl.constexpr = _walk_copy_layout(BT, R, NW)
            rank_row = gl.arange(0, BT, layout=gl.SliceLayout(1, rank_copy))[:, None]
            low_rank_rows = gl.allocate_shared_memory(
                q.dtype.element_ty, [BT, R], _walk_ring_layout(BT, R, 8)
            )
            cdna4.async_copy.buffer_load_to_shared(
                low_rank_rows,
                f_a + (begin + token0).to(gl.int64) * f_a_stride,
                rank_row * f_a_stride
                + gl.arange(0, R, layout=gl.SliceLayout(0, rank_copy))[None, :],
                mask=rank_row < rows_left,
                other=0.0,
            )
            cdna4.async_copy.commit_group()
        else:
            rank_row = gl.arange(0, BT, layout=gl.SliceLayout(1, gate_a))[:, None]
            low_rank = cdna4.buffer_load(
                f_a + (begin + token0).to(gl.int64) * f_a_stride,
                rank_row * f_a_stride
                + gl.arange(0, R, layout=gl.SliceLayout(0, gate_a))[None, :],
                mask=rank_row < rows_left,
                other=0.0,
            )
        up = gl.load(
            f_b
            + head * (D * R)
            + gl.arange(0, D, layout=gl.SliceLayout(0, gate_b))[None, :] * R
            + gl.arange(0, R, layout=gl.SliceLayout(1, gate_b))[:, None]
        )
    if CONV:
        conv_block = gl.load(conv_blocks + sequence).to(gl.int64)
        history = gl.load(conv_history + sequence).to(gl.int1) & (conv_block >= 0)
        window = conv_states + conv_block * conv_state_stride0
        window_strides = (conv_state_stride1, conv_state_stride2)
        weight_strides = (conv_weight_stride0, conv_weight_stride1)
        conv_x = q + (begin + token0).to(gl.int64) * qkv_stride + head * D
        # Every tile's loads go out before the first tile is convolved.
        tiles = ()
        for part in gl.static_range(3):
            tiles = tiles + (
                _conv_load(
                    conv_x + part * (H * D),
                    window,
                    conv_weight,
                    (part * H + head) * D,
                    rows_left,
                    token0,
                    history,
                    qkv_stride,
                    weight_strides,
                    window_strides,
                    NB,
                    BC,
                    D,
                    CONV_WIDTH,
                ),
            )
        dtype: gl.constexpr = q.dtype.element_ty
        q_tile = _conv_finish(
            tiles[0][0], tiles[0][1], dtype, NB, BC, D, CONV_WIDTH, mf
        )
        k_tile = _conv_finish(
            tiles[1][0], tiles[1][1], dtype, NB, BC, D, CONV_WIDTH, mf
        )
        v_tile = _conv_finish(
            tiles[2][0], tiles[2][1], dtype, NB, BC, D, CONV_WIDTH, mf
        )
    else:
        q_tile = cdna4.buffer_load(
            q + tile_base, tile_offsets, mask=tile_mask, other=0.0
        )
        k_tile = cdna4.buffer_load(
            k + tile_base, tile_offsets, mask=tile_mask, other=0.0
        )
        v_tile = cdna4.buffer_load(
            v + tile_base, tile_offsets, mask=tile_mask, other=0.0
        )
    g_row = _band_index(NB, 0, bf) * BC + _band_index(BC, 1, bf)
    g_mask = g_row < rows_left
    if PROJECT_GATE:
        # raw g = f_a f_b^T for this head's channels, rounded to the
        # activation dtype as the separate projection rounds it. Each warp
        # projects all BT rows onto its D / NW channels, so it reads only its
        # own rows of f_b.
        if F_A_ALIGNED:
            cdna4.async_copy.wait_group(0)
            low_rank = low_rank_rows.load(gate_a)
        gate = cdna4.mfma(low_rank, up, gl.zeros([BT, D], gl.float32, gate_mma))
        gate = gl.reshape(gate.to(q.dtype.element_ty), [NB, BC, D])
        gate = gl.convert_layout(gate, bf).to(gl.float32)
    else:
        gate = cdna4.buffer_load(
            raw_g + tile_base,
            g_row * (H * D) + _band_index(D, 2, bf),
            mask=g_mask,
            other=0.0,
        ).to(gl.float32)
    bias = gl.load(
        dt_bias
        + head * D
        + gl.arange(0, D, layout=gl.SliceLayout(0, gl.SliceLayout(1, bf)))
    ).to(gl.float32)[None, None, :]
    rate = gl.exp(gl.load(a_log + head).to(gl.float32))
    if HAS_LOWER_BOUND:
        slope = -rate * LOG2E
        gate = LOWER_BOUND / (1.0 + gl.exp2(gate * slope + slope * bias))
    else:
        x = gate + bias
        gate = -rate * (gl.maximum(x, 0.0) + gl.log(1.0 + gl.exp(-gl.abs(x))))
    gate = gl.where(g_mask, gate, 0.0)
    beta_row = (
        gl.arange(0, NB, layout=gl.SliceLayout(1, gl.SliceLayout(2, mf)))[:, None] * BC
        + gl.arange(0, BC, layout=gl.SliceLayout(0, gl.SliceLayout(2, mf)))[None, :]
    )
    beta_mask = beta_row < rows_left
    beta = cdna4.buffer_load(
        raw_beta + (begin + token0).to(gl.int64) * beta_stride + head,
        beta_row * beta_stride,
        mask=beta_mask,
        other=0.0,
    ).to(gl.float32)
    beta = gl.where(beta_mask, 1.0 / (1.0 + gl.exp(-beta)), 0.0)

    # G = pivot + in_band, in log2 units: each band's gate relative to the
    # token before it. exp(G) and exp(last - G) are split into a per-band
    # factor and exp(+-in_band), so no FP32 gate tile stays live.
    lower = gl.where(
        (_band_index(BC, 2, af) <= _band_index(BC, 1, af))
        & (_band_index(NB, 0, af) >= 0),
        LOG2E,
        0.0,
    )
    in_band = cdna4.mfma(lower, gate, gl.zeros([NB, BC, D], gl.float32, mf))
    band_total = gl.convert_layout(gl.sum(gate, axis=1), band_layout) * LOG2E
    pivot = gl.cumsum(band_total, 0) - band_total
    last = gl.sum(band_total, axis=0)
    gl.store(
        decay
        + ((begin // BT + sequence + local_chunk) * H + head) * D
        + gl.arange(0, D, layout=gl.SliceLayout(0, band_layout)),
        gl.exp2(last),
    )
    rise = gl.exp2(in_band)
    fall = gl.exp2(-in_band)
    to_pivot = gl.convert_layout(gl.exp2(pivot), gl.SliceLayout(1, mf))[:, None, :]
    to_last = gl.convert_layout(gl.exp2(last[None, :] - pivot), gl.SliceLayout(1, mf))[
        :, None, :
    ]

    # The W/U right-hand sides wait in LDS until the inverse is done.
    rhs_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[D, 8]], [BT, D], [1, 0]
    )
    key_rhs = gl.allocate_shared_memory(gl.bfloat16, [BT, D], rhs_layout)
    value_rhs = gl.allocate_shared_memory(gl.bfloat16, [BT, D], rhs_layout)
    value_rhs.store(
        gl.reshape((v_tile.to(gl.float32) * beta[:, :, None]).to(gl.bfloat16), [BT, D])
    )

    # Rows decayed to their band's pivot (lhs) and columns lifted from it; a
    # bridge exp(pivot_b - pivot_J) on row band b's rows meets column band J.
    q_f = q_tile.to(gl.float32)
    q_f = q_f * gl.rsqrt(gl.sum(q_f * q_f, axis=2) + 1e-6)[:, :, None]
    q_rows = q_f * rise * SCALE
    # Qg and Kg go out as 8 adjacent channels a lane: the lane exchange that
    # gathers them (as for q_lhs) costs less than twice the stores.
    wide_row = _band_index(NB, 0, a3) * BC + _band_index(BC, 1, a3)
    wide_offsets = wide_row * (H * D) + _band_index(D, 2, a3)
    wide_mask = wide_row < rows_left
    cdna4.buffer_store(
        gl.convert_layout((q_rows * to_pivot).to(qg.dtype.element_ty), a3),
        qg + tile_base,
        wide_offsets,
        mask=wide_mask,
    )
    q_lhs = gl.convert_layout(q_rows.to(gl.bfloat16), a3)
    k_f = k_tile.to(gl.float32)
    k_f = k_f * gl.rsqrt(gl.sum(k_f * k_f, axis=2) + 1e-6)[:, :, None]
    k_cols = k_f * fall
    cdna4.buffer_store(
        gl.convert_layout((k_cols * to_last).to(kg.dtype.element_ty), a3),
        kg + tile_base,
        wide_offsets,
        mask=wide_mask,
    )
    lifted = gl.allocate_shared_memory(gl.bfloat16, [BT, D], rhs_layout)
    lifted.store(gl.reshape(k_cols.to(gl.bfloat16), [BT, D]))
    k_rows = k_f * rise
    key_rhs.store(
        gl.reshape((k_rows * to_pivot * beta[:, :, None]).to(gl.bfloat16), [BT, D])
    )
    k_lhs = gl.convert_layout(k_rows.to(gl.bfloat16), a3)

    block_row = _band_index(NB, 0, mb) * BC + _band_index(BC, 1, mb)
    block_col = _band_index(BC, 2, mb)
    block_beta = gl.convert_layout(beta, gl.SliceLayout(2, mb))[:, :, None]
    band_mb = _band_index(NB, 0, mb)
    aqk_base = ((begin + token0) * H + head) * BT
    aqk_offsets = block_row * (H * BT) + block_col
    aqk_mask = block_row < rows_left
    pivot_band = gl.arange(0, NB, layout=gl.SliceLayout(1, band_layout))[:, None]
    n0 = gl.zeros([NB, BC, BC], gl.float32, mb)
    n1 = gl.zeros([NB, BC, BC], gl.float32, mb)
    n2 = gl.zeros([NB, BC, BC], gl.float32, mb)
    n3 = gl.zeros([NB, BC, BC], gl.float32, mb)
    for J in gl.static_range(NB):
        pivot_J = gl.sum(gl.where(pivot_band == J, pivot, 0.0), axis=0)
        # Clamped where b < J, whose blocks are masked anyway.
        bridge = gl.exp2(gl.minimum(pivot - pivot_J[None, :], 0.0))
        bridge = gl.convert_layout(bridge, gl.SliceLayout(1, a3))[:, None, :]
        column_band = (
            lifted.slice(J * BC, BC, dim=0).permute([1, 0]).load(gl.SliceLayout(0, b3))
        )
        rhs = gl.broadcast(
            column_band[None, :, :], gl.zeros([NB, D, BC], gl.bfloat16, b3)
        )[0]
        k_bridged = (k_lhs.to(gl.float32) * bridge).to(gl.bfloat16)
        q_bridged = (q_lhs.to(gl.float32) * bridge).to(gl.bfloat16)
        akk = cdna4.mfma(k_bridged, rhs, gl.zeros([NB, BC, BC], gl.float32, mb))
        aqk_block = cdna4.mfma(q_bridged, rhs, gl.zeros([NB, BC, BC], gl.float32, mb))
        column = J * BC + block_col
        cdna4.buffer_store(
            gl.where(block_row >= column, aqk_block, 0.0).to(aqk.dtype.element_ty),
            aqk + aqk_base + J * BC,
            aqk_offsets,
            mask=aqk_mask,
        )
        akk = gl.where(block_row > column, -block_beta * akk, 0.0)
        n0 = gl.where(band_mb == J, akk, n0)
        n1 = gl.where(band_mb == J + 1, akk, n1)
        n2 = gl.where(band_mb == J + 2, akk, n2)
        n3 = gl.where(band_mb == J + 3, akk, n3)

    # Diagonal blocks: (I - N)^-1 = (I + N)(I + N^2)(I + N^4)(I + N^8).
    n0 = gl.convert_layout(n0, mf)
    power = _mm_f32(n0, n0, mf, af, bf)
    x0 = n0 + gl.where(_band_index(BC, 1, mf) == _band_index(BC, 2, mf), 1.0, 0.0)
    x0 += _mm_f32(x0, power, mf, af, bf)
    power = _mm_f32(power, power, mf, af, bf)
    x0 += _mm_f32(x0, power, mf, af, bf)
    power = _mm_f32(power, power, mf, af, bf)
    x0 += _mm_f32(x0, power, mf, af, bf)

    # Off-diagonals X_{b, b-d} = X_bb sum_s N_{b, b-s} X_{b-s, b-d}, with
    # X_{b-s, b-d} diagonal d - s shifted down s bands. N_{b, b-s} is zero for
    # b < s, so so is diagonal d below band d.
    n1 = gl.convert_layout(n1, af)
    n2 = gl.convert_layout(n2, af)
    n3 = gl.convert_layout(n3, af)
    diagonal_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    diagonal0 = gl.allocate_shared_memory(gl.float32, [BT, BC], diagonal_layout)
    diagonal1 = gl.allocate_shared_memory(gl.float32, [BT, BC], diagonal_layout)
    diagonal2 = gl.allocate_shared_memory(gl.float32, [BT, BC], diagonal_layout)
    diagonal0.store(gl.reshape(x0, [BT, BC]))
    zero = gl.zeros([NB, BC, BC], gl.float32, mf)
    acc = cdna4.mfma(n1, _shift_bands(diagonal0, 1, NB, BC, bf), zero)
    x1 = _mm_f32(x0, acc, mf, af, bf)
    diagonal1.store(gl.reshape(x1, [BT, BC]))
    acc = cdna4.mfma(n1, _shift_bands(diagonal1, 1, NB, BC, bf), zero)
    acc = cdna4.mfma(n2, _shift_bands(diagonal0, 2, NB, BC, bf), acc)
    x2 = _mm_f32(x0, acc, mf, af, bf)
    diagonal2.store(gl.reshape(x2, [BT, BC]))
    acc = cdna4.mfma(n1, _shift_bands(diagonal2, 1, NB, BC, bf), zero)
    acc = cdna4.mfma(n2, _shift_bands(diagonal1, 2, NB, BC, bf), acc)
    acc = cdna4.mfma(n3, _shift_bands(diagonal0, 3, NB, BC, bf), acc)
    x3 = _mm_f32(x0, acc, mf, af, bf)

    # The inverse by column band: band b of column band J is diagonal b - J.
    # Then W and U are plain [BT, BT] x [BT, D] products.
    inverse = gl.allocate_shared_memory(
        gl.bfloat16,
        [BT, BT],
        gl.PaddedSharedLayout.with_identity_for([[BT, 8]], [BT, BT], [1, 0]),
    )
    selector = _band_index(NB, 0, mf)
    for J in gl.static_range(NB):
        block = gl.where(selector == J, x0, 0.0)
        block = gl.where(selector == J + 1, x1, block)
        block = gl.where(selector == J + 2, x2, block)
        block = gl.where(selector == J + 3, x3, block)
        inverse.slice(J * BC, BC, dim=1).store(
            gl.reshape(block.to(gl.bfloat16), [BT, BC])
        )
    inverse_a = inverse.load(a_op)
    flat_rows = gl.arange(0, BT, layout=gl.SliceLayout(1, a_op))[:, None]
    flat_offsets = (
        flat_rows * (H * D) + gl.arange(0, D, layout=gl.SliceLayout(0, a_op))[None, :]
    )
    flat_mask = flat_rows < rows_left
    zero_flat = gl.zeros([BT, D], gl.float32, mma)
    w_tile = cdna4.mfma(inverse_a, key_rhs.load(b_op), zero_flat)
    cdna4.buffer_store(
        gl.convert_layout(w_tile.to(w.dtype.element_ty), a_op),
        w + tile_base,
        flat_offsets,
        mask=flat_mask,
    )
    u_tile = cdna4.mfma(inverse_a, value_rhs.load(b_op), zero_flat)
    cdna4.buffer_store(
        gl.convert_layout(u_tile.to(u.dtype.element_ty), a_op),
        u + tile_base,
        flat_offsets,
        mask=flat_mask,
    )
    if CONV:
        if local_chunk == 0:
            _store_conv_window(
                q + begin.to(gl.int64) * qkv_stride,
                window,
                head,
                rows_left,
                history,
                conv_block >= 0,
                qkv_stride,
                window_strides,
                H,
                D,
                CONV_WIDTH,
                NW,
            )


@gluon.jit
def _decay_row(
    begin, sequence, head, H: gl.constexpr, K: gl.constexpr, BT: gl.constexpr
):
    """Offset of a sequence's first chunk row in the per-chunk decay table.

    begin // BT + sequence + local_chunk is distinct for every chunk of every
    sequence and stays below T // BT + 2 * N, so the table needs no chunk
    offsets.
    """
    return ((begin // BT + sequence) * H + head) * K


@gluon.constexpr_function
def _walk_ring_layout(rows, cols, pad):
    """Padded LDS image of a [rows, cols] bf16 ring slot.

    One wave's copy fills 512 contiguous elements, so padding goes after each
    512. A block holds rows that are rows / (512 / cols) apart, so the 16 rows
    of one MFMA read sit in different blocks, behind distinct pads.
    """
    row_bits = rows.bit_length() - 1
    low_row_bits = row_bits - ((512 // cols).bit_length() - 1)
    bases = [[0, 1 << b] for b in range(cols.bit_length() - 1)]
    bases += [[1 << b, 0] for b in range(low_row_bits, row_bits)]
    bases += [[1 << b, 0] for b in range(low_row_bits)]
    return gl.PaddedSharedLayout([[512, pad]], bases, [], [rows, cols])


@gluon.constexpr_function
def _walk_copy_layout(rows, cols, num_warps):
    """Global -> LDS copy of a ring slot: each wave fills one 512-element block."""
    row_bits = rows.bit_length() - 1
    low_row_bits = row_bits - ((512 // cols).bit_length() - 1)
    warp_bits = num_warps.bit_length() - 1
    assert warp_bits <= low_row_bits, "more warps than 512-element blocks per row band"
    vector = [[0, 1], [0, 2], [0, 4]]
    lanes = [[0, 1 << b] for b in range(3, cols.bit_length() - 1)]
    lanes += [[1 << b, 0] for b in range(low_row_bits, row_bits)]
    warps = [[1 << b, 0] for b in range(warp_bits)]
    repeats = [[1 << b, 0] for b in range(warp_bits, low_row_bits)]
    return gl.DistributedLinearLayout(vector + repeats, lanes, warps, [], [rows, cols])


@gluon.jit
def _walk_issue(
    w,
    u,
    kg,
    qg,
    aqk,
    decay,
    w_ring,
    u_ring,
    kg_ring,
    q_ring,
    a_ring,
    d_ring,
    slot,
    begin,
    length,
    head,
    token0,
    value0,
    decay_row,
    H: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BT: gl.constexpr,
    BV: gl.constexpr,
    NW: gl.constexpr,
    WRITE_OUTPUT: gl.constexpr,
):
    """Start one chunk's copies into ring ``slot`` as a single commit group.

    Rows past the sequence load as zero, so the walk needs no row masks.
    Masks are per row (and, past V, per value column), so each lane's
    16-byte vector is uniformly in or out, as direct-to-LDS copies require.
    Masked lanes read zeros past the buffer bounds: without an ``other``
    the copies need no branch and no separate zero stores.
    """
    rows_left = length - token0
    key_copy: gl.constexpr = _walk_copy_layout(BT, K, NW)
    rows = gl.arange(0, BT, layout=gl.SliceLayout(1, key_copy))
    keys = gl.arange(0, K, layout=gl.SliceLayout(0, key_copy))
    key_offsets = (token0 + rows[:, None]) * (H * K) + keys[None, :]
    key_mask = rows[:, None] < rows_left
    key_base = (begin * H + head) * K
    cdna4.async_copy.buffer_load_to_shared(
        w_ring.index(slot), w + key_base, key_offsets, mask=key_mask
    )
    cdna4.async_copy.buffer_load_to_shared(
        kg_ring.index(slot), kg + key_base, key_offsets, mask=key_mask
    )
    if WRITE_OUTPUT:
        cdna4.async_copy.buffer_load_to_shared(
            q_ring.index(slot), qg + key_base, key_offsets, mask=key_mask
        )
        a_copy: gl.constexpr = _walk_copy_layout(BT, BT, NW)
        a_rows = gl.arange(0, BT, layout=gl.SliceLayout(1, a_copy))
        a_cols = gl.arange(0, BT, layout=gl.SliceLayout(0, a_copy))
        cdna4.async_copy.buffer_load_to_shared(
            a_ring.index(slot),
            aqk + (begin * H + head) * BT,
            (token0 + a_rows[:, None]) * (H * BT) + a_cols[None, :],
            mask=a_rows[:, None] < rows_left,
        )
    u_copy: gl.constexpr = _walk_copy_layout(BT, BV, NW)
    u_rows = gl.arange(0, BT, layout=gl.SliceLayout(1, u_copy))
    u_cols = gl.arange(0, BV, layout=gl.SliceLayout(0, u_copy))
    if BV > V or not WRITE_OUTPUT:
        # Summary blocks hold transfer rows past V, which read no U.
        u_mask = (u_rows[:, None] < rows_left) & (u_cols[None, :] < V - value0)
    else:
        u_mask = u_rows[:, None] < rows_left
    cdna4.async_copy.buffer_load_to_shared(
        u_ring.index(slot),
        u + (begin * H + head) * V,
        (token0 + u_rows[:, None]) * (H * V) + value0 + u_cols[None, :],
        mask=u_mask,
    )
    # One wave's copy fills 256 contiguous floats: the decay row and the
    # 128 after it, which stay inside the table.
    d_copy: gl.constexpr = gl.BlockedLayout([4], [64], [NW], [0])
    cdna4.async_copy.buffer_load_to_shared(
        d_ring.index(slot), decay, decay_row + gl.arange(0, 256, layout=d_copy)
    )
    cdna4.async_copy.commit_group()


@gluon.jit
def _walk_chunks(
    state,
    w,
    u,
    kg,
    qg,
    aqk,
    decay,
    output,
    begin,
    length,
    sequence,
    head,
    chunk_lo,
    chunk_hi,
    value0,
    checkpoints,
    checkpoint_first,
    checkpoint_every,
    H: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BT: gl.constexpr,
    BV: gl.constexpr,
    NW: gl.constexpr,
    WRITE_OUTPUT: gl.constexpr,
    CHECKPOINTS: gl.constexpr,
):
    """Carry ``BV`` state rows from ``value0`` across chunks [chunk_lo, chunk_hi).

    Per chunk, with S the [BV, K] rows:

    ``v = U^T - S W^T``
    ``o = Qg S^T + Aqk v^T``   (WRITE_OUTPUT)
    ``S = exp(bg_last) S + v Kg``

    Each warp owns 16 whole state rows, so S and v stay in registers; as
    k_width=4 operands they are register-trivial conversions of the MFMA
    result. W, Kg, U, Qg and Aqk arrive through a two-slot LDS ring.

    With ``CHECKPOINTS``, a chunk ending a whole multiple ``j + 1`` of
    ``checkpoint_every`` tokens into the sequence also stores S at row
    ``checkpoint_first + j`` of ``checkpoints`` (``[rows, H, V, K]``).
    """
    state_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[NW, 1],
    )
    a_op: gl.constexpr = gl.DotOperandLayout(0, state_layout, k_width=4)
    b_op: gl.constexpr = gl.DotOperandLayout(1, state_layout, k_width=4)
    # The output, token-major with warps along value columns, so its stores
    # run along V and S^T and v^T are register-trivial B operands.
    out_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, NW],
    )
    out_a: gl.constexpr = gl.DotOperandLayout(0, out_layout, k_width=4)
    out_b: gl.constexpr = gl.DotOperandLayout(1, out_layout, k_width=4)
    w_ring = gl.allocate_shared_memory(
        gl.bfloat16, [2, BT, K], _walk_ring_layout(BT, K, 4)
    )
    # Transposed reads (W, U, Qg, Aqk) want a 4-element pad; Kg's plain
    # B-operand reads want 16.
    kg_ring = gl.allocate_shared_memory(
        gl.bfloat16, [2, BT, K], _walk_ring_layout(BT, K, 16)
    )
    u_ring = gl.allocate_shared_memory(
        gl.bfloat16, [2, BT, BV], _walk_ring_layout(BT, BV, 4)
    )
    if WRITE_OUTPUT:
        q_ring = gl.allocate_shared_memory(
            gl.bfloat16, [2, BT, K], _walk_ring_layout(BT, K, 4)
        )
        a_ring = gl.allocate_shared_memory(
            gl.bfloat16, [2, BT, BT], _walk_ring_layout(BT, BT, 4)
        )
    else:
        q_ring = w_ring
        a_ring = w_ring
    d_ring = gl.allocate_shared_memory(
        gl.float32, [2, 256], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )

    out_rows = gl.arange(0, BT, layout=gl.SliceLayout(1, out_layout))
    out_cols = gl.arange(0, BV, layout=gl.SliceLayout(0, out_layout))
    value_base = (begin * H + head) * V
    decay_base = _decay_row(begin, sequence, head, H, K, BT)

    if chunk_lo < chunk_hi:
        _walk_issue(
            w,
            u,
            kg,
            qg,
            aqk,
            decay + decay_base,
            w_ring,
            u_ring,
            kg_ring,
            q_ring,
            a_ring,
            d_ring,
            0,
            begin,
            length,
            head,
            chunk_lo * BT,
            value0,
            chunk_lo * (H * K),
            H,
            K,
            V,
            BT,
            BV,
            NW,
            WRITE_OUTPUT,
        )
    for local_chunk in range(chunk_lo, chunk_hi):
        token0 = local_chunk * BT
        slot = (local_chunk - chunk_lo) % 2
        # Wait before issuing the next chunk, so the wait never covers it.
        cdna4.async_copy.wait_group(0)
        if local_chunk + 1 < chunk_hi:
            _walk_issue(
                w,
                u,
                kg,
                qg,
                aqk,
                decay + decay_base,
                w_ring,
                u_ring,
                kg_ring,
                q_ring,
                a_ring,
                d_ring,
                1 - slot,
                begin,
                length,
                head,
                token0 + BT,
                value0,
                (local_chunk + 1) * (H * K),
                H,
                K,
                V,
                BT,
                BV,
                NW,
                WRITE_OUTPUT,
            )

        state_bf16 = state.to(gl.bfloat16)
        state_a = gl.convert_layout(state_bf16, a_op)
        w_t = w_ring.index(slot).permute([1, 0]).load(b_op)
        zero = gl.zeros([BV, BT], gl.float32, state_layout)
        u_t = u_ring.index(slot).permute([1, 0]).load(state_layout)
        v = (u_t.to(gl.float32) - cdna4.mfma(state_a, w_t, zero)).to(gl.bfloat16)
        v_a = gl.convert_layout(v, a_op)
        if WRITE_OUTPUT:
            # o = Qg S^T + Aqk v^T; the producer zero-fills Aqk above the diagonal.
            out = cdna4.mfma(
                q_ring.index(slot).load(out_a),
                gl.convert_layout(gl.permute(state_bf16, [1, 0]), out_b),
                gl.zeros([BT, BV], gl.float32, out_layout),
            )
            out = cdna4.mfma(
                a_ring.index(slot).load(out_a),
                gl.convert_layout(gl.permute(v, [1, 0]), out_b),
                out,
            )
            cdna4.buffer_store(
                out.to(output.dtype.element_ty),
                output + value_base,
                (token0 + out_rows[:, None]) * (H * V) + value0 + out_cols[None, :],
                mask=out_rows[:, None] < length - token0,
            )
        kg_tile = kg_ring.index(slot).load(b_op)
        chunk_decay = (
            d_ring.index(slot).slice(0, K).load(gl.SliceLayout(0, state_layout))
        )
        state = cdna4.mfma(v_a, kg_tile, state * chunk_decay[None, :])
        if CHECKPOINTS:
            chunk_end = token0 + BT
            if (chunk_end % checkpoint_every == 0) & (chunk_end <= length):
                # The row index grows with the forward's checkpoint count.
                row = checkpoint_first + chunk_end // checkpoint_every - 1
                offsets, mask, _, _ = _state_rows(value0, K, V, BV, NW)
                cdna4.buffer_store(
                    state.to(checkpoints.dtype.element_ty),
                    checkpoints + (row.to(gl.int64) * H + head) * (V * K),
                    offsets,
                    mask=mask,
                )
    return state


@gluon.jit
def _state_rows(
    value0,
    K: gl.constexpr,
    V: gl.constexpr,
    BV: gl.constexpr,
    NW: gl.constexpr,
):
    """Offsets of rows [value0, value0 + BV) of a [V, K] state and their in-range mask."""
    state_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[NW, 1],
    )
    rows = value0 + gl.arange(0, BV, layout=gl.SliceLayout(1, state_layout))
    keys = gl.arange(0, K, layout=gl.SliceLayout(0, state_layout))
    offsets = rows[:, None] * K + keys[None, :]
    return offsets, (rows[:, None] < V) & (keys[None, :] < K), rows, keys


@gluon.jit
def _walk_group_chunks(num_chunks, num_groups, group):
    """Chunks [lo, hi) of one time group: near-equal runs, the first ones a chunk longer."""
    base = num_chunks // num_groups
    extra = num_chunks % num_groups
    lo = group * base + gl.minimum(group, extra)
    hi = lo + base + (group < extra).to(gl.int32)
    return lo, hi


@gluon.jit
def _last_group(num_chunks, num_groups):
    """The last time group of a sequence that holds a chunk (0 when none does).

    A sequence of fewer chunks than groups leaves the later groups empty; it
    chains, walks and writes its final state from this group, so the empty
    groups' programs exit at once (a capacity launch's short and padding
    slots).
    """
    return gl.maximum(gl.minimum(num_groups, num_chunks), 1) - 1


@cached_launch
@gluon.jit(
    launch_metadata=_prefill_launch_metadata,
    do_not_specialize=("num_groups", "checkpoint_every"),
)
def gluon_kda_paged_prefill_state_walk_gfx950(
    w,
    u,
    kg,
    qg,
    aqk,
    decay,
    initial_state,
    output,
    final_state,
    group_entry,
    cu_seqlens,
    num_groups,
    checkpoints,
    checkpoint_starts,
    checkpoint_every,
    H: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BT: gl.constexpr,
    BV: gl.constexpr,
    NW: gl.constexpr,
    FROM_GROUP_ENTRY: gl.constexpr,
    CHECKPOINTS: gl.constexpr,
):
    """Walk one (row block, sequence, head, time group) and write its output.

    Unsplit, the single group walks from the initial state. Split, each group
    starts from its ``group_entry`` state, which the summary and chain kernels
    produce. The sequence's last group holding a chunk (``_last_group``)
    writes the final state; later groups exit. With ``CHECKPOINTS``,
    each group stores the states its chunks end at (see ``_walk_chunks``);
    sequence ``i``'s first row is ``checkpoint_starts[i]``.
    """
    # Groups vary before planes, so a sequence's programs dispatch together
    # and a capacity launch's trailing padding slots dispatch last.
    value0 = gl.program_id(0) * BV
    group = gl.program_id(1)
    sequence_head = gl.program_id(2)
    sequence = sequence_head // H
    head = sequence_head % H
    begin = gl.load(cu_seqlens + sequence).to(gl.int32)
    length = gl.load(cu_seqlens + sequence + 1).to(gl.int32) - begin
    last_group = _last_group(gl.cdiv(length, BT), num_groups)
    if group > last_group:
        return
    chunk_lo, chunk_hi = _walk_group_chunks(gl.cdiv(length, BT), num_groups, group)
    offsets, mask, _, _ = _state_rows(value0, K, V, BV, NW)
    plane = sequence_head.to(gl.int64) * (V * K)
    if FROM_GROUP_ENTRY:
        start = (
            group_entry + (group * gl.num_programs(2)).to(gl.int64) * (V * K) + plane
        )
    else:
        start = initial_state + plane
    state = cdna4.buffer_load(start, offsets, mask=mask, other=0.0)
    if CHECKPOINTS:
        checkpoint_first = gl.load(checkpoint_starts + sequence).to(gl.int32)
    else:
        checkpoint_first = 0
    state = _walk_chunks(
        state,
        w,
        u,
        kg,
        qg,
        aqk,
        decay,
        output,
        begin,
        length,
        sequence,
        head,
        chunk_lo,
        chunk_hi,
        value0,
        checkpoints,
        checkpoint_first,
        checkpoint_every,
        H,
        K,
        V,
        BT,
        BV,
        NW,
        True,
        CHECKPOINTS,
    )
    if group == last_group:
        cdna4.buffer_store(state, final_state + plane, offsets, mask=mask)


@cached_launch
@gluon.jit(launch_metadata=_prefill_launch_metadata, do_not_specialize=("num_groups",))
def gluon_kda_paged_prefill_group_summary_gfx950(
    w,
    u,
    kg,
    decay,
    initial_state,
    group_entry,
    group_b,
    group_m,
    cu_seqlens,
    num_groups,
    H: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BT: gl.constexpr,
    BV: gl.constexpr,
    NW: gl.constexpr,
):
    """Summarize one time group of a split walk as ``S_out = S_in M + B``.

    A chunk maps the state affinely, ``S' = S (D - W^T Kg) + U^T Kg``, so a
    run of chunks composes to ``S_in M + B``. Rows [0, V) start at zero and
    give B; transfer rows [V, V + K) start as the identity, read no U, and
    give M. Group 0 knows its entry, the initial state: it copies it to
    ``group_entry[0]`` and walks it, value rows only, into ``group_entry[1]``.
    The last group needs no summary and is not launched; neither do the
    groups from a sequence's last holding a chunk on, which exit.
    """
    value0 = gl.program_id(0) * BV
    group = gl.program_id(1)
    sequence_head = gl.program_id(2)
    if group == 0 and value0 >= V:
        return
    sequence = sequence_head // H
    head = sequence_head % H
    begin = gl.load(cu_seqlens + sequence).to(gl.int32)
    length = gl.load(cu_seqlens + sequence + 1).to(gl.int32) - begin
    chunk_lo, chunk_hi = _walk_group_chunks(gl.cdiv(length, BT), num_groups, group)
    offsets, mask, rows, keys = _state_rows(value0, K, V, BV, NW)
    planes = gl.num_programs(2)
    plane = sequence_head.to(gl.int64) * (V * K)
    group_plane = (group * planes).to(gl.int64) * (V * K) + plane
    if group == 0:
        state = cdna4.buffer_load(initial_state + plane, offsets, mask=mask, other=0.0)
        cdna4.buffer_store(state, group_entry + group_plane, offsets, mask=mask)
    else:
        state = gl.where(rows[:, None] - V == keys[None, :], 1.0, 0.0)
    # Only groups before the sequence's last holding a chunk feed the chain.
    if group >= _last_group(gl.cdiv(length, BT), num_groups):
        return
    state = _walk_chunks(
        state,
        w,
        u,
        kg,
        w,
        w,
        decay,
        w,
        begin,
        length,
        sequence,
        head,
        chunk_lo,
        chunk_hi,
        value0,
        w,
        0,
        1,
        H,
        K,
        V,
        BT,
        BV,
        NW,
        False,
        False,
    )
    if group == 0:
        dest = group_entry + planes.to(gl.int64) * (V * K) + group_plane
    else:
        dest = group_b + group_plane
    cdna4.buffer_store(state, dest, offsets, mask=mask)
    if group != 0:
        cdna4.buffer_store(
            state.to(group_m.dtype.element_ty),
            group_m + (group * planes + sequence_head).to(gl.int64) * (K * K),
            offsets - V * K,
            mask=(rows[:, None] >= V) & (keys[None, :] < K),
        )


@cached_launch
@gluon.jit(launch_metadata=_prefill_launch_metadata, do_not_specialize=("num_groups",))
def gluon_kda_paged_prefill_chain_groups_gfx950(
    group_entry,
    group_b,
    group_m,
    cu_seqlens,
    num_groups,
    H: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BT: gl.constexpr,
    BV: gl.constexpr,
):
    """Chain group summaries into entry states: ``entry[g + 1] = entry[g] M_g + B_g``.

    A step's MFMAs are far shorter than a load, so M and B arrive two groups
    ahead through a three-slot LDS ring (M's B-operand reads run down
    columns, which global loads would split into 2-byte accesses).
    Prefetches past the last summary reread the last slot. A sequence chains
    up to its last group holding a chunk (``_last_group``).
    """
    NW: gl.constexpr = 4
    layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, NW],
    )
    a_op: gl.constexpr = gl.DotOperandLayout(0, layout, k_width=8)
    b_op: gl.constexpr = gl.DotOperandLayout(1, layout, k_width=8)
    m_copy: gl.constexpr = _walk_copy_layout(K, K, NW)
    # One wave's copy fills two contiguous 128-float rows of B.
    b_copy: gl.constexpr = gl.BlockedLayout([1, 4], [2, 32], [NW, 1], [1, 0])
    m_ring = gl.allocate_shared_memory(
        gl.bfloat16, [3, K, K], _walk_ring_layout(K, K, 16)
    )
    b_ring = gl.allocate_shared_memory(
        gl.float32,
        [3, BV, K],
        gl.PaddedSharedLayout.with_identity_for([[256, 4]], [BV, K], [1, 0]),
    )
    value0 = gl.program_id(0) * BV
    sequence_head = gl.program_id(1)
    planes = gl.num_programs(1)
    sequence = sequence_head // H
    begin = gl.load(cu_seqlens + sequence).to(gl.int32)
    length = gl.load(cu_seqlens + sequence + 1).to(gl.int32) - begin
    last = _last_group(gl.cdiv(length, BT), num_groups)
    # Entries 0 and 1 come from the summary.
    if last < 2:
        return
    rows = value0 + gl.arange(0, BV, layout=gl.SliceLayout(1, layout))
    keys = gl.arange(0, K, layout=gl.SliceLayout(0, layout))
    state_offsets = rows[:, None] * K + keys[None, :]
    m_rows = gl.arange(0, K, layout=gl.SliceLayout(1, m_copy))
    m_cols = gl.arange(0, K, layout=gl.SliceLayout(0, m_copy))
    m_offsets = m_rows[:, None] * K + m_cols[None, :]
    b_rows = value0 + gl.arange(0, BV, layout=gl.SliceLayout(1, b_copy))
    b_cols = gl.arange(0, K, layout=gl.SliceLayout(0, b_copy))
    b_offsets = b_rows[:, None] * K + b_cols[None, :]
    state = cdna4.buffer_load(
        group_entry + (planes + sequence_head).to(gl.int64) * (V * K), state_offsets
    )
    for first in gl.static_range(2):
        _chain_issue(
            group_m,
            group_b,
            m_ring,
            b_ring,
            first,
            gl.minimum(last, 1 + first) * planes + sequence_head,
            m_offsets,
            b_offsets,
            K,
            V,
        )
    for group in range(1, last):
        slot = (group - 1) % 3
        cdna4.async_copy.wait_group(1)
        _chain_issue(
            group_m,
            group_b,
            m_ring,
            b_ring,
            (group + 1) % 3,
            gl.minimum(last, group + 2) * planes + sequence_head,
            m_offsets,
            b_offsets,
            K,
            V,
        )
        state = cdna4.mfma(
            gl.convert_layout(state.to(gl.bfloat16), a_op),
            m_ring.index(slot).load(b_op),
            b_ring.index(slot).load(layout),
        )
        cdna4.buffer_store(
            state,
            group_entry + ((group + 1) * planes + sequence_head).to(gl.int64) * (V * K),
            state_offsets,
        )


@gluon.jit
def _chain_issue(
    group_m,
    group_b,
    m_ring,
    b_ring,
    slot,
    plane,
    m_offsets,
    b_offsets,
    K: gl.constexpr,
    V: gl.constexpr,
):
    """Copy one group's M and B into a chain ring slot, as one commit group."""
    plane = plane.to(gl.int64)
    cdna4.async_copy.buffer_load_to_shared(
        m_ring.index(slot), group_m + plane * (K * K), m_offsets
    )
    cdna4.async_copy.buffer_load_to_shared(
        b_ring.index(slot), group_b + plane * (V * K), b_offsets
    )
    cdna4.async_copy.commit_group()


def _validate_conv(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, conv: PrefillConv, rows: int
) -> None:
    heads, key_dim = q.shape[2:]
    channels = 3 * heads * key_dim
    width = conv.weight.shape[-1]
    step = heads * key_dim * q.element_size()
    if (
        q.dtype not in (torch.float16, torch.bfloat16)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or k.shape != q.shape
        or v.shape != q.shape
        or k.stride() != q.stride()
        or v.stride() != q.stride()
        or q.stride()[2:] != (key_dim, 1)
        or k.data_ptr() != q.data_ptr() + step
        or v.data_ptr() != q.data_ptr() + 2 * step
    ):
        raise ValueError(
            "conv inputs must be q, k and v views of one packed [T, 3*H*K] "
            "FP16 or BF16 row buffer"
        )
    if (
        conv.weight.shape != (channels, width)
        or not 2 <= width <= _PREPARE_WARPS + 1
        or conv.states.ndim != 3
        or conv.states.shape[1] != channels
        or conv.states.shape[2] < width - 1
        or conv.weight.dtype != q.dtype
        or conv.states.dtype != q.dtype
        or conv.blocks.shape != (rows,)
        or conv.has_history.shape != (rows,)
        or conv.blocks.dtype not in (torch.int32, torch.int64)
        or conv.has_history.dtype != torch.bool
    ):
        raise ValueError(
            "conv needs [3*H*K, width] taps and channel-major windows in the "
            "inputs' dtype, and one block and history flag per sequence"
        )


def launch_gluon_kda_paged_prefill_gfx950(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_raw: torch.Tensor | None,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    lower_bound: float | None,
    cu_seqlens_cpu: torch.Tensor | None,
    capacity: PrefillCapacity | None,
    checkpoints: PrefillCheckpoints | None,
    warm_variants: bool = False,
    conv: PrefillConv | None = None,
    gate_projection: PrefillGateProjection | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run chunk-parallel KDA prefill on packed GFX950 inputs.

    Args:
        q: Packed queries with shape ``[1,T,H,K]``.
        k: Packed keys with shape ``[1,T,H,K]``.
        v: Packed values with shape ``[1,T,H,V]``.
        g_raw: Raw per-key-channel gates with shape ``[1,T,H,K]``, or None
            with ``gate_projection``.
        beta_logits: Raw delta coefficients with shape ``[1,T,H]``; rows may
            be strided.
        A_log: Per-head log decay with shape ``[H]``.
        dt_bias: Per-head, per-key-channel gate bias with shape ``[H,K]``.
        initial_state: Initial V-major state ``[N,H,V,K]`` (value-major,
            matching the gfx950 decode recurrent-state pool layout).
        cu_seqlens: Packed-sequence prefix sums with shape ``[N+1]``.
        lower_bound: Optional lower bound used by the safe decay gate.
        cu_seqlens_cpu: Host copy of ``cu_seqlens``, which sizes an exact
            launch; None with ``capacity``. Every kernel reads the live
            bounds from ``cu_seqlens`` on device.
        capacity: Planning bounds for a launch that holds for any live
            lengths within them (a captured graph's), or None to size the
            launch from ``cu_seqlens_cpu``.
        checkpoints: States to store from inside the walk, or None.
        warm_variants: Also compile the state-walk configurations other
            batches pick, for startup warmup.
        conv: The causal conv to apply first. ``q``, ``k`` and ``v`` are then
            its inputs: views of one row-major ``[T, >= 3*H*K]`` buffer at
            channels ``0``, ``H*K`` and ``2*H*K``. The windows are updated as
            the rows convolution updates them; its outputs are the same up to
            rounding, since the taps here accumulate unrounded in FP32.
        gate_projection: The low-rank projection whose output is the raw
            gate, which the prepare kernel then forms itself; exactly one of
            ``g_raw`` and ``gate_projection`` is given.

    Returns:
        The packed output ``[1,T,H,V]`` and final state ``[N,H,V,K]``.
    """
    if (g_raw is None) == (gate_projection is None):
        raise ValueError("pass exactly one of g_raw and gate_projection")
    gate_inputs = (g_raw,) if gate_projection is None else tuple(gate_projection)
    tensors = (q, k, v, *gate_inputs, beta_logits, A_log, dt_bias, initial_state)
    if not all(tensor.is_cuda for tensor in tensors):
        raise ValueError("gfx950 Gluon KDA prefill requires GPU tensors")
    if q.ndim != 4 or q.shape[0] != 1:
        raise ValueError("gfx950 Gluon KDA prefill requires packed [1,T,H,K] inputs")
    if q.shape != k.shape or (g_raw is not None and q.shape != g_raw.shape):
        raise ValueError("q, k, and raw_g must have identical shapes")
    if v.ndim != 4 or v.shape[:3] != q.shape[:3]:
        raise ValueError("v must match q through the head dimension")
    if beta_logits.shape != q.shape[:-1]:
        raise ValueError("beta_logits must have shape [1,T,H]")
    if initial_state.ndim != 4:
        raise ValueError("initial_state must use the V-major [N,H,V,K] layout")

    heads, key_dim = q.shape[2:]
    if conv is None:
        q = q[0].contiguous()
        k = k[0].contiguous()
        v = v[0].contiguous()
        conv_args = (q, q, cu_seqlens, cu_seqlens, heads * key_dim, 0, 0, 0, 0, 0)
    else:
        _validate_conv(q, k, v, conv, initial_state.shape[0])
        q, k, v = q[0], k[0], v[0]
        conv_args = (
            conv.weight,
            conv.states,
            conv.blocks,
            conv.has_history,
            q.stride(0),
            *conv.weight.stride(),
            *conv.states.stride(),
        )
    if gate_projection is None:
        g_raw = g_raw[0].contiguous()
        gate_args = (g_raw, g_raw, 0)
        gate_rank = 1
        f_a_aligned = False
    else:
        f_a, f_b = gate_projection
        gate_rank = f_a.shape[-1]
        if (
            f_a.ndim != 2
            or f_a.shape[0] != q.shape[0]
            or f_a.stride(1) != 1
            or f_b.shape != (heads * key_dim, gate_rank)
            or not f_b.is_contiguous()
            or f_a.dtype != q.dtype
            or f_b.dtype != q.dtype
            or gate_rank not in (64, 128)
        ):
            raise ValueError(
                "gate projection needs [T, R] f_a rows with unit column stride "
                "and a contiguous [H*K, R] f_b in the inputs' dtype, R 64 or 128"
            )
        # A chunk's f_a rows are buffer loads at 32-bit byte offsets from its
        # first row; compact rows spaced too far apart for them.
        last_offset = (_CHUNK_SIZE - 1) * f_a.stride(0) + gate_rank
        if last_offset * f_a.element_size() >= 2**31:
            f_a = f_a.contiguous()
        g_raw = f_a
        gate_args = (f_a, f_b, f_a.stride(0))
        # Rows the compiler can prove 16-byte aligned (a stride specialized as
        # a multiple of 16 elements) copy straight into LDS.
        f_a_aligned = f_a.stride(0) % 16 == 0 and f_a.data_ptr() % 16 == 0
    beta_logits = beta_logits[0]
    if beta_logits.stride(-1) != 1:
        beta_logits = beta_logits.contiguous()
    value_dim = v.shape[-1]
    if initial_state.shape[1:] != (heads, value_dim, key_dim):
        raise ValueError("initial_state must have shape [N,H,V,K]")
    if key_dim != 128 or value_dim != 128:
        raise ValueError("gfx950 Gluon KDA prefill currently specializes K=V=128")
    cu_seqlens = cu_seqlens.to(device=q.device).contiguous()
    num_sequences = cu_seqlens.numel() - 1
    if num_sequences != initial_state.shape[0]:
        raise ValueError("cu_seqlens and initial_state must describe the same batch")
    chunk_size = _CHUNK_SIZE
    total_tokens = q.shape[0]
    if capacity is None:
        if cu_seqlens_cpu is None or cu_seqlens_cpu.shape != cu_seqlens.shape:
            raise ValueError(
                "an exact launch needs cu_seqlens_cpu mirroring cu_seqlens"
            )
        num_chunks = _exact_chunks(cu_seqlens_cpu, chunk_size)
        plan_sequences, plan_chunks = num_sequences, num_chunks
    else:
        if (
            capacity.token_capacity != total_tokens
            or capacity.num_sequences != num_sequences
        ):
            raise ValueError("capacity must match the packed rows and sequence slots")
        # sum(ceil(len_i / BT)) <= ceil(sum(len_i) / BT) + N - 1.
        num_chunks = -(-total_tokens // chunk_size) + num_sequences - 1
        # Plan the walk for one sequence holding every token: the bounds are
        # read on device, so shorter slots only leave their programs idle.
        plan_sequences, plan_chunks = 1, -(-total_tokens // chunk_size)
    if checkpoints is not None:
        _validate_checkpoints(checkpoints, initial_state, chunk_size)

    qg = torch.empty(q.shape, device=q.device, dtype=torch.bfloat16)
    w = torch.empty(k.shape, device=q.device, dtype=torch.bfloat16)
    kg = torch.empty(k.shape, device=q.device, dtype=torch.bfloat16)
    u = torch.empty(v.shape, device=q.device, dtype=torch.bfloat16)
    aqk = torch.empty(
        total_tokens, heads, chunk_size, device=q.device, dtype=torch.bfloat16
    )
    # Each chunk's exp(bg_last), one row per chunk at the rows _decay_row assigns.
    decay = torch.empty(
        total_tokens // chunk_size + 2 * num_sequences,
        heads,
        key_dim,
        device=q.device,
        dtype=torch.float32,
    )
    gluon_kda_paged_prefill_prepare_gfx950[(num_chunks, heads)](
        q,
        k,
        v,
        g_raw,
        beta_logits,
        A_log.contiguous(),
        dt_bias.view(heads, key_dim).contiguous(),
        qg,
        w,
        u,
        kg,
        aqk,
        decay,
        cu_seqlens,
        num_sequences,
        beta_logits.stride(0),
        *conv_args,
        *gate_args,
        key_dim**-0.5,
        H=heads,
        D=key_dim,
        BT=chunk_size,
        BC=_SUBCHUNK_SIZE,
        NW=_PREPARE_WARPS,
        HAS_LOWER_BOUND=lower_bound is not None,
        LOWER_BOUND=0.0 if lower_bound is None else lower_bound,
        CONV=conv is not None,
        CONV_WIDTH=1 if conv is None else conv.weight.shape[1],
        PROJECT_GATE=gate_projection is not None,
        R=gate_rank,
        F_A_ALIGNED=f_a_aligned,
        num_warps=_PREPARE_WARPS,
        # Two programs share a CU: one hides the other's dependency stalls.
        waves_per_eu=2,
        # Hoisting the conv's loads, max-ilp would need over 256 VGPRs.
        # Without the conv, max-ilp also exceeds them, halving occupancy;
        # iterative-ilp stays within them.
        llvm_fn_attrs=(
            "" if conv is not None else "amdgpu-sched-strategy=iterative-ilp"
        ),
    )
    output = torch.empty(v.shape, device=v.device, dtype=v.dtype)
    final_state = torch.empty_like(initial_state)
    _launch_state_walk(
        w=w,
        u=u,
        kg=kg,
        qg=qg,
        aqk=aqk,
        decay=decay,
        initial_state=initial_state.contiguous(),
        output=output,
        final_state=final_state,
        cu_seqlens=cu_seqlens,
        num_sequences=num_sequences,
        heads=heads,
        plan_sequences=plan_sequences,
        plan_chunks=plan_chunks,
        key_dim=key_dim,
        value_dim=value_dim,
        chunk_size=chunk_size,
        checkpoints=checkpoints,
        warm_variants=warm_variants,
    )
    return output.unsqueeze(0), final_state


@functools.cache
def _num_cus(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _exact_chunks(cu_seqlens_cpu: torch.Tensor, chunk_size: int) -> int:
    """Total ``ceil(length / chunk_size)`` over the host bounds' sequences."""
    if cu_seqlens_cpu.device.type != "cpu" or cu_seqlens_cpu.dim() != 1:
        raise ValueError("cu_seqlens_cpu must be a 1-D host tensor")
    bounds = cu_seqlens_cpu.tolist()
    return sum(
        -(-(end - begin) // chunk_size) for begin, end in zip(bounds, bounds[1:])
    )


def _validate_checkpoints(
    checkpoints: PrefillCheckpoints, initial_state: torch.Tensor, chunk_size: int
) -> None:
    states = checkpoints.states
    if checkpoints.every <= 0 or checkpoints.every % chunk_size:
        raise ValueError(
            f"checkpoints are stored at multiples of the {chunk_size}-token chunk"
        )
    if (
        states.ndim != 4
        or states.shape[1:] != initial_state.shape[1:]
        or states.dtype not in (torch.float32, torch.bfloat16)
        or not states.is_contiguous()
        or states.device != initial_state.device
    ):
        raise ValueError("checkpoint states must be contiguous [rows, H, V, K]")
    starts = checkpoints.starts
    if (
        starts.shape != (initial_state.shape[0] + 1,)
        or starts.dtype != torch.int32
        or starts.device != initial_state.device
    ):
        raise ValueError(
            "checkpoint starts must be int32 [N + 1] on the state's device"
        )


def _scan_groups(
    num_sequences: int, heads: int, num_chunks: int, block_value: int, value_dim: int
) -> int:
    """Time groups per sequence, so few long sequences still fill the GPU."""
    chunks_per_sequence = num_chunks // max(num_sequences, 1)
    planes = num_sequences * heads * (value_dim // block_value)
    cus = _num_cus(torch.cuda.current_device())
    groups = min(cus // planes, chunks_per_sequence // 4, 32)
    # Short sequences whose unsplit walk already fills the GPU skip the split.
    # A walk step waits on its chunk's loads (~2.7 us), so from 16 chunks four
    # groups' summary, chain and walk beat one long walk.
    unsplit_fills = num_sequences * heads * (value_dim // 32) >= 3 * cus // 4
    if (
        chunks_per_sequence < 16
        or groups < 4
        or (unsplit_fills and chunks_per_sequence < 48)
    ):
        return 1
    return groups


def _walk_warps(block: int, value_dim: int, split: bool) -> int:
    """Warps of a walk over ``block`` value rows: one per 16 rows unsplit."""
    if split:
        return 8 if block == value_dim else 4
    return max(block // 16, 2)


def _launch_state_walk(
    *,
    w: torch.Tensor,
    u: torch.Tensor,
    kg: torch.Tensor,
    qg: torch.Tensor,
    aqk: torch.Tensor,
    decay: torch.Tensor,
    initial_state: torch.Tensor,
    output: torch.Tensor,
    final_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_sequences: int,
    heads: int,
    plan_sequences: int,
    plan_chunks: int,
    key_dim: int,
    value_dim: int,
    chunk_size: int,
    checkpoints: PrefillCheckpoints | None,
    warm_variants: bool = False,
) -> None:
    """Walk the chunk recurrence into ``output`` and ``final_state``.

    When too few sequences would idle the GPU, each sequence is split into
    time groups: every group is summarized at once, the summaries are chained
    into each group's entry state, and every group is then walked at once.
    The row blocks, warps and split depend on the batch, so ``warm_variants``
    first compiles every configuration another batch may pick. They are
    planned for ``plan_sequences`` sequences of ``plan_chunks`` chunks in
    all; the launch covers all ``num_sequences`` and reads their lengths on
    device.
    """
    planes = num_sequences * heads
    plan_planes = plan_sequences * heads
    cus = _num_cus(torch.cuda.current_device())
    chunks_per_sequence = plan_chunks // max(plan_sequences, 1)
    # When the split runs out of chunks before CUs, its walk takes half-width
    # row blocks, which walk a chunk faster. So does a split whose full-width
    # chain would be long: half as many groups save more chain steps than
    # their longer walks cost, up to about 13 chunks a group.
    chunk_limited = chunks_per_sequence // 4 < cus // plan_planes or (
        cus // plan_planes >= 16
        and chunks_per_sequence <= 13 * (cus // (2 * plan_planes))
    )
    split_block = value_dim // 2 if chunk_limited else value_dim
    groups = _scan_groups(plan_sequences, heads, plan_chunks, split_block, value_dim)
    common = dict(
        H=heads, K=key_dim, V=value_dim, BT=chunk_size, num_stages=1, waves_per_eu=1
    )
    walk_args = (w, u, kg, qg, aqk, decay, initial_state, output, final_state)
    if checkpoints is None:
        checkpoint_args = (output, cu_seqlens, 1)
    else:
        checkpoint_args = (checkpoints.states, checkpoints.starts, checkpoints.every)
    # A summary walks value rows and transfer rows; it halves its row block
    # while that still fits on the CUs.
    summary_blocks = (value_dim + key_dim, (value_dim + key_dim) // 2)
    unsplit_blocks = (32, 64, value_dim)

    if warm_variants:
        entry = torch.empty(1, dtype=torch.float32, device=initial_state.device)
        transfer = torch.empty(1, dtype=torch.bfloat16, device=initial_state.device)
        walks = [(block, False) for block in unsplit_blocks]
        walks += [(block, True) for block in (value_dim // 2, value_dim)]
        for (block, split), stores in itertools.product(walks, (False, True)):
            compile_ahead(
                gluon_kda_paged_prefill_state_walk_gfx950,
                *walk_args,
                entry if split else initial_state,
                cu_seqlens,
                2,
                entry if stores else output,
                cu_seqlens.to(torch.int32) if stores else cu_seqlens,
                2,
                BV=block,
                NW=_walk_warps(block, value_dim, split),
                FROM_GROUP_ENTRY=split,
                CHECKPOINTS=stores,
                num_warps=_walk_warps(block, value_dim, split),
                **common,
            )
        summary_args = (w, u, kg, decay, initial_state, entry, entry, transfer)
        for block in summary_blocks:
            compile_ahead(
                gluon_kda_paged_prefill_group_summary_gfx950,
                *summary_args,
                cu_seqlens,
                2,
                BV=block,
                NW=4,
                num_warps=4,
                **common,
            )
        compile_ahead(
            gluon_kda_paged_prefill_chain_groups_gfx950,
            entry,
            entry,
            transfer,
            cu_seqlens,
            2,
            H=heads,
            K=key_dim,
            V=value_dim,
            BT=chunk_size,
            BV=16,
            num_warps=4,
        )

    def walk(block: int, group_entry: torch.Tensor) -> None:
        warps = _walk_warps(block, value_dim, groups > 1)
        gluon_kda_paged_prefill_state_walk_gfx950[(value_dim // block, groups, planes)](
            *walk_args,
            group_entry,
            cu_seqlens,
            groups,
            *checkpoint_args,
            BV=block,
            NW=warps,
            FROM_GROUP_ENTRY=groups > 1,
            CHECKPOINTS=checkpoints is not None,
            num_warps=warps,
            **common,
        )

    if groups == 1:
        # The narrowest row block that still keeps every program on its own
        # CU, with a warp per 16 rows.
        block = next(
            width
            for width in unsplit_blocks
            if width == value_dim or plan_planes * (value_dim // width) <= cus
        )
        walk(block, initial_state)
        return
    group_entry = torch.empty(
        (groups, planes, value_dim, key_dim),
        dtype=torch.float32,
        device=initial_state.device,
    )
    group_b = torch.empty_like(group_entry)
    group_m = torch.empty(
        (groups, planes, key_dim, key_dim),
        dtype=torch.bfloat16,
        device=initial_state.device,
    )
    summary_block = summary_blocks[1 if 2 * plan_planes * (groups - 1) <= cus else 0]
    gluon_kda_paged_prefill_group_summary_gfx950[
        ((value_dim + key_dim) // summary_block, groups - 1, planes)
    ](
        w,
        u,
        kg,
        decay,
        initial_state,
        group_entry,
        group_b,
        group_m,
        cu_seqlens,
        groups,
        BV=summary_block,
        NW=4,
        num_warps=4,
        **common,
    )
    if groups > 2:
        gluon_kda_paged_prefill_chain_groups_gfx950[(value_dim // 16, planes)](
            group_entry,
            group_b,
            group_m,
            cu_seqlens,
            groups,
            H=heads,
            K=key_dim,
            V=value_dim,
            BT=chunk_size,
            BV=16,
            num_warps=4,
        )
    walk(split_block, group_entry)


__all__ = [
    "PrefillCapacity",
    "PrefillCheckpoints",
    "PrefillConv",
    "PrefillGateProjection",
    "launch_gluon_kda_paged_prefill_gfx950",
]
