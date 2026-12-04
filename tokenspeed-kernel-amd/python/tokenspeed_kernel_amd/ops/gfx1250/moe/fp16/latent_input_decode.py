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

"""Decode-batch latent-MoE input projections for gfx1250.

The weights dominate at these batch sizes, so both kernels here stream the
86 MB packed weight once and are bound by memory, and one launch covers the
whole projection including SiTU. What differs is how the weight is cut into
enough concurrent streams: up to 16 tokens every workgroup streams one
16-row weight slice, with the shared gate and up slices splitting K and
meeting through a per-block arrival counter; above that a workgroup owns
the whole reduction of a gate/up-paired 32-column tile.

One GEMM cannot serve the three consumers, which is why this is not a vendor
call: expert selection needs FP32 logits, the routed branch the activation
dtype, and the shared branch its gate and up halves combined.

Up to 16 tokens the launch can also route the tokens, as Kimi K3's separate
sigmoid-bias top-k launch would. The router slices then split K, so that
their pieces land while the routed slices still stream, and one router
workgroup per token polls for that token's pieces, sums its logits and
selects its top 16 experts. The same launch can also apply the shared
experts' down projection: the shared workgroups, idle once their split is
done, load the down weight while the SiTU activation lands and project it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from tokenspeed_kernel_amd._extern import (
    extern_compile_options,
    shared_load_i32_masked,
    shared_load_i64_masked,
    shared_store_i32_masked,
    shared_store_i64_masked,
    sleep_one,
    wait_stores,
    wave_ballot_i64,
    wave_mbcnt,
    wave_popcount_i64,
)
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx1250.moe.fp16._common import (
    _is_packed_projection_view,
)

_HIDDEN = 7168
_ROUTER_N = 896
_LATENT_N = 3584
_SHARED_N = 768
_TOTAL_N = _ROUTER_N + _LATENT_N + 2 * _SHARED_N
_TOP_K = 16

_counter_cache: dict[tuple[int, int, int], torch.Tensor] = {}
_partials_cache: dict[tuple[int, int, int, int], torch.Tensor] = {}
_pieces_cache: dict[tuple[int, int, int, int], torch.Tensor] = {}
_down_cache: dict[tuple[int, int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _decode_launch_metadata(grid, kernel, args):
    """Report packed projection work and traffic to Proton."""
    m = args["actual_m"]
    # Shared tiles write and read back one FP32 partial per split.
    partial_bytes = (
        2 * args["SHARED_SPLIT"] * m * _SHARED_N * args["partial_ptr"].element_size()
    )
    flops = 2 * m * _TOTAL_N * _HIDDEN
    traffic = (
        m * _HIDDEN * args["a_ptr"].element_size()
        + _TOTAL_N * _HIDDEN * args["b_ptr"].element_size()
        + 2 * partial_bytes
        + m * _ROUTER_N * args["router_ptr"].element_size()
        + m * _LATENT_N * args["routed_ptr"].element_size()
    )
    if args["DOWN"]:
        flops += 2 * m * _SHARED_N * _HIDDEN
        traffic += (
            _HIDDEN * _SHARED_N * args["down_w_ptr"].element_size()
            + m * _HIDDEN * args["down_out_ptr"].element_size()
        )
    else:
        traffic += m * _SHARED_N * args["shared_ptr"].element_size()
    return {"name": kernel.name, "flops16": flops, "bytes": traffic}


def _nosplit_launch_metadata(grid, kernel, args):
    """Report packed projection work and traffic to Proton."""
    m = args["actual_m"]
    return {
        "name": kernel.name,
        "flops16": 2 * m * _TOTAL_N * _HIDDEN,
        "bytes": m * _HIDDEN * args["a_ptr"].element_size()
        + _TOTAL_N * _HIDDEN * args["b_ptr"].element_size()
        + m * _ROUTER_N * args["router_ptr"].element_size()
        + m * _LATENT_N * args["routed_ptr"].element_size()
        + m * _SHARED_N * args["shared_ptr"].element_size(),
    }


@gluon.jit
def _situ(gate_raw, up, beta, linear_beta, HAS_LINEAR_BETA: gl.constexpr):
    """Combine FP32 gate and up projections into the SiTU activation."""
    # Round both projections through bf16 first so the result matches a
    # materialized gate/up projection.
    gate_raw = gate_raw.to(gl.bfloat16).to(gl.float32)
    up = up.to(gl.bfloat16).to(gl.float32)
    gate = beta * gl.extra.libdevice.tanh(gate_raw / beta)
    gate *= 1.0 / (1.0 + gl.exp(-gate_raw))
    if HAS_LINEAR_BETA:
        up = linear_beta * gl.extra.libdevice.tanh(up / linear_beta)
    return gate * up


@gluon.jit
def _ordered_key(value):
    """The FP32 bits as a uint32 that sorts like the float (-0.0 below +0.0)."""
    bits = value.to(gl.uint32, bitcast=True)
    sign = gl.full(bits.shape, 0x80000000, gl.uint32, bits.type.layout)
    full = gl.full(bits.shape, 0xFFFFFFFF, gl.uint32, bits.type.layout)
    return bits ^ gl.where((bits & sign) != 0, full, sign)


@gluon.jit
def _lds_address(descriptor):
    # asm: an empty template (no instruction), the type bridge of
    # gfx950/kimi_k3/moe_tail/_stages/lds.py. Gluon has no op that exposes a
    # shared-memory allocation's LDS address. Keep the allocation as an
    # operand at every use, which keeps it alive.
    return gl.inline_asm("", "=s,0", (descriptor,), gl.int32, is_pure=False)


@gluon.jit
def _await_words(ptr, offsets, live, COUNT: gl.constexpr, STRIDE: gl.constexpr):
    """Read ``COUNT`` tiles of words, ``STRIDE`` words apart, until none of
    their ``live`` words holds the all-ones not-landed marker.

    The reads work at device scope, so words another workgroup stored land
    here instead of being served stale from a non-coherent cache. A word
    lands whole and only once, so each poll keeps the words that have
    landed, but reloads whole tiles, whose loads stay vectorized. Words
    outside ``live`` read as zero.
    """
    words = ()
    for i in gl.static_range(COUNT):
        words += (
            gl.amd.cdna5.buffer_load(
                ptr=ptr + i * STRIDE,
                offsets=offsets,
                mask=live,
                other=0,
                cache=".cg",
            ),
        )
    while _marked(words, COUNT):
        sleep_one()
        polled = ()
        for i in gl.static_range(COUNT):
            word = gl.amd.cdna5.buffer_load(
                ptr=ptr + i * STRIDE,
                offsets=offsets,
                mask=live,
                other=0,
                cache=".cg",
            )
            polled += (gl.where(words[i] == -1, word, words[i]),)
        words = polled
    return words


@gluon.jit
def _marked(words, COUNT: gl.constexpr):
    """Whether any of the ``COUNT`` word tiles holds the marker.

    The marker is the largest unsigned word, so an unsigned maximum finds
    it; testing each word instead builds a tree of lane masks that runs out
    of SGPRs over several tiles.
    """
    top = words[0].to(gl.uint32, bitcast=True)
    for i in gl.static_range(1, COUNT):
        top = gl.maximum(top, words[i].to(gl.uint32, bitcast=True))
    return gl.max(gl.max(top, axis=0), axis=0).to(gl.int32, bitcast=True) == -1


@gluon.constexpr_function
def _route_layout():
    # [register, lane] over 1024 padded experts: lane l holds experts
    # l, l + 32, ..., so one register loads 32 consecutive experts.
    return gl.BlockedLayout([32, 1], [1, 32], [1, 1], [0, 1])


@gluon.jit
def _route_row(
    pieces_ptr,
    router_ptr,
    bias_ptr,
    ids_ptr,
    weights_ptr,
    row,
    ROUTED_SCALING_FACTOR: gl.constexpr,
    NORMALIZE: gl.constexpr,
    ROUTER_N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    ROUTER_SPLIT: gl.constexpr,
    TOP_K: gl.constexpr,
):
    """Wait for row ``row``'s logits, sum and store them, then write its
    top-``TOP_K`` expert ids and route weights.

    ``pieces_ptr`` holds the ``ROUTER_SPLIT`` reduction pieces'
    ``[BLOCK_M, ROUTER_N]`` partial logits as FP32 bits, each word
    0xFFFFFFFF until it lands. Reads at device scope poll the row until
    every word has landed, then put the markers back for the next launch;
    the pieces add in piece order. Routes are bit for bit the separate
    Kimi K3 sigmoid-bias top-k over the stored logits:
    each key packs the ordered FP32 ``sigmoid(logit) + bias`` above the
    inverted expert id, so the larger key has the larger score and, on ties,
    the lower id, and slots follow that kernel's descending order. The
    weights are the unbiased sigmoids.

    The ``TOP_K``-th largest lane maximum bounds the ``TOP_K``-th largest key
    from below, since ``TOP_K`` distinct keys reach it, so the keys whose
    score reaches it include the top ``TOP_K``. They are listed in LDS, and
    each one's slot is the number of listed keys above it. Only mass ties
    list more than 64 keys; ``TOP_K`` rounds of maxima select then.
    """
    PADDED: gl.constexpr = 1024
    CANDIDATES: gl.constexpr = 64
    layout: gl.constexpr = _route_layout()
    slot_layout: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    reg = gl.arange(0, 32, layout=gl.SliceLayout(1, layout))
    lane = gl.arange(0, 32, layout=gl.SliceLayout(0, layout))
    expert = reg[:, None] * 32 + lane[None, :]
    valid = expert < ROUTER_N
    bias = gl.load(bias_ptr + expert, mask=valid, other=0.0)
    row_pieces = pieces_ptr + row * ROUTER_N
    words = _await_words(row_pieces, expert, valid, ROUTER_SPLIT, BLOCK_M * ROUTER_N)
    marker = gl.full(expert.shape, -1, gl.int32, layout)
    logits = words[0].to(gl.float32, bitcast=True)
    for piece in gl.static_range(ROUTER_SPLIT):
        gl.amd.cdna5.buffer_store(
            marker,
            row_pieces + piece * (BLOCK_M * ROUTER_N),
            expert,
            mask=valid,
            cache=".cg",
        )
        if piece > 0:
            logits += words[piece].to(gl.float32, bitcast=True)
    gl.amd.cdna5.buffer_store(logits, router_ptr + row * ROUTER_N, expert, mask=valid)
    scores = 1 / (1 + gl.exp(-logits))
    choice = scores + bias
    # NaN keys would sort above every finite score.
    choice = gl.where(choice == choice, choice, -float("inf"))
    # Padding sorts below every expert, whose -inf orders as 0x007FFFFF.
    score_key = gl.where(valid, _ordered_key(choice), 0)
    keys = (score_key.to(gl.uint64) << 32) | (PADDED - expert).to(gl.uint64)

    # Every LDS access below is unconditional: a constant live folds the
    # masked helpers' branch away. Keys that miss the list and ranks past
    # TOP_K go to a spill slot per lane instead, and reads past the listed
    # keys are selected away.
    score_lds = gl.allocate_shared_memory(gl.int32, [PADDED], flat)
    lane_lds = gl.allocate_shared_memory(gl.int32, [32], flat)
    gl.static_assert(TOP_K <= 32, "picked slots and their spills share 64 slots")
    listed_lds = gl.allocate_shared_memory(gl.int64, [2 * CANDIDATES], flat)
    picked_lds = gl.allocate_shared_memory(gl.int64, [64], flat)
    every = gl.full(expert.shape, 1, gl.int32, layout)
    every_lane = gl.full(lane.shape, 1, gl.int32, lane.type.layout)
    shared_store_i32_masked(
        _lds_address(score_lds), expert, scores.to(gl.int32, bitcast=True), every
    )

    # The bound: the TOP_K-th largest lane maximum, lanes ranked with ties
    # going to the lower lane. One warp, so its LDS accesses stay in order.
    lane_max = gl.max(score_key, axis=0)
    shared_store_i32_masked(
        _lds_address(lane_lds), lane, lane_max.to(gl.int32, bitcast=True), every_lane
    )
    other = shared_load_i32_masked(
        _lds_address(lane_lds), reg[:, None] + lane[None, :] * 0, every
    ).to(gl.uint32, bitcast=True)
    mine = lane_max[None, :]
    above = (other > mine) | ((other == mine) & (reg[:, None] < lane[None, :]))
    lane_rank = gl.sum(above.to(gl.int32), axis=0)
    bound = gl.min(gl.where(lane_rank < TOP_K, lane_max, 0xFFFFFFFF), axis=0)

    # List the keys that reach the bound in (register, lane) order.
    hit = score_key >= bound
    hits = wave_ballot_i64(hit.to(gl.int32))
    count = wave_popcount_i64(hits)
    position = gl.cumsum(count, axis=0) - count + wave_mbcnt(hits)
    listed = gl.max(gl.sum(count, axis=0), axis=0)
    slot = gl.arange(0, TOP_K, layout=slot_layout)
    every_slot = gl.full(slot.shape, 1, gl.int32, slot_layout)
    if listed <= CANDIDATES:
        spill = CANDIDATES + lane[None, :] + reg[:, None] * 0
        shared_store_i64_masked(
            _lds_address(listed_lds),
            gl.where(hit & (position < CANDIDATES), position, spill),
            keys.to(gl.int64, bitcast=True),
            every,
        )
        # Lane l ranks listed keys l and l + 32 against every listed key.
        first = shared_load_i64_masked(_lds_address(listed_lds), lane, every_lane)
        first = gl.where(lane < listed, first.to(gl.uint64, bitcast=True), 0)
        second = shared_load_i64_masked(_lds_address(listed_lds), lane + 32, every_lane)
        second = gl.where(lane + 32 < listed, second.to(gl.uint64, bitcast=True), 0)
        first_rank = gl.zeros_like(lane)
        second_rank = gl.zeros_like(lane)
        for half in gl.static_range(CANDIDATES // 32):
            if half * 32 < listed:
                index = reg[:, None] + half * 32 + lane[None, :] * 0
                others = shared_load_i64_masked(_lds_address(listed_lds), index, every)
                others = gl.where(index < listed, others.to(gl.uint64, bitcast=True), 0)
                first_rank += gl.sum((others > first[None, :]).to(gl.int32), axis=0)
                second_rank += gl.sum((others > second[None, :]).to(gl.int32), axis=0)
        shared_store_i64_masked(
            _lds_address(picked_lds),
            gl.where((first_rank < TOP_K) & (lane < listed), first_rank, TOP_K + lane),
            first.to(gl.int64, bitcast=True),
            every_lane,
        )
        shared_store_i64_masked(
            _lds_address(picked_lds),
            gl.where(
                (second_rank < TOP_K) & (lane + 32 < listed), second_rank, TOP_K + lane
            ),
            second.to(gl.int64, bitcast=True),
            every_lane,
        )
        picked = shared_load_i64_masked(_lds_address(picked_lds), slot, every_slot)
        picked = picked.to(gl.uint64, bitcast=True)
    else:
        picked = gl.zeros([TOP_K], gl.uint64, layout=slot_layout)
        # A loop rather than unrolled rounds keeps this rare path's code small.
        for i in range(TOP_K):
            best = gl.max(gl.max(keys, axis=0), axis=0)
            picked = gl.where(slot == i, best, picked)
            keys = gl.where(keys == best, 0, keys)
    ids = PADDED - (picked & 0xFFFFFFFF).to(gl.int32)
    weights = shared_load_i32_masked(_lds_address(score_lds), ids, every_slot).to(
        gl.float32, bitcast=True
    )
    if NORMALIZE:
        denominator = gl.sum(weights, axis=0)
        denominator = gl.where(denominator != 0.0, denominator, 1.0)
        weights /= denominator
    weights *= ROUTED_SCALING_FACTOR
    gl.store(ids_ptr + row * TOP_K + slot, ids)
    gl.store(
        weights_ptr + row * TOP_K + slot,
        weights.to(weights_ptr.dtype.element_ty),
    )


@gluon.jit
def _store_direct(
    acc,
    router_ptr,
    routed_ptr,
    row,
    column,
    live,
    is_router,
    ROUTER_N: gl.constexpr,
    LATENT_N: gl.constexpr,
):
    """Store a router (FP32) or routed (activation dtype) tile."""
    if is_router:
        gl.amd.cdna5.buffer_store(
            acc,
            router_ptr,
            (row[:, None] * ROUTER_N + column[None, :]).to(gl.int32),
            mask=live,
        )
    else:
        gl.amd.cdna5.buffer_store(
            acc.to(routed_ptr.dtype.element_ty),
            routed_ptr,
            (row[:, None] * LATENT_N + column[None, :] - ROUTER_N).to(gl.int32),
            mask=live,
        )


@gluon.jit
def _buffer(a_smem, b_smem, index: gl.constexpr, NUM_BUFFERS: gl.constexpr):
    """TDM buffer ``index``, counting the B buffers before the A buffers."""
    if index < NUM_BUFFERS:
        return b_smem.index(index)
    else:
        return a_smem.index(index - NUM_BUFFERS)


@gluon.jit
def _load_shared_down(
    a_smem,
    b_smem,
    down_w_ptr,
    program,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    SHARED_N: gl.constexpr,
    DOWN_N: gl.constexpr,
    PROGRAMS: gl.constexpr,
):
    """Start loading the ``[DOWN_N, SHARED_N]`` shared down weight's row
    blocks ``program``, ``program + PROGRAMS``, ... into the idle TDM
    buffers: buffer ``i * K_TILES + k`` takes round ``i``'s K tile ``k``."""
    ROUNDS: gl.constexpr = (DOWN_N // BLOCK_N + PROGRAMS - 1) // PROGRAMS
    K_TILES: gl.constexpr = SHARED_N // BLOCK_K
    gl.static_assert(DOWN_N % BLOCK_N == 0, "down rows must tile exactly")
    gl.static_assert(SHARED_N % BLOCK_K == 0, "the activation must tile exactly")
    gl.static_assert(
        (ROUNDS + 1) * K_TILES <= 2 * NUM_BUFFERS,
        "the weight rows and the activation must fit the buffers",
    )
    down_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=down_w_ptr,
        shape=(DOWN_N, SHARED_N),
        strides=(SHARED_N, 1),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=b_smem.type.layout,
    )
    # Only the last round can run past the weight.
    for i in gl.static_range(ROUNDS):
        rows = (program + i * PROGRAMS) * BLOCK_N
        if rows < DOWN_N:
            for k in gl.static_range(K_TILES):
                gl.amd.cdna5.tdm.async_load(
                    down_desc,
                    [rows, k * BLOCK_K],
                    _buffer(a_smem, b_smem, i * K_TILES + k, NUM_BUFFERS),
                )


@gluon.jit
def _shared_down(
    a_smem,
    b_smem,
    act_ptr,
    down_out_ptr,
    stride_down_out,
    program,
    actual_m,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    SHARED_N: gl.constexpr,
    DOWN_N: gl.constexpr,
    PROGRAMS: gl.constexpr,
):
    """Write the row blocks of the shared down projection ``act @ down_w.T``
    whose weight :func:`_load_shared_down` started loading.

    ``act_ptr`` holds the launch's ``[BLOCK_M, SHARED_N]`` activation as
    BF16 bits, none 0xFFFF once landed, and polls as words of two; the
    landed K tiles wait in the buffers the weight left free, to load back
    as WMMA operands. Each output adds its products in K order.
    """
    ROUNDS: gl.constexpr = (DOWN_N // BLOCK_N + PROGRAMS - 1) // PROGRAMS
    K_TILES: gl.constexpr = SHARED_N // BLOCK_K
    WORDS: gl.constexpr = BLOCK_K // 2
    # Four words to a lane, so each poll load moves 16 bytes.
    word_layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [1, 1], [1, 0])
    # The buffers' padding, counted in words.
    word_smem: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[WORDS, 4]], [BLOCK_M, WORDS], [1, 0]
    )
    wmma_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=[],
        reg_bases=[],
        instr_shape=[16, 16, 32],
    )
    dot_layout_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=wmma_layout, k_width=8
    )
    dot_layout_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=wmma_layout, k_width=8
    )

    words_ptr = act_ptr.to(gl.pointer_type(gl.int32))
    token = gl.arange(0, BLOCK_M, gl.SliceLayout(1, word_layout))
    word = gl.arange(0, WORDS, gl.SliceLayout(0, word_layout))
    word_offsets = token[:, None] * (SHARED_N // 2) + word[None, :]
    word_live = (token[:, None] < actual_m) & (word[None, :] < WORDS)
    # Every workgroup rereading the activation slows the other workgroups'
    # loads, so polls start once the weight has landed, by when the
    # activation usually has too, and reread only the first row until it
    # lands: a finisher stores all its rows at once, so the other rows land
    # with it. Every K tile at once, so that a landed activation costs one
    # round trip.
    gl.amd.cdna5.tdm.async_wait(0)
    if actual_m > 1:
        _await_words(
            words_ptr,
            word_offsets,
            (token[:, None] < 1) & (word[None, :] < WORDS),
            K_TILES,
            WORDS,
        )
    tiles = _await_words(words_ptr, word_offsets, word_live, K_TILES, WORDS)
    for k in gl.static_range(K_TILES):
        _buffer(a_smem, b_smem, ROUNDS * K_TILES + k, NUM_BUFFERS).reinterpret(
            gl.int32, [BLOCK_M, WORDS], word_smem
        ).store(tiles[k])

    accs = ()
    for i in gl.static_range(ROUNDS):
        accs += (gl.zeros((BLOCK_M, BLOCK_N), gl.float32, wmma_layout),)
    for k in gl.static_range(K_TILES):
        act = _buffer(a_smem, b_smem, ROUNDS * K_TILES + k, NUM_BUFFERS).load(
            layout=dot_layout_a
        )
        summed = ()
        for i in gl.static_range(ROUNDS):
            w = (
                _buffer(a_smem, b_smem, i * K_TILES + k, NUM_BUFFERS)
                .permute([1, 0])
                .load(layout=dot_layout_b)
            )
            summed += (gl.amd.cdna5.wmma(act, w, accs[i]),)
        accs = summed

    row = gl.arange(0, BLOCK_M, gl.SliceLayout(1, wmma_layout))
    offs_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, wmma_layout))
    for i in gl.static_range(ROUNDS):
        rows = (program + i * PROGRAMS) * BLOCK_N
        gl.amd.cdna5.buffer_store(
            accs[i].to(down_out_ptr.dtype.element_ty),
            down_out_ptr,
            (row[:, None] * stride_down_out + rows + offs_n[None, :]).to(gl.int32),
            mask=(row[:, None] < actual_m) & (rows + offs_n[None, :] < DOWN_N),
        )


@gluon.jit(launch_metadata=_decode_launch_metadata)
def gluon_latent_input_decode_gfx1250(
    # Arguments past the first 30 words miss the preloaded SGPRs and are
    # loaded before first use, so those the K loop needs come first.
    a_ptr,
    b_ptr,
    partial_ptr,
    counter_ptr,
    router_ptr,
    routed_ptr,
    shared_ptr,
    beta,
    linear_beta,
    stride_am,
    stride_bn,
    actual_m,
    bias_ptr,
    ids_ptr,
    weights_ptr,
    pieces_ptr,
    down_w_ptr,
    act_ptr,
    down_out_ptr,
    stride_down_out,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    SHARED_SPLIT: gl.constexpr,
    ROUTER_N: gl.constexpr,
    LATENT_N: gl.constexpr,
    SHARED_N: gl.constexpr,
    HAS_LINEAR_BETA: gl.constexpr,
    K: gl.constexpr,
    ROUTE: gl.constexpr,
    ROUTED_SCALING_FACTOR: gl.constexpr,
    NORMALIZE: gl.constexpr,
    TOP_K: gl.constexpr,
    ROUTER_SPLIT: gl.constexpr,
    DOWN: gl.constexpr,
):
    """Project one ``BLOCK_N``-row weight slice on a single warp.

    Router and routed slices stream the whole reduction and store their
    columns. Shared gate and up slices instead split it ``SHARED_SPLIT``
    ways, so they finish early enough to hide the exchange: each stores an
    FP32 partial and bumps its column block's arrival counter, and the last
    arrival sums the partials in split order (deterministically), applies
    SiTU, and rearms the counter for the next launch or graph replay. The
    shared workgroups come first in launch order.

    With ``DOWN``, the activation feeds the shared experts' down projection
    ``[K, SHARED_N]`` at ``down_w_ptr`` instead of ``shared_ptr``, and every
    shared workgroup projects a share of its rows (:func:`_shared_down`), so
    the launch completes only when the shared workgroups fit at once. The
    activation then lands sooner without the counter's round trips: each
    column block's first gate split finishes it, polling the other splits'
    partials at ``partial_ptr``, whose words read 0xFFFFFFFF until they
    land, and putting the markers back once it has stored the activation
    to one half of ``act_ptr`` and put them back in the other half, which
    the previous launch used. Every shared workgroup also bumps its block's
    counter at ``counter_ptr`` once a launch and nothing resets it, so the
    count it reads back numbers the launch, and so picks the half.

    With ``ROUTE``, routing rides on the router slices, which then split
    their reduction ``ROUTER_SPLIT`` ways like the shared ones so that
    routes land while the routed slices still stream. Each piece stores its
    FP32 partial logits to ``pieces_ptr`` without a fence, and the last
    ``actual_m`` router workgroups each poll one token's logits there,
    then sum, store and route them (:func:`_route_row`). Only those wait,
    after storing their own pieces, so the launch completes whenever more
    than ``actual_m`` workgroups fit at once.
    """

    num_k_tiles: gl.constexpr = K // BLOCK_K
    shared_k_tiles: gl.constexpr = num_k_tiles // SHARED_SPLIT
    gl.static_assert(K % BLOCK_K == 0, "K must tile exactly")
    gl.static_assert(num_k_tiles % SHARED_SPLIT == 0, "K must split evenly")
    gl.static_assert(
        NUM_BUFFERS >= 2 and shared_k_tiles >= NUM_BUFFERS - 1,
        "each split must fill the TDM pipeline",
    )
    gl.static_assert(ROUTER_N % BLOCK_N == 0, "router region must tile exactly")
    gl.static_assert(LATENT_N % BLOCK_N == 0, "routed region must tile exactly")
    gl.static_assert(SHARED_N % BLOCK_N == 0, "shared region must tile exactly")

    shared_programs: gl.constexpr = (SHARED_N // BLOCK_N) * 2 * SHARED_SPLIT
    router_slices: gl.constexpr = ROUTER_N // BLOCK_N
    router_k_tiles: gl.constexpr = num_k_tiles // ROUTER_SPLIT
    pid = gl.program_id(0)
    is_shared = pid < shared_programs
    # Shared programs are ordered (column block, split, gate/up).
    is_up = pid % 2
    split = (pid // 2) % SHARED_SPLIT
    block = pid // (2 * SHARED_SPLIT)
    if DOWN:
        gl.static_assert(
            (2 * SHARED_SPLIT) & (2 * SHARED_SPLIT - 1) == 0,
            "the launch count must survive the counters wrapping",
        )
        gl.static_assert(BLOCK_M == BLOCK_N, "down tiles reuse both TDM buffers")
        # The count is read back only after the K loop. Each lane bumps its
        # own counter of the block's 32, all of which count alike, so that
        # the compiler's atomic optimizer, which waits for a uniform
        # address's count right away, leaves the atomic alone.
        lane_layout: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
        lane = gl.arange(0, 32, layout=lane_layout)
        counts = gl.atomic_add(
            counter_ptr + block * 32 + lane,
            1,
            mask=is_shared,
            sem="relaxed",
            scope="gpu",
        )
    if ROUTE:
        gl.static_assert(
            num_k_tiles % ROUTER_SPLIT == 0, "router slices must split evenly"
        )
        gl.static_assert(
            router_k_tiles >= NUM_BUFFERS - 1, "each piece must fill the pipeline"
        )
        router_programs: gl.constexpr = ROUTER_SPLIT * router_slices
        # Router programs are ordered (slice, piece), then the routed slices.
        local = pid - shared_programs
        in_router = local < router_programs
        router_slice = local // ROUTER_SPLIT
        router_piece = local % ROUTER_SPLIT
        b_row = gl.where(
            is_shared,
            ROUTER_N + LATENT_N + is_up * SHARED_N + block * BLOCK_N,
            gl.where(
                in_router,
                router_slice * BLOCK_N,
                (local - router_programs + router_slices) * BLOCK_N,
            ),
        )
        k_tiles = gl.where(
            is_shared, shared_k_tiles, gl.where(in_router, router_k_tiles, num_k_tiles)
        )
        k_first = gl.where(
            is_shared,
            split * shared_k_tiles,
            gl.where(in_router, router_piece * router_k_tiles, 0),
        )
    else:
        b_row = gl.where(
            is_shared,
            ROUTER_N + LATENT_N + is_up * SHARED_N + block * BLOCK_N,
            (pid - shared_programs) * BLOCK_N,
        )
        k_tiles = gl.where(is_shared, shared_k_tiles, num_k_tiles)
        k_first = gl.where(is_shared, split * shared_k_tiles, 0)

    wmma_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=[],
        reg_bases=[],
        instr_shape=[16, 16, 32],
    )
    dot_layout_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=wmma_layout, k_width=8
    )
    dot_layout_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=wmma_layout, k_width=8
    )
    shared_layout_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[256, 8]], [BLOCK_M, BLOCK_K], [1, 0]
    )
    shared_layout_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[256, 8]], [BLOCK_N, BLOCK_K], [1, 0]
    )
    a_smem = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [NUM_BUFFERS, BLOCK_M, BLOCK_K], shared_layout_a
    )
    b_smem = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [NUM_BUFFERS, BLOCK_N, BLOCK_K], shared_layout_b
    )
    a_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=a_ptr,
        shape=(actual_m, K),
        strides=(stride_am, 1),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=shared_layout_a,
    )
    b_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=b_ptr + b_row * stride_bn,
        shape=(BLOCK_N, K),
        strides=(stride_bn, 1),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=shared_layout_b,
    )

    for tile in gl.static_range(NUM_BUFFERS - 1):
        offset = (k_first + tile) * BLOCK_K
        gl.amd.cdna5.tdm.async_load(a_desc, [0, offset], a_smem.index(tile))
        gl.amd.cdna5.tdm.async_load(b_desc, [0, offset], b_smem.index(tile))
    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, wmma_layout)
    main_k_tiles = k_tiles - (NUM_BUFFERS - 1)
    for tile in range(0, main_k_tiles):
        gl.amd.cdna5.tdm.async_wait(2 * (NUM_BUFFERS - 2))
        slot = tile % NUM_BUFFERS
        a = a_smem.index(slot).load(layout=dot_layout_a)
        b = b_smem.index(slot).permute([1, 0]).load(layout=dot_layout_b)
        refill = tile + NUM_BUFFERS - 1
        offset = (k_first + refill) * BLOCK_K
        gl.amd.cdna5.tdm.async_load(
            a_desc, [0, offset], a_smem.index(refill % NUM_BUFFERS)
        )
        gl.amd.cdna5.tdm.async_load(
            b_desc, [0, offset], b_smem.index(refill % NUM_BUFFERS)
        )
        acc = gl.amd.cdna5.wmma(a, b, acc)
    # Lower the wait before each tail tile instead of draining everything.
    for tail in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.cdna5.tdm.async_wait(2 * (NUM_BUFFERS - 2 - tail))
        slot = (main_k_tiles + tail) % NUM_BUFFERS
        a = a_smem.index(slot).load(layout=dot_layout_a)
        b = b_smem.index(slot).permute([1, 0]).load(layout=dot_layout_b)
        acc = gl.amd.cdna5.wmma(a, b, acc)

    row = gl.arange(0, BLOCK_M, gl.SliceLayout(1, wmma_layout))
    offs_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, wmma_layout))
    live = row[:, None] < actual_m
    if is_shared:
        tile_elems: gl.constexpr = BLOCK_M * BLOCK_N
        offsets = (row[:, None] * BLOCK_N + offs_n[None, :]).to(gl.int32)
        block_ptr = partial_ptr + block * (2 * SHARED_SPLIT * tile_elems)
        column = block * BLOCK_N + offs_n
        act_offsets = (row[:, None] * SHARED_N + column[None, :]).to(gl.int32)
        if DOWN:
            # Partials are [block, gate/up, split, token, column].
            half: gl.constexpr = BLOCK_M * SHARED_N
            count = gl.sum(gl.where(lane == 0, counts, 0), axis=0)
            parity = (count.to(gl.uint32) // (2 * SHARED_SPLIT) % 2).to(gl.int32)
            if pid % (2 * SHARED_SPLIT) == 0:
                # Ahead of the wait, so the weight streams in meanwhile.
                _load_shared_down(
                    a_smem,
                    b_smem,
                    down_w_ptr,
                    pid,
                    BLOCK_N,
                    BLOCK_K,
                    NUM_BUFFERS,
                    SHARED_N,
                    K,
                    shared_programs,
                )
                # The other partials follow this gate split's own in the block.
                others: gl.constexpr = 2 * SHARED_SPLIT - 1
                partials = _await_words(
                    block_ptr + tile_elems, offsets, live, others, tile_elems
                )
                gate_raw = acc
                for s in gl.static_range(1, SHARED_SPLIT):
                    gate_raw += partials[s - 1].to(gl.float32, bitcast=True)
                up = partials[SHARED_SPLIT - 1].to(gl.float32, bitcast=True)
                for s in gl.static_range(1, SHARED_SPLIT):
                    up += partials[SHARED_SPLIT - 1 + s].to(gl.float32, bitcast=True)
                act = _situ(gate_raw, up, beta, linear_beta, HAS_LINEAR_BETA)
                # An activation whose bits match the marker lands as a
                # canonical NaN instead.
                act_bits = act.to(gl.bfloat16).to(gl.int16, bitcast=True)
                nan = gl.full(act_bits.shape, 0x7FC0, gl.int16, wmma_layout)
                gl.amd.cdna5.buffer_store(
                    gl.where(act_bits == -1, nan, act_bits),
                    act_ptr + parity * half,
                    act_offsets,
                    mask=live,
                    cache=".cg",
                )
                # Every row, whichever rows the previous launch had.
                gl.amd.cdna5.buffer_store(
                    gl.full(act_bits.shape, -1, gl.int16, wmma_layout),
                    act_ptr + (1 - parity) * half,
                    act_offsets,
                    cache=".cg",
                )
                # Only once the activation is on its way.
                marker = gl.full(offsets.shape, -1, gl.int32, wmma_layout)
                for i in gl.static_range(others):
                    gl.amd.cdna5.buffer_store(
                        marker,
                        block_ptr + (i + 1) * tile_elems,
                        offsets,
                        mask=live,
                        cache=".cg",
                    )
            else:
                # A partial whose bits match the marker lands as a canonical
                # NaN.
                bits = acc.to(gl.int32, bitcast=True)
                gl.amd.cdna5.buffer_store(
                    gl.where(bits == -1, 0x7FC00000, bits),
                    block_ptr + (is_up * SHARED_SPLIT + split) * tile_elems,
                    offsets,
                    mask=live,
                    cache=".cg",
                )
                # Behind the partial, which its finisher waits for.
                _load_shared_down(
                    a_smem,
                    b_smem,
                    down_w_ptr,
                    pid,
                    BLOCK_N,
                    BLOCK_K,
                    NUM_BUFFERS,
                    SHARED_N,
                    K,
                    shared_programs,
                )
            _shared_down(
                a_smem,
                b_smem,
                act_ptr + parity * half,
                down_out_ptr,
                stride_down_out,
                pid,
                actual_m,
                BLOCK_M,
                BLOCK_N,
                BLOCK_K,
                NUM_BUFFERS,
                SHARED_N,
                K,
                shared_programs,
            )
        else:
            # Partials hold every row of the tile; rows past actual_m are
            # zero. ".cg" stores and loads work at device scope, so partials
            # another workgroup published are not served stale from a
            # non-coherent cache.
            gl.amd.cdna5.buffer_store(
                acc,
                block_ptr + (is_up * SHARED_SPLIT + split) * tile_elems,
                offsets,
                cache=".cg",
            )
            # Publish the partial before announcing it. One warp issues both,
            # so draining its stores orders them before the relaxed counter
            # bump.
            wait_stores()
            old = gl.atomic_add(counter_ptr + block, 1, sem="relaxed", scope="gpu")
            if old == 2 * SHARED_SPLIT - 1:
                # Every other arrival has incremented, so rearm the counter.
                gl.store(counter_ptr + block, 0)
                gate_raw = gl.amd.cdna5.buffer_load(block_ptr, offsets, cache=".cg")
                up = gl.amd.cdna5.buffer_load(
                    block_ptr + SHARED_SPLIT * tile_elems, offsets, cache=".cg"
                )
                for s in gl.static_range(1, SHARED_SPLIT):
                    gate_raw += gl.amd.cdna5.buffer_load(
                        block_ptr + s * tile_elems, offsets, cache=".cg"
                    )
                    up += gl.amd.cdna5.buffer_load(
                        block_ptr + (SHARED_SPLIT + s) * tile_elems,
                        offsets,
                        cache=".cg",
                    )
                gl.amd.cdna5.buffer_store(
                    _situ(gate_raw, up, beta, linear_beta, HAS_LINEAR_BETA).to(
                        shared_ptr.dtype.element_ty
                    ),
                    shared_ptr,
                    act_offsets,
                    mask=live,
                )
    elif ROUTE:
        if in_router:
            # Pieces are [piece, token, expert]. A partial whose bits match
            # the not-landed marker lands as a canonical NaN instead.
            bits = acc.to(gl.int32, bitcast=True)
            gl.amd.cdna5.buffer_store(
                gl.where(bits == -1, 0x7FC00000, bits),
                pieces_ptr + router_piece * (BLOCK_M * ROUTER_N),
                (row[:, None] * ROUTER_N + b_row + offs_n[None, :]).to(gl.int32),
                mask=live,
                cache=".cg",
            )
            token = router_programs - 1 - local
            if token < actual_m:
                _route_row(
                    pieces_ptr,
                    router_ptr,
                    bias_ptr,
                    ids_ptr,
                    weights_ptr,
                    token,
                    ROUTED_SCALING_FACTOR,
                    NORMALIZE,
                    ROUTER_N,
                    BLOCK_M,
                    ROUTER_SPLIT,
                    TOP_K,
                )
        else:
            _store_direct(
                acc,
                router_ptr,
                routed_ptr,
                row,
                b_row + offs_n,
                live,
                False,
                ROUTER_N,
                LATENT_N,
            )
    else:
        _store_direct(
            acc,
            router_ptr,
            routed_ptr,
            row,
            b_row + offs_n,
            live,
            b_row < ROUTER_N,
            ROUTER_N,
            LATENT_N,
        )


@gluon.jit(launch_metadata=_nosplit_launch_metadata)
def gluon_latent_input_decode_nosplit_gfx1250(
    a_ptr,
    b_ptr,
    router_ptr,
    routed_ptr,
    shared_ptr,
    beta,
    linear_beta,
    stride_am,
    stride_bn,
    actual_m,
    BLOCK_M: gl.constexpr,
    HALF_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    WARP_BASES: gl.constexpr,
    ROUTER_N: gl.constexpr,
    LATENT_N: gl.constexpr,
    SHARED_N: gl.constexpr,
    HAS_LINEAR_BETA: gl.constexpr,
    K: gl.constexpr,
):
    """Project one column tile over the whole reduction.

    The tile is two ``HALF_N``-row slices of the packed weight: adjacent rows
    for the router and routed regions, and the matching gate and up rows for
    the shared region, so SiTU needs nothing from another workgroup.
    """

    BLOCK_N: gl.constexpr = 2 * HALF_N
    direct_tiles: gl.constexpr = (ROUTER_N + LATENT_N) // BLOCK_N
    # A tile goes to one consumer, so region boundaries must align with it.
    gl.static_assert(ROUTER_N % BLOCK_N == 0, "router region must tile exactly")
    gl.static_assert(LATENT_N % BLOCK_N == 0, "routed region must tile exactly")
    gl.static_assert(SHARED_N % HALF_N == 0, "shared region must tile exactly")
    gl.static_assert(K % BLOCK_K == 0, "K must tile exactly")
    num_k_tiles: gl.constexpr = K // BLOCK_K
    gl.static_assert(
        NUM_BUFFERS >= 2 and num_k_tiles >= NUM_BUFFERS - 1,
        "K must fill the TDM pipeline",
    )

    pid_n = gl.program_id(0)
    row_base = gl.program_id(1) * BLOCK_M
    if pid_n >= direct_tiles:
        lo_row = ROUTER_N + LATENT_N + (pid_n - direct_tiles) * HALF_N
        hi_row = lo_row + SHARED_N
    else:
        lo_row = pid_n * BLOCK_N
        hi_row = lo_row + HALF_N

    wmma_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=WARP_BASES,
        reg_bases=[],
        instr_shape=[16, 16, 32],
    )
    dot_layout_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=wmma_layout, k_width=8
    )
    dot_layout_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=wmma_layout, k_width=8
    )
    shared_layout_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[256, 8]], [BLOCK_M, BLOCK_K], [1, 0]
    )
    shared_layout_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[256, 8]], [HALF_N, BLOCK_K], [1, 0]
    )
    a_smem = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [NUM_BUFFERS, BLOCK_M, BLOCK_K], shared_layout_a
    )
    lo_smem = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [NUM_BUFFERS, HALF_N, BLOCK_K], shared_layout_b
    )
    hi_smem = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [NUM_BUFFERS, HALF_N, BLOCK_K], shared_layout_b
    )
    a_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=a_ptr,
        shape=(actual_m, K),
        strides=(stride_am, 1),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=shared_layout_a,
    )
    lo_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=b_ptr + lo_row * stride_bn,
        shape=(HALF_N, K),
        strides=(stride_bn, 1),
        block_shape=(HALF_N, BLOCK_K),
        layout=shared_layout_b,
    )
    hi_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=b_ptr + hi_row * stride_bn,
        shape=(HALF_N, K),
        strides=(stride_bn, 1),
        block_shape=(HALF_N, BLOCK_K),
        layout=shared_layout_b,
    )

    for tile in gl.static_range(NUM_BUFFERS - 1):
        offset = tile * BLOCK_K
        gl.amd.cdna5.tdm.async_load(a_desc, [row_base, offset], a_smem.index(tile))
        gl.amd.cdna5.tdm.async_load(lo_desc, [0, offset], lo_smem.index(tile))
        gl.amd.cdna5.tdm.async_load(hi_desc, [0, offset], hi_smem.index(tile))

    acc_lo = gl.zeros((BLOCK_M, HALF_N), gl.float32, wmma_layout)
    acc_hi = gl.zeros((BLOCK_M, HALF_N), gl.float32, wmma_layout)
    # Three TDM loads fill each buffer.
    main_k_tiles: gl.constexpr = num_k_tiles - (NUM_BUFFERS - 1)
    for tile in range(0, main_k_tiles):
        gl.amd.cdna5.tdm.async_wait(3 * (NUM_BUFFERS - 2))
        slot = tile % NUM_BUFFERS
        a = a_smem.index(slot).load(layout=dot_layout_a)
        lo = lo_smem.index(slot).permute([1, 0]).load(layout=dot_layout_b)
        hi = hi_smem.index(slot).permute([1, 0]).load(layout=dot_layout_b)
        refill = (tile + NUM_BUFFERS - 1) % NUM_BUFFERS
        offset = (tile + NUM_BUFFERS - 1) * BLOCK_K
        gl.amd.cdna5.tdm.async_load(a_desc, [row_base, offset], a_smem.index(refill))
        gl.amd.cdna5.tdm.async_load(lo_desc, [0, offset], lo_smem.index(refill))
        gl.amd.cdna5.tdm.async_load(hi_desc, [0, offset], hi_smem.index(refill))
        acc_lo = gl.amd.cdna5.wmma(a, lo, acc_lo)
        acc_hi = gl.amd.cdna5.wmma(a, hi, acc_hi)
    # Lower the wait before each tail tile instead of draining everything.
    for tail in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.cdna5.tdm.async_wait(3 * (NUM_BUFFERS - 2 - tail))
        slot = (main_k_tiles + tail) % NUM_BUFFERS
        a = a_smem.index(slot).load(layout=dot_layout_a)
        lo = lo_smem.index(slot).permute([1, 0]).load(layout=dot_layout_b)
        hi = hi_smem.index(slot).permute([1, 0]).load(layout=dot_layout_b)
        acc_lo = gl.amd.cdna5.wmma(a, lo, acc_lo)
        acc_hi = gl.amd.cdna5.wmma(a, hi, acc_hi)

    row = row_base + gl.arange(0, BLOCK_M, gl.SliceLayout(1, wmma_layout))
    offs_n = gl.arange(0, HALF_N, gl.SliceLayout(0, wmma_layout))
    live = row[:, None] < actual_m
    if pid_n >= direct_tiles:
        column = (pid_n - direct_tiles) * HALF_N + offs_n
        gl.amd.cdna5.buffer_store(
            _situ(acc_lo, acc_hi, beta, linear_beta, HAS_LINEAR_BETA).to(
                shared_ptr.dtype.element_ty
            ),
            shared_ptr,
            (row[:, None] * SHARED_N + column[None, :]).to(gl.int32),
            mask=live,
        )
    else:
        _store_direct(
            acc_lo,
            router_ptr,
            routed_ptr,
            row,
            lo_row + offs_n,
            live,
            lo_row < ROUTER_N,
            ROUTER_N,
            LATENT_N,
        )
        _store_direct(
            acc_hi,
            router_ptr,
            routed_ptr,
            row,
            hi_row + offs_n,
            live,
            lo_row < ROUTER_N,
            ROUTER_N,
            LATENT_N,
        )


def _stream_buffers(cache: dict, device: torch.device, shape: tuple, make):
    """Return the buffers ``make`` allocates for ``shape`` on the current
    stream of ``device``.

    Each launch leaves its exchange buffers as it found them, or, for the
    down exchange, as the next launch expects them, so launches ordered on
    one stream, including graph replays, share them; launches on different
    streams may overlap, so each stream gets its own.
    """
    index = device.index if device.index is not None else torch.cuda.current_device()
    stream = triton.runtime.driver.active.get_current_stream(index)
    key = (index, stream, *shape)
    buffers = cache.get(key)
    if buffers is None:
        buffers = make()
        # Never retain an allocation from a graph-private pool.
        if not torch.cuda.is_current_stream_capturing():
            cache[key] = buffers
    return buffers


def _get_counters(device: torch.device, count: int) -> torch.Tensor:
    """Return ``count`` zeroed per-tile arrival counters; the last split of
    each tile rearms its counter."""
    return _stream_buffers(
        _counter_cache,
        device,
        (count,),
        lambda: torch.zeros((count,), dtype=torch.int32, device=device),
    )


def _get_partials(device: torch.device, split: int, rows: int) -> torch.Tensor:
    """Return a shared down launch's ``[48, 2, split, rows, 16]`` partial
    exchange, every word 0xFFFFFFFF; each finisher puts its block's markers
    back."""
    return _stream_buffers(
        _partials_cache,
        device,
        (split, rows),
        lambda: torch.full(
            (_SHARED_N // 16, 2, split, rows, 16),
            -1,
            dtype=torch.int32,
            device=device,
        ),
    )


def _get_pieces(device: torch.device, pieces: int, rows: int) -> torch.Tensor:
    """Return a routed launch's ``[pieces, rows, 896]`` partial-logit
    exchange, every word 0xFFFFFFFF; each token's router puts the markers
    back once it has read the token's row."""
    return _stream_buffers(
        _pieces_cache,
        device,
        (pieces, rows),
        lambda: torch.full(
            (pieces, rows, _ROUTER_N), -1, dtype=torch.int32, device=device
        ),
    )


def _get_down_exchange(
    device: torch.device, rows: int, split: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a shared down launch's activation exchange, two
    ``[rows, 768]`` halves of BF16 bits, every word 0xFFFF, and the
    ``[48, 32]`` counters that number its launches of one ``split``."""
    return _stream_buffers(
        _down_cache,
        device,
        (rows, split),
        lambda: (
            torch.full((2, rows, _SHARED_N), -1, dtype=torch.int16, device=device),
            torch.zeros((_SHARED_N // 16, 32), dtype=torch.int32, device=device),
        ),
    )


@dataclass(frozen=True)
class _SmallBatchConfig:
    """One-warp ``block_m x 16`` tiles; shared tiles split K ``shared_split``
    ways and, when the launch routes, router tiles ``router_split`` ways."""

    block_m: int
    block_k: int
    num_buffers: int
    shared_split: int
    router_split: int = 2


@dataclass(frozen=True)
class _NoSplitConfig:
    """Whole-reduction tiling: a ``block_m x 2 * half_n`` tile per workgroup."""

    block_m: int
    half_n: int
    block_k: int
    num_buffers: int
    warp_bases: tuple[tuple[int, int], ...]


def _decode_config(tokens: int) -> _SmallBatchConfig | _NoSplitConfig:
    """Return the tiling for a decode batch.

    A whole-reduction workgroup per 32 columns leaves 188 weight streams,
    which keeps memory busy once each also carries more than 16 rows. One
    16-row tile needs more streams, so small batches give every workgroup a
    single 16-row weight slice (472 workgroups). Past 64 tokens the row tiles
    multiply the workgroups, so 64-column tiles halve the activation re-reads;
    up to 511 tokens they beat the large-M kernel by 1.07x to 2.4x.
    """
    if tokens <= 16:
        return _SmallBatchConfig(16, 256, 8, 2)
    if tokens <= 32:
        return _NoSplitConfig(32, 16, 256, 6, ((1, 0),))
    if tokens <= 64:
        return _NoSplitConfig(64, 16, 256, 6, ((1, 0), (2, 0)))
    return _NoSplitConfig(64, 32, 256, 3, ((0, 1), (1, 0)))


@dataclass(frozen=True)
class _Routing:
    """The sigmoid-bias top-k a small-batch launch also runs, and its outputs."""

    correction_bias: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    routed_scaling_factor: float
    renormalize: bool


def _launch_small_batch(
    hidden_states: torch.Tensor,
    packed_weight: torch.Tensor,
    outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    beta: float,
    linear_beta: float | None,
    config: _SmallBatchConfig,
    routing: _Routing | None = None,
    down: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Launch the small-batch kernel; with ``down``, a ``(weight, out)``
    pair, it writes the shared down projection to ``out`` instead of the
    shared input to ``outputs[2]``."""
    tokens = hidden_states.shape[0]
    if tokens > config.block_m:
        raise ValueError(
            f"the small-batch kernel takes at most {config.block_m} tokens"
        )
    block_n = 16
    blocks = _SHARED_N // block_n
    device = hidden_states.device
    # Routing splits every router slice router_split ways.
    router_programs = _ROUTER_N // block_n
    if routing is not None:
        router_programs *= config.router_split
        route_tensors = (
            routing.correction_bias,
            routing.topk_ids,
            routing.topk_weights,
            _get_pieces(device, config.router_split, config.block_m),
        )
    else:
        route_tensors = (outputs[0],) * 4
    if down is not None:
        partials = _get_partials(device, config.shared_split, config.block_m)
        act, counters = _get_down_exchange(device, config.block_m, config.shared_split)
        down_weight, down_out = down
        down_tensors = (down_weight, act, down_out)
        stride_down_out = down_out.stride(0)
    else:
        partials = torch.empty(
            (blocks, 2, config.shared_split, config.block_m, block_n),
            dtype=torch.float32,
            device=device,
        )
        counters = _get_counters(device, blocks)
        # Without the down projection no down buffer is touched.
        down_tensors = (outputs[0],) * 3
        stride_down_out = 0
    grid = blocks * 2 * config.shared_split + router_programs + _LATENT_N // block_n
    gluon_latent_input_decode_gfx1250[(grid,)](
        hidden_states,
        packed_weight,
        partials,
        counters,
        *outputs,
        float(beta),
        1.0 if linear_beta is None else float(linear_beta),
        hidden_states.stride(0),
        packed_weight.stride(0),
        tokens,
        *route_tensors,
        *down_tensors,
        stride_down_out,
        BLOCK_M=config.block_m,
        BLOCK_N=block_n,
        BLOCK_K=config.block_k,
        NUM_BUFFERS=config.num_buffers,
        SHARED_SPLIT=config.shared_split,
        ROUTER_N=_ROUTER_N,
        LATENT_N=_LATENT_N,
        SHARED_N=_SHARED_N,
        HAS_LINEAR_BETA=linear_beta is not None,
        K=_HIDDEN,
        ROUTE=routing is not None,
        ROUTED_SCALING_FACTOR=(
            float(routing.routed_scaling_factor) if routing is not None else 1.0
        ),
        NORMALIZE=routing is not None and routing.renormalize,
        TOP_K=_TOP_K,
        ROUTER_SPLIT=config.router_split,
        DOWN=down is not None,
        num_warps=1,
        **extern_compile_options(),
        num_stages=1,
        waves_per_eu=0,
    )


def _launch_nosplit(
    hidden_states: torch.Tensor,
    packed_weight: torch.Tensor,
    outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    beta: float,
    linear_beta: float | None,
    config: _NoSplitConfig,
) -> None:
    tokens = hidden_states.shape[0]
    tiles = (_ROUTER_N + _LATENT_N) // (2 * config.half_n) + _SHARED_N // config.half_n
    gluon_latent_input_decode_nosplit_gfx1250[
        (tiles, triton.cdiv(tokens, config.block_m))
    ](
        hidden_states,
        packed_weight,
        *outputs,
        float(beta),
        1.0 if linear_beta is None else float(linear_beta),
        hidden_states.stride(0),
        packed_weight.stride(0),
        tokens,
        BLOCK_M=config.block_m,
        HALF_N=config.half_n,
        BLOCK_K=config.block_k,
        NUM_BUFFERS=config.num_buffers,
        WARP_BASES=config.warp_bases,
        ROUTER_N=_ROUTER_N,
        LATENT_N=_LATENT_N,
        SHARED_N=_SHARED_N,
        HAS_LINEAR_BETA=linear_beta is not None,
        K=_HIDDEN,
        num_warps=1 << len(config.warp_bases),
        num_stages=1,
        waves_per_eu=0,
    )


def _launch_decode(
    hidden_states: torch.Tensor,
    packed_weight: torch.Tensor,
    beta: float,
    linear_beta: float | None,
    config: _SmallBatchConfig | _NoSplitConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate the outputs and launch the kernel ``config`` selects."""
    tokens = hidden_states.shape[0]
    device = hidden_states.device
    outputs = (
        torch.empty((tokens, _ROUTER_N), dtype=torch.float32, device=device),
        torch.empty((tokens, _LATENT_N), dtype=torch.bfloat16, device=device),
        torch.empty((tokens, _SHARED_N), dtype=torch.bfloat16, device=device),
    )
    if isinstance(config, _SmallBatchConfig):
        _launch_small_batch(
            hidden_states, packed_weight, outputs, beta, linear_beta, config
        )
    else:
        _launch_nosplit(
            hidden_states, packed_weight, outputs, beta, linear_beta, config
        )
    return outputs


def _check_inputs(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    routed_down_weight: torch.Tensor,
    shared_gate_up_weight: torch.Tensor,
    packed_weight: torch.Tensor,
    beta: float,
    linear_beta: float | None,
) -> None:
    tokens = hidden_states.shape[0]
    expected = (
        (hidden_states, (tokens, _HIDDEN), "hidden states"),
        (router_weight, (_ROUTER_N, _HIDDEN), "router weight"),
        (routed_down_weight, (_LATENT_N, _HIDDEN), "routed-down weight"),
        (shared_gate_up_weight, (2 * _SHARED_N, _HIDDEN), "shared gate/up weight"),
        (packed_weight, (_TOTAL_N, _HIDDEN), "packed projection weight"),
    )
    for tensor, shape, name in expected:
        if tuple(tensor.shape) != shape:
            raise ValueError(f"Kimi K3 {name} must have shape {shape}")
        if tensor.dtype != torch.bfloat16:
            raise TypeError(f"Kimi K3 {name} must be BF16")
        if not tensor.is_cuda or not tensor.is_contiguous():
            raise ValueError(f"Kimi K3 {name} must be contiguous on GPU")
        if tensor.device != hidden_states.device:
            raise ValueError("Kimi K3 MoE input tensors must be colocated")
    if not _is_packed_projection_view(
        packed_weight, router_weight, routed_down_weight, shared_gate_up_weight
    ):
        raise ValueError(
            "Kimi K3 packed weight must be the consecutive view of the "
            "router, routed, and shared weights"
        )
    if tokens <= 0:
        raise ValueError("projection needs at least one token")
    if beta <= 0.0 or (linear_beta is not None and linear_beta <= 0.0):
        raise ValueError("Kimi K3 SiTU beta values must be positive")


def launch_gluon_latent_input_decode_gfx1250(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    routed_down_weight: torch.Tensor,
    shared_gate_up_weight: torch.Tensor,
    packed_weight: torch.Tensor,
    *,
    beta: float,
    linear_beta: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project a decode batch of Kimi-K3 latent-MoE inputs.

    Args:
        hidden_states: Contiguous BF16 activation shaped ``[tokens, 7168]``.
            Any positive ``tokens`` works; a partial final row tile is
            masked. Automatic dispatch uses this kernel to 511 tokens.
        router_weight: Packed weight view shaped ``[896, 7168]``.
        routed_down_weight: Packed weight view shaped ``[3584, 7168]``.
        shared_gate_up_weight: Packed weight view shaped ``[1536, 7168]``.
        packed_weight: Consecutive row view covering all three weights. The
            kernels read only this tensor, so it is rejected unless the
            three above live inside it.
        beta: Positive SiTU gate clipping scale.
        linear_beta: Optional positive SiTU linear-branch clipping scale.

    Returns:
        FP32 router logits, BF16 routed latent, and BF16 shared-expert input.
    """

    _check_inputs(
        hidden_states,
        router_weight,
        routed_down_weight,
        shared_gate_up_weight,
        packed_weight,
        beta,
        linear_beta,
    )
    return _launch_decode(
        hidden_states,
        packed_weight,
        beta,
        linear_beta,
        _decode_config(hidden_states.shape[0]),
    )


# Routing rides on the small-batch kernel's one-warp router slices.
LATENT_INPUT_ROUTES_MAX_TOKENS = 16
# The split router slices add programs past the 512 that 8-buffer workgroups
# keep resident (two per CU: 256 CUs of 320 KB LDS). With six buffers three
# stay resident per CU, with as many bytes in flight, so none waits for a slot.
# Quartered router slices finish sooner, but their extra workgroups queue
# every load behind more bytes, so the routes land later.
_ROUTED_CONFIG = _SmallBatchConfig(16, 256, 6, 2, router_split=2)
# The shared down projection waits on two exchanges after the shared slices,
# so those slices split K four ways to finish sooner; the 720 workgroups
# still stay resident.
_ROUTED_DOWN_CONFIG = _SmallBatchConfig(16, 256, 6, 4, router_split=2)


def launch_gluon_latent_input_routes_decode_gfx1250(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    routed_down_weight: torch.Tensor,
    shared_gate_up_weight: torch.Tensor,
    packed_weight: torch.Tensor,
    correction_bias: torch.Tensor,
    *,
    beta: float,
    linear_beta: float | None,
    routed_scaling_factor: float,
    renormalize: bool,
    weights_dtype: torch.dtype = torch.float32,
    shared_down_weight: torch.Tensor | None = None,
    shared_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project a decode batch of Kimi-K3 latent-MoE inputs and route it.

    Takes :func:`launch_gluon_latent_input_decode_gfx1250`'s arguments for at
    most :data:`LATENT_INPUT_ROUTES_MAX_TOKENS` tokens, plus the router's
    contiguous FP32 ``[896]`` correction bias, the routed scaling factor,
    whether the top-16 weights are renormalized and the dtype they are
    stored in (computed in FP32, like the separate top-k). One launch writes the
    projections and each token's top 16 experts, bit for bit those of Kimi
    K3's separate sigmoid-bias top-k over the returned logits. The routed
    and shared outputs match the unrouted launch bit for bit; the logits sum
    pieces of the reduction, so their last bits may differ from its.

    With the shared experts' contiguous BF16 ``[7168, 768]`` down weight
    ``shared_down_weight``, the launch also applies it to the shared input,
    with FP32 accumulation in K order, and returns that projection in the
    shared input's place, written to ``shared_out`` when given: a BF16
    ``[tokens, 7168]`` tensor with unit inner stride and non-overlapping
    rows. That shared input sums its reduction in more pieces, so its last
    bits may differ from the unrouted launch's.

    Returns:
        FP32 router logits, BF16 routed latent, BF16 shared-expert input (or
        its down projection), ``[tokens, 16]`` route weights and INT32
        ``[tokens, 16]`` expert ids.
    """

    _check_inputs(
        hidden_states,
        router_weight,
        routed_down_weight,
        shared_gate_up_weight,
        packed_weight,
        beta,
        linear_beta,
    )
    tokens = hidden_states.shape[0]
    if tokens > LATENT_INPUT_ROUTES_MAX_TOKENS:
        raise ValueError(
            "the routed projection takes at most "
            f"{LATENT_INPUT_ROUTES_MAX_TOKENS} tokens"
        )
    if (
        correction_bias.shape != (_ROUTER_N,)
        or correction_bias.dtype != torch.float32
        or correction_bias.device != hidden_states.device
        or not correction_bias.is_contiguous()
    ):
        raise ValueError("Kimi K3 routing needs a contiguous colocated FP32 bias [896]")
    device = hidden_states.device
    down = None
    if shared_down_weight is not None:
        if (
            shared_down_weight.shape != (_HIDDEN, _SHARED_N)
            or shared_down_weight.dtype != torch.bfloat16
            or shared_down_weight.device != device
            or not shared_down_weight.is_contiguous()
        ):
            raise ValueError(
                "Kimi K3 shared down weight must be a contiguous colocated "
                f"BF16 [{_HIDDEN}, {_SHARED_N}] tensor"
            )
        if shared_out is None:
            shared_out = torch.empty(
                (tokens, _HIDDEN), dtype=torch.bfloat16, device=device
            )
        elif (
            shared_out.shape != (tokens, _HIDDEN)
            or shared_out.dtype != torch.bfloat16
            or shared_out.device != device
            or shared_out.stride(1) != 1
            or shared_out.stride(0) < _HIDDEN
        ):
            raise ValueError(
                f"Kimi K3 shared down out must be a colocated BF16 [tokens, "
                f"{_HIDDEN}] tensor with unit inner stride and disjoint rows"
            )
        down = (shared_down_weight, shared_out)
    elif shared_out is not None:
        raise ValueError("shared_out needs the shared down weight")
    outputs = (
        torch.empty((tokens, _ROUTER_N), dtype=torch.float32, device=device),
        torch.empty((tokens, _LATENT_N), dtype=torch.bfloat16, device=device),
        (
            torch.empty((tokens, _SHARED_N), dtype=torch.bfloat16, device=device)
            if down is None
            else shared_out
        ),
    )
    routing = _Routing(
        correction_bias,
        torch.empty((tokens, _TOP_K), dtype=weights_dtype, device=device),
        torch.empty((tokens, _TOP_K), dtype=torch.int32, device=device),
        routed_scaling_factor,
        renormalize,
    )
    _launch_small_batch(
        hidden_states,
        packed_weight,
        outputs,
        beta,
        linear_beta,
        _ROUTED_CONFIG if down is None else _ROUTED_DOWN_CONFIG,
        routing,
        down,
    )
    return (*outputs, routing.topk_weights, routing.topk_ids)


__all__ = [
    "LATENT_INPUT_ROUTES_MAX_TOKENS",
    "launch_gluon_latent_input_decode_gfx1250",
    "launch_gluon_latent_input_routes_decode_gfx1250",
]
