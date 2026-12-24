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

"""Reduce, normalize and project K3 decode MoE rows in one CDNA5 launch.

The producers leave this rank's routed ``[rows, K]`` and shared ``[rows, N]``
partials back to back in the Iris producer buffer. One workgroup per
``BLOCK_N`` projection columns loads its weight slice into LDS first. The
first ``rows * (K + N) / 512`` workgroups meanwhile each all-reduce one
512-element tile through the generic all-reduce's Lamport mailbox, with
ProducerLamport's protocol, so tile epochs stay in step with every other
Lamport collective. Then:

- a routed tile stores its elements times the norm weight in the
  projection's operand layout;
- a shared tile stores its reduced rows.

Each tile then publishes a flag: the call's tag and the tile's sum of
squares. A workgroup polls the flags of the tiles it reads and projects
from LDS with WMMA. RMSNorm's per-row factor commutes with the projection,
so the workgroup scales each row by the factor from that row's flags, then
adds the prefix and shared rows. Workgroups count calls privately, and every
one runs once per call, so all agree on the tag without synchronizing.
"""

import functools

import torch
from tokenspeed_kernel._triton import gl, gluon
from tokenspeed_kernel.ops.communication._iris.all_reduce import (
    _iris_lamport_push,
    _iris_sanitize_lamport_bf16,
    _iris_subgroup_any,
)
from tokenspeed_kernel.ops.communication._iris.synchronization import wait_stores

K3_FUSED_TAIL_MAX_ROWS = 8
K3_FUSED_TAIL_BLOCK_N = 32
K3_FUSED_TAIL_BLOCK_K = 256
K3_FUSED_TAIL_NUM_WARPS = 2
_TILE = 512


@gluon.jit
def _now():
    # asm: Gluon has no clock op.
    return gl.inline_asm(
        "s_sendmsg_rtn_b64 $0, sendmsg(MSG_RTN_GET_REALTIME)\ns_wait_kmcnt 0x0",
        "=s",
        [],
        gl.int64,
        is_pure=False,
    )


@gluon.jit
def _lanes():
    return gl.arange(
        0, 32 * gl.num_warps(), gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    )


@gluon.jit
def _tile_offsets(tile, LAYOUT: gl.constexpr):
    pack = tile * 64 + gl.arange(0, 64, layout=gl.SliceLayout(1, LAYOUT))
    element = gl.arange(0, 8, layout=gl.SliceLayout(0, LAYOUT))
    return pack[:, None] * 8 + element[None, :]


@gluon.jit
def _load_weights(
    b_desc, b_smem, K: gl.constexpr, BLOCK_K: gl.constexpr, STREAM: gl.constexpr
):
    hint: gl.constexpr = ".cs" if STREAM else ""
    for t in gl.static_range(K // BLOCK_K):
        gl.amd.cdna5.tdm.async_load(
            b_desc, [0, t * BLOCK_K], b_smem.index(t), cache_modifier=hint
        )


@gluon.jit
def _load_peer_words(
    words_ptr,
    word_offsets,
    RANK: gl.constexpr,
    WORLD_SIZE: gl.constexpr,
    MAX_ELEMENTS: gl.constexpr,
):
    loaded = ()
    for delta in gl.static_range(1, WORLD_SIZE):
        peer = (RANK + delta) % WORLD_SIZE
        loaded += (
            gl.amd.cdna4.buffer_load(
                words_ptr + peer * (MAX_ELEMENTS // 2), word_offsets, cache=".cv"
            ),
        )
    return loaded


@gluon.jit
def _any_missing(loaded):
    row_layout: gl.constexpr = gl.SliceLayout(1, loaded[0].type.layout)
    missing = gl.zeros([loaded[0].shape[0]], gl.int32, row_layout)
    for delta in gl.static_range(0, len(loaded)):
        missing |= gl.max(((loaded[delta] >> 16) == 0x8000).to(gl.int32), 1)
    return _iris_subgroup_any(missing)


@gluon.jit
def _wait_peer_tiles(
    slots,
    offsets,
    failures,
    b_desc,
    b_smem,
    RANK: gl.constexpr,
    WORLD_SIZE: gl.constexpr,
    MAX_ELEMENTS: gl.constexpr,
    K: gl.constexpr,
    BLOCK_K: gl.constexpr,
    TIMEOUT: gl.constexpr,
    STREAM: gl.constexpr,
):
    """_iris_wait_lamport_slots for a whole tile: the peers' values, and
    whether the first look found one missing.

    Only then do the weight copies start here, to stream during the wait.
    Gives up after TIMEOUT ticks when TIMEOUT is nonzero.
    """
    LAYOUT: gl.constexpr = offsets.type.layout
    ROWS: gl.constexpr = offsets.shape[0]
    WORDS: gl.constexpr = offsets.shape[1] // 2
    words_ptr = gl.multiple_of(slots.to(gl.pointer_type(gl.uint32), bitcast=True), 16)
    first, _ = gl.split(gl.reshape(offsets, [ROWS, WORDS, 2]))
    word_offsets = gl.max_contiguous(gl.multiple_of(first // 2, [1, WORDS]), [1, WORDS])
    loaded = _load_peer_words(words_ptr, word_offsets, RANK, WORLD_SIZE, MAX_ELEMENTS)
    waiting = _any_missing(loaded)
    late = waiting.to(gl.int32)
    if late != 0:
        _load_weights(b_desc, b_smem, K, BLOCK_K, STREAM)
    start = _now()
    tries = 0
    while waiting:
        loaded = _load_peer_words(
            words_ptr, word_offsets, RANK, WORLD_SIZE, MAX_ELEMENTS
        )
        waiting = _any_missing(loaded)
        if TIMEOUT > 0:
            tries += 1
            if waiting & (tries >= 64):
                tries = 0
                if _now() - start > TIMEOUT:
                    gl.atomic_add(failures, 1, sem="relaxed", scope="gpu")
                    waiting = tries < 0
    values = ()
    for delta in gl.static_range(0, WORLD_SIZE - 1):
        low = loaded[delta].to(gl.uint16).to(gl.bfloat16, bitcast=True)
        high = (loaded[delta] >> 16).to(gl.uint16).to(gl.bfloat16, bitcast=True)
        values += (
            gl.convert_layout(
                gl.reshape(gl.join(low, high), [ROWS, 2 * WORDS]), LAYOUT
            ),
        )
    return values, late


@gluon.jit
def _all_tagged(flags, need, call):
    tags = (flags >> 32).to(gl.int32)
    return gl.min(gl.min(gl.where(need, (tags - call >= 0).to(gl.int32), 1), 1), 0)


@gluon.jit
def _poll_flags(ptr, need, call, failures, TIMEOUT: gl.constexpr):
    """Wait until every needed 2-D flag at ``ptr`` carries ``call`` or a later
    tag in its high word; return the flags."""
    got = gl.load(ptr, mask=need, other=0, cache_modifier=".cg", volatile=True)
    ready = _all_tagged(got, need, call)
    if ready == 0:
        start = _now()
        tries = 0
        while ready == 0:
            got = gl.load(ptr, mask=need, other=0, cache_modifier=".cg", volatile=True)
            ready = _all_tagged(got, need, call)
            if TIMEOUT > 0:
                tries += 1
                if (ready == 0) & (tries >= 64):
                    tries = 0
                    if _now() - start > TIMEOUT:
                        gl.atomic_add(failures, 1, sem="relaxed", scope="gpu")
                        ready = 1
    return got


@gluon.jit
def _k3moe_fused_reduce_tile(
    route_rows,
    route_weights,
    payload,
    mailbox,
    epochs,
    regions,
    norm_weight,
    windows,
    shared_rows,
    flags,
    failures,
    b_desc,
    b_smem,
    call,
    M: gl.constexpr,
    K: gl.constexpr,
    N: gl.constexpr,
    RANK: gl.constexpr,
    WORLD_SIZE: gl.constexpr,
    MAX_ELEMENTS: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    PEER_SIGNAL_STORE_CACHE: gl.constexpr,
    BLOCK_K: gl.constexpr,
    TIMEOUT: gl.constexpr,
):
    """All-reduce this program's tile, store it for the projection and flag it."""
    tile = gl.program_id(0)
    ROUTED: gl.constexpr = K // 512
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [32, 1], [gl.num_warps(), 1], [1, 0]
    )
    stride: gl.constexpr = WORLD_SIZE * MAX_ELEMENTS
    offsets = _tile_offsets(tile, layout)
    generation = gl.load(epochs + tile).to(gl.uint32).to(gl.uint64) % NUM_STAGES
    if route_rows is None:
        partial = gl.amd.cdna4.buffer_load(payload, offsets)
    elif tile < M * ROUTED:
        # The expert projection writes 16 contiguous BF16 rows per token.
        # Keep the summation order and round once before the peer push.
        row_local = tile // ROUTED
        accum = gl.zeros([64, 8], gl.float32, layout=layout)
        for slot in gl.static_range(16):
            weight_local = gl.load(route_weights + row_local * 16 + slot).to(gl.float32)
            # offsets already includes row_local * K.
            source_offset = offsets + (row_local * 15 + slot) * K
            values = gl.amd.cdna5.buffer_load(
                route_rows, source_offset.to(gl.int32)
            ).to(gl.float32)
            accum += values * weight_local
        partial = accum.to(gl.bfloat16)
    else:
        partial = gl.amd.cdna4.buffer_load(payload, offsets)
    local = _iris_sanitize_lamport_bf16(partial)
    # Peers wait on this push; the weights only need to land before the WMMA.
    if WORLD_SIZE > 1:
        published = ()
        for _ in gl.static_range(1, WORLD_SIZE):
            published += (local,)
        _iris_lamport_push(
            published,
            regions,
            generation * stride + RANK * MAX_ELEMENTS,
            offsets,
            offsets >= 0,
            0 if WORLD_SIZE == 8 and M == 8 else tile,
            RANK,
            WORLD_SIZE,
            PEER_SIGNAL_STORE_CACHE,
        )
    routed = tile < M * ROUTED
    row = gl.where(routed, tile // ROUTED, (tile - M * ROUTED) // (N // 512))
    block = gl.where(routed, tile % ROUTED, (tile - M * ROUTED) % (N // 512))
    element = offsets - tile * 512
    gamma = gl.load(
        norm_weight + block * 512 + element, mask=(element >= 0) & routed, other=0.0
    ).to(gl.float32)

    # Issuing the weight copies blocks the issuing waves for microseconds:
    # they go into the wait if there is one, else behind the flag.
    peers = ()
    late = 0
    if WORLD_SIZE > 1:
        peers, late = _wait_peer_tiles(
            mailbox + generation * stride,
            offsets,
            failures,
            b_desc,
            b_smem,
            RANK,
            WORLD_SIZE,
            MAX_ELEMENTS,
            K,
            BLOCK_K,
            TIMEOUT,
            M == 8 and K == 3584 and N == 7168,
        )
    # All ranks use the same FP32 addition order, then round once to BF16.
    for peer in gl.static_range(0, WORLD_SIZE):
        if peer == RANK:
            term = local
        else:
            term = peers[(peer - RANK + WORLD_SIZE) % WORLD_SIZE - 1]
        if peer == 0:
            accumulator = term.to(gl.float32)
        else:
            accumulator += term.to(gl.float32)
    value = accumulator.to(gl.bfloat16)

    x = value.to(gl.float32)
    if routed:
        # Window ``block`` holds K tiles 2 * block (rows 0-7) and the next (rows 8-15).
        destination = (block * 16 + (element // 256) * 8 + row) * 256 + element % 256
        gl.store(
            windows + destination, (x * gamma).to(gl.bfloat16), cache_modifier=".cg"
        )
    else:
        gl.store(
            shared_rows + row * N + block * 512 + element, value, cache_modifier=".cg"
        )
    # Consumers scale each projected row by its RMSNorm factor, so the flag
    # carries the tile's sum of squares instead of a second exchange round.
    squares = gl.sum(gl.sum(x * x, 1), 0)
    flag = (call.to(gl.int64) << 32) | (
        squares.to(gl.int32, bitcast=True).to(gl.int64) & 0xFFFFFFFF
    )
    wait_stores()
    gl.barrier()
    lanes = _lanes()
    gl.store(
        flags + tile + lanes * 0,
        gl.zeros_like(lanes).to(gl.int64) + flag,
        mask=lanes == 0,
        cache_modifier=".cg",
    )
    if late == 0:
        _load_weights(b_desc, b_smem, K, BLOCK_K, M == 8 and K == 3584 and N == 7168)

    # Retire the tile after its flag: the consumers do not wait for this.
    sentinel = (
        gl.where(offsets % 2 == 0, 0, 0x8000)
        .to(gl.uint16)
        .to(gl.bfloat16, bitcast=True)
    )
    for delta in gl.static_range(1, WORLD_SIZE):
        peer = (RANK + delta) % WORLD_SIZE
        gl.amd.cdna4.buffer_store(
            sentinel,
            mailbox + generation * stride + peer * MAX_ELEMENTS,
            offsets,
            cache=".wt",
        )
    gl.barrier()
    gl.store(epochs + tile, ((generation + 1) % NUM_STAGES).to(gl.int32))


@gluon.jit
def iris_k3moe_fused_tail(
    payload,
    mailbox,
    epochs,
    regions,
    norm_weight,
    weight,
    prefix,
    out,
    windows,
    shared_rows,
    flags,
    counts,
    failures,
    prefix_stride,
    eps,
    route_rows,
    route_weights,
    M: gl.constexpr,
    K: gl.constexpr,
    N: gl.constexpr,
    RANK: gl.constexpr,
    WORLD_SIZE: gl.constexpr,
    MAX_ELEMENTS: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    PEER_SIGNAL_STORE_CACHE: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    TIMEOUT: gl.constexpr,
):
    """Write ``prefix + rmsnorm(routed) @ weight.T + shared`` for M decode rows.

    ``routed`` and ``shared`` are the sums over ranks of this rank's
    ``payload`` (routed ``[M, K]`` rows, then shared ``[M, N]`` rows). The
    launch has ``N / BLOCK_N`` programs and every one must be resident at
    once: the first ``M * (K + N) / 512`` reduce a Lamport tile each. The
    projection reads the norm-weighted rows and scales each by its RMSNorm
    factor in FP32; rows round once, after both additions.
    """
    gl.static_assert(gl.num_warps() == 2 and BLOCK_K == 256)
    gl.static_assert(K % 512 == 0 and N % 512 == 0 and (K // BLOCK_K) % 2 == 0)
    gl.static_assert(M * (K + N) // 512 <= N // BLOCK_N, "a program per tile")
    gl.static_assert(M <= 8 and K // 512 < 8, "a flag slot per tile read")
    pid = gl.program_id(0)
    TILES: gl.constexpr = M * (K + N) // 512
    ROUTED: gl.constexpr = K // 512
    NKT: gl.constexpr = K // BLOCK_K
    HALF_K: gl.constexpr = BLOCK_K // 2
    WINDOWS: gl.constexpr = NKT // 2
    wmma: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=((0, 1),),
        reg_bases=[],
        instr_shape=[16, 16, 32],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=wmma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=wmma, k_width=8)
    shared_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_K, 8]], [BLOCK_N, BLOCK_K], [1, 0]
    )
    # The windows buffer's leading dimension must be a power of two.
    A_ROWS: gl.constexpr = 128
    gl.static_assert(A_ROWS >= WINDOWS * 16)
    shared_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_K, 8]], [A_ROWS, BLOCK_K], [1, 0]
    )
    shared_w: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_K, 8]], [16, BLOCK_K], [1, 0]
    )
    shared_rows_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_N, 8]], [8, BLOCK_N], [1, 0]
    )
    plain: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    b_smem = gl.allocate_shared_memory(gl.bfloat16, [NKT, BLOCK_N, BLOCK_K], shared_b)
    a_smem = gl.allocate_shared_memory(gl.bfloat16, [A_ROWS, BLOCK_K], shared_a)
    a_win = a_smem.reinterpret(gl.bfloat16, [A_ROWS // 16, 16, BLOCK_K], shared_w)
    pb_smem = gl.allocate_shared_memory(gl.bfloat16, [8, BLOCK_N], shared_rows_layout)
    acc_smem = gl.allocate_shared_memory(gl.float32, [2, 16, BLOCK_N], plain)

    call = gl.load(counts + pid) + 1
    b_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=weight + (pid * BLOCK_N).to(gl.int64) * K,
        shape=(BLOCK_N, K),
        strides=(K, 1),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=shared_b,
    )
    if pid < TILES:
        _k3moe_fused_reduce_tile(
            route_rows,
            route_weights,
            payload,
            mailbox,
            epochs,
            regions,
            norm_weight,
            windows,
            shared_rows,
            flags,
            failures,
            b_desc,
            b_smem,
            call,
            M,
            K,
            N,
            RANK,
            WORLD_SIZE,
            MAX_ELEMENTS,
            NUM_STAGES,
            PEER_SIGNAL_STORE_CACHE,
            BLOCK_K,
            TIMEOUT,
        )
    else:
        _load_weights(b_desc, b_smem, K, BLOCK_K, M == 8 and K == 3584 and N == 7168)

    out8: gl.constexpr = gl.BlockedLayout([1, 4], [8, 4], [1, gl.num_warps()], [1, 0])
    tile_m = gl.arange(0, 8, gl.SliceLayout(1, out8))
    tile_n = pid * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, out8))
    out_mask = (tile_m < M)[:, None] & (tile_n < N)[None, :]
    addend = gl.load(
        prefix + tile_m[:, None] * prefix_stride + tile_n[None, :],
        mask=out_mask,
        other=0.0,
    )

    # One flag per tile read, a row per decode row: its routed tiles, then its
    # shared tile holding these columns.
    poll: gl.constexpr = gl.BlockedLayout([1, 1], [4, 8], [gl.num_warps(), 1], [1, 0])
    row = gl.arange(0, 8, gl.SliceLayout(1, poll))[:, None]
    slot = gl.arange(0, 8, gl.SliceLayout(0, poll))[None, :]
    read = gl.where(
        slot < ROUTED,
        row * ROUTED + slot,
        M * ROUTED + row * (N // 512) + (pid * BLOCK_N) // 512,
    )
    seen = _poll_flags(
        flags + read, (row < M) & (slot <= ROUTED), call, failures, TIMEOUT
    )
    squares = gl.where(
        slot < ROUTED,
        (seen & 0xFFFFFFFF).to(gl.int32).to(gl.float32, bitcast=True),
        0.0,
    )
    scale = gl.convert_layout(
        gl.rsqrt(gl.sum(squares, 1) / K + eps), gl.SliceLayout(1, out8)
    )

    # TDM reads through L2, so no load can hit a stale line in this CU.
    a_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=windows,
        shape=(WINDOWS * 16, BLOCK_K),
        strides=(BLOCK_K, 1),
        block_shape=(16, BLOCK_K),
        layout=shared_w,
    )
    pb_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=shared_rows + pid * BLOCK_N,
        shape=(M, BLOCK_N),
        strides=(N, 1),
        block_shape=(8, BLOCK_N),
        layout=shared_rows_layout,
    )
    gl.amd.cdna5.tdm.async_load(pb_desc, [0, 0], pb_smem)
    for w in gl.static_range(WINDOWS):
        gl.amd.cdna5.tdm.async_load(a_desc, [w * 16, 0], a_win.index(w))

    # Rows 0-7 of a window are an even K tile and rows 8-15 the odd one after
    # it: the even accumulator's rows 0-7 and the odd one's rows 8-15 are the
    # output, the other halves cross terms.
    e_lo = gl.zeros([16, BLOCK_N], gl.float32, wmma)
    e_hi = gl.zeros([16, BLOCK_N], gl.float32, wmma)
    o_lo = gl.zeros([16, BLOCK_N], gl.float32, wmma)
    o_hi = gl.zeros([16, BLOCK_N], gl.float32, wmma)
    for w in gl.static_range(WINDOWS):
        gl.amd.cdna5.tdm.async_wait(WINDOWS - 1 - w)
        gl.barrier()
        window = a_win.index(w)
        a_lo = window.slice(0, HALF_K, 1).load(layout=dot_a)
        a_hi = window.slice(HALF_K, HALF_K, 1).load(layout=dot_a)
        b_even = b_smem.index(2 * w)
        b_odd = b_smem.index(2 * w + 1)
        e_lo = gl.amd.cdna5.wmma(
            a_lo, b_even.slice(0, HALF_K, 1).permute([1, 0]).load(layout=dot_b), e_lo
        )
        e_hi = gl.amd.cdna5.wmma(
            a_hi,
            b_even.slice(HALF_K, HALF_K, 1).permute([1, 0]).load(layout=dot_b),
            e_hi,
        )
        o_lo = gl.amd.cdna5.wmma(
            a_lo, b_odd.slice(0, HALF_K, 1).permute([1, 0]).load(layout=dot_b), o_lo
        )
        o_hi = gl.amd.cdna5.wmma(
            a_hi,
            b_odd.slice(HALF_K, HALF_K, 1).permute([1, 0]).load(layout=dot_b),
            o_hi,
        )
    acc_smem.index(0).store(e_lo + e_hi)
    acc_smem.index(1).store(o_lo + o_hi)
    gl.barrier()
    projected = acc_smem.index(0).slice(0, 8, 0).load(layout=out8) + acc_smem.index(
        1
    ).slice(8, 8, 0).load(layout=out8)
    shared = pb_smem.load(layout=out8)
    result = projected * scale[:, None] + addend.to(gl.float32) + shared.to(gl.float32)
    gl.store(
        out + tile_m[:, None] * N + tile_n[None, :],
        result.to(gl.bfloat16),
        mask=out_mask,
    )
    lanes = _lanes()
    gl.store(counts + pid + lanes * 0, lanes * 0 + call, mask=lanes == 0)


class K3FusedTail:
    """The fused decode MoE tail's local scratch; the mailbox is the all-reduce's."""

    def __init__(self, lamport, device: torch.device, k: int = 3584, n: int = 7168):
        self.lamport = lamport
        self.k = k
        self.n = n
        rows = K3_FUSED_TAIL_MAX_ROWS
        self.windows = torch.zeros(
            (k // K3_FUSED_TAIL_BLOCK_K // 2 * 16, K3_FUSED_TAIL_BLOCK_K),
            dtype=torch.bfloat16,
            device=device,
        )
        self.shared_rows = torch.zeros((rows, n), dtype=torch.bfloat16, device=device)
        self.flags = torch.zeros(
            rows * (k + n) // _TILE, dtype=torch.int64, device=device
        )
        self.counts = torch.zeros(
            n // K3_FUSED_TAIL_BLOCK_N, dtype=torch.int32, device=device
        )
        self.failures = torch.zeros(1, dtype=torch.int32, device=device)

    def can_run(self, rows: int) -> bool:
        tiles = rows * (self.k + self.n) // _TILE
        return (
            1 <= rows <= K3_FUSED_TAIL_MAX_ROWS
            and tiles <= self.n // K3_FUSED_TAIL_BLOCK_N
            and self.lamport.can_run(rows * (self.k + self.n))
        )

    def run(
        self,
        payload: torch.Tensor,
        rows: int,
        prefix: torch.Tensor,
        weight: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        weighted_slots: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        peer_signal_store: str,
        timeout_ticks: int = 0,
        compile_only: bool = False,
    ) -> torch.Tensor:
        """Return the tail of ``rows`` rows whose partials begin ``payload``.

        A nonzero ``timeout_ticks`` bounds every wait, counting expiries in
        ``failures``; ``compile_only`` builds the kernel without a launch.
        """
        route_rows = route_weights = None
        if weighted_slots is not None:
            route_rows, route_weights = weighted_slots
            if not (
                self.k == 3584
                and 1 <= rows <= 8
                and route_rows.shape == (rows * 16, self.k)
                and route_rows.dtype == torch.bfloat16
                and route_weights.shape == (rows, 16)
                and route_weights.dtype == torch.float32
                and route_rows.device == route_weights.device == payload.device
                and route_rows.is_contiguous()
                and route_weights.is_contiguous()
            ):
                raise ValueError("Invalid K3 decode slots or weights")
        lamport = self.lamport
        out = torch.empty((rows, self.n), dtype=torch.bfloat16, device=payload.device)
        grid = (self.n // K3_FUSED_TAIL_BLOCK_N,)
        kernel = iris_k3moe_fused_tail
        launch = (
            functools.partial(kernel.warmup, grid=grid)
            if compile_only
            else kernel[grid]
        )
        launch(
            payload,
            lamport.mailbox,
            lamport.epochs,
            lamport.peer_mailboxes,
            norm_weight,
            weight,
            prefix,
            out,
            self.windows,
            self.shared_rows,
            self.flags,
            self.counts,
            self.failures,
            prefix.stride(0),
            float(eps),
            route_rows,
            route_weights,
            M=rows,
            K=self.k,
            N=self.n,
            RANK=lamport.peers.rank,
            WORLD_SIZE=lamport.peers.world_size,
            MAX_ELEMENTS=lamport.max_numel,
            NUM_STAGES=lamport.NUM_STAGES,
            PEER_SIGNAL_STORE_CACHE=peer_signal_store,
            BLOCK_N=K3_FUSED_TAIL_BLOCK_N,
            BLOCK_K=K3_FUSED_TAIL_BLOCK_K,
            TIMEOUT=timeout_ticks,
            num_warps=K3_FUSED_TAIL_NUM_WARPS,
        )
        return out
