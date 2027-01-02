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

"""Segment-parallel KDA prefill on FlashInfer's CuTe prep and DV2 chain kernels.

The chain walks a sequence's 16-token chunks serially, one CTA per head and
value half. The state update is affine, ``S' = S @ M + B`` per value row, so a
sequence splits into segments that scan in one chain launch side by side:

* the first segment from the sequence's state, which is exact;
* every later segment twice: from zero state with the real values, giving
  ``Psi`` and outputs ``O_z``, and from identity state with zero values (rows
  past the value tensor's extent read zeros), giving the segment transition
  ``Phi`` and outputs ``O_i`` that are linear in the start state.

One finish launch then chains ``S_{j+1} = S_j @ Phi_j + Psi_j`` from the
first segment's final state and adds ``O_i @ S_j^T`` to each later segment's
``O_z``; each fixup tile waits only for its own segment's ``S_j``. Summation
order differs from the serial chain, so results are not bitwise identical to
it.
"""

from __future__ import annotations

from functools import lru_cache

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import pdl_enabled
from tokenspeed_kernel.thirdparty.flashinfer.kda_plan import (
    _SEGMENT_TOKENS,
    MIN_SEGMENT_UNITS,
    SEGMENT_IDENTITY_ROW,
    SEGMENT_TILES,
    SEGMENT_TOKEN,
    SEGMENT_TOKENS,
    SEGMENT_ZERO_SLOT,
    SEQUENCE_SEGMENTS,
    SEQUENCE_SLOT,
    SLOT_IDENTITY,
    SLOT_INIT,
    SLOT_UNUSED,
    KdaPrefillPlan,
    _segment_block,
    _sm_count,
    kda_segment_slots,
)

_DIM = tl.constexpr(128)
# State rows per combine program.
_COMBINE_ROWS = 16
# A fixup's wait for its segment's state; far longer than any launch.
_WAIT_NS = tl.constexpr(2_000_000_000)


@lru_cache(maxsize=None)
def _side_stream(device: int) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


# Shorter extents cannot hold a sequence that splits four ways.
_MIN_SPLIT_TOKENS = 4 * MIN_SEGMENT_UNITS * SEGMENT_TOKENS


def kda_segment_scan_splits(
    cu_seqlens_cpu: torch.Tensor,
    *,
    heads: int,
    total_tokens: int,
    live: bool,
    device: torch.device,
) -> bool:
    """Whether the segment scan, rather than the serial chain, scans a batch.

    Args:
        cu_seqlens_cpu: Host packed boundaries [sequences + 1].
        heads: Local KDA heads.
        total_tokens: Packed token extent.
        live: Whether ``cu_seqlens_cpu`` holds this call's live lengths. A
            captured capacity shape replays other lengths, so it decides from
            the shape alone.
        device: The scan's device.

    Returns:
        True when the plan has segment slots, the extent can split four ways
        and, with live lengths, the plan's greedy shortens the longest segment.
    """
    slots = kda_segment_slots(cu_seqlens_cpu.numel() - 1, heads, _sm_count(device))
    if slots == 0 or total_tokens < _MIN_SPLIT_TOKENS:
        return False
    return not live or _shortens_longest(tuple(cu_seqlens_cpu.tolist()), slots)


@lru_cache(maxsize=1024)
def _shortens_longest(boundaries: tuple[int, ...], slots: int) -> bool:
    # Host mirror of _kda_segment_plan's greedy; cached as a forward's layers repeat it.
    units = [
        (end - start + SEGMENT_TOKENS - 1) // SEGMENT_TOKENS
        for start, end in zip(boundaries, boundaries[1:])
    ]
    parts = [1] * len(units)
    for _ in range(len(units) + 1, slots - 1, 2):
        sizes = [-(-unit // part) for unit, part in zip(units, parts)]
        worth = [
            index
            for index, (unit, part) in enumerate(zip(units, parts))
            if -(-unit // (part + 1)) < sizes[index]
            and unit >= (part + 1) * MIN_SEGMENT_UNITS
        ]
        if not worth:
            break
        parts[max(worth, key=lambda index: (sizes[index], -index))] += 1
    return max(-(-unit // part) for unit, part in zip(units, parts)) < max(units)


def _qkv_fake(tokens, heads, dim: int):
    import cutlass
    import cutlass.cute as cute

    return cute.runtime.make_fake_tensor(
        cutlass.BFloat16,
        shape=(1, tokens, heads, dim),
        stride=(cute.sym_int64(), cute.sym_int64(divisibility=8), dim, 1),
        assumed_align=16,
    )


def _workspace_fakes(heads):
    import cutlass
    import cutlass.cute as cute
    from flashinfer.kda_kernels import kda_chunked_bt16 as kda

    fake = kda.make_fake_compact_tensor
    chunks = cute.sym_int64(divisibility=1)
    rows = cute.sym_int64(divisibility=16)
    tiles = tuple(
        fake(
            cutlass.BFloat16,
            (1, heads, rows, kda.DK),
            stride_order=(3, 2, 1, 0),
            assumed_align=16,
        )
        for _ in range(3)
    )
    qk = fake(
        cutlass.BFloat16,
        (1, heads, chunks, kda.QK_REC_ELEMS),
        stride_order=(3, 2, 1, 0),
        assumed_align=16,
    )
    diag = fake(
        cutlass.Float32,
        (1, heads, chunks, kda.DIAG_REC_ELEMS),
        stride_order=(3, 2, 1, 0),
        assumed_align=16,
    )
    return (*tiles, qk, diag)


@lru_cache(maxsize=None)
def _compile_prep(device: int, gate_dtype: torch.dtype):
    import cutlass
    import cutlass.cute as cute
    from flashinfer.kda_kernels import kda_chunked_bt16 as kda

    fake = kda.make_fake_compact_tensor
    gate_type = {torch.bfloat16: cutlass.BFloat16, torch.float32: cutlass.Float32}[
        gate_dtype
    ]
    tokens = cute.sym_int64(divisibility=1)
    heads = cute.sym_int64(divisibility=1)
    order = (3, 2, 1, 0)
    with torch.cuda.device(device):
        return cute.compile(
            kda.host_prep,
            _qkv_fake(tokens, heads, kda.DK),
            _qkv_fake(tokens, heads, kda.DK),
            fake(
                gate_type,
                (1, tokens, heads, kda.DK),
                stride_order=order,
                assumed_align=16,
            ),
            fake(cutlass.Float32, (heads,), stride_order=(0,), assumed_align=16),
            fake(
                cutlass.Float32, (heads, kda.DK), stride_order=(1, 0), assumed_align=16
            ),
            cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                shape=(1, tokens, heads),
                stride=(cute.sym_int64(), cute.sym_int64(), 1),
                assumed_align=2,
            ),
            fake(
                cutlass.Int64, (cute.sym_int64(),), stride_order=(0,), assumed_align=8
            ),
            fake(
                cutlass.Int32, (cute.sym_int64(),), stride_order=(0,), assumed_align=8
            ),
            *_workspace_fakes(heads),
            kda.make_fake_stream(),
            0,
            0,
            0,
            0,
            True,
            kda.DEFAULT_GATE_LOWER_BOUND * kda.LOG2_E,
            kda.THREADS_PER_CTA,
            gate_type,
            options="--enable-tvm-ffi",
        )


@lru_cache(maxsize=None)
def _compile_chain(device: int):
    import cutlass
    import cutlass.cute as cute
    from flashinfer.kda_kernels import kda_chunked_bt16 as kda

    fake = kda.make_fake_compact_tensor
    heads = cute.sym_int64(divisibility=1)
    slots = cute.sym_int64(divisibility=1)

    def states():
        return cute.runtime.make_fake_tensor(
            cutlass.Float32,
            shape=(slots, heads, kda.DV, kda.DK),
            stride=(cute.sym_int64(divisibility=8), kda.DV * kda.DK, kda.DK, 1),
            assumed_align=16,
        )

    with torch.cuda.device(device):
        # Output rows hold the identity-state scans past the value extent.
        return cute.compile(
            kda.host_chain_dv2,
            _qkv_fake(cute.sym_int64(divisibility=1), heads, kda.DV),
            fake(
                cutlass.Int64, (cute.sym_int64(),), stride_order=(0,), assumed_align=8
            ),
            fake(
                cutlass.Int32, (cute.sym_int64(),), stride_order=(0,), assumed_align=8
            ),
            *_workspace_fakes(heads),
            None,
            states(),
            fake(
                cutlass.BFloat16,
                (1, cute.sym_int64(divisibility=1), heads, kda.DV),
                stride_order=(3, 2, 1, 0),
                assumed_align=16,
            ),
            states(),
            kda.make_fake_stream(),
            0,
            0,
            kda.DEFAULT_SCALE,
            None,
            None,
            None,
            0,
            kda.THREADS_PER_CTA,
            options="--enable-tvm-ffi",
        )


@triton.jit(do_not_specialize=["num_sequences", "total_tokens"])
def _segment_chain_inputs(
    initial_state,
    rows,
    table,
    slot_states,
    boundaries,
    counters,
    num_sequences,
    total_tokens,
    HEADS: tl.constexpr,
    SLOTS: tl.constexpr,
    BLOCK: tl.constexpr,
    COUNTERS: tl.constexpr,
):
    # Per (slot, head): its initial state; program (0, 0) shifts identity rows past E.
    slot = tl.program_id(0)
    head = tl.program_id(1)
    stride = SLOTS + 1
    source = tl.load(table + SLOT_INIT * stride + slot)
    lanes = tl.arange(0, _DIM)
    tile = lanes[:, None] * _DIM + lanes[None, :]
    destination = slot_states + (slot.to(tl.int64) * HEADS + head) * _DIM * _DIM + tile
    if source >= 0:
        base = initial_state + (source.to(tl.int64) * HEADS + head) * _DIM * _DIM
        tl.store(destination, tl.load(base + tile))
    elif source != SLOT_UNUSED:
        identity = (source == SLOT_IDENTITY) & (lanes[:, None] == lanes[None, :])
        tl.store(destination, tl.where(identity, 1.0, 0.0))
    if (slot == 0) & (head == 0):
        identity_slots = tl.load(table + SEQUENCE_SEGMENTS * stride + num_sequences)
        entries = tl.arange(0, BLOCK)
        live = entries <= SLOTS
        row = tl.load(rows + entries, live, 0)
        shift = tl.where(entries <= identity_slots, total_tokens, 0).to(tl.int64)
        tl.store(boundaries + entries, row + shift, live)
        # The finish kernel's per-(segment, head) ready counts and its ticket.
        counts = tl.arange(0, COUNTERS)
        tl.store(counters + counts, 0, counts < SLOTS * HEADS + 1)


@triton.jit
def _combine_rows(
    slot_final,
    segment_states,
    final_state,
    table,
    ready,
    sequence,
    head,
    rows,
    HEADS: tl.constexpr,
    SLOTS: tl.constexpr,
):
    # S_{j+1} = S_j @ Phi_j + Psi_j per value-row block; S_j^T to the fixup in BF16.
    lanes = tl.arange(0, _DIM)
    stride = SLOTS + 1
    tile = rows[:, None] * _DIM + lanes[None, :]
    square = lanes[:, None] * _DIM + lanes[None, :]
    head_offset = head * _DIM * _DIM
    own_slot = tl.load(table + SEQUENCE_SLOT * stride + sequence).to(tl.int64)
    state = tl.load(slot_final + own_slot * HEADS * _DIM * _DIM + head_offset + tile)
    first = tl.load(table + SEQUENCE_SEGMENTS * stride + sequence)
    last = tl.load(table + SEQUENCE_SEGMENTS * stride + sequence + 1)
    for segment in range(first, last):
        segment_base = segment.to(tl.int64) * HEADS * _DIM * _DIM + head_offset
        tl.store(
            segment_states + segment_base + lanes[None, :] * _DIM + rows[:, None],
            state.to(tl.bfloat16),
        )
        tl.debug_barrier()
        tl.atomic_add(ready + segment * HEADS + head, 1, sem="release")
        zero_slot = tl.load(table + SEGMENT_ZERO_SLOT * stride + segment).to(tl.int64)
        transition = tl.load(slot_final + segment_base + square)
        offset = tl.load(
            slot_final + zero_slot * HEADS * _DIM * _DIM + head_offset + tile
        )
        state = tl.dot(state, transition, input_precision="tf32") + offset
    tl.store(
        final_state + sequence.to(tl.int64) * HEADS * _DIM * _DIM + head_offset + tile,
        state,
    )


@triton.jit
def _global_ns(anchor):
    # %globaltimer in ns; ``anchor`` only gives the asm a scalar operand.
    return tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;",
        "=l,l",
        [anchor.to(tl.int64)],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _trap_after(deadline, anchor):
    # A wait past its deadline stops the kernel with an error instead of hanging.
    if _global_ns(anchor) > deadline:
        tl.inline_asm_elementwise(
            "trap;",
            "=r,l",
            [anchor.to(tl.int64)],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _fixup_tile(
    out,
    segment_states,
    table,
    ready,
    num_sequences,
    total_tokens,
    tile_index,
    head,
    HEADS: tl.constexpr,
    SLOTS: tl.constexpr,
    BLOCKS: tl.constexpr,
):
    # O[t] = O_z[t] + O_i[t] @ S_j^T over one 128-token tile of a later segment.
    stride = SLOTS + 1
    segments = tl.load(table + SEQUENCE_SEGMENTS * stride + num_sequences)
    if tile_index < tl.load(table + SEGMENT_TILES * stride + segments):
        segment = 0
        for candidate in range(1, segments):
            if tl.load(table + SEGMENT_TILES * stride + candidate) <= tile_index:
                segment = candidate
        within = (
            tile_index - tl.load(table + SEGMENT_TILES * stride + segment)
        ) * _SEGMENT_TOKENS
        identity_row = tl.load(table + SEGMENT_IDENTITY_ROW * stride + segment)
        count = (
            tl.load(table + SEGMENT_IDENTITY_ROW * stride + segment + 1) - identity_row
        )
        token = tl.load(table + SEGMENT_TOKEN * stride + segment) + within
        identity_row = total_tokens + identity_row + within
        offsets = tl.arange(0, _SEGMENT_TOKENS)
        lanes = tl.arange(0, _DIM)
        live = (offsets < count - within)[:, None]
        row_stride = HEADS * _DIM
        columns = head * _DIM + lanes[None, :]
        identity_out = tl.load(
            out + (identity_row.to(tl.int64) + offsets)[:, None] * row_stride + columns,
            live,
            0.0,
        )
        zero_out = out + (token.to(tl.int64) + offsets)[:, None] * row_stride + columns
        partial = tl.load(zero_out, live, 0.0).to(tl.float32)
        # Wait until every row block of this segment's S_j^T is stored.
        flag = ready + segment * HEADS + head
        deadline = _global_ns(head) + _WAIT_NS
        done = tl.atomic_add(flag, 0, sem="acquire")
        while done < BLOCKS:
            _trap_after(deadline, done)
            done = tl.atomic_add(flag, 0, sem="acquire")
        tl.debug_barrier()
        state_t = tl.load(
            segment_states
            + (segment.to(tl.int64) * HEADS + head) * _DIM * _DIM
            + lanes[:, None] * _DIM
            + lanes[None, :],
            cache_modifier=".cg",
        )
        result = partial + tl.dot(identity_out, state_t)
        tl.store(zero_out, result.to(out.dtype.element_ty), live)


@triton.jit(do_not_specialize=["num_sequences", "total_tokens"])
def _segment_finish(
    slot_final,
    segment_states,
    final_state,
    out,
    table,
    counters,
    num_sequences,
    total_tokens,
    HEADS: tl.constexpr,
    SLOTS: tl.constexpr,
    ROWS: tl.constexpr,
):
    # Arrival tickets, not program ids: combines are claimed before fixups wait on them.
    tl.extra.cuda.gdc_wait()
    blocks: tl.constexpr = _DIM // ROWS
    ready = counters
    program = tl.atomic_add(counters + SLOTS * HEADS, 1, sem="relaxed")
    combines = num_sequences * HEADS * blocks
    if program < combines:
        rows = (program % blocks) * ROWS + tl.arange(0, ROWS)
        _combine_rows(
            slot_final,
            segment_states,
            final_state,
            table,
            ready,
            program // (HEADS * blocks),
            (program // blocks) % HEADS,
            rows,
            HEADS,
            SLOTS,
        )
    else:
        _fixup_tile(
            out,
            segment_states,
            table,
            ready,
            num_sequences,
            total_tokens,
            (program - combines) // HEADS,
            (program - combines) % HEADS,
            HEADS,
            SLOTS,
            blocks,
        )


def cutedsl_kda_segment_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_raw: torch.Tensor,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    lower_bound: float,
    plan: KdaPrefillPlan,
    plan_layer: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scan packed sequences split into segments that run side by side.

    Same contract as ``cutedsl_kda_prefill``, for batches that
    ``kda_segment_scan_splits`` admits. Live lengths may change on replay;
    the plan, refreshed from them, places the segments.

    Returns:
        Packed BF16 output (a view of a buffer twice the token extent) and a
        separate FP32 final state per sequence.
    """
    from cuda.bindings.driver import CUstream
    from flashinfer.kda_kernels import kda_chunked_bt16 as kda

    heads, total_tokens = q.shape[2], q.shape[1]
    sequences = cu_seqlens.numel() - 1
    slots = plan.segment_slots
    if (
        slots == 0
        or plan.heads != heads
        or plan.cu_chunks.numel() != cu_seqlens.numel()
    ):
        raise ValueError("KDA prefill plan has no segment schedule for this batch")
    if initial_state.shape[2:] != (128, 128) or not initial_state.is_contiguous():
        raise ValueError("KDA segment scan requires contiguous 128x128 states")
    device = q.device
    stream = CUstream(torch.cuda.current_stream(device).cuda_stream)
    chunks = (total_tokens + 15) // 16 + sequences - 1
    workspace = torch.empty(
        kda._decomp_ws_bytes(heads, chunks), dtype=torch.uint8, device=device
    )
    scratch = kda._partition_workspace(workspace, heads, chunks)
    factors = (
        scratch["kd"],
        scratch["qd"],
        scratch["w"],
        scratch["qk"],
        scratch["diag"],
    )
    slot_states = torch.empty(
        slots, heads, 128, 128, dtype=torch.float32, device=device
    )
    boundaries = torch.empty(slots + 1, dtype=torch.int64, device=device)
    counters = torch.empty(slots * heads + 1, dtype=torch.int32, device=device)
    # The chain's inputs need only the plan and states: build them beside prep.
    current = torch.cuda.current_stream(device)
    side = _side_stream(device.index)
    side.wait_stream(current)
    with torch.cuda.stream(side):
        _segment_chain_inputs[(slots, heads)](
            initial_state,
            plan.segment_rows,
            plan.segment_table,
            slot_states,
            boundaries,
            counters,
            sequences,
            total_tokens,
            HEADS=heads,
            SLOTS=slots,
            BLOCK=_segment_block(slots),
            COUNTERS=triton.next_power_of_2(slots * heads + 1),
            num_warps=8,
        )
    num_ctas, chunks_per_cta = kda._k1_grid(chunks, heads)
    _compile_prep(device.index, g_raw.dtype)(
        q,
        k,
        g_raw.contiguous(),
        A_log.contiguous(),
        dt_bias.reshape(heads, 128).contiguous(),
        beta_logits,
        cu_seqlens,
        plan.cu_chunks,
        *factors,
        stream,
        num_ctas,
        chunks_per_cta,
        0,
        heads,
        lower_bound * kda.LOG2_E,
    )
    current.wait_stream(side)
    # Identity-state scans write their outputs past the token extent.
    out = torch.empty(1, 2 * total_tokens, heads, 128, dtype=q.dtype, device=device)
    slot_final = torch.empty_like(slot_states)
    _compile_chain(device.index)(
        v,
        boundaries,
        plan.segment_chunks,
        *factors,
        None,
        slot_states,
        out,
        slot_final,
        stream,
        0,
        heads,
        q.shape[-1] ** -0.5,
        None,
        None,
        None,
        0,
    )
    segment_states = torch.empty(
        slots, heads, 128, 128, dtype=torch.bfloat16, device=device
    )
    final_state = torch.empty_like(initial_state)
    tiles = triton.cdiv(total_tokens, SEGMENT_TOKENS) + slots
    _segment_finish[(sequences * heads * (128 // _COMBINE_ROWS) + tiles * heads,)](
        slot_final,
        segment_states,
        final_state,
        out,
        plan.segment_table,
        counters,
        sequences,
        total_tokens,
        HEADS=heads,
        SLOTS=slots,
        ROWS=_COMBINE_ROWS,
        num_warps=4,
        num_stages=1,
        launch_pdl=pdl_enabled(),
    )
    return out[:, :total_tokens], final_state
