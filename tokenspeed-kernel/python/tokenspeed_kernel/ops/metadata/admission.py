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

"""Fused device operations for request and token metadata at admission."""

from collections.abc import Callable
from itertools import accumulate
from typing import NamedTuple

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import CapabilityRequirement, current_platform
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures


def _on_ascend_950() -> bool:
    """Whether this Ascend device is a 950, the only one these leaves serve."""
    return current_platform().is_ascend_950


# Lengths may be the second row of an unbound packet, aligned only for even N.
@triton.jit(do_not_specialize=["N"], do_not_specialize_on_alignment=["Lengths"])
def _reset_request_rows(
    Rows,
    Lengths,
    Valid,
    Ready,
    Stopped,
    Tail,
    Seed,
    N,
    TAIL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = i < N
    row = tl.load(Rows + i, live, 0).to(tl.int64)
    length = tl.load(Lengths + i, live, 0)
    tl.store(Valid + row, length, live)
    tl.store(Ready + row, False, live)
    tl.store(Stopped + row, False, live)
    if Tail is not None:
        for col in range(TAIL):
            tl.store(Tail + row * TAIL + col, -1, live)
        tl.store(Seed + row, True, live)


@register_kernel(
    "metadata",
    "reset_request_rows",
    name="triton_reset_request_rows",
    solution="triton",
    signatures=format_signatures(("rows",), "dense", {torch.int64}),
    capability=CapabilityRequirement(vendors=frozenset({"nvidia"})),
    priority=Priority.PORTABLE,
)
@register_kernel(
    "metadata",
    "reset_request_rows",
    name="ascend_triton_reset_request_rows",
    solution="triton",
    signatures=format_signatures(("rows",), "dense", {torch.int64}),
    capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
    priority=Priority.PORTABLE,
    availability=_on_ascend_950,
)
def ascend_triton_reset_request_rows(rows, lengths, valid, ready, stopped, tail, seed):
    """Reset admitted slots in place, including their optional Engram history.

    Rows and lengths are contiguous scheduler vectors with one entry per slot.
    The state vectors and optional row-major tail belong to the request pool.
    """
    if rows.numel():
        _reset_request_rows[(triton.cdiv(rows.numel(), 32),)](
            rows,
            lengths,
            valid,
            ready,
            stopped,
            tail,
            seed,
            rows.numel(),
            0 if tail is None else tail.shape[1],
            32,
        )


@triton.jit(do_not_specialize=["N"])
def _bind_stop_rows(Packet, Ids, Limits, N, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    slot = tl.load(Packet + r).to(tl.int64)
    tl.store(Limits + slot, tl.load(Packet + N + r))
    c = tl.arange(0, BLOCK)
    value = tl.load(Packet + (2 + c.to(tl.int64)) * N + r, c < WIDTH, -1)
    tl.store(Ids + slot * WIDTH + c, value, c < WIDTH)


@register_kernel(
    "metadata",
    "bind_stop_rows",
    name="triton_bind_stop_rows",
    solution="triton",
    signatures=format_signatures(("token_ids",), "dense", {torch.int32}),
    capability=CapabilityRequirement(vendors=frozenset({"nvidia"})),
    priority=Priority.PORTABLE,
)
@register_kernel(
    "metadata",
    "bind_stop_rows",
    name="ascend_triton_bind_stop_rows",
    solution="triton",
    signatures=format_signatures(("token_ids",), "dense", {torch.int32}),
    capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
    priority=Priority.PORTABLE,
    availability=_on_ascend_950,
)
def ascend_triton_bind_stop_rows(slots, criteria, token_ids, token_limits):
    """Upload changed slot IDs, limits and stop IDs together, returning live slot IDs.

    Each criteria entry is (token limit, stop IDs). The output stop table sets
    every unused column to -1 so a slot can be rebound to a shorter stop list.
    """
    n = len(slots)
    width = token_ids.shape[1]
    host = torch.empty((2 + width, n), dtype=torch.int64, device="cpu", pin_memory=True)
    packet = host.numpy()
    packet[0] = slots
    packet[2:].fill(-1)
    for i, (limit, ids) in enumerate(criteria):
        if len(ids) > width:
            raise ValueError("stop IDs exceed stop table width")
        if not -(2**31) <= limit < 2**31 or any(
            not -(2**31) <= value < 2**31 for value in ids
        ):
            raise OverflowError("stop criteria exceed the int32 device table")
        packet[1, i] = limit
        packet[2 : 2 + len(ids), i] = ids
    data = host.to(token_ids.device, non_blocking=True)
    if n:
        _bind_stop_rows[(n,)](
            data, token_ids, token_limits, n, width, triton.next_power_of_2(width)
        )
    return data[0]


DraftHandoff = Callable[[torch.Tensor, list[int]], torch.Tensor]


class SparseDraftRows(NamedTuple):
    """Chain probabilities and token IDs [pool, steps, K], with per-node
    step and lane indices [pool, steps + 1] including the anchor.
    """

    probs: torch.Tensor
    ids: torch.Tensor
    slot: torch.Tensor
    pos: torch.Tensor


DraftProposals = (
    torch.Tensor
    | SparseDraftRows
    | Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    | None
)

_HANDOFF_SIGNATURES = format_signatures("window", "dense", {torch.int32, torch.int64})


def invalid_draft_rows(
    slots: torch.Tensor,
    candidates: torch.Tensor,
    samples: torch.Tensor,
    proposals: DraftProposals,
    *,
    vocab: int,
    start: int,
) -> torch.Tensor:
    """Check recorded draws without consuming them, for export and handoff.

    Args:
        slots: Request pool indices in batch order.
        candidates: Target token IDs by batch row and proposal step.
        samples: Recorded draws by pool slot and step.
        proposals: Dense rows, sparse rows, a verifier's mass lookup, or
            None for deterministic point proposals.
        vocab: Global target vocabulary size.
        start: First token ID owned by a dense shard.

    Returns:
        One failure bit per batch row. Each dense shard checks its own columns.
    """
    valid = (candidates >= 0) & (candidates < vocab)
    valid &= candidates == samples.index_select(0, slots)
    if proposals is None:
        return ~valid.all(dim=1)
    if callable(proposals):
        mass = proposals(slots, candidates)
        valid &= (mass > 0) & (mass <= 1)
    else:
        steps = torch.arange(candidates.shape[1], device=candidates.device)
        if isinstance(proposals, SparseDraftRows):
            lanes = proposals.pos[slots, 1:].long()
            safe = lanes.clamp(0, proposals.probs.shape[2] - 1)
            index = (slots[:, None], steps, safe)
            valid &= (proposals.slot[slots, 1:] == steps) & (safe == lanes)
            valid &= proposals.ids[index] == candidates
            mass = proposals.probs[index]
            valid &= (mass > 0) & (mass <= 1)
        else:
            columns = proposals.shape[-1]
            local = candidates.long() - start
            mass = proposals[slots[:, None], steps, local.clamp(0, columns - 1)]
            has_mass = (mass > 0) & (mass <= 1)
            if columns != vocab:
                has_mass |= (local < 0) | (local >= columns)
            valid &= has_mass
    return ~valid.all(dim=1)


@register_kernel(
    "metadata",
    "prepare_draft_handoff",
    name="torch_prepare_draft_handoff",
    solution="torch",
    signatures=_HANDOFF_SIGNATURES,
    priority=Priority.REFERENCE,
)
def torch_prepare_draft_handoff(
    window, samples, proposals, ready, stopped, vocab, start
) -> DraftHandoff:
    """Bind the tensor implementation for the same explicit chain operation."""
    device = window.device

    def consume(slots: torch.Tensor, anchors: list[int]) -> torch.Tensor:
        _check_handoff_slots(slots, anchors, device)
        # Select on the host so a mixed batch never needs a device nonzero.
        explicit = [(i, token) for i, token in enumerate(anchors) if token != -1]
        failures = torch.zeros_like(slots, dtype=torch.bool)
        if not explicit:
            return failures
        packet = torch.tensor(
            explicit, dtype=torch.int32, device="cpu", pin_memory=device.type != "cpu"
        )
        rows, ids = packet.to(device, non_blocking=True).unbind(1)
        # index_fill_ requires int64 even when the caller supplied int32 slots.
        selected = slots.index_select(0, rows).long()
        original = window.index_select(0, selected)
        bad = ~ready.index_select(0, selected) | (ids != original[:, 0])
        bad |= invalid_draft_rows(
            selected, original[:, 1:], samples, proposals, vocab=vocab, start=start
        )
        failures[rows] = bad & ~stopped.index_select(0, selected)
        samples.index_fill_(0, selected, -2)
        window[selected, 0] = ids.to(window.dtype)
        ready.index_fill_(0, selected, False)
        return failures

    return consume


def _check_handoff_slots(slots, anchors, device):
    if slots.shape != (len(anchors),) or slots.dtype not in (torch.int32, torch.int64):
        raise ValueError("Draft handoff needs one integer slot per anchor")
    if slots.device != device:
        raise ValueError("Draft handoff tensors must share a device")


class _DraftView(NamedTuple):
    """Pass strides and sliced tensor addresses without specializing on them."""

    data: torch.Tensor
    strides: tuple[int, ...]
    __triton_do_not_specialize__ = ("data", "strides")


@triton.jit
def _row(view, slot):
    return view.data + slot * view.strides[0]


@triton.jit
def _proposal_ptr(view, slot, step, column):
    return _row(view, slot) + step * view.strides[1] + column * view.strides[2]


@triton.jit(do_not_specialize=["pool_size", "vocab", "start", "columns"])
def _consume_draft_handoff(
    Slots,
    Anchors,
    Window,
    Samples,
    Probs,
    SparseIds,
    SparseSlot,
    SparsePos,
    Ready,
    Stopped,
    Invalid,
    pool_size,
    vocab,
    start,
    columns,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    anchor = tl.load(Anchors + row)
    if anchor == -1:
        tl.store(Invalid + row, False)
        return
    slot = tl.load(_row(Slots, row)).to(tl.int64)
    if (slot < 0) | (slot >= pool_size):
        tl.store(Invalid + row, True)
        return
    token_base = _row(Window, slot)
    step = tl.arange(0, BLOCK).to(tl.int64)
    live = step < WIDTH - 1
    draws = _row(Samples, slot) + step * Samples.strides[1]
    token = tl.load(token_base + (step + 1) * Window.strides[1], live, 0)
    sampled = tl.load(draws, live, -1)
    valid = (token >= 0) & (token < vocab) & (token == sampled)
    if Probs is not None:
        if SparseIds is not None:
            owner = tl.load(
                _row(SparseSlot, slot) + (step + 1) * SparseSlot.strides[1], live, -1
            )
            lane = tl.load(
                _row(SparsePos, slot) + (step + 1) * SparsePos.strides[1], live, -1
            ).to(tl.int64)
            owned = (owner == step) & (lane >= 0) & (lane < columns)
            column = tl.where(owned, lane, 0)
            recorded = tl.load(
                _proposal_ptr(SparseIds, slot, step, column), live & owned, -1
            )
            valid &= owned & (recorded == token)
        else:
            # Only the owning vocabulary shard checks a dense probability.
            local = token.to(tl.int64) - start
            owned = (local >= 0) & (local < columns)
            column = tl.where(owned, local, 0)
        mass = tl.load(_proposal_ptr(Probs, slot, step, column), live & owned, 1.0)
        valid &= (mass > 0.0) & (mass <= 1.0)
    bad = tl.max((live & ~valid).to(tl.int32), 0) != 0
    bad |= (anchor != tl.load(token_base)) | ~tl.load(_row(Ready, slot))
    tl.store(Invalid + row, bad & ~tl.load(_row(Stopped, slot)))
    tl.store(draws, -2, live)
    tl.store(token_base, anchor)
    tl.store(_row(Ready, slot), False)


@register_kernel(
    "metadata",
    "prepare_draft_handoff",
    name="triton_prepare_draft_handoff",
    solution="triton",
    signatures=_HANDOFF_SIGNATURES,
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    priority=Priority.PORTABLE,
)
def triton_prepare_draft_handoff(
    window, samples, proposals, ready, stopped, vocab, start
) -> DraftHandoff:
    """Bind the existing slot tables once. Only slots and anchors vary per call."""
    pool, width = window.shape
    device = window.device
    sparse = isinstance(proposals, SparseDraftRows)
    probs = proposals.probs if sparse else proposals

    def view(t):
        return _DraftView(t, t.stride())

    tables = (
        view(window),
        view(samples),
        view(probs) if probs is not None else None,
        view(proposals.ids) if sparse else None,
        view(proposals.slot) if sparse else None,
        view(proposals.pos) if sparse else None,
        view(ready),
        view(stopped),
    )
    columns = probs.shape[2] if probs is not None else 0
    block = triton.next_power_of_2(max(1, width - 1))

    def consume(slots: torch.Tensor, anchors: list[int]) -> torch.Tensor:
        _check_handoff_slots(slots, anchors, device)
        invalid = torch.empty_like(slots, dtype=torch.bool)
        if not slots.numel():
            return invalid
        host = torch.tensor(anchors, dtype=torch.int32, device="cpu", pin_memory=True)
        _consume_draft_handoff[(slots.numel(),)](
            view(slots),
            host.to(device, non_blocking=True),
            *tables,
            invalid,
            pool,
            vocab,
            start,
            columns,
            width,
            block,
            num_warps=1,
        )
        return invalid

    return consume


@triton.jit(
    do_not_specialize=[
        "N",
        "EXTENDS",
        "TOKENS",
        "CAP",
        "REQCAP",
        "LEN_CAP",
        "CHANGED",
        "PROMPT_COUNT",
    ],
    # The token IDs follow the per-batch metadata words in the packet.
    do_not_specialize_on_alignment=["InputPair"],
)
def _prefill_input_rows(
    Packet,
    RowSlots,
    Lengths,
    Valid,
    Prefixes,
    ExtendLengths,
    Prompts,
    LastRows,
    Positions,
    Seqs,
    Ids,
    Mrope,
    Writable,
    InputPair,
    PromptIds,
    Shifted,
    PROMPT_COUNT,
    Ready,
    Stopped,
    Tail,
    Seed,
    StopIds,
    Limits,
    CHANGED,
    TAIL: tl.constexpr,
    STOP_WIDTH: tl.constexpr,
    N,
    EXTENDS,
    TOKENS,
    CAP,
    REQCAP,
    LEN_CAP,
    PAD_SLOT: tl.constexpr,
    EXEC_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Work is tiled over each request. The last program row also initializes
    # padding; active rows and padded destinations occupy disjoint ranges.
    lane = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    step = tl.num_programs(1).to(tl.int64) * BLOCK
    packet_stride = N.to(tl.int64)
    slot_stride = REQCAP.to(tl.int64)
    for r in range(
        tl.program_id(0).to(tl.int64), packet_stride + 1, tl.num_programs(0)
    ):
        if r < N:
            end = tl.load(Packet + r)
            start = tl.load(Packet + r - 1, r > 0, 0)
            slot = tl.load(Packet + N + r)
            prefix = tl.load(Packet + 4 * packet_stride + r, r < EXTENDS, 0)
            if Ready is not None:
                # Other tiles of this extend use the host prefix directly:
                # no tile consumes a value a sibling is about to overwrite.
                valid = tl.where(
                    r < EXTENDS, prefix, tl.load(Valid + slot, r >= EXTENDS, 0)
                )
            else:
                valid = tl.load(Valid + slot)
            base = tl.where(r < EXTENDS, prefix, valid).to(tl.int64)
            if tl.program_id(1) == 0:
                if Ready is not None:
                    if r < EXTENDS:
                        tl.store(Valid + slot, prefix)
                        tl.store(Ready + slot, False)
                        tl.store(Stopped + slot, False)
                        if Tail is not None:
                            for c in tl.static_range(TAIL):
                                tl.store(Tail + slot * TAIL + c, -1)
                            tl.store(Seed + slot, True)
                    if r < CHANGED:
                        stop_packet = Packet + 6 * packet_stride
                        changed_slot = tl.load(stop_packet + r)
                        tl.store(
                            Limits + changed_slot, tl.load(stop_packet + CHANGED + r)
                        )
                        c = tl.arange(0, triton.next_power_of_2(STOP_WIDTH))
                        value = tl.load(
                            stop_packet + (2 + c.to(tl.int64)) * CHANGED + r,
                            c < STOP_WIDTH,
                            -1,
                        )
                        tl.store(
                            StopIds + changed_slot * STOP_WIDTH + c,
                            value,
                            c < STOP_WIDTH,
                        )
                tl.store(Seqs + r, valid + end - start)
                if LastRows is not None:
                    tl.store(LastRows + r, end - 1)
                tl.store(Lengths + r, end - start)
                tl.store(Writable + r, slot)
                tl.store(RowSlots + 2 * slot_stride + r, slot)
                tl.store(RowSlots + REQCAP + r, tl.load(Packet + 2 * packet_stride + r))
                tl.store(RowSlots + r, tl.load(Packet + 3 * packet_stride + r))
                tl.store(Prefixes + r, prefix, r < EXTENDS)
                tl.store(ExtendLengths + r, end - start, r < EXTENDS)
                prompt = tl.load(Packet + 5 * packet_stride + r, r < EXTENDS, 0)
                tl.store(Prompts + r, prompt, r < EXTENDS)
            for token_offset in range(0, end - start, step):
                local = token_offset + lane
                if InputPair is not None:
                    if r < EXTENDS:
                        idx = start.to(tl.int64) + local
                        live = local < end - start
                        tl.store(
                            PromptIds + idx, tl.load(InputPair + idx, live, 0), live
                        )
                        tl.store(
                            Shifted + idx,
                            tl.load(InputPair + PROMPT_COUNT + idx, live, 0),
                            live,
                        )
                tl.store(
                    Positions + start.to(tl.int64) + local,
                    base + local,
                    local < end - start,
                )
        else:
            for off in range(0, CAP - TOKENS, step):
                i = TOKENS + off + lane
                live = i < CAP
                tl.store(Ids + i, 1, live)
                tl.store(Positions + i, 0, live)
                for c in tl.static_range(3):
                    tl.store(Mrope + c * CAP.to(tl.int64) + i, 0, live)
            for off in range(0, REQCAP - N, step):
                j = N + off + lane
                live = j < REQCAP
                tl.store(RowSlots + 2 * slot_stride + j, 0, live)
                tl.store(RowSlots + REQCAP + j, EXEC_PAD, live)
                tl.store(Writable + j, PAD_SLOT, live)
                tl.store(Seqs + j, 1, live)
            for off in range(0, LEN_CAP - N, step):
                j = N + off + lane
                tl.store(Lengths + j, 0, j < LEN_CAP)


@register_kernel(
    "metadata",
    "prefill_input_rows",
    name="triton_prefill_input_rows",
    solution="triton",
    signatures=format_signatures(("positions",), "dense", {torch.int64}),
    capability=CapabilityRequirement(vendors=frozenset({"nvidia"})),
    priority=Priority.PORTABLE,
)
@register_kernel(
    "metadata",
    "prefill_input_rows",
    name="ascend_triton_prefill_input_rows",
    solution="triton",
    signatures=format_signatures(("positions",), "dense", {torch.int64}),
    capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
    priority=Priority.PORTABLE,
    availability=_on_ascend_950,
)
def ascend_triton_prefill_input_rows(
    counts,
    request_slots,
    execution_slots,
    fresh_slots,
    prefixes,
    prompts,
    row_slots,
    lengths,
    valid,
    prefix_out,
    extends_out,
    prompt_out,
    last_rows,
    positions,
    seqs,
    ids,
    mrope,
    writable,
    tokens,
    pad_slot,
    execution_pad,
    *,
    admission=None,
    token_ids=None,
):
    """Stage a packed extend/mixed batch and refresh all active and padding rows.

    Host sequences describe the scheduler's request order. Prefixes and prompts
    cover the leading extends. Trailing decode rows read their committed length.
    The fresh execution-slot prefix is densely packed. All other destination
    input buffers keep their addresses. Optional last_rows receives each request's
    final packed token index for logits selection. Active IDs and MRoPE stay intact.
    """
    n = len(counts)
    num_extends = len(prefixes)
    if not (
        0 < num_extends <= n
        and len(prompts) == num_extends
        and len(request_slots) == len(execution_slots) == n
        and len(fresh_slots) <= n
    ):
        raise ValueError("inconsistent prefill request spans")
    changed = len(admission.stops) if admission is not None else 0
    width = admission.stop_ids.shape[1] if admission is not None else 0
    metadata_words = 6 * n + changed * (2 + width)
    prompt_count = 0 if token_ids is None else len(token_ids.prompt)
    if token_ids is not None and (
        prompt_count != sum(counts[:num_extends])
        or len(token_ids.shifted) != prompt_count
    ):
        raise ValueError("packed token IDs must cover every extend row")
    # Two int32 token arrays use exactly prompt_count int64 storage words.
    host = torch.empty(
        metadata_words + prompt_count, dtype=torch.int64, device="cpu", pin_memory=True
    )
    packet = host[: 6 * n].numpy().reshape(6, n)
    if changed:
        stop = host[6 * n : metadata_words].numpy().reshape(2 + width, changed)
        stop[2:].fill(-1)
        for column, (slot, limit, ids_to_stop) in enumerate(admission.stops):
            if len(ids_to_stop) > width:
                raise ValueError("stop list exceeds slot capacity")
            if not -(2**31) <= limit < 2**31 or any(
                not -(2**31) <= value < 2**31 for value in ids_to_stop
            ):
                raise OverflowError("stop criteria exceed the int32 device table")
            stop[0, column], stop[1, column] = slot, limit
            stop[2 : 2 + len(ids_to_stop), column] = ids_to_stop
    packet[0] = list(accumulate(counts))
    packet[1] = request_slots
    packet[2] = execution_slots
    packet[3].fill(0)
    packet[3, : len(fresh_slots)] = fresh_slots
    packet[4, :num_extends] = prefixes
    packet[5, :num_extends] = prompts
    if token_ids is not None:
        pair = host[metadata_words:].view(torch.int32).numpy().reshape(2, prompt_count)
        pair[0] = token_ids.prompt
        pair[1] = token_ids.shifted
    device_packet = host.to(positions.device, non_blocking=True)
    block = 256
    work = max(max(counts), positions.numel() - tokens, lengths.numel() - n)
    cores = max(1, current_platform().sm_count)
    row_programs = min(n + 1, cores)
    tiles = max(1, min(triton.cdiv(work, block), cores // row_programs))
    _prefill_input_rows[(row_programs, tiles)](
        device_packet,
        row_slots,
        lengths,
        valid,
        prefix_out,
        extends_out,
        prompt_out,
        last_rows,
        positions,
        seqs,
        ids,
        mrope,
        writable,
        None if token_ids is None else device_packet[metadata_words:].view(torch.int32),
        None if token_ids is None else token_ids.out,
        None if token_ids is None else token_ids.shifted_out,
        prompt_count,
        None if admission is None else admission.ready,
        None if admission is None else admission.stopped,
        None if admission is None else admission.tail,
        None if admission is None else admission.seed,
        None if admission is None else admission.stop_ids,
        None if admission is None else admission.limits,
        changed,
        0 if admission is None or admission.tail is None else admission.tail.shape[1],
        width,
        n,
        num_extends,
        tokens,
        positions.numel(),
        row_slots.shape[1],
        lengths.numel(),
        pad_slot,
        execution_pad,
        block,
    )
    return device_packet[6 * n : 6 * n + changed] if changed else None
