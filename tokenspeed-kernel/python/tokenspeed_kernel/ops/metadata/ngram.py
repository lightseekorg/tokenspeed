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

from dataclasses import dataclass

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.warmup import kernel_launcher, register_triton_warmup


@dataclass(frozen=True)
class NGramHashParams:
    """Borrowed immutable hash constants; no request state or owned buffers.

    Every ``token_map`` value times every multiplier must fit in int64. The
    rolling XOR then stays non-negative, so this reference's signed remainder
    equals the kernels' unsigned one.
    """

    token_map: torch.Tensor
    primes: torch.Tensor
    reciprocals: torch.Tensor
    offsets: torch.Tensor
    multipliers: torch.Tensor
    pad_id: int

    def hash(self, ids: torch.Tensor, previous: torch.Tensor, mask: torch.Tensor):
        """Reference hash for initialization and CPU execution."""
        raw = torch.cat((ids.unsqueeze(-1), previous), dim=-1).long()
        dead = raw == -1
        dead[..., 0] |= ~mask
        mapped = self.token_map[raw.masked_fill(dead, 0)]
        tokens = mapped.masked_fill(dead.long().cumsum(-1) > 0, self.pad_id)
        products = tokens.unsqueeze(-2) * self.multipliers
        rolling, hashes = products[..., 0], []
        for shift in range(1, 4):
            rolling = torch.bitwise_xor(rolling, products[..., shift])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, shift - 1])
        return torch.cat(hashes, dim=-1) + self.offsets


def engram_hash_reciprocals(primes: torch.Tensor) -> torch.Tensor:
    """Build exact uint64 division reciprocals once at initialization.

    Stored as int64 bit patterns for ordinary model-buffer/device handling.
    This initialization helper reads constants on the host; never call it in
    a forward or a captured graph.
    """
    values = primes.flatten().tolist()
    if any(p < 2 for p in values):
        raise ValueError("Engram moduli must be at least two")
    reciprocals = [(1 << 64) // p for p in values]
    return torch.tensor(
        [v if v < (1 << 63) else v - (1 << 64) for v in reciprocals],
        dtype=torch.int64,
        device=primes.device,
    ).reshape(primes.shape)


@triton.jit
def _engram_remainder(value, prime, reciprocal):
    # reciprocal = floor(2**64 / prime). The high product underestimates the
    # quotient by at most one, so one subtraction corrects the remainder.
    # This is exact over uint64; no floating-point reciprocal or approximation.
    quotient = tl.umulhi(value.to(tl.uint64), reciprocal.to(tl.uint64))
    remainder = value - quotient * prime
    return tl.where(remainder >= prime, remainder - prime, remainder)


@triton.jit
def _engram_hash_values(
    current,
    previous,
    live,
    token_map,
    primes,
    reciprocals,
    offsets,
    multipliers,
    layer,
    NATIVE_REMAINDER: tl.constexpr,
    heads: tl.constexpr,
    pad_id: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    head = tl.arange(0, COLS)
    blocked = (current == -1) | ~live
    token = tl.load(token_map + current, ~blocked, other=pad_id).to(tl.uint64)
    rolling = token * tl.load(multipliers + layer * 4).to(tl.uint64)
    value = tl.full((ROWS, COLS), 0, tl.uint64)
    for shift in tl.static_range(1, 4):
        raw = previous[shift - 1]
        blocked = blocked | (raw == -1)
        token = tl.load(token_map + raw, ~blocked, other=pad_id).to(tl.uint64)
        rolling = rolling ^ (
            token * tl.load(multipliers + layer * 4 + shift).to(tl.uint64)
        )
        value = tl.where((head[None, :] // heads) == shift - 1, rolling[:, None], value)
    column = layer * 3 * heads + head
    prime = tl.load(primes + column, head < 3 * heads, other=1).to(tl.uint64)
    offset = tl.load(offsets + column, head < 3 * heads, other=0).to(tl.uint64)
    if NATIVE_REMAINDER:
        # Triton-Ascend cannot lower the uint64 high multiply used on GPUs.
        remainder = value % prime[None, :]
    else:
        reciprocal = tl.load(reciprocals + column, head < 3 * heads, other=0)
        remainder = _engram_remainder(value, prime[None, :], reciprocal[None, :])
    return remainder + offset[None, :]


@triton.jit
def _ngram_prefix(
    snapshots,
    positions,
    reset,
    slots,
    cache_lengths,
    tail,
    needs_seed,
    request,
    column,
    live,
    vocab: tl.constexpr,
):
    slot = tl.load(slots + request, live, other=0)
    seed = (tl.load(reset + request, live, other=0) != 0) | (
        tl.load(needs_seed + slot, live, other=False) != 0
    )
    delta = tl.load(cache_lengths + slot, live, other=0).to(tl.int64) - tl.load(
        positions + request, live, other=0
    )
    tl.device_assert(
        ~live | ~seed | ((delta >= 0) & (delta <= 1)),
        "Engram seed snapshot does not cover the accepted input frontier",
    )
    source_col = tl.minimum(tl.maximum(column + 1 - delta, 0), 3)
    initial = tl.load(snapshots + request * 4 + source_col, live & seed, other=-1)
    accepted = tl.load(tail + slot * 3 + column, live & ~seed, other=-1)
    value = tl.where(seed, initial, accepted)
    return tl.where(live & (value >= 0) & (value < vocab), value, -1)


@triton.jit
def _ngram_predecessor(
    ids,
    future_inputs,
    future_stride0,
    snapshots,
    positions,
    reset,
    slots,
    cache_lengths,
    tail,
    needs_seed,
    rows,
    request,
    local_row,
    slot,
    live,
    distance: tl.constexpr,
    vocab: tl.constexpr,
    check_history,
):
    from_batch = live & (local_row >= distance)
    if future_inputs is not None:
        current = tl.load(
            future_inputs + slot * future_stride0 + local_row - distance,
            from_batch,
            other=-1,
        ).to(tl.int64)
    else:
        current = tl.load(ids + rows - distance, from_batch, other=-1).to(tl.int64)
    # Most programs in a long packed run need no request history. Skip its
    # pointer chasing and seed checks when every live row has this predecessor.
    if (check_history == 0) | (tl.sum((live & ~from_batch).to(tl.int32), 0) > 0):
        prefix = _ngram_prefix(
            snapshots,
            positions,
            reset,
            slots,
            cache_lengths,
            tail,
            needs_seed,
            request,
            tl.minimum(tl.maximum(distance - local_row - 1, 0), 2),
            live & ~from_batch,
            vocab,
        )
        value = tl.where(from_batch, current, prefix)
    else:
        value = current
    return tl.where(live & (value >= 0) & (value < vocab), value, -1)


# The seed views (snapshots, positions, reset, ends) start at batch-dependent
# offsets of one buffer, so their alignment must not select a compilation.
_SEED_VIEWS = [
    "snapshots",
    "positions",
    "reset",
    "ends",
    "future_inputs",
    "bounded_ids",
]
_BATCH_SCALARS = [
    "total",
    "capacity",
    "bs",
    "uniform_length",
    "check_history",
    "future_stride0",
]


@triton.jit(
    do_not_specialize=_BATCH_SCALARS,
    do_not_specialize_on_alignment=_SEED_VIEWS,
)
def _prepare_ngram_hash(
    snapshots,
    positions,
    reset,
    slots,
    cache_lengths,
    ends,
    tail,
    needs_seed,
    ids,
    future_inputs,
    future_stride0,
    bounded_ids,
    previous,
    token_mask,
    prefix,
    hashes,
    token_map,
    primes,
    reciprocals,
    offsets,
    multipliers,
    total,
    capacity,
    bs,
    uniform_length,
    check_history,
    NATIVE_REMAINDER: tl.constexpr,
    vocab: tl.constexpr,
    layers: tl.constexpr,
    heads: tl.constexpr,
    pad_id: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    layer = tl.program_id(1)
    live = rows < total
    # Uniform request lengths index directly; ragged batches binary-search the
    # request ends. A runtime branch, so batch shape never selects a compile.
    if uniform_length > 0:
        # Both branches must yield an int32 request and an int64 start.
        request = (rows // uniform_length).to(tl.int32)
        start = request.to(tl.int64) * uniform_length
    else:
        lo = tl.full((ROWS,), 0, tl.int32)
        hi = tl.full((ROWS,), bs, tl.int32)
        while tl.sum((lo < hi).to(tl.int32), 0) > 0:
            mid = (lo + hi) // 2
            end = tl.load(ends + mid, (lo < hi) & live, other=0)
            right = live & (rows >= end)
            lo = tl.where((lo < hi) & right, mid + 1, lo)
            hi = tl.where((lo < hi) & ~right, mid, hi)
        request = lo
        start = tl.load(ends + request - 1, live & (request > 0), other=0).to(tl.int64)
    local_row = rows - start
    if future_inputs is not None:
        slot = tl.load(slots + request, live, other=0).to(tl.int64)
        raw = tl.load(
            future_inputs + slot * future_stride0 + local_row, live, other=-1
        ).to(tl.int64)
    else:
        slot = tl.full((ROWS,), 0, tl.int64)
        raw = tl.load(ids + rows, live, other=-1).to(tl.int64)
    valid = live & (raw >= 0) & (raw < vocab)
    lookbacks = ()
    for distance in tl.static_range(1, 4):
        value = _ngram_predecessor(
            ids,
            future_inputs,
            future_stride0,
            snapshots,
            positions,
            reset,
            slots,
            cache_lengths,
            tail,
            needs_seed,
            rows,
            request,
            local_row,
            slot,
            live,
            distance,
            vocab,
            check_history,
        )
        lookbacks += (value,)
        if layer == 0:
            tl.store(previous + rows * 3 + distance - 1, value, rows < capacity)
            tl.store(
                prefix + request * 3 + distance - 1, value, live & (local_row == 0)
            )
    result = _engram_hash_values(
        raw,
        lookbacks,
        valid,
        token_map,
        primes,
        reciprocals,
        offsets,
        multipliers,
        layer,
        NATIVE_REMAINDER,
        heads,
        pad_id,
        ROWS,
        COLS,
    )
    head = tl.arange(0, COLS)
    tl.store(
        hashes + (rows[:, None] * layers + layer) * 3 * heads + head[None, :],
        result,
        (rows[:, None] < capacity) & (head[None, :] < 3 * heads),
    )
    if layer == 0:
        if bounded_ids is not None:
            tl.store(
                bounded_ids + rows, tl.minimum(tl.maximum(raw, 0), vocab - 1), live
            )
        tl.store(token_mask + rows, valid, rows < capacity)
        # Nonempty requests reuse the first token's lookbacks above. Only empty
        # requests need a separate prefix read for a later zero-accept commit.
        if tl.program_id(0) * ROWS < bs:
            end = tl.load(ends + rows, rows < bs, other=0)
            request_start = tl.load(ends + rows - 1, (rows < bs) & (rows > 0), other=0)
            empty = (rows < bs) & (end == request_start)
            if tl.sum(empty.to(tl.int32), 0) > 0:
                for col in tl.static_range(3):
                    value = _ngram_prefix(
                        snapshots,
                        positions,
                        reset,
                        slots,
                        cache_lengths,
                        tail,
                        needs_seed,
                        rows,
                        col,
                        empty,
                        vocab,
                    )
                    tl.store(prefix + rows * 3 + col, value, empty)


def prepare_ngram_inputs(
    snapshots: torch.Tensor,
    positions: torch.Tensor,
    reset: torch.Tensor,
    slots: torch.Tensor,
    cache_lengths: torch.Tensor,
    request_ends: torch.Tensor,
    tail: torch.Tensor,
    needs_seed: torch.Tensor,
    ids: torch.Tensor,
    previous: torch.Tensor,
    token_mask: torch.Tensor,
    prefix: torch.Tensor,
    hashes: torch.Tensor,
    total: int,
    vocab_size: int,
    uniform_length: int,
    hash_params: NGramHashParams,
    *,
    bounded_ids: torch.Tensor | None = None,
    future_inputs: torch.Tensor | None = None,
) -> None:
    """Resolve raw lookbacks, token masks and hashes in one read-only pass.

    Args:
        snapshots: ``[requests, 4]`` current token then newest-first history.
        positions: ``[requests]`` frontier positions of ``snapshots``.
        reset: ``[requests]`` reseed flags; reseeded slots require a 0 or 1
            token frontier delta against ``cache_lengths``.
        slots: ``[requests]`` request-pool slot indices.
        cache_lengths: Pool-indexed accepted cache lengths.
        request_ends: ``[requests]`` cumulative packed input lengths.
        tail: Pool-indexed accepted history, read-only here.
        needs_seed: Pool-indexed seed flags, read-only here.
        ids: Packed raw token IDs when ``future_inputs`` is ``None``.
        previous: ``[capacity, 3]`` caller-owned lookback output buffer.
        token_mask: ``[capacity]`` caller-owned valid-token mask buffer.
        prefix: ``[requests, 3]`` resolved starting history for commit.
        hashes: ``[capacity, layers, 3 * heads]`` output hash buffer.
        total: Active token count; rows after ``total`` are dead padding.
        vocab_size: Input vocabulary size for validity and clamping.
        uniform_length: Positive uniform request length for direct indexing,
            or ``0`` for ragged indexing.
        hash_params: Precomputed Engram hash tables and constants.
        bounded_ids: Optional ``[total]`` contiguous destination for clamped
            model token IDs.
        future_inputs: Optional ``[pool, width]`` contiguous raw decode IDs
            per request slot, fusing the decode gather and clamp into
            ``bounded_ids`` without aliasing ``ids``.
    """
    if future_inputs is not None:
        if (
            future_inputs.ndim != 2
            or future_inputs.stride(1) != 1
            or future_inputs.device != ids.device
            or uniform_length <= 0
            or uniform_length > future_inputs.shape[1]
            or total != slots.numel() * uniform_length
        ):
            raise ValueError(
                "fused future_inputs requires uniform decode rows matching "
                "contiguous [pool, width] storage"
            )
        if bounded_ids is None:
            raise ValueError("fused future_inputs requires bounded_ids destination")
    limit = (
        previous.shape[0]
        if future_inputs is not None
        else min(ids.numel(), previous.shape[0])
    )
    if not 0 <= total <= limit:
        raise ValueError("live Engram rows must fit the input and output buffers")
    source_dtype = future_inputs.dtype if future_inputs is not None else ids.dtype
    if bounded_ids is not None and (
        bounded_ids.shape != (total,)
        or bounded_ids.device != ids.device
        or bounded_ids.dtype != source_dtype
        or not bounded_ids.is_contiguous()
        or (
            total
            and future_inputs is None
            and bounded_ids.untyped_storage().data_ptr()
            == ids.untyped_storage().data_ptr()
        )
        or (
            total
            and future_inputs is not None
            and bounded_ids.untyped_storage().data_ptr()
            == future_inputs.untyped_storage().data_ptr()
        )
    ):
        raise ValueError("bounded model IDs require a separate contiguous output")
    bs = slots.numel()
    if ids.device.type not in ("cuda", "npu"):
        seed = reset.bool() | needs_seed[slots]
        delta = cache_lengths[slots] - positions
        covered = (~seed | ((delta >= 0) & (delta <= 1))).all()
        torch._assert_async(
            covered,
            "Engram seed snapshot does not cover the accepted input frontier",
        )
        distances = torch.arange(1, 4, device=ids.device)
        columns = (distances - delta[:, None]).clamp(0, 3)
        prefix.copy_(
            torch.where(seed[:, None], snapshots.gather(1, columns), tail[slots])
        )
        prefix.masked_fill_((prefix < 0) | (prefix >= vocab_size), -1)
        source_ids = (
            future_inputs.index_select(0, slots)[:, :uniform_length].reshape(-1)
            if future_inputs is not None
            else ids
        )
        rows = torch.arange(total, device=ids.device)
        requests = torch.searchsorted(request_ends, rows, right=True)
        starts = torch.cat((request_ends.new_zeros(1), request_ends[:-1]))
        local = rows - starts[requests]
        columns = (distances - local[:, None] - 1).clamp(0, 2)
        values = torch.where(
            local[:, None] >= distances,
            source_ids[(rows[:, None] - distances).clamp_min(0)],
            prefix[requests].gather(1, columns),
        )
        values.masked_fill_((values < 0) | (values >= vocab_size), -1)
        previous[:total].copy_(values)
        token_mask[:total].copy_(
            (source_ids[:total] >= 0) & (source_ids[:total] < vocab_size)
        )
        previous[total:].fill_(-1)
        token_mask[total:].zero_()
        if bounded_ids is not None:
            bounded_ids.copy_(source_ids[:total].clamp(0, vocab_size - 1))
        hash_ids = source_ids[: previous.shape[0]]
        if hash_ids.numel() < previous.shape[0]:
            hash_ids = torch.nn.functional.pad(
                hash_ids, (0, previous.shape[0] - hash_ids.numel()), value=-1
            )
        hashes.copy_(hash_params.hash(hash_ids, previous, token_mask))
        return
    capacity = previous.shape[0]
    if max(capacity, bs) == 0:
        return
    layers, _, heads = hash_params.primes.shape
    # Small tiles minimize latency; larger runs amortize programs and skip
    # history reads once all predecessors are inside the packed input.
    rows = 4 if capacity <= 512 else 8 if capacity <= 2048 else 16
    kernel_launcher(
        _prepare_ngram_hash, (triton.cdiv(max(capacity, bs), rows), layers)
    )(
        snapshots,
        positions,
        reset,
        slots,
        cache_lengths,
        request_ends,
        tail,
        needs_seed,
        ids,
        future_inputs,
        0 if future_inputs is None else future_inputs.stride(0),
        bounded_ids,
        previous,
        token_mask,
        prefix,
        hashes,
        hash_params.token_map,
        hash_params.primes,
        hash_params.reciprocals,
        hash_params.offsets,
        hash_params.multipliers,
        total,
        capacity,
        bs,
        uniform_length,
        int(capacity > 2048),
        ids.device.type == "npu",
        vocab_size,
        layers,
        heads,
        hash_params.pad_id,
        rows,
        triton.next_power_of_2(3 * heads),
        num_warps=4,
        # Reject uncovered snapshots instead of silently hashing stale history.
        debug=True,
    )


# Fixed tile: a batch-sized tile would compile once per power-of-two batch.
_COMMIT_ROWS = 128


@triton.jit(
    do_not_specialize=[
        "bs",
        "num_extends",
        "capacity",
        "output_prefills",
        "output_decodes",
        "decode_width",
        "emitted_stride",
        "future_stride0",
        "future_stride1",
    ],
    do_not_specialize_on_alignment=[
        "lengths",
        "accepted",
        "emitted",
        "future_inputs",
    ],
)
def _commit_ngram(
    slots,
    lengths,
    accepted,
    ids,
    previous,
    token_mask,
    prefix,
    tail,
    needs_seed,
    cache_lengths,
    emitted,
    future_inputs,
    output_prefills,
    output_decodes,
    decode_width,
    emitted_stride,
    future_stride0,
    future_stride1,
    bs,
    num_extends,
    padding_slot: tl.constexpr,
    capacity,
    ROWS: tl.constexpr,
):
    first = tl.program_id(0).to(tl.int64) * ROWS
    rows = first + tl.arange(0, ROWS)
    cols = tl.arange(0, 4)
    valid = rows < bs
    slot = tl.load(slots + rows, valid, other=padding_slot).to(tl.int64)
    live = valid & (slot != padding_slot)
    sizes = tl.load(lengths + rows, valid, other=0)
    count = tl.load(accepted + rows, valid, other=0)
    delta = tl.where(rows < num_extends, sizes, count)
    delta = tl.where(live, delta, 0)
    start = tl.full((), 0, sizes.dtype)
    for chunk in range(0, first, ROWS):
        start += tl.sum(tl.load(lengths + chunk + tl.arange(0, ROWS)))
    last = tl.minimum(
        tl.maximum(start + tl.cumsum(sizes) - sizes + delta - 1, 0), capacity - 1
    )
    last = last.to(tl.int64)
    advancing = live & (delta > 0)
    raw = tl.load(ids + last, advancing, other=-1).to(tl.int64)
    mask = tl.load(token_mask + last, advancing, other=False)
    current = tl.where(mask, raw, -1)
    past = tl.load(
        previous + last[:, None] * 3 + cols[None, :] - 1,
        advancing[:, None] & (cols[None, :] > 0) & (cols[None, :] < 3),
        other=-1,
    )
    initial = tl.load(
        prefix + rows[:, None] * 3 + cols[None, :],
        live[:, None] & (delta[:, None] == 0) & (cols[None, :] < 3),
        other=-1,
    )
    value = tl.where(
        delta[:, None] > 0,
        tl.where(cols[None, :] == 0, current[:, None], past),
        initial,
    )
    tl.store(
        tail + slot[:, None] * 3 + cols[None, :],
        value,
        live[:, None] & (cols[None, :] < 3),
    )
    tl.store(needs_seed + slot, False, live)
    frontier = tl.load(cache_lengths + slot, live, other=0)
    tl.store(cache_lengths + slot, frontier + delta, live)
    if emitted is not None:
        # Open chunks have no emitted row. A padded request never publishes
        # into the future map, even if it shares the padding slot with a peer.
        prefill = live & (rows < output_prefills)
        decode = live & (rows >= num_extends) & (rows < num_extends + output_decodes)
        decode_width_i64 = tl.cast(decode_width, tl.int64)
        source = tl.where(
            prefill,
            rows,
            tl.cast(output_prefills, tl.int64)
            + (rows - tl.cast(num_extends, tl.int64)) * decode_width_i64,
        )
        emitted_stride_i64 = tl.cast(emitted_stride, tl.int64)
        future_stride0_i64 = tl.cast(future_stride0, tl.int64)
        future_stride1_i64 = tl.cast(future_stride1, tl.int64)
        for col in range(decode_width):
            col_i64 = tl.cast(col, tl.int64)
            publish = decode | (prefill & (col == 0))
            next_token = tl.load(
                emitted + (source + col_i64) * emitted_stride_i64, publish, 0
            ).to(future_inputs.dtype.element_ty)
            tl.store(
                future_inputs
                + slot * future_stride0_i64
                + col_i64 * future_stride1_i64,
                next_token,
                publish,
            )


@dataclass(frozen=True)
class NGramNextInputs:
    """Packed sampled outputs and the pool table that owns the next-round input."""

    emitted: torch.Tensor
    future_inputs: torch.Tensor
    prefill_outputs: int
    decode_requests: int
    decode_width: int


def commit_ngram_inputs(
    slots: torch.Tensor,
    lengths: torch.Tensor,
    accepted: torch.Tensor,
    ids: torch.Tensor,
    previous: torch.Tensor,
    token_mask: torch.Tensor,
    prefix: torch.Tensor,
    tail: torch.Tensor,
    needs_seed: torch.Tensor,
    cache_lengths: torch.Tensor,
    num_extends: int,
    padding_slot: int,
    *,
    next_inputs: NGramNextInputs | None = None,
) -> None:
    """Commit accepted input history and cache frontier together after verification.

    Extend rows commit their input length; other rows commit accepted counts,
    excluding the sampled bonus. Zero acceptance preserves the prepared starting
    prefix. Padding writes nothing. Preparation's ``prefix``/``previous``/mask
    must remain alive through commit, including after embedding IDs are clamped.
    """
    bs = slots.numel()
    if next_inputs is not None:
        nxt = next_inputs
        if not (
            0 <= nxt.prefill_outputs <= num_extends <= bs
            and 0 <= nxt.decode_requests <= bs - num_extends
            and 1 <= nxt.decode_width <= nxt.future_inputs.shape[1]
            and nxt.emitted.shape
            == (nxt.prefill_outputs + nxt.decode_requests * nxt.decode_width,)
            and nxt.emitted.device == nxt.future_inputs.device == ids.device
        ):
            raise ValueError("invalid next-round output layout")
    if ids.device.type not in ("cuda", "npu"):
        rows = torch.arange(bs, device=slots.device)
        delta = torch.where(rows < num_extends, lengths, accepted)
        live = slots != padding_slot
        delta = torch.where(live, delta, 0)
        advancing = live & (delta > 0)
        last = (lengths.cumsum(0) - lengths + delta - 1)[advancing]
        current = torch.where(token_mask[last], ids[last], -1)
        value = prefix.clone()
        value[advancing] = torch.cat((current[:, None], previous[last, :2]), dim=1)
        tail[slots[live]] = value[live]
        needs_seed[slots[live]] = False
        cache_lengths[slots[live]] += delta[live]
        if next_inputs is not None:
            decoded = slice(num_extends, num_extends + nxt.decode_requests)
            complete = slice(0, nxt.prefill_outputs)
            nxt.future_inputs[slots[complete][live[complete]], 0] = nxt.emitted[
                complete
            ][live[complete]].to(nxt.future_inputs.dtype)
            values = nxt.emitted[nxt.prefill_outputs :].reshape(
                nxt.decode_requests, nxt.decode_width
            )
            nxt.future_inputs[slots[decoded][live[decoded]], : nxt.decode_width] = (
                values[live[decoded]].to(nxt.future_inputs.dtype)
            )
        return
    if bs:
        rows = _COMMIT_ROWS
        _commit_ngram[(triton.cdiv(bs, rows),)](
            slots,
            lengths,
            accepted,
            ids,
            previous,
            token_mask,
            prefix,
            tail,
            needs_seed,
            cache_lengths,
            None if next_inputs is None else nxt.emitted,
            None if next_inputs is None else nxt.future_inputs,
            0 if next_inputs is None else nxt.prefill_outputs,
            0 if next_inputs is None else nxt.decode_requests,
            0 if next_inputs is None else nxt.decode_width,
            0 if next_inputs is None else nxt.emitted.stride(0),
            0 if next_inputs is None else nxt.future_inputs.stride(0),
            0 if next_inputs is None else nxt.future_inputs.stride(1),
            bs,
            num_extends,
            padding_slot,
            previous.shape[0],
            rows,
            num_warps=4,
        )


register_triton_warmup(_prepare_ngram_hash, variants=({"ROWS": (4, 8, 16)},))
