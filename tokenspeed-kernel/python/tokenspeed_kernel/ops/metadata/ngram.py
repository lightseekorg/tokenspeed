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

import os
from dataclasses import dataclass

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.warmup import kernel_launcher, register_triton_warmup

_FUSE_VERIFY4 = os.getenv("TOKENSPEED_DSV41_ASCEND_DECODE_FUSION") == "1"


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
    live,
    distance: tl.constexpr,
    vocab: tl.constexpr,
    check_history,
):
    from_batch = live & (local_row >= distance)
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
_SEED_VIEWS = ["snapshots", "positions", "reset", "ends"]
_BATCH_SCALARS = ["total", "capacity", "bs", "uniform_length", "check_history"]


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
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    layer = tl.program_id(1)
    live = rows < total
    # Uniform request lengths index directly; ragged batches binary-search the
    # request ends. A runtime branch, so batch shape never selects a compile.
    if uniform_length > 0:
        request = rows // uniform_length
        start = (request * uniform_length).to(tl.int64)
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
        start = tl.load(ends + request - 1, live & (request > 0), other=0)
    local_row = rows - start
    raw = tl.load(ids + rows, live, other=-1).to(tl.int64)
    valid = live & (raw >= 0) & (raw < vocab)
    lookbacks = ()
    for distance in tl.static_range(1, 4):
        value = _ngram_predecessor(
            ids,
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


@triton.jit(
    do_not_specialize=_BATCH_SCALARS,
    do_not_specialize_on_alignment=_SEED_VIEWS,
)
def _prepare_ngram_verify4(
    snapshots,
    positions,
    reset,
    slots,
    cache_lengths,
    ends,
    tail,
    needs_seed,
    ids,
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
    # A program handles one verify sequence. Its four positions share a
    # slot, a seed decision and the three accepted predecessor tokens.
    req = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1)
    slot = tl.load(slots + req).to(tl.int64)
    seed = (tl.load(reset + req) != 0) | (tl.load(needs_seed + slot) != 0)
    delta = tl.load(cache_lengths + slot).to(tl.int64) - tl.load(positions + req)
    tl.device_assert((seed == 0) | ((delta >= 0) & (delta <= 1)), "Invalid Engram seed")
    local = tl.arange(0, ROWS)
    rows = req * ROWS + local
    raw = tl.load(ids + rows).to(tl.int64)
    valid = (raw >= 0) & (raw < vocab)
    history = ()
    for d in tl.static_range(3):
        col = tl.minimum(tl.maximum(d + 1 - delta, 0), 3)
        initial = tl.load(snapshots + req * 4 + col)
        accepted = tl.load(tail + slot * 3 + d)
        value = tl.where(seed, initial, accepted)
        token = tl.where((value >= 0) & (value < vocab), value, -1)
        history += (token,)
        if layer == 0:
            tl.store(prefix + req * 3 + d, token)
    lookbacks = ()
    for d in tl.static_range(1, 4):
        prev = tl.load(ids + rows - d, local >= d, other=-1).to(tl.int64)
        prev = tl.where((prev >= 0) & (prev < vocab), prev, -1)
        for i in tl.static_range(d):
            prev = tl.where(local == i, history[d - i - 1], prev)
        lookbacks += (prev,)
        if layer == 0:
            tl.store(previous + rows * 3 + d - 1, prev)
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
        head[None, :] < 3 * heads,
    )
    if layer == 0:
        tl.store(token_mask + rows, valid)
        if bounded_ids is not None:
            tl.store(bounded_ids + rows, tl.minimum(tl.maximum(raw, 0), vocab - 1))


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
) -> None:
    """Resolve raw lookbacks, token masks and hashes in one read-only state pass.

    ``snapshots`` is [requests,4], current token then newest-first history.
    ``positions`` and ``reset`` describe those host snapshots; only reseeded
    slots require a zero/one-token frontier delta. ``request_ends`` contains
    cumulative packed input lengths, including zero-length requests.
    ``tail`` and ``needs_seed`` are runtime-owned and never mutated here.
    ``prefix`` [requests,3] retains the resolved starting history for commit.
    ``previous`` [capacity,3], ``token_mask`` [capacity] and ``hashes``
    [capacity,layers,3*heads] are caller-owned stable outputs. Rows after
    ``total`` are dead padding. Uniform positive request length selects direct
    indexing; zero selects ragged indexing. Optional bounded_ids receives the
    live input IDs clamped to the model vocabulary. The hash always reads
    the original IDs, which only need storage for the live rows.
    """
    if not 0 <= total <= min(ids.numel(), previous.shape[0]):
        raise ValueError("live Engram rows must fit the input and output buffers")
    if bounded_ids is not None and (
        bounded_ids.shape != (total,)
        or bounded_ids.device != ids.device
        or bounded_ids.dtype != ids.dtype
        or not bounded_ids.is_contiguous()
        or (
            total
            and bounded_ids.untyped_storage().data_ptr()
            == ids.untyped_storage().data_ptr()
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
        rows = torch.arange(total, device=ids.device)
        requests = torch.searchsorted(request_ends, rows, right=True)
        starts = torch.cat((request_ends.new_zeros(1), request_ends[:-1]))
        local = rows - starts[requests]
        columns = (distances - local[:, None] - 1).clamp(0, 2)
        values = torch.where(
            local[:, None] >= distances,
            ids[(rows[:, None] - distances).clamp_min(0)],
            prefix[requests].gather(1, columns),
        )
        values.masked_fill_((values < 0) | (values >= vocab_size), -1)
        previous[:total].copy_(values)
        token_mask[:total].copy_((ids[:total] >= 0) & (ids[:total] < vocab_size))
        previous[total:].fill_(-1)
        token_mask[total:].zero_()
        if bounded_ids is not None:
            bounded_ids.copy_(ids[:total].clamp(0, vocab_size - 1))
        hash_ids = ids[: previous.shape[0]]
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
    run = _prepare_ngram_hash
    if (
        _FUSE_VERIFY4
        and ids.device.type == "npu"
        and uniform_length == 4
        and capacity == total == bs * 4
    ):
        rows = 4
        run = _prepare_ngram_verify4
    kernel_launcher(run, (triton.cdiv(max(capacity, bs), rows), layers))(
        snapshots,
        positions,
        reset,
        slots,
        cache_lengths,
        request_ends,
        tail,
        needs_seed,
        ids,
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
    ]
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
    if ROWS == 4:
        # Up to 256 lengths. Use one bounded reduction per program, including
        # ragged and zero-length requests, then a four-request local scan.
        idx = tl.arange(0, 256)
        start = tl.sum(tl.load(lengths + idx, idx < first, other=0))
    else:
        for chunk in range(0, first, ROWS):
            start += tl.sum(tl.load(lengths + chunk + tl.arange(0, ROWS)))
    if ROWS == 4:
        # Exclusive local prefix without a full vector scan.
        lane = tl.arange(0, ROWS)
        before = tl.full((ROWS,), 0, sizes.dtype)
        for j in tl.static_range(3):
            val = tl.load(lengths + first + j, first + j < bs, other=0)
            before += tl.where(lane > j, val, 0)
    else:
        before = tl.cumsum(sizes) - sizes
    last = tl.minimum(tl.maximum(start + before + delta - 1, 0), capacity - 1)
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
        source = tl.where(
            prefill, rows, output_prefills + (rows - num_extends) * decode_width
        )
        for col in range(decode_width):
            publish = decode | (prefill & (col == 0))
            next_token = tl.load(emitted + (source + col) * emitted_stride, publish, 0)
            tl.store(
                future_inputs + slot * future_stride0 + col * future_stride1,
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
        rows = (
            4
            if _FUSE_VERIFY4 and ids.device.type == "npu" and bs <= 256
            else _COMMIT_ROWS
        )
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
