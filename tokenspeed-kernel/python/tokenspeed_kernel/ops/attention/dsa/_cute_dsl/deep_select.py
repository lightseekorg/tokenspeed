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

"""DeepSelect-style FP32 row top-k index selection, written in CuTe DSL.

This is a from-scratch CuTe DSL rendition of the DeepSeek DeepSelect algorithm
(https://github.com/deepseek-ai/DeepSelect) for Hopper, where the upstream
package ships no cubin. One CTA (or one thread-block cluster) selects the
``topk`` largest entries of one FP32 row:

1. **Init window.** The first round of the row -- the row's last (at most)
   4096 entries plus the first pseudo-randomly ordered 512-entry segments --
   is loaded into registers and its exact top-k is found with a 256-bucket
   radix select over the order-preserving integer image of each value. The
   k-th largest value becomes the running threshold.
2. **Scan.** The remaining segments are visited in a fixed pseudo-random
   order. Every entry is read once; only entries above the threshold are
   appended, as ``(index, value)`` pairs, to a shared-memory candidate buffer.
3. **Compact.** Once ``reconstruct_threshold`` candidates have accumulated
   (and once more at the end) a radix select over the survivors plus the new
   candidates reduces them back to k pairs and raises the threshold.
4. **Optional index sort.** When ``sorted_index=True``, rank 0 orders the
   winning indices ascending (with ``-1`` placeholders at the tail) in shared
   memory before writing back: a shared-memory bitset over the dead candidate
   buffer handles widths up to ``incoming_slots * 64`` (778K+ entries) while
   caching values directly in the dead ring buffer (or mapping winning indices
   to survivor slots when wider) to avoid global-memory re-reads; wider rows
   dispatch to an in-SMEM 8-bit LSD radix sort.

With ``cluster_size > 1`` the segments of a row are split across the CTAs of
a cluster; every CTA runs the first three steps on its share, the non-leader
CTAs ship their k survivors to the leader over distributed shared memory, and
the leader runs one more compaction over the gathered candidates. This mirrors
DeepSelect's cluster variant and is what makes small batches with long rows
fast on Hopper, whose GPCs accept portable 8-CTA clusters (H20 included).

Departures from the CUDA implementation: the main rounds stream through a
plain ``cp.async.bulk`` shared-memory ring (3 stages for capacities up to 2048;
2 stages for capacity 4096 to keep 512 threads within Hopper's 227 KiB of
dynamic shared memory) instead of TMA-swizzled buffers (only the init window is
loaded straight into registers), and the cluster gather uses plain distributed
shared-memory stores under a cluster barrier instead of ``st.async``
transactions. NaN entries become the ``(-1, -inf)`` placeholder where the init
window and shortcut rows are formed, and the scan's ``value > threshold``
filter discards them elsewhere, so a NaN entry is never selected.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import llvm
from cutlass.utils.smem_allocator import SmemAllocator
from tokenspeed_kernel.platform import pdl_enabled

# Geometry shared with DeepSelect's FP32 configuration.
NUM_THREADS = 512
NUM_WARPS = NUM_THREADS // 32
ELEMS_PER_THREAD = 16
ROUND_ELEMS = NUM_THREADS * ELEMS_PER_THREAD  # 8192 entries per round
SEG_ELEMS = 512  # one warp visits one segment per round
SEGS_PER_ROUND = ROUND_ELEMS // SEG_ELEMS
TAIL_ELEMS = 4096  # the row suffix that is always visited in order
TAIL_SEGS = TAIL_ELEMS // SEG_ELEMS
# Candidates accumulated before a compaction. DeepSelect uses 4096; the 64
# fewer slots keep the max_topk=2048 configuration within Hopper's 227 KiB of
# dynamic shared memory (survivors + candidates + ring + histograms).
RECONSTRUCT_THRESHOLD = 4032
# The check runs after a round, so up to a full round of hits may follow.
INCOMING_SLOTS = RECONSTRUCT_THRESHOLD + ROUND_ELEMS
RADIX_BUCKETS = 256
# Keys outside the bucket under refinement (or padding slots) are counted in a
# sink slot past the real buckets, which keeps the histogram passes branch-free.
RADIX_SINK = RADIX_BUCKETS
RADIX_SLOTS = RADIX_BUCKETS + 4
# Three rotating histogram buffers let a pass clear the buffer two passes
# ahead while the other warps may still be reading the previous one.
NUM_HISTS = 3
# Shared-memory ring for the main rounds: NUM_STAGES - 1 rounds are in flight
# while one is being filtered.
NUM_STAGES = 3
SEG_BYTES = SEG_ELEMS * 4
SUPPORTED_MAX_TOPK = (512, 1024, 2048, 4096)
SUPPORTED_CLUSTER_SIZES = (1, 2, 4, 8)
_VALID_CAPACITIES = frozenset(SUPPORTED_MAX_TOPK)
_VALID_CLUSTER_SIZES = frozenset(SUPPORTED_CLUSTER_SIZES)

# Capacity-4096 shared-memory budget within Hopper's 227 KiB dynamic limit:
# 64 KiB survivors + 64 KiB 2-stage ring + 95 KiB incoming (12160 pairs) + 3.2 KiB.
# Keeping 512 threads (8192 elems/round) fits cluster_size in {1, 2} (gathering
# one peer requires 4096 <= 12160 incoming slots; three peers require 12288).
_TOPK4096_RECONSTRUCT_THRESHOLD = 3968

# Pseudo-random segment permutation, ``perm(i) = (i * (P mod n) + A) mod n``.
PERM_ADD_BASE = 0x22262226
PERM_MUL_PRIME = 0xB559EB75

NEG_INF_BITS = 0xFF800000
# A pair packs ``value_bits << 32 | index``; the placeholder is -inf at index -1.
PLACEHOLDER_PAIR = (NEG_INF_BITS << 32) | 0xFFFFFFFF

assert SEGS_PER_ROUND == NUM_WARPS
assert TAIL_SEGS <= SEGS_PER_ROUND


class _Geometry(NamedTuple):
    num_threads: int
    num_warps: int
    round_elems: int
    segs_per_round: int
    reconstruct_threshold: int
    incoming_slots: int
    num_stages: int


def _geometry_for(max_topk: int) -> _Geometry:
    """CTA and shared-memory geometry for a ``max_topk`` survivor capacity."""
    if max_topk <= 2048:
        return _Geometry(
            num_threads=NUM_THREADS,
            num_warps=NUM_WARPS,
            round_elems=ROUND_ELEMS,
            segs_per_round=SEGS_PER_ROUND,
            reconstruct_threshold=RECONSTRUCT_THRESHOLD,
            incoming_slots=INCOMING_SLOTS,
            num_stages=NUM_STAGES,
        )
    return _Geometry(
        num_threads=NUM_THREADS,
        num_warps=NUM_WARPS,
        round_elems=ROUND_ELEMS,
        segs_per_round=SEGS_PER_ROUND,
        reconstruct_threshold=_TOPK4096_RECONSTRUCT_THRESHOLD,
        incoming_slots=_TOPK4096_RECONSTRUCT_THRESHOLD + ROUND_ELEMS,
        num_stages=2,
    )


@cute.jit
def _row_ptr_int64(tensor, row):
    """64-bit byte address of ``tensor[row, 0]`` without int32 stride wraparound."""
    return cutlass.Int64(tensor.iterator.toint()) + (
        cutlass.Int64(row) * cutlass.Int64(tensor.stride[0]) * cutlass.Int64(4)
    )


@cute.jit
def _row_view(tensor, row, length, elem_type, assumed_align):
    """1D view of ``tensor[row, :length]`` backed by an int64 row base address."""
    return cute.make_tensor(
        cute.make_ptr(
            elem_type, _row_ptr_int64(tensor, row), assumed_align=assumed_align
        ),
        cute.make_layout((length,)),
    )


@cute.jit
def _f32_bits(x):
    return cutlass.Uint32(llvm.bitcast(cutlass.Uint32.mlir_type, x.ir_value()))


@cute.jit
def _bits_f32(u):
    return cutlass.Float32(llvm.bitcast(cutlass.Float32.mlir_type, u.ir_value()))


@cute.jit
def _distort(bits):
    """Map FP32 bit patterns to unsigned integers that sort like the floats.

    A positive NaN would map above +inf, so NaN bits must be sanitized with
    :func:`_sanitized_bits` before they reach a key or a pair.
    """
    sign_fill = cutlass.Uint32(cutlass.Int32(bits) >> cutlass.Int32(31))
    return bits ^ (sign_fill | cutlass.Uint32(0x80000000))


@cute.jit
def _sanitized_bits(val):
    """Float bits of ``val`` with NaN mapped to -inf, the placeholder score.

    Applied wherever init-window values turn into radix keys or pairs, so a
    NaN entry competes exactly like a padding slot and is never selected."""
    bits = _f32_bits(val)
    if (bits & cutlass.Uint32(0x7FFFFFFF)) > cutlass.Uint32(0x7F800000):
        bits = cutlass.Uint32(NEG_INF_BITS)
    return bits


@cute.jit
def _undistort(key):
    sign_fill = cutlass.Uint32(~(cutlass.Int32(key) >> cutlass.Int32(31)))
    return key ^ (sign_fill | cutlass.Uint32(0x80000000))


@cute.jit
def _pack_pair(index, value_bits):
    return (cutlass.Uint64(value_bits) << cutlass.Uint64(32)) | cutlass.Uint64(
        cutlass.Uint32(index)
    )


@cute.jit
def _pair_index(pair):
    return cutlass.Int32(cutlass.Uint32(pair & cutlass.Uint64(0xFFFFFFFF)))


@cute.jit
def _pair_value(pair):
    return _bits_f32(cutlass.Uint32(pair >> cutlass.Uint64(32)))


@cute.jit
def _lowest_set_bit(mask):
    """Index of the lowest set bit of a non-zero Int32."""
    return cutlass.Int32(cute.arch.clz(cute.arch.brev(mask)))


@cute.jit
def _advance_perm(state, stride, perm_len):
    """``(state + stride) mod perm_len`` for ``state, stride < perm_len``."""
    nxt = state + stride
    if nxt >= perm_len:
        nxt = nxt - perm_len
    return nxt


@cute.jit
def _warp_inclusive_sum(value, lane):
    """Inclusive prefix sum of an Int32 across the 32 lanes of a warp."""
    total = value
    for shift in cutlass.range_constexpr(5):
        offset = 1 << shift
        up = cute.arch.shuffle_sync_up(total, offset)
        if lane >= offset:
            total = total + up
    return total


@cute.jit
def _cta_exclusive_sum(value, scratch, warp, lane, num_warps):
    """CTA-wide exclusive prefix sum and total of a per-thread Int32."""
    lane_inc = _warp_inclusive_sum(value, lane)
    warp_sum = cute.arch.shuffle_sync(lane_inc, 31)
    if lane == 0:
        scratch[warp] = warp_sum
    cute.arch.barrier()
    entry = scratch[lane & (num_warps - 1)]
    if lane >= num_warps:
        entry = cutlass.Int32(0)
    total = cute.arch.warp_redux_sync(entry, "add")
    if lane >= warp:
        entry = cutlass.Int32(0)
    before = cute.arch.warp_redux_sync(entry, "add") + lane_inc - value
    return before, total


@cute.jit
def _permuted_segment(linear, perm_len, perm_mul):
    """Segment visited at position ``linear`` of the pseudo-random order."""
    return (
        (cutlass.Uint32(linear) % perm_len) * perm_mul + cutlass.Uint32(PERM_ADD_BASE)
    ) % perm_len


@cute.jit
def _map_shared_cluster(smem_ptr, rank):
    """Address of ``smem_ptr`` inside CTA ``rank`` of the cluster (DSMEM)."""
    return cute.arch.inline_ptx(
        "mapa.shared::cluster.u32 {$w0}, {$r0}, {$r1};",
        write_only_types=[cutlass.Int32],
        read_only_args=[cutlass.Int32(smem_ptr.toint()), rank],
    )


@cute.jit
def _store_shared_cluster_u64(remote_addr, value):
    cute.arch.inline_ptx(
        "st.shared::cluster.b64 [{$r0}], {$r1};",
        read_only_args=[remote_addr, value],
    )


@cute.jit
def _bulk_copy_g2s(dst_smem_addr, src_gmem_addr, num_bytes, mbar_addr):
    """One-dimensional TMA copy of ``num_bytes`` (a multiple of 16) into smem.

    Completion is signalled to the mbarrier at ``mbar_addr`` through its
    transaction count.
    """
    cute.arch.inline_ptx(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[{$r0}], [{$r1}], {$r2}, [{$r3}];",
        read_only_args=[dst_smem_addr, src_gmem_addr, num_bytes, mbar_addr],
    )


@cute.jit
def _find_pivot(hist, k, lane):
    """Locate the bucket holding the k-th largest key; run by one warp.

    Returns, uniformly across the warp, the bucket, how many keys of that
    bucket belong to the selection, and whether that is the whole bucket
    (so the refinement can stop). Lane ``l`` owns buckets ``8l .. 8l+7``;
    the search is branch-free and the three results are combined across
    lanes with single-instruction warp reductions. One warp does this while
    the others wait: the chain is latency-bound, and sixteen redundant
    copies would contend for issue slots instead.
    """
    counts = cute.make_rmem_tensor((8,), cutlass.Int32)
    local = cutlass.Int32(0)
    for j in cutlass.range_constexpr(8):
        counts[j] = hist[lane * 8 + j]
        local = local + counts[j]
    inclusive = _warp_inclusive_sum(local, lane)
    total = cute.arch.shuffle_sync(inclusive, 31)
    # suffix[j] counts the keys in buckets >= lane * 8 + j, i.e. values at
    # least as large as that bucket's floor; it decreases with j.
    suffix = cute.make_rmem_tensor((9,), cutlass.Int32)
    suffix[8] = total - inclusive
    for j in cutlass.range_constexpr(7, -1, -1):
        suffix[j] = suffix[j + 1] + counts[j]
    # The pivot bucket is the last one whose suffix still reaches k. Across
    # the whole warp: the keys above it are the largest suffix below k, the
    # keys from it on are the smallest suffix at or above k.
    above = cutlass.Int32(0)
    including = cutlass.Int32(0x7FFFFFFF)
    for j in cutlass.range_constexpr(9):
        below_k = suffix[j] < k
        above = cutlass.max(above, cutlass.Int32(below_k) * suffix[j])
        including = cutlass.min(
            including, suffix[j] + cutlass.Int32(below_k) * cutlass.Int32(0x3FFFFFFF)
        )
    bucket = cutlass.Int32(-1)
    if (suffix[8] < k) & (k <= suffix[0]):
        bucket = lane * 8
        for j in cutlass.range_constexpr(1, 8):
            bucket = bucket + cutlass.Int32(suffix[j] >= k)
    bucket = cute.arch.warp_redux_sync(bucket, "max")
    above = cute.arch.warp_redux_sync(above, "max")
    including = cute.arch.warp_redux_sync(including, "min")
    whole = cutlass.Int32(k == including)
    return bucket, k - above, whole


@cute.jit
def _radix_bucket(key, prefix, pass_idx):
    """Histogram slot of ``key`` in pass ``pass_idx``: its next byte when the
    leading bytes equal ``prefix``, otherwise the sink."""
    bucket_shift = cutlass.Uint32(24 - 8 * pass_idx)
    if cutlass.const_expr(pass_idx == 0):
        return cutlass.Int32(key >> bucket_shift)
    else:
        # The leading bytes minus the prefix leave the digit for matching
        # keys and an out-of-range number otherwise.
        relative = (key >> bucket_shift) - (prefix << cutlass.Uint32(8))
        return cutlass.Int32(cutlass.min(relative, cutlass.Uint32(RADIX_SINK)))


@cute.jit
def _key_of_pair(pair):
    return _distort(cutlass.Uint32(pair >> cutlass.Uint64(32)))


@cute.jit
def _selection_prefix(cnt_gt, cnt_eq, k, scratch, warp, lane, num_warps):
    """CTA-wide exclusive prefix of per-thread (greater, equal) counts.

    Both counts are packed into one word (each stays below 2^16), scanned
    across the warp with shuffles, and carried across warps through
    ``scratch`` (num_warps ints) and one barrier. Returns the slot at which
    this thread starts writing and how many pivot-equal pairs it may still
    take.
    """
    packed = (cnt_gt << cutlass.Int32(16)) | cnt_eq
    before, total = _cta_exclusive_sum(packed, scratch, warp, lane, num_warps)
    total_gt = total >> cutlass.Int32(16)
    quota_total = k - total_gt
    gt_before = before >> cutlass.Int32(16)
    eq_before = before & cutlass.Int32(0xFFFF)
    eq_quota = cutlass.Int32(0)
    if quota_total > eq_before:
        eq_quota = quota_total - eq_before
    start = gt_before + cutlass.min(eq_before, quota_total)
    return start, eq_quota


@cute.jit
def _emit_pair(pair, pivot_key, dst, eq_quota, out, out_base):
    """Append ``pair`` at ``out[out_base + dst]`` if its key beats the pivot,
    or equals it while this thread still has quota; advance ``dst``."""
    key = _key_of_pair(pair)
    take = key > pivot_key
    if (key == pivot_key) & (eq_quota > 0):
        eq_quota = eq_quota - 1
        take = cutlass.Boolean(True)
    if take:
        out[out_base + dst] = pair
        dst = dst + 1
    return dst, eq_quota


# The set a compaction works on is either the init window (this thread's 16
# loaded values, in registers) or the survivor buffer followed by n_incoming
# candidates (in shared memory). The three walks below are specialised on the
# compile-time flag ``from_registers``; the survivor part is a static number
# of slots per thread and the candidate part a dynamic loop, so the work
# scales with the candidate count. (A Python object standing for the source
# cannot be carried through the DSL's dynamic branches, hence flat arguments.)


@cute.jit
def _set_histogram(
    from_registers,
    vals,
    survivors,
    cur,
    incoming,
    n_incoming,
    max_topk,
    tidx,
    hist_buf,
    prefix,
    pass_idx,
    num_threads,
):
    one = cutlass.Int32(1)
    if cutlass.const_expr(from_registers):
        for t in cutlass.range_constexpr(ELEMS_PER_THREAD):
            key = _distort(_sanitized_bits(vals[t]))
            cute.arch.atomic_add(hist_buf + _radix_bucket(key, prefix, pass_idx), one)
    else:
        for t in cutlass.range_constexpr(max_topk // num_threads):
            key = _key_of_pair(survivors[cur * max_topk + tidx + t * num_threads])
            cute.arch.atomic_add(hist_buf + _radix_bucket(key, prefix, pass_idx), one)
        for i in range(tidx, n_incoming, num_threads):
            key = _key_of_pair(incoming[i])
            cute.arch.atomic_add(hist_buf + _radix_bucket(key, prefix, pass_idx), one)


@cute.jit
def _set_census(
    from_registers,
    vals,
    survivors,
    cur,
    incoming,
    n_incoming,
    max_topk,
    tidx,
    pivot_key,
    num_threads,
):
    """Count this thread's keys above and equal to the pivot."""
    cnt_gt = cutlass.Int32(0)
    cnt_eq = cutlass.Int32(0)
    if cutlass.const_expr(from_registers):
        for t in cutlass.range_constexpr(ELEMS_PER_THREAD):
            key = _distort(_sanitized_bits(vals[t]))
            cnt_gt = cnt_gt + cutlass.Int32(key > pivot_key)
            cnt_eq = cnt_eq + cutlass.Int32(key == pivot_key)
    else:
        for t in cutlass.range_constexpr(max_topk // num_threads):
            key = _key_of_pair(survivors[cur * max_topk + tidx + t * num_threads])
            cnt_gt = cnt_gt + cutlass.Int32(key > pivot_key)
            cnt_eq = cnt_eq + cutlass.Int32(key == pivot_key)
        for i in range(tidx, n_incoming, num_threads):
            key = _key_of_pair(incoming[i])
            cnt_gt = cnt_gt + cutlass.Int32(key > pivot_key)
            cnt_eq = cnt_eq + cutlass.Int32(key == pivot_key)
    return cnt_gt, cnt_eq


@cute.jit
def _window_pair(vals, t, seg_base, lane, end, active):
    """Init-window entry ``t`` of this lane as a pair: it sits at chunk
    ``t // 4``, element ``t % 4`` of the segment; entries past the row, of
    an idle warp, or holding NaN carry index -1."""
    index = seg_base + cutlass.Int32(128 * (t // 4)) + lane * 4 + cutlass.Int32(t % 4)
    if (index >= end) | (~active) | (vals[t] != vals[t]):
        index = cutlass.Int32(-1)
    return _pack_pair(index, _sanitized_bits(vals[t]))


@cute.jit
def _set_write_back(
    from_registers,
    vals,
    seg_base,
    lane,
    end,
    active,
    survivors,
    cur,
    incoming,
    n_incoming,
    max_topk,
    tidx,
    pivot_key,
    dst,
    eq_quota,
    out_base,
    num_threads,
):
    if cutlass.const_expr(from_registers):
        for t in cutlass.range_constexpr(ELEMS_PER_THREAD):
            pair = _window_pair(vals, t, seg_base, lane, end, active)
            dst, eq_quota = _emit_pair(
                pair, pivot_key, dst, eq_quota, survivors, out_base
            )
    else:
        for t in cutlass.range_constexpr(max_topk // num_threads):
            pair = survivors[cur * max_topk + tidx + t * num_threads]
            dst, eq_quota = _emit_pair(
                pair, pivot_key, dst, eq_quota, survivors, out_base
            )
        for i in range(tidx, n_incoming, num_threads):
            pair = incoming[i]
            dst, eq_quota = _emit_pair(
                pair, pivot_key, dst, eq_quota, survivors, out_base
            )


class DeepSelectTopK:
    """One compiled configuration of the DeepSelect-style selector.

    Args:
        max_topk: Largest ``topk`` this instance serves; sizes the survivor
            buffers. One of ``SUPPORTED_MAX_TOPK``.
        cluster_size: CTAs cooperating on one row. One of
            ``SUPPORTED_CLUSTER_SIZES``; the gathered survivors of the
            non-leader CTAs must fit the candidate buffer.
        sorted_index: When True, rank 0 emits winning indices in strictly
            ascending order with ``-1`` placeholders at the tail.
        return_values: When True, the kernel takes and populates a ``values``
            tensor; when False, the compiled kernel omits ``values`` entirely.
        use_radix_sort: Internal dispatch flag for ``sorted_index=True`` rows
            wider than the shared-memory bitset capacity. Compiled separately
            from the bitset path so register pressure stays minimal.
        enable_pdl: When True, emit a PDL dependent-grid wait before reading
            dependent inputs and launch with Programmatic Dependent Launch.
    """

    def __init__(
        self,
        max_topk: int,
        cluster_size: int,
        *,
        enable_pdl: bool,
        sorted_index: bool,
        return_values: bool,
        use_radix_sort: bool,
    ):
        if max_topk not in SUPPORTED_MAX_TOPK:
            raise ValueError(f"max_topk must be one of {SUPPORTED_MAX_TOPK}")
        if cluster_size not in SUPPORTED_CLUSTER_SIZES:
            raise ValueError(f"cluster_size must be one of {SUPPORTED_CLUSTER_SIZES}")
        if use_radix_sort and not sorted_index:
            raise ValueError("use_radix_sort requires sorted_index=True")
        geom = _geometry_for(max_topk)
        if (cluster_size - 1) * max_topk > geom.incoming_slots:
            raise ValueError(
                f"cluster_size {cluster_size} cannot gather {max_topk} survivors per CTA"
            )
        if max_topk > TAIL_ELEMS:
            raise ValueError(f"max_topk must not exceed {TAIL_ELEMS}")
        self.max_topk: int = max_topk
        self.cluster_size: int = cluster_size
        self.enable_pdl: bool = enable_pdl
        self.sorted_index: bool = sorted_index
        self.return_values: bool = return_values
        self.use_radix_sort: bool = use_radix_sort
        self.num_threads: int = geom.num_threads
        self.num_warps: int = geom.num_warps
        self.round_elems: int = geom.round_elems
        self.segs_per_round: int = geom.segs_per_round
        self.reconstruct_threshold: int = geom.reconstruct_threshold
        self.incoming_slots: int = geom.incoming_slots
        self.num_stages: int = geom.num_stages
        assert max_topk % self.num_threads == 0

    # ------------------------------------------------------------------
    # Radix select over a CTA-wide set of (index, value) pairs
    # ------------------------------------------------------------------
    @cute.jit
    def _radix_select(
        self,
        from_registers,
        vals,
        seg_base,
        end,
        active,
        survivors,
        cur,
        incoming,
        n_incoming,
        k,
        out_base,
        hist,
        tidx,
        warp,
        lane,
    ):
        """Write the k best pairs of the set to ``survivors[out_base:]``.

        The set is the init window (``from_registers``: ``vals`` plus the
        positions derived from ``seg_base``) or ``survivors[cur]`` followed
        by ``incoming[:n_incoming]``. Returns the k-th value's float bits.
        Ends with a CTA barrier.
        """
        max_topk = cutlass.const_expr(self.max_topk)
        num_threads = cutlass.const_expr(self.num_threads)
        num_warps = cutlass.const_expr(self.num_warps)
        for i in range(tidx, 2 * RADIX_SLOTS, num_threads):
            hist[i] = cutlass.Int32(0)  # buffers 0 and 1; buffer 2 is cleared by pass 0
        cute.arch.barrier()

        # Pass 0 buckets the top byte; up to three refining passes bucket the
        # next byte of the keys sharing the prefix found so far. Non-matching
        # keys go to the sink, so no pass branches per key. Warp 0 locates the
        # pivot bucket and publishes it through ``scalars``; the histogram
        # written two passes later is cleared meanwhile.
        scalars = hist.iterator + NUM_HISTS * RADIX_SLOTS + num_warps
        prefix = cutlass.Uint32(0)
        remaining = k
        whole = cutlass.Int32(0)
        passes = cutlass.Int32(0)
        for pass_idx in cutlass.range_constexpr(4):
            if whole == 0:
                buf = pass_idx % NUM_HISTS
                hist_buf = hist.iterator + buf * RADIX_SLOTS
                _set_histogram(
                    from_registers,
                    vals,
                    survivors,
                    cur,
                    incoming,
                    n_incoming,
                    max_topk,
                    tidx,
                    hist_buf,
                    prefix,
                    pass_idx,
                    num_threads,
                )
                if cutlass.const_expr(pass_idx + 2 < 4):
                    for i in range(tidx, RADIX_SLOTS, num_threads):
                        hist[((pass_idx + 2) % NUM_HISTS) * RADIX_SLOTS + i] = (
                            cutlass.Int32(0)
                        )
                cute.arch.barrier()
                if warp == 0:
                    bucket, remaining, whole = _find_pivot(
                        cute.make_tensor(hist_buf, cute.make_layout((RADIX_BUCKETS,))),
                        remaining,
                        lane,
                    )
                    if lane == 0:
                        scalars[0] = bucket
                        scalars[1] = remaining
                        scalars[2] = whole
                cute.arch.barrier()
                prefix = (prefix << cutlass.Uint32(8)) | cutlass.Uint32(scalars[0])
                remaining = scalars[1]
                whole = scalars[2]
                passes = passes + 1
        # The pivot is the floor of the final bucket: the smallest key that
        # starts with ``prefix``. Keys above it are selected; keys equal to it
        # fill the rest of the k slots (all of them when the search stopped on
        # a whole bucket, since then above + bucket == k).
        pivot_key = prefix << cutlass.Uint32(cutlass.Int32(32) - passes * 8)
        cnt_gt, cnt_eq = _set_census(
            from_registers,
            vals,
            survivors,
            cur,
            incoming,
            n_incoming,
            max_topk,
            tidx,
            pivot_key,
            num_threads,
        )
        dst, eq_quota = _selection_prefix(
            cnt_gt,
            cnt_eq,
            k,
            hist.iterator + NUM_HISTS * RADIX_SLOTS,
            warp,
            lane,
            num_warps,
        )
        _set_write_back(
            from_registers,
            vals,
            seg_base,
            lane,
            end,
            active,
            survivors,
            cur,
            incoming,
            n_incoming,
            max_topk,
            tidx,
            pivot_key,
            dst,
            eq_quota,
            out_base,
            num_threads,
        )
        cute.arch.barrier()
        return _undistort(pivot_key)

    @cute.jit
    def _reconstruct(
        self, survivors, cur, incoming, n_incoming, k, hist, tidx, warp, lane
    ):
        """Select the k best of ``survivors[cur]`` plus ``incoming[:n_incoming]``
        into ``survivors[cur ^ 1][:k]``; the rest of that buffer keeps its
        placeholders. Returns the k-th value's float bits, the new threshold."""
        max_topk = cutlass.const_expr(self.max_topk)
        unused = cute.make_rmem_tensor((1,), cutlass.Float32)
        return self._radix_select(
            False,
            unused,
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Boolean(False),
            survivors,
            cur,
            incoming,
            n_incoming,
            k,
            (cur ^ 1) * max_topk,
            hist,
            tidx,
            warp,
            lane,
        )

    # ------------------------------------------------------------------
    # Loading the init window into registers
    # ------------------------------------------------------------------
    @cute.jit
    def _load_segment(self, row_base, seg_elem_base, lane, vals):
        """Load this lane's 16 entries of the segment at ``seg_elem_base``.

        Lane ``l`` owns the four 16-byte chunks ``128 * j + 4 * l`` of the
        segment, so each warp-wide load touches 512 contiguous bytes.
        """
        copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128
        )
        for j in cutlass.range_constexpr(4):
            offset = seg_elem_base + cutlass.Int32(128 * j) + lane * 4
            src_ptr = cute.make_ptr(
                cutlass.Float32,
                row_base + cutlass.Int64(offset) * 4,
                assumed_align=16,
            )
            src = cute.make_tensor(src_ptr, cute.make_layout((4,)))
            frag = cute.make_rmem_tensor((4,), cutlass.Float32)
            cute.copy(copy_atom, src, frag)
            for c in cutlass.range_constexpr(4):
                vals[4 * j + c] = frag[c]

    @cute.jit
    def _load_segment_bounded(self, row_base, seg_elem_base, end, lane, vals):
        """As ``_load_segment`` but entries at or past ``end`` read as -inf."""
        copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128
        )
        neg_inf = _bits_f32(cutlass.Uint32(NEG_INF_BITS))
        for j in cutlass.range_constexpr(4):
            offset = seg_elem_base + cutlass.Int32(128 * j) + lane * 4
            frag = cute.make_rmem_tensor((4,), cutlass.Float32)
            if offset < end:
                src_ptr = cute.make_ptr(
                    cutlass.Float32,
                    row_base + cutlass.Int64(offset) * 4,
                    assumed_align=16,
                )
                src = cute.make_tensor(src_ptr, cute.make_layout((4,)))
                cute.copy(copy_atom, src, frag)
            else:
                for c in cutlass.range_constexpr(4):
                    frag[c] = neg_inf
            for c in cutlass.range_constexpr(4):
                if offset + c < end:
                    vals[4 * j + c] = frag[c]
                else:
                    vals[4 * j + c] = neg_inf

    # ------------------------------------------------------------------
    # Main-round pipeline: one TMA copy per warp per round into a smem ring
    # ------------------------------------------------------------------
    @cute.jit
    def _issue_round(
        self, stage, seg, is_active, row_base, ring, full_bars, warp, lane
    ):
        """Start the copy of segment ``seg`` into this warp's slot of ``stage``.

        Every warp arrives on the stage's mbarrier exactly once per round, so
        the phase completes once all warps' segments (or their skipped
        counterparts) are accounted for. Called by the whole warp.
        """
        round_elems = cutlass.const_expr(self.round_elems)
        if lane == 0:
            bar = full_bars + stage
            if is_active:
                src = row_base + cutlass.Int64(cutlass.Int32(seg)) * SEG_BYTES
                dst = ring.iterator + (stage * round_elems + warp * SEG_ELEMS)
                # Order this warp's earlier generic reads of the slot before the
                # async-proxy write that refills it.
                cute.arch.fence_view_async_shared()
                cute.arch.mbarrier_arrive_and_expect_tx(bar, SEG_BYTES)
                _bulk_copy_g2s(
                    cutlass.Int32(dst.toint()),
                    src,
                    cutlass.Int32(SEG_BYTES),
                    cutlass.Int32(bar.toint()),
                )
            else:
                cute.arch.mbarrier_arrive(bar)

    # ------------------------------------------------------------------
    # Optional in-SMEM ascending index sort (rank 0 only)
    # ------------------------------------------------------------------
    @cute.jit
    def _sort_and_store_bitmap(
        self,
        scores,
        survivors,
        cur,
        incoming,
        ring,
        hist,
        out,
        values,
        row,
        topk,
        end,
        tidx,
        warp,
        lane,
    ):
        """Sort unique winning indices ascending via a shared-memory bitset.

        Once selection has finished, ``incoming`` (up to ~96 KiB -> 778K bits)
        and ``ring`` (64-96 KiB -> 16K-24K FP32 slots or 32K-49K uint16 slots)
        are dead. Each valid winning index sets one bit in ``incoming`` and,
        when ``return_values`` is enabled, stores its FP32 value directly in
        ``ring`` (or its uint16 survivor slot when wider) so coalesced
        writeback avoids global-memory re-reads.
        """
        max_topk = cutlass.const_expr(self.max_topk)
        num_threads = cutlass.const_expr(self.num_threads)
        num_warps = cutlass.const_expr(self.num_warps)
        half_words = cutlass.const_expr(num_threads // 2)
        bitmap_words_cap = cutlass.const_expr(self.incoming_slots * 2)
        ring_elems = cutlass.const_expr(self.num_stages * self.round_elems)
        slot_map_cap = cutlass.const_expr(ring_elems * 2)

        bitmap = cute.make_tensor(
            cute.recast_ptr(incoming.iterator, dtype=cutlass.Int32),
            cute.make_layout((bitmap_words_cap,)),
        )
        slot_map = cute.make_tensor(
            cute.recast_ptr(ring.iterator, dtype=cutlass.Uint16),
            cute.make_layout((slot_map_cap,)),
        )
        use_val_map = end <= cutlass.Int32(ring_elems)
        use_slot_map = end <= cutlass.Int32(slot_map_cap)

        n_words = (end + cutlass.Int32(31)) >> cutlass.Int32(5)
        n_u64 = (n_words + cutlass.Int32(1)) >> cutlass.Int32(1)
        for w in range(tidx, n_u64, num_threads):
            incoming[w] = cutlass.Uint64(0)
        cute.arch.barrier()

        for i in range(tidx, topk, num_threads):
            pair = survivors[cur * max_topk + i]
            idx = _pair_index(pair)
            if idx >= cutlass.Int32(0):
                cute.arch.atomic_or(
                    bitmap.iterator + (idx >> cutlass.Int32(5)),
                    cutlass.Int32(1) << (idx & cutlass.Int32(31)),
                    sem="relaxed",
                    scope="cta",
                )
                if cutlass.const_expr(self.return_values):
                    if use_val_map:
                        ring[idx] = _pair_value(pair)
                    elif use_slot_map:
                        slot_map[idx] = cutlass.Uint16(i)
        cute.arch.barrier()

        # Stage sorted indices into the unused survivor half so survivors[cur]
        # stays intact for slot_map value lookups and global stores coalesce.
        out_idx = cute.make_tensor(
            cute.recast_ptr(
                survivors.iterator + (cur ^ 1) * max_topk, dtype=cutlass.Int32
            ),
            cute.make_layout((max_topk,)),
        )
        total_valid = cutlass.Int32(0)
        if n_words <= cutlass.Int32(half_words):
            # Split each 32-bit word into two 16-bit halves so every thread
            # stays active on rows up to 8192 entries without re-reading smem.
            word_idx = tidx >> cutlass.Int32(1)
            shift = (tidx & cutlass.Int32(1)) << cutlass.Int32(4)
            hbits = cutlass.Int32(0)
            if word_idx < n_words:
                hbits = (bitmap[word_idx] >> shift) & cutlass.Int32(0xFFFF)
            my_cnt = cutlass.Int32(cute.arch.popc(hbits))
            dst, total_valid = _cta_exclusive_sum(my_cnt, hist, warp, lane, num_warps)
            base_idx = tidx << cutlass.Int32(4)
            while hbits != cutlass.Int32(0):
                b = _lowest_set_bit(hbits)
                hbits = hbits & (hbits - cutlass.Int32(1))
                out_idx[dst] = base_idx + b
                dst = dst + cutlass.Int32(1)
        elif n_words <= cutlass.Int32(2 * num_threads):
            # Keep 1 or 2 contiguous words per thread in registers across the
            # prefix sum so extraction avoids a second shared-memory read.
            words_per_thread = (
                n_words + cutlass.Int32(num_threads - 1)
            ) // cutlass.Int32(num_threads)
            w_start = tidx * words_per_thread
            b0 = cutlass.Int32(0)
            b1 = cutlass.Int32(0)
            if w_start < n_words:
                b0 = bitmap[w_start]
            if (words_per_thread == cutlass.Int32(2)) & (
                w_start + cutlass.Int32(1) < n_words
            ):
                b1 = bitmap[w_start + cutlass.Int32(1)]
            my_cnt = cutlass.Int32(cute.arch.popc(b0)) + cutlass.Int32(
                cute.arch.popc(b1)
            )
            dst, total_valid = _cta_exclusive_sum(my_cnt, hist, warp, lane, num_warps)
            base0 = w_start << cutlass.Int32(5)
            while b0 != cutlass.Int32(0):
                b = _lowest_set_bit(b0)
                b0 = b0 & (b0 - cutlass.Int32(1))
                out_idx[dst] = base0 + b
                dst = dst + cutlass.Int32(1)
            base1 = (w_start + cutlass.Int32(1)) << cutlass.Int32(5)
            while b1 != cutlass.Int32(0):
                b = _lowest_set_bit(b1)
                b1 = b1 & (b1 - cutlass.Int32(1))
                out_idx[dst] = base1 + b
                dst = dst + cutlass.Int32(1)
        else:
            # Assign contiguous word ranges per thread so the emitted indices
            # are strictly ascending across threads 0 .. num_threads - 1.
            words_per_thread = (
                n_words + cutlass.Int32(num_threads - 1)
            ) // cutlass.Int32(num_threads)
            w_start = tidx * words_per_thread
            w_end = cutlass.min(w_start + words_per_thread, n_words)
            my_cnt = cutlass.Int32(0)
            for w in range(w_start, w_end):
                my_cnt = my_cnt + cutlass.Int32(cute.arch.popc(bitmap[w]))
            dst, total_valid = _cta_exclusive_sum(my_cnt, hist, warp, lane, num_warps)
            for w in range(w_start, w_end):
                bits = bitmap[w]
                base_idx = w << cutlass.Int32(5)
                while bits != cutlass.Int32(0):
                    b = _lowest_set_bit(bits)
                    bits = bits & (bits - cutlass.Int32(1))
                    out_idx[dst] = base_idx + b
                    dst = dst + cutlass.Int32(1)
        for i in range(total_valid + tidx, topk, num_threads):
            out_idx[i] = cutlass.Int32(-1)
        cute.arch.barrier()

        out_row = _row_view(out, row, topk, cutlass.Int32, 4)
        neg_inf = _bits_f32(cutlass.Uint32(NEG_INF_BITS))
        if cutlass.const_expr(self.return_values):
            values_row = _row_view(values, row, topk, cutlass.Float32, 4)
            scores_row = _row_view(scores, row, end, cutlass.Float32, 16)
            for i in range(tidx, topk, num_threads):
                idx = out_idx[i]
                out_row[i] = idx
                val = neg_inf
                if idx >= cutlass.Int32(0):
                    if use_val_map:
                        val = ring[idx]
                    elif use_slot_map:
                        val = _pair_value(
                            survivors[cur * max_topk + cutlass.Int32(slot_map[idx])]
                        )
                    else:
                        val = scores_row[idx]
                values_row[i] = val
        else:
            for i in range(tidx, topk, num_threads):
                out_row[i] = out_idx[i]

    @cute.jit
    def _radix_sort_pass_u8(
        self, survivors, cur, warp_hist, bin_off, topk, shift, tidx, warp, lane
    ):
        """One stable 8-bit LSD radix pass over the low 32-bit unsigned index."""
        max_topk = cutlass.const_expr(self.max_topk)
        num_threads = cutlass.const_expr(self.num_threads)
        num_warps = cutlass.const_expr(self.num_warps)
        items = cutlass.const_expr(max_topk // num_threads)
        placeholder = cutlass.Uint64(PLACEHOLDER_PAIR)

        for i in range(tidx, num_warps * RADIX_BUCKETS, num_threads):
            warp_hist[i] = cutlass.Int32(0)
        cute.arch.barrier()

        reg_pairs = cute.make_rmem_tensor((items,), cutlass.Uint64)
        for t in cutlass.range_constexpr(items):
            pos = warp * (items * 32) + cutlass.Int32(t * 32) + lane
            valid = pos < topk
            pair = placeholder
            if valid:
                pair = survivors[cur * max_topk + pos]
                b = cutlass.Int32(
                    (
                        cutlass.Uint32(pair & cutlass.Uint64(0xFFFFFFFF))
                        >> cutlass.Uint32(shift)
                    )
                    & cutlass.Uint32(0xFF)
                )
                cute.arch.atomic_add(
                    warp_hist.iterator + (warp * RADIX_BUCKETS + b), cutlass.Int32(1)
                )
            reg_pairs[t] = pair
        cute.arch.barrier()

        # Prefix-sum per-warp counts per bucket; num_threads >= 256 in every
        # supported geometry, so one pass covers all 256 buckets.
        for b in range(tidx, RADIX_BUCKETS, num_threads):
            running = cutlass.Int32(0)
            for w in cutlass.range_constexpr(num_warps):
                c = warp_hist[w * RADIX_BUCKETS + b]
                warp_hist[w * RADIX_BUCKETS + b] = running
                running = running + c
            bin_off[b] = running
        cute.arch.barrier()

        if warp == 0:
            local = cutlass.Int32(0)
            cnts = cute.make_rmem_tensor((8,), cutlass.Int32)
            for j in cutlass.range_constexpr(8):
                cnts[j] = bin_off[lane * 8 + j]
                local = local + cnts[j]
            inc = _warp_inclusive_sum(local, lane)
            acc = inc - local
            for j in cutlass.range_constexpr(8):
                bin_off[lane * 8 + j] = acc
                acc = acc + cnts[j]
        cute.arch.barrier()

        lane_mask = (cutlass.Uint32(1) << cutlass.Uint32(lane)) - cutlass.Uint32(1)
        for t in cutlass.range_constexpr(items):
            pos = warp * (items * 32) + cutlass.Int32(t * 32) + lane
            valid = pos < topk
            pair = reg_pairs[t]
            b = cutlass.Int32(
                (
                    cutlass.Uint32(pair & cutlass.Uint64(0xFFFFFFFF))
                    >> cutlass.Uint32(shift)
                )
                & cutlass.Uint32(0xFF)
            )
            same = cutlass.Uint32(cute.arch.vote_ballot_sync(valid))
            for bit in cutlass.range_constexpr(8):
                has_bit = ((b >> cutlass.Int32(bit)) & cutlass.Int32(1)) != (
                    cutlass.Int32(0)
                )
                m = cutlass.Uint32(cute.arch.vote_ballot_sync(has_bit))
                if has_bit:
                    same = same & m
                else:
                    same = same & (~m)
            rank_in_warp = cutlass.Int32(cute.arch.popc(same & lane_mask))
            total_in_warp = cutlass.Int32(cute.arch.popc(same))
            w_off = cutlass.Int32(0)
            if valid:
                w_off = warp_hist[warp * RADIX_BUCKETS + b]
                dst = bin_off[b] + w_off + rank_in_warp
                survivors[(cur ^ 1) * max_topk + dst] = pair
            cute.arch.sync_warp()
            if valid & (rank_in_warp == cutlass.Int32(0)):
                warp_hist[warp * RADIX_BUCKETS + b] = w_off + total_in_warp
            cute.arch.sync_warp()
        cute.arch.barrier()
        return cur ^ 1

    @cute.jit
    def _sort_survivors_radix(
        self, survivors, cur, incoming, hist, topk, end, tidx, warp, lane
    ):
        """Sort survivors[:topk] by unsigned 32-bit index ascending.

        Placeholder indices (``-1`` = ``0xFFFFFFFF``) naturally sort to the
        tail. Passes above ``end`` are skipped when ``end`` cannot produce a
        collision with ``0xFFFF`` / ``0xFFFFFF``.
        """
        num_warps = cutlass.const_expr(self.num_warps)
        warp_hist = cute.make_tensor(
            cute.recast_ptr(incoming.iterator, dtype=cutlass.Int32),
            cute.make_layout((num_warps * RADIX_BUCKETS,)),
        )
        cur = self._radix_sort_pass_u8(
            survivors, cur, warp_hist, hist, topk, 0, tidx, warp, lane
        )
        cur = self._radix_sort_pass_u8(
            survivors, cur, warp_hist, hist, topk, 8, tidx, warp, lane
        )
        if end > 65535:
            cur = self._radix_sort_pass_u8(
                survivors, cur, warp_hist, hist, topk, 16, tidx, warp, lane
            )
        if end > 16777215:
            cur = self._radix_sort_pass_u8(
                survivors, cur, warp_hist, hist, topk, 24, tidx, warp, lane
            )
        return cur

    # ------------------------------------------------------------------
    # The kernel
    # ------------------------------------------------------------------
    @cute.jit
    def _run_kernel(
        self,
        scores: cute.Tensor,
        ends: cute.Tensor,
        out: cute.Tensor,
        values,
    ):
        max_topk = cutlass.const_expr(self.max_topk)
        num_threads = cutlass.const_expr(self.num_threads)
        num_warps = cutlass.const_expr(self.num_warps)
        round_elems = cutlass.const_expr(self.round_elems)
        incoming_slots = cutlass.const_expr(self.incoming_slots)
        num_stages = cutlass.const_expr(self.num_stages)

        tidx, _, _ = cute.arch.thread_idx()
        rank, row, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx % 32

        width = cutlass.Int32(scores.shape[1])
        topk = cutlass.Int32(out.shape[1])

        smem = SmemAllocator()
        survivors = smem.allocate_tensor(
            element_type=cutlass.Uint64,
            layout=cute.make_layout((2 * max_topk,)),
            byte_alignment=16,
        )
        incoming = smem.allocate_tensor(
            element_type=cutlass.Uint64,
            layout=cute.make_layout((incoming_slots,)),
            byte_alignment=16,
        )
        ring = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=cute.make_layout((num_stages * round_elems,)),
            byte_alignment=128,
        )
        hist = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((NUM_HISTS * RADIX_SLOTS + num_warps + 4,)),
            byte_alignment=16,
        )
        warp_cnt = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((2 * num_warps,)),
            byte_alignment=16,
        )
        full_bars = smem.allocate_array(cutlass.Int64, num_stages, byte_alignment=8)

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()

        end = cutlass.Int32(ends[row])
        end = cutlass.max(cutlass.min(end, width), cutlass.Int32(0))

        if end <= topk:
            if rank == 0:
                scores_row = _row_view(scores, row, width, cutlass.Float32, 16)
                out_row = _row_view(out, row, topk, cutlass.Int32, 4)
                values_row = None
                if cutlass.const_expr(self.return_values):
                    values_row = _row_view(values, row, topk, cutlass.Float32, 4)
                neg_inf = _bits_f32(cutlass.Uint32(NEG_INF_BITS))
                if cutlass.const_expr(self.sorted_index):
                    # Compact non-NaN entries in ascending index order and push
                    # all (-1, -inf) placeholders to the tail, matching the
                    # non-shortcut sorted contract uniformly for every ``end``.
                    chunk = (end + cutlass.Int32(num_threads - 1)) // cutlass.Int32(
                        num_threads
                    )
                    p_start = tidx * chunk
                    p_end = cutlass.min(p_start + chunk, end)
                    my_cnt = cutlass.Int32(0)
                    for pos in range(p_start, p_end):
                        score = scores_row[pos]
                        if score == score:
                            my_cnt = my_cnt + cutlass.Int32(1)
                    dst, total_valid = _cta_exclusive_sum(
                        my_cnt, hist, warp, lane, num_warps
                    )
                    for pos in range(p_start, p_end):
                        score = scores_row[pos]
                        if score == score:
                            out_row[dst] = pos
                            if cutlass.const_expr(self.return_values):
                                values_row[dst] = score
                            dst = dst + cutlass.Int32(1)
                    for i in range(total_valid + tidx, topk, num_threads):
                        out_row[i] = cutlass.Int32(-1)
                        if cutlass.const_expr(self.return_values):
                            values_row[i] = neg_inf
                else:
                    # Unsorted shortcut: the whole row is emitted in position
                    # order; slots past ``end`` and NaNs leave (-1, -inf) in place.
                    for i in range(tidx, topk, num_threads):
                        index = cutlass.Int32(-1)
                        value = neg_inf
                        if i < end:
                            score = scores_row[i]
                            if score == score:
                                index = cutlass.Int32(i)
                                value = score
                        out_row[i] = index
                        if cutlass.const_expr(self.return_values):
                            values_row[i] = value
        else:
            self._select_row(
                scores,
                out,
                values,
                row,
                rank,
                end,
                topk,
                tidx,
                warp,
                lane,
                survivors,
                incoming,
                ring,
                hist,
                warp_cnt,
                full_bars,
            )

    @cute.kernel
    def kernel_with_values(
        self,
        scores: cute.Tensor,
        ends: cute.Tensor,
        out: cute.Tensor,
        values: cute.Tensor,
    ):
        self._run_kernel(scores, ends, out, values)

    @cute.kernel
    def kernel_indices_only(
        self,
        scores: cute.Tensor,
        ends: cute.Tensor,
        out: cute.Tensor,
    ):
        self._run_kernel(scores, ends, out, None)

    @cute.jit
    def _select_row(
        self,
        scores,
        out,
        values,
        row,
        rank,
        end,
        topk,
        tidx,
        warp,
        lane,
        survivors,
        incoming,
        ring,
        hist,
        warp_cnt,
        full_bars,
    ):
        max_topk = cutlass.const_expr(self.max_topk)
        cluster_size = cutlass.const_expr(self.cluster_size)
        num_threads = cutlass.const_expr(self.num_threads)
        num_warps = cutlass.const_expr(self.num_warps)
        round_elems = cutlass.const_expr(self.round_elems)
        segs_per_round = cutlass.const_expr(self.segs_per_round)
        reconstruct_threshold = cutlass.const_expr(self.reconstruct_threshold)
        num_stages = cutlass.const_expr(self.num_stages)
        row_base = _row_ptr_int64(scores, row)
        placeholder = cutlass.Uint64(PLACEHOLDER_PAIR)
        neg_inf = _bits_f32(cutlass.Uint32(NEG_INF_BITS))

        # ---- Partition the row: an in-order tail and permuted segments ----
        num_segs = (end + cutlass.Int32(SEG_ELEMS - 1)) // cutlass.Int32(SEG_ELEMS)
        num_perm_segs = cutlass.Int32(0)
        if num_segs > segs_per_round:
            num_perm_segs = (
                (num_segs - 1) // cutlass.Int32(TAIL_SEGS) * cutlass.Int32(TAIL_SEGS)
            )
        num_perm_elems = num_perm_segs * SEG_ELEMS
        tail_elems = end - num_perm_elems
        tail_padded = num_segs * SEG_ELEMS
        if num_perm_segs > 0:
            tail_padded = cutlass.Int32(TAIL_ELEMS)
        total_padded = tail_padded + num_perm_elems
        perm_len = cutlass.Uint32(cutlass.max(num_perm_segs, cutlass.Int32(1)))
        perm_mul = cutlass.Uint32(PERM_MUL_PRIME) % perm_len
        # Advancing one round moves every warp segs_per_round positions along
        # the pseudo-random order, i.e. by this fixed stride modulo perm_len.
        round_stride = (cutlass.Uint32(segs_per_round) * perm_mul) % perm_len

        # This CTA's share of the padded row is [lo, hi); the tail belongs to
        # rank 0 alone, so the boundaries are clamped into the permuted part.
        lo = rank * total_padded // cluster_size
        hi = (rank + 1) * total_padded // cluster_size
        local_start_seg = cutlass.max(lo - tail_padded, cutlass.Int32(0)) // SEG_ELEMS
        local_end_seg = cutlass.max(hi - tail_padded, cutlass.Int32(0)) // SEG_ELEMS
        local_perm_segs = local_end_seg - local_start_seg
        local_tail_padded = cutlass.Int32(0)
        local_tail_elems = cutlass.Int32(0)
        if rank == 0:
            local_tail_padded = tail_padded
            local_tail_elems = tail_elems
        local_tail_segs = local_tail_padded // SEG_ELEMS
        local_elems_padded = local_tail_padded + local_perm_segs * SEG_ELEMS
        local_rounds = (
            local_elems_padded + cutlass.Int32(round_elems - 1)
        ) // cutlass.Int32(round_elems)
        init_perm_segs = cutlass.min(
            local_perm_segs, cutlass.Int32(segs_per_round) - local_tail_segs
        )
        main_rounds = cutlass.max(local_rounds - 1, cutlass.Int32(0))

        # Single-round, single-CTA rows (end <= round_elems) write all topk
        # slots during init_window and never touch the second survivor buffer
        # or TMA mbarriers.
        if (main_rounds > 0) | cutlass.const_expr(cluster_size > 1):
            for i in range(tidx, 2 * max_topk, num_threads):
                survivors[i] = placeholder
            if tidx == 0:
                for stage in cutlass.range_constexpr(num_stages):
                    cute.arch.mbarrier_init(full_bars + stage, num_warps)
                cute.arch.mbarrier_init_fence()
            cute.arch.barrier()

        threshold_bits = cutlass.Uint32(NEG_INF_BITS)
        cur = cutlass.Int32(0)
        num_incomers = cutlass.Int32(0)
        vals = cute.make_rmem_tensor((ELEMS_PER_THREAD,), cutlass.Float32)

        if local_elems_padded > 0:
            # ---- Init window: exact top-k of the first round ----
            # Warps below local_tail_segs hold the tail in order; the rest hold
            # the first permuted segments of this CTA's share; one compaction
            # straight from the registers selects the top-k.
            seg_base = cutlass.Int32(0)
            active = cutlass.Boolean(False)
            if warp < local_tail_segs:
                seg_base = num_perm_elems + warp * SEG_ELEMS
                active = cutlass.Boolean(True)
                self._load_segment_bounded(row_base, seg_base, end, lane, vals)
            else:
                perm_pos = warp - local_tail_segs
                if perm_pos < local_perm_segs:
                    active = cutlass.Boolean(True)
                    seg = _permuted_segment(
                        local_start_seg + perm_pos, perm_len, perm_mul
                    )
                    seg_base = cutlass.Int32(seg) * SEG_ELEMS
                    self._load_segment(row_base, seg_base, lane, vals)
                else:
                    for e in cutlass.range_constexpr(ELEMS_PER_THREAD):
                        vals[e] = neg_inf
            init_padded = local_tail_padded + init_perm_segs * SEG_ELEMS
            num_real = init_padded - (local_tail_padded - local_tail_elems)
            eff_k = cutlass.min(topk, num_real)
            threshold_bits = self._radix_select(
                True,
                vals,
                seg_base,
                end,
                active,
                survivors,
                cur,
                incoming,
                cutlass.Int32(0),
                eff_k,
                cur * max_topk,
                hist,
                tidx,
                warp,
                lane,
            )

            # An underfilled window has no k-th value yet. Keep lower scores
            # eligible until reconstruction has collected enough candidates.
            if eff_k < topk:
                threshold_bits = cutlass.Uint32(NEG_INF_BITS)

        # ---- Main rounds over the remaining permuted segments ----
        # Warp w visits positions first_linear + m * segs_per_round of the
        # pseudo-random order; the segment ids are tracked incrementally for
        # the round being copied (issue_seg) and the round being filtered (seg).
        if main_rounds > 0:
            first_linear = local_start_seg + init_perm_segs + warp
            seg = _permuted_segment(first_linear, perm_len, perm_mul)
            issue_seg = seg
            for r in cutlass.range_constexpr(num_stages - 1):
                if r < main_rounds:
                    self._issue_round(
                        cutlass.Int32(r),
                        issue_seg,
                        first_linear + r * segs_per_round < local_end_seg,
                        row_base,
                        ring,
                        full_bars,
                        warp,
                        lane,
                    )
                    issue_seg = _advance_perm(issue_seg, round_stride, perm_len)
            threshold = _bits_f32(threshold_bits)
            for m in range(main_rounds):
                if m + (num_stages - 1) < main_rounds:
                    # The stage being refilled was consumed by this warp in an
                    # earlier round (before its CTA barrier), and only this warp
                    # ever touches its slot of it.
                    self._issue_round(
                        (m + (num_stages - 1)) % num_stages,
                        issue_seg,
                        first_linear + (m + (num_stages - 1)) * segs_per_round
                        < local_end_seg,
                        row_base,
                        ring,
                        full_bars,
                        warp,
                        lane,
                    )
                    issue_seg = _advance_perm(issue_seg, round_stride, perm_len)
                active = first_linear + m * segs_per_round < local_end_seg
                seg_base = cutlass.Int32(seg) * SEG_ELEMS
                stage = m % num_stages
                cute.arch.mbarrier_wait(full_bars + stage, (m // num_stages) & 1)
                slot = stage * round_elems + warp * SEG_ELEMS + lane * 4
                for j in cutlass.range_constexpr(4):
                    for c in cutlass.range_constexpr(4):
                        vals[4 * j + c] = ring[slot + 128 * j + c]

                hit_mask = cutlass.Int32(0)
                for e in cutlass.range_constexpr(ELEMS_PER_THREAD):
                    if vals[e] > threshold:
                        hit_mask = hit_mask | cutlass.Int32(1 << e)
                if ~active:
                    hit_mask = cutlass.Int32(0)
                n_hits = cutlass.Int32(cute.arch.popc(hit_mask))
                lane_inclusive = _warp_inclusive_sum(n_hits, lane)
                warp_total = cute.arch.shuffle_sync(lane_inclusive, 31)
                # One barrier per round: the count exchange alternates between two
                # slots, so a warp racing ahead into the next round cannot clobber
                # a count a slower warp is still reading.
                parity_base = (m & 1) * num_warps
                if lane == 0:
                    warp_cnt[parity_base + warp] = warp_total
                cute.arch.barrier()
                entry = warp_cnt[parity_base + (lane & (num_warps - 1))]
                if lane >= num_warps:
                    entry = cutlass.Int32(0)
                round_total = cute.arch.warp_redux_sync(entry, "add")
                if lane >= warp:
                    entry = cutlass.Int32(0)
                dst = (
                    num_incomers
                    + cute.arch.warp_redux_sync(entry, "add")
                    + lane_inclusive
                    - n_hits
                )
                # Hits are rare, so walking the set bits (re-reading the value from
                # the ring, since the bit index is dynamic) beats touching all 16
                # entries again.
                mask = hit_mask
                while mask != 0:
                    e = _lowest_set_bit(mask)
                    mask = mask & (mask - 1)
                    # Entry e of this lane sits at chunk e // 4, element e % 4.
                    off = ((e >> cutlass.Int32(2)) << cutlass.Int32(7)) + (
                        e & cutlass.Int32(3)
                    )
                    incoming[dst] = _pack_pair(
                        seg_base + lane * 4 + off, _f32_bits(ring[slot + off])
                    )
                    dst = dst + 1
                num_incomers = num_incomers + round_total
                seg = _advance_perm(seg, round_stride, perm_len)
                if (num_incomers >= reconstruct_threshold) & (m + 1 < main_rounds):
                    threshold_bits = self._reconstruct(
                        survivors,
                        cur,
                        incoming,
                        num_incomers,
                        topk,
                        hist,
                        tidx,
                        warp,
                        lane,
                    )
                    threshold = _bits_f32(threshold_bits)
                    cur = cur ^ 1
                    num_incomers = cutlass.Int32(0)

            if num_incomers > 0:
                self._reconstruct(
                    survivors, cur, incoming, num_incomers, topk, hist, tidx, warp, lane
                )
                cur = cur ^ 1
                num_incomers = cutlass.Int32(0)

        # ---- Cluster gather: non-leaders ship survivors to rank 0 ----
        if cutlass.const_expr(cluster_size > 1):
            # Every CTA must have finished scanning before anyone writes into
            # the leader's candidate buffer.
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if rank != 0:
                gather_base = (rank - 1) * max_topk
                for i in range(tidx, max_topk, num_threads):
                    remote = _map_shared_cluster(
                        incoming.iterator + (gather_base + i), cutlass.Int32(0)
                    )
                    _store_shared_cluster_u64(remote, survivors[cur * max_topk + i])
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if rank == 0:
                self._reconstruct(
                    survivors,
                    cur,
                    incoming,
                    cutlass.Int32((cluster_size - 1) * max_topk),
                    topk,
                    hist,
                    tidx,
                    warp,
                    lane,
                )
                cur = cur ^ 1

        if rank == 0:
            if cutlass.const_expr(self.sorted_index):
                if cutlass.const_expr(self.use_radix_sort):
                    cur = self._sort_survivors_radix(
                        survivors, cur, incoming, hist, topk, end, tidx, warp, lane
                    )
                    out_row = _row_view(out, row, topk, cutlass.Int32, 4)
                    if cutlass.const_expr(self.return_values):
                        values_row = _row_view(values, row, topk, cutlass.Float32, 4)
                        for i in range(tidx, topk, num_threads):
                            pair = survivors[cur * max_topk + i]
                            out_row[i] = _pair_index(pair)
                            values_row[i] = _pair_value(pair)
                    else:
                        for i in range(tidx, topk, num_threads):
                            out_row[i] = _pair_index(survivors[cur * max_topk + i])
                else:
                    self._sort_and_store_bitmap(
                        scores,
                        survivors,
                        cur,
                        incoming,
                        ring,
                        hist,
                        out,
                        values,
                        row,
                        topk,
                        end,
                        tidx,
                        warp,
                        lane,
                    )
            else:
                out_row = _row_view(out, row, topk, cutlass.Int32, 4)
                if cutlass.const_expr(self.return_values):
                    values_row = _row_view(values, row, topk, cutlass.Float32, 4)
                    for i in range(tidx, topk, num_threads):
                        pair = survivors[cur * max_topk + i]
                        out_row[i] = _pair_index(pair)
                        values_row[i] = _pair_value(pair)
                else:
                    for i in range(tidx, topk, num_threads):
                        out_row[i] = _pair_index(survivors[cur * max_topk + i])

    # ------------------------------------------------------------------
    # Host launchers
    # ------------------------------------------------------------------
    @cute.jit
    def __call__(
        self,
        scores: cute.Tensor,
        ends: cute.Tensor,
        out: cute.Tensor,
        values: cute.Tensor,
        stream,
    ):
        cluster_size = cutlass.const_expr(self.cluster_size)
        num_rows = scores.shape[0]
        self.kernel_with_values(scores, ends, out, values).launch(
            grid=(cluster_size, num_rows, 1),
            block=(self.num_threads, 1, 1),
            cluster=(
                (cluster_size, 1, 1) if cutlass.const_expr(cluster_size > 1) else None
            ),
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.jit
    def launch_indices_only(
        self,
        scores: cute.Tensor,
        ends: cute.Tensor,
        out: cute.Tensor,
        stream,
    ):
        cluster_size = cutlass.const_expr(self.cluster_size)
        num_rows = scores.shape[0]
        self.kernel_indices_only(scores, ends, out).launch(
            grid=(cluster_size, num_rows, 1),
            block=(self.num_threads, 1, 1),
            cluster=(
                (cluster_size, 1, 1) if cutlass.const_expr(cluster_size > 1) else None
            ),
            stream=stream,
            use_pdl=self.enable_pdl,
        )


# ----------------------------------------------------------------------
# Host side
# ----------------------------------------------------------------------
MAX_TOPK = SUPPORTED_MAX_TOPK[-1]
# Row stride granularity of the score matrix, in elements (16-byte loads).
SCORE_ALIGNMENT = 4


def capacity_for(topk: int) -> int:
    """The smallest compiled survivor capacity that serves ``topk``."""
    for capacity in SUPPORTED_MAX_TOPK:
        if topk <= capacity:
            return capacity
    raise ValueError(f"topk must be in [1, {MAX_TOPK}], got {topk}")


def _incoming_slots_for(capacity: int) -> int:
    return (
        INCOMING_SLOTS
        if capacity <= 2048
        else _TOPK4096_RECONSTRUCT_THRESHOLD + ROUND_ELEMS
    )


def cluster_sizes_for(capacity: int) -> tuple[int, ...]:
    """Cluster sizes whose gathered survivors fit the candidate buffer."""
    slots = _incoming_slots_for(capacity)
    return tuple(c for c in SUPPORTED_CLUSTER_SIZES if (c - 1) * capacity <= slots)


def bitmap_max_width_for(capacity: int) -> int:
    """Maximum row width handled by the in-SMEM bitset index sort."""
    return _incoming_slots_for(capacity) * 64


@functools.cache
def _compiled_selector_cached(
    capacity: int,
    cluster_size: int,
    device_index: int,
    enable_pdl: bool,
    sorted_index: bool,
    return_values: bool,
    use_radix_sort: bool,
):
    rows = cute.sym_int()
    width = cute.sym_int()
    stride = cute.sym_int(divisibility=SCORE_ALIGNMENT)
    topk = cute.sym_int()
    scores = cute.runtime.make_fake_tensor(
        cutlass.Float32, (rows, width), (stride, 1), assumed_align=16
    )
    ends = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (rows,), stride_order=(0,)
    )
    indices = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (rows, topk), stride_order=(1, 0), assumed_align=4
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    selector = DeepSelectTopK(
        capacity,
        cluster_size,
        enable_pdl=enable_pdl,
        sorted_index=sorted_index,
        return_values=return_values,
        use_radix_sort=use_radix_sort,
    )
    # cute.compile targets the current device, not the operands'.
    with torch.cuda.device(device_index):
        if return_values:
            values = cute.runtime.make_fake_compact_tensor(
                cutlass.Float32, (rows, topk), stride_order=(1, 0), assumed_align=4
            )
            return cute.compile(
                selector,
                scores,
                ends,
                indices,
                values,
                stream=stream,
                options="--enable-tvm-ffi",
            )
        return cute.compile(
            selector.launch_indices_only,
            scores,
            ends,
            indices,
            stream=stream,
            options="--enable-tvm-ffi",
        )


def compiled_selector(
    capacity: int,
    cluster_size: int,
    device_index: int,
    enable_pdl: bool,
    *,
    sorted_index: bool,
    return_values: bool,
    use_radix_sort: bool,
):
    """Compile (once per configuration and device) the selector.

    The compiled callable takes ``(scores, ends, indices, values)`` when
    ``return_values=True``, or ``(scores, ends, indices)`` when
    ``return_values=False``, and runs on the caller's current CUDA stream, so
    it is safe to replay inside a CUDA graph once compiled.
    """
    return _compiled_selector_cached(
        capacity,
        cluster_size,
        device_index,
        enable_pdl,
        sorted_index,
        return_values,
        use_radix_sort,
    )


compiled_selector.cache_info = _compiled_selector_cached.cache_info
compiled_selector.cache_clear = _compiled_selector_cached.cache_clear


def warmup(
    capacities: tuple[int, ...],
    device: torch.device,
    *,
    enable_pdl: bool,
    sorted_index: bool,
    return_values: bool,
) -> None:
    """Compile every cluster (and sort-path) variant of the given survivor capacities.

    Call before CUDA-graph capture; compiling inside a capture is not
    possible. ``device`` may be concrete or the index-less
    ``torch.device("cuda")``, which warms the current device. ``enable_pdl``
    selects whether to compile the PDL-enabled variant and must match the
    ``pdl_enabled()`` state used at launch.
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Compile the DeepSelect selector before graph capture")
    if device.type != "cuda":
        raise ValueError(f"device must be a CUDA device, got {device}")
    # Selector calls cache under the concrete index of the scores device, so
    # an index-less device must warm the same key.
    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    radix_modes = (False, True) if sorted_index else (False,)
    for capacity in capacities:
        if capacity not in SUPPORTED_MAX_TOPK:
            raise ValueError(
                f"capacity must be one of {SUPPORTED_MAX_TOPK}, got {capacity}"
            )
        for cluster_size in cluster_sizes_for(capacity):
            for use_radix_sort in radix_modes:
                compiled_selector(
                    capacity,
                    cluster_size,
                    device_index,
                    enable_pdl,
                    sorted_index=sorted_index,
                    return_values=return_values,
                    use_radix_sort=use_radix_sort,
                )


# Rows below this width finish in a couple of rounds; the cluster gather and
# extra compaction would cost more than the split saves.
CLUSTER_MIN_WIDTH = 4 * ROUND_ELEMS


def choose_cluster_size(rows: int, width: int, capacity: int, sm_count: int) -> int:
    """CTAs per row for a launch of ``rows`` rows of ``width`` entries.

    Splitting a row across a cluster pays a gather and one more compaction,
    so it only helps rows of at least ``CLUSTER_MIN_WIDTH`` entries, and
    only while every cluster is resident at once: a GPC holds few clusters,
    and once ``rows * cluster_size`` exceeds roughly 60% of the SMs (80% for
    pairs) a second wave queues up and doubles the time. Measured on an
    H20 (78 SMs): 8-CTA clusters serve up to 6 rows, 4-CTA up to 12, 2-CTA
    up to 32.
    """
    if width < CLUSTER_MIN_WIDTH:
        return 1
    for cluster_size in reversed(cluster_sizes_for(capacity)):
        if cluster_size == 1:
            continue
        budget = sm_count * 5 // 6 if cluster_size == 2 else sm_count * 5 // 8
        if rows * cluster_size <= budget:
            return cluster_size
    return 1


def deepselect_topk(
    scores: torch.Tensor,
    ends: torch.Tensor,
    topk: int,
    *,
    capacity: int,
    cluster_size: int,
    sorted_index: bool,
    return_values: bool,
    indices: torch.Tensor | None = None,
    values: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Indices (and optionally values) of the ``topk`` largest entries per row.

    Args:
        scores: CUDA FP32 ``[rows, width]`` with unit column stride, a row
            stride that is a multiple of ``SCORE_ALIGNMENT`` elements and a
            16-byte aligned base. Entries at or past a row's end are never
            used, but the row's storage must extend to the next multiple of
            ``SCORE_ALIGNMENT`` (any padded stride does).
        ends: CUDA int32 ``[rows]``; row ``r`` selects among its first
            ``ends[r]`` entries (clamped to ``[0, width]``).
        topk: Entries to select per row, in ``[1, capacity]``.
        capacity: Compiled survivor capacity, one of ``SUPPORTED_MAX_TOPK``;
            :func:`capacity_for` gives the smallest that serves ``topk``.
        cluster_size: CTAs cooperating on one row, one of
            :func:`cluster_sizes_for` the capacity; see
            :func:`choose_cluster_size`. Callers requiring batch-invariant
            tie breaking (e.g. ``rl-bitwise``) must pass a fixed
            ``cluster_size=1``.
        sorted_index: When True, emit valid winning column indices in strictly
            ascending order with ``-1`` placeholders compacted to the tail.
            When False, emit unsorted indices (shortcut rows emit
            ``0 .. ends[r] - 1`` with NaN placeholders left in place).
        return_values: When True, populate and return the matching FP32 scores
            alongside ``indices``. When False, omit value writes and return
            ``(indices, None)``.
        indices: Optional CUDA int32 contiguous ``[rows, topk]`` destination.
        values: Optional CUDA FP32 contiguous ``[rows, topk]`` destination.
            Must be None when ``return_values`` is False.

    Returns:
        ``(indices, values)`` when ``return_values`` is True, or
        ``(indices, None)`` when ``return_values`` is False. Ties at the k-th
        value break arbitrarily but deterministically for a given
        ``(capacity, cluster_size)``, so ``-inf`` masking pads may be selected
        when fewer than ``topk`` finite entries exist; callers filter those by
        value. NaN entries are never selected: each one yields ``(-1, -inf)``.
    """
    if scores.ndim != 2 or scores.dtype != torch.float32 or not scores.is_cuda:
        raise ValueError("scores must be a CUDA FP32 [rows, width] matrix")
    rows, width = scores.shape
    stride0, stride1 = scores.stride()
    if (
        stride1 != 1
        or stride0 & (SCORE_ALIGNMENT - 1)
        or stride0 < width
        or scores.data_ptr() & (SCORE_ALIGNMENT * 4 - 1)
    ):
        raise ValueError(
            f"scores rows must be unit-stride with a stride multiple of {SCORE_ALIGNMENT} "
            "elements from a 16-byte aligned base"
        )
    device = scores.device
    if ends.shape != (rows,) or ends.dtype != torch.int32 or not ends.is_contiguous():
        raise ValueError("ends must be contiguous int32 [rows]")
    if ends.device != device:
        raise ValueError("ends must live on the scores device")
    if capacity not in _VALID_CAPACITIES or not 1 <= topk <= capacity:
        raise ValueError(
            f"capacity must be one of {SUPPORTED_MAX_TOPK} and at least topk, "
            f"got capacity {capacity} for topk {topk}"
        )
    incoming_slots = _incoming_slots_for(capacity)
    if (
        cluster_size not in _VALID_CLUSTER_SIZES
        or (cluster_size - 1) * capacity > incoming_slots
    ):
        raise ValueError(
            f"cluster_size {cluster_size} is not available for capacity {capacity}: "
            f"choose from {cluster_sizes_for(capacity)}"
        )
    if not return_values and values is not None:
        raise ValueError("values must be None when return_values is False")
    out_shape = (rows, topk)
    if indices is None:
        indices = torch.empty(out_shape, dtype=torch.int32, device=device)
    elif (
        indices.shape != out_shape
        or indices.dtype != torch.int32
        or not indices.is_contiguous()
        or indices.device != device
    ):
        raise ValueError(
            f"indices must be a contiguous {torch.int32} [rows, topk] tensor on the scores device"
        )
    if return_values:
        if values is None:
            values = torch.empty(out_shape, dtype=torch.float32, device=device)
        elif (
            values.shape != out_shape
            or values.dtype != torch.float32
            or not values.is_contiguous()
            or values.device != device
        ):
            raise ValueError(
                f"values must be a contiguous {torch.float32} [rows, topk] tensor on the scores device"
            )
    if rows == 0:
        return indices, values
    use_radix_sort = sorted_index and width > incoming_slots * 64
    compiled = _compiled_selector_cached(
        capacity,
        cluster_size,
        device.index,
        pdl_enabled(),
        sorted_index,
        return_values,
        use_radix_sort,
    )
    if return_values:
        compiled(scores, ends, indices, values)
        return indices, values
    compiled(scores, ends, indices)
    return indices, None
