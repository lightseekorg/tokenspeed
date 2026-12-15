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

"""Multi-token KDA verify with its producers and output norm, in CuTe DSL.

Contract: the split producers (the gate projection ``f_a @ f_b.T`` and
``kda_verify_conv_update``) followed by ``kda_recoverssm_verify`` for windows
of 2 to 16 tokens, in one launch, and with the layer's output norm the gated
RMSNorm after it. Outputs and records match theirs, convolution taps are read
from the slot's QKV ring, the raw pre-convolution rows are appended to the ring
for commit, and the checkpoint is read only.

The window math and its shared-memory layout are RecoverSsmVerify's: one CTA
per (value tile, request, head). The C = 128 / VT tiles of a head form a
cluster that shares the producers. CTA r convolves q and k channels
[r VT, (r + 1) VT) and its own v tile, projects the gate for keys
[r VT, (r + 1) VT), and stores the BF16 rows, rounded as the split producers
store them, into the token rows of every CTA of the cluster. A whole-head tile
(VT = 128) instead projects the gate on tensor cores from f_b fragments it
holds in registers, which keeps its footprint at two CTAs per SM. With the output
norm, each warp of 32 value channels stores its tokens' sums of squares to
every CTA of the cluster, and each CTA adds the head's four sums in order,
as the one-token kernel does. Both exchanges are asynchronous stores that
the receiving CTA's mbarrier counts, so a CTA waits only for its own rows.

A whole-head tile of an FP32 checkpoint multiplies on tensor cores instead
(``tensor_product``): the tile and the factored and history rows times M as
two 1xTF32 tcgen05 MMA chains into TMEM, while the norms, coefficients and
solve stay FP32.

Before the programmatic dependency wait a CTA reads only what the previous
launch does not write: the batch layout, its checkpoint tile and f_b rows
(bulk copies into shared memory, or a whole-head tile's MMA fragments into
registers), the ring taps and history, and the gate and norm parameters. Those
loads are first used after the wait, and every read of the projection rows is
issued right after it.
"""

from __future__ import annotations

import functools

import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cuda.bindings.driver import CUstream
from cutlass import BFloat16, Float32, Int32, Int64, TFloat32, const_expr, cute
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import OperandMajorMode, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental.cuda import tensor_map as tmap
from quack.compile_utils import make_fake_tensor
from tokenspeed_kernel.ops.attention.kda import (
    KdaOutputNorm,
    KdaQkvRing,
    KdaRetainedHistory,
)
from tokenspeed_kernel.ops.attention.kda._cute_dsl.fused_verify_step import (
    _DTYPES,
    CONV_TAPS,
    _bf16,
    _check_output,
    _check_output_norm,
    _silu,
    _transpose_sum,
    fused_verify_step_supported,
)
from tokenspeed_kernel.ops.attention.kda._cute_dsl.recoverssm_verify import (
    FACTORED_DECAY,
    THREADS,
    RecoverSsmVerify,
    _asm,
    _bulk_load,
    _div,
    _exp,
    _ldg_b32x2,
    _ldg_b32x4,
    _ldg_f32_if,
    _lds_bf16x4,
    _lds_f32x4,
    _load,
    _make_s0_f32_tmap,
    _make_s0_tmap,
    _round_up,
    _rsqrt,
    _smem_desc_s64b,
    _store_if,
    _sts_b32x4,
    _tcgen05_mma_k32_bf16,
    _tma_load_3d,
    _tma_load_4d_evict_first,
    _tma_s0_f32_supported,
    _tma_s0_supported,
    _tmem_alloc,
    _tmem_dealloc,
    _tmem_fence_after_sync,
    _tmem_fence_before_sync,
    _tmem_ld_x8_f32,
    _tmem_relinquish_alloc_permit,
    _tmem_wait_ld,
    _unpack,
    _unpack_bf16x4,
    _value_tile_rows,
)
from tokenspeed_kernel.platform import ArchVersion, current_platform, pdl_enabled

__all__ = [
    "fused_verify_window",
    "fused_verify_window_ctas",
    "fused_verify_window_serves",
    "fused_verify_window_supported",
]

DIM = 128
GATE_RANK = 128
MAX_WINDOW = 16
# Past window 8 the 32-row fused kernel loses to split producers once
# batch_size * num_heads exceeds 192 (GB300 cold-L2 CUDA Graph sweep).
WIDE_WINDOW_MAX_PAIRS = 192
# The head's value channels in groups of one warp; the norm adds their sums in order.
NORM_GROUPS = DIM // 32
# TMEM columns a tensor-core product allocates (the hardware minimum; it uses at most 32).
PRODUCT_TMEM_COLUMNS = 32


from tokenspeed_kernel.ops.attention.kda._cute_dsl.retained import (
    applied_length,
    fake_retained_arguments,
    retained_arguments,
    retained_count,
    retained_row,
)


@dsl_user_op
def _store_shared_bf16(byte_addr: Int32, value: Float32, *, loc=None, ip=None):
    """Store an FP32 value in shared memory as BF16, rounded to nearest."""
    _asm(
        None,
        [Int32(byte_addr), Float32(value)],
        "{ .reg .b16 x; cvt.rn.bf16.f32 x, $1; st.shared.b16 [$0], x; }",
        "r,f,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _copy_shared_to_global_b128(
    live: Int32, src_byte_addr: Int32, dst_byte_addr: Int64, *, loc=None, ip=None
):
    """Copy 16 bytes from shared to global memory when live."""
    _asm(
        None,
        [Int32(live), Int32(src_byte_addr), Int64(dst_byte_addr)],
        "{ .reg .pred p; .reg .b32 a, b, c, d; setp.ne.b32 p, $0, 0; "
        "@p ld.shared.v4.b32 {a, b, c, d}, [$1]; "
        "@p st.global.v4.b32 [$2], {a, b, c, d}; }",
        "r,r,l,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _push_peer_f32(
    byte_addr: Int32,
    peer: Int32,
    value: Float32,
    barrier_addr: Int32,
    *,
    loc=None,
    ip=None,
):
    """Store an FP32 value into cluster CTA ``peer``, counted on its mbarrier.

    ``byte_addr`` and ``barrier_addr`` are this CTA's shared-memory addresses
    of the destination and of the mbarrier that counts its four bytes.
    """
    _asm(
        None,
        [Int32(byte_addr), Int32(peer), Float32(value), Int32(barrier_addr)],
        "{ .reg .b32 a, m, v; mapa.shared::cluster.u32 a, $0, $1; "
        "mapa.shared::cluster.u32 m, $3, $1; mov.b32 v, $2; "
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [a], v, [m]; }",
        "r,r,f,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _push_peer_b32(
    byte_addr: Int32,
    peer: Int32,
    word: Int32,
    barrier_addr: Int32,
    *,
    loc=None,
    ip=None,
):
    """Store a 32-bit word into cluster CTA ``peer``, counted on its mbarrier.

    ``byte_addr`` and ``barrier_addr`` are this CTA's shared-memory addresses
    of the destination and of the mbarrier that counts its four bytes.
    """
    _asm(
        None,
        [Int32(byte_addr), Int32(peer), Int32(word), Int32(barrier_addr)],
        "{ .reg .b32 a, m; mapa.shared::cluster.u32 a, $0, $1; "
        "mapa.shared::cluster.u32 m, $3, $1; "
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [a], $2, [m]; }",
        "r,r,r,r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _pack_bf16x2(low: Float32, high: Float32, *, loc=None, ip=None) -> Int32:
    """Two FP32 values that are BF16 numbers, packed low first."""
    return Int32(
        _asm(
            T.i32(),
            [Float32(high), Float32(low)],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _mma_bf16(a, b, c, *, loc=None, ip=None):
    """One m16n8k16 BF16 tensor-core product with FP32 accumulation: ``a @ b + c``.

    ``a`` holds a lane's four A words, ``b`` its two B words and ``c`` its four
    accumulators, in the PTX fragment layout of ``mma.m16n8k16``.
    """
    value = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int32(x) for x in a] + [Int32(x) for x in b] + [Float32(x) for x in c],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        False,
        loc,
        ip,
    )
    return _unpack(value, 4, loc, ip)


@dsl_user_op
def _store_shared_f32(byte_addr: Int32, value: Float32, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(byte_addr), Float32(value)],
        "st.shared.f32 [$0], $1;",
        "r,f,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _copy_async_16(dst_byte_addr: Int32, src_byte_addr: Int64, *, loc=None, ip=None):
    """Start copying 16 bytes from global to shared memory (``cp.async``)."""
    _asm(
        None,
        [Int32(dst_byte_addr), Int64(src_byte_addr)],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _arrive_when_copied(barrier_addr: Int32, *, loc=None, ip=None):
    """Arrive on the mbarrier once this thread's ``cp.async`` copies have landed."""
    _asm(
        None,
        [Int32(barrier_addr)],
        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];",
        "r,~{memory}",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _round_tf32(x: Float32, *, loc=None, ip=None) -> Float32:
    """``x`` rounded to the nearest TF32 value, ties away from zero."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(x)],
            "{ .reg .b32 t; cvt.rna.tf32.f32 t, $1; mov.b32 $0, t; }",
            "=f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def _select(condition: Int32, a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """``a`` where ``condition`` is nonzero, else ``b``."""
    return Float32(
        _asm(
            T.f32(),
            [Int32(condition), Float32(a), Float32(b)],
            "{ .reg .pred p; setp.ne.b32 p, $1, 0; selp.f32 $0, $2, $3, p; }",
            "=f,r,f,f",
            False,
            loc,
            ip,
        )
    )


@cute.jit
def _scattered_warp_sums(values, lane: Int32) -> Float32:
    """Reduce 16 values per lane over the warp; lanes 2 i and 2 i + 1 end with the sum of values[i].

    Each exchange step keeps the half of the values its lane bit selects and
    adds the partner's copy of it (16 shuffles instead of 16 full reductions).
    """
    sums = list(values)
    for offset in (16, 8, 4, 2):
        half = len(sums) // 2
        upper = Int32((lane & offset) != 0)
        kept = []
        for i in cutlass.range_constexpr(half):
            keep = _select(upper, sums[i + half], sums[i])
            send = _select(upper, sums[i], sums[i + half])
            kept.append(
                keep
                + cute.arch.shuffle_sync_bfly(
                    send, offset=offset, mask=-1, mask_and_clamp=31
                )
            )
        sums = kept
    return sums[0] + cute.arch.shuffle_sync_bfly(
        sums[0], offset=1, mask=-1, mask_and_clamp=31
    )


@dsl_user_op
def _tcgen05_fence(after: bool, *, loc=None, ip=None):
    """Order tcgen05 operations after (``after``) or before a thread synchronization."""
    kind = "after" if after else "before"
    _asm(None, [], f"tcgen05.fence::{kind}_thread_sync;", "", True, loc, ip)


@dsl_user_op
def _tmem_load_row16(taddr: Int32, *, loc=None, ip=None):
    """Sixteen FP32 columns of this thread's TMEM lane from ``taddr``, waited for."""
    outputs = ",".join(f"${i}" for i in range(16))
    value = _asm(
        llvm.StructType.get_literal([T.f32()] * 16),
        [Int32(taddr)],
        f"tcgen05.ld.sync.aligned.32x32b.x16.b32 {{{outputs}}}, [$16]; "
        "tcgen05.wait::ld.sync.aligned;",
        "=f," * 16 + "r",
        True,
        loc,
        ip,
    )
    return _unpack(value, 16, loc, ip)


class FusedVerifyWindow(RecoverSsmVerify):
    """Multi-token verify with fused producers for one head count, window and value tile.

    ``tensor_product`` (whole-head tiles only) multiplies on tensor cores
    (``_project_window_on_tensor_cores``).
    ``smem_floor`` limits CTA residency except for tensor products, which
    use it only to select gate weight prefetching. ``copy_records``
    (64-row tiles with room for records only) bulk-copies each accepted
    record's key, decay and this tile's U into shared memory, instead of an
    L2 prefetch and per-thread register loads; ``_copies_records`` decides it.
    """

    def __init__(
        self,
        heads: int,
        window: int,
        value_tile_rows: int,
        capacity: int,
        bounded_gate: bool,
        factored: bool,
        gated_norm: bool,
        smem_floor: int,
        copy_records: bool,
        enable_pdl: bool,
        tensor_product: bool,
        compile_row_pitch: bool = False,
        *,
        state_is_f32: bool,
        state_aligned_16b: bool,
    ) -> None:
        super().__init__(
            DIM,
            DIM,
            window,
            value_tile_rows,
            capacity,
            bounded_gate,
            factored,
            state_is_f32=state_is_f32,
            state_aligned_16b=state_aligned_16b,
        )
        self.use_tma_s0_f32 = bool(
            tensor_product and state_is_f32 and state_aligned_16b
        )
        self.enable_pdl = enable_pdl
        self.heads = heads
        self.width = heads * DIM
        # Compile contiguous row pitch as an INT32 constant when enabled to avoid
        # INT64 stride math on tap/ring addresses (row < R = W + 3 cannot overflow).
        self.row_pitch = 3 * self.width if compile_row_pitch else None
        self.cluster = DIM // value_tile_rows
        self.gated_norm = gated_norm
        # Staging a whole head's f_b or ring rows would cost the CTA its second slot per SM.
        self.tensor_gate = value_tile_rows == DIM
        # On the Blackwell TMA+MMA path, stream f_b via 1x 8 KiB 64B-swizzled 3D TMA
        # into shared.tile[0..8KB) + 2 KiB f_a at [8KB..10KB) (fits inside tile <= 14 KiB),
        # and eliminate token_gate (-1.25 KiB) since raw_g stays in registers -> 6 CTAs/SM!
        self.use_tma_gate = self.use_tma_s0 and self.tensor_gate
        if self.use_tma_gate:
            gate_tile_words = 2560  # 8 KiB 1-stage f_b + 2 KiB f_a
            if gate_tile_words > self.tile_words:
                self.smem_bytes += 4 * (gate_tile_words - self.tile_words)
                self.tile_words = gate_tile_words
            # Drop unused token_gate slot (raw_g stays in registers from TMEM).
            old_tokens = self.token_elems
            self.token_v = 2 * window * DIM
            self.token_elems = window * (2 * DIM + value_tile_rows)
            self.smem_bytes -= 2 * (old_tokens - self.token_elems)
        # Stage raw QKV ring rows in SMEM for 64-row tiles so stores coalesce into
        # 16-byte writes after the barrier; candidate t sits at ``token_ring + t * 3 * VT``.
        self.stage_ring = value_tile_rows == 64
        if self.stage_ring:
            self.token_ring = _round_up(self.token_elems, 64)
            staged = self.token_ring + 3 * value_tile_rows * window
            self.smem_bytes += 2 * (staged - self.token_elems)
            self.token_elems = staged
        # Channel c < 3 VT of a CTA: q, k, then v channels value_start + c % VT.
        self.conv_items = (3 * value_tile_rows + THREADS - 1) // THREADS
        if not self.tensor_gate:
            # The CTA's f_b rows, staged before the dependency wait past the
            # checkpoint rows of the tile, which phase 1 fills only after the
            # gate projection.
            weight_words = value_tile_rows * GATE_RANK // 2
            tile_words = max(self.tile_words, value_tile_rows * DIM + weight_words)
            self.smem_bytes += 4 * (tile_words - self.tile_words)
            self.tile_words = tile_words
        if copy_records:
            assert value_tile_rows == 64 and self.history_rows > 0
            self.copy_records = True
            self.record_keys = 0
            self.record_decays = self.history_rows * DIM
            self.record_us = 2 * self.history_rows * DIM
            self.record_words = self.record_us + self.history_rows * value_tile_rows
            # The region, its alignment and the records' mbarrier.
            self.smem_bytes += 4 * self.record_words + 128 + 8
        if not tensor_product:
            self.smem_bytes = max(self.smem_bytes, smem_floor)
        # Where a tile starts its key channel's loads of the records' keys and
        # decays, so they fly before phase 1 uses them (phase 1 used to wait
        # on them, 0.2-0.4 us of a T 4 batch-1 layer with records on GB300).
        # A 32-row tile starts them after the gate projection, a 64-row tile
        # after its row loads when its u load early too (after the gate
        # projection they slowed it 3-5% without records; at T 8, its product
        # registers already many, they slowed a batch-16 round 2-3%), and a
        # 128-row tile at the gate for tensor products or with the CTA
        # (``early_history_loads``) for scalar products; otherwise
        # phase 1 loads them.
        # Copied records need neither.
        self.history_channel_start = None
        if self.copy_records:
            pass
        elif self.history_rows > 0 and value_tile_rows == 32:
            self.history_channel_start = "gate"
        elif (self.use_tma_s0 or tensor_product) and self.history_rows > 0:
            self.history_channel_start = "gate"
        elif value_tile_rows == 64 and self.preload_history_us:
            self.history_channel_start = "rows"
        self.preload_history_channel = self.history_channel_start is not None
        if gated_norm:
            self.norm_words = _round_up(NORM_GROUPS * window, 4)
            self.smem_bytes += 4 * self.norm_words + 16
        # The tensor-core product's N, M's columns padded to the M = 128 MMA's multiple of 16.
        self.mma_width = _round_up(2 * window, 16)
        # Its small MMA's A rows (factored, then history); warp 0 reads their products.
        self.small_rows = self.extra_rows + self.history_rows
        self.max_records = max(capacity - window, 0)
        self.stage_qg_in_columns = False
        if tensor_product:
            assert value_tile_rows == DIM and factored and not copy_records
            assert self.small_rows <= 32
            self.tensor_product = True
            # Slot 0 holds the small rows until their commit, then K tiles 1, 3.
            # Slot 1 holds K tiles 0, 2. Both start on 1 KiB boundaries.
            self.early_history_loads = False
            self.tile_words = 2 * DIM * 32
            self.column_words = self.mma_width * (2 if self.history_rows else 1)
            # D aliases the retired plain B; no separate total-decay vector.
            self.history_words = self.history_rows * self.padded_columns
            assert self.history_words <= DIM * self.mma_width
            assert NORM_GROUPS * 2 * window <= 2 * window * window
            # Match _allocate_shared: tile and columns are multiples of 1 KiB,
            # tokens start at 128 B, then norm, TMEM pointer and eight barriers.
            assert self.token_elems == 4 * window * DIM
            full_smem = (
                4 * (self.tile_words + DIM * self.column_words)
                + _round_up(4 * self.sums.words, 128)
                + 2 * self.token_elems
                + 4 * self.norm_words
                + 16
                + 8 * 8
            )
            # Budget 56 KiB per CTA including driver overhead for four CTAs per SM.
            self.stage_qg_in_columns = _round_up(full_smem + 1024, 128) > 57344
            self.smem_bytes = full_smem
            if self.stage_qg_in_columns:
                # Q and gate can share each warp's slice of B until phase 1.
                self.token_k = 0
                self.token_v = window * DIM
                self.token_elems = 2 * window * DIM
                self.smem_bytes -= 4 * window * DIM
        # A grid of one to two CTAs per SM can afford both halves of f_b.
        self.preload_gate_weights = bool(
            not self.use_tmem and (not self.tensor_product or smem_floor != 0)
        )

    def _ring_row_offset(self, row: Int32, qkv_ring_row_stride: Int64):
        """Elements from a slot's first ring row to its row ``row``."""
        if self.row_pitch is not None:
            return row * Int32(self.row_pitch)
        return Int64(row) * qkv_ring_row_stride

    @cute.jit
    def _publish_pairs(self, row_addr: Int32, values, lane: Int32, barrier_addr: Int32):
        """Publish a lane pair's BF16 values of each token to every CTA of the cluster.

        ``values[t]`` belongs at element ``t * K`` past ``row_addr`` (which
        includes this lane's element), and lane ``l ^ 1`` holds the adjacent
        element; the lane whose parity matches the token's stores the pair as
        one word, counted on the receiving CTA's mbarrier.
        """
        K = self.key_dim
        odd = lane % 2
        pair_addr = row_addr - odd * 2
        partners = [
            cute.arch.shuffle_sync_bfly(v, offset=1, mask=-1, mask_and_clamp=31)
            for v in values
        ]
        for j in cutlass.range_constexpr((len(values) + 1) // 2):
            t = 2 * j + odd
            own = values[2 * j]
            partner = partners[2 * j]
            if const_expr(2 * j + 1 < len(values)):
                own = values[2 * j + 1] if odd != 0 else values[2 * j]
                partner = partners[2 * j + 1] if odd != 0 else partners[2 * j]
            low = partner if odd != 0 else own
            high = own if odd != 0 else partner
            word = _pack_bf16x2(low, high)
            if t < len(values):
                for peer in cutlass.range_constexpr(self.cluster):
                    _push_peer_b32(
                        pair_addr + t * K * 2, Int32(peer), word, barrier_addr
                    )

    def _product_mma(self):
        # Setting ACCUMULATE rebinds the atom's IR value. Never carry that
        # value out of a warp-local branch to a later issue group.
        return sm100_utils.make_trivial_tiled_mma(
            Float32,
            Float32,
            OperandMajorMode.K,
            OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.ONE,
            (DIM, self.mma_width),
            tcgen05.OperandSource.SMEM,
        )

    @cute.jit
    def __call__(
        self,
        qkv: cute.Tensor,
        conv_weights: cute.Tensor,
        qkv_ring: cute.Tensor,
        qkv_ring_heads: cute.Tensor,
        f_a: cute.Tensor,
        f_b: cute.Tensor,
        beta: cute.Tensor,
        a_log: cute.Tensor,
        dt_bias: cute.Tensor,
        retained: tuple,
        correction: cute.Tensor,
        out: cute.Tensor,
        query_start_loc: cute.Tensor,
        state_indices: cute.Tensor,
        gate: cute.Tensor | None,
        norm_weight: cute.Tensor | None,
        lower_bound: Float32,
        norm_eps: Float32,
        stream: CUstream,
    ):
        gate_ptr = None
        norm_weight_ptr = None
        gate_token_stride = Int64(0)
        if const_expr(self.gated_norm):
            gate_ptr = gate.iterator
            norm_weight_ptr = norm_weight.iterator
            gate_token_stride = gate.stride[0]
        tiled_mma = a_layout = b_layout = small_layout = None
        if const_expr(self.tensor_product):
            tiled_mma = self._product_mma()
            shape = (DIM, self.mma_width, DIM)
            a_layout = sm100_utils.make_smem_layout_a(
                tiled_mma, (DIM, self.mma_width, 32), Float32, 1
            )
            b_layout = sm100_utils.make_smem_layout_b(tiled_mma, shape, Float32, 1)
            # A's layout with key blocks of small_rows rows: rows past them read other rows, unused.
            small_layout = cute.make_layout(
                ((DIM, 8), 1, (4, DIM // 32), 1),
                stride=((32, 1), 0, (8, self.small_rows * 32), 0),
            )
        args = (
            qkv.iterator,
            conv_weights.iterator,
            qkv_ring.iterator,
            qkv_ring_heads,
            f_a.iterator,
            f_b.iterator,
            beta.iterator,
            a_log.iterator,
            dt_bias.iterator,
            retained,
            correction.iterator,
            out.iterator,
            query_start_loc.iterator,
            state_indices.iterator,
            gate_ptr,
            norm_weight_ptr,
            lower_bound,
            norm_eps,
            qkv.stride[0],
            qkv_ring.stride[0],
            qkv_ring.stride[1],
            f_a.stride[0],
            beta.stride[0],
            correction.stride[0],
            correction.stride[1],
            correction.stride[2],
            out.stride[0],
            gate_token_stride,
        )
        grid = [self.cluster, state_indices.shape[0], self.heads]
        if const_expr(self.use_tma_s0):
            s0_tmap = _make_s0_tmap(retained[0])
            fb_tmap = tmap.create_tensor_map_tiled(
                global_address=f_b.iterator.toint(),
                dtype=BFloat16,
                global_dims=(GATE_RANK, DIM, Int32(self.heads)),
                global_strides=(
                    Int64(GATE_RANK * 2 // 16),
                    Int64(DIM * GATE_RANK * 2 // 16),
                ),
                box_dims=(32, DIM, 1),
                swizzle=tmap.TensorMapSwizzle.s64b,
                l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
            )
            self.kernel_tma(s0_tmap, fb_tmap, *args).launch(
                grid=grid,
                block=[THREADS, 1, 1],
                cluster=[self.cluster, 1, 1],
                smem=self.smem_bytes,
                stream=stream,
                use_pdl=self.enable_pdl,
            )
        elif const_expr(self.use_tma_s0_f32):
            s0_tmap = _make_s0_f32_tmap(retained[0])
            self.kernel_tma_f32(
                s0_tmap, *args, tiled_mma, a_layout, b_layout, small_layout
            ).launch(
                grid=grid,
                block=[THREADS, 1, 1],
                cluster=[self.cluster, 1, 1],
                smem=self.smem_bytes,
                stream=stream,
                use_pdl=self.enable_pdl,
            )
        else:
            self.kernel(*args, tiled_mma, a_layout, b_layout, small_layout).launch(
                grid=grid,
                block=[THREADS, 1, 1],
                cluster=[self.cluster, 1, 1],
                smem=self.smem_bytes,
                stream=stream,
                use_pdl=self.enable_pdl,
            )

    @cute.kernel
    def kernel_tma(
        self,
        s0_tmap: cutlass.GridConstant[tmap.TensorMap],
        fb_tmap: cutlass.GridConstant[tmap.TensorMap],
        qkv,
        conv_weights,
        qkv_ring,
        qkv_ring_heads,
        f_a,
        f_b,
        beta,
        a_log,
        dt_bias,
        retained: tuple,
        correction,
        out,
        query_start_loc,
        state_indices,
        gate,
        norm_weight,
        lower_bound: Float32,
        norm_eps: Float32,
        qkv_token_stride: Int64,
        qkv_ring_slot_stride: Int64,
        qkv_ring_row_stride: Int64,
        f_a_token_stride: Int64,
        beta_token_stride: Int64,
        correction_slot_stride: Int64,
        correction_head_stride: Int64,
        correction_position_stride: Int64,
        out_token_stride: Int64,
        gate_token_stride: Int64,
    ):
        self._kernel_body(
            s0_tmap,
            fb_tmap,
            qkv,
            conv_weights,
            qkv_ring,
            qkv_ring_heads,
            f_a,
            f_b,
            beta,
            a_log,
            dt_bias,
            retained,
            correction,
            out,
            query_start_loc,
            state_indices,
            gate,
            norm_weight,
            lower_bound,
            norm_eps,
            qkv_token_stride,
            qkv_ring_slot_stride,
            qkv_ring_row_stride,
            f_a_token_stride,
            beta_token_stride,
            correction_slot_stride,
            correction_head_stride,
            correction_position_stride,
            out_token_stride,
            gate_token_stride,
            None,
            None,
            None,
            None,
        )

    @cute.kernel
    def kernel_tma_f32(
        self,
        s0_tmap: cutlass.GridConstant[tmap.TensorMap],
        qkv,
        conv_weights,
        qkv_ring,
        qkv_ring_heads,
        f_a,
        f_b,
        beta,
        a_log,
        dt_bias,
        retained: tuple,
        correction,
        out,
        query_start_loc,
        state_indices,
        gate,
        norm_weight,
        lower_bound: Float32,
        norm_eps: Float32,
        qkv_token_stride: Int64,
        qkv_ring_slot_stride: Int64,
        qkv_ring_row_stride: Int64,
        f_a_token_stride: Int64,
        beta_token_stride: Int64,
        correction_slot_stride: Int64,
        correction_head_stride: Int64,
        correction_position_stride: Int64,
        out_token_stride: Int64,
        gate_token_stride: Int64,
        tiled_mma,
        a_layout,
        b_layout,
        small_layout,
    ):
        self._kernel_body(
            s0_tmap,
            None,
            qkv,
            conv_weights,
            qkv_ring,
            qkv_ring_heads,
            f_a,
            f_b,
            beta,
            a_log,
            dt_bias,
            retained,
            correction,
            out,
            query_start_loc,
            state_indices,
            gate,
            norm_weight,
            lower_bound,
            norm_eps,
            qkv_token_stride,
            qkv_ring_slot_stride,
            qkv_ring_row_stride,
            f_a_token_stride,
            beta_token_stride,
            correction_slot_stride,
            correction_head_stride,
            correction_position_stride,
            out_token_stride,
            gate_token_stride,
            tiled_mma,
            a_layout,
            b_layout,
            small_layout,
        )

    @cute.kernel
    def kernel(
        self,
        qkv,
        conv_weights,
        qkv_ring,
        qkv_ring_heads,
        f_a,
        f_b,
        beta,
        a_log,
        dt_bias,
        retained: tuple,
        correction,
        out,
        query_start_loc,
        state_indices,
        gate,
        norm_weight,
        lower_bound: Float32,
        norm_eps: Float32,
        qkv_token_stride: Int64,
        qkv_ring_slot_stride: Int64,
        qkv_ring_row_stride: Int64,
        f_a_token_stride: Int64,
        beta_token_stride: Int64,
        correction_slot_stride: Int64,
        correction_head_stride: Int64,
        correction_position_stride: Int64,
        out_token_stride: Int64,
        gate_token_stride: Int64,
        tiled_mma,
        a_layout,
        b_layout,
        small_layout,
    ):
        self._kernel_body(
            None,
            None,
            qkv,
            conv_weights,
            qkv_ring,
            qkv_ring_heads,
            f_a,
            f_b,
            beta,
            a_log,
            dt_bias,
            retained,
            correction,
            out,
            query_start_loc,
            state_indices,
            gate,
            norm_weight,
            lower_bound,
            norm_eps,
            qkv_token_stride,
            qkv_ring_slot_stride,
            qkv_ring_row_stride,
            f_a_token_stride,
            beta_token_stride,
            correction_slot_stride,
            correction_head_stride,
            correction_position_stride,
            out_token_stride,
            gate_token_stride,
            tiled_mma,
            a_layout,
            b_layout,
            small_layout,
        )

    @cute.jit
    def _kernel_body(
        self,
        s0_tmap,
        fb_tmap,
        qkv,
        conv_weights,
        qkv_ring,
        qkv_ring_heads,
        f_a,
        f_b,
        beta,
        a_log,
        dt_bias,
        retained: tuple,
        correction,
        out,
        query_start_loc,
        state_indices,
        gate,
        norm_weight,
        lower_bound: Float32,
        norm_eps: Float32,
        qkv_token_stride: Int64,
        qkv_ring_slot_stride: Int64,
        qkv_ring_row_stride: Int64,
        f_a_token_stride: Int64,
        beta_token_stride: Int64,
        correction_slot_stride: Int64,
        correction_head_stride: Int64,
        correction_position_stride: Int64,
        out_token_stride: Int64,
        gate_token_stride: Int64,
        tiled_mma,
        a_layout,
        b_layout,
        small_layout,
    ):
        K = self.key_dim
        V = self.value_dim
        W = self.window
        VT = self.value_tile_rows
        P = self.width
        tidx, _, _ = cute.arch.thread_idx()
        value_tile, request, head = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        shared = self._allocate_shared()
        value_start = value_tile * VT

        # The batch layout, the checkpoint, the convolution history and the
        # weights were written before this forward, not by the previous launch.
        token_start = Int64(_load(query_start_loc, request))
        valid_tokens = Int32(Int64(_load(query_start_loc, request + 1)) - token_start)
        page = Int64(_load(state_indices, request))
        live_page, slot = retained_row(retained, request)
        # The prepare's snapshot: the ring row of this request's first candidate.
        qkv_ring_head = Int32(qkv_ring_heads[Int64(request)])
        # A page past the checkpoint pool is padding, like a nonpositive one.
        live = (
            (page > 0)
            & (page < retained[0].shape[0])
            & (live_page > 0)
            & (live_page < retained[0].shape[0])
            & (slot >= 0)
            & (slot < retained[1].shape[0])
            & (valid_tokens > 0)
        )
        if tidx == 0:
            if const_expr(self.tensor_product):
                # Four single-use copy completions followed by two slot releases.
                for kt in cutlass.range_constexpr(4):
                    cute.arch.mbarrier_init(
                        shared.s0_barriers + kt, 1 if self.use_tma_s0_f32 else THREADS
                    )
                for bi in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(shared.s0_barriers + 4 + bi, 1)
                    cute.arch.mbarrier_init(shared.mma_barriers + bi, 1)
            else:
                cute.arch.mbarrier_init(shared.state_barrier, 1)
                cute.arch.mbarrier_init(shared.weight_barrier, 1)
            if const_expr(self.use_tma_s0):
                for bi in cutlass.range_constexpr(3):
                    cute.arch.mbarrier_init(shared.s0_barriers + bi, 1)
            if const_expr(self.use_tma_gate):
                for bi in cutlass.range_constexpr(3):
                    cute.arch.mbarrier_init(shared.fb_barriers + bi, 1)
            if const_expr(self.copy_records):
                cute.arch.mbarrier_init(shared.records_barrier, 1)
            if const_expr(self.cluster > 1):
                cute.arch.mbarrier_init(shared.token_barrier, 1)
                # The cluster's q, k and gate rows of every token land on it.
                cute.arch.mbarrier_arrive_and_expect_tx(
                    shared.token_barrier, 3 * W * K * 2
                )
            if const_expr(self.gated_norm and self.cluster > 1):
                cute.arch.mbarrier_init(shared.norm_barrier, 1)
                # Every peer's group sums of every token land on it.
                cute.arch.mbarrier_arrive_and_expect_tx(
                    shared.norm_barrier, NORM_GROUPS * W * 4
                )
        if const_expr(self.use_tmem):
            if warp == 0:
                _tmem_alloc(shared.tmem_addr)
                _tmem_relinquish_alloc_permit()
        cute.arch.mbarrier_init_fence()
        if const_expr(self.cluster > 1):
            # Pairs with the wait before the first store into a peer.
            cute.arch.cluster_arrive_relaxed()
        cute.arch.barrier()
        tmem_base = Int32(0)
        tmem_warp = Int32(0)
        if const_expr(self.use_tmem):
            tmem_base = shared.tmem[0]
            tmem_warp = tmem_base + Int32(warp * (32 << 16))
        # Loaded once, early: phase 1 branches on it. Bounded by
        # ``applied_length`` only once every warp uses it, after the row loads.
        count = Int32(0)
        history_keys, history_decays, history_us = self._early_history_registers()
        if const_expr(self.preload_history_channel):
            records = self.max_records if self.tensor_product else self.history_rows
            history_keys = cute.make_rmem_tensor((records,), Float32)
            history_decays = cute.make_rmem_tensor((records,), Float32)
        if live:
            count = retained_count(retained, slot)
            if const_expr(self.early_history_loads):
                # The early record loads branch on it at once.
                count = applied_length(count, self.capacity - W)
            self._start_early_history(
                retained,
                slot,
                head,
                count,
                value_start,
                tidx,
                history_keys,
                history_decays,
                history_us,
            )
            if const_expr(not self.tensor_gate):
                if tidx == 0:
                    # The gate weights first: the projection reads them before the tile.
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        shared.weight_barrier, VT * GATE_RANK * 2
                    )
                    _bulk_load(
                        shared.tile_addr + VT * K * 4,
                        (f_b + (head * K + value_start) * GATE_RANK).toint(),
                        VT * GATE_RANK * 2,
                        Int32(shared.weight_barrier.toint()),
                    )
            if const_expr(self.tensor_product):
                if const_expr(self.use_tma_s0_f32):
                    if tidx == 0:
                        self._tma_base_ktile(shared, s0_tmap, live_page, head, 0)
                else:
                    self._copy_base_ktile_swizzled(
                        shared, retained, live_page, head, warp, lane, 0
                    )
            elif const_expr(self.use_tma_s0):
                self._start_tma_s0_prologue(shared, s0_tmap, live_page, head, tidx)
                if const_expr(self.use_tma_gate):
                    if tidx == 0:
                        fb_ptr = fb_tmap.get_ptr().toint()
                        bar = shared.fb_barriers
                        cute.arch.mbarrier_arrive_and_expect_tx(bar, 8192)
                        _tma_load_3d(
                            shared.tile_addr,
                            fb_ptr,
                            Int32(bar.toint()),
                            Int32(0),
                            Int32(0),
                            Int32(head),
                        )
            else:
                self._load_base_tile(
                    shared,
                    retained,
                    live_page,
                    head,
                    value_start,
                    tidx,
                    warp,
                    lane,
                    tmem_warp,
                )

        # Issued here and first used after the wait, so no load stalls before it.
        channels = []
        tap_words = []
        past_values = []
        # Slot ring layout: 3 prior taps at (head - 3 + i) mod R, candidate t at (head + t) mod R.
        # Padding rows redirect tap loads to read-only conv_weights at stride 0 (discarded)
        # rather than predicating, so they never touch live slots or an empty ring.
        R = W + CONV_TAPS - 1
        has_history = live
        history = qkv_ring + slot * qkv_ring_slot_stride
        taps_base = cute.make_ptr(
            BFloat16,
            history.toint() if live else conv_weights.toint(),
            cute.AddressSpace.gmem,
            assumed_align=2,
        )
        live_pitch = self._ring_row_offset(Int32(live), qkv_ring_row_stride)
        # A live head already lies in the ring; the clamp only bounds padding.
        # Scaling the head by ``live`` instead would make the live branch copy
        # it, and that copy waits for its load ahead of the bulk copies.
        first_row = cutlass.min(cutlass.max(qkv_ring_head, Int32(0)), Int32(R - 1))
        past_offsets = []
        for i in cutlass.range_constexpr(CONV_TAPS - 1):
            past_row = first_row + Int32(i - (CONV_TAPS - 1))
            past_row = past_row + Int32(R) * Int32(past_row < 0)
            if const_expr(self.row_pitch is None):
                past_row = Int64(past_row)
            past_offsets.append(past_row * live_pitch)
        for item in cutlass.range_constexpr(self.conv_items):
            c = cutlass.min(item * THREADS + tidx, 3 * VT - 1)
            kind = c // VT
            channel = kind * P + head * K + value_start + c % VT
            channels.append(channel)
            tap_words.append(_ldg_b32x2((conv_weights + channel * CONV_TAPS).toint()))
            for i in cutlass.range_constexpr(CONV_TAPS - 1):
                past_values.append(_load(taps_base, past_offsets[i] + channel))
        a_log_value = _load(a_log, head)
        gate_bias_value = _load(dt_bias, head * K + tidx)
        channel = cutlass.min(tidx, VT - 1)
        norm_scale_value = None
        if const_expr(self.gated_norm):
            norm_scale_value = _load(norm_weight, value_start + channel)
        if live:
            # After this warp's own loads. A 32-row tile prefetches every
            # position the records can take, so its last warp does not wait
            # for the count before its row loads; a 64-row tile prefetches the
            # counted records, its wait for the count overlapping the loads.
            prefetched = count
            if const_expr(self.value_tile_rows == 32):
                prefetched = Int32(max(self.capacity - W, 0))
            if const_expr(not self.copy_records and not self.early_history_loads):
                self._prefetch_records(
                    retained, slot, head, value_start, prefetched, warp, lane
                )

        # The previous launch's rows are not ready yet, but their addresses
        # need only the batch layout, so they are formed before the wait and
        # every row load issues right after it.
        raw_offsets = []
        for item in cutlass.range_constexpr(self.conv_items):
            for t in cutlass.range_constexpr(W):
                token = token_start + cutlass.min(t, valid_tokens - 1)
                raw_offsets.append(token * qkv_token_stride + channels[item])
        gate_addresses = None
        if const_expr(self.use_tma_gate):
            # 1 single 16B load per thread covers all 8 x 128 BF16 f_a rows.
            fa_row = warp + 4 * (lane // 16)
            fa_chunk = lane % 16
            fa_token = token_start + cutlass.min(Int32(fa_row), valid_tokens - 1)
            gate_addresses = (
                f_a + (fa_token * f_a_token_stride + fa_chunk * 8)
            ).toint()
        elif const_expr(self.tensor_gate):
            gate_addresses = self._gate_fragment_addresses(
                f_a, f_a_token_stride, token_start, valid_tokens, lane
            )
        else:
            gate_addresses = self._gate_input_addresses(
                f_a, f_a_token_stride, token_start, valid_tokens, warp, lane
            )
        token = token_start + cutlass.min(cutlass.min(tidx, W - 1), valid_tokens - 1)
        beta_offset = token * beta_token_stride + head
        logit_offsets = []
        if const_expr(self.gated_norm):
            for t in cutlass.range_constexpr(W):
                token = token_start + cutlass.min(t, valid_tokens - 1)
                logit_offsets.append(
                    token * gate_token_stride + head * V + value_start + channel
                )

        gate_weights = None
        if const_expr(self.tensor_gate and self.preload_gate_weights):
            gate_weights = self._gate_weight_fragments(f_b, head, warp, lane)

        cute.arch.griddepcontrol_wait()
        if const_expr(self.cluster > 1):
            cute.arch.cluster_wait()
        tmem = None
        if const_expr(self.tensor_product):
            # Past the wait and before the trigger, so no neighbouring launch holds every column.
            if live:
                if warp == 0:
                    cute.arch.alloc_tmem(PRODUCT_TMEM_COLUMNS, shared.tmem.iterator)
                    cute.arch.relinquish_tmem_alloc_permit()
                cute.arch.barrier()
            tmem = cute.arch.retrieve_tmem_ptr(Float32, 16, shared.tmem.iterator)
        cute.arch.griddepcontrol_launch_dependents()

        if valid_tokens > 0:
            # Every read of the previous launch's rows is issued before any is used.
            raws = [_load(qkv, offset) for offset in raw_offsets]
            if const_expr(self.use_tma_gate):
                gate_inputs = _ldg_b32x4(gate_addresses)
            else:
                gate_inputs = [_ldg_b32x2(address) for address in gate_addresses]
            raw_beta = _load(beta, beta_offset)
            logits = [_load(gate, offset) for offset in logit_offsets]
            if const_expr(not self.early_history_loads):
                # Every warp uses the count from here on.
                count = applied_length(count, self.capacity - W)
            if const_expr(self.copy_records):
                if live:
                    self._copy_records(
                        shared, retained, slot, head, count, value_start, warp, lane
                    )
            if const_expr(self.history_channel_start == "rows"):
                if live:
                    self._start_history_channel(
                        retained, slot, head, count, tidx, history_keys, history_decays
                    )
            gate_scale = _exp(a_log_value.to(Float32))
            gate_bias = gate_bias_value.to(Float32)
            norm_scale = Float32(0.0)
            if const_expr(self.gated_norm):
                norm_scale = norm_scale_value.to(Float32)

            taps = [_unpack_bf16x4(words) for words in tap_words]
            pasts = [
                value.to(Float32) if has_history else Float32(0.0)
                for value in past_values
            ]
            # Interleave the 4x 8 KiB f_b TMA/MMA stages with q/k/v conv items:
            # q hides f_a + Stage 0, k hides Stage 1, v hides Stage 2!
            if const_expr(self.use_tma_gate):
                self._convolve(
                    shared,
                    history,
                    first_row,
                    qkv_ring_row_stride,
                    valid_tokens,
                    live,
                    tidx,
                    value_start,
                    channels,
                    taps,
                    pasts,
                    raws,
                    0,
                    1,
                )
                if live:
                    self._start_gate_tma_mma(
                        shared, fb_tmap, head, gate_inputs, warp, lane
                    )
                self._convolve(
                    shared,
                    history,
                    first_row,
                    qkv_ring_row_stride,
                    valid_tokens,
                    live,
                    tidx,
                    value_start,
                    channels,
                    taps,
                    pasts,
                    raws,
                    1,
                    2,
                )
                if live:
                    self._step_gate_tma_mma(shared, fb_tmap, head, warp, lane, 1)
                self._convolve(
                    shared,
                    history,
                    first_row,
                    qkv_ring_row_stride,
                    valid_tokens,
                    live,
                    tidx,
                    value_start,
                    channels,
                    taps,
                    pasts,
                    raws,
                    2,
                    self.conv_items,
                )
            else:
                self._convolve(
                    shared,
                    history,
                    first_row,
                    qkv_ring_row_stride,
                    valid_tokens,
                    live,
                    tidx,
                    value_start,
                    channels,
                    taps,
                    pasts,
                    raws,
                    0,
                    self.conv_items,
                )
            if live:
                early_gates = None
                if const_expr(self.use_tma_gate):
                    early_gates = self._finish_gate_tma_mma(
                        shared,
                        fb_tmap,
                        tidx,
                        warp,
                        lane,
                        tmem_warp,
                        retained,
                        slot,
                        head,
                        count,
                        history_keys,
                        history_decays,
                    )
                else:
                    if const_expr(self.tensor_gate):
                        self._project_gate_on_tensor_cores(
                            shared, f_b, head, gate_weights, gate_inputs, warp, lane
                        )
                    else:
                        self._project_gate(shared, gate_inputs, value_start, warp, lane)
                    if const_expr(self.history_channel_start == "gate"):
                        self._start_history_channel(
                            retained,
                            slot,
                            head,
                            count,
                            tidx,
                            history_keys,
                            history_decays,
                        )
                if const_expr(self.cluster == 1):
                    cute.arch.barrier()
                else:
                    cute.arch.mbarrier_wait(shared.token_barrier, 0)
                    # The v tile is this CTA's own plain stores.
                    cute.arch.barrier()
                if const_expr(self.stage_ring):
                    self._store_ring_rows(
                        shared,
                        history,
                        first_row,
                        qkv_ring_row_stride,
                        valid_tokens,
                        head,
                        value_start,
                        tidx,
                    )
                if tidx < W:
                    shared.sums[self.sums.beta + tidx] = _div(
                        Float32(1.0), Float32(1.0) + _exp(-raw_beta.to(Float32))
                    )
                projections = None
                decay_steps = None
                if const_expr(self.tensor_product):
                    projections = self._project_window_on_tensor_cores(
                        shared,
                        tidx,
                        warp,
                        lane,
                        gate_bias,
                        gate_scale,
                        lower_bound,
                        retained,
                        slot,
                        head,
                        count,
                        valid_tokens,
                        history_keys,
                        history_decays,
                        s0_tmap,
                        live_page,
                        tmem,
                        tiled_mma,
                        a_layout,
                        b_layout,
                        small_layout,
                    )
                else:
                    decay_steps, projections = self._project_window(
                        shared,
                        tidx,
                        warp,
                        lane,
                        gate_bias,
                        gate_scale,
                        lower_bound,
                        retained,
                        slot,
                        head,
                        count,
                        value_start,
                        Int32(value_tile == 0),
                        valid_tokens,
                        history_keys,
                        history_decays,
                        history_us,
                        self.preload_history_channel,
                        tmem_warp,
                        s0_tmap,
                        live_page,
                        early_gates,
                    )

                # Phase 3, one thread per value channel. A tile smaller than the
                # CTA leaves whole warps without one (VT is a multiple of 32, so
                # the norm's warp sums see full warps); they skip it, and with
                # deferred records store them meanwhile.
                if tidx < VT:
                    corrections, outputs = self._solve_window(shared, tidx, projections)
                    if const_expr(self.gated_norm):
                        outputs = self._normalize(
                            shared,
                            outputs,
                            logits,
                            value_tile,
                            warp,
                            lane,
                            norm_scale,
                            norm_eps,
                        )
                    out_row = out + (
                        token_start * out_token_stride + head * V + value_start + tidx
                    )
                    correction_row = correction + (
                        slot * correction_slot_stride
                        + head * correction_head_stride
                        + value_start
                        + tidx
                    )
                    for t in cutlass.range_constexpr(W):
                        stored = Int32(t < valid_tokens)
                        position = count + t
                        _store_if(
                            stored,
                            (out_row + t * out_token_stride).toint(),
                            outputs[t],
                            True,
                        )
                        _store_if(
                            stored,
                            (
                                correction_row + position * correction_position_stride
                            ).toint(),
                            corrections[t],
                            False,
                        )
                if const_expr(self.defer_window_records):
                    if (value_tile == 0) & (tidx >= VT):
                        self._store_surplus_records(
                            shared,
                            retained,
                            slot,
                            head,
                            count,
                            valid_tokens,
                            tidx,
                            decay_steps,
                        )
            else:
                # Padding requests: zero outputs for their tokens, no records.
                if tidx < VT:
                    for t in cutlass.range_constexpr(W):
                        row = out + (
                            (token_start + t) * out_token_stride
                            + head * V
                            + value_start
                            + tidx
                        )
                        _store_if(
                            Int32(t < valid_tokens), row.toint(), Float32(0.0), True
                        )
        if const_expr(self.use_tmem):
            _tmem_fence_before_sync()
            cute.arch.barrier()
            if warp == 0:
                _tmem_fence_after_sync()
                _tmem_dealloc(tmem_base)

    @cute.jit
    def _copy_records(
        self,
        shared,
        retained: tuple,
        slot: Int64,
        head: Int32,
        count: Int32,
        value_start: Int32,
        warp: Int32,
        lane: Int32,
    ):
        """Bulk-copy each accepted record's key, decay and this tile's U into shared memory.

        The last warp issues them, lane l for records l, l + 32, ..., after
        lane 0 posts their bytes on the records' mbarrier, which phase 1 waits
        on. ``count`` is the applied length, at most ``capacity - window``
        (0 when the prepare folded the records), so they fit the region's
        ``history_rows`` rows.
        """
        K = self.key_dim
        VT = self.value_tile_rows
        if (count > 0) & (warp == THREADS // 32 - 1):
            copies = cutlass.min(count, Int32(self.history_rows))
            barrier = Int32(shared.records_barrier.toint())
            if lane == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(
                    shared.records_barrier, copies * ((2 * K + VT) * 4)
                )
            correction, key, decay = retained[1], retained[2], retained[3]
            region = Int32(shared.records.iterator.toint())
            for i in cutlass.range_constexpr((self.history_rows + 31) // 32):
                p = lane + 32 * i
                if p < copies:
                    position = Int64(p)
                    key_row = key.iterator + (
                        slot * key.stride[0]
                        + Int64(head) * key.stride[1]
                        + position * key.stride[2]
                    )
                    decay_row = decay.iterator + (
                        slot * decay.stride[0]
                        + Int64(head) * decay.stride[1]
                        + position * decay.stride[2]
                    )
                    u_row = correction.iterator + (
                        slot * correction.stride[0]
                        + Int64(head) * correction.stride[1]
                        + position * correction.stride[2]
                        + Int64(value_start)
                    )
                    _bulk_load(
                        region + (self.record_keys + p * K) * 4,
                        key_row.toint(),
                        K * 4,
                        barrier,
                    )
                    _bulk_load(
                        region + (self.record_decays + p * K) * 4,
                        decay_row.toint(),
                        K * 4,
                        barrier,
                    )
                    _bulk_load(
                        region + (self.record_us + p * VT) * 4,
                        u_row.toint(),
                        VT * 4,
                        barrier,
                    )

    @cute.jit
    def _start_history_channel(
        self,
        retained: tuple,
        slot: Int64,
        head: Int32,
        count: Int32,
        tidx: Int32,
        keys,
        decays,
    ):
        """Start key channel ``tidx``'s loads of the records' keys and decays."""
        if count > 0:
            if tidx < self.key_dim:
                self._load_history_channel(
                    retained, slot, head, count, tidx, keys, decays
                )

    @cute.jit
    def _gate_input_addresses(
        self,
        f_a,
        f_a_token_stride: Int64,
        token_start: Int64,
        valid_tokens: Int32,
        warp: Int32,
        lane: Int32,
    ):
        """Addresses of this lane's f_a elements for each gate item of its warp.

        ``_project_gate`` gives the items; each address holds four BF16 values.
        """
        W = self.window
        pairs = (W + 1) // 2
        items = (self.value_tile_rows // 32) * pairs
        inputs = []
        for step in cutlass.range_constexpr((items + 3) // 4):
            # Surplus warps load the last item; their projection is skipped.
            item = cutlass.min(step * 4 + warp, items - 1)
            first = 2 * (item % pairs)
            for r in cutlass.range_constexpr(2):
                token = token_start + cutlass.min(first + r, valid_tokens - 1)
                inputs.append((f_a + token * f_a_token_stride + 4 * lane).toint())
        return inputs

    @cute.jit
    def _gate_weight_fragments(self, f_b, head: Int32, warp: Int32, lane: Int32):
        """This lane's f_b A fragments for ``_project_gate_on_tensor_cores``.

        Per 16-key half of the warp's keys and 16-rank step s: the four ranks
        from 16 s + 4 (l % 4) of keys l / 4 and l / 4 + 8, as packed BF16 words.
        """
        weights = []
        for half in cutlass.range_constexpr(2):
            key = head * self.key_dim + 32 * warp + 16 * half + lane // 4
            rows = [
                f_b + ((key + 8 * r) * GATE_RANK + 4 * (lane % 4)) for r in range(2)
            ]
            weights.append(
                [
                    [_ldg_b32x2((row + 16 * step).toint()) for row in rows]
                    for step in range(GATE_RANK // 16)
                ]
            )
        return weights

    @cute.jit
    def _gate_fragment_addresses(
        self,
        f_a,
        f_a_token_stride: Int64,
        token_start: Int64,
        valid_tokens: Int32,
        lane: Int32,
    ):
        """Addresses of this lane's f_a B fragments for ``_project_gate_on_tensor_cores``.

        Per eight-token column block and 16-rank step s: the four ranks from
        16 s + 4 (l % 4) of token l / 4, as four BF16 values.
        """
        inputs = []
        for block in cutlass.range_constexpr((self.window + 7) // 8):
            t = cutlass.min(8 * block + lane // 4, valid_tokens - 1)
            row = f_a + ((token_start + t) * f_a_token_stride + 4 * (lane % 4))
            for step in cutlass.range_constexpr(GATE_RANK // 16):
                inputs.append((row + 16 * step).toint())
        return inputs

    @cute.jit
    def _convolve(
        self,
        shared,
        history,
        first_row: Int32,
        qkv_ring_row_stride: Int64,
        valid_tokens: Int32,
        live,
        tidx: Int32,
        value_start: Int32,
        channels,
        taps,
        pasts,
        window_rows,
        item_start: cutlass.Constexpr[int],
        item_end: cutlass.Constexpr[int],
    ):
        """Load 3 ring taps and ``W`` raw QKV inputs, run conv1d + SiLU, and populate ``q/k/v``."""
        K = self.key_dim
        W = self.window
        VT = self.value_tile_rows
        for item in cutlass.range_constexpr(item_start, item_end):
            c = item * THREADS + tidx
            in_range = Int32(c < 3 * VT)
            kind = cutlass.min(c, 3 * VT - 1) // VT
            within = cutlass.min(c, 3 * VT - 1) % VT
            raws = [x.to(Float32) for x in window_rows[item * W : (item + 1) * W]]
            kept = history + channels[item]
            for t in cutlass.range_constexpr(W):
                kept_row = first_row + Int32(t)
                kept_row = kept_row - Int32(W + CONV_TAPS - 1) * Int32(
                    kept_row >= W + CONV_TAPS - 1
                )
                if const_expr(self.stage_ring):
                    # ``_store_ring_rows`` writes the live rows.
                    if in_range != 0:
                        staged = self.token_ring + t * 3 * VT + item * THREADS + tidx
                        _store_shared_bf16(shared.tokens_addr + staged * 2, raws[t])
                else:
                    _store_if(
                        Int32(live) & in_range & Int32(t < valid_tokens),
                        (
                            kept + self._ring_row_offset(kept_row, qkv_ring_row_stride)
                        ).toint(),
                        raws[t],
                        True,
                    )
            if live & (in_range != 0):
                convolved = []
                for t in cutlass.range_constexpr(W):
                    # Taps t .. t + 3 of the history followed by the window.
                    acc = Float32(0.0)
                    for i in cutlass.range_constexpr(CONV_TAPS):
                        if const_expr(t + i < CONV_TAPS - 1):
                            term = pasts[item * (CONV_TAPS - 1) + t + i]
                        else:
                            term = raws[t + i - (CONV_TAPS - 1)]
                        acc = acc + term * taps[item][i]
                    convolved.append(_bf16(_silu(acc)))
                if const_expr(self.stage_qg_in_columns and item == 0):
                    for t in cutlass.range_constexpr(W):
                        _store_shared_bf16(
                            self._product_token_addr(shared, tidx, t), convolved[t]
                        )
                elif kind < 2:
                    offset = kind * W * K + value_start + within
                    if const_expr(self.stage_qg_in_columns):
                        offset = self.token_k + tidx
                    if const_expr(self.cluster == 1):
                        for t in cutlass.range_constexpr(W):
                            _store_shared_bf16(
                                shared.tokens_addr + (offset + t * K) * 2, convolved[t]
                            )
                    else:
                        self._publish_pairs(
                            shared.tokens_addr + offset * 2,
                            convolved,
                            tidx % 32,
                            Int32(shared.token_barrier.toint()),
                        )
                else:
                    for t in cutlass.range_constexpr(W):
                        offset = self.token_v + t * VT + within
                        _store_shared_bf16(
                            shared.tokens_addr + offset * 2, convolved[t]
                        )

    @cute.jit
    def _store_ring_rows(
        self,
        shared,
        history,
        first_row: Int32,
        qkv_ring_row_stride: Int64,
        valid_tokens: Int32,
        head: Int32,
        value_start: Int32,
        tidx: Int32,
    ):
        """Store ``W`` raw BF16 QKV candidate rows into the slot's ring for active requests."""
        W = self.window
        VT = self.value_tile_rows
        R = W + CONV_TAPS - 1
        chunks_per_kind = VT // 8
        chunks = W * 3 * chunks_per_kind
        for j in cutlass.range_constexpr((chunks + THREADS - 1) // THREADS):
            chunk = cutlass.min(j * THREADS + tidx, chunks - 1)
            t = chunk // (3 * chunks_per_kind)
            kind = chunk % (3 * chunks_per_kind) // chunks_per_kind
            element = chunk % chunks_per_kind * 8
            row = first_row + t
            row = row - Int32(R) * Int32(row >= R)
            channel = kind * self.width + head * self.key_dim + value_start + element
            staged = self.token_ring + t * 3 * VT + kind * VT + element
            _copy_shared_to_global_b128(
                Int32(j * THREADS + tidx < chunks) & Int32(t < valid_tokens),
                shared.tokens_addr + staged * 2,
                (
                    history
                    + (self._ring_row_offset(row, qkv_ring_row_stride) + channel)
                ).toint(),
            )

    @cute.jit
    def _project_gate(
        self,
        shared,
        gate_inputs,
        value_start: Int32,
        warp: Int32,
        lane: Int32,
    ):
        """Project the raw gate of this CTA's keys and publish it to the cluster.

        An item is 32 keys and two tokens; warp w takes items w, w + 4, ...
        and lane l elements [4l, 4l + 4) of each f_a row (``gate_inputs``) and
        staged f_b row, so a transposing butterfly leaves key 32 g + l in lane
        l, as in the one-token kernel.
        """
        K = self.key_dim
        W = self.window
        pairs = (W + 1) // 2
        items = (self.value_tile_rows // 32) * pairs
        cute.arch.mbarrier_wait(shared.weight_barrier, 0)
        for step in cutlass.range_constexpr((items + 3) // 4):
            item = step * 4 + warp
            if item < items:
                group = item // pairs
                first = 2 * (item % pairs)
                rows = [
                    _unpack_bf16x4(words)
                    for words in gate_inputs[2 * step : 2 * step + 2]
                ]
                weights = (
                    shared.tile_addr
                    + self.value_tile_rows * K * 4
                    + (32 * group * GATE_RANK + 4 * lane) * 2
                )
                parts = [[], []]
                for j in cutlass.range_constexpr(32):
                    w = _lds_bf16x4(weights + j * GATE_RANK * 2)
                    for r in cutlass.range_constexpr(2):
                        part = Float32(0.0)
                        for e in cutlass.range_constexpr(4):
                            part = part + rows[r][e] * w[e]
                        parts[r].append(part)
                key = value_start + 32 * group + lane
                raw_gates = [_bf16(_transpose_sum(parts[r], lane)) for r in range(2)]
                if const_expr(self.cluster == 1):
                    for r in cutlass.range_constexpr(2):
                        t = first + r
                        if t < W:
                            offset = self.token_gate + t * K + key
                            _store_shared_bf16(
                                shared.tokens_addr + offset * 2, raw_gates[r]
                            )
                else:
                    # A pair past the window's end (odd W) is not sent.
                    if first + 1 < W:
                        self._publish_pairs(
                            shared.tokens_addr
                            + (self.token_gate + first * K + key) * 2,
                            raw_gates,
                            lane,
                            Int32(shared.token_barrier.toint()),
                        )
                    else:
                        self._publish_pairs(
                            shared.tokens_addr
                            + (self.token_gate + first * K + key) * 2,
                            raw_gates[:1],
                            lane,
                            Int32(shared.token_barrier.toint()),
                        )

    @cute.jit
    def _start_gate_tma_mma(
        self,
        shared,
        fb_tmap,
        head: Int32,
        fa_words,
        warp: Int32,
        lane: Int32,
    ):
        """Stage 64B-swizzled f_a at tile+8KB, run f_b Stage 0 MMA, launch Stage 1 TMA."""
        b_gate_addr = shared.tile_addr + 8192
        fa_row = warp + 4 * (lane // 16)
        fa_chunk = lane % 16
        stage_fa = fa_chunk // 4
        c_chunk = fa_chunk % 4
        sw_c = Int32(c_chunk) ^ ((Int32(fa_row) >> 1) & 3)
        _sts_b32x4(
            b_gate_addr + stage_fa * 512 + fa_row * 64 + sw_c * 16,
            fa_words,
        )
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.barrier()
        self._step_gate_tma_mma(shared, fb_tmap, head, warp, lane, 0)

    @cute.jit
    def _step_gate_tma_mma(
        self,
        shared,
        fb_tmap,
        head: Int32,
        warp: Int32,
        lane: Int32,
        stage: cutlass.Constexpr[int],
    ):
        """Execute f_b K=32*stage MMA and launch next 8 KiB 64B-swizzled f_b TMA."""
        if warp == 0:
            b_gate_addr = shared.tile_addr + 8192
            fb_full = shared.fb_barriers
            fb_empty = shared.fb_barriers + 1
            tmem_base = shared.tmem[0]
            idesc = Int32(
                (1 << 4) | (1 << 7) | (1 << 10) | ((8 >> 3) << 17) | ((128 >> 4) << 24)
            )
            fb_ptr = fb_tmap.get_ptr().toint()
            phase = stage & 1
            cute.arch.mbarrier_wait(fb_full, phase)
            if const_expr(stage == 0):
                _tmem_fence_after_sync()
            _tcgen05_mma_k32_bf16(
                tmem_base,
                _smem_desc_s64b(shared.tile_addr),
                _smem_desc_s64b(b_gate_addr + stage * 512),
                idesc,
                Int32(0 if stage == 0 else 1),
                Int32(fb_empty.toint()),
                Int32(1),
            )
            cute.arch.mbarrier_wait(fb_empty, phase)
            if lane == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(fb_full, 8192)
                _tma_load_3d(
                    shared.tile_addr,
                    fb_ptr,
                    Int32(fb_full.toint()),
                    Int32(32 * (stage + 1)),
                    Int32(0),
                    Int32(head),
                )

    @cute.jit
    def _finish_gate_tma_mma(
        self,
        shared,
        fb_tmap,
        tidx: Int32,
        warp: Int32,
        lane: Int32,
        tmem_warp: Int32,
        retained: tuple,
        slot: Int64,
        head: Int32,
        count: Int32,
        history_keys,
        history_decays,
    ):
        """Finish f_b Stages 2 & 3 tcgen05.mma, overlap history channel loads, and
        return BF16-rounded raw_g directly in registers."""
        W = self.window
        b_gate_addr = shared.tile_addr + 8192
        fb_full = shared.fb_barriers
        fb_done = shared.fb_barriers + 2
        self._step_gate_tma_mma(shared, fb_tmap, head, warp, lane, 2)
        if const_expr(self.history_channel_start == "gate"):
            self._start_history_channel(
                retained, slot, head, count, tidx, history_keys, history_decays
            )
        if warp == 0:
            tmem_base = shared.tmem[0]
            idesc = Int32(
                (1 << 4) | (1 << 7) | (1 << 10) | ((8 >> 3) << 17) | ((128 >> 4) << 24)
            )
            cute.arch.mbarrier_wait(fb_full, 1)
            _tcgen05_mma_k32_bf16(
                tmem_base,
                _smem_desc_s64b(shared.tile_addr),
                _smem_desc_s64b(b_gate_addr + 1536),
                idesc,
                Int32(1),
                Int32(fb_done.toint()),
                Int32(1),
            )
        cute.arch.mbarrier_wait(fb_done, 0)
        _tmem_fence_after_sync()
        raw_gates = _tmem_ld_x8_f32(tmem_warp)
        _tmem_wait_ld()
        _tmem_fence_before_sync()
        return [_bf16(raw_gates[t]) for t in range(W)]

    @cute.jit
    def _project_gate_on_tensor_cores(
        self,
        shared,
        f_b,
        head: Int32,
        gate_weights,
        gate_inputs,
        warp: Int32,
        lane: Int32,
    ):
        """Project the raw gate of a whole-head tile with BF16 tensor-core MMAs.

        Keys are the MMA rows and tokens its columns: warp w takes keys
        [32 w, 32 w + 32) as two 16-key tiles over the 128 ranks. Lane l holds
        the four ranks from 16 s + 4 (l % 4) of each 16-rank step s for f_b keys l / 4
        and l / 4 + 8 (``gate_weights``) and for f_a token l / 4
        (``gate_inputs``), so A and B pair the same ranks. The FP32 sums round
        to BF16 as the split GEMMs do. Without prefetching, f_b fragments are
        loaded one 16-key half at a time (32 live registers) instead of holding
        all 64 across the prologue.
        """
        K = self.key_dim
        W = self.window
        steps = GATE_RANK // 16
        quad = lane % 4
        for half in cutlass.range_constexpr(2):
            key = 32 * warp + 16 * half + lane // 4
            half_weights = None
            if const_expr(not self.preload_gate_weights):
                row0 = f_b + ((head * K + key) * GATE_RANK + 4 * quad)
                row1 = f_b + ((head * K + key + 8) * GATE_RANK + 4 * quad)
                half_weights = [
                    (
                        _ldg_b32x2((row0 + 16 * step).toint()),
                        _ldg_b32x2((row1 + 16 * step).toint()),
                    )
                    for step in range(steps)
                ]
            for block in cutlass.range_constexpr((W + 7) // 8):
                acc = [Float32(0.0)] * 4
                for step in cutlass.range_constexpr(steps):
                    if const_expr(not self.preload_gate_weights):
                        low, high = half_weights[step]
                    else:
                        low, high = gate_weights[half][step]
                    acc = _mma_bf16(
                        (low[0], high[0], low[1], high[1]),
                        gate_inputs[block * steps + step],
                        acc,
                    )
                for i in cutlass.range_constexpr(4):
                    t = 8 * block + 2 * quad + i % 2
                    if t < W:
                        if const_expr(self.stage_qg_in_columns):
                            channel = key + 8 * (i // 2)
                            addr = self._product_token_addr(shared, channel, W + t)
                            _store_shared_bf16(addr, acc[i])
                        else:
                            offset = self.token_gate + t * K + key + 8 * (i // 2)
                            _store_shared_bf16(shared.tokens_addr + offset * 2, acc[i])

    def _product_token_addr(self, shared, key, row):
        """BF16 scratch in the 32-key block this warp later overwrites with B."""
        start = Int32(shared.columns.iterator.toint())
        return start + (key // 32) * self.mma_width * 128 + (row * 32 + key % 32) * 2

    def _swizzled(self, rows: int, row, key):
        """Element offset of (row, key) in a K-major, 128-byte-swizzled operand of ``rows`` rows.

        Key block b (keys 32 b to 32 b + 31) of the operand's rows is
        contiguous, rows of 128 bytes, and its 16-byte chunk c of row r sits
        at chunk c ^ (r % 8).
        """
        return (
            key // 32 * (rows * 32)
            + row * 32
            + ((key % 32) // 4 ^ (row % 8)) * 4
            + key % 4
        )

    @cute.jit
    def _tma_base_ktile(
        self, shared, s0_tmap, page: Int64, head: Int32, kt: cutlass.Constexpr[int]
    ):
        size = DIM * 32 * 4
        bar = shared.s0_barriers + kt
        cute.arch.mbarrier_arrive_and_expect_tx(bar, size)
        _tma_load_4d_evict_first(
            shared.tile_addr + (1 - kt % 2) * size,
            s0_tmap.get_ptr().toint(),
            Int32(bar.toint()),
            Int32(kt * 32),
            Int32(0),
            head,
            Int32(page),
        )

    @cute.jit
    def _copy_base_ktile_swizzled(
        self,
        shared,
        retained: tuple,
        page: Int64,
        head: Int32,
        warp: Int32,
        lane: Int32,
        kt: cutlass.Constexpr[int],
    ):
        """Copy one [128, 32] K tile; each group of eight lanes reads one row."""
        state = retained[0]
        base = state.iterator + (page * state.stride[0] + Int64(head) * state.stride[1])
        start = shared.tile_addr + (1 - kt % 2) * DIM * 32 * 4
        k = (lane % 8) * 4
        for i in cutlass.range_constexpr(DIM // (THREADS // 8)):
            row = i * (THREADS // 8) + warp * 4 + lane // 8
            dst = start + self._swizzled(DIM, row, k) * 4
            _copy_async_16(dst, (base + row * DIM + kt * 32 + k).toint())
        _arrive_when_copied(Int32((shared.s0_barriers + kt).toint()))

    @cute.jit
    def _key_channel_on_tensor_cores(
        self,
        shared,
        key: Int32,
        warp: Int32,
        lane: Int32,
        gate_bias: Float32,
        gate_scale: Float32,
        lower_bound: Float32,
        count: Int32,
        history_keys,
        history_decays,
    ):
        """Phase 1 for one key channel of a tensor-core tile; returns its gate steps.

        Writes this key of both B operands (Dc M for the base rows, M for the
        small rows) and of the small rows (the factored rows k_t e^-G_t and
        q_t e^-G_t, then the history rows w_p as ``_store_history_rows``
        does), each rounded to TF32, and this warp's sums of the window's
        squared keys and queries.
        """
        W = self.window
        N = self.mma_width
        rows = self.small_rows
        if const_expr(self.stage_qg_in_columns):
            scratch = cute.make_tensor(
                cute.recast_ptr(shared.columns.iterator, dtype=BFloat16),
                cute.make_layout((2 * DIM * N,)),
            )
            start = warp * N * 64 + lane
            raw_queries = [scratch[start + t * 32].to(Float32) for t in range(W)]
            raw_gates = [scratch[start + (W + t) * 32].to(Float32) for t in range(W)]
            raw_keys = [
                shared.tokens[self.token_k + t * DIM + key].to(Float32)
                for t in range(W)
            ]
            # B is swizzled within each warp's slice, so retire all its reads first.
            cute.arch.sync_warp()
        else:
            raw_gates, raw_keys, raw_queries = self._load_key_channel(shared, key)
        steps, prefix_hi, prefix_lo = self._gate_prefix(
            raw_gates, gate_bias, gate_scale, lower_bound
        )
        columns = [Float32(0.0) for _ in range(N)]
        factored = [Float32(0.0) for _ in range(self.extra_rows)]
        squares = []
        for t in cutlass.range_constexpr(W):
            # e^(hi + lo) and e^-(hi + lo) to first order in lo.
            decay = _exp(prefix_hi[t])
            decay = decay + decay * prefix_lo[t]
            growth = _exp(-prefix_hi[t])
            growth = growth - growth * prefix_lo[t]
            columns[t] = raw_keys[t] * decay
            columns[W + t] = raw_queries[t] * decay
            factored[t] = raw_keys[t] * growth
            factored[W + t] = raw_queries[t] * growth
            squares.append(raw_keys[t] * raw_keys[t])
        for t in cutlass.range_constexpr(W):
            squares.append(raw_queries[t] * raw_queries[t])
        # The history rows and the records' total decay Dc, as ``_store_history_rows``.
        total = Float32(1.0)
        block = self.history_rows // 4
        for step in cutlass.range_constexpr(self.used_history_rows):
            p = self.used_history_rows - 1 - step
            if (p // block) * block < count:
                row = Float32(0.0)
                if const_expr(p < self.max_records):
                    if p < count:
                        row = history_keys[p] * total
                        total = total * history_decays[p]
                shared.tile[self._swizzled(rows, self.extra_rows + p, key)] = (
                    _round_tf32(row)
                )
        for r in cutlass.range_constexpr(self.extra_rows):
            shared.tile[self._swizzled(rows, r, key)] = _round_tf32(factored[r])
        for n in cutlass.range_constexpr(N):
            offset = self._swizzled(N, n, key)
            shared.columns[offset] = _round_tf32(columns[n] * total)
            if const_expr(self.history_rows > 0):
                shared.columns[DIM * N + offset] = _round_tf32(columns[n])
        for _ in cutlass.range_constexpr(16 - 2 * W):
            squares.append(Float32(0.0))
        total_square = _scattered_warp_sums(squares, lane)
        if (lane % 2 == 0) & (lane < 4 * W):
            shared.sums[self.sums.correction_coeffs + warp * 2 * W + lane // 2] = (
                total_square
            )
        return steps

    @cute.jit
    def _issue_small_product(
        self, shared, tmem, tiled_mma, a_layout, b_layout, small_layout
    ):
        """Issue the small rows @ M into TMEM columns N..2N."""
        N = self.mma_width
        accumulator = tiled_mma.make_fragment_C(
            tiled_mma.partition_shape_C((DIM, N))
        ).layout
        small = cute.make_tensor(
            cute.recast_ptr(shared.tile.iterator, a_layout.inner, dtype=TFloat32),
            small_layout,
        )
        plain = cute.make_tensor(
            cute.recast_ptr(
                shared.columns.iterator + DIM * (self.column_words - N),
                b_layout.inner,
                dtype=TFloat32,
            ),
            b_layout.outer,
        )
        d = cute.make_tensor(tmem + N, accumulator)
        fragment_a = tiled_mma.make_fragment_A(small)
        fragment_b = tiled_mma.make_fragment_B(plain)
        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
        for k in cutlass.range_constexpr(DIM // 8):
            # The hardware reads 128 rows even for small. The first K block
            # fits in slot 0, but unused lanes of later blocks touch slot 1.
            if const_expr(k == 4):
                cute.arch.mbarrier_wait(shared.s0_barriers, 0)
                cute.arch.fence_view_async_shared()
            cute.gemm(
                tiled_mma,
                d,
                fragment_a[(None, None, k, 0)],
                fragment_b[(None, None, k, 0)],
                d,
            )
            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
        with cute.arch.elect_one():
            tcgen05.commit(shared.mma_barriers)

    @cute.jit
    def _issue_base_ktile(
        self, shared, tmem, a_layout, b_layout, kt: cutlass.Constexpr[int]
    ):
        """Continue one TMEM accumulator in increasing global K order."""
        if const_expr(kt > 0):
            # Tile 0 was acquired before the small product crossed into slot 1.
            cute.arch.mbarrier_wait(shared.s0_barriers + kt, 0)
            cute.arch.fence_view_async_shared()
        tiled_mma = self._product_mma()
        slot = 1 - kt % 2
        base = cute.make_tensor(
            cute.recast_ptr(
                shared.tile.iterator + slot * DIM * 32, a_layout.inner, dtype=TFloat32
            ),
            a_layout.outer,
        )
        decayed = cute.make_tensor(
            cute.recast_ptr(shared.columns.iterator, b_layout.inner, dtype=TFloat32),
            b_layout.outer,
        )
        accumulator = tiled_mma.make_fragment_C(
            tiled_mma.partition_shape_C((DIM, self.mma_width))
        ).layout
        d = cute.make_tensor(tmem, accumulator)
        fragment_a = tiled_mma.make_fragment_A(base)
        fragment_b = tiled_mma.make_fragment_B(decayed)
        tiled_mma.set(tcgen05.Field.ACCUMULATE, kt != 0)
        for kk in cutlass.range_constexpr(4):
            cute.gemm(
                tiled_mma,
                d,
                fragment_a[(None, None, kk, 0)],
                fragment_b[(None, None, 4 * kt + kk, 0)],
                d,
            )
            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
        if const_expr(kt < 2):
            with cute.arch.elect_one():
                tcgen05.commit(shared.s0_barriers + 4 + slot)
        elif const_expr(kt == 3):
            with cute.arch.elect_one():
                tcgen05.commit(shared.mma_barriers + 1)

    @cute.jit
    def _finalize_on_warp(self, shared, tmem, lane: Int32):
        """Warp 0: the coefficients from the small rows' products, as ``_finalize_coefficients``.

        Lane r reads product row r. Lanes below 2 W sum the warps' squares
        into |k_t|^2 (lane t) or |q_t|^2 (lane W + t) and form rk_t or rq_t;
        key row lane j then stores a_tj and b_tj for every t, and the
        history lanes store their D rows (``_add_history_sums``).
        """
        W = self.window
        K = self.key_dim
        table = self.sums
        columns = self.padded_columns
        values = _tmem_load_row16(Int32(tmem.toint()) + self.mma_width)
        square = Float32(0.0)
        if lane < 2 * W:
            square = shared.sums[table.correction_coeffs + lane]
            for w in cutlass.range_constexpr(1, NORM_GROUPS):
                square = (
                    square + shared.sums[table.correction_coeffs + w * 2 * W + lane]
                )
        # Every lane has read the squares before the coefficients overwrite them.
        cute.arch.sync_warp()
        scale = _rsqrt(square + Float32(1e-6))
        key_scales = [
            cute.arch.shuffle_sync(scale, t, mask=-1, mask_and_clamp=31)
            for t in range(W)
        ]
        query_scales = [
            cute.arch.shuffle_sync(scale, W + t, mask=-1, mask_and_clamp=31)
            * Float32(K**-0.5)
            for t in range(W)
        ]
        if lane < W:
            for t in cutlass.range_constexpr(W):
                if t > lane:
                    shared.sums[table.correction_coeffs + t * W + lane] = (
                        key_scales[t] * scale * values[t]
                    )
                if t >= lane:
                    shared.sums[table.output_coeffs + t * W + lane] = (
                        query_scales[t] * scale * values[W + t]
                    )
            shared.sums[table.key_scale + lane] = scale
        elif lane < 2 * W:
            shared.sums[table.query_scale + lane - W] = scale * Float32(K**-0.5)
        if const_expr(self.history_rows > 0):
            if (lane >= self.extra_rows) & (lane < self.small_rows):
                p = lane - self.extra_rows
                for c in cutlass.range_constexpr(columns):
                    shared.history[p * columns + c] = values[c]

    @cute.jit
    def _add_history_sums(self, shared, count: Int32, history_us, sums: cute.Tensor):
        """Add the records' share sum_p u_p D[p, :] of this value channel's P row to ``sums``.

        As ``_add_history_products`` for one whole-head tile, into registers.
        """
        columns = self.padded_columns
        block = self.history_rows // 4
        for b in cutlass.range_constexpr(self.used_history_rows // block):
            first = b * block
            if first < count:
                for j in cutlass.range_constexpr(block):
                    u = Float32(0.0)
                    if const_expr(first + j < self.max_records):
                        u = history_us[first + j]
                    for vector in cutlass.range_constexpr(self.column_vectors):
                        products = _lds_f32x4(
                            shared.history_addr
                            + ((first + j) * columns + 4 * vector) * 4
                        )
                        for pair in cutlass.range_constexpr(2):
                            c = 4 * vector + 2 * pair
                            sums[c], sums[c + 1] = cute.arch.fma_packed_f32x2(
                                (u, u),
                                (products[2 * pair], products[2 * pair + 1]),
                                (sums[c], sums[c + 1]),
                            )

    @cute.jit
    def _project_window_on_tensor_cores(
        self,
        shared,
        tidx: Int32,
        warp: Int32,
        lane: Int32,
        gate_bias: Float32,
        gate_scale: Float32,
        lower_bound: Float32,
        retained: tuple,
        record_slot: Int64,
        record_head: Int32,
        record_start: Int32,
        valid_tokens: Int32,
        history_keys,
        history_decays,
        s0_tmap,
        live_page: Int64,
        tmem,
        tiled_mma,
        a_layout,
        b_layout,
        small_layout,
    ):
        """``_project_window`` of a whole-head tile with every product on tensor cores.

        P = base @ (Dc M) + sum_p u_p (w_p . M), the pair sums and the
        history products come from two 1xTF32 MMA chains (TMEM columns 0 to
        N and N to 2 N); the key and query norms, the coefficients (warp 0),
        the records' share and the solve stay FP32 on CUDA cores. Returns
        this value channel's P row; the TMEM is freed before returning.
        """
        has_history = self.history_rows > 0
        # Phase 1, one thread per key.
        steps = self._key_channel_on_tensor_cores(
            shared,
            tidx,
            warp,
            lane,
            gate_bias,
            gate_scale,
            lower_bound,
            record_start,
            history_keys,
            history_decays,
        )
        self._store_decay_records(
            retained,
            record_slot,
            record_head,
            record_start,
            Int32(1),
            valid_tokens,
            tidx,
            steps,
        )
        # Publish the small rows and both B operands to the async proxy.
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        # U is independent of the products. Key/decay registers are now dead.
        history_us = None
        if const_expr(has_history):
            history_us = cute.make_rmem_tensor((self.max_records,), Float32)
            if record_start > 0:
                correction = retained[1]
                u_row = correction.iterator + (
                    record_slot * correction.stride[0]
                    + Int64(record_head) * correction.stride[1]
                    + Int64(tidx)
                )
                for p in cutlass.range_constexpr(self.max_records):
                    history_us[p] = _ldg_f32_if(
                        Int32(p < record_start),
                        (u_row + Int64(p) * Int64(correction.stride[2])).toint(),
                    )

        s0_empty = shared.s0_barriers + 4
        if warp == 0:
            self._issue_small_product(
                shared, tmem, tiled_mma, a_layout, b_layout, small_layout
            )
            self._issue_base_ktile(shared, tmem, a_layout, b_layout, 0)

        # Small no longer reads slot 0 or plain B. Refill slot 0 and reuse
        # plain B for D while the first base product consumes slot 1.
        if const_expr(self.use_tma_s0_f32):
            if warp == 0:
                cute.arch.mbarrier_wait(shared.mma_barriers, 0)
                if lane == 0:
                    self._tma_base_ktile(shared, s0_tmap, live_page, record_head, 1)
        else:
            cute.arch.mbarrier_wait(shared.mma_barriers, 0)
            self._copy_base_ktile_swizzled(
                shared, retained, live_page, record_head, warp, lane, 1
            )
        if warp == 0:
            _tcgen05_fence(True)
            self._finalize_on_warp(shared, tmem, lane)

        if const_expr(self.use_tma_s0_f32):
            if warp == 0:
                cute.arch.mbarrier_wait(s0_empty + 1, 0)
                if lane == 0:
                    self._tma_base_ktile(shared, s0_tmap, live_page, record_head, 2)
                self._issue_base_ktile(shared, tmem, a_layout, b_layout, 1)
            # Publish D and the coefficients. Only warp 0 needs the last two
            # K tiles; other warps can immediately start their history FMAs.
            cute.arch.barrier()
            if warp == 0:
                cute.arch.mbarrier_wait(s0_empty, 0)
                if lane == 0:
                    self._tma_base_ktile(shared, s0_tmap, live_page, record_head, 3)
        else:
            cute.arch.mbarrier_wait(s0_empty + 1, 0)
            self._copy_base_ktile_swizzled(
                shared, retained, live_page, record_head, warp, lane, 2
            )
            if warp == 0:
                self._issue_base_ktile(shared, tmem, a_layout, b_layout, 1)
            cute.arch.mbarrier_wait(s0_empty, 0)
            self._copy_base_ktile_swizzled(
                shared, retained, live_page, record_head, warp, lane, 3
            )
        if warp == 0:
            self._issue_base_ktile(shared, tmem, a_layout, b_layout, 2)
            self._issue_base_ktile(shared, tmem, a_layout, b_layout, 3)
        if const_expr(not self.use_tma_s0_f32):
            cute.arch.barrier()
        sums = cute.make_rmem_tensor((self.padded_columns,), Float32)
        sums.fill(0.0)
        if const_expr(has_history):
            if record_start > 0:
                self._add_history_sums(shared, record_start, history_us, sums)
        self._store_key_records(
            shared,
            retained,
            record_slot,
            record_head,
            record_start,
            Int32(1),
            valid_tokens,
            tidx,
        )

        cute.arch.mbarrier_wait(shared.mma_barriers + 1, 0)
        _tcgen05_fence(True)
        row = _tmem_load_row16(Int32(tmem.toint()) + (warp * 32 << 16))
        projections = [row[c] + sums[c] for c in range(self.padded_columns)]
        _tcgen05_fence(False)
        cute.arch.barrier()
        if warp == 0:
            _tcgen05_fence(True)
            cute.arch.dealloc_tmem(tmem, PRODUCT_TMEM_COLUMNS)
        return projections

    @cute.jit
    def _normalize(
        self,
        shared,
        outputs,
        logits,
        value_tile: Int32,
        warp: Int32,
        lane: Int32,
        norm_scale: Float32,
        norm_eps: Float32,
    ):
        """The norm kernel's x rsqrt(mean x^2 + eps) w sigmoid(gate) on the BF16 outputs.

        ``logits`` are this channel's gate values of the window's tokens.
        """
        W = self.window
        V = self.value_dim
        norm_addr = Int32(shared.norm.iterator.toint())
        group = value_tile * (self.value_tile_rows // 32) + warp
        rounded = []
        squares = []
        for t in cutlass.range_constexpr(W):
            output = _bf16(outputs[t])
            rounded.append(output)
            squares.append(cute.arch.warp_reduction_sum(output * output))
        if const_expr(self.cluster == 1):
            if lane == 0:
                for t in cutlass.range_constexpr(W):
                    _store_shared_f32(norm_addr + (group * W + t) * 4, squares[t])
            cute.arch.barrier()
        else:
            if lane == 0:
                barrier_addr = Int32(shared.norm_barrier.toint())
                for peer in cutlass.range_constexpr(self.cluster):
                    for t in cutlass.range_constexpr(W):
                        _push_peer_f32(
                            norm_addr + (group * W + t) * 4,
                            Int32(peer),
                            squares[t],
                            barrier_addr,
                        )
            cute.arch.mbarrier_wait(shared.norm_barrier, 0)
        normed = []
        for t in cutlass.range_constexpr(W):
            total = shared.norm[t]
            for g in cutlass.range_constexpr(1, NORM_GROUPS):
                total = total + shared.norm[g * W + t]
            inverse_rms = _rsqrt(_div(total, Float32(V)) + norm_eps)
            sigmoid = _div(Float32(1.0), Float32(1.0) + _exp(-logits[t].to(Float32)))
            normed.append(rounded[t] * inverse_rms * norm_scale * sigmoid)
        return normed


@functools.cache
def _compile(
    heads: int,
    window: int,
    value_tile_rows: int,
    capacity: int,
    state_dtype: torch.dtype,
    state_aligned_16b: bool,
    live_dtype: torch.dtype,
    slot_dtype: torch.dtype,
    bounded_gate: bool,
    factored: bool,
    norm_dtype: torch.dtype | None,
    beta_dtype: torch.dtype,
    param_dtype: torch.dtype,
    bias_dtype: torch.dtype,
    start_dtype: torch.dtype,
    index_dtype: torch.dtype,
    smem_floor: int,
    compile_row_pitch: bool,
    tensor_product: bool,
    copy_records: bool,
    enable_pdl: bool,
):
    tokens = cute.sym_int()
    slots = cute.sym_int()
    batch = cute.sym_int()
    width = heads * DIM
    qkv = make_fake_tensor(BFloat16, (tokens, 3 * width), divisibility=8)
    conv_weights = make_fake_tensor(BFloat16, (3 * width, 4), divisibility=4)
    qkv_ring = make_fake_tensor(
        BFloat16, (slots, window + CONV_TAPS - 1, 3 * width), divisibility=1
    )
    qkv_ring_heads = make_fake_tensor(Int32, (batch,), leading_dim=None)
    f_a = make_fake_tensor(BFloat16, (tokens, GATE_RANK), divisibility=8)
    f_b = make_fake_tensor(BFloat16, (width, GATE_RANK), divisibility=8)
    beta = make_fake_tensor(_DTYPES[beta_dtype], (tokens, heads))
    a_log = make_fake_tensor(_DTYPES[param_dtype], (heads,))
    dt_bias = make_fake_tensor(_DTYPES[bias_dtype], (heads * DIM,))
    state = make_fake_tensor(
        _DTYPES[state_dtype],
        (cute.sym_int(), heads, DIM, DIM),
        # 16-byte strides require four FP32 elements, not eight.
        divisibility=8 if state_aligned_16b and state_dtype == torch.bfloat16 else 4,
    )
    correction = make_fake_tensor(Float32, (slots, heads, capacity, DIM))
    normalized_key = make_fake_tensor(
        Float32, (slots, heads, capacity, DIM), leading_dim=None
    )
    out = make_fake_tensor(BFloat16, (tokens, width))
    query_start_loc = make_fake_tensor(_DTYPES[start_dtype], (cute.sym_int(),))
    state_indices = make_fake_tensor(_DTYPES[index_dtype], (batch,))
    gate = norm_weight = None
    if norm_dtype is not None:
        gate = make_fake_tensor(BFloat16, (tokens, width))
        norm_weight = make_fake_tensor(_DTYPES[norm_dtype], (DIM,))
    retained = fake_retained_arguments(
        state,
        correction,
        normalized_key,
        batch=batch,
        live_dtype=_DTYPES[live_dtype],
        slot_dtype=_DTYPES[slot_dtype],
    )
    kernel = FusedVerifyWindow(
        heads,
        window,
        value_tile_rows,
        capacity,
        bounded_gate,
        factored,
        norm_dtype is not None,
        smem_floor,
        copy_records,
        enable_pdl,
        tensor_product,
        compile_row_pitch,
        state_is_f32=(state_dtype == torch.float32),
        state_aligned_16b=state_aligned_16b,
    )
    return cute.compile(
        kernel,
        qkv,
        conv_weights,
        qkv_ring,
        qkv_ring_heads,
        f_a,
        f_b,
        beta,
        a_log,
        dt_bias,
        retained,
        correction,
        out,
        query_start_loc,
        state_indices,
        gate,
        norm_weight,
        Float32(0.0),
        Float32(0.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@functools.cache
def _two_per_sm(device_index: int) -> tuple[int, int]:
    """The device's SM count and the CTA shared memory that leaves room for two per SM."""
    props = torch.cuda.get_device_properties(device_index)
    return props.multi_processor_count, props.shared_memory_per_multiprocessor // 3 + 1


@functools.cache
def _smem_per_block(device_index: int) -> int:
    """The most shared memory a CTA of this device can claim."""
    return torch.cuda.get_device_properties(device_index).shared_memory_per_block_optin


@functools.cache
def _record_copy_smem(
    heads: int,
    window: int,
    capacity: int,
    bounded_gate: bool,
    factored: bool,
    gated_norm: bool,
) -> int:
    """Shared memory of a 64-row-tile CTA that copies its records."""
    return FusedVerifyWindow(
        heads,
        window,
        64,
        capacity,
        bounded_gate,
        factored,
        gated_norm,
        0,
        True,
        False,
        False,
        state_is_f32=False,
        state_aligned_16b=False,
    ).smem_bytes


def _copies_records(
    value_tile_rows: int,
    ctas: int,
    packed_records: bool,
    heads: int,
    window: int,
    capacity: int,
    bounded_gate: bool,
    factored: bool,
    gated_norm: bool,
    device: torch.device,
) -> bool:
    """Whether a launch bulk-copies its records into shared memory (``copy_records``).

    Only 64-row tiles with room for records do: on 32-row tiles the copies
    were slower than the prefetch and register loads, and 128-row tiles load
    their records with the CTA (GB300, Kimi-K3 TP8 rank). Their region (20 KiB
    at a capacity of window + 12) can cost a 64-row tile a CTA per SM: it
    lowered the shared-memory CTA limit of the profiled 64-row configurations
    by one. So only grids of at most one CTA per SM take it, where it costs
    none; the boundary is ``_smem_floor``'s, so batches of a bucket share one
    compile.
    The records must be dense rows a 16-byte bulk copy can address
    (``packed_record_width``), and the region must fit the CTA.
    """
    if value_tile_rows != 64 or capacity <= window or not packed_records:
        return False
    sms, _ = _two_per_sm(device.index)
    return ctas <= sms and _record_copy_smem(
        heads, window, capacity, bounded_gate, factored, gated_norm
    ) <= _smem_per_block(device.index)


def _smem_floor(ctas: int, device: torch.device) -> int:
    """Shared memory per CTA that spreads a grid of one to two CTAs per SM over all SMs.

    Left to fill SMs, the scheduler packs such a grid onto fewer of them (GB300,
    W = 8, 8 requests: 12.5 us packed, 10.3 us at two per SM); other grids
    keep the kernel's own footprint.
    """
    sms, floor = _two_per_sm(device.index)
    return floor if sms < ctas <= 2 * sms else 0


def _window_value_tile_rows(
    batch: int, heads: int, window: int, device: torch.device
) -> int:
    """Value tile rows of a launch: ``_value_tile_rows``, retuned for SM107.

    On SM107 (Kimi-K3 TP8 rank, W = 8, graph replay), 32-row tiles stay the
    fastest while the grid holds at most two CTAs per SM, which
    ``_smem_floor`` spreads over all SMs (4 requests: 7.9 us, 8.5 us on 64-row
    tiles; 8 requests: 8.7 us, 9.5 us).

    Also on SM107, whole-head tiles replace the table's 64-row tiles (windows
    of 2 or 3 tokens) where they fit one CTA per SM and 64-row tiles do not:
    those put two CTAs on some SMs and split the head's token work and gate
    projection between them (212 SMs, W = 8 when its table still had 64-row
    tiles, 9 to 16 requests: 1.5 to 2.3 us faster; 16 requests: 12.0 us,
    14.3 us on 64-row tiles).
    """
    rows = _value_tile_rows(batch, heads, window, DIM)
    if window > 8 or current_platform().arch_version != ArchVersion(10, 7):
        return rows
    sms, _ = _two_per_sm(device.index)
    if batch * heads * (DIM // 32) <= 2 * sms:
        return 32
    if rows == 64 and batch * heads <= sms < 2 * batch * heads:
        return DIM
    return rows


def _multiplies_on_tensor_cores(
    value_tile_rows: int,
    window: int,
    capacity: int,
    factored: bool,
    state_dtype: torch.dtype,
) -> bool:
    """Whether a launch multiplies its tile by M on tensor cores (``tensor_product``).

    Whole-head tiles of an FP32 checkpoint with factored rows do, on GPUs
    with tcgen05, for windows of 4 to 8 tokens whose factored and history
    rows fit one warp's TMEM lanes.
    """
    small_rows = _round_up(2 * window, 16) + _round_up(max(capacity - window, 0), 16)
    return (
        value_tile_rows == DIM
        and factored
        # Each warp's squared-key and query sums wait in the 2 W^2 coefficient words.
        and window >= NORM_GROUPS
        # The two chains' MMA columns share one TMEM allocation.
        and 2 * _round_up(2 * window, 16) <= PRODUCT_TMEM_COLUMNS
        and small_rows <= 32
        and state_dtype == torch.float32
        and current_platform().is_blackwell
    )


def fused_verify_window_serves(
    batch_size: int, num_heads: int, spec_query_len: int
) -> bool:
    """Whether the fused window, rather than the split producers, serves a batch.

    Windows of 2 to 8 tokens fuse every batch size. Wider windows (9 to 16)
    use 32-row split tiles and fuse while ``batch_size * num_heads`` stays
    within ``WIDE_WINDOW_MAX_PAIRS``; larger grids use split producers.

    Args:
        batch_size: Requests in the batch (padding included).
        num_heads: Per-rank head count.
        spec_query_len: Tokens per request window.

    Returns:
        True when the fused window beats split producers for this geometry.
    """
    return spec_query_len <= 8 or batch_size * num_heads <= WIDE_WINDOW_MAX_PAIRS


def fused_verify_window_ctas(
    batch_size: int, num_heads: int, spec_query_len: int
) -> int:
    """CTAs of the fused window's launch.

    One CTA runs per value tile of each request's heads.

    Args:
        batch_size: Requests in the batch (padding included).
        num_heads: Per-rank head count.
        spec_query_len: Tokens per request window.

    Returns:
        The launch's CTA count on the current device.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    tile_rows = _window_value_tile_rows(batch_size, num_heads, spec_query_len, device)
    return batch_size * num_heads * (DIM // tile_rows)


def fused_verify_window_supported(
    mixed_qkv: torch.Tensor,
    conv_weights: torch.Tensor,
    qkv_ring: KdaQkvRing,
    f_a_out: torch.Tensor,
    f_b_weight: torch.Tensor,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    checkpoint_state: torch.Tensor,
    retained_history: KdaRetainedHistory,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    num_heads: int,
    head_dim: int,
    window: int,
    lower_bound: float | None,
) -> bool:
    """Whether this kernel can address these inputs.

    Args:
        mixed_qkv: ``[tokens, 3 * num_heads * head_dim]`` BF16 q|k|v rows
            before the convolution.
        conv_weights: ``[3 * num_heads * head_dim, 4]`` BF16 convolution taps.
        qkv_ring: ``[slots, window + 3, 3 * num_heads * head_dim]`` BF16
            pre-convolution ring and each request's ring head.
        f_a_out: ``[tokens, rank]`` BF16 gate projection input.
        f_b_weight: ``[num_heads * head_dim, rank]`` BF16 gate projection.
        beta_logits: ``[tokens, num_heads]`` beta logits.
        A_log: ``[num_heads]`` gate decay logarithms.
        dt_bias: ``[num_heads * head_dim]`` gate bias.
        checkpoint_state: ``[pages, num_heads, head_dim, head_dim]`` FP32/BF16
            checkpoint in value-major layout.
        retained_history: Accepted records and per-request live pages.
        query_start_loc: ``[batch + 1]`` token offset of each request.
        state_indices: ``[batch]`` source checkpoint page of each request.
        num_heads: Per-rank head count.
        head_dim: Head width.
        window: Tokens per request window.
        lower_bound: Bounded-gate lower bound, or None for the softplus gate.

    Returns:
        True when the one-token kernel's layout conditions hold, the window
        has 2 to 16 tokens and fits the record capacity, the ring keeps
        window + 3 rows and its rows take 16-byte copies.
    """
    rows = qkv_ring.rows
    return (
        2 <= window <= MAX_WINDOW
        and checkpoint_state.ndim == 4
        and checkpoint_state.shape[0] < (1 << 31)
        and qkv_ring.window == window
        and retained_history.correction.shape[2] >= window
        and rows.stride(-1) == 1
        and rows.stride(0) % 8 == 0
        and rows.stride(1) % 8 == 0
        and rows.data_ptr() % 16 == 0
        and fused_verify_step_supported(
            mixed_qkv,
            conv_weights,
            qkv_ring,
            f_a_out,
            f_b_weight,
            beta_logits,
            A_log,
            dt_bias,
            checkpoint_state,
            retained_history,
            query_start_loc,
            state_indices,
            num_heads,
            head_dim,
            lower_bound,
        )
    )


def fused_verify_window(
    mixed_qkv: torch.Tensor,
    conv_weights: torch.Tensor,
    qkv_ring: KdaQkvRing,
    f_a_out: torch.Tensor,
    f_b_weight: torch.Tensor,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    checkpoint_state: torch.Tensor,
    retained_history,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    num_heads: int,
    head_dim: int,
    window: int,
    out: torch.Tensor,
    output_norm: KdaOutputNorm | None,
    *,
    _validated: bool = False,
) -> torch.Tensor:
    """Run multi-token record verify with the gate and convolution producers fused.

    Args:
        mixed_qkv: ``[tokens, 3 * num_heads * head_dim]`` BF16 q|k|v rows
            before the convolution, request after request.
        conv_weights: ``[3 * num_heads * head_dim, 4]`` BF16 convolution taps.
        qkv_ring: ``[slots, window + 3, 3 * num_heads * head_dim]`` BF16
            pre-convolution ring of the layer and each request's ring head
            (the prepare's snapshot). A request's 3 previous inputs are rows
            ``(head - 3 + i) mod (window + 3)``; its token t is written to row
            ``(head + t) mod (window + 3)`` for commit.
        f_a_out: ``[tokens, 128]`` BF16 gate projection input.
        f_b_weight: ``[num_heads * head_dim, 128]`` BF16 gate projection.
        beta_logits: ``[tokens, num_heads]`` beta logits.
        A_log: ``[num_heads]`` gate decay logarithms.
        dt_bias: ``[num_heads * head_dim]`` gate bias.
        lower_bound: Bounded-gate lower bound, or None for the softplus gate.
        checkpoint_state: ``[pages, num_heads, head_dim, head_dim]`` FP32/BF16
            committed checkpoint in value-major layout; read only.
        retained_history: Request-slot FP32 U/normalized-K/decay and accepted
            lengths. Candidates append after each slot's accepted prefix.
        query_start_loc: ``[batch + 1]`` token offset of each request; a
            request has at most ``window`` tokens.
        state_indices: ``[batch]`` source checkpoint page of each request.
            Pages at or below 0, or past the checkpoint pool, are padding:
            zero outputs, no records and no ring rows.
        num_heads: Per-rank head count.
        head_dim: Head width; 128.
        window: Tokens per request window, 2 to 16.
        out: ``[tokens, num_heads * head_dim]`` BF16 verify output, or with
            ``output_norm`` its gated RMSNorm; written.
        output_norm: The layer's gated output RMSNorm to apply before the
            store, or None to store the verify output.
        _validated: Internal. Set by the registered wrapper after
            ``fused_verify_window_supported`` passes so the predicate is not
            evaluated twice; direct callers leave it False.

    Returns:
        ``out``.

    Raises:
        ValueError: If ``fused_verify_window_supported`` rejects the inputs or
            the output norm's gate or weight are laid out otherwise.
    """
    correction_cache = retained_history.correction
    if mixed_qkv.shape[0] == 0:
        return out
    if not _validated and not fused_verify_window_supported(
        mixed_qkv,
        conv_weights,
        qkv_ring,
        f_a_out,
        f_b_weight,
        beta_logits,
        A_log,
        dt_bias,
        checkpoint_state,
        retained_history,
        query_start_loc,
        state_indices,
        num_heads,
        head_dim,
        window,
        lower_bound,
    ):
        raise ValueError("CuTe DSL fused KDA verify window cannot address these inputs")
    _check_output(out, mixed_qkv.shape[0], num_heads * head_dim, mixed_qkv.device)
    _check_output_norm(output_norm, out, head_dim)
    bounded = lower_bound is not None
    value_tile_rows = _window_value_tile_rows(
        state_indices.shape[0], num_heads, window, mixed_qkv.device
    )
    ctas = state_indices.shape[0] * num_heads * (head_dim // value_tile_rows)
    factored = bounded and window * abs(lower_bound) <= FACTORED_DECAY
    capacity = correction_cache.shape[2]
    copy_records = _copies_records(
        value_tile_rows,
        ctas,
        retained_history.packed_record_width == head_dim,
        num_heads,
        window,
        capacity,
        bounded,
        factored,
        output_norm is not None,
        mixed_qkv.device,
    )
    tensor_product = _multiplies_on_tensor_cores(
        value_tile_rows, window, capacity, factored, checkpoint_state.dtype
    )
    kernel = _compile(
        num_heads,
        window,
        value_tile_rows,
        capacity,
        checkpoint_state.dtype,
        value_tile_rows == DIM
        and window >= 4
        and (
            _tma_s0_supported(checkpoint_state)
            or (tensor_product and _tma_s0_f32_supported(checkpoint_state))
        ),
        retained_history.live_state_indices.dtype,
        retained_history.record_slots.dtype,
        bounded,
        factored,
        None if output_norm is None else output_norm.weight.dtype,
        beta_logits.dtype,
        A_log.dtype,
        dt_bias.dtype,
        query_start_loc.dtype,
        state_indices.dtype,
        _smem_floor(ctas, mixed_qkv.device),
        # Compile row pitch only where register pressure allows (32-row or copy-records 64-row).
        qkv_ring.rows.stride(1) == qkv_ring.rows.shape[2]
        and (value_tile_rows == 32 or copy_records),
        tensor_product,
        copy_records,
        pdl_enabled(),
    )
    kernel(
        mixed_qkv,
        conv_weights,
        qkv_ring.rows,
        qkv_ring.heads,
        f_a_out,
        f_b_weight,
        beta_logits,
        A_log,
        dt_bias.reshape(-1),
        retained_arguments(checkpoint_state, retained_history),
        correction_cache,
        out,
        query_start_loc,
        state_indices,
        None if output_norm is None else output_norm.gate,
        None if output_norm is None else output_norm.weight,
        float(lower_bound) if bounded else 0.0,
        0.0 if output_norm is None else float(output_norm.eps),
    )
    return out
