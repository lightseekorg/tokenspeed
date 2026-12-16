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

"""MHA prefill Gluon kernel optimized for AMD GFX950."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.attention._common import (
    _INV_LN2,
    _INV_LN2_VALUE,
    _LN2,
    InputStrides,
    _mfma_unscaled_fp8,
    attention_layouts,
    fp8_lse_shift,
    fp8_probability_shift,
    max,
    maximum,
)

cdna4 = gl.amd.cdna4
async_copy = cdna4.async_copy


# ===-----------------------------------------------------------------------===#
# Kernel Config
# ===-----------------------------------------------------------------------===#


@gluon.aggregate
class AttentionConfig:
    N_HEADS: gl.constexpr
    N_KV_HEADS: gl.constexpr
    HEAD_DIM: gl.constexpr
    SM_SCALE: gl.constexpr
    BLOCK_M: gl.constexpr
    BLOCK_N: gl.constexpr
    NUM_WARPS: gl.constexpr
    HAS_SINK: gl.constexpr
    HAS_LSE: gl.constexpr
    WINDOW_LEFT: gl.constexpr
    NUM_XCDS: gl.constexpr
    NUM_BLOCKS: gl.constexpr
    IS_FP8: gl.constexpr
    ENABLE_SKIP_SOFTMAX: gl.constexpr
    DEFER_V_LOAD: gl.constexpr
    DYNAMIC_SCHED: gl.constexpr
    q_strides: InputStrides
    k_strides: InputStrides
    v_strides: InputStrides
    qk_layout: gl.constexpr
    pv_layout: gl.constexpr
    q_layout: gl.constexpr
    k_layout: gl.constexpr
    p_layout: gl.constexpr
    v_layout: gl.constexpr
    load_layout: gl.constexpr
    store_layout: gl.constexpr
    k_smem_layout: gl.constexpr
    v_smem_layout: gl.constexpr

    @gluon.constexpr_function
    def __init__(
        self,
        N_HEADS,
        N_KV_HEADS,
        HEAD_DIM,
        SM_SCALE,
        BLOCK_M,
        BLOCK_N,
        NUM_WARPS,
        HAS_SINK,
        HAS_LSE,
        WINDOW_LEFT,
        IS_FP8,
        ENABLE_SKIP_SOFTMAX,
        DEFER_V_LOAD,
        DYNAMIC_SCHED,
        KV_DTYPE,
        q_strides,
        k_strides,
        v_strides,
    ):
        assert HEAD_DIM in (64, 128)
        assert NUM_WARPS == 4

        # Prefill uses a 32x32 MFMA with NUM_WARPS warp tiling: depth 16 for
        # BF16, depth 64 (F8F6F4, twice the rate) for FP8.
        (
            qk_layout,
            pv_layout,
            q_layout,
            k_layout,
            p_layout,
            v_layout,
            load_layout,
            store_layout,
            k_smem_layout,
            v_smem_layout,
        ) = attention_layouts(
            HEAD_DIM,
            BLOCK_N,
            IS_FP8,
            KV_DTYPE,
            num_warps=NUM_WARPS,
            instr_shape=[32, 32, 64] if IS_FP8 else [32, 32, 16],
            fp8_pv_k_width=8,
        )
        self.N_HEADS = gl.constexpr(N_HEADS)
        self.N_KV_HEADS = gl.constexpr(N_KV_HEADS)
        self.HEAD_DIM = gl.constexpr(HEAD_DIM)
        self.SM_SCALE = gl.constexpr(SM_SCALE)
        self.BLOCK_M = gl.constexpr(BLOCK_M)
        self.BLOCK_N = gl.constexpr(BLOCK_N)
        self.NUM_WARPS = gl.constexpr(NUM_WARPS)
        self.HAS_SINK = gl.constexpr(HAS_SINK)
        self.HAS_LSE = gl.constexpr(HAS_LSE)
        self.WINDOW_LEFT = gl.constexpr(WINDOW_LEFT)
        self.NUM_XCDS = gl.constexpr(8)
        self.NUM_BLOCKS = gl.constexpr(512)
        self.IS_FP8 = gl.constexpr(IS_FP8)
        self.ENABLE_SKIP_SOFTMAX = gl.constexpr(ENABLE_SKIP_SOFTMAX)
        self.DEFER_V_LOAD = gl.constexpr(DEFER_V_LOAD)
        self.DYNAMIC_SCHED = gl.constexpr(DYNAMIC_SCHED)
        self.q_strides = q_strides
        self.k_strides = k_strides
        self.v_strides = v_strides
        self.qk_layout = gl.constexpr(qk_layout)
        self.pv_layout = gl.constexpr(pv_layout)
        self.q_layout = gl.constexpr(q_layout)
        self.k_layout = gl.constexpr(k_layout)
        self.p_layout = gl.constexpr(p_layout)
        self.v_layout = gl.constexpr(v_layout)
        self.load_layout = gl.constexpr(load_layout)
        self.store_layout = gl.constexpr(store_layout)
        self.k_smem_layout = gl.constexpr(k_smem_layout)
        self.v_smem_layout = gl.constexpr(v_smem_layout)


# ===-----------------------------------------------------------------------===#
# Kernel Program
# ===-----------------------------------------------------------------------===#


@gluon.aggregate
class AttentionProgram:
    cfg: gl.constexpr
    q_ptr: gl.tensor
    k_ptr: gl.tensor
    v_ptr: gl.tensor
    output_ptr: gl.tensor
    sink_ptr: gl.tensor
    lse_ptr: gl.tensor
    seq_base: gl.tensor
    seq_len: gl.tensor
    q_start: gl.tensor
    q_head: gl.tensor
    kv_head: gl.tensor
    log2_threshold: gl.tensor

    @gluon.constexpr_function
    def __init__(
        self,
        cfg,
        q_ptr,
        k_ptr,
        v_ptr,
        output_ptr,
        sink_ptr,
        lse_ptr,
        seq_base,
        seq_len,
        q_start,
        q_head,
        kv_head,
        log2_threshold,
    ):
        self.cfg = gl.constexpr(cfg)
        self.q_ptr = q_ptr
        self.k_ptr = k_ptr
        self.v_ptr = v_ptr
        self.output_ptr = output_ptr
        self.sink_ptr = sink_ptr
        self.lse_ptr = lse_ptr
        self.seq_base = seq_base
        self.seq_len = seq_len
        self.q_start = q_start
        self.q_head = q_head
        self.kv_head = kv_head
        self.log2_threshold = log2_threshold

    @gluon.jit
    def initialize_from_state(
        cfg,
        q_ptr,
        k_ptr,
        v_ptr,
        output_ptr,
        sink_ptr,
        lse_ptr,
        seq_base,
        seq_len,
        query_block,
        q_head,
        log2_threshold,
    ):
        kv_head = q_head // (cfg.N_HEADS // cfg.N_KV_HEADS)
        q_start = query_block * cfg.BLOCK_M
        return AttentionProgram(
            cfg,
            q_ptr,
            k_ptr,
            v_ptr,
            output_ptr,
            sink_ptr,
            lse_ptr,
            seq_base,
            seq_len,
            q_start,
            q_head,
            kv_head,
            log2_threshold,
        )

    @gluon.jit
    def load_q(self, other=None):
        cfg = self.cfg
        offs_m = self.q_start + gl.arange(
            0, cfg.BLOCK_M, layout=gl.SliceLayout(1, cfg.q_layout)
        )
        offs_d = gl.arange(0, cfg.HEAD_DIM, layout=gl.SliceLayout(0, cfg.q_layout))
        offsets = cfg.q_strides.offsets(
            self.seq_base + offs_m[:, None], self.q_head, offs_d[None, :]
        )
        mask = offs_m[:, None] < self.seq_len
        if other is None:
            return cdna4.buffer_load(self.q_ptr, offsets, mask=mask)
        return cdna4.buffer_load(self.q_ptr, offsets, mask=mask, other=other)

    @gluon.jit
    def make_k_offsets(self, kv_start):
        cfg = self.cfg
        offs_n = kv_start + gl.arange(
            0, cfg.BLOCK_N, layout=gl.SliceLayout(1, cfg.load_layout)
        )
        offs_d = gl.arange(0, cfg.HEAD_DIM, layout=gl.SliceLayout(0, cfg.load_layout))
        offsets = cfg.k_strides.offsets(
            self.seq_base + offs_n[:, None], self.kv_head, offs_d[None, :]
        )
        return offsets, offs_n

    @gluon.jit
    def make_v_offsets(self, kv_start):
        cfg = self.cfg
        offs_n = kv_start + gl.arange(
            0, cfg.BLOCK_N, layout=gl.SliceLayout(1, cfg.load_layout)
        )
        offs_d = gl.arange(0, cfg.HEAD_DIM, layout=gl.SliceLayout(0, cfg.load_layout))
        offsets = cfg.v_strides.offsets(
            self.seq_base + offs_n[:, None], self.kv_head, offs_d[None, :]
        )
        return offsets

    @gluon.jit
    def update_k_offsets(self, offsets):
        cfg = self.cfg
        return offsets + cfg.BLOCK_N * cfg.k_strides.stride_t

    @gluon.jit
    def update_v_offsets(self, offsets):
        cfg = self.cfg
        return offsets + cfg.BLOCK_N * cfg.v_strides.stride_t

    @gluon.jit
    def issue_load_k(self, offsets, k_smem, mask=None, other=None):
        if mask is None:
            async_copy.buffer_load_to_shared(k_smem, self.k_ptr, offsets)
        elif other is None:
            async_copy.buffer_load_to_shared(k_smem, self.k_ptr, offsets, mask=mask)
        else:
            async_copy.buffer_load_to_shared(
                k_smem, self.k_ptr, offsets, mask=mask, other=other
            )
        async_copy.commit_group()

    @gluon.jit
    def issue_load_v(self, offsets, v_smem, mask=None, other=None):
        if mask is None:
            async_copy.buffer_load_to_shared(v_smem, self.v_ptr, offsets)
        elif other is None:
            async_copy.buffer_load_to_shared(v_smem, self.v_ptr, offsets, mask=mask)
        else:
            async_copy.buffer_load_to_shared(
                v_smem, self.v_ptr, offsets, mask=mask, other=other
            )
        async_copy.commit_group()

    @gluon.jit
    def shared_load_k(self, k_smem):
        cfg = self.cfg
        k_buffer = k_smem.permute([1, 0])
        return k_buffer.load(cfg.k_layout)

    @gluon.jit
    def shared_load_v(self, v_smem):
        cfg = self.cfg
        return v_smem.load(cfg.v_layout)

    @gluon.jit
    def compute_qk(self, q, k):
        cfg = self.cfg
        qk = gl.zeros(
            [cfg.BLOCK_M, cfg.BLOCK_N], dtype=gl.float32, layout=cfg.qk_layout
        )
        if cfg.IS_FP8:
            return _mfma_unscaled_fp8(q, k, qk)
        return cdna4.mfma(q, k, qk)

    @gluon.jit
    def compute_pv(self, p, v, acc):
        if self.cfg.IS_FP8:
            return _mfma_unscaled_fp8(p, v, acc)
        return cdna4.mfma(p, v, acc)

    @gluon.jit
    def init_attention_state(self):
        cfg = self.cfg
        if cfg.HAS_SINK:
            sink_log2 = gl.load(self.sink_ptr + self.q_head).to(gl.float32) * _INV_LN2
            sink_unscaled = sink_log2 / cfg.SM_SCALE
            m_i = gl.full(
                [cfg.BLOCK_M],
                value=0,
                dtype=gl.float32,
                layout=gl.SliceLayout(1, cfg.pv_layout),
            )
            m_i += sink_unscaled
        else:
            sink_log2 = 0.0
            m_i = gl.full(
                [cfg.BLOCK_M],
                value=-float("inf"),
                dtype=gl.float32,
                layout=gl.SliceLayout(1, cfg.pv_layout),
            )
        l_i = gl.full(
            [cfg.BLOCK_M],
            value=0,
            dtype=gl.float32,
            layout=gl.SliceLayout(1, cfg.pv_layout),
        )
        acc = gl.zeros(
            [cfg.BLOCK_M, cfg.HEAD_DIM], dtype=gl.float32, layout=cfg.pv_layout
        )
        return m_i, l_i, acc, sink_log2

    @gluon.jit
    def softmax(self, qk, m_i, l_i, acc):
        cfg = self.cfg
        # In sliding window case, some rows can see fully masked tiles before
        # any valid KV. Guard the online softmax state so `-inf - -inf` does not
        # produce NaNs. This does not happen when having sink, because m_i
        # is initialized to sink value instead of -inf.
        HAS_INVALID: gl.constexpr = cfg.WINDOW_LEFT >= 0 and not cfg.HAS_SINK

        row_max = max(qk, 1)
        m_new = maximum(m_i, row_max)

        # Skip softmax: a row can be skipped when its max score falls more
        # than log2_threshold below the running max so far (m_i). We compare
        # against m_i rather than m_new (which already includes this block)
        # because using m_new would make the difference 0, and every row
        # would look skippable, on any row where this block sets the new
        # max. We only skip the whole block when every row in it can be
        # skipped.
        if cfg.ENABLE_SKIP_SOFTMAX:
            skip = (row_max - m_i) * cfg.SM_SCALE < self.log2_threshold
            # Padding rows (offs_m >= seq_len) always vote to skip.
            offs_m = self.q_start + gl.arange(
                0, cfg.BLOCK_M, layout=gl.SliceLayout(1, cfg.pv_layout)
            )
            skip |= offs_m >= self.seq_len
            all_skip = gl.sum(skip.to(gl.int32), axis=0) == cfg.BLOCK_M
            # Keeps l_i and acc on the m_i scale, which is what lets the update
            # be elided. Exact for threshold <= 1; above that a voting row can
            # outscore m_i and the dropped max is part of the approximation.
            if all_skip:
                m_new = m_i
        else:
            all_skip = False

        p = gl.zeros(
            [cfg.BLOCK_M, cfg.BLOCK_N],
            dtype=self.q_ptr.dtype.element_ty,
            layout=cfg.p_layout,
        )
        if not all_skip:
            m_new_scaled = m_new * cfg.SM_SCALE
            if HAS_INVALID:
                invalid = m_new == -float("inf")
                m_new_scaled = gl.where(invalid, 0.0, m_new_scaled)

            p_shift = fp8_probability_shift(m_new_scaled, cfg.IS_FP8)
            qk_shifted = qk * cfg.SM_SCALE - p_shift[:, None]
            p_f32 = gl.exp2(qk_shifted)
            m_diff = m_i * cfg.SM_SCALE - m_new_scaled
            if HAS_INVALID:
                m_diff = gl.where(invalid, 0.0, m_diff)

            alpha = gl.exp2(m_diff)
            l_ij = gl.sum(p_f32, axis=1)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, None]
            p = gl.convert_layout(p_f32.to(self.q_ptr.dtype.element_ty), cfg.p_layout)
        return p, m_new, l_i, acc, all_skip

    @gluon.jit
    def apply_sinks(self, l_i, m_i, sink_log2):
        cfg = self.cfg
        if cfg.HAS_SINK:
            l_i += gl.exp2(sink_log2 - fp8_lse_shift(m_i, cfg.SM_SCALE, cfg.IS_FP8))
        return l_i

    @gluon.jit
    def store_output(self, output):
        cfg = self.cfg
        offs_m = self.q_start + gl.arange(
            0, cfg.BLOCK_M, layout=gl.SliceLayout(1, cfg.store_layout)
        )
        offs_d = gl.arange(0, cfg.HEAD_DIM, layout=gl.SliceLayout(0, cfg.store_layout))
        offsets = (
            ((self.seq_base + offs_m[:, None]) * cfg.N_HEADS + self.q_head)
            * cfg.HEAD_DIM
            + offs_d[None, :]
        ).to(gl.int32)
        mask = offs_m[:, None] < self.seq_len
        output = output.to(self.output_ptr.dtype.element_ty)
        cdna4.buffer_store(output, self.output_ptr, offsets, mask=mask)

    @gluon.jit
    def store_lse(self, l_i, m_i):
        cfg = self.cfg
        if cfg.HAS_LSE:
            offs_m = self.q_start + gl.arange(
                0, cfg.BLOCK_M, layout=gl.SliceLayout(1, cfg.pv_layout)
            )
            offsets = ((self.seq_base + offs_m) * cfg.N_HEADS + self.q_head).to(
                gl.int32
            )
            mask = offs_m < self.seq_len
            lse_l_i = gl.where(l_i > 0.0, l_i, 1.0)
            # Softmax runs in base 2, so `fp8_lse_shift(m_i) + log2(l_i)` is
            # the base-2 LSE; scale by ln 2 for the natural-log contract.
            lse = (
                fp8_lse_shift(m_i, cfg.SM_SCALE, cfg.IS_FP8) + gl.log2(lse_l_i)
            ) * _LN2
            cdna4.buffer_store(lse, self.lse_ptr, offsets, mask=mask)


@gluon.aggregate
class ProgramScheduler:
    # ProgramScheduler only controls the persistent work order. Attention
    # semantics such as sliding-window masking remain in AttentionConfig.
    cfg: gl.constexpr
    swizzled_order: gl.constexpr
    work: gl.tensor
    total_work: gl.tensor
    num_q_blocks: gl.tensor
    slot_valid: gl.tensor
    batch_slot: gl.tensor
    q_head: gl.tensor
    q_slot: gl.tensor
    q_cycles_per_batch_group: gl.tensor
    counter_ptr: gl.tensor
    batch_size: gl.tensor
    batch_slots: gl.tensor
    q_slots: gl.tensor

    @gluon.constexpr_function
    def __init__(
        self,
        cfg,
        swizzled_order,
        work,
        total_work,
        num_q_blocks,
        slot_valid,
        batch_slot,
        q_head,
        q_slot,
        q_cycles_per_batch_group,
        counter_ptr,
        batch_size,
        batch_slots,
        q_slots,
    ):
        self.cfg = gl.constexpr(cfg)
        self.swizzled_order = gl.constexpr(swizzled_order)
        self.work = work
        self.total_work = total_work
        self.num_q_blocks = num_q_blocks
        self.slot_valid = slot_valid
        self.batch_slot = batch_slot
        self.q_head = q_head
        self.q_slot = q_slot
        self.q_cycles_per_batch_group = q_cycles_per_batch_group
        self.counter_ptr = counter_ptr
        self.batch_size = batch_size
        self.batch_slots = batch_slots
        self.q_slots = q_slots

    @gluon.jit
    def create(
        cfg,
        batch_size,
        batch_slots,
        q_slots,
        max_seqlen_q,
        counter_ptr,
        swizzled_order: gl.constexpr,
    ):
        num_q_blocks = (max_seqlen_q + cfg.BLOCK_M - 1) // cfg.BLOCK_M

        start_pid = gl.program_id(axis=0)
        pids_per_xcd: gl.constexpr = cfg.NUM_BLOCKS // cfg.NUM_XCDS
        xcd = start_pid % cfg.NUM_XCDS
        local_pid = start_pid // cfg.NUM_XCDS
        logical_pid = xcd * pids_per_xcd + local_pid

        if swizzled_order:
            # batch_slots requests run side by side, each split over q_slots
            # workgroups per head (see _get_slot_split).
            q_cycles_per_batch_group = (num_q_blocks + q_slots - 1) // q_slots
            num_batch_groups = (batch_size + batch_slots - 1) // batch_slots

            active_slots = batch_slots * cfg.N_HEADS * q_slots

            # DYNAMIC_SCHED replaces the static slot assignment with a global
            # ticket counter, so a workgroup drawing cheap items keeps drawing
            # instead of idling.
            if cfg.DYNAMIC_SCHED:
                # Padded up to a whole number of head groups, so the tail group
                # decodes past the real heads and get_program drops those.
                group_size: gl.constexpr = cfg.DYNAMIC_SCHED
                n_groups = (batch_size * cfg.N_HEADS + group_size - 1) // group_size
                total_work = n_groups * group_size * num_q_blocks
                work = gl.atomic_add(counter_ptr, 1, sem="relaxed", scope="gpu")
                slot_valid = logical_pid >= 0
            else:
                total_work = num_batch_groups * q_cycles_per_batch_group
                zero = logical_pid - logical_pid
                work = zero
                slot_valid = logical_pid < active_slots

            safe_pid = gl.where(slot_valid, logical_pid, 0)
            q_slot = safe_pid % q_slots
            head_batch_slot = safe_pid // q_slots
            q_head = head_batch_slot % cfg.N_HEADS
            batch_slot = head_batch_slot // cfg.N_HEADS
        else:
            # Flat order: workgroups stride over (request, head, query block)
            # items, and the slot split is unused.
            total_work = batch_size * cfg.N_HEADS * num_q_blocks
            zero = logical_pid - logical_pid
            slot_valid = logical_pid >= 0
            batch_slot = zero
            q_head = zero
            q_slot = zero
            q_cycles_per_batch_group = num_q_blocks
            work = logical_pid

        return ProgramScheduler(
            gl.constexpr(cfg),
            swizzled_order,
            work,
            total_work,
            num_q_blocks,
            slot_valid,
            batch_slot,
            q_head,
            q_slot,
            q_cycles_per_batch_group,
            counter_ptr,
            batch_size,
            batch_slots,
            q_slots,
        )

    @gluon.jit
    def has_work(self):
        return self.work < self.total_work

    @gluon.jit
    def advance(self):
        cfg = self.cfg
        if self.swizzled_order:
            if cfg.DYNAMIC_SCHED:
                # At the end of the iteration, so the increment overlaps the
                # tile just issued.
                next_work = gl.atomic_add(
                    self.counter_ptr, 1, sem="relaxed", scope="gpu"
                )
            else:
                next_work = self.work + 1
        else:
            next_work = self.work + cfg.NUM_BLOCKS
        return ProgramScheduler(
            gl.constexpr(cfg),
            self.swizzled_order,
            next_work,
            self.total_work,
            self.num_q_blocks,
            self.slot_valid,
            self.batch_slot,
            self.q_head,
            self.q_slot,
            self.q_cycles_per_batch_group,
            self.counter_ptr,
            self.batch_size,
            self.batch_slots,
            self.q_slots,
        )

    @gluon.jit
    def get_program(
        self,
        q_ptr,
        k_ptr,
        v_ptr,
        output_ptr,
        sink_ptr,
        lse_ptr,
        cu_seqlens_ptr,
        log2_threshold,
    ):
        cfg = self.cfg
        if self.swizzled_order and cfg.DYNAMIC_SCHED:
            # Decode which ticket this workgroup drew. No workgroup owns a
            # fixed item, so any workgroup can pick up any (batch, head,
            # query block) tile.
            #
            # Query blocks are issued in descending order, since causal
            # masking makes later blocks more expensive and the last tile
            # still running sets the total time. This also makes the q-slot
            # swizzle below unnecessary.
            #
            # DYNAMIC_SCHED is not an on/off flag; it is the number of heads
            # grouped together. The launcher sets it to N_HEADS / N_KV_HEADS,
            # since query heads in the same group already share one KV head,
            # so grouping them costs no extra memory footprint.
            GROUP: gl.constexpr = cfg.DYNAMIC_SCHED
            per_group = GROUP * self.num_q_blocks
            ticket = self.work
            group = ticket // per_group
            within = ticket - group * per_group
            qb_index = within // GROUP
            head_in_group = within - qb_index * GROUP
            query_block = self.num_q_blocks - 1 - qb_index
            flat_head = group * GROUP + head_in_group
            q_head = flat_head % cfg.N_HEADS
            batch = flat_head // cfg.N_HEADS
            valid = (
                (flat_head < self.batch_size * cfg.N_HEADS)
                & (query_block >= 0)
                & (query_block < self.num_q_blocks)
            )

            safe_batch = gl.where(valid, batch, 0)
            seq_base = gl.load(cu_seqlens_ptr + safe_batch)
            seq_end = gl.load(cu_seqlens_ptr + safe_batch + 1)
            seq_len = seq_end - seq_base
            program = AttentionProgram.initialize_from_state(
                cfg,
                q_ptr,
                k_ptr,
                v_ptr,
                output_ptr,
                sink_ptr,
                lse_ptr,
                seq_base,
                seq_len,
                gl.where(valid, query_block, 0),
                q_head,
                log2_threshold,
            )
            return program, valid & (program.q_start < program.seq_len)

        elif self.swizzled_order:
            q_cycle_global = self.work
            batch_group = q_cycle_global // self.q_cycles_per_batch_group
            q_cycle = q_cycle_global - batch_group * self.q_cycles_per_batch_group

            # Swizzled order balances full-causal work across q slots. Later query
            # blocks attend more KV tiles than earlier query blocks, so assigning
            # q slots in strictly increasing q-block order can leave some slots
            # with mostly expensive work. Each q-cycle alternates slot direction:
            #   q_slots = 4
            #   q_cycle 0: slots 0,1,2,3 -> q blocks 0,1,2,3
            #   q_cycle 1: slots 0,1,2,3 -> q blocks 7,6,5,4
            #   q_cycle 2: slots 0,1,2,3 -> q blocks 8,9,10,11
            query_block_inc = q_cycle * self.q_slots + self.q_slot
            query_block_dec = q_cycle * self.q_slots + (self.q_slots - 1 - self.q_slot)
            query_block = gl.where(q_cycle % 2 == 0, query_block_inc, query_block_dec)
            batch = batch_group * self.batch_slots + self.batch_slot
            # The last batch group can be partly filled; its spare batch slots
            # must not read past the end of cu_seqlens.
            valid = (
                self.slot_valid
                & (batch < self.batch_size)
                & (query_block < self.num_q_blocks)
            )

            safe_batch = gl.where(valid, batch, 0)
            seq_base = gl.load(cu_seqlens_ptr + safe_batch)
            seq_end = gl.load(cu_seqlens_ptr + safe_batch + 1)
            seq_len = seq_end - seq_base
            program = AttentionProgram.initialize_from_state(
                cfg,
                q_ptr,
                k_ptr,
                v_ptr,
                output_ptr,
                sink_ptr,
                lse_ptr,
                seq_base,
                seq_len,
                query_block,
                self.q_head,
                log2_threshold,
            )
            return program, valid & (program.q_start < program.seq_len)

        else:
            query_block = self.work % self.num_q_blocks
            head_batch = self.work // self.num_q_blocks
            q_head = head_batch % cfg.N_HEADS
            batch = head_batch // cfg.N_HEADS
            seq_base = gl.load(cu_seqlens_ptr + batch)
            seq_end = gl.load(cu_seqlens_ptr + batch + 1)
            seq_len = seq_end - seq_base
            program = AttentionProgram.initialize_from_state(
                cfg,
                q_ptr,
                k_ptr,
                v_ptr,
                output_ptr,
                sink_ptr,
                lse_ptr,
                seq_base,
                seq_len,
                query_block,
                q_head,
                log2_threshold,
            )
            return program, program.q_start < program.seq_len


@gluon.jit
def process_attention_tile(
    program: AttentionProgram,
    k_smem: gl.shared_memory_descriptor,
    v_smem: gl.shared_memory_descriptor,
    boundary_mask0=None,
    boundary_mask1=None,
):
    cfg = program.cfg
    q = program.load_q()
    m_i, l_i, acc, sink_log2 = program.init_attention_state()

    main_end = program.q_start // cfg.BLOCK_N
    base_k_offsets, base_offs_n = program.make_k_offsets(0)
    base_v_offsets = program.make_v_offsets(0)

    k_offsets = base_k_offsets
    v_offsets = base_v_offsets
    offs_n = base_offs_n

    for _ in range(0, main_end):
        program.issue_load_k(k_offsets, k_smem)
        if cfg.DEFER_V_LOAD:
            async_copy.wait_group(0)
            k = program.shared_load_k(k_smem)
            qk = program.compute_qk(q, k)
            p, m_i, l_i, acc, all_skip = program.softmax(qk, m_i, l_i, acc)

            if not (cfg.ENABLE_SKIP_SOFTMAX and all_skip):
                program.issue_load_v(v_offsets, v_smem)
                async_copy.wait_group(0)
                v = program.shared_load_v(v_smem)
                acc = program.compute_pv(p, v, acc)
        else:
            program.issue_load_v(v_offsets, v_smem)

            async_copy.wait_group(1)
            k = program.shared_load_k(k_smem)
            qk = program.compute_qk(q, k)
            p, m_i, l_i, acc, all_skip = program.softmax(qk, m_i, l_i, acc)

            async_copy.wait_group(0)
            v = program.shared_load_v(v_smem)
            if not (cfg.ENABLE_SKIP_SOFTMAX and all_skip):
                acc = program.compute_pv(p, v, acc)

        k_offsets = program.update_k_offsets(k_offsets)
        v_offsets = program.update_v_offsets(v_offsets)
        offs_n = offs_n + cfg.BLOCK_N

    # The main loop handles prefix tiles; the two boundary tiles are causal.
    # DEFER_V_LOAD does not apply: diagonal tiles are almost never fully
    # skipped, so V is co-issued with K here.
    boundary_start = main_end * cfg.BLOCK_N
    k_offsets, offs_n = program.make_k_offsets(boundary_start)
    v_offsets = program.make_v_offsets(boundary_start)
    mask = offs_n[:, None] < program.seq_len
    program.issue_load_k(k_offsets, k_smem, mask=mask, other=0.0)
    program.issue_load_v(v_offsets, v_smem, mask=mask, other=0.0)

    async_copy.wait_group(1)
    k = program.shared_load_k(k_smem)
    qk = program.compute_qk(q, k)
    qk = gl.where(boundary_mask0, qk, -float("inf"))
    p, m_i, l_i, acc, all_skip = program.softmax(qk, m_i, l_i, acc)

    async_copy.wait_group(0)
    v = program.shared_load_v(v_smem)
    if not (cfg.ENABLE_SKIP_SOFTMAX and all_skip):
        acc = program.compute_pv(p, v, acc)

    boundary_start = boundary_start + cfg.BLOCK_N
    k_offsets, offs_n = program.make_k_offsets(boundary_start)
    v_offsets = program.make_v_offsets(boundary_start)
    mask = offs_n[:, None] < program.seq_len
    program.issue_load_k(k_offsets, k_smem, mask=mask, other=0.0)
    program.issue_load_v(v_offsets, v_smem, mask=mask, other=0.0)

    async_copy.wait_group(1)
    k = program.shared_load_k(k_smem)
    qk = program.compute_qk(q, k)
    qk = gl.where(boundary_mask1, qk, -float("inf"))
    p, m_i, l_i, acc, all_skip = program.softmax(qk, m_i, l_i, acc)

    async_copy.wait_group(0)
    v = program.shared_load_v(v_smem)
    if not (cfg.ENABLE_SKIP_SOFTMAX and all_skip):
        acc = program.compute_pv(p, v, acc)

    l_i = program.apply_sinks(l_i, m_i, sink_log2)
    program.store_lse(l_i, m_i)
    denom = gl.where(l_i > 0.0, l_i, 1.0)
    recip_denom = 1.0 / denom
    output = acc * recip_denom[:, None]
    output = gl.convert_layout(output, cfg.store_layout)
    program.store_output(output)


@gluon.jit
def process_sliding_kv_tile(
    program: AttentionProgram,
    k_smem: gl.shared_memory_descriptor,
    v_smem: gl.shared_memory_descriptor,
    q,
    kv_start,
    mask_n,
    mask_diff,
    m_i,
    l_i,
    acc,
):
    cfg = program.cfg
    k_offsets, offs_n = program.make_k_offsets(kv_start)
    v_offsets = program.make_v_offsets(kv_start)
    mask = offs_n[:, None] < program.seq_len
    program.issue_load_k(k_offsets, k_smem, mask=mask)
    program.issue_load_v(v_offsets, v_smem, mask=mask, other=0.0)

    valid = mask_diff.to(gl.uint32) <= cfg.WINDOW_LEFT
    if kv_start + cfg.BLOCK_N > program.seq_len:
        valid &= mask_n[None, :] < program.seq_len

    async_copy.wait_group(1)
    k = program.shared_load_k(k_smem)
    qk = program.compute_qk(q, k)
    qk = gl.where(valid, qk, -float("inf"))
    p, m_i, l_i, acc, all_skip = program.softmax(qk, m_i, l_i, acc)

    async_copy.wait_group(0)
    v = program.shared_load_v(v_smem)
    if not (cfg.ENABLE_SKIP_SOFTMAX and all_skip):
        acc = program.compute_pv(p, v, acc)
    return m_i, l_i, acc


@gluon.jit
def process_short_window_attention_tile(
    program: AttentionProgram,
    k_smem: gl.shared_memory_descriptor,
    v_smem: gl.shared_memory_descriptor,
    MAX_KV_TILES: gl.constexpr,
):
    # A short window is unrolled, so the compiler can overlap its tiles.
    # The launcher forces DEFER_V_LOAD off here: too few KV tiles for the
    # saved traffic to cover the cost of deferring.
    cfg = program.cfg
    q = program.load_q()
    m_i, l_i, acc, sink_log2 = program.init_attention_state()

    kv_start = program.q_start - cfg.WINDOW_LEFT
    kv_start = gl.where(kv_start > 0, (kv_start // cfg.BLOCK_N) * cfg.BLOCK_N, 0)
    offs_m = program.q_start + gl.arange(
        0, cfg.BLOCK_M, layout=gl.SliceLayout(1, cfg.qk_layout)
    )
    mask_n = kv_start + gl.arange(
        0, cfg.BLOCK_N, layout=gl.SliceLayout(0, cfg.qk_layout)
    )
    mask_diff = offs_m[:, None] - mask_n[None, :]

    for _ in gl.static_range(MAX_KV_TILES):
        m_i, l_i, acc = process_sliding_kv_tile(
            program, k_smem, v_smem, q, kv_start, mask_n, mask_diff, m_i, l_i, acc
        )
        kv_start = kv_start + cfg.BLOCK_N
        mask_n = mask_n + cfg.BLOCK_N
        mask_diff = mask_diff - cfg.BLOCK_N

    l_i = program.apply_sinks(l_i, m_i, sink_log2)
    program.store_lse(l_i, m_i)
    denom = gl.where(l_i > 0.0, l_i, 1.0)
    recip_denom = 1.0 / denom
    output = acc * recip_denom[:, None]
    output = gl.convert_layout(output, cfg.store_layout)
    program.store_output(output)


@gluon.jit
def process_long_window_attention_tile(
    program: AttentionProgram,
    k_smem: gl.shared_memory_descriptor,
    v_smem: gl.shared_memory_descriptor,
):
    # A long window (such as 4096) loops over only the tiles that both the
    # window and the request reach: unrolling it compiles slowly and makes
    # a short request pay for the whole window.
    # The launcher forces DEFER_V_LOAD off here: too few KV tiles for the
    # saved traffic to cover the cost of deferring.
    cfg = program.cfg
    q = program.load_q()
    m_i, l_i, acc, sink_log2 = program.init_attention_state()

    kv_start = program.q_start - cfg.WINDOW_LEFT
    kv_start = gl.where(kv_start > 0, (kv_start // cfg.BLOCK_N) * cfg.BLOCK_N, 0)
    offs_m = program.q_start + gl.arange(
        0, cfg.BLOCK_M, layout=gl.SliceLayout(1, cfg.qk_layout)
    )
    mask_n = kv_start + gl.arange(
        0, cfg.BLOCK_N, layout=gl.SliceLayout(0, cfg.qk_layout)
    )
    mask_diff = offs_m[:, None] - mask_n[None, :]

    kv_end = program.q_start + cfg.BLOCK_M
    kv_end = gl.where(kv_end < program.seq_len, kv_end, program.seq_len)
    num_kv_tiles = (kv_end - kv_start + cfg.BLOCK_N - 1) // cfg.BLOCK_N
    for _ in range(0, num_kv_tiles):
        m_i, l_i, acc = process_sliding_kv_tile(
            program, k_smem, v_smem, q, kv_start, mask_n, mask_diff, m_i, l_i, acc
        )
        kv_start = kv_start + cfg.BLOCK_N
        mask_n = mask_n + cfg.BLOCK_N
        mask_diff = mask_diff - cfg.BLOCK_N

    l_i = program.apply_sinks(l_i, m_i, sink_log2)
    program.store_lse(l_i, m_i)
    denom = gl.where(l_i > 0.0, l_i, 1.0)
    recip_denom = 1.0 / denom
    output = acc * recip_denom[:, None]
    output = gl.convert_layout(output, cfg.store_layout)
    program.store_output(output)


# ===-----------------------------------------------------------------------===#
# Entry Point
# ===-----------------------------------------------------------------------===#


# The batch size, its slot split, and the longest query length change with
# every prefill batch. They are runtime arguments, and Triton's value
# specialization (equal to 1, divisible by 16) is turned off for them, so each
# model config compiles once.
_PER_CALL_ARGS = ["batch_size", "batch_slots", "q_slots", "max_seqlen_q"]


@gluon.jit(do_not_specialize=_PER_CALL_ARGS)
def gluon_mha_prefill_gfx950(
    q_ptr,
    k_ptr,
    v_ptr,
    cu_seqlens_ptr,
    output_ptr,
    sink_ptr,
    lse_ptr,
    sched_counter_ptr,
    Q_STRIDE_T: gl.constexpr,
    Q_STRIDE_H: gl.constexpr,
    Q_STRIDE_D: gl.constexpr,
    K_STRIDE_T: gl.constexpr,
    K_STRIDE_H: gl.constexpr,
    K_STRIDE_D: gl.constexpr,
    V_STRIDE_T: gl.constexpr,
    V_STRIDE_H: gl.constexpr,
    V_STRIDE_D: gl.constexpr,
    N_HEADS: gl.constexpr,
    N_KV_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    SM_SCALE: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    batch_size,
    batch_slots,
    q_slots,
    max_seqlen_q,
    HAS_SINK: gl.constexpr,
    HAS_LSE: gl.constexpr,
    WINDOW_LEFT: gl.constexpr,
    IS_FP8: gl.constexpr,
    ENABLE_SKIP_SOFTMAX: gl.constexpr,
    DEFER_V_LOAD: gl.constexpr,
    DYNAMIC_SCHED: gl.constexpr,
    log2_threshold,
):
    cfg = AttentionConfig(
        N_HEADS,
        N_KV_HEADS,
        HEAD_DIM,
        SM_SCALE,
        BLOCK_M,
        BLOCK_N,
        NUM_WARPS,
        HAS_SINK,
        HAS_LSE,
        -1,
        IS_FP8,
        ENABLE_SKIP_SOFTMAX,
        DEFER_V_LOAD,
        DYNAMIC_SCHED,
        k_ptr.dtype.element_ty,
        InputStrides(Q_STRIDE_T, Q_STRIDE_H, Q_STRIDE_D),
        InputStrides(K_STRIDE_T, K_STRIDE_H, K_STRIDE_D),
        InputStrides(V_STRIDE_T, V_STRIDE_H, V_STRIDE_D),
    )
    k_smem = gl.allocate_shared_memory(
        k_ptr.dtype.element_ty,
        [cfg.BLOCK_N, cfg.HEAD_DIM],
        cfg.k_smem_layout,
    )
    v_smem = gl.allocate_shared_memory(
        v_ptr.dtype.element_ty,
        [cfg.BLOCK_N, cfg.HEAD_DIM],
        cfg.v_smem_layout,
    )

    scheduler = ProgramScheduler.create(
        cfg, batch_size, batch_slots, q_slots, max_seqlen_q, sched_counter_ptr, True
    )
    mask_offs_m = gl.arange(0, cfg.BLOCK_M, layout=gl.SliceLayout(1, cfg.qk_layout))
    mask_offs_n = gl.arange(0, cfg.BLOCK_N, layout=gl.SliceLayout(0, cfg.qk_layout))
    boundary_mask0 = mask_offs_n[None, :] <= mask_offs_m[:, None]
    boundary_mask1 = (mask_offs_n[None, :] + cfg.BLOCK_N) <= mask_offs_m[:, None]

    while scheduler.has_work():
        program, active = scheduler.get_program(
            q_ptr,
            k_ptr,
            v_ptr,
            output_ptr,
            sink_ptr,
            lse_ptr,
            cu_seqlens_ptr,
            log2_threshold,
        )
        # Requests shorter than BLOCK_N take the same path as longer ones. A
        # separate register-only path for them let the gfx950 compiler reuse
        # the spill slot of a loop-invariant buffer descriptor, so the next
        # tile on the same workgroup read K from the wrong tensor.
        if active:
            process_attention_tile(
                program, k_smem, v_smem, boundary_mask0, boundary_mask1
            )
        scheduler = scheduler.advance()


@gluon.jit(do_not_specialize=_PER_CALL_ARGS)
def gluon_mha_prefill_sliding_gfx950(
    q_ptr,
    k_ptr,
    v_ptr,
    cu_seqlens_ptr,
    output_ptr,
    sink_ptr,
    lse_ptr,
    sched_counter_ptr,
    Q_STRIDE_T: gl.constexpr,
    Q_STRIDE_H: gl.constexpr,
    Q_STRIDE_D: gl.constexpr,
    K_STRIDE_T: gl.constexpr,
    K_STRIDE_H: gl.constexpr,
    K_STRIDE_D: gl.constexpr,
    V_STRIDE_T: gl.constexpr,
    V_STRIDE_H: gl.constexpr,
    V_STRIDE_D: gl.constexpr,
    N_HEADS: gl.constexpr,
    N_KV_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    SM_SCALE: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    batch_size,
    batch_slots,
    q_slots,
    max_seqlen_q,
    HAS_SINK: gl.constexpr,
    HAS_LSE: gl.constexpr,
    WINDOW_LEFT: gl.constexpr,
    IS_FP8: gl.constexpr,
    ENABLE_SKIP_SOFTMAX: gl.constexpr,
    DEFER_V_LOAD: gl.constexpr,
    DYNAMIC_SCHED: gl.constexpr,
    log2_threshold,
):
    cfg = AttentionConfig(
        N_HEADS,
        N_KV_HEADS,
        HEAD_DIM,
        SM_SCALE,
        BLOCK_M,
        BLOCK_N,
        NUM_WARPS,
        HAS_SINK,
        HAS_LSE,
        WINDOW_LEFT,
        IS_FP8,
        ENABLE_SKIP_SOFTMAX,
        DEFER_V_LOAD,
        DYNAMIC_SCHED,
        k_ptr.dtype.element_ty,
        InputStrides(Q_STRIDE_T, Q_STRIDE_H, Q_STRIDE_D),
        InputStrides(K_STRIDE_T, K_STRIDE_H, K_STRIDE_D),
        InputStrides(V_STRIDE_T, V_STRIDE_H, V_STRIDE_D),
    )
    k_smem = gl.allocate_shared_memory(
        k_ptr.dtype.element_ty,
        [cfg.BLOCK_N, cfg.HEAD_DIM],
        cfg.k_smem_layout,
    )
    v_smem = gl.allocate_shared_memory(
        v_ptr.dtype.element_ty,
        [cfg.BLOCK_N, cfg.HEAD_DIM],
        cfg.v_smem_layout,
    )

    # Number of KV tiles a BLOCK_M query tile can see through the window.
    MAX_KV_TILES: gl.constexpr = (
        cfg.BLOCK_M + cfg.WINDOW_LEFT + cfg.BLOCK_N - 1
    ) // cfg.BLOCK_N
    scheduler = ProgramScheduler.create(
        cfg, batch_size, batch_slots, q_slots, max_seqlen_q, sched_counter_ptr, False
    )
    while scheduler.has_work():
        program, active = scheduler.get_program(
            q_ptr,
            k_ptr,
            v_ptr,
            output_ptr,
            sink_ptr,
            lse_ptr,
            cu_seqlens_ptr,
            log2_threshold,
        )
        # Requests shorter than BLOCK_N take the same path as longer ones. A
        # separate register-only path for them let the gfx950 compiler reuse
        # the spill slot of a loop-invariant buffer descriptor, so the next
        # tile on the same workgroup read K from the wrong tensor.
        if active:
            if MAX_KV_TILES <= 8:
                process_short_window_attention_tile(
                    program, k_smem, v_smem, MAX_KV_TILES
                )
            else:
                process_long_window_attention_tile(program, k_smem, v_smem)
        scheduler = scheduler.advance()


# Persistent grid size; AttentionConfig.NUM_BLOCKS mirrors it in the kernels.
_NUM_BLOCKS = 512


def _get_slot_split(batch_size: int, n_heads: int) -> tuple[int, int]:
    """Static persistent schedule: how many requests run side by side
    (batch slots) and how many workgroups split each request's query blocks
    per head (q slots), so that batch_slots * n_heads * q_slots fits the grid.

    It follows the batch size, so the kernels take it as runtime arguments:
    compile-time ones would recompile them for every new batch size while
    serving. Computing it once per launch here keeps the integer divisions
    out of every workgroup.
    """
    batch_slots = min(batch_size, _NUM_BLOCKS // n_heads)
    return batch_slots, _NUM_BLOCKS // (batch_slots * n_heads)


class LaunchConfig(NamedTuple):
    n_heads: int
    n_kv_heads: int
    head_dim: int
    sm_scale: float
    block_m: int
    block_n: int
    num_warps: int
    batch_size: int
    batch_slots: int
    q_slots: int
    max_seqlen: int
    window_left: int
    grid: tuple[int, ...]
    log2_threshold: float


def get_config(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen: int,
    window_left: int,
    softmax_scale: float | None,
    skip_softmax_threshold: float,
) -> LaunchConfig:
    n_heads = q.shape[1]
    n_kv_heads = k.shape[1]
    head_dim = q.shape[2]
    block_m = 128
    block_n = 64
    num_warps = 4
    batch_size = cu_seqlens_q.numel() - 1
    batch_slots, q_slots = _get_slot_split(batch_size, n_heads)
    window_left = window_left if window_left >= 0 else -1
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)
    sm_scale = softmax_scale * _INV_LN2_VALUE
    log2_threshold = (
        math.log(skip_softmax_threshold) * _INV_LN2_VALUE
        if skip_softmax_threshold > 0.0
        else 0.0
    )
    return LaunchConfig(
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        sm_scale=sm_scale,
        block_m=block_m,
        block_n=block_n,
        num_warps=num_warps,
        batch_size=batch_size,
        batch_slots=batch_slots,
        q_slots=q_slots,
        max_seqlen=max_seqlen,
        window_left=window_left,
        grid=(_NUM_BLOCKS,),
        log2_threshold=log2_threshold,
    )


def launch_gluon_mha_prefill_gfx950(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: list[int],
    max_seqlen: int,
    window_left: int = -1,
    logit_cap: float = 0.0,
    sinks: torch.Tensor | None = None,
    return_lse: bool = False,
    softmax_scale: float | None = None,
    skip_softmax_threshold: float = 0.0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Causal MHA prefill for gfx950, optionally with skip-softmax sparsity.

    Args:
        skip_softmax_threshold: a K/V block is skipped only when every row
            in the query tile has exp(block_max_score - running_max) below
            this threshold; if even one row misses, the block runs normally
            and its result is exact. The skip rate depends on the score
            distribution and must be calibrated per model and sequence
            length. 0.0 (default) is exact dense attention. A nonzero value
            also switches the persistent scheduler to the dynamic work
            counter, which is needed for the skipped work to actually save
            wall-clock time, and defers each block's V load until its skip
            decision is known, so a skipped block costs no V traffic
            either. Both apply to the causal main loop only: the
            sliding-window kernel and the two boundary tiles always load V
            together with K, and output is bit-identical either way.

    Returns:
        The attention output with the same shape as ``q``, or
        ``(output, lse)`` when ``return_lse`` is set.
    """
    total_tokens, n_heads, _ = q.shape
    # The strides are compiled into the kernels, which lets K and V share
    # their load offsets when their rows have the same layout. A caller's
    # rows may arrive as views or as compact copies (a packed QKV projection
    # may yield views on some batches and copies on others), so compact the
    # views here: one binary serves both, at the cost of copying the views.
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    config = get_config(
        q=q,
        k=k,
        cu_seqlens_q=cu_seqlens,
        max_seqlen=max_seqlen,
        window_left=window_left,
        softmax_scale=softmax_scale,
        skip_softmax_threshold=skip_softmax_threshold,
    )
    enable_skip_softmax = skip_softmax_threshold > 0.0
    is_fp8 = q.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    out_dtype = torch.bfloat16 if is_fp8 else q.dtype
    output = torch.empty(q.shape, device=q.device, dtype=out_dtype)
    lse = (
        torch.empty((total_tokens, n_heads), device=q.device, dtype=torch.float32)
        if return_lse
        else None
    )
    has_sink = sinks is not None
    has_lse = return_lse
    sink_arg = sinks if sinks is not None else q
    lse_arg = lse if lse is not None else q

    is_sliding = config.window_left >= 0
    # Deferring V's load only pays off once some blocks are actually
    # skipped; the sliding kernel ignores DEFER_V_LOAD entirely.
    defer_v_load = enable_skip_softmax and not is_sliding

    # Tied to the threshold rather than a separate option: it rebalances the
    # imbalance skip-softmax creates, and costs about 2% with no sparsity to
    # earn it back. The sliding kernel is not persistent, so it gains nothing.
    # See ProgramScheduler.get_program for why the group size is the GQA ratio.
    dynamic_sched = (
        config.n_heads // config.n_kv_heads
        if enable_skip_softmax and not is_sliding
        else 0
    )
    # Starts at zero: every ticket is drawn from it, including each
    # workgroup's first.
    sched_counter = (
        torch.zeros(1, device=q.device, dtype=torch.int32) if dynamic_sched else q
    )

    kernel = (
        gluon_mha_prefill_sliding_gfx950 if is_sliding else gluon_mha_prefill_gfx950
    )
    kernel[config.grid](
        q,
        k,
        v,
        cu_seqlens,
        output,
        sink_arg,
        lse_arg,
        sched_counter,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        config.n_heads,
        config.n_kv_heads,
        config.head_dim,
        config.sm_scale,
        config.block_m,
        config.block_n,
        config.num_warps,
        config.batch_size,
        config.batch_slots,
        config.q_slots,
        config.max_seqlen,
        has_sink,
        has_lse,
        config.window_left,
        is_fp8,
        enable_skip_softmax,
        defer_v_load,
        dynamic_sched,
        config.log2_threshold,
        num_warps=config.num_warps,
    )
    if return_lse:
        return output, lse
    return output
