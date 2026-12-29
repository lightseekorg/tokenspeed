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

"""GVR multicast and fused receive/owned selection for DCP4 decode."""

from contextlib import contextmanager

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from tokenspeed_kernel.ops.attention.dsa.gvr_topk import _gvr_host as host
from tokenspeed_kernel.ops.attention.dsa.gvr_topk import _zero_row_starts, gvr_workspace
from tokenspeed_kernel.ops.communication._cute_dsl.ll_exchange import (
    _finish,
    _globaltimer,
    _load_count,
)
from tokenspeed_kernel.platform import pdl_enabled
from tokenspeed_kernel.selection import resolve_kernel_override
from tokenspeed_kernel.thirdparty.cute_dsl.gvr_topk.gvr_topk_decode_self_sampling import (
    GvrMainKernel,
)
from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.dsa.indexer import (
    SELECT_THREADS,
    SELECT_WARPS,
    block_exclusive,
    order_key,
    shared_add,
    topdown,
)

RANKS, ROWS, PAGE = 4, 96, 64
TOPK = 2 * SELECT_THREADS
ROW_BYTES = TOPK * 2
RANK_BYTES = ROWS * ROW_BYTES


@dsl_user_op
def _send_pair(dst, lo, hi, *, loc=None, ip=None):
    # Both floats are exact BF16 expansions. Reserve the all-ones word for
    # an empty slot by mapping it to a different pair of NaNs.
    llvm.inline_asm(
        None,
        [v.ir_value(loc=loc, ip=ip) for v in (dst, lo, hi)],
        """{ .reg .b32 word,a,b; .reg .pred p;
        mov.b32 a,$1; mov.b32 b,$2;
        prmt.b32 word,a,b,0x7632;
        setp.eq.u32 p,word,0xffffffff; @p mov.b32 word,0x7fffffff;
        st.relaxed.sys.global.b32 [$0],word; }""",
        "l,f,f",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _receive_pair(addr, deadline, *, loc=None, ip=None):
    # Each word is both payload and readiness signal. Only this thread
    # consumes it; re-arm before publishing the completed call.
    word = llvm.inline_asm(
        T.i32(),
        [v.ir_value(loc=loc, ip=ip) for v in (addr, deadline)],
        """{ .reg .b32 x,empty; .reg .pred p; .reg .b64 now;
        mov.b32 empty, 0xffffffff;
        retry${:uid}:
        ld.relaxed.sys.global.b32 x, [$1];
        setp.ne.u32 p,x,empty; @p bra ready${:uid};
        mov.u64 now,%globaltimer;
        setp.lt.u64 p,now,$2; @p bra retry${:uid};
        trap;
        ready${:uid}:
        st.global.b32 [$1],empty;
        mov.b32 $0,x; }""",
        "=r,l,l",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(word)


@cute.jit
def _row_address(base, call, row, tid):
    parity = Int64(call & Uint64(1))
    return (
        base + parity * (RANKS * RANK_BYTES) + Int64(row) * ROW_BYTES + Int64(tid) * 4
    )


class MulticastGVR(GvrMainKernel):
    def __init__(self, tpl, bounds, tail):
        super().__init__(
            *tpl[:6],
            varlen=True,
            hint_free=True,
            prefill=True,
            dtype=cutlass.BFloat16,
            pdl=True,
            staged_k=TOPK,
        )
        self.bounds, self.tail = bounds, tail

    @cute.jit
    def __call__(
        self,
        logits,
        lengths,
        candidates,
        pages,
        dst: Int64,
        ctrl: Int64,
        workspace,
        starts,
        stream,
    ):
        # The prefill ABI uses lengths as pre_idx and starts as kv_lens.
        self.kern(
            logits,
            lengths,
            (candidates, pages, dst, ctrl),
            workspace,
            Int32(0),
            Int32(logits.shape[1]),
            Int32(TOPK),
            Int32(self.bounds[0]),
            Int32(self.bounds[1]),
            Int32(1),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            starts,
            Int32(self.tail[0]),
            Int32(self.tail[1]),
            Int32(self.tail[2]),
            Int32(self.tail[3]),
            Int32(self.tail[4]),
        ).launch(
            grid=(1, ROWS, 1),
            block=(self.blk, 1, 1),
            stream=stream,
            min_blocks_per_mp=self.minb,
            use_pdl=self.pdl,
        )

    @cute.jit
    def _store_staged(self, logits, out, out_row, row, n_row, tidx, k):
        candidates, pages, dst, ctrl = out
        call = _load_count(ctrl) + Uint64(1)
        pair = []
        for half in cutlass.range_constexpr(2):
            col = 2 * tidx + half
            offset = out_row[col]
            slot = Int32(-1)
            score = cutlass.Float32(-float("inf"))
            if offset >= 0 and offset < n_row:
                value = cutlass.Float32(logits[row, offset])
                if value > cutlass.Float32(-float("inf")):
                    slot = pages[row, offset // PAGE] * PAGE + offset % PAGE
                    score = value
            candidates[row, col] = slot
            pair.append(score)
        # Short rows must send padding too: peers wait for every word.
        _send_pair(_row_address(dst, call, row, tidx), pair[0], pair[1])


@cute.jit
def _key(word, half):
    bits = (word >> Uint32(half * 16)) << Uint32(16)
    key = order_key(bits) >> Uint32(16)
    if (bits & Uint32(0x7FFFFFFF)) > Uint32(0x7F800000) or bits == Uint32(0xFF800000):
        key = Uint32(0)
    return key


class ReceiveOwned:
    @cute.jit
    def __call__(
        self,
        base: Int64,
        ctrl: Int64,
        timeout: Int64,
        rank: Int32,
        candidates,
        out,
        counts,
        stream,
    ):
        self.kernel(base, ctrl, timeout, rank, candidates, out, counts).launch(
            grid=(ROWS, 1, 1), block=(SELECT_THREADS, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, base, ctrl, timeout, rank, candidates, out, counts):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp, lane = cute.arch.make_warp_uniform(tid // 32), tid % 32
        smem = cutlass.memory.SmemAllocator()
        hist = smem.allocate_tensor(Uint32, cute.make_layout(512), 16)
        scan = smem.allocate_tensor(Uint32, cute.make_layout(SELECT_WARPS), 16)
        info = smem.allocate_tensor(Int32, cute.make_layout(4), 16)
        if tid < 512:
            hist[tid] = Uint32(0)
        if tid == 0:
            info[2], info[3] = Int32(0), Int32(0)
        cute.arch.sync_threads()
        # PDL orders local slots and control state, not remote payloads.
        cute.arch.griddepcontrol_wait()
        call = _load_count(ctrl) + Uint64(1)
        addr = _row_address(base, call, row, tid)
        deadline = _globaltimer() + timeout
        keys = []
        own_word = Uint32(0)
        for sender in cutlass.range_constexpr(RANKS):
            word = _receive_pair(addr + Int64(sender) * RANK_BYTES, deadline)
            if rank == Int32(sender):
                own_word = word
            for half in cutlass.range_constexpr(2):
                key = _key(word, half)
                keys.append(key)
                if key != Uint32(0):
                    shared_add(hist.iterator + (key >> Uint32(7)), 1)
        cute.arch.sync_threads()
        # No valid BF16 key is below 128. If fewer than TOPK are live,
        # neither digit reaches the quota and threshold zero keeps them all.
        need = Uint32(TOPK)
        topdown(hist, 512, need, info, scan, tid, warp, lane)
        high = Uint32(info[2])
        need -= Uint32(info[3])
        cute.arch.sync_threads()
        if tid < 128:
            hist[tid] = Uint32(0)
        if tid == 0:
            info[2], info[3] = Int32(0), Int32(0)
        cute.arch.sync_threads()
        for i in cutlass.range_constexpr(2 * RANKS):
            if keys[i] != Uint32(0) and keys[i] >> Uint32(7) == high:
                shared_add(hist.iterator + (keys[i] & Uint32(127)), 1)
        cute.arch.sync_threads()
        topdown(hist, 128, need, info, scan, tid, warp, lane)
        threshold = (high << Uint32(7)) | Uint32(info[2])
        take = need - Uint32(info[3])

        # High half counts ties on earlier ranks, low half local ties.
        ties = Uint32(0)
        for i in cutlass.range_constexpr(2 * RANKS):
            if keys[i] == threshold and threshold != Uint32(0):
                if Int32(i // 2) < rank:
                    ties += Uint32(1 << 16)
                if Int32(i // 2) == rank:
                    ties += Uint32(1)
        before, total = block_exclusive(ties, scan, warp, lane)
        tie = (before & Uint32(0xFFFF)) + (total >> Uint32(16))
        slots = []
        kept = Uint32(0)
        for half in cutlass.range_constexpr(2):
            key = _key(own_word, half)
            candidate = candidates[row, 2 * tid + half]
            slot = Int32(-1)
            if candidate >= 0 and (
                key > threshold
                or (key == threshold and key != Uint32(0) and tie < take)
            ):
                slot = candidate
                kept += Uint32(1)
            if key == threshold and key != Uint32(0):
                tie += Uint32(1)
            slots.append(slot)
        at, count = block_exclusive(kept, scan, warp, lane)
        for half in cutlass.range_constexpr(2):
            if slots[half] >= 0:
                out[row, Int32(at)] = slots[half]
                at += Uint32(1)
            col = tid + half * SELECT_THREADS
            if col >= Int32(count):
                out[row, col] = Int32(-1)
        cute.arch.sync_threads()
        if tid == 0:
            counts[row] = Int32(count)
            _finish(ctrl, Uint32(ROWS), call)


def compile_kernels(device):
    """Compile both launches once at group setup, never during capture."""
    sms, sm = host._unpack_device_profile(host._device_profile_key(device.index))
    wave = host._prefill_wave_sms(sms, sm)
    bucket = 32768
    tier = host._prefill_tier(ROWS, bucket, TOPK, wave)
    plan = host._route_streaming_16bit(
        host._prefill_tier_rows(wave)[tier],
        bucket,
        bucket,
        TOPK,
        True,
        torch.bfloat16,
        sms,
        sm,
        wave_budget=wave,
    )
    if (
        plan["kernel"] != "main"
        or plan["rt"]["R"] != 1
        or plan["tpl"][0] != SELECT_THREADS
    ):
        raise RuntimeError(
            "Multicast requires one CTA per row and two scores per thread"
        )
    _, _, bounds, tail = host._prefill_launcher(
        tier, TOPK, bucket, torch.bfloat16, False, False, sms, sm, pdl=True
    )
    producer = MulticastGVR(plan["tpl"], bounds, tail)

    def tensor(dtype, *shape):
        return cute.runtime.make_fake_compact_tensor(
            dtype,
            shape,
            stride_order=tuple(reversed(range(len(shape)))),
            assumed_align=4 if dtype == Int32 else 16,
        )

    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    send = cute.compile(
        producer,
        tensor(cutlass.BFloat16, ROWS, cute.sym_int()),
        tensor(Int32, ROWS),
        tensor(Int32, ROWS, TOPK),
        tensor(Int32, ROWS, cute.sym_int()),
        Int64(0),
        Int64(0),
        tensor(Int32, cute.sym_int()),
        tensor(Int32, ROWS),
        stream,
        options="--enable-tvm-ffi",
    )
    receive = cute.compile(
        ReceiveOwned(),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(0),
        tensor(Int32, ROWS, TOPK),
        tensor(Int32, ROWS, TOPK),
        tensor(Int32, ROWS),
        stream,
        options="--enable-tvm-ffi",
    )
    return send, receive


@contextmanager
def _multicast_mqa_plan(plan):
    from tokenspeed_kernel.ops.attention.dsa.deep_gemm import deep_gemm

    # On the 152-SM configuration, leave room for the concurrent query gather.
    # DeepGEMM reads the process-wide budget both when planning and at launch.
    previous = deep_gemm.get_num_sms()
    budget = 144 if previous == 152 else previous
    try:
        if budget != previous:
            deep_gemm.set_num_sms(budget)
        lengths, schedule = plan.multicast_schedule
        if schedule.shape != (budget + 1, 2):
            raise RuntimeError("Multicast MQA grid changed within a decode tile")
        yield lengths, schedule
    finally:
        if budget != previous:
            deep_gemm.set_num_sms(previous)


class MulticastSelection:
    """A score mailbox separate from the query stream's LL slots and clock."""

    def __init__(self, group, exchange):
        self.exchange = exchange
        self.send, self.receive = compile_kernels(exchange.device)
        # Two parities of [sender, row, pair], then the call count and CTA
        # ticket. A fast rank cannot send n+2 before all ranks sent n+1,
        # which is after each of them cleared n. No per-step host reset.
        self.buffer, self.handle, _ = exchange._workspace(
            group, RANK_BYTES, 0xFF, exchange.device, tail_bytes=16
        )
        self.ctrl = self.buffer[-16:].view(torch.int64).zero_()
        self.dst = int(self.handle.multicast_ptr) + exchange.rank * RANK_BYTES
        torch.cuda.synchronize(exchange.device)
        torch.distributed.barrier(group=group)

    def supports(
        self, q, scales, plan, query, *, page_size, topk, logits_dtype, index_k_format
    ):
        """Only the measured verify geometry; decide before either stream sends."""
        pages = plan.pages
        return (
            plan.kernel_plan.spec.name
            in (
                "deep_gemm_dsa_index_candidates_mxfp4",
                "trtllm_cutedsl_dsa_decode_index_candidates_mxfp4",
            )
            and resolve_kernel_override("attention", plan.kernel_plan.mode, None)
            is None
            and page_size == PAGE
            and pages.query_group_size == 6
            and pages.pages.shape[0] == ROWS
            and pages.pages.shape[1] * PAGE >= 32768
            and topk == TOPK
            and index_k_format == "mxfp4"
            and logits_dtype == torch.bfloat16
            and q.shape == (ROWS, 32, 64)
            and q.dtype == torch.uint8
            and scales is not None
            and scales.dtype == torch.int32
            and scales.shape == q.shape[:2]
            and query.shape == (ROWS, 24 * 576)
            and self.exchange.serves(query.nbytes, floats=True)
            and pdl_enabled()
        )

    def score_and_select(
        self,
        q,
        scales,
        weights,
        index_k_cache,
        softmax_scale,
        plan,
        out,
        counts,
    ):
        from tokenspeed_kernel.ops.attention.dsa.deep_gemm import (
            _dcp_gvr_rows,
            _dcp_index_logits,
            _mxfp4_candidate_inputs,
        )

        pages = plan.pages
        inputs = _mxfp4_candidate_inputs(
            q, scales, weights, index_k_cache, softmax_scale, torch.bfloat16, PAGE
        )
        with _multicast_mqa_plan(plan) as (scoring_lengths, schedule):
            scores = _dcp_index_logits(
                *inputs,
                scoring_lengths,
                pages.pages,
                schedule,
                PAGE,
                pages.query_group_size,
            )
        logits = _dcp_gvr_rows(scores)
        if logits is None:
            raise RuntimeError("DeepGEMM must return vector-aligned BF16 rows")
        # Compaction already resolved the physical pages used for scoring.
        # Carry local slots through selection instead of translating logical
        # positions through the request's page table a second time.
        self.select(
            logits,
            pages.lengths,
            pages.pages,
            _zero_row_starts(ROWS, q.device),
            out,
            counts,
        )

    def gather_query(self, query):
        """Run on the query producer's stream, before the attention join."""
        heads = query.new_empty((ROWS, RANKS, query.shape[1]))
        if query.data_ptr() % 16:
            query = query.clone()
        # The M=96 query gather overlaps MQA scoring. Leave room for the
        # scorer without changing the exchange grid for other collectives.
        self.exchange.launch(
            query[:0],
            heads[:0],
            gather=True,
            floats=True,
            query=(query, heads),
            max_ctas=64,
        )
        return heads.transpose(0, 1)

    def select(self, logits, lengths, pages, starts, out, counts):
        candidates = torch.empty_like(out)
        self.send(
            logits,
            lengths.reshape(-1),
            candidates,
            pages,
            self.dst,
            self.ctrl.data_ptr(),
            host.kernel_view(gvr_workspace(logits.device)),
            starts,
        )
        self.receive(
            self.buffer.data_ptr(),
            self.ctrl.data_ptr(),
            self.exchange.timeout_ns,
            self.exchange.rank,
            candidates,
            out,
            counts,
        )
        return candidates
