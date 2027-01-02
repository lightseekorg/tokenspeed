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

"""GVR multicast and fused receive/owned selection for DCP decode."""

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from tokenspeed_kernel.ops.attention.dsa._triton.index_candidates import (
    gather_index_candidates,
)
from tokenspeed_kernel.ops.attention.dsa.gvr_topk import _gvr_host as host
from tokenspeed_kernel.ops.attention.dsa.gvr_topk import _zero_row_starts, gvr_workspace
from tokenspeed_kernel.ops.attention.dsa.trtllm_cutedsl import _TRTLLM_DECODE_GEOMETRY
from tokenspeed_kernel.ops.communication._cute_dsl.ll_exchange import (
    UNIT,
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

PAGE = 64
_TRT_SCORER = "trtllm_cutedsl_dsa_decode_index_candidates_mxfp4"
_GVR_BUCKET = 32768
TOPK = 2 * SELECT_THREADS
ROW_BYTES = TOPK * 2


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
        multimem.st.relaxed.sys.global.b32 [$0],word; }""",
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
def _row_address(base, call, row, tid, parity_bytes: cutlass.Constexpr):
    parity = Int64(call & Uint64(1))
    return base + parity * parity_bytes + Int64(row) * ROW_BYTES + Int64(tid) * 4


class MulticastGVR(GvrMainKernel):
    def __init__(self, tpl, bounds, tail, parity_bytes):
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
        self.parity_bytes = parity_bytes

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
            grid=(1, logits.shape[0], 1),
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
        addr = _row_address(dst, call, row, tidx, self.parity_bytes)
        _send_pair(addr, pair[0], pair[1])


@cute.jit
def _key(word, half):
    bits = (word >> Uint32(half * 16)) << Uint32(16)
    key = order_key(bits) >> Uint32(16)
    if (bits & Uint32(0x7FFFFFFF)) > Uint32(0x7F800000) or bits == Uint32(0xFF800000):
        key = Uint32(0)
    return key


class ReceiveOwned:
    def __init__(self, ranks, rank_bytes):
        self.ranks = ranks
        self.rank_bytes = rank_bytes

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
            grid=(candidates.shape[0], 1, 1),
            block=(SELECT_THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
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
        addr = _row_address(base, call, row, tid, self.ranks * self.rank_bytes)
        deadline = _globaltimer() + timeout
        keys = []
        own_word = Uint32(0)
        for sender in cutlass.range_constexpr(self.ranks):
            word = _receive_pair(addr + Int64(sender) * self.rank_bytes, deadline)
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
        for i in cutlass.range_constexpr(2 * self.ranks):
            if keys[i] != Uint32(0) and keys[i] >> Uint32(7) == high:
                shared_add(hist.iterator + (keys[i] & Uint32(127)), 1)
        cute.arch.sync_threads()
        topdown(hist, 128, need, info, scan, tid, warp, lane)
        threshold = (high << Uint32(7)) | Uint32(info[2])
        take = need - Uint32(info[3])

        # High half counts ties on earlier ranks, low half local ties.
        ties = Uint32(0)
        for i in cutlass.range_constexpr(2 * self.ranks):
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
            _finish(ctrl, Uint32(candidates.shape[0]), call)


def multicast_plan(device):
    """Only GVR's first tier assigns one pair to every thread of a row."""
    sms, sm = host._unpack_device_profile(host._device_profile_key(device.index))
    wave = host._prefill_wave_sms(sms, sm)
    plan = host._route_streaming_16bit(
        host._prefill_tier_rows(wave)[0],
        _GVR_BUCKET,
        _GVR_BUCKET,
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
        or plan["tpl"][5]
    ):
        return None
    return wave, plan["tpl"], sms, sm


def compile_kernels(plan, ranks, rank_bytes):
    """Specialize on group size and mailbox stride, not the live row count."""
    _, tpl, sms, sm = plan
    _, _, bounds, tail = host._prefill_launcher(
        0, TOPK, _GVR_BUCKET, torch.bfloat16, False, False, sms, sm, pdl=True
    )
    producer = MulticastGVR(tpl, bounds, tail, ranks * rank_bytes)

    def tensor(dtype, *shape):
        return cute.runtime.make_fake_compact_tensor(
            dtype,
            shape,
            stride_order=tuple(reversed(range(len(shape)))),
            assumed_align=4 if dtype == Int32 else 16,
        )

    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    rows = cute.sym_int()
    send = cute.compile(
        producer,
        tensor(cutlass.BFloat16, rows, cute.sym_int()),
        tensor(Int32, rows),
        tensor(Int32, rows, TOPK),
        tensor(Int32, rows, cute.sym_int()),
        Int64(0),
        Int64(0),
        tensor(Int32, cute.sym_int()),
        tensor(Int32, rows),
        stream,
        options="--enable-tvm-ffi",
    )
    receive = cute.compile(
        ReceiveOwned(ranks, rank_bytes),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(0),
        tensor(Int32, rows, TOPK),
        tensor(Int32, rows, TOPK),
        tensor(Int32, rows),
        stream,
        options="--enable-tvm-ffi",
    )
    return send, receive


@functools.cache
def _warmup_decode_gather(device):
    # Prefill has no global lengths and packs scores with positions. Warm
    # the separate decode output on one empty row; no tensors are retained.
    offsets = torch.full((1, TOPK), -1, dtype=torch.int32, device=device)
    lengths = offsets.new_zeros(1)
    logits = torch.empty((1, PAGE), dtype=torch.bfloat16, device=device)
    gather_index_candidates(
        offsets,
        logits,
        offsets.new_zeros((1, 1)),
        PAGE,
        lengths=lengths,
        global_lengths=lengths,
        scores_out=logits.new_empty(offsets.shape),
    )


class MulticastSelection:
    """A score mailbox separate from the query stream's LL slots and clock."""

    def __init__(self, group, exchange, plan, max_rows):
        self.exchange = exchange
        self.max_rows = max_rows
        rank_bytes = max_rows * ROW_BYTES
        self.send, self.receive = compile_kernels(plan, exchange.ranks, rank_bytes)
        # Two parities of [sender, row, pair], then the call count and CTA
        # ticket. A fast rank cannot send n+2 before all ranks sent n+1,
        # which is after each of them cleared n. No per-step host reset.
        self.buffer, self.handle, _ = exchange._workspace(
            group, rank_bytes, 0xFF, exchange.device, tail_bytes=16
        )
        self.ctrl = self.buffer[-16:].view(torch.int64).zero_()
        self.dst = int(self.handle.multicast_ptr or 0) + exchange.rank * rank_bytes
        torch.cuda.synchronize(exchange.device)

    @staticmethod
    def _uses_default_kernels(plan):
        return (
            plan.kernel_plan.spec.name == _TRT_SCORER
            and resolve_kernel_override("attention", plan.kernel_plan.mode, None)
            is None
            and resolve_kernel_override(
                "attention", "dsa_select_owned_candidates", None
            )
            is None
        )

    def warmup(self, plan):
        """Compile both routes even when the dummy batch only reaches one."""
        if not self._uses_default_kernels(plan) or not pdl_enabled():
            return
        traits = dict(plan.kernel_plan.static_traits)
        if traits["topk"] != TOPK or traits["logits_dtype"] != torch.bfloat16:
            return
        from tokenspeed_kernel.ops.attention.dsa._cute_dsl.owned_selection import (
            compile_owned_select,
        )
        from tokenspeed_kernel.ops.attention.dsa.trtllm_cutedsl import (
            _paged_mqa,
            _trtllm_arch_tag,
        )

        # Mixed batches have no query rider and need the ordinary path.
        _warmup_decode_gather(self.exchange.device)
        compile_owned_select(self.exchange.ranks, TOPK, PAGE, torch.bfloat16, True)
        arch = _trtllm_arch_tag()
        # A large warmup batch can exceed the mailbox or span multiple tiles.
        # The scorer specializes on grid size and query group, not batch size.
        for sms in (plan.schedule.shape[0] - 1, plan.trt_overlap_sms):
            _paged_mqa.compile_paged_mqa_schedule(_paged_mqa.SPLIT_KV, sms, True, arch)
            _paged_mqa.compile_fp4_paged_mqa_logits(
                PAGE,
                traits["index_heads"],
                traits["head_dim"],
                plan.pages.query_group_size,
                1,
                sms,
                torch.bfloat16,
                True,
                arch,
            )

    def supports(
        self, q, scales, plan, query, *, page_size, topk, logits_dtype, index_k_format
    ):
        """Check shared host metadata before either stream sends."""
        pages = plan.pages
        rows = q.shape[0]
        return (
            self._uses_default_kernels(plan)
            and page_size == PAGE
            and pages.query_group_size in _TRTLLM_DECODE_GEOMETRY["q_len"]
            and rows % pages.query_group_size == 0
            and 0 < rows <= self.max_rows
            and pages.pages.shape[0] == rows
            and host._prefill_bucket(pages.pages.shape[1] * PAGE, TOPK) == _GVR_BUCKET
            and topk == TOPK
            and index_k_format == "mxfp4"
            and logits_dtype == torch.bfloat16
            and q.shape == (rows, 32, 64)
            and q.dtype == torch.uint8
            and scales is not None
            and scales.dtype == torch.int32
            and scales.shape == q.shape[:2]
            and query.ndim == 2
            and query.shape[0] == rows
            and query.dtype == torch.uint8
            and query.is_contiguous()
            and query.shape[1] % UNIT == 0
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
        *,
        query_overlap: bool,
    ):
        from tokenspeed_kernel.ops.attention.dsa.trtllm_cutedsl import (
            _trtllm_candidate_logits,
        )

        pages = plan.pages
        logits = _trtllm_candidate_logits(
            q,
            weights,
            index_k_cache,
            pages,
            query_group_size=pages.query_group_size,
            page_size=PAGE,
            softmax_scale=softmax_scale,
            logits_dtype=torch.bfloat16,
            q_scales=scales,
            schedule=plan.trt_schedule_for_overlap if query_overlap else plan.schedule,
        )
        # Compaction already resolved the physical pages used for scoring.
        # Carry local slots through selection instead of translating logical
        # positions through the request's page table a second time.
        self.select(
            logits,
            pages.lengths,
            pages.pages,
            _zero_row_starts(q.shape[0], q.device),
            out,
            counts,
        )

    def gather_query(self, query):
        """Run on the query producer's stream, before the attention join."""
        heads = query.new_empty((query.shape[0], self.exchange.ranks, query.shape[1]))
        if query.data_ptr() % UNIT:
            query = query.clone()
        # The query gather can overlap MQA scoring. Leave room for the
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
        if not 0 < logits.shape[0] <= self.max_rows:
            raise ValueError("row count exceeds the multicast mailbox capacity")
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
