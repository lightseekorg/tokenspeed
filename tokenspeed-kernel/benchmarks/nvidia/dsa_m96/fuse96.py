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

"""Generate only the M96, DCP4 BF16 selector in the private TokenSpeed overlay."""

from lean96 import lean, once

LL = "tokenspeed_kernel/ops/communication/_cute_dsl/ll_exchange.py"
LL_HASH = "8a92c13cfab3931510f93a4ac29e30f9268a75f3c4e8effa743a3e709bd66501"

OPS = r'''
from cutlass import Int64,Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T,dsl_user_op
from tokenspeed_kernel.ops.communication._cute_dsl.ll_exchange import (
    _globaltimer,_finish,_load_count,_push_float_unit,
)


@dsl_user_op
def _ticket96(ctrl, *, loc=None, ip=None):
    # The 16-byte float control contains count64 + completion32 + unused32.
    # Exactly 96 blocks take one ticket each, so the inc wraps on every call.
    v=llvm.inline_asm(T.i32(),[ctrl.ir_value(loc=loc,ip=ip)],
        "atom.relaxed.gpu.global.inc.u32 $0, [$1+12], 95;", "=r,l",
        has_side_effects=True,is_align_stack=False,asm_dialect=llvm.AsmDialect.AD_ATT,loc=loc,ip=ip)
    return Int32(v)


@dsl_user_op
def _read96(addr,deadline,*,loc=None,ip=None):
    # One aligned word = two BF16 scores. The original float sender maps
    # 0xffffffff to 0x7fffffff (both halves still invalid scores).
    code="""{ .reg .b32 x,empty; .reg .pred p; .reg .b64 now;
    mov.b32 empty, 0xffffffff;
    retry96${:uid}:
    ld.relaxed.sys.global.b32 x, [$1];
    setp.ne.u32 p,x,empty; @p bra ready96${:uid};
    mov.u64 now,%globaltimer;
    setp.lt.u64 p,now,$2; @p bra retry96${:uid};
    trap;
    ready96${:uid}:
    st.global.b32 [$1],empty;
    mov.b32 $0,x; }"""
    v=llvm.inline_asm(T.i32(),[x.ir_value(loc=loc,ip=ip) for x in (addr,deadline)],
        code,"=r,l,l",has_side_effects=True,is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,loc=loc,ip=ip)
    return Uint32(v)


@cute.jit
def _key96(bits):
    # Equivalent to _live_key on an expanded BF16, shifted right 16.
    b=bits & Uint32(65535)
    if b==Uint32(32768):
        b=Uint32(0)
    flip=Uint32(32768)
    if b>=Uint32(32768):
        flip=Uint32(65535)
    key=b ^ flip
    if (b & Uint32(32767))>Uint32(32640) or b==Uint32(65408):
        key=Uint32(0)
    return key
'''

LAUNCH = """
    @cute.jit
    def __call__(self, src: Int64, mine: Int64, mc: Int64, ctrl: Int64, cap: Int64,
                 timeout: Int64, positions: cute.Tensor, table: cute.Tensor,
                 requests: cute.Tensor, out: cute.Tensor, lens: cute.Tensor, rank: Int32, stream):
        self.kernel(src,mine,mc,ctrl,cap,timeout,positions,table,requests,out,lens,rank).launch(
            grid=(96,1,1),block=(1024,1,1),stream=stream,use_pdl=self.enable_pdl)

"""

LOAD = """
        # Only resident CTAs receive row IDs. At each rank the set of
        # issued rows is a prefix; the first unfinished row therefore
        # cannot depend on a later, unscheduled block at another rank.
        count=_load_count(ctrl)+Uint64(1)
        parity=Int64(count & Uint64(1))
        if cutlass.const_expr(not self.pushed):
            if tid==0:
                info[4]=_ticket96(ctrl)
            cute.arch.sync_threads()
            row=info[4]
            off=Int64(row)*4096+Int64(tid)*16
            if tid<256:
                _push_float_unit(src+off,mc+(parity*4+Int64(rank))*cap+off)
        if tid<512:
            hist[tid]=Uint32(0)
        if tid==0:
            info[2]=Int32(0)
            info[3]=Int32(0)
        cute.arch.sync_threads()
        deadline=_globaltimer()+timeout
        addr=mine+parity*4*cap+Int64(row)*4096+Int64(tid)*4
        keys=[]
        own_word=Uint32(0)
        for sender in cutlass.range_constexpr(4):
            word=_read96(addr+Int64(sender)*cap,deadline)
            if rank==Int32(sender):
                own_word=word
            for half in cutlass.range_constexpr(2):
                key=_key96(word >> Uint32(half*16))
                keys.append(key)
                if cutlass.const_expr(self.pipeline):
                    if key!=Uint32(0):
                        shared_add(hist.iterator+(key >> Uint32(7)),1)
        if cutlass.const_expr(not self.pipeline):
            for i in cutlass.range_constexpr(8):
                if keys[i]!=Uint32(0):
                    shared_add(hist.iterator+(keys[i] >> Uint32(7)),1)
        cute.arch.sync_threads()
"""

HOST = """

@functools.cache
def _compile_fused96(mode,pdl,device):
    sym=cute.sym_int
    op=FusedScore96(4,2048,64,enable_pdl=pdl)
    op.pipeline=mode in ("B","C")
    op.pushed=mode=="C"
    return cute.compile(op, *[Int64(0) for _ in range(6)],
        _fake(Int32,(sym(),2048),(cute.sym_int64(),1),4),
        _fake(Int32,(sym(),sym()),(cute.sym_int64(),1),4),
        _fake(Int32,(sym(),),(1,),4),
        _fake(Int32,(sym(),2048),(2048,1),4),
        _fake(Int32,(sym(),),(1,),4),Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),options="--enable-tvm-ffi")


def fused96(state,local,positions,table,requests,out,lens,mode,pdl):
    assert mode in ("A","B","C") and state.ranks==4 and state.float_multicast_ptr
    assert local.shape==(96,2048) and local.dtype==torch.bfloat16 and local.is_contiguous()
    assert local.data_ptr()%16==0 and state.float_cap_units*16>=local.nbytes
    assert positions.shape==out.shape==local.shape and requests.shape==lens.shape==(96,)
    assert all(t.device==local.device and t.dtype==torch.int32 and t.stride(-1)==1
               for t in (positions,table,requests,out,lens))
    assert out.is_contiguous() and state.float_ctrl.nbytes==16
    fn=_compile_fused96(mode,pdl,local.get_device())
    fn(local.data_ptr(),state.float_workspace.data_ptr(),state.float_multicast_ptr,
       state.float_ctrl.data_ptr(),state.float_cap_units*16,state.timeout_ns,
       positions,table,requests,out,lens,state.rank)
    return out,lens
"""


def generate(raw):
    body = lean(raw, 109)
    body = once(body, "class OwnedSelectLean109:", "class FusedScore96:")
    a = body.index("    @cute.jit\n    def __call__")
    b = body.index("    @cute.jit\n    def digit", a)
    body = body[:a] + LAUNCH + body[b:]
    body = once(
        body,
        "def kernel(self, scores, positions,",
        "def kernel(self, src,mine,mc,ctrl,cap,timeout,positions,",
    )
    a = body.index("        # Column c =")
    b = body.index("        first = tid * self.own", a)
    body = body[:a] + LOAD + body[b:]
    body = once(
        body,
        "_live_key(scores[rank, row, first + e]) >> Uint32(16)",
        "_key96(own_word >> Uint32(16*e))",
    )
    body = once(
        body,
        "            column = tid + THREADS * i",
        "            column = (i // 2) * W + 2 * tid + i % 2",
    )
    body = once(
        body, "        self.digit(hist, info, keys, 7, 511, 32, Uint32(0), tid)\n", ""
    )
    body = once(
        body,
        "            lens[row] = Int32(count)",
        "            lens[row] = Int32(count)\n        cute.arch.sync_threads()\n        if tid==0:\n            _finish(ctrl,Uint32(96),call_id)",
    )
    body = body.replace("count=_load_count(ctrl)", "call_id=_load_count(ctrl)").replace(
        "parity=Int64(count &", "parity=Int64(call_id &"
    )
    assert "scores[" not in body
    return OPS + body + HOST
