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

"""M96 probe: GVR produces BF16 pairs directly into a separate Lamport mailbox."""

import hashlib
import sys
from pathlib import Path

import gvr_patch as gvr
from lean96 import once

SEND = '''
from tokenspeed_kernel.ops.communication._cute_dsl.ll_exchange import _load_count
from cutlass import Uint64


@dsl_user_op
def _send_pair96(dst,lo,hi,*,loc=None,ip=None):
    # Inputs are exact FP32 expansions of BF16, including padding (-inf).
    code="""{ .reg .b32 word,a,b; .reg .pred p;
    mov.b32 a,$1; mov.b32 b,$2;
    prmt.b32 word,a,b,0x7632;
    setp.eq.u32 p,word,0xffffffff; @p mov.b32 word,0x7fffffff;
    st.relaxed.sys.global.b32 [$0],word; }"""
    llvm.inline_asm(None,[v.ir_value(loc=loc,ip=ip) for v in (dst,lo,hi)],
        code,"l,f,f",has_side_effects=True,is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,loc=loc,ip=ip)
'''

EPILOGUE = """
        if cutlass.const_expr(self.staged_k > 0):
            cute.arch.barrier()
            parity = Int64((_load_count(ctrl96) + Uint64(1)) & Uint64(1))
            addr = mc96 + parity * 1572864 + Int64(row)*4096 + Int64(tidx)*4
            pair = []
            for item in cutlass.range_constexpr(2):
                dst4 = tidx * Int32(2) + Int32(item)
                off4 = out_row[dst4]
                pair.append(self._push_candidate(logits, virtual, out, row, n_row, dst4, off4))
            _send_pair96(addr,pair[0],pair[1])

"""


def kernel(base):
    # Clone the pinned staged kernel, not its reference dispatch or cache.
    src = base[base.index("class GvrDcpKernel(") :]
    src = src.replace("GvrDcpKernel", "GvrPush96")
    src = once(src, "def _compile_dcp96(", "def _compile_push96(")
    helper = gvr.STORE[gvr.STORE.index("    @cute.jit") :]
    helper = helper.replace(
        "_write_candidate(self, logits, virtual, values, out",
        "_push_candidate(self, logits, virtual, out",
    )
    helper = once(helper, "values[row, dst] = cutlass.BFloat16(score)", "return score")
    src = once(
        src,
        "class GvrPush96(GvrMainKernel):",
        "class GvrPush96(GvrMainKernel):\n" + helper,
    )
    src = once(src, gvr.EPILOGUE, EPILOGUE)
    mark = "        values: cute.Tensor,\n"
    assert src.count(mark) == 2
    src = src.replace(mark, mark + "        mc96: Int64,\n        ctrl96: Int64,\n")
    src = once(
        src,
        "            values,\n            ws,",
        "            values,\n            mc96,\n            ctrl96,\n            ws,",
    )
    src = once(
        src,
        "        tensor(Int32, (cute.sym_int(),)), *([Int32(0)] * 11),",
        "        Int64(0), Int64(0), tensor(Int32, (cute.sym_int(),)), *([Int32(0)] * 11),",
    )
    src = once(src, 'staged_k=2048 if mode == "stage" else 0', "staged_k=2048")
    src = once(src, 'kern.direct = mode != "stage"', "kern.direct = False")
    return SEND + src


def dispatch(src):
    src = once(
        src,
        'fn = host._device()._compile_dcp96(tuple(plan["tpl"]), pdl, mode)',
        """build = host._device()._compile_push96 if mode=="push" else host._device()._compile_dcp96
        fn = build(tuple(plan["tpl"]), pdl, mode)""",
    )
    return once(
        src,
        "    fn(logits, lengths.reshape(-1), logical, virtual, scores_out, ws,",
        """    global _push_inputs
    extra = ()
    if mode=="push":
        state=_push_state
        assert state.ranks==4 and state.float_multicast_ptr and state.float_cap_units*16==393216
        extra=(state.float_multicast_ptr + state.rank*393216, state.float_ctrl.data_ptr())
        # Preserve the inputs for independent, post-timing reconstruction.
        _push_inputs=(logits,virtual,lengths)
    fn(logits, lengths.reshape(-1), logical, virtual, scores_out, *extra, ws,""",
    )


def apply(root, check=False):
    k, d = root / gvr.KERNEL, root / gvr.DISPATCH
    if check:
        assert all(
            hashlib.sha256((root / n).read_bytes()).hexdigest() == gvr.HASHES[n]
            for n in (gvr.KERNEL, gvr.DISPATCH)
        )
        base = gvr.specialization(k.read_text())
        launcher = gvr.DISPATCH_HELPER
    else:
        assert root.resolve().parent == Path("/tmp") and root.name.startswith(
            "ts-main."
        )
        assert all(p.resolve().is_relative_to(root.resolve()) for p in (k, d))
        base = k.read_text()
        launcher = d.read_text()
    for path, text in ((k, base + kernel(base)), (d, dispatch(launcher))):
        compile(text, str(path), "exec")
        if not check:
            path.write_text(text)
