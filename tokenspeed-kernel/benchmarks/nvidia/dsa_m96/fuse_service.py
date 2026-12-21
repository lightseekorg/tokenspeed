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

"""Capture-only transport specialization on top of the staged GVR baseline."""

import hashlib
from pathlib import Path

import fuse96
import gvr_patch as gvr
from lean96 import OWN, once
from q_patch import INDEXER

WIRE = """
                if self.ranks==4 and multicast and self.float_cap_bytes>=1720320:
                    from types import SimpleNamespace
                    w,h,_=self._workspace(group,393216,0xff,device)
                    self.push96=SimpleNamespace(
                        float_handle=h, float_workspace=w, float_multicast_ptr=int(h.multicast_ptr or 0),
                        float_ctrl=torch.zeros(2,dtype=torch.int64,device=device),
                        timeout_ns=self.timeout_ns, rank=self.rank, ranks=4, float_cap_units=24576)
                    assert self.push96.float_multicast_ptr
"""

SELECT = """        if hasattr(gather,"fused96"):
            from tokenspeed_kernel.ops.attention.dsa._cute_dsl.owned_selection import fused96
            wire,heads=gather.fused96
            assert wire.rank==metadata.placement.rank and page_size==64
            fused96(wire,local,positions,metadata.local_page_table,metadata.query_requests,
                    out,lens_out,@MODE@,@PDL@)
            global _fused96_logged
            if not _fused96_logged:
                print(f"FUSED96_CAPTURE {torch.distributed.get_rank()} @KEY@",flush=True)
                _fused96_logged=True
            return out,lens_out,heads.transpose(0,1)
"""


def apply(root, choice):
    key = choice["fusion"]
    assert key in ("A", "B", "Aoff", "Boff", "C", "D")
    direct = key in ("C", "D")
    mode = "C" if direct else key[0]
    pdl = key in ("A", "B", "D")
    assert root.resolve().parent == Path("/tmp") and root.name.startswith("ts-main.")

    def save(name, text):
        assert (root / name).resolve().is_relative_to(root.resolve())
        compile(text, name, "exec")
        (root / name).write_text(text)

    assert hashlib.sha256((root / fuse96.LL).read_bytes()).hexdigest() == fuse96.LL_HASH
    raw = (root / OWN).read_text()
    assert "_radix96 = 10\n" in raw and "class FusedScore96" not in raw
    save(OWN, raw + fuse96.generate(raw))
    warm = (root / gvr.WARMUP).read_text()
    mark = '            _plan_dcp96(torch.cuda.current_device(), pdl, "stage")'
    setup = f"""
            from tokenspeed_kernel.ops.attention.dsa._cute_dsl.owned_selection import _compile_fused96
            _compile_fused96({mode!r},{pdl},torch.cuda.current_device())
"""
    if direct:
        import push96

        push96.apply(root)
        setup += '            _plan_dcp96(torch.cuda.current_device(), pdl, "push")\n'
        ctrl = "                self.float_ctrl = torch.zeros(2, dtype=torch.int64, device=device)"
        save(fuse96.LL, once((root / fuse96.LL).read_text(), ctrl, ctrl + WIRE))
    save(gvr.WARMUP, once(warm, mark, mark + setup))
    src = (root / INDEXER).read_text()
    mark = "    if not _q96_reported:"
    src = once(
        src,
        mark,
        "    assert state.float_multicast_ptr\n    gather.fused96="
        + ("state.push96" if direct else "state")
        + ",heads\n"
        + mark,
    )
    a = src.index("def select_owned_dsa_topk(")
    b = src.index("    positions, _ = _score_owned_rows(", a)
    c = src.index("    # The rider's producer", b)
    if direct:
        # Restrict push to the exact call that has a receiver. Never change
        # the route for eager, prefill, other groups or other graph sizes.
        score = src[b:c]
        src = (
            src[:b]
            + """    if len(group)>1 and hasattr(gather,"fused96"):
        from tokenspeed_kernel.ops.attention.dsa import deep_gemm as producer
        assert producer._dcp96_mode=="stage" and not initial_tokens and not local_tokens
        producer._push_inputs=None
        producer._push_state=gather.fused96[0]
        producer._dcp96_mode="push"
        try:
"""
            + "".join("        " + line for line in score.splitlines(True))
            + """            assert producer._push_inputs is not None
        finally:
            producer._dcp96_mode="stage"
            producer._push_inputs=producer._push_state=None
    else:
"""
            + "".join("    " + line for line in score.splitlines(True))
            + src[c:]
        )
    mark = "        scores, gathered_rider = gather()"
    hook = (
        SELECT.replace("@MODE@", repr(mode))
        .replace("@PDL@", str(pdl))
        .replace("@KEY@", key)
    )
    i = src.index(mark, b)
    assert "rider_ready()" in src[b:i]
    save(INDEXER, src[:i] + hook + src[i:] + "\n_fused96_logged=False\n")
