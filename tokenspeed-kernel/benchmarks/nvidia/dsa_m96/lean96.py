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

"""DCP4 BF16 OwnedSelect variants. Leave the full precision dispatcher intact."""

from radix96 import OWN, specialize

VARIANTS = {110: (10, 1024), 109: (9, 1024), 210: (10, 512), 209: (9, 512)}


def once(src, old, new):
    assert src.count(old) == 1, old
    return src.replace(old, new)


def lean(src, variant):
    bits, threads = VARIANTS[variant]
    body = specialize(src, bits)
    body = once(body, f"class OwnedSelectBF{bits}:", f"class OwnedSelectLean{variant}:")
    # topdown leaves info[2:4] at the preset zeros if no bin reaches W.
    # A valid BF16 order key is >=128, hence never in high bin 0 for
    # either split. The second digit then also has zero hits. Threshold
    # zero naturally keeps every live slot and no invalid slot.
    body = once(body, "cutlass.min(Uint32(info[4]), Uint32(W))", "Uint32(W)")
    body = once(body, "        live = Uint32(0)\n", "")
    body = once(
        body,
        "            if key != Uint32(0):\n                live += Uint32(1)\n",
        "",
    )
    a = body.index("        live = warp_sum(live)")
    b = body.index("        kept = Uint32(0)", a)
    body = body[:a] + """        threshold, take, tie_rank = self.threshold(
            hist, info, scan, keys, own_keys, rank, tid, warp, lane
        )
""" + body[b:]
    # The first pass is the first user of shared memory. The second
    # needs the barrier before overwriting the previous pass's info.
    body = once(
        body,
        "        cute.arch.sync_threads()\n        for b in",
        "        if cutlass.const_expr(match_shift < 32):\n            cute.arch.sync_threads()\n        for b in",
    )
    body = once(body, "cute.make_layout(BINS)", f"cute.make_layout({1<<bits})")
    if threads != 1024:
        body = body.replace("THREADS", str(threads)).replace(
            "SELECT_WARPS", str(threads // 32)
        )
        assert (
            body.count(", scan, warp, lane)") == 2
            and body.count(", scan, tid, warp, lane)") == 2
        )
        body = body.replace(
            ", scan, warp, lane)", f", scan, warp, lane, {threads//32})"
        )
        body = body.replace(
            ", scan, tid, warp, lane)", f", scan, tid, warp, lane, {threads})"
        )
    assert "info[4]" not in body and "live =" not in body
    return body
