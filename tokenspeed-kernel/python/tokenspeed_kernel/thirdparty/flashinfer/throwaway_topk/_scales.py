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

"""MXFP4 scale layout and short-range thresholds for selective prefill."""

from tokenspeed_kernel._triton import tl, triton


@triton.jit(
    do_not_specialize=["rows"], do_not_specialize_on_alignment=["starts", "ends"]
)
def _prepare_filter_inputs(
    src, dst, thresholds, starts, ends, rows, TOPK: tl.constexpr
):
    base = tl.program_id(0).to(tl.int64) * 256
    offsets = base + tl.arange(0, 256)
    values = tl.reshape(tl.load(src + offsets), (2, 4, 32))
    tl.store(dst + offsets, tl.reshape(tl.permute(values, (0, 2, 1)), (256,)))
    if base < rows:
        lo = tl.load(starts + offsets, mask=offsets < rows, other=0)
        hi = tl.load(ends + offsets, mask=offsets < rows, other=0)
        visible = hi - lo
        # Within one KV block of top-k, a sampled cutoff can discard too many keys.
        keep_all = (visible > TOPK) & (visible <= TOPK + 128)
        tl.store(thresholds + offsets, -float("inf"), mask=(offsets < rows) & keep_all)


def prepare_filter_inputs(dst, src, thresholds, starts, ends, topk):
    """Transpose flat K scale words and relax near-full row cutoffs in place."""
    if any(
        t.ndim != 1 or not t.is_contiguous()
        for t in (src, dst, starts, ends, thresholds)
    ):
        raise ValueError(
            "Expected contiguous vectors for scales, bounds and thresholds"
        )
    if not len(src) or len(src) % 256 or len(dst) != len(src):
        raise ValueError("Scale buffers must have matching 256-key blocks")
    if len(ends) != len(starts) or len(starts) > min(len(src), len(thresholds)):
        raise ValueError("Expected matching bounds and storage for every query row")
    _prepare_filter_inputs[(src.numel() // 256,)](
        src, dst, thresholds, starts, ends, len(starts), topk, num_warps=4
    )
