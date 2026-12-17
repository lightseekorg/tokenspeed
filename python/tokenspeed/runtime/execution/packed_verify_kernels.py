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

"""Two-pointer CSR row copy for Ascend; layout values remain device inputs."""

from tokenspeed_kernel._triton import tl, triton


@triton.jit
def _map_pair(
    X,
    R,
    Y,
    S,
    ROWS,
    LIVE,
    H: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    MASK_LIVE: tl.constexpr,
):
    row = tl.program_id(0)
    source = tl.load(ROWS + row).to(tl.int64)
    cols = tl.arange(0, H)
    x = tl.load(X + source * H + cols)
    if MASK_LIVE:
        live = tl.load(LIVE + row) != 0
        x = tl.where(live, x, 0)
    tl.store(Y + row * H + cols, x)
    if HAS_RESIDUAL:
        r = tl.load(R + source * H + cols)
        if MASK_LIVE:
            r = tl.where(live, r, 0)
        tl.store(S + row * H + cols, r)


def map_pair(hidden, residual, output, output_residual, rows, live=None):
    _map_pair[(output.shape[0],)](
        hidden,
        residual if residual is not None else hidden,
        output,
        output_residual if output_residual is not None else output,
        rows,
        live if live is not None else rows,
        H=hidden.shape[1],
        HAS_RESIDUAL=residual is not None,
        MASK_LIVE=live is not None,
    )
