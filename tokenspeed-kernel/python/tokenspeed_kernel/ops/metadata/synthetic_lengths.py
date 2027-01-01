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

"""Draw a step's synthetic acceptance lengths in one launch.

Each row's length is ``floor + (u < frac)`` for a uniform ``u`` keyed by the
seed, the step counter and the row. The launch advances the device step
counter, so every rank that draws with the same seed gets the same lengths,
and the draw needs no host state.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton

__all__ = ["draw_synthetic_lengths"]


@triton.jit(do_not_specialize=["n", "seed", "frac", "floor"])
def _synthetic_lengths_kernel(
    lengths_ptr, step_ptr, n, seed, frac, floor, BLOCK: tl.constexpr
):
    step = tl.load(step_ptr)
    rows = tl.arange(0, BLOCK)
    blocks = tl.cdiv(n, BLOCK)
    for b in range(blocks):
        at = b * BLOCK + rows
        coins = tl.rand(seed, (step * blocks + b) * BLOCK + rows)
        lengths = (coins < frac).to(tl.int32) + floor
        tl.store(lengths_ptr + at, lengths, mask=at < n)
    tl.store(step_ptr, step + 1)


def draw_synthetic_lengths(
    lengths: torch.Tensor, step: torch.Tensor, seed: int, frac: float, floor: int
) -> None:
    """Write ``floor + (u < frac)`` into every row of ``lengths`` (int32
    ``[n]``, a CUDA tensor) for uniforms keyed by ``seed`` and the int32
    ``step`` counter (``[1]``), and advance ``step``. Graph-safe."""
    if lengths.ndim != 1 or lengths.dtype != torch.int32 or not lengths.is_contiguous():
        raise ValueError("synthetic lengths must be a contiguous int32 [n]")
    if step.shape != (1,) or step.dtype != torch.int32:
        raise ValueError("the synthetic step counter must be an int32 [1]")
    if not lengths.is_cuda or not step.is_cuda:
        raise ValueError("the synthetic draw runs on CUDA (and ROCm) devices")
    _synthetic_lengths_kernel[(1,)](
        lengths,
        step,
        lengths.numel(),
        seed,
        frac,
        floor,
        BLOCK=min(1024, triton.next_power_of_2(lengths.numel())),
        num_warps=1,
    )
