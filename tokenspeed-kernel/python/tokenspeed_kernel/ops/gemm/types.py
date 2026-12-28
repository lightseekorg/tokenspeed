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

"""Types shared by the GEMM operators and their callers."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RouterLogitPartials:
    """Router logits held as FP32 partial sums over consecutive slices of the hidden width.

    The logits are the partials added in slice order, ``partials[0] +
    partials[1] + ...`` in FP32. A top-k kernel declaring the
    ``logit_partials`` feature sums each row that way as it loads it, so no
    separate reduction runs. The slice count is a power of two: those
    kernels unroll the sum, compiling once per count.

    Attributes:
        partials: Contiguous FP32 ``[slices, tokens, experts]``.
    """

    partials: torch.Tensor

    def __post_init__(self) -> None:
        slices = self.partials.shape[0] if self.partials.dim() == 3 else 0
        if (
            slices < 1
            or slices & (slices - 1)
            or self.partials.dtype != torch.float32
            or not self.partials.is_contiguous()
        ):
            raise ValueError(
                "router logit partials are contiguous FP32 [slices, tokens, experts] "
                f"with a power-of-two slice count, got {tuple(self.partials.shape)} "
                f"{self.partials.dtype}"
            )


__all__ = ["RouterLogitPartials"]
