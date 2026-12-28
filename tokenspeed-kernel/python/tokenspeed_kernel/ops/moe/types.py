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

"""Types shared by the MoE operators and their callers."""

from collections.abc import Callable
from typing import Literal, NamedTuple

import torch

# Where a router's correction bias is added: to the raw logits before the
# sigmoid ("logit") or to the sigmoid scores ("score").
RouterBiasSpace = Literal["logit", "score"]


class MoEInputQuantizer(NamedTuple):
    """A kernel's own input quantize, for callers that move the rows first.

    ``quantize`` returns the pair the kernel takes for its BF16 input, in any
    row order; ``format`` names the pair's FlashInfer ``QuantFormat``.
    """

    format: str
    quantize: Callable[..., tuple[torch.Tensor, torch.Tensor]]


__all__ = ["MoEInputQuantizer", "RouterBiasSpace"]
