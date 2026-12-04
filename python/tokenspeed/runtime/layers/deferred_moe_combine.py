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

"""A MoE block's output whose finalize is deferred to the next fused all-reduce.

Kept outside ``layers.moe``, whose package imports modules that import the
communication manager that consumes it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from tokenspeed_kernel.ops.moe import moe_finalize_add_shared


@dataclass(frozen=True)
class DeferredMoECombine:
    """A MoE block's output left as its routed experts' deferred outputs.

    ``MoEBlock.forward_deferred_combine`` returns it in place of the hidden
    states when the layer's output feeds a fused all-reduce + residual +
    RMSNorm, which then finalizes the routes as it reads them
    (``CommManager.input_reduce_norm`` and ``final_norm``). The routes follow
    ``MoELayer``'s deferred contract for a kernel declaring
    ``deferred_finalize_is_slot_sum``: their finalize is the FP32 top-k
    slot-order sum of the route rows times their weights, one FMA per route,
    rounded to BF16; the shared expert's row, if any, is then added and the
    sum rounded again (``finalize``).

    Attributes:
        route_outputs: BF16 ``[tokens * top_k, hidden]``, contiguous, in token
            order (row ``token * top_k + slot``) with every row defined.
        route_weights: FP32 ``[tokens, top_k]`` route weights, contiguous.
        shared_outputs: BF16 ``[tokens, hidden]`` shared-expert output of the
            routed launch, contiguous, or None.
    """

    route_outputs: torch.Tensor
    route_weights: torch.Tensor
    shared_outputs: torch.Tensor | None

    def __post_init__(self) -> None:
        tokens, top_k = self.route_weights.shape
        hidden = self.route_outputs.shape[1]
        if (
            self.route_weights.dtype != torch.float32
            or self.route_outputs.dtype != torch.bfloat16
            or self.route_outputs.shape[0] != tokens * top_k
            or not self.route_outputs.is_contiguous()
            or not self.route_weights.is_contiguous()
            or (
                self.shared_outputs is not None
                and (
                    self.shared_outputs.shape != (tokens, hidden)
                    or self.shared_outputs.dtype != torch.bfloat16
                    or not self.shared_outputs.is_contiguous()
                )
            )
        ):
            raise ValueError("inconsistent deferred MoE outputs")

    @property
    def num_tokens(self) -> int:
        return int(self.route_weights.shape[0])

    def finalize(self) -> torch.Tensor:
        """The ``[tokens, hidden]`` output the block would have returned."""
        return moe_finalize_add_shared(
            self.route_outputs,
            None,
            self.route_weights,
            self.shared_outputs,
            int(self.route_outputs.shape[1]),
        )
