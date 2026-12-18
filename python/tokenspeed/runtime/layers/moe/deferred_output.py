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

"""A MoE block output whose finalize is left to its consumer."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from tokenspeed_kernel.ops.activation.deferred_moe import DeferredMoEOutput
from tokenspeed_kernel.ops.activation.triton import moe_finalize_gate_add


@dataclass(frozen=True)
class DeferredSharedGateMoEOutput:
    """Routed-expert rows and a sigmoid-gated shared expert, not yet summed.

    The block output is ``moe_finalize_gate_add`` of these fields: each
    token's route rows times their weights summed in FP32 top-k slot order,
    rounded to BF16, plus ``sigmoid(moe_input . shared_gate_weight) *
    shared_output``. A consumer that fuses this sum into its own launch (the
    hyper-connection combine) reproduces it bit for bit; any other consumer
    calls :meth:`finalize`.
    """

    route_outputs: torch.Tensor
    # Map from ``token * top_k + slot`` to a route_outputs row, or None when
    # that row holds the route and every row is defined.
    route_rows: torch.Tensor | None
    route_weights: torch.Tensor
    moe_input: torch.Tensor
    shared_gate_weight: torch.Tensor
    shared_output: torch.Tensor

    def finalize(self) -> torch.Tensor:
        """The ``[tokens, hidden]`` BF16 block output."""
        return moe_finalize_gate_add(
            DeferredMoEOutput(
                route_outputs=self.route_outputs,
                route_rows=self.route_rows,
                route_weights=self.route_weights,
                moe_input=self.moe_input,
                shared_gate_weight=self.shared_gate_weight,
                shared_output=self.shared_output,
            )
        )


def finalized(output: torch.Tensor | DeferredSharedGateMoEOutput) -> torch.Tensor:
    """``output`` as a tensor, finalizing a deferred MoE output."""
    if isinstance(output, DeferredSharedGateMoEOutput):
        return output.finalize()
    return output
