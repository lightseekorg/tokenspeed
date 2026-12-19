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

"""Operands of a MoE block output whose finalize has not run yet.

``moe_finalize_deferred`` (activation) and
``gated_residual_finalize_combine_norm`` (residual) both take this type. It
lives in a module without kernel imports, so the MoE, activation and residual
families can all import it without an import cycle.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DeferredMoEOutput:
    """Routed-expert rows and a sigmoid-gated shared expert, not yet summed.

    The block output is ``moe_finalize_gate_add`` of these operands: for each
    token, the route rows times their weights summed in FP32 top-k slot order
    and rounded to BF16, plus ``sigmoid(moe_input . shared_gate_weight) *
    shared_output``. A consumer that fuses this finalize into its own launch
    (``gated_residual_finalize_combine_norm``) reproduces it bit for bit.

    Attributes:
        route_outputs: BF16 ``[routes, >= hidden]`` per-route expert outputs
            from a ``do_finalize=False`` MoE call, with unit column stride.
        route_rows: INT32 ``[tokens * top_k]`` map from ``token * top_k +
            slot`` to a ``route_outputs`` row (-1: none), or None when that
            row holds the route and every row is defined (``MoELayer``'s
            token-order deferred output).
        route_weights: FP32 or BF16 ``[tokens, top_k]`` route weights.
        moe_input: BF16 ``[tokens, hidden]`` MoE block input, the input of
            the shared-expert gate.
        shared_gate_weight: BF16 ``[hidden]`` shared-expert gate weight.
        shared_output: BF16 ``[tokens, hidden]`` shared-expert output.
    """

    route_outputs: torch.Tensor
    route_rows: torch.Tensor | None
    route_weights: torch.Tensor
    moe_input: torch.Tensor
    shared_gate_weight: torch.Tensor
    shared_output: torch.Tensor
