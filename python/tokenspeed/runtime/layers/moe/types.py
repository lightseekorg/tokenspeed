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

from __future__ import annotations

from dataclasses import dataclass

# Activations applied to the up projection alone; their w13 has no gate half.
NON_GATED_ACTIVATIONS = frozenset({"relu2", "clamped_relu2"})


@dataclass(frozen=True)
class MoELayerSpec:
    top_k: int
    num_experts: int
    num_local_experts: int
    hidden_size: int
    intermediate_size: int
    activation: str
    tp_rank: int
    tp_size: int
    ep_rank: int
    ep_size: int
    prefix: str = ""
    a2a_backend: str = "none"

    @property
    def gated(self) -> bool:
        """Whether GEMM1 stacks gate and up projections (``w13`` is ``2 * I`` rows)."""
        return self.activation not in NON_GATED_ACTIVATIONS

    @property
    def use_deepep(self) -> bool:
        return self.a2a_backend == "deepep"

    @property
    def use_gluon_petit(self) -> bool:
        return self.a2a_backend == "gluon_petit"
