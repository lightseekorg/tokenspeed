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

"""Explicit planning bounds for capacity-based KDA prefill."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import torch

_chunk_plans: ContextVar[dict | None] = ContextVar("kda_chunk_plans", default=None)


@contextmanager
def share_kda_prefill_plans() -> Iterator[None]:
    """Share chunk planning across layers of one captured prefill.

    Enter inside graph capture. Every layer that reads the same boundary
    and live-count tensors must see the same values for the whole forward.
    Only the recorded launches and graph-pool addresses survive this scope.
    """
    plans = {}
    token = _chunk_plans.set(plans)
    try:
        yield
    finally:
        _chunk_plans.reset(token)
        plans.clear()


def captured_chunk_plans() -> dict | None:
    """Return the scratch map for a captured segment, excluding eager breaks."""
    plans = _chunk_plans.get()
    if plans is None or not torch.cuda.is_current_stream_capturing():
        return None
    return plans


@dataclass(frozen=True)
class KdaPrefillCapacity:
    """Separate packed token storage from per-request planning capacity.

    Args:
        token_capacity: Number of rows physically present in Q/K/V.
        num_sequences: Number of real sequence slots in the captured graph.
        live_sequences: Optional device int32 ``[1]`` count of the leading
            slots that are live requests; the slots after them are request
            padding. Kernels that plan per launch may plan over the live
            slots alone. None: every slot is live.

    Each sequence may use up to token_capacity rows, but their combined live
    lengths must fit token_capacity. Compact native planning bounds total
    chunks by ceil(token_capacity / chunk_size) + num_sequences - 1.
    Live GPU boundaries remain authoritative.
    """

    token_capacity: int
    num_sequences: int
    live_sequences: torch.Tensor | None = field(default=None, compare=False, hash=False)

    def __post_init__(self):
        if self.token_capacity <= 0 or self.num_sequences <= 0:
            raise ValueError("KDA planning capacities must be positive")

    def validate(self, live_boundaries, tokens):
        """Validate admission from the existing CPU mirror without a D2H."""
        if tokens != self.token_capacity:
            raise ValueError("KDA input extent differs from planning token capacity")
        if live_boundaries.numel() != self.num_sequences + 1:
            raise ValueError("KDA planning sequence count differs from live boundaries")
        lengths = live_boundaries[1:] - live_boundaries[:-1]
        if live_boundaries[0].item() != 0 or (lengths <= 0).any().item():
            raise ValueError("KDA capacity replay requires positive packed sequences")
        if live_boundaries[-1].item() > self.token_capacity:
            raise ValueError("KDA live tokens exceed planning capacity")
