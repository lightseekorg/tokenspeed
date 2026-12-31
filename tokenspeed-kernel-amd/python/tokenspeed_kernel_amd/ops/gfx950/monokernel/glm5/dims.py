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
"""The per-rank dimensions of a GLM-5.3 layer that its decode launches serve.

A plan carries its :class:`Dims` (``Plan.dims``), and the stages read them at
compile time (``schedule.dims(plan)``), so each tensor-parallel size compiles
its own launches from one source.
"""

from __future__ import annotations

from dataclasses import dataclass

GRID = 256  # CTAs of a launch: one per CU
NUM_WARPS = 8
VALUE_DIM = 256  # value columns of an attention head
MAX_ROWS = 12  # most token rows a launch serves; past them the regular path runs


@dataclass(frozen=True)
class Dims:
    """One rank's dimensions of a GLM-5.3 decoder layer (attention TP =
    ``world``).

    Args:
        hidden: Model width; every rank holds whole rows of the residual.
        attn: Width of this rank's attention output (its heads times
            ``v_head_dim``), the input of ``o_proj``.
        world: Ranks of the tensor-parallel group.
    """

    hidden: int
    attn: int
    world: int

    def __post_init__(self) -> None:
        if (
            self.hidden % (8 * GRID)
            or self.tile > 32  # two blocks of 16 output columns
            or self.attn % (2 * VALUE_DIM)
            or self.world not in (4, 8)
        ):
            raise ValueError(f"unsupported GLM-5.3 dimensions {self}")

    @property
    def tile(self) -> int:
        """Hidden columns that one CTA reduces: every CTA owns one tile."""
        return self.hidden // GRID

    @property
    def heads(self) -> int:
        """Attention heads of this rank."""
        return self.attn // VALUE_DIM


# GLM-5.3 at TP8 and TP4: hidden 6144, 64 heads of 256 value dims.
GLM53_TP8 = Dims(hidden=6144, attn=2048, world=8)
GLM53_TP4 = Dims(hidden=6144, attn=4096, world=4)

__all__ = [
    "GLM53_TP4",
    "GLM53_TP8",
    "GRID",
    "MAX_ROWS",
    "NUM_WARPS",
    "VALUE_DIM",
    "Dims",
]
