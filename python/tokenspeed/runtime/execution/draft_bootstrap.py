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

"""The dense DFlash state in a PD completion frame."""

from __future__ import annotations

import struct
from dataclasses import dataclass

import torch

# The tags and header sizes match ts-pd's status parser.
PROBABILITIES = b"\x00"
HIDDEN = b"\x01"
HIDDEN_HEADER = struct.Struct("<qqH")


@dataclass
class DraftHiddenCapture:
    """One forward's proposal sink; released after its output copies are queued."""

    hidden: torch.Tensor | None = None

    def capture(self, hidden: torch.Tensor) -> None:
        if self.hidden is not None:
            raise RuntimeError("a forward produced draft hidden rows twice")
        if hidden.dtype != torch.bfloat16:
            raise ValueError("DFlash hidden handoff requires BF16 rows")
        self.hidden = hidden


@dataclass(frozen=True)
class RemoteDraftHidden:
    """The proposal rows before the LM head and their Prefill RNG state."""

    seed: int
    offset: int
    steps: int
    rows: memoryview

    @classmethod
    def from_wire(cls, payload: bytes) -> RemoteDraftHidden:
        if (
            not payload.startswith(HIDDEN)
            or len(payload) < len(HIDDEN) + HIDDEN_HEADER.size
        ):
            raise ValueError("invalid draft hidden header")
        seed, offset, steps = HIDDEN_HEADER.unpack_from(payload, len(HIDDEN))
        rows = memoryview(payload)[len(HIDDEN) + HIDDEN_HEADER.size :]
        if steps == 0 or len(rows) == 0 or len(rows) % (2 * steps):
            raise ValueError("invalid BF16 draft bootstrap shape")
        return cls(seed, offset, steps, rows)
