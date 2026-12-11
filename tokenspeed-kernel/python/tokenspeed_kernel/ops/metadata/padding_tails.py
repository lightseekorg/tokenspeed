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

"""Refill the padding tails of a set of persistent buffers in one launch.

A captured graph replays at a padded batch size and reads the padded rows,
so every step resets what lies past the live tokens and the live requests
of its input buffers. :class:`PaddingTails` records those buffers once
(their addresses never change) and :meth:`PaddingTails.fill` resets all of
their tails with the step's two live counts. On CUDA (and ROCm) devices
that is one Triton launch, one program per buffer, and the counts travel as
launch arguments: the step uploads nothing. Other devices run the same
fills as tensor ops.
"""

from __future__ import annotations

import enum

import torch
from tokenspeed_kernel._triton import tl, triton

__all__ = ["PaddingTails", "TailLength"]

_FIELDS = 5
_BLOCK = 1024


class TailLength(enum.IntEnum):
    """Which of the step's live counts a buffer's tail starts at."""

    TOKENS = 0
    REQUESTS = 1


@triton.jit(do_not_specialize=["live_tokens", "live_requests"])
def _padding_tails_kernel(
    descs_ptr,
    live_tokens,
    live_requests,
    FIELDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    d = descs_ptr + tl.program_id(0) * FIELDS
    address = tl.load(d)
    size = tl.load(d + 1)
    value = tl.load(d + 2)
    wide = tl.load(d + 3)
    by_requests = tl.load(d + 4)
    live = tl.where(by_requests != 0, live_requests, live_tokens).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    for base in range(tl.maximum(live, 0) // BLOCK * BLOCK, size, BLOCK):
        o = base + offs
        mask = (o >= live) & (o < size)
        if wide == 0:
            dst = tl.cast(address, tl.pointer_type(tl.int32))
            tl.store(dst + o, tl.full([BLOCK], 0, tl.int32) + value, mask=mask)
        else:
            dst64 = tl.cast(address, tl.pointer_type(tl.int64))
            tl.store(dst64 + o, tl.full([BLOCK], 0, tl.int64) + value, mask=mask)


class PaddingTails:
    """The padding tails of a set of persistent one-dimensional buffers.

    :meth:`add` each buffer, :meth:`finalize`, then :meth:`fill` on every
    step. The buffers must outlive this object and keep their storage.
    """

    def __init__(self, device: torch.device | str) -> None:
        self._device = torch.device(device)
        self._buffers: list[tuple[torch.Tensor, TailLength, int]] = []
        self._descs: torch.Tensor | None = None

    def add(self, buffer: torch.Tensor, start: TailLength, value: int) -> None:
        """Record ``buffer[live:] = value``, ``live`` the step's ``start`` count.

        ``buffer`` is a contiguous one-dimensional int32 or int64 tensor on
        this object's device.
        """
        if self._descs is not None:
            raise RuntimeError("the padding tails are already finalized")
        if buffer.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"buffer must be int32 or int64, got {buffer.dtype}")
        if buffer.ndim != 1 or not buffer.is_contiguous():
            raise ValueError("buffer must be one-dimensional and contiguous")
        if buffer.device.type != self._device.type:
            raise ValueError(f"buffer is on {buffer.device}, not on {self._device}")
        self._buffers.append((buffer, TailLength(start), int(value)))

    def finalize(self) -> None:
        """Close the set; :meth:`fill` serves it from here on."""
        if self._descs is not None:
            raise RuntimeError("the padding tails are already finalized")
        rows = [
            [
                buffer.data_ptr(),
                buffer.shape[0],
                value,
                int(buffer.dtype == torch.int64),
                int(start is TailLength.REQUESTS),
            ]
            for buffer, start, value in self._buffers
        ]
        self._descs = torch.tensor(rows, dtype=torch.int64, device=self._device).view(
            -1, _FIELDS
        )

    def fill(self, live_tokens: int, live_requests: int) -> None:
        """Reset every recorded buffer past its live count."""
        if self._descs is None:
            raise RuntimeError("finalize() the padding tails before fill()")
        if not self._buffers:
            return
        if self._device.type == "cuda":
            _padding_tails_kernel[(len(self._buffers),)](
                self._descs,
                live_tokens,
                live_requests,
                FIELDS=_FIELDS,
                BLOCK=_BLOCK,
                num_warps=4,
            )
            return
        for buffer, start, value in self._buffers:
            live = live_requests if start is TailLength.REQUESTS else live_tokens
            buffer[max(live, 0) :].fill_(value)
