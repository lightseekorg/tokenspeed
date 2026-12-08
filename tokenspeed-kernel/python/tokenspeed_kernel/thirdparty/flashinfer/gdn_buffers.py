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

"""Persistent host-launch buffers for the existing FlashInfer GDN ABI."""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Iterator
from contextvars import ContextVar

import torch
from tokenspeed_kernel.persistent import (
    observe_persistent_buffer,
    persistent_buffer_region,
)

_decode_shape: ContextVar[tuple[int, torch.device]] = ContextVar("gdn_decode_shape")


@contextlib.contextmanager
def decode_auxiliary_shape(batch_size: int, device: torch.device) -> Iterator[None]:
    """Supply one launch's dynamic shape without adding it to the compile key."""
    if not 0 < batch_size < (1 << 31) - 1:
        raise ValueError("GDN decode batch size must leave room for an int32 sentinel")
    token = _decode_shape.set((batch_size, device))
    try:
        yield
    finally:
        _decode_shape.reset(token)


def prepare_decode_auxiliary(
    cache: dict, *, batch_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare the original zero index and sequence-bound buffers on a miss."""
    if not 0 < batch_size < (1 << 31) - 1:
        raise ValueError("GDN decode batch size must leave room for an int32 sentinel")
    auxiliary = cache.setdefault("aux", {})
    key = (batch_size, device)
    if key not in auxiliary:
        with persistent_buffer_region(device):
            auxiliary[key] = (
                observe_persistent_buffer(
                    torch.zeros(batch_size, dtype=torch.int32, device=device)
                ),
                observe_persistent_buffer(
                    torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
                ),
            )
    return auxiliary[key]


def prepared_decode_factory(original):
    """Preserve the upstream compile cache and prepare only its retained buffers."""

    @functools.wraps(original)
    def prepared(*args, **kwargs):
        batch_size, device = _decode_shape.get()
        cache = original(*args, **kwargs)
        prepare_decode_auxiliary(cache, batch_size=batch_size, device=device)
        return cache

    return prepared


def persistent_cache_buffer_factory(original, buffers: dict):
    """Keep FlashInfer's buffer reuse/growth inside the runtime allocation region."""

    @functools.wraps(original)
    def allocate(name, num_bytes, device, zero_init=False):
        current = buffers.get((name, device))
        needs_allocation = current is None or current.numel() < num_bytes
        scope = (
            persistent_buffer_region(device)
            if needs_allocation
            else contextlib.nullcontext()
        )
        with scope:
            buffer = original(name, num_bytes, device, zero_init=zero_init)
        return observe_persistent_buffer(buffer)

    return allocate
