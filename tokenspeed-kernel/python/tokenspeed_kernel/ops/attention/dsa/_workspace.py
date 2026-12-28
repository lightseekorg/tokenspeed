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

"""Persistent decode inputs and per-forward prefill workspaces for DSA."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TypeVar

import torch
from tokenspeed_kernel.workspace import persistent_workspace_region

_Key = TypeVar("_Key")


def grown_constant(
    cache: dict[_Key, list[torch.Tensor]],
    key: _Key,
    numel: int,
    make: Callable[[int], torch.Tensor],
) -> torch.Tensor:
    """Grow a constant tensor while retaining addresses used by captured graphs."""
    buffers = cache.setdefault(key, [])
    if not buffers or buffers[-1].numel() < numel:
        size = max(numel, 2 * buffers[-1].numel() if buffers else 0)
        if torch.cuda.is_current_stream_capturing():
            # Never store a graph-private pool tensor in a process-wide cache:
            # its memory can be recycled by another graph on replay.
            return make(numel)
        with persistent_workspace_region():
            buffers.append(make(size))
    return buffers[-1][:numel]


_prefill_workspaces: ContextVar[dict | None] = ContextVar(
    "dsa_prefill_workspaces", default=None
)


@contextmanager
def dsa_prefill_workspaces(*, enabled: bool, scratch=None):
    """Scope stream-local indexer plans to one forward.

    When enabled, scratch may supply a frozen pool and its execution stream.
    Exiting the context releases the plans and restores the previous scope.
    """
    token = _prefill_workspaces.set({"scratch": scratch} if enabled else None)
    try:
        yield
    finally:
        _prefill_workspaces.reset(token)


def current_dsa_prefill_workspaces():
    """Return this forward's stream-local workspace owners, if enabled."""
    return _prefill_workspaces.get()
