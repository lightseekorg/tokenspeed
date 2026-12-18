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

"""Persistent-workspace allocation scope of the gated hyper-connection mix.

Every backend of the gated hyper-connection mix (CuTe on Blackwell, Gluon on
gfx950) allocates its process-wide workspaces inside the one scope that the
runtime registers here.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext

_WORKSPACE_REGION: Callable[[], AbstractContextManager[object]] = nullcontext


def set_gated_residual_workspace_region(
    region: Callable[[], AbstractContextManager[object]],
) -> None:
    """Allocate later persistent fused mix workspaces inside ``region()``.

    The workspaces are process-wide and keep their contents across calls, so a
    runtime that releases memory passes a scope that preserves their storage.
    A process has one such region: the runtime registers it once, before kernel
    warmup, and a later call replaces it for workspaces allocated afterwards.

    Args:
        region: Factory of the allocation scope entered around each new
            workspace, including layouts first reached after warmup. CUDA
            graph capture never allocates one.
    """
    global _WORKSPACE_REGION
    _WORKSPACE_REGION = region


def gated_residual_workspace_region() -> AbstractContextManager[object]:
    """Return the registered persistent-workspace context manager.

    See :func:`set_gated_residual_workspace_region`. Every backend of the
    gated hyper-connection mix allocates its process-wide workspaces inside
    it, so the runtime's one registration covers CuTe and gfx950 alike.

    Returns:
        A new context manager from the registered factory, to enter around
        one workspace allocation.
    """
    return _WORKSPACE_REGION()
