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

"""Per-device GVR workspace shared by attention and vocabulary selection."""

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext

import torch
from tokenspeed_kernel.thirdparty.cute_dsl.gvr_topk import (
    gvr_topk_decode_self_sampling_host as host,
)
from tokenspeed_kernel.workspace import add_state_region_setter

_GVR_WORKSPACE_REGION: Callable[[], AbstractContextManager[object]] = nullcontext


def _set_gvr_workspace_region(
    region: Callable[[], AbstractContextManager[object]],
) -> None:
    """Allocate the GVR workspace inside ``region()``, the zeroed state region.

    The workspace is process-wide and must keep its zeros across a memory
    release, like the other kernel state ``tokenspeed_kernel.workspace``
    places; CUDA graph capture never allocates one.
    """
    global _GVR_WORKSPACE_REGION
    _GVR_WORKSPACE_REGION = region


add_state_region_setter(_set_gvr_workspace_region)


def gvr_workspace(device: torch.device) -> torch.Tensor:
    """GVR's per-device workspace, allocated zero-filled inside the region.

    GVR's multi-CTA rows publish partial counts there and restore the zeros
    they use, so it is never re-zeroed. It is stored as GVR's own per-device
    default (``_ws_keep``, the int32 view GVR allocates otherwise), so launches
    that take the default, such as GVR's prefill warmup, share it.
    """
    index = torch.cuda.current_device() if device.index is None else device.index
    workspace = host._ws_keep.get(index)
    if workspace is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "the GVR top-k workspace is not allocated for CUDA graph "
                "capture; run GVR top-k eagerly before capture"
            )
        # Persistent: calls outside the inference-mode context that allocated
        # it reuse it too.
        with torch.inference_mode(False), _GVR_WORKSPACE_REGION():
            workspace = torch.zeros(
                host.WS_BYTES // 4, dtype=torch.int32, device=device
            )
        host._ws_keep[index] = workspace
    return workspace
