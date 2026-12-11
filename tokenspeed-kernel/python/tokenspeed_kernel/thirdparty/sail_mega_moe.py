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

"""Native PPU MegaMoE weights and symmetric communication workspaces."""

from __future__ import annotations

import torch
from tokenspeed_kernel.thirdparty.sail import _initialize_runtime
from tokenspeed_kernel.workspace import persistent_workspace_region

_buffers: dict[tuple, object] = {}


def prepare_weights(w13_weight, w13_weight_scale, w2_weight, w2_weight_scale):
    import deep_gemm

    _initialize_runtime(w13_weight.device.index)
    first, second = deep_gemm.transform_weights_for_mega_moe(
        (w13_weight, w13_weight_scale),
        (w2_weight, w2_weight_scale),
        activation="swiglu",
    )
    return dict(
        w13_weight=first[0],
        w13_weight_scale=first[1],
        w2_weight=second[0],
        w2_weight_scale=second[1],
    )


def get_buffer(group, device, experts, capacity, topk, hidden, intermediate):
    """Reserve one serially reused native workspace per EP geometry."""
    import deep_gemm

    key = (id(group), device.index, experts, capacity, topk, hidden, intermediate)
    if key not in _buffers:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm PPU MegaMoE before graph capture")
        _initialize_runtime(device.index)
        # EP>1 uses its own symmetric allocator, released by destroy_buffers.
        # EP1 uses Torch storage and must follow the runtime's workspace region.
        with torch.cuda.device(device), persistent_workspace_region():
            _buffers[key] = deep_gemm.get_symm_buffer_for_mega_moe(
                group,
                experts,
                capacity,
                topk,
                hidden,
                intermediate,
                mma_type="fp4xfp4",
                activation="swiglu",
            )
    return _buffers[key]


def destroy_buffers() -> None:
    """Drop native communication allocations after their graphs and users retire."""
    for buffer in _buffers.values():
        buffer.destroy()
    _buffers.clear()


def run(x, ids, scores, output, w, buffer, *, fast_math):
    """Publish local rows and collectively compute their complete W4A4 outputs."""
    import deep_gemm

    deep_gemm.mega_moe_pre_dispatch(
        x,
        ids,
        scores,
        buffer.x,
        buffer.x_sf,
        buffer.topk_idx,
        buffer.topk_weights,
        num_tokens=x.shape[0],
        group_size=32,
        mma_type="fp4xfp4",
    )
    deep_gemm.fp4_fp4_mega_moe(
        output,
        (w.w13_weight, w.w13_weight_scale),
        (w.w2_weight, w.w2_weight_scale),
        buffer,
        recipe=(1, 1, 32),
        activation="swiglu",
        activation_clamp=None,
        fast_math=fast_math,
    )
