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

"""T-HEAD DeepGEMM bindings and symmetric communication workspaces."""

from __future__ import annotations

import functools
import importlib.util

import torch


def available() -> bool:
    return importlib.util.find_spec("deep_gemm") is not None


@functools.cache
def get_deep_gemm(device_index: int, *, workspace_region):
    """Load the SDK and initialize its persistent state once per device."""
    import deep_gemm

    with torch.cuda.device(device_index):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm PPU DeepGEMM before graph capture")
        # DeviceRuntime owns a persistent device tensor. Its first getter must
        # run in the runtime's workspace region, before any GEMM initializes it.
        with workspace_region():
            deep_gemm.get_num_sms()
    return deep_gemm


def bf16_mm(a: torch.Tensor, b: torch.Tensor, *, workspace_region) -> torch.Tensor:
    """Multiply BF16 A by B transposed and return a BF16 result."""
    deep_gemm = get_deep_gemm(a.device.index, workspace_region=workspace_region)
    out = a.new_empty((a.shape[0], b.shape[0]))
    deep_gemm.bf16_gemm_nt(a, b, out)
    return out


def prepare_mxfp4_scales(w13_weight_scale, w2_weight_scale):
    """Pack both expert scale tensors for the weight broker."""
    import deep_gemm

    return {
        "w13_weight_scale": deep_gemm.preprocess_mxfp4_scales(w13_weight_scale),
        "w2_weight_scale": deep_gemm.preprocess_mxfp4_scales(w2_weight_scale),
    }


_buffers: dict[tuple, object] = {}


def get_buffer(
    group, device, experts, capacity, topk, hidden, intermediate, *, workspace_region
):
    """Reserve one serially reused native workspace per EP geometry."""
    key = (id(group), device.index, experts, capacity, topk, hidden, intermediate)
    if key not in _buffers:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm PPU MegaMoE before graph capture")
        deep_gemm = get_deep_gemm(device.index, workspace_region=workspace_region)
        # EP>1 uses its own symmetric allocator, released by destroy_buffers.
        # EP1 uses Torch storage and must follow the runtime's workspace region.
        with torch.cuda.device(device), workspace_region():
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
