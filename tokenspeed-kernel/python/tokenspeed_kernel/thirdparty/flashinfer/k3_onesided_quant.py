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

"""JIT loader for the Sentinel-safe MXFP8 quantizer used by K3 one-sided MegaMoE."""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path

import torch
import torch.distributed as dist


@functools.cache
def _load_quant_module():
    from flashinfer.jit.core import gen_jit_spec

    source = Path(__file__).parent / "csrc" / "k3_onesided_quant.cu"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    spec = gen_jit_spec(f"tokenspeed_k3_onesided_quant_{digest}", [source])
    return spec.build_and_load()


def load_quant_module(group: dist.ProcessGroup | None = None):
    """Build the quantizer before capture, serializing the first local build."""
    if group is not None and dist.is_initialized():
        if torch.cuda.current_device() == 0:
            _load_quant_module()
        dist.barrier(group=group)
    return _load_quant_module()


def quant_mxfp8_sentinel_safe(
    latent: torch.Tensor, x_fp8: torch.Tensor, x_sf_i32: torch.Tensor
) -> None:
    """Quantize BF16 [L, H] directly into Sentinel-safe E4M3 and packed UE8M0 int32."""
    load_quant_module().quant_mxfp8_sentinel_safe(latent, x_fp8, x_sf_i32)
