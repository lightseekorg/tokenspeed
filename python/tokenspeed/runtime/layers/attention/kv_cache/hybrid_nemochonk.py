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

"""NemoChonk (Mistral 5) hybrid cache pool: Sparse-MQA + index-K + GDP state + MTP."""

from __future__ import annotations

from typing import ClassVar

from tokenspeed.runtime.layers.attention.kv_cache.hybrid_kda import (
    HybridKDADSATokenToKVPool,
)


class HybridNemoChonkTokenToKVPool(HybridKDADSATokenToKVPool):
    """Sparse-MQA latent KV, fp8_scaled index-K, and GDP state over one arena.

    Target views hold 528-byte packed FP8 ``[K | V | 4 fp32 scales]`` latent
    planes (``quant_method="fp8_packed"``), 132-byte ``fp8_scaled`` index-K
    planes, and BF16 ``conv_state`` + FP32 ``recurrent_state`` GDP state planes.
    MTP draft views bind the continuation ``full_attention`` layers over the
    same arena with 1024-byte BF16 ``[K | V]`` latent planes
    (``quant_method="none"``) and 132-byte ``fp8_scaled`` index-K planes.

    All backing storage lives inside the arena's memory-saver-managed region,
    leaving 0 bytes in ordinary CUDA allocator segments after release.
    """

    # Packed FP8 and BF16 MQA writes keep exact bits without NaN/Inf clamping.
    latent_write_sanitizes: ClassVar[bool] = False
