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

"""Fused single-launch Gluon MXFP4 MoE family for gfx950 (CDNA4).

Every approach in this package fuses routing/GEMM/activation/quantization into
as few kernel launches as possible and communicates through
``RaggedTensorMetadata`` plus gather/scatter index tensors:

* ``moe``: model-facing fused-MoE entry points and the dispatch policy.
* ``gemm_api`` / ``launch`` / ``tuning``: per-GEMM entries over the pipelined
  ragged GEMM, its launch marshaling, and its block heuristics.
* ``pipelined_program`` / ``pipelined_kernel``: the pipelined ragged GEMM
  device code (program aggregates, tile runners, kernel entry).
* ``medium_decode`` / ``warp_decode``: the M=8/16 direct-load body and the
  M<=4 two-stage warp-decode kernels.
* ``routing``: single-launch route kernels producing full ragged metadata.
* ``quantize``: FP8 and dynamic-MXFP4 activation quantization.

The staged "package" pipeline (separate launches per stage, precomputed top-k
between them) lives directly under ``mxfp4/``; see ``mxfp4/README.md`` for the
split.
"""

# Importing _common first sets AMDGCN_COALESCE_BUFFER_LOAD_I8 before any
# kernel module triggers Gluon compilation.
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused._common import (
    _extract_gluon_raw_s,
    _extract_gluon_raw_w,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.moe import (
    A8W4_SORT_BLOCK_SIZE,
    A8W4_SORTED_DECODE_ROWS,
    MXFP4SortedRoutes,
    _apply_precomputed_mxfp4,
    _has_ep4_gdot128_aliases,
    gluon_mxfp4_fp8_precomputed_situ,
    gluon_mxfp4_sorted_down_gfx950,
    gluon_mxfp4_sorted_gate_up_gfx950,
    gluon_mxfp_dynamic_mxfp4_fused_moe,
    gluon_mxfp_fused_moe,
    gluon_mxfp_precomputed_mxfp4_fused_moe,
    set_sorted_ready_region,
    sorted_route_capacity,
    warm_gluon_mxfp4_situ_prefill_rows,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.quantize import (
    _quantize_mxfp4_activation,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.routing import (
    _biased_grouped_topk_reference,
)

__all__ = [
    "A8W4_SORT_BLOCK_SIZE",
    "A8W4_SORTED_DECODE_ROWS",
    "MXFP4SortedRoutes",
    "gluon_mxfp4_fp8_precomputed_situ",
    "gluon_mxfp4_sorted_down_gfx950",
    "gluon_mxfp4_sorted_gate_up_gfx950",
    "gluon_mxfp_dynamic_mxfp4_fused_moe",
    "gluon_mxfp_fused_moe",
    "gluon_mxfp_precomputed_mxfp4_fused_moe",
    "set_sorted_ready_region",
    "sorted_route_capacity",
    "warm_gluon_mxfp4_situ_prefill_rows",
    # Private helpers shared with the tokenspeed-kernel MoE adapter and the
    # unit tests.
    "_apply_precomputed_mxfp4",
    "_biased_grouped_topk_reference",
    "_extract_gluon_raw_s",
    "_extract_gluon_raw_w",
    "_has_ep4_gdot128_aliases",
    "_quantize_mxfp4_activation",
]
