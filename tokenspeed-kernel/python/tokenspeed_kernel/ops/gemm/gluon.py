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

"""Registration shim for Gluon GEMM kernels."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import torch
from tokenspeed_kernel.ops.activation.triton import silu_and_mul
from tokenspeed_kernel.ops.gemm import (
    KIMI3_HIDDEN_SIZE,
    KIMI3_QKVFAB_SIZE,
    MV_FP8_WEIGHT_MAX_M,
    grouped_bf16_projection,
)
from tokenspeed_kernel.ops.gemm._gluon.gemv import gluon_simt_gemm_fp32
from tokenspeed_kernel.ops.gemm._triton.mxfp4 import triton_mm_mxfp4
from tokenspeed_kernel.ops.gemm.hipblaslt import hipblaslt_replays_tuned_mm
from tokenspeed_kernel.ops.gemm.native import MV_FP8_WEIGHT_SIGNATURES
from tokenspeed_kernel.ops.gemm.triton import (
    MXFP4_LINEAR_LINEAR_LAYOUT,
    MXFP4_LINEAR_SIGNATURES,
)
from tokenspeed_kernel.ops.quantization import quantize_fp8
from tokenspeed_kernel.ops.quantization.triton import mxfp4_quantize
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import resolve_kernel_override, traits_problem_filter
from tokenspeed_kernel.signature import (
    ScaleFormat,
    dense_tensor_format,
    format_signature,
    format_signatures,
    tensor_format,
)
from tokenspeed_kernel.workspace import add_state_region_setter, zeroed_state

platform = current_platform()
_FP8_DTYPE = torch.float8_e4m3fn
_MXFP8_UE8M0_SCALE = ScaleFormat(
    storage_dtype=torch.uint8,
    granularity="block",
    block_shape=(1, 32),
)
_FP8_BLOCK_SCALE = ScaleFormat(
    storage_dtype=torch.float32,
    granularity="block",
    block_shape=(128, 128),
)
_FP8_CHANNEL_SCALE = ScaleFormat(storage_dtype=torch.float32, granularity="channel")
_GFX950_CAPABILITY = CapabilityRequirement(
    min_arch_version=ArchVersion(9, 5),
    max_arch_version=ArchVersion(9, 5),
    vendors=frozenset({"amd"}),
)


# ===-----------------------------------------------------------------------===#
# BF16: Gluon (AMD gfx950)
# ===-----------------------------------------------------------------------===#


if platform.is_amd:
    from tokenspeed_kernel_amd._scratch import set_scratch_region
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.decode_gemv import (
        gluon_rowcta_bf16_gemv_gfx950 as _rowcta_bf16_gemv_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.decode_gemv import (
        launch_gluon_gated_rowcta_bf16_gemv_gfx950 as _gated_rowcta_bf16_gemv_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.decode_gemv import (
        supports_gluon_gated_rowcta_bf16_gemv_gfx950 as _supports_gated_rowcta,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.decode_gemv import (
        supports_gluon_rowcta_bf16_gemv_gfx950 as _supports_rowcta_bf16_gemv,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.fp32_output import (
        gluon_mm_bf16_fp32_num_counters_gfx950 as _mm_bf16_fp32_counters,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.fp32_output import (
        launch_gluon_mm_bf16_fp32_gfx950 as _mm_bf16_fp32_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.fp32_output import (
        supports_gluon_mm_bf16_fp32_gfx950 as _supports_mm_bf16_fp32,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (
        A16W8_MAX_M as _A16W8_MAX_M,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (
        TALL_MAX_M as _GEMV_A16W16_MAX_M,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (
        has_wide_gemv_a16w8_gfx950 as _has_wide_gemv_a16w8,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (
        launch_gluon_gate_gemv_gated_norm_gfx950 as _gate_gemv_gated_norm_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (
        launch_gluon_gated_norm_gemv_a16w16_gfx950 as _gated_norm_gemv_a16w16_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (
        launch_gluon_gemv_a16w8_gfx950 as _gemv_a16w8_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (
        launch_gluon_gemv_a16w16_gfx950 as _gemv_a16w16_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (
        launch_gluon_rmsnorm_gemv_a16w16_gfx950 as _rmsnorm_gemv_a16w16_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (
        prefers_gluon_gemv_a16w8_gfx950 as _prefers_gemv_a16w8,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (
        prefers_gluon_gemv_a16w16_gfx950 as _prefers_gemv_a16w16,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (
        prefers_gluon_rmsnorm_gemv_a16w16_gfx950 as _prefers_rmsnorm_gemv,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (
        supports_gluon_gate_gemv_gated_norm_gfx950 as _supports_gate_gemv_gated_norm,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (
        supports_gluon_gated_norm_gemv_a16w16_gfx950 as _supports_gated_norm_gemv,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (
        supports_gluon_gemv_a16w8_gfx950 as _supports_gemv_a16w8,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (
        supports_gluon_gemv_a16w16_gfx950 as _supports_gemv_a16w16,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (
        supports_gluon_rmsnorm_gemv_a16w16_gfx950 as _supports_rmsnorm_gemv,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (
        warm_gluon_gemv_a16w8_gfx950 as _warm_gemv_a16w8,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (
        warm_gluon_gemv_a16w16_gfx950 as _warm_gemv_a16w16,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.largem import (
        launch_gluon_mm_a16w16_prefill_gfx950 as _mm_a16w16_prefill_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.largem import (
        supports_gluon_mm_a16w16_prefill_gfx950 as _supports_mm_a16w16_prefill,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (
        compile_gluon_grouped_mm_a16w16_decode_gfx950 as _compile_grouped_decode,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (
        compile_gluon_mm_a16w16_decode_gfx950 as _compile_mm_a16w16_decode,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (
        gluon_grouped_mm_a16w16_decode_num_counters_gfx950 as _grouped_decode_counters,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (
        gluon_mm_a16w16_decode_num_counters_gfx950 as _mm_a16w16_decode_counters,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (
        launch_gluon_bmm_a16w16_gfx950 as _bmm_a16w16_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (
        launch_gluon_grouped_mm_a16w16_decode_gfx950 as _grouped_decode_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (
        launch_gluon_mm_a16w16_decode_gfx950 as _mm_a16w16_decode_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (
        supports_gluon_grouped_mm_a16w16_decode_gfx950 as _supports_grouped_decode,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (
        supports_gluon_mm_a16w16_decode_gfx950 as _supports_mm_a16w16_decode,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (
        supports_gluon_mm_a16w16_decode_weight_gfx950 as _supports_decode_weight,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.pipelined import (
        compile_gluon_mm_a16w16_pipelined_gfx950 as _compile_mm_a16w16_pipelined,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.pipelined import (
        launch_gluon_mm_a16w16_pipelined_gfx950 as _mm_a16w16_pipelined_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.pipelined import (
        supports_gluon_mm_a16w16_pipelined_gfx950 as _supports_mm_a16w16_pipelined,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.pipelined import (
        supports_gluon_mm_a16w16_pipelined_weight_gfx950 as _supports_pipelined_weight,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.skinny import (
        compile_gluon_mm_a16w16_skinny_gfx950 as _compile_mm_a16w16_skinny,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.skinny import (
        launch_gluon_mm_a16w16_skinny_gfx950 as _mm_a16w16_skinny_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.skinny import (
        supports_gluon_mm_a16w16_skinny_gfx950 as _supports_mm_a16w16_skinny,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.skinny import (
        supports_gluon_mm_a16w16_skinny_weight_gfx950 as _supports_skinny_weight,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp32.router_gemv import (
        gluon_fp32_router_gemv_mm_a16w16_num_counters_gfx950 as _router_gemv_mm_counters,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp32.router_gemv import (
        gluon_fp32_router_gemv_num_counters_gfx950 as _fp32_router_gemv_counters,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp32.router_gemv import (
        launch_gluon_fp32_router_gemv_gfx950 as _fp32_router_gemv_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp32.router_gemv import (
        launch_gluon_fp32_router_gemv_mm_a16w16_gfx950 as _fp32_router_gemv_mm_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp32.router_gemv import (
        supports_gluon_fp32_router_gemv_mm_a16w16_gfx950 as _supports_router_gemv_mm,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp32.router_gemv import (
        transpose_fp32_router_weight_gfx950 as _transpose_fp32_router_weight,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
        gluon_grouped_mm_mxfp8_decode_quant_num_counters_gfx950 as _grouped_mxfp8_quant_counters,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
        gluon_mm_mxfp8_decode_swiglu_num_counters_gfx950 as _mxfp8_swiglu_counters,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
        launch_gluon_grouped_mm_mxfp8_decode_quant_gfx950 as _grouped_mxfp8_quant_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
        launch_gluon_mm_mxfp8_decode_gfx950 as _mm_mxfp8_decode_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
        launch_gluon_mm_mxfp8_decode_swiglu_gfx950 as _mxfp8_swiglu_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
        supports_gluon_grouped_mm_mxfp8_decode_quant_gfx950 as _supports_grouped_mxfp8_quant,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
        supports_gluon_mm_mxfp8_decode_swiglu_gfx950 as _supports_mxfp8_swiglu,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm import (
        launch_gluon_mm_mxfp8_gfx950 as _mm_mxfp8_impl,
    )

    # The AMD GEMMs' cached split-K partials follow the zeroed-state region.
    add_state_region_setter(set_scratch_region)

    @register_kernel(
        "gemm",
        "mv",
        name="gluon_rowcta_bf16_gemv_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    x=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED + 1,
        traits={
            "n_min": frozenset({128}),
            "k_min": frozenset({128}),
            "mnk_problem_filter": frozenset({_supports_rowcta_bf16_gemv}),
        },
    )
    def gluon_rowcta_bf16_gemv_gfx950(
        x: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        """Dispatch single rows, and measured few-row shapes, to the gfx950 GEMV."""
        if out is None:
            out = torch.empty(
                (x.shape[0], weight.shape[0]),
                dtype=x.dtype,
                device=x.device,
            )
        return _rowcta_bf16_gemv_impl(x, weight, out)

    def _gated_rowcta_bf16_gemv_filter(m: int, n: int, k: int) -> bool:
        # Heads are 64 wide, so K fixes the head count.
        return _supports_gated_rowcta(n, k, k // 64, 64)

    @register_kernel(
        "gemm",
        "mv_weightless_rmsnorm_gated_sigmoid",
        name="gluon_gated_rowcta_bf16_gemv_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=frozenset(
            {
                format_signature(
                    x=dense_tensor_format(torch.bfloat16),
                    gate=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "m": frozenset({1}),
            "mnk_problem_filter": frozenset({_gated_rowcta_bf16_gemv_filter}),
            "head_dim": frozenset({64}),
        },
    )
    def gluon_gated_rowcta_bf16_gemv_gfx950(
        x: torch.Tensor,
        gate: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor,
        num_heads: int,
        eps: float,
    ) -> torch.Tensor:
        """Dispatch one gated row of the measured shapes to the gfx950 GEMV."""
        return _gated_rowcta_bf16_gemv_impl(x, gate, weight, out, num_heads, eps)

    @register_kernel(
        "gemm",
        "prepared_fp32_router_gemv",
        name="gluon_fp32_router_gemv_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    x=dense_tensor_format(torch.float32),
                    weight=dense_tensor_format(torch.float32),
                )
            }
        ),
        priority=Priority.SPECIALIZED + 1,
        weight_preprocessor=_transpose_fp32_router_weight,
    )
    def gluon_fp32_router_gemv_gfx950(
        x: torch.Tensor,
        weight: torch.Tensor,
        multiplier: float,
        counters: torch.Tensor,
        enable_pdl: bool,
    ) -> torch.Tensor:
        """Dispatch FP32 router projections to the gfx950 GEMV or split-K GEMM."""
        # The caller's counters are sized for the portable kernel's column
        # blocks; the split-K GEMM counts arrivals per row-and-column tile.
        del counters
        tile_counters = zeroed_state(
            _fp32_router_gemv_counters(x.shape[0], weight.shape[0], x.shape[1]),
            dtype=torch.int32,
            device=x.device,
        )
        return _fp32_router_gemv_impl(
            x,
            weight,
            multiplier,
            tile_counters,
            enable_pdl,
            warm_variants=is_warming_up(),
        )

    def _supports_router_gemv_mm_problem(
        m: int, n: int, k: int, router_n: int, router_k: int
    ) -> bool:
        # The router's own shape decides how many rows the shared launch
        # takes; the decode GEMM must have a measured four-wave config.
        return _supports_router_gemv_mm(m, router_n, router_k, n, k)

    @register_kernel(
        "gemm",
        "prepared_fp32_router_gemv_with_mm",
        name="gluon_fp32_router_gemv_mm_a16w16_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    x=dense_tensor_format(torch.float32),
                    weight=dense_tensor_format(torch.float32),
                    mm_a=dense_tensor_format(torch.bfloat16),
                    mm_b=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        # m, n, k describe the decode GEMM; the router declares its own shape.
        traits={
            "router_n": frozenset(range(16, 1025, 16)),
            "router_k": frozenset(range(512, 16385, 512)),
            "problem_filter": frozenset(
                {
                    traits_problem_filter(
                        _supports_router_gemv_mm_problem,
                        "m",
                        "n",
                        "k",
                        "router_n",
                        "router_k",
                    )
                }
            ),
        },
        weight_preprocessor=_transpose_fp32_router_weight,
    )
    def gluon_fp32_router_gemv_mm_a16w16_gfx950(
        x: torch.Tensor,
        weight: torch.Tensor,
        multiplier: float,
        mm_a: torch.Tensor,
        mm_b: torch.Tensor,
        mm_out: torch.Tensor,
    ) -> torch.Tensor:
        """Run the router's split-K GEMM and a decode GEMM in one gfx950 launch."""
        router_counters = _router_gemv_mm_counters(x.shape[0], weight.shape[0])
        counters = zeroed_state(
            router_counters
            + _mm_a16w16_decode_counters(mm_a.shape[0], mm_b.shape[0], mm_b.shape[1]),
            dtype=torch.int32,
            device=x.device,
        )
        return _fp32_router_gemv_mm_impl(
            x,
            weight,
            multiplier,
            counters[:router_counters],
            mm_a,
            mm_b,
            mm_out,
            counters[router_counters:],
            warm_variants=is_warming_up(),
        )

    try:
        from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.linear_attnres_partials_gfx950 import (
            launch_gluon_linear_attnres_partials_gfx950 as _linear_attnres_partials_impl,
        )
    except ImportError as exc:
        # Keep the message only: an exception object carries its traceback,
        # which pins every frame that was importing at the time.
        _IMPORT_ERROR_MESSAGE = str(exc)
        _linear_attnres_partials_impl = None
    else:
        _IMPORT_ERROR_MESSAGE = None

    _GFX950_CAPABILITY = CapabilityRequirement(
        min_arch_version=ArchVersion(9, 5),
        max_arch_version=ArchVersion(9, 5),
        vendors=frozenset({"amd"}),
    )
    _DENSE16_SIGNATURES = frozenset(
        {
            format_signature(
                a=dense_tensor_format(torch.bfloat16),
                b=dense_tensor_format(torch.bfloat16),
            )
        }
    )

    def _validate_dense16_mm_arguments(
        A_scales: torch.Tensor | None,
        B_scales: torch.Tensor | None,
        block_size: list[int] | None,
    ) -> None:
        if A_scales is not None or B_scales is not None:
            raise ValueError("dense16 Gluon MM does not accept quantization scales")
        if block_size is not None:
            raise ValueError("dense16 Gluon MM does not accept block_size")

    _GFX1151 = CapabilityRequirement(
        vendors=frozenset({"amd"}),
        min_arch_version=ArchVersion(11, 5),
        max_arch_version=ArchVersion(11, 5),
    )

    if _GFX1151.satisfied_by(platform):
        from tokenspeed_kernel.ops.gemm._hipblaslt.tuning import (
            on_hipblaslt_replay_change,
        )
        from tokenspeed_kernel.registry import KernelRegistry

        # Replay can change after the first MM. Drop cached winners and
        # misses before selecting again with the new tuned solutions.
        on_hipblaslt_replay_change(lambda: KernelRegistry.get().clear_cache())

    def _bf16_decode_gfx1151(m: int, n: int, k: int) -> bool:
        return m in (1, 2) and k == 2048 and n in (12352, 248320)

    def _prefer_bf16_decode_gfx1151(m: int, n: int, k: int) -> bool:
        return _bf16_decode_gfx1151(m, n, k) and not hipblaslt_replays_tuned_mm(m, n, k)

    @register_kernel(
        "gemm",
        "mm",
        name="gluon_mm_bf16_decode_gfx1151",
        solution="gluon",
        capability=_GFX1151,
        signatures=_DENSE16_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits={
            "mnk_problem_filter": frozenset({_prefer_bf16_decode_gfx1151}),
            "a_contiguous": frozenset({True}),
            "b_contiguous": frozenset({True}),
            "b_layout": frozenset({"NK"}),
            "has_alpha": frozenset({False}),
            "operands_aligned_32": frozenset({True}),
            "out_aligned_32": frozenset({True}),
            "out_contiguous": frozenset({True}),
            "out_dtype": frozenset({torch.bfloat16}),
        },
    )
    def gluon_mm_bf16_decode_gfx1151(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scales: torch.Tensor | None,
        B_scales: torch.Tensor | None,
        out_dtype: torch.dtype,
        *,
        alpha: torch.Tensor | None,
        block_size: list[int] | None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the RDNA 3.5 projection only for measured small decode shapes."""
        _validate_dense16_mm_arguments(A_scales, B_scales, block_size)
        if (
            not _GFX1151.satisfied_by(current_platform())
            or not _bf16_decode_gfx1151(A.shape[0], B.shape[0], A.shape[1])
            or alpha is not None
            or out_dtype != torch.bfloat16
        ):
            raise ValueError("Unsupported gfx1151 BF16 decode problem")
        from tokenspeed_kernel_amd.ops.gfx1151.gemm import (
            launch_gluon_mm_bf16_decode_gfx1151,
        )

        return launch_gluon_mm_bf16_decode_gfx1151(A, B, out)

    @register_kernel(
        "gemm",
        "mm",
        name="gluon_mm_bf16_fp32_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        features={"batch_invariant"},
        signatures={
            format_signature(
                a=dense_tensor_format(torch.bfloat16),
                b=dense_tensor_format(torch.bfloat16),
            )
        },
        traits={
            "mnk_problem_filter": frozenset({_supports_mm_bf16_fp32}),
            "a_inner_stride_one": frozenset({True}),
            "b_inner_stride_one": frozenset({True}),
            "b_layout": frozenset({"NK"}),
            "out_dtype": frozenset({torch.float32}),
        },
        priority=Priority.SPECIALIZED,
    )
    def gluon_mm_bf16_fp32_gfx950(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scales: torch.Tensor | None,
        B_scales: torch.Tensor | None,
        out_dtype: torch.dtype,
        *,
        alpha: torch.Tensor | None,
        block_size: list[int] | None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dispatch measured BF16-to-FP32 projections without model-side policy."""
        _validate_dense16_mm_arguments(A_scales, B_scales, block_size)
        if out_dtype != torch.float32:
            raise ValueError("BF16 projection requires FP32 output")
        counters = zeroed_state(
            _mm_bf16_fp32_counters(A.shape[0], B.shape[0], A.shape[1]),
            dtype=torch.int32,
            device=A.device,
        )
        output = _mm_bf16_fp32_impl(A, B, out, counters=counters)
        if alpha is not None:
            output.mul_(alpha.float())
        return output

    @register_kernel(
        "gemm",
        "mm",
        name="gluon_mm_a16w16_prefill_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=_DENSE16_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits={
            "mnk_problem_filter": frozenset({_supports_mm_a16w16_prefill}),
            "a_inner_stride_one": frozenset({True}),
            "b_inner_stride_one": frozenset({True}),
            "out_dtype": frozenset({torch.bfloat16}),
        },
    )
    def gluon_mm_a16w16_prefill_gfx950(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scales: torch.Tensor | None,
        B_scales: torch.Tensor | None,
        out_dtype: torch.dtype,
        *,
        alpha: torch.Tensor | None,
        block_size: list[int] | None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dispatch measured Kimi K3 projection prefills to the large-M kernel."""
        _validate_dense16_mm_arguments(A_scales, B_scales, block_size)
        output = _mm_a16w16_prefill_impl(A, B, out_dtype, alpha=alpha, out=out)
        if output is None:
            raise RuntimeError("registered gfx950 prefill shape was rejected")
        return output

    @register_kernel(
        "gemm",
        "mv",
        name="gluon_mm_a16w16_decode_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=frozenset(
            {
                format_signature(
                    x=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={"mnk_problem_filter": frozenset({_supports_mm_a16w16_decode})},
    )
    def gluon_mm_a16w16_decode_gfx950(
        x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``x @ weight.T`` for the measured K3 decode shapes (M >= 2).

        Args:
            x: ``[M, K]`` contiguous bf16 activation.
            weight: ``[N, K]`` contiguous bf16 weight.
            out: optional ``[M, N]`` destination.

        Returns:
            ``[M, N]`` output in ``x``'s dtype.
        """
        counters = zeroed_state(
            _mm_a16w16_decode_counters(x.shape[0], weight.shape[0], x.shape[1]),
            dtype=torch.int32,
            device=x.device,
        )
        return _mm_a16w16_decode_impl(
            x,
            weight,
            x.dtype,
            counters=counters,
            out=out,
            warm_variants=is_warming_up(),
        )

    @register_kernel(
        "gemm",
        "mv",
        name="gluon_mm_a16w16_skinny_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=frozenset(
            {
                format_signature(
                    x=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "mnk_problem_filter": frozenset({_supports_mm_a16w16_skinny}),
            "operands_aligned_16": frozenset({True}),
            "out_aligned_16": frozenset({True}),
        },
    )
    def gluon_mm_a16w16_skinny_gfx950(
        x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``x @ weight.T`` for the skinny GEMM's measured shapes and rows.

        A row's bits do not depend on the other rows of the batch.

        Args:
            x: ``[M, K]`` contiguous bf16 activation, 16-byte aligned.
            weight: ``[N, K]`` contiguous bf16 weight, 16-byte aligned.
            out: optional ``[M, N]`` destination, contiguous and 16-byte
                aligned.

        Returns:
            ``[M, N]`` output in ``x``'s dtype.
        """
        return _mm_a16w16_skinny_impl(x, weight, out=out)

    @register_kernel(
        "gemm",
        "mv",
        name="gluon_mm_a16w16_pipelined_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=frozenset(
            {
                format_signature(
                    x=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        # Ahead of the split-K decode GEMM, behind the GEMVs: its measured
        # rows start where theirs end.
        priority=Priority.SPECIALIZED + 1,
        traits={
            "mnk_problem_filter": frozenset({_supports_mm_a16w16_pipelined}),
            "operands_aligned_16": frozenset({True}),
            "out_aligned_16": frozenset({True}),
        },
    )
    def gluon_mm_a16w16_pipelined_gfx950(
        x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``x @ weight.T`` in one whole-K tiled launch on measured shapes.

        A row's bits do not depend on the other rows of the batch.

        Args:
            x: ``[M, K]`` contiguous bf16 activation, 16-byte aligned.
            weight: ``[N, K]`` contiguous bf16 weight, 16-byte aligned.
            out: optional ``[M, N]`` destination, contiguous and 16-byte
                aligned.

        Returns:
            ``[M, N]`` output in ``x``'s dtype.
        """
        return _mm_a16w16_pipelined_impl(x, weight, out=out)

    @register_kernel(
        "gemm",
        "dsv4_linear_fp32",
        name="gluon_dsv4_linear_fp32_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=frozenset(
            {
                format_signature(
                    hidden_states=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            # Shapes with measured decode GEMM configs.
            "n": frozenset({128, 384}),
            "k": frozenset({5120}),
            "has_tokens": frozenset({True}),
            "hidden_inner_stride_one": frozenset({True}),
            "hidden_rank": frozenset({2}),
            "weight_contiguous": frozenset({True}),
        },
    )
    def gluon_dsv4_linear_fp32_gfx950(
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        enable_pdl: bool,
    ) -> torch.Tensor:
        """FP32 hidden_states @ weight.T for the measured decode row buckets.

        Fall back to hipBLASLt for other row counts. Startup kernel warmup
        compiles every bucket's FP32 binary on any call, as
        :func:`warm_gluon_mm_a16w16_decode` does for BF16 outputs, so a row
        count it did not run compiles nothing while serving.
        """
        if enable_pdl:
            raise ValueError("gfx950 DSV4 FP32 linear does not support PDL")
        m, n, k = hidden_states.shape[0], weight.shape[0], weight.shape[1]
        if is_warming_up() and not torch.cuda.is_current_stream_capturing():
            _compile_mm_a16w16_decode(weight.detach(), torch.float32)
        if not hidden_states.is_contiguous() or not _supports_mm_a16w16_decode(m, n, k):
            return torch.mm(hidden_states, weight.t(), out_dtype=torch.float32)
        counters = zeroed_state(
            _mm_a16w16_decode_counters(m, n, k),
            dtype=torch.int32,
            device=hidden_states.device,
        )
        return _mm_a16w16_decode_impl(
            hidden_states, weight, torch.float32, counters=counters
        )

    @register_kernel(
        "gemm",
        "grouped_bf16_projection",
        name="gluon_grouped_bf16_projection_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=frozenset(
            {
                format_signature(
                    x=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            # Shapes with measured grouped decode GEMM configs (V4.1 wo_a TP4).
            "batch": frozenset({2}),
            "n": frozenset({1024}),
            "k": frozenset({4096}),
            "a_inner_stride_one": frozenset({True}),
            "b_contiguous": frozenset({True}),
            "is_cuda": frozenset({True}),
        },
    )
    def gluon_grouped_bf16_projection_gfx950(
        x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | None
    ) -> torch.Tensor:
        """One-launch grouped decode GEMM writing [tokens, groups, rows] directly.

        Fall back to torch.einsum for row counts without a measured config.
        """
        m, g, k = x.shape
        n = weight.shape[1]
        if not _supports_grouped_decode(m, g, n, k):
            result = torch.einsum("tgd,grd->tgr", x, weight)
            return result if out is None else out.copy_(result)
        counters = zeroed_state(
            _grouped_decode_counters(m, g, n, k), dtype=torch.int32, device=x.device
        )
        return _grouped_decode_impl(
            x, weight, counters=counters, quantize=False, out=out
        )

    @register_kernel(
        "gemm",
        "grouped_bf16_projection_fp8",
        name="gluon_grouped_bf16_projection_fp8_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=frozenset(
            {
                format_signature(
                    x=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "batch": frozenset({2}),
            "n": frozenset({1024}),
            "k": frozenset({4096}),
            "a_inner_stride_one": frozenset({True}),
            "b_contiguous": frozenset({True}),
            "is_cuda": frozenset({True}),
        },
    )
    def gluon_grouped_bf16_projection_fp8_gfx950(
        x: torch.Tensor, weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Grouped decode GEMM with a group-32 FP8 quantizing epilogue."""
        m, g, k = x.shape
        n = weight.shape[1]
        if not _supports_grouped_decode(m, g, n, k):
            projected = torch.einsum("tgd,grd->tgr", x, weight).flatten(1)
            return quantize_fp8(
                projected,
                granularity="token_group",
                group_size=32,
                scale_encoding="ue8m0",
                enable_pdl=False,
                override=None,
                solution=None,
            )
        counters = zeroed_state(
            _grouped_decode_counters(m, g, n, k), dtype=torch.int32, device=x.device
        )
        return _grouped_decode_impl(x, weight, counters=counters, quantize=True)

    def _supports_grouped_mxfp8_quant_problem(m: int, batch: int, n: int, k: int):
        return _supports_grouped_mxfp8_quant(m, batch, n, k)

    @register_kernel(
        "gemm",
        "grouped_mxfp8_projection_fp8",
        name="gluon_grouped_mxfp8_projection_fp8_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=frozenset(
            {
                format_signature(
                    x=dense_tensor_format(torch.float8_e4m3fn),
                    weight=dense_tensor_format(torch.float8_e4m3fn),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            # Shapes with measured configs (V4.1 wo_a TP4).
            "batch": frozenset({2}),
            "n": frozenset({1024}),
            "k": frozenset({4096}),
            "problem_filter": frozenset(
                {
                    traits_problem_filter(
                        _supports_grouped_mxfp8_quant_problem, "m", "batch", "n", "k"
                    )
                }
            ),
        },
    )
    def gluon_grouped_mxfp8_projection_fp8_gfx950(
        x: torch.Tensor,
        x_scales: torch.Tensor,
        weight: torch.Tensor,
        weight_scales: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Grouped decode MXFP8 GEMM with a group-32 FP8 quantizing epilogue.

        Args:
            x: E4M3 ``[M, G, K]`` activation codes.
            x_scales: uint8 UE8M0 ``[M, G * K / 32]`` scales.
            weight: Preshuffled E4M3 ``[G * N, K]`` weight.
            weight_scales: uint8 UE8M0 ``[G * N, K / 32]`` scales.

        Returns:
            E4M3 codes ``[M, G * N]`` and uint8 UE8M0 scales ``[M, G * N / 32]``.
        """
        m, g, k = x.shape
        n = weight.shape[0] // g
        counters = zeroed_state(
            max(1, _grouped_mxfp8_quant_counters(m, g, n, k)),
            dtype=torch.int32,
            device=x.device,
        )
        return _grouped_mxfp8_quant_impl(x, x_scales, weight, weight_scales, counters)

    @register_kernel(
        "gemm",
        "mxfp8_swiglu_fp8",
        name="gluon_mm_mxfp8_decode_swiglu_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=frozenset(
            {
                format_signature(
                    x=dense_tensor_format(torch.float8_e4m3fn),
                    weight=dense_tensor_format(torch.float8_e4m3fn),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            # Shapes with measured SwiGLU-epilogue configs (V4.1 shared expert, TP4).
            "n": frozenset({1152}),
            "k": frozenset({5120}),
        },
    )
    def gluon_mm_mxfp8_decode_swiglu_gfx950(
        x: torch.Tensor,
        x_scales: torch.Tensor,
        weight: torch.Tensor,
        weight_scales: torch.Tensor,
        swiglu_limit: float | None,
        decode_weight: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Decode MXFP8 gate/up GEMM with the SwiGLU + group-32 FP8 epilogue.

        Args:
            x: E4M3 activation codes ``[M, K]``.
            x_scales: uint8 UE8M0 activation scales ``[M, K / 32]``.
            weight: E4M3 ``[gate | up]`` weight ``[2 I, K]``.
            weight_scales: uint8 UE8M0 weight scales ``[2 I, K / 32]``.
            swiglu_limit: Optional SwiGLU limit (gate at most it, up within it).
            decode_weight: Optional ``prepare_mxfp8_decode_weight`` of
                ``weight``, read where a preshuffled config serves the rows.

        Returns:
            E4M3 codes ``[M, I]`` and uint8 UE8M0 scales ``[M, I / 32]`` of
            ``silu(gate) * up``, or None for row counts without a measured
            config.
        """
        m, k = x.shape
        n = weight.shape[0]
        if not _supports_mxfp8_swiglu(m, n, k):
            return None
        counters = zeroed_state(
            max(1, _mxfp8_swiglu_counters(m, n, k)), dtype=torch.int32, device=x.device
        )
        return _mxfp8_swiglu_impl(
            x, weight, x_scales, weight_scales, swiglu_limit, counters, decode_weight
        )

    def _gemv_a16w16_filter(m: int, n: int, k: int) -> bool:
        # A row-CTA tile measured for this power-of-two row bucket is finer
        # than the GEMV's 2-4 and 5-16 buckets and keeps those rows.
        if m > 1 and _supports_rowcta_bf16_gemv(m, n, k):
            return False
        # Rows a tuned default beats stay with the GEMV unless this process
        # replays that tuned solution (its software stack has a section).
        return _supports_gemv_a16w16(m, n, k) and _prefers_gemv_a16w16(
            m, n, k, default_is_tuned=hipblaslt_replays_tuned_mm
        )

    # Ranked above the decode GEMM: the GEMV's measured buckets are the
    # shapes where it beat the default selection.
    @register_kernel(
        "gemm",
        "mv",
        name="gluon_gemv_a16w16_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=frozenset(
            {
                format_signature(
                    x=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        # Above gluon_rowcta_bf16_gemv_gfx950, which takes any single row:
        # this kernel claims only the shapes where it measured faster.
        priority=Priority.SPECIALIZED + 2,
        # The activations' row stride is a runtime argument: mm and mv hand
        # it row-strided views (column slices of a wider projection).
        traits={
            "mnk_problem_filter": frozenset({_gemv_a16w16_filter}),
            "x_row_strided": frozenset({True}),
        },
    )
    def gluon_gemv_a16w16_gfx950(
        x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``x @ weight.T`` for decode batches (M <= 64), one program per CU.

        Selection takes it only for the shapes and row buckets where it
        measured faster than the default; a direct call serves any supported
        shape.

        Args:
            x: ``[M, K]`` fp16/bf16 activation with unit inner stride (rows
                any number of elements apart).
            weight: Contiguous ``[N, K]`` weight in ``x``'s dtype.
            out: Optional ``[M, N]`` row-major destination.

        Returns:
            ``[M, N]`` output in ``x``'s dtype.
        """
        if out is None:
            out = x.new_empty((x.shape[0], weight.shape[0]))
        return _gemv_a16w16_impl(x, weight, out)

    def _gated_norm_gemv_a16w16_filter(m: int, n: int, k: int) -> bool:
        # Heads are 128 wide, so K fixes the head count.
        return _supports_gated_norm_gemv(m, n, k, k // 128, 128)

    @register_kernel(
        "gemm",
        "mv_rmsnorm_gated_sigmoid",
        name="gluon_gated_norm_gemv_a16w16_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=frozenset(
            {
                format_signature(
                    x=dense_tensor_format(torch.bfloat16),
                    gate=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "mnk_problem_filter": frozenset({_gated_norm_gemv_a16w16_filter}),
            "head_dim": frozenset({128}),
        },
    )
    def gluon_gated_norm_gemv_a16w16_gfx950(
        x: torch.Tensor,
        gate: torch.Tensor,
        norm_weight: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        """Dispatch gated decode rows to the gfx950 MFMA GEMV."""
        return _gated_norm_gemv_a16w16_impl(x, gate, norm_weight, weight, out, eps)

    def _gate_gemv_gated_norm_filter(m: int, n: int, k: int) -> bool:
        # Heads are 128 wide; the GEMV's tiling follows the CU count.
        cus = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        return _supports_gate_gemv_gated_norm(m, n, k, 128, cus)

    @register_kernel(
        "gemm",
        "mv_gate_rmsnorm_gated_sigmoid",
        name="gluon_gate_gemv_gated_norm_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=frozenset(
            {
                format_signature(
                    x=dense_tensor_format(torch.bfloat16),
                    gate_input=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "mnk_problem_filter": frozenset({_gate_gemv_gated_norm_filter}),
            "head_dim": frozenset({128}),
        },
    )
    def gluon_gate_gemv_gated_norm_gfx950(
        x: torch.Tensor,
        gate_input: torch.Tensor,
        weight: torch.Tensor,
        norm_weight: torch.Tensor,
        out: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        """Dispatch decode rows whose gate is the gfx950 MFMA GEMV."""
        return _gate_gemv_gated_norm_impl(x, gate_input, weight, norm_weight, out, eps)

    def _rmsnorm_gemv_a16w16_filter(m: int, n: int, k: int) -> bool:
        return _prefers_rmsnorm_gemv(m, n, k) and _supports_rmsnorm_gemv(m, n, k)

    @register_kernel(
        "gemm",
        "mv_rmsnorm",
        name="gluon_rmsnorm_gemv_a16w16_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=frozenset(
            {
                format_signature(
                    x=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={"mnk_problem_filter": frozenset({_rmsnorm_gemv_a16w16_filter})},
    )
    def gluon_rmsnorm_gemv_a16w16_gfx950(
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor,
        x_norm: torch.Tensor,
        eps: float,
        kv: torch.Tensor | None = None,
        kv_norm_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dispatch normalized decode rows to the gfx950 MFMA GEMV."""
        return _rmsnorm_gemv_a16w16_impl(
            x, norm_weight, weight, out, x_norm, eps, kv, kv_norm_weight
        )

    def _mv_fp8_weight_filter(m: int, n: int, k: int) -> bool:
        return _supports_gemv_a16w8(m, n, k) and (
            m <= MV_FP8_WEIGHT_MAX_M or _has_wide_gemv_a16w8(n, k)
        )

    @register_kernel(
        "gemm",
        "mv_fp8_weight",
        name="gluon_gemv_a16w8_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=MV_FP8_WEIGHT_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits={"mnk_problem_filter": frozenset({_mv_fp8_weight_filter})},
        features=frozenset({"wide_rows"}),
    )
    def gluon_gemv_a16w8_gfx950(
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """``out = (x @ weight.T) * weight_scale`` with an E4M3 weight and one
        FP32 scale per weight row; 8-32 rows measured 1.1-1.5x faster than the
        BF16 GEMVs on 8192-hidden decode shapes (MI355X). Wide tiles also
        serve 33-128 rows in one launch when each tile fits the buffer offsets."""
        if is_warming_up() and _has_wide_gemv_a16w8(*weight.shape):
            # Every row bucket through 128 rows, so no row count compiles in a
            # graph capture or while serving. Warming allocates a dummy weight
            # of the shape, so only these measured shapes warm here, not, say,
            # an FP8 LM head.
            _warm_gemv_a16w8(*weight.shape, _A16W8_MAX_M, x.dtype, x.device)
        return _gemv_a16w8_impl(x, weight, weight_scale, out)

    def _mm_fp8_channel_gemv_filter(m: int, n: int, k: int) -> bool:
        return _supports_gemv_a16w8(m, n, k) and _prefers_gemv_a16w8(m, n, k)

    def _gemv_a16w8_max_m(n: int, k: int) -> int:
        """Most rows _mm_fp8_channel_gemv_filter admits for an [n, k] weight."""
        return max(
            m
            for m in range(1, _A16W8_MAX_M + 1)
            if _mm_fp8_channel_gemv_filter(m, n, k)
        )

    @register_kernel(
        "gemm",
        "mm",
        name="gluon_mm_fp8_channel_gemv_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=format_signatures(
            ("a", "b"), "scaled-fp8", {_FP8_DTYPE}, scale=_FP8_CHANNEL_SCALE
        ),
        traits={
            # Only for 16-bit rows mm would quantize per token: the kernel
            # reads them itself (feature a16_activations).
            "a_online_fp8": frozenset({True}),
            "b_scales_per_channel": frozenset({True}),
            "b_scales_contiguous": frozenset({True}),
            "b_layout": frozenset({"KN"}),
            "b_t_contiguous": frozenset({True}),
            "out_inner_stride_one": frozenset({True}),
            "has_alpha": frozenset({False}),
            "mnk_problem_filter": frozenset({_mm_fp8_channel_gemv_filter}),
        },
        features=frozenset({"a16_activations"}),
        # Above the skinny FP8 GEMM: within its measured rows this GEMV skips
        # the token quantizer launch as well.
        priority=Priority.SPECIALIZED + 1,
    )
    def gluon_mm_fp8_channel_gemv_gfx950(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scales: torch.Tensor | None,
        B_scales: torch.Tensor,
        out_dtype: torch.dtype,
        *,
        alpha: torch.Tensor | None = None,
        block_size: list[int] | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode rows of a per-channel FP8 linear through the FP8-weight GEMV.

        Selected under ``mm(quant="fp8")`` for 16-bit rows mm would quantize
        per token; the rows stay 16-bit instead (the weight read sets the
        time, so rounding them buys nothing), and the only roundings past
        the weight's are the FP32 sums' and the output's.

        Args:
            A: ``[M, K]`` BF16/FP16 activations (not quantized).
            B: ``[K, N]`` E4M3 weight, a transposed contiguous ``[N, K]``.
            A_scales: Must be None.
            B_scales: FP32 per-output-channel scales, ``[N]`` or ``[N, 1]``.
            out_dtype: Must be ``A``'s dtype.
            alpha: Must be None.
            block_size: Must be None.
            out: Optional ``[M, N]`` output with a unit inner stride.

        Returns:
            ``[M, N]`` ``(A @ B) * B_scales^T`` in ``A``'s dtype.
        """
        if A_scales is not None or alpha is not None or block_size is not None:
            raise ValueError(
                "the FP8-weight GEMV takes 16-bit rows without A_scales, alpha "
                "or block_size"
            )
        if out_dtype != A.dtype:
            raise ValueError(
                f"the FP8-weight GEMV writes {A.dtype} rows, not {out_dtype}"
            )
        weight = B.t()
        if is_warming_up():
            # Every row bucket the filter admits, so no row count compiles
            # in a graph capture or while serving.
            _warm_gemv_a16w8(
                weight.shape[0],
                weight.shape[1],
                _gemv_a16w8_max_m(weight.shape[0], weight.shape[1]),
                A.dtype,
                A.device,
            )
        if out is None:
            out = A.new_empty((A.shape[0], weight.shape[0]))
        return _gemv_a16w8_impl(
            A if A.stride(-1) == 1 else A.contiguous(),
            weight,
            B_scales.reshape(-1),
            out,
        )

    @register_kernel(
        "gemm",
        "bmm",
        name="gluon_bmm_a16w16_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=_DENSE16_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits={
            "batch": frozenset({12, 16}),
            "m": frozenset({1}),
            "n": frozenset({512}),
            "k": frozenset({128}),
            "a_inner_stride_one": frozenset({True}),
            "b_n_stride_one": frozenset({True}),
            "out_dtype": frozenset({torch.bfloat16}),
            "out_inner_stride_one": frozenset({True}),
        },
    )
    def gluon_bmm_a16w16_gfx950(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scales: torch.Tensor | None,
        B_scales: torch.Tensor | None,
        out_dtype: torch.dtype,
        *,
        alpha: torch.Tensor | None = None,
        block_size: list[int] | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if A_scales is not None or B_scales is not None:
            raise ValueError("dense16 Gluon BMM does not accept quantization scales")
        if block_size is not None:
            raise ValueError("dense16 Gluon BMM does not accept block_size")

        output = _bmm_a16w16_impl(A, B, out_dtype, alpha=alpha, out=out)
        if output is not None:
            return output
        return _torch_bmm_a16w16(A, B, out_dtype, alpha=alpha, out=out)

    @register_kernel(
        "gemm",
        "bmm",
        name="gluon_grouped_bmm_a16w16_decode_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=_DENSE16_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits={
            # Absorbed MLA q/v projections, K-major w_kc / w_vc; others use
            # torch.bmm: 12 heads of 128-wide q_nope (Kimi K3) and 16 heads
            # of 256-wide q_nope (GLM-5.3-Flash TP4) against a 512 latent.
            "batch": frozenset({12, 16}),
            "m": frozenset(range(1, 65)),
            "n": frozenset({128, 512}),
            "k": frozenset({128, 256, 512}),
            "a_inner_stride_one": frozenset({True}),
            "b_n_stride_one": frozenset({False}),
            "out_dtype": frozenset({torch.bfloat16}),
            "out_inner_stride_one": frozenset({True}),
        },
    )
    def gluon_grouped_bmm_a16w16_decode_gfx950(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scales: torch.Tensor | None,
        B_scales: torch.Tensor | None,
        out_dtype: torch.dtype,
        *,
        alpha: torch.Tensor | None = None,
        block_size: list[int] | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``A @ B.T`` per batch entry as one grouped decode GEMM over the batch.

        Fall back to torch.bmm for operands the grouped launch cannot take.
        """
        if A_scales is not None or B_scales is not None:
            raise ValueError("dense16 Gluon BMM does not accept quantization scales")
        if block_size is not None:
            raise ValueError("dense16 Gluon BMM does not accept block_size")

        x = A.transpose(0, 1)
        batch, m, k = A.shape
        n = B.shape[1]
        if (
            alpha is not None
            or A.dtype != out_dtype
            or B.dtype != A.dtype
            or (out is not None and out.dtype != out_dtype)
            or not B.is_contiguous()
            or x.stride(0) % 8
            or x.stride(1) % 8
            or x.data_ptr() % 16
            or not _supports_grouped_decode(m, batch, n, k)
        ):
            return _torch_bmm_a16w16(A, B, out_dtype, alpha=alpha, out=out)
        if is_warming_up() and not torch.cuda.is_current_stream_capturing():
            # The other row buckets' binaries, so a row count the startup
            # forward did not run compiles nothing while serving.
            _compile_grouped_decode(
                x, B, False, out=None if out is None else out.transpose(0, 1)
            )
        counters = zeroed_state(
            _grouped_decode_counters(m, batch, n, k), dtype=torch.int32, device=A.device
        )
        result = _grouped_decode_impl(
            x,
            B,
            counters=counters,
            quantize=False,
            out=None if out is None else out.transpose(0, 1),
        )
        return result.transpose(0, 1) if out is None else out

    def _torch_bmm_a16w16(
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype: torch.dtype,
        *,
        alpha: torch.Tensor | None,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        weight = B.transpose(1, 2)
        if out is not None and out_dtype == A.dtype:
            output = torch.bmm(A, weight, out=out)
        else:
            output = torch.bmm(A, weight)
            if output.dtype != out_dtype:
                output = output.to(out_dtype)
            if out is not None:
                out.copy_(output)
                output = out
        if alpha is not None:
            output.mul_(alpha.to(device=output.device, dtype=output.dtype))
        return output

else:

    def gluon_mm_a16w16_prefill_gfx950(**kwargs):
        raise ImportError(
            "gluon_mm_a16w16_prefill_gfx950 requires tokenspeed-kernel-amd"
        )


# ===-----------------------------------------------------------------------===#
# MXFP8: Gluon (AMD gfx950)
# ===-----------------------------------------------------------------------===#

_mxfp8_decode_warming_up = ContextVar("mxfp8_decode_warming_up", default=False)


@contextmanager
def mxfp8_decode_warmup():
    """Use temporary scratch for the MXFP8 decode launches in this scope."""
    token = _mxfp8_decode_warming_up.set(True)
    try:
        yield
    finally:
        _mxfp8_decode_warming_up.reset(token)


if platform.is_amd:
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.blockscale_decode import (
        SwiGLU as _SwiGLU,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.blockscale_decode import (
        launch_gluon_swiglu_mm_fp8_blockscale_decode_gfx950 as _swiglu_mm_fp8_blockscale_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.blockscale_decode import (
        supports_gluon_swiglu_mm_fp8_blockscale_decode_gfx950 as _supports_swiglu_mm_fp8_blockscale,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.blockscale_decode import (
        warm_gluon_swiglu_mm_fp8_blockscale_decode_gfx950 as _warm_swiglu_mm_fp8_blockscale,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
        gluon_mm_mxfp8_decode_num_counters_gfx950 as _mm_mxfp8_decode_counters,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
        gluon_mm_mxfp8_decode_partial_scratch_gfx950 as _mm_mxfp8_decode_partial_scratch,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
        launch_gluon_mm_mxfp8_decode_gfx950 as _mm_mxfp8_decode_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm import (
        is_fp32_blockscale_decode_problem as _is_fp32_blockscale_decode_problem,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm import (
        is_mxfp8_decode_problem as _is_mxfp8_decode_problem,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm import (
        is_mxfp8_prefill_problem as _is_mxfp8_prefill_problem,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm import (
        launch_gluon_mm_fp8_blockscale_gfx950 as _mm_fp8_blockscale_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm import (
        launch_gluon_mm_mxfp8_gfx950 as _mm_mxfp8_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm import (
        mxfp8_decode_warmup_rows_gfx950 as _mxfp8_decode_warmup_rows,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm import (
        quantizes_gluon_mm_fp8_blockscale_gfx950 as _fp8_blockscale_quantizes,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm import (
        supports_mxfp8_gemm_shape as _supports_mxfp8_gemm_shape,
    )

    _MXFP8_SIGNATURES = frozenset(
        {
            format_signature(
                a=tensor_format("mxfp8", torch.float8_e4m3fn, scale=_MXFP8_UE8M0_SCALE),
                b=tensor_format("mxfp8", torch.float8_e4m3fn, scale=_MXFP8_UE8M0_SCALE),
            )
        }
    )
    _FP32_BLOCK_SIGNATURES = frozenset(
        {
            format_signature(
                a=tensor_format("mxfp8", _FP8_DTYPE, scale=_FP8_BLOCK_SCALE),
                b=tensor_format("mxfp8", _FP8_DTYPE, scale=_FP8_BLOCK_SCALE),
            )
        }
    )

    def _is_fp32_blockscale_problem(m: int, n: int, k: int) -> bool:
        return _supports_mxfp8_gemm_shape(
            m, n, k
        ) or _is_fp32_blockscale_decode_problem(m, n, k)

    @register_kernel(
        "gemm",
        "mm",
        name="gluon_mm_mxfp8_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=_MXFP8_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits={
            "mnk_problem_filter": frozenset({_is_mxfp8_prefill_problem}),
            "a_inner_stride_one": frozenset({True}),
            "b_inner_stride_one": frozenset({True}),
            "block_scale_layout": frozenset({"canonical"}),
            # GEMM format signatures currently describe input roles only.
            "out_dtype": frozenset({torch.bfloat16, torch.float16}),
        },
    )
    def gluon_mm_mxfp8_gfx950(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scales: torch.Tensor | None,
        B_scales: torch.Tensor | None,
        out_dtype: torch.dtype,
        *,
        alpha: torch.Tensor | None,
        block_size: list[int] | None,
        out: torch.Tensor | None = None,
        shuffled_B_scales: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dispatch the canonical true-MXFP8 layout to the gfx950 kernel."""
        if A_scales is None or B_scales is None:
            raise ValueError("gfx950 MXFP8 GEMM requires both scale tensors")
        if block_size is None:
            raise ValueError("gfx950 MXFP8 GEMM requires block_size")
        return _mm_mxfp8_impl(
            A,
            B,
            A_scales,
            B_scales,
            out_dtype,
            alpha=alpha,
            block_size=block_size,
            out=out,
            shuffled_B_scales=shuffled_B_scales,
        )

    @register_kernel(
        "gemm",
        "mm",
        name="gluon_mm_fp8_blockscale_gfx950",
        solution="gluon",
        # Takes BF16 activations without scales and quantizes them itself
        # (mm then skips its own activation quantization).
        features=frozenset({"a16_activations"}),
        capability=_GFX950_CAPABILITY,
        signatures=_FP32_BLOCK_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits={
            "mnk_problem_filter": frozenset({_is_fp32_blockscale_problem}),
            "a_inner_stride_one": frozenset({True}),
            "b_inner_stride_one": frozenset({True}),
            "block_scale_layout": frozenset({"canonical"}),
            "out_dtype": frozenset({torch.bfloat16}),
            "out_inner_stride_one": frozenset({True}),
        },
    )
    def gluon_mm_fp8_blockscale_gfx950(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scales: torch.Tensor | None,
        B_scales: torch.Tensor | None,
        out_dtype: torch.dtype,
        *,
        alpha: torch.Tensor | None,
        block_size: list[int] | None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Multiply canonical E4M3 matrices with exact FP32 K128 block scales.

        ``A`` may also be BF16 without ``A_scales``. Decode-sized shapes for
        which the block-scale decode kernel measured faster that way pass it
        through, and the kernel quantizes it while it streams the weight;
        others are quantized here first (``quantize_fp8`` token groups of
        128), which is what mm does for a kernel without this feature.
        """
        if (
            A_scales is None
            and A.dtype == torch.bfloat16
            and block_size is not None
            and list(block_size) == [128, 128]
            and not _fp8_blockscale_quantizes(A, B)
        ):
            A, A_scales = quantize_fp8(
                A,
                granularity="token_group",
                group_size=block_size[1],
                scale_encoding="float32",
                solution="triton",
            )
        return _mm_fp8_blockscale_impl(
            A,
            B,
            A_scales,
            B_scales,
            out_dtype,
            alpha=alpha,
            block_size=block_size,
            out=out,
            allocate_zeroed=zeroed_state,
            warm_variants=is_warming_up(),
        )

    @register_kernel(
        "gemm",
        "swiglu_mm_fp8_blockscale",
        name="gluon_swiglu_mm_fp8_blockscale_decode_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=frozenset(
            {
                format_signature(
                    gate_up=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(_FP8_DTYPE),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            # Where the block-scale decode GEMM quantizes BF16 rows itself.
            "mnk_problem_filter": frozenset({_supports_swiglu_mm_fp8_blockscale}),
            "inputs_aligned": frozenset({True}),
        },
    )
    def gluon_swiglu_mm_fp8_blockscale_decode_gfx950(
        gate_up: torch.Tensor,
        weight: torch.Tensor,
        weight_scales: torch.Tensor,
        swiglu_limit: float | None,
        *,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        """``silu_and_mul(gate_up) @ weight.T`` in the block-scale decode
        GEMM, which applies the SwiGLU to its BF16 activation rows before
        quantizing them (bitwise the separate kernels).

        Args:
            gate_up: BF16 ``[M, 2K]`` rows, the gate's K columns then the up's.
            weight: E4M3 ``[N, K]`` weight.
            weight_scales: Its FP32 ``[ceil(N/128), K/128]`` block scales.
            swiglu_limit: Optional SwiGLU limit (gate at most it, up within it).
            out: Optional BF16 ``[M, N]`` destination with unit inner stride.

        Returns:
            BF16 ``[M, N]``; ``out`` when provided.
        """
        activation = _SwiGLU(swiglu_limit)
        if is_warming_up():
            # Startup reaches a few row counts; serving reaches every bucket.
            _warm_swiglu_mm_fp8_blockscale(weight, weight_scales, activation)
        return _swiglu_mm_fp8_blockscale_impl(
            gate_up, weight, weight_scales, activation=activation, out=out
        )

    @register_kernel(
        "gemm",
        "mm",
        name="gluon_mm_mxfp8_decode_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=_MXFP8_SIGNATURES,
        priority=Priority.SPECIALIZED + 1,
        traits={
            "mnk_problem_filter": frozenset({_is_mxfp8_decode_problem}),
            "value_rows_aligned_16": frozenset({True}),
            "a_inner_stride_one": frozenset({True}),
            "a_scales_inner_stride_one": frozenset({True}),
            "b_inner_stride_one": frozenset({True}),
            "b_scales_inner_stride_one": frozenset({True}),
            "block_scale_layout": frozenset({"canonical"}),
            "out_dtype": frozenset({torch.bfloat16, torch.float16}),
            "out_inner_stride_one": frozenset({True}),
        },
    )
    def gluon_mm_mxfp8_decode_gfx950(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scales: torch.Tensor | None,
        B_scales: torch.Tensor | None,
        out_dtype: torch.dtype,
        *,
        alpha: torch.Tensor | None,
        block_size: list[int] | None,
        out: torch.Tensor | None = None,
        B_preshuffled: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dispatch decode-sized true-MXFP8 GEMMs to the gfx950 kernel.

        ``B_preshuffled`` is ``prepare_mxfp8_decode_weight``'s copy of ``B``.
        """
        if A_scales is None or B_scales is None:
            raise ValueError("gfx950 MXFP8 decode GEMM requires both scale tensors")
        if block_size is None:
            raise ValueError("gfx950 MXFP8 decode GEMM requires block_size")
        num_counters = _mm_mxfp8_decode_counters(
            A.shape[0],
            B.shape[0],
            A.shape[1],
            fp32_scales=False,
            preshuffled=B_preshuffled is not None,
        )
        if _mxfp8_decode_warming_up.get():
            counters = torch.zeros((num_counters,), dtype=torch.int32, device=A.device)
            allocate_partials = _temporary_mxfp8_partials
        else:
            counters = zeroed_state(num_counters, dtype=torch.int32, device=A.device)
            allocate_partials = _mm_mxfp8_decode_partial_scratch
        return _mm_mxfp8_decode_impl(
            A,
            B,
            A_scales,
            B_scales,
            out_dtype,
            alpha=alpha,
            block_size=block_size,
            counters=counters,
            out=out,
            B_preshuffled=B_preshuffled,
            allocate_partials=allocate_partials,
        )

else:

    def gluon_mm_mxfp8_gfx950(**kwargs):
        raise ImportError("gluon_mm_mxfp8_gfx950 requires tokenspeed-kernel-amd")

    def gluon_mm_fp8_blockscale_gfx950(**kwargs):
        raise ImportError(
            "gluon_mm_fp8_blockscale_gfx950 requires tokenspeed-kernel-amd"
        )

    def gluon_mm_mxfp8_decode_gfx950(**kwargs):
        raise ImportError("gluon_mm_mxfp8_decode_gfx950 requires tokenspeed-kernel-amd")

    def gluon_swiglu_mm_fp8_blockscale_decode_gfx950(**kwargs):
        raise ImportError(
            "gluon_swiglu_mm_fp8_blockscale_decode_gfx950 requires tokenspeed-kernel-amd"
        )


def _temporary_mxfp8_partials(device: torch.device, numel: int) -> torch.Tensor:
    return torch.empty((numel,), dtype=torch.float32, device=device)


def mxfp8_decode_warmup_rows(weight: torch.Tensor) -> tuple[int, ...]:
    """Return decode launch rows for the [N, K] E4M3 weight in canonical layout."""
    if (
        not platform.is_cdna4
        or not weight.is_cuda
        or weight.stride(1) != 1
        or weight.stride(0) % 16 != 0
        or weight.data_ptr() % 16 != 0
        or resolve_kernel_override("gemm", "mm", None)
        not in (None, "gluon_mm_mxfp8_decode_gfx950")
    ):
        return ()
    return _mxfp8_decode_warmup_rows(*weight.shape)


# ===-----------------------------------------------------------------------===#
# MXFP4 linear with dynamic MXFP4 activations: Gluon (AMD gfx950)
# ===-----------------------------------------------------------------------===#


if platform.is_amd:
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp4 import (
        gluon_mxfp4_linear_num_counters_gfx950 as _mxfp4_linear_counters,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp4 import (
        launch_gluon_mxfp4_linear_gfx950 as _mxfp4_linear_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp4 import (
        launch_gluon_mxfp4_swiglu_linear_gfx950 as _mxfp4_swiglu_linear_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp4 import (
        preshuffle_mxfp4_weight as _preshuffle_mxfp4_weight,
    )

    # Packed E2M1 weight in 16x16 MFMA-tile order (preshuffle_mxfp4_weight).
    MXFP4_LINEAR_MFMA_LAYOUT = "mfma_16x16"
    # The kernels address the weight with 32-bit buffer offsets.
    _MXFP4_LINEAR_MAX_WEIGHT_ELEMENTS = 2**31 - 1

    def prepare_mxfp4_linear_mfma_weight(weight: torch.Tensor) -> torch.Tensor:
        """Reorder a checkpoint ``[N, K/2]`` MXFP4 weight for the gfx950 kernels."""
        return _preshuffle_mxfp4_weight(weight)

    @register_kernel(
        "gemm",
        "mxfp4_linear",
        name="gluon_mxfp4_linear_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=MXFP4_LINEAR_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits={
            "n_align": frozenset({16}),
            "k_align": frozenset({64}),
            "weight_elements_max": frozenset({_MXFP4_LINEAR_MAX_WEIGHT_ELEMENTS}),
            "weight_layout": frozenset({MXFP4_LINEAR_MFMA_LAYOUT}),
        },
    )
    def gluon_mxfp4_linear_gfx950(
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        """``mxfp4(x) @ W.T`` with in-kernel activation quantization."""
        counters = zeroed_state(
            _mxfp4_linear_counters(x.shape[0], weight.shape[0], x.shape[1], False),
            dtype=torch.int32,
            device=x.device,
        )
        return _mxfp4_linear_impl(x, weight, weight_scale, counters=counters, out=out)

    @register_kernel(
        "gemm",
        "mxfp4_swiglu_linear",
        name="gluon_mxfp4_swiglu_linear_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=MXFP4_LINEAR_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits={
            "n_align": frozenset({32}),
            "k_align": frozenset({64}),
            "weight_elements_max": frozenset({_MXFP4_LINEAR_MAX_WEIGHT_ELEMENTS}),
            "weight_layout": frozenset({MXFP4_LINEAR_MFMA_LAYOUT}),
        },
    )
    def gluon_mxfp4_swiglu_linear_gfx950(
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        """``silu(gate) * up`` of ``mxfp4(x) @ W.T`` fused into one GEMM."""
        counters = zeroed_state(
            _mxfp4_linear_counters(x.shape[0], weight.shape[0], x.shape[1], True),
            dtype=torch.int32,
            device=x.device,
        )
        return _mxfp4_swiglu_linear_impl(
            x, weight, weight_scale, counters=counters, out=out
        )

else:
    MXFP4_LINEAR_MFMA_LAYOUT = None

    def prepare_mxfp4_linear_mfma_weight(weight):
        raise ImportError(
            "prepare_mxfp4_linear_mfma_weight requires tokenspeed-kernel-amd"
        )

    def gluon_mxfp4_linear_gfx950(*args, **kwargs):
        raise ImportError("gluon_mxfp4_linear_gfx950 requires tokenspeed-kernel-amd")

    def gluon_mxfp4_swiglu_linear_gfx950(*args, **kwargs):
        raise ImportError(
            "gluon_mxfp4_swiglu_linear_gfx950 requires tokenspeed-kernel-amd"
        )


# ===-----------------------------------------------------------------------===#
# MXFP4 linear and BF16 decode GEMM: Gluon (AMD gfx120x)
# ===-----------------------------------------------------------------------===#


if platform.is_amd:
    from tokenspeed_kernel_amd.ops.gfx120x.gemm import (
        launch_gluon_mm_bf16_decode_gfx120x as _mm_bf16_decode_gfx120x_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx120x.gemm import (
        launch_gluon_mm_mxfp4_decode_gfx120x as _mm_mxfp4_decode_gfx120x_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx120x.gemm.bf16_decode import (
        BLOCK_K as _BF16_DECODE_BLOCK_K,
    )
    from tokenspeed_kernel_amd.ops.gfx120x.gemm.bf16_decode import (
        MAX_ROWS as _BF16_DECODE_MAX_ROWS,
    )

    _GFX120X_CAPABILITY = CapabilityRequirement(
        min_arch_version=ArchVersion(12, 0),
        max_arch_version=ArchVersion(12, 0),
        vendors=frozenset({"amd"}),
    )

    def _mxfp4_linear_gfx120x(
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        if x.shape[0] <= 3 and x.stride(-1) == 1:
            return _mm_mxfp4_decode_gfx120x_impl(x, weight, weight_scale, out=out)
        x_fp4, x_scale = mxfp4_quantize(x)
        return triton_mm_mxfp4(x_fp4, weight, x_scale, weight_scale, x.dtype, out=out)

    @register_kernel(
        "gemm",
        "mxfp4_linear",
        name="gluon_mxfp4_linear_gfx120x",
        solution="gluon",
        capability=_GFX120X_CAPABILITY,
        signatures=MXFP4_LINEAR_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits={"weight_layout": frozenset({MXFP4_LINEAR_LINEAR_LAYOUT})},
    )
    def gluon_mxfp4_linear_gfx120x(
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        """``mxfp4(x) @ W.T``; 1-3 rows run the RDNA4 decode GEMM."""
        return _mxfp4_linear_gfx120x(x, weight, weight_scale, out)

    @register_kernel(
        "gemm",
        "mxfp4_swiglu_linear",
        name="gluon_mxfp4_swiglu_linear_gfx120x",
        solution="gluon",
        capability=_GFX120X_CAPABILITY,
        signatures=MXFP4_LINEAR_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits={"weight_layout": frozenset({MXFP4_LINEAR_LINEAR_LAYOUT})},
    )
    def gluon_mxfp4_swiglu_linear_gfx120x(
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        """``silu(gate) * up`` of ``mxfp4(x) @ W.T``; 1-3 rows run the RDNA4 decode GEMM."""
        gate_up = _mxfp4_linear_gfx120x(x, weight, weight_scale, None)
        if out is None:
            out = torch.empty(
                (x.shape[0], weight.shape[0] // 2), dtype=x.dtype, device=x.device
            )
        return silu_and_mul(gate_up, out)

    @register_kernel(
        "gemm",
        "mm",
        name="gluon_mm_bf16_decode_gfx120x",
        solution="gluon",
        capability=_GFX120X_CAPABILITY,
        signatures=frozenset(
            {
                format_signature(
                    a=dense_tensor_format(torch.bfloat16),
                    b=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "m_min": frozenset({1}),
            "m_max": frozenset({_BF16_DECODE_MAX_ROWS}),
            "k_align": frozenset({_BF16_DECODE_BLOCK_K}),
            "b_layout": frozenset({"NK"}),
            "a_contiguous": frozenset({True}),
            "a_rank": frozenset({2}),
            "b_contiguous": frozenset({True}),
            "out_contiguous": frozenset({True}),
            "out_dtype": frozenset({torch.bfloat16}),
            "has_alpha": frozenset({False}),
        },
    )
    def gluon_mm_bf16_decode_gfx120x(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scales: torch.Tensor | None,
        B_scales: torch.Tensor | None,
        out_dtype: torch.dtype,
        *,
        alpha: torch.Tensor | None,
        block_size: list[int] | None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``A @ B.T`` for at most four BF16 rows (the decode LM head)."""
        if A_scales is not None or B_scales is not None or block_size is not None:
            raise ValueError("gluon_mm_bf16_decode_gfx120x takes no quantization")
        return _mm_bf16_decode_gfx120x_impl(A, B, out=out)


# ===-----------------------------------------------------------------------===#
# MXFP8 and FP8 block-scale: Gluon (AMD gfx1250)
# ===-----------------------------------------------------------------------===#


if platform.is_cdna5:
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.mxfp8.decode_mm import (
        launch_gluon_mm_fp8_blockscale_gfx1250 as _mm_fp8_blockscale_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.mxfp8.decode_mm import (
        launch_gluon_mm_mxfp8_ue8m0_gfx1250 as _mm_mxfp8_ue8m0_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.mxfp8.mm import (
        launch_gluon_mm_fp8_blockscale_largem_gfx1250 as _mm_fp8_blockscale_largem_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.mxfp8.mm import (
        launch_gluon_mm_mxfp8_ue8m0_largem_gfx1250 as _mm_mxfp8_ue8m0_largem_gfx1250_impl,
    )

    _GFX1250_MXFP8_COMMON_TRAITS = {
        "a_inner_stride_one": frozenset({True}),
        "a_scales_inner_stride_one": frozenset({True}),
        "b_inner_stride_one": frozenset({True}),
        "b_scales_inner_stride_one": frozenset({True}),
        "block_scale_layout": frozenset({"canonical"}),
        "out_dtype": frozenset({torch.bfloat16}),
        "out_inner_stride_one": frozenset({True}),
    }
    _GFX1250_MXFP8_UE8M0_SIGNATURES = frozenset(
        {
            format_signature(
                a=tensor_format("mxfp8", _FP8_DTYPE, scale=_MXFP8_UE8M0_SCALE),
                b=tensor_format("mxfp8", _FP8_DTYPE, scale=_MXFP8_UE8M0_SCALE),
            )
        }
    )

    @register_kernel(
        "gemm",
        "mm",
        name="gluon_mm_mxfp8_ue8m0_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=_GFX1250_MXFP8_UE8M0_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits={
            "m": frozenset(range(1, 17)),
            "n_align": frozenset({16}),
            "k_align": frozenset({32}),
            "k_min": frozenset({256}),
            **_GFX1250_MXFP8_COMMON_TRAITS,
        },
    )
    def gluon_mm_mxfp8_ue8m0_gfx1250(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scales: torch.Tensor | None,
        B_scales: torch.Tensor | None,
        out_dtype: torch.dtype,
        *,
        alpha: torch.Tensor | None = None,
        block_size: list[int] | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _mm_mxfp8_ue8m0_gfx1250_impl(
            A,
            B,
            A_scales,
            B_scales,
            out_dtype,
            alpha=alpha,
            block_size=block_size,
            out=out,
        )

    @register_kernel(
        "gemm",
        "mm",
        name="gluon_mm_mxfp8_ue8m0_largem_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=_GFX1250_MXFP8_UE8M0_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits={
            "m_min": frozenset({17}),
            "n_align": frozenset({16}),
            "k_align": frozenset({32}),
            **_GFX1250_MXFP8_COMMON_TRAITS,
        },
    )
    def gluon_mm_mxfp8_ue8m0_largem_gfx1250(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scales: torch.Tensor | None,
        B_scales: torch.Tensor | None,
        out_dtype: torch.dtype,
        *,
        alpha: torch.Tensor | None = None,
        block_size: list[int] | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _mm_mxfp8_ue8m0_largem_gfx1250_impl(
            A,
            B,
            A_scales,
            B_scales,
            out_dtype,
            alpha=alpha,
            block_size=block_size,
            out=out,
        )

    @register_kernel(
        "gemm",
        "mm",
        name="gluon_mm_fp8_blockscale_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    a=tensor_format(
                        "mxfp8",
                        _FP8_DTYPE,
                        scale=_FP8_BLOCK_SCALE,
                    ),
                    b=tensor_format(
                        "mxfp8",
                        _FP8_DTYPE,
                        scale=_FP8_BLOCK_SCALE,
                    ),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "m": frozenset(range(1, 65)),
            "n_align": frozenset({128}),
            "k_align": frozenset({128}),
            "k_min": frozenset({128}),
            **_GFX1250_MXFP8_COMMON_TRAITS,
        },
    )
    def gluon_mm_fp8_blockscale_gfx1250(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scales: torch.Tensor | None,
        B_scales: torch.Tensor | None,
        out_dtype: torch.dtype,
        *,
        alpha: torch.Tensor | None = None,
        block_size: list[int] | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _mm_fp8_blockscale_gfx1250_impl(
            A,
            B,
            A_scales,
            B_scales,
            out_dtype,
            alpha=alpha,
            block_size=block_size,
            out=out,
        )

    @register_kernel(
        "gemm",
        "mm",
        name="gluon_mm_fp8_blockscale_largem_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    a=tensor_format(
                        "mxfp8",
                        _FP8_DTYPE,
                        scale=_FP8_BLOCK_SCALE,
                    ),
                    b=tensor_format(
                        "mxfp8",
                        _FP8_DTYPE,
                        scale=_FP8_BLOCK_SCALE,
                    ),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "m_min": frozenset({65}),
            "n_align": frozenset({128}),
            "k_align": frozenset({512}),
            **_GFX1250_MXFP8_COMMON_TRAITS,
        },
    )
    def gluon_mm_fp8_blockscale_largem_gfx1250(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scales: torch.Tensor | None,
        B_scales: torch.Tensor | None,
        out_dtype: torch.dtype,
        *,
        alpha: torch.Tensor | None = None,
        block_size: list[int] | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _mm_fp8_blockscale_largem_gfx1250_impl(
            A,
            B,
            A_scales,
            B_scales,
            out_dtype,
            alpha=alpha,
            block_size=block_size,
            out=out,
        )

else:

    def gluon_mm_mxfp8_ue8m0_gfx1250(*args, **kwargs):
        raise RuntimeError("gluon_mm_mxfp8_ue8m0_gfx1250 requires CDNA5")

    def gluon_mm_mxfp8_ue8m0_largem_gfx1250(*args, **kwargs):
        raise RuntimeError("gluon_mm_mxfp8_ue8m0_largem_gfx1250 requires CDNA5")

    def gluon_mm_fp8_blockscale_gfx1250(*args, **kwargs):
        raise RuntimeError("gluon_mm_fp8_blockscale_gfx1250 requires CDNA5")

    def gluon_mm_fp8_blockscale_largem_gfx1250(*args, **kwargs):
        raise RuntimeError("gluon_mm_fp8_blockscale_largem_gfx1250 requires CDNA5")


# ===-----------------------------------------------------------------------===#
# BF16 dense projections: Gluon WMMA (AMD gfx1250)
# ===-----------------------------------------------------------------------===#


if platform.is_cdna5:
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (
        gluon_grouped_mm_a16w16_gfx1250 as _grouped_mm_a16w16_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (
        gluon_mm_a16w16_gfx1250 as _mm_a16w16_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (
        supports_gluon_grouped_mm_a16w16_fp8_gfx1250 as _supports_grouped_mm_a16w16_fp8_gfx1250,
    )

    @register_kernel(
        "gemm",
        "dsv4_linear_fp32",
        name="gluon_dsv4_linear_fp32_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    hidden_states=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "n_align": frozenset({16}),
            "k_align": frozenset({128}),
            "has_tokens": frozenset({True}),
            "hidden_inner_stride_one": frozenset({True}),
            "hidden_rank": frozenset({2}),
            "weight_contiguous": frozenset({True}),
        },
    )
    def gluon_dsv4_linear_fp32_gfx1250(
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        enable_pdl: bool,
    ) -> torch.Tensor:
        """Project ``[M, K]`` BF16 hidden states to FP32 with CDNA5 WMMA."""
        if enable_pdl:
            raise ValueError("gfx1250 DSV4 FP32 linear does not support PDL")
        return _mm_a16w16_gfx1250_impl(hidden_states, weight, torch.float32)

    @register_kernel(
        "gemm",
        "grouped_bf16_projection",
        name="gluon_grouped_bf16_projection_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    x=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            # DeepSeek V4.1 wo_a: one group per rank at TP8, two at TP4.
            "batch": frozenset({1, 2}),
            "m_min": frozenset({1}),
            "m_max": frozenset({2048}),
            "n_align": frozenset({16}),
            "k_align": frozenset({128}),
            "a_inner_stride_one": frozenset({True}),
            "b_contiguous": frozenset({True}),
            "b_inner_stride_one": frozenset({True}),
            "is_cuda": frozenset({True}),
        },
    )
    def gluon_grouped_bf16_projection_gfx1250(
        x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | None
    ) -> torch.Tensor:
        """Project every group with CDNA5 WMMA; the API validates layouts."""
        return _grouped_mm_a16w16_gfx1250_impl(x, weight, out=out, quantize=False)

    @register_kernel(
        "gemm",
        "grouped_bf16_projection_fp8",
        name="gluon_grouped_bf16_projection_fp8_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    x=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "batch": frozenset({1, 2}),
            "n_align": frozenset({32}),
            "k_align": frozenset({128}),
            "a_inner_stride_one": frozenset({True}),
            "b_contiguous": frozenset({True}),
            "is_cuda": frozenset({True}),
        },
    )
    def gluon_grouped_bf16_projection_fp8_gfx1250(
        x: torch.Tensor, weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Grouped projection whose split-K reduction quantizes to group-32 FP8.

        Row counts whose tiles do not split K run the selected projection,
        then quantize.
        """
        m, g, k = x.shape
        n = weight.shape[1]
        if not _supports_grouped_mm_a16w16_fp8_gfx1250(m, g, n, k):
            projected = grouped_bf16_projection(x, weight, None, None)
            return quantize_fp8(
                projected.flatten(1),
                granularity="token_group",
                group_size=32,
                scale_encoding="ue8m0",
                enable_pdl=False,
                override=None,
                solution=None,
            )
        return _grouped_mm_a16w16_gfx1250_impl(x, weight, out=None, quantize=True)

else:

    def gluon_dsv4_linear_fp32_gfx1250(*args, **kwargs):
        raise RuntimeError("gluon_dsv4_linear_fp32_gfx1250 requires CDNA5")

    def gluon_grouped_bf16_projection_gfx1250(*args, **kwargs):
        raise RuntimeError("gluon_grouped_bf16_projection_gfx1250 requires CDNA5")

    def gluon_grouped_bf16_projection_fp8_gfx1250(*args, **kwargs):
        raise RuntimeError("gluon_grouped_bf16_projection_fp8_gfx1250 requires CDNA5")


# ===-----------------------------------------------------------------------===#
# Linear AttnRes partials: Gluon (AMD gfx950, gfx1250)
# ===-----------------------------------------------------------------------===#


if platform.is_cdna5:
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.linear_attnres_partials_gfx1250 import (
        launch_gluon_linear_attnres_partials_gfx1250 as _linear_attnres_partials_gfx1250_impl,
    )

    @register_kernel(
        "gemm",
        "linear_attnres_partials",
        name="gluon_linear_attnres_partials_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    hidden_states=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                    blocks=dense_tensor_format(torch.bfloat16),
                    score_weight_a=dense_tensor_format(torch.bfloat16),
                    score_weight_b=dense_tensor_format(torch.bfloat16),
                    out=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "tokens": frozenset({1}),
            "input_size": frozenset({KIMI3_HIDDEN_SIZE}),
            "output_size": frozenset({3648, KIMI3_QKVFAB_SIZE}),
            "num_blocks": frozenset(range(1, 12)),
            "inputs_contiguous": frozenset({True}),
            "gfx1250_linear_attnres_enabled": frozenset({True}),
        },
    )
    def gluon_linear_attnres_partials_gfx1250(**kwargs):
        return _linear_attnres_partials_gfx1250_impl(**kwargs)

else:

    def gluon_linear_attnres_partials_gfx1250(**kwargs):
        raise RuntimeError("gluon_linear_attnres_partials_gfx1250 requires CDNA5")


if platform.is_amd:
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.linear_attnres_partials_gfx950 import (
        launch_gluon_linear_attnres_partials_gfx950 as _linear_attnres_partials_impl,
    )

    @register_kernel(
        "gemm",
        "linear_attnres_partials",
        name="gluon_linear_attnres_partials_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=frozenset(
            {
                format_signature(
                    hidden_states=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                    blocks=dense_tensor_format(torch.bfloat16),
                    score_weight_a=dense_tensor_format(torch.bfloat16),
                    score_weight_b=dense_tensor_format(torch.bfloat16),
                    out=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "tokens": frozenset({1, 2, 4}),
            "input_size": frozenset({KIMI3_HIDDEN_SIZE}),
            "output_size": frozenset({3648, KIMI3_QKVFAB_SIZE}),
            "num_blocks": frozenset(range(1, 12)),
            "inputs_contiguous": frozenset({True}),
        },
    )
    def gluon_linear_attnres_partials_gfx950(**kwargs):
        return _linear_attnres_partials_impl(**kwargs)

    # 5-16 tokens reuse the decode GEMV tiles, matching the GEMV and the
    # standalone partials bit for bit. The MLA projection's unfused path runs
    # hipBLASLt instead, which the fusion beats by dropping the partials launch.
    # 3808 is K3.1's DSA decode projection, the MLA one with the indexer's key
    # and head-weight rows stacked below it.
    @register_kernel(
        "gemm",
        "linear_attnres_partials",
        name="gluon_linear_attnres_partials_gemv_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=frozenset(
            {
                format_signature(
                    hidden_states=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                    blocks=dense_tensor_format(torch.bfloat16),
                    score_weight_a=dense_tensor_format(torch.bfloat16),
                    score_weight_b=dense_tensor_format(torch.bfloat16),
                    out=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "tokens": frozenset(range(5, 17)),
            "input_size": frozenset({KIMI3_HIDDEN_SIZE}),
            "output_size": frozenset({3648, 3808, KIMI3_QKVFAB_SIZE}),
            "num_blocks": frozenset(range(1, 12)),
            "inputs_contiguous": frozenset({True}),
        },
    )
    def gluon_linear_attnres_partials_gemv_gfx950(**kwargs):
        return _linear_attnres_partials_impl(**kwargs)

else:

    def gluon_linear_attnres_partials_gfx950(**kwargs):
        raise ImportError(
            "gluon_linear_attnres_partials_gfx950 requires tokenspeed-kernel-amd"
        )

    def gluon_linear_attnres_partials_gemv_gfx950(**kwargs):
        raise ImportError(
            "gluon_linear_attnres_partials_gemv_gfx950 requires tokenspeed-kernel-amd"
        )


# ===-----------------------------------------------------------------------===#
# BF16 decode GEMV: Gluon WMMA (AMD gfx1250)
# ===-----------------------------------------------------------------------===#


def _gfx1250_wmma_dense_problem(m: int, n: int, k: int) -> bool:
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (
        use_gluon_wmma_dense_gfx1250,
    )

    return use_gluon_wmma_dense_gfx1250(m, k, n)


@register_kernel(
    "gemm",
    "mv",
    name="gluon_wmma_dense_gemv_gfx1250",
    solution="gluon",
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(12, 5),
        max_arch_version=ArchVersion(12, 5),
        vendors=frozenset({"amd"}),
    ),
    signatures=frozenset(
        {
            format_signature(
                x=dense_tensor_format(torch.bfloat16),
                weight=dense_tensor_format(torch.bfloat16),
            )
        }
    ),
    traits={
        "m": frozenset(range(2, 65)),
        "mnk_problem_filter": frozenset({_gfx1250_wmma_dense_problem}),
    },
    priority=Priority.SPECIALIZED,
)
def gluon_wmma_dense_gemv_gfx1250(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """``x @ weight.T`` for small-M decode activations on CDNA5.

    Args:
        x: ``[M, K]`` contiguous bf16 activation, K a multiple of 128.
        weight: ``[N, K]`` contiguous bf16 weight, N a multiple of 16.
        out: optional ``[M, N]`` destination.

    Returns:
        ``[M, N]`` output in ``x``'s dtype.
    """
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (
        gluon_wmma_tdm_dense_gfx1250,
    )

    return gluon_wmma_tdm_dense_gfx1250(x, weight, out=out, split_k=None)


# ===-----------------------------------------------------------------------===#
# FP32 decode GEMM: Gluon SIMT (NVIDIA)
# ===-----------------------------------------------------------------------===#


# Registered where it beat Torch's FP32 path at every point of a GB200 module
# bench (CUDA graphs of 49 calls over cold weights, 291 points): BF16
# activations, 132 points with N 4 to 256 and K 512 to 8192 from 17 to 96
# rows, at 1.23x to 5.17x (median 2.72x). FP32 activations, and N 512 or 1024,
# were slower than Torch at some points in those rows (28 of 105 and 3 of 36)
# and are left to Torch. A caller that keeps a weight split gets the BF16x3
# split kernel instead, registered above this one. One step above the band
# start, so a broader FP32 kernel registered at the band start for the same
# rows does not take them.
register_kernel(
    "gemm",
    "mv",
    name="gluon_simt_gemm_fp32",
    solution="gluon",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia"})),
    signatures=frozenset(
        {
            format_signature(
                x=dense_tensor_format(torch.bfloat16),
                weight=dense_tensor_format(torch.float32),
            )
        }
    ),
    traits={
        "m": frozenset(range(17, 97)),
        "n_align": frozenset({4}),
        "n_max": frozenset({256}),
        "k_align": frozenset({512}),
        "k_min": frozenset({512}),
        "k_max": frozenset({8192}),
    },
    priority=Priority.SPECIALIZED + 1,
)(gluon_simt_gemm_fp32)


# ===-----------------------------------------------------------------------===#
# FP8 with row and channel scales: skinny Gluon GEMM (AMD gfx950)
# ===-----------------------------------------------------------------------===#


if platform.is_amd:
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp8.skinny import (
        launch_gluon_mm_fp8_skinny_gfx950 as _mm_fp8_skinny_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp8.skinny import (
        supports_gluon_mm_fp8_skinny_gfx950 as _supports_mm_fp8_skinny,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp8.skinny import (
        warm_gluon_mm_fp8_skinny_gfx950 as _warm_mm_fp8_skinny,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm import (
        launch_gluon_mm_fp8_channel_gfx950 as _mm_fp8_channel_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm import (
        prefers_gluon_mm_fp8_channel_gfx950 as _prefers_mm_fp8_channel,
    )

    @register_kernel(
        "gemm",
        "mm",
        name="gluon_mm_fp8_skinny_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=format_signatures(
            ("a", "b"), "scaled-fp8", {_FP8_DTYPE}, scale=_FP8_CHANNEL_SCALE
        ),
        traits={
            "mnk_problem_filter": frozenset({_supports_mm_fp8_skinny}),
            "a_contiguous": frozenset({True}),
            "a_inner_stride_one": frozenset({True}),
            "a_scales_inner_stride_one": frozenset({True}),
            "b_inner_stride_one": frozenset({False}),
            "b_scales_contiguous": frozenset({True}),
            "b_layout": frozenset({"KN"}),
            "b_t_contiguous": frozenset({True}),
            "out_contiguous": frozenset({True}),
            "out_dtype": frozenset({torch.bfloat16}),
            "operands_aligned_16": frozenset({True}),
            "out_aligned_16": frozenset({True}),
            "scales_aligned_16": frozenset({True}),
            "a_scales_per_row": frozenset({True}),
            "a_scales_contiguous": frozenset({True}),
            "b_scales_per_channel": frozenset({True}),
            "has_alpha": frozenset({False}),
        },
        # Any FP8 call with row and channel scales gets this kernel inside its
        # problem filter: the measured (N, K) shapes at 17-128 rows, the only
        # shapes with configs. Calls it cannot serve (offset or strided
        # operands) decline through the traits above.
        features=frozenset({"weight_streaming"}),
        priority=Priority.SPECIALIZED,
    )
    def gluon_mm_fp8_skinny_gfx950(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scales: torch.Tensor,
        B_scales: torch.Tensor,
        out_dtype: torch.dtype,
        *,
        alpha: torch.Tensor | None = None,
        block_size: list[int] | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Skinny FP8 GEMM with per-row and per-output-channel FP32 scales.

        Args:
            A: Contiguous ``[M, K]`` FP8 E4M3 activation codes.
            B: ``[K, N]`` FP8 E4M3 weight, a transposed contiguous ``[N, K]``.
            A_scales: FP32 per-row scales, ``[M]`` or ``[M, 1]``, contiguous.
            B_scales: FP32 per-output-channel scales, ``[N]`` or ``[N, 1]``.
            out_dtype: Must be BF16.
            alpha: Must be None; the scales carry the dequantization.
            block_size: Must be None.
            out: Optional contiguous ``[M, N]`` BF16 output.

        Returns:
            ``[M, N]`` BF16 ``(A * A_scales) @ (B * B_scales^T)``; a row's bits
            do not depend on the other rows of the batch.
        """
        if alpha is not None or block_size is not None:
            raise ValueError("the skinny FP8 GEMM takes no alpha or block_size")
        if out_dtype != torch.bfloat16:
            raise ValueError(f"the skinny FP8 GEMM writes BF16, not {out_dtype}")
        weight = B.t()
        if is_warming_up():
            # Both row tiles and the reduce, so no row count compiles later.
            _warm_mm_fp8_skinny(weight.shape[0], weight.shape[1], A.device)
        return _mm_fp8_skinny_impl(
            A, A_scales.reshape(-1), weight, B_scales.reshape(-1), out=out
        )


if platform.is_amd:

    @register_kernel(
        "gemm",
        "mm",
        name="gluon_mm_fp8_channel_gfx950",
        solution="gluon",
        capability=_GFX950_CAPABILITY,
        signatures=format_signatures(
            ("a", "b"), "scaled-fp8", {_FP8_DTYPE}, scale=_FP8_CHANNEL_SCALE
        ),
        traits={
            "mnk_problem_filter": frozenset({_prefers_mm_fp8_channel}),
            "a_inner_stride_one": frozenset({True}),
            "a_scales_per_row": frozenset({True}),
            "a_scales_contiguous": frozenset({True}),
            "b_scales_per_channel": frozenset({True}),
            "b_scales_contiguous": frozenset({True}),
            "b_inner_stride_one": frozenset({False}),
            "b_layout": frozenset({"KN"}),
            "b_t_contiguous": frozenset({True}),
            "out_inner_stride_one": frozenset({True}),
            "out_dtype": frozenset({torch.bfloat16, torch.float16}),
            "has_alpha": frozenset({False}),
        },
        # The measured prefill shapes and row counts (its problem filter);
        # decode rows keep the GEMV and the skinny GEMM.
        priority=Priority.SPECIALIZED,
    )
    def gluon_mm_fp8_channel_gfx950(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scales: torch.Tensor,
        B_scales: torch.Tensor,
        out_dtype: torch.dtype,
        *,
        alpha: torch.Tensor | None = None,
        block_size: list[int] | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Prefill FP8 GEMM with per-row and per-output-channel FP32 scales.

        Args:
            A: ``[M, K]`` FP8 E4M3 activation codes with a unit inner stride.
            B: ``[K, N]`` FP8 E4M3 weight, a transposed contiguous ``[N, K]``.
            A_scales: FP32 per-row scales, ``[M]`` or ``[M, 1]``, contiguous.
            B_scales: FP32 per-output-channel scales, ``[N]`` or ``[N, 1]``.
            out_dtype: BF16 or FP16.
            alpha: Must be None; the scales carry the dequantization.
            block_size: Must be None.
            out: Optional ``[M, N]`` output with a unit inner stride.

        Returns:
            ``[M, N]`` ``(A * A_scales) @ (B * B_scales^T)`` in ``out_dtype``.
        """
        if alpha is not None or block_size is not None:
            raise ValueError("the FP8 channel GEMM takes no alpha or block_size")
        return _mm_fp8_channel_impl(
            A, A_scales.reshape(-1), B.t(), B_scales.reshape(-1), out_dtype, out=out
        )


def warm_gluon_mm_a16w16_skinny(x: torch.Tensor, weight: torch.Tensor) -> None:
    """Compile the gfx950 skinny GEMM's binaries during startup kernel warmup.

    The skinny GEMM takes row counts startup warmup need not run, and its
    binaries depend only on the weight's shape, so warming them on any GEMM
    that meets the weight keeps compilation out of graph capture and serving.
    ``mm`` calls this on its plain BF16 path only (ops/gemm/README.md, "Small
    dense projections", says what that leaves out). Does nothing outside
    :func:`~tokenspeed_kernel.ops.tuning.kernel_warmup`, while the current
    stream is capturing, off gfx950, or for a weight the skinny GEMM takes at
    no row count.

    Args:
        x: Activations of the encountered GEMM; only their dtype is used.
        weight: ``[N, K]`` weight of the encountered GEMM.
    """
    if not is_warming_up() or not platform.is_cdna4:
        return
    if (
        x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.ndim != 2
        or not weight.is_cuda
        or not weight.is_contiguous()
        or not _supports_skinny_weight(weight.shape[0], weight.shape[1])
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    _compile_mm_a16w16_skinny(weight.detach())


def warm_gluon_mm_a16w16_pipelined(x: torch.Tensor, weight: torch.Tensor) -> None:
    """Compile the gfx950 pipelined GEMM's binary during startup kernel warmup.

    Like :func:`warm_gluon_mm_a16w16_skinny`: the binary depends only on the
    weight's shape, so warming it on any GEMM that meets the weight keeps
    compilation out of graph capture and serving. Does nothing outside
    :func:`~tokenspeed_kernel.ops.tuning.kernel_warmup`, while the current
    stream is capturing, off gfx950, or for a weight with no pipelined config.

    Args:
        x: Activations of the encountered GEMM; only their dtype is used.
        weight: ``[N, K]`` weight of the encountered GEMM.
    """
    if not is_warming_up() or not platform.is_cdna4:
        return
    if (
        x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.ndim != 2
        or not weight.is_cuda
        or not weight.is_contiguous()
        or not _supports_pipelined_weight(weight.shape[0], weight.shape[1])
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    _compile_mm_a16w16_pipelined(weight.detach())


def warm_gluon_gemv_a16w16(x: torch.Tensor, weight: torch.Tensor) -> None:
    """Compile the gfx950 GEMV's binaries during startup kernel warmup.

    The GEMV takes a weight's measured row buckets (1, 2-4, 5-16, 17-32 and
    33-64 rows), each with its own tile, and short extends and mixed batches
    reach buckets the startup's forwards and captured graphs do not, so
    warming every row count its selection filter admits on any GEMM that
    meets the weight keeps compilation out of graph capture and serving. Like
    :func:`warm_gluon_mm_a16w16_skinny`, ``mm`` calls this on its plain BF16
    path only, and it does nothing outside
    :func:`~tokenspeed_kernel.ops.tuning.kernel_warmup`, while the current
    stream is capturing, off gfx950, or for a weight the GEMV takes at no row
    count.

    Args:
        x: Activations of the encountered GEMM; only their dtype is used.
        weight: ``[N, K]`` weight of the encountered GEMM.
    """
    if not is_warming_up() or not platform.is_cdna4:
        return
    if (
        x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.ndim != 2
        or not weight.is_cuda
        or not weight.is_contiguous()
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    n, k = weight.shape
    row_counts = tuple(
        m for m in range(1, _GEMV_A16W16_MAX_M + 1) if _gemv_a16w16_filter(m, n, k)
    )
    if row_counts:
        _warm_gemv_a16w16(n, k, row_counts, x.dtype, weight.device)


def warm_gluon_mm_a16w16_decode(x: torch.Tensor, weight: torch.Tensor) -> None:
    """Compile the gfx950 decode GEMM's binaries during startup kernel warmup.

    The decode GEMM's configs change by row bucket, and startup warmup need not
    run a row count of every bucket a weight has; its binaries do not depend on
    the row count, so warming every measured config on any GEMM that meets the
    weight keeps compilation out of graph capture and serving. Like
    :func:`warm_gluon_mm_a16w16_skinny`, ``mm`` calls this on its plain BF16
    path only, and it does nothing outside
    :func:`~tokenspeed_kernel.ops.tuning.kernel_warmup`, while the current
    stream is capturing, off gfx950, or for a weight with no decode config.

    Args:
        x: Activations of the encountered GEMM; only their dtype is used.
        weight: ``[N, K]`` weight of the encountered GEMM.
    """
    if not is_warming_up() or not platform.is_cdna4:
        return
    if (
        x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.ndim != 2
        or not weight.is_cuda
        or not weight.is_contiguous()
        or not _supports_decode_weight(weight.shape[0], weight.shape[1])
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    _compile_mm_a16w16_decode(weight.detach())


__all__ = [
    "MXFP4_LINEAR_MFMA_LAYOUT",
    "gluon_mxfp4_linear_gfx950",
    "gluon_mxfp4_swiglu_linear_gfx950",
    "prepare_mxfp4_linear_mfma_weight",
    "gluon_mm_a16w16_prefill_gfx950",
    "gluon_mm_mxfp8_gfx950",
    "gluon_mm_fp8_blockscale_gfx950",
    "gluon_mm_mxfp8_decode_gfx950",
    "gluon_swiglu_mm_fp8_blockscale_decode_gfx950",
    "gluon_mm_fp8_blockscale_gfx1250",
    "gluon_mm_fp8_blockscale_largem_gfx1250",
    "gluon_mm_mxfp8_ue8m0_gfx1250",
    "gluon_mm_mxfp8_ue8m0_largem_gfx1250",
    "gluon_dsv4_linear_fp32_gfx1250",
    "gluon_grouped_bf16_projection_gfx1250",
    "gluon_grouped_bf16_projection_fp8_gfx1250",
    "gluon_linear_attnres_partials_gfx950",
    "gluon_linear_attnres_partials_gemv_gfx950",
    "gluon_linear_attnres_partials_gfx1250",
]
