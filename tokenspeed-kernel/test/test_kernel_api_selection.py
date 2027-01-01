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

"""Golden selection tests for tokenspeed-kernel operator APIs.

Each case invokes a real API or an internal registry facade used by an operator
API with :class:`SelectedKernel` calls intercepted by a spy,
and asserts the auto-selected kernel name.  Cases run on every host: the
platform each case targets is injected via ``Platform.override`` with the
fixture platforms from ``conftest.py``, so an NVIDIA CI machine also checks
the AMD golden selections and vice versa.  Only kernels whose registration is
import-guarded on missing optional backend packages are skipped.
"""

from __future__ import annotations

import builtins
import importlib
import inspect
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from types import SimpleNamespace

import pytest
import tokenspeed_kernel.numerics.torch.gemm as _gemm_reference
import tokenspeed_kernel.ops.attention as _attention_pkg
import tokenspeed_kernel.ops.attention.cuda as _attention_cuda
import tokenspeed_kernel.ops.attention.dsa as _attention_dsa_pkg
import tokenspeed_kernel.ops.attention.dsa.cuda as _attention_cuda_dsa
import tokenspeed_kernel.ops.attention.dsa.deep_gemm as _attention_deep_gemm_dsa
import tokenspeed_kernel.ops.attention.dsa.flashinfer as _attention_flashinfer_dsa
import tokenspeed_kernel.ops.attention.dsa.gluon as _attention_gluon_dsa
import tokenspeed_kernel.ops.attention.dsv41 as _attention_dsv41_pkg
import tokenspeed_kernel.ops.attention.dsv41.flash_mla as _attention_flash_mla_dsv41
import tokenspeed_kernel.ops.attention.dsv41.gluon as _attention_gluon_dsv41
import tokenspeed_kernel.ops.attention.dsv41.triton as _attention_triton_dsv41
import tokenspeed_kernel.ops.attention.gdn as _attention_gdn_pkg
import tokenspeed_kernel.ops.attention.gdn.flashinfer as _attention_flashinfer_gdn
import tokenspeed_kernel.ops.attention.kda as _attention_kda_pkg
import tokenspeed_kernel.ops.attention.kda.gluon as _attention_gluon_kda
import tokenspeed_kernel.ops.attention.kpool as _attention_kpool_pkg
import tokenspeed_kernel.ops.attention.kpool.deep_gemm as _attention_deep_gemm_kpool
import tokenspeed_kernel.ops.attention.kpool.triton as _attention_triton_kpool
import tokenspeed_kernel.ops.attention.mha as _attention_mha_pkg
import tokenspeed_kernel.ops.attention.mha.cuda as _attention_flash_attn
import tokenspeed_kernel.ops.attention.mha.flashinfer as _attention_flashinfer
import tokenspeed_kernel.ops.attention.mha.gluon as _attention_gluon_mha
import tokenspeed_kernel.ops.attention.mha.triton as _attention_triton_mha
import tokenspeed_kernel.ops.attention.mla as _attention_mla_pkg
import tokenspeed_kernel.ops.attention.mla.cuda as _attention_flash_mla
import tokenspeed_kernel.ops.attention.mla.gluon as _attention_gluon_mla
import tokenspeed_kernel.ops.attention.mla.triton as _attention_triton_mla
import tokenspeed_kernel.ops.attention.qsa.gluon as _attention_gluon_qsa
import tokenspeed_kernel.ops.attention.qsa.triton as _attention_triton_qsa
import tokenspeed_kernel.ops.attention.rmha as _attention_rmha_pkg
import tokenspeed_kernel.ops.attention.rmha.cuda as _attention_cuda_rmha
import tokenspeed_kernel.ops.attention.rmha.gluon as _attention_gluon_rmha
import tokenspeed_kernel.ops.attention.triton as _attention_triton_merge_state
import tokenspeed_kernel.ops.gemm as _gemm_pkg
import tokenspeed_kernel.ops.gemm.cuda as _gemm_cuda
import tokenspeed_kernel.ops.gemm.cute_dsl as _gemm_cute_dsl
import tokenspeed_kernel.ops.gemm.deepgemm as _gemm_deepgemm
import tokenspeed_kernel.ops.gemm.flashinfer as _gemm_flashinfer
import tokenspeed_kernel.ops.gemm.gluon as _gemm_gluon
import tokenspeed_kernel.ops.gemm.triton as _gemm_triton
import tokenspeed_kernel.ops.gemm.trtllm as _gemm_trtllm
import tokenspeed_kernel.ops.model.kimi_k3.gluon as _model_kimi_k3_gluon
import tokenspeed_kernel.ops.moe as _moe_pkg
import tokenspeed_kernel.ops.moe.cuda as _moe_cuda
import tokenspeed_kernel.ops.moe.deep_ep as _moe_deep_ep
import tokenspeed_kernel.ops.moe.flashinfer as _moe_flashinfer
import tokenspeed_kernel.ops.moe.flashinfer_cake as _moe_flashinfer_cake
import tokenspeed_kernel.ops.moe.gluon as _moe_gluon
import tokenspeed_kernel.ops.moe.marlin as _moe_marlin
import tokenspeed_kernel.ops.moe.native as _moe_native
import tokenspeed_kernel.ops.moe.triton as _moe_triton
import tokenspeed_kernel.ops.quantization as _quantization_pkg
import tokenspeed_kernel.ops.quantization.flashinfer as _quantization_flashinfer
import tokenspeed_kernel.ops.quantization.triton as _quantization_triton
import tokenspeed_kernel.ops.quantization.trtllm as _quantization_trtllm
import tokenspeed_kernel.ops.residual as _residual_pkg
import tokenspeed_kernel.ops.residual._cute_dsl.gated_prefill as _residual_gated_prefill
import tokenspeed_kernel.ops.residual._triton.wide_residual as _residual_triton_wide_residual
import tokenspeed_kernel.ops.residual.cuda as _residual_cuda
import tokenspeed_kernel.ops.residual.cute_fused as _residual_cute_fused
import tokenspeed_kernel.ops.residual.deep_gemm as _residual_deep_gemm
import tokenspeed_kernel.ops.residual.gated_blend as _residual_gated_blend
import tokenspeed_kernel.ops.residual.gluon as _residual_gluon
import tokenspeed_kernel.ops.residual.torch as _residual_torch
import tokenspeed_kernel.ops.residual.triton as _residual_triton
import tokenspeed_kernel.ops.sampling as _sampling_pkg
import tokenspeed_kernel.ops.sampling.cute_dsl as _sampling_cute_dsl
import tokenspeed_kernel.ops.sampling.gluon as _sampling_gluon
import tokenspeed_kernel.ops.sampling.triton.dspark_markov as _sampling_triton_dspark_markov
import tokenspeed_kernel.ops.transform as _transform_pkg
import tokenspeed_kernel.ops.transform.gluon as _transform_gluon
import tokenspeed_kernel.ops.transform.triton as _transform_triton
import torch
from dsa_helpers import make_dsa_decode_plan
from tokenspeed_kernel.ops.attention.dsa import triton as _attention_triton_dsa
from tokenspeed_kernel.ops.attention.dsv41._triton import (
    dense_prefill as _attention_triton_dsv41_dense,
)
from tokenspeed_kernel.ops.attention.gdn import GdnChunkPrefillResult
from tokenspeed_kernel.ops.attention.gdn import triton as _attention_triton_gdn
from tokenspeed_kernel.ops.attention.kda import KdaPrefillResult
from tokenspeed_kernel.ops.attention.rmha import triton as _attention_triton_rel_mha
from tokenspeed_kernel.ops.embedding import FusedMLASetKVBufferArg
from tokenspeed_kernel.ops.embedding.triton import mla_rope_set_kv_buffer_args
from tokenspeed_kernel.ops.gemm import bmm as kernel_bmm
from tokenspeed_kernel.ops.gemm import dsv4_linear_fp32 as kernel_dsv4_linear_fp32
from tokenspeed_kernel.ops.gemm import mm as kernel_mm
from tokenspeed_kernel.ops.model.kimi_k3 import (
    KimiK3MoeTailShape,
    kimi_k3_moe_tail_expert_layout,
)
from tokenspeed_kernel.ops.moe import moe_apply as kernel_moe_apply
from tokenspeed_kernel.ops.moe import moe_plan as kernel_moe_plan
from tokenspeed_kernel.ops.moe import moe_process_weights as kernel_moe_process_weights
from tokenspeed_kernel.ops.moe import moe_topk as kernel_moe_topk
from tokenspeed_kernel.ops.quantization import quantize_fp8 as kernel_quantize_fp8
from tokenspeed_kernel.ops.quantization import quantize_mxfp8 as kernel_quantize_mxfp8
from tokenspeed_kernel.ops.residual import mhc_apply_pre as kernel_mhc_apply_pre
from tokenspeed_kernel.ops.residual import mhc_mixes as kernel_mhc_mixes
from tokenspeed_kernel.ops.residual import mhc_post as kernel_mhc_post
from tokenspeed_kernel.ops.residual import mhc_pre as kernel_mhc_pre
from tokenspeed_kernel.ops.sampling import argmax as kernel_argmax
from tokenspeed_kernel.ops.transform import (
    hadamard_transform as kernel_hadamard_transform,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import ArchVersion, Platform, PlatformInfo
from tokenspeed_kernel.registry import KernelRegistry, KernelSpec, Priority
from tokenspeed_kernel.selection import NoKernelFoundError as kernel_NoKernelFoundError
from tokenspeed_kernel.selection import (
    SelectedKernel,
    select_kernel,
    spec_matches_shape_traits,
    spec_matches_traits,
)
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from utils import is_amd

_ATTENTION_GLUON_MODULES = [
    _attention_gluon_dsa,
    _attention_gluon_dsv41,
    _attention_gluon_kda,
    _attention_gluon_mha,
    _attention_gluon_qsa,
    _attention_gluon_mla,
    _attention_gluon_rmha,
]
_attention_gluon_kpool = sys.modules.get("tokenspeed_kernel.ops.attention.kpool.gluon")
if _attention_gluon_kpool is not None:
    _ATTENTION_GLUON_MODULES.append(_attention_gluon_kpool)

_RELOAD_MODULES = [
    # Attention registration modules.
    _attention_cuda_dsa,
    _attention_flash_mla_dsv41,
    _attention_flashinfer_dsa,
    _attention_deep_gemm_dsa,
    _attention_deep_gemm_kpool,
    _attention_cuda,
    _attention_flash_attn,
    _attention_cuda_rmha,
    _attention_flash_mla,
    _attention_flashinfer_gdn,
    _attention_flashinfer,
    *_ATTENTION_GLUON_MODULES,
    _attention_triton_mha,
    _attention_triton_mla,
    _attention_triton_qsa,
    _attention_triton_kpool,
    _attention_triton_rel_mha,
    _attention_triton_merge_state,
    _attention_triton_dsv41_dense,
    _attention_triton_dsv41,
    _attention_triton_dsa,
    _attention_triton_gdn,
    # Variant packages own public result classes imported by other test modules.
    # Reloading them would replace those class objects and break isinstance checks.
    # GEMM registration modules.
    _gemm_reference,
    _gemm_cuda,
    _gemm_cute_dsl,
    _gemm_deepgemm,
    _gemm_flashinfer,
    _gemm_gluon,
    _gemm_triton,
    _gemm_trtllm,
    _gemm_pkg,
    # Residual registration modules.
    _residual_gated_blend,
    _residual_gated_prefill,
    _residual_triton_wide_residual,
    _residual_cuda,
    _residual_cute_fused,
    _residual_deep_gemm,
    _residual_gluon,
    _residual_torch,
    _residual_triton,
    _residual_pkg,
    # MoE registration modules.
    _moe_cuda,
    _moe_deep_ep,
    _moe_flashinfer,
    _moe_flashinfer_cake,
    _moe_gluon,
    _model_kimi_k3_gluon,
    _moe_marlin,
    _moe_native,
    _moe_triton,
    _moe_pkg,
    # Quantization registration modules.
    _quantization_flashinfer,
    _quantization_triton,
    _quantization_trtllm,
    _quantization_pkg,
    # Sampling registration modules.
    _sampling_cute_dsl,
    _sampling_gluon,
    _sampling_triton_dspark_markov,
    _sampling_pkg,
    # Transform registration modules.
    _transform_gluon,
    _transform_triton,
    _transform_pkg,
]


@pytest.fixture(autouse=True)
def _kernel_registry(fresh_registry):
    """Reload real registrations into the fresh registry for each case."""
    for mod in _RELOAD_MODULES:
        importlib.reload(mod)


def test_attention_api_ownership_and_result_type_identity_are_stable():
    assert _attention_pkg.__all__ == ["attn_merge_state"]
    assert _attention_gdn_pkg.GdnChunkPrefillResult is GdnChunkPrefillResult
    assert _attention_kda_pkg.KdaPrefillResult is KdaPrefillResult


@pytest.mark.parametrize("platform_fixture", ["h100_platform", "mi350_platform"])
def test_hadamard_gluon_registration_uses_amd_backend_only(
    platform_fixture: str,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _transform_gluon.__file__.endswith("/transform/gluon.py")
    assert _transform_triton.__file__.endswith("/transform/triton.py")
    platform = request.getfixturevalue(platform_fixture)
    host_platform = Platform.get()
    host_registry = KernelRegistry.get()
    imports = []
    calls = []
    real_import = builtins.__import__

    def launch(x, *, scale):
        calls.append((x, scale))
        return x

    def import_backend(name, *args, **kwargs):
        if name == "tokenspeed_kernel_amd.ops.gfx950.transform.hadamard":
            imports.append(name)
            assert platform.is_amd
            return SimpleNamespace(launch_gluon_hadamard_transform_128_gfx950=launch)
        if name == "tokenspeed_kernel_amd.ops.gfx1250.transform":
            imports.append(name)
            assert platform.is_amd
            return SimpleNamespace(launch_gluon_hadamard_transform_128_gfx1250=launch)
        return real_import(name, *args, **kwargs)

    try:
        Platform.override(platform)
        KernelRegistry.reset()
        with monkeypatch.context() as patch:
            patch.setattr(builtins, "__import__", import_backend)
            importlib.reload(_transform_gluon)
            implementation = KernelRegistry.get().get_impl(
                "gluon_hadamard_transform_128_gfx950"
            )
            if platform.is_amd:
                x = torch.empty((1, 128), dtype=torch.bfloat16, device="meta")
                assert implementation(x, scale=0.25) is x
                assert calls == [(x, 0.25)]
                assert imports == [
                    "tokenspeed_kernel_amd.ops.gfx950.transform.hadamard",
                    "tokenspeed_kernel_amd.ops.gfx1250.transform",
                ]
            else:
                assert implementation is None
                assert not imports
    finally:
        Platform.override(host_platform)
        KernelRegistry._instance = host_registry
        importlib.reload(_transform_gluon)


def test_residual_family_exports_and_modes():
    expected_exports = {
        "attn_res_fwd",
        "attn_res_fwd_available",
        "boundary_gathers_mailbox",
        "gated_blend_rmsnorm",
        "gated_residual_combine",
        "gated_residual_finalize_combine_norm",
        "gated_residual_mix",
        "gated_residual_prefill_packed_rows",
        "mhc_apply_pre",
        "mhc_apply_pre_quantize_fp8",
        "mhc_fused_hc",
        "mhc_init",
        "mhc_mixes",
        "mhc_post",
        "mhc_post_normalized_dot_gate",
        "mhc_pre",
        "mhc_stream_mean",
        "pad_gated_residual_projection_weight",
        "post_norm_residual_pre_norm",
        "post_norm_residual_pre_norm_bf16",
        "post_norm_residual_pre_norm_bf16_fp8",
        "prepare_mhc_decode_weight",
        "prepare_mhc_shifted_weight",
        "residual_gate_coefficients",
        "set_gated_residual_workspace_region",
        "try_gated_residual_prefill",
        "try_mhc_decode_boundary",
        "try_mhc_decode_boundary_quantize_fp8",
        "try_mhc_pre_quantize_fp8",
        "try_mhc_shifted_post_pre_norm",
        "try_mhc_shifted_post_pre_norm_quantize_fp8",
        "wide_residual_init",
        "wide_residual_read",
        "wide_residual_readout",
        "wide_residual_write",
        "wide_residual_write_read",
    }
    assert set(_residual_pkg.__all__) == expected_exports
    residual_modes = {
        mode
        for family, mode in KernelRegistry.get().list_operators()
        if family == "residual"
    }
    assert residual_modes == {
        "attn_res_fwd",
        "gated_blend_rmsnorm",
        "gated_residual_prefill",
        "hyperconnection_combine",
        "hyperconnection_finalize_combine_norm",
        "hyperconnection_mix",
        "mhc_apply_pre",
        "mhc_apply_pre_fp8_group32",
        "mhc_init",
        "mhc_mixes",
        "mhc_post",
        "mhc_post_normalized_dot_gate",
        "mhc_pre",
        *({"mhc_pre_fp8_group128"} if Platform.get().is_amd else set()),
        "mhc_shifted_post_pre_norm",
        "mhc_shifted_post_pre_norm_quantize_fp8",
        *({"mhc_shifted_weight"} if Platform.get().is_amd else set()),
        "mhc_stream_mean",
        "normalized_dot_gate",
        "wide_residual_init",
        "wide_residual_read",
        "wide_residual_readout",
        "wide_residual_write",
        "wide_residual_write_read",
    }


def test_builtin_moe_preprocessor_links_are_callables():
    kernel_registry = KernelRegistry.get()
    errors = []
    for kernel_spec in kernel_registry.list_kernels("moe", "apply"):
        preprocessor = kernel_spec.weight_preprocessor
        if preprocessor is not None and not callable(preprocessor):
            errors.append(f"{kernel_spec.name}: non-callable preprocessor")

    process_weight_kernels = kernel_registry.list_kernels("moe", "process_weights")
    assert process_weight_kernels == []

    assert errors == []


def test_builtin_moe_specialized_offsets_are_intentional() -> None:
    """Only proven same-band overlaps may use specialized priority offsets."""
    registry = KernelRegistry.get()
    expected_offsets = {
        # Prefer packed FP8 experts over the overlapping block-FP8 Gluon plan.
        "gluon_fp8_packed_ep1_precomputed_moe_apply": Priority.SPECIALIZED + 1,
        "gluon_fp8_packed_ep4_precomputed_moe_apply": Priority.SPECIALIZED + 1,
        "gluon_mxfp4_a4w4_ep_deferred_precomputed_moe_apply": Priority.SPECIALIZED + 1,
        "gluon_mxfp4_dynamic_moe_apply": Priority.SPECIALIZED + 1,
        # Prefer the coupled MXFP8 bank over the overlapping A16 EP8 plan.
        "gluon_mxfp4_a8w4_situ_ep_precomputed_moe_apply": Priority.SPECIALIZED + 1,
        "gluon_petit_mxfp4_megamoe_apply": Priority.SPECIALIZED + 3,
        "triton_decode_sigmoid_bias_topk": Priority.SPECIALIZED + 1,
        # Prefer packed routing while keeping overlapping Gluon selectable.
        "triton_kimi3_packed_sigmoid_bias_topk_gfx950": Priority.SPECIALIZED + 1,
        "triton_kimi3_packed_sigmoid_bias_topk_gfx1250": Priority.SPECIALIZED + 1,
    }
    actual_offsets = {
        spec.name: spec.priority
        for spec in registry.list_kernels("moe")
        if Priority.SPECIALIZED < spec.priority < Priority.PLUGIN
    }
    available_expected = {
        name: priority
        for name, priority in expected_offsets.items()
        if registry.get_by_name(name) is not None
    }

    assert actual_offsets == available_expected
    assert all(spec.priority < Priority.PLUGIN for spec in registry.list_kernels("moe"))


def test_moe_process_weights_returns_for_no_preprocessing_plan():
    module = torch.nn.Module()

    result = kernel_moe_process_weights(
        {"weight_preprocessor": None},
        module,
    )

    assert result is None


def test_moe_process_weights_dispatches_plan_preprocessor_callable():
    calls = []

    def preprocess(plan, w):
        calls.append((plan, w))

    module = torch.nn.Module()
    plan = {"weight_preprocessor": preprocess}

    result = kernel_moe_process_weights(plan, module)

    assert result is None
    assert calls == [(plan, module)]


@dataclass(frozen=True)
class KernelApiSelectionCase:
    id: str
    family: str
    mode: str
    arch: str
    expected: str
    # Whether a platform would run this case natively.  Evaluated against the
    # host platform to decide if a missing kernel registration is a failure
    # (the host should have the backend) or a skip (optional backend absent).
    matches: Callable[[PlatformInfo], bool]
    invoke: Callable[[], object]


def _is_hopper(platform: PlatformInfo) -> bool:
    return platform.is_hopper


def _is_blackwell_sm100(platform: PlatformInfo) -> bool:
    return platform.is_blackwell and platform.arch_version == ArchVersion(10, 0)


def _is_blackwell_sm103(platform: PlatformInfo) -> bool:
    return platform.is_blackwell and platform.arch_version == ArchVersion(10, 3)


def _is_blackwell_plus(platform: PlatformInfo) -> bool:
    return platform.is_blackwell_plus


def _is_hopper_plus(platform: PlatformInfo) -> bool:
    return platform.is_nvidia and platform.arch_version >= ArchVersion(9, 0)


def _is_hopper_plus_with_flashmla_prefill(platform: PlatformInfo) -> bool:
    return _is_hopper_plus(platform)


def _is_nvidia(platform: PlatformInfo) -> bool:
    return platform.is_nvidia


def _is_nvidia_with_cute_dsl(platform: PlatformInfo) -> bool:
    return platform.is_nvidia and _sampling_cute_dsl.is_available()


def _is_cdna4(platform: PlatformInfo) -> bool:
    return platform.is_cdna4


def _is_cdna5(platform: PlatformInfo) -> bool:
    return platform.is_cdna5


def _is_supported_gpu(platform: PlatformInfo) -> bool:
    return platform.is_nvidia or platform.is_amd


def _fp8_dtype() -> torch.dtype:
    return torch.float8_e4m3fn


def _quantize_mxfp8() -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.empty((4, 128), dtype=torch.bfloat16)
    return kernel_quantize_mxfp8(x)


def _quantize_fp8() -> torch.Tensor:
    x = torch.empty((4, 128), dtype=torch.bfloat16)
    output, _ = kernel_quantize_fp8(
        x,
        granularity="token_group",
        group_size=128,
        scale_encoding="ue8m0",
        dequantize=True,
    )
    return output


def _mm_dense() -> torch.Tensor:
    a = torch.empty((4, 16), dtype=torch.bfloat16)
    b = torch.empty((32, 16), dtype=torch.bfloat16)
    return kernel_mm(a, b)


def _hadamard_transform(
    *,
    contiguous: bool,
    dtype: torch.dtype,
) -> torch.Tensor:
    if contiguous:
        x = torch.empty((8_192, 32, 128), dtype=dtype, device="meta")
    else:
        x = torch.empty((8_192, 32, 256), dtype=dtype, device="meta")[..., ::2]
    return kernel_hadamard_transform(x, scale=128**-0.5)


def _mm_dense_cdna4_aligned() -> torch.Tensor:
    a = torch.empty((16, 64), dtype=torch.bfloat16)
    b = torch.empty((128, 64), dtype=torch.bfloat16)
    return kernel_mm(a, b)


def _bmm_dense() -> torch.Tensor:
    a = torch.empty((4, 2, 16), dtype=torch.bfloat16)
    b = torch.empty((4, 32, 16), dtype=torch.bfloat16)
    return kernel_bmm(a, b)


def _dsv4_linear_fp32() -> torch.Tensor:
    hidden_states = torch.empty((2, 4096), dtype=torch.bfloat16)
    weight = torch.empty((256, 4096), dtype=torch.bfloat16)
    return kernel_dsv4_linear_fp32(hidden_states, weight)


def _mm_mxfp8(m: int) -> torch.Tensor:
    a = torch.empty((m, 128), dtype=_fp8_dtype())
    b = torch.empty((128, 128), dtype=_fp8_dtype())
    a_scales = torch.empty((m, 1), dtype=torch.float32)
    b_scales = torch.empty((1, 1), dtype=torch.float32)
    return kernel_mm(
        a,
        b,
        A_scales=a_scales,
        B_scales=b_scales,
        out_dtype=torch.bfloat16,
        block_size=[128, 128],
        quant="mxfp8",
    )


@pytest.mark.parametrize("platform_fixture", ["b200_platform", "b300_platform"])
@pytest.mark.parametrize(
    ("m", "layout", "out_dtype", "solution", "expected"),
    [
        (16, "contiguous", torch.bfloat16, None, "flashinfer_mm_fp8_blockscale"),
        (
            17,
            "contiguous",
            torch.bfloat16,
            None,
            "trtllm_cutedsl_mm_fp8_blockscale_large_m",
        ),
        (
            31,
            "contiguous",
            torch.bfloat16,
            None,
            "trtllm_cutedsl_mm_fp8_blockscale_large_m",
        ),
        (
            32,
            "contiguous",
            torch.bfloat16,
            None,
            "trtllm_cutedsl_mm_fp8_blockscale_large_m",
        ),
        (
            33,
            "contiguous",
            torch.bfloat16,
            None,
            "trtllm_cutedsl_mm_fp8_blockscale_large_m",
        ),
        (
            512,
            "contiguous",
            torch.bfloat16,
            None,
            "trtllm_cutedsl_mm_fp8_blockscale_large_m",
        ),
        (512, "k_major_scales", torch.bfloat16, None, "flashinfer_mm_fp8_blockscale"),
        (33, "contiguous", torch.float16, None, "flashinfer_mm_fp8_blockscale"),
        (17, "contiguous", torch.float16, None, "triton_mm_fp8_blockscale"),
        (16, "a_rows", torch.bfloat16, None, "torch_mm_fp8_blockscale"),
        (17, "a_rows", torch.bfloat16, None, "torch_mm_fp8_blockscale"),
        (17, "b_rows", torch.bfloat16, None, "torch_mm_fp8_blockscale"),
        (33, "a_rows", torch.bfloat16, None, "torch_mm_fp8_blockscale"),
        (33, "b_rows", torch.bfloat16, None, "torch_mm_fp8_blockscale"),
        (17, "out_rows", torch.bfloat16, None, "triton_mm_fp8_blockscale"),
        (33, "out_rows", torch.bfloat16, None, "flashinfer_mm_fp8_blockscale"),
        (
            16,
            "contiguous",
            torch.bfloat16,
            "trtllm_cutedsl",
            "trtllm_cutedsl_mm_fp8_blockscale",
        ),
        (
            33,
            "contiguous",
            torch.bfloat16,
            "flashinfer",
            "flashinfer_mm_fp8_blockscale",
        ),
        (33, "contiguous", torch.bfloat16, "triton", "triton_mm_fp8_blockscale"),
    ],
)
def test_blackwell_block_fp8_auto_boundary(
    platform_fixture,
    m,
    layout,
    out_dtype,
    solution,
    expected,
    request,
    selected_kernel_spy,
):
    platform = request.getfixturevalue(platform_fixture)
    host_platform = Platform.get()
    registry = KernelRegistry.get()
    expected_spec = registry.get_by_name(expected)
    if expected_spec is None:
        assert not _is_blackwell_plus(
            host_platform
        ), f"{expected!r} is not registered on {host_platform.device_name}"
        pytest.skip(f"{expected!r} is not registered (optional backend missing)")
    assert expected_spec.capability.satisfied_by(platform)
    a = torch.empty((m * (2 if layout == "a_rows" else 1), 256), dtype=_fp8_dtype())
    b = torch.empty((128 * (2 if layout == "b_rows" else 1), 256), dtype=_fp8_dtype())
    out = torch.empty((m * (2 if layout == "out_rows" else 1), 128), dtype=out_dtype)
    if layout == "a_rows":
        a = a[::2]
    if layout == "b_rows":
        b = b[::2]
    if layout == "out_rows":
        out = out[::2]
    # Callers quantize into the layout the kernel reads: MN-major for CuTe-DSL.
    a_scales = torch.empty((m, 2), dtype=torch.float32)
    if expected.startswith("trtllm_cutedsl"):
        a_scales = torch.empty((2, m), dtype=torch.float32).t()
    active_case, calls = selected_kernel_spy
    active_case["case"] = _case(
        _is_blackwell_plus,
        "blackwell-plus",
        "gemm",
        "mm",
        expected,
        lambda: None,
    )
    try:
        Platform.override(platform)
        registry.clear_cache()
        kernel_mm(
            a,
            b,
            A_scales=a_scales,
            B_scales=torch.empty((1, 2), dtype=torch.float32),
            out_dtype=out_dtype,
            out=out,
            quant="mxfp8",
            block_size=[128, 128],
            solution=solution,
        )
    finally:
        Platform.override(host_platform)
        registry.clear_cache()
    assert calls == [expected]


@pytest.mark.parametrize(
    ("operand", "large_m_fallback"),
    [
        ("a", "triton_mm_fp8_blockscale"),
        ("b", "triton_mm_fp8_blockscale"),
        ("a_scales", "flashinfer_mm_fp8_blockscale"),
        ("b_scales", "flashinfer_mm_fp8_blockscale"),
        ("out", "flashinfer_mm_fp8_blockscale"),
    ],
)
@pytest.mark.parametrize(
    ("m", "solution"),
    [(17, None), (33, None), (16, "trtllm_cutedsl"), (33, "trtllm_cutedsl")],
)
def test_block_fp8_unaligned_tensor_selection(
    operand, large_m_fallback, m, solution, b200_platform, selected_kernel_spy
):
    """Offset views must not reach CuTe with unsupported pointer alignment."""
    registry = KernelRegistry.get()
    host_platform = Platform.get()
    fallback = "triton_mm_fp8_blockscale" if m == 17 else large_m_fallback
    if fallback is not None and registry.get_by_name(fallback) is None:
        assert not _is_blackwell_plus(host_platform)
        pytest.skip(f"{fallback!r} is not registered (optional backend missing)")
    active_case, calls = selected_kernel_spy
    active_case["case"] = _case(
        _is_blackwell_plus, "blackwell-plus", "gemm", "mm", fallback, lambda: None
    )
    # K=128 makes both scale-layout normalizations no-ops, preserving offsets.
    shapes = {
        "a": (m, 128),
        "b": (256, 128),
        "a_scales": (m, 1),
        "b_scales": (2, 1),
        "out": (m, 256),
    }
    try:
        Platform.override(b200_platform)
        registry.clear_cache()
        for offset in (16, 1):
            tensors = {}
            for name, shape in shapes.items():
                dtype = _fp8_dtype() if name in ("a", "b") else torch.float32
                if name == "out":
                    dtype = torch.bfloat16
                start = offset if name == operand else 0
                storage = torch.empty(shape[0] * shape[1] + start, dtype=dtype)
                tensors[name] = storage[start:].view(shape)
            assert tensors[operand].is_contiguous()
            assert (tensors[operand].data_ptr() % 16 == 0) == (offset == 16)
            kwargs = dict(
                A_scales=tensors["a_scales"],
                B_scales=tensors["b_scales"],
                out=tensors["out"],
                out_dtype=torch.bfloat16,
                quant="mxfp8",
                block_size=[128, 128],
                solution=solution,
            )
            if offset == 1 and solution is not None:
                with pytest.raises(kernel_NoKernelFoundError):
                    kernel_mm(tensors["a"], tensors["b"], **kwargs)
            else:
                kernel_mm(tensors["a"], tensors["b"], **kwargs)
    finally:
        Platform.override(host_platform)
        registry.clear_cache()
    aligned = (
        "trtllm_cutedsl_mm_fp8_blockscale"
        if m == 16
        else "trtllm_cutedsl_mm_fp8_blockscale_large_m"
    )
    assert calls == ([aligned, fallback] if solution is None else [aligned])


@pytest.mark.parametrize(
    ("platform_fixture", "solution", "layout"),
    [
        ("b200_platform", "flashinfer", "a_rows"),
        ("b200_platform", "flashinfer", "b_rows"),
        ("b200_platform", "triton", "a_rows"),
        ("b200_platform", "triton", "b_rows"),
        ("h100_platform", "deepgemm", "a_rows"),
        ("h100_platform", "deepgemm", "b_rows"),
        ("h100_platform", "deepgemm", "out_rows"),
        ("h100_platform", "deepgemm", "b_scales_rows"),
    ],
)
def test_block_fp8_layout_rejected_before_launch(
    platform_fixture,
    solution,
    layout,
    request,
    monkeypatch,
):
    platform = request.getfixturevalue(platform_fixture)
    host_platform = Platform.get()
    registry = KernelRegistry.get()
    spec = registry.get_by_name(f"{solution}_mm_fp8_blockscale")
    if spec is None:
        native = {
            "flashinfer": host_platform.is_blackwell,
            "triton": host_platform.is_nvidia or host_platform.is_amd,
            "deepgemm": host_platform.is_hopper,
        }[solution]
        assert not native
        pytest.skip(f"{solution!r} is not registered (optional backend missing)")

    def reject_launch(*args, **kwargs):
        pytest.fail("Layout-incompatible kernel reached execution")

    monkeypatch.setattr(SelectedKernel, "__call__", reject_launch)
    a = torch.empty((66 if layout == "a_rows" else 33, 256), dtype=_fp8_dtype())
    b = torch.empty((512 if layout == "b_rows" else 256, 256), dtype=_fp8_dtype())
    out = torch.empty((66 if layout == "out_rows" else 33, 256), dtype=torch.bfloat16)
    sb = torch.empty((4 if layout == "b_scales_rows" else 2, 2), dtype=torch.float32)
    try:
        Platform.override(platform)
        registry.clear_cache()
        with pytest.raises(kernel_NoKernelFoundError):
            kernel_mm(
                a[::2] if layout == "a_rows" else a,
                b[::2] if layout == "b_rows" else b,
                A_scales=torch.empty((33, 2), dtype=torch.float32),
                B_scales=sb[::2] if layout == "b_scales_rows" else sb,
                out=out[::2] if layout == "out_rows" else out,
                out_dtype=torch.bfloat16,
                quant="mxfp8",
                block_size=[128, 128],
                solution=solution,
            )
    finally:
        Platform.override(host_platform)
        registry.clear_cache()


def test_block_fp8_deepgemm_contiguous_layout(
    h100_platform,
    selected_kernel_spy,
):
    host_platform = Platform.get()
    registry = KernelRegistry.get()
    expected = "deepgemm_mm_fp8_blockscale"
    active_case, calls = selected_kernel_spy
    active_case["case"] = _case(
        _is_hopper,
        "hopper",
        "gemm",
        "mm",
        expected,
        lambda: None,
    )
    try:
        Platform.override(h100_platform)
        registry.clear_cache()
        kernel_mm(
            torch.empty((33, 256), dtype=_fp8_dtype()),
            torch.empty((128, 256), dtype=_fp8_dtype()),
            A_scales=torch.empty((33, 2), dtype=torch.float32),
            B_scales=torch.empty((1, 2), dtype=torch.float32),
            out=torch.empty((33, 128), dtype=torch.bfloat16),
            out_dtype=torch.bfloat16,
            quant="mxfp8",
            block_size=[128, 128],
            solution="deepgemm",
        )
    finally:
        Platform.override(host_platform)
        registry.clear_cache()
    assert calls == [expected]


@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("layout", ["a_rows", "a_cols", "a_offset"])
@pytest.mark.parametrize(
    ("platform_fixture", "solution", "expected"),
    [
        ("b200_platform", "flashinfer", "flashinfer_mm_fp8_blockscale"),
        ("b200_platform", "triton", "triton_mm_fp8_blockscale"),
        ("b200_platform", "trtllm_cutedsl", "trtllm_cutedsl_mm_fp8_blockscale_large_m"),
        ("h100_platform", "deepgemm", "deepgemm_mm_fp8_blockscale"),
    ],
)
def test_block_fp8_online_quantization_layout(
    input_dtype,
    layout,
    platform_fixture,
    solution,
    expected,
    request,
    monkeypatch,
    selected_kernel_spy,
):
    platform = request.getfixturevalue(platform_fixture)
    host_platform = Platform.get()
    registry = KernelRegistry.get()
    if registry.get_by_name(expected) is None:
        assert not _is_blackwell_plus(host_platform)
        pytest.skip(f"{expected!r} is not registered (optional backend missing)")
    if layout == "a_offset":
        a = torch.empty(33 * 256 + 1, dtype=input_dtype)[1:].view(33, 256)
    else:
        a = torch.empty(
            (66, 256) if layout == "a_rows" else (33, 512), dtype=input_dtype
        )
        a = a[::2] if layout == "a_rows" else a[:, ::2]
    quantized = []

    def fake_quantize(x, block_size, scale_encoding, *, enable_pdl, kernel_name):
        assert x.data_ptr() % 16 != 0 if layout == "a_offset" else not x.is_contiguous()
        assert block_size == [128, 128] and scale_encoding == "float32"
        quantized.append(x)
        return torch.empty(x.shape, dtype=_fp8_dtype()), torch.empty(
            (33, 2), dtype=torch.float32
        )

    monkeypatch.setattr(_gemm_pkg, "_online_quantize_mxfp8", fake_quantize)
    active_case, calls = selected_kernel_spy
    active_case["case"] = _case(
        _is_hopper if solution == "deepgemm" else _is_blackwell_plus,
        "hopper" if solution == "deepgemm" else "blackwell-plus",
        "gemm",
        "mm",
        expected,
        lambda: None,
    )
    try:
        Platform.override(platform)
        registry.clear_cache()
        kernel_mm(
            a,
            torch.empty((128, 256), dtype=_fp8_dtype()),
            B_scales=torch.empty((1, 2), dtype=torch.float32),
            out_dtype=torch.bfloat16,
            quant="mxfp8",
            block_size=[128, 128],
            solution=solution,
        )
    finally:
        Platform.override(host_platform)
        registry.clear_cache()
    assert calls == [expected]
    assert len(quantized) == 1 and quantized[0] is a


def _mm_mxfp8_ue8m0(m: int, n: int, k: int) -> torch.Tensor:
    """True MXFP8: E4M3 operands with one UE8M0 scale byte per 32 K values."""
    a = torch.empty((m, k), dtype=_fp8_dtype())
    b = torch.empty((n, k), dtype=_fp8_dtype())
    a_scales = torch.empty((m, k // 32), dtype=torch.uint8)
    b_scales = torch.empty((n, k // 32), dtype=torch.uint8)
    return kernel_mm(
        a,
        b,
        A_scales=a_scales,
        B_scales=b_scales,
        out_dtype=torch.bfloat16,
        block_size=[1, 32],
        quant="mxfp8",
    )


def _mm_fp32_blockscale(m: int, n: int, k: int, out_dtype: torch.dtype) -> torch.Tensor:
    return kernel_mm(
        torch.empty((m, k), dtype=_fp8_dtype()),
        torch.empty((n, k), dtype=_fp8_dtype()),
        A_scales=torch.empty((m, (k + 127) // 128), dtype=torch.float32),
        B_scales=torch.empty(((n + 127) // 128, (k + 127) // 128), dtype=torch.float32),
        out_dtype=out_dtype,
        block_size=[128, 128],
        quant="mxfp8",
    )


@pytest.mark.parametrize("scale_dtype", [torch.float32, torch.uint8])
@pytest.mark.parametrize("batched", [False, True])
def test_mxfp8_online_scale_signature_matches_weight_encoding(
    scale_dtype: torch.dtype, batched: bool
) -> None:
    batch = (2,) if batched else ()
    signature = _gemm_pkg._gemm_format_signature(
        torch.empty((*batch, 4, 128), dtype=torch.bfloat16),
        torch.empty((*batch, 128, 128), dtype=_fp8_dtype()),
        None,
        torch.empty((*batch, 128, 4), dtype=scale_dtype),
        torch.bfloat16,
        "mxfp8",
        [1, 32],
    )
    assert signature.format_for("a").scale.storage_dtype == scale_dtype


def test_gemm_mxfp8_online_activation_signature_uses_quantized_storage() -> None:
    a = torch.empty((4, 128), dtype=torch.bfloat16)
    b = torch.empty((128, 128), dtype=_fp8_dtype())
    b_scales = torch.empty((1, 1), dtype=torch.float32)

    signature = _gemm_pkg._gemm_format_signature(
        a,
        b,
        None,
        b_scales,
        torch.bfloat16,
        "mxfp8",
        [128, 128],
    )

    a_format = signature.format_for("a")
    b_format = signature.format_for("b")
    assert a_format is not None
    assert b_format is not None
    assert a_format.storage_dtype == _fp8_dtype()
    assert b_format.storage_dtype == _fp8_dtype()
    assert a_format.scale is not None
    assert b_format.scale is not None
    assert a_format.scale.block_shape == (128, 128)
    assert b_format.scale.block_shape == (128, 128)


@pytest.mark.parametrize(
    "contract,online,m,expected_name",
    [
        ("ue8m0", False, 1, "gluon_mm_mxfp8_ue8m0_gfx1250"),
        ("ue8m0", True, 1, "gluon_mm_mxfp8_ue8m0_gfx1250"),
        ("ue8m0", False, 32, "gluon_mm_mxfp8_ue8m0_largem_gfx1250"),
        ("ue8m0", True, 32, "gluon_mm_mxfp8_ue8m0_largem_gfx1250"),
        ("fp32", False, 1, "gluon_mm_fp8_blockscale_gfx1250"),
        ("fp32", True, 1, "gluon_mm_fp8_blockscale_gfx1250"),
        ("fp32", False, 64, "gluon_mm_fp8_blockscale_gfx1250"),
        ("fp32", False, 65, "gluon_mm_fp8_blockscale_largem_gfx1250"),
        ("fp32", True, 4096, "gluon_mm_fp8_blockscale_largem_gfx1250"),
        ("fp32", False, 8192, "gluon_mm_fp8_blockscale_largem_gfx1250"),
    ],
)
def test_public_mm_selects_gfx1250_decode_kernel(
    contract: str,
    online: bool,
    m: int,
    expected_name: str,
    mi450_platform: PlatformInfo,
    monkeypatch,
    selected_kernel_spy,
) -> None:
    host_platform = Platform.get()
    registry = KernelRegistry.get()
    expected_spec = registry.get_by_name(expected_name)
    if expected_spec is None:
        assert not host_platform.is_cdna5
        pytest.skip(f"{expected_name!r} is not registered (optional backend missing)")
    assert expected_spec.capability.satisfied_by(mi450_platform)

    n, k = 128, 512
    a_dtype = torch.bfloat16 if online else _fp8_dtype()
    a = torch.empty((m, k), dtype=a_dtype)
    b = torch.empty((n, k), dtype=_fp8_dtype())
    if contract == "ue8m0":
        block_size = [1, 32]
        scale_dtype = torch.uint8
        a_scales = torch.empty((m, k // 32), dtype=scale_dtype)
        b_scales = torch.empty((n, k // 32), dtype=scale_dtype)
    else:
        block_size = [128, 128]
        scale_dtype = torch.float32
        a_scales = torch.empty((m, k // 128), dtype=scale_dtype)
        b_scales = torch.empty((n // 128, k // 128), dtype=scale_dtype)
    if online:
        a_scales = None

        def fake_online_quantize_mxfp8(
            activation: torch.Tensor,
            selected_block_size: list[int],
            scale_encoding: str,
            enable_pdl: bool,
            kernel_name: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            assert selected_block_size == block_size
            assert scale_encoding == ("ue8m0" if contract == "ue8m0" else "float32")
            assert not enable_pdl
            return (
                torch.empty_like(activation, dtype=_fp8_dtype()),
                torch.empty(
                    (m, k // block_size[1]),
                    dtype=scale_dtype,
                    device=activation.device,
                ),
            )

        monkeypatch.setattr(
            _gemm_pkg,
            "_online_quantize_mxfp8",
            fake_online_quantize_mxfp8,
        )

    case = _case(
        _is_cdna5,
        "cdna5",
        "gemm",
        "mm",
        expected_name,
        lambda: None,
        id_suffix=f"{contract}-{'online' if online else 'prequantized'}-m{m}",
    )
    active_case, calls = selected_kernel_spy
    active_case["case"] = case
    try:
        Platform.override(mi450_platform)
        monkeypatch.setattr(_gemm_pkg, "_platform", mi450_platform)
        registry.clear_cache()
        actual = kernel_mm(
            a,
            b,
            A_scales=a_scales,
            B_scales=b_scales,
            out_dtype=torch.bfloat16,
            quant="mxfp8",
            block_size=block_size,
        )
    finally:
        Platform.override(host_platform)
        registry.clear_cache()

    assert calls == [expected_name]
    kernel_name = calls[0]
    assert kernel_name == expected_name
    assert actual.shape == (m, n)


def test_bmm_mxfp8_online_activation_signature_uses_quantized_storage() -> None:
    a = torch.empty((2, 4, 128), dtype=torch.bfloat16)
    b = torch.empty((2, 128, 128), dtype=_fp8_dtype())
    b_scales = torch.empty((2, 1, 1), dtype=torch.float32)

    signature = _gemm_pkg._gemm_format_signature(
        a,
        b,
        None,
        b_scales,
        torch.bfloat16,
        "mxfp8",
        [128, 128],
    )

    a_format = signature.format_for("a")
    b_format = signature.format_for("b")
    assert a_format is not None
    assert b_format is not None
    assert a_format.storage_dtype == _fp8_dtype()
    assert b_format.storage_dtype == _fp8_dtype()
    assert a_format.scale is not None
    assert b_format.scale is not None
    assert a_format.scale.block_shape == (128, 128)
    assert b_format.scale.block_shape == (128, 128)


def test_gemm_mxfp8_online_activation_preserves_repeated_rows() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for online mxfp8 GEMM verification")
    if not (Platform.get().is_nvidia or Platform.get().is_cdna4):
        pytest.skip("online mxfp8 GEMM verification requires NVIDIA or AMD CDNA4")

    torch.manual_seed(0)
    num_tokens = 16
    hidden_size = 2048
    output_size = 128
    block_size = [128, 128]
    a = torch.randn((1, hidden_size), device="cuda", dtype=torch.bfloat16).repeat(
        num_tokens, 1
    )
    b = (
        torch.randn((output_size, hidden_size), device="cuda", dtype=torch.float32)
        * 0.1
    ).to(_fp8_dtype())
    b_scales = (
        torch.rand(
            (
                (output_size + block_size[0] - 1) // block_size[0],
                (hidden_size + block_size[1] - 1) // block_size[1],
            ),
            device="cuda",
            dtype=torch.float32,
        )
        + 0.01
    )

    out = kernel_mm(
        a,
        b,
        B_scales=b_scales,
        out_dtype=torch.bfloat16,
        quant="mxfp8",
        block_size=block_size,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(out[1:], out[:1].expand_as(out[1:]), rtol=0, atol=0)


def test_gemm_fp8_scaled_signature_uses_fp8_format_with_scale() -> None:
    a = torch.empty((4, 128), dtype=_fp8_dtype())
    b = torch.empty((128, 128), dtype=_fp8_dtype())
    a_scales = torch.empty((1,), dtype=torch.float32)
    b_scales = torch.empty((1,), dtype=torch.float32)

    signature = _gemm_pkg._gemm_format_signature(
        a,
        b,
        a_scales,
        b_scales,
        torch.bfloat16,
        "fp8",
        None,
    )

    for role in ("a", "b"):
        tensor_format = signature.format_for(role)
        assert tensor_format is not None
        assert tensor_format.format == "scaled-fp8"
        assert tensor_format.storage_dtype == _fp8_dtype()
        assert tensor_format.scale is not None
        assert tensor_format.scale.granularity == "tensor"
        assert tensor_format.scale.storage_dtype == torch.float32


def test_bmm_fp8_scaled_signature_uses_fp8_format_with_scale() -> None:
    a = torch.empty((2, 4, 128), dtype=_fp8_dtype())
    b = torch.empty((2, 128, 128), dtype=_fp8_dtype())
    a_scales = torch.empty((1,), dtype=torch.float32)
    b_scales = torch.empty((1,), dtype=torch.float32)

    signature = _gemm_pkg._gemm_format_signature(
        a,
        b,
        a_scales,
        b_scales,
        torch.bfloat16,
        "fp8",
        None,
    )

    for role in ("a", "b"):
        tensor_format = signature.format_for(role)
        assert tensor_format is not None
        assert tensor_format.format == "scaled-fp8"
        assert tensor_format.storage_dtype == _fp8_dtype()
        assert tensor_format.scale is not None
        assert tensor_format.scale.granularity == "tensor"
        assert tensor_format.scale.storage_dtype == torch.float32


def test_gemm_fp8_scaled_signature_uses_channel_granularity() -> None:
    a = torch.empty((4, 128), dtype=_fp8_dtype())
    b = torch.empty((128, 128), dtype=_fp8_dtype())
    a_scales = torch.empty((4,), dtype=torch.float32)
    b_scales = torch.empty((128,), dtype=torch.float32)

    signature = _gemm_pkg._gemm_format_signature(
        a,
        b,
        a_scales,
        b_scales,
        torch.bfloat16,
        "fp8",
        None,
    )

    for role in ("a", "b"):
        tensor_format = signature.format_for(role)
        assert tensor_format is not None
        assert tensor_format.scale is not None
        assert tensor_format.scale.granularity == "channel"


def test_bmm_fp8_scaled_signature_uses_channel_granularity() -> None:
    a = torch.empty((4, 2, 128), dtype=_fp8_dtype())
    b = torch.empty((4, 32, 128), dtype=_fp8_dtype())
    a_scales = torch.empty((4, 2), dtype=torch.float32)
    b_scales = torch.empty((4, 32), dtype=torch.float32)

    signature = _gemm_pkg._gemm_format_signature(
        a,
        b,
        a_scales,
        b_scales,
        torch.bfloat16,
        "fp8",
        None,
    )

    for role in ("a", "b"):
        tensor_format = signature.format_for(role)
        assert tensor_format is not None
        assert tensor_format.scale is not None
        assert tensor_format.scale.granularity == "channel"


def test_gemm_quantized_reference_dispatches_fp8_inputs() -> None:
    fp8_dtype = _fp8_dtype()
    a = torch.zeros((4, 128), dtype=fp8_dtype)
    a_bf16 = torch.zeros((4, 128), dtype=torch.bfloat16)
    b = torch.zeros((128, 128), dtype=fp8_dtype)
    tensor_scales = torch.ones((1,), dtype=torch.float32)
    block_a_scales = torch.ones((4, 1), dtype=torch.float32)
    block_b_scales = torch.ones((1, 1), dtype=torch.float32)

    blockscale = kernel_mm(
        a,
        b,
        A_scales=block_a_scales,
        B_scales=block_b_scales,
        out_dtype=torch.bfloat16,
        block_size=[128, 128],
        quant="mxfp8",
        override="torch_mm_fp8_blockscale",
    )
    assert blockscale.shape == (4, 128)
    assert blockscale.dtype == torch.bfloat16

    online_blockscale = kernel_mm(
        a_bf16,
        b,
        B_scales=block_b_scales,
        out_dtype=torch.bfloat16,
        block_size=[128, 128],
        quant="mxfp8",
        override="torch_mm_fp8_blockscale",
    )
    assert online_blockscale.shape == (4, 128)
    assert online_blockscale.dtype == torch.bfloat16

    tensor_scaled = kernel_mm(
        a,
        b,
        A_scales=tensor_scales,
        B_scales=tensor_scales,
        out_dtype=torch.bfloat16,
        quant="fp8",
        override="torch_mm_fp8_scaled_mnk",
    )
    assert tensor_scaled.shape == (4, 128)
    assert tensor_scaled.dtype == torch.bfloat16


@pytest.mark.parametrize("b_layout", ["KN", "NK"])
def test_mm_fp8_reference_selection_follows_b_layout(b_layout) -> None:
    gen = torch.Generator().manual_seed(0)
    a = torch.randn((4, 256), generator=gen).to(_fp8_dtype())
    b_kn = torch.randn((256, 128), generator=gen).to(_fp8_dtype())
    b = b_kn if b_layout == "KN" else b_kn.t().contiguous()
    scale = torch.ones((1,), dtype=torch.float32)

    out = kernel_mm(
        a,
        b,
        A_scales=scale,
        B_scales=scale,
        out_dtype=torch.float32,
        quant="fp8",
        solution="torch",
    )

    torch.testing.assert_close(out, a.float() @ b_kn.float())


def test_bmm_quantized_reference_dispatches_fp8_inputs() -> None:
    fp8_dtype = _fp8_dtype()
    a = torch.zeros((2, 4, 128), dtype=fp8_dtype)
    a_bf16 = torch.zeros((2, 4, 128), dtype=torch.bfloat16)
    b = torch.zeros((2, 128, 128), dtype=fp8_dtype)
    tensor_scales = torch.ones((1,), dtype=torch.float32)
    channel_a_scales = torch.ones((2, 4), dtype=torch.float32)
    channel_b_scales = torch.ones((2, 128), dtype=torch.float32)
    block_a_scales = torch.ones((2, 4, 1), dtype=torch.float32)
    block_b_scales = torch.ones((2, 1, 1), dtype=torch.float32)

    blockscale = kernel_bmm(
        a,
        b,
        A_scales=block_a_scales,
        B_scales=block_b_scales,
        out_dtype=torch.bfloat16,
        block_size=[128, 128],
        quant="mxfp8",
        override="torch_bmm_fp8_blockscale",
    )
    assert blockscale.shape == (2, 4, 128)
    assert blockscale.dtype == torch.bfloat16

    online_blockscale = kernel_bmm(
        a_bf16,
        b,
        B_scales=block_b_scales,
        out_dtype=torch.bfloat16,
        block_size=[128, 128],
        quant="mxfp8",
        override="torch_bmm_fp8_blockscale",
    )
    assert online_blockscale.shape == (2, 4, 128)
    assert online_blockscale.dtype == torch.bfloat16

    tensor_scaled = kernel_bmm(
        a,
        b,
        A_scales=tensor_scales,
        B_scales=tensor_scales,
        out_dtype=torch.bfloat16,
        quant="fp8",
        override="torch_bmm_fp8_scaled",
    )
    assert tensor_scaled.shape == (2, 4, 128)
    assert tensor_scaled.dtype == torch.bfloat16

    channel_scaled = kernel_bmm(
        a,
        b,
        A_scales=channel_a_scales,
        B_scales=channel_b_scales,
        out_dtype=torch.bfloat16,
        quant="fp8",
        override="torch_bmm_fp8_scaled",
    )
    assert channel_scaled.shape == (2, 4, 128)
    assert channel_scaled.dtype == torch.bfloat16


def _copy_out_mm_kernel(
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
    assert A_scales is None
    assert B_scales is None
    assert block_size is None
    output = A @ B.T
    if alpha is not None:
        output = output * alpha.to(dtype=output.dtype)
    output = output.to(out_dtype)
    if out is not None:
        out.copy_(output)
        return out
    return output


def test_mm_non_native_out_kernel_copies_to_out(monkeypatch) -> None:
    torch.manual_seed(1)
    a = torch.randn((4, 8), dtype=torch.float32)
    b = torch.randn((16, 8), dtype=torch.float32)
    out = torch.empty((4, 16), dtype=torch.float32)

    def select_copy_out_kernel(*args, **kwargs) -> SelectedKernel:
        return SelectedKernel("test_mm_copy_out_kernel", _copy_out_mm_kernel)

    monkeypatch.setattr(_gemm_pkg, "select_kernel", select_copy_out_kernel)

    actual = kernel_mm(a, b, out=out, override="test_mm_copy_out_kernel")
    expected = a @ b.T

    assert actual is out
    torch.testing.assert_close(out, expected)


def _mm_nvfp4(m: int, n: int, k_packed: int) -> torch.Tensor:
    a = torch.empty((m, k_packed), dtype=torch.uint8)
    b = torch.empty((n, k_packed), dtype=torch.uint8)
    a_scales = torch.empty((m, 1), dtype=torch.float32)
    b_scales = torch.empty((n, 1), dtype=torch.float32)
    alpha = torch.empty((), dtype=torch.float32)
    return kernel_mm(
        a,
        b,
        A_scales=a_scales,
        B_scales=b_scales,
        out_dtype=torch.bfloat16,
        alpha=alpha,
        quant="nvfp4",
    )


def test_gemm_nvfp4_signature_uses_fixed_block_shape() -> None:
    a = torch.empty((4, 64), dtype=torch.uint8)
    b = torch.empty((128, 64), dtype=torch.uint8)
    a_scales = torch.empty((4, 1), dtype=torch.float32)
    b_scales = torch.empty((128, 1), dtype=torch.float32)

    signature = _gemm_pkg._gemm_format_signature(
        a,
        b,
        a_scales,
        b_scales,
        torch.bfloat16,
        "nvfp4",
        None,
    )

    for role in ("a", "b"):
        tensor_format = signature.format_for(role)
        assert tensor_format is not None
        assert tensor_format.scale is not None
        assert tensor_format.scale.block_shape == (16,)


def test_bmm_nvfp4_signature_uses_fixed_block_shape() -> None:
    a = torch.empty((2, 4, 64), dtype=torch.uint8)
    b = torch.empty((2, 128, 64), dtype=torch.uint8)
    a_scales = torch.empty((2, 4, 1), dtype=torch.float32)
    b_scales = torch.empty((2, 128, 1), dtype=torch.float32)

    signature = _gemm_pkg._gemm_format_signature(
        a,
        b,
        a_scales,
        b_scales,
        torch.bfloat16,
        "nvfp4",
        None,
    )

    for role in ("a", "b"):
        tensor_format = signature.format_for(role)
        assert tensor_format is not None
        assert tensor_format.scale is not None
        assert tensor_format.scale.block_shape == (16,)


def _nvfp4_a16_prepared_scales(
    n: int, k: int, dtype: torch.dtype = torch.float8_e4m3fn
) -> torch.Tensor:
    n_tiles = (n + 127) // 128
    k_tiles = (k // 16 + 3) // 4
    return torch.empty((1, n_tiles, k_tiles, 32, 4, 4), dtype=dtype).permute(
        3, 4, 1, 5, 2, 0
    )


def _mm_nvfp4_a16() -> torch.Tensor:
    a = torch.empty((4, 128), dtype=torch.bfloat16)
    b = torch.empty((128, 64), dtype=torch.uint8)
    b_scales = _nvfp4_a16_prepared_scales(128, 128)
    return kernel_mm(
        a,
        b,
        B_scales=b_scales,
        out_dtype=torch.bfloat16,
        quant="nvfp4_a16",
    )


@pytest.mark.parametrize("scale_dtype", [torch.float8_e4m3fn, torch.uint8])
def test_gemm_nvfp4_a16_signature_is_dense_by_block16(
    scale_dtype: torch.dtype,
) -> None:
    a = torch.empty((4, 128), dtype=torch.bfloat16)
    b = torch.empty((128, 64), dtype=torch.uint8)
    b_scales = _nvfp4_a16_prepared_scales(128, 128, scale_dtype)

    signature = _gemm_pkg._gemm_format_signature(
        a,
        b,
        None,
        b_scales,
        torch.bfloat16,
        "nvfp4_a16",
        None,
    )

    a_format = signature.format_for("a")
    b_format = signature.format_for("b")
    assert a_format is not None
    assert a_format.format == "dense"
    assert a_format.storage_dtype == torch.bfloat16
    assert a_format.scale is None
    assert b_format is not None
    assert b_format.format == "nvfp4"
    assert b_format.storage_dtype == torch.uint8
    assert b_format.scale is not None
    assert b_format.scale.block_shape == (16,)


def test_gemm_nvfp4_a16_square_weight_uses_weight_rows_for_n(monkeypatch) -> None:
    a = torch.empty((4, 144), dtype=torch.bfloat16)
    b = torch.empty((144, 72), dtype=torch.uint8)
    b_scales = _nvfp4_a16_prepared_scales(144, 144)

    def kernel(
        A: torch.Tensor,
        B: torch.Tensor,
        A_scales: torch.Tensor | None,
        B_scales: torch.Tensor | None,
        out_dtype: torch.dtype,
        **kwargs,
    ) -> torch.Tensor:
        return torch.empty((A.shape[0], B.shape[0]), dtype=out_dtype)

    def select_nvfp4_a16(*args, traits, **kwargs) -> SelectedKernel:
        assert (traits["m"], traits["n"], traits["k"]) == (4, 144, 144)
        return SelectedKernel("test_nvfp4_a16_shape", kernel)

    monkeypatch.setattr(_gemm_pkg, "select_kernel", select_nvfp4_a16)
    actual = kernel_mm(
        a,
        b,
        B_scales=b_scales,
        quant="nvfp4_a16",
    )

    assert actual.shape == (4, 144)


def _mm_mxfp4() -> torch.Tensor:
    a = torch.empty((4, 32), dtype=torch.uint8)
    b = torch.empty((128, 32), dtype=torch.uint8)
    a_scales = torch.empty((4, 2), dtype=torch.uint8)
    b_scales = torch.empty((128, 2), dtype=torch.uint8)
    return kernel_mm(
        a,
        b,
        A_scales=a_scales,
        B_scales=b_scales,
        out_dtype=torch.bfloat16,
        quant="mxfp4",
    )


def _attention_prefill(solution: str | None = None) -> object:
    q = torch.empty((4, 16, 64), dtype=torch.bfloat16)
    k = torch.empty((4, 8, 64), dtype=torch.bfloat16)
    v = torch.empty((4, 8, 64), dtype=torch.bfloat16)
    cu_seqlens = torch.tensor([0, 4], dtype=torch.int32)
    return _attention_mha_pkg.mha_prefill(
        q,
        k,
        v,
        cu_seqlens,
        cu_seqlens_cpu=[0, 4],
        max_seqlen=4,
        solution=solution,
    )


def _attention_extend(
    solution: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    head_dim: int = 64,
    page: int = 64,
) -> object:
    q = torch.empty((4, 16, head_dim), dtype=dtype)
    cu_seqlens_q = torch.tensor([0, 2, 4], dtype=torch.int32)
    cu_seqlens_kv = torch.tensor([0, 64, 192], dtype=torch.int32)
    k_cache = torch.empty((8 * 64 // page, page, 8, head_dim), dtype=dtype)
    v_cache = torch.empty((8 * 64 // page, page, 8, head_dim), dtype=dtype)
    page_table = torch.empty((2, 4 * 64 // page), dtype=torch.int32)
    cache_seqlens = torch.tensor([64, 128], dtype=torch.int32)
    return _attention_mha_pkg.mha_extend_with_kvcache(
        q,
        cu_seqlens_q,
        cu_seqlens_kv,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        max_seqlen_q=2,
        max_seqlen_k=128,
        solution=solution,
    )


def _attention_decode(
    solution: str | None = None, dtype: torch.dtype = torch.bfloat16
) -> object:
    q = torch.empty((2, 16, 64), dtype=dtype)
    k_cache = torch.empty((8, 64, 8, 64), dtype=dtype)
    v_cache = torch.empty((8, 64, 8, 64), dtype=dtype)
    page_table = torch.empty((2, 4), dtype=torch.int32)
    cache_seqlens = torch.tensor([64, 128], dtype=torch.int32)
    return _attention_mha_pkg.mha_decode_with_kvcache(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        max_seqlen_k=128,
        max_seqlen_q=1,
        solution=solution,
        block_draft=False,
        batch_invariant=False,
    )


def _attention_mla_decode(
    batch_size: int,
    *,
    override: str | None = None,
) -> object:
    q = torch.empty((batch_size, 1, 64, 576), dtype=torch.bfloat16)
    kv_cache = torch.empty((batch_size, 64, 1, 576), dtype=torch.bfloat16)
    page_table = torch.arange(batch_size, dtype=torch.int32).view(batch_size, 1)
    cache_seqlens = torch.full((batch_size,), 64, dtype=torch.int32)
    return _attention_mla_pkg.mla_decode_with_kvcache(
        q=q,
        kv_cache=kv_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=64,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=1.0,
        override=override,
    )


def _attention_mla_prefill(
    dtype: torch.dtype, batch_size: int, q_len: int, kv_len: int, num_heads: int
) -> object:
    return _attention_mla_prefill_ragged(
        dtype, q_len, (kv_len,) * batch_size, num_heads
    )


def _attention_mla_prefill_ragged(
    dtype: torch.dtype, q_len: int, kv_lens: tuple[int, ...], num_heads: int
) -> object:
    # Selection reads the problem size from tensor shapes only, so stride-0
    # views stand in for full-size inputs.
    def tokens(count: int, dim: int) -> torch.Tensor:
        return torch.empty((1, num_heads, dim), dtype=dtype).expand(count, -1, -1)

    batch_size = len(kv_lens)
    lens_kv = torch.tensor(kv_lens, dtype=torch.int32)
    cu_seqlens_kv = torch.zeros(batch_size + 1, dtype=torch.int32)
    cu_seqlens_kv[1:] = lens_kv.cumsum(0)
    return _attention_mla_pkg.mla_prefill(
        q=tokens(batch_size * q_len, 192),
        k=tokens(sum(kv_lens), 192),
        v=tokens(sum(kv_lens), 128),
        cu_seqlens_q=torch.arange(batch_size + 1, dtype=torch.int32) * q_len,
        cu_seqlens_kv=cu_seqlens_kv,
        max_seqlen_q=q_len,
        max_seqlen_kv=max(kv_lens),
        softmax_scale=1.0,
        is_causal=True,
    )


def _attention_mla_decode_fp8_k3() -> object:
    q = torch.empty((1, 1, 12, 576), dtype=torch.bfloat16)
    kv_cache = torch.empty((2, 64, 1, 576), dtype=torch.float8_e4m3fn)
    page_table = torch.tensor([[0, 1]], dtype=torch.int32)
    cache_seqlens = torch.tensor([128], dtype=torch.int32)
    return _attention_mla_pkg.mla_decode_with_kvcache(
        q=q,
        kv_cache=kv_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=300_000,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=192**-0.5,
    )


def _attention_mla_decode_fp8q_k3() -> object:
    q = torch.empty((1, 1, 12, 576), dtype=torch.float8_e4m3fn)
    kv_cache = torch.empty((2, 64, 1, 576), dtype=torch.float8_e4m3fn)
    page_table = torch.tensor([[0, 1]], dtype=torch.int32)
    cache_seqlens = torch.tensor([128], dtype=torch.int32)
    return _attention_mla_pkg.mla_decode_with_kvcache(
        q=q,
        kv_cache=kv_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=300_000,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=192**-0.5,
    )


def _attention_mla_decode_fp8q_unsupported_heads() -> object:
    q = torch.empty((1, 1, 32, 576), dtype=torch.float8_e4m3fn)
    kv_cache = torch.empty((2, 64, 1, 576), dtype=torch.float8_e4m3fn)
    page_table = torch.tensor([[0, 1]], dtype=torch.int32)
    cache_seqlens = torch.tensor([128], dtype=torch.int32)
    return _attention_mla_pkg.mla_decode_with_kvcache(
        q=q,
        kv_cache=kv_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=300_000,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=192**-0.5,
    )


def _attention_mla_decode_windowed_k3(
    q_dtype: torch.dtype, kv_dtype: torch.dtype
) -> object:
    # A DFlash2 draft block, flattened to one row per block position.
    q = torch.empty((5, 1, 12, 576), dtype=q_dtype)
    kv_cache = torch.empty((2, 64, 1, 576), dtype=kv_dtype)
    page_table = torch.tensor([[0, 1]] * 5, dtype=torch.int32)
    cache_seqlens = torch.full((5,), 128, dtype=torch.int32)
    return _attention_mla_pkg.mla_decode_with_kvcache(
        q=q,
        kv_cache=kv_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=300_000,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=192**-0.5,
        window_left=1023,
        noncausal_block_size=5,
    )


def _attention_mla_decode_projected_value_amd(
    heads: int = 12,
    *,
    batch: int = 1,
) -> object:
    q = torch.empty((batch, 1, heads, 576), dtype=torch.float8_e4m3fn)
    kv_cache = torch.empty((64, 64, 1, 576), dtype=torch.float8_e4m3fn)
    page_table = (
        torch.arange(64, dtype=torch.int32).view(1, 64).expand(batch, -1).contiguous()
    )
    cache_seqlens = torch.full((batch,), 4096, dtype=torch.int32)
    value_weight = torch.empty((heads, 512, 128), dtype=torch.bfloat16)
    out = torch.empty((batch, heads * 128), dtype=torch.bfloat16)
    return _attention_mla_pkg.mla_decode_with_kvcache(
        q=q,
        kv_cache=kv_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=4096,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=192**-0.5,
        value_weight=value_weight,
        out=out,
    )


def _attention_mla_project_value_amd(
    *,
    batch: int = 1,
    heads: int = 12,
    use_gate: bool = False,
) -> object:
    attention = torch.empty((batch, heads, 512), dtype=torch.bfloat16)
    weight = torch.empty((heads, 512, 128), dtype=torch.bfloat16)
    out = torch.empty((batch, heads * 128), dtype=torch.bfloat16)
    gate = torch.empty_like(out) if use_gate else None
    return _attention_mla_pkg.mla_project_value(
        attention,
        weight,
        gate=gate,
        out=out,
    )


def _mla_absorb_prologue_rows(
    tokens: int,
    heads: int,
    *,
    nope: int = 192,
    k_major: bool = True,
    row_width: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GLM-5.3's absorbing prologue operands: ``q_nope`` and ``q_pe`` inside
    ``q_b_proj``'s rows (``row_width`` channels a head) and ``w_kc``."""
    row_width = nope + 64 if row_width is None else row_width
    q = torch.empty((tokens, heads, row_width), dtype=torch.bfloat16, device="meta")
    weight = torch.empty((heads, 512, nope), dtype=torch.bfloat16, device="meta")
    w_kc = weight.transpose(1, 2) if k_major else weight.transpose(1, 2).contiguous()
    return q[..., :nope], q[..., nope : nope + 64], w_kc


def _attention_mla_absorb_prologue(
    tokens: int, *, heads: int = 16, rotary: bool = False, k_major: bool = True
) -> None:
    q_nope, q_pe, w_kc = _mla_absorb_prologue_rows(tokens, heads, k_major=k_major)
    latent = torch.empty((tokens, 1, 576), dtype=torch.bfloat16, device="meta")
    query = torch.empty((tokens, heads, 576), dtype=torch.bfloat16, device="meta")
    slots = torch.empty((tokens,), dtype=torch.int64, device="meta")
    launch = mla_rope_set_kv_buffer_args(
        positions=slots,
        q_rope=q_pe,
        k_rope=latent[..., 512:],
        cos_sin_cache=(
            torch.empty((4096, 64), dtype=torch.float32, device="meta")
            if rotary
            else None
        ),
        is_neox=False,
        fused_mla_set_kv_buffer_arg=FusedMLASetKVBufferArg(
            k_nope=latent[..., :512],
            kv_buffer=torch.empty((64, 64, 576), dtype=torch.bfloat16, device="meta"),
            cache_loc=slots,
            q_nope=None,
            sanitize=False,
            write_mask=None,
        ),
        q_rope_out=query[..., 512:],
    )
    _attention_mla_pkg.mla_absorb_prologue(
        launch, q_nope, w_kc, query[..., :512], solution=None, override=None
    )


def _attention_mla_normalize_project_query_gfx1250(heads: int = 12) -> object:
    query = torch.empty((1, 1536), dtype=torch.bfloat16)
    kv = torch.empty((1, 512), dtype=torch.bfloat16)
    query_norm_weight = torch.empty((1536,), dtype=torch.bfloat16)
    kv_norm_weight = torch.empty((512,), dtype=torch.bfloat16)
    projection_weight = torch.empty((heads * 192, 1536), dtype=torch.bfloat16)
    return _attention_mla_pkg.mla_normalize_project_query(
        query,
        kv,
        query_norm_weight,
        kv_norm_weight,
        projection_weight,
        eps=1e-6,
        prepare_absorbed_query=True,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
    )


def _attention_rel_prefill() -> object:
    q = torch.empty((4, 16, 64), dtype=torch.bfloat16)
    k = torch.empty((4, 8, 64), dtype=torch.bfloat16)
    v = torch.empty((4, 8, 64), dtype=torch.bfloat16)
    rel_logits = torch.empty((4, 16, 64), dtype=torch.bfloat16)
    cu_seqlens = torch.tensor([0, 4], dtype=torch.int32)
    return _attention_rmha_pkg.rel_mha_prefill(
        q,
        k,
        v,
        rel_logits,
        cu_seqlens,
        cu_seqlens_cpu=[0, 4],
        max_seqlen=4,
        softmax_scale=1.0 / 64,
        output_dtype=None,
    )


def _attention_rel_extend() -> object:
    q = torch.empty((4, 16, 64), dtype=torch.bfloat16)
    rel_logits = torch.empty((4, 16, 64), dtype=torch.bfloat16)
    cu_seqlens_q = torch.tensor([0, 2, 4], dtype=torch.int32)
    cu_seqlens_kv = torch.tensor([0, 64, 192], dtype=torch.int32)
    k_cache = torch.empty((8, 64, 8, 64), dtype=torch.bfloat16)
    v_cache = torch.empty((8, 64, 8, 64), dtype=torch.bfloat16)
    page_table = torch.empty((2, 4), dtype=torch.int32)
    cache_seqlens = torch.tensor([64, 128], dtype=torch.int32)
    return _attention_rmha_pkg.rel_mha_extend_with_kvcache(
        q=q,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_q=2,
        max_seqlen_k=128,
        rel_logits=rel_logits,
        softmax_scale=1.0 / 64,
        output_dtype=None,
    )


def _attention_rel_extend_page256_sliding() -> object:
    q = torch.empty((4, 16, 128), dtype=torch.bfloat16)
    rel_logits = torch.empty((4, 16, 512), dtype=torch.bfloat16)
    cu_seqlens_q = torch.tensor([0, 2, 4], dtype=torch.int32)
    cu_seqlens_kv = torch.tensor([0, 256, 768], dtype=torch.int32)
    k_cache = torch.empty((4, 256, 8, 128), dtype=torch.bfloat16)
    v_cache = torch.empty((4, 256, 8, 128), dtype=torch.bfloat16)
    page_table = torch.empty((2, 3), dtype=torch.int32)
    cache_seqlens = torch.tensor([256, 512], dtype=torch.int32)
    return _attention_rmha_pkg.rel_mha_extend_with_kvcache(
        q=q,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_q=2,
        max_seqlen_k=512,
        rel_logits=rel_logits,
        window_left=255,
        softmax_scale=1.0 / 128,
        output_dtype=None,
    )


def _attention_rel_decode() -> object:
    q = torch.empty((2, 16, 64), dtype=torch.bfloat16)
    rel_logits = torch.empty((2, 16, 64), dtype=torch.bfloat16)
    k_cache = torch.empty((8, 64, 8, 64), dtype=torch.bfloat16)
    v_cache = torch.empty((8, 64, 8, 64), dtype=torch.bfloat16)
    page_table = torch.empty((2, 4), dtype=torch.int32)
    cache_seqlens = torch.tensor([64, 128], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 1, 2], dtype=torch.int32)
    return _attention_rmha_pkg.rel_mha_decode_with_kvcache(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=128,
        rel_logits=rel_logits,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=1,
        softmax_scale=1.0 / 64,
        output_dtype=None,
        return_lse=False,
        gate=None,
        sink=None,
    )


def _attention_rel_decode_page128_sliding() -> object:
    q = torch.empty((2, 16, 128), dtype=torch.bfloat16)
    rel_logits = torch.empty((2, 16, 128), dtype=torch.bfloat16)
    k_cache = torch.empty((4, 128, 8, 128), dtype=torch.bfloat16)
    v_cache = torch.empty((4, 128, 8, 128), dtype=torch.bfloat16)
    page_table = torch.empty((2, 2), dtype=torch.int32)
    cache_seqlens = torch.tensor([128, 256], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 1, 2], dtype=torch.int32)
    return _attention_rmha_pkg.rel_mha_decode_with_kvcache(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=256,
        rel_logits=rel_logits,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=1,
        window_left=127,
        softmax_scale=1.0 / 128,
        output_dtype=None,
        return_lse=False,
        gate=None,
        sink=None,
    )


def _attention_rel_decode_multiquery(window_left: int) -> object:
    batch = 2
    prediction = 4
    q = torch.empty((batch * prediction, 8, 128), dtype=torch.bfloat16)
    rel_logits = torch.empty((batch * prediction, 8, 512), dtype=torch.bfloat16)
    k_cache = torch.empty((12, 128, 2, 128), dtype=torch.bfloat16)
    v_cache = torch.empty((12, 128, 2, 128), dtype=torch.bfloat16)
    page_table = torch.empty((batch, 6), dtype=torch.int32)
    cache_seqlens = torch.tensor([300, 641], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, prediction, 2 * prediction], dtype=torch.int32)
    return _attention_rmha_pkg.rel_mha_decode_with_kvcache(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=641,
        rel_logits=rel_logits,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=prediction,
        window_left=window_left,
        softmax_scale=1.0 / 128,
        output_dtype=None,
        return_lse=False,
        gate=None,
        sink=None,
    )


def _attention_rel_decode_multiquery_sliding() -> object:
    return _attention_rel_decode_multiquery(window_left=511)


def _attention_rel_decode_multiquery_full() -> object:
    return _attention_rel_decode_multiquery(window_left=-1)


def _attention_rel_decode_page256_sliding() -> object:
    q = torch.empty((2, 16, 128), dtype=torch.bfloat16)
    rel_logits = torch.empty((2, 16, 512), dtype=torch.bfloat16)
    k_cache = torch.empty((4, 256, 8, 128), dtype=torch.bfloat16)
    v_cache = torch.empty((4, 256, 8, 128), dtype=torch.bfloat16)
    page_table = torch.empty((2, 2), dtype=torch.int32)
    cache_seqlens = torch.tensor([256, 512], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 1, 2], dtype=torch.int32)
    return _attention_rmha_pkg.rel_mha_decode_with_kvcache(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=512,
        rel_logits=rel_logits,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=1,
        window_left=255,
        softmax_scale=1.0 / 128,
        output_dtype=None,
        return_lse=False,
        gate=None,
        sink=None,
    )


def _attention_dsa_decode() -> object:
    q = torch.empty((2, 8, 576), dtype=torch.bfloat16)
    sparse_kv_cache = torch.empty((64, 656), dtype=torch.uint8)
    topk_slots = torch.empty((2, 512), dtype=torch.int32)
    topk_lens = torch.empty((2,), dtype=torch.int32)
    return _attention_dsa_pkg.dsa_decode(
        slot_order="selection",
        q=q,
        kv_cache=None,
        sparse_kv_cache=sparse_kv_cache,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=64,
        qk_nope_head_dim=192,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=1.0,
        page_size=64,
    )


def _attention_dsv41_dense_prefill(width: int, heads: int) -> object:
    q = torch.empty((1, heads, 512), dtype=torch.bfloat16)
    kv = torch.empty((width, 512), dtype=torch.bfloat16)
    indices = torch.arange(width, dtype=torch.int32).unsqueeze(0)
    lens = torch.tensor([width], dtype=torch.int32)
    attn_sink = torch.empty((heads,), dtype=torch.float32)
    return _attention_dsv41_pkg.dense_prefill(
        q,
        kv,
        indices,
        lens,
        attn_sink,
        512**-0.5,
        out=None,
        lse=None,
        override=None,
        solution=None,
    )


def _attention_dsv41_dense_prefill_short() -> object:
    return _attention_dsv41_dense_prefill(128, 16)


def _attention_dsv41_dense_prefill_h64() -> object:
    return _attention_dsv41_dense_prefill(640, 64)


def _attention_dsv41_dense_prefill_i64() -> object:
    q = torch.empty((1, 16, 512), dtype=torch.bfloat16)
    kv = torch.empty((640, 512), dtype=torch.bfloat16)
    return _attention_dsv41_pkg.dense_prefill(
        q,
        kv,
        torch.arange(640, dtype=torch.int32).unsqueeze(0),
        torch.tensor([640], dtype=torch.int64),
        torch.empty((16,), dtype=torch.float32),
        512**-0.5,
        out=None,
        lse=None,
        override=None,
        solution=None,
    )


def _attention_dsv41_dense_prefill_e4m3(width: int, heads: int) -> object:
    q = torch.empty((1, heads, 512), dtype=torch.bfloat16)
    kv = torch.empty((width, 512), dtype=torch.float8_e4m3fn)
    return _attention_dsv41_pkg.dense_prefill(
        q,
        kv,
        torch.arange(width, dtype=torch.int32).unsqueeze(0),
        torch.tensor([width], dtype=torch.int32),
        torch.empty((heads,), dtype=torch.float32),
        512**-0.5,
        out=None,
        lse=None,
        override=None,
        solution=None,
    )


def _attention_dsa_decode_fp8_dense_rank128_q4(
    dtype: torch.dtype = torch.float8_e4m3fn,
) -> object:
    q = torch.empty((2, 4, 8, 192), dtype=dtype)
    kv_cache = torch.empty((64, 192), dtype=dtype)
    topk_slots = torch.empty((8, 2048), dtype=torch.int32)
    topk_lens = torch.empty((8,), dtype=torch.int32)
    return _attention_dsa_pkg.dsa_decode(
        slot_order="selection",
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=64,
        qk_nope_head_dim=128,
        kv_lora_rank=128,
        qk_rope_head_dim=64,
        softmax_scale=1.0,
        page_size=64,
        q_len_per_req=4,
    )


def _attention_dsa_decode_fp8_e5m2_dense_rank128_q4() -> object:
    return _attention_dsa_decode_fp8_dense_rank128_q4(torch.float8_e5m2)


def _attention_dsa_decode_fp8_dense_rank512(
    dtype: torch.dtype = torch.float8_e4m3fn,
) -> object:
    q = torch.empty((2, 4, 8, 576), dtype=dtype)
    kv_cache = torch.empty((64, 576), dtype=dtype)
    topk_slots = torch.empty((8, 2048), dtype=torch.int32)
    topk_lens = torch.empty((8,), dtype=torch.int32)
    return _attention_dsa_pkg.dsa_decode(
        slot_order="selection",
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=64,
        qk_nope_head_dim=192,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=1.0,
        page_size=64,
        q_len_per_req=4,
    )


def _attention_dsa_decode_fp8_e5m2_dense_rank512() -> object:
    return _attention_dsa_decode_fp8_dense_rank512(torch.float8_e5m2)


def _attention_dsa_decode_fp8_sparse_rank512(
    dtype: torch.dtype = torch.float8_e4m3fn,
) -> object:
    q = torch.empty((2, 4, 8, 576), dtype=dtype)
    sparse_kv_cache = torch.empty((64, 656), dtype=torch.uint8)
    topk_slots = torch.empty((8, 2048), dtype=torch.int32)
    topk_lens = torch.empty((8,), dtype=torch.int32)
    return _attention_dsa_pkg.dsa_decode(
        slot_order="selection",
        q=q,
        kv_cache=None,
        sparse_kv_cache=sparse_kv_cache,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=64,
        qk_nope_head_dim=192,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=1.0,
        page_size=64,
        q_len_per_req=4,
    )


def _attention_dsa_decode_fp8_e5m2_sparse_rank512() -> object:
    return _attention_dsa_decode_fp8_sparse_rank512(torch.float8_e5m2)


def _attention_dsa_decode_glm53_flash_bf16_dense() -> object:
    q = torch.empty((4, 16, 512), dtype=torch.bfloat16)
    kv_cache = torch.empty((2051, 512), dtype=torch.bfloat16)
    topk_slots = torch.empty((4, 2051), dtype=torch.int32)
    topk_lens = torch.empty((4,), dtype=torch.int32)
    return _attention_dsa_pkg.dsa_decode(
        slot_order="selection",
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=2051,
        qk_nope_head_dim=256,
        kv_lora_rank=512,
        qk_rope_head_dim=0,
        softmax_scale=1.0,
        page_size=64,
        q_len_per_req=4,
        logit_cap=0.0,
        k_scale=1.0,
        return_lse=False,
        out=None,
        override=None,
        solution=None,
        kv_seq_lens=None,
    )


def _attention_dsa_prefill() -> object:
    q = torch.empty((2, 8, 576), dtype=torch.bfloat16)
    sparse_kv_cache = torch.empty((64, 656), dtype=torch.uint8)
    topk_slots = torch.empty((2, 512), dtype=torch.int32)
    topk_lens = torch.empty((2,), dtype=torch.int32)
    return _attention_dsa_pkg.dsa_prefill(
        slot_order="selection",
        q=q,
        kv_cache=None,
        sparse_kv_cache=sparse_kv_cache,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=64,
        qk_nope_head_dim=192,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=1.0,
        page_size=64,
    )


def _attention_dsa_prefill_glm53_flash_bf16_dense() -> object:
    q = torch.empty((1, 16, 512), dtype=torch.bfloat16)
    kv_cache = torch.empty((2051, 512), dtype=torch.bfloat16)
    topk_slots = torch.empty((1, 2051), dtype=torch.int32)
    topk_lens = torch.empty((1,), dtype=torch.int32)
    return _attention_dsa_pkg.dsa_prefill(
        slot_order="selection",
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=2051,
        qk_nope_head_dim=256,
        kv_lora_rank=512,
        qk_rope_head_dim=0,
        softmax_scale=1.0,
        page_size=64,
    )


def _attention_dsa_prefill_glm53_flash_fp8_dense(
    dtype: torch.dtype = torch.float8_e4m3fn,
) -> object:
    q = torch.empty((1, 16, 512), dtype=dtype)
    kv_cache = torch.empty((2051, 512), dtype=dtype)
    topk_slots = torch.empty((1, 2051), dtype=torch.int32)
    topk_lens = torch.empty((1,), dtype=torch.int32)
    return _attention_dsa_pkg.dsa_prefill(
        slot_order="selection",
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=2051,
        qk_nope_head_dim=256,
        kv_lora_rank=512,
        qk_rope_head_dim=0,
        softmax_scale=1.0,
        page_size=64,
    )


def _attention_dsa_prefill_glm53_flash_fp8_e5m2_dense() -> object:
    return _attention_dsa_prefill_glm53_flash_fp8_dense(torch.float8_e5m2)


def _attention_dsa_prefill_fp8_dense(
    dtype: torch.dtype = torch.float8_e4m3fn,
) -> object:
    q = torch.empty((2, 8, 576), dtype=dtype)
    kv_cache = torch.empty((64, 576), dtype=dtype)
    topk_slots = torch.empty((2, 1024), dtype=torch.int32)
    topk_lens = torch.empty((2,), dtype=torch.int32)
    return _attention_dsa_pkg.dsa_prefill(
        slot_order="selection",
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=64,
        qk_nope_head_dim=192,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=1.0,
        page_size=64,
    )


def _attention_dsa_prefill_fp8_e5m2_dense() -> object:
    return _attention_dsa_prefill_fp8_dense(torch.float8_e5m2)


def _attention_dsa_decode_fp8_dense_rank128() -> object:
    q = torch.empty((2, 8, 192), dtype=torch.float8_e4m3fn)
    kv_cache = torch.empty((64, 192), dtype=torch.float8_e4m3fn)
    topk_slots = torch.empty((2, 2048), dtype=torch.int32)
    topk_lens = torch.empty((2,), dtype=torch.int32)
    return _attention_dsa_pkg.dsa_decode(
        slot_order="selection",
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=2048,
        qk_nope_head_dim=128,
        kv_lora_rank=128,
        qk_rope_head_dim=64,
        softmax_scale=1.0,
        page_size=64,
    )


def _attention_dsa_prefill_bf16_dense_rank128() -> object:
    q = torch.empty((2, 8, 192), dtype=torch.bfloat16)
    kv_cache = torch.empty((64, 192), dtype=torch.bfloat16)
    topk_slots = torch.empty((2, 1024), dtype=torch.int32)
    topk_lens = torch.empty((2,), dtype=torch.int32)
    return _attention_dsa_pkg.dsa_prefill(
        slot_order="selection",
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=1024,
        qk_nope_head_dim=192,
        kv_lora_rank=128,
        qk_rope_head_dim=64,
        softmax_scale=1.0,
        page_size=64,
    )


def _attention_dsa_prefill_fp8_dense_rank128() -> object:
    q = torch.empty((2, 8, 192), dtype=torch.float8_e4m3fn)
    kv_cache = torch.empty((64, 192), dtype=torch.float8_e4m3fn)
    topk_slots = torch.empty((2, 1024), dtype=torch.int32)
    topk_lens = torch.empty((2,), dtype=torch.int32)
    return _attention_dsa_pkg.dsa_prefill(
        slot_order="selection",
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=1024,
        qk_nope_head_dim=128,
        kv_lora_rank=128,
        qk_rope_head_dim=64,
        softmax_scale=1.0,
        page_size=64,
    )


def _attention_dsa_prefill_fp8_packed_rank512() -> object:
    q = torch.empty((2, 8, 576), dtype=torch.float8_e4m3fn)
    sparse_kv_cache = torch.empty((64, 656), dtype=torch.uint8)
    topk_slots = torch.empty((2, 1024), dtype=torch.int32)
    topk_lens = torch.empty((2,), dtype=torch.int32)
    return _attention_dsa_pkg.dsa_prefill(
        slot_order="selection",
        q=q,
        kv_cache=None,
        sparse_kv_cache=sparse_kv_cache,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=1024,
        qk_nope_head_dim=192,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=1.0,
        page_size=64,
    )


def _attention_dsv41_index_topk(
    heads: int, process_group: object, row_bytes: int
) -> object:
    q = torch.empty((2, heads, 128), dtype=torch.bfloat16)
    return _attention_dsv41_pkg.index_topk(
        q,
        torch.empty((2, heads), dtype=torch.bfloat16),
        torch.empty((4, 64, row_bytes), dtype=torch.uint8),
        torch.zeros((2, 4), dtype=torch.int32),
        torch.tensor([64, 32], dtype=torch.int32),
        None,
        512,
        0,
        8,
        2,
        64,
        process_group,
        None,
        None,
    )


def _attention_dsa_decode_topk(*, weights_dtype: torch.dtype = torch.float32) -> object:
    q = torch.empty((2, 2, 128), dtype=torch.bfloat16)
    weights = torch.empty((2, 2), dtype=weights_dtype)
    index_k = torch.zeros((128, 132), dtype=torch.uint8)
    seq_lens = torch.tensor([64, 64], dtype=torch.int32)
    block_table = torch.zeros((2, 1), dtype=torch.int32)
    plan = make_dsa_decode_plan(
        q,
        weights,
        seq_lens,
        index_k,
        page_size=64,
        topk=512,
        batch_invariant=False,
        slot_order="selection",
        logits_dtype=torch.float32,
    )
    return _attention_dsa_pkg.dsa_decode_topk(
        q,
        weights,
        seq_lens,
        block_table,
        plan=plan,
        index_k_cache=index_k,
        softmax_scale=1.0,
    )


def _attention_dsa_decode_topk_bf16_weights() -> object:
    return _attention_dsa_decode_topk(weights_dtype=torch.bfloat16)


def _attention_dsa_decode_topk_logical() -> object:
    q = torch.empty((2, 2, 128), dtype=torch.bfloat16)
    weights = torch.empty((2, 2), dtype=torch.float32)
    seq_lens = torch.tensor([64, 64], dtype=torch.int32)
    index_k_cache = torch.zeros((128, 132), dtype=torch.uint8)
    plan = make_dsa_decode_plan(
        q,
        weights,
        seq_lens,
        index_k_cache,
        page_size=64,
        topk=512,
        batch_invariant=False,
        topk_layout="logical_offsets",
        slot_order="selection",
        logits_dtype=torch.float32,
    )
    return _attention_dsa_pkg.dsa_decode_topk(
        q,
        weights,
        seq_lens,
        torch.zeros((2, 1), dtype=torch.int32),
        plan=plan,
        index_k_cache=index_k_cache,
        softmax_scale=1.0,
        block_table_base_offsets=torch.tensor([3, 5], dtype=torch.int32),
    )


def _attention_dsa_prefill_topk(
    *,
    page_size: int = 64,
    solution: str | None = None,
    override: str | None = None,
    weights_dtype: torch.dtype = torch.float32,
) -> object:
    q = torch.empty((2, 2, 128), dtype=torch.bfloat16)
    weights = torch.empty((2, 2), dtype=weights_dtype)
    index_k = torch.zeros((128, 132), dtype=torch.uint8)
    kv_workspace_slots = torch.arange(64, dtype=torch.int64)
    row_starts = torch.tensor([0, 8], dtype=torch.int32)
    row_ends = torch.tensor([8, 16], dtype=torch.int32)
    return _attention_dsa_pkg.dsa_prefill_topk(
        q,
        weights,
        kv_workspace_slots,
        row_starts,
        row_ends,
        topk=512,
        softmax_scale=1.0,
        batch_invariant=False,
        index_k_cache=index_k,
        page_size=page_size,
        solution=solution,
        override=override,
        slot_order="selection",
        logits_dtype=torch.float32,
    )


def _attention_dsa_prefill_topk_bf16_weights() -> object:
    return _attention_dsa_prefill_topk(weights_dtype=torch.bfloat16)


def _attention_kpool_prefill_select_pools() -> object:
    tokens = 2
    return _attention_kpool_pkg.kpool_prefill_select_pools(
        torch.empty((tokens, 32, 128), dtype=torch.bfloat16),
        torch.zeros((2, 16 * 132), dtype=torch.uint8),
        torch.empty((tokens, 32), dtype=torch.bfloat16),
        torch.zeros((tokens, 32), dtype=torch.int32),
        req_ids=torch.arange(tokens, dtype=torch.int32),
        causal_lens=torch.full((tokens,), 2048, dtype=torch.int32),
        pool_workspace_slots=torch.arange(1024, dtype=torch.int64),
        row_starts=torch.tensor((0, 512), dtype=torch.int32),
        row_ends=torch.tensor((512, 1024), dtype=torch.int32),
        max_num_pools=512,
        pool_size=4,
        page_size=16,
        topk_pools=512,
        softmax_scale=128**-0.5,
        apply_relu=True,
        max_logits_bytes=None,
    )


def _attention_kpool_decode_select_candidates() -> object:
    tokens = 4
    return _attention_kpool_pkg.kpool_decode_select_candidates(
        torch.empty((tokens, 32, 128), dtype=torch.bfloat16),
        torch.zeros((2, 16 * 132), dtype=torch.uint8),
        torch.empty((tokens, 32), dtype=torch.bfloat16),
        torch.full((1,), 4096, dtype=torch.int32),
        torch.zeros((1, 64), dtype=torch.int32),
        part=1,
        num_parts=4,
        pool_size=4,
        page_size=16,
        topk_pools=512,
        softmax_scale=128**-0.5,
        q_len_per_req=4,
        apply_relu=True,
        max_seq_len=4096,
    )


def _attention_kpool_expand_pools() -> object:
    tokens = 2
    return _attention_kpool_pkg.kpool_expand_pools(
        torch.zeros((tokens, 512), dtype=torch.int32),
        torch.full((tokens,), 2051, dtype=torch.int32),
        torch.zeros((tokens,), dtype=torch.int32),
        torch.zeros((1, 64), dtype=torch.int32),
        pool_size=4,
        kv_page_size=64,
        append_tail=True,
        out=None,
        lens_out=None,
    )


def _attention_kpool_decode_expand_pools() -> object:
    return _attention_kpool_pkg.kpool_decode_expand_pools(
        torch.zeros((4, 512), dtype=torch.int32),
        torch.full((1,), 4096, dtype=torch.int32),
        torch.zeros((1, 64), dtype=torch.int32),
        q_len_per_req=4,
        pool_size=4,
        kv_page_size=64,
        append_tail=True,
        out=None,
        lens_out=None,
    )


def _attention_kpool_prefill_topk(prefill_plan: bool) -> object:
    tokens = 2
    q = torch.empty((tokens, 32, 128), dtype=torch.bfloat16)
    pooled_k_cache = torch.zeros((2, 16 * 132), dtype=torch.uint8)
    weights = torch.empty((tokens, 32), dtype=torch.float32)
    positions = torch.full((tokens,), 2047, dtype=torch.int32)
    query_start_loc = torch.arange(tokens + 1, dtype=torch.int32)
    index_block_table = torch.zeros((tokens, 32), dtype=torch.int32)
    kv_block_table = torch.zeros((tokens, 32), dtype=torch.int32)
    plan_kwargs: dict[str, torch.Tensor | int | None]
    if prefill_plan:
        plan_kwargs = {
            "req_ids": torch.arange(tokens, dtype=torch.int32),
            "causal_lens": positions + 1,
            "pool_workspace_slots": torch.arange(1024, dtype=torch.int64),
            "row_starts": torch.tensor((0, 512), dtype=torch.int32),
            "row_ends": torch.tensor((512, 1024), dtype=torch.int32),
            "max_num_pools": 512,
        }
    else:
        plan_kwargs = {
            "req_ids": None,
            "causal_lens": None,
            "pool_workspace_slots": None,
            "row_starts": None,
            "row_ends": None,
            "max_num_pools": None,
        }
    return _attention_kpool_pkg.kpool_prefill_topk(
        q,
        pooled_k_cache,
        weights,
        positions,
        query_start_loc,
        index_block_table,
        kv_block_table,
        pool_size=4,
        page_size=16,
        kv_page_size=64,
        topk_pools=512,
        softmax_scale=128**-0.5,
        apply_relu=True,
        append_tail=True,
        chunk_pools=8192,
        max_logits_bytes=None,
        out=None,
        lens_out=None,
        **plan_kwargs,
    )


def _attention_dsa_decode_topk_standard(
    index_heads: int,
    q_dtype: torch.dtype = torch.bfloat16,
    index_k_layout: str = "packed",
) -> object:
    q = torch.empty((2, index_heads, 128), dtype=q_dtype)
    q_scales = (
        torch.ones((2, index_heads), dtype=torch.float32)
        if q_dtype == torch.float8_e4m3fn
        else None
    )
    index_k_cache = (
        torch.zeros((128, 132), dtype=torch.uint8)
        if index_k_layout == "packed"
        else torch.zeros((2, 64 * 132), dtype=torch.uint8)
    )
    weights = torch.empty((2, index_heads), dtype=torch.bfloat16)
    seq_lens = torch.tensor([64, 64], dtype=torch.int32)
    plan = make_dsa_decode_plan(
        q,
        weights,
        seq_lens,
        index_k_cache,
        page_size=64,
        topk=512,
        batch_invariant=False,
        slot_order="selection",
        logits_dtype=torch.float32,
    )
    return _attention_dsa_pkg.dsa_decode_topk(
        q,
        weights,
        seq_lens,
        torch.zeros((2, 1), dtype=torch.int32),
        plan=plan,
        index_k_cache=index_k_cache,
        softmax_scale=1.0,
        q_scales=q_scales,
    )


def _attention_dsa_prefill_topk_standard(
    index_heads: int,
    q_dtype: torch.dtype = torch.bfloat16,
    index_k_layout: str = "packed",
) -> object:
    q = torch.empty((2, index_heads, 128), dtype=q_dtype)
    q_scales = (
        torch.ones((2, index_heads), dtype=torch.float32)
        if q_dtype == torch.float8_e4m3fn
        else None
    )
    index_k_cache = (
        torch.zeros((128, 132), dtype=torch.uint8)
        if index_k_layout == "packed"
        else torch.zeros((2, 64 * 132), dtype=torch.uint8)
    )
    return _attention_dsa_pkg.dsa_prefill_topk(
        q,
        torch.empty((2, index_heads), dtype=torch.float32),
        torch.arange(64, dtype=torch.int64),
        torch.tensor([0, 8], dtype=torch.int32),
        torch.tensor([8, 16], dtype=torch.int32),
        topk=512,
        softmax_scale=1.0,
        batch_invariant=False,
        index_k_cache=index_k_cache,
        page_size=64,
        q_scales=q_scales,
        slot_order="selection",
        logits_dtype=torch.float32,
    )


def _attention_dsa_decode_topk_bf16_plane(
    index_heads: int, weights_dtype: torch.dtype
) -> object:
    q = torch.empty((2, index_heads, 128), dtype=torch.bfloat16)
    weights = torch.empty((2, index_heads), dtype=weights_dtype)
    seq_lens = torch.tensor([64, 64], dtype=torch.int32)
    index_k_cache = torch.zeros((128, 128), dtype=torch.bfloat16)
    plan = make_dsa_decode_plan(
        q,
        weights,
        seq_lens,
        index_k_cache,
        page_size=64,
        topk=512,
        batch_invariant=False,
        slot_order="selection",
        logits_dtype=torch.float32,
    )
    return _attention_dsa_pkg.dsa_decode_topk(
        q,
        weights,
        seq_lens,
        torch.zeros((2, 1), dtype=torch.int32),
        plan=plan,
        index_k_cache=index_k_cache,
        softmax_scale=1.0,
    )


def _attention_dsa_prefill_topk_bf16_plane(
    index_heads: int, weights_dtype: torch.dtype
) -> object:
    return _attention_dsa_pkg.dsa_prefill_topk(
        torch.empty((2, index_heads, 128), dtype=torch.bfloat16),
        torch.empty((2, index_heads), dtype=weights_dtype),
        torch.arange(64, dtype=torch.int64),
        torch.tensor([0, 8], dtype=torch.int32),
        torch.tensor([8, 16], dtype=torch.int32),
        topk=512,
        softmax_scale=1.0,
        batch_invariant=False,
        index_k_cache=torch.zeros((128, 128), dtype=torch.bfloat16),
        page_size=64,
        slot_order="selection",
        logits_dtype=torch.float32,
    )


@pytest.mark.parametrize("index_heads", [32, 64])
@pytest.mark.parametrize("mode", ["decode", "prefill"])
def test_dsa_topk_selection_receives_index_heads(
    monkeypatch: pytest.MonkeyPatch,
    fresh_registry,
    index_heads: int,
    mode: str,
) -> None:
    """The public request exposes head count for exact DSA registrations."""
    captured: dict[str, object] = {}

    class _SelectedKernel:
        name = "test_dsa_topk"

        def __call__(self, **kwargs):
            tokens = kwargs["q"].shape[0]
            topk = int(kwargs["topk"])
            return (
                torch.full((tokens, topk), -1, dtype=torch.int32),
                torch.zeros((tokens,), dtype=torch.int32),
            )

    KernelRegistry.get().register(
        KernelSpec(
            name="test_dsa_topk",
            family="attention",
            mode=f"dsa_{mode}_topk",
            solution="test",
            traits={"logits_dtype": frozenset({torch.float32})},
        ),
        _SelectedKernel(),
    )

    def select_dsa_topk(*args, **kwargs):
        captured.update(kwargs["traits"])
        return _SelectedKernel()

    monkeypatch.setattr(_attention_dsa_pkg, "select_kernel", select_dsa_topk)
    q = torch.empty((1, index_heads, 128), dtype=torch.bfloat16)
    weights = torch.empty((1, index_heads), dtype=torch.float32)
    index_k_cache = torch.empty((64, 132), dtype=torch.uint8)

    if mode == "decode":
        seq_lens = torch.tensor([1], dtype=torch.int32)
        make_dsa_decode_plan(
            q,
            weights,
            seq_lens,
            index_k_cache,
            page_size=64,
            topk=1,
            batch_invariant=False,
            slot_order="selection",
            logits_dtype=torch.float32,
        )
    else:
        _attention_dsa_pkg.dsa_prefill_topk(
            q,
            weights,
            torch.tensor([0], dtype=torch.int64),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int32),
            topk=1,
            softmax_scale=1.0,
            batch_invariant=False,
            index_k_cache=index_k_cache,
            page_size=64,
            slot_order="selection",
            logits_dtype=torch.float32,
        )

    assert captured["index_heads"] == index_heads


@pytest.mark.parametrize("declares_feature", [True, False])
def test_dsa_prefill_topk_forwards_cpu_candidate_lens_by_registered_feature(
    fresh_registry, h100_platform, declares_feature: bool
) -> None:
    """The optional host mirror reaches exactly the leaves registered with
    ``CANDIDATE_LENS_CPU_FEATURE``; the facade reads the registration, so a
    ``*args, **kwargs`` wrapper whose launcher cannot take the keyword never
    sees it, and selection is unaffected either way."""
    from tokenspeed_kernel.registry import KernelSpec
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    _ = fresh_registry
    captured: dict[str, object] = {}
    empty = (
        torch.full((2, 1), -1, dtype=torch.int32),
        torch.zeros((2,), dtype=torch.int32),
    )

    def launcher(*, q, candidate_lens_cpu=None, **kwargs):
        captured["candidate_lens_cpu"] = candidate_lens_cpu
        return empty

    def leaf(*args, **kwargs):
        # Opaque wrapper, as the AMD gluon registrations are.
        return launcher(*args, **kwargs)

    features = {"batch_invariant"}
    if declares_feature:
        features.add(_attention_dsa_pkg.CANDIDATE_LENS_CPU_FEATURE)
    KernelRegistry.get().register(
        KernelSpec(
            name="unit_dsa_prefill_topk",
            family="attention",
            mode="dsa_prefill_topk",
            solution="unit",
            features=frozenset(features),
            format_signatures=frozenset(
                {
                    format_signature(
                        q=dense_tensor_format(torch.bfloat16),
                        weights=dense_tensor_format(torch.float32),
                    )
                }
            ),
            traits={
                "logits_dtype": frozenset({torch.float32}),
                "index_k_format": frozenset({"fp8_scaled"}),
            },
        ),
        leaf,
    )
    candidate_lens_cpu = torch.tensor([8, 16], dtype=torch.int64)

    real_platform = Platform.get()
    Platform.override(h100_platform)
    try:
        _attention_dsa_pkg.dsa_prefill_topk(
            torch.empty((2, 2, 128), dtype=torch.bfloat16),
            torch.empty((2, 2), dtype=torch.float32),
            torch.arange(16, dtype=torch.int64),
            torch.tensor([0, 0], dtype=torch.int32),
            torch.tensor([8, 16], dtype=torch.int32),
            topk=1,
            softmax_scale=1.0,
            batch_invariant=True,
            index_k_cache=torch.zeros((128, 132), dtype=torch.uint8),
            page_size=64,
            candidate_lens_cpu=candidate_lens_cpu,
            slot_order="selection",
            logits_dtype=torch.float32,
        )
    finally:
        Platform.override(real_platform)

    if declares_feature:
        assert captured["candidate_lens_cpu"] is candidate_lens_cpu
    else:
        assert captured["candidate_lens_cpu"] is None


def test_a_leaf_declares_the_workspace_rows_feature_iff_its_launcher_takes_rows() -> (
    None
):
    """``INDEX_K_WORKSPACE_ROWS_FEATURE`` is the registration's promise that the
    launcher takes index keys in workspace-row order (``index_k_fp8`` +
    ``index_k_scale`` or ``index_k_bf16``): every registered prefill top-k
    leaf declares it exactly when its signature names such a keyword. A
    plane-only launcher (the portable Triton leaf, the opaque ``**kwargs``
    gluon wrappers) names none and declares none, so the facade never selects
    it for rows."""
    registry = KernelRegistry.get()
    feature = _attention_dsa_pkg.INDEX_K_WORKSPACE_ROWS_FEATURE
    row_keywords = {"index_k_fp8", "index_k_scale", "index_k_bf16"}
    specs = registry.list_kernels("attention", "dsa_prefill_topk")
    assert specs
    for spec in specs:
        named = {
            name
            for name, parameter in inspect.signature(
                registry.get_impl(spec.name)
            ).parameters.items()
            if parameter.kind
            not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        }
        takes_rows = bool(named & row_keywords)
        assert (feature in spec.features) == takes_rows, (
            f"{spec.name}: declares={feature in spec.features}, "
            f"row keywords={sorted(named & row_keywords)}"
        )


def test_workspace_rows_fail_at_selection_without_a_declaring_leaf(
    h100_platform,
) -> None:
    """Forcing the portable Triton solution (the one an AMD or pre-Hopper
    platform has) for rows raises ``NoKernelFoundError`` from the facade
    instead of the leaf's own ``RuntimeError`` mid-forward."""
    spec = KernelRegistry.get().get_by_name("triton_dsa_prefill_topk_fp8")
    assert spec is not None
    assert _attention_dsa_pkg.INDEX_K_WORKSPACE_ROWS_FEATURE not in spec.features
    real_platform = Platform.get()
    Platform.override(h100_platform)
    try:
        with pytest.raises(kernel_NoKernelFoundError):
            _attention_dsa_pkg.dsa_prefill_topk(
                torch.empty((1, 32, 128), dtype=torch.bfloat16),
                torch.empty((1, 32), dtype=torch.float32),
                torch.arange(16, dtype=torch.int64),
                torch.tensor([0], dtype=torch.int32),
                torch.tensor([16], dtype=torch.int32),
                topk=512,
                softmax_scale=1.0,
                batch_invariant=False,
                index_k_fp8=torch.empty((16, 128), dtype=torch.float8_e4m3fn),
                index_k_scale=torch.ones((16, 1), dtype=torch.float32),
                solution="triton",
                slot_order="selection",
                logits_dtype=torch.float32,
            )
        with pytest.raises(kernel_NoKernelFoundError):
            _attention_dsa_pkg.dsa_prefill_topk(
                torch.empty((1, 32, 128), dtype=torch.bfloat16),
                torch.empty((1, 32), dtype=torch.float32),
                torch.arange(16, dtype=torch.int64),
                torch.tensor([0], dtype=torch.int32),
                torch.tensor([16], dtype=torch.int32),
                topk=512,
                softmax_scale=1.0,
                batch_invariant=False,
                index_k_fp8=torch.empty((16, 128), dtype=torch.float8_e4m3fn),
                index_k_scale=torch.ones((16, 1), dtype=torch.float32),
                solution="triton",
                slot_order="selection",
                logits_dtype=torch.float32,
            )
    finally:
        Platform.override(real_platform)


def test_deep_gemm_prefill_bound_resolution_preserves_both_host_inputs() -> None:
    from tokenspeed_kernel.ops.attention.dsa.deep_gemm import (
        _resolve_prefill_tile_max_seqlen_k,
    )

    candidate_lens = torch.tensor([3, 5], dtype=torch.int32)
    candidate_lens_cpu = torch.tensor([7, 11], dtype=torch.int64)

    assert (
        _resolve_prefill_tile_max_seqlen_k(
            candidate_lens,
            candidate_lens_cpu,
            start=0,
            end=2,
            max_seqlen_k=13,
        )
        == 11
    )
    assert (
        _resolve_prefill_tile_max_seqlen_k(
            candidate_lens,
            None,
            start=0,
            end=2,
            max_seqlen_k=13,
        )
        == 13
    )
    assert (
        _resolve_prefill_tile_max_seqlen_k(
            candidate_lens,
            None,
            start=0,
            end=2,
            max_seqlen_k=None,
        )
        == 5
    )


@pytest.mark.parametrize("mode", ["decode", "prefill"])
@pytest.mark.parametrize(
    ("cache", "expected"),
    [
        (torch.empty((64, 132), dtype=torch.uint8), "packed"),
        (torch.empty((1, 64 * 132), dtype=torch.uint8), "page_planar"),
    ],
)
def test_dsa_topk_selection_receives_cache_layout(
    monkeypatch: pytest.MonkeyPatch,
    fresh_registry,
    mode: str,
    cache: torch.Tensor,
    expected: str,
) -> None:
    captured: dict[str, object] = {}

    class _SelectedKernel:
        name = "test_dsa_topk"

        def __call__(self, **kwargs):
            tokens = kwargs["q"].shape[0]
            topk = int(kwargs["topk"])
            return (
                torch.full((tokens, topk), -1, dtype=torch.int32),
                torch.zeros((tokens,), dtype=torch.int32),
            )

    KernelRegistry.get().register(
        KernelSpec(
            name="test_dsa_topk",
            family="attention",
            mode=f"dsa_{mode}_topk",
            solution="test",
            traits={"logits_dtype": frozenset({torch.float32})},
        ),
        _SelectedKernel(),
    )

    def select_dsa_topk(*args, **kwargs):
        captured.update(kwargs["traits"])
        return _SelectedKernel()

    monkeypatch.setattr(_attention_dsa_pkg, "select_kernel", select_dsa_topk)
    q = torch.empty((1, 32, 128), dtype=torch.bfloat16)
    weights = torch.empty((1, 32), dtype=torch.float32)

    if mode == "decode":
        seq_lens = torch.tensor([1], dtype=torch.int32)
        make_dsa_decode_plan(
            q,
            weights,
            seq_lens,
            cache,
            page_size=64,
            topk=1,
            batch_invariant=False,
            slot_order="selection",
            logits_dtype=torch.float32,
        )
    else:
        _attention_dsa_pkg.dsa_prefill_topk(
            q,
            weights,
            torch.tensor([0], dtype=torch.int64),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int32),
            topk=1,
            softmax_scale=1.0,
            batch_invariant=False,
            index_k_cache=cache,
            page_size=64,
            slot_order="selection",
            logits_dtype=torch.float32,
        )

    assert captured["index_k_layout"] == expected


@pytest.mark.parametrize("missing", ["values", "scales"])
def test_dsa_prefill_topk_rejects_incomplete_workspace_rows(missing: str) -> None:
    inputs = {
        "index_k_fp8": torch.empty((1, 128), dtype=torch.float8_e4m3fn),
        "index_k_scale": torch.ones((1, 1), dtype=torch.float32),
    }
    inputs.pop("index_k_fp8" if missing == "values" else "index_k_scale")

    with pytest.raises(ValueError, match="must be provided together"):
        _attention_dsa_pkg.dsa_prefill_topk(
            torch.empty((1, 32, 128), dtype=torch.bfloat16),
            torch.empty((1, 32), dtype=torch.float32),
            torch.tensor([0], dtype=torch.int64),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int32),
            topk=1,
            softmax_scale=1.0,
            batch_invariant=False,
            page_size=64,
            **inputs,
            slot_order="selection",
            logits_dtype=torch.float32,
        )


@pytest.mark.parametrize("platform_fixture", ["h100_platform", "mi350_platform"])
def test_triton_dsa_decode_needs_no_schedule(platform_fixture, request):
    host = Platform.get()
    platform = request.getfixturevalue(platform_fixture)
    try:
        Platform.override(platform)
        decode_config = _attention_dsa_pkg.DSADecodeTopKConfig(
            page_size=64,
            index_k_format="fp8_scaled",
            index_k_layout="packed",
            index_heads=32,
            head_dim=128,
            topk=512,
            logits_dtype=torch.float32,
            q_dtype=torch.bfloat16,
            weights_dtype=torch.bfloat16,
            slot_order="selection",
            batch_invariant=False,
            forced_initial_local=False,
            topk_layout="global_slots",
        )
        plan = _attention_dsa_pkg.dsa_plan(
            config=decode_config,
            seq_lens_2d=torch.tensor([[64], [64]], dtype=torch.int32),
            solution="triton",
        )
        assert plan.solution == "triton"
        assert plan.schedule is None
    finally:
        Platform.override(host)


def _attention_merge_state() -> object:
    out_a = torch.empty((4, 16, 64), dtype=torch.bfloat16)
    out_b = torch.empty((4, 16, 64), dtype=torch.bfloat16)
    lse_a = torch.empty((4, 16), dtype=torch.float32)
    lse_b = torch.empty((4, 16), dtype=torch.float32)
    return _attention_pkg.attn_merge_state(out_a, lse_a, out_b, lse_b)


def _mhc_pre() -> object:
    residual = torch.empty((1, 4, 16), dtype=torch.bfloat16)
    fn = torch.empty((24, 64), dtype=torch.float32)
    hc_scale = torch.empty((3,), dtype=torch.float32)
    hc_base = torch.empty((24,), dtype=torch.float32)
    return kernel_mhc_pre(
        residual,
        fn,
        hc_scale,
        hc_base,
        1e-6,
        1e-6,
        2,
        norm_weight=None,
        norm_eps=None,
    )


def test_mhc_pre_preserves_positional_kernel_selection(monkeypatch) -> None:
    selected: dict[str, object] = {}

    def fake_select_kernel(*args, **kwargs):
        selected.update(kwargs)

        def kernel(*kernel_args):
            return kernel_args

        kernel.name = "fake_mhc_pre"
        return kernel

    monkeypatch.setattr(
        _residual_pkg,
        "select_kernel",
        fake_select_kernel,
    )
    residual = torch.empty((1, 4, 8), dtype=torch.bfloat16)
    fn = torch.empty((24, 32), dtype=torch.float32)
    hc_scale = torch.empty(3, dtype=torch.float32)
    hc_base = torch.empty(24, dtype=torch.float32)
    kernel_mhc_pre(
        residual,
        fn,
        hc_scale,
        hc_base,
        1e-6,
        1e-6,
        2,
        "legacy_override",
        "legacy_solution",
        norm_weight=None,
        norm_eps=None,
    )
    assert selected["override"] == "legacy_override"
    assert selected["solution"] == "legacy_solution"


@pytest.mark.parametrize(
    ("num_tokens", "expected"),
    [
        (1, "gluon_mhc_pre_decode_gfx950"),
        (64, "gluon_mhc_pre_decode_gfx950"),
        (65, "gluon_mhc_pre_decode_gfx950"),
        (256, "gluon_mhc_pre_decode_gfx950"),
        (257, "gluon_mhc_prefill_gfx950"),
        (1025, "gluon_mhc_prefill_gfx950"),
        (8193, "gluon_mhc_prefill_gfx950"),
        (131072, "triton_mhc_pre"),
    ],
)
def test_mhc_prefill_selects_gfx950_projection(
    mi350_platform: PlatformInfo, num_tokens: int, expected: str
) -> None:
    registry = KernelRegistry.get()
    if registry.get_by_name("gluon_mhc_prefill_gfx950") is None:
        pytest.skip("optional AMD kernel package is unavailable")

    real_platform = Platform.get()
    try:
        Platform.override(mi350_platform)
        registry.clear_cache()
        selected = select_kernel(
            "residual",
            "mhc_pre",
            format_signature(
                residual=dense_tensor_format(torch.bfloat16),
                fn=dense_tensor_format(torch.float32),
                hc_scale=dense_tensor_format(torch.float32),
                hc_base=dense_tensor_format(torch.float32),
            ),
            traits={
                "num_tokens": num_tokens,
                "buffer_offsets_fit_int32": num_tokens * 4 * 4096 < 2**31,
                "hc_mult": 4,
                "hidden_size": 4096,
                "sinkhorn_iters": 20,
            },
        )
    finally:
        Platform.override(real_platform)
        registry.clear_cache()

    assert selected.name == expected


def test_mhc_normalization_contract_is_explicit() -> None:
    parameters = inspect.signature(kernel_mhc_pre).parameters

    for name in ("norm_weight", "norm_eps"):
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters[name].default is inspect.Parameter.empty


@pytest.mark.parametrize(
    ("norm_weight", "norm_eps"),
    [
        (torch.empty(16, dtype=torch.bfloat16), None),
        (None, 1e-6),
    ],
)
def test_mhc_normalization_arguments_must_be_paired(
    monkeypatch, norm_weight: torch.Tensor | None, norm_eps: float | None
) -> None:
    def fail_select_kernel(*args, **kwargs):
        raise AssertionError("invalid normalization arguments reached kernel selection")

    monkeypatch.setattr(
        _residual_pkg,
        "select_kernel",
        fail_select_kernel,
    )
    residual = torch.empty((1, 4, 16), dtype=torch.bfloat16)
    fn = torch.empty((24, 64), dtype=torch.float32)
    hc_scale = torch.empty((3,), dtype=torch.float32)
    hc_base = torch.empty((24,), dtype=torch.float32)

    with pytest.raises(
        ValueError, match="norm_weight and norm_eps must be provided together"
    ):
        kernel_mhc_pre(
            residual,
            fn,
            hc_scale,
            hc_base,
            1e-6,
            1e-6,
            2,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
        )


def _mhc_post() -> object:
    hidden_states = torch.empty((1, 16), dtype=torch.bfloat16)
    residual = torch.empty((1, 4, 16), dtype=torch.bfloat16)
    post = torch.empty((1, 4, 1), dtype=torch.float32)
    comb = torch.empty((1, 4, 4), dtype=torch.float32)
    return kernel_mhc_post(hidden_states, residual, post, comb)


def _mhc_mixes() -> object:
    # The gfx950 projection is specialized to model hidden sizes.
    residual = torch.empty((1, 4, 4096), dtype=torch.bfloat16)
    weight = torch.empty((24, 4 * 4096), dtype=torch.float32)
    scale = torch.empty((3,), dtype=torch.float32)
    base = torch.empty((24,), dtype=torch.float32)
    return kernel_mhc_mixes(residual, weight, scale, base, 1e-6, 1e-6, 2)


def _mhc_apply_pre() -> object:
    residual = torch.empty((1, 4, 16), dtype=torch.bfloat16)
    pre = torch.empty((1, 4), dtype=torch.float32)
    return kernel_mhc_apply_pre(residual, pre, norm_weight=None, norm_eps=None)


def _mhc_apply_pre_fused_norm() -> object:
    residual = torch.empty((1, 4, 16), dtype=torch.bfloat16)
    pre = torch.empty((1, 4), dtype=torch.float32)
    norm_weight = torch.empty((16,), dtype=torch.bfloat16)
    return kernel_mhc_apply_pre(residual, pre, norm_weight=norm_weight, norm_eps=1e-6)


def _attention_gdn_chunk_prefill() -> object:
    q = torch.empty((1, 4, 16, 64), dtype=torch.bfloat16)
    k = torch.empty((1, 4, 16, 64), dtype=torch.bfloat16)
    v = torch.empty((1, 4, 16, 64), dtype=torch.bfloat16)
    g = torch.empty((1, 4, 16), dtype=torch.bfloat16)
    beta = torch.empty((1, 4, 16), dtype=torch.bfloat16)
    initial_state = torch.empty((1, 16, 64, 64), dtype=torch.bfloat16)
    cu_seqlens = torch.tensor([0, 4], dtype=torch.int32)
    return _attention_gdn_pkg.gdn_chunk_prefill(
        q,
        k,
        v,
        g,
        beta,
        scale=64**-0.5,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        qk_l2norm=True,
        solution="triton",
        num_householder=1,
        decay_lower_bound=None,
    )


def _sampling_argmax() -> object:
    if not torch.cuda.is_available():
        pytest.skip("argmax dispatches through kernel selection only for CUDA tensors")
    logits = torch.empty((4, 4096), dtype=torch.float32, device="cuda")
    return kernel_argmax(logits)


def _assert_moe_plan(plan: dict, *, apply: str, preprocessor: str | None) -> None:
    assert plan["apply_kernel_name"] == apply
    actual_preprocessor = plan["weight_preprocessor"]
    actual_name = (
        None
        if actual_preprocessor is None
        else getattr(actual_preprocessor, "__name__", repr(actual_preprocessor))
    )
    assert actual_name == preprocessor


@pytest.mark.parametrize(
    "platform_fixture,weight_dtype,deepep_mode,expected_apply",
    [
        (
            "b200_platform",
            "nvfp4",
            "low_latency",
            "flashinfer_cutedsl_deepep_nvfp4_moe_apply",
        ),
        ("b200_platform", "fp8", "auto", "deep_gemm_deepep_fp8_moe_apply"),
    ],
)
def test_deepep_selects_apply_kernel_by_weight_dtype_without_pinned_solution(
    platform_fixture: str,
    weight_dtype: str,
    deepep_mode: str,
    expected_apply: str,
    request: pytest.FixtureRequest,
) -> None:
    """DeepEP plans must resolve through traits, not a hardcoded solution.

    ``moe_plan`` used to force ``solution="flashinfer_cutedsl_deepep"``, which no
    kernel registers, so an unpinned DeepEP plan could never resolve. The
    ``supports_all_to_all_ep`` + ``weight_dtype`` traits are what select the
    kernel owning the dispatch/combine legs for each quantization.
    """
    registry = KernelRegistry.get()
    if registry.get_by_name(expected_apply) is None:
        pytest.skip(f"{expected_apply!r} is unavailable (optional backend missing)")

    platform = request.getfixturevalue(platform_fixture)
    real_platform = Platform.get()
    try:
        Platform.override(platform)
        registry.clear_cache()
        plan = kernel_moe_plan(
            weight_dtype,
            input_dtype=torch.bfloat16,
            activation="silu",
            a2a_backend="deepep",
            ep_size=2,
            ispp=256,
            fp8_scale_block_shape=(128, 128) if weight_dtype == "fp8" else None,
            internal_activation_dtype="input",
            process_group=object(),
            deepep_mode=deepep_mode,
            hidden=None,
            swiglu_form=None,
            activation_clamped=False,
            expert_id_repeats=False,
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
        )
    finally:
        Platform.override(real_platform)
        registry.clear_cache()

    assert plan["apply_kernel_name"] == expected_apply
    assert plan["a2a_backend"] == "deepep"


@pytest.mark.parametrize("deepep_mode", [None, "auto", "normal"])
def test_nvfp4_deepep_rejects_modes_without_normal_legs(
    deepep_mode: str | None,
    b200_platform,
) -> None:
    """The nvfp4 masked GEMMs cannot consume normal dispatch buffers."""
    registry = KernelRegistry.get()
    kernel_name = "flashinfer_cutedsl_deepep_nvfp4_moe_apply"
    if registry.get_by_name(kernel_name) is None:
        pytest.skip(f"{kernel_name!r} is unavailable (optional backend missing)")

    real_platform = Platform.get()
    try:
        Platform.override(b200_platform)
        registry.clear_cache()
        with pytest.raises(ValueError, match="does not support deepep_mode"):
            kernel_moe_plan(
                "nvfp4",
                input_dtype=torch.bfloat16,
                activation="silu",
                routing_mode="precomputed_topk",
                a2a_backend="deepep",
                ep_size=2,
                ispp=256,
                internal_activation_dtype="input",
                process_group=object(),
                deepep_mode=deepep_mode,
                hidden=None,
                swiglu_form=None,
                activation_clamped=False,
                expert_id_repeats=False,
                fast_math=True,
                combine_order="rank",
                features=frozenset(),
            )
    finally:
        Platform.override(real_platform)
        registry.clear_cache()


def test_moe_plan_rejects_persistent_workspace_for_ordinary_kernel(
    h100_platform,
) -> None:
    real_platform = Platform.get()
    try:
        Platform.override(h100_platform)
        KernelRegistry.get().clear_cache()
        with pytest.raises(ValueError, match="does not support persistent workspace"):
            kernel_moe_plan(
                "unquant",
                input_dtype=torch.bfloat16,
                activation="silu",
                routing_mode="precomputed_topk",
                a2a_backend=None,
                ep_size=1,
                ispp=128,
                internal_activation_dtype="input",
                persistent_max_num_tokens_per_gpu=16,
                solution="triton",
                hidden=128,
                swiglu_form=None,
                activation_clamped=False,
                expert_id_repeats=False,
                fast_math=True,
                combine_order="rank",
                features=frozenset(),
            )
    finally:
        Platform.override(real_platform)
        KernelRegistry.get().clear_cache()


def test_cake_mxfp4_situ_moe_serves_sm103_only(b200_platform, b300_platform) -> None:
    """Cake MXFP4 SiTU MoE serves SM103 only.

    FlashInfer builds the Cake kernels for sm_103a, which SM100 cannot load.
    """
    kernel_name = "flashinfer_cake_mxfp4_situ_routed_moe_apply"
    registry = KernelRegistry.get()
    if registry.get_by_name(kernel_name) is None:
        pytest.skip(f"{kernel_name!r} is unavailable (optional backend missing)")

    def plan_on(platform: PlatformInfo) -> dict:
        real_platform = Platform.get()
        try:
            Platform.override(platform)
            registry.clear_cache()
            return kernel_moe_plan(
                "mxfp4",
                input_dtype=torch.bfloat16,
                activation="situ",
                requires_deferred_finalize=False,
                routing_mode="precomputed_topk",
                a2a_backend="none",
                ep_size=1,
                ispp=3072,
                hidden=3584,
                num_experts=896,
                top_k=16,
                swiglu_form=None,
                activation_clamped=False,
                expert_id_repeats=False,
                internal_activation_dtype="fp8",
                process_group=None,
                persistent_max_num_tokens_per_gpu=None,
                fast_math=True,
                combine_order="rank",
                features=frozenset(),
                solution="flashinfer_cake",
            )
        finally:
            Platform.override(real_platform)
            registry.clear_cache()

    assert plan_on(b300_platform)["apply_kernel_name"] == kernel_name
    with pytest.raises(kernel_NoKernelFoundError):
        plan_on(b200_platform)


@pytest.mark.parametrize(
    "kernel_name",
    [
        "flashinfer_cutedsl_deepep_nvfp4_moe_apply",
        "deep_gemm_deepep_fp8_moe_apply",
    ],
)
def test_deepep_apply_kernels_only_register_bf16(kernel_name: str) -> None:
    """DeepEP low-latency dispatch accepts BF16 activations only."""
    spec = KernelRegistry.get().get_by_name(kernel_name)
    if spec is None:
        pytest.skip(f"{kernel_name!r} is unavailable (optional backend missing)")
    assert spec.storage_dtypes_for_role("x") == frozenset({torch.bfloat16})


@pytest.mark.parametrize("platform_fixture", ["b200_platform", "b300_platform"])
@pytest.mark.parametrize("capacity", [None, 8192])
def test_omitted_scale_block_never_selects_mxfp8_experts(
    platform_fixture, capacity, request
) -> None:
    """Legacy FP8 plans can omit the scale block; [1, 32] kernels misread them."""
    if not Platform.get().is_nvidia:
        pytest.skip("Blackwell MoE kernels are registered only on NVIDIA")
    if capacity is None:
        pytest.importorskip("flashinfer")
        module = "tokenspeed_kernel.ops.moe._flashinfer.block_scaled"
        kernel_name = "flashinfer_trtllm_mxfp8_moe_apply"
    else:
        module = "tokenspeed_kernel.ops.moe.deep_gemm"
        kernel_name = "deep_gemm_mxfp8_mega_moe_apply"
    # The fresh registry does not reload these modules.
    importlib.reload(importlib.import_module(module))
    registry = KernelRegistry.get()
    if registry.get_by_name(kernel_name) is None:
        pytest.skip(f"{kernel_name!r} is unavailable (optional backend missing)")

    real_platform = Platform.get()
    try:
        Platform.override(request.getfixturevalue(platform_fixture))
        registry.clear_cache()
        selected = kernel_moe_plan(
            "fp8",
            input_dtype=torch.bfloat16,
            activation="swiglu",
            routing_mode="precomputed_topk",
            a2a_backend="none",
            ep_size=4,
            ispp=2048,
            hidden=6144,
            num_experts=256,
            top_k=8,
            swiglu_form="standard",
            activation_clamped=False,
            expert_id_repeats=False,
            fp8_scale_block_shape=None,
            internal_activation_dtype="input",
            persistent_max_num_tokens_per_gpu=capacity,
            process_group=object(),
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
        )["apply_kernel_name"]
    except (kernel_NoKernelFoundError, ValueError):
        selected = None  # No legacy kernel keeps a persistent workspace.
    finally:
        Platform.override(real_platform)
        registry.clear_cache()
    assert selected == (
        "flashinfer_trtllm_fp8_routed_moe_apply" if capacity is None else None
    )


def test_deepep_plan_carries_mode_and_low_latency_capacity(b200_platform) -> None:
    """Mode and capacity live on the plan, not on the first forward's shapes.

    The DeepEP buffer is allocated once, when a layer first dispatches. Sizing
    the low-latency legs from that batch would make decode depend on whichever
    batch arrived first, so the plan pins both up front.
    """
    registry = KernelRegistry.get()
    kernel_name = "deep_gemm_deepep_fp8_moe_apply"
    if registry.get_by_name(kernel_name) is None:
        pytest.skip(f"{kernel_name!r} is unavailable (optional backend missing)")

    process_group = object()
    real_platform = Platform.get()
    try:
        Platform.override(b200_platform)
        registry.clear_cache()
        plan = kernel_moe_plan(
            "fp8",
            input_dtype=torch.bfloat16,
            activation="silu",
            a2a_backend="deepep",
            ep_size=2,
            ispp=256,
            fp8_scale_block_shape=(128, 128),
            process_group=process_group,
            deepep_mode="auto",
            deepep_low_latency_max_num_tokens_per_gpu=256,
            hidden=None,
            swiglu_form=None,
            activation_clamped=False,
            expert_id_repeats=False,
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
        )
    finally:
        Platform.override(real_platform)
        registry.clear_cache()

    assert plan["process_group"] is process_group
    assert plan["deepep_mode"] == "auto"
    assert plan["deepep_low_latency_max_num_tokens_per_gpu"] == 256


def test_moe_plan_defaults_deepep_mode_to_auto() -> None:
    plan = kernel_moe_plan(
        "unquant",
        input_dtype=torch.bfloat16,
        activation="silu",
        routing_mode="precomputed_topk",
        ep_size=1,
        ispp=128,
        solution="triton",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    assert plan["deepep_mode"] == "auto"
    assert plan["deepep_low_latency_max_num_tokens_per_gpu"] is None


@pytest.mark.parametrize(
    "deepep_mode,a2a_backend,match",
    [
        ("ll", "deepep", "deepep_mode must be"),
        ("normal", "none", "requires an all-to-all backend"),
    ],
)
def test_moe_plan_rejects_invalid_deepep_mode(
    deepep_mode: str, a2a_backend: str, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        kernel_moe_plan(
            "fp8",
            input_dtype=torch.bfloat16,
            activation="silu",
            a2a_backend=a2a_backend,
            ep_size=2,
            ispp=256,
            fp8_scale_block_shape=(128, 128),
            deepep_mode=deepep_mode,
            hidden=None,
            swiglu_form=None,
            activation_clamped=False,
            expert_id_repeats=False,
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
        )


def test_gluon_mxfp4_swiglu_args_default_missing_values_to_standard_swiglu() -> None:
    if not hasattr(_moe_gluon, "_swiglu_args"):
        pytest.skip("Gluon MXFP4 SwiGLU args are AMD-only")

    w = torch.nn.Module()
    w.swiglu_arg = type("SwigluArg", (), {"alpha": None, "limit": None})()

    assert _moe_gluon._swiglu_args(w) == (1.0, 0.0, 0.0)

    w.swiglu_arg = type("SwigluArg", (), {"alpha": 1.702, "limit": 7.0})()
    w.swiglu_beta = 1.0

    assert _moe_gluon._swiglu_args(w) == (1.702, 7.0, 1.0)


def test_gluon_dsa_prefill_topk_rejects_unsupported_page_size(
    mi350_platform: PlatformInfo, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = KernelRegistry.get()
    kernel = registry.get_by_name("gluon_dsa_prefill_topk_fp8_gfx950")
    if kernel is None:
        pytest.skip("Gluon DSA top-k is AMD-only")

    # Reach page-size filtering even on hosts without a matching CDNA kernel.
    monkeypatch.setattr(Platform, "_instance", mi350_platform)
    with pytest.raises(kernel_NoKernelFoundError, match="traits"):
        _attention_dsa_prefill_topk(page_size=32, solution="gluon")
    with pytest.raises(kernel_NoKernelFoundError, match="traits"):
        _attention_dsa_prefill_topk(page_size=32, solution="gluon")


def test_gluon_dsa_prefill_topk_rejects_strix_halo(
    mi350_platform: PlatformInfo, monkeypatch: pytest.MonkeyPatch
) -> None:
    kernel = KernelRegistry.get().get_by_name("gluon_dsa_prefill_topk_fp8_gfx950")
    if kernel is None:
        pytest.skip("Gluon DSA top-k is AMD-only")

    halo = replace(
        mi350_platform,
        arch_version=ArchVersion(11, 5),
        device_name="Strix Halo",
        sm_features=frozenset(),
    )
    assert kernel.capability.satisfied_by(mi350_platform)
    assert not kernel.capability.satisfied_by(halo)
    monkeypatch.setattr(Platform, "_instance", halo)
    with pytest.raises(kernel_NoKernelFoundError):
        _attention_dsa_prefill_topk(page_size=64, solution="gluon")


def test_gluon_dsa_prefill_topk_exact_override_checks_page_size() -> None:
    registry = KernelRegistry.get()
    kernel_name = "gluon_dsa_prefill_topk_fp8_gfx950"
    if registry.get_by_name(kernel_name) is None:
        pytest.skip("Gluon DSA top-k is AMD-only")

    with pytest.raises(ValueError, match="page_size=64"):
        _attention_dsa_prefill_topk(page_size=32, override=kernel_name)


def test_triton_dsa_supports_kpool_tail_widths() -> None:
    registry = KernelRegistry.get()
    kpool_widths = frozenset({2048, 2049, 2050, 2051})

    for kernel_name in ("triton_dsa_decode", "triton_dsa_prefill"):
        kernel = registry.get_by_name(kernel_name)
        assert kernel is not None
        assert kpool_widths <= kernel.traits["topk"]


def test_flashinfer_nope_dsa_registration_matches_glm53_flash() -> None:
    registry = KernelRegistry.get()
    kernels = [
        registry.get_by_name("flashinfer_trtllm_nope_dsa_decode"),
        registry.get_by_name("flashinfer_trtllm_nope_dsa_prefill"),
    ]
    if kernels[0] is None:
        pytest.skip("FlashInfer NoPE sparse MLA registration is NVIDIA-only")

    for kernel in kernels:
        assert kernel is not None
        assert kernel.traits["qk_nope_head_dim"] == frozenset({256})
        assert kernel.traits["kv_lora_rank"] == frozenset({512})
        assert kernel.traits["qk_rope_head_dim"] == frozenset({0})
        assert kernel.traits["topk"] == frozenset({2051})


def test_gluon_mxfp4_apply_priority_prefers_dynamic_over_precomputed() -> None:
    """The dynamic gluon mxfp4 apply outranks the precomputed one.

    When a caller leaves ``routing_mode=None``, ``moe_plan`` deliberately omits
    that trait so both the ``kernel_routing`` (dynamic) and
    ``precomputed_topk`` apply kernels match. The dynamic entry is the one that
    forwards caller top-k into both the decode and package-prefill fast paths,
    so its single intra-band offset must beat the base-priority precomputed
    entry. An explicit routing-mode request differentiates them by trait.
    """
    registry = KernelRegistry.get()
    dynamic = registry.get_by_name("gluon_mxfp4_dynamic_moe_apply")
    precomputed = registry.get_by_name("gluon_mxfp4_precomputed_moe_apply")
    if dynamic is None or precomputed is None:
        pytest.skip("gluon mxfp4 apply kernels are AMD-only")

    # Trait profiles differ only by routing_mode; everything else that gates
    # selection is identical, so priority is the tiebreaker.
    assert dynamic.traits.get("routing_mode") == frozenset({"kernel_routing"})
    assert precomputed.traits.get("routing_mode") == frozenset({"precomputed_topk"})
    for trait in (
        "weight_dtype",
        "activation",
        "internal_activation_dtype",
        "supports_bias",
        "ispp_alignment",
    ):
        assert dynamic.traits.get(trait) == precomputed.traits.get(trait)
    assert dynamic.priority == Priority.SPECIALIZED + 1
    assert precomputed.priority == Priority.SPECIALIZED


def test_triton_decode_sigmoid_topk_priority_beats_broad_gluon(
    mi350_platform: PlatformInfo,
) -> None:
    """Single-token caller traits overlap the trait-less gfx950 Gluon entry."""
    registry = KernelRegistry.get()
    triton_spec = registry.get_by_name("triton_decode_sigmoid_bias_topk")
    gluon_spec = registry.get_by_name("gluon_sigmoid_bias_topk_gfx950")
    if triton_spec is None or gluon_spec is None:
        pytest.skip("AMD sigmoid top-k kernels are unavailable")

    real_platform = Platform.get()
    try:
        Platform.override(mi350_platform)
        registry.clear_cache()
        selected = select_kernel(
            "moe",
            "sigmoid_bias_topk",
            format_signature(
                router_logits=dense_tensor_format(torch.float32),
            ),
            traits={"tokens": 1, "experts": 256, "topk": 8},
        )
    finally:
        Platform.override(real_platform)
        registry.clear_cache()

    assert gluon_spec.traits == {}
    assert triton_spec.priority == Priority.SPECIALIZED + 1
    assert gluon_spec.priority == Priority.SPECIALIZED
    assert selected.name == "triton_decode_sigmoid_bias_topk"


def test_gfx950_sigmoid_topk_selects_by_token_count(
    mi350_platform: PlatformInfo,
) -> None:
    registry = KernelRegistry.get()
    packed_spec = registry.get_by_name("triton_kimi3_packed_sigmoid_bias_topk_gfx950")
    gluon_spec = registry.get_by_name("gluon_sigmoid_bias_topk_gfx950")
    if packed_spec is None or gluon_spec is None:
        pytest.skip("gfx950 sigmoid top-k kernels are unavailable")

    signature = format_signature(
        router_logits=dense_tensor_format(torch.float32),
    )

    def select(tokens: int, **kwargs) -> str:
        return select_kernel(
            "moe",
            "sigmoid_bias_topk",
            signature,
            traits={"tokens": tokens, "experts": 896, "topk": 16},
            **kwargs,
        ).name

    real_platform = Platform.get()
    try:
        Platform.override(mi350_platform)
        registry.clear_cache()
        decode = select(1)
        verify = select(4)
        last_packed = select(512)
        past_packed = select(513)
        forced_gluon = select(4, solution="gluon")
    finally:
        Platform.override(real_platform)
        registry.clear_cache()

    assert decode == "triton_decode_sigmoid_bias_topk"
    assert verify == "triton_kimi3_packed_sigmoid_bias_topk_gfx950"
    assert last_packed == "triton_kimi3_packed_sigmoid_bias_topk_gfx950"
    assert past_packed == "gluon_sigmoid_bias_topk_gfx950"
    assert forced_gluon == "gluon_sigmoid_bias_topk_gfx950"


def test_gfx1250_sigmoid_topk_selects_by_token_count(
    mi450_platform: PlatformInfo,
) -> None:
    registry = KernelRegistry.get()
    gluon_spec = registry.get_by_name("gluon_sigmoid_bias_topk_gfx1250")
    triton_spec = registry.get_by_name("triton_decode_sigmoid_bias_topk")
    if gluon_spec is None or triton_spec is None:
        pytest.skip("gfx1250 sigmoid top-k kernels are unavailable")

    signature = format_signature(
        router_logits=dense_tensor_format(torch.float32),
    )
    real_platform = Platform.get()
    try:
        Platform.override(mi450_platform)
        registry.clear_cache()
        decode = select_kernel(
            "moe",
            "sigmoid_bias_topk",
            signature,
            traits={"tokens": 1, "experts": 896, "topk": 16},
        )
        batched = select_kernel(
            "moe",
            "sigmoid_bias_topk",
            signature,
            traits={"tokens": 16, "experts": 896, "topk": 16},
        )
        forced_gluon = select_kernel(
            "moe",
            "sigmoid_bias_topk",
            signature,
            traits={"tokens": 16, "experts": 896, "topk": 16},
            solution="gluon",
        )
        past_packed = select_kernel(
            "moe",
            "sigmoid_bias_topk",
            signature,
            traits={"tokens": 1024, "experts": 896, "topk": 16},
        )
        other_shape = select_kernel(
            "moe",
            "sigmoid_bias_topk",
            signature,
            traits={"tokens": 16, "experts": 256, "topk": 8},
        )
        reduced_precision = select_kernel(
            "moe",
            "sigmoid_bias_topk",
            format_signature(
                router_logits=dense_tensor_format(torch.bfloat16),
            ),
            traits={"tokens": 16, "experts": 896, "topk": 16},
        )
        reduced_precision_decode = select_kernel(
            "moe",
            "sigmoid_bias_topk",
            format_signature(
                router_logits=dense_tensor_format(torch.bfloat16),
            ),
            traits={"tokens": 1, "experts": 256, "topk": 8},
        )
        too_many_experts = select_kernel(
            "moe",
            "sigmoid_bias_topk",
            signature,
            traits={"tokens": 16, "experts": 2048, "topk": 8},
        )
    finally:
        Platform.override(real_platform)
        registry.clear_cache()

    assert decode.name == "triton_decode_sigmoid_bias_topk"
    assert batched.name == "triton_kimi3_packed_sigmoid_bias_topk_gfx1250"
    assert forced_gluon.name == "gluon_sigmoid_bias_topk_gfx1250"
    assert past_packed.name == "gluon_sigmoid_bias_topk_gfx1250"
    assert other_shape.name == "gluon_sigmoid_bias_topk_route_gfx1250"
    assert reduced_precision.name == "gluon_sigmoid_bias_topk_route_gfx1250"
    assert reduced_precision_decode.name == "gluon_sigmoid_bias_topk_route_gfx1250"
    assert too_many_experts.name == "torch_sigmoid_bias_topk"


def test_amd_softmax_topk_selects_triton_on_gfx1250(
    mi450_platform: PlatformInfo,
) -> None:
    registry = KernelRegistry.get()
    triton_spec = registry.get_by_name("triton_softmax_topk_gfx1250")
    torch_spec = registry.get_by_name("torch_softmax_topk")
    if triton_spec is None or torch_spec is None:
        pytest.skip("softmax top-k kernels are unavailable")

    bf16_signature = format_signature(
        router_logits=dense_tensor_format(torch.bfloat16),
    )
    fp32_signature = format_signature(
        router_logits=dense_tensor_format(torch.float32),
    )
    real_platform = Platform.get()
    try:
        Platform.override(mi450_platform)
        registry.clear_cache()
        standard_shape = select_kernel(
            "moe",
            "softmax_topk",
            bf16_signature,
            traits={"tokens": 1, "experts": 128, "topk": 4},
        )
        general_shape = select_kernel(
            "moe",
            "softmax_topk",
            fp32_signature,
            traits={"tokens": 2, "experts": 896, "topk": 16},
        )
    finally:
        Platform.override(real_platform)
        registry.clear_cache()

    assert standard_shape.name == "triton_softmax_topk_gfx1250"
    assert general_shape.name == "triton_softmax_topk_gfx1250"


def test_gfx950_softmax_topk_selects_gluon(
    mi350_platform: PlatformInfo,
) -> None:
    registry = KernelRegistry.get()
    gluon_spec = registry.get_by_name("gluon_softmax_topk_gfx950")
    if gluon_spec is None:
        pytest.skip("gfx950 Gluon softmax top-k is unavailable")

    real_platform = Platform.get()
    try:
        Platform.override(mi350_platform)
        registry.clear_cache()
        selected = {
            (dtype, tokens): select_kernel(
                "moe",
                "softmax_topk",
                format_signature(router_logits=dense_tensor_format(dtype)),
                traits={"tokens": tokens, "experts": 512, "topk": 10},
            ).name
            # Qwen3.8 MTP draft, verify and prefill token counts.
            for dtype in (torch.bfloat16, torch.float16, torch.float32)
            for tokens in (16, 64, 8192)
        }
        too_many_experts = select_kernel(
            "moe",
            "softmax_topk",
            format_signature(router_logits=dense_tensor_format(torch.bfloat16)),
            traits={"tokens": 64, "experts": 2048, "topk": 10},
        )
    finally:
        Platform.override(real_platform)
        registry.clear_cache()

    assert gluon_spec.priority == Priority.SPECIALIZED
    assert set(selected.values()) == {"gluon_softmax_topk_gfx950"}
    assert too_many_experts.name == "torch_softmax_topk"


def test_gfx950_moe_finalize_selects_gluon_for_token_order_routes(
    mi350_platform: PlatformInfo,
) -> None:
    registry = KernelRegistry.get()
    gluon_spec = registry.get_by_name("gluon_moe_finalize_add_shared_gfx950")
    if gluon_spec is None:
        pytest.skip("gfx950 Gluon MoE finalize is unavailable")

    def select(hidden: int, token_order: bool, topk: int) -> str:
        return select_kernel(
            "moe",
            "finalize_add_shared",
            format_signature(routes=dense_tensor_format(torch.bfloat16)),
            traits={"hidden": hidden, "token_order": token_order, "topk": topk},
        ).name

    real_platform = Platform.get()
    try:
        Platform.override(mi350_platform)
        registry.clear_cache()
        # GLM-5.3's deferred routes (token order), a row map, a top-k and a
        # width past the kernel's register budget, and an unaligned width.
        glm = select(6144, True, 8)
        row_map = select(6144, False, 8)
        wide_topk = select(6144, True, 10)
        too_wide = select(16384, True, 8)
        unaligned = select(6148, True, 8)
    finally:
        Platform.override(real_platform)
        registry.clear_cache()

    assert gluon_spec.priority == Priority.SPECIALIZED
    assert glm == "gluon_moe_finalize_add_shared_gfx950"
    assert {row_map, wide_topk, too_wide, unaligned} == {
        "triton_moe_finalize_add_shared"
    }


def test_gfx950_dynamic_mxfp4_moe_selects_gluon_a4w4(
    mi350_platform: PlatformInfo,
) -> None:
    """Dynamic-MXFP4 SiLU experts take the gfx950 A4W4 kernel; plans it does
    not cover keep their previous kernels."""
    if KernelRegistry.get().get_by_name("gluon_mxfp4_a4w4_moe_apply_gfx950") is None:
        pytest.skip("gfx950 Gluon A4W4 MoE is unavailable")

    def plan(**overrides):
        # Qwen3.8-Flash-Next TP2 experts.
        kwargs = dict(
            input_dtype=torch.bfloat16,
            activation="silu",
            routing_mode="precomputed_topk",
            ispp=320,
            hidden=2560,
            internal_activation_dtype="mxfp4",
            swiglu_form=None,
            activation_clamped=False,
            expert_id_repeats=False,
            fast_math=False,
            combine_order="rank",
            features=frozenset(),
        )
        return kernel_moe_plan("mxfp4", **{**kwargs, **overrides})

    registry = KernelRegistry.get()
    real_platform = Platform.get()
    try:
        Platform.override(mi350_platform)
        registry.clear_cache()
        a4w4 = plan()
        with_bias = plan(with_bias=True)
        bf16_activations = plan(internal_activation_dtype="input")
        # GLM-5.3 at TP4: 512 intermediate values a rank, which the
        # deferred-finalize EP kernel also serves, but only for callers that
        # defer the finalize (Muse Spark at TP8).
        glm_tp4 = plan(ispp=512, hidden=6144, a2a_backend="none", ep_size=1)
        glm_tp4_deferred = plan(
            ispp=512,
            hidden=6144,
            a2a_backend="none",
            ep_size=1,
            requires_deferred_finalize=True,
        )
    finally:
        Platform.override(real_platform)
        registry.clear_cache()

    _assert_moe_plan(
        a4w4,
        apply="gluon_mxfp4_a4w4_moe_apply_gfx950",
        preprocessor="gluon_mxfp4_a4w4_moe_weights_gfx950",
    )
    assert glm_tp4["apply_kernel_name"] == "gluon_mxfp4_a4w4_moe_apply_gfx950"
    assert (
        glm_tp4_deferred["apply_kernel_name"]
        == "gluon_mxfp4_a4w4_ep_deferred_precomputed_moe_apply"
    )
    assert with_bias["apply_kernel_name"] == "triton_mxfp4_precomputed_moe_apply"
    assert bf16_activations["apply_kernel_name"] == "gluon_mxfp4_precomputed_moe_apply"


@pytest.mark.parametrize(
    "platform_fixture,rows,expected",
    [
        ("h100_platform", 129, None),
        ("b200_platform", 1, "triton_quantize_fp8_per_token"),
        ("b200_platform", 129, None),
        ("mi350_platform", 129, "triton_quantize_fp8_per_token_portable"),
        ("mi450_platform", 129, None),
    ],
)
def test_token_quantizer_preserves_required_minimum_scale(
    request, monkeypatch, platform_fixture, rows, expected
):
    monkeypatch.setattr(
        Platform, "_instance", request.getfixturevalue(platform_fixture)
    )
    monkeypatch.setattr(KernelRegistry.get(), "_selection_cache", {})
    select = partial(
        _quantization_pkg.select_fp8_token_quantizer,
        rows,
        torch.bfloat16,
        solution="triton",
        override=None,
        required_features=frozenset({"token_fp8_min_scaling"}),
    )
    if expected is None:
        with pytest.raises(kernel_NoKernelFoundError):
            select()
    else:
        assert select().name == expected


@pytest.mark.parametrize(
    "family,mode,name",
    [
        ("gemm", "mm", "triton_mm_fp8_scaled"),
        ("moe", "apply", "triton_fp8_channel_fused_precomputed_moe_apply"),
        ("quantization", "fp8_with_scale", "triton_quantize_fp8_per_token_portable"),
    ],
)
@pytest.mark.parametrize(
    "platform_fixture,arch_version,dense_eligible,gfx950_eligible",
    [
        ("a100_platform", ArchVersion(8, 0), False, False),
        ("h100_platform", ArchVersion(9, 0), False, False),
        ("b200_platform", ArchVersion(10, 0), True, False),
        ("b300_platform", ArchVersion(10, 3), True, False),
        ("mi350_platform", ArchVersion(9, 4), False, False),
        ("mi350_platform", ArchVersion(9, 5), True, True),
        ("mi350_platform", ArchVersion(12, 0), True, False),
        ("mi450_platform", ArchVersion(12, 5), True, False),
    ],
)
def test_fp8_kernels_select_supported_hardware(
    request,
    platform_fixture,
    arch_version,
    dense_eligible,
    gfx950_eligible,
    family,
    mode,
    name,
) -> None:
    platform = replace(
        request.getfixturevalue(platform_fixture), arch_version=arch_version
    )
    candidates = KernelRegistry.get().get_for_operator(
        family, mode, platform=platform, solution="triton"
    )
    eligible = dense_eligible if family == "gemm" else gfx950_eligible
    assert (name in {candidate.name for candidate in candidates}) == eligible


def _moe_fp8_channel_plan(platform: PlatformInfo, **overrides) -> dict:
    kwargs = dict(
        weight_dtype="fp8_channel",
        input_dtype=torch.bfloat16,
        activation="silu",
        routing_mode="precomputed_topk",
        ep_size=1,
        ispp=640,
        hidden=5120,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=False,
        combine_order="rank",
        features=frozenset(),
    )
    kwargs.update(overrides)
    registry = KernelRegistry.get()
    real_platform = Platform.get()
    try:
        Platform.override(platform)
        registry.clear_cache()
        return kernel_moe_plan(**kwargs)
    finally:
        Platform.override(real_platform)
        registry.clear_cache()


@pytest.mark.parametrize("intermediate", [320, 640])
def test_default_fp8_channel_plan_selects_gluon(
    mi350_platform: PlatformInfo,
    intermediate: int,
) -> None:
    plan = _moe_fp8_channel_plan(
        mi350_platform, ispp=intermediate, num_experts=256, top_k=8
    )
    assert plan["apply_kernel_name"] == _moe_gluon.GLUON_FP8_CHANNEL_APPLY


@pytest.mark.parametrize("intermediate", [320, 640])
@pytest.mark.parametrize(
    "solution,expected",
    [
        ("gluon", _moe_gluon.GLUON_FP8_CHANNEL_APPLY),
        ("triton", "triton_fp8_channel_fused_precomputed_moe_apply"),
    ],
)
def test_explicit_fp8_channel_plan_preserves_solution(
    mi350_platform: PlatformInfo,
    intermediate: int,
    solution: str,
    expected: str,
) -> None:
    plan = _moe_fp8_channel_plan(
        mi350_platform,
        solution=solution,
        ispp=intermediate,
        num_experts=256,
        top_k=8,
    )
    assert plan["apply_kernel_name"] == expected
    assert plan["weight_preprocessor"] is None
    assert not plan["supports_deferred_finalize"]


@pytest.mark.parametrize(
    "geometry",
    [
        {},
        {"num_experts": 256},
        {"top_k": 8},
        {"num_experts": 128, "top_k": 8},
        {"num_experts": 256, "top_k": 4},
    ],
)
def test_fp8_channel_plan_falls_back_for_unsupported_or_unknown_counts(
    mi350_platform: PlatformInfo,
    geometry: dict,
) -> None:
    plan = _moe_fp8_channel_plan(mi350_platform, **geometry)
    assert plan["apply_kernel_name"] == "triton_fp8_channel_fused_precomputed_moe_apply"
    with pytest.raises(kernel_NoKernelFoundError):
        _moe_fp8_channel_plan(mi350_platform, solution="gluon", **geometry)


@pytest.mark.parametrize(
    "override",
    [
        {"ep_size": 2},
        {"ispp": 352},
        {"hidden": 2048},
        {"activation_clamped": True},
        {"expert_id_repeats": True},
        {"requires_deferred_finalize": True},
        {"with_bias": True},
    ],
)
def test_gluon_fp8_channel_plan_rejects_unsupported_geometry(
    mi350_platform: PlatformInfo,
    override: dict,
) -> None:
    with pytest.raises(kernel_NoKernelFoundError):
        _moe_fp8_channel_plan(
            mi350_platform, solution="gluon", num_experts=256, top_k=8, **override
        )


@pytest.mark.parametrize(
    "dtype,width,expected",
    [
        ("unquant", 640, "gluon_bf16_precomputed_moe_apply"),
        ("fp8", 1024, "gluon_fp8_block_precomputed_moe_apply"),
    ],
)
def test_legacy_gluon_plans_keep_existing_implementation(
    mi350_platform: PlatformInfo,
    dtype: str,
    width: int,
    expected: str,
) -> None:
    if not is_amd() and KernelRegistry.get().get_by_name(expected) is None:
        pytest.skip("Legacy Gluon implementations are only registered on AMD")
    plan = _moe_fp8_channel_plan(
        mi350_platform, weight_dtype=dtype, ispp=width, solution="gluon"
    )
    assert plan["apply_kernel_name"] == expected


def _deferred_bf16_plan(platform: PlatformInfo, **overrides) -> dict:
    """Muse's BF16 expert plan: precomputed routes, caller-normalized."""
    return _moe_fp8_channel_plan(
        platform,
        **{
            "weight_dtype": "unquant",
            "requires_deferred_finalize": True,
            "ep_size": 4,
            "ispp": 4096,
            "hidden": 4096,
            "swiglu_form": None,
            "num_experts": 256,
            "top_k": 8,
            **overrides,
        },
    )


@pytest.mark.parametrize(
    "platform_fixture,expected",
    [
        ("h100_platform", "triton_bf16_routes_moe_apply"),
        ("b200_platform", "flashinfer_trtllm_unquant_routed_moe_apply"),
        ("b300_platform", "flashinfer_trtllm_unquant_routed_moe_apply"),
        ("mi350_platform", "gluon_bf16_routes_moe_apply"),
    ],
)
def test_deferred_bf16_plans_select_a_route_kernel(
    platform_fixture: str, expected: str, request: pytest.FixtureRequest
) -> None:
    if KernelRegistry.get().get_by_name(expected) is None:
        pytest.skip(f"{expected!r} is not registered on this host")
    plan = _deferred_bf16_plan(request.getfixturevalue(platform_fixture))
    assert plan["apply_kernel_name"] == expected
    assert plan["supports_deferred_finalize"] is True


def test_finalizing_bf16_plans_skip_the_route_kernels(
    h100_platform: PlatformInfo,
) -> None:
    plan = _deferred_bf16_plan(
        h100_platform, requires_deferred_finalize=False, ep_size=1, solution="triton"
    )
    assert plan["apply_kernel_name"] == "triton_bf16_precomputed_moe_apply"
    # The only Triton kernel taking EP BF16 experts cannot finalize.
    with pytest.raises(kernel_NoKernelFoundError):
        _deferred_bf16_plan(
            h100_platform, requires_deferred_finalize=False, solution="triton"
        )


def _select_on(platform: PlatformInfo, *args, **kwargs) -> str:
    registry = KernelRegistry.get()
    real_platform = Platform.get()
    try:
        Platform.override(platform)
        registry.clear_cache()
        return select_kernel(*args, **kwargs).name
    finally:
        Platform.override(real_platform)
        registry.clear_cache()


def test_gfx950_mxfp4_linear_falls_back_beyond_32bit_weight_offsets(
    mi350_platform: PlatformInfo,
) -> None:
    """The gfx950 MXFP4 linears address weights with 32-bit offsets, so an
    oversized weight selects the portable kernel instead of failing later."""
    if KernelRegistry.get().get_by_name("gluon_mxfp4_linear_gfx950") is None:
        pytest.skip("gfx950 Gluon MXFP4 linear is unavailable")
    from tokenspeed_kernel.ops.gemm import (
        MXFP4_LINEAR_SIGNATURE,
        _mxfp4_linear_traits,
    )

    def select(mode, n, k):
        return _select_on(
            mi350_platform,
            "gemm",
            mode,
            MXFP4_LINEAR_SIGNATURE,
            traits=_mxfp4_linear_traits(n, k, None),
        )

    # n * k just below and at 2**31.
    for mode, kernel in (
        ("mxfp4_linear", "gluon_mxfp4_linear_gfx950"),
        ("mxfp4_swiglu_linear", "gluon_mxfp4_swiglu_linear_gfx950"),
    ):
        assert select(mode, 640, 2560) == kernel
        assert select(mode, 2**16, 2**15 - 64) == kernel
        assert select(mode, 2**16, 2**15) == f"triton_{mode}"


def test_qsa_sparse_attention_selects_gluon_on_gfx950(
    mi350_platform: PlatformInfo,
    mi450_platform: PlatformInfo,
) -> None:
    gluon_spec = KernelRegistry.get().get_by_name("gluon_qsa_sparse_attention_gfx950")
    if gluon_spec is None:
        pytest.skip("gfx950 Gluon QSA sparse attention is unavailable")

    def select(platform, is_decode, cache_dtype):
        return _select_on(
            platform,
            "attention",
            "qsa_sparse_attention",
            format_signature(
                q=dense_tensor_format(torch.bfloat16),
                k_cache=dense_tensor_format(cache_dtype),
                v_cache=dense_tensor_format(cache_dtype),
            ),
            # Qwen3.8-Flash-Next TP2: MTP verify rows, or ragged prefill rows.
            traits={
                "batch_size": 16,
                "q_len": 4 if is_decode else 1,
                "num_q_heads": 12,
                "num_kv_heads": 1,
                "head_dim": 256,
                "value_head_dim": 256,
                "selected_width": 2051,
                "is_decode": is_decode,
            },
        )

    shapes = [
        (is_decode, cache_dtype)
        for is_decode in (True, False)
        for cache_dtype in (torch.bfloat16, torch.float8_e4m3fn)
    ]
    assert gluon_spec.priority == Priority.SPECIALIZED
    assert {select(mi350_platform, *shape) for shape in shapes} == {
        "gluon_qsa_sparse_attention_gfx950"
    }
    assert {select(mi450_platform, *shape) for shape in shapes} == {
        "triton_qsa_sparse_attention"
    }


def test_qsa_indexer_selects_gluon_on_gfx950(
    mi350_platform: PlatformInfo,
    mi450_platform: PlatformInfo,
) -> None:
    registry = KernelRegistry.get()
    gluon_specs = [
        registry.get_by_name(name)
        for name in (
            "gluon_qsa_block_scores_gfx950",
            "gluon_qsa_block_topk_select_gfx950",
            "gluon_qsa_block_topk_stream_gfx950",
        )
    ]
    if None in gluon_specs:
        pytest.skip("gfx950 Gluon QSA indexer kernels are unavailable")

    def select(platform):
        scores = _select_on(
            platform,
            "attention",
            "qsa_block_scores",
            format_signature(
                query=dense_tensor_format(torch.bfloat16),
                key_cache=dense_tensor_format(torch.bfloat16),
            ),
            # Qwen3.8-Flash-Next: 4 index heads of 128, top-2048 blocks.
            traits={"num_heads": 4, "head_dim": 128},
        )
        topk = _select_on(
            platform,
            "attention",
            "qsa_block_topk_select",
            format_signature(logits=dense_tensor_format(torch.float32)),
            traits={"topk": 2048},
        )
        stream = _select_on(
            platform,
            "attention",
            "qsa_block_topk_stream",
            format_signature(
                query=dense_tensor_format(torch.bfloat16),
                key_cache=dense_tensor_format(torch.bfloat16),
            ),
            traits={"num_heads": 4, "head_dim": 128},
        )
        return scores, topk, stream

    assert all(spec.priority == Priority.SPECIALIZED for spec in gluon_specs)
    assert select(mi350_platform) == (
        "gluon_qsa_block_scores_gfx950",
        "gluon_qsa_block_topk_select_gfx950",
        "gluon_qsa_block_topk_stream_gfx950",
    )
    assert select(mi450_platform) == (
        "triton_qsa_block_scores",
        "triton_qsa_block_topk_select",
        "triton_qsa_block_topk_stream",
    )


def test_gluon_mxfp4_plan_selects_dynamic_apply_on_cdna4(
    mi350_platform: PlatformInfo,
) -> None:
    """A CDNA4 gluon mxfp4 plan resolves to the dynamic apply, not precomputed.

    This is the end-to-end confirmation of the priority test above: with the
    platform overridden to CDNA4 (so both AMD apply kernels satisfy their
    capability gate), ``moe_plan`` picks ``gluon_mxfp4_dynamic_moe_apply``.
    That is the entry whose decode + package-prefill paths honor precomputed
    ``topk_weights`` / ``topk_ids``.
    """
    registry = KernelRegistry.get()
    if registry.get_by_name("gluon_mxfp4_dynamic_moe_apply") is None:
        pytest.skip("gluon mxfp4 apply kernels are AMD-only")

    real_platform = Platform.get()
    try:
        Platform.override(mi350_platform)
        registry.clear_cache()
        plan = kernel_moe_plan(
            "mxfp4",
            input_dtype=torch.bfloat16,
            activation="swiglu",
            ep_size=1,
            ispp=128,
            internal_activation_dtype="input",
            with_bias=True,
            solution="gluon",
            hidden=None,
            swiglu_form="standard",
            activation_clamped=False,
            expert_id_repeats=False,
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
        )
    finally:
        Platform.override(real_platform)
        registry.clear_cache()

    _assert_moe_plan(
        plan,
        apply="gluon_mxfp4_dynamic_moe_apply",
        preprocessor="gluon_mxfp4_gfx950_moe_weights",
    )
    # support_routing is True because the selected (dynamic) kernel advertises
    # kernel_routing; precomputed top-k is still forwarded as an optimization.
    assert plan["support_routing"] is True


def test_triton_mxfp4_supports_input_activation_dtype(
    mi350_platform: PlatformInfo,
) -> None:
    registry = KernelRegistry.get()
    real_platform = Platform.get()
    try:
        Platform.override(mi350_platform)
        registry.clear_cache()
        plan = kernel_moe_plan(
            "mxfp4",
            input_dtype=torch.bfloat16,
            activation="swiglu",
            routing_mode="precomputed_topk",
            ispp=128,
            internal_activation_dtype="input",
            solution="triton",
            hidden=None,
            swiglu_form="standard",
            activation_clamped=False,
            expert_id_repeats=False,
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
        )
        assert plan["apply_kernel_name"] == "triton_mxfp4_precomputed_moe_apply"
    finally:
        Platform.override(real_platform)
        registry.clear_cache()


@pytest.mark.parametrize(
    "ep_size,ispp,solution,expert_layout,kernel_name,preprocessor",
    [
        (
            1,
            384,
            None,
            None,
            "gluon_mxfp4_a8w4_situ_precomputed_moe_apply",
            "gluon_mxfp4_gfx950_moe_weights",
        ),
        (
            1,
            384,
            None,
            "n16",
            "gluon_mxfp4_a8w4_situ_precomputed_n16_moe_apply",
            "gluon_mxfp4_gfx950_n16_moe_weights",
        ),
        (
            8,
            3072,
            None,
            None,
            "gluon_mxfp4_a8w4_situ_ep_precomputed_moe_apply",
            "gluon_mxfp4_gfx950_a8w4_situ_ep_weights",
        ),
        (
            8,
            3072,
            "gluon",
            None,
            "gluon_mxfp4_a8w4_situ_ep_precomputed_moe_apply",
            "gluon_mxfp4_gfx950_a8w4_situ_ep_weights",
        ),
    ],
)
def test_kimi3_mxfp4_situ_selection_on_cdna4(
    mi350_platform: PlatformInfo,
    ep_size: int,
    ispp: int,
    solution: str | None,
    expert_layout: str | None,
    kernel_name: str,
    preprocessor: str,
) -> None:
    registry = KernelRegistry.get()
    if registry.get_by_name(kernel_name) is None:
        pytest.skip(f"{kernel_name} is unavailable")
    real_platform = Platform.get()
    try:
        Platform.override(mi350_platform)
        registry.clear_cache()
        plan = kernel_moe_plan(
            "mxfp4",
            input_dtype=torch.bfloat16,
            activation="situ",
            routing_mode="precomputed_topk",
            ep_size=ep_size,
            ispp=ispp,
            internal_activation_dtype="input",
            expert_layout=expert_layout,
            solution=solution,
            hidden=None,
            swiglu_form=None,
            activation_clamped=False,
            expert_id_repeats=False,
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
        )
    finally:
        Platform.override(real_platform)
        registry.clear_cache()

    _assert_moe_plan(plan, apply=kernel_name, preprocessor=preprocessor)
    assert plan["activation"] == "situ"
    assert plan["support_routing"] is False
    # Only the TP applies read the fused router's expert sort, at the decode
    # widths it sorts itself.
    if ep_size == 1:
        assert plan["sorted_route_rows"] == frozenset(range(2, 289))
        assert plan["sorted_route_block_size"] == 16
    else:
        assert plan["sorted_route_rows"] == frozenset()
        assert plan["sorted_route_block_size"] is None


def test_kimi3_mxfp4_situ_n16_needs_a_kernel_that_reads_it(
    mi350_platform: PlatformInfo,
) -> None:
    # The EP8 apply declares no bank layout: an N16 request there fails when
    # the plan is built, never during a request.
    if (
        KernelRegistry.get().get_by_name(
            "gluon_mxfp4_a8w4_situ_ep_precomputed_moe_apply"
        )
        is None
    ):
        pytest.skip("the gfx950 EP8 apply is unavailable")
    real_platform = Platform.get()
    try:
        Platform.override(mi350_platform)
        KernelRegistry.get().clear_cache()
        with pytest.raises(ValueError, match="'n16' expert layout"):
            kernel_moe_plan(
                "mxfp4",
                input_dtype=torch.bfloat16,
                activation="situ",
                routing_mode="precomputed_topk",
                ep_size=8,
                ispp=3072,
                internal_activation_dtype="fp8",
                expert_layout="n16",
                solution=None,
                hidden=None,
                swiglu_form=None,
                activation_clamped=False,
                expert_id_repeats=False,
                fast_math=True,
                combine_order="rank",
                features=frozenset(),
            )
    finally:
        Platform.override(real_platform)
        KernelRegistry.get().clear_cache()


# Kimi-K3.1 at TP8, one request's 8-row speculative verify.
_KIMI_K3_MOE_TAIL = KimiK3MoeTailShape(
    rows=8,
    hidden_size=7168,
    tp_size=8,
    num_heads=96,
    head_dim=128,
    num_experts=896,
    top_k=16,
    latent_size=3584,
    intermediate_size=3072,
    shared_intermediate_size=6144,
    weight_dtype="mxfp4",
    num_expert_groups=1,
    topk_groups=1,
    scoring_func="sigmoid",
    routed_scaling_factor=1.0,
    renormalize=True,
    situ_beta=4.0,
    situ_linear_beta=25.0,
)


@pytest.mark.parametrize(
    "platform_fixture,change,layout",
    [
        ("mi350_platform", {}, "n16"),
        ("mi350_platform", {"rows": 16}, "n16"),
        ("mi350_platform", {"rows": 17}, None),
        ("mi350_platform", {"tp_size": 4}, None),
        ("mi350_platform", {"weight_dtype": "unquant"}, None),
        ("h100_platform", {}, None),
    ],
)
def test_kimi_k3_moe_tail_serves_only_its_sizes_on_gfx950(
    platform_fixture: str,
    change: dict,
    layout: str | None,
    request: pytest.FixtureRequest,
) -> None:
    registry = KernelRegistry.get()
    if (
        layout is not None
        and registry.get_by_name("gluon_kimi_k3_moe_tail_gfx950") is None
    ):
        pytest.skip("the gfx950 MoE tail is unavailable")
    real_platform = Platform.get()
    try:
        Platform.override(request.getfixturevalue(platform_fixture))
        registry.clear_cache()
        shape = replace(_KIMI_K3_MOE_TAIL, **change)
        assert kimi_k3_moe_tail_expert_layout(shape) == layout
    finally:
        Platform.override(real_platform)
        registry.clear_cache()


@pytest.mark.parametrize(
    "ep_size,kernel_name",
    [
        (1, "gluon_mxfp4_precomputed_moe_apply"),
        (8, "gluon_mxfp4_a16w4_swiglu_ep_precomputed_moe_apply"),
    ],
)
def test_gluon_mxfp4_swiglu_ep_traits_select_matching_kernel(
    mi350_platform: PlatformInfo,
    ep_size: int,
    kernel_name: str,
) -> None:
    """The caller's EP traits separate TP and EP precomputed registrations."""
    registry = KernelRegistry.get()
    if registry.get_by_name(kernel_name) is None:
        pytest.skip(f"{kernel_name} is unavailable")

    real_platform = Platform.get()
    try:
        Platform.override(mi350_platform)
        registry.clear_cache()
        plan = kernel_moe_plan(
            "mxfp4",
            input_dtype=torch.bfloat16,
            activation="swiglu",
            routing_mode="precomputed_topk",
            ep_size=ep_size,
            ispp=128,
            internal_activation_dtype="input",
            solution="gluon",
            hidden=None,
            swiglu_form="standard",
            activation_clamped=False,
            expert_id_repeats=False,
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
        )
    finally:
        Platform.override(real_platform)
        registry.clear_cache()

    assert plan["apply_kernel_name"] == kernel_name


@pytest.mark.parametrize("ep_size,ispp", [(4, 4096), (8, 4096), (1, 512)])
def test_gluon_mxfp4_a4w4_deferred_traits_select_matching_kernel(
    mi350_platform: PlatformInfo,
    ep_size: int,
    ispp: int,
) -> None:
    """Both expert and tensor partitions retain deferred per-route outputs."""
    registry = KernelRegistry.get()
    kernel_name = "gluon_mxfp4_a4w4_ep_deferred_precomputed_moe_apply"
    if registry.get_by_name(kernel_name) is None:
        pytest.skip(f"{kernel_name} is unavailable")

    real_platform = Platform.get()
    try:
        Platform.override(mi350_platform)
        registry.clear_cache()
        plan = kernel_moe_plan(
            "mxfp4",
            input_dtype=torch.bfloat16,
            activation="silu",
            requires_deferred_finalize=True,
            routing_mode="precomputed_topk",
            a2a_backend="none",
            ep_size=ep_size,
            ispp=ispp,
            internal_activation_dtype="mxfp4",
            with_bias=False,
            solution="gluon",
            hidden=8192,
            swiglu_form="standard",
            activation_clamped=False,
            expert_id_repeats=False,
            fast_math=False,
            combine_order="rank",
            features=frozenset(),
        )
    finally:
        Platform.override(real_platform)
        registry.clear_cache()

    assert plan["apply_kernel_name"] == kernel_name
    assert plan["supports_prequantized_input"] is True
    assert plan["deferred_output_is_token_order"] is True


def test_kimi3_mxfp4_situ_ep8_bias_avoids_a8_apply(
    mi350_platform: PlatformInfo,
) -> None:
    registry = KernelRegistry.get()
    kernel_name = "gluon_mxfp4_a8w4_situ_ep_precomputed_moe_apply"
    if registry.get_by_name(kernel_name) is None:
        pytest.skip(f"{kernel_name} is unavailable")
    real_platform = Platform.get()
    try:
        Platform.override(mi350_platform)
        registry.clear_cache()
        plan = kernel_moe_plan(
            "mxfp4",
            input_dtype=torch.bfloat16,
            activation="situ",
            routing_mode="precomputed_topk",
            ep_size=8,
            ispp=3072,
            internal_activation_dtype="input",
            with_bias=True,
            solution="gluon",
            hidden=None,
            swiglu_form=None,
            activation_clamped=False,
            expert_id_repeats=False,
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
        )
    finally:
        Platform.override(real_platform)
        registry.clear_cache()

    assert plan["apply_kernel_name"] != kernel_name


def test_kimi3_a8_plan_preserves_unclipped_a16_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @dataclass
    class FakeTensor:
        shape: tuple[int, ...]
        dtype: torch.dtype
        is_cuda: bool = True

        def is_contiguous(self) -> bool:
            return True

    def fake_tensor(dtype: torch.dtype, *shape: int) -> FakeTensor:
        return FakeTensor(shape, dtype)

    tensors = (
        fake_tensor(torch.bfloat16, 896, 7168),
        fake_tensor(torch.bfloat16, 3584, 7168),
        fake_tensor(torch.bfloat16, 1536, 7168),
        fake_tensor(torch.bfloat16, 7168, 768),
        fake_tensor(torch.uint8, 112, 6144, 1792),
        fake_tensor(torch.uint8, 112, 6144, 112),
        fake_tensor(torch.uint8, 112, 7168, 1536),
        fake_tensor(torch.uint8, 112, 7168, 96),
    )
    plan = {"apply_kernel_name": "gluon_mxfp4_a8w4_situ_ep_precomputed_moe_apply"}
    monkeypatch.setattr(
        _moe_pkg,
        "select_kernel",
        lambda *_args, **_kwargs: object(),
    )

    assert _moe_pkg.latent_moe_decode_pipeline_available(
        *tensors,
        plan,
        topk=16,
        linear_clamp=None,
    )
    assert _moe_pkg.latent_moe_decode_pipeline_available(
        *tensors,
        plan,
        topk=16,
        linear_clamp=25.0,
    )
    assert not _moe_pkg.latent_moe_decode_pipeline_available(
        *tensors,
        plan,
        topk=16,
    )

    a16_plan = {"apply_kernel_name": "gluon_mxfp4_a16w4_situ_ep_precomputed_moe_apply"}
    assert _moe_pkg.latent_moe_decode_pipeline_available(
        *tensors,
        a16_plan,
        topk=16,
    )


def test_kimi3_mxfp4_situ_tp_selection_on_cdna5(
    mi450_platform: PlatformInfo,
) -> None:
    kernel_name = "gluon_mxfp4_a8w4_situ_gfx1250_precomputed_moe_apply"
    registry = KernelRegistry.get()
    if registry.get_by_name(kernel_name) is None:
        pytest.skip(f"{kernel_name} is unavailable")
    real_platform = Platform.get()
    try:
        Platform.override(mi450_platform)
        registry.clear_cache()
        plan = kernel_moe_plan(
            "mxfp4",
            input_dtype=torch.bfloat16,
            activation="situ",
            routing_mode="precomputed_topk",
            ep_size=1,
            ispp=384,
            internal_activation_dtype="input",
            solution="gluon",
            hidden=None,
            swiglu_form=None,
            activation_clamped=False,
            expert_id_repeats=False,
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
        )
    finally:
        Platform.override(real_platform)
        registry.clear_cache()

    _assert_moe_plan(
        plan,
        apply=kernel_name,
        preprocessor="gluon_mxfp4_gfx1250_situ_moe_weights",
    )
    assert plan["activation"] == "situ"
    assert plan["support_routing"] is False


def test_dsv41_mxfp4_swiglu_tp_selection_on_cdna5(
    mi450_platform: PlatformInfo,
) -> None:
    kernel_name = "gluon_mxfp4_gfx1250_precomputed_moe_apply"
    registry = KernelRegistry.get()
    if registry.get_by_name(kernel_name) is None:
        pytest.skip(f"{kernel_name} is unavailable")
    real_platform = Platform.get()
    try:
        Platform.override(mi450_platform)
        registry.clear_cache()
        plan = kernel_moe_plan(
            "mxfp4",
            input_dtype=torch.bfloat16,
            activation="swiglu",
            routing_mode="precomputed_topk",
            ep_size=1,
            ispp=576,
            internal_activation_dtype="input",
            hidden=5120,
            swiglu_form="standard",
            activation_clamped=True,
            expert_id_repeats=False,
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
        )
    finally:
        Platform.override(real_platform)
        registry.clear_cache()

    _assert_moe_plan(
        plan,
        apply=kernel_name,
        preprocessor="gluon_mxfp4_gfx1250_moe_weights",
    )


def _make_fake_gluon_mxfp4_layer(top_k: int) -> torch.nn.Module:
    """Minimal ``w`` exposing only the attributes the apply wrapper reads.

    The downstream ``gluon_mxfp_dynamic_mxfp4_fused_moe`` is spied on, so the
    weight/scale tensors are never dereferenced by a real kernel launch.
    """
    w = torch.nn.Module()
    w.top_k = top_k
    w.w13_weight_triton_tensor = object()
    w.w2_weight_triton_tensor = object()
    w.w13_precision_config = type("PC", (), {"b_mx_scale": object()})()
    w.w2_precision_config = type(
        "PC", (), {"b_mx_scale": object(), "out_dtype": torch.bfloat16}
    )()
    return w


@pytest.mark.parametrize(
    "num_tokens, expect_forwarded",
    [
        (1, True),  # M <= _DIRECT_DECODE_MAX_M -> direct decode
        (2, True),  # M == _DIRECT_DECODE_MAX_M -> direct decode
        (3, True),  # previously-gapped interval (2, 4): now forwarded too
        (4, True),  # M >= _PRECOMPUTED_MFMA_MIN_M -> precomputed MFMA decode
        (16, True),  # large M still forwards for the generic precomputed route
    ],
)
def test_gluon_mxfp4_dynamic_apply_forwards_precomputed_topk_by_batch_size(
    num_tokens: int,
    expect_forwarded: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test for precomputed-top-k forwarding across batch sizes.

    ``gluon_mxfp4_dynamic_moe_apply`` now forwards the caller's precomputed
    ``topk_weights`` / ``topk_ids`` for every batch size when they are
    supplied, and lets the downstream dispatch pick the tuned kernel. This
    guards against regressing the old M=3 gap, where batches in the open
    interval (_DIRECT_DECODE_MAX_M, _PRECOMPUTED_MFMA_MIN_M) silently dropped
    the precomputed top-k and recomputed routing from ``router_logits``.
    """
    if not hasattr(_moe_gluon, "gluon_mxfp4_dynamic_moe_apply"):
        pytest.skip("gluon mxfp4 dynamic apply is AMD-only")

    captured: dict[str, object] = {}

    def fake_fused_moe(*args, **kwargs):
        captured["precomputed_topk_weights"] = kwargs.get("precomputed_topk_weights")
        captured["precomputed_topk_ids"] = kwargs.get("precomputed_topk_ids")
        return "sentinel"

    monkeypatch.setattr(
        _moe_gluon, "gluon_mxfp_dynamic_mxfp4_fused_moe", fake_fused_moe
    )

    w = _make_fake_gluon_mxfp4_layer(top_k=1)
    x = torch.empty((num_tokens, 16), dtype=torch.bfloat16)
    router_logits = torch.empty((num_tokens, 8), dtype=torch.float32)
    topk_weights = torch.ones((num_tokens, 1), dtype=torch.float32)
    topk_ids = torch.zeros((num_tokens, 1), dtype=torch.int32)

    out = _moe_gluon.gluon_mxfp4_dynamic_moe_apply(
        {},
        x,
        w,
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
    )

    assert out == "sentinel"
    if expect_forwarded:
        assert captured["precomputed_topk_weights"] is topk_weights
        assert captured["precomputed_topk_ids"] is topk_ids
    else:
        # Reserved for batch sizes that intentionally drop precomputed top-k;
        # currently none do, so this branch guards against a future regression.
        assert captured["precomputed_topk_weights"] is None
        assert captured["precomputed_topk_ids"] is None


@pytest.mark.parametrize(
    "num_tokens,expected_decode",
    [
        pytest.param(32, True, id="bpe-16"),
        pytest.param(33, False, id="bpe-16.5"),
    ],
)
def test_gluon_mxfp4_gfx1250_apply_selects_kernel_by_average_bpe(
    num_tokens: int,
    expected_decode: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not hasattr(_moe_gluon, "gluon_mxfp4_gfx1250_precomputed_moe_apply"):
        pytest.skip("gfx1250 Gluon MXFP4 apply is AMD-only")

    captured: dict[str, object] = {}

    def fake_fused_moe(*args, **kwargs):
        captured["decode"] = kwargs.get("decode")
        return "sentinel"

    monkeypatch.setattr(
        _moe_gluon.fused_mxfp_gfx1250,
        "gluon_mxfp_precomputed_mxfp4_fused_moe",
        fake_fused_moe,
    )

    num_experts = 4
    top_k = 2
    w = torch.nn.Module()
    w.w13_weight_triton_tensor = torch.empty((num_experts, 0, 0))
    w.w2_weight_triton_tensor = object()
    w.w13_precision_config = type("PC", (), {"b_mx_scale": object()})()
    w.w2_precision_config = type(
        "PC", (), {"b_mx_scale": object(), "out_dtype": torch.bfloat16}
    )()
    x = torch.empty((num_tokens, 16), dtype=torch.bfloat16)
    router_logits = torch.empty((num_tokens, num_experts), dtype=torch.float32)
    topk_weights = torch.ones((num_tokens, top_k), dtype=torch.float32)
    topk_ids = torch.zeros((num_tokens, top_k), dtype=torch.int32)

    out = _moe_gluon.gluon_mxfp4_gfx1250_precomputed_moe_apply(
        {},
        x,
        w,
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
    )

    assert out == "sentinel"
    assert captured["decode"] is expected_decode


@pytest.mark.parametrize(
    "internal_activation_dtype,expected",
    [("fp8", "fp8"), ("input", "mxfp4"), ("mxfp4", "mxfp4")],
)
def test_gluon_mxfp4_gfx1250_apply_forwards_activation_dtype(
    internal_activation_dtype: str,
    expected: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not hasattr(_moe_gluon, "gluon_mxfp4_gfx1250_precomputed_moe_apply"):
        pytest.skip("gfx1250 Gluon MXFP4 apply is AMD-only")

    captured: dict[str, object] = {}

    def fake_fused_moe(*args, **kwargs):
        captured["activation_dtype"] = kwargs.get("activation_dtype")
        return "sentinel"

    monkeypatch.setattr(
        _moe_gluon.fused_mxfp_gfx1250,
        "gluon_mxfp_precomputed_mxfp4_fused_moe",
        fake_fused_moe,
    )

    w = torch.nn.Module()
    w.w13_weight_triton_tensor = torch.empty((4, 0, 0))
    w.w2_weight_triton_tensor = object()
    w.w13_precision_config = type("PC", (), {"b_mx_scale": object()})()
    w.w2_precision_config = type(
        "PC", (), {"b_mx_scale": object(), "out_dtype": torch.bfloat16}
    )()

    out = _moe_gluon.gluon_mxfp4_gfx1250_precomputed_moe_apply(
        {"internal_activation_dtype": internal_activation_dtype},
        torch.empty((2, 16), dtype=torch.bfloat16),
        w,
        torch.empty((2, 4), dtype=torch.float32),
        topk_weights=torch.ones((2, 2), dtype=torch.float32),
        topk_ids=torch.zeros((2, 2), dtype=torch.int32),
    )

    assert out == "sentinel"
    assert captured["activation_dtype"] == expected


def test_gluon_mxfp4_gfx1250_situ_apply_forwards_activation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    apply_name = "gluon_mxfp4_a8w4_situ_gfx1250_precomputed_moe_apply"
    if not hasattr(_moe_gluon, apply_name):
        pytest.skip("gfx1250 Gluon MXFP4 SiTU apply is AMD-only")

    captured: dict[str, object] = {}

    def fake_fused_moe(*args, **kwargs):
        captured.update(kwargs)
        return "sentinel"

    monkeypatch.setattr(
        _moe_gluon.fused_mxfp_gfx1250,
        "gluon_mxfp_precomputed_mxfp4_fused_moe",
        fake_fused_moe,
    )

    num_experts = 16
    w = torch.nn.Module()
    w.activation_situ_beta = 4.0
    w.activation_situ_linear_beta = 25.0
    w.w13_weight_triton_tensor = torch.empty((num_experts, 0, 0))
    w.w2_weight_triton_tensor = object()
    w.w13_precision_config = type("PC", (), {"b_mx_scale": object()})()
    w.w2_precision_config = type(
        "PC", (), {"b_mx_scale": object(), "out_dtype": torch.bfloat16}
    )()
    output = torch.empty((1, 16), dtype=torch.bfloat16)
    x = torch.empty_like(output)
    router_logits = torch.empty((1, num_experts), dtype=torch.float32)
    topk_weights = torch.ones((1, num_experts), dtype=torch.float32)
    topk_ids = torch.arange(num_experts, dtype=torch.int32).view(1, -1)

    apply = getattr(_moe_gluon, apply_name)
    out = apply(
        {},
        x,
        w,
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        out=output,
    )

    assert out == "sentinel"
    assert captured["activation"] == "situ"
    assert captured["situ_beta"] == 4.0
    assert captured["situ_linear_beta"] == 25.0
    assert captured["decode"] is True
    assert captured["out"] is output


def _moe_apply_unquant_trtllm() -> object:
    plan = kernel_moe_plan(
        "unquant",
        input_dtype=torch.bfloat16,
        activation="silu",
        requires_deferred_finalize=True,
        ep_size=2,
        ispp=128,
        internal_activation_dtype="input",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    _assert_moe_plan(
        plan,
        apply="flashinfer_trtllm_unquant_moe_apply",
        preprocessor="flashinfer_trtllm_unquant_moe_weights",
    )
    x = torch.empty((4, 16), dtype=torch.bfloat16)
    router_logits = torch.empty((4, 8), dtype=torch.float32)
    return kernel_moe_apply(
        plan,
        x,
        torch.nn.Module(),
        router_logits,
        do_finalize=False,
        routing_staged=False,
    )


def _moe_topk_bias(tokens: int) -> object:
    """Exercise bias-router selection across specialized and portable batches."""
    router_logits = torch.empty((tokens, 256), dtype=torch.float32)
    correction_bias = torch.empty((256,), dtype=torch.float32)
    return kernel_moe_topk(
        router_logits,
        top_k=6,
        score_function="sqrt_softplus",
        selection_method="topk",
        renormalize=True,
        routed_scaling_factor=1.0,
        correction_bias=correction_bias,
    )


def _moe_topk_hash() -> object:
    router_logits = torch.empty((2, 384), dtype=torch.bfloat16)
    hash_indices_table = torch.zeros((8, 6), dtype=torch.int32)
    input_ids = torch.zeros((2,), dtype=torch.int64)
    return kernel_moe_topk(
        router_logits,
        top_k=6,
        score_function="sqrt_softplus",
        selection_method="hash",
        renormalize=True,
        routed_scaling_factor=1.0,
        hash_indices_table=hash_indices_table,
        input_ids=input_ids,
    )


def _moe_apply_unquant_cutlass() -> object:
    plan = kernel_moe_plan(
        "unquant",
        input_dtype=torch.bfloat16,
        activation="swiglu",
        ep_size=2,
        ispp=128,
        internal_activation_dtype="input",
        hidden=None,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    _assert_moe_plan(
        plan,
        apply="flashinfer_cutlass_unquant_moe_apply",
        preprocessor="flashinfer_cutlass_unquant_moe_weights",
    )
    x = torch.empty((4, 16), dtype=torch.bfloat16)
    router_logits = torch.empty((4, 8), dtype=torch.float32)
    return kernel_moe_apply(
        plan, x, torch.nn.Module(), router_logits, routing_staged=False
    )


def _moe_apply_fp8_cutlass() -> object:
    plan = kernel_moe_plan(
        "fp8",
        input_dtype=torch.bfloat16,
        activation="silu",
        ep_size=2,
        ispp=128,
        fp8_scale_block_shape=(128, 128),
        internal_activation_dtype="input",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    _assert_moe_plan(
        plan,
        apply="flashinfer_cutlass_fp8_moe_apply",
        preprocessor="flashinfer_cutlass_fp8_moe_weights",
    )
    x = torch.empty((4, 16), dtype=torch.bfloat16)
    router_logits = torch.empty((4, 8), dtype=torch.float32)
    return kernel_moe_apply(
        plan, x, torch.nn.Module(), router_logits, routing_staged=False
    )


def _moe_apply_mxfp4_plan(
    *,
    activation: str,
    ispp: int,
    internal_activation_dtype: str,
    solution: str | None,
    hidden: int = 5120,
    ep_size: int = 8,
    swiglu_form: str | None = "standard",
    activation_clamped: bool = True,
    expert_id_repeats: bool = False,
) -> dict:
    # DeepSeek-V4.1-Flash on one EP8 rank: SwiGLU experts, 5120-wide hidden,
    # 2304-wide FFN, dense EP (no all-to-all). Kimi-K3 differs by SiTU and a
    # 3072-wide FFN.
    return kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation=activation,
        routing_mode="precomputed_topk",
        a2a_backend="none",
        ep_size=ep_size,
        ispp=ispp,
        hidden=hidden,
        swiglu_form=swiglu_form if activation == "swiglu" else None,
        activation_clamped=activation_clamped,
        expert_id_repeats=expert_id_repeats,
        internal_activation_dtype=internal_activation_dtype,
        solution=solution,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )


def _moe_apply_mxfp4_invoke(plan: dict) -> object:
    x = torch.empty((4, 16), dtype=torch.bfloat16)
    router_logits = torch.empty((4, 8), dtype=torch.float32)
    return kernel_moe_apply(
        plan, x, torch.nn.Module(), router_logits, routing_staged=False
    )


def _moe_apply_mxfp4_cutlass_w4a16() -> object:
    plan = _moe_apply_mxfp4_plan(
        activation="swiglu",
        ispp=2304,
        internal_activation_dtype="input",
        solution=None,
    )
    _assert_moe_plan(
        plan,
        apply="flashinfer_cutlass_mxfp4_w4a16_moe_apply",
        preprocessor="flashinfer_cutlass_mxfp4_w4a16_moe_weights",
    )
    return _moe_apply_mxfp4_invoke(plan)


def _moe_apply_mxfp4_cutlass_w4a8() -> object:
    plan = _moe_apply_mxfp4_plan(
        activation="swiglu",
        ispp=2304,
        internal_activation_dtype="fp8",
        solution=None,
    )
    _assert_moe_plan(
        plan,
        apply="flashinfer_cutlass_mxfp4_w4a8_moe_apply",
        preprocessor="flashinfer_cutlass_mxfp4_w4a8_moe_weights",
    )
    return _moe_apply_mxfp4_invoke(plan)


def _moe_apply_mxfp4_marlin_explicit() -> object:
    plan = _moe_apply_mxfp4_plan(
        activation="swiglu",
        ispp=2304,
        internal_activation_dtype="input",
        solution="marlin",
    )
    _assert_moe_plan(
        plan,
        apply="marlin_mxfp4_precomputed_moe_apply",
        preprocessor="marlin_mxfp4_moe_weights",
    )
    return _moe_apply_mxfp4_invoke(plan)


def _moe_apply_mxfp4_misaligned_hidden_auto() -> object:
    # The cutlass scales are int32 views along K, so a hidden size that is not
    # a multiple of 128 must be vetoed at plan time, keeping marlin under auto
    # instead of failing later in weight preprocessing.
    plan = _moe_apply_mxfp4_plan(
        activation="swiglu",
        ispp=2304,
        internal_activation_dtype="input",
        solution=None,
        hidden=2880,
    )
    _assert_moe_plan(
        plan,
        apply="marlin_mxfp4_precomputed_moe_apply",
        preprocessor="marlin_mxfp4_moe_weights",
    )
    return _moe_apply_mxfp4_invoke(plan)


def _moe_apply_mxfp4_generalized_swiglu_auto() -> object:
    # MiniMax-M3 style SwiGLU (sigmoid alpha, up-branch beta): neither the
    # cutlass epilogue nor marlin's silu_and_mul implements it, so a TP layout
    # stays on the Triton kernel under auto instead of failing in preprocessing.
    plan = _moe_apply_mxfp4_plan(
        activation="swiglu",
        ispp=2304,
        internal_activation_dtype="input",
        solution=None,
        ep_size=1,
        swiglu_form="generalized",
    )
    _assert_moe_plan(
        plan,
        apply="triton_mxfp4_precomputed_moe_apply",
        preprocessor="triton_mxfp4_moe_weights",
    )
    return _moe_apply_mxfp4_invoke(plan)


def _moe_apply_mxfp4_zero_experts_auto() -> object:
    # LongCat zero experts are rewritten to a placeholder id with weight zero,
    # so one token may repeat an expert id; FlashInfer's permutation cannot
    # take that, marlin can.
    plan = _moe_apply_mxfp4_plan(
        activation="swiglu",
        ispp=2304,
        internal_activation_dtype="input",
        solution=None,
        expert_id_repeats=True,
    )
    _assert_moe_plan(
        plan,
        apply="marlin_mxfp4_precomputed_moe_apply",
        preprocessor="marlin_mxfp4_moe_weights",
    )
    return _moe_apply_mxfp4_invoke(plan)


def test_mxfp4_w4a8_needs_the_swiglu_clamp() -> None:
    # Humming's fixed FC2 activation scale needs the SwiGLU clamp; an FP8
    # activation request for an unclamped layer must fail closed at plan time
    # rather than saturate FP8 at runtime.
    if not _is_hopper(Platform.get()):
        pytest.skip("Hopper registrations only")
    with pytest.raises(kernel_NoKernelFoundError):
        _moe_apply_mxfp4_plan(
            activation="swiglu",
            ispp=2304,
            internal_activation_dtype="fp8",
            solution=None,
            activation_clamped=False,
        )
    with pytest.raises(kernel_NoKernelFoundError):
        _moe_apply_mxfp4_plan(
            activation="swiglu",
            ispp=2304,
            internal_activation_dtype="fp8",
            solution=None,
            activation_clamped=False,
        )
    plan = _moe_apply_mxfp4_plan(
        activation="swiglu",
        ispp=2304,
        internal_activation_dtype="fp8",
        solution=None,
        activation_clamped=True,
    )
    assert plan["apply_kernel_name"] == "flashinfer_cutlass_mxfp4_w4a8_moe_apply"


@pytest.mark.parametrize(
    "platform_fixture,solution,weights_dtype,deferred",
    [
        ("b200_platform", "flashinfer_trtllm", torch.bfloat16, True),
        ("h100_platform", "flashinfer_cutlass", torch.float32, False),
    ],
)
def test_mxfp4_plan_preserves_consumer_weight_precision(
    request, platform_fixture, solution, weights_dtype, deferred
) -> None:
    if not Platform.get().is_nvidia:
        pytest.skip("FlashInfer registrations require NVIDIA")
    host_platform = Platform.get()
    try:
        Platform.override(request.getfixturevalue(platform_fixture))
        plan = _moe_apply_mxfp4_plan(
            activation="swiglu",
            ispp=2304,
            internal_activation_dtype="input",
            solution=solution,
        )
        assert plan["topk_weights_dtype"] == weights_dtype
        assert plan["supports_deferred_finalize"] == deferred
    finally:
        Platform.override(host_platform)


def test_mxfp4_fp8_activation_fails_closed_on_backends_without_a_w4a8_kernel() -> None:
    # --moe-mxfp4-fp8-activation is not gated by a backend allowlist in
    # ServerArgs; the plan refuses a backend that has no FP8-activation kernel.
    if not _is_hopper(Platform.get()):
        pytest.skip("Hopper registrations only")
    for solution in ("marlin", "triton"):
        with pytest.raises(kernel_NoKernelFoundError):
            _moe_apply_mxfp4_plan(
                activation="swiglu",
                ispp=2304,
                internal_activation_dtype="fp8",
                solution=solution,
            )
        with pytest.raises(kernel_NoKernelFoundError):
            _moe_apply_mxfp4_plan(
                activation="swiglu",
                ispp=2304,
                internal_activation_dtype="fp8",
                solution=solution,
            )


def _moe_apply_mxfp4_situ_auto() -> object:
    # The cutlass epilogue has no SiTU, so Kimi-K3 keeps marlin under auto.
    plan = _moe_apply_mxfp4_plan(
        activation="situ",
        ispp=3072,
        internal_activation_dtype="input",
        solution=None,
    )
    _assert_moe_plan(
        plan,
        apply="marlin_mxfp4_precomputed_moe_apply",
        preprocessor="marlin_mxfp4_moe_weights",
    )
    return _moe_apply_mxfp4_invoke(plan)


def _moe_apply_fp8_trtllm() -> object:
    plan = kernel_moe_plan(
        "fp8",
        input_dtype=torch.bfloat16,
        activation="silu",
        ep_size=2,
        ispp=128,
        fp8_scale_block_shape=(128, 128),
        internal_activation_dtype="input",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    _assert_moe_plan(
        plan,
        apply="flashinfer_trtllm_fp8_moe_apply",
        preprocessor="flashinfer_trtllm_fp8_moe_process_weights",
    )
    x = torch.empty((4, 16), dtype=torch.bfloat16)
    router_logits = torch.empty((4, 8), dtype=torch.float32)
    return kernel_moe_apply(
        plan, x, torch.nn.Module(), router_logits, routing_staged=False
    )


def _moe_apply_nvfp4_trtllm() -> object:
    plan = kernel_moe_plan(
        "nvfp4",
        input_dtype=torch.bfloat16,
        activation="swiglu",
        requires_deferred_finalize=True,
        ep_size=2,
        ispp=128,
        internal_activation_dtype="input",
        hidden=None,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    _assert_moe_plan(
        plan,
        apply="flashinfer_trtllm_nvfp4_moe_apply",
        preprocessor="flashinfer_trtllm_nvfp4_moe_weights",
    )
    x = torch.empty((4, 16), dtype=torch.bfloat16)
    router_logits = torch.empty((4, 8), dtype=torch.float32)
    return kernel_moe_apply(
        plan,
        x,
        torch.nn.Module(),
        router_logits,
        do_finalize=False,
        routing_staged=False,
    )


def _moe_apply_nvfp4_cutlass() -> object:
    plan = kernel_moe_plan(
        "nvfp4",
        input_dtype=torch.bfloat16,
        activation="swiglu",
        ep_size=2,
        ispp=128,
        internal_activation_dtype="input",
        solution="flashinfer_cutlass",
        hidden=None,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    _assert_moe_plan(
        plan,
        apply="flashinfer_cutlass_nvfp4_moe_apply",
        preprocessor="flashinfer_cutlass_nvfp4_moe_weights",
    )
    x = torch.empty((4, 16), dtype=torch.bfloat16)
    router_logits = torch.empty((4, 8), dtype=torch.float32)
    return kernel_moe_apply(
        plan, x, torch.nn.Module(), router_logits, routing_staged=False
    )


def _moe_apply_nvfp4_trtllm_routed() -> object:
    plan = kernel_moe_plan(
        "nvfp4",
        input_dtype=torch.bfloat16,
        activation="swiglu",
        routing_mode="precomputed_topk",
        ep_size=2,
        ispp=128,
        internal_activation_dtype="input",
        solution="flashinfer_trtllm",
        hidden=None,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    _assert_moe_plan(
        plan,
        apply="flashinfer_trtllm_nvfp4_routed_moe_apply",
        preprocessor="flashinfer_trtllm_nvfp4_moe_weights",
    )
    assert plan["support_routing"] is False
    x = torch.empty((4, 16), dtype=torch.bfloat16)
    router_logits = torch.empty((4, 8), dtype=torch.float32)
    topk_weights = torch.empty((4, 2), dtype=torch.float32)
    topk_ids = torch.empty((4, 2), dtype=torch.int32)
    return kernel_moe_apply(
        plan,
        x,
        torch.nn.Module(),
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )


def _moe_apply_nvfp4_trtllm_unconstrained_routing() -> object:
    # No routing_mode requested: the kernel-routing registration must keep
    # winning under solution "flashinfer_trtllm" (its callers pass only
    # router_logits), so the routed variant sits at a lower priority.
    plan = kernel_moe_plan(
        "nvfp4",
        input_dtype=torch.bfloat16,
        activation="swiglu",
        ep_size=2,
        ispp=128,
        internal_activation_dtype="input",
        solution="flashinfer_trtllm",
        hidden=None,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    _assert_moe_plan(
        plan,
        apply="flashinfer_trtllm_nvfp4_moe_apply",
        preprocessor="flashinfer_trtllm_nvfp4_moe_weights",
    )
    assert plan["support_routing"] is True
    x = torch.empty((4, 16), dtype=torch.bfloat16)
    router_logits = torch.empty((4, 8), dtype=torch.float32)
    return kernel_moe_apply(
        plan, x, torch.nn.Module(), router_logits, routing_staged=False
    )


def _moe_apply_unquant_trtllm_routed() -> object:
    plan = kernel_moe_plan(
        "unquant",
        input_dtype=torch.bfloat16,
        activation="swiglu",
        routing_mode="precomputed_topk",
        ep_size=2,
        ispp=128,
        internal_activation_dtype="input",
        solution="flashinfer_trtllm",
        hidden=None,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    _assert_moe_plan(
        plan,
        apply="flashinfer_trtllm_unquant_routed_moe_apply",
        preprocessor="flashinfer_trtllm_unquant_moe_weights",
    )
    assert plan["support_routing"] is False
    x = torch.empty((4, 16), dtype=torch.bfloat16)
    router_logits = torch.empty((4, 8), dtype=torch.float32)
    topk_weights = torch.empty((4, 2), dtype=torch.float32)
    topk_ids = torch.empty((4, 2), dtype=torch.int32)
    return kernel_moe_apply(
        plan,
        x,
        torch.nn.Module(),
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )


def _moe_apply_nvfp4_deepep_cutedsl() -> object:
    plan = kernel_moe_plan(
        "nvfp4",
        input_dtype=torch.bfloat16,
        activation="silu",
        a2a_backend="deepep",
        ep_size=2,
        ispp=128,
        internal_activation_dtype="input",
        process_group=object(),
        deepep_mode="low_latency",
        solution="flashinfer_cutedsl",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    _assert_moe_plan(
        plan,
        apply="flashinfer_cutedsl_deepep_nvfp4_moe_apply",
        preprocessor="flashinfer_cutedsl_deepep_nvfp4_moe_weights",
    )
    x = torch.empty((4, 16), dtype=torch.bfloat16)
    router_logits = torch.empty((4, 8), dtype=torch.float32)
    return kernel_moe_apply(
        plan, x, torch.nn.Module(), router_logits, routing_staged=False
    )


def _moe_apply_fp8_deepep_deep_gemm() -> object:
    plan = kernel_moe_plan(
        "fp8",
        input_dtype=torch.bfloat16,
        activation="silu",
        routing_mode="precomputed_topk",
        a2a_backend="deepep",
        ep_size=2,
        ispp=256,
        fp8_scale_block_shape=(128, 128),
        internal_activation_dtype="input",
        process_group=object(),
        solution="deep_gemm",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    _assert_moe_plan(
        plan,
        apply="deep_gemm_deepep_fp8_moe_apply",
        preprocessor="deep_gemm_deepep_fp8_moe_weights",
    )
    assert plan["support_routing"] is False
    x = torch.empty((4, 16), dtype=torch.bfloat16)
    router_logits = torch.empty((4, 8), dtype=torch.float32)
    topk_weights = torch.empty((4, 2), dtype=torch.float32)
    topk_ids = torch.empty((4, 2), dtype=torch.int32)
    return kernel_moe_apply(
        plan,
        x,
        torch.nn.Module(),
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )


def _moe_apply_mxfp4_trtllm() -> object:
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="swiglu",
        ep_size=2,
        ispp=128,
        internal_activation_dtype="input",
        with_bias=True,
        hidden=None,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    _assert_moe_plan(
        plan,
        apply="flashinfer_trtllm_mxfp4_moe_apply",
        preprocessor="flashinfer_trtllm_mxfp4_moe_weights",
    )
    x = torch.empty((4, 16), dtype=torch.bfloat16)
    router_logits = torch.empty((4, 8), dtype=torch.float32)
    return kernel_moe_apply(
        plan, x, torch.nn.Module(), router_logits, routing_staged=False
    )


def _moe_apply_mxfp4_triton() -> object:
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="swiglu",
        routing_mode="precomputed_topk",
        ispp=128,
        internal_activation_dtype="mxfp4",
        with_bias=False,
        solution="triton",
        hidden=None,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    _assert_moe_plan(
        plan,
        apply="triton_mxfp4_precomputed_moe_apply",
        preprocessor="triton_mxfp4_moe_weights",
    )
    x = torch.empty((4, 16), dtype=torch.bfloat16)
    router_logits = torch.empty((4, 8), dtype=torch.float32)
    topk_weights = torch.empty((4, 2), dtype=torch.float32)
    topk_ids = torch.empty((4, 2), dtype=torch.int64)
    return kernel_moe_apply(
        plan,
        x,
        torch.nn.Module(),
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )


def _moe_apply_fp8_block(ispp: int, apply: str, preprocessor: str | None) -> object:
    plan = kernel_moe_plan(
        "fp8",
        input_dtype=torch.bfloat16,
        activation="silu",
        ep_size=1,
        ispp=ispp,
        fp8_scale_block_shape=(128, 128),
        internal_activation_dtype="input",
        hidden=6144,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    _assert_moe_plan(plan, apply=apply, preprocessor=preprocessor)
    x = torch.empty((4, 16), dtype=torch.bfloat16)
    router_logits = torch.empty((4, 8), dtype=torch.float32)
    topk_weights = torch.empty((4, 2), dtype=torch.float32)
    topk_ids = torch.empty((4, 2), dtype=torch.int64)
    return kernel_moe_apply(
        plan,
        x,
        torch.nn.Module(),
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )


def _moe_apply_unquant_triton() -> object:
    plan = kernel_moe_plan(
        "unquant",
        input_dtype=torch.bfloat16,
        activation="swiglu",
        routing_mode="precomputed_topk",
        ispp=128,
        internal_activation_dtype="input",
        with_bias=False,
        solution="triton",
        hidden=None,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    _assert_moe_plan(
        plan,
        apply="triton_bf16_precomputed_moe_apply",
        preprocessor=None,
    )
    x = torch.empty((4, 16), dtype=torch.bfloat16)
    router_logits = torch.empty((4, 8), dtype=torch.float32)
    topk_weights = torch.empty((4, 2), dtype=torch.float32)
    topk_ids = torch.empty((4, 2), dtype=torch.int64)
    return kernel_moe_apply(
        plan,
        x,
        torch.nn.Module(),
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )


def _moe_apply_mxfp4_gluon() -> object:
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="swiglu",
        ispp=128,
        internal_activation_dtype="fp8",
        with_bias=True,
        hidden=None,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    _assert_moe_plan(
        plan,
        apply="gluon_mxfp4_moe_apply",
        preprocessor="gluon_mxfp4_gfx950_moe_weights",
    )
    x = torch.empty((4, 16), dtype=torch.bfloat16)
    router_logits = torch.empty((4, 8), dtype=torch.float32)
    return kernel_moe_apply(
        plan, x, torch.nn.Module(), router_logits, routing_staged=False
    )


def _moe_apply_mxint4_trtllm() -> object:
    plan = kernel_moe_plan(
        "mxint4",
        input_dtype=torch.bfloat16,
        activation="swiglu",
        ep_size=2,
        ispp=256,
        internal_activation_dtype="input",
        hidden=None,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    _assert_moe_plan(
        plan,
        apply="flashinfer_trtllm_mxint4_moe_apply",
        preprocessor="flashinfer_trtllm_mxint4_moe_weights",
    )
    x = torch.empty((4, 16), dtype=torch.bfloat16)
    router_logits = torch.empty((4, 8), dtype=torch.float32)
    return kernel_moe_apply(
        plan, x, torch.nn.Module(), router_logits, routing_staged=False
    )


def _moe_apply_mxfp4_dynamic_tp() -> object:
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="silu",
        ep_size=1,
        ispp=2048,
        internal_activation_dtype="input",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    _assert_moe_plan(
        plan,
        apply="gluon_mxfp4_dynamic_moe_apply",
        preprocessor="gluon_mxfp4_gfx950_moe_weights",
    )
    x = torch.empty((4, 16), dtype=torch.bfloat16)
    router_logits = torch.empty((4, 8), dtype=torch.float32)
    return kernel_moe_apply(
        plan,
        x,
        torch.nn.Module(),
        router_logits,
        routing_staged=False,
    )


def _case(
    matches: Callable[[PlatformInfo], bool],
    arch: str,
    family: str,
    mode: str,
    expected: str,
    invoke: Callable[[], object],
    *,
    id_suffix: str | None = None,
) -> KernelApiSelectionCase:
    case_id = f"{arch}/{family}.{mode}/{expected}"
    if id_suffix is not None:
        case_id = f"{case_id}/{id_suffix}"
    return KernelApiSelectionCase(
        id=case_id,
        arch=arch,
        family=family,
        mode=mode,
        expected=expected,
        matches=matches,
        invoke=invoke,
    )


_CASES = [
    # GFX950 Gluon takes only contiguous BF16; GFX1250 Gluon takes every input.
    _case(
        _is_cdna4,
        "cdna4",
        "transform",
        "hadamard_transform",
        "gluon_hadamard_transform_128_gfx950",
        partial(_hadamard_transform, contiguous=True, dtype=torch.bfloat16),
        id_suffix="bf16-contiguous",
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "transform",
        "hadamard_transform",
        "triton_hadamard_transform_128",
        partial(_hadamard_transform, contiguous=False, dtype=torch.bfloat16),
        id_suffix="bf16-strided-fallback",
    ),
    *[
        _case(
            _is_cdna4,
            "cdna4",
            "transform",
            "hadamard_transform",
            "triton_hadamard_transform_128",
            partial(_hadamard_transform, contiguous=True, dtype=dtype),
            id_suffix=f"{dtype}-fallback",
        )
        for dtype in (torch.float16, torch.float32)
    ],
    _case(
        _is_cdna5,
        "cdna5",
        "transform",
        "hadamard_transform",
        "gluon_hadamard_transform_128_gfx1250",
        partial(_hadamard_transform, contiguous=False, dtype=torch.float32),
        id_suffix="fp32-strided",
    ),
    *[
        _case(
            _is_blackwell_plus,
            "blackwell-plus",
            "gemm",
            "mm",
            expected,
            partial(_mm_mxfp8, m),
            id_suffix=f"fp8-rows-{m}",
        )
        for m, expected in (
            (16, "flashinfer_mm_fp8_blockscale"),
            (17, "trtllm_cutedsl_mm_fp8_blockscale_large_m"),
            (24, "trtllm_cutedsl_mm_fp8_blockscale_large_m"),
            (31, "trtllm_cutedsl_mm_fp8_blockscale_large_m"),
            (32, "trtllm_cutedsl_mm_fp8_blockscale_large_m"),
            (33, "trtllm_cutedsl_mm_fp8_blockscale_large_m"),
        )
    ],
    # Attention API x architecture golden cases.
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsv41_index_topk",
        "gluon_dsv41_index_topk_gfx950",
        partial(_attention_dsv41_index_topk, 32, None, 68),
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsv41_index_topk",
        "gluon_dsv41_index_topk_gfx1250",
        partial(_attention_dsv41_index_topk, 32, None, 68),
    ),
    *[
        _case(
            _is_hopper_plus_with_flashmla_prefill,
            "hopper-plus",
            "attention",
            "dsv41_dense_prefill",
            f"{solution}_dsv41_dense_prefill",
            partial(_attention_dsv41_dense_prefill, width=640, heads=heads),
            id_suffix=f"heads{heads}",
        )
        for heads, solution in (
            (16, "triton"),
            (32, "triton"),
            (64, "flashmla"),
            (128, "flashmla"),
        )
    ],
    _case(
        _is_hopper,
        "hopper",
        "attention",
        "mha_prefill",
        "fa3_mha_prefill",
        _attention_prefill,
    ),
    _case(
        _is_hopper,
        "hopper",
        "attention",
        "mha_extend_with_kvcache",
        "fa3_mha_extend_with_kvcache",
        _attention_extend,
    ),
    _case(
        _is_hopper,
        "hopper",
        "attention",
        "mha_decode_with_kvcache",
        "fa3_mha_decode_with_kvcache",
        _attention_decode,
    ),
    _case(
        _is_hopper,
        "hopper",
        "attention",
        "attn_merge_state",
        "cuda_attn_merge_state",
        _attention_merge_state,
    ),
    _case(
        _is_blackwell_sm100,
        "blackwell-sm100",
        "attention",
        "mha_prefill",
        "fa4_mha_prefill",
        _attention_prefill,
    ),
    _case(
        _is_blackwell_sm100,
        "blackwell-sm100",
        "attention",
        "mha_extend_with_kvcache",
        "fa4_mha_extend_with_kvcache",
        _attention_extend,
    ),
    _case(
        _is_blackwell_sm100,
        "blackwell-sm100",
        "attention",
        "mha_decode_with_kvcache",
        "fa4_mha_decode_with_kvcache",
        _attention_decode,
    ),
    _case(
        _is_blackwell_sm100,
        "blackwell-sm100",
        "attention",
        "attn_merge_state",
        "cuda_attn_merge_state",
        _attention_merge_state,
    ),
    _case(
        _is_blackwell_sm103,
        "blackwell-sm103",
        "attention",
        "mha_extend_with_kvcache",
        "flashinfer_trtllm_mha_extend_with_kvcache",
        _attention_extend,
    ),
    _case(
        _is_blackwell_sm103,
        "blackwell-sm103",
        "attention",
        "mha_decode_with_kvcache",
        "flashinfer_trtllm_mha_decode_with_kvcache",
        _attention_decode,
    ),
    _case(
        _is_blackwell_sm103,
        "blackwell-sm103",
        "attention",
        "mha_prefill",
        "triton_mha_prefill",
        _attention_prefill,
    ),
    _case(
        _is_blackwell_sm103,
        "blackwell-sm103",
        "attention",
        "mha_prefill",
        "fa4_mha_prefill_sm103",
        partial(_attention_prefill, solution="fa4"),
        id_suffix="explicit-fa4",
    ),
    _case(
        _is_blackwell_sm103,
        "blackwell-sm103",
        "attention",
        "mha_extend_with_kvcache",
        "fa4_mha_extend_with_kvcache_sm103",
        partial(_attention_extend, solution="fa4"),
        id_suffix="explicit-fa4",
    ),
    _case(
        _is_blackwell_sm103,
        "blackwell-sm103",
        "attention",
        "mha_decode_with_kvcache",
        "fa4_mha_decode_with_kvcache_sm103",
        partial(_attention_decode, solution="fa4"),
        id_suffix="explicit-fa4",
    ),
    _case(
        _is_blackwell_sm103,
        "blackwell-sm103",
        "attention",
        "mha_extend_with_kvcache",
        "flashinfer_trtllm_mha_extend_with_kvcache",
        partial(_attention_extend, dtype=torch.float8_e4m3fn),
        id_suffix="fp8",
    ),
    _case(
        _is_blackwell_sm103,
        "blackwell-sm103",
        "attention",
        "mha_extend_with_kvcache",
        "fa4_mha_extend_with_kvcache_fp8_sm103",
        partial(_attention_extend, solution="fa4", dtype=torch.float8_e4m3fn),
        id_suffix="explicit-fa4-fp8",
    ),
    _case(
        _is_blackwell_sm103,
        "blackwell-sm103",
        "attention",
        "mha_decode_with_kvcache",
        "flashinfer_trtllm_mha_decode_with_kvcache",
        partial(_attention_decode, dtype=torch.float8_e4m3fn),
        id_suffix="fp8",
    ),
    _case(
        _is_blackwell_sm103,
        "blackwell-sm103",
        "attention",
        "mha_decode_with_kvcache",
        "fa4_mha_decode_with_kvcache_fp8_sm103",
        partial(_attention_decode, solution="fa4", dtype=torch.float8_e4m3fn),
        id_suffix="explicit-fa4-fp8",
    ),
    _case(
        _is_blackwell_sm103,
        "blackwell-sm103",
        "attention",
        "attn_merge_state",
        "cuda_attn_merge_state",
        _attention_merge_state,
    ),
    _case(
        _is_blackwell_sm103,
        "blackwell-sm103",
        "attention",
        "rel_mha_decode_with_kvcache",
        "fa4_rel_mha_decode_with_kvcache",
        _attention_rel_decode_multiquery_sliding,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsv41_dense_prefill",
        "gluon_dsv41_dense_prefill_gfx950",
        partial(_attention_dsv41_dense_prefill, width=640, heads=16),
        id_suffix="width640",
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsv41_dense_prefill",
        "gluon_dsv41_dense_prefill_gfx950",
        _attention_dsv41_dense_prefill_h64,
        id_suffix="width640-h64",
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsv41_dense_prefill",
        "triton_dsv41_dense_prefill",
        _attention_dsv41_dense_prefill_i64,
        id_suffix="width640-int64-metadata",
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsv41_dense_prefill",
        "gluon_dsv41_dense_prefill_gfx950",
        _attention_dsv41_dense_prefill_short,
        id_suffix="width128",
    ),
    # An E4M3 workspace takes the FP8-dot kernel at any width.
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsv41_dense_prefill",
        "gluon_dsv41_dense_prefill_fp8_gfx950",
        partial(_attention_dsv41_dense_prefill_e4m3, width=640, heads=64),
        id_suffix="e4m3-width640-h64",
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsv41_dense_prefill",
        "gluon_dsv41_dense_prefill_fp8_gfx950",
        partial(_attention_dsv41_dense_prefill_e4m3, width=133, heads=128),
        id_suffix="e4m3-width133-h128",
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsv41_dense_prefill",
        "gluon_dsv41_dense_prefill_gfx1250",
        partial(_attention_dsv41_dense_prefill, width=640, heads=16),
        id_suffix="width640",
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsv41_dense_prefill",
        "gluon_dsv41_dense_prefill_gfx1250",
        _attention_dsv41_dense_prefill_short,
        id_suffix="width128",
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "mha_prefill",
        "gluon_mha_prefill_gfx950",
        _attention_prefill,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "mha_extend_with_kvcache",
        "gluon_mha_extend_gfx950",
        _attention_extend,
    ),
    # Head dim 256 (Qwen3.8 full attention) takes the Gluon extend on BF16
    # and FP8 caches; a 16-token page has no Gluon extend and stays on Triton.
    *(
        _case(
            _is_cdna4,
            "cdna4",
            "attention",
            "mha_extend_with_kvcache",
            "gluon_mha_extend_gfx950",
            partial(_attention_extend, dtype=dtype, head_dim=256),
            id_suffix=f"hd256-{name}",
        )
        for name, dtype in (("bf16", torch.bfloat16), ("fp8", torch.float8_e4m3fn))
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "mha_extend_with_kvcache",
        "triton_mha_extend_with_kvcache",
        partial(_attention_extend, head_dim=256, page=16),
        id_suffix="hd256-page16",
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "mha_decode_with_kvcache",
        "gluon_mha_decode_gfx950",
        _attention_decode,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "mla_decode_with_kvcache",
        "gluon_mla_decode_bf16xfp8_gfx950_bh16bn128",
        _attention_mla_decode_fp8_k3,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "mla_decode_with_kvcache",
        "gluon_mla_decode_fp8xfp8_gfx950_bh16bn128",
        _attention_mla_decode_fp8q_k3,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "mla_decode_with_kvcache",
        "triton_mla_decode_with_kvcache",
        _attention_mla_decode_fp8q_unsupported_heads,
    ),
    # Gluon MLA decode takes no window, so a windowed draft block stays on
    # Triton: the window kernel on CDNA4, the portable kernel on CDNA5.
    *(
        _case(
            matches,
            arch,
            "attention",
            "mla_decode_with_kvcache",
            kernel,
            partial(_attention_mla_decode_windowed_k3, q_dtype, kv_dtype),
            id_suffix=f"windowed-{name}",
        )
        for matches, arch, kernel in (
            (_is_cdna4, "cdna4", "triton_mla_window_decode_with_kvcache"),
            (_is_cdna5, "cdna5", "triton_mla_decode_with_kvcache"),
        )
        for name, q_dtype, kv_dtype in (
            ("fp8xfp8", torch.float8_e4m3fn, torch.float8_e4m3fn),
            ("bf16xfp8", torch.bfloat16, torch.float8_e4m3fn),
            ("bf16xbf16", torch.bfloat16, torch.bfloat16),
        )
    ),
    # GLM-5.3's absorbing MLA prologue: decode-sized rows in one Triton
    # launch, past 8192 token-heads the per-head GEMM (K-major w_kc only),
    # which for a rotary write runs the prologue's own launch beside it.
    *(
        _case(
            _is_cdna4,
            "cdna4",
            "attention",
            "mla_absorb_prologue",
            kernel,
            invoke,
            id_suffix=name,
        )
        for name, kernel, invoke in (
            (
                "decode",
                "triton_mla_absorb_prologue",
                partial(_attention_mla_absorb_prologue, 4),
            ),
            (
                "8192-token-heads",
                "triton_mla_absorb_prologue",
                partial(_attention_mla_absorb_prologue, 512),
            ),
            (
                "n-major-w_kc-1024-rows",
                "triton_mla_absorb_prologue",
                partial(_attention_mla_absorb_prologue, 1024, k_major=False),
            ),
            (
                "8208-token-heads",
                "gluon_mla_absorb_prologue_gfx950",
                partial(_attention_mla_absorb_prologue, 513),
            ),
            (
                "prefill",
                "gluon_mla_absorb_prologue_gfx950",
                partial(_attention_mla_absorb_prologue, 8192),
            ),
            (
                "rotary-prefill",
                "gluon_mla_absorb_prologue_gfx950",
                partial(_attention_mla_absorb_prologue, 8192, heads=8, rotary=True),
            ),
        )
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "mla_prefill",
        "gluon_mla_prefill_gfx950",
        partial(_attention_mla_prefill, torch.bfloat16, 4, 1024, 1024, 16),
        id_suffix="bf16",
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "mla_prefill",
        "gluon_mla_prefill_8wave_gfx950",
        partial(_attention_mla_prefill, torch.float8_e4m3fn, 4, 1024, 1024, 16),
        id_suffix="fp8-full-gpu",
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "mla_prefill",
        "gluon_mla_prefill_8wave_gfx950",
        partial(_attention_mla_prefill, torch.float8_e5m2, 1, 128, 16384, 16),
        id_suffix="fp8-long-keys",
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "mla_prefill",
        "gluon_mla_prefill_gfx950",
        partial(_attention_mla_prefill, torch.float8_e4m3fn, 4, 256, 256, 16),
        id_suffix="fp8-short-keys",
    ),
    *[
        _case(
            _is_cdna4,
            "cdna4",
            "attention",
            "mla_prefill",
            (
                "gluon_mla_prefill_8wave_gfx950"
                if kv_len >= 1024
                else "gluon_mla_prefill_gfx950"
            ),
            partial(
                _attention_mla_prefill, torch.float8_e4m3fn, batch, 256, kv_len, 12
            ),
            id_suffix=f"fp8-batch{batch}-kv{kv_len}",
        )
        for batch in (1, 3)
        for kv_len in (513, 1023, 1024, 1025)
    ],
    # Ragged batches select on the average key length, including totals the
    # batch size does not divide.
    *[
        _case(
            _is_cdna4,
            "cdna4",
            "attention",
            "mla_prefill",
            expected,
            partial(
                _attention_mla_prefill_ragged, torch.float8_e4m3fn, 256, kv_lens, 12
            ),
            id_suffix=f"fp8-ragged-kv{'-'.join(map(str, kv_lens))}",
        )
        for kv_lens, expected in (
            ((1023, 1024, 1024), "gluon_mla_prefill_gfx950"),
            ((1024, 1024, 1025), "gluon_mla_prefill_8wave_gfx950"),
            ((512, 1536, 1024), "gluon_mla_prefill_8wave_gfx950"),
        )
    ],
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "mla_decode_projected_value",
        "gluon_mla_decode_projected_value_gfx1250",
        _attention_mla_decode_projected_value_amd,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "mla_decode_projected_value",
        "gluon_mla_decode_projected_value_gfx1250",
        lambda: _attention_mla_decode_projected_value_amd(16),
        id_suffix="h16",
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "mla_decode_projected_value",
        "gluon_mla_decode_projected_value_gfx1250",
        lambda: _attention_mla_decode_projected_value_amd(batch=8),
        id_suffix="batch8",
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "mla_project_value",
        "gluon_mla_project_value_gfx1250",
        _attention_mla_project_value_amd,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "mla_project_value",
        "gluon_mla_project_value_gfx1250",
        lambda: _attention_mla_project_value_amd(use_gate=True),
        id_suffix="sigmoid-gate",
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "mla_project_value",
        "gluon_mla_project_value_gfx1250",
        lambda: _attention_mla_project_value_amd(batch=8, use_gate=True),
        id_suffix="batch8-sigmoid-gate",
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "mla_normalize_project_query",
        "gluon_mla_normalize_project_query_gfx1250",
        _attention_mla_normalize_project_query_gfx1250,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "mla_normalize_project_query",
        "gluon_mla_normalize_project_query_gfx1250",
        lambda: _attention_mla_normalize_project_query_gfx1250(16),
        id_suffix="h16",
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "rel_mha_prefill",
        "gluon_rel_mha_prefill_gfx950",
        _attention_rel_prefill,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "rel_mha_extend_with_kvcache",
        "gluon_rel_mha_extend_gfx950",
        _attention_rel_extend,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "rel_mha_decode_with_kvcache",
        "gluon_rel_mha_decode_gfx950",
        _attention_rel_decode,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "rel_mha_decode_with_kvcache_page128_sliding",
        "gluon_rel_mha_decode_gfx950",
        _attention_rel_decode_page128_sliding,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "rel_mha_extend_with_kvcache_page256_sliding",
        "gluon_rel_mha_extend_gfx950",
        _attention_rel_extend_page256_sliding,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "rel_mha_decode_with_kvcache_page256_sliding",
        "gluon_rel_mha_decode_gfx950",
        _attention_rel_decode_page256_sliding,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "attn_merge_state",
        "triton_attn_merge_state",
        _attention_merge_state,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsa_decode",
        "gluon_dsa_decode_gfx950",
        _attention_dsa_decode,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsa_decode_fp8_dense_rank128",
        "gluon_dsa_decode_gfx950",
        _attention_dsa_decode_fp8_dense_rank128_q4,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsa_decode_fp8_e5m2_dense_rank128",
        "gluon_dsa_decode_gfx950",
        _attention_dsa_decode_fp8_e5m2_dense_rank128_q4,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsa_decode_fp8_dense_rank512",
        "gluon_dsa_decode_gfx950",
        _attention_dsa_decode_fp8_dense_rank512,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsa_decode_fp8_e5m2_dense_rank512",
        "gluon_dsa_decode_gfx950",
        _attention_dsa_decode_fp8_e5m2_dense_rank512,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsa_decode_fp8_sparse_rank512",
        "gluon_dsa_decode_gfx950",
        _attention_dsa_decode_fp8_sparse_rank512,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsa_decode_fp8_e5m2_sparse_rank512",
        "gluon_dsa_decode_gfx950",
        _attention_dsa_decode_fp8_e5m2_sparse_rank512,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsa_prefill",
        "gluon_dsa_prefill_gfx950",
        _attention_dsa_prefill,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsa_prefill_glm53_flash_bf16_dense",
        "gluon_dsa_prefill_gfx950",
        _attention_dsa_prefill_glm53_flash_bf16_dense,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsa_prefill_glm53_flash_fp8_dense",
        "gluon_dsa_prefill_fp8_dense_gfx950",
        _attention_dsa_prefill_glm53_flash_fp8_dense,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsa_prefill_glm53_flash_fp8_e5m2_dense",
        "gluon_dsa_prefill_fp8_dense_gfx950",
        _attention_dsa_prefill_glm53_flash_fp8_e5m2_dense,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsa_prefill_fp8_dense_rank512",
        "gluon_dsa_prefill_union_gfx950",
        _attention_dsa_prefill_fp8_dense,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsa_prefill_fp8_e5m2_dense_rank512",
        "gluon_dsa_prefill_union_gfx950",
        _attention_dsa_prefill_fp8_e5m2_dense,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsa_decode_topk",
        "gluon_dsa_decode_topk_fp8_gfx950",
        _attention_dsa_decode_topk,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsa_decode_topk",
        "gluon_dsa_decode_topk_fp8_gfx950",
        _attention_dsa_decode_topk_bf16_weights,
        id_suffix="bf16-weights",
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsa_decode_topk",
        "triton_dsa_decode_topk_fp8",
        _attention_dsa_decode_topk_logical,
        id_suffix="logical-offsets",
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsa_prefill_topk",
        "gluon_dsa_prefill_topk_fp8_gfx950",
        _attention_dsa_prefill_topk,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "dsa_prefill_topk",
        "gluon_dsa_prefill_topk_fp8_gfx950",
        _attention_dsa_prefill_topk_bf16_weights,
        id_suffix="bf16-weights",
    ),
    *(
        _case(
            _is_cdna4,
            "cdna4",
            "attention",
            operation,
            # Decode queries take the standard scorer; FP8 prefill queries the
            # multi-row one, BF16 prefill queries the standard one.
            (
                "gluon_dsa_prefill_topk_fp8_rows_gfx950"
                if operation == "dsa_prefill_topk" and dtype == torch.float8_e4m3fn
                else f"gluon_{operation}_standard_gfx950"
            ),
            lambda heads=heads, dtype=dtype, layout=layout, invoke=invoke: invoke(
                heads, dtype, layout
            ),
            id_suffix=(f"h{heads}-{str(dtype).removeprefix('torch.')}-{layout}"),
        )
        for operation, invoke in (
            ("dsa_decode_topk", _attention_dsa_decode_topk_standard),
            ("dsa_prefill_topk", _attention_dsa_prefill_topk_standard),
        )
        for heads in (32, 64)
        for dtype in (torch.bfloat16, torch.float8_e4m3fn)
        for layout in ("packed", "page_planar")
    ),
    # A bf16 index-K plane selects only the bf16 scorers.
    *(
        _case(
            _is_cdna4,
            "cdna4",
            "attention",
            operation,
            expected,
            partial(invoke, heads, weights_dtype),
            id_suffix=(
                f"bf16-plane-h{heads}-w{str(weights_dtype).removeprefix('torch.')}"
            ),
        )
        for operation, expected, invoke in (
            (
                "dsa_decode_topk",
                "gluon_dsa_decode_topk_bf16_gfx950",
                _attention_dsa_decode_topk_bf16_plane,
            ),
            (
                "dsa_prefill_topk",
                "gluon_dsa_prefill_topk_bf16_gfx950",
                _attention_dsa_prefill_topk_bf16_plane,
            ),
        )
        for heads in (32, 64)
        for weights_dtype in (torch.bfloat16, torch.float32)
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsa_decode",
        "gluon_dsa_decode_gfx1250",
        _attention_dsa_decode,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsa_decode_glm53_flash_bf16_dense",
        "gluon_dsa_decode_gfx1250",
        _attention_dsa_decode_glm53_flash_bf16_dense,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsa_prefill",
        "gluon_dsa_prefill_gfx1250",
        _attention_dsa_prefill,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsa_prefill_glm53_flash_bf16_dense",
        "gluon_dsa_prefill_gfx1250",
        _attention_dsa_prefill_glm53_flash_bf16_dense,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsa_prefill_glm53_flash_fp8_dense",
        "gluon_dsa_prefill_fp8_dense_gfx1250",
        _attention_dsa_prefill_glm53_flash_fp8_dense,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsa_prefill_glm53_flash_fp8_e5m2_dense",
        "gluon_dsa_prefill_fp8_dense_gfx1250",
        _attention_dsa_prefill_glm53_flash_fp8_e5m2_dense,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsa_decode",
        "gluon_dsa_decode_gfx1250",
        _attention_dsa_decode_fp8_dense_rank128,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsa_decode_fp8_e5m2_dense_rank128",
        "gluon_dsa_decode_gfx1250",
        _attention_dsa_decode_fp8_e5m2_dense_rank128_q4,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsa_decode_fp8_dense_rank512",
        "gluon_dsa_decode_gfx1250",
        _attention_dsa_decode_fp8_dense_rank512,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsa_decode_fp8_e5m2_dense_rank512",
        "gluon_dsa_decode_gfx1250",
        _attention_dsa_decode_fp8_e5m2_dense_rank512,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsa_decode_fp8_sparse_rank512",
        "gluon_dsa_decode_gfx1250",
        _attention_dsa_decode_fp8_sparse_rank512,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsa_decode_fp8_e5m2_sparse_rank512",
        "gluon_dsa_decode_gfx1250",
        _attention_dsa_decode_fp8_e5m2_sparse_rank512,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsa_prefill",
        "gluon_dsa_prefill_gfx1250",
        _attention_dsa_prefill_bf16_dense_rank128,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsa_prefill",
        "gluon_dsa_prefill_fp8_dense_gfx1250",
        _attention_dsa_prefill_fp8_dense,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsa_prefill_fp8_e5m2_dense_rank512",
        "gluon_dsa_prefill_fp8_dense_gfx1250",
        _attention_dsa_prefill_fp8_e5m2_dense,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsa_prefill_fp8_dense_rank128",
        "triton_dsa_prefill",
        _attention_dsa_prefill_fp8_dense_rank128,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsa_prefill_fp8_packed_rank512",
        "triton_dsa_prefill",
        _attention_dsa_prefill_fp8_packed_rank512,
    ),
    *(
        _case(
            _is_cdna5,
            "cdna5",
            "attention",
            operation,
            expected,
            lambda heads=heads, dtype=dtype, layout=layout, invoke=invoke: invoke(
                heads, dtype, layout
            ),
            id_suffix=(f"h{heads}-{str(dtype).removeprefix('torch.')}-{layout}"),
        )
        for operation, expected, invoke in (
            (
                "dsa_decode_topk",
                "gluon_dsa_decode_topk_standard_gfx1250",
                _attention_dsa_decode_topk_standard,
            ),
            (
                "dsa_prefill_topk",
                "gluon_dsa_prefill_topk_standard_gfx1250",
                _attention_dsa_prefill_topk_standard,
            ),
        )
        for heads in (32, 64)
        for dtype in (torch.bfloat16, torch.float8_e4m3fn)
        for layout in ("packed", "page_planar")
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsa_decode_topk",
        "gluon_dsa_decode_topk_fp8_gfx1250",
        _attention_dsa_decode_topk,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsa_decode_topk",
        "gluon_dsa_decode_topk_fp8_gfx1250",
        _attention_dsa_decode_topk_bf16_weights,
        id_suffix="bf16-weights",
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsa_prefill_topk",
        "gluon_dsa_prefill_topk_fp8_gfx1250",
        _attention_dsa_prefill_topk,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "dsa_prefill_topk",
        "gluon_dsa_prefill_topk_fp8_gfx1250",
        _attention_dsa_prefill_topk_bf16_weights,
        id_suffix="bf16-weights",
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "kpool_prefill_select_pools",
        "gluon_kpool_prefill_select_pools_fp8_gfx950",
        _attention_kpool_prefill_select_pools,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "kpool_prefill_select_pools",
        "gluon_kpool_prefill_select_pools_fp8_gfx1250",
        _attention_kpool_prefill_select_pools,
    ),
    _case(
        _is_hopper,
        "hopper",
        "attention",
        "kpool_prefill_select_pools",
        "deep_gemm_kpool_prefill_select_pools",
        _attention_kpool_prefill_select_pools,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "kpool_decode_select_candidates",
        "gluon_kpool_decode_select_candidates_gfx950",
        _attention_kpool_decode_select_candidates,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "kpool_decode_select_candidates",
        "gluon_kpool_decode_select_candidates_gfx1250",
        _attention_kpool_decode_select_candidates,
    ),
    _case(
        _is_hopper,
        "hopper",
        "attention",
        "kpool_decode_select_candidates",
        "triton_dense_kpool_decode_select_candidates",
        _attention_kpool_decode_select_candidates,
    ),
    _case(
        _is_supported_gpu,
        "supported-gpu",
        "attention",
        "kpool_expand_pools",
        "triton_kpool_expand_pools",
        _attention_kpool_expand_pools,
    ),
    _case(
        _is_supported_gpu,
        "supported-gpu",
        "attention",
        "kpool_decode_expand_pools",
        "triton_kpool_decode_expand_pools",
        _attention_kpool_decode_expand_pools,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "kpool_prefill_topk",
        "gluon_kpool_prefill_topk_fp8_gfx1250",
        lambda: _attention_kpool_prefill_topk(False),
        id_suffix="table-addressed",
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "attention",
        "kpool_prefill_topk",
        "gluon_kpool_prefill_topk_fp8_gfx1250",
        lambda: _attention_kpool_prefill_topk(True),
        id_suffix="prefill-plan",
    ),
    _case(
        _is_supported_gpu,
        "supported-gpu",
        "attention",
        "gdn_chunk_prefill",
        "triton_gdn_chunk_prefill",
        _attention_gdn_chunk_prefill,
    ),
    # GEMM API x architecture golden cases.
    _case(_is_supported_gpu, "supported-gpu", "gemm", "mm", "torch_mm", _mm_dense),
    _case(
        _is_supported_gpu,
        "supported-gpu",
        "gemm",
        "bmm",
        "torch_bmm",
        _bmm_dense,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "gemm",
        "mm",
        "torch_mm",
        _mm_dense_cdna4_aligned,
    ),
    _case(
        _is_hopper,
        "hopper",
        "gemm",
        "mm",
        "triton_mm_fp8_blockscale",
        lambda: _mm_mxfp8(4),
    ),
    _case(
        _is_blackwell_sm100,
        "blackwell-sm100",
        "gemm",
        "mm",
        "flashinfer_mm_fp8_blockscale",
        lambda: _mm_mxfp8(4),
    ),
    _case(
        _is_blackwell_sm100,
        "blackwell-sm100",
        "gemm",
        "mm",
        "flashinfer_cute_dsl_mm_nvfp4",
        partial(_mm_nvfp4, 4, 128, 64),
    ),
    _case(
        _is_blackwell_sm103,
        "blackwell-sm103",
        "gemm",
        "mm",
        "flashinfer_cute_dsl_mm_nvfp4",
        partial(_mm_nvfp4, 4, 128, 64),
    ),
    _case(
        _is_blackwell_plus,
        "blackwell-plus",
        "gemm",
        "mm",
        "cublaslt_mm_nvfp4",
        partial(_mm_nvfp4, _gemm_flashinfer.NVFP4_CUTE_DSL_MAX_M + 1, 128, 64),
        id_suffix="past-cute-dsl-m",
    ),
    _case(
        _is_blackwell_sm100,
        "blackwell-sm100",
        "gemm",
        "mm",
        "cublaslt_mm_nvfp4",
        partial(_mm_nvfp4, 4, 132, 64),
        id_suffix="n-not-8-aligned",
    ),
    _case(
        _is_blackwell_sm100,
        "blackwell-sm100",
        "gemm",
        "mm",
        "cublaslt_mm_nvfp4",
        partial(_mm_nvfp4, 4, 128, _gemm_flashinfer.NVFP4_CUTE_DSL_MAX_K // 2 + 16),
        id_suffix="past-cute-dsl-k",
    ),
    _case(
        _is_blackwell_sm100,
        "blackwell-sm100",
        "gemm",
        "mm",
        "flashinfer_cute_dsl_mm_nvfp4_a16",
        _mm_nvfp4_a16,
        id_suffix="nvfp4-a16",
    ),
    _case(
        _is_blackwell_sm103,
        "blackwell-sm103",
        "gemm",
        "mm",
        "flashinfer_cute_dsl_mm_nvfp4_a16",
        _mm_nvfp4_a16,
        id_suffix="nvfp4-a16",
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "gemm",
        "mm",
        "gluon_mm_fp8_blockscale_gfx950",
        lambda: _mm_mxfp8(4),
    ),
    *[
        _case(
            _is_cdna4,
            "cdna4",
            "gemm",
            "mm",
            expected,
            partial(_mm_fp32_blockscale, m, n, k, dtype),
            id_suffix=f"fp32-blockscale-m{m}-n{n}-k{k}-{dtype}",
        )
        for m, n, k, dtype, expected in (
            (17, 130, 3072, torch.bfloat16, "gluon_mm_fp8_blockscale_gfx950"),
            (896, 6144, 4096, torch.bfloat16, "gluon_mm_fp8_blockscale_gfx950"),
            (8192, 4096, 512, torch.bfloat16, "gluon_mm_fp8_blockscale_gfx950"),
            (4, 128, 512, torch.float16, "triton_mm_fp8_blockscale"),
        )
    ],
    # DeepSeek V4.1 MXFP8 projections on gfx950: the weight-streaming decode
    # kernel through 256 rows (ahead of the skinny kernel's 64-row range), or
    # 512 for shapes with a 512-row config, the large-tile kernel beyond, and
    # from 64 rows on for 2**26-element weights.
    # K 256 stays on the gfx950 decode kernel even above 256 rows.
    *[
        _case(
            _is_cdna4,
            "cdna4",
            "gemm",
            "mm",
            expected,
            partial(_mm_mxfp8_ue8m0, m, n, k),
            id_suffix=f"mxfp8-ue8m0-m{m}-n{n}-k{k}",
        )
        for m, n, k, expected in (
            (1, 1792, 5120, "gluon_mm_mxfp8_decode_gfx950"),
            (64, 1792, 5120, "gluon_mm_mxfp8_decode_gfx950"),
            (65, 5120, 2048, "gluon_mm_mxfp8_decode_gfx950"),
            (192, 5120, 2048, "gluon_mm_mxfp8_decode_gfx950"),
            (256, 5120, 2048, "gluon_mm_mxfp8_decode_gfx950"),
            (512, 5120, 2048, "gluon_mm_mxfp8_decode_gfx950"),
            (513, 5120, 2048, "gluon_mm_mxfp8_gfx950"),
            (256, 2048, 2048, "gluon_mm_mxfp8_decode_gfx950"),
            (257, 2048, 2048, "gluon_mm_mxfp8_gfx950"),
            (65, 25600, 6144, "gluon_mm_mxfp8_gfx950"),
            (256, 25600, 6144, "gluon_mm_mxfp8_gfx950"),
            (257, 6144, 256, "gluon_mm_mxfp8_decode_gfx950"),
            (2048, 6144, 256, "gluon_mm_mxfp8_decode_gfx950"),
            (174763, 6144, 256, "gluon_mm_mxfp8_decode_gfx950"),
            (2048, 1024, 32, "triton_mm_fp8_blockscale"),
            (2048, 1024, 64, "triton_mm_fp8_blockscale"),
            (2048, 1024, 96, "triton_mm_fp8_blockscale"),
            (2048, 8, 128, "triton_mm_fp8_blockscale"),
            (2048, 6144, 2048, "gluon_mm_mxfp8_gfx950"),
        )
    ],
    _case(
        _is_hopper_plus,
        "hopper-plus",
        "gemm",
        "dsv4_linear_fp32",
        "cuda_dsv3_dsv4_linear_fp32",
        _dsv4_linear_fp32,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "gemm",
        "dsv4_linear_fp32",
        "gluon_dsv4_linear_fp32_gfx1250",
        _dsv4_linear_fp32,
    ),
    # Quantization API x architecture golden cases.
    _case(
        _is_supported_gpu,
        "supported-gpu",
        "quantization",
        "fp8",
        "triton_quantize_fp8_roundtrip",
        _quantize_fp8,
    ),
    _case(
        _is_hopper,
        "hopper",
        "quantization",
        "mxfp8",
        "triton_quantize_mxfp8",
        _quantize_mxfp8,
    ),
    _case(
        _is_blackwell_sm100,
        "blackwell-sm100",
        "quantization",
        "mxfp8",
        "flashinfer_quantize_mxfp8",
        _quantize_mxfp8,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "gemm",
        "mm",
        "triton_mm_mxfp4",
        _mm_mxfp4,
    ),
    # Sampling API x architecture golden cases.
    _case(
        _is_nvidia_with_cute_dsl,
        "nvidia-cutedsl",
        "sampling",
        "argmax",
        "cute_dsl_argmax",
        _sampling_argmax,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "sampling",
        "argmax",
        "gluon_argmax_gfx950",
        _sampling_argmax,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "sampling",
        "argmax",
        "gluon_argmax_gfx1250",
        _sampling_argmax,
    ),
    # MoE API x architecture golden cases.
    *[
        _case(
            _is_cdna5,
            "cdna5",
            "moe",
            "topk",
            "gluon_sqrt_softplus_topk_gfx1250",
            partial(_moe_topk_bias, tokens=tokens),
            id_suffix=f"bias-tokens{tokens}",
        )
        for tokens in (1, 2, 17, 8192)
    ],
    _case(
        _is_cdna5,
        "cdna5",
        "moe",
        "topk",
        "gluon_sqrt_softplus_topk_gfx1250",
        _moe_topk_hash,
        id_suffix="hash",
    ),
    _case(
        _is_hopper_plus,
        "hopper-plus",
        "moe",
        "topk",
        "cuda_sqrt_softplus_topk",
        partial(_moe_topk_bias, tokens=2),
        id_suffix="bias",
    ),
    _case(
        _is_hopper_plus,
        "hopper-plus",
        "moe",
        "topk",
        "cuda_sqrt_softplus_topk",
        _moe_topk_hash,
        id_suffix="hash",
    ),
    *[
        _case(
            _is_cdna4,
            "cdna4",
            "moe",
            "topk",
            expected,
            partial(_moe_topk_bias, tokens=tokens),
            id_suffix=f"bias-tokens{tokens}",
        )
        for tokens, expected in (
            (1, "gluon_sqrt_softplus_topk_gfx950"),
            (2, "gluon_sqrt_softplus_topk_gfx950"),
            (17, "gluon_sqrt_softplus_topk_gfx950"),
            (8192, "gluon_sqrt_softplus_topk_gfx950"),
        )
    ],
    _case(
        _is_hopper,
        "hopper",
        "moe",
        "apply",
        "flashinfer_cutlass_unquant_moe_apply",
        _moe_apply_unquant_cutlass,
    ),
    _case(
        _is_hopper,
        "hopper",
        "moe",
        "apply",
        "flashinfer_cutlass_fp8_moe_apply",
        _moe_apply_fp8_cutlass,
    ),
    _case(
        _is_hopper,
        "hopper",
        "moe",
        "apply",
        "flashinfer_cutlass_mxfp4_w4a16_moe_apply",
        _moe_apply_mxfp4_cutlass_w4a16,
    ),
    _case(
        _is_hopper,
        "hopper",
        "moe",
        "apply",
        "flashinfer_cutlass_mxfp4_w4a8_moe_apply",
        _moe_apply_mxfp4_cutlass_w4a8,
    ),
    _case(
        _is_hopper,
        "hopper",
        "moe",
        "apply",
        "marlin_mxfp4_precomputed_moe_apply",
        _moe_apply_mxfp4_marlin_explicit,
        id_suffix="explicit",
    ),
    _case(
        _is_hopper,
        "hopper",
        "moe",
        "apply",
        "marlin_mxfp4_precomputed_moe_apply",
        _moe_apply_mxfp4_situ_auto,
        id_suffix="situ-auto",
    ),
    _case(
        _is_hopper,
        "hopper",
        "moe",
        "apply",
        "marlin_mxfp4_precomputed_moe_apply",
        _moe_apply_mxfp4_misaligned_hidden_auto,
        id_suffix="misaligned-hidden-auto",
    ),
    _case(
        _is_hopper,
        "hopper",
        "moe",
        "apply",
        "triton_mxfp4_precomputed_moe_apply",
        _moe_apply_mxfp4_generalized_swiglu_auto,
        id_suffix="generalized-swiglu-auto",
    ),
    _case(
        _is_hopper,
        "hopper",
        "moe",
        "apply",
        "marlin_mxfp4_precomputed_moe_apply",
        _moe_apply_mxfp4_zero_experts_auto,
        id_suffix="zero-experts-auto",
    ),
    _case(
        _is_blackwell_sm100,
        "blackwell-sm100",
        "moe",
        "apply",
        "flashinfer_trtllm_fp8_moe_apply",
        _moe_apply_fp8_trtllm,
    ),
    _case(
        _is_blackwell_sm100,
        "blackwell-sm100",
        "moe",
        "apply",
        "flashinfer_trtllm_unquant_moe_apply",
        _moe_apply_unquant_trtllm,
    ),
    _case(
        _is_blackwell_sm100,
        "blackwell-sm100",
        "moe",
        "apply",
        "flashinfer_trtllm_nvfp4_moe_apply",
        _moe_apply_nvfp4_trtllm,
    ),
    _case(
        _is_blackwell_sm100,
        "blackwell-sm100",
        "moe",
        "apply",
        "flashinfer_cutlass_nvfp4_moe_apply",
        _moe_apply_nvfp4_cutlass,
    ),
    _case(
        _is_blackwell_sm100,
        "blackwell-sm100",
        "moe",
        "apply",
        "flashinfer_trtllm_nvfp4_routed_moe_apply",
        _moe_apply_nvfp4_trtllm_routed,
    ),
    _case(
        _is_blackwell_sm100,
        "blackwell-sm100",
        "moe",
        "apply",
        "flashinfer_trtllm_nvfp4_moe_apply",
        _moe_apply_nvfp4_trtllm_unconstrained_routing,
    ),
    _case(
        _is_blackwell_sm100,
        "blackwell-sm100",
        "moe",
        "apply",
        "flashinfer_trtllm_unquant_routed_moe_apply",
        _moe_apply_unquant_trtllm_routed,
    ),
    _case(
        _is_blackwell_plus,
        "blackwell-plus",
        "moe",
        "apply",
        "flashinfer_cutedsl_deepep_nvfp4_moe_apply",
        _moe_apply_nvfp4_deepep_cutedsl,
    ),
    _case(
        _is_hopper_plus,
        "hopper-plus",
        "moe",
        "apply",
        "deep_gemm_deepep_fp8_moe_apply",
        _moe_apply_fp8_deepep_deep_gemm,
    ),
    _case(
        _is_blackwell_sm100,
        "blackwell-sm100",
        "moe",
        "apply",
        "flashinfer_trtllm_mxfp4_moe_apply",
        _moe_apply_mxfp4_trtllm,
    ),
    _case(
        _is_blackwell_sm100,
        "blackwell-sm100",
        "moe",
        "apply",
        "flashinfer_trtllm_mxint4_moe_apply",
        _moe_apply_mxint4_trtllm,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "residual",
        "mhc_pre",
        "triton_mhc_pre",
        _mhc_pre,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "residual",
        "mhc_post",
        "gluon_mhc_post_gfx950",
        _mhc_post,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "residual",
        "mhc_mixes",
        "gluon_mhc_mixes_gfx950",
        _mhc_mixes,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "residual",
        "mhc_apply_pre",
        "gluon_mhc_apply_pre_gfx950",
        _mhc_apply_pre,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "residual",
        "mhc_apply_pre",
        "gluon_mhc_apply_pre_gfx950",
        _mhc_apply_pre_fused_norm,
        id_suffix="fused_norm",
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "moe",
        "apply",
        "triton_mxfp4_precomputed_moe_apply",
        _moe_apply_mxfp4_triton,
    ),
    _case(
        _is_supported_gpu,
        "supported-gpu",
        "moe",
        "apply",
        "triton_bf16_precomputed_moe_apply",
        _moe_apply_unquant_triton,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "moe",
        "apply",
        "gluon_mxfp4_moe_apply",
        _moe_apply_mxfp4_gluon,
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "moe",
        "apply",
        "gluon_mxfp4_dynamic_moe_apply",
        _moe_apply_mxfp4_dynamic_tp,
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "moe",
        "apply",
        "triton_fp8_block_precomputed_moe_apply",
        partial(
            _moe_apply_fp8_block, 256, "triton_fp8_block_precomputed_moe_apply", None
        ),
    ),
    _case(
        _is_cdna5,
        "cdna5",
        "moe",
        "apply",
        "gluon_fp8_block_precomputed_moe_apply_gfx1250",
        partial(
            _moe_apply_fp8_block,
            512,
            "gluon_fp8_block_precomputed_moe_apply_gfx1250",
            None,
        ),
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "moe",
        "apply",
        "triton_fp8_block_precomputed_moe_apply",
        partial(
            _moe_apply_fp8_block, 256, "triton_fp8_block_precomputed_moe_apply", None
        ),
    ),
    _case(
        _is_cdna4,
        "cdna4",
        "moe",
        "apply",
        "gluon_fp8_block_precomputed_moe_apply",
        partial(
            _moe_apply_fp8_block,
            512,
            "gluon_fp8_block_precomputed_moe_apply",
            "gluon_fp8_moe_weights",
        ),
    ),
]


@pytest.fixture
def selected_kernel_spy(monkeypatch):
    active_case: dict[str, KernelApiSelectionCase | None] = {"case": None}
    calls: list[str] = []

    def fake_call(self: SelectedKernel, *args, **kwargs):
        case = active_case["case"]
        assert case is not None, "selected_kernel_spy used without an active case"
        calls.append(self.name)

        if case.family == "gemm":
            if case.mode == "dsv4_linear_fp32":
                hidden_states, weight = args[:2]
                return torch.empty(
                    (*hidden_states.shape[:-1], weight.shape[0]),
                    dtype=torch.float32,
                    device=hidden_states.device,
                )
            a, b, _a_scales, _b_scales, out_dtype = args[:5]
            if case.mode == "bmm":
                n = b.shape[-2]
                return torch.empty(
                    (a.shape[0], a.shape[1], n), dtype=out_dtype, device=a.device
                )
            n = b.shape[-1] if b.shape[0] == a.shape[-1] else b.shape[0]
            return torch.empty((a.shape[0], n), dtype=out_dtype, device=a.device)

        if case.family == "attention":
            if case.mode == "attn_merge_state":
                return torch.empty_like(kwargs["out_a"]), torch.empty_like(
                    kwargs["lse_a"]
                )
            if case.mode in {
                "kpool_decode_select_candidates",
                "kpool_expand_pools",
                "kpool_decode_expand_pools",
            }:
                rows = (args[0] if args else kwargs["pool_indices"]).shape[0]
                return (
                    torch.empty((rows, 512), dtype=torch.int32),
                    torch.empty((rows,), dtype=torch.int32),
                )
            if case.mode == "dsv41_select_verify_budget":
                return None
            if case.mode == "dsv41_index_topk":
                index_q = args[0]
                topk = args[6]
                candidate_topk = args[7]
                tokens = index_q.shape[0]
                return (
                    torch.empty(
                        (tokens, topk), dtype=torch.int32, device=index_q.device
                    ),
                    torch.empty((tokens,), dtype=torch.int32, device=index_q.device),
                    torch.empty(
                        (tokens, candidate_topk),
                        dtype=torch.int32,
                        device=index_q.device,
                    ),
                    torch.empty((tokens,), dtype=torch.int32, device=index_q.device),
                )
            if case.mode in {
                "mla_absorb_prologue",
                "mla_decode_projected_value",
                "mla_normalize_project_query",
                "mla_project_value",
            }:
                return kwargs["out"]
            q = kwargs["q"]
            if case.mode == "gdn_chunk_prefill":
                return GdnChunkPrefillResult(
                    out=torch.empty_like(q),
                    final_state=kwargs.get("initial_state"),
                )
            if kwargs.get("return_lse", False):
                lse = torch.empty(q.shape[:-1], dtype=torch.float32, device=q.device)
                return torch.empty_like(q), lse
            return torch.empty_like(q)

        if case.family == "sampling":
            (logits,) = args[:1]
            out = kwargs.get("out")
            if out is not None:
                return out
            return torch.empty(
                (logits.shape[0],), dtype=torch.int64, device=logits.device
            )

        if case.family == "transform":
            return torch.empty_like(args[0])

        if case.family == "moe":
            if case.mode == "topk":
                router_logits, top_k = args[:2]
                shape = (router_logits.shape[0], top_k)
                return (
                    torch.empty(shape, dtype=torch.float32),
                    torch.empty(shape, dtype=torch.int32),
                    torch.empty_like(router_logits, dtype=torch.float32),
                )
            return torch.empty_like(kwargs["x"])

        if case.family == "residual":
            if case.mode == "mhc_pre":
                residual = args[0]
                return (
                    torch.empty(
                        (*residual.shape[:-2], residual.shape[-1]),
                        dtype=residual.dtype,
                    ),
                    torch.empty(
                        (*residual.shape[:-1], 1),
                        dtype=torch.float32,
                    ),
                    torch.empty(
                        (*residual.shape[:-2], residual.shape[-2], residual.shape[-2]),
                        dtype=torch.float32,
                    ),
                )
            return torch.empty_like(args[1])

        return None

    monkeypatch.setattr(SelectedKernel, "__call__", fake_call)
    return active_case, calls


def _find_case(*, arch: str, family: str, mode: str) -> KernelApiSelectionCase:
    for case in _CASES:
        if case.arch == arch and case.family == family and case.mode == mode:
            return case
    raise AssertionError(f"missing golden case for {arch}/{family}.{mode}")


# Fixture platforms (see conftest.py) each case's arch tag runs under.
_ARCH_FIXTURES: dict[str, tuple[str, ...]] = {
    "hopper": ("h100_platform",),
    "hopper-plus": ("h100_platform", "b200_platform", "b300_platform"),
    "blackwell-sm100": ("b200_platform",),
    "blackwell-sm103": ("b300_platform",),
    "blackwell-plus": ("b200_platform", "b300_platform"),
    "cdna4": ("mi350_platform",),
    "cdna5": ("mi450_platform",),
    "supported-gpu": (
        "h100_platform",
        "b200_platform",
        "b300_platform",
        "mi350_platform",
    ),
    "nvidia-cutedsl": ("h100_platform", "b200_platform", "b300_platform"),
}


def test_mxfp8_quantizer_capabilities_match_architecture(
    h100_platform: PlatformInfo,
    b200_platform: PlatformInfo,
) -> None:
    if not Platform.get().is_nvidia:
        pytest.skip("FlashInfer quantization kernels are registered only on NVIDIA")

    registry = KernelRegistry.get()
    h100_names = {
        spec.name
        for spec in registry.get_for_operator(
            "quantization", "mxfp8", platform=h100_platform
        )
    }
    b200_names = {
        spec.name
        for spec in registry.get_for_operator(
            "quantization", "mxfp8", platform=b200_platform
        )
    }

    assert "flashinfer_quantize_mxfp8" not in h100_names
    assert "triton_quantize_mxfp8" in h100_names
    assert "flashinfer_quantize_mxfp8" in b200_names
    assert "triton_quantize_mxfp8" in b200_names


def test_b200_fp8_swiglu_selects_trtllm_routed_moe(
    b200_platform: PlatformInfo,
) -> None:
    if not Platform.get().is_nvidia:
        pytest.skip("FlashInfer MoE kernels are registered only on NVIDIA")

    real_platform = Platform.get()
    real_registry = KernelRegistry.get()
    try:
        Platform.override(b200_platform)
        KernelRegistry.reset()
        importlib.reload(_moe_flashinfer)

        plan = kernel_moe_plan(
            "fp8",
            input_dtype=torch.bfloat16,
            activation="swiglu",
            routing_mode="precomputed_topk",
            ep_size=4,
            ispp=2048,
            fp8_scale_block_shape=(128, 128),
            internal_activation_dtype="input",
            hidden=None,
            swiglu_form="standard",
            activation_clamped=False,
            expert_id_repeats=False,
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
        )

        assert plan["apply_kernel_name"] == ("flashinfer_trtllm_fp8_routed_moe_apply")
        assert plan["support_routing"] is False
        assert plan["supports_deferred_finalize"] is True
    finally:
        Platform.override(real_platform)
        KernelRegistry._instance = real_registry


@pytest.mark.parametrize(
    ("activation", "routing_mode", "trtllm_kernel"),
    [
        ("silu", None, "flashinfer_trtllm_fp8_moe_apply"),
        ("swiglu", "precomputed_topk", "flashinfer_trtllm_fp8_routed_moe_apply"),
    ],
)
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("platform_fixture", ["h100_platform", "b200_platform"])
def test_fp8_block_moe_selects_a_kernel_that_runs_the_input(
    request: pytest.FixtureRequest,
    platform_fixture: str,
    input_dtype: torch.dtype,
    activation: str,
    routing_mode: str | None,
    trtllm_kernel: str,
) -> None:
    if not Platform.get().is_nvidia:
        pytest.skip("FlashInfer MoE kernels are registered only on NVIDIA")

    # CUTLASS block-scaled FP8 runs on SM90 only; the TRT-LLM quantizer reads BF16 only.
    if platform_fixture == "h100_platform":
        expected = "flashinfer_cutlass_fp8_moe_apply"
    else:
        expected = trtllm_kernel if input_dtype == torch.bfloat16 else None

    real_platform = Platform.get()
    real_registry = KernelRegistry.get()
    try:
        Platform.override(request.getfixturevalue(platform_fixture))
        KernelRegistry.reset()
        importlib.reload(_moe_flashinfer)

        routing = {} if routing_mode is None else {"routing_mode": routing_mode}
        select = partial(
            kernel_moe_plan,
            "fp8",
            input_dtype=input_dtype,
            activation=activation,
            ep_size=4,
            ispp=2048,
            fp8_scale_block_shape=(128, 128),
            internal_activation_dtype="input",
            hidden=None,
            swiglu_form="standard" if activation == "swiglu" else None,
            activation_clamped=False,
            expert_id_repeats=False,
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
            **routing,
        )
        if expected is None:
            with pytest.raises(kernel_NoKernelFoundError):
                select()
        else:
            assert select()["apply_kernel_name"] == expected
    finally:
        Platform.override(real_platform)
        KernelRegistry._instance = real_registry


def test_cutlass_fp8_weights_attach_swiglu_tensors() -> None:
    if not Platform.get().is_nvidia:
        pytest.skip("FlashInfer cutlass MoE is registered only on NVIDIA")
    from tokenspeed_kernel.ops.moe.flashinfer import (
        flashinfer_cutlass_fp8_moe_weights,
    )

    def _fp8_arange(shape: tuple[int, ...]) -> torch.Tensor:
        size = 1
        for dim in shape:
            size *= dim
        return (
            torch.arange(size, dtype=torch.int64)
            .remainder(120)
            .to(torch.uint8)
            .reshape(shape)
            .view(torch.float8_e4m3fn)
        )

    def _weights(
        w13: torch.Tensor, w2: torch.Tensor, s13: torch.Tensor, s2: torch.Tensor
    ) -> torch.nn.Module:
        weights = torch.nn.Module()
        weights.w13_weight = torch.nn.Parameter(w13.clone(), requires_grad=False)
        weights.w2_weight = torch.nn.Parameter(w2.clone(), requires_grad=False)
        weights.w13_weight_scale_inv = torch.nn.Parameter(
            s13.clone(), requires_grad=False
        )
        weights.w2_weight_scale_inv = torch.nn.Parameter(
            s2.clone(), requires_grad=False
        )
        return weights

    num_experts, hidden, ispp = 2, 128, 128
    w13 = _fp8_arange((num_experts, 2 * ispp, hidden))
    w2 = _fp8_arange((num_experts, hidden, ispp))
    s13 = torch.rand((num_experts, 2 * ispp // 128, hidden // 128), dtype=torch.float32)
    s2 = torch.rand((num_experts, hidden // 128, ispp // 128), dtype=torch.float32)

    weights = _weights(w13, w2, s13, s2)
    weights.swiglu_arg = SimpleNamespace(alpha=None, limit=7.0)
    weights.swiglu_beta = 0.5
    flashinfer_cutlass_fp8_moe_weights({}, weights)

    expected_w13 = torch.cat((w13[:, ispp:], w13[:, :ispp]), dim=1)
    expected_s13 = torch.cat((s13[:, 1:], s13[:, :1]), dim=1).clamp(min=1e-10)
    assert torch.equal(
        weights.w13_weight.view(torch.uint8), expected_w13.view(torch.uint8)
    )
    torch.testing.assert_close(weights.w13_weight_scale_inv, expected_s13)
    torch.testing.assert_close(weights.w2_weight_scale_inv, s2.clamp(min=1e-10))
    assert weights.swiglu_alpha_t is None
    torch.testing.assert_close(
        weights.swiglu_beta_t, torch.full((num_experts,), 0.5, dtype=torch.float32)
    )
    torch.testing.assert_close(
        weights.swiglu_limit_t, torch.full((num_experts,), 7.0, dtype=torch.float32)
    )

    weights = _weights(w13, w2, s13, s2)
    weights.swiglu_arg = SimpleNamespace(alpha=None, limit=None)
    flashinfer_cutlass_fp8_moe_weights({}, weights)
    assert weights.swiglu_alpha_t is None
    assert weights.swiglu_beta_t is None
    assert weights.swiglu_limit_t is None


def _mxfp4_loader_weights(
    num_experts: int, hidden: int, ispp: int, seed: int
) -> torch.nn.Module:
    """Loader-format MXFP4 experts: uint8 codes and raw E8M0 bytes, [gate; up]."""
    generator = torch.Generator().manual_seed(seed)

    def _bytes(*shape: int) -> torch.Tensor:
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator)

    weights = torch.nn.Module()
    weights.w13_weight = torch.nn.Parameter(
        _bytes(num_experts, 2 * ispp, hidden // 2), requires_grad=False
    )
    weights.w13_weight_scale = torch.nn.Parameter(
        _bytes(num_experts, 2 * ispp, hidden // 32), requires_grad=False
    )
    weights.w2_weight = torch.nn.Parameter(
        _bytes(num_experts, hidden, ispp // 2), requires_grad=False
    )
    weights.w2_weight_scale = torch.nn.Parameter(
        _bytes(num_experts, hidden, ispp // 32), requires_grad=False
    )
    weights.swiglu_arg = SimpleNamespace(alpha=None, limit=10.0)
    weights.swiglu_beta = None
    weights.w13_input_layout = "concatenated"
    return weights


def test_cutlass_mxfp4_weights_interleave_and_attach(monkeypatch) -> None:
    """The preprocessors hand FlashInfer [up; gate] rows and attach the epilogue tensors.

    FlashInfer's SM90 interleavers are replaced by recording fakes: the layout
    contract is what this test pins, the kernels' own numerics are covered by
    the GPU test.
    """
    if not Platform.get().is_nvidia:
        pytest.skip("FlashInfer cutlass MoE is registered only on NVIDIA")
    module = _moe_flashinfer
    calls: list[tuple] = []

    def fake_weights(w: torch.Tensor, dtype: str) -> torch.Tensor:
        calls.append(("weights", w.clone(), dtype))
        return w + 1

    def fake_scales(s: torch.Tensor, group_size: int) -> torch.Tensor:
        calls.append(("scales", s.clone(), group_size))
        return s + 1

    def fake_humming(w: torch.Tensor, s: torch.Tensor):
        calls.append(("humming", w.clone(), s.clone()))
        return w + 1, s + 1, torch.full(w.shape[:1], 0.5, dtype=torch.float32)

    monkeypatch.setattr(
        module, "interleave_moe_weights_for_sm90_mixed_gemm", fake_weights
    )
    monkeypatch.setattr(
        module, "interleave_moe_scales_for_sm90_mixed_gemm", fake_scales
    )
    monkeypatch.setattr(
        module, "preprocess_moe_weights_for_sm90_mixed_gemm_humming", fake_humming
    )
    num_experts, hidden, ispp = 2, 256, 128
    weights = _mxfp4_loader_weights(num_experts, hidden, ispp, seed=3)
    w13, s13 = weights.w13_weight.data.clone(), weights.w13_weight_scale.data.clone()
    w2, s2 = weights.w2_weight.data.clone(), weights.w2_weight_scale.data.clone()
    up_gate_w13 = torch.cat((w13[:, ispp:], w13[:, :ispp]), dim=1)
    up_gate_s13 = torch.cat((s13[:, ispp:], s13[:, :ispp]), dim=1)

    module.flashinfer_cutlass_mxfp4_w4a16_moe_weights({}, weights)
    assert [c[0] for c in calls] == ["weights", "scales", "weights", "scales"]
    assert torch.equal(calls[0][1], up_gate_w13) and calls[0][2] == "fp4"
    assert torch.equal(calls[1][1], up_gate_s13) and calls[1][2] == 32
    assert torch.equal(calls[2][1], w2) and torch.equal(calls[3][1], s2)
    assert torch.equal(weights.w13_weight.data, up_gate_w13 + 1)
    assert torch.equal(weights.w2_weight.data, w2 + 1)
    assert weights.w13_weight_scale.dtype == torch.int32
    assert weights.w13_weight_scale.shape == (num_experts, 2 * ispp, hidden // 128)
    assert weights.w2_weight_scale.dtype == torch.int32
    assert weights.w2_weight_scale.shape == (num_experts, hidden, ispp // 128)
    torch.testing.assert_close(
        weights.swiglu_limit_t, torch.full((num_experts,), 10.0, dtype=torch.float32)
    )
    # Idempotent for the same layout; the other layout cannot follow.
    module.flashinfer_cutlass_mxfp4_w4a16_moe_weights({}, weights)
    assert len(calls) == 4
    with pytest.raises(ValueError, match="already interleaved"):
        module.flashinfer_cutlass_mxfp4_w4a8_moe_weights({}, weights)

    calls.clear()
    # W4A8's fixed FC2 activation scale is only sound under the clamp: an
    # unclamped layer is refused before any layout is touched.
    weights = _mxfp4_loader_weights(num_experts, hidden, ispp, seed=3)
    weights.swiglu_arg = SimpleNamespace(alpha=None, limit=None)
    with pytest.raises(ValueError, match="SwiGLU clamp"):
        module.flashinfer_cutlass_mxfp4_w4a8_moe_weights({}, weights)
    assert not calls
    weights = _mxfp4_loader_weights(num_experts, hidden, ispp, seed=3)
    module.flashinfer_cutlass_mxfp4_w4a8_moe_weights({}, weights)
    assert [c[0] for c in calls] == ["humming", "humming"]
    assert torch.equal(calls[0][1], up_gate_w13) and torch.equal(
        calls[0][2], up_gate_s13
    )
    assert torch.equal(calls[1][1], w2) and torch.equal(calls[1][2], s2)
    torch.testing.assert_close(
        weights.swiglu_limit_t, torch.full((num_experts,), 10.0, dtype=torch.float32)
    )
    # Humming residuals carry FlashInfer's fixed 2^6 exponent compensation.
    torch.testing.assert_close(
        weights.w13_weight_residual, torch.full((num_experts,), 32.0)
    )
    torch.testing.assert_close(
        weights.w2_weight_residual, torch.full((num_experts,), 32.0)
    )
    assert weights.fc2_act_scale.item() == 1.0 and weights.fc2_act_scale.ndim == 0

    # Rejections: non-standard SwiGLU knobs, interleaved gate/up rows, and an
    # FFN width whose E8M0 scales do not pack into int32.
    for attrs, match in (
        ({"swiglu_arg": SimpleNamespace(alpha=1.702, limit=7.0)}, "standard SwiGLU"),
        ({"swiglu_beta": 1.0}, "standard SwiGLU"),
        ({"w13_input_layout": "interleaved"}, "concatenated"),
    ):
        weights = _mxfp4_loader_weights(num_experts, hidden, ispp, seed=3)
        for name, value in attrs.items():
            setattr(weights, name, value)
        with pytest.raises(ValueError, match=match):
            module.flashinfer_cutlass_mxfp4_w4a16_moe_weights({}, weights)
    with pytest.raises(ValueError, match="ispp%128"):
        module.flashinfer_cutlass_mxfp4_w4a16_moe_weights(
            {}, _mxfp4_loader_weights(num_experts, hidden, 96, seed=3)
        )


def test_b300_rel_decode_registration_and_selection(
    b300_platform: PlatformInfo,
    selected_kernel_spy,
) -> None:
    if (
        not Platform.get().is_nvidia
        or importlib.util.find_spec("flash_attn.cute") is None
    ):
        pytest.skip("B300 registration simulation requires NVIDIA FA4")

    case = _find_case(
        arch="blackwell-sm103",
        family="attention",
        mode="rel_mha_decode_with_kvcache",
    )
    real_platform = Platform.get()
    real_registry = KernelRegistry.get()
    active_case, calls = selected_kernel_spy
    active_case["case"] = case

    try:
        Platform.override(b300_platform)
        KernelRegistry.reset()
        importlib.reload(_attention_flash_attn)
        importlib.reload(_attention_cuda_rmha)
        registry = KernelRegistry.get()

        expected_spec = registry.get_by_name(case.expected)
        assert expected_spec is not None
        assert expected_spec.capability.satisfied_by(b300_platform)

        plain_decode = registry.get_by_name("fa4_mha_decode_with_kvcache")
        assert plain_decode is not None
        assert not plain_decode.capability.satisfied_by(b300_platform)

        case.invoke()
        _attention_rel_decode_multiquery_full()

        assert calls == [case.expected, case.expected]
    finally:
        Platform.override(real_platform)
        KernelRegistry._instance = real_registry


def test_attn_merge_state_routes_to_triton_on_cdna4(
    mi350_platform: PlatformInfo,
    selected_kernel_spy,
) -> None:
    case = _find_case(arch="cdna4", family="attention", mode="attn_merge_state")
    registry = KernelRegistry.get()
    expected_spec = registry.get_by_name(case.expected)
    assert expected_spec is not None
    assert expected_spec.capability.satisfied_by(mi350_platform)

    real_platform = Platform.get()
    active_case, calls = selected_kernel_spy
    active_case["case"] = case
    try:
        Platform.override(mi350_platform)
        registry.clear_cache()

        case.invoke()

        assert calls == ["triton_attn_merge_state"]
    finally:
        Platform.override(real_platform)
        registry.clear_cache()


# gfx950's cores declare the ``slot_order`` trait, so their adapters take the
# choice (and consume it: the cores reduce slots in the order they arrive).
@pytest.mark.parametrize(
    ("entrypoint_name", "implementation_name", "forwards_warmup", "takes_slot_order"),
    [
        ("gluon_dsa_prefill_gfx950", "_dsa_prefill_impl", True, True),
        ("gluon_dsa_prefill_fp8_dense_gfx950", "_dsa_prefill_impl", True, True),
        ("gluon_dsa_prefill_union_gfx950", "_dsa_prefill_union_impl", False, True),
        ("gluon_dsa_prefill_gfx1250", "_dsa_prefill_gfx1250_impl", False, False),
        (
            "gluon_dsa_prefill_fp8_dense_gfx1250",
            "_dsa_prefill_gfx1250_impl",
            False,
            False,
        ),
    ],
)
def test_gluon_dsa_prefill_adapters_drop_unused_kv_seq_lens(
    entrypoint_name: str,
    implementation_name: str,
    forwards_warmup: bool,
    takes_slot_order: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entrypoint = getattr(_attention_gluon_dsa, entrypoint_name, None)
    if entrypoint is None:
        pytest.skip(f"{entrypoint_name} is unavailable")

    forwarded: dict[str, object] = {}
    expected = object()

    def fake_impl(*args, **kwargs):
        assert not args
        forwarded.update(kwargs)
        return expected

    monkeypatch.setattr(_attention_gluon_dsa, implementation_name, fake_impl)

    marker = object()
    for warming_up in (False, True):
        forwarded.clear()
        with kernel_warmup(enabled=warming_up):
            order = {"slot_order": "selection"} if takes_slot_order else {}
            result = entrypoint(marker=marker, kv_seq_lens=object(), **order)

        assert result is expected
        # The gfx950 launcher prepares its split variants during warmup.
        warmup = {"warm_split_variants": warming_up} if forwards_warmup else {}
        assert forwarded == {"marker": marker, **warmup}


@pytest.mark.parametrize(
    ("qk_nope_head_dim", "kv_lora_rank", "qk_rope_head_dim", "matches"),
    [
        pytest.param(128, 512, 0, True, id="nope128-norope"),
        pytest.param(128, 512, 64, True, id="nope128-rope64"),
        pytest.param(192, 512, 0, True, id="nope192-norope"),
        pytest.param(192, 512, 64, True, id="nope192-rope64"),
        pytest.param(256, 512, 0, True, id="glm53-flash"),
        pytest.param(256, 512, 64, True, id="nope256-rope64"),
        pytest.param(64, 512, 0, False, id="unsupported-nope"),
        pytest.param(256, 128, 0, False, id="unsupported-rank"),
        pytest.param(256, 512, 32, False, id="unsupported-rope"),
    ],
)
def test_gluon_dsa_prefill_fp8_dense_traits(
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    matches: bool,
) -> None:
    spec = KernelRegistry.get().get_by_name("gluon_dsa_prefill_fp8_dense_gfx950")
    if spec is None:
        pytest.skip("gfx950 Gluon DSA registration is unavailable")
    traits = {
        "q_len": 1,
        "qk_nope_head_dim": qk_nope_head_dim,
        "kv_lora_rank": kv_lora_rank,
        "qk_rope_head_dim": qk_rope_head_dim,
        "page_size": 64,
        "topk": 2051,
        "has_kv_cache": True,
        "has_sparse_kv_cache": False,
        "logit_cap": False,
        "return_lse": False,
        "topk_layout": "global_slots",
    }
    assert spec_matches_traits(spec, traits) is matches


_GLUON_MLA_FIXED_KERNELS = (
    "gluon_mla_decode_bf16xbf16_gfx950_bh16bn64",
    "gluon_mla_decode_bf16xbf16_gfx950_bh64",
    "gluon_mla_decode_bf16xbf16_gfx950_bh16_multiblock",
    "gluon_mla_decode_bf16xbf16_gfx950_bh64_small",
)


@pytest.mark.parametrize(
    "trait,value,matches",
    [
        pytest.param("num_q_heads", 12, True, id="matched"),
        pytest.param("num_q_heads", 16, True, id="h16"),
        pytest.param("num_q_heads", 32, False, id="unsupported-heads"),
        pytest.param("batch_size", 16, False, id="batch16"),
        pytest.param("value_head_dim", 64, False, id="unsupported-value"),
        pytest.param("page_size", 128, False, id="unsupported-page"),
        pytest.param("logit_cap", True, False, id="unsupported-logit-cap"),
    ],
)
def test_gluon_mla_projected_value_gfx1250_traits_are_narrow(
    trait: str,
    value: object,
    matches: bool,
) -> None:
    spec = KernelRegistry.get().get_by_name("gluon_mla_decode_projected_value_gfx1250")
    if spec is None:
        pytest.skip("gfx1250 Gluon MLA registration is unavailable")
    traits = {
        "batch_size": 1,
        "q_len": 1,
        "num_q_heads": 12,
        "value_head_dim": 128,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "page_size": 64,
        "gate_kind": "sigmoid",
        "logit_cap": False,
    }
    traits[trait] = value
    assert spec_matches_traits(spec, traits) is matches


@pytest.mark.parametrize(
    "batch_size,matches",
    [
        pytest.param(1, True, id="batch1"),
        pytest.param(8, True, id="batch8"),
        pytest.param(16, False, id="batch16"),
    ],
)
def test_gluon_mla_project_value_gfx1250_batch_traits(
    batch_size: int,
    matches: bool,
) -> None:
    spec = KernelRegistry.get().get_by_name("gluon_mla_project_value_gfx1250")
    if spec is None:
        pytest.skip("gfx1250 Gluon MLA projection registration is unavailable")
    traits = {
        "batch_size": batch_size,
        "num_q_heads": 12,
        "value_head_dim": 128,
        "kv_lora_rank": 512,
        "gate_kind": "sigmoid",
        "inputs_contiguous": True,
    }
    assert spec_matches_traits(spec, traits) is matches


def _require_gluon_mla_fixed_kernel(name: str):
    registry = KernelRegistry.get()
    if registry.get_by_name(_GLUON_MLA_FIXED_KERNELS[0]) is None:
        pytest.skip("gfx950 Gluon MLA registrations are unavailable")
    spec = registry.get_by_name(name)
    assert spec is not None
    return spec


@pytest.mark.parametrize("name", _GLUON_MLA_FIXED_KERNELS)
def test_gluon_mla_fixed_entrypoints_are_registered(name: str) -> None:
    _require_gluon_mla_fixed_kernel(name)


@pytest.mark.parametrize(
    "name,expected_batches",
    [
        pytest.param(
            "gluon_mla_decode_bf16xbf16_gfx950_bh16_multiblock",
            frozenset({1}),
            id="bh16-multiblock",
        ),
        pytest.param(
            "gluon_mla_decode_bf16xbf16_gfx950_bh64_small",
            frozenset({2, 4}),
            id="bh64-small",
        ),
        pytest.param(
            "gluon_mla_decode_bf16xbf16_gfx950_bh64",
            frozenset({64, 128}),
            id="bh64",
        ),
    ],
)
@pytest.mark.parametrize("batch", [1, 2, 3, 4, 64, 96, 128])
def test_gluon_mla_batch_registrations_have_disjoint_traits(
    name: str,
    expected_batches: frozenset[int],
    batch: int,
) -> None:
    spec = _require_gluon_mla_fixed_kernel(name)

    traits = {
        "batch_size": batch,
        "q_len": 1,
        "num_q_heads": 64,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "page_size": 64,
        "logit_cap": False,
        "return_lse": False,
    }
    matches = spec_matches_traits(spec, traits) and spec_matches_shape_traits(
        spec, traits
    )
    assert matches is (batch in expected_batches)


@pytest.mark.parametrize(
    "batch,expected",
    [
        pytest.param(
            1,
            "gluon_mla_decode_bf16xbf16_gfx950_bh16_multiblock",
            id="b1-bh16-multiblock",
        ),
        pytest.param(
            2,
            "gluon_mla_decode_bf16xbf16_gfx950_bh64_small",
            id="b2-bh64-small",
        ),
        pytest.param(
            4,
            "gluon_mla_decode_bf16xbf16_gfx950_bh64_small",
            id="b4-bh64-small",
        ),
        pytest.param(
            64,
            "gluon_mla_decode_bf16xbf16_gfx950_bh64",
            id="b64-bh64",
        ),
    ],
)
def test_gluon_mla_fixed_regime_auto_selection(
    batch: int,
    expected: str,
    mi350_platform: PlatformInfo,
    selected_kernel_spy,
) -> None:
    _require_gluon_mla_fixed_kernel(expected)
    case = _case(
        _is_cdna4,
        "cdna4",
        "attention",
        "mla_decode_with_kvcache",
        expected,
        lambda: _attention_mla_decode(batch),
    )
    host_platform = Platform.get()
    active_case, calls = selected_kernel_spy
    active_case["case"] = case
    registry = KernelRegistry.get()
    try:
        Platform.override(mi350_platform)
        registry.clear_cache()
        case.invoke()
    finally:
        Platform.override(host_platform)
        registry.clear_cache()

    assert calls == [expected]


@pytest.mark.parametrize(
    "platform_fixture,tokens,heads,layout",
    [
        # Prefill-sized rows the per-head GEMM cannot take: an N-major w_kc,
        # q_b rows whose heads start off 16 bytes, an unmeasured (N, K).
        ("mi350_platform", 1025, 8, {"k_major": False}),
        ("mi350_platform", 4096, 16, {"row_width": 260}),
        ("mi350_platform", 2048, 16, {"nope": 128}),
        # A K the one-launch write's MFMA chain does not split.
        ("mi350_platform", 4, 8, {"nope": 160}),
        # Only gfx950 has an absorbing prologue.
        ("h100_platform", 4, 16, {}),
        ("mi450_platform", 4, 16, {}),
    ],
)
def test_mla_absorb_prologue_declines_rows_no_kernel_takes(
    platform_fixture: str,
    tokens: int,
    heads: int,
    layout: dict,
    request: pytest.FixtureRequest,
) -> None:
    platform = request.getfixturevalue(platform_fixture)
    q_nope, _, w_kc = _mla_absorb_prologue_rows(tokens, heads, **layout)
    host_platform = Platform.get()
    registry = KernelRegistry.get()
    try:
        Platform.override(platform)
        registry.clear_cache()
        for rotary in (False, True):
            assert not _attention_mla_pkg.mla_absorb_prologue_folds(
                q_nope, w_kc, rotary=rotary, solution=None, override=None
            )
    finally:
        Platform.override(host_platform)
        registry.clear_cache()


@pytest.mark.parametrize("platform_fixture", ["mi350_platform", "mi450_platform"])
@pytest.mark.parametrize(("heads", "shards"), [(64, 1), (16, 4), (8, 4)])
def test_dsv41_index_topk_unsupported_gluon_geometry_selects_triton(
    platform_fixture, heads, shards, request, monkeypatch, selected_kernel_spy
):
    platform = request.getfixturevalue(platform_fixture)
    group = object() if shards > 1 else None
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: shards)
    case = _case(
        lambda platform: platform.is_amd,
        "cdna4",
        "attention",
        "dsv41_index_topk",
        "triton_dsv41_index_topk",
        partial(_attention_dsv41_index_topk, heads, group, 68),
    )
    active_case, calls = selected_kernel_spy
    active_case["case"] = case
    host_platform = Platform.get()
    registry = KernelRegistry.get()
    try:
        Platform.override(platform)
        registry.clear_cache()
        case.invoke()
        assert calls == [case.expected]
    finally:
        Platform.override(host_platform)
        registry.clear_cache()


@pytest.mark.parametrize("platform_fixture", ["mi350_platform", "mi450_platform"])
def test_dsv41_index_topk_fp8_rows_select_triton(
    platform_fixture, request, selected_kernel_spy
):
    platform = request.getfixturevalue(platform_fixture)
    case = _case(
        lambda platform: platform.is_amd,
        "cdna4",
        "attention",
        "dsv41_index_topk",
        "triton_dsv41_index_topk",
        partial(_attention_dsv41_index_topk, 32, None, 132),
    )
    active_case, calls = selected_kernel_spy
    active_case["case"] = case
    host_platform = Platform.get()
    registry = KernelRegistry.get()
    try:
        Platform.override(platform)
        registry.clear_cache()
        case.invoke()
        assert calls == [case.expected]
    finally:
        Platform.override(host_platform)
        registry.clear_cache()


@pytest.mark.parametrize(
    ("platform_fixture", "heads", "expected"),
    [
        ("mi350_platform", 64, True),
        ("mi350_platform", 128, True),
        ("mi350_platform", 32, False),
        ("mi450_platform", 64, False),
        ("h100_platform", 64, False),
        ("b200_platform", 128, False),
    ],
)
def test_dsv41_e4m3_prefill_workspace_needs_a_registered_kernel(
    platform_fixture, heads, expected, request
):
    """The runtime gathers an E4M3 prefill workspace only where a kernel
    takes it: gfx950 at 64 or 128 heads."""
    registry = KernelRegistry.get()
    if (
        expected
        and registry.get_by_name("gluon_dsv41_dense_prefill_fp8_gfx950") is None
    ):
        pytest.skip("the AMD kernel package registers the FP8 prefill kernel")
    platform = request.getfixturevalue(platform_fixture)
    host_platform = Platform.get()
    try:
        Platform.override(platform)
        registry.clear_cache()
        assert _attention_dsv41_pkg.supports_e4m3_prefill_workspace(heads) is expected
    finally:
        Platform.override(host_platform)
        registry.clear_cache()


_DSV41_OVERRIDES = {
    "gluon-attention": {
        "dsv41_selected_attention": "gluon_dsv41_selected_attention_gfx950"
    },
    "fp8-prefill": {"dsv41_dense_prefill": "gluon_dsv41_dense_prefill_fp8_gfx950"},
    "bf16-prefill": {"dsv41_dense_prefill": "gluon_dsv41_dense_prefill_gfx950"},
    "triton-attention": {"dsv41_selected_attention": "triton_dsv41_selected_attention"},
    "triton-attention+fp8-prefill": {
        "dsv41_selected_attention": "triton_dsv41_selected_attention",
        "dsv41_dense_prefill": "gluon_dsv41_dense_prefill_fp8_gfx950",
    },
    "triton-attention+bf16-prefill": {
        "dsv41_selected_attention": "triton_dsv41_selected_attention",
        "dsv41_dense_prefill": "gluon_dsv41_dense_prefill_gfx950",
    },
}


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("gluon-attention", True),
        ("fp8-prefill", True),
        ("bf16-prefill", False),
        ("triton-attention", False),
        ("triton-attention+fp8-prefill", True),
        ("triton-attention+bf16-prefill", False),
    ],
)
def test_dsv41_e4m3_prefill_workspace_follows_kernel_overrides(
    case, expected, mi350_platform
):
    """An override skips signature matching, so the probe makes the dense
    prefill selection of the selected-attention kernel that runs: Triton's
    keeps to the Triton solution unless dense prefill is forced as well."""
    from contextlib import ExitStack

    from tokenspeed_kernel.selection import kernel_override

    overrides = _DSV41_OVERRIDES[case]
    registry = KernelRegistry.get()
    if any(registry.get_by_name(kernel) is None for kernel in overrides.values()):
        pytest.skip("the AMD kernel package registers the gfx950 kernels")
    host_platform = Platform.get()
    try:
        Platform.override(mi350_platform)
        registry.clear_cache()
        with ExitStack() as stack:
            for mode, kernel in overrides.items():
                stack.enter_context(kernel_override("attention", mode, kernel))
            assert _attention_dsv41_pkg.supports_e4m3_prefill_workspace(64) is expected
    finally:
        Platform.override(host_platform)
        registry.clear_cache()


def test_dsv41_select_verify_budget_selects_triton(
    b300_platform, mi350_platform, selected_kernel_spy
):
    """Verify dsv41.select_verify_budget resolves to the Triton kernel."""
    case = _case(
        lambda _platform: True,
        "portable",
        "attention",
        "dsv41_select_verify_budget",
        "triton_dsv41_select_verify_budget",
        lambda: _attention_dsv41_pkg.select_verify_budget(
            torch.zeros((8, 5), dtype=torch.float32),
            request_slots=torch.arange(4, dtype=torch.int32),
            seq_lens=torch.full((4,), 128, dtype=torch.int32),
            profile_ranges=torch.tensor([[1, 8192]], dtype=torch.int32),
            profile_native_ms=torch.tensor([10.0], dtype=torch.float32),
            profile_capacities=torch.tensor([12], dtype=torch.int32),
            profile_step_ms=torch.tensor([[2.0]], dtype=torch.float32),
            selected_out=torch.empty((3,), dtype=torch.int32),
            padded_bs=4,
            context_advance=12,
            min_batch_size=1,
            min_gain=0.02,
        ),
    )
    active_case, calls = selected_kernel_spy
    host_platform = Platform.get()
    registry = KernelRegistry.get()
    try:
        for platform in (b300_platform, mi350_platform):
            calls.clear()
            active_case["case"] = case
            Platform.override(platform)
            registry.clear_cache()
            case.invoke()
            assert calls == [case.expected]
    finally:
        Platform.override(host_platform)
        registry.clear_cache()


def test_mha_plan_keeps_b300_prefill_prewrite(b300_platform):
    host_platform = Platform.get()
    registry = KernelRegistry.get()
    try:
        Platform.override(b300_platform)
        registry.clear_cache()
        for solution in (None, "fa4"):
            plan = _attention_mha_pkg.mha_plan(torch.bfloat16, 64, solution=solution)
            assert plan["extend_mode"] == "prewrite"
    finally:
        Platform.override(host_platform)
        registry.clear_cache()


@pytest.mark.parametrize(
    "arch_version,mixed_decode",
    [
        (ArchVersion(9, 5), False),
        (ArchVersion(12, 0), True),
        (ArchVersion(12, 5), False),
    ],
)
def test_mha_plan_runs_mixed_batch_decode_rows_where_a_kernel_asks(
    mi350_platform, arch_version, mixed_decode
):
    host_platform = Platform.get()
    registry = KernelRegistry.get()
    try:
        Platform.override(replace(mi350_platform, arch_version=arch_version))
        registry.clear_cache()
        for solution in (None, "triton"):
            plan = _attention_mha_pkg.mha_plan(torch.bfloat16, 64, solution=solution)
            assert plan["mixed_decode"] == mixed_decode
        plan = _attention_mha_pkg.mha_plan(torch.bfloat16, 64, solution="gluon")
        assert not plan["mixed_decode"]
    finally:
        Platform.override(host_platform)
        registry.clear_cache()


# Capture host-available registrations before the fixture clears them. CI runs
# this guard on each vendor; explicit DSV4.1 module checks also run across vendors.
_CASE_REGISTRATION_MODULES = {
    case.expected: impl.__module__
    for case in _CASES
    if (impl := KernelRegistry.get().get_impl(case.expected)) is not None
}


def test_selection_fixture_reloads_available_case_registrations():
    assert _attention_gluon_dsv41 in _RELOAD_MODULES
    assert _attention_triton_dsv41 in _RELOAD_MODULES
    registry = KernelRegistry.get()
    missing = {
        name: module
        for name, module in _CASE_REGISTRATION_MODULES.items()
        if registry.get_impl(name) is None
    }
    assert (
        not missing
    ), f"Add registration modules to _RELOAD_MODULES for missing cases: {missing}"


_CASE_PLATFORM_PARAMS = [
    pytest.param(
        case,
        fixture_name,
        id=f"{case.id}@{fixture_name.removesuffix('_platform')}",
    )
    for case in _CASES
    for fixture_name in _ARCH_FIXTURES[case.arch]
]


@pytest.mark.parametrize(("case", "platform_fixture"), _CASE_PLATFORM_PARAMS)
def test_kernel_api_selection(
    case: KernelApiSelectionCase,
    platform_fixture: str,
    selected_kernel_spy,
    request: pytest.FixtureRequest,
):
    platform = request.getfixturevalue(platform_fixture)
    host_platform = Platform.get()

    registry = KernelRegistry.get()
    expected_spec = registry.get_by_name(case.expected)
    if expected_spec is None:
        # Registrations are import-guarded on optional backend packages, so a
        # missing spec is only a failure when this host should run the case
        # natively.
        assert not case.matches(host_platform), (
            f"{case.expected!r} is not registered on "
            f"{host_platform.device_name} ({host_platform.arch_version})"
        )
        pytest.skip(f"{case.expected!r} is not registered (optional backend missing)")
    assert expected_spec.capability.satisfied_by(platform), (
        f"{case.expected!r} is registered but not compatible with "
        f"{platform.device_name} ({platform.arch_version})"
    )

    active_case, calls = selected_kernel_spy
    active_case["case"] = case
    try:
        Platform.override(platform)
        registry.clear_cache()

        case.invoke()
    finally:
        Platform.override(host_platform)
        registry.clear_cache()

    assert calls == [case.expected]


def test_fa3_declares_sinks_from_the_installed_signature(
    h100_platform: PlatformInfo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An FA3 build without ``sinks`` must not advertise sink support.

    Attention sinks reached FA3 after these entry points stabilized. When the
    installed build takes no ``sinks`` argument, the kernels have to declare
    ``sinks=False`` so selection skips them for a sink-bearing graph; declaring
    True would hand the leaf a graph it cannot serve and fail on an unexpected
    keyword inside ``flash_attn_with_kvcache``. Reaching the leaf anyway (a
    caller bypassing selection) must raise rather than silently compute
    sink-free attention.
    """
    if (
        not Platform.get().is_nvidia
        or importlib.util.find_spec("flash_attn_interface") is None
    ):
        pytest.skip("FA3 registration simulation requires NVIDIA FA3")

    # The has_sinks=True half substitutes nothing: it reads the installed
    # signature, so it only means anything on a build that takes `sinks`. On an
    # older build both halves probe False and the assertion below reports the
    # environment rather than the declaration under test.
    import inspect as _fa3_inspect

    import flash_attn_interface as _installed_fa3

    if (
        "sinks"
        not in _fa3_inspect.signature(_installed_fa3.flash_attn_with_kvcache).parameters
    ):
        pytest.skip("the installed FA3 build takes no `sinks` argument")

    real_platform = Platform.get()
    real_registry = KernelRegistry.get()
    import flash_attn_interface

    sink_modes = ("fa3_mha_prefill", "fa3_mha_extend_with_kvcache")
    decode = "fa3_mha_decode_with_kvcache"

    def sinkless_with_kvcache(**kwargs):
        # The older build's signature: no `sinks` parameter at all.
        raise AssertionError("the sinkless probe must not be launched")

    try:
        Platform.override(h100_platform)
        for has_sinks in (True, False):
            KernelRegistry.reset()
            with monkeypatch.context() as patch:
                if not has_sinks:
                    patch.setattr(
                        flash_attn_interface,
                        "flash_attn_with_kvcache",
                        sinkless_with_kvcache,
                    )
                importlib.reload(_attention_flash_attn)
                assert _attention_flash_attn._FA3_HAS_SINKS is has_sinks
                registry = KernelRegistry.get()
                for name in (*sink_modes, decode):
                    spec = registry.get_by_name(name)
                    assert spec is not None, name
                    assert spec.traits["sinks"] == (
                        frozenset({False, True}) if has_sinks else frozenset({False})
                    ), name
                # A sink that reaches the leaf anyway is named, not dropped.
                kwargs = _attention_flash_attn._fa3_sink_kwargs
                assert kwargs(None) == ({"sinks": None} if has_sinks else {})
                if has_sinks:
                    sinks = torch.empty((4,), dtype=torch.float32, device="meta")
                    assert kwargs(sinks) == {"sinks": sinks}
                else:
                    with pytest.raises(ValueError, match="takes no attention sinks"):
                        kwargs(torch.empty((4,), dtype=torch.float32, device="meta"))
    finally:
        Platform.override(real_platform)
        KernelRegistry._instance = real_registry
        importlib.reload(_attention_flash_attn)


def test_dense_format_signature_and_fast_selection_override(
    h100_platform: PlatformInfo,
) -> None:
    """Verifies cached dense signatures, fast selection overrides, and plans."""
    from tokenspeed_kernel.ops.gemm import (
        fp8_projection,
        plan_fp8_projection,
        prepare_fp8_projection,
    )
    from tokenspeed_kernel.ops.quantization import (
        plan_rmsnorm_quantize_fp8_group32,
        rmsnorm_quantize_fp8_group32,
        silu_and_mul_quantize_fp8_group128,
    )
    from tokenspeed_kernel.registry import KernelSpec
    from tokenspeed_kernel.selection import kernel_override
    from tokenspeed_kernel.signature import dense_format_signature

    sig = dense_format_signature(("a", "b"), (torch.bfloat16, torch.float8_e4m3fn))
    assert sig == format_signature(
        a=dense_tensor_format(torch.bfloat16),
        b=dense_tensor_format(torch.float8_e4m3fn),
    )

    real_platform = Platform.get()
    real_registry = KernelRegistry.get()
    try:
        Platform.override(h100_platform)
        KernelRegistry.reset()
        registry = KernelRegistry.get()
        leaf_hi = lambda *_a, **_kw: "hi"  # noqa: E731
        leaf_lo = lambda *_a, **_kw: "lo"  # noqa: E731
        spec_hi = KernelSpec(
            name="hi",
            family="unit_fast",
            mode="fast_mode",
            solution="hi",
            priority=Priority.PERFORMANT,
            format_signatures=frozenset({sig}),
            traits={"mode": frozenset({"a", "b"})},
        )
        spec_lo = KernelSpec(
            name="lo",
            family="unit_fast",
            mode="fast_mode",
            solution="lo",
            priority=Priority.PORTABLE,
            format_signatures=frozenset({sig}),
            traits={"mode": frozenset({"a", "b"})},
        )
        registry.register(spec_hi, leaf_hi)
        registry.register(spec_lo, leaf_lo)
        registry.clear_cache()

        assert (
            select_kernel("unit_fast", "fast_mode", sig, traits={"mode": "a"}).name
            == "hi"
        )
        # Hot cache hit still returns the priority choice.
        assert (
            select_kernel("unit_fast", "fast_mode", sig, traits={"mode": "a"}).name
            == "hi"
        )
        with kernel_override("unit_fast", "fast_mode", "lo"):
            assert (
                select_kernel("unit_fast", "fast_mode", sig, traits={"mode": "a"}).name
                == "lo"
            )
        assert (
            select_kernel("unit_fast", "fast_mode", sig, traits={"mode": "a"}).name
            == "hi"
        )
        # Multi-trait fallback matches non-1-trait fast key too.
        spec_multi = KernelSpec(
            name="m_hi",
            family="unit_fast_multi",
            mode="fast_mode",
            solution="m_hi",
            priority=Priority.PERFORMANT,
            format_signatures=frozenset({sig}),
            traits={"mode": frozenset({"a"}), "flag": frozenset({False, True})},
        )
        registry.register(spec_multi, leaf_hi)
        registry.clear_cache()
        assert (
            select_kernel(
                "unit_fast_multi",
                "fast_mode",
                sig,
                traits={"mode": "a", "flag": True},
            ).name
            == "m_hi"
        )
        assert (
            select_kernel(
                "unit_fast_multi",
                "fast_mode",
                sig,
                traits={"mode": "a", "flag": True},
            ).name
            == "m_hi"
        )
        # Quantization dispatcher uses the cached dense signature for group-128.
        sig_x = dense_format_signature(("x",), (torch.bfloat16,))

        def _stub_g128(
            x: torch.Tensor, limit: float | None
        ) -> tuple[torch.Tensor, float | None]:
            return x, limit

        registry.register(
            KernelSpec(
                name="stub_silu_g128",
                family="quantization",
                mode="silu_and_mul_fp8_group128",
                solution="stub",
                priority=Priority.PERFORMANT,
                format_signatures=frozenset({sig_x}),
            ),
            _stub_g128,
        )
        registry.clear_cache()
        dummy_x = torch.empty((2, 256), dtype=torch.bfloat16)
        got_x, got_limit = silu_and_mul_quantize_fp8_group128(dummy_x, 10.0)
        assert got_x is dummy_x and got_limit == 10.0
    finally:
        Platform.override(real_platform)
        KernelRegistry._instance = real_registry

    if not torch.cuda.is_available():
        return
    try:
        x = torch.randn(16, 128, device="cuda", dtype=torch.bfloat16)
        norm_w = torch.ones(128, device="cuda", dtype=torch.bfloat16)
        q_plan = plan_rmsnorm_quantize_fp8_group32(x.dtype, solution=None)
        expected_norm, expected_q, expected_s = rmsnorm_quantize_fp8_group32(
            x,
            norm_w,
            1e-6,
            scale_layout="packed",
            return_normalized=True,
            override=None,
            solution=None,
        )
        got_norm, got_q, got_s = rmsnorm_quantize_fp8_group32(
            x,
            norm_w,
            1e-6,
            scale_layout="packed",
            return_normalized=True,
            override=None,
            solution=None,
            plan=q_plan,
        )
        torch.testing.assert_close(got_norm, expected_norm, rtol=0, atol=0)
        assert torch.equal(got_q.view(torch.uint8), expected_q.view(torch.uint8))
        assert torch.equal(got_s, expected_s)

        w_q = torch.ones(64, 128, device="cuda", dtype=torch.float8_e4m3fn)
        w_s = torch.full((64, 4), 127, device="cuda", dtype=torch.uint8)
        prepared_w_s = prepare_fp8_projection(w_q, w_s)
        if prepared_w_s is None:
            pytest.skip("Current GPU lacks fp8_projection kernel")
        proj_plan = plan_fp8_projection(
            mode="fp8_projection",
            output_dim=w_q.shape[0],
            input_dim=w_q.shape[1],
            device=x.device,
        )
        expected_out = fp8_projection(expected_q, expected_s, w_q, prepared_w_s, None)
        got_out = fp8_projection(
            expected_q, expected_s, w_q, prepared_w_s, None, plan=proj_plan
        )
        torch.testing.assert_close(got_out, expected_out, rtol=0, atol=0)
    except kernel_NoKernelFoundError:
        pytest.skip("Current GPU lacks MXFP8 projection/rmsnorm kernel")
