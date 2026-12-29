# TRT-LLM W13 operand pairing adapted from SGLang's nvfp4_cute_prefill_trtllm.py
# (c2f1df56ee2b7c775d2d6bbe463eab9f7a7f24cd), Apache-2.0. Its vectorized
# SwiGLU follows FlashInfer's Rubin kernel, Copyright (c) 2025 NVIDIA
# CORPORATION & AFFILIATES, BSD-3-Clause. See THIRDPARTYNOTICES.
#
# TokenSpeed modifications:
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

"""FlashInfer's SM107 routed NVFP4 FC1 with TRT-LLM's shuffled expert weights."""

from dataclasses import dataclass
from functools import cache
from typing import ClassVar, NamedTuple

import torch
from tokenspeed_kernel.thirdparty.flashinfer.trtllm_block_scaled_bmm import (
    allocate_native_fc2_operand,
    native_routing_row_capacity,
)

TILE = 128
MMA_TILER = (128, 256, 256)
MMA_INST = (128, 256, 128)
CLUSTER = (1, 1)
SF_VEC = 16
_COMPILED = {}


@dataclass(frozen=True)
class Fc1Routing:
    """One forward's expert tiles, FC1 gather indices and deferred combine."""

    tile_n: ClassVar[int] = TILE
    total_num_padded_tokens: torch.Tensor
    cta_idx_xy_to_batch_idx: torch.Tensor
    cta_idx_xy_to_mn_limit: torch.Tensor
    num_non_exiting_ctas: torch.Tensor
    expanded_idx_to_permuted_idx: torch.Tensor
    # The gather reads activation row source_indices[row] // source_divisor.
    source_indices: torch.Tensor
    source_divisor: int
    route_weights: torch.Tensor


def route_from_logits(
    w: torch.nn.Module,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    enable_pdl: bool,
) -> Fc1Routing:
    """Run the native router once and consume its permutation in both GEMMs."""
    spec = w._spec
    if router_logits.shape != (hidden_states.shape[0], spec.num_experts):
        raise ValueError(
            "Router logits must contain one row per token and one column per expert"
        )
    # Canonical allocation sizes its scratch using all columns of the logits,
    # including experts owned by other EP ranks.
    native_routing_row_capacity(
        router_logits.shape[0], spec.top_k, spec.num_experts, Fc1Routing.tile_n
    )
    from flashinfer.fused_moe.core import (
        allocate_trtllm_moe_canonical_routing,
        canonicalize_trtllm_moe_routing_,
    )

    logits = router_logits.to(w._routing_logits_dtype)
    canonical = allocate_trtllm_moe_canonical_routing(
        logits, top_k=spec.top_k, tile_n=Fc1Routing.tile_n
    )
    canonicalize_trtllm_moe_routing_(
        canonical,
        logits,
        w._correction_bias,
        hidden_states,
        top_k=spec.top_k,
        n_group=w._n_group,
        topk_group=w._topk_group,
        local_expert_offset=spec.ep_rank * spec.num_local_experts,
        local_num_experts=spec.num_local_experts,
        routed_scaling_factor=w._routed_scaling_factor,
        routing_method_type=w._routing_method_type,
        use_routing_scales_on_input=False,
        use_deep_seek_fp8=False,
        norm_topk_prob=w._normalize_topk_weights,
        enable_pdl=enable_pdl,
    )
    # FlashInfer's canonical scratch follows CanonicalRoutingBuffers::to_ffi.
    # The native permuted-to-token map includes one guard element for its cubins.
    (
        _expert_counts,
        padded_rows,
        expanded_to_permuted,
        permuted_to_token,
        _histogram,
        tile_experts,
        tile_row_limits,
        live_tiles,
    ) = canonical.scratch
    return Fc1Routing(
        total_num_padded_tokens=padded_rows,
        cta_idx_xy_to_batch_idx=tile_experts,
        cta_idx_xy_to_mn_limit=tile_row_limits,
        num_non_exiting_ctas=live_tiles,
        expanded_idx_to_permuted_idx=expanded_to_permuted,
        source_indices=permuted_to_token[:-1],
        source_divisor=1,
        route_weights=canonical.expert_weights,
    )


@cache
def trtllm_nvfp4_fc1_kernel_type():
    """FlashInfer's SM107 gather-GEMM with TRT-LLM W13 operand pairing."""
    import cutlass
    from cutlass import cute
    from flashinfer.fused_moe.cute_dsl.rubin.blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion import (
        Sm107BlockScaledContiguousGatherGroupedGemmSwigluFusionKernel as Base,
    )
    from flashinfer.fused_moe.cute_dsl.rubin.blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion import (
        silu_f32,
    )

    def up_gate(acc_lo, acc_hi, j):
        # Each pair of 64-column accumulator subtiles holds two output subtiles.
        acc = acc_lo if j < 32 else acc_hi
        c = 32 * ((j % 32) // 16) + 16 * (j % 2) + (j % 16) // 2
        return acc[c], acc[c + 8]

    class TrtllmNvfp4Fc1Kernel(Base):
        @cute.jit
        def _apply_swiglu_epilogue(self, acc_lo, acc_hi, alpha_val, tCompute):
            assert self.epi_tile_n == 64 and cute.size(acc_lo.shape) == 64
            assert not self.has_swiglu_limit
            if cutlass.const_expr(self.vectorized_f32):
                LOG2_E = cutlass.Float32(1.4426950408889634)
                for i in cutlass.range_constexpr(0, 64, 2):
                    u0, g0 = up_gate(acc_lo, acc_hi, i)
                    u1, g1 = up_gate(acc_lo, acc_hi, i + 1)
                    up_alpha = cute.arch.mul_packed_f32x2(
                        (u0, u1),
                        (cutlass.Float32(alpha_val), cutlass.Float32(alpha_val)),
                    )
                    gate_alpha = cute.arch.mul_packed_f32x2(
                        (g0, g1),
                        (cutlass.Float32(alpha_val), cutlass.Float32(alpha_val)),
                    )
                    t_log2e = cute.arch.mul_packed_f32x2(
                        (gate_alpha[0], gate_alpha[1]), (-LOG2_E, -LOG2_E)
                    )
                    tCompute[i], tCompute[i + 1] = cute.arch.add_packed_f32x2(
                        (
                            cute.math.exp2(t_log2e[0], fastmath=True),
                            cute.math.exp2(t_log2e[1], fastmath=True),
                        ),
                        (1.0, 1.0),
                    )
                    tCompute[i] = cute.arch.rcp_approx(tCompute[i])
                    tCompute[i + 1] = cute.arch.rcp_approx(tCompute[i + 1])
                    tCompute[i], tCompute[i + 1] = cute.arch.mul_packed_f32x2(
                        (tCompute[i], tCompute[i + 1]),
                        (gate_alpha[0], gate_alpha[1]),
                    )
                    tCompute[i], tCompute[i + 1] = cute.arch.mul_packed_f32x2(
                        (tCompute[i], tCompute[i + 1]),
                        (up_alpha[0], up_alpha[1]),
                    )
            else:
                for i in cutlass.range_constexpr(64):
                    u, g = up_gate(acc_lo, acc_hi, i)
                    tCompute[i] = (u * cutlass.Float32(alpha_val)) * silu_f32(
                        g * cutlass.Float32(alpha_val), fastmath=True
                    )

    return TrtllmNvfp4Fc1Kernel


class TrtllmFc1Weights(NamedTuple):
    codes: torch.Tensor
    scales: torch.Tensor
    alpha: torch.Tensor
    norm_const: torch.Tensor


@cache
def _max_active_clusters(device: torch.device) -> int:
    import cutlass

    with torch.cuda.device(device):
        hardware = cutlass.utils.HardwareInfo(device_id=device.index)
        return hardware.get_max_active_clusters(CLUSTER[0] * CLUSTER[1])


def allocate_fc1_output(
    permuted_rows: int, intermediate_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate packed FC1 output and its R128c4 scale storage for native FC2."""
    # The two 64-column scale stores in an MMA tile are both unconditional.
    if (
        min(permuted_rows, intermediate_size) <= 0
        or permuted_rows % TILE
        or intermediate_size % (MMA_TILER[1] // 2)
    ):
        raise ValueError(
            "FC1 rows and intermediate width must be positive multiples of 128"
        )
    # The persistent scheduler holds its total and linear tile index in int32.
    # Even its last step adds the resident grid size before checking for exit.
    tiles = (permuted_rows // TILE) * (intermediate_size // (MMA_TILER[1] // 2))
    if tiles >= 2**31 or (
        tiles > 2**30 and tiles - 1 + _max_active_clusters(device) >= 2**31
    ):
        raise ValueError("CuTe FC1 exceeds the int32 persistent tile index limit")
    codes = allocate_native_fc2_operand(
        permuted_rows, intermediate_size // 2, torch.uint8, device
    )
    # R128c4 stores one byte per 16 decoded values for each 128-row block.
    physical_blocks = (codes.shape[0] + TILE - 1) // TILE
    scales = torch.empty(
        (physical_blocks * TILE, intermediate_size // SF_VEC),
        dtype=torch.uint8,
        device=device,
    )
    return codes[:permuted_rows], scales[:permuted_rows].view(
        32, 4, permuted_rows // TILE, 4, intermediate_size // (SF_VEC * 4)
    )


def launch_trtllm_fc1(
    *,
    activation: tuple[torch.Tensor, torch.Tensor],
    weights: TrtllmFc1Weights,
    routing: Fc1Routing,
    output: tuple[torch.Tensor, torch.Tensor],
    enable_pdl: bool,
) -> None:
    """Run SM107 FC1 + SwiGLU + NVFP4 quantization into caller-owned storage.

    Args:
        activation: Packed E2M1 activations and linear E4M3 scales.
        weights: TRT-LLM-shuffled FC1 weights/scales, per-expert dequantization
            alpha, and one global FC2-input quantization scale.
        routing: Populated 128-row tiles and their source row map. Its divisor
            is one for token indices and model top-k for expanded route indices.
        output: The pair returned by :func:`allocate_fc1_output`.
        enable_pdl: Use programmatic dependent launch.
    """
    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass import cute
    from flashinfer.cute_dsl.utils import (
        get_cutlass_dtype,
        make_ptr,
    )
    from flashinfer.tllm_enums import ActivationType

    source_indices = routing.source_indices
    source_index_divisor = routing.source_divisor
    a, a_scale = activation
    out, out_scale = output
    orig_m = a.shape[0]
    permuted_m = source_indices.numel()
    num_experts, n, k_half = weights.codes.shape
    k = k_half * 2
    inter = n // 2
    if (
        not a.is_cuda
        or a.dtype != torch.uint8
        or weights.codes.dtype != torch.uint8
        or a_scale.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or weights.scales.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or out.dtype != torch.uint8
        or out_scale.dtype != torch.uint8
        or permuted_m % TILE
        or n % MMA_TILER[1]
        or k % MMA_TILER[2]
        or source_index_divisor < 1
        or a.shape != (orig_m, k_half)
        or a_scale.shape != (orig_m, k // SF_VEC)
        or weights.scales.shape != (num_experts, n, k // SF_VEC)
        or weights.alpha.shape != (num_experts,)
        or weights.norm_const.shape != (1,)
        or out.shape != (permuted_m, inter // 2)
        or out_scale.numel() != permuted_m * inter // SF_VEC
        or min(orig_m, permuted_m, n, k, num_experts) <= 0
        or source_indices.ndim != 1
        or source_indices.dtype != torch.int32
        or weights.alpha.dtype != torch.float32
        or weights.norm_const.dtype != torch.float32
    ):
        raise ValueError(
            "FC1 activation, weight, routing, or output geometry is incompatible"
        )
    tiles = permuted_m // TILE
    if (
        routing.num_non_exiting_ctas.numel() != 1
        or routing.cta_idx_xy_to_batch_idx.numel() < tiles
        or routing.cta_idx_xy_to_mn_limit.numel() < tiles
    ):
        raise ValueError("FC1 routing metadata is too short for the source map")
    tensors = (
        a,
        a_scale,
        weights.codes,
        weights.scales,
        weights.alpha,
        weights.norm_const,
        out,
        out_scale,
        source_indices,
        routing.cta_idx_xy_to_batch_idx,
        routing.cta_idx_xy_to_mn_limit,
        routing.num_non_exiting_ctas,
    )
    if not all(t.is_contiguous() and t.device == a.device for t in tensors):
        raise ValueError(
            "FC1 inputs and retained outputs must be contiguous on one device"
        )
    # make_ptr's assumed alignment is a promise to the compiler. A contiguous
    # packed activation can still be a view with a misaligned storage offset.
    if any(t.data_ptr() % 32 for t in (a, weights.codes, out)) or any(
        t.data_ptr() % 16 for t in (a_scale, weights.scales, out_scale)
    ):
        raise ValueError("CuTe FC1 requires 32-byte codes and 16-byte scale alignment")
    fp4 = get_cutlass_dtype("float4_e2m1fn")
    sf = get_cutlass_dtype("float8_e4m3fn")
    gmem = cute.AddressSpace.gmem
    ptrs = (
        make_ptr(fp4, a.data_ptr(), gmem, assumed_align=32),
        make_ptr(fp4, weights.codes.data_ptr(), gmem, assumed_align=32),
        make_ptr(sf, a_scale.data_ptr(), gmem, assumed_align=16),
        make_ptr(sf, weights.scales.data_ptr(), gmem, assumed_align=16),
        make_ptr(fp4, out.data_ptr(), gmem, assumed_align=32),
        make_ptr(sf, out_scale.data_ptr(), gmem, assumed_align=16),
        make_ptr(cutlass.Float32, weights.alpha.data_ptr(), gmem),
        make_ptr(cutlass.Int32, routing.cta_idx_xy_to_batch_idx.data_ptr(), gmem),
        make_ptr(cutlass.Int32, routing.cta_idx_xy_to_mn_limit.data_ptr(), gmem),
        make_ptr(cutlass.Int32, source_indices.data_ptr(), gmem),
        make_ptr(cutlass.Int32, routing.num_non_exiting_ctas.data_ptr(), gmem),
        make_ptr(cutlass.Float32, weights.norm_const.data_ptr(), gmem),
    )
    sizes = (orig_m, permuted_m, n, k, num_experts)
    stream = cuda.CUstream(torch.cuda.current_stream(a.device).cuda_stream)
    key = (a.device, source_index_divisor, enable_pdl)
    compiled = _COMPILED.get(key)
    if compiled is None:
        kernel_type = trtllm_nvfp4_fc1_kernel_type()
        kernel = kernel_type(
            sf_vec_size=SF_VEC,
            mma_inst_shape=MMA_INST,
            mma_tiler=MMA_TILER,
            cluster_shape_mn=CLUSTER,
            vectorized_f32=True,
            topk=source_index_divisor,
            raster_along_m=False,
            enable_pdl=enable_pdl,
            activation_type=ActivationType.Swiglu.value,
        )
        with torch.cuda.device(a.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("warm CuTe FC1 before CUDA graph capture")
            compiled = cute.compile(
                kernel.wrapper,
                *ptrs,
                *sizes,
                tile_size=TILE,
                scaling_vector_size=SF_VEC,
                max_active_clusters=_max_active_clusters(a.device),
                stream=stream,
            )
        _COMPILED[key] = compiled
    with torch.cuda.device(a.device):
        compiled(*ptrs, *sizes, stream=stream)
