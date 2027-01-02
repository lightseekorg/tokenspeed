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

"""V4.1 multimodal model with FlatKV attention and single-pass hyperconnections.

``load_weights`` consumes the generic CPU checkpoint iterator, rejects unknown,
duplicate and missing local text tensors, and reports explicit vision/draft skips.
Dense FP8 codes stay unchanged: 32x32 E8M0 scale rows expand losslessly to 1x32.
On Hopper the dense projections load as BF16 weights instead -- codes widened on
copy, scales folded in after loading, both exact -- and run the BF16 GEMM.
Grouped wo_a keeps its FP8 codes where a grouped FP8 kernel serves them, and is
dequantized to BF16 otherwise, after selecting this TP rank's rows.
Engram tables load local FP8/E8M0 rows in bounded chunks without table conversion.
The unquantized LM head follows the model loading dtype, including its logits.
Packed routed experts use the V4 MoE loader, with zero-padded intermediate lanes
only when required by MegaMoE; shared experts are not padded.
The generic model loader owns dense and MoELayer postprocessing, including
MegaMoE weight preparation.

Call initialize_engram(tokenizer) once after construction, then pass caller-owned
``engram_hash_ids`` [T,layers,hash columns] and bool ``engram_token_mask`` [T] as forward
kwargs. These are borrowed forward inputs, never request state or ForwardContext
fields. The runner owns refresh, overlap and the accepted-history commit, and can
use stable input views.
The model retains no mutable per-forward tensors; hash storage belongs to the runner.

Every scheduled token runs through the encoder layers; the CED decoder (from
the candidate source on) runs on the rows the backend's ``decoder_view()``
keeps -- each prompt's last window (one row for a chunk that leaves its prompt
open) plus every decode row -- after the candidate source has written the
decoder's global KV for all rows. DSpark captures the kept rows and the model
reports them as ``ctx.captured_rows``. PP and CP are not implemented.
Two layouts: full TP (attention TP and the MoE TPxEP group span every GPU) or
per-GPU attention DP (attention/dense TP1, MoE split by experts or over an MoE
TPxEP group of every GPU). Fused EP keeps rows local and exchanges actual
counts after CED narrowing; the other MoE backends need eager prefill under DP.

The staged FP8 encoder writes the candidate source KV on all input rows.
Narrowing selects the decoder rows before that source computes its queries.
Other paths run the source during narrowing. The prefill graph captures the
encoder and decoder separately. ``finish_forward`` gathers sampled rows and
reports DSpark taps.
Each attention break reads its row plan from the live context.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
from collections import Counter
from collections.abc import Iterable
from copy import copy
from dataclasses import dataclass, replace
from functools import partial
from weakref import WeakKeyDictionary, WeakValueDictionary

import torch
import torch.nn.functional as F
from tokenspeed_kernel.ops.attention.dsv41 import (
    DeferredCandidateExtraction,
    IndexKeyInput,
    IndexQueryInput,
    PreparedIndexQuery,
    allocate_fp8_output,
    defer_candidate_extraction,
    has_canonical_fused_prefill,
    index_query_rope_weights,
    prepare_fused_decode_weights,
    rope_inplace,
    rope_pad_query,
    rope_quantize_fp8_grouped,
    rope_weights_inplace,
)
from tokenspeed_kernel.ops.communication import DeferredExpertRows
from tokenspeed_kernel.ops.gemm import (
    dsv4_linear_fp32,
    fp8_projection,
    grouped_bf16_projection,
    grouped_bf16_projection_quantize_fp8,
    grouped_fp8_output_projection_eligible,
    grouped_fp8_projection,
    grouped_fp8_projection_quantize_fp8,
    grouped_mxfp8_projection_quantize_fp8,
    has_grouped_fp8_projection,
    has_grouped_mxfp8_projection,
    mm,
    plan_fp8_projection,
    plan_grouped_fp8_output_projection,
    prepare_fp8_projection,
    prepare_grouped_fp8_projection,
    prepare_grouped_mxfp8_projection,
    prepare_mxfp8_weight_scales,
    quantize_grouped_fp8_projection_input,
    warmup_fp8_projection,
    warmup_fp8_projections,
    warmup_grouped_fp8_output_projection,
    warmup_grouped_mxfp8_projection,
)
from tokenspeed_kernel.ops.moe import (
    MEGA_GATE_MIN_TOKENS,
    ExpertDispatch,
    MegaMoEStagingBuffers,
    mega_gate_warmup_token_counts,
    moe_topk,
)
from tokenspeed_kernel.ops.moe import record_expert_load as kernel_record_expert_load
from tokenspeed_kernel.ops.quantization import (
    MXFP8Rows,
    plan_rmsnorm_quantize_fp8_group32,
    quantize_fp8,
    rmsnorm_quantize_fp8_group32,
    silu_and_mul_quantize_fp8_group32,
)
from tokenspeed_kernel.ops.residual import (
    mhc_apply_pre_quantize_fp8,
    mhc_shifted_supports_elided_y_bf16,
    mhc_stream_mean,
    prepare_mhc_decode_weight,
    prepare_mhc_shifted_weight,
    try_mhc_decode_boundary,
    try_mhc_decode_boundary_quantize_fp8,
    try_mhc_shifted_post_pre_norm,
    try_mhc_shifted_post_pre_norm_quantize_fp8,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import KernelPlan, NoKernelFoundError
from tokenspeed_kernel.workspace import persistent_workspace_region
from torch import nn

from tokenspeed.runtime.configs.deepseek_v41_config import DeepseekV41Config
from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.distributed import Mapping
from tokenspeed.runtime.distributed.comm_backend import Group
from tokenspeed.runtime.distributed.comm_manager import CommManager, gather_sampled_rows
from tokenspeed.runtime.distributed.comm_ops import (
    acquire_all_reduce_outputs,
    all_reduce,
    all_reduce_mhc_norm,
    all_reduce_mhc_post,
    can_acquire_all_reduce_outputs,
    defers_all_reduce_to_mhc_post,
    supports_all_reduce_mhc_norm,
    supports_all_reduce_mhc_post,
    token_all_gather_rows,
)
from tokenspeed.runtime.distributed.pp_stage import PPStageState
from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.execution.breakable_cuda_graph import (
    break_point,
    current_forward_ctx,
    is_breakable_capture_active,
    scrub_padding_tail,
    slice_to_real_tokens,
    weak_ref_tensor,
)
from tokenspeed.runtime.execution.context import (
    CapturedRows,
    ForwardContext,
    report_collective_sizing,
)
from tokenspeed.runtime.layers.activation import SiluAndMul
from tokenspeed.runtime.layers.attention.backends import base as attention_base
from tokenspeed.runtime.layers.attention.backends.specific.deepseek_v41 import (
    DeepseekV41AttentionBackend,
    V41CompressorPlan,
    V41DecoderView,
    V41RowPlan,
)
from tokenspeed.runtime.layers.dense.fp8 import (
    Fp8LinearMethod,
    fp8_activation_scale_layouts,
)
from tokenspeed.runtime.layers.dense.unquant import UnquantizedLinearMethod
from tokenspeed.runtime.layers.layernorm import RMSNorm
from tokenspeed.runtime.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
from tokenspeed.runtime.layers.mlp import GatedMLP, gated_activation
from tokenspeed.runtime.layers.moe.expert import MoELayer
from tokenspeed.runtime.layers.moe.loader import build_moe_checkpoint_loader
from tokenspeed.runtime.layers.moe.schema import ExpertCheckpointSchema
from tokenspeed.runtime.layers.moe.topk import StandardTopKOutput
from tokenspeed.runtime.layers.moe.utils import get_moe_backend, moe_live_requests
from tokenspeed.runtime.layers.paged_attention import QueryShardGather
from tokenspeed.runtime.layers.parameter import ModelWeightParameter
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config, Mxfp8Config
from tokenspeed.runtime.layers.rotary_embedding import (
    yarn_find_correction_range,
    yarn_linear_ramp_mask,
)
from tokenspeed.runtime.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
from tokenspeed.runtime.model_loader.weight_utils import (
    SAFE_WEIGHTS_INDEX_NAME,
    CheckpointRowShard,
    bind_checkpoint_dir,
    default_weight_loader,
)
from tokenspeed.runtime.models.base import BaseCausalLM, RoutedExpertShape
from tokenspeed.runtime.models.deepseek_v41_engram import (
    DeepseekV41Engram,
    EngramGroup,
    EngramHashState,
    EngramHostAlloc,
    EngramPrefetch,
    EngramStorage,
    PeerEngramGroup,
    is_engram_embed_checkpoint_name,
    resolve_engram_host_alloc,
)
from tokenspeed.runtime.models.deepseek_v41_moe import (
    DeepseekV4MoE,
    V41GateRows,
)
from tokenspeed.runtime.models.deepseek_v41_monokernel import DeepseekV41Monokernel
from tokenspeed.runtime.models.deepseek_v41_vision import DeepseekV41Vision
from tokenspeed.runtime.moe.expert_location import (
    ModelConfigForExpertLocation,
    get_global_expert_location_metadata,
)
from tokenspeed.runtime.multimodal.embedder import (
    EncoderSpec,
    VisionEmbedder,
)
from tokenspeed.runtime.multimodal.inputs import (
    Modality,
    MultimodalForwardContext,
)
from tokenspeed.runtime.utils import add_prefix
from tokenspeed.runtime.utils.cuda_stream import StreamFork, graph_branches_overlap
from tokenspeed.runtime.utils.env import envs, global_server_args_dict
from tokenspeed.runtime.utils.server_args import spec_rope_positions

logger = logging.getLogger(__name__)
_ROPE_TABLES = WeakValueDictionary()


def v41_fp8_rows(
    weight: torch.Tensor, out: tuple[torch.Tensor, torch.Tensor] | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """An E4M3 copy of a 16-bit ``[N, K]`` weight and one FP32 scale a row (its
    absolute maximum over 448), for the weight-only FP8 GEMV
    (``mv_fp8_weight``); built in row chunks to bound the FP32 temporary,
    into ``out`` (the codes and scales) when given."""
    rows = weight.shape[0]
    if out is None:
        out = (
            torch.empty(
                rows, weight.shape[1], dtype=torch.float8_e4m3fn, device=weight.device
            ),
            torch.empty(rows, dtype=torch.float32, device=weight.device),
        )
    codes, scale = out
    for start in range(0, rows, 4096):
        part = weight[start : start + 4096].float()
        amax = part.abs().amax(dim=1).clamp(min=1e-12)
        scale[start : start + 4096] = amax / 448.0
        codes[start : start + 4096] = (part * (448.0 / amax)[:, None]).to(
            torch.float8_e4m3fn
        )
    return codes, scale


def v41_quantize_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP8 codes and uint8 E8M0 scales using reference 1x32 quantization.

    The reference rounds the FP32 product ``max(amax, 1e-4) * (1/448)`` by
    inspecting its exponent/mantissa. Generic MXFP8 quantizers differ at zero,
    tiny activations, and power-of-two boundaries, so only kernels that
    reproduce it bit for bit register the ``token_group_32``/``ue8m0`` traits.
    """
    if x.shape[-1] % 32:
        raise ValueError(
            "V4.1 FP8 activations require a last dimension divisible by 32"
        )
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
        return quantize_fp8(
            x.reshape(-1, x.shape[-1]),
            granularity="token_group",
            group_size=32,
            scale_encoding="ue8m0",
            enable_pdl=False,
            override=None,
            solution=None,
        )
    grouped = x.float().unflatten(-1, (-1, 32))
    unrounded = grouped.abs().amax(-1).clamp_min(1e-4) * (1.0 / 448.0)
    bits = unrounded.contiguous().view(torch.int32)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    scales = (exponent << 23).view(torch.float32)
    codes = (
        (grouped / scales.unsqueeze(-1))
        .clamp(-448, 448)
        .flatten(-2)
        .to(torch.float8_e4m3fn)
    )
    return codes, exponent.to(torch.uint8)


def v41_mxfp8_config(quant_config: QuantizationConfig | None) -> Mxfp8Config | None:
    """Select V4.1 dense loading/execution with lossless 1x32 runtime scales."""
    if quant_config is None:
        return None
    if (
        not isinstance(quant_config, Fp8Config)
        or not quant_config.is_checkpoint_fp8_serialized
        or quant_config.weight_block_size != [32, 32]
        or quant_config.scale_fmt != "ue8m0"
    ):
        raise ValueError(
            "V4.1 dense weights require checkpoint FP8 with 32x32 E8M0 scales"
        )
    return _V41Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        ignored_layers=quant_config.ignored_layers,
        weight_block_size=[1, 32],
        scale_fmt="ue8m0",
    )


class _V41Fp8Config(Mxfp8Config):
    """Select the reference dense method before Linear creates its parameters."""

    def get_quant_method(
        self, layer: nn.Module, prefix: str
    ) -> _ReferenceFp8LinearMethod:
        return _ReferenceFp8LinearMethod(self)


class _ReferenceFp8LinearMethod(Fp8LinearMethod):
    def __init__(self, quant_config: Mxfp8Config):
        super().__init__(quant_config)
        # Hopper has no tensor-core kernel for 32-wide FP8 blocks; its FP8 GEMMs
        # rescale on CUDA cores every 32 K and trail the plain BF16 GEMM at
        # every shape. So load the codes straight into a BF16 weight and fold
        # the power-of-two scales in once -- both exact in BF16 -- and run the
        # BF16 GEMM. Costs the FP8 weight size again.
        self.load_as_bf16 = current_platform().is_hopper
        # Planned with projection_weight_scales: the kernel those scales serve.
        self.fp8_projection_plan: KernelPlan | None = None

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )
        if self.load_as_bf16:
            # Same shape and sharding loader as the FP8 parameter; the loader's
            # copy widens each E4M3 code to BF16 exactly.
            codes = layer.weight
            layer.weight = ModelWeightParameter(
                data=torch.empty_like(codes.data, dtype=torch.bfloat16),
                input_dim=codes.input_dim,
                output_dim=codes.output_dim,
                weight_loader=codes.weight_loader,
            )
            layer.weight.loads_fp8_codes = True
        scale = layer.weight_scale_inv
        original_loader = scale.weight_loader

        def load_scale(
            param: nn.Parameter, loaded_weight: torch.Tensor, *shard_ids
        ) -> None:
            if (
                loaded_weight.dtype not in (torch.uint8, torch.float8_e8m0fnu)
                or loaded_weight.ndim != 2
            ):
                raise TypeError(
                    "V4.1 projection scales must be a 2D E8M0 checkpoint tensor"
                )
            if isinstance(layer, ReplicatedLinear):
                if loaded_weight.shape != ((param.shape[0] + 31) // 32, param.shape[1]):
                    raise ValueError(
                        "V4.1 projection scales must use checkpoint 32x32 blocks"
                    )
            expanded = loaded_weight.view(torch.uint8).repeat_interleave(32, dim=0)
            if isinstance(layer, ReplicatedLinear):
                # Engram can have a partial final output block.
                expanded = expanded[: param.shape[0]]
            original_loader(param, expanded, *shard_ids)

        scale._weight_loader = load_scale

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if not self.load_as_bf16:
            super().process_weights_after_loading(layer)
            self.prepare_weight_scales(layer)
            return
        scale = layer.weight_scale_inv.data.view(torch.float8_e8m0fnu).to(
            torch.bfloat16
        )
        layer.weight.data.unflatten(-1, (-1, 32)).mul_(scale.unsqueeze(-1))
        layer.register_parameter("weight_scale_inv", None)
        layer.quant_method = UnquantizedLinearMethod()
        # Plans the batch-invariant GEMM under a bitwise envelope.
        layer.quant_method.process_weights_after_loading(layer)

    @torch.no_grad()
    def prepare_weight_scales(self, layer: nn.Module) -> None:
        """Prepare both GEMMs' weight scales; the activation's layout picks one.

        DeepGEMM's E4M3 projection reads the MN-major packed activation scales
        the group-32 quantizers write directly, where the prepacked FlashInfer
        GEMM needs them in its own F8_128x4 layout. Neither can repack the
        other's, and a quantized activation is shared by several projections,
        so the producer chooses the layout and every consumer must already hold
        the matching weight scales. Both are kept for that reason; the second
        buffer costs ``N * K / 32`` bytes. Refreshes in place like the base
        method, so captured graphs keep reading one address.
        """
        super().prepare_weight_scales(layer)
        if (
            not self.block_quant
            or list(self.quant_config.weight_block_size) != [1, 32]
            or layer.weight.dtype != torch.float8_e4m3fn
            or layer.weight_scale_inv.dtype != torch.uint8
        ):
            return
        prepared = prepare_fp8_projection(layer.weight, layer.weight_scale_inv)
        cached = self.projection_weight_scales
        if cached is not None and (
            prepared is None
            or prepared.shape != cached.shape
            or prepared.dtype != cached.dtype
        ):
            raise ValueError("DeepGEMM projection weight scales changed layout")
        if prepared is not None:
            # The GEMM consumes MN-major exponent pairs on Ascend. Prepare
            # immutable weight scales once and refresh the same storage on reload.
            self.projection_weight_scales = _refresh_output_projection_scales(
                prepared, cached
            )
        if self.projection_weight_scales is not None:
            self.fp8_projection_plan = plan_fp8_projection(
                mode="fp8_projection",
                output_dim=layer.weight.shape[0],
                input_dim=layer.weight.shape[1],
                device=layer.weight.device,
                scale_dtype=self.projection_weight_scales.dtype,
            )

    def _uses_int16_projection(self, x, block_scale, bias, output_dtype):
        scales = self.projection_weight_scales
        return (
            scales is not None
            and scales.dtype == torch.int16
            and bias is None
            and output_dtype in (None, torch.bfloat16)
            and (
                (block_scale is None and x.dtype == torch.bfloat16)
                or (
                    block_scale is not None
                    and block_scale.ndim == 2
                    and block_scale.dtype in (torch.uint8, torch.int16)
                    and x.dtype == torch.float8_e4m3fn
                )
            )
        )

    def _apply_int16_projection(self, layer, x, block_scale, out):
        if block_scale is None:
            # A dense projection is one group per token.
            codes, packed = quantize_grouped_fp8_projection_input(
                x.reshape(-1, 1, x.size(-1))
            )
            codes, packed = codes.squeeze(1), packed.squeeze(1)
        else:
            codes = x.reshape(-1, x.size(-1))
            packed = (
                block_scale
                if block_scale.dtype == torch.int16
                else block_scale.contiguous().view(torch.int16)
            )
        if out is not None and out.shape != (*x.shape[:-1], layer.weight.shape[0]):
            raise ValueError("Projection output has the wrong shape")
        result = fp8_projection(
            codes,
            packed,
            layer.weight,
            self.projection_weight_scales,
            out.view(-1, layer.weight.shape[0]) if out is not None else None,
            plan=self.fp8_projection_plan,
        )
        return (
            out
            if out is not None
            else result.view(*x.shape[:-1], layer.weight.shape[0])
        )

    def activation_scale_layouts(self) -> frozenset[str]:
        # DeepGEMM's projection reads its packed int32 words as given.
        layouts = super().activation_scale_layouts()
        if (
            self.projection_weight_scales is None
            or self.projection_weight_scales.dtype != torch.int32
        ):
            return layouts
        return layouts | {"packed"}

    def apply_into(self, layer, x, bias, block_scale, output_dtype, out):
        if self._uses_int16_projection(x, block_scale, bias, output_dtype):
            return self._apply_int16_projection(layer, x, block_scale, out)
        # Only row-parallel layers preallocate their output, and none of them
        # takes the packed scales, which DeepGEMM's projection writes itself.
        if block_scale is not None and block_scale.dtype == torch.int32:
            raise ValueError("Packed activation scales have no output destination")
        return super().apply_into(layer, x, bias, block_scale, output_dtype, out)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None,
        block_scale: torch.Tensor | None = None,
        output_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if self._uses_int16_projection(x, block_scale, bias, output_dtype):
            return self._apply_int16_projection(layer, x, block_scale, None)
        if block_scale is not None:
            # x holds E4M3 codes with group-32 UE8M0 scales, shared by every
            # projection of one quantized activation. The scales name their own
            # reader: canonical uint8 [M, K/32] any path takes, 1-D F8_128x4
            # bytes only the prepacked GEMM reads, and packed int32 words only
            # DeepGEMM's projection reads.
            if block_scale.ndim == 1 and self.prepared_weight_scales is None:
                raise ValueError(
                    "F8_128x4 activation scales require prepared weight scales"
                )
            if (
                block_scale.dtype == torch.int32
                and self.projection_weight_scales is None
            ):
                raise ValueError(
                    "Packed activation scales require DeepGEMM projection scales"
                )
            if x.shape[0] == 0:
                return x.new_empty(
                    (*x.shape[:-1], layer.weight.shape[0]), dtype=output_dtype
                )
            if block_scale.dtype == torch.int32:
                if output_dtype not in (None, torch.bfloat16):
                    raise ValueError("DeepGEMM projection returns BF16")
                if bias is not None:
                    raise ValueError("DeepGEMM projection takes no bias")
                return fp8_projection(
                    x,
                    block_scale,
                    layer.weight,
                    self.projection_weight_scales,
                    None,
                    plan=self.fp8_projection_plan,
                )
            if self.prepared_weight_scales is not None:
                return mm(
                    x,
                    layer.weight,
                    A_scales=block_scale,
                    B_scales=self.prepared_weight_scales,
                    bias=bias,
                    out_dtype=output_dtype,
                    quant="mxfp8",
                    block_size=[1, 32],
                    prepacked_scales=True,
                )
            return super().apply(layer, x, bias, block_scale, output_dtype)
        if x.shape[0] == 0:
            return x.new_empty((*x.shape[:-1], layer.weight.shape[0]))
        if (
            self.prepared_weight_scales is not None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and x.stride(-1) == 1
        ):
            return mm(
                x.reshape(-1, x.shape[-1]),
                layer.weight,
                B_scales=self.prepared_weight_scales,
                bias=bias,
                out_dtype=x.dtype,
                quant="mxfp8",
                block_size=[1, 32],
                prepacked_scales=True,
            ).view(*x.shape[:-1], layer.weight.shape[0])
        codes, scales = v41_quantize_fp8(x)
        return super().apply(layer, codes, bias, scales, x.dtype)

    def apply_with_activation(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        activation: nn.Module,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        if (
            isinstance(activation, SiluAndMul)
            and self.prepared_weight_scales is None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.ndim == 2
            and x.stride(-1) == 1
        ):
            # The canonical path quantizes silu_and_mul's BF16 output with the
            # reference rounding anyway; one kernel does both.
            codes, scales = silu_and_mul_quantize_fp8_group32(
                x, activation.swiglu_limit
            )
            return self.apply(layer, codes, bias, scales, x.dtype)
        # Other fused activation quantizers do not implement the reference
        # amax floor.
        return self.apply(layer, activation(x), bias)


def _replicated(input_size, output_size, dtype, quant_config, prefix):
    layer = ReplicatedLinear(
        input_size=input_size,
        output_size=output_size,
        bias=False,
        skip_bias_add=False,
        params_dtype=dtype,
        quant_config=quant_config,
        prefix=prefix,
    )
    return layer


def _column(input_size, output_size, dtype, quant_config, prefix, mapping):
    layer = ColumnParallelLinear(
        input_size=input_size,
        output_size=output_size,
        bias=False,
        gather_output=False,
        skip_bias_add=False,
        params_dtype=dtype,
        quant_config=quant_config,
        output_sizes=None,
        prefix=prefix,
        tp_rank=mapping.attn.head_tp_rank,
        tp_size=mapping.attn.head_tp_size,
        tp_group=mapping.attn.head_tp_group,
        use_presharded_weights=False,
        override_kernel_name=None,
        interleave_linear_and_gate=False,
    )
    return layer


def _norm(x: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
    """RMSNorm in the reference cast order: FP32 scale, FP32 weight, one round."""
    if x.is_cuda:
        from tokenspeed_kernel.ops.layernorm import reference_rmsnorm

        return reference_rmsnorm(x, norm.weight, norm.variance_epsilon, None)
    values = x.float()
    values = values * torch.rsqrt(
        values.square().mean(-1, keepdim=True) + norm.variance_epsilon
    )
    return (norm.weight.float() * values).to(x.dtype)


def _attention_norm(x: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
    return norm(x, residual=None, out=None) if x.is_cuda else _norm(x, norm)


def _merged(input_size, output_sizes, dtype, quant_config, prefix):
    layer = MergedColumnParallelLinear(
        input_size,
        output_sizes,
        bias=False,
        gather_output=False,
        skip_bias_add=False,
        params_dtype=dtype,
        quant_config=quant_config,
        prefix=prefix,
        tp_rank=0,
        tp_size=1,
        tp_group=None,
        use_presharded_weights=False,
        override_kernel_name=None,
        interleave_linear_and_gate=False,
    )
    return layer


class DeepseekV41RotaryEmbedding(nn.Module):
    """Adjacent-pair RoPE, with YaRN for BOTH ratio-1 and ratio-2 global layers."""

    def __init__(self, config, compress_ratio: int):
        super().__init__()
        self.dim = config.qk_rope_head_dim
        if self.dim < 2 or self.dim % 2:
            raise ValueError("V4.1 RoPE dimension must be positive and even")
        base = config.compress_rope_theta if compress_ratio else config.rope_theta
        freqs = 1.0 / (
            base ** (torch.arange(0, self.dim, 2, dtype=torch.float32) / self.dim)
        )
        if compress_ratio:
            scaling = config.rope_scaling
            original = scaling["original_max_position_embeddings"]
            factor = scaling["factor"]
            low, high = yarn_find_correction_range(
                scaling["beta_fast"], scaling["beta_slow"], self.dim, base, original
            )
            ramp = yarn_linear_ramp_mask(
                low, high, self.dim // 2, dtype=torch.float32, device=None
            )
            smooth = 1 - ramp
            freqs = freqs / factor * (1 - smooth) + freqs * smooth
        self.register_buffer("inv_freq", freqs, persistent=False)
        # The kernels index the table by raw position, so it covers the longer of
        # the checkpoint's context and --max-model-len, plus the positions
        # speculative decoding writes past it. The frequencies do not depend on
        # the table length: the added rows continue the same schedule.
        args = global_server_args_dict
        context = max(
            int(config.max_position_embeddings), int(args["max_model_len"] or 0)
        )
        verify_width = (
            int(args["speculative_num_draft_tokens"])
            if args["speculative_algorithm"] is not None
            else 0
        )
        self.max_positions = spec_rope_positions(context, verify_width)
        self._table_key = (
            self.dim,
            base,
            self.max_positions,
            tuple(sorted(config.rope_scaling.items())) if compress_ratio else None,
        )
        self.register_buffer("cos_sin_cache", None, persistent=False)
        self.register_buffer("inverse_cos_sin_cache", None, persistent=False)
        self.register_buffer("prefill_cos_sin_cache", None, persistent=False)

    def _apply(self, fn, *args, **kwargs):
        frequencies = self.inv_freq
        self.inv_freq = frequencies.new_empty(0)
        self.cos_sin_cache = self.inverse_cos_sin_cache = None
        self.prefill_cos_sin_cache = None
        self._shared_table = None
        super()._apply(fn, *args, **kwargs)
        self.inv_freq = frequencies.to(device=self.inv_freq.device, dtype=torch.float32)
        return self

    def _prepare_cache(self, device: torch.device) -> None:
        if self.cos_sin_cache is None or self.cos_sin_cache.device != device:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up V4.1 RoPE before graph capture")
            key = (self._table_key, device)
            table = _ROPE_TABLES.get(key)
            if table is None:
                angles = torch.arange(
                    self.max_positions, device=device, dtype=torch.float32
                )[:, None] * self.inv_freq.to(device)
                cosine, sine = angles.cos(), angles.sin()
                table = torch.stack(
                    (
                        torch.cat((cosine, sine), dim=-1),
                        torch.cat((cosine, -sine), dim=-1),
                    )
                )
                _ROPE_TABLES[key] = table
            self._shared_table = table
            self.cos_sin_cache, self.inverse_cos_sin_cache = table.unbind(0)

    def prepare_prefill_table(self, device: torch.device) -> torch.Tensor:
        """Share one forward RoPE table per frequency schedule across V4.1 layers."""
        from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
            TorchMemorySaverAdapter,
        )

        if (
            self.prefill_cos_sin_cache is not None
            and self.prefill_cos_sin_cache.device == device
        ):
            return self.prefill_cos_sin_cache
        key = (self._table_key, device, "prefill")
        table = _ROPE_TABLES.get(key)
        if table is None:
            angles = torch.arange(
                self.max_positions, device=device, dtype=torch.float32
            )[:, None] * self.inv_freq.to(device)
            cosine, sine = angles.cos(), angles.sin()
            saver = TorchMemorySaverAdapter.create(
                enable=global_server_args_dict["enable_memory_saver"],
                device=device.type,
            )
            with saver.named_region("attention_state"):
                table = torch.cat((cosine, sine), dim=-1)
            _ROPE_TABLES[key] = table
        self.prefill_cos_sin_cache = table
        return table

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor, inverse: bool
    ) -> torch.Tensor:
        """Rotate only x's trailing RoPE dimensions at absolute token positions."""
        if not x.is_cuda:
            angles = positions.clamp_min(0).float().unsqueeze(-1) * self.inv_freq
            freqs = torch.polar(torch.ones_like(angles), angles)
            if inverse:
                freqs = freqs.conj()
            freqs = freqs.reshape(
                positions.numel(), *([1] * (x.ndim - 2)), self.dim // 2
            )
            tail = torch.view_as_complex(
                x[..., -self.dim :].float().contiguous().unflatten(-1, (-1, 2))
            )
            rotated = torch.view_as_real(tail * freqs).flatten(-2).to(x.dtype)
            return torch.cat((x[..., : -self.dim], rotated), dim=-1)
        self._prepare_cache(x.device)
        cache = self.inverse_cos_sin_cache if inverse else self.cos_sin_cache
        return rope_inplace(x.clone(), positions, cache, None)

    def apply_owned(
        self, x: torch.Tensor, positions: torch.Tensor, inverse: bool
    ) -> torch.Tensor:
        """Rotate a fresh projection/output in place; never pass shared latents before index K reads them."""
        if not x.is_cuda:
            return self(x, positions, inverse)
        self._prepare_cache(x.device)
        cache = self.inverse_cos_sin_cache if inverse else self.cos_sin_cache
        return rope_inplace(x, positions, cache, None)

    def inverse_quantize_grouped(
        self, x: torch.Tensor, positions: torch.Tensor, groups: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Undo RoPE on [T,H,512] and quantize using the projection's scale layout."""
        if not x.is_cuda:
            rotated = self.apply_owned(x, positions, True)
            return quantize_grouped_fp8_projection_input(
                rotated.reshape(x.shape[0], groups, x.shape[1] // groups * x.shape[2])
            )
        self._prepare_cache(x.device)
        return rope_quantize_fp8_grouped(
            x, positions, self.inverse_cos_sin_cache, groups
        )


def _uses_mhc_kernels(x: torch.Tensor) -> bool:
    return x.is_cuda or (x.device.type == "npu" and current_platform().is_ascend_950)


def v41_hc_mixes(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Derive pre/post/comb from the full HC stream; comb is [input HC, output HC]."""
    if _uses_mhc_kernels(x):
        from tokenspeed_kernel.ops.residual import mhc_mixes

        return mhc_mixes(x, weight, scale, base, norm_eps, hc_eps, sinkhorn_iters)
    hc = x.shape[-2]
    flat = x.flatten(-2).float()
    mixes = F.linear(flat, weight.float()) * torch.rsqrt(
        flat.square().mean(-1, keepdim=True) + norm_eps
    )
    pre = torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + hc_eps
    post = 2 * torch.sigmoid(mixes[..., hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb = (mixes[..., 2 * hc :] * scale[2] + base[2 * hc :]).unflatten(
        -1, (hc, hc)
    ).softmax(-1) + hc_eps
    comb = comb / (comb.sum(-2, keepdim=True) + hc_eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(-2, keepdim=True) + hc_eps)
    return pre, post, comb


def v41_hc_pre(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """Collapse copies with the PREVIOUS sublayer's pre-mix, accumulating FP32."""
    if not _uses_mhc_kernels(x):
        return (pre_mix.unsqueeze(-1) * x.float()).sum(-2).to(x.dtype)
    from tokenspeed_kernel.ops.residual import mhc_apply_pre

    return mhc_apply_pre(x, pre_mix, norm_weight=None, norm_eps=None)


def v41_hc_post(
    x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor
) -> torch.Tensor:
    """Apply the current sublayer's post/comb, summing input—not output—HC copies."""
    if not _uses_mhc_kernels(x):
        mixed = (comb.unsqueeze(-1) * residual.float().unsqueeze(-2)).sum(-3)
        return (post.unsqueeze(-1) * x.float().unsqueeze(-2) + mixed).to(x.dtype)
    from tokenspeed_kernel.ops.residual import mhc_post

    return mhc_post(x, residual, post.unsqueeze(-1), comb, override=None, solution=None)


def _v41_hc_input(x: torch.Tensor, pre: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
    if not _uses_mhc_kernels(x):
        return _norm(v41_hc_pre(x, pre), norm)
    from tokenspeed_kernel.ops.residual import mhc_apply_pre

    return mhc_apply_pre(
        x, pre, norm_weight=norm.weight, norm_eps=norm.variance_epsilon
    )


def _decode_all_reduce_rows() -> int:
    """Rows of the largest decode or verify forward: the batch bound times
    the verify width, which also bounds the DSpark draft's query rows."""
    args = global_server_args_dict
    rows = _decode_requests()
    if args["speculative_algorithm"]:
        rows *= int(args["speculative_num_draft_tokens"])
    return rows


def _decode_requests() -> int:
    """Requests of the largest decode forward (``max_num_seqs`` per DP rank)."""
    args = global_server_args_dict
    return max(
        int(args["max_cudagraph_capture_size"] or 0), int(args["max_num_seqs"] or 0)
    )


def _max_forward_tokens() -> int:
    """The most tokens one forward carries, as execution/device.py sizes it."""
    args = global_server_args_dict
    chunk_raw = args["chunked_prefill_size"]
    chunk = 0 if chunk_raw is None else int(chunk_raw)
    if chunk > 0:
        tokens = chunk
    else:
        max_prefill = args["max_prefill_tokens"]
        max_model_len = args["max_model_len"]
        if max_prefill is None or max_model_len is None:
            raise ValueError(
                "V4.1 warmup requires chunked_prefill_size or both "
                "max_prefill_tokens and max_model_len to be configured"
            )
        tokens = int(max_prefill) + int(max_model_len)
    return max(tokens, _decode_all_reduce_rows())


def _warmup_dsv4_linear_fp32(weights: Iterable[torch.Tensor], max_tokens: int) -> None:
    """Precompile dsv4_linear_fp32 variants for the given weight shapes.

    Args:
        weights: CUDA weight tensors projected through ``dsv4_linear_fp32``
            (ratio-2 ``wkv_wgate`` and fused ``joint_compressor_weight``).
        max_tokens: Maximum forward token count to warm up to.
    """
    if max_tokens < 1:
        return
    warm_counts = sorted(
        {
            1,
            min(max_tokens, 16),
            min(max_tokens, 32),
            *((min(max_tokens, 64),) if max_tokens > 32 else ()),
        }
    )
    warmed: set[tuple[torch.device, tuple[int, ...]]] = set()
    with kernel_warmup(enabled=True):
        for weight in weights:
            key = (weight.device, tuple(weight.shape))
            if key in warmed:
                continue
            for m in warm_counts:
                dummy = torch.zeros(
                    (m, weight.shape[1]),
                    dtype=weight.dtype,
                    device=weight.device,
                )
                dsv4_linear_fp32(dummy, weight, override=None, solution=None)
            warmed.add(key)


def _mega_mhc_warmup_counts(max_tokens: int) -> list[int]:
    """Returns sorted MegaMHC warmup token counts up to max_tokens.

    Covers exact decode widths 1..16 plus powers of two and 3*2^k midpoints up
    to ``max_tokens`` so DeepGEMM ``mega_mhc`` compiles its small-M and tiled
    prefill M specializations before serving begins.
    """
    if max_tokens < 1:
        return []
    counts = set(range(1, min(max_tokens, 16) + 1))
    counts.add(max_tokens)
    bucket = 16
    while bucket <= max_tokens:
        counts.add(bucket)
        mid = bucket + (bucket // 2)
        if mid <= max_tokens:
            counts.add(mid)
        bucket <<= 1
    return sorted(counts)


def _alloc_mega_mhc_warmup_inputs(
    rows: int, hidden: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns zero/unit dummy MegaMHC warmup tensors for ``rows`` tokens."""
    return (
        torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device),
        torch.zeros((rows, 4, hidden), dtype=torch.bfloat16, device=device),
        torch.ones((rows, 4), dtype=torch.float32, device=device),
        torch.ones((rows, 4), dtype=torch.float32, device=device),
        torch.ones((rows, 4, 4), dtype=torch.float32, device=device),
    )


@dataclass(frozen=True, slots=True)
class _MegaMhcWarmupStep:
    """Execution status for one MegaMHC warmup token count.

    Attributes:
        fp8_ok: Whether FP8 MegaMHC with ``store_y_bf16=True`` executed.
        fp8_no_bf16_ok: Whether FP8 MegaMHC with ``store_y_bf16=False``
            executed.
        bf16_ok: Whether BF16 MegaMHC executed.
        staged_ok: Whether the MegaMoE-staged FFN join executed.
    """

    fp8_ok: bool
    fp8_no_bf16_ok: bool
    bf16_ok: bool
    staged_ok: bool


def _try_warmup_mega_mhc_step(
    module: DeepseekV41DecoderLayer,
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    run_fp8: bool,
    run_fp8_no_bf16: bool,
    run_bf16: bool,
    run_staged: bool,
) -> _MegaMhcWarmupStep:
    """Run one MegaMHC warmup token count for each join variant.

    Matches serving pairing: attention uses FP8-quantized output when
    ``wq_a_wkv`` is FP8-quantized (with ``store_y_bf16=False`` on FP8-only
    attention layers and ``store_y_bf16=True`` on indexer/compressor layers),
    while FFN uses BF16 output, or writes FP8 straight into MegaMoE's staging
    buffers on uncaptured forwards. The FP8 and BF16 variants are warmed for
    every eligible layer key regardless of sublayer pairing.

    Args:
        module: Decoder layer providing MegaMHC weights and norm parameters.
        inputs: Dummy ``(x, res, pre, post, comb)`` tensors for one batch size.
        run_fp8: Whether to launch FP8 MegaMHC with ``store_y_bf16=True``.
        run_fp8_no_bf16: Whether to launch FP8 MegaMHC with
            ``store_y_bf16=False``.
        run_bf16: Whether to launch the BF16 MegaMHC kernel.
        run_staged: Whether to launch the FFN join that writes the layer's
            MegaMoE staging buffers.

    Returns:
        ``_MegaMhcWarmupStep`` recording whether each enabled kernel executed
        rather than returning ``None`` (for the staged join, also whether the
        batch fits the staging buffers).
    """
    x, res, pre, post, comb = inputs
    fp8_ok = (
        run_fp8
        and try_mhc_shifted_post_pre_norm_quantize_fp8(
            x,
            res,
            pre,
            post,
            comb,
            module.hc_attn_fn,
            module.hc_attn_scale,
            module.hc_attn_base,
            module.norm_eps,
            module.hc_eps,
            module.hc_sinkhorn_iters,
            module.attn_norm.weight,
            module.attn_norm.variance_epsilon,
            store_y_bf16=True,
        )
        is not None
    )
    fp8_no_bf16_ok = (
        run_fp8_no_bf16
        and try_mhc_shifted_post_pre_norm_quantize_fp8(
            x,
            res,
            pre,
            post,
            comb,
            module.hc_attn_fn,
            module.hc_attn_scale,
            module.hc_attn_base,
            module.norm_eps,
            module.hc_eps,
            module.hc_sinkhorn_iters,
            module.attn_norm.weight,
            module.attn_norm.variance_epsilon,
            store_y_bf16=False,
        )
        is not None
    )
    bf16_ok = (
        run_bf16
        and try_mhc_shifted_post_pre_norm(
            x,
            res,
            pre,
            post,
            comb,
            module.hc_ffn_fn,
            module.hc_ffn_scale,
            module.hc_ffn_base,
            module.norm_eps,
            module.hc_eps,
            module.hc_sinkhorn_iters,
            module.ffn_norm.weight,
            module.ffn_norm.variance_epsilon,
        )
        is not None
    )
    staging = module.ffn.mega_moe_staging_buffers(x.shape[0]) if run_staged else None
    staged_ok = (
        staging is not None
        and try_mhc_shifted_post_pre_norm_quantize_fp8(
            x,
            res,
            pre,
            post,
            comb,
            module.hc_ffn_fn,
            module.hc_ffn_scale,
            module.hc_ffn_base,
            module.norm_eps,
            module.hc_eps,
            module.hc_sinkhorn_iters,
            module.ffn_norm.weight,
            module.ffn_norm.variance_epsilon,
            store_y_bf16=True,
            y_fp8_out=staging.x,
            y_routed_sf_out=staging.x_sf,
            y_shared_sf_out=staging.shared_x_sf,
            shared_sf_block_m=staging.shared_block_m,
        )
        is not None
    )
    return _MegaMhcWarmupStep(
        fp8_ok=fp8_ok,
        fp8_no_bf16_ok=fp8_no_bf16_ok,
        bf16_ok=bf16_ok,
        staged_ok=staged_ok,
    )


def _warmup_mega_mhc(layers: list[DeepseekV41DecoderLayer], max_tokens: int) -> None:
    """Precompile MegaMHC BF16, FP8, and staged shifted join kernels."""
    warm_counts = _mega_mhc_warmup_counts(max_tokens)
    if not warm_counts:
        return
    max_m = warm_counts[-1]
    warmed: set[tuple[torch.device, int, int, bool]] = set()
    for module in layers:
        dev = module.hc_attn_fn.device
        hidden = module.attn_norm.weight.numel()
        staged = module.ffn.mega_moe_staging_buffers(1) is not None
        key = (dev, hidden, module.hc_sinkhorn_iters, staged)
        if key in warmed:
            continue
        warmed.add(key)
        with torch.inference_mode():
            # Probe m=1 first so ineligible platforms skip the full warmup
            # buffer allocation and count sweep.
            probe = _alloc_mega_mhc_warmup_inputs(warm_counts[0], hidden, dev)
            step = _try_warmup_mega_mhc_step(
                module,
                probe,
                run_fp8=True,
                run_fp8_no_bf16=True,
                run_bf16=True,
                run_staged=staged,
            )
            if not step.fp8_ok and not step.fp8_no_bf16_ok and not step.bf16_ok:
                logger.debug(
                    f"Skipping MegaMHC warmup for hidden={hidden}, "
                    f"sinkhorn_iters={module.hc_sinkhorn_iters} on {dev}: "
                    "kernel unavailable or inputs ineligible"
                )
                continue
            remaining = warm_counts[1:]
            if not remaining:
                continue
            bufs = _alloc_mega_mhc_warmup_inputs(max_m, hidden, dev)
            for m in remaining:
                views = (
                    bufs[0][:m],
                    bufs[1][:m],
                    bufs[2][:m],
                    bufs[3][:m],
                    bufs[4][:m],
                )
                step = _try_warmup_mega_mhc_step(
                    module,
                    views,
                    run_fp8=step.fp8_ok,
                    run_fp8_no_bf16=step.fp8_no_bf16_ok,
                    run_bf16=step.bf16_ok,
                    run_staged=step.staged_ok,
                )
                if not step.fp8_ok and not step.fp8_no_bf16_ok and not step.bf16_ok:
                    break


def _all_reduce_output(
    shape: tuple[int, int], like: torch.Tensor, group
) -> torch.Tensor | None:
    """Memory the all-reduce over ``group`` reads without staging, or None."""
    if not can_acquire_all_reduce_outputs((shape,), like, group):
        return None
    return acquire_all_reduce_outputs((shape,), like, group)[0]


# Producer-direct capacity bound for the decode all-reduces: covers c128 at
# verify width 6 with hidden 5120 BF16, inside Iris's minimum heap.
_IRIS_PRODUCER_DIRECT_MAX_BYTES = 8 << 20
# Staged capacity bound: an 8192-token prefill chunk at the Engram width 6144.
# A group's staged buffers take about 3.3x this in symmetric heap; larger
# payloads, as from a forward without chunked prefill, keep RCCL.
_IRIS_STAGED_MAX_BYTES = 96 << 20


def _v41_all_reduce_capacities(
    mapping: Mapping, hidden_size: int, engram_width: int, max_num_tokens: int
) -> dict[Group, tuple[int, int]]:
    """Each group's gfx950 Iris all-reduce capacities for V4.1's largest forward.

    wo_b and the MoE sum write straight into the all-reduce's symmetric
    memory (``_all_reduce_output``), but only while the payload fits the
    producer-direct buffer; the 1 MiB default holds 102 rows of hidden 5120,
    so larger verify batches took RCCL. The producer-direct buffer covers the
    largest decode forward, capped at ``_IRIS_PRODUCER_DIRECT_MAX_BYTES``.
    Every other all-reduce stages its input, and past the 512 KiB staged
    default it took RCCL: prefill's wo_b and MoE sums, the Engram embedding
    reduce (``engram_width`` columns on the attention TP group) from 43 decode
    rows, and the vocab-parallel embeddings from 52. The staged buffers cover
    ``max_num_tokens`` rows of each group's widest reduce, capped at
    ``_IRIS_STAGED_MAX_BYTES``.

    Args:
        mapping: The model's parallel mapping.
        hidden_size: Hidden width of the attention and MoE reductions.
        engram_width: Columns of the Engram embedding reduce, or 0 when no
            Engram layer reduces across attention TP.
        max_num_tokens: Most tokens one forward carries.

    Returns:
        A dict mapping each group the backend lets Iris prepare to a
        (staged_numel, producer_direct_numel) tuple of element capacities;
        empty when no group is eligible, as off gfx950 or without the auto
        backend.
    """
    if not current_platform().is_cdna4:
        return {}
    from tokenspeed.runtime.distributed.comm_backend import get_global_backend
    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend

    backend = get_global_backend()
    if not isinstance(backend, AutoBackend):
        return {}
    itemsize = torch.bfloat16.itemsize
    rows = min(
        _decode_all_reduce_rows(),
        max_num_tokens,
        _IRIS_PRODUCER_DIRECT_MAX_BYTES // (hidden_size * itemsize),
    )
    producer_numel = max(
        rows * hidden_size, backend.iris.producer_direct_max_bytes // itemsize
    )
    widths: dict[Group, int] = {}
    if mapping.attn.head_tp_size > 1:
        widths[mapping.attn.head_tp_group] = hidden_size
    if mapping.moe.tp_ep_size > 1:
        widths.setdefault(mapping.moe.tp_ep_group, hidden_size)
    if mapping.attn.tp_size > 1:
        group = mapping.attn.tp_group
        widths[group] = max(widths.get(group, 0), hidden_size, engram_width)
    # Declined groups (deterministic or batch-invariant collectives, a world
    # the heap cannot map) keep RCCL and need no heap.
    return {
        group: (
            min(max_num_tokens, _IRIS_STAGED_MAX_BYTES // (width * itemsize)) * width,
            producer_numel,
        )
        for group, width in widths.items()
        if backend.can_prepare_all_reduce_buffers(group, torch.bfloat16)
    }


def reserve_v41_all_reduce_heap(
    mapping: Mapping, hidden_size: int, engram_width: int, max_num_tokens: int
) -> None:
    """Reserve the Iris heap for V4.1's all-reduce states.

    These are the states that prepare_v41_all_reduce_buffers creates with the
    same arguments. The heap does not grow once created, and its creator
    sizes it for one state only, so every group's staged buffers are reserved
    up front, before anything (the decode monokernel) creates it. Groups with
    a state already, as at the DSpark draft's call, reserve nothing.

    Args:
        mapping: The model's parallel mapping.
        hidden_size: Hidden width of the attention and MoE reductions.
        engram_width: Columns of the Engram embedding reduce, or 0 when no
            Engram layer reduces across attention TP.
        max_num_tokens: Most rows (tokens) one forward carries.
    """
    capacities = _v41_all_reduce_capacities(
        mapping, hidden_size, engram_width, max_num_tokens
    )
    if not capacities:
        return
    from tokenspeed_kernel.ops.communication.iris import (
        IrisAllReduce,
        reserve_iris_heap,
    )

    from tokenspeed.runtime.distributed.comm_backend import get_global_backend

    iris_backend = get_global_backend().iris
    dtype = torch.bfloat16
    nbytes = sum(
        IrisAllReduce.heap_bytes(staged_numel, producer_direct_numel, len(group), dtype)
        + IrisAllReduce.lamport_heap_bytes(
            staged_numel, producer_direct_numel, len(group), dtype
        )
        + (
            IrisAllReduce.lamport_two_shot_heap_bytes(producer_direct_numel, len(group))
            if IrisAllReduce.lamport_two_shot_supported(len(group), dtype)
            else 0
        )
        for group, (staged_numel, producer_direct_numel) in capacities.items()
        if iris_backend.state(group, dtype) is None
    )
    if nbytes:
        reserve_iris_heap("deepseek-v41-all-reduce", nbytes)


def prepare_v41_all_reduce_buffers(
    mapping: Mapping, hidden_size: int, engram_width: int, max_num_tokens: int
) -> bool:
    """Size the gfx950 Iris all-reduces for V4.1's largest forward.

    The capacities come from _v41_all_reduce_capacities. Call
    reserve_v41_all_reduce_heap first. Collective: every rank decides alike,
    before cache sizing and graph capture. The target and the DSpark draft
    share the groups; the second call finds the states large enough.

    Args:
        mapping: The model's parallel mapping.
        hidden_size: Hidden width of the attention and MoE reductions.
        engram_width: Columns of the Engram embedding reduce, or 0 when no
            Engram layer reduces across attention TP.
        max_num_tokens: Most rows (tokens) one forward carries.

    Returns:
        Whether a group was prepared.
    """
    capacities = _v41_all_reduce_capacities(
        mapping, hidden_size, engram_width, max_num_tokens
    )
    if not capacities:
        return False
    from tokenspeed.runtime.distributed.comm_backend import get_global_backend

    backend = get_global_backend()
    dtype = torch.bfloat16
    # Only these states have the two-shot's mailboxes in the heap reservation.
    reserved = {
        group for group in capacities if backend.iris.state(group, dtype) is None
    }
    if reserved:
        from tokenspeed_kernel.ops.communication.iris import create_iris_heap

        # At the minimum size plus the reservations, rather than sized for
        # the first state alone.
        create_iris_heap()
    prepared = False
    for group, (staged_numel, producer_direct_numel) in capacities.items():
        # A state created earlier below these capacities raises: it cannot grow.
        prepared = (
            backend.prepare_all_reduce_buffers(
                group,
                staged_max_numel=staged_numel,
                producer_direct_max_numel=producer_direct_numel,
                dtype=dtype,
            )
            or prepared
        )
    for group, (_, producer_direct_numel) in capacities.items():
        state = backend.iris.state(group, dtype)
        # The decode all-reduces and their fused mHC post take the Lamport
        # two-shot (TP4 CDNA4): it beat the producer pull at every decode
        # size. It sums in the two-shot pull's FP32 order, (r0 + r1) +
        # (r2 + r3); the one-shot pull below 160 KiB summed in rank order.
        # A state created before the reservation keeps its two-shot (the DSpark
        # draft's call) or goes without one: the live heap cannot grow.
        if (
            state is not None
            and state.lamport_two_shot_supported(len(group), dtype)
            and (group in reserved or state.lamport_two_shot is not None)
        ):
            state.enable_lamport_two_shot(producer_direct_numel)
    if prepared:
        logger.info(
            "V4.1 Iris all-reduces prepared (staged, producer-direct elements): "
            f"{list(capacities.values())}"
        )
    return prepared


def _v41_shared_takes_fp8(ffn: DeepseekV4MoE) -> bool:
    """Whether the FFN's shared expert reads producer-quantized FP8 rows.

    The producer writes the group-32 codes (``_v41_hc_input_fp8``) on CDNA4.
    """
    shared = ffn.shared_experts
    return (
        shared is not None
        and not ffn.owns_ep_communication
        and current_platform().is_cdna4
        and isinstance(shared.gate_up_proj.quant_method, _ReferenceFp8LinearMethod)
    )


def _v41_hc_input_fp8(
    x: torch.Tensor,
    pre: torch.Tensor,
    norm: RMSNorm,
    *,
    scale_layout: str | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Return the normalized input and group-32 codes when the backend supplies them."""
    if scale_layout is None:
        return _v41_hc_input(x, pre, norm), None, None
    return mhc_apply_pre_quantize_fp8(
        x, pre, norm.weight, norm.variance_epsilon, scale_layout=scale_layout
    )


def _v41_hc_input_fp8_scale_layout(
    x: torch.Tensor, method: _ReferenceFp8LinearMethod
) -> str | None:
    """Return the fused mHC pre-norm FP8 scale layout for ``method``."""
    platform = current_platform()
    if x.is_cuda and (platform.is_cdna4 or platform.is_cdna5):
        return "canonical"
    if x.device.type == "npu" and platform.is_ascend_950:
        return "canonical"
    if (
        x.is_cuda
        and platform.is_blackwell
        and x.dtype == torch.bfloat16
        and x.shape[-2] == 4
        and x.shape[-1] % 128 == 0
        and method.projection_weight_scales is not None
        and method.projection_weight_scales.dtype == torch.int32
    ):
        return "packed"
    return None


class DeepseekV41Compressor(nn.Module):
    def __init__(self, config, layer_id: int, prefix: str):
        super().__init__()
        self.ratio = config.compress_ratios[layer_id]
        if self.ratio not in (1, 2):
            raise ValueError("V4.1 KV owners require ratio 1 or 2")
        if self.ratio == 1:
            self.wkv = _replicated(
                config.hidden_size,
                config.head_dim,
                torch.bfloat16,
                None,
                add_prefix("wkv", prefix),
            )
        else:
            # The checkpoint loader requires BF16 compressor operands. Keep a
            # single merged parameter and accumulate directly into FP32 tails.
            self.wkv_wgate = _merged(
                config.hidden_size,
                [config.head_dim, config.head_dim],
                torch.bfloat16,
                None,
                add_prefix("wkv_wgate", prefix),
            )
        self.norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps).to(
            dtype=torch.bfloat16
        )

    def norm_ratio1(self, projected: torch.Tensor) -> torch.Tensor:
        """Normalize ratio-1 compressor projections once rows are local."""
        return _attention_norm(projected, self.norm)

    def forward(
        self,
        x,
        owner,
        positions,
        requests,
        backend,
        mode,
        *,
        key_rows: QueryShardGather | None,
        pair_plan: V41CompressorPlan | None = None,
        projected: torch.Tensor | None = None,
    ):
        """Project local rows, then pool/write in the original request layout.

        key_rows gathers projected content and gates before ratio-2 pairing.
        It does not move a rank boundary into the compressor's prefix or alter
        replay write floors. Empty shards still join the collective.
        """
        if key_rows is not None:
            plan = key_rows.plan
            if not mode.is_extend() or mode.is_mixed():
                raise ValueError("V4.1 compressor query shards require pure prefill")
            if x.shape[0] != plan.local_rows:
                raise ValueError("V4.1 compressor input does not match its query shard")
            if (
                positions.shape != (plan.total_rows,)
                or requests.shape != positions.shape
            ):
                raise ValueError(
                    "V4.1 compressor requires full-span positions/requests"
                )
        if projected is None:
            if key_rows is not None and x.shape[0] == 0:
                projected = x.new_empty(
                    (0, self.norm.weight.numel() * self.ratio),
                    dtype=torch.float32 if self.ratio == 2 else x.dtype,
                )
            elif self.ratio == 1:
                projected, _ = self.wkv(x, block_scale=None, output_dtype=None)
            else:
                projected = (
                    dsv4_linear_fp32(
                        x.contiguous(),
                        self.wkv_wgate.weight,
                        override=None,
                        solution=None,
                    )
                    if x.is_cuda or x.device.type == "npu"
                    else F.linear(x.float(), self.wkv_wgate.weight.float())
                )
        if key_rows is not None:
            projected = key_rows.plan.to_span_order(
                token_all_gather_rows(
                    projected.contiguous(),
                    key_rows.group,
                    list(key_rows.plan.row_counts),
                )
            )
        if self.ratio == 2:
            content, scores = projected.chunk(2, dim=-1)
            content, positions, requests = backend.compress(
                owner,
                content,
                scores,
                mode,
                self.norm.weight,
                self.norm.variance_epsilon,
                pair_plan,
            )
            return content, positions, requests
        return self.norm_ratio1(projected), positions, requests


class DeepseekV41Indexer(nn.Module):
    def __init__(
        self, config, mapping: Mapping, owns_k: bool, quant_config, prefix: str
    ):
        super().__init__()
        self.n_local_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.scale = self.head_dim**-0.5 * config.index_n_heads**-0.5
        self.wq_b = _replicated(
            config.q_lora_rank,
            config.index_n_heads * self.head_dim,
            torch.bfloat16,
            quant_config,
            add_prefix("wq_b", prefix),
        )
        self.weights_proj = _replicated(
            config.hidden_size,
            config.index_n_heads,
            torch.bfloat16,
            None,
            add_prefix("weights_proj", prefix),
        )
        self.wk = (
            _replicated(
                config.head_dim,
                self.head_dim,
                torch.bfloat16,
                None,
                add_prefix("wk", prefix),
            )
            if owns_k
            else None
        )
        self.k_norm = (
            RMSNorm(self.head_dim, eps=config.rms_norm_eps).to(dtype=torch.bfloat16)
            if owns_k
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        qr_scale: torch.Tensor | None,
        positions: torch.Tensor,
        rotary: DeepseekV41RotaryEmbedding,
        *,
        precomputed_weights: torch.Tensor | None,
        defer_rope: bool,
    ) -> tuple[torch.Tensor | IndexQueryInput, torch.Tensor]:
        """Project indexer queries and head weights.

        Args:
            x: Token hidden states used by ``weights_proj`` when
                ``precomputed_weights`` is ``None`` and to determine output
                dtype when ``qr_scale`` is provided.
            qr: Query representation tensor, either BF16 or E4M3 codes
                paired with their group-32 ``qr_scale``.
            qr_scale: Optional group-32 block scales for E4M3 ``qr``, or
                ``None`` when ``qr`` is BF16.
            positions: Per-token rotary position indices.
            rotary: Rotary embedding applied to projected indexer queries.
            precomputed_weights: Optional tensor of precomputed indexer head
                weights; ``None`` computes the weights with ``weights_proj``.
            defer_rope: Whether the query's consumer takes a deferred
                ``IndexQueryInput`` on CDNA4, as the decode selection and
                ``prepare_index_query`` do; the other prefill paths read
                rotated queries.

        Returns:
            Tuple of ``(query, weights)`` produced by
            ``query_from_projections``, where ``query`` is the projected
            indexer query tensor or a deferred ``IndexQueryInput`` and
            ``weights`` holds the indexer head weights.
        """
        q, _ = self.wq_b(
            qr,
            block_scale=qr_scale,
            output_dtype=x.dtype if qr_scale is not None else None,
        )
        if precomputed_weights is None:
            weights, _ = self.weights_proj(x, block_scale=None, output_dtype=None)
        else:
            weights = precomputed_weights
        return self.query_from_projections(q, weights, positions, rotary, defer_rope)

    def query_from_projections(
        self, q, weights, positions, rotary, defer_rope, prefill_cos_sin=None
    ):
        q = q.unflatten(-1, (self.n_local_heads, self.head_dim))
        if prefill_cos_sin is not None:
            return IndexQueryInput(q, positions, prefill_cos_sin, self.scale), weights
        if (
            q.is_cuda
            and current_platform().is_blackwell
            and q.dtype == weights.dtype == torch.bfloat16
            and self.head_dim == 128
            and rotary.dim == 64
        ):
            rotary._prepare_cache(q.device)
            if self.n_local_heads == 32:
                # The scorer fuses the head-weight conversion with RoPE and Q packing.
                return (
                    IndexQueryInput(q, positions, rotary.cos_sin_cache, self.scale),
                    weights,
                )
            return index_query_rope_weights(
                q,
                weights,
                positions,
                rotary.cos_sin_cache,
                self.scale,
            )
        if q.is_cuda and (current_platform().is_cdna4 or current_platform().is_cdna5):
            rotary._prepare_cache(q.device)
            if (
                defer_rope
                and current_platform().is_cdna4
                and self.n_local_heads == 32
                and q.dtype == weights.dtype == torch.bfloat16
                and self.head_dim == 128
                and rotary.dim == 64
            ):
                # The scorer rotates and packs Q and scales the weights in one
                # launch.
                return (
                    IndexQueryInput(q, positions, rotary.cos_sin_cache, self.scale),
                    weights,
                )
            return rope_weights_inplace(
                q, positions, rotary.cos_sin_cache, weights, self.scale, None
            )
        return rotary.apply_owned(q, positions, False), weights * self.scale

    def key(
        self,
        latent: torch.Tensor,
        positions: torch.Tensor,
        rotary: DeepseekV41RotaryEmbedding,
        prefill_cos_sin: torch.Tensor | None = None,
    ) -> torch.Tensor | IndexKeyInput:
        if self.wk is None:
            raise RuntimeError("Only a KV owner can project index keys")
        key, _ = self.wk(latent, block_scale=None, output_dtype=None)
        if prefill_cos_sin is not None:
            return IndexKeyInput(
                key, self.k_norm.weight, prefill_cos_sin, self.k_norm.variance_epsilon
            )
        if (
            key.is_cuda
            and (current_platform().is_blackwell or current_platform().is_cdna4)
            and key.dtype == torch.bfloat16
            and self.head_dim == 128
            and rotary.dim == 64
        ):
            rotary._prepare_cache(key.device)
            return IndexKeyInput(
                key,
                self.k_norm.weight,
                rotary.cos_sin_cache,
                self.k_norm.variance_epsilon,
            )
        return rotary.apply_owned(_attention_norm(key, self.k_norm), positions, False)


def _row_plan(layer_id: int, ced_decoder_start: int, ctx: ForwardContext) -> V41RowPlan:
    """Rows layer ``layer_id`` receives and attends in this forward.

    Read from the live context on every call. A captured prefill break rebinds
    ``ctx`` at replay but freezes its other non-tensor arguments, so the plan
    must be derived here rather than passed in.
    """
    backend = ctx.attn_backend
    full = backend.query_metadata(ctx.forward_mode)
    shard = ctx.query_shard
    if shard is not None:
        if not ctx.forward_mode.is_extend() or ctx.forward_mode.is_mixed():
            raise ValueError("V4.1 model query sharding requires pure prefill")
        if layer_id < ced_decoder_start:
            return V41RowPlan(full, full, None, shard, shard)
        local = backend.prefill_query_shard()
        view = backend.decoder_view()
        if layer_id == ced_decoder_start:
            return V41RowPlan(
                full, view.metadata, local.keep_rows, shard, local.decoder_plan
            )
        return V41RowPlan(
            view.metadata, view.metadata, None, local.decoder_plan, local.decoder_plan
        )
    if layer_id < ced_decoder_start:
        return V41RowPlan(full, full, None, None, None)
    view = backend.decoder_view()
    if layer_id == ced_decoder_start:
        return V41RowPlan(full, view.metadata, view.keep_rows, None, None)
    return V41RowPlan(view.metadata, view.metadata, None, None, None)


@torch.no_grad()
def _join_projection_rows(first, second, joined):
    """Store the two checkpoint parameters as row views of one GEMM operand."""
    if joined is None:
        joined = torch.cat((first, second), dim=0)
    for param, view in zip(
        (first, second), joined.split((first.shape[0], second.shape[0])), strict=True
    ):
        if param.data_ptr() != view.data_ptr():
            # A loader may replace a parameter. Preserve the address captured
            # by the combined projection while refreshing its canonical rows.
            view.copy_(param)
            param.data = view
    return joined


def _pack_query_weight_scales(canonical, packed):
    """Refresh Ascend DeepGEMM's MN-major UE8M0 pairs at a stable address."""
    words = [scale.view(torch.int16) for scale in canonical]
    rows = sum(word.shape[0] for word in words)
    if packed is None or packed.stride() != (1, rows):
        packed = torch.empty_strided(
            (rows, words[0].shape[1]),
            (1, rows),
            device=words[0].device,
            dtype=torch.int16,
        )
    for dst, src in zip(
        packed.split([word.shape[0] for word in words]), words, strict=True
    ):
        dst.copy_(src)
    return packed


def _refresh_output_projection_scales(prepared, cached):
    """Keep output projection scales at the graph's address across weight updates."""
    if cached is None:
        if prepared.dtype != torch.int16:
            return prepared
        # The selected Ascend projection exposes canonical pairs as an int16
        # view. Its GEMM reads pairs in MN-major order for each weight group.
        # The loader already owns the target/draft weight region here. Reloads
        # update the same allocation in place and retain the captured address.
        cached = torch.empty_like(
            prepared.transpose(-1, -2), memory_format=torch.contiguous_format
        ).transpose(-1, -2)
    cached.copy_(prepared)
    return cached


class DeepseekV41Attention(nn.Module):
    def __init__(
        self,
        config,
        mapping: Mapping,
        layer_id: int,
        ced_decoder_start: int,
        quant_config,
        prefix: str,
        *,
        aux_stream: torch.cuda.Stream | None,
    ):
        super().__init__()
        self.stream_fork = StreamFork(aux_stream)
        self.layer_id = layer_id
        self.ced_decoder_start = ced_decoder_start
        self.mapping = mapping
        # The window-only DSpark stack inherits QCP but runs replicated decode rows.
        self.shards_queries = mapping.attn.has_qcp and bool(config.kv_source_layer_ids)
        self.head_dim = config.head_dim
        self.n_local_heads = config.num_attention_heads // mapping.attn.head_tp_size
        # FlashMLA decode takes 64 or 128 query heads.
        self.n_kernel_heads = 64 if self.n_local_heads <= 64 else 128
        self.n_local_groups = config.o_groups // mapping.attn.head_tp_size
        self.o_lora_rank = config.o_lora_rank
        self.compress_ratio = config.compress_ratios[layer_id]
        self.is_kv_source = layer_id in config.kv_source_layer_ids
        self.is_index_source = layer_id in config.index_source_layer_ids
        if self.is_kv_source and not self.is_index_source:
            raise ValueError("V4.1 KV owners must also own an indexer")
        self.attn_sink = nn.Parameter(
            torch.empty(self.n_local_heads, dtype=torch.float32), requires_grad=False
        )
        self.attn_sink.weight_loader = self.load_sink
        self.register_buffer("_padded_attn_sink", None, persistent=False)
        self.wq_a_wkv = _merged(
            config.hidden_size,
            [config.q_lora_rank, config.head_dim],
            torch.bfloat16,
            quant_config,
            add_prefix("wq_a_wkv", prefix),
        )
        self.q_norm = RMSNorm(config.q_lora_rank, eps=config.rms_norm_eps).to(
            dtype=torch.bfloat16
        )
        self.wq_b = _column(
            config.q_lora_rank,
            config.num_attention_heads * config.head_dim,
            torch.bfloat16,
            quant_config,
            add_prefix("wq_b", prefix),
            mapping,
        )
        self.kv_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps).to(
            dtype=torch.bfloat16
        )
        wo_a_input = config.num_attention_heads * config.head_dim // config.o_groups
        # True when wo_a.weight keeps the FP8 checkpoint's codes for a grouped
        # FP8 kernel, with the loaded scales in wo_a_scale_inv and that
        # kernel's layout of them in wo_a_scales; False when it holds BF16
        # weights. The fused inverse-RoPE quantizer takes 512-wide heads, 64
        # rotated. Decided here, not by the load: the sharded-state loader
        # copies a saved state dict into a freshly built model.
        self.wo_a_fp8 = (
            quant_config is not None
            and (config.head_dim, config.qk_rope_head_dim) == (512, 64)
            and has_grouped_fp8_projection(
                self.attn_sink.device, config.o_lora_rank, wo_a_input
            )
        )
        self.canonical_attention_weights = (
            self.wo_a_fp8
            and self.mapping.attn.head_tp_size == 1
            and self.mapping.attn.kvp_size == 1
            and has_canonical_fused_prefill(
                self.attn_sink.device, self.n_local_heads, self.n_local_groups
            )
        )
        self.canonical_decode = envs.TOKENSPEED_DSV41_ASCEND_DECODE_MEGA_ATTN.get()
        if self.canonical_decode and not self.canonical_attention_weights:
            raise ValueError(
                "Ascend V4.1 MegaAttn decode requires canonical FP8 projection weights, "
                "supported head geometry, head TP=1, and KV parallelism=1"
            )
        if (
            envs.TOKENSPEED_DSV41_ASCEND_DECODE_FUSED_OUTPUT.get()
            and not self.canonical_decode
        ):
            raise ValueError(
                "Ascend fused output projection requires V4.1 MegaAttn decode"
            )
        self.wo_a = _column(
            wo_a_input,
            config.o_groups * config.o_lora_rank,
            torch.float8_e4m3fn if self.wo_a_fp8 else torch.bfloat16,
            None,
            add_prefix("wo_a", prefix),
            mapping,
        )
        # Zeros decode to finite scales for dummy weights.
        self.register_buffer(
            "wo_a_scale_inv",
            (
                torch.zeros(
                    self.wo_a.weight.shape[0],
                    wo_a_input // 32,
                    dtype=torch.uint8,
                )
                if self.wo_a_fp8
                else None
            ),
        )
        self.register_buffer("wo_a_scales", None, persistent=False)
        # CDNA4 decode: an E4M3 copy of the BF16 wo_a (exact for an FP8
        # checkpoint) and its UE8M0 scales, for the grouped MXFP8 kernel; set
        # by prepare_output_projections when a kernel serves it.
        self.register_buffer("wo_a_decode_weight", None, persistent=False)
        self.register_buffer("wo_a_decode_scales", None, persistent=False)
        # Decided by the first prepare_output_projections once wo_a runs in
        # FP8: True when wo_b reads wo_a's FP8 output through an FP8 kernel,
        # with wo_b_scales derived from its loaded scales; False keeps wo_b's
        # own method.
        self.wo_b_fp8: bool | None = None
        self.register_buffer("wo_b_scales", None, persistent=False)
        # Only the checkpoint loaders write unpermuted codes. Sharded state
        # and load_state_dict already supply the runtime layout.
        self._q_needs_permutation = False
        self._wo_a_needs_permutation = False
        if self.wo_a_fp8 and isinstance(
            self.wq_b.quant_method, _ReferenceFp8LinearMethod
        ):
            self.wq_b.weight._weight_loader = partial(
                self._load_query_codes, self.wq_b.weight.weight_loader
            )
        self.register_buffer("fused_q_weight", None, persistent=False)
        self.register_buffer("fused_q_scales", None, persistent=False)
        # DeepGEMM's scales for fused_q_weight; None when no kernel serves it.
        self.register_buffer("fused_q_projection_scales", None, persistent=False)
        self.register_buffer("fused_joint_q_weight", None, persistent=False)
        self.register_buffer("fused_joint_q_scales", None, persistent=False)
        self.register_buffer("fused_wo_a_weight", None, persistent=False)
        self.register_buffer("fused_wo_a_scales", None, persistent=False)
        self.register_buffer("fused_wkv_weights_proj", None, persistent=False)
        self.wo_b = RowParallelLinear(
            input_size=config.o_groups * config.o_lora_rank,
            output_size=config.hidden_size,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=False,
            params_dtype=torch.bfloat16,
            reduce_results=False,
            quant_config=quant_config,
            prefix=add_prefix("wo_b", prefix),
            tp_rank=mapping.attn.head_tp_rank,
            tp_size=mapping.attn.head_tp_size,
            tp_group=mapping.attn.head_tp_group,
            use_presharded_weights=False,
            override_kernel_name=None,
            interleave_linear_and_gate=False,
        )
        self.compressor = (
            DeepseekV41Compressor(config, layer_id, add_prefix("compressor", prefix))
            if self.is_kv_source
            else None
        )
        self.indexer = (
            DeepseekV41Indexer(
                config,
                mapping,
                self.is_kv_source,
                quant_config,
                add_prefix("indexer", prefix),
            )
            if self.is_index_source
            else None
        )
        self.register_buffer("joint_compressor_weight", None, persistent=False)
        self.register_buffer("joint_q_weight", None, persistent=False)
        self.register_buffer("joint_q_scales", None, persistent=False)
        self.rotary_emb = DeepseekV41RotaryEmbedding(config, self.compress_ratio)
        # Kernels chosen once the loaded weights are final, so the per-call
        # dispatch skips the registry; None selects at the call.
        self._q_norm_quant_plan: KernelPlan | None = None
        self._wo_a_grouped_plan: KernelPlan | None = None
        self._wo_a_grouped_fp8_plan: KernelPlan | None = None
        self._wo_b_fp8_plan: KernelPlan | None = None
        self._fused_output_plan: KernelPlan | None = None
        self._fused_q_fp8_plan: KernelPlan | None = None
        self._fused_joint_q_fp8_plan: KernelPlan | None = None
        # Per-forward decode event sink populated by DeepseekV41Model.forward
        # on the candidate-source layer so block extraction can finish
        # asynchronously on aux_stream after releasing main for core attention.
        self._deferred_candidate_events: list[torch.cuda.Event] | None = None

    def prepare_joint_query(self):
        """Main and index Q consume the same normalized latent on unpartitioned rows."""
        if (
            self.mapping.attn.head_tp_size != 1
            or self.indexer is None
            or not all(
                isinstance(method, _ReferenceFp8LinearMethod)
                and method.projection_weight_scales is not None
                and method.projection_weight_scales.dtype == torch.int16
                for method in (self.wq_b.quant_method, self.indexer.wq_b.quant_method)
            )
        ):
            if self.joint_q_weight is not None:
                # A graph may still reference the prepared operand at its old address.
                raise ValueError("V4.1 joint Q projection layout changed after loading")
            return
        main, index = self.wq_b, self.indexer.wq_b
        self.joint_q_weight = _join_projection_rows(
            main.weight, index.weight, self.joint_q_weight
        )
        self.joint_q_scales = _pack_query_weight_scales(
            [main.weight_scale_inv, index.weight_scale_inv], self.joint_q_scales
        )

    def prepare_joint_compressor(self) -> None:
        """Fuse ratio-2 compressor.wkv_wgate and indexer.weights_proj rows."""
        if (
            self.indexer is None
            or self.compressor is None
            or self.compressor.ratio != 2
            or not isinstance(
                self.compressor.wkv_wgate.quant_method, UnquantizedLinearMethod
            )
            or not isinstance(
                self.indexer.weights_proj.quant_method, UnquantizedLinearMethod
            )
            or self.compressor.wkv_wgate.bias is not None
            or self.indexer.weights_proj.bias is not None
        ):
            return
        if self.joint_q_weight is None and not (
            self.compressor.wkv_wgate.weight.is_cuda
            and current_platform().is_blackwell
            and global_server_args_dict["numerics"] not in BITWISE_ENVELOPES
        ):
            return
        main = self.compressor.wkv_wgate.weight
        index = self.indexer.weights_proj.weight
        if (
            main.device != index.device
            or main.dtype != index.dtype
            or main.shape[1] != index.shape[1]
            or (main.shape[0] + index.shape[0]) % 32
            or main.shape[1] % 64
        ):
            return
        if self.joint_compressor_weight is not None and (
            self.joint_compressor_weight.shape
            != (main.shape[0] + index.shape[0], main.shape[1])
            or self.joint_compressor_weight.dtype != main.dtype
            or self.joint_compressor_weight.device != main.device
        ):
            raise ValueError("V4.1 joint compressor weight changed layout")
        self.joint_compressor_weight = _join_projection_rows(
            main, index, self.joint_compressor_weight
        )

    def _project_joint_compressor(self, hidden_states):
        projected = dsv4_linear_fp32(
            hidden_states.contiguous(),
            self.joint_compressor_weight,
            override=None,
            solution=None,
        )
        # Pooling consumes FP32; index head weights follow the BF16 linear contract.
        compressor, weights = projected.split(
            (
                self.compressor.wkv_wgate.weight.shape[0],
                self.indexer.weights_proj.weight.shape[0],
            ),
            dim=-1,
        )
        return compressor, weights.bfloat16()

    def _project_joint_query(self, latent, block_scale=None):
        if block_scale is None:
            codes, scales = quantize_grouped_fp8_projection_input(latent.unsqueeze(1))
            codes, scales = codes.squeeze(1), scales.squeeze(1)
        else:
            codes, scales = latent, block_scale.view(torch.int16)
        output = fp8_projection(
            codes,
            scales,
            self.joint_q_weight,
            self.joint_q_scales.view(torch.int16),
            None,
        )
        return output.split(
            (self.wq_b.weight.shape[0], self.indexer.wq_b.weight.shape[0]), dim=-1
        )

    def load_sink(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        start = self.mapping.attn.head_tp_rank * self.n_local_heads
        default_weight_loader(param, loaded_weight[start : start + self.n_local_heads])
        if self._padded_attn_sink is not None:
            self._padded_attn_sink[: self.n_local_heads].copy_(param)

    @torch.no_grad()
    def prepare_output_projections(self) -> None:
        """Derive the FP8 kernels' wo_a and wo_b scales from the loaded ones.

        Call once the loaded weights are final; later calls refresh the scales
        in place, so captured graphs keep reading the same buffers. Also plans
        Q's latent norm-quantize and the FP8 output projections.
        """
        if (
            self.wq_b.weight.is_cuda
            and isinstance(self.wq_b.quant_method, _ReferenceFp8LinearMethod)
            and (
                current_platform().is_nvidia
                or current_platform().is_cdna4
                or current_platform().is_cdna5
            )
        ):
            # The attention quantizes Q's BF16 latent rows through Triton.
            self._q_norm_quant_plan = plan_rmsnorm_quantize_fp8_group32(
                torch.bfloat16, solution="triton"
            )
        if not self.wo_a_fp8:
            if self.wo_a.weight.is_cuda and current_platform().is_cdna4:
                self._prepare_wo_a_decode_weight()
            return
        prepared = prepare_grouped_fp8_projection(
            self.wo_a.weight, self.wo_a_scale_inv, self.n_local_groups
        )
        if prepared is None:
            raise RuntimeError("No grouped FP8 kernel serves the FP8 wo_a weights")
        self.wo_a_scales = _refresh_output_projection_scales(prepared, self.wo_a_scales)
        self._wo_a_grouped_plan = plan_fp8_projection(
            mode="grouped_fp8_projection",
            output_dim=self.o_lora_rank,
            input_dim=self.wo_a.weight.shape[1],
            device=self.wo_a.weight.device,
            scale_dtype=self.wo_a_scales.dtype,
        )
        if self.wo_b_fp8 is False:
            return
        prepared = None
        # FP8 output packs four scales per 128 columns of each wo_a group.
        if (
            self.o_lora_rank % 128 == 0
            and isinstance(self.wo_b.quant_method, _ReferenceFp8LinearMethod)
            and self.wo_b.weight.dtype == torch.float8_e4m3fn
            and self.wo_b.weight_scale_inv.dtype == torch.uint8
        ):
            prepared = prepare_fp8_projection(
                self.wo_b.weight,
                self.wo_b.weight_scale_inv,
                upstream_scales=self.wo_a_scales,
            )
        if self.wo_b_fp8 is None:
            self.wo_b_fp8 = prepared is not None
        if envs.TOKENSPEED_DSV41_ASCEND_DECODE_FUSED_OUTPUT.get() and not self.wo_b_fp8:
            raise ValueError(
                "Ascend fused output projection requires FP8 wo_b weights and scales"
            )
        if self.wo_b_fp8:
            self.wo_b_scales = _refresh_output_projection_scales(
                prepared, self.wo_b_scales
            )
            self._wo_a_grouped_fp8_plan = plan_fp8_projection(
                mode="grouped_fp8_projection_fp8",
                output_dim=self.o_lora_rank,
                input_dim=self.wo_a.weight.shape[1],
                device=self.wo_a.weight.device,
                scale_dtype=self.wo_a_scales.dtype,
            )
            self._wo_b_fp8_plan = plan_fp8_projection(
                mode="fp8_projection",
                output_dim=self.wo_b.weight.shape[0],
                input_dim=self.wo_b.weight.shape[1],
                device=self.wo_b.weight.device,
                scale_dtype=self.wo_b_scales.dtype,
            )
            if (
                self.canonical_decode
                and envs.TOKENSPEED_DSV41_ASCEND_DECODE_FUSED_OUTPUT.get()
            ):
                self._fused_output_plan = plan_grouped_fp8_output_projection(
                    self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1),
                    self.wo_b.weight,
                )

    def _prepare_wo_a_decode_weight(self) -> None:
        prepared = prepare_grouped_mxfp8_projection(
            self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
        )
        if prepared is None:
            if self.wo_a_decode_weight is not None:
                # A graph may still read the FP8 copy at its old address.
                raise ValueError("V4.1 wo_a decode weight is no longer exact FP8")
            return
        weight, scales = prepared
        if self.wo_a_decode_weight is None:
            self.wo_a_decode_weight, self.wo_a_decode_scales = weight, scales
        else:
            self.wo_a_decode_weight.copy_(weight)
            self.wo_a_decode_scales.copy_(scales)

    def warmup_output_projections(self, max_tokens: int) -> None:
        """Compile the FP8 wo_a/wo_b kernels for every count up to max_tokens."""
        scales = self.fused_wo_a_scales
        warmup_fp8_projections(
            self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1),
            self.wo_a_scales if scales is None else scales,
            self.wo_b.weight if self.wo_b_fp8 else None,
            self.wo_b_scales if self.wo_b_fp8 else None,
            max_tokens,
        )
        if (
            self._fused_output_plan is not None
            and self.fused_wo_a_weight is not None
            and self.fused_wo_a_scales is not None
            and self.wo_b_fp8
            and self.wo_b_scales is not None
            and self.wo_b_scales.dtype == torch.int32
        ):
            warmup_grouped_fp8_output_projection(
                self.fused_wo_a_weight,
                self.fused_wo_a_scales,
                self.wo_b.weight,
                self.wo_b_scales,
                max_tokens,
                plan=self._fused_output_plan,
            )

    @torch.no_grad()
    def prepare_wkv_weights_proj(self) -> None:
        """Prepare or refresh fused BF16 weights for ratio-1 KV + indexer.

        Ratio-1 compressor.wkv and indexer.weights_proj read the same BF16
        hidden_states without quantization scales; fusing them removes one
        hidden_states read and one tiny BF16 GEMM launch. Derived weights stay
        persistent=False and refresh in place across sharded-state loads.
        """
        if (
            self.compressor is None
            or self.compressor.ratio != 1
            or self.indexer is None
            or not isinstance(self.compressor.wkv.quant_method, UnquantizedLinearMethod)
            or not isinstance(
                self.indexer.weights_proj.quant_method, UnquantizedLinearMethod
            )
            or self.compressor.wkv.bias is not None
            or self.indexer.weights_proj.bias is not None
        ):
            return
        wkv_w = self.compressor.wkv.weight
        wp_w = self.indexer.weights_proj.weight
        if (
            wkv_w.device != wp_w.device
            or wkv_w.dtype != wp_w.dtype
            or wkv_w.shape[1] != wp_w.shape[1]
        ):
            raise ValueError(
                "V4.1 ratio-1 compressor.wkv and indexer.weights_proj weights "
                "must share device, dtype, and input dimension"
            )
        total_rows = wkv_w.shape[0] + wp_w.shape[0]
        # FlashInfer CuTe RMSNorm requires 8-element row-stride alignment.
        padded_rows = ((total_rows + 7) // 8) * 8
        fused = wkv_w.new_zeros((padded_rows, wkv_w.shape[1]))
        fused[: wkv_w.shape[0]].copy_(wkv_w.detach())
        fused[wkv_w.shape[0] : total_rows].copy_(wp_w.detach())
        if self.fused_wkv_weights_proj is None:
            self.fused_wkv_weights_proj = fused
        elif (
            self.fused_wkv_weights_proj.shape != fused.shape
            or self.fused_wkv_weights_proj.dtype != fused.dtype
            or self.fused_wkv_weights_proj.device != fused.device
        ):
            raise ValueError("V4.1 fused wkv/weights_proj weight changed layout")
        else:
            self.fused_wkv_weights_proj.copy_(fused)

    def _project_ratio1_wkv_and_weights(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project ratio-1 KV latent and indexer weights in one GEMM."""
        if hidden_states.shape[0] == 0:
            return (
                hidden_states.new_empty((0, self.compressor.norm.weight.numel())),
                hidden_states.new_empty((0, self.indexer.n_local_heads)),
            )
        wkv_dim = self.compressor.norm.weight.numel()
        heads = self.indexer.n_local_heads
        fused = F.linear(hidden_states, self.fused_wkv_weights_proj)
        projected = fused[:, :wkv_dim]
        weights = fused[:, wkv_dim : wkv_dim + heads]
        return self.compressor.norm_ratio1(projected), weights

    def _load_query_codes(self, loader, *args, **kwargs):
        result = loader(*args, **kwargs)
        self._q_needs_permutation = True
        return result

    def load_wo_a_fp8(self, weight: torch.Tensor, scale: torch.Tensor) -> None:
        """Load this rank's FP8 codes and expanded per-32 checkpoint scales."""
        self.wo_a.weight.copy_(weight)
        self.wo_a_scale_inv.copy_(scale)
        self._wo_a_needs_permutation = True

    @torch.no_grad()
    def prepare_fused_decode(self) -> None:
        """Permute checkpoint projections once and refresh the derived scales.

        The grouped output and main Q parameters back every fused forward.
        Joint Q also includes the indexer's rows after the main projection.
        """
        self.prepare_wkv_weights_proj()
        if (
            self.wo_a_fp8 is not True
            or not isinstance(self.wq_b.quant_method, _ReferenceFp8LinearMethod)
            or not self.wq_b.weight.is_cuda
            or self.wq_b.weight.dtype != torch.float8_e4m3fn
            or self.wq_b.weight.shape[1] % 128
            or self.mapping.attn.head_tp_size != 1
            or self.mapping.attn.kvp_size != 1
            or self.shards_queries
            or self.n_local_heads not in (64, 128)
            or self.n_local_heads != 8 * self.n_local_groups
            or (self.head_dim, self.rotary_emb.dim) != (512, 64)
        ):
            return
        prepared = prepare_fused_decode_weights(
            self.wq_b.weight,
            self.wq_b.weight_scale_inv,
            self.wo_a.weight,
            self.wo_a_scales,
            self.n_local_heads,
            self.n_local_groups,
        )
        if prepared is None:
            return
        query, canonical_scales, output, output_scales = prepared
        query_scales = prepare_mxfp8_weight_scales(query, canonical_scales)
        if query_scales is None:
            return
        # Scales are always derived from checkpoint order, including for
        # runtime shards whose projection codes are already interleaved.
        if self._q_needs_permutation:
            self.wq_b.weight.copy_(query)
            self._q_needs_permutation = False
        self.fused_wo_a_weight = self.wo_a.weight.detach().view_as(output)
        if self._wo_a_needs_permutation:
            self.fused_wo_a_weight.copy_(output)
            self._wo_a_needs_permutation = False
        self.fused_wo_a_scales = _refresh(self.fused_wo_a_scales, output_scales)
        self.fused_q_scales = _refresh(self.fused_q_scales, query_scales)
        self.fused_q_projection_scales = _refresh(
            self.fused_q_projection_scales,
            prepare_fp8_projection(query, canonical_scales),
        )
        if self.fused_q_projection_scales is not None:
            self._fused_q_fp8_plan = plan_fp8_projection(
                mode="fp8_projection",
                output_dim=query.shape[0],
                input_dim=query.shape[1],
                device=query.device,
                scale_dtype=self.fused_q_projection_scales.dtype,
            )
        if (
            self.indexer is not None
            and isinstance(self.indexer.wq_b.quant_method, _ReferenceFp8LinearMethod)
            and self.fused_q_projection_scales is not None
            and self.fused_q_projection_scales.dtype == torch.int32
            and self.indexer.wq_b.weight.dtype == torch.float8_e4m3fn
            and self.indexer.wq_b.weight_scale_inv.dtype == torch.uint8
            and self.indexer.wq_b.weight.device == query.device
            and self.indexer.wq_b.weight.shape[1] == query.shape[1]
            and self.indexer.wq_b.bias is None
            and global_server_args_dict["numerics"] not in BITWISE_ENVELOPES
        ):
            idx = self.indexer.wq_b
            joined = self.fused_joint_q_weight
            if joined is None:
                joined = torch.cat((self.wq_b.weight, idx.weight))
            scales = torch.cat((canonical_scales, idx.weight_scale_inv))
            joint_scales = prepare_fp8_projection(joined, scales)
            if joint_scales is not None and joint_scales.dtype == torch.int32:
                self.fused_joint_q_weight = _join_projection_rows(
                    self.wq_b.weight, idx.weight, joined
                )
                self.fused_joint_q_scales = _refresh(
                    self.fused_joint_q_scales, joint_scales
                )
                self._fused_joint_q_fp8_plan = plan_fp8_projection(
                    mode="fp8_projection",
                    output_dim=joined.shape[0],
                    input_dim=joined.shape[1],
                    device=joined.device,
                    scale_dtype=joint_scales.dtype,
                )
        self.fused_q_weight = self.wq_b.weight.detach()
        if (
            self._fused_output_plan is None
            and not self.canonical_decode
            and self.wo_b_fp8
            and self.wo_b_scales is not None
            and self.wo_b_scales.dtype == torch.int32
            and global_server_args_dict["numerics"] not in BITWISE_ENVELOPES
        ):
            try:
                self._fused_output_plan = plan_grouped_fp8_output_projection(
                    self.fused_wo_a_weight, self.wo_b.weight
                )
            except NoKernelFoundError:
                pass

    def _kernel_attn_sink(self):
        if not self.attn_sink.is_cuda or self.n_kernel_heads == self.n_local_heads:
            return self.attn_sink
        if self._padded_attn_sink is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up attention sink before graph capture")
            self._padded_attn_sink = F.pad(
                self.attn_sink,
                (0, self.n_kernel_heads - self.n_local_heads),
                value=-float("inf"),
            )
        return self._padded_attn_sink

    def _write_global_kv(
        self,
        hidden_states,
        positions,
        requests,
        backend,
        mode,
        *,
        key_rows: QueryShardGather | None,
        precomputed_latent: torch.Tensor | None,
        stage=None,
        projected=None,
    ):
        if self.compressor is None:
            return
        if precomputed_latent is not None:
            if key_rows is not None:
                raise ValueError(
                    "V4.1 precomputed latent does not support query shards"
                )
            if projected is not None:
                raise ValueError(
                    "V4.1 _write_global_kv cannot take both precomputed_latent "
                    "and projected"
                )
            latent, row_positions, row_requests = (
                precomputed_latent,
                positions,
                requests,
            )
        else:
            latent, row_positions, row_requests = self.compressor(
                hidden_states,
                self.layer_id,
                positions,
                requests,
                backend,
                mode,
                key_rows=key_rows,
                pair_plan=stage.pairs if stage is not None else None,
                projected=projected,
            )
        key_rope_table = None
        if (
            latent.device.type == "npu"
            and current_platform().is_ascend_950
            and (mode.is_decode() or (mode.is_extend() and not mode.is_mixed()))
            and self.rotary_emb.dim == 64
            and latent.dtype == torch.bfloat16
            and backend.index_format == "index"
            and backend.global_format == "global"
        ):
            key_rope_table = self.rotary_emb.prepare_prefill_table(latent.device)
        index_k = (
            self.indexer.key(latent, row_positions, self.rotary_emb, key_rope_table)
            if key_rope_table is not None
            else self.indexer.key(latent, row_positions, self.rotary_emb)
        )
        main_rope_cache = key_rope_table
        if key_rope_table is not None:
            main_k = latent
        elif (
            latent.is_cuda
            and (current_platform().is_blackwell or current_platform().is_cdna4)
            and latent.dtype == torch.bfloat16
            and latent.shape[-1] == 512
            and self.rotary_emb.dim == 64
            and backend.global_format == "global"
        ):
            self.rotary_emb._prepare_cache(latent.device)
            main_k = latent
            main_rope_cache = self.rotary_emb.cos_sin_cache
        else:
            main_k = self.rotary_emb.apply_owned(latent, row_positions, False)
        if stage is not None:
            slots = (
                stage.pair_slots if self.compressor.ratio == 2 else stage.source_slots
            )
            backend.write_global_slots(
                self.layer_id,
                main_k,
                index_k,
                row_positions,
                slots[: hidden_states.shape[0]],
                main_rope_cache,
            )
            return
        backend.write_global(
            self.layer_id,
            main_k,
            index_k,
            row_positions,
            row_requests,
            mode,
            main_rope_cache=main_rope_cache,
        )

    def _q_scale_layout(
        self, keep_rows: torch.Tensor | None, fused_decode: bool
    ) -> str:
        """The group-32 scale layout every consumer of Q's latent rows reads.

        The indexer's Q up-projection shares these scales when it has one, so
        the layout has to serve both. DeepGEMM's packed words come first: they
        are what its projection reads, and the kernel writing them needs no
        separate repack. Narrowing selects rows of the scales, which only the
        canonical layout supports.
        """
        if keep_rows is not None:
            return "canonical"
        if fused_decode:
            # The fused path reads fused_q_weight in place of wq_b.
            layouts = {"canonical", "swizzled"}
            if self.fused_q_projection_scales is not None:
                layouts.add("packed")
            layouts = frozenset(layouts)
        else:
            layouts = fp8_activation_scale_layouts(self.wq_b)
        if self.indexer is not None:
            layouts &= fp8_activation_scale_layouts(self.indexer.wq_b)
        # Packed words cover whole 128-element spans of K.
        if "packed" in layouts and self.q_norm.weight.numel() % 128 == 0:
            return "packed"
        return "swizzled" if "swizzled" in layouts else "canonical"

    @property
    def indexer_reads_fp8(self) -> bool:
        """Whether the indexer projects its query from the q latent's codes.

        Whether the indexer, if any, projects its query from the q
        latent's group-32 E4M3 codes.
        """
        return self.indexer is None or isinstance(
            self.indexer.wq_b.quant_method, _ReferenceFp8LinearMethod
        )

    def reads_bf16_hidden_states(
        self,
        rows: V41RowPlan,
        ctx: ForwardContext,
        *,
        has_hidden_fp8: bool,
        decoder_view: V41DecoderView | None,
    ) -> bool:
        """Return whether forward reads BF16 hidden_states values.

        When False, forward only inspects ``hidden_states`` for shape, dtype,
        and device metadata while ``wq_a_wkv`` consumes ``hidden_fp8``.

        Args:
            rows: Layer row plan describing source/query/narrowing rows.
            ctx: Forward context with forward mode and attention backend.
            has_hidden_fp8: Whether ``hidden_fp8`` is supplied to forward.
            decoder_view: Optional replayed CED decoder view.

        Returns:
            True if any sublayer path reads BF16 ``hidden_states`` values.
        """
        return (
            not has_hidden_fp8
            or ctx.forward_mode is None
            or decoder_view is not None
            or rows.keep_rows is not None
            or self.indexer is not None
            or self.compressor is not None
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        reduce_output: bool,
        hidden_fp8: MXFP8Rows | None = None,
        decoder_view: V41DecoderView | None = None,
    ) -> torch.Tensor:
        """Return the attention output, reducing its TP partial when requested.

        hidden_fp8 optionally carries hidden_states already
        quantized for wq_a_wkv (group-32 E4M3 codes and UE8M0 scales).
        decoder_view is supplied for the replayed CED source whose global KV
        the encoder has already written.
        """
        backend = ctx.attn_backend
        if decoder_view is not None and backend.prefill_stage is None:
            return self._forward_split_prefill(
                positions,
                hidden_states,
                ctx,
                reduce_output,
                hidden_fp8,
                decoder_source=True,
            )
        if decoder_view is not None or (
            self.fused_q_weight is not None
            and isinstance(backend, DeepseekV41AttentionBackend)
            and backend.prefill_stage is not None
            and self.mapping.attn.tp_size == 1
            and hidden_states.is_cuda
            and hidden_states.shape[0] > 0
            and self.layer_id != self.ced_decoder_start
            and (self.compressor is None or self.compressor.ratio == 2)
        ):
            return self._forward_with_prefill_stage(
                positions, hidden_states, ctx, hidden_fp8
            )
        if self._splits_prefill_attention(ctx, hidden_states):
            return self._forward_split_prefill(
                positions,
                hidden_states,
                ctx,
                reduce_output,
                hidden_fp8,
                decoder_source=False,
            )

        # An unprepared CED source narrows between the stage graphs. Other
        # layers can hand their full FP8 output bucket to the next segment.
        handoff_codes = handoff_scales = None
        if (
            is_breakable_capture_active()
            and self.layer_id != self.ced_decoder_start
            and self.fused_q_weight is not None
            and ctx.forward_mode.is_extend_or_mixed()
        ):
            handoff_codes, handoff_scales = allocate_fp8_output(
                hidden_states.device,
                self.n_local_groups,
                hidden_states.shape[0],
                zeroed=False,
            )
        # A frozen MXFP8Rows lets the break borrow both tensors as weak views.
        out = self._attention(
            positions,
            hidden_states,
            ctx,
            reduce_output,
            hidden_fp8,
            handoff_codes=handoff_codes,
            handoff_scales=handoff_scales,
        )
        if out is not None:
            return out
        return self._project_fp8(
            handoff_codes,
            handoff_scales,
            self.fused_wo_a_weight,
            self.fused_wo_a_scales,
            None,
        )

    def _project_qkv(
        self,
        hidden: torch.Tensor,
        hidden_fp8: MXFP8Rows | None,
    ) -> torch.Tensor:
        if hidden.shape[0] == 0:
            return hidden.new_empty((0, self.q_norm.weight.numel() + self.head_dim))
        qkv, _ = self.wq_a_wkv(
            hidden if hidden_fp8 is None else hidden_fp8.codes,
            block_scale=None if hidden_fp8 is None else hidden_fp8.scales,
            output_dtype=None if hidden_fp8 is None else hidden.dtype,
        )
        return qkv

    def _project_fused_q(
        self,
        q_input: torch.Tensor,
        q_scale: torch.Tensor | None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        if q_scale is not None and q_scale.dtype == torch.int32:
            return fp8_projection(
                q_input,
                q_scale,
                self.fused_q_weight,
                self.fused_q_projection_scales,
                None,
                plan=self._fused_q_fp8_plan,
            )
        return mm(
            q_input,
            self.fused_q_weight,
            A_scales=q_scale,
            B_scales=self.fused_q_scales,
            out_dtype=out_dtype,
            quant="mxfp8",
            block_size=[1, 32],
            prepacked_scales=True,
        )

    def _prefill_queries(self, qkv, indexer: DeepseekV41Indexer | None):
        qr, swa = qkv.split((self.q_norm.weight.numel(), self.head_dim), dim=-1)
        need_normalized = indexer is not None and not isinstance(
            indexer.wq_b.quant_method, _ReferenceFp8LinearMethod
        )
        qr, codes, scales = rmsnorm_quantize_fp8_group32(
            qr,
            self.q_norm.weight,
            self.q_norm.variance_epsilon,
            scale_layout=self._q_scale_layout(None, True),
            return_normalized=need_normalized,
            override=None,
            solution="triton",
            plan=self._q_norm_quant_plan,
        )
        out_dtype = self.q_norm.weight.dtype if qr is None else qr.dtype
        q = self._project_fused_q(codes, scales, out_dtype).unflatten(
            -1, (self.n_local_heads, self.head_dim)
        )
        index_q = None
        if indexer is not None:
            quantized = isinstance(indexer.wq_b.quant_method, _ReferenceFp8LinearMethod)
            index_q, _ = indexer.wq_b(
                codes if quantized else qr,
                block_scale=scales if quantized else None,
                output_dtype=out_dtype if quantized else None,
            )
        return q, index_q, swa

    def _forward_with_prefill_stage(self, positions, hidden, ctx, hidden_fp8):
        """Run the staged attention. The replayed source already has its global KV."""
        backend = ctx.attn_backend
        decoder = self.layer_id >= self.ced_decoder_start
        capturing = is_breakable_capture_active()
        indexer = self.indexer
        # A captured bucket must also serve longer histories than its dummy batch.
        if (
            indexer is not None
            and ctx.forward_mode.is_extend()
            and not (capturing or ctx.is_prefill_graph_dummy)
        ):
            meta = (
                backend.decoder_view().metadata
                if decoder
                else backend.query_metadata(ctx.forward_mode)
            )
            if not backend.indexer_needs_scores(
                self.layer_id, meta.positions, meta.request_indices, ctx.forward_mode
            ):
                indexer = None
        write_kv = self.is_kv_source and self.layer_id != self.ced_decoder_start
        self.rotary_emb._prepare_cache(hidden.device)
        aux = self.stream_fork.aux_stream
        overlap = (
            (indexer is not None or write_kv)
            and 0 < hidden.shape[0] <= (384 if self.compressor else 16)
            and aux is not None
            and aux.device == hidden.device
        )
        if overlap:
            hidden.record_stream(aux)
        with self.stream_fork.scope(enable=overlap, overlap=True) as fork:
            with fork.branch():
                weights = None
                if (
                    self.joint_compressor_weight is not None
                    and indexer is not None
                    and write_kv
                    and hidden.shape[0] > 0
                ):
                    compressor_projection, weights = self._project_joint_compressor(
                        hidden
                    )
                    self.write_prefill_kv(hidden, ctx, projected=compressor_projection)
                else:
                    if indexer is not None:
                        weights, _ = indexer.weights_proj(
                            hidden, block_scale=None, output_dtype=None
                        )
                    if write_kv:
                        self.write_prefill_kv(hidden, ctx)
            q, index_q, swa = self._prefill_queries(
                self._project_qkv(hidden, hidden_fp8), indexer
            )

        rope = self.rotary_emb.cos_sin_cache
        if indexer is not None:
            if overlap:
                weights.record_stream(torch.cuda.current_stream())
            # prepare_index_query takes the deferred query: on gfx950 it packs
            # it for the scorer.
            index_q, weights = indexer.query_from_projections(
                index_q, weights, positions, self.rotary_emb, True
            )
            index_q, weights = backend.prepare_index_query(
                self.layer_id, index_q, weights
            )
        current = backend.publish_prefill_swa(
            self.layer_id, swa, rope, self.kv_norm, decoder=decoder
        )
        handoff = (None, None)
        if capturing:
            handoff = allocate_fp8_output(
                q.device, self.n_local_groups, q.shape[0], zeroed=False
            )
        out = backend.forward_live_queries(
            ctx,
            q,
            index_q,
            weights,
            current,
            rope,
            self._kernel_attn_sink(),
            *handoff,
            layer_id=self.layer_id,
            decoder=decoder,
            softmax_scale=self.head_dim**-0.5,
            groups=self.n_local_groups,
        )
        codes, scales = handoff if out is None else out
        return self._project_fp8(
            codes, scales, self.fused_wo_a_weight, self.fused_wo_a_scales, None
        )

    def _splits_prefill_attention(self, ctx: ForwardContext, hidden) -> bool:
        """Whether to split prefill around this layer's attention core.

        Without the fused prefill stage (for example under attention TP
        above 1), the whole attention would otherwise run as one eager break.
        """
        return (
            is_breakable_capture_active()
            and ctx.forward_mode.is_extend_or_mixed()
            and ctx.query_shard is None
            and self.layer_id != self.ced_decoder_start
            and hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and hidden.shape[0] > 0
            and self.split_prefill_supported(ctx.attn_backend)
        )

    def split_prefill_supported(self, backend: attention_base.AttentionBackend) -> bool:
        """Whether _forward_split_prefill serves this layer on ``backend``."""
        platform = current_platform()
        return (
            self.fused_q_weight is None
            and self.mapping.attn.kvp_size == 1
            and isinstance(backend, DeepseekV41AttentionBackend)
            and len(backend.spec.attention_query_group) == 1
            and (self.head_dim, self.rotary_emb.dim) == (512, 64)
            and (platform.is_cdna4 or platform.is_cdna5)
            and isinstance(self.wq_b.quant_method, _ReferenceFp8LinearMethod)
        )

    def _forward_split_prefill(
        self,
        positions,
        hidden,
        ctx,
        reduce_output,
        hidden_fp8,
        decoder_source,
    ):
        """Capture token-local projections around an eager attention core.

        ``decoder_source`` runs the CED source on the decoder's retained rows;
        the encoder already wrote its global KV.
        """
        qkv = self._project_qkv(hidden, hidden_fp8)
        qr, swa = qkv.split((self.q_norm.weight.numel(), self.head_dim), dim=-1)
        indexer = self.indexer
        index_fp8 = indexer is not None and isinstance(
            indexer.wq_b.quant_method, _ReferenceFp8LinearMethod
        )
        qr, q_input, q_scale = rmsnorm_quantize_fp8_group32(
            qr,
            self.q_norm.weight,
            self.q_norm.variance_epsilon,
            scale_layout=self._q_scale_layout(None, False),
            return_normalized=indexer is not None and not index_fp8,
            override=None,
            solution="triton",
            plan=self._q_norm_quant_plan,
        )
        out_dtype = self.q_norm.weight.dtype if qr is None else qr.dtype
        q, _ = self.wq_b(q_input, block_scale=q_scale, output_dtype=out_dtype)
        self.rotary_emb._prepare_cache(hidden.device)
        q = self.rotary_emb.apply_owned(
            q.unflatten(-1, (self.n_local_heads, self.head_dim)), positions, False
        )
        index_q = index_weights = None
        if indexer is not None:
            # A captured bucket also serves histories that need the scores.
            index_q, index_weights = indexer(
                hidden,
                q_input if index_fp8 else qr,
                q_scale if index_fp8 else None,
                positions,
                self.rotary_emb,
                precomputed_weights=None,
                defer_rope=False,
            )
        out = self._prefill_attention_core(
            hidden, q, swa, index_q, index_weights, ctx, decoder_source
        )
        return self._project_output(
            out, positions, reduce_output, target=self._output_target(out.shape[0], out)
        )

    @break_point
    def _write_source_kv(self, hidden, ctx):
        """Write the CED source's global KV for every live encoder row."""
        backend, mode = ctx.attn_backend, ctx.forward_mode
        meta = backend.query_metadata(mode)
        live = meta.positions.numel()
        if mode.is_idle() or live == 0:
            return
        self._write_global_kv(
            hidden[:live],
            meta.positions,
            meta.request_indices,
            backend,
            mode,
            key_rows=None,
            precomputed_latent=None,
        )

    @break_point
    def _prefill_attention_core(
        self, hidden, q, swa, index_q, index_weights, ctx, decoder_source
    ):
        """Select and attend for the live rows.

        Writes their global KV first unless ``decoder_source`` is set; the
        decoder-run CED source reuses the KV the encoder wrote.
        """
        backend, mode = ctx.attn_backend, ctx.forward_mode
        meta = (
            backend.decoder_view().metadata
            if decoder_source
            else _row_plan(self.layer_id, self.ced_decoder_start, ctx).source
        )
        positions, requests = meta.positions, meta.request_indices
        live = positions.numel()
        hidden, q, swa, index_q, index_weights = slice_to_real_tokens(
            live, hidden, q, swa, index_q, index_weights
        )
        if mode.is_idle() or live == 0:
            return q[:0]
        if not decoder_source:
            self._write_global_kv(
                hidden,
                positions,
                requests,
                backend,
                mode,
                key_rows=None,
                precomputed_latent=None,
            )
        if index_q is not None and not backend.indexer_needs_scores(
            self.layer_id, positions, requests, mode
        ):
            index_q = index_weights = None
        out = backend.forward_v41(
            q,
            swa,
            layer_id=self.layer_id,
            positions=positions,
            request_indices=requests,
            forward_mode=mode,
            index_q=index_q,
            index_weights=index_weights,
            attn_sink=self._kernel_attn_sink(),
            softmax_scale=self.head_dim**-0.5,
            index_process_group=None,
            swa_rope_cache=self.rotary_emb.cos_sin_cache,
            swa_norm_weight=self.kv_norm.weight,
            swa_norm_eps=self.kv_norm.variance_epsilon,
            out_rope_cache=self._out_rope_cache(q),
            fused_decode_groups=None,
            key_rows=None,
        )
        return out[:, : self.n_local_heads].contiguous()

    def _out_rope_cache(self, q):
        # CDNA4/5 rotate the attention output back inside the attention kernel.
        platform = current_platform()
        if q.is_cuda and (platform.is_cdna4 or platform.is_cdna5):
            self.rotary_emb._prepare_cache(q.device)
            return self.rotary_emb.inverse_cos_sin_cache
        return None

    def _output_target(self, rows, like):
        if self.mapping.attn.head_tp_size == 1:
            return None
        return _all_reduce_output(
            (rows, self.wo_b.output_size), like, self.mapping.attn.head_tp_group
        )

    def _project_output_mxfp8(self, codes, scales, reduce_output):
        """Project MXFP8 attention rows through the FP8 copy of wo_a and wo_b.

        ``codes`` is E4M3 [T, heads, 512] and ``scales`` its UE8M0 [T, heads
        * 16]; only the first local heads project.
        """
        rows = codes.shape[0]
        target = self._output_target(rows, self.wo_a.weight)
        codes, scales = grouped_mxfp8_projection_quantize_fp8(
            codes[:, : self.n_local_heads].reshape(rows, self.n_local_groups, -1),
            scales[:, : self.n_local_heads * self.head_dim // 32],
            self.wo_a_decode_weight,
            self.wo_a_decode_scales,
        )
        out, _ = self.wo_b(codes, scale=scales, out=target)
        if self.mapping.attn.head_tp_size > 1 and reduce_output:
            out = all_reduce(
                out,
                group=self.mapping.attn.head_tp_group,
                backend=None,
                op=torch.distributed.ReduceOp.SUM,
            )
        return out

    def _project_output(
        self,
        out: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        reduce_output: bool,
        *,
        target: torch.Tensor | None,
    ) -> torch.Tensor:
        """Project BF16 heads or canonical grouped FP8 codes and scales."""
        weight = self.wo_a.weight.reshape(self.n_local_groups, self.o_lora_rank, -1)
        method = self.wo_b.quant_method
        if self.wo_a_fp8:
            codes, scales = (
                out
                if isinstance(out, tuple)
                else self.rotary_emb.inverse_quantize_grouped(
                    out[:, : self.n_local_heads], positions, self.n_local_groups
                )
            )
            out = self._project_fp8(codes, scales, weight, self.wo_a_scales, target)
        else:
            out = out[:, : self.n_local_heads]
            if self._out_rope_cache(out) is None:
                out = self.rotary_emb.apply_owned(out, positions, True)
            grouped = out.reshape(out.shape[0], self.n_local_groups, -1)
            if (
                grouped.is_cuda
                and (current_platform().is_cdna4 or current_platform().is_cdna5)
                and isinstance(method, _ReferenceFp8LinearMethod)
                and method.prepared_weight_scales is None
            ):
                # wo_b's group-32 activation quantization runs in wo_a's epilogue.
                codes, scales = grouped_bf16_projection_quantize_fp8(grouped, weight)
                out, _ = self.wo_b(codes, scale=scales, out=target)
            else:
                out = grouped_bf16_projection(grouped, weight, None, None).flatten(1)
                out, _ = self.wo_b(out, scale=None, out=target)
        if self.mapping.attn.head_tp_size > 1 and reduce_output:
            out = all_reduce(
                out,
                group=self.mapping.attn.head_tp_group,
                backend=None,
                op=torch.distributed.ReduceOp.SUM,
            )
        return out

    def write_prefill_kv(self, hidden, ctx, *, projected: torch.Tensor | None = None):
        """Publish live global and index K for the CED source.

        Uses the encoder stage's write slots, or the source-KV break when no
        fused stage exists (attention TP).

        Args:
            hidden: Normalized attention input ``[T, hidden_size]``.
            ctx: Current forward context.
            projected: Optional precomputed ratio-2 compressor projection
                ``[T, 1024]`` from ``_project_joint_compressor``.
        """
        stage = ctx.attn_backend.prefill_stage
        if stage is None:
            if projected is not None:
                raise ValueError(
                    "V4.1 write_prefill_kv projected requires a prefill stage"
                )
            self._write_source_kv(hidden, ctx)
            return
        self._write_global_kv(
            hidden,
            stage.positions[: hidden.shape[0]],
            None,
            ctx.attn_backend,
            ctx.forward_mode,
            key_rows=None,
            precomputed_latent=None,
            stage=stage,
            projected=projected,
        )

    @break_point
    def _attention(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        reduce_output: bool,
        hidden_fp8: MXFP8Rows | None,
        *,
        handoff_codes: torch.Tensor | None,
        handoff_scales: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Write the FP8 graph inputs when supplied, otherwise finish the projection."""
        backend, mode = ctx.attn_backend, ctx.forward_mode
        if mode is None:
            raise ValueError("V4.1 attention requires an explicit forward mode")
        if handoff_codes is not None and mode.is_idle():
            # The following graph segment projects the entire bucket, including
            # on a rank whose live forward contributes no attention rows.
            scrub_padding_tail(0, handoff_codes, handoff_scales)
            return None
        rows = _row_plan(self.layer_id, self.ced_decoder_start, ctx)
        meta = rows.source
        source_gather = (
            QueryShardGather(rows.source_shard, self.mapping.attn.qcp_group)
            if rows.source_shard is not None
            else None
        )
        query_gather = (
            QueryShardGather(rows.query_shard, self.mapping.attn.qcp_group)
            if rows.query_shard is not None
            else None
        )
        # The projection layout is fixed at load time across all forward modes.
        fused_decode = self.fused_q_weight is not None
        if source_gather is not None and (
            source_gather.plan.size != len(source_gather.group)
            or self.mapping.attn.head_tp_size != 1
        ):
            raise ValueError(
                "V4.1 model QCP requires matching query ranks and replicated heads"
            )
        source_positions, source_requests = meta.positions, meta.request_indices
        source_count = (
            rows.source_shard.local_rows
            if rows.source_shard is not None
            else source_positions.numel()
        )
        # Prefill buckets pad token-local compute; cache writes and selection
        # must use only the live rows, including the decode suffix of a mixed batch.
        if current_forward_ctx() is not None:
            positions, hidden_states = slice_to_real_tokens(
                source_count, positions, hidden_states
            )
            if hidden_fp8 is not None:
                hidden_fp8 = hidden_fp8.leading(source_count)
        if (
            positions.shape != (source_count,)
            or positions.numel() != hidden_states.shape[0]
        ):
            raise ValueError("V4.1 hidden rows and backend query metadata disagree")
        empty_local = (
            source_count == 0 and source_gather is None and not self.mapping.attn.has_tp
        )
        # Backend positions carry -1 for padding; request indices are batch rows.
        positions, requests = source_positions, source_requests
        if rows.source_shard is not None:
            positions = positions[rows.source_shard.local_row_ids]
            requests = requests[rows.source_shard.local_row_ids]
        cache_only = (
            rows.keep_rows is not None
            and rows.keep_rows.numel() == 0
            and (rows.query_shard is None or rows.query_shard.total_rows == 0)
        )
        if cache_only or empty_local:
            if cache_only and not empty_local:
                self._write_global_kv(
                    hidden_states,
                    source_positions,
                    source_requests,
                    backend,
                    mode,
                    key_rows=source_gather,
                    precomputed_latent=None,
                )
            if handoff_codes is not None:
                scrub_padding_tail(0, handoff_codes, handoff_scales)
                return None
            return hidden_states[:0]
        # Ascend fused attention uses canonical Q and output weights for both
        # the prefill workspace and the V4.1 FP8/FP4 decode cache.
        canonical_attention = (
            self.canonical_attention_weights
            and ctx.query_shard is None
            and (
                (mode.is_extend() and backend.supports_fused_prefill)
                or (
                    mode.is_decode()
                    and self.canonical_decode
                    and backend.supports_canonical_fused_decode
                )
            )
        )
        if self.canonical_decode and mode.is_decode() and not canonical_attention:
            raise ValueError(
                "Ascend V4.1 MegaAttn decode requires unsharded queries, "
                "page-planar SWA MXFP8 and compressed NVFP4 KV"
            )
        fused_output = fused_decode or canonical_attention
        index_q, index_weights, index_group, prepared = None, None, None, None
        needs_scores = False
        partition = None
        if rows.keep_rows is None and self.indexer is not None:
            needs_scores = backend.indexer_needs_scores(
                self.layer_id,
                positions,
                requests,
                mode,
            )
            if (
                needs_scores
                and rows.query_shard is None
                and hidden_states.is_cuda
                and mode.is_extend()
                and not mode.is_mixed()
            ):
                partition = backend.plan_indexer_queries(
                    self.layer_id, positions, requests, mode, index_group
                )
        scale_layout = (
            ("canonical" if rows.keep_rows is not None else "packed_int16")
            if canonical_attention
            else self._q_scale_layout(rows.keep_rows, fused_decode)
        )
        can_overlap_index = (
            self.is_index_source
            and hidden_states.is_cuda
            and hidden_states.numel() > 0
            and self.stream_fork.aux_stream is not None
            and self.stream_fork.aux_stream.device == hidden_states.device
        )
        prefill_overlap = (
            mode.is_extend()
            and not mode.is_mixed()
            and not is_breakable_capture_active()
            and self.mapping.attn.kvp_size == 1
            and rows.source_shard is None
            and rows.query_shard is None
            and rows.keep_rows is None
            and partition is None
        )
        overlap = (mode.is_decode() or prefill_overlap) and can_overlap_index
        # Unfused indexer head-weight projections (sparse Reindex layers) read
        # hidden_states directly and can overlap with wq_a_wkv + q_norm on
        # aux_stream before the main index branch waits on q_norm.
        early_weights_overlap = (
            overlap
            and self.indexer is not None
            and self.joint_compressor_weight is None
            and self.fused_wkv_weights_proj is None
            and needs_scores
            and partition is None
            and rows.keep_rows is None
            and hidden_states.shape[0] > 0
        )
        consumer = torch.cuda.current_stream() if overlap else None
        early_index_weights: torch.Tensor | None = None
        deferred_candidates: DeferredCandidateExtraction | None = None
        early_kv = overlap and mode.is_decode() and fused_decode and self.is_kv_source
        start_early = early_weights_overlap or early_kv
        can_quantize_index_q_early = (
            early_kv
            and self.joint_q_weight is None
            and self.fused_joint_q_weight is not None
            and isinstance(backend, DeepseekV41AttentionBackend)
        )

        def write_global(
            active_fork: StreamFork | None,
        ) -> tuple[torch.Tensor | None, torch.Tensor | None, bool]:
            """Project optional joint weights and write global KV cache rows.

            Args:
                active_fork: Active ``StreamFork`` when running early on
                    ``aux_stream`` so a checkpoint can be recorded once index
                    head weights are ready, or ``None`` otherwise.

            Returns:
                Tuple ``(joint_index_weights, precomputed_weights,
                weights_ready_early)`` where ``weights_ready_early`` is True
                when a checkpoint was recorded before writing global KV.
            """
            compressor_projection = joint_index_weights = None
            if (
                self.joint_compressor_weight is not None
                and needs_scores
                and partition is None
                and rows.keep_rows is None
                and rows.query_shard is None
                and rows.source_shard is None
                and source_gather is None
                and hidden_states.shape[0] > 0
            ):
                compressor_projection, joint_index_weights = (
                    self._project_joint_compressor(hidden_states)
                )
            fuse_wkv = (
                self.fused_wkv_weights_proj is not None
                and compressor_projection is None
                and needs_scores
                and partition is None
                and rows.keep_rows is None
                and rows.source_shard is None
                and hidden_states.shape[0] > 0
            )
            precomputed_latent, precomputed_weights = (
                self._project_ratio1_wkv_and_weights(hidden_states)
                if fuse_wkv
                else (None, early_index_weights)
            )
            weights_ready_early = False
            if (
                can_quantize_index_q_early
                and active_fork is not None
                and active_fork.overlaps
            ):
                early_weights_candidate = (
                    joint_index_weights
                    if joint_index_weights is not None
                    else precomputed_weights
                )
                if early_weights_candidate is not None:
                    assert consumer is not None
                    active_fork.record_checkpoint()
                    early_weights_candidate.record_stream(consumer)
                    weights_ready_early = True
            self._write_global_kv(
                hidden_states,
                source_positions,
                source_requests,
                backend,
                mode,
                key_rows=source_gather,
                precomputed_latent=precomputed_latent,
                projected=compressor_projection,
            )
            return joint_index_weights, precomputed_weights, weights_ready_early

        if hidden_states.is_cuda:
            self.rotary_emb._prepare_cache(hidden_states.device)
        if overlap:
            for tensor in (hidden_states, positions, requests):
                if tensor is not None:
                    tensor.record_stream(self.stream_fork.aux_stream)
        early_weights_ready = False
        with (
            self.stream_fork.scope(enable=overlap, overlap=True)
            if start_early
            else contextlib.nullcontext()
        ) as early_fork:
            if start_early:
                assert early_fork is not None
                with early_fork.branch():
                    if early_weights_overlap:
                        early_index_weights, _ = self.indexer.weights_proj(
                            hidden_states, block_scale=None, output_dtype=None
                        )
                    if early_kv:
                        (
                            joint_index_weights,
                            precomputed_weights,
                            early_weights_ready,
                        ) = write_global(early_fork)
            qkv = self._project_qkv(hidden_states, hidden_fp8)
            qr, swa = qkv.split((self.q_norm.weight.numel(), self.head_dim), dim=-1)
            need_normalized = (
                (rows.keep_rows is not None)
                or (partition is not None and scale_layout != "canonical")
                or (
                    self.joint_q_weight is not None
                    and needs_scores
                    and partition is None
                )
                or (
                    self.indexer is not None
                    and needs_scores
                    and not isinstance(
                        self.indexer.wq_b.quant_method, _ReferenceFp8LinearMethod
                    )
                )
            )
            if (
                qr.shape[0] > 0
                and qr.dtype == torch.bfloat16
                and (
                    canonical_attention
                    or (
                        qr.is_cuda
                        and (
                            current_platform().is_nvidia
                            or current_platform().is_cdna4
                            or current_platform().is_cdna5
                        )
                    )
                )
                and isinstance(self.wq_b.quant_method, _ReferenceFp8LinearMethod)
            ):
                # Write the scales in a layout every projection sharing them
                # reads as given. Narrowing forces canonical: only it selects
                # by row.
                q_norm_result = None
                # CDNA5 keeps query RoPE inside the stream fork.
                rotates_decode_query = fused_decode or (
                    not canonical_attention and current_platform().is_cdna4
                )
                if (
                    mode.is_decode()
                    and rotates_decode_query
                    # With the indexer on the auxiliary stream, keep the SWA
                    # write after the Q projection so the two can overlap.
                    and not (fused_decode and can_overlap_index)
                    and rows.keep_rows is None
                    and query_gather is None
                ):
                    self.rotary_emb._prepare_cache(swa.device)
                    q_norm_result = backend.write_decode_swa_with_q_norm(
                        self.layer_id,
                        swa,
                        qr,
                        self.q_norm.weight,
                        self.q_norm.variance_epsilon,
                        scale_layout,
                        need_normalized,
                        positions,
                        requests,
                        mode,
                        swa_rope_cache=self.rotary_emb.cos_sin_cache,
                        swa_norm_weight=self.kv_norm.weight,
                        swa_norm_eps=self.kv_norm.variance_epsilon,
                    )
                swa_written_with_q_norm = q_norm_result is not None
                # FlashMLA already rotates Q in fused decode. Only the other
                # path needs a separate query RoPE table in forward_v41.
                decode_query_rope = swa_written_with_q_norm and not fused_decode
                if swa_written_with_q_norm:
                    qr, q_input, q_scale = q_norm_result
                else:
                    qr, q_input, q_scale = rmsnorm_quantize_fp8_group32(
                        qr,
                        self.q_norm.weight,
                        self.q_norm.variance_epsilon,
                        scale_layout=scale_layout,
                        return_normalized=need_normalized,
                        override=None,
                        solution=None if canonical_attention else "triton",
                        plan=self._q_norm_quant_plan,
                    )
            else:
                swa_written_with_q_norm = False
                decode_query_rope = False
                qr = q_input = _attention_norm(qr, self.q_norm) if qr.shape[0] else qr
                q_scale = None
            index_q_input, index_q_scale = qr, None
            if (
                q_scale is not None
                and self.indexer is not None
                and isinstance(
                    self.indexer.wq_b.quant_method, _ReferenceFp8LinearMethod
                )
            ):
                # Both reference methods read the layout _q_scale_layout agreed
                # on with this projection, so they share one quantization of Q.
                index_q_input, index_q_scale = q_input, q_scale
            if overlap:
                if qr is not None:
                    qr.record_stream(self.stream_fork.aux_stream)
                if index_q_scale is not None:
                    for tensor in (index_q_input, index_q_scale):
                        tensor.record_stream(self.stream_fork.aux_stream)
            joint_main_q = None
            wait_for_joint_q = False
            with (
                contextlib.nullcontext(early_fork)
                if start_early
                else self.stream_fork.scope(enable=overlap, overlap=True)
            ) as fork:
                # Submit the longer compressor/index branch first. Serial
                # eager and captured decode execute identical ops and joins.
                index_branch = fork.branch_after_main if start_early else fork.branch
                with index_branch():
                    if not early_kv:
                        joint_index_weights, precomputed_weights, _ = write_global(None)
                    if rows.keep_rows is not None:
                        # Preserve the projection batch: narrowing before QKV
                        # can change quantized GEMM arithmetic for retained
                        # rows. Norm and group-32 quantization are row-local,
                        # so their selected rows match an unnarrowed batch.
                        keep = rows.keep_rows
                        shared = index_q_input is q_input
                        hidden_states, qr, swa = (
                            t.index_select(0, keep) for t in (hidden_states, qr, swa)
                        )
                        if q_scale is not None:
                            # E4M3 codes: gather bytes so devices without FP8
                            # index_select take the same path.
                            q_input = (
                                q_input.view(torch.uint8)
                                .index_select(0, keep)
                                .view(q_input.dtype)
                            )
                            q_scale = q_scale.index_select(0, keep)
                        else:
                            q_input = qr
                        if shared:
                            index_q_input, index_q_scale = q_input, q_scale
                        else:
                            index_q_input, index_q_scale = qr, None
                        query_slice = (
                            rows.query_shard.local_row_ids
                            if rows.query_shard is not None
                            else slice(None)
                        )
                        positions, requests = (
                            (
                                rows.query.positions[query_slice],
                                rows.query.request_indices[query_slice],
                            )
                            if rows.query_shard is not None
                            else (rows.query.positions, rows.query.request_indices)
                        )
                    if self.indexer is not None:
                        if rows.keep_rows is not None:
                            needs_scores = backend.indexer_needs_scores(
                                self.layer_id,
                                positions,
                                requests,
                                mode,
                            )
                            partition = (
                                backend.plan_indexer_queries(
                                    self.layer_id,
                                    positions,
                                    requests,
                                    mode,
                                    index_group,
                                )
                                if needs_scores
                                and rows.query_shard is None
                                and hidden_states.is_cuda
                                and mode.is_extend()
                                and not mode.is_mixed()
                                else None
                            )
                        if needs_scores:
                            index_x, index_input, index_scale, index_positions = (
                                hidden_states,
                                index_q_input,
                                index_q_scale,
                                positions,
                            )
                            if partition is not None:
                                if index_scale is not None and (
                                    index_scale.ndim == 1
                                    or index_scale.dtype == torch.int32
                                ):
                                    # F8_128x4 scales and DeepGEMM's packed
                                    # words do not slice by row: a sliced copy
                                    # loses the row stride padded to four that
                                    # TMA needs. The projection quantizes the
                                    # local BF16 rows into the same scales.
                                    index_input, index_scale = qr, None
                                # Only indexer projections read local rows.
                                index_x, index_input, index_positions = (
                                    t[partition.local_slice].contiguous()
                                    for t in (hidden_states, index_input, positions)
                                )
                                if index_scale is not None:
                                    index_scale = index_scale[
                                        partition.local_slice
                                    ].contiguous()
                            if (
                                index_x.shape[0]
                                and self.joint_q_weight is not None
                                and partition is None
                            ):
                                # Both consumers see the retained query rows.
                                joint_main_q, index_projection = (
                                    self._project_joint_query(q_input, q_scale)
                                )
                                weights = (
                                    joint_index_weights
                                    if joint_index_weights is not None
                                    else precomputed_weights
                                )
                                if weights is None:
                                    weights, _ = self.indexer.weights_proj(
                                        index_x, block_scale=None, output_dtype=None
                                    )
                                rope_table = None
                                if (
                                    index_projection.device.type == "npu"
                                    and current_platform().is_ascend_950
                                    and (mode.is_extend() or mode.is_decode())
                                    and index_projection.dtype
                                    == weights.dtype
                                    == torch.bfloat16
                                    and backend.index_format == "index"
                                    and self.rotary_emb.dim == 64
                                ):
                                    rope_table = self.rotary_emb.prepare_prefill_table(
                                        index_projection.device
                                    )
                                index_q, index_weights = (
                                    self.indexer.query_from_projections(
                                        index_projection,
                                        weights,
                                        index_positions,
                                        self.rotary_emb,
                                        mode.is_decode(),
                                        **(
                                            {"prefill_cos_sin": rope_table}
                                            if rope_table is not None
                                            else {}
                                        ),
                                    )
                                )
                            elif (
                                index_x.shape[0]
                                and mode.is_decode()
                                and fused_decode
                                and self.fused_joint_q_weight is not None
                                and partition is None
                                and q_scale is not None
                                and q_scale.dtype == torch.int32
                            ):
                                kv_stream = (
                                    self.stream_fork.aux_stream if early_kv else None
                                )
                                # The joint projection can run while the index
                                # stream writes KV.
                                query_stream = (
                                    consumer if kv_stream is not None else None
                                )
                                weights = (
                                    joint_index_weights
                                    if joint_index_weights is not None
                                    else precomputed_weights
                                )
                                with torch.cuda.stream(query_stream):
                                    joint_out = fp8_projection(
                                        q_input,
                                        q_scale,
                                        self.fused_joint_q_weight,
                                        self.fused_joint_q_scales,
                                        None,
                                        plan=self._fused_joint_q_fp8_plan,
                                    )
                                    joint_main_q, index_projection = joint_out.split(
                                        (
                                            self.fused_q_weight.shape[0],
                                            self.indexer.wq_b.weight.shape[0],
                                        ),
                                        dim=-1,
                                    )
                                    if early_weights_ready:
                                        # Index head weights finished on
                                        # aux_stream before the global KV write;
                                        # quantize index_q on main while
                                        # aux_stream finishes writing global KV.
                                        fork.join_checkpoint()
                                        index_q, index_weights = (
                                            self.indexer.query_from_projections(
                                                index_projection,
                                                weights,
                                                index_positions,
                                                self.rotary_emb,
                                                mode.is_decode(),
                                            )
                                        )
                                        index_q, index_weights = (
                                            backend.prepare_index_query(
                                                self.layer_id, index_q, index_weights
                                            )
                                        )
                                if kv_stream is not None:
                                    assert query_stream is not None
                                    if early_weights_ready:
                                        if isinstance(index_q, PreparedIndexQuery):
                                            index_q.data.record_stream(kv_stream)
                                            index_q.scales.record_stream(kv_stream)
                                        else:
                                            index_q.record_stream(kv_stream)
                                        index_weights.record_stream(kv_stream)
                                    else:
                                        joint_out.record_stream(kv_stream)
                                    kv_stream.wait_stream(query_stream)
                                if overlap and kv_stream is None:
                                    joint_main_q.record_stream(consumer)
                                    fork.record_checkpoint()
                                    wait_for_joint_q = True
                                if not early_weights_ready:
                                    if weights is None:
                                        weights, _ = self.indexer.weights_proj(
                                            index_x,
                                            block_scale=None,
                                            output_dtype=None,
                                        )
                                    index_q, index_weights = (
                                        self.indexer.query_from_projections(
                                            index_projection,
                                            weights,
                                            index_positions,
                                            self.rotary_emb,
                                            mode.is_decode(),
                                        )
                                    )
                            elif index_x.shape[0]:
                                index_q, index_weights = self.indexer(
                                    index_x,
                                    index_input,
                                    index_scale,
                                    index_positions,
                                    self.rotary_emb,
                                    precomputed_weights=(
                                        joint_index_weights
                                        if joint_index_weights is not None
                                        else precomputed_weights
                                    ),
                                    defer_rope=mode.is_decode(),
                                )
                            else:
                                index_q = index_x.new_empty(
                                    (
                                        0,
                                        self.indexer.n_local_heads,
                                        self.indexer.head_dim,
                                    )
                                )
                                index_weights = index_x.new_empty(
                                    (0, self.indexer.n_local_heads)
                                )
                        if mode.is_decode() or partition is not None:
                            defer_l20 = (
                                overlap
                                and mode.is_decode()
                                and self.layer_id == self.ced_decoder_start
                                and self.mapping.attn.kvp_size == 1
                                and self._deferred_candidate_events is not None
                                and torch.cuda.current_stream() != consumer
                            )
                            if defer_l20:
                                deferred_candidates = DeferredCandidateExtraction()
                                with defer_candidate_extraction(deferred_candidates):
                                    prepared = backend.prepare_global_selection(
                                        self.layer_id,
                                        index_q,
                                        index_weights,
                                        positions,
                                        requests,
                                        mode,
                                        index_group,
                                        projected_partition=partition,
                                    )
                            else:
                                prepared = backend.prepare_global_selection(
                                    self.layer_id,
                                    index_q,
                                    index_weights,
                                    positions,
                                    requests,
                                    mode,
                                    index_group,
                                    projected_partition=partition,
                                )
                            index_q = index_weights = None
                out_dtype = self.q_norm.weight.dtype if qr is None else qr.dtype
                if joint_main_q is not None:
                    if wait_for_joint_q:
                        fork.join_checkpoint()
                    q = joint_main_q
                elif q_input.shape[0]:
                    if fused_decode:
                        q = self._project_fused_q(q_input, q_scale, out_dtype)
                    else:
                        q, _ = self.wq_b(
                            q_input,
                            block_scale=q_scale,
                            output_dtype=out_dtype if q_scale is not None else None,
                        )
                else:
                    q = q_input.new_empty(
                        (0, self.n_local_heads * self.head_dim), dtype=out_dtype
                    )
                q = q.unflatten(-1, (self.n_local_heads, self.head_dim))
                # Where the attention rotates its output back, pure prefill (and
                # decode that wrote its SWA rows with the q latent's norm) also
                # hands it the query unrotated: the kernel rotates both.
                defer_query_rope = decode_query_rope or (
                    not fused_output
                    and mode.is_extend()
                    and not mode.is_mixed()
                    and query_gather is None
                    and self._out_rope_cache(q) is not None
                )
                swa_rope_cache = None
                swa_norm_weight = None
                if swa.is_cuda and self.head_dim == 512 and self.rotary_emb.dim == 64:
                    self.rotary_emb._prepare_cache(swa.device)
                    swa_rope_cache = self.rotary_emb.cos_sin_cache
                    if (
                        current_platform().is_blackwell
                        or current_platform().is_cdna4
                        or current_platform().is_cdna5
                    ):
                        swa_norm_weight = self.kv_norm.weight
                    else:
                        swa = (
                            _attention_norm(swa, self.kv_norm) if swa.shape[0] else swa
                        )
                elif canonical_attention:
                    swa_rope_cache = self.rotary_emb.prepare_prefill_table(swa.device)
                    swa_norm_weight = self.kv_norm.weight
                elif swa.shape[0]:
                    swa = _attention_norm(swa, self.kv_norm)
                    swa = self.rotary_emb.apply_owned(swa, positions, False)
                grouped_decode = None
                if (
                    mode.is_decode()
                    and not defer_query_rope
                    and self.wo_a_fp8
                    and not fused_output
                    and query_gather is None
                    and isinstance(backend, DeepseekV41AttentionBackend)
                ):
                    grouped_decode = backend.plan_grouped_decode(
                        self.layer_id,
                        q,
                        self.n_local_groups,
                        self.rotary_emb.inverse_cos_sin_cache,
                    )
                swa_written = swa_written_with_q_norm
                if (
                    not swa_written
                    and not fused_decode
                    and q.is_cuda
                    and mode.is_decode()
                    and self.head_dim == 512
                    and self.n_local_heads != self.n_kernel_heads
                    and backend.pads_decode_query_heads
                ):
                    padded = None
                    # The query's RoPE and this step's SWA rows in one launch,
                    # on a backend that offers it.
                    write_with_query = getattr(
                        backend, "write_decode_swa_with_query", None
                    )
                    if (
                        write_with_query is not None
                        and swa_norm_weight is not None
                        and rows.keep_rows is None
                        and query_gather is None
                    ):
                        padded = write_with_query(
                            self.layer_id,
                            swa,
                            q,
                            positions,
                            requests,
                            mode,
                            swa_rope_cache=swa_rope_cache,
                            swa_norm_weight=swa_norm_weight,
                            swa_norm_eps=self.kv_norm.variance_epsilon,
                            # Compact attention consumes the real heads.
                            heads_out=(
                                self.n_local_heads
                                if grouped_decode is not None
                                or current_platform().is_cdna4
                                else None
                            ),
                        )
                    swa_written = padded is not None
                    q = (
                        padded
                        if swa_written
                        else rope_pad_query(
                            q, positions, self.rotary_emb.cos_sin_cache, None
                        )
                    )
                elif not fused_output and q.shape[0] and not defer_query_rope:
                    q = self.rotary_emb.apply_owned(q, positions, False)
                if (
                    mode.is_decode()
                    and self.is_index_source
                    and rows.keep_rows is None
                    and query_gather is None
                    and not swa_written
                ):
                    # Publish this step's SWA rows on the main stream while the
                    # index branch still runs; forward_v41 then skips its write.
                    # Nothing on the index branch reads the SWA cache, and the
                    # attention that reads it follows on this stream.
                    backend.write_decode_swa(
                        self.layer_id,
                        swa,
                        positions,
                        requests,
                        mode,
                        swa_rope_cache=swa_rope_cache,
                        swa_norm_weight=swa_norm_weight,
                        swa_norm_eps=self.kv_norm.variance_epsilon,
                    )
        if overlap:
            # Aux-owned scratch can outlive this layer through source/reuse
            # records. Main consumers and allocator reuse both follow the join.
            if prepared is not None:
                for tensor in prepared:
                    if tensor is not None:
                        tensor.record_stream(consumer)
            if index_q is not None:
                if isinstance(index_q, IndexQueryInput):
                    for tensor in (
                        index_q.values,
                        index_q.positions,
                        index_q.cos_sin_cache,
                    ):
                        tensor.record_stream(consumer)
                else:
                    index_q.record_stream(consumer)
            if index_weights is not None:
                index_weights.record_stream(consumer)
            if mode.is_decode():
                record = backend.sparse_topk.decode
                if record is not None:
                    for tensor in (record.logical_rows, record.lengths):
                        tensor.record_stream(consumer)
                    if record.candidates is not None:
                        for tensor in (
                            record.candidates.block_ids,
                            record.candidates.lengths,
                        ):
                            tensor.record_stream(consumer)
        out_rope_cache = self._out_rope_cache(q)
        # CDNA4 decode: the attention may hand wo_a group-32 MXFP8 codes.
        mxfp8_out = (
            self.wo_a_decode_weight is not None
            and mode.is_decode()
            and not fused_output
            and handoff_codes is None
            and out_rope_cache is not None
            and backend.supports_mxfp8_output
            and isinstance(self.wo_b.quant_method, _ReferenceFp8LinearMethod)
            and self.wo_b.quant_method.prepared_weight_scales is None
            and has_grouped_mxfp8_projection(
                q.shape[0],
                self.n_local_groups,
                self.o_lora_rank,
                self.wo_a.weight.shape[1],
            )
        )
        fp8_out = None
        if handoff_codes is not None:
            assert fused_decode and handoff_scales is not None
            live = q.shape[0]
            scrub_padding_tail(live, handoff_codes, handoff_scales)
            fp8_out = handoff_codes[:live], handoff_scales[:live]
        out = backend.forward_v41(
            q,
            swa,
            layer_id=self.layer_id,
            positions=rows.query.positions if query_gather is not None else positions,
            request_indices=(
                rows.query.request_indices if query_gather is not None else requests
            ),
            forward_mode=mode,
            index_q=index_q,
            index_weights=index_weights,
            attn_sink=(
                self.attn_sink
                if grouped_decode is not None
                else self._kernel_attn_sink()
            ),
            softmax_scale=self.head_dim**-0.5,
            index_process_group=index_group,
            swa_rope_cache=swa_rope_cache,
            grouped_decode=grouped_decode,
            swa_norm_weight=swa_norm_weight,
            swa_norm_eps=self.kv_norm.variance_epsilon,
            out_rope_cache=out_rope_cache,
            fused_decode_groups=(self.n_local_groups if fused_output else None),
            prefill_query_rope_cache=(
                self.rotary_emb.prepare_prefill_table(q.device)
                if canonical_attention and mode.is_extend()
                else None
            ),
            key_rows=query_gather,
            fp8_out=fp8_out,
            # Only deferring callers pass it: other backends lack the argument.
            **(
                {"query_rope_cache": self.rotary_emb.cos_sin_cache}
                if defer_query_rope
                else {}
            ),
            **({"mxfp8_out": True} if mxfp8_out else {}),
        )
        if deferred_candidates is not None and deferred_candidates.has_tasks:
            # Order candidate-block reduction (block_max_from_logits or
            # prepare_native_block_scores) and block top-k behind an event
            # recorded after forward_v41 so they do not run beside core
            # attention on the same SMs. Running on aux_stream after
            # forward_v41 overlaps the output projection and MoE before
            # Reindex geometry reads the candidate blocks.
            aux = self.stream_fork.aux_stream
            assert aux is not None
            assert self._deferred_candidate_events is not None
            main_stream = torch.cuda.current_stream(q.device)
            after_attn = torch.cuda.Event()
            after_attn.record(main_stream)
            with torch.cuda.stream(aux):
                aux.wait_event(after_attn)
                deferred_candidates.run()
                done = torch.cuda.Event()
                done.record(aux)
            self._deferred_candidate_events.append(done)
        if fp8_out is not None:
            return None
        if q.shape[0] == 0:
            return hidden_states[:0]
        if not fused_output:
            # CDNA returns per-head codes. H16 already packs the projection groups.
            if mxfp8_out and isinstance(out, tuple):
                return self._project_output_mxfp8(*out, reduce_output)
            return self._project_output(
                out,
                positions,
                reduce_output,
                target=self._output_target(hidden_states.shape[0], hidden_states),
            )
        # The fused weights exist only under head TP 1: nothing reduces here.
        codes, scales = out
        if canonical_attention and not fused_decode:
            weight = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
            if mode.is_decode() and self._fused_output_plan is not None:
                return self._fused_output_plan.kernel(
                    codes,
                    scales,
                    weight,
                    self.wo_a_scales,
                    self.wo_b.weight,
                    self.wo_b_scales,
                )
            return self._project_fp8(codes, scales, weight, self.wo_a_scales, None)
        return self._project_fp8(
            codes, scales, self.fused_wo_a_weight, self.fused_wo_a_scales, None
        )

    def _project_fp8(self, codes, scales, weight, weight_scales, target):
        if self.wo_b_fp8:
            if (
                target is None
                and self._fused_output_plan is not None
                and weight is self.fused_wo_a_weight
                and grouped_fp8_output_projection_eligible(codes, scales)
            ):
                return self._fused_output_plan.kernel(
                    codes,
                    scales,
                    weight,
                    weight_scales,
                    self.wo_b.weight,
                    self.wo_b_scales,
                )
            # wo_a writes wo_b's FP8 input and scales.
            codes, scales = grouped_fp8_projection_quantize_fp8(
                codes, scales, weight, weight_scales, plan=self._wo_a_grouped_fp8_plan
            )
            return fp8_projection(
                codes,
                scales,
                self.wo_b.weight,
                self.wo_b_scales,
                target,
                plan=self._wo_b_fp8_plan,
            )
        out = grouped_fp8_projection(
            codes, scales, weight, weight_scales, None, plan=self._wo_a_grouped_plan
        )
        out, _ = self.wo_b(out.flatten(1), scale=None, out=target)
        return out


def _warmup_query_projections(
    attentions: Iterable[DeepseekV41Attention],
    max_tokens: int,
    max_decode_tokens: int,
) -> None:
    """Compile each distinct attention-front FP8 projection shape at startup."""
    warmed = set()
    warmed_decode = set()
    for attn in attentions:
        projections = []
        if attn.fused_q_projection_scales is not None:
            projections.append((attn.fused_q_weight, attn.fused_q_projection_scales))
        # Only warm canonical Q when the layer kept checkpoint order.
        layers = [attn.wq_a_wkv]
        if attn.fused_q_weight is None:
            layers.append(attn.wq_b)
        if attn.indexer is not None:
            layers.append(attn.indexer.wq_b)
        for layer in layers:
            method = layer.quant_method
            if (
                isinstance(method, _ReferenceFp8LinearMethod)
                and method.projection_weight_scales is not None
            ):
                projections.append((layer.weight, method.projection_weight_scales))
        if attn.joint_q_weight is not None:
            projections.append(
                (attn.joint_q_weight, attn.joint_q_scales.view(torch.int16))
            )
        for weight, scales in projections:
            key = (weight.device, tuple(weight.shape))
            if key not in warmed:
                warmup_fp8_projection(weight, scales, max_tokens)
                warmed.add(key)
        # Only decode dispatches fused_joint_q_weight; bound its warmup to
        # decode/verify rows rather than the full prefill chunk size.
        if (
            max_decode_tokens > 0
            and attn.fused_joint_q_weight is not None
            and attn.fused_joint_q_scales is not None
        ):
            key = (
                attn.fused_joint_q_weight.device,
                tuple(attn.fused_joint_q_weight.shape),
            )
            if key not in warmed_decode:
                warmup_fp8_projection(
                    attn.fused_joint_q_weight,
                    attn.fused_joint_q_scales,
                    max_decode_tokens,
                )
                warmed_decode.add(key)


class DeepseekV41MoE(DeepseekV4MoE):
    """V4 expert execution with V4.1 routing and lossless MegaMoE alignment."""

    def __init__(
        self,
        config,
        mapping,
        quant_config,
        layer_index,
        prefix,
        aux_stream,
        load_stream: torch.cuda.Stream | None,
    ):
        expert_config = config
        mega_moe = get_moe_backend().is_mega_moe()
        # Parameters are allocated before moe_plan can select a kernel. Match
        # the routed ABI here so an already aligned shared expert can fuse.
        alignment = 512
        if mega_moe and config.expert_dtype == "fp4":
            platform = current_platform()
            if platform.is_blackwell:
                alignment = 128
            elif platform.is_ascend_950:
                alignment = 256
        padded = mega_moe and config.moe_intermediate_size % alignment != 0
        if padded:
            expert_config = copy(config)
            expert_config.moe_intermediate_size = (
                (config.moe_intermediate_size + alignment - 1) // alignment * alignment
            )
            expert_config.n_shared_experts = None
        super().__init__(
            expert_config,
            mapping,
            quant_config,
            layer_index,
            prefix,
            aux_stream,
            load_stream=load_stream,
        )
        self.routed_fp8_input_buffers = self.experts.plan.get(
            "routed_fp8_input_buffers", False
        )
        self.gate.register_parameter("bias_vl", None)
        if padded:
            self.config = config
            self.n_shared_experts = config.n_shared_experts
            if config.n_shared_experts is not None:
                self.shared_experts = GatedMLP.tensor_parallel(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.moe_intermediate_size
                    * config.n_shared_experts,
                    activation=gated_activation(config.hidden_act, config.swiglu_limit),
                    tp_rank=mapping.dense.tp_rank,
                    tp_size=mapping.dense.tp_size,
                    tp_group=mapping.dense.tp_group,
                    reduce_results=False,
                    fusions=(),
                    quant_config=quant_config,
                    prefix=add_prefix("shared_experts", prefix),
                )

    @property
    def deferred_top_k(self) -> int | None:
        """Route count for a collective that can finalize the expert output."""
        if self.experts.supports_deferred_cuda_finalize:
            return self.topk.topk_config.top_k
        return None

    def _renormalize_routing_weights(self) -> bool:
        return self.config.norm_topk_prob and self.config.num_experts_per_tok > 1

    def _routing_inputs(self, hidden_states, image_mask):
        bias_vl = self.gate.bias_vl
        if hidden_states.is_cuda and (bias_vl is None or image_mask is None):
            return super()._routing_inputs(hidden_states, None)
        bias = self.gate.e_score_correction_bias
        if bias_vl is not None and image_mask is not None:
            bias = torch.where(image_mask.unsqueeze(-1), bias_vl, bias)
        logits = (
            self.gate(hidden_states)
            if hidden_states.device.type == "npu"
            else F.linear(hidden_states.float(), self.gate.weight.float())
        )
        return logits, bias, None, None

    def _fused_router_kwargs(
        self, image_mask: torch.Tensor | None
    ) -> dict[str, object] | None:
        """``moe_topk``'s inputs for one fused router GEMM and top-k, or None.

        None when no fused router can route this layer: non-fused top-k
        selection, hash routing, simulated routing, or experts that route by
        themselves. Image rows select with ``bias_vl`` instead of the
        correction bias.
        """
        gate = self.gate
        if (
            not (gate.weight.is_cuda or gate.weight.device.type == "npu")
            or self.topk.topk_config.router_topk != "fused"
            or gate.tid2eid is not None
            or self.topk.simulate_routing
            or not self.experts.supports_precomputed_topk
        ):
            return None
        kwargs = {
            "correction_bias": gate.e_score_correction_bias,
            "topk_weights_dtype": self.topk.weights_dtype,
            "gate_weight": gate.weight,
        }
        if gate.bias_vl is not None and image_mask is not None:
            kwargs["image_bias"] = gate.bias_vl
            kwargs["image_token_mask"] = image_mask
        return kwargs

    def _fused_topk_output(
        self,
        hidden_states: torch.Tensor,
        image_mask: torch.Tensor | None,
        out: tuple[torch.Tensor, torch.Tensor] | None,
        *,
        live_token_mask: torch.Tensor | None = None,
    ) -> StandardTopKOutput | None:
        """Top-k from a fused router kernel, or None when none serves the batch.

        ``out`` holds MegaMoE's routing views for the kernel to fill. When
        ``live_token_mask`` is supplied alongside ``out``, padded filler rows
        receive ``-1`` IDs and zero weights inside the launch.
        """
        kwargs = (
            self._fused_router_kwargs(image_mask)
            if (hidden_states.is_cuda or hidden_states.device.type == "npu")
            else None
        )
        if kwargs is None:
            return None
        if out is not None:
            kwargs["out"] = out
            kwargs["topk_indices_dtype"] = out[1].dtype
            fused_dispatch = self._fused_expert_dispatch()
            if fused_dispatch is not None:
                kwargs["expert_dispatch"] = fused_dispatch
            if live_token_mask is not None:
                kwargs["token_mask"] = live_token_mask
        elif live_token_mask is not None:
            raise ValueError("live_token_mask requires staged MegaMoE routing output")
        elif self.use_mega_moe:
            # DeepGEMM's bf16_mega_gate produces int64 IDs and MegaMoE's
            # routing-staging kernel reads int64 directly, so keeping int64
            # avoids a per-layer int64->int32 cast under CUDA-graph capture
            # and EPLB.
            kwargs["topk_indices_dtype"] = torch.int64
        config = self.topk.topk_config
        try:
            topk_weights, topk_ids = moe_topk(
                None,
                config.top_k,
                "sqrt_softplus",
                "topk",
                config.renormalize,
                config.routed_scaling_factor,
                hidden_states=hidden_states,
                **kwargs,
            )
        except NoKernelFoundError:
            return None
        return StandardTopKOutput(topk_weights, topk_ids, None)

    def _compute_topk_output(self, hidden_states, image_mask):
        # moe_topk fuses the router GEMM when a kernel supports it.
        topk_output = self._fused_topk_output(hidden_states, image_mask, None)
        if topk_output is not None:
            return topk_output
        return super()._compute_topk_output(hidden_states, image_mask)

    def _compute_staged_topk_output(
        self,
        hidden_states,
        image_mask,
        routing_out,
        *,
        live_token_mask: torch.Tensor | None = None,
    ):
        return self._fused_topk_output(
            hidden_states,
            image_mask,
            routing_out,
            live_token_mask=live_token_mask,
        )

    def warmup_router(self, max_tokens: int) -> None:
        """Compile fused router configs up to ``max_tokens`` rows.

        Sweeps token counts in ``MEGA_GATE_MIN_TOKENS..max_tokens`` on CUDA
        across logical, physical-dispatch, image-bias, and live-mask variants.
        """
        if (
            max_tokens < MEGA_GATE_MIN_TOKENS
            or not self.gate.weight.is_cuda
            or self._fused_router_kwargs(None) is None
        ):
            return
        weight = self.gate.weight
        config = self.topk.topk_config

        def route(
            hidden: torch.Tensor,
            image_mask: torch.Tensor | None,
            expert_dispatch: tuple[ExpertDispatch, int] | None,
            token_mask: torch.Tensor | None,
        ) -> bool:
            """Launch the fused router once and report whether a kernel ran."""
            extra: dict[str, object] = {}
            if expert_dispatch is not None:
                extra["expert_dispatch"] = expert_dispatch
            if token_mask is not None:
                extra["token_mask"] = token_mask
            try:
                moe_topk(
                    None,
                    config.top_k,
                    "sqrt_softplus",
                    "topk",
                    config.renormalize,
                    config.routed_scaling_factor,
                    hidden_states=hidden,
                    **self._fused_router_kwargs(image_mask),
                    **extra,
                )
            except NoKernelFoundError:
                return False
            return True

        token_counts = mega_gate_warmup_token_counts(
            max_tokens,
            hidden=weight.shape[1],
            num_experts=weight.shape[0],
            num_sms=torch.cuda.get_device_properties(
                weight.device
            ).multi_processor_count,
            min_tokens=MEGA_GATE_MIN_TOKENS,
        )
        if not token_counts:
            return
        probe = torch.zeros(
            (token_counts[0], weight.shape[1]), dtype=weight.dtype, device=weight.device
        )
        # A platform without a fused router skips the full sweep allocation.
        if not route(probe, None, None, None):
            return
        dispatch_modes: tuple[tuple[ExpertDispatch, int] | None, ...] = (None,)
        fused_dispatch = self._fused_expert_dispatch()
        if fused_dispatch is not None:
            dispatch_modes = (None, fused_dispatch)
        image_modes = (False,) if self.gate.bias_vl is None else (False, True)
        mask_modes = (False, True) if self.use_mega_moe else (False,)
        if (
            len(token_counts) == 1
            and len(image_modes) == 1
            and len(dispatch_modes) == 1
            and len(mask_modes) == 1
        ):
            return
        hidden = (
            probe
            if max(token_counts) == probe.shape[0]
            else probe.new_zeros((max(token_counts), weight.shape[1]))
        )
        image_mask = torch.zeros(
            hidden.shape[0], dtype=torch.bool, device=weight.device
        )
        token_mask = (
            torch.ones(hidden.shape[0], dtype=torch.bool, device=weight.device)
            if self.use_mega_moe
            else None
        )
        for expert_dispatch in dispatch_modes:
            for with_image in image_modes:
                for with_mask in mask_modes:
                    counts = (
                        token_counts[1:]
                        if expert_dispatch is None and not with_image and not with_mask
                        else token_counts
                    )
                    for tokens in counts:
                        # Ascending counts: once no fused router serves a
                        # batch, larger batches take the unfused router too.
                        if not route(
                            hidden[:tokens],
                            image_mask[:tokens] if with_image else None,
                            expert_dispatch,
                            token_mask[:tokens] if with_mask else None,
                        ):
                            break


@dataclass(frozen=True)
class V41HCPost:
    """A sublayer output whose HC post is completed by its consumer.

    ``reduce_group`` is present only after the producer admitted communication
    fusion. Otherwise ``x`` is already reduced, including MegaMoE outputs.
    The residual and shifted pre-mix travel alongside this value. No weights
    or next-layer objects cross a layer boundary.
    """

    x: torch.Tensor | DeferredExpertRows
    post: torch.Tensor
    comb: torch.Tensor
    reduce_group: Group | None
    # With a deferred reduction on AMD, the partial's second term (the MoE's
    # shared expert output), which the fused reduction adds itself.
    addend: torch.Tensor | None = None

    def __post_init__(self):
        if self.has_expert_rows and (
            self.reduce_group is None or self.addend is not None
        ):
            raise ValueError(
                "Deferred expert rows require an mHC reduction and own their shared output"
            )

    @property
    def has_expert_rows(self) -> bool:
        return isinstance(self.x, DeferredExpertRows)

    def finish(self, residual: torch.Tensor) -> torch.Tensor:
        """Materialize the HC stream at a stage end or before Engram.

        Where the backend defers a reduction to all_reduce_mhc_post
        (defers_all_reduce_to_mhc_post), it runs here, fused with the post
        (all_reduce_mhc_post, admitted by supports_all_reduce_mhc_post).
        """
        if self.has_expert_rows:
            raise RuntimeError("Deferred expert rows require the next attention norm")
        if self.reduce_group is None:
            return v41_hc_post(self.x, residual, self.post, self.comb)
        # all_reduce_mhc_norm boundaries prohibit deferral before the producer
        # is run.
        if not defers_all_reduce_to_mhc_post():
            raise RuntimeError("HC post with a deferred reduction cannot be finished")
        reduced = all_reduce_mhc_post(
            self.x,
            residual,
            self.post,
            self.comb,
            self.reduce_group,
            None,
            self.addend,
        )
        if reduced is not None:
            return reduced
        # Admission inspects shapes only; mixes in other layouts take the
        # unfused route, the same collective on every rank.
        return v41_hc_post(
            all_reduce(
                self.x if self.addend is None else self.x + self.addend,
                group=self.reduce_group,
                backend=None,
                op=torch.distributed.ReduceOp.SUM,
            ),
            residual,
            self.post,
            self.comb,
        )


@dataclass(frozen=True)
class V41HCJoined:
    """The next attention sublayer's boundary, computed by the producer
    (a decode monokernel launch that ended with it): the residual it travels
    with is complete, ``x`` is the attention input (normed), ``codes`` and
    ``scales`` its group-32 E4M3 codes and UE8M0 scales, and ``pre``,
    ``post``, ``comb`` are the attention sublayer's mixes."""

    x: torch.Tensor
    codes: torch.Tensor
    scales: torch.Tensor
    pre: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor
    # The streams' mean, the layer's DSpark input tap; None after an Engram
    # write (the launch's tap is pre-Engram): the consumer takes the mean of
    # the completed residual.
    tap: torch.Tensor | None

    def finish(self, residual: torch.Tensor) -> torch.Tensor:
        return residual


# BF16 attention cutoff where packed CuTe mHC beats overlapped local HC.
_MHC_ATTN_MAX_ROWS = 16
# SM103 decode crossover where MegaMHC FP8 + DeepGEMM wq_a_wkv beats the
# overlapped Triton mHC + FlashInfer projection path when packed CuTe is absent.
_MHC_ATTN_MEGA_MIN_ROWS = 385
# Single-wave packed CuTe cutoff, equal to mhc_boundary.SINGLE_WAVE_ROWS.
# Above 336 rows on SM100-family GPUs, MegaMHC's full-SM UMMA pipeline beats
# multi-wave packed CuTe.
_MHC_SINGLE_WAVE_MAX_ROWS = 336


def _share_hc_residual(residual: torch.Tensor, fork: StreamFork, enabled: bool) -> None:
    """Let ``fork``'s coefficient branch read ``residual`` on its aux stream.

    Eager forwards need no ``record_stream``: the caller holds ``residual``
    until the fork's scope has closed, and the scope's exit makes the main
    stream wait for the branch. The residual was allocated on the main stream,
    and the caching allocator hands a freed block only to later allocations
    of that stream, whose kernels are queued after the join and so after the
    branch's read. A recorded aux stream instead keeps each freed residual
    reserved until the aux stream reaches the free's event; with the host a
    whole prefill step ahead, every layer's residual waits at once (40 x 1.25
    GiB at 32k tokens) and the step takes new segments around them.

    Under a graph capture the record is kept, so captured graphs, their pools
    and the CUDA-graph memory reserve probed from them are unchanged.
    """
    if enabled and torch.cuda.is_current_stream_capturing():
        residual.record_stream(fork.aux_stream)


def _v41_supports_reduce_fusion(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    group: Group,
    shifted_weight: torch.Tensor | None,
) -> bool:
    """Whether the consumer's HC join can take the producer's all-reduce.

    The backend fuses the post and the next input norm (all_reduce_mhc_norm),
    or the post alone (all_reduce_mhc_post) and the consumer computes its
    input (defers_all_reduce_to_mhc_post). A consumer with a prepared shifted
    join keeps the post: the join runs the post, input norm and mixes in
    fewer launches than the fused post and the separate input and mixes.
    """
    if defers_all_reduce_to_mhc_post():
        return shifted_weight is None and supports_all_reduce_mhc_post(x, group)
    return supports_all_reduce_mhc_norm(x, norm_weight, group)


def _quantize_attention_input(
    method, shifted_weight: torch.Tensor | None, pending: V41HCPost | V41HCJoined | None
) -> bool:
    """Request only a scale layout that the next QKV projection can read."""
    if not isinstance(method, _ReferenceFp8LinearMethod):
        return False
    if isinstance(pending, V41HCPost) and pending.has_expert_rows:
        return "swizzled" in method.activation_scale_layouts()
    # The prepared join emits canonical scales, otherwise MegaMHC
    # writes packed scales for the DeepGEMM projection.
    return shifted_weight is not None or (
        method.projection_weight_scales is not None
        and method.projection_weight_scales.dtype in (torch.int16, torch.int32)
    )


def _v41_hc_post_pre(
    residual,
    pre_mix,
    pending: V41HCPost | V41HCJoined | None,
    *,
    hc_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    packed_weight: torch.Tensor | None,
    norm: RMSNorm,
    hc_norm_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    prefer_overlap: bool,
    quantize_fp8: bool,
    store_y_bf16: bool,
    fp8_staging: MegaMoEStagingBuffers | None,
    routed_out: tuple[torch.Tensor, torch.Tensor] | None = None,
):
    """Prepare a consumer with its own weights at either sublayer boundary.

    Missing outputs are computed in the consumer's stream fork, preserving
    input/coefficient overlap on the local path.

    Args:
        residual: Current BF16 residual streams ``[rows, 4, hidden]``.
        pre_mix: Carried FP32 pre-mix ``[rows, 4]`` for collapsing ``residual``.
        pending: Pending post update or already-joined boundary from the
            previous sublayer, or None when no post is pending.
        hc_weights: ``(fn, scale, base)`` weights for the consumer's mixes.
        packed_weight: Packed CuTe DSL decode mixer weight, or None to bypass
            the packed decode boundary.
        norm: Consumer input RMSNorm module.
        hc_norm_eps: Epsilon for coefficient RMS normalization.
        hc_eps: Epsilon for pre-mix and Sinkhorn normalization.
        sinkhorn_iters: Number of Sinkhorn normalization iterations.
        prefer_overlap: Whether to prefer overlapped local HC when packed CuTe
            does not serve the boundary.
        quantize_fp8: Whether to emit FP8 codes and group-32 scales alongside
            the join.
        store_y_bf16: Whether the fused FP8 boundary (packed CuTe decode or
            MegaMHC) writes the BF16 normalized input. Set False only when an
            FP8 consumer reads ``quantized`` exclusively and no BF16 consumer
            reads ``x``.
        fp8_staging: Optional MegaMoE symmetric-buffer views for direct FP8
            and routed/shared scale staging.
        routed_out: Optional Ascend routed FP8 destination views.

    Returns:
        Tuple ``(residual, x, mixes, quantized)`` containing the completed
        residual, optional normalized BF16 input (None when not computed or
        elided with ``store_y_bf16=False``), optional consumer coefficients,
        and optional quantized outputs. Attention consumes MXFP8Rows with
        row-addressable scales from packed CuTe or MegaMHC, or swizzled scales
        from the routed all-reduce. The FFN consumes its routed destinations or
        MegaMoE staging views. No quantized output is returned otherwise.
    """
    if pending is None:
        return residual, None, None, None
    if isinstance(pending, V41HCJoined):
        return residual, pending.x, (pending.pre, pending.post, pending.comb), None
    if pending.reduce_group is not None:
        if defers_all_reduce_to_mhc_post():
            return pending.finish(residual), None, None, None
        fp8_out = (
            MXFP8Rows.empty_swizzled(
                residual.shape[0], residual.shape[2], residual.device
            )
            if pending.has_expert_rows and quantize_fp8
            else None
        )
        residual, x = all_reduce_mhc_norm(
            pending.x,
            residual,
            pending.post,
            pending.comb,
            pre_mix,
            norm.weight,
            norm.variance_epsilon,
            pending.reduce_group,
            fp8_out=fp8_out,
        )
        return residual, x, None, fp8_out
    if packed_weight is not None and routed_out is None:
        _, scale, base = hc_weights
        if fp8_staging is not None:
            shifted = try_mhc_decode_boundary_quantize_fp8(
                pending.x,
                residual,
                pre_mix,
                pending.post,
                pending.comb,
                packed_weight,
                scale,
                base,
                hc_norm_eps,
                hc_eps,
                sinkhorn_iters,
                norm.weight,
                norm.variance_epsilon,
                quantize_mode="mega_moe",
                store_y_bf16=store_y_bf16,
                y_fp8_out=fp8_staging.x,
                y_routed_sf_out=fp8_staging.x_sf,
                y_shared_sf_out=fp8_staging.shared_x_sf,
                shared_sf_block_m=fp8_staging.shared_block_m,
            )
            if shifted is not None:
                residual, x, pre, post, comb, *_ = shifted
                return residual, x, (pre, post, comb), fp8_staging.x_quantized
        elif quantize_fp8:
            shifted = try_mhc_decode_boundary_quantize_fp8(
                pending.x,
                residual,
                pre_mix,
                pending.post,
                pending.comb,
                packed_weight,
                scale,
                base,
                hc_norm_eps,
                hc_eps,
                sinkhorn_iters,
                norm.weight,
                norm.variance_epsilon,
                quantize_mode="packed",
                store_y_bf16=store_y_bf16,
            )
            if shifted is not None:
                residual, x, pre, post, comb, codes, scales = shifted
                return (
                    residual,
                    x,
                    (pre, post, comb),
                    MXFP8Rows(codes, scales, "rowwise"),
                )
        else:
            if not store_y_bf16:
                raise ValueError("store_y_bf16=False requires FP8 quantization")
            shifted = try_mhc_decode_boundary(
                pending.x,
                residual,
                pre_mix,
                pending.post,
                pending.comb,
                packed_weight,
                scale,
                base,
                hc_norm_eps,
                hc_eps,
                sinkhorn_iters,
                norm.weight,
                norm.variance_epsilon,
            )
            if shifted is not None:
                residual, x, pre, post, comb = shifted
                return residual, x, (pre, post, comb), None
    if not prefer_overlap:
        if fp8_staging is not None:
            # MegaMoE then skips staging the activations it would quantize.
            shifted = try_mhc_shifted_post_pre_norm_quantize_fp8(
                pending.x,
                residual,
                pre_mix,
                pending.post,
                pending.comb,
                *hc_weights,
                hc_norm_eps,
                hc_eps,
                sinkhorn_iters,
                norm.weight,
                norm.variance_epsilon,
                store_y_bf16=store_y_bf16,
                y_fp8_out=fp8_staging.x,
                y_routed_sf_out=fp8_staging.x_sf,
                y_shared_sf_out=fp8_staging.shared_x_sf,
                shared_sf_block_m=fp8_staging.shared_block_m,
            )
            if shifted is not None:
                residual, x, pre, post, comb, *_ = shifted
                return residual, x, (pre, post, comb), fp8_staging.x_quantized
        if quantize_fp8:
            shifted = try_mhc_shifted_post_pre_norm_quantize_fp8(
                pending.x,
                residual,
                pre_mix,
                pending.post,
                pending.comb,
                *hc_weights,
                hc_norm_eps,
                hc_eps,
                sinkhorn_iters,
                norm.weight,
                norm.variance_epsilon,
                store_y_bf16=store_y_bf16,
                **({"routed_out": routed_out} if routed_out is not None else {}),
            )
        else:
            if not store_y_bf16:
                raise ValueError("store_y_bf16=False requires FP8 quantization")
            shifted = try_mhc_shifted_post_pre_norm(
                pending.x,
                residual,
                pre_mix,
                pending.post,
                pending.comb,
                *hc_weights,
                hc_norm_eps,
                hc_eps,
                sinkhorn_iters,
                norm.weight,
                norm.variance_epsilon,
            )
        if shifted is not None:
            residual, x, pre, post, comb, *quantized = shifted
            if quantized and routed_out is None:
                return residual, x, (pre, post, comb), MXFP8Rows(*quantized, "rowwise")
            return residual, x, (pre, post, comb), tuple(quantized) or None
    return pending.finish(residual), None, None, None


def _refresh(
    current: torch.Tensor | None, prepared: torch.Tensor | None
) -> torch.Tensor | None:
    """Refresh a prepared buffer, or return the first one.

    Copies ``prepared`` into ``current`` when both exist, so captured graphs
    keep reading one address; otherwise returns ``prepared``.
    """
    if current is not None and prepared is not None:
        current.copy_(prepared)
        return current
    return prepared


class DeepseekV41DecoderLayer(nn.Module):
    """Consume the previous HC post and leave this FFN's post to the next input.

    Decode selects communication fusion, packed mHC, local coefficient overlap, then
    MegaMHC. Prefill and mixed batches select MegaMHC before local operations,
    with coefficient overlap available only for the FFN.
    Ordinary reduction stays inside the producer's stream fork. Only admitted
    communication fusion crosses its coefficient join, without a late fallback.
    The layer before an Engram layer gathers that layer's MXFP8 rows beside its
    FFN and joins them before it returns, so no side-stream work crosses a
    layer or a graph segment.
    """

    def __init__(
        self,
        config,
        mapping: Mapping,
        layer_id: int,
        ced_decoder_start: int,
        quant_config,
        prefix: str,
        aux_stream,
        hc_stream: torch.cuda.Stream | None,
        engram_storage: EngramStorage,
        eplb_load_stream: torch.cuda.Stream | None,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.ced_decoder_start = ced_decoder_start
        self.norm_eps, self.hc_eps = config.rms_norm_eps, config.hc_eps
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_stream_fork = StreamFork(hc_stream)
        # The next layer's Engram rows also gather on the HC stream, in a fork
        # of their own whose scope spans the FFN.
        self.engram_prefetch_fork = StreamFork(hc_stream)
        dense_quant = v41_mxfp8_config(quant_config)
        self.attn = DeepseekV41Attention(
            config,
            mapping,
            layer_id,
            ced_decoder_start,
            dense_quant,
            add_prefix("attn", prefix),
            aux_stream=aux_stream,
        )
        self.ffn = DeepseekV41MoE(
            config,
            mapping,
            dense_quant,
            layer_id,
            add_prefix("ffn", prefix),
            aux_stream=aux_stream,
            load_stream=eplb_load_stream,
        )
        self.comm_manager = CommManager(
            mapping=mapping,
            layer_id=layer_id,
            is_moe=True,
            prev_is_moe=True,
            dense_batch_invariant=False,
            input_layernorm=None,
            post_attn_layernorm=None,
            query_sharded=mapping.attn.has_qcp,
        )
        self.attn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.engram = (
            DeepseekV41Engram(
                config,
                layer_id,
                mapping,
                dense_quant,
                add_prefix("engram", prefix),
                self.attn.wq_a_wkv.weight.device,
                engram_storage,
            )
            if layer_id in config.engram_layer_ids
            else None
        )
        mix_hc = (2 + config.hc_mult) * config.hc_mult
        for name in ("attn", "ffn"):
            for suffix, shape in (
                ("fn", (mix_hc, config.hc_mult * config.hidden_size)),
                ("base", (mix_hc,)),
                ("scale", (3,)),
            ):
                param = nn.Parameter(
                    torch.empty(shape, dtype=torch.float32), requires_grad=False
                )
                param.weight_loader = default_weight_loader
                self.register_parameter(f"hc_{name}_{suffix}", param)
        self.register_buffer("hc_attn_packed_weight", None, persistent=False)
        self.register_buffer("hc_ffn_packed_weight", None, persistent=False)
        # BF16 terms the shifted join reads in place of hc_*_fn, when needed.
        self.register_buffer("hc_attn_shifted_weight", None, persistent=False)
        self.register_buffer("hc_ffn_shifted_weight", None, persistent=False)
        # Set when --decode-monokernel launches this layer's FFN half.
        self.monokernel: DeepseekV41Monokernel | None = None
        self.decode_monokernel = bool(config.decode_monokernel)

    def prepare_shifted_mhc_weights(self) -> None:
        """Prepare the mixers for the shifted join, when its kernel needs it.

        Refreshes prepared buffers in place, so captured graphs keep reading
        one address. Skipped where the fused boundary's rounding is not allowed.
        """
        if (
            self.ffn_norm.weight.dtype != torch.bfloat16
            or global_server_args_dict["numerics"] in BITWISE_ENVELOPES
        ):
            return
        self.hc_attn_shifted_weight = _refresh(
            self.hc_attn_shifted_weight, prepare_mhc_shifted_weight(self.hc_attn_fn)
        )
        self.hc_ffn_shifted_weight = _refresh(
            self.hc_ffn_shifted_weight, prepare_mhc_shifted_weight(self.hc_ffn_fn)
        )

    def prepare_decode_mhc_weights(self) -> None:
        """Pack decode mHC mixers and warm only the reachable CuTe variants."""
        # The packed join reads BF16 and changes the mixer's reduction order.
        if (
            self.ffn_norm.weight.dtype != torch.bfloat16
            or global_server_args_dict["disaggregation_mode"] == "prefill"
            or global_server_args_dict["numerics"] in BITWISE_ENVELOPES
        ):
            return
        # Layer 0 and Engram layers consume a materialized residual.
        if self.engram is None and self.layer_id != 0:
            attn_method = self.attn.wq_a_wkv.quant_method
            attn_fp8 = (
                isinstance(attn_method, _ReferenceFp8LinearMethod)
                and self.attn.wq_a_wkv.weight.dtype == torch.float8_e4m3fn
                and attn_method.projection_weight_scales is not None
                and attn_method.projection_weight_scales.dtype == torch.int32
            )
            if attn_fp8:
                attn_variants: list[tuple[str, bool]] = [("packed", True)]
                if self.attn.indexer is None and self.attn.compressor is None:
                    attn_variants.append(("packed", False))
                if self.decode_monokernel:
                    # _front_entry uses quantize_fp8=False on monokernel decode.
                    attn_variants.append(("none", True))
            else:
                attn_variants = [("none", True)]
            self.hc_attn_packed_weight = prepare_mhc_decode_weight(
                self.hc_attn_fn,
                self.hc_sinkhorn_iters,
                out=self.hc_attn_packed_weight,
                variants=tuple(attn_variants),
            )
        ffn_variants: tuple[tuple[str, bool], ...] = (
            (("mega_moe", True),)
            if isinstance(self.ffn, DeepseekV4MoE)
            and self.ffn.use_mega_moe
            and self.ffn.shared_expert_fused
            else (("none", True),)
        )
        self.hc_ffn_packed_weight = prepare_mhc_decode_weight(
            self.hc_ffn_fn,
            self.hc_sinkhorn_iters,
            out=self.hc_ffn_packed_weight,
            variants=ffn_variants,
        )

    def refresh_decode_mhc_weights(self) -> None:
        """Refresh already-prepared packed decode mHC buffers in place."""
        if (
            self.hc_attn_packed_weight is not None
            or self.hc_ffn_packed_weight is not None
        ):
            self.prepare_decode_mhc_weights()

    def _admits_mega_moe_fp8_staging(
        self, rows: int, *, decode_hc: bool, is_cuda: bool, device: torch.device
    ) -> bool:
        """Return whether this layer requests MegaMoE direct FP8 staging.

        Args:
            rows: Local token row count entering the FFN boundary.
            decode_hc: Whether the forward uses the decode HC path.
            is_cuda: Whether the activation tensor resides on CUDA.
            device: Device of the activation tensor.

        Returns:
            True when ``forward`` acquires ``mega_moe_staging_buffers`` for
            ``rows`` so direct-staged routing can run.
        """
        if not self.ffn.use_mega_moe or not self.ffn.shared_expert_fused or rows <= 0:
            return False
        if is_breakable_capture_active():
            return False
        if decode_hc and rows <= _MHC_SINGLE_WAVE_MAX_ROWS:
            if self.hc_ffn_packed_weight is not None:
                return True
            can_overlap = (
                is_cuda
                and self.hc_stream_fork.aux_stream is not None
                and self.hc_stream_fork.aux_stream.device == device
            )
            if can_overlap and graph_branches_overlap():
                return False
        return True

    def forward(
        self,
        hidden_states,
        pre_mix,
        positions,
        image_mask,
        ctx,
        *,
        pending_post: V41HCPost | V41HCJoined | None,
        allow_ffn_reduce_fusion: bool,
        capture_input: bool,
        engram_prefetch: EngramPrefetch | None,
        decoder_view: V41DecoderView | None = None,
        initial_stream: torch.Tensor | None = None,
        gate_rows: V41GateRows | None = None,
        live_token_mask: torch.Tensor | None = None,
    ):
        """Run one decoder layer and optional next-layer Engram row prefetch.

        Returns:
            Tuple ``(residual, pre_mix, pending_post, tap, engram_rows)`` with
            the residual, FFN pre-mix, deferred post the next input completes,
            input tap, and the next layer's Engram MXFP8 rows when
            ``engram_prefetch`` requested them and this layer gathered them
            beside its FFN (otherwise None).
        """
        if ctx.forward_mode is None:
            raise ValueError("V4.1 attention requires an explicit forward mode")
        if hidden_states.shape[0] == 0:
            if ctx.query_shard is not None:
                rows = _row_plan(self.layer_id, self.ced_decoder_start, ctx)
                # Empty local shards still participate in attention collectives.
                self.attn(positions, hidden_states[:, 0, :], ctx, reduce_output=True)
                if rows.query_shard.total_rows == 0:
                    captured = hidden_states[:, 0, :] if capture_input else None
                    return hidden_states, pre_mix, None, captured, None
            self._forward_ffn(
                hidden_states[:, 0, :],
                image_mask,
                ctx,
                defer_reduce=False,
                staging=None,
            )
            captured = hidden_states[:, 0, :] if capture_input else None
            return hidden_states, pre_mix, None, captured, None
        rows = (
            _row_plan(self.layer_id, self.ced_decoder_start, ctx)
            if decoder_view is None
            else V41RowPlan(
                decoder_view.metadata, decoder_view.metadata, None, None, None
            )
        )
        if rows.keep_rows is not None and rows.keep_rows.numel() == 0:
            # Only the global cache producer runs for an open prefill chunk.
            # Finish the preceding HC post without computing unused mixes.
            residual = (
                hidden_states
                if pending_post is None
                else pending_post.finish(hidden_states)
            )
            captured = mhc_stream_mean(residual) if capture_input else None
            x = _v41_hc_input(residual, pre_mix, self.attn_norm)
            self.attn(positions, x, ctx, reduce_output=True)
            # A rank with no CED tail still joins the other DP ranks' MoE.
            # Ordinary EP gathers/scatters here, just as fused EP dispatches.
            if (
                rows.query_shard is None
                and (self.ffn.owns_ep_communication or self.attn.mapping.attn.has_dp)
            ) or (rows.query_shard is not None and rows.query_shard.total_rows):
                self._forward_ffn(
                    x[:0],
                    None if image_mask is None else image_mask[:0],
                    ctx,
                    defer_reduce=False,
                    staging=None,
                )
            return residual[:0], pre_mix[:0], None, captured, None
        if self.monokernel is not None and self.monokernel.serves(
            ctx, hidden_states.shape[0], image_mask
        ):
            # The launch runs the whole FFN half as one persistent kernel and
            # nothing gathers beside it; the next Engram gathers its own rows.
            return (
                *self._forward_monokernel(
                    hidden_states,
                    pre_mix,
                    positions,
                    ctx,
                    rows,
                    pending_post,
                    capture_input,
                    # The next layer consumes its boundary fused (no Engram
                    # write or stage end before it): the launch ends with it.
                    allow_ffn_reduce_fusion,
                ),
                None,
            )
        decode_hc = ctx.forward_mode.is_decode()
        can_overlap = (
            hidden_states.is_cuda
            and self.hc_stream_fork.aux_stream is not None
            and self.hc_stream_fork.aux_stream.device == hidden_states.device
        )
        consumer = torch.cuda.current_stream() if can_overlap else None
        residual, x, (attn_pre, post, comb), defer_attn, captured = (
            self._attention_sublayer(
                hidden_states,
                pre_mix,
                positions,
                ctx,
                rows,
                pending_post=pending_post,
                capture_input=capture_input,
                decoder_view=decoder_view,
                partial_output=False,
                initial_stream=initial_stream,
            )
        )
        if rows.keep_rows is not None:
            # Keep mHC's original split-K shape before selecting the tail.
            residual, post, comb, attn_pre = (
                t.index_select(0, rows.keep_rows)
                for t in (residual, post, comb, attn_pre)
            )
            if image_mask is not None:
                image_mask = image_mask.index_select(0, rows.keep_rows)
            if gate_rows is not None:
                gate_rows = replace(
                    gate_rows, valid=gate_rows.valid.index_select(0, rows.keep_rows)
                )
            if live_token_mask is not None:
                live_token_mask = live_token_mask.index_select(0, rows.keep_rows)
        routed_out = None
        if (
            ctx.forward_mode.is_extend() or decode_hc
        ) and self.ffn.routed_fp8_input_buffers:
            # Ascend's expert-owned symmetric buffer has fixed capacity on every rank.
            codes, scales, _, _ = self.ffn.experts.input_buffers(x.shape[0], x.shape[0])
            routed_out = codes, scales
        ffn_packed_weight = (
            self.hc_ffn_packed_weight
            if decode_hc and x.shape[0] <= _MHC_SINGLE_WAVE_MAX_ROWS
            else None
        )
        # Decode graphs on HIP run the coefficient branch in line, so the
        # fused join is faster there; eager decode takes it too, which keeps
        # the warmups on the captured kernels. Above _MHC_SINGLE_WAVE_MAX_ROWS
        # on CUDA, MegaMHC with direct FP8 staging beats both multi-wave packed
        # CuTe and the overlapped local path.
        prefer_ffn_overlap = (
            decode_hc
            and can_overlap
            and graph_branches_overlap()
            and x.shape[0] <= _MHC_SINGLE_WAVE_MAX_ROWS
        )
        # Packed CuTe decode or MegaMHC writes MegaMoE's FP8 activations and
        # scales directly; under CUDA-graph capture, forward_mega_moe stages
        # routing directly when live_token_mask is supplied and otherwise keeps
        # routing_out=None so stage_mega_moe_routing_inputs masks filler rows
        # via mega_moe_live_requests.
        ffn_staging = (
            self.ffn.mega_moe_staging_buffers(residual.shape[0])
            if (ffn_packed_weight is not None or not prefer_ffn_overlap)
            and not is_breakable_capture_active()
            else None
        )
        residual, x, ffn_mixes, ffn_quantized = _v41_hc_post_pre(
            residual,
            attn_pre,
            V41HCPost(
                x,
                post,
                comb,
                self.attn.mapping.attn.head_tp_group if defer_attn else None,
            ),
            hc_weights=(
                (
                    self.hc_ffn_fn
                    if self.hc_ffn_shifted_weight is None
                    else self.hc_ffn_shifted_weight
                ),
                self.hc_ffn_scale,
                self.hc_ffn_base,
            ),
            packed_weight=ffn_packed_weight,
            norm=self.ffn_norm,
            hc_norm_eps=self.norm_eps,
            hc_eps=self.hc_eps,
            sinkhorn_iters=self.hc_sinkhorn_iters,
            prefer_overlap=prefer_ffn_overlap,
            quantize_fp8=routed_out is not None,
            # The MoE router (bf16_mega_gate / gate) always reads BF16 x.
            store_y_bf16=True,
            fp8_staging=ffn_staging,
            routed_out=routed_out,
        )
        shared_quantized = None
        if x is None and _v41_shared_takes_fp8(self.ffn):
            # The shared expert's gate/up reads the input's group-32 codes.
            x, codes, scales = _v41_hc_input_fp8(
                residual, attn_pre, self.ffn_norm, scale_layout="canonical"
            )
            if codes is not None:
                shared_quantized = (codes, scales)
        if x is None:
            x = _v41_hc_input(residual, attn_pre, self.ffn_norm)
        ffn_overlap = (
            can_overlap
            and ffn_mixes is None
            and (decode_hc or not is_breakable_capture_active())
        )
        defer_moe = (
            decode_hc
            and allow_ffn_reduce_fusion
            and not self.ffn.owns_ep_communication
            and self.comm_manager.moe_output_all_reduced(ctx)
            # All V4.1 norms share storage metadata. Admission only inspects
            # the layout; execution uses the consumer's own weight and epsilon.
            # This topology preserves rows and produces contiguous BF16.
            # The next layer's attention join is prepared as this layer's.
            and _v41_supports_reduce_fusion(
                x,
                self.ffn_norm.weight,
                self.comm_manager.mapping.moe.tp_ep_group,
                self.hc_attn_shifted_weight,
            )
        )
        # The next layer's Engram rows read only its hash IDs and the table, so
        # they gather on the HC stream while the FFN runs. Both forks join
        # inside this layer's graph segment: the FFN holds no graph break.
        prefetch = engram_prefetch is not None and can_overlap
        _share_hc_residual(residual, self.hc_stream_fork, ffn_overlap)
        if prefetch:
            engram_prefetch.hash_ids.record_stream(self.engram_prefetch_fork.aux_stream)
        engram_rows = None
        with (
            self.engram_prefetch_fork.scope(enable=prefetch, overlap=True) as side,
            self.hc_stream_fork.scope(enable=ffn_overlap, overlap=True) as fork,
        ):
            if prefetch:
                with side.branch():
                    engram_rows = engram_prefetch.gather()
            # Submit independent coefficients before the sublayer, also in eager.
            with fork.branch():
                if ffn_mixes is None:
                    ffn_mixes = v41_hc_mixes(
                        residual,
                        self.hc_ffn_fn,
                        self.hc_ffn_scale,
                        self.hc_ffn_base,
                        self.norm_eps,
                        self.hc_eps,
                        self.hc_sinkhorn_iters,
                    )
            active_staging = None if ffn_quantized is None else ffn_staging
            x = self._forward_ffn(
                x,
                image_mask,
                ctx,
                defer_reduce=defer_moe,
                staging=active_staging,
                x_quantized=ffn_quantized if routed_out is not None else None,
                gate_rows=gate_rows,
                live_token_mask=(
                    live_token_mask if active_staging is not None else None
                ),
                shared_quantized=shared_quantized,
            )
            ffn_pre, post, comb = ffn_mixes
            if ffn_overlap:
                for tensor in (ffn_pre, post, comb):
                    tensor.record_stream(consumer)
            if prefetch:
                for tensor in engram_rows:
                    tensor.record_stream(consumer)
        x, addend = x if isinstance(x, tuple) else (x, None)
        return (
            residual,
            ffn_pre,
            V41HCPost(
                x,
                post,
                comb,
                self.comm_manager.mapping.moe.tp_ep_group if defer_moe else None,
                addend,
            ),
            captured,
            engram_rows,
        )

    def _forward_monokernel(
        self,
        hidden_states,
        pre_mix,
        positions,
        ctx,
        rows: V41RowPlan,
        pending_post: V41HCPost | V41HCJoined | None,
        capture_input: bool,
        join_next: bool,
    ):
        """The layer as one monokernel launch (a layer packed with the
        attention front): the front (projections, norms, RoPE and this
        step's SWA rows; an index or KV source's compressor and selection),
        the attention core, the output projections and the FFN half. The
        front's input is the previous launch's joined boundary, or the
        layer's residual streams (its own entry), or else the regular
        attention entry computes it. Any other layer runs the attention
        sublayer, then the FFN half as one launch from the attention's
        unreduced output. With ``join_next`` and a launch packed with the
        next layer's boundary, the launch also computes that boundary
        (``V41HCJoined``)."""
        join = join_next and self.monokernel.joins(self.layer_id)
        if self.monokernel.fronts(self.layer_id) and rows.keep_rows is None:
            if isinstance(pending_post, V41HCJoined):
                joined = pending_post

                def entry():
                    return (
                        hidden_states,
                        joined.x,
                        joined.codes,
                        joined.scales,
                        (joined.pre, joined.post, joined.comb),
                        (
                            (
                                joined.tap
                                if joined.tap is not None
                                else mhc_stream_mean(hidden_states)
                            )
                            if capture_input
                            else None
                        ),
                    )

                streams = None
            elif pending_post is None and self.monokernel.enters(
                self.layer_id, hidden_states.shape[0]
            ):
                # The front starts from the residual streams (its own entry).
                def entry():
                    return (
                        hidden_states,
                        None,
                        None,
                        None,
                        None,
                        mhc_stream_mean(hidden_states) if capture_input else None,
                    )

                streams = hidden_states, pre_mix
            else:

                def entry():
                    return self._front_entry(
                        hidden_states, pre_mix, pending_post, capture_input
                    )

                streams = None
            launched = self._launch_layer(
                ctx, rows, entry, streams, isinstance(pending_post, V41HCJoined), join
            )
            if launched is not None:
                outputs, captured = launched
                return self._launch_boundary(join, outputs, captured)
        residual, partial, (attn_pre, post, comb), _, captured = (
            self._attention_sublayer(
                hidden_states,
                pre_mix,
                positions,
                ctx,
                rows,
                pending_post=pending_post,
                capture_input=capture_input,
                decoder_view=None,
                partial_output=True,
            )
        )
        outputs = self.monokernel.run(
            self.layer_id, residual, partial, post, comb, attn_pre, join
        )
        return self._launch_boundary(join, outputs, captured)

    def _launch_boundary(self, join: bool, outputs, captured):
        """Return a launch's layer boundary: the residual, the FFN pre mix,
        the pending post (or with ``join`` the next layer's
        ``V41HCJoined``) and the input tap."""
        residual, ffn_pre, ffn_post, ffn_comb, out, *joined = outputs
        if join:
            residual2, pre2, post2, comb2, x2, codes, scales, tap = joined
            if self.monokernel.engram_joins(self.layer_id, x2.shape[0]):
                # The launch's join stores the tap before its Engram write.
                tap = None
            joined = V41HCJoined(x2, codes, scales, pre2, post2, comb2, tap)
            return residual2, ffn_pre, joined, captured
        return residual, ffn_pre, V41HCPost(out, ffn_post, ffn_comb, None), captured

    def _front_entry(self, hidden_states, pre_mix, pending_post, capture_input):
        """Compute a fronted layer's attention entry.

        The attention entry of a fronted layer the previous launch left no
        boundary for (the first layer, an Engram write or a stage end before
        it), as _attention_sublayer computes it: the completed residual, the
        attention input, its group-32 E4M3 codes and scales, the sublayer's
        (pre, post, comb) mixes and the input tap.
        """
        residual, x, mixes, _ = _v41_hc_post_pre(
            hidden_states,
            pre_mix,
            pending_post,
            hc_weights=(self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base),
            packed_weight=(
                self.hc_attn_packed_weight
                if hidden_states.shape[0] <= _MHC_ATTN_MAX_ROWS
                else None
            ),
            norm=self.attn_norm,
            hc_norm_eps=self.norm_eps,
            hc_eps=self.hc_eps,
            sinkhorn_iters=self.hc_sinkhorn_iters,
            prefer_overlap=False,
            quantize_fp8=False,
            store_y_bf16=True,
            fp8_staging=None,
        )
        captured = mhc_stream_mean(residual) if capture_input else None
        if mixes is None:
            mixes = v41_hc_mixes(
                residual,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                self.norm_eps,
                self.hc_eps,
                self.hc_sinkhorn_iters,
            )
        if x is None:
            x, codes, scales = _v41_hc_input_fp8(
                residual, pre_mix, self.attn_norm, scale_layout="canonical"
            )
        else:
            codes, scales = v41_quantize_fp8(x)
        return residual, x, codes, scales, mixes, captured

    def _launch_layer(
        self, ctx, rows: V41RowPlan, entry, streams, joined: bool, join: bool
    ):
        """Run a decode step's layer as one launch.

        The monokernel's layer launch from ``entry()``'s boundary, or with
        ``streams`` (the residual streams and incoming pre mix) from them,
        the front's entry computing the boundary; after a ``joined`` launch
        the front computes the boundary's mixes (a KV source's front also
        writes its compressed rows, an index source's selects its top-k
        rows). With ``join`` the launch ends with the next layer's
        boundary. Returns the launch's outputs (:meth:`run_layer`'s) and the
        input tap, or None when the rows are not the decode window (nothing
        ran).
        """
        attn = self.attn
        backend, mode = ctx.attn_backend, ctx.forward_mode
        positions, requests = rows.source.positions, rows.source.request_indices
        slots = backend.decode_swa_slots(positions, requests, mode)
        if slots is None:
            return None
        residual, x, codes, scales, mixes, captured = entry()
        swa = backend.cache_pool.swa(self.layer_id)
        select = compress = None
        if attn.compressor is not None:
            # The front writes this step's compressed rows, then scores them.
            compress = backend.fused_compressor_write(
                self.layer_id, positions, requests, mode
            )
        if attn.indexer is not None:
            # The index geometry builds on the auxiliary stream.
            stream = torch.cuda.current_stream()
            for event in self.monokernel.geometry_events:
                if event is not None:
                    stream.wait_event(event)
            select = backend.fused_index_selection(
                self.layer_id,
                positions,
                requests,
                mode,
                self.monokernel.selection_outputs(self.layer_id, positions.shape[0]),
            )
        # An index source's global selection is the buffers its front fills.
        swa_slots, swa_lens, glb, glb_slots, glb_lens = backend.decode_core_inputs(
            self.layer_id, positions, requests, mode
        )
        if glb is None:
            glb, glb_slots, glb_lens = self.monokernel.no_global(positions.shape[0])
        outputs = self.monokernel.run_layer(
            self.layer_id,
            codes,
            scales,
            positions,
            slots,
            swa,
            x,
            select,
            compress,
            streams,
            # The previous launch's join left the mixes to this front.
            mixes if joined and self.monokernel.front_mixes(self.layer_id) else None,
            residual,
            mixes,
            join,
            (
                swa,
                swa_slots,
                swa_lens,
                glb,
                glb_slots,
                glb_lens,
                attn._kernel_attn_sink(),
                positions,
                attn.rotary_emb.inverse_cos_sin_cache,
                attn.head_dim**-0.5,
            ),
        )
        return outputs, captured

    def _attention_sublayer(
        self,
        hidden_states,
        pre_mix,
        positions,
        ctx,
        rows: V41RowPlan,
        *,
        pending_post: V41HCPost | V41HCJoined | None,
        capture_input: bool,
        decoder_view: V41DecoderView | None,
        partial_output: bool,
        initial_stream: torch.Tensor | None = None,
    ):
        """Complete the pending post, then run the attention sublayer.

        Returns the completed residual, the attention output, its sublayer's
        (pre, post, comb) mixes, whether the output is still a TP partial, and
        the input tap. With ``partial_output`` the output always stays the
        rank's partial: the caller reduces it (a decode monokernel launch).
        """
        decode_hc = ctx.forward_mode.is_decode()
        can_overlap = (
            hidden_states.is_cuda
            and self.hc_stream_fork.aux_stream is not None
            and self.hc_stream_fork.aux_stream.device == hidden_states.device
        )
        # Restrict attention HC overlap to decode so prefill and mixed batches
        # never fork across an attention graph break, including during warmup.
        # The FFN fork stays within its segment and is available in every phase.
        attn_overlap = decode_hc and can_overlap
        attn_method = self.attn.wq_a_wkv.quant_method
        attn_quantize_fp8 = _quantize_attention_input(
            attn_method, self.hc_attn_shifted_weight, pending_post
        )
        # Above _MHC_ATTN_MEGA_MIN_ROWS on FP8 wq_a_wkv, MegaMHC FP8 feeds
        # DeepGEMM directly and avoids the overlapped local path and swizzled
        # quantization; platforms without MegaMHC still fall back to overlap.
        prefer_attn_overlap = (
            attn_overlap
            and graph_branches_overlap()
            and not (
                attn_quantize_fp8 and hidden_states.shape[0] >= _MHC_ATTN_MEGA_MIN_ROWS
            )
        )
        # Single-wave packed CuTe decode replaces MegaMHC/overlap on FP8 decode
        # attention up to _MHC_SINGLE_WAVE_MAX_ROWS; larger batches take
        # MegaMHC, while BF16 wq_a_wkv retains the _MHC_ATTN_MAX_ROWS cutoff.
        attn_packed_weight = (
            self.hc_attn_packed_weight
            if decode_hc
            and (
                (
                    attn_quantize_fp8
                    and hidden_states.shape[0] <= _MHC_SINGLE_WAVE_MAX_ROWS
                )
                or hidden_states.shape[0] <= _MHC_ATTN_MAX_ROWS
            )
            else None
        )
        # Skip y_bf16 stores when packed CuTe decode or a capable shifted FP8
        # join serves an FP8-only attention layer without BF16 readers.
        attn_hc_weight = (
            self.hc_attn_fn
            if self.hc_attn_shifted_weight is None
            else self.hc_attn_shifted_weight
        )
        attn_store_y_bf16 = not (
            attn_quantize_fp8
            and self.engram is None
            and not self.attn.reads_bf16_hidden_states(
                rows,
                ctx,
                has_hidden_fp8=True,
                decoder_view=decoder_view,
            )
            and (
                attn_packed_weight is not None
                or (
                    (not decode_hc or not prefer_attn_overlap)
                    and mhc_shifted_supports_elided_y_bf16(
                        hidden_states, attn_hc_weight
                    )
                )
            )
        )
        residual, x, attn_mixes, attn_quantized = _v41_hc_post_pre(
            hidden_states,
            pre_mix,
            pending_post,
            hc_weights=(
                attn_hc_weight,
                self.hc_attn_scale,
                self.hc_attn_base,
            ),
            packed_weight=attn_packed_weight,
            norm=self.attn_norm,
            hc_norm_eps=self.norm_eps,
            hc_eps=self.hc_eps,
            sinkhorn_iters=self.hc_sinkhorn_iters,
            prefer_overlap=prefer_attn_overlap,
            quantize_fp8=attn_quantize_fp8,
            store_y_bf16=attn_store_y_bf16,
            fp8_staging=None,
        )
        # The model applies Engram before entry. Taps read the completed stream
        # even when MegaMHC also prepared this attention's input and coefficients.
        captured = mhc_stream_mean(residual) if capture_input else None
        overlap = attn_overlap and attn_mixes is None
        consumer = torch.cuda.current_stream() if can_overlap else None
        _share_hc_residual(residual, self.hc_stream_fork, overlap)
        with self.hc_stream_fork.scope(enable=overlap, overlap=True) as fork:
            # Submit independent coefficients before the sublayer, also in eager.
            with fork.branch():
                if attn_mixes is None:
                    attn_mixes = v41_hc_mixes(
                        residual,
                        self.hc_attn_fn,
                        self.hc_attn_scale,
                        self.hc_attn_base,
                        self.norm_eps,
                        self.hc_eps,
                        self.hc_sinkhorn_iters,
                    )
            if isinstance(pending_post, V41HCJoined) and isinstance(
                attn_method, _ReferenceFp8LinearMethod
            ):
                # As _v41_hc_input_fp8 below: the launch quantized the input.
                attn_quantized = MXFP8Rows(
                    pending_post.codes, pending_post.scales, "rowwise"
                )
            if initial_stream is not None:
                # First shifted-HC mix is [1, 0, ...]. Engram, when present,
                # already updated this stream; the next mix is still learned.
                if isinstance(attn_method, _ReferenceFp8LinearMethod):
                    x, codes, scales = rmsnorm_quantize_fp8_group32(
                        initial_stream,
                        self.attn_norm.weight,
                        self.attn_norm.variance_epsilon,
                        scale_layout=(
                            "packed_int16"
                            if attn_method.projection_weight_scales is not None
                            and attn_method.projection_weight_scales.dtype
                            == torch.int16
                            else "canonical"
                        ),
                        return_normalized=True,
                        override=None,
                        solution=None,
                    )
                    attn_quantized = MXFP8Rows(codes, scales, "rowwise")
                else:
                    x = _norm(initial_stream, self.attn_norm)
            elif x is None and attn_quantized is None:
                if isinstance(
                    self.attn.wq_a_wkv.quant_method, _ReferenceFp8LinearMethod
                ):
                    x, codes, scales = _v41_hc_input_fp8(
                        residual,
                        pre_mix,
                        self.attn_norm,
                        scale_layout=_v41_hc_input_fp8_scale_layout(
                            residual, self.attn.wq_a_wkv.quant_method
                        ),
                    )
                    if codes is not None:
                        attn_quantized = MXFP8Rows(codes, scales, "rowwise")
                else:
                    x = _v41_hc_input(residual, pre_mix, self.attn_norm)
            # When the fused FP8 boundary elided y_bf16 on an FP8-only
            # attention layer, forward pending_post.x solely for shape, dtype,
            # and device metadata; wq_a_wkv reads attn_quantized directly.
            attn_x = pending_post.x if x is None else x
            # wo_b returns contiguous BF16 with these rows and hidden width;
            # CED narrows, while graph handoffs keep padding. HC mixes have
            # fixed contiguous FP32 layouts, sliced with residual below.
            # Unsupported fusion must not move all-reduce past the HC join.
            attn_rows = (
                rows.keep_rows.numel()
                if rows.keep_rows is not None
                else attn_x.shape[0]
            )
            defer_attn = partial_output or (
                decode_hc
                and self.attn.mapping.attn.head_tp_size > 1
                and _v41_supports_reduce_fusion(
                    attn_x if attn_x.shape[0] == attn_rows else attn_x[:attn_rows],
                    self.ffn_norm.weight,
                    self.attn.mapping.attn.head_tp_group,
                    self.hc_ffn_shifted_weight,
                )
            )
            x = self.attn(
                positions,
                attn_x,
                ctx,
                reduce_output=not defer_attn,
                hidden_fp8=attn_quantized,
                decoder_view=decoder_view,
            )
            attn_pre, post, comb = attn_mixes
            if overlap:
                for tensor in (attn_pre, post, comb):
                    tensor.record_stream(consumer)
        return residual, x, (attn_pre, post, comb), defer_attn, captured

    def _ffn_context(self, ctx: ForwardContext) -> ForwardContext:
        if ctx.query_shard is None:
            return ctx
        plan = _row_plan(self.layer_id, self.ced_decoder_start, ctx).query_shard
        # Attention keeps the encoder plan. CED's FFN owns the narrowed rows;
        # do not apply the enclosing stage's full-row sizing to its local plan.
        return replace(
            ctx,
            query_shard=plan,
            collective_num_tokens=None,
            collective_global_num_tokens=None,
        )

    def _forward_ffn(
        self,
        x,
        image_mask,
        ctx,
        *,
        defer_reduce: bool,
        staging: MegaMoEStagingBuffers | None,
        x_quantized=None,
        gate_rows=None,
        live_token_mask: torch.Tensor | None = None,
        shared_quantized=None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None] | DeferredExpertRows:
        """MoE output after its communication.

        With defer_reduce, the pending plain all-reduce over the MoE TPxEP
        group is left to the caller; admission guarantees one is required.
        ``staging`` holds the MegaMoE inputs MegaMHC already wrote for ``x``.
        ``live_token_mask`` marks live rows for direct-staged MegaGate during
        CUDA-graph capture. ``shared_quantized`` holds the shared expert's FP8
        input rows of ``x``.

        Returns:
            The MoE output. With a deferred reduction that fuses into the HC
            post (defers_all_reduce_to_mhc_post), the unreduced
            ``(routed, shared)`` instead (forward_normal_split), which that
            reduction adds itself; ``shared`` is None without a shared expert.
            A norm that can finalize the routes takes DeferredExpertRows instead.
        """
        ctx = self._ffn_context(ctx)
        # Fused EP returns this rank's rows, including an empty tensor on idle
        # ranks. HC residuals therefore stay local across dispatch/combine.
        if self.ffn.owns_ep_communication:
            if defer_reduce:
                raise ValueError(
                    "Expert-owned communication cannot defer its reduction"
                )
            counts = self.comm_manager.moe_tp_ep_group_scattered_num_tokens(ctx)
            return self.ffn(
                x,
                image_mask,
                sum(counts),
                max(counts),
                ctx=ctx if self.ffn.use_mega_moe else None,
                comm_manager=self.comm_manager if self.ffn.use_mega_moe else None,
                staging=staging,
                **({"x_quantized": x_quantized} if x_quantized is not None else {}),
                **({"gate_rows": gate_rows} if gate_rows is not None else {}),
                **(
                    {"live_token_mask": live_token_mask}
                    if live_token_mask is not None
                    else {}
                ),
            )
        if (
            staging is not None
            or x_quantized is not None
            or gate_rows is not None
            or live_token_mask is not None
        ):
            raise ValueError("Pre-staged MoE inputs require expert-owned communication")
        # DP ranks may mix image and text rows. Carry the routing mask in
        # the same gather as the activations; keep the wire width 16B aligned.
        gather_mask = (
            self.attn.mapping.attn.has_dp
            and not ctx.all_decode_or_idle
            and self.ffn.gate.bias_vl is not None
        )
        if gather_mask:
            width = x.shape[1]
            packed = x.new_zeros((x.shape[0], width + 8))
            packed[:, :width].copy_(x)
            if image_mask is not None:
                packed[:, width].copy_(image_mask)
            packed = self.comm_manager.pre_mlp_comm(packed, ctx)
            x = packed[:, :width].contiguous()
            # Local None means text-only rows, not that every peer is text-only.
            # Keep the gathered mask: another DP rank may contribute image rows.
            image_mask = packed[:, width].bool()
        else:
            local = x
            x = self.comm_manager.pre_mlp_comm(x, ctx)
            if x is not local:
                # The codes describe the local rows only.
                shared_quantized = None
        if gather_mask:
            shared_quantized = None
        total, maximum = self.comm_manager.get_num_tokens(ctx)
        all_reduced = self.comm_manager.moe_output_all_reduced(ctx)
        if defer_reduce and all_reduced and defers_all_reduce_to_mhc_post():
            # The deferred fused reduction reads the routed and shared outputs
            # from ordinary memory and adds them itself (V41HCPost.addend).
            # Expert-owned communication (MegaMoE) returned above.
            return self.ffn.forward_normal_split(
                x,
                image_mask,
                total,
                maximum,
                **(
                    {"shared_x_quantized": shared_quantized}
                    if shared_quantized is not None
                    else {}
                ),
            )
        if defer_reduce and all_reduced:
            top_k = self.ffn.deferred_top_k
            if top_k is not None and supports_all_reduce_mhc_norm(
                x,
                self.ffn_norm.weight,
                self.comm_manager.mapping.moe.tp_ep_group,
                routed_top_k=top_k,
            ):
                return self.ffn.forward_uncombined(
                    x, image_mask, total, maximum, shared_x_quantized=shared_quantized
                )
        target = None
        if x.shape[0] and all_reduced:
            # The routed + shared sum lands where the all-reduce reads it.
            target = _all_reduce_output(
                tuple(x.shape), x, self.comm_manager.mapping.moe.tp_ep_group
            )
        x = self.ffn(
            x,
            image_mask,
            total,
            maximum,
            ctx=None,
            comm_manager=None,
            out=target,
            **(
                {"shared_x_quantized": shared_quantized}
                if shared_quantized is not None
                else {}
            ),
        )
        if defer_reduce and all_reduced:
            return x
        x, _ = self.comm_manager.post_mlp_comm(x, None, ctx)
        return x


def _ced_decoder_start(config) -> int:
    """First decoder layer of the causal encoder-decoder split.

    The decoder's global KV is projected by its first layer from the encoder
    output and reused by every later layer, so that layer is the candidate
    source and the last KV owner: layers after it never run a compressor, so
    they can run on the narrowed decoder rows. Anything else is not the CED
    layout this model shortens.
    """
    layers = int(config.num_hidden_layers)
    owners = [int(layer) for layer in config.kv_source_layer_ids]
    if not owners:
        # A window-only stack (the DSpark draft) has no global KV and hence no
        # decoder to shorten; every layer runs on the full rows.
        return layers
    start = int(config.candidate_source_layer_id)
    if not 0 < start < layers or owners[-1] != start:
        raise ValueError(
            "V4.1 CED requires the candidate source to be the last KV owner"
        )
    return start


def _exchange_decoder_counts(num_rows: int, world_size: int) -> list[int]:
    counts = [0] * world_size
    torch.distributed.all_gather_object(
        counts,
        num_rows,
        group=pg_manager.get_process_group(
            "gloo", tuple(range(world_size)), name="v41_decoder_counts"
        ),
    )
    return counts


@dataclass
class V41RowState:
    """The row-shaped activations carried between forward stages.

    ``hidden`` is the HC residual stream ``[rows, hc_mult, hidden]`` and
    ``pre_mix`` its ``[rows, hc_mult]`` fp32 input mix; ``positions`` and the
    optional ``image_mask`` describe the same rows. ``hashes`` and
    ``engram_token_mask`` are present only while a later layer runs Engram.
    ``captured`` holds the DSpark taps taken so far, one ``[rows, hidden]``
    tensor per tap layer. The prefill graph allocates a zero state of a fixed
    row count as the decoder graph's input (``allocate_decoder_state``) and
    lands each forward's narrowed state into it (``land_into``).
    Every stage completes its last HC post before handing this state off,
    except in a non-narrowing decode-only step: a decode monokernel launch
    computes the next stage's first attention boundary (``V41HCJoined``), and
    an ordinary unreduced decode post (``V41HCPost`` with
    ``reduce_group=None``) carries across the encoder/source/decoder
    boundaries when no peer is prefilling and the next layer has no Engram, so
    it fuses into the consumer's attention boundary. Neither step narrows rows
    or lands into a fixed-row state (``land_into`` rejects any non-None
    ``pending``), so pending posts, joined boundaries and communication never
    enter fixed graph input buffers.
    """

    hidden: torch.Tensor
    pre_mix: torch.Tensor
    positions: torch.Tensor
    image_mask: torch.Tensor | None
    hashes: torch.Tensor | None
    engram_token_mask: torch.Tensor | None
    captured: list[torch.Tensor]
    # Unfinished decode boundary carried across non-narrowing stages
    # (monokernel V41HCJoined or unreduced V41HCPost).
    pending: V41HCPost | V41HCJoined | None = None
    # Per-step live-row bool mask for decode CUDA-graph direct-staged MegaGate;
    # decode-only, never narrowed or landed in fixed prefill states.
    live_token_mask: torch.Tensor | None = None

    @property
    def rows(self) -> int:
        return int(self.hidden.shape[0])

    def _tensors(self) -> list[torch.Tensor | None]:
        return [
            self.hidden,
            self.pre_mix,
            self.positions,
            self.image_mask,
            self.hashes,
            self.engram_token_mask,
            *self.captured,
        ]

    def _rebuilt(self, tensors: list[torch.Tensor | None]) -> V41RowState:
        hidden, pre_mix, positions, image_mask, hashes, mask, *captured = tensors
        return V41RowState(
            hidden,
            pre_mix,
            positions,
            image_mask,
            hashes,
            mask,
            list(captured),
        )

    def select_rows(self, rows: torch.Tensor | slice) -> V41RowState:
        return self._rebuilt([None if t is None else t[rows] for t in self._tensors()])

    def leading(self, rows: int) -> V41RowState:
        """The first ``rows`` rows of every tensor, as views."""
        return self.select_rows(slice(rows))

    def encoder_replay_view(self) -> V41RowState:
        """Borrow the activations rewritten by this encoder graph on every replay.

        Positions, masks and Engram hashes already refer to the runner's inputs.
        Narrowing consumes the graph-pool tensors before another graph uses the
        pool. A graph decoder first lands all retained rows in its own inputs.
        """
        return replace(
            self,
            hidden=weak_ref_tensor(self.hidden),
            pre_mix=weak_ref_tensor(self.pre_mix),
            captured=[weak_ref_tensor(tap) for tap in self.captured],
        )

    def land_into(self, dst: V41RowState) -> None:
        """Copy this state into the leading rows of ``dst`` and zero its tail.

        ``dst`` is a fixed-row static state (see ``allocate_decoder_state``);
        the two must agree on which optional tensors are present.
        """
        rows = self.rows
        if rows > dst.rows:
            raise ValueError(
                f"V4.1 row state of {rows} rows exceeds the {dst.rows}-row target"
            )
        if self.pending is not None:
            raise ValueError("V4.1 joined boundaries do not land in a fixed state")
        if self.live_token_mask is not None:
            raise ValueError("V4.1 decode live masks do not land in a fixed state")
        if len(self.captured) != len(dst.captured):
            raise ValueError("V4.1 row states disagree on tap layout")
        pairs = tuple(zip(self._tensors(), dst._tensors(), strict=True))
        if any((src is None) != (target is None) for src, target in pairs):
            raise ValueError("V4.1 row states disagree on their optional tensors")
        for src, target in pairs:
            if src is None:
                continue
            target[:rows].copy_(src)
            if rows < target.shape[0]:
                target[rows:].zero_()


class DeepseekV41Model(nn.Module):
    def __init__(
        self,
        config,
        mapping: Mapping,
        quant_config: QuantizationConfig | None,
        prefix: str,
        host_table: bool,
    ):
        super().__init__()
        self.random_prefill_gate = envs.TOKENSPEED_DSV41_PREFILL_RANDOM_MEGA_GATE.get()
        self.random_decode_gate = envs.TOKENSPEED_DSV41_DECODE_RANDOM_MEGA_GATE.get()
        if (self.random_prefill_gate or self.random_decode_gate) and (
            not get_moe_backend().is_mega_moe()
            or envs.TOKENSPEED_MOE_ROUTING_SIMULATION.get()
        ):
            raise ValueError(
                "Native random MegaGate requires MegaMoE and an unset TOKENSPEED_MOE_ROUTING_SIMULATION"
            )
        if mapping.pp_size != 1:
            raise NotImplementedError("V4.1 full-prompt baseline requires PP=1")
        # Every GPU serves the same requests: attention TP and the MoE TPxEP
        # group both span every GPU.
        full_tp = (
            not mapping.attn.has_dp and mapping.attn.tp_size == mapping.moe.tp_ep_size
        )
        # One GPU per attention-DP rank: attention and dense run TP1, so each
        # GPU owns its token rows. Each MoE gathers every GPU's rows over the
        # MoE TPxEP group and reduce-scatters the partial sums back
        # (CommManager.pre_moe_comm/post_moe_comm), the same exchange whether
        # the group splits the experts (EP) or their intermediate dimension
        # (TP); MoE TP is admitted when the group spans every GPU.
        per_gpu_dp = mapping.attn.tp_size == mapping.dense.tp_size == 1 and (
            mapping.moe.tp_size == 1 or mapping.moe.tp_ep_size == mapping.world_size
        )
        if not (full_tp or per_gpu_dp):
            raise NotImplementedError(
                "V4.1 supports full TP (attention TP and the MoE TPxEP group over "
                "every GPU) or per-GPU attention DP (attention/dense TP1, MoE split "
                "by experts or over an MoE TPxEP group of every GPU)"
            )
        if mapping.attn.has_dp and not (
            get_moe_backend().is_gluon_petit() or get_moe_backend().is_mega_moe()
        ):
            if not global_server_args_dict["disable_prefill_graph"]:
                raise ValueError("V4.1 per-GPU DP requires --disable-prefill-graph")
            # Forward and scheduler threads must not interleave collectives
            # on the scheduler's shared CPU communicator.
            pg_manager.init_process_group(
                tuple(range(mapping.world_size)),
                backend="gloo",
                name="v41_decoder_counts",
            )
        if config.hc_mult != 4 or config.hc_sinkhorn_iters < 1:
            raise ValueError(
                "V4.1 requires four HC copies and at least one Sinkhorn iteration"
            )
        if config.num_hash_layers != 0:
            raise ValueError("V4.1 uses learned MoE routing, not V4 hash routing")
        if (
            any(
                n % mapping.attn.head_tp_size
                for n in (
                    config.num_attention_heads,
                    config.o_groups,
                    config.index_n_heads,
                )
            )
            or config.num_attention_heads % config.o_groups
        ):
            raise ValueError(
                "Attention/index heads and output groups must divide across head TP"
            )
        if (
            config.num_hidden_layers < 1
            or len(config.compress_ratios) < config.num_hidden_layers
        ):
            raise ValueError("V4.1 layer count and compression ratios disagree")
        self.config, self.mapping = config, mapping
        self.expert_placement = get_global_expert_location_metadata()
        self.pp_start_layer, self.pp_end_layer = 0, config.num_hidden_layers
        self.engram_hash = None
        self.dspark_capture_layers = ()
        self.ced_decoder_start = _ced_decoder_start(config)
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            params_dtype=torch.bfloat16,
            org_num_embeddings=None,
            padding_size=64,
            quant_config=None,
            prefix=add_prefix("embed_tokens", prefix),
            tp_rank=mapping.attn.tp_rank,
            tp_size=mapping.attn.tp_size,
            tp_group=mapping.attn.tp_group,
            use_presharded_weights=False,
        )
        device = self.embed_tokens.weight.device
        self.engram_group: EngramGroup | PeerEngramGroup | None = None
        engram_storage: EngramStorage = None
        group_size = global_server_args_dict["engram_group_size"]
        if group_size is not None and config.engram_layer_ids:
            # A file-store group can span independent CUDA engines. Peer fetch
            # within one engine uses its existing device process group.
            store_path = global_server_args_dict["engram_group_store"]
            if store_path is None:
                self.engram_group = PeerEngramGroup(
                    pg_manager.get_device_process_group(mapping.world_group),
                    device,
                    columns=(config.engram_max_ngram_size - 1) * config.engram_n_heads,
                    capacity=max(
                        global_server_args_dict["max_prefill_tokens"],
                        global_server_args_dict["max_num_seqs"],
                    ),
                )
            else:
                namespace = (
                    f"group-{mapping.rank // group_size}"
                    if group_size < mapping.world_size
                    else None
                )
                self.engram_group = EngramGroup(
                    group_size,
                    store_path,
                    device,
                    host=host_table,
                    namespace=namespace,
                )
            engram_storage = self.engram_group
        elif host_table and config.engram_layer_ids:
            engram_storage = resolve_engram_host_alloc(mapping.attn.tp_size)
        self.engram_host_layout: str | None = (
            engram_storage.layout
            if isinstance(engram_storage, EngramHostAlloc)
            else None
        )
        self.aux_stream = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
        # HC must also overlap the attention/index and shared-expert branches.
        self.hc_stream = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
        # Dedicated stream for staged EPLB load updates so joining inside a
        # fused MegaMoE layer never stalls unjoined cross-layer work on
        # aux_stream.
        self.eplb_load_stream = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
        self.layers = nn.ModuleList(
            [
                DeepseekV41DecoderLayer(
                    config,
                    mapping,
                    layer_id,
                    self.ced_decoder_start,
                    quant_config,
                    add_prefix(f"layers.{layer_id}", prefix),
                    self.aux_stream,
                    self.hc_stream,
                    engram_storage,
                    eplb_load_stream=self.eplb_load_stream,
                )
                for layer_id in range(config.num_hidden_layers)
            ]
        )
        first_ffn = self.layers[0].ffn
        self.masked_decode_gate = first_ffn.routed_fp8_input_buffers and (
            self.random_decode_gate
            or (
                first_ffn.topk.topk_config.router_topk == "fused"
                and not first_ffn.topk.simulate_routing
            )
        )
        if self.random_decode_gate and not self.masked_decode_gate:
            raise ValueError(
                "Decode random MegaGate requires a backend with direct routed FP8 inputs"
            )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # The decoder view keeps at most a prompt's last window per extend
        # request (and one row per decode request), which bounds the rows the
        # decoder stage can see for a given request count.
        self.max_decoder_rows_per_request = int(config.sliding_window)
        # Engram history only travels past the narrowing while a decoder
        # layer still reads it.
        self.decoder_uses_engram = any(
            layer_id > self.ced_decoder_start for layer_id in config.engram_layer_ids
        )
        # Set when --decode-monokernel launches the layers' FFN halves.
        self.monokernel: DeepseekV41Monokernel | None = None

    def initialize_engram(self, tokenizer) -> None:
        """Initialize the hash constants and publish shared tables after weight loading."""
        if self.engram_hash is not None:
            raise RuntimeError("Engram tokenizer is already initialized")
        if self.config.engram_layer_ids:
            self.engram_hash = EngramHashState(
                self.config, tokenizer, self.embed_tokens.weight.device
            )
        if isinstance(self.engram_group, EngramGroup):
            # Some loaders fill parameters again after post_load_weights.
            # Only convert immutable shards once those writes are final.
            self.engram_group.publish_loaded(
                mxfp8_tables=(
                    layer.engram.embed
                    for layer in self.layers
                    if layer.engram is not None and layer.engram.uses_mxfp8_rows
                )
            )
        elif self.engram_group is not None:
            self.engram_group.publish_loaded()

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
        input_embeds: torch.Tensor | None,
        pp_inbound: PPStageState | None,
        *,
        engram_hash_ids: torch.Tensor | None,
        engram_token_mask: torch.Tensor | None,
        image_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        """Run all layers and return normalized [T,hidden] plus optional hidden capture.

        Prepared Engram hashes/mask describe the input rows: replicated without
        QCP, or this rank's contiguous shard under QCP. Backend metadata retains
        the complete packed span. image_mask marks image-span rows; None uses
        text routing. pp_inbound must be None; draft and memory-only/CED
        invocations are unsupported. The four stages below are the whole
        forward; the prefill graph calls them individually.
        """
        if ctx.query_shard is not None and (
            image_mask is not None or input_embeds is not None
        ):
            raise NotImplementedError(
                "V4.1 model QCP currently accepts text token IDs only"
            )
        if input_ids.numel() == 0 and ctx.query_shard is None:
            if self.mapping.attn.has_dp:
                hidden = self.embed_tokens.weight.new_empty(
                    (0, self.config.hc_mult, self.config.hidden_size)
                )
                pre_mix = torch.empty(
                    (0, self.config.hc_mult), dtype=torch.float32, device=hidden.device
                )
                counts = None
                for index, layer in enumerate(self.layers):
                    # Match both eager CED stages on active peers. Idle ranks
                    # still participate in their expert collectives with zero rows.
                    if index in (self.ced_decoder_start, self.ced_decoder_start + 1):
                        counts = self.decoder_collective_counts(ctx, 0)
                    with report_collective_sizing(ctx, 0, counts):
                        hidden, pre_mix, _, _, _ = layer(
                            hidden,
                            pre_mix,
                            positions,
                            image_mask,
                            ctx,
                            pending_post=None,
                            allow_ffn_reduce_fusion=False,
                            capture_input=False,
                            engram_prefetch=None,
                        )
            return (
                self.embed_tokens.weight.new_empty((0, self.config.hidden_size)),
                None,
            )
        backend = ctx.attn_backend
        if self.monokernel is not None:
            self.monokernel.start_step()
        backend.begin_indexer_forward()
        # Decode builds the index sources' geometry on the auxiliary stream,
        # off the index layers' chains, and joins the builds at the end.
        geometry_builds = [] if ctx.forward_mode.is_decode() else None
        if self.monokernel is not None:
            # A fronted index source waits for the builds before its selection.
            self.monokernel.geometry_events = (
                geometry_builds if geometry_builds is not None else []
            )
        if geometry_builds is not None:
            geometry_builds.append(
                self._index_geometry_branch(
                    lambda: backend.prepare_decode_index_geometry(
                        ctx.forward_mode, index_heads=self.config.index_n_heads
                    )
                )
            )
        state = self.encoder_forward(
            input_ids,
            positions,
            ctx,
            input_embeds,
            pp_inbound,
            engram_hash_ids=engram_hash_ids,
            engram_token_mask=engram_token_mask,
            image_mask=image_mask,
        )
        candidate_events: list[torch.cuda.Event] = []
        if geometry_builds is not None and self.ced_decoder_start < len(self.layers):
            source_attn = self.layers[self.ced_decoder_start].attn
            source_attn._deferred_candidate_events = candidate_events
            try:
                state = self.narrowing_forward(state, ctx)
            finally:
                source_attn._deferred_candidate_events = None
            geometry_builds.extend(candidate_events)
        else:
            state = self.narrowing_forward(state, ctx)
        if geometry_builds is not None:
            # After the candidate source published its blocks (or queued their
            # deferred extraction on aux_stream); the build is ordered after
            # them on aux_stream and overlaps the layers before Reindex.
            geometry_builds.append(
                self._index_geometry_branch(
                    lambda: backend.prepare_reindex_index_geometry(
                        ctx.forward_mode, index_heads=self.config.index_n_heads
                    )
                )
            )
        if candidate_events and any(
            layer.attn.is_index_source
            and layer.attn.stream_fork.aux_stream is not self.aux_stream
            for layer in self.layers[self.ced_decoder_start + 1 :]
        ):
            for done in candidate_events:
                torch.cuda.current_stream().wait_event(done)
        hidden, captured = self.decoder_forward(state, ctx)
        if self.monokernel is not None:
            self.monokernel.finish_step()
        output = self.finish_forward(hidden, captured, ctx)
        if geometry_builds is not None:
            for done in geometry_builds:
                if done is not None:
                    torch.cuda.current_stream().wait_event(done)
        backend.end_indexer_forward()
        if ctx.target_capture_sink is not None and output[1] is not None:
            for capture_idx, tap in enumerate(output[1]):
                ctx.target_capture_sink.on_target_capture(capture_idx, tap)
        return output

    def _index_geometry_branch(self, build) -> torch.cuda.Event | None:
        """Run ``build`` on the auxiliary stream after the main stream's queued work.

        The main stream does not wait here: index layers read the geometry on
        the auxiliary stream, which orders them after it. A scoring call on
        another stream waits through the index metadata's ready events; the
        selection table and lengths carry none, so any other reader of them
        must run on the auxiliary stream. Returns the branch's completion
        event, which the forward joins at its end so no capture leaves it
        unjoined. Without an auxiliary stream (CPU) the build runs in place
        and there is nothing to join.
        """
        if self.aux_stream is None:
            build()
            return None
        main = torch.cuda.current_stream()
        fork = torch.cuda.Event()
        fork.record(main)
        with torch.cuda.stream(self.aux_stream):
            self.aux_stream.wait_event(fork)
            build()
            done = torch.cuda.Event()
            done.record(self.aux_stream)
        return done

    def _engram_prefetch(
        self,
        next_layer_id: int,
        state: V41RowState,
        *,
        stage_end: int,
    ) -> EngramPrefetch | None:
        """Build a prefetch request when the next layer serves MXFP8 rows.

        Args:
            next_layer_id: Index of the following layer in ``self.layers``.
            state: Current stage row state supplying Engram hash IDs.
            stage_end: Exclusive upper layer bound for the current stage.

        Returns:
            An ``EngramPrefetch`` for ``self.layers[next_layer_id]`` when it
            falls inside ``stage_end`` and serves MXFP8 rows, or None.
        """
        if next_layer_id >= stage_end:
            return None
        next_engram = self.layers[next_layer_id].engram
        if next_engram is None:
            return None
        next_hashes = state.hashes[:, next_engram.layer_hash_index]
        if not next_engram.serves_mxfp8_rows(next_hashes):
            return None
        return EngramPrefetch(next_engram, next_hashes)

    def _run_layer(
        self,
        layer: DeepseekV41DecoderLayer,
        hidden: torch.Tensor,
        pre_mix: torch.Tensor,
        state: V41RowState,
        ctx: ForwardContext,
        captured: list[torch.Tensor],
        pending_post: V41HCPost | V41HCJoined | None,
        engram_rows: tuple[torch.Tensor, torch.Tensor] | None,
        *,
        stage_end: int,
        initial_stream: torch.Tensor | None = None,
        gate_rows: V41GateRows | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        V41HCPost | V41HCJoined | None,
        tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        """Finish an incoming post before Engram; capture the input after it.

        ``engram_rows`` are this layer's Engram MXFP8 rows when the previous
        layer gathered them beside its FFN. Returns the next layer's rows when
        this layer gathered them: only a stage's own next layer, whose hashes
        describe the same rows. A decode monokernel launch before an Engram
        layer writes the Engram itself and hands the layer its boundary.
        """
        if layer.engram is not None and not isinstance(pending_post, V41HCJoined):
            # An unreduced hc=4 V41HCPost on CUDA fuses directly into Engram's
            # normalized dot-product gate without materializing the post-mapped
            # streams in HBM; other cases finish the post first and update the
            # freshly allocated HC buffer in place.
            fuse_engram_post = (
                isinstance(pending_post, V41HCPost)
                and pending_post.reduce_group is None
                and pending_post.addend is None
                and hidden.is_cuda
                and hidden.shape[-2] == 4
            )
            owned_hidden = (
                not fuse_engram_post
                and isinstance(pending_post, V41HCPost)
                and pending_post.reduce_group is None
            )
            engram_mhc_post = None
            if fuse_engram_post:
                engram_mhc_post = (
                    pending_post.x,
                    pending_post.post,
                    pending_post.comb,
                )
                pending_post = None
            elif pending_post is not None:
                hidden = pending_post.finish(hidden)
                pending_post = None
            hidden = layer.engram(
                hidden,
                state.hashes[:, layer.engram.layer_hash_index],
                state.engram_token_mask,
                query_shard=(
                    _row_plan(layer.layer_id, self.ced_decoder_start, ctx).source_shard
                    if ctx.query_shard is not None
                    else None
                ),
                prefetched=engram_rows,
                **({"out": hidden} if owned_hidden else {}),
                **(
                    {"mhc_post": engram_mhc_post} if engram_mhc_post is not None else {}
                ),
            )
            if initial_stream is not None:
                initial_stream = hidden[:, 0, :]
        following = (
            self.layers[layer.layer_id + 1]
            if layer.layer_id + 1 < len(self.layers)
            else None
        )
        engram_join = (
            following is not None
            and following.engram is not None
            and state.hashes is not None
            and self.monokernel is not None
            and self.monokernel.engram_joins(layer.layer_id, hidden.shape[0])
            and self.monokernel.serves(ctx, hidden.shape[0], state.image_mask)
        )
        if engram_join:
            self.monokernel.engram_inputs = (
                state.hashes[:, following.engram.layer_hash_index],
                state.engram_token_mask,
            )
        engram_prefetch = self._engram_prefetch(
            layer.layer_id + 1, state, stage_end=stage_end
        )
        hidden, pre_mix, pending_post, tap, next_rows = layer(
            hidden,
            pre_mix,
            state.positions,
            state.image_mask,
            ctx,
            pending_post=pending_post,
            **(
                {"initial_stream": initial_stream} if initial_stream is not None else {}
            ),
            # Stage handoffs and Engram require a complete HC stream. Admit
            # deferred reduction only when the next input can consume it fused.
            allow_ffn_reduce_fusion=(
                layer.layer_id + 1 < stage_end
                and (following.engram is None or engram_join)
            )
            # The last decode launch can end with the final norm.
            or (
                following is None
                and stage_end == len(self.layers)
                and self.monokernel is not None
                and self.monokernel.serves(ctx, hidden.shape[0], state.image_mask)
            ),
            capture_input=layer.layer_id in self.dspark_capture_layers,
            engram_prefetch=engram_prefetch,
            **({"gate_rows": gate_rows} if gate_rows is not None else {}),
            **(
                {"live_token_mask": state.live_token_mask}
                if state.live_token_mask is not None
                else {}
            ),
        )
        if tap is not None:
            captured.append(tap)
        return hidden, pre_mix, pending_post, next_rows

    def _gate_rows(self, ctx, positions, image_mask):
        if ctx.forward_mode.is_extend() and self.random_prefill_gate:
            valid = positions >= 0
            random = True
        elif ctx.forward_mode.is_decode() and self.masked_decode_gate:
            if (
                image_mask is not None
                and not self.random_decode_gate
                and self.layers[0].ffn.gate.bias_vl is not None
            ):
                return None
            # Input positions pad with zero. The device metadata uses request -1
            # for filler rows, including in a packed verification graph.
            metadata = ctx.attn_backend.query_metadata(ctx.forward_mode)
            valid = metadata.request_indices >= 0
            random = self.random_decode_gate
        else:
            return None
        return self._make_gate_rows(valid, random=random)

    def _make_gate_rows(self, valid: torch.Tensor, *, random: bool) -> V41GateRows:
        counts = None
        if self.layers[0].ffn.static_dispatch is not None:
            counts = torch.ones(
                self.config.n_routed_experts, device=valid.device, dtype=torch.int32
            )
        return V41GateRows(valid, self.mapping.moe.ep_rank if random else None, counts)

    def _decode_live_token_mask(
        self,
        ctx: ForwardContext,
        hidden: torch.Tensor,
        image_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Build or return one per-step live-row mask for captured MegaGate.

        Unpacked decode captures derive the mask from persistent
        ``metadata.request_indices >= 0`` (``-1`` on padded filler rows).
        Packed captures (``ctx.decode_query_indptr is not None``) use the
        persistent CSR-bounded live-row mask (``ctx.decode_live_rows`` or
        ``ctx.adaptive_verify_layout.live_rows``) because packed refreshes
        assign nonnegative request indices to padded request anchors.

        Args:
            ctx: Current forward context.
            hidden: Local decode residual tensor shaped ``[rows, ...]``.
            image_mask: Optional image-row mask.

        Returns:
            Contiguous boolean ``[rows]`` tensor on ``hidden.device`` during
            decode CUDA-graph capture when direct-staged MegaGate applies,
            else None.
        """
        rows = hidden.shape[0]
        device = hidden.device
        if (
            not ctx.forward_mode.is_decode()
            or not hidden.is_cuda
            or not torch.cuda.is_current_stream_capturing()
            or rows < MEGA_GATE_MIN_TOKENS
            or not self.layers
            or self._joins_stages(ctx, rows, image_mask)
        ):
            return None
        first_layer = self.layers[0]
        if (
            not first_layer._admits_mega_moe_fp8_staging(
                rows, decode_hc=True, is_cuda=hidden.is_cuda, device=device
            )
            or first_layer.ffn.gate.weight.device != device
            or first_layer.ffn._fused_router_kwargs(image_mask) is None
        ):
            return None
        if ctx.decode_query_indptr is not None:
            live_rows = ctx.decode_live_rows
            if live_rows is None and ctx.adaptive_verify_layout is not None:
                live_rows = ctx.adaptive_verify_layout.live_rows
            if (
                live_rows is None
                or live_rows.shape != (rows,)
                or live_rows.dtype != torch.bool
                or live_rows.device != device
                or not live_rows.is_contiguous()
            ):
                return None
            return live_rows
        metadata = ctx.attn_backend.query_metadata(ctx.forward_mode)
        if (
            metadata.request_indices.shape != (rows,)
            or metadata.request_indices.device != device
        ):
            return None
        return (metadata.request_indices >= 0).contiguous()

    def _prepare_prefill_stage(self, ctx, rows, *, decoder):
        backend = ctx.attn_backend
        if (
            isinstance(backend, DeepseekV41AttentionBackend)
            and self.layers[0].attn.fused_q_weight is not None
        ):
            backend.prepare_prefill_stage(ctx, rows, decoder=decoder)

    def _joins_stages(self, ctx: ForwardContext, rows: int, image_mask) -> bool:
        """Whether a stage's last launch computes the next stage's boundary.

        Whether a launch at a stage's end computes the next stage's first
        attention boundary: a decode monokernel step, which narrows no rows.
        """
        return self.monokernel is not None and self.monokernel.serves(
            ctx, rows, image_mask
        )

    def _carries_decode_post(
        self,
        pending_post: V41HCPost | V41HCJoined | None,
        ctx: ForwardContext,
        *,
        next_layer_id: int,
    ) -> bool:
        """Return whether an unreduced decode post carries across stages.

        Restricted to decode-only rounds (not a decode rank joining a
        prefilling DP peer's captured decoder), outside breakable capture,
        when the next stage's first layer exists without Engram.

        Args:
            pending_post: Pending post from the finishing stage, if any.
            ctx: Current forward context.
            next_layer_id: First layer index of the consuming stage.

        Returns:
            True when ``pending_post`` is an unreduced ``V41HCPost`` eligible
            to carry into ``self.layers[next_layer_id]``.
        """
        return (
            isinstance(pending_post, V41HCPost)
            and pending_post.reduce_group is None
            and ctx.forward_mode.is_decode()
            and (ctx.global_num_tokens is None or ctx.all_decode_or_idle)
            and not is_breakable_capture_active()
            and next_layer_id < len(self.layers)
            and self.layers[next_layer_id].engram is None
        )

    def _decoder_starts_at_source(self, ctx: ForwardContext) -> bool:
        """Encoder and decoder must agree on this entry regardless of bucket size."""
        backend = ctx.attn_backend
        if not isinstance(
            backend, DeepseekV41AttentionBackend
        ) or self.ced_decoder_start == len(self.layers):
            return False
        source = self.layers[self.ced_decoder_start]
        if source.engram is not None or source.attn.compress_ratio != 1:
            return False
        if backend.prefill_stage is not None:
            return (
                source.attn.fused_q_weight is not None
                and self.mapping.attn.tp_size == 1
                and self.mapping.dense.tp_size == self.mapping.moe.tp_size == 1
            )
        # Attention TP: the decoder graph runs the source on the retained rows
        # through the split prefill attention.
        return (
            not global_server_args_dict["disable_prefill_graph"]
            and ctx.forward_mode.is_extend_or_mixed()
            and ctx.query_shard is None
            and not self.mapping.attn.has_dp
            and self.mapping.attn.tp_size > 1
            and source.attn.split_prefill_supported(backend)
        )

    def encoder_forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
        input_embeds: torch.Tensor | None,
        pp_inbound: PPStageState | None,
        *,
        engram_hash_ids: torch.Tensor | None,
        engram_token_mask: torch.Tensor | None,
        image_mask: torch.Tensor | None,
    ) -> V41RowState:
        """Embed and run the layers below the candidate source, one row per token."""
        ctx.attn_backend.begin_indexer_stage()
        if pp_inbound is not None:
            raise NotImplementedError("V4.1 baseline does not accept pipeline state")
        if input_ids.ndim != 1 or positions.shape != input_ids.shape:
            raise ValueError(
                "V4.1 expects packed one-dimensional token IDs and positions"
            )
        hashes = engram_hash_ids
        if self.config.engram_layer_ids:
            if hashes is None or engram_token_mask is None:
                raise RuntimeError(
                    "Engram requires prepared hash IDs and current token mask"
                )
            expected = (
                input_ids.numel(),
                len(self.config.engram_layer_ids),
                (self.config.engram_max_ngram_size - 1) * self.config.engram_n_heads,
            )
            if (
                hashes.shape != expected
                or hashes.dtype != torch.int64
                or engram_token_mask.shape != input_ids.shape
                or engram_token_mask.dtype != torch.bool
            ):
                raise ValueError(
                    "Engram prepared hashes/mask have the wrong shape or dtype"
                )
        # Distributed or quantized embedding must complete its own lookup before
        # mHC. The replicated dense table can gather directly into the streams.
        table = (
            self.embed_tokens.replicated_dense_table()
            if input_embeds is None
            and input_ids.device.type == "npu"
            and current_platform().is_ascend_950
            else None
        )
        if table is not None:
            from tokenspeed_kernel.ops.residual import mhc_embedding

            h, pre_mix = mhc_embedding(
                table,
                input_ids,
                self.config.hc_mult,
                self.embed_tokens.num_embeddings_padded,
            )
        else:
            entry = None
            if (
                input_embeds is None
                and ctx.query_shard is None
                and self._joins_stages(ctx, input_ids.numel(), image_mask)
            ):
                # Every row read from its owner's shard, repeated a stream.
                entry = self.monokernel.entry(input_ids)
            if entry is not None:
                h, pre_mix = entry
            else:
                h = (
                    self.embed_tokens(input_ids, query_shard=ctx.query_shard)
                    if input_embeds is None
                    else input_embeds
                )
                if h.shape != (input_ids.numel(), self.config.hidden_size):
                    raise ValueError("V4.1 input embeddings have the wrong shape")
                if _uses_mhc_kernels(h):
                    from tokenspeed_kernel.ops.residual import mhc_init

                    h, pre_mix = mhc_init(h, self.config.hc_mult)
                else:
                    h = h.unsqueeze(1).repeat(1, self.config.hc_mult, 1)
                    pre_mix = torch.zeros(
                        h.shape[:2], dtype=torch.float32, device=h.device
                    )
                    pre_mix[:, 0] = 1
        live_token_mask = self._decode_live_token_mask(ctx, h, image_mask)
        state = V41RowState(
            h,
            pre_mix,
            positions,
            image_mask,
            hashes,
            engram_token_mask,
            [],
            live_token_mask=live_token_mask,
        )
        self._prepare_prefill_stage(ctx, state.rows, decoder=False)
        pending_post = None
        join = self._joins_stages(ctx, input_ids.numel(), image_mask)
        engram_rows = None
        gate_rows = self._gate_rows(ctx, positions, image_mask)
        for layer in self.layers[: self.ced_decoder_start]:
            h, pre_mix, pending_post, engram_rows = self._run_layer(
                layer,
                h,
                pre_mix,
                state,
                ctx,
                state.captured,
                pending_post,
                engram_rows,
                stage_end=len(self.layers) if join else self.ced_decoder_start,
                initial_stream=(
                    h[:, 0, :]
                    if layer.layer_id == 0
                    and h.device.type == "npu"
                    and current_platform().is_ascend_950
                    else None
                ),
                gate_rows=gate_rows,
            )
        carry_decode_post = not self._decoder_starts_at_source(
            ctx
        ) and self._carries_decode_post(
            pending_post, ctx, next_layer_id=self.ced_decoder_start
        )
        if isinstance(pending_post, V41HCJoined) or carry_decode_post:
            state.pending = pending_post
        elif pending_post is not None:
            h = pending_post.finish(h)
        if self._decoder_starts_at_source(ctx):
            source = self.layers[self.ced_decoder_start]
            if h.shape[0]:
                x = _v41_hc_input(h, pre_mix, source.attn_norm)
                source.attn.write_prefill_kv(x, ctx)
            if self.ced_decoder_start in self.dspark_capture_layers:
                state.captured.append(mhc_stream_mean(h))
        state.hidden, state.pre_mix = h, pre_mix
        return state

    def decoder_collective_counts(
        self, ctx: ForwardContext, num_rows: int
    ) -> list[int] | None:
        """Exchange the CED stage row counts, including idle DP ranks.

        Decode does not narrow and uses the scheduler's graph-compatible
        counts. Eager prefill exchanges host shape metadata, not CUDA data.
        """
        if (
            not self.mapping.attn.has_dp
            or self.ced_decoder_start >= len(self.layers)
            or self.layers[self.ced_decoder_start].ffn.owns_ep_communication
        ):
            return None
        if ctx.global_num_tokens is None or ctx.all_decode_or_idle:
            return ctx.global_num_tokens
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("V4.1 DP prefill requires --disable-prefill-graph")
        return _exchange_decoder_counts(num_rows, self.mapping.world_size)

    def narrowing_forward(self, state: V41RowState, ctx: ForwardContext) -> V41RowState:
        """Select live decoder rows and run the source here if its KV is still due.

        The encoder may return a padded bucket. Its positions and DSpark taps
        follow the same row selection as the residual. A window-only stack
        passes through.
        """
        ctx.attn_backend.begin_indexer_stage()
        start = self.ced_decoder_start
        if start >= len(self.layers):
            return state
        backend = ctx.attn_backend
        row_plan = _row_plan(start, start, ctx)
        rows = (
            row_plan.source_shard.local_rows
            if row_plan.source_shard is not None
            else row_plan.source.positions.numel()
        )
        if state.rows < rows:
            raise ValueError("V4.1 encoder rows fall short of the forward's tokens")
        if state.rows > rows:
            if state.pending is not None:
                raise ValueError("V4.1 joined stages must not narrow")
            state = state.leading(rows)
        view = backend.decoder_view()
        if self._decoder_starts_at_source(ctx):
            if not self.decoder_uses_engram:
                state = replace(state, hashes=None, engram_token_mask=None)
            return (
                state if view.keep_rows is None else state.select_rows(view.keep_rows)
            )
        counts = self.decoder_collective_counts(ctx, view.metadata.positions.numel())
        captured = list(state.captured)
        # Ordinary EP needs the narrowed rows; fused EP exchanges counts itself.
        with report_collective_sizing(ctx, view.metadata.positions.numel(), counts):
            # The source is its stage's last layer: it gathers no Engram rows.
            hidden, pre_mix, pending_post, _ = self._run_layer(
                self.layers[start],
                state.hidden,
                state.pre_mix,
                state,
                ctx,
                captured,
                state.pending,
                None,
                stage_end=(
                    len(self.layers)
                    if self._joins_stages(ctx, state.rows, state.image_mask)
                    else start + 1
                ),
                gate_rows=self._gate_rows(ctx, state.positions, state.image_mask),
            )
            keep = row_plan.keep_rows
            carry = None
            if isinstance(pending_post, V41HCJoined) or (
                keep is None
                and self._carries_decode_post(
                    pending_post, ctx, next_layer_id=start + 1
                )
            ):
                carry = pending_post
            elif pending_post is not None:
                hidden = pending_post.finish(hidden)
        hashes, mask = (
            (state.hashes, state.engram_token_mask)
            if self.decoder_uses_engram
            else (None, None)
        )

        def kept(t: torch.Tensor | None) -> torch.Tensor | None:
            return t if (t is None or keep is None) else t.index_select(0, keep)

        # Taps before this layer captured every row; the drafter reads all
        # taps in the layout ctx.captured_rows reports.
        if carry is not None and keep is not None:
            raise ValueError("V4.1 joined stages must not narrow")
        return V41RowState(
            hidden,
            pre_mix,
            kept(state.positions),
            kept(state.image_mask),
            kept(hashes),
            kept(mask),
            [kept(tap) for tap in captured],
            carry,
            state.live_token_mask if keep is None else None,
        )

    def decoder_forward(
        self, state: V41RowState, ctx: ForwardContext
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run the replayed source, when present, then the remaining layers and norm.

        Every row of ``state`` is computed and sized into the collectives: the
        prefill graph hands a fixed-row state whose tail is padding and slices
        the result. Returns the normalized rows and the DSpark taps.
        """
        self._prepare_prefill_stage(ctx, state.rows, decoder=True)
        start = self.ced_decoder_start
        captured = list(state.captured)
        h, pre_mix = state.hidden, state.pre_mix
        query_plan = (
            _row_plan(start + 1, start, ctx).query_shard
            if ctx.query_shard is not None
            else None
        )
        if (query_plan is not None and query_plan.total_rows == 0) or (
            state.rows == 0 and not self.mapping.attn.has_dp and query_plan is None
        ):
            hidden = h[:, 0, :]
            captured.extend(
                hidden for layer_id in self.dspark_capture_layers if layer_id > start
            )
            return hidden, captured
        ctx.attn_backend.begin_indexer_stage()
        gate_rows = self._gate_rows(ctx, state.positions, state.image_mask)
        pending_post = state.pending
        engram_rows = None
        layers = self.layers[start + 1 :]
        if self._decoder_starts_at_source(ctx):
            # The encoder already wrote global KV and captured the source input tap.
            counts = self.decoder_collective_counts(ctx, state.rows)
            with report_collective_sizing(ctx, state.rows, counts):
                h, pre_mix, post, _, engram_rows = self.layers[start](
                    h,
                    pre_mix,
                    state.positions,
                    state.image_mask,
                    ctx,
                    pending_post=None,
                    allow_ffn_reduce_fusion=False,
                    capture_input=False,
                    engram_prefetch=self._engram_prefetch(
                        start + 1, state, stage_end=len(self.layers)
                    ),
                    decoder_view=ctx.attn_backend.decoder_view(),
                    **({"gate_rows": gate_rows} if gate_rows is not None else {}),
                    **(
                        {"live_token_mask": state.live_token_mask}
                        if state.live_token_mask is not None
                        else {}
                    ),
                )
                if layers:
                    pending_post = post
                elif post is not None:
                    h = post.finish(h)
        if layers:
            counts = self.decoder_collective_counts(ctx, state.rows)
            with report_collective_sizing(ctx, state.rows, counts):
                for layer in layers:
                    h, pre_mix, pending_post, engram_rows = self._run_layer(
                        layer,
                        h,
                        pre_mix,
                        state,
                        ctx,
                        captured,
                        pending_post,
                        engram_rows,
                        stage_end=len(self.layers),
                        gate_rows=gate_rows,
                    )
                if isinstance(pending_post, V41HCJoined):
                    # The last launch ended with the final norm.
                    return pending_post.x, captured
                if pending_post is not None:
                    h = pending_post.finish(h)
        if h.shape[0] == 0:
            return h[:, 0, :], captured
        return _v41_hc_input(h, pre_mix, self.norm), captured

    def finish_forward(
        self,
        hidden: torch.Tensor,
        captured: list[torch.Tensor],
        ctx: ForwardContext,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        """Gather the sampled rows and report the narrowed tap layout."""
        view = ctx.attn_backend.decoder_view()
        capture = (
            ctx.capture_hidden_mode is not None
            and ctx.capture_hidden_mode.need_capture()
        )
        if ctx.query_shard is not None:
            local = ctx.attn_backend.prefill_query_shard()
            plan = local.decoder_plan
            if capture:
                # DSpark writes replicated SWA-window fields before PD transfer.
                # Gather CED taps, not the full encoder span or just sampled rows.
                taps = captured or [hidden]
                widths = [tap.shape[-1] for tap in taps]
                packed = token_all_gather_rows(
                    torch.cat(taps, dim=-1),
                    self.mapping.attn.qcp_group,
                    list(plan.row_counts),
                )
                captured = list(plan.to_span_order(packed).split(widths, dim=-1))
            if plan.sampled_rows_total != ctx.output_layout.num_output_tokens:
                raise RuntimeError(
                    "V4.1 QCP output ownership disagrees with output layout"
                )
            if plan.sampled_rows_total:
                hidden = gather_sampled_rows(
                    hidden,
                    plan,
                    group=self.mapping.attn.qcp_group,
                )
            else:
                hidden = hidden[:0]
            ctx.logits_rows_selected = True
        else:
            ctx.logits_rows_selected = view.logits_rows is not None
            if view.logits_rows is not None:
                hidden = hidden.index_select(0, view.logits_rows)
                if hidden.shape[0] != ctx.output_layout.num_output_tokens:
                    raise RuntimeError("V4.1 decoder and output layout disagree")
        ctx.captured_rows = None
        if capture and view.keep_rows is not None:
            by_request = {span.request: span for span in view.spans}
            offset = 0
            spans = []
            for request in range(ctx.num_extends):
                span = by_request.get(request)
                count = 0 if span is None else span.count
                spans.append((offset, count))
                offset += count
            ctx.captured_rows = CapturedRows(view.metadata.positions, tuple(spans))
        return hidden, (captured or [hidden]) if capture else None

    def decoder_rows(self, ctx: ForwardContext) -> int:
        """Rows ``decoder_forward`` receives for the forward ``ctx`` describes."""
        return int(ctx.attn_backend.decoder_view().metadata.positions.numel())

    def dp_prefill_graph_live_counts(self) -> torch.Tensor | None:
        """Borrow the MegaMoE live-row counts for full-world EP with local attention.

        For this layout the model constructor already requires dense TP1,
        full-world EP implies MoE TP1, and attention TP1 implies replicated KV.
        DeepGEMM's and Gluon Petit's MegaMoE both read such a pair.
        """
        if (
            self.mapping.attn.tp_size != 1
            or self.mapping.attn.head_tp_size != 1
            or self.mapping.moe.ep_size != self.mapping.world_size
        ):
            return None
        live = moe_live_requests(get_moe_backend(), self.embed_tokens.weight.device)
        if live is None or any(
            not layer.ffn.owns_ep_communication
            or layer.ffn.experts.plan["apply_kernel_name"] != live.apply_kernel_name
            for layer in self.layers
        ):
            return None
        # Each stage writes its live token rows into the backend's persistent
        # count pair, also used by ForwardStepRunner for decode.
        return live.pair

    def allocate_decoder_state(self, rows: int) -> V41RowState:
        """A zero ``rows``-row state laid out like ``narrowing_forward``'s output.

        Text routing only (no image mask): a multimodal forward never lands
        here. Taps taken at or below the candidate source get one static each.
        """
        weight = self.embed_tokens.weight
        device, dtype = weight.device, weight.dtype
        hidden_size = int(self.config.hidden_size)
        hashes = mask = None
        if self.decoder_uses_engram:
            # Hashes are [rows, layers, hash columns], the offsets' trailing shape.
            hashes = torch.zeros(
                (rows, *self.engram_hash.offsets.shape),
                dtype=torch.int64,
                device=device,
            )
            mask = torch.zeros(rows, dtype=torch.bool, device=device)
        taps = sum(
            1
            for layer_id in self.dspark_capture_layers
            if layer_id <= self.ced_decoder_start
        )
        return V41RowState(
            torch.zeros(
                (rows, self.config.hc_mult, hidden_size), dtype=dtype, device=device
            ),
            torch.zeros(
                (rows, self.config.hc_mult), dtype=torch.float32, device=device
            ),
            torch.zeros(rows, dtype=torch.int64, device=device),
            None,
            hashes,
            mask,
            [
                torch.zeros((rows, hidden_size), dtype=dtype, device=device)
                for _ in range(taps)
            ],
        )


def _image_mask_from_spans(
    input_ids: torch.Tensor, mm_context: MultimodalForwardContext
) -> torch.Tensor:
    """Mark image spans; InputBuffers may already have clamped hashed IDs.

    Walks the spans exactly as ``MultimodalEmbedder._plan`` places embeddings,
    so routing and embedding placement agree; change the two together.
    """
    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    base = 0
    for mm_input, prefix, length in zip(
        mm_context.mm_inputs,
        mm_context.extend_prefix_lens,
        mm_context.extend_seq_lens,
    ):
        if mm_input is not None and length > 0:
            for item in mm_input.mm_items:
                if item is None or item.modality != Modality.IMAGE or not item.offsets:
                    continue
                for start, end in item.offsets:
                    start = max(start, prefix)
                    stop = min(end + 1, prefix + length)
                    if start < stop:
                        mask[base + start - prefix : base + stop - prefix] = True
        base += max(length, 0)
    return mask


def _use_ascend_fp32_vocab_projection(weight: torch.Tensor) -> bool:
    return (
        weight.device.type == "npu"
        and current_platform().is_ascend_950
        and weight.dtype == torch.bfloat16
        and global_server_args_dict["numerics"] not in BITWISE_ENVELOPES
    )


class _DeepseekV41LogitsProcessor(LogitsProcessor):
    """Keep V4.1 control and image-placeholder tokens out of generated text."""

    _token_blacklist = (0, 2, 129262, 129263, 129264)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._blocked_token_ids = (
            ()
            if global_server_args_dict["disable_deepseek_v41_token_blacklist"]
            else self._token_blacklist
        )
        self._blocked_token_indices: dict[
            tuple[torch.device, int, int], torch.Tensor | None
        ] = {}

    def sampled_shard_dtype(self, lm_head):
        if _use_ascend_fp32_vocab_projection(lm_head.weight):
            return torch.float32
        return super().sampled_shard_dtype(lm_head)

    def _dense_logits_matmul(self, hidden_states: torch.Tensor, weight: torch.Tensor):
        if _use_ascend_fp32_vocab_projection(weight):
            # The V4.1 Ascend head produces FP32 logits, including a local
            # vocabulary shard. Keep the usual vendor-specific GEMM selection.
            return dsv4_linear_fp32(hidden_states, weight, override=None, solution=None)
        return super()._dense_logits_matmul(hidden_states, weight)

    def _project_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding | ReplicatedLinear,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        # V4.1 has no logit softcap. Masking this rank's raw head shard covers
        # full-vocab gather, vocab-sharded sampling and distributed argmax alike.
        logits = super()._project_logits(hidden_states, lm_head, embedding_bias)
        start = (
            int(lm_head.shard_indices.org_vocab_start_index)
            if isinstance(lm_head, VocabParallelEmbedding)
            else 0
        )
        return self._mask_logits(logits, start)

    def _mask_logits(self, logits: torch.Tensor, start: int) -> torch.Tensor:
        width = logits.shape[-1]
        key = (logits.device, width, start)
        if key not in self._blocked_token_indices:
            local_ids = [
                token_id - start
                for token_id in self._blocked_token_ids
                if start <= token_id < start + width
            ]
            with persistent_workspace_region():
                self._blocked_token_indices[key] = (
                    torch.tensor(local_ids, dtype=torch.int64, device=logits.device)
                    if local_ids
                    else None
                )
        indices = self._blocked_token_indices[key]
        if indices is not None:
            if logits.device.type == "npu":
                logits.index_fill_(-1, indices, float("-inf"))
            else:
                blocked = indices.view(*([1] * (logits.ndim - 1)), -1).expand(
                    *logits.shape[:-1], -1
                )
                logits.scatter_(-1, blocked, float("-inf"))
        return logits


# The LM head group's Iris word MAX and pull exchange, shared by the target
# and its DSpark draft, which prepare the same group in turn. Keyed by the
# Iris backend holding them, so a replaced global backend prepares afresh.
_IRIS_GREEDY_EXCHANGES: WeakKeyDictionary[
    object, dict[Group, tuple[object | None, object]]
] = WeakKeyDictionary()


def _prepare_iris_greedy_exchange(
    group: Group, *, word_max_rows: int, exchange_bytes: int
) -> bool:
    """Take the LM head group's greedy exchanges off RCCL on CDNA4.

    Installs an Iris word MAX of ``word_max_rows`` int64 keys for the
    vocab-parallel argmax (``VocabParallelArgmax``) and an Iris pull exchange
    of ``exchange_bytes`` for the DSpark greedy walk's candidate gather
    (``sample_dspark_block_greedy``). Both move int64 words exactly, so the
    tokens are those of the RCCL MAX all-reduce and all-gather they replace;
    larger calls keep RCCL. Collective over ``group``: every rank calls it at
    the same point, before cache planning and graph capture.

    Returns:
        Whether the group's exchanges are prepared.
    """
    if not current_platform().is_cdna4 or len(group) <= 1:
        return False
    from tokenspeed.runtime.distributed.comm_backend import get_global_backend
    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend

    backend = get_global_backend()
    if not isinstance(backend, AutoBackend) or not backend.prepare_all_reduce_runtime(
        group, torch.bfloat16
    ):
        return False
    prepared_groups = _IRIS_GREEDY_EXCHANGES.setdefault(backend.iris, {})
    prepared = prepared_groups.get(group)
    if prepared is not None:
        word_max, exchange = prepared
        if exchange.max_bytes < exchange_bytes or (
            word_max is not None
            and word_max.max_rows < min(word_max_rows, word_max.MAX_ROWS)
        ):
            raise RuntimeError("Cannot grow a prepared DSv4.1 Iris greedy exchange")
        return True
    from tokenspeed_kernel.ops.communication._iris.pull_exchange import (
        IrisPullExchange,
    )
    from tokenspeed_kernel.ops.communication._iris.word_max import LamportWordMax
    from tokenspeed_kernel.ops.communication.iris import (
        iris_lamport_word_max_supported,
        prepare_iris_lamport_word_max,
    )

    all_reduce = backend.iris.state(group, torch.bfloat16)
    word_max = None
    if word_max_rows > 0 and iris_lamport_word_max_supported(len(group)):
        word_max = prepare_iris_lamport_word_max(
            all_reduce, min(word_max_rows, LamportWordMax.MAX_ROWS)
        )
        backend.iris.install_word_max(group, word_max)
    exchange = IrisPullExchange(all_reduce.peers, max(exchange_bytes, 16))
    all_reduce.peers.finish_prepare()
    backend.iris.install_pull_exchange(group, exchange)
    prepared_groups[group] = (word_max, exchange)
    word_max_rows = None if word_max is None else word_max.max_rows
    logger.info(
        f"V4.1 Iris greedy exchanges prepared on group {group}: word max "
        f"{word_max_rows} rows, pull exchange {exchange.max_bytes} bytes"
    )
    return True


def _v41_greedy_exchange_sizes(local_vocab: int) -> tuple[int, int]:
    """Word MAX rows and pull exchange bytes of the largest greedy step.

    The target's greedy verify argmax reduces one int64 key per verify row;
    the DSpark walk gathers one int64 per candidate tile and request, for a
    request count rounded up to even (see ``sample_dspark_block_greedy``).
    The request bound covers the drafter's workspace (``max_num_seqs`` per
    DP rank).
    """
    from tokenspeed_kernel.ops.sampling.triton import dspark_block_candidate_tiles

    requests = _decode_requests()
    tiles = dspark_block_candidate_tiles(local_vocab)
    return _decode_all_reduce_rows(), (requests + requests % 2) * tiles * 8


class DeepseekV41ForCausalLM(BaseCausalLM):
    """V4.1 language and vision model with strict checkpoint coverage."""

    # Under the decode monokernel on AMD the logits read an E4M3 copy of the
    # head shard (post_load_weights).
    fp8_head = True
    # The packed decode launches (post_quant_warmup), else None.
    monokernel: DeepseekV41Monokernel | None = None
    supports_expert_placement = True
    # MegaMoE dispatches rank-local attention rows itself.
    expert_placement_local_rows = True

    @property
    def rope_positions(self) -> int | None:
        """Positions every layer's RoPE table covers, which the executor checks
        the physical context extent against (RopeTableModel); None for an
        encoder-only model."""
        return next(
            (
                module.max_positions
                for module in self.modules()
                if isinstance(module, DeepseekV41RotaryEmbedding)
            ),
            None,
        )

    @property
    def routed_experts_weights_of_layer(self):
        """Return contiguous expert weight and scale slot views.

        Each layer maps to its gate/up weights and scales, then its down weights
        and scales. The processed weights use MXFP4 and the scales use UE8M0.
        The views share storage with the strided tensors used by captured
        kernels, so overwriting a slot updates those kernels' inputs.
        """
        return {
            layer.ffn.layer_index: (
                layer.ffn.experts.w13_weight.data,
                layer.ffn.experts.w13_weight_scale.data,
                layer.ffn.experts.w2_weight.data,
                layer.ffn.experts.w2_weight_scale.data,
            )
            for layer in self.model.layers
        }

    model_cls = DeepseekV41Model
    logits_processor_cls = _DeepseekV41LogitsProcessor

    def __init__(
        self,
        config: DeepseekV41Config,
        mapping: Mapping,
        quant_config: QuantizationConfig | None,
        is_multimodal_active: bool,
        mm_attention_backend: str | None,
    ) -> None:
        super().__init__(
            config=config,
            mapping=mapping,
            quant_config=quant_config,
            prefix="",
            encoder_only=getattr(config, "encoder_only", False),
        )
        self.is_multimodal_active = is_multimodal_active
        self._checkpoint_dir: str | None = None
        self.vision = None
        self.vision_embedder = None
        self.image_encoder = None
        self.monokernel: DeepseekV41Monokernel | None = None
        if is_multimodal_active:
            dtype = (
                self.get_input_embeddings().weight.dtype
                if self.model is not None
                else torch.get_default_dtype()
            )
            with set_default_torch_dtype(dtype):
                self.vision = DeepseekV41Vision(config, mapping, mm_attention_backend)
            if self.model is not None:
                for layer in self.model.layers:
                    layer.ffn.gate.bias_vl = nn.Parameter(
                        torch.empty(
                            config.text_config.n_routed_experts, dtype=torch.float32
                        ),
                        requires_grad=False,
                    )
            self.vision_embedder = VisionEmbedder(encoder_mapping=mapping.vision)
            self.image_encoder = self.vision.embed_media

    def initialize_engram(self, tokenizer) -> None:
        if self.model is not None:
            self.model.initialize_engram(tokenizer)

    def prepare_communication_runtime(self, max_num_tokens: int) -> bool:
        """Prepare the model's communication before cache sizing and capture.

        The all-reduce buffers and the decode monokernel reserve their shares
        of the Iris heap first, which must happen before the heap exists; the
        monokernel then creates it. Then the all-reduce buffers are sized
        before the greedy exchanges create the LM head group's Iris state,
        which cannot grow afterwards.
        """
        all_reduce = None
        if self.model is not None:
            all_reduce = (
                self.mapping,
                int(self.model.config.hidden_size),
                max(
                    (
                        layer.engram.reduce_width
                        for layer in self.model.layers
                        if layer.engram is not None
                    ),
                    default=0,
                ),
                max_num_tokens,
            )
            reserve_v41_all_reduce_heap(*all_reduce)
        prepared = False
        if self.monokernel is not None:
            self.monokernel.prepare(torch.device("cuda", torch.cuda.current_device()))
            prepared = True
        if all_reduce is not None:
            prepared = prepare_v41_all_reduce_buffers(*all_reduce) or prepared
        return self._prepare_v41_greedy_exchanges() or prepared

    def _prepare_v41_greedy_exchanges(self) -> bool:
        """Prepare the LM head group's Iris greedy exchanges.

        The target's greedy argmax and the DSpark draft's greedy walk then
        reduce and gather their int64 words through Iris rather than RCCL.
        A no-op off CDNA4, for a replicated head and for a single-rank head.
        """
        lm_head, logits_processor = self.lm_head, self.logits_processor
        if (
            not current_platform().is_cdna4
            or not isinstance(lm_head, VocabParallelEmbedding)
            or logits_processor is None
            or logits_processor.tp_group is None
            or len(logits_processor.tp_group) <= 1
        ):
            return False
        # The walk's tiles follow the Markov projection's local vocabulary,
        # which the drafter checks equals this head's.
        word_max_rows, exchange_bytes = _v41_greedy_exchange_sizes(
            int(lm_head.num_embeddings_per_partition)
        )
        return _prepare_iris_greedy_exchange(
            logits_processor.tp_group,
            word_max_rows=word_max_rows,
            exchange_bytes=exchange_bytes,
        )

    def get_ngram_hash_parameters(self):
        """Borrow immutable hash constants for fused runtime input preparation."""
        if self.model is None or self.model.engram_hash is None:
            raise RuntimeError("Initialize Engram before binding input preparation")
        return self.model.engram_hash.input_parameters

    def set_dspark_layers_to_capture(self, layer_ids: list[int]) -> None:
        """Capture ordered, unique target layer inputs for the checkpoint draft."""
        layers = tuple(layer_ids)
        if (
            not layers
            or tuple(sorted(set(layers))) != layers
            or layers[0] < 0
            or layers[-1] >= self.model.config.num_hidden_layers
        ):
            raise ValueError("DSpark capture layers must be ordered target layer IDs")
        self.model.dspark_capture_layers = layers
        self.capture_aux_hidden_states = True

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        return ModelConfigForExpertLocation(
            num_layers=config.text_config.num_hidden_layers,
            num_logical_experts=config.text_config.n_routed_experts,
            num_groups=getattr(config.text_config, "n_group", 0),
        )

    @classmethod
    def get_routed_expert_shape(cls, config) -> RoutedExpertShape:
        """DeepSeek V4.1's routed-expert shape, read from ``config.text_config``."""
        return RoutedExpertShape(
            num_experts=config.text_config.n_routed_experts,
            top_k=config.text_config.num_experts_per_tok,
            hidden_size=config.text_config.hidden_size,
            intermediate_size=config.text_config.moe_intermediate_size,
        )

    def resolve_model(self, config, mapping, quant_config, prefix):
        return self.model_cls(
            config.text_config,
            mapping,
            quant_config,
            add_prefix("model", prefix),
            global_server_args_dict["engram_host_table"],
        )

    bind_checkpoint_dir = bind_checkpoint_dir

    def checkpoint_weight_name_filter(self, name: str) -> bool:
        if self.encoder_only:
            raw = self._checkpoint_name(name)
            return raw.startswith(("vision.", "aligner.")) or raw in (
                "image_start",
                "image_end",
                "image_newline",
            )
        return not is_engram_embed_checkpoint_name(self._checkpoint_name(name))

    def checkpoint_row_shards(self) -> dict[str, CheckpointRowShard]:
        """Return GPU Engram table shards keyed by raw and ``model.`` checkpoint names."""
        shards = {}
        if self.encoder_only:
            return shards
        for module in self.modules():
            if not isinstance(module, DeepseekV41Engram):
                continue
            embed = module.embed
            if embed.weight.device.type != "cuda":
                continue
            for name in module.checkpoint_weight_aliases():
                if not is_engram_embed_checkpoint_name(name):
                    continue
                param = embed.weight if name.endswith(".weight") else embed.scale
                shard = CheckpointRowShard(
                    param,
                    embed.num_embeddings,
                    embed.row_start,
                    embed.row_end,
                    partial(embed._copy_rows, param),
                )
                shards[name] = shards["model." + name] = shard
        return shards

    def resolve_lm_head(self, config, quant_config, prefix):
        """Keep the checkpoint head unquantized in the model loading dtype."""
        config = config.text_config
        params_dtype = torch.get_default_dtype()
        # Same layout rule as BaseCausalLM.resolve_lm_head: replicated under
        # attention DP unless --lm-head-tp-size vocab-shards it.
        if self.mapping.attn.has_dp and not self.mapping.lm_head.has_tp:
            return ReplicatedLinear(
                input_size=config.hidden_size,
                output_size=config.vocab_size,
                bias=False,
                skip_bias_add=False,
                params_dtype=params_dtype,
                quant_config=None,
                prefix=add_prefix("lm_head", prefix),
            )
        return ParallelLMHead(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            bias=False,
            params_dtype=params_dtype,
            org_num_embeddings=None,
            padding_size=64,
            quant_config=None,
            prefix=add_prefix("lm_head", prefix),
            tp_rank=self.mapping.lm_head.tp_rank,
            tp_size=self.mapping.lm_head.tp_size,
            tp_group=self.mapping.lm_head.tp_group,
            use_presharded_weights=False,
        )

    def resolve_logits_processor(self, config):
        return super().resolve_logits_processor(config.text_config)

    def prepare_model_kwargs(
        self, ctx: ForwardContext, input_ids: torch.Tensor, kwargs: dict
    ) -> dict:
        result = {
            "input_embeds": kwargs.get("input_embeds", kwargs.get("inputs_embeds")),
            "pp_inbound": kwargs.get("pp_inbound"),
            "engram_hash_ids": kwargs.get("engram_hash_ids"),
            "engram_token_mask": kwargs.get("engram_token_mask"),
            "image_mask": kwargs.get("image_mask"),
        }
        mm_context = kwargs.get("multimodal_context")
        if (
            mm_context is not None
            and mm_context.has_extend_inputs()
            and not ctx.forward_mode.is_decode_or_idle()
        ):
            if result["image_mask"] is None:
                result["image_mask"] = _image_mask_from_spans(input_ids, mm_context)
            # InputBuffers already clamped the hashed placeholder ids into the
            # vocabulary; the embedder overwrites those rows by span.
            embeds, _ = self.vision_embedder.apply(
                input_ids=input_ids,
                text_embedding=self.get_input_embeddings(),
                ctx=mm_context,
                encoders=self.get_multimodal_encoder_specs(),
                multimodal_model=self,
            )
            if embeds is not None:
                result["input_embeds"] = embeds
        return result

    @staticmethod
    def _checkpoint_name(name: str) -> str:
        name = name.removeprefix("model.")
        if name.startswith("embed_tokens."):
            name = "embed." + name.removeprefix("embed_tokens.")
        elif name.startswith("lm_head."):
            name = "head." + name.removeprefix("lm_head.")
        return name.replace(".weight_scale_inv", ".scale").replace(
            ".ffn.gate.e_score_correction_bias", ".ffn.gate.bias"
        )

    def _checkpoint_targets(self) -> dict[str, tuple[str, int | None]]:
        """Map each required local checkpoint constituent, not just fused parameters.

        Separate w1/w3 and every local expert's weight/scale are required. Remote
        EP experts are validated and skipped by load_weights, never mistaken for
        missing local shards. Engram's own alias map takes precedence over scale
        normalization. wo_a.scale is required dynamically for FP8 wo_a weights.
        """
        targets = {}
        for name, _ in self.named_parameters():
            if name.startswith("vision."):
                continue
            raw = self._checkpoint_name(name)
            if ".ffn.experts." in raw:
                prefix, field = raw.split(".experts.")
                projection, suffix = field.split("_", 1)
                if projection not in ("w13", "w2") or suffix not in (
                    "weight",
                    "weight_scale",
                ):
                    raise ValueError(f"Unsupported V4.1 expert parameter: {name}")
                rank = self.mapping.moe.ep_rank
                count = self.model.config.n_routed_experts // self.mapping.moe.ep_size
                local = range(rank * count, (rank + 1) * count)
                if self.model.expert_placement is not None:
                    local = self.model.expert_placement.local_slot_logical_experts(
                        int(prefix.split(".")[1]), rank
                    )
                for expert in local:
                    for shard in ("w1", "w3") if projection == "w13" else ("w2",):
                        field = "scale" if suffix == "weight_scale" else "weight"
                        targets[f"{prefix}.experts.{expert}.{shard}.{field}"] = (
                            name,
                            None,
                        )
            elif ".shared_experts.gate_up_proj." in raw:
                for shard_id, shard in enumerate(("w1", "w3")):
                    targets[raw.replace(".gate_up_proj.", f".{shard}.")] = (
                        name,
                        shard_id,
                    )
            elif ".wq_a_wkv." in raw or ".wkv_wgate." in raw:
                merged, shards = (
                    ("wq_a_wkv", ("wq_a", "wkv"))
                    if ".wq_a_wkv." in raw
                    else ("wkv_wgate", ("wkv", "wgate"))
                )
                for shard_id, shard in enumerate(shards):
                    targets[raw.replace(f".{merged}.", f".{shard}.")] = (name, shard_id)
            elif ".engram." not in raw:
                targets[
                    raw.replace(".shared_experts.down_proj.", ".shared_experts.w2.")
                ] = (name, None)
        for module_name, module in self.named_modules():
            if isinstance(module, DeepseekV41Engram):
                for raw, target in module.checkpoint_weight_aliases().items():
                    targets[raw] = (
                        module_name + target.removeprefix(module.prefix),
                        None,
                    )
        return targets

    def _skip_checkpoint_weight(self, name: str) -> str | None:
        if name.startswith(("vision.", "aligner.")) or name in (
            "image_start",
            "image_end",
            "image_newline",
        ):
            return "vision"
        if name.startswith("mtp."):
            return "draft"
        match = re.fullmatch(r"layers\.(\d+)\.ffn\.gate\.bias_vl", name)
        if (
            match
            and int(match[1]) < self.model.config.num_hidden_layers
            and self.model.layers[int(match[1])].ffn.gate.bias_vl is None
        ):
            return "bias_vl"
        return None

    def _load_wo_a(self, name, tensor, pending) -> None:
        layer_id = int(name.split(".")[1])
        attn = self.model.layers[layer_id].attn
        linear = attn.wo_a
        field = name.rsplit(".", 1)[1]
        expected = (linear.output_size, linear.input_size)
        if field == "scale":
            expected = tuple((dim + 31) // 32 for dim in expected)
            if tensor.dtype not in (torch.uint8, torch.float8_e8m0fnu):
                raise TypeError(f"{name} must contain E8M0 exponent bytes")
        elif tensor.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise TypeError(f"{name} must be BF16 or checkpoint FP8 E4M3")
        if tuple(tensor.shape) != expected:
            raise ValueError(f"{name}: expected {expected}, got {tuple(tensor.shape)}")
        key = name.rsplit(".", 1)[0]
        rows = linear.weight.shape[0]
        start = self.mapping.attn.head_tp_rank * rows
        # Retain only local codes/scales even when the two arrive in different files.
        if field == "scale":
            local = (
                tensor[start // 32 : (start + rows + 31) // 32]
                .view(torch.uint8)
                .clone()
            )
        else:
            local = tensor[start : start + rows].clone()
        pair = pending.setdefault(key, {})
        pair[field] = local
        weight = pair.get("weight")
        scale = pair.get("scale")
        if weight is None:
            return
        if weight.dtype == torch.bfloat16:
            if scale is not None:
                raise ValueError(f"{key}: BF16 wo_a must not have a quantization scale")
            if attn.wo_a_fp8:
                raise ValueError(f"{key}: BF16 wo_a cannot fill FP8 wo_a storage")
            default_weight_loader(linear.weight, weight)
            # Keep the dtype marker to reject a scale arriving after BF16 weights.
            pair["weight"] = weight.new_empty(0)
        elif scale is not None:
            device = linear.weight.device
            if not attn.wo_a_fp8:
                # Decode the compact checkpoint scales on the host. Some devices
                # can store E8M0 bytes but do not implement their FP32 cast.
                scale = scale.view(torch.float8_e8m0fnu).float()
            # 32x32 blocks expand losslessly to one scale per 32 input channels.
            scale = scale.to(device).repeat_interleave(32, dim=0)
            scale = scale[start % 32 : start % 32 + rows]
            weight = weight.to(device)
            if attn.wo_a_fp8:
                # post_load_weights derives the kernel's scale layout.
                attn.load_wo_a_fp8(weight, scale)
            else:
                weight = weight.float().unflatten(-1, (-1, 32))
                default_weight_loader(
                    linear.weight,
                    (weight * scale.unsqueeze(-1)).flatten(-2).to(torch.bfloat16),
                )
            del pending[key]

    @torch.no_grad()
    def _load_text_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]], **kwargs
    ) -> None:
        """Load one complete text checkpoint; raise on missing/duplicate/unknown data.

        Args:
            weights: One-pass generic iterator of raw or model-prefixed names and
                tensors. A row loader yields the destination parameter after
                filling its shard. Other loaders omit Engram tables for get_slice.

        Returns:
            None. checkpoint_load_report records loaded/local and explicit skip
            counts after successful validation. The generic runtime loader must
            subsequently run its usual quantization postprocessing hooks.
        """
        if kwargs:
            raise TypeError(
                f"Unsupported V4.1 load_weights arguments: {sorted(kwargs)}"
            )
        params = dict(self.named_parameters())
        targets = self._checkpoint_targets()
        config = self.model.config
        placement = self.model.expert_placement
        moe_loader = build_moe_checkpoint_loader(
            params_dict=params,
            expert_schema=ExpertCheckpointSchema(
                gate_proj_name="w1",
                up_proj_name="w3",
                down_proj_name="w2",
                gate_up_fused_name=None,
                extra_names={},
            ),
            fused_schema=None,
            num_experts=(
                config.n_routed_experts
                if placement is None
                else placement.num_physical_experts
            ),
            expert_placement=placement,
            ep_rank=self.mapping.moe.ep_rank,
            ep_size=self.mapping.moe.ep_size,
            fused_gate_up_as_w13=False,
            include_bias=False,
            fused_load_style="per_expert",
            transpose_local_tensor_non_bias=False,
        )
        seen, loaded = set(), set()
        skipped = Counter()
        pending = {}
        for raw_name, tensor in weights:
            name = self._checkpoint_name(raw_name)
            if name in seen:
                raise ValueError(f"Duplicate V4.1 checkpoint tensor: {raw_name}")
            seen.add(name)
            reason = self._skip_checkpoint_weight(name)
            if reason is not None:
                skipped[reason] += 1
                continue
            expert = re.fullmatch(
                r"layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)", name
            )
            if expert:
                layer_id, expert_id = int(expert[1]), int(expert[2])
                if (
                    layer_id >= config.num_hidden_layers
                    or expert_id >= config.n_routed_experts
                ):
                    raise ValueError(f"Unexpected V4.1 expert tensor: {raw_name}")
                n, k = (
                    (config.hidden_size, config.moe_intermediate_size)
                    if expert[3] == "w2"
                    else (config.moe_intermediate_size, config.hidden_size)
                )
                expected = (n, k // (32 if expert[4] == "scale" else 2))
                if tuple(tensor.shape) != expected:
                    raise ValueError(
                        f"{raw_name}: expected {expected}, got {tuple(tensor.shape)}"
                    )
                allowed = (
                    (torch.uint8, torch.float8_e8m0fnu)
                    if expert[4] == "scale"
                    else (torch.int8, torch.uint8, torch.float4_e2m1fn_x2)
                )
                if tensor.dtype not in allowed:
                    raise TypeError(
                        f"{raw_name}: expected packed FP4/E8M0, got {tensor.dtype}"
                    )
                # Use numeric IDs for ownership and require the original local key to match exactly.
                canonical = (
                    f"layers.{layer_id}.ffn.experts.{expert_id}.{expert[3]}.{expert[4]}"
                )
                if canonical not in targets:
                    skipped["remote_expert"] += 1
                    continue
                if name != canonical:
                    raise ValueError(f"Unexpected V4.1 expert tensor: {raw_name}")
                tensor = tensor.view(torch.uint8)
                ffn = self.model.layers[layer_id].ffn
                if ffn.use_mega_moe:
                    extra = ffn.experts.intermediate_size - config.moe_intermediate_size
                    if extra:
                        padding = (
                            (0, extra // (32 if expert[4] == "scale" else 2))
                            if expert[3] == "w2"
                            else (0, 0, 0, extra)
                        )
                        tensor = F.pad(
                            tensor,
                            padding,
                            mode="constant",
                            value=127 if expert[4] == "scale" else 0,
                        )
                mapped = "model." + name.replace(".scale", ".weight_scale")
                moe_loader.load(mapped, tensor)
            elif name.endswith((".attn.wo_a.weight", ".attn.wo_a.scale")):
                weight_name = name.rsplit(".", 1)[0] + ".weight"
                if weight_name not in targets:
                    raise ValueError(f"Unexpected V4.1 checkpoint tensor: {raw_name}")
                self._load_wo_a(name, tensor, pending)
            elif is_engram_embed_checkpoint_name(name):
                if name not in targets or tensor is not params[targets[name][0]]:
                    raise ValueError(
                        f"{raw_name}: expected a loaded Engram shard or get_slice"
                    )
            elif name in targets:
                param_name, shard_id = targets[name]
                param = params[param_name]
                module = self.get_submodule(param_name.rsplit(".", 1)[0])
                expected = tuple(param.shape)
                if isinstance(module, LinearBase):
                    n = (
                        module.output_size
                        if shard_id is None
                        else module.output_sizes[shard_id]
                    )
                    expected = (n, module.input_size)
                    if name.endswith(".scale"):
                        expected = tuple((dim + 31) // 32 for dim in expected)
                elif isinstance(module, VocabParallelEmbedding):
                    expected = (module.num_embeddings, module.embedding_dim)
                elif name.endswith(".attn_sink"):
                    expected = (config.num_attention_heads,)
                if tuple(tensor.shape) != expected:
                    raise ValueError(
                        f"{raw_name}: expected {expected}, got {tuple(tensor.shape)}"
                    )
                expects_fp8 = param.dtype == torch.float8_e4m3fn or getattr(
                    param, "loads_fp8_codes", False
                )
                if expects_fp8 and tensor.dtype != torch.float8_e4m3fn:
                    raise TypeError(
                        f"{raw_name}: expected checkpoint FP8 E4M3, got {tensor.dtype}"
                    )
                if not expects_fp8 and not name.endswith(".scale"):
                    fp32 = ".hc_" in name or name.endswith(
                        (".attn_sink", ".ffn.gate.bias", ".ffn.gate.bias_vl")
                    )
                    dtype = torch.float32 if fp32 else torch.bfloat16
                    if tensor.dtype != dtype:
                        raise TypeError(
                            f"{raw_name}: expected {dtype}, got {tensor.dtype}"
                        )
                loader = getattr(param, "weight_loader", default_weight_loader)
                if shard_id is not None:
                    loader(param, tensor, shard_id)
                else:
                    loader(param, tensor)
            else:
                raise ValueError(f"Unexpected V4.1 checkpoint tensor: {raw_name}")
            loaded.add(name)
        self._load_missing_engram_tables(loaded)
        missing = set(targets) - loaded
        for key, pair in pending.items():
            if "weight" not in pair:
                missing.add(key + ".weight")
            elif pair["weight"].dtype == torch.float8_e4m3fn:
                missing.add(key + ".scale")
        if missing:
            raise ValueError(
                f"Missing {len(missing)} V4.1 checkpoint tensors: {', '.join(sorted(missing)[:16])}"
            )
        self.checkpoint_load_report = {"loaded": len(loaded), "skipped": dict(skipped)}
        logger.info(f"V4.1 checkpoint coverage: {self.checkpoint_load_report!s}")

    def _load_missing_engram_tables(self, loaded: set[str]) -> None:
        """Read tables omitted by the weight stream through get_slice."""
        pending = [
            raw
            for raw in self._checkpoint_targets()
            if is_engram_embed_checkpoint_name(raw) and raw not in loaded
        ]
        if not pending:
            return
        checkpoint_dir = self._checkpoint_dir
        if checkpoint_dir is None:
            return
        from tokenspeed.runtime.model_loader.weight_utils import open_safetensors_slice

        index_path = os.path.join(checkpoint_dir, SAFE_WEIGHTS_INDEX_NAME)
        if not os.path.isfile(index_path):
            raise FileNotFoundError(
                f"Engram slice load requires {SAFE_WEIGHTS_INDEX_NAME} in "
                f"{checkpoint_dir}"
            )
        with open(index_path) as handle:
            weight_map = json.load(handle)["weight_map"]
        targets = self._checkpoint_targets()
        remote_file_cache: dict[str, object] = {}
        for raw in pending:
            mapped = None
            for key in (raw, "model." + raw, raw.removeprefix("model.")):
                if key in weight_map:
                    mapped = key
                    break
            if mapped is None:
                raise ValueError(
                    f"Missing {raw} in {index_path} weight_map for get_slice"
                )
            param_name, _ = targets[raw]
            embed = self.get_submodule(param_name.rsplit(".", 1)[0])
            field = param_name.rsplit(".", 1)[1]
            with open_safetensors_slice(
                checkpoint_dir,
                weight_map[mapped],
                mapped,
                remote_file_cache=remote_file_cache,
            ) as tensor_slice:
                embed.load_sharded(field, tensor_slice, 65536)
            loaded.add(raw)
        if torch.distributed.is_initialized():
            torch.distributed.barrier()

    def post_load_weights(self) -> None:
        head = getattr(self, "lm_head", None)
        if (
            isinstance(head, ParallelLMHead)
            and self.fp8_head
            and current_platform().is_amd
            and head.weight.dtype == torch.bfloat16
            and self.model is not None
            and self.model.config.decode_monokernel
        ):
            # The logits stream the head shard every step: an E4M3 copy with a
            # scale a row halves its bytes (LogitsProcessor._project_logits).
            # A weight update refreshes it in place: captured graphs and a
            # DSpark draft sharing the head read these buffers.
            if head.fp8_weight is None:
                head.fp8_weight, head.fp8_scale = v41_fp8_rows(head.weight)
            else:
                v41_fp8_rows(head.weight, (head.fp8_weight, head.fp8_scale))
        for module in self.modules():
            if isinstance(module, MoELayer):
                module.process_weights_after_loading(module)
            elif isinstance(module, LinearBase) and isinstance(
                module.quant_method, _ReferenceFp8LinearMethod
            ):
                # The target and DSpark share this hook. Refresh in place after
                # a complete weight update; captured graphs retain the buffer.
                module.quant_method.prepare_weight_scales(module)
            elif isinstance(module, DeepseekV41Attention):
                module.prepare_output_projections()
                module.prepare_fused_decode()
            elif isinstance(module, DeepseekV41Engram):
                module.prepare_mxfp8_rows(sync=False)
        # Linear postprocessing above chooses the native projection layout.
        # Initial decode mHC warming runs in post_quant_warmup once
        # run_post_load_hooks finishes DeepseekV4MoE.fuse_shared_expert; here
        # we only refresh already-prepared packed buffers in place on reloads.
        for module in self.modules():
            if isinstance(module, DeepseekV41Attention):
                module.prepare_joint_query()
                module.prepare_joint_compressor()
            elif isinstance(module, DeepseekV41DecoderLayer):
                module.refresh_decode_mhc_weights()
                module.prepare_shifted_mhc_weights()
        if self.monokernel is not None:
            # A weight update: the packed launches' copies of the weights.
            self.monokernel.refresh()
        if (
            self.model is not None
            and self.model.config.engram_layer_ids
            and self.model.engram_host_layout == "shared"
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            # One barrier after all Engram layers instead of per-layer barriers
            # so ranks owning different Engram subsets cannot deadlock.
            torch.distributed.barrier()

    def post_quant_warmup(self) -> None:
        # Every loader calls this once the loaded state is final. The sharded
        # state loader post-processes modules before copying the saved state
        # in, so scales prepared during post-processing are stale there.
        self.post_load_weights()
        for module in self.modules():
            if isinstance(module, DeepseekV41DecoderLayer):
                module.prepare_decode_mhc_weights()
        for module in self.modules():
            if isinstance(module, DeepseekV41Model) and module.config.decode_monokernel:
                if self.monokernel is None:
                    # A DSpark draft model's forward runs its block rows.
                    draft_block = int(getattr(module, "block_size", 0) or 0)
                    self.monokernel = DeepseekV41Monokernel(
                        module,
                        self.mapping,
                        draft_block
                        or global_server_args_dict["speculative_num_draft_tokens"]
                        or 1,
                        draft_block,
                    )
                self.monokernel.pack()
        warmed = set()
        for module in self.modules():
            if (
                isinstance(module, DeepseekV41Attention)
                and module.wo_a_fp8
                and module.wo_b_fp8 not in warmed
            ):
                # Layers share these shapes, so one layer per wo_b kernel
                # choice warms them all.
                module.warmup_output_projections(_max_forward_tokens())
                warmed.add(module.wo_b_fp8)
        attentions = [
            module
            for module in self.modules()
            if isinstance(module, DeepseekV41Attention)
        ]
        if attentions:
            _warmup_query_projections(
                attentions, _max_forward_tokens(), _decode_all_reduce_rows()
            )
        # Decode reaches the MXFP8 wo_a copy at row counts startup need not run.
        warmed = set()
        for module in attentions:
            weight = module.wo_a_decode_weight
            if weight is not None and (weight.device, weight.shape) not in warmed:
                warmup_grouped_mxfp8_projection(
                    weight,
                    module.wo_a_decode_scales,
                    module.n_local_groups,
                    _max_forward_tokens(),
                )
                warmed.add((weight.device, weight.shape))
        # Engram's gathered rows reach wkv through DeepGEMM's projection when
        # they carry its packed scales; compile its tile configurations too.
        engram_projections = {
            (module.wkv.weight.device, tuple(module.wkv.weight.shape)): module.wkv
            for module in self.modules()
            if isinstance(module, DeepseekV41Engram)
            and module.embed.has_full_packed_table
            and module.wkv_scale_layout() == "packed"
        }
        for wkv in engram_projections.values():
            warmup_fp8_projection(
                wkv.weight,
                wkv.quant_method.projection_weight_scales,
                _max_forward_tokens(),
            )
        warmed_loads = set()
        for module in self.modules():
            if isinstance(module, DeepseekV4MoE):
                module.warmup()
                physical_load = None
                has_toggle = False
                if module.eplb_routing is not None:
                    dispatch, _ = module.eplb_routing
                    physical_load = dispatch.physical_load
                    has_toggle = dispatch.recording_enabled is not None
                elif (
                    module.static_dispatch is not None
                    and module.static_dispatch.load is not None
                ):
                    load = module.static_dispatch.load
                    physical_load = load.physical_load
                    has_toggle = load.rows.recording_enabled is not None
                if physical_load is not None and physical_load.is_cuda:
                    load_key = (
                        physical_load.device,
                        physical_load.dtype,
                        has_toggle,
                    )
                    if load_key not in warmed_loads:
                        device, load_dtype, _ = load_key
                        dummy_mask = torch.zeros((1,), dtype=torch.bool, device=device)
                        dummy_load = torch.zeros((1,), dtype=load_dtype, device=device)
                        toggle = (
                            torch.zeros((), dtype=torch.bool, device=device)
                            if has_toggle
                            else None
                        )
                        for id_dtype in (torch.int32, torch.int64):
                            dummy_ids = torch.zeros(
                                (1, module.topk.topk_config.top_k),
                                dtype=id_dtype,
                                device=device,
                            )
                            kernel_record_expert_load(
                                dummy_ids,
                                dummy_mask,
                                dummy_load,
                                recording_enabled=toggle,
                                override=None,
                                solution=None,
                            )
                        warmed_loads.add(load_key)
        max_tokens = _max_forward_tokens() if attentions else None
        routers = [
            module
            for module in self.modules()
            if isinstance(module, DeepseekV41MoE) and module.gate.weight.is_cuda
        ]
        if routers:
            if max_tokens is None:
                max_tokens = _max_forward_tokens()
            warmed_routers = set()
            for module in routers:
                if module._fused_router_kwargs(None) is None:
                    continue
                fused_dispatch = module._fused_expert_dispatch()
                dispatch_shape = (
                    None
                    if fused_dispatch is None
                    else tuple(fused_dispatch[0].replicas.shape)
                )
                router_key = (
                    module.gate.weight.device,
                    tuple(module.gate.weight.shape),
                    module.gate.e_score_correction_bias is not None,
                    module.gate.bias_vl is not None,
                    module.topk.topk_config.top_k,
                    module.topk.topk_config.renormalize,
                    module.topk.topk_config.routed_scaling_factor,
                    module.use_mega_moe,
                    dispatch_shape,
                )
                if router_key not in warmed_routers:
                    module.warmup_router(max_tokens)
                    warmed_routers.add(router_key)
        compressor_weights = [
            module.wkv_wgate.weight
            for module in self.modules()
            if isinstance(module, DeepseekV41Compressor)
            and module.ratio == 2
            and module.wkv_wgate.weight.is_cuda
        ]
        compressor_weights.extend(
            module.joint_compressor_weight
            for module in attentions
            if module.joint_compressor_weight is not None
            and module.joint_compressor_weight.is_cuda
        )
        if compressor_weights:
            if max_tokens is None:
                max_tokens = _max_forward_tokens()
            _warmup_dsv4_linear_fp32(compressor_weights, max_tokens)
        layers = [
            module
            for module in self.modules()
            if isinstance(module, DeepseekV41DecoderLayer)
            and module.hc_attn_fn.is_cuda
            and module.hc_ffn_fn.is_cuda
        ]
        if layers:
            if max_tokens is None:
                max_tokens = _max_forward_tokens()
            _warmup_mega_mhc(layers, max_tokens)

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def get_multimodal_encoder_specs(self) -> dict[Modality, EncoderSpec]:
        if self.vision is None:
            return {}
        return {
            Modality.IMAGE: EncoderSpec(
                fn=self.image_encoder,
                deepstack=False,
                make_warmup_items=self.vision.make_image_warmup_items,
            )
        }

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]], **kwargs
    ) -> None:
        if (
            isinstance(self.model, DeepseekV41Model)
            and self.model.engram_group is not None
            and self.model.engram_group.ready
        ):
            raise RuntimeError("Published Engram group shards are immutable")
        params = dict(self.vision.named_parameters()) if self.vision is not None else {}
        loaded = set()

        def text_weights():
            for name, tensor in weights:
                raw = self._checkpoint_name(name)
                if self.vision is not None and (
                    raw.startswith(("vision.", "aligner."))
                    or raw
                    in (
                        "image_start",
                        "image_end",
                        "image_newline",
                    )
                ):
                    target = raw.replace(".attn.wqkv.", ".attn.qkv_proj.").replace(
                        ".attn.wo.", ".attn.proj."
                    )
                    if target in loaded:
                        raise ValueError(f"Duplicate V4.1 vision tensor: {name}")
                    param = params[target]
                    loader = getattr(param, "weight_loader", default_weight_loader)
                    loader(param, tensor)
                    loaded.add(target)
                else:
                    yield name, tensor

        if self.encoder_only:
            for _ in text_weights():
                pass
        else:
            self._load_text_weights(text_weights(), **kwargs)
            # Post-process only after the loader's frame is gone: its
            # parameter dict still references every loaded expert tensor, so
            # interleaving the experts there kept the loader-format copies
            # alive and doubled the expert footprint at the peak (TP4 + EP4 on
            # 141 GB GPUs ran out of memory).
            self.post_load_weights()
        missing = params.keys() - loaded
        if missing:
            raise ValueError(f"Missing V4.1 vision tensors: {sorted(missing)}")


EntryClass = DeepseekV41ForCausalLM
