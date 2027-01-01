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

"""Muse Spark language and vision runtime using portable kernels."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Protocol, cast

import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.attention.prologue import (
    fp8_projection_prologue,
    fp8_projection_prologue_folds,
)
from tokenspeed_kernel.ops.gemm import (
    fp32_router_gemv_counters,
    fp32_router_gemv_execute,
    fp32_router_gemv_execute_with_mm,
    fp32_router_gemv_plan,
    fp32_router_gemv_process_weight,
    fp32_router_gemv_split_k_parts_supported,
    fp32_router_gemv_with_mm_supported,
    mm,
    mm_has_kernel_with_features,
    mv,
    mv_weightless_rmsnorm_gated_sigmoid,
    mv_weightless_rmsnorm_gated_sigmoid_supported,
    prepare_fp8_channel_weight,
)
from tokenspeed_kernel.ops.layernorm import (
    affine_rmsnorm,
    weightless_rmsnorm,
    weightless_rmsnorm_gated_sigmoid,
)
from tokenspeed_kernel.ops.moe import (
    FUSED_ROUTING_MAX_TOKENS,
    gather_moe_routes,
    moe_sigmoid_bias_topk_routing,
    moe_sorted_gate_up,
    moe_topk,
    moe_warmup,
    prepare_nvfp4_routing,
    routed_input_scale_rmsnorm_sum,
    routed_input_scale_rmsnorm_sum_gathered,
    routed_sum_reduces_mailbox,
    warmup_moe_sorted_prefill,
)
from tokenspeed_kernel.ops.moe._cute_dsl.latent_down import (
    AllReduceMailbox,
    KimiK3LatentDownOp,
)
from tokenspeed_kernel.ops.quantization import (
    quantize_fp8,
    rmsnorm_mxfp4_quant,
    rmsnorm_nvfp4_quant,
)
from tokenspeed_kernel.ops.residual import (
    boundary_gathers_mailbox,
    post_norm_residual_pre_norm,
    post_norm_residual_pre_norm_bf16,
    post_norm_residual_pre_norm_bf16_fp8,
    residual_gate_coefficients,
)
from tokenspeed_kernel.ops.tuning import is_warming_up, kernel_warmup
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from tokenspeed_kernel.selection import resolve_kernel_override
from torch import nn
from typing_extensions import override

from tokenspeed.runtime.configs.muse_spark_config import (
    MUSE_OWNED_ROWS_MAX_TOKENS,
    MuseSparkConfig,
    muse_owned_rows_limit,
)
from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.distributed.comm_backend.projection import (
    ProjectionSpec,
    ProjectionWorkspace,
)
from tokenspeed.runtime.distributed.comm_backend.registry import get_global_backend
from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.distributed.comm_ops import (
    acquire_all_reduce_outputs,
    all_gather,
    all_reduce,
    can_acquire_all_reduce_outputs,
    prepare_projection_collectives,
    projection_gather_mm,
    projection_mm_reduce_scatter,
    projection_mm_to_owners,
    reduce_scatter,
)
from tokenspeed.runtime.distributed.mapping import Group, Mapping
from tokenspeed.runtime.distributed.process_group_manager import process_group_manager
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.forward_step import (
    get_is_capture_mode,
    get_is_cuda_graph_phase,
)
from tokenspeed.runtime.layers.dense import UnquantizedLinearMethod
from tokenspeed.runtime.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    ReplicatedLinear,
    RowParallelLinear,
)
from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
from tokenspeed.runtime.layers.moe.down_columns import MoEDownColumns
from tokenspeed.runtime.layers.moe.expert import MoELayer
from tokenspeed.runtime.layers.moe.topk import StandardTopKOutput
from tokenspeed.runtime.layers.paged_attention import (
    PagedAttention,
    RMSNormOutputGate,
    hf_sliding_window_to_window_left,
)
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.quantization.utils import (
    should_exclude_quant_module,
    should_ignore_quant_layer,
)
from tokenspeed.runtime.layers.rotary_embedding import get_rope
from tokenspeed.runtime.model_loader.weight_utils import default_weight_loader
from tokenspeed.runtime.models.base import (
    BaseCausalLM,
    BaseTransformerModel,
    RoutedExpertShape,
)
from tokenspeed.runtime.models.base.aux_capture import notify_target_capture
from tokenspeed.runtime.models.muse_spark_audio import MuseSparkAudioTower
from tokenspeed.runtime.models.muse_spark_monokernel import (
    MAX_ROWS as MONOKERNEL_MAX_ROWS,
)
from tokenspeed.runtime.models.muse_spark_monokernel import (
    MuseSparkMonokernelLayer,
    MuseSparkMonokernelState,
    enable_decode_monokernels,
    prepare_monokernel_state,
    takes_monokernels,
)
from tokenspeed.runtime.models.muse_spark_vision import MuseSparkVisionTower
from tokenspeed.runtime.moe.expert_location import ModelConfigForExpertLocation
from tokenspeed.runtime.multimodal.embedder import (
    EncoderSpec,
    MultimodalEmbedder,
)
from tokenspeed.runtime.multimodal.inputs import (
    Modality,
    MultimodalDataItem,
    MultimodalForwardContext,
)
from tokenspeed.runtime.utils import add_prefix, get_colorful_logger
from tokenspeed.runtime.utils.common import make_layers
from tokenspeed.runtime.utils.cuda_stream import StreamFork
from tokenspeed.runtime.utils.env import global_server_args_dict

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.communication._iris.muse_spark import MuseIrisState

    from tokenspeed.runtime.layers.attention.backends.base import DecodeKVView

logger = get_colorful_logger(__name__)


# Row limit of the generic column gather.
_GATHER_WORKSPACE_ROWS = 64
# A gather mailbox moves only each rank's own block, so it beats the NCCL gather well past 64 rows.
_GATHER_MAILBOX_ROWS = 512
# Past this, multicasting a full partial per rank costs more than the two-shot all-reduce (128 rows: 73 us vs 29).
_REDUCE_MAILBOX_ROWS = 64
# Row limit of the fused gather + RMSNorm + MXFP4 pre-expert path: the TP4
# Lamport mailbox capacity (ProducerAllReduce.LAMPORT_CAPACITY_ELEMENTS, 320
# rows of a 1024-wide shard); TP8 uses the same limit. In TP4 graph replay the
# fused path beat the column gather plus a separate quantize at every row
# count tested, 64 to 320, with the same bits. Pre-expert workspace rows past
# 64 serve only as the fused path's placeholder for the gathered BF16 rows,
# which it returns but does not fill.
_GATHER_MXFP4_MAX_ROWS = 320
# Row limit of the fused gather + RMSNorm (BF16 output) path, the one-shot
# Lamport window (172 rows of a 1024-wide shard). It matches the separate norm
# within one BF16 ulp, not bit for bit, so it keeps its bound.
_GATHER_RMSNORM_MAX_ROWS = 172
# The QKV projection's FP8 row window (--dense-fp8-small-m): up to 32 rows its
# decode stays on the BF16 projection.
_DENSE_FP8_QKV_MIN_ROWS = 33
_DENSE_FP8_MAX_ROWS = 128
# The GEMM family the flag runs: a weight-streaming FP8 kernel with row and
# channel scales. Loading refuses a projection no such kernel serves at either
# end of its window; the serving call selects among the FP8 kernels by the
# same traits, so with its own aligned, contiguous copies it takes that kernel.
_DENSE_FP8_FEATURES = frozenset({"weight_streaming"})


def _dense_fp8_qkv() -> bool:
    """Whether --dense-fp8-small-m runs the QKV projection in FP8. Off gfx950
    no small-M FP8 GEMM serves it, so loading refuses it
    (_DenseFp8Weight.prepare)."""
    return global_server_args_dict["dense_fp8_small_m"] == "qkv"


def _fp8_projections(forward_mode: ForwardMode) -> bool:
    """Whether this forward's rows may take the dense FP8 projections
    (--dense-fp8-small-m): decode and verify forwards only. Prompt rows write
    the K / V every later token and every prefix-cache reuse reads, so they
    stay BF16; mixed rounds never run (MuseSparkDecoderLayer.forward raises).
    Each FP8 projection also needs its row window (_DenseFp8Weight.applies).
    """
    return forward_mode.is_decode()


def _row_fp8_probe(
    rows: int, k: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Placeholders with ``_quantize_rows_fp8``'s output layout (FP8 codes,
    [rows, 1] FP32 scales), made without running it: the quantizer exists only
    where the FP8 GEMM does, so a probe elsewhere reaches the GEMM's refusal
    instead of a registry error."""
    codes = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=device)
    return codes, torch.ones(rows, 1, dtype=torch.float32, device=device)


def _quantize_rows_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row FP8 codes and scales of ``x``, with the recipe the boundary's
    FP8 copy uses (``token_fp8_amax_div``), so both give the same bits."""
    return quantize_fp8(
        x.contiguous(),
        granularity="token",
        scale_encoding="float32",
        enable_pdl=False,
        required_features=frozenset({"token_fp8_amax_div"}),
    )


class _DenseFp8Weight:
    """A projection's FP8 copy for small-M decode GEMMs (--dense-fp8-small-m).

    Holds an FP8 E4M3 copy of the projected weight with one FP32 scale per
    output channel, made after loading, and projects decode rows in
    ``[min_rows, max_rows]`` through it with per-row FP8 activations. The
    copy is made while the weights load, inside the memory saver's
    ``weights`` region, so releasing ``weights`` releases it too.
    """

    def __init__(self, name: str, enabled: bool, min_rows: int, max_rows: int) -> None:
        self.name = name
        self.enabled = enabled
        self.min_rows = min_rows
        self.max_rows = max_rows
        self.weight: torch.Tensor | None = None
        self.scale: torch.Tensor | None = None

    def check(self, weight: torch.Tensor) -> None:
        """Refuse, when enabled, a BF16 ``[N, K]`` weight no small-M FP8
        kernel serves at either end of the window. Makes no copy."""
        if not self.enabled:
            return
        n, k = weight.shape
        # Probe on placeholders of the copy's shape and layout, so a refusal
        # comes before any conversion.
        probe_weight = torch.empty(
            (n, k), dtype=torch.float8_e4m3fn, device=weight.device
        )
        probe_scale = torch.ones(n, dtype=torch.float32, device=weight.device)
        for rows in (self.min_rows, self.max_rows):
            codes, scales = _row_fp8_probe(rows, k, weight.device)
            if not mm_has_kernel_with_features(
                codes,
                probe_weight.t(),
                A_scales=scales,
                B_scales=probe_scale,
                out_dtype=torch.bfloat16,
                quant="fp8",
                features=_DENSE_FP8_FEATURES,
            ):
                raise ValueError(
                    f"--dense-fp8-small-m: no weight-streaming FP8 GEMM serves "
                    f"the {self.name} projection [{n}, {k}] at {rows} rows"
                )

    def prepare(self, weight: torch.Tensor) -> None:
        """Convert the loaded BF16 ``[N, K]`` weight when enabled, after
        ``check``, then compile the GEMM."""
        if not self.enabled:
            return
        self.check(weight)
        self.weight, self.scale = prepare_fp8_channel_weight(weight)
        # Compile the GEMM's binaries now (its warm-up compiles every row
        # tile), whatever row counts the startup warm-up forwards run.
        with kernel_warmup(enabled=True):
            self.project(weight.new_zeros(self.min_rows, weight.shape[1]), None, None)

    def applies(self, rows: int) -> bool:
        """Whether ``rows`` rows of a forward that takes the FP8 projections
        (``_fp8_projections``) project through this copy: the copy exists
        and the rows are inside its window. Every producer and consumer of
        the FP8 copy asks this with the same rows."""
        return self.weight is not None and self.min_rows <= rows <= self.max_rows

    def project(
        self,
        x: torch.Tensor,
        x_fp8: tuple[torch.Tensor, torch.Tensor] | None,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        """``x @ weight^T`` in BF16, into ``out`` when given.

        ``x_fp8`` is the per-row FP8 copy of ``x`` (codes, FP32 scales) its
        producer wrote, or None to quantize ``x`` here. Callers check
        ``applies`` first.
        """
        rows, scales = x_fp8 if x_fp8 is not None else _quantize_rows_fp8(x)
        return mm(
            rows,
            self.weight.t(),
            A_scales=scales,
            B_scales=self.scale,
            out=out,
            out_dtype=torch.bfloat16,
            quant="fp8",
        )


_gather_workspaces: dict[tuple[torch.device, torch.dtype, int, int], torch.Tensor] = {}


def _acquire_all_reduce_output(
    shape: tuple[int, ...], like: torch.Tensor, group: Group
) -> torch.Tensor | None:
    shapes = (shape,)
    if not can_acquire_all_reduce_outputs(shapes, like, group):
        return None
    return acquire_all_reduce_outputs(shapes, like, group)[0]


def _muse_all_reduce(
    iris: MuseIrisState | None,
    tensors: tuple[torch.Tensor, ...],
    group: Group,
) -> tuple[torch.Tensor, ...]:
    """Use Muse's prepared payload policy, retaining ordinary backend fallback."""
    if iris is None:
        return all_reduce(tensors, group)
    if iris.all_reduce.owns_outputs(tensors):
        return iris.reduce_outputs(tensors)
    results = []
    for tensor in tensors:
        if (
            tensor.dtype == torch.bfloat16
            and tensor.device == iris.all_reduce.device
            and tensor.is_contiguous()
            and tensor.numel() > 0
            and tensor.numel() % (iris.world_size * 8) == 0
        ):
            results.append(iris.reduce(tensor))
        else:
            results.append(all_reduce(tensor, group))
    return tuple(results)


class _OwnedRowProjections:
    """Owned-row projections through prepared projection workspaces.

    Rank ``r`` owns rows ``[r * L, (r + 1) * L)`` of the batch padded to
    ``world_size * L`` rows, ``L = ceil(rows / world_size)``.
    """

    def __init__(self, group: Group) -> None:
        self.group = group
        self.world_size = len(group)
        # Bound by prepare_communication_runtime; owned forwards require them.
        self.qkv: ProjectionWorkspace | None = None
        self.output: ProjectionWorkspace | None = None
        self.pre_expert: ProjectionWorkspace | None = None
        self.post_expert: ProjectionWorkspace | None = None

    def local_rows(self, rows: int) -> int:
        return (rows + self.world_size - 1) // self.world_size

    def gather_mm(
        self,
        x: torch.Tensor,
        rows: int,
        weight: torch.Tensor,
        workspace: ProjectionWorkspace,
    ) -> torch.Tensor:
        """All ``rows`` owned rows through this rank's ``[N, K]`` weight shard."""
        local_rows = self.local_rows(rows)
        out = x.new_empty((self.world_size * local_rows, weight.shape[0]))
        projection_gather_mm(x, local_rows, weight, out, workspace, None)
        return out[:rows]

    def matmul_reduce_scatter(
        self, x: torch.Tensor, rows: int, weight: torch.Tensor
    ) -> torch.Tensor:
        """Sum every rank's ``x @ weight.T`` partial into this rank's ``[L, N]`` rows."""
        return projection_mm_reduce_scatter(
            x, self.local_rows(rows), weight, self.output, None
        )

    def matmul_to_owners(
        self, x: torch.Tensor, rows: int, weight: torch.Tensor
    ) -> torch.Tensor:
        """Project all rows through this rank's columns; return its ``[L, world_size * N]`` rows.

        The rows are borrowed until the next owned-row projection.
        """
        return projection_mm_to_owners(
            x, self.local_rows(rows), weight, self.post_expert, None
        )

    def gather_rows(self, tensor: torch.Tensor, rows: int) -> torch.Tensor:
        """Gather every rank's ``[L, width]`` rows into ``[rows, width]``."""
        gathered = all_gather(
            tensor, self.group, dim=0, backend=get_global_backend().nccl
        )
        return gathered[:rows]


def _prepare_owned_projections(
    owned: _OwnedRowProjections, layer: nn.Module, group: Group, rows: int
) -> None:
    """Collectively prepare the four owned-row projections of every decoder layer."""
    from tokenspeed.runtime.execution.workspace import WorkspacePool

    size = owned.world_size
    projections = (
        ("gather", layer.self_attn.qkv_proj.weight),
        ("scatter", layer.self_attn.o_proj.weight),
        ("gather", layer.mlp.pre_expert_proj.weight),
        ("transpose", layer.mlp.post_expert_proj.weight),
    )
    specs = [
        ProjectionSpec(
            group=group,
            kind=kind,
            input_size=weight.shape[1] * (size if kind == "scatter" else 1),
            output_size=weight.shape[0] * (1 if kind == "scatter" else size),
            max_tokens=rows,
            dtype=torch.bfloat16,
            weight_dtype=weight.dtype,
            device=weight.device,
        )
        for kind, weight in projections
    ]
    # The projections run one after another, so they share one scratch block.
    pool = WorkspacePool(specs[0].device, initial_nbytes=0)
    for spec in specs:
        pool.allocate(*spec.scratch_specs)
    pool.freeze()
    owned.qkv, owned.output, owned.pre_expert, owned.post_expert = (
        prepare_projection_collectives(spec, None, pool) for spec in specs
    )


def _residual_boundary_overridden() -> bool:
    """Whether an override picks a kernel for the MLP boundary, with or without
    its FP8 rows. The boundary that projects and gathers must then not run."""
    return any(
        resolve_kernel_override("residual", mode, None) is not None
        for mode in ("post_norm_residual_pre_norm", "post_norm_residual_pre_norm_fp8")
    )


def _gemm_dispatch_required() -> bool:
    """Whether an explicit kernel or numerics policy owns dense projection."""
    return (
        global_server_args_dict["numerics"] in BITWISE_ENVELOPES
        or resolve_kernel_override("gemm", "mm", None) is not None
    )


class _MuseGatheredLinear(ColumnParallelLinear):
    """Muse pre-/post-expert projection with its checkpoint weight stored at .weight."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        prefix: str,
        tp_rank: int,
        tp_size: int,
        tp_group: Group,
        layer_id: int,
        layer_count: int,
        replicate_for_owned_rows: bool,
        workspace_rows: int,
    ) -> None:
        # Replicate pre-/post-expert weights to avoid gathers and project owned rows.
        mapping = global_server_args_dict.get("mapping")
        replicated = (
            tp_size > 1
            and current_platform().is_cdna4
            and len(tp_group) in (4, 8)
            and torch.get_default_dtype() == torch.bfloat16
            and (input_size, output_size) in ((4096, 8192), (8192, 4096))
            and not global_server_args_dict.get("force_deterministic_rsag", False)
            and not global_server_args_dict.get("batch_invariant_collectives", False)
            and (
                mapping is None
                or not mapping.nprocs_per_node
                or len({rank // mapping.nprocs_per_node for rank in tp_group}) == 1
            )
        )
        super().__init__(
            input_size=input_size,
            output_size=output_size,
            bias=False,
            gather_output=False,
            skip_bias_add=False,
            params_dtype=None,
            quant_config=None,
            output_sizes=None,
            prefix=prefix,
            tp_rank=0 if replicated else tp_rank,
            tp_size=1 if replicated else tp_size,
            tp_group=None if replicated else tp_group,
            use_presharded_weights=False,
            override_kernel_name=None,
            interleave_linear_and_gate=False,
        )
        self.rank = tp_rank
        self.group = tp_group
        self.gather_column_view = replicated and replicate_for_owned_rows
        # Every rank holds the whole weight, so a rank can project any columns.
        self.replicated = replicated
        self.workspace = None
        self.multicast = None
        if tp_size > 1 and (not replicated or self.gather_column_view):
            key = (self.weight.device, self.weight.dtype, workspace_rows, output_size)
            if key not in _gather_workspaces:
                _gather_workspaces[key] = self.weight.new_zeros(
                    workspace_rows, output_size
                )
            self.workspace = _gather_workspaces[key]
            # Mailboxes pool across layers, so their scope excludes the layer index.
            self.multicast = KimiK3LatentDownOp.initialize(
                group=process_group_manager.get_device_process_group(self.group),
                hidden_size=input_size,
                latent_size=output_size,
                device=self.weight.device,
                block_index=layer_id,
                layer_count=layer_count,
                model_scope=f"{prefix.split('.layers.')[0]}.{prefix.rsplit('.', 1)[-1]}",
                max_m=_GATHER_MAILBOX_ROWS,
                # Takes this call's weight view; the mailbox publishes wider blocks.
                publish_gemm=partial(_block_gemm, self),
                rank_major=True,
            )
        self.iris_state: MuseIrisState | None = None

    def _project(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        """Apply an unbiased projection, writing into ``out`` when supplied."""
        if _gemm_dispatch_required():
            result = self.quant_method.apply(SimpleNamespace(weight=weight), x, None)
        elif (
            x.shape[0] == 1 and current_platform().is_cdna4 and x.dtype == weight.dtype
        ):
            # gfx950 single rows take the GEMV even where gemm.mm would not.
            result = mv(x, weight, out=out)
        elif (
            x.dtype == weight.dtype
            and weight.shape[0] != weight.shape[1]
            and (out is None or out.is_contiguous())
        ):
            # gemm.mm selects the GEMV or GEMM the unquantized method would and
            # writes ``out`` in place, saving a copy launch. It infers the
            # weight layout from its shape, so it could read a square [N, K]
            # weight as [K, N]. Square weights take the unquantized method.
            result = mm(x, weight, out=out)
        else:
            result = self.quant_method.apply(SimpleNamespace(weight=weight), x, None)
        if out is None:
            return result
        if result.data_ptr() != out.data_ptr():
            out.copy_(result)
        return out

    def warm_local_gemm(self) -> None:
        """Run one two-row local-columns GEMM inside the warm-up scope.

        Two rows is the fewest that take the GEMM rather than the one-row
        GEMV; kernels that compile their binaries when a warm-up GEMM meets
        their weight (the skinny GEMM, the decode GEMM) compile them for this
        weight.
        """
        weight = self._local_weight()
        with kernel_warmup(enabled=True):
            self._project(weight.new_zeros((2, weight.shape[1])), weight, None)

    def _local_weight(self) -> torch.Tensor:
        if not self.gather_column_view:
            return self.weight
        width = self.output_size // len(self.group)
        return self.weight[self.rank * width : (self.rank + 1) * width]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the projection and return complete full-width rows."""
        weight = self._local_weight()
        if self.workspace is None:
            return (
                self._project(x, weight, None)
                if current_platform().is_cdna4 or self.gather_column_view
                else super().forward(x)[0]
            )
        tokens = x.shape[0]
        if self.multicast is not None and self.multicast.handles(tokens):
            return self.multicast(x, weight, output_scale=None)
        if tokens > _GATHER_WORKSPACE_ROWS:
            return all_gather(
                (
                    self._project(x, weight, None)
                    if current_platform().is_cdna4
                    else super().forward(x)[0]
                ),
                self.group,
                dim=-1,
                backend=(
                    get_global_backend()
                    if current_platform().is_cdna4
                    else get_global_backend().nccl
                ),
            )
        local_width = weight.shape[0]
        probe = self.workspace.reshape(-1)[: tokens * local_width].view(
            tokens, local_width
        )
        iris = self.iris_state
        if iris is not None and iris.gather.can_run(probe):
            gathered = (
                _acquire_all_reduce_output(
                    (tokens, self.workspace.shape[1]),
                    x,
                    self.group,
                )
                if tokens == 1
                else None
            )
            local = (
                gathered[:, self.rank * local_width : (self.rank + 1) * local_width]
                if gathered is not None
                else x.new_empty((tokens, local_width))
            )
            self._project(x, weight, local)
            return iris.gather.run(local)

        rows = (
            _acquire_all_reduce_output((tokens, self.workspace.shape[1]), x, self.group)
            if current_platform().is_cdna4
            else None
        )
        direct = rows is not None
        if rows is None:
            rows = self.workspace[:tokens]
        else:
            rows.zero_()
        local = rows[:, self.rank * local_width : (self.rank + 1) * local_width]
        self._project(x, weight, local)
        if direct:
            return _muse_all_reduce(self.iris_state, (rows,), self.group)[0]

        # Allocate before the collective so a failure cannot strand peer blocks.
        owned = torch.empty_like(rows)
        gathered = (
            _muse_all_reduce(self.iris_state, (rows,), self.group)[0]
            if current_platform().is_cdna4
            else all_reduce(rows, self.group)
        )
        if gathered is rows:
            owned.copy_(rows)
            rows.zero_()
            return owned
        return gathered

    def forward_owned_rows(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Project complete owned rows through an already replicated weight."""
        assert self.weight.shape == (self.output_size, self.input_size)
        assert self.bias is None and isinstance(
            self.quant_method, UnquantizedLinearMethod
        )
        if _gemm_dispatch_required():
            return self._project(x, self.weight, out)
        return torch.mm(x, self.weight.T, out=out)

    def forward_with_mailbox(
        self,
        x: torch.Tensor,
        consumer_handles_mailbox: bool,
    ) -> tuple[torch.Tensor, int | None]:
        """Project into the mailbox when the consumer polls it, else into full rows.

        Returns the rows, or the mailbox's ``[ranks, rows, shard]`` view, and
        the mailbox sentinel.
        """
        if (
            consumer_handles_mailbox
            and self.multicast is not None
            and self.multicast.handles(x.shape[0])
        ):
            rows = self.multicast.publish(x, self._local_weight())
            return rows, self.multicast.sentinel
        return self(x), None

    def forward_rmsnorm(self, x: torch.Tensor, norm: MuseSparkRMSNorm) -> torch.Tensor:
        """Project, gather and apply ``norm``: full-width normalized BF16 rows.

        Small batches fuse the gather and the norm into one Lamport kernel,
        which matches ``norm`` on the gathered rows within one BF16 ulp.
        """
        iris = self.iris_state
        if (
            iris is not None
            and norm.weight is not None
            and self.workspace is not None
            and x.shape[0] <= min(_GATHER_RMSNORM_MAX_ROWS, self.workspace.shape[0])
        ):
            local_weight = self._local_weight()
            local = x.new_empty((x.shape[0], local_weight.shape[0]))
            if iris.can_all_gather_rmsnorm(local, norm.weight):
                self._project(x, local_weight, local)
                return iris.all_gather_rmsnorm(
                    local, norm.weight, norm.eps, norm.weight_offset
                )
        rows = self(x)
        return norm(rows, rows.dtype)

    def forward_mxfp4(
        self,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        weight_offset: float,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Project, gather, normalize, and dynamically quantize to MXFP4."""
        if self.workspace is not None and x.shape[0] <= min(
            _GATHER_MXFP4_MAX_ROWS, self.workspace.shape[0]
        ):
            tokens = x.shape[0]
            local_width = self._local_weight().shape[0]
            gathered = (
                _acquire_all_reduce_output(
                    (1, self.workspace.shape[1]),
                    x,
                    self.group,
                )
                if tokens == 1
                else None
            )
            local = (
                gathered[:, self.rank * local_width : (self.rank + 1) * local_width]
                if gathered is not None
                else x.new_empty((tokens, local_width))
            )
            iris = self.iris_state
            if iris is not None and iris.can_all_gather_rmsnorm_mxfp4_quant(
                local, norm_weight
            ):
                self._project(x, self._local_weight(), local)
                return self.workspace[:tokens], iris.all_gather_rmsnorm_mxfp4_quant(
                    local,
                    norm_weight,
                    eps,
                    weight_offset,
                )
        rows = self(x)
        return rows, rmsnorm_mxfp4_quant(rows, norm_weight, eps, weight_offset)


class MuseSparkRMSNorm(nn.Module):
    """RMSNorm weights with a checkpoint center; input-scale norms only lend them to fused kernels."""

    def __init__(
        self,
        hidden_size: int,
        eps: float,
        has_weight: bool,
        weight_offset: float,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight_offset = weight_offset
        if has_weight:
            self.weight = nn.Parameter(torch.empty(hidden_size))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        """Normalize ``x`` in FP32 and store the result in ``out_dtype``."""
        if self.weight is None:
            return weightless_rmsnorm(x, self.eps, out_dtype)
        return affine_rmsnorm(x, self.weight, self.eps, self.weight_offset, out_dtype)


class QKVOGateParallelLinear(ColumnParallelLinear):
    """Tensor-parallel Q/K/V projection with one extra query-sized output gate.

    Packing the gate into the QKV GEMM issues one wider projection per layer
    instead of two narrower ones. Q and the gate shard by rank; K and V shard
    by replicated KV head, as in ``QKVParallelLinear``.
    """

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
        tp_rank: int,
        tp_size: int,
        tp_group: tuple[int, ...] | None,
        replicate_for_owned_rows: bool,
    ) -> None:
        if total_num_heads % tp_size:
            raise ValueError("num_attention_heads must be divisible by attention TP")
        self.num_heads = total_num_heads // tp_size
        if tp_size >= total_num_kv_heads:
            if tp_size % total_num_kv_heads:
                raise ValueError("attention TP must divide replicated KV heads")
            self.num_kv_heads = 1
            self.num_kv_head_replicas = tp_size // total_num_kv_heads
        else:
            if total_num_kv_heads % tp_size:
                raise ValueError(
                    "num_key_value_heads must be divisible by attention TP"
                )
            self.num_kv_heads = total_num_kv_heads // tp_size
            self.num_kv_head_replicas = 1
        self.q_shard = self.num_heads * head_size
        self.kv_shard = self.num_kv_heads * head_size
        local = 2 * self.q_shard + 2 * self.kv_shard
        super().__init__(
            input_size=hidden_size,
            output_size=local * tp_size,
            bias=False,
            gather_output=False,
            skip_bias_add=False,
            params_dtype=None,
            quant_config=quant_config,
            output_sizes=None,
            prefix=prefix,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            use_presharded_weights=False,
            override_kernel_name=None,
            interleave_linear_and_gate=False,
        )
        self.replicate_for_owned_rows = (
            replicate_for_owned_rows
            and isinstance(self.quant_method, UnquantizedLinearMethod)
            and self.weight.dtype == torch.bfloat16
        )
        if self.replicate_for_owned_rows:
            # One Parameter owns the rank-major matrix; small batches use its
            # contiguous original TP view, including after an in-place reload.
            self.weight.data = torch.empty(
                (local * tp_size, hidden_size),
                dtype=self.weight.dtype,
                device=self.weight.device,
            )
        self.iris_state: MuseIrisState | None = None
        # The local weight's FP8 copy (--dense-fp8-small-m qkv).
        if _dense_fp8_qkv() and not isinstance(
            self.quant_method, UnquantizedLinearMethod
        ):
            raise ValueError(
                f"--dense-fp8-small-m converts a BF16 QKV weight; {prefix} is "
                f"quantized by {type(self.quant_method).__name__}"
            )
        self.dense_fp8 = _DenseFp8Weight(
            "qkv_proj",
            _dense_fp8_qkv(),
            _DENSE_FP8_QKV_MIN_ROWS,
            _DENSE_FP8_MAX_ROWS,
        )

    def prepare_fp8_weight(self) -> None:
        """Make the local weight's FP8 copy from the loaded weight."""
        self.dense_fp8.prepare(self._local_weight().data)

    def forward_rows(
        self,
        input_: torch.Tensor,
        input_fp8: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        """Project normalized rows of a forward that takes the FP8 projections
        (``_fp8_projections``), given their per-row FP8 copy or None: through
        the FP8 copy where ``_DenseFp8Weight.applies``, else in BF16."""
        if self.dense_fp8.applies(input_.shape[0]):
            return self.dense_fp8.project(input_, input_fp8, None)
        return self(input_)[0]

    def _local_weight(self) -> torch.Tensor:
        if not self.replicate_for_owned_rows:
            return self.weight
        width = 2 * self.q_shard + 2 * self.kv_shard
        return self.weight[self.tp_rank * width : (self.tp_rank + 1) * width]

    def forward(self, input_, block_scale=None, output_dtype=None):
        if not self.replicate_for_owned_rows:
            return super().forward(input_, block_scale, output_dtype)
        assert block_scale is None and output_dtype is None
        return (
            self.quant_method.apply(
                SimpleNamespace(weight=self._local_weight()), input_, None
            ),
            None,
        )

    def project_owned_rows(
        self, inputs: torch.Tensor, global_rows: int
    ) -> torch.Tensor:
        """Borrow symmetric Q/K/V/gate output until all peer reads finish."""
        assert self.replicate_for_owned_rows
        assert inputs.dtype == self.weight.dtype == torch.bfloat16
        assert inputs.is_contiguous()
        local_rows = (global_rows + self.tp_size - 1) // self.tp_size
        assert inputs.shape == (local_rows, self.input_size)
        iris = self.iris_state
        assert iris is not None
        output = iris.acquire_owned_qkvg_output(global_rows)
        source_start = inputs.data_ptr()
        source_end = source_start + inputs.numel() * inputs.element_size()
        target_start = output.data_ptr()
        target_end = target_start + output.numel() * output.element_size()
        assert source_end <= target_start or target_end <= source_start
        if _gemm_dispatch_required():
            output.copy_(self.quant_method.apply(self, inputs, None))
        else:
            torch.mm(inputs, self.weight.T, out=output)
        return output

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: str,
    ) -> None:
        sizes = {
            "q": self.q_shard,
            "k": self.kv_shard,
            "v": self.kv_shard,
            "g": self.q_shard,
        }
        offsets = {
            "q": 0,
            "k": self.q_shard,
            "v": self.q_shard + self.kv_shard,
            "g": self.q_shard + 2 * self.kv_shard,
        }
        if loaded_shard_id not in sizes:
            raise ValueError(f"unsupported QKV gate shard {loaded_shard_id!r}")
        output_dim = param.output_dim
        shard_size = sizes[loaded_shard_id]
        ranks = (
            range(self.tp_size) if self.replicate_for_owned_rows else (self.tp_rank,)
        )
        local_width = 2 * self.q_shard + 2 * self.kv_shard
        for rank in ranks:
            if loaded_shard_id in ("q", "g"):
                start = rank * shard_size
            else:
                start = (rank // self.num_kv_head_replicas) * shard_size
            destination = offsets[loaded_shard_id]
            if self.replicate_for_owned_rows:
                destination += rank * local_width
            param.data.narrow(output_dim, destination, shard_size).copy_(
                loaded_weight.narrow(output_dim, start, shard_size)
            )


def _block_gemm(
    linear: LinearBase,
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """``x`` through this rank's ``weight`` block, written into ``out``.

    ``mm`` picks the kernel the projection's own forward would, so the
    published rows carry the bits an unpublished projection would have.
    """
    method = linear.quant_method
    return mm(
        x, weight, out=out, plan=method.kernel_plan if method.batch_invariant else None
    )


def _bind_mailbox(
    linear: LinearBase,
    shard_group: dist.ProcessGroup,
    layer_id: int,
    config: MuseSparkConfig,
    prefix: str,
    ranks: int,
) -> KimiK3LatentDownOp | None:
    """Bind a pooled NVLS mailbox for one BF16 sharded projection, or None.

    A mailbox row is ``ranks`` blocks of ``linear.output_size`` columns: one
    block, and each rank publishes its column slice of a gathered projection;
    one block per rank, and each publishes its full partial for a consumer
    that reduces them. The publish runs the projection's own BF16 kernels, so
    a quantized projection is left to its forward.
    """
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )

    if not isinstance(linear.quant_method, UnquantizedLinearMethod):
        return None
    # Mailboxes pool across layers, so the scope must exclude the layer index.
    model_scope = f"{prefix.split('.layers.')[0]}.{linear.prefix.rsplit('.', 1)[-1]}"
    return KimiK3LatentDownOp.initialize(
        group=process_group_manager.get_device_process_group(shard_group),
        hidden_size=linear.weight.shape[1],
        latent_size=linear.output_size * ranks,
        device=torch.device("cuda", torch.cuda.current_device()),
        block_index=layer_id,
        layer_count=config.num_hidden_layers,
        model_scope=model_scope,
        max_m=_REDUCE_MAILBOX_ROWS,
        # Pooled across layers: the weight must come from the call, never the closure.
        publish_gemm=lambda x, weight, out: _block_gemm(linear, x, weight, out),
        rank_major=True,
    )


def _no_route_sum_gemm(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    raise RuntimeError("the routed-sum kernel stores its own partial into this mailbox")


def _bind_ep_all_reduce(
    group: Group, width: int, layer_id: int, config: MuseSparkConfig, prefix: str
) -> KimiK3LatentDownOp | None:
    """Bind a pooled NVLS mailbox holding one routed-sum partial per EP rank, or None."""
    return KimiK3LatentDownOp.initialize(
        group=process_group_manager.get_device_process_group(group),
        hidden_size=width,
        latent_size=width * len(group),
        device=torch.device("cuda", torch.cuda.current_device()),
        block_index=layer_id,
        layer_count=config.num_hidden_layers,
        # Mailboxes pool across layers, so the scope excludes the layer index.
        model_scope=f"{prefix.split('.layers.')[0]}.ep_all_reduce",
        max_m=_REDUCE_MAILBOX_ROWS,
        publish_gemm=_no_route_sum_gemm,
        rank_major=False,
    )


class _ScaledHeadNorm(nn.Module):
    """A weightless per-head RMSNorm whose heads scale by a constant, for the attention prologue.

    The fp32 weight carries the constant exactly, so ``x * rsqrt(mean(x^2) + eps) * scale``
    keeps the checkpoint's query scale unrounded.
    """

    def __init__(self, head_dim: int, scale: float, eps: float) -> None:
        super().__init__()
        self.register_buffer(
            "weight",
            torch.full((head_dim,), scale, dtype=torch.float32),
            persistent=False,
        )
        self.weight_offset = 0.0
        self.variance_epsilon = eps


class MuseSparkAttention(nn.Module):
    """GQA with weightless QK norm and per-head normalized output gates."""

    def __init__(
        self,
        config: MuseSparkConfig,
        mapping: Mapping,
        layer_id: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
        reduce_in_boundary: bool,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.tp_size = mapping.attn.tp_size
        self.head_dim = config.head_dim
        self.q_scale = config.qk_scale_factor
        self.rms_norm_eps = config.rms_norm_eps
        self.qkv_proj = QKVOGateParallelLinear(
            hidden_size=config.hidden_size,
            head_size=config.head_dim,
            total_num_heads=config.num_attention_heads,
            total_num_kv_heads=config.num_key_value_heads,
            quant_config=quant_config,
            prefix=add_prefix("qkv_proj", prefix),
            tp_rank=mapping.attn.tp_rank,
            tp_size=mapping.attn.tp_size,
            tp_group=mapping.attn.tp_group,
            replicate_for_owned_rows=(
                layer_id > 0
                and current_platform().is_cdna4
                and mapping.pp_size == 1
                and mapping.attn.tp_size == mapping.moe.tp_ep_size
                and mapping.attn.tp_size in (4, 8)
                and (mapping.moe.tp_size == 1 or mapping.moe.ep_size == 1)
                and mapping.attn.tp_group == mapping.moe.tp_ep_group
                and config.hidden_size == 8192
                and config.num_attention_heads == 128
                and config.num_key_value_heads == 16
                and config.head_dim == 64
            ),
        )
        self.num_heads = self.qkv_proj.num_heads
        self.num_kv_heads = self.qkv_proj.num_kv_heads
        self.q_size = self.qkv_proj.q_shard
        self.kv_size = self.qkv_proj.kv_shard
        self.o_proj = RowParallelLinear(
            input_size=config.num_attention_heads * config.head_dim,
            output_size=config.hidden_size,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=False,
            params_dtype=None,
            reduce_results=False,
            quant_config=quant_config,
            prefix=add_prefix("o_proj", prefix),
            tp_rank=mapping.attn.tp_rank,
            tp_size=mapping.attn.tp_size,
            tp_group=mapping.attn.tp_group,
            use_presharded_weights=False,
            override_kernel_name=None,
            interleave_linear_and_gate=False,
        )
        self.rotary_emb = (
            get_rope(
                config.head_dim,
                rotary_dim=config.head_dim,
                max_position=config.max_position_embeddings,
                base=config.layer_rope_theta[layer_id],
                is_neox_style=False,
                rope_scaling=None,
                dtype=torch.float32,
                partial_rotary_factor=1.0,
            )
            if config.uses_rope(layer_id)
            else None
        )
        # The fused owned-row receiver uses an empty table for NoPE layers.
        self.register_buffer(
            "nope_cos_sin_cache",
            (
                torch.empty(1, 0, dtype=torch.float32)
                if current_platform().is_cdna4
                else None
            ),
            persistent=False,
        )
        self.q_norm = _ScaledHeadNorm(config.head_dim, self.q_scale, self.rms_norm_eps)
        self.k_norm = _ScaledHeadNorm(config.head_dim, 1.0, self.rms_norm_eps)
        self.o_proj_multicast = (
            _bind_mailbox(
                self.o_proj,
                mapping.attn.tp_group,
                layer_id,
                config,
                prefix,
                self.tp_size,
            )
            if not current_platform().is_cdna4
            and reduce_in_boundary
            and self.tp_size > 1
            else None
        )
        window = config.sliding_window[layer_id]
        self.attn = PagedAttention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            logit_cap=0.0,
            v_head_dim=-1,
            sliding_window_size=(
                hf_sliding_window_to_window_left(window) if window is not None else -1
            ),
            rotary_emb=self.rotary_emb,
            qk_norm=(self.q_norm, self.k_norm),
        )
        # --owned-attention-output all-to-all: owned-row rounds send each token
        # owner its rows of every rank's heads and project them through the
        # whole output projection there, instead of reduce-scattering per-rank
        # partials. The whole weight is gathered after loading into a
        # projection of its own (prepare_owned_output_weight).
        self.owned_heads_to_owners = _owned_heads_to_owners(self.o_proj)
        self.owned_output_proj: ReplicatedLinear | None = None
        self.iris_state: MuseIrisState | None = None
        self.owned_projections: _OwnedRowProjections | None = (
            _OwnedRowProjections(mapping.attn.tp_group)
            if self.tp_size > 1 and current_platform().is_nvidia
            else None
        )

    def _acquire_projection_output(self, x: torch.Tensor) -> torch.Tensor | None:
        """Borrow the all-reduce producer buffer for the projection, if compatible."""
        linear = self.o_proj
        return (
            _acquire_all_reduce_output(
                (x.shape[0], linear.output_size),
                x,
                linear.tp_group,
            )
            if linear.tp_size > 1
            and type(linear.quant_method) is UnquantizedLinearMethod
            and linear.bias is None
            and linear.input_is_parallel
            and not linear.reduce_results
            and x.dtype == linear.weight.dtype
            and not _gemm_dispatch_required()
            else None
        )

    def _project_output(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Project ``x`` and defer the TP reduction to the consuming operation."""
        linear = self.o_proj
        output = self._acquire_projection_output(x)
        return (
            RowParallelLinear.forward(linear, x)[0]
            if output is None
            else mv(x, linear.weight, out=output)
        )

    def _transpose_fp8_qkv(
        self,
        projected: torch.Tensor,
        positions: torch.Tensor,
        rows: int,
        ctx: ForwardContext,
    ) -> torch.Tensor | None:
        """Exchange prepared heads on equal TP4 shards of a cached extend."""
        iris = self.iris_state
        assert iris is not None
        if not iris.can_exchange_fp8_qkv(rows) or positions.shape != (rows,):
            return None
        cache = self.attn.fp8_extend_target(ctx, rows)
        if cache is None:
            return None
        # Each local token has one bundle per destination in projection order.
        local = None
        if self.rotary_emb is not None:
            shard = positions.chunk(self.tp_size)[iris.all_reduce.rank_in_group]
            local = shard.repeat_interleave(self.tp_size)
        norm, rotary = self.attn.head_steps(local)
        assert norm is not None
        return iris.all_to_all_fp8_qkv(projected, norm, rotary, cache)

    def forward(
        self,
        positions: torch.Tensor,
        normalized: torch.Tensor,
        normalized_fp8: tuple[torch.Tensor, torch.Tensor] | None,
        ctx: ForwardContext,
        owned_global_rows: int | None,
        heads_to_owners_rows: int | None,
    ) -> tuple[torch.Tensor, int | None, int]:
        """Attend over rows already passed through ``normalize``.

        ``heads_to_owners_rows``: the global row count when the attention
        heads go to the token owners, which project them
        (``_heads_to_owners_applies``, ``_project_owned_heads``); returns this
        rank's owned rows then. None projects here.
        ``normalized_fp8`` is the rows' per-row FP8 copy from their producer,
        or None.
        """
        # NVIDIA gathers owned rows into the projection; Iris projects them in place.
        # heads_to_owners runs on Iris owned rows (_heads_to_owners_applies
        # needs an Iris state, which only gfx950 prepares), never on the
        # NVIDIA gathered rows.
        gathered = owned_global_rows is not None and self.owned_projections is not None
        heads_to_owners = heads_to_owners_rows is not None
        owner_gate = None
        defer_gate = False
        if owned_global_rows is not None and not gathered:
            projected = self.qkv_proj.project_owned_rows(normalized, owned_global_rows)
            iris = self.iris_state
            assert iris is not None
            if heads_to_owners:
                # The direct return keeps the gate live beside the heads.
                # Uneven shards need the exchange to zero their padding.
                defer_gate = (
                    owned_global_rows == heads_to_owners_rows
                    and ctx.forward_mode.is_extend()
                    and ctx.token_to_kv_pool.dtype == torch.float8_e4m3fn
                    and iris.can_return_owner_heads(owned_global_rows)
                    and _collective_payload(ctx.forward_mode) == "bf16"
                    and not get_is_capture_mode()
                    and not torch.cuda.is_current_stream_capturing()
                )
                if not defer_gate:
                    owner_gate = iris.owned_gate_columns(projected, owned_global_rows)
        if (
            owned_global_rows is not None
            and not gathered
            and owned_global_rows >= MUSE_OWNED_QKVG_MIN_TOKENS
            and ctx.forward_mode.is_extend()
            and ctx.token_to_kv_pool.dtype == torch.bfloat16
            and normalized.dtype == torch.bfloat16
            and (self.head_dim, self.q_size, self.kv_size)
            == (64, 8192 // self.tp_size, 1024 // self.tp_size)
        ):
            cos_sin_cache = (
                self.rotary_emb.cos_sin_cache
                if self.rotary_emb is not None
                else self.nope_cos_sin_cache
            )
            q, k, v, output_gate = iris.all_to_all_transpose_qkvg_norm_rope(
                projected,
                owned_global_rows,
                positions,
                cos_sin_cache,
                self.rms_norm_eps,
                self.q_scale,
                payload=_collective_payload(ctx.forward_mode),
                gate=not heads_to_owners,
            )
            prepared = self.attn.store_prepared(q, k, v, ctx)
            output = self.attn.attend(prepared.q, prepared.k, prepared.v, ctx)
            if heads_to_owners:
                return self._project_owned_heads(output, owner_gate, owned_global_rows)
            gated = False
        else:
            fused = None
            if gathered:
                owned = self.owned_projections
                qkv_gate = owned.gather_mm(
                    normalized, owned_global_rows, self.qkv_proj.weight, owned.qkv
                )
            elif owned_global_rows is not None:
                query = (
                    self._transpose_fp8_qkv(
                        projected, positions, owned_global_rows, ctx
                    )
                    if defer_gate
                    else None
                )
                # Warmup runs both exchanges. Fresh attention still needs BF16 K/V.
                if query is not None and not is_warming_up():
                    q, k, v = query, None, None
                else:
                    qkv_gate = iris.all_to_all_transpose_qkvg(
                        projected,
                        owned_global_rows,
                        payload=_collective_payload(ctx.forward_mode),
                        gate=not heads_to_owners,
                    )
                    if is_warming_up():
                        # Smaller decodes own no rows and take the merged launch.
                        self._fp8_projection_prologue(qkv_gate, None, positions, ctx)
                    if heads_to_owners:
                        q, k, v = qkv_gate.split(
                            (self.q_size, self.kv_size, self.kv_size), dim=-1
                        )
                if heads_to_owners:
                    if defer_gate:
                        # The transpose retires all ranks' previous reads.
                        target = iris.acquire_owner_heads(owned_global_rows)
                        heads = self.attn(q, k, v, positions, ctx, owner_heads=target)
                        if heads is target.output:
                            gate = projected.view(-1, 4608)[:, 2560:]
                            return self._project_returned_heads(
                                heads, gate, iris.acquire_owned_gate(owned_global_rows)
                            )
                        # This schedule returned local heads. Save the gate
                        # before the ordinary exchange reuses the projection.
                        owner_gate = iris.owned_gate_columns(
                            projected, owned_global_rows
                        )
                    else:
                        heads = self.attn(q, k, v, positions, ctx)
                    return self._project_owned_heads(
                        heads, owner_gate, owned_global_rows
                    )
            elif normalized.shape[0] == 0:
                return normalized.new_empty((0, self.hidden_size)), None, 1
            else:
                fused = self._fp8_projection_prologue(
                    normalized, normalized_fp8, positions, ctx
                )
                if fused is None:
                    qkv_gate = (
                        self.qkv_proj.forward_rows(normalized, normalized_fp8)
                        if _fp8_projections(ctx.forward_mode)
                        else self.qkv_proj(normalized)[0]
                    )
            if fused is not None:
                # K/V are in the cache and the query is prepared.
                (q, output_gate), k, v = fused, None, None
            else:
                q, k, v, output_gate = qkv_gate.split(
                    (self.q_size, self.kv_size, self.kv_size, self.q_size), dim=-1
                )
            # Attention gates its own output (in the decode kernel's store
            # where it can); a single row keeps it for the output GEMV below.
            gated = q.shape[0] > 1
            output = self.attn(
                q,
                k,
                v,
                positions,
                ctx,
                rmsnorm_output_gate=(
                    RMSNormOutputGate(output_gate, self.rms_norm_eps) if gated else None
                ),
            )
        if not gated:
            output = output.contiguous()
            # One row normalizes and gates inside the output projection's GEMV.
            projection_out = (
                self._acquire_projection_output(output)
                if not heads_to_owners
                and output.shape[0] == 1
                and mv_weightless_rmsnorm_gated_sigmoid_supported(
                    output,
                    output_gate,
                    self.o_proj.weight,
                    self.num_heads,
                    self.head_dim,
                )
                else None
            )
            if projection_out is not None:
                projected = mv_weightless_rmsnorm_gated_sigmoid(
                    output,
                    output_gate,
                    self.o_proj.weight,
                    self.num_heads,
                    self.rms_norm_eps,
                    projection_out,
                )
                return projected, None, 1
            output = weightless_rmsnorm_gated_sigmoid(
                output,
                output_gate,
                self.num_heads,
                self.head_dim,
                self.rms_norm_eps,
                pdl_enabled(),
            )
        if gathered:
            # NVIDIA returns its owned rows already reduced.
            return (
                self.owned_projections.matmul_reduce_scatter(
                    output, owned_global_rows, self.o_proj.weight
                ),
                None,
                1,
            )
        if heads_to_owners:
            # No QKVG exchange ran (all rows projected here): gated already.
            return self._project_owned_heads(output, None, heads_to_owners_rows)
        return self._project(output)

    def _fp8_projection_prologue(
        self,
        normalized: torch.Tensor,
        normalized_fp8: tuple[torch.Tensor, torch.Tensor] | None,
        positions: torch.Tensor,
        ctx: ForwardContext,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Decode rows' FP8 projection and prologue in two launches: the prepared
        query and the output gate, with K/V written. None where the regular
        projection and prologue run."""
        rows = normalized.shape[0]
        projection = self.qkv_proj.dense_fp8
        # The fused launch replaces the FP8 GEMM and the GQA prologue, so a
        # numerics policy or an override of either keeps them apart.
        if (
            not ctx.forward_mode.is_decode()
            or not _fp8_projections(ctx.forward_mode)
            or projection.weight is None
            or _gemm_dispatch_required()
            or resolve_kernel_override("attention", "gqa_prologue", None) is not None
        ):
            return None
        serves = projection.applies(rows)
        if rows == 0 or not (serves or is_warming_up()):
            return None
        request = self.attn.prologue_request(normalized, positions, ctx)
        if not serves:
            # A startup decode outside the window may be the only one before
            # serving, so it compiles the window's binaries without running
            # them. Nothing reads the stand-in rows, slots or positions.
            rows = projection.max_rows
            normalized_fp8 = (
                normalized.new_empty(
                    (rows, self.hidden_size), dtype=torch.float8_e4m3fn
                ),
                normalized.new_empty((rows,), dtype=torch.float32),
            )
            cache, rotary = request["cache"], request["rotary"]
            request["cache"] = replace(cache, slots=cache.slots.new_empty(rows))
            if rotary is not None:
                request["rotary"] = replace(
                    rotary,
                    positions=rotary.positions.new_empty(
                        (*rotary.positions.shape[:-1], rows)
                    ),
                )
        if not fp8_projection_prologue_folds(
            rows, projection.weight, **request, solution=None, override=None
        ):
            return None
        codes, scales = (
            normalized_fp8
            if normalized_fp8 is not None
            else _quantize_rows_fp8(normalized)
        )
        prepared = fp8_projection_prologue(
            codes,
            scales,
            projection.weight,
            projection.scale,
            **request,
            solution=None,
            override=None,
            compile_only=not serves,
        )
        return prepared if serves else None

    def _project_owned_heads(
        self, heads: torch.Tensor, gate: torch.Tensor | None, rows: int
    ) -> tuple[torch.Tensor, None, int]:
        """Project this rank's heads of all rows on the token owners.

        The heads [rows, heads * head_dim] go to the token owners (an
        all-to-all). With ``gate``, the owner's rows of every rank's gate
        (``owned_gate_columns``), the heads come ungated and each owner
        normalizes and gates its rows, writing the gated rows over ``gate``
        in place (its values are gone afterwards); None means they are gated
        already. Each owner then projects its rows through the whole output
        projection. Replaces the per-rank partial projection plus
        owned-row reduce-scatter (``--owned-attention-output all-to-all``); a
        summation-order change. Returns this rank's owned rows [ceil(rows /
        tp_size), hidden_size].
        """
        gathered = self.iris_state.all_to_all_heads_to_owners(
            heads.reshape(rows, -1), rows
        )
        if gate is None:
            return self.owned_output_proj(gathered)[0], None, 1
        return self._project_returned_heads(gathered, gate, gate)

    def _project_returned_heads(
        self, gathered: torch.Tensor, gate: torch.Tensor, out: torch.Tensor
    ) -> tuple[torch.Tensor, None, int]:
        """Gate joined heads with the copied gate or a view of the projection."""
        # One row per rank's heads: the same per-head tiles, so the same bits,
        # as gating on the head ranks (BF16 payload; under int8-block16 the
        # gate here was never encoded). The gated rows overwrite the gate's
        # borrowed buffer (acquire_owned_gate) instead of new storage.
        local_width = self.num_heads * self.head_dim
        gated = weightless_rmsnorm_gated_sigmoid(
            gathered.view(-1, local_width),
            gate.view(-1, local_width),
            self.num_heads,
            self.head_dim,
            self.rms_norm_eps,
            pdl_enabled(),
            out=out.view(-1, local_width),
        )
        return self.owned_output_proj(gated.view_as(gathered))[0], None, 1

    def prepare_owned_output_weight(self) -> None:
        """Gather the whole output projection for ``_project_owned_heads``.

        Runs once the shards are loaded; a no-op unless
        ``--owned-attention-output all-to-all``.
        """
        if not self.owned_heads_to_owners:
            return
        linear = self.o_proj
        group = process_group_manager.get_device_process_group(linear.tp_group)
        shards = [torch.empty_like(linear.weight) for _ in range(linear.tp_size)]
        dist.all_gather(shards, linear.weight.data, group=group)
        # The whole [hidden, hidden] projection, unquantized BF16 as
        # _owned_heads_to_owners requires, with its own linear method (its
        # GEMM is planned for this weight's K, not the shard's). A module
        # parameter, so dummy loading, which fills the parameters only after
        # this runs, fills it too.
        with torch.device(linear.weight.device):
            projection = ReplicatedLinear(
                input_size=linear.input_size,
                output_size=linear.output_size,
                bias=False,
                params_dtype=linear.weight.dtype,
                quant_config=None,
                prefix=f"{linear.prefix}.owned",
            )
        # Rank r's input columns are its heads, the order the all-to-all lays
        # the gathered heads in.
        projection.weight.data.copy_(torch.cat(shards, dim=1))
        projection.quant_method.process_weights_after_loading(projection)
        self.owned_output_proj = projection

    def forward_sliding_tail(
        self,
        positions: torch.Tensor,
        normalized: torch.Tensor,
        normalized_fp8: tuple[torch.Tensor, torch.Tensor] | None,
        ctx: ForwardContext,
        cache: DecodeKVView,
        stream: torch.Tensor,
        post_norm: MuseSparkRMSNorm,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        pre_norm: MuseSparkRMSNorm,
        iris: MuseIrisState,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sliding decode rows through attention and the attention boundary.

        Projects and prepares the query (writing K/V), then one launch attends,
        applies the gated norm and o_proj, all-reduces and runs the boundary
        (MuseIrisState.sliding_attention_boundary). Returns the FP32 residual,
        router input and pre-expert input. The caller checked
        can_sliding_attention_boundary. ``normalized_fp8`` is the rows' per-row
        FP8 copy from their producer, or None.
        """
        qkv_gate = (
            self.qkv_proj.forward_rows(normalized, normalized_fp8)
            if _fp8_projections(ctx.forward_mode)
            else self.qkv_proj(normalized)[0]
        )
        q, k, v, output_gate = qkv_gate.split(
            (self.q_size, self.kv_size, self.kv_size, self.q_size), dim=-1
        )
        prepared = self.attn.prologue(q, k, v, positions, ctx)
        return iris.sliding_attention_boundary(
            prepared.q.view(-1, self.num_heads, self.head_dim),
            cache.k_cache,
            cache.v_cache,
            cache.page_table,
            cache.seq_lens,
            cache.max_seqlen_k,
            self.attn.sliding_window_size,
            self.attn.scaling,
            output_gate,
            self.o_proj.weight,
            stream,
            post_norm.weight,
            alpha,
            beta,
            pre_norm.weight,
            self.rms_norm_eps,
            post_norm.eps,
            post_norm.weight_offset,
            pre_norm.eps,
            pre_norm.weight_offset,
        )

    def _project(self, output: torch.Tensor) -> tuple[torch.Tensor, int | None, int]:
        """Project attended rows; a batch the mailbox serves publishes its partial for the boundary to reduce."""
        if current_platform().is_cdna4:
            return self._project_output(output), None, 1
        multicast = self.o_proj_multicast
        tokens = output.shape[0]
        if (
            multicast is not None
            and multicast.handles(tokens)
            and boundary_gathers_mailbox(tokens, self.hidden_size, self.tp_size)
        ):
            rows = multicast.publish(output, self.o_proj.weight)
            return rows, multicast.sentinel, self.tp_size
        output, _ = self.o_proj(output)
        return output, None, 1


# Every decoder gain is stored as its deviation from unity; the output gain is not.
ZERO_CENTERED_GAIN_OFFSET = 1.0
OUTPUT_GAIN_OFFSET = 0.0
# Norm-preserving residual gate epsilon, fixed by the architecture.
RESIDUAL_GATE_EPS = 1e-3
MUSE_OWNED_ROWS_MIN_TOKENS = 192
MUSE_OWNED_QKVG_MIN_TOKENS = 2048
# NVIDIA owns rows from here; below it the split collectives cost more than they save.
MUSE_OWNED_PROJECTIONS_MIN_TOKENS = 2048


def _owned_heads_to_owners(o_proj: nn.Module) -> bool:
    """Whether --owned-attention-output all-to-all applies to this output
    projection; the owner-side projection takes the whole weight in BF16."""
    if global_server_args_dict["owned_attention_output"] != "all-to-all":
        return False
    if not (
        isinstance(o_proj.quant_method, UnquantizedLinearMethod)
        and o_proj.weight.dtype == torch.bfloat16
    ):
        raise ValueError(
            "--owned-attention-output all-to-all needs a BF16 output projection"
        )
    return True


def _heads_to_owners_applies(
    owned_global_rows: int | None,
    iris: "MuseIrisState | None",
    forward_mode: ForwardMode,
    attention: nn.Module,
) -> bool:
    """Whether this forward's attention output takes the heads all-to-all: an
    owned-row prefill (extend) forward on Iris with the gathered output weight;
    other forward modes keep the reduce-scatter."""
    return (
        owned_global_rows is not None
        and iris is not None
        and forward_mode.is_extend()
        and attention.owned_output_proj is not None
    )


def _heads_refusal(cause: str) -> str:
    return (
        "--owned-attention-output all-to-all needs Muse Spark's Iris owned-row "
        f"prefill, which this server does not run ({cause}); serve with "
        "--owned-attention-output reduce-scatter"
    )


def _payload_refusal(cause: str) -> str:
    return (
        "--prefill-collective-payload int8-block16 needs Muse Spark's Iris "
        f"owned-row prefill, which this server does not run ({cause}); serve with "
        "--prefill-collective-payload bf16"
    )


def _collective_payload(forward_mode: ForwardMode) -> str:
    """Return the owned-row collective payload encoding for a forward mode.

    Extend forwards take the --prefill-collective-payload choice; decode (and
    verify), mixed and idle forwards keep BF16.
    """
    if forward_mode.is_extend():
        return global_server_args_dict["prefill_collective_payload"]
    return "bf16"


def _owned_exit_wait(
    owned_global_rows: int, iris: MuseIrisState, forward_mode: ForwardMode
) -> bool:
    """Whether a layer's owned-row collectives wait at exit for peers' reads.

    Decode (and verify) layers below the QKVG all-to-all's rows launch them
    in the order "Owned-row exit waits" (MuseIrisState) covers, so they skip
    the waits where the producer buffer allows; the forward's final row gather
    and the draft taps keep theirs. Extend forwards keep every wait.
    """
    return not (
        forward_mode.is_decode()
        and owned_global_rows < MUSE_OWNED_QKVG_MIN_TOKENS
        and iris.can_skip_owned_exit_waits(owned_global_rows)
    )


def _warm_exit_free_boundaries(
    norms: Iterable[tuple[nn.Module, nn.Module]], width: int, device: torch.device
) -> None:
    """Compile the residual boundary that writes the row gather's source.

    Exit-free decode layers write their next input into pull scratch with
    write-through stores (MuseSparkDecoderLayer), a kernel variant no startup
    forward may reach. ``norms`` holds each layer's post-feedforward norm
    with the next layer's input norm. One row a pair, into a scratch tensor
    rather than the symmetric buffer: only the norms' constants, the dtypes
    and the 16-byte alignment select the compiled kernel.
    """
    if resolve_kernel_override("residual", "post_norm_residual_pre_norm", None):
        return
    stream = torch.zeros((1, width), dtype=torch.float32, device=device)
    branch = torch.zeros((1, width), dtype=torch.bfloat16, device=device)
    coefficient = torch.zeros(width, dtype=torch.float32, device=device)
    next_input = torch.empty((1, width), dtype=torch.bfloat16, device=device)
    for post_norm, next_norm in norms:
        post_norm_residual_pre_norm_bf16(
            stream,
            branch,
            post_norm.weight,
            post_norm.eps,
            post_norm.weight_offset,
            coefficient,
            coefficient,
            next_norm.weight,
            next_norm.eps,
            next_norm.weight_offset,
            pdl_enabled(),
            None,
            1,
            pre_bf16_out=next_input,
        )


class PreparedFP32RouterGEMV(nn.Module):
    """Own the Muse router weight and its selected GEMV's persistent layout."""

    def __init__(
        self,
        hidden_size: int,
        output_size: int,
        multiplier: float,
        solution: str | None,
    ) -> None:
        super().__init__()
        self.multiplier = multiplier
        self.weight = nn.Parameter(
            torch.empty(hidden_size, output_size, dtype=torch.float32),
            requires_grad=False,
        )
        self.register_buffer(
            "counters",
            fp32_router_gemv_counters(output_size, self.weight.device),
            persistent=False,
        )
        self._plan = fp32_router_gemv_plan(
            hidden_size=hidden_size,
            output_size=output_size,
            dtype=torch.float32,
            solution=solution,
            batch_invariant=global_server_args_dict["numerics"] in BITWISE_ENVELOPES,
        )
        self.register_buffer("prepared_weight", None, persistent=False)

    def process_weights_after_loading(self, _module: nn.Module) -> None:
        """Prepare the loaded canonical weight for the selected backend."""
        self.prepared_weight = fp32_router_gemv_process_weight(
            self._plan,
            self.weight,
        )

    def forward(self, x: torch.Tensor, enable_pdl: bool) -> torch.Tensor:
        """Project contiguous FP32 rows to scaled expert logits."""
        if self.prepared_weight is None:
            raise RuntimeError("router weight was not prepared after loading")
        return fp32_router_gemv_execute(
            self._plan,
            x,
            self.prepared_weight,
            self.multiplier,
            self.counters,
            enable_pdl,
        )

    def supports_with_mm(
        self, x: torch.Tensor, mm_a: torch.Tensor, mm_b: torch.Tensor
    ) -> bool:
        """Whether :meth:`forward_with_mm` serves these rows and GEMM."""
        return self.prepared_weight is not None and fp32_router_gemv_with_mm_supported(
            self._plan, x, mm_a, mm_b
        )

    def supports_split_k_parts(self) -> bool:
        """Whether another launch may add up this router's split-K parts
        (``MuseIrisState.route_and_quantize``) on its prepared weight."""
        return self.prepared_weight is not None and (
            fp32_router_gemv_split_k_parts_supported(self._plan)
        )

    def forward_with_mm(
        self,
        x: torch.Tensor,
        mm_a: torch.Tensor,
        mm_b: torch.Tensor,
        mm_out: torch.Tensor,
    ) -> torch.Tensor:
        """Project router rows and write ``mm(mm_a, mm_b)`` to ``mm_out`` in one launch."""
        return fp32_router_gemv_execute_with_mm(
            self._plan, x, self.prepared_weight, self.multiplier, mm_a, mm_b, mm_out
        )

    def warm_with_mm(self, mm_b: torch.Tensor, max_rows: int) -> None:
        """Compile every binary :meth:`forward_with_mm` can select with ``mm_b``.

        The shared launch serves only a few rows, which the startup warm
        forwards may never run (their extend is past that row limit). One
        launch inside the warm-up scope, at the first of up to ``max_rows``
        row counts it serves, makes the selected kernel compile its binary for
        every row count it serves; does nothing when none of them shares the
        launch. Raises if the weight was not prepared, which would otherwise
        make every row count skip the launch and leave its compiles to serving.
        """
        if self.prepared_weight is None:
            raise RuntimeError("router weight was not prepared after loading")
        hidden = self.weight.shape[0]
        for rows in range(1, max_rows + 1):
            x = self.weight.new_zeros((rows, hidden))
            mm_a = mm_b.new_zeros((rows, mm_b.shape[1]))
            if self.supports_with_mm(x, mm_a, mm_b):
                with kernel_warmup(enabled=True):
                    self.forward_with_mm(
                        x, mm_a, mm_b, mm_b.new_empty((rows, mm_b.shape[0]))
                    )
                return


class MuseSparkRouter(PreparedFP32RouterGEMV):
    """FP32 routing scores plus the bias that only steers the top-k selection."""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        multiplier: float,
        solution: str | None,
    ) -> None:
        super().__init__(
            hidden_size=hidden_size,
            output_size=num_experts,
            multiplier=multiplier,
            solution=solution,
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32), requires_grad=False
        )


class _PreparedExpertRouting(Protocol):
    """A selected expert kernel's buffers for Muse's fused top-k router."""

    @property
    def routing(self) -> object: ...


class MuseSparkMoE(nn.Module):
    """Sharded SwiGLU experts with per-route post normalization.

    The experts, BF16 or FP4 as the checkpoint stores this layer, run through
    ``MoELayer``'s planned kernel with the finalize deferred. The post-expert
    norm and weighted reduction then read its routes in token order, or
    through the kernel's permute map when it returns one.

    Under attention TP, the MoE group holds the same rows on every rank. Under
    attention DP, each rank holds its own rows (``exchanges_rank_local_rows``):
    Gluon Petit returns every route of this rank's rows from the EP group,
    and other expert layers gather the group's compressed rows, padded to the
    largest rank's count, and reduce-scatter their partial sums back.
    """

    def __init__(
        self,
        config: MuseSparkConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None,
        layer_id: int,
        prefix: str,
        alt_stream: torch.cuda.Stream | None,
    ) -> None:
        super().__init__()
        self.stream_fork = StreamFork(alt_stream)
        if torch.get_default_dtype() != torch.bfloat16:
            raise ValueError("Muse Spark requires --dtype bfloat16")
        if mapping.moe.tp_size > 1 and mapping.moe.ep_size > 1:
            raise ValueError(
                "Muse Spark MoE requires pure tensor or expert parallelism"
            )
        # Attention DP across the whole EP group keeps rows rank-local.
        self.exchanges_rank_local_rows = (
            mapping.attn.tp_size == 1
            and mapping.moe.tp_size == 1
            and mapping.attn.dp_size == mapping.moe.ep_size > 1
        )
        if (
            mapping.attn.tp_group != mapping.moe.tp_ep_group
            and not self.exchanges_rank_local_rows
        ):
            raise ValueError(
                "Muse Spark requires the attention TP and MoE groups to "
                "match, or attention DP across the expert group"
            )
        if config.num_local_experts % mapping.moe.ep_size:
            raise ValueError("the expert count must divide evenly across EP ranks")
        if config.moe_intermediate_size % mapping.moe.tp_size:
            raise ValueError("the expert intermediate size must divide across TP ranks")
        self.num_experts = config.num_local_experts
        self.topk = config.num_experts_per_tok
        self.route_scale = config.routed_scaling_factor
        self.ep_rank = mapping.moe.ep_rank
        self.ep_size = mapping.moe.ep_size
        self.experts_per_rank = config.num_local_experts // self.ep_size
        self.expert_start = self.ep_rank * self.experts_per_rank
        self.ep_group = mapping.moe.ep_group
        self.tp_rank = mapping.moe.tp_rank
        self.tp_size = mapping.moe.tp_size
        self.tp_group = mapping.moe.tp_group
        compressed_size = config.moe_hidden_size

        self.gate = MuseSparkRouter(
            hidden_size=config.hidden_size,
            num_experts=config.num_local_experts,
            multiplier=config.output_multiplier,
            solution=None,
        )
        self.pre_expert_proj = _MuseGatheredLinear(
            input_size=config.hidden_size,
            output_size=compressed_size,
            prefix=add_prefix("pre_expert_proj", prefix),
            tp_rank=mapping.attn.tp_rank,
            tp_size=mapping.attn.tp_size,
            tp_group=mapping.attn.tp_group,
            layer_id=layer_id,
            layer_count=config.num_hidden_layers,
            replicate_for_owned_rows=True,
            workspace_rows=_GATHER_MXFP4_MAX_ROWS,
        )
        self.pre_expert_norm = MuseSparkRMSNorm(
            hidden_size=compressed_size,
            eps=config.rms_norm_eps,
            has_weight=True,
            weight_offset=ZERO_CENTERED_GAIN_OFFSET,
        )
        experts_prefix = add_prefix("experts", prefix)
        self.quantized_experts = quant_config is not None and not (
            should_ignore_quant_layer(experts_prefix, quant_config.ignored_layers)
            or should_exclude_quant_module(
                experts_prefix,
                quant_config.exclude_modules,
            )
        )
        self.experts = MoELayer(
            top_k=self.topk,
            num_experts=self.num_experts,
            hidden_size=compressed_size,
            intermediate_size=config.moe_intermediate_size,
            # The exclusions above leave some expert layers in BF16.
            quant_config=quant_config if self.quantized_experts else None,
            layer_index=layer_id,
            prefix=experts_prefix,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            ep_rank=self.ep_rank,
            ep_size=self.ep_size,
            # "swiglu" would force one shared gate/up scale; this model is plain silu(gate) * up.
            activation="silu",
            routing_mode="precomputed_topk",
            # Each route is normalized before the top-k reduction.
            requires_deferred_finalize=True,
            # Gluon Petit runs only MXFP4 experts; under attention DP the BF16
            # layers exchange gathered rows instead.
            a2a_backend=(
                "none"
                if self.exchanges_rank_local_rows and not self.quantized_experts
                else None
            ),
        )
        self.expert_quant_kind = self.experts._quant_kind
        if (
            self.expert_quant_kind == "mxfp4"
            and current_platform().is_cdna4
            and self.ep_size == 4
            and mapping.attn.tp_size == 4
        ):
            # Select the measured route distribution before warmup and capture.
            self.experts.plan["routing_profile"] = "muse_spark"
        if self.quantized_experts and self.expert_quant_kind not in {"mxfp4", "nvfp4"}:
            raise ValueError(
                "Muse Spark quantized experts require NVFP4 or MXFP4 weights"
            )
        self.post_expert_norm = MuseSparkRMSNorm(
            hidden_size=compressed_size,
            eps=config.post_norm_eps,
            has_weight=True,
            weight_offset=ZERO_CENTERED_GAIN_OFFSET,
        )
        # At expert TP8 (EP1) on gfx950, owned-row prefill gathers MXFP4
        # intermediates and projects this rank's output columns of a second,
        # column-split down copy instead of reduce-scattering route partials.
        # The copy costs one more down projection of weight memory per GPU.
        # Other layouts and the BF16 expert layers keep the reduce-scatter.
        self.down_columns: MoEDownColumns | None = None
        if (
            self.quantized_experts
            and config.supports_down_columns(
                mapping,
                expert_kind=self.expert_quant_kind,
                fp8_activation=global_server_args_dict["moe_mxfp4_fp8_activation"],
            )
            and self.experts.supports_prequantized_input
        ):
            self.down_columns = MoEDownColumns(
                self.experts_per_rank,
                compressed_size,
                config.moe_intermediate_size,
                self.tp_rank,
                self.tp_size,
            )

        self.post_expert_proj = _MuseGatheredLinear(
            input_size=compressed_size,
            output_size=config.hidden_size,
            prefix=add_prefix("post_expert_proj", prefix),
            tp_rank=mapping.attn.tp_rank,
            tp_size=mapping.attn.tp_size,
            tp_group=mapping.attn.tp_group,
            layer_id=layer_id,
            layer_count=config.num_hidden_layers,
            replicate_for_owned_rows=False,
            workspace_rows=_GATHER_WORKSPACE_ROWS,
        )
        # Gluon Petit owns dispatch and returns each local row's routes.
        self.uses_petit = self.experts.plan["a2a_backend"] == "gluon_petit"
        if self.uses_petit and not self.exchanges_rank_local_rows:
            raise ValueError("Muse Spark runs Gluon Petit only under attention DP")
        # The fused decode router reuses the selected backend's per-layer metadata.
        self.prepared_routing: dict[int, _PreparedExpertRouting | None] = {}
        self.expert_return: tuple[int, torch.cuda.Stream] | None = None
        self.iris_state: MuseIrisState | None = None
        self.owned_projections: _OwnedRowProjections | None = (
            _OwnedRowProjections(mapping.attn.tp_group)
            if mapping.attn.tp_size > 1 and current_platform().is_nvidia
            else None
        )
        # On NVIDIA the routed-sum kernel all-reduces decode batches over EP through this mailbox.
        self.ep_all_reduce = (
            _bind_ep_all_reduce(
                self.ep_group, compressed_size, layer_id, config, prefix
            )
            if self.ep_size > 1 and not current_platform().is_cdna4
            else None
        )

    def _reduce_expert_routes(
        self,
        routes: torch.Tensor,
        route_map: torch.Tensor | None,
        num_tokens: int,
        route_weights: torch.Tensor,
        *,
        owned_rows: bool,
        payload: str,
        exit_wait: bool,
    ) -> torch.Tensor:
        """Complete TP routes before normalization, or sum normalized EP routes.

        ``payload`` is the owned-row reduce-scatters' encoding
        (``_collective_payload``) and ``exit_wait`` whether they wait at exit
        (``_owned_exit_wait``)."""
        norm = self.post_expert_norm
        iris = self.iris_state
        if self.tp_size > 1:
            assert norm.weight is not None
            width = norm.weight.shape[0]
            if (
                not owned_rows
                and route_map is None
                and iris is not None
                and iris.can_reduce_column_routed_rmsnorm_sum(num_tokens)
            ):
                # Rank q completes columns [512q, 512q + 512) of every route
                # and publishes them; every rank then normalizes and sums all
                # columns. Prefer this single launch even where token owners
                # could also reduce and gather the staged routes.
                return iris.reduce_column_routed_rmsnorm_sum(
                    routes.reshape(num_tokens * self.topk, width),
                    route_weights,
                    norm.weight,
                    norm.eps,
                    norm.weight_offset,
                )
            if (
                not owned_rows
                and route_map is None
                and iris is not None
                and iris.can_reduce_scatter_routed_rmsnorm_sum_all_gather(num_tokens)
            ):
                # Normalize on token owners and gather the 8x smaller sums
                # instead of all-reducing every route.
                return iris.reduce_scatter_routed_rmsnorm_sum_all_gather(
                    routes.reshape(num_tokens * self.topk, width),
                    num_tokens,
                    route_weights,
                    norm.weight,
                    norm.eps,
                    norm.weight_offset,
                )
            if owned_rows:
                assert iris is not None
                routes = iris.reduce_scatter_owned_routes(
                    routes, route_map, num_tokens, exit_wait=exit_wait
                )
                num_tokens = routes.shape[0]
                first = iris.all_reduce.rank_in_group * num_tokens
                route_weights = route_weights[first : first + num_tokens]
                if route_weights.shape[0] < num_tokens:
                    route_weights = torch.nn.functional.pad(
                        route_weights, (0, 0, 0, num_tokens - route_weights.shape[0])
                    )
            elif route_map is not None:
                output = _acquire_all_reduce_output(
                    (num_tokens * self.topk, width), routes, self.tp_group
                )
                routes = gather_moe_routes(
                    routes,
                    route_map,
                    num_tokens,
                    self.topk,
                    width,
                    output=(
                        output.reshape(num_tokens, self.topk, width)
                        if output is not None
                        else None
                    ),
                )
            # Each TP rank contributes only its intermediate-column slice.
            # RMSNorm must see the complete route before top-k weighting.
            if not owned_rows:
                # Routes already in the acquired producer views reduce without staging.
                (routes,) = _muse_all_reduce(
                    iris,
                    (routes.reshape(num_tokens * self.topk, width),),
                    self.tp_group,
                )
            # Consume borrowed collective storage before the next projection.
            return routed_input_scale_rmsnorm_sum(
                routes.reshape(num_tokens, self.topk, width),
                route_weights,
                norm.weight,
                norm.eps,
                norm.weight_offset,
                pdl_enabled(),
                None,
            )
        if owned_rows:
            assert iris is not None and iris.can_use_owned_rows(num_tokens)
            if route_map is not None and norm.weight is not None:
                reduced = iris.reduce_scatter_owned_routed_rmsnorm_sum(
                    routes,
                    route_map,
                    num_tokens,
                    self.topk,
                    route_weights,
                    norm.weight,
                    norm.eps,
                    norm.weight_offset,
                    payload=payload,
                    exit_wait=exit_wait,
                )
                if reduced is not None:
                    return reduced
        if route_map is not None and norm.weight is None:
            raise ValueError("routed gathered reduction requires an affine norm")
        # Write the sum straight into the prepared all-reduce input that the
        # collective below acquires again, instead of copying it there.
        output = (
            _acquire_all_reduce_output(
                (
                    num_tokens,
                    routes.shape[-1] if route_map is None else norm.weight.shape[0],
                ),
                routes,
                self.ep_group,
            )
            if current_platform().is_cdna4 and (owned_rows or self.ep_size > 1)
            else None
        )
        if route_map is None:
            combined = routed_input_scale_rmsnorm_sum(
                routes,
                route_weights,
                norm.weight,
                norm.eps,
                norm.weight_offset,
                pdl_enabled(),
                output,
            )
        else:
            if (
                not owned_rows
                and iris is not None
                and iris.can_all_reduce_routed_rmsnorm_sum(
                    routes,
                    route_map,
                    num_tokens,
                    self.topk,
                    route_weights,
                    norm.weight,
                    norm.weight_offset,
                )
            ):
                return iris.all_reduce_routed_rmsnorm_sum(
                    routes,
                    route_map,
                    num_tokens,
                    self.topk,
                    route_weights,
                    norm.weight,
                    norm.eps,
                    norm.weight_offset,
                )
            ep_mailbox: AllReduceMailbox | None = None
            if (
                self.ep_all_reduce is not None
                and not owned_rows
                and output is None
                and self.ep_all_reduce.handles(num_tokens)
                and routed_sum_reduces_mailbox(
                    routes, route_map, num_tokens, self.topk, route_weights, norm.weight
                )
            ):
                ep_mailbox = self.ep_all_reduce.all_reduce_mailbox(num_tokens)
            combined = routed_input_scale_rmsnorm_sum_gathered(
                routes,
                route_map,
                num_tokens,
                self.topk,
                route_weights,
                norm.weight,
                norm.eps,
                norm.weight_offset,
                pdl_enabled(),
                output,
                ep_mailbox,
            )
            if ep_mailbox is not None:
                # The kernel already summed over the EP ranks.
                return combined
            if owned_rows:
                return iris.reduce_scatter_owned_rows(
                    combined, payload=payload, exit_wait=exit_wait
                )
        if not owned_rows and self.ep_size <= 1:
            return combined
        if not current_platform().is_cdna4:
            return all_reduce(combined, self.ep_group)
        output = _acquire_all_reduce_output(
            tuple(combined.shape), combined, self.ep_group
        )
        if output is not None:
            if output.data_ptr() != combined.data_ptr():
                output.copy_(combined)
            combined = output
        if owned_rows:
            return iris.reduce_scatter_owned_rows(
                combined, payload=payload, exit_wait=exit_wait
            )
        return _muse_all_reduce(self.iris_state, (combined,), self.ep_group)[0]

    def _experts_combined(
        self,
        compressed: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        compressed_quantized: tuple[torch.Tensor, torch.Tensor] | None,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        router_logits: torch.Tensor | None,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        prepared: _PreparedExpertRouting | None,
        owned_rows: bool,
        *,
        payload: str,
        exit_wait: bool,
        return_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        """Run the experts and complete sharded routes before normalization.

        ``payload`` is the owned-row reduce-scatters' encoding
        (``_collective_payload``) and ``exit_wait`` whether they wait at exit
        (``_owned_exit_wait``)."""
        norm_weight = self.post_expert_norm.weight
        iris = self.iris_state
        if (
            owned_rows
            and self.down_columns is not None
            and iris is not None
            and iris.can_gather_expert_intermediate(topk_ids.shape[0])
        ):
            return self._column_split_combined(compressed, topk_weights, topk_ids)
        deferred_out = None
        if (
            self.tp_size > 1
            and self.ep_size == 1
            and iris is not None
            and norm_weight is not None
            and norm_weight.shape == (4096,)
            and self.experts.deferred_output_is_token_order
            and self.experts.supports_deferred_out
        ):
            deferred_out = self._acquire_route_destination(
                topk_ids.shape[0], owned_rows
            )
        split = None
        if (
            return_stream is not None
            and owned_rows
            and iris is not None
            and payload == "bf16"
            and exit_wait
            and isinstance(compressed, tuple)
            and prepared is None
            and norm_weight is not None
            and num_global_tokens == topk_ids.shape[0]
        ):
            norm = self.post_expert_norm
            split = iris.split_routed_sum(
                topk_weights,
                norm_weight,
                norm.eps,
                norm.weight_offset,
                return_stream,
                compile_only=False,
            )
        if (
            return_stream is not None
            and split is None
            and not torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError("cannot prepare the agreed split expert return")
        gemm2_out, _, expanded_idx = self.experts(
            hidden_states=compressed,
            topk_output=StandardTopKOutput(topk_weights, topk_ids, router_logits),
            num_global_tokens=num_global_tokens,
            max_num_tokens_per_gpu=max_num_tokens_per_gpu,
            do_finalize=False,
            x_quantized=compressed_quantized,
            routing_prepared=split if split is not None else prepared,
            deferred_out=deferred_out,
            routing_staged=False,
        )
        if deferred_out is not None:
            assert gemm2_out.data_ptr() == deferred_out.data_ptr()
        if prepared is None:
            self._prepare_routing(compressed_quantized, topk_ids, topk_weights)
        if split is not None:
            if split.output is None:
                raise RuntimeError(
                    "the expert layout changed after ranks agreed on a split"
                )
            return split.output
        # Map-less routes are in token order with every row defined.
        if expanded_idx is None:
            gemm2_out = gemm2_out.view(*topk_ids.shape, norm_weight.shape[0])
        elif (
            self.tp_size > 1
            and self.ep_size == 1
            and self.experts.deferred_output_is_token_order
            and norm_weight is not None
            and gemm2_out.shape == (topk_ids.numel(), norm_weight.shape[0])
            and gemm2_out.is_contiguous()
        ):
            # EP1 owns every valid Muse route. Canonical, unpadded rows need
            # no map gather before the TP reduction.
            gemm2_out = gemm2_out.view(*topk_ids.shape, norm_weight.shape[0])
            expanded_idx = None
        # A supplied destination is canonical; gathering it would read itself.
        assert deferred_out is None or expanded_idx is None
        # Other deferred outputs retain their map and any hidden-width padding.
        return self._reduce_expert_routes(
            routes=gemm2_out,
            route_map=expanded_idx,
            num_tokens=topk_ids.shape[0],
            route_weights=topk_weights,
            owned_rows=owned_rows,
            payload=payload,
            exit_wait=exit_wait,
        )

    def _forward_owned_projections(
        self,
        hidden_states: torch.Tensor,
        router_input: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        rows: int,
    ) -> tuple[torch.Tensor, None]:
        """Route owned rows, run the sharded projections and experts on all rows, return owned rows."""
        owned = self.owned_projections
        assert owned is not None
        topk_weights, topk_ids = self._select_experts(
            self.gate(router_input, pdl_enabled()), None
        )
        routes = owned.gather_rows(
            torch.cat((topk_ids, topk_weights.view(torch.int32)), dim=1), rows
        )
        topk_ids = routes[:, : self.topk].contiguous()
        topk_weights = routes[:, self.topk :].contiguous().view(torch.float32)
        projection = self.pre_expert_proj
        compressed = all_gather(
            owned.gather_mm(hidden_states, rows, projection.weight, owned.pre_expert),
            projection.group,
            dim=-1,
            backend=get_global_backend().nccl,
        )
        norm = self.pre_expert_norm
        if self.expert_quant_kind == "nvfp4":
            compressed_quantized = rmsnorm_nvfp4_quant(
                compressed,
                norm.weight,
                norm.eps,
                norm.weight_offset,
                self.experts.w13_input_scale_quant,
                None,
                pdl_enabled(),
            )
        else:
            compressed = norm(compressed, compressed.dtype)
            compressed_quantized = None
        combined = self._experts_combined(
            compressed,
            compressed_quantized,
            topk_weights,
            topk_ids,
            None,
            num_global_tokens,
            max_num_tokens_per_gpu,
            None,
            False,
            # Rank-local rows: no owned-row collective reads the payload or
            # waits at exit.
            payload="bf16",
            exit_wait=True,
        )
        return (
            owned.matmul_to_owners(combined, rows, self.post_expert_proj.weight),
            None,
        )

    def _column_split_combined(
        self,
        compressed: tuple[torch.Tensor, torch.Tensor],
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Owned rows' routed sums via gathered intermediates and column-split w2.

        Each rank writes its sorted MXFP4 intermediate slice, gathers all
        slices into complete rows, projects them through its output columns
        of the down projection and normalizes with the routes' full-width
        sums of squares; token owners receive complete rows.
        """
        iris = self.iris_state
        rows = topk_ids.shape[0]
        intermediate, intermediate_scale = iris.acquire_expert_intermediate(rows)
        routes = moe_sorted_gate_up(
            compressed,
            topk_weights,
            topk_ids,
            self.experts,
            intermediate,
            intermediate_scale,
        )
        intermediate, intermediate_scale = iris.gather_expert_intermediate(routes, rows)
        columns = self.down_columns(
            intermediate,
            intermediate_scale,
            routes,
            torch.empty(
                (rows * self.topk, self.down_columns.width),
                dtype=torch.bfloat16,
                device=topk_ids.device,
            ),
        )
        norm = self.post_expert_norm
        return iris.column_routed_rmsnorm_sum(
            columns, topk_weights, norm.weight, norm.eps, norm.weight_offset, rows
        )

    def routes_in_parts(self) -> bool:
        """Whether decode rows may take ``MuseIrisState.route_and_quantize``.

        It replaces the router and the pre-expert GEMM, so a numerics policy,
        a GEMM override or another router keeps the separate launches.
        """
        return (
            self.expert_quant_kind == "mxfp4"
            and self.pre_expert_norm.weight is not None
            and not _gemm_dispatch_required()
            and self.gate.supports_split_k_parts()
        )

    def _route_and_quantize_inputs(
        self, hidden_states: torch.Tensor, router_input: torch.Tensor, decode: bool
    ) -> (
        tuple[
            torch.Tensor,
            tuple[torch.Tensor, torch.Tensor],
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
        | None
    ):
        """Route and quantize decode rows in two or three launches, or None.

        The top-k shares a launch with the column gather, RMSNorm and MXFP4
        quantization, and up to the router's shared-launch row limit the router
        shares one with this rank's pre-expert columns. Neither launch has a
        dependency between its halves, so this replaces four launches with two
        (three past that limit). Returns the BF16 placeholder rows, the MXFP4
        rows, the router logits and the top-k weights and ids.
        """
        iris = self.iris_state
        projection = self.pre_expert_proj
        norm = self.pre_expert_norm
        if (
            iris is None
            or self.expert_quant_kind != "mxfp4"
            or not self.experts.supports_prequantized_input
            or norm.weight is None
            or projection.workspace is None
            or hidden_states.shape[0]
            > min(_GATHER_MXFP4_MAX_ROWS, projection.workspace.shape[0])
        ):
            return None
        weight = projection._local_weight()
        local = hidden_states.new_empty((hidden_states.shape[0], weight.shape[0]))
        bias = self.gate.e_score_correction_bias
        if not iris.can_all_gather_rmsnorm_mxfp4_quant_topk(
            local, norm.weight, bias, self.topk
        ):
            return None
        # Prompt chunks are rarely this small and keep the regular launches.
        if (
            decode
            and self.routes_in_parts()
            and iris.can_route_and_quantize(
                hidden_states,
                weight,
                router_input,
                self.gate.prepared_weight,
                norm.weight,
                bias,
                self.topk,
            )
        ):
            quantized, router_logits, topk_weights, topk_ids = iris.route_and_quantize(
                hidden_states,
                weight,
                router_input,
                self.gate.prepared_weight,
                self.gate.multiplier,
                norm.weight,
                norm.eps,
                norm.weight_offset,
                bias,
                self.topk,
                self.route_scale,
            )
            return (
                projection.workspace[: hidden_states.shape[0]],
                quantized,
                router_logits,
                topk_weights,
                topk_ids,
            )
        if self.gate.supports_with_mm(router_input, hidden_states, weight):
            router_logits = self.gate.forward_with_mm(
                router_input, hidden_states, weight, local
            )
        else:
            # Rows past the router's shared-launch limit leave the router and
            # this rank's pre-expert columns a launch each.
            router_logits = self.gate(router_input, pdl_enabled())
            projection._project(hidden_states, weight, local)
        quantized, topk_weights, topk_ids = iris.all_gather_rmsnorm_mxfp4_quant_topk(
            local,
            norm.weight,
            norm.eps,
            norm.weight_offset,
            router_logits,
            bias,
            self.topk,
            self.route_scale,
        )
        return (
            projection.workspace[: hidden_states.shape[0]],
            quantized,
            router_logits,
            topk_weights,
            topk_ids,
        )

    def _acquire_route_destination(
        self, num_tokens: int, owned_rows: bool
    ) -> torch.Tensor | None:
        """Borrow the TP route reduction's input as ``[tokens * topk, width]``."""
        iris = self.iris_state
        norm_weight = self.post_expert_norm.weight
        assert iris is not None and norm_weight is not None
        if owned_rows or iris.can_reduce_scatter_routed_rmsnorm_sum_all_gather(
            num_tokens
        ):
            return (
                iris.acquire_owned_route_input(num_tokens)
                if iris.owned_route_max_rows
                else None
            )
        # The column-owned route completion reads this view as plain local
        # input; the route all-reduce reduces it from symmetric storage.
        return _acquire_all_reduce_output(
            (num_tokens * self.topk, norm_weight.shape[0]), norm_weight, self.tp_group
        )

    def _prepare_routing(
        self,
        compressed_quantized: tuple[torch.Tensor, torch.Tensor],
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> None:
        """Prepare the routed GEMMs for this token count once, outside graph capture."""
        tokens = topk_ids.shape[0]
        if (
            self.expert_quant_kind != "nvfp4"
            or tokens > FUSED_ROUTING_MAX_TOKENS
            or tokens in self.prepared_routing
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        if self.experts.plan.get("prepare_routing") is None:
            self.prepared_routing[tokens] = prepare_nvfp4_routing(
                self.experts,
                compressed_quantized,
                topk_ids,
                topk_weights,
                None,
                pdl_enabled(),
            )
        else:
            self.prepared_routing[tokens] = cast(
                _PreparedExpertRouting | None, self.experts.prepare_routing(tokens)
            )

    def _select_experts(
        self, router_logits: torch.Tensor, prepared: _PreparedExpertRouting | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Top-k route weights and ids; with prepared GEMMs the same launch fills their routing."""
        if prepared is not None:
            return moe_sigmoid_bias_topk_routing(
                router_logits,
                self.gate.e_score_correction_bias,
                self.topk,
                self.route_scale,
                True,
                self.expert_start,
                self.experts_per_rank,
                prepared.routing,
                pdl_enabled(),
                bias_space="score",
            )
        return moe_topk(
            router_logits=router_logits,
            top_k=self.topk,
            score_function="sigmoid",
            selection_method="topk",
            renormalize=True,
            routed_scaling_factor=self.route_scale,
            correction_bias=self.gate.e_score_correction_bias,
            hash_indices_table=None,
            input_ids=None,
            logical_to_physical_map=None,
            topk_indices_dtype=torch.int32,
            topk_weights_dtype=torch.float32,
            override=None,
            solution=None,
            bias_space="score",
        )

    def _owned_packet_norm(self) -> tuple[torch.Tensor, float, float] | None:
        """Select the packet producer when top-k runs separately."""
        if (
            self.expert_quant_kind == "mxfp4"
            and self.experts.supports_prequantized_input
        ):
            norm = self.pre_expert_norm
            return norm.weight, norm.eps, norm.weight_offset
        return None

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_input: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        owned_global_rows: int | None,
        project: bool,
        *,
        payload: str,
        exit_wait: bool,
        decode: bool,
        return_stream: torch.cuda.Stream | None = None,
        front: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, int | None]:
        """Route BF16 ``hidden_states`` (router reads the FP32 ``router_input``) through the experts.

        The returned projection may defer its gather to the residual boundary.
        Without ``project`` the combined expert rows are returned unprojected
        for a boundary that applies ``post_expert_proj`` itself. ``payload``
        is the owned-row reduce-scatters' encoding (``_collective_payload``)
        and ``exit_wait`` whether the owned-row collectives wait at exit
        (``_owned_exit_wait``). ``decode`` rows may take the launch that shares
        the router's sum (``_route_and_quantize_inputs``); prompt rows never do.
        ``front`` holds the normalized expert rows and the route weights and
        ids when the layer's front launch made them.
        """
        if owned_global_rows is not None and self.iris_state is None:
            assert project
            return self._forward_owned_projections(
                hidden_states,
                router_input,
                num_global_tokens,
                max_num_tokens_per_gpu,
                owned_global_rows,
            )
        packet_norm = None
        if front is not None:
            compressed, topk_weights, topk_ids = front
            routed = (compressed, None, None, topk_weights, topk_ids)
        elif owned_global_rows is None:
            routed = self._route_and_quantize_inputs(
                hidden_states, router_input, decode
            )
        else:
            routed = None
        if routed is not None:
            compressed, compressed_quantized, router_logits, topk_weights, topk_ids = (
                routed
            )
            prepared = None
        else:
            # Without an auxiliary stream (gfx950) the branch runs inline. Otherwise
            # the graph phase warms the fork serially, so capture never first-touches it.
            with self.stream_fork.scope(
                enable=get_is_cuda_graph_phase(), overlap=get_is_capture_mode()
            ) as fork:
                norm_weight = self.pre_expert_norm.weight
                fused_owned_gather = False
                if owned_global_rows is not None:
                    local_rows = hidden_states.shape[0]
                    output = hidden_states.new_empty(
                        (local_rows, self.pre_expert_proj.output_size)
                    )
                    compressed = self.pre_expert_proj.forward_owned_rows(
                        hidden_states, output
                    )
                    iris = self.iris_state
                    bias = self.gate.e_score_correction_bias
                    if (
                        iris is not None
                        and self.expert_quant_kind == "mxfp4"
                        and self.experts.supports_prequantized_input
                        and norm_weight is not None
                        and bias is not None
                        and resolve_kernel_override("moe", "sigmoid_bias_topk", None)
                        is None
                        and iris.can_gather_owned_rmsnorm_mxfp4_topk_moe_inputs(
                            compressed,
                            norm_weight,
                            bias,
                            self.num_experts,
                            self.topk,
                            owned_global_rows,
                        )
                    ):
                        # One launch normalizes, quantizes, selects the experts
                        # and gathers the rows after the router.
                        fused_owned_gather = True
                    else:
                        packet_norm = self._owned_packet_norm()
                        if packet_norm is None:
                            compressed = self.pre_expert_norm(
                                compressed, compressed.dtype
                            )
                    compressed_quantized = None
                elif (
                    self.expert_quant_kind == "mxfp4"
                    and self.experts.supports_prequantized_input
                    and norm_weight is not None
                ):
                    compressed, compressed_quantized = (
                        self.pre_expert_proj.forward_mxfp4(
                            hidden_states,
                            norm_weight,
                            self.pre_expert_norm.eps,
                            self.pre_expert_norm.weight_offset,
                        )
                    )
                elif self.expert_quant_kind == "nvfp4":
                    width = self.pre_expert_proj.output_size
                    compressed, sentinel = self.pre_expert_proj.forward_with_mailbox(
                        hidden_states, width & (width - 1) == 0
                    )
                    compressed_quantized = rmsnorm_nvfp4_quant(
                        compressed,
                        norm_weight,
                        self.pre_expert_norm.eps,
                        self.pre_expert_norm.weight_offset,
                        self.experts.w13_input_scale_quant,
                        sentinel,
                        pdl_enabled(),
                    )
                    if sentinel is not None:
                        # The experts read the quantized rows; their BF16 operand only lends its shape.
                        compressed = hidden_states.new_empty(
                            (hidden_states.shape[0], width)
                        )
                else:
                    # MXFP4 kernels dynamically quantize this normalized BF16 row
                    # into OCP E2M1 values with group-32 E8M0 scales.
                    compressed = self.pre_expert_proj.forward_rmsnorm(
                        hidden_states, self.pre_expert_norm
                    )
                    compressed_quantized = None
                with fork.branch():
                    router_logits = self.gate(router_input, pdl_enabled())
                    prepared = (
                        self.prepared_routing.get(hidden_states.shape[0])
                        if owned_global_rows is None
                        else None
                    )
                    if not fused_owned_gather:
                        topk_weights, topk_ids = self._select_experts(
                            router_logits, prepared
                        )
        if owned_global_rows is not None:
            iris = self.iris_state
            assert iris is not None
            valid_rows = min(
                local_rows,
                max(
                    0,
                    owned_global_rows - iris.all_reduce.rank_in_group * local_rows,
                ),
            )
            if fused_owned_gather:
                compressed, topk_ids, topk_weights = (
                    iris.gather_owned_rmsnorm_mxfp4_topk_moe_inputs(
                        compressed,
                        norm_weight,
                        self.pre_expert_norm.eps,
                        self.pre_expert_norm.weight_offset,
                        router_logits,
                        self.gate.e_score_correction_bias,
                        self.topk,
                        self.route_scale,
                        owned_global_rows,
                        valid_rows,
                        exit_wait=exit_wait,
                    )
                )
            else:
                compressed, topk_ids, topk_weights = iris.gather_owned_moe_inputs(
                    compressed,
                    topk_ids,
                    topk_weights,
                    owned_global_rows,
                    valid_rows,
                    exit_wait=exit_wait,
                    packet_norm=packet_norm,
                )
            router_logits = None
        combined = self._experts_combined(
            (
                compressed.contiguous()
                if isinstance(compressed, torch.Tensor)
                else compressed
            ),
            compressed_quantized,
            topk_weights,
            topk_ids,
            router_logits,
            num_global_tokens,
            max_num_tokens_per_gpu,
            prepared,
            owned_global_rows is not None,
            return_stream=return_stream,
            payload=payload,
            exit_wait=exit_wait,
        )
        if not project:
            assert owned_global_rows is None
            return combined, None
        if owned_global_rows is not None:
            output = iris.acquire_owned_post_expert_output(
                owned_global_rows, self.post_expert_proj.output_size
            )
            return self.post_expert_proj.forward_owned_rows(combined, output), None
        return self.post_expert_proj.forward_with_mailbox(
            combined,
            boundary_gathers_mailbox(
                combined.shape[0], self.post_expert_proj.output_size, 1
            ),
        )

    def _normalized_route_sum(
        self,
        routes: torch.Tensor,
        route_map: torch.Tensor | None,
        num_tokens: int,
        route_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize each route, then sum the weighted routes of each token."""
        norm = self.post_expert_norm
        if route_map is None:
            return routed_input_scale_rmsnorm_sum(
                routes,
                route_weights,
                norm.weight,
                norm.eps,
                norm.weight_offset,
                pdl_enabled(),
                None,
            )
        return routed_input_scale_rmsnorm_sum_gathered(
            routes,
            route_map,
            num_tokens,
            self.topk,
            route_weights,
            norm.weight,
            norm.eps,
            norm.weight_offset,
            pdl_enabled(),
            None,
        )

    def _gathered_expert_partial(
        self,
        compressed: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        max_rows: int,
    ) -> torch.Tensor:
        """Sum this rank's experts' normalized routes over every EP rank's padded rows.

        Each rank pads its rows to ``max_rows``; padded rows hold zero inputs
        and zero route weights, so they reduce to zero. Each padded row still
        selects ``topk`` distinct experts, as a real row does.
        """
        rows = compressed.shape[0]
        padded_compressed = compressed.new_zeros((max_rows, compressed.shape[1]))
        # Padded rows select this rank's own experts, so no single rank
        # computes every rank's padding.
        padded_ids = (
            torch.arange(self.topk, dtype=topk_ids.dtype, device=topk_ids.device)
            % self.experts_per_rank
            + self.expert_start
        ).repeat(max_rows, 1)
        padded_weights = topk_weights.new_zeros((max_rows, self.topk))
        payloads = []
        for padded, tensor in (
            (padded_compressed, compressed),
            (padded_ids, topk_ids),
            (padded_weights, topk_weights),
        ):
            padded[:rows].copy_(tensor)
            payloads.append(all_gather(padded, self.ep_group, dim=0))
        compressed, topk_ids, topk_weights = payloads
        rows = compressed.shape[0]
        routes, route_weights, route_map = self.experts(
            hidden_states=compressed,
            topk_output=StandardTopKOutput(topk_weights, topk_ids, None),
            num_global_tokens=rows,
            max_num_tokens_per_gpu=rows,
            do_finalize=False,
            routing_staged=False,
        )
        if route_map is None:
            # Map-less routes are in token order with every row defined.
            routes = routes.view(*topk_ids.shape, routes.shape[-1])
        # Routes of other ranks' experts are zero and normalize to zero.
        return self._normalized_route_sum(routes, route_map, rows, route_weights)

    def forward_rank_local(
        self,
        hidden_states: torch.Tensor,
        router_input: torch.Tensor,
        counts: list[int],
    ) -> torch.Tensor:
        """Route this rank's attention-DP rows through the EP group's experts.

        Every EP rank calls this with the same ``counts`` (rows per EP rank),
        including ranks without rows: they still serve their experts to peers.

        Args:
            hidden_states: This rank's BF16 normalized rows ``[rows, hidden]``.
            router_input: The same rows in FP32 for the router.
            counts: Rows held by each EP rank, in EP rank order.

        Returns:
            The post-expert projection of this rank's rows ``[rows, hidden]``.
        """
        assert self.exchanges_rank_local_rows
        rows = hidden_states.shape[0]
        if len(counts) != self.ep_size or counts[self.ep_rank] != rows:
            raise ValueError(
                f"EP row counts {counts} do not hold {rows} rows at EP rank "
                f"{self.ep_rank}"
            )
        output_size = self.post_expert_proj.output_size
        if max(counts) == 0:
            # No rank holds rows, so every rank skips the exchange consistently.
            return hidden_states.new_empty((0, output_size))
        if rows:
            with self.stream_fork.scope(
                enable=get_is_cuda_graph_phase(), overlap=get_is_capture_mode()
            ) as fork:
                compressed = self.pre_expert_norm(
                    self.pre_expert_proj(hidden_states), hidden_states.dtype
                )
                with fork.branch():
                    router_logits = self.gate(router_input, pdl_enabled())
                    topk_weights, topk_ids = self._select_experts(router_logits, None)
        else:
            compressed = hidden_states.new_empty((0, self.pre_expert_proj.output_size))
            topk_ids = torch.empty(
                (0, self.topk), dtype=torch.int32, device=hidden_states.device
            )
            topk_weights = torch.empty(
                (0, self.topk), dtype=torch.float32, device=hidden_states.device
            )
        if self.uses_petit:
            routes, _, _ = self.experts(
                hidden_states=compressed,
                topk_output=StandardTopKOutput(topk_weights, topk_ids, None),
                num_global_tokens=sum(counts),
                max_num_tokens_per_gpu=max(counts),
                do_finalize=False,
                routing_staged=False,
            )
            if not rows:
                return hidden_states.new_empty((0, output_size))
            combined = self._normalized_route_sum(routes, None, rows, topk_weights)
        else:
            # Sum the ranks' BF16 partials in FP32 and round the total once.
            combined = reduce_scatter(
                self._gathered_expert_partial(
                    compressed, topk_ids, topk_weights, max(counts)
                ).float(),
                self.ep_group,
            )[:rows].to(hidden_states.dtype)
            if not rows:
                return hidden_states.new_empty((0, output_size))
        return self.post_expert_proj(combined)


class MuseSparkResidualGate(nn.Module):
    """Per-channel residual gate and its pointer-stable derived coefficients."""

    def __init__(self, hidden_size: int, temperature: float) -> None:
        super().__init__()
        self.gate = nn.Parameter(torch.empty(hidden_size))
        self.gate_temperature = temperature
        self._coefficients: tuple[torch.Tensor, torch.Tensor] | None = None

    def refresh_gate(self) -> None:
        """Refresh pointer-stable gate coefficients after loading new weights."""
        alpha, beta = residual_gate_coefficients(
            self.gate,
            self.gate_temperature,
            RESIDUAL_GATE_EPS,
        )
        if self._coefficients is None:
            self._coefficients = alpha, beta
        else:
            self._coefficients[0].copy_(alpha)
            self._coefficients[1].copy_(beta)

    def _gate_coefficients(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._coefficients is None:
            self.refresh_gate()
        assert self._coefficients is not None
        return self._coefficients


class MuseSparkDecoderLayer(nn.Module):
    """One unified attention/MoE layer with an FP32 residual stream."""

    def __init__(
        self,
        config: MuseSparkConfig,
        mapping: Mapping,
        layer_id: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
        alt_stream: torch.cuda.Stream | None,
    ) -> None:
        super().__init__()
        self.input_layernorm = MuseSparkRMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            has_weight=True,
            weight_offset=ZERO_CENTERED_GAIN_OFFSET,
        )
        self.comm_manager = CommManager(
            mapping=mapping,
            layer_id=layer_id,
            is_moe=True,
            prev_is_moe=layer_id > 0,
            dense_batch_invariant=False,
            input_layernorm=None,
            post_attn_layernorm=None,
            query_sharded=False,
        )
        self.self_attn = MuseSparkAttention(
            config,
            mapping,
            layer_id,
            quant_config,
            add_prefix("self_attn", prefix),
            self.comm_manager.use_all_reduce(True),
        )
        self.pre_feedforward_layernorm = MuseSparkRMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            has_weight=True,
            weight_offset=ZERO_CENTERED_GAIN_OFFSET,
        )
        self.mlp = MuseSparkMoE(
            config,
            mapping,
            quant_config,
            layer_id,
            add_prefix("mlp", prefix),
            alt_stream,
        )
        self.post_attention_layernorm = MuseSparkRMSNorm(
            hidden_size=config.hidden_size,
            eps=config.post_norm_eps,
            has_weight=False,
            weight_offset=ZERO_CENTERED_GAIN_OFFSET,
        )
        self.post_feedforward_layernorm = MuseSparkRMSNorm(
            hidden_size=config.hidden_size,
            eps=config.post_norm_eps,
            has_weight=True,
            weight_offset=ZERO_CENTERED_GAIN_OFFSET,
        )
        self.residual_gate_temperature = config.residual_gate_temperature
        self.post_attention_residual_gate = MuseSparkResidualGate(
            config.hidden_size, self.residual_gate_temperature
        )
        self.post_feedforward_residual_gate = MuseSparkResidualGate(
            config.hidden_size, self.residual_gate_temperature
        )
        self.iris_state: MuseIrisState | None = None
        # Adjacent regular layers can also prepare the launch inputs or
        # finish the step. Neither binding owns the state or loads weights.
        self.launch_entry: tuple[MuseSparkMonokernelState, PagedAttention] | None = None
        self.launch_exit: tuple[MuseSparkMonokernelState, MuseSparkRMSNorm] | None = (
            None
        )

    def decode_front(
        self,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        attention_input: torch.Tensor | None,
        attention_input_fp8: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None:
        """The layer up to its experts in one launch, where the decode
        monokernels have it (``MuseSparkMonokernelLayer``)."""
        return None

    def _sliding_attention_tail(
        self,
        positions: torch.Tensor,
        attention_input: torch.Tensor,
        attention_input_fp8: tuple[torch.Tensor, torch.Tensor] | None,
        ctx: ForwardContext,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Run sliding decode rows through attention and its boundary in one
        launch, or return None when that path does not apply."""
        attn = self.self_attn
        iris = self.iris_state
        pre_norm = self.pre_feedforward_layernorm
        if (
            iris is None
            or attn.o_proj.tp_size == 1
            or attn.o_proj.reduce_results
            or pre_norm.weight is None
            or not self.comm_manager.use_all_reduce(self.comm_manager.is_moe)
            or type(attn.o_proj.quant_method) is not UnquantizedLinearMethod
        ):
            return None
        cache = attn.attn.decode_kv_view(ctx)
        if cache is None or not iris.can_sliding_attention_boundary(
            attention_input.shape[0],
            cache.seq_lens.shape[0],
            cache.k_cache,
            cache.max_seqlen_k,
            attn.attn.sliding_window_size,
            attn.attn.scaling,
            attn.o_proj.weight,
            hidden_states,
        ):
            return None
        alpha, beta = self.post_attention_residual_gate._gate_coefficients()
        return attn.forward_sliding_tail(
            positions,
            attention_input,
            attention_input_fp8,
            ctx,
            cache,
            hidden_states,
            self.post_attention_layernorm,
            alpha,
            beta,
            pre_norm,
            iris,
        )

    def _prepare_launch_entry(
        self, stream: torch.Tensor, ctx: ForwardContext
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
        """Share the boundary outputs with the next launch on this stream."""
        if self.launch_entry is None or not takes_monokernels(stream.shape[0], ctx):
            return None
        state, attn = self.launch_entry
        group = attn.group_id
        ends = ctx.attn_backend.leaves[group].forward_decode_metadata.seq_lens
        entry = state.entry_buffers(stream, ends, ctx.bs)
        if entry is not None:
            state.owned = entry[0]
            state.seq_lens[group] = entry[2]
        return entry

    def refresh_residual_gates(self) -> None:
        """Re-derive ``(alpha, beta)`` in place so captured graphs read reloaded gates."""
        self.post_attention_residual_gate.refresh_gate()
        self.post_feedforward_residual_gate.refresh_gate()

    def mlp_boundary_writes_fp8(
        self, rows: int, *, owned_rows: bool, mailbox: bool
    ) -> bool:
        """Whether the MLP boundary writes an FP8 copy of the next layer's
        attention input rows, which that layer's QKV projection reads in FP8.
        Every layer's QKV takes the same rows, so this layer's predicate
        answers for the next. An owned-row forward, a mailbox branch (the
        next QKV then quantizes its rows itself, with the same bits) or the
        next layer's pre_attn_comm gather replaces those rows, so none is
        written there."""
        # The window predicate first: with the flag off it is one check.
        return (
            self.self_attn.qkv_proj.dense_fp8.applies(rows)
            and not owned_rows
            and not mailbox
            # Every Muse Spark layer is MoE, so the next layer's gather
            # follows this layer's layout.
            and self.comm_manager.use_all_reduce(is_moe=True)
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        attention_input: torch.Tensor | None,
        attention_input_fp8: tuple[torch.Tensor, torch.Tensor] | None,
        next_input_layernorm: MuseSparkRMSNorm | None,
        owned_global_rows: int | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        """Advance full or owned FP32 residual rows and prepare the next attention input.

        ``attention_input_fp8`` is the per-row FP8 copy of ``attention_input``
        from the previous boundary, or None. Returns the residual rows, the next
        attention input and its FP8 copy (None unless the next QKV takes one).
        """
        iris = None
        owned_qkvg = False
        # Whether this layer's owned-row collectives wait at exit.
        exit_wait = True
        if owned_global_rows is not None:
            iris = self.iris_state
            assert iris is not None or self.self_attn.owned_projections is not None
            if iris is not None:
                exit_wait = _owned_exit_wait(owned_global_rows, iris, ctx.forward_mode)
            # NVIDIA projects owned rows from layer zero; Iris past it at large batches.
            owned_qkvg = iris is None or (
                self.comm_manager.layer_id > 0
                and owned_global_rows >= MUSE_OWNED_QKVG_MIN_TOKENS
            )
        else:
            if ctx.forward_mode.is_mixed():
                # One call writes K/V for extend rows only; decode rows lose theirs.
                raise ValueError(
                    "Muse Spark does not run mixed prefill/decode rounds; "
                    "serve without --enable-mixed-batch"
                )
            if hidden_states.shape[0] == 0:
                if self.mlp.exchanges_rank_local_rows:
                    # Peers' expert exchange needs every EP rank, with or without rows.
                    self.mlp.forward_rank_local(
                        hidden_states.new_empty(
                            (0, hidden_states.shape[1]), dtype=torch.bfloat16
                        ),
                        hidden_states,
                        self.comm_manager.moe_tp_ep_group_scattered_num_tokens(ctx),
                    )
                return hidden_states, None, None
        front = (
            self.decode_front(hidden_states, ctx, attention_input, attention_input_fp8)
            if owned_global_rows is None
            else None
        )
        if front is None and not owned_qkvg:
            # The input norm is row-wise, so either side of the comm agrees.
            if attention_input is None and owned_global_rows is None:
                norm = self.input_layernorm
                attention_input = norm(
                    self.comm_manager.pre_attn_comm(hidden_states, ctx),
                    norm.weight.dtype,
                )
            else:
                communicated = self.comm_manager.pre_attn_comm(attention_input, ctx)
                if communicated is not attention_input:
                    # The FP8 copy describes the rows before the comm.
                    attention_input_fp8 = None
                attention_input = communicated
        routes = None
        if front is not None:
            hidden_states, routes = front
            # The experts take the front's rows and routes.
            fused = hidden_states, routes[0], routes[0]
        elif owned_global_rows is None:
            # Sliding decode rows may run attention through its boundary in one
            # launch.
            fused = self._sliding_attention_tail(
                positions, attention_input, attention_input_fp8, ctx, hidden_states
            )
        else:
            fused = None
        if fused is None:
            heads_to_owners = _heads_to_owners_applies(
                owned_global_rows, iris, ctx.forward_mode, self.self_attn
            )
            attention_output, attention_sentinel, attention_ranks = self.self_attn(
                positions,
                attention_input,
                attention_input_fp8,
                ctx,
                owned_global_rows if owned_qkvg else None,
                owned_global_rows if heads_to_owners else None,
            )
            if owned_global_rows is not None and iris is not None:
                # Heads sent to their owners come back as owned rows already.
                if not heads_to_owners:
                    attention_output = iris.reduce_scatter_owned_rows(
                        attention_output,
                        payload=_collective_payload(ctx.forward_mode),
                        exit_wait=exit_wait,
                    )
            elif (
                self.self_attn.o_proj.tp_size > 1
                and not self.self_attn.o_proj.reduce_results
                and self.pre_feedforward_layernorm.weight is not None
                and self.comm_manager.use_all_reduce(self.comm_manager.is_moe)
            ):
                iris = self.iris_state
                pre_norm = self.pre_feedforward_layernorm
                post_norm = self.post_attention_layernorm
                alpha, beta = self.post_attention_residual_gate._gate_coefficients()
                # Not a registry dispatch: the fused all-reduce + boundary
                # kernels exchange through mailboxes on the Iris symmetric
                # heap, which only the prepared state sizes and owns, so the
                # state picks the kernel.
                if iris is not None and iris.can_all_reduce_symmetric_boundary(
                    attention_output,
                    hidden_states,
                    post_norm.weight,
                    alpha,
                    beta,
                    pre_norm.weight,
                ):
                    fused = iris.all_reduce_symmetric_boundary(
                        attention_output,
                        hidden_states,
                        post_norm.weight,
                        alpha,
                        beta,
                        pre_norm.weight,
                        post_norm.eps,
                        post_norm.weight_offset,
                        pre_norm.eps,
                        pre_norm.weight_offset,
                    )
        if fused is not None:
            hidden_states, router_input, mlp_input = fused
        else:
            if owned_global_rows is None and attention_sentinel is None:
                if (
                    current_platform().is_cdna4
                    and self.self_attn.tp_size > 1
                    and self.comm_manager.use_all_reduce(True)
                ):
                    # Every Muse layer is MoE, so the layout stays the same.
                    (attention_output,) = _muse_all_reduce(
                        self.iris_state,
                        (attention_output,),
                        self.self_attn.o_proj.tp_group,
                    )
                else:
                    attention_output, hidden_states = self.comm_manager.post_attn_comm(
                        attention_output, hidden_states, ctx
                    )
            hidden_states, router_input, mlp_input = post_norm_residual_pre_norm(
                hidden_states,
                attention_output,
                self.post_attention_layernorm.weight,
                self.post_attention_layernorm.eps,
                self.post_attention_layernorm.weight_offset,
                *self.post_attention_residual_gate._gate_coefficients(),
                self.pre_feedforward_layernorm.weight,
                self.pre_feedforward_layernorm.eps,
                self.pre_feedforward_layernorm.weight_offset,
                pdl_enabled(),
                attention_sentinel,
                attention_ranks,
            )
        # Attention DP keeps rows rank-local: the expert exchange moves only
        # their compressed projections.
        rank_local = self.mlp.exchanges_rank_local_rows
        if owned_global_rows is None and not rank_local:
            mlp_input = self.comm_manager.pre_mlp_comm(mlp_input, ctx)
        else:
            assert router_input is not None and mlp_input is not None
        post_norm = self.post_feedforward_layernorm
        alpha, beta = self.post_feedforward_residual_gate._gate_coefficients()
        next_weight, next_eps, next_weight_offset = (
            (None, 0.0, 0.0)
            if next_input_layernorm is None
            else (
                next_input_layernorm.weight,
                next_input_layernorm.eps,
                next_input_layernorm.weight_offset,
            )
        )
        projection = self.mlp.post_expert_proj
        # A few decode rows project only this rank's post-expert columns; the
        # boundary gathers them, which beats streaming the replicated weight.
        project_in_boundary = (
            owned_global_rows is None
            and not rank_local
            and self.iris_state is not None
            and projection.replicated
            and not projection.gather_column_view
            and not _gemm_dispatch_required()
            and not _residual_boundary_overridden()
            and self.iris_state.can_gemv_all_gather_boundary(
                mlp_input.shape[0],
                projection.weight,
                hidden_states,
                post_norm.weight,
                alpha,
                beta,
                next_weight,
            )
        )
        if rank_local:
            mlp_output, sentinel = (
                self.mlp.forward_rank_local(
                    mlp_input,
                    router_input,
                    self.comm_manager.moe_tp_ep_group_scattered_num_tokens(ctx),
                ),
                None,
            )
        else:
            num_global_tokens, max_num_tokens_per_gpu = (
                self.comm_manager.get_num_tokens(ctx)
            )
            mlp_output, sentinel = self.mlp(
                mlp_input,
                router_input,
                num_global_tokens,
                max_num_tokens_per_gpu,
                owned_global_rows,
                project=not project_in_boundary,
                return_stream=(
                    self.mlp.expert_return[1]
                    if self.mlp.expert_return is not None
                    and num_global_tokens
                    == owned_global_rows
                    == ctx.input_num_tokens
                    == self.mlp.expert_return[0]
                    and not ctx.is_prefill_graph_dummy
                    and not is_warming_up()
                    and ctx.forward_mode.is_extend()
                    and not get_is_cuda_graph_phase()
                    and not get_is_capture_mode()
                    else None
                ),
                payload=_collective_payload(ctx.forward_mode),
                exit_wait=exit_wait,
                decode=ctx.forward_mode.is_decode(),
                front=routes,
            )
        if project_in_boundary:
            entry = self._prepare_launch_entry(hidden_states, ctx)
            step = None
            if self.launch_exit is not None:
                state, norm = self.launch_exit
                if (
                    state.launched
                    and resolve_kernel_override("layernorm", "affine_rmsnorm", None)
                    is None
                ):
                    step = state.step
                    next_weight, next_eps, next_weight_offset = (
                        norm.weight,
                        norm.eps,
                        norm.weight_offset,
                    )
            write_fp8 = (
                next_weight is not None
                and self.iris_state.gemv_all_gather_boundary_writes_fp8(
                    mlp_input.shape[0]
                )
                and _fp8_projections(ctx.forward_mode)
                and self.mlp_boundary_writes_fp8(
                    hidden_states.shape[0],
                    owned_rows=False,
                    mailbox=False,
                )
            )
            hidden_states, next_attention_input, next_attention_input_fp8 = (
                self.iris_state.gemv_all_gather_boundary(
                    mlp_output,
                    projection.weight,
                    hidden_states,
                    post_norm.weight,
                    alpha,
                    beta,
                    next_weight,
                    post_norm.eps,
                    post_norm.weight_offset,
                    next_eps,
                    next_weight_offset,
                    write_fp8=write_fp8,
                    step=step,
                    entry=entry,
                )
            )
            if step is not None:
                state.lm_head_input = next_attention_input
            return hidden_states, next_attention_input, next_attention_input_fp8
        boundary_args = (
            hidden_states,
            mlp_output,
            post_norm.weight,
            post_norm.eps,
            post_norm.weight_offset,
            alpha,
            beta,
            next_weight,
            next_eps,
            next_weight_offset,
            pdl_enabled(),
            None if owned_global_rows is not None else sentinel,
            1,
        )
        boundary = (
            post_norm_residual_pre_norm_bf16
            if current_platform().is_cdna4
            else post_norm_residual_pre_norm
        )
        # Owned rows below the QKVG all-to-all gather the next attention input.
        gather_next = (
            owned_global_rows is not None
            and next_weight is not None
            and iris is not None
            and owned_global_rows < MUSE_OWNED_QKVG_MIN_TOKENS
        )
        # The next layer's QKV, when it runs in FP8, reads the per-row FP8
        # copy the boundary writes alongside the BF16 rows. Every layer's QKV
        # takes the same rows, so this layer's answers for the next.
        if (
            next_weight is not None
            and _fp8_projections(ctx.forward_mode)
            and self.mlp_boundary_writes_fp8(
                # The residual rows give the row count: a mailbox branch is a
                # [ranks, rows, shard] view.
                hidden_states.shape[0],
                owned_rows=owned_global_rows is not None,
                mailbox=sentinel is not None,
            )
        ):
            hidden_states, next_attention_input, next_attention_input_fp8 = (
                post_norm_residual_pre_norm_bf16_fp8(*boundary_args)
            )
        elif (
            gather_next
            and sentinel is None
            and resolve_kernel_override("residual", "post_norm_residual_pre_norm", None)
            is None
            and iris.can_fuse_owned_mlp_boundary_all_gather(
                hidden_states,
                mlp_output,
                post_norm.weight,
                alpha,
                beta,
                next_weight,
                owned_global_rows,
            )
        ):
            # One launch with the same bits as post_norm_residual_pre_norm_bf16
            # and all_gather_owned_rows, up to 64 owned rows a rank. The last
            # layer has no next input norm and keeps the separate kernels.
            return (
                *iris.fuse_owned_mlp_boundary_all_gather(
                    hidden_states,
                    mlp_output,
                    post_norm.weight,
                    post_norm.eps,
                    post_norm.weight_offset,
                    alpha,
                    beta,
                    next_weight,
                    next_eps,
                    next_weight_offset,
                    owned_global_rows,
                    exit_wait=exit_wait,
                ),
                None,
            )
        elif (
            gather_next
            and not exit_wait
            # Only the Triton boundary writes into supplied storage; a kernel
            # override keeps the staged gather.
            and resolve_kernel_override("residual", "post_norm_residual_pre_norm", None)
            is None
        ):
            next_attention_input_fp8 = None
            # Exit-free decode only: the boundary writes this rank's rows
            # straight into the gather's source with write-through stores, so
            # the gather neither stages nor releases them. Same kernel and
            # arithmetic, another address. Waiting layers (prefill) keep the
            # staged gather and the kernel variant their warm forwards
            # compile; prepare_communication_runtime compiles this one.
            hidden_states, next_attention_input = post_norm_residual_pre_norm_bf16(
                *boundary_args,
                pre_bf16_out=iris.acquire_owned_gather_source(owned_global_rows),
            )
        else:
            next_attention_input_fp8 = None
            boundary_outputs = boundary(*boundary_args)
            hidden_states, next_attention_input = (
                boundary_outputs[0],
                boundary_outputs[-1],
            )
        if gather_next:
            next_attention_input = iris.all_gather_owned_rows(
                next_attention_input,
                owned_global_rows,
                not exit_wait,
                exit_wait=exit_wait,
            )
        return hidden_states, next_attention_input, next_attention_input_fp8


def _widen_modelopt_exclusions(quant_config: QuantizationConfig | None) -> None:
    """Rewrite ModelOpt substring exclusions into TokenSpeed's glob form, in place."""
    if quant_config is None or not quant_config.exclude_modules:
        return
    quant_config.exclude_modules = [
        pattern if "*" in pattern else f"*{pattern}*"
        for pattern in quant_config.exclude_modules
    ]


class MuseSparkMonokernelDecoderLayer(MuseSparkMonokernelLayer, MuseSparkDecoderLayer):
    """Muse Spark layer whose decode steps run as one monokernel launch."""


class MuseSparkModel(BaseTransformerModel):
    """Text decoder using TokenSpeed's ordinary MHA cache route."""

    layer_cls = MuseSparkDecoderLayer
    # The layer class with --decode-monokernel.
    monokernel_layer_cls = MuseSparkMonokernelDecoderLayer

    def __init__(
        self,
        config: MuseSparkConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        _widen_modelopt_exclusions(quant_config)
        exclude_fully_excluded_fused_modules(
            quant_config,
            num_layers=config.num_hidden_layers,
            num_experts=config.num_local_experts,
            prefix=prefix,
        )
        super().__init__(
            config=config,
            mapping=mapping,
            quant_config=quant_config,
            prefix=prefix,
        )
        self.iris_state: MuseIrisState | None = None
        self.owned_projections: _OwnedRowProjections | None = (
            _OwnedRowProjections(mapping.attn.tp_group)
            if mapping.attn.tp_size > 1 and current_platform().is_nvidia
            else None
        )
        # The state that the monokernel layers share (--decode-monokernel),
        # set by prepare_monokernel_state once the Iris collectives exist.
        # None with the regular layers.
        self.monokernel_state: MuseSparkMonokernelState | None = None

    def bind_monokernel_boundaries(self) -> None:
        """Connect regular decoders adjacent to the prepared launches."""
        state = self.monokernel_state
        assert state is not None
        layers = self.layers
        if 0 not in state.fused and 1 in state.fused:
            # The cache group is bound later, with the KV pool.
            layers[0].launch_entry = (state, layers[1].self_attn.attn)
        if (
            len(layers) - 1 not in state.fused
            and self.embed_tokens.weight.dtype == torch.bfloat16
            and isinstance(self.norm, MuseSparkRMSNorm)
            and self.norm.weight is not None
            and self.norm.weight.dtype == torch.bfloat16
        ):
            layers[-1].launch_exit = (state, self.norm)

    def resolve_norm(self, config: MuseSparkConfig) -> nn.Module:
        return MuseSparkRMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            has_weight=True,
            weight_offset=OUTPUT_GAIN_OFFSET,
        )

    def resolve_layers(
        self,
        config: MuseSparkConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> nn.ModuleList:
        """Build decoder layers, sharing an auxiliary stream where enabled."""
        # On gfx950 a CUDA-graph fork/join idles the GPU for longer than the
        # router work it would hide, so the router runs in the main stream there.
        self.alt_stream = (
            torch.cuda.Stream()
            if torch.cuda.is_available() and not current_platform().is_cdna4
            else None
        )
        layer_cls = (
            self.monokernel_layer_cls if config.decode_monokernel else self.layer_cls
        )
        return make_layers(
            config.num_hidden_layers,
            lambda idx, prefix: layer_cls(
                config=config,
                layer_id=idx,
                mapping=self.mapping,
                quant_config=quant_config,
                prefix=prefix,
                alt_stream=self.alt_stream,
            ),
            prefix=add_prefix("layers", prefix),
        )

    def _embed_hidden(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor | None,
    ) -> torch.Tensor:
        """Create the FP32 residual stream used by every execution mode."""
        hidden_states = (
            self.embed_tokens(input_ids, reduce_results=True)
            if input_embeds is None
            else input_embeds
        )
        # The prefill graph lands raw embeddings here too; the norm is idempotent.
        return weightless_rmsnorm(
            hidden_states, self.config.rms_norm_eps, torch.float32
        )

    def _can_use_owned_rows(self, rows: int, ctx: ForwardContext) -> bool:
        """Choose one layout for all decoder layers from the full token count."""
        if rows < MUSE_OWNED_ROWS_MIN_TOKENS:
            return False
        mapping = self.mapping
        if self.owned_projections is not None:
            return (
                rows >= MUSE_OWNED_PROJECTIONS_MIN_TOKENS
                and not ctx.forward_mode.is_idle()
                and not ctx.forward_mode.is_mixed()
                and mapping.pp_size == 1
                and mapping.moe.tp_size == 1
                and not mapping.attn.has_qcp
                and not _gemm_dispatch_required()
                and not global_server_args_dict.get(
                    "batch_invariant_collectives", False
                )
                # The owned path gathers draft taps in BF16, as the Iris one does.
                and self.embed_tokens.weight.dtype == torch.bfloat16
                and self.owned_projections.qkv is not None
                # Owned rows feed the Q/K/V and output projections as BF16 GEMMs.
                and all(
                    isinstance(linear.quant_method, UnquantizedLinearMethod)
                    for layer in self.layers
                    for linear in (layer.self_attn.qkv_proj, layer.self_attn.o_proj)
                )
            )
        if not (
            self.config.supports_iris_owned_rows(mapping)
            and not ctx.forward_mode.is_idle()
            and not ctx.forward_mode.is_mixed()
            and mapping.attn.tp_group == mapping.moe.tp_ep_group
            # The owned-row path gathers its rows, including the hidden states
            # captured for a draft, in BF16.
            and self.embed_tokens.weight.dtype == torch.bfloat16
        ):
            return False
        for index, layer in enumerate(self.layers):
            projection = layer.mlp.post_expert_proj
            pre_expert = layer.mlp.pre_expert_proj
            if not (
                layer.mlp.expert_quant_kind in ("mxfp4", "unquant")
                and projection.workspace is None
                and pre_expert.weight.shape == (4096, 8192)
                and pre_expert.bias is None
                and isinstance(pre_expert.quant_method, UnquantizedLinearMethod)
                and projection.weight.shape == (8192, 4096)
                and projection.bias is None
                and isinstance(projection.quant_method, UnquantizedLinearMethod)
                and (
                    rows < MUSE_OWNED_QKVG_MIN_TOKENS
                    or index == 0
                    or layer.self_attn.qkv_proj.replicate_for_owned_rows
                )
            ):
                return False
        iris = self.iris_state
        return (
            iris is not None
            and iris.can_use_owned_rows(rows)
            and (mapping.moe.tp_size == 1 or rows <= iris.owned_route_max_rows)
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
        input_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        hidden_states = self._embed_hidden(
            input_ids=input_ids,
            input_embeds=input_embeds,
        )
        rows, width = hidden_states.shape
        owned_global_rows = rows if self._can_use_owned_rows(rows, ctx) else None
        state = self.monokernel_state
        if state is not None:
            state.start_step()
        attention_input = None
        attention_input_fp8 = None
        if owned_global_rows is not None:
            local_rows = (
                rows + self.mapping.attn.tp_size - 1
            ) // self.mapping.attn.tp_size
            first_row = self.mapping.attn.tp_rank * local_rows
            valid_rows = min(local_rows, max(0, rows - first_row))
            stream = torch.zeros(
                (local_rows, width),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            stream[:valid_rows].copy_(hidden_states[first_row : first_row + valid_rows])
            norm = self.layers[0].input_layernorm
            # Iris layer zero projects full rows; NVIDIA projects gathered owned rows.
            attention_input = norm(
                hidden_states if self.iris_state is not None else stream,
                norm.weight.dtype,
            )
            hidden_states = stream
        aux_hidden_states: list[torch.Tensor] = []
        # An idle forward captures no hidden states, as in the base model's loop.
        taps_live = owned_global_rows is not None or not ctx.forward_mode.is_idle()
        # The launches may store the draft's taps themselves.
        launch_taps = (
            state is not None
            and owned_global_rows is None
            and state.claim_taps(rows, ctx)
        )
        for layer_index, layer in enumerate(self.layers):
            if taps_live and not launch_taps and layer_index in self.layers_to_capture:
                self._capture(
                    layer_index,
                    hidden_states,
                    owned_global_rows,
                    aux_hidden_states,
                    ctx,
                )
            # Each FFN boundary emits the next layer's attention input rows.
            next_input_layernorm = (
                self.layers[layer_index + 1].input_layernorm
                if layer_index + 1 < len(self.layers)
                else None
            )
            # Preserve the owned path's direct call without Module hooks.
            layer_forward = layer.forward if owned_global_rows is not None else layer
            # A launch before a layer that a draft taps hands over the whole
            # rows, so the capture above read the current residual.
            hidden_states, attention_input, attention_input_fp8 = layer_forward(
                positions=positions,
                hidden_states=hidden_states,
                ctx=ctx,
                attention_input=attention_input,
                attention_input_fp8=attention_input_fp8,
                next_input_layernorm=next_input_layernorm,
                owned_global_rows=owned_global_rows,
            )
        head_input = state.finish_step() if state is not None else None
        if launch_taps:
            aux_hidden_states = [state.tap_rows(rows)]
        if taps_live:
            final_layer_index = len(self.layers) + 1
            if final_layer_index in self.layers_to_capture:
                self._capture(
                    final_layer_index,
                    hidden_states,
                    owned_global_rows,
                    aux_hidden_states,
                    ctx,
                )
            # The optional final capture above still observes the FP32 stream.
            hidden_states = (
                self.norm(hidden_states, self.embed_tokens.weight.dtype)
                if head_input is None
                else head_input
            )
        if owned_global_rows is not None:
            iris = self.iris_state
            hidden_states = (
                # The forward's last owned-row collective waits at exit: later
                # ordinary reductions and forwards write its source.
                iris.all_gather_owned_rows(hidden_states, rows, False, exit_wait=True)
                if iris is not None
                else self.owned_projections.gather_rows(hidden_states, rows)
            )
        return hidden_states, aux_hidden_states or None

    def _capture(
        self,
        layer_index: int,
        hidden_states: torch.Tensor,
        owned_global_rows: int | None,
        aux_hidden_states: list[torch.Tensor],
        ctx: ForwardContext,
    ) -> None:
        """Capture the FP32 residual stream entering ``layer_index`` for a draft.

        The draft model reads every token's full row in the model dtype (that
        of the token embedding), so each capture is rounded from FP32. When
        each rank holds only its owned rows, only the captured layers gather
        full rows; the other layers keep the owned-row layout. A forward's
        capture sink copies each tap into its own storage, rounding as it
        copies, so on full rows it gets the FP32 residual itself. The sink
        may run an attention-TP collective here (DFlash gathers its context
        columns at the last tap), so no borrowed Iris output may be live
        across a capture.
        """
        if owned_global_rows is None:
            if layer_index < len(self.layers):
                comm = self.layers[layer_index].comm_manager
                scattered = comm.needs_pre_attn_all_gather()
                gather = comm.gather_residual
            else:
                # The final capture (num_layers + 1) is in the last layer's MLP layout.
                comm = self.layers[-1].comm_manager
                scattered = comm.needs_final_all_gather()
                gather = comm.gather_final_residual
            tap = hidden_states
            # Scattered rows are rounded before the gather, so it moves BF16.
            if ctx.target_capture_sink is None or scattered:
                tap = tap.to(self.embed_tokens.weight.dtype)
            tap = gather(tap, ctx)
        elif self.iris_state is None:
            tap = self.owned_projections.gather_rows(
                hidden_states.to(self.embed_tokens.weight.dtype), owned_global_rows
            )
        else:
            iris = self.iris_state
            # Round FP32 to BF16 directly into the producer buffer's
            # post-expert region (acquire_owned_post_expert_output), saving
            # the copy a separate BF16 tensor would need. Not into pull
            # scratch: peers may still read it after the previous layer's
            # exit-free row gather.
            tap = iris.all_gather_owned_stream_bf16(hidden_states, owned_global_rows)
        aux_hidden_states.append(tap)
        if ctx.target_capture_sink is not None:
            notify_target_capture(
                ctx.target_capture_sink,
                self._dflash_capture_idx_map,
                layer_index,
                aux_hidden_states,
            )


_CHECKPOINT_PREFIXES = (
    ("model.language_model.", "model."),
    ("model.vision_tower.", "vision_tower."),
    ("model.vision_adapter.", "vision_tower.adapter."),
    ("model.vision_projection.", "vision_projection."),
    ("model.audio_tower.", "audio_tower."),
)
_MULTIMODAL_TOWERS = frozenset({"vision_tower", "vision_projection", "audio_tower"})
_QKV_SHARDS = (
    ("q_proj", "q"),
    ("k_proj", "k"),
    ("v_proj", "v"),
    ("gate_proj", "g"),
)
_EXPERT_PARAMETERS = {
    "gate_up_proj": "w13_weight",
    "gate_up_proj_scale": "w13_weight_scale",
    "gate_up_proj_weight_scale": "w13_weight_scale",
    "gate_up_proj_weight_scale_2": "w13_weight_scale_2",
    "gate_up_proj_input_scale": "w13_input_scale",
    "down_proj": "w2_weight",
    "down_proj_scale": "w2_weight_scale",
    "down_proj_weight_scale": "w2_weight_scale",
    "down_proj_weight_scale_2": "w2_weight_scale_2",
    "down_proj_input_scale": "w2_input_scale",
}
# Quark exports one tensor per expert projection, e.g. ``mlp.experts.7.gate_proj.weight``.
_PER_EXPERT_TENSOR = re.compile(
    r"(?P<expert>\d+)\.(?P<projection>gate_proj|up_proj|down_proj)"
    r"\.(?P<kind>weight|weight_scale)"
)
# Projection -> (fused parameter stem, half of the fused rows it fills or None for all).
# The fused gate/up weight stacks the gate rows before the up rows.
_PER_EXPERT_TARGETS = {
    "gate_proj": ("w13", 0),
    "up_proj": ("w13", 1),
    "down_proj": ("w2", None),
}
_FUSED_ATTENTION_MEMBERS = ("q_proj", "k_proj", "v_proj", "gate_proj")
_FUSED_EXPERT_MEMBERS = ("gate_proj", "up_proj", "down_proj")


def _rename_checkpoint_prefix(name: str) -> str:
    for prefix, replacement in _CHECKPOINT_PREFIXES:
        if name.startswith(prefix):
            return replacement + name.removeprefix(prefix)
    return name


def _layer_id(parameter_name: str) -> int:
    return int(
        parameter_name.split(".layers.", maxsplit=1)[1].split(".", maxsplit=1)[0]
    )


def resolve_per_expert_tensor(name: str) -> tuple[str, int, int | None] | None:
    """Return where one expert's own projection tensor lands in the fused expert weights.

    Args:
        name: A tensor name as the checkpoint spells it.

    Returns:
        ``None`` unless ``name`` holds a single expert's projection, as in
        ``mlp.experts.7.gate_proj.weight``. Otherwise the fused parameter's
        dotted name, the expert index, and the half of the fused rows the
        tensor fills (``0`` for gate, ``1`` for up), or ``None`` when it fills
        every row.
    """
    head, _, expert_tensor = _rename_checkpoint_prefix(name).partition(".mlp.experts.")
    match = _PER_EXPERT_TENSOR.fullmatch(expert_tensor)
    if match is None:
        return None
    stem, half = _PER_EXPERT_TARGETS[match["projection"]]
    suffix = "_weight" if match["kind"] == "weight" else "_weight_scale"
    return f"{head}.mlp.experts.{stem}{suffix}", int(match["expert"]), half


def exclude_fully_excluded_fused_modules(
    quant_config: QuantizationConfig | None,
    num_layers: int,
    num_experts: int,
    prefix: str,
) -> None:
    """Exclude each fused module whose every member projection the checkpoint excludes.

    Quark lists excluded projections one by one (``self_attn.q_proj``,
    ``mlp.experts.7.gate_proj``), but this model builds one QKVG projection and
    one expert module per layer, and matches exclusions against those fused
    names. A fused module with only some members excluded cannot be built.

    Args:
        quant_config: The checkpoint's quantization config; its
            ``ignored_layers`` gains the fused names in place.
        num_layers: Decoder layer count.
        num_experts: Routed experts per layer.
        prefix: The decoder model's module prefix.
    """
    if quant_config is None or not quant_config.ignored_layers:
        return
    ignored = set(quant_config.ignored_layers)
    fused_exclusions = []
    for layer_id in range(num_layers):
        layer = add_prefix(f"layers.{layer_id}", prefix)
        fused_modules = (
            (
                f"{layer}.self_attn.qkv_proj",
                [f"{layer}.self_attn.{member}" for member in _FUSED_ATTENTION_MEMBERS],
            ),
            (
                f"{layer}.mlp.experts",
                [
                    f"{layer}.mlp.experts.{expert}.{member}"
                    for expert in range(num_experts)
                    for member in _FUSED_EXPERT_MEMBERS
                ],
            ),
        )
        for fused, members in fused_modules:
            excluded = sum(member in ignored for member in members)
            if excluded == len(members):
                fused_exclusions.append(fused)
            elif excluded:
                raise ValueError(
                    f"checkpoint excludes only some projections of '{fused}'"
                )
    quant_config.ignored_layers = [*quant_config.ignored_layers, *fused_exclusions]


def resolve_parameter_name(name: str) -> tuple[str, str | None]:
    """Return the parameter a checkpoint tensor fills and the shard it lands in.

    Args:
        name: A tensor name as the checkpoint spells it.

    Returns:
        The parameter's dotted name and, for a projection packed into a wider
        GEMM, that projection's shard id; ``None`` when the tensor fills the
        whole parameter.
    """
    name = _rename_checkpoint_prefix(name)
    head, _, expert_tensor = name.partition(".mlp.experts.")
    if expert_tensor:
        if expert_tensor == "post_expert_norm.weight":
            return f"{head}.mlp.post_expert_norm.weight", None
        parameter = _EXPERT_PARAMETERS.get(expert_tensor)
        if parameter is None:
            raise ValueError(f"checkpoint tensor '{name}' has no parameter")
        return f"{head}.mlp.experts.{parameter}", None
    for projection, shard_id in _QKV_SHARDS:
        needle = f".{projection}."
        if needle in name:
            return name.replace(needle, ".qkv_proj."), shard_id
    return name, None


def restore_rotary_pairs(weight: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Interleave a query or key projection's rotary row pairs within each head.

    Args:
        weight: The ``[heads * head_dim, hidden]`` projection as the checkpoint
            stores it, each head's even-indexed rows before its odd-indexed ones.
        head_dim: Per-head width.

    Returns:
        The same rows reordered so each rotated pair is adjacent, which is the
        layout the interleaved rotary embedding reads.
    """
    rows, columns = weight.shape
    return (
        weight.reshape(rows // head_dim, 2, head_dim // 2, columns)
        .transpose(1, 2)
        .reshape(rows, columns)
    )


def load_expert_input_scale(
    parameter: nn.Parameter, loaded_weight: torch.Tensor, expert_start: int
) -> None:
    """Fill an expert activation scale, per expert where the projection reads its own rows.

    Args:
        parameter: The layer's activation scale, one element or one per expert.
        loaded_weight: The calibrated scale of every expert; a gated projection
            carries one column per half.
        expert_start: First expert this rank owns.
    """
    scales = loaded_weight.detach().to(dtype=torch.float32, device=parameter.device)
    if scales.dim() == 2 and not torch.equal(scales[:, 0], scales[:, 1]):
        raise ValueError("a gated projection's halves read one set of rows")
    if scales.dim() == 2:
        scales = scales[:, 0]
    if parameter.data.numel() == 1:
        # Every expert reads the same rows, quantized once before routing, so the
        # widest scale is the only one that keeps them all in range.
        parameter.data.fill_(float(scales.amax()))
        return
    local = parameter.data.numel()
    parameter.data.copy_(scales[expert_start : expert_start + local])


def shard_expert_projection(
    loaded_weight: torch.Tensor,
    target: torch.Tensor,
    tp_rank: int,
    tp_size: int,
    *,
    gate_up: bool,
    fused_gate_up: bool,
) -> torch.Tensor:
    """Select one TP slice in the checkpoint's packed-weight or scale units.

    Gate and up own matching intermediate rows; the down projection owns the
    corresponding input columns. Fused gate/up tensors need a slice from each
    half, rather than one contiguous slice of their concatenation.

    Args:
        loaded_weight: Full expert projection or its block scales, after EP slicing.
        target: Local parameter view, including only the selected gate/up half
            for a separately stored projection.
        tp_rank: Rank within the expert tensor-parallel group.
        tp_size: Number of expert tensor-parallel ranks.
        gate_up: Select output rows when true, or down-projection input columns.
        fused_gate_up: Whether the loaded tensor concatenates both gate and up.

    Returns:
        The checkpoint shard corresponding to ``target``.
    """
    if tp_size == 1:
        return loaded_weight
    dim = -2 if gate_up else -1
    width = target.shape[dim]
    if fused_gate_up:
        width //= 2
        gate, up = loaded_weight.chunk(2, dim=dim)
        return torch.cat(
            (
                gate.narrow(dim, tp_rank * width, width),
                up.narrow(dim, tp_rank * width, width),
            ),
            dim=dim,
        )
    return loaded_weight.narrow(dim, tp_rank * width, width)


def _prepare_expert_return(
    layers: nn.ModuleList, iris: MuseIrisState, group: tuple[int, ...], rows: int
) -> None:
    """Warm a full prefill chunk and agree on each layer before any peer waits."""
    device = iris.all_reduce.device
    stream = torch.cuda.Stream(device=device, priority=-1)
    scores = torch.full((rows, 8), 0.125, device=device, dtype=torch.float32)
    ids = (
        torch.arange(rows * 8, device=device, dtype=torch.int32)
        .remainder_(256)
        .view(rows, 8)
    )
    codes = torch.zeros((rows, 2048), device=device, dtype=torch.uint8)
    scales = torch.full((rows // 32, 4096), 127, device=device, dtype=torch.uint8).T
    eligible = []
    for layer in layers:
        mlp = layer.mlp
        experts = mlp.experts
        norm = mlp.post_expert_norm
        can_split = experts.plan.get("can_split_expert_return")
        split = None
        if (
            mlp.expert_quant_kind == "mxfp4"
            and norm.weight is not None
            and can_split is not None
            and experts._weights_processed
            and can_split(experts)
        ):
            split = iris.split_routed_sum(
                scores,
                norm.weight,
                norm.eps,
                norm.weight_offset,
                stream,
                compile_only=True,
            )
            if split is not None:
                experts(
                    hidden_states=(codes, scales),
                    topk_output=StandardTopKOutput(scores, ids, None),
                    num_global_tokens=rows,
                    max_num_tokens_per_gpu=rows // 4,
                    do_finalize=False,
                    routing_prepared=split,
                    routing_staged=False,
                )
        eligible.append(split is not None and split.output is not None)

    # A decline on any rank keeps that layer on the original single pull.
    mask = torch.tensor(eligible, device="cpu", dtype=torch.int32)
    dist.all_reduce(
        mask,
        op=dist.ReduceOp.MIN,
        group=process_group_manager.get_process_group("gloo", group),
    )
    for layer, active in zip(layers, mask.tolist(), strict=True):
        layer.mlp.expert_return = (rows, stream) if active else None


def _iris_unprepared(mapping: Mapping, backend, group) -> str | None:
    """Why Muse's Iris collectives cannot be prepared for ``group`` on
    ``backend``, or None when they can."""
    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend

    if not current_platform().is_cdna4:
        return "not gfx950 (CDNA4)"
    if mapping.attn.tp_size not in (4, 8):
        return f"attention TP {mapping.attn.tp_size}, not 4 or 8"
    if group != mapping.moe.tp_ep_group:
        return "the attention TP group is not the MoE TP x EP group"
    if not isinstance(backend, AutoBackend):
        return "the communication backend is not AutoBackend"
    if not backend.can_prepare_all_reduce_buffers(group, torch.bfloat16):
        return "the backend cannot prepare all-reduce buffers"
    return None


class MuseSparkForConditionalGeneration(BaseCausalLM):
    """Muse Spark conditional generation model with shared vision and audio towers."""

    model_cls = MuseSparkModel
    supports_aux_capture = True

    def stores_capture_taps(self, ctx: ForwardContext) -> bool:
        """Whether this step's decode monokernels store the draft's taps (the
        forward then hands them over in one block, see ``MuseSparkModel``)."""
        state = self.model.monokernel_state
        rows = ctx.input_num_tokens
        return (
            state is not None
            and not self.model._can_use_owned_rows(rows, ctx)
            and state.stores_taps(rows, ctx)
        )

    def extra_extend_warmup_rows(
        self, max_rows: int, kv_dtype: torch.dtype
    ) -> tuple[int, ...]:
        # A full dummy extend may miss the FP8 exchange on a tail or above
        # the owned-row limit. Use the same projection, heap and cache as serving.
        iris = self.model.iris_state
        if iris is None:
            return ()
        rows = iris.FP8_QKV_MIN_ROWS
        if (
            max_rows <= rows
            or kv_dtype != torch.float8_e4m3fn
            or not iris.can_exchange_fp8_qkv(rows)
            or self.model.layers[0].self_attn.owned_output_proj is None
            or global_server_args_dict["prefill_collective_payload"] != "bf16"
        ):
            return ()
        if iris.can_exchange_fp8_qkv(max_rows) and (
            self.mapping.moe.tp_size == 1 or max_rows <= iris.owned_route_max_rows
        ):
            return ()
        return (rows,)

    def prepare_communication_runtime(self, max_num_tokens: int) -> bool:
        """Prepare and bind Muse's TP4/TP8 state before cache sizing and capture."""
        mapping = self.mapping
        backend = get_global_backend()
        group = mapping.attn.tp_group
        owned = self.model.owned_projections
        if owned is not None and max_num_tokens >= MUSE_OWNED_PROJECTIONS_MIN_TOKENS:
            rows = owned.local_rows(max_num_tokens)
            if owned.qkv is None:
                _prepare_owned_projections(owned, self.model.layers[0], group, rows)
            elif owned.qkv.spec.max_tokens < rows:
                raise RuntimeError("Cannot grow prepared owned-row projections")
            for layer in self.model.layers:
                layer.self_attn.owned_projections = owned
                layer.mlp.owned_projections = owned
        down_columns = any(
            layer.mlp.down_columns is not None for layer in self.model.layers
        )
        unprepared = _iris_unprepared(mapping, backend, group)
        heads_to_owners = any(
            layer.self_attn.owned_heads_to_owners for layer in self.model.layers
        )
        if heads_to_owners and unprepared is not None:
            # The flag would gather every output projection and refuse weight
            # updates while never running: refuse it instead.
            raise RuntimeError(_heads_refusal(f"Iris is not prepared: {unprepared}"))
        if (
            global_server_args_dict["prefill_collective_payload"] != "bf16"
            and unprepared is not None
        ):
            # The payload encodes only Iris owned-row collectives; refuse a
            # flag that would never apply.
            raise RuntimeError(_payload_refusal(f"Iris is not prepared: {unprepared}"))
        if unprepared is not None:
            if self.model.config.decode_monokernel:
                # The launches' mailbox scratch lives on the Iris heap that
                # this prepares: without it no layer could launch.
                raise RuntimeError(
                    f"--decode-monokernel: Muse Spark's Iris collectives are "
                    f"not prepared ({unprepared}), and the decode monokernels "
                    "need their heap. Serve without --decode-monokernel."
                )
            # Only the Iris intermediate exchange uses the column-split down
            # copy; free it before the KV cache is sized.
            for layer in self.model.layers:
                layer.mlp.down_columns = None
            return False
        from tokenspeed_kernel.ops.communication._iris.muse_spark import (
            prepare_muse_communication,
        )

        row_limit = muse_owned_rows_limit(
            global_server_args_dict["chunked_prefill_size"],
            global_server_args_dict["numerics"],
        )
        owned_rows = min(max_num_tokens, row_limit)
        capacity = owned_rows * self.config.hidden_size
        # Only TP8 can exchange packed intermediates past 8192 rows.
        # The BF16 layers still need route staging for the same rows.
        route_limit = (
            row_limit
            if mapping.moe.tp_size == 8 and down_columns
            else MUSE_OWNED_ROWS_MAX_TOKENS
        )
        owned_route_max_rows = (
            min(max_num_tokens, route_limit)
            if mapping.moe.tp_size > 1
            and mapping.moe.ep_size == 1
            and self.config.moe_hidden_size == 4096
            and self.config.num_experts_per_tok == 8
            else 0
        )
        intermediate_gather_max_rows = owned_route_max_rows if down_columns else 0
        state = self.model.iris_state
        if state is None:
            state = prepare_muse_communication(
                group=process_group_manager.get_device_process_group(group),
                rank_in_group=group.index(dist.get_rank()),
                staged_max_numel=min(capacity, (512 << 10) // torch.bfloat16.itemsize),
                producer_direct_max_numel=capacity,
                enable_lamport=True,
                owned_route_max_rows=owned_route_max_rows,
                intermediate_gather_max_rows=intermediate_gather_max_rows,
                int8_payloads=global_server_args_dict["prefill_collective_payload"]
                == "int8-block16",
                all_reduce=backend.iris.state(group, torch.bfloat16),
                device=torch.device(f"cuda:{torch.cuda.current_device()}"),
            )
            backend.iris.install(group, state.all_reduce)
            backend.iris.install_all_gather(group, state.gather)
            backend.iris.install_broadcast(group, state.broadcast)
            # Ordinary all-reduces on this group use Muse's prepared Lamport
            # mailboxes and pull: the token embedding's, the vision tower's
            # MLP and projection reductions when it runs at attention TP, and
            # a draft model's (DFlash2) per-layer reductions.
            backend.iris.install_ordinary_all_reduce(group, state.reduction)
            producer = state.all_reduce.producer.data
            scratch = state.all_reduce.producer_pull.scratch
            gather_output = state.gather.output
            payload_bytes = sum(
                buffer.numel() * buffer.element_size()
                for buffer in (state.payload_codes, state.payload_scales)
                if buffer is not None
            )
            logger.info(
                f"Muse Iris owned-row limit "
                f"{producer.numel() // self.config.hidden_size} token rows; per-rank "
                f"bytes: producer buffer {producer.numel() * producer.element_size()}, "
                f"pull scratch {scratch.numel() * scratch.element_size()}, gather "
                f"output {gather_output.numel() * gather_output.element_size()}, "
                f"int8-block16 payload {payload_bytes}"
            )
        elif (
            state.all_reduce.producer_direct_max_numel < capacity
            or state.owned_route_max_rows < owned_route_max_rows
            or state.intermediate_gather_max_rows < intermediate_gather_max_rows
        ):
            raise RuntimeError(
                "Muse communication was prepared below the requested capacity"
            )
        if (
            global_server_args_dict["prefill_collective_payload"] != "bf16"
            and state.payload_codes is None
        ):
            # Prepared Iris without the payload buffers: the owned-row layout
            # cannot serve these forwards (too few rows for its row boundary),
            # so the flag would never apply.
            raise RuntimeError(
                _payload_refusal(
                    f"no owned-row layout for forwards of up to {max_num_tokens} tokens"
                )
            )
        if heads_to_owners and not state.can_use_owned_rows(MUSE_OWNED_ROWS_MIN_TOKENS):
            # Prepared Iris whose owned-row layout serves no forward here (too
            # few rows for its row boundary): the all-to-all would never run.
            raise RuntimeError(
                _heads_refusal(
                    f"no owned-row layout for forwards of up to {max_num_tokens} tokens"
                )
            )
        if heads_to_owners:
            # Before the KV cache is sized: the owners' gate rows reuse it.
            state.prepare_owned_gate()
            if global_server_args_dict["prefill_collective_payload"] == "bf16":
                state.warmup_owner_head_gate(self.config.rms_norm_eps)
            gate = state.owned_gate
            logger.info(
                f"Muse owners' gate buffer for --owned-attention-output "
                f"all-to-all: {gate.numel() * gate.element_size()} bytes a rank"
            )
        self.model.iris_state = state
        # Startup might not reduce any payload in the two-shot pull's window.
        state.warmup_reduce_outputs()
        # The attention boundary's Lamport push changes peer order with the
        # row count, and capture may reach only one order; every layer shares
        # the boundary's norms' eps and center.
        post_norm = self.model.layers[0].post_attention_layernorm
        pre_norm = self.model.layers[0].pre_feedforward_layernorm
        state.warmup_symmetric_boundary(
            post_norm.weight,
            pre_norm.weight,
            post_norm.eps,
            post_norm.weight_offset,
            pre_norm.eps,
            pre_norm.weight_offset,
        )
        # Warm the TP4/TP8 column-sharded MLP boundary (intermediate and
        # last-layer forms) using post_feedforward_layernorm and the next
        # input_layernorm; post_attention_layernorm above has no weight.
        mlp_post_norm = self.model.layers[0].post_feedforward_layernorm
        next_input_norm = (
            self.model.layers[1].input_layernorm if len(self.model.layers) > 1 else None
        )
        if mlp_post_norm.weight is not None:
            state.warmup_moetail_boundary(
                mlp_post_norm.weight,
                None if next_input_norm is None else next_input_norm.weight,
                mlp_post_norm.eps,
                mlp_post_norm.weight_offset,
                0.0 if next_input_norm is None else next_input_norm.eps,
                0.0 if next_input_norm is None else next_input_norm.weight_offset,
            )
        # A short prefill takes a form of the one-shot routed sum that no warm
        # forward may reach; every layer shares the routed norm's eps and center.
        routed_norm = self.model.layers[0].mlp.post_expert_norm
        state.warmup_routed_lamport(
            routed_norm.weight, routed_norm.eps, routed_norm.weight_offset
        )
        # A gathered projection takes the column gather only past what its
        # fused paths serve (rows past _GATHER_MXFP4_MAX_ROWS when the
        # owned-row layout is not taken, such as a mixed round), which startup
        # warm forwards and capture may never reach.
        widths = set()
        for layer in self.model.layers:
            for projection in (layer.mlp.pre_expert_proj, layer.mlp.post_expert_proj):
                if (
                    isinstance(projection, _MuseGatheredLinear)
                    and projection.workspace is not None
                ):
                    widths.add(projection._local_weight().shape[0])
        for width in sorted(widths):
            state.gather.warmup(width)
        # The local-columns GEMM of a gathered projection (_project) selects
        # its kernel by row count, and some of those kernels compile their
        # row tiles only when a GEMM inside the warm-up scope meets the
        # weight; the startup warm forwards may never run one (an extend
        # past the fused paths' rows takes another layout). Two rows is the
        # fewest that take the GEMM rather than the one-row GEMV, so one
        # two-row GEMM a weight shape, inside the scope, compiles the tiles
        # those kernels warm for that weight.
        projection_shapes = set()
        for layer in self.model.layers:
            for projection in (layer.mlp.pre_expert_proj, layer.mlp.post_expert_proj):
                if (
                    not isinstance(projection, _MuseGatheredLinear)
                    or projection.workspace is None
                ):
                    continue
                weight = projection._local_weight()
                if tuple(weight.shape) in projection_shapes:
                    continue
                projection_shapes.add(tuple(weight.shape))
                projection.warm_local_gemm()
        # Each layer's router shares a launch with its pre-expert columns at
        # few rows (MuseSparkMoE's gather, RMSNorm and top-k path); compile
        # that launch for every row count it serves, once a weight shape.
        router_mm_shapes = set()
        packet_norm = None
        for layer in self.model.layers:
            mlp = layer.mlp
            projection = mlp.pre_expert_proj
            if (
                not isinstance(mlp, MuseSparkMoE)
                or not isinstance(projection, _MuseGatheredLinear)
                or projection.workspace is None
            ):
                continue
            if packet_norm is None:
                packet_norm = mlp._owned_packet_norm()
            weight = projection._local_weight()
            shape = (
                tuple(mlp.gate.weight.shape),
                tuple(weight.shape),
                mlp.expert_quant_kind,
            )
            if shape not in router_mm_shapes:
                router_mm_shapes.add(shape)
                mlp.gate.warm_with_mm(weight, projection.workspace.shape[0])
                if mlp.routes_in_parts():
                    norm = mlp.pre_expert_norm
                    state.warmup_route_and_quantize(
                        weight,
                        mlp.gate.prepared_weight,
                        mlp.gate.multiplier,
                        norm.weight,
                        norm.eps,
                        norm.weight_offset,
                        mlp.gate.e_score_correction_bias,
                        mlp.topk,
                        mlp.route_scale,
                    )
        for layer in self.model.layers:
            layer.iris_state = state
            layer.self_attn.iris_state = state
            layer.self_attn.qkv_proj.iris_state = state
            layer.mlp.iris_state = state
            for projection in (layer.mlp.pre_expert_proj, layer.mlp.post_expert_proj):
                if isinstance(projection, _MuseGatheredLinear):
                    projection.iris_state = state
        if (
            mapping.attn.tp_size == mapping.moe.ep_size == 4
            and mapping.moe.tp_size == 1
            and global_server_args_dict["disable_prefill_graph"]
            and global_server_args_dict["prefill_collective_payload"] == "bf16"
            and mapping.pp_size == 1
            and owned_rows == global_server_args_dict["chunked_prefill_size"]
            and owned_rows in (16384, 24576)
        ):
            _prepare_expert_return(self.model.layers, state, group, owned_rows)
        state.warmup_owned_rows(packet_norm=packet_norm)
        if state.can_skip_owned_exit_waits(MUSE_OWNED_ROWS_MIN_TOKENS):
            # Only decode layers in the owned-row window skip their exit
            # waits, and decode capture may not reach that window.
            layers = self.model.layers
            _warm_exit_free_boundaries(
                [
                    (layer.post_feedforward_layernorm, next_layer.input_layernorm)
                    for layer, next_layer in zip(layers, layers[1:])
                ],
                self.config.hidden_size,
                state.all_reduce.device,
            )
        if owned_route_max_rows:
            # Startup may never run a batch in the expert TP8 owner-side
            # window; every layer shares the routed norm's eps and center.
            norm = self.model.layers[0].mlp.post_expert_norm
            state.warmup_reduce_scatter_routed_rmsnorm_sum_all_gather(
                norm.weight, norm.eps, norm.weight_offset
            )
        if intermediate_gather_max_rows:
            mlps = [
                layer.mlp
                for layer in self.model.layers
                if layer.mlp.down_columns is not None
            ]
            # Each rank projects the output columns at its group position.
            assert all(mlp.tp_rank == state.all_reduce.rank_in_group for mlp in mlps)
            norm = mlps[0].post_expert_norm
            state.warmup_expert_intermediate_exchange(
                norm.weight, norm.eps, norm.weight_offset
            )
            # Every layer shares the expert shapes; warm the GEMMs once.
            warmup_moe_sorted_prefill(
                mlps[0].experts,
                mlps[0].down_columns.prepared,
                state.intermediate_gather_min_rows,
                intermediate_gather_max_rows,
            )
        if self.model.config.decode_monokernel:
            # The mailbox scratch lives on the same Iris heap.
            prepare_monokernel_state(
                self.model,
                process_group_manager.get_device_process_group(group),
                process_group_manager.get_process_group("gloo", group),
                group.index(dist.get_rank()),
            )
            self.model.bind_monokernel_boundaries()
        return True

    def __init__(
        self,
        config: MuseSparkConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None,
        is_multimodal_active: bool,
        mm_attention_backend: str | None,
    ) -> None:
        if mapping.pp_size > 1:
            raise ValueError(
                "Muse Spark builds every layer on each rank; pp_size must be 1"
            )
        super().__init__(
            config=config,
            mapping=mapping,
            quant_config=quant_config,
            prefix="",
            encoder_only=False,
        )
        self.is_multimodal_active = is_multimodal_active
        self._loaded_audio: set[str] = set()
        self.multimodal_embedder = (
            MultimodalEmbedder(encoder_mapping=mapping.vision)
            if is_multimodal_active
            else None
        )
        if not is_multimodal_active:
            self.vision_tower = None
            self.vision_projection = None
            self.audio_tower = None
            return

        self.vision_tower = MuseSparkVisionTower(
            raw_config=config.vision_config,
            out_hidden_size=config.out_hidden_size,
            projector_hidden_size=config.projector_hidden_size,
            mapping=mapping,
            prefix="vision_tower",
            mm_attention_backend=mm_attention_backend,
        )
        vision = mapping.vision
        self.vision_projection = RowParallelLinear(
            input_size=config.projector_hidden_size,
            output_size=config.hidden_size,
            bias=False,
            input_is_parallel=False,
            skip_bias_add=False,
            params_dtype=None,
            quant_config=None,
            prefix="vision_projection",
            tp_rank=vision.tp_rank,
            tp_size=vision.tp_size,
            tp_group=vision.tp_group,
            reduce_results=True,
        )
        self.audio_tower = MuseSparkAudioTower.from_config(
            config.audio_config, config.hidden_size
        )

    def get_vision_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        value = self.vision_tower(items)
        value, _ = self.vision_projection(value)
        return value

    def get_audio_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        """Encode the items' mono 24 kHz waveforms into concatenated decoder-width tokens."""
        weight = self.audio_tower.proj.weight
        waveforms = [
            item.feature.to(device=weight.device, dtype=weight.dtype) for item in items
        ]
        return self.audio_tower(waveforms)

    def get_multimodal_encoder_specs(self) -> dict[Modality, EncoderSpec]:
        specs: dict[Modality, EncoderSpec] = {}
        if self.audio_tower is not None:
            specs[Modality.AUDIO] = EncoderSpec(
                fn=self.get_audio_feature,
                deepstack=False,
                make_warmup_items=self.audio_tower.make_warmup_items,
            )
        if self.vision_tower is None:
            return specs
        for modality in (Modality.IMAGE, Modality.VIDEO):
            specs[modality] = EncoderSpec(
                fn=self.get_vision_feature,
                deepstack=False,
                make_warmup_items=partial(
                    self.vision_tower.make_warmup_items, modality
                ),
            )
        return specs

    @torch.no_grad()
    def multimodal_input_embeds(
        self,
        input_ids: torch.Tensor,
        ctx: ForwardContext,
        multimodal_context: MultimodalForwardContext | None,
    ) -> torch.Tensor | None:
        """Return the token embeddings merged with new encoder outputs, or None without any.

        The prefill graph lands the result in its static embedding buffer.
        """
        if multimodal_context is None or not multimodal_context.has_extend_inputs():
            return None
        if not self.is_multimodal_active:
            raise RuntimeError(
                "Muse Spark received multimodal inputs while its encoders are disabled"
            )
        if ctx.forward_mode.is_decode_or_idle():
            return None
        # No encoder spec is deepstack, so the embedder returns no model kwargs.
        input_embeds, _ = self.multimodal_embedder.apply(
            input_ids=input_ids,
            text_embedding=self.model.embed_tokens,
            ctx=multimodal_context,
            encoders=self.get_multimodal_encoder_specs(),
            multimodal_model=self,
        )
        return input_embeds

    def forward(
        self,
        ctx: ForwardContext,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        input_embeds = self.multimodal_input_embeds(
            input_ids, ctx, kwargs.pop("multimodal_context", None)
        )
        if input_embeds is not None:
            kwargs["input_embeds"] = input_embeds
        return super().forward(ctx, input_ids, positions, **kwargs)

    @classmethod
    def get_model_config_for_expert_location(
        cls, config: MuseSparkConfig
    ) -> ModelConfigForExpertLocation:
        """Describe the fixed contiguous expert layout of ``config`` to the runtime."""
        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers,
            num_logical_experts=config.num_local_experts,
            num_groups=None,
        )

    @classmethod
    def get_routed_expert_shape(cls, config: MuseSparkConfig) -> RoutedExpertShape:
        """Muse Spark's routed-expert shape, at its MoE-specific hidden and
        intermediate widths (``moe_hidden_size``, ``moe_intermediate_size``)."""
        return RoutedExpertShape(
            num_experts=config.num_local_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.moe_hidden_size,
            intermediate_size=config.moe_intermediate_size,
        )

    def get_input_embeddings(self) -> nn.Module:
        """The raw token embedding a block drafter borrows, before Muse's input norm."""
        return self.model.embed_tokens

    def resolve_logits_processor(self, config: MuseSparkConfig) -> LogitsProcessor:
        """The processor over the head's group.

        Under attention DP the head is replicated and read over the attention
        TP group, where DP sampling splits its rows, unless
        ``--lm-head-tp-size`` vocab-shards it over the LM-head group.
        """
        mapping = self.mapping
        dp_lm_head_tp = mapping.attn.has_dp and mapping.lm_head.has_tp
        head = mapping.lm_head if dp_lm_head_tp else mapping.attn
        return LogitsProcessor(
            config,
            skip_all_gather=mapping.attn.has_dp,
            do_argmax=False,
            logit_scale=config.output_multiplier,
            tp_rank=head.tp_rank,
            tp_size=head.tp_size,
            tp_group=head.tp_group,
            attn_tp_size=mapping.attn.tp_size,
            dp_lm_head_tp=dp_lm_head_tp,
        )

    def _log_dense_fp8_memory(self) -> None:
        """Log, once a rank, the QKV projection's FP8 window, how many layers
        hold its FP8 copy, and the persistent memory those copies take."""
        copies = [
            layer.self_attn.qkv_proj.dense_fp8
            for layer in self.model.layers
            if layer.self_attn.qkv_proj.dense_fp8.weight is not None
        ]
        total = sum(
            fp8.weight.numel() * fp8.weight.element_size()
            + fp8.scale.numel() * fp8.scale.element_size()
            for fp8 in copies
        )
        shape = list(copies[0].weight.shape) if copies else []
        logger.info(
            f"--dense-fp8-small-m qkv: FP8 GEMMs for qkv_proj {shape} at "
            f"{_DENSE_FP8_QKV_MIN_ROWS}-{_DENSE_FP8_MAX_ROWS} rows in {len(copies)} "
            f"of {len(self.model.layers)} layers; FP8 weight copies take "
            f"{total / 2**30:.2f} GiB on this rank"
        )

    def _warm_dense_fp8_boundaries(self) -> None:
        """Compile the MLP boundary's FP8-copy variant, which the next layer's
        QKV projection reads, before serving.

        Its compile key holds only the fixed norms and flags, so one call
        covers every row count. A mailbox branch never writes a copy, so its
        variants have none to warm.
        """
        layers = self.model.layers
        if not layers:
            return
        layer = layers[0]
        pre = layer.pre_feedforward_layernorm
        rows, width = _DENSE_FP8_QKV_MIN_ROWS, self.config.hidden_size
        # The post-attention norm is weightless; the pre-MLP one has a weight.
        device = pre.weight.device
        stream = torch.zeros((rows, width), dtype=torch.float32, device=device)
        branch = torch.zeros((rows, width), dtype=torch.bfloat16, device=device)
        if len(layers) > 1:
            post, nxt = layer.post_feedforward_layernorm, layers[1].input_layernorm
            post_norm_residual_pre_norm_bf16_fp8(
                stream,
                branch,
                post.weight,
                post.eps,
                post.weight_offset,
                *layer.post_feedforward_residual_gate._gate_coefficients(),
                nxt.weight,
                nxt.eps,
                nxt.weight_offset,
                pdl_enabled(),
                None,
                1,
            )

    @override
    def weight_update_rejection(self, *, distributed: bool) -> str | None:
        """Refuse an update that some copy of the weights could not follow.

        Admission asks before it flushes a cache or starts the update.
        """
        del distributed
        name = f"{type(self).__name__}: live weight updates are not supported"
        # The column-split down copy is laid out for its kernel once and keeps
        # no checkpoint layout, so it cannot take new weights.
        if any(layer.mlp.down_columns is not None for layer in self.model.layers):
            return (
                f"{name} while the expert down projections keep a column-split "
                "copy (MXFP4 experts at MoE TP8, EP1 on gfx950)"
            )
        if any(
            layer.self_attn.owned_output_proj is not None for layer in self.model.layers
        ):
            return (
                f"{name} with --owned-attention-output all-to-all's gathered "
                "output projections"
            )
        if self.model.config.decode_monokernel:
            # Captured graphs hold the addresses of the launches' packed
            # copies, the draft's tiled LM head among them.
            return (
                f"{name} with --decode-monokernel, whose launches read weights "
                "packed once after loading"
            )
        if global_server_args_dict["dense_fp8_small_m"] != "none":
            # Its FP8 weight copies are made once, after loading.
            return f"{name} with --dense-fp8-small-m"
        return None

    def begin_weight_update(self) -> None:
        # Direct callers skip admission: refuse before the first tensor is
        # written instead of failing partway through the update.
        reason = self.weight_update_rejection(distributed=False)
        if reason is not None:
            raise RuntimeError(reason)
        super().begin_weight_update()
        # The ranks agreed on the old weight aliases. Return to one pull
        # until communication preparation checks the replacement banks.
        for layer in self.model.layers:
            layer.mlp.expert_return = None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        params = dict(self.named_parameters())
        for name, loaded_weight in weights:
            if name.endswith((".self_attn.q_proj.weight", ".self_attn.k_proj.weight")):
                loaded_weight = restore_rotary_pairs(
                    loaded_weight, self.config.head_dim
                )
            per_expert = resolve_per_expert_tensor(name)
            if per_expert is not None:
                parameter_name, expert_id, half = per_expert
                moe = self.model.layers[_layer_id(parameter_name)].mlp
                local_expert = expert_id - moe.expert_start
                if not 0 <= local_expert < moe.experts_per_rank:
                    continue
                parameter = params.get(parameter_name)
                if parameter is None:
                    raise ValueError(f"checkpoint tensor '{name}' has no parameter")
                target = parameter.data[local_expert]
                if half is not None:
                    rows = target.shape[0] // 2
                    target = target.narrow(0, half * rows, rows)
                if moe.down_columns is not None and half is None:
                    moe.down_columns.load(
                        loaded_weight,
                        scale=not parameter_name.endswith(".w2_weight"),
                        expert=local_expert,
                    )
                loaded_weight = shard_expert_projection(
                    loaded_weight,
                    target,
                    moe.tp_rank,
                    moe.tp_size,
                    gate_up=half is not None,
                    fused_gate_up=False,
                )
                if target.shape != loaded_weight.shape:
                    raise ValueError(
                        f"checkpoint tensor '{name}' has shape "
                        f"{tuple(loaded_weight.shape)}; expected {tuple(target.shape)}"
                    )
                target.copy_(loaded_weight)
                continue
            parameter_name, shard_id = resolve_parameter_name(name)
            tower = parameter_name.split(".", maxsplit=1)[0]
            if tower in _MULTIMODAL_TOWERS and not self.is_multimodal_active:
                continue
            parameter = params.get(parameter_name)
            if parameter is None:
                raise ValueError(f"checkpoint tensor '{name}' has no parameter")
            if tower == "audio_tower":
                self._loaded_audio.add(parameter_name)
            if shard_id is not None:
                parameter.weight_loader(parameter, loaded_weight, shard_id)
                continue
            if ".mlp.experts." in parameter_name:
                moe = self.model.layers[_layer_id(parameter_name)].mlp
                if parameter_name.endswith("_input_scale"):
                    load_expert_input_scale(parameter, loaded_weight, moe.expert_start)
                    continue
                loaded_weight = loaded_weight.narrow(
                    0, moe.expert_start, moe.experts_per_rank
                )
                if parameter_name.endswith(("_weight", "_weight_scale")):
                    gate_up = ".w13_" in parameter_name
                    if moe.down_columns is not None and not gate_up:
                        moe.down_columns.load(
                            loaded_weight,
                            scale=not parameter_name.endswith("_weight"),
                            expert=None,
                        )
                    loaded_weight = shard_expert_projection(
                        loaded_weight,
                        parameter,
                        moe.tp_rank,
                        moe.tp_size,
                        gate_up=gate_up,
                        fused_gate_up=gate_up,
                    )
                default_weight_loader(parameter, loaded_weight)
                continue
            if parameter_name.endswith(".mlp.gate.weight"):
                loaded_weight = loaded_weight.T.contiguous()
            loader = getattr(parameter, "weight_loader", default_weight_loader)
            loader(parameter, loaded_weight)
        # Reloaded gates (weight updates) must reach the cached coefficients.
        for layer in self.model.layers:
            layer.refresh_residual_gates()

    def post_quant_warmup(self) -> None:
        """Validate loaded audio weights and warm bounded expert kernel families."""
        # A missing or partial tower would encode audio with random weights.
        if self.audio_tower is not None:
            audio_parameters = {
                name
                for name, _ in self.named_parameters()
                if name.startswith("audio_tower.")
            }
            if self._loaded_audio != audio_parameters:
                missing = sorted(audio_parameters - self._loaded_audio)
                raise ValueError(f"checkpoint is missing audio tensors: {missing[:5]}")
        for layer in self.model.layers:
            layer.self_attn.prepare_owned_output_weight()
        fp8_value = global_server_args_dict["dense_fp8_small_m"]
        if self.model.config.decode_monokernel and fp8_value != "none":
            # A launch projects in BF16, so it must not take rows the regular
            # path projects in FP8: refused before any copy is made.
            if MONOKERNEL_MAX_ROWS >= _DENSE_FP8_QKV_MIN_ROWS:
                raise ValueError(
                    f"decode monokernels take up to {MONOKERNEL_MAX_ROWS} "
                    f"rows, inside --dense-fp8-small-m {fp8_value}'s FP8 "
                    f"window, which starts at {_DENSE_FP8_QKV_MIN_ROWS} rows"
                )
        if fp8_value != "none":
            for layer in self.model.layers:
                layer.self_attn.qkv_proj.prepare_fp8_weight()
            self._warm_dense_fp8_boundaries()
            self._log_dense_fp8_memory()
        if self.model.config.decode_monokernel:
            if fp8_value != "none":
                logger.info(
                    f"--dense-fp8-small-m "
                    f"{global_server_args_dict['dense_fp8_small_m']} with decode "
                    f"monokernels: decode steps of 1-{MONOKERNEL_MAX_ROWS} rows "
                    "the monokernels take stay BF16; regular decode steps "
                    "take the FP8 QKV projection inside its row window"
                )
            enable_decode_monokernels(self.model)
        # The BF16 route kernels' warmup only compiles, so disable_autotune keeps it.
        mlps_to_warm = [
            layer.mlp
            for layer in self.model.layers
            if layer.mlp.experts.plan.get("warmup") is not None
            and not (
                global_server_args_dict["disable_autotune"]
                and layer.mlp.quantized_experts
            )
        ]
        if not mlps_to_warm:
            return
        # Match the global routing span reserved by execution/device.py.
        chunk = int(global_server_args_dict["chunked_prefill_size"])
        max_tokens = (
            chunk
            if chunk > 0
            else int(global_server_args_dict["max_prefill_tokens"])
            + int(global_server_args_dict["max_model_len"])
        )
        decode_rows = max(
            int(global_server_args_dict["max_cudagraph_capture_size"] or 0),
            int(global_server_args_dict["max_num_seqs"] or 0),
        )
        if global_server_args_dict["speculative_algorithm"]:
            decode_rows *= int(global_server_args_dict["speculative_num_draft_tokens"])
        max_tokens = max(max_tokens, decode_rows)
        for mlp in mlps_to_warm:
            experts = mlp.experts
            if not experts._weights_processed:
                raise RuntimeError("MoE weights must be processed before warmup")
            # Under attention DP, non-Petit layers gather every EP rank's rows,
            # padded to the largest count; Petit routes each rank's own rows.
            gathered = mlp.exchanges_rank_local_rows and not mlp.uses_petit
            moe_warmup(
                experts.plan,
                experts,
                max_num_tokens=max_tokens * (mlp.ep_size if gathered else 1),
            )


EntryClass = MuseSparkForConditionalGeneration

__all__ = [
    "MuseSparkForConditionalGeneration",
    "resolve_parameter_name",
    "restore_rotary_pairs",
]
