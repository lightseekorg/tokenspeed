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

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from tokenspeed_kernel.ops.attention.prologue import (
    KVCacheFormat,
    RopeStyle,
    Rotary,
    gqa_prologue,
)
from tokenspeed_kernel.ops.embedding import apply_k_rope as _apply_k_rope
from tokenspeed_kernel.ops.gemm import mm as kernel_mm
from tokenspeed_kernel.ops.gemm import plan_dense_gemm
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import KernelPlan
from tokenspeed_kernel.workspace import persistent_workspace_region
from torch import nn

from tokenspeed.runtime.configs.dflash_profile import (
    _is_dflash_mla_config,
    dflash_model_profile,
)
from tokenspeed.runtime.configs.model_profile import ModelProfile
from tokenspeed.runtime.distributed.comm_backend.registry import get_global_backend
from tokenspeed.runtime.distributed.comm_ops import (
    all_gather,
    prepare_all_reduce_fusion,
)
from tokenspeed.runtime.distributed.mapping import Mapping, MappingBase
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.layers.dense.unquant import UnquantizedLinearMethod
from tokenspeed.runtime.layers.layernorm import RMSNorm
from tokenspeed.runtime.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
from tokenspeed.runtime.layers.mlp import GatedMLP, gated_activation
from tokenspeed.runtime.layers.paged_attention import (
    PagedAttention,
    hf_sliding_window_to_window_left,
)
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.rotary_embedding import (
    Phi3LongRoPEScaledRotaryEmbedding,
    RopeScaling,
    RotaryEmbedding,
    deepseek_yarn_native_positions,
    get_rope,
)
from tokenspeed.runtime.model_loader.weight_utils import default_weight_loader
from tokenspeed.runtime.models.kimi_k3_comm import draft_all_reduce
from tokenspeed.runtime.models.target_capture import TargetCaptureConfigurator
from tokenspeed.runtime.models.utils import validate_attention_partition
from tokenspeed.runtime.utils import add_prefix
from tokenspeed.runtime.utils.device_stream import is_current_stream_capturing
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.server_args import spec_rope_positions
from tokenspeed.runtime.utils.spec_block_geometry import read_checkpoint_block_size

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.communication._iris.residual_rmsnorm import (
        LamportResidualRMSNorm,
    )

# Most rows one fused reduce + norm serves (16 requests of 8 block rows), the
# most the row-owned kernel keeps resident; larger draft forwards keep the
# unfused reduction.
_FUSED_REDUCE_NORM_MAX_ROWS = 128


def _draft_rope_cache_positions(
    rope_scaling: dict[str, Any] | None, target_context_len: int | None = None
) -> int | None:
    context = (
        target_context_len
        if target_context_len is not None
        else global_server_args_dict.get("max_model_len")
    )
    verify_width = global_server_args_dict.get("speculative_num_draft_tokens")
    if context is None or context <= 0 or verify_width is None or verify_width <= 0:
        return None
    native_rows = deepseek_yarn_native_positions(rope_scaling)
    if native_rows is None or native_rows < context:
        return None
    # Raw draft positions can extend past the last admitted token.
    positions = spec_rope_positions(context, verify_width)
    return positions if positions != native_rows else None


class DFlashAttention(nn.Module):
    # Optional dense K|V rows saved when qkv_proj.weight is packed (e.g. NZ).
    # Declared on the class so subclasses that bypass DFlashAttention.__init__
    # (such as MiniMaxM3DSparkAttention) still satisfy kv_proj_weight().
    _nd_kv_weight: torch.Tensor | None = None

    def __init__(
        self,
        config,
        mapping: Mapping,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.mapping = mapping
        self.hidden_size = int(config.hidden_size)
        self.tp_rank = self.mapping.attn.tp_rank
        self.tp_size = self.mapping.attn.tp_size
        self.total_num_heads = int(config.num_attention_heads)
        self.total_num_kv_heads = int(
            getattr(config, "num_key_value_heads", self.total_num_heads)
        )
        validate_attention_partition(
            self.total_num_heads,
            self.total_num_kv_heads,
            self.tp_size,
        )
        self.num_heads = self.total_num_heads // self.tp_size
        self.num_kv_heads = max(1, self.total_num_kv_heads // self.tp_size)
        self.head_dim = int(
            getattr(config, "head_dim", self.hidden_size // self.total_num_heads)
        )
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self._nd_kv_weight: torch.Tensor | None = None

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=bool(getattr(config, "attention_bias", False)),
            quant_config=quant_config,
            prefix=add_prefix("qkv_proj", prefix),
            tp_rank=self.mapping.attn.tp_rank,
            tp_size=self.mapping.attn.tp_size,
            tp_group=self.mapping.attn.tp_group,
        )
        # The context K|V write slices qkv_proj, which the layer's own plan does
        # not cover: plan it at construction when the draft is batch-invariant
        # (no post-load hook, which would make the draft refuse an in-place reload).
        self.kv_proj_plan: KernelPlan | None = None
        if global_server_args_dict["enable_draft_forward_batch_invariant"]:
            self.kv_proj_plan = plan_dense_gemm(
                mode="mm",
                input_size=self.hidden_size,
                output_size=2 * self.kv_size,
                dtype=self.qkv_proj.weight.dtype,
                batch_size=None,
                batch_invariant=True,
            )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=bool(getattr(config, "attention_bias", False)),
            quant_config=quant_config,
            prefix=add_prefix("o_proj", prefix),
            reduce_results=False,
            tp_rank=self.mapping.attn.tp_rank,
            tp_size=self.mapping.attn.tp_size,
            tp_group=self.mapping.attn.tp_group,
        )
        eps = float(getattr(config, "rms_norm_eps", 1e-6))
        self.q_norm = RMSNorm(self.head_dim, eps=eps)
        self.k_norm = RMSNorm(self.head_dim, eps=eps)
        rope_parameters = getattr(config, "rope_parameters", None)
        if rope_parameters is not None:
            rope_theta = float(rope_parameters["rope_theta"])
            rope_scaling = rope_parameters
        else:
            rope_theta = float(getattr(config, "rope_theta", 1000000))
            rope_scaling = getattr(config, "rope_scaling", None)
        target_context = getattr(config, "dflash_target_context_len", None)
        max_position = int(getattr(config, "max_position_embeddings", 32768))
        verify_width = global_server_args_dict.get("speculative_num_draft_tokens")
        if (
            target_context is not None
            and target_context <= max_position
            and verify_width
            and (
                rope_scaling is None
                or RopeScaling.type_from_dict(rope_scaling) == "default"
            )
        ):
            # Default RoPE has fixed frequencies. Extend the table for draft
            # queries past the last admitted position when serving to its limit.
            max_position = max(
                max_position, spec_rope_positions(target_context, verify_width)
            )
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=rope_theta,
            rope_scaling=rope_scaling,
            cache_position_count=_draft_rope_cache_positions(
                rope_scaling, target_context
            ),
        )

        sliding_window_size = _get_dflash_layer_sliding_window(config, layer_id)
        sliding_window_sink = _get_dflash_layer_window_sink(config, layer_id)
        self.attn = PagedAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            sliding_window_size=sliding_window_size,
            sliding_window_sink=sliding_window_sink,
            rotary_emb=self.rotary_emb,
            qk_norm=(self.q_norm, self.k_norm),
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        attn_output = self.attn(q, k, v, positions, ctx)
        if len(attn_output.size()) == 3:
            attn_output = attn_output.reshape(attn_output.shape[0], -1)
        output, _ = self.o_proj(attn_output)
        return output

    def kv_proj_weight(self) -> torch.Tensor:
        """Read the dense K|V rows saved before any QKV weight packing."""
        if self._nd_kv_weight is not None:
            return self._nd_kv_weight
        return self.qkv_proj.weight[self.q_size : self.q_size + 2 * self.kv_size]

    def kv_proj_only(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        qkv_proj = self.qkv_proj
        if isinstance(
            getattr(qkv_proj, "quant_method", None), UnquantizedLinearMethod
        ) and hasattr(qkv_proj, "weight"):
            kv_slice = slice(self.q_size, self.q_size + 2 * self.kv_size)
            weight = self.kv_proj_weight()
            bias = qkv_proj.bias[kv_slice] if qkv_proj.bias is not None else None
            if self.kv_proj_plan is not None:
                kv = kernel_mm(hidden_states, weight, bias=bias, plan=self.kv_proj_plan)
            else:
                kv = F.linear(hidden_states, weight, bias)
            k, v = kv.split([self.kv_size, self.kv_size], dim=-1)
            return k, v
        qkv, _ = qkv_proj(hidden_states)
        _, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        return k, v

    def apply_k_norm(self, k: torch.Tensor) -> torch.Tensor:
        k_shape = k.shape
        return self.k_norm(k.reshape(-1, self.head_dim)).view(k_shape)

    def apply_k_rope(self, positions: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        return _apply_k_rope(
            positions,
            k,
            self.head_dim,
            self.rotary_emb.cos_sin_cache,
            is_neox=self.rotary_emb.is_neox_style,
        )


def prepare_reduce_norm_fusion(mapping: Mapping, hidden_size: int) -> bool:
    """Arm the fused all-reduce + norm of a draft's layer boundaries.

    Collective: every rank arms the same groups in order, or declines alike,
    before cache sizing and graph capture.

    Args:
        mapping: The draft's parallel layout.
        hidden_size: Width of the rows the boundaries reduce.

    Returns:
        Whether both groups span several ranks and armed a workspace for
        ``comm_fusion_max_num_tokens`` rows.
    """
    cap = int(global_server_args_dict["comm_fusion_max_num_tokens"])
    groups = dict.fromkeys((mapping.dense.tp_group, mapping.attn.tp_group))
    return cap > 0 and all(
        len(group) > 1 and prepare_all_reduce_fusion(group, hidden_size, cap)
        for group in groups
    )


def reduce_norm(
    norm: RMSNorm,
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    ctx: ForwardContext,
    group: MappingBase,
    fused: LamportResidualRMSNorm | None,
    allreduce_fusion: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce a row-parallel partial over ``group``, then add-norm it.

    Only fusions prepared before graph capture run: ``fused``, the draft's
    reduce + norm, for the rows it holds, else the fused all-reduce + norm
    up to ``comm_fusion_max_num_tokens`` rows when ``allreduce_fusion``
    armed its workspace. Other forwards reduce through the draft all-reduce
    (the target's Lamport state when it covers the rows) and norm unfused.
    """
    if group.tp_size <= 1:
        return norm(hidden_states, residual)
    rows = hidden_states.shape[0]
    if fused is not None and 0 < rows <= fused.max_rows and norm.weight_offset == 0:
        from tokenspeed_kernel.ops.communication.iris import (
            iris_lamport_residual_rmsnorm,
        )

        return iris_lamport_residual_rmsnorm(
            fused, hidden_states, residual, norm.weight, norm.variance_epsilon
        )
    if (
        allreduce_fusion
        and ctx.input_num_tokens
        <= global_server_args_dict["comm_fusion_max_num_tokens"]
    ):
        hidden_states, residual, *_ = norm.forward_with_allreduce_fusion(
            group.tp_rank, group.tp_group, hidden_states, residual
        )
        return hidden_states, residual
    return norm(draft_all_reduce(hidden_states, group.tp_group), residual)


class DFlashDecoderLayer(nn.Module):
    """A block-draft layer.

    Subclasses swap its norms, attention or MLP through ``resolve_norm``,
    ``resolve_attn`` and ``resolve_mlp``.
    """

    def __init__(
        self,
        config,
        mapping: Mapping,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.mapping = mapping
        self.layer_id = layer_id
        self.quant_config = quant_config
        self.input_layernorm = self.resolve_norm()
        self.self_attn = self.resolve_attn(add_prefix("self_attn", prefix))
        self.post_attention_layernorm = self.resolve_norm()
        self.mlp = self.resolve_mlp(add_prefix("mlp", prefix))
        # The draft's prepared fusions, bound by the draft model.
        self.fused_reduce_norm: LamportResidualRMSNorm | None = None
        self.allreduce_fusion = False

    def resolve_norm(self) -> nn.Module:
        eps = float(getattr(self.config, "rms_norm_eps", 1e-6))
        return RMSNorm(int(self.config.hidden_size), eps=eps)

    def resolve_attn(self, prefix: str) -> nn.Module:
        return DFlashAttention(
            config=self.config,
            mapping=self.mapping,
            layer_id=self.layer_id,
            quant_config=self.quant_config,
            prefix=prefix,
        )

    def resolve_mlp(self, prefix: str) -> nn.Module:
        mapping = self.mapping
        return GatedMLP.tensor_parallel(
            hidden_size=int(self.config.hidden_size),
            intermediate_size=int(self.config.intermediate_size),
            activation=gated_activation(
                getattr(self.config, "hidden_act", "silu"), swiglu_limit=None
            ),
            tp_rank=mapping.dense.tp_rank,
            tp_size=mapping.dense.tp_size,
            tp_group=mapping.dense.tp_group,
            reduce_results=False,
            fusions=(),
            quant_config=self.quant_config,
            prefix=prefix,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if ctx.forward_mode.is_idle():
            hidden_states = self.mlp(hidden_states)
            return hidden_states, residual

        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = reduce_norm(
                self.input_layernorm,
                hidden_states,
                residual,
                ctx,
                self.mapping.dense,
                self.fused_reduce_norm,
                self.allreduce_fusion,
            )

        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            ctx=ctx,
        )

        hidden_states, residual = reduce_norm(
            self.post_attention_layernorm,
            hidden_states,
            residual,
            ctx,
            self.mapping.attn,
            self.fused_reduce_norm,
            self.allreduce_fusion,
        )
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


def _require_batch_invariant_draft(layer_cls, config, quant_config) -> None:
    """Stop the launch when ``--enable-draft-forward-batch-invariant`` names a
    draft it was not built and checked for: layers of the plain GQA draft layer
    class (not DFlash2's or another family's), all with a sliding window, and
    unquantized weights."""
    layer_types = get_dflash_layer_types(config)
    mla = _is_dflash_mla_config(config)
    windowed = layer_types is not None and all(
        layer_type == "sliding_attention" for layer_type in layer_types
    )
    if (
        layer_cls is not DFlashDecoderLayer
        or mla
        or not windowed
        or quant_config is not None
    ):
        raise ValueError(
            "--enable-draft-forward-batch-invariant supports only a DFLASH GQA "
            "draft with sliding-window layers and unquantized weights; got "
            f"layer class {layer_cls.__name__}, mla={mla}, "
            f"layer_types={layer_types}, quantized={quant_config is not None}"
        )


class DFlashDraftModel(nn.Module, TargetCaptureConfigurator):
    decoder_layer_cls = DFlashDecoderLayer

    @classmethod
    def model_profile(cls, hf_config) -> ModelProfile:
        return dflash_model_profile(hf_config)

    def _checkpoint_capture_field(self, name: str):
        """A capture field from ``dflash_config``, else the top-level config."""
        nested = getattr(self.config, "dflash_config", {}) or {}
        return nested.get(name) or getattr(self.config, name, None)

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        """Target layers whose hidden states this checkpoint was trained on."""
        layer_ids = self._checkpoint_capture_field("target_layer_ids")
        if not layer_ids:
            raise ValueError(
                "DFLASH draft config must define dflash_config.target_layer_ids."
            )
        return tuple(int(layer_id) for layer_id in layer_ids)

    @property
    def aux_hidden_stream(self) -> str:
        """Which target residual stream the taps read; ``prefix`` by default."""
        return str(
            self._checkpoint_capture_field("aux_hidden_stream") or "prefix"
        ).lower()

    def configure_target(self, target_model, target_config) -> None:
        """Install the capture inputs expected by this block-draft checkpoint."""
        del target_config
        layer_ids = self.target_layer_ids
        stream = self.aux_hidden_stream
        if not hasattr(target_model, "set_dflash_layers_to_capture"):
            raise ValueError(
                "DFLASH requires the target model to support set_dflash_layers_to_capture."
            )
        stream_setter = getattr(target_model, "set_dflash_aux_hidden_stream", None)
        if stream_setter is None and stream != "prefix":
            raise ValueError(
                f"The draft asks for the {stream!r} target hidden stream but "
                f"{type(target_model).__name__} does not implement "
                "set_dflash_aux_hidden_stream, so it can only supply 'prefix'."
            )
        target_model.set_dflash_layers_to_capture(list(layer_ids))
        if stream_setter is not None:
            stream_setter(stream)

    def __init__(
        self,
        config,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        if global_server_args_dict["enable_draft_forward_batch_invariant"]:
            _require_batch_invariant_draft(self.decoder_layer_cls, config, quant_config)
        # Under attention DP, a rank whose DP group holds no request skips the
        # draft, so the MLP is replicated (Mapping.replicated_for_draft) to
        # leave its peers no dense collective to wait on. At attention DP 1
        # every rank runs the draft and the MLP keeps the target's TP shard.
        self.mapping = (
            mapping.replicated_for_draft() if mapping.attn.dp_size > 1 else mapping
        )
        eps = float(getattr(config, "rms_norm_eps", 1e-6))
        self.layers = nn.ModuleList(
            [
                self.decoder_layer_cls(
                    config=config,
                    mapping=self.mapping,
                    layer_id=i,
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{i}", prefix),
                )
                for i in range(int(config.num_hidden_layers))
            ]
        )
        # The executor checks the physical context against the table the layers built.
        self.rope_positions: int | None = min(
            (
                module.position_capacity
                for module in self.layers.modules()
                if isinstance(
                    module, (RotaryEmbedding, Phi3LongRoPEScaledRotaryEmbedding)
                )
            ),
            default=None,
        )
        self.norm = RMSNorm(int(config.hidden_size), eps=eps)
        # The draft's prepared fusions (prepare_communication_runtime).
        self.fused_reduce_norm: LamportResidualRMSNorm | None = None
        self.allreduce_fusion = False
        self.context_kv_weight: torch.Tensor | None = None
        self.context_kv_bias: torch.Tensor | None = None
        self.context_kv_plan: KernelPlan | None = None
        target_layer_ids = (getattr(config, "dflash_config", {}) or {}).get(
            "target_layer_ids"
        ) or (getattr(config, "target_layer_ids", None) or [])
        self.num_context_features = len(target_layer_ids)
        # Each attention-TP rank holds the fc rows of its own output columns,
        # so a projection reads 1/TP of the weight; gathering the columns
        # completes the rows the draft's attention reads.
        self.fc = ColumnParallelLinear(
            self.num_context_features * int(config.hidden_size),
            int(config.hidden_size),
            bias=False,
            gather_output=False,
            prefix=add_prefix("fc", prefix),
            tp_rank=mapping.attn.tp_rank,
            tp_size=mapping.attn.tp_size,
            tp_group=mapping.attn.tp_group,
        )
        self.hidden_norm = RMSNorm(int(config.hidden_size), eps=eps)
        # Name the DFlash drafter reads off the draft model.
        self.block_size = read_checkpoint_block_size(config)
        self._residual_buffer: torch.Tensor | None = None
        # A checkpoint that ships its own embedding table can carry a trained
        # mask-token row that differs from the target's (the target never
        # trains that reserved token). load_weights keeps only that row; the
        # other rows come from the shared target embedding.
        mask_token_id = (getattr(config, "dflash_config", {}) or {}).get(
            "mask_token_id", getattr(config, "mask_token_id", None)
        )
        self.mask_token_id: int | None = (
            None if mask_token_id is None else int(mask_token_id)
        )
        self.register_buffer(
            "mask_embedding",
            torch.zeros(int(config.hidden_size)),
            persistent=False,
        )
        self.has_own_mask_embedding = False

    def own_mask_embedding(self) -> torch.Tensor | None:
        """The checkpoint's own mask-token embedding, if it ships one."""
        return self.mask_embedding if self.has_own_mask_embedding else None

    def project_target_hidden(self, target_hidden: torch.Tensor) -> torch.Tensor:
        """Project the concatenated target taps to normalized context rows.

        Gathers ``fc``'s output columns over the attention TP group, so call
        it in stream order with the group's other collectives.

        Args:
            target_hidden: ``[num_tokens, context_in_features]`` taps,
                identical on every rank of the group.

        Returns:
            The ``[num_tokens, hidden]`` context rows.
        """
        columns = self.fc(target_hidden)[0]
        # Every rank holds the same rows, so skipping an empty gather is
        # uniform across the group.
        if self.fc.tp_size > 1 and columns.shape[0] > 0:
            columns = all_gather(columns, self.fc.tp_group, dim=-1)
        return self.hidden_norm(columns)

    # ------------------------------------------------------------------
    # Context-injection contract
    #
    # The drafter is attention-shape agnostic: it projects the captured target
    # hidden states and hands them to the draft model, which knows how its own
    # KV is laid out. An MLA draft writes one latent row per token; this GQA
    # draft writes separate K and V.
    # ------------------------------------------------------------------

    @property
    def context_in_features(self) -> int:
        return int(self.fc.input_size)

    @property
    def context_dtype(self) -> torch.dtype:
        return self.fc.weight.dtype

    def write_context_kv(
        self,
        ctx_hidden: torch.Tensor,
        positions: torch.Tensor,
        cache_locs: torch.Tensor,
        token_to_kv_pool,
        *,
        attn_backend,
    ) -> None:
        projected = None
        if self.context_kv_plan is not None:
            assert self.context_kv_weight is not None
            projected = kernel_mm(
                ctx_hidden,
                self.context_kv_weight,
                bias=self.context_kv_bias,
                plan=self.context_kv_plan,
            )
        offset = 0
        for layer in self.layers:
            attn = layer.self_attn
            if projected is None:
                k, v = attn.kv_proj_only(ctx_hidden)
            else:
                width = 2 * attn.kv_size
                k, v = projected[:, offset : offset + width].split(attn.kv_size, dim=-1)
                offset += width
            k = attn.apply_k_norm(k)
            try:
                target = token_to_kv_pool.kv_write_target(
                    attn.attn.layer_id, cache_locs, None
                )
            except NotImplementedError:
                # Pools without a prologue target retain their scatter implementation.
                target = None
            if (
                target is not None
                and target.format is KVCacheFormat.NATIVE
                and target.k_cache.dtype == k.dtype
            ):
                gqa_prologue(
                    k.new_empty((k.shape[0], 0)),
                    k,
                    v,
                    norm=None,
                    # Match apply_k_rope: use raw cache positions, including for
                    # RoPE subclasses; as_rotary may remap them and change bits.
                    rotary=Rotary(
                        attn.rotary_emb.cos_sin_cache,
                        positions,
                        (
                            RopeStyle.NEOX
                            if attn.rotary_emb.is_neox_style
                            else RopeStyle.GPTJ
                        ),
                        None,
                    ),
                    cache=target,
                    query_dtype=k.dtype,
                    return_kv=False,
                    solution=None,
                    override=None,
                )
            else:
                # Cache conversion must keep the separate RoPE rounding first.
                k = attn.apply_k_rope(positions, k)
                k = k.view(-1, attn.num_kv_heads, attn.head_dim)
                v = v.view(-1, attn.num_kv_heads, attn.head_dim)
                token_to_kv_pool.set_kv_buffer(attn.attn, cache_locs, k, v)

    def _refresh_context_kv_projection(
        self, weight: torch.Tensor | None, bias: torch.Tensor | None
    ) -> None:
        """Refresh derived weights in place; captured graphs retain their addresses."""
        if weight is None:
            return
        offset = 0
        for layer in self.layers:
            attn = layer.self_attn
            width = 2 * attn.kv_size
            source = slice(attn.q_size, attn.q_size + width)
            weight[offset : offset + width].copy_(attn.kv_proj_weight())
            if bias is not None:
                bias[offset : offset + width].copy_(attn.qkv_proj.bias[source])
            offset += width

    def _prepare_context_kv_projection(self) -> bool:
        """Plan one shared-input GEMM before its retained weights enter the KV budget."""
        if self.context_kv_weight is not None:
            return True
        # Combining output columns preserves the GEMM bits only with the
        # batch-invariant projection plan used by the per-layer reference.
        if not self.layers or any(
            type(layer.self_attn) is not DFlashAttention
            or layer.self_attn.kv_proj_plan is None
            or not isinstance(
                layer.self_attn.qkv_proj.quant_method, UnquantizedLinearMethod
            )
            for layer in self.layers
        ):
            return False
        first = self.layers[0].self_attn
        has_bias = first.qkv_proj.bias is not None
        if any(
            (layer.self_attn.qkv_proj.bias is not None) != has_bias
            or layer.self_attn.qkv_proj.weight.dtype != first.qkv_proj.weight.dtype
            for layer in self.layers
        ):
            return False
        width = sum(2 * layer.self_attn.kv_size for layer in self.layers)
        plan = plan_dense_gemm(
            mode="mm",
            input_size=self.hidden_norm.weight.numel(),
            output_size=width,
            dtype=first.qkv_proj.weight.dtype,
            batch_size=None,
            batch_invariant=True,
        )
        with persistent_workspace_region():
            weight = first.qkv_proj.weight.new_empty(
                (width, self.hidden_norm.weight.numel())
            )
            bias = first.qkv_proj.bias.new_empty(width) if has_bias else None
            self._refresh_context_kv_projection(weight, bias)
        self.context_kv_weight = weight
        self.context_kv_bias = bias
        self.context_kv_plan = plan
        return True

    def _acquire_residual_buffer(self, template: torch.Tensor) -> torch.Tensor:
        """Return an uninitialized static residual slice matching ``template``.

        The layers accumulate into this workspace for a single forward only.
        Growing it during device graph capture would hand a later graph memory
        owned by an earlier graph's private pool, so capture allocates instead
        of resizing.
        """
        buffer = self._residual_buffer
        rows = int(template.shape[0])
        if (
            buffer is None
            or buffer.shape[0] < rows
            or buffer.shape[1:] != template.shape[1:]
            or buffer.dtype != template.dtype
            or buffer.device != template.device
        ):
            if is_current_stream_capturing(template.device):
                return torch.empty_like(template)
            with persistent_workspace_region():
                self._residual_buffer = torch.empty_like(template)
            return self._residual_buffer
        return buffer[:rows]

    def borrow_residual_buffer(self, template: torch.Tensor) -> torch.Tensor:
        """Borrow the static residual slice matching ``template`` for fused zeroing."""
        return self._acquire_residual_buffer(template)

    def ensure_residual_buffer(
        self,
        rows: int,
        hidden_size: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> torch.Tensor | None:
        """Return a static residual buffer slice sized for ``[rows, hidden_size]`` without allocating inside graphs."""
        buffer = self._residual_buffer
        target_shape = (int(rows), int(hidden_size))
        if (
            buffer is None
            or buffer.shape[0] < target_shape[0]
            or buffer.shape[1:] != target_shape[1:]
            or buffer.dtype != dtype
            or str(buffer.device) != str(device)
        ):
            if is_current_stream_capturing(device):
                return None
            with persistent_workspace_region():
                self._residual_buffer = torch.empty(
                    target_shape, dtype=dtype, device=device
                )
            return self._residual_buffer
        return buffer[: target_shape[0]]

    def _zeroed_residual(self, template: torch.Tensor) -> torch.Tensor:
        """The residual stream the layers accumulate into, cleared in place."""
        residual = self._acquire_residual_buffer(template)
        residual.zero_()
        return residual

    @torch.no_grad()
    def forward(
        self,
        ctx: ForwardContext,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_lengths: torch.Tensor | None = None,
        input_embeds: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        **kwargs,
    ) -> LogitsProcessorOutput:
        if input_embeds is None:
            if not ctx.forward_mode.is_idle():
                raise ValueError("DFlashDraftModel requires input_embeds.")
            hidden_states = self.fc.weight.new_empty((0, int(self.config.hidden_size)))
            residual = None
        else:
            # The shared target embedding can be FP32 (Ergo) while the draft
            # decoder and its residual stream use BF16.
            hidden_states = input_embeds.to(self.norm.weight.dtype)
            if residual is None:
                residual = self._zeroed_residual(hidden_states)
            elif (
                residual.shape != hidden_states.shape
                or residual.dtype != hidden_states.dtype
                or residual.device != hidden_states.device
            ):
                raise ValueError(
                    "DFlashDraftModel external residual must match the draft "
                    "hidden states in shape, dtype, and device."
                )

        hidden_states = self.run_decoder(positions, hidden_states, residual, ctx)

        return LogitsProcessorOutput(
            next_token_logits=None, hidden_states=hidden_states
        )

    def run_decoder(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        ctx: ForwardContext,
    ) -> torch.Tensor:
        """Run the decoder layers, then the final norm; returns its output."""
        for layer in self.layers:
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                ctx=ctx,
                residual=residual,
            )
        return self.final_norm(hidden_states, residual, ctx)

    def final_norm(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        ctx: ForwardContext,
    ) -> torch.Tensor:
        """Reduce the last layer's MLP partial over the dense group, then norm.

        The layers build their MLP with ``reduce_results=False``; each layer's
        partial is reduced by the next layer's input norm, so the last one is
        reduced here the way the layers' input norm is. Over a dense group of
        one rank the reduce is a no-op.
        """
        if residual is None:
            return self.norm(hidden_states)
        hidden_states, _ = reduce_norm(
            self.norm,
            hidden_states,
            residual,
            ctx,
            self.mapping.dense,
            self.fused_reduce_norm,
            self.allreduce_fusion,
        )
        return hidden_states

    def prepare_communication_runtime(self, max_num_tokens: int) -> bool:
        """Prepare context projection weights and draft layer-boundary fusions
        before cache sizing and graph capture.

        Args:
            max_num_tokens: Most rows a forward carries.

        Returns:
            Whether the draft prepared anything.
        """
        prepared = self._prepare_context_kv_projection()
        prepared = self._prepare_fused_reduce_norm(max_num_tokens) or prepared
        self.allreduce_fusion = prepare_reduce_norm_fusion(
            self.mapping, int(self.config.hidden_size)
        )
        for layer in self.layers:
            layer.allreduce_fusion = self.allreduce_fusion
        return prepared or self.allreduce_fusion

    def _prepare_fused_reduce_norm(self, max_num_tokens: int) -> bool:
        """Prepare the fused reduce + norm of the draft's layer boundaries.

        Collective: every rank prepares or declines alike, before cache
        sizing and graph capture. Taken on gfx950 at TP4/TP8 for a BF16 draft
        when the attention and dense groups are one group whose performance
        route is Iris and whose all-reduce is already prepared (the
        target's): the mailboxes come out of the headroom of the heap that
        preparation sized, and an allocation past
        it raises on every rank alike.

        Args:
            max_num_tokens: Most rows a forward carries; unused, the fused
                path serves at most ``_FUSED_REDUCE_NORM_MAX_ROWS``.

        Returns:
            Whether the draft prepared anything.
        """
        del max_num_tokens
        if self.fused_reduce_norm is not None:
            return True
        # Iris needs Gluon at import time, before its support check can run.
        if not current_platform().is_cdna4:
            return False

        from tokenspeed_kernel.ops.communication.iris import (
            iris_lamport_residual_rmsnorm_supported,
            prepare_iris_lamport_residual_rmsnorm,
        )

        from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend

        mapping = self.mapping
        group = mapping.attn.tp_group
        backend = get_global_backend()
        hidden_size = int(self.config.hidden_size)
        # The kernel's predicate decides the device, group size and width.
        if (
            not iris_lamport_residual_rmsnorm_supported(
                mapping.attn.tp_size, hidden_size, torch.bfloat16
            )
            or mapping.dense.tp_group != group
            or self.fc.weight.dtype != torch.bfloat16
            or not isinstance(backend, AutoBackend)
            or not backend.can_prepare_all_reduce_buffers(group, torch.bfloat16)
        ):
            return False
        all_reduce_state = backend.iris.state(group, torch.bfloat16)
        if all_reduce_state is None:
            return False
        self.fused_reduce_norm = prepare_iris_lamport_residual_rmsnorm(
            all_reduce_state, _FUSED_REDUCE_NORM_MAX_ROWS, hidden_size
        )
        for layer in self.layers:
            layer.fused_reduce_norm = self.fused_reduce_norm
        return True

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]
        params_dict = dict(self.named_parameters())

        def resolve_name(name: str) -> str | None:
            if name in params_dict:
                return name
            if name.startswith("model.") and name[len("model.") :] in params_dict:
                return name[len("model.") :]
            return None

        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if name in ("embed_tokens.weight", "model.embed_tokens.weight"):
                if self.mask_token_id is not None:
                    self.mask_embedding.copy_(loaded_weight[self.mask_token_id])
                    self.has_own_mask_embedding = True
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if f".{weight_name}." not in name:
                    continue
                resolved = resolve_name(name.replace(weight_name, param_name))
                if resolved is None:
                    continue
                param = params_dict[resolved]
                param.weight_loader(param, loaded_weight, shard_id)
                break
            else:
                resolved = resolve_name(name)
                if resolved is None:
                    continue
                param = params_dict[resolved]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
        self._refresh_context_kv_projection(
            self.context_kv_weight, self.context_kv_bias
        )


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _get_text_config(config: Any) -> Any:
    if config is None:
        return None
    if isinstance(config, dict):
        return config.get("text_config", config)
    text_config = getattr(config, "text_config", None)
    if text_config is not None:
        return text_config
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        try:
            resolved = get_text_config()
            if resolved is not None:
                return resolved
        except TypeError:
            pass
    return config


def get_dflash_layer_types(config: Any) -> Sequence[str] | None:
    text_config = _get_text_config(config)
    layer_types = _cfg_get(text_config, "layer_types", _cfg_get(config, "layer_types"))
    if layer_types is None:
        return None
    if isinstance(layer_types, str) or not isinstance(layer_types, Sequence):
        raise ValueError(
            "DFLASH config.layer_types must be a sequence of attention type strings."
        )
    return layer_types


def get_dflash_attention_sliding_window_size(config: Any) -> int | None:
    """The window a ``sliding_attention`` draft layer attends over, or None.

    The window is the mask's extent; a checkpoint's ``sliding_window_sink``
    (retain the first N tokens outside the window) is applied separately, see
    :func:`get_dflash_attention_window_sink`. The MHA backend's ``sinks`` is a
    different thing (gpt-oss's learnable per-head logit bias, a weight a
    DFlash checkpoint does not carry).
    """
    layer_types = get_dflash_layer_types(config)
    if layer_types is None or "sliding_attention" not in layer_types:
        return None

    text_config = _get_text_config(config)
    sliding_window = _cfg_get(
        text_config, "sliding_window", _cfg_get(config, "sliding_window")
    )
    if sliding_window is None:
        raise ValueError(
            "DFLASH sliding_attention layers require config.sliding_window."
        )

    return hf_sliding_window_to_window_left(sliding_window)


def get_dflash_attention_window_sink(config: Any) -> int:
    """Leading tokens a ``sliding_attention`` draft layer keeps outside its
    window (``sliding_window_sink``), or 0.

    The trainer's own implementation ships this as ``context_sink_size`` inside
    ``dflash_config`` and the exports repeat it at the top level; read both.
    Returns 0 when the draft has no windowed layer, where a sink would name
    rows the mask already keeps.
    """
    layer_types = get_dflash_layer_types(config)
    if layer_types is None or "sliding_attention" not in layer_types:
        return 0

    text_config = _get_text_config(config)
    dflash_config = getattr(config, "dflash_config", None) or {}
    sink = _cfg_get(
        text_config,
        "sliding_window_sink",
        _cfg_get(config, "sliding_window_sink"),
    )
    if sink is None and isinstance(dflash_config, dict):
        sink = dflash_config.get("context_sink_size")
    if sink is None:
        return 0
    return int(sink)


def get_dflash_window_tokens(config: Any, num_layers: int) -> int | None:
    """The tokens a draft whose ``num_layers`` layers all slide reads: its
    window and the row reading it.

    None when a layer reads the whole history, the window keeps a sink, or
    ``layer_types`` does not label every layer: such a draft needs its full
    history kept.
    """
    layer_types = get_dflash_layer_types(config)
    if (
        not layer_types
        or len(layer_types) != num_layers
        or any(layer_type != "sliding_attention" for layer_type in layer_types)
        or get_dflash_attention_window_sink(config)
    ):
        return None
    return get_dflash_attention_sliding_window_size(config) + 1


def _get_dflash_layer_sliding_window(config, layer_id: int) -> int:
    layer_types = get_dflash_layer_types(config)
    if layer_types is None:
        return -1
    if layer_id >= len(layer_types):
        raise ValueError(
            "DFLASH config.layer_types must contain one entry per draft layer. "
            f"Got {len(layer_types)} entries, layer_id={layer_id}."
        )

    layer_type = layer_types[layer_id]
    if layer_type == "full_attention":
        return -1
    if layer_type == "sliding_attention":
        sliding_window_size = get_dflash_attention_sliding_window_size(config)
        assert sliding_window_size is not None
        return sliding_window_size
    raise ValueError(
        "Unsupported DFLASH draft layer type. "
        f"layer_types[{layer_id}]={layer_type!r}."
    )


def _get_dflash_layer_window_sink(config, layer_id: int) -> int:
    """This layer's window sink: 0 unless the layer is windowed."""
    layer_types = get_dflash_layer_types(config)
    if layer_types is None:
        return 0
    if layer_id >= len(layer_types):
        raise ValueError(
            "DFLASH config.layer_types must contain one entry per draft layer. "
            f"Got {len(layer_types)} entries, layer_id={layer_id}."
        )
    if layer_types[layer_id] != "sliding_attention":
        return 0
    return get_dflash_attention_window_sink(config)


EntryClass = [DFlashDraftModel]
