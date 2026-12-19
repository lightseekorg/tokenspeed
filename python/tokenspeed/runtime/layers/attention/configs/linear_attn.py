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

"""Linear-attention (KDA / GDN) boot-time configuration.

``LinearAttnConfig`` is the linear-attention component: registered per
architecture (``registry._LINEAR_ATTN_CLS``), built through the same
``generate()`` protocol as the softmax families, and carried in
``AttnConfig.components``. Models without linear-attention layers simply
have no such component.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch

from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.layers.attention.configs.base import AttnComponentSpec
from tokenspeed.runtime.utils.server_args import (
    FLASHINFER_GDN_VERIFY_BACKENDS,
    ServerArgs,
)

# The narrowest width a batched draft-tree verify packs (EAGLE-Harness
# ``_BATCH_MIN_VERIFY_WIDTH``); narrower widths run padded to it.
PACKED_TREE_VERIFY_MIN_NODES = 4


def packed_tree_verify(server_args: ServerArgs) -> bool:
    """Whether a batch's draft-tree verify may run packed at narrower widths:
    EAGLE-Harness trees other than ``chain_intensity``, without attention DP
    (see ``EagleHarness.decode_graph_query_capacities``), on a server with a
    decode graph of more than one request. Only a decode graph's replay
    narrows (``prepare_decode_graph_token_layout``): ``--enforce-eager``
    captures none, and a batch above the capture ladder runs eagerly. Other
    draft trees (EAGLE3/MTP with ``topk > 1``) always verify the full window."""
    if not (
        server_args.eagle_harness
        and server_args.speculative_compute_intensity != "chain_intensity"
        and not server_args.mapping.has_attn_dp
        and not server_args.enforce_eager
    ):
        return False
    from tokenspeed.runtime.execution.forward_step import (
        DecodeLadderArgs,
        get_batch_sizes_to_capture,
    )

    ladder = get_batch_sizes_to_capture(
        DecodeLadderArgs(
            cudagraph_capture_sizes=server_args.cudagraph_capture_sizes,
            max_num_seqs=server_args.max_num_seqs,
            data_parallel_size=server_args.mapping.attn.dp_size,
            disable_cuda_graph_padding=server_args.disable_cuda_graph_padding,
            max_cudagraph_capture_size=server_args.max_cudagraph_capture_size,
        )
    )
    return ladder[-1] > 1


def tree_node_state_nodes(
    num_nodes: int,
    packed_verify: bool,
    *,
    state_dtype: torch.dtype,
    q_dtype: torch.dtype,
) -> int:
    """Node states per request a ReplaySSM draft tree of ``num_nodes`` nodes
    with ``q_dtype`` q/k over a ``state_dtype`` state keeps: the widest of its
    full and packed verify widths that verifies step by step
    (``gdn_tree_verify_needs_node_states``), 0 if none does. Packed widths
    count only with ``packed_verify`` (``packed_tree_verify`` and more than one
    request per batch) and on platforms without device-side graph launch,
    which verify the full window only."""
    from tokenspeed_kernel.ops.attention.gdn import gdn_tree_verify_needs_node_states
    from tokenspeed_kernel.ops.sampling.eagle_harness import (
        eagle_harness_device_chain_available,
    )

    dtypes = dict(state_dtype=state_dtype, q_dtype=q_dtype)
    if gdn_tree_verify_needs_node_states(num_nodes, **dtypes):
        return num_nodes
    if (
        packed_verify
        and num_nodes > PACKED_TREE_VERIFY_MIN_NODES
        and gdn_tree_verify_needs_node_states(PACKED_TREE_VERIFY_MIN_NODES, **dtypes)
        and not eagle_harness_device_chain_available()
    ):
        return PACKED_TREE_VERIFY_MIN_NODES
    return 0


@dataclass(kw_only=True)
class LinearAttnConfig(AttnComponentSpec):
    """Boot-constant facts about a model's linear-attention layers.

    Field names are unified across the two in-tree families:

    * Kimi-K3 KDA — ``linear_attn_config`` dict: symmetric heads/dims
      (``num_heads``/``head_dim`` for both k and v).
    * Qwen3.5 GDN — flat ``linear_*`` fields: asymmetric key/value heads.

    ``tp_size`` is the linear-attention TP width distilled from
    ``mapping.linear_attn`` (the same copy-a-scalar convention as
    ``SoftmaxAttnConfig.attn_tp_size``).
    """

    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    conv_kernel_size: int
    # Number of Householder delta updates per real token (1 for GDN/KDA, 3 for
    # NemoChonk GDP). Explicit with no default: changes conv width and math.
    num_householder: int
    # Optional minimum log-decay clamp (e.g. -20.0 on NemoChonk Flash, None on
    # Nano and GDN/KDA). Explicit with no default: changes decay math.
    decay_lower_bound: float | None
    # 0-based global indices of the linear-attention layers. Non-empty by
    # construction: a model without linear layers gets no LinearAttnConfig.
    layer_ids: tuple[int, ...]
    tp_size: int
    # Whether verify replays the SSM state instead of checkpoint-restoring.
    # Resolved by the GDN cache recipe after checking the engine option,
    # verify width, device, and registered kernel support.
    replay_ssm: bool = False
    # Draft-tree verify windows (topk > 1); a ReplaySSM tree keeps node states in one shared workspace.
    draft_tree: bool = False
    # Whether a batch's tree verify may run packed at narrower widths
    # (``packed_tree_verify``); resolved only where a node-state workspace exists.
    packed_tree_verify: bool = False
    # Explicit records per history slot and layer, including the verify window.
    # None lets the backend use its default replay behavior.
    history_capacity: int | None = None
    gdn_verify_backend: str = "triton"
    # Whether that workspace exists: Mamba2 rebuilds a branch's state by replaying its ancestors instead.
    tree_node_state_workspace: ClassVar[bool] = True

    def __post_init__(self):
        if not self.layer_ids:
            raise ValueError("layer_ids must be non-empty")
        if self.tp_size <= 0:
            raise ValueError(f"tp_size must be positive, got {self.tp_size}")
        if self.num_householder <= 0:
            raise ValueError(
                f"num_householder must be positive, got {self.num_householder}"
            )
        if self.gdn_verify_backend in FLASHINFER_GDN_VERIFY_BACKENDS and (
            self.num_householder != 1 or self.decay_lower_bound is not None
        ):
            # The FlashInfer verify kernel implements the GDN recurrence only.
            raise ValueError(
                f"--gdn-verify-backend {self.gdn_verify_backend} requires a GDN model "
                f"(num_householder={self.num_householder}, "
                f"decay_lower_bound={self.decay_lower_bound})"
            )
        if self.num_k_heads % self.tp_size or self.num_v_heads % self.tp_size:
            raise ValueError(
                f"linear-attention heads (k={self.num_k_heads}, "
                f"v={self.num_v_heads}) must be divisible by "
                f"tp_size={self.tp_size}"
            )

    @property
    def conv_dim(self) -> int:
        """Width of the short causal conv over q|k|v: q + n*k + n*v."""
        return (
            (1 + self.num_householder) * self.num_k_heads * self.head_k_dim
            + self.num_householder * self.num_v_heads * self.head_v_dim
        )

    @property
    def conv_state_shape(self) -> tuple[int, int]:
        """Per-rank rolling conv state: (conv_dim / tp, kernel - 1)."""
        return (self.conv_dim // self.tp_size, self.conv_kernel_size - 1)

    @property
    def temporal_state_shape(self) -> tuple[int, int, int]:
        """Per-rank recurrent (delta-rule/SSM) state, K-last: (Hv / tp, V, K)."""
        return (
            self.num_v_heads // self.tp_size,
            self.head_v_dim,
            self.head_k_dim,
        )

    @classmethod
    def generate(
        cls, server_args: ServerArgs, model_config: ModelConfig, is_draft: bool = False
    ) -> LinearAttnConfig | None:
        """Build the linear-attention config, or None for checkpoints without one.

        Which architectures may carry this component is declared in
        ``registry._LINEAR_ATTN_CLS``; here the checkpoint decides presence
        via a non-empty ``linear_layer_ids`` (not field presence — base
        configs expose the geometry fields with defaults even for
        full-attention-only variants, and NextN drafts may have no linear
        layers). ``is_draft`` is accepted for construction-protocol parity;
        the linear half has no draft-specific facts yet.
        """
        del is_draft
        hf_config = model_config.hf_config
        text_config = getattr(hf_config, "text_config", hf_config)
        linear_layer_ids = getattr(text_config, "linear_layer_ids", None)
        if not linear_layer_ids:
            return None

        tp_size = server_args.mapping.linear_attn.tp_size
        kda = getattr(text_config, "linear_attn_config", None)
        if isinstance(kda, dict):
            # Kimi-K3 KDA: symmetric k/v geometry in one dict.
            num_heads = int(kda["num_heads"])
            head_dim = int(kda["head_dim"])
            return cls(
                num_k_heads=num_heads,
                num_v_heads=num_heads,
                head_k_dim=head_dim,
                head_v_dim=head_dim,
                conv_kernel_size=int(kda["short_conv_kernel_size"]),
                num_householder=1,
                decay_lower_bound=None,
                layer_ids=tuple(linear_layer_ids),
                tp_size=tp_size,
            )
        # Qwen3.5 GDN / Mistral GDP: flat fields, optional Householder + lower bound.
        raw_householder = getattr(text_config, "linear_num_householder", 1)
        raw_lower_bound = getattr(text_config, "linear_decay_lower_bound", None)
        return cls(
            num_k_heads=int(text_config.linear_num_key_heads),
            num_v_heads=int(text_config.linear_num_value_heads),
            head_k_dim=int(text_config.linear_key_head_dim),
            head_v_dim=int(text_config.linear_value_head_dim),
            conv_kernel_size=int(text_config.linear_conv_kernel_dim),
            num_householder=int(raw_householder),
            decay_lower_bound=(
                None if raw_lower_bound is None else float(raw_lower_bound)
            ),
            layer_ids=tuple(linear_layer_ids),
            tp_size=tp_size,
        )


@dataclass(kw_only=True)
class Mamba2Config(LinearAttnConfig):
    """Linear-attention component of a Mamba2 (SSD) hybrid such as Nemotron-H.

    The shared geometry maps as: ``num_k_heads`` = B/C groups,
    ``head_k_dim`` = SSM state size, ``num_v_heads`` = Mamba heads and
    ``head_v_dim`` = Mamba head dim. So ``conv_dim`` is the x/B/C conv width
    and ``temporal_state_shape`` is the SSD state ``(heads, head_dim, d_state)``.
    """

    chunk_size: int
    dt_limit: tuple[float, float]
    tree_node_state_workspace: ClassVar[bool] = False

    @classmethod
    def generate(
        cls, server_args: ServerArgs, model_config: ModelConfig, is_draft: bool = False
    ) -> Mamba2Config | None:
        """Build the Mamba2 component, or None for a view without Mamba2 layers."""
        del is_draft
        text_config = model_config.hf_text_config
        linear_layer_ids = text_config.linear_layer_ids
        if not linear_layer_ids:
            return None
        low, high = text_config.time_step_limit
        # JSON has no infinity, so checkpoints write an unbounded dt as 1e30.
        if high >= 1e30:
            high = float("inf")
        return cls(
            num_k_heads=int(text_config.n_groups),
            num_v_heads=int(text_config.mamba_num_heads),
            head_k_dim=int(text_config.ssm_state_size),
            head_v_dim=int(text_config.mamba_head_dim),
            conv_kernel_size=int(text_config.conv_kernel),
            num_householder=1,
            decay_lower_bound=None,
            layer_ids=tuple(linear_layer_ids),
            tp_size=server_args.mapping.linear_attn.tp_size,
            chunk_size=int(text_config.chunk_size),
            dt_limit=(float(low), float(high)),
        )
