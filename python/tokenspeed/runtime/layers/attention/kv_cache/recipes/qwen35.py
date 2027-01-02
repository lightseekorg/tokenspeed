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

"""Qwen3.5 GDN cache recipe: attention KV and recurrent state."""

from __future__ import annotations

import logging
import math
from functools import cache, cached_property
from typing import ClassVar

import torch
from typing_extensions import override

from tokenspeed.runtime.layers.attention.configs.base import (
    AttnConfig,
    SoftmaxAttnConfig,
)
from tokenspeed.runtime.layers.attention.configs.linear_attn import (
    LinearAttnConfig,
)
from tokenspeed.runtime.layers.attention.configs.mha import MHACacheFormat
from tokenspeed.runtime.layers.attention.kv_cache.recipes.base import CacheRecipe
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    FP4_KV_SCALE_BLOCK_SIZE,
    FP4_VALUE_SCALE_PLANE,
    CacheFieldSpec,
    cache_dtype_bytes,
    cache_dtype_name,
    mxfp8_kv_scale_fields,
    scatter_stored_dtype_name,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    FULL_ATTENTION,
    LINEAR_ATTENTION,
    STATE_LAYER_TYPES,
)
from tokenspeed.runtime.utils.env import envs
from tokenspeed.runtime.utils.server_args import (
    DEFAULT_LINEAR_ATTN_HISTORY_CAPACITY,
    FLASHINFER_GDN_VERIFY_BACKENDS,
    validate_linear_attn_history_capacity,
)

_QWEN_GDN_PREFIX_GRANULARITY = 128

logger = logging.getLogger(__name__)


@cache
def _log_history_skip_once(width: int) -> None:
    logger.info(
        "GDN retained history is not auto-enabled for a verify width of %d on this "
        "device; set --linear-attn-history-capacity to opt in",
        width,
    )


class QwenGDNRecipe(CacheRecipe):
    """Qwen3.5 full attention interleaved with GDN state, sharing one cache arena.

    The full-history group includes the independent MTP layers. State layers
    are distributed round-robin across the existing checkpoint groups.
    Their fields and the K/V fields share a FlatKV plane in each stage by default.
    """

    family = "qwen_gdn"
    uses_paged_state_verify = True
    supports_retained_history = True
    flat_kv_capable: ClassVar[bool] = True

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._uses_flat_kv: bool = (
            self.flat_kv_capable and envs.TOKENSPEED_QWEN_FLAT_KV.get()
        )
        self._retained_replay_bytes: int | None = None
        if self.attn_config.kv_cache_mxfp8 and not self.uses_flat_kv:
            raise RuntimeError(
                "Qwen cache buffer does not yet support the MXFP8 interleaved "
                "scale layout"
            )
        linear_attn = self.attn_config.component(LinearAttnConfig)
        if linear_attn is None:
            if any(label in STATE_LAYER_TYPES for label in self.target_layer_types):
                raise ValueError("Qwen GDN cache requires a linear-attention component")
            return
        # Sizing and backend construction consume the same effective capacity.
        # An explicit single-round flag keeps selecting that mode on its own.
        linear_attn.history_capacity = self._resolve_history_capacity(
            linear_attn.history_capacity
        )
        linear_attn.replay_ssm = self.replay_ssm
        linear_attn.draft_tree = self.draft_tree
        if linear_attn.history_capacity is not None:
            self._retained_replay_bytes = self._retained_workspace_bytes(
                linear_attn.history_capacity
            )

    def _resolve_history_capacity(self, configured: int | None) -> int | None:
        """Resolve and validate the effective GDN retained-history capacity.

        When ``configured`` is ``None``, automatically selects
        ``DEFAULT_LINEAR_ATTN_HISTORY_CAPACITY`` (16) on supported CUDA
        ReplaySSM chain-verify configurations whose verify width is above 1
        and fits in the default capacity; returns ``None`` for adaptive
        verification, unsupported recipes, non-CUDA devices, disabled
        ReplaySSM, single-round deferred mode
        (``--enable-deferred-gdn-state``), prefill-only disaggregation,
        verify width 1 (ordinary decode or MTP with
        ``--speculative-num-steps 0``, where no candidates are replayed),
        verify widths in ``GDN_SINGLE_ROUND_REPLAY_DEFAULT_TOKENS`` with a
        draft that has layers (single-round replay is faster there), verify
        widths wider than the default, or unsupported kernel/runtime
        modes (draft tree, decode monokernel, pipeline parallelism > 1, or
        unsupported dtypes).

        When ``configured`` is an explicit integer, returns ``None`` for
        prefill-only workers (which skip decode workspace allocation),
        validates the value against the verify width on supported
        configurations, and raises ``ValueError`` if the recipe or runtime
        configuration does not support retained GDN history or if the
        capacity is invalid.

        Args:
            configured: Explicit ``--linear-attn-history-capacity`` value, or
                ``None`` to use automatic selection.

        Returns:
            Validated retained-history capacity per execution slot and layer,
            or ``None`` when retained history is disabled.

        Raises:
            ValueError: If ``configured`` is provided on an unsupported recipe
                or configuration, or fails capacity validation.
        """
        if not self.supports_retained_history or not self._num_state_layers:
            if configured is not None:
                raise ValueError(
                    f"{self.family} does not support retained GDN verification"
                )
            return None
        args = self.server_args
        device = torch.device(self.attn_config.device).type
        width = self._verify_width
        if configured is None and (
            device != "cuda"
            or not args.enable_replay_ssm
            or args.enable_adaptive_verify
            or args.enable_deferred_gdn_state
            or width > DEFAULT_LINEAR_ATTN_HISTORY_CAPACITY
        ):
            return None
        if args.disaggregation_mode == "prefill":
            return None
        if (
            args.enable_replay_ssm
            and not self.draft_tree
            and not args.decode_monokernel
            and args.pipeline_parallel_size == 1
            and device == "cuda"
        ):
            from tokenspeed_kernel.ops.attention.gdn import (
                GDN_SINGLE_ROUND_REPLAY_DEFAULT_TOKENS,
                gdn_retained_replay_supported,
            )

            linear_attn = self.attn_config.component(LinearAttnConfig)
            state_dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[
                self._state_shapes[3]
            ]
            if gdn_retained_replay_supported(
                self.attn_config.dtype,
                state_dtype=state_dtype,
                verify_width=width,
                num_householder=linear_attn.num_householder,
                decay_lower_bound=linear_attn.decay_lower_bound,
            ):
                if configured is None and (
                    width == 1
                    or (
                        width in GDN_SINGLE_ROUND_REPLAY_DEFAULT_TOKENS
                        and self.num_draft_layers
                    )
                ):
                    # A verify width of 1 (ordinary decode, or MTP with
                    # --speculative-num-steps 0) never replays rejected
                    # candidates, so the per-step ring upkeep is pure overhead.
                    # Some wider windows skip it because single-round replay
                    # serves them faster. A draft without layers (DUMMY) has no
                    # single-round replay and would stage every state, so it
                    # keeps history.
                    _log_history_skip_once(width)
                    return None
                capacity = (
                    DEFAULT_LINEAR_ATTN_HISTORY_CAPACITY
                    if configured is None
                    else configured
                )
                return validate_linear_attn_history_capacity(
                    capacity, verify_width=width
                )
        if configured is not None:
            raise ValueError(
                "this configuration does not support retained GDN verification"
            )
        return None

    @property
    def _verify_width(self) -> int:
        return int(self.attn_config.speculative_num_draft_tokens or 1)

    @property
    @override
    def uses_flat_kv(self) -> bool:
        return self._uses_flat_kv

    # ---- layer vocabulary ----

    @cached_property
    def target_layer_types(self) -> tuple[str, ...]:
        return tuple(self.attn_config.component(SoftmaxAttnConfig).cache_layer_types)

    @cached_property
    def layer_types(self) -> tuple[str, ...]:
        return self.target_layer_types + (FULL_ATTENTION,) * self.num_draft_layers

    @cached_property
    def group_ids(self) -> tuple[str, ...]:
        group_ids = []
        state_index = 0
        for label in self.layer_types:
            if label in STATE_LAYER_TYPES:
                group_ids.append(f"{label}_{state_index % self._num_state_groups}")
                state_index += 1
            else:
                group_ids.append(label)
        return tuple(group_ids)

    @cached_property
    def _num_state_layers(self) -> int:
        return sum(label in STATE_LAYER_TYPES for label in self.target_layer_types)

    @cached_property
    def _num_segments(self) -> int:
        """Count the K/V segments available for GDN checkpoints."""
        num_kv = len(self.target_layer_types) - self._num_state_layers
        if num_kv == 0:
            raise ValueError("Qwen3.5 cache requires at least one full-attention layer")
        # FlatKV packs every draft in the shared plane. Count its layers at
        # every attention TP size so P/D peers agree on the checkpoint groups.
        if self.num_draft_layers and (self.uses_flat_kv or self._draft_shares_segments):
            num_kv += self.num_draft_layers
        return 2 * num_kv

    @cached_property
    def _num_state_groups(self) -> int:
        """State groups of at most as many SSM states as the KV group has K/V segments."""
        return max(math.ceil(self._num_state_layers / self._num_segments), 1)

    @cached_property
    def _conv_planes(self) -> tuple[str, ...]:
        """Each state occurrence's conv plane: the last segments when the states leave room, else its own."""
        conv_shape, conv_dtype, ssm_shape, ssm_dtype = self._state_shapes
        states = math.ceil(self._num_state_layers / self._num_state_groups)
        per_segment = (math.prod(ssm_shape) * cache_dtype_bytes(ssm_dtype)) // (
            math.prod(conv_shape) * cache_dtype_bytes(conv_dtype)
        )
        if per_segment * (self._num_segments - states) < states:
            return tuple(f"conv.{occurrence}" for occurrence in range(states))
        return tuple(
            f"unit.{self._num_segments - 1 - occurrence // per_segment}"
            for occurrence in range(states)
        )

    @cached_property
    def _draft_shares_segments(self) -> bool:
        """Whether a draft layer's fields are a target attention layer's K and V, byte for byte."""
        target, draft = (
            [
                field.payload_bytes
                for field in self.fields_for_layer(layer_id, FULL_ATTENTION, 0)
            ]
            for layer_id in (
                self.target_layer_types.index(FULL_ATTENTION),
                len(self.target_layer_types),
            )
        )
        return target == draft

    # ---- model geometry ----

    @property
    @override
    def prefix_granularity(self) -> int:
        return _QWEN_GDN_PREFIX_GRANULARITY

    @property
    @override
    def max_padding_fraction(self) -> float:
        """Allow the extra full-attention planes used by Qwen MTP drafts."""
        num_full_attention = sum(
            layer_type == FULL_ATTENTION for layer_type in self.target_layer_types
        )
        if num_full_attention == 0:
            raise ValueError("Qwen3.5 cache requires at least one full-attention layer")
        # A draft layer whose K/V bytes exceed a target attention layer's counts as several.
        width = 1.0
        if self.num_draft_layers:
            target_bytes, draft_bytes = (
                sum(
                    field.payload_bytes
                    for field in self.fields_for_layer(layer_id, FULL_ATTENTION, 0)
                )
                for layer_id in (
                    self.target_layer_types.index(FULL_ATTENTION),
                    len(self.target_layer_types),
                )
            )
            width = draft_bytes / target_bytes
        return 1.0 + 2.0 * self.num_draft_layers * max(width, 1.0) / num_full_attention

    # ---- decoder-layer fields ----

    def _ssm_dtype(self) -> torch.dtype:
        """The SSM state dtype ``--mamba-ssm-dtype`` selects."""
        return {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }[self.server_args.mamba_ssm_dtype]

    @cached_property
    def _state_shapes(self):
        """Per-rank GDN state shapes from the linear component.

        Dtypes are the recipe's contract: conv bf16, SSM per ``--mamba-ssm-dtype``.
        """
        linear_attn = self.attn_config.component(LinearAttnConfig)
        ssm_dtype = self._ssm_dtype()
        return (
            linear_attn.conv_state_shape,
            cache_dtype_name(torch.bfloat16),
            linear_attn.temporal_state_shape,
            cache_dtype_name(ssm_dtype),
        )

    @cached_property
    def _kv_shape(self) -> tuple[int, int, int]:
        spec = self.attn_config.component(SoftmaxAttnConfig)
        return (
            self.prefix_granularity,
            max(spec.num_kv_heads // spec.attn_tp_size, 1),
            spec.head_dim,
        )

    @cached_property
    def _draft_kv_shape(self) -> tuple[int, int, int]:
        spec = self.draft_attn_config.component(SoftmaxAttnConfig)
        return (
            self.prefix_granularity,
            max(spec.num_kv_heads // spec.attn_tp_size, 1),
            spec.head_dim,
        )

    @override
    def fields_for_layer(
        self, layer_id: int, group_id: str, occurrence: int
    ) -> tuple[CacheFieldSpec, ...]:
        if layer_id >= len(self.target_layer_types):
            assert self.draft_attn_config is not None
            return self._kv_fields(
                layer_id,
                occurrence,
                config=self.draft_attn_config,
                shape=self._draft_kv_shape,
            )
        if self.layer_types[layer_id] == LINEAR_ATTENTION:
            conv_shape, conv_dtype, ssm_shape, ssm_dtype = self._state_shapes
            return (
                CacheFieldSpec(
                    f"layer.{layer_id}.ssm",
                    f"unit.{occurrence}",
                    ssm_shape,
                    ssm_dtype,
                ),
                CacheFieldSpec(
                    f"layer.{layer_id}.conv",
                    self._conv_planes[occurrence],
                    conv_shape,
                    conv_dtype,
                    exact_page_stride=False,
                ),
            )
        return self._kv_fields(
            layer_id, occurrence, config=self.attn_config, shape=self._kv_shape
        )

    @property
    def _fp4_inline_scales(self) -> bool:
        return False

    def _kv_fields(
        self,
        layer_id: int,
        occurrence: int,
        *,
        config: AttnConfig,
        shape: tuple[int, int, int],
    ) -> tuple[CacheFieldSpec, ...]:
        """Declare the K/V payload and scale fields for one attention layer."""
        cache_format = MHACacheFormat.from_config(config)
        rows_per_page, kv_heads, head_dim = shape
        payload_shape = shape
        scale_shape = None
        if cache_format is MHACacheFormat.FP4:
            if self.layer_types[layer_id] != FULL_ATTENTION:
                raise ValueError("FP4 KV cache requires full-attention layers")
            if min(rows_per_page, kv_heads, head_dim) <= 0:
                raise ValueError("FP4 KV page dimensions must be positive")
            if rows_per_page % 4:
                raise ValueError(
                    "FP4 KV pages must contain whole four-token scale groups"
                )
            if head_dim % FP4_KV_SCALE_BLOCK_SIZE:
                raise ValueError(
                    "FP4 head_dim must be a multiple of "
                    f"{FP4_KV_SCALE_BLOCK_SIZE}, got {head_dim}"
                )
            payload_bytes = head_dim // 2
            scales_per_head = head_dim // FP4_KV_SCALE_BLOCK_SIZE
            if self._fp4_inline_scales:
                payload_bytes += scales_per_head
            else:
                # Separate V scales interleave four consecutive tokens.
                scale_shape = (rows_per_page, kv_heads, scales_per_head)
            payload_shape = (rows_per_page, kv_heads, payload_bytes)
            payload_dtype = "uint8"
        elif cache_format is MHACacheFormat.MXFP8:
            payload_dtype = cache_dtype_name(torch.float8_e4m3fn)
        else:
            payload_dtype = scatter_stored_dtype_name(config.kv_cache_dtype)

        fields = []
        for segment, side in enumerate(("k", "v"), start=2 * occurrence):
            field_id = f"layer.{layer_id}.{side}"
            plane_id = f"unit.{segment}"
            fields.append(
                CacheFieldSpec(field_id, plane_id, payload_shape, payload_dtype)
            )
            if scale_shape is not None:
                scale_plane = "k_scale" if side == "k" else FP4_VALUE_SCALE_PLANE
                fields.append(
                    CacheFieldSpec(
                        f"layer.{layer_id}.{scale_plane}",
                        f"{plane_id}.{side}_scale",
                        scale_shape,
                        "uint8",
                    )
                )
        if cache_format is MHACacheFormat.MXFP8:
            fields.extend(
                mxfp8_kv_scale_fields(
                    layer_id=layer_id,
                    occurrence=occurrence,
                    kv_heads=kv_heads,
                    head_dim=head_dim,
                    prefix_granularity=rows_per_page,
                )
            )
        return tuple(fields)

    # ---- speculative verify workspace ----

    @cached_property
    def draft_tree(self) -> bool:
        """Whether verify windows are draft trees (``speculative_draft_tree``)."""
        return bool(self.num_draft_layers) and self.server_args.speculative_draft_tree

    @cached_property
    def replay_ssm(self) -> bool:
        """Whether the GDN backend replays the SSM state instead of staging it."""
        linear = self.attn_config.component(LinearAttnConfig)
        if linear is None:
            return False
        if linear.history_capacity is not None:
            return True
        if not self.num_draft_layers:
            return False
        if not (
            self.server_args.enable_replay_ssm
            and int(self.server_args.speculative_num_draft_tokens) > 1
            and torch.device(self.attn_config.device).type == "cuda"
        ):
            return False
        if self.draft_tree and linear.num_householder > 1:
            # Only GDN captures tree replay payloads (the chunked tree scan and
            # the n == 1 split kernel), so a GDP tree stages its states.
            return False
        return self._replay_commit_supported(self.attn_config.dtype)

    def _replay_commit_supported(self, dtype: torch.dtype) -> bool:
        """Whether this family's replay kernel runs here for ``dtype`` payloads."""
        from tokenspeed_kernel.ops.attention.gdn import gdn_replay_commit_supported

        linear_attn = self.attn_config.component(LinearAttnConfig)
        return bool(
            gdn_replay_commit_supported(
                dtype,
                num_householder=linear_attn.num_householder,
                decay_lower_bound=linear_attn.decay_lower_bound,
            )
        )

    @override
    def workspace_bytes(self) -> int:
        """Return bytes needed to stage the GDN verify window."""
        if self._retained_replay_bytes is not None:
            return self._retained_replay_bytes
        if not self.num_draft_layers:
            return 0
        verify_rows = self.attn_config.max_bs * (
            int(self.server_args.speculative_num_draft_tokens) + 1
        )
        # Replay reconstructs the ssm state, so only the conv checkpoint is
        # staged; the backend reads the same decision off the linear component.
        staged = verify_rows * sum(
            field.payload_bytes
            for _, fields in self.groups()
            for field in fields
            if field.field_id.endswith(self._verify_workspace_field_suffixes())
        )
        if self.replay_ssm:
            return staged + self._replay_payload_bytes() + self._tree_state_bytes()
        return staged

    def _verify_workspace_field_suffixes(self) -> tuple[str, ...]:
        """Return cache-field suffixes staged during target verification."""
        return (".conv",) if self.replay_ssm else (".conv", ".ssm")

    def _tree_state_bytes(self) -> int:
        """A ReplaySSM tree verify's node states: one layer's worth per draft
        position, shared by every layer (``MambaAttnBackend._tree_node_states``)."""
        linear_attn = self.attn_config.component(LinearAttnConfig)
        from tokenspeed_kernel.ops.attention.gdn import (
            gdn_tree_verify_needs_node_states,
        )

        nodes = int(self.server_args.speculative_num_draft_tokens)
        if (
            not self.draft_tree
            or not linear_attn.tree_node_state_workspace
            or not gdn_tree_verify_needs_node_states(
                nodes, state_dtype=self._ssm_dtype(), q_dtype=self.attn_config.dtype
            )
        ):
            return 0
        _, _, ssm_shape, ssm_dtype = self._state_shapes
        rows = self.attn_config.max_bs * nodes
        return rows * math.prod(ssm_shape) * cache_dtype_bytes(ssm_dtype)

    def _retained_workspace_bytes(self, capacity: int) -> int:
        from tokenspeed.runtime.execution.request_slots import RequestSlotLayout
        from tokenspeed.runtime.layers.attention.backends.state.gdn_retained import (
            gdn_retained_workspace_bytes,
        )

        conv_shape, conv_dtype, (value_heads, value_dim, key_dim), _ = (
            self._state_shapes
        )
        heads = (conv_shape[0] - value_heads * value_dim) // (2 * key_dim)
        size = gdn_retained_workspace_bytes(
            layers=self._num_state_layers,
            batch_capacity=self.attn_config.max_bs,
            execution_slot_count=RequestSlotLayout(self.attn_config.max_bs).capacity,
            history_capacity=capacity,
            geometry=(heads, value_heads, key_dim, value_dim),
            conv_shape=conv_shape,
            conv_dtype_bytes=cache_dtype_bytes(conv_dtype),
            verify_width=self._verify_width,
        )

        backend = self.attn_config.component(LinearAttnConfig).gdn_verify_backend
        if backend in FLASHINFER_GDN_VERIFY_BACKENDS:
            from tokenspeed.runtime.layers.attention.backends.state.gdn_fi_history import (
                fi_history_extra_bytes,
            )

            size += fi_history_extra_bytes(
                self._num_state_layers,
                self.attn_config.max_bs,
                RequestSlotLayout(self.attn_config.max_bs).capacity,
                capacity,
                heads,
                value_heads,
                key_dim,
                value_dim,
                self._verify_width,
                paged=backend == "flashinfer_paged",
            )
        return size

    def _replay_payload_bytes(self) -> int:
        """Captured verify projections, stacked per GDN layer.

        Mirrors ``_GDNReplayWorkspace``: one key/value/a/b payload row per
        draft position in the model dtype, plus the per-layer fp32
        ``A_log``/``dt_bias`` pair. GDP rows hold ``n`` keys, values and betas
        per token.
        """
        conv_shape, _, ssm_shape, state_dtype = self._state_shapes
        num_v_heads, head_v_dim, head_k_dim = ssm_shape
        linear_attn = self.attn_config.component(LinearAttnConfig)
        n = linear_attn.num_householder
        q_width = (conv_shape[0] - n * num_v_heads * head_v_dim) // (1 + n)
        row_width = n * q_width + n * num_v_heads * head_v_dim + (1 + n) * num_v_heads
        num_layers = sum(
            layer_type == LINEAR_ATTENTION for layer_type in self.target_layer_types
        )
        verify_width = int(self.server_args.speculative_num_draft_tokens)
        rows = self.attn_config.max_bs * verify_width
        payload = num_layers * rows * row_width * self.attn_config.dtype.itemsize
        parameters = num_layers * 2 * num_v_heads * torch.float32.itemsize
        if (
            self.server_args.enable_deferred_gdn_state
            and verify_width == 4
            and not self.server_args.decode_monokernel
            and self.server_args.pipeline_parallel_size == 1
            and not self.draft_tree
        ):
            from tokenspeed_kernel.ops.attention.gdn import (
                gdn_pending_replay_supported,
            )

            from tokenspeed.runtime.execution.request_slots import RequestSlotLayout
            from tokenspeed.runtime.layers.attention.backends.state.gdn_pending import (
                deferred_gdn_metadata_bytes,
            )

            geometry = (q_width // head_k_dim, num_v_heads, head_k_dim, head_v_dim)
            dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[state_dtype]
            request_slot_count = RequestSlotLayout(
                self.attn_config.max_resident_requests
            ).capacity
            metadata = deferred_gdn_metadata_bytes(
                layers=num_layers,
                capacity=self.attn_config.max_bs,
                request_slot_count=request_slot_count,
            )
            if gdn_pending_replay_supported(
                self.attn_config.dtype,
                geometry=geometry,
                state_dtype=dtype,
                num_householder=linear_attn.num_householder,
                decay_lower_bound=linear_attn.decay_lower_bound,
            ):
                return 2 * payload + parameters + metadata
        return payload + parameters
