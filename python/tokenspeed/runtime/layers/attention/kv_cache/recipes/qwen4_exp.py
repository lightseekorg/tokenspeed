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

"""Qwen4-Exp cache recipe for GDN, PLE, and QSA state."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction
from functools import cached_property
from typing import TYPE_CHECKING

import torch
from typing_extensions import override

from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.layers.attention.configs.base import SoftmaxAttnConfig
from tokenspeed.runtime.layers.attention.configs.qsa import QSAConfig
from tokenspeed.runtime.layers.attention.kv_cache.qwen4_exp import (
    QWEN4_EXP_PLE_CACHE_GROUP,
    QWEN4_EXP_QSA_CACHE_GROUP,
    QWEN4_EXP_QSA_COMPRESSED_ROWS_PER_PAGE,
    QWEN4_EXP_QSA_RECENT_CACHE_GROUP,
    QWEN4_EXP_QSA_RECENT_ROWS_PER_PAGE,
    qsa_compressed_field,
    qsa_raw_key_field,
    qsa_rope_position_field,
    qwen4_exp_ple_context_field,
    qwen4_exp_ple_conv_field,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    CacheFieldSpec,
    CacheLayout,
    cache_dtype_name,
    cache_field_layer_id,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.qwen35 import (
    QwenGDNRecipe,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    FULL_ATTENTION,
    CacheGroupDeclaration,
    CacheGroupSpec,
    apply_pd_transfer_policies,
)
from tokenspeed.runtime.utils.env import envs

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.attention.qsa.bf16_scratch import (
        QSABf16ScratchPlan,
    )


def _own_planes(
    spec: CacheGroupSpec, fields: tuple[CacheFieldSpec, ...]
) -> tuple[CacheFieldSpec, ...]:
    """Move a side group's fields from the decoder planes onto planes of its own."""
    return tuple(
        replace(field, plane_id=f"{spec.group_id}.{field.plane_id}") for field in fields
    )


class Qwen4ExpRecipe(QwenGDNRecipe):
    """Qwen4-Exp GDN cache plus model-owned PLE and QSA groups."""

    family = "qwen4_exp"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        if self.attn_config.kv_cache_dtype is torch.float4_e2m1fn_x2:
            self._validate_fp4_kv()

    def _validate_fp4_kv(self) -> None:
        """FP4 KV reads through the QSA sparse kernel on every side that stores it."""
        if not self._qsa_target_layers:
            raise ValueError(
                "--kv-cache-dtype nvfp4 requires Qwen4-Exp QSA attention layers"
            )
        if self.attn_config.kv_cache_quant_method != "none":
            raise ValueError("FP4 KV cache does not support a KV quant method")
        if self.server_args.decode_monokernel:
            raise ValueError(
                "--decode-monokernel reads dense KV rows; an FP4 KV cache "
                "requires the ordinary QSA attention path"
            )
        if (
            self.draft_attn_config is not None
            and self.num_draft_layers
            and self.draft_attn_config.kv_cache_dtype is torch.float4_e2m1fn_x2
            and getattr(self._draft_text_config, "indexer_n_heads", None) is None
        ):
            raise ValueError(
                "an FP4 KV draft requires its own QSA indexer; keep the draft "
                "cache BF16 or use a QSA draft"
            )

    @cached_property
    def _text_config(self):
        return self.model_config.hf_text_config

    @cached_property
    def _draft_text_config(self):
        if self.draft_model_config is None:
            return None
        return self.draft_model_config.hf_text_config

    @property
    @override
    def prefix_granularity(self) -> int:
        """Return an identity grain compatible with every QSA logical page."""
        prefix_granularity = super().prefix_granularity
        if self._qsa_configs:
            prefix_granularity = math.lcm(
                prefix_granularity,
                QWEN4_EXP_QSA_COMPRESSED_ROWS_PER_PAGE * self._qsa_compress_ratio,
            )
        return prefix_granularity

    @property
    @override
    def max_padding_fraction(self) -> float:
        """Allow side groups that do not fill every shared plane."""
        return float("inf")

    @property
    @override
    def _fp4_inline_scales(self) -> bool:
        # Each FlatKV atom must contain the payload and scales at the same ID.
        return self.uses_flat_kv

    @cached_property
    @override
    def _num_state_groups(self) -> int:
        # FlatKV can fit every GDN layer in one parent instead of splitting
        # states to match the ordinary layout's K/V plane count.
        if self.uses_flat_kv:
            return 1
        return super()._num_state_groups

    @override
    def _flat_kv_kernel_page_size(self, spec: CacheGroupSpec, layer_id: int) -> int:
        if spec.group_id == QWEN4_EXP_QSA_CACHE_GROUP:
            return spec.block_granularity
        if layer_id not in self._qsa_layer_ids:
            return super()._flat_kv_kernel_page_size(spec, layer_id)
        from tokenspeed.runtime.layers.attention.backends.paged.qsa import (
            QSAAttnBackend,
        )

        config = (
            self.attn_config
            if layer_id < self.num_target_layers
            else self.draft_attn_config
        )
        return QSAAttnBackend.resolve_kernel_page_size(config, spec.block_granularity)

    @override
    def parent_id_limit(self, layout: CacheLayout) -> int:
        """Also bound the QSA sparse readers' int32 token slots."""
        limit = super().parent_id_limit(layout)
        if not self.uses_flat_kv or not self._qsa_layer_ids:
            return limit
        spec = next(
            spec for spec in self._group_specs if spec.group_id == FULL_ATTENTION
        )
        packing = dict(layout.group_packing)[FULL_ATTENTION]
        for field in layout.fields:
            if (
                field.group_id != FULL_ATTENTION
                or cache_field_layer_id(field.field_id) not in self._qsa_layer_ids
            ):
                continue
            limit = min(
                limit,
                ((1 << 31) - spec.block_granularity)
                * field.payload_bytes
                // (
                    packing
                    * spec.shard_count
                    * field.page_stride_bytes
                    * spec.block_granularity
                ),
            )
        return limit

    def _ple_fields(self) -> tuple[CacheFieldSpec, ...]:
        if not getattr(self._text_config, "ple_layer_ids", None):
            return ()
        ple_layer_ids = tuple(self._text_config.short_conv_layer_ids)
        context_field = qwen4_exp_ple_context_field(min(ple_layer_ids))
        fields = (
            CacheFieldSpec(
                context_field,
                "unit.0",
                (int(self._text_config.ngram_context_len),),
                cache_dtype_name(torch.int64),
                exact_page_stride=False,
            ),
        )
        conv_shape = tuple(self._text_config.short_conv_state_shape)
        return fields + tuple(
            CacheFieldSpec(
                qwen4_exp_ple_conv_field(layer_id),
                f"unit.{unit}",
                conv_shape,
                cache_dtype_name(torch.bfloat16),
                exact_page_stride=False,
            )
            for unit, layer_id in enumerate(ple_layer_ids)
        )

    @cached_property
    def _qsa_configs(self) -> tuple[object, ...]:
        return tuple(
            config
            for config in (self._text_config, self._draft_text_config)
            if config is not None
            and getattr(config, "indexer_n_heads", None) is not None
        )

    @cached_property
    def _qsa_compress_ratio(self) -> int:
        ratios = {int(config.indexer_compress_ratio) for config in self._qsa_configs}
        if not ratios:
            raise RuntimeError("QSA geometry requested without a QSA config")
        if any(ratio <= 0 for ratio in ratios):
            raise ValueError("Qwen4-Exp QSA indexer_compress_ratio must be positive")
        if len(ratios) != 1:
            raise ValueError(
                "target and draft Qwen4-Exp QSA compress ratios must match"
            )
        return ratios.pop()

    @cached_property
    def _qsa_target_layers(self) -> tuple[tuple[int, int], ...]:
        """Target-side QSA layers (id, index width); verify staging is target-only."""
        if getattr(self._text_config, "indexer_n_heads", None) is None:
            return ()
        index_dim = int(self._text_config.indexer_head_dim)
        return tuple(
            (layer_id, index_dim)
            for layer_id, layer_type in enumerate(self.target_layer_types)
            if layer_type == FULL_ATTENTION
        )

    @cached_property
    def _qsa_layers(self) -> tuple[tuple[int, int], ...]:
        """Return global layer ids and index widths for target and draft QSA."""

        layers = list(self._qsa_target_layers)
        if (
            self._draft_text_config is not None
            and getattr(self._draft_text_config, "indexer_n_heads", None) is not None
        ):
            index_dim = int(self._draft_text_config.indexer_head_dim)
            layers.extend(
                (self.num_target_layers + local_layer_id, index_dim)
                for local_layer_id in range(self.num_draft_layers)
            )
        return tuple(layers)

    @cached_property
    def _qsa_layer_ids(self) -> frozenset[int]:
        return frozenset(layer_id for layer_id, _ in self._qsa_layers)

    def _qsa_fields(
        self,
    ) -> tuple[tuple[CacheFieldSpec, ...], tuple[CacheFieldSpec, ...]]:
        if not self._qsa_layers:
            return (), ()
        if (self._qsa_target_layers and self.attn_config.kv_cache_mxfp8) or (
            self.num_draft_layers
            and self.draft_attn_config.kv_cache_mxfp8
            and self._qsa_layer_ids.difference(range(self.num_target_layers))
        ):
            raise ValueError("QSA sparse attention does not support MXFP8 KV cache")
        ratio = self._qsa_compress_ratio
        fp8_all = envs.TOKENSPEED_QWEN4_EXP_QSA_FP8_INDEX.get()
        fp8_target_only = envs.TOKENSPEED_QWEN4_EXP_QSA_TARGET_FP8_INDEX.get()
        if fp8_all and fp8_target_only:
            raise ValueError(
                "TOKENSPEED_QWEN4_EXP_QSA_FP8_INDEX and "
                "TOKENSPEED_QWEN4_EXP_QSA_TARGET_FP8_INDEX are mutually exclusive"
            )
        if (fp8_all or fp8_target_only) and (
            not self.uses_flat_kv
            or self.server_args.decode_monokernel
            or self.server_args.numerics in BITWISE_ENVELOPES
        ):
            raise ValueError(
                "FP8 QSA indexing requires FlatKV, ordinary decode and non-bitwise numerics"
            )
        compressed_fields = []
        recent_fields = []
        for unit, (layer_id, index_dim) in enumerate(self._qsa_layers):
            # Different cache groups own different parents, so side state can
            # reuse the attention planes without reserving them a second time.
            recent_plane = f"unit.{2 * unit}"
            recent_fields.extend(
                (
                    CacheFieldSpec(
                        qsa_raw_key_field(layer_id),
                        recent_plane,
                        (ratio, 1, index_dim),
                        cache_dtype_name(torch.bfloat16),
                        exact_page_stride=False,
                    ),
                    CacheFieldSpec(
                        qsa_rope_position_field(layer_id),
                        recent_plane,
                        (3,),
                        cache_dtype_name(torch.int64),
                        exact_page_stride=False,
                    ),
                )
            )
            # Each view has its own atom page table over the shared block stride.
            fp8_index = fp8_all or (
                fp8_target_only and layer_id < self.num_target_layers
            )
            compressed_dtype = torch.float8_e4m3fn if fp8_index else torch.bfloat16
            compressed_fields.append(
                CacheFieldSpec(
                    qsa_compressed_field(layer_id),
                    f"unit.{2 * unit}",
                    (QWEN4_EXP_QSA_COMPRESSED_ROWS_PER_PAGE, 1, index_dim),
                    cache_dtype_name(compressed_dtype),
                )
            )
        return tuple(compressed_fields), tuple(recent_fields)

    @cached_property
    @override
    def qsa_bf16_scratch_plan(self) -> QSABf16ScratchPlan | None:
        """Automatic selection permits direct reads only. A KV copy needs opt-in."""
        server_args = self.server_args
        enabled = server_args.enable_qsa_prefill_bf16_scratch
        if enabled is False or server_args.disaggregation_mode == "decode":
            return None
        automatic = enabled is None
        # P/D transfers carry no prefill policy. A decode holder cannot infer
        # the producer's L3 or peer identity from its own GPU.
        if automatic and server_args.disaggregation_mode != "null":
            return None
        config = self.attn_config
        if not self._qsa_target_layers:
            if automatic:
                return None
            raise ValueError(
                "--enable-qsa-prefill-bf16-scratch needs a model with QSA layers"
            )
        if config.kv_cache_dtype is not torch.float8_e4m3fn or config.kv_cache_mxfp8:
            if automatic:
                return None
            raise ValueError(
                "--enable-qsa-prefill-bf16-scratch needs --kv-cache-dtype fp8_e4m3"
            )

        # Imported here: the QSA package imports the attention backends.
        from tokenspeed_kernel.ops.attention.qsa import (
            prefer_qsa_block_prefill,
            qsa_prefill_reads_fp8_cache,
        )

        from tokenspeed.runtime.layers.attention.qsa.bf16_scratch import (
            MIN_ROWS,
            plan_qsa_bf16_scratch,
        )

        chunk = int(server_args.chunked_prefill_size or 0)
        if enabled and chunk <= 0:
            raise ValueError(
                "--enable-qsa-prefill-bf16-scratch needs chunked prefill: set "
                f"--chunked-prefill-size to at least {MIN_ROWS}"
            )

        spec = config.component(SoftmaxAttnConfig)
        kv_heads = max(spec.num_kv_heads // spec.attn_tp_size, 1)
        q_heads = spec.num_attention_heads // spec.attn_tp_size
        page_size = config.kernel_page_size or self.prefix_granularity
        if automatic:
            # Grouped reductions can change rounding with the batch shape.
            if (
                server_args.numerics in BITWISE_ENVELOPES
                or server_args.batch_invariant_collectives
            ):
                return None
            qsa = config.component(QSAConfig)
            if qsa is None or chunk < MIN_ROWS:
                return None
            direct = prefer_qsa_block_prefill(
                q_heads=q_heads,
                kv_heads=kv_heads,
                head_dim=spec.head_dim,
                q_dtype=config.dtype,
                page_size=page_size,
                block_size=self._qsa_compress_ratio,
                block_topk=qsa.block_topk,
            )
            if not direct:
                return None
        else:
            direct = qsa_prefill_reads_fp8_cache(q_heads, kv_heads)

        return plan_qsa_bf16_scratch(
            context_len=config.context_len,
            max_rows=chunk,
            page_size=page_size,
            kv_heads=kv_heads,
            head_dim=spec.head_dim,
            q_heads=q_heads,
            reads_fp8_cache=direct,
        )

    @override
    def workspace_bytes(self) -> int:
        """GDN/PLE verify staging and commit rows, QSA verify staging, and the
        QSA BF16 prefill scratch."""
        scratch = self.qsa_bf16_scratch_plan
        scratch_bytes = 0 if scratch is None else scratch.nbytes
        if (
            self.pd_disaggregation_enabled
            and self.server_args.disaggregation_mode == "prefill"
        ):
            return scratch_bytes
        if (
            not self.num_draft_layers
            or self.attn_config.speculative_num_draft_tokens <= 1
        ):
            retained_bytes = (
                self._retained_replay_bytes
                if self._retained_replay_bytes is not None
                else 0
            )
            return retained_bytes + scratch_bytes
        ple_fields = self._ple_fields()
        num_ple_layers = sum(field.field_id.endswith(".conv") for field in ple_fields)
        verify_bytes = super().workspace_bytes()
        if self._retained_replay_bytes is not None:
            # The parent's retained GDN budget leaves PLE staging to this recipe.
            verify_rows = self.attn_config.max_bs * (
                int(self.attn_config.speculative_num_draft_tokens) + 1
            )
            verify_bytes += verify_rows * sum(
                field.payload_bytes for field in ple_fields
            )
        # Source and destination int64 row ids, shared by every batch size.
        # Each layer also keeps an int64 destination element stride.
        ple_commit_bytes = num_ple_layers * (2 * self.attn_config.max_bs + 1) * 8
        return (
            verify_bytes + ple_commit_bytes + self._qsa_staging_bytes() + scratch_bytes
        )

    def _qsa_staging_bytes(self) -> int:
        """QSA target-verify staging, in closed form.

        Mirrors ``QSAVerifyState.preallocate_verify_workspace``: one
        layer-major key buffer (model dtype) plus the three shared tensors
        (int64 positions, int64 logical positions, int64 recent locations),
        sized once for the verify batch bound and the single verify width,
        plus two uint64 cache addresses per layer for the batched commit.
        """
        layers = self._qsa_target_layers
        width = int(self.attn_config.speculative_num_draft_tokens)
        if not layers or not self.num_draft_layers or width <= 1:
            return 0
        capacity = int(self.attn_config.max_bs)
        index_dim = layers[0][1]
        dtype_bytes = torch.empty((), dtype=self.attn_config.dtype).element_size()
        key_bytes = len(layers) * capacity * width * index_dim * dtype_bytes
        shared_bytes = capacity * width * (3 + 1 + 1) * 8
        address_bytes = len(layers) * 2 * 8
        return key_bytes + shared_bytes + address_bytes

    @override
    def groups(self) -> tuple[CacheGroupDeclaration, ...]:
        """Declare decoder groups plus PLE and split QSA cache groups."""
        extras: tuple[CacheGroupDeclaration, ...] = ()
        ple_fields = self._ple_fields()
        if ple_fields:
            extras += (
                (
                    CacheGroupSpec(
                        group_id=QWEN4_EXP_PLE_CACHE_GROUP,
                        attn_kind="state",
                        sliding_window_tokens=None,
                        replayable=False,
                    ),
                    ple_fields,
                ),
            )
        qsa_compressed_fields, qsa_recent_fields = self._qsa_fields()
        if qsa_compressed_fields:
            qsa_spec = CacheGroupSpec(
                group_id=QWEN4_EXP_QSA_CACHE_GROUP,
                attn_kind="full_history",
                rows_per_page=QWEN4_EXP_QSA_COMPRESSED_ROWS_PER_PAGE,
                entry_stride_tokens=self._qsa_compress_ratio,
                sliding_window_tokens=None,
                replayable=False,
            )
            # Raw block ids require exactly one model/kernel page per block.
            for field in qsa_compressed_fields:
                if not (
                    field.shape[0] * self._qsa_compress_ratio
                    == qsa_spec.block_granularity
                    == QWEN4_EXP_QSA_COMPRESSED_ROWS_PER_PAGE * self._qsa_compress_ratio
                ):
                    raise ValueError(
                        f"Qwen4-Exp QSA compressed field {field.field_id!r}: "
                        "field rows and block_granularity must match one model page"
                    )
            extras += (
                (
                    qsa_spec,
                    qsa_compressed_fields,
                ),
                (
                    CacheGroupSpec(
                        group_id=QWEN4_EXP_QSA_RECENT_CACHE_GROUP,
                        attn_kind="sliding_window",
                        rows_per_page=QWEN4_EXP_QSA_RECENT_ROWS_PER_PAGE,
                        entry_stride_tokens=1,
                        sliding_window_tokens=self._qsa_compress_ratio,
                        replayable=False,
                    ),
                    qsa_recent_fields,
                ),
            )
        if self.pd_disaggregation_enabled and extras:
            policies = apply_pd_transfer_policies(tuple(spec for spec, _ in extras))
            extras = tuple(
                (spec, fields)
                for spec, (_, fields) in zip(policies, extras, strict=True)
            )
        decoder_groups = super().groups()
        if self.uses_flat_kv:
            return (*decoder_groups, *extras)
        attention_plane_bytes = {
            field.plane_id: field.payload_bytes
            for spec, fields in decoder_groups
            if spec.group_id == FULL_ATTENTION
            for field in fields
        }
        # A parent belongs to one cache group at a time, so a side group can
        # use a whole plane, and every plane holds at least its largest decoder
        # field. A recurrent state is many FP8 K pages wide.
        plane_capacity: dict[str, int] = {}
        for _, fields in decoder_groups:
            for field in fields:
                plane_capacity[field.plane_id] = max(
                    plane_capacity.get(field.plane_id, 0), field.payload_bytes
                )
        groups = list(decoder_groups)
        # Indices in groups of shared side groups wider than a K page somewhere.
        wider_than_k_page: list[int] = []
        for spec, fields in extras:
            plane_bytes: dict[str, int] = {}
            for field in sorted(fields, key=lambda field: field.field_id):
                offset = plane_bytes.get(field.plane_id, 0)
                size = field.element_size
                plane_bytes[field.plane_id] = (
                    offset + size - 1
                ) // size * size + field.payload_bytes
            compatible = plane_bytes.keys() <= attention_plane_bytes.keys() and all(
                size > 0 for size in plane_bytes.values()
            )
            if compatible:
                if spec.group_id == QWEN4_EXP_QSA_CACHE_GROUP:
                    # Exact strides need one packing ratio across all layers.
                    ratios = {
                        Fraction(attention_plane_bytes[plane], size)
                        for plane, size in plane_bytes.items()
                    }
                    compatible = len(ratios) == 1
                else:
                    compatible = all(
                        size <= plane_capacity[plane]
                        for plane, size in plane_bytes.items()
                    )
                    if compatible and any(
                        size > attention_plane_bytes[plane]
                        for plane, size in plane_bytes.items()
                    ):
                        wider_than_k_page.append(len(groups))
            groups.append((spec, fields if compatible else _own_planes(spec, fields)))
        # A pipeline stage allocates every plane its layers' fields touch,
        # whole (CacheMemoryPlan.narrow_to_layers), so a side field on a plane
        # its stage does not otherwise hold costs that stage the whole plane,
        # which can exceed the plane of its own that sharing saves. A group
        # that fits one K page per plane keeps the layout it always had; a
        # wider one shares only if no stage of this engine then holds more
        # bytes. Without PP, the one stage holds every plane anyway.
        for index in wider_than_k_page:
            spec, fields = groups[index]
            separate = groups.copy()
            separate[index] = (spec, _own_planes(spec, fields))
            if any(
                shared > own
                for shared, own in zip(
                    self._stage_bytes(groups), self._stage_bytes(separate), strict=True
                )
            ):
                groups = separate
        return tuple(groups)

    def _stage_bytes(self, groups: Sequence[CacheGroupDeclaration]) -> list[int]:
        """Bytes per parent that each pipeline stage of this engine holds."""
        parent = self.pack_groups(groups).bind(1)
        return [
            parent.narrow_to_layers(*window).resident_block_bytes
            for window in self._stage_cache_windows
        ]

    @override
    def _verify_workspace_field_suffixes(self) -> tuple[str, ...]:
        """Include PLE context rows in the speculative verify workspace."""
        return super()._verify_workspace_field_suffixes() + (".context",)


__all__ = ["Qwen4ExpRecipe"]
