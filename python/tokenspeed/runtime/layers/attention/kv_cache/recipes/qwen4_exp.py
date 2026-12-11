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

from tokenspeed.runtime.distributed.pp_stage import pp_target_cache_windows
from tokenspeed.runtime.layers.attention.configs.base import SoftmaxAttnConfig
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
from tokenspeed.runtime.layers.attention.kv_cache.recipes.ownership import (
    pipeline_cache_ownership,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    FLAT_KV_PLANE,
    CacheFieldSpec,
    CacheLayout,
    cache_dtype_name,
    cache_field_layer_id,
    pack,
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
from tokenspeed.runtime.utils.common import round_up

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

    @cached_property
    def _flat_kv(self) -> bool:
        """Whether the cache groups share one physical plane per stage."""
        if not self.server_args.qwen4_exp_flat_kv:
            return False
        draft_config = self.draft_attn_config
        if draft_config is not None and draft_config.kv_cache_mxfp8:
            raise NotImplementedError(
                "Qwen4-Exp FlatKV does not support MXFP8 draft scale addressing; "
                "pass --no-qwen4-exp-flat-kv to use the plane-based layout"
            )
        return True

    @property
    @override
    def _fp4_inline_scales(self) -> bool:
        # Each FlatKV atom must contain the payload and scales at the same ID.
        return self._flat_kv

    @cached_property
    @override
    def _num_state_groups(self) -> int:
        # FlatKV can fit every GDN layer in one parent instead of splitting
        # states to match the ordinary layout's K/V plane count.
        if self._flat_kv:
            return 1
        return super()._num_state_groups

    def _flat_groups(
        self, groups: Sequence[CacheGroupDeclaration]
    ) -> tuple[CacheGroupDeclaration, ...]:
        """Give each PP stage one shared plane in the global plan."""
        plane_by_layer = (
            {
                layer: f"{FLAT_KV_PLANE}.{stage}"
                for stage, (start, end) in enumerate(self._stage_cache_windows)
                for layer in range(start, end)
            }
            if self.server_args.mapping.has_pp
            else None
        )
        return tuple(
            (
                spec,
                tuple(
                    replace(
                        field,
                        plane_id=(
                            FLAT_KV_PLANE
                            if plane_by_layer is None
                            else plane_by_layer[cache_field_layer_id(field.field_id)]
                        ),
                        exact_page_stride=False,
                        page_stride_alignment_bytes=math.lcm(
                            field.page_stride_alignment_bytes,
                            (
                                field.payload_bytes
                                if spec.attn_kind == "full_history"
                                else field.element_size
                            ),
                        ),
                    )
                    for field in fields
                ),
            )
            for spec, fields in groups
        )

    @override
    def packing(self, groups: Sequence[CacheGroupDeclaration]) -> dict[str, int] | None:
        if not self._flat_kv:
            return None
        # Each plane is one stage. A group's block only carries that stage's
        # fields, packed in the same order as in the arena.
        by_plane: dict[str, dict[str, tuple[int, int]]] = {}
        for spec, fields in groups:
            for field in sorted(fields, key=lambda field: field.field_id):
                stage = by_plane.setdefault(field.plane_id, {})
                size, alignment = stage.get(spec.group_id, (0, 1))
                stage[spec.group_id] = (
                    round_up(size, field.element_size) + field.payload_bytes,
                    math.lcm(
                        alignment, field.element_size, field.page_stride_alignment_bytes
                    ),
                )

        # A stage can fill a parent with K/V blocks up to the size needed by
        # its largest local block, rounded to a whole aligned K/V block.
        # Mirrored schedulers need one K/V count across all its owners.
        parent_bytes_by_plane = {}
        kv_counts = []
        for plane_id, stage in by_plane.items():
            kv_size, kv_alignment = stage.get(FULL_ATTENTION, (1, 1))
            kv_stride = round_up(kv_size, kv_alignment)
            parent_alignment = math.lcm(
                kv_stride, *(align for _, align in stage.values())
            )
            parent_bytes = round_up(
                max(size for size, _ in stage.values()), parent_alignment
            )
            parent_bytes_by_plane[plane_id] = parent_bytes
            if FULL_ATTENTION in stage:
                kv_counts.append(parent_bytes // kv_stride)
        packing = {spec.group_id: 1 for spec, _ in groups}
        if kv_counts:
            packing[FULL_ATTENTION] = min(kv_counts)

        if len(by_plane) > 1:
            # With the common K/V count, size each plane for its own K/V
            # and one block of each side group. This can shrink a plane
            # whose K/V count fell when we reconciled the stages.
            seed = pack(
                groups,
                prefix_granularity=self.prefix_granularity,
                cache_blocks_per_lcm_block=packing,
                alignment=self.alignment,
                max_padding_fraction=self.max_padding_fraction,
            )
            parent_bytes_by_plane = dict(seed.plane_bytes)

        # Take the largest count fitting every plane that owns the group,
        # without changing the plane sizes needed for K/V and state.
        limits: dict[str, list[tuple[int, int]]] = {}
        for plane_id, parent_bytes in parent_bytes_by_plane.items():
            for group_id, (payload, alignment) in by_plane[plane_id].items():
                if group_id != FULL_ATTENTION:
                    limits.setdefault(group_id, []).append(
                        (parent_bytes // payload, parent_bytes // alignment)
                    )
        for group_id, constraints in limits.items():
            divisor = math.gcd(*(factor for _, factor in constraints))
            upper = min(divisor, *(count for count, _ in constraints))
            packing[group_id] = next(
                count for count in range(upper, 0, -1) if divisor % count == 0
            )
        return packing

    @override
    def parent_id_limit(self, layout: CacheLayout) -> int:
        """Bound physical page IDs and QSA sparse readers' int32 token slots."""
        limit = super().parent_id_limit(layout)
        if not self._flat_kv:
            return limit
        from tokenspeed.runtime.layers.attention.backends.paged.mha import (
            MHAAttnBackend,
        )
        from tokenspeed.runtime.layers.attention.backends.paged.qsa import (
            QSAAttnBackend,
        )

        specs = {spec.group_id: spec for spec in self._group_specs}
        packing = dict(layout.group_packing)
        qsa_layers = {layer for layer, _ in self._qsa_layers}
        for field in layout.fields:
            spec = specs[field.group_id]
            if spec.attn_kind != "full_history":
                # These tables retain raw scheduler IDs, bounded by the base recipe.
                continue
            kernel_page_size = spec.block_granularity
            if spec.group_id == FULL_ATTENTION:
                layer = cache_field_layer_id(field.field_id)
                config = (
                    self.attn_config
                    if layer < self.num_target_layers
                    else self.draft_attn_config
                )
                backend = QSAAttnBackend if layer in qsa_layers else MHAAttnBackend
                kernel_page_size = backend.resolve_kernel_page_size(
                    config, spec.block_granularity
                )
                if layer in qsa_layers:
                    # QSA selected-slot rows and TMA use int32 read addresses.
                    # This does not constrain a non-QSA side's int64 writes.
                    limit = min(
                        limit,
                        ((1 << 31) - spec.block_granularity)
                        * field.payload_bytes
                        // (
                            packing[field.group_id]
                            * spec.shard_count
                            * field.page_stride_bytes
                            * spec.block_granularity
                        ),
                    )
            ratio = spec.block_granularity // kernel_page_size
            atom_pages = field.page_stride_bytes // (field.payload_bytes // ratio)
            limit = min(
                limit,
                ((1 << 31) - ratio)
                // (packing[field.group_id] * spec.shard_count * atom_pages),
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

    def _qsa_fields(
        self,
    ) -> tuple[tuple[CacheFieldSpec, ...], tuple[CacheFieldSpec, ...]]:
        if not self._qsa_layers:
            return (), ()
        ratio = self._qsa_compress_ratio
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
            compressed_fields.append(
                CacheFieldSpec(
                    qsa_compressed_field(layer_id),
                    f"unit.{2 * unit}",
                    (QWEN4_EXP_QSA_COMPRESSED_ROWS_PER_PAGE, 1, index_dim),
                    cache_dtype_name(torch.bfloat16),
                )
            )
        return tuple(compressed_fields), tuple(recent_fields)

    @cached_property
    @override
    def qsa_bf16_scratch_plan(self) -> QSABf16ScratchPlan | None:
        """The QSA BF16 prefill scratch this engine reserves, or None.

        ``--enable-qsa-prefill-bf16-scratch`` reserves it for the target's
        QSA layers over an FP8 cache, sized by the prefill chunk; where large
        prefill calls read the FP8 cache directly (SM107), only the output is
        reserved. The decode role, whose prompts arrive by transfer, runs no
        prefill and reserves nothing.
        """
        server_args = self.server_args
        if (
            not server_args.enable_qsa_prefill_bf16_scratch
            or server_args.disaggregation_mode == "decode"
        ):
            return None
        # Imported here: the QSA package imports the attention backends.
        from tokenspeed_kernel.ops.attention.qsa import qsa_prefill_reads_fp8_cache

        from tokenspeed.runtime.layers.attention.qsa.bf16_scratch import (
            MIN_ROWS,
            plan_qsa_bf16_scratch,
        )

        config = self.attn_config
        if not self._qsa_target_layers:
            raise ValueError(
                "--enable-qsa-prefill-bf16-scratch needs a model with QSA layers"
            )
        if config.kv_cache_dtype is not torch.float8_e4m3fn or config.kv_cache_mxfp8:
            raise ValueError(
                "--enable-qsa-prefill-bf16-scratch needs --kv-cache-dtype fp8_e4m3"
            )
        chunk = int(server_args.chunked_prefill_size)
        if chunk <= 0:
            # The scratch holds the rows of one prefill chunk.
            raise ValueError(
                "--enable-qsa-prefill-bf16-scratch needs chunked prefill: set "
                f"--chunked-prefill-size to at least {MIN_ROWS}"
            )
        spec = config.component(SoftmaxAttnConfig)
        kv_heads = max(spec.num_kv_heads // spec.attn_tp_size, 1)
        q_heads = spec.num_attention_heads // spec.attn_tp_size
        return plan_qsa_bf16_scratch(
            context_len=config.context_len,
            max_rows=chunk,
            # The full-attention group's block span, which its leaf runs at.
            page_size=config.kernel_page_size or self.prefix_granularity,
            kv_heads=kv_heads,
            head_dim=spec.head_dim,
            q_heads=q_heads,
            reads_fp8_cache=qsa_prefill_reads_fp8_cache(q_heads, kv_heads),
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
        if self._flat_kv:
            return self._flat_groups((*decoder_groups, *extras))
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

    @cached_property
    def _stage_cache_windows(self) -> tuple[tuple[int, int], ...]:
        """Each pipeline stage's resident cache layers, as the runtime assigns them.

        The last stage also holds the draft layers. Every rank derives the same
        windows, so all ranks plan one layout.
        """
        num_target_layers = len(self.layer_types) - self.num_draft_layers
        owners = pipeline_cache_ownership(
            num_target_layers,
            self.num_draft_layers,
            pp_target_cache_windows(
                self.server_args.mapping, self.model_config, num_target_layers
            ),
        )
        return tuple(owner.resident_cache_window for owner in owners)

    def _stage_bytes(self, groups: Sequence[CacheGroupDeclaration]) -> list[int]:
        """Bytes per parent that each pipeline stage of this engine holds."""
        parent = pack(
            groups,
            prefix_granularity=self.prefix_granularity,
            cache_blocks_per_lcm_block=self.packing(groups),
            alignment=self.alignment,
            max_padding_fraction=self.max_padding_fraction,
        ).bind(1)
        return [
            parent.narrow_to_layers(*window).resident_block_bytes
            for window in self._stage_cache_windows
        ]

    @override
    def _verify_workspace_field_suffixes(self) -> tuple[str, ...]:
        """Include PLE context rows in the speculative verify workspace."""
        return super()._verify_workspace_field_suffixes() + (".context",)


__all__ = ["Qwen4ExpRecipe"]
