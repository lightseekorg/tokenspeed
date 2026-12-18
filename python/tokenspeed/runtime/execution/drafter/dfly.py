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

"""Hy4-flash DFly2 block-parallel drafter sharing target DSA KV and top-k picks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from typing_extensions import override

from tokenspeed.runtime.configs.hy4_flash_config import HYV4FlashDFlyConfig
from tokenspeed.runtime.execution.drafter.base import BaseDrafter
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.backends.hy4_flash import (
    Hy4FlashCacheGroupRouter,
)
from tokenspeed.runtime.layers.attention.kv_cache.hybrid_hy4_flash import (
    HybridHy4FlashTokenToKVPool,
)
from tokenspeed.runtime.layers.logits_processor import LogitsMetadata
from tokenspeed.runtime.models.hy4_flash_dfly import HYV4FlashForCausalLMDFly
from tokenspeed.runtime.utils import get_colorful_logger
from tokenspeed.runtime.utils.nvtx import nvtx_range
from tokenspeed.runtime.utils.spec_block_geometry import (
    read_checkpoint_block_size,
    validate_block_widths,
)

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.model_runner import ModelRunner
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput

logger = get_colorful_logger(__name__)


def _resolve_dfly_block_geometry(
    cfg: HYV4FlashDFlyConfig, spec_num_tokens: int
) -> tuple[int, int]:
    """Validate and return ``(verify_width, draft_block_size)`` for DFly2.

    DFly2 uses ``sample_from_anchor=False``: slot 0 holds the target's bonus
    token ``x_a`` and slots ``1..verify_width-1`` predict ``draft_block_size =
    verify_width - 1`` draft tokens.
    """
    verify_width = int(spec_num_tokens)
    if verify_width < 2:
        raise ValueError(
            "DFLY block drafting requires speculative_num_draft_tokens >= 2 "
            f"(anchor + at least one draft token); got {verify_width}."
        )
    draft_block_size = verify_width - 1
    ckpt_block_size = read_checkpoint_block_size(cfg)
    if ckpt_block_size is not None:
        validate_block_widths(
            "DFLY",
            ckpt_block_size,
            draft_block_size,
            verify_width,
            allow_shorter=True,
        )
    return verify_width, draft_block_size


def materialize_dense_context_slots(
    page_table: torch.Tensor,
    ctx_lens: torch.Tensor,
    *,
    page_size: int,
    max_ctx_len: int,
) -> torch.Tensor:
    """Expand paged ``page_table [B, max_pages]`` into ``[B, max_ctx_len]`` int32 slots.

    Positions ``>= ctx_lens[b]`` are filled with ``-1``.
    """
    bsz = ctx_lens.shape[0]
    device = ctx_lens.device
    if max_ctx_len <= 0:
        return torch.empty((bsz, 0), dtype=torch.int32, device=device)
    pos = torch.arange(max_ctx_len, dtype=torch.int64, device=device)
    page_idx = torch.div(pos, page_size, rounding_mode="floor").clamp(
        max=page_table.shape[1] - 1
    )
    page_off = torch.remainder(pos, page_size)
    pages = page_table[:, page_idx].to(torch.int64)
    slots = (pages * page_size + page_off.unsqueeze(0)).to(torch.int32)
    valid = pos.unsqueeze(0) < ctx_lens.to(torch.int64).unsqueeze(1)
    return torch.where(valid, slots, torch.full_like(slots, -1))


class DFly(BaseDrafter):
    """Hy4-flash DFly2 drafter sharing target DSA KV cache and top-k index picks."""

    spec_algorithm = "DFLY"
    shares_target_embed_head = True
    supports_speculative_sampling = True
    drafts_from_vocab_shard = False

    def __init__(
        self,
        spec_num_tokens: int,
        spec_num_steps: int,
        draft_model_runner: ModelRunner,
        attn_backend: AttentionBackend | None = None,
        token_to_kv_pool: CachePool | None = None,
        runtime_states: RuntimeStates | None = None,
        input_buffers: InputBuffers | None = None,
        vocab_size: int | None = None,
    ) -> None:
        super().__init__(
            spec_num_tokens,
            spec_num_steps,
            draft_model_runner,
            runtime_states=runtime_states,
            input_buffers=input_buffers,
            attn_backend=attn_backend,
            token_to_kv_pool=token_to_kv_pool,
            vocab_size=vocab_size,
        )
        draft_model = draft_model_runner.model
        if not isinstance(draft_model, HYV4FlashForCausalLMDFly):
            raise TypeError(
                f"DFLY drafter requires HYV4FlashForCausalLMDFly, got {type(draft_model).__name__}"
            )
        self.draft_model: HYV4FlashForCausalLMDFly = draft_model
        self.model = draft_model.model
        self.dfly_config: HYV4FlashDFlyConfig = draft_model.config
        self.device = draft_model_runner.device

        self.verify_width, self.draft_block_size = _resolve_dfly_block_geometry(
            self.dfly_config, spec_num_tokens
        )
        self.target_kv_layers = tuple(int(x) for x in self.dfly_config.target_kv_layers)
        self.target_index_layers = tuple(
            int(x) for x in self.dfly_config.target_index_layer
        )
        self.target_index_topk = int(self.dfly_config.target_index_topk)
        self.target_model: torch.nn.Module | None = None
        self.lm_head: torch.nn.Module | None = draft_model.lm_head
        self.logits_processor = draft_model.logits_processor
        self.is_mrope = True

        max_bs = int(self.input_buffers.max_bs) if self.input_buffers is not None else 1
        self.next_tokens_buf = torch.zeros(
            (max_bs, self.verify_width), dtype=torch.int32, device=self.device
        )

    @override
    def wire_target(self, target_model: torch.nn.Module) -> None:
        if target_model.logits_processor.dp_lm_head_tp:
            raise ValueError(
                "DFLY does not support --lm-head-tp-size > 1 with attention DP"
            )
        self.target_model = target_model
        self.lm_head = target_model.lm_head
        self.logits_processor = target_model.logits_processor
        if self.draft_model.lm_head is not target_model.lm_head:
            embed, _ = target_model.get_embed_and_head()
            self.draft_model.set_embed_and_head_module(embed, target_model.lm_head)

    @override
    def require_full_draft_logits(self) -> None:
        if self.logits_processor is not None:
            self.logits_processor.require_full_vocab_logits()

    @override
    def idle_forward_global_num_tokens(
        self,
        global_num_tokens: list[int],
        global_bs: list[int],
        *,
        global_num_decodes: list[int],
    ) -> list[list[int]]:
        del global_num_tokens, global_bs, global_num_decodes
        # HYV4FlashDFlyModel replicates its layers across attention DP ranks, so
        # idle DP ranks participate in no cross-DP draft collectives.
        return []

    def _project_step_logits(self, corrected_hidden: torch.Tensor) -> torch.Tensor:
        """Return one column per valid global token for both DFly selection modes."""
        head = self.lm_head
        processor = self.logits_processor
        if head is None or processor is None:
            raise RuntimeError(
                "DFLY drafter has no bound target lm_head or logits_processor"
            )
        # Reusing the plain TP gather buffer across slots requires every peer
        # to have consumed its previous logits. With hidden correction, the
        # embedding all-reduce on the same group orders those reads.
        require_full_vocab = (
            processor.do_argmax
            or self.draft_sampler is not None
            or (
                processor.tp_size > 1
                and (
                    self.model.hidden_correction is None
                    or self.model.embed_tokens.tp_group != processor.tp_group
                )
            )
        )
        metadata = LogitsMetadata(forward_mode=ForwardMode.DECODE, query_shard=None)
        logits = processor._get_logits(
            corrected_hidden,
            head,
            metadata,
            require_full_vocab=require_full_vocab,
        )
        if self.vocab_size is not None and self.vocab_size < logits.shape[1]:
            return logits[:, : self.vocab_size]
        return logits

    def propose_chain(
        self,
        draft_hidden: torch.Tensor,
        anchor_tokens: torch.Tensor,
        *,
        out_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run DFly2 sequential ``hidden_correction`` chain walk over ``[B, block, D]``.

        Slot 0 is populated with ``anchor_tokens`` (``x_a``). For each subsequent
        slot ``j = 1..block_size-1``, ``hidden_correction`` conditions on the
        embedding of the preceding token (``x_a`` for ``j=1``, or proposal
        ``j-1`` for ``j>=2``), projects through the shared target FP32 LM head,
        and selects either the greedy argmax or a speculative sample.
        """
        bsz, block_size, _ = draft_hidden.shape
        proposals = (
            out_tokens
            if out_tokens is not None
            else torch.empty(
                (bsz, block_size), dtype=torch.int32, device=draft_hidden.device
            )
        )
        prev_token = anchor_tokens.to(torch.int32)
        proposals[:, 0] = prev_token

        sampler = self.draft_sampler
        for slot in range(1, block_size):
            corrected = self.model.correct_hidden(draft_hidden[:, slot, :], prev_token)
            logits = self._project_step_logits(corrected)
            if sampler is not None:
                # FlashInfer softmax requires dense rows after vocabulary slicing.
                next_tok = sampler.propose(logits.contiguous(), step=slot - 1).to(
                    torch.int32
                )
            else:
                next_tok = logits.argmax(dim=-1).to(torch.int32)
            proposals[:, slot] = next_tok
            prev_token = next_tok

        return proposals

    def _build_round_inputs(
        self,
        base_ctx: ForwardContext,
        hidden_states: torch.Tensor,
        output_tokens: torch.Tensor,
        accept_lengths: torch.Tensor,
    ) -> tuple[
        torch.Tensor,  # anchor_tokens [bs]
        torch.Tensor,  # prev_hidden [bs, D]
        torch.Tensor,  # last_row_indices [bs]
        torch.Tensor,  # ctx_lens [bs] (number of committed target KV tokens < anchor)
        torch.Tensor,  # block_positions [3, bs, verify_width]
    ]:
        """Extract anchor tokens, last-accepted hidden rows, ctx lens, and 3D block positions."""
        bs = base_ctx.bs
        num_extends = base_ctx.num_extends
        num_prefill_outputs = base_ctx.output_layout.num_prefill_outputs
        num_decodes = bs - num_extends
        verify_width = self.verify_width
        device = output_tokens.device

        anchor_tokens = torch.zeros((bs,), dtype=torch.int32, device=device)
        last_rows = torch.zeros((bs,), dtype=torch.int64, device=device)
        ctx_lens = torch.zeros((bs,), dtype=torch.int32, device=device)

        seq_lens = self.input_buffers.seq_lens_buf[:bs].to(torch.int32)

        if num_prefill_outputs > 0:
            anchor_tokens[:num_prefill_outputs] = output_tokens[
                :num_prefill_outputs
            ].to(torch.int32)
            if base_ctx.gather_ids is None:
                raise RuntimeError(
                    "DFLY extend round requires base_ctx.gather_ids for last-token rows"
                )
            last_rows[:num_prefill_outputs] = base_ctx.gather_ids[
                :num_prefill_outputs
            ].to(torch.int64)
            ctx_lens[:num_prefill_outputs] = seq_lens[:num_prefill_outputs]

        if num_decodes > 0:
            dec_accept = (
                accept_lengths[num_extends:bs]
                .to(torch.int64)
                .clamp(min=1, max=verify_width)
            )
            dec_arange = torch.arange(num_decodes, dtype=torch.int64, device=device)
            out_idx = num_prefill_outputs + dec_arange * verify_width + (dec_accept - 1)
            anchor_tokens[num_extends:bs] = output_tokens[out_idx].to(torch.int32)

            prefill_tokens = base_ctx.input_num_tokens - num_decodes * verify_width
            last_rows[num_extends:bs] = (
                prefill_tokens + dec_arange * verify_width + (dec_accept - 1)
            )
            ctx_lens[num_extends:bs] = (
                seq_lens[num_extends:bs] - verify_width + dec_accept.to(torch.int32)
            ).clamp_min(0)

        prev_hidden = hidden_states.index_select(0, last_rows)

        # Build 3D M-RoPE positions for the verify_width draft block slots:
        # slot k sits at last_accepted_pos + (k + 1) across all 3 M-RoPE axes.
        offsets = torch.arange(
            1, verify_width + 1, dtype=torch.int64, device=device
        ).view(1, 1, verify_width)
        if self.is_mrope and self.input_buffers.mrope_positions_buf is not None:
            last_pos_3d = self.input_buffers.mrope_positions_buf[:, last_rows].to(
                torch.int64
            )
            # Advance all 3 axes uniformly from max_pos + 1 (matching target decode
            # M-RoPE even when a prompt ends directly on a vision token).
            last_pos_3d = last_pos_3d.amax(dim=0, keepdim=True).expand(3, -1)
        else:
            last_pos_1d = self.input_buffers.positions_buf[last_rows].to(torch.int64)
            last_pos_3d = last_pos_1d.unsqueeze(0).expand(3, -1)
        block_positions = last_pos_3d.unsqueeze(-1) + offsets  # [3, bs, verify_width]
        return anchor_tokens, prev_hidden, last_rows, ctx_lens, block_positions

    def _resolve_context_slots_per_layer(
        self,
        base_ctx: ForwardContext,
        last_rows: torch.Tensor,
        ctx_lens: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Build per-layer ``(ctx_slots [B, K], ctx_lens [B])`` against target DSA KV.

        During decode (including CUDA-graph capture and replay), every target DSA
        layer unconditionally runs ``CompressedIndexer.select_decode`` and records
        fixed-width ``[num_tokens, index_topk]`` global slots (``-1`` padded). We
        consume those directly with zero host synchronization so decode CUDA graphs
        capture cleanly. Only eager extend rounds where a short prompt took the
        dense prefill path (no recorded ``shared_topk``) expand from ``page_table``.
        """
        router = base_ctx.attn_backend
        if not isinstance(router, Hy4FlashCacheGroupRouter):
            raise TypeError(
                "DFLY requires Hy4FlashCacheGroupRouter as target attn_backend, "
                f"got {type(router).__name__}"
            )
        bs = base_ctx.bs
        num_extends = base_ctx.num_extends
        num_prefill_outputs = base_ctx.output_layout.num_prefill_outputs
        num_decodes = bs - num_extends
        prefill_tokens = base_ctx.input_num_tokens - num_decodes * self.verify_width

        dense_extend_slots: torch.Tensor | None = None

        def _get_dense_extend_slots() -> torch.Tensor:
            nonlocal dense_extend_slots
            if dense_extend_slots is None:
                dsa_view = router.group_view("dsa", bs)
                ext_page_table = dsa_view.page_table[:num_extends]
                ext_ctx_lens = ctx_lens[:num_extends]
                host_max_ctx = router.dsa_prefill_max_context_len(num_extends)
                if host_max_ctx is not None:
                    capped = min(host_max_ctx, self.target_index_topk)
                elif ext_ctx_lens.device.type == "cpu":
                    capped = min(
                        int(ext_ctx_lens.max().item()) if num_extends > 0 else 0,
                        self.target_index_topk,
                    )
                else:
                    # Avoid GPU->CPU sync when host lengths are unavailable;
                    # materialize_dense_context_slots masks slots >= ctx_lens to -1.
                    capped = min(
                        int(ext_page_table.shape[1]) * int(dsa_view.kernel_page_size),
                        self.target_index_topk,
                    )
                dense_extend_slots = materialize_dense_context_slots(
                    ext_page_table,
                    ext_ctx_lens.clamp(max=capped),
                    page_size=dsa_view.kernel_page_size,
                    max_ctx_len=capped,
                )
            return dense_extend_slots

        ctx_slots_per_layer: list[torch.Tensor] = []
        ctx_lens_per_layer: list[torch.Tensor] = []

        try:
            for idx_layer in self.target_index_layers:
                decode_topk = router.get_shared_topk_slots(idx_layer)
                prefill_topk = router.get_shared_prefill_topk_slots(idx_layer)

                if num_extends == 0:
                    # Pure decode (CUDA-graph safe, zero host sync): last_rows are decode-local.
                    if decode_topk is None or decode_topk.shape[0] == 0:
                        raise RuntimeError(
                            f"DFLY decode round missing recorded shared top-k slots for layer {idx_layer}"
                        )
                    selected = decode_topk.index_select(0, last_rows).to(torch.int32)
                    valid_counts = (selected >= 0).sum(dim=-1, dtype=torch.int32)
                    ctx_slots_per_layer.append(selected)
                    ctx_lens_per_layer.append(valid_counts)
                    continue

                if prefill_topk is not None and prefill_topk.shape[0] > 0:
                    ext_selected = torch.full(
                        (num_extends, prefill_topk.shape[1]),
                        -1,
                        dtype=torch.int32,
                        device=last_rows.device,
                    )
                    if num_prefill_outputs > 0:
                        ext_selected[:num_prefill_outputs] = prefill_topk.index_select(
                            0, last_rows[:num_prefill_outputs]
                        ).to(torch.int32)
                    ext_counts = (ext_selected >= 0).sum(dim=-1, dtype=torch.int32)
                else:
                    ext_selected = _get_dense_extend_slots()
                    ext_counts = (
                        ctx_lens[:num_extends]
                        .clamp(max=ext_selected.shape[1])
                        .to(torch.int32)
                    )
                    if num_prefill_outputs < num_extends:
                        ext_selected = ext_selected.clone()
                        ext_selected[num_prefill_outputs:] = -1
                        ext_counts = ext_counts.clone()
                        ext_counts[num_prefill_outputs:] = 0

                if num_decodes == 0:
                    ctx_slots_per_layer.append(ext_selected)
                    ctx_lens_per_layer.append(ext_counts)
                    continue

                # Mixed extend + decode batch: decode_topk is indexed relative to prefill_tokens.
                if decode_topk is None or decode_topk.shape[0] == 0:
                    raise RuntimeError(
                        f"DFLY mixed round missing recorded decode top-k slots for layer {idx_layer}"
                    )
                dec_local_rows = last_rows[num_extends:bs] - prefill_tokens
                dec_selected = decode_topk.index_select(0, dec_local_rows).to(
                    torch.int32
                )
                dec_counts = (dec_selected >= 0).sum(dim=-1, dtype=torch.int32)

                width = max(ext_selected.shape[1], dec_selected.shape[1])
                combined = torch.full(
                    (bs, width), -1, dtype=torch.int32, device=last_rows.device
                )
                if ext_selected.shape[1] > 0:
                    combined[:num_extends, : ext_selected.shape[1]] = ext_selected
                if dec_selected.shape[1] > 0:
                    combined[num_extends:bs, : dec_selected.shape[1]] = dec_selected
                ctx_slots_per_layer.append(combined)
                ctx_lens_per_layer.append(torch.cat((ext_counts, dec_counts), dim=0))
        finally:
            router.clear_shared_prefill_topk_slots()
        return ctx_slots_per_layer, ctx_lens_per_layer

    @override
    @nvtx_range("drafter:dfly", color="purple")
    def run(
        self,
        base_ctx: ForwardContext,
        logits_output: LogitsProcessorOutput,
        output_tokens: torch.Tensor,
        accept_lengths: torch.Tensor,
    ) -> torch.Tensor:
        if self.target_model is None:
            raise RuntimeError("DFLY drafter is not bound to the target model.")
        if logits_output.hidden_states is None:
            raise RuntimeError(
                "DFLY requires target post-norm final hidden states in logits_output.hidden_states."
            )
        pool = base_ctx.token_to_kv_pool
        if not isinstance(pool, HybridHy4FlashTokenToKVPool):
            raise TypeError(
                "DFLY requires HybridHy4FlashTokenToKVPool as target token_to_kv_pool, "
                f"got {type(pool).__name__}"
            )
        if self.draft_sampler is not None:
            self.draft_sampler.prepare_round(
                accept_lengths, num_extends=base_ctx.num_extends
            )

        bs = base_ctx.bs
        next_tokens = self.next_tokens_buf[:bs]
        if bs == 0:
            return next_tokens

        (
            anchor_tokens,
            prev_hidden,
            last_rows,
            ctx_lens,
            block_positions,
        ) = self._build_round_inputs(
            base_ctx, logits_output.hidden_states, output_tokens, accept_lengths
        )
        ctx_slots_per_layer, ctx_lens_per_layer = self._resolve_context_slots_per_layer(
            base_ctx, last_rows, ctx_lens
        )
        draft_hidden = self.model.forward_with_target_kv(
            anchor_tokens=anchor_tokens,
            prev_hidden=prev_hidden,
            draft_positions=block_positions,
            target_kv_pool=pool,
            ctx_slots_per_layer=ctx_slots_per_layer,
            ctx_lens_per_layer=ctx_lens_per_layer,
            block_size=self.verify_width,
        )
        return self.propose_chain(draft_hidden, anchor_tokens, out_tokens=next_tokens)

    @override
    def draft(self, *args, **kwargs) -> torch.Tensor | None:
        raise RuntimeError(
            "DFLY drafts through run() with target KV and hidden captures."
        )


__all__ = [
    "DFly",
    "materialize_dense_context_slots",
]
