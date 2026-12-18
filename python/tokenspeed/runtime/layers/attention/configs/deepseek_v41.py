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

from dataclasses import dataclass

import torch
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.layers.attention.configs.base import (
    AttnConfig,
    SoftmaxAttnConfig,
    model_wide_kwargs,
    resolve_speculative_num_tokens,
)
from tokenspeed.runtime.layers.attention.deepseek_v41_geometry import (
    V41_CACHE_FORMATS,
    v41_layer_mapping,
    v41_prefill_kv_workspace_rows,
)
from tokenspeed.runtime.utils.env import envs


def is_deepseek_v41_config(hf_config) -> bool:
    """Recognize the text or composite V4.1 configuration at the attention boundary."""
    text = getattr(hf_config, "text_config", hf_config)
    return getattr(text, "model_type", None) in (
        "deepseek_v41",
        "deepseek_v41_text",
    ) or ("DeepseekV41ForCausalLM" in (getattr(hf_config, "architectures", None) or ()))


@dataclass(kw_only=True)
class DeepseekV41Config(SoftmaxAttnConfig):
    disaggregation_mode: str
    compress_ratios: tuple[int, ...]
    kv_owners: tuple[int, ...]
    index_sources: tuple[int, ...]
    candidate_source: int
    index_topk: int
    index_n_heads: int
    candidate_topk: int
    candidate_block_size: int
    max_query_tokens: int
    cache_format: str
    attention_query_swa_min_tokens: int
    attention_query_min_tokens: int
    attention_query_rank: int
    attention_query_group: tuple[int, ...]
    indexer_query_rank: int
    indexer_query_group: tuple[int, ...]

    @classmethod
    def generate(cls, server_args, model_config, is_draft: bool) -> AttnConfig:
        if is_draft:
            raise NotImplementedError(
                "V4.1 FlatKV config describes target attention only"
            )
        if server_args.mapping.attn.kvp_size > 1:
            if server_args.disaggregation_mode not in ("null", "prefill", "decode"):
                raise ValueError("V4.1 KVP requires aggregate, prefill or decode role")
            if server_args.speculative_algorithm not in (None, "DSPARK"):
                raise ValueError("V4.1 KVP supports DSpark speculation only")
            if not server_args.disable_prefill_graph or server_args.enable_mixed_batch:
                raise ValueError(
                    "V4.1 KVP requires eager prefill without mixed batches"
                )
        verify_width = (
            resolve_speculative_num_tokens(
                server_args, is_draft, sample_from_anchor=False
            )
            if server_args.speculative_algorithm is not None
            else 1
        )
        if verify_width < 1:
            raise ValueError("V4.1 verify width must be positive")
        if (
            server_args.disaggregation_mode != "null"
            and int(server_args.disaggregation_layerwise_interval) != 0
        ):
            # forward_v41 writes its cache outside AttentionBackend.forward, so
            # no per-layer cache step is recorded for the layerwise sender.
            raise NotImplementedError(
                "DeepSeek V4.1 PD transfers the cache after the prompt completes; "
                "pass --disaggregation-layerwise-interval 0"
            )
        kwargs = model_wide_kwargs(
            server_args,
            model_config,
            is_draft,
            kv_cache_dtype=torch.uint8,
            kv_cache_mxfp8=False,
            draft_block_decode=False,
            speculative_num_draft_tokens=verify_width,
            # V4.1 publishes packed KV from gathered projections, so its
            # draft computes the target's query-context shard too.
            shards_query_context=True,
        )
        hf = getattr(model_config.hf_config, "text_config", model_config.hf_config)
        ratios = tuple(
            int(r) for r in hf.compress_ratios[: model_config.num_attention_layers]
        )
        owners, sources = v41_layer_mapping(
            ratios,
            tuple(hf.kv_source_layers),
            tuple(hf.index_source_layers),
            int(hf.candidate_source_layer),
        )
        query_size = server_args.deepseek_v41_indexer_query_parallel_size
        attn = server_args.mapping.attn
        if query_size not in (1, attn.tp_size):
            raise ValueError(
                "V4.1 indexer query parallel size must be 1 or attention TP"
            )
        if attn.has_head_tp:
            # The model shards heads over head TP without a head/token
            # exchange, which is only correct for ranks holding the same rows.
            raise ValueError(
                "V4.1 does not support --attn-head-tp-size; its heads shard "
                "over attention TP, or are replicated under model QCP"
            )
        if attn.has_qcp:
            if server_args.disaggregation_mode != "prefill":
                raise ValueError(
                    "V4.1 model QCP currently requires the PD prefill role"
                )
            if (
                not server_args.disable_prefill_graph
                or server_args.enable_mixed_batch
                or server_args.speculative_algorithm not in (None, "DSPARK")
                or server_args.mapping.has_pp
            ):
                raise ValueError(
                    "V4.1 model QCP requires eager pure prefill without PP; only DSpark speculation is supported"
                )
            if (
                query_size != 1
                or server_args.deepseek_v41_attention_query_parallel_size != 1
            ):
                raise ValueError(
                    "V4.1 model QCP cannot combine with operator-level QCP"
                )
        query_rank = attn.tp_rank if query_size > 1 else 0
        query_group = (
            attn.tp_group if query_size > 1 else (attn.tp_group[attn.tp_rank],)
        )
        attention_swa_min_tokens = (
            server_args.deepseek_v41_attention_query_swa_min_tokens
        )
        if attention_swa_min_tokens < 1:
            raise ValueError("V4.1 SWA attention query minimum tokens must be positive")
        attention_min_tokens = server_args.deepseek_v41_attention_query_min_tokens
        if attention_min_tokens < 1:
            raise ValueError("V4.1 attention query minimum tokens must be positive")
        attention_size = server_args.deepseek_v41_attention_query_parallel_size
        if attention_size not in (1, attn.tp_size):
            raise ValueError(
                "V4.1 attention query parallel size must be 1 or attention TP"
            )
        if attention_size > 1 and not server_args.disable_prefill_graph:
            raise ValueError(
                "V4.1 attention query exchange requires --disable-prefill-graph"
            )
        attention_group = (
            attn.tp_group if attention_size > 1 else (attn.tp_group[attn.tp_rank],)
        )
        spec = cls(
            backend_name="deepseek_v41",
            disaggregation_mode=server_args.disaggregation_mode,
            num_attention_heads=model_config.num_attention_heads,
            num_kv_heads=1,
            head_dim=int(hf.head_dim),
            attn_tp_size=attn.head_tp_size,
            attention_query_swa_min_tokens=attention_swa_min_tokens,
            attention_query_min_tokens=attention_min_tokens,
            attention_query_rank=attn.tp_rank if attention_size > 1 else 0,
            attention_query_group=attention_group,
            indexer_query_rank=query_rank,
            indexer_query_group=query_group,
            cache_layer_types=("sliding_attention",) * len(ratios),
            sliding_window_tokens=int(hf.sliding_window),
            compress_ratios=ratios,
            kv_owners=owners,
            index_sources=sources,
            candidate_source=int(hf.candidate_source_layer),
            index_topk=int(hf.index_topk),
            index_n_heads=int(hf.index_n_heads),
            candidate_topk=int(hf.candidate_topk_blocks),
            candidate_block_size=int(hf.candidate_block_size),
            # Mixed batches share the scheduler's total token budget; decode
            # capture must also fit the full padded request batch at verify width.
            max_query_tokens=max(
                int(server_args.chunked_prefill_size), kwargs["max_bs"] * verify_width
            ),
            # The cache rows are the checkpoint's own V4.1 encoding wherever a
            # reader exists for them. Hopper's FlashMLA reads the V4 layout but
            # not V4.1, and the portable kernels read either, so sm90 stores the
            # wider V4 rows and trades token capacity for the native reader.
            cache_format="v4" if current_platform().is_hopper else "v41",
        )
        return AttnConfig(
            components=(spec,),
            kernel_page_size=64,
            **kwargs,
        )

    def prefill_kv_workspace_rows(self, context_len: int) -> int:
        """Rows to reserve and allocate for this engine's BF16 prefill gather."""
        if self.disaggregation_mode == "decode":
            return 0
        return v41_prefill_kv_workspace_rows(
            context_len, self.max_query_tokens, self.kv_owners, self.compress_ratios
        )

    def prefill_kv_fp8(self) -> bool:
        """Whether prefill attention also keeps an E4M3 copy of the prefill KV
        workspace.

        Returns:
            True when ``TOKENSPEED_DSV41_PREFILL_FP8`` is on and a kernel takes
            this rank's query heads over E4M3 rows.
        """
        if not envs.TOKENSPEED_DSV41_PREFILL_FP8.get():
            return False
        from tokenspeed_kernel.ops.attention import dsv41

        return dsv41.supports_e4m3_prefill_workspace(
            self.num_attention_heads // self.attn_tp_size
        )

    def row_layout(self):
        """Return the row widths and packing tables this cache format uses."""
        layout = V41_CACHE_FORMATS.get(self.cache_format)
        if layout is None:
            raise ValueError(
                f"unsupported V4.1 cache format: {self.cache_format!r}; "
                f"expected one of {sorted(V41_CACHE_FORMATS)}"
            )
        return layout

    def cache_cell_size(self, config: AttnConfig) -> int:
        return self.row_layout().swa_row_bytes
