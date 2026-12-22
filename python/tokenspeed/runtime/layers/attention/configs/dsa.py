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

from dataclasses import dataclass, replace
from typing import ClassVar

import torch
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig
from tokenspeed.runtime.layers.attention.kernel_page_sizes import (
    DSA_SPARSE_PAGE_SIZE,
)
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.server_args import ServerArgs

_INDEX_K_FP8_GROUP_SIZE = 128
_INDEX_K_SCALE_BYTES = torch._utils._element_size(torch.float32)

# Storage of the indexer's key rows (``tokenspeed_kernel`` DSA README, "Index-K
# plane formats"): ``fp8_scaled`` packs FP8 keys with one fp32 scale per 128
# elements into uint8 rows and is what the in-tree scoring leaves read;
# ``bf16`` keeps the keys as the indexer produced them, no scale plane. The
# model config selects one (``index_k_format``); the pool writes exactly that
# layout and the top-k facades read it off the plane's dtype, so a plane is
# never converted on the way in or out. ``mxfp4`` packs E2M1 keys with one
# UE8M0 scale per 32 elements (DSV4.1's 68-byte index rows) into uint8 rows;
# its dtype is fp8_scaled's, so every reader names it explicitly.
INDEX_K_FORMATS = ("fp8_scaled", "bf16", "mxfp4")
_INDEX_K_PLANE_DTYPES = {
    "fp8_scaled": torch.uint8,
    "bf16": torch.bfloat16,
    "mxfp4": torch.uint8,
}
_INDEX_K_MXFP4_GROUP_SIZE = 32


def index_k_plane_dtype(index_k_format: str) -> torch.dtype:
    """The storage dtype of an index-K plane in ``index_k_format``."""
    if index_k_format not in _INDEX_K_PLANE_DTYPES:
        raise ValueError(
            f"index_k_format must be one of {list(INDEX_K_FORMATS)}, got "
            f"{index_k_format!r}"
        )
    return _INDEX_K_PLANE_DTYPES[index_k_format]


def dsa_index_k_row_bytes(index_head_dim: int) -> int:
    """Bytes of one ``fp8_scaled`` index-K row (FP8 keys plus fp32 scales)."""
    if index_head_dim <= 0 or index_head_dim % _INDEX_K_FP8_GROUP_SIZE != 0:
        raise ValueError(
            f"DSA index_head_dim must be a positive multiple of {_INDEX_K_FP8_GROUP_SIZE}, got {index_head_dim}"
        )
    return (
        index_head_dim
        + index_head_dim // _INDEX_K_FP8_GROUP_SIZE * _INDEX_K_SCALE_BYTES
    )


def index_k_row_bytes(index_head_dim: int, index_k_format: str) -> int:
    """Bytes of one index-K row in ``index_k_format``."""
    if index_k_format == "fp8_scaled":
        return dsa_index_k_row_bytes(index_head_dim)
    if index_k_format == "mxfp4":
        if index_head_dim <= 0 or index_head_dim % _INDEX_K_MXFP4_GROUP_SIZE:
            raise ValueError(
                f"mxfp4 index_head_dim must be a positive multiple of "
                f"{_INDEX_K_MXFP4_GROUP_SIZE}, got {index_head_dim}"
            )
        return index_head_dim // 2 + index_head_dim // _INDEX_K_MXFP4_GROUP_SIZE
    return index_head_dim * torch._utils._element_size(
        index_k_plane_dtype(index_k_format)
    )


def dsa_history_gather_workspace_rows(max_model_len: int, *, page_size: int) -> int:
    """Rows of the query-context-parallel history gather workspace.

    One request's whole history (``max_model_len`` rows), rounded up to whole
    kernel pages: the sharded extend arm hands ``dsa_prefill`` each group's
    gathered rows as a flat ``[slots, dim]`` cache, and the paged solutions
    view such a buffer as ``[slots / page_size, page_size, dim]``, so the view
    every solution takes must be a whole number of pages. The rows past a
    group's history are never selected.

    Args:
        max_model_len: Longest history a request can have.
        page_size: The DSA leaf's kernel page size.
    """
    if max_model_len <= 0:
        raise ValueError("history workspace needs a positive max_model_len")
    if page_size <= 0:
        raise ValueError("history workspace needs a positive kernel page size")
    return -(-int(max_model_len) // int(page_size)) * int(page_size)


def dsa_kernel_page_size(config: AttnConfig) -> int:
    """The kernel page size the GPU DSA leaf runs at under ``config``: the
    explicit override, else the sparse kernels' fixed page
    (``DSABackend.resolve_kernel_page_size`` makes the same choice)."""
    if config.kernel_page_size is not None:
        return int(config.kernel_page_size)
    return DSA_SPARSE_PAGE_SIZE


def dsa_history_gather_page_size(config: AttnConfig) -> int:
    """The kernel page size the history gather workspace rounds rows to."""
    return dsa_kernel_page_size(config)


def dsa_kv_cache_row_elements(config: AttnConfig) -> int:
    """Stored elements per latent row, including packed scales and padding."""
    spec = config.component(DSAConfig)
    if spec is None:
        raise ValueError("latent row geometry requires a DSA component")
    return spec.cache_row_elements(config)


# History tokens a KVP prefill over gathered histories gathers; longer ones keep the sharded arm.
DSA_KVP_HISTORY_TOKENS = 128 * 1024


def dsa_kvp_history_gather_tokens(config: AttnConfig, max_model_len: int) -> int:
    """History tokens the gathered-history workspace holds: the model length,
    or, for a KVP prefill over gathered histories that splits its rows
    (:func:`dsa_kvp_history_rows_sharded`), at most ``DSA_KVP_HISTORY_TOKENS``."""
    if dsa_kvp_history_rows_sharded(config):
        return min(int(max_model_len), DSA_KVP_HISTORY_TOKENS)
    return int(max_model_len)


def dsa_history_gather_workspace_bytes(
    config: AttnConfig, *, max_model_len: int
) -> int:
    """Bytes of the query-context-parallel history gather workspace.

    One whole history (``max_model_len`` rows, padded to kernel pages by
    :func:`dsa_history_gather_workspace_rows`) of latent rows in the KV cache
    dtype plus index-K rows packed in the plane's own format
    (:func:`index_k_row_bytes` of ``spec.index_k_format``: FP8 keys with
    their scales, or bf16 keys); a KVP prefill over gathered histories
    (:func:`dsa_kvp_history_prefill`) shares one buffer between the two, so
    it holds the wider. The sharded extend arm gathers each request group's
    history into it, so a request's history may never exceed the model
    length. ``DSABackend.preallocate_history_gather_workspace`` allocates
    exactly these bytes.
    """
    spec = config.component(DSAConfig)
    if spec is None:
        raise ValueError("the history gather workspace is a DSA quantity")
    rows = dsa_history_gather_workspace_rows(
        dsa_kvp_history_gather_tokens(config, max_model_len),
        page_size=dsa_history_gather_page_size(config),
    )
    kv_bytes = (
        dsa_kv_cache_row_elements(config)
        * torch.tensor([], dtype=config.kv_cache_dtype).element_size()
    )
    row_bytes = index_k_row_bytes(spec.index_head_dim, spec.index_k_format)
    if dsa_kvp_history_prefill(config):
        return rows * max(kv_bytes, row_bytes)
    return rows * (kv_bytes + row_bytes)


def dsa_kvp_history_prefill(config: AttnConfig) -> bool:
    """Whether the target DSA leaf runs its KVP prefill over gathered
    histories, and so needs the history gather workspace: each rank gathers
    the chunk's history pages from their owners and scores and attends them
    with its own attention-TP heads, as an unsharded cache would, in place of
    the sharded arm's query gather and partials exchange.

    The target over KVP pages without query context parallelism (which has
    its own sharded arm) on AMD GPUs, and on NVIDIA GPUs whose sparse prefill
    core declares ``row_shard`` (:func:`_dsa_prefill_core_shards_rows`), where
    the arm splits the rows over the group
    (:func:`dsa_kvp_history_rows_sharded`). Selective top-k also needs
    gathered keys when the core attends with local heads. A bitwise envelope keeps the sharded arm too:
    this one attends each row in one pass where the sharded arm merges
    per-owner partials, so it rounds differently."""
    if config.qcp_size > 1 or config.kvp_size == 1:
        return False
    spec = config.component(DSAConfig)
    if spec is None or config.is_draft:
        return False
    if spec.sparse_mqa:
        # Sparse MQA's indexer selects over the sharded arm's placement only
        # (Mistral5SparseMQAAttention), not over gathered history pages.
        return False
    if global_server_args_dict["numerics"] in BITWISE_ENVELOPES:
        return False
    platform = current_platform()
    if platform.is_amd:
        return True
    return platform.is_nvidia and (
        global_server_args_dict["enable_prefill_throwaway"]
        or _dsa_prefill_core_shards_rows(config)
    )


def dsa_kvp_history_rows_sharded(config: AttnConfig) -> bool:
    """Whether the KVP prefill over gathered histories splits its rows over
    the group: each rank attends its share of every group's rows with every
    head and hands each rank its heads back, instead of attending every row
    with its own heads. Where the sparse prefill core declares ``row_shard``
    (:func:`_dsa_prefill_core_shards_rows`). Such an arm gathers at most
    ``DSA_KVP_HISTORY_TOKENS`` of history, and an extend whose gather
    overflows it keeps the sharded arm."""
    return dsa_kvp_history_prefill(config) and _dsa_prefill_core_shards_rows(config)


def _dsa_prefill_core_shards_rows(config: AttnConfig) -> bool:
    """Whether the sparse prefill core the gathered-history arm's LSE-free
    call selects (as ``DSABackend._sparse_leaf_probes`` mirrors it) declares
    the ``row_shard`` feature: its one read of a row's selected KV serves
    every head. The registry is static, so every rank and the cache recipe
    agree; the recipe asks before the backend's import registers the cores,
    so the query registers them itself."""
    import tokenspeed_kernel.ops.attention.dsa  # noqa: F401  (registers the cores)

    spec = config.component(DSAConfig)
    q_dtype = (
        torch.float8_e4m3fn
        if config.kv_cache_dtype == torch.float8_e4m3fn
        else config.dtype
    )
    signature = format_signature(q=dense_tensor_format(q_dtype))
    uses_packed_fp8 = config.kv_cache_quant_method == "fp8_packed"
    traits = {
        "qk_nope_head_dim": spec.qk_nope_head_dim,
        "kv_lora_rank": spec.kv_lora_rank,
        "qk_rope_head_dim": spec.qk_rope_head_dim,
        "page_size": dsa_kernel_page_size(config),
        "topk": spec.index_topk
        + (0 if spec.index_kpool is None else spec.index_kpool - 1),
        "has_kv_cache": not uses_packed_fp8,
        "has_sparse_kv_cache": uses_packed_fp8,
        "logit_cap": False,
        "topk_layout": "global_slots",
        "slot_order": global_server_args_dict["dsa_slot_order"],
        "q_len": 1,
        "return_lse": False,
        "sparse_mqa": spec.sparse_mqa,
    }
    base_features = frozenset({"sparse_mqa"}) if spec.sparse_mqa else None
    shard_features = (
        frozenset({"row_shard", "sparse_mqa"})
        if spec.sparse_mqa
        else frozenset({"row_shard"})
    )
    try:
        chosen = select_kernel(
            "attention", "dsa_prefill", signature, traits=traits, features=base_features
        )
        sharding = select_kernel(
            "attention",
            "dsa_prefill",
            signature,
            traits=traits,
            features=shard_features,
        )
    except NoKernelFoundError:
        return False
    return sharding.name == chosen.name


def dsa_padded_prefill_replay(
    server_args: ServerArgs, model_config: ModelConfig, is_draft: bool
) -> bool:
    """Whether the DSA target replays breakable prefill graphs (padded to a
    token bucket) with its DSA attention at eager breaks, or, for a draft,
    whether its DSA leaf admits the target's prefill graphs.

    The model declares the contract (``dsa_padded_prefill_replay``: every DSA
    operation sits in one eager break that narrows a padded replay to its live
    rows). The target admits it without pipeline stages, on the PD prefill role
    with layerwise KV transfer off, or on under
    ``--enable-layerwise-prefill-graph`` (the transfer's step counter turns the
    inline KDA route off, so a replay takes the ordinary route, whose eager
    breaks tick the counter for every layer), and on the aggregated role, where
    a mixed round's decode rows ride in the narrowed break with the extend's.
    ``--disable-prefill-graph`` turns it off, and so does
    ``--enable-memory-saver``: a breakable prefill graph's private pool is
    captured segment by segment outside the saver's ``cuda_graph`` region, so
    releasing GPU memory could not return it. A draft replays no padded
    prefill graph of its own; under the same launch it admits the target's
    where the drafter runs its DSA layers only eagerly in extend rounds
    (``dsa_draft_extend_eager``).
    """
    if server_args.disaggregation_mode == "prefill":
        role_admits = (
            not server_args.streams_kv_layerwise
            or server_args.enable_layerwise_prefill_graph
        )
    elif server_args.disaggregation_mode == "null":
        role_admits = True
    else:
        role_admits = False
    declared = (
        model_config.dsa_draft_extend_eager
        if is_draft
        else model_config.dsa_padded_prefill_replay
    )
    return (
        declared
        and role_admits
        and server_args.pipeline_parallel_size == 1
        and not server_args.disable_prefill_graph
        and not server_args.enable_memory_saver
    )


@dataclass(kw_only=True)
class DSAConfig(MLAConfig):
    is_dsa: ClassVar[bool] = True
    index_topk: int
    index_head_dim: int
    index_n_heads: int
    # Storage of the index-key plane, one of INDEX_K_FORMATS.
    index_k_format: str
    indexer_logits_dtype: torch.dtype
    # Local cache layers storing index keys. None keeps a plane on every layer.
    index_layer_ids: frozenset[int] | None = None
    index_kpool: int | None = None
    # The DSA leaf admits breakable prefill graphs (dsa_padded_prefill_replay).
    padded_prefill_replay: bool = False
    # Registry features the decode top-k leaf must declare.
    indexer_topk_features: frozenset[str] = frozenset()
    # NemoChonk sparse MQA: [K | V] latent rows with q of width kv_lora_rank // 2.
    sparse_mqa: bool = False
    # Floor on unrounded per-128 scale for packed FP8 rows (0.0 on NemoChonk).
    fp8_kv_cache_scale_floor: float = 0.0

    def __post_init__(self) -> None:
        # None is a DSA configure-attention hook that named no plane.
        index_k_plane_dtype(self.index_k_format)
        if self.index_topk < 0:
            raise ValueError(f"index_topk must be nonnegative, got {self.index_topk}")

    @classmethod
    def _spec_kwargs(
        cls, server_args: ServerArgs, model_config: ModelConfig, is_draft: bool
    ) -> dict:
        hf_text = getattr(model_config, "hf_text_config", None)
        is_sparse_mqa = getattr(hf_text, "dsa_fp8_kv_cache", None) is not None
        scale_floor = float(getattr(hf_text, "dsa_fp8_kv_cache_scale_floor", 0.0))
        return dict(
            **super()._spec_kwargs(server_args, model_config, is_draft),
            index_topk=model_config.index_topk,
            index_head_dim=model_config.index_head_dim,
            index_n_heads=model_config.index_n_heads,
            # Named by the model's configure-attention hook: the in-tree hook
            # keeps the FP8-with-scale rows every in-tree scoring leaf reads; a
            # plugin that scores the checkpoint's bf16 keys names "bf16".
            index_k_format=model_config.index_k_format,
            indexer_logits_dtype={"float32": torch.float32, "bfloat16": torch.bfloat16}[
                server_args.indexer_logits_dtype
            ],
            index_kpool=getattr(model_config, "index_kpool", None),
            padded_prefill_replay=dsa_padded_prefill_replay(
                server_args, model_config, is_draft
            ),
            sparse_mqa=is_sparse_mqa,
            fp8_kv_cache_scale_floor=scale_floor,
        )

    @classmethod
    def generate(
        cls,
        server_args: ServerArgs,
        model_config: ModelConfig,
        is_draft: bool = False,
    ) -> AttnConfig:
        config = super().generate(server_args, model_config, is_draft)
        hf_text = getattr(model_config, "hf_text_config", None)
        if getattr(hf_text, "dsa_fp8_kv_cache", None) is not None:
            # Sparse MQA stores FP8 KV only as packed rows, and only where the
            # checkpoint declares FP8 KV (its layers write packed rows); a BF16
            # checkpoint (the MTP draft) keeps BF16 latent rows.
            requested = server_args.kv_cache_dtype
            if requested not in ("auto", "bfloat16", "fp8", "fp8_e4m3"):
                raise ValueError(
                    "sparse MQA supports --kv-cache-dtype auto, bfloat16, fp8 or "
                    f"fp8_e4m3 (packed FP8 rows), got {requested}"
                )
            if config.qcp_size > 1:
                # Its prefill attends whole query rows, and its recipe budgets
                # no history gather workspace for the sharded write.
                raise ValueError(
                    "sparse MQA does not support query context parallelism; "
                    "launch with --query-context-parallel-size 1"
                )
            if config.kv_cache_quant_method != "none":
                # Packed rows carry their own scales; never swap a requested
                # scale layout for them.
                raise ValueError(
                    "sparse MQA supports --kv-cache-quant-method none only, got "
                    f"{config.kv_cache_quant_method}"
                )
            if getattr(hf_text, "dsa_fp8_indexer", False):
                # The FP8 indexer folds its query scales into FP32 weights.
                # dsa_plan accepts folded E4M3 queries only with weights in
                # the logits dtype, and a bitwise envelope pins the decode
                # scorer to the indexer's unfolded BF16 inputs.
                if server_args.indexer_logits_dtype != "float32":
                    raise ValueError(
                        "sparse MQA with an FP8 indexer requires "
                        "--indexer-logits-dtype float32, got "
                        f"{server_args.indexer_logits_dtype}"
                    )
                if server_args.numerics in BITWISE_ENVELOPES:
                    raise ValueError(
                        "sparse MQA with an FP8 indexer does not support "
                        f"--numerics {server_args.numerics}"
                    )
            if hf_text.dsa_fp8_kv_cache and requested != "bfloat16":
                config = replace(
                    config,
                    kv_cache_dtype=torch.uint8,
                    kv_cache_quant_method="fp8_packed",
                )
            elif requested in ("fp8", "fp8_e4m3"):
                config = replace(
                    config, kv_cache_dtype=config.dtype, kv_cache_quant_method="none"
                )
        if config.kv_cache_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            platform = current_platform()
            if not (platform.is_blackwell_plus or platform.is_cdna4_plus):
                raise ValueError(
                    "GLM DSA FP8 KV cache currently requires NVIDIA Blackwell "
                    "or AMD CDNA4 sparse attention support; use --kv-cache-dtype "
                    "auto or bfloat16 on this platform, got "
                    f"{server_args.kv_cache_dtype}."
                )
        return config

    def cache_cell_size(self, config: AttnConfig) -> int:
        index_k_cell_size = index_k_row_bytes(self.index_head_dim, self.index_k_format)
        if self.index_layer_ids is not None:
            num_layers = len(self.cache_layer_types)
            if not num_layers:
                raise ValueError("index_layer_ids requires per-layer cache_layer_types")
            index_k_cell_size = (
                index_k_cell_size * len(self.index_layer_ids) + num_layers - 1
            ) // num_layers
        return super().cache_cell_size(config) + index_k_cell_size
