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

"""Shared storage for complete, replicated vision embeddings."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from tokenspeed.runtime.cache.embedding_cache import EmbeddingStorage
from tokenspeed.runtime.cache.l2.embedding import PAGE_BYTES
from tokenspeed.runtime.cache.l3.config import (
    L3Settings,
    MooncakeStoreSettings,
    StorageRuntimeConfig,
    parse_extra_config,
)
from tokenspeed.runtime.cache.l3.factory import (
    model_checkpoint_id,
    mooncake_store_library,
)
from tokenspeed.runtime.cache.l3.identity import (
    l3_cache_quantization_id,
    share_l3_checkpoint_ids,
)

if TYPE_CHECKING:
    from tokenspeed.runtime.configs.model_config import ModelConfig
    from tokenspeed.runtime.execution.device import EncoderModelFacts
    from tokenspeed.runtime.utils.server_args import ServerArgs


@dataclass(frozen=True)
class EmbeddingL3:
    store: L3Settings
    arena: torch.Tensor
    widths: tuple[int, int]
    dtype: torch.dtype


def embedding_runtime(
    options: dict, *, cache: EmbeddingStorage
) -> StorageRuntimeConfig:
    """One encoder operation must fit the largest cacheable embedding."""
    pages = cache.host.page_count if cache.host else 0
    device_pages = (cache.device_bytes + PAGE_BYTES - 1) // PAGE_BYTES
    if not device_pages or pages < 2 * device_pages or pages >= 2**31:
        raise ValueError(
            "Encoder L3 requires a positive L1 and at least twice as many 2 MiB "
            "pages in L2 (TOKENSPEED_EPD_ENCODE_EMBED_CACHE_MB and "
            "TOKENSPEED_EPD_ENCODE_EMBED_CACHE_DRAM_MB)"
        )
    knobs = options.get("async", {})
    if not isinstance(knobs, dict):
        raise ValueError("Encoder L3 async config must be an object")
    kv_only = knobs.keys() & {
        "metadata_entries",
        "min_prefetch_tokens",
        "max_prefetch_tokens",
        "clear_cache_drain_timeout_ms",
    }
    if kv_only:
        raise ValueError(f"Unsupported encoder L3 async options: {sorted(kv_only)}")
    defaults = dict(
        wait_timeout_ms=50,
        ready_timeout_ms=20,
        max_host_blocks=pages // 2,
        max_keys_per_operation=device_pages,
    )
    return StorageRuntimeConfig.from_extra_config(
        json.dumps({"async": defaults | knobs}), host_blocks=pages, prefix_granularity=1
    )


def embedding_l3(
    args: ServerArgs,
    config: ModelConfig,
    *,
    cache: EmbeddingStorage,
    output: EncoderModelFacts,
    tp_group: dist.ProcessGroup | None,
) -> EmbeddingL3:
    """Use the existing L2 arena on each rank. All ranks read TP0's objects."""
    backend_option = "--encoder-storage-backend"
    extra_config_option = f"{backend_option}-extra-config"
    options = parse_extra_config(
        args.encoder_storage_backend_extra_config, option=extra_config_option
    )
    processor = options.get("processor_id")
    if not isinstance(processor, str) or not processor.strip():
        raise ValueError(
            "Encoder L3 requires processor_id for the deployed media processor"
        )
    runtime = embedding_runtime(options, cache=cache)
    dtype = output.dtype
    widths = (output.hidden, output.hidden * output.num_deepstack)
    world = dist.get_world_size(tp_group) if tp_group is not None else 1
    rank = dist.get_rank(tp_group) if tp_group is not None else 0
    host = cache.require_host()
    scheduler = runtime.scheduler
    mooncake = None
    if args.encoder_storage_backend == "mooncake":
        mooncake = MooncakeStoreSettings.resolve(
            options,
            library=mooncake_store_library(option=backend_option),
            extra_config_option=extra_config_option,
            tp_size=world,
            pp_size=1,
            gpu_id=args.mapping.gpu_id,
        )
    # Rank-local checkpoint shards may differ. The store, key namespace,
    # transfer limits and output contract must still agree.
    # Different page formats cannot share a TP group or a namespace.
    page_format = ("epd-embedding-v1", PAGE_BYTES)
    contract = (
        page_format,
        args.encoder_storage_backend,
        (mooncake.master_server_address, mooncake.tenant_id) if mooncake else None,
        args.weight_version,
        processor,
        cache.device_bytes,
        host.page_count,
        scheduler.max_operations,
        scheduler.max_host_blocks,
        scheduler.max_keys_per_operation,
        scheduler.wait_timeout_us,
        scheduler.ready_timeout_us,
        tuple(
            (p.queued_operations, p.queued_bytes, p.oldest_operation_us)
            for p in (scheduler.pressure_high, scheduler.pressure_low)
        ),
        widths,
        dtype,
    )

    def gather(ids: list) -> list:
        peers: list[Any] = [None] * world
        dist.all_gather_object(peers, (contract, ids), group=tp_group)
        if any(peer_contract != contract for peer_contract, _ in peers):
            raise ValueError(
                "Encoder L3 store, weight version, processor, budgets and output "
                "layout must agree across TP ranks"
            )
        return [peer_ids for _, peer_ids in peers]

    identity = json.dumps(
        [
            page_format,
            model_checkpoint_id(args, config),
            processor,
            config.model_override_args,
            widths,
            str(dtype),
            l3_cache_quantization_id(
                quantization=str(config.quantization or ""),
                quantization_param_path=str(args.quantization_param_path or ""),
                draft_quantization="",
            ),
            world,
            args.mapping.vision.tp_size,
            args.mm_attention_backend,
            args.numerics,
            args.extra_server_args,
        ],
        sort_keys=True,
    )
    [deployment] = share_l3_checkpoint_ids(
        [hashlib.sha256(identity.encode()).hexdigest()],
        rank=rank,
        world_size=world,
        gather=gather,
    )
    store = L3Settings(
        runtime=runtime,
        deployment_id=deployment,
        has_draft=False,
        weight_version=args.weight_version,
        host_buffer=host.buffer.data_ptr(),
        host_buffer_bytes=host.buffer.nbytes,
        groups=((1, PAGE_BYTES, 1),),
        lcm_block_bytes=PAGE_BYTES,
        num_lcm_blocks=host.page_count,
        owner_rank=0,
        tp_rank=0,
        backend=args.encoder_storage_backend,
        mooncake=mooncake,
    )
    return EmbeddingL3(store, host.buffer, widths, dtype)
