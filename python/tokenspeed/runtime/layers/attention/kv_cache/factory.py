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

"""Concrete cache-pool construction from a prepared cache spec."""

import torch

from tokenspeed.runtime.layers.attention.configs.base import (
    AttnConfig,
    SoftmaxAttnConfig,
)
from tokenspeed.runtime.layers.attention.configs.dsa import (
    DSAConfig,
    dsa_kernel_page_size,
)
from tokenspeed.runtime.layers.attention.configs.mha import MHACacheFormat, MHAConfig
from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig
from tokenspeed.runtime.layers.attention.configs.msa import MSAConfig
from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena
from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
from tokenspeed.runtime.layers.attention.kv_cache.recipes.setup import CachePoolSpec
from tokenspeed.runtime.layers.attention.kv_cache.registration import _POOL_FACTORIES


def create_cache_arena(
    spec: CachePoolSpec,
    *,
    device: str,
    enable_memory_saver: bool,
    backup_device_kv: bool | None = None,
    device_pool: torch.cuda.MemPool | None = None,
    unified_host_storage=None,
    use_unified_host_storage: bool,
    host_block_alignment: int = 1,
    host_register_chunk_bytes: int = 0,
    host_register_serialize: bool = False,
    host_headroom_bytes: int | None = None,
    nprocs_per_node: int = 1,
    world_cpu_group=None,
) -> CacheArena:
    """Allocate the one arena every compute view of this spec shares.

    ``device_pool`` is the pool its device regions come from, or None for the
    ordinary allocator (``CacheArena``). A rank whose host registers the arena
    with RDMA NICs passes ``pd.host_peer.cache_arena_pool``'s choice.
    """
    return CacheArena(
        spec.memory_plan,
        device,
        cache_group_specs=spec.cache_group_specs,
        token_capacity=spec.token_capacity,
        enable_memory_saver=enable_memory_saver,
        backup_device_kv=backup_device_kv,
        storage_plan=spec.storage_plan,
        device_pool=device_pool,
        unified_host_storage=unified_host_storage,
        use_unified_host_storage=use_unified_host_storage,
        host_block_alignment=host_block_alignment,
        host_register_chunk_bytes=host_register_chunk_bytes,
        host_register_serialize=host_register_serialize,
        host_headroom_bytes=host_headroom_bytes,
        nprocs_per_node=nprocs_per_node,
        world_cpu_group=world_cpu_group,
    )


def create_probe_cache_arena(
    spec: CachePoolSpec,
    *,
    device: str,
    enable_memory_saver: bool,
    backup_device_kv: bool | None = None,
    device_pool: torch.cuda.MemPool | None = None,
) -> CacheArena:
    """Allocate a startup probe arena without unified Host storage."""
    return CacheArena.for_probe(
        spec.memory_plan,
        device,
        cache_group_specs=spec.cache_group_specs,
        token_capacity=spec.token_capacity,
        enable_memory_saver=enable_memory_saver,
        backup_device_kv=backup_device_kv,
        storage_plan=spec.storage_plan,
        device_pool=device_pool,
    )


def _mha_pool_class(
    family: str,
    *,
    cache_format: MHACacheFormat,
) -> type[CachePool]:
    """Return the MHA pool class for a family and cache layout."""
    from tokenspeed.runtime.layers.attention.kv_cache.hybrid_inkling import (
        HybridInklingTokenToKVPool,
        HybridInklingTokenToKVPoolMXFP8,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.hybrid_mha import (
        HybridMHATokenToKVPool,
        HybridMHATokenToKVPoolFP4,
        HybridMHATokenToKVPoolMXFP8,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.mha import (
        MHATokenToKVPool,
        MHATokenToKVPoolMXFP8,
    )

    if cache_format is MHACacheFormat.FP4:
        if family != "qwen4_exp":
            raise ValueError(
                "FP4 KV cache requires Qwen4-Exp QSA attention, "
                f"got family {family!r}"
            )
        return HybridMHATokenToKVPoolFP4
    by_family = {
        "mha": (MHATokenToKVPool, MHATokenToKVPoolMXFP8),
        "inkling": (HybridInklingTokenToKVPool, HybridInklingTokenToKVPoolMXFP8),
        "qwen_gdn": (HybridMHATokenToKVPool, HybridMHATokenToKVPoolMXFP8),
        "qwen4_exp": (HybridMHATokenToKVPool, HybridMHATokenToKVPoolMXFP8),
        "mamba2": (HybridMHATokenToKVPool, HybridMHATokenToKVPoolMXFP8),
    }
    dense_pool, mxfp8_pool = by_family[family]
    return mxfp8_pool if cache_format is MHACacheFormat.MXFP8 else dense_pool


def _softmax_config(config: AttnConfig, family: str, expected: type):
    softmax_attn = config.component(SoftmaxAttnConfig)
    if not isinstance(softmax_attn, expected):
        raise TypeError(
            f"cache family {family!r} is incompatible with "
            f"{type(softmax_attn).__name__}"
        )
    # This helper belongs to the built-in factories. Registered packed-aware
    # factories own their layout and do not go through these native pools.
    if (
        softmax_attn.is_latent_kv
        and config.kv_cache_dtype is torch.uint8
        and config.kv_cache_mxfp8
    ):
        raise ValueError(
            f"cache family {family!r} requires a packed MXFP8-aware pool for "
            "uint8 latent rows; register a cache-pool factory with packed "
            "read/write operations"
        )
    return softmax_attn


def _glm53_flash_pool(
    spec: CachePoolSpec,
    config: AttnConfig,
    arena: CacheArena,
    *,
    num_layers: int,
    rank: int,
    field_layer_offset: int,
) -> CachePool:
    from tokenspeed.runtime.layers.attention.kv_cache.hybrid_glm53_flash import (
        HybridGlm53FlashTokenToKVPool,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.glm53_flash import (
        Glm53FlashPoolOptions,
    )

    options = spec.pool_options
    if not isinstance(options, Glm53FlashPoolOptions):
        raise TypeError("GLM-5.3-Flash cache spec is missing pool options")
    softmax_attn = _softmax_config(config, spec.family, DSAConfig)
    if options.index_head_dim != softmax_attn.index_head_dim:
        raise ValueError("GLM-5.3-Flash cache spec and attention config disagree")

    return HybridGlm53FlashTokenToKVPool(
        arena=arena,
        dtype=config.kv_cache_dtype,
        model_dtype=config.dtype,
        quant_method=config.kv_cache_quant_method,
        kv_lora_rank=softmax_attn.kv_lora_rank,
        qk_rope_head_dim=softmax_attn.qk_rope_head_dim,
        layer_num=num_layers,
        rank=rank,
        pool_options=options,
        layer_types=spec.layer_types,
        field_layer_offset=field_layer_offset,
    )


def _deepseek_v41_pool(
    spec: CachePoolSpec,
    config: AttnConfig,
    arena: CacheArena,
    *,
    num_layers: int,
    rank: int,
    field_layer_offset: int,
) -> CachePool:
    del spec, config
    from tokenspeed.runtime.layers.attention.kv_cache.deepseek_v41 import (
        DeepseekV41CachePool,
    )

    return DeepseekV41CachePool(
        arena=arena,
        layer_num=num_layers,
        rank=rank,
        field_layer_offset=field_layer_offset,
    )


def _dsa_pool(
    spec: CachePoolSpec,
    config: AttnConfig,
    arena: CacheArena,
    *,
    num_layers: int,
    rank: int,
    field_layer_offset: int,
) -> CachePool:
    from tokenspeed.runtime.layers.attention.kv_cache.dsa import DSATokenToKVPool

    softmax_attn = _softmax_config(config, spec.family, DSAConfig)
    return DSATokenToKVPool(
        arena,
        dtype=config.kv_cache_dtype,
        model_dtype=config.dtype,
        quant_method=config.kv_cache_quant_method,
        kv_lora_rank=softmax_attn.kv_lora_rank,
        qk_rope_head_dim=softmax_attn.qk_rope_head_dim,
        layer_num=num_layers,
        rank=rank,
        index_head_dim=softmax_attn.index_head_dim,
        index_k_format=softmax_attn.index_k_format,
        field_layer_offset=field_layer_offset,
    )


def _msa_pool(
    spec: CachePoolSpec,
    config: AttnConfig,
    arena: CacheArena,
    *,
    num_layers: int,
    rank: int,
    field_layer_offset: int,
) -> CachePool:
    from tokenspeed.runtime.layers.attention.kv_cache.msa import MSATokenToKVPool

    softmax_attn = _softmax_config(config, spec.family, MSAConfig)
    return MSATokenToKVPool(
        arena=arena,
        dtype=config.kv_cache_dtype,
        head_num=max(softmax_attn.num_kv_heads // softmax_attn.attn_tp_size, 1),
        head_dim=softmax_attn.head_dim,
        layer_num=num_layers,
        rank=rank,
        field_layer_offset=field_layer_offset,
    )


def _mha_shaped_pool(
    spec: CachePoolSpec,
    config: AttnConfig,
    arena: CacheArena,
    *,
    num_layers: int,
    rank: int,
    field_layer_offset: int,
) -> CachePool:
    from tokenspeed.runtime.layers.attention.kv_cache.hybrid_mha import (
        HybridMHATokenToKVPool,
    )

    softmax_attn = _softmax_config(config, spec.family, MHAConfig)
    pool_cls = _mha_pool_class(
        spec.family, cache_format=MHACacheFormat.from_config(config)
    )
    # Only the hybrid pools route layers by label; a plain MHA pool has no
    # state layers to tell apart.
    hybrid_kwargs = (
        {"layer_types": spec.layer_types}
        if issubclass(pool_cls, HybridMHATokenToKVPool)
        else {}
    )
    return pool_cls(
        arena=arena,
        dtype=config.kv_cache_dtype,
        head_num=max(softmax_attn.num_kv_heads // softmax_attn.attn_tp_size, 1),
        head_dim=softmax_attn.head_dim,
        layer_num=num_layers,
        rank=rank,
        layer_kv_head_counts=spec.layer_kv_head_counts,
        kv_alloc_head_count=softmax_attn.num_kv_heads,
        field_layer_offset=field_layer_offset,
        **hybrid_kwargs,
    )


def _mla_pool(
    spec: CachePoolSpec,
    config: AttnConfig,
    arena: CacheArena,
    *,
    num_layers: int,
    rank: int,
    field_layer_offset: int,
) -> CachePool:
    from tokenspeed.runtime.layers.attention.kv_cache.mla import MLATokenToKVPool

    softmax_attn = _softmax_config(config, spec.family, MLAConfig)
    return MLATokenToKVPool(
        arena,
        dtype=config.kv_cache_dtype,
        model_dtype=config.dtype,
        quant_method=config.kv_cache_quant_method,
        kv_lora_rank=softmax_attn.kv_lora_rank,
        qk_rope_head_dim=softmax_attn.qk_rope_head_dim,
        layer_num=num_layers,
        rank=rank,
        field_layer_offset=field_layer_offset,
    )


def _hybrid_kda_pool(
    spec: CachePoolSpec,
    config: AttnConfig,
    arena: CacheArena,
    *,
    num_layers: int,
    rank: int,
    field_layer_offset: int,
) -> CachePool:
    from tokenspeed.runtime.layers.attention.kv_cache.hybrid_kda import (
        HybridKDADSATokenToKVPool,
        HybridKDATokenToKVPool,
    )

    softmax_attn = _softmax_config(config, spec.family, MLAConfig)
    common = dict(
        arena=arena,
        dtype=config.kv_cache_dtype,
        model_dtype=config.dtype,
        quant_method=config.kv_cache_quant_method,
        kv_lora_rank=softmax_attn.kv_lora_rank,
        qk_rope_head_dim=softmax_attn.qk_rope_head_dim,
        layer_num=num_layers,
        rank=rank,
        layer_types=spec.layer_types,
        field_layer_offset=field_layer_offset,
    )
    if isinstance(softmax_attn, DSAConfig):
        # Kimi-K3.1: MLA layers carry index-K planes in the DSA leaf's kernel pages.
        return HybridKDADSATokenToKVPool(
            index_head_dim=softmax_attn.index_head_dim,
            index_k_format=softmax_attn.index_k_format,
            index_k_page_size=dsa_kernel_page_size(config),
            **common,
        )
    return HybridKDATokenToKVPool(**common)


# family -> the pool its recipe's plan binds to. A factory takes
# ``(spec, config, arena, *, num_layers, rank, field_layer_offset)``. Plugins
# add families via ``tokenspeed.runtime.plugins.registry.register_cache_pool``.


def create_cache_pool(
    spec: CachePoolSpec,
    config: AttnConfig,
    arena: CacheArena,
    *,
    num_layers: int,
    rank: int,
    field_layer_offset: int = 0,
) -> CachePool:
    """Bind one model's compute views to an already-allocated arena.

    ``field_layer_offset`` places this view's local layer ids onto the
    merged plan's global layer window, so a draft view names the
    continuation fields the target's plan already reserved.
    """
    factory = _POOL_FACTORIES.get(spec.family)
    if factory is None:
        raise TypeError(f"no cache pool is registered for family {spec.family!r}")
    return factory(
        spec,
        config,
        arena,
        num_layers=num_layers,
        rank=rank,
        field_layer_offset=field_layer_offset,
    )
