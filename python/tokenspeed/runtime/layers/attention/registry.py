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

import dataclasses
import logging
from functools import partial
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.import_ref import ImportRef
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.configs.glm_loop_config import GlmLoopConfig
from tokenspeed.runtime.configs.model_config import (
    AttentionArch,
    is_qwen4_exp,
)
from tokenspeed.runtime.configs.model_profile import ModelProfile
from tokenspeed.runtime.configs.qwen3_5_config import QWEN3_5_ARCHITECTURES
from tokenspeed.runtime.configs.qwen4_exp_config import QWEN4_ARCHITECTURES
from tokenspeed.runtime.layers.attention.configs.base import (
    AttnConfig,
    SoftmaxAttnConfig,
)
from tokenspeed.runtime.layers.attention.configs.deepseek_v41 import (
    DeepseekV41Config,
    is_deepseek_v41_config,
)
from tokenspeed.runtime.layers.attention.configs.dsa import (
    DSAConfig,
    dsa_kvp_history_prefill,
)
from tokenspeed.runtime.layers.attention.configs.glm_loop import (
    GlmLoopAttentionConfig,
    GlmLoopDSAConfig,
)
from tokenspeed.runtime.layers.attention.configs.linear_attn import (
    LinearAttnConfig,
    Mamba2Config,
)
from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig
from tokenspeed.runtime.layers.attention.configs.msa import (
    MSAConfig,
)
from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena
from tokenspeed.runtime.layers.attention.kv_cache.base import (
    CachePool,
)
from tokenspeed.runtime.layers.attention.kv_cache.factory import (
    create_cache_arena,
    create_cache_pool,
    create_probe_cache_arena,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.ordinary import (
    OrdinaryRecipe,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.ownership import (
    CacheLayerOwnership,
    cache_field_placement,
    pipeline_cache_ownership,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    cache_field_layer_id,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.setup import (
    CacheModelFamily,
    CachePoolSpec,
    cache_recipe,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    FULL_ATTENTION,
    STATE_LAYER_TYPES,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.visualization import (
    format_cache_layout,
)
from tokenspeed.runtime.layers.attention.registration import (
    _BACKEND_REGISTRY,
    _LINEAR_ATTN_BACKENDS,
    HYBRID_LINEAR_ATTN_BACKEND,
    validate_attention_backend_name,
)
from tokenspeed.runtime.layers.attention.utils import (
    check_probe_cache_fits,
    profile_available_cache_memory_bytes,
    reserve_cache_budget,
)
from tokenspeed.runtime.pd.host_peer import cache_arena_pool
from tokenspeed.runtime.utils.server_args import FLASHINFER_GDN_VERIFY_BACKENDS

logger = logging.getLogger(__name__)

_ORDINARY_CACHE_FAMILIES = frozenset({"mha", "mla", "dsa", "msa"})

if TYPE_CHECKING:
    from tokenspeed.runtime.configs.model_config import ModelConfig
    from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
        CacheMemoryPlan,
    )
    from tokenspeed.runtime.layers.attention.qsa.bf16_scratch import (
        QSABf16ScratchPlan,
    )
    from tokenspeed.runtime.utils.server_args import ServerArgs


@dataclasses.dataclass(frozen=True)
class AttentionBuild:
    """Complete attention resources and cache placement for device assembly.

    Field placement and readiness are resolved from the same cache ownership
    used to select resident fields.
    ``logical_plan`` preserves the full PD wire layout when PP narrows the
    physical arena; it is None when the arena already holds the complete plan.
    Placement stays in the build result rather than on the allocation owner.
    """

    # Resolved full-attention choices, including hybrid sub-backends. These
    # are startup compatibility facts; they do not expose backend internals.
    attention_backend_name: str
    draft_attention_backend_name: str
    attn_backend: AttentionBackend
    token_to_kv_pool: CachePool
    draft_attn_backend: AttentionBackend | None
    draft_token_to_kv_pool: CachePool | None
    cache_storage: dict
    # The budget the memory profile gave before any CUDA-graph reserve.
    profiled_cache_bytes: int
    cache_fields_by_stage: tuple[tuple[str, ...], ...]
    producer_fields_by_step: tuple[tuple[str, ...], ...]
    logical_plan: CacheMemoryPlan | None
    peer_state_abi: dict | None = None
    ordinary_target_only: bool = False


def _ordinary_cache_family(config: AttnConfig | None) -> CacheModelFamily | None:
    if config is None:
        return None
    softmax_attn = config.component(SoftmaxAttnConfig)
    if type(softmax_attn) is MHAConfig:
        return "mha"
    if type(softmax_attn) is MLAConfig:
        return "mla"
    if isinstance(softmax_attn, DSAConfig):
        return "dsa"
    if isinstance(softmax_attn, MSAConfig):
        return "msa"
    return None


def _resolve_heterogeneous_draft_family(
    target_family: CacheModelFamily,
    draft_family: CacheModelFamily | None,
    *,
    draft_family_declared: bool,
) -> CacheModelFamily | None:
    """Validate and return the supported heterogeneous draft family.

    ``None`` means the draft binds through the target family's own recipe —
    the pattern every custom family with an integrated draft view relies on
    (its recipe plans the draft layers). A draft whose PROFILE declares a
    different family is a layout contradiction, not that pattern, and is
    rejected instead of silently bound to the target's pool factory.
    """
    if draft_family is None or draft_family == target_family:
        return None
    if target_family == "kimi_k3":
        if draft_family not in ("mla", "mha"):
            raise RuntimeError(
                "Kimi-K3 unified cache hosts MLA or MHA draft views, got "
                f"{draft_family!r}"
            )
        return draft_family
    if target_family == "inkling":
        if draft_family != "mha":
            raise RuntimeError(
                "Inkling unified cache requires an ordinary MHA draft view"
            )
        return draft_family
    if target_family not in _ORDINARY_CACHE_FAMILIES:
        if draft_family_declared:
            raise RuntimeError(
                f"the draft declares cache family {draft_family!r}, but the "
                f"target family {target_family!r} has no heterogeneous draft "
                "views; a draft served from this pool must declare the "
                "target's family"
            )
        return None
    if draft_family != "mha":
        raise RuntimeError(
            "heterogeneous ordinary cache views currently require an MHA draft"
        )
    return draft_family


def _arena_allocated_bytes(arena) -> int:
    """Device bytes this model's cache owner actually occupies.

    Summing a pool's per-layer view sizes would answer a different question
    (and double-count aliased views), so read the owner directly.
    """
    return int(arena.allocated_device_bytes)


def _cache_storage_report(
    *,
    configured_cache_bytes: int,
    pool,
    fixed_workspace_bytes: int = 0,
    prefill_kv_capacity: int = 0,
) -> dict:
    """Describe cache storage from allocated tensors, not scheduler counts."""
    arena = pool.arena
    plan = arena.plan
    packing = {
        group.group_id: int(group.cache_blocks_per_lcm_block) for group in plan.groups
    }
    # The arena is the one definition of child-token capacity.
    physical_token_capacity = int(arena.size)
    geometry = {
        "prefix_granularity": int(plan.prefix_granularity),
        "num_lcm_blocks": int(plan.num_lcm_blocks),
        "cache_blocks_per_lcm_block": packing,
        # Fraction of a parent each group's binding actually uses;
        # aliased slabs are sized by their widest tenant, so a narrow
        # binding strands the rest.
        "binding_utilization": {
            group_id: round(entry["binding_utilization"], 4)
            for group_id, entry in plan.capacity_report().items()
        },
    }

    # One arena: the draft view shares this allocation, so it already covers
    # both models' layers.
    arena_bytes = _arena_allocated_bytes(arena)
    allocated_cache_bytes = arena_bytes + fixed_workspace_bytes
    storage = arena.storage_plan
    planned_peak_bytes = allocated_cache_bytes + storage.temporary_workspace_bytes
    if planned_peak_bytes > configured_cache_bytes:
        raise RuntimeError(
            "planned cache storage exceeds its profiled budget: "
            f"{planned_peak_bytes} > {configured_cache_bytes}"
        )
    return {
        "prefill_kv_capacity": prefill_kv_capacity,
        "configured_cache_bytes": int(configured_cache_bytes),
        "allocated_cache_bytes": allocated_cache_bytes,
        "planned_peak_cache_bytes": planned_peak_bytes,
        "physical_token_capacity": physical_token_capacity,
        "capacity_source": "lcm_geometry",
        "geometry": geometry
        | {
            "arena_bytes": arena_bytes,
            "host_history_bytes": arena.allocated_host_bytes,
            "fixed_workspace_bytes": fixed_workspace_bytes,
            "offload_persistent_workspace_bytes": storage.persistent_workspace_bytes,
            "offload_temporary_workspace_bytes": storage.temporary_workspace_bytes,
        },
    }


# ---------- backend registry ----------


def register_backend(
    name: str, archs: set[AttentionArch], cls: type[AttentionBackend]
) -> None:
    """Register an execution backend; plugins use the transactional public API."""
    _BACKEND_REGISTRY[name] = (set(archs), cls)


def _resolve_backend(name: str):
    entry = _BACKEND_REGISTRY.get(name)
    if entry is not None and isinstance(entry[1], ImportRef):
        archs, reference = entry
        cls = reference.resolve()
        if not isinstance(cls, type):
            raise TypeError(
                f"Attention backend {name!r} implementation {reference} is not a class"
            )
        entry = _BACKEND_REGISTRY[name] = (archs, cls)
    return entry


_HYBRID_GDN_ARCHITECTURES = QWEN3_5_ARCHITECTURES | QWEN4_ARCHITECTURES
# Hybrid models whose linear layers are Mamba2 (SSD) and full-attention layers MHA.
_HYBRID_MAMBA2_ARCHITECTURES = {
    "NemotronHForCausalLM",
    "NemotronHForCausalLMNextN",
}
# Hybrid linear-attention models whose full-attention layers are MLA (not MHA)
# and whose linear layers are KDA (per-channel gated delta rule), not GDN.
# They share the same HybridLinearAttnBackend wrapper and cache-group pool;
# the base sub-backend auto-resolves to MLA from the arch, and the linear
# sub-backend runs the KDA kernels (KdaAttnBackend).
_HYBRID_MLA_KDA_ARCHITECTURES = {
    "KimiK3ForConditionalGeneration",
}
# Kimi-K3.1: the K3 layout with DSA sparse MLA on its full-attention layers.
_HYBRID_KIMI_DSA_KDA_ARCHITECTURES = {
    "KimiK31ForConditionalGeneration",
}
_HYBRID_DSA_KDA_TARGET_ARCHITECTURES = {
    "Glm53FlashForConditionalGeneration",
}
_HYBRID_DSA_KDA_ARCHITECTURES = {
    *_HYBRID_DSA_KDA_TARGET_ARCHITECTURES,
    "Glm53FlashForConditionalGenerationNextN",
}

# Inkling stays on the MHA path plus its thin sconv wrapper; it is not hybrid-GDN.
_INKLING_ARCHITECTURES = {
    "InklingForConditionalGeneration",
    "InklingForConditionalGenerationNextN",
    "Inkling2ForConditionalGeneration",
    "Inkling2LoopForConditionalGeneration",
}

_DSPARK_DRAFT_ARCHITECTURES = frozenset({"DeepseekV41ForCausalLMDSpark"})


@dataclasses.dataclass(frozen=True)
class _AttnSideProfile:
    """Architecture-derived family facts for one side (target or draft).

    Everything here resolves from the model's ``hf_config`` before any
    attention config exists, so the target and draft sides share one
    derivation instead of two interleaved copies.
    """

    architectures: tuple[str, ...]
    requested_backend: str | None
    is_hybrid_gdn: bool
    is_mamba2: bool
    is_kda: bool
    # KDA hybrid whose full-attention layers are DSA (GLM-5.3-Flash); a
    # subset of ``is_kda`` that selects the DSA history consumer and the
    # glm53_flash cache family.
    is_dsa_kda: bool
    # Kimi-K3.1: subset of is_kda that selects only the DSA history consumer.
    is_kimi_dsa_kda: bool
    is_qwen4_exp: bool
    is_qsa: bool
    is_inkling: bool
    is_dspark: bool
    # The model's own profile, when it declares one; the facts above are then
    # all False and the profile answers for the model.
    model_profile: ModelProfile | None

    @property
    def linear_attention(self) -> str | None:
        """The registered linear-attention backend of the model's linear
        layers, or None for a model without them."""
        if self.model_profile is not None:
            return self.model_profile.linear_attention
        if self.is_kda:
            return "kda"
        if self.is_hybrid_gdn:
            return "gdn"
        if self.is_mamba2:
            return "mamba2"
        return None

    @property
    def is_hybrid_linear(self) -> bool:
        # GDN and KDA both take the hybrid-linear path; they differ only in
        # the linear kernel (GDN scalar decay vs KDA per-channel) and the
        # base attn arch (MHA vs MLA vs DSA).
        return self.linear_attention is not None


def _resolve_attn_side(
    model_config: ModelConfig, requested_backend: str | None
) -> _AttnSideProfile:
    hf_config = model_config.hf_config
    architectures = getattr(hf_config, "architectures", None) or []
    if model_config.model_profile is not None:
        return _AttnSideProfile(
            architectures=tuple(architectures),
            requested_backend=requested_backend,
            is_hybrid_gdn=False,
            is_mamba2=False,
            is_kda=False,
            is_dsa_kda=False,
            is_kimi_dsa_kda=False,
            is_qwen4_exp=False,
            is_qsa=False,
            is_inkling=False,
            is_dspark=any(a in _DSPARK_DRAFT_ARCHITECTURES for a in architectures),
            model_profile=model_config.model_profile,
        )
    text_config = getattr(hf_config, "text_config", hf_config)
    qwen4_exp = is_qwen4_exp(hf_config)
    is_dspark = any(a in _DSPARK_DRAFT_ARCHITECTURES for a in architectures)
    is_dsa_kda = any(a in _HYBRID_DSA_KDA_ARCHITECTURES for a in architectures)
    is_kimi_dsa_kda = any(
        a in _HYBRID_KIMI_DSA_KDA_ARCHITECTURES for a in architectures
    )
    return _AttnSideProfile(
        architectures=tuple(architectures),
        requested_backend=requested_backend,
        is_hybrid_gdn=any(a in _HYBRID_GDN_ARCHITECTURES for a in architectures),
        is_mamba2=any(a in _HYBRID_MAMBA2_ARCHITECTURES for a in architectures),
        is_kda=is_dsa_kda
        or is_kimi_dsa_kda
        or any(a in _HYBRID_MLA_KDA_ARCHITECTURES for a in architectures),
        is_dsa_kda=is_dsa_kda,
        is_kimi_dsa_kda=is_kimi_dsa_kda,
        is_qwen4_exp=qwen4_exp,
        is_qsa=qwen4_exp and getattr(text_config, "indexer_n_heads", None) is not None,
        is_inkling=any(a in _INKLING_ARCHITECTURES for a in architectures),
        is_dspark=is_dspark,
        model_profile=None,
    )


def resolve_model_linear_attention(model_config: ModelConfig) -> str | None:
    """Resolve the linear-attention backend name from a profile or architecture."""
    return _resolve_attn_side(model_config, requested_backend=None).linear_attention


def _check_pd_support(
    server_args: ServerArgs,
    target: _AttnSideProfile,
    draft: _AttnSideProfile | None,
    *,
    has_draft_model: bool,
) -> None:
    """Every disaggregated-serving support gate, raised up front."""
    if server_args.disaggregation_mode not in ("prefill", "decode"):
        return
    if (target.is_inkling or (draft is not None and draft.is_inkling)) and (
        has_draft_model or server_args.speculative_algorithm is not None
    ):
        raise NotImplementedError(
            "Inkling PD supports target-only decoding; speculative/draft "
            "ShortConv checkpoint transfer is not implemented"
        )


def _apply_backend_overrides(
    server_args: ServerArgs,
    target: _AttnSideProfile,
    draft: _AttnSideProfile | None,
) -> None:
    """The one place family resolution writes back into ``server_args``.

    The mutation is deliberate, not a shortcut: ``_create_attn_config`` reads
    the backend choice through the generate() protocol. Must run before any
    ``_create_attn_config`` call. The user's pre-override choice survives
    as ``profile.requested_backend``.
    """
    if "DeepseekV41ForCausalLM" in target.architectures:
        server_args.attention_backend = "deepseek_v41"

    if target.is_hybrid_linear:
        # GDN (Qwen3.5) / KDA (Kimi-K3) hybrid models always need
        # hybrid_linear_attn. The user's original choice stays in the profile
        # for the full-attention sub-backend (MHA for GDN, MLA for KDA).
        server_args.attention_backend = HYBRID_LINEAR_ATTN_BACKEND
        if (
            draft is not None
            and target.is_kda
            and not target.is_dsa_kda
            and server_args.kv_parallel_size > 1
            and server_args.drafter_attention_backend
            in (None, HYBRID_LINEAR_ATTN_BACKEND)
        ):
            # A K3 continuation must resolve its history consumer before
            # AttnConfig validates its DCP decode. Inherit the target's resolved leaf,
            # while preserving an explicitly requested draft leaf.
            server_args.drafter_attention_backend = _resolve_hybrid_full_backend_name(
                target.requested_backend,
                is_kda=True,
                is_dsa=False,
                is_qsa=False,
            )
    elif server_args.attention_backend == HYBRID_LINEAR_ATTN_BACKEND:
        logger.warning(
            "Ignoring hybrid_linear_attn backend for non-hybrid model architectures="
            f"{target.architectures!s}",
        )
        server_args.attention_backend = None
        if server_args.drafter_attention_backend == HYBRID_LINEAR_ATTN_BACKEND:
            logger.warning(
                "Ignoring hybrid_linear_attn backend for non-hybrid model "
                f"architectures={(draft.architectures if draft is not None else ())!s}",
            )
            server_args.drafter_attention_backend = None


def _resolve_full_attn_backend_name(
    profile: _AttnSideProfile, softmax_attn, hybrid_request: str | None
) -> str:
    """The name the full-attention layers run on (the hybrid sub-backend,
    or the config's own resolution)."""
    if profile.is_hybrid_linear:
        if profile.model_profile is not None:
            # The launch choice, already defaulted from the profile; None
            # selects the architecture's default leaf.
            return (
                None if hybrid_request == HYBRID_LINEAR_ATTN_BACKEND else hybrid_request
            )
        return _resolve_hybrid_full_backend_name(
            hybrid_request,
            is_kda=profile.is_kda,
            is_dsa=profile.is_dsa_kda or profile.is_kimi_dsa_kda,
            is_qsa=profile.is_qsa,
        )
    return softmax_attn.backend_name


def _cache_backend_name(
    softmax_attn: SoftmaxAttnConfig,
    full_attn_backend_name: str | None,
    arch: AttentionArch,
) -> str:
    """Identify the cache producer, including MSA's dense sub-backend.

    This is startup compatibility metadata only. MSA builds its dense router
    from an MHA compute view of the config (see ``MSAHybridAttnBackend``) and
    its sparse router from the original config. Both share the same cache pool.
    """
    name = full_attn_backend_name or _get_default_backend_name(arch)
    if isinstance(softmax_attn, MSAConfig):
        dense_name = softmax_attn.full_attn_backend_name or "mha"
        return f"{name}:{dense_name}"
    return name


def _has_state_layers(config: AttnConfig) -> bool:
    """The plan actually carries recurrent state (hybrid arch + state labels)."""
    if config.component(LinearAttnConfig) is None:
        return False
    return any(
        layer_type in STATE_LAYER_TYPES
        for layer_type in config.component(SoftmaxAttnConfig).cache_layer_types
    )


def _resolve_cache_family(
    profile: _AttnSideProfile,
    config: AttnConfig,
) -> CacheModelFamily:
    """The one dispatch from family facts (plus built config) to the recipe."""
    if profile.model_profile is not None and profile.model_profile.cache_family:
        return profile.model_profile.cache_family
    if config.component(GlmLoopAttentionConfig) is not None:
        return "glm_loop"
    if config.component(DeepseekV41Config) is not None:
        return "deepseek_v41"
    # PLE and QSA are cache consumers even in a view without GDN layers.
    if profile.is_qwen4_exp:
        return "qwen4_exp"
    if profile.is_hybrid_gdn and _has_state_layers(config):
        return "qwen_gdn"
    if profile.is_mamba2 and _has_state_layers(config):
        return "mamba2"
    if profile.is_dsa_kda:
        return "glm53_flash"
    if profile.is_kda:
        return "kimi_k3"
    if profile.is_inkling:
        return "inkling"
    family = _ordinary_cache_family(config)
    if family is None:
        raise RuntimeError(
            "No cache recipe is registered for "
            f"attention config {type(config.component(SoftmaxAttnConfig)).__name__}"
        )
    return family


def _get_default_backend_name(arch: AttentionArch) -> str:
    if arch == AttentionArch.MLA:
        return "mla"
    if arch == AttentionArch.DSA:
        return "dsa"
    if arch == AttentionArch.MSA:
        return "msa"
    else:
        return "mha"


def _get_backend_cls(
    name: str | None,
    arch: AttentionArch,
    config: AttnConfig | None = None,
) -> type[AttentionBackend]:
    if config is not None and name in (None, _get_default_backend_name(arch)):
        spec = config.component(SoftmaxAttnConfig)
        if spec.paged_backend_cls is not None:
            return spec.paged_backend_cls
    if name is None:
        entry = _resolve_backend(_get_default_backend_name(arch))
        if entry is not None and arch in entry[0]:
            return entry[1]
        raise ValueError(
            f"No backend supports arch {arch}. Available: {list(_BACKEND_REGISTRY)}"
        )
    entry = _resolve_backend(name)
    if entry is None:
        raise ValueError(
            f"Unknown attention backend: {name!r}. Available: {list(_BACKEND_REGISTRY)}"
        )
    supported_archs, cls = entry
    if arch not in supported_archs:
        raise ValueError(
            f"Backend {name!r} does not support arch {arch}. "
            f"Supported archs: {supported_archs}"
        )
    return cls


def create_paged_router(
    config: AttnConfig,
    arch: AttentionArch,
    *,
    backend_name: str | None = None,
) -> AttentionBackend:
    """Build the CacheGroupRouter for one side's paged attention.

    The router builds one ``PagedAttentionBackend`` leaf per paged
    (history) cache group of the pool view bound later via
    ``set_cache_pool``; each leaf's kernel page size resolves from the
    config override, the leaf class default, or the group's own block
    granularity (``PagedAttentionBackend.resolve_kernel_page_size``).
    """
    from tokenspeed.runtime.layers.attention.backends.paged.router import (
        CacheGroupRouter,
    )

    spec = config.component(SoftmaxAttnConfig)
    if isinstance(spec, GlmLoopAttentionConfig):
        from tokenspeed.runtime.layers.attention.backends.glm_loop import (
            create_glm_loop_router,
        )

        return create_glm_loop_router(config, spec, backend_name)
    name = backend_name if backend_name is not None else spec.backend_name
    if name == "hybrid_linear_attn":
        # The composite sentinel _apply_backend_overrides writes into
        # server_args (and MHAConfig.generate copies into the spec). It
        # names the WRAPPER; the leaf under it auto-resolves from the arch.
        name = None
    leaf_cls = _get_backend_cls(name, arch, config)

    def leaf_factory(group_id: str, block_granularity: int):
        del group_id
        kernel_page_size = leaf_cls.resolve_kernel_page_size(config, block_granularity)
        # A fresh spec, never a mutate-restore of the shared component: leaf
        # construction happens lazily at set_cache_pool, and several leaves
        # interpret backend_name themselves (MHA/MLA kernel-solution maps),
        # so a wrapper-selecting name like 'dsa' must not reach them.
        leaf_spec = dataclasses.replace(spec, backend_name=name)
        return leaf_cls(config, leaf_spec, kernel_page_size=kernel_page_size)

    return CacheGroupRouter(
        leaf_factory,
        is_draft=bool(config.is_draft),
        spec_num_tokens=config.speculative_num_draft_tokens or 1,
        device=config.device,
        consumed_group_ids=(FULL_ATTENTION,) if name == "qsa" else None,
        query_sharded=config.qcp_size > 1,
    )


def _pin_fixed_kernel_page(
    config: AttnConfig,
    model_config: ModelConfig,
    backend_name: str | None,
) -> AttnConfig:
    """Pin a fixed-page leaf's kernel page on an ordinary side's config.

    The ordinary recipe makes one block span its prefix granularity and sizes
    that span to hold whole kernel pages (``OrdinaryRecipe.prefix_granularity``),
    so the page a leaf fixes must be visible before the plan. The leaf then
    resolves the same page from the pinned value. A flexible leaf runs at the
    block span and pins nothing; MSA builds a dense and a sparse leaf, and its
    recipe adds the sparse page itself.
    """
    from tokenspeed.runtime.layers.attention.backends.paged.base import (
        PagedAttentionBackend,
    )

    if config.kernel_page_size is not None or isinstance(
        config.component(SoftmaxAttnConfig), MSAConfig
    ):
        return config
    leaf_cls = _get_backend_cls(backend_name, model_config.attention_arch, config)
    if (
        not issubclass(leaf_cls, PagedAttentionBackend)
        or leaf_cls.default_kernel_page_size is None
    ):
        return config
    return dataclasses.replace(
        config, kernel_page_size=int(leaf_cls.default_kernel_page_size)
    )


def _validate_lcm_page_size(
    config: AttnConfig,
    *,
    prefix_granularity: int,
) -> None:
    """Require the scheduler page to contain whole configured kernel pages.

    An unset kernel_page_size means the backend resolves its registry
    default itself and owns the divisibility check for it.
    """
    if config.kernel_page_size is None:
        return
    kernel_page_size = int(config.kernel_page_size)
    if (
        prefix_granularity <= 0
        or kernel_page_size <= 0
        or prefix_granularity % kernel_page_size
    ):
        raise ValueError(
            "prefix granularity must be a positive multiple of kernel page "
            f"size, got {prefix_granularity} and {kernel_page_size}"
        )


# ---------- arch -> config class ----------

_CONFIG_CLS: dict[AttentionArch, type[SoftmaxAttnConfig]] = {
    AttentionArch.MHA: MHAConfig,
    AttentionArch.MLA: MLAConfig,
    AttentionArch.DSA: DSAConfig,
    AttentionArch.MSA: MSAConfig,
}

# Architectures declaring a linear-attention component, registered like
# _CONFIG_CLS. Whether a given checkpoint actually has linear layers is
# decided by generate() (NextN drafts may carry none).
_LINEAR_ATTN_CLS: dict[str, type[LinearAttnConfig]] = {
    arch: LinearAttnConfig
    for arch in (
        *_HYBRID_GDN_ARCHITECTURES,
        *_HYBRID_MLA_KDA_ARCHITECTURES,
        *_HYBRID_KIMI_DSA_KDA_ARCHITECTURES,
        # GLM NextN is one DSA layer. It reuses the target's mixed-layer
        # metadata but must not acquire a linear-attention component.
        *_HYBRID_DSA_KDA_TARGET_ARCHITECTURES,
    )
} | {arch: Mamba2Config for arch in _HYBRID_MAMBA2_ARCHITECTURES}


def _create_attn_config(
    server_args: ServerArgs, model_config: ModelConfig, is_draft: bool = False
) -> AttnConfig:
    arch = model_config.attention_arch
    if arch not in _CONFIG_CLS:
        raise NotImplementedError(f"Not supported Attention Arch: {arch!r}")
    profile = model_config.model_profile
    if profile is not None and profile.create_attention_config is not None:
        config = profile.create_attention_config(server_args, model_config, is_draft)
        if not isinstance(config, AttnConfig):
            raise TypeError(
                "ModelProfile.create_attention_config must return AttnConfig"
            )
        if config.is_draft != is_draft:
            raise ValueError(
                "ModelProfile.create_attention_config must build the config for "
                f"is_draft={is_draft}, got is_draft={config.is_draft}"
            )
        if config.component(LinearAttnConfig) is not None:
            raise ValueError(
                "ModelProfile.create_attention_config must leave linear attention "
                "composition to the runtime"
            )
    else:
        if isinstance(model_config.hf_config, GlmLoopConfig):
            config_cls = GlmLoopDSAConfig if is_draft else GlmLoopAttentionConfig
        elif is_deepseek_v41_config(model_config.hf_config):
            config_cls = DeepseekV41Config
        else:
            config_cls = _CONFIG_CLS[arch]
        config = config_cls.generate(server_args, model_config, is_draft)
    # Extra components are built through the same generate() protocol and
    # composed into config.components (consumers look them up by class via
    # ``component()``).
    linear_attn = _linear_attn_component(server_args, model_config, is_draft)
    if not is_draft:
        history_capacity = server_args.resolve_linear_attn_history_capacity(
            resolve_model_linear_attention(model_config)
            if linear_attn is not None
            else None
        )
        if history_capacity is not None:
            assert linear_attn is not None
            if (
                server_args.gdn_verify_backend in FLASHINFER_GDN_VERIFY_BACKENDS
                and config.dtype != torch.bfloat16
            ):
                raise ValueError(
                    f"--gdn-verify-backend {server_args.gdn_verify_backend} requires "
                    f"BF16 activations (got {config.dtype}). Set --dtype bfloat16."
                )
            linear_attn = dataclasses.replace(
                linear_attn,
                history_capacity=history_capacity,
                gdn_verify_backend=server_args.gdn_verify_backend,
            )
    if linear_attn is not None:
        config = dataclasses.replace(
            config, components=config.components + (linear_attn,)
        )
    if _resolve_attn_side(model_config, requested_backend=None).is_qsa:
        from tokenspeed.runtime.layers.attention.configs.qsa import QSAConfig

        qsa = QSAConfig.generate(server_args, model_config, is_draft)
        config = dataclasses.replace(config, components=config.components + (qsa,))
    return config


def _linear_attn_component(
    server_args: ServerArgs, model_config: ModelConfig, is_draft: bool
) -> LinearAttnConfig | None:
    """The linear-attention component, or None for a model without one.

    A plugin profile that declares ``linear_attention`` must get it: serving
    the model through full attention alone would be silently wrong. The
    in-tree schema is the one linear-config reader today, so the checkpoint
    config must expose ``linear_layer_ids`` and the geometry fields
    ``LinearAttnConfig.generate`` reads.
    """
    if model_config.model_profile is not None:
        profile_linear = model_config.model_profile.linear_attention
        if profile_linear is None:
            return None
        linear_attn = LinearAttnConfig.generate(server_args, model_config, is_draft)
        if linear_attn is None:
            raise ValueError(
                f"model profile declares linear_attention={profile_linear!r} "
                "but the checkpoint config exposes no linear_layer_ids; "
                "declare the linear geometry LinearAttnConfig reads, or drop "
                "linear_attention from the profile"
            )
        return linear_attn
    architectures = getattr(model_config.hf_config, "architectures", None) or ()
    linear_cls = next(
        (_LINEAR_ATTN_CLS[a] for a in architectures if a in _LINEAR_ATTN_CLS),
        None,
    )
    if linear_cls is None:
        return None
    return linear_cls.generate(server_args, model_config, is_draft)


def _create_attn_backend(
    arch: AttentionArch,
    config: AttnConfig,
) -> AttentionBackend:
    return _create_attn_backend_with_name(
        config.component(SoftmaxAttnConfig).backend_name, arch, config
    )


def _create_attn_backend_with_name(
    name: str | None,
    arch: AttentionArch,
    config: AttnConfig,
) -> AttentionBackend:
    from tokenspeed.runtime.layers.attention.backends.paged.base import (
        PagedAttentionBackend,
    )

    cls = _get_backend_cls(name, arch, config)
    if issubclass(cls, PagedAttentionBackend):
        # Paged leaves are served through the cache-group router: one leaf
        # per history group, blocks -> kernel pages mapped in one place.
        return create_paged_router(config, arch, backend_name=name)
    spec = dataclasses.replace(
        config.component(SoftmaxAttnConfig),
        backend_name=name,
    )
    return cls(config, spec)


def _resolve_hybrid_full_backend_name(
    requested_name: str | None,
    *,
    is_kda: bool,
    is_dsa: bool,
    is_qsa: bool,
) -> str | None:
    """Resolve the compute backend that consumes the hybrid history cache."""
    name = None if requested_name == HYBRID_LINEAR_ATTN_BACKEND else requested_name
    if is_qsa:
        if name is not None:
            logger.warning(
                "Qwen4-Exp QSA pins its sparse dispatch to the qsa backend; "
                f"ignoring explicit attention backend {requested_name!r}",
            )
        return "qsa"
    if is_dsa and name is None:
        return "dsa"
    # NVIDIA K3 defaults to its CuteDSL history consumer. AMD keeps the
    # generic MLA backend; explicit user choices remain authoritative.
    if is_kda and name is None and not current_platform().is_amd:
        return "tokenspeed_mla"
    return name


def _kda_linear_attn_backend(
    server_args: ServerArgs, config: AttnConfig
) -> AttentionBackend:
    from tokenspeed.runtime.layers.attention.backends.state.kda import (
        KdaAttnBackend,
        resolve_kda_backend,
    )

    return KdaAttnBackend(
        config,
        config.component(SoftmaxAttnConfig),
        enable_prefill_graph=not server_args.disable_kda_prefill_graph,
        kda_backend=resolve_kda_backend(server_args.kda_backend.strip().lower()),
        writes_state_checkpoints_in_forward=server_args.writes_state_checkpoints_in_forward,
    )


def _gdn_linear_attn_backend(
    server_args: ServerArgs, config: AttnConfig
) -> AttentionBackend:
    from tokenspeed.runtime.layers.attention.backends.state.gdn import (
        GdnAttnBackend,
    )

    return GdnAttnBackend(
        config,
        config.component(SoftmaxAttnConfig),
        writes_state_checkpoints_in_forward=(
            server_args.writes_state_checkpoints_in_forward
        ),
        defer_recurrent_state=(
            server_args.enable_deferred_gdn_state
            and not server_args.decode_monokernel
            and server_args.pipeline_parallel_size == 1
        ),
    )


def _mamba2_linear_attn_backend(
    server_args: ServerArgs, config: AttnConfig
) -> AttentionBackend:
    del server_args
    from tokenspeed.runtime.layers.attention.backends.state.mamba2 import (
        Mamba2AttnBackend,
    )

    return Mamba2AttnBackend(config, config.component(SoftmaxAttnConfig))


# Linear-attention backends by name: ``factory(server_args, config)`` builds
# the backend a hybrid model's linear layers run on. Plugins add entries via
# ``tokenspeed.runtime.plugins.registry.register_linear_attention_backend``.


def _create_hybrid_linear_attn_backend(
    server_args: ServerArgs,
    model_config: ModelConfig,
    config: AttnConfig,
    *,
    pool,
    full_attn_backend_name: str | None,
    linear_attention: str,
) -> AttentionBackend:
    """Create a hybrid backend for a linear-attention model.

    ``linear_attention`` names the registered backend of the linear layers:
    ``gdn`` (Qwen3.5, MHA base), ``kda`` (Kimi-K3, MLA base; GLM-5.3-Flash,
    DSA base) or a plugin's. Both sub-backends bind to the one shared cache
    pool through the wrapper's ``set_cache_pool``. ``pool`` is inspected here
    only to select the consumers local to this model view.
    """
    from tokenspeed.runtime.layers.attention.backends.hybrid.linear import (
        HybridLinearAttnBackend,
    )

    linear_factory = _LINEAR_ATTN_BACKENDS.get(linear_attention)
    if linear_factory is None:
        raise ValueError(
            f"Unknown linear attention backend {linear_attention!r}; available: "
            f"{sorted(_LINEAR_ATTN_BACKENDS)}"
        )
    hf_config = model_config.hf_config
    text_config = getattr(hf_config, "text_config", hf_config)
    full_attn_layers = text_config.full_attention_layer_ids
    # The paged full-attention router (MHA, MLA or DSA leaves by arch): the
    # user's original choice if provided, otherwise auto-selected.
    full_attn_backend = _create_attn_backend_with_name(
        full_attn_backend_name,
        model_config.attention_arch,
        config,
    )

    # Create mamba/linear attention backend. Only propagate the configured
    # verify width when spec-dec is actually enabled — matches MLAConfig /
    # MHAConfig.generate. Otherwise the AttnConfig sentinel (1) wins so
    # non-spec hybrid decode doesn't get misclassified as target verify /
    # draft extend by `self.spec_num_tokens > 1`.
    if server_args.speculative_algorithm is not None:
        if server_args.disaggregation_mode == "prefill":
            # The prefill role only executes committed prefill state. A KDA
            # backend starts allocating replay payloads in set_kv_pool, before
            # explicit workspace preparation, so its verify width must already
            # be one. Keep the original target/draft configs intact for
            # logical cache geometry and other backend views.
            config = dataclasses.replace(config, speculative_num_draft_tokens=1)
        else:
            config.speculative_num_draft_tokens = (
                server_args.speculative_num_draft_tokens
            )

    # The linear component's presence decides whether this model actually
    # has any linear / mamba layers. A draft model on a hybrid-GDN target
    # (e.g. MTP on Qwen3.5) shares the same architecture class as the
    # target but commonly ships with *zero* mamba layers; such a view has no
    # state groups to consume, so the router alone serves it.
    linear_attn = config.component(LinearAttnConfig)

    if linear_attn is None or not pool.state_group_by_layer:
        logger.info(
            f"Created hybrid_linear_attn backend: {len(full_attn_layers):d} full attn "
            "layers, 0 linear "
            "attn layers in this cache view (skipping linear backend)",
        )
        backend = full_attn_backend
    else:
        linear_attn_backend = linear_factory(server_args, config)
        backend = HybridLinearAttnBackend(
            full_attn_backend, linear_attn_backend, full_attn_layers
        )
        logger.info(
            f"Created hybrid_linear_attn backend: {len(full_attn_layers):d} full attn "
            f"layers, {len(linear_attn.layer_ids):d} linear attn layers, "
            f"{'LCM state fields'!s}",
        )
    if is_qwen4_exp(hf_config):
        from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp import (
            Qwen4ExpBackend,
        )

        backend = Qwen4ExpBackend.from_cache_view(config, pool, backend)
    return backend


def _create_target_components(
    *,
    server_args,
    model_config,
    config,
    cache_spec: CachePoolSpec,
    arena: CacheArena,
    rank: int,
    full_attn_backend_name: str | None,
    linear_attention: str | None,
    is_inkling: bool,
    backend: AttentionBackend | None,
):
    """The target's compute view onto the shared arena + target backend.

    ``backend`` reuses an existing one, for a caller that is building a
    replacement arena for backends it already owns.
    """
    # The arena owns every planned field; this view binds only the target
    # model's layer window.
    pool = create_cache_pool(
        cache_spec,
        config,
        arena,
        num_layers=len(cache_spec.layer_types),
        rank=rank,
    )
    if backend is not None:
        return backend, pool
    with arena.memory_saver_adapter.named_region("attention_state"):
        if linear_attention is not None:
            backend = _create_hybrid_linear_attn_backend(
                server_args,
                model_config,
                config,
                pool=pool,
                full_attn_backend_name=full_attn_backend_name,
                linear_attention=linear_attention,
            )
            return backend, pool

        backend = _create_attn_backend(model_config.attention_arch, config)
        if not is_inkling:
            return backend, pool

        from tokenspeed.runtime.layers.attention.backends.specific.inkling import (
            InklingAttnBackend,
        )

        text_config = model_config.hf_config.get_text_config()
        backend = InklingAttnBackend.from_config(
            backend,
            text_config,
            config,
            num_layers=text_config.num_conv_layers,
            is_draft=False,
            enable_layerwise_cache_ready=(
                server_args.disaggregation_mode == "prefill"
                and server_args.disaggregation_layerwise_interval > 0
            ),
        )
        return backend, pool


def _create_draft_components(
    *,
    server_args,
    model_config,
    config,
    pool,
    cache_spec: CachePoolSpec,
    num_target_layers: int,
    full_attn_backend_name: str | None,
    is_heterogeneous: bool,
    linear_attention: str | None,
    is_inkling: bool,
    backend: AttentionBackend | None,
):
    """Draft backend + the ONE arena viewed through the draft's layer window.

    One big model, one arena: draft layers are continuation layers of the
    merged plan, so the draft pool is a second compute view whose
    ``field_layer_offset`` places its LOCAL layer ids (a NextN draft's one
    layer is layer 0) onto the continuation range. Nothing remaps ids on the
    way through -- the view *is* the mapping, and an id outside the window is
    rejected rather than silently offset onto another model's planes.
    """
    if config is None:
        return None, None
    if is_heterogeneous and (linear_attention is not None or is_inkling):
        raise RuntimeError(
            "heterogeneous cache views currently support ordinary drafts only"
        )
    num_layers = model_config.num_attention_layers
    # The draft view's transfer counter stays local/None; heterogeneous PD is
    # rejected before construction.
    draft_pool = create_cache_pool(
        cache_spec,
        config,
        pool.arena,
        num_layers=num_layers,
        rank=pool.rank,
        field_layer_offset=num_target_layers,
    )
    if backend is not None:
        return backend, draft_pool
    with pool.arena.memory_saver_adapter.named_region("attention_state"):
        if linear_attention is not None:
            backend = _create_hybrid_linear_attn_backend(
                server_args,
                model_config,
                config,
                pool=draft_pool,
                full_attn_backend_name=full_attn_backend_name,
                linear_attention=linear_attention,
            )
            return backend, draft_pool

        backend = _create_attn_backend(model_config.attention_arch, config)
        if is_inkling:
            from tokenspeed.runtime.layers.attention.backends.specific.inkling import (
                InklingAttnBackend,
            )

            # Depth layers carry conv checkpoint fields as continuation tenants
            # of the target's kvconv/hiddenconv groups; the draft gets the same
            # paged bridges (publish/restore) the target wrapper gets.
            text_config = model_config.hf_config.get_text_config()
            backend = InklingAttnBackend.from_config(
                backend,
                text_config,
                config,
                num_layers=num_layers,
                is_draft=True,
                enable_layerwise_cache_ready=False,
            )
        return backend, draft_pool


def _prepare_fixed_workspaces(
    *,
    verify_width: int,
    config,
    backend,
    draft_backend,
    uses_paged_state_verify: bool,
    is_inkling: bool,
    qsa_bf16_scratch: QSABf16ScratchPlan | None,
    expected_bytes: int,
    pool_options: object | None = None,
    draft_pool_options: object | None = None,
) -> None:
    """Allocate the fixed workspaces the recipe reserved from the cache budget
    for the attention backends (``CacheRecipe.workspace_bytes`` less
    ``pool_workspace_bytes``, which the cache pool allocates) and check the
    bytes agree. The verify width is the target backend's resolved width,
    including one for ordinary decode.

    The verify workspaces of the paged-state families, Qwen4-Exp's QSA BF16
    prefill scratch (``qsa_bf16_scratch``, the target's) and the history
    gather workspace of GPU DSA, under query context parallelism or a KVP
    prefill over gathered histories: the target tree allocates the latter
    once and a query-context-parallel draft tree gathers into the same
    buffers (the draft's extend step follows the target's forward on the
    same stream), so the plan budgets one workspace.

    Ascend prefill workspaces belong to each target/draft backend and are
    reused by its layers. Their Torch-managed storage is included in this check
    and in allocator statistics.
    """
    from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp import (
        Qwen4ExpBackend,
        qwen4_exp_backend,
    )

    prefill_bytes = backend.preallocate_prefill_workspace(pool_options)
    if draft_backend is not None:
        prefill_bytes += draft_backend.preallocate_prefill_workspace(draft_pool_options)
    allocated = bool(prefill_bytes)
    actual_bytes = prefill_bytes
    if dsa_kvp_history_prefill(config):
        actual_bytes += backend.preallocate_history_gather_workspace(config.context_len)
        allocated = True
    if isinstance(backend, Qwen4ExpBackend) or (
        uses_paged_state_verify and expected_bytes > actual_bytes
    ):
        actual_bytes += backend.preallocate_verify_workspace(
            config.max_bs, verify_width
        )
        allocated = True
    elif is_inkling:
        actual_bytes += backend.fixed_workspace_bytes()
        if draft_backend is not None:
            actual_bytes += draft_backend.fixed_workspace_bytes()
        allocated = True
    if qsa_bf16_scratch is not None:
        actual_bytes += qwen4_exp_backend(backend).preallocate_qsa_bf16_scratch(
            qsa_bf16_scratch
        )
        allocated = True
    # V4.1 allocates its gathered projections and per-request packed history
    # per forward; it has no DSA history gather workspace to reserve.
    if config.qcp_size > 1 and config.component(DeepseekV41Config) is None:
        actual_bytes += backend.preallocate_history_gather_workspace(config.context_len)
        allocated = True
        if draft_backend is not None:
            workspace = backend.history_gather_workspace()
            if workspace is None:
                raise RuntimeError(
                    "query context parallelism needs the target's history gather "
                    "workspace for the draft to share"
                )
            draft_backend.adopt_history_gather_workspace(workspace)
    if not allocated:
        return
    if actual_bytes != expected_bytes:
        raise RuntimeError(
            "planned fixed workspace does not match allocated tensors: "
            f"{expected_bytes} planned, {actual_bytes} allocated"
        )


# ---------- public API ----------
def _narrow_spec_for_pp(
    spec: CachePoolSpec,
    ownership: CacheLayerOwnership,
    *,
    device: torch.device | str | None = None,
) -> CachePoolSpec:
    """Chunk-pipeline stage: physically allocate only this stage's layers'
    planes. The logical geometry (parents, packing, page math) stays the
    full model's so every rank's scheduler plans identically. The caller
    retains the complete plan separately for the PD wire contract.
    """
    stage_start, stage_end = ownership.resident_cache_window
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.storage import (
        plan_cache_storage,
    )

    memory_plan = spec.memory_plan.narrow_to_layers(stage_start, stage_end)
    offload = None if spec.storage_plan is None else spec.storage_plan.offload
    return dataclasses.replace(
        spec,
        memory_plan=memory_plan,
        storage_plan=plan_cache_storage(
            memory_plan, spec.cache_group_specs, offload=offload, device=device
        ),
    )


def _validate_mla_dcp_backend(
    name: str | None, arch: AttentionArch, config: AttnConfig | None = None
) -> None:
    backend_cls = _get_backend_cls(name, arch, config)
    if not backend_cls.supports_mla_dcp:
        raise ValueError(
            f"Attention backend {name or _get_default_backend_name(arch)!r} "
            "does not support MLA DCP "
            "(supports_mla_dcp=False)"
        )


def _draft_only_group_ids(
    spec: CachePoolSpec, *, num_target_layers: int
) -> frozenset[str]:
    """Cache groups whose every field belongs to a draft layer."""
    target, draft = set(), set()
    for field in spec.memory_plan.fields:
        owner = (
            draft
            if cache_field_layer_id(field.field_id) >= num_target_layers
            else target
        )
        owner.add(field.group_id)
    return frozenset(draft - target)


def _validate_hybrid_kvp_cache(
    spec: CachePoolSpec, *, kvp_size: int, num_target_layers: int
) -> None:
    """Validate declared storage, independent of recipe name or inheritance.

    A sliding-window group is a draft's own window (``num_target_layers``
    tells draft layers apart), which every rank keeps whole.
    """
    groups = spec.cache_group_specs
    if not any(group.attn_kind == "full_history" for group in groups):
        raise ValueError("Hybrid MLA KVP requires a full-history cache group")
    draft_groups = _draft_only_group_ids(spec, num_target_layers=num_target_layers)
    for group in groups:
        if group.attn_kind == "sliding_window" and group.group_id not in draft_groups:
            raise ValueError(
                f"Hybrid MLA KVP cache group {group.group_id!r} "
                "must be a full-history group"
            )
        expected = kvp_size if group.attn_kind == "full_history" else 1
        if group.shard_count != expected:
            raise ValueError(
                f"Hybrid MLA KVP cache group {group.group_id!r} ({group.attn_kind}) "
                f"requires shard_count={expected}, got {group.shard_count}"
            )


def _validate_unsharded_draft_storage(
    spec: CachePoolSpec, *, num_target_layers: int
) -> None:
    """A draft configured without KVP must not land in a page-sharded group.

    Its attention reads every page as local. PD cannot transfer a GQA draft's
    K/V head rows out of one (ts-pd layout/route.rs), and MLA DCP decode reads
    no sliding window.
    """
    shard_counts = {
        group.group_id: group.shard_count for group in spec.cache_group_specs
    }
    for field in spec.memory_plan.fields:
        if cache_field_layer_id(field.field_id) < num_target_layers:
            continue
        if shard_counts[field.group_id] > 1:
            raise ValueError(
                "--kv-parallel-size > 1 page-shards cache group "
                f"{field.group_id!r}, which holds the cache of a draft "
                "configured without KVP (K/V head rows, or a sliding-window "
                "MLA latent). Launch with --kv-parallel-size 1, or use a draft "
                "its recipe hosts in an unsharded group (Kimi-K3: a block "
                "draft whose every layer slides)"
            )


def create_attn_components(
    server_args: ServerArgs,
    model_config: ModelConfig,
    gpu_id: int,
    rank: int,
    gpu_memory: float,
    enable_memory_saver: bool = False,
    draft_model_config: ModelConfig | None = None,
    decode_input_tokens: int = 1,
    overlap_schedule_depth: int = 0,
    *,
    graph_reserve_bytes: int,
    post_profile_bytes: int,
    probe_batch_rows: int | None,
    profiled_cache_bytes: int | None,
    reuse_target_backend: AttentionBackend | None,
    reuse_draft_backend: AttentionBackend | None,
) -> AttentionBuild:
    """Build attention resources and return their explicit cache placement."""
    if probe_batch_rows is not None and graph_reserve_bytes:
        # An arena sized by block count ignores the budget, so it cannot honour one.
        raise ValueError(
            f"a probe arena of {probe_batch_rows} blocks cannot also "
            f"reserve {graph_reserve_bytes} bytes: the two size the pool by "
            "different rules and only one of them can be applied"
        )
    validate_attention_backend_name(
        server_args.attention_backend, flag="--attention-backend"
    )
    validate_attention_backend_name(
        server_args.drafter_attention_backend, flag="--drafter-attention-backend"
    )
    target = _resolve_attn_side(model_config, server_args.attention_backend)
    draft = (
        _resolve_attn_side(draft_model_config, server_args.drafter_attention_backend)
        if draft_model_config is not None
        else None
    )
    _check_pd_support(
        server_args, target, draft, has_draft_model=draft_model_config is not None
    )
    _apply_backend_overrides(server_args, target, draft)

    config = _create_attn_config(server_args, model_config)
    softmax_attn = config.component(SoftmaxAttnConfig)
    cache_family = _resolve_cache_family(target, config)
    target_full_attn_backend_name = _resolve_full_attn_backend_name(
        target, softmax_attn, hybrid_request=target.requested_backend
    )
    if (
        config.kvp_size > 1
        # V4.1 validates KVP in its config and specialized recipe.
        and softmax_attn.backend_name != "deepseek_v41"
        and (
            model_config.attention_arch in (AttentionArch.MLA, AttentionArch.DSA)
            or target.is_hybrid_linear
        )
    ):
        _validate_mla_dcp_backend(
            target_full_attn_backend_name, model_config.attention_arch, config
        )
    if config.kvp_size > 1 and target.is_hybrid_linear:
        resolved_softmax = dataclasses.replace(
            softmax_attn, backend_name=target_full_attn_backend_name
        )
        config = dataclasses.replace(
            config,
            components=tuple(
                resolved_softmax if component is softmax_attn else component
                for component in config.components
            ),
        )
        softmax_attn = resolved_softmax
    draft_attn_config = (
        _create_attn_config(server_args, draft_model_config, is_draft=True)
        if draft is not None and not draft.is_dspark
        else None
    )
    draft_softmax_attn = (
        draft_attn_config.component(SoftmaxAttnConfig)
        if draft_attn_config is not None
        else None
    )
    draft_full_attn_backend_name = (
        # The draft's hybrid sub-backend request is its config's own
        # resolution, not the user's target choice.
        _resolve_full_attn_backend_name(
            draft, draft_softmax_attn, hybrid_request=draft_softmax_attn.backend_name
        )
        if draft_attn_config is not None
        else None
    )
    # A draft model's own profile is authoritative for its cache layout. One that
    # leaves cache_family None declares nothing: it binds like an undeclared
    # draft, so the same draft serves an ordinary target (as an MHA view) and a
    # custom family (through that family's own recipe).
    draft_profile = (
        draft_model_config.model_profile if draft_attn_config is not None else None
    )
    draft_family_declared = (
        draft_profile is not None and draft_profile.cache_family is not None
    )
    if draft_family_declared:
        draft_cache_family = draft_profile.cache_family
    elif draft_attn_config is not None and draft.is_inkling:
        # The softmax config alone cannot tell a convolutional draft from MHA.
        draft_cache_family = "inkling"
    else:
        draft_cache_family = _ordinary_cache_family(draft_attn_config)
    heterogeneous_draft_family = _resolve_heterogeneous_draft_family(
        cache_family,
        draft_cache_family,
        draft_family_declared=draft_family_declared,
    )
    # One profile per boot, where a boot without a reserve takes it; a rebuild reuses it.
    if profiled_cache_bytes is None:
        profiled_cache_bytes = profile_available_cache_memory_bytes(
            attn_config=config,
            gpu_id=gpu_id,
            rank=rank,
            tp_size=server_args.mapping.world_size,
            gpu_memory_utilization=server_args.gpu_memory_utilization,
            gpu_memory_reserve_gib=server_args.gpu_memory_reserve_gib,
            total_gpu_memory=gpu_memory,
            post_profile_bytes=post_profile_bytes,
            world_group=server_args.mapping.world_group,
        )
    cache_memory = reserve_cache_budget(profiled_cache_bytes, graph_reserve_bytes)
    if cache_family in _ORDINARY_CACHE_FAMILIES:
        config = _pin_fixed_kernel_page(
            config, model_config, target_full_attn_backend_name
        )
        if draft_attn_config is not None:
            draft_attn_config = _pin_fixed_kernel_page(
                draft_attn_config, draft_model_config, draft_full_attn_backend_name
            )
    recipe = cache_recipe(
        cache_family,
        server_args=server_args,
        model_config=model_config,
        attn_config=config,
        draft_model_config=draft_model_config,
        draft_attn_config=draft_attn_config,
        cache_budget_bytes=cache_memory,
        decode_input_tokens=decode_input_tokens,
        overlap_schedule_depth=overlap_schedule_depth,
        probe_batch_rows=probe_batch_rows,
    )
    # Reserved from the budget by the recipe, allocated below; a family
    # without QSA layers refuses --enable-qsa-prefill-bf16-scratch here.
    qsa_bf16_scratch = recipe.qsa_bf16_scratch_plan
    num_draft_cache_layers = recipe.num_draft_layers
    num_target_cache_layers = len(recipe.layer_types) - num_draft_cache_layers
    from tokenspeed.runtime.distributed.pp_stage import pp_target_cache_windows

    owners = pipeline_cache_ownership(
        num_target_cache_layers,
        num_draft_cache_layers,
        pp_target_cache_windows(
            server_args.mapping, model_config, num_target_cache_layers
        ),
    )
    layer_ownership = owners[server_args.mapping.pp_rank]
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager as pg_manager,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.capacity import (
        agree_cache_capacity,
    )

    capacity_group = (
        pg_manager.get_process_group("gloo", server_args.mapping.world_group)
        if server_args.mapping.world_size > 1
        else None
    )
    cache_setup = recipe.setup_for_layers(
        resident_cache_window=layer_ownership.resident_cache_window,
        synchronize_capacity=partial(
            agree_cache_capacity,
            cpu_group=capacity_group,
            probe=probe_batch_rows is not None,
        ),
    )
    if probe_batch_rows is not None:
        check_probe_cache_fits(cache_setup.cache_budget_bytes, profiled_cache_bytes)
    spec = cache_setup.spec
    if config.kvp_size > 1 and target.is_hybrid_linear:
        _validate_hybrid_kvp_cache(
            spec,
            kvp_size=config.kvp_size,
            num_target_layers=num_target_cache_layers,
        )
    if (
        config.kvp_size > 1
        and draft_attn_config is not None
        and draft_attn_config.kvp_size == 1
    ):
        _validate_unsharded_draft_storage(
            spec, num_target_layers=num_target_cache_layers
        )
    cache_fields_by_stage, stage_schedules = cache_field_placement(
        spec.memory_plan, owners
    )
    target_spec = spec
    draft_view_spec = None
    if num_draft_cache_layers:
        # Transfer fields need one owner even when target and draft share a
        # cache family, so both compute views use disjoint layer windows.
        target_spec = spec.layer_view(
            first_layer=0,
            num_layers=num_target_cache_layers,
        )
        draft_view_spec = spec.layer_view(
            first_layer=num_target_cache_layers,
            num_layers=num_draft_cache_layers,
            family=heterogeneous_draft_family,
        )
    prefix_granularity = spec.memory_plan.prefix_granularity
    _validate_lcm_page_size(
        config,
        prefix_granularity=prefix_granularity,
    )
    if draft_attn_config is not None:
        _validate_lcm_page_size(
            draft_attn_config,
            prefix_granularity=prefix_granularity,
        )
    cache_budget_bytes = cache_setup.cache_budget_bytes
    fixed_workspace_bytes = cache_setup.fixed_workspace_bytes
    # A probe arena is not the served geometry; it must not read as one.
    logger.log(
        logging.DEBUG if probe_batch_rows is not None else logging.INFO,
        f"Cache profile: parent_bytes={spec.memory_plan.lcm_block_bytes:d}, P="
        f"{spec.memory_plan.prefix_granularity:d}, parents="
        f"{spec.memory_plan.num_lcm_blocks:d}, token_capacity={spec.token_capacity:d}, "
        f"layers={len(spec.layer_types):d} (draft {num_draft_cache_layers:d}), "
        "groups="
        f"{ {group.group_id: group.cache_blocks_per_lcm_block for group in spec.memory_plan.groups}!s}",
    )

    # One model, one arena: the merged plan's single allocation, which every
    # compute view below (target, draft) is a layer window onto.
    logical_plan = None
    if server_args.mapping.has_pp:
        logical_plan = spec.memory_plan
        spec = _narrow_spec_for_pp(spec, layer_ownership, device=config.device)
        target_spec = dataclasses.replace(target_spec, memory_plan=spec.memory_plan)
        if draft_view_spec is not None:
            draft_view_spec = dataclasses.replace(
                draft_view_spec, memory_plan=spec.memory_plan
            )
    logger.log(
        logging.DEBUG if probe_batch_rows is not None else logging.INFO,
        f"Cache resident: pp_rank={server_args.mapping.pp_rank}, "
        f"window={layer_ownership.resident_cache_window}, "
        f"parent_bytes={sum(plane.bytes_per_lcm_block for plane in spec.memory_plan.planes)}, "
        f"parents={spec.memory_plan.num_lcm_blocks}, "
        f"local_limit={cache_setup.local_parent_limit}, "
        f"agreed_limit={cache_setup.agreed_parent_limit}, "
        f"arena_bytes={spec.memory_plan.arena_bytes}, "
        f"fixed_workspace_bytes={fixed_workspace_bytes}, "
        f"budget_bytes={cache_budget_bytes}",
    )
    layout_log_level = logging.DEBUG if probe_batch_rows is not None else logging.INFO
    if logger.isEnabledFor(layout_log_level):
        build = "probe" if probe_batch_rows is not None else "serving"
        logger.log(
            layout_log_level,
            f"CacheRecipe {type(recipe).__name__} ({spec.family}): "
            f"build={build}, pp_rank={server_args.mapping.pp_rank}\n"
            f"{format_cache_layout(spec.memory_plan)}",
        )
    arena_device_pool = cache_arena_pool(
        disaggregation_mode=server_args.disaggregation_mode,
        ib_device=server_args.disaggregation_ib_device,
        enable_memory_saver=enable_memory_saver,
        device=config.device,
    )
    if probe_batch_rows is not None:
        arena = create_probe_cache_arena(
            spec,
            device=config.device,
            enable_memory_saver=enable_memory_saver,
            backup_device_kv=server_args.backup_device_kv,
            device_pool=arena_device_pool,
        )
    else:
        use_unified_host_storage = (
            spec.storage_plan is not None
            and spec.storage_plan.offload is not None
            and bool(spec.storage_plan.offload.independent_group_ids)
        )
        if use_unified_host_storage:
            from tokenspeed.runtime.cache.disk import host_block_alignment
            from tokenspeed.runtime.distributed.process_group_manager import (
                process_group_manager as pg_manager,
            )

            cpu_group = (
                pg_manager.get_process_group("gloo", server_args.mapping.world_group)
                if server_args.mapping.world_size > 1
                else None
            )
            arena = create_cache_arena(
                spec,
                device=config.device,
                enable_memory_saver=enable_memory_saver,
                backup_device_kv=server_args.backup_device_kv,
                device_pool=arena_device_pool,
                use_unified_host_storage=True,
                host_block_alignment=host_block_alignment(server_args),
                host_register_chunk_bytes=int(
                    server_args.kvstore_host_register_chunk_size * 1024**3
                ),
                host_register_serialize=server_args.kvstore_host_register_serialize,
                host_headroom_bytes=server_args.kvstore_host_headroom_gib * 1024**3,
                nprocs_per_node=server_args.mapping.nprocs_per_node,
                world_cpu_group=cpu_group,
            )
        else:
            arena = create_cache_arena(
                spec,
                device=config.device,
                enable_memory_saver=enable_memory_saver,
                backup_device_kv=server_args.backup_device_kv,
                device_pool=arena_device_pool,
                use_unified_host_storage=False,
            )
    backend, pool = _create_target_components(
        backend=reuse_target_backend,
        server_args=server_args,
        model_config=model_config,
        config=config,
        cache_spec=target_spec,
        arena=arena,
        rank=rank,
        full_attn_backend_name=target_full_attn_backend_name,
        linear_attention=target.linear_attention,
        is_inkling=target.is_inkling,
    )
    draft_attn_backend, draft_pool = _create_draft_components(
        backend=reuse_draft_backend,
        server_args=server_args,
        model_config=draft_model_config,
        config=(
            draft_attn_config
            if not server_args.mapping.has_pp or layer_ownership.owns_draft_cache
            else None
        ),
        pool=pool,
        cache_spec=draft_view_spec,
        num_target_layers=num_target_cache_layers,
        full_attn_backend_name=draft_full_attn_backend_name,
        is_heterogeneous=heterogeneous_draft_family is not None,
        linear_attention=draft.linear_attention if draft is not None else None,
        is_inkling=draft is not None and draft.is_inkling,
    )

    # Bind the pools before CUDA-graph state allocation: backends learn
    # their group geometry (and buffer sizing) from the pool's published
    # specs. Every LCM pool publishes a cache contract, so there is no
    # separate contract-marking step.
    with arena.memory_saver_adapter.named_region("attention_state"):
        for side_backend, side_pool in (
            (backend, pool),
            (draft_attn_backend, draft_pool),
        ):
            if side_backend is None or side_pool is None:
                continue
            side_backend.set_cache_pool(side_pool)

        _prepare_fixed_workspaces(
            verify_width=int(config.speculative_num_draft_tokens or 1),
            config=config,
            backend=backend,
            draft_backend=draft_attn_backend,
            uses_paged_state_verify=cache_setup.uses_paged_state_verify,
            is_inkling=cache_family == "inkling",
            qsa_bf16_scratch=qsa_bf16_scratch,
            # The pool allocated its own share when it was built.
            expected_bytes=fixed_workspace_bytes - cache_setup.pool_workspace_bytes,
            pool_options=target_spec.pool_options,
            draft_pool_options=(
                draft_view_spec.pool_options if draft_view_spec is not None else None
            ),
        )

    cache_storage = _cache_storage_report(
        configured_cache_bytes=cache_budget_bytes,
        pool=pool,
        fixed_workspace_bytes=fixed_workspace_bytes,
        prefill_kv_capacity=backend.prefill_kv_capacity,
    )

    return AttentionBuild(
        attention_backend_name=_cache_backend_name(
            softmax_attn, target_full_attn_backend_name, model_config.attention_arch
        ),
        draft_attention_backend_name=(
            _cache_backend_name(
                draft_softmax_attn,
                draft_full_attn_backend_name,
                draft_model_config.attention_arch,
            )
            if draft_attn_backend is not None
            else ""
        ),
        attn_backend=backend,
        token_to_kv_pool=pool,
        draft_attn_backend=draft_attn_backend,
        draft_token_to_kv_pool=draft_pool,
        cache_storage=cache_storage,
        profiled_cache_bytes=profiled_cache_bytes,
        cache_fields_by_stage=cache_fields_by_stage,
        producer_fields_by_step=stage_schedules[server_args.mapping.pp_rank],
        logical_plan=logical_plan,
        ordinary_target_only=draft_model_config is None
        and type(recipe) is OrdinaryRecipe,
        peer_state_abi=(
            recipe.peer_state_abi if server_args.peer_prefix_port else None
        ),
    )
