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

"""Model configuration helpers and derived runtime metadata."""

from __future__ import annotations

import copy
import json
import math
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import yaml
from tokenspeed_kernel.platform import ArchVersion, current_platform

from tokenspeed.runtime.configs.attention import AttentionArch
from tokenspeed.runtime.configs.glm53_flash_config import Glm53FlashTextConfig
from tokenspeed.runtime.configs.inkling2 import Inkling2ModelConfig
from tokenspeed.runtime.configs.model_profile import ModelProfile
from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.configs.qwen4_exp_config import (
    QWEN4_ARCHITECTURES,
    QWEN4_MULTIMODAL_ARCHITECTURES,
)
from tokenspeed.runtime.layers.quantization import QUANTIZATION_METHODS
from tokenspeed.runtime.layers.quantization.inkling2 import is_inkling2_manifest_stub
from tokenspeed.runtime.layers.rotary_embedding import yarn_get_mscale
from tokenspeed.runtime.plugins import ensure_loaded
from tokenspeed.runtime.plugins.registry import resolve_model_profile
from tokenspeed.runtime.utils import get_colorful_logger
from tokenspeed.runtime.utils.env import envs
from tokenspeed.runtime.utils.hf_transformers_utils import (
    get_config,
    get_context_length,
    get_generation_config,
    model_loader_architectures,
    resolve_architecture,
)
from tokenspeed.runtime.utils.server_args import ServerArgs, kernel_override_env_key
from tokenspeed.runtime.utils.spec_block_geometry import (
    BLOCK_SPEC_ALGORITHMS,
    count_dspark_stages,
    read_checkpoint_block_size,
    resolve_block_sample_from_anchor,
    resolve_block_widths,
    validate_block_widths,
)

if TYPE_CHECKING:
    from tokenspeed.runtime.configs.protocols import ConfigLike as PretrainedConfig

logger = get_colorful_logger(__name__)

_MLA_ARCHITECTURES = frozenset(
    {
        "DeepseekV3ForCausalLM",
        "DeepseekV3ForCausalLMNextN",
        "Eagle3DeepseekV2ForCausalLM",
        "LongcatFlashForCausalLM",
        "KimiK25ForConditionalGeneration",
        "KimiK3ForConditionalGeneration",
        "KimiK3ForConditionalGenerationNextN",
        # The K3 DSpark draft is MLA-native (DeepSeek-V3 layout, RoPE + YaRN),
        # so it must resolve to the MLA family rather than defaulting to MHA.
        "K3DSparkModel",
        "HYV4FlashForCausalLMDFly",
    }
)
_DSA_ARCHITECTURES = frozenset(
    {
        "GlmLoopForConditionalGeneration",
        "GlmLoopForConditionalGenerationNextN",
        "GlmMoeDsaForCausalLM",
        "GlmMoeDsaForCausalLMNextN",
        "Glm53FlashForConditionalGeneration",
        "HYV4FlashForConditionalGeneration",
        "HYV4FlashForCausalLM",
        "Glm53FlashForConditionalGenerationNextN",
    }
)
# GLM-MoE-DSA (glm5.py): every DSA operation runs in GlmMoeDsaAttention's
# eager break, which narrows a padded prefill replay to its live rows
# (ModelConfig.dsa_padded_prefill_replay).
_GLM_DSA_TARGET_ARCHITECTURES = frozenset({"GlmMoeDsaForCausalLM"})
# Its MTP draft (glm_moe_dsa_nextn.py).
_GLM_DSA_DRAFT_ARCHITECTURES = frozenset({"GlmMoeDsaForCausalLMNextN"})
_MSA_ARCHITECTURES = frozenset(
    {
        "MiniMaxM3SparseForConditionalGeneration",
    }
)
_DOUBLE_ATTENTION_LAYER_ARCHITECTURES = frozenset(
    {
        "LongcatFlashForCausalLM",
    }
)
# Architectures whose attention caches follow the config's cache_layer_types
# rather than its decoder layers: configs that number only the cache-owning
# blocks as layers, and looped Inkling2, whose repeated layers own a cache
# per visit.
_CACHE_LAYER_VIEW_ARCHITECTURES = frozenset(
    {
        "GlmLoopForConditionalGeneration",
        "Inkling2ForConditionalGeneration",
        "Inkling2LoopForConditionalGeneration",
        "NemotronHForCausalLM",
    }
)


@dataclass(frozen=True)
class _AttentionFamilySpec:
    name: str
    architectures: frozenset[str]
    configure: Callable[[object, ServerArgs], None]
    # A name, or a function of the launch returning one (None: no default).
    default_backend: str | Callable[[ServerArgs], str | None] | None = None
    # ``configure`` reads ``--dsa-index-k-format``; other models refuse it.
    takes_index_k_format: bool = False


def override_model_config(model_config, ext_yaml):
    with open(ext_yaml, encoding="utf-8") as f:
        ext_config = yaml.safe_load(f)

    override_model_config: dict = ext_config.get("override_model_config", {})
    for k, v in override_model_config.items():
        if hasattr(model_config, k):
            old_v = model_config.__getattribute__(k)
            if isinstance(v, dict):
                new_v = copy.deepcopy(old_v)
                new_v.__dict__.update(v)
            else:
                new_v = v
            model_config.__setattr__(k, new_v)
            logger.info(f"Override model config: {k!s}={new_v!r}")


def decode_tokens_per_request(server_args: ServerArgs) -> int:
    """A decode step's token rows a request, as the executor runs them: a
    speculative verify's ``--speculative-num-draft-tokens``, else 1.
    ``ServerArgs`` keeps a draft-token count without speculation too, so the
    algorithm, not the count, says whether a step verifies."""
    if server_args.speculative_algorithm is None:
        return 1
    tokens = server_args.speculative_num_draft_tokens
    if tokens is None:
        raise ValueError("speculative decoding needs a resolved draft-token count")
    return tokens


def is_qwen4_exp(config: PretrainedConfig) -> bool:
    """Return whether the model uses the Qwen4-Exp hybrid runtime."""
    return (
        getattr(config, "model_type", None)
        in {"qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"}
        or resolve_architecture(config) in QWEN4_ARCHITECTURES
    )


def configure_deepseek_v41_attention(model_config, server_args: ServerArgs) -> None:
    """V4.1 latent dimensions; YaRN changes RoPE, not the attention scale."""
    del server_args  # the geometry follows the checkpoint alone
    hf = model_config.hf_text_config
    model_config.head_dim = hf.head_dim
    model_config.attention_arch = AttentionArch.MLA
    model_config.kv_lora_rank = hf.head_dim
    model_config.qk_rope_head_dim = hf.qk_rope_head_dim
    model_config.qk_nope_head_dim = hf.head_dim - hf.qk_rope_head_dim
    model_config.v_head_dim = hf.head_dim
    model_config.index_head_dim = hf.index_head_dim
    model_config.scaling = hf.head_dim**-0.5


def _validate_prefill_throwaway(
    config: PretrainedConfig, text: PretrainedConfig, args: ServerArgs
) -> None:
    from tokenspeed_kernel.ops.attention.dsa import supports_prefill_throwaway

    flag = "--enable-prefill-throwaway"
    if (
        resolve_architecture(config) != "KimiK31ForConditionalGeneration"
        or config.model_type != "kimi_k31"
        or (text.num_hidden_layers, text.hidden_size, text.num_attention_heads)
        != (93, 7168, 96)
        or not text.dsa_layer_ids
        or (text.index_n_heads, text.index_head_dim, text.index_topk) != (32, 128, 2048)
    ):
        raise ValueError(f"{flag} requires a Kimi-K3.1-Pro checkpoint")
    if not supports_prefill_throwaway(current_platform()):
        raise ValueError(f"{flag} requires NVIDIA SM100 or SM103")
    if args.disaggregation_mode == "decode":
        raise ValueError(f"{flag} cannot be set on a decode-only worker")
    if args.dsa_slot_order != "selection":
        raise ValueError(f"{flag} requires --dsa-slot-order selection")
    if args.numerics in BITWISE_ENVELOPES:
        raise ValueError(f"{flag} does not support bitwise numerics")
    if args.dsa_index_k_format not in (None, "fp8_scaled", "mxfp4"):
        raise ValueError(f"{flag} requires --dsa-index-k-format fp8_scaled or mxfp4")
    fmt = args.dsa_index_k_format or "fp8_scaled"
    logits = "bfloat16" if fmt == "mxfp4" else "float32"
    if args.indexer_logits_dtype != logits:
        raise ValueError(f"{flag} with {fmt} requires --indexer-logits-dtype {logits}")


def configure_kimi_k31_attention(model_config, server_args: ServerArgs) -> None:
    """Kimi-K3.1: DSA geometry with the indexer's keys stored as FP8 with scales.

    ``fp8_scaled`` keys take 132 bytes per token per layer against 256 for
    ``bf16``, so 8x MI350X at the default memory utilization fits 15 rather
    than 12 requests of 50K input tokens. AIME26 and OpenAI MRCR (2 needles,
    up to 45K tokens) score the same on both formats within run-to-run
    noise. The checkpoint's BF16 indexer weights (``KimiK3Config`` rejects
    ``indexer_use_fp8: true``) do not pin the serving format of the keys.
    ``--dsa-index-k-format mxfp4`` stores 68-byte rows instead, refused under
    bitwise numerics.
    """
    _configure_dsa_geometry(model_config)
    index_k_format = server_args.dsa_index_k_format or "fp8_scaled"
    if index_k_format == "mxfp4" and server_args.numerics in BITWISE_ENVELOPES:
        raise ValueError(
            "--dsa-index-k-format mxfp4 is not supported under --numerics "
            f"{server_args.numerics}"
        )
    model_config.index_k_format = index_k_format
    # K3.1 keeps all DSA ops in one eager break narrowing padded replays to live rows.
    model_config.dsa_padded_prefill_replay = True


def configure_dsa_attention(model_config, server_args: ServerArgs) -> None:
    """Derive MLA latent plus DSA indexer geometry (GLM-DSA).

    Every attention hook takes the resolved launch so a hook can key a choice
    on it (``ModelProfile.configure_attention``); the in-tree ones plan the
    same geometry under every launch.

    A GLM-MoE-DSA target declares the padded prefill replay contract:
    ``GlmMoeDsaAttention`` keeps every DSA operation in one eager break that
    narrows a padded replay to its live rows. Its MTP draft declares that the
    drafter runs its DSA layers eagerly in extend rounds when the checkpoint
    carries the draft's top-k across MTP steps
    (``index_share_for_mtp_iteration``), which keeps Eagle from recording
    them.
    """
    del server_args
    _configure_dsa_geometry(model_config)
    architecture = resolve_architecture(model_config.hf_config)
    if architecture in _GLM_DSA_TARGET_ARCHITECTURES:
        model_config.dsa_padded_prefill_replay = True
    elif architecture in _GLM_DSA_DRAFT_ARCHITECTURES:
        model_config.dsa_draft_extend_eager = bool(
            getattr(model_config.hf_text_config, "index_share_for_mtp_iteration", False)
        )


def _configure_dsa_geometry(model_config) -> None:
    """The MLA latent plus DSA indexer geometry, with ``fp8_scaled`` keys."""
    mla_config = (
        model_config.hf_text_config
        if hasattr(model_config.hf_text_config, "kv_lora_rank")
        else model_config.hf_config
    )
    required_fields = (
        "kv_lora_rank",
        "qk_nope_head_dim",
        "qk_rope_head_dim",
        "v_head_dim",
        "index_topk",
        "index_head_dim",
        "index_n_heads",
    )
    missing_fields = [
        field for field in required_fields if not hasattr(mla_config, field)
    ]
    if missing_fields:
        raise ValueError(
            "DSA attention config is missing required fields: "
            + ", ".join(missing_fields)
        )

    model_config.head_dim = getattr(mla_config, "qk_head_dim", None)
    if model_config.head_dim is None:
        model_config.head_dim = (
            mla_config.qk_nope_head_dim + mla_config.qk_rope_head_dim
        )
    model_config.attention_arch = AttentionArch.DSA
    model_config.kv_lora_rank = mla_config.kv_lora_rank
    model_config.qk_nope_head_dim = mla_config.qk_nope_head_dim
    model_config.qk_rope_head_dim = mla_config.qk_rope_head_dim
    model_config.v_head_dim = mla_config.v_head_dim
    model_config.index_topk = mla_config.index_topk
    model_config.index_head_dim = mla_config.index_head_dim
    model_config.index_n_heads = mla_config.index_n_heads
    model_config.index_kpool = getattr(mla_config, "index_kpool", None)
    model_config.index_topk_pattern = getattr(mla_config, "index_topk_pattern", None)
    # The indexer's key plane: the FP8-with-scale rows every in-tree scoring
    # leaf reads. A plugin hook that scores the checkpoint's bf16 keys sets
    # "bf16" after this (layers/attention/configs/dsa.py INDEX_K_FORMATS).
    model_config.index_k_format = "fp8_scaled"

    model_config.scaling = 1 / math.sqrt(
        model_config.qk_nope_head_dim + model_config.qk_rope_head_dim
    )
    rope_scaling = getattr(mla_config, "rope_scaling", None)
    if rope_scaling and "factor" in rope_scaling:
        mscale_all_dim = rope_scaling.get("mscale_all_dim", False)
        scaling_factor = rope_scaling["factor"]
        mscale = yarn_get_mscale(scaling_factor, float(mscale_all_dim))
        model_config.scaling = model_config.scaling * mscale * mscale


def configure_mla_attention(model_config, server_args: ServerArgs) -> None:
    del server_args  # the geometry follows the checkpoint alone
    mla_config = (
        model_config.hf_text_config
        if hasattr(model_config.hf_text_config, "kv_lora_rank")
        else model_config.hf_config
    )
    model_config.head_dim = 256
    model_config.attention_arch = AttentionArch.MLA
    model_config.kv_lora_rank = mla_config.kv_lora_rank
    model_config.qk_nope_head_dim = mla_config.qk_nope_head_dim
    model_config.qk_rope_head_dim = mla_config.qk_rope_head_dim
    model_config.v_head_dim = mla_config.v_head_dim

    model_config.scaling = 1 / math.sqrt(
        model_config.qk_nope_head_dim + model_config.qk_rope_head_dim
    )
    rope_scaling = getattr(mla_config, "rope_scaling", None)
    if rope_scaling and "factor" in rope_scaling:
        mscale_all_dim = rope_scaling.get("mscale_all_dim", False)
        scaling_factor = rope_scaling["factor"]
        mscale = yarn_get_mscale(scaling_factor, float(mscale_all_dim))
        model_config.scaling = model_config.scaling * mscale * mscale


def configure_minimax_m3_attention(model_config, server_args: ServerArgs) -> None:
    del server_args  # the geometry follows the checkpoint alone
    model_config.attention_arch = AttentionArch.MSA


def configure_mha_attention(model_config, server_args: ServerArgs) -> None:
    del server_args  # the geometry follows the checkpoint alone
    model_config.attention_arch = AttentionArch.MHA


def beam_default_platform() -> str:
    """Why Beam's defaults are off here; "" on NVIDIA SM100 to SM103.

    Blackwell (``is_blackwell``) up to the ``max_arch_version`` 10.3 of the
    FlashInfer TRT-LLM MoE kernels behind the MoE default, so a later 10.x is
    not admitted. FlashInfer's TRT-LLM-gen attention and MoE kernels cover SM100
    and SM103; the defaults were validated on SM100 (GB200) only.
    """
    platform = current_platform()
    if platform.is_blackwell and platform.arch_version <= ArchVersion(10, 3):
        return ""
    return (
        f"platform {platform.vendor} {platform.arch_version} is not NVIDIA "
        "SM100 to SM103"
    )


BEAM_DEFAULT_ATTENTION_BACKEND = "trtllm"


def beam_default_attention_backend(server_args: ServerArgs) -> str | None:
    """Beam's ``--attention-backend`` when the launch names none.

    The TRT-LLM-gen paged FMHA leaf (``trtllm``) where it was admitted: NVIDIA
    SM100 to SM103, a BF16 KV cache, ``--numerics auto`` (its decode picks the
    KV split count per batch bucket, which rl-bitwise excludes) and no
    ``attention.mha_*`` kernel override (the leaf calls FlashInfer directly, so
    such an override would be silently ignored). Otherwise None: the backend
    stays unset, i.e. today's ranked ``mha`` leaf. One INFO line says which, and
    why.
    """
    reason = beam_default_platform()
    if not reason and server_args.kv_cache_dtype not in ("auto", "bfloat16"):
        reason = f"--kv-cache-dtype {server_args.kv_cache_dtype} is not BF16"
    if (
        not reason
        and server_args.kv_cache_dtype == "auto"
        and server_args.dtype not in ("auto", "bfloat16")
    ):
        # An auto KV cache takes the model dtype (auto: the checkpoint's).
        reason = f"--kv-cache-dtype auto follows --dtype {server_args.dtype}, not BF16"
    if not reason and server_args.numerics != "auto":
        reason = (
            f"--numerics {server_args.numerics}: the TRT-LLM decode splits KV "
            "by batch bucket"
        )
    if not reason:
        # The override variables select_kernel reads.
        prefix = kernel_override_env_key("attention", "mha_")
        overrides = sorted(
            f"{key}={name}"
            for key, name in os.environ.items()
            if key.startswith(prefix) and name
        )
        if overrides:
            reason = f"MHA kernel override {', '.join(overrides)}"
    if reason:
        logger.info(
            f"Beam default attention_backend={BEAM_DEFAULT_ATTENTION_BACKEND} "
            f"not applied, left unset: {reason}",
        )
        return None
    logger.info(
        f"Beam default attention_backend={BEAM_DEFAULT_ATTENTION_BACKEND}; "
        "pass --attention-backend to choose another.",
    )
    return BEAM_DEFAULT_ATTENTION_BACKEND


BEAM_DEFAULT_MOE_BACKEND = "flashinfer_trtllm"


def beam_default_moe_backend(
    server_args: ServerArgs,
    hf_text_config: PretrainedConfig,
    dtype: torch.dtype,
    quantization: str | None,
    nvfp4_experts: bool = False,
    fp8_channel_experts: bool = False,
) -> str | None:
    """Beam's ``--moe-backend`` when the launch leaves it ``auto``.

    ``flashinfer_trtllm`` (Beam's vendor MoE policy, bf16_vendor_fp32_route:
    FlashInfer's TRT-LLM BF16 experts with the FP32 correction bias) where the
    policy starts: NVIDIA SM100 to SM103, a BF16 model whose checkpoint is
    unquantized or one Beam admits (the caller passes ``quantization`` None for
    it), no all-to-all backend, an expert-parallel size (MoE TP 1; ServerArgs
    refuses TP x EP) that divides the experts, and an intermediate size per MoE
    rank that is a multiple of the kernels' ``TRTLLM_UNQUANT_ISPP_ALIGNMENT`` (64
    where FlashInfer's launcher is relaxed, else 128). Otherwise None: ``auto``
    stays, i.e. the Triton ``bf16_route_accum_fp32`` MoE. One INFO line says
    which, and why. ``nvfp4_experts``: the TRT-LLM NVFP4 kernels' alignment
    (``TRTLLM_NVFP4_ISPP_ALIGNMENT``) applies instead. ``fp8_channel_experts``:
    none applies, the FP8 per-channel kernels' preprocessor pads any partition
    (Beam's 320 at TP8, 640 at TP4 and 2,560 under EP8 need no padding).
    """
    assert server_args.mapping is not None
    moe = server_args.mapping.moe
    reason = beam_default_platform()
    if not reason and dtype != torch.bfloat16:
        reason = f"model dtype {str(dtype).removeprefix('torch.')} is not BF16"
    if not reason and quantization is not None:
        reason = f"quantization {quantization} (the vendor MoE runs BF16 experts)"
    if not reason and server_args.all2all_backend != "none":
        reason = f"--all2all-backend {server_args.all2all_backend}"
    if not reason and moe.ep_size != 1:
        experts = getattr(hf_text_config, "num_experts", None)
        if experts is None or experts % moe.ep_size:
            reason = f"moe ep_size {moe.ep_size} does not divide num_experts {experts}"
    if not reason:
        from tokenspeed_kernel.ops.moe.flashinfer import (
            TRTLLM_NVFP4_ISPP_ALIGNMENT,
            TRTLLM_UNQUANT_ISPP_ALIGNMENT,
        )

        if fp8_channel_experts:
            alignment = 1
        elif nvfp4_experts:
            alignment = TRTLLM_NVFP4_ISPP_ALIGNMENT
        else:
            alignment = TRTLLM_UNQUANT_ISPP_ALIGNMENT
        intermediate = getattr(hf_text_config, "moe_intermediate_size", None)
        ispp = None if intermediate is None else intermediate // moe.tp_size
        if ispp is None or ispp % alignment:
            reason = (
                f"intermediate size per MoE rank {ispp} (moe_intermediate_size "
                f"{intermediate} / moe tp_size {moe.tp_size}) is not a multiple "
                f"of {alignment}"
            )
    if reason:
        logger.info(
            f"Beam default moe_backend={BEAM_DEFAULT_MOE_BACKEND} not applied, "
            f"left auto: {reason}",
        )
        return None
    logger.info(
        f"Beam default moe_backend={BEAM_DEFAULT_MOE_BACKEND}; "
        "pass --moe-backend to choose another.",
    )
    return BEAM_DEFAULT_MOE_BACKEND


def _apply_beam_moe_default(model_config, server_args: ServerArgs) -> None:
    """Apply Beam's performance default to eligible ``auto`` launches.

    Bitwise launches leave selection to the capability-constrained MoE planner.
    """
    architectures = _model_architectures(
        model_config.hf_config, model_config.hf_text_config
    )
    if (
        "BeamForCausalLM" not in architectures
        or server_args.moe_backend != "auto"
        or server_args.numerics in BITWISE_ENVELOPES
    ):
        return
    fmt = _beam_checkpoint_format(model_config)
    backend = beam_default_moe_backend(
        server_args,
        model_config.hf_text_config,
        model_config.dtype,
        None if fmt else model_config.quantization,
        nvfp4_experts=fmt == "nvfp4",
        fp8_channel_experts=fmt == "fp8_channel",
    )
    if backend is not None:
        server_args.moe_backend = backend


def _beam_checkpoint_format(model_config) -> str | None:
    """``"bf16"`` without quantization, else the format ``beam_quant_policy``
    admits; None for a checkpoint Beam refuses, which keeps the MoE default
    off (the model names why at startup)."""
    from tokenspeed.runtime.models.beam_quant import beam_quant_policy

    quantization = model_config.quantization
    if quantization is None:
        return "bf16"
    hf_quant_config = model_config._parse_quant_hf_config()
    if not hf_quant_config:  # online quantization Beam refuses
        return None
    try:
        config = QUANTIZATION_METHODS[quantization].from_config(hf_quant_config)
        return beam_quant_policy(config).fmt
    except ValueError:  # refused: the model names the reason at startup
        return None


_ATTENTION_FAMILY_SPECS = (
    _AttentionFamilySpec(
        name="DeepSeek V4.1",
        architectures=frozenset(
            {"DeepseekV41ForCausalLM", "DeepseekV41ForCausalLMDSpark"}
        ),
        configure=configure_deepseek_v41_attention,
        default_backend="deepseek_v41",
    ),
    _AttentionFamilySpec(
        name="GLM",
        architectures=_DSA_ARCHITECTURES,
        configure=configure_dsa_attention,
        default_backend="dsa",
    ),
    _AttentionFamilySpec(
        # K3's MLA plus a DSA indexer: the hybrid resolver picks the dsa leaf under KDA.
        name="Kimi-K3.1",
        architectures=frozenset({"KimiK31ForConditionalGeneration"}),
        configure=configure_kimi_k31_attention,
        takes_index_k_format=True,
    ),
    _AttentionFamilySpec(
        name="MLA",
        architectures=_MLA_ARCHITECTURES,
        configure=configure_mla_attention,
    ),
    _AttentionFamilySpec(
        name="MiniMax MSA",
        architectures=_MSA_ARCHITECTURES,
        configure=configure_minimax_m3_attention,
    ),
    _AttentionFamilySpec(
        name="Beam",
        architectures=frozenset({"BeamForCausalLM"}),
        configure=configure_mha_attention,
        default_backend=beam_default_attention_backend,
    ),
)


def _model_architectures(
    hf_config: PretrainedConfig,
    hf_text_config: PretrainedConfig,
) -> list[str]:
    return (
        [resolve_architecture(hf_config)]
        + list(getattr(hf_config, "architectures", None) or [])
        + list(getattr(hf_text_config, "architectures", []) or [])
    )


def _resolve_attention_family(
    hf_config: PretrainedConfig,
    hf_text_config: PretrainedConfig,
) -> _AttentionFamilySpec | None:
    architectures = _model_architectures(hf_config, hf_text_config)
    for spec in _ATTENTION_FAMILY_SPECS:
        if any(arch in spec.architectures for arch in architectures):
            return spec
    return None


def refuse_untaken_index_k_format(
    family: _AttentionFamilySpec | None, architecture: str, server_args: ServerArgs
) -> None:
    """Refuse ``--dsa-index-k-format`` for a target whose attention family
    does not read it, rather than serving the model's own format silently."""
    if server_args.dsa_index_k_format is None or (
        family is not None and family.takes_index_k_format
    ):
        return
    takers = ", ".join(
        s.name for s in _ATTENTION_FAMILY_SPECS if s.takes_index_k_format
    )
    raise ValueError(
        f"--dsa-index-k-format applies only to {takers}, not {architecture}"
    )


def _is_dflash2_mla(
    hf_config: PretrainedConfig,
    hf_text_config: PretrainedConfig,
) -> bool:
    architectures = _model_architectures(hf_config, hf_text_config)
    dflash_config = getattr(hf_text_config, "dflash_config", None) or getattr(
        hf_config, "dflash_config", None
    )
    return (
        bool({"DFlash2DraftModel", "DFlash2DominoDraftModel"} & set(architectures))
        and isinstance(dflash_config, dict)
        and dflash_config.get("attention_mode") == "mla"
    )


def _apply_block_spec_widths(
    server_args: ServerArgs,
    hf_config: PretrainedConfig,
    hf_text_config: PretrainedConfig,
) -> int | None:
    """Reconcile the block-drafter launch widths with the draft checkpoint.

    Args:
        server_args: Server args whose speculative widths are checked, or set
            when they were left at their defaults. Explicit widths may draft
            fewer tokens than the checkpoint's block. DFlash ones
            may also draft more.
        hf_config: The draft checkpoint's config.
        hf_text_config: Its text config, searched first.

    Returns:
        The checkpoint's block size, or None when it declares none.
    """
    algorithm = getattr(server_args, "speculative_algorithm", None)
    if algorithm not in BLOCK_SPEC_ALGORITHMS:
        return None
    block_size = read_checkpoint_block_size(hf_text_config, hf_config)
    if block_size is None:
        return None
    if getattr(server_args, "_speculative_widths_explicit", True):
        num_draft_tokens = server_args.speculative_num_draft_tokens
        if num_draft_tokens is None:
            raise ValueError(
                "speculative_num_draft_tokens is required for block speculation"
            )
        validate_block_widths(
            algorithm,
            block_size,
            server_args.speculative_num_steps,
            num_draft_tokens,
            allow_shorter=True,
        )
        num_steps = int(server_args.speculative_num_steps)
        trained_steps, _ = resolve_block_widths(algorithm, block_size)
        if num_steps > trained_steps:
            logger.warning(
                f"{algorithm} drafts {num_steps} tokens per block, past the "
                f"{trained_steps} its checkpoint was trained at; acceptance past "
                "the trained block depends on the draft."
            )
        return block_size
    num_steps, num_draft_tokens = resolve_block_widths(algorithm, block_size)
    server_args.speculative_num_steps = num_steps
    server_args.speculative_num_draft_tokens = num_draft_tokens
    return block_size


def _apply_attention_defaults(
    server_args: ServerArgs,
    *,
    name: str,
    default_backend: str | Callable[[ServerArgs], str | None] | None,
    is_draft_worker: bool,
) -> None:
    """Fill the attention backend the user left at its default.

    A callable ``default_backend`` is asked only when the backend field it
    would fill is unset, and may return None to leave it unset.
    """
    if callable(default_backend):
        unset = (
            server_args.drafter_attention_backend
            if is_draft_worker
            else server_args.attention_backend
        ) is None
        default_backend = default_backend(server_args) if unset else None
    if default_backend is None:
        return
    # A draft model's default belongs to the drafter's backend selection;
    # writing the target field would either be discarded (already set) or
    # hijack the target's own default.
    if is_draft_worker:
        if server_args.drafter_attention_backend is None:
            server_args.drafter_attention_backend = default_backend
        elif server_args.drafter_attention_backend != default_backend:
            # Server-args resolution mirrors --attention-backend into the
            # drafter before any model is known, so the two cannot be told
            # apart here; say which one won.
            logger.info(
                f"{name!s} draft default attention backend {default_backend!r} "
                f"is superseded by {server_args.drafter_attention_backend!r} "
                "(--drafter-attention-backend, or --attention-backend mirrored "
                "to the drafter); pass --drafter-attention-backend to choose."
            )
    elif server_args.attention_backend is None:
        server_args.attention_backend = default_backend


def _derive_num_attention_layers(
    hf_config: PretrainedConfig,
    num_hidden_layers: int,
    model_profile: ModelProfile | None = None,
) -> int:
    # A registered model declares its own attention-instance count; the
    # architecture-name tables below stay as the in-tree seed.
    if model_profile is not None:
        return num_hidden_layers * model_profile.attention_instances_per_layer
    architectures = getattr(hf_config, "architectures", None) or []
    num_attention_layers = num_hidden_layers
    if any(arch in _DOUBLE_ATTENTION_LAYER_ARCHITECTURES for arch in architectures):
        num_attention_layers = num_hidden_layers * 2
    if any(arch in _CACHE_LAYER_VIEW_ARCHITECTURES for arch in architectures):
        num_attention_layers = len(hf_config.cache_layer_types)
    return num_attention_layers


def _configure_inkling2_loop(
    server_args: ServerArgs | None, text_config: PretrainedConfig
) -> None:
    """Apply --inkling2-loop-num-passes and --inkling2-loop-share-cache to a
    serving target's text config."""
    if server_args is None:
        return
    num_passes = server_args.inkling2_loop_num_passes
    share_cache = server_args.inkling2_loop_share_cache
    if num_passes is None and not share_cache:
        return
    if not isinstance(text_config, Inkling2ModelConfig):
        raise ValueError(
            "--inkling2-loop-num-passes and --inkling2-loop-share-cache need an "
            "inkling2_loop checkpoint"
        )
    default = text_config.num_loop_passes
    # A model-free DUMMY draft reads no hidden states.
    if (
        server_args.speculative_algorithm not in (None, "DUMMY")
        and num_passes is not None
        and num_passes != default
    ):
        raise ValueError(
            "Inkling2 DSpark drafts read hidden states at fixed layer visits; "
            f"serve them at the checkpoint's {default} loop passes"
        )
    text_config.configure_loop(num_passes=num_passes, share_cache=share_cache)


def model_kv_producer_options(
    model_config: "ModelConfig", server_args: ServerArgs
) -> dict[str, int | str]:
    """Resolve model-specific numerical choices that affect cached KV.

    Read the policy from the config class so checkpoint fields cannot supply
    or shadow it. Models without a policy keep their existing cache identity.
    """
    config = model_config.hf_config
    policy = getattr(type(config), "kv_producer_options", None)
    if policy is None:
        return {}
    return policy(config, server_args, quantization=model_config.quantization)


def _apply_constrained_decoding_policy(
    hf_config: PretrainedConfig,
    server_args: ServerArgs | None,
    *,
    is_draft_worker: bool,
) -> None:
    """Copy a model config class's constrained decoding policy to the launch."""
    if server_args is None or is_draft_worker:
        return
    policy = getattr(type(hf_config), "constrained_decoding", None)
    if policy not in (None, "requested", "always"):
        raise ValueError(
            f"{type(hf_config).__name__}.constrained_decoding must be None, "
            f"'requested', or 'always', got {policy!r}"
        )
    server_args.constrained_decoding = policy


class ModelConfig:
    download_dir: str | None

    def __init__(
        self,
        model_path: str,
        trust_remote_code: bool = False,
        revision: str | None = None,
        context_length: int | None = None,
        model_override_args: str | None = None,
        dtype: str = "auto",
        quantization: str | None = None,
        override_config_file: str | None = None,
        is_draft_worker: bool | None = False,
        server_args: ServerArgs | None = None,
    ) -> None:
        if server_args is None:
            raise ValueError("server_args is required")
        # Plugins may register the architecture, its config class and its
        # profile; every resolution below must see them.
        ensure_loaded()
        if server_args.speculative_algorithm is not None:
            # Post-discovery replacement for the CLI choices= this flag no
            # longer carries: plugins may have added algorithms.
            from tokenspeed.runtime.execution.drafter import (
                require_plugin_draft_checkpoint,
                validate_drafter_algorithm,
            )

            validate_drafter_algorithm(server_args.speculative_algorithm)
            require_plugin_draft_checkpoint(server_args)
        self.model_path = model_path
        self.is_draft_worker = bool(is_draft_worker)
        self.revision = revision
        self.quantization = quantization
        self.mapping = server_args.mapping

        # Parse args
        self.model_override_args: dict[str, Any] = (
            json.loads(model_override_args) if model_override_args is not None else {}
        )
        kwargs = {}
        if override_config_file and override_config_file.strip():
            kwargs["_configuration_file"] = override_config_file.strip()

        download_dir = server_args.download_dir
        self.download_dir = download_dir
        self.hf_config = get_config(
            model_path,
            trust_remote_code=trust_remote_code,
            revision=revision,
            model_override_args=self.model_override_args,
            is_draft_worker=is_draft_worker,
            speculative_algorithm=(
                getattr(server_args, "speculative_algorithm", None)
                if is_draft_worker
                else None
            ),
            download_dir=download_dir,
            **kwargs,
        )
        _apply_constrained_decoding_policy(
            self.hf_config,
            server_args,
            is_draft_worker=bool(is_draft_worker),
        )
        self.hf_generation_config = get_generation_config(
            self.model_path,
            trust_remote_code=trust_remote_code,
            revision=revision,
            download_dir=download_dir,
            **kwargs,
        )

        self.hf_text_config = get_hf_text_config(self.hf_config)
        if not is_draft_worker:
            _configure_inkling2_loop(server_args, self.hf_text_config)
        # A registered model states its own family facts; in-tree models
        # without a profile still resolve through the architecture tables.
        # Candidates are exactly the list the model loader walks, so the
        # profile cannot come from a different architecture than the class
        # that is built (the loader checks the pairing).
        resolved_profile = resolve_model_profile(
            model_loader_architectures(self.hf_config), self.hf_config
        )
        self.model_profile_architecture: str | None = (
            resolved_profile[0] if resolved_profile is not None else None
        )
        self.model_profile: ModelProfile | None = (
            resolved_profile[1] if resolved_profile is not None else None
        )
        self.runtime_config: object | None = None
        self.spec_block_size: int | None = None
        self.draft_sample_from_anchor: bool = False
        if is_draft_worker:
            self.spec_block_size = _apply_block_spec_widths(
                server_args, self.hf_config, self.hf_text_config
            )
            algorithm = server_args.speculative_algorithm
            if algorithm in BLOCK_SPEC_ALGORITHMS:
                self.draft_sample_from_anchor = resolve_block_sample_from_anchor(
                    algorithm, self.hf_text_config, self.hf_config
                )
        self.dspark_prefix_replay_tokens: int | None = None
        if (
            is_draft_worker
            and getattr(server_args, "speculative_algorithm", None) == "DSPARK"
            and resolve_architecture(self.hf_config) == "DeepseekV41ForCausalLMDSpark"
        ):
            if self.spec_block_size is None:
                raise ValueError(
                    "DSPARK same-checkpoint decoding requires the checkpoint to "
                    "declare dspark_block_size."
                )
            # V4.1 keeps its windows in the SWA cache group, so a prefix hit
            # already carries them and nothing needs replaying.
            self.dspark_prefix_replay_tokens = 0
            dspark_num_stages = count_dspark_stages(
                model_path,
                revision=revision,
                download_dir=download_dir,
            )
            if dspark_num_stages is None:
                raise ValueError(
                    "DSPARK requires a safetensors index with mtp.<stage> weights."
                )
            self.hf_text_config.dspark_num_stages = dspark_num_stages
            if self.hf_config is not self.hf_text_config:
                self.hf_config.dspark_num_stages = dspark_num_stages
        elif (
            is_draft_worker
            and resolve_architecture(self.hf_config)
            == "Inkling2ForConditionalGenerationMTP"
        ):
            # Context K/V lives in the shared full-history group; nothing to replay.
            self.dspark_prefix_replay_tokens = 0
        if (
            is_draft_worker
            and resolve_architecture(self.hf_config)
            == "InklingForConditionalGenerationNextN"
        ):
            # The MTP head's depth blocks have their own local/full attention
            # pattern (mtp_config.local_layer_ids) and only depths
            # 0..steps-1 ever run; swap in the depth-specialized (and
            # steps-pruned) text config so layer construction, attention
            # metadata, and cache-group layout all derive from it.
            from tokenspeed.runtime.configs.inkling_config import (
                inkling_mtp_text_config,
            )

            self.hf_text_config = inkling_mtp_text_config(
                self.hf_text_config,
                num_steps=getattr(server_args, "speculative_num_steps", None),
            )
            if hasattr(self.hf_config, "text_config"):
                self.hf_config.text_config = self.hf_text_config

        # Check model type
        self.is_generation = is_generation_model(self.hf_config.architectures)
        self.is_multimodal = (
            self.model_profile.is_multimodal
            if self.model_profile is not None
            else is_multimodal_model(self.hf_config.architectures)
        )
        self.is_multimodal_gen = is_multimodal_gen_model(self.hf_config.architectures)
        self.is_image_gen = is_image_gen_model(self.hf_config.architectures)
        self.is_audio_model = is_audio_model(self.hf_config.architectures)

        language_model_only = bool(getattr(server_args, "language_model_only", False))
        # Target-only flag; never apply to draft / auxiliary checkpoints.
        apply_language_model_only = language_model_only and not is_draft_worker
        if apply_language_model_only:
            if not self.is_multimodal:
                raise ValueError(
                    "--language-model-only requires a multimodal model checkpoint."
                )
            logger.info(
                "Running in language-model-only mode: vision/audio encoders will "
                "be skipped; requests with multimodal inputs will be rejected."
            )
        # ``is_multimodal`` is the architectural fact; this is the runtime gate.
        self.is_multimodal_active = self.is_multimodal and not apply_language_model_only
        if (
            not is_draft_worker
            and getattr(server_args, "mm_encoder_tp_mode", "weights") == "data"
        ):
            if not self.is_multimodal_active:
                raise ValueError("item-DP requires an active multimodal encoder")
        # Vision-only role (EPD encode): the inverse axis of language_model_only.
        # Build the vision tower (is_multimodal_active stays True) but SKIP LM
        # construction + LM weight load so a full ViT fits at encode TP=1.
        encoder_only = (
            getattr(server_args, "disaggregation_mode", None) == "encode"
            and not is_draft_worker
        )
        if encoder_only and not self.is_multimodal:
            raise ValueError(
                "disaggregation_mode=encode requires a multimodal checkpoint."
            )
        if encoder_only and apply_language_model_only:
            raise ValueError(
                "disaggregation_mode=encode (encoder-only) and language_model_only "
                "are mutually exclusive."
            )
        if encoder_only and self.is_audio_model:
            raise ValueError(
                "disaggregation_mode=encode does not support audio models; "
                "only image/video encoders are currently supported."
            )
        if encoder_only:
            # Single model-facing gate: Kimi reads hf_config.encoder_only directly;
            # Qwen3_5ForConditionalGeneration reads it to skip LM construction.
            self.hf_config.encoder_only = True
            logger.info(
                "Running in encoder-only mode: the language model will not "
                "be constructed or loaded (encode role)."
            )
        if not is_draft_worker and server_args.ple_table_layout != "global_sharded":
            if (
                not is_qwen4_exp(self.hf_config)
                or not self.hf_text_config.ple_layer_ids
            ):
                raise ValueError(
                    "--ple-table-layout requires a Qwen4-Exp target with PLE layers"
                )
            self.hf_text_config.ple_table_layout = server_args.ple_table_layout
        if server_args.decode_monokernel and not is_draft_worker:
            # The model reads the switch from its text config. ServerArgs
            # accepts it only for DECODE_MONOKERNEL_ARCHITECTURES, whose
            # text config classes declare the field (default False). A
            # draft's config has no such class: load_model_config declares
            # the field on it from its target.
            self.hf_text_config.decode_monokernel = True
            if isinstance(self.hf_text_config, Glm53FlashTextConfig) or (
                resolve_architecture(self.hf_config) in _GLM_DSA_TARGET_ARCHITECTURES
            ):
                # Its launches serve decode steps of whole requests.
                self.hf_text_config.decode_tokens_per_request = (
                    decode_tokens_per_request(server_args)
                )
        is_qwen4_exp_model = is_qwen4_exp(self.hf_config)
        enable_ple_hot_cache = server_args.enable_ple_hot_cache and not is_draft_worker
        if enable_ple_hot_cache and (
            not is_qwen4_exp_model or not self.hf_text_config.ple_layer_ids
        ):
            raise ValueError(
                "--enable-ple-hot-cache requires a Qwen4 target model with PLE layers"
            )
        if is_qwen4_exp_model:
            self.hf_text_config.enable_ple_hot_cache = enable_ple_hot_cache
            # The target and its shared cache must use the same startup setting.
            self.hf_text_config.enable_fp8_prefill = (
                not is_draft_worker and envs.TOKENSPEED_QWEN4_EXP_FP8_PREFILL.get()
            )
        self.mm_attention_backend = getattr(server_args, "mm_attention_backend", None)
        self.dtype = _get_and_verify_dtype(self.hf_text_config, dtype)

        # Derive context length
        derived_context_len = get_context_length(self.hf_text_config)
        if context_length is not None:
            if context_length > derived_context_len:
                if envs.TOKENSPEED_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN.get():
                    logger.warning(
                        f"User-specified context_length ({context_length!s}) is greater"
                        " than the derived "
                        f"context_length ({derived_context_len!s}). This may lead to "
                        "incorrect model outputs or "
                        "CUDA errors.",
                    )
                    self.context_len = context_length
                else:
                    raise ValueError(
                        f"User-specified context_length ({context_length}) is greater than the derived context_length ({derived_context_len}). "
                        f"This may lead to incorrect model outputs or CUDA errors. Note that the derived context_length may differ from max_position_embeddings in the model's config. "
                        f"To allow overriding this maximum, set the env var TOKENSPEED_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1"
                    )
            else:
                self.context_len = context_length
        else:
            self.context_len = derived_context_len

        # Unify the config keys for hf_text_config
        self.head_dim = getattr(
            self.hf_text_config,
            "head_dim",
            self.hf_text_config.hidden_size // self.hf_text_config.num_attention_heads,
        )

        # Storage of the DSA index-key plane, one of INDEX_K_FORMATS
        # (layers/attention/configs/dsa.py). A DSA model's configure-attention
        # hook names it (configure_dsa_attention: "fp8_scaled"); None for a
        # model without an indexer, and DSAConfig refuses None.
        self.index_k_format: str | None = None
        # Rank-uniform: all DSA ops run in one eager break that narrows padded replays.
        self.dsa_padded_prefill_replay: bool = False
        # A DSA draft whose layers the drafter runs only eagerly in extend
        # rounds (no extend-round graph records them), so its leaf need not
        # veto the target's prefill graphs.
        self.dsa_draft_extend_eager: bool = False

        # MLA/DSA families carry per-head dimension metadata that does not
        # follow the standard hidden_size / num_attention_heads derivation above.
        attention_family = _resolve_attention_family(
            self.hf_config,
            self.hf_text_config,
        )
        if (
            not is_draft_worker
            and server_args is not None
            and server_args.enable_prefill_throwaway
        ):
            _validate_prefill_throwaway(
                self.hf_config, self.hf_text_config, server_args
            )
        # A profile's own hook answers for the flags it reads, and the target
        # answers for the launch its drafts share.
        if (
            server_args is not None
            and self.model_profile is None
            and not is_draft_worker
        ):
            refuse_untaken_index_k_format(
                attention_family, resolve_architecture(self.hf_config), server_args
            )
        if self.model_profile is not None:
            if self.model_profile.create_runtime_config is not None:
                self.runtime_config = self.model_profile.create_runtime_config(
                    self, server_args
                )
            _apply_attention_defaults(
                server_args,
                name=resolve_architecture(self.hf_config),
                default_backend=self.model_profile.default_attention_backend,
                is_draft_worker=bool(is_draft_worker),
            )
            self.model_profile.configure_attention(self, server_args)
        elif attention_family is not None:
            _apply_attention_defaults(
                server_args,
                name=attention_family.name,
                default_backend=attention_family.default_backend,
                is_draft_worker=bool(is_draft_worker),
            )
            attention_family.configure(self, server_args)
        elif _is_dflash2_mla(self.hf_config, self.hf_text_config):
            configure_mla_attention(self, server_args)
        elif "MiniCPM3ForCausalLM" in self.hf_config.architectures:
            self.head_dim = 128
            self.attention_arch = AttentionArch.MLA
            self.kv_lora_rank = self.hf_config.kv_lora_rank
            self.qk_rope_head_dim = self.hf_config.qk_rope_head_dim
        else:
            self.attention_arch = AttentionArch.MHA

        self.num_attention_heads = self.hf_text_config.num_attention_heads
        self.num_key_value_heads = getattr(
            self.hf_text_config, "num_key_value_heads", None
        )

        # for Dbrx and MPT models
        if self.hf_config.model_type in {"dbrx", "mpt"}:
            self.num_key_value_heads = getattr(
                self.hf_config.attn_config, "kv_n_heads", None
            )

        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        self.hidden_size = self.hf_text_config.hidden_size
        self.num_hidden_layers = getattr(self.hf_text_config, "num_hidden_layers", None)
        if self.num_hidden_layers is None:
            self.num_hidden_layers = self.hf_text_config.num_layers
        self.num_attention_layers = _derive_num_attention_layers(
            self.hf_config,
            self.num_hidden_layers,
            self.model_profile,
        )
        if is_draft_worker:
            dspark_layers = getattr(self.hf_text_config, "dspark_num_stages", None)
            mtp_layers = getattr(self.hf_text_config, "mtp_num_hidden_layers", None)
            if dspark_layers is not None:
                self.num_attention_layers = int(dspark_layers)
            elif mtp_layers is not None:
                self.num_attention_layers = mtp_layers
            else:
                nextn_layers = getattr(
                    self.hf_text_config, "num_nextn_predict_layers", None
                )
                if nextn_layers is not None and nextn_layers > 0:
                    self.num_attention_layers = nextn_layers
        self.input_vocab_size = self.hf_text_config.vocab_size
        self.vocab_size = getattr(self.hf_text_config, "output_vocab_size", None)
        if self.vocab_size is None:
            self.vocab_size = self.input_vocab_size

        if not (
            type(self.input_vocab_size) is int
            and type(self.vocab_size) is int
            and 0 < self.vocab_size <= self.input_vocab_size
        ):
            raise ValueError(
                "Vocabulary sizes must be integers satisfying 0 < output <= input; "
                f"got input_vocab_size={self.input_vocab_size!r}, vocab_size={self.vocab_size!r}"
            )

        # Verify quantization
        self._verify_quantization()
        if server_args is not None and not is_draft_worker:
            # The decode TP layouts need unquantized o_proj / down_proj; judge
            # the checkpoint's resolved method, not only --quantization.
            server_args.validate_tp_batch_invariant_weights(
                self.quantization,
                getattr(self.hf_text_config, "disable_quant_module", None) or (),
            )
        if server_args is not None:
            # After the checkpoint's quantization is known. A draft of Beam
            # resolves to BeamForCausalLMNextN and is not asked.
            _apply_beam_moe_default(self, server_args)

        # Cache attributes
        self.hf_eos_token_id = self.get_hf_eos_token_id()
        self.image_token_id = getattr(self.hf_config, "image_token_id", None)

        if server_args is not None and server_args.load_format == "extensible":
            override_model_config(self, server_args.ext_yaml)

    @property
    def tokenizer_kwargs(self) -> Mapping[str, object]:
        """Extra tokenizer keyword arguments the model's profile declares."""
        if self.model_profile is None:
            return {}
        return self.model_profile.tokenizer_kwargs

    @property
    def requires_request_token_history(self) -> bool:
        """Whether the model reads each request's committed token history."""
        if self.model_profile is not None and self.model_profile.request_token_history:
            return True
        if resolve_architecture(self.hf_config) in (
            "HYV4FlashForConditionalGeneration",
            "HYV4FlashForCausalLM",
        ):
            return bool(getattr(self.hf_text_config, "engram_layer_ids", None))
        return False

    @property
    def request_token_history_lookback(self) -> int | None:
        """Bound committed-token history seeds behind the write frontier, if known."""
        if self.model_profile is not None and self.model_profile.request_token_history:
            return self.model_profile.request_token_history_lookback
        if self.requires_request_token_history and resolve_architecture(
            self.hf_config
        ) in (
            "HYV4FlashForConditionalGeneration",
            "HYV4FlashForCausalLM",
        ):
            max_ngram = int(getattr(self.hf_text_config, "engram_max_ngram_size", 3))
            return max(0, max_ngram - 1)
        return None

    def _parse_quant_hf_config(self):
        quant_cfg = getattr(self.hf_config, "quantization_config", None)
        if quant_cfg is None and self.hf_text_config is not None:
            quant_cfg = getattr(self.hf_text_config, "quantization_config", None)
        if (
            quant_cfg == {}
            and resolve_architecture(self.hf_config)
            == "Inkling2ForConditionalGenerationMTP"
        ):
            # The BF16 draft is explicitly unquantized; never read the target's manifest.
            return None
        if quant_cfg is None:
            # compressed-tensors uses a "compression_config" key
            quant_cfg = getattr(self.hf_config, "compression_config", None)
        # A released Inkling2 config.json also carries a generic modelopt
        # summary; the checkpoint's Inkling2 manifest still governs.
        inkling2_summary = (
            isinstance(quant_cfg, dict)
            and quant_cfg.get("quant_method") == "modelopt"
            and resolve_architecture(self.hf_config)
            in (
                "Inkling2ForConditionalGeneration",
                "Inkling2LoopForConditionalGeneration",
            )
        )
        fallback = quant_cfg is None or is_inkling2_manifest_stub(quant_cfg)
        if fallback or inkling2_summary:
            # modelopt NVFP4 checkpoints store quant config in hf_quant_config.json
            # Resolve the local snapshot directory (model_path may be a local dir,
            # object-store URI, or HF hub ID)
            from tokenspeed.runtime.model_loader.object_store import (
                resolve_checkpoint_metadata_dir,
            )

            model_dir = resolve_checkpoint_metadata_dir(
                self.model_path,
                download_dir=self.download_dir,
                sync=True,
            )
            if model_dir is None:
                try:
                    from tokenspeed.runtime.model_hub import snapshot_download

                    model_dir = snapshot_download(
                        self.model_path,
                        revision=self.revision,
                        allow_patterns=["*.json"],
                        # Only the manifest overrides the summary; a cold
                        # cache holds just config.json.
                        local_files_only=not inkling2_summary,
                    )
                except Exception as exc:
                    logger.debug(
                        "Unable to resolve local quantization config for "
                        f"{self.model_path!s}: {exc!s}",
                    )
                    model_dir = None
            if model_dir is not None:
                hf_quant_path = os.path.join(model_dir, "hf_quant_config.json")
                if os.path.isfile(hf_quant_path):
                    with open(hf_quant_path, encoding="utf-8") as f:
                        hf_quant = json.load(f)
                    if hf_quant.get("quant_method") == "inkling2":
                        return hf_quant
                    quant_algo = hf_quant.get("quantization", {}).get("quant_algo", "")
                    if quant_algo and fallback:
                        quant_cfg = {
                            "quant_method": "modelopt",
                            "quant_algo": quant_algo,
                        }
                        quant_cfg.update(hf_quant.get("quantization", {}))
        return quant_cfg

    def _verify_quantization(self) -> None:
        supported_quantization = [*QUANTIZATION_METHODS]

        optimized_quantization_methods = [
            "fp8",
            "nvfp4",
            "mxfp4",
            "modelopt_mixed",
            "compressed_tensors",
            "compressed-tensors",
            "w8a8_fp8",
        ]
        compatible_quantization_methods = {
            "w8a8_fp8": ["compressed-tensors", "compressed_tensors"],
        }
        if self.quantization is not None:
            self.quantization = self.quantization.lower()

        # Parse quantization method from the HF model config, if available.
        quant_cfg = self._parse_quant_hf_config()

        if quant_cfg is not None:
            quant_method = quant_cfg.get("quant_method", "").lower()
            # Detect which checkpoint is it
            for _, method in QUANTIZATION_METHODS.items():
                quantization_override = method.override_quantization_method(
                    quant_cfg, self.quantization
                )
                if quantization_override:
                    quant_method = quantization_override
                    self.quantization = quantization_override
                    break

            # Verify quantization configurations.
            if self.quantization is None:
                self.quantization = quant_method
            elif self.quantization != quant_method:
                if (
                    self.quantization not in compatible_quantization_methods
                    or quant_method
                    not in compatible_quantization_methods[self.quantization]
                ):
                    raise ValueError(
                        "Quantization method specified in the model config "
                        f"({quant_method}) does not match the quantization "
                        f"method specified in the `quantization` argument "
                        f"({self.quantization})."
                    )

        if self.quantization is not None:
            if self.quantization not in supported_quantization:
                raise ValueError(
                    f"Unknown quantization method: {self.quantization}. Must "
                    f"be one of {supported_quantization}."
                )

            if self.quantization not in optimized_quantization_methods:
                logger.warning(
                    f"{self.quantization!s} quantization is not fully "
                    "optimized yet. The speed can be slower than "
                    "non-quantized models.",
                )

    def get_hf_eos_token_id(self) -> set[int] | None:
        # An EOS id may be 0, so test for presence rather than truthiness.
        eos_ids = getattr(self.hf_config, "eos_token_id", None)
        if eos_ids is not None:
            # it can be either int or list of int
            eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids)
        else:
            eos_ids = set()
        if self.hf_generation_config:
            generation_eos_ids = getattr(
                self.hf_generation_config, "eos_token_id", None
            )
            if generation_eos_ids is not None:
                generation_eos_ids = (
                    {generation_eos_ids}
                    if isinstance(generation_eos_ids, int)
                    else set(generation_eos_ids)
                )
                eos_ids = eos_ids | generation_eos_ids
        return eos_ids


def get_hf_text_config(config: PretrainedConfig):
    """Get the "sub" config relevant to llm for multi modal models.
    No op for pure text models.
    """
    class_name = resolve_architecture(config)
    if class_name.startswith("Llava") and class_name.endswith("ForCausalLM"):
        # We support non-hf version of llava models, so we do not want to
        # read the wrong values from the unused default text_config.
        # We set `dtype` of config to `torch.float16` for the weights, as
        # `torch.float16` is default used for image features in
        # `python/tokenspeed/runtime/models/llava.py`.
        config.dtype = torch.float16
        return config

    if hasattr(config, "text_config"):
        if not hasattr(config.text_config, "num_attention_heads"):
            raise ValueError("text_config must define num_attention_heads")
        return config.text_config
    return config


_STR_DTYPE_TO_TORCH_DTYPE = {
    "half": torch.float16,
    "float16": torch.float16,
    "float": torch.float32,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def _get_and_verify_dtype(
    config: PretrainedConfig,
    dtype: str | torch.dtype,
) -> torch.dtype:
    # config.dtype can be missing or None.
    config_dtype = getattr(config, "dtype", None)
    if config_dtype is None:
        config_dtype = torch.bfloat16

    if isinstance(dtype, str):
        dtype = dtype.lower()
        if dtype == "auto":
            if config_dtype == torch.float32:
                if config.model_type == "gemma2":
                    logger.info(
                        "For Gemma 2, we downcast float32 to bfloat16 instead "
                        "of float16 by default. Please specify `dtype` if you "
                        "want to use float16."
                    )
                    torch_dtype = torch.bfloat16
                else:
                    # Following the common practice, we use float16 for float32
                    # models.
                    torch_dtype = torch.float16
            else:
                torch_dtype = config_dtype
        else:
            if dtype not in _STR_DTYPE_TO_TORCH_DTYPE:
                raise ValueError(f"Unknown dtype: {dtype}")
            torch_dtype = _STR_DTYPE_TO_TORCH_DTYPE[dtype]
    elif isinstance(dtype, torch.dtype):
        torch_dtype = dtype
    else:
        raise ValueError(f"Unknown dtype: {dtype}")

    # Verify the dtype.
    if torch_dtype != config_dtype:
        if torch_dtype == torch.float32:
            # Upcasting to float32 is allowed.
            logger.info(f"Upcasting {config_dtype!s} to {torch_dtype!s}.")
        elif config_dtype == torch.float32:
            # Downcasting from float32 to float16 or bfloat16 is allowed.
            logger.info(f"Downcasting {config_dtype!s} to {torch_dtype!s}.")
        else:
            # Casting between float16 and bfloat16 is allowed with a warning.
            logger.warning(f"Casting {config_dtype!s} to {torch_dtype!s}.")

    return torch_dtype


def is_generation_model(model_architectures: list[str]):
    return True


def is_multimodal_model(model_architectures: list[str] | None):
    multimodal_architectures = {
        "DeepseekV41ForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        *QWEN4_MULTIMODAL_ARCHITECTURES,
        "KimiK25ForConditionalGeneration",
        "KimiK3ForConditionalGeneration",
        "KimiK31ForConditionalGeneration",
        "GlmLoopForConditionalGeneration",
        "Glm53FlashForConditionalGeneration",
        "HYV4FlashForConditionalGeneration",
        "InklingForConditionalGeneration",
        "Inkling2ForConditionalGeneration",
        "Inkling2LoopForConditionalGeneration",
        "MiniMaxM3SparseForConditionalGeneration",
        "MuseSparkForConditionalGeneration",
    }
    return any(arch in multimodal_architectures for arch in model_architectures or [])


def is_multimodal_gen_model(model_architectures: list[str]):
    return False


def is_image_gen_model(model_architectures: list[str]):
    return False


def is_audio_model(model_architectures: list[str] | None):
    audio_architectures = {
        "InklingForConditionalGeneration",
        "MuseSparkForConditionalGeneration",
    }
    return any(arch in audio_architectures for arch in model_architectures or [])
