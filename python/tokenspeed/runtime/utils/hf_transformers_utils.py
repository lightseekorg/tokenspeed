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

"""Utilities for Huggingface Transformers."""

import contextlib
import copy
import importlib.util
import json
import logging
import os
import re
import warnings
from collections.abc import Callable
from typing import Any

import torch
from transformers import (
    AutoConfig,
    AutoTokenizer,
    GenerationConfig,
    PretrainedConfig,
    PreTrainedTokenizer,
    PreTrainedTokenizerFast,
)
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from tokenspeed.runtime import model_hub
from tokenspeed.runtime.configs import (
    DeepseekV41Config,
    DeepseekV41TextConfig,
    HYV4FlashConfig,
    HYV4FlashDFlyConfig,
    HYV4FlashTextConfig,
    HYV4FlashVisionConfig,
    Inkling2LoopMMConfig,
    Inkling2MMConfig,
    Inkling2ModelConfig,
    Inkling2MTPConfig,
    Inkling2VisionConfig,
    InklingMMConfig,
    InklingModelConfig,
    KimiK2Config,
    KimiK3Config,
    KimiK3DSparkConfig,
    KimiK25Config,
    KimiK31Config,
    MiniMaxM3Config,
    MuseSparkConfig,
    Qwen3_5Config,
    Qwen3_5MoeConfig,
    Qwen3_5MoeTextConfig,
    Qwen3Config,
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
)
from tokenspeed.runtime.configs.beam_config import BeamConfig
from tokenspeed.runtime.configs.ergo_config import ErgoConfig
from tokenspeed.runtime.configs.glm53_flash_config import Glm53FlashConfig
from tokenspeed.runtime.configs.glm_loop_config import GlmLoopConfig
from tokenspeed.runtime.configs.nemotron_h_config import NemotronHConfig
from tokenspeed.runtime.configs.qwen4_exp_config import (
    QWEN4_ARCHITECTURES,
    QWEN4_MOE_ARCHITECTURE_CONFIGS,
    QWEN4_MOE_CONFIGS,
    qwen4_moe_runtime_config,
)
from tokenspeed.runtime.hf_hub_retry import call_with_hf_rate_limit_retry
from tokenspeed.runtime.model_hub import snapshot_download
from tokenspeed.runtime.utils import lru_cache_frozenset
from tokenspeed.runtime.utils.smg_tokenizer import _TURN_FINAL_STOP_TOKEN_TEXTS

_HF_COMMIT_HASH_RE = re.compile(r"[0-9a-f]{40}")
logger = logging.getLogger(__name__)

_CONFIG_REGISTRY: dict[str, type[PretrainedConfig]] = {
    BeamConfig.model_type: BeamConfig,
    ErgoConfig.model_type: ErgoConfig,
    Qwen3Config.model_type: Qwen3Config,
    DeepseekV41Config.model_type: DeepseekV41Config,
    DeepseekV41TextConfig.model_type: DeepseekV41TextConfig,
    HYV4FlashConfig.model_type: HYV4FlashConfig,
    HYV4FlashTextConfig.model_type: HYV4FlashTextConfig,
    HYV4FlashVisionConfig.model_type: HYV4FlashVisionConfig,
    HYV4FlashDFlyConfig.model_type: HYV4FlashDFlyConfig,
    Qwen3_5Config.model_type: Qwen3_5Config,
    Qwen3_5MoeConfig.model_type: Qwen3_5MoeConfig,
    Qwen3_5MoeTextConfig.model_type: Qwen3_5MoeTextConfig,
    Qwen4ExpConfig.model_type: Qwen4ExpConfig,
    Qwen4ExpTextConfig.model_type: Qwen4ExpTextConfig,
    MiniMaxM3Config.model_type: MiniMaxM3Config,
    KimiK2Config.model_type: KimiK2Config,
    KimiK25Config.model_type: KimiK25Config,
    KimiK3Config.model_type: KimiK3Config,
    KimiK31Config.model_type: KimiK31Config,
    KimiK3DSparkConfig.model_type: KimiK3DSparkConfig,
    InklingModelConfig.model_type: InklingModelConfig,
    InklingMMConfig.model_type: InklingMMConfig,
    Inkling2ModelConfig.model_type: Inkling2ModelConfig,
    Inkling2MMConfig.model_type: Inkling2MMConfig,
    Inkling2LoopMMConfig.model_type: Inkling2LoopMMConfig,
    Inkling2MTPConfig.model_type: Inkling2MTPConfig,
    Inkling2VisionConfig.model_type: Inkling2VisionConfig,
    Glm53FlashConfig.model_type: Glm53FlashConfig,
    GlmLoopConfig.model_type: GlmLoopConfig,
    NemotronHConfig.model_type: NemotronHConfig,
    MuseSparkConfig.model_type: MuseSparkConfig,
    "glm5_next": Glm53FlashConfig,
}

# Config classes for checkpoints identified by architecture rather than
# ``model_type`` (a plugin checkpoint's config.json may carry none). Filled by
# ``tokenspeed.runtime.plugins.registry.register_config``.
_ARCHITECTURE_CONFIG_REGISTRY: dict[str, type[PretrainedConfig]] = {}


def _resolve_registered_config(
    raw_config: dict[str, Any], *, trust_remote_code: bool
) -> type[PretrainedConfig] | None:
    """Return the local config class for a raw ``config.json``, if any.

    ``model_type`` wins; a config without a registered type falls back to its
    first ``architectures`` entry.
    """
    model_type = raw_config.get("model_type")
    if not isinstance(model_type, str):
        model_type = ""
    if model_type in _CONFIG_REGISTRY:
        return _CONFIG_REGISTRY[model_type]
    architectures = raw_config.get("architectures") or ()
    architecture = architectures[0] if architectures else ""
    if not (trust_remote_code and "AutoConfig" in (raw_config.get("auto_map") or {})):
        # Newer Transformers releases parse these types too, but default
        # indexer_n_heads, which enables QSA for checkpoints without an indexer.
        config_class = QWEN4_MOE_CONFIGS.get(model_type)
        # Allow exports identified by architecture when Transformers has no parser.
        if config_class is None and model_type not in CONFIG_MAPPING:
            config_class = QWEN4_MOE_ARCHITECTURE_CONFIGS.get(architecture)
        if config_class is not None:
            return config_class
    return _ARCHITECTURE_CONFIG_REGISTRY.get(architecture)


_GLM53_FLASH_ARCHITECTURE_ALIASES = {
    "Glm5NextForConditionalGeneration": "Glm53FlashForConditionalGeneration",
    "Glm5NextForConditionalGenerationNextN": (
        "Glm53FlashForConditionalGenerationNextN"
    ),
}


def _snapshot_commit_hash(snapshot_path: str) -> str | None:
    """Extract an immutable commit from a standard HF snapshot path.

    Args:
        snapshot_path: Local snapshot directory returned by ``snapshot_download``.

    Returns:
        The 40-character lowercase commit hash, or ``None`` for a nonstandard
        cache layout.
    """
    candidate = os.path.basename(os.path.normpath(snapshot_path))
    return candidate if _HF_COMMIT_HASH_RE.fullmatch(candidate) else None


_DEEPSEEK_ENCODING_MODULE_NAME = "_tokenspeed_deepseek_encoding"

for name, cls in _CONFIG_REGISTRY.items():
    with contextlib.suppress(ValueError):
        AutoConfig.register(name, cls)


def resolve_architecture(config: PretrainedConfig) -> str:
    """Return ``config.architectures[0]`` or the config class name.

    ``config.architectures`` can be ``None`` on configs that forward
    attribute access to a nested ``text_config`` (e.g. ``Qwen3_5MoeConfig``).
    Callers should use this helper instead of indexing the list directly.
    """
    archs = getattr(config, "architectures", None)
    if archs:
        return archs[0]
    return type(config).__name__


def model_loader_architectures(config: PretrainedConfig) -> list[str]:
    """The architecture names the model loader resolves, in its order.

    Plugin profile resolution walks the same list, so a profile always
    describes the class that is actually built.
    """
    return list(getattr(config, "architectures", None) or [])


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

    text_config = None
    if hasattr(config, "text_config"):
        # The code operates under the assumption that text_config should have
        # `num_attention_heads` (among others). Check here to fail early
        # if transformers config doesn't align with this assumption.
        if not hasattr(config.text_config, "num_attention_heads"):
            raise AttributeError("text_config must define num_attention_heads.")
        text_config = config.text_config
    if hasattr(config, "language_config"):
        text_config = config.language_config

    if text_config is None:
        return config

    if (
        hasattr(config, "quantization_config")
        and config.quantization_config is not None
        and (
            not hasattr(text_config, "quantization_config")
            or text_config.quantization_config is None
        )
    ):
        quantization_config = config.quantization_config
        for key in ["ignore", "ignored_layers", "modules_to_not_convert"]:
            if key in quantization_config and isinstance(
                quantization_config[key], list
            ):
                quantization_config[key] = [
                    (
                        x.replace("language_model.", "")
                        if x.startswith("language_model.")
                        else x
                    )
                    for x in quantization_config[key]
                ]
        text_config.quantization_config = quantization_config

    return text_config


def _materialize_architectures(config: PretrainedConfig, raw_config: dict) -> None:
    """Ensure ``config.architectures`` resolves to a real ``list[str]``.

    HuggingFace's ``from_pretrained`` sometimes returns a config whose
    ``.architectures`` attribute resolves to ``None`` via ``__getattr__``
    forwarding to a nested text_config (observed on ``Qwen3_5MoeConfig``;
    likely to repeat on any wrapper class with the same pattern). The
    on-disk ``config.json`` is the source of truth, so pin its value
    onto ``config.__dict__`` when the live config has lost it. Bypasses
    ``__setattr__`` deliberately — that's the only way around the
    ``__getattr__`` redirect.

    Silently no-ops when the raw value is missing, empty, or not a
    ``list[str]``; downstream code already handles the absence via
    ``resolve_architecture``.
    """
    if getattr(config, "architectures", None):
        return
    raw_archs = raw_config.get("architectures")
    if not (
        isinstance(raw_archs, list)
        and raw_archs
        and all(isinstance(a, str) for a in raw_archs)
    ):
        return
    config.__dict__["architectures"] = list(raw_archs)


def _normalize_glm53_flash_metadata(config: PretrainedConfig) -> None:
    """Collapse legacy checkpoint names at the config-loading boundary."""
    architectures = getattr(config, "architectures", None) or []
    if not (
        isinstance(config, Glm53FlashConfig)
        or any(arch in _GLM53_FLASH_ARCHITECTURE_ALIASES for arch in architectures)
    ):
        return

    config.model_type = Glm53FlashConfig.model_type
    config.__dict__["architectures"] = [
        _GLM53_FLASH_ARCHITECTURE_ALIASES.get(arch, arch) for arch in architectures
    ]
    for nested_name in ("text_config", "vision_config"):
        nested = getattr(config, nested_name, None)
        if nested is not None:
            nested.model_type = type(nested).model_type


def _restore_raw_glm_dsa_fields(config: PretrainedConfig, raw_config: dict) -> None:
    if raw_config.get("architectures") != ["GlmMoeDsaForCausalLM"]:
        return

    # Transformers may rewrite these GLM DSA dimensions; config.json is authoritative.
    for key in (
        "qk_head_dim",
        "qk_nope_head_dim",
        "qk_rope_head_dim",
        "v_head_dim",
        "kv_lora_rank",
        "q_lora_rank",
        "index_topk",
        "index_head_dim",
        "index_n_heads",
        "index_topk_freq",
        "index_skip_topk_offset",
        "index_topk_pattern",
        "indexer_types",
        "indexer_rope_interleave",
        "index_share_for_mtp_iteration",
    ):
        if key in raw_config:
            setattr(config, key, raw_config[key])
    # The runtime's own fields, which the Transformers config class does not
    # declare: --decode-monokernel, and with it a decode step's token rows a
    # request (ModelConfig sets both, never the checkpoint).
    config.decode_monokernel = False
    config.decode_tokens_per_request = 1


def _is_speculators_dspark_config(raw_config: dict) -> bool:
    """Whether ``raw_config`` is a DSpark draft saved by the ``speculators``
    library (e.g. ``Inferact/Kimi-K3.1-Pro-DSpark``)."""
    return raw_config.get("speculators_model_type") == "dspark"


def _convert_speculators_dspark_config(raw_config: dict) -> dict:
    """Flatten a ``speculators`` DSpark config into the DFlash layout.

    ``speculators`` nests the draft layers' Qwen3 config under
    ``transformer_layer_config`` and names its target taps in hidden-states
    index form (index 0 is the embedding output), where DFlash's
    ``target_layer_ids`` name the layer whose output is tapped: one less.
    Its sliding-window layers attend causally within the proposal block
    unless ``sliding_window_non_causal`` says otherwise.
    """
    layer_config = raw_config["transformer_layer_config"]
    if layer_config.get("model_type") != "qwen3":
        raise ValueError(
            "speculators DSpark drafts are supported with Qwen3 draft layers; "
            f"got transformer_layer_config.model_type="
            f"{layer_config.get('model_type')!r}."
        )
    layer_types = set(layer_config.get("layer_types") or ())
    if layer_types == {"sliding_attention"}:
        causal = not bool(raw_config["sliding_window_non_causal"])
    elif layer_types == {"full_attention"}:
        causal = False
    else:
        # One proposal block has one mask; a per-layer mix needs per-layer
        # block metadata, which the block-decode path does not carry.
        raise ValueError(
            "speculators DSpark drafts must use one attention type for every "
            f"layer; got layer_types={sorted(layer_types)}."
        )
    if not raw_config.get("sample_from_anchor", False):
        raise ValueError(
            "TokenSpeed's DSpark drafter samples the first proposal from the "
            "anchor row; this checkpoint sets sample_from_anchor=false."
        )
    converted = dict(layer_config)
    converted["architectures"] = list(raw_config["architectures"])
    converted["dflash_config"] = {
        "mask_token_id": int(raw_config["mask_token_id"]),
        "target_layer_ids": [
            int(index) - 1 for index in raw_config["aux_hidden_state_layer_ids"]
        ],
        "causal": causal,
    }
    for key in (
        "block_size",
        "markov_rank",
        "markov_head_type",
        "enable_confidence_head",
        "confidence_head_with_markov",
        "target_hidden_size",
        "draft_vocab_size",
        "tie_word_embeddings",
    ):
        if key in raw_config:
            converted[key] = raw_config[key]
    return converted


def _restore_legacy_dspark_mask(config: PretrainedConfig, raw_config: dict) -> None:
    """Restore the bidirectional block mask of legacy DSpark checkpoints."""
    if config.architectures != ["DSparkDraftModel"]:
        return
    draft = getattr(config, "dflash_config", None) or {}
    if (
        getattr(config, "is_causal", None) is not None
        or draft.get("causal") is not None
    ):
        return
    # The draft loader already renamed the legacy Qwen3DSparkModel alias.
    architectures = raw_config.get("architectures") or []
    original = raw_config.get("dflash_config") or {}
    if any(arch.startswith("Qwen3DSparkModel") for arch in architectures) or (
        architectures == ["DSparkDraftModel"]
        and not (raw_config.get("auto_map") or {}).get("AutoModel")
        and "projector_type" not in original
        and "attention_mode" not in original
    ):
        config.dflash_config = {**draft, "causal": False}


def normalize_ergo_dspark_mask(
    target: PretrainedConfig, draft: PretrainedConfig
) -> None:
    """Declare the causal mask omitted by the released Ergo GQA drafter.

    Args:
        target: Resolved target config that identifies the model family and depth.
        draft: Paired draft config. Its explicit mask takes precedence. For the
            recognized Ergo export, fill the missing ``dflash_config.causal``
            field before building the attention backend.
    """
    if not isinstance(target, ErgoConfig) or not isinstance(draft, Qwen3Config):
        return
    metadata = getattr(draft, "dflash_config", None) or {}
    if (
        getattr(draft, "is_causal", None) is not None
        or metadata.get("causal") is not None
    ):
        return
    if (
        draft.architectures == ["DSparkDraftModel"]
        and (getattr(draft, "auto_map", None) or {}).get("AutoModel")
        == "dspark.DSparkDraftModel"
        and getattr(draft, "num_target_layers", None) == target.num_hidden_layers
        and metadata.get("projector_type") == "dspark"
        and metadata.get("attention_mode") == "gqa"
        and draft.use_sliding_window
        and draft.sliding_window is not None
        and draft.sliding_window > 0
        and draft.num_hidden_layers > 0
        and draft.layer_types == ["sliding_attention"] * draft.num_hidden_layers
    ):
        draft.dflash_config = {**metadata, "causal": True}


def _restore_raw_dflash_fields(config: PretrainedConfig, raw_config: dict) -> None:
    """Re-assert a DFLASH/DSpark draft's sliding window.

    ``Qwen3DSparkModel`` parses as ``Qwen3Config``, which nulls
    ``sliding_window`` unless ``use_sliding_window`` is set -- a flag these
    checkpoints never write, since they carry the window in ``dflash_config``.
    """
    dflash_config = raw_config.get("dflash_config")
    if not isinstance(dflash_config, dict):
        return
    if getattr(config, "sliding_window", None) is not None:
        return

    sliding_window = raw_config.get("sliding_window")
    if sliding_window is None and dflash_config.get("use_swa"):
        sliding_window = dflash_config.get("swa_window_size")
    if sliding_window is None:
        return

    config.sliding_window = int(sliding_window)
    if hasattr(config, "use_sliding_window"):
        # transformers gates the window on this flag; keep the two consistent.
        config.use_sliding_window = True


def get_config(
    model: str,
    trust_remote_code: bool,
    revision: str | None = None,
    model_override_args: dict | None = None,
    is_draft_worker: bool | None = False,
    speculative_algorithm: str | None = None,
    download_dir: str | None = None,
    **kwargs,
):
    """Load one config from one revision-pinned metadata snapshot.

    Remote repositories are resolved under the TokenSpeed cross-process lock.
    Ordinary configs parse from that immutable local snapshot. Custom config
    code parses from the original repo at the snapshot's immutable commit,
    still under the lock. This avoids an unlocked second Hub/cache lookup
    racing across tensor-parallel worker processes.
    """

    def load_raw_config(model_path: str) -> tuple[dict[str, Any], bool]:
        """Read ``config.json``; returns the config and whether it was
        converted from the ``speculators`` layout."""
        try:
            with open(os.path.join(model_path, "config.json")) as file:
                raw = json.load(file)
                # Converted before parsing: the checkpoint's own config code
                # imports the speculators package.
                if _is_speculators_dspark_config(raw):
                    return _convert_speculators_dspark_config(raw), True
                return raw, False
        except FileNotFoundError as error:
            raise RuntimeError(
                f"Config file not found in {model}. Please check the path."
            ) from error
        except json.JSONDecodeError as error:
            raise RuntimeError(
                f"Failed to decode JSON from config file in {model}. "
                "Please ensure the file is valid JSON."
            ) from error

    config = None
    raw_config = None
    raw_config_converted = False
    from tokenspeed.runtime.model_loader.object_store import (
        resolve_checkpoint_metadata_dir,
    )

    resolved_dir = resolve_checkpoint_metadata_dir(
        model, download_dir=download_dir, sync=True
    )
    is_remote_model = resolved_dir is None
    if is_remote_model:
        from tokenspeed.runtime.model_loader.weight_utils import get_lock

        def download_metadata() -> str:
            return snapshot_download(
                model,
                revision=revision,
                ignore_patterns=["*.pt", "*.safetensors", "*.bin"],
                local_files_only=model_hub.is_offline(),
            )

        with get_lock(model):
            model_path = call_with_hf_rate_limit_retry(
                f"downloading metadata of {model}",
                download_metadata,
            )
            raw_config, raw_config_converted = load_raw_config(model_path)

            # Local snapshot parsing is mandatory for ordinary configs: a
            # second remote config lookup can silently construct defaults (as
            # in GB200 run 31909404825). Custom AutoConfig code is the sole
            # exception because Transformers 5.12 resolves its relative
            # imports incorrectly from symlink-backed local snapshots. Keep
            # that remote-code load revision-pinned and inside the same lock.
            if (
                trust_remote_code
                and _resolve_registered_config(raw_config, trust_remote_code=True)
                is None
            ):
                snapshot_revision = _snapshot_commit_hash(model_path)
                if snapshot_revision is not None:
                    # Keep the lock while Transformers copies executable code
                    # into transformers_modules. Remote code must not call
                    # get_config/get_tokenizer recursively for this repo: the
                    # host-local FileLock is intentionally non-reentrant.
                    def load_remote_code_config():
                        return AutoConfig.from_pretrained(
                            model,
                            trust_remote_code=True,
                            revision=snapshot_revision,
                            **kwargs,
                        )

                    # Guard, not retry coverage: Transformers converts hub
                    # HTTP errors into OSError inside from_pretrained, which
                    # call_with_hf_rate_limit_retry does not catch. The real
                    # protection is the snapshot_revision pin: the retried
                    # snapshot_download above already cached every non-weight
                    # file, so the remote-code load resolves from the local
                    # cache without new hub requests.
                    config = call_with_hf_rate_limit_retry(
                        f"loading remote-code config of {model}",
                        load_remote_code_config,
                    )
                else:
                    logger.warning(
                        "Cannot derive an immutable Hugging Face commit from "
                        f"{model_path!s}; "
                        "parsing custom config code from the local snapshot. "
                        "Remote-code sibling imports may fail in this layout.",
                    )
    else:
        assert resolved_dir is not None
        model_path = resolved_dir

    if raw_config is None:
        raw_config, raw_config_converted = load_raw_config(model_path)

    if config is None:
        config_class = _resolve_registered_config(
            raw_config, trust_remote_code=trust_remote_code
        )
        if config_class is not None and raw_config_converted:
            config = config_class.from_dict(raw_config)
        elif config_class is not None:
            config = config_class.from_pretrained(model_path)
        else:
            config = AutoConfig.from_pretrained(
                model_path, trust_remote_code=trust_remote_code, **kwargs
            )

    config = qwen4_moe_runtime_config(config, raw_config)

    # Keep user-facing diagnostics and downstream cache keys stable even though
    # parsing is deliberately pinned to the immutable local snapshot.
    config._name_or_path = model

    _materialize_architectures(config, raw_config)
    _normalize_glm53_flash_metadata(config)
    _restore_raw_glm_dsa_fields(config, raw_config)
    _restore_raw_dflash_fields(config, raw_config)

    # extract 'text_config'
    text_config = get_hf_text_config(config)

    # quantization config will copy to text_config
    if hasattr(text_config, "quantization_config"):
        # An explicit null describes an unquantized checkpoint, just like
        # omitted metadata. Some registered config classes declare it eagerly.
        if (
            text_config.quantization_config is not None
            and "modules_to_not_convert" in text_config.quantization_config
        ):
            text_config.quantization_config["ignored_layers"] = (
                text_config.quantization_config["modules_to_not_convert"]
            )
            del text_config.quantization_config["modules_to_not_convert"]

    if is_draft_worker and isinstance(config, (Inkling2MMConfig, Inkling2MTPConfig)):
        if speculative_algorithm != "DSPARK":
            raise NotImplementedError("Inkling2 requires its separate DSpark MTP model")
        if isinstance(config, Inkling2MMConfig):
            config = Inkling2MTPConfig.from_target(config)
        config._name_or_path = model
        text_config = config

    if is_draft_worker and isinstance(config, (HYV4FlashConfig, HYV4FlashDFlyConfig)):
        if speculative_algorithm not in (None, "DFLY"):
            raise NotImplementedError(
                f"HYV4Flash embedded drafter requires speculative_algorithm='DFLY', "
                f"got {speculative_algorithm!r}"
            )
        if isinstance(config, HYV4FlashConfig):
            config = HYV4FlashDFlyConfig.from_target(config)
        config._name_or_path = model
        text_config = config

    # If the draft head ships in the same checkpoint as the base model,
    # rewrite the architecture in place so the model loader dispatches
    # to the *NextN / *Eagle3 entry class instead of the base one.
    # ``architectures`` is guaranteed non-None here when the on-disk
    # config.json declared it (see the source-of-truth pin above);
    # the truthiness check stays for configs that genuinely lack the
    # field.
    if (
        is_draft_worker
        and config.architectures
        and config.architectures[0].startswith("Qwen3DSparkModel")
    ):
        config.architectures[0] = "DSparkDraftModel"

    if (
        is_draft_worker
        and config.architectures
        and config.architectures[0]
        in (
            "Qwen4ExpForConditionalGeneration",
            "Qwen4ExpForCausalLM",
            "Qwen4MoeForConditionalGeneration",
            "Qwen4MoeForCausalLM",
        )
    ):
        config.architectures[0] = "Qwen4ExpForCausalLMNextN"
        text_config.num_hidden_layers = 1
        text_config.layer_types = ["full_attention"]
        text_config.ple_layer_ids = []

    if (
        is_draft_worker
        and config.architectures
        and "NextN" not in config.architectures[0]
        and "MTP" not in config.architectures[0]
        and "Eagle" not in config.architectures[0]
        and "DFlash" not in config.architectures[0]
        and "DSpark" not in config.architectures[0]
        and "DFly" not in config.architectures[0]
    ):
        if (
            speculative_algorithm == "DSPARK"
            and config.architectures[0] == "DeepseekV41ForCausalLM"
        ):
            config.architectures[0] += "DSpark"
        else:
            config.architectures[0] += "NextN"

    if text_config.architectures == ["LlamaForCausalLMNextN"]:
        text_config.num_hidden_layers = 1

    if model_override_args:
        text_config.update(model_override_args)

    if is_draft_worker:
        _restore_legacy_dspark_mask(text_config, raw_config)

    if resolve_architecture(config) in [
        "DeepseekV41ForCausalLM",
        "DeepseekV41ForCausalLMDSpark",
        "KimiK25ForConditionalGeneration",
        "KimiK25Config",
        "KimiK3ForConditionalGeneration",
        "KimiK3ForConditionalGenerationNextN",
        "KimiK31ForConditionalGeneration",
        "KimiK3Config",
        "KimiK31Config",
        "Glm53FlashForConditionalGeneration",
        "Glm53FlashForConditionalGenerationNextN",
        "Glm53FlashConfig",
        "GlmLoopForConditionalGeneration",
        "GlmLoopForConditionalGenerationNextN",
        "HYV4FlashForConditionalGeneration",
        "HYV4FlashForCausalLM",
        "HYV4FlashForCausalLMDFly",
        "HYV4FlashConfig",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeForConditionalGenerationNextN",
        "Qwen3_5MoeConfig",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5ForConditionalGenerationNextN",
        *QWEN4_ARCHITECTURES,
        "InklingForConditionalGeneration",
        "InklingForConditionalGenerationNextN",
        "InklingMMConfig",
        "Inkling2ForConditionalGeneration",
        "Inkling2LoopForConditionalGeneration",
        "Inkling2MMConfig",
        "Inkling2LoopMMConfig",
        "MiniMaxM3SparseForConditionalGeneration",
    ]:
        if config is text_config:
            return config
        config.text_config = text_config
        return config

    # Plugin VLMs own their composite config just like the built-in wrappers.
    # Keep model-specific configuration out of this architecture allowlist.
    from tokenspeed.runtime.plugins.registry import registered_model

    entry = registered_model(resolve_architecture(config))
    if entry is not None:
        if entry.model_profile(config).is_multimodal:
            return config
        # A composite checkpoint can register a text-only draft. Keep its
        # selected entry architecture when returning the language config.
        if config is not text_config:
            text_config.architectures = list(config.architectures)
    return text_config


@lru_cache_frozenset(maxsize=32)
def get_generation_config(
    model: str,
    trust_remote_code: bool,
    revision: str | None = None,
    download_dir: str | None = None,
    **kwargs,
):
    """Load generation metadata from one revision-pinned local snapshot."""
    from tokenspeed.runtime.model_loader.object_store import (
        resolve_checkpoint_metadata_dir,
    )

    resolved_dir = resolve_checkpoint_metadata_dir(
        model, download_dir=download_dir, sync=True
    )
    try:
        if resolved_dir is not None:
            model_path = resolved_dir
        else:
            from tokenspeed.runtime.model_loader.weight_utils import get_lock

            def download_generation_config() -> str:
                return snapshot_download(
                    model,
                    revision=revision,
                    ignore_patterns=["*.pt", "*.safetensors", "*.bin"],
                    local_files_only=model_hub.is_offline(),
                )

            with get_lock(model):
                model_path = call_with_hf_rate_limit_retry(
                    f"downloading generation config of {model}",
                    download_generation_config,
                )
        return GenerationConfig.from_pretrained(
            model_path, trust_remote_code=trust_remote_code, **kwargs
        )
    except OSError:
        logging.debug("model doesn't have generation_config.json")
        return None


# Models don't use the same configuration key for determining the maximum
# context length.  Store them here so we can sanely check them.
#  The ordering here is important. Some models have two of these and we
# have a preference for which value gets used.
CONTEXT_LENGTH_KEYS = [
    "max_sequence_length",
    "seq_length",
    "max_seq_len",
    "model_max_length",
    "max_position_embeddings",
]


def get_context_length(config):
    """Get the context length of a model from a huggingface model configs."""
    text_config = config
    rope_scaling = getattr(text_config, "rope_scaling", None)
    if rope_scaling:
        rope_scaling_factor = rope_scaling.get("factor", 1)
        if "original_max_position_embeddings" in rope_scaling:
            rope_scaling_factor = 1
        if rope_scaling.get("rope_type", None) == "llama3":
            rope_scaling_factor = 1
    else:
        rope_scaling_factor = 1

    for key in CONTEXT_LENGTH_KEYS:
        val = getattr(text_config, key, None)
        if val is not None:
            return int(rope_scaling_factor * val)
    return 2048


# A fast LLaMA tokenizer with the pre-processed `tokenizer.json` file.
_FAST_LLAMA_TOKENIZER = "hf-internal-testing/llama-tokenizer"


def _load_deepseek_encode_messages(encoding_path: str) -> Callable[..., str]:
    """Load a standalone encoder from the already resolved checkpoint snapshot."""
    if not os.path.isfile(encoding_path):
        raise RuntimeError(f"DeepSeek tokenizer requires {encoding_path}.")
    spec = importlib.util.spec_from_file_location(
        _DEEPSEEK_ENCODING_MODULE_NAME, encoding_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load DeepSeek encoding from {encoding_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    encode_messages = getattr(module, "encode_messages", None)
    if encode_messages is None:
        raise RuntimeError(f"{encoding_path} does not define encode_messages")
    return encode_messages


def _validate_deepseek_v41_text_content(content: Any) -> None:
    """Reject media, including nested tool-result blocks, before prompt encoding."""
    error = "DeepSeek V4.1 tokenizer supports text-only messages; media content is not supported."
    if content is None:
        return
    if isinstance(content, str):
        if "<｜deepseek_image｜>" in content:
            raise ValueError(error)
        return
    if not isinstance(content, list):
        raise ValueError(error)
    for block in content:
        if not isinstance(block, dict):
            raise ValueError(error)
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            _validate_deepseek_v41_text_content(block["text"])
        elif block.get("type") == "tool_result":
            _validate_deepseek_v41_text_content(block.get("content"))
        else:
            raise ValueError(error)


def _wrap_deepseek_tokenizer(
    tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
    encode_messages: Callable[..., str],
) -> PreTrainedTokenizer | PreTrainedTokenizerFast:
    """Attach the checkpoint encoder without changing the backend vocabulary.

    V4.1 accepts text-only messages and passes numeric reasoning budgets and
    low/high/max aliases unchanged to encoding/encoding.py.
    """
    wrapped_tokenizer = copy.copy(tokenizer)
    added_vocab = tokenizer.get_added_vocab()
    # V4.1's added tokens overlap its base vocabulary. Double-counting them
    # changes Engram's compressed token map and therefore its n-gram hashes.
    tokenizer_vocab_size = len(tokenizer)

    class _DeepseekTokenizer(tokenizer.__class__):  # type: ignore[name-defined]
        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            **kwargs,
        ):
            thinking = kwargs.get("thinking", False) or kwargs.get(
                "enable_thinking", False
            )
            conversation = kwargs.get("conversation", messages)
            conversation = conversation.copy()
            if tools:
                conversation.insert(0, {"role": "system", "tools": tools})

            reasoning_effort = kwargs.get("reasoning_effort")
            for message in conversation:
                for key in ("content", "content_blocks", "reasoning_content"):
                    _validate_deepseek_v41_text_content(message.get(key))

            prompt = encode_messages(
                conversation,
                thinking_mode="thinking" if thinking else "chat",
                drop_thinking=kwargs.get("drop_thinking", True),
                reasoning_effort=reasoning_effort,
            )

            if not kwargs.get("tokenize", True):
                return prompt

            return_dict = kwargs.get("return_dict", False)
            forwarded_keys = (
                "truncation",
                "max_length",
                "padding",
                "return_tensors",
                "return_attention_mask",
                "return_token_type_ids",
                "return_special_tokens_mask",
                "return_offsets_mapping",
                "return_length",
            )
            forwarded = {k: kwargs[k] for k in forwarded_keys if k in kwargs}
            encoding = self(prompt, add_special_tokens=False, **forwarded)
            if return_dict:
                return encoding
            return encoding["input_ids"]

        def num_special_tokens_to_add(self) -> int:
            return len(self.encode(""))

        def __len__(self) -> int:
            return tokenizer_vocab_size

        def get_added_vocab(self) -> dict[str, int]:
            return added_vocab.copy()

    _DeepseekTokenizer.__name__ = f"DSV41{tokenizer.__class__.__name__}"
    wrapped_tokenizer.__class__ = _DeepseekTokenizer
    return wrapped_tokenizer


def _download_tokenizer_files(tokenizer_name: str, revision: str | None) -> str:
    """Download a Hub repository's tokenizer files; the caller holds its lock."""
    return call_with_hf_rate_limit_retry(
        f"downloading tokenizer files of {tokenizer_name}",
        lambda: snapshot_download(
            tokenizer_name,
            revision=revision,
            ignore_patterns=["*.pt", "*.safetensors", "*.bin"],
            local_files_only=model_hub.is_offline(),
        ),
    )


def get_tokenizer_dir(
    tokenizer_name: str,
    *,
    revision: str | None = None,
    download_dir: str | None = None,
) -> str:
    """The local directory of the tokenizer files ``get_tokenizer`` loads
    for the same arguments, downloaded the same way when they are remote."""
    from tokenspeed.runtime.model_loader.object_store import (
        resolve_checkpoint_metadata_dir,
    )
    from tokenspeed.runtime.model_loader.weight_utils import get_lock

    resolved_dir = resolve_checkpoint_metadata_dir(
        tokenizer_name, download_dir=download_dir, sync=True
    )
    if resolved_dir is not None:
        return resolved_dir
    with get_lock(tokenizer_name):
        return _download_tokenizer_files(tokenizer_name, revision)


def get_tokenizer(
    tokenizer_name: str,
    *args,
    tokenizer_mode: str = "auto",
    trust_remote_code: bool = False,
    tokenizer_revision: str | None = None,
    revision: str | None = None,
    architectures: list[str] | None = None,
    download_dir: str | None = None,
    **kwargs,
) -> PreTrainedTokenizer | PreTrainedTokenizerFast:
    """Gets a tokenizer for the given model name via Huggingface.

    Remote tokenizers are downloaded once under the TokenSpeed cross-process
    lock. Ordinary tokenizers parse from that local snapshot. Custom tokenizer
    code parses from the original repo at the snapshot's immutable commit,
    while still holding the lock, so Transformers can resolve sibling imports.

    ``architectures`` is the model's ``config.architectures`` list. Callers
    should pass it when available so model-specific tokenizer handling can be
    selected. DeepseekV41ForCausalLM in auto mode uses the snapshot's standalone
    ``encoding/encoding.py`` and requires ``trust_remote_code=True`` even for
    local checkpoints. Its chat wrapper supports text only; media is rejected.

    ``revision`` is the production-facing alias for ``tokenizer_revision``.
    When both are provided they must name the same snapshot.
    """
    if tokenizer_revision is not None and revision is not None:
        if tokenizer_revision != revision:
            raise ValueError(
                f"tokenizer_revision ({tokenizer_revision!r}) and revision "
                f"({revision!r}) must match when both are set."
            )
    elif tokenizer_revision is None:
        tokenizer_revision = revision

    if tokenizer_mode == "slow":
        if kwargs.get("use_fast", False):
            raise ValueError("Cannot use the fast tokenizer in slow tokenizer mode.")
        kwargs["use_fast"] = False

    use_v41_encoder = tokenizer_mode == "auto" and any(
        arch in ("DeepseekV41ForCausalLM", "DeepseekV41ForCausalLMDSpark")
        for arch in (architectures or [])
    )
    if use_v41_encoder and not trust_remote_code:
        raise ValueError(
            "DeepSeek V4.1 requires executing the checkpoint's encoding/encoding.py. "
            "Set trust_remote_code=True or use --trust-remote-code."
        )

    tokenizer_path = tokenizer_name
    tokenizer = None

    def load_tokenizer(
        auto_tokenizer_target: str,
        auto_tokenizer_revision: str | None = None,
    ) -> PreTrainedTokenizer | PreTrainedTokenizerFast:
        auto_tokenizer_kwargs = dict(kwargs)
        if auto_tokenizer_revision is not None:
            auto_tokenizer_kwargs["revision"] = auto_tokenizer_revision

        try:
            loaded_tokenizer = AutoTokenizer.from_pretrained(
                auto_tokenizer_target,
                *args,
                trust_remote_code=trust_remote_code,
                clean_up_tokenization_spaces=False,
                **auto_tokenizer_kwargs,
            )
        except TypeError as e:
            # The LLaMA tokenizer causes a protobuf error in some environments.
            err_msg = (
                "Failed to load the tokenizer. If you are using a LLaMA V1 model "
                f"consider using '{_FAST_LLAMA_TOKENIZER}' instead of the "
                "original tokenizer."
            )
            raise RuntimeError(err_msg) from e
        except ValueError as e:
            # If the error pertains to the tokenizer class not existing or not
            # currently being imported, suggest using --trust-remote-code.
            if not trust_remote_code and (
                "does not exist or is not currently imported." in str(e)
                or "requires you to execute the tokenizer file" in str(e)
            ):
                err_msg = (
                    "Failed to load the tokenizer. If the tokenizer is a custom "
                    "tokenizer not yet available in the HuggingFace transformers "
                    "library, consider setting `trust_remote_code=True` in LLM "
                    "or using the `--trust-remote-code` flag in the CLI."
                )
                raise RuntimeError(err_msg) from e
            raise

        if not isinstance(loaded_tokenizer, PreTrainedTokenizerFast):
            warnings.warn(
                "Using a slow tokenizer. This might cause a significant "
                "slowdown. Consider using a fast tokenizer instead."
            )

        if use_v41_encoder:
            loaded_tokenizer = _wrap_deepseek_tokenizer(
                loaded_tokenizer,
                _load_deepseek_encode_messages(
                    os.path.join(tokenizer_path, "encoding", "encoding.py")
                ),
            )
        return loaded_tokenizer

    from tokenspeed.runtime.model_loader.object_store import (
        resolve_checkpoint_metadata_dir,
    )

    resolved_dir = resolve_checkpoint_metadata_dir(
        tokenizer_name, download_dir=download_dir, sync=True
    )
    if resolved_dir is not None:
        tokenizer_path = resolved_dir
    else:
        from tokenspeed.runtime.model_loader.weight_utils import get_lock

        with get_lock(tokenizer_name):
            tokenizer_path = _download_tokenizer_files(
                tokenizer_name, tokenizer_revision
            )
            snapshot_revision = _snapshot_commit_hash(tokenizer_path)
            if trust_remote_code and snapshot_revision is not None:
                # Same guard as the remote-code config load in get_config:
                # hub errors inside the reload surface as OSError and are not
                # retried; the snapshot_revision pin makes the reload resolve
                # from the local cache filled (and 429-retried) above.
                tokenizer = call_with_hf_rate_limit_retry(
                    f"loading remote-code tokenizer of {tokenizer_name}",
                    lambda: load_tokenizer(tokenizer_name, snapshot_revision),
                )
            elif trust_remote_code:
                logger.warning(
                    "Cannot derive an immutable Hugging Face commit from "
                    f"{tokenizer_path!s}; "
                    "parsing custom tokenizer code from the local snapshot. "
                    "Remote-code sibling imports may fail in this layout.",
                )

    if tokenizer is None:
        tokenizer = load_tokenizer(tokenizer_path)

    tokenizer.name_or_path = tokenizer_name
    if isinstance(getattr(tokenizer, "init_kwargs", None), dict):
        tokenizer.init_kwargs["name_or_path"] = tokenizer_name
    reconcile_special_tokens(tokenizer)
    return tokenizer


def reconcile_special_tokens(tokenizer):
    """Bring the tokenizer's special-token bookkeeping into the state the engine
    expects: register tokens flagged special but absent from all_special_ids,
    then derive the extra stop ids from the added vocabulary."""
    # Some custom tokenizers (e.g. Kimi-K3's TikTokenTokenizer) flag tokens as
    # special in added_tokens_decoder but never add them to all_special_ids, so
    # skip_special_tokens cannot strip them and they leak into decoded output.
    atd = getattr(tokenizer, "added_tokens_decoder", None)
    if atd:
        existing_ids = set(tokenizer.all_special_ids)
        missing = [
            tok
            for tid, tok in atd.items()
            if getattr(tok, "special", False) and tid not in existing_ids
        ]
        if missing:
            # The second parameter was renamed across Transformers versions.
            # Pass it positionally to append without replacing existing tokens.
            tokenizer.add_special_tokens({"additional_special_tokens": missing}, False)

    # Turn-final markers resolve by name; Muse's <|eom|> only ends a channel, not the turn.
    added_vocab = tokenizer.get_added_vocab()
    stop_ids = {
        added_vocab[token]
        for token in _TURN_FINAL_STOP_TOKEN_TEXTS
        if token in added_vocab
    }
    tokenizer.additional_stop_token_ids = stop_ids or None
