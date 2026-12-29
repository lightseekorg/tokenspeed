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

"""Runtime configurations for Qwen4-Exp and Qwen4 MoE."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import torch
from transformers import PretrainedConfig

from tokenspeed.runtime.configs.qwen3_5_config import (
    Qwen3_5Config,
    Qwen3_5TextConfig,
    Qwen3_5VisionConfig,
)
from tokenspeed.runtime.configs.qwen3_vision_config import Qwen3VLVisionConfig
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import FULL_ATTENTION

if TYPE_CHECKING:
    from tokenspeed.runtime.utils.server_args import ServerArgs

QWEN4_MULTIMODAL_ARCHITECTURES = frozenset(
    {"Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"}
)
QWEN4_ARCHITECTURES = QWEN4_MULTIMODAL_ARCHITECTURES | {
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForCausalLMNextN",
    "Qwen4MoeForCausalLM",
}


class Qwen4ExpVisionConfig(Qwen3_5VisionConfig):
    """Vision-tower configuration embedded by a Qwen4-Exp checkpoint."""

    model_type = "qwen4_exp"
    base_config_key = "vision_config"


class Qwen4ExpTextConfig(Qwen3_5TextConfig):
    """Text configuration for the Qwen4-Exp hybrid decoder.

    Qwen4-Exp extends the Qwen3.5 GDN/full-attention layout with a widened
    hyper-connection residual stream and optional PLE/QSA components.
    """

    model_type = "qwen4_exp_text"
    base_config_key = "text_config"

    def __init__(
        self,
        hc_count: int = 4,
        hc_lowrank: int = 320,
        ple_layer_ids: list[int] | None = None,
        ple_embed_dim: int | None = None,
        ple_conv_kernel_size: int = 4,
        ple_embed_dtype: str | None = None,
        ple_offload_embedding: bool | None = None,
        ngram_size: int = 3,
        heads_per_ngram: int = 8,
        ngram_vocab_size_base: int = 20_000_000,
        make_ngram_vocab_size_divisible_by: int = 128,
        layer_types: list[str] | None = None,
        rope_parameters: dict | None = None,
        num_experts: int | None = None,
        decode_monokernel: bool = False,
        draft_moe_quantization: str = "none",
        ple_table_layout: str = "global_sharded",
        **kwargs,
    ) -> None:
        if hc_count <= 1:
            raise ValueError(f"Qwen4-Exp requires hc_count > 1, got {hc_count}.")
        if rope_parameters is not None:
            kwargs.setdefault("rope_parameters", rope_parameters)
        super().__init__(
            layer_types=layer_types,
            num_experts=num_experts,
            **kwargs,
        )
        self.hc_count = int(hc_count)
        self.hc_lowrank = int(hc_lowrank)
        self.ple_layer_ids = list(ple_layer_ids or [])
        self.ple_embed_dim = int(ple_embed_dim or self.hidden_size)
        self.ple_conv_kernel_size = int(ple_conv_kernel_size)
        # Storage dtype for the PLE n-gram embedding table. None keeps the
        # checkpoint's format: FP8 when its quantization config lists the
        # table as FP8, the model dtype otherwise. "float8_e4m3fn" always
        # stores FP8 (half the memory of BF16), quantizing a 16-bit table per
        # row at load time.
        self.ple_embed_dtype = ple_embed_dtype
        self.ple_table_layout = ple_table_layout
        # When enabled, keep the n-gram table in page-locked host memory and
        # let the gather kernel read it over PCIe/C2C. The table scales with
        # ngram_vocab_size_base and does not fit in device memory at production
        # sizes; host residency trades interconnect bandwidth for capacity.
        self.ple_offload_embedding = (
            torch.cuda.is_available() and torch.version.cuda is not None
            if ple_offload_embedding is None
            else bool(ple_offload_embedding)
        )
        self.enable_ple_hot_cache = False
        self.ngram_size = int(ngram_size)
        self.heads_per_ngram = int(heads_per_ngram)
        self.ngram_vocab_size_base = int(ngram_vocab_size_base)
        self.make_ngram_vocab_size_divisible_by = int(
            make_ngram_vocab_size_divisible_by
        )
        self.layer_types = layer_types
        # Whether the model builds its decoder layers from the decode
        # monokernel classes. ModelConfig sets it from --decode-monokernel;
        # checkpoints do not hold it.
        self.decode_monokernel = bool(decode_monokernel)
        # How an MTP draft stores its routed experts: "none" as the
        # checkpoint holds them, "mxfp4" quantized at load. The draft's
        # ModelConfig sets it from --speculative-draft-moe-quantization;
        # checkpoints do not hold it.
        self.draft_moe_quantization = str(draft_moe_quantization)

    @property
    def layers_block_type(self) -> list[str]:
        if self._qwen4_exp_layer_types is None:
            return super().layers_block_type
        return [
            "attention" if layer_type == FULL_ATTENTION else layer_type
            for layer_type in self._qwen4_exp_layer_types
        ]

    @property
    def layer_types(self) -> list[str]:
        if self._qwen4_exp_layer_types is None:
            return super().layer_types
        return [
            FULL_ATTENTION if layer_type == "attention" else layer_type
            for layer_type in self._qwen4_exp_layer_types
        ]

    @layer_types.setter
    def layer_types(self, value: list[str] | None) -> None:
        # Qwen3_5BaseTextConfig assigns this name during parent construction;
        # retain the serialized list without shadowing the normalized property.
        self._qwen4_exp_layer_types = (
            [
                FULL_ATTENTION if layer_type == "indexed_attention" else layer_type
                for layer_type in value
            ]
            if value is not None
            else None
        )

    @property
    def short_conv_layer_ids(self) -> list[int]:
        return sorted({int(layer_id) - 1 for layer_id in self.ple_layer_ids})

    @property
    def short_conv_state_shape(self) -> tuple[int, int] | None:
        if not self.short_conv_layer_ids:
            return None
        state_len = (self.ple_conv_kernel_size - 1) * self.ngram_size
        return self.hidden_size * self.hc_count, state_len

    @property
    def ngram_context_len(self) -> int:
        return max(self.ngram_size - 1, 0) if self.ple_layer_ids else 0


class Qwen4ExpConfig(Qwen3_5Config):
    """Top-level Qwen4-Exp configuration with text/vision sub-configs."""

    model_type = "qwen4_exp"
    sub_configs = {
        "vision_config": Qwen4ExpVisionConfig,
        "text_config": Qwen4ExpTextConfig,
    }

    def __init__(
        self,
        text_config=None,
        vision_config=None,
        image_token_id: int = 248056,
        video_token_id: int = 248057,
        vision_start_token_id: int = 248053,
        vision_end_token_id: int = 248054,
        tie_word_embeddings: bool = False,
        rope_parameters: dict | None = None,
        **kwargs,
    ) -> None:
        if text_config is not None:
            kwargs.pop("split_ngram_parts", None)
        # Text-only exports may serialize text fields at the top level.
        text_kwargs = (
            dict(kwargs)
            if text_config is None
            and "hidden_size" in kwargs
            and "num_hidden_layers" in kwargs
            else None
        )
        if text_kwargs is not None:
            # The outer model type is not the decoder's model type.
            text_kwargs.pop("model_type", None)
            text_kwargs.setdefault("tie_word_embeddings", tie_word_embeddings)
            if rope_parameters is not None:
                text_kwargs.setdefault("rope_parameters", rope_parameters)
            text_config = text_kwargs
        super().__init__(
            text_config=text_config,
            vision_config=vision_config,
            image_token_id=image_token_id,
            video_token_id=video_token_id,
            vision_start_token_id=vision_start_token_id,
            vision_end_token_id=vision_end_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.rope_parameters = rope_parameters or getattr(
            self.text_config, "rope_parameters", {}
        )


class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
    """Qwen4 MoE decoder metadata used by the Qwen4-Exp runtime."""

    model_type = "qwen4_moe_text"

    def __init__(
        self,
        *,
        vocab_size: int = 248320,
        num_hidden_layers: int = 40,
        num_experts: int = 512,
        full_attention_interval: int = 4,
        rope_parameters: dict | None = None,
        rope_scaling: dict | None = None,
        rope_theta: float = 10_000.0,
        partial_rotary_factor: float = 1.0,
        ple_layer_ids: list[int] | None = None,
        seed: int = 1234,
        split_ngram_parts: int = 512,
        indexer_n_heads: int | None = None,
        indexer_kv_heads: int | None = None,
        indexer_head_dim: int | None = None,
        indexer_budget: int | None = None,
        indexer_compress_ratio: int | None = None,
        output_gate_type: str | None = None,
        **kwargs,
    ) -> None:
        kwargs.pop("model_type", None)
        if kwargs.get("layer_types") is None and full_attention_interval <= 0:
            raise ValueError("Qwen4 MoE requires a positive full_attention_interval.")
        rope = dict(rope_scaling or rope_parameters or {})
        super().__init__(
            vocab_size=vocab_size,
            num_hidden_layers=num_hidden_layers,
            num_experts=num_experts,
            full_attention_interval=full_attention_interval,
            rope_parameters=rope,
            rope_theta=rope.get("rope_theta", rope_theta),
            # The shared config standardizes RoPE using this scalar. Keep the
            # checkpoint's nested value when it supplies both forms.
            partial_rotary_factor=rope.get(
                "partial_rotary_factor", partial_rotary_factor
            ),
            ple_layer_ids=sorted(set(ple_layer_ids or [])),
            **kwargs,
        )
        self.seed = seed
        self.split_ngram_parts = split_ngram_parts
        self.indexer_n_heads = indexer_n_heads
        self.indexer_kv_heads = indexer_kv_heads
        self.indexer_head_dim = indexer_head_dim
        self.indexer_budget = indexer_budget
        self.indexer_compress_ratio = indexer_compress_ratio
        self.output_gate_type = output_gate_type
        if not num_experts or not 0 < self.num_experts_per_tok <= num_experts:
            raise ValueError(
                "Qwen4 MoE requires num_experts > 0 and "
                "0 < num_experts_per_tok <= num_experts."
            )
        if len(self.layer_types) != num_hidden_layers:
            raise ValueError("Qwen4 MoE requires one layer type per decoder layer.")


class Qwen4MoeVisionConfig(Qwen3VLVisionConfig):
    model_type = "qwen4_moe_vision"
    attribute_map = {"num_attention_heads": "num_heads", "num_hidden_layers": "depth"}
    default_rope_type = "axial"

    def __init__(
        self,
        *,
        deepstack_visual_indexes: list[int] | None = None,
        rope_parameters: dict | None = None,
        rope_scaling: dict | None = None,
        rope_theta: float = 10_000.0,
        **kwargs,
    ) -> None:
        kwargs.pop("model_type", None)
        super().__init__(
            deepstack_visual_indexes=list(deepstack_visual_indexes or []), **kwargs
        )
        # Older Transformers releases cannot standardize axial vision RoPE.
        rope = dict(rope_scaling or rope_parameters or {})
        rope_type = rope.get("rope_type", rope.get("type", "default"))
        rope["rope_type"] = (
            self.default_rope_type if rope_type == "default" else rope_type
        )
        rope.setdefault("rope_theta", rope_theta)
        self.rope_parameters = rope


class Qwen4MoeConfig(Qwen4ExpConfig):
    model_type = "qwen4_moe"
    sub_configs = {
        "vision_config": Qwen4MoeVisionConfig,
        "text_config": Qwen4MoeTextConfig,
    }

    def __init__(self, text_config=None, vision_config=None, **kwargs) -> None:
        if isinstance(text_config, dict) and "split_ngram_parts" in kwargs:
            text_config = {
                "split_ngram_parts": kwargs["split_ngram_parts"],
                **text_config,
            }
        super().__init__(text_config=text_config, vision_config=vision_config, **kwargs)


QWEN4_MOE_CONFIGS: dict[str, type[PretrainedConfig]] = {
    Qwen4MoeConfig.model_type: Qwen4MoeConfig,
    Qwen4MoeTextConfig.model_type: Qwen4MoeTextConfig,
}

QWEN4_MOE_ARCHITECTURE_CONFIGS: dict[str, type[PretrainedConfig]] = {
    "Qwen4MoeForConditionalGeneration": Qwen4MoeConfig,
    "Qwen4MoeForCausalLM": Qwen4MoeTextConfig,
}


def qwen4_moe_runtime_config(
    config: PretrainedConfig, raw_config: dict
) -> PretrainedConfig:
    """Keep parsed Hugging Face values and add TokenSpeed's runtime properties."""
    config_class = QWEN4_MOE_CONFIGS.get(
        raw_config.get("model_type", config.model_type)
    )
    if config_class is None or isinstance(config, config_class):
        return config

    values = raw_config | config.to_dict()
    if config_class is Qwen4MoeConfig:
        # Preserve checkpoint-only fields such as PLE storage and quantization.
        for name in ("text_config", "vision_config"):
            values[name] = (raw_config.get(name) or {}) | (values.get(name) or {})
        # A native parser may supply a nested default for this legacy field.
        if "split_ngram_parts" in raw_config and "split_ngram_parts" not in (
            raw_config.get("text_config") or {}
        ):
            values["text_config"]["split_ngram_parts"] = raw_config["split_ngram_parts"]
    return config_class.from_dict(values)


def ple_offload_enabled(server_args: ServerArgs) -> bool:
    """Whether the served model keeps its PLE tables in pinned Host memory,
    which each rank pins whole while it builds the model
    (``materialize_ngram_table_on_host``).

    The checkpoint's config and ``--hf-overrides`` can each set
    ``ple_offload_embedding``; without either it is on only on NVIDIA
    (``Qwen4ExpTextConfig``). So this loads the config as the ranks do
    (``get_config``), which reads the checkpoint's metadata.

    Args:
        server_args: The launch arguments, with ``--model`` a local directory
            or a hub id the ranks would load as is.

    Returns:
        True when the model's text config is a Qwen4-Exp one that offloads
        its PLE tables.
    """
    # Imported here: hf_transformers_utils imports this module.
    from tokenspeed.runtime.utils.hf_transformers_utils import (
        get_config,
        get_hf_text_config,
    )

    text_config = get_hf_text_config(
        get_config(
            server_args.model,
            trust_remote_code=server_args.trust_remote_code,
            revision=server_args.revision,
            # `null` overrides nothing, as for the ranks.
            model_override_args=json.loads(server_args.hf_overrides),
            download_dir=server_args.download_dir,
        )
    )
    return isinstance(text_config, Qwen4ExpTextConfig) and bool(
        text_config.ple_offload_embedding
    )


__all__ = [
    "Qwen4ExpConfig",
    "Qwen4ExpTextConfig",
    "Qwen4ExpVisionConfig",
    "Qwen4MoeConfig",
    "Qwen4MoeTextConfig",
    "Qwen4MoeVisionConfig",
]
