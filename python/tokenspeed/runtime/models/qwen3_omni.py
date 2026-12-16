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

"""Inference-only Qwen3-Omni thinker (text output only).

The thinker composes TokenSpeed's shared Qwen3 MoE language model, Qwen3 vision
tower, and Qwen3-Omni audio tower. Talker/Code2Wav weights are deliberately
ignored: this entry point implements ``return_audio=False`` and independent
image/audio/video inputs (``use_audio_in_video=False``).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

import torch
from typing_extensions import override

from tokenspeed.runtime.configs.qwen3_vision_config import Qwen3VLVisionConfig
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.models.qwen3_audio import Qwen3AudioEncoder
from tokenspeed.runtime.models.qwen3_moe import Qwen3MoeForCausalLM
from tokenspeed.runtime.models.qwen3_vision import Qwen3VLMoeVisionModel
from tokenspeed.runtime.multimodal.embedder import (
    EncoderSpec,
    MultimodalEmbedder,
)
from tokenspeed.runtime.multimodal.inputs import Modality


def _get_thinker_config(config):
    return getattr(config, "thinker_config", config)


def _ensure_layer_types(text_config) -> None:
    """Give the thinker text config the ``layer_types`` the Qwen3 attention reads.

    ``Qwen3OmniMoeTextConfig`` declares none; derive them as ``Qwen3Config``
    does, with sliding attention only where ``use_sliding_window`` enables it.
    """
    if getattr(text_config, "layer_types", None) is not None:
        return
    sliding = getattr(text_config, "use_sliding_window", False) and (
        getattr(text_config, "sliding_window", None) is not None
    )
    max_window_layers = getattr(text_config, "max_window_layers", 0)
    text_config.layer_types = [
        "sliding_attention" if sliding and i >= max_window_layers else "full_attention"
        for i in range(text_config.num_hidden_layers)
    ]


def _shared_vision_config(vision_config) -> Qwen3VLVisionConfig:
    if not getattr(vision_config, "apply_vit_abs_pos_embed", True):
        raise ValueError("Qwen3-Omni without absolute vision positions is unsupported")
    values = (
        vision_config.to_dict()
        if hasattr(vision_config, "to_dict")
        else dict(vars(vision_config))
    )
    patch_size = int(values.get("patch_size", 16))
    image_size = values.get("image_size")
    if image_size is not None:
        image_size = int(image_size)
        if image_size % patch_size:
            raise ValueError("Qwen3-Omni image_size must be divisible by patch_size")
        expected_positions = (image_size // patch_size) ** 2
        configured_positions = values.get("num_position_embeddings")
        if (
            configured_positions is not None
            and int(configured_positions) != expected_positions
        ):
            raise ValueError(
                "Qwen3-Omni image_size/patch_size disagrees with "
                "num_position_embeddings"
            )
        values["num_position_embeddings"] = expected_positions
    values["deepstack_visual_indexes"] = (
        values.get("deepstack_visual_indexes", [8, 16, 24]) or []
    )
    return Qwen3VLVisionConfig(**values)


class Qwen3OmniMoeForConditionalGeneration(Qwen3MoeForCausalLM):
    """Qwen3-Omni thinker for text-only generation."""

    def __init__(
        self,
        config,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        is_multimodal_active: bool = True,
        mm_attention_backend: str | None = None,
    ) -> None:
        self.omni_config = config
        self.thinker_config = _get_thinker_config(config)
        text_config = self.thinker_config.text_config
        _ensure_layer_types(text_config)
        super().__init__(config=text_config, mapping=mapping, quant_config=quant_config)

        self.is_multimodal_active = is_multimodal_active
        self.multimodal_embedder = (
            MultimodalEmbedder(encoder_mapping=mapping.vision)
            if is_multimodal_active
            else None
        )
        if not is_multimodal_active:
            self.visual = None
            self.audio_tower = None
            self.deepstack_visual_indexes = []
            self.num_deepstack_embeddings = 0
            self.image_encoder = None
            self.video_encoder = None
            self.audio_encoder = None
            return

        vision_config = _shared_vision_config(self.thinker_config.vision_config)
        if vision_config.out_hidden_size != text_config.hidden_size:
            raise ValueError(
                "Qwen3-Omni vision output size must match text hidden size"
            )
        if self.thinker_config.audio_config.output_dim != text_config.hidden_size:
            raise ValueError("Qwen3-Omni audio output size must match text hidden size")

        self.visual = Qwen3VLMoeVisionModel(
            vision_config,
            mapping=mapping,
            quant_config=None,
            norm_eps=getattr(text_config, "rms_norm_eps", 1e-6),
            prefix="visual",
            mm_attention_backend=mm_attention_backend,
        )
        self.audio_tower = Qwen3AudioEncoder(
            self.thinker_config.audio_config,
            mapping=mapping,
            quant_config=None,
            prefix="audio_tower",
            mm_attention_backend=mm_attention_backend,
        )
        self.deepstack_visual_indexes = self.visual.deepstack_visual_indexes
        self.num_deepstack_embeddings = len(self.deepstack_visual_indexes)

        # Encoder callables can be replaced by CUDA graph wrappers at runtime.
        self.image_encoder = self.visual.encode
        self.video_encoder = self.visual.encode
        self.audio_encoder = self.audio_tower.encode

    def separate_deepstack_embeds(
        self, embedding: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        expected_parts = 1 + self.num_deepstack_embeddings
        if embedding.shape[-1] != self.config.hidden_size * expected_parts:
            raise ValueError(
                f"vision embedding width {embedding.shape[-1]} does not match "
                f"{expected_parts} x text hidden size {self.config.hidden_size}"
            )
        split = self.config.hidden_size
        return embedding[:, :split], embedding[:, split:]

    def get_multimodal_encoder_specs(self) -> dict[Modality, EncoderSpec]:
        specs = {}
        if self.visual is not None:
            specs[Modality.IMAGE] = EncoderSpec(
                self.image_encoder,
                deepstack=True,
                make_warmup_items=self.visual.make_image_warmup_items,
            )
            specs[Modality.VIDEO] = EncoderSpec(
                self.video_encoder,
                deepstack=True,
                make_warmup_items=self.visual.make_video_warmup_items,
            )
        if self.audio_tower is not None:
            specs[Modality.AUDIO] = EncoderSpec(
                self.audio_encoder,
                make_warmup_items=self.audio_tower.make_warmup_items,
            )
        return specs

    def make_encoder_cudagraph_wrappers(self, mapping: Mapping) -> dict:
        shared = self.visual.make_encoder_cudagraph_wrapper(mapping)
        return {"image_encoder": shared, "video_encoder": shared}

    @override
    def prepare_model_kwargs(
        self, ctx: ForwardContext, input_ids: torch.Tensor, kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        model_kwargs = super().prepare_model_kwargs(ctx, input_ids, kwargs)
        multimodal_context = kwargs.get("multimodal_context")
        if (
            not self.is_multimodal_active
            and multimodal_context is not None
            and multimodal_context.has_extend_inputs()
        ):
            raise RuntimeError(
                "Qwen3-Omni received multimodal inputs while its encoders are disabled"
            )
        if (
            multimodal_context is None
            or not multimodal_context.has_extend_inputs()
            or ctx.forward_mode.is_decode_or_idle()
        ):
            return model_kwargs
        input_embeds, embed_kwargs = self.multimodal_embedder.apply(
            input_ids=input_ids,
            text_embedding=self.model.embed_tokens,
            ctx=multimodal_context,
            encoders=self.get_multimodal_encoder_specs(),
            multimodal_model=self,
        )
        return {**model_kwargs, **embed_kwargs, "input_embeds": input_embeds}

    @staticmethod
    def _map_visual_weight(name: str) -> str:
        name = name.replace("attn.qkv.", "attn.qkv_proj.")
        name = name.replace("merger_list.", "deepstack_merger_list.")
        name = name.replace(".ln_q.", ".norm.")
        name = name.replace(".mlp.0.", ".linear_fc1.")
        name = name.replace(".mlp.2.", ".linear_fc2.")
        return name

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]], **kwargs: Any
    ) -> set[str]:
        return super().load_weights(self._rename_checkpoint_weights(weights), **kwargs)

    def _rename_checkpoint_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterator[tuple[str, torch.Tensor]]:
        for name, loaded_weight in weights:
            if name.startswith(("talker.", "code2wav.")):
                continue
            name = name.removeprefix("thinker.")
            if name.startswith("visual."):
                if not self.is_multimodal_active:
                    continue
                name = self._map_visual_weight(name)
            elif name.startswith("audio_tower."):
                if not self.is_multimodal_active:
                    continue
                name = name.replace("self_attn.out_proj.", "self_attn.proj.")
            yield name, loaded_weight


EntryClass = [Qwen3OmniMoeForConditionalGeneration]
