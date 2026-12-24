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

"""Configuration for the Muse Glimmer language model."""

from __future__ import annotations

from typing import Any

from transformers.configuration_utils import PretrainedConfig

from tokenspeed.runtime.configs.attention import balanced_sliding_cache_groups

FULL_ATTENTION = "full_attention"
SLIDING_ATTENTION = "sliding_attention"


class MuseGlimmerConfig(PretrainedConfig):
    """Decoder settings of a Muse Glimmer checkpoint, read from its ``text_config``.

    Attributes:
        layer_types: ``sliding_attention`` or ``full_attention`` per layer. Only
            sliding layers rotate their queries and keys.
        sliding_window: Tokens a sliding layer sees, including the current one.
        cache_layer_types: Cache group of each layer. Sliding layers are split
            into groups the size of the full-attention group.
        rms_norm_eps: Epsilon of the embedding, pre-sublayer, QK and final norms.
        post_norm_eps: Epsilon of the norms on each sublayer's output.
        qk_scale_factor: Multiplier of the normalized queries.
        output_multiplier: Multiplier of the logits before their soft cap.
        final_logit_softcapping: ``c`` of the soft cap ``c * tanh(logits / c)``.
    """

    model_type = "muse_glimmer"
    has_no_defaults_at_init = True

    def __init__(self, text_config: dict[str, Any], **kwargs: Any) -> None:
        text = dict(text_config)
        self.vocab_size = int(text["vocab_size"])
        self.hidden_size = int(text["hidden_size"])
        self.intermediate_size = int(text["intermediate_size"])
        self.head_dim = int(text["head_dim"])
        self.num_attention_heads = int(text["num_attention_heads"])
        self.num_key_value_heads = int(text["num_key_value_heads"])
        self.num_hidden_layers = int(text["num_hidden_layers"])
        self.max_position_embeddings = int(text["max_position_embeddings"])
        self.rms_norm_eps = float(text["rms_norm_eps"])
        self.post_norm_eps = float(text["post_norm_eps"])
        self.qk_scale_factor = float(text["qk_scale_factor"])
        self.output_multiplier = float(text["output_multiplier"])
        self.final_logit_softcapping = float(text["final_logit_softcapping"])
        self.hidden_act = text["hidden_activation"]
        self.rope_theta = float(text["rope_parameters"]["rope_theta"])
        self.sliding_window = int(text["sliding_window"])
        self.layer_types = list(text["layer_types"])

        if text["rope_parameters"]["rope_type"] != "default":
            raise ValueError("Muse Glimmer requires unscaled RoPE")
        if text["attention_bias"] or text["tie_word_embeddings"]:
            raise ValueError(
                "Muse Glimmer has no attention bias and an LM head of its own"
            )
        if self.sliding_window <= 0:
            raise ValueError("sliding_window must be positive")
        layer_rope_theta = [float(theta) for theta in text["layer_rope_theta"]]
        if not (
            len(self.layer_types) == len(layer_rope_theta) == self.num_hidden_layers
        ):
            raise ValueError(
                "layer_types and layer_rope_theta must cover every decoder layer"
            )
        expected_theta = {SLIDING_ATTENTION: self.rope_theta, FULL_ATTENTION: 0.0}
        for layer_id, (layer_type, theta) in enumerate(
            zip(self.layer_types, layer_rope_theta)
        ):
            if layer_type not in expected_theta:
                raise ValueError(f"layer {layer_id} has unknown type {layer_type!r}")
            if theta != expected_theta[layer_type]:
                raise ValueError(
                    f"layer {layer_id} is {layer_type} with RoPE base {theta}, "
                    f"expected {expected_theta[layer_type]}"
                )
        self.cache_layer_types = balanced_sliding_cache_groups(self.layer_types)

        kwargs["architectures"] = ["MuseGlimmerForConditionalGeneration"]
        kwargs["tie_word_embeddings"] = False
        for token in ("bos_token_id", "eos_token_id", "pad_token_id"):
            kwargs.setdefault(token, text[token])
        super().__init__(**kwargs)

    def is_sliding(self, layer_id: int) -> bool:
        """Whether layer ``layer_id`` attends over the sliding window, with RoPE."""
        return self.layer_types[layer_id] == SLIDING_ATTENTION


__all__ = ["FULL_ATTENTION", "SLIDING_ATTENTION", "MuseGlimmerConfig"]
