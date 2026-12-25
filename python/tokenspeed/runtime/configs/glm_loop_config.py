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

from transformers import PretrainedConfig

from tokenspeed.runtime.configs.glm53_flash_config import Glm53FlashVisionConfig


class GlmLoopConfig(PretrainedConfig):
    model_type = "glm_loop"

    def __init__(
        self,
        text_config: dict | None = None,
        vision_config: dict | None = None,
        **kwargs
    ) -> None:
        super().__init__(**kwargs)
        text = dict(text_config or {})
        if text:
            text["layer_types"] = ["full_attention"] * text["num_hidden_layers"]
            rope = dict(text["rope_parameters"])
            text["rope_parameters"] = rope
            text["rope_theta"] = rope["rope_theta"]
            text["moe_layer_freq"] = 1
        text.setdefault("decode_monokernel", False)
        self.text_config = PretrainedConfig(**text)
        self.vision_config = (
            Glm53FlashVisionConfig(**{"swiglu_limit": None, **vision_config})
            if vision_config is not None
            else None
        )

    @property
    def cache_layer_types(self) -> list[str]:
        text = self.text_config
        repeats = (text.loop_cycles - 1) * text.loop_layers
        return ["full_attention"] * text.num_hidden_layers + [
            "sliding_attention"
        ] * repeats
