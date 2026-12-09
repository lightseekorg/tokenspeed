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

"""Amazon Ergo checkpoint configuration and cache geometry."""

from transformers import PretrainedConfig

from tokenspeed.runtime.configs.attention import balanced_sliding_cache_groups


class ErgoConfig(PretrainedConfig):
    model_type = "ergo"
    has_no_defaults_at_init = True

    def __init__(
        self,
        *,
        num_hidden_layers: int,
        global_attention_every_n_layers: int,
        local_attention_window: int,
        rope_theta: float,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if global_attention_every_n_layers < 1 or local_attention_window < 1:
            raise ValueError("Ergo attention interval and window must be positive")
        self.num_hidden_layers = num_hidden_layers
        self.global_attention_every_n_layers = global_attention_every_n_layers
        self.local_attention_window = local_attention_window
        self.rope_theta = rope_theta

    @property
    def sliding_window(self) -> int:
        return self.local_attention_window

    @property
    def layer_types(self) -> list[str]:
        return [
            (
                "full_attention"
                if (i + 1) % self.global_attention_every_n_layers == 0
                else "sliding_attention"
            )
            for i in range(self.num_hidden_layers)
        ]

    @property
    def cache_layer_types(self) -> list[str]:
        return balanced_sliding_cache_groups(self.layer_types)
