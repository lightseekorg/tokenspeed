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

from dataclasses import dataclass

from tokenspeed_kernel.ops.attention.dsa import dsa_topk_tie_order_features

from tokenspeed.runtime.configs.glm_dsa import glm_dsa_skip_indexer_topk
from tokenspeed.runtime.layers.attention.configs.dsa import DSAConfig


@dataclass(kw_only=True)
class GlmLoopDSAConfig(DSAConfig):
    """DSA in GLM-5.4's tie order. The MTP draft, which has no window layers,
    uses it as it is."""

    @classmethod
    def _spec_kwargs(cls, server_args, model_config, is_draft: bool) -> dict:
        text = model_config.hf_text_config
        index_layer_ids = None
        if not is_draft:
            index_layer_ids = frozenset(
                layer_id
                for layer_id in range(text.num_hidden_layers)
                if not glm_dsa_skip_indexer_topk(text, layer_id)
            )
        return dict(
            **super()._spec_kwargs(server_args, model_config, is_draft),
            indexer_topk_features=dsa_topk_tie_order_features(),
            index_layer_ids=index_layer_ids,
        )


@dataclass(kw_only=True)
class GlmLoopAttentionConfig(GlmLoopDSAConfig):
    @classmethod
    def _spec_kwargs(cls, server_args, model_config, is_draft: bool) -> dict:
        return dict(
            **super()._spec_kwargs(server_args, model_config, is_draft),
            sliding_window_tokens=model_config.hf_text_config.loop_swa_window,
        )
