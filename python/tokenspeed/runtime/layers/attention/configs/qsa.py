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

"""Weight-free QSA index geometry for cache and decode-graph planning."""

from dataclasses import dataclass

from tokenspeed.runtime.layers.attention.configs.base import AttnComponentSpec


@dataclass(kw_only=True)
class QSAConfig(AttnComponentSpec):
    index_n_heads: int
    index_head_dim: int
    block_topk: int
    compressed_page_size: int
    backend: str

    @classmethod
    def generate(cls, server_args, model_config, is_draft: bool = False):
        del is_draft
        hf_config = model_config.hf_config
        config = getattr(hf_config, "text_config", hf_config)
        if getattr(config, "indexer_n_heads", None) is None:
            return None
        ratio = int(config.indexer_compress_ratio)
        budget = int(config.indexer_budget)
        if ratio <= 0 or budget <= 0 or budget % ratio:
            raise ValueError(
                "QSA index budget must be a positive multiple of its ratio"
            )
        return cls(
            index_n_heads=int(config.indexer_n_heads),
            index_head_dim=int(config.indexer_head_dim),
            block_topk=budget // ratio,
            compressed_page_size=64,
            backend=server_args.qsa_backend,
        )
