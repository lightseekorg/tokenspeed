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

"""Inkling MTP draft text-config derivation.

Checkpoints since 4d71c3ea mix SWA and full-attention MTP depths
(``mtp_config.local_layer_ids``); ``inkling_mtp_text_config`` turns the base
text config into the draft worker's depth config: depth-local ids become the
``local_layer_ids`` that drive attention geometry and cache-group labels,
and depths beyond ``--speculative-num-steps`` are pruned (an MTP chain only
runs depths 0..steps-1).
"""

import os
import sys

import pytest

from tokenspeed.runtime.configs.inkling_config import inkling_mtp_text_config
from tokenspeed.runtime.layers.attention.kv_cache.recipes.inkling import (
    inkling_layer_kv_head_counts,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test.runtime.models.inkling_fixtures import load_inkling_config

from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")


def _mm_config(mtp_config):
    """The released config re-parsed with the test's own ``mtp_config`` (the
    same validation/parse path ``InklingMMConfig.__init__`` runs)."""
    from tokenspeed.runtime.configs.inkling_config import InklingMMConfig

    base = load_inkling_config().to_dict()
    base["mtp_config"] = mtp_config
    return InklingMMConfig(
        **{k: v for k, v in base.items() if k not in ("model_type", "architectures")}
    )


class _ModelConfigOver:
    """The two-level shape inkling_layer_kv_head_counts reads: a model config
    whose hf_config resolves to this text config."""

    def __init__(self, text_config):
        self._text = text_config
        self.hf_config = self

    def get_text_config(self):
        return self._text


class TestInklingMTPTextConfig:
    def test_mtp_local_ids_parsed_from_mtp_config(self):
        cfg = _mm_config(
            {"num_nextn_predict_layers": 8, "local_layer_ids": [0, 2, 4, 5, 6, 7]}
        )
        assert (cfg.get_text_config().mtp_local_layer_ids) == ([0, 2, 4, 5, 6, 7])

    def test_depth_config_prunes_to_steps_and_keeps_local_ids(self):
        text = _mm_config(
            {"num_nextn_predict_layers": 8, "local_layer_ids": [0, 2, 4, 5, 6, 7]}
        ).get_text_config()
        cfg = inkling_mtp_text_config(text, num_steps=3)
        assert (cfg.num_hidden_layers) == (3)
        assert (cfg.num_nextn_predict_layers) == (3)
        assert (cfg.local_layer_ids) == ([0, 2])
        assert (cfg.dense_mlp_idx) == (3)
        # Depth 1 is full attention at the ckpt head count; depths 0/2 are
        # SWA at the swa count -- the target model's byte-uniform pairing.
        assert (list(inkling_layer_kv_head_counts(_ModelConfigOver(cfg)))) == (
            [
                cfg.swa_num_key_value_heads,
                cfg.ckpt_num_key_value_heads,
                cfg.swa_num_key_value_heads,
            ]
        )
        # Every depth gets its own cache group so the shared slab has
        # no dead rows (1 full + 2 sliding sub-groups of one layer each).
        assert (cfg.cache_layer_types) == (
            ["sliding_attention_0", "full_attention", "sliding_attention_1"]
        )
        # The base config is untouched (deepcopy).
        assert (text.num_hidden_layers) == (
            load_inkling_config().get_text_config().num_hidden_layers
        )

    def test_depth_config_idempotent(self):
        text = _mm_config(
            {"num_nextn_predict_layers": 8, "local_layer_ids": [0, 2]}
        ).get_text_config()
        cfg = inkling_mtp_text_config(text, num_steps=3)
        assert (inkling_mtp_text_config(cfg)) is (cfg)
        assert (inkling_mtp_text_config(cfg, num_steps=1)) is (cfg)

    def test_no_steps_keeps_all_depths(self):
        text = _mm_config(
            {"num_nextn_predict_layers": 4, "local_layer_ids": []}
        ).get_text_config()
        cfg = inkling_mtp_text_config(text)
        assert (cfg.num_hidden_layers) == (4)
        assert (cfg.local_layer_ids) == ([])
        assert (cfg.cache_layer_types) == (["full_attention"] * 4)

    def test_steps_beyond_depths_keeps_all_depths(self):
        # The registry raises for steps > depths; the config transform must
        # not mask that by growing the depth count.
        text = _mm_config(
            {"num_nextn_predict_layers": 4, "local_layer_ids": []}
        ).get_text_config()
        cfg = inkling_mtp_text_config(text, num_steps=9)
        assert (cfg.num_hidden_layers) == (4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
