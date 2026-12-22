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

"""Config-adaptation regressions for the Eagle3 MLA draft path.

Both cases were hit bringing up Kimi-K3 + EAGLE3 (an MLA draft against a
vocab-parallel target).
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.models import deepseek_v3 as dsv3


class TestDraftRopeScalingTest:
    """Only yarn-style rope_scaling may reach the draft layer's yarn path."""

    def test_normalized_plain_rope_is_dropped(self):
        normalized = {"rope_theta": 50000.0, "rope_type": "default"}
        assert (dsv3._draft_rope_scaling(normalized)) is None

    def test_yarn_configs_are_kept(self):
        for real in (
            {"rope_type": "yarn", "factor": 4.0},
            {"type": "deepseek_yarn", "factor": 40.0},
        ):
            assert (dsv3._draft_rope_scaling(real)) is (real)

    def test_unsupported_scaling_is_dropped_not_misrouted(self):
        # A factor-bearing non-yarn schema must not reach the yarn path.
        assert (
            dsv3._draft_rope_scaling({"rope_type": "linear", "factor": 4.0})
        ) is None
        assert (dsv3._draft_rope_scaling({"type": "dynamic", "alpha": 2.0})) is None

    def test_none_passthrough(self):
        assert (dsv3._draft_rope_scaling(None)) is None


class _Embed(torch.nn.Module):
    def __init__(self, rows):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(rows, 8))


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = _Embed(64)


class _Draft:
    class _Cfg:
        pass

    config = _Cfg()
    load_lm_head_from_target = False

    def __init__(self, embed_loaded: bool):
        self.model = _Model()
        self.lm_head = _Embed(64)
        self._embed_loaded_from_checkpoint = embed_loaded

    mark_embedding_initialized = (
        dsv3.Eagle3DeepseekV2ForCausalLM.mark_embedding_initialized
    )
    set_embed_and_head = dsv3.Eagle3DeepseekV2ForCausalLM.set_embed_and_head


class TestEmbedSharingTest:
    """The target's embedding may be a Kimi-K3-style TP shard while the
    draft's module is replicated; adopting the shard would read out of
    bounds, so sharing is skipped on mismatch."""

    def test_mismatched_shard_keeps_draft_embedding(self):
        draft = _Draft(embed_loaded=True)
        own = draft.model.embed_tokens.weight
        shard = torch.nn.Parameter(torch.ones(8, 8))  # 64/8 rows
        draft.set_embed_and_head(shard, None)
        assert (draft.model.embed_tokens.weight) is (own)

    def test_mismatch_without_draft_weights_fails_loudly(self):
        draft = _Draft(embed_loaded=False)
        shard = torch.nn.Parameter(torch.ones(8, 8))
        with pytest.raises((ValueError)):
            draft.set_embed_and_head(shard, None)

    def test_dummy_initialized_draft_keeps_its_embedding(self):
        draft = _Draft(embed_loaded=False)
        draft.mark_embedding_initialized()
        own = draft.model.embed_tokens.weight
        draft.set_embed_and_head(torch.nn.Parameter(torch.ones(8, 8)), None)
        assert (draft.model.embed_tokens.weight) is (own)

    def test_matching_shapes_share(self):
        draft = _Draft(embed_loaded=True)
        full = torch.nn.Parameter(torch.ones(64, 8))
        draft.set_embed_and_head(full, None)
        assert (draft.model.embed_tokens.weight) is (full)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
