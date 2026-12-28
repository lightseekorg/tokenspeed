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

"""GLM-5.3-Flash's KDA retained workspace: a decode role holds it from the
pool's bind, with or without speculative decoding."""

from __future__ import annotations

import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-1gpu")

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

from tokenspeed.runtime.configs.model_config import ModelConfig  # noqa: E402
from tokenspeed.runtime.execution.request_slots import (  # noqa: E402
    RequestSlotLayout,
)
from tokenspeed.runtime.layers.attention.registry import (  # noqa: E402
    create_attn_components,
)
from tokenspeed.runtime.utils.server_args import ServerArgs  # noqa: E402


def _checkpoint(path):
    """A GLM-5.3-Flash ``config.json`` of three KDA layers and one DSA layer
    (the released per-layer geometry)."""
    config = {
        "architectures": ["Glm53FlashForConditionalGeneration"],
        "model_type": "glm53_flash",
        "torch_dtype": "bfloat16",
        "text_config": {
            "model_type": "glm53_flash_text",
            "num_hidden_layers": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "deepseek_sparse_attention",
            ],
            "linear_attn_config": {
                "num_heads": 64,
                "head_dim": 128,
                "short_conv_kernel_size": 4,
                "gate_lower_bound": -5.0,
                "kda_layers": [0, 1, 2],
                "full_attn_layers": [3],
            },
        },
        "vision_config": {"model_type": "glm53_flash_vision"},
    }
    (path / "config.json").write_text(json.dumps(config))
    return path


def test_plain_decode_commits_from_the_bind(tmp_path) -> None:
    """Without speculative decoding every KDA decode round still verifies its
    one token and commits it: the decode role allocates the retained
    workspace when its pool binds, so the commit's startup warmup runs before
    any forward and leaves the cache as it was."""
    args = ServerArgs(
        model=str(_checkpoint(tmp_path)),
        device="cuda",
        dtype="bfloat16",
        world_size=1,
        max_model_len=256,
        max_num_seqs=2,
        chunked_prefill_size=256,
        kv_cache_dtype="fp8",
        language_model_only=True,
        speculative_algorithm=None,
    )
    args.mapping.rank = 0
    model = ModelConfig(
        model_path=args.model,
        context_length=args.max_model_len,
        model_override_args="{}",
        dtype=args.dtype,
        server_args=args,
    )
    build = create_attn_components(
        args,
        model,
        gpu_id=0,
        rank=0,
        gpu_memory=0,
        graph_reserve_bytes=0,
        post_profile_bytes=0,
        probe_batch_rows=None,
        profiled_cache_bytes=512 << 20,
        reuse_target_backend=None,
        reuse_draft_backend=None,
    )
    kda = build.attn_backend.linear_attn_backend
    assert kda.spec_num_tokens == 1
    # The executor's bindings: decode graph state, the request stop flags and
    # every row on the padding execution slot.
    kda.init_cuda_graph_state(kda.max_bs)
    kda.bind_request_stop_flags(
        torch.zeros(
            RequestSlotLayout(kda.max_bs).capacity, dtype=torch.bool, device="cuda"
        )
    )
    kda.bind_execution_slots(
        torch.full(
            (kda.max_bs,),
            RequestSlotLayout(kda.max_bs).padding,
            dtype=torch.int64,
            device="cuda",
        )
    )
    pool = build.token_to_kv_pool
    states = {
        layer_id: tuple(
            pool.get_component(layer_id, field).clone()
            for field in ("conv_state", "recurrent_state")
        )
        for layer_id in sorted(pool.state_group_by_layer)
    }

    kda.warmup_decode_kernels()
    torch.cuda.synchronize()

    for layer_id, (conv, recurrent) in states.items():
        assert torch.equal(pool.get_component(layer_id, "conv_state"), conv)
        assert torch.equal(pool.get_component(layer_id, "recurrent_state"), recurrent)
