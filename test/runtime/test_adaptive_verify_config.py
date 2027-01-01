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

"""CPU startup regressions use the real executor factory and runner constructor."""

from dataclasses import dataclass, field
from test.ci_system.ci_register import register_cuda_ci
from test.runtime.cache_pool_test_utils import make_mha_pool_for_groups

import pytest
import torch
from transformers import PretrainedConfig

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.forward_step import ForwardStepRunner
from tokenspeed.runtime.execution.model_executor import ModelExecutorConfig
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec
from tokenspeed.runtime.utils.server_args import ServerArgs

register_cuda_ci(est_time=5, suite="runtime-1gpu")


@dataclass
class ModelWeightsConfig:
    # Local metadata stands in for a checkpoint; no download or weights needed.
    hf_text_config: PretrainedConfig = field(
        default_factory=lambda: PretrainedConfig(max_position_embeddings=64)
    )
    context_len: int = 64
    vocab_size: int = 32
    input_vocab_size: int = 32


def executor_config(adaptive):
    args = ServerArgs(
        model="unused",
        device="cpu",
        grammar_backend="none",
        disable_prefill_graph=True,
        max_num_seqs=2,
        cudagraph_capture_sizes=[1, 2],
        max_cudagraph_capture_size=2,
    )
    # Test scalar transport independently of adaptive model admission.
    args.mapping = Mapping(rank=0, world_size=1)
    args.enable_adaptive_verify = adaptive
    args.numerics = "consistent"
    return ModelExecutorConfig.from_server_args(
        args,
        ModelWeightsConfig(),
        torch.nn.Module(),
        max_req_pool_size=3,
        gpu_id=0,
        global_rank=0,
        prefix_granularity=4,
    )


@pytest.mark.parametrize("adaptive", [False, True])
def test_executor_factory_preserves_adaptive_verify(adaptive):
    config = executor_config(adaptive)
    assert config.enable_adaptive_verify is adaptive


@pytest.mark.parametrize(
    "algorithm,adaptive,numerics,backend",
    [
        ("DFLASH", True, "auto", "flashinfer"),
        ("DFLASH", True, "auto", "triton"),
        ("DFLASH", True, "auto", "deepinfer"),
        ("DFLASH", False, "rl-bitwise", "deepinfer"),
        ("DSPARK", True, "rl-bitwise", "greedy"),
    ],
)
def test_verify_supported_modes(algorithm, adaptive, numerics, backend):
    args = ServerArgs(
        model="unused",
        device="cuda",
        speculative_algorithm=algorithm,
        speculative_draft_model_path="draft",
        sampling_backend=backend,
        disable_prefill_graph=True,
        enable_adaptive_verify=adaptive,
        numerics=numerics,
    )
    assert args.enable_adaptive_verify is adaptive
    assert args.sampling_backend == backend


def test_adaptive_dflash_rejects_bitwise_sampling():
    with pytest.raises(ValueError, match="adaptive DFlash.*--numerics rl-bitwise"):
        ServerArgs(
            model="unused",
            device="cuda",
            speculative_algorithm="DFLASH",
            speculative_draft_model_path="draft",
            sampling_backend="deepinfer",
            disable_prefill_graph=True,
            enable_adaptive_verify=True,
            numerics="rl-bitwise",
        )


@pytest.mark.parametrize("backend", ["greedy", "sonic"])
def test_non_packed_dflash_backends_rejected(backend):
    with pytest.raises(ValueError, match="adaptive DFlash.*packed-capable"):
        ServerArgs(
            model="unused",
            device="cuda",
            speculative_algorithm="DFLASH",
            speculative_draft_model_path="draft",
            sampling_backend=backend,
            enable_adaptive_verify=True,
        )


class WeightlessAttention:
    def init_cuda_graph_state(self, max_bs, **kwargs):
        pass


def test_dense_runner_initializes_from_real_executor_config(monkeypatch):
    monkeypatch.delenv("TOKENSPEED_DRAFT_GRAPH_OVERLAP", raising=False)
    config = executor_config(False)
    pool = make_mha_pool_for_groups(
        (
            CacheGroupSpec(
                "history",
                "full_history",
                rows_per_page=4,
                entry_stride_tokens=1,
                replayable=False,
            ),
        ),
        device="cpu",
    )
    runner = ForwardStepRunner(
        forward_func=lambda *args, **kwargs: None,
        attn_backend=WeightlessAttention(),
        token_to_kv_pool=pool,
        input_buffers=None,
        config=config,
        drafter=None,
    )
    assert runner.config is config
    assert runner.drafter is None and runner._expert_load_rows is None
    assert runner.max_tokens_per_req == 1
