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

"""The fused all-reduce + norm across layers whose MLP layouts differ.

With attention TP equal to dense TP but not to the MoE TP x EP group, dense
layers all-reduce and MoE layers reduce-scatter. A dense layer that leaves its
MLP all-reduce to the next layer's input norm must have it done there even
when that layer is MoE, and a MoE layer's reduce-scattered rows must not be
all-reduced by the next dense layer's input norm.
"""

import os
import sys

import pytest
import torch

_TEST_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _TEST_DIR)  # ``ci_system``
sys.path.insert(0, os.path.dirname(_TEST_DIR))  # ``test.runtime.*``
from test.runtime.rank_workers_test_utils import RankWorkers  # noqa: E402

from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-2gpu", exclusive_group="process-groups")

WORLD = 2
HIDDEN = 1024


def _rms(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * weight


def _reference(x, attn, mlp, norm_weights):
    """The stack on one rank in fp32 with the whole weights."""
    hidden, residual = x.float(), None
    for layer in range(len(attn)):
        w_in, w_post = norm_weights[2 * layer], norm_weights[2 * layer + 1]
        residual = hidden if residual is None else hidden + residual
        hidden = _rms(residual, w_in.float()) @ attn[layer].float().sum(0)
        residual = hidden + residual
        hidden = _rms(residual, w_post.float()) @ mlp[layer].float().sum(0)
    return _rms(hidden + residual, norm_weights[-1].float())


def _forward(rank, mapping, layers, x, attn, mlp, norm_weights, fusion):
    """This rank's pass of the layer stack, returning the final-norm hidden states.

    ``layers`` gives each layer's ``is_moe``: a dense MLP multiplies this rank's
    partial weight, as the attention output projection does, and a MoE MLP the
    whole weight, so a dense-to-MoE or MoE-to-dense boundary changes the layout
    of the producer whose all-reduce the next input norm completes. ``fusion``
    sets ``enable_allreduce_fusion`` for the whole pass.
    """
    from tokenspeed.runtime.distributed.comm_manager import CommManager
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.layernorm import RMSNorm
    from tokenspeed.runtime.utils.env import global_server_args_dict

    global_server_args_dict["enable_allreduce_fusion"] = fusion
    norms = []
    for weight in norm_weights:
        norm = RMSNorm(HIDDEN).to(device=x.device, dtype=x.dtype)
        norm.weight.data.copy_(weight)
        norms.append(norm)
    managers = [
        CommManager(
            mapping=mapping,
            layer_id=layer,
            is_moe=is_moe,
            prev_is_moe=layer > 0 and layers[layer - 1],
            dense_batch_invariant=False,
            input_layernorm=norms[2 * layer],
            post_attn_layernorm=norms[2 * layer + 1],
            query_sharded=False,
        )
        for layer, is_moe in enumerate(layers)
    ]
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=1,
        num_extends=1,
        input_num_tokens=x.shape[0],
        forward_mode=ForwardMode.EXTEND,
        output_layout=None,
    )
    hidden, residual = x.clone(), None
    for layer, manager in enumerate(managers):
        hidden, residual = manager.input_reduce_norm(hidden, residual)
        hidden = manager.pre_attn_comm(hidden, ctx)
        # Row-parallel output projection: this rank's partial sum.
        hidden = hidden @ attn[layer][rank]
        hidden, residual = manager.post_attn_reduce_norm(hidden, residual, ctx)
        hidden = manager.pre_mlp_comm(hidden, ctx)
        # The MoE group is one rank wide (whole weight); dense TP is a partial.
        if manager.is_moe:
            weight = mlp[layer].float().sum(0).to(hidden.dtype)
        else:
            weight = mlp[layer][rank]
        hidden = hidden @ weight
        hidden, residual = manager.post_mlp_fused(hidden, residual, ctx)
    hidden, _ = managers[-1].final_norm(hidden, residual, ctx, norms[-1])
    return hidden


def _setup(rank, world_size, rendezvous):
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager as pg_manager,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    torch.cuda.set_device(rank)
    # Attention and dense TP span both ranks; the MoE runs whole on each.
    mapping = Mapping(
        rank=rank,
        world_size=world_size,
        attn_tp_size=world_size,
        dense_tp_size=world_size,
        moe_tp_size=1,
        moe_ep_size=1,
    )
    pg_manager.init_distributed(
        mapping=mapping, distributed_init_method=rendezvous, backend="nccl"
    )
    pg_manager.init_process_group(mapping.attn.tp_group)
    global_server_args_dict.update(
        chunked_prefill_size=1024,
        max_prefill_tokens=1024,
        max_model_len=4096,
        force_deterministic_rsag=True,
        mapping=mapping,
        layer_boundary_norm="fused",
        moe_combine_order="rank",
        comm_fusion_max_num_tokens=1024,
    )


@pytest.fixture(scope="module")
def ranks(tmp_path_factory):
    workers = RankWorkers(_setup, tmp_path_factory.mktemp("ranks"), timeout_s=600)
    yield workers
    workers.close()


def _case(rank, layers, num_tokens):
    """Run ``layers`` over ``num_tokens`` in both fusion modes on every rank.

    Each rank builds the same random inputs, runs the stack unfused and fused,
    and compares both results with the single-rank fp32 reference.
    """
    from tokenspeed.runtime.utils.env import global_server_args_dict

    mapping = global_server_args_dict["mapping"]
    device = torch.device("cuda", rank)
    generator = torch.Generator(device=device).manual_seed(0)
    scale = HIDDEN**-0.5

    def randn(*shape, std=1.0, mean=0.0):
        values = torch.randn(*shape, generator=generator, device=device)
        return (mean + std * values).to(torch.bfloat16)

    x = randn(num_tokens, HIDDEN)
    attn = [randn(WORLD, HIDDEN, HIDDEN, std=scale) for _ in layers]
    mlp = [randn(WORLD, HIDDEN, HIDDEN, std=scale) for _ in layers]
    norm_weights = [
        randn(HIDDEN, std=0.1, mean=1.0) for _ in range(2 * len(layers) + 1)
    ]

    expected = _reference(x, attn, mlp, norm_weights)
    for fusion in (False, True):
        out = _forward(rank, mapping, layers, x, attn, mlp, norm_weights, fusion)
        torch.testing.assert_close(
            out.float(),
            expected,
            atol=5e-2,
            rtol=5e-2,
            msg=lambda detail, fusion=fusion: f"fusion={fusion}: {detail}",
        )


# is_moe of each layer.
@pytest.mark.parametrize(
    "layers",
    [(False, True), (True, False)],
    ids=["dense_to_moe", "moe_to_dense"],
)
@pytest.mark.parametrize("num_tokens", [6, 5, 1])
def test_fused_boundary_follows_the_producer_layout(ranks, layers, num_tokens):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"needs {WORLD} GPUs")
    ranks.run(WORLD, _case, layers, num_tokens)
