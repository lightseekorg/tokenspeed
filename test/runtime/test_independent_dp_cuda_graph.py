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

"""Graph selection uses execution groups independently of DP routing identity."""

from dataclasses import dataclass, replace
from test.ci_system.ci_register import register_cuda_ci
from test.runtime.test_cudagraph_capture_sizes import _config

import pytest

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.engine.rust_host import dp_coordination_ranks
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.forward_step import ForwardStepRunner
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.execution.types import DpForwardMetadata

register_cuda_ci(est_time=5, suite="runtime-1gpu")


@dataclass(frozen=True)
class Arena:
    cache_group_specs: tuple = ()
    cache_group_page_counts: tuple = ()


@dataclass(frozen=True)
class Pool:
    arena: Arena = Arena()


class Backend:
    def init_cuda_graph_state(self, *args, **kwargs):
        # Model/cache/GPU resources are absent; graph selection and runner
        # construction use their actual implementations on CPU.
        pass


@dataclass(frozen=True)
class CapturedGraph:
    batch_size: int


def mapping(*, dp, ep, rank=0):
    return Mapping(
        rank=rank,
        world_size=dp,
        attn_tp_size=1,
        attn_dp_size=dp,
        dense_tp_size=1,
        moe_tp_size=1,
        moe_ep_size=ep,
    )


def runner_for(topology, *, disable_padding=False):
    config = replace(
        _config(
            [1, 2],
            max_num_seqs=2 * topology.attn.dp_size,
            max_capture=2,
            disable_padding=disable_padding,
        ),
        data_parallel_size=topology.attn.dp_size,
        world_size=topology.world_size,
        global_rank=topology.rank,
        decode_only_attention=True,
        requires_forward_coordination=topology.requires_forward_coordination,
    )
    runner = ForwardStepRunner(lambda *a, **kw: None, Backend(), Pool(), None, config)
    # Only the CUDA capture resources are represented by CPU stand-ins.
    runner.graphs.update({("default", n): CapturedGraph(n) for n in (1, 2)})
    return runner


def context(bs, *, metadata, required):
    ctx = ForwardContext(
        None,
        None,
        bs,
        0,
        bs,
        ForwardMode.DECODE,
        ForwardOutputLayout(0, 0, bs, 1),
    )
    ctx.apply_dp_metadata(metadata, required=required)
    return ctx


@pytest.mark.parametrize("dp,ep", [(1, 1), (2, 1), (2, 2)])
@pytest.mark.parametrize("disable_padding", [False, True])
@pytest.mark.parametrize("bs", [1, 2])
def test_real_runner_selects_graph_for_local_or_coordinated_decode(
    dp, ep, disable_padding, bs
):
    topology = mapping(dp=dp, ep=ep)
    ranks = dp_coordination_ranks(
        topology,
        requires_forward_coordination=topology.requires_forward_coordination,
        shared_l3=False,
    )
    metadata = (
        None
        if ranks is None
        else DpForwardMetadata.from_ranks(
            global_num_tokens=[bs, 0],
            global_batch_size=[bs, 0],
            global_num_extends=[0, 0],
            need_idle_forward=False,
        )
    )
    runner = runner_for(topology, disable_padding=disable_padding)
    ctx = context(
        bs, metadata=metadata, required=topology.requires_forward_coordination
    )
    assert runner.can_run(bs, ctx)
    assert runner.padded_bs(bs, ctx) == bs
    assert runner.max_decode_bs == 2


@pytest.mark.parametrize("rank", [0, 1])
def test_independent_workers_ignore_other_ranks_mixed_or_oversized_work(rank):
    topology = mapping(dp=2, ep=1, rank=rank)
    assert dp_coordination_ranks(
        topology, requires_forward_coordination=False, shared_l3=True
    ) == (0, 1)
    # Shared storage can gather metadata even though execution is independent.
    # Its peer's prefill/capture overflow must not suppress this local graph.
    counts = [1, 8] if rank == 0 else [8, 1]
    extends = [0, 1] if rank == 0 else [1, 0]
    metadata = DpForwardMetadata.from_ranks(
        global_num_tokens=counts,
        global_batch_size=counts,
        global_num_extends=extends,
        need_idle_forward=False,
    )
    runner = runner_for(topology)
    ctx = context(1, metadata=metadata, required=False)
    assert runner.can_run(1, ctx)
    assert runner.padded_bs(1, ctx) == 1


def test_collective_execution_never_treats_missing_metadata_as_local_decode():
    topology = mapping(dp=2, ep=2)
    runner = runner_for(topology)
    with pytest.raises(RuntimeError, match="DP forward metadata"):
        context(1, metadata=None, required=topology.requires_forward_coordination)
    ctx = context(1, metadata=None, required=False)
    assert not runner.can_run(1, ctx)


@pytest.mark.parametrize("peer_bs,peer_extends", [(1, 1), (3, 0)])
def test_collective_execution_preserves_global_phase_and_capture_capacity(
    peer_bs, peer_extends
):
    topology = mapping(dp=2, ep=2)
    runner = runner_for(topology)
    metadata = DpForwardMetadata.from_ranks(
        global_num_tokens=[1, peer_bs],
        global_batch_size=[1, peer_bs],
        global_num_extends=[0, peer_extends],
        need_idle_forward=False,
    )
    assert not runner.can_run(1, context(1, metadata=metadata, required=True))


def test_independent_decode_keeps_ordinary_mode_and_capture_limits():
    runner = runner_for(mapping(dp=2, ep=1))
    assert not runner.can_run(3, context(3, metadata=None, required=False))
    ctx = context(1, metadata=None, required=False)
    ctx.forward_mode = ForwardMode.EXTEND
    assert not runner.can_run(1, ctx)
    ctx.forward_mode = ForwardMode.DECODE
    runner.disable = True
    assert not runner.can_run(1, ctx)
