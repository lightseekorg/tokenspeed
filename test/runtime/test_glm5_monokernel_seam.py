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

"""The GLM-5.3 decode monokernel seam: which steps launch, and when. CPU only."""

from __future__ import annotations

import os
import sys
import time
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu", exclusive_group="process-groups")

from transformers import PretrainedConfig  # noqa: E402

from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.models.glm5 import (  # noqa: E402
    GlmMoeDsaMonokernelDecoderLayer,
)
from tokenspeed.runtime.models.glm5_monokernel import (  # noqa: E402
    Glm5Monokernel,
    Glm5PartLaunches,
    graph_requests,
    launched_ffn_layers,
    rows_by_launch,
    whole_request_rows,
)
from tokenspeed.runtime.utils.env import global_server_args_dict  # noqa: E402


def test_steps_that_the_warm_up_runs_launch(monkeypatch) -> None:
    """The warm-up steps of the decode graphs compile the launches: a step of
    another request count would compile them while serving. The graphs of a
    server with at most 16 requests have 1, 2, 4, 8, 15 and 16. A request
    verifies its MTP draft tokens and one more: 6 rows with five draft tokens,
    4 with three. Without speculation it is one row."""
    args = {
        "enforce_eager": False,
        "cudagraph_capture_sizes": None,
        "max_num_seqs": 16,
        "mapping": Mapping(rank=0, world_size=8),
        "disable_cuda_graph_padding": False,
        "max_cudagraph_capture_size": 160,
    }
    for name, value in args.items():
        monkeypatch.setitem(global_server_args_dict, name, value)
    kernel_rows = (1, 2, 4, 6, 8, 12)
    assert whole_request_rows(kernel_rows, 6, graph_requests()) == (6, 12)
    assert whole_request_rows(kernel_rows, 4, graph_requests()) == (4, 8)
    assert whole_request_rows(kernel_rows, 1, graph_requests()) == (1, 2, 4, 8)
    monkeypatch.setitem(global_server_args_dict, "enforce_eager", True)
    assert whole_request_rows(kernel_rows, 1, graph_requests()) == kernel_rows


def test_the_ffn_of_every_moe_layer_launches() -> None:
    """A checkpoint can have dense layers between its MoE layers."""
    config = PretrainedConfig(
        n_routed_experts=256, first_k_dense_replace=3, moe_layer_freq=2
    )
    layers = {}
    for layer_id in range(7):
        layer = object.__new__(GlmMoeDsaMonokernelDecoderLayer)
        torch.nn.Module.__init__(layer)
        layer.config, layer.layer_id, layer.is_nextn = config, layer_id, False
        layers[layer_id] = layer
    assert launched_ffn_layers(layers) == (4, 6)


# A dense layer that selects its slots, one that shares them, a MoE layer of each
# kind, and the head behind the last one.
LAYERS = {
    "attention": (1, 3),
    "index_front": (0, 2),
    "index_select": (0, 2),
    "ffn": (2, 3),
    "layer": (3,),
    "layer_back": (2,),
    "head": (3,),
}


def test_a_joined_launch_replaces_its_parts() -> None:
    """The parts of a joined launch run alone at the rows that it does not
    serve, and in the layers that have only one of them."""
    rows = (4, 8, 12)
    every = dict.fromkeys(LAYERS, rows)
    assert rows_by_launch(LAYERS, every) == every | {"index_front": (), "ffn": ()}
    # One joined launch serves fewer rows than the other.
    fewer = every | {"layer_back": (4, 8), "index_select": (4,)}
    assert rows_by_launch(LAYERS, fewer) == fewer | {
        "index_front": (8, 12),
        "ffn": (12,),
    }
    # Without the dense layer that shares its slots.
    moe = LAYERS | {"attention": (3,)}
    assert rows_by_launch(moe, every)["attention"] == ()


def _launch_first_steps(rank: int, path: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{path}/rendezvous",
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=60),
    )
    try:
        launches = Glm5PartLaunches({3: None, 4: None}, (4, 6), dist.group.WORLD)
        compiled = []

        def slow(name: str) -> None:
            if rank == 1:
                time.sleep(0.5)
                (Path(path) / name).touch()

        # The startup warms up on a small cache, then on the served one.
        steps = [(3, 6, 64), (4, 6, 64), (3, 4, 64), (3, 6, 256)]
        for layer, rows, slots in steps:
            step = f"{layer}-{rows}-{slots}"
            # A regular kernel's compile, then the launch's own.
            slow(f"regular-{step}")

            def compile_launch() -> None:
                slow(f"launch-{step}")
                compiled.append((layer, rows, slots))

            for _ in range(2):
                launches.before_first(
                    layer, rows, (torch.empty(slots, 8),), compile_launch
                )
                # From here the rank launches.
                for kernel in ("regular", "launch"):
                    assert (Path(path) / f"{kernel}-{step}").exists()
        assert compiled == steps
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_no_rank_launches_while_a_peer_compiles(tmp_path) -> None:
    """A launch waits for its peers for a bounded time. In the first step of a
    row count on a cache of some size, no rank launches a layer before the
    slowest one has compiled what comes up to that launch."""
    mp.spawn(_launch_first_steps, args=(str(tmp_path),), nprocs=2, join=True)


@pytest.mark.parametrize(
    "flag, value",
    [
        ("layer_boundary_norm", "unfused"),
        ("moe_combine_order", "slot"),
        ("batch_invariant_collectives", True),
    ],
)
def test_the_trainers_operation_orders_are_refused(monkeypatch, flag, value) -> None:
    """The launches would round otherwise than the trainer, without a word."""
    monkeypatch.setitem(global_server_args_dict, flag, value)
    mapping = Mapping(
        rank=0, world_size=8, attn_tp_size=8, moe_tp_size=8, moe_ep_size=1
    )
    with pytest.raises(ValueError, match=flag.replace("_", "-")):
        Glm5Monokernel(
            "GLM-5.3",
            None,
            {0: None},
            attention_layers=(0,),
            front_layers=(),
            ffn_layers=(),
            head=None,
            required=True,
            mapping=mapping,
            tokens_per_request=6,
        )
