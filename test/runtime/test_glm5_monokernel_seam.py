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

"""The GLM-5.3 decode monokernel seam: which forwards launch, and which
deployments it refuses. CPU only."""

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

register_cuda_ci(est_time=15, suite="runtime-1gpu", exclusive_group="process-groups")

from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.execution.context import ForwardContext  # noqa: E402
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.execution.output_layout import (  # noqa: E402
    ForwardOutputLayout,
)
from tokenspeed.runtime.models import glm5_monokernel  # noqa: E402
from tokenspeed.runtime.models.glm5_monokernel import (  # noqa: E402
    Glm5Monokernel,
    Glm5PartLaunches,
    graph_requests,
    takes_launch,
    whole_request_rows,
)
from tokenspeed.runtime.utils.env import global_server_args_dict  # noqa: E402


def _seam(mapping: Mapping, attention_layers: tuple[int, ...] = (0,)) -> Glm5Monokernel:
    return Glm5Monokernel(
        None,
        {0: None},
        attention_layers=attention_layers,
        mapping=mapping,
        tokens_per_request=6,
    )


def _ctx(mode: ForwardMode, rows: int) -> ForwardContext:
    return ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=1,
        num_extends=1 if mode.is_extend() else 0,
        input_num_tokens=rows,
        forward_mode=mode,
        output_layout=ForwardOutputLayout(0, 0, 1, 1),
    )


def test_steps_of_whole_requests_launch() -> None:
    """A request verifies its MTP draft tokens and one more: 6 rows with five
    draft tokens, 4 with three. Without speculation a request is one row."""
    kernel_rows = (4, 6, 8)
    assert whole_request_rows(kernel_rows, 6, None) == (6,)
    assert whole_request_rows(kernel_rows, 4, None) == (4, 8)
    assert whole_request_rows(kernel_rows, 1, None) == kernel_rows
    assert whole_request_rows(kernel_rows, 5, None) == ()


@pytest.mark.parametrize(
    "limit, verify_6, verify_4, decode",
    (
        # The graphs of a server with at most 4 requests have 1 to 4 of them.
        (4, (6, 12), (4, 8, 12), (1, 2, 4)),
        # Those of 16 requests have 1, 2, 4, 8, 15 and 16.
        (16, (6, 12), (4, 8), (1, 2, 4, 8)),
    ),
)
def test_steps_that_the_warm_up_runs_launch(
    monkeypatch, limit, verify_6, verify_4, decode
) -> None:
    """The warm-up steps of the decode graphs compile the launches: a step of
    another request count would compile them while serving."""
    args = {
        "enforce_eager": False,
        "cudagraph_capture_sizes": None,
        "max_num_seqs": limit,
        "mapping": Mapping(rank=0, world_size=8),
        "disable_cuda_graph_padding": False,
        "max_cudagraph_capture_size": 160,
    }
    for name, value in args.items():
        monkeypatch.setitem(global_server_args_dict, name, value)
    kernel_rows = (1, 2, 4, 6, 8, 12)
    assert whole_request_rows(kernel_rows, 6, graph_requests()) == verify_6
    assert whole_request_rows(kernel_rows, 4, graph_requests()) == verify_4
    assert whole_request_rows(kernel_rows, 1, graph_requests()) == decode
    monkeypatch.setitem(global_server_args_dict, "enforce_eager", True)
    assert whole_request_rows(kernel_rows, 1, graph_requests()) == kernel_rows


def test_only_decode_steps_of_served_rows_launch() -> None:
    served = (4, 8)
    assert takes_launch(4, _ctx(ForwardMode.DECODE, 4), served)
    assert not takes_launch(12, _ctx(ForwardMode.DECODE, 12), served)
    assert not takes_launch(4, _ctx(ForwardMode.EXTEND, 4), served)
    assert not takes_launch(4, _ctx(ForwardMode.IDLE, 4), served)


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
        steps = [
            (layer, rows, slots)
            for slots in (64, 256)
            for rows in (6, 4)
            for layer in (3, 4)
        ]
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


def test_layouts_without_one_whole_row_group_are_refused() -> None:
    def mapping(**sizes) -> Mapping:
        return Mapping(rank=0, world_size=8, **sizes)

    _seam(mapping(attn_tp_size=8, moe_tp_size=8, moe_ep_size=1))
    for sizes in (
        {"attn_tp_size": 8, "moe_tp_size": 1, "moe_ep_size": 8},
        {"attn_tp_size": 4, "moe_tp_size": 8, "moe_ep_size": 1},
    ):
        with pytest.raises(ValueError, match="--decode-monokernel needs"):
            _seam(mapping(**sizes))


def test_ranks_without_a_launch_are_refused(monkeypatch) -> None:
    monkeypatch.setattr(glm5_monokernel, "glm5_launch_rows", lambda part, **_: ())
    monkeypatch.setitem(global_server_args_dict, "enforce_eager", True)
    monkeypatch.setitem(global_server_args_dict, "kv_cache_dtype", "fp8_e4m3")
    mapping = Mapping(
        rank=0, world_size=4, attn_tp_size=4, moe_tp_size=4, moe_ep_size=1
    )
    with pytest.raises(ValueError, match="no GLM-5.3 launch on 4 ranks"):
        _seam(mapping).pack()


def test_a_model_without_a_shared_selection_is_refused(monkeypatch) -> None:
    """Every layer selects its own slots, so no attention would launch."""
    monkeypatch.setitem(global_server_args_dict, "kv_cache_dtype", "fp8_e4m3")
    mapping = Mapping(
        rank=0, world_size=8, attn_tp_size=8, moe_tp_size=8, moe_ep_size=1
    )
    with pytest.raises(ValueError, match="without --decode-monokernel"):
        _seam(mapping, attention_layers=()).pack()


@pytest.mark.parametrize("dtype", ["auto", "bfloat16", "mxfp8"])
def test_a_latent_cache_that_is_not_plain_fp8_is_refused(monkeypatch, dtype) -> None:
    """At the start, not in the first decode step."""
    monkeypatch.setitem(global_server_args_dict, "kv_cache_dtype", dtype)
    mapping = Mapping(
        rank=0, world_size=8, attn_tp_size=8, moe_tp_size=8, moe_ep_size=1
    )
    with pytest.raises(ValueError, match=f"--kv-cache-dtype fp8 .* got {dtype}"):
        _seam(mapping).pack()


def test_a_prefill_worker_launches_nothing(monkeypatch) -> None:
    """It records no decode graphs, whose warm-up steps compile the launches."""
    monkeypatch.setitem(global_server_args_dict, "disaggregation_mode", "prefill")
    seam = _seam(
        Mapping(rank=0, world_size=8, attn_tp_size=8, moe_tp_size=8, moe_ep_size=1)
    )
    seam.pack()
    assert seam.launches() == ()


@pytest.mark.parametrize(
    "flag, value",
    [
        ("layer_boundary_norm", "unfused"),
        ("moe_combine_order", "slot"),
        ("batch_invariant_collectives", True),
    ],
)
def test_the_trainers_operation_orders_are_refused(monkeypatch, flag, value) -> None:
    monkeypatch.setitem(global_server_args_dict, flag, value)
    mapping = Mapping(
        rank=0, world_size=8, attn_tp_size=8, moe_tp_size=8, moe_ep_size=1
    )
    with pytest.raises(ValueError, match=flag.replace("_", "-")):
        _seam(mapping)
