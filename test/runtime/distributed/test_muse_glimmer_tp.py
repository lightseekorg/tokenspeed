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

"""Muse Glimmer on two tensor-parallel GPUs, against the one-GPU reference.

The tiny checkpoint has one KV head, so both ranks serve a copy of it.
"""

from __future__ import annotations

from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci
from test.runtime.models.test_muse_glimmer import (
    PAGE,
    CachedModel,
    assert_logits_match,
    checkpoint_config,
    checkpoint_weights,
    prompt_ids,
    reference_logits,
)
from test.runtime.rank_workers_test_utils import RankWorkers

import pytest
import torch

register_cuda_ci(est_time=60, suite="runtime-2gpu", exclusive_group="process-groups")

RANKS = 2


def _setup(rank: int, world_size: int, rendezvous: str) -> None:
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )

    torch.cuda.set_device(rank)
    mapping = Mapping(rank, world_size, attn_tp_size=world_size)
    process_group_manager.init_distributed(
        mapping, distributed_init_method=rendezvous, backend="nccl"
    )
    process_group_manager.init_process_group(mapping.attn.tp_group)


def _compare(rank: int, directory: Path, dense_tp_size: int) -> None:
    """Prefill and decode on every rank, with the launch's collective fusions."""
    from tokenspeed.runtime.utils.env import global_server_args_dict_update

    raw = checkpoint_config()
    weights = checkpoint_weights(raw)
    prompt, stop = PAGE - 3, PAGE + 6
    ids = prompt_ids(raw, stop)
    home = directory / str(rank)
    home.mkdir()
    model = CachedModel(
        raw,
        weights,
        home,
        rank=rank,
        attn_tp_size=RANKS,
        dense_tp_size=dense_tp_size,
    )
    global_server_args_dict_update(model.args)
    got = [model.forward(ids, 0, prompt)]
    got += [model.forward(ids, n, n + 1) for n in range(prompt, stop)]
    assert_logits_match(got, reference_logits(raw, weights, ids)[prompt - 1 :])


@pytest.fixture(scope="module")
def ranks(tmp_path_factory):
    workers = RankWorkers(_setup, tmp_path_factory.mktemp("ranks"), timeout_s=600)
    yield workers
    workers.close()


@pytest.mark.skipif(torch.cuda.device_count() < RANKS, reason="requires two GPUs")
@pytest.mark.parametrize("dense_tp_size", [2, 1])
def test_ranks_match_the_reference(ranks, tmp_path, dense_tp_size):
    # With dense TP 1 each rank runs the MLP on its own share of the tokens.
    ranks.run(RANKS, _compare, tmp_path, dense_tp_size)
