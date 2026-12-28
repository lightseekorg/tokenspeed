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

"""GLM-5.3-Flash's decode all-reduces take the Lamport two-shot
(``glm53_flash_lamport_two_shot_capacities``).

The model declares its all-reduce groups with a decode-sized capacity;
startup reserves each group's two-shot before the Iris heap exists and
prepares it after the ordinary reductions. On four gfx950 ranks a sublayer
output of up to the declared decode rows, producer-direct (attention, MoE)
or ordinary (the dense MLPs), then reduces and post-maps through the
two-shot (``_reduce_mhc_post``), bit for bit ``gluon_mhc_post_gfx950`` of the
FP32 ``(r0 + r1) + (r2 + r3)`` sum; larger payloads keep the pull."""

import os
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tokenspeed.runtime.distributed.mapping import Mapping

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=120, suite="runtime-4gpu", exclusive_group="process-groups")

WORLD = 4
HIDDEN = 4096
# Two requests' MTP verifies (5 draft tokens and the verified one each).
DECODE_ROWS = 12


def test_tp4_declares_its_one_group():
    from tokenspeed.runtime.models.glm53_flash import (
        glm53_flash_lamport_two_shot_capacities,
    )

    mapping = Mapping(
        rank=1, world_size=4, attn_tp_size=4, moe_tp_size=4, moe_ep_size=1
    )
    assert glm53_flash_lamport_two_shot_capacities(mapping, HIDDEN, 48) == {
        (0, 1, 2, 3): 48 * HIDDEN
    }


def test_distinct_groups_are_declared_in_role_order():
    from tokenspeed.runtime.models.glm53_flash import (
        glm53_flash_lamport_two_shot_capacities,
    )

    # Attention TP4 under DP2; dense and MoE TP span the world.
    mapping = Mapping(
        rank=5, world_size=8, attn_tp_size=4, moe_tp_size=8, moe_ep_size=1
    )
    capacities = glm53_flash_lamport_two_shot_capacities(mapping, HIDDEN, 6)
    assert list(capacities) == [(4, 5, 6, 7), tuple(range(8))]
    assert set(capacities.values()) == {6 * HIDDEN}
    single = Mapping(rank=0, world_size=1)
    assert glm53_flash_lamport_two_shot_capacities(single, HIDDEN, 6) == {}


def _check_lamport(rank: int, device: torch.device) -> None:
    from tokenspeed_kernel.ops.residual import mhc_post

    from tokenspeed.runtime.distributed.comm_backend.registry import (
        initialize_comm_backend,
    )
    from tokenspeed.runtime.distributed.comm_ops import (
        acquire_all_reduce_outputs,
        can_acquire_all_reduce_outputs,
        prepare_all_reduce_runtime,
        prepare_lamport_two_shot,
        reserve_lamport_two_shot,
    )
    from tokenspeed.runtime.models.glm53_flash import (
        _reduce_mhc_post,
        glm53_flash_lamport_two_shot_capacities,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    mapping = global_server_args_dict["mapping"]
    backend = initialize_comm_backend()
    bf16 = torch.bfloat16
    group = mapping.attn.tp_group
    capacities = glm53_flash_lamport_two_shot_capacities(mapping, HIDDEN, DECODE_ROWS)
    assert capacities == {group: DECODE_ROWS * HIDDEN}
    # Startup's order: the reservation before anything creates the heap, the
    # ordinary reductions (which create it), then the two-shot.
    for declared, numel in capacities.items():
        reserve_lamport_two_shot(declared, numel, bf16, backend=None)
    assert prepare_all_reduce_runtime(mapping.all_reduce_groups, bf16, backend=None)
    # Past its reservation the live heap cannot hold a two-shot.
    with pytest.raises(RuntimeError, match="reserve them before the heap exists"):
        prepare_lamport_two_shot(group, (DECODE_ROWS + 1) * HIDDEN, bf16, backend=None)
    for declared, numel in capacities.items():
        assert prepare_lamport_two_shot(declared, numel, bf16, backend=None)
    two_shot = backend.iris.state(group, bf16).lamport_two_shot
    assert two_shot.max_numel == DECODE_ROWS * HIDDEN

    # The same operands on every rank; each rank reduces its own partial.
    generator = torch.Generator().manual_seed(1234)

    def operands(rows: int):
        partials = torch.randn(WORLD, rows, HIDDEN, generator=generator).to(bf16)
        residual = torch.randn(rows, 4, HIDDEN, generator=generator).to(bf16)
        post = 2 * torch.rand(rows, 4, 1, generator=generator)
        comb = torch.softmax(torch.randn(rows, 4, 4, generator=generator), -1)
        terms = partials.float()
        reduced = ((terms[0] + terms[1]) + (terms[2] + terms[3])).to(bf16)
        residual, post, comb = residual.to(device), post.to(device), comb.to(device)
        expected = mhc_post(
            reduced.to(device), residual, post, comb, "gluon_mhc_post_gfx950"
        )
        return partials[rank].to(device), residual, post, comb, expected

    def reduce(
        rows: int, producer_direct: bool
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """The new streams of a sublayer output of ``rows`` rows, the
        expected streams, and whether the Lamport two-shot reduced them (its
        stage counters moved)."""
        partial, residual, post, comb, expected = operands(rows)
        if producer_direct:
            shapes = ((rows, HIDDEN),)
            assert can_acquire_all_reduce_outputs(shapes, partial, group)
            (output,) = acquire_all_reduce_outputs(shapes, partial, group)
            output.copy_(partial)
            partial = output
        epochs = two_shot.epochs.clone()
        streams = _reduce_mhc_post(partial, residual, post, comb, group)
        took_lamport = not torch.equal(epochs, two_shot.epochs)
        torch.cuda.synchronize(device)
        dist.barrier()
        return streams, expected, took_lamport

    for producer_direct in (True, False):
        # Decode rows: the two-shot, bit for bit the unfused post.
        for rows in (1, 6, DECODE_ROWS):
            streams, expected, took_lamport = reduce(rows, producer_direct)
            assert took_lamport, (rows, producer_direct)
            torch.testing.assert_close(streams, expected, atol=0, rtol=0)
        # Past them the pull: fused with the post for producer-direct
        # outputs, which rounds like the unfused post but for a rare last
        # bit; staged, then the unfused post, for ordinary ones.
        for rows in (DECODE_ROWS + 1, 48):
            streams, expected, took_lamport = reduce(rows, producer_direct)
            assert not took_lamport, (rows, producer_direct)
            if producer_direct:
                torch.testing.assert_close(streams, expected, atol=2**-4, rtol=2**-7)
            else:
                torch.testing.assert_close(streams, expected, atol=0, rtol=0)


def _worker(rank: int, rendezvous: str) -> None:
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager as pg_manager,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    mapping = Mapping(
        rank=rank,
        world_size=WORLD,
        attn_tp_size=WORLD,
        moe_tp_size=WORLD,
        moe_ep_size=1,
    )
    pg_manager.init_distributed(
        mapping, distributed_init_method=rendezvous, backend="nccl", device_id=device
    )
    pg_manager.init_process_group(tuple(range(WORLD)))
    global_server_args_dict["mapping"] = mapping
    try:
        _check_lamport(rank, device)
    finally:
        dist.barrier()
        dist.destroy_process_group()


@pytest.mark.skipif(torch.version.hip is None, reason="Iris runs on AMD")
def test_tp4_decode_all_reduces_take_the_lamport_two_shot(tmp_path):
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_cdna4:
        pytest.skip("the Lamport two-shot runs on gfx950")
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"needs {WORLD} GPUs")
    mp.spawn(
        _worker, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=WORLD, join=True
    )
