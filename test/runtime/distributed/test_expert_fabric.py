# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
#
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

"""Exercise the runner factory and repeated EPLB sleep/wake on two EP ranks."""

from test.ci_system.ci_register import register_cuda_ci
from test.runtime.moe.test_expert_location_updater import _moves
from test.runtime.test_deepseek_v41_dspark import _eplb_configs, dspark_checkpoint_dir
from test.runtime.test_deepseek_v41_model import _mock_loader_hardware, _quant
from test.runtime.test_torch_memory_saver_adapter import _ordinary_cuda_bytes

import pytest
import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.communication.fabric import gather_fabric_map

from tokenspeed.runtime.distributed.comm_backend.registry import comm_lifecycle_owners
from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg,
)
from tokenspeed.runtime.execution.factory import create_model_runner
from tokenspeed.runtime.execution.weight_loader import (
    LoadedModel,
    WeightLoader,
    weights_region,
)
from tokenspeed.runtime.models.deepseek_v41 import DeepseekV41ForCausalLM
from tokenspeed.runtime.models.deepseek_v41_dspark import DeepseekV41ForCausalLMDSpark
from tokenspeed.runtime.moe.expert_location import get_global_expert_location_metadata

register_cuda_ci(est_time=60, suite="runtime-2gpu", exclusive_group="process-groups")


def _runners(args, target, draft, *, target_offset):
    """Use tiny V4.1 layers without loading a checkpoint."""

    def load(model_config, is_draft_worker, memory_saver_adapter, **_):
        config = model_config.hf_config
        with pytest.MonkeyPatch.context() as hardware:
            _mock_loader_hardware(hardware, args.mapping)
            if is_draft_worker:
                model = DeepseekV41ForCausalLMDSpark(config, args.mapping, _quant())
            else:
                model = DeepseekV41ForCausalLM(
                    config, args.mapping, _quant(), False, None
                )
        with weights_region(
            memory_saver_adapter, args, is_draft_worker=is_draft_worker
        ):
            model.to(args.device)
            if target_offset and not is_draft_worker:
                w = model.model.layers[0].ffn.experts.w13_weight
                storage = w.new_empty(w.numel() + target_offset)
                w.set_(storage[target_offset:].view_as(w))
        return LoadedModel(model=model, checkpoint_shapes={}, peer_checkpoint_id=None)

    rank = args.mapping.rank
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(WeightLoader, "load_model_with_metadata", staticmethod(load))
        return create_model_runner(args, target, draft, gpu_id=rank, global_rank=rank)


def _slot_bytes(runner, row):
    """Reproduce each logical expert's bytes independently of its current rank."""
    p = runner.expert_placement
    ids = row.view(p.ep_size, -1)[p.ep_rank]
    rng = torch.Generator().manual_seed(p.num_physical_experts)
    for tensor in runner.model.routed_experts_weights_of_layer[0]:
        field = tensor.view(torch.uint8)
        shape = (p.num_logical_experts, *field.shape[1:])
        yield field, torch.randint(256, shape, dtype=torch.uint8, generator=rng)[ids]


def _pointers(runner):
    fields = runner.model.routed_experts_weights_of_layer[0]
    return [
        t.data_ptr() for t in (runner.expert_placement.physical_to_logical_map, *fields)
    ]


@torch.inference_mode()
def _worker(rank: int, rendezvous: str, checkpoint: str) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    args, target_config, draft_config = _eplb_configs(
        checkpoint,
        rank=rank,
        device="cuda",
        eplb_balance_draft=False,
        draft_ep_num_redundant_experts=2,
        enable_memory_saver=True,
        weight_memory_policy="cpu_backup",
    )
    pg.init_distributed(args.mapping, rendezvous, device_id=device, timeout=90)
    has_fabric = all(gather_fabric_map())

    # One misaligned rank forces P2P. A static draft still has redundant slots.
    target, draft = _runners(args, target_config, draft_config, target_offset=rank)
    assert target.expert_location_updater.workspace is None
    assert draft.expert_placement.num_physical_experts == 6
    assert draft.expert_location_updater is None

    args.eplb_balance_draft = True
    args.ep_num_redundant_experts = 2
    args.draft_ep_num_redundant_experts = 0
    runners = _runners(args, target_config, draft_config, target_offset=0)
    target, draft = runners
    assert get_global_expert_location_metadata() is target.expert_placement
    # Local allocation can succeed even when peer mapping fails. Each model
    # must agree on its transport across all EP ranks.
    cpu = pg.get_process_group("gloo", args.mapping.moe.ep_group)
    workspaces = [r.expert_location_updater.workspace for r in runners]
    users = torch.tensor([w is not None for w in workspaces], dtype=torch.int32)
    dist.all_reduce(users, group=cpu)
    assert all(n in (0, cpu.size()) for n in users.tolist())
    owners = comm_lifecycle_owners()
    for w in workspaces:
        if w is not None:
            assert has_fabric and w in owners
    workspace, draft_workspace = workspaces
    if workspace is not None:
        assert workspace is draft_workspace
        # Only the target pays for the shared row. Both own small descriptors.
        assert target.expert_location_updater.staging_bytes > workspace.row_bytes
        assert 0 < draft.expert_location_updater.staging_bytes < workspace.row_bytes

    saver = target.memory_saver_adapter
    addresses = [_pointers(r) for r in runners]
    original = (torch.tensor([[0, 1, 2, 3, 0, 1]]), torch.tensor([[0, 1, 2, 3]]))
    for runner, row in zip(runners, original, strict=True):
        for field, expected in _slot_bytes(runner, row):
            field.copy_(expected)

    # Local cycle with one idle rank, remote fan-out, then restore both layouts.
    for layouts in (
        (torch.tensor([[1, 0, 2, 3, 0, 1]]), original[1]),
        (torch.tensor([[3, 3, 2, 0, 1, 2]]), torch.tensor([[2, 3, 1, 0]])),
        original,
    ):
        for runner, row in zip(runners, layouts, strict=True):
            p = runner.expert_placement
            moves = _moves(p.physical_to_logical_map_cpu, row, p)
            runner.expert_location_updater.apply([0], row, moves)
        torch.cuda.synchronize()
        dist.barrier(group=cpu)
        for owner in owners:
            owner.release()
            owner.release()
        assert all(w is None or w.rows is None for w in workspaces)
        saver.pause(tag="weights")
        try:
            torch.cuda.empty_cache()
            assert _ordinary_cuda_bytes() == 0
        finally:
            saver.resume(tag="weights")
        for owner in owners:
            owner.restore()
            owner.restore()
        assert [_pointers(r) for r in runners] == addresses
        for runner, row in zip(runners, layouts, strict=True):
            assert torch.equal(
                runner.expert_placement.physical_to_logical_map[:1].cpu(), row
            )
            for field, expected in _slot_bytes(runner, row):
                assert torch.equal(field.cpu(), expected)
    for owner in owners:
        owner.close()
    pg.shutdown()


@pytest.mark.parametrize("dspark_checkpoint_dir", ["temporary"], indirect=True)
def test_expert_fabric_repeated_release(tmp_path, dspark_checkpoint_dir):
    if torch.version.hip or torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA GPUs")
    saver = pytest.importorskip("torch_memory_saver")
    with saver.configure_subprocess():
        args = ((tmp_path / "fabric").as_uri(), dspark_checkpoint_dir)
        torch.multiprocessing.spawn(_worker, args=args, nprocs=2)
