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

"""A prepared one-hop broadcast from a group's first rank (``prepare_broadcast``).

``broadcast_from_first_rank`` calls of whole 32-bit words that fit the prepared
capacity run the backend's LL broadcast, a rank's unaligned or strided tensor
staged locally; larger calls and partial words keep the generic broadcast. Under
``build_device_side``'s sizing, the verify outputs of samplers that pad their
rows to the group and of those that do not take it, eager and under CUDA graph
replay with new inputs, landing the first rank's pack on every rank; the
NCCL-only switch keeps NCCL.
"""

import gc
import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(
    est_time=90,
    suite="runtime-2gpu",
    disabled_on_runners=["amd-*"],
    disabled_on_runners_reason="the one-hop broadcast is an NVIDIA NVLink path",
    exclusive_group="process-groups",
)

_TIMEOUT_NS = 60_000_000_000
# MAX_BS is a multiple of neither group size, so the pooled sampler pads it.
MAX_BS, MAX_N = 3, 6


def _bits(count: int, seed: int, device) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(-(2**31), 2**31 - 1, (count,), generator=generator, dtype=torch.int32).to(device)  # fmt: skip


def _worker(rank: int, degree: int, rendezvous: str) -> None:
    torch.cuda.set_device(rank)
    from tokenspeed_kernel.ops.communication.fabric import gather_fabric_map

    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
    from tokenspeed.runtime.distributed.comm_ops import prepare_broadcast
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.sampling.backends.base import (
        SamplingBackendConfig,
        padded_sampling_rows,
        verify_outputs_words,
    )
    from tokenspeed.runtime.sampling.backends.deepinfer import (
        DeepInferSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.flashinfer import (
        FlashInferSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend
    from tokenspeed.runtime.utils.env import global_server_args_dict

    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=degree,
        device_id=device,
        timeout=timedelta(seconds=90),
    )
    try:
        gather_fabric_map()
        group = tuple(range(degree))
        process_group_manager.register_process_group("nccl", group, dist.group.WORLD)
        process_group_manager.register_process_group(
            "gloo", group, dist.new_group(backend="gloo")
        )
        backend = AutoBackend()
        set_global_backend(backend)
        # Sized as build_device_side sizes it, for the rows a sampler pads to.
        rows = padded_sampling_rows(MAX_BS, degree)
        pack_bytes = 4 * verify_outputs_words(rows, MAX_N)
        cap = -(-pack_bytes // 16) * 16
        global_server_args_dict["force_deterministic_rsag"] = True
        assert not prepare_broadcast(group, cap, _TIMEOUT_NS, backend=backend)
        global_server_args_dict["force_deterministic_rsag"] = False
        assert prepare_broadcast(group, cap, _TIMEOUT_NS, backend=backend)
        # A second caller of no larger capacity shares it; a larger one does not.
        assert prepare_broadcast(group, 16, _TIMEOUT_NS, backend=backend)
        assert not prepare_broadcast(group, cap + 16, _TIMEOUT_NS, backend=backend)
        state = backend._broadcasts[group]

        def calls() -> int:
            """The broadcast's device call count: which calls it ran."""
            torch.cuda.synchronize()
            return int(state.workspace[:8].view(torch.int64))

        def broadcast(tensor: torch.Tensor, *, one_hop: bool) -> None:
            expected = tensor.contiguous().clone()
            dist.broadcast(expected.view(torch.uint8), src=0)
            before = calls()
            assert backend.broadcast_from_first_rank(tensor, group) == one_hop
            assert calls() == before + one_hop
            if one_hop:
                assert torch.equal(tensor, expected)

        # Whole words that fit take the one-hop broadcast ...
        for words, seed in ((1, 10), (3, 20), (cap // 4, 30)):
            broadcast(_bits(words, seed + rank, device), one_hop=True)
        broadcast(_bits(32, 35 + rank, device).view(torch.int16), one_hop=True)
        # ... unaligned and strided tensors are staged and land in place ...
        unaligned = torch.zeros(33, dtype=torch.int32, device=device)
        unaligned[1:] = _bits(32, 40 + rank, device)
        broadcast(unaligned[1:], one_hop=True)
        assert int(unaligned[0]) == 0
        strided = torch.zeros(32, 2, dtype=torch.int32, device=device)
        strided[:, 0] = _bits(32, 50 + rank, device)
        broadcast(strided[:, 0], one_hop=True)
        assert not strided[:, 1].any()
        # ... oversized calls and partial words keep the caller's broadcast.
        broadcast(_bits(cap // 4 + 1, 60 + rank, device), one_hop=False)
        broadcast(torch.zeros(6, dtype=torch.uint8, device=device), one_hop=False)

        # The samplers' verify outputs: every rank ends with the first rank's pack.
        config = SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="per-request",
            logprob_order="torch",
            max_bs=MAX_BS,
            max_draft_tokens_per_req=MAX_N,
            max_req_pool_size=8,
            vocab_size=64,
            device=device,
            tp_group=group,
            enable_packed_verify=False,
        )
        greedy = GreedySamplingBackend(config)
        flashinfer = FlashInferSamplingBackend(config)
        deepinfer = DeepInferSamplingBackend(config)
        assert flashinfer._output_pack_buf.numel() * 4 == pack_bytes
        # Dense chain verification reconstructs the accepted indices locally.
        assert deepinfer._output_pack_buf.numel() == rows * (MAX_N + 1)
        assert greedy._output_pack_buf.numel() == verify_outputs_words(MAX_BS, MAX_N)
        for sampler in (greedy, flashinfer, deepinfer):
            pack = sampler._output_pack_buf
            expected = _bits(pack.numel(), 70, device)
            pack.copy_(expected if rank == 0 else ~expected)
            before = calls()
            sampler.broadcast_verify_outputs()
            assert calls() == before + 1 and torch.equal(pack, expected)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                sampler.broadcast_verify_outputs()
            for seed in (80, 90, 100):
                expected = _bits(pack.numel(), seed, device)
                pack.copy_(expected if rank == 0 else ~expected)
                before = calls()
                graph.replay()
                assert calls() == before + 1 and torch.equal(pack, expected)
            dist.barrier()
            graph.reset()
        set_global_backend(backend.nccl)
        del backend
        gc.collect()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _ll_broadcast_supported() -> bool:
    import tokenspeed_kernel.ops.communication.cute_dsl  # noqa: F401
    from tokenspeed_kernel.platform import current_platform
    from tokenspeed_kernel.registry import KernelRegistry

    spec = KernelRegistry.get().get_by_name("cute_dsl_ll_broadcast")
    return spec is not None and spec.capability.satisfied_by(current_platform())


@pytest.mark.parametrize("degree", [2, 4])
def test_prepared_broadcast_lands_the_first_ranks_bits(degree, tmp_path):
    if torch.cuda.device_count() < degree:
        pytest.skip(f"needs {degree} GPUs")
    if not _ll_broadcast_supported():
        pytest.skip("requires the one-hop LL broadcast kernel")
    rendezvous = f"file://{tmp_path / 'rendezvous'}"
    mp.spawn(_worker, args=(degree, rendezvous), nprocs=degree, join=True)
