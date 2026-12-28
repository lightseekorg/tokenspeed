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

"""The KVP group's prepared partials merge on gfx950, through the runtime.

``prepare_decode_exchange`` with a ``merge_shape`` gives the group a merge that
``combine_attention_partials`` then takes for BF16 partials without a sink, with
or without a local partial, up to the prepared rows. It has the bits of the
record exchange that a group without one runs. Other forms keep that exchange.
The buffer comes out of the device's free memory, which the KV cache is sized
from.
"""

import importlib.util
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.platform import current_platform

_KERNEL_TEST_UTILS = (
    Path(__file__).resolve().parents[3] / "tokenspeed-kernel/test/utils.py"
)
_spec = importlib.util.spec_from_file_location("kernel_test_utils", _KERNEL_TEST_UTILS)
_kernel_test_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_kernel_test_utils)

_WORLD, _HEADS, _LATENT, _ROWS = 8, 8, 512, 128


def _partials(tokens: int, heads: int, seed: int, device):
    """BF16 partials and natural-log LSEs, some empty."""
    generator = torch.Generator(device=device).manual_seed(seed)
    output = torch.randn((tokens, heads, _LATENT), device=device, generator=generator)
    lse = torch.randn((tokens, heads), device=device, generator=generator) * 4
    lse.view(-1)[::7] = -float("inf")
    return output.to(torch.bfloat16), lse


def _worker(rank: int, rendezvous: str) -> None:
    torch.cuda.set_device(rank)
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla.dcp_merge import (
        gluon_mla_dcp_merge_gfx950,
    )

    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.layers.attention.dcp import comm

    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=_WORLD,
        device_id=device,
        timeout=timedelta(seconds=90),
    )
    try:
        group = tuple(range(_WORLD))
        process_group_manager.register_process_group("nccl", group, dist.group.WORLD)
        process_group_manager.register_process_group(
            "gloo", group, dist.new_group(backend="gloo")
        )
        set_global_backend(AutoBackend())

        def combine(output, lse, **form) -> torch.Tensor:
            form = dict(sink=None, keep_all_heads=False) | form
            return comm.combine_attention_partials(
                output, lse, group=group, rank=rank, **form
            )

        gathered = _WORLD * _HEADS
        local = {"local_partial": _partials(17, _HEADS, rank, device)}
        merged = [
            (*_partials(rows, gathered, 100 * rows + rank, device), form)
            for rows, form in ((1, {}), (17, local), (_ROWS, {}), (17, {}))
        ]
        x, lse, _ = merged[1]
        too_many = _partials(_ROWS + 1, gathered, 7 + rank, device)
        others = [
            (*too_many, {}),
            (x, lse, {"sink": torch.zeros(_HEADS, device=device)}),
            (x, lse, {"keep_all_heads": True}),
        ]
        # A group without a merge: the exchange every other platform runs.
        expected = [combine(x, lse, **form) for x, lse, form in merged]
        expected_others = [combine(x, lse, **form) for x, lse, form in others]

        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        free_before, _ = torch.cuda.mem_get_info(rank)
        for _ in range(2):  # the second call finds the group's merge
            comm.prepare_decode_exchange(
                group,
                120,
                value_heads=None,
                merge_shape=(_HEADS, _LATENT),
                decode_rows=_ROWS,
                float_words=False,
                pull_bytes=0,
                score_pull_bytes=0,
            )
        torch.cuda.empty_cache()
        free_after, _ = torch.cuda.mem_get_info(rank)
        merge = comm._PARTIALS_MERGES[group]
        buffer_bytes = merge.peers.bytes.numel()
        assert buffer_bytes <= free_before - free_after < 2 * buffer_bytes

        def calls() -> int:
            """The first program's call number, which counts the merges."""
            torch.cuda.synchronize()
            return int(merge.peers.bytes[: 4 * _WORLD].view(torch.int32)[rank])

        with _kernel_test_utils.assert_no_triton_compile(gluon_mla_dcp_merge_gfx950):
            for count, ((x, lse, form), want) in enumerate(zip(merged, expected)):
                assert calls() == count
                got = combine(x, lse, **form)
                assert torch.equal(got.view(torch.int16), want.view(torch.int16))
        assert calls() == len(merged)
        for (x, lse, form), want in zip(others, expected_others):
            got = combine(x, lse, **form)
            assert torch.equal(got.view(torch.int16), want.view(torch.int16))
        assert calls() == len(merged)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not current_platform().is_cdna4, reason="gfx950 only")
def test_a_prepared_group_merges_its_partials_in_one_launch(tmp_path):
    if torch.cuda.device_count() < _WORLD:
        pytest.skip(f"needs {_WORLD} GPUs")
    mp.spawn(
        _worker, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=_WORLD, join=True
    )
