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

"""Save and restore a real oversized GEMM and a tensor-parallel all-reduce."""

import importlib.util
import json
import os
import struct
import subprocess
import sys
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel._foundry_communication import (
    capture_prefix,
    captured_workspace,
    peer_memory_ranges,
    record_ipc_ranges,
    record_symm_mem_handle,
    release_ipc_ranges,
)
from tokenspeed_kernel.graph_archive import GraphArchive
from tokenspeed_kernel.ops.communication import trtllm
from tokenspeed_kernel.ops.gemm import flashinfer as fi
from tokenspeed_kernel.platform import pdl_enabled


def _capture_or_load(archive, stream, tensors, run):
    run()
    torch.cuda.synchronize()
    layout = {"addresses": [t.data_ptr() for t in tensors]}
    backend = archive.segments(stream, layout=layout)
    metadata = archive.root / "segment.json"
    if archive.loading:
        if archive.rank is not None:
            assert backend.restore_start(1, eager_indices=set()) == 0
        saved = json.loads(metadata.read_bytes())
        backend.prepare_load(saved["paths"], saved["end"], restore_start=0)
        (replay,) = backend.load(saved["paths"])
        backend.finish()
        return replay

    graph = backend.new_graph()
    graph.capture_begin(capture_error_mode="thread_local")
    try:
        run()
    finally:
        graph.capture_end()
    paths = backend.save([graph], 0)
    metadata.write_text(json.dumps({"paths": paths, "end": backend.offset()}))
    backend.finish()
    return graph.replay


def _run_gemm(root: Path, *, loading: bool) -> None:
    torch.cuda.set_device(0)
    archive = GraphArchive(root, loading=loading)
    archive.initialize({"model": "tgv"})
    pdl_enabled(True)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.ones(128, 2560, device="cuda", dtype=torch.bfloat16)
        w = torch.ones(2560, 2560, device="cuda", dtype=torch.bfloat16)
        out = torch.empty_like(x)
        tactic = fi.flashinfer_tgv_decode_tactic(x, w, out)
        assert tactic is not None

        def gemm():
            fi.flashinfer_tgv_decode_gemm(x, w, out, tactic)

        replay = _capture_or_load(archive, stream, (x, w, out), gemm)
        # A stale output from warmup would still contain 2560.
        for value in (2, 3):
            x.fill_(value)
            replay()
            torch.testing.assert_close(
                out, torch.full_like(out, value * x.size(1)), rtol=0, atol=0
            )


def test_oversized_shared_memory_round_trip(tmp_path):
    spec = importlib.util.find_spec("foundry")
    if spec is None or not torch.cuda.is_available():
        pytest.skip("requires the Foundry extra and CUDA")
    if not fi.has_flashinfer_cute_dsl_bf16():
        pytest.skip("requires FlashInfer BF16 GEMMs")
    tgv = fi._flashinfer_tgv()
    limit = torch.cuda.get_device_properties(0).shared_memory_per_block_optin
    if tgv is None or tgv.smem_bytes <= limit:
        pytest.skip("requires a TGV tile with oversized shared memory")
    _round_trip(tmp_path, spec, "gemm")


def test_archive_collective_admission(tmp_path):
    pointers = [11, 22, 33, 44]
    path = tmp_path / "segment.json"

    def inspect(nodes, *, peer_ranges=()):
        path.write_text(json.dumps({"nodes": nodes}))
        return captured_workspace(tmp_path, [None, path.name], peer_ranges=peer_ranges)

    def allreduce(ptrs):
        return {
            "type": "KernelNode",
            "params": {
                "function_name": "mnnvl_allreduce_fusion_kernel_twoshot",
                "kernelParams": [
                    {"index": 0},
                    {
                        "index": 1,
                        "size": 32,
                        "value_hex": struct.pack("<4Q", *ptrs).hex(),
                    },
                ],
            },
        }

    kernel = allreduce(pointers)
    nccl = {
        "type": "KernelNode",
        "params": {"function_name": "ncclDevKernel_AllReduce"},
    }
    other = [11, 22, 33, 55]
    assert inspect([kernel, kernel]) == pointers
    oneshot = allreduce(pointers)
    oneshot["params"]["function_name"] = "mnnvl_allreduce_fusion_kernel_oneshotI"
    assert inspect([oneshot, kernel]) == pointers
    unknown = allreduce(pointers)
    unknown["params"]["function_name"] = "mnnvl_allreduce_fusion_kernel_unknown"
    assert inspect([kernel, unknown]) is None
    wrong_size = allreduce(pointers)
    wrong_size["params"]["kernelParams"][1]["size"] = 16
    assert inspect([kernel, wrong_size]) is None
    assert inspect([kernel, nccl]) is None
    assert inspect([kernel, {"type": "EventWaitNode"}]) is None
    assert inspect([kernel, allreduce(other)]) is None
    assert (
        capture_prefix([None, pointers, other, pointers], pointers, eager_indices=set())
        == 3
    )
    assert capture_prefix([pointers, pointers], None, eager_indices=set()) == 2
    compute = inspect([{"type": "KernelNode", "params": {"function_name": "gemm"}}])
    assert capture_prefix([compute], None, eager_indices=set()) == 1
    assert capture_prefix([compute], None, eager_indices={0}) == 0
    assert capture_prefix([None], None, eager_indices={0}) == 1
    assert capture_prefix([pointers, compute], None, eager_indices={1}) == 1
    assert capture_prefix([compute, None, compute], None, eager_indices={0, 1, 2}) == 2
    for i in range(4):
        moved = pointers.copy()
        moved[i] += 1
        assert capture_prefix([pointers], moved, eager_indices={0}) == 1

    # Unrecognized cross-rank kernels must fail closed when touching peer ranges.
    symm_base = 0x7F00_0010_0000
    mcast_base = 0x7F00_0020_0000
    peer_ranges = [(symm_base, symm_base + 4096), (mcast_base, mcast_base + 4096)]

    def kernel_with_ptr(name, ptr):
        return {
            "type": "KernelNode",
            "params": {
                "function_name": name,
                "kernelParams": [
                    {"index": 0, "size": 8, "value_hex": struct.pack("<Q", ptr).hex()}
                ],
            },
        }

    for name, ptr in (
        ("attn_res_rows_junction_kernel", mcast_base + 128),
        ("rows_window_ready_kernel", symm_base + 64),
        ("rows_gather_kernel", mcast_base + 256),
        ("attn_res_junction_kernel", symm_base + 32),
        ("attn_res_junction_owned_kernel", mcast_base + 512),
        ("owned_rows_gather_kernel", mcast_base + 16),
        ("gemm", symm_base + 8),
    ):
        assert inspect([kernel_with_ptr(name, ptr)], peer_ranges=peer_ranges) is None
        assert (
            inspect([kernel, kernel_with_ptr(name, ptr)], peer_ranges=peer_ranges)
            is None
        )

    # Verified MNNVL kernels keep restoring when only MnnvlCommArgs holds peer pointers.
    mnnvl_ptrs = [mcast_base, symm_base, 0x3F00_0000_1000, 0x3F00_0000_2000]
    verified = allreduce(mnnvl_ptrs)
    verified["params"]["kernelParams"][0] = {
        "index": 0,
        "size": 8,
        "value_hex": struct.pack("<Q", 0x3F00_0000_4000).hex(),
    }
    assert inspect([verified], peer_ranges=peer_ranges) == mnnvl_ptrs
    leaked = allreduce(mnnvl_ptrs)
    leaked["params"]["kernelParams"][0] = {
        "index": 0,
        "size": 8,
        "value_hex": struct.pack("<Q", symm_base + 128).hex(),
    }
    assert inspect([leaked], peer_ranges=peer_ranges) is None
    assert (
        inspect(
            [kernel_with_ptr("attn_res_fwd_token_kernel", 0x3F00_0000_4000)],
            peer_ranges=peer_ranges,
        )
        == []
    )
    assert (
        inspect(
            [
                {
                    "type": "MemcpyNode",
                    "params": {"src": symm_base + 16, "dst": 0x3F00_0000_4000},
                }
            ],
            peer_ranges=peer_ranges,
        )
        is None
    )
    assert (
        inspect(
            [
                {
                    "type": "MemcpyNode",
                    "params": {"src": 0x3F00_0000_3000, "dst": 0x3F00_0000_4000},
                }
            ],
            peer_ranges=peer_ranges,
        )
        == []
    )


def test_peer_memory_range_tracking(monkeypatch):
    import tokenspeed_kernel._foundry_communication as comm

    @dataclass
    class _FakeSymmHandle:
        buffer_size: int
        buffer_ptrs: list[int]
        multicast_ptr: int
        signal_pad_size: int
        signal_pad_ptrs: list[int]
        world_size: int
        buffer_ptrs_dev: int
        signal_pad_ptrs_dev: int

    monkeypatch.setattr(comm, "_tracking_peer_memory", True)
    monkeypatch.setattr(comm, "_symm_ranges", set())
    monkeypatch.setattr(comm, "_ipc_ranges", {})

    handle = _FakeSymmHandle(
        buffer_size=1024,
        buffer_ptrs=[0x7F10_0000, 0x7F20_0000],
        multicast_ptr=0x7F30_0000,
        signal_pad_size=64,
        signal_pad_ptrs=[0x7F40_0000, 0x7F50_0000],
        world_size=2,
        buffer_ptrs_dev=0x7F60_0000,
        signal_pad_ptrs_dev=0x7F70_0000,
    )
    record_symm_mem_handle(handle)
    record_ipc_ranges([0x7F80_0000, 0x7F90_0000], 512)
    ranges = set(peer_memory_ranges())
    assert (0x7F10_0000, 0x7F10_0400) in ranges
    assert (0x7F30_0000, 0x7F30_0400) in ranges
    assert (0x7F60_0000, 0x7F60_0010) in ranges
    assert (0x7F80_0000, 0x7F80_0200) in ranges
    release_ipc_ranges([0x7F80_0000, 0x7F90_0000])
    assert (0x7F80_0000, 0x7F80_0200) not in set(peer_memory_ranges())


def _run_rank(rank, root, mode, rendezvous):
    torch.cuda.set_device(rank)
    archive = GraphArchive(root, rank=rank, loading=mode == "load")
    archive.initialize({"rank": rank, "world_size": 2})
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=2,
        init_method=rendezvous,
        timeout=timedelta(seconds=60),
        device_id=torch.device("cuda", rank),
    )
    try:
        group = dist.group.WORLD
        assert trtllm.ensure_workspace_initialized(
            rank, group, max_token_num=2048, hidden_dim=4096, use_fp32_lamport=False
        )
        assert trtllm.mnnvl_graph_workspace() is not None
        # Inspecting the workspace before capture must still allow growth.
        assert trtllm.ensure_workspace_initialized(
            rank, group, max_token_num=4096, hidden_dim=4096, use_fp32_lamport=False
        )
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            x = torch.ones((64, 4096), device="cuda", dtype=torch.bfloat16)
            out = torch.empty_like(x)

            def reduce():
                result = trtllm.trtllm_workspace_allreduce(
                    x, group, fp32_acc=True, out=out
                )
                assert result is not None and result.data_ptr() == out.data_ptr()

            replay = _capture_or_load(archive, stream, (x, out), reduce)
            # Exercise a full rotation of the workspace flags with changing peer data.
            for value in (2, 3, 5, 7):
                x.fill_(value + rank)
                out.zero_()
                replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    out, torch.full_like(out, 2 * value + 1), rtol=0, atol=0
                )
        # Both capture and restore must keep the graph's peer addresses stable.
        assert not trtllm.ensure_workspace_initialized(
            rank, group, max_token_num=8192, hidden_dim=4096, use_fp32_lamport=False
        )
    finally:
        dist.destroy_process_group()


def test_tp_archive_round_trip(tmp_path):
    spec = importlib.util.find_spec("foundry")
    if spec is None or torch.cuda.device_count() < 2:
        pytest.skip("requires the Foundry extra and two CUDA devices")
    if not trtllm._mnnvl_locally_available(2):
        pytest.skip("MNNVL all-reduce unavailable")
    _round_trip(tmp_path, spec, "tp")


def _round_trip(tmp_path, spec, case):
    hook = Path(spec.origin).with_name("libcuda_hook.so")
    preload = os.pathsep.join(filter(None, (str(hook), os.environ.get("LD_PRELOAD"))))
    for mode in ("save", "load"):
        subprocess.run(
            [sys.executable, __file__, str(tmp_path), mode, case],
            env={**os.environ, "LD_PRELOAD": preload},
            check=True,
            timeout=180,
        )


if __name__ == "__main__":
    work, mode, case = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    root = work / "graphs"
    if case == "tp":
        mp.spawn(_run_rank, args=(root, mode, (work / mode).as_uri()), nprocs=2)
    else:
        assert case == "gemm"
        _run_gemm(root, loading=mode == "load")
