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

"""The K3 row-sharded state's side-stream pull gather and its per-tile arrival counts."""

import socket
from contextlib import ExitStack
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile, is_amd

pytestmark = pytest.mark.skipif(not is_amd(), reason="Iris requires AMD ROCm")


@pytest.fixture(autouse=True)
def _require_iris():
    pytest.importorskip("tokenspeed_kernel.ops.communication._iris")


@pytest.mark.parametrize("copy_own", (False, True))
@pytest.mark.parametrize("rank", (0, 7))
def test_pull_gather_rows_codegen(rank, copy_own, tmp_path):
    """Pull and store whole 16-byte vectors, stores written through, for runtime rows."""
    from tokenspeed_kernel._triton import gluon, triton
    from tokenspeed_kernel.ops.communication._iris.all_reduce import iris_arch_policy
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.allreduce_sharded import (
        iris_k3_pull_gather_rows,
    )
    from tokenspeed_kernel.platform import ArchVersion

    fn = iris_k3_pull_gather_rows
    constants = {
        "RANK": rank,
        "WIDTH": 7168,
        "TILE_ROWS": 256,
        "MAX_TILES": 8,
        "COPY_OWN": copy_own,
        "BLOCK_ELEMENTS": 2048,
        "NUM_PROGRAMS": 32,
        "NUM_WARPS": 4,
        "WAIT_STORES": iris_arch_policy(ArchVersion(9, 5)).wait_stores,
    }
    signature = {}
    for name in fn.arg_names:
        if name in constants:
            continue
        if name.startswith("heap_base_"):
            signature[name] = "i64"
        elif name == "LOCAL_ROWS":
            signature[name] = "i32"
        elif name in ("ready_flags", "counters"):
            signature[name] = "*i32"
        else:
            signature[name] = "*bf16"
    source = gluon._runtime.GluonASTSource(
        fn,
        signature,
        constexprs=constants,
        attrs={
            (index,): [["tt.divisibility", 16]]
            for index, name in enumerate(fn.arg_names)
            if name in signature and signature[name] != "i32"
        },
    )
    kernel = triton.compile(
        source,
        target=triton.backends.compiler.GPUTarget("hip", "gfx950", 64),
        options={"num_warps": 4},
    )
    assembly = kernel.asm["amdgcn"]
    (tmp_path / f"pull-gather-{copy_own}-rank{rank}.amdgcn").write_text(assembly)
    lines = assembly.splitlines()
    # LLVM may unroll the own copy's tile loop; every payload access stays a
    # 16-byte vector, and every payload store writes through.
    loads = [line for line in lines if "\tbuffer_load" in line]
    stores = [line for line in lines if "\tbuffer_store" in line]
    assert len(loads) >= 7 + int(copy_own)
    assert all("buffer_load_dwordx4" in line for line in loads)
    assert len(stores) == len(loads)
    assert all("buffer_store_dwordx4" in line and "sc0 sc1" in line for line in stores)
    # The tile's stores complete in every subgroup before it is counted.
    last_store = assembly.rindex("\tbuffer_store_dwordx4")
    count = assembly.index("global_atomic_add", last_store)
    completion = assembly[last_store:count]
    assert completion.index("\ts_waitcnt vmcnt(0)") < completion.index("\ts_barrier")


def _gather_worker(rank: int, port: int) -> None:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=8,
        timeout=timedelta(seconds=180),
    )
    group = dist.new_group(backend="nccl", timeout=timedelta(seconds=180))
    from tokenspeed_kernel.ops.communication._iris.kimi_k3 import (
        prepare_k3_communication,
    )
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.allreduce_sharded import (
        SIDE_GATHER_PROGRAMS,
        iris_k3_pull_gather_rows,
    )

    max_rows = 16384
    k3_state = prepare_k3_communication(
        group=group,
        rank_in_group=rank,
        staged_max_numel=0,
        producer_direct_max_numel=max_rows * 10752,
        attnres_max_numel=0,
        attnres_max_rows=0,
        enable_lamport=True,
        sharded_max_rows=max_rows,
        dtype=torch.bfloat16,
        device=device,
        all_reduce=None,
    )
    sharded = k3_state.sharded
    side = torch.cuda.Stream(device=device, priority=-1)
    gen = torch.Generator(device=device)
    # Whole and partial row tiles, the most tiles, and the MLA q_a/kv_a width;
    # each row count twice so the second call checks reuse of the same rows.
    cases = [
        (local_rows, width, staged)
        for local_rows in (8, 256, 300, 1024, 2048)
        for width in (7168, 2112)
        for staged in (False, True)
    ]
    warmed = set()
    for call, (local_rows, width, staged) in enumerate(cases + cases):
        rows = 8 * local_rows
        gen.manual_seed(1009 * call + 17 * rank)
        own = torch.randn(
            (local_rows, width), device=device, dtype=torch.bfloat16, generator=gen
        )
        output = sharded.output.view(-1)[: rows * width].view(rows, width)
        # Stale rows from an earlier call must all be replaced.
        output.fill_(float("nan"))
        if staged:
            source = own
        else:
            source = output[rank * local_rows : (rank + 1) * local_rows]
            source.copy_(own)
        # Skew one rank so peers wait at both exchanges.
        if rank == call % 8:
            torch.cuda._sleep(200_000)
        with ExitStack() as stack:
            if (width, staged) in warmed:
                stack.enter_context(assert_no_triton_compile(iris_k3_pull_gather_rows))
            pending = sharded._pull_gather(source, output, side)
        warmed.add((width, staged))
        gathered = sharded.join_gather(pending)
        expected = [torch.empty_like(own) for _ in range(8)]
        dist.all_gather(expected, own, group=group)
        torch.testing.assert_close(
            gathered, torch.cat(expected), atol=0, rtol=0, equal_nan=False
        )
        # Every owner's tiles count once per program, and so do the unused
        # counters, so one target serves every tile of every call.
        counts = sharded.gather_counters.tolist()
        assert pending.target == SIDE_GATHER_PROGRAMS
        assert counts == [pending.target] * len(counts)
    dist.barrier()
    dist.destroy_process_group()


def test_pull_gather_rows_and_arrival_counts():
    if not current_platform().is_cdna4 or torch.cuda.device_count() < 8:
        pytest.skip("requires 8 gfx950 GPUs")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_gather_worker, args=(port,), nprocs=8, join=True)
