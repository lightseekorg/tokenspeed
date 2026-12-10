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

"""K3 row windows: a staged GEMM stored window by window, mixed by the row junction as the windows land.

On one GPU, ``RowWindows.project`` must store and accumulate every row of a
partial bit for bit as the one GEMM it replaces, ragged row counts included. On
eight ranks (``torchrun --nproc-per-node=8`` or one srun task per GPU with
WORLD_SIZE, RANK, LOCAL_RANK, MASTER_ADDR and MASTER_PORT), the o-projection
and latent-up junctions mixed window by window must keep the residual rows,
every rank's mixed rows and the scattered column blocks of the junction on the
complete partial, eagerly, across replays of a captured graph, after windows
whose junction never ran, and across memory release and resume.
"""

import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.models.kimi_k3_comm import (
    K3AttnComm,
    RowWindows,
    project_attention_partial,
)

H, K_O, K_L = 7168, 1536, 3584
CAPACITY = 16384
EPS = 1e-5

nvidia = pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_nvidia,
    reason="requires an NVIDIA GPU",
)
eight_ranks = pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 8, reason="requires eight ranks"
)


def _windows(partial, window_rows, signalled):
    share = -(-partial.shape[0] // 8)
    # A junction stand-in that records the round opened and the windows signalled.
    junction = SimpleNamespace(
        window_open=lambda: signalled.append("open"), window_ready=signalled.append
    )
    return RowWindows(partial, window_rows, -(-share // window_rows), junction)


@nvidia
@pytest.mark.parametrize("rows", [1025, 6144, 8113, 16384])
@pytest.mark.parametrize("window_rows", [64, 318])
def test_windows_store_the_bits_of_one_gemm(rows, window_rows):
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(rows + window_rows)
    activation = torch.randn((rows, K_O), generator=gen, device=device).bfloat16()
    weight = (torch.randn((H, K_O), generator=gen, device=device) * 0.02).bfloat16()
    latent = torch.randn((rows, K_L), generator=gen, device=device).bfloat16()
    up = (torch.randn((H // 8, K_L), generator=gen, device=device) * 0.02).bfloat16()
    shared = torch.randn((rows, H), generator=gen, device=device).bfloat16()
    expected = torch.mm(activation, weight.t())
    stored = torch.full_like(expected, float("nan"))
    signalled = []
    windows = _windows(stored, window_rows, signalled)
    assert project_attention_partial(activation, weight, windows) is stored
    assert torch.equal(stored, expected)
    # A round opens, then each window is signalled once, in order, after its GEMM.
    assert signalled == ["open", *range(windows.windows)]
    # The latent up adds into one column block of the shared partial.
    expected = shared.clone()
    expected[:, 896:1792].addmm_(latent, up.t())
    accumulated = shared.clone()
    _windows(accumulated, window_rows, []).project(
        latent, up, accumulated[:, 896:1792], accumulate=True
    )
    torch.cuda.synchronize()
    assert torch.equal(accumulated, expected)


@pytest.fixture(scope="module")
def group():
    from tokenspeed_kernel.ops.communication.multimem import (
        multimem_available,
        multimem_prealloc,
    )
    from tokenspeed_kernel.thirdparty.cuda.attn_res import AttnResRowJunction

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    owns = not dist.is_initialized()
    if owns:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=20))
    world = dist.group.WORLD
    supported = torch.tensor(
        [int(multimem_available())], dtype=torch.int32, device=device
    )
    dist.all_reduce(supported, op=dist.ReduceOp.MIN)
    if not supported.item():
        pytest.skip("multimem is unavailable on some rank")
    assert multimem_prealloc(CAPACITY, (H,), world.group_name)
    saved = {
        name: vars(K3AttnComm)[name] for name in ("row_junction", "staged_projection")
    }
    K3AttnComm.row_junction = AttnResRowJunction(
        world, CAPACITY, H, timeout_ns=60_000_000_000
    )
    K3AttnComm.staged_projection = (world.group_name, CAPACITY)
    yield world
    torch.cuda.synchronize()
    for name, value in saved.items():
        setattr(K3AttnComm, name, value)
    if owns:
        dist.destroy_process_group()


def _same_bits(a, b):
    return torch.equal(
        a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
    )


def _agree(ok, what):
    flag = torch.tensor([int(ok)], dtype=torch.int32, device="cuda")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    assert flag.item() == 1, f"{what} failed on some rank"


class _Junction:
    """One attention (o-projection) or MoE (latent-up) junction's inputs on this rank."""

    def __init__(self, group, kind, rows, sources):
        from tokenspeed_kernel.ops.communication.multimem import multimem_view

        device = torch.device("cuda", torch.cuda.current_device())
        shared = torch.Generator(device=device).manual_seed(10 * rows + sources)
        local = torch.Generator(device=device).manual_seed(rows + dist.get_rank())
        self.kind, self.rows, self.sources = kind, rows, sources
        self.first, self.count = K3AttnComm.row_junction.owned_rows(
            rows, dist.get_rank()
        )
        self.blocks = torch.randn(
            (sources - 1, rows, H), generator=shared, device=device
        ).bfloat16()
        self.weights = (
            (torch.randn(H, generator=shared, device=device) * 0.05).bfloat16(),
            (1 + 0.1 * torch.randn(H, generator=shared, device=device)).bfloat16(),
            (1 + 0.1 * torch.randn(H, generator=shared, device=device)).bfloat16(),
        )
        width = K_O if kind == "attention" else K_L
        out = H if kind == "attention" else H // 8
        self.activation = torch.randn(
            (rows, width), generator=local, device=device
        ).bfloat16()
        self.weight = (
            torch.randn((out, width), generator=local, device=device) * 0.02
        ).bfloat16()
        self.prefix = torch.randn((rows, H), generator=shared, device=device).bfloat16()
        self.shared = torch.randn((rows, H), generator=local, device=device).bfloat16()
        self.staged = multimem_view(rows, H, group.group_name)
        self.residual = torch.empty_like(self.prefix)

    def run(self, windowed, mixed=True):
        """The junction's residual rows and mix, with the GEMM stored window by window or whole.

        Without ``mixed`` only the GEMM runs, as if the junction launch never came.
        """
        attention = self.kind == "attention"
        windows = (
            K3AttnComm.row_windows(self.staged, self.sources, eps=EPS, out_norm_eps=EPS)
            if windowed
            else None
        )
        assert (windows is not None) == windowed
        if attention:
            self.residual.copy_(self.prefix)
            project_attention_partial(
                self.activation,
                self.weight,
                self.staged if windows is None else windows,
            )
        else:
            self.staged.copy_(self.shared)
            block = self.staged[:, dist.get_rank() * (H // 8) :][:, : H // 8]
            if windows is None:
                block.addmm_(self.activation, self.weight.t())
            else:
                windows.project(self.activation, self.weight, block, accumulate=True)
        if not mixed:
            return None
        residual, hidden = K3AttnComm.mix_rows(
            self.staged,
            self.residual if attention else None,
            self.blocks,
            self.sources - 1,
            self.weights,
            eps=EPS,
            out_norm_eps=EPS,
            block_write_idx=-1,
            residual_is_sharded=False,
            scatter_columns=attention,
            windows=windows,
        )
        columns = K3AttnComm.row_junction.columns[: self.rows]
        return residual, hidden, columns if attention else None

    def snapshot(self, outputs):
        return tuple(None if t is None else t.clone() for t in outputs)


@nvidia
@eight_ranks
@pytest.mark.parametrize("kind", ["attention", "moe"])
@pytest.mark.parametrize("rows", [6144, 8113, CAPACITY])
@pytest.mark.parametrize("sources", [2, 12])
def test_windowed_junction_keeps_the_bits_of_the_whole_partial(
    group, kind, rows, sources
):
    junction = _Junction(group, kind, rows, sources)
    expected = junction.snapshot(junction.run(windowed=False))
    torch.cuda.synchronize()
    what = f"{kind}, {rows} rows, {sources} sources"
    for launch in range(2):
        got = junction.snapshot(junction.run(windowed=True))
        torch.cuda.synchronize()
        dist.barrier()
        for name, a, b in zip(("residual", "mix", "columns"), got, expected):
            _agree(
                a is None or _same_bits(a, b), f"{name} of launch {launch} at {what}"
            )
    # Captured, the windows and the junction replay as they ran eagerly.
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        junction.run(windowed=True)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    dist.barrier()
    with torch.cuda.graph(graph):
        outputs = junction.run(windowed=True)
    for replay in range(3):
        graph.replay()
        torch.cuda.synchronize()
        dist.barrier()
        for name, a, b in zip(("residual", "mix", "columns"), outputs, expected):
            _agree(
                a is None or _same_bits(a, b), f"{name} of replay {replay} at {what}"
            )


@nvidia
@eight_ranks
@pytest.mark.parametrize("kind", ["attention", "moe"])
def test_windows_whose_junction_never_ran_do_not_satisfy_the_next(group, kind):
    junction = _Junction(group, kind, 8113, 9)
    expected = junction.snapshot(junction.run(windowed=False))
    # The windows of a forward that stopped before its junction stay signalled.
    junction.run(windowed=True, mixed=False)
    torch.cuda.synchronize()
    dist.barrier()
    got = junction.snapshot(junction.run(windowed=True))
    torch.cuda.synchronize()
    dist.barrier()
    for name, a, b in zip(("residual", "mix", "columns"), got, expected):
        _agree(
            a is None or _same_bits(a, b), f"{name} of {kind} after a skipped junction"
        )


@nvidia
@eight_ranks
def test_windows_need_three_windows_and_a_junction_that_mixes_them(group):
    from tokenspeed_kernel.ops.communication.multimem import multimem_view
    from tokenspeed_kernel.thirdparty.cuda.attn_res import AttnResRowJunction

    junction = K3AttnComm.row_junction
    window = junction.window_rows(CAPACITY)
    rows = 8 * 2 * window

    def windows(rows, sources=2, out_norm_eps=EPS):
        staged = multimem_view(rows, H, group.group_name)
        return K3AttnComm.row_windows(
            staged, sources, eps=EPS, out_norm_eps=out_norm_eps
        )

    assert windows(rows) is None
    assert windows(rows + 8).window_rows == window and windows(rows + 8).windows == 3
    # Only partials the junction then mixes get windows.
    assert windows(rows + 8, sources=AttnResRowJunction.MAX_SOURCES + 1) is None
    assert windows(rows + 8, out_norm_eps=EPS / 2) is None


def _ordinary_bytes() -> int:
    """Bytes held by ordinary Torch CUDA allocator segments on this device."""
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == torch.cuda.current_device()
        and tuple(segment["segment_pool_id"]) == (0, 0)
    )


def _check_row_junction_survives_release() -> None:
    """One rank of eight, with memory-saver hooks: release and resume the prepared row junction."""
    from tokenspeed_kernel.ops.communication.multimem import multimem_prealloc

    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.models import kimi_k3_comm
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=20))
    world = dist.group.WORLD
    global_server_args_dict.update(enable_memory_saver=True, device="cuda")
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    # The projections' staging buffer comes from earlier preparation, not the junction's.
    with saver.named_region("runtime_states"):
        assert multimem_prealloc(CAPACITY, (H,), world.group_name)
    # The process group manager is absent here; the junction's group is the world.
    kimi_k3_comm._get_process_group = lambda ranks: world
    K3AttnComm.staged_projection = (world.group_name, CAPACITY)
    comm = K3AttnComm.__new__(K3AttnComm)
    comm.mapping = Mapping(
        rank=dist.get_rank(), world_size=8, attn_tp_size=8, moe_tp_size=8
    )
    comm.hidden_size = H
    assert comm.prepare_row_junction()
    junction = K3AttnComm.row_junction
    with saver.named_region("executor_inputs"):
        cases = [_Junction(world, kind, 8113, 9) for kind in ("attention", "moe")]
        expected = [case.snapshot(case.run(windowed=False)) for case in cases]
    tables = (junction.flag_peers, junction.column_peers, junction.ready_peers)
    pointers = [table.data_ptr() for table in tables]
    contents = [table.cpu() for table in tables]
    for cycle in range(3):
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.empty_cache()
        saver.pause()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        ordinary = _ordinary_bytes()
        live = [
            block["size"]
            for segment in torch.cuda.memory_snapshot()
            if tuple(segment["segment_pool_id"]) == (0, 0)
            for block in segment["blocks"]
            if block["state"] == "active_allocated"
        ]
        assert ordinary == 0, f"{ordinary} ordinary bytes after release {cycle}: {live}"
        saver.resume()
        assert [table.data_ptr() for table in tables] == pointers
        assert all(torch.equal(t.cpu(), c) for t, c in zip(tables, contents))
        for case, reference in zip(cases, expected):
            got = case.snapshot(case.run(windowed=True))
            torch.cuda.synchronize()
            dist.barrier()
            for name, a, b in zip(("residual", "mix", "columns"), got, reference):
                _agree(
                    a is None or _same_bits(a, b),
                    f"{name} of {case.kind} after release {cycle}",
                )
            del got
    dist.destroy_process_group()


@nvidia
@eight_ranks
def test_row_junction_state_survives_memory_release():
    memory_saver = pytest.importorskip("torch_memory_saver")
    # Preload hooks must be installed before CUDA initializes in the child.
    with memory_saver.configure_subprocess():
        # The child forms its own eight-rank group beside this module's, its rank 0 hosting the store.
        env = dict(
            os.environ,
            MASTER_PORT=str(int(os.environ["MASTER_PORT"]) + 1),
            TORCHELASTIC_USE_AGENT_STORE="False",
        )
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_kimi_k3_row_windows import "
                "_check_row_junction_survives_release; "
                "_check_row_junction_survives_release()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            env=env,
            check=True,
            timeout=900,
        )
