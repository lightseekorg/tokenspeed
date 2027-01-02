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

"""Validate K3 row-window projection and junction behavior.

A staged GEMM is stored window by window and mixed by the row junction as the
windows land.

Without a GPU, the window rule must give each CTA of half the SMs three rows
from three windows on and grow the window past sixteen of them, at the SM
counts of supported GPUs. On one GPU, ``RowWindows.project`` must store and
accumulate every row of a partial bit for bit as the unwindowed projection it
replaces, at the GPU's own window, with a window across the shorter last share
and with the most windows. On eight ranks (``torchrun --nproc-per-node=8`` or
one srun task per GPU with WORLD_SIZE, RANK, LOCAL_RANK, MASTER_ADDR and
MASTER_PORT), the o-projection and latent-up junctions mixed window by window
must keep the residual rows, every rank's mixed rows and the scattered column
blocks of the junction on the complete partial, eagerly, across replays of a
captured graph, after windows whose junction never ran, and across memory
release and resume; the launch must read the windows beside the producer
stream, which has moved on, and take only the round last opened, once.
"""

import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-1gpu", exclusive_group="process-groups")

from tokenspeed_kernel.platform import current_platform  # noqa: E402
from tokenspeed_kernel.thirdparty.cuda.attn_res import (  # noqa: E402
    AttnResRowJunction,
    RowWindowRound,
)

from tokenspeed.runtime.models.kimi_k3_comm import (  # noqa: E402
    K3AttnComm,
    ProjectedWindows,
    RowWindows,
    project_attention_partial,
)

HIDDEN_SIZE, K_O, K_L = 7168, 1536, 3584
CAPACITY = 16384
EPS = 1e-5

nvidia = pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_nvidia,
    reason="requires an NVIDIA GPU",
)
eight_ranks = pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 8, reason="requires eight ranks"
)


# (sms, rows, window rows): below three windows none; three rows per CTA of half the SMs up to sixteen windows; then larger.
_WINDOW_RULE = []
for _sms, _base in ((132, 198), (148, 222), (152, 228), (160, 240), (212, 318)):
    for _rows, _window in (
        (16 * _base, None),
        (16 * _base + 1, _base),
        (128 * _base, _base),
        (128 * _base + 1, _base + 1),
        (131072, 1024),
    ):
        _WINDOW_RULE.append((_sms, _rows, _window))


@pytest.mark.parametrize("sms, rows, window", _WINDOW_RULE)
def test_window_rule_at_its_edges(sms, rows, window):
    window_ctas = AttnResRowJunction.window_ctas_for(sms)
    # Deadlock freedom: CTA pairs on at most half the SMs.
    assert window_ctas % 2 == 0 and 2 <= window_ctas <= sms // 2
    got = AttnResRowJunction.window_rows_for(rows, window_ctas)
    assert got == window
    if got is not None:
        share = -(-rows // AttnResRowJunction.RANKS)
        assert 3 <= -(-share // got) <= AttnResRowJunction.MAX_WINDOWS


class _SignalSlots:
    """The junction's round and signal calls, for one GPU without a group."""

    def window_open(self, window_rows):
        return RowWindowRound(window_rows, torch.cuda.Event())

    def window_ready(self, window_round, window):
        pass


def _case_rows(window_rows, case):
    """Rows whose shares hold whole windows, end mid-window, or most windows."""
    if case == "whole":
        return 8 * 4 * window_rows
    if case == "crossing":
        # The last share ends 7 rows inside the last window, which then spans an 8-share and a 7-share view.
        return 8 * (3 * window_rows + window_rows // 2) - 7
    return 8 * AttnResRowJunction.MAX_WINDOWS * (window_rows + 7) + 5


@nvidia
@pytest.mark.parametrize("case", ["whole", "crossing", "most"])
def test_windows_store_the_bits_of_the_unwindowed_projection(case):
    device = torch.device("cuda", torch.cuda.current_device())
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    window_ctas = AttnResRowJunction.window_ctas_for(sms)
    rows = _case_rows(3 * window_ctas, case)
    window_rows = AttnResRowJunction.window_rows_for(rows, window_ctas)
    share = -(-rows // 8)
    windows = -(-share // window_rows)
    if case == "crossing":
        last = rows - 7 * share
        assert (windows - 1) * window_rows < last < share
    gen = torch.Generator(device=device).manual_seed(rows)
    activation = torch.randn((rows, K_O), generator=gen, device=device).bfloat16()
    weight = (
        torch.randn((HIDDEN_SIZE, K_O), generator=gen, device=device) * 0.02
    ).bfloat16()
    latent = torch.randn((rows, K_L), generator=gen, device=device).bfloat16()
    up = (
        torch.randn((HIDDEN_SIZE // 8, K_L), generator=gen, device=device) * 0.02
    ).bfloat16()
    shared = torch.randn((rows, HIDDEN_SIZE), generator=gen, device=device).bfloat16()
    expected = torch.full(
        (rows, HIDDEN_SIZE), float("nan"), dtype=torch.bfloat16, device=device
    )
    project_attention_partial(activation, weight, expected)
    stored = torch.full_like(expected, float("nan"))
    plan = RowWindows(stored, window_rows, windows, _SignalSlots())
    projected = project_attention_partial(activation, weight, plan)
    assert isinstance(projected, ProjectedWindows) and projected.partial is stored
    assert projected.window_round.window_rows == window_rows
    torch.cuda.synchronize()
    assert torch.equal(stored, expected)
    # The latent up adds into one column block of the shared partial, as addmm_ does unwindowed.
    expected = shared.clone()
    expected[:, 896:1792].addmm_(latent, up.t())
    accumulated = shared.clone()
    RowWindows(accumulated, window_rows, windows, _SignalSlots()).project(
        latent, up, accumulated[:, 896:1792], accumulate=True
    )
    torch.cuda.synchronize()
    assert torch.equal(accumulated, expected)


@pytest.fixture(scope="module")
def group():
    """Create the world group, pre-allocate multimem, and install the row junction.

    Saves ``K3AttnComm.row_junction`` and ``K3AttnComm.staged_projection`` and
    restores them after every test in the module has finished.
    """
    from tokenspeed_kernel.ops.communication.multimem import (
        multimem_available,
        multimem_prealloc,
    )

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
        if owns:
            dist.destroy_process_group()
        pytest.skip("multimem is unavailable on some rank")
    assert multimem_prealloc(CAPACITY, (HIDDEN_SIZE,), world.group_name)
    saved_junction = K3AttnComm.row_junction
    saved_projection = K3AttnComm.staged_projection
    K3AttnComm.row_junction = AttnResRowJunction(
        world, CAPACITY, HIDDEN_SIZE, timeout_ns=60_000_000_000
    )
    K3AttnComm.staged_projection = (world.group_name, CAPACITY)
    yield world
    torch.cuda.synchronize()
    K3AttnComm.row_junction = saved_junction
    K3AttnComm.staged_projection = saved_projection
    if owns:
        dist.destroy_process_group()


def _same_bits(actual, expected):
    return torch.equal(
        actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16)
    )


def _agree(ok, what):
    flag = torch.tensor([int(ok)], dtype=torch.int32, device="cuda")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    assert flag.item() == 1, f"{what} failed on some rank"


class _Junction:
    """One attention or MoE junction's inputs on this rank.

    The attention junction mixes the o-projection, the MoE one the latent-up.
    """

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
            (sources - 1, rows, HIDDEN_SIZE), generator=shared, device=device
        ).bfloat16()
        self.weights = (
            (
                torch.randn(HIDDEN_SIZE, generator=shared, device=device) * 0.05
            ).bfloat16(),
            (
                1 + 0.1 * torch.randn(HIDDEN_SIZE, generator=shared, device=device)
            ).bfloat16(),
            (
                1 + 0.1 * torch.randn(HIDDEN_SIZE, generator=shared, device=device)
            ).bfloat16(),
        )
        width = K_O if kind == "attention" else K_L
        out = HIDDEN_SIZE if kind == "attention" else HIDDEN_SIZE // 8
        self.activation = torch.randn(
            (rows, width), generator=local, device=device
        ).bfloat16()
        self.weight = (
            torch.randn((out, width), generator=local, device=device) * 0.02
        ).bfloat16()
        self.prefix = torch.randn(
            (rows, HIDDEN_SIZE), generator=shared, device=device
        ).bfloat16()
        self.shared = torch.randn(
            (rows, HIDDEN_SIZE), generator=local, device=device
        ).bfloat16()
        self.staged = multimem_view(rows, HIDDEN_SIZE, group.group_name)
        self.residual = torch.empty_like(self.prefix)

    def run(self, windowed, *, mixed, before_mix=None):
        """The junction's residual rows and mix, the GEMM windowed or whole.

        Without ``mixed`` only the GEMM runs, as if the junction launch never came;
        ``before_mix`` runs on the producer stream between the GEMM and the launch.

        Returns:
            ``(residual, hidden, columns)``: the residual rows, the mix, and the
            attention junction's column blocks (None for the MoE one), or None
            without ``mixed``.
        """
        attention = self.kind == "attention"
        windows = (
            K3AttnComm.row_windows(self.staged, self.sources, eps=EPS, out_norm_eps=EPS)
            if windowed
            else None
        )
        assert (windows is not None) == windowed
        # A row read before its window lands reads NaN.
        self.staged.fill_(float("nan"))
        window_round = None
        if attention:
            self.residual.copy_(self.prefix)
            projected = project_attention_partial(
                self.activation,
                self.weight,
                self.staged if windows is None else windows,
            )
            if windows is not None:
                window_round = projected.window_round
        else:
            self.staged.copy_(self.shared)
            block = self.staged[:, dist.get_rank() * (HIDDEN_SIZE // 8) :][
                :, : HIDDEN_SIZE // 8
            ]
            if windows is None:
                block.addmm_(self.activation, self.weight.t())
            else:
                window_round = windows.project(
                    self.activation, self.weight, block, accumulate=True
                )
        if not mixed:
            return None
        if before_mix is not None:
            before_mix()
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
            window_round=window_round,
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
    expected = junction.snapshot(junction.run(windowed=False, mixed=True))
    torch.cuda.synchronize()
    what = f"{kind}, {rows} rows, {sources} sources"
    for launch in range(2):
        got = junction.snapshot(junction.run(windowed=True, mixed=True))
        torch.cuda.synchronize()
        dist.barrier()
        for name, actual, expected_part in zip(
            ("residual", "mix", "columns"), got, expected
        ):
            _agree(
                actual is None or _same_bits(actual, expected_part),
                f"{name} of launch {launch} at {what}",
            )
    # Captured, the windows and the junction replay as they ran eagerly.
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        junction.run(windowed=True, mixed=True)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    dist.barrier()
    with torch.cuda.graph(graph):
        outputs = junction.run(windowed=True, mixed=True)
    for replay in range(3):
        graph.replay()
        torch.cuda.synchronize()
        dist.barrier()
        for name, actual, expected_part in zip(
            ("residual", "mix", "columns"), outputs, expected
        ):
            _agree(
                actual is None or _same_bits(actual, expected_part),
                f"{name} of replay {replay} at {what}",
            )


@nvidia
@eight_ranks
@pytest.mark.parametrize("kind", ["attention", "moe"])
def test_windows_whose_junction_never_ran_do_not_satisfy_the_next(group, kind):
    junction = _Junction(group, kind, 8113, 9)
    expected = junction.snapshot(junction.run(windowed=False, mixed=True))
    # The windows of a forward that stopped before its junction stay signalled.
    junction.run(windowed=True, mixed=False)
    torch.cuda.synchronize()
    dist.barrier()
    got = junction.snapshot(junction.run(windowed=True, mixed=True))
    torch.cuda.synchronize()
    dist.barrier()
    for name, actual, expected_part in zip(
        ("residual", "mix", "columns"), got, expected
    ):
        _agree(
            actual is None or _same_bits(actual, expected_part),
            f"{name} of {kind} after a skipped junction",
        )


@nvidia
@eight_ranks
@pytest.mark.parametrize("kind", ["attention", "moe"])
def test_the_launch_takes_the_windows_beside_the_producer_stream(group, kind):
    """Only a launch beside the producer reads the windows before they spoil.

    The producer stream sleeps after its windows, then spoils the partial.
    """
    junction = _Junction(group, kind, 8113, 9)
    expected = junction.snapshot(junction.run(windowed=False, mixed=True))

    def spoil():
        torch.cuda._sleep(400_000_000)
        junction.staged.fill_(float("nan"))

    got = junction.snapshot(junction.run(windowed=True, mixed=True, before_mix=spoil))
    torch.cuda.synchronize()
    dist.barrier()
    _agree(bool(torch.isnan(junction.staged).all()), f"the spoiled {kind} partial")
    for name, actual, expected_part in zip(
        ("residual", "mix", "columns"), got, expected
    ):
        _agree(
            actual is None or _same_bits(actual, expected_part),
            f"{name} of {kind} beside the producer",
        )


@nvidia
@eight_ranks
@pytest.mark.parametrize("seed, next_round", [(2**32 - 1, 2**32), (-1, 1)])
def test_rounds_past_32_bits_and_past_a_wrap_wait_for_their_windows(
    group, seed, next_round
):
    """Rounds are neither truncated to 32 bits nor wrapped onto 0.

    Over slots never signalled, either one would not wait.
    """
    case = _Junction(group, "attention", 8113, 9)
    expected = case.snapshot(case.run(windowed=False, mixed=True))
    junction = K3AttnComm.row_junction
    junction.ready.zero_()
    junction.ready[-1:].fill_(seed)
    torch.cuda.synchronize()
    dist.barrier()
    got = case.snapshot(case.run(windowed=True, mixed=True))
    torch.cuda.synchronize()
    dist.barrier()
    _agree(int(junction.ready[-1].item()) == next_round, f"the round after {seed}")
    for name, actual, expected_part in zip(
        ("residual", "mix", "columns"), got, expected
    ):
        _agree(
            actual is None or _same_bits(actual, expected_part),
            f"{name} after round {seed}",
        )


@nvidia
@eight_ranks
def test_a_launch_takes_only_the_round_last_opened_once(group):
    case = _Junction(group, "attention", 8113, 9)
    junction = K3AttnComm.row_junction
    case.residual.copy_(case.prefix)
    replaced = junction.window_open(junction.window_rows(case.rows))
    windows = K3AttnComm.row_windows(
        case.staged, case.sources, eps=EPS, out_norm_eps=EPS
    )
    projected = project_attention_partial(case.activation, case.weight, windows)

    def mix(window_round):
        return K3AttnComm.mix_rows(
            case.staged,
            case.residual,
            case.blocks,
            case.sources - 1,
            case.weights,
            eps=EPS,
            out_norm_eps=EPS,
            block_write_idx=-1,
            residual_is_sharded=False,
            scatter_columns=True,
            window_round=window_round,
        )

    with pytest.raises(ValueError, match="last opened"):
        junction.window_ready(replaced, 0)
    with pytest.raises(ValueError, match="last opened"):
        mix(replaced)
    mix(projected.window_round)
    with pytest.raises(ValueError, match="last opened"):
        mix(projected.window_round)
    torch.cuda.synchronize()
    dist.barrier()


@nvidia
@eight_ranks
def test_windows_need_three_windows_and_a_junction_that_mixes_them(group):
    from tokenspeed_kernel.ops.communication.multimem import multimem_view

    junction = K3AttnComm.row_junction
    window = junction.window_rows(CAPACITY)
    rows = 8 * 2 * window

    def windows(rows, *, sources, out_norm_eps):
        staged = multimem_view(rows, HIDDEN_SIZE, group.group_name)
        return K3AttnComm.row_windows(
            staged, sources, eps=EPS, out_norm_eps=out_norm_eps
        )

    assert windows(rows, sources=2, out_norm_eps=EPS) is None
    nominal = windows(rows + 8, sources=2, out_norm_eps=EPS)
    assert nominal.window_rows == window and nominal.windows == 3
    # Only partials the junction then mixes get windows.
    assert (
        windows(rows + 8, sources=AttnResRowJunction.MAX_SOURCES + 1, out_norm_eps=EPS)
        is None
    )
    assert windows(rows + 8, sources=2, out_norm_eps=EPS / 2) is None


def _ordinary_bytes() -> int:
    """Bytes held by ordinary Torch CUDA allocator segments on this device."""
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == torch.cuda.current_device()
        and tuple(segment["segment_pool_id"]) == (0, 0)
    )


def _owned_rows_run(junction, inputs):
    """One attention and one MoE owned-row launch and a gather of the residual, from fresh residual rows."""
    partial, prefix, blocks, weights = inputs
    first, count = junction.owned_rows(partial.shape[0], dist.get_rank())
    residual = prefix[first : first + count].clone()
    num_blocks = blocks.shape[0]
    attention = junction.mix_owned(
        partial, 0, residual, True, blocks, num_blocks, *weights, EPS, True
    ).clone()
    columns = junction.columns[: partial.shape[0]].clone()
    moe = junction.mix_owned(
        partial, 1, residual, False, blocks, num_blocks, *weights, EPS, False
    ).clone()
    gathered = junction.gather_owned(residual, partial.shape[0], 0)
    return attention, columns, moe, residual, gathered


def _check_row_junction_survives_release() -> None:
    """Release and resume the prepared row and owned-row junctions on one rank of eight.

    The rank runs with the memory-saver hooks.
    """
    from tokenspeed_kernel.ops.communication.fabric import gather_fabric_map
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
    # The junction's probe reads the fabric map a server gathers at distributed initialization.
    gather_fabric_map()
    world = dist.group.WORLD
    global_server_args_dict.update(enable_memory_saver=True, device="cuda")
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    # The projections' staging buffer comes from earlier preparation, not the junction's.
    with saver.named_region("runtime_states"):
        assert multimem_prealloc(CAPACITY, (HIDDEN_SIZE,), world.group_name)
    # The process group manager is absent here; the junction's group is the world.
    kimi_k3_comm._get_process_group = lambda ranks: world
    K3AttnComm.staged_projection = (world.group_name, CAPACITY)
    comm = K3AttnComm.__new__(K3AttnComm)
    comm.mapping = Mapping(
        rank=dist.get_rank(), world_size=8, attn_tp_size=8, moe_tp_size=8
    )
    comm.hidden_size = HIDDEN_SIZE
    assert comm.prepare_row_junction()
    junction = K3AttnComm.row_junction
    assert comm.prepare_attnres_junction(1024)
    owned = K3AttnComm.attnres_junction
    with saver.named_region("executor_inputs"):
        cases = [_Junction(world, kind, 8113, 9) for kind in ("attention", "moe")]
        expected = [
            case.snapshot(case.run(windowed=False, mixed=True)) for case in cases
        ]
        shared = torch.Generator(device=device).manual_seed(1021)
        local = torch.Generator(device=device).manual_seed(1022 + dist.get_rank())
        owned_inputs = (
            (
                torch.randn((1021, HIDDEN_SIZE), generator=local, device=device) * 0.3
            ).bfloat16(),
            torch.randn(
                (1021, HIDDEN_SIZE), generator=shared, device=device
            ).bfloat16(),
            torch.randn(
                (8, 1021, HIDDEN_SIZE), generator=shared, device=device
            ).bfloat16(),
            tuple(
                (
                    1 + 0.1 * torch.randn(HIDDEN_SIZE, generator=shared, device=device)
                ).bfloat16()
                for _ in range(3)
            ),
        )
        owned_expected = _owned_rows_run(owned, owned_inputs)
    tables = (
        junction.flag_peers,
        junction.column_peers,
        junction.ready_peers,
        junction.gathered_peers,
    )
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
        live = []
        for segment in torch.cuda.memory_snapshot():
            if tuple(segment["segment_pool_id"]) != (0, 0):
                continue
            for block in segment["blocks"]:
                if block["state"] == "active_allocated":
                    live.append(block["size"])
        assert ordinary == 0, f"{ordinary} ordinary bytes after release {cycle}: {live}"
        saver.resume()
        assert [table.data_ptr() for table in tables] == pointers
        assert all(torch.equal(t.cpu(), c) for t, c in zip(tables, contents))
        for case, reference in zip(cases, expected):
            got = case.snapshot(case.run(windowed=True, mixed=True))
            torch.cuda.synchronize()
            dist.barrier()
            for name, actual, expected_part in zip(
                ("residual", "mix", "columns"), got, reference
            ):
                _agree(
                    actual is None or _same_bits(actual, expected_part),
                    f"{name} of {case.kind} after release {cycle}",
                )
            del got
        owned_got = _owned_rows_run(owned, owned_inputs)
        torch.cuda.synchronize()
        for name, actual, expected_part in zip(
            ("attention mix", "columns", "moe mix", "residual", "gather"),
            owned_got,
            owned_expected,
        ):
            _agree(
                _same_bits(actual, expected_part),
                f"owned-row {name} after release {cycle}",
            )
        del owned_got, actual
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
