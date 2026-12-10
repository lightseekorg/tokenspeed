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

"""The row-owned AttnRes junction against the multimem all-reduce and attn_res_fwd, bit for bit, at TP8 H7168.

Each rank's residual rows, every rank's mixed rows and the scattered residual
column blocks must equal the staged multimem all-reduce followed by
``attn_res_fwd_packed`` over every row: with and without a delta, for 2 to 12
sources, with partials whose sums round in FP32, at row counts that leave ranks
without rows, split unevenly, or give the grid one row per CTA and one more.
Before a block-write layer each rank's sums land in its rows of the snapshot
slot, as the all-reduce and the snapshot copy leave them. A launch that takes
the partial's row windows as every rank signals them must match one launch on
the complete partial, and must wait for its own round's windows when signals
of a round whose launch never ran are still in place, and when rounds pass
2**32 or wrap; when no rank signals, or a peer never launches, its bounded
waits stop the process. The row gather must
return every rank's rows. Under load (many rows per CTA at
capacity, 12 sources), every rank's copy of the mix must stay the mix of the
residual rows the ranks kept, launch after launch, without the column blocks
and with them. A wrong copy prints, per bad row, which
known value its wrong 16-byte vectors hold, and rank 0 prints how every rank's
copy and reference of that row compare. Run with 8 ranks, for example
``torchrun --nproc-per-node=8`` or one srun task per GPU with WORLD_SIZE, RANK,
LOCAL_RANK, MASTER_ADDR and MASTER_PORT set.
"""

import json
import os
import subprocess
import sys
import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.communication.multimem import (
    multimem_all_reduce_staged,
    multimem_available,
    multimem_multicast_address,
    multimem_stage,
)
from tokenspeed_kernel.ops.residual import attn_res_fwd
from tokenspeed_kernel.thirdparty.cuda.attn_res import (
    AttnResRowJunction,
    attn_res_fwd_packed,
)

H = 7168
CAPACITY = 16384
EPS = 1e-6
SMS = (
    torch.cuda.get_device_properties(0).multi_processor_count
    if torch.cuda.is_available()
    else 148
)
# Ranks without rows, an uneven split, one row per CTA (half the SMs) and one more, and capacity.
ROWS = [9, 2047, 8 * (SMS // 2), 8 * (SMS // 2) + 1, 8113, CAPACITY]
# 64 CTAs give each CTA 32 rows at capacity, more than the 27 of a 152-SM GPU's half-SM grid.
LOADED_CTAS = CAPACITY // AttnResRowJunction.RANKS // 32
# A window wait that outlasts this traps.
TIMEOUT_NS = 60_000_000_000
# At most this many rows bad on some rank get every rank's copy printed.
COMPARED_ROWS = 16

pytestmark = pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 8, reason="requires eight ranks"
)


@pytest.fixture(scope="module")
def group():
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    owns = not dist.is_initialized()
    if owns:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=20))
    supported = torch.tensor(
        [int(multimem_available())], dtype=torch.int32, device=device
    )
    dist.all_reduce(supported, op=dist.ReduceOp.MIN)
    if not supported.item():
        pytest.skip("multimem is unavailable on some rank")
    yield dist.group.WORLD
    torch.cuda.synchronize()
    if owns:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def junction(group):
    return AttnResRowJunction(group, CAPACITY, H, timeout_ns=TIMEOUT_NS)


@pytest.fixture(scope="module")
def loaded_junction(group):
    junction = AttnResRowJunction(group, CAPACITY, H, timeout_ns=TIMEOUT_NS)
    junction.flag_ctas = LOADED_CTAS
    return junction


def _inputs(rows, sources, seed, spread):
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(seed)
    blocks = torch.randn((sources - 1, rows, H), generator=gen, device=device)
    prefix = torch.randn((rows, H), generator=gen, device=device)
    weights = (
        torch.randn(H, generator=gen, device=device) * 0.05,
        1 + 0.1 * torch.randn(H, generator=gen, device=device),
        1 + 0.1 * torch.randn(H, generator=gen, device=device),
    )
    local = torch.Generator(device=device).manual_seed(seed + 1 + dist.get_rank())
    partial = torch.randn((rows, H), generator=local, device=device) * 0.3
    # Exponents apart by up to 2^spread make the FP32 sums round, so their order shows.
    exponents = torch.randint(-spread, 1, (rows, H), generator=local, device=device)
    partial = (partial * torch.exp2(exponents.float())).to(torch.bfloat16)
    partial[0, :16] = -0.0
    bf16 = (t.to(torch.bfloat16) for t in (blocks, prefix, *weights))
    blocks, prefix, *weights = bf16
    return blocks, prefix, tuple(weights), partial


def _reference(group_name, partial, prefix, blocks, weights, has_delta):
    staged = multimem_stage(partial, group_name)
    reduced = multimem_all_reduce_staged(staged, group_name).clone()
    residual = prefix.clone() if has_delta else reduced
    mixed = attn_res_fwd_packed(
        residual[:, None],
        blocks[:, :, None],
        weights[0],
        weights[1],
        EPS,
        out_norm_weight=weights[2],
        delta=reduced[:, None] if has_delta else None,
        num_blocks=blocks.shape[0],
    )
    return residual, mixed[:, 0]


def _on_every_rank(ok):
    flag = torch.tensor([int(ok)], dtype=torch.int32, device="cuda")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return flag.item() == 1


def _agree(ok, what):
    assert _on_every_rank(ok), f"{what} failed on some rank"


def _same_bits(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def _vectors(rows):
    """BF16 ``[n, H]`` rows as their 16-byte vectors, ``[n, H / 8, 2]`` int64."""
    return rows.contiguous().view(torch.int64).view(rows.shape[0], H // 8, 2)


def _hex(vector):
    """A 16-byte vector's eight BF16 values as hex, first column first."""
    return " ".join(f"{v & 0xFFFF:04x}" for v in vector.tolist())


def _groups(rows):
    """Per rank, the first rank whose row of ``rows`` (``[ranks, H]``) is bitwise equal."""
    return [
        next(s for s in range(rows.shape[0]) if torch.equal(rows[s], rows[r]))
        for r in range(rows.shape[0])
    ]


def _compare_ranks(copy, expected, before, rows_per_rank, launch):
    """Rank 0 prints how the ranks' copies and references of rows bad anywhere compare; collective.

    Gathered through NCCL, so a copy that differs from the other ranks' copies
    of the same row went wrong on its way to that rank, a reference that
    differs went wrong on that rank, and copies that agree but differ from
    every reference were mixed wrong once, by the row's owner.
    """
    bad = torch.nonzero(
        (copy.view(torch.int16) != expected.view(torch.int16)).any(dim=1)
    )
    local = torch.full((COMPARED_ROWS,), -1, dtype=torch.int64, device=copy.device)
    local[: min(bad.shape[0], COMPARED_ROWS)] = bad.flatten()[:COMPARED_ROWS]
    every = local.new_empty((AttnResRowJunction.RANKS * COMPARED_ROWS,))
    dist.all_gather_into_tensor(every, local)
    union = sorted(set(every.tolist()) - {-1})[:COMPARED_ROWS]
    index = torch.tensor(union, dtype=torch.int64, device=copy.device)
    mine = torch.stack((copy[index], expected[index], before[index]))
    gathered = mine.new_empty((AttnResRowJunction.RANKS, *mine.shape))
    dist.all_gather_into_tensor(gathered, mine)
    if dist.get_rank() != 0:
        return
    for i, row in enumerate(union):
        copies, references, pre_launch = (
            gathered[:, k, i].view(torch.int16) for k in range(3)
        )
        wrong = copies != references
        values = gathered[:, 0, i].float()
        report = {
            "launch": launch,
            "row": row,
            "owner": row // rows_per_rank,
            "copy_groups": _groups(copies),
            "reference_groups": _groups(references),
            "bad_elements": wrong.sum(dim=1).tolist(),
            "bad_equal_pre_launch": (wrong & (copies == pre_launch)).sum(1).tolist(),
            "bad_max_abs": [
                float(values[r][wrong[r]].abs().max()) if wrong[r].any() else 0.0
                for r in range(values.shape[0])
            ],
            "row_max_abs": float(gathered[:, 1, i].float().abs().max()),
            "bad_nonfinite": int((~torch.isfinite(values) & wrong).sum()),
        }
        first_wrong = next(r for r in range(wrong.shape[0]) if wrong[r].any())
        bad_vectors = wrong[first_wrong].view(-1, 8).any(dim=1)
        vectors = torch.nonzero(bad_vectors).flatten()[:2]
        report["sample"] = [
            {
                "rank": first_wrong,
                "vector": int(v),
                "copy": _hex(copies[first_wrong].view(-1, 8)[v]),
                "reference": _hex(references[first_wrong].view(-1, 8)[v]),
                "pre_launch": _hex(pre_launch[first_wrong].view(-1, 8)[v]),
            }
            for v in vectors.tolist()
        ]
        print(f"row junction ranks: {json.dumps(report)}", flush=True)


def _diagnose(hidden, expected, known, rows_per_rank, ctas, launch):
    """Print, per row whose copy differs from ``expected``, what its wrong vectors hold; collective.

    ``known`` maps a name to a ``[rows, H]`` tensor (or None) to compare the
    same row against; the neighbouring rows of ``expected`` (the row before and
    after, the owner CTA's previous and next row, and the same row of the
    neighbouring ranks) are compared too, and each ``known`` tensor and
    ``expected`` are searched whole for the wrong vectors' two 8-byte halves.
    Reads ``hidden`` again after a pause: vectors that changed landed after the
    launch and the barriers. Then compares the rows bad on any rank across
    ranks, as :func:`_compare_ranks`.
    """
    first_read = hidden.clone()
    time.sleep(0.2)
    torch.cuda.synchronize()
    again = hidden.clone()
    rows = expected.shape[0]
    bad_rows = torch.nonzero(
        (first_read.view(torch.int16) != expected.view(torch.int16)).any(dim=1)
    ).flatten()
    for row in bad_rows.tolist():
        got = _vectors(first_read[row : row + 1])[0]
        later = _vectors(again[row : row + 1])[0]
        want = _vectors(expected[row : row + 1])[0]
        bad = (got != want).any(dim=1)
        elements = first_read[row].view(torch.int16) != expected[row].view(torch.int16)
        report = {
            "rank": dist.get_rank(),
            "launch": launch,
            "row": row,
            "owner": row // rows_per_rank,
            "bad_elements": int(elements.sum()),
            "bad_vectors": int(bad.sum()),
            "changed_after_check": int((bad & (got != later).any(dim=1)).sum()),
            "right_after_pause": int((bad & (later == want).all(dim=1)).sum()),
        }
        offsets = {
            "row-1": -1,
            "row+1": 1,
            "cta-prev": -ctas,
            "cta-next": ctas,
            "rank-prev": -rows_per_rank,
            "rank-next": rows_per_rank,
        }
        candidates = dict(known)
        for name, offset in offsets.items():
            other = row + offset
            candidates[f"expected[{name}]"] = (
                expected[other : other + 1] if 0 <= other < rows else None
            )
        for name, tensor in candidates.items():
            if tensor is None:
                continue
            reference = tensor[row : row + 1] if tensor.shape[0] == rows else tensor
            same = (got == _vectors(reference)[0]).all(dim=1)
            report[name] = int((bad & same).sum())
        searched = {name: t for name, t in known.items() if t is not None}
        for name, tensor in {**searched, "expected": expected}.items():
            words = tensor.contiguous().view(torch.int64).flatten()
            found = torch.isin(got[bad], words).all(dim=1)
            report[f"anywhere in {name}"] = int(found.sum())
        print(f"row junction diagnosis: {json.dumps(report)}", flush=True)
    _compare_ranks(first_read, expected, known["pre-launch"], rows_per_rank, launch)


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("sources", [2, 5, 9, 12])
@pytest.mark.parametrize("has_delta", [True, False])
@pytest.mark.parametrize("spread", [0, 24])
def test_row_junction_keeps_the_bits_of_the_all_reduce_and_attn_res(
    group, junction, rows, sources, has_delta, spread
):
    blocks, prefix, weights, partial = _inputs(
        rows, sources, 10 * rows + sources, spread
    )
    residual, mixed = _reference(
        group.group_name, partial, prefix, blocks, weights, has_delta
    )
    first, count = AttnResRowJunction.owned_rows(rows, dist.get_rank())
    width = H // AttnResRowJunction.RANKS
    expected_columns = residual[
        :, dist.get_rank() * width : (dist.get_rank() + 1) * width
    ]
    for scatter in (True, False):
        torch.cuda.synchronize()
        before = junction.hidden[:rows].clone()
        junction.columns.fill_(0)
        layer = (
            prefix[first : first + count].clone()
            if has_delta
            else torch.empty((count, H), dtype=torch.bfloat16, device=prefix.device)
        )
        staged = multimem_stage(partial, group.group_name)
        hidden = junction(
            staged,
            multimem_multicast_address(staged, group.group_name),
            layer,
            has_delta,
            blocks,
            sources - 1,
            *weights,
            EPS,
            scatter_columns=scatter,
            window_round=None,
        )
        torch.cuda.synchronize()
        dist.barrier()
        what = f"{rows} rows, {sources} sources, delta {has_delta}, spread {spread}, scatter {scatter}"
        _agree(
            _same_bits(layer, residual[first : first + count]), f"residual at {what}"
        )
        mixed_ok = _same_bits(hidden, mixed)
        if not _on_every_rank(mixed_ok):
            _diagnose(
                hidden,
                mixed,
                {"pre-launch": before, "residual": residual, "partial": partial},
                -(-rows // AttnResRowJunction.RANKS),
                min(SMS // 2, -(-rows // AttnResRowJunction.RANKS)),
                f"{what}",
            )
        _agree(mixed_ok, f"mix at {what}")
        columns = junction.columns[:rows]
        _agree(
            _same_bits(columns, expected_columns) == scatter,
            f"columns at {what}",
        )


@pytest.mark.parametrize("rows", [9, 2047, 8113, CAPACITY])
@pytest.mark.parametrize("sources", [2, 9, 12])
def test_row_junction_writes_the_block_snapshot(group, junction, rows, sources):
    blocks, _, weights, partial = _inputs(rows, sources, 30 * rows + sources, 24)
    valid = sources - 1
    # The write slot and the slot past it hold values the junction must neither read nor keep.
    unused = torch.randn((2, rows, H), device=blocks.device).to(torch.bfloat16)
    storage = torch.cat((blocks, unused))
    staged = multimem_stage(partial, group.group_name)
    reduced = multimem_all_reduce_staged(staged, group.group_name).clone()
    # The separate path: the all-reduce, then the mix that copies the snapshot.
    expected = storage.clone()
    mixed = attn_res_fwd(
        reduced.clone(),
        expected,
        weights[0],
        weights[1],
        EPS,
        out_norm_weight=weights[2],
        num_valid_blocks=valid,
        block_write_idx=valid,
    )
    first, count = AttnResRowJunction.owned_rows(rows, dist.get_rank())
    written = storage.clone()
    staged = multimem_stage(partial, group.group_name)
    hidden = junction(
        staged,
        multimem_multicast_address(staged, group.group_name),
        written[valid, first : first + count],
        False,
        written,
        valid,
        *weights,
        EPS,
        scatter_columns=False,
        window_round=None,
    )
    torch.cuda.synchronize()
    dist.barrier()
    what = f"{rows} rows, {sources} sources"
    _agree(_same_bits(expected[valid], reduced), f"separate snapshot at {what}")
    # This rank's rows of the slot take the sums; every other stored row stays.
    expected[valid] = storage[valid]
    expected[valid, first : first + count] = reduced[first : first + count]
    _agree(_same_bits(written, expected), f"snapshots at {what}")
    _agree(_same_bits(hidden, mixed), f"mix at {what}")


def _store_windows(junction, staged, partial, window_rows, late=False):
    """Open a round and store ``partial`` into ``staged`` window by window, signalling each; ``late`` first sleeps."""
    rows = partial.shape[0]
    share = -(-rows // AttnResRowJunction.RANKS)
    window_round = junction.window_open(window_rows)
    if late:
        torch.cuda._sleep(40_000_000)
    for window in range(-(-share // window_rows)):
        for owner in range(AttnResRowJunction.RANKS):
            begin = min(owner * share + window * window_rows, rows)
            end = min(owner * share + min((window + 1) * window_rows, share), rows)
            staged[begin:end] = partial[begin:end]
        junction.window_ready(window_round, window)
    return window_round


@pytest.mark.parametrize("rows", [8113, CAPACITY])
@pytest.mark.parametrize("most_windows", [True, False])
@pytest.mark.parametrize("sources", [2, 12])
@pytest.mark.parametrize("has_delta", [True, False])
def test_windows_landing_beside_the_launch_keep_its_bits(
    group, junction, rows, most_windows, sources, has_delta
):
    """A launch that takes each window as every rank signals it, from a side stream, matches the whole partial's."""
    share = -(-rows // AttnResRowJunction.RANKS)
    window_rows = (
        -(-share // AttnResRowJunction.MAX_WINDOWS)
        if most_windows
        else junction.window_rows(rows)
    )
    blocks, prefix, weights, partial = _inputs(rows, sources, 40 * rows + sources, 24)
    residual, mixed = _reference(
        group.group_name, partial, prefix, blocks, weights, has_delta
    )
    first, count = AttnResRowJunction.owned_rows(rows, dist.get_rank())
    width = H // AttnResRowJunction.RANKS
    layer = (
        prefix[first : first + count].clone()
        if has_delta
        else torch.empty((count, H), dtype=torch.bfloat16, device=prefix.device)
    )
    staged = multimem_stage(torch.zeros_like(partial), group.group_name)
    torch.cuda.synchronize()
    dist.barrier()
    window_round = _store_windows(junction, staged, partial, window_rows)
    hidden = junction(
        staged,
        multimem_multicast_address(staged, group.group_name),
        layer,
        has_delta,
        blocks,
        sources - 1,
        *weights,
        EPS,
        scatter_columns=True,
        window_round=window_round,
    )
    torch.cuda.synchronize()
    dist.barrier()
    what = (
        f"{rows} rows, windows of {window_rows}, {sources} sources, delta {has_delta}"
    )
    _agree(_same_bits(layer, residual[first : first + count]), f"residual at {what}")
    _agree(_same_bits(hidden, mixed), f"mix at {what}")
    columns = junction.columns[:rows]
    _agree(
        _same_bits(
            columns,
            residual[:, dist.get_rank() * width : (dist.get_rank() + 1) * width],
        ),
        f"columns at {what}",
    )


@pytest.mark.parametrize("signalled", [4, 2])
def test_signals_of_a_round_without_its_launch_satisfy_no_later_launch(
    group, junction, signalled
):
    """A launch waits for its own round's windows, though a round whose launch never ran signalled them all."""
    rows, sources = 8113, 2
    window_rows = junction.window_rows(rows)
    blocks, prefix, weights, partial = _inputs(rows, sources, 77, 24)
    residual, mixed = _reference(
        group.group_name, partial, prefix, blocks, weights, True
    )
    first, count = AttnResRowJunction.owned_rows(rows, dist.get_rank())
    staged = multimem_stage(partial, group.group_name)
    # A round whose launch never runs: its first windows signalled over a complete partial.
    stale = junction.window_open(window_rows)
    for window in range(signalled):
        junction.window_ready(stale, window)
    torch.cuda.synchronize()
    dist.barrier()
    # The next round's rows land late, after its launch started: NaN until then.
    staged.fill_(float("nan"))
    layer = prefix[first : first + count].clone()
    window_round = _store_windows(junction, staged, partial, window_rows, late=True)
    hidden = junction(
        staged,
        multimem_multicast_address(staged, group.group_name),
        layer,
        True,
        blocks,
        sources - 1,
        *weights,
        EPS,
        scatter_columns=False,
        window_round=window_round,
    )
    torch.cuda.synchronize()
    dist.barrier()
    what = f"after a round of {signalled} signalled windows without its launch"
    _agree(_same_bits(layer, residual[first : first + count]), f"residual {what}")
    _agree(_same_bits(hidden, mixed), f"mix {what}")


@pytest.mark.parametrize(
    "seed, rounds",
    [(2**32 - 2, (2**32 - 1, 2**32, 2**32 + 1)), (-2, (-1, 1, 2))],
)
def test_rounds_past_32_bits_and_past_a_wrap_wait_for_their_own_windows(
    group, junction, seed, rounds
):
    """Every rank's round seeded below 2**32, or below the 64-bit wrap that skips 0: each launch still waits for its windows."""
    rows, sources = 8113, 2
    window_rows = junction.window_rows(rows)
    blocks, prefix, weights, partial = _inputs(rows, sources, 91, 24)
    residual, mixed = _reference(
        group.group_name, partial, prefix, blocks, weights, True
    )
    first, count = AttnResRowJunction.owned_rows(rows, dist.get_rank())
    staged = multimem_stage(partial, group.group_name)
    junction.ready[-1:].fill_(seed)
    # A round truncated to 32 bits, or a wrap onto 0, would find these slots already signalled.
    for launch, decoy in enumerate((0, 0, 1)):
        junction.ready[:-1].fill_(decoy)
        torch.cuda.synchronize()
        dist.barrier()
        staged.fill_(float("nan"))
        layer = prefix[first : first + count].clone()
        window_round = _store_windows(junction, staged, partial, window_rows, late=True)
        hidden = junction(
            staged,
            multimem_multicast_address(staged, group.group_name),
            layer,
            True,
            blocks,
            sources - 1,
            *weights,
            EPS,
            scatter_columns=False,
            window_round=window_round,
        )
        torch.cuda.synchronize()
        dist.barrier()
        what = f"launch {launch} after round {seed}"
        _agree(int(junction.ready[-1].item()) == rounds[launch], f"round of {what}")
        _agree(
            _same_bits(layer, residual[first : first + count]), f"residual of {what}"
        )
        _agree(_same_bits(hidden, mixed), f"mix of {what}")


def _wait_for_what_never_comes(missing: str) -> None:
    """One rank of eight: a launch waits for windows no rank signals, or for rank 7, which signals all but never launches."""
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=5))
    world = dist.group.WORLD
    rows = 8113
    junction = AttnResRowJunction(world, rows, H, timeout_ns=200_000_000)
    blocks, prefix, weights, partial = _inputs(rows, 2, 5, 0)
    first, count = AttnResRowJunction.owned_rows(rows, dist.get_rank())
    staged = multimem_stage(partial, world.group_name)
    torch.cuda.synchronize()
    dist.barrier()
    window_rows = junction.window_rows(rows)
    if missing == "windows":
        window_round = junction.window_open(window_rows)
    else:
        window_round = _store_windows(junction, staged, partial, window_rows)
        if dist.get_rank() == 7:
            torch.cuda.synchronize()
            # Outlives its peers' bound, then leaves without tearing anything down.
            time.sleep(20)
            os._exit(0)
    junction(
        staged,
        multimem_multicast_address(staged, world.group_name),
        prefix[first : first + count].clone(),
        True,
        blocks,
        1,
        *weights,
        EPS,
        scatter_columns=False,
        window_round=window_round,
    )
    torch.cuda.synchronize()


@pytest.mark.parametrize("missing", ["windows", "launch"])
def test_a_launch_waiting_for_what_never_comes_stops_the_process(group, missing):
    """A missing producer or a peer that never launches gives a GPU error within the bound, not a hang."""
    code = (
        "import importlib.util; "
        f"spec = importlib.util.spec_from_file_location('rows', {__file__!r}); "
        "module = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(module); "
        f"module._wait_for_what_never_comes({missing!r})"
    )
    # The child forms its own eight-rank group beside this module's, its rank 0 hosting the store.
    env = dict(
        os.environ,
        MASTER_PORT=str(int(os.environ["MASTER_PORT"]) + 2 + (missing == "launch")),
        TORCHELASTIC_USE_AGENT_STORE="False",
    )
    child = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    trapped = child.returncode != 0 and any(
        error in child.stderr
        for error in ("unspecified launch failure", "illegal instruction")
    )
    # The rank that never launches leaves cleanly; every rank that waits traps.
    absent = missing == "launch" and dist.get_rank() == 7
    _agree(
        child.returncode == 0 if absent else trapped,
        f"a trap of the wait (exit {child.returncode}: {child.stderr[-300:]})",
    )


def test_owned_rows_partition_every_row():
    for rows in (1, 7, 9, 2047, 8113, 8192):
        spans = [AttnResRowJunction.owned_rows(rows, r) for r in range(8)]
        assert sum(count for _, count in spans) == rows
        assert all(spans[r][0] + spans[r][1] == spans[r + 1][0] for r in range(7))


@pytest.mark.parametrize("rows", ROWS)
def test_gather_returns_every_rank_rows(group, junction, rows):
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(rows)
    full = torch.randn((rows, H), generator=gen, device=device).to(torch.bfloat16)
    first, count = AttnResRowJunction.owned_rows(rows, dist.get_rank())
    junction.gathered.fill_(0)
    gathered = junction.gather(full[first : first + count].clone(), rows)
    torch.cuda.synchronize()
    dist.barrier()
    _agree(_same_bits(gathered, full), f"gather of {rows} rows")


@pytest.mark.parametrize(
    "variant",
    ["no-columns", "columns"],
)
@pytest.mark.parametrize("has_delta", [False, True])
def test_every_rank_keeps_every_mixed_row_under_load(
    group, loaded_junction, has_delta, variant
):
    rows, sources = CAPACITY, 12
    blocks, prefix, weights, _ = _inputs(rows, sources, 5, 0)
    rank = dist.get_rank()
    first, count = AttnResRowJunction.owned_rows(rows, rank)
    share = -(-rows // AttnResRowJunction.RANKS)
    width = H // AttnResRowJunction.RANKS
    previous = None
    for launch in range(8):
        local = torch.Generator(device=prefix.device).manual_seed(100 * launch + rank)
        partial = torch.randn((rows, H), generator=local, device=prefix.device)
        partial = (partial * 0.3).to(torch.bfloat16)
        layer = (
            prefix[first : first + count].clone()
            if has_delta
            else torch.empty((count, H), dtype=torch.bfloat16, device=prefix.device)
        )
        staged = multimem_stage(partial, group.group_name)
        before = loaded_junction.hidden[:rows].clone()
        torch.cuda.synchronize()
        dist.barrier()
        hidden = loaded_junction(
            staged,
            multimem_multicast_address(staged, group.group_name),
            layer,
            has_delta,
            blocks,
            sources - 1,
            *weights,
            EPS,
            scatter_columns=variant == "columns",
            window_round=None,
        )
        torch.cuda.synchronize()
        dist.barrier()
        # The reference sees the kept residual rows through NCCL, not through the multicast.
        owned = torch.zeros((share, H), dtype=torch.bfloat16, device=prefix.device)
        owned[:count] = layer
        gathered = owned.new_empty((AttnResRowJunction.RANKS * share, H))
        dist.all_gather_into_tensor(gathered, owned)
        residual = gathered[:rows]
        mixed = attn_res_fwd_packed(
            residual.clone()[:, None],
            blocks[:, :, None],
            weights[0],
            weights[1],
            EPS,
            out_norm_weight=weights[2],
            num_blocks=sources - 1,
        )[:, 0]
        what = f"launch {launch}, delta {has_delta}, {variant}"
        mixed_ok = _same_bits(hidden, mixed)
        if not _on_every_rank(mixed_ok):
            _diagnose(
                hidden,
                mixed,
                {
                    "pre-launch": before,
                    "previous-launch": previous,
                    "residual": residual,
                    "partial": partial,
                },
                share,
                LOADED_CTAS,
                what,
            )
        _agree(mixed_ok, f"mix of {what}")
        if variant == "columns":
            columns = loaded_junction.columns[:rows]
            _agree(
                _same_bits(columns, residual[:, rank * width : (rank + 1) * width]),
                f"columns of {what}",
            )
        previous = mixed
