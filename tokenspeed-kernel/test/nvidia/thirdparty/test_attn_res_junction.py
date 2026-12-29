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

"""The AttnRes junction against the BT all-reduce and attn_res_fwd, bit for bit, at TP4 and TP8 H7168.

One launch must leave the residual and the mixed input exactly as the plain BT
all-reduce followed by ``attn_res_fwd_packed`` does: with and without a delta,
for 1 to 12 sources, on both sides of the payload threshold, the resident-grid
size and the mailbox capacity, eagerly and in replayed graphs that alternate
the parities. Before a block-write layer the sum lands in its snapshot slot, as
the BT all-reduce and the snapshot copy leave it. The owned-row variant must
leave each rank its rows of the same residual, the same mix but for the sign of
zero, and its column block of the residual, and its gather every rank's rows;
captured graphs of both variants at decode widths replay in any order. On 4
ranks, where the plain BT all-reduce has no presets, its rank-order fold stands
in for it. Rows already summed mix on their owner as add3 and the mix leave
them. Run with 4 or 8 ranks (the column blocks need 8), for example
``torchrun --nproc-per-node=8`` or
one srun task per GPU with WORLD_SIZE, RANK, LOCAL_RANK, MASTER_ADDR and
MASTER_PORT set.
"""

import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.activation.triton import add3
from tokenspeed_kernel.ops.communication.allreduce_fusion import (
    all_reduce,
    create_all_reduce_workspace,
)
from tokenspeed_kernel.ops.communication.fabric import gather_fabric_map
from tokenspeed_kernel.ops.residual import attn_res_fwd
from tokenspeed_kernel.thirdparty.cuda.attn_res import (
    AttnResJunction,
    attn_res_fwd_packed,
    owned_row_share,
)
from tokenspeed_kernel.thirdparty.flashinfer.plain_all_reduce import (
    PLAIN_ALL_REDUCE_MIN_BYTES,
)

H = 7168
CAPACITY = 512
EPS = 1e-6
THRESHOLD_ROWS = -(-PLAIN_ALL_REDUCE_MIN_BYTES // (2 * H))
SMS = (
    torch.cuda.get_device_properties(0).multi_processor_count
    if torch.cuda.is_available()
    else 148
)
# The threshold, both sides of the resident grids (one and two CTAs per SM), and capacity.
ROWS = sorted(
    {THRESHOLD_ROWS, SMS, SMS + 1, 2 * SMS, 2 * SMS + 1, CAPACITY}
    & set(range(CAPACITY + 1))
)

# Uneven and empty shares, the resident grids and capacity.
OWNED_ROWS = sorted({1, 7, 9, THRESHOLD_ROWS, SMS + 1, 2 * SMS + 1, CAPACITY})
# Decode buckets on both sides of the owned-row threshold.
BUCKETS = (448, 512, 1024, 2048)

WORLD = int(os.environ.get("WORLD_SIZE", "1"))
pytestmark = pytest.mark.skipif(
    WORLD not in (4, 8), reason="requires four or eight ranks"
)
needs_eight = pytest.mark.skipif(
    WORLD != 8, reason="the column blocks split H over 8 ranks"
)


@pytest.fixture(scope="module")
def group():
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    owns = not dist.is_initialized()
    if owns:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=20))
    # The four-rank probe reads the fabric map a server gathers at distributed initialization.
    gather_fabric_map()
    error = AttnResJunction.support_error(dist.group.WORLD, H, CAPACITY)
    supported = torch.tensor([int(error is None)], dtype=torch.int32, device=device)
    dist.all_reduce(supported, op=dist.ReduceOp.MIN)
    if not supported.item():
        pytest.skip(f"the AttnRes junction is unavailable on some rank: {error}")
    yield dist.group.WORLD
    torch.cuda.synchronize()
    if owns:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def group_sum(group):
    """The all-reduce whose bits the junction keeps: BT's on 8 ranks, its rank-order fold on 4."""
    if WORLD != 8:
        return _ordered_sum
    workspace = create_all_reduce_workspace(
        group=group, hidden_size=H, max_num_tokens=CAPACITY
    )
    return lambda partial: all_reduce(partial, workspace, torch.empty_like(partial))


@pytest.fixture(scope="module")
def junction(group):
    return AttnResJunction(group, CAPACITY, H, keeps_rows=True)


@pytest.fixture(scope="module")
def wide_junction(group):
    return AttnResJunction(group, max(BUCKETS), H, keeps_rows=True)


def _inputs(rows, sources, seed):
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
    partial = (torch.randn((rows, H), generator=local, device=device) * 0.3).to(
        torch.bfloat16
    )
    # -0.0 partials take the BT publish's sanitizing path.
    partial[0, :16] = -0.0
    bf16 = (t.to(torch.bfloat16) for t in (blocks, prefix, *weights))
    blocks, prefix, *weights = bf16
    return blocks, prefix, tuple(weights), partial


def _ordered_sum(partial):
    """BT's sum: rank 0's partial plus the others in rank order in FP32, rounded once, -0.0 as +0.0."""
    gathered = partial.new_empty((WORLD, *partial.shape))
    dist.all_gather_into_tensor(gathered, partial)
    total = gathered[0].float()
    for rank_partial in gathered[1:]:
        total = total + rank_partial.float()
    return _positive_zero(total.to(torch.bfloat16))


def _reference(group_sum, partial, prefix, blocks, weights, has_delta):
    reduced = group_sum(partial)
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


def _agree(ok, what):
    flag = torch.tensor([int(ok)], dtype=torch.int32, device="cuda")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    assert flag.item() == 1, f"{what} failed on some rank"


def _same_bits(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def _positive_zero(t):
    """``t`` with -0.0 as +0.0, as the owned-row Lamport rows carry it."""
    return torch.where(t == 0, torch.zeros_like(t), t)


def _owned(t, rows):
    first, count = owned_row_share(rows, WORLD, dist.get_rank())
    return t[first : first + count]


def _block(t):
    width = H // 8
    return t[:, dist.get_rank() * width : (dist.get_rank() + 1) * width]


@pytest.mark.skipif(
    WORLD != 8, reason="the plain BT all-reduce has presets for 8 ranks"
)
@pytest.mark.parametrize("rows", ROWS)
def test_bt_sums_in_rank_order(group_sum, rows):
    """The four-rank reference is BT's own sum."""
    _, _, _, partial = _inputs(rows, 1, 50 * rows)
    _agree(_same_bits(group_sum(partial), _ordered_sum(partial)), f"sum at {rows} rows")


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("sources", [1, 2, 5, 9, 12])
@pytest.mark.parametrize("has_delta", [True, False])
def test_junction_keeps_the_bits_of_bt_and_attn_res(
    group_sum, junction, rows, sources, has_delta
):
    blocks, prefix, weights, partial = _inputs(rows, sources, 10 * rows + sources)
    residual, mixed = _reference(group_sum, partial, prefix, blocks, weights, has_delta)
    for parity in (0, 1):
        layer = prefix.clone() if has_delta else torch.empty_like(prefix)
        out = junction(
            partial, parity, layer, has_delta, blocks, sources - 1, *weights, EPS
        )
        torch.cuda.synchronize()
        what = f"{rows} rows, {sources} sources, delta {has_delta}, parity {parity}"
        _agree(_same_bits(layer, residual), f"residual at {what}")
        _agree(_same_bits(out, mixed), f"mix at {what}")


@pytest.mark.parametrize(
    "rows, sources", [(THRESHOLD_ROWS, 2), (128, 9), (CAPACITY, 9)]
)
def test_captured_junctions_replay(group_sum, junction, rows, sources):
    blocks, prefix, weights, partial = _inputs(rows, sources, rows + sources)
    deltas = (True, False, True, False)
    expected = [
        _reference(group_sum, partial, prefix, blocks, weights, d) for d in deltas
    ]
    layers = [torch.empty_like(prefix) for _ in deltas]
    outs = []
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        for k, d in enumerate(deltas):
            outs.append(
                junction(
                    partial, k % 2, layers[k], d, blocks, sources - 1, *weights, EPS
                )
            )
    for replay in range(3):
        for layer, d in zip(layers, deltas, strict=True):
            layer.copy_(prefix if d else torch.zeros_like(prefix))
        graph.replay()
        torch.cuda.synchronize()
        for k, (residual, mixed) in enumerate(expected):
            what = f"replay {replay}, junction {k} at {rows} rows"
            _agree(_same_bits(layers[k], residual), f"residual of {what}")
            _agree(_same_bits(outs[k], mixed), f"mix of {what}")


@pytest.mark.parametrize("rows", [THRESHOLD_ROWS, 2 * SMS + 1, CAPACITY])
def test_one_parity_junctions_replay_between_other_collectives(
    group_sum, junction, rows
):
    """Where the MoE reduces over another group, every junction takes parity 0: the group's
    other collectives between them (here all-reduces) must keep each replay's bits."""
    sources = 5
    steps = [_inputs(rows, sources, 70 * rows + k) for k in range(4)]
    between = [
        torch.empty((rows, H), dtype=torch.bfloat16, device="cuda") for _ in steps
    ]
    between_out = []
    layers = [torch.empty_like(prefix) for _, prefix, _, _ in steps]
    outs = []
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        for k, (blocks, _, weights, partial) in enumerate(steps):
            outs.append(
                junction(
                    partial, 0, layers[k], True, blocks, sources - 1, *weights, EPS
                )
            )
            between_out.append(group_sum(between[k]))
    for replay in range(3):
        gen = torch.Generator(device="cuda").manual_seed(
            1000 * replay + dist.get_rank()
        )
        for k, (_, prefix, _, partial) in enumerate(steps):
            partial.copy_(
                (torch.randn(partial.shape, generator=gen, device="cuda") * 0.3).to(
                    torch.bfloat16
                )
            )
            between[k].copy_(
                torch.randn(between[k].shape, generator=gen, device="cuda").to(
                    torch.bfloat16
                )
            )
            layers[k].copy_(prefix)
        graph.replay()
        torch.cuda.synchronize()
        for k, (blocks, prefix, weights, partial) in enumerate(steps):
            residual, mixed = _reference(
                group_sum, partial, prefix, blocks, weights, True
            )
            summed = group_sum(between[k])
            what = f"replay {replay}, junction {k} at {rows} rows"
            _agree(_same_bits(layers[k], residual), f"residual of {what}")
            _agree(_same_bits(outs[k], mixed), f"mix of {what}")
            _agree(_same_bits(between_out[k], summed), f"all-reduce after {what}")


@pytest.mark.parametrize("rows", [THRESHOLD_ROWS, 2 * SMS + 1, CAPACITY])
@pytest.mark.parametrize("sources", [1, 2, 9, 12])
def test_junction_writes_the_block_snapshot(group_sum, junction, rows, sources):
    blocks, _, weights, partial = _inputs(rows, sources, 20 * rows + sources)
    valid = sources - 1
    # The write slot and the slot past it hold values the junction must neither read nor keep.
    unused = torch.randn((2, rows, H), device=blocks.device).to(torch.bfloat16)
    storage = torch.cat((blocks, unused))
    reduced = group_sum(partial)
    # The separate path: BT, the mix, then the snapshot copy.
    mixed = attn_res_fwd_packed(
        reduced[:, None],
        blocks[:, :, None],
        weights[0],
        weights[1],
        EPS,
        out_norm_weight=weights[2],
        num_blocks=valid,
    )[:, 0]
    expected = storage.clone()
    expected[valid] = reduced
    # Where no junction serves, the registry's CUDA AttnRes writes the same snapshot.
    registry = storage.clone()
    registry_mixed = attn_res_fwd(
        reduced.clone(),
        registry,
        weights[0],
        weights[1],
        EPS,
        out_norm_weight=weights[2],
        num_valid_blocks=valid,
        block_write_idx=valid,
    )
    torch.cuda.synchronize()
    _agree(_same_bits(registry, expected), f"registry snapshot at {rows} rows")
    _agree(_same_bits(registry_mixed, mixed), f"registry mix at {rows} rows")
    for parity in (0, 1):
        written = storage.clone()
        out = junction(
            partial,
            parity,
            written[valid],
            False,
            written[:valid],
            valid,
            *weights,
            EPS,
        )
        torch.cuda.synchronize()
        what = f"{rows} rows, {sources} sources, parity {parity}"
        _agree(_same_bits(written, expected), f"snapshots at {what}")
        _agree(_same_bits(out, mixed), f"mix at {what}")


@pytest.mark.parametrize("rows", OWNED_ROWS)
@pytest.mark.parametrize("sources", [1, 2, 9, 12])
@pytest.mark.parametrize("has_delta", [True, False])
def test_owned_junction_keeps_the_token_junction_bits(
    junction, rows, sources, has_delta
):
    blocks, prefix, weights, partial = _inputs(rows, sources, 30 * rows + sources)
    # The token junction sums alike at any width, below BT's payload threshold too.
    residual = prefix.clone() if has_delta else torch.empty_like(prefix)
    mixed = junction(
        partial, 0, residual, has_delta, blocks, sources - 1, *weights, EPS
    )
    for parity in (1, 0):
        layer = (
            _owned(prefix, rows).clone()
            if has_delta
            else torch.empty_like(_owned(prefix, rows))
        )
        scatter = WORLD == 8
        out = junction.mix_owned(
            partial,
            parity,
            layer,
            has_delta,
            blocks,
            sources - 1,
            *weights,
            EPS,
            scatter,
        )
        torch.cuda.synchronize()
        what = f"{rows} rows, {sources} sources, delta {has_delta}, parity {parity}"
        _agree(_same_bits(layer, _owned(residual, rows)), f"residual at {what}")
        _agree(_same_bits(out, _positive_zero(mixed)), f"mix at {what}")
        if scatter:
            _agree(
                _same_bits(junction.columns[:rows], _positive_zero(_block(residual))),
                f"columns at {what}",
            )


@pytest.mark.parametrize("rows", [THRESHOLD_ROWS, 2 * SMS + 1, CAPACITY])
@pytest.mark.parametrize("sources", [1, 9])
def test_owned_junction_writes_the_block_snapshot_rows(junction, rows, sources):
    blocks, _, weights, partial = _inputs(rows, sources, 40 * rows + sources)
    valid = sources - 1
    unused = torch.randn((2, rows, H), device=blocks.device).to(torch.bfloat16)
    storage = torch.cat((blocks, unused))
    token = storage.clone()
    mixed = junction(
        partial, 0, token[valid], False, token[:valid], valid, *weights, EPS
    )
    # Only this rank's rows of the slot take the sum.
    expected = storage.clone()
    _owned(expected[valid], rows).copy_(_owned(token[valid], rows))
    written = storage.clone()
    out = junction.mix_owned(
        partial,
        1,
        _owned(written[valid], rows),
        False,
        written[:valid],
        valid,
        *weights,
        EPS,
        False,
    )
    torch.cuda.synchronize()
    _agree(_same_bits(written, expected), f"snapshots at {rows} rows")
    _agree(_same_bits(out, _positive_zero(mixed)), f"mix at {rows} rows")


@pytest.mark.parametrize("rows", [1, 9, 2 * SMS + 1, max(BUCKETS)])
def test_owned_gather_collects_every_rank_rows(wide_junction, rows):
    full = torch.randn(
        (rows, H), generator=torch.Generator("cuda").manual_seed(rows), device="cuda"
    ).to(torch.bfloat16)
    full[0, :8] = -0.0
    for parity in (0, 1, 0):
        gathered = wide_junction.gather_owned(_owned(full, rows).clone(), rows, parity)
        torch.cuda.synchronize()
        _agree(
            _same_bits(gathered, _positive_zero(full)),
            f"gather of {rows} rows, parity {parity}",
        )


@needs_eight
def test_captured_decode_buckets_switch_between_the_junctions(wide_junction):
    """Graphs of the token junction below the owned-row threshold and of the owned-row one above it
    replay in any order on the same mailboxes, as decode buckets switch."""
    sources = 9
    graphs, checks = {}, {}
    stream = torch.cuda.Stream()
    for rows in BUCKETS:
        blocks, prefix, weights, partial = _inputs(rows, sources, 50 * rows)
        token_residual = prefix.clone()
        token_attn = wide_junction(
            partial, 0, token_residual, True, blocks, sources - 1, *weights, EPS
        )
        token_columns = _block(token_residual).clone()
        token_moe = wide_junction(
            partial, 1, token_residual, False, blocks, sources - 1, *weights, EPS
        )
        torch.cuda.synchronize()
        owned = rows >= 512
        layer = (_owned(prefix, rows) if owned else prefix).clone()
        if owned:
            # Eager launches first, so capture finds the launch configuration cached.
            scratch = layer.clone()
            wide_junction.mix_owned(
                partial, 0, scratch, True, blocks, sources - 1, *weights, EPS, True
            )
            wide_junction.gather_owned(scratch, rows, 1)
            torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
            if owned:
                # Both launches write the junction's ``mixed`` rows.
                attn = wide_junction.mix_owned(
                    partial, 0, layer, True, blocks, sources - 1, *weights, EPS, True
                ).clone()
                columns = wide_junction.columns[:rows].clone()
                moe = wide_junction.mix_owned(
                    partial, 1, layer, False, blocks, sources - 1, *weights, EPS, False
                )
                tap = wide_junction.gather_owned(layer, rows, 0)
            else:
                attn = wide_junction(
                    partial, 0, layer, True, blocks, sources - 1, *weights, EPS
                )
                columns = _block(layer).clone()
                moe = wide_junction(
                    partial, 1, layer, False, blocks, sources - 1, *weights, EPS
                )
                tap = layer.clone()
        # The graph keeps raw addresses only, so its inputs stay alive with it.
        graphs[rows] = (graph, layer, prefix, owned, (blocks, weights, partial))
        checks[rows] = (
            (attn, _positive_zero(token_attn) if owned else token_attn),
            (columns, _positive_zero(token_columns) if owned else token_columns),
            (moe, _positive_zero(token_moe) if owned else token_moe),
            (tap, _positive_zero(token_residual) if owned else token_residual),
        )
    for rows in (512, 448, 2048, 512, 1024, 448, 2048, 1024):
        graph, layer, prefix, owned, _ = graphs[rows]
        layer.copy_(_owned(prefix, rows) if owned else prefix)
        graph.replay()
        torch.cuda.synchronize()
        for k, (got, want) in enumerate(checks[rows]):
            _agree(_same_bits(got, want), f"output {k} of the {rows}-row bucket")


def test_a_junction_that_keeps_no_rows_allocates_no_owned_row_buffers(group, group_sum):
    """A layout whose MoE takes every row reserves only the receive slots and two gather parities."""
    replicated = AttnResJunction(group, CAPACITY, H, keeps_rows=False)
    owned = (
        replicated.reduced,
        replicated.mixed,
        replicated.residual,
        replicated.columns,
    )
    assert all(t is None for t in owned) and replicated.gather.shape[0] == 2
    rows, sources = THRESHOLD_ROWS, 5
    blocks, prefix, weights, partial = _inputs(rows, sources, 100)
    residual, mixed = _reference(group_sum, partial, prefix, blocks, weights, True)
    for parity in (0, 1):
        layer = prefix.clone()
        out = replicated(
            partial, parity, layer, True, blocks, sources - 1, *weights, EPS
        )
        torch.cuda.synchronize()
        _agree(_same_bits(layer, residual), f"residual on parity {parity}")
        _agree(_same_bits(out, mixed), f"mix on parity {parity}")
    with pytest.raises(ValueError, match="keeps_rows"):
        replicated.gather_owned(_owned(prefix, rows).clone(), rows, 0)


@pytest.mark.skipif(WORLD == 8, reason="eight ranks split H into the column blocks")
def test_column_blocks_need_eight_ranks(junction):
    rows = THRESHOLD_ROWS
    blocks, prefix, weights, partial = _inputs(rows, 2, 60)
    with pytest.raises(ValueError, match="8 ranks"):
        junction.mix_owned(
            partial,
            0,
            _owned(prefix, rows).clone(),
            True,
            blocks,
            1,
            *weights,
            EPS,
            True,
        )


def _summed_inputs(rows, sources, seed):
    """Mix inputs plus the two other addends of rows already summed, as the MoE tail leaves them."""
    blocks, prefix, weights, _ = _inputs(rows, sources, seed)
    gen = torch.Generator(device="cuda").manual_seed(seed + 7)
    projected, shared = (
        (torch.randn((rows, H), generator=gen, device="cuda") * 0.3).to(torch.bfloat16)
        for _ in range(2)
    )
    return blocks, prefix, projected, shared, weights


def _summed_reference(blocks, prefix, projected, shared, weights):
    residual = add3(prefix, projected, shared)
    mixed = attn_res_fwd_packed(
        residual[:, None],
        blocks[:, :, None],
        weights[0],
        weights[1],
        EPS,
        out_norm_weight=weights[2],
        num_blocks=blocks.shape[0],
    )[:, 0]
    return residual, _positive_zero(mixed)


@pytest.mark.parametrize("rows", OWNED_ROWS)
@pytest.mark.parametrize("sources", [1, 2, 9, 12])
def test_owned_mix_sum_keeps_the_bits_of_add3_and_the_mix(junction, rows, sources):
    blocks, prefix, projected, shared, weights = _summed_inputs(
        rows, sources, 80 * rows + sources
    )
    residual, mixed = _summed_reference(blocks, prefix, projected, shared, weights)
    for parity in (1, 0):
        layer = _owned(prefix, rows).clone()
        # The residual rows may overwrite the prefix rows they sum.
        out = junction.mix_owned_sum(
            layer,
            _owned(projected, rows),
            _owned(shared, rows),
            parity,
            layer,
            rows,
            blocks,
            sources - 1,
            *weights,
            EPS,
        )
        torch.cuda.synchronize()
        what = f"{rows} rows, {sources} sources, parity {parity}"
        _agree(_same_bits(layer, _owned(residual, rows)), f"residual at {what}")
        _agree(_same_bits(out, mixed), f"mix at {what}")


@pytest.mark.parametrize("rows", [THRESHOLD_ROWS, 2 * SMS + 1, CAPACITY])
def test_captured_owned_layers_replay(junction, rows):
    """Graphs of decode layers whose residual rows stay with their owners: the attention junction
    on one parity, the summed MoE rows' mix on the other, replayed with fresh inputs."""
    sources = 9
    attention = _inputs(rows, sources, 90 * rows)
    moe = _summed_inputs(rows, sources, 91 * rows)
    layer = _owned(attention[1], rows).clone()
    # Eager launches first, so capture finds the launch configurations cached.
    scratch = layer.clone()
    junction.mix_owned(
        attention[3],
        0,
        scratch,
        True,
        attention[0],
        sources - 1,
        *attention[2],
        EPS,
        False,
    )
    junction.mix_owned_sum(
        scratch,
        _owned(moe[2], rows),
        _owned(moe[3], rows),
        1,
        scratch,
        rows,
        moe[0],
        sources - 1,
        *moe[4],
        EPS,
    )
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        blocks, _, weights, partial = attention
        moe_input = junction.mix_owned(
            partial, 0, layer, True, blocks, sources - 1, *weights, EPS, False
        ).clone()
        blocks, _, projected, shared, weights = moe
        attention_input = junction.mix_owned_sum(
            layer,
            _owned(projected, rows),
            _owned(shared, rows),
            1,
            layer,
            rows,
            blocks,
            sources - 1,
            *weights,
            EPS,
        ).clone()
    for replay in range(3):
        gen = torch.Generator(device="cuda").manual_seed(
            1000 * replay + dist.get_rank()
        )
        partial = attention[3]
        partial.copy_(
            (torch.randn(partial.shape, generator=gen, device="cuda") * 0.3).to(
                torch.bfloat16
            )
        )
        prefix = attention[1]
        layer.copy_(_owned(prefix, rows))
        graph.replay()
        torch.cuda.synchronize()
        residual = prefix.clone()
        mixed = junction(
            partial, 0, residual, True, attention[0], sources - 1, *attention[2], EPS
        )
        _agree(
            _same_bits(moe_input, _positive_zero(mixed)),
            f"MoE input of replay {replay}",
        )
        blocks, _, projected, shared, weights = moe
        summed, expected = _summed_reference(
            blocks, residual, projected, shared, weights
        )
        _agree(_same_bits(layer, _owned(summed, rows)), f"residual of replay {replay}")
        _agree(
            _same_bits(attention_input, expected), f"attention input of replay {replay}"
        )
