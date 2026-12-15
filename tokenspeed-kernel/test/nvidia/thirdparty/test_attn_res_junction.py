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

"""The AttnRes junction against the BT all-reduce and attn_res_fwd, bit for bit, at TP8 H7168.

One launch must leave the residual and the mixed input exactly as the plain BT
all-reduce followed by ``attn_res_fwd_packed`` does: with and without a delta,
for 1 to 12 sources, on both sides of the payload threshold, the resident-grid
size and the mailbox capacity, eagerly and in replayed graphs that alternate
the parities. Before a block-write layer the sum lands in its snapshot slot, as
the BT all-reduce and the snapshot copy leave it. Run with 8 ranks, for example ``torchrun --nproc-per-node=8`` or
one srun task per GPU with WORLD_SIZE, RANK, LOCAL_RANK, MASTER_ADDR and
MASTER_PORT set.
"""

import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.communication.allreduce_fusion import (
    all_reduce,
    all_reduce_supported,
    create_all_reduce_workspace,
)
from tokenspeed_kernel.ops.residual import attn_res_fwd
from tokenspeed_kernel.thirdparty.cuda.attn_res import (
    AttnResJunction,
    attn_res_fwd_packed,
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
        [
            int(
                all_reduce_supported(
                    group=dist.group.WORLD,
                    hidden_size=H,
                    max_num_tokens=CAPACITY,
                    dtype=torch.bfloat16,
                )
            )
        ],
        dtype=torch.int32,
        device=device,
    )
    dist.all_reduce(supported, op=dist.ReduceOp.MIN)
    if not supported.item():
        pytest.skip("the plain BT all-reduce is unavailable on some rank")
    yield dist.group.WORLD
    torch.cuda.synchronize()
    if owns:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def workspace(group):
    return create_all_reduce_workspace(
        group=group, hidden_size=H, max_num_tokens=CAPACITY
    )


@pytest.fixture(scope="module")
def junction(group):
    return AttnResJunction(group, CAPACITY, H)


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


def _reference(workspace, partial, prefix, blocks, weights, has_delta):
    reduced = all_reduce(partial, workspace, torch.empty_like(partial))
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


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("sources", [1, 2, 5, 9, 12])
@pytest.mark.parametrize("has_delta", [True, False])
def test_junction_keeps_the_bits_of_bt_and_attn_res(
    workspace, junction, rows, sources, has_delta
):
    blocks, prefix, weights, partial = _inputs(rows, sources, 10 * rows + sources)
    residual, mixed = _reference(workspace, partial, prefix, blocks, weights, has_delta)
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
def test_captured_junctions_replay(workspace, junction, rows, sources):
    blocks, prefix, weights, partial = _inputs(rows, sources, rows + sources)
    deltas = (True, False, True, False)
    expected = [
        _reference(workspace, partial, prefix, blocks, weights, d) for d in deltas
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
@pytest.mark.parametrize("sources", [1, 2, 9, 12])
def test_junction_writes_the_block_snapshot(workspace, junction, rows, sources):
    blocks, _, weights, partial = _inputs(rows, sources, 20 * rows + sources)
    valid = sources - 1
    # The write slot and the slot past it hold values the junction must neither read nor keep.
    unused = torch.randn((2, rows, H), device=blocks.device).to(torch.bfloat16)
    storage = torch.cat((blocks, unused))
    reduced = all_reduce(partial, workspace, torch.empty_like(partial))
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
