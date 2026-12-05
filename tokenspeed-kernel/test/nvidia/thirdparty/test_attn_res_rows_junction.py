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
The row gather must return every rank's rows. Under load (many rows per CTA at
capacity, 12 sources, column blocks stored), every rank's copy of the mix must
stay the mix of the residual rows the ranks kept, launch after launch. Run with
8 ranks, for example ``torchrun --nproc-per-node=8`` or one srun task per GPU
with WORLD_SIZE, RANK, LOCAL_RANK, MASTER_ADDR and MASTER_PORT set.
"""

import os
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
    return AttnResRowJunction(group, CAPACITY, H)


@pytest.fixture(scope="module")
def loaded_junction(group):
    junction = AttnResRowJunction(group, CAPACITY, H)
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


def _agree(ok, what):
    flag = torch.tensor([int(ok)], dtype=torch.int32, device="cuda")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    assert flag.item() == 1, f"{what} failed on some rank"


def _same_bits(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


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
        )
        torch.cuda.synchronize()
        dist.barrier()
        what = f"{rows} rows, {sources} sources, delta {has_delta}, spread {spread}, scatter {scatter}"
        _agree(
            _same_bits(layer, residual[first : first + count]), f"residual at {what}"
        )
        _agree(_same_bits(hidden, mixed), f"mix at {what}")
        columns = junction.columns[:rows]
        _agree(
            _same_bits(columns, expected_columns) == scatter,
            f"columns at {what}",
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


@pytest.mark.parametrize("has_delta", [False, True])
def test_every_rank_keeps_every_mixed_row_under_load(group, loaded_junction, has_delta):
    rows, sources = CAPACITY, 12
    blocks, prefix, weights, _ = _inputs(rows, sources, 5, 0)
    rank = dist.get_rank()
    first, count = AttnResRowJunction.owned_rows(rows, rank)
    share = -(-rows // AttnResRowJunction.RANKS)
    width = H // AttnResRowJunction.RANKS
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
        hidden = loaded_junction(
            staged,
            multimem_multicast_address(staged, group.group_name),
            layer,
            has_delta,
            blocks,
            sources - 1,
            *weights,
            EPS,
            scatter_columns=True,
        )
        torch.cuda.synchronize()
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
        what = f"launch {launch}, delta {has_delta}"
        _agree(_same_bits(hidden, mixed), f"mix of {what}")
        columns = loaded_junction.columns[:rows]
        _agree(
            _same_bits(columns, residual[:, rank * width : (rank + 1) * width]),
            f"columns of {what}",
        )
