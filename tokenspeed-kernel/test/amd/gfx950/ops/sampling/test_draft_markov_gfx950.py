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


"""The gfx950 Markov walk step: selected for BF16 shards, and row counts and
shard starts stay runtime values. Its draws are checked portably in
``test/ops/test_sampling_greedy_draft.py``.

The one-launch walk draws the step loop's tokens bit for bit, on one rank
(its own board), under CUDA-graph replay, leaves its slots at zero, keeps
rows, steps and shard starts runtime values, addresses anchors and tokens
past 2**31 elements, and aborts the process when a peer never posts. Its
multi-rank exchange is checked in
``test/runtime/distributed/test_dspark_markov_walk_gfx950.py``."""

import resource
import subprocess
import sys
import textwrap

import pytest
import torch
from tokenspeed_kernel.ops.sampling.draft import (
    draft_greedy_workspace,
    draft_markov_pick,
    draft_markov_shard_keys,
)
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx950.sampling.draft_markov import (  # noqa: E402
    WALK_MAX_ROWS,
    gluon_draft_markov_shard_keys_gfx950,
    gluon_draft_markov_walk_gfx950,
    launch_gluon_draft_markov_walk_gfx950,
    supports_gluon_draft_markov_walk_gfx950,
    walk_board_shape,
    walk_slot_words,
)


def _select(dtype, rank):
    return select_kernel(
        "sampling",
        "draft_markov_shard_keys",
        format_signature(logits=dense_tensor_format(dtype)),
        traits={"rank_multiple_of_32": rank % 32 == 0},
    ).name


def test_markov_step_selects_the_gluon_kernel_for_bf16():
    assert _select(torch.bfloat16, 512) == "gluon_draft_markov_shard_keys_gfx950"
    assert _select(torch.float32, 512) == "triton_draft_markov_shard_keys"
    assert _select(torch.bfloat16, 48) == "triton_draft_markov_shard_keys"


def test_markov_step_compiles_once_per_row_bucket():
    """Rows, shard starts and strides are runtime arguments: only the row
    bucket (16, 32, 64) and the previous-token form specialize."""
    vocab, rank, columns = 4096, 512, 2048
    table = torch.randn(vocab, rank, device="cuda").bfloat16()
    projection = torch.randn(columns, rank, device="cuda").bfloat16()
    workspace = draft_greedy_workspace(130, "cuda")
    logits = torch.randn(2, 130, columns, device="cuda").bfloat16()
    anchors = torch.randint(0, vocab, (130, 2), device="cuda")
    keys = torch.zeros(130, dtype=torch.int64, device="cuda")
    tokens = torch.zeros(130, 3, dtype=torch.int32, device="cuda")

    def walk(rows, start, step):
        draft_markov_shard_keys(
            logits[step, :rows],
            anchors[:rows, step],
            table,
            projection,
            workspace,
            vocab_start=start,
            tokens_out=tokens[:rows, 0],
            out=keys[:rows],
        )
        draft_markov_shard_keys(
            logits[step, :rows],
            keys[:rows].view(1, rows),
            table,
            projection,
            workspace,
            vocab_start=start,
            tokens_out=tokens[:rows, 1],
            out=keys[:rows],
        )

    for rows in (1, 17, 33, 64, 16, 32):
        walk(rows, 0, 0)
    with assert_no_triton_compile(gluon_draft_markov_shard_keys_gfx950):
        for rows, start, step in ((3, 2048, 1), (9, 77, 0), (130, 4096, 1), (48, 0, 0)):
            walk(rows, start, step)


class _OneRankWalk:
    """A Markov head's shard and a one-rank walk's slots and board."""

    VOCAB, RANK = 16384, 512

    def __init__(self, columns: int, proj_rows: int, start: int):
        generator = torch.Generator().manual_seed(7)
        # Coarse values keep many exact ties for the id order to break.
        self.table = (
            torch.randint(-8, 9, (self.VOCAB, self.RANK), generator=generator) / 8
        ).to("cuda", torch.bfloat16)
        self.projection = (
            torch.randint(-8, 9, (proj_rows, self.RANK), generator=generator) / 64
        ).to("cuda", torch.bfloat16)
        self.start = start
        self.workspace = draft_greedy_workspace(WALK_MAX_ROWS, "cuda")
        self.keys = torch.zeros(WALK_MAX_ROWS, dtype=torch.int64, device="cuda")
        self.slots = torch.zeros(
            walk_slot_words(columns), dtype=torch.uint64, device="cuda"
        )
        self.board = torch.zeros(walk_board_shape(1), dtype=torch.int64, device="cuda")
        self.calls = torch.zeros(1, dtype=torch.int32, device="cuda")

    def step_loop(self, block_logits, anchors, out):
        rows, steps = out.shape[0], out.shape[1] - 1
        previous = anchors
        for k in range(1, steps + 1):
            keys = draft_markov_shard_keys(
                block_logits[k - 1],
                previous,
                self.table,
                self.projection,
                self.workspace,
                vocab_start=self.start,
                tokens_out=out[:, k - 1],
                out=self.keys[:rows],
            )
            # One rank: its keys are the group's MAX.
            previous = keys.view(1, rows)
        draft_markov_pick(previous, out=out[:, steps])

    def walk(self, block_logits, anchors, out):
        launch_gluon_draft_markov_walk_gfx950(
            block_logits,
            anchors,
            self.table,
            self.projection,
            self.start,
            self.slots,
            out,
            board=self.board,
            calls=self.calls,
            heaps=(self.board.data_ptr(),),
            rank=0,
            signal_store=".wt",
            timeout_ns=10**10,
        )


def _block(rows: int, steps: int, columns: int, seed: int):
    """``[steps, rows, columns]`` block logits viewed in place, as DSpark's,
    with NaN, -inf and +inf rows, and anchors with a padding id."""
    generator = torch.Generator().manual_seed(seed)
    full = torch.randn(rows, steps + 1, columns, generator=generator) * 3
    if rows > 2:
        full[1, :, 100:200] = torch.nan
        full[2] = -torch.inf
    if rows > 3:
        full[3] = torch.nan
        full[0, 1, columns - 1] = torch.inf
    full = full.to("cuda", torch.bfloat16)
    anchors = torch.randint(0, _OneRankWalk.VOCAB, (rows,), generator=generator)
    anchors = anchors.to("cuda", torch.int32)
    anchors[0] = -1
    return full.transpose(0, 1)[:steps], anchors


@pytest.mark.parametrize("rows,steps", [(1, 6), (2, 6), (5, 4), (16, 4), (3, 1)])
def test_markov_walk_draws_the_step_loops_tokens(rows, steps):
    # Past the Markov head's rows, the shard's last columns take no bias.
    columns = 4096 + 96
    walk = _OneRankWalk(columns, proj_rows=4096, start=3 * columns)
    block_logits, anchors = _block(rows, steps, columns, seed=rows * 10 + steps)
    expected = torch.full((rows, steps + 1), -1, dtype=torch.int32, device="cuda")
    actual = torch.full_like(expected, -1)
    walk.step_loop(block_logits, anchors, expected)
    walk.walk(block_logits, anchors, actual)
    assert torch.equal(actual, expected)
    assert not walk.slots.view(torch.int64).any()
    assert int(walk.calls) == steps

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        walk.walk(block_logits, anchors, actual)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        walk.walk(block_logits, anchors, actual)
    for seed in range(3):
        fresh, fresh_anchors = _block(rows, steps, columns, seed=1000 + seed)
        block_logits.copy_(fresh)
        anchors.copy_(fresh_anchors)
        walk.step_loop(block_logits, anchors, expected)
        actual.fill_(-1)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(actual, expected), seed
    graph.reset()
    assert not walk.slots.view(torch.int64).any()


def test_markov_walk_compiles_once_per_shard():
    """Rows, steps, shard starts and strides are runtime arguments."""
    columns = 2048
    walk = _OneRankWalk(columns, proj_rows=columns, start=0)
    logits = torch.randn(7, 2 * WALK_MAX_ROWS, columns, device="cuda").bfloat16()
    anchors = torch.randint(0, walk.VOCAB, (WALK_MAX_ROWS, 2), device="cuda")
    tokens = torch.zeros(WALK_MAX_ROWS, 8, dtype=torch.int32, device="cuda")

    def run(rows, steps, start):
        walk.start = start
        walk.walk(logits[:steps, :rows], anchors[:rows, 0], tokens[:rows, : steps + 1])

    run(1, 6, 0)
    with assert_no_triton_compile(gluon_draft_markov_walk_gfx950):
        for rows, steps, start in ((16, 4, 2048), (3, 1, 77), (9, 6, 4096), (2, 5, 0)):
            run(rows, steps, start)
    assert not walk.slots.view(torch.int64).any()


@pytest.mark.parametrize(
    "rows,steps,row_stride,col_stride",
    [
        # The last step's token lies 4 * 2**29 elements into its row.
        (1, 4, 5, 2**29),
        # The last row's anchor and tokens lie 2 * 2**30 elements in.
        (3, 2, 2**30, 1),
    ],
)
def test_markov_walk_addresses_anchors_and_tokens_past_2_31(
    rows, steps, row_stride, col_stride
):
    """Anchor and token offsets past 2**31 elements take 64-bit math; only
    the addressed words of the large buffers are touched."""
    columns = 2048
    walk = _OneRankWalk(columns, proj_rows=columns, start=0)
    block_logits, anchors = _block(rows, steps, columns, seed=rows + steps)
    expected = torch.full((rows, steps + 1), -1, dtype=torch.int32, device="cuda")
    walk.step_loop(block_logits, anchors, expected)

    far_token = (rows - 1) * row_stride + steps * col_stride
    assert far_token >= 2**31
    tokens = torch.as_strided(
        torch.empty(far_token + 1, dtype=torch.int32, device="cuda"),
        (rows, steps + 1),
        (row_stride, col_stride),
    )
    tokens.fill_(-1)
    far_anchors = torch.as_strided(
        torch.empty((rows - 1) * row_stride + 1, dtype=torch.int32, device="cuda"),
        (rows,),
        (row_stride,),
    )
    far_anchors.copy_(anchors)
    walk.walk(block_logits, far_anchors, tokens)
    assert torch.equal(tokens, expected)


def test_markov_walk_takes_resident_grids_of_its_ranks():
    units = torch.cuda.get_device_properties().multi_processor_count
    assert supports_gluon_draft_markov_walk_gfx950(WALK_MAX_ROWS, 20480, 512, 8)
    # One program a compute unit: a wider shard would wait on itself.
    assert supports_gluon_draft_markov_walk_gfx950(1, 128 * units, 512, 8)
    assert not supports_gluon_draft_markov_walk_gfx950(1, 128 * units + 1, 512, 8)
    assert not supports_gluon_draft_markov_walk_gfx950(WALK_MAX_ROWS + 1, 4096, 512, 8)
    assert not supports_gluon_draft_markov_walk_gfx950(1, 4096, 1024, 8)
    assert not supports_gluon_draft_markov_walk_gfx950(1, 4096, 384, 8)
    assert not supports_gluon_draft_markov_walk_gfx950(1, 4096, 512, 16)


_NEVER_POSTED = textwrap.dedent("""
    import torch
    from tokenspeed_kernel_amd.ops.gfx950.sampling.draft_markov import (
        launch_gluon_draft_markov_walk_gfx950,
        walk_board_shape,
        walk_slot_words,
    )

    columns, rows, steps = 2048, 3, 4
    table = torch.randn(4096, 512, device="cuda").bfloat16()
    projection = torch.randn(columns, 512, device="cuda").bfloat16()
    logits = torch.randn(steps, rows, columns, device="cuda").bfloat16()
    board = torch.zeros(walk_board_shape(2), dtype=torch.int64, device="cuda")
    # Two ranks on one board: rank 1's keys never arrive.
    launch_gluon_draft_markov_walk_gfx950(
        logits,
        torch.arange(rows, dtype=torch.int32, device="cuda"),
        table,
        projection,
        0,
        torch.zeros(walk_slot_words(columns), dtype=torch.uint64, device="cuda"),
        torch.zeros(rows, steps + 1, dtype=torch.int32, device="cuda"),
        board=board,
        calls=torch.zeros(1, dtype=torch.int32, device="cuda"),
        heaps=(board.data_ptr(), board.data_ptr()),
        rank=0,
        signal_store=".wt",
        timeout_ns=200_000_000,
    )
    torch.cuda.synchronize()
    print("the walk returned")
    """)


def test_markov_walk_fails_when_a_peer_never_posts():
    """A wait past its bound stops the launch and the process, loudly,
    instead of hanging or handing out the step's tokens. With GPU core dumps
    off (as here, so the test leaves no core file) the next runtime call
    raises an illegal memory access; with them on, the runtime aborts the
    process with "Memory access fault ... on address (nil)"."""
    child = subprocess.run(
        [sys.executable, "-c", _NEVER_POSTED],
        capture_output=True,
        text=True,
        timeout=300,
        preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0)),
    )
    log = child.stdout + child.stderr
    assert child.returncode != 0, log
    assert "the walk returned" not in child.stdout
    assert "illegal memory access" in log or "Memory access fault" in log, log
