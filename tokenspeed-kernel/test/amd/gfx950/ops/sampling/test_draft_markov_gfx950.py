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
``test/ops/test_sampling_greedy_draft.py``."""

import pytest
import torch
from tokenspeed_kernel.ops.sampling.draft import (
    draft_greedy_workspace,
    draft_markov_shard_keys,
)
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx950.sampling.draft_markov import (  # noqa: E402
    _config,
    gluon_draft_markov_shard_keys_gfx950,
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


def test_markov_step_tiles_are_powers_of_two_dividing_a_waves_rank():
    """Every supported rank (a multiple of 32) gets a ``BLOCK_K`` that
    ``gl.arange`` takes and that splits each wave's share of the rank."""
    for rank in range(32, 544, 32):
        for rows in (1, 8, 33, 64):
            _, block_k, num_warps = _config(rows, rank)
            assert block_k & (block_k - 1) == 0, (rows, rank, block_k)
            assert (rank // num_warps) % block_k == 0, (rows, rank, block_k)
    assert _config(8, 96) == (16, 32, 1)
    assert _config(64, 512) == (64, 64, 4)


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
