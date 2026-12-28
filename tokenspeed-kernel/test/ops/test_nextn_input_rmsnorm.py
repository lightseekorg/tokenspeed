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

"""The NextN input window: bit-identical to the embedding gather, the
position-0 mask, the two RMSNorms and their concatenation, for every column
window a row-parallel ``eh_proj`` shard reads."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.layernorm import nextn_input_rmsnorm
from tokenspeed_kernel.ops.layernorm.triton import (
    _nextn_input_rmsnorm_kernel,
    rmsnorm,
)
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile

platform = current_platform()

pytestmark = pytest.mark.skipif(
    not (platform.is_nvidia or platform.is_amd),
    reason="the Triton NextN input kernel needs an NVIDIA or AMD GPU",
)

EPS = 1e-5


def _inputs(rows: int, hidden: int, vocab: int, device: str, seed: int):
    generator = torch.Generator(device=device).manual_seed(seed)
    table = torch.randn(
        (vocab, hidden), device=device, generator=generator, dtype=torch.float32
    ).bfloat16()
    hidden_states = (
        4.0 * torch.randn((rows, hidden), device=device, generator=generator)
    ).bfloat16()
    ids = torch.randint(0, vocab, (rows,), device=device, generator=generator)
    positions = torch.randint(0, 3, (rows,), device=device, generator=generator)
    enorm = torch.rand(hidden, device=device, generator=generator).bfloat16()
    hnorm = torch.rand(hidden, device=device, generator=generator).bfloat16()
    return table, ids, positions, hidden_states, enorm, hnorm


def _reference(table, ids, positions, hidden_states, enorm, hnorm):
    """The eager statements the kernel replaces."""
    embeds = table[ids]
    if positions is not None:
        embeds = torch.where(positions.unsqueeze(-1) == 0, 0, embeds)
    return torch.cat(
        (rmsnorm(embeds, enorm, EPS), rmsnorm(hidden_states, hnorm, EPS)), dim=-1
    )


@pytest.mark.parametrize("hidden", [6144, 256])
@pytest.mark.parametrize("tp_size", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("masked", [True, False])
def test_windows_match_the_eager_norms(hidden, tp_size, masked, device):
    if (2 * hidden) % tp_size:
        pytest.skip("the window must divide the input")
    rows, vocab = 13, 1000
    table, ids, positions, hidden_states, enorm, hnorm = _inputs(
        rows, hidden, vocab, device, seed=hidden + tp_size
    )
    positions = positions if masked else None
    if masked:
        assert bool((positions == 0).any())
    expected = _reference(table, ids, positions, hidden_states, enorm, hnorm)
    width = 2 * hidden // tp_size
    for rank in range(tp_size):
        out = nextn_input_rmsnorm(
            table,
            ids,
            positions,
            hidden_states,
            enorm,
            hnorm,
            EPS,
            column_start=rank * width,
            width=width,
        )
        assert out.shape == (rows, width) and out.is_contiguous()
        window = expected[:, rank * width : (rank + 1) * width]
        assert torch.equal(out.view(torch.int16), window.view(torch.int16))


def test_strided_hidden_rows_and_out_of_range_ids(device):
    """Hidden rows may be a column slice of a wider buffer; ids past the
    table read its edge rows, as the unsharded lookup clamps them."""
    hidden, vocab = 256, 64
    table, _, _, wide, enorm, hnorm = _inputs(5, 2 * hidden, vocab, device, seed=7)
    table, enorm, hnorm = table[:, :hidden].contiguous(), enorm[:hidden], hnorm[:hidden]
    hidden_states = wide[:, hidden:]
    ids = torch.tensor([-3, 0, 17, vocab - 1, vocab + 9], device=device)
    out = nextn_input_rmsnorm(
        table,
        ids,
        None,
        hidden_states,
        enorm,
        hnorm,
        EPS,
        column_start=0,
        width=2 * hidden,
    )
    expected = _reference(
        table, ids.clamp(0, vocab - 1), None, hidden_states.contiguous(), enorm, hnorm
    )
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("rows", [1, 6, 16])
def test_gathered_embedding_rows(rows, device):
    """Without ids the table is the rows' embeddings (a vocab-parallel
    lookup's reduced rows): the same bits as their norms and concatenation,
    the embedding rows strided as a column slice may be."""
    hidden, vocab = 4096, 50
    table, ids, _, hidden_states, enorm, hnorm = _inputs(
        rows, hidden, vocab, device, seed=rows
    )
    wide = torch.zeros(rows, 2 * hidden, device=device, dtype=table.dtype)
    wide[:, :hidden] = table[ids]
    embeds = wide[:, :hidden]
    out = nextn_input_rmsnorm(
        embeds,
        None,
        None,
        hidden_states,
        enorm,
        hnorm,
        EPS,
        column_start=0,
        width=2 * hidden,
    )
    expected = _reference(table, ids, None, hidden_states, enorm, hnorm)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    with pytest.raises(ValueError, match="holds the"):
        nextn_input_rmsnorm(
            table,
            None,
            None,
            hidden_states,
            enorm,
            hnorm,
            EPS,
            column_start=0,
            width=2 * hidden,
        )


def test_row_counts_do_not_recompile(device):
    hidden, vocab, width = 512, 300, 256
    table, ids, positions, hidden_states, enorm, hnorm = _inputs(
        40, hidden, vocab, device, seed=3
    )

    def run(rows: int, rank: int) -> None:
        nextn_input_rmsnorm(
            table,
            ids[:rows],
            positions[:rows],
            hidden_states[:rows],
            enorm,
            hnorm,
            EPS,
            column_start=rank * width,
            width=width,
        )

    for rank in range(4):
        run(1, rank)
    with assert_no_triton_compile(_nextn_input_rmsnorm_kernel):
        for rows in (2, 3, 16, 17, 33, 40):
            for rank in range(4):
                run(rows, rank)
