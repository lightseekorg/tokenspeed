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

"""The fused Eagle chain step advance equals the statements it replaces."""

import pytest
import torch
from tokenspeed_kernel.ops.metadata import advance_draft_chain_step
from tokenspeed_kernel.ops.metadata.draft_chain import _advance_draft_chain_step_kernel
from utils import assert_no_triton_compile

if not torch.cuda.is_available():
    pytest.skip("CUDA or ROCm required", allow_module_level=True)

DEVICE = "cuda"
WIDTH = 6


def _inputs(batch, draft_vocab, seed):
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, draft_vocab, (batch,), generator=generator).to(DEVICE)
    tokens = torch.randint(0, 1000, (batch, WIDTH), generator=generator)
    positions = torch.randint(0, 5000, (batch,), generator=generator)
    seq_lens = positions + 1
    hot = torch.randperm(10 * draft_vocab, generator=generator)[:draft_vocab]
    return (
        ids,
        hot.to(DEVICE),
        tokens.to(device=DEVICE, dtype=torch.int32),
        positions.to(device=DEVICE, dtype=torch.int32),
        seq_lens.to(device=DEVICE, dtype=torch.int32),
    )


@pytest.mark.parametrize("batch", [1, 7, 300])
@pytest.mark.parametrize("hot", [False, True])
@pytest.mark.parametrize("advance", [False, True])
def test_matches_the_eager_statements(batch, hot, advance):
    ids, hot_ids, tokens, positions, seq_lens = _inputs(batch, 97, seed=batch)
    hot_ids = hot_ids if hot else None
    column = 3
    want_tokens, want_positions, want_seq_lens = (
        tokens.clone(),
        positions.clone(),
        seq_lens.clone(),
    )
    want_tokens[:, column] = ids if hot_ids is None else hot_ids[ids]
    if advance:
        want_positions.add_(1)
        want_seq_lens.add_(1)
    advance_draft_chain_step(
        ids, hot_ids, tokens, column, positions, seq_lens, advance=advance
    )
    torch.cuda.synchronize()
    assert torch.equal(tokens, want_tokens)
    assert torch.equal(positions, want_positions)
    assert torch.equal(seq_lens, want_seq_lens)


def test_steps_compile_once():
    """The column, the batch and whether a step follows are runtime values."""
    ids, _, tokens, positions, seq_lens = _inputs(4, 97, seed=0)
    advance_draft_chain_step(ids, None, tokens, 1, positions, seq_lens, advance=True)
    with assert_no_triton_compile(_advance_draft_chain_step_kernel):
        for column in range(1, WIDTH):
            for batch in (1, 2, 4):
                advance_draft_chain_step(
                    ids[:batch],
                    None,
                    tokens[:batch],
                    column,
                    positions[:batch],
                    seq_lens[:batch],
                    advance=column + 1 < WIDTH,
                )
    torch.cuda.synchronize()


def test_rejects_int64_lengths():
    ids, _, tokens, positions, seq_lens = _inputs(4, 97, seed=1)
    with pytest.raises(ValueError, match="int32"):
        advance_draft_chain_step(
            ids, None, tokens, 1, positions.long(), seq_lens, advance=True
        )
