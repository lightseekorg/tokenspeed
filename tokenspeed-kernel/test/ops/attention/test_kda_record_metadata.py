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

"""The KDA verify round's record metadata, with and without its slot copy."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.attention.kda.vllm_recoverssm import (
    prepare_recoverssm_metadata,
)

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)


@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("batch", [1, 3, 130])
def test_record_metadata_and_slots_land_for_the_live_rows(batch, slot_dtype) -> None:
    max_batch = 160
    seq_lens = torch.randint(8, 1 << 20, (max_batch,), device="cuda").int()
    source = torch.randint(0, 4096, (max_batch,), device="cuda").to(slot_dtype)
    slots = torch.full((max_batch,), -5, dtype=torch.int64, device="cuda")
    expected = torch.full((max_batch, 3), -9, dtype=torch.int64, device="cuda")
    copied = expected.clone()

    prepare_recoverssm_metadata(
        seq_lens, expected, batch=batch, generation=7, draft_token_num=8
    )
    prepare_recoverssm_metadata(
        seq_lens,
        copied,
        batch=batch,
        generation=7,
        draft_token_num=8,
        slots=(source, slots),
    )

    assert torch.equal(copied, expected)
    assert expected[:batch, 0].tolist() == list(range(batch))
    assert (expected[:batch, 1] == 7).all()
    assert torch.equal(expected[:batch, 2], seq_lens[:batch].long() - 8)
    assert (expected[batch:] == -9).all()
    assert torch.equal(slots[:batch], source[:batch].long())
    assert (slots[batch:] == -5).all()


def test_record_slots_must_cover_the_batch() -> None:
    seq_lens = torch.ones(4, dtype=torch.int32, device="cuda")
    metadata = torch.zeros(4, 3, dtype=torch.int64, device="cuda")
    short = torch.zeros(2, dtype=torch.int64, device="cuda")
    with pytest.raises(ValueError, match="record slots"):
        prepare_recoverssm_metadata(
            seq_lens,
            metadata,
            batch=3,
            generation=0,
            draft_token_num=1,
            slots=(short, short),
        )


def test_record_slots_must_share_the_cache_lengths_device() -> None:
    seq_lens = torch.ones(4, dtype=torch.int32, device="cuda")
    metadata = torch.zeros(4, 3, dtype=torch.int64, device="cuda")
    host = torch.zeros(4, dtype=torch.int64)
    device = torch.zeros(4, dtype=torch.int64, device="cuda")
    for slots in ((host, device), (device, host)):
        with pytest.raises(ValueError, match="record slots"):
            prepare_recoverssm_metadata(
                seq_lens,
                metadata,
                batch=3,
                generation=0,
                draft_token_num=1,
                slots=slots,
            )
    assert (metadata == 0).all()
