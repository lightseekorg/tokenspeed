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

"""Single-request KDA prefill against the two original state operations."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.attention.gdn.triton import prepare_prefill_state_inputs
from tokenspeed_kernel.ops.attention.kda import (
    KdaRetainedHistory,
    kda_materialize_retained_state,
)
from tokenspeed_kernel.ops.attention.kda.retained_prefill import try_prepare_retained
from utils import is_cdna5

if not is_cdna5():
    pytest.skip("Requires gfx1250", allow_module_level=True)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("window", [6, 8])
@pytest.mark.parametrize("strided", [False, True])
def test_retained_prefill(dtype, window, strided):
    """Compare all pages including null, untouched and in-place destinations."""
    rng = torch.Generator(device="cuda").manual_seed(272)

    def rand(*shape, dtype=torch.float32):
        return torch.randn(*shape, dtype=dtype, device="cuda", generator=rng)

    def equal(a, b):
        assert a.dtype == b.dtype
        assert torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )

    step = 2 if strided else 1
    pages = rand(6, 12, 128, 128 * step, dtype=dtype)[..., ::step]
    conv = rand(5, 4608, 3 * step, dtype=torch.bfloat16)[..., ::step]
    conv[0].fill_(float("nan"))
    pages[0].fill_(float("nan"))
    state = torch.zeros((4, 2), device="cuda", dtype=torch.int32)
    records = rand(4, 2, 3, 12, 16, 128)[:, 1]
    ring = rand(4, 2, window + 3, 4608, dtype=torch.bfloat16)[:, 1]
    indices = torch.zeros((3, 2), device="cuda", dtype=torch.int64)
    source, live, slot = indices[:, :1].unbind()
    history = KdaRetainedHistory(*records.unbind(1), state[:, :1], live, slot)
    inputs = dict(
        history=history,
        recurrent_layout="v_major",
        qkv_ring=ring,
        retained_slot_state=state,
    )

    def run():
        return try_prepare_retained(conv, pages, source, dtype=torch.float32, **inputs)

    original_conv = conv.clone()
    original_pages = pages.clone()
    for src, dst, count, seed in (
        (0, 2, 0, 0),
        (-1, -1, 0, 0),
        (1, 2, 0, 0),
        (1, 2, 4, 0),
        (1, 2, 0, 1),
        (1, 2, 4, window + 3),
        (1, 1, 16, 2),
        (5, 4, 1, 0),
        (1, -1, 3, 5),
    ):
        source.fill_(src)
        live.fill_(dst)
        slot.fill_(1)
        state[1, 0].fill_(count)
        state[1, 1].fill_(seed)
        old_state = state.clone()
        conv.copy_(original_conv)
        ref, flags = prepare_prefill_state_inputs(
            conv, pages, source, live, dtype=torch.float32
        )
        kda_materialize_retained_state(
            ref, source_indices=source, conv_pool=conv, **inputs
        )
        expected_conv = conv.clone()
        conv.copy_(original_conv)
        actual, initial = run()
        equal(actual, ref)
        equal(initial, flags)
        equal(conv, expected_conv)
        equal(pages, original_pages)
        equal(state, old_state)

    # An unsupported batch must not modify the destination or slot state.
    before = conv.clone()
    result = try_prepare_retained(
        conv, pages, source.expand(2), dtype=torch.float32, **inputs
    )
    assert result is None
    equal(conv, before)
    equal(state, old_state)
