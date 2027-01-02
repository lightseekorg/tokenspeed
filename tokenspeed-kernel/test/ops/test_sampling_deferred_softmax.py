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

"""Portable Triton tests for deferred uncut large-vocabulary softmax."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.sampling._deferred_target import (
    DEFERRED_TARGET_UNCUT,
    materialize_deferred_rows_torch,
)
from tokenspeed_kernel.ops.sampling.triton.large_vocab_softmax import (
    _triton_softmax_pass1,
    _triton_softmax_pass2_deferred,
    triton_large_vocab_softmax_deferred,
    triton_large_vocab_softmax_deferred_uncut,
)
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_triton_large_vocab_softmax_deferred_uncut_parity(
    device: str, dtype: torch.dtype
) -> None:
    """Uncut deferred softmax matches deferred softmax with zero recompiles."""
    selected = select_kernel(
        "sampling",
        "large_vocab_softmax_deferred_uncut",
        format_signature(logits=dense_tensor_format(dtype)),
    )
    assert selected.name == "triton_large_vocab_softmax_deferred_uncut"
    assert selected.impl is triton_large_vocab_softmax_deferred_uncut

    torch.manual_seed(41)
    vocab = 65536
    max_rows = 17
    logits = torch.randn((max_rows, vocab), dtype=dtype, device=device)
    temps = torch.linspace(0.6, 1.4, max_rows, device=device)
    top_ks = torch.full((max_rows,), 1 << 30, dtype=torch.int32, device=device)
    top_ks[::4] = 1
    top_ps = torch.ones((max_rows,), dtype=torch.float32, device=device)

    warm_out = torch.empty((4, vocab), dtype=torch.float32, device=device)
    selected(
        logits[:4],
        warm_out,
        temp_arr=temps[:4],
        top_ks=top_ks[:4],
        top_ps=top_ps[:4],
        enable_pdl=False,
    )

    with assert_no_triton_compile(
        _triton_softmax_pass1, _triton_softmax_pass2_deferred
    ):
        for rows in (1, 8, max_rows):
            sentinel = torch.full(
                (rows, vocab), 7.5, dtype=torch.float32, device=device
            )
            ref_buf = torch.empty((rows, vocab), dtype=torch.float32, device=device)
            got_out, got_def = selected(
                logits[:rows],
                sentinel,
                temp_arr=temps[:rows],
                top_ks=top_ks[:rows],
                top_ps=top_ps[:rows],
                enable_pdl=False,
            )
            ref_out, ref_def = triton_large_vocab_softmax_deferred(
                logits[:rows],
                ref_buf,
                temp_arr=temps[:rows],
                top_ks=top_ks[:rows],
                top_ps=top_ps[:rows],
                enable_pdl=False,
            )
            assert (got_out == 7.5).all()
            torch.testing.assert_close(
                got_def.row_state, ref_def.row_state, rtol=0, atol=0
            )
            uncut_mask = got_def.row_state == DEFERRED_TARGET_UNCUT
            if uncut_mask.any():
                torch.testing.assert_close(
                    got_def.row_stats[uncut_mask],
                    ref_def.row_stats[uncut_mask],
                    rtol=0,
                    atol=0,
                )
            torch.testing.assert_close(
                materialize_deferred_rows_torch(got_out, got_def),
                materialize_deferred_rows_torch(ref_out, ref_def),
                rtol=0,
                atol=0,
            )
