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

"""Reject invalid public score buffers before selecting or launching a kernel."""

import pytest
import torch


@pytest.mark.parametrize("solution", [None, "triton"])
@pytest.mark.parametrize(
    "case,error",
    [
        ("scores_width", "Scores"),
        ("scores_heads", "Scores"),
        ("scores_dtype", "Scores"),
        ("query_rows", "Query rows"),
        ("table_rows", "Block table"),
        ("table_stride", "Block table"),
        ("length_stride", "Sequence lengths"),
        ("query_width", "positive"),
    ],
)
def test_invalid_score_inputs_fail_before_launch(case, error, solution):
    # Invalid CPU tensors must be rejected before any device kernel is selected.
    from tokenspeed_kernel.ops.attention.msa import msa_decode_scores

    query = torch.ones((2, 1, 128), dtype=torch.bfloat16)
    cache = torch.zeros((4, 128, 72), dtype=torch.uint8)
    table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    lengths = torch.tensor([129, 129], dtype=torch.int32)
    scores = torch.empty((2, 1, 2), dtype=torch.float32)
    width = 1
    if case == "scores_width":
        scores = scores[:, :, :1]
    elif case == "scores_heads":
        scores = scores.expand(2, 2, 2)
    elif case == "scores_dtype":
        scores = scores.bfloat16()
    elif case == "query_rows":
        query = query[:1]
    elif case == "table_rows":
        table = table[:1]
    elif case == "table_stride":
        table = table.repeat_interleave(2, dim=-1)[:, ::2]
    elif case == "length_stride":
        lengths = lengths.repeat_interleave(2)[::2]
    elif case == "query_width":
        width = 0
    with pytest.raises(ValueError, match=error):
        msa_decode_scores(
            query,
            cache,
            scores,
            table,
            lengths,
            decode_query_len=width,
            scale=1.0,
            init_blocks=0,
            local_blocks=0,
            solution=solution,
        )
