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

"""Replay the sampling mask with different grammar states on Ascend."""

import pytest
import torch

pytest.importorskip("torch_npu")
pytestmark = pytest.mark.skipif(
    not torch.npu.is_available(), reason="requires Ascend NPU"
)

from tokenspeed.runtime.grammar.base_grammar_backend import (  # noqa: E402
    get_apply_vocab_mask_func,
)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_xgrammar_replay_changes_allowed_tokens(dtype):
    apply = get_apply_vocab_mask_func("xgrammar")
    values = torch.arange(2 * 65, dtype=dtype).reshape(2, 65)
    source = values.to("npu")
    logits = torch.empty_like(source)
    mask = torch.full((2, 3), -1, dtype=torch.int32, device="npu")
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
            logits.copy_(source)
            apply(logits=logits, vocab_mask=mask)

        for words in (
            [[-1, -1, -1], [-1, -1, -1]],
            [[-(1 << 31), 1, 1], [0, 0, 0]],
            [[0, 0, 0], [1, -(1 << 31), 0]],
        ):
            mask.copy_(torch.tensor(words, dtype=torch.int32))
            graph.replay()
            allowed = torch.tensor(
                [
                    [
                        bool(row[token // 32] & (1 << (token % 32)))
                        for token in range(65)
                    ]
                    for row in words
                ]
            )
            assert torch.equal(logits.cpu(), values.masked_fill(~allowed, -torch.inf))


def test_short_mask_preserves_uncovered_and_strided_logits():
    apply = get_apply_vocab_mask_func("xgrammar")
    storage = torch.zeros((1, 68), device="npu")
    mask = torch.tensor([[-(1 << 31)]], dtype=torch.int32, device="npu")
    with pytest.warns(UserWarning, match="left unmasked"):
        apply(logits=storage[:, ::2], vocab_mask=mask)
    expected = torch.zeros(1, 68)
    expected[:, :62:2] = -torch.inf
    assert torch.equal(storage.cpu(), expected)
