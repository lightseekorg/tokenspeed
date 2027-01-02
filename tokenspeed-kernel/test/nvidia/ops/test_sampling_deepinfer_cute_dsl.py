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

"""CUDA address bounds and alignment for the DeepInfer sampler."""

import pytest
import torch
from tokenspeed_kernel.ops.sampling.deepinfer import plan_deepinfer
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform().is_nvidia, reason="requires NVIDIA Hopper or Blackwell"
)

_VOCAB = 163840


def test_deepinfer_wide_row_offset():
    rows = (1 << 31) // _VOCAB + 2
    # Logits and probabilities each span just over 2**31 FP32 elements.
    if torch.cuda.mem_get_info()[0] < 19 * 1024**3:
        pytest.skip("Need 19 GiB of free GPU memory for the large-offset check")
    scores = torch.zeros((rows, _VOCAB), device="cuda")
    scores[-1, -2] = 100.0
    t = scores.new_ones(rows)
    keys = torch.arange(rows, device="cuda")
    plan = plan_deepinfer(scores.device, _VOCAB, 1)
    ids, p, _ = plan.kernel(
        scores,
        t,
        t,
        t.int() * _VOCAB,
        keys,
        keys,
        draft_probs=None,
        draft_ids=None,
        verify=None,
        eos_token_id=2,
    )
    assert ids[-1].item() == _VOCAB - 2
    assert p[-1, -2] == 1.0
    assert torch.equal(p[0], p[-2])


def test_deepinfer_rejects_misaligned_view():
    # A contiguous view can still start four bytes into an allocation.
    logits = torch.empty(_VOCAB + 1, device="cuda")[1:].view(1, _VOCAB)
    t = logits.new_ones(1)
    kernel = plan_deepinfer(logits.device, _VOCAB, 1).kernel
    with pytest.raises(ValueError, match="16-byte aligned"):
        kernel(
            logits,
            t,
            t,
            t.int(),
            t.long(),
            t.long(),
            draft_probs=None,
            draft_ids=None,
            verify=None,
            eos_token_id=2,
        )


@pytest.mark.parametrize("eos_token_id", [-1, _VOCAB])
def test_deepinfer_rejects_out_of_range_eos(eos_token_id):
    logits = torch.zeros((1, _VOCAB), device="cuda")
    t = logits.new_ones(1)
    kernel = plan_deepinfer(logits.device, _VOCAB, 1).kernel
    with pytest.raises(ValueError, match="EOS must be in the output vocabulary"):
        kernel(
            logits,
            t,
            t,
            t.int(),
            t.long(),
            t.long(),
            draft_probs=None,
            draft_ids=None,
            verify=None,
            eos_token_id=eos_token_id,
        )
