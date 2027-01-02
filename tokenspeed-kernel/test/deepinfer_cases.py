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

"""Inputs and independent integer checks for portable Triton vocabulary layouts."""

from functools import cache

import pytest
import torch
from deepinfer_reference import _expected
from tokenspeed_kernel.ops.sampling.deepinfer import plan_deepinfer
from tokenspeed_kernel.platform import current_platform

_PLATFORM = current_platform()
if not (_PLATFORM.is_npu or _PLATFORM.is_amd):
    pytest.skip("requires Ascend or AMD Triton", allow_module_level=True)
_DEVICE = "npu" if _PLATFORM.is_npu else "cuda"
_ACCELERATOR = torch.npu if _PLATFORM.is_npu else torch.cuda


@cache
def _kernel(device, vocab):
    return plan_deepinfer(device, vocab, 8).kernel


def sample(logits, *args, **kwargs):
    return _kernel(logits.device, logits.shape[1])(logits, *args, **kwargs)


def inputs(rows, vocab):
    return [
        torch.full((rows,), value, device=_DEVICE, dtype=dtype)
        for value, dtype in [
            (1.0, torch.float32),
            (1.0, torch.float32),
            (vocab, torch.int32),
            (123, torch.int64),
            (17, torch.int64),
        ]
    ]


def check_integer_draw_and_batch_invariance(vocab):
    torch.manual_seed(42)
    logits = torch.randn(4, vocab).to(_DEVICE)
    args = inputs(4, vocab)
    args[-2].copy_(torch.tensor([0, -1, 2147483648, 123456789123], device=_DEVICE))
    ids, probs, accepted = sample(
        logits, *args, draft_probs=None, draft_ids=None, verify=None, eos_token_id=0
    )
    expected, _ = _expected(
        probs.cpu(), args[-2].cpu().tolist(), args[-1].cpu().tolist()
    )
    assert ids.cpu().tolist() == expected
    assert accepted is None
    for row in range(4):
        one, p, _ = sample(
            logits[row : row + 1],
            # Match the request pool's aligned index_select outputs. The
            # large-batch test also exercises unaligned parameter slices.
            *(a[row : row + 1].clone() for a in args),
            draft_probs=None,
            draft_ids=None,
            verify=None,
            eos_token_id=0,
        )
        assert torch.equal(one, ids[row : row + 1])
        assert torch.equal(p, probs[row : row + 1])


def check_tree_pairing(vocab):
    torch.manual_seed(777)
    rows = 32
    logits = torch.randn(rows, vocab).to(_DEVICE)
    q = torch.randn(rows, vocab).softmax(-1).to(_DEVICE)
    candidate = q.argmax(-1).int()
    args = inputs(rows, vocab)
    args[-2].copy_(torch.arange(rows, device=_DEVICE) + 2147483648)
    verify = torch.ones(rows, device=_DEVICE, dtype=torch.bool)
    ids, probs, accepted = sample(
        logits, *args, draft_probs=q, draft_ids=candidate, verify=verify, eos_token_id=0
    )
    expected, accept = _expected(
        probs.cpu(),
        args[-2].cpu().tolist(),
        args[-1].cpu().tolist(),
        q.cpu(),
        candidate.cpu().tolist(),
    )
    assert ids.cpu().tolist() == expected
    assert accepted.cpu().tolist() == accept
    verify[::2] = False
    mixed, _, flags = sample(
        logits, *args, draft_probs=q, draft_ids=candidate, verify=verify, eos_token_id=0
    )
    fresh, _, _ = sample(
        logits, *args, draft_probs=None, draft_ids=None, verify=None, eos_token_id=0
    )
    assert torch.equal(mixed[::2], fresh[::2])
    assert torch.equal(mixed[1::2], ids[1::2])
    assert flags[::2].all()
