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

import pytest
import torch
from tokenspeed_kernel.platform import current_platform

if not torch.cuda.is_available() or not current_platform().is_ppu:
    pytest.skip("requires a PPU device", allow_module_level=True)

from tokenspeed.runtime.layers.attention.mm_encoder_attention import _resolve_backend


@pytest.mark.parametrize("lengths", [(17, 17), (17, 9)])
def test_default_encoder_attention_preserves_packed_sequence_boundaries(lengths):
    # Vision projections hand the backend strided [tokens, heads, dim] views.
    head_dim = 80
    packed = torch.randn(
        sum(lengths), 3, 4, head_dim, device="cuda", dtype=torch.bfloat16
    )
    q, k, v = packed.unbind(1)
    boundaries = [0, lengths[0], sum(lengths)]
    actual = _resolve_backend(None)(
        q,
        k,
        v,
        cu_seqlens=torch.tensor(boundaries, device="cuda", dtype=torch.int32),
        bsz=2,
        seq_len=max(lengths),
        max_seqlen=max(lengths),
    )
    reference = []
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        query, key, value = (t[start:end].transpose(0, 1).float() for t in (q, k, v))
        logits = query @ key.transpose(-1, -2) * head_dim**-0.5
        reference.append((logits.softmax(-1) @ value).transpose(0, 1))
    torch.testing.assert_close(
        actual, torch.cat(reference).to(actual.dtype), atol=1e-2, rtol=1e-2
    )
