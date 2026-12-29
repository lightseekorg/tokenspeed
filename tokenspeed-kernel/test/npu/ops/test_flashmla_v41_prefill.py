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


"""Ascend sparse prefill against a dense FP32 reference."""

import pytest
import torch

pytest.importorskip("torch_npu")
pytest.importorskip("flash_mla")
from tokenspeed_kernel.ops.attention.dsv41 import selected_attention
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform().is_ascend_950, reason="requires Ascend 950"
)


@pytest.mark.parametrize("heads,with_sink", [(19, False), (64, True), (128, False)])
def test_compact_prefill(heads, with_sink):
    rng = torch.Generator().manual_seed(735)
    q = (torch.randn(5, heads, 512, generator=rng) * 0.4).bfloat16()
    kv = torch.randn(100, 1, 512, generator=rng).bfloat16()
    indices = torch.arange(73).expand(5, -1).clone()
    indices[1, 14:] = -1
    indices[2] = -1
    indices[3] = 7
    sink = torch.linspace(2, 4, heads) if with_sink else None
    keys = kv[indices.clamp_min(0), 0].float()
    scores = torch.einsum("thd,tkd->thk", q.float(), keys) * 512**-0.5
    scores.masked_fill_((indices == -1).unsqueeze(1), -torch.inf)
    logsum = scores.logsumexp(-1)
    denom = torch.logaddexp(logsum, sink) if with_sink else logsum
    prob = torch.nan_to_num((scores - denom.unsqueeze(-1)).exp())
    expected = torch.einsum("thk,tkd->thd", prob, keys)
    q = q.to("npu")
    cache = torch.empty((1, 64, 528), dtype=torch.uint8, device=q.device)
    dest = torch.empty_like(q)
    lse = None if with_sink else torch.empty_like(logsum, device=q.device)
    result = selected_attention(
        q,
        cache,
        None,
        None,
        None,
        None,
        None,
        None if sink is None else sink.to(q.device),
        512**-0.5,
        dest,
        2,
        None,
        kv.to(q.device),
        indices.to(q.device),
        lse=lse,
    )
    assert result.data_ptr() == dest.data_ptr()
    torch.testing.assert_close(result.cpu().float(), expected, rtol=0.008, atol=0.002)
    if lse is not None:
        torch.testing.assert_close(lse.cpu(), logsum, rtol=1e-4, atol=0.001)


def test_paged_decode_uses_both_cache_fields():
    from tokenspeed_kernel.numerics.torch.attention.dsv41 import (
        torch_dsv41_cache_quantize,
    )
    from tokenspeed_kernel.ops.attention import dsv41

    rng = torch.Generator().manual_seed(339)
    fields = []
    keys = []
    for fmt, size in (("swa", 528), ("global", 288)):
        source = torch.randn(80, 512, generator=rng).bfloat16()
        _, decoded = torch_dsv41_cache_quantize(source, fmt)
        cache = torch.zeros((3, 64, size), device="npu", dtype=torch.uint8)
        slots = torch.arange(80, device="npu") + 64
        dsv41.cache_scatter(source.npu(), cache, slots, fmt)
        selection = (torch.arange(128).expand(2, -1) + 64).int().clone()
        selection[0, 13:] = -1
        selection[1, 22:] = -1
        counts = torch.tensor([13, 22], device="npu", dtype=torch.int32)
        fields.extend((cache, selection.npu(), counts))
        keys.append(decoded)
    q = (torch.randn(2, 64, 512, generator=rng) * 0.3).bfloat16()
    sink = torch.full((64,), 2.0)
    out = dsv41.selected_attention(
        q.npu(),
        *fields,
        sink.npu(),
        512**-0.5,
        None,
        8,
        dsv41.new_attention_schedule(),
        None,
        None,
        lse=None
    )
    for i, count in enumerate((13, 22)):
        kv = torch.cat([field[:count] for field in keys])
        scores = q[i].float() @ kv.T * 512**-0.5
        prob = torch.cat((scores, sink[:, None]), dim=1).softmax(-1)[:, :-1]
        torch.testing.assert_close(
            out[i].cpu().float(), prob @ kv, rtol=0.01, atol=0.003
        )
