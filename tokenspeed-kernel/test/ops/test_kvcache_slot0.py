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

"""Reserved-zero scatter policy is independent of flat/paged storage."""

import pytest
import torch


@pytest.fixture(params=["cuda", "npu"])
def device(request):
    if request.param == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("requires NPU")
    elif not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


@pytest.mark.parametrize("entry", ["store", "composite"])
@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("skip_zero", [False, True])
def test_store_sentinel_policy(device, paged, skip_zero, entry):
    from tokenspeed_kernel.ops.kvcache.triton import store_kv_cache

    source = torch.arange(4 * 128).reshape(4, 1, 128).bfloat16()
    shape = (2, 128, 1, 128) if paged else (256, 1, 128)
    k = torch.full(shape, -7.0, dtype=torch.bfloat16, device=device)
    v = torch.full_like(k, -7.0)
    loc = torch.tensor([-1, 0, 128, -129], dtype=torch.int64, device=device)
    if entry == "store":
        store_kv_cache(
            source.to(device),
            -source.to(device),
            k,
            v,
            loc,
            enable_pdl=False,
            skip_zero_slot=skip_zero,
        )
    else:
        from tokenspeed_kernel.ops.attention.prologue.composite import _write_kv
        from tokenspeed_kernel.ops.attention.prologue.types import HeadKVCache

        cache = HeadKVCache(k, v, None, loc, skip_zero_slot=skip_zero)
        _write_kv(cache, source.to(device), -source.to(device), enable_pdl=False)
    expected = torch.full((256, 1, 128), -7.0, dtype=torch.bfloat16)
    expected[128] = source[2]
    if not skip_zero:
        expected[0] = source[1]
    torch.testing.assert_close(k.cpu().reshape_as(expected), expected, rtol=0, atol=0)
    expected[128] = -source[2]
    if not skip_zero:
        expected[0] = -source[1]
    torch.testing.assert_close(v.cpu().reshape_as(expected), expected, rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [64, 32768])
def test_reserved_zero_policy_survives_batch_chunking(device, tokens):
    from tokenspeed_kernel.ops.kvcache.triton import store_kv_cache

    source = torch.ones(tokens, 1, 128, dtype=torch.bfloat16, device=device)
    loc = torch.zeros(tokens, dtype=torch.int64, device=device)
    loc[0] = 128
    loc[-1] = 129
    k = torch.full((2, 128, 1, 128), -7.0, dtype=torch.bfloat16, device=device)
    v = torch.full_like(k, -7.0)
    store_kv_cache(source, -source, k, v, loc, enable_pdl=False, skip_zero_slot=True)
    expected = torch.full(k.shape, -7.0, dtype=torch.bfloat16)
    expected[1, :2] = 1.0
    torch.testing.assert_close(k.cpu(), expected, rtol=0, atol=0)
    expected[1, :2] = -1.0
    torch.testing.assert_close(v.cpu(), expected, rtol=0, atol=0)
