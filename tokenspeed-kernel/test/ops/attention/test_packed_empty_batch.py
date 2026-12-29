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

"""Empty packed batches return zeros without touching state or launching kernels."""

import pytest
import torch


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("capacity", [0, 3])
def test_gdn_packed_empty_batch(dtype, capacity):
    from tokenspeed_kernel.ops.attention.gdn.packed_triton import (
        triton_gdn_decode_packed,
    )

    q = torch.empty(1, capacity, 2, 8, dtype=dtype)
    v = torch.empty(1, capacity, 4, 8, dtype=dtype)
    state = torch.randn(2, 4, 8, 8, dtype=dtype)
    before = state.clone()
    out = triton_gdn_decode_packed(
        q,
        q,
        v,
        A_log=torch.zeros(4),
        a=torch.empty(1, capacity, 4, dtype=dtype),
        dt_bias=torch.zeros(4),
        b=torch.empty(1, capacity, 4, dtype=dtype),
        initial_state=state,
        initial_state_indices=torch.empty(0, dtype=torch.int32),
        output_state=state,
        output_state_indices=torch.empty(0, 4, dtype=torch.int32),
        query_start_loc=torch.zeros(1, dtype=torch.int32),
        verify_width=4,
        scale=None,
        use_qk_l2norm=False,
    )
    assert out.shape == (1, capacity, 4, 8)
    assert out.dtype == dtype and out.device == q.device
    assert torch.count_nonzero(out) == 0
    assert torch.equal(state, before)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("capacity", [0, 3])
@pytest.mark.parametrize("with_payload", [False, True])
def test_conv_packed_empty_batch(dtype, capacity, with_payload):
    from tokenspeed_kernel.ops.conv.triton import triton_causal_conv1d_packed_verify

    x = torch.empty(capacity, 16, dtype=dtype)
    state = torch.randn(2, 16, 3, dtype=dtype)
    before = state.clone()
    payload = torch.empty(0, 24, dtype=dtype)
    gates = torch.empty(capacity, 4, dtype=dtype)
    out = triton_causal_conv1d_packed_verify(
        x,
        state,
        torch.empty(16, 4, dtype=dtype),
        None,
        "silu",
        torch.zeros(1, dtype=torch.int32),
        torch.empty(0, dtype=torch.int32),
        torch.empty(0, 4, dtype=torch.int32),
        (payload, gates, gates) if with_payload else None,
    )
    assert out.shape == x.shape
    assert out.dtype == dtype and out.device == x.device
    assert torch.count_nonzero(out) == 0
    assert torch.equal(state, before)
    assert payload.numel() == 0
