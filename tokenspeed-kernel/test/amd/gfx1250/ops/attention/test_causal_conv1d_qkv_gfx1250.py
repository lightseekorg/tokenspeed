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

"""Single-request row loads and batched QKV convolution on gfx1250."""

import pytest
import torch
from tokenspeed_kernel.ops import conv
from tokenspeed_kernel.ops.attention.gdn._triton.causal_conv1d_metadata import (
    build_causal_conv1d_capacity_metadata,
    build_causal_conv1d_prefill_metadata,
)
from tokenspeed_kernel.selection import kernel_override
from utils import assert_no_triton_compile, is_cdna5

if not is_cdna5():
    pytest.skip("requires gfx1250", allow_module_level=True)

_PORTABLE = "triton_causal_conv1d_prefill_qkv"
_ROWS = "triton_causal_conv1d_prefill_qkv_rows_gfx1250"


def _run(lengths, capacity=False, history=True, bias=False):
    gen = torch.Generator(device="cuda").manual_seed(173)
    lengths = torch.tensor(lengths)
    bounds = torch.nn.functional.pad(lengths.cumsum(0), (1, 0)).to(
        device="cuda", dtype=torch.int32
    )
    tokens = int(lengths.sum())
    metadata = (
        build_causal_conv1d_capacity_metadata(bounds, tokens, 8)
        if capacity
        else build_causal_conv1d_prefill_metadata(bounds, lengths, 8)
    )

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=gen)

    dim = 1024
    x = rand(tokens, dim + 128)[:, :dim].T
    states = rand(6, dim, 3)
    args = (x, rand(dim, 4), rand(dim) if bias else None)
    kwargs = dict(
        query_start_loc=bounds,
        cache_indices=torch.arange(len(lengths), device="cuda", dtype=torch.int32) * 2
        + 1,
        has_initial_state=torch.full((len(lengths),), history, device="cuda"),
        prefill_metadata=metadata,
        key_dim=256,
        l2norm_head_dim=None,
    )
    reference = states.clone()
    with kernel_override("conv", "causal_conv1d_prefill_qkv", _PORTABLE):
        expected = conv.causal_conv1d_qkv_fn(*args, reference, **kwargs)
    actual = conv.causal_conv1d_qkv_fn(*args, states, **kwargs)
    for a, b in zip((*actual, states), (*expected, reference), strict=True):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))


def test_qkv_dispatch_switches_with_request_layout(monkeypatch):
    selected = []
    select = conv.select_kernel

    def observe(*args, **kwargs):
        kernel = select(*args, **kwargs)
        selected.append(kernel.name)
        return kernel

    monkeypatch.setattr(conv, "select_kernel", observe)
    # Same total and dtype throughout, including the return to a cached choice.
    for lengths, capacity, expected in [
        ([13], False, _ROWS),
        ([1, 12], False, _PORTABLE),
        ([13], True, _PORTABLE),
        ([13], False, _ROWS),
    ]:
        selected.clear()
        _run(lengths, capacity)
        assert selected == [_PORTABLE, expected]


@pytest.mark.parametrize("history", [True, False])
@pytest.mark.parametrize("bias", [True, False])
def test_qkv_history_and_partial_chunks(history, bias):
    from tokenspeed_kernel_amd.ops.gfx950.conv.causal_conv1d_rows import (
        _causal_conv1d_fwd_rows_kernel,
    )

    # The second metadata array starts after the chunk count. Warm both
    # pointer alignments before varying the number of chunks.
    for length in (8, 32):
        _run([length], history=history, bias=bias)
    with assert_no_triton_compile(_causal_conv1d_fwd_rows_kernel):
        for length in (1, 2, 3, 7, 9, 33, 127, 256, 511):
            _run([length], history=history, bias=bias)
