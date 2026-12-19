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

"""The native index format must fail capability selection before a forward."""

import pytest
import torch
from tokenspeed_kernel.platform import Platform
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import (
    MXFP8_BLOCK_SCALE,
    dense_tensor_format,
    format_signature,
    tensor_format,
)


@pytest.mark.parametrize(
    "platform_fixture,supported",
    [
        ("mi350_platform", True),
        ("mi450_platform", False),
        ("h100_platform", False),
        ("b200_platform", False),
    ],
)
def test_mxfp4_capability_matches_nested_providers(
    request, monkeypatch, platform_fixture, supported
):
    from tokenspeed_kernel.ops.attention.msa import validate_msa_mxfp4_index_cache

    platform = request.getfixturevalue(platform_fixture)
    monkeypatch.setattr(Platform, "_instance", platform)

    if supported:
        validate_msa_mxfp4_index_cache(128)
    else:
        with pytest.raises(ValueError, match="registered store and decode kernels"):
            validate_msa_mxfp4_index_cache(128)

    for kv_dtype in (torch.bfloat16, torch.float8_e4m3fn):
        signature = format_signature(
            q=dense_tensor_format(torch.bfloat16),
            index_q=dense_tensor_format(torch.bfloat16),
            index_k=dense_tensor_format(torch.bfloat16),
            k_cache=dense_tensor_format(kv_dtype),
            v_cache=dense_tensor_format(kv_dtype),
            index_k_cache=tensor_format("mxfp4", torch.uint8, scale=MXFP8_BLOCK_SCALE),
        )
        for mode in ("msa_decode_with_kvcache", "msa_extend_with_kvcache"):
            kwargs = dict(
                platform=platform,
                traits={
                    "head_dim": 128,
                    "index_head_dim": 128,
                    "page_size": 128,
                    "topk": 16,
                },
            )
            if supported:
                select_kernel("attention", mode, signature, **kwargs)
            else:
                with pytest.raises(NoKernelFoundError):
                    select_kernel("attention", mode, signature, **kwargs)
