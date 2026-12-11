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

"""Host-side selection and input validation for the Ascend GQA prologue."""

from dataclasses import replace

import pytest
import torch
from tokenspeed_kernel.ops.attention.prologue import (
    HeadKVCache,
    RopeStyle,
    Rotary,
    gqa_prologue,
)
from tokenspeed_kernel.platform import ArchVersion
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature


@pytest.fixture
def ascend_platform(h100_platform, monkeypatch):
    from tokenspeed_kernel.ops.attention.prologue import ascend as ascend_mod

    monkeypatch.setattr(ascend_mod, "_resolve_gqa_prologue_op", lambda: object())
    return replace(
        h100_platform,
        vendor="ascend",
        arch_version=ArchVersion(9, 1),
        device_name="Ascend",
    )


def _traits(**changes):
    return {
        "head_dim": 96,
        "token_heads": 21,
        "has_norm": False,
        "relative_norm": False,
        "kv_conv": "none",
        "kv_format": "native",
        "kv_convert": False,
        "fp8_query": False,
        "mrope": False,
        "partial_rotary": False,
        "return_kv": False,
        "rope_style": "none",
    } | changes


@pytest.mark.parametrize(
    ("dtype", "traits", "features"),
    [
        (torch.bfloat16, _traits(), frozenset()),
        (
            torch.float16,
            _traits(
                has_norm=True,
                kv_convert=True,
                partial_rotary=True,
                return_kv=True,
                rope_style="neox",
            ),
            frozenset({"materialized_qk_norm"}),
        ),
        (
            torch.bfloat16,
            _traits(has_norm=True, rope_style="gptj"),
            frozenset(),
        ),
        (
            torch.bfloat16,
            _traits(head_dim=512, has_norm=True, rope_style="neox"),
            frozenset(),
        ),
    ],
)
def test_ascend_selects_fused_for_native_cache(
    ascend_platform, dtype, traits, features
):
    selected = select_kernel(
        "attention",
        "gqa_prologue",
        format_signature(q=dense_tensor_format(dtype)),
        platform=ascend_platform,
        traits=traits,
        features=features,
    )
    assert selected.name == "ascend_gqa_prologue"


def test_ascend_falls_back_to_composite_when_native_op_unavailable(
    ascend_platform, monkeypatch
):
    from tokenspeed_kernel.ops.attention.prologue import ascend as ascend_mod

    monkeypatch.setattr(ascend_mod, "_resolve_gqa_prologue_op", lambda: None)
    selected = select_kernel(
        "attention",
        "gqa_prologue",
        format_signature(q=dense_tensor_format(torch.bfloat16)),
        platform=ascend_platform,
        traits=_traits(has_norm=True, rope_style="neox"),
    )
    assert selected.name == "composite_gqa_prologue"


@pytest.mark.parametrize(
    "traits",
    [
        _traits(kv_format="fp8"),
        _traits(fp8_query=True),
        _traits(mrope=True, rope_style="neox"),
        _traits(relative_norm=True, kv_conv="decode"),
        _traits(head_dim=514),
        _traits(head_dim=1024),
    ],
    ids=[
        "fp8-cache",
        "fp8-query",
        "multimodal-rope",
        "relative-norm-with-conv",
        "head-dim-514",
        "head-dim-1024",
    ],
)
def test_ascend_selects_composite_for_unfused_traits(ascend_platform, traits):
    selected = select_kernel(
        "attention",
        "gqa_prologue",
        format_signature(q=dense_tensor_format(torch.bfloat16)),
        platform=ascend_platform,
        traits=traits,
    )
    assert selected.name == "composite_gqa_prologue"


def test_ascend_solution_requires_activation_signature_and_capability(
    ascend_platform, h100_platform
):
    for platform, dtype in (
        (ascend_platform, torch.float32),
        (h100_platform, torch.float16),
    ):
        with pytest.raises(NoKernelFoundError):
            select_kernel(
                "attention",
                "gqa_prologue",
                format_signature(q=dense_tensor_format(dtype)),
                platform=platform,
                traits=_traits(),
                solution="ascend",
            )


def test_ascend_empty_request_returns_empty_activations(ascend_platform):
    dtype, dim = torch.float16, 64
    q = torch.empty((0, 4, dim), dtype=dtype)
    k = torch.empty((0, 2 * dim), dtype=dtype)
    v = torch.empty_like(k)
    k_cache = torch.full((3, 2, dim), -9, dtype=torch.bfloat16)
    v_cache = torch.full_like(k_cache, -9)
    cache = HeadKVCache(k_cache, v_cache, None, torch.empty(0, dtype=torch.int64))
    selected = select_kernel(
        "attention",
        "gqa_prologue",
        format_signature(q=dense_tensor_format(dtype)),
        platform=ascend_platform,
        traits=_traits(head_dim=dim, token_heads=0, kv_convert=True, return_kv=True),
    )
    result = selected(
        q=q,
        k=k,
        v=v,
        norm=None,
        rotary=None,
        cache=cache,
        query_dtype=dtype,
        return_kv=True,
        enable_pdl=False,
    )
    assert result.q.shape == (0, 4 * dim)
    assert result.q.dtype == dtype
    torch.testing.assert_close(result.k, k, atol=0, rtol=0)
    torch.testing.assert_close(result.v, v, atol=0, rtol=0)
    assert (k_cache == -9).all() and (v_cache == -9).all()


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("different-activation-types", "must share a dtype"),
        ("too-many-slots", "cache slots"),
        ("odd-rotary-width", "rotary width 63 is odd"),
        ("wrong-query-dtype", "returns the query in"),
    ],
)
def test_public_entry_validates_before_ascend_dispatch(case, message):
    dtype = torch.bfloat16
    q = torch.empty((3, 4 * 64), dtype=dtype)
    k = torch.empty((3, 2 * 64), dtype=dtype)
    v = torch.empty_like(k)
    cache = HeadKVCache(
        k_cache=torch.empty((8, 2, 64), dtype=dtype),
        v_cache=torch.empty((8, 2, 64), dtype=dtype),
        scales=None,
        slots=torch.arange(4 if case == "too-many-slots" else 3),
    )
    rotary = (
        Rotary(torch.empty(8, 63), torch.arange(3), RopeStyle.NEOX, None)
        if case == "odd-rotary-width"
        else None
    )
    if case == "different-activation-types":
        k = k.to(torch.float16)
    with pytest.raises(ValueError, match=message):
        gqa_prologue(
            q,
            k,
            v,
            norm=None,
            rotary=rotary,
            cache=cache,
            query_dtype=torch.float32 if case == "wrong-query-dtype" else dtype,
            return_kv=False,
            solution="ascend",
            override=None,
        )
