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

"""gfx1250 KVP decode combine of received DCP records with the absorbed MLA
value projection in one launch."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna5

if not is_cdna5():
    pytest.skip(
        "AMD CDNA5 is required for the gfx1250 DCP combine and projection",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.attention.mla import mla_project_value  # noqa: E402
from tokenspeed_kernel.ops.attention.mla._triton.dcp import (  # noqa: E402
    combine_dcp_attention_partials,
    dispatch_dcp_attention_partials,
)
from tokenspeed_kernel.ops.attention.mla.gluon import (  # noqa: E402
    gluon_dcp_combine_project,
    gluon_dcp_combine_project_supported,
)
from tokenspeed_kernel.selection import select_kernel  # noqa: E402
from tokenspeed_kernel.signature import (  # noqa: E402
    dense_tensor_format,
    format_signature,
)

# K3.1 at TP8 under KVP8: 12 local heads, 512-wide latents, 128-wide values.
HEADS = 12
DEGREE = 8


def _records(tokens, *, seed):
    """Received BF16 records of every source with an empty source over NaN
    partials, an all-empty row, a +inf LSE and a NaN LSE."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    partials = torch.randn(
        (tokens, DEGREE * HEADS, 512), device="cuda", generator=generator
    ).to(torch.bfloat16)
    lse = torch.randn((tokens, DEGREE * HEADS), device="cuda", generator=generator)
    lse = lse * 3 + 4
    if tokens >= 4:
        lse[0, 3 * HEADS : 4 * HEADS] = float("-inf")
        partials[0, 3 * HEADS : 4 * HEADS] = float("nan")
        lse[1] = float("-inf")
        lse[2, 5 * HEADS + 1] = float("inf")
        lse[3, 7 * HEADS + 2] = float("nan")
    return dispatch_dcp_attention_partials(partials, lse, degree=DEGREE)


def _weight(seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    weight = torch.randn((HEADS, 128, 512), device="cuda", generator=generator)
    return (weight * 0.05).to(torch.bfloat16).transpose(1, 2)


# 1-17 rows: partial row tiles; 48-288: K3.1's KVP8 verify rounds (c16-c48).
@pytest.mark.parametrize("tokens", [1, 4, 16, 17, 48, 64, 72, 96, 288])
@pytest.mark.parametrize("gated", [False, True])
def test_combine_project_is_the_combine_then_the_projection_bit_for_bit(tokens, gated):
    records = _records(tokens, seed=tokens)
    weight = _weight(tokens + 1)
    gate = None
    if gated:
        gate = torch.randn((tokens, HEADS * 128), device="cuda").to(torch.bfloat16)
    expected = torch.empty((tokens, HEADS * 128), device="cuda", dtype=torch.bfloat16)
    latent = combine_dcp_attention_partials(
        records,
        head_dim=512,
        partial_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        sink=None,
    )
    mla_project_value(latent, weight, gate=gate, out=expected)
    out = torch.full_like(expected, 7.0)
    assert gluon_dcp_combine_project_supported(records, weight, gate, out)
    assert gluon_dcp_combine_project(records, weight, gate=gate, out=out) is out
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("gated", [False, True])
def test_combine_project_matches_the_projection_mla_project_value_selects(gated):
    # The one launch reproduces the grouped projection's K order and epilogue.
    signature = format_signature(
        attention=dense_tensor_format(torch.bfloat16),
        weight=dense_tensor_format(torch.bfloat16),
        out=dense_tensor_format(torch.bfloat16),
    )
    for tokens in (1, 48, 288):
        kernel = select_kernel(
            "attention",
            "mla_project_value",
            signature,
            traits={
                "batch_size": tokens,
                "num_q_heads": HEADS,
                "value_head_dim": 128,
                "kv_lora_rank": 512,
                "gate_kind": "sigmoid" if gated else "none",
                "inputs_contiguous": True,
                "weight_k_major": True,
            },
        )
        assert kernel.name == "gluon_grouped_mla_project_value_gfx1250"


def test_combine_project_refuses_what_it_does_not_take():
    records = _records(16, seed=3)
    weight = _weight(4)
    out = torch.empty((16, HEADS * 128), device="cuda", dtype=torch.bfloat16)
    assert not gluon_dcp_combine_project_supported(
        records, weight.contiguous(), None, out
    )
    assert not gluon_dcp_combine_project_supported(records, weight, None, out.float())
    assert not gluon_dcp_combine_project_supported(
        records.view(torch.float32), weight, None, out
    )
