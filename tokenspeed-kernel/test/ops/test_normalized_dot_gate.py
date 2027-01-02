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

"""Correctness, warmup, and large-offset tests for normalized_dot_gate."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.residual import normalized_dot_gate
from tokenspeed_kernel.ops.residual.triton import _normalized_dot_gate_kernel
from tokenspeed_kernel.ops.tuning import kernel_warmup
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _ref_normalized_dot_gate(
    residual: torch.Tensor,
    key_value: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    mask: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Compute the FP32 reference Engram normalized dot gate."""
    hc, dim = residual.shape[-2:]
    key, value = key_value.float().split([hc * dim, dim], dim=-1)
    key = key.unflatten(-1, (hc, dim))
    h = residual.float()
    weight = query_weight.float() * key_weight.float()
    rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(
        key.square().mean(-1) + eps
    )
    dot = (h * weight * key).sum(-1) * rstd * (dim**-0.5)
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    gate = gate.masked_fill(~mask.unsqueeze(-1), 0.0)
    return (h + gate.unsqueeze(-1) * value.unsqueeze(-2)).to(residual.dtype)


@pytest.mark.parametrize(
    "hc, dim",
    [(4, 32), (4, 96), (4, 1024), (4, 5120), (1, 96), (2, 1280), (6, 300)],
)
@pytest.mark.parametrize("eps", [1e-20, 1e-6])
def test_normalized_dot_gate_matches_reference_out_of_place_and_in_place(
    hc: int, dim: int, eps: float
):
    """Verify 2-pass tiled kernel matches FP32 reference across shapes.

    Covers fused hc=4 and general hc, power-of-two and non-power-of-two hidden
    widths, masked rows, signed-zero dot products, out-of-place, explicit
    disjoint out, and in-place out=residual updates.
    """
    torch.manual_seed(17 + hc * 31 + dim)
    tokens = 9
    residual = torch.randn((tokens, hc, dim), dtype=torch.bfloat16, device="cuda")
    kv = torch.randn((tokens, (hc + 1) * dim), dtype=torch.bfloat16, device="cuda")
    qw = torch.randn((hc, dim), dtype=torch.bfloat16, device="cuda")
    kw = torch.randn((hc, dim), dtype=torch.bfloat16, device="cuda")
    # Force an exact -0.0 dot product on row 1 to verify sign-bit handling.
    residual[1].fill_(-0.0)
    kv[1, : hc * dim].fill_(1.0)
    mask = torch.tensor(
        [True, True, False, True, False, True, True, False, True],
        dtype=torch.bool,
        device="cuda",
    )

    expected = _ref_normalized_dot_gate(residual, kv, qw, kw, mask, eps)
    orig = residual.clone()

    out_default = normalized_dot_gate(residual, kv, qw, kw, mask, eps)
    assert out_default.data_ptr() != residual.data_ptr()
    assert torch.equal(residual, orig)
    torch.testing.assert_close(out_default, expected, rtol=2**-7, atol=2**-7)
    assert torch.equal(
        out_default[~mask].view(torch.uint16), orig[~mask].view(torch.uint16)
    )

    out_buf = torch.empty_like(residual)
    out_explicit = normalized_dot_gate(residual, kv, qw, kw, mask, eps, out=out_buf)
    assert out_explicit is out_buf
    assert torch.equal(out_explicit.view(torch.uint16), out_default.view(torch.uint16))

    in_place_buf = orig.clone()
    out_inplace = normalized_dot_gate(
        in_place_buf, kv, qw, kw, mask, eps, out=in_place_buf
    )
    assert out_inplace is in_place_buf
    assert torch.equal(in_place_buf.view(torch.uint16), out_default.view(torch.uint16))


def test_normalized_dot_gate_no_recompile_and_graph_replay():
    """Verify warmup covers in-place/out-of-place and never recompiles.

    Sweeps varying batch sizes, eps values, sliced unaligned boolean masks,
    and CUDA graph replay toggling masked rows under assert_no_triton_compile.
    """
    torch.manual_seed(99)
    hc, dim = 4, 5120
    qw = torch.randn((hc, dim), dtype=torch.bfloat16, device="cuda")
    kw = torch.randn((hc, dim), dtype=torch.bfloat16, device="cuda")

    warm_h = torch.randn((8, hc, dim), dtype=torch.bfloat16, device="cuda")
    warm_kv = torch.randn((8, (hc + 1) * dim), dtype=torch.bfloat16, device="cuda")
    warm_mask = torch.ones((8,), dtype=torch.bool, device="cuda")
    with kernel_warmup(enabled=True):
        normalized_dot_gate(warm_h, warm_kv, qw, kw, warm_mask, 1e-20)

    with assert_no_triton_compile(_normalized_dot_gate_kernel):
        mask_backing = torch.tensor(
            [False, True] * 600, dtype=torch.bool, device="cuda"
        )
        for tokens, eps, offset in (
            (1, 1e-20, 1),
            (7, 1e-6, 3),
            (16, 1e-20, 0),
            (17, 1e-5, 2),
            (32, 1e-20, 4),
            (64, 1e-6, 1),
            (288, 1e-20, 5),
        ):
            h = torch.randn((tokens, hc, dim), dtype=torch.bfloat16, device="cuda")
            kv = torch.randn(
                (tokens, (hc + 1) * dim), dtype=torch.bfloat16, device="cuda"
            )
            m = mask_backing[offset : offset + tokens]
            ref = _ref_normalized_dot_gate(h, kv, qw, kw, m, eps)
            got = normalized_dot_gate(h, kv, qw, kw, m, eps)
            torch.testing.assert_close(got, ref, rtol=2**-7, atol=2**-7)
            h_ip = h.clone()
            normalized_dot_gate(h_ip, kv, qw, kw, m, eps, out=h_ip)
            assert torch.equal(h_ip.view(torch.uint16), got.view(torch.uint16))

        # CUDA graph replay toggling all-False, mixed, and all-True masks.
        g_h = torch.randn((16, hc, dim), dtype=torch.bfloat16, device="cuda")
        g_kv = torch.randn((16, (hc + 1) * dim), dtype=torch.bfloat16, device="cuda")
        g_mask = torch.ones((16,), dtype=torch.bool, device="cuda")
        g_in = g_h.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out = normalized_dot_gate(g_h, g_kv, qw, kw, g_mask, 1e-20)
            normalized_dot_gate(g_in, g_kv, qw, kw, g_mask, 1e-20, out=g_in)
        for pattern in (
            torch.zeros((16,), dtype=torch.bool, device="cuda"),
            torch.arange(16, device="cuda") % 3 != 0,
            torch.ones((16,), dtype=torch.bool, device="cuda"),
        ):
            g_h.normal_()
            g_in.copy_(g_h)
            g_kv.normal_()
            g_mask.copy_(pattern)
            expected = _ref_normalized_dot_gate(g_h, g_kv, qw, kw, g_mask, 1e-20)
            graph.replay()
            torch.testing.assert_close(g_out, expected, rtol=2**-7, atol=2**-7)
            assert torch.equal(g_in.view(torch.uint16), g_out.view(torch.uint16))


def test_normalized_dot_gate_int64_offsets_past_2gb():
    """Verify normalized_dot_gate addresses token rows past 2**31 elements."""
    hc, dim = 4, 5120
    tokens = (1 << 31) // (hc * dim) + 2
    assert (tokens - 1) * hc * dim >= (1 << 31)
    # In-place update avoids a second [tokens, 4, 5120] residual allocation:
    # residual (~4 GiB) + kv (~5 GiB) fits comfortably under 12 GiB free HBM.
    required_bytes = tokens * (hc + (hc + 1)) * dim * 2
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < required_bytes + (1 << 30):
        pytest.skip("requires at least 11 GiB free GPU memory for >2**31 offset test")

    residual = torch.zeros((tokens, hc, dim), dtype=torch.bfloat16, device="cuda")
    kv = torch.zeros((tokens, (hc + 1) * dim), dtype=torch.bfloat16, device="cuda")
    qw = torch.ones((hc, dim), dtype=torch.bfloat16, device="cuda")
    kw = torch.ones((hc, dim), dtype=torch.bfloat16, device="cuda")
    mask = torch.zeros((tokens,), dtype=torch.bool, device="cuda")

    last = tokens - 1
    torch.manual_seed(123)
    h_last = torch.randn((1, hc, dim), dtype=torch.bfloat16, device="cuda")
    kv_last = torch.randn((1, (hc + 1) * dim), dtype=torch.bfloat16, device="cuda")
    residual[last].copy_(h_last[0])
    kv[last].copy_(kv_last[0])
    mask[last] = True
    # Sentinel on row 0 detects a 32-bit wrapped write from row ``last``.
    residual[0].fill_(3.25)

    expected_last = _ref_normalized_dot_gate(
        h_last, kv_last, qw, kw, mask[last : last + 1], 1e-20
    )[0]
    normalized_dot_gate(residual, kv, qw, kw, mask, 1e-20, out=residual)
    torch.testing.assert_close(residual[last], expected_last, rtol=2**-7, atol=2**-7)
    assert torch.equal(
        residual[0], torch.full((hc, dim), 3.25, dtype=torch.bfloat16, device="cuda")
    )


def test_normalized_dot_gate_rejects_partial_and_input_overlap():
    """Verify out rejects partial residual overlap and input aliasing."""
    tokens, hc, dim = 4, 4, 32
    buf = torch.randn((tokens + 1, hc, dim), dtype=torch.bfloat16, device="cuda")
    kv = torch.randn((tokens, (hc + 1) * dim), dtype=torch.bfloat16, device="cuda")
    qw = torch.randn((hc, dim), dtype=torch.bfloat16, device="cuda")
    kw = torch.randn((hc, dim), dtype=torch.bfloat16, device="cuda")
    mask = torch.ones((tokens,), dtype=torch.bool, device="cuda")

    # Shifted contiguous views partially overlap residual in byte range.
    with pytest.raises(ValueError, match="alias residual exactly or be disjoint"):
        normalized_dot_gate(buf[:-1], kv, qw, kw, mask, 1e-20, out=buf[1:])

    # Overlapping key_value, weights, or mask is also rejected.
    kv_alias = kv.view(-1)[: tokens * hc * dim].view(tokens, hc, dim)
    with pytest.raises(ValueError, match="alias residual exactly or be disjoint"):
        normalized_dot_gate(buf[:-1], kv, qw, kw, mask, 1e-20, out=kv_alias)

    shared = torch.zeros(tokens * hc * dim * 2, dtype=torch.uint8, device="cuda")
    out_from_shared = shared.view(torch.bfloat16).view(tokens, hc, dim)
    qw_alias = shared[: hc * dim * 2].view(torch.bfloat16).view(hc, dim)
    kw_alias = shared[: hc * dim * 2].view(torch.bfloat16).view(hc, dim)
    mask_alias = shared[:tokens].view(torch.bool)
    for bad_qw, bad_kw, bad_mask in (
        (qw_alias, kw, mask),
        (qw, kw_alias, mask),
        (qw, kw, mask_alias),
    ):
        with pytest.raises(ValueError, match="alias residual exactly or be disjoint"):
            normalized_dot_gate(
                buf[:-1], kv, bad_qw, bad_kw, bad_mask, 1e-20, out=out_from_shared
            )
