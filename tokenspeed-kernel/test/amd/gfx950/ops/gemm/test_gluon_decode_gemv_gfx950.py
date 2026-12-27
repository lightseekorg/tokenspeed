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

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, assert_warmup_covers, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.gemm import (  # noqa: E402
    _select_mv,
    _use_mv,
    mm,
    mv,
    mv_weightless_rmsnorm_gated_sigmoid,
    mv_weightless_rmsnorm_gated_sigmoid_supported,
)
from tokenspeed_kernel.ops.layernorm import (  # noqa: E402
    weightless_rmsnorm_gated_sigmoid,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.decode_gemv import (  # noqa: E402
    _PREFERRED_SHAPES,
    _ROWS_CONFIGS,
    _rowcta_bf16_gemv_kernel,
    gluon_rowcta_bf16_gemv_gfx950,
    gluon_rowcta_bf16_gemv_rows_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (  # noqa: E402
    gluon_mm_a16w16_medium_gfx950,
)


# (257, 1000) takes the one-wave short-row config and (1024, 8192) the K rule;
# (160, 4096), (512, 8192) and (7168, 1536) take their measured _CONFIGS entry.
@pytest.mark.parametrize(
    ("n", "k"),
    [(128, 128), (257, 1000), (160, 4096), (512, 8192), (1024, 8192), (7168, 1536)],
)
def test_gluon_rowcta_bf16_gemv_matches_reference(n: int, k: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(20260915 + n + k)
    x = torch.randn((1, k), dtype=torch.bfloat16, device="cuda", generator=generator)
    weight = torch.randn(
        (n, k),
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    actual = torch.empty((1, n), dtype=torch.bfloat16, device="cuda")
    gluon_rowcta_bf16_gemv_gfx950(x, weight, actual)
    expected = x.float() @ weight.float().T
    torch.testing.assert_close(actual.float(), expected, atol=0.5, rtol=8e-3)


@pytest.mark.parametrize(("n", "k"), sorted(_ROWS_CONFIGS))
def test_few_row_gemv_rows_match_the_single_row_gemv(n: int, k: int) -> None:
    """Every row of a measured few-row bucket is bitwise its single-row GEMV.

    ``gemm.mv`` selects the GEMV for those buckets, and a row count inside a
    bucket (3 in the 4-row bucket) masks the rows it does not fill.
    """
    generator = torch.Generator(device="cuda").manual_seed(20261022 + n + k)
    buckets = sorted(_ROWS_CONFIGS[(n, k)])
    total = buckets[-1]
    x = torch.randn(
        (total, k), dtype=torch.bfloat16, device="cuda", generator=generator
    )
    weight = (
        torch.randn((n, k), dtype=torch.bfloat16, device="cuda", generator=generator)
        / k**0.5
    )
    expected = torch.empty((total, n), dtype=torch.bfloat16, device="cuda")
    for row in range(total):
        gluon_rowcta_bf16_gemv_gfx950(x[row : row + 1], weight, expected[row : row + 1])
    for bucket in buckets:
        assert _select_mv(
            bucket, n, k, True, torch.bfloat16, torch.bfloat16, False, True, True
        ).__name__ == ("gluon_rowcta_bf16_gemv_gfx950")
        assert torch.equal(mv(x[:bucket], weight), expected[:bucket])
    # Rows past the largest bucket keep the decode GEMM.
    past = 2 * buckets[-1]
    assert _select_mv(
        past, n, k, True, torch.bfloat16, torch.bfloat16, False, True, True
    ).__name__ != ("gluon_rowcta_bf16_gemv_gfx950")
    rows = [m for m in range(2, total + 1) if 1 << (m - 1).bit_length() in buckets]
    for m in rows:
        out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
        assert torch.equal(mv(x[:m], weight, out=out), expected[:m])


# Qwen3.8-27B TP1 decode projections and its EAGLE-4 draft layer: gate-up,
# down, GDN in/out, attention QKV/o_proj, draft QKV, o_proj, gate-up and
# down. Each mixes the single-row GEMV, the few-row GEMV, the multi-row GEMV
# and hipBLASLt across these row counts. The draft fc (5120 x 15360) routes as
# the MLP down projection does.
@pytest.mark.parametrize(
    ("n", "k"),
    [
        (34816, 5120),
        (5120, 17408),
        (16480, 5120),
        (5120, 6144),
        (14336, 5120),
        (15360, 10240),
        (32768, 5120),
        (5120, 5120),
        (5120, 16384),
    ],
)
def test_qwen38_decode_projections_match_reference(n: int, k: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(20261106 + n + k)
    x = torch.randn((16, k), dtype=torch.bfloat16, device="cuda", generator=generator)
    weight = (
        torch.randn((n, k), dtype=torch.bfloat16, device="cuda", generator=generator)
        / k**0.5
    )
    expected = x.float() @ weight.float().T
    for m in (1, 2, 3, 4, 5, 8, 12, 16):
        torch.testing.assert_close(
            mm(x[:m], weight).float(), expected[:m], atol=2e-2, rtol=1e-2
        )


def test_gated_gemv_matches_the_gate_norm_then_the_gemv() -> None:
    """One launch reproduces the gated norm and the single-row GEMV bit for bit.

    This is Muse Spark's TP8 output projection; the gate is a strided view of
    a wider projection, as the attention split leaves it. The TP4 projection
    keeps the two launches.
    """
    n, heads = 8192, 16
    k = heads * 64
    generator = torch.Generator(device="cuda").manual_seed(20261022 + k)
    x = torch.randn((1, k), dtype=torch.bfloat16, device="cuda", generator=generator)
    projected = torch.randn(
        (1, 3 * k), dtype=torch.bfloat16, device="cuda", generator=generator
    )
    gate = projected[:, k : 2 * k]
    weight = (
        torch.randn((n, k), dtype=torch.bfloat16, device="cuda", generator=generator)
        / 32
    )
    assert mv_weightless_rmsnorm_gated_sigmoid_supported(x, gate, weight, heads, 64)
    gated = weightless_rmsnorm_gated_sigmoid(x, gate, heads, 64, 1e-6, False)
    expected = mv(gated, weight)
    actual = torch.empty_like(expected)
    mv_weightless_rmsnorm_gated_sigmoid(x, gate, weight, heads, 1e-6, actual)
    assert torch.equal(actual, expected)
    # A row narrower than the weight's K is not one the launch can serve.
    assert not mv_weightless_rmsnorm_gated_sigmoid_supported(
        x[:, : k // 2], gate[:, : k // 2], weight, heads, 64
    )
    wide = torch.empty((1, 2 * k), dtype=torch.bfloat16, device="cuda")
    assert not mv_weightless_rmsnorm_gated_sigmoid_supported(
        wide, wide, weight.new_empty((n, 2 * k)), 2 * heads, 64
    )


def test_decode_gemv_selects_gluon_on_gfx950() -> None:
    assert _select_mv(
        1, 1024, 8192, True, torch.bfloat16, torch.bfloat16, False, True, True
    ).__name__ == ("gluon_rowcta_bf16_gemv_gfx950")


def test_mm_takes_the_rowcta_gemv_on_every_listed_single_row_shape() -> None:
    for n, k in sorted(_PREFERRED_SHAPES):
        x = torch.empty((1, k), dtype=torch.bfloat16, device="cuda")
        weight = torch.empty((n, k), dtype=torch.bfloat16, device="cuda")
        assert _use_mv(x, weight, None), (n, k)
        assert _select_mv(
            1, n, k, True, torch.bfloat16, torch.bfloat16, False, True, True
        ).__name__ == ("gluon_rowcta_bf16_gemv_gfx950"), (n, k)


def test_mm_keeps_its_own_path_for_an_unlisted_single_row() -> None:
    x = torch.empty((1, 1536), dtype=torch.bfloat16, device="cuda")
    weight = torch.empty((1536, 1536), dtype=torch.bfloat16, device="cuda")
    assert not _use_mv(x, weight, None)


def test_mm_routes_a_listed_single_row_through_the_rowcta_gemv() -> None:
    torch.manual_seed(20261017)
    x = torch.randn((1, 3072), dtype=torch.bfloat16, device="cuda")
    weight = torch.randn((2560, 3072), dtype=torch.bfloat16, device="cuda") / 3072**0.5
    expected = torch.empty((1, 2560), dtype=torch.bfloat16, device="cuda")
    gluon_rowcta_bf16_gemv_gfx950(x, weight, expected)
    assert torch.equal(mm(x, weight), expected)


# Qwen4-35B-A3B TP1 single-row projections (draft steps of one request):
# GDN in_proj, attention QKV, GDN out_proj / o_proj (the K = 4096 rule),
# PLE key/value, MTP fc, QSA indexer, MoE router and the LM head.
@pytest.mark.parametrize(
    ("n", "k"),
    [
        (12352, 2048),
        (9216, 2048),
        (2048, 4096),
        (10240, 2048),
        (2048, 2048),
        (640, 2048),
        (256, 2048),
        (248320, 2048),
    ],
)
def test_mm_routes_qwen4_single_rows_through_the_rowcta_gemv(n: int, k: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(20261201 + n + k)
    x = torch.randn((1, k), dtype=torch.bfloat16, device="cuda", generator=generator)
    weight = (
        torch.randn((n, k), dtype=torch.bfloat16, device="cuda", generator=generator)
        / k**0.5
    )
    expected = torch.empty((1, n), dtype=torch.bfloat16, device="cuda")
    gluon_rowcta_bf16_gemv_gfx950(x, weight, expected)
    # One BF16 rounding of the FP32 sum.
    torch.testing.assert_close(
        expected.double(), x.double() @ weight.double().T, atol=1e-3, rtol=2**-8
    )
    assert torch.equal(mm(x, weight), expected)


def test_qkvg_single_row_dispatch_and_graph_replay() -> None:
    torch.manual_seed(20261007)
    x = torch.randn((1, 8192), dtype=torch.bfloat16, device="cuda")
    weight = torch.randn((4608, 8192), dtype=torch.bfloat16, device="cuda") / 8192**0.5
    assert _use_mv(x, weight, None)
    actual = mv(x, weight)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mv(x, weight, out=actual)
    for scale in (1.0, -0.75):
        x.mul_(scale)
        graph.replay()
        expected = x.float() @ weight.float().T
        torch.testing.assert_close(actual.float(), expected, atol=2e-5, rtol=2**-7)


@pytest.mark.parametrize("k", [2048, 4096])
def test_muse_decode_projection_replay_and_tail_cache(k: int) -> None:
    torch.manual_seed(20261007)
    x = torch.randn((32, k), dtype=torch.bfloat16, device="cuda")
    weight = torch.randn((8192, k), dtype=torch.bfloat16, device="cuda") / k**0.5
    out = torch.empty((32, 8192), dtype=torch.bfloat16, device="cuda")
    # The serving ladder warms both integer-alignment classes of this tile.
    for rows in (2, 16):
        mv(x[:rows], weight, out=out[:rows])
    with assert_no_triton_compile(gluon_mm_a16w16_medium_gfx950):
        for rows in (3, 17, 32):
            assert _use_mv(x[:rows], weight, None)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                mv(x[:rows], weight, out=out[:rows])
            x.mul_(-0.75)
            out.fill_(float("nan"))
            graph.replay()
            expected = x[:rows].float() @ weight.float().T
            torch.testing.assert_close(
                out[:rows].float(), expected, atol=2e-5, rtol=2**-7
            )


# GLM-5.3-Flash's MoE router gate at TP4, whose single rows (a one-request
# MTP draft step) take the row-CTA GEMV, and Muse Spark's pre-expert
# projection, which also takes its 2-4 row buckets. (The GEMV's warmup test
# covers GLM's 160x4096 indexer projection, whose GEMV warm is once a
# process.)
@pytest.mark.parametrize(("n", "k"), [(288, 4096), (512, 8192)])
def test_warmup_prepares_every_rowcta_gemv_binary_mm_routes_to(n: int, k: int) -> None:
    """A startup forward at another row count compiles every row-CTA GEMV
    binary ``mm`` can send this weight's rows to, so a row count startup
    never ran (an eager draft step that accepted nothing projects one row)
    compiles nothing while serving."""
    from tokenspeed_kernel.ops.tuning import kernel_warmup

    generator = torch.Generator(device="cuda").manual_seed(20261225 + n + k)
    x = torch.randn((16, k), dtype=torch.bfloat16, device="cuda", generator=generator)
    weight = (
        torch.randn((n, k), dtype=torch.bfloat16, device="cuda", generator=generator)
        / k**0.5
    )

    def warm() -> None:
        with kernel_warmup(enabled=True):
            mm(x, weight)

    def run(m: int) -> None:
        mm(x[:m], weight)

    assert_warmup_covers(
        (_rowcta_bf16_gemv_kernel, gluon_rowcta_bf16_gemv_rows_gfx950),
        warm,
        run,
        range(1, 17),
    )
