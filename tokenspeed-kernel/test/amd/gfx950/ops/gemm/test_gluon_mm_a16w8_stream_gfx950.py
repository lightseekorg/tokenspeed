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

"""gfx950 FP8-weight streaming GEMM: numerics, selection, compiles, and offsets."""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for the gfx950 FP8-weight streaming GEMM tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.gemm import mv_fp8_weight  # noqa: E402
from tokenspeed_kernel.ops.gemm.native import (  # noqa: E402
    mv_fp8_weight_signature,
)
from tokenspeed_kernel.selection import select_kernel  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16 import stream_a16w8  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (  # noqa: E402
    launch_gluon_gemv_a16w8_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.stream_a16w8 import (  # noqa: E402
    compile_gluon_mm_a16w8_stream_gfx950,
    gluon_mm_a16w8_stream_gfx950,
    launch_gluon_mm_a16w8_stream_gfx950,
    prefers_gluon_mm_a16w8_stream_gfx950,
)

# FP32 sums of exact products, one scale multiply and one rounding: within one
# output ULP of the FP64 reference; atol covers summation-order noise on
# near-zero outputs.
_RTOL = {torch.bfloat16: 2**-7, torch.float16: 2**-10}
_ATOL = 1e-3


def _quantize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = w.float().abs().amax(dim=1) / 448.0
    return (w.float() / scale[:, None]).to(torch.float8_e4m3fn), scale


def _reference(x, q, scale):
    exact = x.double() @ (q.double() * scale.double()[:, None]).T
    return exact.to(x.dtype)


# (N, K): several slabs a program (whole and ragged last slab, N % 16 == 8),
# fewer slabs than CUs (two, the last one half), one K iteration and four.
_SHAPES = [(65600, 2048), (8200, 1024), (1000, 512), (24, 2048)]


# Every row tile (16, 32, 64) and rows past the largest tile (further row
# tiles); FP16 changes only the MFMA operand type.
@pytest.mark.parametrize(
    "m,dtype",
    [
        *(
            pytest.param(m, torch.bfloat16, id=f"{m}-bf16")
            for m in (1, 17, 33, 64, 130)
        ),
        pytest.param(24, torch.float16, id="24-fp16"),
    ],
)
@pytest.mark.parametrize("n,k", _SHAPES)
def test_stream_matches_reference(m, n, k, dtype):
    torch.manual_seed(n + k + m)
    x = torch.randn(m, k, device="cuda", dtype=dtype)
    q, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)
    out = torch.full((m, n), float("nan"), device="cuda", dtype=dtype)
    launch_gluon_mm_a16w8_stream_gfx950(x, q, scale, out)
    torch.testing.assert_close(
        out, _reference(x, q, scale), rtol=_RTOL[dtype], atol=_ATOL
    )


def test_stream_matches_the_gemv_bitwise():
    # Both sum each output over 128-wide K slices of four waves, in order, and
    # add the waves' partials the same way. The GEMV takes that K step from 17
    # to 32 rows of a weight this wide (64-column programs).
    n, k, m = 65600, 2048, 24
    torch.manual_seed(m)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    q, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)
    gemv = x.new_empty(m, n)
    launch_gluon_gemv_a16w8_gfx950(x, q, scale, gemv)
    stream = x.new_empty(m, n)
    launch_gluon_mm_a16w8_stream_gfx950(x, q, scale, stream)
    assert torch.equal(stream, gemv)


@pytest.mark.parametrize(
    "m,row_loads", [(1, False), (16, False), (17, True), (64, True), (130, True)]
)
def test_stream_activation_load_order_follows_the_row_tile(m: int, row_loads: bool):
    # Row-contiguous activation loads from 32-row tiles.
    options = stream_a16w8._options(m, 65600, 2048, torch.cuda.current_device())
    assert options["A_ROW_LOADS"] is row_loads


@pytest.mark.parametrize("m", [9, 24, 64])
def test_stream_activation_load_orders_give_the_same_bits(m: int):
    """Both load orders put the same values in the same operand registers."""
    n, k = 8200, 2048
    torch.manual_seed(m)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    q, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)
    options = stream_a16w8._options(m, n, k, x.device.index)
    grid = (options["NUM_PROGRAMS"] * -(-m // options["BLOCK_M"]),)
    outs = []
    for row_loads in (False, True):
        out = torch.full((m, n), float("nan"), device="cuda", dtype=x.dtype)
        gluon_mm_a16w8_stream_gfx950[grid](
            x, q, scale, out, m, **{**options, "A_ROW_LOADS": row_loads}
        )
        outs.append(out.view(torch.int16))
    assert torch.equal(outs[0], outs[1])
    launched = x.new_empty(m, n)
    launch_gluon_mm_a16w8_stream_gfx950(x, q, scale, launched)
    assert torch.equal(outs[0], launched.view(torch.int16))


def test_stream_rows_do_not_depend_on_the_other_rows():
    n, k = 8200, 2048
    q, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)
    x = torch.randn(130, k, device="cuda", dtype=torch.bfloat16)
    full = x.new_empty(130, n)
    launch_gluon_mm_a16w8_stream_gfx950(x, q, scale, full)
    for m in (1, 16, 17, 40, 64, 65):
        part = x.new_empty(m, n)
        launch_gluon_mm_a16w8_stream_gfx950(x[:m].contiguous(), q, scale, part)
        assert torch.equal(part, full[:m]), m


def test_mv_fp8_weight_rows_do_not_depend_on_the_batch_on_the_draft_lm_head():
    # The Qwen4-35B-A3B draft LM head: the GEMV takes 1-16 rows, the
    # streaming GEMM 17-64, chunks of 64 beyond; a row's bits are the same in
    # every one of them.
    n, k = 248320, 2048
    q = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn)
    scale = torch.rand(n, device="cuda") / 64 + 1e-3
    x = torch.randn(130, k, device="cuda", dtype=torch.bfloat16)
    full = mv_fp8_weight(x, q, scale)
    for m in (1, 16, 17, 33, 64, 65):
        assert torch.equal(mv_fp8_weight(x[:m], q, scale), full[:m]), m


def test_selection_takes_the_stream_only_for_its_measured_rows():
    signature = mv_fp8_weight_signature(torch.bfloat16)
    for n, k in ((248320, 2048), (248320, 2560), (7168, 8192)):
        for m in (1, 16, 17, 32, 33, 64):
            traits = {
                "m": m,
                "n": n,
                "k": k,
                "operands_aligned_16": True,
                "out_aligned_16": True,
            }
            name = select_kernel("gemm", "mv_fp8_weight", signature, traits=traits).name
            expected = prefers_gluon_mm_a16w8_stream_gfx950(m, n, k)
            assert (name == "gluon_mm_a16w8_stream_gfx950") == expected, (n, k, m)
            assert expected == ((n, k) == (248320, 2048) and m >= 17)
        # An offset view that breaks the 16-byte alignment takes the GEMV.
        traits["operands_aligned_16"] = False
        name = select_kernel("gemm", "mv_fp8_weight", signature, traits=traits).name
        assert name == "gluon_gemv_a16w8_gfx950"


def test_stream_compiles_once_per_row_tile():
    n, k = 8200, 2048
    q, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)
    for m in (16, 32, 64):
        compile_gluon_mm_a16w8_stream_gfx950(q, m, torch.bfloat16)
    with assert_no_triton_compile(gluon_mm_a16w8_stream_gfx950):
        for m in range(1, 65):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            launch_gluon_mm_a16w8_stream_gfx950(x, q, scale, x.new_empty(m, n))


def test_stream_weight_past_2gb_reads_the_far_end():
    # 2.1 GB of weight: the last programs' slabs start past 2**31 bytes from
    # the weight's base (their descriptor bases advance in int64).
    n, k, m = (1 << 20) + 64, 2048, 3
    q = torch.zeros(n, k, device="cuda", dtype=torch.float8_e4m3fn)
    tail = 4096
    q_tail, scale_tail = _quantize(torch.randn(tail, k, device="cuda") / k**0.5)
    q[-tail:] = q_tail
    scale = torch.ones(n, device="cuda")
    scale[-tail:] = scale_tail
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    out = x.new_empty(m, n)
    launch_gluon_mm_a16w8_stream_gfx950(x, q, scale, out)
    torch.testing.assert_close(
        out[:, -tail:],
        _reference(x, q_tail, scale_tail),
        rtol=_RTOL[torch.bfloat16],
        atol=_ATOL,
    )
    assert torch.count_nonzero(out[:, :-tail]) == 0


def test_stream_output_offsets_stay_below_2gb():
    """A row tile's output offsets are int32 bytes: 2**22 BF16 columns make a
    256-row tile span 2**31 bytes, so the launch refuses them; eight fewer
    columns fit, and the far end of every row lands where it belongs."""
    k, m, n_max = 512, 256, 1 << 22
    q = torch.zeros(n_max, k, device="cuda", dtype=torch.float8_e4m3fn)
    scale = torch.ones(n_max, device="cuda")
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    flat = torch.empty(m * n_max, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="overflow int32"):
        launch_gluon_mm_a16w8_stream_gfx950(x, q, scale, flat.view(m, n_max))
    n = n_max - 8
    tail = 256
    q_tail, scale_tail = _quantize(torch.randn(tail, k, device="cuda") / k**0.5)
    q[n - tail : n] = q_tail
    scale[n - tail : n] = scale_tail
    out = flat[: m * n].view(m, n)
    launch_gluon_mm_a16w8_stream_gfx950(x, q[:n], scale[:n], out)
    torch.testing.assert_close(
        out[:, -tail:],
        _reference(x, q_tail, scale_tail),
        rtol=_RTOL[torch.bfloat16],
        atol=_ATOL,
    )
    assert torch.count_nonzero(out[:, :-tail]) == 0


def test_stream_rejects_unsupported_inputs():
    q = torch.zeros(64, 512, device="cuda", dtype=torch.float8_e4m3fn)
    scale = torch.ones(64, device="cuda")
    x = torch.zeros(4, 512, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="does not take"):
        launch_gluon_mm_a16w8_stream_gfx950(
            x[:, :384].contiguous(), q[:, :384].contiguous(), scale, x.new_empty(4, 64)
        )
    with pytest.raises(TypeError, match="E4M3"):
        launch_gluon_mm_a16w8_stream_gfx950(
            x, q.view(torch.uint8), scale, x.new_empty(4, 64)
        )
    with pytest.raises(ValueError, match="weight_scale"):
        launch_gluon_mm_a16w8_stream_gfx950(x, q, scale[:32], x.new_empty(4, 64))
    rows = torch.zeros(5 * 512 + 8, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="aligned"):
        launch_gluon_mm_a16w8_stream_gfx950(
            rows[1 : 1 + 4 * 512].view(4, 512), q, scale, x.new_empty(4, 64)
        )
