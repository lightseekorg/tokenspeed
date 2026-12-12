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
#
"""Numerics and row-polymorphic launches for the gated residual prefill boundary."""

from contextlib import nullcontext

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from tokenspeed_kernel.ops.residual import (
    gated_residual_prefill_packed_rows,
    try_gated_residual_prefill,
)
from tokenspeed_kernel.selection import kernel_override
from utils import assert_no_cute_compile, assert_no_triton_compile

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in {(10, 0), (10, 3), (10, 7)},
    reason="requires SM100/SM103/SM107",
)


@pytest.mark.parametrize(
    ("h", "rank", "min_rows", "rows"),
    [
        (128, 320, 3072, 16385),
        (2624, 320, 3072, 16385),
        (2560, 320, 1536, 16385),
        (2048, 256, 1536, 16385),
        # The last sampled BF16 residual row starts past byte offset 2**31.
        pytest.param(
            2560, 320, 1536, 2**31 // (4 * 2560 * 2) + 2, id="large-byte-offset"
        ),
    ],
)
def test_gated_residual_prefill_entry_and_chained_tail(h, rank, min_rows, rows):
    from tokenspeed_kernel.thirdparty.cute_dsl.hyperconnection.first import (
        _combine_first_projection,
    )

    c = 4
    generator = torch.Generator(device="cuda").manual_seed(43)

    def bf16(*shape):
        return torch.randn(
            *shape, device="cuda", dtype=torch.bfloat16, generator=generator
        )

    block = bf16(rows, h)
    residual = bf16(rows, c * h)
    # Entry logits may be strided. The FP32 gate passed to CuTe is row-major.
    logits = bf16(c, rows).t()
    norm = bf16(c * h) * 0.1
    norm_w1 = norm.float() + 1
    up = bf16(c * h, rank) * (rank**-0.5)
    source = bf16(rank + c, c * h) * (h**-0.5)

    with kernel_override(
        "residual", "gated_residual_prefill", "cute_dsl_gated_residual_prefill"
    ):
        packed_rows = gated_residual_prefill_packed_rows(source, c, h, rank)
        assert packed_rows is not None
        projection = F.pad(source, (0, 0, 0, packed_rows - source.shape[0]))
        gate = None
        for size in (rows, min_rows + 1, min_rows, min_rows - 1):
            # Reuse both JITs across partial tiles and the dispatch threshold.
            warmed = gate is not None
            with (
                assert_no_cute_compile() if warmed else nullcontext(),
                (
                    assert_no_triton_compile(_combine_first_projection)
                    if warmed
                    else nullcontext()
                ),
            ):
                result = try_gated_residual_prefill(
                    block[:size],
                    residual[:size],
                    logits[:size],
                    gate[:size] if warmed else None,
                    projection,
                    norm,
                    norm_w1,
                    up,
                    1e-6,
                )
            if size < min_rows:
                assert result is None
                continue
            assert result is not None
            mixed, combined, next_gate, next_logits = result
            sample = [0, 127, 255, 256, size // 2, size - 257, size - 2, size - 1]
            entry_gate = (
                gate[sample] if warmed else 2 * logits[sample].float().sigmoid()
            )
            ref = residual[sample].float().unflatten(-1, (c, h))
            ref = (
                ref + block[sample].float()[:, None, :] * entry_gate[..., None]
            ).bfloat16()
            torch.testing.assert_close(
                combined[sample], ref.flatten(1), rtol=0.008, atol=0.004
            )
            normalized = (
                ref.float()
                * (ref.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()
            )
            normalized = normalized.flatten(1) * norm_w1
            down, inject = (F.linear(normalized, source.float()) / c).split(
                (rank, c), -1
            )
            mix_gate = F.linear(F.silu(down).bfloat16().float(), up.float()).sigmoid()
            ref_mixed = (normalized * mix_gate).unflatten(-1, (c, h)).mean(1)
            torch.testing.assert_close(
                mixed[sample].float(), ref_mixed, rtol=0.013, atol=0.005
            )
            torch.testing.assert_close(
                next_logits[sample].float(), inject, rtol=0.013, atol=0.008
            )
            torch.testing.assert_close(
                next_gate[sample], 2 * inject.sigmoid(), rtol=0.006, atol=0.003
            )
            residual, gate, logits = combined, next_gate, next_logits


@pytest.mark.parametrize(
    ("rank", "packed_rows", "message"),
    [
        (288, 320, "half-rank"),
        (256, 272, "packed projection"),
        (256, 256, "packed projection"),
    ],
)
def test_first_projection_rejects_invalid_tiles(rank, packed_rows, message):
    from tokenspeed_kernel.thirdparty.cute_dsl.hyperconnection.first import (
        HcFirstFusedKernel,
    )

    with pytest.raises(AssertionError, match=message):
        HcFirstFusedKernel(4, 2560, rank, packed_rows, use_pdl=False)


@pytest.mark.parametrize("hidden", [64, 160])
def test_prefill_weights_skip_unsupported_width(hidden):
    projection = torch.empty((324, 4 * hidden), device="cuda", dtype=torch.bfloat16)
    with kernel_override(
        "residual", "gated_residual_prefill", "cute_dsl_gated_residual_prefill"
    ):
        assert gated_residual_prefill_packed_rows(projection, 4, hidden, 320) is None
