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

"""CPU checks of the gfx950 UE8M0 MXFP8 GEMM routing (the registry filters)."""

from __future__ import annotations

import pytest

mm = pytest.importorskip(
    "tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm",
    reason="tokenspeed-kernel-amd is required for the MXFP8 routing tests",
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode  # noqa: E402

_SHORT_K_PROJECTION = (6144, 256)


def _routed_kernel(m: int, n: int, k: int) -> str | None:
    decode_takes = mm.is_mxfp8_decode_problem(m, n, k)
    prefill_takes = mm.is_mxfp8_prefill_problem(m, n, k)
    assert not (decode_takes and prefill_takes)
    if decode_takes:
        return "decode"
    return "prefill" if prefill_takes else None


@pytest.mark.parametrize(
    "n,k",
    [
        (2624, 6144),
        (2048, 2048),
        (6144, 2048),
        (4096, 2048),
        (3072, 6144),
        (6144, 1536),
        (512, 6144),
        _SHORT_K_PROJECTION,
    ],
)
def test_projection_shapes_take_a_gluon_kernel_at_every_row_count(
    n: int, k: int
) -> None:
    # Decode, MTP verify and chunked prefill (2048 rows), plus longer chunks.
    for m in (*range(1, 2049), 4096, 8192, 16384):
        expected = "decode" if m <= 256 or k <= 256 else "prefill"
        assert _routed_kernel(m, n, k) == expected, (m, n, k)


@pytest.mark.parametrize(
    "m,n,k,expected",
    [
        # Tuned 512-row buckets extend decode for both projections.
        # Weights with at least 2**26 elements use prefill from 64 rows.
        (256, 5120, 2048, "decode"),
        (257, 5120, 2048, "decode"),
        (512, 5120, 2048, "decode"),
        (513, 5120, 2048, "prefill"),
        (384, 1152, 5120, "decode"),
        (513, 1152, 5120, "prefill"),
        (63, 25600, 6144, "decode"),
        (64, 25600, 6144, "prefill"),
        # K at the large-tile kernel's lower bound.
        (257, 1024, 288, "prefill"),
        (257, 1024, 256, "decode"),
        (100000, 1024, 128, "decode"),
        # Neither kernel takes K below 128 or outside whole scale groups.
        (2048, 1024, 96, None),
        (2048, 1024, 272, None),
    ],
)
def test_routing_boundaries(m: int, n: int, k: int, expected: str | None) -> None:
    assert _routed_kernel(m, n, k) == expected


def test_short_k_rows_share_one_untuned_config_without_split_k() -> None:
    n, k = _SHORT_K_PROJECTION
    # The tile configuration is the kernel's compile key, so every row count
    # past 256 runs one binary and needs no split-K counters.
    configs = {decode._choose_config(m, n, k, False) for m in range(257, 4097)}
    assert len(configs) == 1
    ((*_, split_k, _),) = configs
    assert split_k == 1
    assert (
        decode.gluon_mm_mxfp8_decode_num_counters_gfx950(
            2048, n, k, fp32_scales=False, preshuffled=False
        )
        == 0
    )


def test_short_k_rows_can_exceed_32_bit_output_offsets() -> None:
    assert _routed_kernel(174763, *_SHORT_K_PROJECTION) == "decode"
