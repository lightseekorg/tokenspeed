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

"""GLM-5.3-Flash's decode top-k override takes every argument the shared
decode top-k passes it."""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

import pytest  # noqa: E402

from tokenspeed.runtime.models.glm53_flash import Glm53FlashAttention  # noqa: E402


@pytest.mark.parametrize(
    "rider",
    [
        dict(query_pitch=576),
        dict(query_rider=object()),
        dict(rider_ready=lambda: None),
    ],
)
def test_flash_decode_topk_refuses_a_query_rider(rider) -> None:
    layer = object.__new__(Glm53FlashAttention)
    with pytest.raises(ValueError, match="selects no owned decode top-k"):
        layer._compute_decode_topk_indices_portable(
            indexer_output=None,
            ctx=None,
            seq_lens=None,
            page_table=None,
            q_len_per_req=1,
            decode_start=0,
            num_tokens=1,
            num_decode_tokens=1,
            topk=1,
            **{"query_rider": None, "rider_ready": None, "query_pitch": None, **rider},
        )
