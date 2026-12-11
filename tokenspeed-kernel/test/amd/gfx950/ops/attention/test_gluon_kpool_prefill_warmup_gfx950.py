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

"""GFX950 KPool prefill selection under startup warmup.

The startup's dummy extend has no prefix, so all its rows sort; serving
prefixes sort at other window widths or take the Gluon top-k, whose plan
follows the rows and the prefix length. The warmup extend must prepare every
one of those kernels, and warming must not change its own selection.
"""

from __future__ import annotations

import pytest
import torch
from utils import assert_warmup_covers, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD GFX950 is required for the Gluon KPool prefill selection",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.attention.kpool import (  # isort: skip
    kpool_prefill_select_pools,
)
from tokenspeed_kernel.ops.attention.kpool import gluon as kpool_gluon  # isort: skip
from tokenspeed_kernel.ops.tuning import kernel_warmup  # isort: skip
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import (  # isort: skip
    sparse_mla,
    standard_cache_logits,
)

_DEVICE = "cuda"
_POOL = 4
_PAGE = 16
_HEADS = 32
_DIM = 128
_PAGE_BYTES = _PAGE * (_DIM + 4)
# The GLM-5.3-Flash TP4 arena's index page stride: pages are padded.
_PAGE_STRIDE = 23296
_TOPK_POOLS = 512
_SCALE = _DIM**-0.5 * _HEADS**-0.5
# The runtime's default --deepseek-v4-indexer-prefill-max-logits-mb.
_MAX_LOGITS_BYTES = 512 << 20


def _batch(prefix: int, extend: int, seed: int) -> dict:
    """One request of ``extend`` new tokens after ``prefix`` cached ones, its
    pools on shuffled pages of a plane with the arena's page stride."""
    generator = torch.Generator(device=_DEVICE).manual_seed(seed)
    total = prefix + extend
    pools = total // _POOL
    num_pages = pools // _PAGE + 2
    backing = torch.zeros((num_pages, _PAGE_STRIDE), device=_DEVICE, dtype=torch.uint8)
    codes = torch.randn(
        (num_pages, _PAGE * _DIM), device=_DEVICE, generator=generator
    ).to(torch.float8_e4m3fn)
    backing[:, : _PAGE * _DIM] = codes.view(torch.uint8)
    backing[:, _PAGE * _DIM : _PAGE_BYTES] = (
        torch.full((num_pages, _PAGE), 1.0 / 64, device=_DEVICE)
        .contiguous()
        .view(torch.uint8)
    )
    pages = torch.randperm(num_pages, device=_DEVICE, generator=generator)
    pool_ids = torch.arange(pools, device=_DEVICE)
    slots = pages[pool_ids // _PAGE] * _PAGE + pool_ids % _PAGE
    causal = torch.arange(prefix + 1, total + 1, device=_DEVICE, dtype=torch.int32)
    weights = torch.empty((extend, _DIM + _HEADS), device=_DEVICE, dtype=torch.bfloat16)
    weights[:, _DIM:] = torch.randn(
        (extend, _HEADS), device=_DEVICE, generator=generator
    )
    return {
        "q": torch.randn(
            (extend, _HEADS, _DIM), device=_DEVICE, generator=generator
        ).to(torch.bfloat16),
        # A column slice, like the fused key and weights projection's.
        "weights": weights[:, _DIM:],
        "plane": backing[:, :_PAGE_BYTES],
        "req_ids": torch.zeros(extend, device=_DEVICE, dtype=torch.int32),
        "causal_lens": causal,
        "row_starts": torch.zeros(extend, device=_DEVICE, dtype=torch.int32),
        "row_ends": causal // _POOL,
        "pool_workspace_slots": slots.to(torch.int64).contiguous(),
        "max_num_pools": pools,
    }


def _select(batch: dict) -> torch.Tensor:
    return kpool_prefill_select_pools(
        batch["q"],
        batch["plane"],
        batch["weights"],
        torch.zeros((1, 1), device=_DEVICE, dtype=torch.int32),
        req_ids=batch["req_ids"],
        causal_lens=batch["causal_lens"],
        pool_workspace_slots=batch["pool_workspace_slots"],
        row_starts=batch["row_starts"],
        row_ends=batch["row_ends"],
        max_num_pools=batch["max_num_pools"],
        pool_size=_POOL,
        page_size=_PAGE,
        topk_pools=_TOPK_POOLS,
        softmax_scale=_SCALE,
        apply_relu=True,
        max_logits_bytes=_MAX_LOGITS_BYTES,
    )


def _selection_kernels() -> tuple:
    return (
        standard_cache_logits.gluon_kpool_prefill_topk_fp8_plan_gfx950,
        kpool_gluon._kpool_sort_topk_kernel,
        kpool_gluon._kpool_emit_selected_pools_kernel,
        sparse_mla._dsa_oneblock_manual_radix_topk_kernel,
        sparse_mla._dsa_sampled_topk_kernel,
        sparse_mla._dsa_persistent_radix_topk_kernel,
    )


def test_dummy_extend_warmup_prepares_every_prefill_selection() -> None:
    """A warmup extend like the startup's (8192 rows, no prefix) compiles the
    selections of the window widths that sort and of top-k plans that rows
    and prefixes pick in serving: the one-block radix and sampled kernels
    with more and fewer rows than CUs, and the persistent kernel."""
    cus = torch.cuda.get_device_properties(0).multi_processor_count

    def warm() -> None:
        with kernel_warmup(enabled=True):
            _select(_batch(0, 8192, seed=1))

    def run(shape: tuple[int, int]) -> None:
        prefix, extend = shape
        _select(_batch(prefix, extend, seed=prefix + extend))

    assert_warmup_covers(
        _selection_kernels(),
        warm,
        run,
        (
            (0, 3001),  # 750 pools sort in a 1024-wide window
            (5000, 1003),  # 1500 pools sort in the warmup's 2048-wide window
            (12001, 37),  # one-block radix, fewer rows than CUs
            (12001, cus + 45),  # one-block radix sharing CUs
            (270003, 37),  # sampled
            (270003, cus + 45),  # sampled sharing CUs
            (600001, 40),  # persistent
            (1000001, 300),  # 1M-token prefixes
        ),
    )


def test_warming_keeps_the_selection() -> None:
    batch = _batch(0, 8192, seed=3)
    plain = _select(batch)
    with kernel_warmup(enabled=True):
        warmed = _select(batch)
    assert torch.equal(plain, warmed)
