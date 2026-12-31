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

"""The FP8 projection that shares its split-K sum with the GQA prologue."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.platform import current_platform

if not torch.cuda.is_available() or not current_platform().is_cdna4:
    pytest.skip("the merged FP8 prologue is gfx950-only", allow_module_level=True)

from tokenspeed_kernel.ops.attention.prologue import (
    fp8_projection_prologue,
    fp8_projection_prologue_folds,
    gqa_prologue,
)
from tokenspeed_kernel.ops.attention.prologue.gluon import fp8_parts_prologue
from tokenspeed_kernel.ops.attention.prologue.types import (
    HeadKVCache,
    HeadNorm,
    RopeStyle,
    Rotary,
)
from tokenspeed_kernel.ops.gemm import mm
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.selection import NoKernelFoundError, kernel_override
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp8 import skinny
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp8.skinny import (
    gluon_mm_fp8_skinny_gfx950,
)
from utils import assert_no_triton_compile

FP8 = torch.float8_e4m3fn
Q, KV, K = 2048, 256, 8192


def _rotary(rows: int, dtype: torch.dtype) -> Rotary:
    steps = torch.arange(0, 64, 2, device="cuda", dtype=torch.float32) / 64
    angles = torch.arange(9000, device="cuda", dtype=torch.float32)[:, None]
    angles = angles / 10000.0**steps
    table = torch.cat((angles.cos(), angles.sin()), 1).contiguous()
    positions = torch.randint(0, 9000, (rows,), device="cuda", dtype=dtype)
    return Rotary(table, positions, RopeStyle.GPTJ, None)


def _request(
    norm: HeadNorm,
    rotary: Rotary | None,
    cache: HeadKVCache,
    override: str | None = None,
) -> dict:
    return dict(
        norm=norm,
        rotary=rotary,
        cache=cache,
        query_dtype=FP8,
        solution=None,
        override=override,
    )


def _fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = (x.abs().amax(1) / 448.0).clamp_min(1e-12)
    return (x / scale[:, None]).to(FP8), scale


# A BF16 norm weight loads as BF16 and multiplies in FP32, as in the Triton
# prologue.
@pytest.mark.parametrize("norm_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("positions", [None, torch.int32, torch.int64])
@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize(
    "rows, live", [(17, 17), (56, 56), (64, 60), (71, 71), (128, 120)]
)
def test_matches_projection_then_prologue(
    rows: int,
    live: int,
    paged: bool,
    positions: torch.dtype | None,
    norm_dtype: torch.dtype,
) -> None:
    torch.manual_seed(rows)
    codes, scales = _fp8(torch.randn(rows, K, device="cuda"))
    spread = torch.exp(torch.randn(2 * Q + 2 * KV, 1, device="cuda") * 0.5)
    weight, weight_scales = _fp8(
        torch.randn(2 * Q + 2 * KV, K, device="cuda") * spread * 0.01
    )
    norm = HeadNorm(
        torch.full((64,), 1.3174, device="cuda", dtype=norm_dtype),
        torch.linspace(0.5, 1.5, 64, device="cuda", dtype=norm_dtype),
        weight_offset=0.0,
        eps=1e-5,
        round_before_rope=False,
        batch_invariant=False,
    )
    rotary = None if positions is None else _rotary(rows, positions)
    slots = torch.randperm(50 * 64, device="cuda")[:live].to(torch.int32)

    def cache() -> HeadKVCache:
        shape = (50, 64, 4, 64) if paged else (3200, 4, 64)
        k, v = (torch.zeros(shape, dtype=FP8, device="cuda") for _ in range(2))
        return HeadKVCache(k, v, None, slots)

    want_cache, got_cache = cache(), cache()
    projected = mm(
        codes,
        weight.t(),
        A_scales=scales,
        B_scales=weight_scales,
        out=None,
        out_dtype=torch.bfloat16,
        quant="fp8",
    )
    q, k, v, want_gate = projected.split((Q, KV, KV, Q), -1)
    want = gqa_prologue(
        q,
        k,
        v,
        norm=norm,
        rotary=rotary,
        cache=want_cache,
        query_dtype=FP8,
        return_kv=False,
        solution=None,
        override=None,
    )
    request = _request(norm, rotary, got_cache)
    assert fp8_projection_prologue_folds(rows, weight, **request)
    query, gate = fp8_projection_prologue(
        codes, scales, weight, weight_scales, **request, compile_only=False
    )
    assert bool((query.view(torch.uint8) != 0).any(1).all())
    for got, expected in (
        (query, want.q),
        (got_cache.k_cache, want_cache.k_cache),
        (got_cache.v_cache, want_cache.v_cache),
    ):
        assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(gate, want_gate)
    # The gate outlives the call: it must not keep Q, K and V storage alive.
    assert gate.untyped_storage().nbytes() == gate.numel() * gate.element_size()
    written = (got_cache.v_cache.view(torch.uint8) != 0).view(3200, -1).any(-1).sum()
    assert int(written) == live


@pytest.mark.parametrize("startup_compile_only", [True, False])
def test_every_row_count_takes_the_warmed_binaries_and_dense_rows_only(
    startup_compile_only: bool,
) -> None:
    # No other case uses this eps: the prologue's binaries are this case's own.
    eps = 1e-6 if startup_compile_only else 2e-6

    def run(
        rows: int,
        positions: torch.Tensor | None,
        slots: torch.Tensor,
        compile_only: bool = False,
    ) -> HeadKVCache:
        codes, scales = _fp8(torch.ones(rows, K, device="cuda"))
        norm = HeadNorm(
            torch.ones(64, device="cuda"),
            torch.ones(64, device="cuda"),
            weight_offset=0.0,
            eps=eps,
            round_before_rope=False,
            batch_invariant=False,
        )
        planes = torch.zeros(2, 3200, 4, 64, dtype=FP8, device="cuda")
        cache = HeadKVCache(planes[0], planes[1], None, slots)
        rotary = positions
        if positions is not None:
            table = _rotary(1, torch.int64).cos_sin_cache
            rotary = Rotary(table, positions, RopeStyle.GPTJ, None)
        request = _request(norm, rotary, cache)
        assert fp8_projection_prologue_folds(rows, weight, **request)
        fp8_projection_prologue(
            codes, scales, weight, weight_scales, **request, compile_only=compile_only
        )
        return cache

    weight, weight_scales = _fp8(torch.ones(2 * Q + 2 * KV, K, device="cuda"))
    # Slices that start at odd elements: the rows of one long vector.
    positions = torch.arange(300, device="cuda")
    slots = torch.arange(300, device="cuda", dtype=torch.int32)
    # Other tests run the same GEMM, so its binaries start over too.
    gluon_mm_fp8_skinny_gfx950.device_caches.clear()
    skinny._warmed.clear()
    # As startup does: one call for the RoPE and the NoPE layers compiles the
    # GEMM's binaries too. A compile-only call writes nothing.
    with kernel_warmup(enabled=True):
        for rotary in (positions[:128], None):
            cache = run(128, rotary, slots[:128], compile_only=startup_compile_only)
            wrote = bool(cache.k_cache.view(torch.uint8).any())
            assert wrote is not startup_compile_only
    with assert_no_triton_compile(fp8_parts_prologue, gluon_mm_fp8_skinny_gfx950):
        for rows in range(33, 129):
            run(rows, positions[rows % 5 :][:rows], slots[rows % 3 :][: rows - 1])
            run(rows, None, slots[rows % 3 :][: rows - 1])
    for bad in (
        (40, positions[:39], slots[:40]),
        (40, positions[:80:2], slots[:40]),
        (40, positions[:40].float(), slots[:40]),
        (40, positions[:40], slots[:80:2]),
        (40, positions[:40], slots[:41]),
    ):
        with pytest.raises(ValueError):
            run(*bad)


def test_refuses_other_problems() -> None:
    packed = torch.empty(2 * Q + 2 * KV, K, dtype=FP8, device="meta")
    ones = torch.ones(64, device="cuda")
    slots = torch.zeros(56, dtype=torch.int32, device="cuda")
    forced = "gluon_fp8_projection_prologue_gfx950"

    def request(offset, dtype, heads, override) -> dict:
        norm = HeadNorm(ones, ones, offset, 1e-5, False, False)
        planes = torch.empty(64, 64, heads, 64, dtype=dtype, device="cuda")
        return _request(norm, None, HeadKVCache(planes, planes, None, slots), override)

    def folds(
        rows=56,
        offset=0.0,
        dtype=FP8,
        query=FP8,
        heads=4,
        weight=packed,
        override=None,
    ) -> bool:
        return fp8_projection_prologue_folds(
            rows,
            weight,
            **{**request(offset, dtype, heads, override), "query_dtype": query},
        )

    assert folds()
    assert folds(override=forced)
    # A scoped override counts for a request that was selected before it.
    with kernel_override("attention", "fp8_projection_prologue", "triton_gqa_prologue"):
        assert not folds()
    assert folds()
    assert not folds(rows=16)
    assert not folds(rows=129)
    assert not folds(offset=1.0)
    assert not folds(dtype=torch.bfloat16)
    assert not folds(query=torch.bfloat16)
    # More K/V rows than the weight has: no whole query heads.
    assert not folds(heads=40)
    # Whole query heads, but fewer than K/V heads.
    assert not folds(heads=30)
    assert not folds(weight=torch.empty(K, 2 * Q + 2 * KV, dtype=FP8).t())
    # A forced kernel still serves only its traits: it ignores a norm offset.
    assert not folds(offset=1.0, override=forced)
    codes = torch.empty(56, K, dtype=FP8, device="meta")
    scales = torch.empty(56, device="meta")
    with pytest.raises(NoKernelFoundError):
        fp8_projection_prologue(
            codes,
            scales,
            packed,
            scales,
            **request(1.0, FP8, 4, forced),
            compile_only=False,
        )
    # BF16 rows are not FP8 codes.
    with pytest.raises(NoKernelFoundError):
        fp8_projection_prologue(
            codes.to(torch.bfloat16),
            scales,
            packed,
            scales,
            **request(0.0, FP8, 4, None),
            compile_only=False,
        )


def test_writes_cache_rows_past_2_gib() -> None:
    """Slots whose byte offset in each K/V plane is past 2 GiB get the rows the
    FP8 projection followed by gqa_prologue gives."""
    rows, heads = 40, 4
    page = 64 * heads * 64
    pages = 2**31 // page + 2
    torch.manual_seed(7)
    codes, scales = _fp8(torch.randn(rows, K, device="cuda"))
    weight, weight_scales = _fp8(torch.randn(2 * Q + 2 * KV, K, device="cuda") * 0.01)
    norm = HeadNorm(
        torch.full((64,), 1.3174, device="cuda"),
        torch.ones(64, device="cuda"),
        weight_offset=0.0,
        eps=1e-5,
        round_before_rope=False,
        batch_invariant=False,
    )
    # The last pages only, three slots apart.
    slots = (pages * 64 - 1 - 3 * torch.arange(rows, device="cuda")).to(torch.int32)
    big = HeadKVCache(
        *(torch.zeros(pages, 64, heads, 64, dtype=FP8, device="cuda") for _ in "kv"),
        None,
        slots,
    )
    assert int(slots.min()) * heads * 64 > 2**31
    small = HeadKVCache(
        *(torch.zeros(rows, heads, 64, dtype=FP8, device="cuda") for _ in "kv"),
        None,
        torch.arange(rows, device="cuda", dtype=torch.int32),
    )
    projected = mm(
        codes,
        weight.t(),
        A_scales=scales,
        B_scales=weight_scales,
        out=None,
        out_dtype=torch.bfloat16,
        quant="fp8",
    )
    q, k, v, _ = projected.split((Q, KV, KV, Q), -1)
    want = gqa_prologue(
        q,
        k,
        v,
        norm=norm,
        rotary=None,
        cache=small,
        query_dtype=FP8,
        return_kv=False,
        solution=None,
        override=None,
    )
    query, _ = fp8_projection_prologue(
        codes,
        scales,
        weight,
        weight_scales,
        **_request(norm, None, big),
        compile_only=False,
    )
    assert torch.equal(query.view(torch.uint8), want.q.view(torch.uint8))
    for got, expected in ((big.k_cache, small.k_cache), (big.v_cache, small.v_cache)):
        rows_written = got.view(-1, heads, 64)[slots.long()]
        assert torch.equal(rows_written.view(torch.uint8), expected.view(torch.uint8))
