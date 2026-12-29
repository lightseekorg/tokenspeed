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

"""Contracts for the retained vendored CuTe router GEMM."""

import pytest
import torch
from tokenspeed_kernel import compile_monitor
from tokenspeed_kernel.ops.gemm import (
    KIMI3_HIDDEN_SIZE,
    KIMI3_ROUTER_SIZE,
    kimi3_router_logit_partials,
    kimi3_router_projection,
)
from tokenspeed_kernel.ops.gemm.cute_dsl import (
    MAX_M,
    ll_bf16_router_supported,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from tokenspeed_kernel.thirdparty.cute_dsl.ll_bf16 import ll_bf16_router
from utils import assert_no_cute_compile

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)
# Split-K needs SM90 clusters; the "cuda" reference solution is Hopper-plus too.
if not (current_platform().is_nvidia and current_platform().is_hopper_plus):
    pytest.skip(
        "ll_bf16 router GEMM needs an NVIDIA Hopper-plus GPU", allow_module_level=True
    )
if not ll_bf16_router.is_available():
    pytest.skip("CuTe DSL not installed", allow_module_level=True)


def _inputs(m: int, seed: int = 0):
    torch.manual_seed(seed)
    a = torch.randn(m, KIMI3_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(
        KIMI3_ROUTER_SIZE, KIMI3_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16
    )
    return a, b


@pytest.mark.parametrize("m", [1, 2, 4, 8, 16, 32])
def test_matches_the_cuda_router_kernel(m: int) -> None:
    """FP32 accumulation, so it must agree with the kernel it replaces."""
    a, b = _inputs(m)
    got = kimi3_router_projection(a, b, solution="ll_bf16")
    expected = kimi3_router_projection(a, b, solution="cuda")
    # rtol stays far below bf16's 2^-8 so any bf16 rounding inside the
    # reduction fails; atol covers fp32 reordering noise near zero.
    torch.testing.assert_close(got, expected, atol=2e-3, rtol=1e-4)
    reference = torch.nn.functional.linear(a.float(), b.float())
    torch.testing.assert_close(got, reference, atol=2e-3, rtol=1e-4)


@pytest.mark.parametrize("m", [1, 8, 32])
def test_auto_selects_it_and_honours_out(m: int) -> None:
    a, b = _inputs(m, seed=3)
    out = torch.empty(m, KIMI3_ROUTER_SIZE, device="cuda", dtype=torch.float32)
    returned = kimi3_router_projection(a, b, out=out, solution="auto")
    assert returned.data_ptr() == out.data_ptr()
    assert torch.equal(out, kimi3_router_projection(a, b, solution="ll_bf16"))


def test_declines_above_its_measured_range() -> None:
    """Past MAX_M the driver must refuse rather than serve a slower path."""
    a, b = _inputs(MAX_M + 8)
    assert not ll_bf16_router_supported(a, b, a.shape[0])
    with pytest.raises(ValueError):
        kimi3_router_projection(a, b, solution="ll_bf16")
    # ``auto`` still answers, through cublas.
    kimi3_router_projection(a, b, solution="auto")


def test_declines_non_contiguous_and_odd_k() -> None:
    a, b = _inputs(1)
    assert not ll_bf16_router_supported(a.expand(2, -1), b, 2)
    odd = torch.randn(1, KIMI3_HIDDEN_SIZE + 1, device="cuda", dtype=torch.bfloat16)
    odd_w = torch.randn(
        KIMI3_ROUTER_SIZE, KIMI3_HIDDEN_SIZE + 1, device="cuda", dtype=torch.bfloat16
    )
    assert not ll_bf16_router_supported(odd, odd_w, 1)


@pytest.mark.parametrize("operand", ["activation", "weight"])
def test_router_guard_declines_misaligned_storage(operand: str) -> None:
    a, b = _inputs(1, seed=13)
    original = a if operand == "activation" else b
    storage = torch.empty(original.numel() + 1, device="cuda", dtype=torch.bfloat16)
    misaligned = storage[1:].view_as(original)
    misaligned.copy_(original)
    if operand == "activation":
        a = misaligned
    else:
        b = misaligned
    assert not ll_bf16_router_supported(a, b, 1)
    with pytest.raises(ValueError, match="ll_bf16 cannot serve"):
        ll_bf16_router(a, b, None, enable_pdl=pdl_enabled())


def test_router_guard_declines_empty_or_invalid_shapes() -> None:
    a, b = _inputs(1, seed=13)
    assert not ll_bf16_router_supported(a[:0], b, 0)
    assert not ll_bf16_router_supported(a, b[:0], 1)
    assert not ll_bf16_router_supported(a[:, :0], b[:, :0], 1)
    assert not ll_bf16_router_supported(a[0], b, 1)
    assert not ll_bf16_router_supported(a, b.unsqueeze(0), 1)
    assert not ll_bf16_router_supported(a, b, 2)


def test_compiled_cache_separates_pdl_policy() -> None:
    a, b = _inputs(1, seed=23)
    previous = pdl_enabled()
    try:
        pdl_enabled(False)
        without_pdl = ll_bf16_router(
            a, b, enable_pdl=pdl_enabled(), out_dtype=torch.bfloat16
        )
        assert any(key[-1] is False for key in ll_bf16_router._dotprod)

        assert pdl_enabled(True)
        with_pdl = ll_bf16_router(
            a, b, enable_pdl=pdl_enabled(), out_dtype=torch.bfloat16
        )
        assert any(key[-1] is True for key in ll_bf16_router._dotprod)
        torch.testing.assert_close(with_pdl, without_pdl)
    finally:
        pdl_enabled(previous)


# Covers both backends: the dot product at M <= 4, split-K above it.
_MM_MS = [1, 4, 8, 32]


@pytest.mark.parametrize("m", _MM_MS)
def test_bf16_epilogue_rounds_once(m: int) -> None:
    """The epilogue converts from its FP32 accumulator, so no double rounding."""
    a, b = _inputs(m, seed=5)
    fp32 = ll_bf16_router(a, b, enable_pdl=pdl_enabled())
    assert torch.equal(
        ll_bf16_router(a, b, enable_pdl=pdl_enabled(), out_dtype=torch.bfloat16),
        fp32.to(torch.bfloat16),
    )
    bias = torch.randn(KIMI3_ROUTER_SIZE, device="cuda", dtype=torch.bfloat16)
    assert torch.equal(
        ll_bf16_router(
            a, b, enable_pdl=pdl_enabled(), bias=bias, out_dtype=torch.bfloat16
        ),
        (fp32 + bias.float()).to(torch.bfloat16),
    )


def test_serving_declines_only_the_per_row_count_dot_product(monkeypatch) -> None:
    """The dot-product kernel compiles once per exact M; serving hands those rows on."""
    monkeypatch.setattr(compile_monitor, "_hooks", None)
    monkeypatch.setattr(compile_monitor, "_serving", False)
    a, b = _inputs(32)
    # Too narrow for every split-K rank to own a K tile, so the dot product at any M.
    narrow_a, narrow_b = a[:, :320].contiguous(), b[:, :320].contiguous()
    cases = {"dot product": (a[:3], b), "narrow": (narrow_a[:24], narrow_b)}
    split_k = {m: (a[:m], b) for m in (8, 24)}
    for x, w in [*cases.values(), *split_k.values()]:
        assert ll_bf16_router_supported(x, w, x.shape[0])
    compile_monitor.mark_serving()
    for x, w in cases.values():
        assert not ll_bf16_router_supported(x, w, x.shape[0])
    for x, w in split_k.values():
        assert ll_bf16_router_supported(x, w, x.shape[0])


def test_splitk_first_compile_warms_every_m_threshold() -> None:
    """Warming one split-K M range compiles all stage variants."""
    from tokenspeed_kernel.ops.gemm import warm_ll_bf16_splitk

    a, b = _inputs(MAX_M, seed=31)
    enable_pdl = pdl_enabled()
    ll_bf16_router.clear_splitk_cache()
    # First call hits the M <= 16 branch (num_stages=4); it must also compile
    # the 17 <= M <= 32 branch (num_stages=2) so serving never compiles later.
    kimi3_router_projection(a[:8], b, solution="ll_bf16")
    with assert_no_cute_compile():
        warm_ll_bf16_splitk(
            a[:8], b, out_dtype=torch.float32, has_bias=False, enable_pdl=enable_pdl
        )
        for m in (5, 8, 16, 17, 24, 32):
            kimi3_router_projection(a[:m], b, solution="ll_bf16")


def test_warm_ll_bf16_splitk_precompiles_every_serving_batch() -> None:
    """The warm wrapper alone precompiles every serving split-K batch."""
    from tokenspeed_kernel.ops.gemm import warm_ll_bf16_splitk

    a, b = _inputs(MAX_M * 2, seed=43)
    ll_bf16_router.clear_splitk_cache()
    # Warm at a prefill width above MAX_M, as startup warmup does.
    warm_ll_bf16_splitk(
        a, b, out_dtype=torch.float32, has_bias=False, enable_pdl=pdl_enabled()
    )
    with assert_no_cute_compile():
        for m in (5, 8, 16, 17, 24, 32):
            kimi3_router_projection(a[:m], b, solution="ll_bf16")


def test_warm_ll_bf16_splitk_noop_for_cpu_and_narrow_cuda_weights() -> None:
    """CPU tensors and narrow CUDA weights trigger no split-K compilation."""
    from tokenspeed_kernel.ops.gemm import warm_ll_bf16_splitk

    a_wide, b_wide = _inputs(MAX_M, seed=41)
    enable_pdl = pdl_enabled()
    ll_bf16_router.clear_splitk_cache()
    a_cpu = a_wide.cpu()
    b_cpu = b_wide.cpu()
    a_narrow = torch.randn(MAX_M, 512, dtype=torch.bfloat16, device=a_wide.device)
    b_narrow = torch.randn(32, 512, dtype=torch.bfloat16, device=a_wide.device)
    with assert_no_cute_compile():
        warm_ll_bf16_splitk(
            a_cpu, b_cpu, out_dtype=torch.float32, has_bias=False, enable_pdl=enable_pdl
        )
        warm_ll_bf16_splitk(
            a_narrow,
            b_narrow,
            out_dtype=torch.float32,
            has_bias=False,
            enable_pdl=enable_pdl,
        )


def test_prefill_kernel_warmup_warms_splitk_for_small_serving_batches(
    monkeypatch,
) -> None:
    """Large-M startup warmup precompiles LLBf16SplitK for serving."""
    from tokenspeed_kernel.ops.gemm import dsv4_linear_fp32
    from tokenspeed_kernel.ops.moe.block_scaled import block_scaled_router_mm

    monkeypatch.setattr(compile_monitor, "_hooks", None)
    a_large, b = _inputs(MAX_M * 2, seed=37)

    call_sites = [
        (
            "kimi3_router_projection",
            lambda x: kimi3_router_projection(x, b, solution="auto"),
            (5, 8, 16, 17, 24, 32),
        ),
        (
            # The K3 MoE asks for partials first; warmup rows that get them still warm split-K.
            "kimi3_router_logit_partials",
            lambda x: kimi3_router_logit_partials(x, b)
            or kimi3_router_projection(x, b, solution="auto"),
            (5, 8, 16, 17, 24, 32),
        ),
        (
            "dsv4_linear_fp32",
            lambda x: dsv4_linear_fp32(x, b),
            (5, 8, 16, 17, 24, 32),
        ),
        (
            "block_scaled_router_mm",
            lambda x: block_scaled_router_mm(x, b, solution=None),
            (5, 8, 16),
        ),
    ]
    for _name, call, serving_ms in call_sites:
        monkeypatch.setattr(compile_monitor, "_serving", False)
        ll_bf16_router.clear_splitk_cache()
        with kernel_warmup(enabled=True):
            call(a_large)
        compile_monitor.mark_serving()
        with assert_no_cute_compile():
            for m in serving_ms:
                call(a_large[:m])
