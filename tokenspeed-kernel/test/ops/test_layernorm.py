from __future__ import annotations

import sys

import pytest
import torch
from tokenspeed_kernel.numerics.torch.layernorm import (
    torch_fused_qk_rmsnorm_rope,
    torch_qk_rmsnorm,
    torch_rmsnorm,
    torch_weightless_rmsnorm,
)
from tokenspeed_kernel.ops.layernorm import (
    add_rmsnorm,
    gemma_rmsnorm,
    grouped_rmsnorm,
    reference_rmsnorm,
    reference_rmsnorm_fp8_group32,
)
from tokenspeed_kernel.ops.layernorm.triton import (
    _add_rmsnorm_kernel,
    _fused_qk_rmsnorm_kernel,
    _fused_qk_rmsnorm_rope_kernel,
    _grouped_gemma_rmsnorm_kernel,
    _rmsnorm_kernel,
    fused_qk_rmsnorm_rope,
    qk_rmsnorm,
    rmsnorm,
    triton_gemma_rmsnorm,
)
from tokenspeed_kernel.ops.quantization import quantize_fp8
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from utils import assert_no_triton_compile

platform = current_platform()
torch.manual_seed(42)

pytestmark = pytest.mark.skipif(
    not (platform.is_nvidia or platform.is_amd),
    reason="Triton layernorm tests require an NVIDIA or AMD GPU.",
)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("hidden_size", [128, 2880])
def test_rmsnorm(dtype: torch.dtype, hidden_size: int, device: str) -> None:
    num_tokens = 7
    eps = 1e-6
    x = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)
    weight = torch.randn(hidden_size, device=device, dtype=torch.float32)

    out = rmsnorm(x, weight, eps)

    ref = torch_rmsnorm(x, weight, eps)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("hidden_size", [128, 2880])
def test_rmsnorm_with_residual(
    dtype: torch.dtype, hidden_size: int, device: str
) -> None:
    num_tokens = 7
    eps = 1e-6
    x = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)
    residual = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)
    weight = torch.randn(hidden_size, device=device, dtype=torch.float32)

    out, residual_out = rmsnorm(x, weight, eps, residual=residual)

    ref, ref_residual = torch_rmsnorm(x, weight, eps, residual)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(residual_out, ref_residual, atol=2e-2, rtol=2e-2)


# BF16 bit patterns whose pairwise sums and scaled products cover signed zeros,
# exact cancellation, subnormals and round-to-nearest-even ties.
_BF16_EDGE_BITS = [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x0080]
_BF16_EDGE_BITS += [0x3B80, 0x3F80, 0x3F81, 0xBF80, 0xBF81, 0x4000]


def _residual_inputs(
    num_tokens: int, hidden_size: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random BF16 rows; the last row starts with every pair of edge values."""
    x = (torch.randn(num_tokens, hidden_size, device=device) * 4).bfloat16()
    residual = (torch.randn(num_tokens, hidden_size, device=device) * 4).bfloat16()
    edges = torch.tensor(_BF16_EDGE_BITS, dtype=torch.int32, device=device)
    edges = edges.to(torch.int16).view(torch.bfloat16)
    pairs = edges.numel() ** 2
    x[-1, :pairs] = edges.repeat_interleave(edges.numel())
    residual[-1, :pairs] = edges.repeat(edges.numel())
    return x, residual


@pytest.mark.parametrize(
    "x_scale,residual_scale", [(None, None), (0.3, 0.7), (1.0, 1.7), (0.21, None)]
)
@pytest.mark.parametrize("hidden_size", [2048, 4096, 7168])
@pytest.mark.parametrize("num_tokens", [1, 33])
def test_rmsnorm_rounded_residual_sum_matches_eager_bf16(
    num_tokens: int,
    hidden_size: int,
    x_scale: float | None,
    residual_scale: float | None,
    device: str,
) -> None:
    """The fused call equals the eager BF16 multiplies and add followed by
    ``rmsnorm`` of the sum, bit for bit."""
    if x_scale is not None and not platform.is_nvidia:
        pytest.skip("x_scale and residual_scale need an NVIDIA GPU")
    eps = 1e-6
    x, residual = _residual_inputs(num_tokens, hidden_size, device)
    weight = (torch.rand(hidden_size, device=device) + 0.5).bfloat16()
    scaled_x = x if x_scale is None else x * x_scale
    scaled_residual = residual if residual_scale is None else residual * residual_scale
    eager_sum = scaled_x + scaled_residual
    expected = rmsnorm(eager_sum, weight, eps)

    out, residual_sum = rmsnorm(
        x,
        weight,
        eps,
        residual=residual,
        round_residual_sum_bf16=True,
        x_scale=x_scale,
        residual_scale=residual_scale,
    )

    assert torch.equal(residual_sum.view(torch.int16), eager_sum.view(torch.int16))
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not platform.is_nvidia, reason="scales need an NVIDIA GPU")
def test_rmsnorm_new_scales_do_not_recompile(device: str) -> None:
    x, residual = _residual_inputs(4, 4096, device)
    weight = torch.ones(4096, device=device, dtype=torch.bfloat16)

    def run(x_scale: float, residual_scale: float) -> None:
        rmsnorm(
            x,
            weight,
            1e-6,
            residual=residual,
            round_residual_sum_bf16=True,
            x_scale=x_scale,
            residual_scale=residual_scale,
        )

    run(0.5, 2.0)
    with assert_no_triton_compile(_rmsnorm_kernel):
        for x_scale, residual_scale in ((0.3, 0.7), (1.0, 1.0), (1.7, 0.25)):
            run(x_scale, residual_scale)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(2, 7, 16, 512), (1, 2, 64, 512)])
def test_grouped_rmsnorm_matches_per_head_reference(
    dtype: torch.dtype,
    shape: tuple[int, ...],
    device: str,
) -> None:
    eps = 1e-6
    x = torch.randn(shape, device=device, dtype=dtype)
    reference_input = x.clone()

    actual = grouped_rmsnorm(x, shape[-1], eps, out=x)

    reference = torch_weightless_rmsnorm(reference_input, eps, dtype)
    assert actual is x
    torch.testing.assert_close(actual, reference, atol=2e-2, rtol=2e-2)


def test_grouped_rmsnorm_cuda_graph_replays(device: str) -> None:
    shape = (2, 8, 16, 512)
    eps = 1e-6
    x = torch.randn(shape, device=device, dtype=torch.bfloat16)
    grouped_rmsnorm(x, shape[-1], eps, out=x)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        grouped_rmsnorm(x, shape[-1], eps, out=x)

    x.copy_(torch.randn_like(x))
    reference_input = x.clone()
    graph.replay()
    torch.cuda.synchronize()
    reference = torch_weightless_rmsnorm(reference_input, eps, x.dtype)
    torch.testing.assert_close(x, reference, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "num_q_heads,num_kv_heads,head_dim",
    # qwen3_5_text_base_config defaults: q=16/kv=2/d=256.
    # Variants cover wider q/kv ratios and the head_dim=128 fall-back.
    [(16, 2, 256), (32, 8, 128), (28, 4, 128), (40, 8, 128)],
)
def test_qk_rmsnorm_gemma_weight_matches_two_calls(
    dtype: torch.dtype,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    device: str,
) -> None:
    num_tokens = 17
    eps = 1e-6
    q = torch.randn(num_tokens, num_q_heads * head_dim, device=device, dtype=dtype)
    k = torch.randn(num_tokens, num_kv_heads * head_dim, device=device, dtype=dtype)
    q_weight = torch.randn(head_dim, device=device, dtype=torch.float32) * 0.1
    k_weight = torch.randn(head_dim, device=device, dtype=torch.float32) * 0.1

    q_out, k_out = qk_rmsnorm(q, k, q_weight, k_weight, eps, weight_offset=1.0)

    q_ref, k_ref = torch_qk_rmsnorm(q, k, q_weight, k_weight, eps, 1.0)
    torch.testing.assert_close(q_out, q_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_out, k_ref, atol=2e-2, rtol=2e-2)


def test_qk_rmsnorm_gemma_weight_strided_qkv_split(device: str) -> None:
    """Runtime path: q and k arrive as strided views from a packed qkv split.
    The kernel's stride-aware addressing must handle the non-contiguous
    leading-axis case without needing a ``.contiguous()`` copy."""
    num_tokens = 19
    num_q_heads, num_kv_heads, head_dim = 16, 2, 256
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim
    dtype = torch.bfloat16
    eps = 1e-6

    qkv = torch.randn(num_tokens, q_size + 2 * kv_size, device=device, dtype=dtype)
    q, k, _v = qkv.split([q_size, kv_size, kv_size], dim=-1)
    # Sanity: the views must share storage with qkv and be non-contiguous so we
    # actually exercise the strided path.
    assert q.data_ptr() == qkv.data_ptr()
    assert q.stride(0) == qkv.stride(0)
    assert not q.is_contiguous()
    assert not k.is_contiguous()

    q_weight = torch.randn(head_dim, device=device, dtype=torch.float32) * 0.1
    k_weight = torch.randn(head_dim, device=device, dtype=torch.float32) * 0.1

    q_out, k_out = qk_rmsnorm(q, k, q_weight, k_weight, eps, weight_offset=1.0)

    q_ref, k_ref = torch_qk_rmsnorm(q, k, q_weight, k_weight, eps, 1.0)
    torch.testing.assert_close(q_out, q_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_out, k_ref, atol=2e-2, rtol=2e-2)


def test_rmsnorm_reads_strided_rows_in_place(device: str) -> None:
    # A column slice of a fused projection, as V4.1 attention norms its
    # q/kv parts, must match the contiguous copy bit for bit.
    fused = torch.randn(9, 1792, device=device, dtype=torch.bfloat16)
    part = fused[:, 1280:]
    weight = torch.randn(512, device=device, dtype=torch.float32)
    out = rmsnorm(part, weight, 1e-6)
    assert out.is_contiguous()
    torch.testing.assert_close(
        out, rmsnorm(part.contiguous(), weight, 1e-6), rtol=0, atol=0
    )


def test_rmsnorm_writes_strided_rows_in_place(device: str) -> None:
    # EAGLE-3/4 fc_norm: each aux hidden state's norm lands in its column slice
    # of one concatenated buffer, leaving the other columns untouched.
    x = torch.randn(9, 3 * 512, device=device, dtype=torch.bfloat16)
    weight = torch.randn(512, device=device, dtype=torch.float32)
    out = torch.randn_like(x)
    untouched = out.clone()
    rmsnorm(x[:, 512:1024], weight, 1e-6, out=out[:, 512:1024])
    torch.testing.assert_close(
        out[:, 512:1024],
        rmsnorm(x[:, 512:1024].contiguous(), weight, 1e-6),
        rtol=0,
        atol=0,
    )
    assert torch.equal(out[:, :512], untouched[:, :512])
    assert torch.equal(out[:, 1024:], untouched[:, 1024:])


def test_rmsnorm_inplace(device: str) -> None:
    num_tokens = 7
    hidden_size = 128
    eps = 1e-6
    x = torch.randn(num_tokens, hidden_size, device=device, dtype=torch.bfloat16)
    x_ref = x.clone()
    weight = torch.randn(hidden_size, device=device, dtype=torch.float32)

    out = rmsnorm(x, weight, eps, out=x)

    ref = torch_rmsnorm(x_ref, weight, eps)
    assert out.data_ptr() == x.data_ptr()
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# fused_qk_rmsnorm_rope -- Beam's sliding-window layers
# ---------------------------------------------------------------------------


def _rope_inputs(tokens: int, q_heads: int, kv_heads: int, device: str) -> tuple:
    """``qkv.split`` views, BF16 weights, an FP32 ``[cos | sin]`` table and int32
    positions."""
    head_dim, max_pos = 128, 4096
    q_size, kv_size = q_heads * head_dim, kv_heads * head_dim
    qkv = torch.randn(tokens, q_size + 2 * kv_size, device=device, dtype=torch.bfloat16)
    q, k, _ = qkv.split([q_size, kv_size, kv_size], dim=-1)
    weights = [
        (1 + 0.1 * torch.randn(head_dim, device=device)).to(torch.bfloat16)
        for _ in range(2)
    ]
    half = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / half))
    freqs = torch.outer(torch.arange(max_pos, dtype=torch.float32), inv_freq)
    cache = torch.cat([freqs.cos(), freqs.sin()], dim=-1).to(device)
    positions = torch.randint(0, max_pos, (tokens,), device=device, dtype=torch.int32)
    return q, k, *weights, cache, positions


def _rope(q, k, q_weight, k_weight, cache, positions):
    head_dim = q_weight.shape[0]
    heads = (q.shape[-1] // head_dim, k.shape[-1] // head_dim, head_dim)
    return fused_qk_rmsnorm_rope(
        q, k, q_weight, k_weight, cache, positions, 1e-6, *heads
    )


@pytest.mark.parametrize("q_heads,kv_heads", [(48, 8), (6, 1)])
def test_fused_qk_rmsnorm_rope_matches_the_statements(
    q_heads: int, kv_heads: int, device: str
) -> None:
    """Beam's per-rank head pairs on ``qkv.split`` views: within one BF16 rounding of
    the statements (the squares are reduced in another order), and bit for bit
    itself on contiguous copies."""
    q, k, q_weight, k_weight, cache, positions = _rope_inputs(
        13, q_heads, kv_heads, device
    )
    fused = _rope(q, k, q_weight, k_weight, cache, positions)
    head_dim = q_weight.shape[0]
    reference = torch_fused_qk_rmsnorm_rope(
        q, k, q_weight, k_weight, cache, positions, 1e-6, q_heads, kv_heads, head_dim
    )
    for got, want in zip(fused, reference, strict=True):
        torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)
    contiguous = _rope(
        q.contiguous(), k.contiguous(), q_weight, k_weight, cache, positions
    )
    for got, want in zip(fused, contiguous, strict=True):
        assert torch.equal(got, want)


def test_fused_qk_rmsnorm_rope_heads_do_not_depend_on_their_neighbors(
    device: str,
) -> None:
    """Beam's 12 + 2 heads per rank, bit for bit each head launched alone."""
    q, k, q_weight, k_weight, cache, positions = _rope_inputs(37, 12, 2, device)
    q_out, k_out = _rope(q, k, q_weight, k_weight, cache, positions)
    head_dim = q_weight.shape[0]
    for head in range(12):
        kv = head % 2
        q_cols = slice(head * head_dim, (head + 1) * head_dim)
        kv_cols = slice(kv * head_dim, (kv + 1) * head_dim)
        alone = _rope(q[:, q_cols], k[:, kv_cols], q_weight, k_weight, cache, positions)
        assert torch.equal(alone[0], q_out[:, q_cols])
        assert torch.equal(alone[1], k_out[:, kv_cols])


def test_fused_qk_rmsnorm_rope_rows_do_not_depend_on_the_call_size(
    device: str,
) -> None:
    """A prefill-sized call's rows, bit for bit the same rows called alone."""
    q, k, q_weight, k_weight, cache, positions = _rope_inputs(601, 12, 2, device)
    whole = _rope(q, k, q_weight, k_weight, cache, positions)
    for rows in (slice(0, 1), slice(37, 101), slice(597, 601)):
        part = _rope(q[rows], k[rows], q_weight, k_weight, cache, positions[rows])
        for got, want in zip(part, whole, strict=True):
            assert torch.equal(got, want[rows])


def test_fused_qk_rmsnorm_rope_compiles_once_per_token_block(device: str) -> None:
    """One compile per tokens-per-program bucket, none per token count."""
    q, k, q_weight, k_weight, cache, positions = _rope_inputs(1100, 12, 2, device)

    def run(tokens: int) -> None:
        _rope(q[:tokens], k[:tokens], q_weight, k_weight, cache, positions[:tokens])

    run(1)
    run(601)
    with assert_no_triton_compile(_fused_qk_rmsnorm_rope_kernel):
        for tokens in (2, 16, 37, 511, 512, 1024, 1100):
            run(tokens)


def _qk_norm(q, k, q_weight, k_weight, positions):
    # The in-kernel SSMax is a PTX multiply; AMD runs Beam's SSMax through Gluon.
    positions = positions if platform.is_nvidia else None
    return qk_rmsnorm(
        q, k, q_weight, k_weight, 1e-6, weight_offset=0.0, ssmax_positions=positions
    )


def test_qk_rmsnorm_heads_do_not_depend_on_their_neighbors(device: str) -> None:
    """Beam's 12 + 2 heads per rank, bit for bit each head launched alone."""
    q, k, q_weight, k_weight, _, positions = _rope_inputs(37, 12, 2, device)
    q_out, k_out = _qk_norm(q, k, q_weight, k_weight, positions)
    head_dim = q_weight.shape[0]
    for head in range(12):
        kv = head % 2
        q_cols = slice(head * head_dim, (head + 1) * head_dim)
        kv_cols = slice(kv * head_dim, (kv + 1) * head_dim)
        alone = _qk_norm(q[:, q_cols], k[:, kv_cols], q_weight, k_weight, positions)
        assert torch.equal(alone[0], q_out[:, q_cols])
        assert torch.equal(alone[1], k_out[:, kv_cols])


def test_qk_rmsnorm_rows_do_not_depend_on_the_call_size(device: str) -> None:
    """A prefill-sized call's rows, bit for bit the same rows called alone."""
    q, k, q_weight, k_weight, _, positions = _rope_inputs(601, 12, 2, device)
    whole = _qk_norm(q, k, q_weight, k_weight, positions)
    for rows in (slice(0, 1), slice(37, 101), slice(597, 601)):
        part = _qk_norm(q[rows], k[rows], q_weight, k_weight, positions[rows])
        for got, want in zip(part, whole, strict=True):
            assert torch.equal(got, want[rows])


def test_qk_rmsnorm_compiles_once_per_token_block(device: str) -> None:
    """One compile per tokens-per-program bucket, none per token count."""
    q, k, q_weight, k_weight, _, positions = _rope_inputs(1100, 12, 2, device)

    def run(tokens: int) -> None:
        _qk_norm(q[:tokens], k[:tokens], q_weight, k_weight, positions[:tokens])

    run(1)
    run(601)
    with assert_no_triton_compile(_fused_qk_rmsnorm_kernel):
        for tokens in (2, 16, 37, 511, 512, 1024, 1100):
            run(tokens)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("hidden_size", [128, 512, 5120])
def test_reference_rmsnorm_matches_eager_cast_order(
    dtype: torch.dtype, hidden_size: int, device: str
) -> None:
    """The fused kernel reproduces the eager reference row by row.

    The reference scales in FP32, multiplies the FP32 weight, and rounds
    once; ``torch.mean`` multiplies by the reciprocal of N. Only the FP32
    summation order may differ, which a bf16/fp16 round trip absorbs.
    """
    from tokenspeed_kernel.ops.layernorm import reference_rmsnorm

    torch.manual_seed(7)
    eps = 1e-6
    x = torch.randn(33, hidden_size, device=device, dtype=dtype) * 4
    x[0] *= 1e-3
    x[1] *= 1e3
    weight = (torch.rand(hidden_size, device=device) + 0.5).to(torch.bfloat16)
    expected = torch_rmsnorm(x, weight, eps)
    out = reference_rmsnorm(x, weight, eps, None)
    if dtype == torch.float32:
        torch.testing.assert_close(out, expected, rtol=2e-6, atol=0)
    else:
        # A different FP32 summation order can move a value across a
        # rounding boundary, never further than one low-precision ulp.
        ulp = 2.0 ** (-7 if dtype == torch.bfloat16 else -10)
        torch.testing.assert_close(out.float(), expected.float(), rtol=ulp, atol=0)
        assert out.eq(expected).float().mean() > 0.999
    # Column slices of a wider row are accepted and land in a caller buffer.
    wide = torch.randn(9, 3 * hidden_size, device=device, dtype=dtype)
    destination = torch.empty(9, hidden_size, device=device, dtype=dtype)
    got = reference_rmsnorm(
        wide[:, hidden_size : 2 * hidden_size], weight, eps, destination
    )
    assert got is destination
    torch.testing.assert_close(
        got,
        reference_rmsnorm(
            wide[:, hidden_size : 2 * hidden_size].contiguous(), weight, eps, None
        ),
        rtol=0,
        atol=0,
    )
    with pytest.raises(ValueError):
        reference_rmsnorm(x.t(), weight, eps, None)
    with pytest.raises(ValueError):
        reference_rmsnorm(x, weight[:-1], eps, None)


@pytest.mark.parametrize("hidden_size", [128, 4096, 5120])
@pytest.mark.parametrize("rows", [1, 6, 160, 1024])
def test_reference_rmsnorm_fp8_group32_matches_norm_then_quantize(
    rows: int, hidden_size: int, device: str
) -> None:
    """One launch writes quantize_fp8's codes and scales of reference_rmsnorm."""
    if not (platform.is_nvidia or platform.is_cdna4_plus):
        pytest.skip("requires float8_e4m3fn")
    torch.manual_seed(rows)
    eps = 1e-6
    x = (torch.randn(rows, hidden_size, device=device) * 3).to(torch.bfloat16)
    x[0, :32] = 0
    weight = (1 + 0.1 * torch.randn(hidden_size, device=device)).to(torch.bfloat16)
    expected_codes, expected_scales = quantize_fp8(
        reference_rmsnorm(x, weight, eps, None),
        granularity="token_group",
        group_size=32,
        scale_encoding="ue8m0",
        enable_pdl=False,
        override=None,
        solution=None,
    )
    codes, scales = reference_rmsnorm_fp8_group32(x, weight, eps)
    assert codes.dtype == torch.float8_e4m3fn
    assert torch.equal(codes.view(torch.uint8), expected_codes.view(torch.uint8))
    assert torch.equal(scales.view(torch.uint8), expected_scales.view(torch.uint8))
    # Column slices of a wider row are accepted.
    wide = torch.zeros(rows, 2 * hidden_size, device=device, dtype=torch.bfloat16)
    wide[:, hidden_size:] = x
    sliced_codes, sliced_scales = reference_rmsnorm_fp8_group32(
        wide[:, hidden_size:], weight, eps
    )
    assert torch.equal(sliced_codes.view(torch.uint8), codes.view(torch.uint8))
    assert torch.equal(sliced_scales, scales)


def test_reference_rmsnorm_fp8_group32_contract(device: str) -> None:
    if not (platform.is_nvidia or platform.is_cdna4_plus):
        pytest.skip("requires float8_e4m3fn")
    x = torch.randn(4, 128, device=device, dtype=torch.bfloat16)
    weight = torch.ones(128, device=device, dtype=torch.bfloat16)
    codes, scales = reference_rmsnorm_fp8_group32(x[:0], weight, 1e-6)
    assert codes.shape == (0, 128) and scales.shape == (0, 4)
    codes, scales = reference_rmsnorm_fp8_group32(x[:, :0], weight[:0], 1e-6)
    assert codes.shape == (4, 0) and scales.shape == (4, 0)
    for bad_x, bad_weight in (
        (x[:, :96].t(), weight[:4]),
        (x[:, :120], weight[:120]),
        (x[0], weight),
        (x, weight[:96]),
        (x, torch.ones(256, device=device, dtype=torch.bfloat16)[::2]),
    ):
        with pytest.raises(ValueError):
            reference_rmsnorm_fp8_group32(bad_x, bad_weight, 1e-6)


@pytest.mark.parametrize("hidden_size", [128, 2560, 4096, 5120])
@pytest.mark.parametrize("with_x2", [False, True])
@pytest.mark.parametrize("with_fp8", [False, True])
@pytest.mark.parametrize("pdl", [False, True])
@pytest.mark.parametrize("gemma", [False, True])
def test_add_rmsnorm_matches_unfused_reference(
    hidden_size: int, with_x2: bool, with_fp8: bool, pdl: bool, gemma: bool, device: str
) -> None:
    if with_fp8 and not platform.is_nvidia:
        pytest.skip("requires float8_e4m3fn CUDA")
    if pdl and not platform.is_hopper_plus:
        pytest.skip("PDL requires NVIDIA SM90+")
    previous = pdl_enabled()
    pdl_enabled(overwrite=pdl)
    eps = 1e-5
    rows = 33
    x = torch.randn(rows, hidden_size, device=device, dtype=torch.bfloat16)
    x2 = torch.randn_like(x) if with_x2 else None
    residual = torch.randn_like(x)
    weight = torch.rand(hidden_size, device=device, dtype=torch.bfloat16) + 0.5
    scale = torch.tensor([4.0 / 448.0], device=device)
    # The two addends meet in BF16, as an all-reduce input would.
    total = (x + x2 if with_x2 else x).float() + residual.float()
    scale_by = 1.0 + weight.float() if gemma else weight.float()
    ref = total * torch.rsqrt(total.pow(2).mean(-1, keepdim=True) + eps) * scale_by

    out = torch.empty_like(x)
    out_fp8 = torch.empty_like(x, dtype=torch.float8_e4m3fn) if with_fp8 else None
    try:
        add_rmsnorm(
            x,
            residual,
            weight,
            eps,
            x2=x2,
            out=out,
            out_fp8=out_fp8,
            fp8_scale=scale if with_fp8 else None,
            out_fp4=None,
            fp4_scale=None,
            gemma=gemma,
        )
        torch.cuda.synchronize()
    finally:
        pdl_enabled(overwrite=previous)

    assert torch.equal(residual, total.to(torch.bfloat16))
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
    # Another summation order may flip only the rare value next to a rounding boundary.
    assert (out != ref.to(torch.bfloat16)).sum().item() <= out.numel() // 1000
    if with_fp8:
        expected, _ = quantize_fp8(out, scale=scale)
        assert torch.equal(out_fp8.view(torch.uint8), expected.view(torch.uint8))


def test_add_rmsnorm_fp8_copy_of_nan_rows_matches_quantize_fp8(device: str) -> None:
    if not platform.is_nvidia:
        pytest.skip("requires float8_e4m3fn CUDA")
    x = torch.randn(3, 4096, device=device, dtype=torch.bfloat16)
    x[0] = float("nan")
    x[1, 7] = float("inf")
    residual = torch.zeros_like(x)
    weight = torch.ones(4096, device=device, dtype=torch.bfloat16)
    scale = torch.tensor([0.02], device=device)
    out = torch.empty_like(x)
    out_fp8 = torch.empty_like(x, dtype=torch.float8_e4m3fn)

    add_rmsnorm(
        x,
        residual,
        weight,
        1e-6,
        x2=None,
        out=out,
        out_fp8=out_fp8,
        fp8_scale=scale,
        out_fp4=None,
        fp4_scale=None,
        gemma=False,
    )

    expected, _ = quantize_fp8(out, scale=scale)
    assert torch.equal(out_fp8.view(torch.uint8), expected.view(torch.uint8))


def test_add_rmsnorm_writes_in_place_from_strided_rows(device: str) -> None:
    eps = 1e-6
    wide = torch.randn(5, 2 * 256, device=device, dtype=torch.bfloat16)
    x = wide[:, :256]
    residual = torch.randn(5, 256, device=device, dtype=torch.bfloat16)
    weight = torch.randn(256, device=device, dtype=torch.bfloat16)
    total = x.float() + residual.float()
    ref = (
        total * torch.rsqrt(total.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
    )
    untouched = wide[:, 256:].clone()

    add_rmsnorm(
        x,
        residual,
        weight,
        eps,
        x2=None,
        out=x,
        out_fp8=None,
        fp8_scale=None,
        out_fp4=None,
        fp4_scale=None,
        gemma=False,
    )

    torch.testing.assert_close(x.float(), ref, atol=2e-2, rtol=2e-2)
    assert torch.equal(wide[:, 256:], untouched)


def test_add_rmsnorm_compiles_once_across_batch_sizes(device: str) -> None:
    x = torch.randn(300, 1024, device=device, dtype=torch.bfloat16)
    weight = torch.ones(1024, device=device, dtype=torch.bfloat16)

    def run(rows: int) -> None:
        add_rmsnorm(
            x[:rows].clone(),
            x[:rows].clone(),
            weight,
            1e-6,
            x2=x[:rows],
            out=torch.empty_like(x[:rows]),
            out_fp8=None,
            fp8_scale=None,
            out_fp4=None,
            fp4_scale=None,
            gemma=False,
        )

    run(3)
    with assert_no_triton_compile(_add_rmsnorm_kernel):
        for rows in (1, 16, 37, 300):
            run(rows)


def test_add_rmsnorm_contract(device: str) -> None:
    x = torch.randn(4, 64, device=device, dtype=torch.bfloat16)
    weight = torch.ones(64, device=device, dtype=torch.bfloat16)
    empty = x[:0]
    add_rmsnorm(
        empty,
        empty.clone(),
        weight,
        1e-6,
        x2=None,
        out=empty,
        out_fp8=None,
        fp8_scale=None,
        out_fp4=None,
        fp4_scale=None,
        gemma=False,
    )
    with pytest.raises(ValueError, match="together"):
        add_rmsnorm(
            x,
            x.clone(),
            weight,
            1e-6,
            x2=None,
            out=x,
            out_fp8=torch.empty_like(x, dtype=torch.float8_e4m3fn),
            fp8_scale=None,
            out_fp4=None,
            fp4_scale=None,
            gemma=False,
        )
    with pytest.raises(ValueError, match="dense columns"):
        add_rmsnorm(
            x.t(),
            x.t().clone(),
            weight,
            1e-6,
            x2=None,
            out=x.t(),
            out_fp8=None,
            fp8_scale=None,
            out_fp4=None,
            fp4_scale=None,
            gemma=False,
        )


def _gemma_reference(
    x: torch.Tensor, weight: torch.Tensor, eps: float, residual: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """FP32 Gemma RMSNorm of ``x`` (plus ``residual``), and the rounded residual sum."""
    total = x.float() if residual is None else x.float() + residual.float()
    normed = total * torch.rsqrt(total.pow(2).mean(-1, keepdim=True) + eps)
    new_residual = None if residual is None else total.to(x.dtype)
    return normed * (1.0 + weight.float()), new_residual


def _assert_gemma_close(out: torch.Tensor, ref: torch.Tensor) -> None:
    if out.dtype == torch.float32:
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
        return
    torch.testing.assert_close(out.float(), ref, atol=1e-2, rtol=1e-2)
    # Each value is the FP32 result rounded once: another summation order may
    # round a value next to a rounding boundary the other way, never further
    # than one unit in the last place.
    finfo = torch.finfo(out.dtype)
    magnitude = torch.maximum(out.float().abs(), ref.abs()).clamp_min(finfo.tiny)
    ulp = finfo.eps * torch.exp2(torch.floor(torch.log2(magnitude)))
    assert ((out.float() - ref).abs() <= ulp).all()


# The selected kernel (FlashInfer on NVIDIA, Triton elsewhere) and the Triton
# kernel by name, so NVIDIA runs also cover the portable kernel.
GEMMA_NORMS = pytest.mark.parametrize(
    "norm", [gemma_rmsnorm, triton_gemma_rmsnorm], ids=["selected", "triton"]
)


@GEMMA_NORMS
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("hidden_size", [128, 256, 2560, 5120])
@pytest.mark.parametrize("rows", [1, 7, 300])
@pytest.mark.parametrize("with_residual", [False, True])
def test_gemma_rmsnorm_matches_reference(
    norm,
    dtype: torch.dtype,
    hidden_size: int,
    rows: int,
    with_residual: bool,
    device: str,
) -> None:
    eps = 1e-6
    x = torch.randn(rows, hidden_size, device=device, dtype=dtype) * 3
    residual = torch.randn_like(x) * 3 if with_residual else None
    weight = (torch.randn(hidden_size, device=device) * 0.5).to(dtype)
    ref, ref_residual = _gemma_reference(x, weight, eps, residual)

    result = norm(x, weight, eps, residual)

    if with_residual:
        out, new_residual = result
        assert torch.equal(new_residual, ref_residual)
    else:
        out = result
    assert out.shape == x.shape and out.dtype == dtype
    _assert_gemma_close(out, ref)


@GEMMA_NORMS
def test_gemma_rmsnorm_reads_strided_and_3d_inputs(norm, device: str) -> None:
    """Column slices of a fused projection and per-head [tokens, heads, dim] views."""
    eps = 1e-6
    wide = torch.randn(9, 3 * 512, device=device, dtype=torch.bfloat16)
    weight = torch.randn(512, device=device, dtype=torch.bfloat16) * 0.5
    untouched = wide[:, 512:].clone()

    x = wide[:, :512]
    residual_wide = torch.randn(9, 2 * 512, device=device, dtype=torch.bfloat16)
    residual = residual_wide[:, 512:]
    ref, ref_residual = _gemma_reference(x, weight, eps, residual)
    out, new_residual = norm(x, weight, eps, residual)
    _assert_gemma_close(out, ref)
    assert torch.equal(new_residual, ref_residual)
    assert torch.equal(wide[:, 512:], untouched)

    x = wide[:, 512 : 2 * 512]
    ref, _ = _gemma_reference(x, weight, eps, None)
    _assert_gemma_close(norm(x, weight, eps, None), ref)

    heads = wide.view(9, 3, 512)[:, 1:]
    ref, _ = _gemma_reference(heads, weight, eps, None)
    _assert_gemma_close(norm(heads, weight, eps, None), ref)


def test_triton_gemma_rmsnorm_compiles_once_across_batch_sizes(device: str) -> None:
    hidden_size = 5120
    x = torch.randn(300, hidden_size, device=device, dtype=torch.bfloat16)
    weight = torch.randn(hidden_size, device=device, dtype=torch.bfloat16)

    def run(rows: int) -> None:
        triton_gemma_rmsnorm(x[:rows].clone(), weight, 1e-6, x[:rows].clone())
        triton_gemma_rmsnorm(x[:rows], weight, 1e-6, None)

    run(3)
    with assert_no_triton_compile(_add_rmsnorm_kernel, _grouped_gemma_rmsnorm_kernel):
        for rows in (1, 16, 37, 64, 300):
            run(rows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
