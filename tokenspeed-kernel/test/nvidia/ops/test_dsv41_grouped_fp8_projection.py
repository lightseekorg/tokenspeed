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

"""DSV4.1 wo_a in FP8: fused inverse RoPE + group-32 quantization feeding the
grouped FP8 projection."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.numerics.torch.quantization import quantize_fp8_ue8m0_groups
from tokenspeed_kernel.ops.attention.dsv41 import rope_quantize_fp8_grouped
from tokenspeed_kernel.ops.gemm import (
    GROUPED_FP8_OUTPUT_PROJECTION_MAX_TOKENS,
    fp8_projection,
    grouped_fp8_output_projection_eligible,
    grouped_fp8_output_projection_eligible_rows,
    grouped_fp8_projection,
    grouped_fp8_projection_quantize_fp8,
    has_grouped_fp8_projection,
    plan_grouped_fp8_output_projection,
    prepare_fp8_projection,
    prepare_grouped_fp8_projection,
)
from tokenspeed_kernel.platform import ArchVersion, current_platform
from tokenspeed_kernel.thirdparty.deepgemm import has_v41f_wv_o_proj

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform().is_blackwell),
    reason="The packed UE8M0 scale layout requires a major-10 NVIDIA GPU.",
)

# Keep the Triton RoPE checks on every major-10 device, but match the
# DeepGEMM projection registration's narrower hardware contract.
projection_supported = (
    ArchVersion(10, 0) <= current_platform().arch_version <= ArchVersion(10, 7)
)
requires_fp8_projection = pytest.mark.skipif(
    not projection_supported,
    reason="DeepGEMM FP8 projections require SM100/SM103/SM107.",
)

GROUPS, HEADS_PER_GROUP, OUTPUT_DIM = 8, 8, 1024


def _inverse_cache(max_positions):
    angles = torch.arange(max_positions, device="cuda")[:, None].float() * torch.exp(
        -torch.arange(32, device="cuda").float() / 4
    )
    return torch.cat((angles.cos(), -angles.sin()), dim=-1)


def _reference(values, positions, cache, groups):
    """Reference rounding: RoPE in FP32 products rounded to BF16, then
    group-32 UE8M0 quantization with a 1e-4 amax floor."""
    x = values.float()
    pairs = x[..., -64:].unflatten(-1, (-1, 2))
    cosine, sine = cache[positions.clamp_min(0)][:, None].chunk(2, dim=-1)
    even = pairs[..., 0] * cosine - pairs[..., 1] * sine
    odd = pairs[..., 1] * cosine + pairs[..., 0] * sine
    rotated = torch.stack((even, odd), dim=-1).flatten(-2)
    x = torch.cat((x[..., :-64], rotated), dim=-1).bfloat16().float()
    return _quantize_group32(x.reshape(x.shape[0], groups, x.shape[1] // groups * 512))


def _quantize_group32(x):
    """Group-32 UE8M0 quantization of FP32 values with a 1e-4 amax floor."""
    return quantize_fp8_ue8m0_groups(x, 32, min_amax=1e-4)


def _unpack(scales):
    words = scales.contiguous()
    return torch.stack([(words >> (8 * j)) & 255 for j in range(4)], -1).flatten(-2)


def _inputs(tokens, padded_heads=128, max_positions=4096):
    torch.manual_seed(tokens)
    storage = torch.randn(
        tokens, padded_heads, 512, device="cuda", dtype=torch.bfloat16
    )
    # The attention output is padded to the kernel's head count.
    values = storage[:, : GROUPS * HEADS_PER_GROUP]
    positions = torch.randint(-2, max_positions, (tokens,), device="cuda")
    return values, positions, _inverse_cache(max_positions)


@pytest.mark.parametrize("tokens", [1, 3, 32, 37, 64, 128, 256, 4099])
def test_rope_quantize_fp8_grouped_matches_reference(tokens):
    values, positions, cache = _inputs(tokens)
    before = values.clone()
    codes, scales = rope_quantize_fp8_grouped(values, positions, cache, GROUPS)
    expected_codes, expected_exponents = _reference(values, positions, cache, GROUPS)

    assert codes.shape == (tokens, GROUPS, HEADS_PER_GROUP * 512)
    assert torch.equal(codes.view(torch.uint8), expected_codes.view(torch.uint8))
    assert torch.equal(_unpack(scales), expected_exponents)
    torch.testing.assert_close(values, before, rtol=0, atol=0)
    # Scales are MN-major with the token count padded to 4; padding reads as 0.
    aligned = (tokens + 3) // 4 * 4
    assert scales.stride() == (1, scales.shape[2] * aligned, aligned)
    padded = scales.as_strided((aligned, *scales.shape[1:]), scales.stride())
    assert not padded[tokens:].any()


def test_rope_quantize_fp8_grouped_reuses_compilation_across_token_counts():
    from tokenspeed_kernel.ops.attention.dsv41 import triton as implementation
    from utils import assert_no_triton_compile

    values, positions, cache = _inputs(160)
    # Warm both integer specialization classes, then sweep serving counts.
    for tokens in (16, 7):
        rope_quantize_fp8_grouped(values[:tokens], positions[:tokens], cache, GROUPS)
    with assert_no_triton_compile(implementation._rope_quantize_fp8_grouped):
        for tokens in (1, 32, 37, 64, 128, 160):
            rope_quantize_fp8_grouped(
                values[:tokens], positions[:tokens], cache, GROUPS
            )


def test_rope_quantize_fp8_grouped_offsets_past_int32():
    # Both token * token_stride (input) and group * T * D (output) pass 2^31
    # elements at the far end; only the last token is checked.
    heads = GROUPS * HEADS_PER_GROUP
    tokens = (1 << 31) // ((GROUPS - 1) * HEADS_PER_GROUP * 512) + 4
    values = torch.empty(tokens, heads, 512, device="cuda", dtype=torch.bfloat16)
    values[-1].copy_(torch.randn(heads, 512, device="cuda"))
    positions = torch.full((tokens,), 5, device="cuda")
    cache = _inverse_cache(16)
    codes, scales = rope_quantize_fp8_grouped(values, positions, cache, GROUPS)
    expected_codes, expected_exponents = _reference(
        values[-1:], positions[-1:], cache, GROUPS
    )
    assert torch.equal(codes[-1].view(torch.uint8), expected_codes[0].view(torch.uint8))
    assert torch.equal(_unpack(scales[-1:]), expected_exponents)


def _weights(groups, output_dim, input_dim):
    torch.manual_seed(7)
    codes = (torch.randn(groups * output_dim, input_dim, device="cuda") * 2).to(
        torch.float8_e4m3fn
    )
    # Checkpoint 32x32 blocks expand to one scale per 32 input channels.
    blocks = torch.randint(
        118, 124, (groups * output_dim // 32, input_dim // 32), device="cuda"
    )
    return codes, blocks.to(torch.uint8).repeat_interleave(32, dim=0)


def _dequantize(codes, exponents):
    scale = (exponents.to(torch.int32) << 23).view(torch.float32)
    return (codes.float().unflatten(-1, (-1, 32)) * scale[..., None]).flatten(-2)


@pytest.mark.parametrize("tokens", [0, 1, 5, 64, 256, 1031])
@requires_fp8_projection
def test_grouped_fp8_projection_matches_dequantized_einsum(tokens):
    input_dim = HEADS_PER_GROUP * 512
    weight, weight_scales = _weights(GROUPS, OUTPUT_DIM, input_dim)
    before = weight_scales.clone()
    prepared = prepare_grouped_fp8_projection(weight, weight_scales, GROUPS)
    assert prepared is not None
    torch.testing.assert_close(weight_scales, before, rtol=0, atol=0)

    values, positions, cache = _inputs(tokens)
    codes, scales = rope_quantize_fp8_grouped(values, positions, cache, GROUPS)
    out = torch.empty(tokens, GROUPS, OUTPUT_DIM, device="cuda", dtype=torch.bfloat16)
    grouped = weight.view(GROUPS, OUTPUT_DIM, input_dim)
    assert grouped_fp8_projection(codes, scales, grouped, prepared, out) is out

    expected_codes, expected_exponents = _reference(values, positions, cache, GROUPS)
    x = _dequantize(expected_codes, expected_exponents).double()
    w = _dequantize(weight, weight_scales).view(GROUPS, OUTPUT_DIM, input_dim)
    expected = torch.einsum("tgk,gnk->tgn", x, w.double())
    # FP32 accumulation of exact products; only the BF16 store rounds.
    torch.testing.assert_close(out.double(), expected, rtol=2**-8, atol=1e-2)


def test_prepare_grouped_fp8_projection_declines_cpu_weights():
    weight = torch.zeros(2 * 64, 128, dtype=torch.float8_e4m3fn)
    scales = torch.full((2 * 64, 4), 127, dtype=torch.uint8)
    assert prepare_grouped_fp8_projection(weight, scales, 2) is None


def test_has_grouped_fp8_projection_agrees_with_prepare():
    input_dim = HEADS_PER_GROUP * 512
    weight, weight_scales = _weights(GROUPS, OUTPUT_DIM, input_dim)
    assert (
        has_grouped_fp8_projection(weight.device, OUTPUT_DIM, input_dim)
        == projection_supported
    )
    assert (
        prepare_grouped_fp8_projection(weight, weight_scales, GROUPS) is not None
    ) == projection_supported
    weight, weight_scales = weight.cpu(), weight_scales.cpu()
    assert not has_grouped_fp8_projection(weight.device, OUTPUT_DIM, input_dim)
    assert prepare_grouped_fp8_projection(weight, weight_scales, GROUPS) is None


def _projection_inputs(tokens):
    input_dim = HEADS_PER_GROUP * 512
    weight, weight_scales = _weights(GROUPS, OUTPUT_DIM, input_dim)
    prepared = prepare_grouped_fp8_projection(weight, weight_scales, GROUPS)
    values, positions, cache = _inputs(tokens)
    codes, scales = rope_quantize_fp8_grouped(values, positions, cache, GROUPS)
    grouped = weight.view(GROUPS, OUTPUT_DIM, input_dim)
    return codes, scales, grouped, prepared


@pytest.mark.parametrize("tokens", [0, 1, 5, 64, 256, 1031])
@requires_fp8_projection
def test_grouped_fp8_projection_quantize_fp8_matches_bf16_then_quantize(tokens):
    codes, scales, grouped, prepared = _projection_inputs(tokens)
    projected = grouped_fp8_projection(codes, scales, grouped, prepared, None)
    out_codes, out_scales = grouped_fp8_projection_quantize_fp8(
        codes, scales, grouped, prepared
    )
    expected_codes, expected_exponents = _quantize_group32(projected.flatten(1).float())
    assert out_codes.shape == (tokens, GROUPS * OUTPUT_DIM)
    assert torch.equal(out_codes.view(torch.uint8), expected_codes.view(torch.uint8))
    assert torch.equal(_unpack(out_scales), expected_exponents)
    aligned = (tokens + 3) // 4 * 4
    assert out_scales.stride() == (1, aligned)


@pytest.mark.parametrize("tokens", [0, 1, 5, 64, 256, 1031])
@requires_fp8_projection
def test_fp8_projection_matches_dequantized_matmul(tokens):
    codes, scales, grouped, prepared = _projection_inputs(tokens)
    x, x_scales = grouped_fp8_projection_quantize_fp8(codes, scales, grouped, prepared)
    weight, weight_scales = _weights(1, 1024, GROUPS * OUTPUT_DIM)
    before = weight_scales.clone()
    weight_prepared = prepare_fp8_projection(weight, weight_scales)
    assert weight_prepared is not None
    torch.testing.assert_close(weight_scales, before, rtol=0, atol=0)

    out = torch.empty(tokens, 1024, device="cuda", dtype=torch.bfloat16)
    assert fp8_projection(x, x_scales, weight, weight_prepared, out) is out
    expected = _dequantize(x, _unpack(x_scales)).double() @ (
        _dequantize(weight, weight_scales).double().T
    )
    # FP32 accumulation of exact products; only the BF16 store rounds.
    torch.testing.assert_close(out.double(), expected, rtol=2**-8, atol=1e-2)

    # A destination off 16-byte alignment or with padded rows is written
    # through a temporary.
    storage = torch.full(
        (tokens * 1040 + 8,), -1.0, device="cuda", dtype=torch.bfloat16
    )
    for target in (
        storage[1 : tokens * 1024 + 1].view(tokens, 1024),
        storage[: tokens * 1040].view(tokens, 1040)[:, 8:1032],
    ):
        assert fp8_projection(x, x_scales, weight, weight_prepared, target) is target
        torch.testing.assert_close(target, out, rtol=0, atol=0)


def test_prepare_fp8_projection_declines_cpu_weights():
    weight = torch.zeros(64, 128, dtype=torch.float8_e4m3fn)
    scales = torch.full((64, 4), 127, dtype=torch.uint8)
    assert prepare_fp8_projection(weight, scales) is None


_WARMUP_SCRIPT = """
import sys
from pathlib import Path

import torch
from tokenspeed_kernel.ops.gemm import (
    fp8_projection,
    grouped_fp8_projection,
    grouped_fp8_projection_quantize_fp8,
    prepare_fp8_projection,
    prepare_grouped_fp8_projection,
    warmup_fp8_projections,
)

cache, warmed, fp8_output = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1"
groups, rank, width, hidden = 2, 128, 512, 256
grouped = torch.zeros(groups * rank, width, device="cuda", dtype=torch.float8_e4m3fn)
grouped_scales = prepare_grouped_fp8_projection(
    grouped, torch.full((groups * rank, width // 32), 127, device="cuda", dtype=torch.uint8), groups
)
grouped = grouped.view(groups, rank, width)
weight = torch.zeros(hidden, groups * rank, device="cuda", dtype=torch.float8_e4m3fn)
weight_scales = prepare_fp8_projection(
    weight, torch.full((hidden, groups * rank // 32), 127, device="cuda", dtype=torch.uint8)
)
if not fp8_output:
    weight = weight_scales = None
warmup_fp8_projections(grouped, grouped_scales, weight, weight_scales, warmed)
compiled = sorted(str(path) for path in cache.rglob("*"))
assert compiled, "the warmup compiled nothing into the JIT cache"
for tokens in (1, 7, 16, 17, 100, 255, 256, 300):
    x = torch.zeros(groups, tokens, width, device="cuda", dtype=torch.float8_e4m3fn)
    aligned = (tokens + 3) // 4 * 4
    x_scales = torch.zeros(groups * width // 128 * aligned, device="cuda", dtype=torch.int32)
    x_scales = x_scales.as_strided((tokens, groups, width // 128), (1, width // 128 * aligned, aligned))
    x = x.transpose(0, 1)
    if fp8_output:
        z, z_scales = grouped_fp8_projection_quantize_fp8(x, x_scales, grouped, grouped_scales)
        fp8_projection(z, z_scales, weight, weight_scales, None)
    else:
        grouped_fp8_projection(x, x_scales, grouped, grouped_scales, None)
torch.cuda.synchronize()
new = sorted(set(str(path) for path in cache.rglob("*")) - set(compiled))
assert not new, f"serving-size launches compiled {new}"
print("no compilation after warmup")
"""


@pytest.mark.parametrize("fp8_output", [False, True])
@requires_fp8_projection
def test_warmup_fp8_projections_leaves_nothing_to_compile(tmp_path, fp8_output):
    # A fresh DeepGEMM JIT cache records every kernel compiled in the child.
    env = {**os.environ, "DG_JIT_CACHE_DIR": str(tmp_path / "jit")}
    # conftest's sys.path change is not inherited, and cwd below changes the
    # meaning of relative PYTHONPATH entries used by CI.
    python_path = [str(Path(__file__).resolve().parents[3] / "python")]
    if env.get("PYTHONPATH"):
        python_path.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(python_path)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _WARMUP_SCRIPT,
            str(tmp_path / "jit"),
            "300",
            "1" if fp8_output else "0",
        ],
        env=env,
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@requires_fp8_projection
@pytest.mark.parametrize("pdl", [False, True])
@pytest.mark.parametrize("groups", [1, 2])
def test_split_output_projection_replay_and_rounding(pdl, groups):
    from tokenspeed_kernel.ops.gemm._triton import split_mxfp8
    from tokenspeed_kernel.platform import pdl_enabled
    from tokenspeed_kernel.thirdparty.deepgemm import grouped_fp8_mm
    from utils import assert_no_triton_compile

    previous = pdl_enabled()
    pdl_enabled(pdl)
    try:
        n, k = 1024, 4096
        w, scale = _weights(groups, n, k)
        prepared = prepare_grouped_fp8_projection(w, scale, groups)
        weight = w.view(groups, n, k)

        def args(m):
            values, pos, freq = _inputs(m)
            codes, scales = rope_quantize_fp8_grouped(
                values[:, : groups * HEADS_PER_GROUP], pos, freq, groups
            )
            return codes, scales, weight, prepared

        sizes = [1, 6, 12, 16, 18, 24, 32]
        if groups == 1:
            sizes.extend([33, 48, 64])
        for m in (6, 24, sizes[-1]):
            sample = args(m)
            grouped_fp8_projection(*sample, None)
            grouped_fp8_projection_quantize_fp8(*sample)
        samples = [args(m) for m in sizes]
        with assert_no_triton_compile(split_mxfp8._wo_tiles, split_mxfp8._wo_pack):
            for sample in samples:
                result, words = grouped_fp8_projection_quantize_fp8(*sample)
                projected = grouped_fp8_projection(*sample, None)
                assert split_mxfp8.supports_split_projection(*sample, projected, None)
                assert split_mxfp8.supports_split_projection(*sample, result, words)
                codes, exponents = _quantize_group32(projected.flatten(1).float())
                assert torch.equal(result.view(torch.uint8), codes.view(torch.uint8))
                assert torch.equal(_unpack(words), exponents)
                # FP32 addition order changes a few BF16 rounding decisions.
                # Keep the independent, unsplit DeepGEMM comparison as well.
                expected = grouped_fp8_mm(*sample, torch.empty_like(projected), None)
                codes, exponents = _quantize_group32(expected.flatten(1).float())
                got = _dequantize(result, _unpack(words))
                ref = _dequantize(codes, exponents)
                assert (got - ref).norm() < 0.003 * ref.norm()
        larger = args(sizes[-1] + 1)
        out = grouped_fp8_projection(*larger, None)
        assert not split_mxfp8.supports_split_projection(*larger, out, None)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = grouped_fp8_projection_quantize_fp8(*samples[1])
        samples[1][0].view(torch.uint8).zero_()
        graph.replay()
        assert not actual[0].float().any()
        assert (_unpack(actual[1]) == 105).all()
        assert actual[1].stride() == (1, 8)
    finally:
        pdl_enabled(previous)


_FUSED_OUTPUT_WARMUP_SCRIPT = """
import sys
from pathlib import Path

import torch
from tokenspeed_kernel.ops.gemm import (
    plan_grouped_fp8_output_projection,
    prepare_fp8_projection,
    prepare_grouped_fp8_projection,
    warmup_grouped_fp8_output_projection,
)

cache, warmed = Path(sys.argv[1]), int(sys.argv[2])
groups, rank, width, hidden = 8, 1024, 4096, 5120
grouped = torch.zeros(groups * rank, width, device="cuda", dtype=torch.float8_e4m3fn)
grouped_scales = prepare_grouped_fp8_projection(
    grouped,
    torch.full((groups * rank, width // 32), 127, device="cuda", dtype=torch.uint8),
    groups,
)
grouped = grouped.view(groups, rank, width)
weight = torch.zeros(hidden, groups * rank, device="cuda", dtype=torch.float8_e4m3fn)
weight_scales = prepare_fp8_projection(
    weight,
    torch.full((hidden, groups * rank // 32), 127, device="cuda", dtype=torch.uint8),
)
plan = plan_grouped_fp8_output_projection(grouped, weight)
warmup_grouped_fp8_output_projection(
    grouped, grouped_scales, weight, weight_scales, warmed, plan=plan
)
compiled = sorted(str(path) for path in cache.rglob("*"))
assert compiled, "fused output projection warmup compiled nothing"
words = width // 128
for tokens in (1, 17, 256, 512, 1024, 1152, 1280, 1536, 1792, 2048):
    x = torch.zeros((tokens, groups, width), device="cuda", dtype=torch.float8_e4m3fn)
    aligned = (tokens + 3) // 4 * 4
    storage = torch.full(
        (groups * words * aligned,), 0x7F7F7F7F, device="cuda", dtype=torch.int32
    )
    x_scales = storage.as_strided((tokens, groups, words), (1, words * aligned, aligned))
    plan.kernel(x, x_scales, grouped, grouped_scales, weight, weight_scales)
torch.cuda.synchronize()
new = sorted(set(str(path) for path in cache.rglob("*")) - set(compiled))
assert not new, f"serving-size fused output launches compiled {new}"
print("no fused output compilation after warmup")
"""


@pytest.mark.parametrize("tokens", [0, 1, 64, 256, 1024, 1152, 1280, 1536, 2048])
@requires_fp8_projection
def test_fused_grouped_output_projection_matches_separate(tokens):
    """Verify fused V4.1 output projection matches separate wo_a and wo_b."""
    if not has_v41f_wv_o_proj():
        pytest.skip("requires deep_gemm._C.experimental.v41f_wv_o_proj")
    max_rows = GROUPED_FP8_OUTPUT_PROJECTION_MAX_TOKENS
    assert grouped_fp8_output_projection_eligible_rows(tokens) == (
        0 < tokens <= max_rows
    )
    assert not grouped_fp8_output_projection_eligible_rows(max_rows + 1)

    input_dim, hidden = HEADS_PER_GROUP * 512, 5120
    wo_a, wo_a_raw = _weights(GROUPS, OUTPUT_DIM, input_dim)
    wo_a_scales = prepare_grouped_fp8_projection(wo_a, wo_a_raw, GROUPS)
    grouped = wo_a.view(GROUPS, OUTPUT_DIM, input_dim)
    wo_b, wo_b_raw = _weights(1, hidden, GROUPS * OUTPUT_DIM)
    wo_b_scales = prepare_fp8_projection(wo_b, wo_b_raw)
    plan = plan_grouped_fp8_output_projection(grouped, wo_b)

    values, positions, cache = _inputs(tokens)
    codes, scales = rope_quantize_fp8_grouped(values, positions, cache, GROUPS)
    inter_codes, inter_scales = grouped_fp8_projection_quantize_fp8(
        codes, scales, grouped, wo_a_scales
    )
    expected = fp8_projection(inter_codes, inter_scales, wo_b, wo_b_scales, None)
    # rope_quantize_fp8_grouped returns a transposed view; materialize
    # contiguous [tokens, groups, width] codes to match _project_fp8.
    fused_codes = codes.contiguous()
    if tokens > 0:
        assert grouped_fp8_output_projection_eligible(fused_codes, scales)
    actual = plan.kernel(fused_codes, scales, grouped, wo_a_scales, wo_b, wo_b_scales)
    assert actual.shape == (tokens, hidden)
    assert actual.dtype == torch.bfloat16
    if tokens > 0:
        # Both paths compute the same quantized reduction; different FP32
        # accumulation orders can flip occasional intermediate FP8 roundings.
        diff_norm = (actual.float() - expected.float()).norm()
        ref_norm = expected.float().norm()
        assert diff_norm <= 0.003 * ref_norm + 1e-5

    if tokens == 1152:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            warmed = plan.kernel(
                fused_codes, scales, grouped, wo_a_scales, wo_b, wo_b_scales
            )
        stream.synchronize()
        torch.testing.assert_close(warmed, actual, rtol=0, atol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                graphed = plan.kernel(
                    fused_codes, scales, grouped, wo_a_scales, wo_b, wo_b_scales
                )
            graphed.zero_()
            graph.replay()
        stream.synchronize()
        torch.testing.assert_close(graphed, actual, rtol=0, atol=0)


@requires_fp8_projection
def test_fused_grouped_output_projection_layout_and_capture_guards():
    """Verify layout validation and uncaptured-stream capture guard raise."""
    if not has_v41f_wv_o_proj():
        pytest.skip("requires deep_gemm._C.experimental.v41f_wv_o_proj")
    input_dim, hidden = HEADS_PER_GROUP * 512, 5120
    wo_a, wo_a_raw = _weights(GROUPS, OUTPUT_DIM, input_dim)
    wo_a_scales = prepare_grouped_fp8_projection(wo_a, wo_a_raw, GROUPS)
    grouped = wo_a.view(GROUPS, OUTPUT_DIM, input_dim)
    wo_b, wo_b_raw = _weights(1, hidden, GROUPS * OUTPUT_DIM)
    wo_b_scales = prepare_fp8_projection(wo_b, wo_b_raw)
    plan = plan_grouped_fp8_output_projection(grouped, wo_b)

    # Non-contiguous [tokens, groups, width] input must raise ValueError.
    values, positions, cache = _inputs(8)
    noncontig_codes, scales = rope_quantize_fp8_grouped(
        values, positions, cache, GROUPS
    )
    assert not noncontig_codes.is_contiguous()
    assert not grouped_fp8_output_projection_eligible(noncontig_codes, scales)
    with pytest.raises(ValueError, match="contiguous"):
        plan.kernel(noncontig_codes, scales, grouped, wo_a_scales, wo_b, wo_b_scales)

    # Row counts above GROUPED_FP8_OUTPUT_PROJECTION_MAX_TOKENS must raise.
    over = GROUPED_FP8_OUTPUT_PROJECTION_MAX_TOKENS + 4
    over_codes = torch.zeros(
        (over, GROUPS, input_dim), dtype=torch.float8_e4m3fn, device="cuda"
    )
    words = input_dim // 128
    over_storage = torch.full(
        (GROUPS * words * over,), 0x7F7F7F7F, dtype=torch.int32, device="cuda"
    )
    over_scales = over_storage.as_strided(
        (over, GROUPS, words), (1, words * over, over)
    )
    assert not grouped_fp8_output_projection_eligible(over_codes, over_scales)
    with pytest.raises(ValueError, match="contiguous"):
        plan.kernel(over_codes, over_scales, grouped, wo_a_scales, wo_b, wo_b_scales)

    # Capturing an unwarmed bucket on a fresh stream must raise RuntimeError.
    fresh_stream = torch.cuda.Stream()
    fresh_stream.wait_stream(torch.cuda.current_stream())
    contig_codes = noncontig_codes.contiguous()
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="uncaptured launch"):
        with torch.cuda.stream(fresh_stream):
            with torch.cuda.graph(graph, stream=fresh_stream):
                plan.kernel(
                    contig_codes, scales, grouped, wo_a_scales, wo_b, wo_b_scales
                )


@requires_fp8_projection
def test_warmup_grouped_fp8_output_projection_leaves_nothing_to_compile(tmp_path):
    """Verify fused output projection warmup avoids serving-time JIT."""
    if not has_v41f_wv_o_proj():
        pytest.skip("requires deep_gemm._C.experimental.v41f_wv_o_proj")
    env = {**os.environ, "DG_JIT_CACHE_DIR": str(tmp_path / "jit")}
    python_path = [str(Path(__file__).resolve().parents[3] / "python")]
    if env.get("PYTHONPATH"):
        python_path.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(python_path)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _FUSED_OUTPUT_WARMUP_SCRIPT,
            str(tmp_path / "jit"),
            "2048",
        ],
        env=env,
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stdout + result.stderr
