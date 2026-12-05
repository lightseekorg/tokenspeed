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

"""The GLM-DSA index-K write with the key LayerNorm and RoPE in one launch.

``index_k_layernorm_rope_fp8_scatter`` replaces the key LayerNorm, the
key/query RoPE launch and the quantize + scatter launches of a GLM indexer
layer. Its query rotation is ``apply_rope``'s, bit for bit; with an identity
rotation its plane bytes are ``index_k_layernorm_fp8_scatter``'s; with a real
rotation its keys dequantize to the FP32 reference within one E4M3 step.
Inputs are the row-strided views of GLM's merged [wk; weights_proj] output.
``index_k_layernorm_rope_fp8_scatter_and_quantize_query`` writes the same
plane and hands back the rotated query quantized as ``quantize_fp8``'s
token-group-128 division path quantizes it, one row independent of the next.
"""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.embedding.triton import apply_rope_triton
from tokenspeed_kernel.ops.kvcache import triton as kvcache_triton
from tokenspeed_kernel.ops.kvcache.index_k_scale import index_k_scale_ue8m0
from tokenspeed_kernel.ops.quantization.triton import _fp8_token_group_quantize_kernel
from utils import assert_no_triton_compile

if not torch.cuda.is_available():
    pytest.skip("requires a GPU", allow_module_level=True)

PAGE = 64
DIM = 128
HEADS = 32
ROT = 64
ROW_BYTES = DIM + 4
PAGE_BYTES = PAGE * ROW_BYTES
EPS = 1e-6


def _inputs(rows: int, *, seed: int, identity: bool = False):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    # GLM's merged [wk; weights_proj] output: keys are a row-strided view.
    merged = torch.randn((rows, DIM + HEADS), device="cuda", generator=generator).to(
        torch.bfloat16
    )
    keys = merged[:, :DIM] * 3 + 0.5
    keys = merged[:, :DIM].copy_(keys)
    query = torch.randn((rows, HEADS, DIM), device="cuda", generator=generator).to(
        torch.bfloat16
    )
    weight = torch.rand(DIM, device="cuda", generator=generator) + 0.5
    bias = torch.randn(DIM, device="cuda", generator=generator) * 0.1
    positions = torch.randint(
        0, 4000, (rows,), device="cuda", generator=generator, dtype=torch.int64
    )
    angles = torch.rand((4096, ROT // 2), device="cuda", generator=generator) * 6.3
    if identity:
        angles.zero_()
    # A YaRN-style magnitude scale rides the cache, as DeepSeek's does.
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1) * 1.07
    if identity:
        cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1)
    return keys, query, weight, bias, positions, cos_sin


def _plane(pages: int) -> torch.Tensor:
    # Page-planar with a padded page stride; padding must stay untouched.
    backing = torch.full(
        (pages, PAGE_BYTES + 64), 0xA5, device="cuda", dtype=torch.uint8
    )
    return backing


def _write(
    backing, keys, query, weight, bias, positions, cos_sin, loc, *, neox, mask=None
):
    out = torch.empty_like(query)
    returned = kvcache_triton.index_k_layernorm_rope_fp8_scatter(
        backing[:, :PAGE_BYTES],
        keys,
        weight,
        bias,
        loc,
        eps=EPS,
        page_size=PAGE,
        group_size=DIM,
        write_mask=mask,
        positions=positions,
        cos_sin_cache=cos_sin,
        is_neox=neox,
        query=query,
        query_out=out,
    )
    assert returned is out
    return out


@pytest.mark.parametrize("neox", [False, True])
def test_query_rotation_is_apply_rope(neox: bool) -> None:
    keys, query, weight, bias, positions, cos_sin = _inputs(37, seed=1)
    loc = torch.randperm(3 * PAGE, device="cuda")[:37]
    rotated = _write(
        _plane(3), keys, query, weight, bias, positions, cos_sin, loc, neox=neox
    )

    reference = query.clone()
    dummy_k = torch.zeros((37, DIM), device="cuda", dtype=torch.bfloat16)
    apply_rope_triton(
        positions,
        reference.view(37, HEADS * DIM),
        dummy_k,
        DIM,
        cos_sin,
        neox,
        rotary_dim=ROT,
    )
    assert torch.equal(rotated[..., :ROT], reference[..., :ROT])


def test_identity_rotation_writes_the_layernorm_plane() -> None:
    keys, query, weight, bias, positions, cos_sin = _inputs(150, seed=2, identity=True)
    loc = torch.randperm(4 * PAGE, device="cuda")[:150]
    fused = _plane(4)
    _write(fused, keys, query, weight, bias, positions, cos_sin, loc, neox=False)
    expected = _plane(4)
    kvcache_triton.index_k_layernorm_fp8_scatter(
        expected[:, :PAGE_BYTES],
        keys,
        weight,
        bias,
        loc,
        eps=EPS,
        page_size=PAGE,
        group_size=DIM,
        write_mask=None,
    )
    assert torch.equal(fused, expected)


@pytest.mark.parametrize("neox", [False, True])
def test_rotated_keys_match_the_fp32_reference(neox: bool) -> None:
    rows = 90
    keys, query, weight, bias, positions, cos_sin = _inputs(rows, seed=3)
    loc = torch.randperm(2 * PAGE, device="cuda")[:rows]
    backing = _plane(2)
    _write(backing, keys, query, weight, bias, positions, cos_sin, loc, neox=neox)

    normed = (
        torch.nn.functional.layer_norm(keys.float(), (DIM,), weight, bias, EPS)
        .to(torch.bfloat16)
        .float()
    )
    cos, sin = cos_sin[positions].chunk(2, dim=-1)
    rot = normed[:, :ROT]
    if neox:
        x1, x2 = rot.chunk(2, dim=-1)
        rot = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    else:
        x1, x2 = rot[:, 0::2], rot[:, 1::2]
        rot = torch.stack((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
        rot = rot.flatten(1)
    expected = torch.cat((rot, normed[:, ROT:]), dim=-1).to(torch.bfloat16).float()

    pages = backing[:, :PAGE_BYTES]
    page, slot = loc // PAGE, loc % PAGE
    codes = pages[:, : PAGE * DIM].view(-1, PAGE, DIM)[page, slot]
    words = pages[:, PAGE * DIM :].contiguous().view(torch.int32).view(-1, PAGE)
    words = words[page, slot]
    if index_k_scale_ue8m0():
        scales = torch.ldexp(
            torch.ones_like(words, dtype=torch.float32), (words & 0xFF) - 127
        )
    else:
        scales = words.view(torch.float32)
    actual = codes.view(torch.float8_e4m3fn).float() * scales[:, None]
    # LayerNorm reduction order may move a bf16 rounding by one step, and an
    # E4M3 code by one step with it.
    step = scales[:, None] * torch.exp2(
        torch.floor(torch.log2((expected / scales[:, None]).abs().clamp_min(2.0**-6)))
        - 3
    )
    assert ((actual - expected).abs() <= step * 1.01 + 1e-30).all()
    # Padding between pages is untouched.
    assert (backing[:, PAGE_BYTES:] == 0xA5).all()


def test_write_mask_keeps_foreign_rows_and_still_rotates_queries() -> None:
    keys, query, weight, bias, positions, cos_sin = _inputs(40, seed=4)
    loc = torch.randperm(PAGE, device="cuda")[:40]
    mask = torch.arange(40, device="cuda") % 3 != 0
    backing = _plane(1)
    rotated = _write(
        backing,
        keys,
        query,
        weight,
        bias,
        positions,
        cos_sin,
        loc,
        neox=False,
        mask=mask,
    )
    unmasked = _plane(1)
    full = _write(
        unmasked, keys, query, weight, bias, positions, cos_sin, loc, neox=False
    )
    assert torch.equal(rotated[..., :ROT], full[..., :ROT])
    rows = backing[:, : PAGE * DIM].view(PAGE, DIM)
    full_rows = unmasked[:, : PAGE * DIM].view(PAGE, DIM)
    kept = loc[mask]
    skipped = loc[~mask]
    assert torch.equal(rows[kept], full_rows[kept])
    assert (rows[skipped] == 0xA5).all()


def test_write_does_not_recompile_across_token_counts() -> None:
    def run(rows: int) -> None:
        keys, query, weight, bias, positions, cos_sin = _inputs(rows, seed=rows)
        loc = torch.randperm(8 * PAGE, device="cuda")[:rows]
        _write(
            _plane(8), keys, query, weight, bias, positions, cos_sin, loc, neox=False
        )

    run(17)
    with assert_no_triton_compile(
        kvcache_triton._index_k_layernorm_rope_fp8_scatter_kernel
    ):
        for rows in (1, 32, 255, 512):
            run(rows)


def _write_and_quantize(
    backing, keys, query, weight, bias, positions, cos_sin, loc, *, neox, mask=None
):
    return kvcache_triton.index_k_layernorm_rope_fp8_scatter_and_quantize_query(
        backing[:, :PAGE_BYTES],
        keys,
        weight,
        bias,
        loc,
        eps=EPS,
        page_size=PAGE,
        group_size=DIM,
        write_mask=mask,
        positions=positions,
        cos_sin_cache=cos_sin,
        is_neox=neox,
        query=query,
    )


def _token_group_quantize(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """quantize_fp8's token-group-128 division path, one head per group."""
    tokens = rows.shape[0]
    flat = rows.reshape(tokens, HEADS * DIM).contiguous()
    codes = torch.empty_like(flat, dtype=torch.float8_e4m3fn)
    scales = torch.empty((tokens, HEADS), device="cuda", dtype=torch.float32)
    _fp8_token_group_quantize_kernel[(tokens * HEADS,)](
        flat,
        codes,
        scales,
        tokens * HEADS,
        DIM,
        1e-10,
        bit8_min=-448.0,
        bit8_max=448.0,
        BLOCK=DIM,
        GROUPS_PER_PROGRAM=1,
        USE_RECIPROCAL=False,
    )
    return codes.view(tokens, HEADS, DIM), scales


@pytest.mark.parametrize("neox", [False, True])
def test_quantized_query_is_the_rotated_query_token_group_quantized(
    neox: bool,
) -> None:
    rows = 45
    keys, query, weight, bias, positions, cos_sin = _inputs(rows, seed=5)
    # Spread the heads' magnitudes over decades, with one all-zero head.
    query = query * torch.exp2(
        torch.randint(-12, 12, (1, HEADS, 1), device="cuda").float()
    ).to(torch.bfloat16)
    query[3, 7].zero_()
    loc = torch.randperm(2 * PAGE, device="cuda")[:rows]
    quantized_plane = _plane(2)
    codes, scales = _write_and_quantize(
        quantized_plane, keys, query, weight, bias, positions, cos_sin, loc, neox=neox
    )
    rotating_plane = _plane(2)
    # The rotating write writes only the rotated lanes of its output.
    rotated = query.clone()
    rotated[..., :ROT] = _write(
        rotating_plane, keys, query, weight, bias, positions, cos_sin, loc, neox=neox
    )[..., :ROT]

    assert torch.equal(quantized_plane, rotating_plane)
    expected_codes, expected_scales = _token_group_quantize(rotated)
    assert codes.dtype == torch.float8_e4m3fn and scales.dtype == torch.float32
    assert scales.shape == (rows, HEADS) and scales.is_contiguous()
    assert torch.equal(codes.view(torch.uint8), expected_codes.view(torch.uint8))
    assert torch.equal(scales, expected_scales)
    # The scale is max(amax, 1e-10) / 448 in FP32; the zero head takes the floor.
    amax = rotated.float().abs().amax(dim=-1)
    floor = float(torch.tensor(1e-10, dtype=torch.float32))
    # Divided, not times a reciprocal (as torch divides by a Python scalar).
    fp8_max = torch.full_like(amax, 448.0)
    assert torch.equal(scales, amax.clamp(min=floor) / fp8_max)
    assert scales[3, 7] == torch.tensor(floor) / torch.tensor(448.0)
    # The query itself is untouched.
    assert not torch.equal(rotated, query)


def test_quantized_query_rows_do_not_depend_on_the_batch() -> None:
    keys, query, weight, bias, positions, cos_sin = _inputs(300, seed=6)
    loc = torch.randperm(5 * PAGE, device="cuda")[:300]
    full_codes, full_scales = _write_and_quantize(
        _plane(5), keys, query, weight, bias, positions, cos_sin, loc, neox=False
    )
    few_codes, few_scales = _write_and_quantize(
        _plane(5),
        keys[:3],
        query[:3],
        weight,
        bias,
        positions[:3],
        cos_sin,
        loc[:3],
        neox=False,
    )
    assert torch.equal(few_codes.view(torch.uint8), full_codes[:3].view(torch.uint8))
    assert torch.equal(few_scales, full_scales[:3])


def test_quantizing_write_does_not_recompile_across_token_counts() -> None:
    def run(rows: int) -> None:
        keys, query, weight, bias, positions, cos_sin = _inputs(rows, seed=rows)
        loc = torch.randperm(8 * PAGE, device="cuda")[:rows]
        _write_and_quantize(
            _plane(8), keys, query, weight, bias, positions, cos_sin, loc, neox=False
        )

    run(17)
    with assert_no_triton_compile(
        kvcache_triton._index_k_layernorm_rope_fp8_scatter_kernel
    ):
        for rows in (1, 32, 255, 512):
            run(rows)


@pytest.mark.parametrize("quantize", [False, True])
def test_far_pages_past_int32_offsets(quantize: bool) -> None:
    """Pages past 2**31 bytes of the plane take the bytes a near plane takes.

    Nothing lands before them, and the returned query is the same.
    """
    rows, pages = 40, 2
    write = _write_and_quantize if quantize else _write
    keys, query, weight, bias, positions, cos_sin = _inputs(rows, seed=9)
    loc = torch.randperm(pages * PAGE, device="cuda")[:rows]
    near = _plane(pages)
    near_query = write(
        near, keys, query, weight, bias, positions, cos_sin, loc, neox=False
    )
    first = 2**31 // (PAGE_BYTES + 64) + 1
    backing = _plane(first + pages)
    far_loc = loc + first * PAGE
    assert int(far_loc.min()) // PAGE * backing.stride(0) > 2**31
    far_query = write(
        backing, keys, query, weight, bias, positions, cos_sin, far_loc, neox=False
    )

    assert torch.equal(backing[first:], near)
    assert (backing[first - 1] == 0xA5).all()  # the page before the written ones
    if quantize:
        for got, expected in zip(far_query, near_query, strict=True):
            assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8))
    else:
        # The rotating write writes only the rotated lanes of its output.
        assert torch.equal(far_query[..., :ROT], near_query[..., :ROT])
