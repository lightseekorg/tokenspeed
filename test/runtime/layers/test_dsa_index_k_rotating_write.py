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

"""GLM's rotating index-K write against the indexer steps it replaces.

``DSATokenToKVPool.set_index_k_buffer_and_rotate_query`` takes the pre-norm
keys and pre-RoPE queries ``GlmDsaIndexer.forward_unrotated`` hands it. The
queries it rotates must be the ones ``GlmDsaIndexer.forward`` rotates with
the same RoPE module, and the plane must hold what ``set_index_k_buffer``
writes for ``forward``'s normalized, rotated keys, up to the LayerNorm's
reduction order moving one E4M3 step. ``set_index_k_buffer_rotate_and_quantize_query``
writes the same plane and hands back the rotated query quantized per head
(scale ``max(amax, 1e-10) / 448``) as the Triton ``quantize_fp8`` quantizes
it, the FP8 index query a GLM decode round gives its scorer.
"""

from __future__ import annotations

from test.ci_system.ci_register import register_cuda_ci
from test.runtime.dsa_index_k_test_utils import index_k_pool

import pytest
import torch
from tokenspeed_kernel.ops.kvcache.index_k_scale import index_k_scale_ue8m0
from tokenspeed_kernel.ops.quantization import quantize_fp8

from tokenspeed.runtime.layers.layernorm import LayerNorm
from tokenspeed.runtime.layers.rotary_embedding import get_rope

register_cuda_ci(est_time=5, suite="runtime-1gpu")

if not torch.cuda.is_available():
    pytest.skip("requires a GPU", allow_module_level=True)

HEAD_DIM = 128
HEADS = 32
ROPE_DIM = 64
PAGE = 64


def _modules() -> tuple[LayerNorm, torch.nn.Module]:
    norm = LayerNorm(HEAD_DIM, eps=1e-6).cuda()
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
        norm.bias.normal_(0.0, 0.1)
    # GLM-5.3's indexer RoPE: interleaved pairs, theta 8e6.
    rope = get_rope(
        ROPE_DIM,
        rotary_dim=ROPE_DIM,
        max_position=8192,
        base=8_000_000,
        is_neox_style=False,
    ).cuda()
    return norm, rope


def _pool(slots: int):
    plane = torch.zeros((slots, HEAD_DIM + 4), dtype=torch.uint8, device="cuda")
    pool = index_k_pool(plane, head_dim=HEAD_DIM, page_size=PAGE)
    pool.index_k_format = "fp8_scaled"
    return pool, plane


def _dequantized(plane: torch.Tensor, loc: torch.Tensor) -> torch.Tensor:
    pages = plane.view(-1, PAGE * (HEAD_DIM + 4))
    page, slot = loc // PAGE, loc % PAGE
    codes = pages[:, : PAGE * HEAD_DIM].view(-1, PAGE, HEAD_DIM)[page, slot]
    words = pages[:, PAGE * HEAD_DIM :].contiguous().view(torch.int32)[page, slot]
    if index_k_scale_ue8m0():
        scales = torch.ldexp(
            torch.ones_like(words, dtype=torch.float32), (words & 0xFF) - 127
        )
    else:
        scales = words.view(torch.float32)
    return codes.view(torch.float8_e4m3fn).float() * scales[:, None]


def test_rotating_write_matches_the_indexer_steps() -> None:
    torch.manual_seed(0)
    rows = 75
    norm, rope = _modules()
    # Keys are a row-strided view of the merged [wk; weights_proj] output.
    merged = (torch.randn(rows, HEAD_DIM + HEADS, device="cuda") * 2).to(torch.bfloat16)
    keys = merged[:, :HEAD_DIM]
    query = torch.randn(rows, HEADS, HEAD_DIM, device="cuda").to(torch.bfloat16)
    positions = torch.randint(0, 8192, (rows,), device="cuda")
    loc = torch.randperm(4 * PAGE, device="cuda")[:rows]

    # GlmDsaIndexer.forward's steps, then the plain write.
    normed = norm(keys)
    expected_query = query.clone()
    q_rope, k_rope = rope(
        positions, expected_query[..., :ROPE_DIM], normed[:, None, :ROPE_DIM]
    )
    expected_query[..., :ROPE_DIM] = q_rope
    normed[:, :ROPE_DIM] = k_rope.squeeze(1)
    expected_pool, expected_plane = _pool(4 * PAGE)
    expected_pool.set_index_k_buffer(0, loc, normed, write_mask=None)

    pool, plane = _pool(4 * PAGE)
    rotated = pool.set_index_k_buffer_and_rotate_query(
        0,
        loc,
        keys,
        write_mask=None,
        key_norm=norm,
        rotary=rope.as_rotary(positions),
        query=query,
    )

    assert rotated.data_ptr() == query.data_ptr()
    assert torch.equal(rotated, expected_query)
    actual = _dequantized(plane, loc)
    expected = _dequantized(expected_plane, loc)
    # One E4M3 step at each element's magnitude.
    step = torch.exp2(torch.floor(torch.log2(expected.abs().clamp_min(1e-6))) - 3)
    assert ((actual - expected).abs() <= step * 1.01).all()
    untouched = torch.ones(4 * PAGE, dtype=torch.bool, device="cuda")
    untouched[loc] = False
    rows_view = plane.view(-1, PAGE * (HEAD_DIM + 4))[:, : PAGE * HEAD_DIM]
    assert (rows_view.reshape(-1, HEAD_DIM)[untouched] == 0).all()


def test_rotating_write_refuses_a_bf16_plane() -> None:
    norm, rope = _modules()
    plane = torch.zeros((PAGE, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    pool = index_k_pool(plane, head_dim=HEAD_DIM, page_size=PAGE)
    pool.index_k_format = "bf16"
    positions = torch.zeros(1, dtype=torch.int64, device="cuda")
    with pytest.raises(ValueError, match="fp8_scaled plane"):
        pool.set_index_k_buffer_and_rotate_query(
            0,
            torch.zeros(1, dtype=torch.int64, device="cuda"),
            torch.zeros(1, HEAD_DIM, dtype=torch.bfloat16, device="cuda"),
            write_mask=None,
            key_norm=norm,
            rotary=rope.as_rotary(positions),
            query=torch.zeros(1, HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda"),
        )


def test_quantizing_write_matches_the_rotating_write_and_quantizes_its_query() -> None:
    torch.manual_seed(1)
    rows = 33
    norm, rope = _modules()
    merged = (torch.randn(rows, HEAD_DIM + HEADS, device="cuda") * 2).to(torch.bfloat16)
    keys = merged[:, :HEAD_DIM]
    query = torch.randn(rows, HEADS, HEAD_DIM, device="cuda").to(torch.bfloat16)
    query[5, 9].zero_()
    positions = torch.randint(0, 8192, (rows,), device="cuda")
    loc = torch.randperm(2 * PAGE, device="cuda")[:rows]

    rotating_pool, rotating_plane = _pool(2 * PAGE)
    rotated = rotating_pool.set_index_k_buffer_and_rotate_query(
        0,
        loc,
        keys,
        write_mask=None,
        key_norm=norm,
        rotary=rope.as_rotary(positions),
        query=query.clone(),
    )
    pool, plane = _pool(2 * PAGE)
    pre_rope = query.clone()
    codes, scales = pool.set_index_k_buffer_rotate_and_quantize_query(
        0,
        loc,
        keys,
        write_mask=None,
        key_norm=norm,
        rotary=rope.as_rotary(positions),
        query=query,
    )

    assert torch.equal(plane, rotating_plane)
    assert torch.equal(query, pre_rope)
    # The Triton quantize_fp8 takes its division path for these rows (gfx950
    # switches to a reciprocal from 8192 groups). Not torch's division: Triton's
    # FP32 division is correctly rounded on AMD only.
    expected_codes, expected_scales = quantize_fp8(
        rotated.reshape(rows, HEADS * HEAD_DIM),
        granularity="token_group",
        group_size=HEAD_DIM,
        solution="triton",
    )
    assert scales.shape == (rows, HEADS) and scales.dtype == torch.float32
    assert torch.equal(scales, expected_scales)
    assert torch.equal(
        codes.view(torch.uint8),
        expected_codes.view(rows, HEADS, HEAD_DIM).view(torch.uint8),
    )
    # The zero head takes the 1e-10 amax floor: zero codes, not NaNs.
    assert scales[5, 9] > 0 and (codes[5, 9].float() == 0).all()
