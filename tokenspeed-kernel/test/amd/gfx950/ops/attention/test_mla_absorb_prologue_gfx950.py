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

"""``mla_absorb_rope_set_kv_buffer``: the decode query absorption, RoPE and
latent write in one launch, against ``bmm`` then
``apply_rope_mla_set_kv_buffer_triton`` at GLM-5.3's shapes."""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("the absorbing MLA write is gfx950's", allow_module_level=True)

from tokenspeed_kernel.ops.attention.dsv41.triton import (  # noqa: E402
    _mla_absorb_rope_set_kv_buffer_kernel,
    mla_absorb_prologue_folds,
    mla_absorb_rope_set_kv_buffer,
)
from tokenspeed_kernel.ops.embedding import FusedMLASetKVBufferArg  # noqa: E402
from tokenspeed_kernel.ops.embedding.triton import (  # noqa: E402
    apply_rope_mla_set_kv_buffer_triton,
    mla_rope_set_kv_buffer_args,
)

_RANK = 512
_ROPE = 64
_NOPE = 192
_PAGES = 256
_PAGE = 64


def _case(tokens: int, heads: int, *, k_major: bool, seed: int):
    device = "cuda"
    generator = torch.Generator(device=device).manual_seed(seed)
    # The q_b projection's rows: per head the NoPE part, then the RoPE part.
    q = torch.randn(
        (tokens, heads * (_NOPE + _ROPE)), device=device, generator=generator
    ).to(torch.bfloat16)
    q_nope, q_pe = q.view(tokens, heads, -1).split([_NOPE, _ROPE], dim=-1)
    weight = (
        torch.randn((heads, _NOPE, _RANK), device=device, generator=generator) * 0.05
    ).to(torch.bfloat16)
    # Both w_kc layouts the absorbed weights take.
    w_kc = weight.transpose(1, 2).contiguous().transpose(1, 2) if k_major else weight
    latent = torch.randn(
        (tokens, _RANK + _ROPE), device=device, generator=generator
    ).to(torch.bfloat16)
    cos_sin = torch.randn((4096, _ROPE), device=device, generator=generator)
    positions = torch.randint(0, 4096, (tokens,), device=device, generator=generator)
    slots = torch.randperm(_PAGES * _PAGE, device=device, generator=generator)[:tokens]
    return q_nope, q_pe, w_kc, latent, cos_sin, positions, slots


def _write_arg(latent, kv_buffer, slots, q_nope):
    return FusedMLASetKVBufferArg(
        k_nope=latent.unsqueeze(1)[..., :_RANK],
        kv_buffer=kv_buffer,
        cache_loc=slots,
        q_nope=q_nope,
        sanitize=False,
        write_mask=None,
    )


def _separate(case, dtype):
    q_nope, q_pe, w_kc, latent, cos_sin, positions, slots = case
    tokens, heads = q_nope.shape[:2]
    absorbed = torch.empty(
        (tokens, heads, _RANK + _ROPE), device="cuda", dtype=torch.bfloat16
    )
    torch.bmm(q_nope.transpose(0, 1), w_kc, out=absorbed[..., :_RANK].transpose(0, 1))
    kv_buffer = torch.zeros((_PAGES, _PAGE, _RANK + _ROPE), device="cuda", dtype=dtype)
    query = torch.empty((tokens, heads, _RANK + _ROPE), device="cuda", dtype=dtype)
    apply_rope_mla_set_kv_buffer_triton(
        positions,
        q_pe,
        latent.unsqueeze(1)[..., _RANK:],
        cos_sin,
        False,
        _write_arg(latent, kv_buffer, slots, absorbed[..., :_RANK]),
        q_rope_out=query,
    )
    return query, kv_buffer


def _fused(case, dtype):
    q_nope, q_pe, w_kc, latent, cos_sin, positions, slots = case
    tokens, heads = q_nope.shape[:2]
    kv_buffer = torch.zeros((_PAGES, _PAGE, _RANK + _ROPE), device="cuda", dtype=dtype)
    query = torch.empty((tokens, heads, _RANK + _ROPE), device="cuda", dtype=dtype)
    launch = mla_rope_set_kv_buffer_args(
        positions,
        q_pe,
        latent.unsqueeze(1)[..., _RANK:],
        cos_sin,
        False,
        _write_arg(latent, kv_buffer, slots, None),
        q_rope_out=query[..., _RANK:],
    )
    mla_absorb_rope_set_kv_buffer(launch, q_nope, w_kc, query[..., :_RANK])
    return query, kv_buffer


@pytest.mark.parametrize("dtype", (torch.float8_e4m3fn, torch.bfloat16))
@pytest.mark.parametrize("k_major", (True, False))
@pytest.mark.parametrize("heads", (8, 16))
@pytest.mark.parametrize("tokens", (1, 4, 13, 32, 64, 100, 1024))
def test_absorbing_write_matches_bmm_then_prologue(
    tokens: int, heads: int, k_major: bool, dtype: torch.dtype
) -> None:
    case = _case(tokens, heads, k_major=k_major, seed=tokens * 97 + heads)
    assert mla_absorb_prologue_folds(case[0], case[2])
    query, kv_buffer = _fused(case, dtype)
    expected_query, expected_kv = _separate(case, dtype)

    # The latent rows and the query's RoPE part are the prologue's bytes.
    assert torch.equal(kv_buffer.view(torch.uint8), expected_kv.view(torch.uint8))
    assert torch.equal(
        query[..., _RANK:].view(torch.uint8),
        expected_query[..., _RANK:].view(torch.uint8),
    )
    # The absorbed part sums over K in order: within a BF16 step of the
    # library GEMM before the FP8 store rounds both alike.
    torch.testing.assert_close(
        query[..., :_RANK].float(),
        expected_query[..., :_RANK].float(),
        rtol=2**-7 if dtype == torch.bfloat16 else 2**-3,
        atol=2**-10,
    )


def test_absorb_fold_refuses_what_the_launch_cannot_take() -> None:
    case = _case(4, 8, k_major=True, seed=0)
    q_nope, w_kc = case[0], case[2]
    assert mla_absorb_prologue_folds(q_nope, w_kc)
    # More rows than a decode round's: past 1024 the bmm is faster.
    assert mla_absorb_prologue_folds(
        torch.zeros((1024, 8, _NOPE), device="cuda", dtype=torch.bfloat16), w_kc
    )
    many = torch.zeros((1025, 8, _NOPE), device="cuda", dtype=torch.bfloat16)
    assert not mla_absorb_prologue_folds(many, w_kc)
    # A K the MFMA chain does not split into two powers of two.
    odd = torch.zeros((4, 8, 160), device="cuda", dtype=torch.bfloat16)
    odd_w = torch.zeros((8, 160, _RANK), device="cuda", dtype=torch.bfloat16)
    assert not mla_absorb_prologue_folds(odd, odd_w)
    # FP32 rows.
    assert not mla_absorb_prologue_folds(q_nope.float(), w_kc.float())


def test_absorbing_write_reuses_its_binary_across_token_counts() -> None:
    _fused(_case(3, 8, k_major=True, seed=1), torch.float8_e4m3fn)
    _fused(_case(16, 8, k_major=True, seed=2), torch.float8_e4m3fn)
    with assert_no_triton_compile(_mla_absorb_rope_set_kv_buffer_kernel):
        for tokens in (1, 5, 32, 48, 100, 512):
            _fused(_case(tokens, 8, k_major=True, seed=tokens), torch.float8_e4m3fn)


def test_absorbing_write_reaches_the_far_end_of_a_large_pool() -> None:
    # A TP8 GLM-5.3 layer holds 4.1M latent rows (2.36 GB): rows past 2**31
    # bytes must land where the same rows of a small pool do. Only the last
    # pages are written, so the pool is never initialized.
    tokens, heads = 8, 8
    case = _case(tokens, heads, k_major=True, seed=5)
    q_nope, q_pe, w_kc, latent, cos_sin, positions, slots = case
    far_pages = -(-(2**31) // (_PAGE * (_RANK + _ROPE))) + 2
    pool = torch.empty(
        (far_pages, _PAGE, _RANK + _ROPE), device="cuda", dtype=torch.float8_e4m3fn
    )
    near = torch.zeros(
        (2, _PAGE, _RANK + _ROPE), device="cuda", dtype=torch.float8_e4m3fn
    )
    near_slots = torch.arange(tokens, device="cuda") * 13 % (2 * _PAGE)
    far_slots = near_slots + (far_pages - 2) * _PAGE
    pool[-2:] = 0
    assert (far_pages - 2) * _PAGE * (_RANK + _ROPE) >= 2**31
    for kv_buffer, write_slots in ((near, near_slots), (pool, far_slots)):
        query = torch.empty(
            (tokens, heads, _RANK + _ROPE), device="cuda", dtype=torch.float8_e4m3fn
        )
        launch = mla_rope_set_kv_buffer_args(
            positions,
            q_pe,
            latent.unsqueeze(1)[..., _RANK:],
            cos_sin,
            False,
            _write_arg(latent, kv_buffer, write_slots, None),
            q_rope_out=query[..., _RANK:],
        )
        mla_absorb_rope_set_kv_buffer(launch, q_nope, w_kc, query[..., :_RANK])
    assert torch.equal(pool[-2:].view(torch.uint8), near.view(torch.uint8))
    del pool
