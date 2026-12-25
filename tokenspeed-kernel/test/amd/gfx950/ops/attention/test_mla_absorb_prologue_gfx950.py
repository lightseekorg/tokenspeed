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

"""``mla_absorb_prologue``: the query absorption, RoPE and latent write (one
launch for decode rounds, the per-head GEMM beside the prologue's launch for
prefill chunks), against ``bmm`` then ``apply_rope_mla_set_kv_buffer_triton``
at GLM-5.3's shapes."""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("the absorbing MLA write is gfx950's", allow_module_level=True)

from tokenspeed_kernel.ops.attention.mla import (  # noqa: E402
    mla_absorb_prologue,
    mla_absorb_prologue_folds,
)
from tokenspeed_kernel.ops.attention.mla._triton.absorb_prologue import (  # noqa: E402
    _mla_absorb_rope_set_kv_buffer_kernel,
)
from tokenspeed_kernel.ops.embedding import FusedMLASetKVBufferArg  # noqa: E402
from tokenspeed_kernel.ops.embedding.triton import (  # noqa: E402
    _mla_rope_set_kv_buffer_kernel,
    apply_rope_mla_set_kv_buffer_triton,
    mla_rope_set_kv_buffer_args,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.heads import (  # noqa: E402
    gluon_bmm_a16w16_heads_gfx950,
)

_RANK = 512
_ROPE = 64
_NOPE = 192
_PAGES = 256
_PAGE = 64


def _case(tokens: int, heads: int, *, k_major: bool, seed: int, rotary: bool = True):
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
    # NoPE (GLM-5.3): no rotation; past 1024 rows the GEMM then also writes
    # the RoPE channels and the latent rows.
    cos_sin = cos_sin if rotary else None
    positions = torch.randint(0, 4096, (tokens,), device=device, generator=generator)
    slots = torch.randperm(_PAGES * _PAGE, device=device, generator=generator)[:tokens]
    return q_nope, q_pe, w_kc, latent, cos_sin, positions, slots


def _folds(q_nope, w_kc, *, rotary: bool = True) -> bool:
    return mla_absorb_prologue_folds(
        q_nope, w_kc, rotary=rotary, solution=None, override=None
    )


def _absorb(launch, q_nope, w_kc, out) -> None:
    mla_absorb_prologue(launch, q_nope, w_kc, out, solution=None, override=None)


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
    _absorb(launch, q_nope, w_kc, query[..., :_RANK])
    return query, kv_buffer


_FP8, _BF16 = torch.float8_e4m3fn, torch.bfloat16


def _absorb_case(tokens, heads, k_major, dtype, rotary):
    dtype_id = "dtype0" if dtype == _FP8 else "dtype1"
    return pytest.param(
        tokens,
        heads,
        k_major,
        dtype,
        rotary,
        id=f"{tokens}-{heads}-{k_major}-{dtype_id}-{rotary}",
    )


# Past 8192 token-heads (600 rows of 16 heads, prefill chunks) the per-head
# GEMM absorbs a K-major w_kc; up to 1024 rows the one launch takes the rest,
# and prefill chunks past 1024 rows absorb a K-major w_kc only. Where the path
# changes (600 rows of 16 heads, 1024 rows of 8 at and of 16 past 8192
# token-heads, 1025 rows) every head count, w_kc layout, cache dtype and RoPE
# mode runs crossed. The one launch's 32-row tile tails (1, 13 and 100 rows)
# and one whole tile each run a quarter of those 16 combinations, together all
# of them; a long prefill chunk runs each head count, dtype and RoPE mode.
_ABSORB_CASES = [
    _absorb_case(1, 8, True, _FP8, True),
    _absorb_case(1, 8, False, _BF16, False),
    _absorb_case(1, 16, True, _BF16, False),
    _absorb_case(1, 16, False, _FP8, True),
    _absorb_case(13, 8, True, _FP8, False),
    _absorb_case(13, 8, False, _BF16, True),
    _absorb_case(13, 16, True, _BF16, True),
    _absorb_case(13, 16, False, _FP8, False),
    _absorb_case(32, 8, True, _BF16, False),
    _absorb_case(32, 8, False, _FP8, True),
    _absorb_case(32, 16, True, _FP8, True),
    _absorb_case(32, 16, False, _BF16, False),
    _absorb_case(100, 8, True, _BF16, True),
    _absorb_case(100, 8, False, _FP8, False),
    _absorb_case(100, 16, True, _FP8, False),
    _absorb_case(100, 16, False, _BF16, True),
    *(
        _absorb_case(tokens, heads, k_major, dtype, rotary)
        for tokens, heads, k_major in (
            (600, 16, True),
            (600, 16, False),
            (1024, 8, True),
            (1024, 8, False),
            (1024, 16, True),
            (1024, 16, False),
            (1025, 8, True),
            (1025, 16, True),
        )
        for dtype in (_FP8, _BF16)
        for rotary in (True, False)
    ),
    _absorb_case(4100, 8, True, _FP8, True),
    _absorb_case(4100, 8, True, _BF16, False),
    _absorb_case(4100, 16, True, _FP8, False),
    _absorb_case(4100, 16, True, _BF16, True),
]


@pytest.mark.parametrize("tokens,heads,k_major,dtype,rotary", _ABSORB_CASES)
def test_absorbing_write_matches_bmm_then_prologue(
    tokens: int, heads: int, k_major: bool, dtype: torch.dtype, rotary: bool
) -> None:
    case = _case(
        tokens, heads, k_major=k_major, seed=tokens * 97 + heads, rotary=rotary
    )
    assert _folds(case[0], case[2], rotary=rotary)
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


@pytest.mark.parametrize("dtype", (torch.float8_e4m3fn, torch.bfloat16))
def test_prefill_write_clamps_and_masks_as_the_prologue(dtype) -> None:
    """The NoPE prefill write the per-head GEMM folds in: non-finite and
    out-of-range latents clamp as the prologue's ``sanitize`` does, rows the
    write mask does not own keep their slots, and the bytes are the
    prologue's."""
    tokens, heads = 2050, 16
    q_nope, q_pe, w_kc, latent, _, positions, slots = _case(
        tokens, heads, k_major=True, seed=21, rotary=False
    )
    g = torch.Generator(device="cuda").manual_seed(22)
    latent = latent * 100
    latent[::7, 3] = float("inf")
    latent[1::11, _RANK + 5] = float("-inf")
    latent[2::13, 100] = float("nan")
    owned = torch.rand(tokens, device="cuda", generator=g) < 0.8
    runs = []
    for fused in (True, False):
        kv_buffer = torch.full(
            (_PAGES, _PAGE, _RANK + _ROPE), 3.0, device="cuda", dtype=dtype
        )
        query = torch.empty((tokens, heads, _RANK + _ROPE), device="cuda", dtype=dtype)
        absorbed = torch.empty(
            (tokens, heads, _RANK), device="cuda", dtype=torch.bfloat16
        )
        if not fused:
            torch.bmm(q_nope.transpose(0, 1), w_kc, out=absorbed.transpose(0, 1))
        arg = FusedMLASetKVBufferArg(
            k_nope=latent.unsqueeze(1)[..., :_RANK],
            kv_buffer=kv_buffer,
            cache_loc=slots,
            q_nope=None if fused else absorbed,
            sanitize=True,
            write_mask=owned,
        )
        if fused:
            launch = mla_rope_set_kv_buffer_args(
                positions,
                q_pe,
                latent.unsqueeze(1)[..., _RANK:],
                None,
                False,
                arg,
                q_rope_out=query[..., _RANK:],
            )
            _absorb(launch, q_nope, w_kc, query[..., :_RANK])
        else:
            apply_rope_mla_set_kv_buffer_triton(
                positions,
                q_pe,
                latent.unsqueeze(1)[..., _RANK:],
                None,
                False,
                arg,
                q_rope_out=query,
            )
        runs.append((query, kv_buffer))
    (query, kv_buffer), (expected_query, expected_kv) = runs
    assert torch.equal(kv_buffer.view(torch.uint8), expected_kv.view(torch.uint8))
    rows = kv_buffer.view(-1, _RANK + _ROPE)[slots]
    assert bool(rows[~owned].float().eq(3.0).all())
    assert bool(rows[owned].float().isfinite().all())
    assert torch.equal(
        query[..., _RANK:].view(torch.uint8),
        expected_query[..., _RANK:].view(torch.uint8),
    )


def test_absorb_fold_refuses_what_the_launch_cannot_take() -> None:
    case = _case(4, 8, k_major=True, seed=0)
    q_nope, w_kc = case[0], case[2]
    assert _folds(q_nope, w_kc)
    # More rows than a decode round's absorb in the per-head GEMM, which takes
    # a K-major w_kc of a measured shape and 16-byte aligned rows only.
    assert _folds(
        torch.zeros((1024, 8, _NOPE), device="cuda", dtype=torch.bfloat16), w_kc
    )
    many = torch.zeros((1025, 8, _NOPE), device="cuda", dtype=torch.bfloat16)
    assert _folds(many, w_kc)
    n_major = _case(4, 8, k_major=False, seed=0)[2]
    assert _folds(q_nope, n_major)
    assert not _folds(many, n_major)
    wide = torch.zeros((1025, 8, _NOPE + 4), device="cuda", dtype=torch.bfloat16)
    assert not _folds(wide[..., :_NOPE], w_kc)
    narrow_k = torch.zeros((1025, 8, 128), device="cuda", dtype=torch.bfloat16)
    narrow_w = torch.zeros((8, 512, 128), device="cuda", dtype=torch.bfloat16)
    assert not _folds(narrow_k, narrow_w.transpose(1, 2))
    # A K the MFMA chain does not split into two powers of two.
    odd = torch.zeros((4, 8, 160), device="cuda", dtype=torch.bfloat16)
    odd_w = torch.zeros((8, 160, _RANK), device="cuda", dtype=torch.bfloat16)
    assert not _folds(odd, odd_w)
    # FP32 rows.
    assert not _folds(q_nope.float(), w_kc.float())


def test_absorbing_write_reuses_its_binary_across_token_counts() -> None:
    _fused(_case(3, 8, k_major=True, seed=1), torch.float8_e4m3fn)
    _fused(_case(16, 8, k_major=True, seed=2), torch.float8_e4m3fn)
    with assert_no_triton_compile(_mla_absorb_rope_set_kv_buffer_kernel):
        for tokens in (1, 5, 32, 48, 100, 512):
            _fused(_case(tokens, 8, k_major=True, seed=tokens), torch.float8_e4m3fn)


def test_absorbing_write_reuses_its_binary_at_any_decode_start() -> None:
    # A mixed round's decode rows start behind its prefill rows, at any token.
    *rows, cos_sin, positions, slots = _case(16, 8, k_major=True, seed=6)
    padded = torch.zeros(positions.numel() + 3, device="cuda", dtype=positions.dtype)
    outputs = []

    def run(start: int) -> None:
        shifted = padded[start : start + positions.numel()]
        shifted.copy_(positions)
        assert shifted.data_ptr() % 16 == 8 * (start % 2)
        outputs.append(_fused((*rows, cos_sin, shifted, slots), _FP8))

    run(0)
    with assert_no_triton_compile(_mla_absorb_rope_set_kv_buffer_kernel):
        for start in (1, 2, 3):
            run(start)
    for output in outputs[1:]:
        for actual, expected in zip(output, outputs[0], strict=True):
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def test_prefill_absorption_reuses_its_binaries_across_token_counts() -> None:
    _fused(_case(1040, 8, k_major=True, seed=3), torch.float8_e4m3fn)
    _fused(_case(2048, 8, k_major=True, seed=4), torch.float8_e4m3fn)
    with assert_no_triton_compile(
        gluon_bmm_a16w16_heads_gfx950, _mla_rope_set_kv_buffer_kernel
    ):
        for tokens in (1025, 1500, 3000, 4097):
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
        _absorb(launch, q_nope, w_kc, query[..., :_RANK])
    assert torch.equal(pool[-2:].view(torch.uint8), near.view(torch.uint8))
    del pool
