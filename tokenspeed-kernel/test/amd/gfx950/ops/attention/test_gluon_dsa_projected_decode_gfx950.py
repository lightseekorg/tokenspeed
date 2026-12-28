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

"""The projected DSA decode with 8 or 16 heads
of 256 values over a 512-wide latent: the split reduction and ``w_vc`` in
one launch, against the decode then a float projection, and its optional FP8
group outputs against the standalone token-group quantizer."""

from __future__ import annotations

import contextlib
import math

import pytest
import torch
from utils import assert_no_triton_compile, assert_warmup_covers, is_cdna4

if not is_cdna4():
    pytest.skip("the projected DSA decode is gfx950's", allow_module_level=True)

from tokenspeed_kernel.ops.attention.dsa import (  # noqa: E402
    dsa_decode,
    dsa_decode_projected_value,
    dsa_decode_projected_value_supported,
    dsa_prefill,
)
from tokenspeed_kernel.ops.attention.mla import mla_project_value  # noqa: E402
from tokenspeed_kernel.ops.quantization.triton import (  # noqa: E402
    _fp8_token_group_quantize_kernel,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import (  # noqa: E402
    attention as gfx950_dsa,
)

_KV_LORA_RANK = 512
_ROPE = 64
_NOPE = 192
_VALUE = 256
_TOPK = 2048
_SLOTS = 8192


def _supported(tokens: int, heads: int) -> bool:
    return dsa_decode_projected_value_supported(
        tokens=tokens,
        heads=heads,
        topk=_TOPK,
        q_dtype=torch.float8_e4m3fn,
        kv_dtype=torch.float8_e4m3fn,
        kv_lora_rank=_KV_LORA_RANK,
        qk_rope_head_dim=_ROPE,
        value_head_dim=_VALUE,
        q_len_per_req=4,
        gated=False,
    )


def _inputs(tokens: int, heads: int, seed: int, *, dtype=torch.float8_e4m3fn):
    device = "cuda"
    generator = torch.Generator(device=device).manual_seed(seed)
    q = (
        torch.randn(
            (tokens, heads, _KV_LORA_RANK + _ROPE),
            device=device,
            generator=generator,
        )
        * 0.5
    ).to(dtype)
    kv_cache = (
        torch.randn((_SLOTS, _KV_LORA_RANK + _ROPE), device=device, generator=generator)
        * 0.5
    ).to(dtype)
    # Full selections, a short one, a one-tile one and an empty row.
    topk_lens = torch.tensor(
        [(_TOPK, 1500, 33, 0)[row % 4] for row in range(tokens)],
        device=device,
        dtype=torch.int32,
    )
    topk_slots = torch.full((tokens, _TOPK), -1, device=device, dtype=torch.int32)
    for row, length in enumerate(topk_lens.tolist()):
        topk_slots[row, :length] = torch.randperm(
            _SLOTS, device=device, generator=generator
        )[:length].to(torch.int32)
    # The K-major [heads, rank, value] view of a
    # contiguous [heads, value, rank] weight.
    value_weight = (
        (
            torch.randn(
                (heads, _VALUE, _KV_LORA_RANK), device=device, generator=generator
            )
            * 0.05
        )
        .to(torch.bfloat16)
        .transpose(1, 2)
    )
    kwargs = {
        "q": q,
        "kv_cache": kv_cache,
        "topk_slots": topk_slots,
        "topk_lens": topk_lens,
        "max_seqlen_k": _SLOTS,
        "qk_nope_head_dim": _NOPE,
        "kv_lora_rank": _KV_LORA_RANK,
        "qk_rope_head_dim": _ROPE,
        "softmax_scale": 1.0 / math.sqrt(_NOPE + _ROPE),
        "page_size": 64,
        "slot_order": "selection",
    }
    return kwargs, value_weight


def _plan(tokens: int, heads: int):
    return gfx950_dsa._projected_value_plan(
        tokens=tokens,
        heads=heads,
        topk=_TOPK,
        q_dtype=torch.float8_e4m3fn,
        kv_dtype=torch.float8_e4m3fn,
        qk_rope_head_dim=_ROPE,
        value_head_dim=_VALUE,
        kv_lora_rank=_KV_LORA_RANK,
    )


@pytest.mark.parametrize("heads", (8, 16))
@pytest.mark.parametrize("tokens", (1, 4, 8, 24, 32, 48, 64, 128, 256))
def test_projected_decode_matches_split_decode_then_projection(
    tokens: int, heads: int
) -> None:
    assert _supported(tokens, heads)
    kwargs, value_weight = _inputs(tokens, heads, seed=100 * heads + tokens)
    out = torch.full(
        (tokens, heads * _VALUE), float("nan"), device="cuda", dtype=torch.bfloat16
    )
    dsa_decode_projected_value(value_weight=value_weight, gate=None, out=out, **kwargs)

    # The same core over the same key splits, reduced, then projected in
    # FP32.
    latent = torch.empty(
        (tokens, heads, _KV_LORA_RANK), device="cuda", dtype=torch.bfloat16
    )
    plan = _plan(tokens, heads)
    gfx950_dsa._launch_dense_kv(
        kwargs["q"],
        kwargs["kv_cache"],
        kwargs["topk_slots"],
        kwargs["topk_lens"],
        latent,
        num_kv_splits=plan.splits,
        softmax_scale=kwargs["softmax_scale"],
        kv_lora_rank=_KV_LORA_RANK,
        qk_rope_head_dim=_ROPE,
        is_prefill=False,
        lse=None,
        records=False,
        workspace=None,
        core=plan.core,
        kv_stages=plan.kv_stages,
    )
    expected = torch.einsum(
        "thc,hcn->thn", latent.float(), value_weight.float()
    ).reshape(tokens, heads * _VALUE)
    # One FMA chain over the splits and one MFMA chain over the latent: the
    # BF16 output is within a step of the float projection of that latent.
    torch.testing.assert_close(out.float(), expected, rtol=2**-7, atol=2**-12)
    # Empty rows stay exactly zero.
    empty = kwargs["topk_lens"] == 0
    assert torch.equal(out[empty], torch.zeros_like(out[empty]))

    # Against FP32 attention over each row's own selection, projected: the
    # FP8 probabilities bound the error, whichever core and split schedule
    # serve the rows; one-tile rows (33 keys) carry the most, about 1.3e-2.
    reference_latent = torch.zeros((tokens, heads, _KV_LORA_RANK), device="cuda")
    for row, length in enumerate(kwargs["topk_lens"].tolist()):
        if length == 0:
            continue
        keys = kwargs["kv_cache"][kwargs["topk_slots"][row, :length].long()].float()
        scores = (kwargs["q"][row].float() @ keys.T) * kwargs["softmax_scale"]
        reference_latent[row] = torch.softmax(scores, dim=-1) @ keys[:, :_KV_LORA_RANK]
    reference = torch.einsum(
        "thc,hcn->thn", reference_latent, value_weight.float()
    ).reshape(tokens, heads * _VALUE)
    torch.testing.assert_close(out.float(), reference, rtol=8e-2, atol=1.6e-2)


@pytest.mark.parametrize("heads", (8, 16))
def test_projected_decode_refuses_batches_past_256_rows(heads: int) -> None:
    # Larger batches re-read the value columns in so many programs that the
    # plain reduction then a library GEMM is faster.
    assert _supported(256, heads)
    assert not _supported(257, heads)
    assert not _supported(512, heads)


def test_projected_decode_keeps_the_grouped_gemm_shape_on_32_splits() -> None:
    # Kimi-K3.1's shape repeats the 32-split reduction bit for bit: 32 rows
    # take 16 splits and stay refused.
    assert not dsa_decode_projected_value_supported(
        tokens=32,
        heads=12,
        topk=_TOPK,
        q_dtype=torch.float8_e4m3fn,
        kv_dtype=torch.float8_e4m3fn,
        kv_lora_rank=_KV_LORA_RANK,
        qk_rope_head_dim=_ROPE,
        value_head_dim=128,
        q_len_per_req=1,
        gated=False,
    )


def test_projected_decode_reuses_its_binaries_across_token_counts() -> None:
    heads = 8
    # 20 and 24 rows share the decode core's splits and KV stages and a
    # projected block.
    warm_kwargs, value_weight = _inputs(20, heads, seed=7)
    out = torch.empty((20, heads * _VALUE), device="cuda", dtype=torch.bfloat16)
    dsa_decode_projected_value(
        value_weight=value_weight, gate=None, out=out, **warm_kwargs
    )
    kwargs, value_weight = _inputs(24, heads, seed=8)
    out = torch.empty((24, heads * _VALUE), device="cuda", dtype=torch.bfloat16)
    with assert_no_triton_compile(
        gfx950_dsa._dsa_sparse_decode_fp8_kernel,
        gfx950_dsa._dsa_dense_mfma_reduce_project_kernel,
    ):
        dsa_decode_projected_value(
            value_weight=value_weight, gate=None, out=out, **kwargs
        )


# 4 rows take the dense core, 12 the decode core.
@pytest.mark.parametrize("tokens", (4, 12))
def test_mixed_batch_rows_read_their_selections_from_any_row(tokens: int) -> None:
    """A mixed batch's decode rows read their top-k from the forward's
    workspaces at its first decode row. KPool selections are 2051 slots wide,
    so those slices start unaligned; every offset decodes what the first
    did, with its binaries."""
    heads, width = 8, 2051
    kwargs, value_weight = _inputs(tokens, heads, seed=11)
    selections = torch.cat(
        (
            kwargs["topk_slots"],
            torch.full((tokens, width - _TOPK), -1, device="cuda", dtype=torch.int32),
        ),
        dim=1,
    )

    def decode_at(offset: int) -> torch.Tensor:
        slots = torch.full(
            (offset + tokens, width), -1, device="cuda", dtype=torch.int32
        )
        lens = torch.zeros(offset + tokens, device="cuda", dtype=torch.int32)
        slots[offset:] = selections
        lens[offset:] = kwargs["topk_lens"]
        out = torch.empty((tokens, heads * _VALUE), device="cuda", dtype=torch.bfloat16)
        dsa_decode_projected_value(
            value_weight=value_weight,
            gate=None,
            out=out,
            **{**kwargs, "topk_slots": slots[offset:], "topk_lens": lens[offset:]},
        )
        return out

    want = decode_at(0)
    with assert_no_triton_compile(
        gfx950_dsa._dsa_dense_mfma_kv_kernel,
        gfx950_dsa._dsa_sparse_decode_fp8_kernel,
        gfx950_dsa._dsa_dense_mfma_reduce_project_kernel,
    ):
        for offset in (1, 2, 3):
            torch.testing.assert_close(decode_at(offset), want, atol=0, rtol=0)


def test_decode_core_reuses_its_binaries_across_token_counts() -> None:
    heads = 8
    # 40 and 48 rows share the decode core's splits and KV stages (two
    # stages, four splits) and the projected block.
    warm_kwargs, value_weight = _inputs(40, heads, seed=9)
    out = torch.empty((40, heads * _VALUE), device="cuda", dtype=torch.bfloat16)
    dsa_decode_projected_value(
        value_weight=value_weight, gate=None, out=out, **warm_kwargs
    )
    kwargs, value_weight = _inputs(48, heads, seed=10)
    out = torch.empty((48, heads * _VALUE), device="cuda", dtype=torch.bfloat16)
    with assert_no_triton_compile(
        gfx950_dsa._dsa_sparse_decode_fp8_kernel,
        gfx950_dsa._dsa_dense_mfma_reduce_project_kernel,
    ):
        dsa_decode_projected_value(
            value_weight=value_weight, gate=None, out=out, **kwargs
        )


@pytest.mark.parametrize("tokens", (4, 64))
def test_sorted_slot_order_reaches_the_gluon_cores(tokens: int) -> None:
    # --dsa-slot-order sorted: the cores reduce the slots as the top-k leaf
    # emitted them, so an ascending selection gives the same bits under
    # either order. The union prefill core serves the selection order only
    # (it walks adjacent rows' merged selections); pin the row core, which
    # serves both.
    kwargs, value_weight = _inputs(tokens, 8, seed=200 + tokens)
    kwargs["topk_slots"] = torch.sort(
        torch.where(kwargs["topk_slots"] >= 0, kwargs["topk_slots"], _SLOTS),
        dim=1,
    ).values
    kwargs["topk_slots"] = torch.where(
        kwargs["topk_slots"] < _SLOTS, kwargs["topk_slots"], -1
    ).contiguous()
    by_order = {}
    for slot_order in ("selection", "sorted"):
        kwargs["slot_order"] = slot_order
        out = torch.empty((tokens, 8 * _VALUE), device="cuda", dtype=torch.bfloat16)
        dsa_decode_projected_value(
            value_weight=value_weight, gate=None, out=out, **kwargs
        )
        by_order[slot_order] = (
            dsa_decode(sparse_kv_cache=None, **kwargs),
            out,
            dsa_prefill(
                sparse_kv_cache=None,
                override="gluon_dsa_prefill_fp8_dense_gfx950",
                **kwargs,
            ),
        )
    for expected, got in zip(by_order["selection"], by_order["sorted"]):
        assert torch.equal(got.view(torch.int16), expected.view(torch.int16))


def _quantize_reciprocal(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The standalone token-group quantizer in its reciprocal form, which the
    projected decode's FP8 outputs promise to match bit for bit."""
    rows, width = values.shape
    codes = torch.empty_like(values, dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows, width // 128), device="cuda", dtype=torch.float32)
    groups = rows * (width // 128)
    _fp8_token_group_quantize_kernel[(groups,)](
        values,
        codes,
        scales,
        groups,
        128,
        1e-10,
        -448.0,
        448.0,
        BLOCK=128,
        GROUPS_PER_PROGRAM=1,
        USE_RECIPROCAL=True,
        num_warps=1,
    )
    return codes, scales


def _fp8_outputs(tokens: int, heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 codes and scales filled with NaNs, so unwritten entries show."""
    codes = torch.full(
        (tokens, heads * _VALUE), 0x7F, device="cuda", dtype=torch.uint8
    ).view(torch.float8_e4m3fn)
    scales = torch.full((tokens, heads * _VALUE // 128), float("nan"), device="cuda")
    return codes, scales


@pytest.mark.parametrize("gated", (False, True))
@pytest.mark.parametrize("heads", (8, 16))
@pytest.mark.parametrize("tokens", (1, 4, 32, 128))
def test_projected_decode_fp8_groups_match_the_reciprocal_quantizer(
    tokens: int, heads: int, gated: bool
) -> None:
    assert _supported(tokens, heads)
    kwargs, value_weight = _inputs(tokens, heads, seed=300 + 10 * heads + tokens)
    # Heads of different magnitudes give their groups different scales.
    head_scales = torch.exp2(torch.arange(heads, device="cuda") % 7 - 3.0)
    value_weight = (
        (value_weight.transpose(1, 2) * head_scales[:, None, None])
        .to(torch.bfloat16)
        .transpose(1, 2)
    )
    gate = (
        (
            torch.randn(
                (tokens, heads * _VALUE),
                device="cuda",
                generator=torch.Generator(device="cuda").manual_seed(tokens),
            )
            * 4
        ).to(torch.bfloat16)
        if gated
        else None
    )
    reference = torch.full(
        (tokens, heads * _VALUE), float("nan"), device="cuda", dtype=torch.bfloat16
    )
    dsa_decode_projected_value(
        value_weight=value_weight, gate=gate, out=reference, **kwargs
    )
    out = torch.full_like(reference, float("nan"))
    codes, scales = _fp8_outputs(tokens, heads)
    dsa_decode_projected_value(
        value_weight=value_weight,
        gate=gate,
        out=out,
        fp8_out=codes,
        fp8_scales_out=scales,
        **kwargs,
    )

    # The FP8 outputs leave the BF16 rows as they were, and quantize exactly
    # those rows as the standalone quantizer would.
    assert torch.equal(out.view(torch.int16), reference.view(torch.int16))
    expected_codes, expected_scales = _quantize_reciprocal(out)
    assert torch.equal(codes.view(torch.uint8), expected_codes.view(torch.uint8))
    assert torch.equal(scales, expected_scales)
    # Every nonempty group reaches the E4M3 range's end.
    groups = codes.float().abs().view(tokens, -1, 128).amax(dim=2)
    nonempty = out.view(tokens, -1, 128).abs().amax(dim=2) > 0
    assert torch.equal(groups[nonempty], torch.full_like(groups[nonempty], 448.0))


@pytest.mark.parametrize("warm_tokens, tokens", ((20, 24), (40, 48)))
def test_projected_fp8_decode_reuses_its_binaries_across_token_counts(
    warm_tokens: int, tokens: int
) -> None:
    heads = 8
    # 20 and 24 rows share the decode core's splits and an FP8 block, and
    # so do 40 and 48.
    for rows, check in ((warm_tokens, False), (tokens, True)):
        kwargs, value_weight = _inputs(rows, heads, seed=rows)
        out = torch.empty((rows, heads * _VALUE), device="cuda", dtype=torch.bfloat16)
        codes, scales = _fp8_outputs(rows, heads)
        no_compile = (
            assert_no_triton_compile(
                gfx950_dsa._dsa_dense_mfma_kv_kernel,
                gfx950_dsa._dsa_sparse_decode_fp8_kernel,
                gfx950_dsa._dsa_dense_mfma_reduce_project_kernel,
            )
            if check
            else contextlib.nullcontext()
        )
        with no_compile:
            dsa_decode_projected_value(
                value_weight=value_weight,
                gate=None,
                out=out,
                fp8_out=codes,
                fp8_scales_out=scales,
                **kwargs,
            )
        assert not torch.isnan(scales).any()


def test_projected_fp8_decode_warmup_covers_every_token_count() -> None:
    heads, max_tokens = 8, 64
    kwargs, value_weight = _inputs(max_tokens, heads, seed=21)
    del kwargs["slot_order"]
    out = torch.empty((max_tokens, heads * _VALUE), device="cuda", dtype=torch.bfloat16)
    codes, scales = _fp8_outputs(max_tokens, heads)

    def launch(tokens: int, *, warm: bool) -> None:
        gfx950_dsa.launch_gluon_dsa_decode_projected_value_gfx950(
            **{
                **kwargs,
                "q": kwargs["q"][:tokens],
                "topk_slots": kwargs["topk_slots"][:tokens],
                "topk_lens": kwargs["topk_lens"][:tokens],
            },
            value_weight=value_weight,
            out=out[:tokens],
            fp8_out=codes[:tokens],
            fp8_scales_out=scales[:tokens],
            warm_split_variants=warm,
        )

    # Serving warmup at the largest batch prepares every split bucket and FP8
    # block a smaller batch takes, on either core.
    assert_warmup_covers(
        (
            gfx950_dsa._dsa_dense_mfma_kv_kernel,
            gfx950_dsa._dsa_sparse_decode_fp8_kernel,
            gfx950_dsa._dsa_dense_mfma_reduce_project_kernel,
        ),
        warm=lambda: launch(max_tokens, warm=True),
        run=lambda tokens: launch(tokens, warm=False),
        sweep=(1, 2, 4, 5, 16, 17, 31, 32, 40, 63, 64),
    )


def _unsplit_latent(kwargs, *, k_scale):
    q = kwargs["q"]
    return gfx950_dsa._launch_dense_kv(
        q,
        kwargs["kv_cache"],
        kwargs["topk_slots"],
        kwargs["topk_lens"],
        torch.empty_like(q[..., :_KV_LORA_RANK], memory_format=torch.contiguous_format),
        num_kv_splits=1,
        softmax_scale=kwargs["softmax_scale"] * k_scale,
        kv_lora_rank=_KV_LORA_RANK,
        qk_rope_head_dim=_ROPE,
        is_prefill=False,
        lse=None,
        records=False,
        workspace=None,
        core="dense",
        kv_stages=1,
    )


@pytest.mark.parametrize("topk", (2048, 2051))
@pytest.mark.parametrize("rows", (1, 2, 4, 8, 16, 32, 64))
def test_bf16_projected_decode_parity(rows, topk) -> None:
    heads = 8
    kwargs, weight = _inputs(rows, heads, seed=53, dtype=torch.bfloat16)
    generator = torch.Generator(device="cuda").manual_seed(65)
    kwargs["topk_slots"] = torch.randint(
        0, _SLOTS, (rows, topk), dtype=torch.int32, device="cuda", generator=generator
    )
    kwargs["topk_lens"].fill_(topk)
    gate = torch.randn(
        (rows, heads * _VALUE), device="cuda", dtype=torch.bfloat16, generator=generator
    )
    out = torch.empty_like(gate)
    codes, scales = _fp8_outputs(rows, heads)
    k_scale = 0.75

    def fused():
        return dsa_decode_projected_value(
            **kwargs,
            value_weight=weight,
            gate=gate,
            out=out,
            k_scale=k_scale,
            fp8_out=codes,
            fp8_scales_out=scales,
        ).clone()

    def separate():
        latent = dsa_decode(**kwargs, sparse_kv_cache=None, k_scale=k_scale)
        return mla_project_value(latent, weight, gate=gate, out=torch.empty_like(out))

    expected = mla_project_value(
        _unsplit_latent(kwargs, k_scale=k_scale),
        weight,
        gate=gate,
        out=torch.empty_like(out),
    )
    for name, run in (("fused", fused), ("separate", separate)):
        actual = run()
        assert torch.equal(actual.view(torch.int16), run().view(torch.int16))
        difference = actual.float() - expected.float()
        max_abs = difference.abs().max().item()
        rel_l2 = (difference.norm() / expected.float().norm()).item()
        assert max_abs <= 2**-7 * expected.abs().max().item()
        assert rel_l2 <= 2**-8
    expected_codes, expected_scales = _quantize_reciprocal(out)
    assert torch.equal(codes.view(torch.uint8), expected_codes.view(torch.uint8))
    assert torch.equal(scales, expected_scales)


@pytest.mark.parametrize(
    ("kv_dtype", "delta", "expected_value"),
    (
        (torch.bfloat16, 2**-7, 2**-14),
        (torch.float8_e4m3fn, 2**-3, 2**-10),
        (torch.float8_e5m2, 2**-2, 2**-9),
    ),
)
def test_projected_decode_split_cancellation(kv_dtype, delta, expected_value) -> None:
    heads = 8
    kwargs, weight = _inputs(1, heads, seed=53, dtype=torch.bfloat16)
    kwargs["q"].zero_()
    kv = kwargs["kv_cache"].zero_()
    kv[:1024, 0] = 1
    kv[1024:2048, 0] = -1
    kv[:1024:64, 0] = 1 + delta
    kwargs["kv_cache"] = kv.to(kv_dtype)
    kwargs["topk_slots"] = torch.arange(_TOPK, device="cuda", dtype=torch.int32)[None]
    weight.zero_()
    weight[:, 0, 0] = 1
    out = torch.empty((1, heads * _VALUE), device="cuda", dtype=torch.bfloat16)
    expected = mla_project_value(
        _unsplit_latent(kwargs, k_scale=1.0),
        weight,
        gate=None,
        out=torch.empty_like(out),
    )
    exact = torch.zeros_like(out)
    exact[:, ::_VALUE] = expected_value
    assert torch.equal(expected, exact)
    latent = dsa_decode(**kwargs, sparse_kv_cache=None)
    separate = mla_project_value(latent, weight, gate=None, out=out)
    assert torch.equal(separate.view(torch.int16), expected.view(torch.int16))
    fused = dsa_decode_projected_value_supported(
        tokens=1,
        heads=heads,
        topk=_TOPK,
        q_dtype=torch.bfloat16,
        kv_dtype=kv_dtype,
        kv_lora_rank=_KV_LORA_RANK,
        qk_rope_head_dim=_ROPE,
        value_head_dim=_VALUE,
        q_len_per_req=1,
        gated=False,
    )
    assert fused == (kv_dtype == torch.bfloat16)
    if fused:
        actual = dsa_decode_projected_value(
            **kwargs, value_weight=weight, gate=None, out=out
        )
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_projected_decode_takes_fp8_codes_and_scales_together() -> None:
    kwargs, value_weight = _inputs(4, 8, seed=13)
    out = torch.empty((4, 8 * _VALUE), device="cuda", dtype=torch.bfloat16)
    codes, _ = _fp8_outputs(4, 8)
    with pytest.raises(ValueError, match="together"):
        dsa_decode_projected_value(
            value_weight=value_weight, gate=None, out=out, fp8_out=codes, **kwargs
        )
