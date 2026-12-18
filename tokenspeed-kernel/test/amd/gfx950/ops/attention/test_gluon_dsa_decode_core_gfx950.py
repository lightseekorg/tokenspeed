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

"""gfx950's 128-key-tile sparse MLA decode core: native-FP8 decodes of 32
rows and more (GLM-5.3's MTP verify batches) walk each row's selection in
128-key tiles with the union-tile prefill core's products, over key splits
that the plain reduction or the projected one merges.

Each row must match an FP32 reference of its own selection, whatever the
split count or KV stage count; empty rows and empty splits store zeros; the
launch reuses its binaries across batch sizes; and the decode replays in a
CUDA graph over a padded batch as it runs eagerly."""

from __future__ import annotations

import math

import pytest
import torch
from utils import assert_no_triton_compile, assert_warmup_covers, is_cdna4

if not is_cdna4():
    pytest.skip("gfx950's DSA decode core", allow_module_level=True)

from tokenspeed_kernel.ops.attention.dsa import (  # noqa: E402
    dsa_decode,
    dsa_decode_projected_value,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import (  # noqa: E402
    attention as gfx950_dsa,
)

_DIM = 576
_RANK = 512
_ROPE = 64
_NOPE = 192
_PAGE = 64
_VALUE = 256
_SCALE = 1.0 / math.sqrt(_NOPE + _ROPE)
# FP8 probabilities (3 mantissa bits, scaled by 2^8) in the value product
# bound the error against FP32, as for the 32- and 64-key cores: under 3e-3
# on full rows here (2.3e-4 on average), up to 7e-3 on 100-key rows.
_ATOL = 8e-3
_RTOL = 2e-2
# The projection (w ~ 0.05 over 512 latents) carries that error at about
# the same size: up to 3e-3 here.
_PROJECTED_ATOL = 5e-3


def _case(tokens, heads, *, seed, topk=2048, num_slots=8192, dtype=torch.float8_e4m3fn):
    """Verify-like rows: four consecutive rows a request share most of a
    shuffled selection. Full rows, a short one, an empty one, and one whose
    tail is -1."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    kv = (torch.randn((num_slots, _DIM), device="cuda", generator=generator) * 0.5).to(
        dtype
    )
    q = (
        torch.randn((tokens, heads, _DIM), device="cuda", generator=generator) * 0.5
    ).to(dtype)
    rows = []
    for t in range(tokens):
        if t % 4 == 0:
            base = torch.randperm(num_slots, device="cuda", generator=generator)
        keep = base[: topk - 64 * (t % 4)]
        fresh = base[topk : topk + 64 * (t % 4)]
        row = torch.cat([keep, fresh])
        rows.append(row[torch.randperm(topk, device="cuda", generator=generator)])
    sel = torch.stack(rows).to(torch.int32)
    lens = torch.tensor(
        [(topk, topk // 3 + 1, 0, topk)[t % 4] for t in range(tokens)],
        device="cuda",
        dtype=torch.int32,
    )
    for t in range(3, tokens, 4):
        sel[t, topk - 100 :] = -1
    return q, kv, sel, lens


def _reference(q, kv, rows, lens):
    """FP32 sparse MLA of each row over its own live slots (zeros without)."""
    tokens, heads = q.shape[:2]
    out = torch.zeros((tokens, heads, _RANK), device=q.device)
    for t in range(tokens):
        slots = rows[t, : lens[t]].long()
        slots = slots[slots >= 0]
        if slots.numel() == 0:
            continue
        keys = kv[slots].float()
        scores = (q[t].float() @ keys.T) * _SCALE
        out[t] = torch.softmax(scores, dim=-1) @ keys[:, :_RANK]
    return out


def _decode(q, kv, sel, lens, **kwargs):
    return gfx950_dsa.launch_gluon_dsa_decode_gfx950(
        q,
        kv,
        None,
        sel,
        lens,
        kv.shape[0],
        _NOPE,
        _RANK,
        _ROPE,
        _SCALE,
        _PAGE,
        **kwargs,
    )


def _core(q, kv, sel, lens, *, splits, kv_stages):
    """The decode core alone over ``splits`` key splits, reduced."""
    out = torch.empty(
        (q.shape[0], q.shape[1], _RANK), device="cuda", dtype=torch.bfloat16
    )
    return gfx950_dsa._launch_dense_kv(
        q,
        kv,
        sel,
        lens,
        out,
        num_kv_splits=splits,
        softmax_scale=_SCALE,
        kv_lora_rank=_RANK,
        qk_rope_head_dim=_ROPE,
        is_prefill=False,
        lse=None,
        records=False,
        workspace=None,
        core="decode_fp8",
        kv_stages=kv_stages,
    )


def _plan(tokens, heads, topk=2048):
    return gfx950_dsa._decode_plan(
        num_tokens=tokens,
        returns_lse=False,
        num_heads=heads,
        topk_width=topk,
        max_seqlen_k=topk,
        is_fp8=True,
        native_fp8=True,
        qk_rope_head_dim=_ROPE,
        is_prefill=False,
    )


@pytest.mark.parametrize(
    ("tokens", "heads"),
    ((32, 16), (48, 16), (64, 16), (96, 8), (130, 16), (257, 16), (40, 12), (33, 64)),
)
def test_decode_core_matches_reference(tokens, heads) -> None:
    plan = _plan(tokens, heads)
    assert plan.core == "decode_fp8"
    q, kv, sel, lens = _case(tokens, heads, seed=tokens * 100 + heads)
    out = _decode(q, kv, sel, lens)
    ref = _reference(q, kv, sel, lens)
    assert out.dtype == torch.bfloat16 and out.shape == (tokens, heads, _RANK)
    torch.testing.assert_close(out.float(), ref, atol=_ATOL, rtol=_RTOL)
    assert torch.all(out[lens == 0] == 0)


def test_decode_core_reads_e5m2() -> None:
    q, kv, sel, lens = _case(40, 16, seed=7, dtype=torch.float8_e5m2)
    out = _decode(q, kv, sel, lens)
    torch.testing.assert_close(
        out.float(), _reference(q, kv, sel, lens), atol=_ATOL, rtol=_RTOL
    )


@pytest.mark.parametrize("topk", (512, 1024, 2049, 2051))
def test_decode_core_takes_every_registered_width(topk) -> None:
    q, kv, sel, lens = _case(36, 16, seed=topk, topk=topk)
    out = _decode(q, kv, sel, lens)
    torch.testing.assert_close(
        out.float(), _reference(q, kv, sel, lens), atol=_ATOL, rtol=_RTOL
    )


@pytest.mark.parametrize("splits", (1, 2, 3, 5, 8, 16))
def test_decode_core_stages_agree_and_splits_merge(splits) -> None:
    q, kv, sel, lens = _case(32, 16, seed=31)
    one = _core(q, kv, sel, lens, splits=splits, kv_stages=1)
    two = _core(q, kv, sel, lens, splits=splits, kv_stages=2)
    # The stages change when a tile is gathered, never what is computed.
    assert torch.equal(one.view(torch.int16), two.view(torch.int16))
    torch.testing.assert_close(
        two.float(), _reference(q, kv, sel, lens), atol=_ATOL, rtol=_RTOL
    )
    assert torch.all(two[lens == 0] == 0)


def test_decode_core_empty_splits_store_zero_partials() -> None:
    # A 100-slot row fills one of 16 splits' tiles: the rest are empty and
    # must merge as nothing (zero partial, -inf LSE), as must an empty row.
    q, kv, sel, lens = _case(32, 16, seed=41)
    lens[::2] = 100
    lens[1] = 0
    out = _core(q, kv, sel, lens, splits=16, kv_stages=2)
    torch.testing.assert_close(
        out.float(), _reference(q, kv, sel, lens), atol=_ATOL, rtol=_RTOL
    )
    assert torch.all(out[1] == 0)


def test_decode_core_is_deterministic_and_row_independent() -> None:
    q, kv, sel, lens = _case(64, 16, seed=5)
    first = _decode(q, kv, sel, lens)
    assert torch.equal(
        _decode(q, kv, sel, lens).view(torch.int16), first.view(torch.int16)
    )
    # A row's result does not depend on the other rows of the batch (with
    # the same split count: 33-64 rows all take four splits).
    alone = torch.cat([q[8:12], q[:36]]), torch.cat([sel[8:12], sel[:36]])
    lens_alone = torch.cat([lens[8:12], lens[:36]])
    assert _plan(40, 16) == _plan(64, 16)
    again = _decode(alone[0], kv, alone[1], lens_alone)
    assert torch.equal(again[:4].view(torch.int16), first[8:12].view(torch.int16))


def test_decode_core_reuses_its_binaries_across_batch_sizes() -> None:
    q, kv, sel, lens = _case(256, 16, seed=13)
    # 32-128 rows split their keys, 129-256 do not: one warm launch each.
    _decode(q[:32], kv, sel[:32], lens[:32])
    _decode(q[:200], kv, sel[:200], lens[:200])
    with assert_no_triton_compile(gfx950_dsa._dsa_sparse_decode_fp8_kernel):
        for tokens in (33, 47, 64, 65, 96, 128, 129, 160, 256):
            _decode(q[:tokens], kv, sel[:tokens], lens[:tokens])


def test_decode_core_warmup_covers_every_batch_size() -> None:
    q, kv, sel, lens = _case(256, 16, seed=17)
    assert_warmup_covers(
        (
            gfx950_dsa._dsa_dense_mfma_kv_kernel,
            gfx950_dsa._dsa_sparse_decode_fp8_kernel,
            gfx950_dsa._dsa_dense_mfma_reduce_kernel,
        ),
        warm=lambda: _decode(q, kv, sel, lens, warm_split_variants=True),
        run=lambda tokens: _decode(q[:tokens], kv, sel[:tokens], lens[:tokens]),
        sweep=(1, 8, 31, 32, 33, 64, 65, 128, 129, 256),
    )


def _projected_inputs(tokens, heads, seed):
    q, kv, sel, lens = _case(tokens, heads, seed=seed)
    generator = torch.Generator(device="cuda").manual_seed(seed + 1)
    weight = (
        torch.randn((heads, _VALUE, _RANK), device="cuda", generator=generator) * 0.05
    ).to(torch.bfloat16)
    return q, kv, sel, lens, weight.transpose(1, 2)


def _projected(q, kv, sel, lens, value_weight, out, codes, scales):
    return dsa_decode_projected_value(
        q,
        kv,
        sel,
        lens,
        kv.shape[0],
        _NOPE,
        _RANK,
        _ROPE,
        _SCALE,
        _PAGE,
        value_weight,
        gate=None,
        out=out,
        fp8_out=codes,
        fp8_scales_out=scales,
        q_len_per_req=4,
        slot_order="selection",
    )


# The projected decode takes the core from 8 rows, the plain one from 32.
@pytest.mark.parametrize(("tokens", "heads"), ((12, 16), (48, 16), (64, 8), (200, 16)))
def test_projected_decode_core_matches_reference(tokens, heads) -> None:
    q, kv, sel, lens, value_weight = _projected_inputs(tokens, heads, seed=tokens)
    out = torch.empty((tokens, heads * _VALUE), device="cuda", dtype=torch.bfloat16)
    codes = torch.empty_like(out, dtype=torch.float8_e4m3fn)
    scales = torch.empty((tokens, heads * _VALUE // 128), device="cuda")
    _projected(q, kv, sel, lens, value_weight, out, codes, scales)
    ref = torch.einsum(
        "thc,hcn->thn", _reference(q, kv, sel, lens), value_weight.float()
    ).reshape(tokens, -1)
    torch.testing.assert_close(out.float(), ref, atol=_PROJECTED_ATOL, rtol=_RTOL)
    # The plain decode then the projection agree within a BF16 step.
    plain = dsa_decode(
        q=q,
        kv_cache=kv,
        sparse_kv_cache=None,
        topk_slots=sel,
        topk_lens=lens,
        max_seqlen_k=kv.shape[0],
        qk_nope_head_dim=_NOPE,
        kv_lora_rank=_RANK,
        qk_rope_head_dim=_ROPE,
        softmax_scale=_SCALE,
        page_size=_PAGE,
        q_len_per_req=4,
        slot_order="selection",
        sparse_mqa=False,
    )
    projected_plain = torch.einsum(
        "thc,hcn->thn", plain.float(), value_weight.float()
    ).reshape(tokens, -1)
    torch.testing.assert_close(
        out.float(), projected_plain, atol=_PROJECTED_ATOL, rtol=_RTOL
    )


def test_projected_decode_core_replays_in_a_cuda_graph() -> None:
    """The verify decode of 64 rows (16 requests of 4) captured once, its
    last 8 rows padding (empty selections), replays any later contents of
    its input buffers as the eager decode computes them, bit for bit."""
    tokens, heads = 64, 16
    q, kv, sel, lens, value_weight = _projected_inputs(tokens, heads, seed=3)
    lens[56:] = 0
    sel[56:] = -1
    out = torch.empty((tokens, heads * _VALUE), device="cuda", dtype=torch.bfloat16)
    codes = torch.empty_like(out, dtype=torch.float8_e4m3fn)
    scales = torch.empty((tokens, heads * _VALUE // 128), device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _projected(q, kv, sel, lens, value_weight, out, codes, scales)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _projected(q, kv, sel, lens, value_weight, out, codes, scales)

    for seed in (11, 12):
        q2, _, sel2, lens2, _ = _projected_inputs(tokens, heads, seed=seed)
        lens2[56:] = 0
        sel2[56:] = -1
        q.copy_(q2)
        sel.copy_(sel2)
        lens.copy_(lens2)
        graph.replay()
        replayed = out.clone(), codes.clone(), scales.clone()
        _projected(q, kv, sel, lens, value_weight, out, codes, scales)
        assert torch.equal(replayed[0].view(torch.int16), out.view(torch.int16))
        assert torch.equal(replayed[1].view(torch.uint8), codes.view(torch.uint8))
        assert torch.equal(replayed[2], scales)
        assert torch.all(replayed[0][56:] == 0)
