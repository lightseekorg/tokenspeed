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

"""gfx1250 KVP decode records: the dense decode core reading a rank-major
query gather in place, its output and LSE packed into the DCP partials
exchange's records."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna5

if not is_cdna5():
    pytest.skip(
        "AMD CDNA5 is required for the gfx1250 Gluon DSA decode records",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.attention.dsa import (  # noqa: E402
    dsa_decode,
    dsa_decode_dcp_records,
    dsa_decode_dcp_records_supported,
    dsa_decode_dcp_records_workspace_bytes,
)
from tokenspeed_kernel.ops.attention.mla._triton.dcp import (  # noqa: E402
    dispatch_dcp_attention_partials,
)

# K3.1 under KVP: 576-wide FP8 latent rows on 64-token pages, a 2048-slot
# selection of which a rank owns about 256 live entries per row.
PAGES = 64
TOPK = 2048
SCALE = 192**-0.5


def _inputs(tokens, degree, local_heads, *, seed):
    """Every rank's FP8 query heads ``[degree, tokens, local_heads, 576]``, a
    paged FP8 cache and one rank's compacted selection: an empty row, an
    all-invalid live row, a full-width row, a NaN query head, ``-1`` holes
    inside live prefixes and stale slots past every length."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    cache = torch.randn(
        (PAGES, 64, 1, 576), device="cuda", dtype=torch.bfloat16, generator=generator
    ).to(torch.float8_e4m3fn)
    q = torch.randn(
        (degree, tokens, local_heads, 576),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    ).to(torch.float8_e4m3fn)
    slots = torch.randint(
        0,
        PAGES * 64,
        (tokens, TOPK),
        device="cuda",
        dtype=torch.int32,
        generator=generator,
    )
    lengths = torch.randint(
        0, 320, (tokens,), device="cuda", dtype=torch.int32, generator=generator
    )
    special = torch.tensor([0, 5, TOPK, 64], device="cuda", dtype=torch.int32)
    lengths[: min(tokens, 4)] = special[: min(tokens, 4)]
    if tokens > 1:
        slots[1, :5] = -1
    if tokens > 3:
        # FP8 E4M3 NaN: every key of that head scores NaN.
        q.view(torch.uint8)[degree - 1, 3, local_heads - 1, 7] = 0x7F
    slots[4::7, ::5] = -1
    return q, cache, slots, lengths


def _token_major(q):
    """The rank-major gather as ``token_major_query_heads`` lays it out: head
    ``r * local_heads + h`` of every token. Copied as bytes."""
    degree, tokens, local_heads, _ = q.shape
    return (
        q.view(torch.uint8)
        .permute(1, 0, 2, 3)
        .reshape(tokens, degree * local_heads, -1)
        .view(q.dtype)
    )


def _kwargs(cache, slots, lengths):
    return dict(
        kv_cache=cache,
        topk_slots=slots,
        topk_lens=lengths,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=SCALE,
        page_size=64,
        q_len_per_req=6,
        solution="gluon",
        slot_order="selection",
    )


def _dispatched(q, kwargs):
    """The head-sharded decode without the records core: the token-major
    gather, the core with its LSE, then the repack into the records the
    all-to-all sends."""
    out, lse = dsa_decode(
        q=_token_major(q),
        sparse_kv_cache=None,
        max_seqlen_k=PAGES * 64,
        return_lse=True,
        **kwargs,
    )
    return dispatch_dcp_attention_partials(out, lse, degree=q.shape[0])


# 12 and 42 rows split their keys (the reduce writes the output); 48 to 288
# rows are K3.1's KVP8 verify rounds at C16 to C48, one unsplit launch each,
# whose core stores the records itself.
@pytest.mark.parametrize("tokens", [12, 42, 48, 64, 72, 96, 288])
def test_decode_records_are_the_dispatched_decode_bit_for_bit(tokens):
    degree, local_heads = 8, 12
    q, cache, slots, lengths = _inputs(tokens, degree, local_heads, seed=tokens + 7)
    assert dsa_decode_dcp_records_supported(
        tokens=tokens,
        heads=degree * local_heads,
        topk=TOPK,
        q_dtype=q.dtype,
        kv_dtype=cache.dtype,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    kwargs = _kwargs(cache, slots, lengths)
    records = dsa_decode_dcp_records(q=q, **kwargs)
    assert records.dtype == torch.int32 and records.is_contiguous()
    assert records.shape == (degree, tokens, local_heads, 257)
    assert torch.equal(records, _dispatched(q, kwargs))


@pytest.mark.parametrize(("tokens", "packs"), [(42, True), (48, False), (288, False)])
def test_only_split_decode_records_are_packed_after_the_core(
    monkeypatch, tokens, packs
):
    from tokenspeed_kernel.ops.attention.mla._triton import dcp

    calls = []
    dispatch = dcp.dispatch_dcp_attention_partials

    def counted(*args, **kwargs):
        calls.append(args[0].shape)
        return dispatch(*args, **kwargs)

    monkeypatch.setattr(dcp, "dispatch_dcp_attention_partials", counted)
    degree, local_heads = 8, 12
    q, cache, slots, lengths = _inputs(tokens, degree, local_heads, seed=tokens + 11)
    kwargs = _kwargs(cache, slots, lengths)
    records = dsa_decode_dcp_records(q=q, **kwargs)
    assert bool(calls) == packs
    assert torch.equal(records, _dispatched(q, kwargs))


# 48 rows run 16-head tiles, 288 rows 32-head tiles.
@pytest.mark.parametrize("tokens", [48, 288])
def test_decode_records_stay_within_fp8_error_of_an_fp64_reference(tokens):
    # Unsplit FP8 tiles add each row's probabilities within a warp, then
    # across the warps: against an FP64 softmax over the row's live slots the
    # LSE keeps FP32's error and the latent the bound of rounding each
    # probability (at most 1 before the division) to FP8 E4M3, 2^-4 of it or
    # 2^-10 below the normal range, then the latent to BF16; rows without a
    # live slot keep a zero latent and a -inf LSE.
    degree, local_heads = 8, 12
    q, cache, slots, lengths = _inputs(tokens, degree, local_heads, seed=tokens + 5)
    records = dsa_decode_dcp_records(q=q, **_kwargs(cache, slots, lengths))
    latent = records[..., :256].contiguous().view(torch.bfloat16).double()
    lse = records[..., 256].contiguous().view(torch.float32).double()
    rows = cache.view(-1, 576).double()
    for token in range(tokens):
        live = slots[token, : int(lengths[token])]
        live = live[live >= 0].long()
        if live.numel() == 0:
            assert torch.isneginf(lse[:, token]).all()
            assert torch.equal(latent[:, token], torch.zeros_like(latent[:, token]))
            continue
        scores = torch.einsum("rhd,nd->rhn", q[:, token].double(), rows[live]) * SCALE
        ref_lse = torch.logsumexp(scores, dim=-1)
        probs = (scores - scores.amax(dim=-1, keepdim=True)).exp()
        values = rows[live, :512]
        ref = torch.einsum("rhn,nd->rhd", probs, values) / probs.sum(-1, True)
        bound = (
            torch.einsum("rhn,nd->rhd", (probs * 2**-4).clamp_min(2**-10), values.abs())
            / probs.sum(-1, True)
            + ref.abs() * 2**-8
            + 1e-6
        )
        finite = torch.isfinite(ref_lse)
        assert (lse[:, token][finite] - ref_lse[finite]).abs().max() <= 1e-3
        error = (latent[:, token] - ref).abs()
        assert (error[finite] <= 1.25 * bound[finite]).all()


def test_decode_records_read_a_query_riding_in_a_gathered_chunk():
    # The owned top-k's all-gather lands rank r's query after its scores:
    # each rank's rows contiguous, the ranks one whole chunk apart.
    degree, local_heads, tokens = 8, 12, 64
    q, cache, slots, lengths = _inputs(tokens, degree, local_heads, seed=3)
    kwargs = _kwargs(cache, slots, lengths)
    expected = _dispatched(q, kwargs)
    scores = tokens * TOPK * 4
    chunks = torch.full(
        (degree, scores + tokens * local_heads * 576),
        0x7F,
        device="cuda",
        dtype=torch.uint8,
    )
    rider = chunks[:, scores:].view(q.dtype).view(q.shape)
    rider.view(torch.uint8).copy_(q.view(torch.uint8))
    assert not rider.is_contiguous()
    assert torch.equal(dsa_decode_dcp_records(q=rider, **kwargs), expected)
    # A rank stride the core cannot address in place is copied first.
    odd = torch.zeros(
        (degree, tokens * local_heads * 576 + 8), device="cuda", dtype=torch.uint8
    )
    shifted = odd[:, : tokens * local_heads * 576].view(q.dtype).view(q.shape)
    shifted.view(torch.uint8).copy_(q.view(torch.uint8))
    assert torch.equal(dsa_decode_dcp_records(q=shifted, **kwargs), expected)


@pytest.mark.parametrize("tokens", [12, 96])
def test_decode_records_take_no_workspace(tokens):
    # The key splits keep the core's own workspace and the records are packed
    # anew, as the dispatch after the token-major decode packs them: nothing
    # is lent for them.
    degree, local_heads = 8, 12
    q, cache, slots, lengths = _inputs(tokens, degree, local_heads, seed=tokens + 9)
    assert (
        dsa_decode_dcp_records_workspace_bytes(
            tokens=tokens,
            heads=degree * local_heads,
            topk=TOPK,
            q_dtype=q.dtype,
            kv_dtype=cache.dtype,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
        )
        == 0
    )
    kwargs = _kwargs(cache, slots, lengths)
    workspace = torch.zeros(
        (degree * tokens * local_heads * 257,), device="cuda", dtype=torch.int32
    )
    with pytest.raises(ValueError, match="no workspace"):
        dsa_decode_dcp_records(q=q, workspace=workspace, **kwargs)
