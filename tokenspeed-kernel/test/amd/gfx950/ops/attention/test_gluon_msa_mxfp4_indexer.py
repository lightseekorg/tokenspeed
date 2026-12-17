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

"""MXFP4 codec, causal block scores and changed-input graph replay on gfx950."""

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("gfx950 is required", allow_module_level=True)

from tokenspeed_kernel.ops.attention.msa import msa_decode_scores, msa_store_mxfp4_index
from tokenspeed_kernel.ops.attention.msa._triton.indexer import minimax_indexer
from tokenspeed_kernel_amd.ops.gfx950.attention.msa.mxfp4 import (
    gluon_msa_mxfp4_store_gfx950,
)


def quantize_reference(x, *, fp8):
    grouped = x.reshape(-1, 4, 32)
    bits = (grouped.view(torch.int16).to(torch.int32) & 0x7FFF).amax(-1) << 16
    exponent = (((bits + 0x200000) & 0x7F800000) >> 23) - (8 if fp8 else 2)
    exponent = exponent.clamp(0, 254).to(torch.uint8)
    scale = torch.exp2(exponent.float() - 127)
    normalized = grouped.float() / scale[..., None]
    if fp8:
        return (
            None,
            (
                normalized.clamp(-448, 448).to(torch.float8_e4m3fn).float()
                * scale[..., None]
            )
            .reshape(x.shape)
            .bfloat16(),
        )
    magnitude = normalized.abs().clamp_max(6)
    code = sum(
        t.to(torch.uint8)
        for t in (
            magnitude > 0.25,
            magnitude >= 0.75,
            magnitude > 1.25,
            magnitude >= 1.75,
            magnitude > 2.5,
            magnitude >= 3.5,
            magnitude > 5,
        )
    )
    code = (code | (torch.signbit(normalized).byte() << 3)).reshape(-1, 128)
    packed = torch.cat((code[:, ::2] | (code[:, 1::2] << 4), exponent), -1)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device)
    decoded = levels[(code & 7).long()] * torch.where((code & 8) != 0, -1.0, 1.0)
    return (
        packed,
        (decoded.reshape(-1, 4, 32) * scale[..., None]).reshape(x.shape).bfloat16(),
    )


@pytest.mark.parametrize("rows", [1, 17, 65])
def test_slot_scatter_preserves_other_rows(rows):
    torch.manual_seed(471)
    keys = torch.randn(rows, 144, device="cuda", dtype=torch.bfloat16)[:, :128]
    cache = torch.full((256, 80), 177, device="cuda", dtype=torch.uint8)
    slots = torch.randperm(256, device="cuda", dtype=torch.int64)[:rows]
    reference, _ = quantize_reference(keys.cpu().contiguous(), fp8=False)
    msa_store_mxfp4_index(keys, cache[:, :68], slots)
    expected = torch.full_like(cache.cpu(), 177)
    expected[slots.cpu(), :68] = reference
    torch.testing.assert_close(cache.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("width", [1, 2, 8])
def test_registered_decode_scores_graph_replay(width):
    torch.manual_seed(921)
    batch, heads, pages = 2, 2, 8
    keys = torch.randn(batch * pages * 128, 128, device="cuda", dtype=torch.bfloat16)
    cache = torch.empty(batch * pages * 128, 68, device="cuda", dtype=torch.uint8)
    slots = torch.arange(keys.shape[0], device="cuda", dtype=torch.int64)
    msa_store_mxfp4_index(keys, cache, slots)
    _, key_ref = quantize_reference(keys, fp8=False)
    query = torch.randn(batch * width, heads, 128, device="cuda", dtype=torch.bfloat16)
    _, query_ref = quantize_reference(query, fp8=True)
    table = torch.randperm(batch * pages, device="cuda", dtype=torch.int32).reshape(
        batch, pages
    )
    lengths = torch.tensor([1021, 897], device="cuda", dtype=torch.int32)
    scores = torch.full((batch * width, heads, pages), -torch.inf, device="cuda")

    def call():
        scores.fill_(-torch.inf)
        msa_decode_scores(
            query,
            cache.view(-1, 128, 68),
            scores,
            table,
            lengths,
            decode_query_len=width,
            scale=0.125,
            init_blocks=2,
            local_blocks=1,
        )

    call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    for live in ([1021, 897], [129, 127], [1281, 1537], [0, 0]):
        lengths.copy_(torch.tensor(live, device="cuda", dtype=torch.int32))
        graph.replay()
        visible = (
            lengths[:, None] - width + torch.arange(width, device="cuda")[None, :] + 1
        ).clamp_min(0)
        k = (
            key_ref.reshape(-1, 128, 128)[table.long()]
            .float()
            .reshape(batch, pages * 128, 128)
        )
        q = query_ref.float().reshape(batch, width * heads, 128)
        ref = (torch.bmm(q, k.transpose(1, 2)) * 0.125).reshape(
            batch, width, heads, pages, 128
        )
        positions = torch.arange(pages * 128, device="cuda").reshape(pages, 128)
        ref.masked_fill_(
            positions[None, None, None, :, :] >= visible[:, :, None, None, None],
            -torch.inf,
        )
        ref = ref.amax(-1)
        block = torch.arange(pages, device="cuda")[None, None, :]
        last = (visible + 127) // 128
        forced = (block < last[:, :, None]) & (
            (block < 2) | (block >= last[:, :, None] - 1)
        )
        ref.masked_fill_(forced[:, :, None, :], torch.inf)
        torch.testing.assert_close(
            scores, ref.reshape(scores.shape), rtol=1e-5, atol=2e-5
        )


def test_indexer_prefill_uses_mxfp4_cache_and_slot_mapping():
    torch.manual_seed(391)
    pages, heads, width = 32, 2, 9
    raw = torch.randn(pages * 128, 128, device="cuda", dtype=torch.bfloat16)
    cache = torch.empty(pages * 128, 68, device="cuda", dtype=torch.uint8)
    slots = torch.arange(raw.shape[0], device="cuda", dtype=torch.int64)
    msa_store_mxfp4_index(raw, cache, slots)
    _, decoded = quantize_reference(raw, fp8=False)
    table = torch.randperm(pages, device="cuda", dtype=torch.int32)[None, :]
    lengths = torch.tensor([pages * 128], device="cuda", dtype=torch.int32)
    prefix = pages * 128 - width
    write_slots = table[0, -1].long() * 128 + torch.arange(
        128 - width, 128, device="cuda"
    )
    keys = raw[write_slots].contiguous()
    queries = torch.randn(width, heads, 128, device="cuda", dtype=torch.bfloat16)
    common = dict(
        topk=16,
        scale=128**-0.5,
        init_blocks=1,
        local_blocks=1,
        cu_seqlens_q=torch.tensor([0, width], device="cuda", dtype=torch.int32),
        prefix_lens=torch.tensor([prefix], device="cuda", dtype=torch.int32),
        max_query_len=width,
    )
    got = minimax_indexer(queries, keys, cache, write_slots, table, lengths, **common)
    reference = minimax_indexer(
        queries,
        decoded[write_slots].contiguous(),
        decoded,
        write_slots,
        table,
        lengths,
        **common
    )
    torch.testing.assert_close(got, reference, rtol=0, atol=0)


def test_store_reuses_compilation_for_changed_row_counts():
    keys = torch.randn(65, 128, device="cuda", dtype=torch.bfloat16)
    cache = torch.empty(128, 68, device="cuda", dtype=torch.uint8)
    slots = torch.randperm(128, device="cuda", dtype=torch.int64)[:65]
    msa_store_mxfp4_index(keys[:17], cache, slots[:17])
    with assert_no_triton_compile(gluon_msa_mxfp4_store_gfx950):
        for rows in (1, 16, 33, 65):
            msa_store_mxfp4_index(keys[:rows], cache, slots[:rows])
    expected, _ = quantize_reference(keys.cpu(), fp8=False)
    torch.testing.assert_close(cache[slots].cpu(), expected, atol=0, rtol=0)


def test_store_and_decode_use_64_bit_cache_offsets():
    # Each stride fits int32, but the third page starts beyond 2 GiB.
    cache = torch.empty_strided(
        (3, 128, 68), (2**30 + 128, 68, 1), device="cuda", dtype=torch.uint8
    )
    keys = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(128, device="cuda", dtype=torch.int64)
    msa_store_mxfp4_index(keys, cache[2], slots)
    # Clear the far row so a missing or misaddressed store cannot pass.
    cache[2, 0].zero_()
    # Also cross the 2 GiB boundary through the store kernel's slot arithmetic.
    msa_store_mxfp4_index(
        keys[:1], cache[:, 0, :], torch.tensor([2], device="cuda", dtype=torch.int64)
    )
    expected_bytes, key_ref = quantize_reference(keys, fp8=False)
    torch.testing.assert_close(cache[2], expected_bytes, rtol=0, atol=0)
    query = torch.randn(1, 1, 128, device="cuda", dtype=torch.bfloat16)
    _, query_ref = quantize_reference(query, fp8=True)
    table = torch.full((1, 1), 2, device="cuda", dtype=torch.int32)
    lengths = torch.tensor([128], device="cuda", dtype=torch.int32)
    scores = torch.empty((1, 1, 1), device="cuda", dtype=torch.float32)
    msa_decode_scores(
        query,
        cache,
        scores,
        table,
        lengths,
        decode_query_len=1,
        scale=0.125,
        init_blocks=0,
        local_blocks=0,
    )
    expected = (query_ref.float().reshape(1, 128) @ key_ref.float().T).amax() * 0.125
    torch.testing.assert_close(scores.squeeze(), expected, rtol=1e-5, atol=2e-5)
