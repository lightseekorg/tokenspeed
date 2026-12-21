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

"""sm100 DeepGEMM DSA scoring of mxfp4 queries over mxfp4 index-K pages.

Each page holds 64 rows of 64 nibble-packed E2M1 code bytes, then each row's
four UE8M0 scales as one 4-byte word: DSV4.1's 68-byte index rows, as a
packed ``[slots, 68]`` plane that starts inside a larger buffer, as an arena
plane does. The decode, prefill and KVP candidate leaves must score as FP32 over
the ``cache_unpack`` queries and keys (E2M1 times a power of two is exact, so
only the summation order differs), the candidate leaf must keep a KVP rank's
top-scoring owned positions, and the decode facade must reach the leaves only
when the caller names the format.
"""

from __future__ import annotations

import pytest
import torch
from dsa_helpers import make_dsa_decode_plan
from tokenspeed_kernel.platform import current_platform

platform = current_platform()
if not (
    torch.cuda.is_available()
    and platform.is_nvidia
    and platform.is_blackwell
    and platform.arch_version.minor <= 3
):
    pytest.skip("the mxfp4 DSA leaves serve sm100-sm103", allow_module_level=True)

from tokenspeed_kernel._optional import has_optional_package  # noqa: E402

if not has_optional_package("deep_gemm"):
    pytest.skip("the mxfp4 DSA leaves need deep_gemm", allow_module_level=True)

from tokenspeed_kernel.ops.attention import dsa as dsa_ops  # noqa: E402
from tokenspeed_kernel.ops.attention.dsa import deep_gemm as dsa_deep_gemm  # noqa: E402
from tokenspeed_kernel.ops.attention.dsa._triton.topk import (  # noqa: E402
    combine_topk_weights,
    mxfp4_scoring_weights,
)
from tokenspeed_kernel.ops.attention.dsv41.triton import (  # noqa: E402
    cache_pack,
    cache_unpack,
)
from tokenspeed_kernel.selection import NoKernelFoundError  # noqa: E402

_PAGE, _DIM, _SCALE = 64, 128, 0.0123


def _decode_plan(rows, *, heads, topk, index_k_format, logits_dtype):
    decode_config = dsa_ops.DSADecodeTopKConfig(
        page_size=_PAGE,
        index_k_format=index_k_format,
        index_k_layout="packed",
        index_heads=heads,
        head_dim=_DIM,
        topk=topk,
        logits_dtype=logits_dtype,
        q_dtype=torch.uint8 if index_k_format == "mxfp4" else torch.bfloat16,
        weights_dtype=logits_dtype if index_k_format == "mxfp4" else torch.bfloat16,
        slot_order="selection",
        batch_invariant=False,
        forced_initial_local=False,
        topk_layout="global_slots",
    )
    return dsa_ops.dsa_plan(
        config=decode_config, seq_lens_2d=rows, solution="deep_gemm"
    )


def _mxfp4_plane(keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``[slots, 128]`` keys as a packed ``[slots, 68]`` mxfp4 plane one page
    into a larger buffer, and the keys it dequantizes to."""
    packed = cache_pack(keys, "index", None).view(-1, _PAGE, 68)
    pages = torch.cat(
        (
            packed[:, :, :64].reshape(-1, _PAGE * 64),
            packed[:, :, 64:].reshape(-1, _PAGE * 4),
        ),
        dim=1,
    )
    buffer = torch.zeros(
        (pages.shape[0] + 1) * _PAGE * 68, device="cuda", dtype=torch.uint8
    )
    plane = buffer[_PAGE * 68 :].view(-1, 68)
    plane.copy_(pages.view(-1, 68))
    return plane, cache_unpack(packed.view(-1, 68), "index", None).float()


def _mxfp4_query(
    tokens: int, heads: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """mxfp4 query codes and scale words, and the queries they dequantize to."""
    q = torch.randn(tokens, heads, _DIM, device="cuda", dtype=torch.bfloat16) * 3
    codes, scales = dsa_ops.dsa_quantize_index_query_mxfp4(q)
    packed = cache_pack(q.reshape(-1, _DIM), "index", None)
    values = cache_unpack(packed, "index", None).float().view(tokens, heads, _DIM)
    return codes, scales, values


def _reference(values, weights, keys):
    dots = torch.einsum("thd,nd->thn", values, keys)
    return _SCALE * (torch.relu(dots) * weights[:, :, None]).sum(1)


def _assert_scores(got: torch.Tensor, want: torch.Tensor) -> None:
    assert (got - want).abs().max().item() <= 1e-5 * want.abs().max().item() + 1e-6


@pytest.fixture
def captured_logits(monkeypatch):
    """DeepGEMM's logits as both leaves hand them to the top-k."""
    logits = []
    widen = dsa_deep_gemm._widen_logits_rows

    def spy(scores):
        logits.append(scores.clone())
        return widen(scores)

    monkeypatch.setattr(dsa_deep_gemm, "_widen_logits_rows", spy)
    return logits


@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("q_len", [1, 4, 5])
def test_decode_scores(captured_logits, heads, q_len):
    torch.manual_seed(0)
    pages = 96
    plane, keys = _mxfp4_plane(
        torch.randn(pages * _PAGE, _DIM, device="cuda", dtype=torch.bfloat16),
    )
    seq_lens = torch.tensor([3000, 777, 4100, 64], device="cuda", dtype=torch.int32)
    table = torch.stack(
        [torch.randperm(pages, device="cuda")[:66] for _ in range(4)]
    ).to(torch.int32)
    q, q_scales, values = _mxfp4_query(4 * q_len, heads)
    weights = torch.rand(4 * q_len, heads, device="cuda")
    seq_lens_2d = seq_lens.repeat_interleave(q_len)[:, None].contiguous()
    plan = _decode_plan(
        seq_lens_2d.view(4, q_len),
        heads=heads,
        topk=2048,
        index_k_format="mxfp4",
        logits_dtype=torch.float32,
    )
    topk, counts = dsa_ops.dsa_decode_topk(
        q,
        weights,
        seq_lens,
        table,
        plan=plan,
        softmax_scale=_SCALE,
        index_k_cache=plane,
        q_scales=q_scales,
        seq_lens_2d=seq_lens_2d,
    )
    (logits,) = captured_logits
    offsets = torch.arange(_PAGE, device="cuda")
    for row in range(4 * q_len):
        req = row // q_len
        visible = int(seq_lens[req]) - (q_len - 1) + row % q_len
        slots = (table[req].long()[:, None] * _PAGE + offsets).reshape(-1)[:visible]
        want = _reference(values[row : row + 1], weights[row : row + 1], keys[slots])
        _assert_scores(logits[row, :visible], want[0])
        # Every selected slot is one of the row's visible slots.
        assert int(counts[row]) == min(2048, visible)
        chosen = topk[row, : int(counts[row])].long()
        assert torch.isin(chosen, slots).all()
    # An FP8 plane cannot satisfy the planned MXFP4 row layout.
    with pytest.raises(ValueError, match="index-K"):
        dsa_ops.dsa_decode_topk(
            q,
            weights,
            seq_lens,
            table,
            plan=plan,
            softmax_scale=_SCALE,
            q_scales=q_scales,
            index_k_cache=plane.new_empty((plane.shape[0], _DIM + 4)),
            seq_lens_2d=seq_lens_2d,
        )


@pytest.mark.parametrize("width", [5, 6])
def test_decode_grouped_bf16_scores_match_independent(captured_logits, width):
    torch.manual_seed(17)
    requests, heads, pages = 3, 32, 66
    plane, _ = _mxfp4_plane(
        torch.randn(requests * pages * _PAGE, _DIM, device="cuda", dtype=torch.bfloat16)
    )
    # A mixed batch can start at a nonzero offset in the decode buffer.
    storage = torch.zeros((requests + 2, pages), device="cuda", dtype=torch.int32)
    table = storage[1:-1]
    table.copy_(torch.randperm(requests * pages, device="cuda").view_as(table))
    rows = dsa_deep_gemm._logits_block_table(table, width)
    if pages % width == 0:
        assert rows.data_ptr() == table.data_ptr()
        assert torch.equal(rows[::width], table)
        # A slice without the guard row cannot back the final overlapping row.
        short = storage[2:]
        assert torch.equal(
            dsa_deep_gemm._logits_block_table(short, width),
            short.repeat_interleave(width, dim=0),
        )
    else:
        assert torch.equal(rows, table.repeat_interleave(width, dim=0))
    lengths = torch.tensor([3100, 777, 4100], device="cuda", dtype=torch.int32)
    q, scales, _ = _mxfp4_query(requests * width, heads)
    weights = torch.rand(requests * width, heads, device="cuda")

    def run(grouped):
        causal = (
            lengths[:, None]
            + torch.arange(1 - width, 1, device="cuda", dtype=torch.int32)
        ).clamp_min(0)
        _, counts = dsa_ops.dsa_decode_topk(
            q,
            weights,
            lengths if grouped else causal.reshape(-1),
            table if grouped else table.repeat_interleave(width, dim=0),
            softmax_scale=_SCALE,
            index_k_cache=plane,
            q_scales=scales,
            seq_lens_2d=causal.reshape(-1, 1),
            plan=_decode_plan(
                causal if grouped else causal.reshape(-1, 1),
                heads=heads,
                topk=2048,
                index_k_format="mxfp4",
                logits_dtype=torch.bfloat16,
            ),
        )
        return captured_logits[-1], counts

    run(True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        grouped_scores, grouped_counts = run(True)
    lengths.copy_(torch.tensor([3001, 0, 3999], device="cuda", dtype=torch.int32))
    table.copy_(table.flip(0))
    q.bitwise_xor_(1)
    graph.replay()
    independent_scores, independent_counts = run(False)
    causal = lengths[:, None] + torch.arange(
        1 - width, 1, device="cuda", dtype=torch.int32
    )
    causal = causal.clamp_min(0).reshape(-1, 1)
    valid = torch.arange(grouped_scores.shape[1], device="cuda") < causal
    torch.testing.assert_close(
        grouped_scores[valid], independent_scores[valid], rtol=0, atol=0
    )
    torch.testing.assert_close(grouped_counts, independent_counts, rtol=0, atol=0)


@pytest.mark.parametrize("heads", [32, 64])
def test_prefill_scores(captured_logits, heads):
    torch.manual_seed(1)
    pages, rows, tokens = 80, 3000, 300
    plane, keys = _mxfp4_plane(
        torch.randn(pages * _PAGE, _DIM, device="cuda", dtype=torch.bfloat16),
    )
    workspace = torch.randperm(pages * _PAGE, device="cuda")[:rows]
    q, q_scales, values = _mxfp4_query(tokens, heads)
    weights = torch.rand(tokens, heads, device="cuda")
    ends = torch.randint(1, rows + 1, (tokens,), device="cuda", dtype=torch.int32)
    starts = (ends // 3).to(torch.int32)
    dsa_ops.dsa_prefill_topk(
        q,
        weights,
        workspace,
        starts,
        ends,
        topk=2048,
        softmax_scale=_SCALE,
        batch_invariant=False,
        index_k_cache=plane,
        page_size=_PAGE,
        q_scales=q_scales,
        max_logits_bytes=None,
        candidate_lens_cpu=(ends - starts).cpu(),
        slot_order="selection",
        index_k_format="mxfp4",
        logits_dtype=torch.float32,
    )
    (logits,) = captured_logits
    # DeepGEMM's column j of a row scores workspace row starts[row] + j.
    columns = torch.arange(logits.shape[1], device="cuda")[None]
    live = columns < (ends - starts)[:, None]
    every_row = _reference(values, weights, keys[workspace])
    want = every_row.gather(1, (starts.long()[:, None] + columns).clamp(max=rows - 1))
    _assert_scores(torch.where(live, logits, 0.0), torch.where(live, want, 0.0))


@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("group", [1, 4, 6, 8])
def test_index_candidates_select_owned_top_scores(heads, group):
    torch.manual_seed(2)
    pages, columns, topk = 96, 66, 1024
    plane, keys = _mxfp4_plane(
        torch.randn(pages * _PAGE, _DIM, device="cuda", dtype=torch.bfloat16),
    )
    # This KVP rank owns every other page of each request; -1 marks the pages
    # other ranks own, and page 0 is the null page.
    table = torch.stack(
        [torch.randperm(pages - 1, device="cuda")[:columns] + 1 for _ in range(4)]
    ).to(torch.int32)
    table[:, 1::2] = -1
    table[1] = -1
    # ``group`` verify rows per request, each with its own causal length.
    requests = torch.tensor(
        [0, 1, 2, 3, -1], device="cuda", dtype=torch.int32
    ).repeat_interleave(group)
    causal_lens = torch.tensor(
        [n - (group - 1) + i for n in (3000, 777, 4100, 64, 40) for i in range(group)],
        device="cuda",
        dtype=torch.int32,
    )
    q, q_scales, values = _mxfp4_query(5 * group, heads)
    weights = torch.rand(5 * group, heads, device="cuda")
    inputs = (q, weights, plane, table, requests, causal_lens)
    planned = dsa_ops.plan_dsa_index_candidates(
        *inputs,
        page_size=_PAGE,
        index_k_format="mxfp4",
        logits_dtype=torch.float32,
        query_group_size=group,
    )
    assert planned.kernel == "deep_gemm_dsa_index_candidates_mxfp4"
    offsets, scores = dsa_ops.dsa_index_candidates(
        *inputs,
        page_size=_PAGE,
        topk=topk,
        softmax_scale=_SCALE,
        initial_tokens=0,
        local_tokens=0,
        solution=None,
        pages=planned,
        q_scales=q_scales,
        query_group_size=group,
        index_k_format="mxfp4",
        logits_dtype=torch.float32,
    )
    for row in range(5 * group):
        visible = torch.arange(int(causal_lens[row]), device="cuda")
        page = (
            table[int(requests[row])].long()[visible // _PAGE]
            if requests[row] >= 0
            else torch.full_like(visible, -1)
        )
        owned = visible[page >= 0]
        slots = page[page >= 0] * _PAGE + owned % _PAGE
        want = _reference(values[row : row + 1], weights[row : row + 1], keys[slots])[0]
        chosen = offsets[row].long()
        valid = chosen >= 0
        assert int(valid.sum()) == min(topk, owned.numel())
        assert torch.isneginf(scores[row][~valid]).all()
        # Every candidate is an owned, visible position carrying its score...
        where = torch.searchsorted(owned, chosen[valid])
        assert torch.equal(owned[where.clamp(max=owned.numel() - 1)], chosen[valid])
        if valid.any():
            _assert_scores(scores[row][valid], want[where])
        # ...and no position left out scores above the candidates.
        left_out = torch.ones_like(want, dtype=torch.bool)
        left_out[where] = False
        if left_out.any():
            tol = 1e-5 * want.abs().max().item() + 1e-6
            assert want[left_out].max() <= scores[row][valid].min() + tol


def test_grouped_candidate_plan_replays_causal_page_boundaries():
    """Grouped page tables retain new owned pages and per-query causal bounds."""
    torch.manual_seed(31)
    group, heads, topk = 6, 64, 1024
    plane, _ = _mxfp4_plane(
        torch.randn(96 * _PAGE, _DIM, device="cuda", dtype=torch.bfloat16)
    )
    table = torch.arange(1, 67, device="cuda", dtype=torch.int32).repeat(3, 1)
    table[:, 1::2] = -1
    table[1] = -1
    requests = torch.tensor(
        [0, 1, 2, -1], device="cuda", dtype=torch.int32
    ).repeat_interleave(group)
    lengths = torch.empty(requests.numel(), dtype=torch.int32, device="cuda")
    q, scales, _ = _mxfp4_query(requests.numel(), heads)
    weights = torch.rand(requests.numel(), heads, device="cuda", dtype=torch.bfloat16)

    def select(first, last, pages, width):
        return dsa_ops.dsa_index_candidates(
            q[first:last],
            weights[first:last],
            plane,
            table,
            requests[first:last],
            lengths[first:last],
            logits_dtype=torch.bfloat16,
            page_size=_PAGE,
            topk=topk,
            softmax_scale=_SCALE,
            initial_tokens=0,
            local_tokens=0,
            solution="deep_gemm",
            pages=pages,
            q_scales=scales[first:last],
            query_group_size=width,
            index_k_format="mxfp4",
        )

    def run():
        pages = dsa_ops.plan_dsa_index_candidates(
            q,
            weights,
            plane,
            table,
            requests,
            lengths,
            query_group_size=group,
            logits_dtype=torch.bfloat16,
            page_size=_PAGE,
            solution="deep_gemm",
            index_k_format="mxfp4",
        )
        full = select(0, requests.numel(), pages.rows(0, requests.numel()), group)
        partial = select(
            1, requests.numel() - 1, pages.rows(1, requests.numel() - 1), 1
        )
        return full, partial

    def set_lengths(ends):
        lengths.copy_(
            torch.tensor(
                [
                    max(0, end - group + 1 + offset)
                    for end in ends
                    for offset in range(group)
                ],
                device="cuda",
                dtype=torch.int32,
            )
        )

    set_lengths([4100, 4097, 65, 0])
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        full, partial = run()
    for ends in ([4100, 4097, 65, 0], [4097, 65, 129, 7], [65, 0, 4101, 0]):
        set_lengths(ends)
        graph.replay()
        for first, last, actual in (
            (0, requests.numel(), full),
            (1, requests.numel() - 1, partial),
        ):
            reference = select(first, last, None, 1)
            # BF16 scores can tie; either selection may choose any tied positions.
            assert torch.equal(
                actual[1].sort(dim=1).values, reference[1].sort(dim=1).values
            )
            live = actual[0] >= 0
            assert torch.all(
                actual[0][live] < lengths[first:last, None].expand_as(actual[0])[live]
            )


@pytest.mark.parametrize("index_k_format", ["fp8_scaled", "mxfp4"])
@pytest.mark.parametrize("mode", ["prefill", "decode", "candidates"])
def test_bf16_topk_reads_deep_gemm_logits(index_k_format, mode):
    import deep_gemm
    from tokenspeed_kernel.ops.attention.dsa.triton import quantize_index_query_weights
    from tokenspeed_kernel.ops.kvcache.index_k_scale import UNIT_UE8M0_X4

    torch.manual_seed(13)
    tokens, heads, slots, topk = 5, 32, 4096, 512
    q = torch.randn(tokens, heads, _DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(slots, _DIM, device="cuda", dtype=torch.bfloat16)
    weights = torch.rand(tokens, heads, device="cuda", dtype=torch.bfloat16)
    if index_k_format == "mxfp4":
        plane, _ = _mxfp4_plane(k)
        query, q_scales = dsa_ops.dsa_quantize_index_query_mxfp4(q)
        packed_k = cache_pack(k, "index", None)
        keys = (
            packed_k[:, :64].contiguous().view(torch.int8),
            packed_k[:, 64:].contiguous().view(torch.int32).flatten(),
        )
        query_values = query.view(torch.int8)
        query_scales = q_scales
        folded = (weights.float() * _SCALE).to(torch.bfloat16)
    else:
        query, q_scales = q, None
        query_values, folded = quantize_index_query_weights(q, weights, _SCALE)
        folded = folded.to(torch.bfloat16)
        query_scales = torch.full(
            (tokens, heads), UNIT_UE8M0_X4, device="cuda", dtype=torch.int32
        )
        keys = (
            k.to(torch.float8_e4m3fn),
            torch.full((slots,), UNIT_UE8M0_X4, device="cuda", dtype=torch.int32),
        )
        plane = torch.cat(
            (
                keys[0].view(torch.uint8).view(-1, _PAGE * _DIM),
                keys[1].view(torch.uint8).view(-1, _PAGE * 4),
            ),
            1,
        ).view(slots, -1)
    table = torch.arange(slots // _PAGE, device="cuda", dtype=torch.int32)[None]
    ends = torch.arange(slots - tokens + 1, slots + 1, device="cuda", dtype=torch.int32)
    starts = torch.zeros_like(ends)
    common = dict(
        page_size=_PAGE,
        topk=topk,
        softmax_scale=_SCALE,
        index_k_format=index_k_format,
        logits_dtype=torch.bfloat16,
    )
    if mode == "prefill":
        # Two requests share the workspace. Both number their keys from zero.
        ends[: tokens // 2] -= slots // 2
        starts[tokens // 2 :] = slots // 2
        reference = deep_gemm.fp8_fp4_mqa_logits(
            (query_values, query_scales),
            keys,
            folded,
            starts,
            ends,
            max_seqlen_k=slots,
        )
        selected, counts = dsa_ops.dsa_prefill_topk(
            query,
            weights,
            torch.arange(slots, device="cuda"),
            starts,
            ends,
            index_k_cache=plane,
            q_scales=q_scales,
            candidate_lens_cpu=(ends - starts).cpu(),
            max_logits_bytes=slots * 2 * 2,
            batch_invariant=False,
            slot_order="selection",
            solution="deep_gemm",
            **common,
        )
    else:
        row_ids = torch.arange(tokens, device="cuda", dtype=torch.int32)
        lengths = ends[:, None].contiguous()
        plan = deep_gemm.get_paged_mqa_logits_metadata(
            lengths,
            _PAGE,
            deep_gemm.get_num_sms(),
            indices=row_ids,
        )
        reference = deep_gemm.fp8_fp4_paged_mqa_logits(
            (query_values[:, None], query_scales[:, None]),
            plane.view(-1, _PAGE, 1, plane.shape[-1]),
            folded,
            lengths,
            table.expand(tokens, -1).contiguous(),
            plan,
            slots,
            indices=row_ids,
        )
        if mode == "decode":
            selected, counts = dsa_ops.dsa_decode_topk(
                query,
                weights,
                ends[-1:],
                table,
                index_k_cache=plane,
                q_scales=q_scales,
                seq_lens_2d=lengths,
                plan=_decode_plan(
                    ends.view(1, tokens),
                    heads=heads,
                    topk=topk,
                    index_k_format=index_k_format,
                    logits_dtype=torch.bfloat16,
                ),
                softmax_scale=_SCALE,
            )
        else:
            selected, scores = dsa_ops.dsa_index_candidates(
                query,
                weights,
                plane,
                table,
                torch.zeros_like(ends),
                ends,
                initial_tokens=0,
                local_tokens=0,
                solution="deep_gemm",
                q_scales=q_scales,
                **common,
            )
            counts = (selected >= 0).sum(1)
            torch.testing.assert_close(
                scores, reference.gather(1, selected.long()), rtol=0, atol=0
            )
    assert reference.dtype == torch.bfloat16
    assert torch.all(counts == topk)
    visible = (ends - starts)[:, None]
    assert torch.all((selected >= 0) & (selected < visible))
    ordered = selected.sort(1).values
    assert torch.all(ordered[:, 1:] != ordered[:, :-1])
    reference = reference.masked_fill(
        torch.arange(reference.shape[1], device="cuda")[None] >= visible,
        -float("inf"),
    )
    if mode == "candidates":
        reference[:, :_PAGE] = -float("inf")  # Page zero is the reserved null page.
    got = reference.gather(1, selected.long()).sort(1).values
    want = reference.topk(topk, dim=1).values.sort(1).values
    torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["prefill", "decode", "candidates"])
def test_bf16_logits_cannot_override_an_fp32_only_scorer(mode):
    q = torch.empty(1, 32, _DIM, device="cuda", dtype=torch.bfloat16)
    weights = torch.empty(1, 32, device="cuda")
    cache = torch.empty(_PAGE, 132, device="cuda", dtype=torch.uint8)
    lengths = torch.ones(1, device="cuda", dtype=torch.int32)
    table = torch.ones(1, 1, device="cuda", dtype=torch.int32)
    common = dict(
        logits_dtype=torch.bfloat16, topk=512, softmax_scale=1.0, page_size=_PAGE
    )
    with pytest.raises(NoKernelFoundError, match="logits_dtype"):
        if mode == "prefill":
            dsa_ops.dsa_prefill_topk(
                q,
                weights,
                table.flatten().long(),
                lengths - 1,
                lengths,
                index_k_cache=cache,
                batch_invariant=False,
                slot_order="selection",
                override="triton_dsa_prefill_topk_fp8",
                **common,
            )
        elif mode == "decode":
            make_dsa_decode_plan(
                q,
                weights,
                lengths,
                cache,
                page_size=_PAGE,
                topk=512,
                logits_dtype=torch.bfloat16,
                batch_invariant=False,
                slot_order="selection",
                override="triton_dsa_decode_topk_fp8",
            )
        else:
            from tokenspeed_kernel.selection import kernel_override

            with kernel_override(
                "attention",
                "dsa_index_candidates",
                "triton_dsa_sharded_index_candidates",
            ):
                dsa_ops.dsa_index_candidates(
                    q,
                    weights,
                    cache,
                    table,
                    lengths - 1,
                    lengths,
                    initial_tokens=0,
                    local_tokens=0,
                    solution=None,
                    **common,
                )


@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["prefill", "decode", "candidates"])
def test_mxfp4_prefolded_weights_skip_combine_and_match_raw(logits_dtype, mode):
    """Pre-folded weights (softmax_scale=1.0, contiguous logits_dtype) match
    raw weights bit for bit and skip the standalone combine_topk_weights launch."""
    torch.manual_seed(23)
    tokens, heads, slots, topk = 4, 32, 4096, 512
    q = torch.randn(tokens, heads, _DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(slots, _DIM, device="cuda", dtype=torch.bfloat16)
    # Non-contiguous column view, like a split of wk_weights_proj.
    raw_backing = torch.rand(tokens, heads + 16, device="cuda", dtype=torch.bfloat16)
    weights = raw_backing[:, 16:]
    plane, _ = _mxfp4_plane(k)
    folded = torch.empty((tokens, heads), dtype=logits_dtype, device="cuda")
    query, q_scales = dsa_ops.dsa_quantize_index_query_mxfp4(
        q,
        query_weights=weights,
        weights_out=folded,
        softmax_scale=_SCALE,
    )
    table = torch.arange(slots // _PAGE, device="cuda", dtype=torch.int32)[None]
    ends = torch.arange(slots - tokens + 1, slots + 1, device="cuda", dtype=torch.int32)
    starts = torch.zeros_like(ends)
    lengths = ends[:, None].contiguous()
    if mode == "decode":
        plan = _decode_plan(
            ends.view(1, tokens),
            heads=heads,
            topk=topk,
            index_k_format="mxfp4",
            logits_dtype=logits_dtype,
        )

    def run(w, scale):
        common = dict(
            page_size=_PAGE,
            topk=topk,
            softmax_scale=scale,
            index_k_format="mxfp4",
            logits_dtype=logits_dtype,
        )
        if mode == "prefill":
            return dsa_ops.dsa_prefill_topk(
                query,
                w,
                torch.arange(slots, device="cuda"),
                starts,
                ends,
                index_k_cache=plane,
                q_scales=q_scales,
                candidate_lens_cpu=ends.cpu(),
                batch_invariant=False,
                slot_order="selection",
                solution="deep_gemm",
                **common,
            )
        if mode == "decode":
            return dsa_ops.dsa_decode_topk(
                query,
                w,
                ends[-1:],
                table,
                index_k_cache=plane,
                q_scales=q_scales,
                seq_lens_2d=lengths,
                plan=plan,
                softmax_scale=scale,
            )
        return dsa_ops.dsa_index_candidates(
            query,
            w,
            plane,
            table,
            torch.zeros_like(ends),
            ends,
            initial_tokens=0,
            local_tokens=0,
            solution="deep_gemm",
            q_scales=q_scales,
            **common,
        )

    want_a, want_b = run(weights, _SCALE)
    assert mxfp4_scoring_weights(folded, 1.0, logits_dtype) is folded
    got_a, got_b = run(folded, 1.0)
    # Check the folded weights themselves are bit-identical to combine_topk_weights;
    # top-k output order and BF16 threshold ties are non-deterministic in GVR top-k.
    expected_folded = combine_topk_weights(
        weights,
        None,
        _SCALE,
        out=torch.empty((tokens, heads), dtype=logits_dtype, device="cuda"),
    )
    assert torch.equal(folded, expected_folded)
    if mode == "candidates":
        # Candidate rows are returned in unsorted top-k order; sort both by slot.
        got_order = got_a.argsort(dim=1)
        want_order = want_a.argsort(dim=1)
        if logits_dtype == torch.float32:
            assert torch.equal(got_a.gather(1, got_order), want_a.gather(1, want_order))
            assert torch.equal(got_b.gather(1, got_order), want_b.gather(1, want_order))
        else:
            # BF16 logits tie at the threshold; verify the same score multiset.
            assert torch.equal(got_b.sort(dim=1).values, want_b.sort(dim=1).values)
    else:
        assert torch.equal(got_b, want_b)
        if logits_dtype == torch.float32:
            assert torch.equal(got_a.sort(1).values, want_a.sort(1).values)


def test_gather_index_k_workspace():
    """Fused workspace gather matches fancy indexing, including mid-arena planes
    and page offsets past 2**31 bytes, without recompiling across slot counts."""
    from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
        _gather_index_k_workspace_kernel,
    )
    from tokenspeed_kernel.ops.attention.dsa.triton import gather_index_k_workspace
    from utils import assert_no_triton_compile, move_pages_past_int32

    torch.manual_seed(31)
    pages_count = 12
    for code_bytes in (64, 128):
        row_bytes = code_bytes + 4
        backing = torch.randint(
            0,
            256,
            ((pages_count + 2) * _PAGE * row_bytes,),
            dtype=torch.uint8,
            device="cuda",
        )
        # Plane starts one page into a larger arena buffer.
        plane = backing[_PAGE * row_bytes : (pages_count + 1) * _PAGE * row_bytes].view(
            pages_count, _PAGE * row_bytes
        )
        slots = torch.randperm(pages_count * _PAGE, device="cuda")[:333].to(torch.int32)
        got_codes, got_scales = gather_index_k_workspace(
            plane, slots, page_size=_PAGE, code_bytes=code_bytes
        )
        p, r = slots.long() // _PAGE, slots.long() % _PAGE
        want_codes = torch.as_strided(
            plane, (pages_count, _PAGE, code_bytes), (plane.stride(0), code_bytes, 1)
        )[p, r]
        want_scales = (
            torch.as_strided(
                plane,
                (pages_count, _PAGE, 4),
                (plane.stride(0), 4, 1),
                plane.storage_offset() + _PAGE * code_bytes,
            )[p, r]
            .view(torch.int32)
            .squeeze(-1)
        )
        assert torch.equal(got_codes, want_codes)
        assert torch.equal(got_scales, want_scales)

        # Varying slot counts and far pages past 2**31 bytes must not recompile or overflow.
        (far_pool,), first = move_pages_past_int32(
            (plane,), torch.zeros(1, dtype=torch.int64)
        )
        first = int(first)
        assert first * _PAGE * row_bytes > 2**31
        far_slots = slots[:117].to(torch.int64) + first * _PAGE
        with assert_no_triton_compile(_gather_index_k_workspace_kernel):
            far_codes, far_scales = gather_index_k_workspace(
                far_pool, far_slots, page_size=_PAGE, code_bytes=code_bytes
            )
        assert torch.equal(far_codes, want_codes[:117])
        assert torch.equal(far_scales, want_scales[:117])


def test_decode_caches_request_rows():
    """_request_rows caches per (device, group_size) and reuses the buffer."""
    device = torch.device("cuda")
    q_len, rows = 4, 12
    r1 = dsa_deep_gemm._request_rows(rows, device, q_len)
    r2 = dsa_deep_gemm._request_rows(rows, device, q_len)
    assert r1 is not None and r2 is not None
    assert r1.data_ptr() == r2.data_ptr()
    assert r1.tolist() == [i // q_len for i in range(rows)]


@pytest.mark.parametrize("weights_dtype", [torch.float32, torch.bfloat16])
def test_mxfp4_index_query_pack(weights_dtype):
    """Query-only packers match the index-K codec for strided projections."""
    from tokenspeed_kernel.ops.attention.dsv41.triton import pack_index_queries
    from utils import assert_no_cute_compile

    def check(tokens, padding):
        q = torch.randn(tokens, 32 + padding, 128, device="cuda", dtype=torch.bfloat16)[
            :, :32
        ]
        q[0, 0, :32] = 0
        q[1, 0, :2] = torch.inf
        q[0, 0, :8] = torch.tensor(
            [-0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 6.0], device="cuda"
        )
        weights = torch.randn(
            tokens, 32 + padding, device="cuda", dtype=torch.bfloat16
        )[:, padding:]
        expected = pack_index_queries(q)
        bare = dsa_ops.dsa_quantize_index_query_mxfp4(q)
        assert torch.equal(bare[0], expected[0])
        assert torch.equal(bare[1], expected[1])
        folded = torch.empty((tokens, 32), device="cuda", dtype=weights_dtype)
        codes, scales = dsa_ops.dsa_quantize_index_query_mxfp4(
            q, query_weights=weights, weights_out=folded, softmax_scale=_SCALE
        )
        assert torch.equal(codes, expected[0])
        assert torch.equal(scales, expected[1])
        assert torch.equal(folded, (weights.float() * _SCALE).to(weights_dtype))

    check(1024, 0)
    with assert_no_cute_compile():
        check(2, 1)
        check(1027, 3)


@pytest.mark.parametrize("weights_dtype", [torch.float32, torch.bfloat16])
def test_mxfp4_pack_and_write_weights_out_no_recompile(weights_dtype):
    """The fused launch matches separate packing and scatter across row pitches."""
    from tokenspeed_kernel.ops.attention.dsv41 import triton as dsv41_triton
    from tokenspeed_kernel.ops.kvcache.triton import index_k_layernorm_fp8_scatter
    from utils import (
        assert_no_cute_compile,
        assert_no_triton_compile,
        move_pages_past_int32,
    )

    torch.manual_seed(41)
    heads = 32
    reference = torch.full((1, _PAGE * 68), 0xA5, dtype=torch.uint8, device="cuda")
    (plane,), first = move_pages_past_int32(
        (reference,), torch.zeros(1, dtype=torch.int64)
    )
    gamma = torch.randn(_DIM, dtype=torch.float32, device="cuda")
    beta = torch.randn_like(gamma)

    def run_both(tokens: int, extra_cols: int):
        q = torch.randn(
            tokens, heads + extra_cols, _DIM, dtype=torch.bfloat16, device="cuda"
        )[:, :heads]
        q[0, 0, :8] = torch.tensor(
            [-0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 6], device="cuda"
        )
        k = torch.randn(tokens, _DIM, dtype=torch.bfloat16, device="cuda")
        weights = torch.randn(
            tokens, heads + extra_cols, dtype=torch.bfloat16, device="cuda"
        )[:, extra_cols:]
        slots = torch.arange(tokens, dtype=torch.int64, device="cuda")
        out_pack = torch.empty((tokens, heads), dtype=weights_dtype, device="cuda")
        out_write = torch.empty((tokens, heads), dtype=weights_dtype, device="cuda")
        packed = dsv41_triton.pack_index_queries(
            q, query_weights=weights, weights_out=out_pack, softmax_scale=_SCALE
        )
        mask = slots % 3 != 1
        index_k_layernorm_fp8_scatter(
            reference,
            k,
            gamma,
            beta,
            slots,
            eps=1e-6,
            page_size=_PAGE,
            group_size=32,
            write_mask=mask,
            index_k_format="mxfp4",
        )
        fused = dsv41_triton.index_k_layernorm_scatter_and_pack_query(
            plane,
            k,
            gamma,
            beta,
            slots + int(first) * _PAGE,
            q,
            eps=1e-6,
            page_size=_PAGE,
            write_mask=mask,
            query_weights=weights,
            weights_out=out_write,
            softmax_scale=_SCALE,
        )
        assert torch.equal(plane[-1], reference[0])
        assert torch.equal(fused[0], packed[0])
        assert torch.equal(fused[1], packed[1])
        assert torch.equal(out_pack, out_write)

    # Warm once before sweeping varying token counts and weight row strides.
    run_both(4, 16)
    with assert_no_cute_compile(), assert_no_triton_compile(
        dsv41_triton._pack_index_queries,
        dsv41_triton._index_k_write_pack_query_kernel,
    ):
        for tokens, extra_cols in ((1, 3), (7, 17), (16, 0), (25, 29)):
            run_both(tokens, extra_cols)
