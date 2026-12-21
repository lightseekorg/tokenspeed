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

"""Ordered FP8 paged decode top-k against an FP32 reference and a sort oracle.

Logits must match the FP32 reference of the DeepGEMM leaf's contract (the
head-weighted ReLU scores of the dequantized keys, non-finite values scrubbed)
on every row's causal window. Selections must equal the head of each window's
stable descending sort of the kernel's own logits (ties to the lowest
positions), in ascending position, mapped through the block table, with a
``-1`` tail and the counts; every output entry is checked against a planted
sentinel. Block tables are shuffled so slot order differs from position order.
"""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_cute_compile, is_nvidia, move_pages_past_int32

if not is_nvidia():
    pytest.skip("requires an NVIDIA GPU", allow_module_level=True)
pytest.importorskip("cutlass")
from ops import test_attention_dsa  # noqa: E402
from tokenspeed_kernel import (  # noqa: E402
    compile_monitor,
    platform,
    selection,
    signature,
)
from tokenspeed_kernel.ops.attention import dsa  # noqa: E402
from tokenspeed_kernel.ops.attention.dsa import paged_topk, trtllm_cutedsl  # noqa: E402
from tokenspeed_kernel.ops.attention.dsa._triton import (  # noqa: E402
    topk as dsa_triton_topk,
)
from tokenspeed_kernel.ops.kvcache.index_k_scale import (  # noqa: E402
    decode_index_k_scale,
    index_k_scale_dtype,
    index_k_scale_ue8m0,
)

if (
    not platform.ArchVersion(10, 0)
    <= platform.current_platform().arch_version
    <= platform.ArchVersion(10, 7)
):
    pytest.skip("requires SM100 to SM107", allow_module_level=True)

if trtllm_cutedsl._paged_mqa is None:
    pytest.skip("requires the TRT-LLM paged scorer", allow_module_level=True)
if torch.float32 not in paged_topk.DETERMINISTIC_DECODE_DTYPES:
    pytest.skip("requires deterministic FP32 top-k", allow_module_level=True)

PAGE = 64
HEADS = 32
DIM = 128
TOPK = 2048
SOFTMAX_SCALE = DIM**-0.5 * HEADS**-0.5
SENTINEL = 0x5A5A5A5A
LEAF = "trtllm_cutedsl_dsa_decode_topk_fp8"


def _case(lengths, q_len, *, seed, extra_pages=3, zero_keys=False):
    """Queries, BF16 weights, a packed plane and its page table.

    The plane holds random keys, or all zero, with each request on shuffled
    pages; the page table is padded with unused columns.
    """
    generator = torch.Generator(device="cuda").manual_seed(seed)
    requests = len(lengths)
    pages_per = [max(1, -(-length // PAGE)) for length in lengths]
    width = max(pages_per) + extra_pages
    pages = sum(pages_per) + 1
    keys = torch.randn(
        pages * PAGE, DIM, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    if zero_keys:
        keys.zero_()
    cache, _ = test_attention_dsa._pack_index_k_cache(keys, PAGE)
    order = torch.randperm(pages, device="cuda", generator=generator).to(torch.int32)
    table = torch.zeros(requests, width, dtype=torch.int32, device="cuda")
    used = 0
    for r, count in enumerate(pages_per):
        table[r, :count] = order[used : used + count]
        used += count
    tokens = requests * q_len
    q = torch.randn(
        tokens, HEADS, DIM, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    weights = torch.randn(
        tokens, HEADS, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    seq_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    return dict(
        q=q, weights=weights, seq_lens=seq_lens, table=table, cache=cache, q_len=q_len
    )


def _row_lengths(seq_lens, q_len, width):
    offsets = torch.arange(1 - q_len, 1, device=seq_lens.device, dtype=torch.int32)
    rows = (seq_lens[:, None] + offsets).reshape(-1)
    return rows.clamp(0, width * PAGE)


def _reference_logits(q_fp8, folded, seq_lens, table, cache, q_len):
    """Scrubbed FP32 reference logits ``[tokens, block-table capacity]``.

    Each row's head-weighted ReLU scores of its E4M3 query against its
    request's keys, in the kernels' order: exact dot products of the E4M3
    codes, ReLU as ``x + |x|``, weighted and summed over the heads in FP32,
    halved, and only then scaled by the key's scale. An overflowing head
    weight thus turns +inf exactly where theirs does; NaN and +inf are
    scrubbed to -inf by the FP32 scorer.
    """
    keys, words = _planes(cache)
    scales = decode_index_k_scale(words.contiguous()).reshape(-1)
    codes = keys.view(torch.float8_e4m3fn).double().view(-1, DIM)
    width = table.shape[1]
    offsets = torch.arange(PAGE, device="cuda")
    logits = torch.empty((q_fp8.shape[0], width * PAGE), device="cuda")
    for row in range(q_fp8.shape[0]):
        pages = table[row // q_len].long()
        slots = (pages[:, None] * PAGE + offsets).reshape(-1)
        doubled = 2 * torch.relu(q_fp8[row].double() @ codes[slots].T).float()
        weighted = (folded[row].float()[:, None] * doubled).sum(0)
        logits[row] = weighted * 0.5 * scales[slots]
    logits.nan_to_num_(nan=-torch.inf, posinf=-torch.inf, neginf=-torch.inf)
    return logits


def _plan(case, *, slot_order, batch_invariant):
    rows = case["seq_lens"][:, None].expand(-1, case["q_len"]).contiguous()
    decode_config = dsa.DSADecodeTopKConfig(
        page_size=PAGE,
        index_k_format="fp8_scaled",
        index_k_layout="packed",
        index_heads=HEADS,
        head_dim=DIM,
        topk=TOPK,
        q_dtype=torch.bfloat16,
        weights_dtype=torch.bfloat16,
        slot_order=slot_order,
        batch_invariant=batch_invariant,
        forced_initial_local=False,
        topk_layout="global_slots",
        logits_dtype=torch.float32,
    )
    return dsa.dsa_plan(config=decode_config, seq_lens_2d=rows)


def _paged(case, cache=None, table=None):
    """Run the facade and independently score its inputs for the sort oracle."""
    if cache is not None:
        case = dict(case, cache=cache, table=table)
    q_fp8, folded = dsa_triton_topk.quantize_index_query_weights(
        case["q"], case["weights"], SOFTMAX_SCALE
    )
    plan = _plan(case, slot_order="sorted", batch_invariant=False)
    capacity = case["table"].shape[1] * PAGE
    logits = trtllm_cutedsl._paged_mqa.fp8_paged_mqa_logits(
        q_fp8,
        case["cache"].view(-1, PAGE * (DIM + 4)),
        folded,
        case["table"],
        case["seq_lens"],
        page_size=PAGE,
        q_len_per_req=case["q_len"],
        max_seq_len=capacity,
        logits_dtype=torch.float32,
        kv_scale_is_ue8m0=index_k_scale_ue8m0(),
        num_sms=platform.current_platform().sm_count,
        enable_pdl=platform.pdl_enabled(),
        arch=trtllm_cutedsl._trtllm_arch_tag(),
        schedule_meta=plan.schedule,
    )
    out, lens = _facade(case, q_fp8, folded, 1.0)
    return out, lens, logits[:, :capacity], q_fp8, folded


def _oracle(reference, seq_lens, table, q_len):
    """The head of each causal window's stable descending sort, and the counts.

    The head comes in ascending position, as slots with a -1 tail.
    """
    width = table.shape[1]
    row_lengths = _row_lengths(seq_lens, q_len, width).tolist()
    tokens = len(row_lengths)
    slots = torch.full((tokens, TOPK), -1, dtype=torch.int32, device="cuda")
    lens = torch.tensor(
        [min(length, TOPK) for length in row_lengths], dtype=torch.int32, device="cuda"
    )
    for row, length in enumerate(row_lengths):
        if length <= TOPK:
            positions = torch.arange(length, device="cuda")
        else:
            order = torch.sort(reference[row, :length], descending=True, stable=True)
            positions = order.indices[:TOPK].sort().values
        pages = table[row // q_len, positions // PAGE]
        slots[row, : positions.numel()] = (pages * PAGE + positions % PAGE).to(
            torch.int32
        )
    return slots, lens


def _check_selection(case, out, lens, reference, table=None):
    table = case["table"] if table is None else table
    expected, expected_lens = _oracle(reference, case["seq_lens"], table, case["q_len"])
    assert torch.equal(lens, expected_lens)
    assert torch.equal(out, expected)


def _check_logits(case, logits, reference):
    lengths = _row_lengths(case["seq_lens"], case["q_len"], case["table"].shape[1])
    for row, length in enumerate(lengths.tolist()):
        torch.testing.assert_close(
            logits[row, :length], reference[row, :length], rtol=1e-3, atol=1e-3
        )


# Empty and short rows, the top-k boundary and long paged histories.
_LENGTHS = {
    1: [0, 1, 300, 2048, 2049, 4111, 32767, 40000, 131077],
    2: [2049, 2048, 9000, 1],
    3: [2049, 7000, 2],
    4: [2050, 2051, 40001, 3],
    5: [2052, 4, 12000],
    6: [2053, 70000, 6],
    7: [2054, 0, 33000],
    8: [2055, 2048 + 7, 5000, 131080, 3],
}


@pytest.mark.parametrize("q_len", sorted(_LENGTHS))
def test_logits_match_the_reference(q_len) -> None:
    case = _case(_LENGTHS[q_len], q_len, seed=10 + q_len)
    _, _, logits, q_fp8, folded = _paged(case)
    reference = _reference_logits(
        q_fp8, folded, case["seq_lens"], case["table"], case["cache"], q_len
    )
    _check_logits(case, logits, reference)


@pytest.mark.parametrize("q_len", sorted(_LENGTHS))
def test_selection_matches_the_sorted_oracle(q_len) -> None:
    case = _case(_LENGTHS[q_len], q_len, seed=20 + q_len)
    out, lens, logits, _, _ = _paged(case)
    _check_selection(case, out, lens, logits)


@pytest.mark.parametrize("q_len", [1, 8])
def test_table_shorter_than_topk_selects_the_entire_causal_window(q_len) -> None:
    case = _case([0, 2, 100], q_len, seed=30 + q_len)
    out, lens = _facade(case, case["q"], case["weights"], SOFTMAX_SCALE)
    _check_selection(case, out, lens, None)


def _facade(case, q, weights, softmax_scale, **kwargs):
    """The default facade's slots and counts over sentinel-filled outputs."""
    tokens = q.shape[0]
    out = torch.full((tokens, TOPK), SENTINEL, dtype=torch.int32, device="cuda")
    lens = torch.full((tokens,), SENTINEL, dtype=torch.int32, device="cuda")
    dsa.dsa_decode_topk(
        q,
        weights,
        case["seq_lens"],
        case["table"],
        softmax_scale=softmax_scale,
        index_k_cache=case["cache"],
        seq_lens_2d=None,
        plan=_plan(case, slot_order="sorted", batch_invariant=False),
        out=out,
        lens_out=lens,
        **kwargs,
    )
    return out, lens


@pytest.mark.parametrize("q_len", [1, 8])
def test_prequantized_queries_select_like_the_bf16_ones(q_len) -> None:
    """Prequantized E4M3 queries select exactly what the BF16 queries select.

    The E4M3 queries take unit scales and the weights carry their scales and
    the score scale (the index-K write's output); the leaf quantizes the BF16
    queries itself.
    """
    case = _case([2100, 37000, 5], q_len, seed=110 + q_len)
    q_fp8, folded = dsa_triton_topk.quantize_index_query_weights(
        case["q"], case["weights"], SOFTMAX_SCALE
    )
    bf16_out, bf16_lens = _facade(case, case["q"], case["weights"], SOFTMAX_SCALE)
    out, lens = _facade(case, q_fp8, folded, 1.0)
    assert torch.equal(out, bf16_out) and torch.equal(lens, bf16_lens)
    _, _, logits, _, _ = _paged(case)
    _check_selection(case, out, lens, logits)


def test_prequantized_queries_take_unit_scales_only() -> None:
    """The weights must already carry the score scale and the query scales."""
    case = _case([2100, 3000], 2, seed=120)
    q_fp8, folded = dsa_triton_topk.quantize_index_query_weights(
        case["q"], case["weights"], SOFTMAX_SCALE
    )
    with pytest.raises(ValueError, match="unit scales"):
        _facade(case, q_fp8, folded, SOFTMAX_SCALE)
    with pytest.raises(ValueError, match="unit scales"):
        _facade(case, q_fp8, torch.cat((folded, folded), dim=1)[:, :HEADS], 1.0)
    with pytest.raises(TypeError, match="q_scales"):
        _facade(case, q_fp8, folded, 1.0, q_scales=torch.ones_like(folded))


def _planes(cache):
    """Views of the packed plane's FP8 key bytes and FP32 scales.

    The keys are ``[pages, 64, 128]`` and the scales ``[pages, 64]``; each page
    holds its keys, then their scales.
    """
    pages = cache.view(-1, PAGE * (DIM + 4))
    keys = pages[:, : PAGE * DIM].view(-1, PAGE, DIM)
    scales = pages[:, PAGE * DIM :].view(index_k_scale_dtype())
    return keys, scales


def _slot(table, request, position):
    return int(table[request, position // PAGE]) * PAGE + position % PAGE


@pytest.mark.parametrize("length", [2600, 9000, 45000])
def test_equal_logits_select_the_lowest_positions(length) -> None:
    """With all-zero scores, the first K keys win."""
    case = _case([length, 2100], 2, seed=51, zero_keys=True)
    out, lens, logits, _, _ = _paged(case)
    _check_selection(case, out, lens, logits)


@pytest.mark.parametrize("length", [6000, 50000])
def test_ties_at_the_threshold_go_to_the_lowest_positions(length) -> None:
    """Tied copies of a key at the threshold go to the lowest positions.

    A key copied to 300 positions scores identically everywhere; copies of the
    key ranked near K straddle the threshold, so only the lowest copies are
    taken.
    """
    generator = torch.Generator(device="cuda").manual_seed(61)
    case = _case([length], 1, seed=62)
    _, _, logits, _, _ = _paged(case)
    ranked = torch.sort(logits[0, :length], descending=True, stable=True).indices
    source = int(ranked[TOPK - 100])
    copies = torch.randperm(length, device="cuda", generator=generator)[:300]
    keys, scales = _planes(case["cache"])
    source_page, source_offset = divmod(_slot(case["table"], 0, source), PAGE)
    key_bytes = keys[source_page, source_offset].clone()
    scale = scales[source_page, source_offset].clone()
    for position in copies.tolist():
        page, offset = divmod(_slot(case["table"], 0, position), PAGE)
        keys[page, offset] = key_bytes
        scales[page, offset] = scale
    out, lens, logits, q_fp8, folded = _paged(case)
    reference = _reference_logits(
        q_fp8, folded, case["seq_lens"], case["table"], case["cache"], 1
    )
    _check_logits(case, logits, reference)
    tied = logits[0, :length] == logits[0, source]
    assert int(tied.sum()) >= 300
    _check_selection(case, out, lens, logits)


def test_nonfinite_logits_score_minus_infinity() -> None:
    """NaN and +inf logits score -inf.

    NaN keys and an overflowing head weight produce non-finite scores; the
    FP32 scorer stores -inf, and rows with fewer than K finite keys take the
    lowest -inf positions.
    """
    generator = torch.Generator(device="cuda").manual_seed(71)
    case = _case([3000, 2600, 40000], 2, seed=72)
    keys, _ = _planes(case["cache"])
    # E4M3 NaN (0x7F) in the first byte of most of request 0's keys.
    pages = case["table"][0, : -(-3000 // PAGE)].long()
    nan_keys = torch.rand(pages.numel(), PAGE, device="cuda", generator=generator)
    first_bytes = keys[pages, :, 0]
    keys[pages, :, 0] = torch.where(
        nan_keys < 0.7, torch.full_like(first_bytes, 0x7F), first_bytes
    )
    # Request 2's first row: one huge head weight overflows its logits.
    case["weights"][4, 0] = 3.0e38
    out, lens, logits, q_fp8, folded = _paged(case)
    reference = _reference_logits(
        q_fp8, folded, case["seq_lens"], case["table"], case["cache"], 2
    )
    assert bool(torch.isneginf(reference[0, :2999]).any())
    _check_logits(case, logits, reference)
    _check_selection(case, out, lens, logits)


def test_far_pages_past_int32_offsets() -> None:
    """Pages placed past 2**31 bytes of the plane score and select as near."""
    q_len = 2
    case = _case([2300, 9000], q_len, seed=81)
    _, near_lens, _, q_fp8, folded = _paged(case)
    pages = case["cache"].shape[0] // PAGE
    (pool,), table = move_pages_past_int32(
        (case["cache"].view(pages, -1),), case["table"]
    )
    far_cache = pool.view(-1, DIM + 4)
    assert int(table.min()) * PAGE * (DIM + 4) > 2**31
    out, lens, logits, *_ = _paged(case, cache=far_cache, table=table)
    reference = _reference_logits(
        q_fp8, folded, case["seq_lens"], case["table"], case["cache"], q_len
    )
    _check_logits(case, logits, reference)
    _check_selection(case, out, lens, logits, table=table)
    assert torch.equal(lens, near_lens)


def test_no_recompile_across_batch_shapes() -> None:
    for q_len in (1, 8):
        _paged(_case([2100, 30], q_len, seed=90 + q_len))
    # Unseen page capacities use the prewarmed GVR prefill plans in serving.
    compile_monitor.mark_serving()
    try:
        with assert_no_cute_compile():
            for q_len, lengths, extra_pages in (
                (1, [5, 2049, 7000, 33000, 90], 1),
                (1, [2500], 40),
                (8, [2100, 3000, 12], 2),
                (8, [2055] * 9, 7),
            ):
                case = _case(lengths, q_len, seed=95, extra_pages=extra_pages)
                out, lens, logits, _, _ = _paged(case)
                _check_selection(case, out, lens, logits)
    finally:
        compile_monitor.reopen_startup(())


@pytest.mark.parametrize("q_len", [1, 8])
def test_graph_replay_follows_new_lengths_and_queries(q_len) -> None:
    case = _case([2200, 9000, 1500], q_len, seed=100 + q_len, extra_pages=40)
    tokens = case["q"].shape[0]
    out = torch.full((tokens, TOPK), SENTINEL, dtype=torch.int32, device="cuda")
    lens = torch.full((tokens,), SENTINEL, dtype=torch.int32, device="cuda")

    def run():
        dsa.dsa_decode_topk(
            case["q"],
            case["weights"],
            case["seq_lens"],
            case["table"],
            softmax_scale=SOFTMAX_SCALE,
            index_k_cache=case["cache"],
            seq_lens_2d=None,
            plan=_plan(case, slot_order="sorted", batch_invariant=True),
            out=out,
            lens_out=lens,
        )

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    # New lengths cross the bypass both ways and grow within the table.
    case["seq_lens"].copy_(
        torch.tensor([1900, 9500, 4000], dtype=torch.int32, device="cuda")
    )
    case["q"].mul_(-0.5)
    out.fill_(SENTINEL)
    lens.fill_(SENTINEL)
    graph.replay()
    torch.cuda.synchronize()
    _, _, logits, _, _ = _paged(case)
    _check_selection(case, out, lens, logits)


def test_bf16_and_writer_queries_select_the_same_paged_scorer() -> None:
    bf16_signature = signature.format_signature(
        q=signature.dense_tensor_format(torch.bfloat16),
        weights=signature.dense_tensor_format(torch.bfloat16),
    )
    traits = {
        "q_len": 8,
        "logits_dtype": torch.float32,
        "index_heads": HEADS,
        "head_dim": DIM,
        "page_size": PAGE,
        "topk": TOPK,
        "index_k_format": "fp8_scaled",
        "index_k_layout": "packed",
    }
    default = selection.select_kernel(
        "attention", "dsa_decode_topk", bf16_signature, traits=traits
    )
    writer = selection.select_kernel(
        "attention",
        "dsa_decode_topk",
        signature.format_signature(
            q=signature.dense_tensor_format(torch.float8_e4m3fn),
            weights=signature.dense_tensor_format(torch.float32),
        ),
        traits=traits,
    )
    assert default.name == writer.name == LEAF
    with pytest.raises(selection.NoKernelFoundError):
        selection.select_kernel(
            "attention",
            "dsa_decode_topk",
            bf16_signature,
            traits=traits,
            solution="cute_dsl",
        )
