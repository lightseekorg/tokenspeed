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

"""Check the CuTe DSL KVP decode candidates against the DeepGEMM candidates.

Both score the same FP32 logits over a rank's compact owned pages, so every
row's sorted candidate scores must match bit for bit, and so must the
positions above the row's k-th score; ties at it may resolve differently, in
equal number. A row that fits the top-k over every rank keeps all its local
keys, scored 0. Rows of 1, 4, 6 and 8 per request, skewed ownership, short and
empty rows, and a send buffer's rows as the scores' storage. The DeepGEMM
candidates select with GVR's prefill plans, so after a warmup call other widths
and row counts compile nothing.
"""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_cute_compile, is_nvidia

if not is_nvidia():
    pytest.skip("requires an NVIDIA GPU", allow_module_level=True)
pytest.importorskip("cutlass")
from tokenspeed_kernel import platform  # noqa: E402

if (
    not platform.ArchVersion(10, 0)
    <= platform.current_platform().arch_version
    <= platform.ArchVersion(10, 7)
):
    pytest.skip("requires SM100, SM103 or SM107", allow_module_level=True)

from tokenspeed_kernel.ops.attention.dsa import (  # noqa: E402
    DSAIndexCandidatePages,
    cute_dsl,
    dsa_decode_index_candidates_take_folded_fp8,
    dsa_index_candidates,
    dsa_quantize_index_query_mxfp4,
    gvr_topk,
    plan_dsa_decode_index_candidates,
    plan_dsa_index_candidates,
)
from tokenspeed_kernel.ops.attention.dsa._triton.topk import (  # noqa: E402
    quantize_index_query_weights,
)
from tokenspeed_kernel.ops.attention.dsv41.triton import cache_pack  # noqa: E402
from tokenspeed_kernel.ops.tuning import kernel_warmup  # noqa: E402
from tokenspeed_kernel.registry import (  # noqa: E402
    KernelRegistry,
    KernelSpec,
    Priority,
)
from tokenspeed_kernel.selection import NoKernelFoundError  # noqa: E402
from tokenspeed_kernel.signature import (  # noqa: E402
    dense_tensor_format,
    format_signature,
)

if cute_dsl._fused_indexer is None:
    pytest.skip("the fused CuTe DSL decode top-k is not built", allow_module_level=True)

PAGE, HEADS, DIM, TOPK = 64, 32, 128, 2048
SOFTMAX_SCALE = DIM**-0.5 * HEADS**-0.5


def _inputs(requests, group, lengths, degree, rank, seed):
    """Build a rank's plane, local page table and decode rows.

    ``requests`` requests' last rows see ``lengths`` tokens; page column ``v``
    lives on rank ``v % degree``, as in a cyclic KVP placement.
    """
    generator = torch.Generator(device="cuda").manual_seed(seed)
    columns = max(-(-length // PAGE) for length in lengths)
    local_pages = requests * columns + 1
    plane = torch.randint(
        0, 0x7E, (local_pages * PAGE, DIM + 4), dtype=torch.uint8, device="cuda",
        generator=generator,
    )  # fmt: skip
    signs = torch.randint(0, 2, plane.shape, device="cuda", generator=generator)
    plane |= (signs * 0x80).to(torch.uint8)
    # UE8M0 scale bytes of 2**0 for every key.
    plane.view(local_pages, -1)[:, PAGE * DIM :] = 127
    table = torch.full((requests, columns), -1, dtype=torch.int32, device="cuda")
    free = 1
    for request, length in enumerate(lengths):
        for column in range(-(-length // PAGE)):
            if column % degree == rank:
                table[request, column] = free
                free += 1
    rows = requests * group
    row_requests = torch.arange(rows, device="cuda", dtype=torch.int32) // group
    causal = (
        torch.tensor(lengths, device="cuda", dtype=torch.int32)[row_requests.long()]
        - (group - 1)
        + torch.arange(rows, device="cuda", dtype=torch.int32) % group
    )
    causal = causal.clamp_min(0).int()
    q = torch.randn((rows, HEADS, DIM), device="cuda", generator=generator)
    weights = torch.randn((rows, HEADS), device="cuda", generator=generator)
    return plane, table, row_requests, causal, q.bfloat16(), weights.bfloat16()


def _check_rows(positions, scores, ref_positions, ref_scores, causal):
    for row in range(positions.shape[0]):
        if causal[row] <= TOPK:
            # Every key the DeepGEMM leaf scores, in key order and scored 0.
            live = ref_scores[row] > -float("inf")
            count = int(live.sum())
            assert (scores[row, :count] == 0).all(), row
            assert sorted(positions[row, :count].tolist()) == sorted(
                ref_positions[row][live].tolist()
            ), row
            assert (positions[row, count:] == -1).all(), row
            assert (scores[row, count:] == -float("inf")).all(), row
            continue
        got, order = scores[row].sort(descending=True)
        want, ref_order = ref_scores[row].sort(descending=True)
        assert torch.equal(got.view(torch.int32), want.view(torch.int32)), row
        live = want > -float("inf")
        assert torch.equal(
            positions[row][order][~live], ref_positions[row][ref_order][~live]
        )
        if not live.any():
            continue
        threshold = want[live][-1]
        above = got > threshold
        assert set(positions[row][order][above].tolist()) == set(
            ref_positions[row][ref_order][want > threshold].tolist()
        ), row
        assert (positions[row][order][live] >= 0).all()


def _select_k3_candidates(
    q, weights, plane, table, requests, causal, pages, *, scores_out=None
):
    config = dict(
        page_size=PAGE,
        topk=TOPK,
        index_k_format="fp8_scaled",
        logits_dtype=torch.float32,
        solution="cute_dsl",
    )
    plan = plan_dsa_decode_index_candidates(q, weights, plane, pages, **config)
    return dsa_index_candidates(
        q,
        weights,
        plane,
        table,
        requests,
        causal,
        plan=plan,
        softmax_scale=SOFTMAX_SCALE,
        initial_tokens=0,
        local_tokens=0,
        scores_out=scores_out,
        **config,
    )


@pytest.mark.parametrize("group", [1, 4, 8])
@pytest.mark.parametrize("degree,rank", [(1, 0), (8, 3)])
def test_kvp_decode_candidates_match_the_deep_gemm_candidates(group, degree, rank):
    # Long, past-topk, short (fewer keys than topk on this rank) and empty
    # requests; a window past a page edge; one whose earlier rows fit the top-k
    # over every rank and later ones do not.
    lengths = [40000, 2048 * degree + 77, 900, group, 130 * PAGE + 3, TOPK + 3]
    plane, table, requests, causal, q, weights = _inputs(
        len(lengths), group, lengths, degree, rank, seed=group * 10 + degree
    )
    pages = plan_dsa_index_candidates(
        q, weights, plane, table, requests, causal, page_size=PAGE,
        solution="deep_gemm", logits_dtype=torch.float32, query_group_size=group,
    )  # fmt: skip
    assert pages is not None
    ref_positions, ref_scores = dsa_index_candidates(
        q, weights, plane, table, requests, causal, page_size=PAGE, topk=TOPK,
        softmax_scale=SOFTMAX_SCALE, initial_tokens=0, local_tokens=0,
        solution="deep_gemm", pages=pages, query_group_size=group, logits_dtype=torch.float32,
    )  # fmt: skip
    buffer = torch.full((q.shape[0], TOPK + 4), 11.0, device="cuda")
    positions, scores = _select_k3_candidates(
        q, weights, plane, table, requests, causal, pages, scores_out=buffer[:, 2:-2]
    )
    assert scores.data_ptr() == buffer[:, 2:-2].data_ptr()
    assert (buffer[:, :2] == 11.0).all() and (buffer[:, -2:] == 11.0).all()
    _check_rows(positions, scores, ref_positions, ref_scores, causal.tolist())


def test_kvp_decode_candidates_compile_once_across_batches():
    def run(requests, seed):
        lengths = [3000 + 997 * r for r in range(requests)]
        plane, table, row_requests, causal, q, weights = _inputs(
            requests, 8, lengths, 8, 2, seed
        )
        pages = DSAIndexCandidatePages.for_decode(
            table, row_requests, causal, page_size=PAGE, query_group_size=8
        )
        _select_k3_candidates(q, weights, plane, table, row_requests, causal, pages)

    run(1, 1)
    with assert_no_cute_compile():
        for requests in (2, 5, 16):
            run(requests, requests)


@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
def test_deep_gemm_candidates_compile_nothing_after_warmup(logits_dtype):
    if not gvr_topk.has_gvr_topk():
        pytest.skip("GVR top-k runs on SM 10.0, 10.3 and 10.7")

    def run(lengths, group, seed):
        plane, table, requests, causal, q, weights = _inputs(
            len(lengths), group, lengths, 8, 2, seed
        )
        pages = plan_dsa_index_candidates(
            q, weights, plane, table, requests, causal, page_size=PAGE,
            solution="deep_gemm", logits_dtype=logits_dtype, query_group_size=group,
        )  # fmt: skip
        positions, _ = dsa_index_candidates(
            q, weights, plane, table, requests, causal, page_size=PAGE, topk=TOPK,
            softmax_scale=SOFTMAX_SCALE, initial_tokens=0, local_tokens=0,
            solution="deep_gemm", pages=pages, query_group_size=group, logits_dtype=logits_dtype,
        )  # fmt: skip
        for row in positions.tolist():
            live = [position for position in row if position >= 0]
            assert len(set(live)) == len(live)

    with kernel_warmup(enabled=True):
        run([3000], 1, seed=1)
    with assert_no_cute_compile():
        # Each case has its own table width; row counts within one wave of
        # CTAs, within two, and past them.
        for lengths, group in (
            ([40000, 900], 1),
            ([2048 * 8 + 77] * 5, 4),
            ([130 * PAGE + 3] * 25, 8),
            ([5000] * 300, 1),
        ):
            run(lengths, group, seed=len(lengths))


@pytest.mark.parametrize(
    "group,topk,heads,fmt",
    [
        (9, TOPK, HEADS, "fp8_scaled"),
        (1, 512, HEADS, "fp8_scaled"),
        (1, TOPK, 64, "fp8_scaled"),
        (1, TOPK, HEADS, "mxfp4"),
        (1, TOPK, HEADS, "bf16"),
    ],
)
def test_kvp_decode_candidates_refuse_other_sizes(group, topk, heads, fmt):
    plane, table, requests, causal, _, _ = _inputs(1, group, [PAGE], 1, 0, seed=3)
    q = torch.zeros((group, heads, DIM), device="cuda", dtype=torch.bfloat16)
    weights = torch.ones_like(q[:, :, 0])
    if fmt == "mxfp4":
        plane = torch.zeros((2 * PAGE, 68), device="cuda", dtype=torch.uint8)
    elif fmt == "bf16":
        plane = torch.zeros((2 * PAGE, DIM), device="cuda", dtype=torch.bfloat16)
    pages = DSAIndexCandidatePages.for_decode(
        table, requests, causal, page_size=PAGE, query_group_size=group
    )
    with pytest.raises(NoKernelFoundError):
        plan_dsa_decode_index_candidates(
            q,
            weights,
            plane,
            pages,
            page_size=PAGE,
            topk=topk,
            index_k_format=fmt,
            logits_dtype=torch.float32,
            solution="cute_dsl",
        )


def test_kvp_decode_candidates_refuse_more_requests_than_the_scorer_holds():
    # The scorer's tile prefix sum in shared memory holds this many requests.
    limit = cute_dsl.KVP_MAX_REQUESTS
    requests = limit + 1
    plane, table, request_ids, causal, q, weights = _inputs(
        requests, 1, [PAGE] * requests, 1, 0, seed=3
    )
    pages = DSAIndexCandidatePages.for_decode(
        table, request_ids, causal, page_size=PAGE, query_group_size=1
    )

    def select(count):
        return _select_k3_candidates(
            q[:count],
            weights[:count],
            plane,
            table[:count],
            request_ids[:count],
            causal[:count],
            pages.rows(0, count),
        )

    positions, _ = select(limit)
    assert ((positions >= 0).sum(dim=1) == PAGE).all()
    with pytest.raises(NoKernelFoundError):
        select(requests)
    with pytest.raises(ValueError, match="at most"):
        cute_dsl.cute_dsl_dsa_decode_index_candidates(
            q,
            weights,
            plane,
            pages,
            row_lengths=causal,
            logits_dtype=torch.float32,
            q_scales=None,
            query_group_size=1,
            page_size=PAGE,
            topk=TOPK,
            softmax_scale=SOFTMAX_SCALE,
            scores_out=None,
        )


@pytest.mark.parametrize("group", [1, 6, 8])
@pytest.mark.parametrize("fmt", ["fp8_scaled", "mxfp4"])
@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
def test_sharded_decode_uses_each_rows_local_length(group, fmt, logits_dtype):
    """Verify compact page boundaries, including a rank missing the final page."""
    if fmt == "mxfp4" and (
        platform.current_platform().arch_version > platform.ArchVersion(10, 3)
    ):
        pytest.skip("DeepGEMM MXFP4 is registered only through SM103")
    # Rank zero owns page 256 but not 257. Some windows end just after that
    # boundary, so multiple rows see the same local end. The first atom of an
    # eight-row MXFP4 window must not subtract four from a flat local length.
    lengths = [0, 3, TOPK, TOPK + 1, 256 * PAGE + 1, 257 * PAGE + 3, 40001]
    plane, table, requests, causal, q, weights = _inputs(
        len(lengths),
        group,
        lengths,
        8,
        0,
        seed=group + 21,
    )
    scales = None
    if fmt == "mxfp4":
        q, scales = dsa_quantize_index_query_mxfp4(q)
        keys = torch.randn(plane.shape[0], DIM, dtype=torch.bfloat16, device="cuda")
        packed = cache_pack(keys, "index", None).view(-1, PAGE, 68)
        plane = torch.cat(
            (packed[:, :, :64].flatten(1), packed[:, :, 64:].flatten(1)), dim=1
        ).view(-1, 68)
    inputs = (q, weights, plane, table, requests, causal)
    common = {
        "index_k_format": fmt,
        "page_size": PAGE,
        "logits_dtype": logits_dtype,
    }
    pages = plan_dsa_index_candidates(
        *inputs, solution="deep_gemm", query_group_size=group, **common
    )
    assert pages is not None
    candidate_args = {
        "topk": TOPK,
        "softmax_scale": SOFTMAX_SCALE,
        "q_scales": scales,
        **common,
    }
    ref = dsa_index_candidates(
        *inputs,
        initial_tokens=0,
        local_tokens=0,
        solution="deep_gemm",
        pages=pages,
        **candidate_args,
    )
    storage = torch.full(
        (q.shape[0], TOPK + 4), 11.0, dtype=logits_dtype, device="cuda"
    )
    out = storage[:, 2:-2]

    def select():
        plan = plan_dsa_decode_index_candidates(
            q,
            weights,
            plane,
            pages,
            page_size=PAGE,
            topk=TOPK,
            index_k_format=fmt,
            logits_dtype=logits_dtype,
            solution="trtllm_cutedsl",
        )
        return dsa_index_candidates(
            *inputs,
            plan=plan,
            initial_tokens=0,
            local_tokens=0,
            solution="trtllm_cutedsl",
            scores_out=out,
            **candidate_args,
        )

    positions, scores = select()
    assert scores is out
    _check_rows(positions, scores, *ref, causal.tolist())
    assert (storage[:, :2] == 11.0).all() and (storage[:, -2:] == 11.0).all()
    if group != 6:
        return
    # Replay the same score and selection launches with new device lengths.
    graph = torch.cuda.CUDAGraph()
    with assert_no_cute_compile(), torch.cuda.graph(graph):
        positions, scores = select()
    for length in (0, 16385, 16451):
        # A shorter last request uses prefixes of its original compact pages.
        causal[-group:] = (
            length + torch.arange(1 - group, 1, device="cuda")
        ).clamp_min(0)
        fresh = plan_dsa_index_candidates(
            *inputs, solution="deep_gemm", query_group_size=group, **common
        )
        pages.pages.copy_(fresh.pages)
        pages.positions.copy_(fresh.positions)
        pages.lengths.copy_(fresh.lengths)
        graph.replay()
        ref = dsa_index_candidates(
            *inputs,
            initial_tokens=0,
            local_tokens=0,
            solution="deep_gemm",
            pages=fresh,
            **candidate_args,
        )
        _check_rows(positions, scores, *ref, causal.tolist())


@pytest.mark.parametrize("group", [1, 8])
@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
def test_folded_fp8_queries_select_the_bf16_queries_candidates(group, logits_dtype):
    """The decode front's E4M3 queries, scales folded into the weights, score
    what the same BF16 queries do, bit for bit (``_check_rows``: GVR may
    resolve ties at the k-th score differently, in equal number)."""
    lengths = [0, 3, TOPK, TOPK + 1, 257 * PAGE + 3, 40001]
    plane, table, requests, causal, q, weights = _inputs(
        len(lengths), group, lengths, 8, 0, seed=group + 41
    )
    common = {
        "index_k_format": "fp8_scaled",
        "page_size": PAGE,
        "logits_dtype": logits_dtype,
    }
    assert dsa_decode_index_candidates_take_folded_fp8(
        plane,
        index_heads=HEADS,
        head_dim=DIM,
        page_size=PAGE,
        topk=TOPK,
        query_group_size=group,
        logits_dtype=logits_dtype,
        index_k_format="fp8_scaled",
    )
    pages = plan_dsa_index_candidates(
        q, weights, plane, table, requests, causal,
        solution="deep_gemm", query_group_size=group, **common,
    )  # fmt: skip
    q_fp8, folded = quantize_index_query_weights(
        q,
        weights,
        SOFTMAX_SCALE,
        weights_out=torch.empty_like(weights, dtype=logits_dtype),
    )

    def select(query, query_weights, softmax_scale):
        plan = plan_dsa_decode_index_candidates(
            query,
            query_weights,
            plane,
            pages,
            topk=TOPK,
            solution="trtllm_cutedsl",
            **common,
        )
        return dsa_index_candidates(
            query, query_weights, plane, table, requests, causal,
            plan=plan, topk=TOPK, softmax_scale=softmax_scale, initial_tokens=0,
            local_tokens=0, solution="trtllm_cutedsl", **common,
        )  # fmt: skip

    want = select(q, weights, SOFTMAX_SCALE)
    _check_rows(*select(q_fp8, folded, 1.0), *want, causal.tolist())
    with pytest.raises(ValueError, match="folded"):
        select(q_fp8, folded, SOFTMAX_SCALE)


def _check_same_selection(positions, scores, ref_positions, ref_scores):
    """Rows hold the same scores bit for bit and the same keys, any order;
    keys tied at a full row's k-th score may differ, in equal number."""
    for row in range(positions.shape[0]):
        got, order = scores[row].sort(descending=True)
        want, ref_order = ref_scores[row].sort(descending=True)
        assert torch.equal(got.view(torch.int32), want.view(torch.int32)), row
        live = want > -float("inf")
        assert (positions[row][order][~live] == -1).all(), row
        if not live.any():
            continue
        picked, ref_picked = positions[row][order], ref_positions[row][ref_order]
        threshold = want[live][-1]
        if int(live.sum()) < want.numel():
            threshold = -float("inf")
        assert set(picked[got > threshold].tolist()) == set(
            ref_picked[want > threshold].tolist()
        ), row
        assert (picked[live] >= 0).all(), row


def test_folded_fp8_queries_need_a_kernel_that_takes_them():
    """Only a kernel declaring ``folded_query_weights`` scores folded E4M3
    queries: a general scorer would quantize them again, so an unplanned call
    or a plan that fell back to one refuses them. The portable Triton leaf and the DeepGEMM
    leaf a plan falls back to declare it, and select what the BF16 queries
    do."""
    lengths = [3, TOPK + 1, 40001]
    plane, table, requests, causal, q, weights = _inputs(
        len(lengths), 8, lengths, 8, 0, seed=47
    )
    common = {
        "index_k_format": "fp8_scaled",
        "page_size": PAGE,
        "logits_dtype": torch.float32,
    }
    q_fp8, folded = quantize_index_query_weights(
        q,
        weights,
        SOFTMAX_SCALE,
        weights_out=torch.empty_like(weights, dtype=torch.float32),
    )
    inputs = (q_fp8, folded, plane, table, requests, causal)
    pages = plan_dsa_index_candidates(
        q, weights, plane, table, requests, causal,
        solution="deep_gemm", query_group_size=8, **common,
    )  # fmt: skip
    registry = KernelRegistry.get()
    snapshot = registry.snapshot()

    def requantizes(*args, **kwargs):
        raise AssertionError("a refused kernel must not run")

    try:
        registry.register(
            KernelSpec(
                name="requantizing_index_candidates",
                family="attention",
                mode="dsa_index_candidates",
                solution="requantizing",
                format_signatures=frozenset(
                    {
                        format_signature(
                            q=dense_tensor_format(torch.float8_e4m3fn),
                            weights=dense_tensor_format(torch.float32),
                        )
                    }
                ),
                # Outranks DeepGEMM, so a plan falls back to it.
                priority=Priority.PERFORMANT + 3,
                traits={"logits_dtype": frozenset({torch.float32})},
            ),
            requantizes,
        )
        with pytest.raises(ValueError, match="folded"):
            dsa_index_candidates(
                *inputs, topk=TOPK, softmax_scale=1.0, initial_tokens=0,
                local_tokens=0, solution="requantizing", **common,
            )  # fmt: skip
        refused = plan_dsa_decode_index_candidates(
            q_fp8, folded, plane, pages, topk=2 * TOPK, solution=None, **common
        )
        assert refused.kernel_plan.spec.name == "requantizing_index_candidates"
        with pytest.raises(ValueError, match="folded"):
            dsa_index_candidates(
                *inputs, plan=refused, topk=2 * TOPK, softmax_scale=1.0,
                initial_tokens=0, local_tokens=0, solution=None, **common,
            )  # fmt: skip
    finally:
        registry.restore(snapshot)

    # The Triton leaf quantizes BF16 queries this way on NVIDIA.
    triton_fp8, triton_folded = quantize_index_query_weights(q, weights, SOFTMAX_SCALE)
    _check_same_selection(
        *dsa_index_candidates(
            triton_fp8, triton_folded, *inputs[2:], topk=TOPK, softmax_scale=1.0,
            initial_tokens=0, local_tokens=0, solution="triton", **common,
        ),
        *dsa_index_candidates(
            q, weights, *inputs[2:], topk=TOPK, softmax_scale=SOFTMAX_SCALE,
            initial_tokens=0, local_tokens=0, solution="triton", **common,
        ),
    )  # fmt: skip
    # No decode leaf selects 4096 candidates from E4M3 queries.
    plan = plan_dsa_decode_index_candidates(
        q_fp8, folded, plane, pages, topk=2 * TOPK, solution=None, **common
    )
    assert plan.kernel_plan.mode == "dsa_index_candidates"
    _check_same_selection(
        *dsa_index_candidates(
            *inputs, plan=plan, topk=2 * TOPK, softmax_scale=1.0, initial_tokens=0,
            local_tokens=0, solution=None, **common,
        ),
        *dsa_index_candidates(
            q, weights, *inputs[2:], pages=pages, topk=2 * TOPK,
            softmax_scale=SOFTMAX_SCALE, initial_tokens=0, local_tokens=0,
            solution="deep_gemm", **common,
        ),
    )  # fmt: skip


@pytest.mark.parametrize("group", [1, 8])
@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
def test_scaled_fp8_queries_score_with_their_scales_folded(group, logits_dtype):
    """E4M3 queries with explicit per-head scales, here a strided view, score what
    the same codes do with those scales and the softmax scale folded into the
    weights, bit for bit."""
    from tokenspeed_kernel.ops.quantization import quantize_fp8

    lengths = [0, 3, TOPK, TOPK + 1, 257 * PAGE + 3, 40001]
    plane, table, requests, causal, q, weights = _inputs(
        len(lengths), group, lengths, 8, 0, seed=group + 43
    )
    common = {
        "index_k_format": "fp8_scaled",
        "page_size": PAGE,
        "logits_dtype": logits_dtype,
    }
    pages = plan_dsa_index_candidates(
        q, weights, plane, table, requests, causal,
        solution="deep_gemm", query_group_size=group, **common,
    )  # fmt: skip
    codes, scales = quantize_fp8(
        q.view(q.shape[0], -1), granularity="token_group", group_size=DIM
    )
    codes = codes.view(q.shape)
    # Every other column of a wider buffer, with junk between the scales.
    spread = torch.full((scales.shape[0], 2 * scales.shape[1]), 1e4, device=q.device)
    spread[:, ::2] = scales
    strided = spread[:, ::2]
    folded = (weights.float() * scales * SOFTMAX_SCALE).to(logits_dtype)

    def select(query_weights, softmax_scale, q_scales):
        plan = plan_dsa_decode_index_candidates(
            codes,
            query_weights,
            plane,
            pages,
            topk=TOPK,
            solution="trtllm_cutedsl",
            **common,
        )
        return dsa_index_candidates(
            codes, query_weights, plane, table, requests, causal,
            plan=plan, topk=TOPK, softmax_scale=softmax_scale, initial_tokens=0,
            local_tokens=0, solution="trtllm_cutedsl", q_scales=q_scales, **common,
        )  # fmt: skip

    want = select(folded, 1.0, None)
    _check_rows(*select(weights, SOFTMAX_SCALE, strided), *want, causal.tolist())
