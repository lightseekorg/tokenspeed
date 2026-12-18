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

"""The DSA facades read their selection traits off the tensors they are handed.

The index-key plane's dtype names its format (README, "Index-K plane
formats"), so a bf16 plane selects a leaf declaring ``index_k_format="bf16"``
and never an FP8 one; index keys handed as rows in workspace-row order
(``index_k_fp8`` + ``index_k_scale``, ``index_k_bf16``) select only leaves
declaring ``INDEX_K_WORKSPACE_ROWS_FEATURE`` for their format; ``slot_order``
on the top-k leaves and the sparse cores is a trait plus a keyword that only
declaring kernels receive, as are index-candidate pages planned once per
forward (``INDEX_CANDIDATE_PAGES_FEATURE``). Fake leaves on CPU; no kernel
runs.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from dsa_helpers import make_dsa_decode_plan
from tokenspeed_kernel.ops.attention import dsa as dsa_pkg
from tokenspeed_kernel.platform import Platform
from tokenspeed_kernel.registry import KernelRegistry, KernelSpec, Priority
from tokenspeed_kernel.selection import KernelPlan, NoKernelFoundError, kernel_override
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

HEAD_DIM = 128
FP8_ROW_BYTES = HEAD_DIM + HEAD_DIM // 128 * 4


def _topk_signature():
    return frozenset(
        {
            format_signature(
                q=dense_tensor_format(torch.bfloat16),
                weights=dense_tensor_format(torch.float32),
            )
        }
    )


@pytest.fixture
def scheduled_decode(fresh_registry):
    """Two independent providers whose schedule priorities oppose their scores."""
    registry = KernelRegistry.get()
    bf16 = dense_tensor_format(torch.bfloat16)
    raw = frozenset({format_signature(q=bf16, weights=bf16)})
    folded = format_signature(
        q=dense_tensor_format(torch.float8_e4m3fn),
        weights=dense_tensor_format(torch.float32),
    )

    for name, priority in (("primary", 12), ("secondary", 8), ("no_schedule", 4)):

        def schedule(*, seq_lens_2d, out, page_size, marker=priority):
            if out is None:
                out = torch.empty((len(seq_lens_2d), 2), dtype=torch.int32)
            out[:, 0] = marker
            out[:, 1] = seq_lens_2d[:, -1]
            return out

        def score(*, plan, seq_lens, marker=priority, **kwargs):
            if plan is None:
                return seq_lens, seq_lens
            assert (plan[:, 0] == marker).all()
            return plan, seq_lens

        if name != "no_schedule":
            registry.register(
                KernelSpec(
                    family="attention",
                    mode="dsa_plan",
                    name=f"{name}_plan",
                    solution=name,
                    priority=20 - priority,
                    format_signatures=frozenset({format_signature()}),
                ),
                schedule,
            )
        features = {
            "primary": {"requires_dsa_schedule"},
            "secondary": {
                "requires_dsa_schedule",
                "batch_invariant",
                "forced_initial_local",
                "folded_query_weights",
            },
            "no_schedule": {"logical_offsets"},
        }[name]
        registry.register(
            KernelSpec(
                name=f"{name}_score",
                family="attention",
                mode="dsa_decode_topk",
                solution=name,
                priority=priority,
                format_signatures=raw | ({folded} if name == "secondary" else set()),
                features=frozenset(features),
                traits={
                    "logits_dtype": frozenset({torch.float32}),
                    "index_k_format": frozenset({"fp8_scaled"}),
                    "q_len": frozenset({1, 4}),
                    "slot_order": frozenset(
                        {"selection", "sorted"}
                        if name == "secondary"
                        else {"selection"}
                    ),
                },
            ),
            score,
        )
    return dsa_pkg.DSADecodeTopKConfig(
        page_size=64,
        index_heads=32,
        head_dim=128,
        topk=512,
        index_k_format="fp8_scaled",
        index_k_layout="packed",
        logits_dtype=torch.float32,
        q_dtype=torch.bfloat16,
        weights_dtype=torch.bfloat16,
        slot_order="selection",
        batch_invariant=False,
        forced_initial_local=False,
        topk_layout="global_slots",
    )


def test_fp8_writer_requires_support_from_the_selected_scorer(scheduled_decode):
    rows = torch.tensor([[12]], dtype=torch.int32)
    raw = dsa_pkg.dsa_plan(seq_lens_2d=rows, config=scheduled_decode)
    assert not raw.accepts_folded_fp8
    # Even though the secondary scorer accepts a folded query, it cannot
    # consume a schedule built by the primary provider.
    with pytest.raises(NoKernelFoundError):
        _score_with_plan(rows, raw, folded=True)
    both = dsa_pkg.dsa_plan(
        seq_lens_2d=rows, solution="secondary", config=scheduled_decode
    )
    assert both.accepts_folded_fp8
    assert _score_with_plan(rows, both, folded=True).tolist() == [[8, 12]]
    assert _score_with_plan(rows, both).tolist() == [[8, 12]]


def test_decode_reuses_the_scheduled_scorer_for_raw_and_folded_queries(
    scheduled_decode,
):
    registry = KernelRegistry.get()
    rows = torch.tensor([[12]], dtype=torch.int32)
    policy = replace(scheduled_decode, slot_order="sorted")
    plan = dsa_pkg.dsa_plan(seq_lens_2d=rows, config=policy)
    scorer = registry.get_by_name("secondary_score")
    registry._unregister(scorer.name)
    for folded in (False, True):
        result = _score_with_plan(rows, plan, folded=folded)
        assert result.tolist() == [[8, 12]]
    with pytest.raises(ValueError, match="forced_initial_local"):
        _score_with_plan(rows, plan, initial_tokens=1)

    # The next step can bind another scorer from the same provider in place.
    registry.register(
        replace(scorer, name="raw_only", features=frozenset({"requires_dsa_schedule"})),
        lambda *, seq_lens, **kwargs: (seq_lens, seq_lens),
    )
    refreshed = dsa_pkg.dsa_plan(seq_lens_2d=rows, out=plan, config=policy)
    assert refreshed is plan and not plan.accepts_folded_fp8
    assert _score_with_plan(rows, plan).tolist() == [12]
    with pytest.raises(NoKernelFoundError, match="folded"):
        _score_with_plan(rows, plan, folded=True)


def test_explicit_fp8_scales_do_not_imply_folded_weights(fresh_registry):
    bf16 = dense_tensor_format(torch.bfloat16)
    raw = format_signature(q=bf16, weights=bf16)
    fp8 = format_signature(
        q=dense_tensor_format(torch.float8_e4m3fn),
        weights=dense_tensor_format(torch.float32),
    )
    KernelRegistry.get().register(
        KernelSpec(
            name="explicit_scales",
            family="attention",
            mode="dsa_decode_topk",
            solution="explicit_scales",
            format_signatures=frozenset({raw, fp8}),
            traits={"logits_dtype": frozenset({torch.float32})},
        ),
        lambda *, q, q_scales, **kwargs: (q, q_scales),
    )
    rows = torch.tensor([[12]], dtype=torch.int32)
    plan = make_dsa_decode_plan(
        torch.empty(1, 32, 128, dtype=torch.bfloat16),
        torch.empty(1, 32, dtype=torch.bfloat16),
        rows[:, 0],
        torch.empty(512, 132, dtype=torch.uint8),
        page_size=64,
        topk=512,
        batch_invariant=False,
        slot_order="selection",
        logits_dtype=torch.float32,
    )
    with pytest.raises(NoKernelFoundError, match="folded"):
        _score_with_plan(rows, plan, folded=True)
    scales = torch.ones(1, 32)
    assert (
        _score_with_plan(rows, plan, folded=True, q_scales=scales).dtype
        == torch.float8_e4m3fn
    )


def _score_with_plan(rows, plan, *, folded=False, **kwargs):
    tokens = rows.numel()
    return dsa_pkg.dsa_decode_topk(
        torch.zeros(
            (tokens, 32, 128), dtype=torch.float8_e4m3fn if folded else torch.bfloat16
        ),
        torch.ones((tokens, 32), dtype=torch.float32 if folded else torch.bfloat16),
        rows[:, -1].contiguous(),
        torch.zeros((len(rows), 8), dtype=torch.int32),
        softmax_scale=1.0,
        index_k_cache=torch.zeros(512, 132, dtype=torch.uint8),
        seq_lens_2d=rows.reshape(-1, 1),
        plan=plan,
        **kwargs,
    )[0]


def test_pinned_scorer_refreshes_its_schedule_without_reselection(scheduled_decode):
    config = replace(scheduled_decode, batch_invariant=True)
    registry = KernelRegistry.get()
    scorer = registry.get_by_name("secondary_score")
    # The faster single-row scorer cannot cover the full verify width.
    registry.register(
        replace(
            scorer,
            name="single_step",
            solution="single_step",
            priority=scorer.priority + 1,
            features=frozenset({"batch_invariant"}),
            traits={**scorer.traits, "q_len": frozenset({1})},
        ),
        lambda *, seq_lens, **kwargs: (seq_lens, seq_lens),
    )
    pin = dsa_pkg.plan_dsa_topk(
        mode="dsa_decode_topk",
        index_heads=config.index_heads,
        head_dim=config.head_dim,
        topk=config.topk,
        page_size=config.page_size,
        q_dtype=config.q_dtype,
        weights_dtype=config.weights_dtype,
        logits_dtype=config.logits_dtype,
        index_k_format=config.index_k_format,
        slot_order=config.slot_order,
        forced_initial_local=False,
        q_lens=frozenset({1, 4}),
        workspace_rows=False,
    )
    single = torch.tensor([[11]], dtype=torch.int32)
    assert dsa_pkg.dsa_plan(config=config, seq_lens_2d=single).solution == "single_step"
    assert pin.spec.solution == "secondary"
    registry._unregister(pin.kernel.name)
    plan = None
    for width, length in ((4, 10), (1, 11), (4, 12)):
        rows = torch.full((1, width), length, dtype=torch.int32)
        previous_schedule = None if plan is None else plan.schedule
        refreshed = dsa_pkg.dsa_plan(
            config=config, seq_lens_2d=rows, kernel_plan=pin, out=plan
        )
        if plan is not None:
            assert refreshed is plan and refreshed.schedule is previous_schedule
        plan = refreshed
        assert _score_with_plan(rows, plan).tolist() == [[8, length]]
    # This scorer accepts folded inputs, but the initialization pin requires BF16.
    assert not plan.accepts_folded_fp8
    with pytest.raises(ValueError, match="Input contract"):
        _score_with_plan(rows, plan, folded=True)
    with pytest.raises(ValueError, match="solution"):
        dsa_pkg.dsa_plan(
            config=config, seq_lens_2d=rows, kernel_plan=pin, solution="primary"
        )


def test_decode_plan_follows_score_across_draft_widths(scheduled_decode):
    registry = KernelRegistry.get()
    scorer = registry.get_by_name("primary_score")
    registry.register(
        replace(
            scorer,
            name="single_row_score",
            priority=scorer.priority + 1,
            traits={**scorer.traits, "q_len": frozenset({1})},
        ),
        lambda *, seq_lens, **kwargs: (seq_lens, seq_lens),
    )
    plan = None
    for width in (4, 1, 4):
        rows = (
            torch.tensor([55, 17], dtype=torch.int32)[:, None]
            .expand(-1, width)
            .contiguous()
        )
        refreshed = dsa_pkg.dsa_plan(
            seq_lens_2d=rows, out=plan, config=scheduled_decode
        )
        if plan is not None:
            assert refreshed is plan
        plan = refreshed
        expected = [55, 17] if width == 1 else [[12, 55], [12, 17]]
        assert _score_with_plan(rows, plan).tolist() == expected
    with pytest.raises(ValueError, match="refresh"):
        dsa_pkg.dsa_plan(
            seq_lens_2d=rows, out=plan, solution="secondary", config=scheduled_decode
        )
    with kernel_override("attention", "dsa_decode_topk", "secondary_score"):
        alternate = dsa_pkg.dsa_plan(seq_lens_2d=rows, config=scheduled_decode)
    assert _score_with_plan(rows, alternate).tolist() == [[8, 55], [8, 17]]
    with pytest.raises(NoKernelFoundError):
        dsa_pkg.dsa_plan(
            seq_lens_2d=rows,
            config=scheduled_decode,
            solution="primary",
            override="secondary_score",
        )
    with kernel_override("attention", "dsa_plan", "secondary_plan"):
        with pytest.raises(ValueError, match="schedule"):
            dsa_pkg.dsa_plan(seq_lens_2d=rows, config=scheduled_decode)


def test_decode_override_bypasses_width_filter_but_keeps_required_features(
    scheduled_decode,
):
    rows = torch.tensor([[10, 10, 10]], dtype=torch.int32)
    with pytest.raises(NoKernelFoundError):
        dsa_pkg.dsa_plan(seq_lens_2d=rows, solution="primary", config=scheduled_decode)
    with kernel_override("attention", "dsa_decode_topk", "primary_score"):
        plan = dsa_pkg.dsa_plan(seq_lens_2d=rows, config=scheduled_decode)
        assert _score_with_plan(rows, plan).tolist() == [[12, 10]]
        with pytest.raises(ValueError, match="forced_initial_local"):
            _score_with_plan(rows, plan, initial_tokens=1)
        with pytest.raises(TypeError, match="logits_dtype"):
            _score_with_plan(rows, plan, logits_dtype=torch.bfloat16)


@pytest.mark.parametrize(
    "requirements,execution",
    [
        ({"slot_order": "sorted"}, {}),
        ({"batch_invariant": True}, {}),
        ({"forced_initial_local": True}, {"initial_tokens": 1}),
    ],
)
def test_decode_plan_selects_for_execution_requirements(
    scheduled_decode, requirements, execution
):
    rows = torch.tensor([[10]], dtype=torch.int32)
    plan = dsa_pkg.dsa_plan(
        seq_lens_2d=rows, config=replace(scheduled_decode, **requirements)
    )
    assert _score_with_plan(rows, plan, **execution).tolist() == [[8, 10]]


def test_decode_and_kvp_plans_reject_each_other_for_equal_shapes(scheduled_decode):
    rows = torch.tensor([[11], [7]], dtype=torch.int32)
    decode = dsa_pkg.dsa_plan(seq_lens_2d=rows, config=scheduled_decode)
    q = torch.zeros(2, 32, HEAD_DIM, dtype=torch.bfloat16)
    weights = torch.ones(2, 32, dtype=torch.bfloat16)
    cache = torch.zeros(128, FP8_ROW_BYTES, dtype=torch.uint8)
    table = torch.ones_like(rows)
    pages = dsa_pkg.DSAIndexCandidatePages(
        None, table, torch.zeros_like(table), rows, 1
    )

    KernelRegistry.get().register(
        KernelSpec(
            name="local_candidates",
            family="attention",
            mode="dsa_decode_index_candidates",
            solution="local",
            format_signatures=frozenset(
                {format_signature(q=dense_tensor_format(q.dtype))}
            ),
            traits={"logits_dtype": frozenset({torch.float32})},
        ),
        dsa_pkg.ScheduledIndexCandidates(
            plan=lambda pages, *, page_size: pages.lengths.float(),
            score=lambda q, weights, cache, pages, *, schedule, **kwargs: (
                pages.positions,
                schedule,
            ),
        ),
    )

    def prepare(compact):
        return dsa_pkg.plan_dsa_decode_index_candidates(
            q,
            weights,
            cache,
            compact,
            page_size=64,
            topk=1,
            logits_dtype=torch.float32,
            index_k_format="fp8_scaled",
        )

    def candidates(plan, *, count=2, **kwargs):
        return dsa_pkg.dsa_index_candidates(
            q[:count],
            weights[:count],
            cache,
            table,
            torch.arange(count, dtype=torch.int32),
            rows[:count].flatten(),
            plan=plan,
            page_size=64,
            topk=1,
            logits_dtype=torch.float32,
            softmax_scale=1.0,
            initial_tokens=0,
            local_tokens=0,
            solution=None,
            **kwargs,
        )

    kvp = prepare(pages)
    _, scores = candidates(kvp)
    torch.testing.assert_close(scores, rows.float())
    with pytest.raises(TypeError, match="dsa_plan"):
        _score_with_plan(rows, kvp)
    with pytest.raises(TypeError, match="KVP candidate plan"):
        candidates(decode)
    # Another tile may have the same shape but different local lengths.
    other = replace(pages, positions=table, lengths=rows.flip(0))
    with pytest.raises(ValueError, match="pages"):
        candidates(kvp, pages=other)
    offsets, scores = candidates(prepare(other))
    torch.testing.assert_close(offsets, other.positions)
    torch.testing.assert_close(scores, other.lengths.float())
    grouped = prepare(replace(pages, query_group_size=2))
    _, scores = candidates(grouped)
    torch.testing.assert_close(scores, rows.float())
    with pytest.raises(ValueError, match="query group size"):
        candidates(kvp, query_group_size=2)
    for count in (0, 1):
        with pytest.raises(ValueError, match="rows"):
            candidates(kvp, count=count)
    with pytest.raises(ValueError, match="complete query groups"):
        prepare(replace(pages, query_group_size=3))


def test_decode_requires_a_schedule_for_the_current_batch(scheduled_decode):
    rows = torch.tensor([[10], [20]], dtype=torch.int32)
    plan = dsa_pkg.dsa_plan(seq_lens_2d=rows, config=scheduled_decode)
    for missing_or_raw in (None, plan.schedule):
        with pytest.raises(TypeError, match="dsa_plan"):
            _score_with_plan(rows, missing_or_raw)
    for changed in (rows[:1], rows.repeat(2, 1), rows.view(1, 2), rows.expand(2, 4)):
        with pytest.raises(ValueError, match="batch shape"):
            _score_with_plan(changed, plan)


@pytest.mark.parametrize(
    "change, error",
    [
        ({"index_heads": 64}, "query heads"),
        ({"index_k_layout": "page_planar"}, "index-K"),
    ],
)
def test_decode_checks_layer_tensors_against_the_plan(scheduled_decode, change, error):
    rows = torch.tensor([[10]], dtype=torch.int32)
    plan = dsa_pkg.dsa_plan(
        seq_lens_2d=rows, config=replace(scheduled_decode, **change)
    )
    with pytest.raises(ValueError, match=error):
        _score_with_plan(rows, plan)


def test_decode_plan_without_schedule_tracks_the_current_width(scheduled_decode):
    registry = KernelRegistry.get()
    direct = replace(scheduled_decode, topk_layout="logical_offsets")
    rows = torch.tensor([[10]], dtype=torch.int32)
    plan = dsa_pkg.dsa_plan(seq_lens_2d=rows, config=direct)
    assert plan.schedule is None
    assert _score_with_plan(rows, plan).tolist() == [10]
    with kernel_override("attention", "dsa_plan", "primary_plan"):
        with pytest.raises(ValueError, match="does not use"):
            dsa_pkg.dsa_plan(seq_lens_2d=rows, config=direct)

    scorer = registry.get_by_name("no_schedule_score")
    registry.register(
        replace(
            scorer,
            name="verify_score",
            solution="verify",
            priority=scorer.priority + 1,
            traits={**scorer.traits, "q_len": frozenset({4})},
        ),
        lambda *, seq_lens, q_len_per_req, **kwargs: (
            seq_lens + q_len_per_req,
            seq_lens,
        ),
    )
    verify = rows.expand(1, 4)
    refreshed = dsa_pkg.dsa_plan(seq_lens_2d=verify, config=direct, out=plan)
    assert refreshed is plan and refreshed.schedule is None
    # A scorer without a schedule is bound for every layer as well.
    registry._unregister("verify_score")
    assert _score_with_plan(verify, plan).tolist() == [14]


def test_decode_plan_rejects_invalid_inputs_and_missing_kernels(scheduled_decode):
    rows = torch.tensor([[10]], dtype=torch.int32)
    with pytest.raises(NoKernelFoundError):
        dsa_pkg.dsa_plan(seq_lens_2d=rows, solution="missing", config=scheduled_decode)
    for invalid in (rows.flatten(), rows[:, :0]):
        with pytest.raises(ValueError, match="shape"):
            dsa_pkg.dsa_plan(seq_lens_2d=invalid, config=scheduled_decode)
    plan = dsa_pkg.dsa_plan(seq_lens_2d=rows, config=scheduled_decode)
    with pytest.raises(TypeError, match="refresh"):
        dsa_pkg.dsa_plan(seq_lens_2d=rows, out=plan.schedule, config=scheduled_decode)
    with pytest.raises(NoKernelFoundError):
        dsa_pkg.dsa_plan(seq_lens_2d=rows.expand(1, 3), config=scheduled_decode)
    # Missing the primary planner must not select the available secondary planner.
    KernelRegistry.get()._unregister("primary_plan")
    with pytest.raises(NoKernelFoundError):
        dsa_pkg.dsa_plan(seq_lens_2d=rows, config=scheduled_decode)


def _register_topk_leaf(
    mode: str,
    name: str,
    *,
    index_k_format: str,
    layouts,
    workspace_rows: bool,
    slot_orders=None,
):
    calls: list[dict] = []

    def leaf(**kwargs):
        calls.append(kwargs)
        tokens = kwargs["q"].shape[0]
        return (
            torch.full((tokens, int(kwargs["topk"])), -1, dtype=torch.int32),
            torch.zeros((tokens,), dtype=torch.int32),
        )

    features = {"batch_invariant", "forced_initial_local"}
    if workspace_rows:
        features.add(dsa_pkg.INDEX_K_WORKSPACE_ROWS_FEATURE)
    spec = KernelSpec(
        name=name,
        family="attention",
        mode=mode,
        solution=name,
        format_signatures=_topk_signature(),
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "head_dim": frozenset({HEAD_DIM}),
            "page_size": frozenset({64}),
            "index_k_format": frozenset({index_k_format}),
            "index_k_layout": frozenset(layouts),
            **({"slot_order": frozenset(slot_orders)} if slot_orders else {}),
        },
        features=frozenset(features),
        priority=Priority.PORTABLE,
    )
    KernelRegistry.get().register(spec, leaf)
    return calls


@pytest.fixture
def topk_leaves(fresh_registry, h100_platform):
    _ = fresh_registry
    real_platform = Platform.get()
    Platform.override(h100_platform)
    fp8 = {
        mode: _register_topk_leaf(
            mode,
            f"fp8_{mode}",
            index_k_format="fp8_scaled",
            layouts=("packed", "page_planar"),
            workspace_rows=False,
        )
        for mode in ("dsa_decode_topk", "dsa_prefill_topk")
    }
    bf16 = {
        mode: _register_topk_leaf(
            mode,
            f"bf16_{mode}",
            index_k_format="bf16",
            layouts=("packed",),
            workspace_rows=False,
        )
        for mode in ("dsa_decode_topk", "dsa_prefill_topk")
    }
    yield fp8, bf16
    Platform.override(real_platform)


def _decode_topk(
    index_k_cache: torch.Tensor,
    slot_order: str = "selection",
    *,
    solution=None,
    initial_tokens=0,
    local_tokens=0,
    **outputs,
):
    q = torch.zeros((2, 16, HEAD_DIM), dtype=torch.bfloat16)
    weights = torch.zeros((2, 16), dtype=torch.float32)
    lengths = torch.tensor([64, 64], dtype=torch.int32)
    plan = make_dsa_decode_plan(
        q,
        weights,
        lengths,
        index_k_cache,
        page_size=64,
        topk=4,
        batch_invariant=True,
        slot_order=slot_order,
        logits_dtype=torch.float32,
        forced_initial_local=bool(initial_tokens or local_tokens),
        solution=solution,
    )
    return dsa_pkg.dsa_decode_topk(
        q,
        weights,
        lengths,
        torch.zeros((2, 1), dtype=torch.int32),
        plan=plan,
        softmax_scale=1.0,
        index_k_cache=index_k_cache,
        initial_tokens=initial_tokens,
        local_tokens=local_tokens,
        **outputs,
    )


def _prefill_topk(index_k_cache: torch.Tensor, slot_order: str = "selection", **extra):
    return dsa_pkg.dsa_prefill_topk(
        torch.zeros((2, 16, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((2, 16), dtype=torch.float32),
        torch.arange(16, dtype=torch.int64),
        torch.tensor([0, 0], dtype=torch.int32),
        torch.tensor([8, 16], dtype=torch.int32),
        topk=4,
        softmax_scale=1.0,
        batch_invariant=True,
        index_k_cache=index_k_cache,
        page_size=64,
        slot_order=slot_order,
        **extra,
        logits_dtype=torch.float32,
    )


def test_bf16_plane_selects_the_bf16_leaf(topk_leaves):
    fp8, bf16 = topk_leaves
    plane = torch.zeros((128, HEAD_DIM), dtype=torch.bfloat16)
    _decode_topk(plane)
    _prefill_topk(plane)
    assert len(bf16["dsa_decode_topk"]) == 1
    assert len(bf16["dsa_prefill_topk"]) == 1
    assert bf16["dsa_decode_topk"][0]["index_k_cache"] is plane
    assert not fp8["dsa_decode_topk"] and not fp8["dsa_prefill_topk"]


def test_uint8_planes_select_the_fp8_leaf_by_layout(topk_leaves):
    fp8, bf16 = topk_leaves
    _decode_topk(torch.zeros((128, FP8_ROW_BYTES), dtype=torch.uint8))
    _prefill_topk(torch.zeros((2, 64, FP8_ROW_BYTES), dtype=torch.uint8))
    assert len(fp8["dsa_decode_topk"]) == 1 and len(fp8["dsa_prefill_topk"]) == 1
    assert not bf16["dsa_decode_topk"] and not bf16["dsa_prefill_topk"]
    # A page-planar plane never reaches a packed-only bf16 leaf either way.
    assert dsa_pkg._index_k_plane_traits(
        torch.zeros((2, 64, FP8_ROW_BYTES), dtype=torch.uint8), HEAD_DIM
    ) == {"index_k_format": "fp8_scaled", "index_k_layout": "page_planar"}


def test_bf16_plane_only_with_the_bf16_leaf_registered_is_the_only_match(
    fresh_registry, h100_platform
):
    _ = fresh_registry
    real_platform = Platform.get()
    Platform.override(h100_platform)
    try:
        _register_topk_leaf(
            "dsa_decode_topk",
            "fp8_only",
            index_k_format="fp8_scaled",
            layouts=("packed", "page_planar"),
            workspace_rows=False,
        )
        # Honest labelling: a bf16 plane is never scored as FP8 bytes.
        with pytest.raises(NoKernelFoundError):
            _decode_topk(torch.zeros((128, HEAD_DIM), dtype=torch.bfloat16))
    finally:
        Platform.override(real_platform)


def test_unknown_plane_dtypes_and_shapes_are_refused(topk_leaves):
    with pytest.raises(TypeError, match="no registered format"):
        _decode_topk(torch.zeros((128, HEAD_DIM), dtype=torch.float16))
    with pytest.raises(ValueError, match="packed \\[slots, head_dim\\]"):
        _decode_topk(torch.zeros((2, 64, HEAD_DIM), dtype=torch.bfloat16))


def test_candidate_lens_cpu_reaches_only_leaves_declaring_the_feature(
    fresh_registry, h100_platform
):
    """An opaque ``*args, **kwargs`` wrapper (the AMD gluon registrations)
    that does not declare ``CANDIDATE_LENS_CPU_FEATURE`` never receives the
    keyword its launcher cannot take; a leaf declaring it does."""
    _ = fresh_registry
    real_platform = Platform.get()
    Platform.override(h100_platform)
    try:
        seen: dict[str, list] = {"silent": [], "declaring": []}

        def register(name: str, *, declares: bool):
            def launcher(**kwargs):
                seen[name].append(kwargs)
                tokens = kwargs["q"].shape[0]
                return (
                    torch.full((tokens, int(kwargs["topk"])), -1, dtype=torch.int32),
                    torch.zeros((tokens,), dtype=torch.int32),
                )

            def wrapper(*args, **kwargs):
                return launcher(*args, **kwargs)

            features = {"batch_invariant", "forced_initial_local"}
            if declares:
                features.add(dsa_pkg.CANDIDATE_LENS_CPU_FEATURE)
            KernelRegistry.get().register(
                KernelSpec(
                    name=name,
                    family="attention",
                    mode="dsa_prefill_topk",
                    solution=name,
                    format_signatures=_topk_signature(),
                    traits={
                        "logits_dtype": frozenset({torch.float32}),
                        "index_k_format": frozenset({"fp8_scaled"}),
                    },
                    features=frozenset(features),
                    priority=Priority.PORTABLE,
                ),
                wrapper,
            )

        register("silent", declares=False)
        register("declaring", declares=True)
        lens = torch.tensor([8, 16], dtype=torch.int64)
        plane = torch.zeros((128, FP8_ROW_BYTES), dtype=torch.uint8)
        _prefill_topk(plane, candidate_lens_cpu=lens, solution="silent")
        _prefill_topk(plane, candidate_lens_cpu=lens, solution="declaring")
        assert "candidate_lens_cpu" not in seen["silent"][0]
        assert seen["declaring"][0]["candidate_lens_cpu"] is lens
    finally:
        Platform.override(real_platform)


# --- top-k leaves: slot_order ------------------------------------------------


@pytest.fixture
def ordering_topk_leaves(fresh_registry, h100_platform):
    """A silent bf16 leaf and one declaring ``slot_order`` per top-k mode."""
    _ = fresh_registry
    real_platform = Platform.get()
    Platform.override(h100_platform)
    silent = {
        mode: _register_topk_leaf(
            mode,
            f"silent_{mode}",
            index_k_format="bf16",
            layouts=("packed",),
            workspace_rows=False,
        )
        for mode in ("dsa_decode_topk", "dsa_prefill_topk")
    }
    ordering = {
        mode: _register_topk_leaf(
            mode,
            f"ordering_{mode}",
            index_k_format="bf16",
            layouts=("packed",),
            workspace_rows=False,
            slot_orders=("sorted", "selection"),
        )
        for mode in ("dsa_decode_topk", "dsa_prefill_topk")
    }
    yield silent, ordering
    Platform.override(real_platform)


_TOPK_CALLS = {"dsa_decode_topk": _decode_topk, "dsa_prefill_topk": _prefill_topk}


@pytest.mark.parametrize("mode", ["dsa_decode_topk", "dsa_prefill_topk"])
def test_topk_selection_order_is_served_by_a_silent_leaf_without_the_keyword(
    ordering_topk_leaves, mode
):
    silent, _ = ordering_topk_leaves
    plane = torch.zeros((128, HEAD_DIM), dtype=torch.bfloat16)
    _TOPK_CALLS[mode](plane, slot_order="selection", solution=f"silent_{mode}")
    assert len(silent[mode]) == 1 and "slot_order" not in silent[mode][0]


@pytest.mark.parametrize("mode", ["dsa_decode_topk", "dsa_prefill_topk"])
def test_topk_sorted_order_reaches_a_declaring_leaf_as_the_keyword(
    ordering_topk_leaves, mode
):
    """Only the top-k leaf knows a slot's position, so the ascending-position
    order of ``"sorted"`` is its to emit: it receives the keyword."""
    _, ordering = ordering_topk_leaves
    plane = torch.zeros((128, HEAD_DIM), dtype=torch.bfloat16)
    _TOPK_CALLS[mode](plane, slot_order="sorted", solution=f"ordering_{mode}")
    assert ordering[mode][0]["slot_order"] == "sorted"
    _TOPK_CALLS[mode](plane, slot_order="selection", solution=f"ordering_{mode}")
    assert ordering[mode][1]["slot_order"] == "selection"


@pytest.mark.parametrize("mode", ["dsa_decode_topk", "dsa_prefill_topk"])
def test_topk_sorted_order_refuses_a_silent_leaf(ordering_topk_leaves, mode):
    """A leaf that cannot order by position is refused rather than letting the
    core sort by slot, which follows the page placement, not the positions."""
    plane = torch.zeros((128, HEAD_DIM), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="does not declare the slot_order"):
        _TOPK_CALLS[mode](plane, slot_order="sorted", solution=f"silent_{mode}")


# --- workspace rows: index keys handed in workspace-row order -----------------

ROWS = 16
FP8_ROWS = {
    "index_k_fp8": torch.zeros((ROWS, HEAD_DIM), dtype=torch.float8_e4m3fn),
    "index_k_scale": torch.zeros((ROWS, HEAD_DIM // 128), dtype=torch.float32),
}
BF16_ROWS = {"index_k_bf16": torch.zeros((ROWS, HEAD_DIM), dtype=torch.bfloat16)}


def _prefill_topk_rows(**rows):
    # page_size names the page geometry a leaf pins (the stubs declare 64)
    # even though rows carry no plane; a leaf without the trait ignores it.
    return dsa_pkg.dsa_prefill_topk(
        torch.zeros((2, 16, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((2, 16), dtype=torch.float32),
        torch.arange(ROWS, dtype=torch.int64),
        torch.tensor([0, 0], dtype=torch.int32),
        torch.tensor([8, 16], dtype=torch.int32),
        topk=4,
        softmax_scale=1.0,
        batch_invariant=True,
        page_size=64,
        **rows,
        slot_order="selection",
        logits_dtype=torch.float32,
    )


@pytest.fixture
def row_leaves(fresh_registry, h100_platform):
    """Per format, one leaf that only reads planes and one that also takes
    rows in workspace-row order (``INDEX_K_WORKSPACE_ROWS_FEATURE``)."""
    _ = fresh_registry
    real_platform = Platform.get()
    Platform.override(h100_platform)
    leaves = {}
    for index_k_format, layouts in (
        ("fp8_scaled", ("packed", "page_planar")),
        ("bf16", ("packed",)),
    ):
        for takes_rows in (False, True):
            name = f"{index_k_format}_{'rows' if takes_rows else 'plane'}"
            leaves[name] = _register_topk_leaf(
                "dsa_prefill_topk",
                name,
                index_k_format=index_k_format,
                layouts=layouts,
                workspace_rows=takes_rows,
            )
    yield leaves
    Platform.override(real_platform)


def test_workspace_rows_select_the_declaring_leaf_of_their_format(row_leaves):
    _prefill_topk_rows(**FP8_ROWS)
    _prefill_topk_rows(**BF16_ROWS)
    assert len(row_leaves["fp8_scaled_rows"]) == 1
    assert len(row_leaves["bf16_rows"]) == 1
    assert not row_leaves["fp8_scaled_plane"] and not row_leaves["bf16_plane"]
    fp8_call = row_leaves["fp8_scaled_rows"][0]
    assert fp8_call["index_k_fp8"] is FP8_ROWS["index_k_fp8"]
    assert fp8_call["index_k_scale"] is FP8_ROWS["index_k_scale"]
    assert "index_k_bf16" not in fp8_call
    bf16_call = row_leaves["bf16_rows"][0]
    assert bf16_call["index_k_bf16"] is BF16_ROWS["index_k_bf16"]
    assert "index_k_fp8" not in bf16_call and "index_k_scale" not in bf16_call
    assert bf16_call["index_k_cache"] is None


def test_a_plane_only_leaf_never_receives_the_row_keywords(row_leaves):
    """The row keywords are routed by the registered feature, like
    ``candidate_lens_cpu``: a leaf without it is not handed them even when it
    is the one selected (here through the plane)."""
    _prefill_topk(torch.zeros((128, FP8_ROW_BYTES), dtype=torch.uint8))
    _prefill_topk(torch.zeros((128, HEAD_DIM), dtype=torch.bfloat16))
    for name in ("fp8_scaled_plane", "fp8_scaled_rows", "bf16_plane", "bf16_rows"):
        for call in row_leaves[name]:
            assert not {"index_k_fp8", "index_k_scale", "index_k_bf16"} & set(call)


def test_a_plane_only_leaf_is_never_selected_for_workspace_rows(
    fresh_registry, h100_platform
):
    """The failure for rows without a declaring leaf is at selection -- the
    plane-only leaf (what ``triton_dsa_prefill_topk_fp8`` is) never runs."""
    _ = fresh_registry
    real_platform = Platform.get()
    Platform.override(h100_platform)
    try:
        plane_only = _register_topk_leaf(
            "dsa_prefill_topk",
            "fp8_plane",
            index_k_format="fp8_scaled",
            layouts=("packed", "page_planar"),
            workspace_rows=False,
        )
        with pytest.raises(NoKernelFoundError):
            _prefill_topk_rows(**FP8_ROWS)
        with pytest.raises(NoKernelFoundError):
            _prefill_topk_rows(**BF16_ROWS)
        assert not plane_only
        # The plane itself still reaches it.
        _prefill_topk(torch.zeros((128, FP8_ROW_BYTES), dtype=torch.uint8))
        assert len(plane_only) == 1
    finally:
        Platform.override(real_platform)


@pytest.mark.parametrize("how", ["override", "solution", "env"])
def test_an_override_cannot_force_a_plane_only_leaf_onto_workspace_rows(
    row_leaves, monkeypatch, how
):
    """An override skips traits, not required features: forcing the plane-only
    leaf (``override=`` by name or the environment override, which name the
    missing feature; ``solution=``, which filters on it) for rows is a
    ``NoKernelFoundError``, never a keyword the leaf's launcher does not take."""
    if how == "env":
        monkeypatch.setenv(
            "TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_DSA_PREFILL_TOPK",
            "fp8_scaled_plane",
        )
        forced = {}
    else:
        forced = {how: "fp8_scaled_plane"}
    message = "with solution" if how == "solution" else "index_k_workspace_rows"
    with pytest.raises(NoKernelFoundError, match=message):
        _prefill_topk_rows(**FP8_ROWS, **forced)
    assert not row_leaves["fp8_scaled_plane"]
    # The same override still serves the plane.
    _prefill_topk(torch.zeros((128, FP8_ROW_BYTES), dtype=torch.uint8), **forced)
    assert len(row_leaves["fp8_scaled_plane"]) == 1
    # Forcing the declaring leaf by override hands it the rows.
    monkeypatch.delenv(
        "TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_DSA_PREFILL_TOPK", raising=False
    )
    _prefill_topk_rows(**FP8_ROWS, override="fp8_scaled_rows")
    assert row_leaves["fp8_scaled_rows"][0]["index_k_fp8"] is FP8_ROWS["index_k_fp8"]


def test_workspace_rows_come_in_one_format_and_without_a_plane(row_leaves):
    with pytest.raises(ValueError, match="two index-K formats"):
        _prefill_topk_rows(**FP8_ROWS, **BF16_ROWS)
    with pytest.raises(ValueError, match="two sources of index keys"):
        _prefill_topk_rows(
            **BF16_ROWS,
            index_k_cache=torch.zeros((128, HEAD_DIM), dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="two sources of index keys"):
        _prefill_topk_rows(
            **FP8_ROWS,
            index_k_cache=torch.zeros((128, FP8_ROW_BYTES), dtype=torch.uint8),
        )
    # Neither a plane nor rows: refused at the facade, not inside a leaf.
    with pytest.raises(ValueError, match="needs its index keys"):
        _prefill_topk_rows()
    with pytest.raises(ValueError, match="provided together"):
        _prefill_topk_rows(index_k_fp8=FP8_ROWS["index_k_fp8"])
    assert not any(row_leaves.values())


@pytest.mark.parametrize(
    "rows, message",
    [
        (
            {"index_k_bf16": torch.zeros((ROWS, HEAD_DIM), dtype=torch.uint8)},
            "index_k_bf16 holds bf16 rows",
        ),
        (
            {"index_k_bf16": torch.zeros((ROWS, HEAD_DIM // 2), dtype=torch.bfloat16)},
            "index_k_bf16 holds bf16 rows",
        ),
        (
            {"index_k_bf16": torch.zeros((ROWS + 1, HEAD_DIM), dtype=torch.bfloat16)},
            "index_k_bf16 holds bf16 rows",
        ),
        (
            {
                **FP8_ROWS,
                "index_k_fp8": torch.zeros((ROWS, HEAD_DIM), dtype=torch.int8),
            },
            "index_k_fp8 holds FP8 rows",
        ),
        (
            {
                **FP8_ROWS,
                "index_k_fp8": torch.zeros((ROWS + 1, HEAD_DIM), dtype=torch.uint8),
            },
            "index_k_fp8 holds FP8 rows",
        ),
        (
            {**FP8_ROWS, "index_k_scale": torch.zeros((ROWS, 1), dtype=torch.bfloat16)},
            "index_k_scale holds fp32 scales",
        ),
        (
            {**FP8_ROWS, "index_k_scale": torch.zeros((ROWS, 2), dtype=torch.float32)},
            "index_k_scale holds fp32 scales",
        ),
    ],
)
def test_workspace_rows_are_one_key_per_workspace_row_in_their_format(
    row_leaves, rows, message
):
    """Both forms are checked alike before selection: dtype, key width, and
    one row per entry of ``kv_workspace_slots``."""
    with pytest.raises(ValueError, match=message):
        _prefill_topk_rows(**rows)
    assert not any(row_leaves.values())
    # The FP8 bytes may come as uint8 (the gathered plane's bytes) as well.
    _prefill_topk_rows(
        **{**FP8_ROWS, "index_k_fp8": torch.zeros((ROWS, HEAD_DIM), dtype=torch.uint8)}
    )
    assert len(row_leaves["fp8_scaled_rows"]) == 1


def _probe(index_k_format: str, solution: str | None = None) -> str:
    return dsa_pkg.select_dsa_prefill_topk_for_rows(
        index_k_format=index_k_format,
        q_dtype=torch.bfloat16,
        weights_dtype=torch.float32,
        index_heads=16,
        head_dim=HEAD_DIM,
        topk=4,
        page_size=64,
        batch_invariant=True,
        solution=solution,
        logits_dtype=torch.float32,
    )


def test_the_rows_selection_can_be_probed_without_running(row_leaves):
    """``select_dsa_prefill_topk_for_rows`` is the selection the rows form
    makes, for a host to run at construction: the declaring leaf of the
    format, a ``NoKernelFoundError`` without one, and no leaf runs."""
    assert _probe("fp8_scaled") == "fp8_scaled_rows"
    assert _probe("bf16") == "bf16_rows"
    assert _probe("bf16", solution="bf16_rows") == "bf16_rows"
    with pytest.raises(NoKernelFoundError):
        _probe("bf16", solution="bf16_plane")
    with pytest.raises(NoKernelFoundError):
        _probe("fp8_scaled", solution="fp8_scaled_plane")
    with pytest.raises(ValueError, match="workspace-row order"):
        _probe("fp16")
    assert not any(row_leaves.values())


# --- sparse cores: slot_order -------------------------------------------------


def _register_core(mode: str, name: str, *, slot_orders, priority):
    calls: list[dict] = []

    def leaf(**kwargs):
        calls.append(kwargs)
        q = kwargs["q"]
        return torch.zeros((q.shape[0], q.shape[1], 512), dtype=q.dtype)

    traits = {
        "q_len": frozenset({1}),
        "kv_lora_rank": frozenset({512}),
        "qk_rope_head_dim": frozenset({64}),
        "has_kv_cache": frozenset({True}),
        "has_sparse_kv_cache": frozenset({False}),
        "logit_cap": frozenset({False}),
        "return_lse": frozenset({False}),
        "topk_layout": frozenset({"global_slots"}),
    }
    if slot_orders is not None:
        traits["slot_order"] = frozenset(slot_orders)
    spec = KernelSpec(
        name=name,
        family="attention",
        mode=mode,
        solution=name,
        format_signatures=frozenset(
            {format_signature(q=dense_tensor_format(torch.bfloat16))}
        ),
        traits=traits,
        priority=priority,
    )
    KernelRegistry.get().register(spec, leaf)
    return calls


@pytest.fixture
def cores(fresh_registry, h100_platform):
    _ = fresh_registry
    real_platform = Platform.get()
    Platform.override(h100_platform)
    silent = {
        mode: _register_core(
            mode, f"silent_{mode}", slot_orders=None, priority=Priority.PERFORMANT
        )
        for mode in ("dsa_decode", "dsa_prefill")
    }
    sorting = {
        mode: _register_core(
            mode,
            f"sorting_{mode}",
            slot_orders=("sorted", "selection"),
            priority=Priority.REFERENCE,
        )
        for mode in ("dsa_decode", "dsa_prefill")
    }
    yield silent, sorting
    Platform.override(real_platform)


def _run_core(mode: str, *, planned: bool = False, **extra):
    if planned:
        extra["kernel_plan"] = KernelPlan.select(
            "attention",
            mode,
            format_signature(q=dense_tensor_format(torch.bfloat16)),
            features=frozenset(),
            static_traits={},
            variable_traits=frozenset(),
            declared_traits=frozenset(),
            solution=extra.get("solution"),
            ignore_layout=False,
        )
    facade = dsa_pkg.dsa_decode if mode == "dsa_decode" else dsa_pkg.dsa_prefill
    return facade(
        q=torch.zeros((2, 8, 576), dtype=torch.bfloat16),
        kv_cache=torch.zeros((128, 576), dtype=torch.bfloat16),
        sparse_kv_cache=None,
        topk_slots=torch.full((2, 4), -1, dtype=torch.int32),
        topk_lens=torch.zeros((2,), dtype=torch.int32),
        max_seqlen_k=64,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=1.0,
        page_size=64,
        **extra,
    )


@pytest.mark.parametrize("planned", [False, True])
@pytest.mark.parametrize("mode", ["dsa_decode", "dsa_prefill"])
def test_selection_order_is_served_by_a_silent_core_without_the_keyword(
    cores, mode, planned
):
    silent, sorting = cores
    _run_core(mode, planned=planned, slot_order="selection")
    assert len(silent[mode]) == 1 and "slot_order" not in silent[mode][0]
    assert not sorting[mode]


@pytest.mark.parametrize("planned", [False, True])
@pytest.mark.parametrize("mode", ["dsa_decode", "dsa_prefill"])
def test_sorted_order_reaches_a_declaring_core_as_the_keyword(cores, mode, planned):
    silent, sorting = cores
    _run_core(mode, planned=planned, slot_order="sorted", solution=f"sorting_{mode}")
    assert sorting[mode][0]["slot_order"] == "sorted"
    _run_core(mode, planned=planned, slot_order="selection", solution=f"sorting_{mode}")
    assert sorting[mode][1]["slot_order"] == "selection"
    assert not silent[mode]


@pytest.mark.parametrize("planned", [False, True])
@pytest.mark.parametrize("mode", ["dsa_decode", "dsa_prefill"])
def test_sorted_order_refuses_a_silent_core(cores, mode, planned):
    silent, _ = cores
    with pytest.raises(ValueError, match="does not declare the slot_order"):
        _run_core(mode, planned=planned, slot_order="sorted")
    assert not silent[mode]


@pytest.mark.parametrize("mode", ["dsa_decode_topk", "dsa_prefill_topk"])
def test_topk_checks_current_output_rows_before_dispatch(topk_leaves, mode):
    _, bf16 = topk_leaves
    plane = torch.zeros((128, HEAD_DIM), dtype=torch.bfloat16)
    for outputs in (
        {"out": torch.empty((3, 4), dtype=torch.int32)},
        {"lens_out": torch.empty((3,), dtype=torch.int32)},
    ):
        with pytest.raises(ValueError, match="must have shape"):
            _TOPK_CALLS[mode](plane, **outputs)
    assert not bf16[mode]


@pytest.mark.parametrize("mode", ["dsa_decode_topk", "dsa_prefill_topk"])
def test_topk_passes_preallocated_buffers_and_forced_window_policy(topk_leaves, mode):
    _, bf16 = topk_leaves
    plane = torch.zeros((128, HEAD_DIM), dtype=torch.bfloat16)
    out = torch.empty((2, 4), dtype=torch.int32)
    lens = torch.empty((2,), dtype=torch.int32)
    _TOPK_CALLS[mode](plane, out=out, lens_out=lens, initial_tokens=1, local_tokens=2)
    call = bf16[mode][0]
    assert call["out"] is out and call["lens_out"] is lens
    assert call["initial_tokens"] == 1 and call["local_tokens"] == 2


# --- index candidates: pages planned once per forward -------------------------


def test_shared_candidate_pages_reuse_scoring_lengths_and_keep_empty_rows():
    lengths = torch.tensor([[0], [7]], dtype=torch.int32)
    pages = dsa_pkg.DSAIndexCandidatePages(
        None, torch.ones_like(lengths), torch.zeros_like(lengths), lengths, 1
    )
    scoring_lengths = pages.scoring_lengths
    assert pages.rows(0, 2).scoring_lengths is scoring_lengths
    assert scoring_lengths.tolist() == [[1], [7]]
    assert pages.lengths.tolist() == [[0], [7]]
    assert pages.rows(0, 1).scoring_lengths.tolist() == [[1]]


def test_planned_index_candidate_pages_reach_only_declaring_leaves(
    fresh_registry, h100_platform, monkeypatch
):
    """``plan_dsa_index_candidates`` compacts once for a leaf declaring
    ``INDEX_CANDIDATE_PAGES_FEATURE`` and returns ``None`` for any other.
    ``dsa_index_candidates`` hands a tile's rows of the plan to the declaring
    leaf only, and refuses pages planned for another leaf or other rows."""
    _ = fresh_registry
    compactions = []

    def compact(
        table, requests, causal, page_size, *, query_group_size, columns, overflow
    ):
        compactions.append(table)
        shape = (requests.numel(), table.shape[1])
        return (
            torch.zeros(shape, dtype=torch.int32),
            torch.zeros(shape, dtype=torch.int32),
            torch.zeros((shape[0], 1), dtype=torch.int32),
        )

    monkeypatch.setattr(dsa_pkg, "compact_index_pages", compact)
    seen: dict[str, list] = {"silent": [], "declaring": []}

    def register(name: str, *, declares: bool):
        def leaf(q, *args, topk, **kwargs):
            seen[name].append(kwargs)
            return (
                torch.full((q.shape[0], topk), -1, dtype=torch.int32),
                torch.full((q.shape[0], topk), -torch.inf),
            )

        KernelRegistry.get().register(
            KernelSpec(
                name=name,
                family="attention",
                mode="dsa_index_candidates",
                solution=name,
                format_signatures=_topk_signature(),
                features=frozenset(
                    {dsa_pkg.INDEX_CANDIDATE_PAGES_FEATURE} if declares else ()
                ),
                priority=Priority.PORTABLE,
                traits={"logits_dtype": frozenset({torch.float32})},
            ),
            leaf,
        )

    real_platform = Platform.get()
    Platform.override(h100_platform)
    try:
        register("silent", declares=False)
        register("declaring", declares=True)
        rows = 3
        inputs = (
            torch.zeros((rows, 2, HEAD_DIM), dtype=torch.bfloat16),
            torch.zeros((rows, 2)),
            torch.zeros((128, FP8_ROW_BYTES), dtype=torch.uint8),
            torch.ones((1, 4), dtype=torch.int32),
            torch.zeros((rows,), dtype=torch.int32),
            torch.full((rows,), 100, dtype=torch.int32),
        )
        kwargs = dict(
            page_size=64, topk=4, softmax_scale=1.0, initial_tokens=0, local_tokens=0
        )
        for solution in ("silent", "declaring"):
            assert dsa_pkg.dsa_index_candidates_accepts_pages(
                *inputs[:3], page_size=64, solution=solution, logits_dtype=torch.float32
            ) == (solution == "declaring")
        plan = dsa_pkg.plan_dsa_index_candidates
        assert (
            plan(
                *inputs,
                page_size=64,
                solution="silent",
                logits_dtype=torch.float32,
                query_group_size=None,
            )
            is None
        )
        assert not compactions
        pages = plan(
            *inputs,
            page_size=64,
            solution="declaring",
            logits_dtype=torch.float32,
            query_group_size=None,
        )
        assert pages.kernel == "declaring" and compactions == [inputs[3]]

        tile = [x[1:] if x.shape[0] == rows else x for x in inputs]
        dsa_pkg.dsa_index_candidates(
            *tile,
            solution="declaring",
            pages=pages.rows(1, rows),
            **kwargs,
            logits_dtype=torch.float32,
        )
        [call] = seen["declaring"]
        assert call["pages"].pages.shape == (rows - 1, 4)
        dsa_pkg.dsa_index_candidates(
            *inputs, solution="silent", **kwargs, logits_dtype=torch.float32
        )
        assert "pages" not in seen["silent"][0]
        with pytest.raises(ValueError, match="planned for 'declaring'"):
            dsa_pkg.dsa_index_candidates(
                *inputs,
                solution="silent",
                pages=pages,
                **kwargs,
                logits_dtype=torch.float32,
            )
        with pytest.raises(ValueError, match="rows x columns"):
            dsa_pkg.dsa_index_candidates(
                *inputs,
                solution="declaring",
                pages=pages.rows(0, 2),
                **kwargs,
                logits_dtype=torch.float32,
            )
        assert len(compactions) == 1 and len(seen["silent"]) == 1
    finally:
        Platform.override(real_platform)


@pytest.fixture
def row_mirror_leaves(fresh_registry, h100_platform):
    """CPU scoring providers exercise real selection without a GPU launcher."""
    real_platform = Platform.get()
    Platform.override(h100_platform)

    received_mirrors = []

    def score(*, row_starts_cpu=None, candidate_lens_cpu=None, **kwargs):
        received_mirrors.append((row_starts_cpu, candidate_lens_cpu))
        keys = kwargs.get("index_k_bf16", kwargs["index_k_cache"])
        q, keys = kwargs["q"].float(), keys.float()
        starts = kwargs["row_starts"] if row_starts_cpu is None else row_starts_cpu
        rows = torch.full((len(q), kwargs["topk"]), -1, dtype=torch.int32)
        lens = torch.zeros(len(q), dtype=torch.int32)
        ends = (
            kwargs["row_ends"]
            if candidate_lens_cpu is None
            else starts + candidate_lens_cpu
        )
        for token, (start, end) in enumerate(zip(starts, ends)):
            start, end = int(start), int(end)
            logits = (q[token] @ keys[start:end].T).relu()
            logits = (logits * kwargs["weights"][token, :, None]).sum(0)
            logits = logits * kwargs["softmax_scale"]
            count = min(kwargs["topk"], end - start)
            rows[token, :count] = logits.topk(count).indices + start
            lens[token] = count
        return rows, lens

    def without_mirror(**kwargs):
        if "row_starts_cpu" in kwargs:
            raise TypeError("provider does not accept row_starts_cpu")
        return score(**kwargs)

    for name, leaf, features in (
        (
            "mirror",
            score,
            {
                dsa_pkg.ROW_STARTS_CPU_FEATURE,
                dsa_pkg.CANDIDATE_LENS_CPU_FEATURE,
                dsa_pkg.INDEX_K_WORKSPACE_ROWS_FEATURE,
            },
        ),
        ("without_mirror", without_mirror, set()),
    ):
        KernelRegistry.get().register(
            KernelSpec(
                name=name,
                family="attention",
                mode="dsa_prefill_topk",
                solution=name,
                format_signatures=_topk_signature(),
                traits={
                    "logits_dtype": frozenset({torch.float32}),
                    "index_k_format": frozenset({"bf16"}),
                },
                features=frozenset(features),
                # Auto-selection must bypass the preferred unsupported leaf.
                priority=Priority.REFERENCE if features else Priority.PORTABLE,
            ),
            leaf,
        )
    try:
        yield received_mirrors
    finally:
        Platform.override(real_platform)


def _row_mirror_plan(solution):
    return KernelPlan.select(
        "attention",
        "dsa_prefill_topk",
        next(iter(_topk_signature())),
        features=frozenset(),
        static_traits={"index_k_format": "bf16"},
        variable_traits=frozenset(),
        declared_traits=frozenset(),
        solution=solution,
        ignore_layout=False,
    )


def _run_row_mirror(*, empty=False, **extra):
    starts = torch.tensor([] if empty else [0, 3], dtype=torch.int32)
    return dsa_pkg.dsa_prefill_topk(
        q=torch.ones((len(starts), 16, HEAD_DIM), dtype=torch.bfloat16),
        weights=torch.ones((len(starts), 16)),
        kv_workspace_slots=torch.arange(7, dtype=torch.int64),
        row_starts=starts,
        row_ends=torch.tensor([] if empty else [3, 7], dtype=torch.int32),
        topk=2,
        softmax_scale=1.0,
        batch_invariant=False,
        index_k_cache=torch.arange(7, dtype=torch.bfloat16)[:, None]
        .expand(7, HEAD_DIM)
        .contiguous(),
        slot_order="selection",
        **extra,
        logits_dtype=torch.float32,
    )


@pytest.mark.parametrize("dispatch", ["auto", "solution", "override", "plan"])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_row_mirror_preserves_scoring(row_mirror_leaves, dispatch, empty, dtype):
    extra = {}
    if dispatch == "plan":
        extra["kernel_plan"] = _row_mirror_plan("mirror")
    elif dispatch != "auto":
        extra[dispatch] = "mirror"
    # Non-contiguous storage is allowed; the mirror uses workspace row ids.
    starts = torch.tensor([] if empty else [0, 99, 3, 99], dtype=dtype)[::2]
    expected = _run_row_mirror(empty=empty, solution="without_mirror")
    actual = _run_row_mirror(empty=empty, row_starts_cpu=starts, **extra)
    assert row_mirror_leaves[-1][0] is starts
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference)
    if not empty:
        assert actual[0].tolist() == [[2, 1], [6, 5]]
        assert actual[1].tolist() == [2, 2]


@pytest.mark.parametrize("dispatch", ["solution", "override", "plan"])
def test_row_mirror_rejects_unsupported_provider(row_mirror_leaves, dispatch):
    extra = {}
    error = NoKernelFoundError
    if dispatch == "plan":
        extra["kernel_plan"] = _row_mirror_plan("without_mirror")
        error = ValueError
    else:
        extra[dispatch] = "without_mirror"
    with pytest.raises(error):
        _run_row_mirror(row_starts_cpu=torch.tensor([0, 3], dtype=torch.int32), **extra)
    # Explicit None has the same meaning as omission, including on saved plans.
    rows, lens = _run_row_mirror(row_starts_cpu=None, **extra)
    assert rows.tolist() == [[2, 1], [6, 5]]
    assert lens.tolist() == [2, 2]


@pytest.mark.parametrize(
    "mirror",
    [
        torch.zeros(1, dtype=torch.int32),
        torch.zeros((2, 1), dtype=torch.int32),
        torch.zeros(2, dtype=torch.bool),
        torch.zeros(2, dtype=torch.float32),
        torch.empty(2, dtype=torch.int32, device="meta"),
    ],
)
def test_row_mirror_rejects_invalid_metadata(row_mirror_leaves, mirror):
    with pytest.raises(
        ValueError, match="row_starts_cpu must be an int32 or int64 CPU tensor"
    ):
        _run_row_mirror(row_starts_cpu=mirror)


@pytest.mark.parametrize("planned", [False, True])
def test_row_mirror_with_gathered_keys_and_candidate_lengths(
    row_mirror_leaves, planned
):
    # Shared history, a nonzero workspace start, a short row and an empty row.
    starts = torch.tensor([2, 2, 6, 9], dtype=torch.int64)
    lengths = torch.tensor([1, 3, 2, 0], dtype=torch.int64)
    keys = (
        torch.arange(10, dtype=torch.bfloat16)[:, None]
        .expand(10, HEAD_DIM)
        .contiguous()
    )
    rows, lens = dsa_pkg.dsa_prefill_topk(
        q=torch.ones((4, 16, HEAD_DIM), dtype=torch.bfloat16),
        weights=torch.ones((4, 16)),
        kv_workspace_slots=torch.arange(10, dtype=torch.int64),
        row_starts=starts.to(torch.int32),
        row_ends=(starts + lengths).to(torch.int32),
        topk=2,
        softmax_scale=1.0,
        batch_invariant=False,
        index_k_bf16=keys,
        row_starts_cpu=starts,
        candidate_lens_cpu=lengths,
        slot_order="selection",
        kernel_plan=_row_mirror_plan("mirror") if planned else None,
        logits_dtype=torch.float32,
    )
    assert row_mirror_leaves[-1][0] is starts
    assert row_mirror_leaves[-1][1] is lengths
    assert rows.tolist() == [[2, -1], [4, 3], [7, 6], [-1, -1]]
    assert lens.tolist() == [1, 2, 2, 0]


@pytest.mark.parametrize(
    "option", [{"batch_invariant": True}, {"slot_order": "selection"}, {"topk": 1024}]
)
def test_decode_plan_owns_selection_arguments(scheduled_decode, option):
    rows = torch.tensor([[7]], dtype=torch.int32)
    plan = dsa_pkg.dsa_plan(seq_lens_2d=rows, config=scheduled_decode)
    with pytest.raises(TypeError, match=next(iter(option))):
        _score_with_plan(rows, plan, **option)
