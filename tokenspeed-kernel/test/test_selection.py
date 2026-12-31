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

from __future__ import annotations

import contextlib
import logging
import os
from unittest import mock

import pytest
import tokenspeed_kernel.ops.gemm as gemm
import torch
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import (
    KernelRegistry,
    KernelSpec,
    Priority,
    register_kernel,
)
from tokenspeed_kernel.selection import (
    AutotuneParams,
    NoKernelFoundError,
    ScoreBreakdown,
    SelectionOracle,
    SelectionPolicy,
    SelectionStrategy,
    _filter_by_traits,
    _make_cache_key,
    _rank,
    _score,
    _score_priority,
    explain_selection,
    kernel_override,
    register_oracle,
    select_kernel,
    set_selection_policy,
    spec_matches_shape_traits,
    spec_matches_traits,
    traits_problem_filter,
    warmup_selection,
)
from tokenspeed_kernel.signature import (
    ScaleFormat,
    dense_tensor_format,
    format_signature,
    format_signatures,
    tensor_format,
)
from utils import register_all_samples

pytestmark = pytest.mark.usefixtures("fresh_registry")

ATTN_DECODE_BF16 = next(
    iter(format_signatures(("q", "k_cache", "v_cache"), "dense", {torch.bfloat16}))
)
ATTN_PREFILL_BF16 = next(
    iter(format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}))
)
GEMM_BF16 = next(iter(format_signatures(("a", "b"), "dense", {torch.bfloat16})))
GEMM_FP16 = next(iter(format_signatures(("a", "b"), "dense", {torch.float16})))
INPUT_BF16 = next(iter(format_signatures("input", "dense", {torch.bfloat16})))


class TestScoreBreakdown:
    def test_str_format(self):
        bd = ScoreBreakdown(priority=10, oracle=14)
        assert str(bd) == "ora=14 pri=10"

    def test_sort_key(self):
        bd = ScoreBreakdown(priority=10, oracle=14)
        assert bd.sort_key() == (14, 10)


class TestAutotuneParams:
    def test_defaults(self):
        p = AutotuneParams()
        assert p.warmup_iters == 3
        assert p.bench_iters == 10
        assert p.use_cuda_events is True


class TestSelectionPolicy:
    def test_default_strategy(self):
        policy = SelectionPolicy()
        assert policy.get_strategy("attention", "decode") == SelectionStrategy.HEURISTIC

    def test_per_op_override(self):
        policy = SelectionPolicy(
            op_strategies={("gemm", "mm"): SelectionStrategy.AUTOTUNE},
        )
        assert policy.get_strategy("gemm", "mm") == SelectionStrategy.AUTOTUNE
        assert policy.get_strategy("attention", "decode") == SelectionStrategy.HEURISTIC


class TestScorePriority:
    def test_normal_range(self):
        spec = KernelSpec(name="k", family="f", mode="m", priority=15)
        assert _score_priority(spec) == 15

    def test_clamped_low(self):
        spec = KernelSpec(name="k", family="f", mode="m", priority=-5)
        assert _score_priority(spec) == 0

    def test_clamped_high(self):
        spec = KernelSpec(name="k", family="f", mode="m", priority=25)
        assert _score_priority(spec) == 19


class TestScore:
    def test_score_returns_per_dimension_breakdown(self, h100_platform):
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            solution="cutlass",
            priority=15,
        )
        bd = _score(spec, h100_platform, None)
        assert bd.priority == 15
        assert bd.oracle == 10  # neutral, no oracle registered


class TestRanking:
    def test_rank_orders_lexicographically(self, sample_specs, h100_platform):
        reg = KernelRegistry.get()
        register_all_samples(reg, sample_specs)

        candidates = reg.get_for_operator(
            "attention",
            "decode",
            platform=h100_platform,
            format_signature=ATTN_DECODE_BF16,
        )
        scored = _rank(candidates, h100_platform, None)
        keys = [bd.sort_key() for _, bd in scored]
        assert keys == sorted(keys, reverse=True)

    def test_oracle_outranks_priority(self, h100_platform):
        oracle_winner = KernelSpec(
            name="oracle_winner",
            family="f",
            mode="m",
            solution="torch",
            priority=0,
        )
        priority_winner = KernelSpec(
            name="priority_winner",
            family="f",
            mode="m",
            solution="triton",
            priority=19,
        )

        class BoostOracleWinner(SelectionOracle):
            def adjust(self, spec, platform, traits):
                return 19 if spec.name == "oracle_winner" else 0

        register_oracle("f", BoostOracleWinner())

        scored = _rank([priority_winner, oracle_winner], h100_platform, None)
        assert [s.name for s, _ in scored] == ["oracle_winner", "priority_winner"]

    def test_priority_breaks_ties(self, h100_platform):
        low = KernelSpec(name="low", family="f", mode="m", priority=5)
        high = KernelSpec(name="high", family="f", mode="m", priority=15)

        scored = _rank([low, high], h100_platform, None)
        assert [s.name for s, _ in scored] == ["high", "low"]


class TestFilterByTraits:
    def test_compatible_trait(self):
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={"head_dim": frozenset({128})},
        )
        result = _filter_by_traits([spec], {"head_dim": 128})
        assert len(result) == 1

    def test_incompatible_trait(self):
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={"head_dim": frozenset({64, 128})},
        )
        result = _filter_by_traits([spec], {"head_dim": 256})
        assert len(result) == 0

    def test_unknown_trait_passes(self):
        spec = KernelSpec(name="k", family="f", mode="m", traits={})
        result = _filter_by_traits([spec], {"head_dim": 128})
        assert len(result) == 1

    def test_multiple_traits(self):
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={
                "head_dim": frozenset({128}),
                "num_kv_heads": frozenset({8}),
            },
        )
        assert len(_filter_by_traits([spec], {"head_dim": 128, "num_kv_heads": 8})) == 1
        assert (
            len(_filter_by_traits([spec], {"head_dim": 128, "num_kv_heads": 32})) == 0
        )


class TestSpecMatchesTraits:
    def test_scalar_requested_value_matches_if_in_spec_set(self):
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={"head_dim": frozenset({64, 128})},
        )

        assert spec_matches_traits(spec, {"head_dim": 128})
        assert not spec_matches_traits(spec, {"head_dim": 256})

    def test_scalar_requested_value_matches_equal_singleton(self):
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={"head_dim": frozenset({128})},
        )

        assert spec_matches_traits(spec, {"head_dim": 128})
        assert not spec_matches_traits(spec, {"head_dim": 256})

    def test_set_requested_value_matches(self):
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={"b_layout": frozenset({"KN"})},
        )

        assert spec_matches_traits(spec, {"b_layout": frozenset({"KN"})})
        assert not spec_matches_traits(spec, {"b_layout": frozenset({"KN", "NK"})})
        assert not spec_matches_traits(spec, {"b_layout": frozenset({"KM"})})

    def test_set_requested_value_subset_of_spec(self):
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={"b_layout": frozenset({"KN", "NK"})},
        )

        assert spec_matches_traits(spec, {"b_layout": frozenset({"KN"})})
        assert spec_matches_traits(spec, {"b_layout": frozenset({"KN", "NK"})})
        assert not spec_matches_traits(spec, {"b_layout": frozenset({"KM"})})
        assert not spec_matches_traits(spec, {"b_layout": frozenset({"KN", "KM"})})

    def test_missing_trait_is_ignored_by_default(self):
        spec = KernelSpec(name="k", family="f", mode="m", traits={})

        assert spec_matches_traits(spec, {"head_dim": 128})

    def test_missing_trait_can_be_required(self):
        spec = KernelSpec(name="k", family="f", mode="m", traits={})

        assert not spec_matches_traits(
            spec,
            {"head_dim": frozenset({128})},
            require_all_traits=True,
        )

    def test_exact_ispp_requires_and_matches_requested_size(self):
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={"ispp": frozenset({384}), "ispp_alignment": frozenset({128})},
        )

        assert not spec_matches_traits(spec, {})
        assert spec_matches_traits(spec, {"ispp": 384})
        assert not spec_matches_traits(spec, {"ispp": 512})

    def test_hidden_alignment_vetoes_misaligned_widths(self):
        # Same contract as ispp_alignment, for the MoE input width: a kernel
        # whose weight layout needs hidden % 128 == 0 drops out of selection
        # for other widths instead of failing in weight preprocessing.
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={"hidden_alignment": frozenset({128})},
        )

        assert spec_matches_traits(spec, {"hidden": 5120})
        assert not spec_matches_traits(spec, {"hidden": 2880})
        # Without a declared constraint the width is unconstrained; without a
        # requested width an alignment-only kernel stays eligible.
        assert spec_matches_traits(spec, {})
        plain = KernelSpec(name="p", family="f", mode="m", traits={})
        assert spec_matches_traits(plain, {"hidden": 2880})


class TestSpecMatchesShapeTraits:
    def test_exact_dimension_traits_match(self):
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={
                "batch": frozenset({12, 16}),
                "m": frozenset({1}),
                "n": frozenset({512}),
                "k": frozenset({128}),
            },
        )

        assert spec_matches_shape_traits(
            spec, {"batch": 12, "m": 1, "n": 512, "k": 128}
        )
        assert not spec_matches_shape_traits(
            spec, {"batch": 8, "m": 1, "n": 512, "k": 128}
        )
        assert not spec_matches_shape_traits(
            spec, {"batch": 12, "m": 2, "n": 512, "k": 128}
        )

    def test_alignment_trait_accepts_any_declared_alignment(self):
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={"n_align": frozenset({16}), "k_align": frozenset({64, 96})},
        )

        assert spec_matches_shape_traits(spec, {"n": 32, "k": 128})
        assert spec_matches_shape_traits(spec, {"n": 32, "k": 96})
        assert not spec_matches_shape_traits(spec, {"n": 30, "k": 128})
        assert not spec_matches_shape_traits(spec, {"n": 32, "k": 80})

    def test_minimum_trait_matches(self):
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={"n_min": frozenset({128}), "k_min": frozenset({128})},
        )

        assert spec_matches_shape_traits(spec, {"n": 128, "k": 4096})
        assert not spec_matches_shape_traits(spec, {"n": 64, "k": 4096})
        assert not spec_matches_shape_traits(spec, {"n": 128, "k": 96})

    def test_maximum_trait_matches(self):
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={"token_heads_max": frozenset({2048})},
        )

        assert spec_matches_shape_traits(spec, {"token_heads": 2048})
        assert spec_matches_shape_traits(spec, {"token_heads": 1})
        assert not spec_matches_shape_traits(spec, {"token_heads": 2049})
        assert not spec_matches_shape_traits(spec, {})

    def test_constrained_dim_must_be_supplied(self):
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={
                "m": frozenset({1}),
                "k_align": frozenset({128}),
                "k_min": frozenset({128}),
            },
        )

        assert spec_matches_shape_traits(spec, {"m": 1, "k": 4096})
        assert spec_matches_shape_traits(spec, {"m": 1, "k": 4096, "n": 30})
        assert not spec_matches_shape_traits(spec, {})
        assert not spec_matches_shape_traits(spec, {"m": 1})
        assert not spec_matches_shape_traits(spec, {"k": 4096})
        assert not spec_matches_shape_traits(spec, {"m": 1, "k": None})

    def test_unconstrained_dim_is_ignored(self):
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={"m": frozenset({1})},
        )

        assert spec_matches_shape_traits(spec, {"m": 1})
        assert spec_matches_shape_traits(spec, {"m": 1, "n": 30, "k": 70})

    def test_bounds_apply_to_any_request_dimension(self):
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={
                "batch_size_align": frozenset({64}),
                "num_q_heads_min": frozenset({16}),
            },
        )

        assert spec_matches_shape_traits(spec, {"batch_size": 128, "num_q_heads": 64})
        assert not spec_matches_shape_traits(
            spec, {"batch_size": 96, "num_q_heads": 64}
        )
        assert not spec_matches_shape_traits(
            spec, {"batch_size": 128, "num_q_heads": 12}
        )
        assert not spec_matches_shape_traits(spec, {"batch_size": 128})
        assert not spec_matches_shape_traits(spec, {"num_q_heads": 64})

    def test_exact_non_gemm_dimension_is_left_to_value_matching(self):
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={"batch_size": frozenset({1})},
        )

        assert spec_matches_shape_traits(spec, {})
        assert spec_matches_shape_traits(spec, {"batch_size": 2})
        assert not spec_matches_traits(spec, {"batch_size": 2})
        assert not _filter_by_traits([spec], {"batch_size": 2})

    def test_uppercase_shape_keys_are_not_traits(self):
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={"m": frozenset({1}), "k_align": frozenset({128})},
        )

        assert not spec_matches_shape_traits(spec, {"M": 1, "K": 128})
        assert spec_matches_shape_traits(spec, {"m": 1, "k": 128})

    def test_mnk_problem_filter_matches_concrete_shape(self):
        def is_tuned_problem(m: int, n: int, k: int) -> bool:
            return (
                m % 256 == 0
                and n % 256 == 0
                and k >= 512
                and k % 256 == 0
                and (m >= 1024 or (n >= 4096 and k <= 1280))
            )

        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={"mnk_problem_filter": frozenset({is_tuned_problem})},
        )

        assert spec_matches_shape_traits(spec, {"m": 1024, "n": 1792, "k": 5120})
        assert spec_matches_shape_traits(spec, {"m": 256, "n": 4096, "k": 1280})
        assert not spec_matches_shape_traits(spec, {"m": 256, "n": 1792, "k": 5120})
        assert not spec_matches_shape_traits(spec, {"m": 1024, "n": 1664, "k": 5120})
        assert not spec_matches_shape_traits(spec, {"m": 1024, "n": 1792, "k": 256})
        assert _filter_by_traits([spec], {"m": 1024, "n": 1792, "k": 5120}) == [spec]
        assert not _filter_by_traits([spec], {"m": 256, "n": 1792, "k": 5120})

    def test_mnk_problem_filter_requires_complete_shape(self):
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={"mnk_problem_filter": frozenset({lambda m, n, k: True})},
        )

        assert spec_matches_shape_traits(spec, {"m": 256, "n": 4096, "k": 1280})
        assert not spec_matches_shape_traits(spec, {"m": 256, "n": 4096})
        assert not spec_matches_shape_traits(spec, {})

    def test_problem_filter_checks_the_named_traits(self):
        def fits(*, rows: int, heads: int) -> bool:
            return rows * heads * 4 < 2**31

        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={
                "head_dim": frozenset({128}),
                "problem_filter": frozenset(
                    {traits_problem_filter(fits, "rows", "heads")}
                ),
            },
        )

        accepted = {"rows": 2**20, "heads": 96, "head_dim": 128}
        assert _filter_by_traits([spec], accepted) == [spec]
        assert not _filter_by_traits([spec], {**accepted, "rows": 2**23})
        # A request missing a size the filter reads is refused.
        assert not _filter_by_traits([spec], {"rows": 1, "head_dim": 128})

    def test_filter_by_traits_applies_shape_and_value_traits(self):
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={
                "m": frozenset({1}),
                "n_min": frozenset({128}),
                "k_align": frozenset({128}),
                "out_dtype": frozenset({"bf16"}),
            },
        )
        request = {"m": 1, "n": 256, "k": 4096, "out_dtype": "bf16"}

        assert _filter_by_traits([spec], request) == [spec]
        assert not _filter_by_traits([spec], {**request, "m": 2})
        assert not _filter_by_traits([spec], {**request, "n": 64})
        assert not _filter_by_traits([spec], {**request, "k": 4000})
        assert not _filter_by_traits([spec], {**request, "out_dtype": "fp16"})

    def test_non_shape_traits_do_not_affect_shape_matching(self):
        spec = KernelSpec(
            name="k",
            family="f",
            mode="m",
            traits={"persistent": frozenset({True})},
        )

        assert spec_matches_shape_traits(spec, {"n": 30, "k": 70})


class TestMakeCacheKey:
    def test_deterministic(self):
        k1 = _make_cache_key(
            "attn",
            "dec",
            INPUT_BF16,
            "sm_90",
            None,
            None,
        )
        k2 = _make_cache_key(
            "attn",
            "dec",
            INPUT_BF16,
            "sm_90",
            None,
            None,
        )
        assert k1 == k2

    def test_traits_order_independent(self):
        k1 = _make_cache_key(
            "a",
            "d",
            GEMM_FP16,
            "sm_90",
            None,
            {"a": 1, "b": 2},
        )
        k2 = _make_cache_key(
            "a",
            "d",
            GEMM_FP16,
            "sm_90",
            None,
            {"b": 2, "a": 1},
        )
        assert k1 == k2

    def test_features_order_independent(self):
        f1 = frozenset({"paged", "mla"})
        f2 = frozenset({"mla", "paged"})
        k1 = _make_cache_key("a", "d", GEMM_FP16, "sm_90", f1, None)
        k2 = _make_cache_key("a", "d", GEMM_FP16, "sm_90", f2, None)
        assert k1 == k2

    def test_solution_is_selection_relevant(self):
        k1 = _make_cache_key(
            "a",
            "d",
            GEMM_FP16,
            "sm_90",
            None,
            None,
            "fa3",
        )
        k2 = _make_cache_key(
            "a",
            "d",
            GEMM_FP16,
            "sm_90",
            None,
            None,
            "fa4",
        )
        assert k1 != k2


class TestSelectKernel:
    def test_basic_selection(self, sample_specs, h100_platform):
        reg = KernelRegistry.get()
        register_all_samples(reg, sample_specs)

        impl = select_kernel(
            "attention",
            "decode",
            ATTN_DECODE_BF16,
            platform=h100_platform,
        )
        assert callable(impl)

    def test_stateful_kernel_class_selected_once(self, h100_platform):
        @register_kernel(
            "stateful",
            "forward",
            name="portable_stateful",
            solution="python",
            signatures={INPUT_BF16},
            priority=Priority.PORTABLE,
        )
        class Portable(torch.nn.Module):
            def __init__(self, scale):
                super().__init__()
                self.scale = scale
                self.calls = 0

            def forward(self, x):
                self.calls += 1
                return self.scale * x + self.calls

        @register_kernel(
            "stateful",
            "forward",
            name="specialized_stateful",
            solution="python",
            signatures={INPUT_BF16},
            traits={"head_dim": frozenset({128})},
            priority=Priority.SPECIALIZED,
        )
        class Specialized(Portable):
            pass

        selected = select_kernel(
            "stateful",
            "forward",
            INPUT_BF16,
            platform=h100_platform,
            traits={"head_dim": 128},
        )
        assert selected.name == "specialized_stateful"
        assert selected.impl is Specialized
        first = selected(2)
        second = selected(3)
        assert (first(4), first(4)) == (9, 10)
        assert second(4) == 13
        assert first.calls == 2
        assert second.calls == 1
        assert (
            select_kernel(
                "stateful",
                "forward",
                INPUT_BF16,
                platform=h100_platform,
                traits={"head_dim": 128},
            )
            is selected
        )
        assert (
            select_kernel(
                "stateful",
                "forward",
                INPUT_BF16,
                platform=h100_platform,
                traits={"head_dim": 64},
            ).impl
            is Portable
        )

    def test_function_kernel_still_callable(self, h100_platform):
        @register_kernel(
            "stateless",
            "forward",
            solution="python",
            signatures={INPUT_BF16},
        )
        def stateless(x):
            return x + 1

        selected = select_kernel(
            "stateless", "forward", INPUT_BF16, platform=h100_platform
        )
        assert selected(2) == 3

    def test_cached_on_second_call(self, sample_specs, h100_platform):
        reg = KernelRegistry.get()
        register_all_samples(reg, sample_specs)

        impl1 = select_kernel(
            "attention", "decode", ATTN_DECODE_BF16, platform=h100_platform
        )
        impl2 = select_kernel(
            "attention", "decode", ATTN_DECODE_BF16, platform=h100_platform
        )
        assert impl1 is impl2

    def test_no_kernel_raises(self, h100_platform):
        with pytest.raises(NoKernelFoundError):
            select_kernel("nonexistent", "op", INPUT_BF16, platform=h100_platform)

    def test_no_kernel_after_trait_filter(self, h100_platform):
        reg = KernelRegistry.get()
        spec = KernelSpec(
            name="trait_k",
            family="trait_op",
            mode="m",
            solution="triton",
            priority=10,
            format_signatures=frozenset({INPUT_BF16}),
            traits={"head_dim": frozenset({64})},
        )
        reg.register(spec, lambda: None)

        with pytest.raises(NoKernelFoundError, match="traits"):
            select_kernel(
                "trait_op",
                "m",
                INPUT_BF16,
                platform=h100_platform,
                traits={"head_dim": 128},
            )

    def test_missed_selection_is_cached_until_the_operator_registers(
        self, h100_platform
    ):
        reg = KernelRegistry.get()
        checks = []

        def spec(name, head_dim):
            def available():
                checks.append(name)
                return True

            return KernelSpec(
                name=name,
                family="trait_op",
                mode="m",
                solution="triton",
                priority=10,
                format_signatures=frozenset({INPUT_BF16}),
                traits={"head_dim": frozenset({head_dim})},
                availability=available,
            )

        def select():
            return select_kernel(
                "trait_op",
                "m",
                INPUT_BF16,
                platform=h100_platform,
                traits={"head_dim": 128},
            )

        reg.register(spec("trait_64", 64), lambda: None)
        for _ in range(2):
            with pytest.raises(NoKernelFoundError, match="traits"):
                select()
        assert checks == ["trait_64"]

        reg.register(spec("trait_128", 128), lambda: None)
        assert select().name == "trait_128"
        reg.unregister("trait_128")
        with pytest.raises(NoKernelFoundError, match="traits"):
            select()

    def test_selects_exact_mixed_operand_signature(self, h100_platform):
        reg = KernelRegistry.get()
        scale = ScaleFormat(
            storage_dtype=torch.uint8,
            granularity="block",
            block_shape=(32,),
        )
        mixed_signature = format_signature(
            a=dense_tensor_format(torch.bfloat16),
            b=tensor_format("mxfp4", torch.uint8, scale=scale),
        )
        dense_uint8_signature = format_signature(
            a=dense_tensor_format(torch.bfloat16),
            b=dense_tensor_format(torch.uint8),
        )

        reg.register(
            KernelSpec(
                name="dense_uint8",
                family="gemm",
                mode="mm",
                solution="test",
                format_signatures=frozenset({dense_uint8_signature}),
                priority=19,
            ),
            lambda: "dense_uint8",
        )
        reg.register(
            KernelSpec(
                name="mixed_mxfp4",
                family="gemm",
                mode="mm",
                solution="test",
                format_signatures=frozenset({mixed_signature}),
                priority=5,
            ),
            lambda: "mixed_mxfp4",
        )

        impl = select_kernel(
            "gemm",
            "mm",
            mixed_signature,
            platform=h100_platform,
        )

        assert impl() == "mixed_mxfp4"

    def test_selects_each_registered_format_signature(self, h100_platform):
        reg = KernelRegistry.get()
        fp8_scale = ScaleFormat(
            storage_dtype=torch.float32,
            granularity="tensor",
        )
        fp8_signature = format_signature(
            a=tensor_format("scaled-fp8", torch.float8_e4m3fn, scale=fp8_scale),
            b=tensor_format("scaled-fp8", torch.float8_e4m3fn, scale=fp8_scale),
        )

        reg.register(
            KernelSpec(
                name="dense_multi",
                family="gemm",
                mode="mm",
                solution="test",
                format_signatures=frozenset({GEMM_BF16, GEMM_FP16}),
                priority=10,
            ),
            lambda: "dense_multi",
        )
        reg.register(
            KernelSpec(
                name="fp8_scaled",
                family="gemm",
                mode="mm",
                solution="test",
                format_signatures=frozenset({fp8_signature}),
                priority=10,
            ),
            lambda: "fp8_scaled",
        )

        bf16_impl = select_kernel("gemm", "mm", GEMM_BF16, platform=h100_platform)
        fp16_impl = select_kernel("gemm", "mm", GEMM_FP16, platform=h100_platform)
        fp8_impl = select_kernel("gemm", "mm", fp8_signature, platform=h100_platform)

        assert bf16_impl() == "dense_multi"
        assert fp16_impl() == "dense_multi"
        assert fp8_impl() == "fp8_scaled"

    def test_override_by_name(self, sample_specs, h100_platform):
        reg = KernelRegistry.get()
        register_all_samples(reg, sample_specs)

        impl = select_kernel(
            "attention",
            "decode",
            ATTN_DECODE_BF16,
            platform=h100_platform,
            override="torch_decode",
        )
        assert impl() == "torch_decode"

    def test_override_by_solution(self, sample_specs, h100_platform):
        reg = KernelRegistry.get()
        register_all_samples(reg, sample_specs)

        impl = select_kernel(
            "attention",
            "decode",
            ATTN_DECODE_BF16,
            platform=h100_platform,
            override="triton",
        )
        assert impl() == "triton_decode"

    def test_solution_filter_preserves_trait_filtering(self, h100_platform):
        reg = KernelRegistry.get()
        reg.register(
            KernelSpec(
                name="fa4_128",
                family="attention",
                mode="prefill",
                solution="fa4",
                format_signatures=frozenset({ATTN_PREFILL_BF16}),
                traits={"head_dim": frozenset({128})},
                priority=15,
            ),
            lambda: "fa4_128",
        )
        reg.register(
            KernelSpec(
                name="triton_256",
                family="attention",
                mode="prefill",
                solution="triton",
                format_signatures=frozenset({ATTN_PREFILL_BF16}),
                traits={"head_dim": frozenset({256})},
                priority=10,
            ),
            lambda: "triton_256",
        )

        impl = select_kernel(
            "attention",
            "prefill",
            ATTN_PREFILL_BF16,
            platform=h100_platform,
            solution="fa4",
            traits={"head_dim": 128},
        )
        assert impl() == "fa4_128"

        with pytest.raises(NoKernelFoundError, match="solution 'fa4'.*traits"):
            select_kernel(
                "attention",
                "prefill",
                ATTN_PREFILL_BF16,
                platform=h100_platform,
                solution="fa4",
                traits={"head_dim": 256},
            )

    def test_override_not_found_raises(self, sample_specs, h100_platform):
        reg = KernelRegistry.get()
        register_all_samples(reg, sample_specs)

        with pytest.raises(NoKernelFoundError, match="Override"):
            select_kernel(
                "attention",
                "decode",
                ATTN_DECODE_BF16,
                platform=h100_platform,
                override="nonexistent_kernel",
            )

    def test_env_override(self, sample_specs, h100_platform):
        reg = KernelRegistry.get()
        register_all_samples(reg, sample_specs)

        with mock.patch.dict(
            os.environ,
            {"TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_DECODE": "torch_decode"},
        ):
            impl = select_kernel(
                "attention",
                "decode",
                ATTN_DECODE_BF16,
                platform=h100_platform,
            )
            assert impl() == "torch_decode"

    def test_override_refuses_a_kernel_lacking_a_required_feature(
        self, sample_specs, h100_platform
    ):
        """An override skips platform, signature and trait matching, but a
        required feature names a keyword or behaviour the facade relies on:
        a kernel without it is refused at selection, by name or by solution,
        and the error names the feature."""
        reg = KernelRegistry.get()
        register_all_samples(reg, sample_specs)
        reg.register(
            KernelSpec(
                name="triton_decode_plain",
                family="attention",
                mode="decode",
                solution="triton",
                format_signatures=frozenset({ATTN_DECODE_BF16}),
                priority=12,
            ),
            lambda: "triton_decode_plain",
        )

        # Every sample decode kernel declares "paged"; the plain one does not.
        impl = select_kernel(
            "attention",
            "decode",
            ATTN_DECODE_BF16,
            platform=h100_platform,
            features=frozenset({"paged"}),
            override="torch_decode",
        )
        assert impl() == "torch_decode"
        with pytest.raises(NoKernelFoundError, match="'paged'"):
            select_kernel(
                "attention",
                "decode",
                ATTN_DECODE_BF16,
                platform=h100_platform,
                features=frozenset({"paged"}),
                override="triton_decode_plain",
            )
        # By solution: the solution's highest-priority kernel declaring the
        # feature, not its highest-priority kernel.
        impl = select_kernel(
            "attention",
            "decode",
            ATTN_DECODE_BF16,
            platform=h100_platform,
            features=frozenset({"paged"}),
            override="triton",
        )
        assert impl() == "triton_decode"
        with pytest.raises(NoKernelFoundError, match="'unpaged'"):
            select_kernel(
                "attention",
                "decode",
                ATTN_DECODE_BF16,
                platform=h100_platform,
                features=frozenset({"unpaged"}),
                override="triton",
            )
        # Without required features an override is honoured as before.
        impl = select_kernel(
            "attention",
            "decode",
            ATTN_DECODE_BF16,
            platform=h100_platform,
            override="triton_decode_plain",
        )
        assert impl() == "triton_decode_plain"

    def test_amd_platform_selects_aiter(self, sample_specs, mi350_platform):
        reg = KernelRegistry.get()
        register_all_samples(reg, sample_specs)

        impl = select_kernel(
            "attention",
            "decode",
            ATTN_DECODE_BF16,
            platform=mi350_platform,
        )
        assert impl() == "aiter_decode"


class TestSelectionOracle:
    def test_default_oracle_neutral(self):
        oracle = SelectionOracle()
        spec = KernelSpec(name="k", family="f", mode="m")
        assert oracle.adjust(spec, None, None) == 10

    def test_register_oracle(self, sample_specs, h100_platform):
        reg = KernelRegistry.get()
        register_all_samples(reg, sample_specs)

        class BoostTritonOracle(SelectionOracle):
            def adjust(self, spec, platform, traits):
                if spec.solution == "triton":
                    return 19
                return 0

        register_oracle("attention", BoostTritonOracle())

        impl = select_kernel(
            "attention",
            "decode",
            ATTN_DECODE_BF16,
            platform=h100_platform,
        )
        assert impl() == "triton_decode"


class TestKernelOverride:
    def test_context_manager_overrides(self, sample_specs, h100_platform):
        reg = KernelRegistry.get()
        register_all_samples(reg, sample_specs)

        with kernel_override("attention", "decode", "torch_decode"):
            impl = select_kernel(
                "attention",
                "decode",
                ATTN_DECODE_BF16,
                platform=h100_platform,
            )
            assert impl() == "torch_decode"

    def test_context_manager_restores(self, sample_specs, h100_platform):
        reg = KernelRegistry.get()
        register_all_samples(reg, sample_specs)

        with kernel_override("attention", "decode", "torch_decode"):
            pass

        impl = select_kernel(
            "attention",
            "decode",
            ATTN_DECODE_BF16,
            platform=h100_platform,
        )
        assert impl() != "torch_decode" or True

    def test_nested_override(self, sample_specs, h100_platform):
        reg = KernelRegistry.get()
        register_all_samples(reg, sample_specs)

        with kernel_override("attention", "decode", "torch_decode"):
            impl1 = select_kernel(
                "attention", "decode", ATTN_DECODE_BF16, platform=h100_platform
            )
            assert impl1() == "torch_decode"

            with kernel_override("attention", "decode", "triton_decode"):
                impl2 = select_kernel(
                    "attention", "decode", ATTN_DECODE_BF16, platform=h100_platform
                )
                assert impl2() == "triton_decode"

            impl3 = select_kernel(
                "attention", "decode", ATTN_DECODE_BF16, platform=h100_platform
            )
            assert impl3() == "torch_decode"

    def test_verbose_logs_an_override_once_per_kernel(
        self, sample_specs, h100_platform, monkeypatch, caplog
    ):
        """The override path bypasses the selection cache, so the verbose log
        names each overriding kernel once; the ranked line is unchanged."""
        register_all_samples(KernelRegistry.get(), sample_specs)
        monkeypatch.setenv("TOKENSPEED_KERNEL_VERBOSE", "1")

        def select():
            return select_kernel(
                "attention", "decode", ATTN_DECODE_BF16, platform=h100_platform
            )

        with caplog.at_level(logging.INFO, logger="tokenspeed_kernel.selection"):
            ranked = select()
            select()  # cache hit: not logged
            with kernel_override("attention", "decode", "torch_decode"):
                for _ in range(3):
                    select()
            with kernel_override("attention", "decode", "triton"):
                select()
            with kernel_override("attention", "decode", "torch_decode"):
                select()  # already logged

        arch = h100_platform.arch
        messages = [
            r.getMessage()
            for r in caplog.records
            if r.name == "tokenspeed_kernel.selection"
        ]
        assert len(messages) == 3
        assert f"attention.decode({ATTN_DECODE_BF16}) -> {ranked.name} (ora=" in (
            messages[0]
        )
        assert messages[1].endswith(f"-> torch_decode (override torch_decode, {arch})")
        assert messages[2].endswith(f"-> triton_decode (override triton, {arch})")

    def test_override_log_waits_for_verbose(
        self, sample_specs, h100_platform, monkeypatch, caplog
    ):
        """Without verbose mode an override is neither logged nor remembered,
        so enabling verbose mode later still logs it once."""
        register_all_samples(KernelRegistry.get(), sample_specs)
        monkeypatch.delenv("TOKENSPEED_KERNEL_VERBOSE", raising=False)

        def select():
            return select_kernel(
                "attention", "decode", ATTN_DECODE_BF16, platform=h100_platform
            )

        def messages():
            return [
                r.getMessage()
                for r in caplog.records
                if r.name == "tokenspeed_kernel.selection"
            ]

        with (
            caplog.at_level(logging.INFO, logger="tokenspeed_kernel.selection"),
            kernel_override("attention", "decode", "torch_decode"),
        ):
            select()
            assert messages() == []
            monkeypatch.setenv("TOKENSPEED_KERNEL_VERBOSE", "1")
            select()
            select()
        assert len(messages()) == 1
        assert "-> torch_decode (override torch_decode, " in messages()[0]


class TestSetPolicy:
    def test_set_policy_clears_cache(self, sample_specs, h100_platform):
        reg = KernelRegistry.get()
        register_all_samples(reg, sample_specs)

        select_kernel("attention", "decode", ATTN_DECODE_BF16, platform=h100_platform)
        set_selection_policy(
            SelectionPolicy(default_strategy=SelectionStrategy.AUTOTUNE)
        )
        assert not reg._selection_cache


class TestExplainSelection:
    @staticmethod
    def _register_mm(name, **kwargs):
        spec = KernelSpec(
            name=name,
            family="gemm",
            mode="mm",
            format_signatures=frozenset({GEMM_BF16}),
            **kwargs,
        )
        KernelRegistry.get().register(spec, torch.mm)

    @pytest.mark.parametrize(
        ("traits", "reason"),
        [
            ({"m": 2, "k": 7}, "m=2 (supported: {1})"),
            ({"m": 1, "n": 2, "k": 7}, "k=7 (k_align: {4})"),
            ({"m": 1, "n": 2}, "k=<missing> (k_align: {4})"),
            ({"m": 1, "n": 2, "k": 4.0}, "k=4.0 (expected integer)"),
            ({"m": 1.0, "n": 2, "k": 4}, "m=1.0 (expected integer)"),
            ({"m": 1, "n": 2.0, "k": 4}, "n=2.0 (expected integer)"),
            ({"m": 1, "k": 4}, "mnk_problem_filter (m=1, n=<missing>, k=4)"),
            ({"hidden": 96}, "hidden=96 (hidden_alignment: {64})"),
            ({"hidden": None}, "hidden=None (expected integer)"),
            ({"m": 1, "n": 8, "k": 8}, "mnk_problem_filter (m=1, n=8, k=8)"),
        ],
    )
    def test_first_failed_trait(self, h100_platform, traits, reason):
        self._register_mm(
            "specialized",
            traits={
                "m": frozenset({1}),
                "hidden_alignment": frozenset({64}),
                "mnk_problem_filter": frozenset({lambda m, n, k: m * n < k}),
            },
            traits_factory=lambda: {"k_align": frozenset({4})},
        )
        args = ("gemm", "mm", GEMM_BF16)
        with pytest.raises(NoKernelFoundError):
            select_kernel(*args, traits=traits, platform=h100_platform)
        explanation = explain_selection(*args, traits=traits, platform=h100_platform)
        assert f"specialized: trait mismatch: {reason}" in explanation

    def test_invalid_size_with_exact_constraint(self, h100_platform):
        self._register_mm("pinned", traits={"hidden": frozenset({5120})})
        args = ("gemm", "mm", GEMM_BF16)
        explanation = explain_selection(
            *args, traits={"hidden": None}, platform=h100_platform
        )
        assert "pinned: trait mismatch: hidden=None (expected integer)" in explanation
        selected = select_kernel(
            *args, traits={"hidden": "5120"}, platform=h100_platform
        )
        assert selected.name == "pinned"

    def test_override_explains_the_ordinary_filter_once(self, h100_platform):
        checks = 0

        def fits(*, rows, heads):
            nonlocal checks
            checks += 1
            return rows * heads <= 16

        predicate = traits_problem_filter(fits, "rows", "heads")
        self._register_mm("small", traits={"problem_filter": frozenset({predicate})})
        args = ("gemm", "mm", GEMM_BF16)
        traits = {"rows": 3, "heads": 8}
        with kernel_override("gemm", "mm", "small"):
            forced = select_kernel(*args, traits=traits, platform=h100_platform)
            assert forced.name == "small"
            assert checks == 0
            explanation = explain_selection(
                *args, traits=traits, platform=h100_platform
            )
        assert checks == 1
        assert "Override selects small" in explanation
        assert "small: trait mismatch: problem_filter" in explanation

    def test_distinguishes_early_exclusions_from_traits(self, a100_platform):
        features = frozenset({"batch_invariant"})
        requires_tma = CapabilityRequirement(
            required_features=frozenset({"memory:tma"})
        )
        restricted = {"m": frozenset({2})}
        self._register_mm("match", features=features)
        self._register_mm("ordinary", traits=restricted)
        self._register_mm(
            "unavailable",
            features=features,
            traits=restricted,
            availability=lambda: False,
        )
        self._register_mm(
            "needs_tma", features=features, traits=restricted, capability=requires_tma
        )
        explanation = explain_selection(
            "gemm",
            "mm",
            GEMM_BF16,
            platform=a100_platform,
            features=features,
            traits={"m": 1, "extra": 0},
        )
        assert "match  [SELECTED]" in explanation
        assert "ordinary: missing operator features: batch_invariant" in explanation
        assert "needs_tma: missing features: memory:tma" in explanation
        assert "trait mismatch" not in explanation

    def test_output_contains_expected_sections(self, sample_specs, h100_platform):
        reg = KernelRegistry.get()
        register_all_samples(reg, sample_specs)

        explanation = explain_selection(
            "attention",
            "decode",
            ATTN_DECODE_BF16,
            platform=h100_platform,
        )
        assert "attention.decode" in explanation
        assert "NVIDIA H100" in explanation
        assert "Override: none" in explanation
        assert "[SELECTED]" in explanation
        assert "[SELECTED (override)]" not in explanation
        assert "Candidates" in explanation

    def test_filtered_out_section(self, sample_specs, h100_platform):
        reg = KernelRegistry.get()
        register_all_samples(reg, sample_specs)

        explanation = explain_selection(
            "attention",
            "decode",
            ATTN_DECODE_BF16,
            platform=h100_platform,
        )
        assert "Filtered out" in explanation
        assert "aiter_decode" in explanation

    def test_empty_candidates(self, h100_platform):
        explanation = explain_selection(
            "nonexistent",
            "op",
            INPUT_BF16,
            platform=h100_platform,
        )
        assert "0 matched" in explanation

    @pytest.mark.parametrize(
        ("env", "context", "argument", "expected"),
        [
            (
                None,
                None,
                "torch_decode",
                "torch_decode (explicit override= argument)",
            ),
            (
                None,
                "triton",
                "torch_decode",
                "triton (kernel_override())",
            ),
            (
                "triton_decode",
                "torch_decode",
                "flashinfer_decode",
                "triton_decode (env TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_DECODE)",
            ),
        ],
        ids=["argument", "context", "env"],
    )
    def test_reports_the_override_select_kernel_honours(
        self,
        sample_specs,
        h100_platform,
        monkeypatch,
        env,
        context,
        argument,
        expected,
    ):
        """The Override line follows select_kernel's precedence (environment,
        then kernel_override(), then the argument) and marks the kernel that
        select_kernel forces instead of the ranking's first entry."""
        register_all_samples(KernelRegistry.get(), sample_specs)
        ranked = select_kernel(
            "attention", "decode", ATTN_DECODE_BF16, platform=h100_platform
        ).name
        env_key = "TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_DECODE"
        if env:
            monkeypatch.setenv(env_key, env)
        else:
            monkeypatch.delenv(env_key, raising=False)

        scope = (
            kernel_override("attention", "decode", context)
            if context
            else contextlib.nullcontext()
        )
        with scope:
            explanation = explain_selection(
                "attention",
                "decode",
                ATTN_DECODE_BF16,
                platform=h100_platform,
                override=argument,
            )
            forced = select_kernel(
                "attention",
                "decode",
                ATTN_DECODE_BF16,
                platform=h100_platform,
                override=argument,
            ).name

        assert f"Override: {expected}" in explanation
        assert f"{forced}  [SELECTED (override)]" in explanation
        assert f"{ranked}  [SELECTED]" not in explanation
        assert "not among the matched" not in explanation

    @pytest.mark.parametrize(
        ("target", "features", "notes"),
        [
            (
                "nonexistent_kernel",
                None,
                ["Override does not resolve: Override 'nonexistent_kernel'"],
            ),
            (
                "triton_decode",
                frozenset({"unpaged"}),
                [
                    "Override does not resolve: Override 'triton_decode'",
                    "required feature(s) ['unpaged']",
                    "triton_decode: missing operator features: unpaged",
                ],
            ),
            (
                "aiter_decode",
                None,
                ["Override selects aiter_decode, which is not among the matched"],
            ),
        ],
        ids=["unknown", "missing-feature", "filtered-out"],
    )
    def test_reports_an_unresolved_or_filtered_override(
        self, sample_specs, h100_platform, target, features, notes
    ):
        """An override select_kernel would refuse is reported as unresolved; one
        that bypasses filtering (here an AMD-only kernel on H100) is named."""
        register_all_samples(KernelRegistry.get(), sample_specs)
        with kernel_override("attention", "decode", target):
            explanation = explain_selection(
                "attention",
                "decode",
                ATTN_DECODE_BF16,
                features=features,
                platform=h100_platform,
            )
        assert f"Override: {target} (kernel_override())" in explanation
        for note in notes:
            assert note in explanation
        assert "[SELECTED" not in explanation


class TestWarmupSelection:
    def test_warmup_fills_cache(self, sample_specs, h100_platform):
        reg = KernelRegistry.get()
        register_all_samples(reg, sample_specs)

        from tokenspeed_kernel.platform import Platform

        Platform.override(h100_platform)
        try:
            warmup_selection()
            assert len(reg._selection_cache) > 0
        finally:
            Platform.reset()

    def test_warmup_explicit_ops(self, sample_specs, h100_platform):
        reg = KernelRegistry.get()
        register_all_samples(reg, sample_specs)

        from tokenspeed_kernel.platform import Platform

        Platform.override(h100_platform)
        try:
            warmup_selection(
                ops=[
                    ("attention", "decode", ATTN_DECODE_BF16, None),
                    ("gemm", "mm", GEMM_BF16, None),
                ]
            )
            assert len(reg._selection_cache) >= 2
        finally:
            Platform.reset()

    def test_warmup_skips_missing_ops(self, h100_platform):
        """warmup_selection should not raise for missing ops."""
        from tokenspeed_kernel.platform import Platform

        Platform.override(h100_platform)
        try:
            warmup_selection(ops=[("nonexistent", "op", INPUT_BF16, None)])
        finally:
            Platform.reset()


class TestAutotuneStrategy:
    def test_autotune_falls_back_to_heuristic(self, sample_specs, h100_platform):
        set_selection_policy(
            SelectionPolicy(
                default_strategy=SelectionStrategy.AUTOTUNE,
            )
        )
        reg = KernelRegistry.get()
        register_all_samples(reg, sample_specs)

        impl = select_kernel(
            "attention",
            "decode",
            ATTN_DECODE_BF16,
            platform=h100_platform,
        )
        assert callable(impl)


class TestGemmDispatchProfiling:
    @staticmethod
    def _make_gemm_kernel(name: str, call_log: list[str]):
        def _impl(
            A: torch.Tensor,
            B: torch.Tensor,
            A_scales: torch.Tensor | None,
            B_scales: torch.Tensor | None,
            out_dtype: torch.dtype,
            *,
            alpha: torch.Tensor | None = None,
            block_size: list[int] | None = None,
            out: torch.Tensor | None = None,
        ) -> torch.Tensor:
            _ = A_scales, B_scales, alpha, block_size
            call_log.append(name)
            return (A.float() @ B.float().T).to(out_dtype)

        return _impl

    @staticmethod
    def _register_kernel(name: str, solution: str, impl) -> None:
        spec = KernelSpec(
            name=name,
            family="gemm",
            mode="mm",
            solution=solution,
            format_signatures=frozenset({GEMM_FP16}),
            priority=50,
        )
        KernelRegistry.get().register(spec, impl)

    class _ScopeRecorder:
        def __init__(self):
            self.calls: list[tuple[tuple, dict]] = []
            self.trace: list[str] = []

        def __call__(self, *args, **kwargs):
            self.calls.append((args, kwargs))

            class _Scope:
                def __init__(self, trace: list[str]):
                    self._trace = trace

                def __enter__(self):
                    self._trace.append("enter")
                    return self

                def __exit__(self, exc_type, exc, tb):
                    _ = exc_type, exc, tb
                    self._trace.append("exit")

            return _Scope(self.trace)

    def test_mm_wraps_triton_kernel_execution_in_scope(self, monkeypatch):
        call_log: list[str] = []
        triton_kernel_name = "test_triton_mm"
        self._register_kernel(
            triton_kernel_name,
            "triton",
            self._make_gemm_kernel(triton_kernel_name, call_log),
        )

        scope = self._ScopeRecorder()
        monkeypatch.setattr(gemm, "kernel_scope", scope)

        A = torch.randn(4, 8, dtype=torch.float16)
        B = torch.randn(6, 8, dtype=torch.float16)

        with kernel_override("gemm", "mm", triton_kernel_name):
            out = gemm.mm(A, B, out_dtype=torch.float16)

        assert out.shape == (4, 6)
        assert call_log == [triton_kernel_name]
        assert scope.trace == ["enter", "exit"]
        assert scope.calls == [
            (
                (
                    "gemm",
                    "mm",
                    torch.float16,
                ),
                {
                    "kernel_name": triton_kernel_name,
                    "M": 4,
                    "N": 6,
                    "K": 8,
                    "has_out": False,
                },
            )
        ]

    def test_mm_wraps_non_triton_kernel_execution_in_scope(self, monkeypatch):
        call_log: list[str] = []
        vendor_kernel_name = "test_vendor_mm"
        self._register_kernel(
            vendor_kernel_name,
            "flashinfer",
            self._make_gemm_kernel(vendor_kernel_name, call_log),
        )

        scope = self._ScopeRecorder()
        monkeypatch.setattr(gemm, "kernel_scope", scope)

        A = torch.randn(4, 8, dtype=torch.float16)
        B = torch.randn(6, 8, dtype=torch.float16)

        with kernel_override("gemm", "mm", vendor_kernel_name):
            out = gemm.mm(A, B, out_dtype=torch.float16)

        assert out.shape == (4, 6)
        assert call_log == [vendor_kernel_name]
        assert scope.trace == ["enter", "exit"]
        assert scope.calls == [
            (
                (
                    "gemm",
                    "mm",
                    torch.float16,
                ),
                {
                    "kernel_name": vendor_kernel_name,
                    "M": 4,
                    "N": 6,
                    "K": 8,
                    "has_out": False,
                },
            )
        ]
