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

"""The fused softmax top-k + A4W4 prep launch matches the separate launches."""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4 import mxfp4_gemm  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.n16_weights import (  # noqa: E402
    preprocess_n16_mxfp4_weights,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.route_prep import (  # noqa: E402
    launch_gluon_mxfp4_a4w4_routed_moe_apply_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.softmax_topk import (  # noqa: E402
    launch_gluon_softmax_topk_gfx950,
)

EXPERTS = 256
HIDDEN = 1024
INTER = 256
TOP_K = 8


@pytest.fixture(scope="module")
def weights() -> torch.nn.Module:
    g = torch.Generator(device="cuda").manual_seed(0)
    w = torch.nn.Module()
    w.w13_weight = torch.randint(
        0,
        256,
        (EXPERTS, 2 * INTER, HIDDEN // 2),
        device="cuda",
        dtype=torch.uint8,
        generator=g,
    )
    w.w13_weight_scale = torch.randint(
        118,
        124,
        (EXPERTS, 2 * INTER, HIDDEN // 32),
        device="cuda",
        dtype=torch.uint8,
        generator=g,
    )
    w.w2_weight = torch.randint(
        0,
        256,
        (EXPERTS, HIDDEN, INTER // 2),
        device="cuda",
        dtype=torch.uint8,
        generator=g,
    )
    w.w2_weight_scale = torch.randint(
        118,
        124,
        (EXPERTS, HIDDEN, INTER // 32),
        device="cuda",
        dtype=torch.uint8,
        generator=g,
    )
    w.w13_input_layout = "concatenated"
    w._moe_backend_state = None
    preprocess_n16_mxfp4_weights(w)
    return w


def _inputs(rows: int, dtype: torch.dtype, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=g)
    logits = (torch.randn(rows, EXPERTS, device="cuda", generator=g) * 2).to(dtype)
    return x, logits


def _separate(x, w, logits, renormalize, scale, do_finalize):
    weights, ids = launch_gluon_softmax_topk_gfx950(
        router_logits=logits,
        topk=TOP_K,
        topk_indices_dtype=torch.int32,
        renormalize=renormalize,
        routed_scaling_factor=scale,
    )
    return mxfp4_gemm.launch_gluon_mxfp4_a4w4_moe_apply_gfx950(
        x,
        w.w13_weight,
        w.w13_weight_scale,
        w.w2_weight,
        w.w2_weight_scale,
        weights,
        ids,
        do_finalize,
        swiglu_limit=0.0,
        shared=None,
        prepared=None,
    )


def _fused(x, w, logits, renormalize, scale, do_finalize, counters):
    return launch_gluon_mxfp4_a4w4_routed_moe_apply_gfx950(
        x,
        w.w13_weight,
        w.w13_weight_scale,
        w.w2_weight,
        w.w2_weight_scale,
        logits,
        TOP_K,
        renormalize,
        scale,
        do_finalize,
        counters,
        swiglu_limit=0.0,
        shared=None,
    )


@pytest.mark.parametrize("rows", [1, 8, 32, 100, 128, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("renormalize", [True, False])
def test_deferred_routes_are_bit_identical(weights, rows, dtype, renormalize):
    x, logits = _inputs(rows, dtype, seed=rows)
    counters = torch.zeros(16, device="cuda", dtype=torch.int32)
    ref_routes, ref_weights, _ = _separate(x, weights, logits, renormalize, 2.5, False)
    routes, route_weights, none = _fused(
        x, weights, logits, renormalize, 2.5, False, counters
    )
    assert none is None
    torch.testing.assert_close(route_weights, ref_weights, rtol=0, atol=0)
    torch.testing.assert_close(routes, ref_routes, rtol=0, atol=0)
    assert not counters.any(), "the last program resets the counter"


@pytest.mark.parametrize("rows", [8, 64, 200])
def test_finalized_output_is_bit_identical(weights, rows):
    x, logits = _inputs(rows, torch.bfloat16, seed=100 + rows)
    counters = torch.zeros(16, device="cuda", dtype=torch.int32)
    ref = _separate(x, weights, logits, True, 1.0, True)
    out = _fused(x, weights, logits, True, 1.0, True, counters)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_ordered_launches_reuse_counters(weights):
    counters = torch.zeros(16, device="cuda", dtype=torch.int32)
    for rows in (32, 7, 256, 32):
        x, logits = _inputs(rows, torch.bfloat16, seed=rows + 7)
        ref, ref_w, _ = _separate(x, weights, logits, True, 1.0, False)
        routes, route_w, _ = _fused(x, weights, logits, True, 1.0, False, counters)
        torch.testing.assert_close(routes, ref, rtol=0, atol=0)
        torch.testing.assert_close(route_w, ref_w, rtol=0, atol=0)


def test_row_counts_in_a_bucket_do_not_recompile(weights):
    counters = torch.zeros(16, device="cuda", dtype=torch.int32)
    x, logits = _inputs(40, torch.bfloat16, seed=1)
    _fused(x, weights, logits, True, 1.0, False, counters)
    with assert_no_triton_compile():
        for rows in (33, 37, 40, 64):
            x, logits = _inputs(rows, torch.bfloat16, seed=rows)
            _fused(x, weights, logits, True, 1.0, False, counters)


@pytest.mark.parametrize("rows", [4, 32, 256, 1100])
@pytest.mark.parametrize("renormalize", [True, False])
def test_public_dispatch_matches_the_separate_chain(rows, renormalize):
    """``moe_plan`` stating softmax top-k selects the routed kernel, whose
    ``moe_apply`` from logits (decode and prefill-sized route sets) equals the
    top-k launch followed by the precomputed-routes kernel."""
    from tokenspeed_kernel.ops.moe import moe_apply, moe_plan, moe_process_weights

    def layer():
        g = torch.Generator(device="cuda").manual_seed(0)
        w = torch.nn.Module()
        w.w13_weight = torch.randint(
            0,
            256,
            (EXPERTS, 2 * INTER, HIDDEN // 2),
            device="cuda",
            dtype=torch.uint8,
            generator=g,
        )
        w.w13_weight_scale = torch.randint(
            118,
            124,
            (EXPERTS, 2 * INTER, HIDDEN // 32),
            device="cuda",
            dtype=torch.uint8,
            generator=g,
        )
        w.w2_weight = torch.randint(
            0,
            256,
            (EXPERTS, HIDDEN, INTER // 2),
            device="cuda",
            dtype=torch.uint8,
            generator=g,
        )
        w.w2_weight_scale = torch.randint(
            118,
            124,
            (EXPERTS, HIDDEN, INTER // 32),
            device="cuda",
            dtype=torch.uint8,
            generator=g,
        )
        w.w13_input_layout = "concatenated"
        w._moe_backend_state = None
        w.top_k = TOP_K
        w._normalize_topk_weights = renormalize
        w._routed_scaling_factor = 1.0
        return w

    def plan(routing_method):
        return moe_plan(
            "mxfp4",
            input_dtype=torch.bfloat16,
            activation="silu",
            routing_mode=None,
            routing_method=routing_method,
            ispp=INTER,
            hidden=HIDDEN,
            num_experts=EXPERTS,
            top_k=TOP_K,
            swiglu_form=None,
            activation_clamped=False,
            expert_id_repeats=False,
            internal_activation_dtype="mxfp4",
            fast_math=False,
            combine_order="rank",
            features=frozenset(),
        )

    routed_plan = plan("softmax_topk")
    assert (
        routed_plan["apply_kernel_name"] == "gluon_mxfp4_a4w4_routed_moe_apply_gfx950"
    )
    chain_plan = plan(None)
    assert chain_plan["apply_kernel_name"] == "gluon_mxfp4_a4w4_moe_apply_gfx950"
    routed_w, chain_w = layer(), layer()
    moe_process_weights(routed_plan, routed_w)
    moe_process_weights(chain_plan, chain_w)

    x, logits = _inputs(rows, torch.bfloat16, seed=rows)
    weights, ids = launch_gluon_softmax_topk_gfx950(
        router_logits=logits,
        topk=TOP_K,
        topk_indices_dtype=torch.int32,
        renormalize=renormalize,
        routed_scaling_factor=1.0,
    )
    for do_finalize in (False, True):
        got = moe_apply(routed_plan, x, routed_w, logits, do_finalize=do_finalize)
        want = moe_apply(
            chain_plan,
            x,
            chain_w,
            None,
            topk_weights=weights,
            topk_ids=ids,
            do_finalize=do_finalize,
        )
        if do_finalize:
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        else:
            torch.testing.assert_close(got[0], want[0], rtol=0, atol=0)
            torch.testing.assert_close(got[1], want[1], rtol=0, atol=0)
