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

"""The package prefill's publishing top-k reduction on one GPU.

Every heap base is this GPU's counters, so all 8 owners' publishes land in the
local counters: tile ``c`` must reach ``8 * routed_publish_counts(rows)[c]``.
"""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4, make_mxfp4_moe_weights

pytest.importorskip(
    "tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4",
    reason="tokenspeed-kernel-amd is required for Gluon MXFP4 MoE tests",
)

import tokenspeed_kernel.ops.moe.gluon  # noqa: E402, F401
from tokenspeed_kernel.ops.moe import moe_apply as kernel_moe_apply  # noqa: E402
from tokenspeed_kernel.ops.moe import moe_plan as kernel_moe_plan  # noqa: E402
from tokenspeed_kernel.ops.moe import (  # noqa: E402
    moe_process_weights as kernel_moe_process_weights,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup  # noqa: E402
from tokenspeed_kernel_amd._triton import triton  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.prefill_publish import (  # noqa: E402
    RoutedRowsPublish,
    gluon_mxfp4_moe_stage2_reduce_publish_rows_gfx950,
    launch_gluon_mxfp4_moe_stage2_reduce_publish_rows_gfx950,
    publishing_package_prefill_rows,
    routed_publish_counts,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.prefill_stage2 import (  # noqa: E402
    gluon_mxfp4_moe_stage2_reduce_kernel,
)

requires_cdna4 = pytest.mark.skipif(
    not is_cdna4(), reason="AMD CDNA4 is required to launch Gluon MoE kernels"
)


def _local_publish() -> RoutedRowsPublish:
    counters = torch.zeros(8, dtype=torch.int32, device="cuda")
    return RoutedRowsPublish(counters, (counters.data_ptr(),) * 8, 3)


def _plain_reduce(partials: torch.Tensor) -> torch.Tensor:
    rows, top_k, n = partials.shape
    out = torch.empty(rows, n, dtype=torch.bfloat16, device="cuda")
    gluon_mxfp4_moe_stage2_reduce_kernel[(rows * triton.cdiv(n, 256),)](
        partials,
        out,
        rows,
        n,
        partials.stride(0),
        partials.stride(1),
        partials.stride(2),
        out.stride(0),
        out.stride(1),
        BLOCK_M=1,
        BLOCK_N=256,
        TOP_K=top_k,
        MASK_INVALID_ROUTES=False,
        num_warps=1,
    )
    return out


@pytest.mark.parametrize(
    ("rows", "counts"),
    [
        (8, (1,)),
        (1032, (17,)),
        (2048, (32,)),
        (4104, (32, 32, 1)),
        (8192, (32, 32, 32, 32)),
    ],
)
def test_publish_counts_one_per_row_group_of_each_owner_tile(
    rows: int, counts: tuple[int, ...]
) -> None:
    assert routed_publish_counts(rows) == counts


def test_publish_counts_reject_rows_owners_cannot_split() -> None:
    with pytest.raises(ValueError):
        routed_publish_counts(1028)


@requires_cdna4
@pytest.mark.parametrize("rows", [8, 1032, 4104])
def test_publishing_reduce_matches_plain_reduce_and_counts_tiles(rows: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(rows)
    partials = torch.randn(
        rows, 16, 3584, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    publish = _local_publish()
    out = torch.empty(rows, 3584, dtype=torch.bfloat16, device="cuda")
    launch_gluon_mxfp4_moe_stage2_reduce_publish_rows_gfx950(partials, out, publish)
    assert torch.equal(out, _plain_reduce(partials))
    counts = routed_publish_counts(rows)
    assert publish.counters[: len(counts)].tolist() == [8 * c for c in counts]
    # Counters accumulate across calls; nothing resets them.
    launch_gluon_mxfp4_moe_stage2_reduce_publish_rows_gfx950(partials, out, publish)
    assert publish.counters[: len(counts)].tolist() == [16 * c for c in counts]
    assert publish.counters[len(counts) :].eq(0).all()


@requires_cdna4
def test_publishing_reduce_compiles_once_for_every_row_count() -> None:
    publish = _local_publish()

    def run(rows: int) -> None:
        partials = torch.zeros(rows, 16, 3584, dtype=torch.bfloat16, device="cuda")
        out = torch.empty(rows, 3584, dtype=torch.bfloat16, device="cuda")
        launch_gluon_mxfp4_moe_stage2_reduce_publish_rows_gfx950(partials, out, publish)

    run(64)
    with assert_no_triton_compile(gluon_mxfp4_moe_stage2_reduce_publish_rows_gfx950):
        for rows in (8, 24, 1032, 2048, 2056):
            run(rows)


@requires_cdna4
def test_published_package_prefill_keeps_the_finalized_bits() -> None:
    # Past 2048 rows the package prefill already reduces through partials,
    # so publishing must leave every bit of the finalized rows unchanged.
    rows, experts, latent, intermediate, top_k = 2056, 32, 3584, 384, 16
    generator = torch.Generator(device="cuda").manual_seed(2056)
    raw = make_mxfp4_moe_weights(experts, latent, intermediate, generator)
    module = torch.nn.Module()
    module.w13_weight = torch.nn.Parameter(raw["w13_weight"], requires_grad=False)
    module.w13_weight_scale = torch.nn.Parameter(raw["w13_scale"], requires_grad=False)
    module.w2_weight = torch.nn.Parameter(raw["w2_weight"], requires_grad=False)
    module.w2_weight_scale = torch.nn.Parameter(raw["w2_scale"], requires_grad=False)
    module.top_k = top_k
    module.num_experts = experts
    module.ep_size = 1
    module.activation_situ_beta = 4.0
    module.activation_situ_linear_beta = 25.0
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        ep_size=1,
        ispp=intermediate,
        internal_activation_dtype="input",
        solution="gluon",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
        expert_layout="n16",
    )
    kernel_moe_process_weights(plan, module)
    hidden = torch.randn(
        rows, latent, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    logits = torch.rand(rows, experts, device="cuda", generator=generator)
    topk_ids = logits.topk(top_k, dim=-1).indices.to(torch.int32)
    topk_weights = torch.rand(rows, top_k, device="cuda", generator=generator)

    def apply(out: torch.Tensor) -> torch.Tensor:
        return kernel_moe_apply(
            plan,
            hidden,
            module,
            None,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            routing_staged=False,
            out=out,
        )

    expected = apply(torch.empty(rows, latent, dtype=torch.bfloat16, device="cuda"))
    publish = _local_publish()
    published = torch.empty(rows, latent, dtype=torch.bfloat16, device="cuda")
    with publishing_package_prefill_rows(publish):
        result = apply(published)
    assert result.data_ptr() == published.data_ptr()
    assert torch.equal(published, expected)
    counts = routed_publish_counts(rows)
    assert publish.counters[: len(counts)].tolist() == [8 * c for c in counts]
    # Under kernel warmup the call first runs warm prefills of other row
    # counts; only the call's own finalization publishes.
    warm_publish = _local_publish()
    warm_published = torch.empty(rows, latent, dtype=torch.bfloat16, device="cuda")
    with kernel_warmup(enabled=True), publishing_package_prefill_rows(warm_publish):
        apply(warm_published)
    assert torch.equal(warm_published, expected)
    assert warm_publish.counters[: len(counts)].tolist() == [8 * c for c in counts]
