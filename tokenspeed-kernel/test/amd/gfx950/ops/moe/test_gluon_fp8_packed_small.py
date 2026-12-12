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

"""Packed-layout and shared routed-numerics tests for the FP8 MoE schedules."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
import torch.nn.functional as F
from tokenspeed_kernel.numerics.torch.moe import fp8_block_scaled_moe_routes

pytest.importorskip("tokenspeed_kernel_amd", reason="AMD kernel package is optional")


@pytest.fixture
def gfx950_only() -> None:
    from utils import is_cdna4

    if not is_cdna4():
        pytest.skip("requires AMD gfx950 GPU")


@pytest.mark.parametrize(
    ("experts", "rows", "columns"),
    [(2, 128, 256), (1, 1024, 4096), (1, 4096, 512)],
)
def test_packed_fp8_pack_matches_aiter_shuffle_bytes(
    experts: int, rows: int, columns: int
) -> None:
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8.weight_preprocess import (
        pack_fp8_weight_n16k32,
    )

    raw = torch.randint(0, 256, (experts, rows, columns), dtype=torch.uint8)
    weight = raw.view(torch.float8_e4m3fn)

    # Independent element-to-byte mapping for AITER shuffle_weight(layout=(16, 16))
    # with one-byte FP8 elements; include gate/up and down projection shapes.
    n = torch.arange(rows, dtype=torch.int64)[:, None]
    k = torch.arange(columns, dtype=torch.int64)[None, :]
    packed_offset = (
        (((n // 16) * (columns // 32) + k // 32) * 2 + (k % 32) // 16) * 16 + n % 16
    ) * 16 + k % 16
    groups = packed_offset.reshape(rows, -1, 16)
    assert (groups[..., 0] % 16 == 0).all()
    assert torch.equal(groups - groups[..., :1], torch.arange(16).expand_as(groups))
    expected = torch.empty_like(raw)
    expected.reshape(experts, -1)[:, packed_offset.flatten()] = raw.reshape(experts, -1)

    packed = pack_fp8_weight_n16k32(weight)
    assert packed.dtype == weight.dtype
    assert packed.shape == weight.shape
    assert torch.equal(packed.view(torch.uint8), expected)


def _routes(
    m: int, local_experts: int, ep_size: int, expert_start: int, variant: int
) -> torch.Tensor:
    topk = 8
    if ep_size == 1:
        return torch.tensor(
            [
                [(token + slot + variant) % local_experts for slot in range(topk)]
                for token in range(m)
            ],
            device="cuda",
            dtype=torch.int32,
        )
    remote = [
        expert
        for expert in range(local_experts * ep_size)
        if not expert_start <= expert < expert_start + local_experts
    ]
    rows = []
    for token in range(m):
        other = [remote[(token + slot + variant) % len(remote)] for slot in range(topk)]
        if token % 4 != 2 or variant:
            other[:2] = [
                expert_start + (token + variant) % local_experts,
                expert_start + (token + variant + 1) % local_experts,
            ]
        rows.append(other)
    return torch.tensor(rows, device="cuda", dtype=torch.int32)


def _fixture(
    m: int,
    ep_size: int,
    rank: int,
    outlier: bool,
    hidden: int,
    intermediate: int,
    *,
    local_experts: int | None = None,
) -> tuple[torch.Tensor, ...]:
    # Omitting the bank size keeps the standard eight (EP1) or four experts.
    if local_experts is None:
        local_experts = 8 if ep_size == 1 else 4
    expert_start = rank * local_experts
    generator = torch.Generator(device="cuda").manual_seed(71)
    x = (torch.randn(m, hidden, device="cuda", generator=generator) * 0.5).to(
        torch.bfloat16
    )
    w13 = (
        torch.randn(
            local_experts, 2 * intermediate, hidden, device="cuda", generator=generator
        )
        * 0.5
    ).to(torch.float8_e4m3fn)
    w2 = (
        torch.randn(
            local_experts, hidden, intermediate, device="cuda", generator=generator
        )
        * 0.5
    ).to(torch.float8_e4m3fn)
    s13 = (
        torch.rand(
            local_experts,
            2 * intermediate // 128,
            hidden // 128,
            device="cuda",
            generator=generator,
        )
        * 0.01
        + 0.04
    )
    s2 = (
        torch.rand(
            local_experts,
            hidden // 128,
            intermediate // 128,
            device="cuda",
            generator=generator,
        )
        * 0.01
        + 0.04
    )
    ids = _routes(m, local_experts, ep_size, expert_start, variant=0)
    weights = torch.softmax(
        torch.randn(m, 8, device="cuda", generator=generator), dim=-1
    )
    if outlier:
        x[0, :128] = 20.0
        w13[0, 0, :128] = 1.0
        w13[0, intermediate, :128] = 1.0
    return x, w13, w2, s13, s2, ids, weights


def _assert_numerics(
    actual: torch.Tensor,
    expected: torch.Tensor,
    record_property: Callable[[str, float], None],
) -> None:
    difference = (actual.float() - expected.float()).flatten()
    reference = expected.float().flatten()
    relative_l2 = (difference.norm() / reference.norm().clamp_min(1.0e-12)).item()
    cosine = F.cosine_similarity(actual.float().flatten(), reference, dim=0).item()
    record_property("relative_l2", relative_l2)
    record_property("cosine", cosine)
    assert torch.isfinite(actual).all()
    assert (
        relative_l2 <= 0.03 and cosine >= 0.9995
    ), f"relative L2={relative_l2:.6g}, cosine={cosine:.8g}"


_SMALL_CASES = [
    (16, 1, 0, False, 4096, 512),
    (16, 1, 0, True, 4096, 512),
    (16, 4, 0, False, 4096, 2048),
    (16, 1, 0, False, 512, 512),  # Factor-one pipeline's two-tile drain.
    # Down-projection activation chunks: masked tail and repeated LDS reuse.
    (16, 1, 0, False, 1024, 256),
    (16, 1, 0, False, 1024, 768),
    # Two scale prefetches before the paired drain and a 256-column down tail.
    (17, 1, 0, True, 1536, 768),
    (63, 1, 0, False, 1024, 1024),
    # Verify batches through 64 rows; each expert spans several 16-row blocks.
    (63, 1, 0, False, 4096, 512),
    (64, 1, 0, False, 4096, 512),
    (64, 4, 3, False, 4096, 2048),
]
_SPLIT_CASES = [
    (1, 4, 0, False, 4096, 2048),
    (2, 4, 3, False, 4096, 2048),
    (2, 4, 3, True, 4096, 2048),
]
_LARGE_CASES = [
    (65, 1, 0, False, 4096, 512),
    (65, 1, 0, True, 4096, 512),
    (65, 4, 3, False, 4096, 2048),
    (128, 1, 0, False, 4096, 512),
    (97, 1, 0, False, 512, 512),  # One temporal pair and its drain.
]
_FULL_CASES = [
    (schedule, *case)
    for schedule, cases in (
        ("small", _SMALL_CASES),
        ("split", _SPLIT_CASES),
        ("large", _LARGE_CASES),
    )
    for case in cases
]


@pytest.mark.usefixtures("gfx950_only")
@pytest.mark.parametrize(
    ("schedule", "m", "ep_size", "rank", "outlier", "hidden", "intermediate"),
    _FULL_CASES,
    ids=[
        f"{schedule}-m{m}-ep{ep_size}-rank{rank}-k{hidden}-i{intermediate}-{'stress' if outlier else 'normal'}"
        for schedule, m, ep_size, rank, outlier, hidden, intermediate in _FULL_CASES
    ],
)
def test_packed_fp8_moe_matches_clamped_routed_reference(
    schedule: str,
    m: int,
    ep_size: int,
    rank: int,
    outlier: bool,
    hidden: int,
    intermediate: int,
    record_property: Callable[[str, float], None],
) -> None:
    from tokenspeed_kernel.ops.moe.gluon import _quantize_packed_activation
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8 import (
        launch_gluon_fp8_packed_moe_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8.weight_preprocess import (
        pack_fp8_weight_n16k32,
    )

    x, w13, w2, s13, s2, ids, weights = _fixture(
        m, ep_size, rank, outlier, hidden, intermediate
    )
    expert_start = rank * w13.shape[0]
    if schedule == "large" and ep_size > 1:
        # Keep both local experts above the second 64-route tile boundary.
        ids[:, 0] = expert_start
        ids[:, 1] = expert_start + 1
    limit = 10.0 if schedule in ("split", "warp") else 7.0
    expected, clamp_active = fp8_block_scaled_moe_routes(
        x,
        w13,
        w2,
        s13,
        s2,
        ids,
        weights,
        first_expert=expert_start,
        limit=limit,
        quantized_activations=schedule != "warp",
    )

    if schedule == "large" and hidden == 4096:
        counts = torch.stack(
            [(ids == expert_start + expert).sum() for expert in range(w13.shape[0])]
        )
        assert bool(((counts > 64) & (counts % 64 != 0)).any()) == (
            m > 64 and m % 64 != 0
        )
    packed13, packed2 = pack_fp8_weight_n16k32(w13), pack_fp8_weight_n16k32(w2)
    del w13, w2
    actual = launch_gluon_fp8_packed_moe_gfx950(
        x,
        packed13,
        packed2,
        s13,
        s2,
        ids,
        weights,
        swiglu_limit=limit,
        expert_start=expert_start,
        num_experts_total=packed13.shape[0] * ep_size,
        quantize_activation=_quantize_packed_activation,
    )
    if schedule in ("split", "warp"):
        if outlier:
            assert clamp_active
    else:
        assert clamp_active == outlier
    if schedule == "large":
        assert actual.dtype == torch.bfloat16
    if schedule == "small" and ep_size > 1:
        local = (ids >= expert_start) & (ids < expert_start + packed13.shape[0])
        assert not actual[~local.any(dim=1)].any()
    _assert_numerics(actual, expected, record_property)


@pytest.mark.usefixtures("gfx950_only")
def test_packed_fp8_large_schedule_with_sparse_routes_matches_reference(
    record_property: Callable[[str, float], None],
) -> None:
    """Cover the large schedule's streaming weight loads through dispatch.

    Above 64 rows, fewer than 64 routes per expert select non-temporal weight
    loads. With 32 local experts, 96 rows give each expert 24 routes.
    """
    from tokenspeed_kernel.ops.moe.gluon import _quantize_packed_activation
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8 import (
        launch_gluon_fp8_packed_moe_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8.moe import _packed_schedule
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8.weight_preprocess import (
        pack_fp8_weight_n16k32,
    )

    m = 96
    assert _packed_schedule(m, 4096, 512, 8, 256, 32, 32)[0] == "large"
    x, w13, w2, s13, s2, ids, weights = _fixture(
        m, 1, 0, False, 4096, 512, local_experts=32
    )
    expected, _ = fp8_block_scaled_moe_routes(
        x,
        w13,
        w2,
        s13,
        s2,
        ids,
        weights,
        first_expert=0,
        limit=7.0,
        quantized_activations=True,
    )
    packed13, packed2 = pack_fp8_weight_n16k32(w13), pack_fp8_weight_n16k32(w2)
    del w13, w2
    actual = launch_gluon_fp8_packed_moe_gfx950(
        x,
        packed13,
        packed2,
        s13,
        s2,
        ids,
        weights,
        swiglu_limit=7.0,
        expert_start=0,
        num_experts_total=packed13.shape[0],
        quantize_activation=_quantize_packed_activation,
    )
    _assert_numerics(actual, expected, record_property)


@pytest.mark.parametrize(
    ("rows", "local_experts", "expected"),
    [
        (33, 288, "small"),
        (64, 288, "small"),
        (64, 72, "small"),
        (65, 288, "large"),
        (65, 72, "large"),
    ],
)
def test_packed_schedule_keeps_verify_batches_through_64_rows_on_small_blocks(
    rows: int, local_experts: int, expected: str
) -> None:
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8.moe import _packed_schedule

    schedule, split_count = _packed_schedule(
        rows, 4096, 512, 8, 256, local_experts, 288
    )
    assert schedule == expected
    assert split_count == 1


@pytest.mark.usefixtures("gfx950_only")
@pytest.mark.parametrize(
    ("rows", "hidden", "intermediate"), [(16, 1024, 512), (8, 1024, 1024)]
)
@pytest.mark.parametrize("tile_count_delta", [-1, 0, 1])
def test_packed_fp8_routing_density_graph_matches_clamped_routed_reference(
    rows: int,
    hidden: int,
    intermediate: int,
    tile_count_delta: int,
    record_property: Callable[[str, float], None],
) -> None:
    """Check graph numerics across routing-density and CU-count boundaries."""
    from tokenspeed_kernel.ops.moe.gluon import _quantize_packed_activation
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8 import (
        launch_gluon_fp8_packed_moe_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.fp8.weight_preprocess import (
        pack_fp8_weight_n16k32,
    )

    compute_units = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count
    column_tiles = intermediate // 128
    experts = min(
        rows * 8, (compute_units + column_tiles - 1) // column_tiles + tile_count_delta
    )
    x, w13, w2, s13, s2, _, weights = _fixture(
        rows, 1, 0, True, hidden, intermediate, local_experts=experts
    )
    sparse = (
        torch.arange(rows * 8, device="cuda", dtype=torch.int32).reshape(rows, 8)
        % experts
    ).contiguous()
    dense = (
        torch.arange(8, device="cuda", dtype=torch.int32)[None, :]
        .expand(rows, 8)
        .contiguous()
    )
    ids = sparse.clone()
    packed13, packed2 = pack_fp8_weight_n16k32(w13), pack_fp8_weight_n16k32(w2)

    def call() -> torch.Tensor:
        return launch_gluon_fp8_packed_moe_gfx950(
            x,
            packed13,
            packed2,
            s13,
            s2,
            ids,
            weights,
            swiglu_limit=7.0,
            expert_start=0,
            num_experts_total=experts,
            quantize_activation=_quantize_packed_activation,
        )

    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = call()
    for routes in (dense, sparse, dense):
        ids.copy_(routes)
        graph.replay()
        expected, _ = fp8_block_scaled_moe_routes(
            x,
            w13,
            w2,
            s13,
            s2,
            routes,
            weights,
            first_expert=0,
            limit=7.0,
            quantized_activations=True,
        )
        _assert_numerics(actual, expected, record_property)
