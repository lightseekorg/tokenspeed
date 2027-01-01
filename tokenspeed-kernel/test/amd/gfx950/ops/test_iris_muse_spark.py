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


"""Muse Spark protocol selection, ownership, and changed-input graph replay."""

import re
import traceback
from functools import partial

import pytest
import torch
import torch.distributed as dist
from iris_dist_utils import get_open_port, skip_if_unsupported, spawn_and_collect
from tokenspeed_kernel.platform import ArchVersion, current_platform
from utils import polling_cycles, votes_with_subgroup_mask

pytestmark = pytest.mark.skipif(
    not current_platform().is_cdna4, reason="Muse Iris fusions require gfx950"
)


def _communication_worker(rank, world_size, port, check, backend, error_dict):
    try:
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
        dist.init_process_group(
            backend,
            init_method=f"tcp://localhost:{port}",
            rank=rank,
            world_size=world_size,
        )
        check(rank, world_size, device)
    except Exception:
        error_dict[rank] = traceback.format_exc()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _column_all_gather_worker(rank, world_size, device):
    from tokenspeed_kernel.ops.communication._iris.all_gather import (
        iris_pull_allgather_columns,
    )
    from tokenspeed_kernel.ops.quantization import rmsnorm_mxfp4_quant
    from utils import assert_no_triton_compile

    state = _muse_state(rank, device, 8, False)
    weight = torch.linspace(0.75, 1.25, 4096, dtype=torch.bfloat16, device=device)
    overwrite = torch.full(
        (1, (4096 // world_size)), -7 * (rank + 1), dtype=torch.bfloat16, device=device
    )
    # Published M1, ordinary rows, and three chunks exceeding the prepared capacity.
    for rows in (1, 4, 16, 33):
        if rows == 1:
            published = state.all_reduce.acquire_outputs(((1, 4096),))[0]
            local = published[
                :, rank * (4096 // world_size) : (rank + 1) * (4096 // world_size)
            ]
        else:
            local = torch.empty(
                (rows, (4096 // world_size)), dtype=torch.bfloat16, device=device
            )
        row_values = torch.arange(rows, dtype=torch.bfloat16, device=device)[:, None]
        expected = torch.cat(
            [
                (row_values + peer + 1).expand(-1, (4096 // world_size))
                for peer in range(world_size)
            ],
            dim=-1,
        )
        fused = rows <= 16 and current_platform().is_cdna4

        def run():
            gathered = state.gather.run(local)
            if rows <= 16:
                gathered = gathered.clone()  # Small outputs borrow shared storage.
            quantized = (
                state.all_gather_rmsnorm_mxfp4_quant(local, weight, 1e-6, 1.0)
                if fused
                else None
            )
            state.gather.run(overwrite)
            return gathered, quantized

        local.copy_(row_values + rank + 1)
        run()
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gathered, quantized = run()
        for scale in (2, -1, 3):
            local.copy_((row_values + rank + 1) * scale)
            graph.replay()
            torch.testing.assert_close(gathered, expected * scale, atol=0, rtol=0)
            if fused:
                reference = rmsnorm_mxfp4_quant(expected * scale, weight, 1e-6, 1.0)
                torch.testing.assert_close(quantized[0], reference[0], atol=0, rtol=0)
                torch.testing.assert_close(
                    _logical_cdna4_scales(quantized[1], rows, 128),
                    _logical_cdna4_scales(reference[1], rows, 128),
                    atol=0,
                    rtol=0,
                )
    with assert_no_triton_compile(iris_pull_allgather_columns):
        for rows in (3, 7):
            local = torch.full(
                (rows, (4096 // world_size)),
                rank + 1,
                dtype=torch.bfloat16,
                device=device,
            )
            expected = torch.cat(
                [torch.full_like(local, peer + 1) for peer in range(world_size)], dim=-1
            )
            torch.testing.assert_close(
                state.gather.run(local), expected, atol=0, rtol=0
            )

    # Packed fp32 words ride the BF16 gather as raw 16-bit halves: negative
    # zero, NaN payloads and halves equal to the mailbox's empty value (0x8000)
    # arrive bit for bit.
    def words(peer):
        pattern = torch.tensor(
            # 0x80000000, 0x7FC00001, 0x00008000, 0x80008000, 0x3F800000, ~0.
            [-(1 << 31), 0x7FC00001, 0x8000, 0x8000 - (1 << 31), 0x3F800000, -1],
            dtype=torch.int32,
            device=device,
        )
        return (pattern.repeat(7, 6)[:, :32] ^ (peer << 20)).contiguous()

    gathered = state.gather.run(words(rank).view(torch.bfloat16))
    expected = torch.cat([words(peer) for peer in range(world_size)], dim=-1)
    assert torch.equal(gathered.view(torch.int32), expected)
    if current_platform().is_cdna4:
        _check_all_reduce_routed_rmsnorm_sum(state, rank, world_size, device)


def _logical_cdna4_scales(
    scales: torch.Tensor,
    rows: int,
    cols: int,
) -> torch.Tensor:
    """Read the logical values from a padded CDNA4 scale allocation.

    Allocations are panel-major (one ``cols * 32``-byte panel per 32 rows) and
    may be returned as the transposed ``[cols * 32, panels]`` view, so offsets
    index storage order, not the view's logical order: a padded last panel's
    unwritten bytes would otherwise be read as real rows.
    """
    logical_m = torch.arange(rows, device=scales.device)[:, None]
    logical_k = torch.arange(cols, device=scales.device)[None, :]
    m_in_block = logical_m % 32
    m_hi = m_in_block // 16
    m_lo = m_in_block % 16
    k_block = logical_k // 8
    k_hi = (logical_k % 8) // 4
    k_lo = logical_k % 4
    swizzled_k = (((k_block * 4 + k_lo) * 16 + m_lo) * 2 + k_hi) * 2 + m_hi
    offsets = swizzled_k + (logical_m // 32) * (cols * 32)
    storage = scales.view(torch.uint8)
    if storage.dim() == 2 and storage.stride(0) == 1 and storage.shape[1] > 1:
        storage = storage.t()
    assert storage.is_contiguous(), (tuple(scales.shape), scales.stride())
    return storage.reshape(-1)[offsets]


def _check_all_reduce_routed_rmsnorm_sum(state, rank, world_size, device):
    from tokenspeed_kernel.ops.communication._iris.muse_spark.routed_moe import (
        iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum,
    )
    from tokenspeed_kernel.ops.moe import routed_input_scale_rmsnorm_sum_gathered
    from utils import assert_no_triton_compile

    rows, topk, width = 4, 4, 2048
    indices = torch.arange(rows * topk, dtype=torch.int32, device=device)
    columns = torch.arange(width, device=device)
    values = torch.sin(
        columns[None, :] * 0.003
        + (indices // topk)[:, None] * 0.1
        + (indices % topk)[:, None] * 0.2
    ).bfloat16()
    routes = torch.empty_like(values)
    mapping = torch.empty_like(indices)
    weights = (
        torch.tensor([0.1, 0.2, 0.3, 0.4], device=device)
        .expand(rows, topk)
        .contiguous()
    )
    norm = torch.linspace(0.75, 1.25, width, dtype=torch.bfloat16, device=device)

    def update(scale, empty_last_rank):
        owners = indices % topk
        if empty_last_rank:
            owners = torch.where(owners == 3, 0, owners)
        mapping.copy_(torch.where(owners == rank, indices, -1))
        routes.copy_(torch.where((owners == rank)[:, None], values * scale, torch.nan))
        partials = [
            routed_input_scale_rmsnorm_sum_gathered(
                values * scale,
                torch.where(owners == peer, indices, -1),
                rows,
                topk,
                weights,
                norm,
                1e-6,
                1.0,
                False,
                None,
                None,
            )
            for peer in range(world_size)
        ]
        reduced = partials[rank].float()
        for peer, value in enumerate(partials):
            if peer != rank:
                reduced.add_(value.float())
        return reduced.bfloat16()

    def run():
        return state.all_reduce_routed_rmsnorm_sum(
            routes, mapping, rows, topk, weights, norm, 1e-6, 1.0
        )

    state.all_reduce.producer_pull.ready_flags.fill_(torch.iinfo(torch.int32).max - 1)
    expected = update(1, False)
    torch.cuda.synchronize()
    dist.barrier()
    torch.testing.assert_close(run(), expected, atol=2e-2, rtol=2e-2)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()
    for scale, empty in ((-1, False), (2, True)):
        expected = update(scale, empty)
        torch.cuda._sleep((rank + 1) * 20000)
        with assert_no_triton_compile(
            iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum
        ):
            graph.replay()
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("world_size", [4, 8])
def test_iris_column_all_gather(world_size):
    """Concatenate model-shaped TP4/TP8 hidden shards with the Gluon transport."""
    skip_if_unsupported(world_size, "Iris inner all-gather tests")
    port = get_open_port()
    spawn_and_collect(
        _communication_worker,
        (world_size, port, _column_all_gather_worker, "gloo"),
        world_size,
    )


def _lamport_gather_rmsnorm_worker(rank, world_size, device):
    from tokenspeed_kernel.ops.layernorm import affine_rmsnorm

    state = _muse_state(rank, device, 64, True)
    width = 4096
    local_width = width // world_size
    weight = torch.linspace(-0.5, 0.5, width, device=device).to(torch.bfloat16)
    # The BF16 gather stays inside the one-shot window; the rest of the slot
    # serves only the quantizing gather.
    past_window = state.reduction.lamport_max_numel // local_width + 1
    assert not state.can_all_gather_rmsnorm(
        torch.empty(past_window, local_width, dtype=torch.bfloat16, device=device),
        weight,
    )
    for rows in (1, 8, 16, 64):
        gen = torch.Generator(device=device).manual_seed(rows)
        full = torch.randn(rows, width, generator=gen, device=device).to(torch.bfloat16)
        local = torch.empty(rows, local_width, dtype=torch.bfloat16, device=device)

        def run():
            # The MXFP4 sibling shares the mailboxes and stage counters.
            state.all_gather_rmsnorm_mxfp4_quant(local, weight, 1e-5, 1.0)
            return state.all_gather_rmsnorm(local, weight, 1e-5, 1.0)

        assert state.can_all_gather_rmsnorm(local, weight)
        local.copy_(full[:, rank * local_width : (rank + 1) * local_width])
        run()
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = run()
        # Four replays cycle every mailbox stage with changed inputs.
        for scale in (2.0, -1.0, 0.5, 3.0):
            scaled = (full.float() * scale).to(torch.bfloat16)
            local.copy_(scaled[:, rank * local_width : (rank + 1) * local_width])
            graph.replay()
            reference = affine_rmsnorm(scaled, weight, 1e-5, 1.0, torch.bfloat16)
            # Another in-thread addition order: a rare element rounds the
            # other way, at most one BF16 ulp (adjacent bit patterns).
            # Adding zero turns a negative zero into zero on both sides.
            got, want = output + 0.0, reference + 0.0
            assert torch.equal(got.sign(), want.sign())
            ulps = got.view(torch.int16).int() - want.view(torch.int16).int()
            assert ulps.abs().max().item() <= 1


@pytest.mark.parametrize("world_size", [4, 8])
def test_iris_lamport_gather_rmsnorm_matches_affine_rmsnorm(world_size):
    """The fused gather + RMSNorm is affine_rmsnorm of the gathered rows."""
    skip_if_unsupported(world_size, "Iris gather + RMSNorm tests")
    port = get_open_port()
    spawn_and_collect(
        _communication_worker,
        (world_size, port, _lamport_gather_rmsnorm_worker, "gloo"),
        world_size,
    )


def _muse_state(rank, device, max_rows, enable_lamport):
    from tokenspeed_kernel.ops.communication._iris.muse_spark import (
        prepare_muse_communication,
    )

    return prepare_muse_communication(
        group=dist.group.WORLD,
        rank_in_group=rank,
        staged_max_numel=0,
        producer_direct_max_numel=max_rows * 8192,
        enable_lamport=enable_lamport,
        owned_route_max_rows=0,
        intermediate_gather_max_rows=0,
        int8_payloads=False,
        all_reduce=None,
        device=device,
    )


def _boundary_reference(stream, reduced, post, alpha, beta, pre):
    from tokenspeed_kernel.ops.residual._triton.gated_boundary import (
        triton_post_norm_residual_pre_norm,
    )

    return triton_post_norm_residual_pre_norm(
        stream,
        reduced,
        post,
        1e-6,
        1.0,
        alpha,
        beta,
        pre,
        1e-6,
        1.0,
        False,
        None,
        1,
    )


def _muse_boundary_worker(rank, world_size, device, sharded):
    from tokenspeed_kernel.ops.communication._iris.muse_spark.attntail import (
        iris_fused_lamport_allreduce_muse_attntail,
        iris_fused_pull_allgather_muse_attntail,
    )
    from tokenspeed_kernel.ops.communication._iris.reduce_scatter import (
        iris_pull_reduce_scatter,
    )
    from utils import assert_no_triton_compile

    state = _muse_state(rank, device, 8192 if sharded else 32, sharded)
    torch.manual_seed(101)
    pre = torch.randn(8192, device=device).bfloat16()
    post = torch.randn_like(pre)
    beta = torch.sigmoid(torch.randn(8192, device=device))
    alpha = torch.sqrt(1 - beta.square())
    rows_sequence = (512, 1, 8191, 21, 513, 8192) if sharded else (26, 1, 25, 2)
    bases = [torch.randn(rows, 8192, device=device) for rows in rows_sequence]
    # Every rank sends negative zero in some columns; the push path must not
    # mistake it for its empty mailbox marker.
    negative_zero = torch.zeros(8192, dtype=torch.bool, device=device)
    negative_zero[::97] = True

    def contribution(base, peer, step):
        values = (base + (peer + 1) * (step + 1) / 8).bfloat16()
        values[:, negative_zero] = -0.0
        return values

    inputs = [contribution(base, rank, 0) for base in bases]
    streams = [torch.randn_like(base) for base in bases]
    posts = [
        None if sharded or index % 2 == 0 else post for index in range(len(inputs))
    ]

    def boundary(values, stream, post_weight):
        branch = state.all_reduce.acquire_outputs((tuple(values.shape),))[0]
        branch.copy_(values)
        return state.all_reduce_symmetric_boundary(
            branch,
            stream,
            post_weight,
            alpha,
            beta,
            pre,
            1e-6,
            1.0,
            1e-6,
            1.0,
        )

    def sequence():
        outputs = []
        for index, (values, stream, weight) in enumerate(zip(inputs, streams, posts)):
            outputs.append(boundary(values, stream, weight))
            if sharded:
                # Alternate Lamport and pull reductions over the boundary's scratch.
                n = 173 * 8192 if index % 2 else 43 * 4096
                generic = state.all_reduce.acquire_outputs(((n,),))[0]
                generic.fill_(rank + 1)
                state.reduce_outputs((generic,))
        return outputs

    sequence()
    if sharded:
        state.row_scatter_flags.fill_(2**32 - 2)
        state.row_gather_flags.fill_(2**32 - 2)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = sequence()
    for step in range(4):
        for base, values in zip(bases, inputs):
            values.copy_(contribution(base, rank, step))
        if rank == step:
            torch.cuda._sleep(10000)
        graph.replay()
        for base, stream, weight, actual in zip(bases, streams, posts, outputs):
            reduced = contribution(base, 0, step).float()
            for peer in range(1, world_size):
                reduced.add_(contribution(base, peer, step).float())
            expected = _boundary_reference(
                stream, reduced.bfloat16(), weight, alpha, beta, pre
            )
            for got, reference in zip(actual, expected):
                torch.testing.assert_close(
                    got,
                    reference,
                    atol=(
                        0
                        if sharded
                        else (1e-5 if got.dtype == torch.float32 else 0.015625)
                    ),
                    rtol=(
                        0
                        if sharded
                        else (2e-5 if got.dtype == torch.float32 else 0.008)
                    ),
                )
    if sharded:
        with assert_no_triton_compile(
            iris_pull_reduce_scatter, iris_fused_pull_allgather_muse_attntail
        ):
            for rows in (1025, 4096):
                values = torch.ones((rows, 8192), device=device, dtype=torch.bfloat16)
                boundary(values, torch.zeros_like(values, dtype=torch.float32), None)
    else:
        # Rows reach the kernel only through the grid and the two-valued
        # peer-rotation bucket. The sequence above compiled rows 1/2 with a
        # post-norm weight and rows 25/26 without one.
        with assert_no_triton_compile(iris_fused_lamport_allreduce_muse_attntail):
            for rows, weight in ((3, post), (7, None)):
                values = torch.ones((rows, 8192), device=device, dtype=torch.bfloat16)
                boundary(values, torch.zeros_like(values, dtype=torch.float32), weight)
    torch.cuda.synchronize()
    dist.barrier()


def _muse_collective_policy_worker(rank, world_size, device):
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_lamport_bf16_allreduce,
        iris_lamport_twoshot_bf16_allreduce,
        iris_pull_twoshot_allreduce,
        iris_push_twoshot_allreduce,
    )
    from utils import assert_no_triton_compile

    state = _muse_state(rank, device, 8192, True)
    counts = (
        512,
        43 * 4096,
        44 * 4096,
        21 * 8192,
        22 * 8192,
        26 * 8192,
        27 * 8192,
        128 * 8192,
        129 * 8192,
        172 * 8192,
        173 * 8192,
        8191 * 8192,
        8192 * 8192,
        32,
    )
    boundary_base = (
        torch.arange(26 * 8192, device=device).view(26, 8192) % 31
    ).float() / 32
    boundary_values = (boundary_base + (rank + 1) / 8).bfloat16()
    boundary_stream = torch.zeros_like(boundary_base)
    coefficients = torch.ones(8192, device=device)
    pre_weight = torch.zeros(8192, device=device, dtype=torch.bfloat16)

    inputs = [
        torch.full((n,), rank + 1, dtype=torch.bfloat16, device=device) for n in counts
    ]

    def sequence():
        outputs = []
        for index, values in enumerate(inputs):
            branch = state.all_reduce.acquire_outputs((tuple(values.shape),))[0]
            branch.copy_(values)
            outputs.append(state.reduce_outputs((branch,))[0].clone())
            if index == 5:
                boundary_branch = state.all_reduce.acquire_outputs(((26, 8192),))[0]
                boundary_branch.copy_(boundary_values)
                fused = tuple(
                    output.clone()
                    for output in state.all_reduce_symmetric_boundary(
                        boundary_branch,
                        boundary_stream,
                        None,
                        coefficients,
                        coefficients,
                        pre_weight,
                        1e-6,
                        1.0,
                        1e-6,
                        1.0,
                    )
                )
        return outputs, fused

    sequence()
    state.reduction.epochs.fill_(2**32 - 4)
    state.reduction.ready_flags.fill_(2**32 - 4)
    state.reduction.lamport_epochs.fill_(2)
    if state.reduction.lamport_two_shot_epochs is not None:
        state.reduction.lamport_two_shot_epochs.fill_(2)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs, fused = sequence()
    for step in range(7):
        for values in inputs:
            values.fill_((rank + 1) * (step + 1) / 8)
        boundary_values.copy_(boundary_base + (rank + 1) * (step + 1) / 8)
        if rank == step % world_size:
            torch.cuda._sleep(10000)
        graph.replay()
        for output in outputs:
            torch.testing.assert_close(
                output,
                torch.full_like(
                    output, (world_size * (world_size + 1) // 2) * (step + 1) / 8
                ),
                rtol=0,
                atol=0,
            )
        reduced = (
            world_size * boundary_base
            + (world_size * (world_size + 1) // 2) * (step + 1) / 8
        ).bfloat16()
        expected = _boundary_reference(
            boundary_stream, reduced, None, coefficients, coefficients, pre_weight
        )
        for actual, reference in zip(fused, expected):
            torch.testing.assert_close(
                actual,
                reference,
                atol=1e-5 if actual.dtype == torch.float32 else 0.015625,
                rtol=2e-5 if actual.dtype == torch.float32 else 0.008,
            )
    with assert_no_triton_compile(
        iris_lamport_bf16_allreduce,
        iris_lamport_twoshot_bf16_allreduce,
        iris_push_twoshot_allreduce,
        iris_pull_twoshot_allreduce,
    ):
        for rows in (3, 17, 127, 130):
            ordinary = torch.full(
                (rows, 8192), rank + 1, device=device, dtype=torch.bfloat16
            )
            result = state.reduce(ordinary)
            torch.testing.assert_close(
                result,
                torch.full_like(result, world_size * (world_size + 1) // 2),
                rtol=0,
                atol=0,
            )
            branch = state.all_reduce.acquire_outputs(((rows, 8192),))[0]
            branch.fill_(rank + 1)
            output = state.reduce_outputs((branch,))[0]
            torch.testing.assert_close(
                output,
                torch.full_like(output, world_size * (world_size + 1) // 2),
                rtol=0,
                atol=0,
            )
    for numel in (512, 44 * 4096, 129 * 8192):
        ordinary = torch.full((numel,), rank + 1, dtype=torch.bfloat16, device=device)
        result = state.reduce(ordinary)
        assert result.data_ptr() == ordinary.data_ptr()
        torch.testing.assert_close(
            ordinary,
            torch.full_like(ordinary, world_size * (world_size + 1) // 2),
            rtol=0,
            atol=0,
        )


def _muse_twoshot_boundary_worker(rank, world_size, device):
    """The fused TP4/TP8 two-shot boundary equals the unfused path bit for bit.

    Compare against reduce_outputs (Lamport two-shot) followed by the Triton
    boundary on the same producer buffer.

    Checks the row window, eager calls over a mixed row-count sequence with the
    plain two-shot interleaved on the shared state, graph replays with fresh
    inputs and a delayed rank, and that startup's warmup compiles the only
    binary every row count uses.
    """
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        ProducerAllReduce,
        iris_lamport_twoshot_bf16_allreduce,
    )
    from tokenspeed_kernel.ops.communication._iris.muse_spark.attntail import (
        iris_fused_lamport_twoshot_muse_attntail,
    )
    from tokenspeed_kernel.ops.residual._triton.gated_boundary import (
        _post_norm_residual_pre_norm_kernel,
    )
    from utils import assert_no_triton_compile, recorded_triton_launches

    state = _muse_state(rank, device, 8192, True)
    capacity = ProducerAllReduce.LAMPORT_TWO_SHOT_MAX_ELEMENTS // 8192
    last = capacity if world_size == 4 else 80
    assert last % world_size == 0 and state.twoshot_boundary_max_rows == last
    torch.manual_seed(215)
    pre = torch.randn(8192, device=device).bfloat16()
    post = torch.randn_like(pre)
    beta = torch.sigmoid(torch.randn(8192, device=device))
    alpha = torch.sqrt(1 - beta.square())
    generator = torch.Generator(device=device).manual_seed(2150 + rank)

    def admitted(rows, post_weight):
        branch = state.all_reduce.acquire_outputs(((rows, 8192),))[0]
        stream = torch.empty((rows, 8192), device=device)
        return state.can_all_reduce_symmetric_boundary(
            branch, stream, post_weight, alpha, beta, pre
        )

    # The one-shot push keeps its rows; the two-shot fusion takes whole rows a
    # rank within its tuned window, and no post-norm weight.
    first = state.boundary_max_rows + 1
    for rows, post_weight, expected in (
        (first - 1, None, True),
        (first, None, first % world_size == 0),
        (first + 1, None, (first + 1) % world_size == 0),
        (32, None, True),
        (32, post, False),
        (last - 2, None, False),
        (last, None, True),
        (last + world_size, None, False),
    ):
        assert admitted(rows, post_weight) == expected, (rows, post_weight)

    def partial_rows(rows):
        values = torch.randn(
            (rows, 8192), device=device, generator=generator
        ).bfloat16()
        # Negative zero in every row: alone on this rank, and on every rank.
        values[:, rank::97] = -0.0
        values[:, ::89] = -0.0
        return values

    def fused(rows, stream):
        branch = state.all_reduce.acquire_outputs(((rows, 8192),))[0]
        return state.all_reduce_symmetric_boundary(
            branch, stream, None, alpha, beta, pre, 1e-6, 1.0, 1e-6, 1.0
        )

    def unfused(rows, stream):
        branch = state.all_reduce.acquire_outputs(((rows, 8192),))[0]
        reduced = state.reduce_outputs((branch,))[0]
        return _boundary_reference(stream, reduced, None, alpha, beta, pre)

    def check_outputs(rows, got, want):
        for index, (actual, expected) in enumerate(zip(got, want)):
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), (
                rows,
                index,
                (actual != expected).sum().item(),
            )

    state.warmup_symmetric_boundary(None, pre, 1e-6, 1.0, 1e-6, 1.0)
    torch.cuda.synchronize()
    dist.barrier()
    # Startup's warmup compiled the one binary every row count takes.
    with assert_no_triton_compile(iris_fused_lamport_twoshot_muse_attntail):
        sizes = (
            (28, last, 96, 32, 128, 160, 168, 104, 64, last, 28, 36)
            if world_size == 4
            else (32, last, 40, 56, 64, 48, last, 72, 32, 40)
        )
        for rows in sizes:
            state.all_reduce.acquire_outputs(((rows, 8192),))[0].copy_(
                partial_rows(rows)
            )
            stream = torch.randn((rows, 8192), device=device)
            dist.barrier()
            got = [t.clone() for t in fused(rows, stream)]
            check_outputs(rows, got, unfused(rows, stream))
            # The plain two-shot on the shared state, next to the fusion.
            plain = state.all_reduce.acquire_outputs(((rows, 4096),))[0]
            plain.fill_(rank + 1)
            torch.testing.assert_close(
                state.reduce_outputs((plain,))[0],
                torch.full_like(plain, world_size * (world_size + 1) // 2),
                atol=0,
                rtol=0,
            )
            torch.cuda.synchronize()
            dist.barrier()

    if world_size == 8:
        # Cross the mailbox limit on the same producer buffer. Only a fused
        # launch should advance its sender and finisher slots.
        def epochs():
            return torch.cat(
                (
                    state.twoshot_boundary_sender_epochs,
                    state.twoshot_boundary_finisher_epochs,
                )
            )

        fused_kernel = iris_fused_lamport_twoshot_muse_attntail
        fallback = (
            iris_lamport_twoshot_bf16_allreduce,
            _post_norm_residual_pre_norm_kernel,
        )
        expected_epochs = epochs()
        with assert_no_triton_compile(fused_kernel, *fallback):
            for rows in (last, last + world_size, last):
                branch = state.all_reduce.acquire_outputs(((rows, 8192),))[0]
                branch.fill_(rank + 1)
                stream = torch.randn((rows, 8192), device=device)
                with recorded_triton_launches() as launches:
                    run = fused if admitted(rows, None) else unfused
                    got = run(rows, stream)
                expected_kernels = fallback
                if rows == last:
                    expected_kernels = (fused_kernel,)
                    expected_epochs = (expected_epochs + 1) % 3
                assert launches == [k.fn.__name__ for k in expected_kernels], launches
                assert torch.equal(epochs(), expected_epochs)
                reduced = torch.full_like(branch, world_size * (world_size + 1) // 2)
                want = _boundary_reference(stream, reduced, None, alpha, beta, pre)
                check_outputs(rows, got, want)

    graphs = []
    for rows in (sizes[0], sizes[2], last):
        stream = torch.randn((rows, 8192), device=device)
        state.all_reduce.acquire_outputs(((rows, 8192),))[0].copy_(partial_rows(rows))
        torch.cuda.synchronize()
        dist.barrier()
        fused_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(fused_graph):
            fused_out = fused(rows, stream)
        unfused_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(unfused_graph):
            unfused_out = unfused(rows, stream)
        graphs.append(
            (rows, stream, fused_graph, fused_out, unfused_graph, unfused_out)
        )
        torch.cuda.synchronize()
        dist.barrier()
    for step in range(4):
        for rows, stream, fused_graph, fused_out, unfused_graph, unfused_out in graphs:
            state.all_reduce.acquire_outputs(((rows, 8192),))[0].copy_(
                partial_rows(rows)
            )
            stream.copy_(torch.randn((rows, 8192), device=device))
            torch.cuda.synchronize()
            dist.barrier()
            if rank == step % world_size:
                torch.cuda._sleep(10000)
            first, second = (
                (fused_graph, unfused_graph)
                if step % 2 == 0
                else (unfused_graph, fused_graph)
            )
            first.replay()
            second.replay()
            torch.cuda.synchronize()
            for index, (actual, expected) in enumerate(zip(fused_out, unfused_out)):
                assert torch.equal(
                    actual.view(torch.int16), expected.view(torch.int16)
                ), (
                    step,
                    rows,
                    index,
                    (actual != expected).sum().item(),
                )
            dist.barrier()
    torch.cuda.synchronize()
    dist.barrier()


@pytest.mark.parametrize("world_size", [4, 8])
def test_muse_twoshot_boundary_matches_unfused(world_size):
    skip_if_unsupported(world_size, "Muse fused two-shot boundary")
    spawn_and_collect(
        _communication_worker,
        (world_size, get_open_port(), _muse_twoshot_boundary_worker, "nccl"),
        world_size,
    )


def _twoshot_boundary_assembly(world_size: int) -> str:
    """gfx950 assembly of the fused two-shot boundary on rank 1."""
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        ProducerAllReduce,
        iris_arch_policy,
    )
    from tokenspeed_kernel.ops.communication._iris.muse_spark.attntail import (
        iris_fused_lamport_twoshot_muse_attntail as fn,
    )

    capacity = ProducerAllReduce.LAMPORT_TWO_SHOT_MAX_ELEMENTS // 8192
    local_rows = (capacity if world_size == 4 else 80) // world_size

    pointers = {
        "input_ptr": "*bf16",
        "region_sym_ptr": "*bf16",
        "stream_ptr": "*fp32",
        "alpha_ptr": "*fp32",
        "beta_ptr": "*fp32",
        "pre_weight_ptr": "*bf16",
        "out_stream_ptr": "*fp32",
        "pre_fp32_ptr": "*fp32",
        "pre_bf16_ptr": "*bf16",
        "sender_epochs": "*i32",
        "finisher_epochs": "*i32",
        "regions": ("i64",) * world_size,
        "rows": "i32",
    }
    kernel = _compile_gfx950(
        fn,
        pointers,
        {
            "RANK": 1,
            "WORLD_SIZE": world_size,
            "WIDTH": 8192,
            "MAX_SHARD_ELEMENTS": local_rows * 8192,
            "MAX_LOCAL_ROWS": local_rows,
            "POST_EPS": 1e-8,
            "PRE_EPS": 1e-5,
            "PRE_WEIGHT_OFFSET": 1.0,
            "ELEMENTS_PER_THREAD": 8192 // (64 * 16),
            "NUM_WARPS": 16,
            "PEER_SIGNAL_STORE_CACHE": iris_arch_policy(
                ArchVersion(9, 5)
            ).peer_signal_store,
        },
        num_warps=16,
        unspecialized=("rows",),
    )
    return kernel.asm["amdgcn"]


@pytest.mark.parametrize("world_size", [4, 8])
def test_twoshot_boundary_codegen(world_size):
    """No scratch, and both roles' stage stores follow a workgroup barrier.

    Sender and finisher each load their stage and store the next one; a wave
    that loaded after the store would use the next stage's mailbox slot.
    """
    assembly = _twoshot_boundary_assembly(world_size)
    assert re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", assembly)
    lines = assembly.splitlines()
    stores = [i for i, line in enumerate(lines) if "global_store_dword " in line]
    assert len(stores) == 2, "expected two global stores (the two roles' stages)"
    for index in stores:
        while index > 0 and not lines[index].startswith(".LBB"):
            if "s_barrier" in lines[index]:
                break
            index -= 1
        assert "s_barrier" in lines[index], "a stage store does not follow a barrier"


@pytest.mark.parametrize("world_size", [4, 8])
def test_twoshot_boundary_polling_codegen(world_size):
    """Every poll rereads its words on each retry, with no barrier in the loop.

    The polls are the senders' reduce-scatter wait and the finishers' row
    wait. Each rereads its system-cache words on each retry and branches on
    one subgroup lane mask, with no workgroup exchange or barrier.
    """
    # Polls: loops that read with system scope and store nothing.
    polls = [
        cycle
        for cycle in polling_cycles(_twoshot_boundary_assembly(world_size))
        if any("_load" in line and "sc0 sc1" in line for line in cycle)
        and not any("_store" in line for line in cycle)
    ]
    # The finisher's row: one 16-byte system-scope read a lane per retry.
    assert any(_batched_peer_reads(cycle, 1) for cycle in polls)
    # The senders' reduce-scatter wait: every peer's word on each retry.
    assert any(
        sum("buffer_load_dword " in line and "sc0 sc1" in line for line in cycle)
        == world_size - 1
        for cycle in polls
    )
    assert all(votes_with_subgroup_mask(cycle) for cycle in polls)


def _muse_pull_warmup_worker(rank, world_size, device):
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_pull_twoshot_allreduce,
    )
    from utils import assert_no_triton_compile

    # Past the push and Lamport two-shot windows, below the owned-row path:
    # the producer pull reduces these rows.
    rows = 179
    state = _muse_state(rank, device, 192, True)
    state.warmup_reduce_outputs()
    with assert_no_triton_compile(iris_pull_twoshot_allreduce):
        branch = state.all_reduce.acquire_outputs(((rows, 8192),))[0]
        branch.fill_(rank + 1)
        output = state.reduce_outputs((branch,))[0]
    torch.testing.assert_close(
        output,
        torch.full_like(output, world_size * (world_size + 1) // 2),
        rtol=0,
        atol=0,
    )


def _muse_owned_packet_worker(rank, world_size, device):
    from tokenspeed_kernel.ops.communication._iris.muse_spark.all_gather import (
        gluon_rmsnorm_mxfp4_packet_gfx950,
        iris_pack_moe_inputs,
        iris_pull_allgather_moe_inputs,
    )
    from tokenspeed_kernel.ops.quantization import rmsnorm_mxfp4_quant
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.scale_layout import (
        swizzle_cdna4_mxfp4_scale,
    )
    from utils import assert_no_triton_compile

    state = _muse_state(rank, device, 8192, True)
    norm_weight = torch.linspace(-0.25, 0.25, 4096, device=device).bfloat16()

    norm = (norm_weight, 1e-8, 1.0)
    state.warmup_owned_rows(packet_norm=norm)

    def make_inputs(rows):
        local_rows = (rows + world_size - 1) // world_size
        first = rank * local_rows
        valid_rows = min(local_rows, max(0, rows - first))
        local = torch.empty((local_rows, 4096), device=device, dtype=torch.bfloat16)
        ids = torch.empty((local_rows, 8), device=device, dtype=torch.int32)
        weights = torch.empty((local_rows, 8), device=device, dtype=torch.float32)
        branch = torch.empty((rows, 8192), device=device, dtype=torch.bfloat16)
        return rows, first, valid_rows, local, ids, weights, branch

    inputs = [make_inputs(rows) for rows in (193, 8192)]

    def update(item, step):
        rows, first, valid_rows, local, ids, weights, branch = item
        global_row = torch.arange(rows, device=device)[:, None]
        column = torch.arange(4096, device=device)[None, :]
        full = (
            ((global_row * 37 + column * 11 + step * 13) % 257 - 128) / 64
        ).bfloat16()
        full_ids = (
            (global_row + torch.arange(8, device=device)[None, :] + step) % 256
        ).int()
        full_weights = (
            (global_row % 31 + torch.arange(8, device=device)[None, :] + step) / 64
        ).float()
        local.fill_(float("nan"))
        ids.fill_(-2147483648)
        weights.fill_(float("nan"))
        local[:valid_rows].copy_(full[first : first + valid_rows])
        ids[:valid_rows].copy_(full_ids[first : first + valid_rows])
        weights[:valid_rows].copy_(full_weights[first : first + valid_rows])
        branch.fill_((rank + 1) * (step + 1))
        return full, full_ids, full_weights

    def one(item):
        rows, _, valid_rows, local, ids, weights, branch = item
        reduced = state.reduce_scatter_owned_rows(
            branch, payload="bf16", exit_wait=True
        )
        retained = state.all_gather_owned_rows(reduced, rows, True, exit_wait=True)
        # Pull peers may still read scratch when this rank starts packet packing.
        generic = state.all_reduce.acquire_outputs(((129, 8192),))[0]
        generic.copy_(branch[:1])
        generic_output = state.reduce_outputs((generic,))[0]
        packed_result = state.gather_owned_moe_inputs(
            local,
            ids,
            weights,
            rows,
            valid_rows,
            exit_wait=True,
            packet_norm=norm,
        )
        bf16_result = state.gather_owned_moe_inputs(
            local,
            ids,
            weights,
            rows,
            valid_rows,
            exit_wait=True,
            packet_norm=None,
        )
        packets = [packed_result]
        if state.can_skip_owned_exit_waits(rows):
            packets.append(
                state.gather_owned_moe_inputs(
                    local,
                    ids,
                    weights,
                    rows,
                    valid_rows,
                    exit_wait=False,
                    packet_norm=norm,
                )
            )
        generic_snapshot = generic_output.clone()
        # The next scatter's entry closes the direct packet before its reuse.
        state.reduce_scatter_owned_rows(branch, payload="bf16", exit_wait=True)
        return retained, packets, bf16_result, generic_snapshot

    with assert_no_triton_compile(gluon_rmsnorm_mxfp4_packet_gfx950):
        for item in inputs:
            update(item, 0)
            one(item)
    state.row_gather_flags.fill_(2**32 - 2)
    state.row_scatter_flags.fill_(2**32 - 2)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [one(item) for item in inputs]
    for step in range(4):
        expected = [update(item, step) for item in inputs]
        if rank == step:
            torch.cuda._sleep(10000)
        graph.replay()
        for item, result, reference in zip(inputs, outputs, expected):
            rows = item[0]
            retained, packets, bf16_result, generic = result
            full, full_ids, full_weights = reference
            torch.testing.assert_close(
                generic,
                torch.full_like(
                    generic, (world_size * (world_size + 1) // 2) * (step + 1)
                ),
                atol=0,
                rtol=0,
            )
            expected_packed, expected_scales = rmsnorm_mxfp4_quant(
                full, norm_weight, 1e-8, 1.0
            )
            valid_scale_mask = swizzle_cdna4_mxfp4_scale(
                torch.ones((rows, 128), device=device, dtype=torch.uint8)
            )[0].bool()
            for (actual_packed, actual_scales), _, _ in packets:
                torch.testing.assert_close(
                    actual_packed, expected_packed, atol=0, rtol=0
                )
                torch.testing.assert_close(
                    actual_scales[valid_scale_mask],
                    expected_scales[valid_scale_mask],
                    atol=0,
                    rtol=0,
                )
            torch.testing.assert_close(bf16_result[0], full, atol=0, rtol=0)
            for _, actual_ids, actual_weights in (*packets, bf16_result):
                assert actual_ids.is_contiguous() and actual_weights.is_contiguous()
                torch.testing.assert_close(actual_ids, full_ids, atol=0, rtol=0)
                torch.testing.assert_close(actual_weights, full_weights, atol=0, rtol=0)
            torch.testing.assert_close(
                retained,
                torch.full_like(
                    retained, (world_size * (world_size + 1) // 2) * (step + 1)
                ),
                atol=0,
                rtol=0,
            )
    with assert_no_triton_compile(
        iris_pack_moe_inputs,
        iris_pull_allgather_moe_inputs,
        gluon_rmsnorm_mxfp4_packet_gfx950,
    ):
        for rows in (2048, 2049):
            item = make_inputs(rows)
            update(item, 7)
            one(item)
    torch.cuda.synchronize()


def _muse_owned_fused_rmsnorm_mxfp4_topk_worker(rank, world_size, device):
    from tokenspeed_kernel.ops.communication._iris.muse_spark.all_gather import (
        iris_fused_rmsnorm_mxfp4_topk_allgather_moe_inputs,
    )
    from tokenspeed_kernel.ops.moe import moe_topk
    from tokenspeed_kernel.ops.quantization import rmsnorm_mxfp4_quant
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.scale_layout import (
        swizzle_cdna4_mxfp4_scale,
    )
    from utils import assert_no_triton_compile

    state = _muse_state(rank, device, 8192, True)
    norm_weight = torch.linspace(-0.25, 0.25, 4096, device=device).bfloat16()
    bias = torch.linspace(-0.1, 0.1, 256, device=device, dtype=torch.float32)
    scale = 2.5

    def make_inputs(rows):
        local_rows = (rows + world_size - 1) // world_size
        first = rank * local_rows
        valid_rows = min(local_rows, max(0, rows - first))
        local = torch.empty((local_rows, 4096), device=device, dtype=torch.bfloat16)
        logits = torch.empty((local_rows, 256), device=device, dtype=torch.float32)
        return rows, first, valid_rows, local, logits

    if world_size != 4:
        # Both fusions are timed at TP4 only; TP8 keeps the separate kernels.
        local_rows = 192 // world_size
        assert not state.can_gather_owned_rmsnorm_mxfp4_topk_moe_inputs(
            torch.empty((local_rows, 4096), device=device, dtype=torch.bfloat16),
            norm_weight,
            bias,
            256,
            8,
            192,
        )
        assert not state.can_fuse_owned_mlp_boundary_all_gather(
            torch.empty((local_rows, 8192), device=device, dtype=torch.float32),
            torch.empty((local_rows, 8192), device=device, dtype=torch.bfloat16),
            torch.ones(8192, device=device, dtype=torch.bfloat16),
            torch.ones(8192, device=device),
            torch.ones(8192, device=device),
            torch.ones(8192, device=device, dtype=torch.bfloat16),
            192,
        )
        return
    inputs = [make_inputs(rows) for rows in (192, 193, 128 * world_size)]
    for rows, local_rows in ((128 * world_size + 1, 129), (192, 47)):
        # Above 128 rows a rank, and a local input of another row count.
        assert not state.can_gather_owned_rmsnorm_mxfp4_topk_moe_inputs(
            torch.empty((local_rows, 4096), device=device, dtype=torch.bfloat16),
            norm_weight,
            bias,
            256,
            8,
            rows,
        )

    def update(item, step):
        rows, first, valid_rows, local, logits = item
        gen = torch.Generator(device=device).manual_seed(7000 + rows * 17 + step)
        full = (
            torch.randn((rows, 4096), generator=gen, device=device) * 0.5
        ).bfloat16()
        full_logits = torch.randn((rows, 256), generator=gen, device=device)
        local.fill_(float("nan"))
        logits.fill_(float("nan"))
        local[:valid_rows].copy_(full[first : first + valid_rows])
        logits[:valid_rows].copy_(full_logits[first : first + valid_rows])
        return full, full_logits

    def one(item):
        rows, _, valid_rows, local, logits = item
        return state.gather_owned_rmsnorm_mxfp4_topk_moe_inputs(
            local,
            norm_weight,
            1e-6,
            1.0,
            logits,
            bias,
            8,
            scale,
            rows,
            valid_rows,
            exit_wait=True,
        )

    for item in inputs:
        update(item, 0)
        one(item)
    state.warmup_owned_rows(packet_norm=None)
    state.row_gather_flags.fill_(2**32 - 2)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [one(item) for item in inputs]
    for step in range(4):
        expected = [update(item, step) for item in inputs]
        if rank == step % world_size:
            torch.cuda._sleep(10000)
        graph.replay()
        for item, result, reference in zip(inputs, outputs, expected):
            rows = item[0]
            (actual_packed, actual_scales), actual_ids, actual_weights = result
            full, full_logits = reference
            expected_packed, expected_scales = rmsnorm_mxfp4_quant(
                full, norm_weight, 1e-6, 1.0
            )
            valid_scale_mask = swizzle_cdna4_mxfp4_scale(
                torch.ones((rows, 128), device=device, dtype=torch.uint8)
            )[0].bool()
            torch.testing.assert_close(actual_packed, expected_packed, atol=0, rtol=0)
            torch.testing.assert_close(
                actual_scales[valid_scale_mask],
                expected_scales[valid_scale_mask],
                atol=0,
                rtol=0,
            )
            ref_weights, ref_ids = moe_topk(
                router_logits=full_logits,
                top_k=8,
                score_function="sigmoid",
                selection_method="topk",
                renormalize=True,
                routed_scaling_factor=scale,
                correction_bias=bias,
                hash_indices_table=None,
                input_ids=None,
                logical_to_physical_map=None,
                topk_indices_dtype=torch.int32,
                topk_weights_dtype=torch.float32,
                override=None,
                solution=None,
                bias_space="score",
            )
            assert torch.equal(actual_ids, ref_ids)
            assert torch.equal(actual_weights, ref_weights)
    with assert_no_triton_compile(iris_fused_rmsnorm_mxfp4_topk_allgather_moe_inputs):
        item = make_inputs(257)
        update(item, 7)
        one(item)
    torch.cuda.synchronize()


def _compile_gfx950(fn, types, constexprs, num_warps, unspecialized=(), options=None):
    """Compile a Gluon kernel for gfx950 without launching it.

    Arguments named in unspecialized get no 16-byte divisibility, as when a
    caller passes them in do_not_specialize or compiles ahead of time.
    Pointers the kernel annotates ``tl.const`` compile as const pointers, as
    at launch. ``options`` adds compile options. Every compile links the
    extern intrinsic libraries.
    """
    from tokenspeed_kernel._triton import gluon, triton
    from tokenspeed_kernel_amd._extern import extern_compile_options

    types = dict(types)
    for param in fn.params:
        kind = types.get(param.name)
        if param.is_const and isinstance(kind, str) and kind.startswith("*"):
            types[param.name] = "*k" + kind[1:]
    attrs = {}
    for index, name in enumerate(fn.arg_names):
        if isinstance(types.get(name), tuple):
            attrs.update(
                {
                    (index, peer): [["tt.divisibility", 16]]
                    for peer in range(len(types[name]))
                }
            )
        elif name in types and name not in unspecialized:
            attrs[(index,)] = [["tt.divisibility", 16]]
    source = gluon._runtime.GluonASTSource(
        fn,
        {name: types[name] for name in fn.arg_names if name in types},
        constexprs=constexprs,
        attrs=attrs,
    )
    return triton.compile(
        source,
        target=triton.backends.compiler.GPUTarget("hip", "gfx950", 64),
        options={
            "num_warps": num_warps,
            **extern_compile_options(),
            **(options or {}),
        },
    )


def _batched_peer_reads(cycle, reads):
    """Return whether a cycle issues all system-scope peer reads before waiting."""
    loads = [
        index
        for index, line in enumerate(cycle)
        if "buffer_load_dwordx4" in line and "sc0 sc1" in line
    ]
    return len(loads) == reads and not any(
        "s_waitcnt vmcnt(0)" in line for line in cycle[loads[0] : loads[-1]]
    )


@pytest.mark.parametrize("rank", [0, 5])
def test_routed_lamport_polling_codegen(rank):
    """Keep the mailbox reads batched and on the retry path.

    Compile without launching. Each retry must issue all seven 16-byte
    cache-bypassing peer reads before waiting for any of them; one wait per
    read would serialize seven memory round trips. The retry decision must
    be the subgroup's lane mask rather than a cross-lane reduction.
    """
    from tokenspeed_kernel.ops.communication._iris.all_reduce import iris_arch_policy
    from tokenspeed_kernel.ops.communication._iris.muse_spark.routed_moe import (
        iris_fused_lamport_allreduce_routed_rmsnorm_sum as fn,
    )

    policy = iris_arch_policy(ArchVersion(9, 5))
    types = {
        "routes": "*bf16",
        "route_map": "*i32",
        "route_weights": "*fp32",
        "norm_weight": "*bf16",
        "output": "*bf16",
        "region": "*bf16",
        "epochs": "*i32",
        "regions": ("i64",) * 8,
        "row_stride": "i32",
    }
    kernel = _compile_gfx950(
        fn,
        types,
        {
            "RANK": rank,
            "WIDTH": 4096,
            "EPS": 1e-5,
            "MAX_ELEMENTS": 43 * 4096,
            "PORTABLE_MATH": False,
            "PEER_SIGNAL_STORE_CACHE": policy.peer_signal_store,
            "WAIT_STORES": policy.wait_stores,
        },
        num_warps=1,
    )
    assembly = kernel.asm["amdgcn"]
    lines = assembly.splitlines()
    cycles = polling_cycles(assembly)
    assert cycles, "polling loop was removed"
    polls = [cycle for cycle in cycles if _batched_peer_reads(cycle, 7)]
    assert polls, "all seven system-cache reads must issue together on a retry"
    assert all(
        votes_with_subgroup_mask(cycle) for cycle in polls
    ), "a retry must branch on one subgroup lane mask"
    assert (
        sum("buffer_store_dwordx4" in line and "sc0 sc1" in line for line in lines)
        == 14
    ), "publication and reset must use 16-byte system-cache stores"
    assert re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", assembly)


@pytest.mark.parametrize("reduce_scatter_only", [False, True])
def test_routed_lamport_twoshot_polling_codegen(reduce_scatter_only):
    """Both mailbox waits of the TP4 two-shot reread system scope on a retry.

    Compile without launching. The owner's wait rereads all three peers'
    parts together; the other ranks' wait for the reduced row is one read a
    lane, and exists only when the rows are gathered.
    """
    from tokenspeed_kernel.ops.communication._iris.all_reduce import iris_arch_policy
    from tokenspeed_kernel.ops.communication._iris.muse_spark.routed_moe import (
        iris_fused_lamport_twoshot_routed_rmsnorm_sum as fn,
    )

    policy = iris_arch_policy(ArchVersion(9, 5))
    kernel = _compile_gfx950(
        fn,
        {
            "routes": "*bf16",
            "route_map": "*i32",
            "route_weights": "*fp32",
            "norm_weight": "*bf16",
            "output": "*bf16",
            "region": "*bf16",
            "epochs": "*i32",
            "regions": ("i64",) * 4,
            "num_tokens": "i32",
            "row_stride": "i32",
            "eps": "fp32",
        },
        {
            "RANK": 1,
            "WORLD_SIZE": 4,
            "WIDTH": 4096,
            "MAX_SHARD_ROWS": 64,
            "WEIGHT_OFFSET": 1.0,
            "REDUCE_SCATTER_ONLY": reduce_scatter_only,
            "PEER_SIGNAL_STORE_CACHE": policy.peer_signal_store,
            "WAIT_STORES": policy.wait_stores,
        },
        num_warps=8,
        unspecialized=("num_tokens", "row_stride", "eps"),
    )
    polls = [
        cycle
        for cycle in polling_cycles(kernel.asm["amdgcn"])
        if any("_load" in line for line in cycle)
        and not any("_store" in line for line in cycle)
    ]
    assert len(polls) == (1 if reduce_scatter_only else 2)
    assert sum(_batched_peer_reads(cycle, 3) for cycle in polls) == 1
    assert sum(_batched_peer_reads(cycle, 1) for cycle in polls) == len(polls) - 1
    assert all(votes_with_subgroup_mask(cycle) for cycle in polls)


def test_routed_pull_stores_reach_l2_before_release():
    """Every subgroup's routed sum reaches L2 before the readiness release.

    All eight subgroups store the token sum into the symmetric input, and one
    thread runs the release. Compile without launching and check that, on
    every path, each subgroup runs s_waitcnt vmcnt(0) before the barrier
    preceding the release, as the compiler emits ahead of a release atomic.
    The later completion release only reports returned peer reads, so it
    needs just a barrier after them.
    """
    from tokenspeed_kernel.ops.communication._iris.muse_spark.routed_moe import (
        iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum as fn,
    )
    from utils import vmcnt_zero_before_barrier

    types = {
        "routes": "*bf16",
        "route_map": "*i32",
        "route_weights": "*fp32",
        "norm_weight": "*bf16",
        "symmetric_input": "*bf16",
        "output": "*bf16",
        "ready_flags": "*i32",
        "heaps": ("i64",) * 8,
        "row_stride": "i32",
    }
    kernel = _compile_gfx950(
        fn,
        types,
        {
            "rank": 3,
            "width": 4096,
            "topk": 8,
            "eps": 1e-5,
            "weight_offset": 1.0,
            "block": 4096,
            "num_warps": 8,
        },
        num_warps=8,
    )
    releases = vmcnt_zero_before_barrier(
        kernel.asm["amdgcn"], fn.fn.__name__, r"\bglobal_atomic_add\b.*sc0 sc1"
    )
    assert len(releases) == 2, releases
    assert releases[0][1], releases
    assert releases[1][2], releases


def _row_copy_kernels(world_size):
    """Yield each row-copy kernel with its signature types and launch constexprs
    for world_size."""
    from tokenspeed_kernel.ops.communication._iris.all_gather import (
        iris_pull_allgather_rows,
    )
    from tokenspeed_kernel.ops.communication._iris.all_reduce import iris_arch_policy
    from tokenspeed_kernel.ops.communication._iris.muse_spark import MuseIrisState
    from tokenspeed_kernel.ops.communication._iris.muse_spark.all_gather import (
        iris_pull_allgather_moe_inputs,
    )
    from tokenspeed_kernel.ops.communication._iris.muse_spark.all_to_all import (
        iris_a2a_transpose_qkvg,
    )

    heaps = ("i64",) * world_size
    launch = {
        "RANK": 1,
        "FLAG_ROWS": 128,
        "BLOCK": 2048,
        "NUM_WARPS": 4,
        "WAIT_VMEM": iris_arch_policy(ArchVersion(9, 5)).wait_vmem,
    }
    # Every served variant: owned decode layers drop the exit barrier, and the
    # boundary writes the row gather's source through.
    for writes_through in (False, True):
        for exit_barrier in (False, True):
            yield iris_pull_allgather_rows, {
                "source": "*bf16",
                "output": "*bf16",
                "ready_flags": "*i32",
                "heaps": heaps,
                "rows": "i32",
            }, {
                **launch,
                "WIDTH": 8192,
                "PRODUCER_WRITES_THROUGH": writes_through,
                "EXIT_BARRIER": exit_barrier,
            }
    for quantized in (False, True):
        num_warps = MuseIrisState._moe_input_gather_num_warps(
            world_size, quantized=quantized
        )
        for exit_barrier in (False, True):
            yield iris_pull_allgather_moe_inputs, {
                "packet": "*u8",
                "data": "*u8",
                "scales": "*u8",
                "ids": "*u8",
                "weights": "*u8",
                "ready_flags": "*i32",
                "heaps": heaps,
                "rows": "i32",
            }, {
                **launch,
                "NUM_WARPS": num_warps,
                "QUANTIZED": quantized,
                "EXIT_BARRIER": exit_barrier,
            }
    for int8_block16 in (False, True):
        yield iris_a2a_transpose_qkvg, {
            "source": "*i8" if int8_block16 else "*bf16",
            "source_scales": "*bf16",
            "output": "*bf16",
            "ready_flags": "*i32",
            "heaps": heaps,
            "rows": "i32",
        }, {
            **launch,
            "WIDTH": 18432 // world_size,
            "INT8_BLOCK16": int8_block16,
        }


@pytest.mark.parametrize("world_size", [4, 8])
def test_row_copies_issue_every_peer_load_before_a_store(world_size):
    """Each row copy has all peer reads in flight before it stores any.

    Storing to the output right after each peer read would serialize the
    remote reads: the compiler must assume a store may alias a later peer's
    buffer, so a load-store pair per peer waits for every remote read in turn.
    Issuing the WORLD_SIZE loads first keeps them in flight together: no store
    comes before the last peer load of a tile.
    """
    for fn, types, constexprs in _row_copy_kernels(world_size):
        kernel = _compile_gfx950(
            fn,
            types,
            constexprs,
            num_warps=constexprs["NUM_WARPS"],
            unspecialized=("rows",),
        )
        lines = [line.strip() for line in kernel.asm["amdgcn"].splitlines()]
        first_store = next(
            index for index, line in enumerate(lines) if line.startswith("buffer_store")
        )
        loads = [line for line in lines[:first_store] if line.startswith("buffer_load")]
        assert len(loads) >= world_size, (fn.fn.__name__, constexprs, loads)


@pytest.mark.parametrize("world_size", [4, 8])
def test_pull_twoshot_gather_issues_every_peer_load_before_a_store(world_size):
    """The two-shot pull reads every peer's reduced partition before storing.

    Its gather copies each peer's partition to the output. The compiler must
    assume a store may alias a later peer's buffer, so a load-store pair per
    peer waits for every remote read in turn. Each run of buffer loads that a
    store follows (the reduction's input loads, then the gather's) must hold
    a load from every peer.
    """
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_arch_policy,
    )
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_pull_twoshot_allreduce as fn,
    )

    kernel = _compile_gfx950(
        fn,
        {
            "input_ptr": "*bf16",
            "scratch_ptr": "*bf16",
            "output_ptr": "*bf16",
            "flags": "*i32",
            "epochs": "*i32",
            "heaps": ("i64",) * world_size,
            "numel": "i32",
        },
        {
            "RANK": 1,
            "BLOCK": 2048,
            "NUM_SUBGROUPS": 4,
            "WAIT_VMEM": iris_arch_policy(ArchVersion(9, 5)).wait_vmem,
        },
        num_warps=4,
        unspecialized=("numel",),
    )
    loads_before_stores = []
    loads = 0
    for line in kernel.asm["amdgcn"].splitlines():
        line = line.strip()
        if line.startswith("buffer_load"):
            loads += 1
        elif line.startswith("buffer_store"):
            if loads:
                loads_before_stores.append(loads)
            loads = 0
    assert len(loads_before_stores) >= 2, loads_before_stores
    assert min(loads_before_stores) >= world_size, loads_before_stores


def test_route_sum_gather_lamport_polling_codegen():
    """Keep the expert TP8 route-sum gather's polls batched on the retry path.

    Each subgroup polls its own 16-byte packs: a retry issues all seven peer
    reads before waiting and branches on one subgroup lane mask, with no
    workgroup barrier inside the loop.
    """
    from tokenspeed_kernel.ops.communication._iris.all_reduce import iris_arch_policy
    from tokenspeed_kernel.ops.communication._iris.muse_spark.routed_moe import (
        iris_fused_routed_rmsnorm_sum_lamport_allgather,
    )

    policy = iris_arch_policy(ArchVersion(9, 5))
    types = {
        "routes": "*bf16",
        "route_weights": "*fp32",
        "norm_weight": "*bf16",
        "output": "*bf16",
        "region": "*bf16",
        "epochs": "*i32",
        "regions": ("i64",) * 8,
        "rows": "i32",
    }
    constexprs = {
        "RANK": 5,
        "WIDTH": 4096,
        "EPS": 1e-5,
        "WEIGHT_OFFSET": 1.0,
        "MAX_ELEMENTS": 43 * 4096,
        "PEER_SIGNAL_STORE_CACHE": policy.peer_signal_store,
        "WAIT_STORES": policy.wait_stores,
    }
    kernel = _compile_gfx950(
        iris_fused_routed_rmsnorm_sum_lamport_allgather,
        types,
        constexprs,
        8,
        unspecialized=("rows",),
    )
    assembly = kernel.asm["amdgcn"]
    polls = [
        cycle for cycle in polling_cycles(assembly) if _batched_peer_reads(cycle, 7)
    ]
    assert polls, "all seven system-cache reads must issue together on a retry"
    assert all(votes_with_subgroup_mask(cycle) for cycle in polls)
    assert not any("s_barrier" in line for cycle in polls for line in cycle)
    # Seven pushes and seven mailbox resets.
    assert (
        sum(
            bool(re.search(r"\bbuffer_store_dwordx4\b", line)) and "sc0 sc1" in line
            for line in assembly.splitlines()
        )
        == 14
    ), "publication and reset must use system-cache stores"
    assert re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", assembly)


def _attntail_lamport_assembly() -> str:
    """gfx950 assembly of the 16-subgroup Lamport attention tail at TP8."""
    rank = 5
    from tokenspeed_kernel.ops.communication._iris.all_reduce import iris_arch_policy
    from tokenspeed_kernel.ops.communication._iris.muse_spark.attntail import (
        iris_fused_lamport_allreduce_muse_attntail as fn,
    )

    pointers = {
        "branch_ptr": "*bf16",
        "mailbox_ptr": "*bf16",
        "stream_ptr": "*fp32",
        "post_weight_ptr": "*bf16",
        "alpha_ptr": "*fp32",
        "beta_ptr": "*fp32",
        "pre_weight_ptr": "*bf16",
        "out_stream_ptr": "*fp32",
        "pre_fp32_ptr": "*fp32",
        "pre_bf16_ptr": "*bf16",
        "epochs": "*i32",
        "heaps": ("i64",) * 8,
    }
    kernel = _compile_gfx950(
        fn,
        pointers,
        {
            "RANK": rank,
            "WORLD_SIZE": 8,
            "WIDTH": 8192,
            "MAX_ROWS": 26,
            "POST_EPS": 1e-6,
            "POST_WEIGHT_OFFSET": 1.0,
            "PRE_EPS": 1e-6,
            "PRE_WEIGHT_OFFSET": 1.0,
            "POST_HAS_WEIGHT": True,
            "SENDERS": 8,
            "ROTATE_PEERS": False,
            "ELEMENTS_PER_THREAD": 8,
            "NUM_WARPS": 16,
            "PEER_SIGNAL_STORE_CACHE": iris_arch_policy(
                ArchVersion(9, 5)
            ).peer_signal_store,
        },
        num_warps=16,
    )
    return kernel.asm["amdgcn"]


def test_attntail_lamport_polling_codegen():
    """Each subgroup of the 16-subgroup poller retries on its own.

    A workgroup-wide readiness reduction would put shared-memory traffic and
    barriers into every retry; the subgroup ballot keeps them out.
    """
    assembly = _attntail_lamport_assembly()
    polls = [
        cycle for cycle in polling_cycles(assembly) if _batched_peer_reads(cycle, 7)
    ]
    assert polls, "all seven system-cache reads must issue together on a retry"
    assert all(
        votes_with_subgroup_mask(cycle) for cycle in polls
    ), "a retry must branch on one subgroup lane mask"
    assert re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", assembly)


def test_attntail_stage_store_follows_a_barrier():
    """Every wave loads its workgroup's stage; one lane stores the next.

    A wave that loaded after that store would use the next stage's mailbox
    slot, so a workgroup barrier must precede the store on every path: it
    sits in the block that ends in the store.
    """
    lines = _attntail_lamport_assembly().splitlines()
    stores = [i for i, line in enumerate(lines) if "global_store_dword " in line]
    assert len(stores) == 1, "expected one global store (the stage)"
    index = stores[0]
    # Walk back through fall-through-only blocks ("; %bb.N:") to a block
    # that branches may enter (".LBB").
    while index > 0 and not lines[index].startswith(".LBB"):
        if "s_barrier" in lines[index]:
            break
        index -= 1
    assert "s_barrier" in lines[index], "the stage store does not follow a barrier"


def _sliding_tail_assembly() -> str:
    """gfx950 assembly of the fused sliding tail at 8 rows, TP8."""
    from tokenspeed_kernel.ops.communication._iris.muse_spark.attntail import (
        iris_fused_sliding_attention_twoshot_muse_attntail as fn,
    )
    from tokenspeed_kernel_amd._extern import extern_compile_options

    pointers = {
        name: kind
        for name, kind in {
            "q_ptr": "*fp8e4nv",
            "k_cache_ptr": "*fp8e4nv",
            "v_cache_ptr": "*fp8e4nv",
            "page_table_ptr": "*i32",
            "cache_seqlens_ptr": "*i32",
            "mid_o_ptr": "*fp32",
            "mid_lse_ptr": "*fp32",
            "counters_ptr": "*i32",
            "gate_ptr": "*bf16",
            "weight_ptr": "*bf16",
            "att_buffer": "*i32",
            "epochs": "*i32",
            "region": "*bf16",
            "rs_peers": ("i64",) * 8,
            "sums": "*i64",
            "sums_peers": ("i64",) * 8,
            "stream_ptr": "*fp32",
            "post_weight_ptr": "*bf16",
            "alpha_ptr": "*fp32",
            "beta_ptr": "*fp32",
            "pre_weight_ptr": "*bf16",
            "out_stream_ptr": "*fp32",
            "pre_fp32_ptr": "*fp32",
            "pre_bf16_ptr": "*bf16",
        }.items()
    }
    pointers.update({"gate_stride": "i32", "rows": "i32"})
    kernel = _compile_gfx950(
        fn,
        pointers,
        dict(
            Q_STRIDE_B=1024,
            Q_STRIDE_H=64,
            Q_STRIDE_D=1,
            SM_SCALE=0.125 * 1.4426950408889634,
            PAGE_TABLE_STRIDE=4096,
            PAGE_SIZE=64,
            NUM_KV_SPLITS=8,
            MAX_SEQLEN_Q=8,
            NUM_Q_HEADS=16,
            NUM_KV_HEADS=2,
            HEAD_DIM=64,
            BLOCK_M=64,
            BLOCK_N=64,
            WINDOW_LEFT=2047,
            IS_FP8=True,
            NUM_REQUESTS=1,
            WIDTH=8192,
            RANK=3,
            WORLD_SIZE=8,
            MAX_SHARD_ELEMENTS=16 * 1024,
            MAX_ROWS=16,
            PARTS=8,
            GATE_EPS=1e-6,
            POST_EPS=1e-6,
            POST_WEIGHT_OFFSET=1.0,
            PRE_EPS=1e-6,
            PRE_WEIGHT_OFFSET=1.0,
            POST_HAS_WEIGHT=True,
            RESERVED_LDS=128 * 1024,
            NUM_STAGES=2,
            PEER_SIGNAL_STORE_CACHE=".wt",
        ),
        num_warps=4,
        options=extern_compile_options(),
    )
    return kernel.asm["amdgcn"]


def test_sliding_attention_tail_epoch_store_follows_a_barrier():
    """Every subgroup of a fused sliding-tail workgroup loads its epoch; one
    lane stores the next. A subgroup that loaded after that store would push
    with the next stage and tag (or clear the current stage's all-gather
    slots), so a workgroup barrier must precede the store on every path: it
    sits in the block that ends in the store."""
    lines = _sliding_tail_assembly().splitlines()
    stores = [i for i, line in enumerate(lines) if "global_store_dword " in line]
    assert stores, "expected the epoch's global store"
    index = stores[-1]
    # Walk back through fall-through-only blocks to a block that branches may
    # enter (".LBB").
    while index > 0 and not lines[index].startswith(".LBB"):
        if "s_barrier" in lines[index]:
            break
        index -= 1
    assert "s_barrier" in lines[index], "the epoch store does not follow a barrier"


def test_sliding_attention_tail_hand_offs_bypass_every_l2():
    """No load or store of the fused sliding tail uses agent scope alone.

    Its hand-offs cross XCDs (and GPUs), and each XCD has its own L2 that
    does not snoop the others: a hand-off word read or written with SC1 but
    not SC0 may hit a stale line in the reader's L2. Hand-offs use SC0 SC1,
    which bypasses every L2 coherently (CDNA4 ISA 9.1.10.2); everything else
    uses neither bit.
    """
    agent_only = [
        line.strip()
        for line in _sliding_tail_assembly().splitlines()
        if re.match(r"\s*(global|buffer)_(load|store)", line)
        and re.search(r"\bsc1\b", line)
        and not re.search(r"\bsc0\b", line)
    ]
    assert not agent_only, agent_only


def test_sliding_attention_tail_stage_is_unsigned():
    """The fused sliding tail takes its stage (epoch % 3) as unsigned.

    A signed remainder of an epoch word past 2**31 - 1 is negative, which
    moves the two-shot slots below the region. LLVM divides by three with a
    multiply-high by a magic constant: 0x55555556 (s/v_mul_hi_i32) for a
    signed remainder, 0xaaaaaaab (s/v_mul_hi_u32) for an unsigned one.
    """
    assembly = _sliding_tail_assembly()
    signed = re.findall(r"_mul_hi_i32\b.*0x55555556", assembly)
    assert not signed, signed
    assert re.search(r"_mul_hi_u32\b.*0xaaaaaaab", assembly), "no unsigned % 3"


@pytest.mark.parametrize("rows", [8, 16])
def test_sliding_attntail_page_loads_keep_copies_in_flight(rows):
    """The fused sliding tail's page-index loads do not drain the KV copies.

    The split loads each page index two pages ahead with a volatile load, so
    the next pages' K/V copies stay in flight. LLVM follows a volatile load
    from global memory with `s_waitcnt vmcnt(0)`, which would wait for every
    copy issued before it; from a const page table it does not.
    """
    from tokenspeed_kernel.ops.communication._iris.all_reduce import iris_arch_policy
    from tokenspeed_kernel.ops.communication._iris.muse_spark.attntail import (
        iris_fused_sliding_attention_twoshot_muse_attntail as fn,
    )
    from tokenspeed_kernel_amd._extern import extern_compile_options

    types = {
        "q_ptr": "*fp8e4nv",
        "k_cache_ptr": "*fp8e4nv",
        "v_cache_ptr": "*fp8e4nv",
        "page_table_ptr": "*i32",
        "cache_seqlens_ptr": "*i32",
        "mid_o_ptr": "*fp32",
        "mid_lse_ptr": "*fp32",
        "counters_ptr": "*i32",
        "gate_ptr": "*bf16",
        "gate_stride": "i32",
        "weight_ptr": "*bf16",
        "att_buffer": "*bf16",
        "epochs": "*i32",
        "region": "*bf16",
        "rs_peers": ("i64",) * 8,
        "sums": "*i64",
        "sums_peers": ("i64",) * 8,
        "stream_ptr": "*fp32",
        "post_weight_ptr": "*bf16",
        "alpha_ptr": "*fp32",
        "beta_ptr": "*fp32",
        "pre_weight_ptr": "*bf16",
        "out_stream_ptr": "*fp32",
        "pre_fp32_ptr": "*fp32",
        "pre_bf16_ptr": "*bf16",
        "rows": "i32",
    }
    # The 4-wave sliding split of 8 or 16 verify rows over a 2048-token
    # window of 64-token FP8 pages, as sliding_attention_boundary selects it.
    kernel = _compile_gfx950(
        fn,
        types,
        {
            "Q_STRIDE_B": 1024,
            "Q_STRIDE_H": 64,
            "Q_STRIDE_D": 1,
            "SM_SCALE": 0.125,
            "PAGE_TABLE_STRIDE": 4096,
            "PAGE_SIZE": 64,
            "NUM_KV_SPLITS": 8,
            "MAX_SEQLEN_Q": 8,
            "NUM_Q_HEADS": 16,
            "NUM_KV_HEADS": 2,
            "HEAD_DIM": 64,
            "BLOCK_M": 64,
            "BLOCK_N": 64,
            "WINDOW_LEFT": 2047,
            "IS_FP8": True,
            "NUM_REQUESTS": rows // 8,
            "WIDTH": 8192,
            "RANK": 5,
            "WORLD_SIZE": 8,
            "MAX_SHARD_ELEMENTS": 16 * 1024,
            "MAX_ROWS": 16,
            "PARTS": 8 if rows <= 8 else 4,
            "GATE_EPS": 1e-6,
            "POST_EPS": 1e-6,
            "POST_WEIGHT_OFFSET": 1.0,
            "PRE_EPS": 1e-6,
            "PRE_WEIGHT_OFFSET": 1.0,
            "POST_HAS_WEIGHT": True,
            "RESERVED_LDS": 128 * 1024,
            "NUM_STAGES": 2,
            "PEER_SIGNAL_STORE_CACHE": iris_arch_policy(
                ArchVersion(9, 5)
            ).peer_signal_store,
        },
        num_warps=4,
        unspecialized=("rows", "gate_stride"),
        options=extern_compile_options(),
    )
    lines = [
        line.strip()
        for line in kernel.asm["amdgcn"].splitlines()
        if line.strip() and not line.strip().startswith((".", ";"))
    ]
    memory = re.compile(r"^(?:global|buffer)_(?:load|store|atomic)")
    # Poll loops (the finisher's sums) also load with SC0 SC1 and wait for
    # each load; they are not page-index loads. The page loop holds MFMAs.
    polled = {
        line.strip()
        for cycle in polling_cycles(kernel.asm["amdgcn"])
        if not any("v_mfma" in line for line in cycle)
        for line in cycle
    }
    page_loads = 0
    for index, line in enumerate(lines):
        if not (line.startswith("global_load_dword ") and "sc0 sc1" in line):
            continue
        if line in polled:
            continue
        page_loads += 1
        for after in lines[index + 1 :]:
            if memory.match(after):
                break
            assert not (
                after.startswith("s_waitcnt") and "vmcnt(0)" in after
            ), f"a page-index load drains the KV copies in flight: {line}"
    assert page_loads >= 2, "the split no longer loads page indices ahead"


def test_gather_lamport_polling_codegen():
    """The Lamport gather rereads all remote packs and votes once per retry."""
    rank = 5
    from tokenspeed_kernel.ops.communication._iris.all_gather import (
        iris_fused_lamport_allgather_rmsnorm_mxfp4 as fn,
    )
    from tokenspeed_kernel.ops.communication._iris.all_reduce import iris_arch_policy

    policy = iris_arch_policy(ArchVersion(9, 5))
    types = {
        "local_input": "*bf16",
        "weight": "*bf16",
        "packed_output": "*u8",
        "scale_output": "*u8",
        "region": "*bf16",
        "epochs": "*i32",
        "regions": ("i64",) * 8,
        "scale_stride_linear": "i32",
        "scale_stride_mblock": "i32",
    }
    kernel = _compile_gfx950(
        fn,
        types,
        {
            "rank": rank,
            "local_width": 512,
            "total_width": 4096,
            "eps": 1e-6,
            "weight_offset": 1.0,
            "max_elements": 43 * 4096,
            "PEER_SIGNAL_STORE_CACHE": policy.peer_signal_store,
            "WAIT_STORES": policy.wait_stores,
        },
        num_warps=1,
    )
    assembly = kernel.asm["amdgcn"]
    # Each lane polls eight 16-byte packs; packs of its own shard are masked.
    polls = [
        cycle for cycle in polling_cycles(assembly) if _batched_peer_reads(cycle, 8)
    ]
    assert polls, "all remote system-cache reads must issue together on a retry"
    assert all(
        votes_with_subgroup_mask(cycle) for cycle in polls
    ), "a retry must branch on one subgroup lane mask"
    assert re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", assembly)


def test_column_routes_lamport_codegen():
    """Every poll of the column-owned route completion rereads its words per retry.

    Each retry issues all of its cache-bypassing mailbox reads before waiting
    and branches on the subgroup's lane mask.
    """
    from tokenspeed_kernel.ops.communication._iris.all_reduce import iris_arch_policy
    from tokenspeed_kernel.ops.communication._iris.muse_spark.routed_moe import (
        iris_fused_lamport_column_routed_rmsnorm_sum as fn,
    )

    types = {
        "routes": "*bf16",
        "route_weights": "*fp32",
        "norm_weight": "*bf16",
        "output": "*bf16",
        "region": "*i32",
        "epochs": "*i32",
        "regions": ("i64",) * 8,
        "rows": "i32",
    }
    kernel = _compile_gfx950(
        fn,
        types,
        {
            "RANK": 5,
            "MAX_ROWS": 64,
            "EPS": 1e-6,
            "WEIGHT_OFFSET": 1.0,
            "PEER_SIGNAL_STORE_CACHE": iris_arch_policy(
                ArchVersion(9, 5)
            ).peer_signal_store,
        },
        num_warps=1,
        unspecialized=("rows",),
    )
    assembly = kernel.asm["amdgcn"]
    cycles = polling_cycles(assembly)
    # The completer polls seven peers' 16-byte packs; the finisher its
    # eight routes' packs plus the sums of squares.
    assert any(_batched_peer_reads(cycle, 7) for cycle in cycles)
    assert any(
        _batched_peer_reads(cycle, 8)
        and any(
            re.search(r"\bbuffer_load_dword\b", line) and "sc0 sc1" in line
            for line in cycle
        )
        for cycle in cycles
    )
    assert all(votes_with_subgroup_mask(cycle) for cycle in cycles)
    assert re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", assembly)


@pytest.mark.parametrize("block_m", [1, 8])
def test_moetail_lamport_codegen(block_m):
    """The fused tail pushes without waiting and its reducer votes per subgroup.

    Each sender's eight 8-byte packets per row (seven peers and its own slot)
    must issue back to back, one store instruction per peer for all rows; a
    wait after each would expose seven remote write latencies. The reducer
    rereads its 16-byte mailbox words on every retry and branches on the
    subgroup's lane mask. The mailbox pointer is compiled without alignment
    specialization: no 32-bit word may be split into 16-bit accesses.
    """
    from tokenspeed_kernel.ops.communication._iris.all_reduce import iris_arch_policy
    from tokenspeed_kernel.ops.communication._iris.muse_spark.moetail import (
        iris_fused_gemv_lamport_allgather_muse_moetail as fn,
    )
    from tokenspeed_kernel_amd._extern import extern_compile_options

    types = {
        "x_ptr": "*bf16",
        "weight_ptr": "*bf16",
        "region": "*bf16",
        "epochs": "*i32",
        "regions": ("i64",) * 8,
        "stream_ptr": "*fp32",
        "post_weight_ptr": "*bf16",
        "alpha_ptr": "*fp32",
        "beta_ptr": "*fp32",
        "pre_weight_ptr": "*bf16",
        "out_stream_ptr": "*fp32",
        "pre_bf16_ptr": "*bf16",
        "M": "i32",
    }
    kernel = _compile_gfx950(
        fn,
        types,
        {
            "step_ptr": None,
            "owned_ptr": None,
            "lens_ptr": None,
            "row_lens_ptr": None,
            "chain": None,
            "RANK": 5,
            "WORLD_SIZE": 8,
            "K": 4096,
            "LOCAL_WIDTH": 1024,
            "MAX_ELEMENTS": 43 * 4096,
            "BLOCK_M": block_m,
            "BLOCK_K": 512,
            "WAVES_PER_OUTPUT": 4,
            "POST_EPS": 1e-5,
            "POST_WEIGHT_OFFSET": 1.0,
            "PRE_EPS": 1e-5,
            "PRE_WEIGHT_OFFSET": 1.0,
            "HAS_PRE": True,
            "PEER_SIGNAL_STORE_CACHE": iris_arch_policy(
                ArchVersion(9, 5)
            ).peer_signal_store,
        },
        num_warps=16,
        unspecialized=("region", "M"),
        options=extern_compile_options(),
    )
    assembly = kernel.asm["amdgcn"]
    lines = assembly.splitlines()
    pushes = [
        index
        for index, line in enumerate(lines)
        if "buffer_store_dwordx2" in line and "sc0 sc1" in line
    ]
    # Seven peer orders of seven pushes each, plus the own slot.
    assert len(pushes) == 7 * 7 + 1
    for order in range(7):
        first, last = pushes[7 * order], pushes[7 * order + 6]
        assert not any("s_waitcnt vmcnt" in line for line in lines[first:last])
    # The reducer restores its polled words with one 16-byte write-through store.
    # (Duplicate pusher lanes are dropped by an out-of-range buffer offset, not
    # an exec mask, so this test does not pin that pattern.)
    clears = [
        line for line in lines if "buffer_store_dwordx4" in line and "sc0 sc1" in line
    ]
    assert len(clears) == 1, clears
    polls = [
        cycle for cycle in polling_cycles(assembly) if _batched_peer_reads(cycle, 1)
    ]
    assert polls, "the reducer must reread its mailbox words on every retry"
    assert all(
        votes_with_subgroup_mask(cycle) for cycle in polls
    ), "a retry must branch on one subgroup lane mask"
    assert re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", assembly)


@pytest.mark.parametrize("rows", [9, 16])
def test_moetail_column_senders_push_whole_lines(rows):
    """Each column sender's push instruction writes whole 128-byte lines.

    A sender pushes its OUTPUTS columns of every row with one 16-byte store
    per lane; a store instruction that covers only part of each line it
    touches makes the peer link carry partial-line writes. Lanes map to
    elements through the send layout, as the store lowering maps them (one
    instruction per wave; replica waves store nothing).
    """
    from tokenspeed_kernel.ops.communication._iris.muse_spark import (
        _MUSE_BOUNDARY_WIDTH,
        _MUSE_MOETAIL_COLUMN_OUTPUTS,
    )
    from tokenspeed_kernel.ops.communication._iris.muse_spark.moetail import (
        _send_layout,
    )

    outputs = _MUSE_MOETAIL_COLUMN_OUTPUTS
    block_m = 1 << (rows - 1).bit_length()
    row_bytes = 2 * _MUSE_BOUNDARY_WIDTH // 8
    layout = _send_layout(outputs, 16)
    per_lane, lanes_per_row = layout.size_per_thread[1], layout.threads_per_warp[1]
    # One store instruction per wave: each lane's elements are one 16-byte store.
    assert layout.size_per_thread[0] == 1 and layout.order == [1, 0]
    assert 2 * per_lane == 16 and per_lane * lanes_per_row == outputs
    rows_per_wave = layout.threads_per_warp[0]
    stored = set()
    for first_output in range(0, _MUSE_BOUNDARY_WIDTH // 8, outputs):
        for wave in range(16):
            lines = {}
            for lane in range(64):
                row = (wave * rows_per_wave + lane // lanes_per_row) % block_m
                column = first_output + lane % lanes_per_row * per_lane
                if row >= rows or (row, column) in stored:
                    continue  # masked, or a replica's duplicate
                stored.add((row, column))
                start = row * row_bytes + 2 * column
                lines.setdefault(start // 128, set()).update(range(start, start + 16))
            for line, written in lines.items():
                assert written == set(range(128 * line, 128 * (line + 1))), (
                    f"rows={rows}: sender {first_output // outputs}, wave "
                    f"{wave} writes {len(written)} of line {line}'s 128 bytes"
                )
    assert len(stored) == rows * (_MUSE_BOUNDARY_WIDTH // 8) // per_lane


def _muse_lamport_gather_mxfp4_worker(rank, world_size, device):
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_arch_policy,
        iris_lamport_bf16_allreduce,
    )
    from tokenspeed_kernel.ops.quantization import rmsnorm_mxfp4_quant

    state = _muse_state(rank, device, 8192, True)
    width, local_width = 4096, 4096 // world_size
    weight = (torch.randn(width, device=device) * 0.1).bfloat16()
    # Mixed ranks start from the last stage, so replays wrap the stage counter.
    state.reduction.lamport_epochs.fill_(2)
    raw_input = torch.empty(3 * 4096, dtype=torch.bfloat16, device=device)
    raw_output = torch.empty_like(raw_input)

    def raw():
        # The gather shares the reduction's mailbox tiles and stage counters.
        iris_lamport_bf16_allreduce[(raw_input.numel() // 512,)](
            raw_input,
            state.reduction.lamport_region,
            raw_output,
            state.reduction.lamport_epochs,
            state.reduction.lamport_peer_addresses[:world_size],
            RANK=rank,
            WORLD_SIZE=world_size,
            total_elements=raw_input.numel(),
            MAX_ELEMENTS=state.reduction.lamport_capacity,
            NUM_STAGES=3,
            PEER_SIGNAL_STORE_CACHE=iris_arch_policy().peer_signal_store,
            num_warps=1,
        )

    # 128 rows exceed the pull variant's 84 ready flags; Lamport needs none.
    # 129 and 172 rows end in a padded 32-row scale panel; 160 ends exactly
    # on a panel boundary. 173 and 320 rows lie past the one-shot window, in
    # the rest of the slot.
    for rows in (1, 3, 16, 128, 129, 160, 172, 173, 320):
        if rows == 1:
            published = state.all_reduce.acquire_outputs(((1, width),))[0]
            local = published[:, rank * local_width : (rank + 1) * local_width]
        else:
            local = torch.empty(
                (rows, local_width), dtype=torch.bfloat16, device=device
            )
        generator = torch.Generator(device=device)

        def update(phase):
            generator.manual_seed(100 * rows + phase)
            full = torch.randn((rows, width), generator=generator, device=device)
            full = full.bfloat16()
            # Negative zero is exchanged as zero; the empty marker stays unique.
            full[:, ::7] = -0.0
            local.copy_(full[:, rank * local_width : (rank + 1) * local_width])
            raw_input.fill_((rank + 1) * (phase + 1) / 16)
            return full.abs().where(full == 0, full)

        def run():
            raw()
            if rank == 0:
                torch.cuda._sleep(20000)
            packed, scales = state.all_gather_rmsnorm_mxfp4_quant(
                local, weight, 1e-6, 1.0
            )
            raw()
            return packed, scales

        update(0)
        run()
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            packed, scales = run()
        for phase in range(4):
            expected = update(phase)
            if rank == phase % world_size:
                torch.cuda._sleep(20000)
            before = state.reduction.lamport_epochs.clone()
            graph.replay()
            # Two reductions advance their 24 tiles; the gather advances its own.
            tiles = torch.arange(before.numel(), device=device)
            advanced = 2 * (tiles < 24) + (tiles < rows * local_width // 512)
            torch.testing.assert_close(
                state.reduction.lamport_epochs,
                ((before + advanced) % 3).to(before.dtype),
                atol=0,
                rtol=0,
            )
            reference = rmsnorm_mxfp4_quant(expected, weight, 1e-6, 1.0)
            torch.testing.assert_close(packed, reference[0], atol=0, rtol=0)
            torch.testing.assert_close(
                _logical_cdna4_scales(scales, rows, width // 32),
                _logical_cdna4_scales(reference[1], rows, width // 32),
                atol=0,
                rtol=0,
            )
            torch.testing.assert_close(
                raw_output,
                torch.full_like(
                    raw_output, world_size * (world_size + 1) // 2 * (phase + 1) / 16
                ),
                atol=0,
                rtol=0,
            )
    torch.cuda.synchronize()
    dist.barrier()
    # Every consumed mailbox pack was returned to the empty marker.
    region = state.reduction.lamport_region.view(torch.int32)
    assert bool((region == -(2**31)).all())


def _muse_lamport_gather_mxfp4_topk_worker(rank, world_size, device):
    from tokenspeed_kernel.ops.communication._iris.muse_spark.all_gather import (
        iris_fused_lamport_allgather_rmsnorm_mxfp4_topk,
    )
    from tokenspeed_kernel.ops.moe import moe_topk
    from tokenspeed_kernel.ops.quantization import rmsnorm_mxfp4_quant
    from utils import assert_no_triton_compile

    state = _muse_state(rank, device, 8192, True)
    width, local_width, experts, topk, scale = 4096, 4096 // world_size, 256, 8, 2.5
    weight = (torch.randn(width, device=device) * 0.1).bfloat16()
    bias = torch.randn(experts, device=device) * 0.01
    # 17 rows are past the router's shared launch; 173 and 320 past the
    # one-shot window.
    for rows in (2, 8, 16, 17, 173, 320):
        local = torch.empty((rows, local_width), dtype=torch.bfloat16, device=device)
        logits = torch.empty((rows, experts), dtype=torch.float32, device=device)
        generator = torch.Generator(device=device)

        def update(phase):
            # Every rank draws the same rows and logits.
            generator.manual_seed(1000 * rows + phase)
            full = torch.randn((rows, width), generator=generator, device=device)
            full = full.bfloat16()
            local.copy_(full[:, rank * local_width : (rank + 1) * local_width])
            logits.copy_(
                torch.randn((rows, experts), generator=generator, device=device)
            )
            return full

        update(0)
        state.all_gather_rmsnorm_mxfp4_quant_topk(
            local, weight, 1e-6, 1.0, logits, bias, topk, scale
        )
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            (packed, scales), weights, ids = state.all_gather_rmsnorm_mxfp4_quant_topk(
                local, weight, 1e-6, 1.0, logits, bias, topk, scale
            )
        for phase in range(3):
            expected = update(phase)
            if rank == phase % world_size:
                torch.cuda._sleep(20000)
            graph.replay()
            reference = rmsnorm_mxfp4_quant(expected, weight, 1e-6, 1.0)
            torch.testing.assert_close(packed, reference[0], atol=0, rtol=0)
            torch.testing.assert_close(
                _logical_cdna4_scales(scales, rows, width // 32),
                _logical_cdna4_scales(reference[1], rows, width // 32),
                atol=0,
                rtol=0,
            )
            reference_weights, reference_ids = moe_topk(
                router_logits=logits,
                top_k=topk,
                score_function="sigmoid",
                selection_method="topk",
                renormalize=True,
                routed_scaling_factor=scale,
                correction_bias=bias,
                hash_indices_table=None,
                input_ids=None,
                logical_to_physical_map=None,
                topk_indices_dtype=torch.int32,
                topk_weights_dtype=torch.float32,
                override=None,
                solution=None,
                bias_space="score",
            )
            assert torch.equal(ids, reference_ids)
            assert torch.equal(weights, reference_weights)
    # The row count is a runtime argument: rows of an already compiled
    # specialization class reuse its binary.
    with assert_no_triton_compile(iris_fused_lamport_allgather_rmsnorm_mxfp4_topk):
        for rows in (3, 5, 12, 200, 319):
            local = torch.zeros(
                (rows, local_width), dtype=torch.bfloat16, device=device
            )
            logits = torch.zeros((rows, experts), dtype=torch.float32, device=device)
            state.all_gather_rmsnorm_mxfp4_quant_topk(
                local, weight, 1e-6, 1.0, logits, bias, topk, scale
            )
    torch.cuda.synchronize()
    dist.barrier()
    region = state.reduction.lamport_region.view(torch.int32)
    assert bool((region == -(2**31)).all())


def _muse_route_and_quantize_worker(rank, world_size, device):
    """The two-launch router + pre-expert path against the separate kernels."""
    from tokenspeed_kernel.ops.communication._iris.muse_spark.pre_expert import (
        iris_lamport_allgather_parts_rmsnorm_mxfp4_topk,
        iris_router_and_projection_parts,
    )
    from tokenspeed_kernel.ops.gemm import (
        fp32_router_gemv_counters,
        fp32_router_gemv_execute,
        fp32_router_gemv_plan,
        fp32_router_gemv_process_weight,
        mm,
    )
    from utils import assert_no_triton_compile

    state = _muse_state(rank, device, 8192, True)
    hidden, width, experts, topk = 8192, 4096, 256, 8
    scale, multiplier, local_width = 2.5, 0.0883, width // world_size
    norm = (torch.randn(width, device=device) * 0.1).bfloat16()
    bias = torch.randn(experts, device=device) * 0.01
    # Every rank holds the whole router and its own columns of the projection.
    router = torch.randn(hidden, experts, device=device) * 0.01
    projection = (torch.randn(width, hidden, device=device) * 0.01).bfloat16()
    projection = projection[rank * local_width : (rank + 1) * local_width].contiguous()
    plan = fp32_router_gemv_plan(
        hidden_size=hidden,
        output_size=experts,
        dtype=torch.float32,
        solution=None,
        batch_invariant=False,
    )
    router = fp32_router_gemv_process_weight(plan, router)
    counters = fp32_router_gemv_counters(experts, device)

    def inputs(rows):
        return (
            torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device),
            torch.zeros((rows, hidden), dtype=torch.float32, device=device),
        )

    def fused(rows, activations, router_input):
        args = (activations, projection, router_input, router)
        if not state.can_route_and_quantize(*args, norm, bias, topk):
            return None
        return state.route_and_quantize(
            *args, multiplier, norm, 1e-6, 1.0, bias, topk, scale
        )

    for rows in (16, 32, 97, 104, 128):
        assert fused(rows, *inputs(rows)) is None, rows
    if world_size != 4:
        # No skinny pre-expert GEMM for an eighth of the latent.
        assert fused(64, *inputs(64)) is None
        return
    # Operands on another device are declined, and route_and_quantize refuses
    # what can_route_and_quantize declines instead of launching it.
    activations, router_input = inputs(64)
    args = (activations, projection, router_input.cpu(), router)
    assert not state.can_route_and_quantize(*args, norm, bias, topk)
    with pytest.raises(RuntimeError, match="unsupported Iris router"):
        state.route_and_quantize(*args, multiplier, norm, 1e-6, 1.0, bias, topk, scale)
    state.warmup_route_and_quantize(
        projection, router, multiplier, norm, 1e-6, 1.0, bias, topk, scale
    )
    with assert_no_triton_compile(
        iris_router_and_projection_parts,
        iris_lamport_allgather_parts_rmsnorm_mxfp4_topk,
    ):
        for rows in range(33, 97):
            assert fused(rows, *inputs(rows)) is not None
    # The split-K router's config changes past 64 rows; 33, 71 and 95 leave their
    # last row tiles partly empty.
    for rows in (33, 56, 64, 71, 95, 96):
        activations, router_input = inputs(rows)
        generator = torch.Generator(device=device)

        def update(phase):
            generator.manual_seed(1000 * rows + phase)
            full = torch.randn((rows, hidden), generator=generator, device=device)
            activations.copy_(full)
            router_input.copy_(full * (1 + 2.0**-10))

        update(0)
        assert fused(rows, activations, router_input) is not None
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            (packed, scales), logits, weights, ids = fused(
                rows, activations, router_input
            )
        for phase in range(1, 4):
            update(phase)
            for out in (packed, scales, logits, weights, ids):
                out.zero_()
            if rank == phase % world_size:
                torch.cuda._sleep(20000)
            graph.replay()
            local = mm(activations, projection, out=None)
            reference = fp32_router_gemv_execute(
                plan, router_input, router, multiplier, counters, False
            )
            assert torch.equal(logits, reference)
            (want, want_scales), want_weights, want_ids = (
                state.all_gather_rmsnorm_mxfp4_quant_topk(
                    local, norm, 1e-6, 1.0, logits, bias, topk, scale
                )
            )
            assert torch.equal(packed, want)
            assert torch.equal(
                _logical_cdna4_scales(scales, rows, width // 32),
                _logical_cdna4_scales(want_scales, rows, width // 32),
            )
            assert torch.equal(ids, want_ids)
            assert torch.equal(weights, want_weights)
    torch.cuda.synchronize()
    dist.barrier()
    region = state.reduction.lamport_region.view(torch.int32)
    assert bool((region == -(2**31)).all())


def _muse_route_and_quantize_release_worker(rank, world_size, device):
    """The two-launch router + pre-expert path keeps its cached split-K parts
    across weight releases, eager and under graph replay.

    A release pauses only the memory saver's regions, so the router's and the
    GEMM's per-stream FP32 parts must sit in the region registered with
    ``set_zeroed_state_region`` (the runtime's CPU-backed kernel state, paused
    with the weights), never in an ordinary Torch segment
    (``segment_pool_id == (0, 0)``), and the launches after a resume must
    reuse them.
    """
    import tokenspeed_kernel.workspace as workspace
    from tokenspeed_kernel.ops.communication._iris.muse_spark import pre_expert
    from tokenspeed_kernel.ops.gemm import (
        fp32_router_gemv_plan,
        fp32_router_gemv_process_weight,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16 import skinny
    from torch_memory_saver import TorchMemorySaver

    def ordinary_bytes():
        # Live bytes, not segment sizes: a new buffer can fit in a segment
        # the communication buffers already hold.
        torch.cuda.synchronize(device)
        return sum(
            segment["allocated_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == device.index
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )

    saver = TorchMemorySaver()

    def region():
        return saver.region(tag="weights", enable_cpu_backup=True)

    state = _muse_state(rank, device, 8192, True)
    # Communication outlives a release, as in the runtime.
    communication_bytes = ordinary_bytes()
    workspace.set_zeroed_state_region(region)
    rows, hidden, width, experts, topk = 48, 8192, 4096, 256, 8
    local_width = width // world_size
    generator = torch.Generator(device=device).manual_seed(11 + rank)
    with region():
        norm = (torch.randn(width, device=device, generator=generator) * 0.1).bfloat16()
        bias = torch.randn(experts, device=device, generator=generator) * 0.01
        plan = fp32_router_gemv_plan(
            hidden_size=hidden,
            output_size=experts,
            dtype=torch.float32,
            solution=None,
            batch_invariant=False,
        )
        router = fp32_router_gemv_process_weight(
            plan,
            torch.randn(hidden, experts, device=device, generator=generator) * 0.01,
        )
        projection = (
            torch.randn(local_width, hidden, device=device, generator=generator) * 0.01
        ).bfloat16()
        activations = torch.randn(
            rows, hidden, device=device, generator=generator
        ).bfloat16()
        router_input = activations.float()
    args = (activations, projection, router_input, router)
    assert state.can_route_and_quantize(*args, norm, bias, topk)

    def run():
        (packed, scales), logits, weights, ids = state.route_and_quantize(
            *args, 0.0883, norm, 1e-6, 1.0, bias, topk, 2.5
        )
        return packed, scales, logits, weights, ids

    def values(outputs):
        # The scales' padding is never written: compare their logical values.
        packed, scales, logits, weights, ids = outputs
        scales = _logical_cdna4_scales(scales, rows, width // 32)
        return [out.cpu() for out in (packed, scales, logits, weights, ids)]

    def cached():
        # This stream's cache entries, looked up again each time.
        return [
            pre_expert._router_scratch(device, experts, hidden),
            skinny._partials(device, local_width, hidden),
        ]

    # The first eager run allocates the cached parts on this stream. Holding
    # them keeps a replacement from reusing their addresses.
    expected = values(run())
    first = cached()
    torch.cuda.synchronize(device)
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for _ in range(3):
        torch.cuda.synchronize(device)
        dist.barrier()
        saver.pause(tag="weights")
        # What a release leaves mapped: only the communication buffers.
        assert ordinary_bytes() == communication_bytes
        saver.resume(tag="weights")
        for got, want in zip(values(run()), expected, strict=True):
            assert torch.equal(got, want)
        assert [buffer.data_ptr() for buffer in cached()] == [
            buffer.data_ptr() for buffer in first
        ]
        for out in captured:
            out.zero_()
        torch.cuda.synchronize(device)
        dist.barrier()
        graph.replay()
        for got, want in zip(values(captured), expected, strict=True):
            assert torch.equal(got, want)
    torch.cuda.synchronize(device)
    dist.barrier()


def _set_routed_order_case(routes, mapping, weights, norm, rank):
    """Rank 0 adds 1, rank 1 adds 2^-8, and ranks 2..world_size-1 each add
    2^-24. In rank order each 2^-24 is lost to round-to-nearest-even and the
    final BF16 sum rounds to 1.0; added in pairs or reversed, they push it up
    to 1.0078125."""
    routes.fill_(1.0)
    norm.zero_()
    mapping.fill_(-1)
    mapping[rank::8].fill_(0)
    weights.zero_()
    weights[:, 0].fill_(1.0)
    weights[:, 1].fill_(2.0**-8)
    weights[:, 2:].fill_(2.0**-24)


def _muse_routed_lamport_worker(rank, world_size, device):
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_arch_policy,
        iris_lamport_bf16_allreduce,
    )
    from tokenspeed_kernel.ops.communication._iris.muse_spark.routed_moe import (
        iris_fused_lamport_allreduce_routed_rmsnorm_sum,
        iris_fused_lamport_twoshot_routed_rmsnorm_sum,
        iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum,
    )
    from tokenspeed_kernel.ops.moe._triton.routed_norm import (
        _launch_routed_input_scale_sum,
    )
    from utils import assert_no_triton_compile

    state = _muse_state(rank, device, 8192, True)
    raw_inputs = [
        torch.empty(count, dtype=torch.bfloat16, device=device)
        for count in (43 * 4096, 512, 3 * 4096)
    ]
    raw_outputs = [torch.empty_like(value) for value in raw_inputs]

    def raw(index):
        value = raw_inputs[index]
        iris_lamport_bf16_allreduce[(value.numel() // 512,)](
            value,
            state.reduction.lamport_region,
            raw_outputs[index],
            state.reduction.lamport_epochs,
            state.reduction.lamport_peer_addresses[:world_size],
            RANK=rank,
            WORLD_SIZE=world_size,
            total_elements=value.numel(),
            MAX_ELEMENTS=state.reduction.lamport_capacity,
            NUM_STAGES=3,
            PEER_SIGNAL_STORE_CACHE=iris_arch_policy().peer_signal_store,
            num_warps=1,
        )

    # The fused one-shot path ends at the one-shot mailbox capacity; the fused
    # Lamport two-shot extends coverage for multiples of world_size up to 256
    # (TP4) or 64 (TP8).
    max_rows = state.routed_lamport_max_rows
    assert max_rows == (32 if world_size == 8 else 43)
    probe_max = 260 if world_size == 4 else 72
    probe = torch.zeros(probe_max * 8, 4096, dtype=torch.bfloat16, device=device)
    probe_map = torch.zeros(probe_max * 8, dtype=torch.int32, device=device)
    probe_weights = torch.zeros(probe_max, 8, device=device)
    probe_norm = torch.zeros(4096, dtype=torch.bfloat16, device=device)
    if world_size == 4:
        eligibility = (
            (max_rows, True),
            (44, True),
            (45, False),
            (48, True),
            (49, False),
            (256, True),
            (257, False),
            (260, False),
        )
    else:
        eligibility = (
            (max_rows, True),
            (max_rows + 1, False),
            (40, True),
            (41, False),
            (64, True),
            (65, False),
            (72, False),
        )
    for count, eligible in eligibility:
        assert (
            state.can_all_reduce_routed_rmsnorm_sum(
                probe[: count * 8],
                probe_map[: count * 8],
                count,
                8,
                probe_weights[:count],
                probe_norm,
                1.0,
            )
            == eligible
        ), (world_size, count, eligible)

    state.all_reduce.producer_pull.ready_flags.fill_(-4)
    state.all_reduce.peers.ctx.device_barrier()
    # On TP8, multiples of 8 >= 24 take the routed two-shot; use 23 (> 16,
    # non-multiple of 8) to compile the PORTABLE_MATH one-shot binary first.
    oneshot_portable = max_rows if world_size == 4 else 23
    for rows in (16, oneshot_portable, 1, 17):
        torch.manual_seed(1300 + rows)
        values = torch.randn(rows * 8, 4096, device=device).bfloat16()
        routes = torch.empty_like(values)
        mapping = torch.empty(rows * 8, dtype=torch.int32, device=device)
        weights = torch.rand(rows, 8, device=device)
        weights /= weights.sum(-1, keepdim=True)
        norm = torch.randn(4096, device=device).bfloat16() * 0.1
        indices = torch.arange(rows * 8, dtype=torch.int32, device=device)

        def update(phase):
            owner = (indices + phase) % (world_size - 1 if phase == 3 else world_size)
            mapping.copy_(torch.where(owner == rank, indices, -1))
            routes.copy_(
                torch.where((owner == rank)[:, None], values * (phase + 1), torch.nan)
            )
            for value in raw_inputs:
                value.fill_((rank + 1) * (phase + 1) / 16)
                value[0] = -0.0

        def run():
            raw(0)
            if rank == 0:
                torch.cuda._sleep(20000)
            actual = state.all_reduce_routed_rmsnorm_sum(
                routes, mapping, rows, 8, weights, norm, 1e-5, 1.0
            ).clone()
            raw(1)
            if rows > 16:
                local = state.all_reduce.producer.data[: rows * 4096].view(rows, 4096)
                # The fused kernel keeps the two-launch routed sum's order; CDNA4
                # dispatches the one-launch sum, within one BF16 ULP of it.
                _launch_routed_input_scale_sum(
                    routes,
                    mapping,
                    row_stride=routes.stride(0),
                    route_weights=weights,
                    norm_weight=norm,
                    output=local,
                    num_tokens=rows,
                    topk=8,
                    eps=1e-5,
                    weight_offset=1.0,
                    block=4096,
                    single_pass=False,
                    enable_pdl=False,
                )
                expected = state.reduction.run(
                    local,
                    state.gather.output[: rows * 4096].view(rows, 4096),
                    rows * 4096,
                ).clone()
            else:
                iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum[(rows,)](
                    routes,
                    mapping,
                    weights,
                    norm,
                    state.all_reduce.producer.data,
                    state.gather.output,
                    state.all_reduce.producer_pull.ready_flags,
                    state.all_reduce.peers.addresses[:world_size],
                    rank=rank,
                    width=4096,
                    row_stride=routes.stride(0),
                    topk=8,
                    eps=1e-5,
                    weight_offset=1.0,
                    block=4096,
                    num_warps=8,
                )
                expected = state.gather.output[: rows * 4096].view(rows, 4096).clone()
            raw(2)
            return actual, expected

        update(0)
        if rows in (16, oneshot_portable):
            run()
        else:
            with assert_no_triton_compile(
                iris_fused_lamport_allreduce_routed_rmsnorm_sum
            ):
                run()
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual, expected = run()
        for phase in range(4):
            update(phase)
            if rank == phase % world_size:
                torch.cuda._sleep(20000)
            graph.replay()
            torch.cuda.synchronize()
            assert bool(torch.isfinite(actual).all())
            torch.testing.assert_close(
                actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
            )
            for output in raw_outputs:
                reference = torch.full_like(
                    output, (world_size * (world_size + 1) // 2) * (phase + 1) / 16
                )
                reference[0] = 0.0
                torch.testing.assert_close(output, reference, rtol=0, atol=0)
        dist.barrier()

    if world_size == 4:
        # Boundary fallbacks of the TP4 routed two-shot predicate:
        # - 260 rows exceeds the 256-row cap -> falls back to unfused path.
        # - routes.stride(0) % 8 != 0 -> rejected by can_all_reduce_routed_rmsnorm_sum.
        for bad_rows, stride in ((260, 4096), (48, 4097)):
            bad_routes = torch.empty(
                (bad_rows * 8, stride), dtype=torch.bfloat16, device=device
            )[:, :4096]
            bad_map = torch.zeros(bad_rows * 8, dtype=torch.int32, device=device)
            bad_w = torch.ones((bad_rows, 8), dtype=torch.float32, device=device)
            bad_norm = torch.ones(4096, dtype=torch.bfloat16, device=device)
            assert not state.can_all_reduce_routed_rmsnorm_sum(
                bad_routes, bad_map, bad_rows, 8, bad_w, bad_norm, 1.0
            )
            assert not state._routed_twoshot_serves(
                bad_rows, 8, 4096, 1.0, bad_routes.stride(0)
            )

        # Routes without a row dimension are refused, not read for their stride.
        assert not state.can_all_reduce_routed_rmsnorm_sum(
            torch.empty((), dtype=torch.bfloat16, device=device),
            torch.zeros(48 * 8, dtype=torch.int32, device=device),
            48,
            8,
            torch.ones((48, 8), dtype=torch.float32, device=device),
            torch.ones(4096, dtype=torch.bfloat16, device=device),
            1.0,
        )

        # Startup warmup_reduce_outputs() compiles both REDUCE_SCATTER_ONLY variants.
        state.warmup_reduce_outputs()

        # Regression: real TP4 decode layer order with exit_wait=False:
        # gather_owned_moe_inputs(exit_wait=False) ->
        # reduce_scatter_owned_routed_rmsnorm_sum(payload="bf16", exit_wait=False) ->
        # acquire_owned_post_expert_output(rows, 8192)
        # Must close the MoE packet and allow post-expert producer reuse at 192 & 256.
        for reg_rows in (192, 256):
            local_reg = reg_rows // world_size
            x_in = torch.randn((local_reg, 4096), dtype=torch.bfloat16, device=device)
            ids_in = torch.zeros((local_reg, 8), dtype=torch.int32, device=device)
            w_in = torch.full((local_reg, 8), 0.125, dtype=torch.float32, device=device)
            state.gather_owned_moe_inputs(
                x_in,
                ids_in,
                w_in,
                reg_rows,
                local_reg,
                exit_wait=False,
                packet_norm=None,
            )
            reg_routes = torch.randn(
                (reg_rows * 8, 4096), dtype=torch.bfloat16, device=device
            )
            reg_map = torch.arange(reg_rows * 8, dtype=torch.int32, device=device)
            reg_w = torch.full((reg_rows, 8), 0.125, dtype=torch.float32, device=device)
            reg_norm = torch.ones(4096, dtype=torch.bfloat16, device=device)
            with assert_no_triton_compile(
                iris_fused_lamport_twoshot_routed_rmsnorm_sum
            ):
                reduced_reg = state.reduce_scatter_owned_routed_rmsnorm_sum(
                    reg_routes,
                    reg_map,
                    reg_rows,
                    8,
                    reg_w,
                    reg_norm,
                    1e-5,
                    1.0,
                    payload="bf16",
                    exit_wait=False,
                )
            assert reduced_reg is not None and reduced_reg.shape == (local_reg, 4096)
            post_buf = state.acquire_owned_post_expert_output(reg_rows, 8192)
            assert post_buf.shape == (local_reg, 8192)
            torch.cuda.synchronize()
            dist.barrier()

        # TP4 fused Lamport two-shot all-reduce (44..256) and phase-1 owned
        # reduce-scatter (192..256) with CUDA-graph replay, sleep skew,
        # no-recompile check, and dynamic row-count switching.
        for idx, (rows, owned_rs) in enumerate(
            (
                (44, False),
                (48, False),
                (72, False),
                (168, False),
                (192, False),
                (192, True),
                (208, True),
                (240, True),
                (256, True),
            )
        ):
            torch.manual_seed(2300 + idx * 300 + rows)
            values = torch.randn(rows * 8, 4096, device=device).bfloat16()
            routes = torch.empty_like(values)
            mapping = torch.empty(rows * 8, dtype=torch.int32, device=device)
            weights = torch.rand(rows, 8, device=device)
            weights /= weights.sum(-1, keepdim=True)
            norm = torch.randn(4096, device=device).bfloat16() * 0.1
            indices = torch.arange(rows * 8, dtype=torch.int32, device=device)

            def update_ts(phase):
                owner = (indices + phase) % (
                    world_size - 1 if phase == 3 else world_size
                )
                mapping.copy_(torch.where(owner == rank, indices, -1))
                routes.copy_(
                    torch.where(
                        (owner == rank)[:, None], values * (phase + 1), torch.nan
                    )
                )

            def run_ts():
                if rank == 0:
                    torch.cuda._sleep(20000)
                if owned_rs:
                    actual = state.reduce_scatter_owned_routed_rmsnorm_sum(
                        routes,
                        mapping,
                        rows,
                        8,
                        weights,
                        norm,
                        1e-5,
                        1.0,
                        payload="bf16",
                        exit_wait=False,
                    ).clone()
                else:
                    actual = state.all_reduce_routed_rmsnorm_sum(
                        routes, mapping, rows, 8, weights, norm, 1e-5, 1.0
                    ).clone()
                local = state.all_reduce.producer.data[: rows * 4096].view(rows, 4096)
                _launch_routed_input_scale_sum(
                    routes,
                    mapping,
                    row_stride=routes.stride(0),
                    route_weights=weights,
                    norm_weight=norm,
                    output=local,
                    num_tokens=rows,
                    topk=8,
                    eps=1e-5,
                    weight_offset=1.0,
                    block=4096,
                    single_pass=False,
                    enable_pdl=False,
                )
                if owned_rs:
                    # The pull adds in rank order, the all-reduce in pairs.
                    expected = state.reduce_scatter_owned_rows(
                        local, payload="bf16", exit_wait=True
                    ).clone()
                else:
                    expected = state.reduction.run(
                        local,
                        state.gather.output[: rows * 4096].view(rows, 4096),
                        rows * 4096,
                    ).clone()
                return actual, expected

            update_ts(0)
            with assert_no_triton_compile(
                iris_fused_lamport_twoshot_routed_rmsnorm_sum
            ):
                run_ts()
            torch.cuda.synchronize()
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual, expected = run_ts()
            for phase in range(5):
                if phase == 4:
                    _set_routed_order_case(routes, mapping, weights, norm, rank)
                else:
                    update_ts(phase)
                if rank == phase % world_size:
                    torch.cuda._sleep(20000)
                graph.replay()
                torch.cuda.synchronize()
                if phase == 4:
                    assert bool((actual == (1.0 if owned_rs else 1.0078125)).all())
                assert bool(torch.isfinite(actual).all())
                torch.testing.assert_close(
                    actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
                )
            dist.barrier()

    if world_size == 8:
        # TP8 EP8 routed two-shot (24..64 rows, exact rank 0..7 FP32 sum) with
        # boundary fallbacks (72 rows > 64 cap, unaligned stride), warmup
        # no-recompile guard, sleep skew, directed cancellation check, and
        # CUDA-graph replay.
        assert state.routed_twoshot_max_rows == 64
        for bad_rows, stride in ((72, 4096), (40, 4097)):
            bad_routes = torch.empty(
                (bad_rows * 8, stride), dtype=torch.bfloat16, device=device
            )[:, :4096]
            bad_map = torch.zeros(bad_rows * 8, dtype=torch.int32, device=device)
            bad_w = torch.ones((bad_rows, 8), dtype=torch.float32, device=device)
            bad_norm = torch.ones(4096, dtype=torch.bfloat16, device=device)
            assert not state._routed_twoshot_serves(
                bad_rows, 8, 4096, 1.0, bad_routes.stride(0)
            )
            assert not state.can_all_reduce_routed_rmsnorm_sum(
                bad_routes, bad_map, bad_rows, 8, bad_w, bad_norm, 1.0
            )

        from tokenspeed_kernel.ops.moe import (
            routed_input_scale_rmsnorm_sum_gathered,
        )

        state.warmup_reduce_outputs()
        max_shard_rows = state.routed_twoshot_max_rows // world_size
        for idx, rows in enumerate((24, 32, 40, 48, 56, 64)):
            torch.manual_seed(3300 + idx * 300 + rows)
            values = torch.randn(rows * 8, 4096, device=device).bfloat16()
            routes = torch.empty_like(values)
            mapping = torch.empty(rows * 8, dtype=torch.int32, device=device)
            weights = torch.rand(rows, 8, device=device)
            weights /= weights.sum(-1, keepdim=True)
            norm = torch.randn(4096, device=device).bfloat16() * 0.1
            indices = torch.arange(rows * 8, dtype=torch.int32, device=device)
            epoch_step = torch.zeros(
                (world_size, max_shard_rows), dtype=torch.int32, device=device
            )
            epoch_step[:, : rows // world_size] = 1
            epoch_step = epoch_step.reshape(-1)

            def update_tp8(phase):
                owner = (indices + phase) % (
                    world_size - 1 if phase == 3 else world_size
                )
                mapping.copy_(torch.where(owner == rank, indices, -1))
                routes.copy_(
                    torch.where(
                        (owner == rank)[:, None], values * (phase + 1), torch.nan
                    )
                )

            def run_tp8():
                if rank == 0:
                    torch.cuda._sleep(20000)
                actual = state.all_reduce_routed_rmsnorm_sum(
                    routes, mapping, rows, 8, weights, norm, 1e-5, 1.0
                ).clone()
                local = state.all_reduce.producer.data[: rows * 4096].view(rows, 4096)
                # The path this launch replaces in models/muse_spark.py.
                routed_input_scale_rmsnorm_sum_gathered(
                    routes,
                    mapping,
                    rows,
                    8,
                    weights,
                    norm,
                    1e-5,
                    1.0,
                    False,
                    local,
                    None,
                )
                expected = state.reduction.run(
                    local,
                    state.gather.output[: rows * 4096].view(rows, 4096),
                    rows * 4096,
                ).clone()
                return actual, expected

            # Verify on the eager call that every width (including 24 and 32
            # rows) advances routed_twoshot_epochs on active slots only and
            # leaves the one-shot mailbox epochs untouched.
            update_tp8(0)
            before_ts = state.routed_twoshot_epochs.clone()
            before_os = state.reduction.lamport_epochs.clone()
            with assert_no_triton_compile(
                iris_fused_lamport_twoshot_routed_rmsnorm_sum
            ):
                state.all_reduce_routed_rmsnorm_sum(
                    routes, mapping, rows, 8, weights, norm, 1e-5, 1.0
                )
            torch.cuda.synchronize()
            assert torch.equal(
                state.routed_twoshot_epochs, (before_ts + epoch_step) % 3
            )
            assert torch.equal(state.reduction.lamport_epochs, before_os)
            run_tp8()
            torch.cuda.synchronize()
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual, expected = run_tp8()
            for phase in range(5):
                if phase == 4:
                    _set_routed_order_case(routes, mapping, weights, norm, rank)
                else:
                    update_tp8(phase)
                if rank == phase % world_size:
                    torch.cuda._sleep(20000)
                before_ts = state.routed_twoshot_epochs.clone()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(
                    state.routed_twoshot_epochs, (before_ts + epoch_step) % 3
                )
                if phase == 4:
                    assert bool((actual == 1.0).all())
                assert bool(torch.isfinite(actual).all())
                torch.testing.assert_close(
                    actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
                )
            dist.barrier()


def _muse_routed_twoshot_warmup_worker(
    rank, world_size, device, *, max_rows, other_heap_bytes, owned_rows
):
    """warmup_reduce_outputs() compiles the TP4 routed two-shot as serving launches
    it: on a state too small for owned rows, and with the shared Iris heap past
    2 GiB, where Triton keys the kernel's outputs differently."""
    from tokenspeed_kernel.ops.communication._iris.muse_spark.routed_moe import (
        iris_fused_lamport_twoshot_routed_rmsnorm_sum as twoshot,
    )
    from tokenspeed_kernel.ops.communication.iris import reserve_iris_heap
    from utils import assert_no_triton_compile, recorded_triton_launches

    if other_heap_bytes:
        reserve_iris_heap("other_collectives", other_heap_bytes)
    state = _muse_state(rank, device, max_rows, True)
    scratch = state.all_reduce.producer_pull.scratch
    assert (scratch.untyped_storage().nbytes() > 2**31 - 1) == bool(other_heap_bytes)
    assert state.can_use_owned_rows(192) == (owned_rows is not None)
    assert state.routed_twoshot_max_rows == 256
    state.warmup_reduce_outputs()
    norm_weight = torch.ones(4096, dtype=torch.bfloat16, device=device)

    def inputs(rows):
        return (
            torch.randn((rows * 8, 4096), dtype=torch.bfloat16, device=device),
            torch.arange(rows * 8, dtype=torch.int32, device=device),
            rows,
            8,
            torch.full((rows, 8), 0.125, dtype=torch.float32, device=device),
            norm_weight,
            1e-5,
            1.0,
        )

    def check(launch, rows, output_rows):
        args = inputs(rows)
        with assert_no_triton_compile(twoshot), recorded_triton_launches() as launched:
            output = launch(*args)
        assert launched == [twoshot.fn.__name__]
        assert output.shape == (output_rows, 4096)
        torch.cuda.synchronize()
        dist.barrier()

    check(state.all_reduce_routed_rmsnorm_sum, 48, 48)
    if owned_rows is not None:
        check(
            partial(
                state.reduce_scatter_owned_routed_rmsnorm_sum,
                payload="bf16",
                exit_wait=True,
            ),
            owned_rows,
            owned_rows // world_size,
        )


def _muse_moetail_reference(
    x, weight, stream, post, alpha, beta, pre, *, write_fp8=False
):
    from tokenspeed_kernel.ops.residual import post_norm_residual_pre_norm_bf16_fp8
    from tokenspeed_kernel.ops.residual._triton.gated_boundary import (
        _launch_post_norm_residual_pre_norm,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.decode_gemv import (
        gluon_rowcta_bf16_gemv_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (
        launch_gluon_mm_a16w16_decode_gfx950,
    )

    # The replicated projection (single-row GEMVs up to 8 rows, the decode
    # GEMM beyond), then the unfused boundary.
    branch = x.new_empty((x.shape[0], weight.shape[0]))
    if x.shape[0] > 8:
        counters = torch.zeros(1, dtype=torch.int32, device=x.device)
        launch_gluon_mm_a16w16_decode_gfx950(
            x, weight, torch.bfloat16, counters=counters, out=branch
        )
    else:
        for row in range(x.shape[0]):
            gluon_rowcta_bf16_gemv_gfx950(
                x[row : row + 1], weight, branch[row : row + 1]
            )
    if write_fp8:
        out_stream, pre_bf16, fp8_pair = post_norm_residual_pre_norm_bf16_fp8(
            stream,
            branch,
            post,
            1e-5,
            1.0,
            alpha,
            beta,
            pre,
            1e-6,
            1.0,
            False,
            None,
            1,
        )
        return out_stream, pre_bf16, fp8_pair
    out_stream, _, pre_bf16 = _launch_post_norm_residual_pre_norm(
        stream,
        branch,
        post,
        1e-5,
        1.0,
        alpha,
        beta,
        pre,
        1e-6,
        1.0,
        False,
        None,
        1,
        return_pre_fp32=False,
        pre_bf16_out=None,
    )
    return out_stream, pre_bf16, None


def _muse_moetail_shared_heap_worker(rank, world_size, device):
    """With the shared Iris heap past 2 GiB, which the mailbox arguments live in,
    warmup_moetail_boundary() compiles all that serving launches at 9 to 64
    rows, with and without a next norm. The projection gives the same outputs
    for the gathered routes (EP8) and an ordinary tensor (EP1)."""
    from tokenspeed_kernel.ops.communication.iris import reserve_iris_heap
    from utils import assert_no_triton_compile

    reserve_iris_heap("other_collectives", 2 << 30)
    state = _muse_state(rank, device, 64, True)
    assert state.reduction.lamport_region.untyped_storage().nbytes() > 2**31 - 1
    gathered = state.gather.output
    generator = torch.Generator(device=device).manual_seed(2611)
    weight = torch.randn(8192, 4096, device=device, generator=generator).bfloat16() / 64
    post, pre = (
        (torch.randn(8192, device=device, generator=generator) * 0.1).bfloat16()
        for _ in range(2)
    )
    beta = torch.sigmoid(torch.randn(8192, device=device, generator=generator))
    alpha = torch.sqrt(1 - beta.square())
    state.warmup_moetail_boundary(post, pre, 1e-5, 1.0, 1e-6, 1.0)
    dist.barrier()
    for rows in (9, 16, 24, 32, 33, 48, 64):
        ordinary = torch.randn(rows, 4096, device=device, generator=generator)
        ordinary = ordinary.bfloat16()
        view = gathered[: rows * 4096].view(rows, 4096)
        view.copy_(ordinary)
        stream = torch.randn(rows, 8192, device=device, generator=generator)
        # The last layer has no next input norm, and any epsilon and offset it
        # passes along must not select another binary.
        for next_norm, eps, offset in ((pre, 1e-6, 1.0), (None, 1e-6, 1.0)):
            outputs = []
            # Any Triton or Gluon kernel: the gather, the projection GEMMs.
            with assert_no_triton_compile():
                for x in (view, ordinary):
                    outputs.append(
                        state.gemv_all_gather_boundary(
                            x,
                            weight,
                            stream,
                            post,
                            alpha,
                            beta,
                            next_norm,
                            1e-5,
                            1.0,
                            eps,
                            offset,
                            write_fp8=False,
                        )
                    )
            for got, want in zip(*outputs, strict=True):
                assert (got is None) == (want is None)
                assert got is None or torch.equal(got, want)
        torch.cuda.synchronize()
        dist.barrier()


def _muse_moetail_worker(rank, world_size, device):
    """The fused tail matches the replicated projection plus the boundary.

    Up to 8 rows the senders project (column GEMV) and match per-row
    single-row GEMVs; 9-32 rows take a column-shard decode GEMM first and match
    the replicated decode GEMM. Past 32 rows each rank projects its column shard
    first: TP8 up to 64 rows via ``gemm.mm``, TP4 up to 152 rows via the skinny
    GEMM's split-K partials, which the senders sum. TP4 also writes the FP8 rows
    past 32 rows. Row counts cover every TP8 power-of-two bucket and odd counts.
    Two layers alternate weights and next norms, one rank lags, row counts
    interleave in one graph, and the stage counters start at the last stage so
    eager calls and replays wrap them.
    """
    state = _muse_state(rank, device, 64 if world_size == 8 else 40, True)
    reduction = state.reduction
    reduction.lamport_epochs.fill_(2)
    generator = torch.Generator(device=device).manual_seed(2610)
    weights = [
        torch.randn(8192, 4096, device=device, generator=generator).bfloat16() / 64
        for _ in range(2)
    ]
    # A zero row yields an exact zero, which travels as data, not as empty.
    weights[0][5] = 0
    post = (torch.randn(8192, device=device, generator=generator) * 0.1).bfloat16()
    pres = [
        (torch.randn(8192, device=device, generator=generator) * 0.1).bfloat16(),
        None,
    ]
    beta = torch.sigmoid(torch.randn(8192, device=device, generator=generator))
    alpha = torch.sqrt(1 - beta.square())
    counts = (
        (1, 2, 3, 4, 5, 8, 9, 13, 16, 17, 24, 32, 33, 40, 48, 56, 64)
        if world_size == 8
        else (1, 2, 4, 8, 9, 16, 32, 33, 40, 48, 64, 80, 96, 128, 136, 144, 152)
    )
    over = 65 if world_size == 8 else 153
    assert not state.can_gemv_all_gather_boundary(
        over,
        weights[0],
        torch.empty((over, 8192), device=device),
        post,
        alpha,
        beta,
        pres[0],
    )
    xs = {
        rows: [
            torch.empty(rows, 4096, dtype=torch.bfloat16, device=device)
            for _ in range(2)
        ]
        for rows in counts
    }
    streams = {
        rows: [torch.empty(rows, 8192, device=device) for _ in range(2)]
        for rows in counts
    }

    def update(phase):
        g = torch.Generator(device=device).manual_seed(2700 + phase)
        for rows in counts:
            for x, stream in zip(xs[rows], streams[rows]):
                # Negative inputs make the zero row's products negative zeros.
                x.copy_(-torch.rand(rows, 4096, device=device, generator=g).bfloat16())
                stream.copy_(torch.randn(rows, 8192, device=device, generator=g))

    def step(rows):
        outputs = []
        for layer in range(2):
            assert state.can_gemv_all_gather_boundary(
                rows,
                weights[layer],
                streams[rows][layer],
                post,
                alpha,
                beta,
                pres[layer],
            )
            if rank == layer:
                torch.cuda._sleep(20000)
            pre_eps = 1e-6 if pres[layer] is not None else 0.0
            pre_off = 1.0 if pres[layer] is not None else 0.0
            write_fp8 = world_size == 4 and rows > 32 and pres[layer] is not None
            outputs.append(
                state.gemv_all_gather_boundary(
                    xs[rows][layer],
                    weights[layer],
                    streams[rows][layer],
                    post,
                    alpha,
                    beta,
                    pres[layer],
                    1e-5,
                    1.0,
                    pre_eps,
                    pre_off,
                    step=None,
                    entry=None,
                    write_fp8=write_fp8,
                )
            )
        return outputs

    from tokenspeed_kernel.ops.gemm import mm
    from tokenspeed_kernel.ops.residual.gated_boundary import (
        post_norm_residual_pre_norm_bf16,
    )

    local_w = 8192 // world_size

    def check(rows, outputs):
        from tokenspeed_kernel.ops.residual import (
            post_norm_residual_pre_norm_bf16_fp8,
        )
        from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.skinny import (
            launch_gluon_mm_a16w16_skinny_parts_gfx950,
        )

        def column_shard(x, weight):
            # The shard's product: the partials summed in split order in FP32.
            partials, split_k = launch_gluon_mm_a16w16_skinny_parts_gfx950(x, weight)
            total = partials[0, : x.shape[0]].clone()
            for split in range(1, split_k):
                total += partials[split, : x.shape[0]]
            torch.testing.assert_close(
                total.double(),
                x.double() @ weight.double().T,
                atol=1e-5,
                rtol=1e-5,
            )
            return total.bfloat16()

        for layer, (out_stream, pre_bf16, pre_fp8_pair) in enumerate(outputs):
            write_fp8 = world_size == 4 and rows > 32 and pres[layer] is not None
            if rows <= 32:
                expected = _muse_moetail_reference(
                    xs[rows][layer],
                    weights[layer],
                    streams[rows][layer],
                    post,
                    alpha,
                    beta,
                    pres[layer],
                    write_fp8=write_fp8,
                )
                assert torch.equal(out_stream, expected[0])
                assert (pre_bf16 is None) == (expected[1] is None)
                if pre_bf16 is not None:
                    assert torch.equal(pre_bf16, expected[1])
                    if write_fp8:
                        assert pre_fp8_pair is not None and expected[2] is not None
                        assert torch.equal(
                            pre_fp8_pair[0].view(torch.uint8),
                            expected[2][0].view(torch.uint8),
                        )
                        assert torch.equal(pre_fp8_pair[1], expected[2][1])
                    else:
                        assert pre_fp8_pair is None
            elif world_size == 8:
                branch_ref = torch.cat(
                    [
                        mm(
                            xs[rows][layer],
                            weights[layer][p * local_w : (p + 1) * local_w],
                        )
                        for p in range(world_size)
                    ],
                    dim=-1,
                )
                ref_s, ref_b = post_norm_residual_pre_norm_bf16(
                    streams[rows][layer],
                    branch_ref,
                    post,
                    1e-5,
                    1.0,
                    alpha,
                    beta,
                    pres[layer],
                    1e-6 if pres[layer] is not None else 0.0,
                    1.0 if pres[layer] is not None else 0.0,
                    False,
                    None,
                    1,
                )
                full_branch = mm(xs[rows][layer], weights[layer])
                full_s, full_b = post_norm_residual_pre_norm_bf16(
                    streams[rows][layer],
                    full_branch,
                    post,
                    1e-5,
                    1.0,
                    alpha,
                    beta,
                    pres[layer],
                    1e-6 if pres[layer] is not None else 0.0,
                    1.0 if pres[layer] is not None else 0.0,
                    False,
                    None,
                    1,
                )
                torch.testing.assert_close(out_stream, full_s, rtol=1e-2, atol=2e-2)
                if pre_bf16 is not None:
                    torch.testing.assert_close(pre_bf16, full_b, rtol=2e-2, atol=5e-2)
                assert pre_fp8_pair is None
                assert torch.equal(out_stream, ref_s)
                assert (pre_bf16 is None) == (pres[layer] is None)
                if pre_bf16 is not None:
                    assert torch.equal(pre_bf16, ref_b)
            else:
                branch_ref = torch.cat(
                    [
                        column_shard(
                            xs[rows][layer],
                            weights[layer][p * local_w : (p + 1) * local_w],
                        )
                        for p in range(world_size)
                    ],
                    dim=-1,
                )
                if write_fp8:
                    ref_s, ref_b, (ref_fp8, ref_sc) = (
                        post_norm_residual_pre_norm_bf16_fp8(
                            streams[rows][layer],
                            branch_ref,
                            post,
                            1e-5,
                            1.0,
                            alpha,
                            beta,
                            pres[layer],
                            1e-6,
                            1.0,
                            False,
                            None,
                            1,
                        )
                    )
                    assert pre_fp8_pair is not None
                    assert torch.equal(out_stream, ref_s)
                    assert torch.equal(pre_bf16, ref_b)
                    assert torch.equal(
                        pre_fp8_pair[0].view(torch.uint8), ref_fp8.view(torch.uint8)
                    )
                    assert torch.equal(pre_fp8_pair[1], ref_sc)
                else:
                    ref_s, ref_b = post_norm_residual_pre_norm_bf16(
                        streams[rows][layer],
                        branch_ref,
                        post,
                        1e-5,
                        1.0,
                        alpha,
                        beta,
                        pres[layer],
                        0.0 if pres[layer] is None else 1e-6,
                        0.0 if pres[layer] is None else 1.0,
                        False,
                        None,
                        1,
                    )
                    assert pre_fp8_pair is None
                    assert torch.equal(out_stream, ref_s)
                    assert (pre_bf16 is None) == (ref_b is None)
                    if pre_bf16 is not None:
                        assert torch.equal(pre_bf16, ref_b)

    from utils import assert_no_triton_compile

    # Mirror production startup: attention boundary has post_weight=None, while
    # warmup_moetail_boundary warms the MLP boundary (intermediate and last-layer
    # forms) and the column-shard projections.
    state.warmup_symmetric_boundary(None, pres[0], 1e-5, 1.0, 1e-6, 1.0)
    state.warmup_moetail_boundary(post, pres[0], 1e-5, 1.0, 1e-6, 1.0)
    dist.barrier()

    if world_size == 8:
        # The warmup compiles no FP8 form at TP8, so a caller must not get one.
        assert not state.gemv_all_gather_boundary_writes_fp8(64)
        with pytest.raises(ValueError, match="FP8 rows need the skinny GEMM"):
            state.gemv_all_gather_boundary(
                xs[64][0],
                weights[0],
                streams[64][0],
                post,
                alpha,
                beta,
                pres[0],
                1e-5,
                1.0,
                1e-6,
                1.0,
                write_fp8=True,
            )
    else:
        assert [
            rows for rows in counts if state.gemv_all_gather_boundary_writes_fp8(rows)
        ] == [rows for rows in counts if rows > 32]
        # A mailbox of 40 rows cannot hold the partials senders' 64-row block.
        capacity = reduction.lamport_capacity
        reduction.lamport_capacity = 40 * 2048
        assert not state.gemv_all_gather_boundary_writes_fp8(40)
        reduction.lamport_capacity = 64 * 2048
        assert state.gemv_all_gather_boundary_writes_fp8(40)
        # A mailbox of one full row holds the sender blocks up to four rows, and
        # the warmup must not compile the larger ones.
        reduction.lamport_capacity = 8192
        state.warmup_moetail_boundary(post, pres[0], 1e-5, 1.0, 1e-6, 1.0)
        reduction.lamport_capacity = capacity

    # Production-equivalent first eager calls across all column-shard widths
    # must trigger zero Triton/Gluon compilations across gather and GEMMs.
    tiles = torch.arange(reduction.lamport_epochs.numel(), device=device)
    for phase in range(4):
        update(phase)
        for rows in counts:
            advanced = (tiles < rows * 8192 // world_size // 512).int() * 2
            before = reduction.lamport_epochs.clone()
            if phase == 0:
                with assert_no_triton_compile():
                    outputs = step(rows)
            else:
                outputs = step(rows)
            check(rows, outputs)
            torch.cuda.synchronize()
            assert torch.equal(reduction.lamport_epochs, (before + advanced) % 3)
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = {rows: step(rows) for rows in counts}
    for phase in range(4, 8):
        update(phase)
        graph.replay()
        for rows in counts:
            check(rows, outputs[rows])
    torch.cuda.synchronize()
    dist.barrier()
    if world_size == 8:
        _check_muse_monokernel_boundaries(
            state, rank, weights, streams, xs, post, alpha, beta, pres[0]
        )
        torch.cuda.synchronize()
        dist.barrier()
    assert bool((reduction.lamport_region.view(torch.int32) == -(2**31)).all())
    epochs = [torch.empty_like(reduction.lamport_epochs) for _ in range(world_size)]
    dist.all_gather(epochs, reduction.lamport_epochs)
    assert all(torch.equal(e, reduction.lamport_epochs) for e in epochs)


def _check_muse_monokernel_boundaries(
    state, rank, weights, streams, xs, post, alpha, beta, gain
):
    """Compare both graph handoffs with the original individual operations."""
    from tokenspeed_kernel.ops.communication._iris.muse_spark.moetail import (
        iris_columns_lamport_allgather_muse_moetail,
        iris_fused_gemv_lamport_allgather_muse_moetail,
    )
    from tokenspeed_kernel.ops.layernorm import affine_rmsnorm
    from utils import assert_no_triton_compile

    device = post.device
    counter = torch.tensor([17, 2718], dtype=torch.int32, device=device)
    ends = torch.tensor([96000, 380000], dtype=torch.int32, device=device)

    def run(rows, requests):
        args = (xs[rows][0], weights[0], streams[rows][0], post, alpha, beta)
        owned = torch.empty(rows, 1024, dtype=torch.float32, device=device)
        lengths = ends.new_empty(rows)
        entry = (owned, ends[:requests], lengths, rows // requests)
        regular, next_input, _ = state.gemv_all_gather_boundary(
            *args, gain, 1e-8, 1.0, 1e-5, 1.0, write_fp8=False, step=None, entry=None
        )
        first, actual_input, _ = state.gemv_all_gather_boundary(
            *args, gain, 1e-8, 1.0, 1e-5, 1.0, write_fp8=False, step=None, entry=entry
        )
        last, head, _ = state.gemv_all_gather_boundary(
            *args, gain, 1e-8, 1.0, 1e-5, 0.0, write_fp8=False, step=counter, entry=None
        )
        return regular, next_input, first, actual_input, last, head, owned, lengths

    def check(rows, requests, result, expected_step):
        regular, next_input, first, actual_input, last, head, owned, lengths = result
        expected = affine_rmsnorm(regular, gain, 1e-5, 0.0, torch.bfloat16)
        assert torch.equal(expected.view(torch.int16), head.view(torch.int16))
        assert torch.equal(first.view(torch.int32), regular.view(torch.int32))
        assert torch.equal(last.view(torch.int32), regular.view(torch.int32))
        assert torch.equal(actual_input.view(torch.int16), next_input.view(torch.int16))
        assert torch.equal(owned, regular[:, rank * 1024 : (rank + 1) * 1024])
        chain = rows // requests
        offsets = torch.arange(1 - chain, 1, device=device, dtype=torch.int32)
        assert torch.equal(
            lengths.view(requests, chain), ends[:requests, None] + offsets
        )
        assert counter.tolist() == [expected_step, 2718]

    n = 17
    for rows in (8, 16):
        n += 1
        check(rows, 2, run(rows, 2), n)
    with assert_no_triton_compile(
        iris_fused_gemv_lamport_allgather_muse_moetail,
        iris_columns_lamport_allgather_muse_moetail,
    ):
        n += 1
        check(8, 1, run(8, 1), n)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        results = [run(8, 1), run(16, 2)]
    for phase in range(12):
        ends.add_(phase + 1)
        for rows in (8, 16):
            streams[rows][0].mul_(-1.125).add_(phase * 0.125)
        graph.replay()
        n += 2
        for requests, result in enumerate(results, 1):
            check(8 * requests, requests, result, n)


def _muse_sliding_attention_tail_worker(rank, world_size, device, first_epoch):
    """The fused sliding attention tail matches the four separate kernels.

    Today: sliding split attention, the gated per-head norm, the o_proj GEMV
    into the producer buffer and the attention boundary. The tail differs only
    in reduction orders (GEMV, per-head and per-chunk sums, the norm-sum
    expansion), so it agrees within rounding while ranks agree bit for bit.
    Row counts alternate 8 -> 16 -> 8 -> 16 eagerly and under graph replay
    with fresh inputs, one rank lags, and both post-norm forms run; afterwards
    the next launch's mailboxes are empty. The epoch words start at
    first_epoch; 2**31 - 2 runs the launches across the signed 32-bit limit.
    """
    from tokenspeed_kernel.ops.communication._iris.muse_spark.attntail import (
        _SLIDING_TAIL_EPOCH_PERIOD,
    )
    from tokenspeed_kernel.ops.gemm import mv
    from tokenspeed_kernel.ops.layernorm.fused_norm import (
        weightless_rmsnorm_gated_sigmoid,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha.decode import (
        launch_gluon_mha_decode_gfx950,
    )

    state = _muse_state(rank, device, 16, True)
    if world_size != 8:
        assert state.attntail_region is None
        return
    state.attntail_epochs.fill_(first_epoch)
    generator = torch.Generator(device=device).manual_seed(4100 + rank)
    shared = torch.Generator(device=device).manual_seed(4200)
    # 4104 cached tokens per request: a 2048-key window over 33 pages of 64.
    context, window, page = 4104, 2047, 64
    pages = context // page + 1
    k_cache = (
        torch.randn(2 * pages + 8, page, 2, 64, device=device, generator=generator) / 2
    ).to(torch.float8_e4m3fn)
    v_cache = torch.randn_like(k_cache, dtype=torch.float32).to(torch.float8_e4m3fn)
    page_table = (
        torch.randperm(2 * pages + 8, device=device, generator=generator)[: 2 * pages]
        .view(2, pages)
        .to(torch.int32)
    )
    seqlens = torch.full((2,), context, dtype=torch.int32, device=device)
    weight = torch.randn(8192, 1024, device=device, generator=generator).bfloat16() / 32
    pre = (torch.randn(8192, device=device, generator=shared) * 0.1).bfloat16()
    post = (torch.randn(8192, device=device, generator=shared) * 0.1).bfloat16()
    beta = torch.sigmoid(torch.randn(8192, device=device, generator=shared))
    alpha = torch.sqrt(1 - beta.square())
    q = torch.empty(16, 16, 64, dtype=torch.float8_e4m3fn, device=device)
    qkvg = torch.empty(16, 2304, dtype=torch.bfloat16, device=device)
    stream = torch.empty(16, 8192, device=device)

    # Plain decode (one row per request) declines; 8 verify rows per request serve.
    for rows in (8, 16):
        for requests, served in ((rows, False), (rows // 8, True)):
            assert (
                state.can_sliding_attention_boundary(
                    rows,
                    requests,
                    k_cache,
                    context,
                    window,
                    0.125,
                    weight,
                    stream[:rows],
                )
                is served
            )

    def update(phase):
        g = torch.Generator(device=device).manual_seed(4300 + 8 * phase + rank)
        q.copy_((torch.randn(16, 16, 64, device=device, generator=g) / 3).to(q.dtype))
        qkvg.copy_(torch.randn(16, 2304, device=device, generator=g).bfloat16())
        # The residual is replicated across ranks.
        h = torch.Generator(device=device).manual_seed(4400 + phase)
        stream.copy_(torch.randn(16, 8192, device=device, generator=h))

    def tail(rows, post_weight, lag):
        if lag:
            torch.cuda._sleep(20000)
        return state.sliding_attention_boundary(
            q[:rows],
            k_cache,
            v_cache,
            page_table[: rows // 8],
            seqlens[: rows // 8],
            context,
            window,
            0.125,
            qkvg[:rows, 1280:],
            weight,
            stream[:rows],
            post_weight,
            alpha,
            beta,
            pre,
            1e-6,
            1e-6,
            1.0,
            1e-6,
            1.0,
        )

    def today(rows, post_weight):
        attended = launch_gluon_mha_decode_gfx950(
            q[:rows],
            k_cache,
            v_cache,
            page_table[: rows // 8],
            seqlens[: rows // 8],
            context,
            max_seqlen_q=8,
            window_left=window,
            softmax_scale=0.125,
        )
        normed = weightless_rmsnorm_gated_sigmoid(
            attended.view(rows, 1024), qkvg[:rows, 1280:], 16, 64, 1e-6, False
        )
        branch = state.all_reduce.producer.acquire(((rows, 8192),))[0]
        mv(normed, weight, out=branch)
        return state.all_reduce_symmetric_boundary(
            branch, stream[:rows], post_weight, alpha, beta, pre, 1e-6, 1.0, 1e-6, 1.0
        )

    def check(rows, got, post_weight):
        expected = today(rows, post_weight)
        for a, b in zip(got, expected, strict=True):
            a, b = a.float(), b.float()
            # Measured relative RMS 5e-5 to 1e-4 (reduction order only).
            assert (a - b).pow(2).mean().sqrt() < 1e-3 * b.pow(2).mean().sqrt()
            copies = [torch.empty_like(a) for _ in range(world_size)]
            dist.all_gather(copies, a)
            assert all(torch.equal(c, copies[0]) for c in copies)

    order = (8, 16, 8, 16)
    for phase in range(2):
        update(phase)
        for step, rows in enumerate(order):
            post_weight = post if step % 2 else None
            check(rows, tail(rows, post_weight, rank == step), post_weight)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [tail(rows, None, False) for rows in order]
    for phase in range(2, 4):
        update(phase)
        graph.replay()
        for rows, got in zip(order, outputs):
            check(rows, got, None)
    torch.cuda.synchronize()
    dist.barrier()
    # The next launch's stage is empty everywhere (cleared at an entry two
    # launches back and unused since), and every attention-buffer word is re-armed.
    # Eight eager launches and eight replayed ones advanced every epoch word.
    period = _SLIDING_TAIL_EPOCH_PERIOD.value
    epochs = state.attntail_epochs
    assert bool((epochs == (first_epoch + 16) % period).all())
    stage = int(epochs[0]) % 3
    assert bool((state.attntail_region[stage].view(torch.int32) == -(2**31)).all())
    assert bool((state.attention_buffer == -2147450880).all())


def _muse_decode_step_lamport_worker(rank, world_size, device):
    """Interleave every Lamport user of one decode layer under graph replay.

    The routed-normalization, gather-norm-MXFP4, post-expert tail and
    generic one-shot BF16 reductions share one sentinel mailbox and its
    per-512-element stage counters while covering different tile prefixes, so
    the counters diverge per tile. TP8's generic two-shot (route payloads from
    two tokens) and the attention tail keep their own mailboxes but run in the
    same step.
    """
    from tokenspeed_kernel.ops.communication._iris.muse_spark.routed_moe import (
        iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum,
    )
    from tokenspeed_kernel.ops.quantization import rmsnorm_mxfp4_quant

    state = _muse_state(rank, device, 32, True)
    width, local_width, layers = 4096, 4096 // world_size, 2
    torch.manual_seed(1700)
    pre = torch.randn(8192, device=device).bfloat16()
    beta = torch.sigmoid(torch.randn(8192, device=device))
    alpha = torch.sqrt(1 - beta.square())
    gather_weight = (torch.randn(width, device=device) * 0.1).bfloat16()
    norm = (torch.randn(width, device=device) * 0.1).bfloat16()
    # The post-expert tail projects the routed rows and gathers 8192 columns.
    tail_weight = (torch.randn(8192, width, device=device) / 64).bfloat16()
    tail_post = (torch.randn(8192, device=device) * 0.1).bfloat16()
    # Start every tile at the last stage so the first replays wrap the counters.
    reduction = state.reduction
    reduction.lamport_epochs.fill_(2)
    if reduction.lamport_two_shot_epochs is not None:
        reduction.lamport_two_shot_epochs.fill_(2)
    two_shot_tile = world_size * reduction.LAMPORT_TWO_SHOT_TILE

    def two_shot_programs(count):
        """Programs of the generic reduction's two-shot launch, or zero."""
        selected = (
            reduction.lamport_two_shot_min_numel
            <= count
            <= reduction.lamport_two_shot_max_numel
            and count % two_shot_tile == 0
        )
        return count // two_shot_tile if selected else 0

    # Eight rows (the post-expert tail's largest bucket) are out of reach here:
    # the routed one-shot Lamport that feeds the tail would need 8 * 8 * 4096
    # elements per slot, beyond lamport_max_numel (43 * 4096). The moetail
    # worker covers eight rows on its own.
    for rows in (1, 3, 4, 5):
        assert rows * 8 * width <= state.reduction.lamport_max_numel
        torch.manual_seed(1800 + rows)
        attn_base = torch.randn(rows, 8192, device=device)
        attn_inputs = [
            torch.empty(rows, 8192, dtype=torch.bfloat16, device=device)
            for _ in range(layers)
        ]
        attn_streams = [torch.randn(rows, 8192, device=device) for _ in range(layers)]
        gather_full = torch.randn(rows, width, device=device)
        gather_locals = [
            torch.empty(rows, local_width, dtype=torch.bfloat16, device=device)
            for _ in range(layers)
        ]
        route_values = torch.randn(rows * 8, width, device=device).bfloat16()
        routes = torch.empty_like(route_values)
        mapping = torch.empty(rows * 8, dtype=torch.int32, device=device)
        route_weights = torch.rand(rows, 8, device=device)
        route_weights /= route_weights.sum(-1, keepdim=True)
        indices = torch.arange(rows * 8, dtype=torch.int32, device=device)
        # EP1's raw-route reduction plus a short one touching only three tiles.
        raw_inputs = [
            torch.empty(count, dtype=torch.bfloat16, device=device)
            for count in (rows * 8 * width, 3 * 512)
        ]

        def contribution(layer, peer, phase):
            return (attn_base + (peer + 1) * (phase + 1) / 8 + layer).bfloat16()

        def gather_rows(layer, phase):
            full = (gather_full * (phase + 1) + layer).bfloat16()
            # Negative zero is exchanged as zero; the empty marker stays unique.
            full[:, ::7] = -0.0
            return full

        def update(phase):
            for layer in range(layers):
                attn_inputs[layer].copy_(contribution(layer, rank, phase))
                gather_locals[layer].copy_(
                    gather_rows(layer, phase)[
                        :, rank * local_width : (rank + 1) * local_width
                    ]
                )
            owner = (indices + phase) % world_size
            mapping.copy_(torch.where(owner == rank, indices, -1))
            routes.copy_(
                torch.where(
                    (owner == rank)[:, None], route_values * (phase + 1), torch.nan
                )
            )
            for value in raw_inputs:
                value.fill_((rank + 1) * (phase + 1) / 16)
                value[0] = -0.0

        def step():
            outputs = []
            for layer in range(layers):
                branch = state.all_reduce.acquire_outputs(((rows, 8192),))[0]
                branch.copy_(attn_inputs[layer])
                boundary = state.all_reduce_symmetric_boundary(
                    branch,
                    attn_streams[layer],
                    None,
                    alpha,
                    beta,
                    pre,
                    1e-6,
                    1.0,
                    1e-6,
                    1.0,
                )
                if rank == layer:
                    torch.cuda._sleep(20000)
                packed, scales = state.all_gather_rmsnorm_mxfp4_quant(
                    gather_locals[layer], gather_weight, 1e-6, 1.0
                )
                routed = state.all_reduce_routed_rmsnorm_sum(
                    routes, mapping, rows, 8, route_weights, norm, 1e-5, 1.0
                ).clone()
                raw = []
                for value in raw_inputs:
                    branch = state.all_reduce.acquire_outputs((tuple(value.shape),))[0]
                    branch.copy_(value)
                    raw.append(state.reduce_outputs((branch,))[0].clone())
                tail = None
                if state.can_gemv_all_gather_boundary(
                    rows, tail_weight, boundary[0], tail_post, alpha, beta, pre
                ):
                    tail = state.gemv_all_gather_boundary(
                        routed,
                        tail_weight,
                        boundary[0],
                        tail_post,
                        alpha,
                        beta,
                        pre,
                        1e-5,
                        1.0,
                        1e-6,
                        1.0,
                        step=None,
                        entry=None,
                        write_fp8=False,
                    )
                outputs.append((boundary, packed, scales, routed, raw, tail))
            return outputs

        update(0)
        step()
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = step()
        # Stage counters each Lamport call advances per layer: gather, routed,
        # and each generic reduction on whichever protocol it selects.
        tiles = torch.arange(reduction.lamport_epochs.numel(), device=device)
        advanced = (tiles < rows * local_width // 512).int() + (tiles < rows * 8).int()
        if state.can_gemv_all_gather_boundary(
            rows, tail_weight, attn_streams[0], tail_post, alpha, beta, pre
        ):
            advanced += (tiles < rows * 8192 // world_size // 512).int()
        two_shot_advanced = None
        if reduction.lamport_two_shot_epochs is not None:
            programs = torch.arange(
                reduction.lamport_two_shot_epochs.numel(), device=device
            )
            two_shot_advanced = torch.zeros_like(programs)
        for value in raw_inputs:
            count = value.numel()
            if two_shot_programs(count):
                two_shot_advanced += layers * (programs < two_shot_programs(count))
            else:
                advanced += (tiles < count // 512).int()
        advanced *= layers
        if world_size == 8 and rows > 1:
            # Route payloads from two tokens take the TP8 two-shot.
            assert two_shot_programs(rows * 8 * width)
        for phase in range(4):
            update(phase)
            if rank == phase % world_size:
                torch.cuda._sleep(20000)
            counters = [(reduction.lamport_epochs, advanced)]
            if two_shot_advanced is not None:
                counters.append((reduction.lamport_two_shot_epochs, two_shot_advanced))
            before = [epochs.clone() for epochs, _ in counters]
            graph.replay()
            torch.cuda.synchronize()
            for (epochs, step_advance), previous in zip(counters, before):
                torch.testing.assert_close(
                    epochs,
                    ((previous + step_advance) % 3).to(epochs.dtype),
                    atol=0,
                    rtol=0,
                )
                gathered = [torch.empty_like(epochs) for _ in range(world_size)]
                dist.all_gather(gathered, epochs)
                assert all(torch.equal(epochs, other) for other in gathered)

            # Reference for the routed reduction: the pull one-shot kernel,
            # which shares no state with the Lamport mailbox.
            iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum[(rows,)](
                routes,
                mapping,
                route_weights,
                norm,
                state.all_reduce.producer.data,
                state.gather.output,
                state.all_reduce.producer_pull.ready_flags,
                state.all_reduce.peers.addresses[:world_size],
                rank=rank,
                width=width,
                row_stride=routes.stride(0),
                topk=8,
                eps=1e-5,
                weight_offset=1.0,
                block=width,
                num_warps=8,
            )
            routed_expected = state.gather.output[: rows * width].view(rows, width)
            for layer, (boundary, packed, scales, routed, raw, tail) in enumerate(
                outputs
            ):
                reduced = contribution(layer, 0, phase).float()
                for peer in range(1, world_size):
                    reduced.add_(contribution(layer, peer, phase).float())
                expected = _boundary_reference(
                    attn_streams[layer], reduced.bfloat16(), None, alpha, beta, pre
                )
                for got, reference in zip(boundary, expected):
                    torch.testing.assert_close(
                        got,
                        reference,
                        atol=1e-5 if got.dtype == torch.float32 else 0.015625,
                        rtol=2e-5 if got.dtype == torch.float32 else 0.008,
                    )
                full = gather_rows(layer, phase)
                reference = rmsnorm_mxfp4_quant(
                    full.abs().where(full == 0, full), gather_weight, 1e-6, 1.0
                )
                torch.testing.assert_close(packed, reference[0], atol=0, rtol=0)
                torch.testing.assert_close(
                    _logical_cdna4_scales(scales, rows, width // 32),
                    _logical_cdna4_scales(reference[1], rows, width // 32),
                    atol=0,
                    rtol=0,
                )
                assert bool(torch.isfinite(routed).all())
                torch.testing.assert_close(
                    routed.view(torch.int16),
                    routed_expected.view(torch.int16),
                    atol=0,
                    rtol=0,
                )
                for output in raw:
                    reference = torch.full_like(
                        output, world_size * (world_size + 1) // 2 * (phase + 1) / 16
                    )
                    reference[0] = 0.0
                    torch.testing.assert_close(output, reference, atol=0, rtol=0)
                if tail is not None:
                    expected = _muse_moetail_reference(
                        routed, tail_weight, boundary[0], tail_post, alpha, beta, pre
                    )
                    assert torch.equal(tail[0], expected[0])
                    assert torch.equal(tail[1], expected[1])
            dist.barrier()
    torch.cuda.synchronize()
    dist.barrier()
    # Every consumed mailbox pack was returned to the empty marker.
    for region in (reduction.lamport_region, reduction.lamport_two_shot_region):
        if region is not None:
            assert bool((region.view(torch.int32) == -(2**31)).all())


def _int8_block16_round_trip(x):
    """decode(encode(x)) of the int8-block16 reference encoder and
    decoder, computed on the CPU and returned on x's device."""
    blocks = x.cpu().reshape(-1, 16).float()
    scale = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 127.0
    # INT8 codes have no negative zero.
    codes = torch.round(blocks / scale).clamp(-127.0, 127.0).to(torch.int8)
    return (codes.float() * scale).to(torch.bfloat16).reshape(x.shape).to(x.device)


def _owner_heads_worker(rank, world_size, device):
    from tokenspeed_kernel.ops.attention.mha import mha_extend_with_kvcache
    from tokenspeed_kernel.ops.attention.prologue import (
        HeadKVCache,
        HeadNorm,
        RopeStyle,
        Rotary,
        gqa_prologue,
    )
    from tokenspeed_kernel.ops.communication._iris.muse_spark import (
        iris_join_owner_heads,
    )
    from tokenspeed_kernel.ops.communication.iris import reserve_iris_heap
    from tokenspeed_kernel.ops.layernorm._triton.weightless import (
        _weightless_rmsnorm_gated_sigmoid_kernel,
    )
    from tokenspeed_kernel.ops.layernorm.fused_norm import (
        weightless_rmsnorm_gated_sigmoid,
    )
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha.extend import (
        gluon_mha_extend_gfx950,
    )
    from utils import assert_no_triton_compile

    # The producer shares a large heap with other collectives. The copied
    # gate and exchange output still have small, separate allocations.
    reserve_iris_heap("other_collectives", 2 << 30)
    state = _muse_state(rank, device, 24576, True)
    flags = state.row_gather_flags.clone()
    state.prepare_owned_gate()
    state.warmup_owner_head_gate(1e-6)
    assert torch.equal(flags, state.row_gather_flags)
    rng = torch.Generator(device=device).manual_seed(17 + rank)
    fp8 = torch.float8_e4m3fn
    k = torch.randn(1024, 64, 4, 64, device=device, generator=rng).to(fp8)
    v = torch.randn(1024, 64, 4, 64, device=device, generator=rng).to(fp8)
    pages = torch.arange(1024, device=device, dtype=torch.int32).view(2, 512)

    # Compare the two orders over all rank boundaries. Each destination
    # permutes its own slots and immediately reuses the packet for heads.
    rows = 8192
    source = state.acquire_owned_qkvg_output(rows)
    source.normal_(generator=rng)
    saved_gate = source.view(rows, 4608)[:, 2560:].clone()
    slots = torch.randperm(rows, generator=rng, device=device) + 4096
    positions = torch.arange(rows, device=device) * 31 % rows
    angles = torch.arange(rows, device=device, dtype=torch.float32)[:, None] / (
        torch.arange(32, device=device, dtype=torch.float32)[None, :] + 1
    )
    table = torch.cat((angles.cos(), angles.sin()), dim=1)
    weight = torch.ones(64, device=device, dtype=torch.float32)
    head_norm = HeadNorm(weight * 5.47, weight, 0.0, 1e-5, False, False)
    expected_k, expected_v = k.clone(), v.clone()
    qkv = state.all_to_all_transpose_qkvg(source, rows, payload="bf16", gate=False)
    prepared = gqa_prologue(
        *qkv.split((2048, 256, 256), dim=1),
        norm=head_norm,
        rotary=Rotary(table, positions, RopeStyle.GPTJ, None),
        cache=HeadKVCache(expected_k, expected_v, None, slots),
        query_dtype=torch.bfloat16,
        return_kv=True,
        solution=None,
        override=None,
    )
    local = positions.chunk(world_size)[rank].repeat_interleave(world_size)
    if rank == 1:
        torch.cuda._sleep(2_000_000)
    query = state.all_to_all_fp8_qkv(
        source,
        head_norm,
        Rotary(table, local, RopeStyle.GPTJ, None),
        HeadKVCache(k, v, None, slots),
    )
    state.acquire_owner_heads(rows).output.fill_(torch.nan)
    for actual, reference in (
        (query, prepared.q.to(fp8)),
        (k, expected_k),
        (v, expected_v),
    ):
        assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))
    assert torch.equal(source.view(rows, 4608)[:, 2560:], saved_gate)

    def norm(heads, gate, out=None):
        return weightless_rmsnorm_gated_sigmoid(
            heads.view(-1, 2048), gate.view(-1, 2048), 32, 64, 1e-6, False, out=out
        )

    def run(lengths, prefix, window, *, direct):
        rows = sum(lengths)
        source = state.acquire_owned_qkvg_output(rows)
        # The transpose orders peer stores after previous reads and
        # after this local poison.
        state.acquire_owner_heads(rows).output.fill_(torch.nan)
        source.normal_(generator=rng)
        gate = state.owned_gate_columns(source, rows)
        qkv = state.all_to_all_transpose_qkvg(source, rows, payload="bf16", gate=False)
        q = qkv.to(fp8)[:, :2048].view(rows, 32, 64)
        if prefix:
            q = q.contiguous()
        lens = torch.tensor(lengths, device=device, dtype=torch.int32)
        zero = lens.new_zeros(1)
        cu_q = torch.cat((zero, lens.cumsum(0, dtype=torch.int32)))
        cu_kv = torch.cat((zero, (lens + prefix).cumsum(0, dtype=torch.int32)))
        inputs = dict(
            q=q,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            k_cache=k,
            v_cache=v,
            page_table=pages[: len(lengths)],
            cache_seqlens=lens + prefix,
            max_seqlen_q=max(lengths),
            max_seqlen_k=max(lengths) + prefix,
            is_causal=True,
            window_left=window,
            solution="gluon",
        )
        local = mha_extend_with_kvcache(**inputs)
        if not prefix:
            # Warm the local path without an owner offer.
            expected = state.all_to_all_heads_to_owners(local.view(rows, -1), rows)
            norm(expected, gate, out=gate.view(rows, 2048))
            return
        with assert_no_triton_compile(
            gluon_mha_extend_gfx950,
            iris_join_owner_heads,
            _weightless_rmsnorm_gated_sigmoid_kernel,
        ):
            target = state.acquire_owner_heads(rows)
            if direct:
                saved_gate = gate.clone()
                alias = source.view(rows, 4608)[:, 2560:]
                if rank == 0:
                    torch.cuda._sleep(2_000_000)
            returned = mha_extend_with_kvcache(**inputs, owner_heads=target)
            if direct:
                assert returned is target.output
                # Read the peer writes before graph replay or another exchange
                # can give a late sender time to finish.
                actual = norm(returned, alias, out=gate.view(rows, 2048))
            if window < 0 and prefix == 8192 and rows == 24576 and len(lengths) == 1:
                # A graph must not retain the eager peer addresses.
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = mha_extend_with_kvcache(**inputs, owner_heads=target)
                assert captured is not target.output
                graph.replay()
                assert torch.equal(captured.view(torch.int16), local.view(torch.int16))
            if not direct:
                assert returned is not target.output
                assert torch.equal(returned.view(torch.int16), local.view(torch.int16))
                returned = state.all_to_all_heads_to_owners(
                    returned.view(rows, -1), rows
                )
        expected = state.all_to_all_heads_to_owners(local.view(rows, -1), rows)
        assert torch.equal(returned.view(torch.int16), expected.view(torch.int16))
        if direct:
            reference = norm(expected, saved_gate)
            assert torch.equal(actual.view(torch.int16), reference.view(torch.int16))

    # Warmup sees only strided queries and no owner destination.
    with kernel_warmup(enabled=True):
        for window in (-1, 2047):
            run([2048], 0, window, direct=False)
    for window in (-1, 2047):
        run([24576], 8192, window, direct=True)
        run([6143, 18433], 8192, window, direct=True)
    # Cross a shard boundary on the smaller full-attention grid and
    # leave an incomplete pair of blocks in the sliding grid.
    run([1022, 3070], 8192, -1, direct=True)
    run([2564, 7696], 8192, 2047, direct=True)
    run([8192], 8192, 2047, direct=False)
    run([24576], 8191, -1, direct=False)


def test_muse_attention_returns_heads_to_owners():
    skip_if_unsupported(4, "Muse attention heads on token owners")
    spawn_and_collect(
        _communication_worker,
        (4, get_open_port(), _owner_heads_worker, "nccl"),
        4,
    )


def _muse_int8_block16_payload_worker(rank, world_size, device):
    """Each owned-row prefill collective with int8-block16 payloads equals the
    BF16 collective of the reference round trip of the same payload, bit for
    bit, and row counts stay runtime values."""
    from tokenspeed_kernel.ops.communication._iris.muse_spark import (
        prepare_muse_communication,
    )
    from tokenspeed_kernel.ops.communication._iris.muse_spark.all_to_all import (
        iris_a2a_transpose_qkvg,
        iris_fused_a2a_transpose_qkvg_norm_rope,
    )
    from tokenspeed_kernel.ops.communication._iris.payload import (
        encode_int8_block16,
    )
    from tokenspeed_kernel.ops.communication._iris.reduce_scatter import (
        iris_pull_reduce_scatter,
    )
    from utils import assert_no_triton_compile

    state = prepare_muse_communication(
        group=dist.group.WORLD,
        rank_in_group=rank,
        staged_max_numel=0,
        # Holds 4099 rows; at 8 ranks the pull scratch (1/8) holds 513 owned rows.
        producer_direct_max_numel=4104 * 8192,
        enable_lamport=False,
        owned_route_max_rows=0,
        intermediate_gather_max_rows=0,
        int8_payloads=True,
        all_reduce=None,
        device=device,
    )
    generator = torch.Generator(device=device).manual_seed(100 + rank)

    def payload(rows, width):
        # Rows of very different magnitudes, and all-zero blocks.
        x = torch.randn(rows, width, device=device, generator=generator)
        x *= torch.logspace(-3, 3, rows, device=device)[:, None]
        x[::7, :16] = 0
        return x.bfloat16()

    def check(rows):
        for width in (8192, 4096):
            x = payload(rows, width)
            got = state.reduce_scatter_owned_rows(
                x, payload="int8-block16", exit_wait=True
            ).clone()
            want = state.reduce_scatter_owned_rows(
                _int8_block16_round_trip(x), payload="bf16", exit_wait=True
            )
            assert torch.equal(got.view(torch.int16), want.view(torch.int16)), (
                "reduce-scatter",
                rows,
                width,
                int((got.view(torch.int16) != want.view(torch.int16)).sum()),
            )
        source = state.acquire_owned_qkvg_output(rows)
        x = payload(source.shape[0], 18432)
        positions = torch.arange(rows, device=device)
        cache = torch.randn(rows, 64, device=device, generator=generator)
        # Without the gate the exchanges read only each bundle's Q/K/V.
        for gate in (True, False):
            source.copy_(x)
            got = state.all_to_all_transpose_qkvg(
                source, rows, payload="int8-block16", gate=gate
            )
            source.copy_(_int8_block16_round_trip(x))
            want = state.all_to_all_transpose_qkvg(
                source, rows, payload="bf16", gate=gate
            )
            assert torch.equal(got.view(torch.int16), want.view(torch.int16)), (
                "all-to-all",
                rows,
                gate,
                int((got.view(torch.int16) != want.view(torch.int16)).sum()),
            )
            source.copy_(x)
            got = state.all_to_all_transpose_qkvg_norm_rope(
                source,
                rows,
                positions,
                cache,
                1e-6,
                0.125,
                payload="int8-block16",
                gate=gate,
            )
            source.copy_(_int8_block16_round_trip(x))
            want = state.all_to_all_transpose_qkvg_norm_rope(
                source, rows, positions, cache, 1e-6, 0.125, payload="bf16", gate=gate
            )
            assert (got[3] is None) == (want[3] is None) == (not gate)
            for part, actual, expected in zip("qkv", got, want):
                assert torch.equal(
                    actual.view(torch.int16), expected.view(torch.int16)
                ), (
                    "fused all-to-all",
                    part,
                    rows,
                    gate,
                    int((actual.view(torch.int16) != expected.view(torch.int16)).sum()),
                )
            if gate:
                assert torch.equal(got[3].view(torch.int16), want[3].view(torch.int16))

    # Owned rows from the smallest owned-row round, with ragged last owners.
    check(193)
    with assert_no_triton_compile(
        encode_int8_block16,
        iris_pull_reduce_scatter,
        iris_a2a_transpose_qkvg,
        iris_fused_a2a_transpose_qkvg_norm_rope,
    ):
        for rows in (2051, 4099):
            check(rows)
    torch.cuda.synchronize()
    dist.barrier()


def _muse_lamport_payload_worker(rank, world_size, device):
    """Distinct per-rank data through each Lamport protocol, grid, and stage."""
    state = _muse_state(rank, device, 128, True)
    reduction = state.reduction
    assert reduction.lamport_two_shot_max_numel == 128 * 8192
    # (elements, in place, protocol). One-shot: one and eight tiles, one route
    # token, and a two-shot-sized payload of partial two-shot tiles. TP8
    # two-shot: the smallest payload, route tokens 2..32 including the largest
    # one-shot payload, and the full capacity. TP4 keeps the one-shot over its
    # whole window, so its two-shot starts above the largest one-shot payload.
    cases = (
        (512, False, "one"),
        (8 * 512, False, "one"),
        (32768, False, "one"),
        (32768, True, "one"),
        (48 * 1024 + 512, False, "one"),
        (48 * 1024, False, "two"),
        (65536, False, "two"),
        (98304, True, "two"),
        (131072, False, "two"),
        (43 * 4096, False, "two"),
        (262144, False, "two"),
        (524288, True, "two"),
        (1048576, False, "two"),
    )
    if world_size == 4:
        cases = tuple(
            (count, in_place, "one" if count <= 43 * 4096 else "two")
            for count, in_place, _ in cases
        )
    generator = torch.Generator().manual_seed(4096 + world_size)
    payloads = []
    for count, _, _ in cases:
        values = torch.randint(-512, 512, (world_size, count), generator=generator)
        values = (values.float() / 64).bfloat16()
        values[:, 1::97] = -0.0
        values[:, 2::97] = float("inf")
        values[:, 3::97] = float("nan")
        payloads.append(values)
    inputs = [
        torch.empty(count, dtype=torch.bfloat16, device=device) for count, _, _ in cases
    ]
    outputs = [
        value if in_place else torch.empty_like(value)
        for value, (_, in_place, _) in zip(inputs, cases, strict=True)
    ]

    def load(scale):
        for values, value in zip(payloads, inputs, strict=True):
            value.copy_(values[rank] * scale)

    def expected(values, scale):
        # These FP32 sums are exact, so every protocol's addition order agrees.
        reduced = (values[0] * scale).float()
        for peer in range(1, world_size):
            reduced += (values[peer] * scale).float()
        return reduced.bfloat16().to(device)

    def run():
        # Push returns borrowed storage that the next reduction overwrites.
        return [
            reduction.run(value, output, value.numel())[: value.numel()].clone()
            for value, output in zip(inputs, outputs, strict=True)
        ]

    def check(results, scale):
        for values, actual in zip(payloads, results, strict=True):
            torch.testing.assert_close(
                actual, expected(values, scale), atol=0, rtol=0, equal_nan=True
            )

    # Each Lamport call advances the stage of exactly the programs it launched.
    for (count, _, protocol), value, output in zip(cases, inputs, outputs, strict=True):
        one_shot = reduction.lamport_epochs.clone()
        two = reduction.lamport_two_shot_epochs.clone()
        value.copy_(payloads[0][rank, :1].expand(count))
        reduction.run(value, output, count)
        advanced = (reduction.lamport_epochs != one_shot).sum().item()
        assert advanced == (count // 512 if protocol == "one" else 0)
        # One two-shot program reduces a 128-element tile of every shard.
        advanced = (reduction.lamport_two_shot_epochs != two).sum().item()
        assert advanced == (count // (world_size * 128) if protocol == "two" else 0)
    load(1)
    check(run(), 1)
    # Start the capture from the last stage so replays wrap the rotation.
    reduction.lamport_epochs.fill_(2)
    reduction.lamport_two_shot_epochs.fill_(2)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        results = run()
    for step in range(5):
        scale = float(2**step)
        load(scale)
        if rank == step % world_size:
            torch.cuda._sleep(20000)
        graph.replay()
        torch.cuda.synchronize()
        check(results, scale)
    dist.barrier()


def _muse_lamport_two_shot_order_worker(rank, world_size, device):
    """The Lamport two-shot adds in the order of the path it replaced.

    At TP4 it took over the push two-shot's payloads (above the one-shot
    window), so it must add FP32 (r0 + r1) + (r2 + r3) as the push does; at
    TP8 it adds in rank order, as the one-shot does. Inexact sums (BF16 values
    with widely spread exponents) tell the orders apart, which the exact
    payloads above cannot.
    """
    state = _muse_state(rank, device, 128, True)
    reduction = state.reduction
    # Served all-reduce rows above the TP4 one-shot window (22 x 8192 elements
    # and up) to the two-shot capacity.
    counts = (22 * 8192, 50 * 8192, 64 * 8192, 128 * 8192)
    generator = torch.Generator().manual_seed(77 + world_size)
    for count in counts:
        # Exponents spread over 2**-24..1, so the FP32 sum of the four terms
        # is often inexact and its order shows after the BF16 rounding.
        scale = torch.exp2(
            -torch.randint(0, 25, (world_size, count), generator=generator).float()
        )
        values = (
            torch.randn((world_size, count), generator=generator) * scale
        ).bfloat16()
        value = values[rank].to(device)
        output = torch.empty_like(value)
        two = reduction.lamport_two_shot_epochs.clone()
        actual = reduction.run(value, output, count)[:count].clone()
        assert (reduction.lamport_two_shot_epochs != two).any(), count
        terms = values.float()
        if world_size == 4:
            reduced = (terms[0] + terms[1]) + (terms[2] + terms[3])
        else:
            reduced = terms[0]
            for peer in range(1, world_size):
                reduced = reduced + terms[peer]
        torch.testing.assert_close(
            actual, reduced.bfloat16().to(device), atol=0, rtol=0
        )
    dist.barrier()


def _muse_tp_route_scatter_worker(rank, world_size, device):
    """Expert TP8 completes decode routes on token owners and gathers the sums.

    Owners sum routes in rank order, as the TP8 Lamport two-shot does, so the
    completed routes match that all-reduce bit for bit; the owner's fused
    weighted accumulation keeps the sums within BF16 rounding of the portable
    routed norm. One graph interleaves row counts with and without padding
    owners, a route source already in the staging buffer and one that is
    copied there, an owned prefill reduce-scatter that shares the staging
    buffer and flags, and a Lamport one-shot all-reduce that shares the
    gather's mailbox; one rank is delayed in each replay.
    """
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_arch_policy,
        iris_lamport_bf16_allreduce,
    )
    from tokenspeed_kernel.ops.communication._iris.muse_spark import (
        prepare_muse_communication,
    )
    from tokenspeed_kernel.ops.communication._iris.muse_spark.routed_moe import (
        iris_fused_routed_rmsnorm_sum_lamport_allgather,
    )
    from tokenspeed_kernel.ops.moe import routed_input_scale_rmsnorm_sum
    from utils import assert_no_triton_compile

    torch.set_grad_enabled(False)
    capacity = 256
    state = prepare_muse_communication(
        group=dist.group.WORLD,
        rank_in_group=rank,
        staged_max_numel=0,
        producer_direct_max_numel=capacity * 8192,
        enable_lamport=True,
        owned_route_max_rows=capacity,
        intermediate_gather_max_rows=0,
        int8_payloads=False,
        all_reduce=None,
        device=device,
    )
    if world_size != 8:
        # Only the TP8 crossover was measured.
        return
    # The window ends where owned rows take over.
    assert [
        state.can_reduce_scatter_routed_rmsnorm_sum_all_gather(rows)
        for rows in (43, 44, 49, 191, 192)
    ] == [False, True, True, True, False]
    norm = torch.linspace(-0.25, 0.25, 4096, device=device).bfloat16()
    state.warmup_reduce_scatter_routed_rmsnorm_sum_all_gather(norm, 1e-5, 1.0)

    def partial_routes(rows, peer, phase):
        generator = torch.Generator(device=device).manual_seed(
            (rows * 64 + peer) * 4 + phase
        )
        return torch.randn(
            rows * 8, 4096, generator=generator, device=device
        ).bfloat16()

    def complete_routes(rows, phase):
        # FP32 in rank order, rounded once, as the owners sum them.
        total = partial_routes(rows, 0, phase).float()
        for peer in range(1, world_size):
            total += partial_routes(rows, peer, phase).float()
        return total.bfloat16()

    def route_weights(rows, phase):
        generator = torch.Generator(device=device).manual_seed(rows * 4 + phase)
        weights = torch.rand(rows, 8, generator=generator, device=device)
        return weights / weights.sum(-1, keepdim=True)

    def reference(rows, phase):
        return routed_input_scale_rmsnorm_sum(
            complete_routes(rows, phase).view(rows, 8, 4096),
            route_weights(rows, phase),
            norm,
            1e-5,
            1.0,
            False,
            None,
        )

    raw_input = torch.empty(3 * 4096, dtype=torch.bfloat16, device=device)
    raw_output = torch.empty_like(raw_input)

    def raw():
        iris_lamport_bf16_allreduce[(raw_input.numel() // 512,)](
            raw_input,
            state.reduction.lamport_region,
            raw_output,
            state.reduction.lamport_epochs,
            state.reduction.lamport_peer_addresses[:world_size],
            RANK=rank,
            WORLD_SIZE=world_size,
            total_elements=raw_input.numel(),
            MAX_ELEMENTS=state.reduction.lamport_capacity,
            NUM_STAGES=3,
            PEER_SIGNAL_STORE_CACHE=iris_arch_policy().peer_signal_store,
            num_warps=1,
        )

    # Owned prefill rows; their staging copy and flags are shared.
    prefill_rows = 192
    prefill = torch.empty(prefill_rows * 8, 4096, dtype=torch.bfloat16, device=device)
    prefill_local = prefill_rows // world_size
    plain = torch.empty(capacity * 8, 4096, dtype=torch.bfloat16, device=device)
    weights = [torch.empty(capacity, 8, device=device) for _ in range(2)]
    # The first call reads the staging buffer in place, the second copies in.
    # At 49 rows the last owner has no token; two such calls run back to back.
    for index, counts in enumerate(((64, 44), (128, 191), (49, 49))):
        staged_rows, copied_rows = counts

        def update(phase):
            state.acquire_owned_route_input(staged_rows).copy_(
                partial_routes(staged_rows, rank, phase)
            )
            plain.fill_(torch.nan)
            plain[: copied_rows * 8].copy_(partial_routes(copied_rows, rank, phase))
            for weight, rows in zip(weights, counts):
                weight[:rows].copy_(route_weights(rows, phase))
            prefill.copy_(partial_routes(prefill_rows, rank, phase))
            raw_input.fill_((rank + 1) * (phase + 1) / 16)

        def run():
            outputs = [
                state.reduce_scatter_routed_rmsnorm_sum_all_gather(
                    state.acquire_owned_route_input(staged_rows),
                    staged_rows,
                    weights[0][:staged_rows],
                    norm,
                    1e-5,
                    1.0,
                )
            ]
            raw()
            owned = state.reduce_scatter_owned_routes(
                prefill, None, prefill_rows, exit_wait=True
            )
            # The next call restages over the owned result's source.
            owned_copy = owned.clone()
            outputs.append(
                state.reduce_scatter_routed_rmsnorm_sum_all_gather(
                    plain[: copied_rows * 8],
                    copied_rows,
                    weights[1][:copied_rows],
                    norm,
                    1e-5,
                    1.0,
                )
            )
            return outputs, owned_copy

        def check(results, phase):
            outputs, owned = results
            for output, rows in zip(outputs, counts):
                # One BF16 ULP, with an absolute floor for sums that cancel.
                torch.testing.assert_close(
                    output, reference(rows, phase), atol=2**-8, rtol=2**-7
                )
            first = rank * prefill_local
            expected = complete_routes(prefill_rows, phase).view(prefill_rows, 8, 4096)
            torch.testing.assert_close(
                owned.view(torch.int16),
                expected[first : first + prefill_local].view(torch.int16),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                raw_output,
                torch.full_like(
                    raw_output,
                    (world_size * (world_size + 1) // 2) * (phase + 1) / 16,
                ),
                rtol=0,
                atol=0,
            )

        update(0)
        if index == 0:
            # Startup's compile-only warmup covers the gather.
            with assert_no_triton_compile(
                iris_fused_routed_rmsnorm_sum_lamport_allgather
            ):
                check(run(), 0)
        else:
            check(run(), 0)
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
        for phase in range(1, 4):
            update(phase)
            if rank == (phase * 3 + index) % world_size:
                torch.cuda._sleep(20000)
            graph.replay()
            torch.cuda.synchronize()
            check(captured, phase)
        dist.barrier()


def _muse_tp_column_routes_worker(rank, world_size, device):
    """Expert TP8 decode tokens complete their routes column-owned in one launch.

    Every rank writes the same sums, within one BF16 unit of the Lamport
    two-shot all-reduce plus the portable routed norm, and bit for bit when
    each token weights a single route. One graph runs two layers back to back
    at counts spanning 1 through 64 tokens, interleaved with the generic
    Lamport one-shot and two-shot reductions; a zero route and negative zeros
    travel as data, one rank is delayed in each replay, and the stage counters
    start at the last stage so the replays wrap them.
    """
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_arch_policy,
        iris_lamport_bf16_allreduce,
    )
    from tokenspeed_kernel.ops.communication._iris.muse_spark import (
        prepare_muse_communication,
    )
    from tokenspeed_kernel.ops.communication._iris.muse_spark.routed_moe import (
        iris_fused_lamport_column_routed_rmsnorm_sum,
    )
    from tokenspeed_kernel.ops.moe import routed_input_scale_rmsnorm_sum
    from utils import assert_no_triton_compile

    torch.set_grad_enabled(False)
    capacity = 256
    state = prepare_muse_communication(
        group=dist.group.WORLD,
        rank_in_group=rank,
        staged_max_numel=0,
        producer_direct_max_numel=capacity * 8192,
        enable_lamport=True,
        owned_route_max_rows=capacity,
        intermediate_gather_max_rows=0,
        int8_payloads=False,
        all_reduce=None,
        device=device,
    )
    if world_size != 8:
        assert not state.can_reduce_column_routed_rmsnorm_sum(8)
        return
    assert state.column_routes_max_rows == 64
    # Sharded experts never reach the routed two-shot, so it has no mailbox.
    assert state.routed_twoshot_region is None
    assert not state.can_reduce_column_routed_rmsnorm_sum(65)
    assert state.route_scatter_min_rows == 44
    state.column_routes_epochs.fill_(2)
    counts = (1, 8, 9, 16, 32, 43, 44, 49, 64)
    layers = 2
    norms = [
        (torch.randn(4096, generator=torch.Generator().manual_seed(layer)) * 0.1)
        .bfloat16()
        .to(device)
        for layer in range(layers)
    ]

    def partial_routes(rows, peer, phase, layer):
        generator = torch.Generator(device=device).manual_seed(
            ((rows * 64 + peer) * 8 + phase) * 2 + layer
        )
        routes = torch.randn(rows * 8, 4096, generator=generator, device=device)
        routes = (routes / 8).bfloat16()
        # An all-zero route normalizes to zeros; negative zeros travel as zeros.
        routes[3 % (rows * 8)] = 0
        routes[-1, :64] = -0.0
        return routes

    def route_weights(rows, phase, layer):
        generator = torch.Generator(device=device).manual_seed(
            (rows * 8 + phase) * 2 + layer
        )
        weights = torch.rand(rows, 8, generator=generator, device=device)
        if layer == 1:
            # One unit weight per token: the sum is one normalized route, which
            # any multiply-add order rounds alike, so the completed routes and
            # inverse RMS must match bit for bit.
            hot = weights.argmax(-1, keepdim=True)
            return torch.zeros_like(weights).scatter_(-1, hot, 1.0)
        return weights / weights.sum(-1, keepdim=True)

    def reference(rows, phase, layer):
        # FP32 in rank order, rounded once, as the owners sum the routes.
        total = partial_routes(rows, 0, phase, layer).float()
        for peer in range(1, world_size):
            total += partial_routes(rows, peer, phase, layer).float()
        return routed_input_scale_rmsnorm_sum(
            total.bfloat16().view(rows, 8, 4096),
            route_weights(rows, phase, layer),
            norms[layer],
            1e-6,
            1.0,
            False,
            None,
        )

    routes = {
        (rows, layer): torch.empty(rows * 8, 4096, dtype=torch.bfloat16, device=device)
        for rows in counts
        for layer in range(layers)
    }
    weights = {key: torch.empty(key[0], 8, device=device) for key in routes}
    one_shot_input = torch.empty(3 * 4096, dtype=torch.bfloat16, device=device)
    one_shot_output = torch.empty_like(one_shot_input)
    two_shot = torch.empty(8 * 8 * 4096, dtype=torch.bfloat16, device=device)

    def update(phase):
        for (rows, layer), value in routes.items():
            value.copy_(partial_routes(rows, rank, phase, layer))
            weights[rows, layer].copy_(route_weights(rows, phase, layer))
        one_shot_input.fill_((rank + 1) * (phase + 1) / 16)
        two_shot.fill_((rank + 1) * (phase + 1) / 64)

    def run(run_counts):
        outputs = {}
        for rows in run_counts:
            for layer in range(layers):
                outputs[rows, layer] = state.reduce_column_routed_rmsnorm_sum(
                    routes[rows, layer],
                    weights[rows, layer],
                    norms[layer],
                    1e-6,
                    1.0,
                )
            iris_lamport_bf16_allreduce[(one_shot_input.numel() // 512,)](
                one_shot_input,
                state.reduction.lamport_region,
                one_shot_output,
                state.reduction.lamport_epochs,
                state.reduction.lamport_peer_addresses[:world_size],
                RANK=rank,
                WORLD_SIZE=world_size,
                total_elements=one_shot_input.numel(),
                MAX_ELEMENTS=state.reduction.lamport_capacity,
                NUM_STAGES=3,
                PEER_SIGNAL_STORE_CACHE=iris_arch_policy().peer_signal_store,
                num_warps=1,
            )
        state.reduce(two_shot)
        return outputs

    def check(outputs, phase):
        for (rows, layer), output in outputs.items():
            # Every rank writes every column the same way.
            gathered = [torch.empty_like(output) for _ in range(world_size)]
            dist.all_gather(gathered, output)
            assert all(torch.equal(value, output) for value in gathered)
            expected = reference(rows, phase, layer)
            if layer == 1:
                torch.testing.assert_close(output, expected, atol=0, rtol=0)
            else:
                # Within one BF16 unit: the portable sum contracts its
                # multiply-add in some specializations only. The floor covers
                # sums that cancel.
                torch.testing.assert_close(output, expected, atol=2**-14, rtol=2**-7)
        sum_of_ranks = world_size * (world_size + 1) // 2
        assert bool((one_shot_output == sum_of_ranks * (phase + 1) / 16).all())
        assert bool((two_shot == sum_of_ranks * (phase + 1) / 64).all())

    update(0)
    check(run((8,)), 0)
    # Token counts are runtime arguments: after one warm count, counts of one,
    # multiples of 16 and others all reuse its variant.
    update(1)
    with assert_no_triton_compile(iris_fused_lamport_column_routed_rmsnorm_sum):
        check(run(counts), 1)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run(counts)
    for phase in range(2, 6):
        update(phase)
        if rank == (phase * 3) % world_size:
            torch.cuda._sleep(20000)
        graph.replay()
        torch.cuda.synchronize()
        check(captured, phase)
    # Make the last route underflow to BF16 negative zero. Only the rows
    # which previously gathered token sums must clear its sign bit.
    norms[0].zero_()
    for rows in (43, 44):
        partial = routes[rows, 0].fill_(-1e-9)
        scale = weights[rows, 0].zero_()
        scale[:, -1] = 1e-37
        output = state.reduce_column_routed_rmsnorm_sum(
            partial, scale, norms[0], 1e-6, 1.0
        )
        expected_bits = -32768 if rows == 43 else 0
        assert bool((output.view(torch.int16) == expected_bits).all())
    dist.barrier()
    assert bool((state.column_routes_region == -(2**31)).all())
    epochs = [torch.empty_like(state.column_routes_epochs) for _ in range(world_size)]
    dist.all_gather(epochs, state.column_routes_epochs)
    assert all(torch.equal(e, state.column_routes_epochs) for e in epochs)


def _muse_intermediate_exchange_worker(rank, world_size, device):
    """Expert TP prefill gathers sorted intermediates and returns column-split rows.

    Every rank sorts the same top-k IDs in their fixed order, so the gather
    must place each rank's slice at its K range of the same sorted row; the
    routed norm adds the ranks' sums of squares in rank order and must match
    the portable norm of the assembled routes within BF16 rounding, with zero
    padding rows and bitwise repeats. Row counts change between calls. One
    graph replays three back-to-back layers that each rewrite the slot, with a
    route reduce-scatter between them, while one rank is delayed: this guards
    the exit waits that keep a rank from overwriting buffers peers still read.
    """
    from tokenspeed_kernel.ops.communication._iris.muse_spark import (
        prepare_muse_communication,
    )
    from tokenspeed_kernel.ops.moe import routed_input_scale_rmsnorm_sum
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import (
        MXFP4SortedRoutes,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.moe_sorting import (
        gluon_moe_sorting,
    )

    torch.set_grad_enabled(False)
    capacity = 8192
    state = prepare_muse_communication(
        group=dist.group.WORLD,
        rank_in_group=rank,
        staged_max_numel=0,
        producer_direct_max_numel=capacity * 8192,
        enable_lamport=True,
        owned_route_max_rows=2049,
        intermediate_gather_max_rows=capacity,
        int8_payloads=False,
        all_reduce=None,
        device=device,
    )
    assert not state.can_gather_expert_intermediate(191)
    assert not state.can_gather_expert_intermediate(capacity + 1)
    slice_bytes = 4096 // world_size // 2
    width = 4096 // world_size
    norm = torch.linspace(0.5, 1.5, 4096, device=device).bfloat16()

    def sorted_routes(rows):
        generator = torch.Generator(device=device).manual_seed(rows)
        ids = torch.rand(rows, 256, device=device, generator=generator).topk(8).indices
        weights = torch.rand(rows, 8, device=device, generator=generator)
        block = 64
        sorted_ids, sorted_weights, expert_ids, valid, _ = gluon_moe_sorting(
            ids.to(torch.int32).contiguous(),
            weights,
            256,
            4096,
            torch.bfloat16,
            block,
            use_minimum_route_chunks=False,
            runtime_rows=False,
            deterministic_order=True,
            single_chunk=False,
        )
        routes = MXFP4SortedRoutes(
            sorted_ids,
            sorted_weights,
            expert_ids,
            valid,
            block,
            rows,
            8,
            wide_tiles=False,
        )
        return routes, weights

    def fill(rows, routes, seed):
        generator = torch.Generator(device=device).manual_seed(seed)
        data, scales = state.acquire_expert_intermediate(rows)
        sorted_rows = routes.sorted_ids.shape[0]
        panels = (sorted_rows + 31) // 32 * 32
        data[:sorted_rows].copy_(
            torch.randint(
                0, 256, (sorted_rows, slice_bytes), device=device, generator=generator
            )
        )
        scales[:panels].copy_(
            torch.randint(
                118,
                124,
                (panels, slice_bytes // 16),
                device=device,
                generator=generator,
            )
        )
        columns = torch.randn(
            rows * 8, width, device=device, generator=generator
        ).bfloat16()
        return columns

    def expected_gather(rows, routes):
        data, scales = state.acquire_expert_intermediate(rows)
        sorted_rows = routes.sorted_ids.shape[0]
        panels = (sorted_rows + 31) // 32 * 32
        parts = [torch.empty_like(data[:sorted_rows]) for _ in range(world_size)]
        dist.all_gather(parts, data[:sorted_rows].contiguous())
        panel_parts = [torch.empty_like(scales[:panels]) for _ in range(world_size)]
        dist.all_gather(panel_parts, scales[:panels].contiguous())
        rows_data = torch.cat(parts, dim=1)
        rows_scales = torch.cat(
            [part.view(panels // 32, -1) for part in panel_parts], dim=1
        )
        return rows_data, rows_scales

    def check_gather(rows, routes, full, full_scales, expected):
        valid = int(routes.num_valid_ids[0])
        real = (routes.sorted_ids[:valid] & 0xFFFFFF) < rows
        assert torch.equal(full[:valid][real], expected[0][:valid][real])
        panels = (valid + 31) // 32
        assert torch.equal(full_scales.view(-1, 4096)[:panels], expected[1][:panels])

    def expected_rows(rows, columns, weights):
        parts = [torch.empty_like(columns) for _ in range(world_size)]
        dist.all_gather(parts, columns)
        complete = torch.cat(parts, dim=1).view(rows, 8, 4096)
        return routed_input_scale_rmsnorm_sum(
            complete, weights, norm, 1e-6, 1.0, False, None
        )

    def check_rows(rows, actual, reference):
        local_rows = (rows + world_size - 1) // world_size
        first = rank * local_rows
        valid = min(local_rows, rows - first)
        assert actual.shape == (local_rows, 4096)
        torch.testing.assert_close(
            actual[:valid], reference[first : first + valid], atol=2**-7, rtol=2**-7
        )
        assert not actual[valid:].any()

    for rows in (193, 2049, capacity - 1, 192, capacity):
        routes, weights = sorted_routes(rows)
        columns = fill(rows, routes, 1000 * rank + rows)
        expected = expected_gather(rows, routes)
        full, full_scales = state.gather_expert_intermediate(routes, rows)
        check_gather(rows, routes, full, full_scales, expected)
        actual = state.column_routed_rmsnorm_sum(
            columns, weights, norm, 1e-6, 1.0, rows
        )
        check_rows(rows, actual, expected_rows(rows, columns, weights))
        again = state.column_routed_rmsnorm_sum(columns, weights, norm, 1e-6, 1.0, rows)
        assert torch.equal(again, actual)

    # Back-to-back layers in one graph: each overwrites the slot before its
    # gather, so a missing exit wait lets a fast rank clobber a slow peer's
    # reads. A route reduce-scatter (as on the BF16 expert layers) sits between.
    rows = 2049
    routes, weights = sorted_routes(rows)
    data, scales = state.acquire_expert_intermediate(rows)
    sorted_rows = routes.sorted_ids.shape[0]
    panels = (sorted_rows + 31) // 32 * 32
    layers = 3
    sources = [
        (
            torch.empty_like(data[:sorted_rows]),
            torch.empty_like(scales[:panels]),
            torch.empty((rows * 8, width), device=device, dtype=torch.bfloat16),
        )
        for _ in range(layers)
    ]
    staged = state.acquire_owned_route_input(rows)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    dist.barrier()
    outputs = []
    with torch.cuda.graph(graph):
        for layer, (source, source_scales, columns) in enumerate(sources):
            data[:sorted_rows].copy_(source)
            scales[:panels].copy_(source_scales)
            full, full_scales = state.gather_expert_intermediate(routes, rows)
            summed = state.column_routed_rmsnorm_sum(
                columns, weights, norm, 1e-6, 1.0, rows
            )
            outputs.append((full, full_scales, summed))
            if layer == 1:
                reduced = state.reduce_scatter_owned_routes(
                    staged, None, rows, exit_wait=True
                ).clone()
    for replay in range(3):
        expected = []
        for layer, (source, source_scales, columns) in enumerate(sources):
            columns.copy_(fill(rows, routes, 7 * replay + 3 * layer + rank))
            source.copy_(data[:sorted_rows])
            source_scales.copy_(scales[:panels])
            expected.append(
                (
                    expected_gather(rows, routes),
                    expected_rows(rows, columns, weights),
                )
            )
        staged.copy_(torch.randn(staged.shape, device=device).bfloat16())
        complete = staged.float()
        dist.all_reduce(complete)
        local_rows = (rows + world_size - 1) // world_size
        torch.cuda.synchronize()
        dist.barrier()
        if rank == replay % world_size:
            torch.cuda._sleep(2_000_000)
        graph.replay()
        torch.cuda.synchronize()
        for (full, full_scales, summed), (gathered, reference) in zip(
            outputs, expected
        ):
            check_gather(rows, routes, full, full_scales, gathered)
            check_rows(rows, summed, reference)
        first = rank * local_rows
        valid = min(local_rows, rows - first)
        torch.testing.assert_close(
            reduced[:valid].float(),
            complete.view(rows, 8, 4096)[first : first + valid],
            atol=2**-5,
            rtol=2**-7,
        )
    dist.barrier()

    # Owned decode layers skip the MoE-input gather's exit wait. The exchange
    # that follows waits for every peer at entry, which closes the packet, so
    # the post-expert region it used is writable afterwards; the results do
    # not depend on the wait.
    rows = 192
    assert state.can_skip_owned_exit_waits(rows)
    local_rows = (rows + world_size - 1) // world_size
    valid = max(0, min(local_rows, rows - rank * local_rows))
    routes, weights = sorted_routes(rows)
    generator = torch.Generator(device=device).manual_seed(rank)
    moe_input = torch.randn(local_rows, 4096, device=device, generator=generator)
    moe_input = moe_input.bfloat16()
    moe_ids = torch.randint(
        0, 256, (local_rows, 8), device=device, generator=generator
    ).int()
    moe_scores = torch.rand(local_rows, 8, device=device, generator=generator)
    results = []
    for exit_wait in (True, False):
        moe_rows, _, _ = state.gather_owned_moe_inputs(
            moe_input,
            moe_ids,
            moe_scores,
            rows,
            valid,
            exit_wait=exit_wait,
            packet_norm=None,
        )
        columns = fill(rows, routes, 31 * rank + 5)
        full, full_scales = state.gather_expert_intermediate(routes, rows)
        summed = state.column_routed_rmsnorm_sum(
            columns, weights, norm, 1e-6, 1.0, rows
        )
        # Where the model's post-expert projection writes next.
        state.acquire_owned_post_expert_output(rows, 8192).fill_(float("nan"))
        results.append((moe_rows, full, full_scales, summed))
    (waited_rows, waited_full, waited_scales, waited_sum), free = results
    assert torch.equal(free[0].view(torch.int16), waited_rows.view(torch.int16))
    # The gather leaves padding rows unset; compare the rows it writes.
    check_gather(
        rows, routes, free[1], free[2], (waited_full, waited_scales.view(-1, 4096))
    )
    assert torch.equal(free[3].view(torch.int16), waited_sum.view(torch.int16))
    torch.cuda.synchronize()
    dist.barrier()


def _muse_owned_stream_tap_worker(rank, world_size, device):
    """Gather BF16-rounded owned FP32 residual rows between other collectives
    that use pull scratch."""
    torch.set_grad_enabled(False)
    state = _muse_state(rank, device, 8192, False)

    def make_inputs(rows):
        local_rows = (rows + world_size - 1) // world_size
        stream = torch.empty((local_rows, 8192), device=device, dtype=torch.float32)
        branch = torch.empty((rows, 8192), device=device, dtype=torch.bfloat16)
        return rows, stream, branch

    def update(item, step):
        rows, stream, branch = item
        local_rows = stream.shape[0]
        # Every rank derives every owner's rows; random FP32 exercises rounding.
        generator = torch.Generator(device=device).manual_seed(rows * 31 + step)
        full = torch.randn(
            (world_size * local_rows, 8192),
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        full[rows:] = float("nan")
        stream.copy_(full[rank * local_rows : (rank + 1) * local_rows])
        branch.fill_((rank + 1) * (step + 1))
        return full[:rows].bfloat16()

    def one(item):
        rows, stream, branch = item
        # A reduce-scatter result occupies pull scratch first, as attention
        # output does.
        reduced = state.reduce_scatter_owned_rows(
            branch, payload="bf16", exit_wait=True
        )
        retained = state.all_gather_owned_rows(reduced, rows, True, exit_wait=True)
        if rank == rows % world_size:
            torch.cuda._sleep(20000)
        tap = state.all_gather_owned_stream_bf16(stream, rows)
        # Staging different data right away fails the check below if a peer
        # is still reading the gathered rows.
        staged = state.all_gather_owned_rows(
            (-stream).bfloat16(), rows, False, exit_wait=True
        )
        return retained, tap, staged

    inputs = [make_inputs(rows) for rows in (192, 193, 8191)]
    for item in inputs:
        update(item, 0)
        one(item)
    state.row_gather_flags.fill_(2**32 - 2)
    state.row_scatter_flags.fill_(2**32 - 2)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [one(item) for item in inputs]
    for step in range(4):
        expected = [update(item, step) for item in inputs]
        graph.replay()
        for (retained, tap, staged), full in zip(outputs, expected):
            torch.testing.assert_close(
                tap.view(torch.int16), full.view(torch.int16), atol=0, rtol=0
            )
            torch.testing.assert_close(
                staged.view(torch.int16), (-full).view(torch.int16), atol=0, rtol=0
            )
            torch.testing.assert_close(
                retained,
                torch.full_like(
                    retained, (world_size * (world_size + 1) // 2) * (step + 1)
                ),
                atol=0,
                rtol=0,
            )
    torch.cuda.synchronize()
    dist.barrier()


def _muse_owned_exit_free_layer_worker(rank, world_size, device, *, routing):
    """Owned decode layers without exit waits, with the boundary writing the
    row gather's source (write-through), give the waiting, staging layers'
    bits at 192 to 320 rows, including rows that leave the last owner padding:
    eagerly (with the other ranks' CUs and memory kept busy), across graph
    replays that change the rows between launches, with delayed ranks and
    regions poisoned as early as the protocol allows, and over 200
    back-to-back replays that must finish.

    ``routing`` picks the served expert completion between the MoE-input
    gather and the boundary: "ep" sums normalized routes on each rank and
    reduce-scatters the sums (reduce_scatter_owned_routed_rmsnorm_sum, a
    write-through producer); "tp" reduce-scatters route partials onto their
    owners (reduce_scatter_owned_routes) and normalizes them there.
    """
    import time

    from tokenspeed_kernel.ops.communication._iris.all_gather import (
        iris_pull_allgather_rows,
    )
    from tokenspeed_kernel.ops.communication._iris.muse_spark import (
        prepare_muse_communication,
    )
    from tokenspeed_kernel.ops.communication._iris.muse_spark.all_gather import (
        iris_pull_allgather_moe_inputs,
    )
    from tokenspeed_kernel.ops.communication._iris.reduce_scatter import (
        iris_pull_reduce_scatter,
    )
    from tokenspeed_kernel.ops.moe import routed_input_scale_rmsnorm_sum
    from tokenspeed_kernel.ops.residual import (
        post_norm_residual_pre_norm_bf16,
        residual_gate_coefficients,
    )
    from utils import assert_no_triton_compile

    assert routing in ("ep", "tp")
    all_rows = (192, 193, 224, 256, 258, 320)
    # 1024 rows of producer buffer: up to 512 rows may skip the exit waits.
    state = prepare_muse_communication(
        group=dist.group.WORLD,
        rank_in_group=rank,
        staged_max_numel=0,
        producer_direct_max_numel=1024 * 8192,
        enable_lamport=False,
        owned_route_max_rows=max(all_rows) if routing == "tp" else 0,
        intermediate_gather_max_rows=0,
        int8_payloads=False,
        all_reduce=None,
        device=device,
    )
    if not state.can_use_owned_rows(max(all_rows)):
        return
    for rows in all_rows:
        assert state.can_skip_owned_exit_waits(rows), rows
    assert not state.can_skip_owned_exit_waits(640)
    # As serving startup does: the eager exit-free layers below then compile
    # no collective variant on the forward thread.
    state.warmup_owned_rows(packet_norm=None)
    nan = float("nan")
    generator = torch.Generator(device=device).manual_seed(11)
    post_weight = torch.randn(8192, device=device, generator=generator).bfloat16() * 0.1
    pre_weight = torch.randn(8192, device=device, generator=generator).bfloat16()
    alpha, beta = residual_gate_coefficients(
        torch.randn(8192, device=device, generator=generator).bfloat16(), 0.3, 1e-3
    )

    def owned(rows):
        """This rank's owned rows and how many of them are real tokens."""
        local_rows = (rows + world_size - 1) // world_size
        return local_rows, min(local_rows, max(0, rows - rank * local_rows))

    def make_inputs(rows):
        local_rows, _ = owned(rows)
        return {
            "rows": rows,
            "attention": torch.empty(2, rows, 8192, device=device).bfloat16(),
            "stream": torch.empty(local_rows, 8192, device=device),
            "ids": torch.empty(local_rows, 8, dtype=torch.int32, device=device),
            "weights": torch.empty(local_rows, 8, device=device),
            "route_scale": torch.empty(8, device=device).bfloat16(),
            "route_map": torch.arange(rows * 8, dtype=torch.int32, device=device),
            "norm": torch.empty(4096, device=device).bfloat16(),
        }

    def update(item, step):
        rows = item["rows"]
        # Each rank's own partials and owned rows, fresh every step.
        values = torch.Generator(device=device).manual_seed(
            (rows * 131 + step) * world_size + rank
        )
        item["attention"].copy_(
            torch.randn(item["attention"].shape, device=device, generator=values)
        )
        item["stream"].copy_(
            torch.randn(item["stream"].shape, device=device, generator=values)
        )
        item["ids"].copy_(
            torch.randint(0, 256, item["ids"].shape, device=device, generator=values)
        )
        item["weights"].copy_(
            torch.rand(item["weights"].shape, device=device, generator=values)
        )
        item["route_scale"].copy_(torch.randn(8, device=device, generator=values) * 0.5)
        item["norm"].copy_(torch.randn(4096, device=device, generator=values) * 0.25)

    def boundary(stream, branch, pre, out):
        args = (stream, branch, post_weight, 1e-6, 1.0, alpha, beta, pre,
                1e-6, 1.0, False, None, 1)  # fmt: skip
        if out is None:
            return post_norm_residual_pre_norm_bf16(*args)
        return post_norm_residual_pre_norm_bf16(*args, pre_bf16_out=out)

    def delay(rows, point):
        if rank == (rows // 32 + point) % world_size:
            torch.cuda._sleep(20000)

    def experts(item, moe_rows, weights, exit_wait):
        """Complete this rank's owned rows of weighted route sums, [local, 4096]."""
        rows = item["rows"]
        local_rows, _ = owned(rows)
        scale = item["route_scale"].view(1, 8, 1)
        if routing == "ep":
            # Every rank's routes for every token; owners sum the ranks' sums.
            routes = (moe_rows.unsqueeze(1) * scale).reshape(rows * 8, 4096)
            routed = state.reduce_scatter_owned_routed_rmsnorm_sum(
                routes,
                item["route_map"],
                rows,
                8,
                weights,
                item["norm"],
                1e-6,
                1.0,
                payload="bf16",
                exit_wait=exit_wait,
            )
            assert routed is not None
            return routed
        # Expert TP: the experts write route partials into the route staging.
        staged = state.acquire_owned_route_input(rows)
        torch.mul(moe_rows.unsqueeze(1), scale, out=staged.view(rows, 8, 4096))
        routes = state.reduce_scatter_owned_routes(
            staged, None, rows, exit_wait=exit_wait
        )
        first = rank * local_rows
        owner_weights = weights[first : first + local_rows]
        if owner_weights.shape[0] < local_rows:
            owner_weights = torch.nn.functional.pad(
                owner_weights, (0, 0, 0, local_rows - owner_weights.shape[0])
            )
        return routed_input_scale_rmsnorm_sum(
            routes, owner_weights, item["norm"], 1e-6, 1.0, False, None
        )

    def layers(item, exit_free):
        """Two layers in MuseSparkDecoderLayer's owned decode order; exit_free
        drops the waits and lets the boundary write the gather's source, as
        the model does when can_skip_owned_exit_waits holds. Each poison
        write lands at the earliest point the protocol lets this rank write
        that region: a peer still reading it would gather NaN."""
        rows = item["rows"]
        exit_wait = not exit_free
        local_rows, valid_rows = owned(rows)
        producer = state.all_reduce.producer.data
        stream = item["stream"]
        gathered = None
        outputs = []
        for layer in range(2):
            partial = state.all_reduce.acquire_outputs(((rows, 8192),))[0]
            if layer == 0:
                partial.copy_(item["attention"][0])
            else:
                torch.mul(gathered, item["attention"][1], out=partial)
            delay(rows, layer)
            attention = state.reduce_scatter_owned_rows(
                partial, payload="bf16", exit_wait=exit_wait
            )
            moe_input = attention[:, :4096] * attention[:, 4096:]
            moe_rows, ids, weights = state.gather_owned_moe_inputs(
                moe_input,
                item["ids"],
                item["weights"],
                rows,
                valid_rows,
                exit_wait=exit_wait,
                packet_norm=None,
            )
            # The attention source, closed by the MoE-input gather's entry.
            producer[: rows * 8192].fill_(nan)
            delay(rows, layer + 2)
            routed = experts(item, moe_rows, weights, exit_wait)
            # The MoE packet, closed by the expert reduce-scatter's entry.
            branch = state.acquire_owned_post_expert_output(rows, 8192)
            branch.fill_(nan)
            branch[:, :4096].copy_(routed)
            branch[:, 4096:].copy_(routed * 0.5)
            # EP sums borrow pull scratch, which the next layer reuses.
            outputs += [moe_rows, ids, weights, routed.clone()]
            if layer == 1:
                # The last layer has no next input; the forward's final gather
                # waits at exit.
                stream, _ = boundary(stream, branch, None, None)
                break
            delay(rows, layer + 1)
            if exit_free:
                stream, next_input = boundary(
                    stream, branch, pre_weight, state.acquire_owned_gather_source(rows)
                )
                gathered = state.all_gather_owned_rows(
                    next_input, rows, True, exit_wait=False
                )
            else:
                stream, next_input = boundary(stream, branch, pre_weight, None)
                gathered = state.all_gather_owned_rows(
                    next_input, rows, False, exit_wait=True
                )
            # The expert reduce-scatter's source, closed by the row gather's
            # entry: the routed sums or the route staging.
            producer.fill_(nan)
            if routing == "tp":
                state.owned_route_input.fill_(nan)
            outputs.append(gathered)
        outputs.append(
            state.all_gather_owned_rows(stream.bfloat16(), rows, False, exit_wait=True)
        )
        outputs.append(stream)
        return outputs

    def bits(value):
        return value.view({1: torch.uint8, 2: torch.int16, 4: torch.int32}[
            value.element_size()
        ])  # fmt: skip

    def assert_same(actual, expected, context):
        for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
            assert torch.equal(bits(got), bits(want)), (context, index)
        # The waiting path never reads poison; neither may the other.
        assert not expected[-2].isnan().any(), context

    # Contention for the eager exit-free runs: every rank but one keeps a side
    # stream copying, so its collectives' reads run slower and later than the
    # remaining rank's local writes.
    hog = torch.empty(64 << 20, dtype=torch.uint8, device=device)
    hog_copy = torch.empty_like(hog)
    side = torch.cuda.Stream(device=device)

    def contended_layers(item):
        side.wait_stream(torch.cuda.current_stream())
        if rank != item["rows"] % world_size:
            with torch.cuda.stream(side):
                for _ in range(16):
                    hog_copy.copy_(hog)
        outputs = layers(item, exit_free=True)
        torch.cuda.current_stream().wait_stream(side)
        return outputs

    inputs = {rows: make_inputs(rows) for rows in all_rows}
    # Sensitivity: a peer that reads poison shows it. NaN in rank 0's source
    # rows reaches every owner's sums, and NaN in rank 0's gather source
    # reaches every rank's gathered rows.
    item = inputs[192]
    update(item, 0)
    local_rows, valid_rows = owned(192)
    partial = state.all_reduce.acquire_outputs(((192, 8192),))[0]
    partial.copy_(item["attention"][0])
    if rank == 0:
        partial[:, :64].fill_(nan)
    reduced = state.reduce_scatter_owned_rows(partial, payload="bf16", exit_wait=True)
    assert reduced[:valid_rows, :64].isnan().all()
    assert not reduced[:, 64:].isnan().any()
    source = state.acquire_owned_gather_source(192)
    source.copy_(item["stream"])
    if rank == 0:
        source[:, :64].fill_(nan)
    # Ordinary stores: the gather publishes them with a release.
    gathered = state.all_gather_owned_rows(source, 192, False, exit_wait=True)
    assert gathered[:local_rows, :64].isnan().all()
    assert not gathered[local_rows:].isnan().any()
    assert not gathered[:, 64:].isnan().any()
    torch.cuda.synchronize()
    dist.barrier()

    # Eager: the exit-free layers match the waiting layers on the same state.
    # The waiting run compiles the variants it shares with them (the last
    # layer's waiting gather); the warmup above compiled the rest.
    for rows in all_rows:
        update(inputs[rows], 0)
        expected = layers(inputs[rows], exit_free=False)
        with assert_no_triton_compile(
            iris_pull_reduce_scatter,
            iris_pull_allgather_moe_inputs,
            iris_pull_allgather_rows,
        ):
            actuals = (
                layers(inputs[rows], exit_free=True),
                contended_layers(inputs[rows]),
            )
        for actual in actuals:
            assert_same(actual, expected, ("eager", rows))
    torch.cuda.synchronize()
    dist.barrier()
    # Counters near the wrap; every rank alike.
    state.row_gather_flags.fill_(2**32 - 2)
    state.row_scatter_flags.fill_(2**32 - 2)
    if routing == "tp":
        state.owned_route_scatter_flags.fill_(2**32 - 2)
    torch.cuda.synchronize()
    dist.barrier()
    graphs, captured = {}, {}
    for rows in all_rows:
        graphs[rows] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[rows]):
            captured[rows] = layers(inputs[rows], exit_free=True)
    # Replays change the rows from launch to launch with no host wait between.
    orders = (
        all_rows,
        (320, 193, 256, 192, 258, 224),
        (258, 224, 320, 193, 192, 256),
    )
    for step, order in enumerate(orders, start=1):
        expected = {}
        for rows in order:
            update(inputs[rows], step)
            expected[rows] = layers(inputs[rows], exit_free=False)
        for rows in order:
            graphs[rows].replay()
        for rows in order:
            assert_same(captured[rows], expected[rows], ("replay", step, rows))
    # 200 back-to-back replays: no rank may wait forever on a peer.
    for replay in range(200):
        graphs[all_rows[(replay * 5) % len(all_rows)]].replay()
    done = torch.cuda.Event()
    done.record()
    deadline = time.monotonic() + 300
    while not done.query():
        assert time.monotonic() < deadline, "owned-row replays deadlocked"
        time.sleep(0.01)
    for rows in all_rows:
        assert_same(captured[rows], expected[rows], ("back-to-back", rows))
    torch.cuda.synchronize()
    dist.barrier()

    # The state refuses a sequence that writes an open source, before any
    # launch, so every rank raises alike and stays in step.
    item = inputs[192]
    local_rows, valid_rows = owned(192)
    state.gather_owned_moe_inputs(
        item["stream"][:, :4096].bfloat16().contiguous(),
        item["ids"],
        item["weights"],
        192,
        valid_rows,
        exit_wait=False,
        packet_norm=None,
    )
    with pytest.raises(RuntimeError, match="skipped its exit wait"):
        state.acquire_owned_post_expert_output(192, 8192)
    with pytest.raises(RuntimeError, match="skipped its exit wait"):
        state.gather_owned_moe_inputs(
            item["stream"][:, :4096].bfloat16().contiguous(),
            item["ids"],
            item["weights"],
            192,
            valid_rows,
            exit_wait=True,
            packet_norm=None,
        )
    with pytest.raises(ValueError, match="without its exit wait"):
        state.all_gather_owned_rows(
            state.all_reduce.producer.data[: local_rows * 8192].view(local_rows, 8192),
            192,
            False,
            exit_wait=False,
        )
    # A waiting collective closes the open source.
    partial = state.all_reduce.acquire_outputs(((192, 8192),))[0]
    partial.copy_(item["attention"][0])
    state.reduce_scatter_owned_rows(partial, payload="bf16", exit_wait=True)
    state.acquire_owned_post_expert_output(192, 8192).zero_()
    torch.cuda.synchronize()
    dist.barrier()


_MUSE_REPLAY_CHECKS = (
    pytest.param(
        partial(_muse_boundary_worker, sharded=False), "nccl", id="boundary_push"
    ),
    pytest.param(
        partial(_muse_boundary_worker, sharded=True), "nccl", id="boundary_scatter"
    ),
    pytest.param(_muse_collective_policy_worker, "nccl", id="collective_policy"),
    pytest.param(_muse_pull_warmup_worker, "nccl", id="pull_warmup"),
    pytest.param(_muse_owned_packet_worker, "gloo", id="owned_packets"),
    pytest.param(
        _muse_owned_fused_rmsnorm_mxfp4_topk_worker,
        "gloo",
        id="owned_fused_rmsnorm_mxfp4_topk",
    ),
    pytest.param(_muse_routed_lamport_worker, "nccl", id="routed_lamport"),
    pytest.param(_muse_lamport_gather_mxfp4_worker, "nccl", id="lamport_gather_mxfp4"),
    pytest.param(
        _muse_lamport_gather_mxfp4_topk_worker,
        "nccl",
        id="lamport_gather_mxfp4_topk",
    ),
    pytest.param(_muse_route_and_quantize_worker, "nccl", id="route_and_quantize"),
    pytest.param(_muse_decode_step_lamport_worker, "nccl", id="decode_step_lamport"),
    pytest.param(_muse_moetail_worker, "nccl", id="moetail"),
    pytest.param(
        partial(_muse_sliding_attention_tail_worker, first_epoch=0),
        "nccl",
        id="sliding_attention_tail",
    ),
    pytest.param(
        partial(_muse_sliding_attention_tail_worker, first_epoch=2**31 - 2),
        "nccl",
        id="sliding_attention_tail_epoch_wrap",
    ),
    pytest.param(_muse_lamport_payload_worker, "nccl", id="lamport_payloads"),
    pytest.param(_muse_int8_block16_payload_worker, "nccl", id="int8_block16_payloads"),
    pytest.param(
        _muse_lamport_two_shot_order_worker, "nccl", id="lamport_two_shot_order"
    ),
    pytest.param(_muse_owned_stream_tap_worker, "nccl", id="owned_stream_taps"),
    pytest.param(
        partial(_muse_owned_exit_free_layer_worker, routing="ep"),
        "nccl",
        id="owned_exit_free_layers",
    ),
    pytest.param(
        partial(_muse_owned_exit_free_layer_worker, routing="tp"),
        "nccl",
        id="owned_exit_free_tp_layers",
    ),
    pytest.param(_muse_tp_route_scatter_worker, "nccl", id="tp_route_scatter"),
    pytest.param(_muse_tp_column_routes_worker, "nccl", id="tp_column_routes"),
    pytest.param(
        _muse_intermediate_exchange_worker, "nccl", id="intermediate_exchange"
    ),
    pytest.param(
        partial(
            _muse_routed_twoshot_warmup_worker,
            max_rows=256,
            other_heap_bytes=0,
            owned_rows=None,
        ),
        "nccl",
        id="routed_lamport_small_heap",
    ),
    pytest.param(
        partial(
            _muse_routed_twoshot_warmup_worker,
            max_rows=512,
            other_heap_bytes=2 << 30,
            owned_rows=192,
        ),
        "nccl",
        id="routed_lamport_shared_heap",
    ),
    pytest.param(
        _muse_moetail_shared_heap_worker, "nccl", id="mlp_boundary_shared_heap"
    ),
)
# At TP4 these checks only build the state, as every other TP4 check does: the
# route scatter returns, and the sliding tail's one TP4 assertion (no tail
# region) does not depend on its first epoch.
_MUSE_TP8_ONLY_CHECKS = {
    "tp_route_scatter",
    "sliding_attention_tail_epoch_wrap",
    "mlp_boundary_shared_heap",
}
_MUSE_TP4_ONLY_CHECKS = {"routed_lamport_small_heap", "routed_lamport_shared_heap"}


@pytest.mark.parametrize(
    "world_size,check,backend",
    [
        pytest.param(world_size, *case.values, id=f"{world_size}-{case.id}")
        for world_size in (4, 8)
        for case in _MUSE_REPLAY_CHECKS
        if (world_size == 8 or case.id not in _MUSE_TP8_ONLY_CHECKS)
        and (world_size == 4 or case.id not in _MUSE_TP4_ONLY_CHECKS)
    ],
)
def test_muse_collective_replay(check, backend, world_size):
    skip_if_unsupported(world_size, "Muse collective replay")
    if not current_platform().is_cdna4:
        pytest.skip("Muse collectives require CDNA4")
    spawn_and_collect(
        _communication_worker,
        (world_size, get_open_port(), check, backend),
        world_size,
    )


def test_muse_tp4_route_and_quantize_release():
    skip_if_unsupported(4, "Muse route and quantize release")
    if not current_platform().is_cdna4:
        pytest.skip("Muse collectives require CDNA4")
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        spawn_and_collect(
            _communication_worker,
            (4, get_open_port(), _muse_route_and_quantize_release_worker, "nccl"),
            4,
        )


def _int8_block16_payloads(seed):
    """Payload families [4096, 2048] (BF16), all from one generator: Gaussian,
    Student t with 3 degrees of freedom (a Gaussian over the root of a scaled
    chi-square), Gaussian with sparse 100x outliers, and exact ties / zeros."""
    generator = torch.Generator().manual_seed(seed)
    gauss = torch.randn(4096, 2048, generator=generator)
    chi2 = (torch.randn(3, 4096, 2048, generator=generator) ** 2).sum(0)
    t3 = torch.randn(4096, 2048, generator=generator) / torch.sqrt(chi2 / 3)
    outliers = gauss.clone()
    outliers[torch.rand(4096, 2048, generator=generator) < 1e-3] *= 100.0
    ties = torch.zeros(64, 2048)
    ties[:, 0::16] = 127.0
    ties[:, 1::16] = 2.5
    ties[:, 2::16] = -3.5
    return {
        name: x.bfloat16()
        for name, x in (
            ("gaussian", gauss),
            ("student-t3", t3),
            ("gauss+outliers", outliers),
            ("ties/zeros", ties),
        )
    }


def _int8_block16_reference(x):
    """The definition: per 16 elements scale = max|x| / 127 (1e-30 / 127 for an
    all-zero block), codes = rint(x / scale) clamped to [-127, 127] as INT8.
    Returns (codes, scales)."""
    blocks = x.reshape(-1, 16).float()
    scales = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 127.0
    codes = torch.round(blocks / scales).clamp(-127.0, 127.0).to(torch.int8)
    return codes.reshape(-1), scales.reshape(-1)


def test_route_and_quantize_declines_router_configs_it_cannot_tile(monkeypatch):
    if not current_platform().is_cdna4:
        pytest.skip("The Muse pre-expert fold requires CDNA4")
    from tokenspeed_kernel.ops.communication._iris.muse_spark import pre_expert

    shape = (1024, 8192, 256)
    key = (256, 8192)
    configs = dict(pre_expert._PREFERRED_SPLITK_CONFIGS[key])
    assert pre_expert.supports_parts(64, *shape)
    assert pre_expert.supports_parts(96, *shape)
    # 16 column tiles times 24 K slices leave some of the 256 router programs
    # without a tile.
    monkeypatch.setitem(
        pre_expert._PREFERRED_SPLITK_CONFIGS, key, {**configs, 64: (16, 16, 24, 4, 1)}
    )
    assert not pre_expert.supports_parts(64, *shape)
    assert pre_expert.supports_parts(96, *shape)
    # 64-row tiles pad 96 rows to 128, past the 96 rows of the parts scratch.
    monkeypatch.setitem(
        pre_expert._PREFERRED_SPLITK_CONFIGS, key, {**configs, 96: (64, 16, 16, 4, 2)}
    )
    assert not pre_expert.supports_parts(96, *shape)
    assert pre_expert.supports_parts(64, *shape)


def test_int8_block16_encode_matches_the_reference_bit_for_bit():
    """Codes and scales equal the reference encoder bit for bit on four
    payload families; with them the decoded payload is determined."""
    from tokenspeed_kernel.ops.communication._iris.payload import (
        encode_int8_block16,
    )

    for name, x in _int8_block16_payloads(2026).items():
        codes, scales = _int8_block16_reference(x)
        device_codes = torch.empty(x.numel(), dtype=torch.int8, device="cuda")
        device_scales = torch.empty(x.numel() // 16, dtype=torch.float32, device="cuda")
        encode_int8_block16[(-(-x.numel() // 4096),)](
            x.cuda(), device_codes, device_scales, x.numel(), BLOCK=4096
        )
        assert torch.equal(device_codes.cpu(), codes), name
        assert torch.equal(
            device_scales.cpu().view(torch.int32), scales.view(torch.int32)
        ), name


def test_int8_block16_encode_indexes_past_2_31_elements():
    """The encode's program bases are 64-bit: the far end of a payload past
    2^31 elements encodes to the reference's codes and scales.

    The Iris state refuses a producer this large, so serving never reaches
    it; the test guards the kernel's own offset arithmetic, which must not
    depend on that refusal.
    """
    from tokenspeed_kernel.ops.communication._iris.payload import (
        encode_int8_block16,
    )

    elements = 2**31 + 4096
    x = torch.zeros(elements, dtype=torch.bfloat16, device="cuda")
    tail = torch.randn(4096, generator=torch.Generator().manual_seed(31)).bfloat16()
    x[-4096:] = tail.cuda()
    codes = torch.empty(elements, dtype=torch.int8, device="cuda")
    scales = torch.empty(elements // 16, dtype=torch.float32, device="cuda")
    encode_int8_block16[(-(-elements // 4096),)](x, codes, scales, elements, BLOCK=4096)
    want_codes, want_scales = _int8_block16_reference(tail)
    assert torch.equal(codes[-4096:].cpu(), want_codes)
    assert torch.equal(
        scales[-256:].cpu().view(torch.int32), want_scales.view(torch.int32)
    )
    assert bool((want_codes != 0).any())


def _muse_owned_mlp_boundary_allgather_worker(
    rank: int, world_size: int, device: torch.device
) -> None:
    from tokenspeed_kernel.ops.communication._iris.muse_spark.all_gather import (
        iris_fused_owned_mlp_boundary_allgather_rows,
    )
    from tokenspeed_kernel.ops.communication.iris import reserve_iris_heap
    from tokenspeed_kernel.ops.residual import post_norm_residual_pre_norm_bf16
    from utils import assert_no_triton_compile

    # Triton keys a tensor on whether its storage fits a 2 GiB buffer. Other
    # collectives can take the shared heap, and with it the producer, past that.
    reserve_iris_heap("other_collectives", 2 << 30)
    state = _muse_state(rank, device, 1024, True)
    assert state.all_reduce.producer.data.untyped_storage().nbytes() > 2**31 - 1
    width = 8192
    gen = torch.Generator(device="cpu").manual_seed(9001)
    post_w = (torch.randn(width, generator=gen) * 0.2).to(device, torch.bfloat16)
    pre_w = (torch.randn(width, generator=gen) * 0.2).to(device, torch.bfloat16)
    alpha = (torch.randn(width, generator=gen) * 0.2 + 0.5).to(device, torch.float32)
    beta = (torch.randn(width, generator=gen) * 0.2 + 0.5).to(device, torch.float32)

    over_rows = 64 * world_size + 1
    over_local = (over_rows + world_size - 1) // world_size
    assert not state.can_fuse_owned_mlp_boundary_all_gather(
        torch.empty((over_local, width), dtype=torch.float32, device=device),
        torch.empty((over_local, width), dtype=torch.bfloat16, device=device),
        post_w,
        alpha,
        beta,
        pre_w,
        over_rows,
    )

    state.warmup_owned_rows(packet_norm=None)

    def make_case(rows: int):
        local_rows = (rows + world_size - 1) // world_size
        stream = torch.empty((local_rows, width), dtype=torch.float32, device=device)
        branch = torch.empty((local_rows, width), dtype=torch.bfloat16, device=device)
        return rows, local_rows, stream, branch

    cases = [make_case(r) for r in (192, 193, 208, 224, 240, 248, 64 * world_size)]

    def fill(case, step: int):
        rows, local_rows, stream, branch = case
        g = torch.Generator(device="cpu").manual_seed(12000 + rows * 17 + step * 97)
        full_s = (torch.randn((world_size * local_rows, width), generator=g) * 0.3).to(
            device, torch.float32
        )
        full_b = (torch.randn((world_size * local_rows, width), generator=g) * 0.3).to(
            device, torch.bfloat16
        )
        first = rank * local_rows
        stream.copy_(full_s[first : first + local_rows])
        branch.copy_(full_b[first : first + local_rows])
        return full_s, full_b

    def run_fused(case, exit_wait: bool):
        rows, _, stream, branch = case
        return state.fuse_owned_mlp_boundary_all_gather(
            stream,
            branch,
            post_w,
            1e-6,
            1.0,
            alpha,
            beta,
            pre_w,
            1e-6,
            1.0,
            rows,
            exit_wait=exit_wait,
        )

    def check(case, outputs, full_s, full_b):
        rows, local_rows, _, _ = case
        act_s, act_full = outputs
        ref_s_all, ref_pre_all = post_norm_residual_pre_norm_bf16(
            full_s,
            full_b,
            post_w,
            1e-6,
            1.0,
            alpha,
            beta,
            pre_w,
            1e-6,
            1.0,
            False,
            None,
            1,
        )
        first = rank * local_rows
        assert torch.equal(
            act_s.view(torch.int32),
            ref_s_all[first : first + local_rows].view(torch.int32),
        )
        assert torch.equal(
            act_full.view(torch.int16), ref_pre_all[:rows].view(torch.int16)
        )

    prod = state.all_reduce.producer.data[: cases[0][0] * width].view(
        cases[0][0], width
    )
    prod.zero_()
    with assert_no_triton_compile(iris_fused_owned_mlp_boundary_allgather_rows):
        for case in cases:
            full_s, full_b = fill(case, 0)
            rows, local_rows, stream, branch = case
            # The owned experts leave the branch in the producer, whose storage
            # is past 2 GiB: the served form, checked bit for bit.
            served = state.acquire_owned_post_expert_output(rows, width)
            served.copy_(branch)
            for exit_wait in (True, False):
                outputs = run_fused((rows, local_rows, stream, served), exit_wait)
                check(case, outputs, full_s, full_b)
            state.reduce_scatter_owned_rows(prod, payload="bf16", exit_wait=True)

    # Compile for the plain tensors before the capture.
    run_fused(cases[0], exit_wait=True)
    state.row_gather_flags.fill_(2**32 - 2)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_outputs = [run_fused(case, exit_wait=True) for case in cases]
    for step in range(4):
        refs = [fill(case, step + 1) for case in cases]
        if rank == step % world_size:
            torch.cuda._sleep(10000)
        graph.replay()
        for case, outputs, (full_s, full_b) in zip(
            cases, graph_outputs, refs, strict=True
        ):
            check(case, outputs, full_s, full_b)
    torch.cuda.synchronize()


# Both owned-row fusions serve TP4 only; the TP8 gate is checked with the
# fused MoE input gather.
@pytest.mark.parametrize("world_size", [4])
def test_muse_owned_mlp_boundary_allgather_replay(world_size: int) -> None:
    """Fused owned-row MLP boundary + all-gather matches unfused bit-for-bit under graph replay."""
    skip_if_unsupported(world_size, "Muse fused owned MLP boundary all-gather")
    spawn_and_collect(
        _communication_worker,
        (
            world_size,
            get_open_port(),
            _muse_owned_mlp_boundary_allgather_worker,
            "nccl",
        ),
        world_size,
    )


def _muse_owned_layer_fusions_worker(
    rank: int, world_size: int, device: torch.device
) -> None:
    """Both owned-row fusions on one MuseIrisState, against the separate kernels.

    Covers:
    - Decode rows 192 to 256 without exit waits in graph replay: fused MoE input
      gather, reduce-scatter, fused MLP boundary and row gather, reduce-scatter,
      then a final layer without a next input norm and its waiting gather.
    - Short prefills with exit waits: both fused up to 64 rows a rank, only the
      MoE input gather up to 128 rows a rank, and neither above that.
    - No compilation after warmup_owned_rows() at any row count.
    - The exact valid_rows check, epoch wrap and rank skew.
    """
    from tokenspeed_kernel.ops.communication._iris.muse_spark.all_gather import (
        iris_fused_owned_mlp_boundary_allgather_rows,
        iris_fused_rmsnorm_mxfp4_topk_allgather_moe_inputs,
    )
    from tokenspeed_kernel.ops.moe import moe_topk
    from tokenspeed_kernel.ops.quantization import rmsnorm_mxfp4_quant
    from tokenspeed_kernel.ops.residual import post_norm_residual_pre_norm_bf16
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.scale_layout import (
        swizzle_cdna4_mxfp4_scale,
    )
    from utils import assert_no_triton_compile

    # Size producer half > 640 * 8192 so all fallback and exit_wait=False
    # buffer regions match serving's non-overlapping layout.
    state = _muse_state(rank, device, 2048, True)
    width = 8192
    inter = 4096
    experts = 256
    topk = 8

    gen = torch.Generator(device="cpu").manual_seed(9002)
    moe_norm_w = (torch.randn(inter, generator=gen) * 0.2).to(device, torch.bfloat16)
    bias = (torch.randn(experts, generator=gen) * 0.1).to(device, torch.float32)
    post_w = (torch.randn(width, generator=gen) * 0.2).to(device, torch.bfloat16)
    pre_w = (torch.randn(width, generator=gen) * 0.2).to(device, torch.bfloat16)
    alpha = (torch.randn(width, generator=gen) * 0.2 + 0.5).to(device, torch.float32)
    beta = (torch.randn(width, generator=gen) * 0.2 + 0.5).to(device, torch.float32)

    # 1. The final layer has no next input norm, so its boundary does not fuse.
    #    The fused gather keeps gather_owned_moe_inputs' exact valid_rows check.
    assert not state.can_fuse_owned_mlp_boundary_all_gather(
        torch.empty((52, width), dtype=torch.float32, device=device),
        torch.empty((52, width), dtype=torch.bfloat16, device=device),
        post_w,
        alpha,
        beta,
        None,
        208,
    )
    bad_rows = 208
    bad_local = (bad_rows + world_size - 1) // world_size
    bad_in = torch.empty((bad_local, inter), dtype=torch.bfloat16, device=device)
    bad_logits = torch.empty((bad_local, experts), dtype=torch.float32, device=device)
    with pytest.raises(AssertionError):
        state.gather_owned_rmsnorm_mxfp4_topk_moe_inputs(
            bad_in,
            moe_norm_w,
            1e-6,
            1.0,
            bad_logits,
            bias,
            topk,
            1.0,
            bad_rows,
            bad_local - 1,
            exit_wait=True,
        )

    # 2. Startup warmup compiles both exit-wait variants of both kernels.
    state.warmup_owned_rows(packet_norm=(moe_norm_w, 1e-6, 1.0))

    def make_inputs(rows: int):
        local_rows = (rows + world_size - 1) // world_size
        valid_rows = min(local_rows, max(0, rows - rank * local_rows))
        return {
            "rows": rows,
            "local_rows": local_rows,
            "valid_rows": valid_rows,
            "moe_in": torch.empty(
                (local_rows, inter), dtype=torch.bfloat16, device=device
            ),
            "logits": torch.empty(
                (local_rows, experts), dtype=torch.float32, device=device
            ),
            "stream": torch.empty(
                (local_rows, width), dtype=torch.float32, device=device
            ),
            "branch": torch.empty(
                (local_rows, width), dtype=torch.bfloat16, device=device
            ),
            "moe_rs": torch.zeros((rows, inter), dtype=torch.bfloat16, device=device),
            "attn_rs": torch.zeros((rows, width), dtype=torch.bfloat16, device=device),
        }

    def fill_inputs(item: dict, step: int):
        rows = item["rows"]
        local_rows = item["local_rows"]
        first = rank * local_rows
        g = torch.Generator(device="cpu").manual_seed(58000 + rows * 31 + step * 131)
        full_moe = (
            torch.randn((world_size * local_rows, inter), generator=g) * 0.25
        ).to(device, torch.bfloat16)
        full_logits = (
            torch.randn((world_size * local_rows, experts), generator=g) * 0.5
        ).to(device, torch.float32)
        full_s = (torch.randn((world_size * local_rows, width), generator=g) * 0.25).to(
            device, torch.float32
        )
        full_b = (torch.randn((world_size * local_rows, width), generator=g) * 0.25).to(
            device, torch.bfloat16
        )
        item["moe_in"].copy_(full_moe[first : first + local_rows])
        item["logits"].copy_(full_logits[first : first + local_rows])
        item["stream"].copy_(full_s[first : first + local_rows])
        item["branch"].copy_(full_b[first : first + local_rows])
        return full_moe, full_logits, full_s, full_b

    def ref_gather(full_moe, full_logits, rows: int):
        q_p, q_s = rmsnorm_mxfp4_quant(full_moe[:rows], moe_norm_w, 1e-6, 1.0)
        w, ids = moe_topk(
            router_logits=full_logits[:rows],
            top_k=topk,
            score_function="sigmoid",
            selection_method="topk",
            renormalize=True,
            routed_scaling_factor=1.0,
            correction_bias=bias,
            hash_indices_table=None,
            input_ids=None,
            logical_to_physical_map=None,
            topk_indices_dtype=torch.int32,
            topk_weights_dtype=torch.float32,
            override=None,
            solution=None,
            bias_space="score",
        )
        valid_s = (
            swizzle_cdna4_mxfp4_scale(
                torch.ones((rows, inter // 32), device=device, dtype=torch.uint8)
            )
            .reshape_as(q_s)
            .bool()
        )
        return q_p, q_s, valid_s, ids, w

    def ref_boundary(full_s, full_b, rows: int, local_rows: int):
        first = rank * local_rows
        ref_s, ref_pre = post_norm_residual_pre_norm_bf16(
            full_s,
            full_b,
            post_w,
            1e-6,
            1.0,
            alpha,
            beta,
            pre_w,
            1e-6,
            1.0,
            False,
            None,
            1,
        )
        return ref_s[first : first + local_rows], ref_pre[:rows]

    def check_gather(out, ref):
        (act_p, act_s), act_ids, act_w = out
        ref_p, ref_s, valid_s, ref_ids, ref_w = ref
        assert torch.equal(act_p, ref_p)
        assert torch.equal(act_s[valid_s], ref_s[valid_s])
        assert torch.equal(act_ids, ref_ids)
        assert torch.equal(act_w.view(torch.int32), ref_w.view(torch.int32))

    def check_boundary(out, ref):
        act_s, act_full = out
        ref_s, ref_pre = ref
        assert torch.equal(act_s.view(torch.int32), ref_s.view(torch.int32))
        assert torch.equal(act_full.view(torch.int16), ref_pre.view(torch.int16))

    # 3. Short prefills (exit_wait=True) across the row limits of both fusions.
    prefill_cases = [
        make_inputs(r) for r in (208, 248, 192, 193, 256, 257, 384, 512, 513, 640)
    ]
    with (
        assert_no_triton_compile(iris_fused_rmsnorm_mxfp4_topk_allgather_moe_inputs),
        assert_no_triton_compile(iris_fused_owned_mlp_boundary_allgather_rows),
    ):
        for item in prefill_cases:
            rows = item["rows"]
            full_moe, full_logits, full_s, full_b = fill_inputs(item, 0)
            fuse_gather = state.can_gather_owned_rmsnorm_mxfp4_topk_moe_inputs(
                item["moe_in"], moe_norm_w, bias, experts, topk, rows
            )
            fuse_boundary = state.can_fuse_owned_mlp_boundary_all_gather(
                item["stream"], item["branch"], post_w, alpha, beta, pre_w, rows
            )
            assert fuse_gather == (rows <= 128 * world_size), rows
            assert fuse_boundary == (rows <= 64 * world_size), rows

            if fuse_gather:
                gathered = state.gather_owned_rmsnorm_mxfp4_topk_moe_inputs(
                    item["moe_in"],
                    moe_norm_w,
                    1e-6,
                    1.0,
                    item["logits"],
                    bias,
                    topk,
                    1.0,
                    rows,
                    item["valid_rows"],
                    exit_wait=True,
                )
            else:
                w_loc, ids_loc = moe_topk(
                    router_logits=item["logits"],
                    top_k=topk,
                    score_function="sigmoid",
                    selection_method="topk",
                    renormalize=True,
                    routed_scaling_factor=1.0,
                    correction_bias=bias,
                    hash_indices_table=None,
                    input_ids=None,
                    logical_to_physical_map=None,
                    topk_indices_dtype=torch.int32,
                    topk_weights_dtype=torch.float32,
                    override=None,
                    solution=None,
                    bias_space="score",
                )
                gathered = state.gather_owned_moe_inputs(
                    item["moe_in"],
                    ids_loc,
                    w_loc,
                    rows,
                    item["valid_rows"],
                    exit_wait=True,
                    packet_norm=(moe_norm_w, 1e-6, 1.0),
                )
            check_gather(gathered, ref_gather(full_moe, full_logits, rows))

            if fuse_boundary:
                boundary = state.fuse_owned_mlp_boundary_all_gather(
                    item["stream"],
                    item["branch"],
                    post_w,
                    1e-6,
                    1.0,
                    alpha,
                    beta,
                    pre_w,
                    1e-6,
                    1.0,
                    rows,
                    exit_wait=True,
                )
            else:
                hs_loc, pre_loc = post_norm_residual_pre_norm_bf16(
                    item["stream"],
                    item["branch"],
                    post_w,
                    1e-6,
                    1.0,
                    alpha,
                    beta,
                    pre_w,
                    1e-6,
                    1.0,
                    False,
                    None,
                    1,
                )
                boundary = (
                    hs_loc,
                    state.all_gather_owned_rows(pre_loc, rows, False, exit_wait=True),
                )
            check_boundary(
                boundary, ref_boundary(full_s, full_b, rows, item["local_rows"])
            )

    # 4. Decode without exit waits in graph replay, on the same state: one layer
    #    with both fusions, then a final layer with a waiting stream gather.
    decode_cases = [make_inputs(r) for r in (208, 248, 192, 224, 240, 256)]

    def run_combined_step(item: dict):
        rows = item["rows"]
        gather_a = state.gather_owned_rmsnorm_mxfp4_topk_moe_inputs(
            item["moe_in"],
            moe_norm_w,
            1e-6,
            1.0,
            item["logits"],
            bias,
            topk,
            1.0,
            rows,
            item["valid_rows"],
            exit_wait=False,
        )
        state.reduce_scatter_owned_rows(item["moe_rs"], payload="bf16", exit_wait=False)
        boundary_a = state.fuse_owned_mlp_boundary_all_gather(
            item["stream"],
            item["branch"],
            post_w,
            1e-6,
            1.0,
            alpha,
            beta,
            pre_w,
            1e-6,
            1.0,
            rows,
            exit_wait=False,
        )
        state.reduce_scatter_owned_rows(
            item["attn_rs"], payload="bf16", exit_wait=False
        )
        # Final layer: no next input norm, then the waiting stream gather.
        gather_b = state.gather_owned_rmsnorm_mxfp4_topk_moe_inputs(
            item["moe_in"],
            moe_norm_w,
            1e-6,
            1.0,
            item["logits"],
            bias,
            topk,
            1.0,
            rows,
            item["valid_rows"],
            exit_wait=False,
        )
        state.reduce_scatter_owned_rows(item["moe_rs"], payload="bf16", exit_wait=False)
        final_stream, _ = post_norm_residual_pre_norm_bf16(
            boundary_a[0],
            item["branch"],
            post_w,
            1e-6,
            1.0,
            alpha,
            beta,
            None,
            1e-6,
            1.0,
            False,
            None,
            1,
        )
        final_gathered = state.all_gather_owned_stream_bf16(final_stream, rows)
        return gather_a, boundary_a, gather_b, final_stream, final_gathered

    with (
        assert_no_triton_compile(iris_fused_rmsnorm_mxfp4_topk_allgather_moe_inputs),
        assert_no_triton_compile(iris_fused_owned_mlp_boundary_allgather_rows),
    ):
        # Compile the final layer's separate kernels before the capture.
        fill_inputs(decode_cases[0], 0)
        run_combined_step(decode_cases[0])
        state.row_gather_flags.fill_(2**32 - 2)
        torch.cuda.synchronize()
        dist.barrier()
        graphs = []
        outputs = []
        for item in decode_cases:
            fill_inputs(item, 0)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = run_combined_step(item)
            graphs.append(g)
            outputs.append(out)

        for step in range(4):
            for item, g, out in zip(decode_cases, graphs, outputs, strict=True):
                full_moe, full_logits, full_s, full_b = fill_inputs(item, step + 1)
                if rank == step % world_size:
                    torch.cuda._sleep(10000)
                g.replay()
                gather_a, boundary_a, gather_b, final_stream, final_gathered = out
                rows = item["rows"]
                local_rows = item["local_rows"]
                want_gather = ref_gather(full_moe, full_logits, rows)
                want_boundary = ref_boundary(full_s, full_b, rows, local_rows)
                check_gather(gather_a, want_gather)
                check_boundary(boundary_a, want_boundary)
                check_gather(gather_b, want_gather)
                ref_s_all, _ = post_norm_residual_pre_norm_bf16(
                    full_s,
                    full_b,
                    post_w,
                    1e-6,
                    1.0,
                    alpha,
                    beta,
                    pre_w,
                    1e-6,
                    1.0,
                    False,
                    None,
                    1,
                )
                ref_final_all, _ = post_norm_residual_pre_norm_bf16(
                    ref_s_all,
                    full_b,
                    post_w,
                    1e-6,
                    1.0,
                    alpha,
                    beta,
                    None,
                    1e-6,
                    1.0,
                    False,
                    None,
                    1,
                )
                first = rank * local_rows
                assert torch.equal(
                    final_stream.view(torch.int32),
                    ref_final_all[first : first + local_rows].view(torch.int32),
                )
                assert torch.equal(
                    final_gathered.view(torch.int16),
                    ref_final_all[:rows].to(torch.bfloat16).view(torch.int16),
                )
    torch.cuda.synchronize()


@pytest.mark.parametrize("world_size", [4])
def test_muse_owned_layer_fusions_graph_replay(world_size: int) -> None:
    """Both owned-row fusions match the separate kernels bit for bit in one layer order."""
    skip_if_unsupported(world_size, "Muse owned-row layer fusions")
    spawn_and_collect(
        _communication_worker,
        (
            world_size,
            get_open_port(),
            _muse_owned_layer_fusions_worker,
            "nccl",
        ),
        world_size,
    )
