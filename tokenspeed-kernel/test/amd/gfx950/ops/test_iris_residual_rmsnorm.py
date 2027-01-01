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

"""Row-owned Lamport all-reduce + residual RMSNorm: numerics against the
unfused reduction and norm, mailbox reuse across row counts, interleaving
with another collective on the group, and graph replay under rank skew; the
variant that folds a MoE layer's deferred slot-sum finalize into the read
of the partial; and
the epilogue that also writes the norm output quantized to FP8 per 128 or 32
columns, bitwise the standalone quantizer."""

import socket
import traceback
from contextlib import nullcontext

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the fused reduction targets gfx950"
)

MAX_ROWS = 128
EPS = 1e-5


def _get_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _worker(rank, world_size, port, error_dict):
    try:
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
        dist.init_process_group(
            "nccl",
            init_method=f"tcp://localhost:{port}",
            rank=rank,
            world_size=world_size,
        )
        _check_residual_rmsnorm(rank, world_size, device)
        _check_moe_combine_across_gpus(rank, world_size, device)
        _check_fp8_outputs_across_gpus(rank, world_size, device)
    except Exception:
        error_dict[rank] = traceback.format_exc()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _contribution(base, negative_zero, peer, step):
    values = (base + (peer + 1) * (step + 1) / 8).bfloat16()
    values[:, negative_zero] = -0.0
    return values


def _bf16_steps_apart(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """How many representable BF16 values lie between a and b, elementwise."""

    def ordered(x: torch.Tensor) -> torch.Tensor:
        bits = x.contiguous().view(torch.int16).int()
        return torch.where(bits < 0, -(bits & 0x7FFF), bits)

    return (ordered(a) - ordered(b)).abs()


def _unfused(bases, negative_zero, residual, weight, step, world_size):
    """What the draft runs without the fusion: the group sum in FP32 rank
    order rounded once to BF16 (as the Lamport all-reduces sum), then the
    residual add and RMSNorm launch."""
    from tokenspeed_kernel.ops.layernorm import rmsnorm

    reduced = _contribution(bases, negative_zero, 0, step).float()
    for peer in range(1, world_size):
        reduced += _contribution(bases, negative_zero, peer, step).float()
    return rmsnorm(reduced.bfloat16(), weight, EPS, residual=residual)


def _check_residual_rmsnorm(rank, world_size, device):
    from tokenspeed_kernel.ops.communication.iris import (
        create_iris_state,
        iris_all_reduce,
        iris_lamport_residual_rmsnorm,
        prepare_iris_lamport_residual_rmsnorm,
    )

    all_reduce = create_iris_state(
        group=dist.group.WORLD,
        rank_in_group=rank,
        staged_max_numel=64 * 1024,
        producer_direct_max_numel=8 * 8192,
        dtype=torch.bfloat16,
        heap_size=None,
        device=device,
    )
    torch.manual_seed(7)
    for width in (2048, 7168, 16384):
        # The narrowest and widest rows one launch layout covers, and a row
        # the norm pads to a power of two (Kimi-K3's hidden size).
        state = prepare_iris_lamport_residual_rmsnorm(all_reduce, 16, width)
        negative_zero = torch.zeros(width, dtype=torch.bool, device=device)
        base = torch.randn(9, width, device=device)
        residual = torch.randn(9, width, device=device).bfloat16()
        weight = torch.randn(width, device=device).bfloat16()
        norm_out, residual_out = iris_lamport_residual_rmsnorm(
            state, _contribution(base, negative_zero, rank, 0), residual, weight, EPS
        )
        expected_norm, expected_residual = _unfused(
            base, negative_zero, residual, weight, 0, world_size
        )
        assert torch.equal(residual_out, expected_residual), width
        assert _bf16_steps_apart(norm_out, expected_norm).max() <= 1, width
        torch.cuda.synchronize()
        for mailbox in (state.scatter, state.gather):
            assert torch.all(mailbox.view(torch.int32) == -(1 << 31)), width

    width = 8192
    state = prepare_iris_lamport_residual_rmsnorm(all_reduce, MAX_ROWS, width)
    scatter, gather = state.scatter.data_ptr(), state.gather.data_ptr()
    weight = torch.randn(width, device=device).bfloat16()
    # Fewer rows than ranks, uneven owner blocks, the capacity (every owner
    # spinning at once), and a row count that leaves the last owners empty,
    # in one stream of launches whose owner blocks move between calls.
    rows_sequence = (8, 1, MAX_ROWS, 13, 64, 7, 3)
    bases = [torch.randn(rows, width, device=device) for rows in rows_sequence]
    residuals = [
        torch.randn(rows, width, device=device).bfloat16() for rows in rows_sequence
    ]
    # Some columns send negative zero, which must not read as an empty word.
    negative_zero = torch.zeros(width, dtype=torch.bool, device=device)
    negative_zero[::97] = True
    inputs = [_contribution(base, negative_zero, rank, 0) for base in bases]
    other = torch.full((4, width), float(rank + 1), device=device).bfloat16()

    def sequence():
        outputs = []
        for index, (values, residual) in enumerate(zip(inputs, residuals)):
            outputs.append(
                iris_lamport_residual_rmsnorm(state, values, residual, weight, EPS)
            )
            if index == 2:
                # Another collective on the group in between, as the target's
                # reductions run between the draft's in one stream.
                outputs.append(iris_all_reduce(all_reduce, other.clone(), safe=False))
        return outputs

    def check(outputs, step):
        reduced_other = outputs.pop(3)
        assert torch.all(reduced_other == world_size * (world_size + 1) / 2)
        for base, residual, (norm_out, residual_out) in zip(bases, residuals, outputs):
            expected_norm, expected_residual = _unfused(
                base, negative_zero, residual, weight, step, world_size
            )
            assert torch.equal(residual_out, expected_residual)
            # Only the sum of squares may be accumulated in another order.
            assert _bf16_steps_apart(norm_out, expected_norm).max() <= 1

    check(sequence(), 0)
    torch.cuda.synchronize()
    dist.barrier()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = sequence()
    for step in range(1, 5):
        for base, values in zip(bases, inputs):
            values.copy_(_contribution(base, negative_zero, rank, step))
        # A late rank finds its peers' pushes already waiting, and its own
        # pushes reach peers still polling.
        if rank == step % world_size:
            torch.cuda._sleep(20000)
        graph.replay()
        check(list(outputs), step)
    torch.cuda.synchronize()
    dist.barrier()

    # More row counts on the same mailboxes before the restore check.
    for rows in (5, 100, 16):
        values = torch.ones((rows, width), device=device, dtype=torch.bfloat16)
        iris_lamport_residual_rmsnorm(
            state, values, torch.zeros_like(values), weight, EPS
        )
    torch.cuda.synchronize()
    # Replay and reuse never moved the captured mailboxes.
    assert (state.scatter.data_ptr(), state.gather.data_ptr()) == (scatter, gather)
    # Every consumer restored what it read: no payload word is left behind.
    for mailbox in (state.scatter, state.gather):
        assert torch.all(mailbox.view(torch.int32) == -(1 << 31))
    dist.barrier()


@pytest.mark.parametrize("world_size", [4, 8])
def test_lamport_residual_rmsnorm_matches_the_unfused_path(world_size):
    if world_size > torch.cuda.device_count():
        pytest.skip(f"Need {world_size} GPUs, have {torch.cuda.device_count()}")
    pytest.importorskip("iris")
    error_dict = mp.Manager().dict()
    mp.spawn(
        _worker,
        args=(world_size, _get_open_port(), error_dict),
        nprocs=world_size,
        join=True,
    )
    if error_dict:
        raise RuntimeError("\n".join(f"Rank {r}: {e}" for r, e in error_dict.items()))


# GLM-5's MoE over TP8: top-8 routes and one shared expert a token.
MOE_HIDDEN = 6144
MOE_TOP_K = 8


def _moe_routes(rank, rows, has_shared, device):
    """Rank ``rank``'s deferred MoE routes: token-order route rows (dropped
    routes zero), their weights, and the shared expert's rows or None."""
    g = torch.Generator(device=device).manual_seed(100 * rank + rows)
    route_outputs = torch.randn(
        rows * MOE_TOP_K, MOE_HIDDEN, device=device, generator=g
    ).bfloat16()
    route_outputs[:, ::31] = -0.0
    # Routes to experts outside this rank's range hold zero rows.
    route_outputs[1].zero_()
    route_outputs[-6].zero_()
    route_weights = torch.rand(rows, MOE_TOP_K, device=device, generator=g) * 0.5
    shared_outputs = None
    if has_shared:
        shared_outputs = torch.randn(
            rows, MOE_HIDDEN, device=device, generator=g
        ).bfloat16()
    return route_outputs, route_weights, shared_outputs


def _moe_combine(route_outputs, route_weights, shared_outputs):
    from tokenspeed_kernel.ops.activation.triton import moe_finalize_add_shared

    return moe_finalize_add_shared(
        route_outputs, None, route_weights, shared_outputs, MOE_HIDDEN
    )


def _weighted_routes(rank, rows, nonfinite, device):
    """Route rows that carry their weights, and a shared expert's rows: random
    values beside the zeros of both signs, denormals and exact cancellations
    whose sign a second rounding could change. Rank 1 adds nothing, and the
    first row of the others has no local route. ``nonfinite`` puts NaN and
    infinities of both signs into the last row."""
    g = torch.Generator(device=device).manual_seed(1000 * rank + rows)
    # Zeros, the smallest and largest denormal, the smallest normal, 1, 2**-24.
    bits = [0x0000, 0x0001, 0x007F, 0x0080, 0x3F80, 0x3380]
    special = torch.tensor(bits + [b - 0x8000 for b in bits], device=device)
    special = special.to(torch.int16).view(torch.bfloat16)

    def draw(count):
        shape = (count, MOE_HIDDEN)
        values = torch.randn(shape, device=device, generator=g).bfloat16()
        picks = torch.randint(len(special), shape, device=device, generator=g)
        # Three of four columns, so that some sums hold only special values.
        return torch.where(
            torch.arange(MOE_HIDDEN, device=device) % 4 > 0, special[picks], values
        )

    routes, shared = draw(rows * MOE_TOP_K), draw(rows)
    routes[:MOE_TOP_K] = 0
    if rank == 1:
        routes.zero_()
        shared.zero_()
    if nonfinite:
        # Alone, in two slots, against the shared expert and across ranks.
        last = routes[-MOE_TOP_K:]
        last[2, 0::64] = torch.nan
        last[3, 1::64] = torch.inf
        last[5, 2::64] = -torch.inf
        last[3, 3::64], last[5, 3::64] = torch.inf, -torch.inf
        last[7, 4::64], shared[-1, 4::64] = -torch.inf, torch.inf
        shared[-1, 5::64] = torch.nan
        last[0, 6::64] = torch.inf if rank % 2 else -torch.inf
    return routes, torch.ones(rows, MOE_TOP_K, device=device), shared


def _assert_same_bits(got, want):
    """Equal bits, and NaN in the same places (their payloads may differ)."""
    nan = want.isnan()
    assert torch.equal(got.isnan(), nan)
    assert torch.equal(got.view(torch.int16)[~nan], want.view(torch.int16)[~nan])


def _fold_and_add(route_outputs, shared_outputs):
    """The two launches that the fused combine of weighted rows replaces."""
    from tokenspeed_kernel.ops.moe._triton.block_scaled import _fold_routes

    rows = shared_outputs.shape[0]
    folded = _fold_routes(
        route_outputs,
        None,
        torch.zeros((rows, MOE_TOP_K), device=route_outputs.device, dtype=torch.int32),
        expert_start=0,
        num_experts=1,
        fold_into=None,
    )
    return torch.add(folded.squeeze(1), shared_outputs)


def _check_moe_combine_across_gpus(rank, world_size, device):
    """The folded finalize on real peers: bitwise the finalize launch, then
    the plain fused reduction, with every mailbox word restored."""
    from tokenspeed_kernel.ops.communication.iris import (
        create_iris_state,
        prepare_iris_lamport_residual_rmsnorm,
    )

    all_reduce = create_iris_state(
        group=dist.group.WORLD,
        rank_in_group=rank,
        staged_max_numel=64 * 1024,
        producer_direct_max_numel=8 * 8192,
        dtype=torch.bfloat16,
        heap_size=None,
        device=device,
    )
    state = prepare_iris_lamport_residual_rmsnorm(all_reduce, MAX_ROWS, MOE_HIDDEN)
    weight = torch.randn(MOE_HIDDEN, device=device).bfloat16()
    for has_shared in (True, False):
        for rows in (1, 5, 16, MAX_ROWS):
            routes = _moe_routes(rank, rows, has_shared, device)
            residual = torch.randn(rows, MOE_HIDDEN, device=device).bfloat16()
            dist.broadcast(residual, 0)
            fused = state.run_moe_combine(*routes, residual, weight, EPS)
            unfused = state.run(_moe_combine(*routes), residual, weight, EPS)
            for got, want in zip(fused, unfused, strict=True):
                assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    for rows in range(1, MAX_ROWS + 1):
        nonfinite = rows % 2 == 0
        routes, unit, shared = _weighted_routes(rank, rows, nonfinite, device)
        partial = _fold_and_add(routes, shared)
        assert bool(partial.isnan().any()) == nonfinite
        # A loop boundary finalizes in one launch of its own.
        _assert_same_bits(_moe_combine(routes, unit, shared), partial)
        for scale in (1.0, 0.0):
            residual = scale * torch.randn(rows, MOE_HIDDEN, device=device)
            residual = residual.bfloat16()
            dist.broadcast(residual, 0)
            fused = state.run_moe_combine(routes, unit, shared, residual, weight, EPS)
            unfused = state.run(partial, residual, weight, EPS)
            for got, want in zip(fused, unfused, strict=True):
                _assert_same_bits(got, want)
    torch.cuda.synchronize()
    for mailbox in (state.scatter, state.gather):
        assert torch.all(mailbox.view(torch.int32) == -(1 << 31))
    dist.barrier()


class _MockHeap:
    """One mock rank's symmetric heap: buffers at the same offsets as every
    other rank's, in one allocation of the test's single GPU."""

    def __init__(self, nbytes: int, device: torch.device):
        self.storage = torch.empty(nbytes, dtype=torch.uint8, device=device)
        self.base = self.storage.data_ptr()
        self.used = 0

    def empty(self, shape, dtype):
        nbytes = dtype.itemsize
        for size in shape:
            nbytes *= size
        view = self.storage[self.used : self.used + nbytes].view(dtype).view(shape)
        self.used += -(-nbytes // 256) * 256
        return view


class _MockPeers:
    """The ``IrisGroup`` fields the fused reduction reads, for mock rank
    ``rank`` of the heaps' world."""

    def __init__(self, heaps: list[_MockHeap], rank: int):
        self.ctx = heaps[rank]
        self.rank = rank
        self.world_size = len(heaps)
        addresses = [heap.base for heap in heaps]
        self.addresses = tuple(addresses + [addresses[-1]] * (8 - len(addresses)))


def _check_moe_combine_on_one_gpu(world_size):
    """Mock ranks on one GPU, one stream each (the launches spin on each
    other, so each needs its own hardware queue)."""
    from tokenspeed_kernel.ops.communication._iris.residual_rmsnorm import (
        LamportResidualRMSNorm,
    )
    from tokenspeed_kernel.ops.layernorm import rmsnorm

    device = torch.device("cuda")
    heaps = [_MockHeap(32 << 20, device) for _ in range(world_size)]
    states = [
        LamportResidualRMSNorm(_MockPeers(heaps, rank), 16, MOE_HIDDEN)
        for rank in range(world_size)
    ]
    streams = [torch.cuda.Stream() for _ in range(world_size)]
    weight = torch.randn(MOE_HIDDEN, device=device).bfloat16()

    def on_every_rank(launch):
        torch.cuda.synchronize()
        outputs = []
        for rank in range(world_size):
            with torch.cuda.stream(streams[rank]):
                outputs.append(launch(rank))
        torch.cuda.synchronize()
        return outputs

    for has_shared in (True, False):
        # Fewer rows than ranks, uneven owner blocks, and every owner busy.
        for rows in (1, 6, 16):
            routes = [
                _moe_routes(rank, rows, has_shared, device)
                for rank in range(world_size)
            ]
            partials = [_moe_combine(*r) for r in routes]
            residual = torch.randn(rows, MOE_HIDDEN, device=device).bfloat16()
            fused = on_every_rank(
                lambda rank: states[rank].run_moe_combine(
                    *routes[rank], residual, weight, EPS
                )
            )
            unfused = on_every_rank(
                lambda rank: states[rank].run(partials[rank], residual, weight, EPS)
            )
            reduced = partials[0].float()
            for partial in partials[1:]:
                reduced += partial.float()
            _, expected_residual = rmsnorm(
                reduced.bfloat16(), weight, EPS, residual=residual
            )
            for got, want in zip(fused, unfused, strict=True):
                for a, b in zip(got, want, strict=True):
                    assert torch.equal(a.view(torch.int16), b.view(torch.int16))
                assert torch.equal(got[1], expected_residual)
    for state in states:
        for mailbox in (state.scatter, state.gather):
            assert torch.all(mailbox.view(torch.int32) == -(1 << 31))


# The mock world sizes a one-GPU check runs, in turn, in one fresh process:
# starting the process costs more than a world size's check.
ONE_GPU_WORLD_SIZES = (4, 8)


def _one_gpu_worker(check, error_dict):
    for world_size in ONE_GPU_WORLD_SIZES:
        try:
            check(world_size)
        except Exception:
            error_dict[0] = f"world_size={world_size}\n{traceback.format_exc()}"
            return


def _run_on_one_gpu(check, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    # A fresh process whose runtime gives every mock rank's stream its own
    # hardware queue, for the largest mock world.
    monkeypatch.setenv("GPU_MAX_HW_QUEUES", str(2 * max(ONE_GPU_WORLD_SIZES)))
    context = mp.get_context("spawn")
    error_dict = context.Manager().dict()
    process = context.Process(target=_one_gpu_worker, args=(check, error_dict))
    process.start()
    process.join()
    if error_dict:
        raise RuntimeError(error_dict[0])
    assert process.exitcode == 0


def test_moe_combine_matches_combine_then_reduce_on_one_gpu(monkeypatch):
    _run_on_one_gpu(_check_moe_combine_on_one_gpu, monkeypatch)


def _quantize_reciprocal(values):
    """The standalone token-group quantizer's reciprocal form, one 128-column
    group per program, as the FP8 block-scale GEMM tests launch it."""
    from tokenspeed_kernel.ops.quantization.triton import (
        _fp8_token_group_quantize_kernel,
    )

    rows, width = values.shape
    codes = torch.empty_like(values, dtype=torch.float8_e4m3fn)
    scales = torch.empty(rows, width // 128, device=values.device)
    groups = rows * (width // 128)
    _fp8_token_group_quantize_kernel[(groups,)](
        values,
        codes,
        scales,
        groups,
        128,
        1e-10,
        -448.0,
        448.0,
        BLOCK=128,
        GROUPS_PER_PROGRAM=1,
        USE_RECIPROCAL=True,
        num_warps=1,
    )
    return codes, scales


def _assert_fp8_matches_quantizer(norm_out, codes, scales):
    if scales.dtype == torch.uint8:
        # The kernel an MXFP8 GEMM quantizes its BF16 activations with.
        from tokenspeed_kernel.ops.quantization import quantize_fp8

        want_codes, want_scales = quantize_fp8(
            norm_out, granularity="token_group", group_size=32, scale_encoding="ue8m0"
        )
    else:
        want_codes, want_scales = _quantize_reciprocal(norm_out)
    assert torch.equal(codes.view(torch.uint8), want_codes.view(torch.uint8))
    assert torch.equal(scales.view(torch.uint8), want_scales.view(torch.uint8))


def _fp8_weight(width, device):
    """An RMSNorm weight whose 128-column groups span 2^-8 to 2^4 (their
    32-column quarters another 2^0 to 2^3), so every group gets its own scale,
    with one all-zero group and one below the UE8M0 form's 1e-4 floor."""
    g = torch.Generator(device=device).manual_seed(width)
    weight = torch.randn(width, device=device, generator=g)
    exponents = (torch.arange(width // 128, device=device) % 13 - 8).float()
    weight *= torch.exp2(exponents).repeat_interleave(128)
    weight *= torch.exp2((torch.arange(width, device=device) // 32 % 4).float())
    weight[128:256] = 0
    weight[256:288] *= 1e-6
    return weight.bfloat16()


# Columns per scale of the FP8 outputs; 0 for none.
FP8_GROUPS = (128, 32)


def _empty_outputs(rows, width, fp8, device):
    """Whole ``(norm_out, residual_out, fp8_out, fp8_scales_out)`` outputs,
    the FP8 ones per ``fp8`` columns."""
    norm_out = torch.empty(rows, width, device=device, dtype=torch.bfloat16)
    if not fp8:
        return norm_out, torch.empty_like(norm_out), None, None
    return (
        norm_out,
        torch.empty_like(norm_out),
        torch.empty(rows, width, device=device, dtype=torch.float8_e4m3fn),
        torch.empty(
            (rows, width // fp8),
            device=device,
            dtype=torch.uint8 if fp8 == 32 else torch.float32,
        ),
    )


# Rows per launch of the mock ranks: they share one GPU, whose CUs must hold
# every rank's spinning workgroups at once.
MOCK_WINDOW = 16


def _windowed(launch, outputs, rows):
    """Run ``launch(start, end, **outputs)`` per window of ``MOCK_WINDOW`` rows
    into row windows of ``outputs``, as ``IrisAllReduceResidualRMSNorm`` runs
    the row-owned kernel past its capacity."""
    names = ("norm_out", "residual_out", "fp8_out", "fp8_scales_out")
    for start in range(0, rows, MOCK_WINDOW):
        end = min(start + MOCK_WINDOW, rows)
        launch(
            start,
            end,
            **{
                name: None if out is None else out[start:end]
                for name, out in zip(names, outputs, strict=True)
            },
        )
    return outputs


def _check_fp8_outputs_on_one_gpu(world_size):
    """Both kernels with the FP8 epilogue, on mock ranks: codes and scales
    bitwise the standalone quantizer on the kernel's own BF16 norm output,
    the BF16 outputs bitwise those without the epilogue, and no compile for
    a new row count."""
    from tokenspeed_kernel.ops.communication._iris.residual_rmsnorm import (
        LamportResidualRMSNorm,
        iris_lamport_residual_rmsnorm,
    )
    from tokenspeed_kernel.ops.communication.iris import fp8_group_quantize_into
    from tokenspeed_kernel.ops.quantization.triton import (
        _fp8_token_group_quantize_kernel,
    )
    from utils import assert_no_triton_compile

    device = torch.device("cuda")
    streams = [torch.cuda.Stream() for _ in range(world_size)]

    def on_every_rank(launch):
        torch.cuda.synchronize()
        outputs = []
        for rank in range(world_size):
            with torch.cuda.stream(streams[rank]):
                outputs.append(launch(rank))
        torch.cuda.synchronize()
        return outputs

    def check(launch, rows, width):
        def run(fp8):
            return on_every_rank(
                lambda rank: _windowed(
                    lambda *a, **o: launch(rank, *a, **o),
                    _empty_outputs(rows, width, fp8, device),
                    rows,
                )
            )

        without = run(0)
        for fp8 in FP8_GROUPS:
            for (norm_out, residual_out, codes, scales), plain in zip(
                run(fp8), without, strict=True
            ):
                assert torch.equal(
                    norm_out.view(torch.int16), plain[0].view(torch.int16)
                )
                assert torch.equal(
                    residual_out.view(torch.int16), plain[1].view(torch.int16)
                )
                _assert_fp8_matches_quantizer(norm_out, codes, scales)
                # The quantizer the routes without the epilogue run.
                fallback = _empty_outputs(rows, width, fp8, device)
                fp8_group_quantize_into(norm_out, fallback[2], fallback[3])
                _assert_fp8_matches_quantizer(norm_out, fallback[2], fallback[3])

    # The first row count compiles; the others must not.
    rows_cases = (1, 4, 32, 128)
    kernels = (iris_lamport_residual_rmsnorm, _fp8_token_group_quantize_kernel)
    for width in (MOE_HIDDEN, 2048):
        heaps = [_MockHeap(32 << 20, device) for _ in range(world_size)]
        states = [
            LamportResidualRMSNorm(_MockPeers(heaps, rank), MOCK_WINDOW, width)
            for rank in range(world_size)
        ]
        weight = _fp8_weight(width, device)
        for index, rows in enumerate(rows_cases):
            g = torch.Generator(device=device).manual_seed(rows)
            partials = [
                torch.randn(rows, width, device=device, generator=g).bfloat16()
                for _ in range(world_size)
            ]
            residual = torch.randn(rows, width, device=device, generator=g).bfloat16()
            for partial in partials:
                partial[:, ::37] = -0.0
            if rows > 1:
                # A row that normalizes to zeros: every group at the scale floor.
                for partial in partials:
                    partial[-1] = 0
                residual[-1] = 0

            def plain(rank, start, end, **outputs):
                states[rank].run(
                    partials[rank][start:end],
                    residual[start:end],
                    weight,
                    EPS,
                    **outputs,
                )

            # The first row count warms the kernels.
            with assert_no_triton_compile(*kernels) if index else nullcontext():
                check(plain, rows, width)

    # The MoE combine variant at GLM-5's width, with and without the shared
    # expert.
    heaps = [_MockHeap(32 << 20, device) for _ in range(world_size)]
    states = [
        LamportResidualRMSNorm(_MockPeers(heaps, rank), MOCK_WINDOW, MOE_HIDDEN)
        for rank in range(world_size)
    ]
    weight = _fp8_weight(MOE_HIDDEN, device)
    for has_shared in (True, False):
        for index, rows in enumerate(rows_cases):
            rank_routes = [
                _moe_routes(rank, rows, has_shared, device)
                for rank in range(world_size)
            ]
            residual = torch.randn(rows, MOE_HIDDEN, device=device).bfloat16()

            def moe(rank, start, end, **outputs):
                route_outputs, route_weights, shared_outputs = rank_routes[rank]
                states[rank].run_moe_combine(
                    route_outputs[start * MOE_TOP_K : end * MOE_TOP_K],
                    route_weights[start:end],
                    None if shared_outputs is None else shared_outputs[start:end],
                    residual[start:end],
                    weight,
                    EPS,
                    **outputs,
                )

            # The first row count warms the kernels.
            with assert_no_triton_compile(*kernels) if index else nullcontext():
                check(moe, rows, MOE_HIDDEN)
    torch.cuda.synchronize()
    for state in states:
        for mailbox in (state.scatter, state.gather):
            assert torch.all(mailbox.view(torch.int32) == -(1 << 31))


def test_fp8_outputs_match_the_standalone_quantizer_on_one_gpu(monkeypatch):
    _run_on_one_gpu(_check_fp8_outputs_on_one_gpu, monkeypatch)


def test_fp8_outputs_are_validated():
    from tokenspeed_kernel.ops.communication.iris import check_fp8_group_outputs

    codes = torch.empty(4, 256, dtype=torch.float8_e4m3fn)
    scales = torch.empty(4, 2)
    assert not check_fp8_group_outputs(4, 256, None, None)
    assert check_fp8_group_outputs(4, 256, codes, scales)
    ue8m0 = torch.empty(4, 8, dtype=torch.uint8)
    assert check_fp8_group_outputs(4, 256, codes, ue8m0)
    for bad in (
        (4, 256, codes, None),
        (4, 256, None, scales),
        # Columns that do not split into whole 128-column groups.
        (4, 192, codes[:, :192], scales),
        (4, 256, codes.view(torch.uint8), scales),
        (4, 256, codes, scales.double()),
        (4, 256, codes, torch.empty(2, 4).t()),
        (5, 256, codes, scales),
        # UE8M0 scales come one per 32 columns, FP32 ones per 128.
        (4, 256, codes, ue8m0[:, :2]),
        (4, 256, codes, torch.empty(4, 8)),
    ):
        with pytest.raises(ValueError):
            check_fp8_group_outputs(*bad)


def _check_fp8_outputs_across_gpus(rank, world_size, device):
    """The FP8 outputs through the generic fused all-reduce on real peers:
    windows past the row-owned capacity, the MoE combine, graph replay."""
    from tokenspeed_kernel.ops.communication.iris import (
        create_iris_ar_rmsnorm_state,
        iris_allreduce_residual_rmsnorm,
        iris_moe_combine_allreduce_residual_rmsnorm,
    )

    state = create_iris_ar_rmsnorm_state(
        group=dist.group.WORLD,
        rank_in_group=rank,
        max_token_num=320,
        hidden_dim=MOE_HIDDEN,
        dtype=torch.bfloat16,
    )
    assert state.supports_moe_combine
    weight = _fp8_weight(MOE_HIDDEN, device)

    def reduce(partial, residual, fp8):
        _, _, codes, scales = _empty_outputs(*partial.shape, fp8, device)
        outputs = iris_allreduce_residual_rmsnorm(
            state,
            input_tensor=partial,
            residual=residual,
            weight=weight,
            eps=EPS,
            fp8_out=codes,
            fp8_scales_out=scales,
        )
        return (*outputs, codes, scales)

    for rows in (1, 4, 32, 128, 129, 320):
        g = torch.Generator(device=device).manual_seed(rows)
        residual = torch.randn(rows, MOE_HIDDEN, device=device, generator=g)
        residual = residual.bfloat16()
        partial = _contribution(
            torch.randn(rows, MOE_HIDDEN, device=device, generator=g),
            torch.zeros(MOE_HIDDEN, dtype=torch.bool, device=device),
            rank,
            0,
        )
        routes = _moe_routes(rank, rows, True, device)
        plain = reduce(partial, residual, 0)
        plain_moe = iris_moe_combine_allreduce_residual_rmsnorm(
            state, *routes, residual, weight, EPS
        )
        for fp8 in FP8_GROUPS:
            outputs = reduce(partial, residual, fp8)
            _, _, codes, scales = _empty_outputs(rows, MOE_HIDDEN, fp8, device)
            moe = iris_moe_combine_allreduce_residual_rmsnorm(
                state,
                *routes,
                residual,
                weight,
                EPS,
                fp8_out=codes,
                fp8_scales_out=scales,
            )
            for got, want in ((outputs, plain), ((*moe, codes, scales), plain_moe)):
                for out, expected in zip(got[:2], want[:2], strict=True):
                    assert torch.equal(
                        out.view(torch.int16), expected.view(torch.int16)
                    )
                _assert_fp8_matches_quantizer(got[0], got[2], got[3])

    # Captured with one rank late, replayed without host sync.
    partial = torch.empty(32, MOE_HIDDEN, device=device, dtype=torch.bfloat16)
    residual = torch.randn(32, MOE_HIDDEN, device=device).bfloat16()
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = [reduce(partial, residual, fp8) for fp8 in FP8_GROUPS]
    for replay in range(3):
        partial.copy_(torch.randn(32, MOE_HIDDEN, device=device).bfloat16())
        dist.barrier()
        if rank == replay % world_size:
            torch.cuda._sleep(20000)
        graph.replay()
        torch.cuda.synchronize()
        for norm_out, _, codes, scales in captured:
            _assert_fp8_matches_quantizer(norm_out, codes, scales)
    dist.barrier()


def _check_fp8_outputs_without_the_row_owned_kernel(rank, port, error_dict):
    """A one-rank group, which the row-owned kernel does not serve: the
    staged pull route quantizes its norm output after its launches."""
    try:
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
        dist.init_process_group(
            "nccl", init_method=f"tcp://localhost:{port}", rank=rank, world_size=1
        )
        from tokenspeed_kernel.ops.communication.iris import (
            create_iris_ar_rmsnorm_state,
            iris_allreduce_residual_rmsnorm,
        )

        state = create_iris_ar_rmsnorm_state(
            group=dist.group.WORLD,
            rank_in_group=rank,
            max_token_num=64,
            hidden_dim=MOE_HIDDEN,
            dtype=torch.bfloat16,
        )
        assert state._row_owned is None
        weight = _fp8_weight(MOE_HIDDEN, device)
        for rows, fp8 in ((1, 128), (4, 32), (32, 128), (32, 32)):
            partial = torch.randn(rows, MOE_HIDDEN, device=device).bfloat16()
            residual = torch.randn(rows, MOE_HIDDEN, device=device).bfloat16()
            norm_out, residual_out, codes, scales = _empty_outputs(
                rows, MOE_HIDDEN, fp8, device
            )
            iris_allreduce_residual_rmsnorm(
                state,
                input_tensor=partial,
                residual=residual,
                weight=weight,
                eps=EPS,
                norm_out=norm_out,
                residual_out=residual_out,
                fp8_out=codes,
                fp8_scales_out=scales,
            )
            plain = iris_allreduce_residual_rmsnorm(
                state, input_tensor=partial, residual=residual, weight=weight, eps=EPS
            )
            assert torch.equal(norm_out.view(torch.int16), plain[0].view(torch.int16))
            _assert_fp8_matches_quantizer(norm_out, codes, scales)

        from tokenspeed_kernel.ops.communication import allreduce_residual_rmsnorm

        # The FP8 outputs come in addition to the BF16 output, which
        # block_quant_fp8 replaces: the public entry refuses both at once.
        with pytest.raises(ValueError, match="exclusive"):
            allreduce_residual_rmsnorm(
                partial,
                residual,
                weight,
                rank,
                dist.group.WORLD,
                eps=EPS,
                block_quant_fp8=True,
                fp8_out=codes,
                fp8_scales_out=scales,
            )
    except Exception:
        error_dict[rank] = traceback.format_exc()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_fp8_outputs_without_the_row_owned_kernel():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    pytest.importorskip("iris")
    error_dict = mp.Manager().dict()
    mp.spawn(
        _check_fp8_outputs_without_the_row_owned_kernel,
        args=(_get_open_port(), error_dict),
        nprocs=1,
        join=True,
    )
    if error_dict:
        raise RuntimeError("\n".join(error_dict.values()))
