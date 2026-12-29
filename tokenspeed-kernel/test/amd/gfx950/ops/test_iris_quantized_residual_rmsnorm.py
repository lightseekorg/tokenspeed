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

"""Quantized two-shot all-reduce + residual RMSNorm: bitwise against a
reference of its documented arithmetic, across row counts on reused
mailboxes, beside another collective, in graph replay under rank skew, with
the FP8 norm-output epilogue, with the MoE finalize folded into the read of
the partial (bitwise the separate finalize), without recompiling for new row
counts, and with flags left 2^31 launches behind; on real ranks and on mock
ranks sharing one GPU."""

import socket
import traceback

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the quantized reduction targets gfx950"
)

EPS = 1e-5
LIMIT = {"int8": 127.0, "fp8": 448.0}


def _get_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _encode_decode(values: torch.Tensor, fmt: str, group: int) -> torch.Tensor:
    """decode(encode(values)) per the module docstring, FP32 in and out.

    ROCm torch divides FP32 approximately, so divisions and products run in
    FP64 and round once to FP32, which is the correctly rounded FP32 result.
    """
    rows, width = values.shape
    groups = values.view(rows, width // group, group)
    amax = groups.abs().amax(-1)
    scale = (amax.clamp_min(1e-30).double() / LIMIT[fmt]).float()
    inverse = (1.0 / scale.double()).float()
    scaled = (groups.double() * inverse.double()[..., None]).float()
    scaled = scaled.clamp(-LIMIT[fmt], LIMIT[fmt])
    if fmt == "int8":
        codes = torch.round(scaled)
    else:
        codes = scaled.to(torch.float8_e4m3fn).float()
    return (codes.double() * scale.double()[..., None]).float().view(rows, width)


def _reference(partials, residual, weight, fmt, group):
    """What every rank computes: owners sum the decoded peer partials and
    their own BF16 partial in FP32 rank order and encode the sum again;
    the decoded sum, rounded to BF16, takes the residual add and RMSNorm."""
    from tokenspeed_kernel.ops.layernorm import rmsnorm

    world_size = len(partials)
    rows, width = residual.shape
    local = -(-rows // world_size)
    reduced = torch.empty_like(residual)
    for owner in range(world_size):
        lo, hi = owner * local, min((owner + 1) * local, rows)
        if lo >= hi:
            continue
        total = None
        for rank in range(world_size):
            part = partials[rank][lo:hi].float()
            term = part if rank == owner else _encode_decode(part, fmt, group)
            total = term.clone() if total is None else total + term
        reduced[lo:hi] = _encode_decode(total, fmt, group).bfloat16()
    return rmsnorm(reduced, weight, EPS, residual=residual)


def _bf16_steps_apart(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    def ordered(x: torch.Tensor) -> torch.Tensor:
        bits = x.contiguous().view(torch.int16).int()
        return torch.where(bits < 0, -(bits & 0x7FFF), bits)

    return (ordered(a) - ordered(b)).abs()


def _partials(world_size, rows, width, step, device):
    """Every rank's partial, heavy-tailed with outlier columns."""
    g = torch.Generator(device=device).manual_seed(1000 * step + rows)
    scale = torch.exp(torch.randn(width, device=device, generator=g))
    scale[::97] *= 50
    return [
        (torch.randn(rows, width, device=device, generator=g) * scale).bfloat16()
        for _ in range(world_size)
    ]


def _assert_matches(outputs, partials, residual, weight, fmt, group):
    norm_out, residual_out = outputs
    want_norm, want_residual = _reference(partials, residual, weight, fmt, group)
    assert torch.equal(residual_out, want_residual)
    # Only the sum of squares may be accumulated in another order.
    assert _bf16_steps_apart(norm_out, want_norm).max() <= 1


def _assert_fp8_matches_quantizer(norm_out, codes, scales):
    from tokenspeed_kernel.ops.communication.iris import fp8_group_quantize_into

    want_codes = torch.empty_like(codes)
    want_scales = torch.empty_like(scales)
    fp8_group_quantize_into(norm_out, want_codes, want_scales)
    assert torch.equal(codes.view(torch.uint8), want_codes.view(torch.uint8))
    assert torch.equal(scales.view(torch.uint8), want_scales.view(torch.uint8))


# Formats and groups on real ranks; widths whose chunk is 2048 (GLM-5) and
# 1024 (DeepSeek's 7168). The capacity gives a program more than one slot to
# send, so launches near it split senders from normalizers.
CASES = (("int8", 32, 6144), ("fp8", 128, 6144), ("fp8", 32, 7168))
MAX_ROWS = 2048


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
        for fmt, group, width in CASES:
            _check_across_gpus(rank, world_size, device, fmt, group, width)
        _check_flags_2_31_launches_behind(rank, world_size, device)
    except Exception:
        error_dict[rank] = traceback.format_exc()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _check_across_gpus(rank, world_size, device, fmt, group, width):
    from tokenspeed_kernel.ops.communication._iris.quantized_residual_rmsnorm import (
        iris_quantized_residual_rmsnorm,
    )
    from tokenspeed_kernel.ops.communication.iris import (
        create_iris_state,
        iris_all_reduce,
        prepare_iris_quantized_residual_rmsnorm,
    )
    from utils import assert_no_triton_compile

    all_reduce = create_iris_state(
        group=dist.group.WORLD,
        rank_in_group=rank,
        staged_max_numel=64 * 1024,
        producer_direct_max_numel=8 * 8192,
        dtype=torch.bfloat16,
        heap_size=2 << 30,
        device=device,
    )
    state = prepare_iris_quantized_residual_rmsnorm(
        dist.group.WORLD, rank, MAX_ROWS, width, fmt, group
    )
    addresses = (state.inbox_codes.data_ptr(), state.gather_codes.data_ptr())
    weight = torch.randn(width, device=device).bfloat16()
    # The capacity, fewer rows than ranks, uneven and empty owner blocks, in
    # one stream of launches whose owners and slots move between calls.
    rows_sequence = (MAX_ROWS, 1, 3, 517, 64, MAX_ROWS - 1, 6)
    residuals = [
        torch.randn(rows, width, device=device).bfloat16() for rows in rows_sequence
    ]
    for residual in residuals:
        dist.broadcast(residual, 0)
    inputs = [
        _partials(world_size, rows, width, 0, device)[rank].clone()
        for rows in rows_sequence
    ]
    other = torch.full((4, 1024), float(rank + 1), device=device).bfloat16()

    def sequence():
        outputs = []
        for index, (values, residual) in enumerate(zip(inputs, residuals)):
            outputs.append(state.run(values, residual, weight, EPS))
            if index == 2:
                # Another collective on the group in between.
                outputs.append(iris_all_reduce(all_reduce, other.clone(), safe=False))
        return outputs

    def check(outputs, step):
        assert torch.all(outputs.pop(3) == world_size * (world_size + 1) / 2)
        for rows, residual, out in zip(rows_sequence, residuals, outputs):
            partials = _partials(world_size, rows, width, step, device)
            _assert_matches(out, partials, residual, weight, fmt, group)

    check(sequence(), 0)
    torch.cuda.synchronize()
    dist.barrier()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = sequence()
    for step in range(1, 4):
        for rows, values in zip(rows_sequence, inputs):
            values.copy_(_partials(world_size, rows, width, step, device)[rank])
        # A late rank finds its peers' rows already waiting, and its own
        # rows reach peers still polling.
        if rank == step % world_size:
            torch.cuda._sleep(20000)
        graph.replay()
        check(list(outputs), step)
    torch.cuda.synchronize()
    dist.barrier()

    # The FP8 norm-output epilogue, bitwise the standalone quantizer on the
    # BF16 output, which is itself unchanged.
    rows = 300
    partials = _partials(world_size, rows, width, 7, device)
    residual = residuals[0][:rows].contiguous()
    codes = torch.empty(rows, width, device=device, dtype=torch.float8_e4m3fn)
    for scales in (
        torch.empty(rows, width // 128, device=device),
        torch.empty(rows, width // 32, device=device, dtype=torch.uint8),
    ):
        out = state.run(
            partials[rank], residual, weight, EPS, fp8_out=codes, fp8_scales_out=scales
        )
        _assert_matches(out, partials, residual, weight, fmt, group)
        _assert_fp8_matches_quantizer(out[0], codes, scales)

    # The MoE finalize folded into the read of the partial: bitwise the
    # separate finalize followed by run, with and without a shared expert and
    # the FP8 epilogue, at a new row count each.
    _check_moe_combine(state, rank, world_size, device, width, weight)

    # New row counts, with and without the epilogue, compile nothing: the
    # row count is a runtime argument.
    with assert_no_triton_compile(iris_quantized_residual_rmsnorm):
        for rows in (2, 77, 640, 1000):
            partials = _partials(world_size, rows, width, 8, device)
            residual = residuals[0][:rows].contiguous()
            out = state.run(partials[rank], residual, weight, EPS)
            _assert_matches(out, partials, residual, weight, fmt, group)
            codes = torch.empty(rows, width, device=device, dtype=torch.float8_e4m3fn)
            scales = torch.empty(rows, width // 128, device=device)
            state.run(
                partials[rank],
                residual,
                weight,
                EPS,
                fp8_out=codes,
                fp8_scales_out=scales,
            )
    torch.cuda.synchronize()
    # Replay and reuse never moved the captured mailboxes.
    assert (state.inbox_codes.data_ptr(), state.gather_codes.data_ptr()) == addresses
    dist.barrier()


def _check_flags_2_31_launches_behind(rank, world_size, device):
    """A launch still waits for rows whose flags are 2^31 launches or more
    behind its epoch, as a slot's are while launches of fewer rows never
    reach it."""
    from tokenspeed_kernel.ops.communication.iris import (
        prepare_iris_quantized_residual_rmsnorm,
    )

    fmt, group, width = CASES[0]
    state = prepare_iris_quantized_residual_rmsnorm(
        dist.group.WORLD, rank, MAX_ROWS, width, fmt, group
    )
    # Every flag is still 0, and 2^31 + 5 launches have gone by.
    state.epochs.fill_(2**31 + 5)
    weight = torch.randn(width, device=device).bfloat16()
    residual = torch.randn(MAX_ROWS, width, device=device).bfloat16()
    dist.broadcast(residual, 0)
    partials = _partials(world_size, MAX_ROWS, width, 9, device)
    torch.cuda.synchronize()
    dist.barrier()
    # A late rank (about 45 ms on gfx950): a peer that took the stale flags
    # for set would read its empty mailboxes instead of waiting for its rows.
    if rank == 0:
        torch.cuda._sleep(100_000_000)
    out = state.run(partials[rank], residual, weight, EPS)
    _assert_matches(out, partials, residual, weight, fmt, group)
    torch.cuda.synchronize()
    dist.barrier()


def _moe_routes(rows, width, top_k, with_shared, seed, device):
    """One rank's deferred MoE routes: heavy-tailed route rows, a dropped
    (all-zero) route per 7 rows, FP32 weights, optional shared rows."""
    g = torch.Generator(device=device).manual_seed(seed)
    routes = torch.randn(rows * top_k, width, device=device, generator=g)
    routes *= torch.exp(torch.randn(width, device=device, generator=g))
    routes = routes.bfloat16()
    routes.view(rows, top_k, width)[::7, top_k - 1] = 0
    weights = torch.rand(rows, top_k, device=device, generator=g)
    shared = None
    if with_shared:
        shared = torch.randn(rows, width, device=device, generator=g).bfloat16()
    return routes, weights, shared


def _check_moe_combine(state, rank, world_size, device, width, weight):
    from tokenspeed_kernel.ops.activation.triton import moe_finalize_add_shared
    from tokenspeed_kernel.ops.communication._iris.quantized_residual_rmsnorm import (
        iris_quantized_residual_rmsnorm,
    )
    from utils import assert_no_triton_compile

    for rows, top_k, with_shared, fp8 in (
        (MAX_ROWS, 8, True, True),
        (301, 8, False, False),
        (5, 2, True, False),
    ):
        routes, route_weights, shared = _moe_routes(
            rows, width, top_k, with_shared, 31 * rows + rank, device
        )
        residual = torch.randn(rows, width, device=device).bfloat16()
        dist.broadcast(residual, 0)
        outputs = {}
        for name in ("separate", "folded"):
            codes = scales = None
            if fp8:
                codes = torch.empty(
                    rows, width, device=device, dtype=torch.float8_e4m3fn
                )
                scales = torch.empty(rows, width // 128, device=device)
            if name == "separate":
                partial = moe_finalize_add_shared(
                    routes, None, route_weights, shared, width
                )
                out = state.run(
                    partial,
                    residual,
                    weight,
                    EPS,
                    fp8_out=codes,
                    fp8_scales_out=scales,
                )
            else:
                out = state.run_moe_combine(
                    routes,
                    route_weights,
                    shared,
                    residual,
                    weight,
                    EPS,
                    fp8_out=codes,
                    fp8_scales_out=scales,
                )
            outputs[name] = (*out, codes, scales)
        for want, got in zip(outputs["separate"], outputs["folded"]):
            if want is None:
                assert got is None
            elif want.dtype == torch.float8_e4m3fn:
                assert torch.equal(want.view(torch.uint8), got.view(torch.uint8))
            else:
                assert torch.equal(want, got)
    # A new row count of a known route shape (the 301-row case's) compiles
    # nothing.
    routes, route_weights, shared = _moe_routes(77, width, 8, False, rank, device)
    residual = torch.randn(77, width, device=device).bfloat16()
    with assert_no_triton_compile(iris_quantized_residual_rmsnorm):
        state.run_moe_combine(routes, route_weights, shared, residual, weight, EPS)
    torch.cuda.synchronize()
    dist.barrier()


@pytest.mark.parametrize("world_size", [4, 8])
def test_quantized_residual_rmsnorm_matches_the_reference(world_size):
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


class _MockHeap:
    """One mock rank's symmetric heap: zeroed buffers at the same offsets as
    every other rank's, aligned as Iris's torch allocator aligns them."""

    def __init__(self, nbytes: int, device: torch.device):
        self.storage = torch.empty(nbytes, dtype=torch.uint8, device=device)
        self.base = self.storage.data_ptr()
        self.used = 0

    def zeros(self, shape, dtype):
        nbytes = dtype.itemsize
        for size in shape:
            nbytes *= size
        view = self.storage[self.used : self.used + nbytes].view(dtype).view(shape)
        view.zero_()
        self.used += -(-nbytes // 1024) * 1024
        return view


class _MockPeers:
    """The ``IrisGroup`` fields the reduction reads, for mock rank ``rank``."""

    def __init__(self, heaps: list[_MockHeap], rank: int, device: torch.device):
        self.ctx = heaps[rank]
        self.rank = rank
        self.world_size = len(heaps)
        self.device = device
        addresses = [heap.base for heap in heaps]
        self.addresses = tuple(addresses + [addresses[-1]] * (8 - len(addresses)))


def _check_on_one_gpu(world_size):
    """Mock ranks on one GPU, one stream each; few programs per rank, so
    every rank's launch is resident beside the others it waits for."""
    from tokenspeed_kernel.ops.activation.triton import moe_finalize_add_shared
    from tokenspeed_kernel.ops.communication._iris.quantized_residual_rmsnorm import (
        QuantizedResidualRMSNorm,
    )

    device = torch.device("cuda")
    width, max_rows, programs = 2048, 96, 8
    streams = [torch.cuda.Stream() for _ in range(world_size)]
    for fmt, group in (("int8", 32), ("fp8", 32), ("int8", 128), ("fp8", 128)):
        heaps = [_MockHeap(8 << 20, device) for _ in range(world_size)]
        states = [
            QuantizedResidualRMSNorm(
                _MockPeers(heaps, rank, device), max_rows, width, fmt, group, programs
            )
            for rank in range(world_size)
        ]
        # The reservation covers every allocation.
        assert heaps[0].used == QuantizedResidualRMSNorm.heap_bytes(
            world_size, max_rows, width, group
        )
        weight = torch.randn(width, device=device).bfloat16()
        for step, rows in enumerate((max_rows, 1, 5, 37, max_rows - 3)):
            partials = _partials(world_size, rows, width, step, device)
            residual = torch.randn(rows, width, device=device).bfloat16()
            torch.cuda.synchronize()
            outputs = []
            for rank in range(world_size):
                with torch.cuda.stream(streams[rank]):
                    outputs.append(
                        states[rank].run(partials[rank], residual, weight, EPS)
                    )
            torch.cuda.synchronize()
            for out in outputs:
                _assert_matches(out, partials, residual, weight, fmt, group)
        # The folded MoE finalize: each rank's partial is the finalize of
        # its routes.
        rows = 37
        routes = [
            _moe_routes(rows, width, 3, True, 100 + rank, device)
            for rank in range(world_size)
        ]
        partials = [
            moe_finalize_add_shared(route_rows, None, route_weights, shared, width)
            for route_rows, route_weights, shared in routes
        ]
        residual = torch.randn(rows, width, device=device).bfloat16()
        torch.cuda.synchronize()
        outputs = []
        for rank in range(world_size):
            with torch.cuda.stream(streams[rank]):
                outputs.append(
                    states[rank].run_moe_combine(*routes[rank], residual, weight, EPS)
                )
        torch.cuda.synchronize()
        for out in outputs:
            _assert_matches(out, partials, residual, weight, fmt, group)


# The mock world sizes, run in turn in one fresh process: starting the process
# costs more than a world size's check.
MOCK_WORLD_SIZES = (4, 8)


def _one_gpu_worker(error_dict):
    for world_size in MOCK_WORLD_SIZES:
        try:
            _check_on_one_gpu(world_size)
        except Exception:
            error_dict[0] = f"world_size={world_size}\n{traceback.format_exc()}"
            return


def test_quantized_residual_rmsnorm_on_mock_ranks(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    # A fresh process whose runtime gives every mock rank's stream its own
    # hardware queue, for the largest mock world.
    monkeypatch.setenv("GPU_MAX_HW_QUEUES", str(2 * max(MOCK_WORLD_SIZES)))
    context = mp.get_context("spawn")
    error_dict = context.Manager().dict()
    process = context.Process(target=_one_gpu_worker, args=(error_dict,))
    process.start()
    process.join()
    if error_dict:
        raise RuntimeError(error_dict[0])
    assert process.exitcode == 0
