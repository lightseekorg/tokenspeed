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


"""Exercise the TP8 prefill reduction boundaries with real Iris peers."""

import importlib.util
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.ops import communication
from tokenspeed_kernel.ops.communication import iris
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.distributed.comm_backend import auto, registry
from tokenspeed.runtime.distributed.comm_manager import (
    IRIS_PREFILL_TWO_SHOT_MIN_ROWS,
    CommManager,
)
from tokenspeed.runtime.distributed.comm_ops import prepare_all_reduce_runtime
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers import layernorm
from tokenspeed.runtime.layers.deferred_moe_combine import DeferredMoECombine
from tokenspeed.runtime.layers.layernorm import RMSNorm, quantize_norm_group_fp8
from tokenspeed.runtime.models import glm_loop
from tokenspeed.runtime.models.glm_loop import _prepare_prefill_all_reduce
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

_KERNEL_TEST_UTILS = (
    Path(__file__).resolve().parents[3] / "tokenspeed-kernel/test/utils.py"
)
_spec = importlib.util.spec_from_file_location("kernel_test_utils", _KERNEL_TEST_UTILS)
_kernel_test_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_kernel_test_utils)
assert_no_triton_compile = _kernel_test_utils.assert_no_triton_compile

WORLD = 8
WIDTH = 6144
MAX_ROWS = 8192
DEFAULT_FUSION_ROWS = 2048
DTYPE = torch.bfloat16
EPS = 1e-5


def _context(rows: int) -> ForwardContext:
    return ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=1,
        num_extends=1,
        input_num_tokens=rows,
        forward_mode=ForwardMode.EXTEND,
        output_layout=ForwardOutputLayout(1, 1, 0, 1),
    )


def _manager(mapping, device):
    norm = RMSNorm(WIDTH, eps=EPS).to(device=device, dtype=DTYPE)
    manager = CommManager(
        mapping, 1, True, True, False, norm, norm, query_sharded=False
    )
    return manager, norm


@pytest.mark.parametrize(
    ("quantization", "deterministic_rsag"),
    [("int8", False), ("none", True)],
    ids=["int8", "deterministic-rsag"],
)
def test_prefill_uses_configured_collective(
    monkeypatch, quantization, deterministic_rsag
):
    mapping = Mapping(
        rank=0,
        world_size=WORLD,
        attn_tp_size=WORLD,
        dense_tp_size=WORLD,
        moe_tp_size=WORLD,
        nnodes=1,
    )
    rows = 2 * DEFAULT_FUSION_ROWS
    for key, value in dict(
        mapping=mapping,
        enable_allreduce_fusion=True,
        comm_fusion_max_num_tokens=DEFAULT_FUSION_ROWS,
        allreduce_quantization=quantization,
        force_deterministic_rsag=deterministic_rsag,
        batch_invariant_collectives=False,
        layer_boundary_norm="fused",
        moe_combine_order="rank",
        chunked_prefill_size=rows,
        disaggregation_mode="null",
    ).items():
        monkeypatch.setitem(global_server_args_dict, key, value)
    backend = auto.AutoBackend()
    monkeypatch.setattr(registry, "_global_backend", backend)
    monkeypatch.setattr(
        auto, "current_platform", lambda: replace(current_platform(), vendor="amd")
    )
    monkeypatch.setattr(pg_manager, "get_device_process_group", lambda group: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        glm_loop, "prepare_iris_prefill_all_reduce", lambda *args: lambda x: x * WORLD
    )

    def cpu_rmsnorm(x, weight, eps, *, residual, **kwargs):
        summed = x.float() + residual.float()
        normalized = torch.nn.functional.rms_norm(
            summed, weight.shape, weight.float(), eps
        )
        return normalized.to(x.dtype), summed.to(residual.dtype)

    monkeypatch.setattr(layernorm, "rmsnorm", cpu_rmsnorm)
    norm = RMSNorm(32, eps=EPS).to(dtype=DTYPE)
    manager = CommManager(
        mapping, 1, True, True, False, norm, norm, query_sharded=False
    )
    hidden = torch.zeros((rows, 32), dtype=DTYPE)
    hidden[:, 0] = 128
    hidden[:, 1] = 0.25
    residual = torch.zeros_like(hidden)

    if quantization == "int8":

        def int8_reduce(x, residual, weight, group, eps, *, quantization, **kwargs):
            assert quantization == "int8"
            scale = x.float().abs().amax(dim=1, keepdim=True) / 127
            packed = (x.float() / scale).round()
            return norm((packed * WORLD * scale).to(x.dtype), residual)

        monkeypatch.setattr(
            layernorm, "quantized_allreduce_residual_rmsnorm", int8_reduce
        )
        assert _prepare_prefill_all_reduce([manager], norm.weight, rows)
        expected_small = 0
    else:

        def nccl_reduce(x, group, *, op):
            # Model eight ranks with identical payloads.
            return x * len(group)

        monkeypatch.setattr(backend.nccl, "all_reduce", nccl_reduce)
        assert not _prepare_prefill_all_reduce([manager], norm.weight, rows)
        expected_small = 2

    _, actual = manager.post_attn_reduce_norm(hidden, residual, _context(rows))
    expected = hidden * WORLD
    expected[:, 1] = expected_small
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _inputs(rank, rows, device):
    rng = torch.Generator(device=device).manual_seed(4500 + rank)
    common_rng = torch.Generator(device=device).manual_seed(45)
    residual = torch.randn((rows, WIDTH), device=device, generator=common_rng).to(DTYPE)
    residual.mul_(3)
    deferred = DeferredMoECombine(
        torch.randn((rows * 8, WIDTH), device=device, dtype=DTYPE, generator=rng),
        torch.rand((rows, 8), device=device, generator=rng).softmax(dim=1),
        torch.randn((rows, WIDTH), device=device, dtype=DTYPE, generator=rng),
    )
    return deferred, residual


def _bits_equal(actual, expected):
    bits = {
        torch.bfloat16: torch.int16,
        torch.float8_e4m3fn: torch.uint8,
        torch.float32: torch.int32,
    }
    return torch.equal(
        actual.view(bits[actual.dtype]), expected.view(bits[expected.dtype])
    )


def _check_outputs(
    actual, reference, rows, boundary, *, reference_name, exact_residual
):
    norm, residual, *fp8 = actual
    want_norm, want_residual, *want_fp8 = reference
    residual_differences = (
        residual.view(torch.int16) != want_residual.view(torch.int16)
    ).sum()
    norm_differences = (norm.view(torch.int16) != want_norm.view(torch.int16)).sum()
    delta = norm.float() - want_norm.float()
    rel_l2 = delta.norm() / want_norm.float().norm()
    stats = [residual_differences, norm_differences, rel_l2, delta.abs().max()]
    if fp8:
        codes, scales = fp8[0]
        want_codes, want_scales = want_fp8[0]
        for actual_buf, expected_buf in zip(fp8[0], quantize_norm_group_fp8(norm)):
            assert _bits_equal(actual_buf, expected_buf)
        for actual_buf, expected_buf in zip(
            want_fp8[0], quantize_norm_group_fp8(want_norm)
        ):
            assert _bits_equal(actual_buf, expected_buf)
        stats += [
            (codes.view(torch.uint8) != want_codes.view(torch.uint8)).sum().float(),
            (scales.view(torch.int32) != want_scales.view(torch.int32)).sum().float(),
            (codes.float() - want_codes.float()).abs().max(),
            (scales - want_scales).abs().max(),
        ]
    maxima = torch.stack([stat.double() for stat in stats])
    dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
    stats = maxima.tolist()
    residual_differences, norm_differences, rel_l2, *_ = stats
    details = (rows, boundary, reference_name, stats)
    if exact_residual:
        assert residual_differences == 0, details
    assert norm_differences <= rows * WIDTH * 0.0001, details
    assert rel_l2 <= 1e-4, details


def _flatten(outputs):
    for output in outputs:
        if isinstance(output, tuple):
            yield from output
        else:
            yield output


def _exactness(rank, mapping, device):
    from tokenspeed_kernel.ops.communication._iris.all_reduce import iris_pull_twoshot
    from tokenspeed_kernel.ops.layernorm.triton import _rmsnorm_kernel
    from tokenspeed_kernel.ops.quantization.triton import (
        _fp8_token_group_quantize_kernel,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.finalize import (
        gluon_moe_finalize_add_shared_gfx950,
    )

    manager, norm = _manager(mapping, device)
    rng = torch.Generator(device=device).manual_seed(45)
    norm.weight.data.copy_(torch.rand(WIDTH, device=device, generator=rng).add_(0.5))
    assert _prepare_prefill_all_reduce([manager], norm.weight, MAX_ROWS)
    assert prepare_all_reduce_runtime(mapping.all_reduce_groups, DTYPE, backend=None)
    legacy, _ = _manager(mapping, device)
    legacy.input_layernorm = norm
    legacy.post_attn_layernorm = norm
    for rows in (MAX_ROWS, 848, 2048, 4096, 845):
        ctx = _context(rows)
        deferred, residual = _inputs(rank, rows, device)
        hidden = deferred.finalize()

        def boundaries(comm, hidden, deferred):
            return {
                "attention": comm.post_attn_reduce_norm(hidden, residual, ctx),
                "plain": comm.input_reduce_norm(hidden, residual, ctx=ctx),
                "deferred": comm.input_reduce_norm(deferred, residual, ctx=ctx),
                "fp8": comm.input_reduce_norm_group_fp8(hidden, residual, ctx=ctx),
                "deferred_fp8": comm.input_reduce_norm_group_fp8(
                    deferred, residual, ctx=ctx
                ),
                "final": comm.final_norm(deferred, residual, ctx, norm),
            }

        assert manager.should_use_prefill_two_shot(rows, ctx)
        assert manager.should_fuse(rows, ctx=ctx)
        assert manager.should_fuse_input(rows, ctx=ctx)
        pending, unchanged_residual = manager.post_mlp_fused(hidden, residual, ctx)
        assert pending is hidden and unchanged_residual is residual
        if rows == MAX_ROWS:
            boundaries(manager, hidden, deferred)
        with assert_no_triton_compile(
            iris_pull_twoshot,
            _rmsnorm_kernel,
            _fp8_token_group_quantize_kernel,
            gluon_moe_finalize_add_shared_gfx950,
        ):
            actual = boundaries(manager, hidden, deferred)
            repeated = boundaries(manager, hidden, deferred)
        # Raise the limit to use the row-owned kernel as the bitwise oracle.
        global_server_args_dict["comm_fusion_max_num_tokens"] = MAX_ROWS
        reference = boundaries(legacy, hidden, deferred)
        global_server_args_dict["comm_fusion_max_num_tokens"] = DEFAULT_FUSION_ROWS
        for boundary in actual:
            _check_outputs(
                actual[boundary],
                reference[boundary],
                rows,
                boundary,
                reference_name="row_owned",
                exact_residual=True,
            )
            # Repeat the staged path on the same inputs.
            for a, b in zip(
                _flatten(actual[boundary]), _flatten(repeated[boundary]), strict=True
            ):
                assert _bits_equal(a, b), (rows, boundary)
        del actual, repeated, reference

        if rows in (4096, 8192):
            assert not legacy.should_fuse(rows, ctx=ctx)
            # Keep the sums representable even if RCCL rounds intermediate sums
            # to BF16. The rank-order check below uses cancellation inputs.
            deferred.route_outputs.round_().clamp_(-3, 3)
            deferred.route_weights.fill_(1 / WORLD)
            deferred.shared_outputs.round_().clamp_(-3, 3).div_(WORLD)
            hidden = deferred.finalize()
            actual = boundaries(manager, hidden, deferred)
            reduced, base_residual = legacy.post_mlp_fused(
                hidden.clone(), residual, ctx
            )
            base_input = legacy.input_reduce_norm(reduced, base_residual, ctx=ctx)
            reference = {
                "attention": legacy.post_attn_reduce_norm(
                    hidden.clone(), residual, ctx
                ),
                "plain": base_input,
                "deferred": base_input,
                "fp8": base_input,
                "deferred_fp8": base_input,
                "final": legacy.final_norm(reduced, base_residual, ctx, norm),
            }
            for boundary in actual:
                _check_outputs(
                    actual[boundary][:2],
                    reference[boundary],
                    rows,
                    boundary,
                    reference_name="ordinary_default_limit",
                    exact_residual=False,
                )
            del actual, reference

    rows = IRIS_PREFILL_TWO_SHOT_MIN_ROWS - 1
    ctx = _context(rows)
    deferred, residual = _inputs(rank, rows, device)
    assert not manager.should_use_prefill_two_shot(rows, ctx)
    assert manager.should_use_prefill_two_shot(rows + 1, _context(rows + 1))
    assert not manager.should_use_prefill_two_shot(MAX_ROWS + 1, _context(MAX_ROWS + 1))
    assert manager.should_fuse(rows, ctx=ctx)
    # Both sides use the row-owned kernel below the staging threshold.
    for a, b in zip(
        _flatten(manager.input_reduce_norm_group_fp8(deferred, residual, ctx=ctx)),
        _flatten(legacy.input_reduce_norm_group_fp8(deferred, residual, ctx=ctx)),
        strict=True,
    ):
        assert _bits_equal(a, b)

    ctx = _context(848)
    deferred, residual = _inputs(rank, 848, device)
    hidden = deferred.finalize()
    complete_rows = residual * 1e-4
    output, no_residual = manager.final_norm(complete_rows, None, ctx, norm)
    assert no_residual is None
    # With no pending residual, compare to RMSNorm on the complete rows.
    assert _bits_equal(output, norm(complete_rows))
    decode_ctx = replace(ctx, forward_mode=ForwardMode.DECODE)
    mixed_ctx = replace(ctx, forward_mode=ForwardMode.MIXED)
    assert not manager.should_use_prefill_two_shot(848, decode_ctx)
    assert not manager.should_use_prefill_two_shot(848, mixed_ctx)
    # Graph capture uses the row-owned kernel.
    reference = legacy.post_attn_reduce_norm(hidden, residual, ctx)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_output = manager.post_attn_reduce_norm(hidden, residual, ctx)
    graph.replay()
    for a, b in zip(graph_output, reference, strict=True):
        assert _bits_equal(a, b)

    # The base gate uses ordinary communication, even at 848 rows. Place the
    # cancellation terms on different ranks to distinguish tree and rank order.
    placements = ((0, 1, 2), (0, 2, 1), (0, 1, 4), (0, 4, 1), (0, 4, 7), (4, 5, 7))
    payloads = torch.zeros((WORLD, len(placements)), dtype=torch.float32)
    for col, (large, unit, negative) in enumerate(placements):
        payloads[large, col] = 2**24
        payloads[unit, col] = 1
        payloads[negative, col] = -(2**24)
    rank_sum = payloads[0]
    for peer_payload in payloads[1:]:
        rank_sum = rank_sum + peer_payload
    partial = torch.full_like(hidden, rank + 1)
    partial[:, : len(placements)] = payloads[rank].to(device=device, dtype=DTYPE)
    complete = torch.full_like(hidden, sum(range(1, WORLD + 1)))
    complete[:, : len(placements)] = rank_sum.to(device=device, dtype=DTYPE)
    # A zero residual in the cancellation columns preserves the unit difference.
    residual[:, : len(placements)] = 0
    pending, gate_residual = manager.post_mlp_fused(partial.clone(), residual, ctx)
    ordinary_gate = sum(legacy.reduce_output(partial.clone(), residual, ctx))
    assert not _bits_equal(ordinary_gate, complete + residual)
    assert _bits_equal(
        sum(manager.reduce_output(pending, gate_residual, ctx)), complete + residual
    )

    for boundary_norm, combine_order in (("unfused", "rank"), ("fused", "slot")):
        global_server_args_dict.update(
            layer_boundary_norm=boundary_norm, moe_combine_order=combine_order
        )
        vetoed, _ = _manager(mapping, device)
        assert _prepare_prefill_all_reduce([vetoed], norm.weight, MAX_ROWS)
        assert vetoed.should_use_prefill_two_shot(partial.shape[0], ctx)
        assert not vetoed.should_fuse(partial.shape[0], ctx=ctx)
        # Rank order reduces in the producer. Slot order already has full rows.
        producer_rows = partial.clone() if combine_order == "rank" else complete
        reduced, gate_residual = vetoed.post_mlp_fused(producer_rows, residual, ctx)
        expected = ordinary_gate if combine_order == "rank" else complete + residual
        assert _bits_equal(
            sum(vetoed.reduce_output(reduced, gate_residual, ctx)), expected
        )


def _ordinary_segments(device):
    return {
        (segment["address"], segment["total_size"])
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == device.index
        and tuple(segment["segment_pool_id"]) == (0, 0)
    }


def _check_memory(rank, mapping, device, *, release_weights):
    """Check that staging adds no ordinary segment after drain and release.

    The baseline includes the ordinary and row-owned Iris states. This check
    uses their existing heap lifetime and checks only the segments staging adds.
    """
    from tokenspeed_kernel.ops.communication import allreduce_residual_rmsnorm

    if release_weights:
        saver = TorchMemorySaverAdapter.create(enable=True, device=str(device))
        region = saver.named_region("runtime_states")
    else:
        pool = torch.cuda.MemPool()
        region = torch.cuda.use_mem_pool(pool)
    with region:
        manager, norm = _manager(mapping, device)
        hidden = torch.full((MAX_ROWS, WIDTH), rank + 1, device=device, dtype=DTYPE)
        residual = torch.full_like(hidden, 2)
    group = pg_manager.get_device_process_group(mapping.attn.tp_group)
    allreduce_residual_rmsnorm(
        hidden[:128], residual[:128], norm.weight, rank, group, EPS, DEFAULT_FUSION_ROWS
    )
    assert prepare_all_reduce_runtime(mapping.all_reduce_groups, DTYPE, backend=None)
    dist.barrier()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline_segments = _ordinary_segments(device)
    assert _prepare_prefill_all_reduce([manager], norm.weight, MAX_ROWS)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    assert _ordinary_segments(device) == baseline_segments
    ctx = _context(MAX_ROWS)
    addresses = (hidden.data_ptr(), residual.data_ptr(), norm.weight.data_ptr())
    for cycle in range(4):
        normed, summed = manager.input_reduce_norm(hidden, residual, ctx=ctx)
        assert torch.all(normed == 1)
        assert torch.all(summed == sum(range(1, WORLD + 1)) + 2)
        del normed, summed
        if cycle == 3:
            break
        torch.cuda.synchronize()
        dist.barrier()
        if release_weights:
            saver.pause(tag="weights")
        torch.cuda.empty_cache()
        assert _ordinary_segments(device) == baseline_segments, cycle
        if release_weights:
            saver.resume(tag="weights")
        assert (
            hidden.data_ptr(),
            residual.data_ptr(),
            norm.weight.data_ptr(),
        ) == addresses


@torch.no_grad()
def _worker(rank, rendezvous, check):
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    mapping = Mapping(
        rank=rank,
        world_size=WORLD,
        attn_tp_size=WORLD,
        dense_tp_size=WORLD,
        moe_tp_size=WORLD,
    )
    pg_manager.init_distributed(
        mapping,
        backend="nccl",
        distributed_init_method=rendezvous,
        timeout=240,
        device_id=device,
    )
    try:
        pg_manager.init_process_group(mapping.attn.tp_group)
        global_server_args_dict.update(
            mapping=mapping,
            enable_allreduce_fusion=True,
            comm_fusion_max_num_tokens=DEFAULT_FUSION_ROWS,
            allreduce_quantization="none",
            layer_boundary_norm="fused",
            moe_combine_order="rank",
            chunked_prefill_size=MAX_ROWS,
            disaggregation_mode="null",
        )
        check(rank, mapping, device)
    finally:
        dist.destroy_process_group()


def _spawn(tmp_path, check):
    if torch.cuda.device_count() < WORLD or not current_platform().is_cdna4:
        pytest.skip("The prefill reduction test requires eight gfx950 GPUs.")
    mp.spawn(
        _worker,
        args=(f"file://{tmp_path / 'rendezvous'}", check),
        nprocs=WORLD,
        join=True,
    )


def _check_large_chunk(rank, mapping, device):
    """Staging past the minimum heap: no other state created the heap before."""
    rows = 4 * MAX_ROWS
    global_server_args_dict["chunked_prefill_size"] = rows
    manager, norm = _manager(mapping, device)
    assert _prepare_prefill_all_reduce([manager], norm.weight, rows)
    assert prepare_all_reduce_runtime(mapping.all_reduce_groups, DTYPE, backend=None)
    # A draft model prepares again on the state and heap of its target.
    draft, _ = _manager(mapping, device)
    assert _prepare_prefill_all_reduce([draft], norm.weight, rows)
    assert draft.prefill_all_reduce.__self__ is manager.prefill_all_reduce.__self__
    hidden = torch.full((rows, WIDTH), rank + 1, device=device, dtype=DTYPE)
    residual = torch.full_like(hidden, 2)
    normed, summed = manager.input_reduce_norm(hidden, residual, ctx=_context(rows))
    assert torch.all(normed == 1)
    assert torch.all(summed == sum(range(1, WORLD + 1)) + 2)


def test_prefill_two_shot_with_a_chunk_past_the_minimum_heap(tmp_path):
    _spawn(tmp_path, _check_large_chunk)


@pytest.mark.parametrize(
    ("rows", "prepared", "reserves"),
    [
        (MAX_ROWS, False, False),
        (2 * MAX_ROWS, False, True),
        (4 * MAX_ROWS, False, True),
        (4 * MAX_ROWS, True, False),
    ],
)
def test_prefill_staging_is_reserved_before_the_heap(
    monkeypatch, rows, prepared, reserves
):
    if not current_platform().is_cdna4:
        pytest.skip("The staged two-shot is a gfx950 kernel.")
    calls = []

    class Group:
        def size(self):
            return WORLD

        def rank(self):
            return 0

    class State:
        def prepare_prefill_all_reduce(self, max_rows):
            calls.append(("prepare", max_rows))
            return SimpleNamespace(reduce_rank_ordered=None)

    group = Group()
    states = {(id(group), DEFAULT_FUSION_ROWS, WIDTH, DTYPE): State()}
    monkeypatch.setattr(iris, "IRIS_AR_RMSNORM_STATES", states if prepared else {})
    monkeypatch.setattr(iris, "create_iris_ar_rmsnorm_state", lambda **options: State())
    monkeypatch.setattr(iris, "create_iris_heap", lambda: calls.append(("create",)))
    monkeypatch.setattr(
        iris, "reserve_iris_heap", lambda owner, size: calls.append(("reserve", size))
    )
    communication.prepare_iris_prefill_all_reduce(
        group, WIDTH, rows, DEFAULT_FUSION_ROWS
    )
    # BF16 staging, and scratch of one eighth of it.
    staged = rows * WIDTH * 2 * 9 // 8
    if reserves:
        name, size = calls.pop(0)
        assert name == "reserve"
        assert staged <= size <= staged + 2**20
    assert calls == [("create",), ("prepare", rows)]


def test_prefill_two_shot_boundaries(tmp_path):
    _spawn(tmp_path, _exactness)


def test_prefill_two_shot_uses_existing_heap(tmp_path):
    _spawn(tmp_path, partial(_check_memory, release_weights=False))


def test_prefill_two_shot_across_weights_release(tmp_path):
    memory_saver = pytest.importorskip("torch_memory_saver")
    with ExitStack() as stack:
        try:
            stack.enter_context(memory_saver.configure_subprocess())
        except RuntimeError as exc:
            if "could not detect CUDA runtime" not in str(exc):
                raise
            pytest.skip("The installed torch_memory_saver preload requires CUDA.")
        _spawn(tmp_path, partial(_check_memory, release_weights=True))
