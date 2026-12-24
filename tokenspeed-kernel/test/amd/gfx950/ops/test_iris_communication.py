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


import math
import os
import socket
import time
import traceback
from typing import List, Tuple
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from iris_dist_utils import (
    get_open_port,
    require_iris,
    skip_if_unsupported,
    spawn_and_collect,
)
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform().is_amd,
    reason="Iris communication tests require AMD ROCm",
)


@pytest.fixture(autouse=True)
def _require_iris():
    require_iris()


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("world_size", "dtype", "min_bytes"),
    [
        pytest.param(4, torch.bfloat16, 160 << 10, id="4-bf16"),
        pytest.param(8, torch.float32, 96 << 10, id="8-fp32"),
    ],
)
def test_producer_direct_two_stage_threshold(world_size, dtype, min_bytes):
    from tokenspeed_kernel.ops.communication.iris import (
        _use_two_stage_producer_direct,
    )

    alignment = world_size * (8 // dtype.itemsize)
    min_numel = min_bytes // dtype.itemsize
    assert _use_two_stage_producer_direct(world_size, min_numel, dtype)
    assert not _use_two_stage_producer_direct(world_size, min_numel - alignment, dtype)
    assert not _use_two_stage_producer_direct(world_size, min_numel + 1, dtype)
    assert not _use_two_stage_producer_direct(2, min_numel, dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_plain_two_stage_admits_partitionable_shapes(dtype):
    from tokenspeed_kernel.ops.communication.iris import _use_two_stage_plain

    elements_per_word = 8 // dtype.itemsize
    # The plain path carries no minimum size -- two-stage measured faster than
    # one-shot at every shape down to 14 KB -- so the predicate is purely the
    # kernel's partitioning requirement.
    aligned = 8 * elements_per_word
    assert _use_two_stage_plain(8, aligned, dtype)
    assert _use_two_stage_plain(8, aligned * 4096, dtype)
    # every K3 decode width partitions evenly across 8 ranks
    for tokens in (1, 8, 16, 32, 64):
        assert _use_two_stage_plain(8, tokens * 7168, dtype)
    # a payload that does not split into whole words per rank stays on one-shot
    assert not _use_two_stage_plain(8, aligned + 1, dtype)
    # world sizes without a tuned partitioning fall back
    assert not _use_two_stage_plain(2, aligned, dtype)


def test_plain_two_stage_is_independent_of_producer_thresholds(monkeypatch):
    from tokenspeed_kernel.ops.communication import iris as iris_ops

    monkeypatch.setattr(iris_ops, "_PRODUCER_TWO_SHOT_MIN_BYTES", {})
    assert iris_ops._use_two_stage_plain(8, 8 * 7168, torch.bfloat16)
    assert not iris_ops._use_two_stage_producer_direct(8, 8 * 7168, torch.bfloat16)


def test_context_maps_hosts_with_vmem_chunked(monkeypatch):
    from tokenspeed_kernel.ops.communication import _iris

    created = []
    monkeypatch.delenv("IRIS_ALLOCATOR", raising=False)
    monkeypatch.delenv("IRIS_SIMULATION", raising=False)
    monkeypatch.setattr(_iris, "_context", None)
    monkeypatch.setattr(_iris, "_allocator_type", None)
    # A mapped world across hosts needs gfx1250 trays in one fabric domain.
    monkeypatch.setattr(_iris, "_spans_hosts", True)
    monkeypatch.setattr(_iris, "_unmapped_reason", None)
    monkeypatch.setattr(
        _iris.iris,
        "iris",
        lambda heap_size, device, **options: created.append(
            options.get("allocator_type")
        ),
    )

    _iris.get_or_create_context(heap_size=1 << 20)
    assert created == ["vmem_chunked"]
    assert "IRIS_ALLOCATOR" not in os.environ


def test_context_restores_allocator_on_failure(monkeypatch):
    from tokenspeed_kernel.ops.communication import _iris

    def fail(heap_size, device, allocator_type):
        assert allocator_type == os.environ["IRIS_ALLOCATOR"] == "vmem_chunked"
        raise RuntimeError("heap creation failed")

    monkeypatch.setenv("IRIS_ALLOCATOR", "VMEM_CHUNKED")
    monkeypatch.delenv("IRIS_SIMULATION", raising=False)
    monkeypatch.setattr(_iris, "_context", None)
    monkeypatch.setattr(_iris, "_spans_hosts", False)
    monkeypatch.setattr(_iris, "_unmapped_reason", None)
    monkeypatch.setattr(_iris.iris, "iris", fail)
    with pytest.raises(RuntimeError, match="heap creation failed"):
        _iris.get_or_create_context(heap_size=1 << 20)
    assert os.environ["IRIS_ALLOCATOR"] == "VMEM_CHUNKED"


def test_context_refuses_a_world_it_cannot_map(monkeypatch):
    from tokenspeed_kernel.ops.communication import _iris

    monkeypatch.setattr(_iris, "_context", None)
    monkeypatch.setattr(_iris, "_spans_hosts", True)
    monkeypatch.setattr(
        _iris, "_unmapped_reason", "the GPUs are not all in one fabric domain"
    )
    monkeypatch.setattr(
        _iris.iris, "iris", Mock(side_effect=AssertionError("heap created"))
    )

    with pytest.raises(RuntimeError, match="not all in one fabric domain"):
        _iris.get_or_create_context(heap_size=1 << 20)


# Two-rank worlds by name: the (boot id, hostname) each rank claims, whether
# the world spans hosts, and why one heap cannot map it (None: it can).
_DISCOVER_WORLDS = {
    "one-host": (((7, "a"), (7, "a")), False, None),
    "shared-hostname": (((1, "a"), (2, "a")), True, "hostnames and boot ids disagree"),
    "split-hostname": (((7, "a"), (7, "b")), False, "hostnames and boot ids disagree"),
    "two-hosts": (((1, "a"), (2, "b")), True, "only gfx1250"),
}


def _discovers_here(reason) -> bool:
    # gfx1250 across hosts runs Iris's fabric topology discovery.
    return reason != "only gfx1250" or not current_platform().is_cdna5


def _distinct_open_ports(count: int) -> list[int]:
    """``count`` ports that were free at once, so no two are the same."""
    sockets = [socket.socket(socket.AF_INET, socket.SOCK_STREAM) for _ in range(count)]
    try:
        for sock in sockets:
            sock.bind(("", 0))
        return [sock.getsockname()[1] for sock in sockets]
    finally:
        for sock in sockets:
            sock.close()


# (spans hosts, configured names, environment overrides, result or error)
_ALLOCATOR_CASES = {
    "local-default": (False, (None, None), (None, "TORCH"), "torch"),
    "local-vmem": (False, ("VMEM", "torch"), (None, "vmem"), "vmem"),
    "local-chunked": (False, ("vmem_chunked",) * 2, (None, None), "vmem_chunked"),
    "fabric-default": (True, (None, "torch"), (None, "VMEM_CHUNKED"), "vmem_chunked"),
    "different-config": (False, (None, "vmem"), (None, None), "disagrees"),
    "different-env": (False, (None, None), ("vmem_chunked", "torch"), "disagrees"),
    "fabric-mismatch": (True, (None, None), (None, "torch"), "disagrees"),
    "fabric-torch": (True, ("torch",) * 2, (None, None), "same host"),
    "fabric-vmem": (True, (None, None), ("vmem",) * 2, "same host"),
    "empty-env": (False, (None, None), (None, ""), "Invalid IRIS_ALLOCATOR"),
    "invalid": (False, ("unknown",) * 2, (None, None), "Invalid IRIS_ALLOCATOR"),
    "hidden-peer": (False, ("vmem",) * 2, (None, None), "visible on rank 1"),
    "simulation": (False, ("vmem", "torch"), (None, None), "torch"),
    "mixed-simulation": (False, (None, None), (None, None), "IRIS_SIMULATION"),
}


def _check_allocator_cases(rank, results):
    """Use the real world store, substituting only GPU visibility and the heap."""
    from tokenspeed_kernel.ops.communication import _iris
    from tokenspeed_kernel.ops.communication.iris import configure_iris

    def create(heap_size, device, allocator_type):
        return allocator_type, os.getenv("IRIS_ALLOCATOR")

    for name, (spans, configured, overrides, _) in _ALLOCATOR_CASES.items():
        with pytest.MonkeyPatch.context() as patch:
            simulation = name == "simulation" or (
                name == "mixed-simulation" and rank == 1
            )
            patch.setenv("IRIS_SIMULATION", "1" if simulation else "0")
            if overrides[rank] is None:
                patch.delenv("IRIS_ALLOCATOR", raising=False)
            else:
                patch.setenv("IRIS_ALLOCATOR", overrides[rank])
            patch.setattr(_iris, "_spans_hosts", spans)
            patch.setattr(_iris, "_context", None)
            patch.setattr(_iris.iris, "iris", create)
            patch.setattr(torch.cuda, "current_device", lambda: rank)
            patch.setattr(torch.cuda, "device_count", lambda: 2)
            peers = [None, 1] if name == "hidden-peer" and rank == 1 else [0, 1]
            patch.setattr(_iris, "rank_gpu_ordinals", lambda device, size: peers)
            configure_iris(heap_size=None, allocator_type=configured[rank])
            try:
                result = _iris.get_or_create_context(heap_size=1 << 20)
            except (ValueError, RuntimeError) as error:
                result = str(error)
            assert os.getenv("IRIS_ALLOCATOR") == overrides[rank]
            results[name, rank] = result


def _discover_world_worker_fn(rank, world_size, worlds, results):
    """Discover each of ``worlds`` (name, port, hosts) in turn, each in its own
    process group. Both ranks run on this machine; each claims the host given
    to it."""
    from tokenspeed_kernel.ops.communication import _iris
    from tokenspeed_kernel.ops.communication.iris import (
        discover_iris_world,
        iris_maps_world,
    )

    host_identity, gethostname = _iris.host_identity, _iris.socket.gethostname
    for name, port, hosts in worlds:
        try:
            dist.init_process_group(
                backend="gloo",
                init_method=f"tcp://localhost:{port}",
                rank=rank,
                world_size=world_size,
            )
            # A new world: drop the previous world's cached answer, which a
            # fresh process would not have.
            _iris._spans_hosts = None
            _iris._unmapped_reason = None
            identity, hostname = hosts[rank]
            _iris.host_identity = lambda: identity
            _iris.socket.gethostname = lambda: hostname
            assert iris_maps_world() is None
            if name == "one-host":
                with pytest.MonkeyPatch.context() as patch:
                    patch.setenv(
                        "TOKENSPEED_KIMI_K3_MOE_ROW_SHARD_MIN_TOKENS", str(40 + rank)
                    )
                    with pytest.raises(RuntimeError) as error:
                        discover_iris_world()
                    results["row-mismatch", rank] = str(error.value)
                    assert iris_maps_world() is None
            maps = discover_iris_world()
            assert iris_maps_world() is maps
            results[name, rank] = (maps, _iris._spans_hosts, _iris._unmapped_reason)
            if name == "one-host":
                _check_allocator_cases(rank, results)
        except Exception:
            results[name, rank] = traceback.format_exc()
        finally:
            _iris.host_identity, _iris.socket.gethostname = host_identity, gethostname
            if dist.is_initialized():
                dist.destroy_process_group()


@pytest.fixture(scope="module")
def discovered_worlds():
    """Every world's answer by (name, rank), from one pair of ranks that
    discovers the worlds in turn: starting the ranks costs more than a
    discovery."""
    require_iris()
    names = [
        name for name, world in _DISCOVER_WORLDS.items() if _discovers_here(world[2])
    ]
    worlds = [
        (name, port, _DISCOVER_WORLDS[name][0])
        for name, port in zip(names, _distinct_open_ports(len(names)), strict=True)
    ]
    results = mp.Manager().dict()
    mp.spawn(_discover_world_worker_fn, args=(2, worlds, results), nprocs=2, join=True)
    return dict(results)


@pytest.mark.parametrize("name", list(_DISCOVER_WORLDS))
def test_discover_world_tells_hosts_apart_as_iris_does(name, discovered_worlds):
    _, spans_hosts, reason = _DISCOVER_WORLDS[name]
    if not _discovers_here(reason):
        pytest.skip("gfx1250 across hosts runs Iris's fabric topology discovery")
    for rank in range(2):
        result = discovered_worlds[name, rank]
        assert not isinstance(result, str), result
        maps, spans, unmapped = result
        assert maps is (reason is None)
        assert spans is spans_hosts
        assert (unmapped is None) if reason is None else (reason in unmapped)


def test_discover_world_rejects_row_shard_mismatch(discovered_worlds):
    error = discovered_worlds["row-mismatch", 0]
    assert error == discovered_worlds["row-mismatch", 1]
    assert "Iris settings disagree" in error
    assert "TOKENSPEED_KIMI_K3_MOE_ROW_SHARD_MIN_TOKENS" in error


@pytest.mark.parametrize("name", list(_ALLOCATOR_CASES))
def test_iris_allocator_consensus(name, discovered_worlds):
    expected = _ALLOCATOR_CASES[name][-1]
    result = discovered_worlds[name, 0]
    assert result == discovered_worlds[name, 1]
    if expected in ("torch", "vmem", "vmem_chunked"):
        assert result == (expected, expected)
    else:
        assert isinstance(result, str) and expected in result


# ---------------------------------------------------------------------------
# Suite 1: iris_all_reduce
# ---------------------------------------------------------------------------


def _ar_shape_cases() -> List[Tuple[int, ...]]:
    """Shapes covering small, vector, and 2-D cases."""
    return [
        (8,),
        (16, 64),
        (4, 7, 32),
    ]


def _ar_graph_shape_cases() -> List[Tuple[int, ...]]:
    return [(16, 4096), (64, 4096)]


def _ar_output_shape_cases() -> List[Tuple[Tuple[int, ...], ...]]:
    """Producer-direct collections spanning one, two, and three outputs."""
    return [
        ((16, 7168),),
        ((37, 7168),),
        ((8191, 7168),),
        ((1, 7168), (1, 3584)),
        ((2, 7168), (2, 3584)),
        ((4, 7168), (4, 3584)),
        ((8, 7168), (8, 3584)),
        ((16, 7168), (16, 3584)),
        ((513, 7168), (513, 3584)),
        ((3, 20), (2, 12)),
        ((3, 5), (1, 1)),
        ((2, 16),),
        ((3, 20), (2, 12), (4, 4)),
    ]


def _ar_worker_fn(rank, world_size, port, allocator_type, error_dict):
    try:
        _ar_worker_main(rank, world_size, port, allocator_type)
    except Exception:
        error_dict[rank] = traceback.format_exc()


def _ar_worker_main(
    rank: int, world_size: int, port: int, allocator_type: str | None
) -> None:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    # Iris's example uses gloo because heap-base exchange is host-side; nccl
    # also works, but gloo avoids contending with the iris-managed device
    # memory and matches the upstream example.
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://localhost:{port}",
        rank=rank,
        world_size=world_size,
    )

    try:
        # Importing inside the worker avoids pulling iris into the parent
        # process (which has no distributed context).
        from tokenspeed_kernel.ops.communication._iris.all_reduce import (
            ProducerLamport,
        )
        from tokenspeed_kernel.ops.communication.iris import (
            configure_iris,
            create_iris_state,
        )

        configure_iris(heap_size=None, allocator_type=allocator_type)
        output_shape_cases = _ar_output_shape_cases()
        staged_max_numel = max(
            max(int(torch.tensor(shape).prod()) for shape in _ar_shape_cases()),
            max(int(torch.tensor(shape).prod()) for shape in _ar_graph_shape_cases()),
        )
        producer_direct_max_numel = max(
            sum(int(torch.tensor(shape).prod()) for shape in shapes)
            for shapes in output_shape_cases
        )
        attnres_max_rows = 16 if world_size == 8 else 0
        attnres_max_numel = attnres_max_rows * 7168
        staged_max_numel = max(staged_max_numel, attnres_max_numel)
        state = create_iris_state(
            group=dist.group.WORLD,
            rank_in_group=rank,
            staged_max_numel=staged_max_numel,
            producer_direct_max_numel=producer_direct_max_numel,
            dtype=torch.bfloat16,
            heap_size=None,
            device=device,
        )
        if world_size == 4 and current_platform().is_cdna4:
            assert state.tuned_staged.slots.data_ptr() != state.staged.slots.data_ptr()
            assert (
                state.tuned_staged.ready_flags.data_ptr()
                != state.staged.ready_flags.data_ptr()
            )
        if (
            current_platform().is_cdna5
            and world_size in ProducerLamport.ALL_REDUCE_WORLD_SIZES
        ):
            _check_lamport_dispatch(state, rank, world_size, device)
        k3 = None
        if attnres_max_numel:
            from tokenspeed_kernel.ops.communication._iris.kimi_k3 import (
                prepare_k3_communication,
            )

            k3 = prepare_k3_communication(
                group=dist.group.WORLD,
                rank_in_group=rank,
                staged_max_numel=staged_max_numel,
                producer_direct_max_numel=producer_direct_max_numel,
                attnres_max_numel=attnres_max_numel,
                attnres_max_rows=attnres_max_rows,
                enable_lamport=False,
                sharded_max_rows=0,
                dtype=torch.bfloat16,
                device=device,
                all_reduce=state,
            )
        for shape in _ar_shape_cases():
            _check_all_reduce(state, rank, world_size, shape, device)
        if state.staged_two_shot is not None:
            for safe in (False, True):
                _check_all_reduce_graph_replay(
                    state,
                    rank,
                    world_size,
                    (1024,),
                    device,
                    storage_offset=rank % 2,
                    safe=safe,
                )
        if world_size == 4:
            for shape in _ar_graph_shape_cases():
                verify_tuning = current_platform().is_cdna4
                if verify_tuning:
                    torch.cuda.synchronize()
                    dist.barrier()
                    tuned_before = state.tuned_staged.ready_flags.clone()
                    twoshot_before = state.staged_two_shot.ready_flags.clone()
                    torch.cuda.synchronize()
                    dist.barrier()
                _check_all_reduce_graph_replay(
                    state,
                    rank,
                    world_size,
                    shape,
                    device,
                    storage_offset=0,
                    safe=False,
                )
                if verify_tuning:
                    torch.cuda.synchronize()
                    dist.barrier()
                    tuned_changed = not torch.equal(
                        state.tuned_staged.ready_flags, tuned_before
                    )
                    twoshot_changed = not torch.equal(
                        state.staged_two_shot.ready_flags, twoshot_before
                    )
                    assert tuned_changed == (math.prod(shape) == 65536)
                    assert twoshot_changed == (math.prod(shape) != 65536)
                    dist.barrier()
            if current_platform().is_cdna4:
                _check_mixed_geometry_graph_replay(
                    state,
                    rank,
                    world_size,
                    device,
                )
        for shapes in output_shape_cases:
            _check_all_reduce_symmetric_outputs(
                state,
                rank,
                world_size,
                shapes,
                device,
            )

        # These dtype checks only use the small shape. Their states share the
        # fixed heap, so do not allocate another full BF16 prefill capacity.
        other_dtype_max_numel = 16 * (7168 + 3584)
        fp16_state = create_iris_state(
            group=dist.group.WORLD,
            rank_in_group=rank,
            staged_max_numel=0,
            producer_direct_max_numel=other_dtype_max_numel,
            dtype=torch.float16,
            heap_size=None,
            device=device,
        )
        _check_all_reduce_symmetric_outputs(
            fp16_state,
            rank,
            world_size,
            ((3, 5), (1, 1)),
            device,
        )
        if world_size > 2:
            _check_all_reduce_symmetric_outputs(
                fp16_state,
                rank,
                world_size,
                ((16, 7168), (16, 3584)),
                device,
            )

        fp32_state = create_iris_state(
            group=dist.group.WORLD,
            rank_in_group=rank,
            staged_max_numel=0,
            producer_direct_max_numel=other_dtype_max_numel,
            dtype=torch.float32,
            heap_size=None,
            device=device,
        )
        _check_all_reduce_symmetric_outputs(
            fp32_state,
            rank,
            world_size,
            ((3, 5), (1, 1)),
            device,
        )
        if world_size > 2:
            _check_all_reduce_symmetric_outputs(
                fp32_state,
                rank,
                world_size,
                ((16, 7168), (16, 3584)),
                device,
            )
        if world_size == 8:
            _check_all_reduce_residual_attnres(k3, rank, device)
            from tokenspeed_kernel.ops.communication._iris.kimi_k3 import (
                prepare_k3_communication,
            )

            # Lamport path to 32 rows; up to 16 rows the push one-shot is its oracle.
            lamport_k3 = prepare_k3_communication(
                group=dist.group.WORLD,
                rank_in_group=rank,
                staged_max_numel=0,
                producer_direct_max_numel=32 * (7168 + 3584),
                attnres_max_numel=16 * 7168,
                attnres_max_rows=16,
                enable_lamport=True,
                sharded_max_rows=0,
                dtype=torch.bfloat16,
                device=device,
                all_reduce=None,
            )
            assert lamport_k3.two_shot_region is not None
            _check_all_reduce_residual_attnres(
                lamport_k3,
                rank,
                device,
                token_counts=(1, 2, 4, 7, 8, 16, 24, 32),
                reference=state,
            )
            _check_gated_projection_attnres(lamport_k3, rank, device)
            _check_attnres_bank(lamport_k3, rank, device)
    finally:
        dist.destroy_process_group()


def _check_lamport_dispatch(state, rank: int, world_size: int, device) -> None:
    """CDNA5 reduces staged and producer payloads of whole tiles with Lamport.

    Payload sizes follow the batch, so after one warm-up every size reuses the
    same Lamport binary.
    """
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_lamport_allreduce,
    )
    from tokenspeed_kernel.ops.communication.iris import (
        iris_acquire_outputs,
        iris_all_reduce,
        iris_all_reduce_symmetric,
    )
    from utils import assert_no_triton_compile

    lamport = state.lamport
    assert lamport is not None
    expected = world_size * (world_size + 1) // 2

    def reduce_and_check_epochs(reduce, numel):
        before = lamport.epochs.clone()
        results = reduce()
        tiles = numel // lamport.BLOCK_ELEMENTS
        advanced = before.clone()
        advanced[:tiles] = (advanced[:tiles] + 1) % lamport.NUM_STAGES
        torch.testing.assert_close(lamport.epochs, advanced, atol=0, rtol=0)
        for result in results:
            torch.testing.assert_close(
                result, torch.full_like(result, expected), atol=0, rtol=0
            )

    local = torch.full((16, 7168), rank + 1, dtype=torch.bfloat16, device=device)
    reduce_and_check_epochs(
        lambda: (iris_all_reduce(state, local, safe=False),), local.numel()
    )
    with assert_no_triton_compile(iris_lamport_allreduce):
        local = torch.full((3, 7168), rank + 1, dtype=torch.bfloat16, device=device)
        reduce_and_check_epochs(
            lambda: (iris_all_reduce(state, local, safe=False),), local.numel()
        )
        outputs = iris_acquire_outputs(state, ((4, 7168), (4, 3584)))
        for output in outputs:
            output.fill_(rank + 1)
        reduce_and_check_epochs(
            lambda: iris_all_reduce_symmetric(state, outputs), 4 * (7168 + 3584)
        )


def _check_all_reduce(state, rank: int, world_size: int, shape, device) -> None:
    from tokenspeed_kernel.ops.communication.iris import iris_all_reduce

    # Each rank contributes a tensor filled with ``rank + 1``; the reduction
    # is therefore ``sum(1..world_size) = world_size*(world_size+1)/2``.
    local = torch.full(shape, rank + 1, dtype=torch.bfloat16, device=device)

    result = iris_all_reduce(state, local)

    expected_value = world_size * (world_size + 1) // 2
    expected = torch.full(shape, expected_value, dtype=torch.bfloat16, device=device)

    assert (
        result.shape == expected.shape
    ), f"shape mismatch: {result.shape} vs {expected.shape}"
    torch.testing.assert_close(result, expected, atol=0, rtol=0)


def _check_all_reduce_graph_replay(
    state,
    rank: int,
    world_size: int,
    shape,
    device,
    storage_offset: int,
    safe: bool,
) -> None:
    from tokenspeed_kernel.ops.communication.iris import iris_all_reduce

    # Odd ranks can start one BF16 element into storage; retain guard elements.
    numel = math.prod(shape)
    storage = torch.full(
        (numel + storage_offset + 1,), -1, dtype=torch.bfloat16, device=device
    )
    local = storage[storage_offset : storage_offset + numel].view(shape)
    assert local.is_contiguous() and local.data_ptr() % 8 == 2 * storage_offset
    local.fill_(rank + 1)
    result = iris_all_reduce(
        state, local, op=dist.ReduceOp.SUM, safe=safe, async_op=False
    )
    assert (result.data_ptr() == local.data_ptr()) == (not safe)
    expected_value = world_size * (world_size + 1) // 2
    torch.testing.assert_close(local, result, atol=0, rtol=0)
    torch.testing.assert_close(
        result,
        torch.full_like(result, expected_value),
        atol=0,
        rtol=0,
    )

    local.fill_(rank + 1)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_result = iris_all_reduce(
            state, local, op=dist.ReduceOp.SUM, safe=safe, async_op=False
        )
    assert (graph_result.data_ptr() == local.data_ptr()) == (not safe)

    for replay_index in range(1, 5):
        scale = replay_index + 1
        local.fill_(scale * (rank + 1))
        torch.cuda.synchronize()
        dist.barrier()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(local, graph_result, atol=0, rtol=0)
        torch.testing.assert_close(
            graph_result,
            torch.full_like(graph_result, scale * expected_value),
            atol=0,
            rtol=0,
        )
    assert storage[-1].item() == -1
    if storage_offset:
        assert storage[0].item() == -1


def _check_mixed_geometry_graph_replay(
    state,
    rank: int,
    world_size: int,
    device,
) -> None:
    from tokenspeed_kernel.ops.communication.iris import iris_all_reduce

    shapes = ((16, 4096), (65535,))
    inputs = [
        torch.empty(shape, dtype=torch.bfloat16, device=device) for shape in shapes
    ]
    graphs = []
    for local in inputs:
        local.fill_(rank + 1)
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            iris_all_reduce(state, local, safe=False)
        graphs.append(graph)

    expected_rank_sum = world_size * (world_size + 1) // 2
    snapshots = [[torch.empty_like(local) for _ in range(8)] for local in inputs]
    for replay_index in range(8):
        scale = replay_index + 1
        for local, graph, outputs in zip(inputs, graphs, snapshots, strict=True):
            local.fill_(scale * (rank + 1))
            if rank == 0:
                torch.cuda._sleep(1_000_000)
            graph.replay()
            outputs[replay_index].copy_(local)

    torch.cuda.synchronize()
    for outputs in snapshots:
        for replay_index, output in enumerate(outputs):
            expected = (replay_index + 1) * expected_rank_sum
            torch.testing.assert_close(
                output,
                torch.full_like(output, expected),
                atol=0,
                rtol=0,
            )


def _check_all_reduce_symmetric_outputs(
    state,
    rank: int,
    world_size: int,
    shapes,
    device,
) -> None:
    if not (current_platform().is_cdna4 or current_platform().is_cdna5):
        return

    from tokenspeed_kernel.ops.communication.iris import (
        iris_acquire_outputs,
        iris_all_reduce_symmetric,
    )

    outputs = iris_acquire_outputs(state, shapes)
    assert state.owns_outputs(outputs)
    assert not state.owns_outputs(tuple(torch.empty_like(output) for output in outputs))
    for index, output in enumerate(outputs, start=1):
        output.fill_(index * (rank + 1))
    results = iris_all_reduce_symmetric(state, outputs)
    result_bytes = sum(output.numel() for output in outputs) * state.dtype.itemsize
    assert all(result.untyped_storage().nbytes() == result_bytes for result in results)
    expected_value = world_size * (world_size + 1) // 2
    for index, (output, result) in enumerate(zip(outputs, results), start=1):
        torch.testing.assert_close(
            result,
            torch.full_like(output, index * expected_value),
            atol=0,
            rtol=0,
        )

    snapshots = []
    for scale in range(1, 5):
        for index, output in enumerate(outputs, start=1):
            output.fill_(scale * index * (rank + 1))
        results = iris_all_reduce_symmetric(state, outputs)
        snapshots.append(results)
    torch.cuda.synchronize()
    for scale, results in enumerate(snapshots, start=1):
        for index, (output, result) in enumerate(zip(outputs, results), start=1):
            torch.testing.assert_close(
                result,
                torch.full_like(output, scale * index * expected_value),
                atol=0,
                rtol=0,
            )

    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for index, output in enumerate(outputs, start=1):
            output.fill_(index * (rank + 1))
        graph_results = iris_all_reduce_symmetric(state, outputs)
    dist.barrier()
    eager_results = []
    for scale in range(2, 6):
        for index, output in enumerate(outputs, start=1):
            output.fill_(scale * index * (rank + 1))
        eager_results.append(iris_all_reduce_symmetric(state, outputs))
        graph.replay()
    torch.cuda.synchronize()
    for index, (output, result) in enumerate(zip(outputs, graph_results), start=1):
        torch.testing.assert_close(
            result,
            torch.full_like(output, index * expected_value),
            atol=0,
            rtol=0,
        )
    for scale, results in enumerate(eager_results, start=2):
        for index, result in enumerate(results, start=1):
            torch.testing.assert_close(
                result,
                torch.full_like(result, scale * index * expected_value),
                atol=0,
                rtol=0,
            )


def _check_all_reduce_residual_attnres(
    k3_state, rank: int, device, token_counts=(1, 2, 4, 8, 16), reference=None
) -> None:
    from tokenspeed_kernel.ops.activation.triton import (
        attnres_combine,
        attnres_partial,
    )
    from tokenspeed_kernel.ops.communication.iris import (
        iris_all_reduce,
    )

    state = k3_state.all_reduce
    for num_tokens in token_counts:
        torch.manual_seed(101 + num_tokens)
        hidden = 7168
        blocks = (torch.randn(4, num_tokens, hidden, device=device) * 0.1).to(
            torch.bfloat16
        )
        score_weight = (torch.randn(hidden, device=device) * 0.02).to(torch.bfloat16)
        output_weight = (1.0 + torch.randn(hidden, device=device) * 0.02).to(
            torch.bfloat16
        )
        residual = (torch.randn(num_tokens, hidden, device=device) * 0.1).to(
            torch.bfloat16
        )
        local = (
            torch.randn(num_tokens, hidden, device=device) * 0.01 + (rank + 1) * 0.002
        ).to(torch.bfloat16)
        scratch = (
            torch.empty(num_tokens, device=device, dtype=torch.float32),
            torch.empty(num_tokens, device=device, dtype=torch.float32),
            torch.empty(num_tokens, hidden, device=device, dtype=torch.float32),
        )
        attnres_partial(blocks, score_weight, 1e-6, scratch)

        reduced = iris_all_reduce(reference or state, local.clone(), safe=False)
        expected_residual = residual + reduced
        expected_hidden = attnres_combine(
            expected_residual,
            score_weight,
            output_weight,
            1e-6,
            scratch,
            torch.empty_like(residual),
        )
        assert k3_state.attnres_supported(
            local,
            residual,
            score_weight,
            output_weight,
            scratch,
        )
        for _ in range(4):
            actual_hidden, actual_residual = k3_state.attnres_combine(
                local,
                residual,
                score_weight,
                output_weight,
                scratch,
                eps=1e-6,
            )
            torch.testing.assert_close(
                actual_residual, expected_residual, atol=0, rtol=0
            )
            torch.testing.assert_close(
                actual_hidden, expected_hidden, atol=2e-2, rtol=2e-2
            )
            # The Lamport all-reduce plus row epilogue, the fused Lamport
            # two-shot, and the fused push one-shot agree bit for bit.
            reduced = k3_state.reduce_attention(local)
            if reduced is not None:
                split_hidden, split_residual = k3_state.attnres.epilogue(
                    reduced, residual, score_weight, output_weight, scratch, 1e-6
                )
                torch.testing.assert_close(
                    split_hidden.view(torch.int16),
                    actual_hidden.view(torch.int16),
                    atol=0,
                    rtol=0,
                )
                torch.testing.assert_close(
                    split_residual.view(torch.int16),
                    actual_residual.view(torch.int16),
                    atol=0,
                    rtol=0,
                )
            if num_tokens > k3_state.attnres.max_rows:
                continue
            fused_hidden, fused_residual = k3_state.attnres.run(
                local, residual, score_weight, output_weight, scratch, 1e-6
            )
            torch.testing.assert_close(
                actual_hidden.view(torch.int16),
                fused_hidden.view(torch.int16),
                atol=0,
                rtol=0,
            )
            torch.testing.assert_close(
                actual_residual.view(torch.int16),
                fused_residual.view(torch.int16),
                atol=0,
                rtol=0,
            )

        graph = torch.cuda.CUDAGraph()
        dist.barrier()
        with torch.cuda.graph(graph):
            graph_hidden, graph_residual = k3_state.attnres_combine(
                local,
                residual,
                score_weight,
                output_weight,
                scratch,
                eps=1e-6,
            )
        dist.barrier()
        expected_rank_sum = sum(range(1, 9))
        for replay, scale in enumerate((2, -3, 5)):
            local.fill_(scale * (rank + 1) / 128.0)
            expected_reduced = torch.full_like(
                local,
                scale * expected_rank_sum / 128.0,
            )
            expected_residual = (residual.float() + expected_reduced.float()).to(
                torch.bfloat16
            )
            expected_hidden = attnres_combine(
                expected_residual,
                score_weight,
                output_weight,
                1e-6,
                scratch,
                torch.empty_like(residual),
            )
            dist.barrier()
            if rank == replay:
                time.sleep(0.005)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(
                graph_residual,
                expected_residual,
                atol=0,
                rtol=0,
            )
            torch.testing.assert_close(
                graph_hidden,
                expected_hidden,
                atol=2e-2,
                rtol=2e-2,
            )


def _check_attnres_bank(k3_state, rank: int, device) -> None:
    """The bank two-shot against the reduction followed by ``attn_res_fwd``."""
    from tokenspeed_kernel.ops.residual import attn_res_fwd

    state = k3_state.attnres
    hidden = 7168
    assert state.bank_max_rows == 32

    def oracle(local, residual, history, num_blocks, weights):
        every = [torch.empty_like(local) for _ in range(8)]
        dist.all_gather(every, local)
        total = sum(peer.float() for peer in every).to(torch.bfloat16)
        prefix = (
            total
            if residual is None
            else (total.float() + residual.float()).to(torch.bfloat16)
        )
        if num_blocks == 0:
            x = prefix.float()
            norm = torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)
            return (x * norm * weights[2].float()).to(torch.bfloat16), prefix
        mixed = attn_res_fwd(
            prefix.clone(),
            history[:num_blocks],
            weights[0],
            weights[1],
            1e-6,
            out_norm_weight=weights[2],
            out_norm_eps=1e-5,
            num_valid_blocks=num_blocks,
        )
        return mixed, prefix

    def check(actual, expected) -> None:
        torch.testing.assert_close(
            actual[1].view(torch.int16), expected[1].view(torch.int16), atol=0, rtol=0
        )
        # The finisher scores the snapshots in another order and rounds the
        # mix to BF16 before the output norm.
        torch.testing.assert_close(
            actual[0].float(), expected[0].float(), atol=1e-3, rtol=2**-6
        )

    shared = torch.Generator(device=device).manual_seed(5309)
    store = torch.randn((11, 32, hidden), generator=shared, device=device).to(
        torch.bfloat16
    )
    weights = (
        (torch.randn(hidden, generator=shared, device=device) * 0.05).to(
            torch.bfloat16
        ),
        (1 + 0.1 * torch.randn(hidden, generator=shared, device=device)).to(
            torch.bfloat16
        ),
        torch.randn(hidden, generator=shared, device=device).to(torch.bfloat16),
    )
    generator = torch.Generator(device=device).manual_seed(5309 + rank)
    for rows, num_blocks, has_residual in (
        (1, 0, True),
        (7, 1, False),
        (16, 4, True),
        (32, 11, True),
    ):
        local = (
            torch.randn((rows, hidden), generator=generator, device=device) * 0.3
        ).to(torch.bfloat16)
        residual = (
            torch.randn((rows, hidden), generator=shared, device=device).to(
                torch.bfloat16
            )
            if has_residual
            else None
        )
        # Rows of a wider snapshot store, as the model slices its decode rows.
        history = store[:, :rows]
        assert state.bank_supported(local, residual, history, num_blocks, weights)
        expected = oracle(local, residual, history, num_blocks, weights)
        for _ in range(3):
            check(
                state.bank(
                    local,
                    residual,
                    history,
                    num_blocks,
                    weights,
                    score_eps=1e-6,
                    output_eps=1e-5,
                ),
                expected,
            )

        graph = torch.cuda.CUDAGraph()
        dist.barrier()
        with torch.cuda.graph(graph):
            graph_outputs = state.bank(
                local,
                residual,
                history,
                num_blocks,
                weights,
                score_eps=1e-6,
                output_eps=1e-5,
            )
        dist.barrier()
        for replay in range(3):
            local.copy_(
                torch.randn(local.shape, generator=generator, device=device)
                * (replay + 1)
            )
            expected = oracle(local, residual, history, num_blocks, weights)
            dist.barrier()
            if rank == replay:
                time.sleep(0.005)
            graph.replay()
            torch.cuda.synchronize()
            check(graph_outputs, expected)


def _check_gated_projection_attnres(k3_state, rank: int, device) -> None:
    """KDA's gated o-projection, projected and reduced in one launch, against
    the gated GEMV followed by ``attnres_combine``."""
    from tokenspeed_kernel.ops.activation.triton import attnres_partial
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (
        launch_gluon_gated_norm_gemv_a16w16_gfx950,
    )

    hidden, heads, head_dim = 7168, 12, 128
    k = heads * head_dim

    def check(actual, expected) -> None:
        actual_hidden, actual_residual = actual
        expected_hidden, expected_residual = expected
        torch.testing.assert_close(
            actual_residual.view(torch.int16),
            expected_residual.view(torch.int16),
            atol=0,
            rtol=0,
        )
        # The finishers sum in another order, and the mix rounds to BF16 before
        # the output norm: an element can move by a BF16 step of the mix and
        # one of its own, or by more only where cancellation leaves it tiny.
        torch.testing.assert_close(
            actual_hidden.float(), expected_hidden.float(), atol=1e-3, rtol=2**-6
        )

    for num_tokens in (2, 5, 8):
        torch.manual_seed(211 + num_tokens)
        blocks = (torch.randn(4, num_tokens, hidden, device=device) * 0.1).to(
            torch.bfloat16
        )
        score_weight = (torch.randn(hidden, device=device) * 0.02).to(torch.bfloat16)
        output_weight = (1.0 + torch.randn(hidden, device=device) * 0.02).to(
            torch.bfloat16
        )
        residual = (torch.randn(num_tokens, hidden, device=device) * 0.1).to(
            torch.bfloat16
        )
        norm_weight = (torch.randn(head_dim, device=device) * 0.2 + 1).to(
            torch.bfloat16
        )
        scratch = (
            torch.empty(num_tokens, device=device, dtype=torch.float32),
            torch.empty(num_tokens, device=device, dtype=torch.float32),
            torch.empty(num_tokens, hidden, device=device, dtype=torch.float32),
        )
        attnres_partial(blocks, score_weight, 1e-6, scratch)
        # Each rank projects its own heads through its own weight shard; the
        # gate is a strided view of the input projection.
        generator = torch.Generator(device=device).manual_seed(
            20261115 + 31 * rank + num_tokens
        )
        x = (torch.randn((num_tokens, k), device=device, generator=generator) * 0.5).to(
            torch.bfloat16
        )
        gate = torch.randn((num_tokens, 3 * k), device=device, generator=generator).to(
            torch.bfloat16
        )[:, k : 2 * k]
        weight = (torch.randn((hidden, k), device=device, generator=generator) / 32).to(
            torch.bfloat16
        )
        operands = (
            x,
            gate,
            norm_weight,
            weight,
            residual,
            score_weight,
            output_weight,
            scratch,
        )
        assert k3_state.attnres_projection_supported(*operands)
        assert not k3_state.attnres_projection_supported(
            x[:1], gate[:1], *operands[2:4], residual[:1], *operands[5:]
        )
        partial = torch.empty(num_tokens, hidden, dtype=torch.bfloat16, device=device)

        def unfused():
            launch_gluon_gated_norm_gemv_a16w16_gfx950(
                x, gate, norm_weight, weight, partial, 1e-5
            )
            return k3_state.attnres_combine(
                partial, residual, score_weight, output_weight, scratch, eps=1e-6
            )

        # Interleaved with the unfused path, which shares the mailboxes and
        # the rows' stage counters.
        for _ in range(4):
            expected = unfused()
            check(
                k3_state.attnres_projection_combine(*operands, norm_eps=1e-5, eps=1e-6),
                expected,
            )

        graph = torch.cuda.CUDAGraph()
        dist.barrier()
        with torch.cuda.graph(graph):
            graph_outputs = k3_state.attnres_projection_combine(
                *operands, norm_eps=1e-5, eps=1e-6
            )
        dist.barrier()
        for replay in range(3):
            x.copy_(
                torch.randn(x.shape, device=device, generator=generator) * (replay + 1)
            )
            expected = unfused()
            dist.barrier()
            if rank == replay:
                time.sleep(0.005)
            graph.replay()
            torch.cuda.synchronize()
            check(graph_outputs, expected)


def _run_ar_test(world_size: int, allocator_type: str | None) -> None:
    skip_if_unsupported(world_size, "Iris all-reduce tests")
    port = get_open_port()
    spawn_and_collect(_ar_worker_fn, (world_size, port, allocator_type), world_size)


@pytest.mark.parametrize("allocator_type", ["torch", "vmem"])
def test_iris_all_reduce_correctness_world2(allocator_type):
    _run_ar_test(world_size=2, allocator_type=allocator_type)


def test_iris_all_reduce_correctness_world4():
    _run_ar_test(world_size=4, allocator_type=None)


def test_iris_all_reduce_correctness_world8():
    _run_ar_test(world_size=8, allocator_type=None)


def _ar_epoch_worker_fn(rank, world_size, port, path, rows, error_dict):
    try:
        _ar_epoch_worker_main(rank, world_size, port, path, rows)
    except Exception:
        error_dict[rank] = traceback.format_exc()


def _ar_epoch_worker_main(rank, world_size, port, path, rows):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    from tokenspeed_kernel.ops.communication.iris import (
        create_iris_state,
        iris_acquire_outputs,
        iris_all_reduce,
        iris_all_reduce_symmetric,
    )

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://localhost:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        state = create_iris_state(
            group=dist.group.WORLD,
            rank_in_group=rank,
            staged_max_numel=16 * 7168,
            producer_direct_max_numel=16 * 7168,
            dtype=torch.bfloat16,
            heap_size=None,
            device=device,
        )
        # CDNA5 reduces whole-tile BF16 payloads with Lamport; sizes and
        # dtypes it cannot take still use the staged paths tested here.
        state.lamport = None
        producer_direct = path == "producer_direct"
        if producer_direct:
            local = iris_acquire_outputs(state, ((rows, 7168),))[0]
            flags = state.producer_pull.ready_flags
        else:
            local = torch.empty((rows, 7168), dtype=torch.bfloat16, device=device)
            staged = (
                state.staged_two_shot if path == "staged_two_shot" else state.staged
            )
            assert staged is not None
            flags = staged.ready_flags

        def reduce():
            if producer_direct:
                return iris_all_reduce_symmetric(state, (local,))[0]
            return iris_all_reduce(
                state, local, op=dist.ReduceOp.SUM, safe=True, async_op=False
            )

        local.fill_(rank + 1)
        reduce()
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = reduce()
        if path == "staged_one_shot":
            # Guard against the dispatcher silently picking another path.
            before = flags.clone()
            graph.replay()
            torch.cuda.synchronize()
            dist.barrier()
            used = math.ceil(rows * 7168 / state.staged.block_size)
            assert torch.equal(flags[:used, rank], before[:used, rank] + 1)

        for replay in (False, True):
            # Include entry and intermediate-stage wraps, plus a normal epoch.
            # Consecutive calls from each preset cross the wrap, so a staging
            # slot reused too early or a wait that passes too early shows up.
            for index, initial_epoch in enumerate((17, 2**31 - 1, -1, 2**31 - 2, -2)):
                torch.cuda.synchronize()
                dist.barrier()
                flags.fill_(initial_epoch)
                local.zero_()
                torch.cuda.synchronize()
                dist.barrier()
                for call in range(3):
                    # A stale flag must not let peers read before this producer.
                    if rank == world_size - 1:
                        time.sleep(0.1)
                    scale = 3 * index + call + 2
                    local.fill_(scale * (rank + 1))
                    if replay:
                        graph.replay()
                        result = captured
                    else:
                        result = reduce()
                    torch.cuda.synchronize()
                    expected = scale * world_size * (world_size + 1) // 2
                    mismatches = [None] * world_size
                    dist.all_gather_object(
                        mismatches, int(torch.count_nonzero(result != expected).item())
                    )
                    assert not any(mismatches), (
                        f"{path=} {rows=} {initial_epoch=} {call=} {replay=}: "
                        f"mismatched elements per rank: {mismatches}"
                    )
                    dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "world_size,path,rows",
    [
        (8, "producer_direct", 1),
        (8, "producer_direct", 16),
        (8, "staged_two_shot", 16),
        (2, "staged_one_shot", 1),
        (2, "staged_one_shot", 16),
    ],
)
def test_iris_all_reduce_epoch_rollover(world_size, path, rows):
    skip_if_unsupported(world_size, "Iris epoch rollover tests")
    if path != "staged_one_shot" and not current_platform().is_cdna4:
        pytest.skip("Producer-direct Iris reductions require CDNA4")
    spawn_and_collect(
        _ar_epoch_worker_fn,
        (world_size, get_open_port(), path, rows),
        world_size,
    )


def _ar_subgroup_worker_fn(rank, world_size, port, error_dict):
    try:
        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)
        dist.init_process_group(
            backend="gloo",
            init_method=f"tcp://localhost:{port}",
            rank=rank,
            world_size=world_size,
        )
        groups = (
            tuple(range(0, world_size, 2)),
            tuple(range(1, world_size, 2)),
        )
        process_groups = tuple(dist.new_group(ranks) for ranks in groups)
        group_index = rank % 2
        group = process_groups[group_index]
        group_rank = groups[group_index].index(rank)

        from tokenspeed_kernel.ops.communication.iris import create_iris_state

        state = create_iris_state(
            group=group,
            rank_in_group=group_rank,
            staged_max_numel=4 * 7,
            producer_direct_max_numel=8 * (7168 + 3584),
            dtype=torch.bfloat16,
            heap_size=None,
            device=device,
        )
        _check_all_reduce(
            state,
            group_rank,
            len(groups[group_index]),
            (4, 7),
            device,
        )
        _check_all_reduce_symmetric_outputs(
            state,
            group_rank,
            len(groups[group_index]),
            ((3, 5), (1, 1)),
            device,
        )
        _check_all_reduce_symmetric_outputs(
            state,
            group_rank,
            len(groups[group_index]),
            ((8, 7168), (8, 3584)),
            device,
        )
    except Exception:
        error_dict[rank] = traceback.format_exc()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_iris_all_reduce_noncontiguous_subgroups():
    world_size = 8
    skip_if_unsupported(world_size, "Iris subgroup all-reduce tests")
    port = get_open_port()
    spawn_and_collect(_ar_subgroup_worker_fn, (world_size, port), world_size)


def _check_placed_all_reduce(rank: int, world_size: int, gpu: int) -> None:
    """Reduce over the world from ``gpu``, which need not equal rank % GPUs."""
    from tokenspeed_kernel.ops.communication._iris import get_or_create_context
    from tokenspeed_kernel.ops.communication.iris import create_iris_state

    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    state = create_iris_state(
        group=dist.group.WORLD,
        rank_in_group=rank,
        staged_max_numel=16 * 7168,
        producer_direct_max_numel=16 * 7168,
        dtype=torch.bfloat16,
        heap_size=None,
        device=torch.device("cuda"),
    )
    ctx = get_or_create_context(heap_size=0)
    assert torch.cuda.current_device() == ctx.gpu_id == gpu
    assert ctx.zeros((1,), dtype=torch.bfloat16).device == device
    for shape in ((1, 7168), (16, 7168)):
        _check_all_reduce(state, rank, world_size, shape, device)


def _partial_placement_worker_fn(
    rank, world_size, port, base_gpu, allocator_type, error_dict
):
    try:
        os.environ["IRIS_ALLOCATOR"] = allocator_type
        dist.init_process_group(
            backend="gloo",
            init_method=f"tcp://localhost:{port}",
            rank=rank,
            world_size=world_size,
        )
        _check_placed_all_reduce(rank, world_size, base_gpu + rank)
    except Exception:
        error_dict[rank] = traceback.format_exc()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("allocator_type", ["torch", "vmem", "vmem_chunked"])
def test_iris_all_reduce_on_gpus_past_the_rank_index(allocator_type):
    """Two ranks on GPUs 2-3 of four, as with a base GPU offset of 2."""
    skip_if_unsupported(4, "Iris partial-placement tests")
    spawn_and_collect(
        _partial_placement_worker_fn,
        (2, get_open_port(), 2, allocator_type),
        2,
    )


# ---------------------------------------------------------------------------
# Suite 2: fused allreduce + residual + RMSNorm
# ---------------------------------------------------------------------------


# Token shapes spanning decode (1), short/long prefill (256, 1024), and
# the full ``max_token_num`` (8192) so we exercise both the small-M code
# path and the path that walks the full symmetric heap buffer. Hidden=2880
# is the gpt-oss-120b size we use elsewhere.
_ARRMS_TOKEN_CASES: List[int] = [1, 64, 256, 1024, 8192]
_ARRMS_HIDDEN_DIM = 2880
_ARRMS_EPS = 1e-6


def _arrms_worker_fn(rank, world_size, port, persistent, error_dict):
    try:
        _arrms_worker_main(rank, world_size, port, persistent)
    except Exception:
        error_dict[rank] = traceback.format_exc()


def _arrms_worker_main(rank: int, world_size: int, port: int, persistent: bool) -> None:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    # NCCL is fine here — iris's heap-base exchange is host-side and works
    # the same over any default group.
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://localhost:{port}",
        rank=rank,
        world_size=world_size,
    )

    try:
        from tokenspeed_kernel.ops.communication.iris import (
            create_iris_ar_rmsnorm_state,
        )

        max_token_num = max(_ARRMS_TOKEN_CASES)
        state = create_iris_ar_rmsnorm_state(
            group=dist.group.WORLD,
            rank_in_group=rank,
            max_token_num=max_token_num,
            hidden_dim=_ARRMS_HIDDEN_DIM,
            dtype=torch.bfloat16,
            persistent=persistent,
        )

        # Use a fixed RMSNorm weight that is *not* identity, so a bug in
        # the weight load path would fail the test.
        weight = torch.linspace(
            0.5, 1.5, _ARRMS_HIDDEN_DIM, dtype=torch.bfloat16, device=device
        )

        for tokens in _ARRMS_TOKEN_CASES:
            _check_arrms_one(
                state,
                rank=rank,
                world_size=world_size,
                tokens=tokens,
                weight=weight,
                device=device,
            )
        if not persistent:
            _check_arrms_lamport(rank, world_size, device)
    finally:
        dist.destroy_process_group()


def _arrms_partial(peer: int, rows: int, hidden: int, device) -> torch.Tensor:
    """Rank ``peer``'s partial; every rank can rebuild every peer's."""
    generator = torch.Generator(device=device).manual_seed(1000 * peer + rows + hidden)
    x = torch.randn(rows, hidden, generator=generator, device=device)
    x = x.to(torch.bfloat16)
    x[:, ::29] = -0.0
    return x


def _check_arrms_lamport(rank: int, world_size: int, device) -> None:
    """Decode-sized calls of the fused reduction and their graph replay.

    Widths the row-owned kernel serves reduce through it, also past its
    mailbox capacity in windows: the residual output equals the unfused
    reduction (an FP32 rank-order sum rounded to BF16) plus the residual,
    the norm differs at most by the order of the sum of squares. A width it
    does not serve keeps the Lamport mailbox for decode rows, which matches
    the pull path bit for bit.
    """
    import time

    from tokenspeed_kernel.ops.communication.iris import (
        create_iris_ar_rmsnorm_state,
        iris_allreduce_residual_rmsnorm,
        iris_lamport_residual_rmsnorm_supported,
    )
    from tokenspeed_kernel.ops.layernorm import rmsnorm

    for hidden in (7168, 2880, 1024):
        state = create_iris_ar_rmsnorm_state(
            group=dist.group.WORLD,
            rank_in_group=rank,
            max_token_num=320,
            hidden_dim=hidden,
            dtype=torch.bfloat16,
        )
        row_owned = iris_lamport_residual_rmsnorm_supported(
            world_size, hidden, torch.bfloat16
        )
        assert (state._row_owned is not None) == row_owned
        assert (state._lamport is not None) == (world_size in (4, 8) and not row_owned)
        mailbox = state._lamport
        weight = torch.linspace(0.5, 1.5, hidden, dtype=torch.bfloat16, device=device)
        # Past 128 rows the row-owned reduction runs one launch per window.
        for rows in (1, 8, 3, 16, 4, 17, 2, 129, 320, 5):
            x = _arrms_partial(rank, rows, hidden, device)
            residual = torch.randn(rows, hidden, device=device).to(torch.bfloat16)
            fast = [
                t.clone()
                for t in iris_allreduce_residual_rmsnorm(
                    state, input_tensor=x, residual=residual, weight=weight, eps=1e-6
                )
            ]
            if row_owned:
                reduced = _arrms_partial(0, rows, hidden, device).float()
                for peer in range(1, world_size):
                    reduced += _arrms_partial(peer, rows, hidden, device).float()
                want_norm, want_residual = rmsnorm(
                    reduced.bfloat16(), weight, 1e-6, residual=residual
                )
                assert torch.equal(fast[1], want_residual), (hidden, rows)
                steps = (
                    fast[0].view(torch.int16).int() - want_norm.view(torch.int16).int()
                ).abs()
                assert steps.max() <= 1, (hidden, rows)
                continue
            state._lamport = None
            pulled = iris_allreduce_residual_rmsnorm(
                state, input_tensor=x, residual=residual, weight=weight, eps=1e-6
            )
            state._lamport = mailbox
            for got, want in zip(fast, pulled, strict=True):
                assert torch.equal(got.view(torch.int16), want.view(torch.int16))
        if not row_owned and mailbox is None:
            continue
        # Captured decode calls with one rank late, replayed without host sync.
        x = torch.empty(4, hidden, dtype=torch.bfloat16, device=device)
        residual = torch.randn(4, hidden, device=device).to(torch.bfloat16)
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs = [
                iris_allreduce_residual_rmsnorm(
                    state,
                    input_tensor=x,
                    residual=residual,
                    weight=weight,
                    eps=1e-6,
                )
                for _ in range(3)
            ]
        for replay in range(4):
            x.fill_((rank + 1) * (replay + 1) / 64)
            dist.barrier()
            if rank == replay % world_size:
                time.sleep(0.005)
            graph.replay()
            torch.cuda.synchronize()
            want = (
                residual.float() + world_size * (world_size + 1) / 2 * (replay + 1) / 64
            ).to(torch.bfloat16)
            for _, residual_out in outs:
                torch.testing.assert_close(residual_out, want, atol=0, rtol=0)
        dist.barrier()


def _check_arrms_one(state, rank, world_size, tokens, weight, device) -> None:
    from tokenspeed_kernel.ops.communication.iris import (
        iris_allreduce_residual_rmsnorm,
    )

    # Each rank contributes ``rank + 1``; sum across ranks is therefore
    # ``world_size * (world_size + 1) / 2``. Residual is non-uniform
    # (linspace) so the kernel can't accidentally short-circuit it.
    x = torch.full(
        (tokens, _ARRMS_HIDDEN_DIM), rank + 1, dtype=torch.bfloat16, device=device
    )
    residual = (
        torch.arange(tokens * _ARRMS_HIDDEN_DIM, dtype=torch.float32, device=device)
        .reshape(tokens, _ARRMS_HIDDEN_DIM)
        .mul_(0.001)
        .to(torch.bfloat16)
    )

    norm_out, residual_out = iris_allreduce_residual_rmsnorm(
        state,
        input_tensor=x,
        residual=residual,
        weight=weight,
        eps=_ARRMS_EPS,
    )

    # Reference: do everything in fp32, mirroring the AMD test exactly so
    # tolerance differences only reflect implementation noise, not
    # reference noise.
    reduced = torch.full(
        (tokens, _ARRMS_HIDDEN_DIM),
        world_size * (world_size + 1) // 2,
        dtype=torch.float32,
        device=device,
    )
    ref_residual = reduced + residual.float()
    ref_norm = ref_residual * torch.rsqrt(
        ref_residual.pow(2).mean(dim=-1, keepdim=True) + _ARRMS_EPS
    )
    ref_norm = ref_norm * weight.float()

    torch.testing.assert_close(residual_out.float(), ref_residual, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(norm_out.float(), ref_norm, atol=2e-2, rtol=2e-2)


def _run_arrms_test(world_size: int, persistent: bool) -> None:
    skip_if_unsupported(world_size, "Iris fused tests")
    port = get_open_port()
    spawn_and_collect(_arrms_worker_fn, (world_size, port, persistent), world_size)


@pytest.mark.parametrize("persistent", [False, True], ids=["per_row", "persistent"])
def test_iris_allreduce_residual_rmsnorm_world1(persistent: bool):
    # Single-rank smoke test: exercises the inline-barrier self-signal/wait
    # path (rank sends to itself) and the v1 device_barrier no-op case.
    _run_arrms_test(world_size=1, persistent=persistent)


@pytest.mark.parametrize("persistent", [False, True], ids=["per_row", "persistent"])
def test_iris_allreduce_residual_rmsnorm_world2(persistent: bool):
    _run_arrms_test(world_size=2, persistent=persistent)


@pytest.mark.parametrize("persistent", [False, True], ids=["per_row", "persistent"])
def test_iris_allreduce_residual_rmsnorm_world4(persistent: bool):
    _run_arrms_test(world_size=4, persistent=persistent)


@pytest.mark.parametrize("persistent", [False, True], ids=["per_row", "persistent"])
def test_iris_allreduce_residual_rmsnorm_world8(persistent: bool):
    _run_arrms_test(world_size=8, persistent=persistent)


def _arrms_hint_worker_fn(rank, world_size, port, error_dict):
    try:
        _arrms_hint_worker_main(rank, world_size, port)
    except Exception:
        error_dict[rank] = traceback.format_exc()


def _arrms_hint_worker_main(rank: int, world_size: int, port: int) -> None:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://localhost:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        from tokenspeed_kernel._triton import triton
        from tokenspeed_kernel.ops.communication._iris.all_reduce import (
            iris_pull_oneshot_rmsnorm,
            iris_pull_oneshot_rmsnorm_persistent,
        )
        from tokenspeed_kernel.ops.communication.iris import (
            create_iris_ar_rmsnorm_state,
        )

        # 1024 rows are 16-byte multiples; 2884 rows only 8-byte multiples.
        # Neither width takes the row-owned reduction, so both stage rows.
        for hidden in (1024, 2884):
            for persistent in (False, True):
                state = create_iris_ar_rmsnorm_state(
                    group=dist.group.WORLD,
                    rank_in_group=rank,
                    max_token_num=512,
                    hidden_dim=hidden,
                    dtype=torch.bfloat16,
                    persistent=persistent,
                )
                weight = torch.linspace(0.5, 1.5, hidden, device=device)
                weight = weight.to(torch.bfloat16)
                for tokens in (1, 4, 16, 300):
                    gen = torch.Generator(device=device).manual_seed(
                        tokens * world_size + rank
                    )
                    x = torch.randn(tokens, hidden, generator=gen, device=device)
                    x = x.to(torch.bfloat16)
                    residual = torch.randn(
                        tokens, hidden, generator=gen, device=device
                    ).to(torch.bfloat16)
                    norm, res = state.fused(x, residual, weight, _ARRMS_EPS)

                    view = state._input_buf[:tokens]
                    view.copy_(x)
                    ref_norm, ref_res = torch.empty_like(x), torch.empty_like(x)
                    state._ctx.device_barrier()
                    if persistent:
                        kernel = iris_pull_oneshot_rmsnorm_persistent
                        grid = (min(tokens, state._num_programs),)
                    else:
                        kernel = iris_pull_oneshot_rmsnorm
                        grid = (tokens,)
                    kernel[grid](
                        view,
                        residual,
                        weight,
                        ref_norm,
                        ref_res,
                        tokens,
                        state._ctx.get_heap_bases(),
                        iris_rank=rank,
                        world_size=world_size,
                        rank_start=0,
                        rank_stride=1,
                        HIDDEN_SIZE=hidden,
                        BLOCK_SIZE=triton.next_power_of_2(hidden),
                        EPS=_ARRMS_EPS,
                        num_warps=8,
                    )
                    state._ctx.device_barrier()
                    case = f"hidden={hidden} persistent={persistent} tokens={tokens}"
                    assert torch.equal(norm, ref_norm), case
                    assert torch.equal(res, ref_res), case
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 8])
def test_iris_ar_rmsnorm_aligned_peer_loads_match_unhinted(world_size: int):
    skip_if_unsupported(world_size, "Iris fused tests")
    port = get_open_port()
    spawn_and_collect(_arrms_hint_worker_fn, (world_size, port), world_size)
