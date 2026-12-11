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

"""Run with torchrun --nproc-per-node=2 -m pytest <this file>.

Each test runs once per shareable handle type. Fabric handles need an IMEX
channel; without one the fabric cases skip and POSIX descriptors still run.
"""
import os
import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

pytest.importorskip("cuda.bindings.driver")

from tokenspeed_kernel.ops.communication.peer_weights import (
    ExpertPartition,
    ExpertWeightShard,
    create_peer_weight_store,
)
from tokenspeed_kernel.thirdparty.cuda.dwdp import vmm


@pytest.fixture(scope="module")
def peers():
    if int(os.environ.get("WORLD_SIZE", "1")) < 2:
        pytest.skip("Launch under torchrun with at least two fabric-connected GPUs")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    dist.init_process_group("gloo", timeout=timedelta(minutes=5), device_id=device)
    partition = ExpertPartition(
        dist.get_world_size() * 2, dist.get_rank(), dist.get_world_size()
    )
    yield partition, device
    dist.destroy_process_group()


@pytest.fixture(scope="module", params=["fabric", "posix_fd"])
def handle_type(request, peers):
    _, device = peers
    try:
        size = vmm.granularity(device.index, handle_type=request.param)
        vmm.release_handle(vmm.allocate(size, device.index, handle_type=request.param))
    except RuntimeError as error:
        # A device may report fabric support without an IMEX channel.
        pytest.skip(f"{request.param} handles are unavailable: {error}")
    return request.param


@pytest.fixture
def make_store(peers, handle_type):
    return lambda: _store(*peers, handle_type)


def _store(partition, device, handle_type):
    return create_peer_weight_store(
        partition=partition,
        group=dist.group.WORLD,
        device=device,
        model_identity="peer-weights-test",
        pool_page_bytes=16 * 1024**2,
        copy_implementation="simple",
        handle_type=handle_type,
        solution="cuda",
    )


def _values(first, count, width, layer, dtype, device):
    ids = torch.arange(first, first + count, device=device).reshape(-1, 1)
    columns = torch.arange(width, device=device).reshape(1, -1)
    return ((ids * 17 + columns + layer * 13) % 113).to(dtype)


def test_failed_import_closes_all_received_fds(
    peers, make_store, handle_type, monkeypatch
):
    if handle_type != "posix_fd":
        pytest.skip("Descriptor cleanup is specific to POSIX handles")
    partition, device = peers
    store = make_store()
    received = []
    recv_fds = socket.recv_fds
    import_handle = vmm.import_handle
    imports = 0

    def receive(*args, **kwargs):
        result = recv_fds(*args, **kwargs)
        received.extend(result[1])
        return result

    def fail_second_import(shared, *, handle_type):
        nonlocal imports
        imports += 1
        # The first receiving owner fails before it broadcasts its own FDs;
        # other owners must report peer loss instead of a local CUDA error.
        if partition.rank == 1 and imports == 2:
            raise RuntimeError("injected CUDA import failure")
        return import_handle(shared, handle_type=handle_type)

    monkeypatch.setattr(socket, "recv_fds", receive)
    monkeypatch.setattr(vmm, "import_handle", fail_second_import)
    try:
        store.publish_layer(
            0,
            tuple(
                ExpertWeightShard(
                    f"weight_{index}",
                    _values(
                        partition.first,
                        partition.count,
                        128,
                        index,
                        torch.uint8,
                        device,
                    ),
                    False,
                )
                for index in range(3)
            ),
            layout="import-failure-test",
        )
        if partition.rank == 1:
            with pytest.raises(RuntimeError, match="injected CUDA import failure"):
                store.finalize()
            assert received
        else:
            with pytest.raises(ConnectionError):
                store.finalize()
        for fd in received:
            with pytest.raises(OSError):
                os.fstat(fd)
    finally:
        store.close()


def test_staging_oom_aborts_all_peers_and_allows_rebuild(
    peers, make_store, monkeypatch
):
    partition, device = peers
    allocate = vmm.allocate
    allocations = 0

    def fail_second_staging(size, device_index, *, handle_type):
        nonlocal allocations
        if handle_type is None:
            allocations += 1
            if partition.rank == 1 and allocations == 2:
                raise torch.OutOfMemoryError("injected staging page OOM")
        return allocate(size, device_index, handle_type=handle_type)

    def publish(store):
        for layer in range(2):
            store.publish_layer(
                layer,
                (
                    ExpertWeightShard(
                        "weight",
                        _values(
                            partition.first,
                            partition.count,
                            1048585,
                            layer,
                            torch.uint8,
                            device,
                        ),
                        False,
                    ),
                ),
                layout="staging-oom-test",
            )

    store = make_store()
    publish(store)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(vmm, "allocate", fail_second_staging)
            with pytest.raises(RuntimeError, match="injected staging page OOM"):
                store.finalize()
        assert store._closed
        assert not store._finalized
        assert not store._handles
        assert not store._mappings
        assert not store._reservations
        dist.monitored_barrier()
    finally:
        store.close()

    rebuilt = make_store()
    try:
        publish(rebuilt)
        rebuilt.finalize()
        for layer in range(2):
            rebuilt.prefetch(layer)
            rebuilt.acquire(layer)
            expected = _values(
                0, partition.num_experts, 1048585, layer, torch.uint8, device
            )
            torch.testing.assert_close(
                rebuilt.weights(layer)["weight"], expected, rtol=0, atol=0
            )
            rebuilt.release(layer)
    finally:
        rebuilt.close()


@pytest.mark.parametrize("layers", [2, 3])
def test_composite_weights_and_queued_forward_lifetime(peers, make_store, layers):
    partition, device = peers
    store = make_store()
    fields = (
        ("weight", 1048585, torch.uint8),
        ("scale", 524291, torch.float32),
        ("fp8", 131077, torch.float8_e4m3fn),
    )
    try:
        for layer in range(layers):
            shards = tuple(
                ExpertWeightShard(
                    name,
                    _values(
                        partition.first, partition.count, width, layer, dtype, device
                    ),
                    False,
                )
                for name, width, dtype in fields
            )
            shards += (
                ExpertWeightShard(
                    "alpha",
                    _values(
                        partition.first,
                        partition.count,
                        1,
                        layer,
                        torch.float32,
                        device,
                    ),
                    True,
                ),
            )
            owned = store.publish_layer(layer, shards, layout="expert-major-test")
            for shard in shards:
                torch.testing.assert_close(
                    owned[shard.name].float(), shard.tensor.float(), rtol=0, atol=0
                )
        store.finalize()
        stable = {
            layer: {
                name: value.data_ptr() for name, value in store.weights(layer).items()
            }
            for layer in range(layers)
        }
        for layer in range(layers):
            store.acquire(layer)
            for name, width, dtype in (*fields, ("alpha", 1, torch.float32)):
                expected = _values(
                    0, partition.num_experts, width, layer, dtype, device
                )
                torch.testing.assert_close(
                    store.weights(layer)[name].float(), expected.float(), rtol=0, atol=0
                )
            store.release(layer)
        checks = []
        expected_checks = []
        for iteration in range(128):
            for layer in range(layers):
                store.acquire(layer)
                torch.cuda._sleep(100000)
                value = store.weights(layer)["weight"]
                sample = value[:, ::4093].sum(dtype=torch.int64)
                checks.append(sample)
                expected_checks.append(layer)
                store.release(layer)
                if layer + 1 < layers:
                    store.prefetch(layer + 1)
        torch.cuda.synchronize()
        references = [
            int(
                _values(
                    0, partition.num_experts, fields[0][1], layer, torch.uint8, device
                )[:, ::4093]
                .sum()
                .item()
            )
            for layer in range(layers)
        ]
        assert [int(x.item()) for x in checks] == [
            references[x] for x in expected_checks
        ]
        assert stable == {
            layer: {
                name: value.data_ptr() for name, value in store.weights(layer).items()
            }
            for layer in range(layers)
        }
        full_layer_bytes = sum(
            partition.num_experts * width * torch.empty((), dtype=dtype).element_size()
            for _, width, dtype in fields
        )
        two_slot_bound = 2 * (full_layer_bytes + 2 * len(fields) * 16 * 1024**2)
        assert 0 < store.staging_bytes <= two_slot_bound
        # Every rank can pull while all other owners are idle in the CPU barrier.
        for active in range(partition.size):
            if partition.rank == active:
                for layer in reversed(range(layers)):
                    store.acquire(layer)
                    torch.testing.assert_close(
                        store.weights(layer)["weight"],
                        _values(
                            0,
                            partition.num_experts,
                            fields[0][1],
                            layer,
                            torch.uint8,
                            device,
                        ),
                        rtol=0,
                        atol=0,
                    )
                    store.release(layer)
            dist.barrier()
    finally:
        store.close()
    store.close()
    with pytest.raises(RuntimeError, match="not available"):
        store.acquire(0)


def test_reader_must_be_released_before_slot_reuse(peers, make_store):
    partition, device = peers
    store = make_store()
    try:
        for layer in range(3):
            store.publish_layer(
                layer,
                (
                    ExpertWeightShard(
                        "weight",
                        torch.ones((partition.count, 1025), device=device),
                        False,
                    ),
                ),
                layout="test",
            )
        store.finalize()
        store.acquire(0)
        with pytest.raises(RuntimeError, match="before releasing"):
            store.prefetch(2)
        with pytest.raises(RuntimeError, match="previous weight reader"):
            store.acquire(1)
        with pytest.raises(RuntimeError, match="matching reader"):
            store.release(1)
        with pytest.raises(RuntimeError, match="final weight reader"):
            store.close()
        store.release(0)
        store.acquire(2)
        store.release(2)
    finally:
        store.close()


def test_full_model_mapping_count(peers, make_store):
    partition, device = peers
    store = make_store()
    try:
        for layer in range(92):
            store.publish_layer(
                layer,
                tuple(
                    ExpertWeightShard(
                        str(field),
                        _values(
                            partition.first,
                            partition.count,
                            1025 + field,
                            layer,
                            torch.uint8,
                            device,
                        ),
                        False,
                    )
                    for field in range(4)
                ),
                layout="four-fields-test",
            )
        store.finalize()
        for layer in range(92):
            store.acquire(layer)
            for field in range(4):
                torch.testing.assert_close(
                    store.weights(layer)[str(field)],
                    _values(
                        0,
                        partition.num_experts,
                        1025 + field,
                        layer,
                        torch.uint8,
                        device,
                    ),
                    rtol=0,
                    atol=0,
                )
            store.release(layer)
    finally:
        store.close()


@pytest.mark.parametrize("switch_stream", [False, True])
def test_slot_reuse_waits_for_readers_across_streams(peers, make_store, switch_stream):
    partition, device = peers
    store = make_store()
    width = 1048585
    try:
        for layer in range(3):
            store.publish_layer(
                layer,
                (
                    ExpertWeightShard(
                        "weight",
                        torch.full(
                            (partition.count, width), float(layer + 1), device=device
                        ),
                        False,
                    ),
                ),
                layout="stream-order-test",
            )
        store.finalize()
        assert store.staging_bytes > 0
        slow = torch.cuda.Stream(device=device)
        fast = torch.cuda.Stream(device=device) if switch_stream else slow
        delayed = torch.empty((partition.num_experts, 2), device=device)
        immediate = torch.empty_like(delayed)
        overwritten = torch.empty_like(delayed)
        # Warm copies before the race; allocation synchronization can hide it.
        store.acquire(0)
        for output in (delayed, immediate, overwritten):
            output.copy_(store.weights(0)["weight"][:, :: width - 1])
        store.release(0)
        torch.cuda.synchronize()
        with torch.cuda.stream(slow):
            store.acquire(0)
            torch.cuda._sleep(300000000)
            delayed.copy_(store.weights(0)["weight"][:, :: width - 1])
            store.release(0)
        with torch.cuda.stream(fast):
            store.acquire(0)
            immediate.copy_(store.weights(0)["weight"][:, :: width - 1])
            store.release(0)
        store.acquire(2)
        overwritten.copy_(store.weights(2)["weight"][:, :: width - 1])
        store.release(2)
        torch.cuda.synchronize()
        torch.testing.assert_close(delayed, torch.ones_like(delayed), rtol=0, atol=0)
        torch.testing.assert_close(
            immediate, torch.ones_like(immediate), rtol=0, atol=0
        )
        torch.testing.assert_close(
            overwritten, torch.full_like(overwritten, 3), rtol=0, atol=0
        )
    finally:
        store.close()


def _expected_full(partition, width, layer, *, bias: int, dtype, device):
    return torch.cat(
        [
            _values(
                rank * partition.count,
                partition.count,
                width,
                layer + bias,
                dtype,
                device,
            )
            for rank in range(partition.size)
        ],
        dim=0,
    )


def test_online_weight_update_with_unaligned_edges_and_replicas(peers, make_store):
    partition, device = peers
    store = make_store()
    # Unaligned expert byte size (not divisible by 2MB VMM granularity) exercises
    # edge_intervals() alongside replicate=True scale tensors.
    width = 1048585
    try:
        for layer in range(2):
            store.publish_layer(
                layer,
                (
                    ExpertWeightShard(
                        "weight",
                        _values(
                            partition.first,
                            partition.count,
                            width,
                            layer,
                            torch.uint8,
                            device,
                        ),
                        False,
                    ),
                    ExpertWeightShard(
                        "scale",
                        _values(
                            partition.first,
                            partition.count,
                            8,
                            layer,
                            torch.float32,
                            device,
                        ),
                        True,
                    ),
                ),
                layout="online-update-test",
            )
        store.finalize()
        weight_ptrs = [store.weights(l)["weight"].data_ptr() for l in range(2)]
        scale_ptrs = [store.weights(l)["scale"].data_ptr() for l in range(2)]

        store.prepare_weight_update()
        for layer in range(2):
            owned = store.owned_weights(layer)
            owned["weight"].copy_(
                _values(
                    partition.first,
                    partition.count,
                    width,
                    layer + 5,
                    torch.uint8,
                    device,
                )
            )
            owned["scale"].copy_(
                _values(
                    partition.first,
                    partition.count,
                    8,
                    layer + 5,
                    torch.float32,
                    device,
                )
            )
        store.refresh_weights()

        assert [store.weights(l)["weight"].data_ptr() for l in range(2)] == weight_ptrs
        assert [store.weights(l)["scale"].data_ptr() for l in range(2)] == scale_ptrs

        for layer in range(2):
            store.acquire(layer)
            torch.testing.assert_close(
                store.weights(layer)["weight"],
                _expected_full(
                    partition, width, layer, bias=5, dtype=torch.uint8, device=device
                ),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                store.weights(layer)["scale"],
                _expected_full(
                    partition, 8, layer, bias=5, dtype=torch.float32, device=device
                ),
                rtol=0,
                atol=0,
            )
            store.release(layer)
        torch.cuda.synchronize()
    finally:
        store.close()


@pytest.mark.parametrize("backup", [True, False])
def test_release_and_resume_storage_preserves_addresses(peers, make_store, backup):
    partition, device = peers
    store = make_store()
    width = 1048585
    try:
        for layer in range(2):
            store.publish_layer(
                layer,
                (
                    ExpertWeightShard(
                        "weight",
                        _values(
                            partition.first,
                            partition.count,
                            width,
                            layer,
                            torch.uint8,
                            device,
                        ),
                        False,
                    ),
                ),
                layout="sleep-wake-test",
            )
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        # The first barrier runs in finalize(). With a device-bound Gloo group,
        # a plain dist.barrier() allocates its CUDA dummy tensor there, so a
        # baseline taken after finalize() would hide that allocation.
        allocated_before_finalize = torch.cuda.memory_allocated(device)
        store.finalize()
        ptrs = [store.weights(l)["weight"].data_ptr() for l in range(2)]
        assert not store.released

        for layer in range(2):
            store.acquire(layer)
            torch.testing.assert_close(
                store.weights(layer)["weight"],
                _expected_full(
                    partition, width, layer, bias=0, dtype=torch.uint8, device=device
                ),
                rtol=0,
                atol=0,
            )
            store.release(layer)
        torch.cuda.synchronize()

        # ProcessGroup::barrier reuses a process-wide dummy tensor, so active
        # bytes are order-dependent. The cumulative counter catches every
        # fresh allocation even when the static already holds a block.
        allocations_before = torch.cuda.memory_stats(device)[
            "allocated_bytes.all.allocated"
        ]
        store.release_storage(backup=backup)
        assert (
            torch.cuda.memory_stats(device)["allocated_bytes.all.allocated"]
            == allocations_before
        )
        torch.cuda.empty_cache()
        assert torch.cuda.memory_allocated(device) <= allocated_before_finalize
        assert store.released
        assert store.physical_bytes == 0
        assert store.staging_bytes == 0
        if not backup:
            # torch_memory_saver(discard) wipes device-side weight-region
            # buffers before resume; verify resume_storage resets sequence flags.
            store._flags.values.zero_()
            torch.cuda.synchronize()

        store.resume_storage(backup=backup)
        assert not store.released
        assert store.physical_bytes > 0
        assert store.staging_bytes > 0
        assert [store.weights(l)["weight"].data_ptr() for l in range(2)] == ptrs

        bias = 0
        if not backup:
            bias = 9
            store.prepare_weight_update()
            for layer in range(2):
                store.owned_weights(layer)["weight"].copy_(
                    _values(
                        partition.first,
                        partition.count,
                        width,
                        layer + bias,
                        torch.uint8,
                        device,
                    )
                )
            store.refresh_weights()

        for layer in range(2):
            store.acquire(layer)
            torch.testing.assert_close(
                store.weights(layer)["weight"],
                _expected_full(
                    partition, width, layer, bias=bias, dtype=torch.uint8, device=device
                ),
                rtol=0,
                atol=0,
            )
            store.release(layer)
        torch.cuda.synchronize()

        # Closing while released must succeed cleanly.
        store.release_storage(backup=False)
        assert store.released
    finally:
        store.close()
