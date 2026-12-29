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

"""Real CUDA registration, copies across chunks and storage ownership."""

import gc
import mmap
import subprocess
import sys
import weakref
from pathlib import Path

import pytest
import torch

from tokenspeed.runtime.cache.host_allocation import (
    _RegisteredHostBuffer,
    allocate_host_buffer,
    registered_host_bytes,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, suite="runtime-1gpu")

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires NVIDIA CUDA",
)


@pytest.mark.parametrize(
    "chunk_bytes", [mmap.PAGESIZE, 16 * mmap.PAGESIZE, 256 * mmap.PAGESIZE]
)
@pytest.mark.parametrize("serialize", [False, True])
@requires_cuda
def test_chunked_copy_and_view_lifetime(chunk_bytes, serialize, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    size = 3 * chunk_bytes + 17
    buffer = allocate_host_buffer(
        size,
        align=True,
        register_chunk_bytes=chunk_bytes,
        serialize=serialize,
        numa_node=None,
    )
    assert buffer.numel() == size
    assert buffer.data_ptr() % mmap.PAGESIZE == 0
    assert buffer.is_pinned()
    buffer.fill_(37)
    tail = buffer[chunk_bytes : 2 * chunk_bytes]
    del buffer
    gc.collect()
    assert tail.is_pinned()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        device = tail.to("cuda", non_blocking=True)
        device.add_(5)
        tail.copy_(device, non_blocking=True)
    stream.synchronize()
    assert torch.all(tail == 42)
    # The final owner's release waits for outstanding copies on this device.
    with torch.cuda.stream(stream):
        result = tail.to("cuda", non_blocking=True)
    del tail
    gc.collect()
    assert torch.all(result == 42)


@requires_cuda
def test_last_tensor_view_releases_mapping():
    owner = _RegisteredHostBuffer(3 * mmap.PAGESIZE)
    owner.register(mmap.PAGESIZE, serialize=False)
    ref = weakref.ref(owner)
    tensor = torch.frombuffer(owner, dtype=torch.uint8)
    view = tensor[1:]
    del tensor, owner
    gc.collect()
    assert ref() is not None
    assert view.is_pinned()
    del view
    gc.collect()
    assert ref() is None


def _partial_registration_failure():
    owner = _RegisteredHostBuffer(3 * mmap.PAGESIZE)
    runtime = torch.cuda.cudart()
    tensor = torch.frombuffer(owner, dtype=torch.uint8)
    middle = tensor[mmap.PAGESIZE : 2 * mmap.PAGESIZE]
    # Force the real runtime to reject the second chunk as already registered.
    assert int(runtime.cudaHostRegister(middle.data_ptr(), middle.numel(), 0)) == 0
    try:
        with pytest.raises(RuntimeError, match="cudaHostRegister failed"):
            owner.register(mmap.PAGESIZE, serialize=False)
        assert not tensor[: mmap.PAGESIZE].is_pinned()
        # is_pinned checks a tensor storage base, not its view offset.
        middle_storage = torch.frombuffer(
            memoryview(owner)[mmap.PAGESIZE : 2 * mmap.PAGESIZE], dtype=torch.uint8
        )
        assert middle_storage.is_pinned()
        del middle_storage
    finally:
        assert int(runtime.cudaHostUnregister(middle.data_ptr())) == 0
    del middle, tensor
    owner.close()


def test_registered_budget_rounds_to_pages():
    assert registered_host_bytes(0) == 0
    assert registered_host_bytes(65536) == 65536
    assert registered_host_bytes(65537) == 65536 + mmap.PAGESIZE


@pytest.mark.parametrize("backend", ["dma", "triton"])
@requires_cuda
def test_storage_registration_boundaries_preserve_cache_transfers(backend):
    from tokenspeed_kernel.ops.kvcache.host_transfer import (
        HostTransferWorkspace,
        build_host_transfer_geometry,
        transfer_cache_blocks,
    )

    from tokenspeed.runtime.cache.host_storage import HostCacheStorage
    from tokenspeed.runtime.cache.transfer.layout import (
        CacheField,
        CacheGroupLayout,
        CacheTransferLayout,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec

    payload = 3 * mmap.PAGESIZE
    layout = CacheTransferLayout(
        num_lcm_blocks=8,
        groups=(CacheGroupLayout("kv", 1, (CacheField("k", 0, 0, payload, payload),)),),
        buffers=(torch.empty(8 * payload, dtype=torch.uint8, device="cuda"),),
        consumers=(("k",),),
    )
    storage = HostCacheStorage(
        layout,
        group_specs=(
            CacheGroupSpec(
                "kv",
                "full_history",
                rows_per_page=1,
                entry_stride_tokens=1,
                replayable=False,
            ),
        ),
        num_host_lcm_blocks=7,
        block_alignment=1,
        align_host_buffer=True,
        host_l2_allocator=None,
        register_chunk_bytes=8 * mmap.PAGESIZE,
        register_serialize=False,
        numa_node=None,
    )
    assert storage.register_chunk_bytes == 6 * mmap.PAGESIZE
    # A single transfer submission crosses several registrations, but its
    # individual field ranges stay within the aligned registration boundaries.
    geometry = build_host_transfer_geometry(
        rows=((0, 0, 0, payload, payload, 0, 1, payload),),
        layer_slices=((0, 1),),
        group_packing=(1,),
        host_group_packing=(1,),
        host_lcm_block_bytes=payload,
        num_host_lcm_blocks=7,
        num_device_lcm_blocks=7,
        num_device_buffers=1,
    ).bind(torch.device("cuda"), non_blocking=False)
    workspace = HostTransferWorkspace()
    count, _ = workspace.load_block_transfers(
        tuple((0, i, i) for i in range(1, 8)), geometry=geometry
    )
    workspace.commit_block_transfers(count, torch.device("cuda"), non_blocking=False)
    source = torch.arange(8 * payload, dtype=torch.int64, device="cuda").to(torch.uint8)
    target = torch.zeros_like(source)
    stream = torch.cuda.current_stream()
    for direction, device_buffer in (("d2h", source), ("h2d", target)):
        transfer_cache_blocks(
            direction,
            (device_buffer,),
            storage.host_buffer,
            geometry,
            workspace,
            stream,
            num_blocks=count,
            geometry_offset=0,
            num_geometry_rows=1,
            backend=backend,
            grid_cap=None,
            layer_ready_flags=None,
        )
    stream.synchronize()
    assert torch.equal(source[payload:], target[payload:])


@requires_cuda
def test_partial_registration_failure_releases_prior_chunks():
    # A deliberate CUDA error leaves last-error state; isolate fault injection
    # from the tests that launch kernels afterward.
    script = f"import runpy; runpy.run_path({str(Path(__file__).resolve())!r})['_partial_registration_failure']()"
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)


@pytest.fixture
def argument_platform(monkeypatch):
    # Preserve the real GPU vendor so ROCm never imports NVIDIA-only kernels.
    if torch.cuda.is_available():
        return

    from tokenspeed_kernel.platform import ArchVersion, Platform, PlatformInfo

    from tokenspeed.runtime.utils import server_args

    # ServerArgs resolves hardware defaults before validating cache arguments.
    # Supply only that hardware metadata so validation also runs without a GPU.
    platform = PlatformInfo(
        vendor="nvidia",
        arch_version=ArchVersion(9, 0),
        device_name="test",
        device_count=1,
        total_memory=80 * 1024**3,
        memory_bandwidth=0,
        sm_count=1,
        max_threads_per_sm=2048,
        max_shared_memory_per_sm=0,
    )
    monkeypatch.setattr(Platform, "_instance", platform)
    monkeypatch.setattr(server_args, "get_nvgpu_memory_capacity", lambda: 80 * 1024)


@pytest.mark.parametrize("chunk_gib", [0.0, 1.0, 0.0625, 8.0])
@pytest.mark.usefixtures("argument_platform")
def test_cli_registration_options(chunk_gib):
    import argparse

    from tokenspeed.runtime.utils.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    cli = [
        "--model",
        "x",
        "--kvstore-size",
        "64",
        "--enable-prefix-caching",
        "--kvstore-host-register-chunk-size",
        str(chunk_gib),
    ]
    if chunk_gib:
        cli.append("--kvstore-host-register-serialize")
    args = ServerArgs.from_cli_args(parser.parse_args(cli))
    assert args.kvstore_host_register_chunk_size == chunk_gib
    assert args.kvstore_host_register_serialize == bool(chunk_gib)
    assert not args.release_host_cache_on_sleep
    assert not args.release_snapshot_on_sleep


@pytest.mark.usefixtures("argument_platform")
@pytest.mark.parametrize("l2", [False, True])
@pytest.mark.parametrize("snapshot", [False, True])
def test_host_cache_sleep_cli(l2, snapshot):
    import argparse

    from tokenspeed.runtime.utils.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    cli = [
        "--model",
        "x",
        "--enable-prefix-caching",
        "--kvstore-size",
        "64",
        "--enable-memory-saver",
        "--weight-memory-policy",
        "cpu_backup",
        "--kvstore-host-register-chunk-size",
        "1",
    ]
    if l2:
        cli.append("--release-host-cache-on-sleep")
    if snapshot:
        cli.append("--release-snapshot-on-sleep")
    args = ServerArgs.from_cli_args(parser.parse_args(cli))
    assert args.release_host_cache_on_sleep == l2
    assert args.release_snapshot_on_sleep == snapshot
    if snapshot:
        with pytest.raises(ValueError, match="requires a retraction snapshot pool"):
            ServerArgs.from_cli_args(
                parser.parse_args([*cli, "--retraction-snapshot-ratio", "0"])
            )


@pytest.mark.usefixtures("argument_platform")
def test_host_cache_sleep_rejects_encode_before_bootstrap():
    from tokenspeed.runtime.utils.server_args import ServerArgs

    with pytest.raises(ValueError, match="release-host-cache-on-sleep.*local Host L2"):
        ServerArgs(
            model="x",
            device="cuda",
            disaggregation_mode="encode",
            enable_memory_saver=True,
            weight_memory_policy="cpu_backup",
            kvstore_host_register_chunk_size=1,
            release_host_cache_on_sleep=True,
        )


@pytest.mark.usefixtures("argument_platform")
@pytest.mark.parametrize(
    "override",
    [
        {"enable_memory_saver": False, "weight_memory_policy": None},
        {"kvstore_host_register_chunk_size": 0},
        {"kvstore_storage_backend": "mooncake"},
        {"shared_l2_config": "{}"},
        {"disk_tier_paths": ["/tmp/cache"]},
        {"peer_prefix_port": 7070},
    ],
)
@pytest.mark.parametrize("snapshot", [False, True])
def test_host_cache_sleep_rejects_unsupported_owners(override, snapshot):
    from tokenspeed.runtime.utils.server_args import ServerArgs

    args = ServerArgs(
        model="x",
        device="cuda",
        kvstore_size=64,
        enable_prefix_caching=True,
        enable_memory_saver=True,
        weight_memory_policy="cpu_backup",
        kvstore_host_register_chunk_size=1,
        release_host_cache_on_sleep=True,
        release_snapshot_on_sleep=snapshot,
    )
    for field, value in override.items():
        setattr(args, field, value)
    with pytest.raises(ValueError, match="--release-host-cache-on-sleep") as exc:
        args.validate_cache_options()
    assert ("--release-snapshot-on-sleep" in str(exc.value)) == snapshot


@pytest.mark.parametrize("chunk_gib", [-1, float("inf"), float("nan"), 0.0000001])
@pytest.mark.usefixtures("argument_platform")
def test_invalid_registration_size_is_rejected(chunk_gib):
    from tokenspeed.runtime.utils.server_args import ServerArgs

    with pytest.raises(ValueError, match="kvstore-host-register-chunk-size"):
        ServerArgs(
            model="x",
            kvstore_size=64,
            enable_prefix_caching=True,
            kvstore_host_register_chunk_size=chunk_gib,
        )


@pytest.mark.usefixtures("argument_platform")
def test_serialization_without_registration_is_rejected():
    from tokenspeed.runtime.utils.server_args import ServerArgs

    with pytest.raises(ValueError, match="positive chunk size"):
        ServerArgs(model="x", kvstore_host_register_serialize=True)
