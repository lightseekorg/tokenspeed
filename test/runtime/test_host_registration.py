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
    allocate_exact_pinned_tensor,
    allocate_host_buffer,
    hugepage_size_bytes,
    registered_host_bytes,
    smaps_anon_hugepages_bytes,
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


@requires_cuda
def test_exact_pinned_tensor_bypasses_caching_allocator_and_aligns_thp():
    torch.cuda.init()
    hp_size = hugepage_size_bytes()
    # Non-power-of-two table at least one huge page when THP is available (6 MiB on 2 MiB x86).
    rows = max(4096, ((hp_size or (2 << 20)) * 3) // 160 + 13)
    shape = (rows, 160)
    before = torch.cuda.host_memory_stats().get("allocated_bytes.all.current", 0)
    for _ in range(3):
        tensor = allocate_exact_pinned_tensor(
            shape, torch.float8_e4m3fn, advise_hugepages=True
        )
        assert tensor.shape == shape
        assert tensor.dtype == torch.float8_e4m3fn
        assert tensor.device.type == "cpu"
        assert tensor.is_pinned()
        after = torch.cuda.host_memory_stats().get("allocated_bytes.all.current", 0)
        assert after == before
        if hp_size is not None and tensor.numel() >= hp_size:
            assert tensor.data_ptr() % hp_size == 0
            assert (
                smaps_anon_hugepages_bytes(tensor.data_ptr(), tensor.numel())
                is not None
            )
        tensor[0].fill_(1.5)
        tensor[-1].fill_(-2.0)
        gpu_pair = torch.stack([tensor[0], tensor[-1]]).to("cuda", non_blocking=True)
        torch.cuda.synchronize()
        assert gpu_pair[0, 0].item() == 1.5
        assert gpu_pair[1, 0].item() == -2.0
        del tensor, gpu_pair
        gc.collect()


@requires_cuda
def test_exact_pinned_tensor_fallback_clears_cuda_last_error(monkeypatch):
    from tokenspeed.runtime.cache import host_allocation

    torch.cuda.init()
    real_cudart = torch.cuda.cudart()

    class _FailingRuntime:
        def cudaHostRegister(self, ptr, size, flags):
            # Trigger a real CUDA runtime error (invalid flags) so sticky last error is set.
            return real_cudart.cudaHostRegister(ptr, size, 0xFFFF)

        def cudaHostUnregister(self, ptr):
            return real_cudart.cudaHostUnregister(ptr)

    orig_init = _RegisteredHostBuffer.__init__

    def _patched_init(self, nbytes: int, *, align_bytes: int = 0):
        orig_init(self, nbytes, align_bytes=align_bytes)
        self._runtime = _FailingRuntime()

    monkeypatch.setattr(
        host_allocation._RegisteredHostBuffer, "__init__", _patched_init
    )
    tensor = allocate_exact_pinned_tensor(
        (256, 160), torch.bfloat16, advise_hugepages=False
    )
    assert tensor.is_pinned()
    assert tensor.shape == (256, 160)
    # Sticky error must have been cleared so the next CUDA op succeeds.
    probe = torch.ones(16, device="cuda") + 1
    torch.cuda.synchronize()
    assert int(probe.sum().item()) == 32


def test_hugepage_size_prefers_thp_pmd_over_meminfo(monkeypatch):
    from tokenspeed.runtime.cache import host_allocation

    monkeypatch.setattr(host_allocation.sys, "platform", "linux")
    monkeypatch.setattr(host_allocation, "_thp_pmd_size_bytes", lambda: 2 << 20)
    monkeypatch.setattr(host_allocation, "_active_mthp_size_bytes", lambda _pmd: None)
    assert host_allocation.hugepage_size_bytes() == 2 << 20

    # When PMD THP is disabled (e.g. 512 MiB on aarch64+64k), prefer active mTHP.
    monkeypatch.setattr(host_allocation, "_thp_pmd_size_bytes", lambda: 512 << 20)
    monkeypatch.setattr(
        host_allocation, "_active_mthp_size_bytes", lambda _pmd: 2 << 20
    )
    assert host_allocation.hugepage_size_bytes() == 2 << 20


def test_advise_and_populate_shmem_populates_and_falls_back(monkeypatch, tmp_path):
    import ctypes
    import errno
    import os

    from tokenspeed.runtime.cache import host_allocation

    nbytes = 4 << 20
    backing_dir = "/dev/shm" if os.path.isdir("/dev/shm") else str(tmp_path)
    shm_path = os.path.join(backing_dir, f"ts-ple-test-{os.getpid()}.bin")
    try:
        with open(shm_path, "w+b") as handle:
            os.ftruncate(handle.fileno(), nbytes)
            with mmap.mmap(handle.fileno(), nbytes) as region:
                host_allocation.advise_and_populate_shmem(
                    region, handle.fileno(), nbytes
                )
                region[0:4] = b"abcd"
                assert region[0:4] == b"abcd"
                if sys.platform == "linux":
                    addr = ctypes.addressof(ctypes.c_char.from_buffer(region))
                    assert (
                        host_allocation.smaps_shmem_hugepages_bytes(addr, nbytes)
                        is not None
                    )
    finally:
        if os.path.exists(shm_path):
            os.unlink(shm_path)

    # Verify EINVAL on MADV_POPULATE_WRITE falls back to posix_fallocate, while
    # ENOSPC is re-raised directly.
    fallocate_calls: list[tuple[int, int, int]] = []
    monkeypatch.setattr(
        host_allocation.os,
        "posix_fallocate",
        lambda fd, off, length: fallocate_calls.append((fd, off, length)),
    )
    monkeypatch.setattr(host_allocation, "advise_hugepages_vma", lambda _r, _n: True)

    class _FakeRegion:
        def __init__(self, err: int):
            self.err = err

        def madvise(self, _opt: int) -> None:
            raise OSError(self.err, os.strerror(self.err))

    host_allocation.advise_and_populate_shmem(_FakeRegion(errno.EINVAL), 7, nbytes)
    assert fallocate_calls == [(7, 0, nbytes)]

    with pytest.raises(OSError) as exc_info:
        host_allocation.advise_and_populate_shmem(_FakeRegion(errno.ENOSPC), 7, nbytes)
    assert exc_info.value.errno == errno.ENOSPC
