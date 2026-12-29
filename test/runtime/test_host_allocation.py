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

"""Allocator-policy preservation, aligned buffers, NUMA binding and memory budgeting."""

import ctypes
import ctypes.util
import errno
import gc
import json
import logging
import mmap
import os
import subprocess
import sys
from pathlib import Path

import psutil
import pytest
import torch

from tokenspeed.runtime.cache import host_allocation
from tokenspeed.runtime.cache.host_allocation import (
    _mapping_huge_page_bytes,
    allocate_host_buffer,
    collapse_to_huge_pages,
    host_register_enabled,
)
from tokenspeed.runtime.cache.transfer.lanes import (
    largest_pinned_fit,
    pinned_host_bytes,
)
from tokenspeed.runtime.utils import launcher

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=90, suite="runtime-1gpu")


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires real CUDA allocator",
)
@pytest.mark.parametrize(
    "variable,config,expected",
    [
        ("PYTORCH_CUDA_ALLOC_CONF", None, ("native", False, 1)),
        (
            "PYTORCH_CUDA_ALLOC_CONF",
            "pinned_use_cuda_host_register:False,pinned_num_register_threads:8",
            ("native", False, 8),
        ),
        (
            "PYTORCH_CUDA_ALLOC_CONF",
            "pinned_use_cuda_host_register:True,pinned_num_register_threads:1",
            ("native", True, 1),
        ),
        (
            "PYTORCH_CUDA_ALLOC_CONF",
            "pinned_use_cuda_host_register:True,pinned_num_register_threads:2",
            ("native", True, 2),
        ),
        (
            "PYTORCH_CUDA_ALLOC_CONF",
            "pinned_use_cuda_host_register:True,pinned_num_register_threads:8",
            ("native", True, 8),
        ),
        (
            "PYTORCH_CUDA_ALLOC_CONF",
            "backend:cudaMallocAsync",
            ("cudaMallocAsync", None, None),
        ),
        (
            "PYTORCH_ALLOC_CONF",
            "pinned_use_cuda_host_register:True,pinned_num_register_threads:4",
            ("native", True, 4),
        ),
    ],
    ids=[
        "default",
        "disabled",
        "serial",
        "parallel2",
        "parallel8",
        "async",
        "generic_alias",
    ],
)
def test_allocator_environment_is_respected(variable, config, expected):
    # Each process starts with a fresh allocator and registration thread pool.
    env = dict(os.environ)
    env.pop("PYTORCH_ALLOC_CONF", None)
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    if config is not None:
        env[variable] = config
    env["OMP_NUM_THREADS"] = "1"
    script = """
import json
import sys
import torch
import pytest

backend = torch.cuda.get_allocator_backend()
before = torch.cuda.memory._snapshot()["allocator_settings"] if backend == "native" else None
observed = [backend, before["pinned_use_cuda_host_register"] if before else None,
            before["pinned_num_register_threads"] if before else None]
if observed != json.loads(sys.argv[1]):
    print(f"Allocator environment unsupported by this PyTorch build: {observed}")
    raise SystemExit(77)
status = pytest.main(sys.argv[2:])
if before is not None:
    assert torch.cuda.memory._snapshot()["allocator_settings"] == before
raise SystemExit(status)
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            json.dumps(expected),
            f"{Path(__file__)}::test_host_buffer_keeps_allocator_policy",
            f"{Path(__file__).with_name('test_host_executor.py')}::TestCompactHostParentTest::test_both_tiers_use_the_parent_rounded_to_whole_kv_pages[True]",
            f"{Path(__file__).with_name('test_host_executor.py')}::TestCompactHostParentTest::test_both_tiers_use_the_parent_rounded_to_whole_kv_pages[disk_cuda]",
            "-q",
            "-rs",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode == 77:
        pytest.skip(result.stdout.strip())
    assert result.returncode == 0, result.stdout + result.stderr
    assert "3 passed" in result.stdout, result.stdout + result.stderr


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires pinned memory and CUDA",
)
def test_host_buffer_keeps_allocator_policy():
    torch.cuda.init()
    warmup = torch.empty(1, dtype=torch.uint8, pin_memory=True)
    native = torch.cuda.get_allocator_backend() == "native"
    before = torch.cuda.memory._snapshot()["allocator_settings"] if native else None
    aligned = host_register_enabled()
    before_threads = psutil.Process().num_threads()
    buffer = allocate_host_buffer(
        (2 << 20) + 37,
        register_chunk_bytes=0,
        serialize=False,
        align=aligned,
        numa_node=None,
    )
    if before is not None and (
        not before["pinned_use_cuda_host_register"]
        or before["pinned_num_register_threads"] == 1
    ):
        # Allow driver housekeeping, but never an implicit 128-thread pool.
        assert psutil.Process().num_threads() <= before_threads + 8
    assert buffer.is_pinned() and buffer.numel() == (2 << 20) + 37
    if aligned:
        assert buffer.data_ptr() % 4096 == 0
    buffer.fill_(17)
    tail = buffer[-37:]
    del buffer, warmup
    gc.collect()
    assert torch.all(tail.to("cuda", non_blocking=True) == 17).item()
    snapshot = allocate_host_buffer(
        1 << 20,
        register_chunk_bytes=0,
        serialize=False,
        align=False,
        numa_node=None,
    )
    snapshot.fill_(29)
    assert torch.all(snapshot.to("cuda", non_blocking=True) == 29).item()
    torch.cuda.synchronize()
    if native:
        assert torch.cuda.memory._snapshot()["allocator_settings"] == before


def _thp_never() -> bool:
    try:
        return (
            "[never]" in Path("/sys/kernel/mm/transparent_hugepage/enabled").read_text()
        )
    except OSError:
        return True


def _kernel_has_madv_collapse() -> bool:
    return launcher.kernel_supports_madv_collapse(launcher.KERNEL_OSRELEASE)


def _thp_is_2mib() -> bool:
    # A 64 KiB-page arm64 kernel's PMD page is 512 MiB, and MADV_COLLAPSE
    # rejects a 2 MiB-aligned range there with EINVAL.
    try:
        size = Path("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size").read_text()
    except OSError:
        return False
    return int(size) == 2 << 20


@pytest.mark.skipif(
    sys.platform != "linux"
    or _thp_never()
    or not _thp_is_2mib()
    or not _kernel_has_madv_collapse(),
    reason="requires Linux 6.1+ 2 MiB transparent huge pages",
)
def test_collapse_backs_the_aligned_interior_with_huge_pages():
    # A 4 KiB-page buffer, as glibc leaves the pages it faulted while the host
    # had no free huge page; collapsing it leaves no movable 4 KiB page inside.
    mapping = mmap.mmap(-1, 16 << 20, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    buffer = torch.frombuffer(mapping, dtype=torch.uint8)[12345:]
    buffer.fill_(3)
    collapse_to_huge_pages(buffer, purpose="test buffer")
    start = buffer.data_ptr()
    interior = (start + buffer.numel()) // (2 << 20) * (2 << 20) - (
        -(-start // (2 << 20)) * (2 << 20)
    )
    # The kernel may merge the mapping with an anonymous neighbour, so smaps
    # can report more than its 16 MiB.
    size, huge = _mapping_huge_page_bytes(start)
    assert size >= 16 << 20 and huge >= interior > 0
    assert torch.all(buffer == 3).item()
    del buffer
    mapping.close()


class _FakeLibc:
    """A libc whose ``madvise`` fails with each errno in turn, then succeeds."""

    def __init__(self, errors):
        self.errors = list(errors)
        self.calls = 0

    def madvise(self, *_args):
        self.calls += 1
        if not self.errors:
            return 0
        ctypes.set_errno(self.errors.pop(0))
        return -1


def _collapse_with_errors(monkeypatch, tmp_path, errors, huge=1 << 30) -> _FakeLibc:
    osrelease = tmp_path / "osrelease"
    osrelease.write_text("6.8.0-84-generic\n")
    monkeypatch.setattr(launcher, "KERNEL_OSRELEASE", str(osrelease))
    monkeypatch.setattr(host_allocation, "_COLLAPSE_RETRY_SECONDS", 0)
    monkeypatch.setattr(
        host_allocation, "_mapping_huge_page_bytes", lambda _address: (4 << 30, huge)
    )
    libc = _FakeLibc(errors)
    monkeypatch.setattr(host_allocation.ctypes, "CDLL", lambda *_a, **_k: libc)
    collapse_to_huge_pages(
        torch.empty(8 << 20, dtype=torch.uint8), purpose="test buffer"
    )
    return libc


@pytest.mark.parametrize("error", [errno.EAGAIN, errno.ENOMEM, errno.EINVAL])
def test_collapse_retries_a_transient_error(monkeypatch, tmp_path, caplog, error):
    with caplog.at_level(
        logging.INFO, logger="tokenspeed.runtime.cache.host_allocation"
    ):
        libc = _collapse_with_errors(monkeypatch, tmp_path, [error, error])
    assert libc.calls == 3
    assert "after 3 MADV_COLLAPSE calls" in caplog.text
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.parametrize("error", [errno.EAGAIN, errno.ENOMEM, errno.EINVAL])
def test_collapse_warns_when_the_retries_run_out(monkeypatch, tmp_path, caplog, error):
    attempts = host_allocation._COLLAPSE_ATTEMPTS
    with caplog.at_level(
        logging.WARNING, logger="tokenspeed.runtime.cache.host_allocation"
    ):
        libc = _collapse_with_errors(monkeypatch, tmp_path, [error] * attempts)
    assert libc.calls == attempts
    assert "1.0 of 4.0 GiB in huge pages" in caplog.text
    assert os.strerror(error) in caplog.text


def test_collapse_raises_when_einval_leaves_no_huge_page(monkeypatch, tmp_path):
    attempts = host_allocation._COLLAPSE_ATTEMPTS
    with pytest.raises(OSError, match="MADV_COLLAPSE of test buffer failed") as raised:
        _collapse_with_errors(monkeypatch, tmp_path, [errno.EINVAL] * attempts, huge=0)
    assert raised.value.errno == errno.EINVAL


def test_collapse_raises_any_other_error(monkeypatch, tmp_path):
    with pytest.raises(OSError, match="MADV_COLLAPSE of test buffer failed") as raised:
        _collapse_with_errors(monkeypatch, tmp_path, [errno.EPERM])
    assert raised.value.errno == errno.EPERM


def test_collapse_warns_on_a_kernel_without_madv_collapse(
    monkeypatch, tmp_path, caplog
):
    # An explicitly chosen registration on a kernel before Linux 6.1 keeps its
    # pages instead of failing the allocation.
    osrelease = tmp_path / "osrelease"
    osrelease.write_text("5.15.0-91-generic\n")
    monkeypatch.setattr(launcher, "KERNEL_OSRELEASE", str(osrelease))
    mapping = mmap.mmap(-1, 16 << 20, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    buffer = torch.frombuffer(mapping, dtype=torch.uint8)
    with caplog.at_level(
        logging.WARNING, logger="tokenspeed.runtime.cache.host_allocation"
    ):
        collapse_to_huge_pages(buffer, purpose="test buffer")
    assert "no MADV_COLLAPSE" in caplog.text
    del buffer
    mapping.close()


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is None
    or _thp_never()
    or not _kernel_has_madv_collapse(),
    reason="requires ROCm and Linux 6.1+ transparent huge pages",
)
def test_registered_rocm_host_buffer_is_backed_by_huge_pages():
    # Under the ROCm launcher default (registration, glibc huge pages) a Host
    # buffer's pages are movable, and allocation leaves them all huge pages,
    # which compaction does not migrate.
    code = """
import json, torch
from tokenspeed.runtime.cache.host_allocation import (
    _mapping_huge_page_bytes, allocate_host_buffer, pinned_pages_movable,
)
torch.cuda.init()
buffer = allocate_host_buffer(
    (256 << 20) + 4096, register_chunk_bytes=0, serialize=False, align=False, numa_node=None
)
start = buffer.data_ptr()
interior = (start + buffer.numel()) // (2 << 20) * (2 << 20) - -(-start // (2 << 20)) * (2 << 20)
size, huge = _mapping_huge_page_bytes(start)
buffer.fill_(5)
ok = torch.all(buffer.to("cuda", non_blocking=True) == 5).item()
print(json.dumps({"movable": pinned_pages_movable(), "huge": huge, "interior": interior, "ok": ok}))
"""
    env = dict(
        os.environ,
        GLIBC_TUNABLES="glibc.malloc.hugetlb=1",
        PYTORCH_HIP_ALLOC_CONF=(
            "pinned_use_hip_host_register:True,pinned_num_register_threads:64"
        ),
    )
    for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        env.pop(key, None)
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["movable"] and report["ok"]
    assert report["huge"] >= report["interior"] > 0


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is None
    or launcher.gtt_free_bytes(launcher.DRM_CLASS_ROOT, launcher.TTM_PAGES_LIMIT)
    is None,
    reason="requires ROCm and an amdgpu GTT pool",
)
def test_registered_pinned_allocations_register_only_their_own_blocks():
    # Under the ROCm launcher's GTT default every pinned block is the driver's
    # GTT mapping, which the kernel never moves; a rank registers only the
    # pools it allocates inside registered_pinned_allocations, after which
    # the process takes GTT memory again. Each block is freed the way it was
    # page-locked.
    code = """
import json, torch
from tokenspeed.runtime.cache.host_allocation import (
    pinned_pages_movable, registered_pinned_allocations,
)

def mapping(buffer):
    with open("/proc/self/maps") as maps:
        for line in maps:
            fields = line.split()
            low, high = (int(x, 16) for x in fields[0].split("-"))
            if low <= buffer.data_ptr() < high:
                return fields[5] if len(fields) > 5 else ""

def roundtrip(buffer, value):
    buffer.fill_(value)
    return bool(torch.all(buffer.to("cuda") == value).item())

def registers():
    settings = torch.cuda.memory._snapshot()["allocator_settings"]
    return bool(settings.get("pinned_use_hip_host_register",
                             settings.get("pinned_use_cuda_host_register")))

torch.cuda.init()
threads = torch.cuda.memory._snapshot()["allocator_settings"]["pinned_num_register_threads"]
before = torch.empty(32 << 20, dtype=torch.uint8, pin_memory=True)
with registered_pinned_allocations():
    pool = torch.empty((64 << 20) + 4096, dtype=torch.uint8, pin_memory=True)
    inside = pinned_pages_movable()
after = torch.empty(48 << 20, dtype=torch.uint8, pin_memory=True)
report = {
    "mappings": [mapping(b) for b in (before, pool, after)],
    "inside": inside, "outside": pinned_pages_movable(), "registers": registers(),
    "threads": torch.cuda.memory._snapshot()["allocator_settings"]["pinned_num_register_threads"] == threads,
    "ok": all(roundtrip(b, v) for b, v in ((before, 3), (pool, 4), (after, 5))),
}
del before, pool, after
torch.cuda.synchronize()
torch._C._host_emptyCache()
print(json.dumps(report))
"""
    env = dict(
        os.environ,
        HSA_USERPTR_FOR_PAGED_MEM="0",
        GLIBC_TUNABLES="glibc.malloc.hugetlb=1",
        PYTORCH_HIP_ALLOC_CONF="pinned_max_round_threshold_mb:1024",
    )
    for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        env.pop(key, None)
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    gtt_before, registered, gtt_after = report["mappings"]
    assert gtt_before.startswith("/dev/") and gtt_after.startswith("/dev/")
    assert not registered.startswith("/dev/")
    assert report["inside"] and not report["outside"] and not report["registers"]
    assert report["threads"] and report["ok"]


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is None
    or launcher.gtt_free_bytes(launcher.DRM_CLASS_ROOT, launcher.TTM_PAGES_LIMIT)
    is None,
    reason="requires ROCm and an amdgpu GTT pool",
)
def test_registered_pinned_allocations_keep_settings_and_reused_gtt_blocks():
    # The scope keeps the rest of the live allocator configuration, during
    # and after it. A cached GTT block of the requested size is reused inside
    # it and keeps its device mapping, which allocate_host_buffer must not
    # try to collapse into huge pages.
    code = """
import json, torch
from tokenspeed.runtime.cache.host_allocation import (
    allocate_host_buffer, registered_pinned_allocations,
)

def mapping(buffer):
    with open("/proc/self/maps") as maps:
        for line in maps:
            fields = line.split()
            low, high = (int(x, 16) for x in fields[0].split("-"))
            if low <= buffer.data_ptr() < high:
                return fields[5] if len(fields) > 5 else ""

def settings():
    return torch.cuda.memory._snapshot()["allocator_settings"]

torch.cuda.init()
config_keys = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF")
before = {k: v for k, v in settings().items() if k not in config_keys}
cached = torch.empty(64 << 20, dtype=torch.uint8, pin_memory=True)
address = cached.data_ptr()
del cached
with registered_pinned_allocations():
    inside = settings()
    reused = allocate_host_buffer(
        64 << 20, align=False, register_chunk_bytes=0, serialize=False,
        numa_node=None,
    )
after = {k: v for k, v in settings().items() if k not in config_keys}
print(json.dumps({
    "split": inside["max_split_size"], "gc": inside["garbage_collection_threshold"],
    "registers": inside.get("pinned_use_cuda_host_register",
                            inside.get("pinned_use_hip_host_register")),
    "reused": reused.data_ptr() == address, "mapping": mapping(reused),
    "restored": before == after,
}))
"""
    env = dict(
        os.environ,
        HSA_USERPTR_FOR_PAGED_MEM="0",
        GLIBC_TUNABLES="glibc.malloc.hugetlb=1",
        # PyTorch keeps the trailing comma in the live configuration, which
        # the scope carries through its updates.
        PYTORCH_HIP_ALLOC_CONF=(
            "pinned_max_round_threshold_mb:1024,max_split_size_mb:64,"
            "garbage_collection_threshold:0.6,"
        ),
    )
    for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        env.pop(key, None)
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["split"] == 64 << 20 and report["gc"] == pytest.approx(0.6)
    assert report["registers"] and report["restored"]
    assert report["reused"] and report["mapping"].startswith("/dev/")


def test_l2_alignment_padding_fits_the_pinned_reservation():
    assert largest_pinned_fit(8192, block_bytes=1024) == 8192
    payload = largest_pinned_fit(8192, block_bytes=1024, padding_bytes=4095)
    assert payload == 4096
    assert pinned_host_bytes(payload + 4095) <= 8192
    assert pinned_host_bytes(payload + 1024 + 4095) > 8192
    assert largest_pinned_fit(4095, block_bytes=1024, padding_bytes=4095) == 0
    # A roomy non-power-of-two budget needs the padded fallback when rounded.
    payload = largest_pinned_fit(3000, block_bytes=1024, padding_bytes=100)
    assert pinned_host_bytes(payload + 100) <= 3000
    assert pinned_host_bytes(payload + 1024 + 100) > 3000
    with pytest.raises(ValueError, match="non-negative"):
        largest_pinned_fit(8192, block_bytes=1024, padding_bytes=-1)


def _memory_nodes() -> list[int]:
    """NUMA nodes with memory, from ``/sys/devices/system/node/has_memory``."""
    nodes = []
    for span in Path("/sys/devices/system/node/has_memory").read_text().split(","):
        first, _, last = span.strip().partition("-")
        nodes.extend(range(int(first), int(last or first) + 1))
    return nodes


def _numa() -> ctypes.CDLL:
    numa = ctypes.CDLL(ctypes.util.find_library("numa"), use_errno=True)
    numa.move_pages.argtypes = [
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    numa.get_mempolicy.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_void_p,
        ctypes.c_ulong,
    ]
    return numa


def _thread_policy(numa: ctypes.CDLL) -> tuple[int, tuple[int, ...]]:
    mode = ctypes.c_int()
    mask = (ctypes.c_ulong * 16)()
    assert numa.get_mempolicy(ctypes.byref(mode), mask, 1025, None, 0) == 0
    return mode.value, tuple(mask)


def _page_nodes(numa: ctypes.CDLL, buffer: torch.Tensor) -> set[int]:
    """NUMA nodes of every OS page of ``buffer`` (move_pages without moving)."""
    start = buffer.data_ptr() // mmap.PAGESIZE * mmap.PAGESIZE
    pages = list(range(start, buffer.data_ptr() + buffer.numel(), mmap.PAGESIZE))
    addresses = (ctypes.c_void_p * len(pages))(*pages)
    status = (ctypes.c_int * len(pages))()
    assert numa.move_pages(0, len(pages), addresses, None, status, 0) == 0
    return set(status)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or ctypes.util.find_library("numa") is None,
    reason="requires pinned memory, CUDA and libnuma",
)
@pytest.mark.parametrize("register_chunk_bytes", [0, 16 * mmap.PAGESIZE])
def test_host_buffer_pages_land_on_the_bound_node(register_chunk_bytes):
    if not register_chunk_bytes and host_register_enabled():
        pytest.skip("PyTorch's registration threads fault pages under their own policy")
    numa = _numa()
    policy = _thread_policy(numa)
    buffers = []
    for node in _memory_nodes():
        # Distinct live buffers, so the caching allocator cannot hand one back.
        buffers.append(
            allocate_host_buffer(
                (64 << 20) + len(buffers) * mmap.PAGESIZE,
                align=False,
                register_chunk_bytes=register_chunk_bytes,
                serialize=False,
                numa_node=node,
            )
        )
        assert _page_nodes(numa, buffers[-1]) == {node}
        assert _thread_policy(numa) == policy
    # One OS page: a DMA cannot span the chunked path's separate registrations.
    page = buffers[-1][: mmap.PAGESIZE]
    page.fill_(23)
    assert torch.all(page.to("cuda", non_blocking=True) == 23).item()


class _CudaStatus(int):
    def __str__(self):
        return "cudaError.???"


class _MockCudaRegistration:
    def __init__(self):
        self.registrations = []
        self.releases = []
        self.register_status = lambda address, size: 0
        self.unregister_status = 0
        self.last_error = 0

    def cudaHostRegister(self, address, size, flags):
        assert self.last_error == 0
        self.registrations.append((address, size))
        status = self.register_status(address, size)
        if status:
            self.last_error = status
        return _CudaStatus(status)

    def cudaHostUnregister(self, address):
        self.releases.append(address)
        if self.unregister_status:
            self.last_error = self.unregister_status
        return _CudaStatus(self.unregister_status)

    def cudaGetLastError(self):
        status = self.last_error
        self.last_error = 0
        return _CudaStatus(status)


@pytest.fixture
def cuda_registration(monkeypatch, tmp_path):
    from contextlib import nullcontext

    runtime = _MockCudaRegistration()
    monkeypatch.setattr(torch.version, "cuda", "mock")
    monkeypatch.setattr(torch.cuda, "cudart", lambda: runtime)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "locks"))
    return runtime


@pytest.mark.parametrize("page_stride", [1152, 147456])
def test_host_kv_registration_chunks_cover_whole_pages(page_stride):
    from math import lcm

    from tokenspeed.runtime.layers.attention.kv_cache.arena import (
        _host_registration_chunks,
    )

    chunk, alignment = _host_registration_chunks(page_stride)
    assert alignment == lcm(page_stride, mmap.PAGESIZE)
    assert chunk % alignment == 0
    assert (128 << 20) - alignment < chunk <= 128 << 20


@pytest.mark.parametrize("page_stride", [1152, 147456])
def test_register_retries_with_backoff_and_aligned_smaller_chunks(
    cuda_registration, monkeypatch, page_stride
):
    from math import lcm

    from tokenspeed.runtime.cache import host_allocation

    alignment = lcm(page_stride, mmap.PAGESIZE)
    chunk = 5 * alignment
    size = chunk + page_stride
    delays = []

    def sleep(delay):
        assert cuda_registration.last_error == 0
        delays.append(delay)

    monkeypatch.setattr(host_allocation, "sleep", sleep)
    cuda_registration.register_status = lambda address, size: 2 if size == chunk else 0

    buffer = allocate_host_buffer(
        size,
        align=True,
        register_chunk_bytes=chunk,
        serialize=True,
        numa_node=None,
        chunk_alignment_bytes=alignment,
    )
    start = buffer.data_ptr()
    assert cuda_registration.last_error == 0
    assert delays == [0.25, 1.0]
    assert cuda_registration.registrations == [
        (start, chunk),
        (start, chunk),
        (start, chunk),
        (start, 2 * alignment),
        (start + 2 * alignment, 2 * alignment),
        (
            start + 4 * alignment,
            host_allocation.registered_host_bytes(size) - 4 * alignment,
        ),
    ]
    assert all(
        (address - start) % alignment == 0
        for address, _ in cuda_registration.registrations
    )
    assert buffer.numel() == size
    del buffer
    assert cuda_registration.releases == [
        start + 4 * alignment,
        start + 2 * alignment,
        start,
    ]


def test_register_failure_reports_numeric_code_and_unwinds(
    cuda_registration, monkeypatch
):
    from tokenspeed.runtime.cache import host_allocation

    monkeypatch.setattr(host_allocation, "sleep", lambda delay: None)
    chunk = 2 * mmap.PAGESIZE

    def register_status(address, size):
        first_address, _ = cuda_registration.registrations[0]
        return 0 if address == first_address else 999

    cuda_registration.register_status = register_status
    with pytest.raises(
        RuntimeError, match=r"cudaHostRegister.*status=999 \(cudaError\.\?\?\?\)"
    ):
        allocate_host_buffer(
            2 * chunk,
            align=False,
            register_chunk_bytes=chunk,
            serialize=True,
            numa_node=None,
        )
    first, second = (address for address, _ in cuda_registration.registrations[:2])
    assert cuda_registration.registrations[1:] == (
        [(second, chunk)] * 3 + [(second, mmap.PAGESIZE)] * 3
    )
    assert cuda_registration.releases == [first]
    assert cuda_registration.last_error == 0


def test_invalid_registration_reports_numa_memory_without_retry(
    cuda_registration, monkeypatch, tmp_path
):
    from tokenspeed.runtime.cache import host_allocation

    node = tmp_path / "node1"
    node.mkdir()
    (node / "meminfo").write_text(
        "Node 1 MemTotal: 65536 kB\nNode 1 MemFree: 8192 kB\n"
    )
    monkeypatch.setattr(host_allocation, "_NUMA_MEMINFO_DIR", str(tmp_path))
    cuda_registration.register_status = lambda address, size: 1
    chunk = mmap.PAGESIZE
    with host_allocation._RegisteredHostBuffer(2 * chunk) as buffer:
        with pytest.raises(RuntimeError) as failure:
            buffer.register(chunk, serialize=True, numa_node=1)
    message = str(failure.value)
    assert "cudaHostRegister failed on device 0" in message
    assert f"offset=0, bytes={chunk}, total={2 * chunk}, status=1" in message
    assert "numa_node=1, numa_available_bytes=8388608" in message
    assert len(cuda_registration.registrations) == 1


def test_unregister_failure_reports_numeric_code(cuda_registration):
    from tokenspeed.runtime.cache.host_allocation import allocate_registered_host_buffer

    chunk = mmap.PAGESIZE
    owner = allocate_registered_host_buffer(
        chunk,
        register_chunk_bytes=chunk,
        serialize=True,
        numa_node=None,
        chunk_alignment_bytes=chunk,
    )
    cuda_registration.unregister_status = 713
    try:
        with pytest.raises(
            RuntimeError, match=r"cudaHostUnregister.*status=713 \(cudaError\.\?\?\?\)"
        ):
            owner.close()
        assert cuda_registration.last_error == 0
    finally:
        cuda_registration.unregister_status = 0
        owner.close()


@pytest.mark.parametrize("numa_node", [None, 3])
def test_registered_host_prefault_is_serialized_by_numa_node(
    cuda_registration, monkeypatch, tmp_path, numa_node
):
    import fcntl
    from contextlib import contextmanager

    from tokenspeed.runtime.cache import host_allocation

    lock_dir = tmp_path / "locks"
    node = "default" if numa_node is None else numa_node
    node_lock = lock_dir / f"tokenspeed-host-prefault-node-{node}.lock"
    cuda_lock = lock_dir / "tokenspeed-host-register.lock"
    numa_policy = []
    faulted = []
    memset = ctypes.memset

    @contextmanager
    def pages_on_node(node):
        assert node == numa_node
        numa_policy.append(node)
        try:
            yield
        finally:
            numa_policy.pop()

    def assert_locked(path):
        with path.open("rb") as file:
            with pytest.raises(BlockingIOError):
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def prefault(address, value, size):
        assert numa_policy == [numa_node]
        assert_locked(node_lock)
        assert not cuda_lock.exists()
        faulted.append((address, size))
        return memset(address, 37, size)

    def register_status(address, size):
        assert numa_policy == [numa_node]
        with node_lock.open("rb") as file:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert_locked(cuda_lock)
        assert faulted == [(address, size)]
        assert ctypes.string_at(address, size) == bytes([37]) * size
        return 0

    monkeypatch.setattr(host_allocation, "pages_on_node", pages_on_node)
    monkeypatch.setattr(host_allocation.ctypes, "memset", prefault)
    cuda_registration.register_status = register_status
    chunk = mmap.PAGESIZE
    owner = host_allocation.allocate_registered_host_buffer(
        chunk,
        register_chunk_bytes=chunk,
        serialize=True,
        numa_node=numa_node,
        chunk_alignment_bytes=chunk,
        prefault=numa_node is None,
    )
    buffer = torch.frombuffer(owner, dtype=torch.uint8)
    assert not numa_policy
    assert buffer[-1].item() == 37
    owner.discard()
    assert cuda_registration.releases == [buffer.data_ptr()]
    assert buffer[-1].item() == 0


def test_find_cuda_get_last_error_falls_back_to_versioned_cudart(monkeypatch):
    from tokenspeed.runtime.cache import host_allocation

    probed: list[str | None] = []
    sentinel = object()

    class FakeLib:
        def __init__(self, name):
            probed.append(name)
            if name != "libcudart.so.12":
                raise OSError(f"missing {name}")
            self.cudaGetLastError = sentinel

    host_allocation._find_cuda_get_last_error.cache_clear()
    monkeypatch.setattr(host_allocation.ctypes.util, "find_library", lambda _: None)
    monkeypatch.setattr(host_allocation.ctypes, "CDLL", FakeLib)
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    try:
        assert host_allocation._find_cuda_get_last_error() is sentinel
        assert probed == [None, "libcudart.so", "libcudart.so.12"]
    finally:
        host_allocation._find_cuda_get_last_error.cache_clear()


def test_numa_memory_guard_rejects_over_budget_before_prefault(
    cuda_registration, monkeypatch, tmp_path
):
    from contextlib import contextmanager

    from tokenspeed.runtime.cache import host_allocation

    node_dir = tmp_path / "node0"
    node_dir.mkdir()
    # 100 GiB total, 11.5 GiB reclaimable (8 free + 3 active file + 0.5 of 1 GiB SReclaimable).
    # Shmem is swap-backed (anon LRU) and must NOT be subtracted from Active(file).
    (node_dir / "meminfo").write_text(
        "\n".join(
            [
                "Node 0 MemTotal:       104857600 kB",
                "Node 0 MemFree:          8388608 kB",
                "Node 0 Active(file):     4194304 kB",
                "Node 0 Inactive(file):         0 kB",
                "Node 0 Dirty:            1048576 kB",
                "Node 0 Writeback:              0 kB",
                "Node 0 Shmem:            6291456 kB",
                "Node 0 Unevictable:     92274688 kB",
                "Node 0 SReclaimable:     1048576 kB",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(host_allocation, "_NUMA_MEMINFO_DIR", str(tmp_path))
    monkeypatch.setattr(host_allocation, "_cgroup_hard_memory_bytes", lambda: None)

    # 11.5 GiB available (8 + (4 - 1 dirty) + 0.5) with 4 GiB reserve -> 7 GiB fits, 8 GiB fails fast.
    host_allocation.check_host_memory_available(7 << 30, numa_node=0)
    with pytest.raises(MemoryError, match="NUMA node 0.*lower host_gb"):
        host_allocation.check_host_memory_available(8 << 30, numa_node=0)

    # Hard container cgroup cap binds tighter than NUMA node availability.
    monkeypatch.setattr(
        host_allocation,
        "_cgroup_hard_memory_bytes",
        lambda: (20 << 30, 5 << 30, "cgroup v2 /sys/fs/cgroup/test"),
    )
    # 5 GiB available with 1 GiB reserve (20 GiB // 20) -> 4 GiB fits, 5 GiB fails on cgroup.
    host_allocation.check_host_memory_available(4 << 30, numa_node=0)
    with pytest.raises(MemoryError, match="cgroup v2.*lower host_gb"):
        host_allocation.check_host_memory_available(5 << 30, numa_node=0)
    monkeypatch.setattr(host_allocation, "_cgroup_hard_memory_bytes", lambda: None)

    # Also verify allocate_registered_host_buffer fails BEFORE ctypes.memset.
    memset_called = False

    def fail_if_memset(*args, **kwargs):
        nonlocal memset_called
        memset_called = True
        raise AssertionError("memset must not run when NUMA RAM check fails")

    @contextmanager
    def noop_pages_on_node(_node):
        yield

    monkeypatch.setattr(host_allocation, "pages_on_node", noop_pages_on_node)
    monkeypatch.setattr(host_allocation.ctypes, "memset", fail_if_memset)
    monkeypatch.setattr(
        host_allocation,
        "_numa_node_memory_bytes",
        lambda _node: (100 << 30, 4 << 30),  # 4 GiB available == 4 GiB reserve
    )
    with pytest.raises(MemoryError, match="NUMA node 0"):
        host_allocation.allocate_registered_host_buffer(
            mmap.PAGESIZE,
            register_chunk_bytes=mmap.PAGESIZE,
            serialize=False,
            numa_node=0,
            chunk_alignment_bytes=mmap.PAGESIZE,
            prefault=True,
        )
    assert not memset_called


def test_embedding_l2_requires_binding_to_the_reported_node(
    cuda_registration, monkeypatch
):
    from tokenspeed_kernel import host_memory

    from tokenspeed.runtime.cache import host_allocation
    from tokenspeed.runtime.cache.l2.embedding import HostEmbeddingStorage

    monkeypatch.setattr(host_memory, "host_numa_node", lambda device_index: 0)
    monkeypatch.setattr(host_allocation, "_load_libnuma", lambda: None)
    with pytest.raises(OSError, match="NUMA node 0"):
        HostEmbeddingStorage(2 << 20, torch.device("cuda:0"))


def test_host_cache_wake_rechecks_cgroup_without_numa(cuda_registration, monkeypatch):
    from tokenspeed.runtime.cache import host_allocation

    pools = host_allocation.HostCacheSleep(numa_node=None)
    buffer = allocate_host_buffer(
        mmap.PAGESIZE,
        align=False,
        register_chunk_bytes=mmap.PAGESIZE,
        serialize=False,
        numa_node=None,
        sleep_buffers=pools,
    )
    registration = (buffer.data_ptr(), mmap.PAGESIZE)
    pools.release()
    # A colocated trainer can use the freed memory while the cache sleeps.
    with monkeypatch.context() as patch:
        patch.setattr(
            host_allocation, "_cgroup_hard_memory_bytes", lambda: (1 << 30, 0, "cgroup")
        )
        with pytest.raises(MemoryError, match="cgroup"):
            pools.restore()
    assert cuda_registration.registrations == [registration]
    pools.restore()
    assert cuda_registration.registrations == [registration, registration]
    pools.release()


def test_host_cache_sleep_rolls_back_both_pools_on_partial_restore(cuda_registration):
    from tokenspeed.runtime.cache.host_allocation import HostCacheSleep

    pools = HostCacheSleep(numa_node=None)
    l2, snapshot = [
        allocate_host_buffer(
            mmap.PAGESIZE,
            align=align,
            register_chunk_bytes=mmap.PAGESIZE,
            serialize=False,
            numa_node=None,
            sleep_buffers=pools,
        )
        for align in (True, False)
    ]
    addresses = [l2.data_ptr(), snapshot.data_ptr()]
    pools.release()
    assert cuda_registration.releases == addresses
    cuda_registration.register_status = lambda addr, size: (
        1 if addr == addresses[1] else 0
    )
    with pytest.raises(RuntimeError, match="cudaHostRegister"):
        pools.restore()
    assert cuda_registration.releases == [*addresses, addresses[0]]
    cuda_registration.register_status = lambda addr, size: 0
    pools.restore()
    assert [addr for addr, _ in cuda_registration.registrations[-2:]] == addresses
    pools.release()


def test_registered_host_buffer_release_and_restore_preserves_va_and_idempotency(
    cuda_registration,
):
    from tokenspeed.runtime.cache.host_allocation import allocate_registered_host_buffer

    owner = allocate_registered_host_buffer(
        2 * mmap.PAGESIZE,
        register_chunk_bytes=mmap.PAGESIZE,
        serialize=False,
        numa_node=None,
        chunk_alignment_bytes=mmap.PAGESIZE,
        prefault=True,
    )
    buffer = torch.frombuffer(owner, dtype=torch.uint8)
    original_ptr = buffer.data_ptr()
    buffer.fill_(41)
    assert len(cuda_registration.registrations) == 2

    # Release unpins all chunks and discards physical pages; second call is a no-op.
    assert owner.release() is True
    assert owner.release() is False
    assert len(cuda_registration.releases) == 2
    assert buffer.data_ptr() == original_ptr
    assert buffer[0].item() == 0 and buffer[-1].item() == 0

    # Restore re-faults zero pages and re-pins the exact same virtual address.
    assert owner.restore() is True
    assert owner.restore() is False
    assert len(cuda_registration.registrations) == 4
    assert [addr for addr, _ in cuda_registration.registrations[2:]] == [
        original_ptr,
        original_ptr + mmap.PAGESIZE,
    ]
    assert buffer.data_ptr() == original_ptr
    buffer[-1] = 73
    assert buffer[-1].item() == 73

    # Retired probe buffers cannot be restored after discard().
    owner.discard()
    with pytest.raises(RuntimeError, match="cannot be restored"):
        owner.restore()


def test_registered_host_buffer_restore_failure_never_madvise_pinned_pages(
    cuda_registration, monkeypatch
):
    from tokenspeed.runtime.cache.host_allocation import allocate_registered_host_buffer

    owner = allocate_registered_host_buffer(
        2 * mmap.PAGESIZE,
        register_chunk_bytes=mmap.PAGESIZE,
        serialize=False,
        numa_node=None,
        chunk_alignment_bytes=mmap.PAGESIZE,
        prefault=True,
    )
    assert owner.release() is True

    madvise_calls: list[int] = []
    orig_madvise = owner.madvise

    def record_madvise(option, *args):
        madvise_calls.append(option)
        return orig_madvise(option, *args)

    # First chunk registers, second fails non-retryably, and cleanup unregister fails too:
    # _registered remains non-empty so restore() must NOT call MADV_DONTNEED.
    calls = 0

    def fail_second_chunk(_addr, _size):
        nonlocal calls
        calls += 1
        return 0 if calls == 1 else 1

    cuda_registration.register_status = fail_second_chunk
    cuda_registration.unregister_status = 713
    monkeypatch.setattr(owner, "madvise", record_madvise)
    try:
        with pytest.raises(RuntimeError, match="cudaHostRegister failed"):
            owner.restore()
        assert owner._registered
        assert owner._state == "failed"
        assert madvise_calls == []
        with pytest.raises(RuntimeError, match="after a failure"):
            owner.restore()
    finally:
        cuda_registration.unregister_status = 0
        owner._state = "pinned"
        owner.close()


def test_batch_allocate_registered_host_buffers_rolls_back_prior_regions(
    cuda_registration, monkeypatch
):
    from tokenspeed.runtime.cache import host_allocation

    calls = 0

    def fail_on_second_region(_addr, _size):
        nonlocal calls
        calls += 1
        return 0 if calls == 1 else 1

    cuda_registration.register_status = fail_on_second_region
    monkeypatch.setattr(host_allocation, "_cgroup_hard_memory_bytes", lambda: None)
    with pytest.raises(RuntimeError, match="cudaHostRegister failed"):
        host_allocation.allocate_registered_host_buffers(
            [
                ("r0", mmap.PAGESIZE, mmap.PAGESIZE, False, mmap.PAGESIZE, None),
                ("r1", mmap.PAGESIZE, mmap.PAGESIZE, False, mmap.PAGESIZE, None),
            ],
            numa_node=None,
            device="cuda",
            prefault=True,
        )
    # First region's registration must have been cleanly unregistered during rollback,
    # while the failed second attempt was never unregistered.
    assert len(cuda_registration.registrations) == 2
    assert cuda_registration.releases == [cuda_registration.registrations[0][0]]


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or not Path("/proc/self/smaps_rollup").exists(),
    reason="requires NVIDIA CUDA and Linux smaps_rollup",
)
def test_registered_host_buffer_release_returns_physical_rss_and_re_pins():
    from tokenspeed.runtime.cache.host_allocation import allocate_registered_host_buffer

    def rss_bytes() -> int:
        for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
            if line.startswith("Rss:"):
                return int(line.split()[1]) * 1024
        raise AssertionError("Rss entry missing from /proc/self/smaps_rollup")

    size = 64 << 20
    owner = allocate_registered_host_buffer(
        size,
        register_chunk_bytes=16 << 20,
        serialize=False,
        numa_node=None,
        chunk_alignment_bytes=mmap.PAGESIZE,
        prefault=True,
    )
    tensor = torch.frombuffer(owner, dtype=torch.uint8, count=size)
    original_ptr = tensor.data_ptr()
    tensor.fill_(19)
    assert tensor.is_pinned()
    rss_live = rss_bytes()

    assert owner.release() is True
    assert not tensor.is_pinned()
    assert tensor.data_ptr() == original_ptr
    rss_released = rss_bytes()
    assert rss_live - rss_released >= (size * 3) // 4

    assert owner.restore() is True
    assert tensor.is_pinned()
    assert tensor.data_ptr() == original_ptr
    assert tensor[0].item() == 0 and tensor[-1].item() == 0
    tensor[:4096].fill_(27)
    assert torch.all(tensor[:4096].to("cuda", non_blocking=True) == 27).item()
    torch.cuda.synchronize()
    owner.discard()


def test_prefault_mapping_parallelizes_large_slices_and_propagates_errors(monkeypatch):
    import threading
    from contextlib import contextmanager

    from tokenspeed.runtime.cache import host_allocation

    page = mmap.PAGESIZE
    size = 16 * page
    backing = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    try:
        base = ctypes.addressof(ctypes.c_char.from_buffer(backing))
        seen_slices: list[tuple[int, int]] = []
        seen_nodes: list[int | None] = []
        lock = threading.Lock()
        real_memset = ctypes.memset

        @contextmanager
        def record_pages_on_node(node):
            with lock:
                seen_nodes.append(node)
            yield

        def record_memset(address, value, length):
            assert value == 0
            assert (address - base) % page == 0
            assert length % page == 0
            with lock:
                seen_slices.append((address - base, length))
            return real_memset(address, 55, length)

        monkeypatch.setattr(host_allocation, "_PREFAULT_MIN_SLICE_BYTES", 2 * page)
        monkeypatch.setattr(host_allocation, "_PREFAULT_MAX_THREADS", 4)
        monkeypatch.setattr(host_allocation.os, "cpu_count", lambda: 8)
        monkeypatch.setattr(host_allocation, "pages_on_node", record_pages_on_node)
        monkeypatch.setattr(host_allocation.ctypes, "memset", record_memset)

        host_allocation._prefault_mapping(base, size, numa_node=1)
        seen_slices.sort()
        assert len(seen_slices) == 4
        assert sum(length for _, length in seen_slices) == size
        cursor = 0
        for offset, length in seen_slices:
            assert offset == cursor
            cursor += length
        assert seen_nodes == [1, 1, 1]
        assert ctypes.string_at(base, size) == bytes([55]) * size

        def fail_on_worker(node):
            raise OSError(f"boom {node}")

        monkeypatch.setattr(host_allocation, "pages_on_node", fail_on_worker)
        with pytest.raises(OSError, match="boom 1"):
            host_allocation._prefault_mapping(base, size, numa_node=1)
    finally:
        backing.close()


def test_batch_restore_rolls_back_partially_prefaulted_region(
    cuda_registration, monkeypatch
):
    from tokenspeed.runtime.cache import host_allocation

    monkeypatch.setattr(host_allocation, "_cgroup_hard_memory_bytes", lambda: None)
    chunk = mmap.PAGESIZE
    buffers = host_allocation.allocate_registered_host_buffers(
        [
            ("r0", chunk, chunk, False, chunk, None),
            ("r1", chunk, chunk, False, chunk, None),
        ],
        numa_node=None,
        device="cuda",
        prefault=True,
    )
    try:
        for backing in buffers.values():
            assert backing.release(synchronized=True) is True

        madvise_regions: list[str] = []
        for region_id, backing in buffers.items():
            orig_madvise = backing.madvise

            def record_madvise(option, *args, _rid=region_id, _orig=orig_madvise):
                madvise_regions.append(_rid)
                return _orig(option, *args)

            monkeypatch.setattr(backing, "madvise", record_madvise)

        calls = 0

        def fail_during_second_prefault(address, size, *, numa_node):
            nonlocal calls
            calls += 1
            ctypes.memset(address, 99, size)
            if calls == 2:
                raise OSError("partial prefault failure")

        monkeypatch.setattr(
            host_allocation, "_prefault_mapping", fail_during_second_prefault
        )
        with pytest.raises(OSError, match="partial prefault failure"):
            host_allocation.restore_registered_host_buffers(
                list(buffers.items()), numa_node=None
            )
        assert madvise_regions == ["r0", "r1"]
        for backing in buffers.values():
            assert backing[0] == 0
    finally:
        for backing in buffers.values():
            backing.close()
