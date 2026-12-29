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

"""Optional pinned-allocation tuning must remain valid for the native allocator."""

import argparse
import json
import mmap
import os
import shutil
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

from tokenspeed.runtime.cache import host_allocation  # noqa: E402
from tokenspeed.runtime.utils import launcher  # noqa: E402
from tokenspeed.runtime.utils.server_args import ServerArgs  # noqa: E402

register_cuda_ci(est_time=240, suite="runtime-1gpu")

KEYS = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
SETTING = "pinned_max_round_threshold_mb:1024"
BACKGROUND = "pinned_use_background_threads:True"
ROCM_REGISTRATION = ",".join(launcher.ROCM_HOST_REGISTRATION_DEFAULT)
pytestmark = pytest.mark.skipif(
    torch.version.cuda is None and torch.version.hip is None,
    reason="Requires a CUDA or ROCm allocator",
)


# A fresh worker process reads this host's own NUMA balancing sysctl and
# transparent huge page policy.
HOST_NUMA_BALANCING = launcher.numa_balancing_enabled(launcher.NUMA_BALANCING_SYSCTL)
HOST_THP = launcher.transparent_huge_pages_enabled(launcher.THP_SYSFS_ROOT)
HOST_MADV_COLLAPSE = launcher.kernel_supports_madv_collapse(launcher.KERNEL_OSRELEASE)
HOST_GTT_FREE = launcher.gtt_free_bytes(
    launcher.DRM_CLASS_ROOT, launcher.TTM_PAGES_LIMIT
)
GIB = 1 << 30
# No rank pins a large buffer whole at startup outside the Host pools' GTT
# fit check.
NO_STARTUP_PINNING = {
    "encoder_host_cache": False,
    "encode_send_ring": False,
    "receive_pools": False,
    "kv_offload": False,
    "memory_saver": False,
    "host_pool_external_dma": False,
    "ple_offload": lambda: False,
}


def _set_numa_balancing(monkeypatch, tmp_path, mode):
    sysctl = tmp_path / "numa_balancing"
    sysctl.write_text(f"{mode}\n")
    monkeypatch.setattr(launcher, "NUMA_BALANCING_SYSCTL", str(sysctl))


def _set_kernel_release(monkeypatch, tmp_path, release):
    osrelease = tmp_path / "osrelease"
    osrelease.write_text(f"{release}\n")
    monkeypatch.setattr(launcher, "KERNEL_OSRELEASE", str(osrelease))


def _write_gtt(root, cards, pages_limit=None):
    """A sysfs tree: ``root/drm/card<i>/device`` per ``(total, used)`` card and
    ttm's ``pages_limit`` (in pages) when given."""
    drm = root / "drm"
    for index, (total, used) in enumerate(cards):
        device = drm / f"card{index}" / "device"
        device.mkdir(parents=True)
        (device / "mem_info_gtt_total").write_text(f"{total}\n")
        (device / "mem_info_gtt_used").write_text(f"{used}\n")
    # A connector, which has no GTT pool of its own.
    (drm / "card0-DP-1").mkdir(parents=True, exist_ok=True)
    limit = root / "pages_limit"
    if pages_limit is not None:
        limit.write_text(f"{pages_limit}\n")
    return drm, limit


def _set_gtt(monkeypatch, tmp_path, cards, pages_limit=None):
    root = tmp_path / "gtt"
    # Replace the tree the autouse fixture wrote, cards included.
    if root.exists():
        shutil.rmtree(root)
    root.mkdir()
    drm, limit = _write_gtt(root, cards, pages_limit)
    monkeypatch.setattr(launcher, "DRM_CLASS_ROOT", drm)
    monkeypatch.setattr(launcher, "TTM_PAGES_LIMIT", limit)


def _set_thp(monkeypatch, tmp_path, global_mode, per_size=None, pmd_bytes=2 << 20):
    root = tmp_path / "transparent_hugepage"
    root.mkdir(exist_ok=True)
    (root / "hpage_pmd_size").write_text(f"{pmd_bytes}\n")
    (root / "enabled").write_text(f"{global_mode}\n")
    if per_size is not None:
        size = root / f"hugepages-{pmd_bytes // 1024}kB"
        size.mkdir(exist_ok=True)
        (size / "enabled").write_text(f"{per_size}\n")
    monkeypatch.setattr(launcher, "THP_SYSFS_ROOT", root)


# Registration on ROCm also needs glibc's huge-page tunable; read this host's.
GLIBC_HUGETLB = launcher.glibc_supports_hugetlb_tunable(
    os.confstr("CS_GNU_LIBC_VERSION") or ""
)


@pytest.fixture(autouse=True)
def allocator_environment(monkeypatch, tmp_path):
    for key in (*KEYS, launcher.ROCM_GTT_HOST_MEMORY[0], "GLIBC_TUNABLES"):
        monkeypatch.delenv(key, raising=False)
    # In-process calls see NUMA balancing off, transparent huge pages on for
    # madvised memory, a kernel with MADV_COLLAPSE and a GTT pool with room
    # unless a test sets otherwise.
    _set_numa_balancing(monkeypatch, tmp_path, 0)
    _set_thp(monkeypatch, tmp_path, "always [madvise] never")
    _set_kernel_release(monkeypatch, tmp_path, "6.8.0-60-generic")
    _set_gtt(monkeypatch, tmp_path, [(1024 * GIB, GIB)] * 2)


def _native_supports(setting):
    # Read actual parser support independently of the launcher's defaults.
    # Isolate its mutable settings and keep the probe independent of GPU access.
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
    )
    for key in KEYS:
        env.pop(key, None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import torch; torch.cuda.memory._set_allocator_settings({setting!r})",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    name = setting.split(":", 1)[0]
    if result.returncode:
        assert (
            f"Unrecognized CachingAllocator option: {name}" in result.stderr
            or f"Unrecognized key '{name}'" in result.stderr
        ), (result.stdout + result.stderr)
    return result.returncode == 0


@pytest.fixture(scope="module")
def native_supports_threshold():
    return _native_supports(SETTING)


@pytest.fixture(scope="module")
def background_suffix():
    """What the launcher appends for the helper-thread setting, if supported."""
    return f",{BACKGROUND}" if _native_supports(BACKGROUND) else ""


@pytest.fixture(scope="module")
def native_registration():
    """Whether the native allocator parses ROCm's registration switch."""
    return _native_supports(launcher.ROCM_HOST_REGISTRATION_DEFAULT[0])


@pytest.fixture(scope="module")
def rocm_defaults(native_registration):
    """Whether this build gets the launcher's ROCm page-locking defaults."""
    return bool(torch.version.hip and GLIBC_HUGETLB and native_registration)


@pytest.fixture(scope="module")
def rocm_suffix(rocm_defaults):
    """What the launcher appends on ROCm to register every buffer in parallel."""
    return f",{ROCM_REGISTRATION}" if rocm_defaults else ""


def _assert_gtt_when_fits(pinning, rocm_defaults):
    # GTT for every pinned block, glibc huge pages for the pools the ranks may
    # register, and the choice between them left to the ranks.
    name, value = launcher.ROCM_GTT_HOST_MEMORY
    if rocm_defaults:
        assert pinning is launcher.HostPoolPinning.GTT_WHEN_FITS
        assert os.environ[name] == value
        assert "glibc.malloc.hugetlb=1" in os.environ["GLIBC_TUNABLES"]
    else:
        assert pinning is launcher.HostPoolPinning.ALLOCATOR
        assert name not in os.environ


def _assert_allocator_kept(pinning):
    assert pinning is launcher.HostPoolPinning.ALLOCATOR
    assert launcher.ROCM_GTT_HOST_MEMORY[0] not in os.environ
    assert "GLIBC_TUNABLES" not in os.environ


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("config", ["", "max_split_size_mb:64,"])
def test_preserves_existing_options(
    monkeypatch,
    native_supports_threshold,
    background_suffix,
    rocm_defaults,
    key,
    config,
):
    monkeypatch.setenv(key, config)
    pinning = launcher.set_pinned_allocator_default(
        "auto", **NO_STARTUP_PINNING, node_headroom_bytes=0
    )
    _assert_gtt_when_fits(pinning, rocm_defaults)
    added = (f",{SETTING}" if native_supports_threshold else "") + background_suffix
    existing = config.rstrip(",")
    expected = f"{existing}{added}" if existing else added.lstrip(",")
    assert os.environ[key] == (expected if added else config)
    assert all(other not in os.environ for other in KEYS if other != key)


def test_no_existing_variable(
    native_supports_threshold, background_suffix, rocm_defaults
):
    pinning = launcher.set_pinned_allocator_default(
        "auto", **NO_STARTUP_PINNING, node_headroom_bytes=0
    )
    _assert_gtt_when_fits(pinning, rocm_defaults)
    added = (f",{SETTING}" if native_supports_threshold else "") + background_suffix
    assert os.environ.get("PYTORCH_ALLOC_CONF") == (added.lstrip(",") or None)
    assert all(key not in os.environ for key in KEYS[:2])


def test_explicit_settings_and_variable_precedence(monkeypatch, background_suffix):
    monkeypatch.setenv(KEYS[0], "pinned_max_round_threshold_mb:256")
    monkeypatch.setenv(KEYS[1], "max_split_size_mb:64")
    monkeypatch.setenv(KEYS[2], "max_split_size_mb:128")
    before = {key: os.environ[key] for key in KEYS}
    launcher.set_pinned_allocator_default(
        "auto", **NO_STARTUP_PINNING, node_headroom_bytes=0
    )
    before[KEYS[0]] += background_suffix
    assert {key: os.environ[key] for key in KEYS} == before

    monkeypatch.setenv(
        KEYS[0],
        "pinned_max_round_threshold_mb:256,pinned_use_background_threads:False",
    )
    launcher.set_pinned_allocator_default(
        "auto", **NO_STARTUP_PINNING, node_headroom_bytes=0
    )
    assert os.environ[KEYS[0]] == (
        "pinned_max_round_threshold_mb:256,pinned_use_background_threads:False"
    )


@pytest.mark.parametrize(
    "registration",
    [
        "pinned_use_cuda_host_register:False",
        "pinned_use_hip_host_register:False",
        "pinned_num_register_threads:1",
    ],
)
def test_explicit_registration_choice_is_kept(
    monkeypatch, native_supports_threshold, background_suffix, registration
):
    # Any registration option, in either spelling, is the user's choice; ROCm
    # then adds no registration default of its own.
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", registration)
    _assert_allocator_kept(
        launcher.set_pinned_allocator_default(
            "auto", **NO_STARTUP_PINNING, node_headroom_bytes=0
        )
    )
    added = (f",{SETTING}" if native_supports_threshold else "") + background_suffix
    assert os.environ["PYTORCH_ALLOC_CONF"] == f"{registration}{added}"


@pytest.mark.parametrize("mode", [1, 2])
def test_numa_balancing_keeps_rocm_default_allocation(
    monkeypatch, tmp_path, native_supports_threshold, background_suffix, mode
):
    # NUMA balancing migrates registered (private anonymous) pinned pages, and
    # each migration suspends the process's GPU queues, so ROCm keeps
    # hipHostMalloc. Both balancing modes migrate pages.
    _set_numa_balancing(monkeypatch, tmp_path, mode)
    _assert_allocator_kept(
        launcher.set_pinned_allocator_default(
            "auto", **NO_STARTUP_PINNING, node_headroom_bytes=0
        )
    )
    added = (f",{SETTING}" if native_supports_threshold else "") + background_suffix
    assert os.environ.get("PYTORCH_ALLOC_CONF") == (added.lstrip(",") or None)


class _Libnuma:
    """A libnuma whose memory-policy calls return ``result``."""

    def __init__(self, result):
        self.result = result

    def get_mempolicy(self, *args):
        return self.result


@pytest.mark.parametrize(
    "hip, mode, numa, warns",
    [
        ("7.2", 1, _Libnuma(-1), True),
        ("7.2", 2, _Libnuma(-1), True),
        ("7.2", 0, _Libnuma(-1), False),
        ("7.2", 1, _Libnuma(0), False),
        ("7.2", 1, None, False),
        (None, 1, _Libnuma(-1), False),
    ],
    ids=["denied", "tiering", "balancing-off", "permitted", "no-libnuma", "cuda"],
)
def test_numa_balancing_warns_when_memory_policies_are_denied(
    monkeypatch, tmp_path, caplog, hip, mode, numa, warns
):
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(host_allocation, "_load_libnuma", lambda: numa)
    _set_numa_balancing(monkeypatch, tmp_path, mode)
    with caplog.at_level("WARNING", logger=launcher.__name__):
        launcher.warn_rocm_numa_balancing()
    assert ("--cap-add SYS_NICE" in caplog.text) is warns


@pytest.mark.parametrize("value, warns", [("0", False), ("1", True)])
def test_gtt_host_memory_needs_no_numa_balancing_warning(
    monkeypatch, tmp_path, caplog, value, warns
):
    monkeypatch.setattr(torch.version, "hip", "7.2")
    monkeypatch.setattr(host_allocation, "_load_libnuma", lambda: _Libnuma(-1))
    _set_numa_balancing(monkeypatch, tmp_path, 1)
    monkeypatch.setenv(launcher.ROCM_GTT_HOST_MEMORY[0], value)
    with caplog.at_level("WARNING", logger=launcher.__name__):
        launcher.warn_rocm_numa_balancing()
    assert ("--cap-add SYS_NICE" in caplog.text) is warns


@pytest.mark.parametrize("value, registers", [("0", False), ("1", True)])
def test_explicit_gtt_choice_is_kept(
    monkeypatch,
    native_supports_threshold,
    background_suffix,
    rocm_suffix,
    value,
    registers,
):
    # An explicit HSA_USERPTR_FOR_PAGED_MEM=0 asks hipHostMalloc for GTT
    # memory, pools included; any other value keeps registering every buffer.
    # Neither leaves the ranks a choice.
    name, _ = launcher.ROCM_GTT_HOST_MEMORY
    monkeypatch.setenv(name, value)
    pinning = launcher.set_pinned_allocator_default(
        "auto", **NO_STARTUP_PINNING, node_headroom_bytes=0
    )
    assert pinning is launcher.HostPoolPinning.ALLOCATOR
    assert os.environ[name] == value
    added = (f",{SETTING}" if native_supports_threshold else "") + background_suffix
    if registers:
        added += rocm_suffix
    assert os.environ.get("PYTORCH_ALLOC_CONF") == (added.lstrip(",") or None)
    assert ("GLIBC_TUNABLES" in os.environ) == bool(registers and rocm_suffix)


@pytest.mark.parametrize(
    "cards, pages_limit",
    [([], None), ([(64 * GIB, 64 * GIB)] * 2, None), ([(64 * GIB, 0)], 0)],
    ids=["no-gtt-pool", "gtt-pool-full", "ttm-limit-zero"],
)
def test_rocm_default_registers_without_gtt_room(
    monkeypatch,
    tmp_path,
    native_supports_threshold,
    background_suffix,
    rocm_suffix,
    cards,
    pages_limit,
):
    # With no GTT pool to take, or none with room, every buffer is registered
    # in parallel on huge pages, as before the GTT default.
    _set_gtt(monkeypatch, tmp_path, cards, pages_limit)
    pinning = launcher.set_pinned_allocator_default(
        "auto", **NO_STARTUP_PINNING, node_headroom_bytes=0
    )
    assert pinning is launcher.HostPoolPinning.ALLOCATOR
    assert launcher.ROCM_GTT_HOST_MEMORY[0] not in os.environ
    added = (
        (f",{SETTING}" if native_supports_threshold else "")
        + background_suffix
        + rocm_suffix
    )
    assert os.environ.get("PYTORCH_ALLOC_CONF") == (added.lstrip(",") or None)
    assert ("GLIBC_TUNABLES" in os.environ) == bool(rocm_suffix)


def test_rocm_default_backs_malloc_with_huge_pages(monkeypatch, rocm_defaults):
    # The pools the ranks may register come from malloc; glibc must map them
    # with huge pages, which compaction does not move. Other tunables are kept.
    if not rocm_defaults:
        pytest.skip("Requires ROCm registration with glibc huge-page support")
    launcher.set_pinned_allocator_default(
        "auto", **NO_STARTUP_PINNING, node_headroom_bytes=0
    )
    assert os.environ["GLIBC_TUNABLES"] == "glibc.malloc.hugetlb=1"
    monkeypatch.setenv("GLIBC_TUNABLES", "glibc.malloc.arena_max=4")
    monkeypatch.delenv(launcher.ROCM_GTT_HOST_MEMORY[0])
    pinning = launcher.set_pinned_allocator_default(
        "auto", **NO_STARTUP_PINNING, node_headroom_bytes=0
    )
    assert pinning is launcher.HostPoolPinning.GTT_WHEN_FITS
    assert os.environ["GLIBC_TUNABLES"] == (
        "glibc.malloc.arena_max=4:glibc.malloc.hugetlb=1"
    )
    assert ROCM_REGISTRATION not in os.environ.get("PYTORCH_ALLOC_CONF", "")


@pytest.mark.parametrize("hugetlb, gtt", [("0", False), ("1", True), ("2", True)])
def test_rocm_default_keeps_explicit_glibc_hugetlb(
    monkeypatch,
    native_supports_threshold,
    background_suffix,
    rocm_defaults,
    hugetlb,
    gtt,
):
    # The user's glibc.malloc.hugetlb is kept; 0 keeps 4 KiB pages, which
    # compaction moves, so ROCm then keeps hipHostMalloc of paged memory.
    tunables = f"glibc.malloc.hugetlb={hugetlb}:glibc.malloc.arena_max=4"
    monkeypatch.setenv("GLIBC_TUNABLES", tunables)
    pinning = launcher.set_pinned_allocator_default(
        "auto", **NO_STARTUP_PINNING, node_headroom_bytes=0
    )
    added = (f",{SETTING}" if native_supports_threshold else "") + background_suffix
    assert os.environ.get("PYTORCH_ALLOC_CONF") == (added.lstrip(",") or None)
    assert os.environ["GLIBC_TUNABLES"] == tunables
    expected = gtt and rocm_defaults
    assert (pinning is launcher.HostPoolPinning.GTT_WHEN_FITS) is expected
    assert (launcher.ROCM_GTT_HOST_MEMORY[0] in os.environ) is expected


@pytest.mark.parametrize(
    "global_mode, per_size, gtt",
    [
        ("always madvise [never]", None, False),
        ("always madvise [never]", "always inherit [madvise] never", True),
        ("[always] madvise never", "always [inherit] madvise never", True),
        ("[always] madvise never", "always inherit madvise [never]", False),
    ],
)
def test_rocm_default_needs_transparent_huge_pages(
    monkeypatch,
    tmp_path,
    native_supports_threshold,
    background_suffix,
    rocm_defaults,
    global_mode,
    per_size,
    gtt,
):
    # Without huge pages for the PMD size, pools the ranks registered would
    # keep 4 KiB pages, so ROCm keeps hipHostMalloc of paged memory. The
    # per-size policy overrides the global.
    _set_thp(monkeypatch, tmp_path, global_mode, per_size)
    pinning = launcher.set_pinned_allocator_default(
        "auto", **NO_STARTUP_PINNING, node_headroom_bytes=0
    )
    added = (f",{SETTING}" if native_supports_threshold else "") + background_suffix
    assert os.environ.get("PYTORCH_ALLOC_CONF") == (added.lstrip(",") or None)
    if gtt:
        _assert_gtt_when_fits(pinning, rocm_defaults)
    else:
        _assert_allocator_kept(pinning)


@pytest.mark.parametrize("release, gtt", [("6.1.0", True), ("5.15.0-91", False)])
def test_rocm_default_needs_madv_collapse(
    monkeypatch,
    tmp_path,
    native_supports_threshold,
    background_suffix,
    rocm_defaults,
    release,
    gtt,
):
    # A kernel before Linux 6.1 cannot collapse the 4 KiB pages glibc leaves
    # in registered buffers, so ROCm keeps hipHostMalloc of paged memory.
    _set_kernel_release(monkeypatch, tmp_path, release)
    pinning = launcher.set_pinned_allocator_default(
        "auto", **NO_STARTUP_PINNING, node_headroom_bytes=0
    )
    added = (f",{SETTING}" if native_supports_threshold else "") + background_suffix
    assert os.environ.get("PYTORCH_ALLOC_CONF") == (added.lstrip(",") or None)
    if gtt:
        _assert_gtt_when_fits(pinning, rocm_defaults)
    else:
        _assert_allocator_kept(pinning)


GTT_VARIABLE = launcher.ROCM_GTT_HOST_MEMORY[0]
HUGE_PAGE_TUNABLE = "glibc.malloc.hugetlb=1"
REGISTER_SWITCH, REGISTER_THREADS = launcher.ROCM_HOST_REGISTRATION_DEFAULT
KEEP = launcher.RocmPinnedHost(launcher.HostPoolPinning.ALLOCATOR, (), None, gtt=False)
GTT_ONLY = launcher.RocmPinnedHost(launcher.HostPoolPinning.GTT, (), None, gtt=True)


def _resolve(
    choice,
    config="",
    environ=None,
    encoder_host_cache=False,
    encode_send_ring=False,
    receive_pools=False,
    kv_offload=False,
    memory_saver=False,
    host_pool_external_dma=False,
    ple_offload=False,
    node_headroom_bytes=0,
):
    return launcher.resolve_rocm_pinned_host(
        choice,
        config=config,
        environ=environ or {},
        encoder_host_cache=encoder_host_cache,
        encode_send_ring=encode_send_ring,
        receive_pools=receive_pools,
        kv_offload=kv_offload,
        memory_saver=memory_saver,
        host_pool_external_dma=host_pool_external_dma,
        ple_offload=lambda: ple_offload,
        node_headroom_bytes=node_headroom_bytes,
    )


def _registered(options, tunables=HUGE_PAGE_TUNABLE):
    """Every buffer registered with ``options`` added, on glibc huge pages
    where this host's glibc has the tunable."""
    return launcher.RocmPinnedHost(
        launcher.HostPoolPinning.ALLOCATOR,
        tuple(options),
        tunables if GLIBC_HUGETLB else None,
        gtt=False,
    )


GTT_WHEN_FITS = launcher.RocmPinnedHost(
    launcher.HostPoolPinning.GTT_WHEN_FITS, (), HUGE_PAGE_TUNABLE, gtt=True
)


@pytest.mark.parametrize(
    "environ, config, expected",
    [
        ({}, "", GTT_WHEN_FITS),
        ({}, "max_split_size_mb:64,backend:native", GTT_WHEN_FITS),
        # The ranks' registration scope needs the native allocator's settings,
        # so another backend keeps the earlier registration default.
        ({}, "backend:hipMallocAsync", "registered"),
        ({}, "backend:hipMallocAsync,backend:native", GTT_WHEN_FITS),
        # An explicit variable is the user's choice of hipHostMalloc: 0 takes
        # GTT memory for every block, pools included, and any other value
        # registers every buffer.
        ({GTT_VARIABLE: "0"}, "", KEEP),
        ({GTT_VARIABLE: "1"}, "", "registered"),
        # So is any registration option.
        ({}, "pinned_use_hip_host_register:True", KEEP),
        ({}, "pinned_use_cuda_host_register:False", KEEP),
        ({}, "pinned_num_register_threads:8", KEEP),
        ({"GLIBC_TUNABLES": "glibc.malloc.hugetlb=0"}, "", KEEP),
    ],
    ids=[
        "nothing-set",
        "native-backend",
        "async-backend",
        "native-backend-last",
        "gtt-variable",
        "paged-variable",
        "switch-on",
        "switch-off",
        "threads",
        "no-huge-pages",
    ],
)
def test_auto_decision_table(native_registration, environ, config, expected):
    if expected == "registered":
        expected = _registered(launcher.ROCM_HOST_REGISTRATION_DEFAULT)
    if not (native_registration and GLIBC_HUGETLB):
        # Without registration or huge pages for it, auto keeps the allocator.
        expected = KEEP
    assert _resolve("auto", config, environ) == expected


RESERVE = "pinned_reserve_segment_size_mb"


@pytest.mark.parametrize(
    "config, startup, expected",
    [
        ("", {}, GTT_WHEN_FITS),
        # The Host pools' fit check counts none of an encode rank's Host
        # embedding cache or HTTP RVQ send ring, a receiving rank's HTTP RVQ
        # receive pools, KV offloading's Host regions, the memory saver's
        # Host backups, offloaded PLE tables or a pinned reserve segment, all
        # pinned whole, so each keeps the earlier registration default.
        ("", {"encoder_host_cache": True}, "registered"),
        ("", {"encode_send_ring": True}, "registered"),
        ("", {"receive_pools": True}, "registered"),
        ("", {"kv_offload": True}, "registered"),
        ("", {"memory_saver": True}, "registered"),
        # A NIC or a disk that reads and writes the Host pools directly needs
        # pages the kernel can pin, which GTT pages are not.
        ("", {"host_pool_external_dma": True}, "registered"),
        ("", {"ple_offload": True}, "registered"),
        (f"{RESERVE}:4096", {}, "registered"),
        (f"max_split_size_mb:64,{RESERVE}:16", {}, "registered"),
        (f"{RESERVE}:0", {}, GTT_WHEN_FITS),
        (f"{RESERVE}:4096,{RESERVE}:0", {}, GTT_WHEN_FITS),
        (f"{RESERVE}:0", {"encoder_host_cache": True}, "registered"),
    ],
    ids=[
        "none",
        "encoder-host-cache",
        "encode-send-ring",
        "receive-pools",
        "kv-offload",
        "memory-saver",
        "host-pool-external-dma",
        "ple-offload",
        "reserve-segment",
        "reserve-segment-among-others",
        "reserve-segment-zero",
        "reserve-segment-zero-last",
        "encoder-host-cache-without-reserve",
    ],
)
def test_auto_registers_with_startup_pinning_outside_the_fit_check(
    native_registration, config, startup, expected
):
    if expected == "registered":
        expected = _registered(launcher.ROCM_HOST_REGISTRATION_DEFAULT)
    if not (native_registration and GLIBC_HUGETLB):
        expected = KEEP
    assert _resolve("auto", config, **startup) == expected


@pytest.mark.parametrize(
    "node_headroom_bytes, expected",
    [(0, GTT_WHEN_FITS), (64 * GIB, GTT_WHEN_FITS), (64 * GIB + 1, "registered")],
    ids=["no-headroom", "headroom-fills-gtt", "headroom-exceeds-gtt"],
)
def test_auto_needs_gtt_room_for_the_node_headroom(
    monkeypatch, tmp_path, native_registration, node_headroom_bytes, expected
):
    # Pinned blocks outside the Host pools come from the GTT pool unchecked,
    # so auto takes it only when it holds the node's ranks' headroom.
    _set_gtt(monkeypatch, tmp_path, [(64 * GIB, 0)])
    if expected == "registered":
        expected = _registered(launcher.ROCM_HOST_REGISTRATION_DEFAULT)
    if not (native_registration and GLIBC_HUGETLB):
        expected = KEEP
    assert _resolve("auto", node_headroom_bytes=node_headroom_bytes) == expected


def _unreadable_model_config():
    raise OSError("cannot read the model's config")


@pytest.mark.parametrize(
    "hip, choice, cards, startup",
    [
        (None, "auto", [(64 * GIB, 0)], {}),
        ("7.2", "gtt", [(64 * GIB, 0)], {}),
        ("7.2", "auto", [(64 * GIB, 64 * GIB)], {}),
        ("7.2", "auto", [(64 * GIB, 0)], {"encode_send_ring": True}),
        ("7.2", "auto", [(64 * GIB, 0)], {"receive_pools": True}),
        ("7.2", "auto", [(64 * GIB, 0)], {"kv_offload": True}),
        ("7.2", "auto", [(64 * GIB, 0)], {"memory_saver": True}),
        ("7.2", "auto", [(64 * GIB, 0)], {"host_pool_external_dma": True}),
    ],
    ids=[
        "nvidia",
        "gtt",
        "auto-without-gtt-room",
        "auto-with-send-ring",
        "auto-with-receive-pools",
        "auto-with-kv-offload",
        "auto-with-memory-saver",
        "auto-with-host-pool-external-dma",
    ],
)
def test_model_config_is_read_only_where_it_decides(
    monkeypatch, tmp_path, hip, choice, cards, startup
):
    # Reading it loads the checkpoint's metadata, so a launch that something
    # else decides starts without it.
    monkeypatch.setattr(torch.version, "hip", hip)
    _set_gtt(monkeypatch, tmp_path, cards)
    launcher.set_pinned_allocator_default(
        choice,
        **{**NO_STARTUP_PINNING, **startup, "ple_offload": _unreadable_model_config},
        node_headroom_bytes=0,
    )


def test_gtt_takes_startup_pinning_outside_the_fit_check_too():
    # An explicit gtt is the user's choice for every pinned block.
    assert (
        _resolve(
            "gtt",
            f"{RESERVE}:4096",
            encoder_host_cache=True,
            encode_send_ring=True,
            receive_pools=True,
            kv_offload=True,
            memory_saver=True,
            host_pool_external_dma=True,
            ple_offload=True,
            node_headroom_bytes=1 << 62,
        )
        == GTT_ONLY
    )


def test_auto_registers_without_gtt_room(monkeypatch, tmp_path, native_registration):
    _set_gtt(monkeypatch, tmp_path, [(64 * GIB, 64 * GIB)])
    expected = (
        _registered(launcher.ROCM_HOST_REGISTRATION_DEFAULT)
        if native_registration and GLIBC_HUGETLB
        else KEEP
    )
    assert _resolve("auto") == expected


@pytest.mark.parametrize(
    "environ, config",
    [
        ({}, ""),
        ({GTT_VARIABLE: "0"}, ""),
        # Registration options that register nothing are no conflict, and
        # neither are glibc tunables, which GTT memory does not read.
        ({}, "pinned_use_hip_host_register:False"),
        ({}, "pinned_use_cuda_host_register:False,pinned_num_register_threads:8"),
        ({}, "pinned_use_hip_host_register:True,pinned_use_hip_host_register:False"),
        ({"GLIBC_TUNABLES": "glibc.malloc.hugetlb=0"}, ""),
    ],
)
def test_gtt_takes_every_block_from_the_gtt_pool(environ, config):
    assert _resolve("gtt", config, environ) == GTT_ONLY


def test_gtt_ignores_what_moves_registered_pages(monkeypatch, tmp_path):
    # The kernel never moves GTT pages, so NUMA balancing, missing huge pages
    # and an old kernel do not matter.
    _set_numa_balancing(monkeypatch, tmp_path, 1)
    _set_thp(monkeypatch, tmp_path, "always madvise [never]")
    _set_kernel_release(monkeypatch, tmp_path, "5.15.0-91")
    assert _resolve("gtt") == GTT_ONLY


@pytest.mark.parametrize(
    "environ, config, match",
    [
        ({GTT_VARIABLE: "1"}, "", f"which {GTT_VARIABLE}=1 turns off"),
        ({}, "pinned_use_hip_host_register:True", "registers pinned memory"),
        (
            {},
            "pinned_use_cuda_host_register:True,pinned_num_register_threads:8",
            "registers pinned memory",
        ),
        (
            {},
            "pinned_use_hip_host_register:False,pinned_use_hip_host_register:True",
            "registers pinned memory",
        ),
    ],
)
def test_gtt_refuses_conflicting_explicit_settings(environ, config, match):
    with pytest.raises(ValueError, match=match):
        _resolve("gtt", config, environ)


@pytest.mark.parametrize("cards", [[], [(0, 0)]], ids=["no-amdgpu", "no-gtt-files"])
def test_gtt_needs_a_gtt_pool(monkeypatch, tmp_path, cards):
    _set_gtt(monkeypatch, tmp_path, cards)
    if cards:
        for name in ("mem_info_gtt_total", "mem_info_gtt_used"):
            (launcher.DRM_CLASS_ROOT / "card0" / "device" / name).unlink()
    with pytest.raises(ValueError, match="reports a readable GTT pool"):
        _resolve("gtt")


@pytest.mark.parametrize(
    "environ, config, options",
    [
        ({}, "", (REGISTER_SWITCH, REGISTER_THREADS)),
        # Registration ignores the variable unless it asks for GTT memory.
        ({GTT_VARIABLE: "1"}, "", (REGISTER_SWITCH, REGISTER_THREADS)),
        # The user's own switch and thread count are kept.
        ({}, "pinned_num_register_threads:8", (REGISTER_SWITCH,)),
        ({}, "pinned_use_cuda_host_register:True", (REGISTER_THREADS,)),
        (
            {},
            "pinned_use_hip_host_register:True,pinned_num_register_threads:8",
            (),
        ),
    ],
)
def test_register_keeps_explicit_registration_options(
    native_registration, environ, config, options
):
    if not native_registration:
        with pytest.raises(ValueError, match=f"parses {REGISTER_SWITCH}"):
            _resolve("register", config, environ)
        return
    assert _resolve("register", config, environ) == _registered(options)


@pytest.mark.parametrize(
    "tunables, expected",
    [
        ("glibc.malloc.arena_max=4", f"glibc.malloc.arena_max=4:{HUGE_PAGE_TUNABLE}"),
        ("glibc.malloc.hugetlb=2", "glibc.malloc.hugetlb=2"),
        # The user's 4 KiB pages are kept by leaving the variable alone.
        ("glibc.malloc.hugetlb=0", None),
    ],
)
def test_register_keeps_explicit_glibc_tunables(
    native_registration, tunables, expected
):
    if not native_registration:
        pytest.skip("Requires the native registration switch")
    assert _resolve("register", environ={"GLIBC_TUNABLES": tunables}) == _registered(
        (REGISTER_SWITCH, REGISTER_THREADS), expected
    )


def test_register_registers_where_auto_would_not(
    monkeypatch, tmp_path, native_registration
):
    # An explicit register is honored where NUMA balancing or an old kernel
    # keep auto off registration; huge pages are added only where THP allows.
    if not native_registration:
        pytest.skip("Requires the native registration switch")
    _set_numa_balancing(monkeypatch, tmp_path, 1)
    _set_kernel_release(monkeypatch, tmp_path, "5.15.0-91")
    assert _resolve("auto") == KEEP
    assert _resolve("register") == _registered((REGISTER_SWITCH, REGISTER_THREADS))
    _set_thp(monkeypatch, tmp_path, "always madvise [never]")
    assert _resolve("register") == _registered(
        (REGISTER_SWITCH, REGISTER_THREADS), None
    )


@pytest.mark.parametrize(
    "environ, config, match",
    [
        ({GTT_VARIABLE: "0"}, "", f"{GTT_VARIABLE}=0 asks for GTT memory"),
        ({}, "pinned_use_hip_host_register:False", "turns it off"),
        (
            {},
            "pinned_num_register_threads:8,pinned_use_cuda_host_register:False",
            "turns it off",
        ),
    ],
)
def test_register_refuses_conflicting_explicit_settings(environ, config, match):
    with pytest.raises(ValueError, match=match):
        _resolve("register", config, environ)


def test_register_is_what_auto_registered_before_gtt(
    monkeypatch, tmp_path, native_registration
):
    # Where the earlier registration default applied and no GTT pool has
    # room, auto still registers; register gives exactly that on any host.
    if not (native_registration and GLIBC_HUGETLB):
        pytest.skip("Requires the registration default")
    _set_gtt(monkeypatch, tmp_path, [])
    assert _resolve("register") == _resolve("auto")


def test_unknown_choice_is_refused():
    with pytest.raises(ValueError, match="must be one of"):
        _resolve("hipHostMalloc")


def _rocm_launcher_environment():
    return {key: os.environ.get(key) for key in (*KEYS, GTT_VARIABLE, "GLIBC_TUNABLES")}


def test_set_gtt_applies_to_the_workers(
    monkeypatch, native_supports_threshold, background_suffix
):
    monkeypatch.setattr(torch.version, "hip", "7.2")
    pinning = launcher.set_pinned_allocator_default(
        "gtt", **NO_STARTUP_PINNING, node_headroom_bytes=0
    )
    assert pinning is launcher.HostPoolPinning.GTT
    added = (f",{SETTING}" if native_supports_threshold else "") + background_suffix
    assert _rocm_launcher_environment() == {
        "PYTORCH_CUDA_ALLOC_CONF": None,
        "PYTORCH_HIP_ALLOC_CONF": None,
        "PYTORCH_ALLOC_CONF": added.lstrip(",") or None,
        GTT_VARIABLE: "0",
        "GLIBC_TUNABLES": None,
    }


def test_set_register_matches_auto_without_gtt_room(
    monkeypatch, tmp_path, rocm_defaults
):
    # The workers' environment under register is the one auto leaves where
    # it registers: the earlier registration default.
    if not rocm_defaults:
        pytest.skip("Requires ROCm registration with glibc huge-page support")
    assert launcher.set_pinned_allocator_default(
        "register", **NO_STARTUP_PINNING, node_headroom_bytes=0
    ) is (launcher.HostPoolPinning.ALLOCATOR)
    registered = _rocm_launcher_environment()
    assert ROCM_REGISTRATION in registered["PYTORCH_ALLOC_CONF"]
    assert registered[GTT_VARIABLE] is None
    for key in ("PYTORCH_ALLOC_CONF", "GLIBC_TUNABLES"):
        monkeypatch.delenv(key)
    _set_gtt(monkeypatch, tmp_path, [])
    launcher.set_pinned_allocator_default(
        "auto", **NO_STARTUP_PINNING, node_headroom_bytes=0
    )
    assert _rocm_launcher_environment() == registered


def test_set_register_warns_with_numa_balancing(
    monkeypatch, tmp_path, caplog, rocm_defaults
):
    if not rocm_defaults:
        pytest.skip("Requires ROCm registration with glibc huge-page support")
    _set_numa_balancing(monkeypatch, tmp_path, 1)
    with caplog.at_level("WARNING", logger=launcher.__name__):
        launcher.set_pinned_allocator_default(
            "register",
            **NO_STARTUP_PINNING,
            node_headroom_bytes=0,
        )
    assert ROCM_REGISTRATION in os.environ["PYTORCH_ALLOC_CONF"]
    assert "NUMA balancing on" in caplog.text


@pytest.mark.parametrize(
    "choice, environ, config",
    [
        ("gtt", {GTT_VARIABLE: "1"}, ""),
        ("gtt", {}, "pinned_use_hip_host_register:True"),
        ("register", {GTT_VARIABLE: "0"}, ""),
        ("register", {}, "pinned_use_hip_host_register:False"),
    ],
)
def test_conflicts_fail_before_changing_the_environment(
    monkeypatch, choice, environ, config
):
    monkeypatch.setattr(torch.version, "hip", "7.2")
    for key, value in environ.items():
        monkeypatch.setenv(key, value)
    if config:
        monkeypatch.setenv("PYTORCH_HIP_ALLOC_CONF", config)
    before = _rocm_launcher_environment()
    with pytest.raises(ValueError, match=f"--host-pinned-memory {choice}"):
        launcher.set_pinned_allocator_default(
            choice, **NO_STARTUP_PINNING, node_headroom_bytes=0
        )
    assert _rocm_launcher_environment() == before


@pytest.mark.parametrize("choice", ["gtt", "register"])
def test_nvidia_takes_only_auto(monkeypatch, choice):
    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(ValueError, match="chooses how ROCm page-locks"):
        launcher.set_pinned_allocator_default(
            choice, **NO_STARTUP_PINNING, node_headroom_bytes=0
        )


def test_server_option_defaults_to_auto():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    assert parser.parse_args([]).host_pinned_memory == "auto"
    args = parser.parse_args(["--host-pinned-memory", "register"])
    assert args.host_pinned_memory == "register"
    with pytest.raises(SystemExit):
        parser.parse_args(["--host-pinned-memory", "paged"])


@pytest.mark.parametrize(
    "device, choice, refused",
    [
        ("cuda", "auto", False),
        ("cuda", "gtt", False),
        ("cuda", "register", False),
        ("npu", "auto", False),
        ("npu", "gtt", True),
        ("cpu", "register", True),
    ],
)
def test_server_args_take_rocm_choices_only_on_gpus(device, choice, refused):
    args = object.__new__(ServerArgs)
    args.device = device
    args.host_pinned_memory = choice
    if refused:
        with pytest.raises(ValueError, match=f"--device {device} takes only auto"):
            args.validate_host_pinned_memory()
    else:
        args.validate_host_pinned_memory()


@pytest.mark.parametrize(
    "cards, pages_limit, free",
    [
        # Each device reports the shared pool and its own use.
        ([(100 * GIB, 10 * GIB), (100 * GIB, 5 * GIB)], None, 85 * GIB),
        # ttm's page limit caps the devices together.
        ([(100 * GIB, 10 * GIB)], (60 * GIB) // mmap.PAGESIZE, 50 * GIB),
        ([(100 * GIB, 10 * GIB)], (200 * GIB) // mmap.PAGESIZE, 90 * GIB),
        ([(40 * GIB, 30 * GIB), (40 * GIB, 30 * GIB)], None, 0),
    ],
    ids=["devices", "ttm-limit", "ttm-limit-above", "overcommitted"],
)
def test_gtt_free_bytes(tmp_path, cards, pages_limit, free):
    drm, limit = _write_gtt(tmp_path, cards, pages_limit)
    assert launcher.gtt_free_bytes(drm, limit) == free


def test_gtt_free_bytes_without_amdgpu(tmp_path):
    drm, limit = _write_gtt(tmp_path, [], 1 << 20)
    assert launcher.gtt_free_bytes(drm, limit) is None
    assert launcher.gtt_free_bytes(tmp_path / "missing", limit) is None


@pytest.mark.parametrize(
    "broken",
    [
        "card1/device/mem_info_gtt_used:missing",
        "card1/device/mem_info_gtt_used:malformed",
        "card1/device/mem_info_gtt_used:unreadable",
        "card1/device/mem_info_gtt_total:malformed",
        "pages_limit:malformed",
        "pages_limit:unreadable",
    ],
)
def test_gtt_free_bytes_unknown_when_a_counter_cannot_be_read(tmp_path, broken):
    # A reporting device whose use cannot be read could hold any of the pool,
    # and a limit that cannot be read could be any size: the capacity is
    # unknown, never an error that one rank raises before the others agree.
    drm, limit = _write_gtt(tmp_path, [(100 * GIB, GIB)] * 2, 1 << 30)
    name, fault = broken.split(":")
    path = tmp_path / name if name == "pages_limit" else drm / name
    path.unlink()
    if fault == "malformed":
        path.write_text("n/a\n")
    elif fault == "unreadable":
        # A directory fails to read whoever runs the test.
        path.mkdir()
    assert launcher.gtt_free_bytes(drm, limit) is None


def test_gtt_free_bytes_skips_devices_without_a_gtt_pool(tmp_path):
    drm, limit = _write_gtt(tmp_path, [(100 * GIB, 10 * GIB), (100 * GIB, 0)])
    (drm / "card1" / "device" / "mem_info_gtt_total").unlink()
    (drm / "card1" / "device" / "mem_info_gtt_used").unlink()
    assert launcher.gtt_free_bytes(drm, limit) == 90 * GIB


@pytest.mark.parametrize(
    "pool_gib, headroom_gib, free_gib, fits",
    [
        (961.6, 80, 1375, True),
        (961.6, 80, 1040, False),
        (1296, 80, 1375, False),
        (1295, 80, 1375, True),
        (0, 0, 0, True),
    ],
)
def test_host_pools_fit_gtt(pool_gib, headroom_gib, free_gib, fits):
    # The pools fit only with the headroom to spare.
    assert (
        launcher.host_pools_fit_gtt(
            node_pool_bytes=int(pool_gib * GIB),
            node_headroom_bytes=int(headroom_gib * GIB),
            gtt_free_bytes=int(free_gib * GIB),
        )
        is fits
    )


@pytest.mark.parametrize(
    "release, supported",
    [
        ("6.1.0", True),
        ("6.8.12-1-pve", True),
        ("10.0.0", True),
        ("6.0.19", False),
        ("5.15.0-91-generic", False),
        ("", False),
    ],
)
def test_madv_collapse_kernel_releases(tmp_path, release, supported):
    osrelease = tmp_path / "osrelease"
    osrelease.write_text(f"{release}\n")
    assert launcher.kernel_supports_madv_collapse(str(osrelease)) is supported


def test_missing_osrelease_means_no_madv_collapse(tmp_path):
    assert launcher.kernel_supports_madv_collapse(str(tmp_path / "missing")) is False


@pytest.mark.parametrize(
    "version, supported",
    [
        ("glibc 2.35", True),
        ("glibc 2.39", True),
        ("glibc 3.0", True),
        ("glibc 2.34", False),
        ("glibc 2.17", False),
        ("", False),
        ("musl 1.2.4", False),
    ],
)
def test_glibc_hugetlb_tunable_versions(version, supported):
    assert launcher.glibc_supports_hugetlb_tunable(version) is supported


def test_missing_thp_sysfs_means_no_huge_pages(tmp_path):
    assert launcher.transparent_huge_pages_enabled(tmp_path / "missing") is False


@pytest.mark.parametrize(
    "content, enabled", [("0\n", False), ("1\n", True), ("2\n", True)]
)
def test_numa_balancing_sysctl_modes(tmp_path, content, enabled):
    sysctl = tmp_path / "numa_balancing"
    sysctl.write_text(content)
    assert launcher.numa_balancing_enabled(str(sysctl)) is enabled


def test_kernel_without_numa_balancing_has_no_sysctl(tmp_path):
    assert launcher.numa_balancing_enabled(str(tmp_path / "missing")) is False


def test_highest_precedence_variable_gets_default(
    monkeypatch, native_supports_threshold, background_suffix
):
    monkeypatch.setenv(KEYS[0], "max_split_size_mb:64")
    monkeypatch.setenv(KEYS[1], "max_split_size_mb:128")
    monkeypatch.setenv(KEYS[2], "max_split_size_mb:256")
    launcher.set_pinned_allocator_default(
        "auto", **NO_STARTUP_PINNING, node_headroom_bytes=0
    )
    suffix = (f",{SETTING}" if native_supports_threshold else "") + background_suffix
    assert os.environ[KEYS[0]] == f"max_split_size_mb:64{suffix}"
    assert os.environ[KEYS[1]] == "max_split_size_mb:128"
    assert os.environ[KEYS[2]] == "max_split_size_mb:256"


def test_probe_propagates_other_parser_errors():
    with pytest.raises(RuntimeError, match="Cannot probe pinned allocator setting"):
        launcher._supports_allocator_setting("max_split_size_mb:0")


def test_probe_timeout_is_propagated(tmp_path, monkeypatch):
    # A stalled interpreter exercises the real subprocess deadline and cleanup.
    blocked_python = tmp_path / "blocked-python"
    blocked_python.write_text("#!/bin/sh\nexec sleep 65\n")
    blocked_python.chmod(0o755)
    monkeypatch.setattr(launcher.sys, "executable", str(blocked_python))
    monkeypatch.setattr(launcher, "_ALLOCATOR_PROBE_TIMEOUT_S", 1)
    with pytest.raises(subprocess.TimeoutExpired):
        launcher._supports_allocator_setting(SETTING)


@pytest.mark.parametrize("choice", launcher.HOST_PINNED_MEMORY_CHOICES)
def test_fresh_workers_can_allocate_after_launcher_default(
    native_supports_threshold, native_registration, rocm_defaults, choice
):
    # Load the standalone launcher directly to measure its CUDA initialization.
    # The legacy variable also reproduces the failure on older native parsers.
    if choice == "auto":
        expect = (
            ("gtt" if HOST_GTT_FREE else "register")
            if rocm_defaults
            and not HOST_NUMA_BALANCING
            and HOST_THP
            and HOST_MADV_COLLAPSE
            else "none"
        )
    elif not torch.version.hip:
        pytest.skip("NVIDIA takes only auto")
    elif choice == "gtt":
        if HOST_GTT_FREE is None:
            pytest.skip("Requires an amdgpu GTT pool")
        expect = "gtt"
    else:
        if not native_registration:
            pytest.skip("Requires the native registration switch")
        expect = "register"
    huge_pages = expect == "register" and HOST_THP and GLIBC_HUGETLB
    code = '''
import importlib.util
import json
import os
import sys
import torch
spec = importlib.util.spec_from_file_location("_isolated_launcher", sys.argv[1])
isolated_launcher = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = isolated_launcher
spec.loader.exec_module(isolated_launcher)
set_pinned_allocator_default = isolated_launcher.set_pinned_allocator_default
assert not torch.cuda.is_initialized(), "CUDA initialized before launcher call"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"
set_pinned_allocator_default(sys.argv[2], encoder_host_cache=False, encode_send_ring=False, receive_pools=False, kv_offload=False, memory_saver=False, host_pool_external_dma=False, ple_offload=lambda: False, node_headroom_bytes=0)
assert not torch.cuda.is_initialized(), "Launcher initialized CUDA"
pid = os.fork()
if pid == 0:
    tensor = torch.ones(1, device="cuda")
    assert tensor.item() == 1
    settings = torch.cuda.memory._snapshot()["allocator_settings"]
    assert settings["max_split_size"] == 64 * 1024 * 1024
    if os.environ["EXPECT_PINNED_THRESHOLD"] == "1":
        assert settings["max_round_threshold"] == 1024 * 1024 * 1024
    registers = settings.get("pinned_use_cuda_host_register", settings.get("pinned_use_hip_host_register"))
    if os.environ["EXPECT_PINNING"] == "register":
        assert registers
        assert settings["pinned_num_register_threads"] == 64
    if os.environ["EXPECT_PINNING"] == "gtt":
        assert not registers
        assert os.environ["HSA_USERPTR_FOR_PAGED_MEM"] == "0"
    staged = tensor.to("cpu", non_blocking=True)
    torch.cuda.synchronize()
    assert staged.item() == 1
    del staged
    assert torch.empty(1, pin_memory=True).is_pinned()
    os._exit(0)
_, status = os.waitpid(pid, 0)
assert os.waitstatus_to_exitcode(status) == 0
worker = """
import os
import torch
tensor = torch.ones(1, device="cuda")
assert tensor.item() == 1
settings = torch.cuda.memory._snapshot()["allocator_settings"]
assert settings["max_split_size"] == 64 * 1024 * 1024
if os.environ["EXPECT_PINNED_THRESHOLD"] == "1":
    assert settings["max_round_threshold"] == 1024 * 1024 * 1024
registers = settings.get("pinned_use_cuda_host_register", settings.get("pinned_use_hip_host_register"))
if os.environ["EXPECT_PINNING"] == "register":
    assert registers
    assert settings["pinned_num_register_threads"] == 64
if os.environ["EXPECT_PINNING"] == "gtt":
    assert not registers
    assert os.environ["HSA_USERPTR_FOR_PAGED_MEM"] == "0"
staged = tensor.to("cpu", non_blocking=True)
torch.cuda.synchronize()
assert staged.item() == 1
del staged
assert torch.empty(1, pin_memory=True).is_pinned()
buffer = torch.empty(64 << 20, dtype=torch.uint8, pin_memory=True)
pointer, inside, eligible, path = buffer.data_ptr(), False, None, None
with open("/proc/self/smaps") as smaps:
    for line in smaps:
        fields = line.split()
        if "-" in fields[0] and not fields[0].endswith(":"):
            low, high = (int(x, 16) for x in fields[0].split("-"))
            inside = low <= pointer < high
            if inside:
                path = fields[5] if len(fields) > 5 else ""
        elif inside and fields[0] == "THPeligible:":
            eligible = fields[1]
if os.environ["EXPECT_PINNING"] == "register":
    # A registered buffer is malloc's anonymous memory, eligible for huge
    # pages where the launcher could back it with them.
    assert path == "", path
    if os.environ["EXPECT_HUGE_PAGES"] == "1":
        assert eligible == "1", eligible
if os.environ["EXPECT_PINNING"] == "gtt":
    # A GTT buffer is the driver's mapping of its own pages, not malloc's.
    assert path.startswith("/dev/"), path
"""
result = os.spawnve(os.P_WAIT, sys.executable,
    [sys.executable, "-c", worker],
    os.environ)
assert result == 0
print(json.dumps({"fork": "passed", "fresh_process": "passed"}))
'''
    result = subprocess.run(
        [sys.executable, "-c", code, launcher.__file__, choice],
        env=dict(
            os.environ,
            EXPECT_PINNED_THRESHOLD=str(int(native_supports_threshold)),
            EXPECT_PINNING=expect,
            EXPECT_HUGE_PAGES=str(int(huge_pages)),
        ),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == {
        "fork": "passed",
        "fresh_process": "passed",
    }
