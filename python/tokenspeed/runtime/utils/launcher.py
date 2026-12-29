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

"""Launcher environment defaults and cluster topology discovery."""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import logging
import mmap
import os
import re
import socket
import subprocess
import sys
from collections.abc import Callable
from collections.abc import Mapping as EnvironmentMapping
from pathlib import Path
from typing import TYPE_CHECKING

import psutil

if TYPE_CHECKING:
    from tokenspeed.runtime.distributed.mapping import Mapping

logger = logging.getLogger(__name__)

SLURM_STEP_NUM_NODES = "SLURM_STEP_NUM_NODES"
SLURM_NODEID = "SLURM_NODEID"
SLURM_STEP_NODELIST = "SLURM_STEP_NODELIST"

# Every node must compute the same rendezvous port without talking to any other
# node, so it is a constant rather than a function of any per-node value.
# TODO: a constant can still collide on the head node. The clean fix is for rank
# 0 to bind port 0 and publish the result to the followers, retrying on the
# close()->bind() race.
DIST_INIT_DEFAULT_PORT = 23456

_BRACKET_RE = re.compile(r"\[([^\]]*)\]")
_EPHEMERAL_RANGE_PATH = "/proc/sys/net/ipv4/ip_local_port_range"
# How long the allocator probe's child interpreter may take to import torch.
_ALLOCATOR_PROBE_TIMEOUT_S = 60


def _supports_allocator_setting(setting: str) -> bool:
    """Check the native parser without changing the launcher's allocator state."""
    # Even reading a snapshot initializes allocator settings, so keep capability
    # detection in a child without visible GPUs before worker processes fork.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import torch; torch.cuda.memory._set_allocator_settings({setting!r})",
        ],
        env=dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            HIP_VISIBLE_DEVICES="",
            ROCR_VISIBLE_DEVICES="",
        ),
        capture_output=True,
        text=True,
        timeout=_ALLOCATOR_PROBE_TIMEOUT_S,
    )
    if result.returncode == 0:
        return True
    name = setting.split(":", 1)[0]
    if (
        f"Unrecognized CachingAllocator option: {name}" in result.stderr
        or f"Unrecognized key '{name}'" in result.stderr
    ):
        return False
    raise RuntimeError(
        f"Cannot probe pinned allocator setting: {result.stderr.strip()}"
    )


# Pinned-allocator options that choose how a buffer is page-locked; either
# spelling of the registration switch counts as an explicit choice.
_HOST_REGISTRATION_OPTIONS = (
    "pinned_use_cuda_host_register",
    "pinned_use_hip_host_register",
    "pinned_num_register_threads",
)
# Paged hipHostMalloc page-locks a large buffer serially; malloc plus parallel
# hipHostRegister is faster, most of all on cloud VMs behind a virtualizing
# IOMMU, where serial allocation of a large Host L2 can hold startup for a long
# time.
ROCM_HOST_REGISTRATION_DEFAULT = (
    "pinned_use_hip_host_register:True",
    "pinned_num_register_threads:64",
)
# ROCr's HSA_USERPTR_FOR_PAGED_MEM=0 makes hipHostMalloc take pinned memory
# from the amdgpu GTT pool: pages the driver allocates itself, which the kernel
# never moves. Registered buffers (malloc plus hipHostRegister), and paged
# hipHostMalloc without the variable, are private anonymous pages that the GPU
# driver tracks without pinning them; whenever the kernel moves one, by NUMA
# balancing or compaction, it suspends all of the process's queues while it
# revalidates the registered range. Registration ignores the variable, so
# setting it explicitly is a choice of hipHostMalloc. The pool is about half
# the host's memory (ttm's pages_limit), shared by all of its GPUs and
# processes.
ROCM_GTT_HOST_MEMORY = ("HSA_USERPTR_FOR_PAGED_MEM", "0")
DRM_CLASS_ROOT = Path("/sys/class/drm")
TTM_PAGES_LIMIT = Path("/sys/module/ttm/parameters/pages_limit")


# --host-pinned-memory: how ROCm page-locks pinned Host memory
# (set_pinned_allocator_default).
HOST_PINNED_MEMORY_CHOICES = ("auto", "gtt", "register")


class HostPoolPinning(enum.Enum):
    """How a rank page-locks its Host L2 and retraction snapshot pools.

    ``ALLOCATOR``: with the pinned allocator's policy as the launcher left it,
    like every other pinned block.

    ``GTT_WHEN_FITS`` (``--host-pinned-memory auto`` where it chooses GTT):
    every pinned block comes from the GTT pool, which the kernel never moves,
    and the pools do too when all of a node's ranks' pools fit in its free
    capacity. Otherwise the ranks register their pools in parallel on huge
    pages. They choose once the pools are sized, before any rank allocates
    one (``host_pools_fit_gtt``).

    ``GTT`` (``--host-pinned-memory gtt``): every pinned block, the pools
    included, comes from the GTT pool; the ranks refuse to start, before any
    allocates a pool, when the node's pools do not fit in it.
    """

    ALLOCATOR = "allocator"
    GTT_WHEN_FITS = "gtt_when_fits"
    GTT = "gtt"


# Registered pinned buffers (malloc plus hipHostRegister) are private anonymous
# pages that the GPU driver tracks without pinning them. Whenever the kernel
# moves one of them, it suspends all of the process's queues while it
# revalidates the whole registered range, stalling the forward pass. Two kernel
# mechanisms move such pages:
#
# * Kernel NUMA balancing migrates them between NUMA nodes. ROCm binds
#   hipHostMalloc memory to the GPU's node with mbind, and NUMA balancing skips
#   bound pages, so ROCm keeps it while balancing is on. ROCm ignores a denied
#   mbind (warn_rocm_numa_balancing).
# * Compaction migrates movable 4 KiB pages whenever an allocation needs
#   contiguous memory the host lacks, routinely on a host whose memory the page
#   cache fills. Revalidating a 4 KiB-page range took 20-300 ms per GiB on
#   MI355X hosts, so each moved page of a 357 GiB Host L2 suspends its rank
#   for seconds, and compaction moves many. Compaction does not move
#   transparent huge pages, and revalidating them is several times faster, so
#   the registration default also makes glibc back the buffers it allocates
#   with transparent huge pages (ROCM_HOST_REGISTRATION_TUNABLE), and applies
#   only where they can.
NUMA_BALANCING_SYSCTL = "/proc/sys/kernel/numa_balancing"
THP_SYSFS_ROOT = Path("/sys/kernel/mm/transparent_hugepage")
# glibc 2.35 added this tunable: 1 madvises the memory malloc maps with
# MADV_HUGEPAGE, 2 maps it from hugetlbfs pages, 0 does neither.
ROCM_HOST_REGISTRATION_TUNABLE = ("glibc.malloc.hugetlb", "1")
_HUGETLB_TUNABLE_GLIBC = (2, 35)
# The pages glibc faulted while the host had no free huge page stay 4 KiB; the
# Host allocation collapses them with MADV_COLLAPSE, which Linux 6.1 added and
# older kernels reject.
KERNEL_OSRELEASE = "/proc/sys/kernel/osrelease"
_MADV_COLLAPSE_KERNEL = (6, 1)


def numa_balancing_enabled(sysctl_path: str) -> bool:
    """Return whether kernel NUMA balancing is on.

    Args:
        sysctl_path: The ``kernel.numa_balancing`` sysctl file. Any nonzero
            mode (1 balances, 2 tiers memory) migrates pages. A kernel built
            without NUMA balancing has no such file.

    Returns:
        True when the sysctl holds a nonzero mode.
    """
    try:
        with open(sysctl_path) as sysctl:
            return sysctl.read().strip() != "0"
    except FileNotFoundError:
        return False


def _thp_policy(path: Path) -> str:
    """Return the active, bracketed THP policy from a Linux sysfs policy file."""
    # Example sysfs content: "always [madvise] never".
    (mode,) = re.findall(r"\[(\w+)\]", path.read_text())
    return mode


def pmd_thp_policy(thp_root: Path) -> tuple[int, str]:
    """Return the PMD-sized transparent huge page and its effective policy.

    Args:
        thp_root: The ``/sys/kernel/mm/transparent_hugepage`` directory.

    Returns:
        ``(pmd_bytes, policy)``: the PMD page size and its per-size policy
        (``hugepages-<size>kB/enabled``), or the global one (``enabled``) when
        the per-size policy is ``inherit`` or, on older kernels, absent.

    Raises:
        OSError: A sysfs file is unreadable.
        ValueError: A sysfs file holds no single active entry.
    """
    pmd_bytes = int((thp_root / "hpage_pmd_size").read_text())
    try:
        policy = _thp_policy(thp_root / f"hugepages-{pmd_bytes // 1024}kB" / "enabled")
    except FileNotFoundError:
        policy = "inherit"
    if policy == "inherit":
        policy = _thp_policy(thp_root / "enabled")
    return pmd_bytes, policy


def transparent_huge_pages_enabled(thp_root: Path) -> bool:
    """Return whether madvised anonymous memory gets PMD-sized huge pages.

    Args:
        thp_root: The ``/sys/kernel/mm/transparent_hugepage`` directory.

    Returns:
        True when the PMD page's effective policy is ``always`` or
        ``madvise``; False for ``never`` or when sysfs is missing or
        unrecognized.
    """
    try:
        _, policy = pmd_thp_policy(thp_root)
    except (OSError, ValueError):
        return False
    return policy in ("always", "madvise")


def glibc_supports_hugetlb_tunable(libc_version: str) -> bool:
    """Return whether this C library honors ``glibc.malloc.hugetlb``.

    Args:
        libc_version: ``os.confstr("CS_GNU_LIBC_VERSION")``, such as
            ``"glibc 2.39"``; empty for a C library other than glibc.

    Returns:
        True for glibc 2.35 or later.
    """
    match = re.fullmatch(r"glibc (\d+)\.(\d+).*", libc_version)
    return (
        match is not None
        and (int(match.group(1)), int(match.group(2))) >= _HUGETLB_TUNABLE_GLIBC
    )


def kernel_supports_madv_collapse(osrelease_path: str) -> bool:
    """Return whether the running kernel accepts ``MADV_COLLAPSE``.

    Args:
        osrelease_path: The ``kernel.osrelease`` file, holding a release such
            as ``"6.8.12-1-pve"``.

    Returns:
        True for Linux 6.1 or later; False for an older kernel, a release
        without a leading ``major.minor``, or no such file (not Linux).
    """
    try:
        with open(osrelease_path) as osrelease:
            match = re.match(r"(\d+)\.(\d+)", osrelease.read().strip())
    except FileNotFoundError:
        return False
    return (
        match is not None
        and (int(match.group(1)), int(match.group(2))) >= _MADV_COLLAPSE_KERNEL
    )


def gtt_free_bytes(drm_root: Path, pages_limit_path: Path) -> int | None:
    """Return how much more memory the amdgpu GTT pool can give.

    GTT ``hipHostMalloc`` (``ROCM_GTT_HOST_MEMORY``) draws from this pool. Each
    amdgpu device reports the pool's size and its own use; one ttm page limit
    caps the devices together, and the driver refuses a GPU process's GTT
    allocation past it. So the free capacity is the smaller of that limit and
    the devices' sizes, less what all of them use.

    Args:
        drm_root: The ``/sys/class/drm`` directory.
        pages_limit_path: ttm's ``pages_limit`` module parameter, in pages; a
            kernel without it leaves the devices' sizes as the limit.

    Returns:
        The free bytes, or None when no amdgpu device reports a GTT pool or
        a counter of one that does, or the page limit, cannot be read. The
        ranks then all count no room rather than some failing alone.
    """
    totals, used = [], 0
    devices = {path.resolve() for path in drm_root.glob("card*/device")}
    try:
        for device in sorted(devices):
            try:
                total = int((device / "mem_info_gtt_total").read_text())
            except FileNotFoundError:
                # Not an amdgpu device with a GTT pool.
                continue
            totals.append(total)
            used += int((device / "mem_info_gtt_used").read_text())
        if not totals:
            return None
        limit = min(totals)
        try:
            limit = min(limit, int(pages_limit_path.read_text()) * mmap.PAGESIZE)
        except FileNotFoundError:
            pass
    except (OSError, ValueError):
        return None
    return max(0, limit - used)


def host_pools_fit_gtt(
    *, node_pool_bytes: int, node_headroom_bytes: int, gtt_free_bytes: int
) -> bool:
    """Return whether a node's Host pools fit in the GTT pool.

    They fit when the GTT pool's free capacity holds them with the ranks'
    headroom to spare for the other pinned blocks, which come from it too.

    Args:
        node_pool_bytes: The Host L2 and snapshot pools of all the node's
            ranks, as the pinned allocator reserves them.
        node_headroom_bytes: The Host memory the node's ranks leave free for
            everything else (``--kvstore-host-headroom-gib`` each).
        gtt_free_bytes: ``gtt_free_bytes`` before any rank allocated a pool.

    Returns:
        True when the pools and the headroom fit.
    """
    return node_pool_bytes + node_headroom_bytes <= gtt_free_bytes


def _with_rocm_registration_tunable(tunables: str) -> str | None:
    """``tunables`` (a ``GLIBC_TUNABLES`` value) backing malloc with huge pages,
    or None when it sets ``glibc.malloc.hugetlb`` to keep 4 KiB pages. A set
    value is the user's choice and is kept."""
    name, value = ROCM_HOST_REGISTRATION_TUNABLE
    entries = [entry for entry in tunables.split(":") if entry]
    chosen = [
        entry.split("=", 1)[1] for entry in entries if entry.startswith(f"{name}=")
    ]
    if chosen:
        return tunables if chosen[-1] in ("1", "2") else None
    return ":".join([*entries, f"{name}={value}"])


def _explicit_host_register(config: str) -> bool | None:
    """The registration switch ``config`` (a PyTorch allocator configuration)
    sets in either spelling, the last one winning, or None when it sets none."""
    values = re.findall(r"pinned_use_(?:cuda|hip)_host_register\s*:\s*(\w+)", config)
    return values[-1] == "True" if values else None


def _native_allocator_backend(config: str) -> bool:
    """Whether ``config`` (a PyTorch allocator configuration) keeps the native
    caching allocator, the last ``backend`` setting winning."""
    backends = re.findall(r"(?:^|,)\s*backend\s*:\s*(\w+)", config)
    return not backends or backends[-1] == "native"


def _pinned_outside_pool_fit(
    config: str,
    *,
    encoder_host_cache: bool,
    encode_send_ring: bool,
    receive_pools: bool,
    kv_offload: bool,
    memory_saver: bool,
    ple_offload: Callable[[], bool],
) -> bool:
    """Whether a rank pins a large buffer whole that the Host pools' GTT fit
    check (``host_pools_fit_gtt``) does not count: an encode rank's Host
    embedding cache or HTTP RVQ send ring, the HTTP RVQ receive pools of a
    rank that receives encoder embeddings, the Host regions of KV offloading,
    offloaded PLE tables, all pinned at startup; the memory saver's Host
    backups of the weights (per policy) and of persistent runtime buffers,
    which it allocates with ``hipHostMalloc`` at a release; or a pinned
    reserve segment that ``config`` (a PyTorch allocator configuration)
    sets, the last setting winning, which the allocator takes on its first
    pinned allocation. Any of them could overrun the GTT pool with no
    registration to fall back on. ``ple_offload`` loads the model's config,
    so it is asked last."""
    reserves = re.findall(r"pinned_reserve_segment_size_mb\s*:\s*(\d+)", config)
    return (
        encoder_host_cache
        or encode_send_ring
        or receive_pools
        or kv_offload
        or memory_saver
        or (bool(reserves) and int(reserves[-1]) > 0)
        or ple_offload()
    )


def _gtt_covers(node_headroom_bytes: int) -> bool:
    """Whether the GTT pool has room, and at least the node's ranks' headroom
    for the pinned blocks outside the Host pools (staging buffers and the
    like), which ``auto`` takes from it without any other check."""
    free = gtt_free_bytes(DRM_CLASS_ROOT, TTM_PAGES_LIMIT) or 0
    return free > 0 and free >= node_headroom_bytes


@dataclasses.dataclass(frozen=True)
class RocmPinnedHost:
    """What the launcher sets up for a ROCm engine's pinned Host memory.

    Attributes:
        pinning: How the ranks page-lock their Host pools.
        registration_options: Pinned-allocator options to append to the
            allocator configuration.
        glibc_tunables: The ranks' ``GLIBC_TUNABLES``, or None to keep it.
        gtt: Whether hipHostMalloc takes GTT memory
            (``ROCM_GTT_HOST_MEMORY``).
    """

    pinning: HostPoolPinning
    registration_options: tuple[str, ...]
    glibc_tunables: str | None
    gtt: bool


def resolve_rocm_pinned_host(
    host_pinned_memory: str,
    *,
    config: str,
    environ: EnvironmentMapping[str, str],
    encoder_host_cache: bool,
    encode_send_ring: bool,
    receive_pools: bool,
    kv_offload: bool,
    memory_saver: bool,
    host_pool_external_dma: bool,
    ple_offload: Callable[[], bool],
    node_headroom_bytes: int,
) -> RocmPinnedHost:
    """Resolve ``--host-pinned-memory`` against the explicit environment.

    ``auto``, where this host can back registered buffers with transparent
    huge pages and no setting below is explicit, takes every pinned block from
    the GTT pool and lets the ranks register their Host pools when the node's
    pools do not fit in it (``HostPoolPinning.GTT_WHEN_FITS``); with no GTT pool
    to take or one too small for the node's headroom (``_gtt_covers``), an
    allocator backend other than the native one, Host pools that a NIC or a
    disk reads and writes directly (``host_pool_external_dma``), or a large
    buffer pinned whole that the fit check does not count
    (``_pinned_outside_pool_fit``), it registers every buffer in parallel
    (``ROCM_HOST_REGISTRATION_DEFAULT``) on huge pages
    (``ROCM_HOST_REGISTRATION_TUNABLE``). Huge pages need a THP policy of
    ``always`` or ``madvise``, glibc 2.35 or later and a kernel with
    ``MADV_COLLAPSE``, with kernel NUMA balancing off, since it migrates huge
    pages too (see ``NUMA_BALANCING_SYSCTL``). ``auto`` keeps PyTorch's
    ``hipHostMalloc`` elsewhere, and the user's choice when the allocator
    configuration sets a registration option, ``HSA_USERPTR_FOR_PAGED_MEM`` is
    set (``0`` takes GTT memory, any other value registers every buffer as
    above), or ``GLIBC_TUNABLES`` sets ``glibc.malloc.hugetlb=0``.

    ``gtt`` takes every pinned block, the pools included, from the GTT pool
    (``HostPoolPinning.GTT``), where another driver's RDMA registration of the
    pools can fail and the Disk tier copies through bounce buffers.
    ``register`` registers every buffer in parallel, on huge pages where the
    THP policy and glibc allow.

    Args:
        host_pinned_memory: One of ``HOST_PINNED_MEMORY_CHOICES``.
        config: The PyTorch allocator configuration the ranks start with.
        environ: The launcher's environment.
        encoder_host_cache: Whether the ranks are encode ranks that keep a
            Host embedding cache (``encoder_host_cache_enabled``).
        encode_send_ring: Whether the ranks are encode ranks that keep their
            send ring in pinned Host memory (``encode_send_ring_on_host``).
        receive_pools: Whether the ranks receive encoder embeddings into
            receive pools in pinned Host memory (``receive_pools_on_host``).
        kv_offload: Whether the ranks offload KV to pinned Host regions
            (``--kv-offload-config``).
        memory_saver: Whether the ranks run the memory saver
            (``--enable-memory-saver``), which backs up weights (per
            ``--weight-memory-policy``) and persistent runtime buffers in
            Host memory with ``hipHostMalloc`` on ROCm when it releases them.
        host_pool_external_dma: Whether a NIC or a disk reads and writes the
            Host pools directly: peer prefix sharing and a Mooncake L3 over
            RDMA register them for RDMA, and the Disk tier moves their pages
            with direct I/O. Both pin the pages, which the kernel refuses for
            GTT mappings (``VM_PFNMAP | VM_IO``).
        ple_offload: Returns whether the model keeps its PLE tables in
            pinned Host memory (``ple_offload_enabled``). It loads the
            model's config, so only ``auto`` calls it, and only when nothing
            else has decided.
        node_headroom_bytes: The Host memory the node's ranks leave free for
            everything else (``--kvstore-host-headroom-gib`` each).

    Returns:
        What to set up.

    Raises:
        ValueError: An explicit setting in ``config`` or ``environ``
            contradicts an explicit ``gtt`` or ``register``, ``gtt`` finds no
            GTT pool, or ``register`` finds an allocator without the
            registration option.
    """
    gtt_name, gtt_value = ROCM_GTT_HOST_MEMORY
    paged_mem = environ.get(gtt_name)
    register = _explicit_host_register(config)
    tunables = _with_rocm_registration_tunable(environ.get("GLIBC_TUNABLES", ""))
    if host_pinned_memory == "gtt":
        if paged_mem not in (None, gtt_value):
            raise ValueError(
                f"--host-pinned-memory gtt takes GTT memory, which "
                f"{gtt_name}={paged_mem} turns off: unset it or set it to "
                f"{gtt_value}, or choose --host-pinned-memory register"
            )
        if register:
            raise ValueError(
                "--host-pinned-memory gtt takes GTT memory, but the PyTorch "
                f"allocator configuration registers pinned memory ({config}): "
                "remove the registration option, or choose "
                "--host-pinned-memory register"
            )
        if gtt_free_bytes(DRM_CLASS_ROOT, TTM_PAGES_LIMIT) is None:
            raise ValueError(
                "--host-pinned-memory gtt takes GTT memory, but no amdgpu "
                f"device under {DRM_CLASS_ROOT} reports a readable GTT pool: "
                "choose --host-pinned-memory auto or register"
            )
        return RocmPinnedHost(HostPoolPinning.GTT, (), None, gtt=True)
    if host_pinned_memory == "register":
        if paged_mem == gtt_value:
            raise ValueError(
                f"--host-pinned-memory register registers pinned memory, but "
                f"{gtt_name}={gtt_value} asks for GTT memory: unset it, or "
                "choose --host-pinned-memory gtt"
            )
        if register is False:
            raise ValueError(
                "--host-pinned-memory register registers pinned memory, but "
                f"the PyTorch allocator configuration turns it off ({config}): "
                "remove that option, or choose --host-pinned-memory gtt"
            )
        if not _supports_allocator_setting(ROCM_HOST_REGISTRATION_DEFAULT[0]):
            raise ValueError(
                "--host-pinned-memory register needs a PyTorch allocator that "
                f"parses {ROCM_HOST_REGISTRATION_DEFAULT[0]}"
            )
        # Keep the user's own registration switch and thread count.
        options = tuple(
            option
            for option, explicit in zip(
                ROCM_HOST_REGISTRATION_DEFAULT,
                (register is not None, "pinned_num_register_threads" in config),
            )
            if not explicit
        )
        huge_pages = transparent_huge_pages_enabled(
            THP_SYSFS_ROOT
        ) and glibc_supports_hugetlb_tunable(os.confstr("CS_GNU_LIBC_VERSION") or "")
        return RocmPinnedHost(
            HostPoolPinning.ALLOCATOR,
            options,
            tunables if huge_pages else None,
            gtt=False,
        )
    if host_pinned_memory != "auto":
        raise ValueError(
            f"--host-pinned-memory must be one of {HOST_PINNED_MEMORY_CHOICES}, "
            f"not {host_pinned_memory!r}"
        )
    keep = RocmPinnedHost(HostPoolPinning.ALLOCATOR, (), None, gtt=False)
    if (
        any(option in config for option in _HOST_REGISTRATION_OPTIONS)
        or paged_mem == gtt_value
        or tunables is None
        or numa_balancing_enabled(NUMA_BALANCING_SYSCTL)
        or not transparent_huge_pages_enabled(THP_SYSFS_ROOT)
        or not glibc_supports_hugetlb_tunable(os.confstr("CS_GNU_LIBC_VERSION") or "")
        or not kernel_supports_madv_collapse(KERNEL_OSRELEASE)
        or not _supports_allocator_setting(ROCM_HOST_REGISTRATION_DEFAULT[0])
    ):
        return keep
    # A GTT pool with no room left (or none reported) keeps registration, and
    # so does another allocator backend: the ranks' registration scope
    # (registered_pinned_allocations) reads the native allocator's settings.
    # So do Host pools that a NIC or a disk reads and writes directly, since
    # the kernel cannot pin GTT pages for them, and a buffer that the pools'
    # fit check cannot cover, asked last since the PLE check loads the
    # model's config.
    if (
        paged_mem is None
        and _native_allocator_backend(config)
        and not host_pool_external_dma
        and _gtt_covers(node_headroom_bytes)
        and not _pinned_outside_pool_fit(
            config,
            encoder_host_cache=encoder_host_cache,
            encode_send_ring=encode_send_ring,
            receive_pools=receive_pools,
            kv_offload=kv_offload,
            memory_saver=memory_saver,
            ple_offload=ple_offload,
        )
    ):
        return RocmPinnedHost(HostPoolPinning.GTT_WHEN_FITS, (), tunables, gtt=True)
    return RocmPinnedHost(
        HostPoolPinning.ALLOCATOR, ROCM_HOST_REGISTRATION_DEFAULT, tunables, gtt=False
    )


def set_pinned_allocator_default(
    host_pinned_memory: str,
    *,
    encoder_host_cache: bool,
    encode_send_ring: bool,
    receive_pools: bool,
    kv_offload: bool,
    memory_saver: bool,
    host_pool_external_dma: bool,
    ple_offload: Callable[[], bool],
    node_headroom_bytes: int,
) -> HostPoolPinning:
    """Default the pinned host allocator for fresh worker processes.

    Large pinned buffers take exact sizes. A helper thread checks freed
    blocks' events: when the forward thread checks them itself, for its
    per-step staging copies, a CUDA host function in flight (the captured
    grammar fill) can hold its ``cudaEventQuery`` for tens of milliseconds.
    On ROCm, ``host_pinned_memory`` chooses how pinned memory is page-locked
    (``resolve_rocm_pinned_host``). Each setting applies only where the
    native allocator parses it.

    Args:
        host_pinned_memory: ``--host-pinned-memory``, one of
            ``HOST_PINNED_MEMORY_CHOICES``; NVIDIA takes only ``auto``.
        encoder_host_cache: Whether the ranks are encode ranks that keep a
            Host embedding cache (``encoder_host_cache_enabled``).
        encode_send_ring: Whether the ranks are encode ranks that keep their
            send ring in pinned Host memory (``encode_send_ring_on_host``).
        receive_pools: Whether the ranks receive encoder embeddings into
            receive pools in pinned Host memory (``receive_pools_on_host``).
        kv_offload: Whether the ranks offload KV to pinned Host regions
            (``--kv-offload-config``).
        memory_saver: Whether the ranks run the memory saver
            (``--enable-memory-saver``), which backs up weights (per
            ``--weight-memory-policy``) and persistent runtime buffers in
            Host memory with ``hipHostMalloc`` on ROCm when it releases them.
        host_pool_external_dma: Whether a NIC or a disk reads and writes the
            Host pools directly: peer prefix sharing and a Mooncake L3 over
            RDMA register them for RDMA, and the Disk tier moves their pages
            with direct I/O. Both pin the pages, which the kernel refuses for
            GTT mappings (``VM_PFNMAP | VM_IO``).
        ple_offload: Returns whether the model keeps its PLE tables in
            pinned Host memory (``ple_offload_enabled``); only ROCm's
            ``auto`` calls it (``resolve_rocm_pinned_host``).
        node_headroom_bytes: The Host memory the node's ranks leave free for
            everything else (``--kvstore-host-headroom-gib`` each).

    Returns:
        How the ranks page-lock their Host pools.

    Raises:
        ValueError: The choice does not apply to this platform or contradicts
            an explicit setting (``resolve_rocm_pinned_host``).
    """
    import torch

    if not torch.version.hip and host_pinned_memory != "auto":
        raise ValueError(
            f"--host-pinned-memory {host_pinned_memory} chooses how ROCm "
            "page-locks Host memory; on NVIDIA leave it at auto and set the "
            "PyTorch allocator configuration instead"
        )
    # PyTorch reads the first defined variable in this order.
    key = next(
        (
            name
            for name in (
                "PYTORCH_CUDA_ALLOC_CONF",
                "PYTORCH_HIP_ALLOC_CONF",
                "PYTORCH_ALLOC_CONF",
            )
            if name in os.environ
        ),
        "PYTORCH_ALLOC_CONF",
    )
    config = os.environ.get(key, "").strip().rstrip(",")
    rocm = (
        resolve_rocm_pinned_host(
            host_pinned_memory,
            config=config,
            environ=os.environ,
            encoder_host_cache=encoder_host_cache,
            encode_send_ring=encode_send_ring,
            receive_pools=receive_pools,
            kv_offload=kv_offload,
            memory_saver=memory_saver,
            host_pool_external_dma=host_pool_external_dma,
            ple_offload=ple_offload,
            node_headroom_bytes=node_headroom_bytes,
        )
        if torch.version.hip
        else None
    )
    added = False
    for default in (
        "pinned_max_round_threshold_mb:1024",
        "pinned_use_background_threads:True",
    ):
        if default.split(":", 1)[0] not in config and _supports_allocator_setting(
            default
        ):
            config = f"{config},{default}" if config else default
            added = True
    if rocm is None:
        if added:
            os.environ[key] = config
        return HostPoolPinning.ALLOCATOR
    if rocm.registration_options:
        config = ",".join(filter(None, (config, *rocm.registration_options)))
        added = True
    if added:
        os.environ[key] = config
    if rocm.glibc_tunables is not None:
        # Workers read it when they start; this process's malloc keeps its own.
        os.environ["GLIBC_TUNABLES"] = rocm.glibc_tunables
    gtt_name, gtt_value = ROCM_GTT_HOST_MEMORY
    if rocm.gtt:
        os.environ.setdefault(gtt_name, gtt_value)
    if rocm.pinning is HostPoolPinning.GTT_WHEN_FITS:
        logger.info(
            f"Pinned Host memory comes from the GTT pool ({gtt_name}={gtt_value}); "
            "the ranks register their Host L2 and snapshot pools in parallel "
            "instead when the node's pools do not fit in it"
        )
    elif rocm.pinning is HostPoolPinning.GTT:
        logger.info(
            f"Pinned Host memory comes from the GTT pool ({gtt_name}={gtt_value}), "
            "the Host L2 and snapshot pools included"
        )
    elif host_pinned_memory == "register" and numa_balancing_enabled(
        NUMA_BALANCING_SYSCTL
    ):
        logger.warning(
            "--host-pinned-memory register with kernel NUMA balancing on: "
            "migrations of registered pages suspend the GPU queues"
        )
    return rocm.pinning


def warn_rocm_numa_balancing() -> None:
    """Warn when NUMA balancing can move hipHostMalloc memory (see
    ``NUMA_BALANCING_SYSCTL``): it is on, and the ``mbind`` that holds the
    pages is denied, as in a container without ``CAP_SYS_NICE``. GTT memory
    (``ROCM_GTT_HOST_MEMORY``) needs no ``mbind``.
    """
    import torch

    from tokenspeed.runtime.cache.host_allocation import memory_policy_denied

    if (
        torch.version.hip
        and os.environ.get(ROCM_GTT_HOST_MEMORY[0]) != ROCM_GTT_HOST_MEMORY[1]
        and numa_balancing_enabled(NUMA_BALANCING_SYSCTL)
        and memory_policy_denied()
    ):
        logger.warning(
            "Kernel NUMA balancing is on and this process may not set memory "
            "policies: page migration can stall the GPUs. Start the container with "
            "--cap-add SYS_NICE, or set kernel.numa_balancing=0 on the host."
        )


def set_rocm_tool_registration_default() -> None:
    """Default ROCm worker processes to no profiler-tool registration with ROCr.

    Once a profiler tool registers with ROCr -- PyTorch's kineto does on every
    import -- ROCm 7.2 wraps each queue in an ``InterceptQueue`` whose staging
    buffer holds 256 packets. A larger backlog that wraps the ring is copied
    past that buffer and corrupts the host heap (fixed upstream after 7.2 by
    ROCm/rocm-systems#4066). Serving builds such a backlog whenever the host
    enqueues far ahead of a stalled stream, e.g. a forward that waits on a
    large Host KV cache load, and then crashes inside the HIP runtime.

    Unregistered, GPU profilers record no kernels. An explicit
    ``HSA_TOOLS_DISABLE_REGISTER`` (``0`` keeps GPU profiling, and the bug) and
    a tool attached at launch through ``ROCP_TOOL_LIBRARIES`` (``rocprofv3``)
    are kept.
    """
    import torch

    if not torch.version.hip:
        return
    if (
        "HSA_TOOLS_DISABLE_REGISTER" in os.environ
        or "ROCP_TOOL_LIBRARIES" in os.environ
    ):
        return
    os.environ["HSA_TOOLS_DISABLE_REGISTER"] = "1"


def _split_top_level(hostlist: str) -> list[str]:
    """Split a hostlist on commas that are outside ``[...]`` groups."""
    tokens: list[str] = []
    depth = 0
    current: list[str] = []
    for char in hostlist:
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
        if char == "," and depth == 0:
            tokens.append("".join(current))
            current = []
        else:
            current.append(char)
    tokens.append("".join(current))
    return [token.strip() for token in tokens if token.strip()]


def first_host(hostlist: str) -> str:
    """Return the first hostname of a Slurm-compressed hostlist.

    Args:
        hostlist: A hostlist such as ``cn10``, ``cn[10,15]``, ``cn[01-03,07]``
            or ``cn[01-02],dgx[1-2]``.

    Returns:
        The first hostname, with any range notation replaced by its lowest
        member and zero padding preserved.

    Raises:
        ValueError: If ``hostlist`` is empty.
    """
    tokens = _split_top_level(hostlist)
    if not tokens:
        raise ValueError(f"cannot parse an empty hostlist: {hostlist!r}")

    def take_first(match: re.Match[str]) -> str:
        spec = match.group(1)
        return spec.split(",")[0].split("-")[0]

    return _BRACKET_RE.sub(take_first, tokens[0])


def local_ipv4_addresses() -> set[str]:
    """Return every IPv4 address bound to a local interface."""
    return {
        addr.address
        for addrs in psutil.net_if_addrs().values()
        for addr in addrs
        if addr.family == socket.AF_INET
    }


def _interface_ipv4(iface: str) -> str | None:
    for addr in psutil.net_if_addrs().get(iface, ()):
        if addr.family == socket.AF_INET:
            return addr.address
    return None


def _local_routable_ipv4(env: EnvironmentMapping[str, str]) -> str | None:
    """Return this node's own routable IPv4 address, or ``None``."""
    iface = env.get("NCCL_SOCKET_IFNAME")
    if iface:
        address = _interface_ipv4(iface)
        if address and not address.startswith("127."):
            return address
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            # No packet is sent; this only asks the kernel which source
            # address the default route would use.
            sock.connect(("8.8.8.8", 80))
            address = sock.getsockname()[0]
    except OSError:
        return None
    return None if address.startswith("127.") else address


def interface_for_host(host: str) -> str | None:
    """Return the local interface that carries the route to ``host``.

    Args:
        host: Address or hostname of the peer to be reached.

    Returns:
        The interface name, or ``None`` if no local interface owns the source
        address the kernel would use.
    """
    try:
        family, _, _, _, target = socket.getaddrinfo(
            host.strip("[]"), 9, socket.AF_UNSPEC, socket.SOCK_DGRAM
        )[0]
        with socket.socket(family, socket.SOCK_DGRAM) as sock:
            # No packet is sent; this only asks the kernel which source
            # address it would route from.
            sock.connect(target)
            source = sock.getsockname()[0]
    except OSError:
        return None

    for name, addrs in psutil.net_if_addrs().items():
        for addr in addrs:
            # psutil gives an IPv6 address with its zone ID (fe80::1%eth0).
            address = addr.address.split("%", 1)[0]
            if addr.family == family and address == source.split("%", 1)[0]:
                return name
    return None


def _resolve_head_ipv4(
    host: str, node_rank: int, env: EnvironmentMapping[str, str]
) -> str:
    try:
        address = socket.gethostbyname(host)
    except OSError as exc:
        raise ValueError(
            f"cannot resolve the head node {host!r} to an address "
            f"({exc}); pass --dist-init-addr <host>:<port> explicitly"
        ) from exc

    if address.startswith("127."):
        if node_rank != 0:
            raise ValueError(
                f"the head node {host!r} resolves to loopback ({address}) on this "
                "node, so it cannot be reached; pass --dist-init-addr "
                "<host>:<port> explicitly"
            )
        routable = _local_routable_ipv4(env)
        if routable is None:
            raise ValueError(
                f"the head node {host!r} resolves to loopback and no routable "
                "local address was found; set NCCL_SOCKET_IFNAME or pass "
                "--dist-init-addr <host>:<port> explicitly"
            )
        address = routable

    if node_rank == 0 and address not in local_ipv4_addresses():
        raise ValueError(
            f"derived head address {address} (from {host!r}) is not bound to any "
            "local interface, but this is node rank 0; pass --dist-init-addr "
            "<host>:<port> explicitly"
        )
    return address


def _ephemeral_port_range() -> tuple[int, int] | None:
    try:
        with open(_EPHEMERAL_RANGE_PATH) as handle:
            low, high = handle.read().split()[:2]
        return int(low), int(high)
    except (OSError, ValueError):
        return None


def check_dist_init_port(port: int) -> None:
    """Reject a rendezvous port the kernel may hand out to something else.

    Args:
        port: The port the distributed rendezvous would bind.

    Raises:
        ValueError: If ``port`` lies in the local ephemeral port range.
    """
    span = _ephemeral_port_range()
    if span is None:
        return
    low, high = span
    if low <= port <= high:
        raise ValueError(
            f"rendezvous port {port} lies in this host's ephemeral port range "
            f"({low}-{high}) and may be taken by an unrelated connection; pass "
            "--dist-init-addr <host>:<port> with a port outside that range"
        )


@dataclasses.dataclass(frozen=True)
class LauncherTopology:
    """Multi-node topology as reported by the launcher."""

    nnodes: int
    node_rank: int
    head_host: str
    dist_init_port: int
    source: str

    @property
    def dist_init_addr(self) -> str:
        return f"{self.head_host}:{self.dist_init_port}"


def _require_int(env: EnvironmentMapping[str, str], name: str) -> int:
    raw = env.get(name)
    if raw is None:
        raise ValueError(
            f"{name} is unset but a multi-node step was detected; pass "
            "--nnodes/--node-rank/--dist-init-addr explicitly"
        )
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} is not an integer") from exc


def detect_topology(
    env: EnvironmentMapping[str, str] | None = None,
) -> LauncherTopology | None:
    """Derive the multi-node topology from the launcher environment.

    Args:
        env: Environment mapping to read; defaults to ``os.environ``.

    Returns:
        A :class:`LauncherTopology`, or ``None`` when the environment shows no
        evidence of a multi-node launch.

    Raises:
        ValueError: If a multi-node launch is detected but the topology cannot
            be resolved from it.
    """
    env = os.environ if env is None else env

    if env.get(SLURM_STEP_NUM_NODES) is None:
        return None
    nnodes = _require_int(env, SLURM_STEP_NUM_NODES)
    if nnodes <= 1:
        return None

    node_rank = _require_int(env, SLURM_NODEID)
    if not 0 <= node_rank < nnodes:
        raise ValueError(
            f"{SLURM_NODEID}={node_rank} is out of range for {SLURM_STEP_NUM_NODES}={nnodes}"
        )

    nodelist = env.get(SLURM_STEP_NODELIST)
    if not nodelist:
        raise ValueError(
            f"{SLURM_STEP_NODELIST} is unset but a multi-node step was detected; "
            "pass --dist-init-addr <host>:<port> explicitly"
        )

    return LauncherTopology(
        nnodes=nnodes,
        node_rank=node_rank,
        head_host=_resolve_head_ipv4(first_host(nodelist), node_rank, env),
        dist_init_port=DIST_INIT_DEFAULT_PORT,
        source="Slurm",
    )


def prepare_worker_start_context(
    device: str,
    mapping: Mapping,
    worker_count: int,
    configure_subprocess: Callable[[], contextlib.AbstractContextManager],
    *,
    stop_requested: Callable[[], bool] | None = None,
) -> Callable[[Mapping], contextlib.AbstractContextManager]:
    """Return the subprocess context for a worker's rank mapping."""
    # CPU affinity is a launch policy, so it uses the platform API directly.
    from tokenspeed_kernel.platform import prepare_worker_cpu_affinity

    from tokenspeed.runtime.utils.common import numa_bound_worker_start

    device_ids = tuple(
        mapping.base_gpu_id + i * mapping.gpu_id_step for i in range(worker_count)
    )
    bind_cpu = prepare_worker_cpu_affinity(
        device, device_ids, stop_requested=stop_requested
    )
    if bind_cpu is None:
        return lambda _: configure_subprocess()

    import torch

    dedicated_cpu_slice = device == "cuda" and bool(torch.version.hip)

    @contextlib.contextmanager
    def start_context(rank_mapping: Mapping):
        # The native host and its new threads inherit the spawning thread's mask
        # and memory policy.
        prev_dedicated = os.environ.get("TOKENSPEED_WORKER_DEDICATED_CPUS")
        if dedicated_cpu_slice:
            os.environ["TOKENSPEED_WORKER_DEDICATED_CPUS"] = "1"
        try:
            with (
                bind_cpu(rank_mapping.gpu_id) as numa_node,
                numa_bound_worker_start(rank_mapping.gpu_id, numa_node),
                configure_subprocess(),
            ):
                yield
        finally:
            if dedicated_cpu_slice:
                if prev_dedicated is None:
                    os.environ.pop("TOKENSPEED_WORKER_DEDICATED_CPUS", None)
                else:
                    os.environ["TOKENSPEED_WORKER_DEDICATED_CPUS"] = prev_dedicated

    return start_context
