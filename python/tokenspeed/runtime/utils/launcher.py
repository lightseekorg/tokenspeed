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
import logging
import os
import re
import socket
import subprocess
import sys
from collections.abc import Callable, Iterator
from collections.abc import Mapping as EnvironmentMapping
from pathlib import Path
from typing import TYPE_CHECKING

import psutil

from tokenspeed.runtime.utils.process import set_thp_disabled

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
# hipHostMalloc page-locks a large buffer serially; malloc plus parallel
# hipHostRegister is faster, most of all on cloud VMs behind a virtualizing
# IOMMU, where serial allocation of a large Host L2 can hold startup for a long
# time.
ROCM_HOST_REGISTRATION_DEFAULT = (
    "pinned_use_hip_host_register:True",
    "pinned_num_register_threads:64",
)
# ROCr's HSA_USERPTR_FOR_PAGED_MEM=0 makes hipHostMalloc take pinned memory
# from the amdgpu GTT pool: pages the driver allocates itself, which the kernel
# never moves. Registered buffers (malloc plus hipHostRegister) are private
# anonymous pages that the GPU driver tracks without pinning them; whenever the
# kernel moves one, by NUMA balancing or compaction, it suspends all of the
# process's queues while it revalidates the registered range. Registration
# ignores the variable, so setting it is a choice of hipHostMalloc. The pool
# is about half the host's memory.
ROCM_GTT_HOST_MEMORY = ("HSA_USERPTR_FOR_PAGED_MEM", "0")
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


def _tunable_value(tunables: str, name: str) -> str | None:
    """The value glibc takes for ``name`` from ``tunables``: the last one set."""
    entries = [entry.partition("=") for entry in tunables.split(":")]
    values = [value for key, sep, value in entries if sep and key == name]
    return values[-1] if values else None


def _with_rocm_registration_tunable(tunables: str) -> str | None:
    """``tunables`` (a ``GLIBC_TUNABLES`` value) backing malloc with huge pages,
    or None when it sets ``glibc.malloc.hugetlb`` to keep 4 KiB pages. A set
    value is the user's choice and is kept."""
    name, value = ROCM_HOST_REGISTRATION_TUNABLE
    chosen = _tunable_value(tunables, name)
    if chosen is not None:
        return tunables if chosen in ("1", "2") else None
    entries = [entry for entry in tunables.split(":") if entry]
    return ":".join([*entries, f"{name}={value}"])


def set_pinned_allocator_default() -> None:
    """Default the pinned host allocator for fresh worker processes.

    Large pinned buffers take exact sizes. A helper thread checks freed
    blocks' events: when the forward thread checks them itself, for its
    per-step staging copies, a CUDA host function in flight (the captured
    grammar fill) can hold its ``cudaEventQuery`` for tens of milliseconds.
    On ROCm, buffers are also page-locked by parallel registration
    (``ROCM_HOST_REGISTRATION_DEFAULT``) backed by transparent huge pages
    (``ROCM_HOST_REGISTRATION_TUNABLE`` in ``GLIBC_TUNABLES``), unless any
    registration option is set, hipHostMalloc is asked for GTT memory
    (``ROCM_GTT_HOST_MEMORY``), kernel NUMA balancing is on,
    ``GLIBC_TUNABLES`` already sets ``glibc.malloc.hugetlb=0``, or this host
    cannot give the buffers huge pages: a THP policy other than ``always`` or
    ``madvise``, glibc before 2.35, or a kernel without ``MADV_COLLAPSE`` (see
    ``NUMA_BALANCING_SYSCTL`` and ``KERNEL_OSRELEASE``). Each setting applies
    only where the native allocator parses it.
    """
    import torch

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
    tunables = None
    if (
        torch.version.hip
        and not any(option in config for option in _HOST_REGISTRATION_OPTIONS)
        and os.environ.get(ROCM_GTT_HOST_MEMORY[0]) != ROCM_GTT_HOST_MEMORY[1]
        and not numa_balancing_enabled(NUMA_BALANCING_SYSCTL)
        and transparent_huge_pages_enabled(THP_SYSFS_ROOT)
        and glibc_supports_hugetlb_tunable(os.confstr("CS_GNU_LIBC_VERSION") or "")
        and kernel_supports_madv_collapse(KERNEL_OSRELEASE)
    ):
        tunables = _with_rocm_registration_tunable(os.environ.get("GLIBC_TUNABLES", ""))
    if tunables is not None and _supports_allocator_setting(
        ROCM_HOST_REGISTRATION_DEFAULT[0]
    ):
        config = ",".join(filter(None, (config, *ROCM_HOST_REGISTRATION_DEFAULT)))
        added = True
        # Workers read it when they start; this process's malloc keeps its own.
        os.environ["GLIBC_TUNABLES"] = tunables
    if added:
        os.environ[key] = config


@contextlib.contextmanager
def rocm_small_pages() -> Iterator[None]:
    """Keep memory this process first touches in the block in 4 KiB pages.

    ``ROCM_HOST_REGISTRATION_TUNABLE`` puts all of malloc in transparent huge
    pages, not only the pinned host buffers it is for. Copies of heap tensors
    to the GPU, as in a weight load, can then hit a GPU page fault. Buffers
    allocated after the block get huge pages again. Do not allocate pinned host
    buffers in the block: they cannot get huge pages there. The loaders cover
    only the checkpoint copy with it, not the post-load hooks, which can
    allocate such buffers. No effect in a process started without the tunable
    or with another value of it.
    """
    import torch

    name, value = ROCM_HOST_REGISTRATION_TUNABLE
    tunables = os.environ.get("GLIBC_TUNABLES", "")
    if not torch.version.hip or _tunable_value(tunables, name) != value:
        yield
        return
    try:
        previous = set_thp_disabled(1)
    except OSError as error:
        logger.warning(f"cannot turn off transparent huge pages: {error}")
        yield
        return
    try:
        yield
    finally:
        set_thp_disabled(previous)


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
