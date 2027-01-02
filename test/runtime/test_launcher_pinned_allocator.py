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

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

from tokenspeed.runtime.cache import host_allocation  # noqa: E402
from tokenspeed.runtime.utils import launcher, process  # noqa: E402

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


def _set_numa_balancing(monkeypatch, tmp_path, mode):
    sysctl = tmp_path / "numa_balancing"
    sysctl.write_text(f"{mode}\n")
    monkeypatch.setattr(launcher, "NUMA_BALANCING_SYSCTL", str(sysctl))


def _set_kernel_release(monkeypatch, tmp_path, release):
    osrelease = tmp_path / "osrelease"
    osrelease.write_text(f"{release}\n")
    monkeypatch.setattr(launcher, "KERNEL_OSRELEASE", str(osrelease))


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
    # madvised memory and a kernel with MADV_COLLAPSE unless a test sets
    # otherwise.
    _set_numa_balancing(monkeypatch, tmp_path, 0)
    _set_thp(monkeypatch, tmp_path, "always [madvise] never")
    _set_kernel_release(monkeypatch, tmp_path, "6.8.0-60-generic")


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
def rocm_suffix():
    """What the launcher appends on ROCm for parallel page-locking, if supported."""
    supported = (
        torch.version.hip
        and GLIBC_HUGETLB
        and _native_supports(launcher.ROCM_HOST_REGISTRATION_DEFAULT[0])
    )
    return f",{ROCM_REGISTRATION}" if supported else ""


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("config", ["", "max_split_size_mb:64,"])
def test_preserves_existing_options(
    monkeypatch, native_supports_threshold, background_suffix, rocm_suffix, key, config
):
    monkeypatch.setenv(key, config)
    launcher.set_pinned_allocator_default()
    added = (
        (f",{SETTING}" if native_supports_threshold else "")
        + background_suffix
        + rocm_suffix
    )
    existing = config.rstrip(",")
    expected = f"{existing}{added}" if existing else added.lstrip(",")
    assert os.environ[key] == (expected if added else config)
    assert all(other not in os.environ for other in KEYS if other != key)


def test_no_existing_variable(
    native_supports_threshold, background_suffix, rocm_suffix
):
    launcher.set_pinned_allocator_default()
    added = (
        (f",{SETTING}" if native_supports_threshold else "")
        + background_suffix
        + rocm_suffix
    )
    assert os.environ.get("PYTORCH_ALLOC_CONF") == (added.lstrip(",") or None)
    assert all(key not in os.environ for key in KEYS[:2])


def test_explicit_settings_and_variable_precedence(
    monkeypatch, background_suffix, rocm_suffix
):
    monkeypatch.setenv(KEYS[0], "pinned_max_round_threshold_mb:256")
    monkeypatch.setenv(KEYS[1], "max_split_size_mb:64")
    monkeypatch.setenv(KEYS[2], "max_split_size_mb:128")
    before = {key: os.environ[key] for key in KEYS}
    launcher.set_pinned_allocator_default()
    before[KEYS[0]] += background_suffix + rocm_suffix
    assert {key: os.environ[key] for key in KEYS} == before

    monkeypatch.setenv(
        KEYS[0],
        "pinned_max_round_threshold_mb:256,pinned_use_background_threads:False",
    )
    launcher.set_pinned_allocator_default()
    assert os.environ[KEYS[0]] == (
        "pinned_max_round_threshold_mb:256,pinned_use_background_threads:False"
        + rocm_suffix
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
    launcher.set_pinned_allocator_default()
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
    launcher.set_pinned_allocator_default()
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
def test_gtt_host_memory_keeps_rocm_default_allocation(
    monkeypatch,
    native_supports_threshold,
    background_suffix,
    rocm_suffix,
    value,
    registers,
):
    # HSA_USERPTR_FOR_PAGED_MEM=0 asks hipHostMalloc for GTT memory, which the
    # kernel never moves; registration would ignore it, so ROCm keeps
    # hipHostMalloc. Any other value leaves the registration default.
    name, _ = launcher.ROCM_GTT_HOST_MEMORY
    monkeypatch.setenv(name, value)
    launcher.set_pinned_allocator_default()
    added = (f",{SETTING}" if native_supports_threshold else "") + background_suffix
    if registers:
        added += rocm_suffix
    assert os.environ.get("PYTORCH_ALLOC_CONF") == (added.lstrip(",") or None)
    assert ("GLIBC_TUNABLES" in os.environ) == bool(registers and rocm_suffix)


def test_rocm_registration_backs_malloc_with_huge_pages(monkeypatch, rocm_suffix):
    # Registered buffers come from malloc; glibc must map them with huge pages,
    # which compaction does not move. Other tunables are kept.
    if not rocm_suffix:
        pytest.skip("Requires ROCm registration with glibc huge-page support")
    launcher.set_pinned_allocator_default()
    assert os.environ["GLIBC_TUNABLES"] == "glibc.malloc.hugetlb=1"
    monkeypatch.setenv("GLIBC_TUNABLES", "glibc.malloc.arena_max=4")
    monkeypatch.delenv("PYTORCH_ALLOC_CONF")
    launcher.set_pinned_allocator_default()
    assert os.environ["GLIBC_TUNABLES"] == (
        "glibc.malloc.arena_max=4:glibc.malloc.hugetlb=1"
    )
    assert os.environ["PYTORCH_ALLOC_CONF"].endswith(rocm_suffix)


@pytest.mark.parametrize("hugetlb, registers", [("0", False), ("1", True), ("2", True)])
def test_rocm_registration_keeps_explicit_glibc_hugetlb(
    monkeypatch,
    native_supports_threshold,
    background_suffix,
    rocm_suffix,
    hugetlb,
    registers,
):
    # The user's glibc.malloc.hugetlb is kept; 0 keeps 4 KiB pages, which
    # compaction moves, so ROCm then keeps hipHostMalloc.
    tunables = f"glibc.malloc.hugetlb={hugetlb}:glibc.malloc.arena_max=4"
    monkeypatch.setenv("GLIBC_TUNABLES", tunables)
    launcher.set_pinned_allocator_default()
    added = (
        (f",{SETTING}" if native_supports_threshold else "")
        + background_suffix
        + (rocm_suffix if registers else "")
    )
    assert os.environ.get("PYTORCH_ALLOC_CONF") == (added.lstrip(",") or None)
    assert os.environ["GLIBC_TUNABLES"] == tunables


@pytest.mark.parametrize(
    "global_mode, per_size, registers",
    [
        ("always madvise [never]", None, False),
        ("always madvise [never]", "always inherit [madvise] never", True),
        ("[always] madvise never", "always [inherit] madvise never", True),
        ("[always] madvise never", "always inherit madvise [never]", False),
    ],
)
def test_rocm_registration_needs_transparent_huge_pages(
    monkeypatch,
    tmp_path,
    native_supports_threshold,
    background_suffix,
    rocm_suffix,
    global_mode,
    per_size,
    registers,
):
    # Without huge pages for the PMD size, registered buffers keep 4 KiB pages
    # and ROCm keeps hipHostMalloc. The per-size policy overrides the global.
    _set_thp(monkeypatch, tmp_path, global_mode, per_size)
    launcher.set_pinned_allocator_default()
    added = (
        (f",{SETTING}" if native_supports_threshold else "")
        + background_suffix
        + (rocm_suffix if registers else "")
    )
    assert os.environ.get("PYTORCH_ALLOC_CONF") == (added.lstrip(",") or None)
    assert ("GLIBC_TUNABLES" in os.environ) == bool(registers and rocm_suffix)


@pytest.mark.parametrize("release, registers", [("6.1.0", True), ("5.15.0-91", False)])
def test_rocm_registration_needs_madv_collapse(
    monkeypatch,
    tmp_path,
    native_supports_threshold,
    background_suffix,
    rocm_suffix,
    release,
    registers,
):
    # A kernel before Linux 6.1 cannot collapse the 4 KiB pages glibc leaves in
    # registered buffers, so ROCm keeps hipHostMalloc.
    _set_kernel_release(monkeypatch, tmp_path, release)
    launcher.set_pinned_allocator_default()
    added = (
        (f",{SETTING}" if native_supports_threshold else "")
        + background_suffix
        + (rocm_suffix if registers else "")
    )
    assert os.environ.get("PYTORCH_ALLOC_CONF") == (added.lstrip(",") or None)
    assert ("GLIBC_TUNABLES" in os.environ) == bool(registers and rocm_suffix)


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
    monkeypatch, native_supports_threshold, background_suffix, rocm_suffix
):
    monkeypatch.setenv(KEYS[0], "max_split_size_mb:64")
    monkeypatch.setenv(KEYS[1], "max_split_size_mb:128")
    monkeypatch.setenv(KEYS[2], "max_split_size_mb:256")
    launcher.set_pinned_allocator_default()
    suffix = (
        (f",{SETTING}" if native_supports_threshold else "")
        + background_suffix
        + rocm_suffix
    )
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


def test_fresh_workers_can_allocate_after_launcher_default(
    native_supports_threshold, rocm_suffix
):
    # Load the standalone launcher directly to measure its CUDA initialization.
    # The legacy variable also reproduces the failure on older native parsers.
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
set_pinned_allocator_default()
assert not torch.cuda.is_initialized(), "Launcher initialized CUDA"
pid = os.fork()
if pid == 0:
    tensor = torch.ones(1, device="cuda")
    assert tensor.item() == 1
    settings = torch.cuda.memory._snapshot()["allocator_settings"]
    assert settings["max_split_size"] == 64 * 1024 * 1024
    if os.environ["EXPECT_PINNED_THRESHOLD"] == "1":
        assert settings["max_round_threshold"] == 1024 * 1024 * 1024
    if os.environ["EXPECT_HOST_REGISTER"] == "1":
        assert settings.get("pinned_use_cuda_host_register", settings.get("pinned_use_hip_host_register"))
        assert settings["pinned_num_register_threads"] == 64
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
if os.environ["EXPECT_HOST_REGISTER"] == "1":
    assert settings.get("pinned_use_cuda_host_register", settings.get("pinned_use_hip_host_register"))
    assert settings["pinned_num_register_threads"] == 64
staged = tensor.to("cpu", non_blocking=True)
torch.cuda.synchronize()
assert staged.item() == 1
del staged
assert torch.empty(1, pin_memory=True).is_pinned()
if os.environ["EXPECT_HOST_REGISTER"] == "1":
    # A registered buffer's mapping must be eligible for huge pages.
    buffer = torch.empty(64 << 20, dtype=torch.uint8, pin_memory=True)
    pointer, inside, eligible = buffer.data_ptr(), False, None
    with open("/proc/self/smaps") as smaps:
        for line in smaps:
            fields = line.split()
            if "-" in fields[0] and not fields[0].endswith(":"):
                low, high = (int(x, 16) for x in fields[0].split("-"))
                inside = low <= pointer < high
            elif inside and fields[0] == "THPeligible:":
                eligible = fields[1]
    assert eligible == "1", eligible
"""
result = os.spawnve(os.P_WAIT, sys.executable,
    [sys.executable, "-c", worker],
    os.environ)
assert result == 0
print(json.dumps({"fork": "passed", "fresh_process": "passed"}))
'''
    result = subprocess.run(
        [sys.executable, "-c", code, launcher.__file__],
        env=dict(
            os.environ,
            EXPECT_PINNED_THRESHOLD=str(int(native_supports_threshold)),
            EXPECT_HOST_REGISTER=str(
                int(
                    bool(rocm_suffix)
                    and not HOST_NUMA_BALANCING
                    and HOST_THP
                    and HOST_MADV_COLLAPSE
                )
            ),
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


def _thp_enabled():
    with open("/proc/self/status") as status:
        return dict(line.split(":", 1) for line in status)["THP_enabled"].strip() == "1"


@pytest.fixture
def thp_on():
    if not _thp_enabled():
        pytest.skip("this process started with huge pages off")


@pytest.mark.parametrize(
    ("hip", "tunables", "inside"),
    [
        ("7.2", "glibc.malloc.hugetlb=1", False),
        ("7.2", "glibc.malloc.hugetlb=0", True),
        ("7.2", "glibc.malloc.hugetlb=1:glibc.malloc.hugetlb=0", True),
        (None, "glibc.malloc.hugetlb=1", True),
    ],
)
def test_rocm_small_pages_only_in_the_block(monkeypatch, thp_on, hip, tunables, inside):
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setenv("GLIBC_TUNABLES", tunables)
    with pytest.raises(ValueError), launcher.rocm_small_pages():
        assert _thp_enabled() == inside
        raise ValueError
    assert _thp_enabled()


def test_rocm_small_pages_goes_on_when_prctl_is_denied(monkeypatch, thp_on):
    def denied(state):
        raise PermissionError

    monkeypatch.setattr(torch.version, "hip", "7.2")
    monkeypatch.setenv("GLIBC_TUNABLES", "glibc.malloc.hugetlb=1")
    monkeypatch.setattr(launcher, "set_thp_disabled", denied)
    with launcher.rocm_small_pages():
        assert _thp_enabled()


def test_rocm_small_pages_keeps_an_earlier_state(monkeypatch, thp_on):
    monkeypatch.setattr(torch.version, "hip", "7.2")
    monkeypatch.setenv("GLIBC_TUNABLES", "glibc.malloc.hugetlb=1")
    before = process.set_thp_disabled(1)
    try:
        with launcher.rocm_small_pages():
            assert not _thp_enabled()
        assert not _thp_enabled()
    finally:
        process.set_thp_disabled(before)
    assert _thp_enabled()


def test_set_thp_disabled_passes_the_flags_back(monkeypatch):
    calls = []
    libc = SimpleNamespace(
        prctl=lambda *args: calls.append(args) or 3 * (args[0] == 42)
    )
    monkeypatch.setattr(process, "_libc", libc)
    assert process.set_thp_disabled(1) == 3
    process.set_thp_disabled(3)
    assert [args for args in calls if args[0] == 41] == [
        (41, 1, 0, 0, 0),
        (41, 1, 2, 0, 0),
    ]
