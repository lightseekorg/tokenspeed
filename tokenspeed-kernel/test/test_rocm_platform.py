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

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import tokenspeed_kernel.platform as platform_module
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement


@pytest.fixture
def detect_amd():
    def detect(arch):
        props = SimpleNamespace(
            gcnArchName=arch,
            name="AMD GPU",
            total_memory=32 * 1024**3,
            multi_processor_count=32,
            max_shared_memory_per_block=64 * 1024,
        )
        with (
            patch("torch.cuda.get_device_properties", return_value=props),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.device_count", return_value=1),
            patch.object(
                platform_module, "_get_rocm_runtime_features", return_value=frozenset()
            ),
        ):
            return platform_module._detect_rocm_platform()

    return detect


@pytest.mark.parametrize("suffix", ["", ":sramecc-:xnack-"])
@pytest.mark.parametrize(
    "arch,version,generation",
    [
        ("gfx1100", ArchVersion(11, 0), "RDNA3"),
        ("gfx1151", ArchVersion(11, 5), "RDNA 3.5"),
        ("gfx1201", ArchVersion(12, 0), "RDNA4"),
    ],
)
def test_rdna_detection(detect_amd, arch, version, generation, suffix):
    platform = detect_amd(arch + suffix)
    assert platform.is_amd
    assert platform.arch_version == version
    assert platform.generation_name == generation
    assert platform.is_rdna4 == (arch == "gfx1201")
    assert platform.sm_features == frozenset()
    assert platform.max_shared_memory_per_sm == 64 * 1024
    assert platform.interconnect.topology == "single_gpu"
    assert not platform.is_cdna4
    assert not platform.is_cdna5
    assert not platform.is_cdna4_plus
    assert not platform.is_cdna5_plus


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1151", "gfx1201"])
def test_rdna_uses_portable_capabilities(detect_amd, arch):
    platform = detect_amd(arch)
    assert platform.is_rdna
    assert CapabilityRequirement(vendors=frozenset({"amd"})).satisfied_by(platform)
    assert CapabilityRequirement(
        vendors=frozenset({"amd"}), min_arch_version=ArchVersion(12, 0)
    ).satisfied_by(platform) == (arch == "gfx1201")
    for feature in (
        "tensor_core:f16",
        "tensor_core:f8",
        "tensor_core:f4",
        "memory:async_copy",
    ):
        assert not CapabilityRequirement(
            required_features=frozenset({feature})
        ).satisfied_by(platform)
    for version in (ArchVersion(9, 5), ArchVersion(12, 5)):
        assert not CapabilityRequirement(
            min_arch_version=version, max_arch_version=version
        ).satisfied_by(platform)


@pytest.mark.parametrize(
    "arch,version,generation,cdna5",
    [
        ("gfx950", ArchVersion(9, 5), "CDNA4", False),
        ("gfx1250", ArchVersion(12, 5), "CDNA5", True),
    ],
)
def test_cdna_detection_is_preserved(detect_amd, arch, version, generation, cdna5):
    platform = detect_amd(arch)
    assert platform.arch_version == version
    assert platform.generation_name == generation
    assert platform.is_cdna4_plus
    assert platform.is_cdna5_plus == cdna5
    assert not platform.is_rdna
    assert platform.sm_features == frozenset(
        {"tensor_core:f16", "tensor_core:f8", "tensor_core:f4", "memory:async_copy"}
    )


@pytest.mark.parametrize(
    "arch,own_version,other_version",
    [
        ("gfx1100", ArchVersion(11, 0), ArchVersion(11, 5)),
        ("gfx1151", ArchVersion(11, 5), ArchVersion(11, 0)),
        ("gfx1151", ArchVersion(11, 5), ArchVersion(12, 0)),
        ("gfx1201", ArchVersion(12, 0), ArchVersion(11, 5)),
        ("gfx1100", ArchVersion(11, 0), ArchVersion(12, 0)),
        ("gfx1201", ArchVersion(12, 0), ArchVersion(11, 0)),
    ],
)
def test_rdna_generation_kernels_stay_separate(
    detect_amd, arch, own_version, other_version
):
    # Kernels pinned to one RDNA generation, such as the gfx120x Gluon GEMMs,
    # must not be selected on a different generation.
    platform = detect_amd(arch)
    amd = frozenset({"amd"})
    assert CapabilityRequirement(
        vendors=amd, min_arch_version=own_version, max_arch_version=own_version
    ).satisfied_by(platform)
    assert not CapabilityRequirement(
        vendors=amd, min_arch_version=other_version, max_arch_version=other_version
    ).satisfied_by(platform)


@pytest.mark.parametrize("arch", ["gfx1150", "gfx9999"])
def test_unknown_amd_architecture_is_rejected(detect_amd, arch):
    with pytest.raises(
        RuntimeError, match=f"unsupported AMD GPU architecture '{arch}'"
    ):
        detect_amd(arch)
