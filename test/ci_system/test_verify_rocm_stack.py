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

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from packaging.requirements import Requirement

CHECKER = Path(__file__).with_name("verify_rocm_stack.py")


def write_distribution(root: Path, name: str, version: str) -> None:
    normalized = re.sub(r"[-_.]+", "_", name)
    dist_info = root / f"{normalized}-{version}.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    )


def run_checker(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(root)}
    return subprocess.run(
        [sys.executable, "-S", str(CHECKER), *args],
        env=env,
        capture_output=True,
        text=True,
    )


def populate_mi450_stack(root: Path, rocm_version: str) -> None:
    versions = {
        "uv": "0.9.26",
        "pytest": "9.2.0",
        "pytest-reportlog": "1.0.0",
        "pytest-timeout": "2.4.0",
        "pytest-xdist": "3.8.0",
        "rocm": rocm_version,
        "rocm-sdk-core": rocm_version,
        "rocm-sdk-devel": rocm_version,
        "rocm-sdk-libraries": rocm_version,
        "rocm-sdk-device-gfx1250": rocm_version,
    }
    for name, version in versions.items():
        write_distribution(root, name, version)


@pytest.mark.parametrize("rocm_version", ["10.3.0a20261107", "10.3.0a20261108"])
def test_mi450_sdk_requires_the_exact_rocm_nightly(tmp_path, rocm_version):
    populate_mi450_stack(tmp_path, rocm_version)

    result = run_checker(tmp_path, "mi450-sdk", "0.9.26", "10.3.0a20261107")

    assert (result.returncode == 0) == (rocm_version == "10.3.0a20261107")
    if result.returncode:
        assert "expected 10.3.0a20261107" in result.stderr


def populate_torch_stack(
    root: Path, torch_version: str, torchvision_version: str
) -> None:
    (root / "torch.py").write_text(f'__version__ = "{torch_version}"\n')
    (root / "torchvision.py").write_text(f'__version__ = "{torchvision_version}"\n')
    write_distribution(root, "amd-torch-device-gfx1250", torch_version)


@pytest.mark.parametrize("installed_tag", ["rocm7.2", "rocm7.1", "cpu"])
def test_torch_reuses_only_the_pinned_build(tmp_path, installed_tag):
    populate_torch_stack(tmp_path, f"2.14.0+{installed_tag}", f"0.29.0+{installed_tag}")

    result = run_checker(tmp_path, "torch", "2.14.0+rocm7.2", "0.29.0+rocm7.2", "")

    assert (result.returncode == 0) == (installed_tag == "rocm7.2"), result.stderr
    if result.returncode:
        expected = f"torch: expected 2.14.0+rocm7.2, found 2.14.0+{installed_tag}"
        assert expected in result.stderr


def test_torch_rejects_a_public_version_pin(tmp_path):
    populate_torch_stack(tmp_path, "2.14.0+rocm7.2", "0.29.0+rocm7.2")

    result = run_checker(tmp_path, "torch", "2.14.0", "0.29.0", "")

    assert result.returncode == 1
    for pin in ("torch: pin 2.14.0", "torchvision: pin 0.29.0"):
        assert f"{pin} must include the local build tag" in result.stderr


def test_torch_requires_an_exact_local_version_and_device_package(tmp_path):
    populate_torch_stack(
        tmp_path,
        "2.14.0+rocm10.3.0a20261107",
        "0.29.0+rocm10.3.0a20261107",
    )

    result = run_checker(
        tmp_path,
        "torch",
        "2.14.0+rocm10.3.0a20261108",
        "0.29.0+rocm10.3.0a20261108",
        "amd-torch-device-gfx1250==2.14.0+rocm10.3.0a20261108",
    )

    assert result.returncode == 1
    assert "torch: expected 2.14.0+rocm10.3.0a20261108" in result.stderr
    assert "amd-torch-device-gfx1250" in result.stderr


ROCM_MOONCAKE = "0.3.13.post20261119"
KERNEL_ROCM_REQUIREMENTS = (
    CHECKER.parents[2] / "tokenspeed-kernel/python/requirements/rocm-thirdparty.txt"
)


def write_rocm_requirements(root: Path, *lines: str) -> Path:
    path = root / "rocm-thirdparty.txt"
    path.write_text("".join(f"{line}\n" for line in lines))
    return path


@pytest.mark.parametrize(
    "installed",
    # The pinned release; a newer release; nothing installed.
    [ROCM_MOONCAKE, "0.3.13.post20261201", None],
)
def test_mooncake_requires_the_pinned_rocm_distribution(tmp_path, installed):
    requirements = write_rocm_requirements(
        tmp_path,
        "tokenspeed-kernel-amd>=0.1.4",
        "# Mooncake's ROCm build.",
        f"tokenspeed-mooncake-rocm=={ROCM_MOONCAKE}",
    )
    if installed is not None:
        write_distribution(tmp_path, "tokenspeed-mooncake-rocm", installed)

    result = run_checker(tmp_path, "mooncake", str(requirements))

    assert (result.returncode == 0) == (installed == ROCM_MOONCAKE), result.stderr
    if result.returncode:
        expected = (
            f"tokenspeed-mooncake-rocm: expected {ROCM_MOONCAKE}, "
            f"found {installed or 'missing'}"
        )
        assert expected in result.stderr


@pytest.mark.parametrize("rocm_installed", [True, False])
@pytest.mark.parametrize(
    "twin",
    # PyPI's CUDA build, and a former ROCm nightly build under the same name.
    [ROCM_MOONCAKE, "0.3.13.post20261119+rocm7.2"],
)
def test_mooncake_rejects_tokenspeed_mooncake(tmp_path, twin, rocm_installed):
    # Both distributions install the mooncake package, so either version of
    # tokenspeed-mooncake overwrites or replaces the ROCm build's files.
    requirements = write_rocm_requirements(
        tmp_path, f"tokenspeed-mooncake-rocm=={ROCM_MOONCAKE}"
    )
    if rocm_installed:
        write_distribution(tmp_path, "tokenspeed-mooncake-rocm", ROCM_MOONCAKE)
    write_distribution(tmp_path, "tokenspeed-mooncake", twin)

    result = run_checker(tmp_path, "mooncake", str(requirements))

    assert result.returncode == 1
    assert f"tokenspeed-mooncake {twin} must not be installed" in result.stderr
    assert ("tokenspeed-mooncake-rocm: expected" in result.stderr) != rocm_installed


@pytest.mark.parametrize(
    "pin",
    # No ROCm pin, only the CUDA build's; a range instead of an exact pin.
    [
        f"tokenspeed-mooncake=={ROCM_MOONCAKE}",
        f"tokenspeed-mooncake-rocm>={ROCM_MOONCAKE}",
    ],
)
def test_mooncake_requires_an_exact_rocm_pin(tmp_path, pin):
    requirements = write_rocm_requirements(tmp_path, pin)
    write_distribution(tmp_path, "tokenspeed-mooncake-rocm", ROCM_MOONCAKE)

    result = run_checker(tmp_path, "mooncake", str(requirements))

    assert result.returncode == 1
    assert "must pin tokenspeed-mooncake-rocm==<version>" in result.stderr


def test_mooncake_accepts_the_kernel_rocm_pin(tmp_path):
    # The ROCm installs pass the kernel's requirements file itself.
    pins = [
        Requirement(line)
        for line in KERNEL_ROCM_REQUIREMENTS.read_text().splitlines()
        if line.startswith("tokenspeed-mooncake")
    ]
    assert [pin.name for pin in pins] == ["tokenspeed-mooncake-rocm"]
    (specifier,) = pins[0].specifier
    assert specifier.operator == "=="
    write_distribution(tmp_path, "tokenspeed-mooncake-rocm", specifier.version)

    result = run_checker(tmp_path, "mooncake", str(KERNEL_ROCM_REQUIREMENTS))

    assert result.returncode == 0, result.stderr
