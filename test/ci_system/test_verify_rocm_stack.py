import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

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


ROCM_MOONCAKE = "0.3.13.post20261119+rocm7.2"


@pytest.mark.parametrize(
    "installed",
    # The pinned build; another ROCm build; PyPI's CUDA wheel of the same
    # and of a newer post-release; nothing installed.
    [
        ROCM_MOONCAKE,
        "0.3.13.post20261119+rocm7.1",
        "0.3.13.post20261119",
        "0.3.13.post20261201",
        None,
    ],
)
def test_mooncake_requires_the_pinned_rocm_build(tmp_path, installed):
    if installed is not None:
        write_distribution(tmp_path, "tokenspeed-mooncake", installed)

    result = run_checker(tmp_path, "mooncake", ROCM_MOONCAKE)

    assert (result.returncode == 0) == (installed == ROCM_MOONCAKE), result.stderr
    if result.returncode:
        expected = (
            f"tokenspeed-mooncake: expected {ROCM_MOONCAKE}, "
            f"found {installed or 'missing'}"
        )
        assert expected in result.stderr


def test_mooncake_rejects_a_public_version_pin(tmp_path):
    # A pin without the local tag would accept PyPI's CUDA wheel.
    write_distribution(tmp_path, "tokenspeed-mooncake", "0.3.13.post20261119")

    result = run_checker(tmp_path, "mooncake", "0.3.13.post20261119")

    assert result.returncode == 1
    assert (
        "tokenspeed-mooncake: pin 0.3.13.post20261119 must include the local "
        "build tag" in result.stderr
    )
