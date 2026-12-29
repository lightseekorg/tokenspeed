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

from __future__ import annotations

import argparse
import platform
import re
import sys
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement

JIT_CACHE_DIST = "flashinfer-jit-cache"
FLASHINFER_PYTHON_DIST = "flashinfer-python"
_QUERY_INSTALLED = object()


def read_exact_pin(requirements_path: Path, package: str) -> str:
    pattern = re.compile(rf"^\s*{re.escape(package)}==([^#\s]+)")
    for line in requirements_path.read_text().splitlines():
        match = pattern.match(line)
        if match:
            return match.group(1)
    raise ValueError(f"{package} exact pin not found in {requirements_path}")


def installed_distribution_version(distribution: str = JIT_CACHE_DIST) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def jit_cache_dependencies_satisfied() -> bool:
    try:
        requirements = metadata.requires(JIT_CACHE_DIST) or []
    except metadata.PackageNotFoundError:
        return False
    for spec in requirements:
        requirement = Requirement(spec)
        if requirement.marker and not requirement.marker.evaluate():
            continue
        installed = installed_distribution_version(requirement.name)
        print(f"Installed {requirement.name}=={installed}", file=sys.stderr)
        if installed is None or installed not in requirement.specifier:
            return False
    return True


def expected_jit_cache_version(flashinfer_version: str, cuda_index: str) -> str:
    return f"{flashinfer_version}+cu{cuda_index}"


def release_tag(flashinfer_version: str) -> str:
    """GitHub release tag: vX.Y.Z[rcN], or nightly-vX.Y.Z-YYYYMMDD for
    nightly versions of the form X.Y.Z.devYYYYMMDD."""
    match = re.fullmatch(r"(\d+\.\d+\.\d+)\.dev(\d{8})", flashinfer_version)
    if match:
        return f"nightly-v{match.group(1)}-{match.group(2)}"
    return f"v{flashinfer_version}"


def default_platform_tag() -> str:
    return f"manylinux_2_28_{platform.machine()}"


def jit_cache_wheel_url(
    flashinfer_version: str,
    cuda_index: str,
    *,
    platform_tag: str | None = None,
) -> str:
    if platform_tag is None:
        platform_tag = default_platform_tag()
    wheel = (
        f"flashinfer_jit_cache-{flashinfer_version}+cu{cuda_index}"
        f"-cp39-abi3-{platform_tag}.whl"
    )
    return (
        "https://github.com/flashinfer-ai/flashinfer/releases/download/"
        f"{release_tag(flashinfer_version)}/{wheel}"
    )


def install_url_if_needed(
    requirements_path: Path,
    cuda_index: str,
    installed_version: str | None | object = _QUERY_INSTALLED,
) -> tuple[str | None, str, str | None]:
    flashinfer_version = read_exact_pin(requirements_path, FLASHINFER_PYTHON_DIST)
    expected_version = expected_jit_cache_version(flashinfer_version, cuda_index)
    current_version = (
        installed_distribution_version()
        if installed_version is _QUERY_INSTALLED
        else installed_version
    )
    if current_version == expected_version and jit_cache_dependencies_satisfied():
        return None, expected_version, current_version
    return (
        jit_cache_wheel_url(flashinfer_version, cuda_index),
        expected_version,
        current_version,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requirements", type=Path, required=True)
    parser.add_argument("--cuda-index", required=True)
    args = parser.parse_args(argv)

    url, expected_version, installed_version = install_url_if_needed(
        args.requirements,
        args.cuda_index,
    )
    if url is None:
        print(
            f"{JIT_CACHE_DIST} {installed_version} already matches "
            f"{expected_version}",
            file=sys.stderr,
        )
        return 0

    current = installed_version or "not installed"
    print(
        f"{JIT_CACHE_DIST} {current} or its dependencies do not match "
        f"{expected_version}; installing matching wheel and dependencies",
        file=sys.stderr,
    )
    print(url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
