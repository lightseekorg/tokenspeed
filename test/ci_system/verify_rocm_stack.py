#!/usr/bin/env python3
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

"""Verify installed ROCm CI package stacks against their pins."""

import importlib
import importlib.metadata
import re
import sys
from pathlib import Path


def _installed_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _require_exact(errors: list[str], distribution: str, expected: str) -> None:
    actual = _installed_version(distribution)
    if actual != expected:
        errors.append(
            f"{distribution}: expected {expected}, found {actual or 'missing'}"
        )


def _verify_mi450_sdk(uv_version: str, rocm_version: str) -> list[str]:
    errors: list[str] = []
    _require_exact(errors, "uv", uv_version)
    for distribution in (
        "rocm",
        "rocm-sdk-core",
        "rocm-sdk-devel",
        "rocm-sdk-libraries",
        "rocm-sdk-device-gfx1250",
    ):
        _require_exact(errors, distribution, rocm_version)

    pytest_version = _installed_version("pytest")
    match = re.match(r"(\d+)", pytest_version or "")
    if match is None or int(match.group(1)) < 9:
        errors.append(f"pytest: expected >=9, found {pytest_version or 'missing'}")
    for distribution in ("pytest-reportlog", "pytest-timeout", "pytest-xdist"):
        if _installed_version(distribution) is None:
            errors.append(f"{distribution}: missing")
    return errors


def _verify_torch(
    torch_version: str, torchvision_version: str, device_requirement: str
) -> list[str]:
    errors: list[str] = []
    for module_name, expected in (
        ("torch", torch_version),
        ("torchvision", torchvision_version),
    ):
        # A public version such as 2.14.0 is shared by the ROCm, CUDA, and CPU
        # builds, so only the local tag (+rocm7.2) identifies the stack.
        if "+" not in expected:
            errors.append(
                f"{module_name}: pin {expected} must include the local build "
                "tag, such as +rocm7.2"
            )
            continue
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            errors.append(f"{module_name}: import failed: {exc}")
            continue
        actual = getattr(module, "__version__", "")
        if actual != expected:
            errors.append(f"{module_name}: expected {expected}, found {actual}")

    if device_requirement:
        distribution, separator, expected = device_requirement.partition("==")
        if not separator or not distribution or not expected:
            errors.append(
                f"device package must be an exact requirement: {device_requirement}"
            )
        else:
            _require_exact(errors, distribution, expected)
    return errors


def _pinned_version(requirements_path: Path, distribution: str) -> str | None:
    # The version of a plain `name==version` line. The checker uses only the
    # standard library, so it does not parse other requirement forms.
    for line in requirements_path.read_text(encoding="utf-8").splitlines():
        requirement = line.split("#", 1)[0].strip()
        match = re.fullmatch(r"([A-Za-z0-9._-]+)\s*==\s*(\S+)", requirement)
        if match and re.sub(r"[-_.]+", "-", match[1]).lower() == distribution:
            return match[2]
    return None


def _verify_mooncake(requirements_path: str) -> list[str]:
    # Both Mooncake builds install the same mooncake package, so check
    # distributions: the module cannot tell them apart.
    expected = _pinned_version(Path(requirements_path), "tokenspeed-mooncake-rocm")
    if expected is None:
        return [f"{requirements_path} must pin tokenspeed-mooncake-rocm==<version>"]
    errors: list[str] = []
    _require_exact(errors, "tokenspeed-mooncake-rocm", expected)
    twin_version = _installed_version("tokenspeed-mooncake")
    if twin_version is not None:
        errors.append(
            f"tokenspeed-mooncake {twin_version} must not be installed: it "
            "provides the same mooncake package as tokenspeed-mooncake-rocm; "
            "uninstall both, then reinstall only tokenspeed-mooncake-rocm"
        )
    return errors


def main(argv: list[str]) -> int:
    if len(argv) == 4 and argv[1] == "mi450-sdk":
        errors = _verify_mi450_sdk(argv[2], argv[3])
    elif len(argv) == 5 and argv[1] == "torch":
        errors = _verify_torch(argv[2], argv[3], argv[4])
    elif len(argv) == 3 and argv[1] == "mooncake":
        errors = _verify_mooncake(argv[2])
    else:
        print(
            "usage: verify_rocm_stack.py mi450-sdk <uv-version> <rocm-version>\n"
            "   or: verify_rocm_stack.py torch <torch-version> "
            "<torchvision-version> <device-requirement>\n"
            "   or: verify_rocm_stack.py mooncake <rocm-thirdparty.txt>",
            file=sys.stderr,
        )
        return 2

    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
