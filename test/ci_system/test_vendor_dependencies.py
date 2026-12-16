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

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENDOR_VERSION = "3.9.10.post20261216"


def _read_vendor_pins(path: Path) -> dict[str, str]:
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith(("tokenspeed-proton", "tokenspeed-triton")):
            continue
        name, separator, version = line.partition("==")
        assert separator, f"{path}: vendor requirements must be exact-pinned"
        pins[name] = version
    return pins


def test_vendor_dependency_pins_are_consistent() -> None:
    expected = {
        "tokenspeed-proton": VENDOR_VERSION,
        "tokenspeed-triton": VENDOR_VERSION,
    }
    requirements = ROOT / "tokenspeed-kernel/python/requirements"

    assert _read_vendor_pins(requirements / "cuda.txt") == expected
    assert _read_vendor_pins(requirements / "rocm.txt") == expected

    triton_pin = f"tokenspeed-triton=={VENDOR_VERSION}"
    for project in ("tokenspeed-kernel-amd", "tokenspeed-mla"):
        pyproject = (ROOT / project / "pyproject.toml").read_text(encoding="utf-8")
        assert f'"{triton_pin}",' in pyproject
