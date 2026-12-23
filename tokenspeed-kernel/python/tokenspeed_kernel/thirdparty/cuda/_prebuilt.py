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

"""Load the CUDA libraries that ``setup.py`` builds into ``objs/``."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import tvm_ffi


def prebuilt_library_path(name: str) -> Path:
    """Return the path ``setup.py`` writes the ``name`` kernel group to."""
    return Path(__file__).resolve().parent / "objs" / name / f"{name}.so"


def load_prebuilt_library(name: str) -> tvm_ffi.Module:
    """Load the ``name`` kernel group's library through TVM FFI.

    Raises:
        RuntimeError: The library has not been built.
    """
    so_path = prebuilt_library_path(name)
    if not so_path.exists():
        raise RuntimeError(
            f"tokenspeed_kernel {name} library not found at {so_path}. "
            "Run `pip install -e tokenspeed-kernel/python/ --no-build-isolation` "
            "from the repository root to build it."
        )
    import tvm_ffi

    return tvm_ffi.load_module(str(so_path))
