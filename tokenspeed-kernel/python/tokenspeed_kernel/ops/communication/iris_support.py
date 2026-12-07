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

"""Which devices build TokenSpeed's Iris kernels, importable without Gluon.

The runtime asks this before it touches the Iris modules, which need Gluon
and so cannot be imported on every platform. The Iris policy table
asserts at import that it covers exactly ``IRIS_ARCHES``.
"""

from tokenspeed_kernel.platform import ArchVersion, PlatformInfo

# Architectures with an IrisArchPolicy (_iris/all_reduce.py).
IRIS_ARCHES = frozenset({ArchVersion(9, 5), ArchVersion(12, 5)})


def iris_kernels_supported(platform: PlatformInfo) -> bool:
    """Whether Iris's collective kernels build for ``platform``.

    gfx950 (CDNA4) and gfx1250 (CDNA5), the ``IRIS_ARCHES``.
    """
    return platform.is_amd and platform.arch_version in IRIS_ARCHES
