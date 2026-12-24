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

"""The Gluon-free Iris support checks match the Iris architecture tables."""

import subprocess
import sys

import pytest
from iris_dist_utils import require_iris


def test_iris_support_imports_without_the_iris_modules():
    """The runtime may ask before importing Iris, which needs Gluon."""
    probe = (
        "import sys, tokenspeed_kernel.ops.communication.iris_support; "
        "print(any(m.startswith('tokenspeed_kernel.ops.communication._iris') "
        "or m == 'tokenspeed_kernel.ops.communication.iris' for m in sys.modules))"
    )
    loaded = subprocess.run(
        [sys.executable, "-c", probe], check=True, capture_output=True, text=True
    ).stdout.split()[-1]
    assert loaded == "False"


def test_iris_support_set_matches_the_policy_table():
    require_iris()
    from tokenspeed_kernel.ops.communication import iris_support
    from tokenspeed_kernel.ops.communication._iris import all_reduce
    from tokenspeed_kernel.ops.communication._iris.kimi_k3 import allreduce_sharded

    assert set(all_reduce._IRIS_ARCH_POLICIES) == iris_support.IRIS_ARCHES
    assert set(allreduce_sharded._K3_LAUNCHES) == iris_support.K3_ARCHES


@pytest.mark.parametrize(
    ("vendor", "arch", "supported"),
    (
        ("amd", (9, 5), True),
        ("amd", (12, 5), True),
        ("amd", (9, 4), False),
        ("amd", (12, 6), False),
        ("nvidia", (12, 5), False),
    ),
)
def test_iris_support_follows_the_architecture_sets(vendor, arch, supported):
    from dataclasses import replace

    from tokenspeed_kernel.ops.communication import iris_support
    from tokenspeed_kernel.platform import ArchVersion, current_platform

    platform = replace(
        current_platform(), vendor=vendor, arch_version=ArchVersion(*arch)
    )
    assert iris_support.iris_kernels_supported(platform) is supported
    assert iris_support.k3_kernels_supported(platform) is supported
