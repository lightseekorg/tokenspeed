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

"""One Kimi-K3 KDA layer's decode-verify front on gfx950 (``kernel.py``)."""

from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.kda_front.kernel import (
    HEAD_DIM,
    HIDDEN,
    MAX_ROWS,
    MIN_ROWS,
    KdaFrontWorkspace,
    gluon_kimi_k3_kda_front_gfx950,
    kda_front_supported,
    kda_front_workspace_sizes,
    launch_gluon_kimi_k3_kda_front_gfx950,
)

__all__ = [
    "HEAD_DIM",
    "HIDDEN",
    "MAX_ROWS",
    "MIN_ROWS",
    "KdaFrontWorkspace",
    "gluon_kimi_k3_kda_front_gfx950",
    "kda_front_supported",
    "kda_front_workspace_sizes",
    "launch_gluon_kimi_k3_kda_front_gfx950",
]
