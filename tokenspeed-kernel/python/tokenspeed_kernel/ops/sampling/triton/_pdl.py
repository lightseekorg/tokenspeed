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

"""Programmatic dependent launch (PDL) for sampling Triton kernels."""

from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import pdl_enabled


@triton.jit
def wait_for_predecessor(enable_pdl: tl.constexpr):
    """With PDL, wait for the preceding kernel and release the next one.

    A kernel calls this before its first global memory access, so a successor
    launched early never reads or overwrites data still in use.
    """
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()


def pdl_launch_options() -> tuple[bool, dict[str, bool]]:
    """Return the ``enable_pdl`` constexpr and launch options for this process.

    Returns:
        ``(enable_pdl, launch_options)``: whether kernels launch with PDL, and
        the keyword arguments that request it from the Triton launcher.
    """
    enable_pdl = pdl_enabled()
    return enable_pdl, ({"launch_pdl": True} if enable_pdl else {})
