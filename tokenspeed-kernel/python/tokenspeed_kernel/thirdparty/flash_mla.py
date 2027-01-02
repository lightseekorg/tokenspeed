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

"""Select the FlashMLA implementation that can read each cache format."""

from types import ModuleType

from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.platform import current_platform

_platform = current_platform()
_can_interleave = _platform.is_blackwell and _platform.arch_version.minor in (0, 3, 7)

legacy: ModuleType | None = None
if _platform.is_hopper_plus and has_optional_package("flash_mla_legacy"):
    import flash_mla_legacy as legacy

# CUDA 12.9 installs the pybind wheel as flash_mla without the stable ABI marker.
_need_pybind = _platform.is_hopper_plus and legacy is None
_probe = _can_interleave or _need_pybind or _platform.is_ascend_950
_primary: ModuleType | None = None
if _probe and has_optional_package("flash_mla"):
    import flash_mla as _primary

_stable = _primary is not None and has_optional_package("flash_mla._build_info")
if _need_pybind and not _stable:
    legacy = _primary

INTERLEAVED_KV = _can_interleave and _stable
_v41 = _primary if INTERLEAVED_KV or _platform.is_ascend_950 else legacy
api = _v41.flash_mla_interface if _v41 is not None else None
fused_api = getattr(_v41, "fused_norm_rope_attn_rope_cast", None)
