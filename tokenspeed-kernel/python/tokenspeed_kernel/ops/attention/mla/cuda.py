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

from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.op_profile import (
    OpProfile,
    prepare_half_tensor_metadata,
    profile_function,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.registry import error_fn

flash_mla_sparse_fwd = error_fn
flash_mla_with_kvcache = error_fn
get_mla_metadata = error_fn

if current_platform().is_hopper_plus and has_optional_package("flash_mla"):
    from flash_mla import (
        flash_mla_sparse_fwd,
        flash_mla_with_kvcache,
        get_mla_metadata,
    )

    # Preserve the vendor's signature, optional arguments and return values.
    flash_mla_with_kvcache = profile_function(
        "attention",
        "mla_decode",
        implementation="flashmla_decode",
        profile=OpProfile(
            "flashmla_decode.v1",
            scalar_args=("head_dim_v", "causal", "is_fp8_kvcache"),
            integer_tensor_args=("cache_seqlens",),
            metadata_preparer=prepare_half_tensor_metadata,
        ),
    )(flash_mla_with_kvcache)


__all__ = ["flash_mla_sparse_fwd", "flash_mla_with_kvcache", "get_mla_metadata"]
