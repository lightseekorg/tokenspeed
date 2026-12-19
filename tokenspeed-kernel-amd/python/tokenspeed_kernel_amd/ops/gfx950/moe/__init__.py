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

"""gfx950 mixture-of-experts kernels."""

from tokenspeed_kernel_amd.ops.gfx950.moe.expert_norm_combine import (
    launch_gluon_expert_norm_combine_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.finalize import (
    launch_gluon_moe_finalize_add_shared_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.relu2_routes import (
    launch_gluon_relu2_moe_routes_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.relu2_routes_plan import (
    plan_relu2_routes_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.router_gemv import (
    launch_gluon_router_sqrt_softplus_topk_gemv_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.softmax_topk import (
    launch_gluon_softmax_topk_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.sqrt_softplus_topk import (
    launch_gluon_sqrt_softplus_topk_gfx950,
)

__all__ = [
    "launch_gluon_expert_norm_combine_gfx950",
    "launch_gluon_moe_finalize_add_shared_gfx950",
    "launch_gluon_relu2_moe_routes_gfx950",
    "launch_gluon_router_sqrt_softplus_topk_gemv_gfx950",
    "launch_gluon_softmax_topk_gfx950",
    "launch_gluon_sqrt_softplus_topk_gfx950",
    "plan_relu2_routes_gfx950",
]
