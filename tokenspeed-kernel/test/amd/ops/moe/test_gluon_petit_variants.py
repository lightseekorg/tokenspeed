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

"""CPU checks of the Gluon Petit kernel-variant enumeration startup compiles.

Imports only the vendored ``petit_kernel`` package (no device needed).
"""

import pytest
from tokenspeed_kernel.thirdparty.gluon_petit import petit_kernel as pk


def _config(world_size: int, num_experts: int, top_k: int, capacity: int):
    # DSv4.1 Flash (384 experts, top 6) and its DSpark draft (128, top 3).
    return pk.MegaMoeConfig(
        world_size=world_size,
        num_experts=num_experts,
        topk=top_k,
        model_dim=5120,
        activation=pk.MegaMoeActivation.mxfp4,
        activation_function=pk.MegaMoeActivationFunction("silu_clamped"),
        stages=pk.MegaMoeStages.two_stage,
        inter_dim=2560,
        has_bias=False,
        max_tokens_per_rank=capacity,
    )


@pytest.mark.parametrize(
    "experts,top_k,expected",
    [
        # Target: m32 up to 479 rows, m64/w4 at 480-1007 (cta192 below 512),
        # m64/w8 from 1008, each in Triton's 1 / multiple-of-16 / other class.
        (384, 6, (0, 1, 2, 480, 481, 512, 513, 1008, 1009)),
        # Draft: cta128 below 12 rows, cta64 below 24, m64/w4 at 352-703,
        # m64/w8 from 704.
        (128, 3, (0, 1, 2, 12, 16, 24, 32, 352, 353, 704, 705)),
    ],
)
@pytest.mark.parametrize("capacity", [1024, 4096, 7808])
def test_ep4_dsv41_variant_counts(experts, top_k, expected, capacity) -> None:
    config = _config(4, experts, top_k, capacity)
    assert config.variant_token_counts(reduce_routes=True) == expected


def test_prefill_tail_variant_is_compiled() -> None:
    # A 50,000-token prompt leaves an 848-row prefill tail at 1,024, 2,048 and
    # 4,096-token chunks; its m64/w4 stage-1 variant compiled for 27-28 s
    # inside a serving step before startup compiled every variant.
    config = _config(4, 384, 6, 4096)
    assert config.variant_key(848, reduce_routes=True) == (
        "cta56",
        "m64_w4",
        "div16",
        "within_2gb",
    )
    assert config.variant_key(848, reduce_routes=True) in {
        config.variant_key(n, reduce_routes=True)
        for n in config.variant_token_counts(reduce_routes=True)
    }


def test_routes_beyond_2gb_are_compiled() -> None:
    # Routes are [num_tokens, 6, 5120] BF16, past 2^31 - 1 bytes from 34,953
    # rows, where Triton on AMD compiles a separate combine kernel. Reduced
    # rows stay within 2 GiB at this capacity.
    config = _config(4, 384, 6, 65504)
    counts = (0, 1, 2, 480, 481, 512, 513, 1008, 1009)
    assert config.variant_token_counts(reduce_routes=True) == counts
    assert config.variant_token_counts(reduce_routes=False) == (*counts, 34953, 34960)


def test_device_views_name_callees_by_configuration() -> None:
    # A device-method call hands the compiler its configuration as a view,
    # l.constexpr(_CompileTimeView(obj)), and the compiler names the callee by
    # that argument's type. Views are made per call, so the name must follow
    # the configuration, not the view object: two live views of one
    # configuration share a name, and two configurations never do.
    from lib.moe.rocm.mega_moe import _MegaMoESolution
    from lib.tal.device import _CompileTimeView
    from tokenspeed_kernel._triton import gl as l

    def name(view):
        return l.constexpr(view).type.mangle()

    config = _config(8, 384, 6, 4096)
    adapter = _MegaMoESolution(config._solution_id_for_tokens(466))
    m32, _, _ = adapter.Kernels(True, False, False, True)
    w8, _, _ = adapter.Kernels(True, True, True, True)
    first, second = _CompileTimeView(m32.Stage1Tiles), _CompileTimeView(m32.Stage1Tiles)
    assert name(first) == name(second)
    assert name(_CompileTimeView(m32.Stage1Tiles)) != name(
        _CompileTimeView(w8.Stage1Tiles)
    )
    # Stage two's tiles do not depend on stage one's: separate objects with
    # one configuration, so one name.
    assert m32.Stage2Tiles is not w8.Stage2Tiles
    assert name(_CompileTimeView(m32.Stage2Tiles)) == name(
        _CompileTimeView(w8.Stage2Tiles)
    )
