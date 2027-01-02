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

"""The GLM-5.3-Flash decode monokernel seam: which forwards launch, which
layers launch, and which checkpoints take the switch. CPU only."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.configs.glm53_flash_config import (  # noqa: E402
    Glm53FlashTextConfig,
)
from tokenspeed.runtime.execution.context import ForwardContext  # noqa: E402
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.execution.output_layout import (  # noqa: E402
    ForwardOutputLayout,
)
from tokenspeed.runtime.models.glm53_flash_monokernel import (  # noqa: E402
    MAX_ROWS,
    monokernel_layer_ids,
    served_rows,
    takes_monokernel,
)
from tokenspeed.runtime.utils.server_args import (  # noqa: E402
    decode_monokernel_refusal,
)


def _ctx(mode: ForwardMode, bs: int, rows: int) -> ForwardContext:
    return ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=bs,
        num_extends=bs if mode.is_extend() else 0,
        input_num_tokens=rows,
        forward_mode=mode,
        output_layout=ForwardOutputLayout(0, 0, bs, 1),
    )


def test_verifies_of_one_or_two_requests_launch() -> None:
    """With 5 MTP draft tokens a request verifies 6 rows a step: one or two
    requests (6 or 12 rows) launch, four and eight requests (24, 48 rows)
    keep the regular kernels, which stream the experts faster there."""
    served = served_rows(6)
    assert served == (6, 12)
    assert takes_monokernel(6, _ctx(ForwardMode.DECODE, 1, 6), served)
    assert takes_monokernel(12, _ctx(ForwardMode.DECODE, 2, 12), served)
    for requests in (3, 4, 8):
        rows = 6 * requests
        ctx = _ctx(ForwardMode.DECODE, requests, rows)
        assert not takes_monokernel(rows, ctx, served)


def test_only_decode_steps_launch() -> None:
    served = served_rows(6)
    assert not takes_monokernel(6, _ctx(ForwardMode.EXTEND, 1, 6), served)
    assert not takes_monokernel(6, _ctx(ForwardMode.IDLE, 1, 6), served)
    # A draft forward that narrows the target's verify rows keeps its code.
    ctx = _ctx(ForwardMode.DECODE, 1, 6)
    ctx.draft_narrowing = object()
    assert not takes_monokernel(6, ctx, served)


def test_steps_without_speculation_launch_up_to_max_rows() -> None:
    served = served_rows(1)
    assert served == tuple(range(1, MAX_ROWS + 1))
    assert takes_monokernel(
        MAX_ROWS, _ctx(ForwardMode.DECODE, MAX_ROWS, MAX_ROWS), served
    )
    rows = MAX_ROWS + 1
    assert not takes_monokernel(rows, _ctx(ForwardMode.DECODE, rows, rows), served)
    # A request whose verify exceeds the rows has no served step.
    assert served_rows(MAX_ROWS + 1) == ()


def test_dense_and_moe_layers_launch() -> None:
    """Every layer launches its FFN half: the dense layers 0-2 and the MoE
    layers after them (a served step launches 45 times)."""
    config = Glm53FlashTextConfig()
    assert config.mlp_layer_types[:4] == ["dense", "dense", "dense", "sparse"]
    assert monokernel_layer_ids(config) == tuple(range(config.num_hidden_layers))
    # The switch is ModelConfig's to set, never the checkpoint's.
    assert not config.decode_monokernel


def test_glm53_flash_checkpoints_take_the_switch() -> None:
    assert decode_monokernel_refusal(["Glm53FlashForConditionalGeneration"]) is None
    # The released checkpoints' legacy architecture name.
    assert decode_monokernel_refusal(["Glm5NextForConditionalGeneration"]) is None
    assert decode_monokernel_refusal(["DeepseekV3ForCausalLM"]) is not None
