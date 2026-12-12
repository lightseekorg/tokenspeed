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

"""GLM's KDA layer against its separate gated-output-normalization path."""

from dataclasses import dataclass

import pytest
import torch
from ci_system.ci_register import register_cuda_ci
from tokenspeed_kernel.ops.activation.triton import rmsnorm_gated_sigmoid
from tokenspeed_kernel.ops.attention.kda import (
    KdaQkvRing,
    KdaRetainedHistory,
    KdaRetainedRecords,
    kda_fused_paged_verify,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.registry import load_builtin_kernels

from tokenspeed.runtime.configs.glm53_flash_config import Glm53FlashTextConfig
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.models.glm53_flash import Glm53FlashKDA

register_cuda_ci(est_time=90, suite="runtime-1gpu")
pytestmark = pytest.mark.skipif(
    not current_platform().is_cdna4, reason="gfx950 retained KDA output norm"
)


@dataclass
class _VerifyBackend:
    """Own one round's paged state and execute the real registered KDA op."""

    state: torch.Tensor
    reads: torch.Tensor
    records: KdaRetainedRecords
    width: int

    def forward(self, **inputs):
        return kda_fused_paged_verify(
            inputs["mixed_qkv"],
            inputs["conv_weights"],
            inputs["f_a_out"],
            inputs["f_b_weight"],
            inputs["beta_raw"],
            inputs["A_log"],
            inputs["dt_bias"],
            state_pool=self.state,
            read_indices=self.reads,
            num_heads=16,
            head_dim=128,
            draft_token_num=self.width,
            lower_bound=inputs["lower_bound"],
            recurrent_layout="v_major",
            retained_records=self.records,
            output_norm=inputs.get("output_norm"),
            override=None,
            solution=None,
        )


def _backend(batch, width):
    torch.manual_seed(81)
    state = torch.randn(batch + 1, 16, 128, 128, device="cuda") * 0.02
    reads = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    shape = (batch, 16, 16, 128)
    correction = torch.randn(shape, device="cuda") * 0.02
    key = torch.nn.functional.normalize(torch.randn(shape, device="cuda"), dim=-1)
    decay = torch.rand(shape, device="cuda") * 0.2 + 0.7
    length = torch.full((batch, 2), 2, device="cuda", dtype=torch.int32)[:, :1]
    slots = torch.arange(batch, device="cuda", dtype=torch.int64)
    history = KdaRetainedHistory(correction, key, decay, length, reads, slots)
    ring = KdaQkvRing(
        torch.randn(batch, width + 3, 6144, device="cuda").bfloat16() * 0.1,
        torch.full((batch,), 3, device="cuda", dtype=torch.int32),
    )
    starts = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * width
    return _VerifyBackend(
        state, reads, KdaRetainedRecords(ring, history, starts), width
    )


@pytest.mark.parametrize("batch,width", [(1, 1), (1, 4), (4, 4), (8, 4)])
@pytest.mark.parametrize("graph", [False, True])
def test_glm_kda_matches_separate_output_norm(batch, width, graph):
    load_builtin_kernels()
    config = Glm53FlashTextConfig(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        linear_attn_config={
            "num_heads": 16,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0,
            "kda_layers": [0],
            "full_attn_layers": [],
        },
    )
    torch.manual_seed(79)
    attention = Glm53FlashKDA(config, Mapping(rank=0, world_size=1), layer_id=0)
    attention = attention.to(device="cuda", dtype=torch.bfloat16).eval()
    # Production keeps the recurrent gate parameters in FP32.
    attention.A_log = torch.nn.Parameter(attention.A_log.float())
    attention.dt_bias = torch.nn.Parameter(attention.dt_bias.float())
    with torch.no_grad():
        for parameter in attention.parameters():
            parameter.normal_(std=0.2)
        attention.A_log.fill_(-2.0)
        attention.o_norm.weight.uniform_(0.3, 1.7)
        attention.fuse_conv_weights()
        hidden = torch.randn(batch * width, 16, device="cuda", dtype=torch.bfloat16)
        positions = torch.arange(batch * width, device="cuda")
        reference = _backend(batch, width)
        backend = _backend(batch, width)
        projected = attention.fused_qkvbfg_a_proj(hidden)[0]
        mixed, beta, f_a, g_a = projected.split(
            attention.fused_qkvbfg_a_split_sizes, -1
        )
        gate = attention.g_b_proj(g_a)[0]
        core = reference.forward(
            mixed_qkv=mixed,
            conv_weights=attention.conv_weights,
            f_a_out=f_a,
            f_b_weight=attention.f_b_proj.weight,
            beta_raw=beta,
            A_log=attention.A_log,
            dt_bias=attention.dt_bias,
            lower_bound=-5.0,
        ).reshape(batch * width, 2048)
        normalized = rmsnorm_gated_sigmoid(
            core.contiguous(),
            gate.contiguous(),
            attention.o_norm.weight,
            1e-5,
            16,
            128,
            enable_pdl=False,
        )
        expected = attention.o_proj(normalized)[0]
        context = ForwardContext(
            attn_backend=backend,
            token_to_kv_pool=None,
            bs=batch,
            num_extends=0,
            input_num_tokens=batch * width,
            forward_mode=ForwardMode.DECODE,
            output_layout=ForwardOutputLayout(
                num_extends=0,
                num_prefill_outputs=0,
                num_decodes=batch,
                decode_width=width,
            ),
        )
        actual = attention(positions, hidden, context, None, out=None)
        if graph:
            capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(capture):
                actual = attention(positions, hidden, context, None, out=None)
            capture.replay()
        torch.cuda.synchronize()
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=1e-2)
