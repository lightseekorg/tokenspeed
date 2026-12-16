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


"""Cross-rank FP4 routing, finalization and transformed weight storage."""

from dataclasses import dataclass

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip("torch_npu")
pytest.importorskip("deep_gemm")
from tokenspeed_kernel.ops.moe import (
    moe_apply,
    moe_plan,
    moe_prepare_input_buffers,
    moe_process_weights,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import NoKernelFoundError

pytestmark = pytest.mark.skipif(
    not current_platform().is_ascend_950, reason="requires Ascend 950"
)

_SIZE = 512


@dataclass
class _Clamp:
    limit: float


class _Expert(torch.nn.Module):
    def __init__(self, rank):
        super().__init__()
        self.tp_size = 1
        self.top_k = 1
        self.num_experts = 2
        self.num_local_experts = 1
        self.hidden_size = self.intermediate_size = _SIZE
        self.swiglu_arg = _Clamp(10.0)
        self._moe_backend_state = None
        gate_up = torch.zeros(1, 2 * _SIZE, _SIZE // 2, dtype=torch.uint8)
        down = torch.zeros(1, _SIZE, _SIZE // 2, dtype=torch.uint8)
        # One nonzero input column per matrix. In the low FP4 nibble
        # 2 encodes 1.0, and 4 encodes 2.0.
        gate_up[:, :, 0] = 2
        down[:, :, 0] = 2 if rank == 0 else 4
        for name, tensor in (("w13_weight", gate_up), ("w2_weight", down)):
            self.register_parameter(
                name, torch.nn.Parameter(tensor.npu(), requires_grad=False)
            )
            scales = torch.full(
                (*tensor.shape[:2], _SIZE // 32), 127, dtype=torch.uint8, device="npu"
            )
            self.register_parameter(
                f"{name}_scale", torch.nn.Parameter(scales, requires_grad=False)
            )


def _mega_moe_plan(intermediate_size, process_group):
    return moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="swiglu",
        routing_mode="precomputed_topk",
        ep_size=2,
        ispp=intermediate_size,
        hidden=_SIZE,
        swiglu_form="standard",
        activation_clamped=True,
        expert_id_repeats=False,
        num_experts=2,
        top_k=1,
        process_group=process_group,
        persistent_max_num_tokens_per_gpu=16,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
        solution="mega_moe",
    )


@pytest.mark.parametrize("intermediate_size", [None, 256, 640])
def test_plan_rejects_unsupported_intermediate_size(intermediate_size):
    with pytest.raises(NoKernelFoundError):
        _mega_moe_plan(intermediate_size, None)


@pytest.mark.parametrize("intermediate_size", [512, 768, 2304])
def test_plan_accepts_supported_intermediate_size(intermediate_size):
    plan = _mega_moe_plan(intermediate_size, None)
    assert plan["apply_kernel_name"] == "ascend_deep_gemm_mxfp4_mega_moe_apply"


def _cross_rank(rank, init_method):
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", init_method=init_method, rank=rank, world_size=2)
    try:
        layer = _Expert(rank)
        plan = _mega_moe_plan(layer.intermediate_size, dist.group.WORLD)
        state = moe_process_weights(plan, layer)
        # The transformed views must stay in their original parameter's storage.
        assert state.gate_up[0].data_ptr() == layer.w13_weight.data_ptr()
        assert state.down[1].data_ptr() == layer.w2_weight_scale.data_ptr()
        for routes in ([1 - rank, rank, -1], [rank, -1, 1 - rank]):
            ids = torch.tensor(routes, device="npu").unsqueeze(1)
            route_weights = torch.full((3, 1), 0.5, device="npu")
            x = torch.zeros((3, _SIZE), device="npu", dtype=torch.bfloat16)
            x[:, 0] = 2
            with pytest.raises(ValueError, match="4096 source rows per rank"):
                moe_apply(
                    plan,
                    x,
                    layer,
                    None,
                    topk_ids=ids,
                    topk_weights=route_weights,
                    max_num_tokens_per_gpu=4097,
                    low_latency=True,
                    routing_staged=False,
                )
            result = moe_apply(
                plan,
                x,
                layer,
                None,
                topk_ids=ids,
                topk_weights=route_weights,
                routing_staged=False,
            )
            # SiLU(2)*2 quantizes to 3.5 in E4M3. The down expert and
            # the routing weight multiply it by (expert + 1) * 0.5.
            expected = torch.tensor(
                [(r + 1) * 1.75 for r in routes], dtype=torch.bfloat16
            )
            torch.testing.assert_close(
                result.cpu(), expected[:, None].expand_as(result), rtol=0, atol=0
            )
            # The previous call staged the exact bytes. A zero BF16 router input
            # distinguishes consuming those bytes from quantizing the input again.
            acts, sf, direct_ids, direct_weights = moe_prepare_input_buffers(
                plan, layer
            )(3, 3)
            direct = moe_apply(
                plan,
                torch.zeros_like(x),
                layer,
                None,
                topk_ids=direct_ids,
                topk_weights=direct_weights,
                x_quantized=(acts, sf),
                routing_staged=True,
            )
            torch.testing.assert_close(direct.cpu(), result.cpu(), rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.npu.device_count() < 2, reason="requires two Ascend devices")
def test_cross_rank_mega_moe(tmp_path):
    mp.spawn(_cross_rank, args=((tmp_path / "hccl").as_uri(),), nprocs=2)
