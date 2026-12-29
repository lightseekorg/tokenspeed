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


import torch
from tokenspeed_kernel.ops.gemm import mm as kernel_mm
from tokenspeed_kernel.ops.gemm import plan_dense_gemm
from tokenspeed_kernel.selection import resolve_kernel_override
from torch.nn.parameter import Parameter

from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.layers.quantization.base_config import LinearMethodBase
from tokenspeed.runtime.utils import set_weight_attrs


class UnquantizedLinearMethod(LinearMethodBase):
    """Linear method without quantization."""

    def __init__(self):
        from tokenspeed.runtime.utils.env import global_server_args_dict

        self.batch_invariant = global_server_args_dict["numerics"] in BITWISE_ENVELOPES
        self.kernel_plan = None

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        weight = Parameter(
            torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)
        if self.batch_invariant:
            self.kernel_plan = plan_dense_gemm(
                mode="mm",
                input_size=input_size_per_partition,
                output_size=sum(output_partition_sizes),
                dtype=params_dtype,
                batch_size=None,
                batch_invariant=True,
            )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.batch_invariant and self.kernel_plan is None:
            self.kernel_plan = plan_dense_gemm(
                mode="mm",
                input_size=layer.weight.shape[1],
                output_size=layer.weight.shape[0],
                dtype=layer.weight.dtype,
                batch_size=None,
                batch_invariant=True,
            )

    def apply_into(self, layer, x, bias, block_scale, output_dtype, out):
        """Write ``x @ weight.T`` (plus ``bias``) into ``out`` directly, such as
        producer-direct all-reduce memory, with no staging copy."""
        if block_scale is not None:
            raise ValueError("An unquantized linear takes no activation scales")
        if output_dtype != x.dtype or out.dtype != x.dtype:
            raise ValueError("An unquantized linear writes its input dtype")
        if self.batch_invariant:
            if self.kernel_plan is None:
                raise RuntimeError(
                    "Batch-invariant Linear requires a kernel plan before execution"
                )
            kernel_mm(x, layer.weight, bias=bias, plan=self.kernel_plan, out=out)
        else:
            kernel_mm(x, layer.weight, bias=bias, out=out)
        return out

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.batch_invariant:
            if self.kernel_plan is None:
                raise RuntimeError(
                    "Batch-invariant Linear requires a kernel plan before execution"
                )
            return kernel_mm(x, layer.weight, bias=bias, plan=self.kernel_plan)

        if resolve_kernel_override("gemm", "mm", None) is not None:
            return kernel_mm(x, layer.weight, bias=bias)

        if bias is None:
            from tokenspeed_kernel.ops.gemm import _try_gluon_largem_gfx1250

            largem = _try_gluon_largem_gfx1250(x, layer.weight)
            if largem is not None:
                return largem
        return kernel_mm(
            x,
            layer.weight,
            bias=bias,
        )
