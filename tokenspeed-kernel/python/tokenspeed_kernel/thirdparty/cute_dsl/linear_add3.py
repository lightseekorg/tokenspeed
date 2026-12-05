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
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT, OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""BF16 GEMM with two residuals using the MLA GEMM+gate foundation."""

from dataclasses import dataclass
from functools import cache
from typing import Literal

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Int32, Int64
from cutlass.cute.runtime import make_fake_stream, make_ptr
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import pdl_enabled
from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.common.host import (
    architecture,
    stream,
)
from tokenspeed_kernel.thirdparty.cute_dsl.linear_add3_kernel import PersistentAdd3Gemm


@dataclass(frozen=True)
class GemmConfig:
    """Static tiles and load strategy; weight_first computes weight @ x.T."""

    tile_m: int
    tile_n: int
    cta_group: int
    epilogue_n: int
    weight_first: bool
    residual_load: Literal["tma", "vector"]


_WIDE_CONFIGS = (
    (32, GemmConfig(64, 32, 1, 32, True, "vector")),
    (64, GemmConfig(64, 64, 1, 32, True, "tma")),
    (128, GemmConfig(128, 128, 2, 128, True, "vector")),
    (256, GemmConfig(256, 96, 2, 96, False, "vector")),
    (4096, GemmConfig(256, 192, 2, 32, False, "tma")),
    (None, GemmConfig(256, 256, 2, 64, True, "vector")),
)
_NARROW_CONFIGS = (
    (256, GemmConfig(64, 32, 1, 32, True, "vector")),
    (512, GemmConfig(64, 64, 1, 32, True, "tma")),
    (1024, GemmConfig(128, 128, 2, 128, True, "vector")),
    (2048, GemmConfig(128, 224, 2, 224, True, "vector")),
    (4096, GemmConfig(128, 128, 2, 128, True, "vector")),
    (None, GemmConfig(128, 256, 2, 64, True, "tma")),
)


def _configurations(n: int, k: int):
    return _WIDE_CONFIGS if n >= k else _NARROW_CONFIGS


def _select_config(rows: int, n: int, k: int) -> GemmConfig:
    return next(
        config
        for max_rows, config in _configurations(n, k)
        if max_rows is None or rows <= max_rows
    )


class _Gemm:
    def __init__(
        self,
        n: int,
        k: int,
        config: GemmConfig,
        arch: str,
        num_sms: int,
        fused: bool,
        enable_pdl: bool,
    ):
        self.n = n
        self.k = k
        self.weight_first = config.weight_first
        self.num_clusters = num_sms // config.cta_group
        self.gemm = PersistentAdd3Gemm(
            tile_m=config.tile_m,
            tile_n=config.tile_n,
            cta_group=config.cta_group,
            epilogue_n=config.epilogue_n,
            residual_load=config.residual_load,
            fused=fused,
            enable_pdl=enable_pdl,
            smem_capacity=utils.get_smem_capacity_in_bytes(arch.removesuffix("a")),
        )

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        prefix: cute.Pointer,
        shared: cute.Pointer,
        output: cute.Pointer,
        rows: Int32,
        x_stride: Int64,
        weight_stride: Int64,
        prefix_stride: Int64,
        shared_stride: Int64,
        cuda_stream,
    ):
        if cutlass.const_expr(self.weight_first):
            a = cute.make_tensor(
                weight,
                cute.make_layout(
                    (self.n, self.k, 1),
                    stride=(cute.assume(weight_stride, divby=8), 1, 0),
                ),
            )
            b = cute.make_tensor(
                x,
                cute.make_layout(
                    (rows, self.k, 1), stride=(cute.assume(x_stride, divby=8), 1, 0)
                ),
            )
            c = cute.make_tensor(
                prefix,
                cute.make_layout(
                    (self.n, rows, 1),
                    stride=(1, cute.assume(prefix_stride, divby=8), 0),
                ),
            )
            e = cute.make_tensor(
                shared,
                cute.make_layout(
                    (self.n, rows, 1),
                    stride=(1, cute.assume(shared_stride, divby=8), 0),
                ),
            )
            d = cute.make_tensor(
                output, cute.make_layout((self.n, rows, 1), stride=(1, self.n, 0))
            )
        else:
            a = cute.make_tensor(
                x,
                cute.make_layout(
                    (rows, self.k, 1), stride=(cute.assume(x_stride, divby=8), 1, 0)
                ),
            )
            b = cute.make_tensor(
                weight,
                cute.make_layout(
                    (self.n, self.k, 1),
                    stride=(cute.assume(weight_stride, divby=8), 1, 0),
                ),
            )
            c = cute.make_tensor(
                prefix,
                cute.make_layout(
                    (rows, self.n, 1),
                    stride=(cute.assume(prefix_stride, divby=8), 1, 0),
                ),
            )
            e = cute.make_tensor(
                shared,
                cute.make_layout(
                    (rows, self.n, 1),
                    stride=(cute.assume(shared_stride, divby=8), 1, 0),
                ),
            )
            d = cute.make_tensor(
                output, cute.make_layout((rows, self.n, 1), stride=(self.n, 1, 0))
            )
        self.gemm(a, b, c, e, d, self.num_clusters, cuda_stream)


def _pointer(address: int):
    return make_ptr(cutlass.BFloat16, address, cute.AddressSpace.gmem, assumed_align=16)


@cache
def _compile(
    n: int,
    k: int,
    config: GemmConfig,
    arch: str,
    num_sms: int,
    fused: bool,
    enable_pdl: bool,
):
    return cute.compile(
        _Gemm(n, k, config, arch, num_sms, fused, enable_pdl),
        *(_pointer(16) for _ in range(5)),
        Int32(0),
        *(Int64(0) for _ in range(4)),
        make_fake_stream(),
        options=f"--gpu-arch={arch}",
    )


@cache
def _warmup(n: int, k: int, device_index: int, enable_pdl: bool) -> None:
    device = torch.device("cuda", device_index)
    arch = architecture(device)
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    with torch.cuda.device(device):
        for config in dict.fromkeys(config for _, config in _configurations(n, k)):
            _compile(n, k, config, arch, num_sms, True, enable_pdl).to(device_index)


def _launch(x, weight, prefix, shared, output, config, fused):
    if output.numel() == 0:
        return output
    fn = _compile(
        weight.shape[0],
        x.shape[1],
        config,
        architecture(x.device),
        torch.cuda.get_device_properties(x.device).multi_processor_count,
        fused,
        pdl_enabled(),
    )
    with torch.cuda.device(x.device):
        fn(
            *(
                _pointer(tensor.data_ptr())
                for tensor in (x, weight, prefix, shared, output)
            ),
            x.shape[0],
            *(tensor.stride(0) for tensor in (x, weight, prefix, shared)),
            stream(x.device),
        )
    return output


def gemm(x: torch.Tensor, weight: torch.Tensor, *, config: GemmConfig) -> torch.Tensor:
    """Return BF16 ``x @ weight.T`` using the selected tile configuration.

    Both operands have unit inner stride and 16-byte-aligned rows and pointers.
    ``x`` has shape [rows, K], ``weight`` has shape [N, K], and the result is
    contiguous [rows, N]. Rows and row strides remain runtime arguments.
    """
    output = x.new_empty((x.shape[0], weight.shape[0]))
    return _launch(x, weight, output, output, output, config, False)


def _linear_add3(
    x: torch.Tensor,
    weight: torch.Tensor,
    prefix: torch.Tensor,
    shared: torch.Tensor,
    *,
    config: GemmConfig,
) -> torch.Tensor:
    output = x.new_empty((x.shape[0], weight.shape[0]))
    return _launch(x, weight, prefix, shared, output, config, True)


def linear_add3(
    x: torch.Tensor,
    weight: torch.Tensor,
    prefix: torch.Tensor,
    shared: torch.Tensor,
) -> torch.Tensor:
    """Project BF16 [rows, K] inputs and add two BF16 [rows, N] residuals.

    Operands have unit inner stride and 16-byte-aligned rows and pointers.
    Residuals may be column slices of wider tensors. The GEMM result rounds to
    BF16 before ``prefix + projection + shared`` is evaluated in FP32 and stored
    to a new contiguous BF16 [rows, N] tensor. No intermediate projection is stored.
    """
    n, k = weight.shape
    if is_warming_up():
        _warmup(n, k, x.device.index, pdl_enabled())
    config = _select_config(x.shape[0], n, k)
    return _linear_add3(x, weight, prefix, shared, config=config)
