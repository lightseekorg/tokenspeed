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

"""BF16 batched GEMM with direct FP8 output over the CUTLASS persistent GEMM."""

import math
from dataclasses import dataclass
from functools import cache

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Int32, Int64
from cutlass.cute.runtime import make_fake_stream, make_ptr
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.common.host import (
    architecture,
    stream,
)
from tokenspeed_kernel.thirdparty.cute_dsl.linear_add3_kernel import PersistentAdd3Gemm


@dataclass(frozen=True)
class _BmmConfig:
    """Static tiles; swap_ab transposes the GEMM and output views."""

    tile_m: int
    tile_n: int
    cta_group: int
    epilogue_n: int
    swap_ab: bool
    occupancy: int


def _select_config(m: int, batch: int, n: int, num_sms: int) -> _BmmConfig:
    batch_tiles = batch * math.ceil(n / 128)
    if m <= 32:
        if batch_tiles < num_sms:
            tile_n = 8 if m <= 8 else 32
            return _BmmConfig(64, tile_n, 1, tile_n, True, 8)
        return _BmmConfig(128, 32, 1, 32, True, 4)
    if m <= 64:
        if batch_tiles < num_sms:
            return _BmmConfig(128, 32, 1, 32, True, 2)
        return _BmmConfig(128, 64, 1, 32, True, 1)
    large_tile_ctas = batch * math.ceil(n / 256) * math.ceil(m / 256) * 2
    if large_tile_ctas < num_sms:
        return _BmmConfig(128, 64, 1, 32, True, 1)
    return _BmmConfig(256, 256, 2, 64, True, 1)


class _BatchedGemm:
    def __init__(
        self,
        n: int,
        k: int,
        output_dtype,
        config: _BmmConfig,
        arch: str,
        num_sms: int,
        enable_pdl: bool,
    ):
        self.n = n
        self.k = k
        self.output_alignment = 128 // output_dtype.width
        self.swap_ab = config.swap_ab
        self.num_clusters = num_sms * config.occupancy // config.cta_group
        self.gemm = PersistentAdd3Gemm(
            tile_m=config.tile_m,
            tile_n=config.tile_n,
            cta_group=config.cta_group,
            epilogue_n=config.epilogue_n,
            residual_load="vector",
            fused=False,
            enable_pdl=enable_pdl,
            smem_capacity=utils.get_smem_capacity_in_bytes(arch.removesuffix("a")),
        )
        self.gemm.occupancy = config.occupancy

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        output: cute.Pointer,
        m: Int32,
        batch: Int32,
        a_row_stride: Int64,
        a_batch_stride: Int64,
        b_batch_stride: Int64,
        b_row_stride: Int64,
        output_row_stride: Int64,
        output_batch_stride: Int64,
        cuda_stream,
    ):
        a = cute.make_tensor(
            a_ptr,
            cute.make_layout(
                (m, self.k, batch),
                stride=(
                    cute.assume(a_row_stride, divby=8),
                    1,
                    cute.assume(a_batch_stride, divby=8),
                ),
            ),
        )
        b = cute.make_tensor(
            b_ptr,
            cute.make_layout(
                (self.n, self.k, batch),
                stride=(
                    cute.assume(b_row_stride, divby=8),
                    1,
                    cute.assume(b_batch_stride, divby=8),
                ),
            ),
        )
        if cutlass.const_expr(self.swap_ab):
            lhs, rhs = b, a
            d = cute.make_tensor(
                output,
                cute.make_layout(
                    (self.n, m, batch),
                    stride=(
                        1,
                        cute.assume(output_row_stride, divby=self.output_alignment),
                        cute.assume(output_batch_stride, divby=self.output_alignment),
                    ),
                ),
            )
        else:
            lhs, rhs = a, b
            d = cute.make_tensor(
                output,
                cute.make_layout(
                    (m, self.n, batch),
                    stride=(
                        cute.assume(output_row_stride, divby=self.output_alignment),
                        1,
                        cute.assume(output_batch_stride, divby=self.output_alignment),
                    ),
                ),
            )
        self.gemm(lhs, rhs, d, d, d, self.num_clusters, cuda_stream)


def _pointer(address: int, dtype):
    return make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=16)


@cache
def _compile(
    n: int,
    k: int,
    dtype,
    config: _BmmConfig,
    arch: str,
    num_sms: int,
    enable_pdl: bool,
):
    return cute.compile(
        _BatchedGemm(n, k, dtype, config, arch, num_sms, enable_pdl),
        _pointer(16, cutlass.BFloat16),
        _pointer(16, cutlass.BFloat16),
        _pointer(16, dtype),
        Int32(0),
        Int32(0),
        *(Int64(0) for _ in range(6)),
        make_fake_stream(),
        options=f"--gpu-arch={arch}",
    )


@cache
def _warmup(n: int, k: int, batch: int, device_index: int, enable_pdl: bool) -> None:
    device = torch.device("cuda", device_index)
    arch = architecture(device)
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    large_rows = 256 * math.ceil(num_sms / (2 * batch * math.ceil(n / 256)))
    # Cover the fixed row thresholds and the SM-dependent large-tile switch.
    configs = dict.fromkeys(
        _select_config(rows, batch, n, num_sms) for rows in (1, 9, 33, 65, large_rows)
    )
    with torch.cuda.device(device):
        for config in configs:
            _compile(n, k, cutlass.Float8E4M3FN, config, arch, num_sms, enable_pdl).to(
                device_index
            )


def _bmm(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    config: _BmmConfig,
    enable_pdl: bool,
) -> torch.Tensor:
    if out.numel() == 0:
        return out
    batch, n, k = b.shape
    dtype = {
        torch.bfloat16: cutlass.BFloat16,
        torch.float8_e4m3fn: cutlass.Float8E4M3FN,
    }[out.dtype]
    fn = _compile(
        n,
        k,
        dtype,
        config,
        architecture(a.device),
        torch.cuda.get_device_properties(a.device).multi_processor_count,
        enable_pdl,
    )
    with torch.cuda.device(a.device):
        fn(
            _pointer(a.data_ptr(), cutlass.BFloat16),
            _pointer(b.data_ptr(), cutlass.BFloat16),
            _pointer(out.data_ptr(), dtype),
            a.shape[1],
            batch,
            a.stride(1),
            a.stride(0),
            b.stride(0),
            b.stride(1),
            out.stride(1),
            out.stride(0),
            stream(a.device),
        )
    return out


def bmm_fp8_quantize(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    enable_pdl: bool,
) -> torch.Tensor:
    """Compute BF16 batched ``a @ b.T`` and write unit-scale E4M3FN output.

    Args:
        a: BF16 ``[batch, M, K]`` input.
        b: BF16 ``[batch, N, K]`` input, matching the GEMM operation's convention.
        out: FP8 E4M3FN ``[batch, M, N]`` destination. Strided views, including
            batch-interleaved rows and prefixes of wider rows, are supported.
            All tensors have unit inner strides and 16-byte-aligned pointers
            and outer strides in bytes.
        enable_pdl: Whether to use programmatic dependent launch synchronization.

    Returns:
        ``out``, updated in place. FP32 accumulators convert directly to FP8;
        no intermediate projection or layout-copy kernel is allocated.
    """
    if out.dtype != torch.float8_e4m3fn:
        raise TypeError("bmm_fp8_quantize requires an FP8 E4M3FN output")
    batch, n, k = b.shape
    if is_warming_up():
        _warmup(n, k, batch, a.device.index, enable_pdl)
    config = _select_config(
        a.shape[1],
        batch,
        n,
        torch.cuda.get_device_properties(a.device).multi_processor_count,
    )
    return _bmm(a, b, out, config=config, enable_pdl=enable_pdl)
