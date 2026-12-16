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

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from tokenspeed_kernel.numerics.inputs import (
    InputGenerator,
    set_benchmark_shapes,
    set_input_generator,
    set_standard_shapes,
)
from tokenspeed_kernel.numerics.tolerance import Tolerance, set_family_tolerance
from tokenspeed_kernel.signature import TensorFormat

# ---------------------------------------------------------------------------
# Tolerance
# ---------------------------------------------------------------------------

_ATOL = {
    torch.float32: 1e-5,
    # bf16/fp16: error is dominated by the output cast (~1 ulp_rel = 2^-7 ≈ 8e-3
    # for bf16; 2^-10 ≈ 1e-3 for fp16), not by fp32 accumulation, so we set the
    # baseline at the rounding floor and use a K-independent scale.
    torch.float16: 1.5e-2,
    torch.bfloat16: 1.5e-2,
    # fp8 inputs: the reference dequantizes exactly and the GEMMs emit bf16, so
    # the same output-cast floor applies. Kernels accumulate in fp32, or on
    # sm90 promote the tensor-core accumulator to fp32 at every scale block,
    # which keeps accumulation error well below the floor at any K.
    torch.float8_e4m3fn: 1.5e-2,
    torch.float8_e4m3fnuz: 1.5e-2,
}

# Dtypes whose GEMM error is set by the output cast rather than by K.
_OUTPUT_CAST_BOUND_DTYPES: set[torch.dtype] = {
    torch.float16,
    torch.bfloat16,
    torch.float8_e4m3fn,
    torch.float8_e4m3fnuz,
}


def tolerance(
    dtype: torch.dtype,
    *,
    K: int | None = None,
    inputs: dict[str, Any] | None = None,
    expected: torch.Tensor | None = None,
    acc_dtype: torch.dtype = torch.float32,
    **_: Any,
) -> Tolerance:
    """Shape-aware GEMM tolerance.

    - fp32: error grows as sqrt(K) under fp32 accumulation noise.
    - fp16/bf16: K-independent — fp32 accumulation is well below the output
      dtype's rounding floor, so error is dominated by the final cast.
    - fp8: K-independent for the same reason. The reference dequantizes the
      FP8 operands exactly, so any error that grows with K is a kernel
      accumulation bug, not quantization noise. FP8 matrix instructions (the
      gfx950 scaled MFMA) sum their products at reduced internal precision,
      so a near-zero output of cancelling terms errs by a small fraction of
      the output scale: given the reference output, the absolute floor is at
      least 2^-14 of its largest magnitude, far below that element's own
      output rounding.
    """
    if dtype not in _ATOL:
        raise KeyError(f"No GEMM tolerance baseline for dtype={dtype}")

    if K is None and inputs is not None and "A" in inputs:
        K = int(inputs["A"].shape[-1])
    if K is None:
        raise ValueError("GEMM tolerance requires K or inputs['A']")

    base = _ATOL[dtype]
    if dtype in _OUTPUT_CAST_BOUND_DTYPES:
        scale = 1.0
    else:
        scale = math.sqrt(max(K, 1) / 128.0)
    if acc_dtype != torch.float32:
        scale *= 8.0
    atol = base * scale
    if expected is not None and dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
        atol = max(atol, 2.0**-14 * float(expected.float().abs().max()))
    return Tolerance(atol=atol, rtol=base * scale)


set_family_tolerance("gemm", tolerance)

# ---------------------------------------------------------------------------
# Input Generator
# ---------------------------------------------------------------------------


class GemmInputGenerator(InputGenerator):
    def _trait_value(self, name: str, default: str) -> str:
        value = self.traits.get(name)
        if isinstance(value, str):
            return value
        if isinstance(value, (frozenset, set)) and len(value) == 1:
            return str(next(iter(value)))
        return default

    def _generate_value(self, shape: tuple[int, ...], dtype) -> torch.Tensor:
        values = torch.randn(
            *shape,
            dtype=torch.float32,
            device=self.device,
            generator=self.rng,
        )
        return values.to(dtype)

    def _generate_scales(self, shape: tuple[int, ...], dtype) -> torch.Tensor:
        scales = torch.rand(
            *shape,
            dtype=torch.float32,
            device=self.device,
            generator=self.rng,
        )
        return scales.to(dtype)

    def _generate_block_scales(self, shape: tuple[int, ...], dtype) -> torch.Tensor:
        if dtype == torch.uint8:
            # ue8m0: biased power-of-two exponent bytes; span 2^-3..2^3 so
            # dequantized magnitudes stay in a numerically sane range.
            return torch.randint(
                124,
                131,
                shape,
                dtype=torch.uint8,
                device=self.device,
                generator=self.rng,
            )
        return self._generate_scales(shape, dtype)

    def _generate_packed_block_scales(
        self, rows: int, k_tiles: int, row_group: int
    ) -> torch.Tensor:
        exponents = self._generate_block_scales(
            (math.ceil(rows / row_group), k_tiles), torch.uint8
        )
        exponents = exponents.repeat_interleave(row_group, dim=0)[:rows]
        packed = F.pad(exponents, (0, (-k_tiles) % 4)).view(torch.int32)
        # DeepGEMM uses MN-major scales with the MN extent aligned to 16 bytes.
        aligned_rows = (rows + 3) // 4 * 4
        scales = packed.new_zeros((packed.shape[1], aligned_rows)).T[:rows]
        scales.copy_(packed)
        return scales

    def _format(self, role: str) -> TensorFormat | None:
        if self.format_signature is None:
            return None
        return self.format_signature.format_for(role)

    def _block_size(
        self,
        *formats: TensorFormat | None,
    ) -> list[int] | None:
        for tensor_format in formats:
            scale = tensor_format.scale if tensor_format is not None else None
            if scale is not None and scale.block_shape is not None:
                return list(scale.block_shape)
        return None

    def _scale_for_format(
        self,
        tensor_format: TensorFormat | None,
        role: str,
        *,
        batch_shape: tuple[int, ...],
        M: int,
        N: int,
        K: int,
        block_size: list[int] | None,
    ) -> torch.Tensor | None:
        scale = tensor_format.scale if tensor_format is not None else None
        if scale is None:
            return None

        if scale.granularity == "block" and tensor_format.format == "mxfp8":
            if block_size is None:
                raise ValueError(
                    "mxfp8 block scale format requires concrete block_shape"
                )
            block_n, block_k = block_size
            k_tiles = math.ceil(K / block_k)
            if scale.storage_dtype == torch.int32:
                rows, row_group = (M, 1) if role == "a" else (N, block_n)
                return self._generate_packed_block_scales(rows, k_tiles, row_group)
            if role == "a":
                if self._trait_value("a_scales_layout", "k_major") == "mn_major":
                    return self._generate_block_scales(
                        (*batch_shape, k_tiles, M), scale.storage_dtype
                    ).transpose(-1, -2)
                return self._generate_block_scales(
                    (*batch_shape, M, k_tiles), scale.storage_dtype
                )
            if role == "b":
                n_tiles = math.ceil(N / block_n)
                return self._generate_block_scales(
                    (*batch_shape, n_tiles, k_tiles), scale.storage_dtype
                )

        if scale.granularity == "channel":
            return self._generate_scales(
                (*batch_shape, M) if role == "a" else (*batch_shape, N),
                scale.storage_dtype,
            )

        return self._generate_scales((1,), scale.storage_dtype)

    def _a_shape(
        self,
        *,
        batch_shape: tuple[int, ...],
        M: int,
        K: int,
        layout: str,
    ) -> tuple[int, ...]:
        if layout in {"KM", "BKM"}:
            return (*batch_shape, K, M)
        return (*batch_shape, M, K)

    def _b_shape(
        self,
        *,
        batch_shape: tuple[int, ...],
        N: int,
        K: int,
        layout: str,
    ) -> tuple[int, ...]:
        if layout in {"KN", "BKN"}:
            return (*batch_shape, K, N)
        return (*batch_shape, N, K)

    def _generate_for_shape(
        self,
        *,
        batch_shape: tuple[int, ...],
        M: int,
        N: int,
        K: int,
        a_layout: str,
        b_layout: str,
    ) -> dict[str, Any]:
        a_format = self._format("a")
        b_format = self._format("b")

        a_dtype = a_format.storage_dtype if a_format is not None else self.dtype
        b_dtype = b_format.storage_dtype if b_format is not None else self.dtype
        A = self._generate_value(
            self._a_shape(batch_shape=batch_shape, M=M, K=K, layout=a_layout),
            a_dtype,
        )
        B = self._generate_value(
            self._b_shape(batch_shape=batch_shape, N=N, K=K, layout=b_layout),
            b_dtype,
        )

        block_size = self._block_size(a_format, b_format)
        A_scales = self._scale_for_format(
            a_format,
            "a",
            batch_shape=batch_shape,
            M=M,
            N=N,
            K=K,
            block_size=block_size,
        )
        B_scales = self._scale_for_format(
            b_format,
            "b",
            batch_shape=batch_shape,
            M=M,
            N=N,
            K=K,
            block_size=block_size,
        )

        # A kernel that writes a single output dtype is verified in that dtype.
        out_dtypes = self.traits.get("out_dtype", frozenset())
        out_dtype = next(iter(out_dtypes)) if len(out_dtypes) == 1 else torch.bfloat16
        return {
            "A": A,
            "B": B,
            "A_scales": A_scales,
            "B_scales": B_scales,
            "out_dtype": out_dtype,
            "alpha": None,
            "block_size": block_size,
        }

    def generate(
        self,
        M: int,
        N: int,
        K: int,
    ) -> dict[str, Any]:
        return self._generate_for_shape(
            batch_shape=(),
            M=M,
            N=N,
            K=K,
            a_layout=self._trait_value("a_layout", "MK"),
            b_layout=self._trait_value("b_layout", "NK"),
        )


class BmmInputGenerator(GemmInputGenerator):
    def generate(
        self,
        M: int,
        N: int,
        K: int,
        B: int | None = None,
        batch: int | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        batch_size = B if B is not None else batch if batch is not None else 1
        inputs = self._generate_for_shape(
            batch_shape=(batch_size,),
            M=M,
            N=N,
            K=K,
            a_layout="BMK",
            b_layout="BNK",
        )
        if self.traits.get("b_n_stride_one") == frozenset({True}):
            inputs["B"] = inputs["B"].transpose(1, 2).contiguous().transpose(1, 2)
        return inputs


set_input_generator("gemm", "mm", GemmInputGenerator)
set_input_generator("gemm", "bmm", BmmInputGenerator)

# ---------------------------------------------------------------------------
# Shape Presets
# ---------------------------------------------------------------------------


GEMM_MM_STANDARD_SHAPES: list[dict[str, int]] = [
    {"M": 16, "N": 16, "K": 64},
    {"M": 64, "N": 128, "K": 128},
    {"M": 128, "N": 128, "K": 256},
    {"M": 256, "N": 256, "K": 512},
    # DSv3 hot-path shapes — exercise hand-rolled kernels in trtllm dsv3_router /
    # dsv3_fused_a (M ≤ 16, K = 7168, N = num_experts=256 or fused_a=2112) plus
    # off-shape (M = 64) which falls back to cuBLAS inside the same op.
    {"M": 1, "N": 256, "K": 7168},
    {"M": 8, "N": 256, "K": 7168},
    {"M": 16, "N": 256, "K": 7168},
    {"M": 64, "N": 256, "K": 7168},
    {"M": 1, "N": 2112, "K": 7168},
    {"M": 8, "N": 2112, "K": 7168},
    {"M": 16, "N": 2112, "K": 7168},
    {"M": 64, "N": 2112, "K": 7168},
]


GEMM_MM_BENCHMARK_SHAPES: list[dict[str, int]] = [
    {"M": 1, "N": 4096, "K": 4096},
    {"M": 16, "N": 4096, "K": 4096},
    {"M": 128, "N": 4096, "K": 4096},
    {"M": 512, "N": 4096, "K": 4096},
    {"M": 4096, "N": 4096, "K": 4096},
]


GEMM_BMM_STANDARD_SHAPES: list[dict[str, Any]] = [
    {"batch": 1, "M": 4, "N": 32, "K": 64},
    {"batch": 4, "M": 8, "N": 128, "K": 64},
    {"batch": 8, "M": 2, "N": 128, "K": 128},
    {"batch": 4, "M": 16, "N": 256, "K": 256},
]


GEMM_BMM_BENCHMARK_SHAPES: list[dict[str, Any]] = [
    {"batch": 32, "M": 1, "N": 4096, "K": 4096},
    {"batch": 8, "M": 16, "N": 4096, "K": 4096},
    {"batch": 4, "M": 64, "N": 4096, "K": 4096},
    {"batch": 32, "M": 1, "N": 512, "K": 512},
    {"batch": 8, "M": 16, "N": 512, "K": 512},
]


set_standard_shapes("gemm", "mm", GEMM_MM_STANDARD_SHAPES)
set_benchmark_shapes("gemm", "mm", GEMM_MM_BENCHMARK_SHAPES)
set_standard_shapes("gemm", "bmm", GEMM_BMM_STANDARD_SHAPES)
set_benchmark_shapes("gemm", "bmm", GEMM_BMM_BENCHMARK_SHAPES)
