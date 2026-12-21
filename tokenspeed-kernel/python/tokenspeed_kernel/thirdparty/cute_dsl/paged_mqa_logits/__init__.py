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

"""Blackwell/Rubin CuTe DSL FP8 and MXFP4 paged MQA logits scorers."""

from __future__ import annotations

import functools

import cutlass
import torch
from cutlass import cute
from tokenspeed_kernel.thirdparty.cute_dsl.paged_mqa_logits.fp4_paged_mqa_logits import (
    K31FP4MQALogitsKernel,
    fp4_mma_width,
)
from tokenspeed_kernel.thirdparty.cute_dsl.paged_mqa_logits.fp8_paged_mqa_logits import (
    FP8MQALogitsKernel,
)
from tokenspeed_kernel.thirdparty.cute_dsl.paged_mqa_logits.schedule import (
    SPLIT_KV,
    compile_paged_mqa_schedule,
    compute_paged_mqa_schedule,
)

__all__ = [
    "SPLIT_KV",
    "compile_fp4_paged_mqa_logits",
    "compile_fp8_paged_mqa_logits",
    "compile_paged_mqa_schedule",
    "compute_paged_mqa_schedule",
    "fp4_paged_mqa_logits",
    "fp8_paged_mqa_logits",
    "padded_logits_cols",
]

_COMPUTE_BLOCK_KV = 128
_FP8_MAX_N = 256
_TORCH_TO_CUTLASS = {
    torch.float32: cutlass.Float32,
    torch.bfloat16: cutlass.BFloat16,
    torch.float16: cutlass.Float16,
}


def padded_logits_cols(max_seq_len: int) -> int:
    """Minimum logits row width (multiple of ``SPLIT_KV``) for unconditional tile stores."""
    return ((int(max_seq_len) + SPLIT_KV - 1) // SPLIT_KV) * SPLIT_KV


def _fp8_epi_policy(
    num_heads: int, next_n: int, logits_dtype: torch.dtype
) -> tuple[int, int]:
    if num_heads == 32:
        if logits_dtype == torch.bfloat16:
            return (1, 160)
        return (2, 96) if next_n >= 4 else (1, 96)
    if num_heads == 64:
        if logits_dtype == torch.bfloat16:
            return (1, 160)
        return (2, 128) if next_n >= 3 else (1, 160)
    return (1, 96)


@functools.cache
def compile_fp4_paged_mqa_logits(
    page_size: int,
    num_heads: int,
    head_dim: int,
    next_n: int,
    num_atoms: int,
    num_sms: int,
    logits_dtype: torch.dtype,
    enable_pdl: bool,
    arch: str,
):
    """Compile and cache the MXFP4 paged MQA logits CuTe DSL kernel."""
    cutlass_dtype = _TORCH_TO_CUTLASS[logits_dtype]
    next_n_atom = next_n // num_atoms
    n_tile = next_n_atom * num_heads
    half_d = head_dim // 2
    block_bytes = page_size * (half_d + head_dim // 32)
    kernel = K31FP4MQALogitsKernel(
        block_kv=_COMPUTE_BLOCK_KV,
        phys_block_kv=page_size,
        num_heads=num_heads,
        head_dim=head_dim,
        next_n=next_n_atom,
        num_next_n_atoms=num_atoms,
        num_sms=num_sms,
        logits_dtype=cutlass_dtype,
        pdl=enable_pdl,
    )

    kv_fake = cute.runtime.make_fake_tensor(
        cutlass.Uint8,
        (cute.sym_int(), block_bytes),
        stride=(cute.sym_int64(), 1),
    )
    q_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (kernel.N_sub, half_d, cute.sym_int()), stride_order=(1, 0, 2)
    )
    sf_q_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (n_tile, cute.sym_int()), stride_order=(0, 1)
    )
    w_fake = cute.runtime.make_fake_compact_tensor(
        cutlass_dtype, (n_tile, cute.sym_int()), stride_order=(0, 1)
    )
    logits_fake = cute.runtime.make_fake_tensor(
        cutlass_dtype,
        (cute.sym_int(), cute.sym_int()),
        stride=(cute.sym_int64(), 1),
    )
    bt_fake = cute.runtime.make_fake_tensor(
        cutlass.Int32,
        (cute.sym_int(), cute.sym_int()),
        stride=(cute.sym_int64(), 1),
        assumed_align=4,
    )
    cl_fake = cute.runtime.make_fake_tensor(
        cutlass.Int32, (cute.sym_int(),), stride=(cute.sym_int(),), assumed_align=4
    )
    sm_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (num_sms + 1, 2), stride_order=(1, 0)
    )
    fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    return cute.compile(
        kernel,
        kv_fake,
        q_fake,
        sf_q_fake,
        w_fake,
        logits_fake,
        bt_fake,
        cl_fake,
        sm_fake,
        cutlass.Int32(1),
        cutlass.Int32(1),
        fake_stream,
        options=f"--gpu-arch {arch} --enable-tvm-ffi",
    )


@functools.cache
def compile_fp8_paged_mqa_logits(
    page_size: int,
    num_heads: int,
    head_dim: int,
    next_n: int,
    num_sms: int,
    logits_dtype: torch.dtype,
    kv_scale_is_ue8m0: bool,
    enable_pdl: bool,
    arch: str,
):
    """Compile and cache the FP8 paged MQA logits CuTe DSL kernel."""
    cutlass_dtype = _TORCH_TO_CUTLASS[logits_dtype]
    n_tile = next_n * num_heads
    if n_tile > _FP8_MAX_N:
        raise ValueError(
            f"FP8 paged MQA logits requires next_n * num_heads <= {_FP8_MAX_N}, "
            f"got {next_n} * {num_heads} = {n_tile}"
        )
    block_bytes = page_size * (head_dim + 4)
    num_epi_subtiles, w_cache_regs = _fp8_epi_policy(num_heads, next_n, logits_dtype)

    kv_fake = cute.runtime.make_fake_tensor(
        cutlass.Uint8,
        (cute.sym_int(), block_bytes),
        stride=(cute.sym_int64(), 1),
    )
    q_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (n_tile, head_dim, cute.sym_int()), stride_order=(1, 0, 2)
    )
    w_fake = cute.runtime.make_fake_compact_tensor(
        cutlass_dtype, (n_tile, cute.sym_int()), stride_order=(0, 1)
    )
    logits_fake = cute.runtime.make_fake_tensor(
        cutlass_dtype,
        (cute.sym_int(), cute.sym_int()),
        stride=(cute.sym_int64(), 1),
    )
    bt_fake = cute.runtime.make_fake_tensor(
        cutlass.Int32,
        (cute.sym_int(), cute.sym_int()),
        stride=(cute.sym_int64(), 1),
        assumed_align=4,
    )
    cl_fake = cute.runtime.make_fake_tensor(
        cutlass.Int32, (cute.sym_int(),), stride=(cute.sym_int(),), assumed_align=4
    )
    sm_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (num_sms + 1, 2), stride_order=(1, 0)
    )
    fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    kernel = FP8MQALogitsKernel(
        block_kv=_COMPUTE_BLOCK_KV,
        phys_block_kv=page_size,
        num_heads=num_heads,
        head_dim=head_dim,
        next_n=next_n,
        num_sms=num_sms,
        num_epi_subtiles=num_epi_subtiles,
        epi_dtype=cutlass_dtype,
        acc_dtype=cutlass.Float32,
        output_dtype=cutlass_dtype,
        w_cache_regs=w_cache_regs,
        kv_scale_is_ue8m0=kv_scale_is_ue8m0,
        enable_pdl=enable_pdl,
        arch=arch,
    )
    return cute.compile(
        kernel,
        kv_fake,
        q_fake,
        w_fake,
        logits_fake,
        bt_fake,
        cl_fake,
        sm_fake,
        cutlass.Int32(1),
        cutlass.Int32(1),
        fake_stream,
        options=f"--gpu-arch {arch} --enable-tvm-ffi",
    )


def fp4_paged_mqa_logits(
    q: torch.Tensor,
    q_scales: torch.Tensor,
    kv_pages: torch.Tensor,
    weights: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    page_size: int,
    q_len_per_req: int,
    max_seq_len: int,
    logits_dtype: torch.dtype,
    num_sms: int,
    enable_pdl: bool,
    arch: str,
    schedule_meta: torch.Tensor,
    num_atoms: int,
) -> torch.Tensor:
    """Compute MXFP4 paged MQA logits into a 256-column-aligned output buffer."""
    tokens, num_heads, half_d = q.shape
    head_dim = half_d * 2
    batch_size = tokens // q_len_per_req
    next_n_atom = q_len_per_req // num_atoms
    n_tile = next_n_atom * num_heads
    aligned_cols = padded_logits_cols(max_seq_len)
    # Hot KV-loop stores offset within a single request's next_n_atom rows in Int32
    # from the per-request Int64 base pointer; guard that per-request span here.
    if next_n_atom * aligned_cols >= (1 << 31):
        raise ValueError(
            f"per-request logits span {next_n_atom} * {aligned_cols} exceeds int32"
        )
    if (
        not q.is_contiguous()
        or not q_scales.is_contiguous()
        or not weights.is_contiguous()
    ):
        raise ValueError("q, q_scales, and weights must be contiguous for TMA")
    out = torch.empty((tokens, aligned_cols), dtype=logits_dtype, device=q.device)
    if tokens == 0:
        return out
    fn = compile_fp4_paged_mqa_logits(
        int(page_size),
        int(num_heads),
        int(head_dim),
        int(q_len_per_req),
        int(num_atoms),
        int(num_sms),
        logits_dtype,
        bool(enable_pdl),
        arch,
    )
    num_phys_blocks = int(kv_pages.shape[0])
    total_atoms = batch_size * num_atoms
    fn(
        kv_pages,
        q.view(-1, fp4_mma_width(next_n_atom, num_heads), half_d).permute(1, 2, 0),
        q_scales.view(total_atoms, n_tile).permute(1, 0),
        weights.view(total_atoms, n_tile).permute(1, 0),
        out,
        block_table,
        seq_lens,
        schedule_meta,
        num_phys_blocks,
        total_atoms,
    )
    return out


def fp8_paged_mqa_logits(
    q_fp8: torch.Tensor,
    kv_pages: torch.Tensor,
    weights: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    page_size: int,
    q_len_per_req: int,
    max_seq_len: int,
    logits_dtype: torch.dtype,
    kv_scale_is_ue8m0: bool,
    num_sms: int,
    enable_pdl: bool,
    arch: str,
    schedule_meta: torch.Tensor,
) -> torch.Tensor:
    """Compute FP8 paged MQA logits into a 256-column-aligned output buffer."""
    tokens, num_heads, head_dim = q_fp8.shape
    batch_size = tokens // q_len_per_req
    n_tile = q_len_per_req * num_heads
    aligned_cols = padded_logits_cols(max_seq_len)
    # Hot KV-loop stores offset within a single request's next_n rows in Int32
    # from the per-request Int64 base pointer; guard that per-request span here.
    if q_len_per_req * aligned_cols >= (1 << 31):
        raise ValueError(
            f"per-request logits span {q_len_per_req} * {aligned_cols} exceeds int32"
        )
    if not q_fp8.is_contiguous() or not weights.is_contiguous():
        raise ValueError("q_fp8 and weights must be contiguous for TMA")
    out = torch.empty((tokens, aligned_cols), dtype=logits_dtype, device=q_fp8.device)
    if tokens == 0:
        return out
    fn = compile_fp8_paged_mqa_logits(
        int(page_size),
        int(num_heads),
        int(head_dim),
        int(q_len_per_req),
        int(num_sms),
        logits_dtype,
        bool(kv_scale_is_ue8m0),
        bool(enable_pdl),
        arch,
    )
    num_phys_blocks = int(kv_pages.shape[0])
    fn(
        kv_pages,
        q_fp8.view(torch.uint8).view(batch_size, n_tile, head_dim).permute(1, 2, 0),
        weights.view(batch_size, n_tile).permute(1, 0),
        out,
        block_table,
        seq_lens,
        schedule_meta,
        num_phys_blocks,
        batch_size,
    )
    return out
