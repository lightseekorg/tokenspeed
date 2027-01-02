# Copyright (c) 2025 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted from TensorRT-LLM / FlashInfer (Apache 2.0):
#   flashinfer/attn_scores/kernels/schedule_kernel.py
#   Original copyright: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
#
# TokenSpeed modifications:
# - Group consecutive atoms at runtime so one compiled kernel handles any
#   batch size without a per-request allocation or a batch-dependent JIT.
# - Expand multi-atom requests in-kernel with clamp_min(0) so callers pass
#   native [batch_size] per-request lengths directly.
# - Add compile-time enable_pdl (entry griddepcontrol_wait + launch use_pdl).

"""Dynamic-batch GPU CTA schedule kernel for paged MQA logits."""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import nvvm
from cutlass.utils.smem_allocator import SmemAllocator

SPLIT_KV = 256
# One warp scans a 64 KiB table of int64 work totals. Each entry covers
# as many consecutive atoms as needed to fit the batch in the table.
_PREFIX_ENTRIES = 8192


class DynamicPagedMQALogitsScheduleKernel:
    """Single-warp GPU kernel that computes paged MQA logits CTA schedules.

    Compile-time parameters are strictly static hardware/mode constants
    ``(split_kv, num_sms, enable_pdl)``; ``batch_size``, ``num_atoms``, and
    ``next_n_atom`` are runtime arguments.
    """

    def __init__(
        self,
        split_kv: int,
        num_sms: int,
        *,
        enable_pdl: bool,
    ):
        self.split_kv = split_kv
        self.num_sms = num_sms
        self.enable_pdl = enable_pdl

    @cute.jit
    def __call__(
        self,
        context_lens: cute.Tensor,
        schedule_meta: cute.Tensor,
        batch_size: cutlass.Int32,
        num_atoms: cutlass.Int32,
        next_n_atom: cutlass.Int32,
        skip_scoring_up_to: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            context_lens,
            schedule_meta,
            batch_size,
            num_atoms,
            next_n_atom,
            skip_scoring_up_to,
        ).launch(
            grid=(1, 1, 1),
            block=(32, 1, 1),
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.jit
    def _atom_work(self, context_lens, atom, num_atoms, next_n_atom):
        seq = atom // num_atoms
        remaining = num_atoms - 1 - atom % num_atoms
        length = context_lens[seq] - remaining * next_n_atom
        # Avoid adding split_kv - 1 to a potentially full int32 length.
        splits = cutlass.Int32(0)
        if length > 0:
            splits = (length - 1) // self.split_kv + 1
        return splits, length

    @cute.kernel
    def kernel(
        self,
        context_lens: cute.Tensor,
        schedule_meta: cute.Tensor,
        batch_size: cutlass.Int32,
        num_atoms: cutlass.Int32,
        next_n_atom: cutlass.Int32,
        skip_scoring_up_to: cutlass.Int32,
    ):
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
        num_sms = cutlass.const_expr(self.num_sms)
        max_sm_chunks = cutlass.const_expr((num_sms + 32) // 32)

        lane_idx = cute.arch.lane_idx()
        smem = SmemAllocator()
        prefix_sum = smem.allocate_tensor(
            element_type=cutlass.Int64,
            layout=cute.make_ordered_layout((_PREFIX_ENTRIES,), order=(0,)),
            byte_alignment=128,
        )

        total_atoms = batch_size * num_atoms
        span = cutlass.max(1, (total_atoms + _PREFIX_ENTRIES - 1) // _PREFIX_ENTRIES)
        groups = (total_atoms + span - 1) // span
        sum_carry = cutlass.Int64(0)
        max_length = cutlass.Int32(0)
        base = cutlass.Int32(0)
        while base < groups:
            group = base + lane_idx
            atom = group * span
            end = cutlass.min(atom + span, total_atoms)
            x = cutlass.Int64(0)
            while atom < end:
                splits, length = self._atom_work(
                    context_lens, atom, num_atoms, next_n_atom
                )
                max_length = cutlass.max(max_length, length)
                x = x + splits
                atom = atom + 1
            for i in cutlass.range_constexpr(5):
                offset = 1 << i
                y = cute.arch.shuffle_sync_up(
                    x, offset, mask=0xFFFFFFFF, mask_and_clamp=0
                )
                if lane_idx >= offset:
                    x = x + y
            x = x + sum_carry
            prefix_sum[group] = x
            sum_carry = cute.arch.shuffle_sync(x, 31)
            base = base + 32

        # The last query sees the longest prefix in each verify group.
        # Write every boundary, including the final one, on graph replay.
        if cute.arch.vote_all_sync(max_length <= skip_scoring_up_to):
            for sm in cutlass.range(lane_idx, num_sms + 1, 32, unroll=1):
                schedule_meta[sm, 0] = total_atoms
                schedule_meta[sm, 1] = cutlass.Int32(0)
            nvvm.exit()

        # The upper-bound searches read prefix entries written by other lanes.
        cute.arch.sync_warp()
        total = sum_carry
        q_div = total // num_sms
        r_mod = total % num_sms

        for s in cutlass.range_constexpr(max_sm_chunks):
            sm_idx_local = cutlass.Int32(s * 32) + lane_idx
            if sm_idx_local <= num_sms:
                seg_starts = sm_idx_local * q_div
                if sm_idx_local <= r_mod:
                    seg_starts = seg_starts + sm_idx_local
                else:
                    seg_starts = seg_starts + r_mod

                # Find the first group whose inclusive prefix exceeds the CTA's start.
                lo = cutlass.Int32(0)
                cnt = groups
                while cnt > 0:
                    half = cnt // 2
                    mid = lo + half
                    if prefix_sum[mid] <= seg_starts:
                        lo = mid + 1
                        cnt = cnt - half - 1
                    else:
                        cnt = half
                atom = cutlass.min(lo * span, total_atoms)
                offset = seg_starts
                if lo > 0:
                    offset = offset - prefix_sum[lo - 1]
                # Resolve only the target group. An empty suffix maps to the
                # sentinel (total_atoms, 0), including a partial final group.
                if span > 1:
                    end = cutlass.min(atom + span, total_atoms)
                    while atom < end:
                        splits, _ = self._atom_work(
                            context_lens, atom, num_atoms, next_n_atom
                        )
                        if offset < splits:
                            end = atom
                        else:
                            atom = atom + 1
                            offset = offset - splits
                schedule_meta[sm_idx_local, 0] = atom
                schedule_meta[sm_idx_local, 1] = cutlass.Int32(offset)


@functools.cache
def compile_paged_mqa_schedule(
    split_kv: int,
    num_sms: int,
    enable_pdl: bool,
    arch: str,
):
    """Compile and cache the dynamic-batch schedule kernel."""
    cl_fake = cute.runtime.make_fake_tensor(
        cutlass.Int32, (cute.sym_int(),), stride=(cute.sym_int(),), assumed_align=4
    )
    sm_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (num_sms + 1, 2), stride_order=(1, 0)
    )
    fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    kernel = DynamicPagedMQALogitsScheduleKernel(
        split_kv, num_sms, enable_pdl=enable_pdl
    )
    return cute.compile(
        kernel,
        cl_fake,
        sm_fake,
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(0),
        fake_stream,
        options=f"--gpu-arch {arch} --enable-tvm-ffi",
    )


def compute_paged_mqa_schedule(
    seq_lens: torch.Tensor,
    *,
    num_sms: int,
    num_atoms: int,
    next_n_atom: int,
    skip_scoring_up_to: int,
    enable_pdl: bool,
    arch: str,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Refresh CTA boundaries in a ``[num_sms + 1, 2]`` int32 buffer.

    If all requests fit ``skip_scoring_up_to``, every CTA starts at the end.
    Pass zero when selection requires scores even for short requests.
    """
    batch_size = int(seq_lens.shape[0])
    if out is None:
        out = torch.empty((num_sms + 1, 2), dtype=torch.int32, device=seq_lens.device)
    elif (
        out.shape != (num_sms + 1, 2)
        or out.dtype != torch.int32
        or out.device != seq_lens.device
        or not out.is_contiguous()
    ):
        raise RuntimeError(
            "paged MQA schedule buffer changed shape during replay; "
            f"expected ({num_sms + 1}, 2) int32 on {seq_lens.device}, "
            f"got {tuple(out.shape)} {out.dtype} {out.device}"
        )
    fn = compile_paged_mqa_schedule(SPLIT_KV, int(num_sms), bool(enable_pdl), arch)
    fn(seq_lens, out, batch_size, int(num_atoms), int(next_n_atom), skip_scoring_up_to)
    return out
