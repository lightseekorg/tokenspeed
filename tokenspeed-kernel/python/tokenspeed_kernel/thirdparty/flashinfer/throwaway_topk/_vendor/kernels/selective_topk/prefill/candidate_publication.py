# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modified for TokenSpeed Kimi prefill. See the adjacent NOTICE.


"""Candidate capacity and vectorized loads for prefill selection."""

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op


@dsl_user_op
def _prefetch_l2(gaddr, *, loc=None, ip=None):
    llvm.inline_asm(
        res=None,
        operands_=[gaddr.ir_value(loc=loc, ip=ip)],
        asm_string="prefetch.global.L2 [$0];",
        constraints="l",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def smem_atom_i32_128():
    return cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=128
    )


def _smem_v4_tensor(base_addr, byte_off):
    p = cute.make_ptr(
        cutlass.Int32, base_addr + byte_off, cute.AddressSpace.smem, assumed_align=16
    )
    return cute.make_tensor(p, cute.make_layout((4,)))


def lds128_i32(copy_atom, base_addr, byte_off, frag):
    cute.copy(copy_atom, _smem_v4_tensor(base_addr, byte_off), frag)


def sts128_i32(copy_atom, frag, base_addr, byte_off):
    cute.copy(copy_atom, frag, _smem_v4_tensor(base_addr, byte_off))


def candidate_records_per_row(padded_keys, heads, top_k, budget, max_factor=None):
    """Candidate records each query row may publish for selection.

    At least ``top_k`` and about ``budget`` records, never more than the
    row's 256-aligned keys, and capped at a multiple of ``top_k`` (18x at 4 or
    32 heads, 16x otherwise, unless ``max_factor`` is given).
    """
    wide = heads in (4, 32)
    return min(
        padded_keys,
        (max_factor if max_factor is not None else 18 if wide else 16) * top_k,
        max(
            top_k,
            min((8 if wide else 4) * top_k, ((padded_keys // 2 + 255) // 256) * 256),
            ((budget + 255) // 256) * 256,
        ),
    )
