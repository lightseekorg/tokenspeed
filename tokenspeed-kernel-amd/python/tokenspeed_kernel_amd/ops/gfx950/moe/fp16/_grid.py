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

"""Shared grid / PID-remap helper (from the a16w16 v9 tutorial).

XCD-aware PID remapping + GROUP_SIZE_M workgroup swizzling for L2 cache
locality on MI350/MI355 (8 XCDs, one L2 per XCD). By default adjacent
workgroups land on different XCDs, destroying cache reuse of the shared
operand (in a MoE the reused operand is the per-expert weight tile, which
is shared across the consecutive sorted M-blocks of one expert). Remapping
so adjacent tiles share an XCD, plus GROUP_SIZE_M grouping, recovers that
reuse. See ``v9_beyond_hotloop`` in ROCm/gfx950-gluon-tutorials.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon


@gluon.jit
def get_pids(
    num_pid_m,
    num_pid_n,
    GRID_MN,
    NUM_XCDS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
):
    """Map ``program_id(0)`` to ``(pid_m, pid_n)`` with XCD remap + M-grouping."""
    pid = gl.program_id(axis=0)

    if NUM_XCDS != 1:
        pids_per_xcd = (GRID_MN + NUM_XCDS - 1) // NUM_XCDS
        tall_xcds = GRID_MN % NUM_XCDS
        tall_xcds = NUM_XCDS if tall_xcds == 0 else tall_xcds
        xcd = pid % NUM_XCDS
        local_pid = pid // NUM_XCDS
        if xcd < tall_xcds:
            pid = xcd * pids_per_xcd + local_pid
        else:
            pid = (
                tall_xcds * pids_per_xcd
                + (xcd - tall_xcds) * (pids_per_xcd - 1)
                + local_pid
            )

    if GROUP_SIZE_M == 1:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
    else:
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

    return pid_m, pid_n


@gluon.jit
def n16k32_offsets(offs_k, offs_n, K):
    """Element offsets of ``[k, n]`` (``offs_k [BK]`` within a 32-aligned K
    block, ``offs_n [BN]`` absolute output rows) in one expert's FP8 bank
    packed into N16/K32 tiles (``fp8.weight_preprocess.pack_fp8_weight_n16k32``)
    with reduction width ``K``. A K block of ``BK`` values advances the bank
    by ``BK // 32`` tiles of 512 bytes."""
    k = offs_k[:, None]
    n = offs_n[None, :]
    tile = (n // 16) * (K // 32) + k // 32
    offsets = (tile * 512 + ((k % 32) // 16) * 256 + (n % 16) * 16 + k % 16).to(
        gl.int32
    )
    # Each 16 values of a row along K are contiguous from a multiple of 16,
    # which the divisions hide from the alignment analysis (direct-to-LDS
    # copies need whole 16-byte vectors).
    return gl.max_contiguous(gl.multiple_of(offsets, [16, 1]), [16, 1])
