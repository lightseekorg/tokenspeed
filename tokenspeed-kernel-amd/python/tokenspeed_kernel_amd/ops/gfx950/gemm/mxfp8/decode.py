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

"""Small-M (decode) MXFP8 GEMM for gfx950.

Computes ``A @ B.T`` for E4M3 ``A [M, K]`` and ``B [N, K]`` with native
UE8M0 K32 scales or arbitrary FP32 K128 block scales. Both use FP32
accumulation; the FP32-scale contract produces BF16 output. Decode GEMMs
stream the weight once while the activation stays in L2,
so the kernel is organized around weight bandwidth: small N tiles, optional
split-K to occupy every CU, and a multi-buffered async global-to-LDS pipeline.

For native UE8M0, each K tile runs the scaled FP8 MFMA, which applies the
row and column E8M0 scales of every 32-value group in hardware, as the
large-tile MXFP8 GEMM does. The FP32-scale specialization runs the same FP8
K128 MFMAs unscaled and applies activation then weight scales to each
partial.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, wait_vmem
from tokenspeed_kernel_amd._scratch import stream_scratch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.gemm.splitk import check_splitk_counters

cdna4 = gl.amd.cdna4
async_copy = cdna4.async_copy

MXFP8_SCALE_GROUP = 32
SCALE_GROUP = gl.constexpr(MXFP8_SCALE_GROUP)
_SUPPORTED_OUTPUT_DTYPES = {torch.float16, torch.bfloat16}


def _mxfp8_decode_launch_metadata(grid, kernel, args):
    """Expose algorithmic FLOPs and tensor traffic to Proton."""
    m, n, k = args["M"], args["N"], args["K"]
    scale_values = (
        4 * (m + triton.cdiv(n, 128)) * triton.cdiv(k, 128)
        if args.get("FP32_SCALES", False)
        else (m + n) * (k // MXFP8_SCALE_GROUP)
    )
    split_k = args["SPLIT_K"]
    partial_bytes = 0
    if split_k > 1:
        # Every split writes its FP32 tile; the last split reads them back.
        partial_bytes = 2 * split_k * m * n * 4
    return {
        "name": kernel.name,
        "flops8": 2 * m * n * k,
        "bytes": m * k
        + n * k
        + scale_values
        + m * n * args["c_ptr"].element_size()
        + partial_bytes,
    }


@gluon.constexpr_function
def _operand_shared_layout(dot_layout, shape, dtype, k_dim):
    """K-contiguous padded LDS layout for one MFMA operand tile.

    Prefer the compiler's conflict-free padded layout. It does not cover
    16-wide tiles; those use an identity layout padded every 1 KiB, the
    smallest interval a 64-lane x 16-byte direct-to-LDS copy accepts.
    """
    layout = cdna4.compute_efficient_padded_shared_layout(
        dot_layout, shape, dtype, True
    )
    if layout is None:
        order = [1, 0] if k_dim == 1 else [0, 1]
        layout = gl.PaddedSharedLayout.with_identity_for([[1024, 16]], shape, order)
    return layout


@gluon.constexpr_function
def _copy_layout(shared_layout, shape, num_warps):
    """Global-load layout whose warps each fill one contiguous 1 KiB LDS run.

    Direct-to-LDS copies on gfx950 write one contiguous run per warp, so the
    distributed layout follows the shared layout's own address bits: four
    register bits form each lane's 16-byte vector, the next six bits the
    lanes, then the warps; the rest become extra registers. A tile smaller
    than all warps leaves the surplus warps replicated (predicated off).
    """
    bases = [list(b) for b in shared_layout.offset_bases]
    warp_bits = num_warps.bit_length() - 1
    reg_bases = bases[:4]
    lane_bases = bases[4:10]
    warp_bases = bases[10 : 10 + warp_bits]
    reg_bases += bases[10 + warp_bits :]
    while len(warp_bases) < warp_bits:
        warp_bases.append([0, 0])
    return gl.DistributedLinearLayout(
        reg_bases=reg_bases,
        lane_bases=lane_bases,
        warp_bases=warp_bases,
        block_bases=[],
        shape=shape,
    )


@gluon.constexpr_function
def _scale_shared_layout(rows, groups):
    """LDS layout of one K tile's [rows, groups] scale bytes.

    A scaled 16x16x128 MFMA lane reads group ``lane // 16 + 4 * step`` of its
    row for K step ``step``; storing each row's groups as (group % 4) major
    puts a lane's bytes for all steps of the tile next to each other, so one
    LDS read fetches them.
    """
    steps = max(groups // 4, 1)
    bases = []
    s = 1
    while s < steps:
        bases.append([0, 4 * s])
        s *= 2
    g = 1
    while g < min(groups, 4):
        bases.append([0, g])
        g *= 2
    r = 1
    while r < rows:
        bases.append([r, 0])
        r *= 2
    return gl.SharedLinearLayout(offset_bases=bases)


@gluon.jit
def _remap_xcd(pid, num_programs, NUM_XCDS: gl.constexpr):
    # Hardware dispatches program i to XCD i % NUM_XCDS; give each XCD a
    # contiguous range of program ids instead.
    pids_per_xcd = (num_programs + NUM_XCDS - 1) // NUM_XCDS
    tall_xcds = num_programs % NUM_XCDS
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
    return pid


@gluon.jit
def _issue_stage(
    smem_a,
    smem_b,
    a_ptr,
    b_ptr,
    a_scales_ptr,
    b_scales_ptr,
    a_offsets,
    b_offsets,
    as_offsets,
    bs_offsets,
    a_k_offs,
    b_k_offs,
    a_row_mask,
    as_cols,
    bs_cols,
    k0,
    k_begin,
    K: gl.constexpr,
    K_TAIL: gl.constexpr,
    GROUPS_PER_TILE: gl.constexpr,
    FP32_SCALES: gl.constexpr,
    ALIGNED_VALUES: gl.constexpr,
    stride_ask,
    stride_bsk,
    b_reg_offsets,
    B_PRESHUFFLED: gl.constexpr,
):
    """Start loading one K tile: scales into registers, values into LDS.

    With ``B_PRESHUFFLED`` the weight values load straight into registers in the
    MFMA operand layout (no LDS); only the activation tile goes through LDS,
    and the split's scales already sit in LDS.

    Otherwise scales load per 128-value group. UE8M0 scales load as one
    [rows, 4] tile per operand in the scaled MFMA's scale layout, so each
    lane's scale byte has its own register: two bytes in one register would
    make the compiler pack them, and the pack waits for the loads. FP32
    scales load one row-scale vector for A and one column-scale vector for
    B, laid out like the accumulator's rows and columns. Scales go first:
    loads retire in issue order, so the wait for this tile's values also
    covers its scales.
    """
    # Advance the scalar base pointers rather than the per-lane offsets, so a
    # runtime K loop adds nothing per lane and keeps no extra offset vectors.
    a_s = ()
    b_s = ()
    b_v = ()
    if B_PRESHUFFLED:
        # _mma_tile reads the tile's scales from LDS at its index.
        # Preshuffled: K advances in 1 KiB blocks of 64 K.
        b_v = cdna4.buffer_load(b_ptr + k0 * 16, b_reg_offsets)
        async_copy.buffer_load_to_shared(smem_a, a_ptr + k0, a_offsets, mask=a_row_mask)
    else:
        for g in gl.static_range(GROUPS_PER_TILE):
            if FP32_SCALES:
                group = k0 // 128 + g
                if K_TAIL:
                    group = gl.minimum(group, (K - 1) // 128 - k_begin // 128)
                a_g = cdna4.buffer_load(
                    a_scales_ptr + gl.cast(group, gl.int64) * stride_ask, as_offsets
                )
                b_g = cdna4.buffer_load(
                    b_scales_ptr + gl.cast(group, gl.int64) * stride_bsk, bs_offsets
                )
            elif K_TAIL:
                # Groups past K load scale 1.0 (code 127) for their zero-filled
                # values: a byte read past the row could be NaN (0xFF) or past
                # the allocation.
                kg = (k0 + g * 128) // SCALE_GROUP
                group = k_begin // SCALE_GROUP + kg
                a_g = cdna4.buffer_load(
                    a_scales_ptr + kg,
                    as_offsets,
                    mask=as_cols + group < K // SCALE_GROUP,
                    other=127,
                )
                b_g = cdna4.buffer_load(
                    b_scales_ptr + kg,
                    bs_offsets,
                    mask=bs_cols + group < K // SCALE_GROUP,
                    other=127,
                )
            else:
                kg = (k0 + g * 128) // SCALE_GROUP
                a_g = cdna4.buffer_load(a_scales_ptr + kg, as_offsets)
                b_g = cdna4.buffer_load(b_scales_ptr + kg, bs_offsets)
            a_s = a_s + (a_g,)
            b_s = b_s + (b_g,)
        if not ALIGNED_VALUES:
            smem_a.store(
                cdna4.buffer_load(
                    a_ptr + k0,
                    a_offsets,
                    mask=a_row_mask & (a_k_offs + k0 < K)[None, :],
                    other=0.0,
                )
            )
            smem_b.store(
                cdna4.buffer_load(
                    b_ptr + k0,
                    b_offsets,
                    mask=(b_k_offs + k0 < K)[:, None],
                    other=0.0,
                )
            )
        elif K_TAIL:
            # Zero both operands past K: an unmasked B tail would read the next
            # row, and zero times a NaN code would poison the accumulator.
            async_copy.buffer_load_to_shared(
                smem_a,
                a_ptr + k0,
                a_offsets,
                mask=a_row_mask & (a_k_offs + k0 < K)[None, :],
            )
            async_copy.buffer_load_to_shared(
                smem_b, b_ptr + k0, b_offsets, mask=(b_k_offs + k0 < K)[:, None]
            )
        else:
            async_copy.buffer_load_to_shared(
                smem_a, a_ptr + k0, a_offsets, mask=a_row_mask
            )
            async_copy.buffer_load_to_shared(smem_b, b_ptr + k0, b_offsets)
    async_copy.commit_group()
    return a_s, b_s, b_v


@gluon.jit
def _mma_tile(
    buf_a,
    buf_b,
    a_s,
    b_s,
    b_v,
    acc,
    dot_a: gl.constexpr,
    dot_b: gl.constexpr,
    mfma: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    GROUPS_PER_TILE: gl.constexpr,
    FP32_SCALES: gl.constexpr,
    B_PRESHUFFLED: gl.constexpr,
    t,
    smem_as,
    smem_bs,
    scale_a: gl.constexpr,
    scale_b: gl.constexpr,
):
    """Accumulate one K tile with the arithmetic of its scale contract."""
    if B_PRESHUFFLED:
        a_s = smem_as.index(t).load(scale_a)
        b_s = smem_bs.index(t).load(scale_b)
        acc = cdna4.mfma_scaled(buf_a.load(dot_a), a_s, "e4m3", b_v, b_s, "e4m3", acc)
    else:
        for g in gl.static_range(GROUPS_PER_TILE):
            a = buf_a.slice(g * 128, 128, dim=1).load(dot_a)
            b = buf_b.slice(g * 128, 128, dim=0).load(dot_b)
            if FP32_SCALES:
                partial = cdna4.mfma_scaled(
                    a,
                    None,
                    "e4m3",
                    b,
                    None,
                    "e4m3",
                    gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfma),
                )
                acc = gl.fma(partial * a_s[g][:, None], b_s[g][None, :], acc)
            else:
                acc = cdna4.mfma_scaled(a, a_s[g], "e4m3", b, b_s[g], "e4m3", acc)
    return acc


@gluon.jit
def _swiglu_weight_rows(cols, INTER: gl.constexpr):
    """Return the weight rows of a SwiGLU tile's columns.

    Each 64 columns hold 32 gate rows, then the matching 32 up rows
    (``INTER`` rows later).
    """
    w = cols % 64
    act = (cols // 64) * 32 + w % 32
    return act + INTER * (w // 32)


@gluon.jit
def _steady_step(
    t,
    scales,
    acc,
    smem_a,
    smem_b,
    a_ptr,
    b_ptr,
    a_scales_ptr,
    b_scales_ptr,
    a_offsets,
    b_offsets,
    as_offsets,
    bs_offsets,
    a_k_offs,
    b_k_offs,
    a_row_mask,
    as_cols,
    bs_cols,
    k_begin,
    K: gl.constexpr,
    K_TAIL: gl.constexpr,
    GROUPS_PER_TILE: gl.constexpr,
    FP32_SCALES: gl.constexpr,
    ALIGNED_VALUES: gl.constexpr,
    stride_ask,
    stride_bsk,
    b_reg_offsets,
    B_PRESHUFFLED: gl.constexpr,
    dot_a: gl.constexpr,
    dot_b: gl.constexpr,
    mfma: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    smem_as,
    smem_bs,
    scale_a: gl.constexpr,
    scale_b: gl.constexpr,
):
    """One steady-state K step: wait for stage t, issue stage t + NUM_BUFFERS - 1, accumulate stage t."""
    # Every iteration issues one stage, so NUM_BUFFERS - 2 stay in flight.
    async_copy.wait_group(NUM_BUFFERS - 2)
    a_s, b_s, b_v = scales[0]
    issue = t + NUM_BUFFERS - 1
    next_scales = _issue_stage(
        smem_a.index(issue % NUM_BUFFERS),
        smem_b.index(issue % NUM_BUFFERS),
        a_ptr,
        b_ptr,
        a_scales_ptr,
        b_scales_ptr,
        a_offsets,
        b_offsets,
        as_offsets,
        bs_offsets,
        a_k_offs,
        b_k_offs,
        a_row_mask,
        as_cols,
        bs_cols,
        issue * BLOCK_K,
        k_begin,
        K,
        K_TAIL,
        GROUPS_PER_TILE,
        FP32_SCALES,
        ALIGNED_VALUES,
        stride_ask,
        stride_bsk,
        b_reg_offsets,
        B_PRESHUFFLED,
    )
    acc = _mma_tile(
        smem_a.index(t % NUM_BUFFERS),
        smem_b.index(t % NUM_BUFFERS),
        a_s,
        b_s,
        b_v,
        acc,
        dot_a,
        dot_b,
        mfma,
        BLOCK_M,
        BLOCK_N,
        GROUPS_PER_TILE,
        FP32_SCALES,
        B_PRESHUFFLED,
        t,
        smem_as,
        smem_bs,
        scale_a,
        scale_b,
    )
    scales = scales[1:] + (next_scales,)
    return scales, acc


# M follows the batch; without do_not_specialize its value-1 and
# divisible-by-16 classes would each compile another binary.
@gluon.jit(launch_metadata=_mxfp8_decode_launch_metadata, do_not_specialize=("M",))
def gluon_mm_mxfp8_decode_gfx950(
    a_ptr,
    b_ptr,
    a_scales_ptr,
    b_scales_ptr,
    c_ptr,
    partial_ptr,
    counter_ptr,
    M,
    N,
    K: gl.constexpr,
    stride_am,
    stride_bn,
    stride_asm,
    stride_bsn,
    stride_cm,
    stride_ask,
    stride_bsk,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    SPLIT_K: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    FP32_SCALES: gl.constexpr,
    ALIGNED_VALUES: gl.constexpr,
    q_ptr,
    qs_ptr,
    stride_qm,
    stride_qsm,
    SWIGLU: gl.constexpr,
    INTER: gl.constexpr,
    HAS_LIMIT: gl.constexpr,
    LIMIT: gl.constexpr,
    B_PRESHUFFLED: gl.constexpr,
    SCALE_TILES: gl.constexpr,
    GROUP_N: gl.constexpr,
    stride_ag,
    stride_asg,
    QUANT: gl.constexpr,
):
    """Multi-buffered FP8 GEMM for decode-sized ``M``.

    Program ids enumerate (split, n tile, m tile) with the M tile fastest, so
    programs that share a weight tile are adjacent and, after the XCD remap,
    share one XCD's L2. Each program streams its K slice through a
    ``NUM_BUFFERS``-deep ring of LDS buffers filled by async copies; the
    scale bytes of each K tile are loaded into registers just ahead of its
    values. The ring's fill and drain and fewer than ``NUM_BUFFERS`` steady
    stages are unrolled; the other steady stages run in a runtime loop of one
    or ``NUM_BUFFERS`` stages per iteration, so code size and compile time do
    not grow with ``K``.

    With ``SPLIT_K > 1`` each split stores its FP32 partial tile and bumps the
    tile's arrival counter; the last arriving split sums all partials in split
    order (deterministic), writes C, and resets the counter for the next
    launch.

    With ``SWIGLU`` the weight is ``[gate | up]`` (``2 INTER`` rows) and every
    64 tile columns pair 32 gate rows with their up rows. The epilogue rounds
    the products to BF16 as C, applies ``silu(gate) * up`` (gate at most
    ``LIMIT``, up within it), rounds to BF16, and stores the group-32 E4M3
    codes ``[M, INTER]`` and UE8M0 exponents ``[M, INTER / 32]`` instead of C,
    as ``silu_and_mul_quantize_fp8_group32`` would.

    With ``GROUP_N > 0`` the weight stacks groups of ``GROUP_N`` rows and the
    tiles of group ``g`` read the activation and its scales ``g * stride_ag``
    and ``g * stride_asg`` further on (a grouped projection in one launch).

    With ``QUANT`` the epilogue rounds C to BF16 and stores its group-32 E4M3
    codes ``[M, N]`` and UE8M0 exponents ``[M, N / 32]`` instead of C.
    """
    gl.static_assert(NUM_BUFFERS >= 2)
    gl.static_assert(BLOCK_K % 128 == 0)
    NUM_WARPS: gl.constexpr = WARPS_M * WARPS_N
    K_TILES: gl.constexpr = (K + BLOCK_K - 1) // BLOCK_K
    gl.static_assert(K_TILES % SPLIT_K == 0)
    TILES_PER_SPLIT: gl.constexpr = K_TILES // SPLIT_K
    gl.static_assert(TILES_PER_SPLIT >= NUM_BUFFERS - 1)
    K_TAIL: gl.constexpr = K % BLOCK_K != 0

    pid = gl.program_id(axis=0)
    num_pid_m = gl.cdiv(M, BLOCK_M)
    num_pid_n = gl.cdiv(N, BLOCK_N)
    num_tiles = num_pid_m * num_pid_n
    if NUM_XCDS > 1:
        pid = _remap_xcd(pid, num_tiles * SPLIT_K, NUM_XCDS)
    tile = pid % num_tiles
    split = pid // num_tiles
    pid_m = tile % num_pid_m
    pid_n = tile // num_pid_m
    k_begin = split * (TILES_PER_SPLIT * BLOCK_K)
    if GROUP_N > 0:
        gl.static_assert(GROUP_N % BLOCK_N == 0)
        group = (pid_n * BLOCK_N) // GROUP_N
        a_ptr = a_ptr + group * stride_ag
        a_scales_ptr = a_scales_ptr + group * stride_asg

    GROUPS_PER_TILE: gl.constexpr = BLOCK_K // 128
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 128],
        transposed=True,
        warps_per_cta=[WARPS_M, WARPS_N],
    )
    # With per-group scales, k_width 16 keeps each lane's K values inside the
    # 32-value groups its scale bytes cover; 32 would straddle two groups.
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mfma, 32 if FP32_SCALES else 16)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mfma, 32 if FP32_SCALES else 16)
    row_layout: gl.constexpr = gl.SliceLayout(1, mfma)
    col_layout: gl.constexpr = gl.SliceLayout(0, mfma)

    shared_a: gl.constexpr = _operand_shared_layout(
        dot_a, [BLOCK_M, BLOCK_K], a_ptr.dtype.element_ty, 1
    )
    shared_b: gl.constexpr = _operand_shared_layout(
        dot_b, [BLOCK_K, BLOCK_N], b_ptr.dtype.element_ty, 0
    )
    gload_a: gl.constexpr = _copy_layout(shared_a, [BLOCK_M, BLOCK_K], NUM_WARPS)
    gload_b: gl.constexpr = _copy_layout(shared_b, [BLOCK_K, BLOCK_N], NUM_WARPS)
    smem_a = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [NUM_BUFFERS, BLOCK_M, BLOCK_K], shared_a
    )
    if B_PRESHUFFLED:
        smem_b = smem_a
    else:
        smem_b = gl.allocate_shared_memory(
            b_ptr.dtype.element_ty, [NUM_BUFFERS, BLOCK_K, BLOCK_N], shared_b
        )
    # Buffer instructions take 32-bit byte offsets from each tile's base.
    m0 = pid_m * BLOCK_M
    n0 = pid_n * BLOCK_N
    a_ptr += m0.to(gl.int64) * stride_am + k_begin
    b0 = n0 // 2 if SWIGLU else n0
    if B_PRESHUFFLED:
        # In the preshuffled copy (contiguous, so stride_bn == K) row block
        # b0 // 16 starts b0 * K bytes in and K block k_begin // 64 starts
        # 16 * k_begin bytes into it.
        b_ptr += b0.to(gl.int64) * stride_bn + k_begin * 16
    else:
        b_ptr += b0.to(gl.int64) * stride_bn + k_begin

    # The weight loads straight into registers in the MFMA operand layout from
    # its preshuffled copy (preshuffle_mxfp8_decode_weight): 1 KiB blocks of
    # 16 rows x 64 K, a lane's 16 K values contiguous, the 64 lanes of one
    # load reading one contiguous run. Offsets count from the tile's base.
    bd_k = gl.arange(0, BLOCK_K, gl.SliceLayout(1, dot_b))
    if SWIGLU:
        bd_n = _swiglu_weight_rows(
            gl.arange(0, BLOCK_N, gl.SliceLayout(0, dot_b)), INTER
        )
    else:
        bd_n = gl.minimum(gl.arange(0, BLOCK_N, gl.SliceLayout(0, dot_b)), N - 1 - n0)
    b_reg_offsets = ((bd_n // 16) * (K // 64) * 1024 + (bd_n % 16) * 16)[None, :] + (
        (bd_k // 64) * 1024 + ((bd_k % 64) // 16) * 256 + bd_k % 16
    )[:, None]
    b_reg_offsets = gl.max_contiguous(gl.multiple_of(b_reg_offsets, [16, 1]), [16, 1])

    offs_am = gl.arange(0, BLOCK_M, gl.SliceLayout(1, gload_a))
    a_k_offs = gl.arange(0, BLOCK_K, gl.SliceLayout(0, gload_a))
    # Mask A past M and clamp B past N. The store mask drops both.
    a_row_mask = (m0 + offs_am < M)[:, None]
    a_offsets = offs_am[:, None] * gl.cast(stride_am, gl.int32) + a_k_offs[None, :]
    if ALIGNED_VALUES:
        a_offsets = gl.max_contiguous(gl.multiple_of(a_offsets, [1, 16]), [1, 16])

    offs_bn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, gload_b))
    b_k_offs = gl.arange(0, BLOCK_K, gl.SliceLayout(1, gload_b))
    if SWIGLU:
        b_rows = _swiglu_weight_rows(offs_bn, INTER)
    else:
        b_rows = gl.minimum(offs_bn, N - 1 - n0)
    b_offsets = b_rows[None, :] * gl.cast(stride_bn, gl.int32) + b_k_offs[:, None]
    if ALIGNED_VALUES:
        b_offsets = gl.max_contiguous(gl.multiple_of(b_offsets, [16, 1]), [16, 1])
    if K_TAIL or not ALIGNED_VALUES:
        a_k_offs = a_k_offs + k_begin
        b_k_offs = b_k_offs + k_begin

    as_cols = 0
    bs_cols = 0
    a_scales_ptr += m0.to(gl.int64) * stride_asm
    if FP32_SCALES:
        as_rows = gl.minimum(gl.arange(0, BLOCK_M, row_layout), M - 1 - m0)
        bs_rows = gl.minimum(gl.arange(0, BLOCK_N, col_layout), N - 1 - n0)
        a_scales_ptr += (k_begin // 128).to(gl.int64) * stride_ask
        b_scales_ptr += (n0 // 128).to(gl.int64) * stride_bsn
        b_scales_ptr += (k_begin // 128).to(gl.int64) * stride_bsk
        bs_rows = (n0 % 128 + bs_rows) // 128
        as_offsets = as_rows * gl.cast(stride_asm, gl.int32)
        bs_offsets = bs_rows * gl.cast(stride_bsn, gl.int32)
    else:
        a_scales_ptr += k_begin // SCALE_GROUP
        b_scales_ptr += b0.to(gl.int64) * stride_bsn
        b_scales_ptr += k_begin // SCALE_GROUP
        # Register scales are per 128-value group; the preshuffled path reads
        # a whole K tile's scales from LDS.
        SCALE_COLS: gl.constexpr = (
            BLOCK_K // SCALE_GROUP if B_PRESHUFFLED else 128 // SCALE_GROUP
        )
        scale_a: gl.constexpr = cdna4.get_mfma_scale_layout(
            dot_a, [BLOCK_M, SCALE_COLS]
        )
        scale_b: gl.constexpr = cdna4.get_mfma_scale_layout(
            dot_b, [BLOCK_N, SCALE_COLS]
        )
        as_rows = gl.minimum(
            gl.arange(0, BLOCK_M, gl.SliceLayout(1, scale_a)), M - 1 - m0
        )
        bs_cols_in_tile = gl.arange(0, BLOCK_N, gl.SliceLayout(1, scale_b))
        if SWIGLU:
            bs_rows = _swiglu_weight_rows(bs_cols_in_tile, INTER)
        else:
            bs_rows = gl.minimum(bs_cols_in_tile, N - 1 - n0)
        as_cols = (
            gl.arange(0, SCALE_COLS, gl.SliceLayout(0, scale_a))[None, :]
            + 0 * as_rows[:, None]
        )
        bs_cols = (
            gl.arange(0, SCALE_COLS, gl.SliceLayout(0, scale_b))[None, :]
            + 0 * bs_rows[:, None]
        )
        as_offsets = as_rows[:, None] * gl.cast(stride_asm, gl.int32) + as_cols
        bs_offsets = bs_rows[:, None] * gl.cast(stride_bsn, gl.int32) + bs_cols

    if FP32_SCALES:
        scale_a: gl.constexpr = mfma
        scale_b: gl.constexpr = mfma
    smem_as = smem_a
    smem_bs = smem_a
    scale_loads = ()
    if B_PRESHUFFLED:
        # Every scale byte of this split, one [rows, groups] tile per K tile,
        # loaded once. The loads go out before the pipeline fill and land in
        # LDS after it, so their latency overlaps the fill's.
        GPT: gl.constexpr = BLOCK_K // SCALE_GROUP
        sl2: gl.constexpr = gl.BlockedLayout([1, GPT], [64, 1], [NUM_WARPS, 1], [1, 0])
        sh_a: gl.constexpr = _scale_shared_layout(BLOCK_M, GPT)
        sh_b: gl.constexpr = _scale_shared_layout(BLOCK_N, GPT)
        sg = gl.arange(0, GPT, gl.SliceLayout(0, sl2))
        sr_a = gl.minimum(gl.arange(0, BLOCK_M, gl.SliceLayout(1, sl2)), M - 1 - m0)
        if SWIGLU:
            sr_b = _swiglu_weight_rows(
                gl.arange(0, BLOCK_N, gl.SliceLayout(1, sl2)), INTER
            )
        else:
            sr_b = gl.minimum(gl.arange(0, BLOCK_N, gl.SliceLayout(1, sl2)), N - 1 - n0)
        # The launcher checks every scale row starts GPT-byte aligned, so each
        # lane loads its row's tile bytes at once. The scale pointers already
        # sit at this tile's rows and split.
        sa_base = sr_a[:, None] * gl.cast(stride_asm, gl.int32) + sg[None, :]
        sa_base = gl.max_contiguous(gl.multiple_of(sa_base, [1, GPT]), [1, GPT])
        sb_base = sr_b[:, None] * gl.cast(stride_bsn, gl.int32) + sg[None, :]
        sb_base = gl.max_contiguous(gl.multiple_of(sb_base, [1, GPT]), [1, GPT])
        smem_as = gl.allocate_shared_memory(gl.uint8, [SCALE_TILES, BLOCK_M, GPT], sh_a)
        smem_bs = gl.allocate_shared_memory(gl.uint8, [SCALE_TILES, BLOCK_N, GPT], sh_b)
        for i in gl.static_range(TILES_PER_SPLIT):
            scale_loads = scale_loads + (
                (
                    cdna4.buffer_load(a_scales_ptr + i * GPT, sa_base),
                    cdna4.buffer_load(b_scales_ptr + i * GPT, sb_base),
                ),
            )

    # Software pipeline over the K tiles: fill NUM_BUFFERS - 1 stages, run the
    # steady stages (each consumes one stage and issues the next), then drain.
    # The in-flight stages ride in a register tuple, oldest first. A runtime
    # loop that rotates the tuple every stage makes the compiler copy
    # registers that in-flight loads still write, and each copy waits for its
    # load: the ring holds about two stages. So a long loop runs a whole
    # rotation per iteration, and each new stage takes the registers of a
    # consumed stage. With register scales, that is NUM_BUFFERS stages; other
    # loops keep one stage per iteration: a ring of three buffers holds one
    # stage anyway, and LLVM unrolls a short loop whole (a loop of two
    # NUM_BUFFERS-stage iterations gets its scale masks scheduled at the top,
    # where they wait for the previous iteration's loads). The fill also runs
    # the steady stages that the loop leaves over. The preshuffled weight's
    # registers rotate with the NUM_BUFFERS - 1 stage tuple, so that loop runs
    # NUM_BUFFERS - 1 stages per iteration and the leftover stages after it.
    STEADY: gl.constexpr = TILES_PER_SPLIT - (NUM_BUFFERS - 1)
    UNROLL: gl.constexpr = (
        NUM_BUFFERS - 1
        if B_PRESHUFFLED
        else (NUM_BUFFERS if NUM_BUFFERS > 3 and STEADY >= 3 * NUM_BUFFERS else 1)
    )
    HEAD: gl.constexpr = 0 if B_PRESHUFFLED else STEADY % UNROLL
    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfma)
    scales = ()
    for t in gl.static_range(NUM_BUFFERS - 1 + HEAD):
        if t >= NUM_BUFFERS - 1:
            async_copy.wait_group(NUM_BUFFERS - 2)
        scales = scales + (
            _issue_stage(
                smem_a.index(t % NUM_BUFFERS),
                smem_b.index(t % NUM_BUFFERS),
                a_ptr,
                b_ptr,
                a_scales_ptr,
                b_scales_ptr,
                a_offsets,
                b_offsets,
                as_offsets,
                bs_offsets,
                a_k_offs,
                b_k_offs,
                a_row_mask,
                as_cols,
                bs_cols,
                t * BLOCK_K,
                k_begin,
                K,
                K_TAIL,
                GROUPS_PER_TILE,
                FP32_SCALES,
                ALIGNED_VALUES,
                stride_ask,
                stride_bsk,
                b_reg_offsets,
                B_PRESHUFFLED,
            ),
        )
        if t >= NUM_BUFFERS - 1:
            a_s, b_s, b_v = scales[0]
            acc = _mma_tile(
                smem_a.index((t + 1) % NUM_BUFFERS),
                smem_b.index((t + 1) % NUM_BUFFERS),
                a_s,
                b_s,
                b_v,
                acc,
                dot_a,
                dot_b,
                mfma,
                BLOCK_M,
                BLOCK_N,
                GROUPS_PER_TILE,
                FP32_SCALES,
                B_PRESHUFFLED,
                t - (NUM_BUFFERS - 1),
                smem_as,
                smem_bs,
                scale_a,
                scale_b,
            )
            scales = scales[1:]

    if B_PRESHUFFLED:
        for i in gl.static_range(TILES_PER_SPLIT):
            smem_as.index(i).store(scale_loads[i][0])
            smem_bs.index(i).store(scale_loads[i][1])
        gl.barrier()
        for t0 in range(0, STEADY - STEADY % UNROLL, UNROLL):
            for j in gl.static_range(UNROLL):
                scales, acc = _steady_step(
                    t0 + j,
                    scales,
                    acc,
                    smem_a,
                    smem_b,
                    a_ptr,
                    b_ptr,
                    a_scales_ptr,
                    b_scales_ptr,
                    a_offsets,
                    b_offsets,
                    as_offsets,
                    bs_offsets,
                    a_k_offs,
                    b_k_offs,
                    a_row_mask,
                    as_cols,
                    bs_cols,
                    k_begin,
                    K,
                    K_TAIL,
                    GROUPS_PER_TILE,
                    FP32_SCALES,
                    ALIGNED_VALUES,
                    stride_ask,
                    stride_bsk,
                    b_reg_offsets,
                    B_PRESHUFFLED,
                    dot_a,
                    dot_b,
                    mfma,
                    BLOCK_M,
                    BLOCK_N,
                    BLOCK_K,
                    NUM_BUFFERS,
                    smem_as,
                    smem_bs,
                    scale_a,
                    scale_b,
                )
        for j in gl.static_range(STEADY % UNROLL):
            scales, acc = _steady_step(
                STEADY - STEADY % UNROLL + j,
                scales,
                acc,
                smem_a,
                smem_b,
                a_ptr,
                b_ptr,
                a_scales_ptr,
                b_scales_ptr,
                a_offsets,
                b_offsets,
                as_offsets,
                bs_offsets,
                a_k_offs,
                b_k_offs,
                a_row_mask,
                as_cols,
                bs_cols,
                k_begin,
                K,
                K_TAIL,
                GROUPS_PER_TILE,
                FP32_SCALES,
                ALIGNED_VALUES,
                stride_ask,
                stride_bsk,
                b_reg_offsets,
                B_PRESHUFFLED,
                dot_a,
                dot_b,
                mfma,
                BLOCK_M,
                BLOCK_N,
                BLOCK_K,
                NUM_BUFFERS,
                smem_as,
                smem_bs,
                scale_a,
                scale_b,
            )
    else:
        for i in range(STEADY // UNROLL):
            for j in gl.static_range(UNROLL):
                scales, acc = _steady_step(
                    HEAD + i * UNROLL + j,
                    scales,
                    acc,
                    smem_a,
                    smem_b,
                    a_ptr,
                    b_ptr,
                    a_scales_ptr,
                    b_scales_ptr,
                    a_offsets,
                    b_offsets,
                    as_offsets,
                    bs_offsets,
                    a_k_offs,
                    b_k_offs,
                    a_row_mask,
                    as_cols,
                    bs_cols,
                    k_begin,
                    K,
                    K_TAIL,
                    GROUPS_PER_TILE,
                    FP32_SCALES,
                    ALIGNED_VALUES,
                    stride_ask,
                    stride_bsk,
                    b_reg_offsets,
                    B_PRESHUFFLED,
                    dot_a,
                    dot_b,
                    mfma,
                    BLOCK_M,
                    BLOCK_N,
                    BLOCK_K,
                    NUM_BUFFERS,
                    smem_as,
                    smem_bs,
                    scale_a,
                    scale_b,
                )
    for e in gl.static_range(NUM_BUFFERS - 1):
        t = STEADY + e
        async_copy.wait_group(NUM_BUFFERS - 2 - e)
        a_s, b_s, b_v = scales[e]
        acc = _mma_tile(
            smem_a.index(t % NUM_BUFFERS),
            smem_b.index(t % NUM_BUFFERS),
            a_s,
            b_s,
            b_v,
            acc,
            dot_a,
            dot_b,
            mfma,
            BLOCK_M,
            BLOCK_N,
            GROUPS_PER_TILE,
            FP32_SCALES,
            B_PRESHUFFLED,
            t,
            smem_as,
            smem_bs,
            scale_a,
            scale_b,
        )

    offs_cm = gl.arange(0, BLOCK_M, gl.SliceLayout(1, mfma))
    offs_cn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, mfma))
    cm = m0 + offs_cm
    cn = n0 + offs_cn
    if SPLIT_K > 1:
        tile_elems: gl.constexpr = BLOCK_M * BLOCK_N
        partial_base = partial_ptr + tile.to(gl.int64) * tile_elems
        split_stride = num_tiles.to(gl.int64) * tile_elems
        partial_offsets = offs_cm[:, None] * BLOCK_N + offs_cn[None, :]
        cdna4.buffer_store(
            ptr=partial_base + split * split_stride,
            offsets=partial_offsets,
            stored_value=acc,
            cache=".wt",
        )
        # Publish the partial without an acq_rel atomic, whose L2 writeback and
        # invalidate cost more than the GEMM: ".wt" writes through to memory,
        # every wave waits for its stores to complete (vmcnt), and the barrier
        # orders all waves' stores before the counter bump.
        wait_vmem()
        gl.barrier()
        old = gl.atomic_add(counter_ptr + tile, 1, sem="relaxed", scope="gpu")
        if old != SPLIT_K - 1:
            return
        # Sum in split order, not arrival order, so results are deterministic.
        # ".cv" bypasses caches so partials from other XCDs are not stale.
        acc = cdna4.buffer_load(
            ptr=partial_base,
            offsets=partial_offsets,
            cache=".cv",
        )
        for s in gl.static_range(1, SPLIT_K):
            acc += cdna4.buffer_load(
                ptr=partial_base + s * split_stride,
                offsets=partial_offsets,
                cache=".cv",
            )
        gl.store(counter_ptr + tile, 0)
    if SWIGLU:
        # Pair each 32 gate columns with their up columns through LDS.
        gl.static_assert(BLOCK_N % 64 == 0)
        smem_c = gl.allocate_shared_memory(
            gl.bfloat16, [BLOCK_M, BLOCK_N], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        )
        smem_c.store(acc.to(gl.bfloat16))
        gl.barrier()
        group_layout: gl.constexpr = gl.BlockedLayout(
            [1, 8], [16, 4], [NUM_WARPS, 1], [1, 0]
        )
        # Row bases in int64; offsets within the tile stay int32.
        q_row0 = pid_m.to(gl.int64) * BLOCK_M
        q_tile = q_ptr + q_row0 * stride_qm
        qs_tile = qs_ptr + q_row0 * stride_qsm
        local_rows = gl.arange(0, BLOCK_M, gl.SliceLayout(1, group_layout))
        valid_rows = pid_m * BLOCK_M + local_rows < M
        q_cols = gl.arange(0, 32, gl.SliceLayout(0, group_layout))
        for j in gl.static_range(BLOCK_N // 64):
            gate = smem_c.slice(64 * j, 32, 1).load(group_layout).to(gl.float32)
            up = smem_c.slice(64 * j + 32, 32, 1).load(group_layout).to(gl.float32)
            if HAS_LIMIT:
                gate = gl.minimum(gate, LIMIT)
                up = gl.minimum(gl.maximum(up, -LIMIT), LIMIT)
            h = (gate * (1.0 / (1.0 + gl.exp(-gate))) * up).to(gl.bfloat16)
            h = h.to(gl.float32)
            amax = gl.maximum(gl.max(gl.abs(h), axis=1), 1.0e-4)
            bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
            exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
            inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
            group = pid_n * (BLOCK_N // 64) + j
            gl.store(
                q_tile + local_rows[:, None] * stride_qm + group * 32 + q_cols[None, :],
                (h * inverse[:, None]).to(gl.float8e4nv),
                mask=valid_rows[:, None],
            )
            gl.store(
                qs_tile + local_rows * stride_qsm + group,
                exponent.to(gl.uint8),
                mask=valid_rows,
            )
    elif QUANT:
        gl.static_assert(BLOCK_N % 32 == 0)
        lanes_n: gl.constexpr = BLOCK_N // 8 if BLOCK_N // 8 < 64 else 64
        quant_layout: gl.constexpr = gl.BlockedLayout(
            [1, 8], [64 // lanes_n, lanes_n], [NUM_WARPS, 1], [1, 0]
        )
        values = gl.convert_layout(
            acc.to(gl.bfloat16).to(gl.float32), layout=quant_layout
        )
        qgroups = gl.reshape(values, [BLOCK_M, BLOCK_N // 32, 32])
        amax = gl.maximum(gl.max(gl.abs(qgroups), 2), 1.0e-4)
        bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
        exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
        inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
        codes = gl.reshape(
            (qgroups * gl.expand_dims(inverse, 2)).to(gl.float8e4nv),
            [BLOCK_M, BLOCK_N],
        )
        codes = gl.convert_layout(codes, layout=quant_layout)
        qm = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, quant_layout))
        qn = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, quant_layout))
        gl.store(
            q_ptr + qm[:, None] * stride_qm + qn[None, :],
            codes,
            mask=(qm[:, None] < M) & (qn[None, :] < N),
        )
        scale_layout: gl.constexpr = gl.SliceLayout(2, qgroups.type.layout)
        sm = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, scale_layout))
        sg = pid_n * (BLOCK_N // 32) + gl.arange(
            0, BLOCK_N // 32, gl.SliceLayout(0, scale_layout)
        )
        gl.store(
            qs_ptr + sm[:, None] * stride_qsm + sg[None, :],
            exponent.to(gl.uint8),
            mask=(sm[:, None] < M) & (sg[None, :] < N // 32),
        )
    else:
        c_ptr += m0.to(gl.int64) * stride_cm + n0
        c_offsets = offs_cm[:, None] * gl.cast(stride_cm, gl.int32) + offs_cn[None, :]
        c_mask = (cm[:, None] < M) & (cn[None, :] < N)
        cdna4.buffer_store(
            ptr=c_ptr,
            offsets=c_offsets,
            stored_value=acc.to(c_ptr.dtype.element_ty),
            mask=c_mask,
        )


def gluon_mm_mxfp8_decode_partial_scratch_gfx950(
    device: torch.device, numel: int
) -> torch.Tensor:
    """Get FP32 split-K scratch for the current stream.

    Args:
        device: Device that runs the GEMM.
        numel: Number of FP32 elements.

    Returns:
        Cached scratch for eager launches or fresh scratch during graph capture.
    """
    return stream_scratch(
        ("fp32_partials", numel),
        device,
        lambda: torch.empty((numel,), device=device, dtype=torch.float32),
    )


def preshuffle_mxfp8_decode_weight(weight: torch.Tensor) -> torch.Tensor:
    """Reorder an E4M3 ``[N, K]`` weight for the preshuffled direct-B kernel.

    Blocks of 16 rows x 64 K are 1 KiB each, ordered (row block, K block); in a
    block, 16-value K chunks are major and rows minor, so the 64 lanes of one
    MFMA operand load read one contiguous 1 KiB run.
    """
    n, k = weight.shape
    if n % 16 or k % 64:
        raise ValueError("preshuffled MXFP8 weights need N % 16 == 0 and K % 64 == 0")
    return (
        weight.view(n // 16, 16, k // 64, 4, 16)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .view(n, k)
    )


def _launch(
    A,
    B,
    A_scales,
    B_scales,
    C,
    config,
    counters,
    swiglu,
    B_preshuffled,
    allocate_partials,
    group_n=0,
    quant=None,
):
    """``swiglu`` is ``(codes, scales, limit)`` for the SwiGLU epilogue, else None.

    ``B_preshuffled`` is ``preshuffle_mxfp8_decode_weight(B)``, or None to read
    ``B`` through LDS. ``group_n > 0``: ``A`` is ``[M, G, K]``, ``A_scales``
    ``[M, G * K / 32]`` and ``B`` stacks ``G`` groups of ``group_n`` rows.
    ``quant`` is ``(codes, scales)`` for the group-32 FP8 epilogue, else None.
    ``allocate_partials(device, numel)`` returns the split-K FP32 partials.
    """
    block_m, block_n, block_k, warps_m, warps_n, num_buffers, split_k, num_xcds = config
    M, K = A.shape[0], A.shape[-1]
    N = B.shape[0]
    epilogue = swiglu if quant is None else quant
    num_tiles = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    num_programs = num_tiles * split_k
    if (
        max(
            M + block_m - 1,
            N + block_n - 1,
            K + block_k - 1,
            num_programs + num_xcds - 1,
        )
        >= 2**31
    ):
        raise ValueError("gfx950 MXFP8 decode grid exceeds 32-bit indices")
    fp32_scales = A_scales.dtype == torch.float32
    # K128 FP8 operands need more per-wave state than one or two waves hold;
    # distribute a full 64-square tile over four waves. The tuned configs
    # already list the warps they run; this covers heuristic ones.
    if block_m == 64 and block_n == 64 and warps_m * warps_n < 4:
        warps_m, warps_n = 2, 2
    scale_tile_width = 1 if fp32_scales else block_k // MXFP8_SCALE_GROUP
    # Each SwiGLU tile reads matching gate and up rows half a matrix apart.
    weight_rows = (N + block_n) // 2 if swiglu is not None else block_n
    # Masked lanes also compute offsets. Check the full tile's byte span.
    for name, tensor, tile_rows, tile_width in (
        ("A", A, block_m, block_k),
        ("B", B, weight_rows, block_k),
        ("A_scales", A_scales, block_m, scale_tile_width),
        (
            "B_scales",
            B_scales,
            triton.cdiv(block_n, 128) if fp32_scales else weight_rows,
            scale_tile_width,
        ),
        ("out", C, block_m, block_n),
    ):
        if (
            (tile_rows - 1) * tensor.stride(0) + tile_width
        ) * tensor.element_size() >= 2**31:
            raise ValueError(
                f"gfx950 MXFP8 decode {name} tile exceeds 32-bit byte offsets"
            )
    if split_k > 1:
        check_splitk_counters(counters, num_tiles, A.device, "gfx950 MXFP8 decode GEMM")
        partial = allocate_partials(A.device, num_tiles * split_k * block_m * block_n)
    else:
        partial = counters = C
    gluon_mm_mxfp8_decode_gfx950[(num_programs,)](
        A,
        B if B_preshuffled is None else B_preshuffled,
        A_scales,
        B_scales,
        C,
        partial,
        counters,
        M,
        N,
        K,
        A.stride(0),
        B.stride(0),
        A_scales.stride(0),
        B_scales.stride(0),
        C.stride(0),
        A_scales.stride(1),
        B_scales.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        WARPS_M=warps_m,
        WARPS_N=warps_n,
        NUM_BUFFERS=num_buffers,
        SPLIT_K=split_k,
        NUM_XCDS=num_xcds,
        FP32_SCALES=fp32_scales,
        ALIGNED_VALUES=all(
            value.stride(0) % 16 == 0 and value.data_ptr() % 16 == 0 for value in (A, B)
        ),
        q_ptr=C if epilogue is None else epilogue[0],
        qs_ptr=C if epilogue is None else epilogue[1],
        stride_qm=0 if epilogue is None else epilogue[0].stride(0),
        stride_qsm=0 if epilogue is None else epilogue[1].stride(0),
        SWIGLU=swiglu is not None,
        # Only the SwiGLU epilogue reads INTER; 0 keeps one plain binary per N.
        INTER=0 if swiglu is None else N // 2,
        HAS_LIMIT=swiglu is not None and swiglu[2] is not None,
        LIMIT=0.0 if swiglu is None or swiglu[2] is None else float(swiglu[2]),
        B_PRESHUFFLED=B_preshuffled is not None,
        # LDS slots for the split's scale tiles (a power of two).
        SCALE_TILES=(
            0
            if B_preshuffled is None
            else triton.next_power_of_2(K // block_k // split_k)
        ),
        GROUP_N=group_n,
        stride_ag=A.stride(1) if group_n else 0,
        stride_asg=K // MXFP8_SCALE_GROUP if group_n else 0,
        QUANT=quant is not None,
        num_warps=warps_m * warps_n,
        **extern_compile_options(),
    )
    return C


# Tile configuration: (BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N,
# NUM_BUFFERS, SPLIT_K, NUM_XCDS). A call uses the config of the smallest M
# bucket covering its M (the last bucket past it), so M stays a runtime
# argument within a bucket.
DECODE_M_BUCKETS = (16, 32, 64, 128, 256, 512)
MAX_M = DECODE_M_BUCKETS[-1]
_Config = tuple[int, int, int, int, int, int, int, int]

# Sweeps on gfx950 at the DeepSeek V4.1 TP4 decode shapes (graph-replayed,
# rotating buffers), keyed by (N, K) and then by M bucket (measured at
# M = 6, 24, 48, 96, 192, 384). The 2**26-element weights (25600x6144,
# 5120x15360) keep no 128/256 buckets: mm() routes them to the large-tile
# kernel from 64 rows on. Only shapes with a 512 bucket, where this kernel beat
# the large-tile one at 384 rows, take it above 256 rows.
# Other shapes use _heuristic_config.
_DECODE_CONFIGS: dict[tuple[int, int], dict[int, _Config]] = {
    (8192, 1280): {
        16: (16, 32, 256, 1, 2, 6, 1, 8),
        32: (32, 32, 256, 1, 2, 6, 1, 8),
        64: (64, 32, 256, 2, 1, 4, 1, 8),
        128: (64, 64, 256, 2, 2, 3, 1, 8),
        256: (128, 64, 128, 2, 1, 4, 1, 8),
        512: (128, 128, 128, 2, 2, 3, 1, 8),
    },
    (5120, 2048): {
        16: (16, 32, 256, 1, 2, 6, 1, 8),
        32: (32, 32, 256, 2, 1, 4, 1, 8),
        64: (16, 64, 256, 1, 2, 3, 1, 8),
        128: (32, 64, 256, 1, 1, 3, 1, 8),
        256: (32, 128, 128, 1, 2, 3, 1, 8),
        512: (128, 64, 128, 2, 1, 3, 1, 8),
    },
    (1152, 5120): {
        16: (16, 32, 256, 1, 2, 4, 5, 8),
        32: (32, 32, 256, 1, 1, 4, 5, 8),
        64: (32, 16, 128, 1, 1, 4, 5, 8),
        128: (32, 64, 256, 1, 1, 3, 4, 8),
        256: (32, 64, 256, 1, 1, 4, 2, 8),
        512: (32, 64, 256, 1, 1, 3, 1, 8),
    },
    (5120, 576): {
        16: (16, 32, 128, 1, 2, 6, 1, 8),
        32: (32, 32, 128, 2, 2, 6, 1, 8),
        64: (16, 64, 128, 1, 2, 6, 1, 8),
        128: (32, 64, 128, 1, 4, 6, 1, 8),
        256: (64, 64, 128, 2, 2, 3, 1, 8),
        512: (128, 64, 128, 4, 2, 4, 1, 8),
    },
    (1792, 5120): {
        16: (16, 16, 256, 1, 1, 4, 4, 8),
        32: (32, 16, 256, 1, 1, 4, 4, 8),
        64: (32, 32, 256, 2, 1, 4, 2, 8),
        128: (64, 32, 256, 2, 1, 6, 2, 8),
        256: (128, 32, 128, 2, 1, 4, 2, 8),
        512: (128, 64, 256, 2, 1, 2, 2, 8),
    },
    (4096, 1280): {
        16: (16, 16, 256, 1, 1, 6, 1, 8),
        32: (16, 32, 256, 1, 2, 4, 1, 8),
        64: (32, 32, 256, 2, 1, 4, 1, 8),
        128: (64, 32, 256, 2, 1, 4, 1, 8),
        256: (64, 64, 256, 2, 2, 4, 1, 8),
        512: (128, 64, 256, 4, 1, 3, 1, 8),
    },
    (1536, 5120): {
        16: (16, 32, 256, 1, 1, 6, 4, 8),
        32: (32, 32, 256, 1, 1, 4, 5, 8),
        64: (32, 32, 256, 1, 2, 3, 5, 8),
        128: (64, 32, 256, 2, 1, 3, 5, 8),
        256: (32, 64, 128, 1, 1, 4, 2, 8),
        512: (32, 64, 128, 1, 1, 3, 2, 8),
    },
    (25600, 6144): {
        16: (16, 64, 256, 1, 2, 2, 1, 8),
        32: (32, 128, 256, 1, 1, 3, 1, 8),
        64: (64, 128, 256, 1, 2, 3, 1, 8),
    },
    (5120, 15360): {
        16: (16, 32, 256, 1, 2, 2, 4, 8),
        32: (32, 32, 256, 1, 1, 3, 4, 8),
        64: (64, 128, 256, 1, 2, 3, 5, 8),
    },
}

# The FP32 block-scale contract's own sweeps, which take precedence for it:
# GLM-5.3 q_b / wq_b / o_proj at TP8 and TP4 on MI355X under graph replay
# with cold weights, at the row counts no other FP32 kernel serves faster.
_FP32_DECODE_CONFIGS: dict[tuple[int, int], dict[int, _Config]] = {
    (2048, 2048): {
        128: (64, 16, 128, 2, 1, 6, 1, 8),
        256: (64, 32, 128, 2, 1, 6, 1, 8),
    },
    (4096, 2048): {
        128: (64, 32, 128, 2, 1, 6, 1, 8),
        256: (64, 64, 128, 2, 2, 6, 1, 8),
    },
    (6144, 2048): {
        64: (64, 32, 128, 2, 1, 6, 1, 8),
        128: (64, 64, 128, 2, 2, 6, 1, 8),
        256: (64, 32, 128, 1, 1, 3, 1, 8),
    },
}

# Untuned fallback per M bucket: (BLOCK_M, BLOCK_N, WARPS_M, WARPS_N,
# NUM_BUFFERS) with BLOCK_K = 128, the most common winners above.
_HEURISTIC_TILES: dict[int, tuple[int, int, int, int, int]] = {
    16: (16, 32, 1, 2, 8),
    32: (32, 32, 1, 2, 6),
    64: (32, 64, 2, 2, 4),
    128: (64, 64, 2, 2, 4),
    256: (64, 64, 1, 2, 3),
    # Untuned shapes pass 256 rows only with short K (see
    # supports_gluon_mm_mxfp8_decode_gfx950).
    512: (64, 64, 2, 2, 3),
}
# Split K until the grid reaches this many programs.
_MIN_PROGRAMS = 128


def _heuristic_config(M: int, N: int, K: int, bucket: int) -> _Config:
    block_m, block_n, warps_m, warps_n, num_buffers = _HEURISTIC_TILES[bucket]
    block_k = 128
    k_tiles = triton.cdiv(K, block_k)
    tiles = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    split_k = 1
    for candidate in (2, 4, 5, 8):
        if tiles * split_k >= _MIN_PROGRAMS:
            break
        if k_tiles % candidate == 0 and k_tiles // candidate >= 4:
            split_k = candidate
    num_buffers = min(num_buffers, max(2, k_tiles // split_k))
    return (block_m, block_n, block_k, warps_m, warps_n, num_buffers, split_k, 8)


# Configs of the preshuffled-weight kernel (B_PRESHUFFLED: the weight loads
# straight into registers, the split's scales sit in LDS), keyed like
# _DECODE_CONFIGS. Swept on MI355X under graph replay with cold weights at
# M = 54-384 (DeepSeek V4.1 TP4, 6 rows a request). A table may also key a
# row count inside a bucket (96, 192): rows up to it take that entry. Buckets
# without an entry read the canonical weight.
_PRESHUFFLED_DECODE_CONFIGS: dict[tuple[int, int], dict[int, _Config]] = {
    (1792, 5120): {
        64: (64, 32, 256, 2, 1, 3, 4, 8),
        128: (32, 64, 256, 1, 4, 6, 2, 8),
        192: (64, 64, 256, 1, 4, 4, 2, 8),
        256: (64, 32, 256, 1, 2, 4, 1, 8),
        512: (64, 64, 256, 1, 4, 4, 1, 8),
    },
    (5120, 2048): {
        64: (32, 64, 256, 1, 4, 4, 1, 8),
        96: (32, 64, 256, 1, 4, 4, 1, 8),
        128: (32, 32, 256, 1, 1, 4, 1, 8),
        192: (32, 128, 256, 1, 4, 4, 1, 8),
        256: (64, 128, 256, 1, 4, 4, 1, 8),
        512: (64, 128, 256, 1, 4, 4, 1, 8),
    },
    (8192, 1280): {
        64: (32, 64, 256, 1, 2, 4, 1, 8),
        128: (64, 64, 256, 1, 4, 3, 1, 8),
        # Eight waves: 144-384 rows 0.4-1.0 us faster than four.
        256: (64, 128, 256, 1, 8, 3, 1, 8),
        512: (128, 128, 256, 1, 8, 2, 1, 8),
    },
    (4096, 1280): {
        128: (64, 32, 256, 1, 2, 3, 1, 8),
        256: (64, 64, 256, 1, 4, 4, 1, 8),
        512: (64, 128, 256, 1, 4, 3, 1, 8),
    },
}


def _choose_preshuffled_config(M: int, N: int, K: int) -> _Config | None:
    if not 1 <= M <= MAX_M:
        return None
    bucket = next(bound for bound in DECODE_M_BUCKETS if M <= bound)
    table = _PRESHUFFLED_DECODE_CONFIGS.get((N, K), {})
    finer = [rows for rows in table if M <= rows < bucket]
    return table[min(finer)] if finer else table.get(bucket)


def supports_preshuffled_mxfp8_decode_gfx950(n: int, k: int) -> bool:
    """Whether some decode row count reads ``preshuffle_mxfp8_decode_weight``."""
    return (n, k) in _PRESHUFFLED_DECODE_CONFIGS or (
        n,
        k,
    ) in _PRESHUFFLED_SWIGLU_DECODE_CONFIGS


def _choose_config(M: int, N: int, K: int, fp32_scales: bool) -> _Config:
    bucket = next((bound for bound in DECODE_M_BUCKETS if M <= bound), MAX_M)
    tuned = (_FP32_DECODE_CONFIGS if fp32_scales else {}).get((N, K), {}).get(bucket)
    if tuned is None:
        tuned = _DECODE_CONFIGS.get((N, K), {}).get(bucket)
    if tuned is not None:
        return tuned
    return _heuristic_config(M, N, K, bucket)


def gluon_mm_mxfp8_decode_num_counters_gfx950(
    m: int, n: int, k: int, *, fp32_scales: bool, preshuffled: bool
) -> int:
    """Split-K arrival counters a decode MXFP8 launch needs; 0 without split-K.

    ``fp32_scales`` is whether the launch takes FP32 K128 block scales (the
    contract has its own measured configurations) rather than UE8M0 ones;
    ``preshuffled`` whether it also passes the preshuffled weight.
    """
    configs = [_choose_config(m, n, k, fp32_scales)]
    if preshuffled and not fp32_scales:
        # The launch may still take the canonical config (unaligned scales),
        # so cover both.
        configs.append(_choose_preshuffled_config(m, n, k))
    return max(
        triton.cdiv(m, block_m) * triton.cdiv(n, block_n) if split_k > 1 else 0
        for block_m, block_n, *_, split_k, _ in filter(None, configs)
    )


def supports_gluon_mm_mxfp8_decode_gfx950(m: int, n: int, k: int) -> bool:
    """Whether the decode MXFP8 GEMM covers an ``[m, k] x [n, k]`` problem.

    Past 256 rows the large-tile kernel (``mm.py``) is faster, except at the
    shapes with a 512-row config. For K from 128 through 256, decode covers
    every supported row count.
    """
    return (
        m >= 1
        and (
            m <= 256
            or (m <= MAX_M and MAX_M in _DECODE_CONFIGS.get((n, k), {}))
            or k <= 256
        )
        and n >= 16
        and k >= 128
        and k % MXFP8_SCALE_GROUP == 0
    )


def _validate_scale(name: str, scale: torch.Tensor, rows: int, k: int) -> None:
    expected = (rows, k // MXFP8_SCALE_GROUP)
    if scale.dtype != torch.uint8 or tuple(scale.shape) != expected:
        raise ValueError(
            f"{name} must be uint8 E8M0 with shape {expected}, "
            f"got dtype={scale.dtype}, shape={tuple(scale.shape)}"
        )
    if scale.stride(1) != 1:
        raise ValueError(f"{name} must have unit inner stride")


def launch_gluon_mm_mxfp8_decode_gfx950(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scales: torch.Tensor,
    B_scales: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    alpha: torch.Tensor | None,
    block_size: list[int],
    counters: torch.Tensor,
    out: torch.Tensor | None,
    B_preshuffled: torch.Tensor | None,
    allocate_partials: Callable[[torch.device, int], torch.Tensor],
) -> torch.Tensor:
    """Compute a decode-sized MXFP8 ``A @ B.T`` on gfx950.

    Args:
        A: E4M3 activation ``[M, K]`` with unit inner stride and
            ``1 <= M <= 256``; ``257 <= M <= 512`` only for ``(N, K)`` pairs
            with a 512-row config, and any ``M`` for ``K <= 256`` (see
            ``supports_gluon_mm_mxfp8_decode_gfx950``). Native UE8M0
            additionally requires 16-byte-aligned rows.
        B: E4M3 weight ``[N, K]`` with the same value-stride contract;
            ``K`` must be a multiple of 32.
        A_scales: uint8 UE8M0 ``[M, K/32]`` with unit inner stride, or FP32
            ``[M, ceil(K/128)]`` with strides that fit the tile's byte offsets.
        B_scales: uint8 UE8M0 ``[N, K/32]`` with unit inner stride, or FP32
            ``[ceil(N/128), ceil(K/128)]`` with strides that fit the tile's byte offsets.
        out_dtype: BF16 or FP16 output element type.
        alpha: Optional output multiplier applied after the GEMM.
        block_size: ``[1, 32]`` for UE8M0 or ``[128, 128]`` for FP32 scales;
            the latter requires BF16 output.
        counters: Zeroed int32 split-K arrival counters, at least
            ``gluon_mm_mxfp8_decode_num_counters_gfx950(M, N, K, fp32_scales=...)``
            of them;
            the launch leaves them zeroed (see ``splitk.py``).
        out: Optional ``[M, N]`` output with unit inner stride.
        B_preshuffled: Optional ``preshuffle_mxfp8_decode_weight(B)``. Row
            counts with a preshuffled config load it straight into registers
            instead of staging ``B`` in LDS (UE8M0 scales only).
        allocate_partials: Allocator for FP32 split-K partials. It takes the
            device and element count.

    Returns:
        The supplied ``out`` tensor or a newly allocated ``[M, N]`` tensor.
    """
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("gfx950 MXFP8 decode GEMM requires rank-2 A and B")
    if A.dtype != torch.float8_e4m3fn or B.dtype != torch.float8_e4m3fn:
        raise TypeError("gfx950 MXFP8 decode GEMM requires E4M3 A and B")
    if not A.is_cuda or B.device != A.device:
        raise ValueError("gfx950 MXFP8 decode GEMM requires colocated GPU operands")
    fp32_scales = list(block_size) == [128, 128]
    if list(block_size) not in ([1, MXFP8_SCALE_GROUP], [128, 128]):
        raise ValueError("gfx950 decode GEMM requires block_size=[1, 32] or [128, 128]")
    if out_dtype not in _SUPPORTED_OUTPUT_DTYPES:
        raise TypeError(f"gfx950 MXFP8 decode GEMM does not support {out_dtype}")
    if fp32_scales and out_dtype != torch.bfloat16:
        raise TypeError("FP32 block-scale decode GEMM requires BF16 output")
    M, K = A.shape
    N, b_k = B.shape
    if b_k != K:
        raise ValueError(f"gfx950 MXFP8 decode GEMM K mismatch: A={K}, B={b_k}")
    if not supports_gluon_mm_mxfp8_decode_gfx950(M, N, K):
        raise ValueError(f"gfx950 MXFP8 decode GEMM does not cover M={M}, N={N}, K={K}")
    for name, tensor in (("A", A), ("B", B)):
        if (
            tensor.stride(1) != 1
            or (not fp32_scales and tensor.stride(0) % 16 != 0)
            or (not fp32_scales and tensor.data_ptr() % 16 != 0)
        ):
            raise ValueError(
                f"gfx950 MXFP8 decode GEMM requires {name} with unit inner "
                "stride and 16-byte-aligned rows"
            )
    if A_scales.device != A.device or B_scales.device != A.device:
        raise ValueError("gfx950 MXFP8 decode scales must share the operand device")
    if fp32_scales:
        for name, scale, rows in (
            ("A_scales", A_scales, M),
            ("B_scales", B_scales, triton.cdiv(N, 128)),
        ):
            if scale.dtype != torch.float32 or tuple(scale.shape) != (
                rows,
                triton.cdiv(K, 128),
            ):
                raise ValueError(
                    f"{name} must be FP32 with shape {(rows, triton.cdiv(K, 128))}, "
                    f"got dtype={scale.dtype}, shape={tuple(scale.shape)}"
                )
    else:
        _validate_scale("A_scales", A_scales, M, K)
        _validate_scale("B_scales", B_scales, N, K)

    if out is None:
        output = torch.empty((M, N), device=A.device, dtype=out_dtype)
    else:
        output = out
        if (
            tuple(output.shape) != (M, N)
            or output.dtype != out_dtype
            or output.device != A.device
            or output.stride(1) != 1
        ):
            raise ValueError(
                "gfx950 MXFP8 decode out must have matching shape/device/dtype "
                "and unit inner stride"
            )
    config = None
    if B_preshuffled is not None and not fp32_scales:
        if B_preshuffled.shape != B.shape or not B_preshuffled.is_contiguous():
            raise ValueError("preshuffled MXFP8 weight must be a contiguous [N, K]")
        config = _choose_preshuffled_config(M, N, K)
        groups = 0 if config is None else config[2] // MXFP8_SCALE_GROUP
        if groups and any(
            s.stride(0) % groups or s.data_ptr() % groups for s in (A_scales, B_scales)
        ):
            # The scale preload reads each row's tile bytes as one vector.
            config = None
    if config is None:
        B_preshuffled = None
        config = _choose_config(M, N, K, fp32_scales)
    _launch(
        A,
        B,
        A_scales,
        B_scales,
        output,
        config,
        counters,
        None,
        B_preshuffled,
        allocate_partials,
    )
    if alpha is not None:
        output.mul_(alpha.to(device=output.device, dtype=output.dtype))
    return output


# SwiGLU-epilogue configs keyed like _DECODE_CONFIGS: (N, K) = (2 * inter,
# hidden), then M bucket. Tiles span a multiple of 64 columns (32 gate and 32
# up rows each). Swept on MI355X under graph replay at M = 12, 24, 48, 96,
# 192, 384.
_SWIGLU_DECODE_CONFIGS: dict[tuple[int, int], dict[int, _Config]] = {
    # DeepSeek V4.1 shared expert at TP4 (inter 576, hidden 5120).
    (1152, 5120): {
        16: (16, 64, 128, 1, 2, 3, 5, 8),
        32: (16, 64, 128, 1, 2, 4, 5, 8),
        64: (16, 64, 128, 1, 2, 4, 4, 8),
        128: (16, 64, 128, 1, 2, 3, 2, 8),
        256: (32, 64, 128, 1, 2, 3, 2, 8),
        512: (32, 64, 128, 1, 2, 4, 1, 8),
    },
}


# Preshuffled-weight SwiGLU-epilogue configs, keyed like
# _PRESHUFFLED_DECODE_CONFIGS (96 is a row count inside the 128 bucket).
# Swept on MI355X under graph replay with cold weights at M = 6-384.
_PRESHUFFLED_SWIGLU_DECODE_CONFIGS: dict[tuple[int, int], dict[int, _Config]] = {
    (1152, 5120): {
        16: (16, 64, 256, 1, 1, 4, 5, 8),
        32: (16, 64, 256, 1, 1, 4, 4, 8),
        64: (32, 64, 512, 1, 4, 3, 5, 8),
        96: (32, 64, 256, 1, 4, 4, 4, 8),
        128: (32, 64, 512, 1, 4, 3, 2, 8),
        256: (32, 64, 512, 1, 4, 3, 2, 8),
        512: (32, 64, 512, 1, 4, 3, 2, 8),
    },
}


def _choose_swiglu_config(M: int, N: int, K: int) -> _Config | None:
    if not 1 <= M <= MAX_M:
        return None
    bucket = next(bound for bound in DECODE_M_BUCKETS if M <= bound)
    return _SWIGLU_DECODE_CONFIGS.get((N, K), {}).get(bucket)


def _choose_preshuffled_swiglu_config(M: int, N: int, K: int) -> _Config | None:
    if not 1 <= M <= MAX_M:
        return None
    bucket = next(bound for bound in DECODE_M_BUCKETS if M <= bound)
    table = _PRESHUFFLED_SWIGLU_DECODE_CONFIGS.get((N, K), {})
    finer = [rows for rows in table if M <= rows < bucket]
    return table[min(finer)] if finer else table.get(bucket)


def supports_gluon_mm_mxfp8_decode_swiglu_gfx950(m: int, n: int, k: int) -> bool:
    """Whether the SwiGLU-epilogue decode GEMM covers ``[m, k] x [n, k]``."""
    config = _choose_swiglu_config(m, n, k)
    return config is not None and (n // 2) % (config[1] // 2) == 0


def gluon_mm_mxfp8_decode_swiglu_num_counters_gfx950(m: int, n: int, k: int) -> int:
    """Split-K arrival counters a SwiGLU-epilogue launch needs; 0 without split-K.

    Covers both the canonical and the preshuffled-weight config.
    """
    configs = (
        _choose_swiglu_config(m, n, k),
        _choose_preshuffled_swiglu_config(m, n, k),
    )
    return max(
        triton.cdiv(m, block_m) * triton.cdiv(n, block_n) if split_k > 1 else 0
        for block_m, block_n, *_, split_k, _ in filter(None, configs)
    )


def launch_gluon_mm_mxfp8_decode_swiglu_gfx950(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scales: torch.Tensor,
    B_scales: torch.Tensor,
    limit: float | None,
    counters: torch.Tensor,
    B_preshuffled: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group-32 FP8 ``silu(gate) * up`` of a decode-sized MXFP8 gate/up GEMM.

    Bit for bit ``silu_and_mul_quantize_fp8_group32`` of this GEMM's BF16
    output, in one launch.

    Args:
        A: E4M3 activation ``[M, K]`` with unit inner stride and 16-byte rows.
        B: E4M3 ``[gate | up]`` weight ``[2 I, K]``, same contract.
        A_scales: uint8 UE8M0 ``[M, K/32]`` with unit inner stride.
        B_scales: uint8 UE8M0 ``[2 I, K/32]`` with unit inner stride.
        limit: Optional SwiGLU limit (gate at most ``limit``, up within it).
        counters: Zeroed int32 split-K counters, at least
            ``gluon_mm_mxfp8_decode_swiglu_num_counters_gfx950`` of them; the
            launch leaves them zeroed.
        B_preshuffled: ``preshuffle_mxfp8_decode_weight(B)``, or None. Row
            counts with a preshuffled config load it straight into registers.

    Returns:
        E4M3 codes ``[M, I]`` and uint8 UE8M0 scales ``[M, I / 32]``.
    """
    M, K = A.shape
    N = B.shape[0]
    if (
        A.dtype != torch.float8_e4m3fn
        or B.dtype != torch.float8_e4m3fn
        or B.shape[1] != K
        or not supports_gluon_mm_mxfp8_decode_swiglu_gfx950(M, N, K)
    ):
        raise ValueError(
            f"gfx950 SwiGLU decode GEMM does not cover M={M}, N={N}, K={K}"
        )
    for name, tensor in (("A", A), ("B", B)):
        if (
            tensor.stride(1) != 1
            or tensor.stride(0) % 16 != 0
            or tensor.data_ptr() % 16 != 0
        ):
            raise ValueError(
                f"gfx950 SwiGLU decode GEMM requires {name} with unit inner "
                "stride and 16-byte-aligned rows"
            )
    _validate_scale("A_scales", A_scales, M, K)
    _validate_scale("B_scales", B_scales, N, K)
    codes = torch.empty((M, N // 2), dtype=torch.float8_e4m3fn, device=A.device)
    scales = torch.empty(
        (M, N // 2 // MXFP8_SCALE_GROUP), dtype=torch.uint8, device=A.device
    )
    config = None
    if B_preshuffled is not None:
        if B_preshuffled.shape != B.shape or not B_preshuffled.is_contiguous():
            raise ValueError("preshuffled MXFP8 weight must be a contiguous [N, K]")
        config = _choose_preshuffled_swiglu_config(M, N, K)
        groups = 0 if config is None else config[2] // MXFP8_SCALE_GROUP
        if groups and any(
            s.stride(0) % groups or s.data_ptr() % groups for s in (A_scales, B_scales)
        ):
            # The scale preload reads each row's tile bytes as one vector.
            config = None
    if config is None:
        B_preshuffled = None
        config = _choose_swiglu_config(M, N, K)
    _launch(
        A,
        B,
        A_scales,
        B_scales,
        codes,
        config,
        counters,
        (codes, scales, limit),
        B_preshuffled,
        gluon_mm_mxfp8_decode_partial_scratch_gfx950,
    )
    return codes, scales


# Grouped quantizing-epilogue configs keyed by (groups, N, K), then M bucket;
# the weight is read preshuffled. Swept on MI355X under graph replay with cold
# weights (DeepSeek V4.1 wo_a at TP4: two 1024 x 4096 groups).
_GROUPED_QUANT_DECODE_CONFIGS: dict[tuple[int, int, int], dict[int, _Config]] = {
    (2, 1024, 4096): {
        16: (16, 32, 256, 1, 1, 4, 2, 8),
        32: (16, 32, 256, 1, 1, 4, 2, 8),
        64: (16, 32, 512, 1, 2, 4, 1, 8),
        128: (32, 32, 512, 1, 2, 4, 1, 8),
        256: (32, 64, 512, 1, 4, 4, 1, 8),
        512: (32, 64, 512, 1, 4, 3, 1, 8),
    },
}


def _choose_grouped_quant_config(M: int, G: int, N: int, K: int) -> _Config | None:
    if not 1 <= M <= MAX_M:
        return None
    bucket = next(bound for bound in DECODE_M_BUCKETS if M <= bound)
    return _GROUPED_QUANT_DECODE_CONFIGS.get((G, N, K), {}).get(bucket)


def supports_gluon_grouped_mm_mxfp8_decode_quant_gfx950(
    m: int, g: int, n: int, k: int
) -> bool:
    """Whether the grouped quantizing decode GEMM covers ``[m, g, k] x [g, n, k]``."""
    return _choose_grouped_quant_config(m, g, n, k) is not None


def gluon_grouped_mm_mxfp8_decode_quant_num_counters_gfx950(
    m: int, g: int, n: int, k: int
) -> int:
    """Split-K arrival counters a grouped quantizing launch needs; 0 without split-K."""
    config = _choose_grouped_quant_config(m, g, n, k)
    if config is None or config[6] == 1:
        return 0
    return triton.cdiv(m, config[0]) * triton.cdiv(g * n, config[1])


def launch_gluon_grouped_mm_mxfp8_decode_quant_gfx950(
    A: torch.Tensor,
    A_scales: torch.Tensor,
    B_preshuffled: torch.Tensor,
    B_scales: torch.Tensor,
    counters: torch.Tensor,
    config: _Config | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group-32 FP8 codes of a grouped decode-sized MXFP8 projection.

    Computes ``out[:, g] = A[:, g] @ B[g].T`` for every group in one launch,
    rounds it to BF16 and quantizes every 32 output columns to E4M3 with a
    UE8M0 exponent, as ``grouped_bf16_projection_quantize_fp8`` does for BF16
    operands.

    Args:
        A: E4M3 ``[M, G, K]`` codes with unit inner stride and 16-byte rows.
        A_scales: uint8 UE8M0 ``[M, G * K / 32]`` with unit inner stride.
        B_preshuffled: ``preshuffle_mxfp8_decode_weight`` of the E4M3
            ``[G * N, K]`` weight (group ``g`` owns rows ``g * N`` on).
        B_scales: uint8 UE8M0 ``[G * N, K / 32]`` with unit inner stride.
        counters: Zeroed int32 split-K counters, at least
            ``gluon_grouped_mm_mxfp8_decode_quant_num_counters_gfx950`` of
            them; the launch leaves them zeroed.
        config: Optional tile config overriding the table (sweeps).

    Returns:
        E4M3 codes ``[M, G * N]`` and uint8 UE8M0 scales ``[M, G * N / 32]``.
    """
    if A.ndim != 3 or B_preshuffled.ndim != 2:
        raise ValueError("grouped MXFP8 decode GEMM expects [M, G, K] and [G * N, K]")
    M, G, K = A.shape
    if B_preshuffled.shape[0] % G or B_preshuffled.shape[1] != K:
        raise ValueError("grouped MXFP8 decode GEMM group/K mismatch")
    N = B_preshuffled.shape[0] // G
    if config is None:
        config = _choose_grouped_quant_config(M, G, N, K)
    if config is None:
        raise ValueError(
            f"grouped MXFP8 decode GEMM has no config for M={M} G={G} N={N} K={K}"
        )
    if A.dtype != torch.float8_e4m3fn or B_preshuffled.dtype != torch.float8_e4m3fn:
        raise TypeError("grouped MXFP8 decode GEMM requires E4M3 operands")
    if (
        A.stride(2) != 1
        or A.stride(1) % 16
        or A.stride(0) % 16
        or A.data_ptr() % 16
        or not B_preshuffled.is_contiguous()
    ):
        raise ValueError("grouped MXFP8 decode GEMM needs 16-byte aligned rows")
    _validate_scale("A_scales", A_scales, M, G * K)
    _validate_scale("B_scales", B_scales, G * N, K)
    # Buffer offsets are 32-bit; each tile's group base is a 64-bit pointer.
    if (
        (M - 1) * A.stride(0) + K >= 2**31
        or (M - 1) * A_scales.stride(0) + K // MXFP8_SCALE_GROUP >= 2**31
        or (G * N - 1) * B_scales.stride(0) + K // MXFP8_SCALE_GROUP >= 2**31
        or G * N * K >= 2**31
    ):
        raise ValueError("grouped MXFP8 decode GEMM offsets exceed 32 bits")
    gpt = config[2] // MXFP8_SCALE_GROUP
    if N % config[1] or config[1] % 32 or K % config[2]:
        raise ValueError("grouped MXFP8 decode config needs whole tiles")
    if any(s.stride(0) % gpt or s.data_ptr() % gpt for s in (A_scales, B_scales)):
        raise ValueError("grouped MXFP8 decode scales need tile-aligned rows")
    codes = torch.empty((M, G * N), dtype=torch.float8_e4m3fn, device=A.device)
    scales = torch.empty(
        (M, G * N // MXFP8_SCALE_GROUP), dtype=torch.uint8, device=A.device
    )
    _launch(
        A,
        B_preshuffled,
        A_scales,
        B_scales,
        codes,
        config,
        counters,
        None,
        B_preshuffled,
        gluon_mm_mxfp8_decode_partial_scratch_gfx950,
        group_n=N,
        quant=(codes, scales),
    )
    return codes, scales


__all__ = [
    "gluon_grouped_mm_mxfp8_decode_quant_num_counters_gfx950",
    "launch_gluon_grouped_mm_mxfp8_decode_quant_gfx950",
    "supports_gluon_grouped_mm_mxfp8_decode_quant_gfx950",
    "preshuffle_mxfp8_decode_weight",
    "supports_preshuffled_mxfp8_decode_gfx950",
    "gluon_mm_mxfp8_decode_num_counters_gfx950",
    "gluon_mm_mxfp8_decode_partial_scratch_gfx950",
    "gluon_mm_mxfp8_decode_swiglu_num_counters_gfx950",
    "launch_gluon_mm_mxfp8_decode_gfx950",
    "launch_gluon_mm_mxfp8_decode_swiglu_gfx950",
    "supports_gluon_mm_mxfp8_decode_gfx950",
    "supports_gluon_mm_mxfp8_decode_swiglu_gfx950",
]
