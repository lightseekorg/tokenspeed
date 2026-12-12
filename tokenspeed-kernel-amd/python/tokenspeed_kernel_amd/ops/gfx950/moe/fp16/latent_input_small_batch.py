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

"""Small-batch latent-MoE input projections over one packed weight.

The router, routed-down, and shared gate/up weights are consecutive rows of one
tensor, so a single GEMM feeds all three projections. Their consumers disagree
on dtype: expert selection reads FP32 router logits while the other two take
the activation dtype. A vendor GEMM has one output dtype and would force the
router weight to be upcast, so this kernel keeps one weight stream and branches
the store on which region the column tile falls in.

The activation tile is staged in LDS and reused across the column tile, which
is what lets more than one token ride along on the same weight pass. The SiTU
activation stays in a separate pass so the gate tile and the up tile 768 rows
below it need not be resident together, which would not fit in LDS.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import (
    compile_ahead,
    gl,
    gluon,
    triton,
)
from tokenspeed_kernel_amd.ops.gfx950._xcd import _remap_xcd

# The MFMA instruction is 16 rows tall, so a decode tile any shorter pays for
# rows it does not have. Past that the weight would be re-read once per token
# tile, so wider batches move to the taller tile instead.
_BLOCK_M = 16
_LARGE_BLOCK_M = 64
_BLOCK_N = 128
_BLOCK_K = 64
_NUM_WARPS = 4
# Every region width is a multiple of 128, so a tile of this width never
# straddles a boundary and the branch stays uniform across the program.
_EPILOGUE_BLOCK_N = 128
_TARGET_PROGRAMS = 512
# K steps of the measured seven-way split: shorter loops where the caller's
# row/column geometry amortizes seven partials of a 7168-wide K.
_LARGE_SPLIT_STEPS = 16


def _seven_way(tokens: int) -> bool:
    return tokens > _BLOCK_M


def _split_k(tokens: int, total_n: int, hidden: int, block_m: int) -> int:
    """Pick the K split that fills the machine without shrinking the K loop."""
    tiles = -(-tokens // block_m) * (total_n // _BLOCK_N)
    k_tiles = hidden // _BLOCK_K
    if (
        _seven_way(tokens)
        and block_m == _LARGE_BLOCK_M
        and k_tiles % _LARGE_SPLIT_STEPS == 0
    ):
        return k_tiles // _LARGE_SPLIT_STEPS
    split = 1
    while (
        split * 2 <= k_tiles
        and k_tiles % (split * 2) == 0
        and tiles * split < _TARGET_PROGRAMS
    ):
        split *= 2
    return split


def _replicated_tile(tokens: int) -> tuple[int, int, int, int, int, bool]:
    """``(BLOCK_M, WARPS_M, BLOCK_N, NUM_WARPS, NBUF, GROUP_M)`` projecting
    every column. Under the seven-way split, narrow column tiles spread the
    weight through 64 rows, then 128-wide tiles three deep, then 128-row
    tiles on eight waves (four along M), which read the weight half as often.
    """
    if tokens <= _BLOCK_M:
        return _BLOCK_M, 1, _BLOCK_N, _NUM_WARPS, 2, False
    if tokens <= 64:
        return _LARGE_BLOCK_M, 2, 64, _NUM_WARPS, 4, True
    if tokens <= 96:
        return _LARGE_BLOCK_M, 2, _BLOCK_N, _NUM_WARPS, 2, False
    if tokens <= 192:
        return _LARGE_BLOCK_M, 2, _BLOCK_N, _NUM_WARPS, 3, True
    return 128, 4, _BLOCK_N, 8, 2, True


@gluon.jit(do_not_specialize=("tokens",))
def gluon_latent_input_small_batch_gfx950(
    a_ptr,
    b_ptr,
    partial_ptr,
    tokens,
    split_stride,
    HIDDEN: gl.constexpr,
    TOTAL_N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    SPLIT_K: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    WARPS_M: gl.constexpr,
    NBUF: gl.constexpr,
    GROUP_M: gl.constexpr,
    REGION0_START: gl.constexpr = 0,
    REGION0_TILES: gl.constexpr = -1,
    REGION1_START: gl.constexpr = 0,
    REGION1_TILES: gl.constexpr = 0,
    REGION2_START: gl.constexpr = 0,
    REGION2_TILES: gl.constexpr = 0,
):
    """Project one token tile against one column tile of the packed weight.

    Only 47 column tiles span the packed weight, so at decode the token axis
    cannot fill the machine on its own. Splitting K spreads each tile over
    SPLIT_K programs, which is what keeps a bandwidth-bound projection off a
    handful of compute units. Each split owns its own partial rather than
    accumulating in place, because every split of a tile targets the same
    columns and would otherwise serialize on those cache lines.

    ``GROUP_M`` runs the token tiles of one column tile and split back to back
    on one XCD, so they read the weight tile once from memory and then from
    that XCD's L2; the tiles compute the same values either way.

    By default the tiles cover all TOTAL_N columns. Otherwise REGIONi_TILES
    tiles start at column REGIONi_START of each of up to three regions; a
    column's value does not depend on where its tile starts.
    """
    pid = gl.program_id(axis=0)
    ALL_TILES: gl.constexpr = REGION0_TILES < 0
    num_pid_n: gl.constexpr = (
        TOTAL_N // BLOCK_N
        if ALL_TILES
        else REGION0_TILES + REGION1_TILES + REGION2_TILES
    )
    if GROUP_M:
        num_pid_m = gl.cdiv(tokens, BLOCK_M)
        pid = _remap_xcd(pid, num_pid_m * num_pid_n * SPLIT_K, 8)
        pid_m = pid % num_pid_m
        pid_n = (pid // num_pid_m) % num_pid_n
        split_id = pid // (num_pid_m * num_pid_n)
    else:
        pid_n = pid % num_pid_n
        split_id = (pid // num_pid_n) % SPLIT_K
        pid_m = pid // (num_pid_n * SPLIT_K)
    if ALL_TILES:
        first_column = pid_n * BLOCK_N
    else:
        first_column = REGION0_START + pid_n * BLOCK_N
        if pid_n >= REGION0_TILES:
            first_column = REGION1_START + (pid_n - REGION0_TILES) * BLOCK_N
        if pid_n >= REGION0_TILES + REGION1_TILES:
            first_column = (
                REGION2_START + (pid_n - REGION0_TILES - REGION1_TILES) * BLOCK_N
            )

    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[WARPS_M, NUM_WARPS // WARPS_M],
    )
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_layout, k_width=8
    )
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_layout, k_width=8
    )
    gload_a: gl.constexpr = gl.BlockedLayout(
        [1, 8], [512 // BLOCK_K, BLOCK_K // 8], [NUM_WARPS, 1], [1, 0]
    )
    gload_b: gl.constexpr = gl.BlockedLayout(
        [8, 1], [BLOCK_K // 8, 512 // BLOCK_K], [1, NUM_WARPS], [0, 1]
    )
    shared_a: gl.constexpr = gl.SwizzledSharedLayout(8, 2, 8, order=[1, 0])
    shared_b: gl.constexpr = gl.SwizzledSharedLayout(8, 2, 8, order=[0, 1])

    smem_a = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [NBUF, BLOCK_M, BLOCK_K], shared_a
    )
    smem_b = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [NBUF, BLOCK_K, BLOCK_N], shared_b
    )

    am_layout: gl.constexpr = gl.SliceLayout(1, gload_a)
    ak_layout: gl.constexpr = gl.SliceLayout(0, gload_a)
    offs_am = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=am_layout)
    offs_ak = gl.arange(0, BLOCK_K, layout=ak_layout)
    token_mask = offs_am < tokens
    a_offsets = (offs_am[:, None] * HIDDEN + offs_ak[None, :]).to(gl.int32)

    # The weight is [rows, hidden] and contiguous, so a column of the GEMM's B
    # operand is a weight row: the k axis is the contiguous one.
    bk_layout: gl.constexpr = gl.SliceLayout(1, gload_b)
    bn_layout: gl.constexpr = gl.SliceLayout(0, gload_b)
    offs_bk = gl.arange(0, BLOCK_K, layout=bk_layout)
    offs_bn = first_column + gl.arange(0, BLOCK_N, layout=bn_layout)
    b_offsets = (offs_bn[None, :] * HIDDEN + offs_bk[:, None]).to(gl.int32)

    k_start = split_id * (HIDDEN // SPLIT_K)
    a_base = a_ptr + k_start
    b_base = b_ptr + k_start
    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfma_layout)
    num_k: gl.constexpr = HIDDEN // BLOCK_K // SPLIT_K
    gl.static_assert(num_k >= NBUF - 1)

    for s in gl.static_range(NBUF - 1):
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            smem_a.index(s), a_base, a_offsets, mask=token_mask[:, None]
        )
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            smem_b.index(s), b_base, b_offsets
        )
        gl.amd.cdna4.async_copy.commit_group()
        a_base += BLOCK_K
        b_base += BLOCK_K
    for k in range(num_k - (NBUF - 1)):
        g_idx = (k + NBUF - 1) % NBUF
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            smem_a.index(g_idx), a_base, a_offsets, mask=token_mask[:, None]
        )
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            smem_b.index(g_idx), b_base, b_offsets
        )
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(NBUF - 1)
        a = smem_a.index(k % NBUF).load(dot_a_layout)
        b = smem_b.index(k % NBUF).load(dot_b_layout)
        acc = gl.amd.cdna4.mfma(a, b, acc)
        a_base += BLOCK_K
        b_base += BLOCK_K
    for t in gl.static_range(NBUF - 1):
        gl.amd.cdna4.async_copy.wait_group(NBUF - 2 - t)
        l_idx = (num_k - (NBUF - 1) + t) % NBUF
        a = smem_a.index(l_idx).load(dot_a_layout)
        b = smem_b.index(l_idx).load(dot_b_layout)
        acc = gl.amd.cdna4.mfma(a, b, acc)

    cm_layout: gl.constexpr = gl.SliceLayout(1, mfma_layout)
    cn_layout: gl.constexpr = gl.SliceLayout(0, mfma_layout)
    offs_cm = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=cm_layout)
    offs_cn = first_column + gl.arange(0, BLOCK_N, layout=cn_layout)
    offsets = (
        split_id * split_stride + offs_cm[:, None] * TOTAL_N + offs_cn[None, :]
    ).to(gl.int32)
    gl.amd.cdna4.buffer_store(
        ptr=partial_ptr,
        offsets=offsets,
        stored_value=acc,
        mask=offs_cm[:, None] < tokens,
    )


@gluon.jit
def gluon_latent_input_small_batch_epilogue_gfx950(
    partial_ptr,
    router_ptr,
    routed_ptr,
    shared_ptr,
    beta,
    linear_beta,
    split_stride,
    SPLIT_K: gl.constexpr,
    TOTAL_N: gl.constexpr,
    ROUTER_N: gl.constexpr,
    LATENT_N: gl.constexpr,
    SHARED_N: gl.constexpr,
    HAS_LINEAR_BETA: gl.constexpr,
    BLOCK_N: gl.constexpr,
):
    """Fan the FP32 accumulator out to each consumer's own dtype.

    Expert selection needs FP32 logits while the routed and shared branches
    take the activation dtype, which is why the projection cannot simply be a
    vendor GEMM with one output dtype.
    """
    row = gl.program_id(axis=0)
    tile = gl.program_id(axis=1)
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    offs = tile * BLOCK_N + gl.arange(0, BLOCK_N, layout=layout)
    base = row * TOTAL_N

    if tile * BLOCK_N < ROUTER_N:
        mask = offs < ROUTER_N
        value = gl.zeros([BLOCK_N], gl.float32, layout)
        for split in range(SPLIT_K):
            value += gl.load(
                partial_ptr + split * split_stride + base + offs, mask=mask, other=0.0
            )
        gl.store(router_ptr + row * ROUTER_N + offs, value, mask=mask)
        return
    if tile * BLOCK_N < ROUTER_N + LATENT_N:
        mask = offs < ROUTER_N + LATENT_N
        value = gl.zeros([BLOCK_N], gl.float32, layout)
        for split in range(SPLIT_K):
            value += gl.load(
                partial_ptr + split * split_stride + base + offs, mask=mask, other=0.0
            )
        column = offs - ROUTER_N
        gl.store(
            routed_ptr + row * LATENT_N + column,
            value.to(routed_ptr.dtype.element_ty),
            mask=mask,
        )
        return

    column = offs - ROUTER_N - LATENT_N
    mask = column < SHARED_N
    gate_base = base + ROUTER_N + LATENT_N + column
    gate_raw = gl.zeros([BLOCK_N], gl.float32, layout)
    up = gl.zeros([BLOCK_N], gl.float32, layout)
    for split in range(SPLIT_K):
        offset = split * split_stride + gate_base
        gate_raw += gl.load(partial_ptr + offset, mask=mask, other=0.0)
        up += gl.load(partial_ptr + offset + SHARED_N, mask=mask, other=0.0)
    # Round both projections through bf16 before the FP32 activation so the
    # result matches a materialized gate/up projection.
    gate_raw = gate_raw.to(gl.bfloat16).to(gl.float32)
    up = up.to(gl.bfloat16).to(gl.float32)
    gate = beta * gl.extra.libdevice.tanh(gate_raw / beta)
    gate *= 1.0 / (1.0 + gl.exp(-gate_raw))
    if HAS_LINEAR_BETA:
        up = linear_beta * gl.extra.libdevice.tanh(up / linear_beta)
    gl.store(
        shared_ptr + row * SHARED_N + column,
        (gate * up).to(shared_ptr.dtype.element_ty),
        mask=mask,
    )


def launch_gluon_latent_input_small_batch_gfx950(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    routed_weight: torch.Tensor,
    shared_gate_up_weight: torch.Tensor,
    packed_weight: torch.Tensor,
    *,
    beta: float,
    linear_beta: float | None,
    warm_max_tokens: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project router, routed latent, and shared input from one weight pass.

    Args:
        hidden_states: Contiguous BF16 activation shaped ``[tokens, hidden]``.
        router_weight: Router rows of the concatenated weight.
        routed_weight: Latent-projection rows of the concatenated weight.
        shared_gate_up_weight: Stacked shared gate/up rows of the same weight.
        packed_weight: The single tensor the three weights above are
            consecutive row views of.
        beta: Positive SiTU gate clipping scale.
        linear_beta: Optional positive SiTU linear-branch clipping scale.
        warm_max_tokens: Also compile the row tile and K split of every
            token count up to this, for startup warmup; 0 compiles only this
            call's.

    Returns:
        FP32 router logits, the BF16 routed latent, and the BF16 activated
        shared-expert input.
    """
    tokens, hidden = hidden_states.shape
    router_n = router_weight.shape[0]
    latent_n = routed_weight.shape[0]
    shared_n = shared_gate_up_weight.shape[0] // 2
    if beta <= 0.0 or (linear_beta is not None and linear_beta <= 0.0):
        raise ValueError("SiTU beta values must be positive")

    device = hidden_states.device
    dtype = hidden_states.dtype
    total_n = router_n + latent_n + 2 * shared_n

    def tiling(rows: int) -> tuple:
        split_block_m = _BLOCK_M if rows <= _BLOCK_M else _LARGE_BLOCK_M
        split_k = _split_k(rows, total_n, hidden, split_block_m)
        return (*_replicated_tile(rows), split_k)

    tile = tiling(tokens)
    block_m, block_n, split_k = tile[0], tile[2], tile[-1]
    partials = torch.empty(
        (split_k, tokens, total_n), dtype=torch.float32, device=device
    )
    split_stride = tokens * total_n
    router_out = torch.empty((tokens, router_n), dtype=torch.float32, device=device)
    routed_out = torch.empty((tokens, latent_n), dtype=dtype, device=device)
    shared_out = torch.empty((tokens, shared_n), dtype=dtype, device=device)
    emitted_n = router_n + latent_n + shared_n
    project_args = (hidden_states, packed_weight, partials, tokens, split_stride)
    epilogue_args = (
        partials,
        router_out,
        routed_out,
        shared_out,
        float(beta),
        1.0 if linear_beta is None else float(linear_beta),
        split_stride,
    )

    def project_kwargs(
        block_m: int,
        warps_m: int,
        block_n: int,
        num_warps: int,
        nbuf: int,
        group_m: bool,
        split_k: int,
    ) -> dict:
        return {
            "HIDDEN": hidden,
            "TOTAL_N": total_n,
            "BLOCK_M": block_m,
            "BLOCK_N": block_n,
            "BLOCK_K": _BLOCK_K,
            "SPLIT_K": split_k,
            "NUM_WARPS": num_warps,
            "WARPS_M": warps_m,
            "NBUF": nbuf,
            "GROUP_M": group_m,
            "num_warps": num_warps,
        }

    def epilogue_kwargs(split_k: int) -> dict:
        return {
            "SPLIT_K": split_k,
            "TOTAL_N": total_n,
            "ROUTER_N": router_n,
            "LATENT_N": latent_n,
            "SHARED_N": shared_n,
            "HAS_LINEAR_BETA": linear_beta is not None,
            "BLOCK_N": _EPILOGUE_BLOCK_N,
            "num_warps": 4,
        }

    for other in dict.fromkeys(tiling(rows) for rows in range(1, warm_max_tokens + 1)):
        if other == tile:
            continue
        for kernel, args, kwargs in (
            (
                gluon_latent_input_small_batch_gfx950,
                project_args,
                project_kwargs(*other),
            ),
            (
                gluon_latent_input_small_batch_epilogue_gfx950,
                epilogue_args,
                epilogue_kwargs(other[-1]),
            ),
        ):
            compile_ahead(kernel, *args, **kwargs)

    grid = (triton.cdiv(tokens, block_m) * split_k * (total_n // block_n),)
    gluon_latent_input_small_batch_gfx950[grid](*project_args, **project_kwargs(*tile))
    gluon_latent_input_small_batch_epilogue_gfx950[
        (tokens, triton.cdiv(emitted_n, _EPILOGUE_BLOCK_N))
    ](*epilogue_args, **epilogue_kwargs(split_k))
    return router_out, routed_out, shared_out


__all__ = ["launch_gluon_latent_input_small_batch_gfx950"]
