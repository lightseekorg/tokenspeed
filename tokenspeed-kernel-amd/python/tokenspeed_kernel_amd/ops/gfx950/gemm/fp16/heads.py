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

"""Per-head BF16 GEMM for prefill-sized row counts on gfx950.

``C[m, h, :] = A[m, h, :] @ W[h]`` for ``A`` of ``[M, H, K]``, ``W`` of
``[H, K, N]`` with K contiguous, and ``C`` of ``[M, H, N]``: the MLA query
absorption (``w_kc``) and value projection (``w_vc``) of a prefill chunk.
Each program computes one ``BLOCK_M x BLOCK_N`` tile of one head over all of
K like the pipelined dense GEMM (``pipelined.py``): A and W tiles go straight
to LDS ``NUM_STAGES - 1`` K tiles ahead of the MFMAs that read them, and the
tile is stored once.

The output is rounded to BF16 first, then converted by the store, so an FP8
destination holds exactly what an FP8 conversion of a BF16 result would.
With ``QUANT_GROUP`` set the epilogue instead writes E4M3 codes and one FP32
scale per row and ``QUANT_GROUP`` output columns, in the reciprocal form of
the token-group quantizer (``fp8_group_quantize_into``) applied to that BF16
result. Programs of one head are consecutive and, after the XCD remap, share
an XCD, so the head's weight stays in that XCD's L2.

The absorption may also make the NoPE MLA write of its rows
(``MLAWriteFold``): the query's RoPE channels and the latent rows into their
cache slots, as ``apply_rope_mla_set_kv_buffer_triton`` writes them without
rotation (the same store conversions and ``sanitize`` clamp), so a prefill
chunk's whole absorbed prologue is one launch.

A row's result depends only on K and the config, never on the other rows of
the launch: every output accumulates its K tiles in order.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950._xcd import _remap_xcd

cdna4 = gl.amd.cdna4
async_copy = gl.amd.cdna4.async_copy

_FP8_MAX = gl.constexpr(448.0)


def _heads_launch_metadata(grid, kernel, args):
    m, n, k, h = args["M"], args["N"], args["K"], args["H"]
    elem = args["a_ptr"].element_size()
    out_elem = args["c_ptr"].element_size()
    column_tiles = n // args["BLOCK_N"]
    row_tiles = triton.cdiv(m, args["BLOCK_M"])
    return {
        "name": f"{kernel.name} [M={m}, H={h}, N={n}, K={k}]",
        "flops16": 2 * m * h * n * k,
        # Every column tile reads its A rows (the later ones mostly from L2);
        # every row tile reads the head's weight tile (mostly from L2).
        "bytes": (column_tiles * m * k + row_tiles * n * k) * h * elem
        + m * h * n * out_elem,
    }


@gluon.constexpr_function
def _direct_load_layout(shared_layout, num_warps: int):
    """Register layout whose waves each write one contiguous LDS span (see
    the pipelined dense GEMM)."""
    bases = [list(b) for b in shared_layout.offset_bases]
    warp_bits = num_warps.bit_length() - 1
    return gl.DistributedLinearLayout(
        reg_bases=bases[0:3] + bases[9 + warp_bits :],
        lane_bases=bases[3:9],
        warp_bases=bases[9 : 9 + warp_bits],
        block_bases=[],
        shape=shared_layout.shape,
    )


@gluon.jit
def _mla_rope_rows(
    src_ptr,
    dst_ptr,
    M,
    row0,
    head,
    stride_sm,
    stride_sh,
    stride_dm,
    stride_dh,
    BLOCK_M: gl.constexpr,
    ROPE: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Head ``head``'s RoPE channels of rows ``[row0, row0 + BLOCK_M)`` into
    the query, converted by the store: the NoPE MLA write's query part."""
    lanes_c: gl.constexpr = ROPE // 8
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [64 // lanes_c, lanes_c], [NUM_WARPS, 1], [1, 0]
    )
    rows = gl.arange(0, BLOCK_M, gl.SliceLayout(1, layout))
    cols = gl.arange(0, ROPE, gl.SliceLayout(0, layout))
    mask = ((row0 + rows) < M)[:, None]
    src = src_ptr + row0.to(gl.int64) * stride_sm + head.to(gl.int64) * stride_sh
    dst = dst_ptr + row0.to(gl.int64) * stride_dm + head.to(gl.int64) * stride_dh
    values = gl.load(src + rows[:, None] * stride_sm + cols[None, :], mask=mask)
    gl.store(
        dst + rows[:, None] * stride_dm + cols[None, :],
        values.to(dst_ptr.dtype.element_ty),
        mask=mask,
    )


@gluon.jit
def _mla_latent_part(
    src_ptr,
    stride_src,
    kv_ptr,
    loc_ptr,
    owned_ptr,
    M,
    row0,
    stride_kvp,
    stride_kvt,
    stride_loc,
    OFFSET: gl.constexpr,
    WIDTH: gl.constexpr,
    ROWS: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    SANITIZE: gl.constexpr,
    MAX_FINITE: gl.constexpr,
    HAS_OWNED: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """``WIDTH`` latent channels of rows ``[row0, row0 + ROWS)`` into their
    cache slots at channel ``OFFSET``: the NoPE MLA write's latent part, the
    NaN/inf clamp (``SANITIZE``) and the store conversion as there."""
    lanes_c: gl.constexpr = WIDTH // 8 if WIDTH // 8 < 64 else 64
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [64 // lanes_c, lanes_c], [NUM_WARPS, 1], [1, 0]
    )
    rows = row0 + gl.arange(0, ROWS, gl.SliceLayout(1, layout))
    cols = gl.arange(0, WIDTH, gl.SliceLayout(0, layout))
    in_rows = rows < M
    loc = gl.load(loc_ptr + rows.to(gl.int64) * stride_loc, mask=in_rows, other=0)
    loc = loc.to(gl.int64)
    stored = in_rows
    if HAS_OWNED:
        stored = stored & gl.load(owned_ptr + rows, mask=in_rows, other=0).to(gl.int1)
    dst = kv_ptr + (loc // PAGE_SIZE) * stride_kvp + (loc % PAGE_SIZE) * stride_kvt
    values = gl.load(
        src_ptr + rows.to(gl.int64)[:, None] * stride_src + cols[None, :],
        mask=in_rows[:, None],
    )
    if SANITIZE:
        values = values.to(gl.float32)
        values = gl.where(values != values, 0.0, values)
        values = gl.minimum(gl.maximum(values, -MAX_FINITE), MAX_FINITE)
    gl.store(
        dst[:, None] + OFFSET + cols[None, :],
        values.to(kv_ptr.dtype.element_ty),
        mask=stored[:, None],
    )


@gluon.jit(launch_metadata=_heads_launch_metadata, do_not_specialize=("M",))
def gluon_bmm_a16w16_heads_gfx950(
    a_ptr,
    w_ptr,
    c_ptr,
    scale_ptr,
    M,
    stride_am,
    stride_ah,
    stride_wh,
    stride_wn,
    stride_cm,
    stride_ch,
    stride_sm,
    qpe_ptr,
    stride_pm,
    stride_ph,
    qrope_ptr,
    stride_rm,
    stride_rh,
    knope_ptr,
    stride_knm,
    krope_ptr,
    stride_krm,
    kv_ptr,
    stride_kvp,
    stride_kvt,
    loc_ptr,
    stride_loc,
    owned_ptr,
    H: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    QUANT_GROUP: gl.constexpr,
    ROPE: gl.constexpr,
    LATENT_NOPE: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    SANITIZE: gl.constexpr,
    MAX_FINITE: gl.constexpr,
    HAS_OWNED: gl.constexpr,
):
    """One head's output tile over all of K; see the module docstring.

    Program ``pid`` (after the XCD remap) computes head ``pid // (row tiles *
    column tiles)``, then row tile, then column tile. Offsets inside a tile
    are int32 from int64 per-program bases (the launcher bounds them).
    With ``ROPE`` set (the folded NoPE MLA write) a row tile's first column
    tile also copies its head's query RoPE channels, and one head's last
    column tile (the head is the row tile index modulo the head count) the
    rows' latent into their cache slots.
    """
    NUM_WARPS: gl.constexpr = WARPS_M * WARPS_N
    gl.static_assert(K % BLOCK_K == 0, "per-head GEMM needs whole K tiles")
    gl.static_assert(N % BLOCK_N == 0, "per-head GEMM needs whole N tiles")
    K_TILES: gl.constexpr = K // BLOCK_K
    gl.static_assert(NUM_STAGES >= 2 and K_TILES >= NUM_STAGES - 1)
    gl.static_assert(K_TILES <= 32, "the K walk is unrolled")
    NUM_N: gl.constexpr = N // BLOCK_N

    pid = gl.program_id(axis=0)
    num_m = gl.cdiv(M, BLOCK_M)
    if NUM_XCDS > 1:
        pid = _remap_xcd(pid, num_m * NUM_N * H, NUM_XCDS)
    head = pid // (num_m * NUM_N)
    pid_m = pid // NUM_N % num_m
    pid_n = pid % NUM_N
    row0 = pid_m * BLOCK_M
    col0 = pid_n * BLOCK_N

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[WARPS_M, WARPS_N],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    shared_a: gl.constexpr = cdna4.compute_efficient_padded_shared_layout(
        dot_a, [BLOCK_M, BLOCK_K], a_ptr.dtype.element_ty, is_k_contig=True
    )
    shared_b: gl.constexpr = cdna4.compute_efficient_padded_shared_layout(
        dot_b, [BLOCK_K, BLOCK_N], w_ptr.dtype.element_ty, is_k_contig=True
    )
    load_a: gl.constexpr = _direct_load_layout(shared_a, NUM_WARPS)
    load_b: gl.constexpr = _direct_load_layout(shared_b, NUM_WARPS)
    smem_a = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [NUM_STAGES, BLOCK_M, BLOCK_K], shared_a
    )
    smem_b = gl.allocate_shared_memory(
        w_ptr.dtype.element_ty, [NUM_STAGES, BLOCK_K, BLOCK_N], shared_b
    )

    # Rows past M clamp onto the last row, so every load stays in bounds; the
    # store mask drops their outputs.
    offs_am = gl.arange(0, BLOCK_M, gl.SliceLayout(1, load_a))
    offs_ak = gl.arange(0, BLOCK_K, gl.SliceLayout(0, load_a))
    offs_bn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, load_b))
    offs_bk = gl.arange(0, BLOCK_K, gl.SliceLayout(1, load_b))
    rows = gl.minimum(row0 + offs_am, M - 1) - row0
    a_base = a_ptr + row0.to(gl.int64) * stride_am + head.to(gl.int64) * stride_ah
    w_base = w_ptr + head.to(gl.int64) * stride_wh + col0.to(gl.int64) * stride_wn
    a_offs = rows[:, None] * stride_am + offs_ak[None, :]
    b_offs = offs_bn[None, :] * stride_wn + offs_bk[:, None]

    for s in gl.static_range(NUM_STAGES - 1):
        async_copy.buffer_load_to_shared(smem_a.index(s), a_base, a_offs + s * BLOCK_K)
        async_copy.buffer_load_to_shared(smem_b.index(s), w_base, b_offs + s * BLOCK_K)
        async_copy.commit_group()

    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfma)
    # The MLA projections' K is short (6-16 tiles): unrolled, the walk
    # issues no loads past the last tile.
    for t in gl.static_range(K_TILES):
        # Tile t has landed for every wave, and every wave is done reading
        # the buffer tile t - 1 used, which the next load refills.
        async_copy.wait_group(NUM_STAGES - 2)
        gl.barrier()
        if t + NUM_STAGES - 1 < K_TILES:
            refill = (t + NUM_STAGES - 1) % NUM_STAGES
            k_next = (t + NUM_STAGES - 1) * BLOCK_K
            async_copy.buffer_load_to_shared(
                smem_a.index(refill), a_base, a_offs + k_next
            )
            async_copy.buffer_load_to_shared(
                smem_b.index(refill), w_base, b_offs + k_next
            )
        # An empty group keeps the wait counts uniform over the tail.
        async_copy.commit_group()
        a = async_copy.load_shared_relaxed(smem_a.index(t % NUM_STAGES), dot_a)
        b = async_copy.load_shared_relaxed(smem_b.index(t % NUM_STAGES), dot_b)
        acc = cdna4.mfma(a, b, acc)

    # Round once to BF16: an FP8 destination converts that value.
    rounded = acc.to(gl.bfloat16)
    if QUANT_GROUP == 0:
        out_elem_bytes: gl.constexpr = c_ptr.dtype.element_ty.primitive_bitwidth // 8
        vec: gl.constexpr = 16 // out_elem_bytes
        lanes_n: gl.constexpr = BLOCK_N // vec if BLOCK_N // vec < 64 else 64
        store_layout: gl.constexpr = gl.BlockedLayout(
            [1, vec], [64 // lanes_n, lanes_n], [NUM_WARPS, 1], [1, 0]
        )
        out = gl.convert_layout(rounded, store_layout).to(c_ptr.dtype.element_ty)
        offs_cm = gl.arange(0, BLOCK_M, gl.SliceLayout(1, store_layout))
        offs_cn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, store_layout))
        c_base = c_ptr + row0.to(gl.int64) * stride_cm + head.to(gl.int64) * stride_ch
        c_base = c_base + col0
        mask = (row0 + offs_cm)[:, None] < M
        cdna4.buffer_store(
            ptr=c_base,
            offsets=offs_cm[:, None] * stride_cm + offs_cn[None, :],
            stored_value=out,
            mask=mask,
        )
    else:
        gl.static_assert(BLOCK_N % QUANT_GROUP == 0)
        GROUPS: gl.constexpr = BLOCK_N // QUANT_GROUP
        # One row's QUANT_GROUP columns per lane group: [BLOCK_M, GROUPS, G].
        lanes_g: gl.constexpr = QUANT_GROUP // 16 if QUANT_GROUP // 16 < 64 else 64
        quant_layout: gl.constexpr = gl.BlockedLayout(
            [1, 1, 16], [64 // lanes_g, 1, lanes_g], [NUM_WARPS, 1, 1], [2, 1, 0]
        )
        values = gl.convert_layout(
            rounded.reshape([BLOCK_M, GROUPS, QUANT_GROUP]), quant_layout
        ).to(gl.float32)
        # The token-group quantizer's reciprocal form, in its order.
        scale = gl.maximum(gl.max(gl.abs(values), axis=2), 1e-10) / _FP8_MAX
        inverse_scale = 1.0 / scale
        normalized = values * inverse_scale[:, :, None]
        codes = gl.minimum(gl.maximum(normalized, -_FP8_MAX), _FP8_MAX).to(
            c_ptr.dtype.element_ty
        )
        offs_qm = gl.arange(
            0, BLOCK_M, gl.SliceLayout(1, gl.SliceLayout(2, quant_layout))
        )
        offs_qg = gl.arange(
            0, GROUPS, gl.SliceLayout(0, gl.SliceLayout(2, quant_layout))
        )
        offs_qc = gl.arange(
            0, QUANT_GROUP, gl.SliceLayout(0, gl.SliceLayout(1, quant_layout))
        )
        c_base = c_ptr + row0.to(gl.int64) * stride_cm + head.to(gl.int64) * stride_ch
        c_base = c_base + col0
        code_offs = (
            offs_qm[:, None, None] * stride_cm
            + offs_qg[None, :, None] * QUANT_GROUP
            + offs_qc[None, None, :]
        )
        rows_ok = (row0 + offs_qm) < M
        cdna4.buffer_store(
            ptr=c_base,
            offsets=code_offs,
            stored_value=codes,
            mask=rows_ok[:, None, None],
        )
        # Scales of head h's column groups sit at h * N / QUANT_GROUP.
        s_base = (
            scale_ptr + row0.to(gl.int64) * stride_sm + (head * N + col0) // QUANT_GROUP
        )
        gl.store(
            s_base + offs_qm[:, None] * stride_sm + offs_qg[None, :],
            scale,
            mask=rows_ok[:, None],
        )

    if ROPE > 0:
        if pid_n == 0:
            _mla_rope_rows(
                qpe_ptr,
                qrope_ptr,
                M,
                row0,
                head,
                stride_pm,
                stride_ph,
                stride_rm,
                stride_rh,
                BLOCK_M,
                ROPE,
                NUM_WARPS,
            )
        # The last column tile of one head per row tile (the row tile index
        # modulo the head count) writes the rows' latent, so the extra work
        # spreads over the heads (every XCD) and off the RoPE copies.
        if pid_n == NUM_N - 1 and head == pid_m % H:
            # 32-row pieces keep the latent rows' registers bounded.
            for piece in gl.static_range(BLOCK_M // 32):
                _mla_latent_part(
                    knope_ptr,
                    stride_knm,
                    kv_ptr,
                    loc_ptr,
                    owned_ptr,
                    M,
                    row0 + piece * 32,
                    stride_kvp,
                    stride_kvt,
                    stride_loc,
                    0,
                    LATENT_NOPE,
                    32,
                    PAGE_SIZE,
                    SANITIZE,
                    MAX_FINITE,
                    HAS_OWNED,
                    NUM_WARPS,
                )
                _mla_latent_part(
                    krope_ptr,
                    stride_krm,
                    kv_ptr,
                    loc_ptr,
                    owned_ptr,
                    M,
                    row0 + piece * 32,
                    stride_kvp,
                    stride_kvt,
                    stride_loc,
                    LATENT_NOPE,
                    ROPE,
                    32,
                    PAGE_SIZE,
                    SANITIZE,
                    MAX_FINITE,
                    HAS_OWNED,
                    NUM_WARPS,
                )


class MLAWriteFold(NamedTuple):
    """The NoPE MLA write of the absorbed rows, folded into the absorption:
    the query's RoPE channels and the latent rows, as
    ``apply_rope_mla_set_kv_buffer_triton`` writes them without rotation.

    Every row-indexed tensor has unit inner stride and the absorption's M
    rows; ``kv_buffer`` is ``[pages, page_size, nope + rope]`` or
    ``[slots, nope + rope]``.
    """

    q_pe: torch.Tensor
    query_rope: torch.Tensor
    k_nope: torch.Tensor
    k_rope: torch.Tensor
    kv_buffer: torch.Tensor
    loc: torch.Tensor
    write_mask: torch.Tensor | None
    sanitize: bool
    max_finite: float


class _HeadsConfig(NamedTuple):
    block_m: int
    block_n: int
    block_k: int
    warps_m: int
    warps_n: int
    num_stages: int


# By (N, K): tuned for GLM-5.3 prefill chunks (8192 rows of 16 heads, TP4).
# 32-deep K tiles in three stages keep LDS at 72 KB, so two programs share a
# CU and one's epilogue overlaps the other's loads; the other tiles measured
# were no faster.
_HEADS_CONFIGS: dict[tuple[int, int], _HeadsConfig] = {
    # MLA query absorption (w_kc).
    (512, 192): _HeadsConfig(128, 256, 32, 2, 4, 3),
    # MLA value projection (w_vc).
    (256, 512): _HeadsConfig(128, 256, 32, 2, 4, 3),
}
_NUM_XCDS = 8


def supports_gluon_bmm_a16w16_heads_gfx950(n: int, k: int) -> bool:
    """Whether the per-head GEMM has a measured config for ``[K, N]`` heads."""
    return (n, k) in _HEADS_CONFIGS


def launch_gluon_bmm_a16w16_heads_gfx950(
    A: torch.Tensor,
    W: torch.Tensor,
    out: torch.Tensor,
    *,
    scales: torch.Tensor | None,
    quant_group: int,
    mla_write: MLAWriteFold | None,
) -> torch.Tensor:
    """Compute ``out[m, h] = A[m, h] @ W[h]`` for every head in one launch.

    Args:
        A: ``[M, H, K]`` BF16 rows with unit inner stride; any token and head
            strides that keep 16-byte rows.
        W: ``[H, K, N]`` BF16 weight with K contiguous (``stride(1) == 1``).
        out: ``[M, H, N]`` destination with unit inner stride: BF16 or E4M3
            (the BF16-rounded result, converted by the store) when
            ``quant_group`` is 0, E4M3 codes otherwise.
        scales: FP32 ``[M, H * N / quant_group]`` with unit inner stride when
            ``quant_group`` is set (one scale per row and column group, the
            token-group quantizer's reciprocal form); None otherwise.
        quant_group: 0, or the column group of the quantizing epilogue (128).
        mla_write: With the plain epilogue, the NoPE MLA write of the same
            rows to make in this launch (``MLAWriteFold``), or None.

    Returns:
        ``out``.
    """
    if A.ndim != 3 or W.ndim != 3 or out.ndim != 3:
        raise ValueError("per-head GEMM takes [M, H, K] x [H, K, N] -> [M, H, N]")
    M, H, K = A.shape
    N = W.shape[2]
    if W.shape[:2] != (H, K) or out.shape != (M, H, N):
        raise ValueError(
            f"per-head GEMM shapes do not match: A={tuple(A.shape)}, "
            f"W={tuple(W.shape)}, out={tuple(out.shape)}"
        )
    if A.dtype != torch.bfloat16 or W.dtype != torch.bfloat16:
        raise TypeError("per-head GEMM takes BF16 rows and weights")
    if not supports_gluon_bmm_a16w16_heads_gfx950(N, K):
        raise ValueError(f"per-head GEMM has no config for N={N}, K={K}")
    if A.stride(2) != 1 or W.stride(1) != 1 or out.stride(2) != 1:
        raise ValueError("per-head GEMM needs unit inner strides and a K-major W")
    # Every lane moves 16 bytes: rows, heads and weight columns start aligned.
    for name, tensor, strides in (
        ("A", A, (A.stride(0), A.stride(1))),
        ("W", W, (W.stride(0), W.stride(2))),
        ("out", out, (out.stride(0), out.stride(1))),
    ):
        size = tensor.element_size()
        if tensor.data_ptr() % 16 or any(stride * size % 16 for stride in strides):
            raise ValueError(f"per-head GEMM needs 16-byte aligned {name} rows")
    if quant_group:
        if out.dtype != torch.float8_e4m3fn or scales is None:
            raise ValueError("the quantizing epilogue writes E4M3 codes and scales")
        if (
            N % quant_group
            or scales.shape != (M, H * N // quant_group)
            or scales.dtype != torch.float32
            or scales.stride(1) != 1
            or out.stride(1) != N
        ):
            raise ValueError(
                "quantizing epilogue needs dense [M, H * N] codes and FP32 "
                f"[M, {H * N // quant_group}] scales"
            )
    elif scales is not None or out.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise ValueError("the plain epilogue stores BF16 or E4M3 and takes no scales")
    fold = _fold_arguments(mla_write, M, H, quant_group)
    config = _HEADS_CONFIGS[(N, K)]
    # Tile offsets are int32 from per-program int64 bases.
    for rows, stride in (
        (config.block_m, A.stride(0)),
        (config.block_m, out.stride(0)),
    ):
        if (rows + 1) * stride * 2 >= 2**31:
            raise ValueError("per-head GEMM row stride exceeds the int32 tile offsets")
    if M == 0:
        return out
    grid = triton.cdiv(M, config.block_m) * (N // config.block_n) * H
    gluon_bmm_a16w16_heads_gfx950[(grid,)](
        A,
        W,
        out,
        scales,
        M,
        A.stride(0),
        A.stride(1),
        W.stride(0),
        W.stride(2),
        out.stride(0),
        out.stride(1),
        0 if scales is None else scales.stride(0),
        *fold.args,
        H=H,
        N=N,
        K=K,
        BLOCK_M=config.block_m,
        BLOCK_N=config.block_n,
        BLOCK_K=config.block_k,
        WARPS_M=config.warps_m,
        WARPS_N=config.warps_n,
        NUM_STAGES=config.num_stages,
        NUM_XCDS=_NUM_XCDS,
        QUANT_GROUP=quant_group,
        **fold.constexprs,
        num_warps=config.warps_m * config.warps_n,
    )
    return out


class _FoldArguments(NamedTuple):
    args: tuple
    constexprs: dict


def _fold_arguments(
    mla_write: MLAWriteFold | None, rows: int, heads: int, quant_group: int
) -> _FoldArguments:
    """The kernel's folded-write arguments: none for a plain GEMM."""
    if mla_write is None:
        return _FoldArguments(
            (None, 0, 0, None, 0, 0, None, 0, None, 0, None, 0, 0, None, 0, None),
            {
                "ROPE": 0,
                "LATENT_NOPE": 0,
                "PAGE_SIZE": 1,
                "SANITIZE": False,
                "MAX_FINITE": 0.0,
                "HAS_OWNED": False,
            },
        )
    if quant_group:
        raise ValueError("the MLA write folds into the plain (absorbing) epilogue")
    q_pe, query_rope, k_nope, k_rope, kv, loc, owned = (
        mla_write.q_pe,
        mla_write.query_rope,
        mla_write.k_nope.reshape(rows, -1),
        mla_write.k_rope.reshape(rows, -1),
        mla_write.kv_buffer,
        mla_write.loc,
        mla_write.write_mask,
    )
    rope = q_pe.shape[-1]
    nope = k_nope.shape[-1]
    if (
        q_pe.shape != (rows, heads, rope)
        or query_rope.shape != (rows, heads, rope)
        or k_rope.shape != (rows, rope)
        or kv.shape[-1] != nope + rope
        or kv.ndim not in (2, 3)
        or loc.shape != (rows,)
        or (owned is not None and (owned.shape != (rows,) or owned.dtype != torch.bool))
        or rope not in (16, 32, 64, 128, 256)
        or nope % 64
        or nope & (nope - 1)
    ):
        raise ValueError("the folded MLA write does not match the absorbed rows")
    if any(t.stride(-1) != 1 for t in (q_pe, query_rope, k_nope, k_rope, kv)) or (
        owned is not None and owned.stride(0) != 1
    ):
        raise ValueError("the folded MLA write needs unit inner strides")
    # Row offsets inside a 128-row tile are int32.
    for tensor in (q_pe, query_rope):
        if 129 * tensor.stride(0) * tensor.element_size() >= 2**31:
            raise ValueError("the folded MLA write's row stride exceeds int32 tiles")
    return _FoldArguments(
        (
            q_pe,
            q_pe.stride(0),
            q_pe.stride(1),
            query_rope,
            query_rope.stride(0),
            query_rope.stride(1),
            k_nope,
            k_nope.stride(0),
            k_rope,
            k_rope.stride(0),
            kv,
            kv.stride(0),
            kv.stride(-2),
            loc,
            loc.stride(0),
            owned,
        ),
        {
            "ROPE": rope,
            "LATENT_NOPE": nope,
            "PAGE_SIZE": kv.shape[1] if kv.ndim == 3 else 1,
            "SANITIZE": mla_write.sanitize,
            "MAX_FINITE": mla_write.max_finite,
            "HAS_OWNED": owned is not None,
        },
    )
