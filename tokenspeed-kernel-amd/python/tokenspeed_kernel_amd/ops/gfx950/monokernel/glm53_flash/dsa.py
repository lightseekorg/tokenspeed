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

"""The next layer's DSA attention front in a GLM-5.3-Flash FFN launch (a DSA
tail): from the attention input that ent2 forms (its BF16 rows and their
group-128 E4M3 codes) to the sparse core's operands, as TokenSpeed's gfx950
decode path computes them (``Glm53FlashAttention`` up to its sparse core).

* dqa, ``2048 / 32`` tasks: 32 columns of the fused ``q_a | kv_a``
  projection (FP8 block-128 weights) of ent2's codes. A task runs
  ``gluon_mm_fp8_blockscale_decode_gfx950``'s tile (four waves split K, wave
  ``w`` takes the 128-wide group ``4 i + w`` of step ``i``, one scaled E4M3
  MFMA a group, the activation and block scales applied after it, the four
  partials summed at the end); the task's other four waves take its second
  16 columns. Equal to the regular GEMM bit for bit.
  A task also stores its rows' sums of squares over its 32 BF16 outputs:
  every reader of the latents normalizes from them (``_row_rstd``: the
  partials added in one fixed order), so each computes the same normed rows
  bit for bit, and none waits on another stage for them.
* dqb, ``4096 / 64`` tasks: the q latent's RMSNorm
  (``rmsnorm_fused_parallel``'s arithmetic) and its group-128 E4M3 codes,
  then 64 columns of ``q_b`` (FP8 block-128), the same tile.
* dqn, a task a row: the normed q latent as BF16 and its codes (for the
  kernel tests), and the normed kv latent as E4M3 into the layer's MLA cache
  at the row's write location (``mla_prologue``'s cast).
* dik, ``288 / 32`` tasks: 32 columns of the indexer's ``wk | weights_proj``
  and of its pool gate (BF16) of ent2's rows: ``gluon_gemv_a16w16_gfx950``'s
  tile (the regular path runs hipBLASLt here: equal within its rounding).
* diq, ``index_heads x index_dim / 64`` tasks: 64 columns of the indexer
  query (the indexer ``wq_b``, BF16, of the normed q latent; the decode
  GEMV's tile, bit for bit).
* dih, ``index_heads`` tasks: a head's 128-point Hadamard transform
  (``gluon_hadamard_transform_128_gfx950``'s butterfly order and scale).
* dap, a task a request: the key's LayerNorm, then the request's tokens into
  the layer's KPool (``_kpool_decode_append_kernel``'s arithmetic): every
  token's key and gate into the tail ring, and each pool its tokens complete
  (the gated average, the rotation, E4M3 codes and the scale) into the index
  plane.
* dabs, ``heads x kv_lora / 32`` tasks: 32 latent columns of a head's
  absorbed query (the head's ``q_nope`` times ``w_kc``, BF16; the regular
  path runs a hipBLASLt batched GEMM here), rounded to BF16, as E4M3: the
  sparse core's query.

Every stage's outputs are written through and published with a flag a task;
the stages poll the flags of the tasks they read.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from tokenspeed_kernel_amd import _extern
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm53_flash import seam
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

KS = gl.constexpr(4)  # the regular tiles' waves, which split K
PAIR = gl.constexpr(2)  # 16-column tiles a task (on waves 0-3 and 4-7)
TILE_N = gl.constexpr(16)  # output columns of a tile
SPAN = gl.constexpr(32)  # output columns of a task (PAIR x TILE_N)
BLOCK_M = gl.constexpr(16)  # the tiles' MFMA rows: a launch's rows at most
GROUP = gl.constexpr(128)  # K of a scaled E4M3 MFMA and of a scale block
FP8_MAX = gl.constexpr(448.0)
AMAX_EPS = gl.constexpr(1e-10)  # the token-group quantizer's amax floor
FLAG_SLOTS = 256  # flags of each stage a launch (at most a task a CTA)
MAX_ROWS = 16
DIQ_PAIRS = gl.constexpr(2)  # column pairs of a diq task
DQB_PAIRS = gl.constexpr(2)  # column pairs of a dqb task


@dataclass(frozen=True)
class DsaDims:
    """The DSA attention a tail runs (one rank's share), part of the plan.

    Args:
        heads: MLA heads a rank (``num_attention_heads / tp``).
        q_lora: The q latent's width (``q_lora_rank``).
        kv_lora: The kv latent's width (``kv_lora_rank``), the MLA cache row.
        nope: A head's query width (``qk_nope_head_dim``; no RoPE part).
        tokens: Tokens a request (the MTP verify width); the launch's rows
            are ``rows / tokens`` requests of them, request-major.
        page: Tokens of an MLA cache page.
        index_heads: The indexer's heads (replicated on every rank).
        index_dim: An indexer head's width, the key's width.
        kpool: Tokens a KPool pool compresses.
        index_rows: Pools of a KPool index page.
        index_eps: The indexer key's LayerNorm epsilon.
    """

    heads: int
    q_lora: int
    kv_lora: int
    nope: int
    tokens: int
    page: int
    index_heads: int = 32
    index_dim: int = 128
    kpool: int = 4
    index_rows: int = 16
    index_eps: float = 1e-6

    def __post_init__(self) -> None:
        if (
            self.q_lora % 512
            or self.kv_lora % 128
            or (self.q_lora + self.kv_lora) % 512
            or self.heads * self.nope % 512
        ):
            raise ValueError(f"unsupported DSA geometry {self}")
        if not 1 <= self.tokens <= MAX_ROWS:
            raise ValueError(f"a request verifies 1 to {MAX_ROWS} tokens")
        if self.index_dim != 128 or self.nope % 64 or self.kv_lora % 32:
            raise ValueError(f"unsupported DSA indexer geometry {self}")

    @property
    def min_tail(self) -> int:
        """The fewest slots of a request's KPool tail ring: a pool's earlier
        tokens and a verify's (the cache's ring may hold more; its size is
        the ring's modulus, a runtime scalar)."""
        return self.kpool + self.tokens - 1

    @property
    def ik_width(self) -> int:
        """Columns of dik's output: the key, the head weights, the gate."""
        return 2 * self.index_dim + self.index_heads

    @property
    def qkv_width(self) -> int:
        """Columns of the fused ``q_a | kv_a`` projection."""
        return self.q_lora + self.kv_lora

    @property
    def q_width(self) -> int:
        """Columns of ``q_b`` a rank (``heads x nope``)."""
        return self.heads * self.nope


def _tasks(columns: int) -> int:
    return -(-columns // int(SPAN))


def tasks(dd: DsaDims, rows: int) -> dict[str, int]:
    """Tasks of the tail's stages for ``rows`` token rows."""
    return {
        "dqa": _tasks(dd.qkv_width),
        "dik": _tasks(dd.ik_width),
        "dqb": _tasks(dd.q_width) // int(DQB_PAIRS),
        "diq": _tasks(dd.index_heads * dd.index_dim) // int(DIQ_PAIRS),
        "dqn": rows,
        "dap": rows // dd.tokens,
        "dih": dd.index_heads,
        "dabs": dd.heads * _tasks(dd.kv_lora),
    }


def check(hidden: int, dd: DsaDims, rows: int, grid: int) -> None:
    """Raise unless the regular path's FP8 decode GEMM runs the tail's
    projections at ``rows`` rows with the tile the stages reproduce, and the
    stages fit a launch."""
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.blockscale_decode import (
        _choose_config,
        prefers_gluon_mm_fp8_blockscale_decode_gfx950,
    )

    if rows % dd.tokens or not 1 <= rows <= MAX_ROWS:
        raise ValueError(
            f"a DSA tail serves 1 to {MAX_ROWS} rows of requests of "
            f"{dd.tokens} tokens, got {rows}"
        )
    for n, k in ((dd.qkv_width, hidden), (dd.q_width, dd.q_lora)):
        if not prefers_gluon_mm_fp8_blockscale_decode_gfx950(rows, n, k):
            raise ValueError(f"the regular path runs [{n}, {k}] on another GEMM")
        # The regular launch quantizes BF16 rows (<= 8 rows) or takes the
        # caller's codes: either way the same group-128 codes.
        for quantize in (False, True):
            config = _choose_config(rows, n, k, quantize)
            if config is None:
                continue
            block_m, block_n, warps, warps_n, _, split_k = config
            if (block_m, block_n, warps, warps_n, split_k) != (16, 16, 4, 1, 1):
                raise ValueError(
                    f"the regular GEMM runs [{n}, {k}] at {rows} rows with "
                    f"another tile {config}"
                )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import _config

    # The indexer's wq_b runs on the decode GEMV, whose tile diq reproduces.
    _, block_m, _, block_k_, stages_, warps = _config(
        rows, dd.index_heads * dd.index_dim, dd.q_lora, grid
    )
    if (block_m, stages_, warps, block_k_) != (16, 0, int(KS), 128):
        raise ValueError(
            f"the decode GEMV runs the indexer query at {rows} rows with another tile"
        )
    for name, count in tasks(dd, rows).items():
        if count > min(grid, FLAG_SLOTS):
            raise ValueError(f"{name}: {count} tasks exceed the launch")


def regions() -> tuple[tuple[str, int], ...]:
    return (
        ("dqaflag", FLAG_SLOTS),  # row 0: a flag a dqa task
        ("dikflag", FLAG_SLOTS),
        ("dqbflag", FLAG_SLOTS),
        ("diqflag", FLAG_SLOTS),
    )


STAGES = ("dqa", "dik", "dqb", "diq", "dqn", "dap", "dih", "dabs")


def stages(bases: dict[str, int], rows: int, dd: DsaDims) -> tuple[Stage, ...]:
    at = dict(zip(STAGES, placement(bases, STAGES)))
    n = tasks(dd, rows)
    return (
        Stage("dqa", n["dqa"], at["dqa"], reads=("axflag",), writes=("dqaflag",)),
        Stage("dik", n["dik"], at["dik"], reads=("axflag",), writes=("dikflag",)),
        Stage("dqb", n["dqb"], at["dqb"], reads=("dqaflag",), writes=("dqbflag",)),
        Stage("diq", n["diq"], at["diq"], reads=("dqaflag",), writes=("diqflag",)),
        Stage("dqn", n["dqn"], at["dqn"], reads=("dqaflag",)),
        Stage("dap", n["dap"], at["dap"], reads=("dikflag",)),
        Stage("dih", n["dih"], at["dih"], reads=("diqflag",)),
        Stage("dabs", n["dabs"], at["dabs"], reads=("dqbflag",)),
    )


@aggregate
class DsaOps:
    """The tail's weights, workspaces and cache (global memory)."""

    w_qkv: gl.tensor  # E4M3 [qkv_width, H] fused_qkv_a_proj_with_mqa
    s_qkv: gl.tensor  # FP32 [qkv_width / 128, H / 128] its block scales
    w_qn: gl.tensor  # [q_lora] q_a_layernorm's weight
    w_kvn: gl.tensor  # [kv_lora] kv_a_layernorm's weight
    w_qb: gl.tensor  # E4M3 [q_width, q_lora] q_b_proj
    s_qb: gl.tensor  # FP32 [q_width / 128, q_lora / 128] its block scales
    qkv: gl.tensor  # BF16 [R, qkv_width] workspace: the fused projection
    qn: gl.tensor  # BF16 [R, q_lora] workspace: the normed q latent
    qn_codes: gl.tensor  # E4M3 [R, q_lora] workspace: its group-128 codes
    qn_scales: gl.tensor  # FP32 [R, q_lora / 128] workspace: their scales
    q: gl.tensor  # BF16 [R, q_width] the query (q_b's output)
    ss: gl.tensor  # FP32 [R, qkv_width / 32] workspace: dqa's sums of squares
    iqr: gl.tensor  # BF16 [R, index_heads x index_dim] the index query, unrotated
    kv_cache: gl.tensor  # E4M3 the layer's MLA cache (kv_lora bytes a token)
    locs: gl.tensor  # int32 or int64 [R] the rows' cache write locations
    w_ik: gl.tensor  # BF16 [index_dim + index_heads, H] wk | weights_proj
    w_ig: gl.tensor  # BF16 [index_dim, H] index_kpool_compress_gate
    w_iq: gl.tensor  # BF16 [index_heads x index_dim, q_lora] the indexer wq_b
    ln_w: gl.tensor  # FP32 [index_dim] k_norm's weight
    ln_b: gl.tensor  # FP32 [index_dim] k_norm's bias
    ape: gl.tensor  # FP32 [kpool, index_dim] index_kpool_compress_ape
    w_kc: gl.tensor  # BF16 [heads, kv_lora, nope] the absorbed key projection
    ikg: gl.tensor  # BF16 [R, ik_width] the key, head weights and gate
    iq: gl.tensor  # BF16 [R, index_heads, index_dim] the rotated index query
    qf8: gl.tensor  # E4M3 [R, heads, kv_lora] the absorbed query
    tail_k: gl.tensor  # BF16 the KPool tail ring's keys (the layer's)
    tail_g: gl.tensor  # BF16 the KPool tail ring's gates
    seq_lens: gl.tensor  # int32 or int64 [requests] the lengths after the verify
    slots: gl.tensor  # int32 or int64 [requests] the requests' pool slots
    table: gl.tensor  # int32 or int64 [requests, cols] the page table
    index_k: gl.tensor  # E4M3 the layer's index plane's values
    index_s: gl.tensor  # FP32 the layer's index plane's scales


class CacheScalars(NamedTuple):
    """The tail's cache strides and bounds (``cache_scalars``). They are
    fixed once the caches exist, after the launches compile ahead, so they
    must not specialize the binary: neither on their values nor on their
    alignment (``__triton_do_not_specialize__``)."""

    kv_stride_t: int
    kv_stride_p: int
    tail_req: int
    tail_slot: int
    table_req: int
    table_cols: int
    tail_reqs: int
    tail_size: int
    index_page: int
    index_row: int
    scale_page: int
    scale_row: int
    index_pages: int


CacheScalars.__triton_do_not_specialize__ = CacheScalars._fields

# The positions of the scalars in ``CacheScalars``.
(
    KV_STRIDE_T,
    KV_STRIDE_P,
    TAIL_REQ,
    TAIL_SLOT,
    TABLE_REQ,
    TABLE_COLS,
    TAIL_REQS,
    TAIL_SIZE,
    INDEX_PAGE,
    INDEX_ROW,
    SCALE_PAGE,
    SCALE_ROW,
    INDEX_PAGES,
) = (gl.constexpr(i) for i in range(13))


def cache_scalars(
    kv_cache: torch.Tensor,
    tail_k: torch.Tensor,
    table: torch.Tensor,
    index_k: torch.Tensor,
    index_s: torch.Tensor,
) -> CacheScalars:
    """The tail's runtime scalars for the layer's caches: the MLA cache
    ``kv_cache`` (``[pages, page, 1, kv_lora]`` E4M3, as the regular
    prologue writes it), the KPool tail ring ``tail_k`` (``[slots, tail,
    index_dim]``, its gates alike), the page table ``table`` and the index
    plane's values ``index_k`` (``[pages, index_rows, index_dim]``) and
    scales ``index_s`` (``[pages, index_rows, 1]``)."""
    if kv_cache.dim() != 4 or kv_cache.stride(3) != 1:
        raise ValueError("the DSA tail writes [pages, page, 1, kv_lora] rows")
    if tail_k.dim() != 3 or tail_k.stride(2) != 1 or index_k.stride(2) != 1:
        raise ValueError("the DSA tail writes contiguous KPool rows")
    return CacheScalars(
        kv_cache.stride(1),
        kv_cache.stride(0),
        tail_k.stride(0),
        tail_k.stride(1),
        table.stride(0),
        table.shape[1],
        tail_k.shape[0],
        tail_k.shape[1],
        index_k.stride(0),
        index_k.stride(1),
        index_s.stride(0),
        index_s.stride(1),
        index_k.shape[0],
    )


def placeholders(t: torch.Tensor) -> tuple[tuple, CacheScalars]:
    """``(dsa_ops, dsa_scalars)`` of a launch without a DSA tail: the
    launch's tensor ``t`` (any, never read) and scalars, so the call
    allocates nothing."""
    return (t,) * 32, CacheScalars(*(0,) * len(CacheScalars._fields))


@gluon.constexpr_function
def _block_k(k):
    """The decode GEMV tile's per-wave K step: 128, or 64 past a short K."""
    return 128 if int(k) >= 128 * int(KS) else 64


@gluon.constexpr_function
def _split_n_mfma(num_warps):
    # Four waves split K (the batch dimension, as the decode GEMV tile's four
    # waves), the others split a task's two tiles' columns: the A operand
    # (one K slice) is the same for both column splits.
    return gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[KS, 1, num_warps // KS],
    )


@gluon.constexpr_function
def _weight_layout(num_warps):
    # [K slice, BK, task columns]: 16 contiguous bytes of a weight row a lane.
    return gl.BlockedLayout([1, 8, 1], [1, 8, 8], [KS, 1, num_warps // KS], [1, 2, 0])


@gluon.jit
def _tile_weights(w_ptr, task, N, K: gl.constexpr, BK: gl.constexpr):
    """Every K iteration's BF16 weight fragments of task ``task``'s columns
    ``[32 task, 32 task + 32)``: K slice ``s`` of iteration ``it`` is
    ``s * BK + it * 4 BK`` (the decode GEMV tile's split); zero past ``N``
    and ``K``."""
    NW: gl.constexpr = gl.num_warps()
    gl.static_assert(NW // KS * TILE_N == SPAN, "eight waves: two tiles")
    KITER: gl.constexpr = KS * BK
    ITERS: gl.constexpr = (K + KITER - 1) // KITER
    wl: gl.constexpr = _weight_layout(NW)
    ws_ = gl.arange(0, KS, gl.SliceLayout(1, gl.SliceLayout(2, wl)))
    wk = gl.arange(0, BK, gl.SliceLayout(0, gl.SliceLayout(2, wl)))
    wn = gl.arange(0, SPAN, gl.SliceLayout(0, gl.SliceLayout(1, wl)))
    col = task * SPAN + wn
    k = (ws_ * BK)[:, None, None] + wk[None, :, None]
    offs = k + gl.minimum(col, N - 1)[None, None, :] * K
    mask = (col < N)[None, None, :] & (k < K)
    ws = ()
    for it in gl.static_range(ITERS):
        ws += (
            cdna4.buffer_load(
                w_ptr, offs + it * KITER, mask=mask & (k + it * KITER < K), cache=".cg"
            ),
        )
    return ws


@gluon.constexpr_function
def _fp8_mfma(num_warps):
    # Four waves split K (the batch dimension, as the regular tile's four
    # waves), the others split a task's two tiles' columns.
    return gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 128],
        transposed=True,
        warps_per_cta=[KS, 1, num_warps // KS],
    )


@gluon.constexpr_function
def _codes_layout(num_warps):
    # [K slice, rows, 128] of a step: each lane moves 16 bytes of one row,
    # the lanes span a group's 128 columns and then rows (the regular
    # staging layout with the second wave group on the rows).
    return gl.BlockedLayout([1, 1, 16], [1, 8, 8], [KS, num_warps // KS, 1], [2, 1, 0])


@gluon.jit
def _fp8_weights(w_ptr, s_ptr, task, N, K: gl.constexpr):
    """Every step's weight codes and block scales of task ``task``'s
    columns ``[32 task, 32 task + 32)`` (rows past ``N`` clamp to the last;
    the store drops them): step ``i``'s K slice ``w`` is group ``4 i + w``."""
    NW: gl.constexpr = gl.num_warps()
    gl.static_assert(NW // KS * TILE_N == SPAN, "eight waves: two tiles")
    STEPS: gl.constexpr = K // (KS * GROUP)
    gl.static_assert(STEPS * KS * GROUP == K, "K is whole steps")
    mfma: gl.constexpr = _fp8_mfma(NW)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mfma, 32)
    bs_l: gl.constexpr = gl.SliceLayout(1, mfma)
    w_b = gl.arange(0, KS, gl.SliceLayout(1, gl.SliceLayout(2, dot_b)))
    k_b = gl.arange(0, GROUP, gl.SliceLayout(0, gl.SliceLayout(2, dot_b)))
    n_b = gl.arange(0, SPAN, gl.SliceLayout(0, gl.SliceLayout(1, dot_b)))
    rows = gl.minimum(task * SPAN + n_b, N - 1)
    offs = rows[None, None, :] * K + (w_b * GROUP)[:, None, None] + k_b[None, :, None]
    offs = gl.max_contiguous(gl.multiple_of(offs, [1, 16, 1]), [1, 16, 1])
    GROUPS: gl.constexpr = K // GROUP
    w_s = gl.arange(0, KS, gl.SliceLayout(1, bs_l))
    one = gl.arange(0, 1, gl.SliceLayout(0, bs_l))
    s_offs = ((task * SPAN) // GROUP + one)[None, :] * GROUPS + w_s[:, None]
    ws = ()
    for i in gl.static_range(STEPS):
        ws += (
            (
                cdna4.buffer_load(w_ptr + i * (KS * GROUP), offs, cache=".cg"),
                cdna4.buffer_load(s_ptr + i * KS, s_offs, cache=".cg"),
            ),
        )
    return ws


@gluon.jit
def _fp8_rows(a_ptr, as_ptr, R: gl.constexpr, K: gl.constexpr):
    """Every step's E4M3 codes ``[KS, RP, 128]`` and scales ``[KS, RP]`` of
    rows ``< R`` of ``a_ptr`` (``[R, K]`` codes, ``[R, K / 128]`` scales),
    loaded past the caches (another CTA wrote them in this launch)."""
    NW: gl.constexpr = gl.num_warps()
    RP: gl.constexpr = triton.next_power_of_2(R)
    STEPS: gl.constexpr = K // (KS * GROUP)
    GROUPS: gl.constexpr = K // GROUP
    cl: gl.constexpr = _codes_layout(NW)
    g = gl.arange(0, KS, gl.SliceLayout(1, gl.SliceLayout(2, cl)))
    r = gl.arange(0, RP, gl.SliceLayout(0, gl.SliceLayout(2, cl)))
    c = gl.arange(0, GROUP, gl.SliceLayout(0, gl.SliceLayout(1, cl)))
    offs = (r * K)[None, :, None] + (g * GROUP)[:, None, None] + c[None, None, :]
    live = (r < R)[None, :, None]
    s_offs = (gl.minimum(r, R - 1) * GROUPS)[None, :] + g[:, None]
    loads = ()
    for i in gl.static_range(STEPS):
        loads += (
            (
                cdna4.buffer_load(
                    a_ptr + i * (KS * GROUP), offs, mask=live, other=0.0, cache=".cv"
                ),
                cdna4.buffer_load(as_ptr + i * KS, s_offs, cache=".cv"),
            ),
        )
    return loads


@gluon.jit
def _fp8_stage(loads, R: gl.constexpr, K: gl.constexpr):
    """The staged rows ``loads`` (every step's E4M3 codes and scales) into
    LDS, for the tiles of a task."""
    RP: gl.constexpr = triton.next_power_of_2(R)
    STEPS: gl.constexpr = K // (KS * GROUP)
    smem_a = gl.allocate_shared_memory(
        gl.float8e4nv,
        [STEPS, KS, BLOCK_M, GROUP],
        gl.SwizzledSharedLayout(1, 1, 1, order=[2, 1, 0]),
    )
    smem_s = gl.allocate_shared_memory(
        gl.float32,
        [STEPS, KS, BLOCK_M],
        gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]),
    )
    # Rows [RP, BLOCK_M) stay unwritten: an output row depends only on its
    # own A row, and the store drops rows past R.
    for i in gl.static_range(STEPS):
        smem_a.index(i).slice(0, RP, dim=1).store(loads[i][0])
        smem_s.index(i).slice(0, RP, dim=1).store(loads[i][1])
    gl.barrier()
    return smem_a, smem_s


@gluon.jit
def _fp8_mma(staged, ws, K: gl.constexpr):
    """A tile pair's ``[BLOCK_M, 32]`` FP32 output: every step's scaled E4M3
    MFMA of the staged rows and the weights ``ws``, the activation scale
    then the block scale applied, the four K slices summed in the regular
    tile's reduction."""
    NW: gl.constexpr = gl.num_warps()
    STEPS: gl.constexpr = K // (KS * GROUP)
    mfma: gl.constexpr = _fp8_mfma(NW)
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mfma, 32)
    as_l: gl.constexpr = gl.SliceLayout(2, mfma)
    smem_a, smem_s = staged
    acc = gl.zeros((KS, BLOCK_M, SPAN), gl.float32, mfma)
    for i in gl.static_range(STEPS):
        a = smem_a.index(i).load(dot_a)
        a_s = smem_s.index(i).load(as_l)
        partial = cdna4.mfma_scaled(
            a,
            None,
            "e4m3",
            ws[i][0],
            None,
            "e4m3",
            gl.zeros((KS, BLOCK_M, SPAN), gl.float32, mfma),
        )
        acc = gl.fma(partial * a_s[:, :, None], ws[i][1][:, None, :], acc)
    return gl.sum(acc, axis=0)


@gluon.jit
def _store_cols(out, y_ptr, stride_ym, task, N, R: gl.constexpr):
    """Rows ``< R`` of columns ``< N`` of a task's ``[BLOCK_M, 32]`` output,
    rounded to BF16, written through."""
    NW: gl.constexpr = gl.num_warps()
    ol: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [1, NW], [1, 0])
    out = gl.convert_layout(out, ol)
    om = gl.arange(0, BLOCK_M, gl.SliceLayout(1, ol))
    on = task * SPAN + gl.arange(0, SPAN, gl.SliceLayout(0, ol))
    cdna4.buffer_store(
        out.to(gl.bfloat16),
        y_ptr,
        (om * stride_ym)[:, None] + on[None, :],
        mask=(om < R)[:, None] & (on < N)[None, :],
        cache=".wt",
    )


@gluon.jit
def dqa_stage(
    mb, task, ops, codes_ptr, scales_ptr, H: gl.constexpr, STAGE: gl.constexpr
):
    """Task ``task`` of dqa: columns ``[32 task, 32 task + 32)`` of the fused
    ``q_a | kv_a`` projection of ent2's codes ``codes_ptr`` (E4M3 ``[R,
    H]``) and scales ``scales_ptr`` (FP32 ``[R, H / 128]``). Every step's
    weights issue before the input's poll."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    DD: gl.constexpr = schedule.dims(mb.plan).dsa
    N: gl.constexpr = DD.qkv_width
    NW: gl.constexpr = gl.num_warps()
    ws = _fp8_weights(ops.w_qkv, ops.s_qkv, task, N, H)
    lanes = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
    mb.poll_waves("axflag", gl.minimum(lanes, R - 1), seam.spin_waves(lanes, R))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    out = _fp8_mma(_fp8_stage(_fp8_rows(codes_ptr, scales_ptr, R, H), R, H), ws, H)
    mb.stamp(STAGE, trace.COMPUTED)
    _store_cols(out, ops.qkv, N, task, N, R)
    # The rows' sums of squares of the task's BF16 outputs.
    sl: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [1, NW], [1, 0])
    ob = gl.convert_layout(out, sl).to(gl.bfloat16).to(gl.float32)
    ss = gl.sum(ob * ob, axis=1)
    sm = gl.arange(0, BLOCK_M, gl.SliceLayout(1, sl))
    gl.store(ops.ss + sm * (N // SPAN) + task, ss, mask=sm < R, cache_modifier=".wt")
    mb.raise_flag("dqaflag", task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _row_rstd(
    ss_ptr,
    R: gl.constexpr,
    NT: gl.constexpr,
    FIRST: gl.constexpr,
    COUNT: gl.constexpr,
    WIDTH: gl.constexpr,
    EPS: gl.constexpr,
):
    """``rsqrt(mean square + EPS)`` of rows ``< R`` over dqa tasks ``[FIRST,
    FIRST + COUNT)`` (their sums of squares, ``ss_ptr`` ``[R, NT]``), one
    lane a row adding its partials in one fixed order: every caller gets the
    same bits. ``[RP]`` FP32."""
    NW: gl.constexpr = gl.num_warps()
    RP: gl.constexpr = triton.next_power_of_2(R)
    CP: gl.constexpr = triton.next_power_of_2(COUNT)
    pl: gl.constexpr = gl.BlockedLayout([1, CP], [64, 1], [NW, 1], [1, 0])
    rr = gl.arange(0, RP, gl.SliceLayout(1, pl))
    cc = gl.arange(0, CP, gl.SliceLayout(0, pl))
    p = cdna4.buffer_load(
        ss_ptr,
        (gl.minimum(rr, R - 1) * NT + FIRST)[:, None] + cc[None, :],
        mask=(cc < COUNT)[None, :],
        other=0.0,
        cache=".cv",
    )
    return gl.rsqrt(gl.sum(p, axis=1) / WIDTH + EPS)


@gluon.jit
def dqb_stage(mb, task, ops, EPS: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of dqb: the q latent's RMSNorm and group-128 codes (from
    dqa's rows and sums of squares), then ``DQB_PAIRS`` tile pairs of
    ``q_b`` (``32 DQB_PAIRS`` columns from ``32 DQB_PAIRS task``)."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    DD: gl.constexpr = schedule.dims(mb.plan).dsa
    N: gl.constexpr = DD.q_width
    K: gl.constexpr = DD.q_lora
    QW: gl.constexpr = DD.qkv_width
    NT: gl.constexpr = QW // SPAN
    NW: gl.constexpr = gl.num_warps()
    STEPS: gl.constexpr = K // (KS * GROUP)
    ws = ()
    for p in gl.static_range(DQB_PAIRS):
        ws += (_fp8_weights(ops.w_qb, ops.s_qb, task * DQB_PAIRS + p, N, K),)
    cl: gl.constexpr = _codes_layout(NW)
    g = gl.arange(0, KS, gl.SliceLayout(1, gl.SliceLayout(2, cl)))
    r = gl.arange(0, RP, gl.SliceLayout(0, gl.SliceLayout(2, cl)))
    c = gl.arange(0, GROUP, gl.SliceLayout(0, gl.SliceLayout(1, cl)))
    lanes = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
    mb.poll_waves("dqaflag", gl.minimum(lanes, NT - 1), seam.spin_waves(lanes, NT))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    # Every load first (the rows, then their sums): the norm's layout
    # change waits at a barrier the loads need not.
    live = (r < R)[None, :, None]
    xs = ()
    for i in gl.static_range(STEPS):
        cols = (g * GROUP + i * (KS * GROUP))[:, None, None] + c[None, None, :]
        xs += (
            cdna4.buffer_load(
                ops.qkv,
                (r * QW)[None, :, None] + cols,
                mask=live,
                other=0.0,
                cache=".cv",
            ),
        )
    rstd = _row_rstd(ops.ss, R, NT, 0, K // SPAN, K, EPS)
    rstd = gl.convert_layout(rstd, gl.SliceLayout(0, gl.SliceLayout(2, cl)))
    loads = ()
    for i in gl.static_range(STEPS):
        cols = (g * GROUP + i * (KS * GROUP))[:, None, None] + c[None, None, :]
        w = gl.load(ops.w_qn + cols).to(gl.float32)
        y = (
            (xs[i].to(gl.float32) * rstd[None, :, None] * w)
            .to(gl.bfloat16)
            .to(gl.float32)
        )
        scale = gl.maximum(gl.max(gl.abs(y), axis=2), AMAX_EPS) / FP8_MAX
        inverse = 1.0 / scale
        codes = gl.minimum(gl.maximum(y * inverse[:, :, None], -FP8_MAX), FP8_MAX)
        loads += ((codes.to(gl.float8e4nv), scale),)
    staged = _fp8_stage(loads, R, K)
    mb.stamp(STAGE, trace.COMPUTED)
    for p in gl.static_range(DQB_PAIRS):
        out = _fp8_mma(staged, ws[p], K)
        _store_cols(out, ops.q, N, task * DQB_PAIRS + p, N, R)
    mb.raise_flag("dqbflag", task)
    mb.stamp(STAGE, trace.END)


@gluon.constexpr_function
def _norm_layout(num_warps):
    # [128-column groups, 128]: a wave a group at a time, two values a lane.
    return gl.BlockedLayout([1, 2], [1, 64], [num_warps, 1], [1, 0])


@gluon.jit
def dqn_stage(mb, row, ops, sc, EPS: gl.constexpr, STAGE: gl.constexpr):
    """Row ``row``'s dqn task: the normed q latent as BF16 and its codes
    (dqb's arithmetic) and the normed kv latent as E4M3 into the MLA cache
    at the row's location."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    DD: gl.constexpr = schedule.dims(mb.plan).dsa
    QL: gl.constexpr = DD.q_lora
    KL: gl.constexpr = DD.kv_lora
    PAGE: gl.constexpr = DD.page
    N: gl.constexpr = DD.qkv_width
    NT: gl.constexpr = N // SPAN
    G: gl.constexpr = N // GROUP
    GQ: gl.constexpr = QL // GROUP
    NW: gl.constexpr = gl.num_warps()
    nl: gl.constexpr = _norm_layout(NW)
    gi = gl.arange(0, G, gl.SliceLayout(1, nl))
    ci = gl.arange(0, GROUP, gl.SliceLayout(0, nl))
    is_q = (gi < GQ)[:, None]
    w = gl.where(
        is_q,
        gl.load(ops.w_qn + gl.minimum(gi, GQ - 1)[:, None] * GROUP + ci[None, :]),
        gl.load(ops.w_kvn + gl.maximum(gi - GQ, 0)[:, None] * GROUP + ci[None, :]),
    ).to(gl.float32)
    loc = gl.load(ops.locs + row).to(gl.int64)
    lanes = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
    mb.poll_waves("dqaflag", gl.minimum(lanes, NT - 1), seam.spin_waves(lanes, NT))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    RP: gl.constexpr = triton.next_power_of_2(R)
    rq = _row_rstd(ops.ss, R, NT, 0, QL // SPAN, QL, EPS)
    rk = _row_rstd(ops.ss, R, NT, QL // SPAN, KL // SPAN, KL, EPS)
    r_q = gl.sum(gl.where(gl.arange(0, RP, rq.type.layout) == row, rq, 0.0), axis=0)
    r_kv = gl.sum(gl.where(gl.arange(0, RP, rk.type.layout) == row, rk, 0.0), axis=0)
    cols = gi[:, None] * GROUP + ci[None, :]
    x = cdna4.buffer_load(ops.qkv, row * N + cols, cache=".cv").to(gl.float32)
    y = x * gl.where(is_q, r_q, r_kv) * w
    yb = y.to(gl.bfloat16)
    # The normed q latent and its codes (the quantizer's reciprocal form on
    # the rounded rows), as dqb computes them.
    gl.store(ops.qn + row * QL + cols, yb, mask=is_q)
    yr = yb.to(gl.float32)
    scale = gl.maximum(gl.max(gl.abs(yr), axis=1), AMAX_EPS) / FP8_MAX
    inverse = 1.0 / scale
    codes = gl.minimum(gl.maximum(yr * inverse[:, None], -FP8_MAX), FP8_MAX)
    gl.store(ops.qn_codes + row * QL + cols, codes.to(gl.float8e4nv), mask=is_q)
    gl.store(ops.qn_scales + row * GQ + gi, scale, mask=gi < GQ)
    # The kv latent into the cache, cast from its BF16 rounding (the
    # prologue's store converts its BF16 rows). Cache offsets in int64:
    # locations follow the pool.
    at = (loc // PAGE) * sc[KV_STRIDE_P] + (loc % PAGE) * sc[KV_STRIDE_T]
    gl.store(
        ops.kv_cache + at + (cols - QL),
        yb.to(gl.float8e4nv),
        mask=(gi >= GQ)[:, None],
    )
    mb.stamp(STAGE, trace.END)


# --- BF16 projections (the decode GEMV's tile) -----------------------------


@gluon.jit
def _bf16_rows(x_ptr, stride_x, R: gl.constexpr, K: gl.constexpr, BK: gl.constexpr):
    """Every K iteration of rows ``< R`` of ``x_ptr`` (BF16, ``stride_x``
    elements a row) as ``[K slice, rows, BK]``, every element loaded once
    past the caches: slice ``s`` of iteration ``it`` is ``s BK + it 4 BK``
    (the regular tile's split)."""
    NW: gl.constexpr = gl.num_warps()
    RP: gl.constexpr = triton.next_power_of_2(R)
    KITER: gl.constexpr = KS * BK
    ITERS: gl.constexpr = (K + KITER - 1) // KITER
    xl: gl.constexpr = gl.BlockedLayout(
        [1, 1, 8], [1, 4, 16], [KS, NW // KS, 1], [2, 1, 0]
    )
    xs_ = gl.arange(0, KS, gl.SliceLayout(1, gl.SliceLayout(2, xl)))
    xm = gl.arange(0, RP, gl.SliceLayout(0, gl.SliceLayout(2, xl)))
    xk = gl.arange(0, BK, gl.SliceLayout(0, gl.SliceLayout(1, xl)))
    k = (xs_ * BK)[:, None, None] + xk[None, None, :]
    offs = (xm * stride_x)[None, :, None] + k
    live = (xm < R)[None, :, None]
    xv = ()
    for it in gl.static_range(ITERS):
        xv += (
            cdna4.buffer_load(
                x_ptr,
                offs + it * KITER,
                mask=live & (k + it * KITER < K),
                other=0.0,
                cache=".cv",
            ),
        )
    return xv


@gluon.jit
def _stage_bf16(xv, R: gl.constexpr, K: gl.constexpr, BK: gl.constexpr):
    """``_bf16_rows``' iterations into LDS, a ``[KS, BLOCK_M, BK]`` buffer
    each (rows past ``R`` unwritten: they reach only outputs never
    stored), for a task that reads them more than once."""
    RP: gl.constexpr = triton.next_power_of_2(R)
    KITER: gl.constexpr = KS * BK
    ITERS: gl.constexpr = (K + KITER - 1) // KITER
    sl: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BK, 8]], [KS, BLOCK_M, BK], [2, 1, 0]
    )
    bufs = ()
    for it in gl.static_range(ITERS):
        buf = gl.allocate_shared_memory(gl.bfloat16, [KS, BLOCK_M, BK], sl)
        buf.slice(0, RP, 1).store(xv[it])
        bufs += (buf,)
    gl.barrier()
    return bufs


@gluon.jit
def _gemv_pair(bufs, ws, K: gl.constexpr, BK: gl.constexpr):
    """A task's two 16-column tiles from the staged rows ``bufs`` and the
    weights ``ws`` (:func:`_tile_weights`): ``[BLOCK_M, 32]`` FP32, the four
    K slices summed in the regular tile's reduction."""
    NW: gl.constexpr = gl.num_warps()
    KITER: gl.constexpr = KS * BK
    ITERS: gl.constexpr = (K + KITER - 1) // KITER
    mfma: gl.constexpr = _split_n_mfma(NW)
    a_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    b_l: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    acc = gl.zeros((KS, BLOCK_M, SPAN), gl.float32, mfma)
    for it in gl.static_range(ITERS):
        a = bufs[it].load(a_l)
        acc = cdna4.mfma(a, gl.convert_layout(ws[it], b_l), acc)
    return gl.sum(acc, axis=0)


@gluon.jit
def _gemv_pair_stream(xv, ws, R: gl.constexpr, K: gl.constexpr, BK: gl.constexpr):
    """:func:`_gemv_pair` for a task that reads its rows once: they pass
    through two LDS buffers an iteration at a time."""
    NW: gl.constexpr = gl.num_warps()
    RP: gl.constexpr = triton.next_power_of_2(R)
    KITER: gl.constexpr = KS * BK
    ITERS: gl.constexpr = (K + KITER - 1) // KITER
    mfma: gl.constexpr = _split_n_mfma(NW)
    a_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    b_l: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    sl: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BK, 8]], [KS, BLOCK_M, BK], [2, 1, 0]
    )
    # Two buffers: an iteration writes one while the other's readers finish.
    buf0 = gl.allocate_shared_memory(gl.bfloat16, [KS, BLOCK_M, BK], sl)
    buf1 = gl.allocate_shared_memory(gl.bfloat16, [KS, BLOCK_M, BK], sl)
    acc = gl.zeros((KS, BLOCK_M, SPAN), gl.float32, mfma)
    for it in gl.static_range(ITERS):
        if it % 2 == 0:
            buf0.slice(0, RP, 1).store(xv[it])
            gl.barrier()
            a = buf0.load(a_l)
        else:
            buf1.slice(0, RP, 1).store(xv[it])
            gl.barrier()
            a = buf1.load(a_l)
        acc = cdna4.mfma(a, gl.convert_layout(ws[it], b_l), acc)
    return gl.sum(acc, axis=0)


@gluon.jit
def dik_stage(mb, task, ops, x_ptr, H: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of dik: columns ``[32 task, 32 task + 32)`` of the
    indexer's key, head weights and pool gate (``wk | weights_proj``, then
    the gate) of ent2's BF16 rows ``x_ptr``."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    DD: gl.constexpr = schedule.dims(mb.plan).dsa
    KW: gl.constexpr = DD.index_dim + DD.index_heads
    KT: gl.constexpr = KW // SPAN  # the tasks of wk | weights_proj
    NW: gl.constexpr = gl.num_warps()
    BK: gl.constexpr = _block_k(H)
    if task < KT:
        ws = _tile_weights(ops.w_ik, task, KW, H, BK)
    else:
        ws = _tile_weights(ops.w_ig, task - KT, DD.index_dim, H, BK)
    lanes = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
    mb.poll_waves("axflag", gl.minimum(lanes, R - 1), seam.spin_waves(lanes, R))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    out = _gemv_pair_stream(_bf16_rows(x_ptr, H, R, H, BK), ws, R, H, BK)
    _store_cols(out, ops.ikg, DD.ik_width, task, DD.ik_width, R)
    mb.raise_flag("dikflag", task)
    mb.stamp(STAGE, trace.END)


# --- 128-point Hadamard transforms ------------------------------------------


@gluon.jit
def _butterfly(x, GROUPS: gl.constexpr, STRIDE: gl.constexpr):
    """One butterfly stage of ``[rows, 128]`` FP32 ``x``: in each of the
    ``GROUPS`` groups, element ``i`` and ``i + STRIDE`` become their sum and
    difference."""
    NW: gl.constexpr = gl.num_warps()
    ROWS: gl.constexpr = x.shape[0]
    y = x.reshape((ROWS, GROUPS, 2, STRIDE)).permute((0, 1, 3, 2))
    pl: gl.constexpr = gl.BlockedLayout(
        [1, 1, 1, 2], [1, GROUPS, STRIDE, 1], [NW, 1, 1, 1], [3, 2, 1, 0]
    )
    a, b = gl.split(gl.convert_layout(y, pl))
    return gl.join(a + b, a - b).permute((0, 1, 3, 2)).reshape((ROWS, 128))


@gluon.jit
def _hadamard_query(x):
    """``gluon_hadamard_transform_128_gfx950``'s stage order (unscaled)."""
    x = _butterfly(x, 8, 8)
    x = _butterfly(x, 16, 4)
    x = _butterfly(x, 32, 2)
    x = _butterfly(x, 64, 1)
    x = _butterfly(x, 4, 16)
    x = _butterfly(x, 2, 32)
    return _butterfly(x, 1, 64)


@gluon.jit
def _hadamard_pool(x):
    """``_kpool_hadamard_128``'s stage order and scale."""
    x = _butterfly(x, 64, 1)
    x = _butterfly(x, 32, 2)
    x = _butterfly(x, 16, 4)
    x = _butterfly(x, 8, 8)
    x = _butterfly(x, 4, 16)
    x = _butterfly(x, 2, 32)
    x = _butterfly(x, 1, 64)
    return x * 0.08838834764831845


@gluon.jit
def diq_stage(mb, task, ops, EPS: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of diq: the q latent's RMSNorm (dqb's arithmetic, as the
    GEMV's BF16 input), then ``DIQ_PAIRS`` tile pairs (``32 DIQ_PAIRS``
    columns from ``32 DIQ_PAIRS task``) of the indexer query, rounded to
    BF16."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    DD: gl.constexpr = schedule.dims(mb.plan).dsa
    K: gl.constexpr = DD.q_lora
    N: gl.constexpr = DD.index_heads * DD.index_dim
    QW: gl.constexpr = DD.qkv_width
    NT: gl.constexpr = QW // SPAN
    NW: gl.constexpr = gl.num_warps()
    BK: gl.constexpr = _block_k(K)
    KITER: gl.constexpr = KS * BK
    ITERS: gl.constexpr = K // KITER
    gl.static_assert(ITERS * KITER == K, "whole K iterations")
    ws = ()
    for p in gl.static_range(DIQ_PAIRS):
        ws += (_tile_weights(ops.w_iq, task * DIQ_PAIRS + p, N, K, BK),)
    xl: gl.constexpr = gl.BlockedLayout(
        [1, 1, 8], [1, 4, 16], [KS, NW // KS, 1], [2, 1, 0]
    )
    xs_ = gl.arange(0, KS, gl.SliceLayout(1, gl.SliceLayout(2, xl)))
    xm = gl.arange(0, RP, gl.SliceLayout(0, gl.SliceLayout(2, xl)))
    xk = gl.arange(0, BK, gl.SliceLayout(0, gl.SliceLayout(1, xl)))
    lanes = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
    mb.poll_waves("dqaflag", gl.minimum(lanes, NT - 1), seam.spin_waves(lanes, NT))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    # Every load first (as dqb).
    live = (xm < R)[None, :, None]
    xr = ()
    for it in gl.static_range(ITERS):
        cols = (xs_ * BK + it * KITER)[:, None, None] + xk[None, None, :]
        xr += (
            cdna4.buffer_load(
                ops.qkv,
                (xm * QW)[None, :, None] + cols,
                mask=live,
                other=0.0,
                cache=".cv",
            ),
        )
    rstd = _row_rstd(ops.ss, R, NT, 0, K // SPAN, K, EPS)
    rstd = gl.convert_layout(rstd, gl.SliceLayout(0, gl.SliceLayout(2, xl)))
    xv = ()
    for it in gl.static_range(ITERS):
        cols = (xs_ * BK + it * KITER)[:, None, None] + xk[None, None, :]
        w = gl.load(ops.w_qn + cols).to(gl.float32)
        xv += ((xr[it].to(gl.float32) * rstd[None, :, None] * w).to(gl.bfloat16),)
    bufs = _stage_bf16(xv, R, K, BK)
    mb.stamp(STAGE, trace.COMPUTED)
    for p in gl.static_range(DIQ_PAIRS):
        out = _gemv_pair(bufs, ws[p], K, BK)
        _store_cols(out, ops.iqr, N, task * DIQ_PAIRS + p, N, R)
    mb.raise_flag("diqflag", task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def dih_stage(mb, head, ops, STAGE: gl.constexpr):
    """Indexer head ``head``'s dih task: its 128 query columns (diq's BF16
    rows) through the Hadamard transform times ``128^-0.5``, rounded to
    BF16."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    DD: gl.constexpr = schedule.dims(mb.plan).dsa
    D: gl.constexpr = DD.index_dim
    N: gl.constexpr = DD.index_heads * D
    HT: gl.constexpr = D // (SPAN * DIQ_PAIRS)  # diq tasks of a head
    NW: gl.constexpr = gl.num_warps()
    lanes = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
    mb.poll_waves(
        "diqflag", head * HT + gl.minimum(lanes, HT - 1), seam.spin_waves(lanes, HT)
    )
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    rl: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [NW, 1], [1, 0])
    rr = gl.arange(0, RP, gl.SliceLayout(1, rl))
    cc = gl.arange(0, D, gl.SliceLayout(0, rl))
    offs = (gl.minimum(rr, R - 1) * N + head * D)[:, None] + cc[None, :]
    x = cdna4.buffer_load(ops.iqr, offs, cache=".cv").to(gl.float32)
    # The regular transform's scale: 128 ** -0.5 as a compile-time float.
    y = gl.convert_layout(_hadamard_query(x) * 0.08838834764831845, rl)
    gl.store(ops.iq + offs, y.to(gl.bfloat16), mask=(rr < R)[:, None])
    mb.stamp(STAGE, trace.END)


# --- The KPool append ---------------------------------------------------------


@gluon.jit
def dap_stage(mb, req, ops, sc, STAGE: gl.constexpr):
    """Request ``req``'s dap task: its tokens' keys normed (k_norm's
    LayerNorm in FP32, rounded to BF16), every token's key and gate into the
    tail ring, and each pool its tokens complete compressed into the index
    plane (``_kpool_decode_append_kernel``'s arithmetic and validity
    rules). A pool's earlier tokens load from the ring before the task's
    poll (an earlier step wrote them); this step's come from LDS."""
    mb.stamp(STAGE, trace.START)
    DD: gl.constexpr = schedule.dims(mb.plan).dsa
    T: gl.constexpr = DD.tokens
    TP: gl.constexpr = triton.next_power_of_2(T)
    D: gl.constexpr = DD.index_dim
    W: gl.constexpr = DD.ik_width
    LN_EPS: gl.constexpr = DD.index_eps
    POOL: gl.constexpr = DD.kpool
    TAIL = sc[TAIL_SIZE]
    IR: gl.constexpr = DD.index_rows
    KT: gl.constexpr = (2 * D + DD.index_heads) // SPAN
    MAXP: gl.constexpr = (T + POOL - 1) // POOL  # pools a step completes at most
    NW: gl.constexpr = gl.num_warps()
    rl: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [NW, 1], [1, 0])
    cc = gl.arange(0, D, gl.SliceLayout(0, rl))
    one = gl.arange(0, 1, gl.SliceLayout(1, rl))
    ln_w = gl.load(ops.ln_w + cc)
    ln_b = gl.load(ops.ln_b + cc)
    first_before = gl.load(ops.seq_lens + req).to(gl.int64) - T
    slot = gl.load(ops.slots + req).to(gl.int64)
    valid = (slot > 0) & (slot < sc[TAIL_REQS])
    slot = gl.where(valid, slot, 0)
    active = (first_before >= 0) & valid
    tail_base = slot * sc[TAIL_REQ]
    fb = gl.maximum(first_before, 0)
    b0 = fb + (POOL - 1 - fb % POOL) % POOL  # the first pool's last position
    # The pools' earlier tokens from the ring, and their index pages.
    olds = ()
    pages = ()
    for j in gl.static_range(MAXP):
        end_j = b0 + j * POOL
        full = active & (end_j <= fb + T - 1)
        for k in gl.static_range(POOL):
            p = end_j - (POOL - 1) + k
            at = tail_base + (p % TAIL) * sc[TAIL_SLOT]
            old = full & (p < first_before)
            olds += (
                (
                    gl.load(ops.tail_k + at + one[:, None] * 0 + cc[None, :], mask=old),
                    gl.load(ops.tail_g + at + one[:, None] * 0 + cc[None, :], mask=old),
                ),
            )
        col = (end_j // POOL) // IR
        page = gl.load(
            ops.table + req * sc[TABLE_REQ] + gl.minimum(col, sc[TABLE_COLS] - 1),
            mask=full,
            other=0,
        ).to(gl.int64)
        pages += (page,)
    lanes = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
    mb.poll_waves("dikflag", gl.minimum(lanes, KT - 1), seam.spin_waves(lanes, KT))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    # Every token's normed key and gate into its ring slot (later steps read
    # them) and into LDS, a row each.
    sl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    k_lds = gl.allocate_shared_memory(gl.bfloat16, [TP, 1, D], sl)
    g_lds = gl.allocate_shared_memory(gl.bfloat16, [TP, 1, D], sl)
    for t in gl.static_range(T):
        row = (req * T + t) * W
        key = cdna4.buffer_load(
            ops.ikg, row + one[:, None] * 0 + cc[None, :], cache=".cv"
        ).to(gl.float32)
        gate = cdna4.buffer_load(
            ops.ikg,
            row + D + DD.index_heads + one[:, None] * 0 + cc[None, :],
            cache=".cv",
        )
        mean = gl.sum(key, axis=1) / D
        centered = key - mean[:, None]
        var = gl.sum(centered * centered, axis=1) / D
        k_new = (
            centered * gl.rsqrt(var + LN_EPS)[:, None] * ln_w[None, :] + ln_b[None, :]
        ).to(gl.bfloat16)
        at = tail_base + (gl.maximum(first_before + t, 0) % TAIL) * sc[TAIL_SLOT]
        gl.store(ops.tail_k + at + one[:, None] * 0 + cc[None, :], k_new, mask=active)
        gl.store(ops.tail_g + at + one[:, None] * 0 + cc[None, :], gate, mask=active)
        k_lds.index(t).store(k_new)
        g_lds.index(t).store(gate)
    gl.barrier()
    for j in gl.static_range(MAXP):
        end_j = b0 + j * POOL
        full = active & (end_j <= fb + T - 1)
        mx = gl.full((1, D), float("-inf"), gl.float32, rl)
        gs = ()
        ks = ()
        for k in gl.static_range(POOL):
            p = end_j - (POOL - 1) + k
            t = gl.minimum(gl.maximum(p - first_before, 0), TP - 1).to(gl.int32)
            new = p >= first_before
            kv = gl.where(new, k_lds.index(t).load(rl), olds[j * POOL + k][0])
            g = gl.where(new, g_lds.index(t).load(rl), olds[j * POOL + k][1])
            g = g.to(gl.float32) + gl.load(ops.ape + k * D + cc)[None, :]
            mx = gl.maximum(mx, g)
            gs += (g,)
            ks += (kv.to(gl.float32),)
        acc = gl.zeros((1, D), gl.float32, rl)
        den = gl.zeros((1, D), gl.float32, rl)
        for k in gl.static_range(POOL):
            prob = gl.exp(gs[k] - mx)
            den += prob
            acc += ks[k] * prob
        x = (acc / den).to(gl.bfloat16).to(gl.float32)
        x = gl.convert_layout(_hadamard_pool(x).to(gl.bfloat16).to(gl.float32), rl)
        amax = gl.maximum(gl.max(gl.abs(x), axis=1), 1e-4)
        scale = amax / FP8_MAX
        codes = gl.minimum(gl.maximum(x / scale[:, None], -FP8_MAX), FP8_MAX)
        pool = end_j // POOL
        page = pages[j]
        ok = (
            full
            & ((pool // IR) < sc[TABLE_COLS])
            & (page > 0)
            & (page < sc[INDEX_PAGES])
        )
        page = gl.where(ok, page, 0)
        prow = pool % IR
        gl.store(
            ops.index_k
            + page * sc[INDEX_PAGE]
            + prow * sc[INDEX_ROW]
            + one[:, None] * 0
            + cc[None, :],
            codes.to(gl.float8e4nv),
            mask=ok,
        )
        gl.store(
            ops.index_s + page * sc[SCALE_PAGE] + prow * sc[SCALE_ROW] + one,
            scale,
            mask=ok,
        )
    mb.stamp(STAGE, trace.END)


# --- The absorbed query -------------------------------------------------------


@gluon.jit
def dabs_stage(mb, task, ops, STAGE: gl.constexpr):
    """Task ``task`` of dabs: 32 latent columns ``[32 j, 32 j + 32)`` of
    head ``h`` (``task = h x kv_lora / 32 + j``): the head's ``q_nope``
    (dqb's columns) times ``w_kc[h]``, rounded to BF16, as E4M3."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    DD: gl.constexpr = schedule.dims(mb.plan).dsa
    L: gl.constexpr = DD.kv_lora
    K: gl.constexpr = DD.nope
    QW: gl.constexpr = DD.q_width
    J: gl.constexpr = L // SPAN
    NW: gl.constexpr = gl.num_warps()
    BK: gl.constexpr = _block_k(K)
    head = task // J
    j = task % J
    ws = _tile_weights(ops.w_kc + head * (L * K), j, L, K, BK)
    # The dqb tasks of the head's q_nope columns.
    QT: gl.constexpr = K // (SPAN * DQB_PAIRS)
    lanes = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
    mb.poll_waves(
        "dqbflag", head * QT + gl.minimum(lanes, QT - 1), seam.spin_waves(lanes, QT)
    )
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    xbuf = _stage_bf16(_bf16_rows(ops.q + head * K, QW, R, K, BK), R, K, BK)
    out = _gemv_pair(xbuf, ws, K, BK)
    ol: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [1, NW], [1, 0])
    out = gl.convert_layout(out, ol)
    om = gl.arange(0, BLOCK_M, gl.SliceLayout(1, ol))
    on = j * SPAN + gl.arange(0, SPAN, gl.SliceLayout(0, ol))
    gl.store(
        ops.qf8 + (om * (DD.heads * L) + head * L)[:, None] + on[None, :],
        out.to(gl.bfloat16).to(gl.float8e4nv),
        mask=(om < R)[:, None],
    )
    mb.stamp(STAGE, trace.END)


__all__ = [
    "STAGES",
    "CacheScalars",
    "DsaDims",
    "DsaOps",
    "cache_scalars",
    "check",
    "placeholders",
    "regions",
    "stages",
    "tasks",
]
