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

"""The dense MLP of a GLM-5.3-Flash dense layer (0-2) in its FFN launch, in
place of the router and the experts: TokenSpeed's gfx950 dense path
(``GatedMLP`` over block-FP8 ``gate_up_proj`` and ``down_proj``) bit for
bit, from the FFN entry's group-128 E4M3 codes (``entry.py``, the reciprocal
form the regular pre-mapping and the decode GEMM's prologue share) to this
rank's partial of the FFN output.

* dup, ``2 inter / span`` tasks: ``span / 2`` intermediate columns of the
  SwiGLU input. A task's tile interleaves the gate and up rows of its
  columns, so each gate column sits next to its up column, and runs
  ``gluon_mm_fp8_blockscale_decode_gfx950``'s tile at the plan's rows: the
  regular GEMM's K split (``up_split`` waves split K, wave ``w`` takes the
  128-wide group ``up_split i + w`` of step ``i``, one scaled E4M3 MFMA a
  group, the activation and block scales applied after it, the partials
  summed at the end; the other waves take more columns). Each output rounds
  to BF16 as the GEMM's does; then ``_silu_and_mul_kernel``'s SwiGLU
  (``min(gate, 10)``, ``clamp(up, -10, 10)``, ``gate * sigmoid(gate) *
  up``, rounded to BF16) into the intermediate workspace, written through,
  under the task's flag.
* ddn, ``H / (2 span)`` tasks: once every dup flag is up, the intermediate
  rows' group-128 codes (the reciprocal form that
  ``silu_and_mul_quantize_fp8_group128`` and the decode GEMM's prologue
  share), then two 32-column tiles of ``down_proj`` (the GEMM's tile at its
  K split), rounded to BF16: this rank's partial of the FFN output, which
  the join folds as it folds a MoE layer's (``seam.py``): up to
  ``PAIR_ROWS`` rows as tagged pairs into every rank's ``mpart``, past them
  as zero-sentinel words into every rank's ``mpz``, as the combine stores a
  MoE layer's.

The regular GEMM's tile depends on the rows and on whether it quantizes the
BF16 rows itself (below the rows whose producers quantize them, where it
prefers to); :func:`dense_dims` reads both and the plan carries the K
splits (:class:`DenseDims`).
"""

from __future__ import annotations

from dataclasses import dataclass

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm53_flash import dims, seam
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm53_flash.dsa import (
    AMAX_EPS,
    BLOCK_M,
    FP8_MAX,
    GROUP,
    TILE_N,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

LIMIT = gl.constexpr(dims.SWIGLU_LIMIT)
# Tiles of a ddn task: two join tasks' 32 columns each.
DDN_PAIRS = gl.constexpr(2)
# The regular decode GEMM's K splits the stages reproduce.
SPLITS = (2, 4, 8)
FLAG_SLOTS = 256  # dup flags a launch (at most a task a CTA)
MAX_ROWS = 16  # the tiles' MFMA rows
WAVES = 8  # a launch's waves a CTA (layer.NUM_WARPS)


def span(split: int, waves: int = WAVES) -> int:
    """Output columns of a task's tile when ``split`` of the ``waves`` waves
    split K: 16 a group of ``split`` waves, and two 16-column MFMA tiles a
    wave when every wave splits K (the regular tile's 32 columns)."""
    return int(TILE_N) * max(waves // split, 2)


@gluon.constexpr_function
def _span(num_warps, split):
    # span() in a kernel (a constexpr function references no Python helper).
    return 16 * max(int(num_warps) // int(split), 2)


@dataclass(frozen=True)
class DenseDims:
    """The dense MLP a dense layer's launch runs (one rank's share) at the
    plan's rows, part of the plan (:func:`dense_dims`).

    Args:
        inter: Intermediate columns a rank holds (gate's, and up's).
        up_split: Waves that split K in the regular decode GEMM's
            ``gate_up_proj`` tile at the plan's rows.
        down_split: The same for ``down_proj``.
    """

    inter: int
    up_split: int
    down_split: int

    def __post_init__(self) -> None:
        if self.up_split not in SPLITS or self.down_split not in SPLITS:
            raise ValueError(f"unsupported K splits {self}")
        if self.inter % 128 or (2 * self.inter) % span(self.up_split):
            raise ValueError(f"unsupported dense MLP geometry {self}")
        # A ddn tile is a join task's columns.
        if span(self.down_split) != int(seam.COLUMNS):
            raise ValueError(f"a down tile of {self} is not a join task's columns")


def dense_dims(
    hidden: int, inter: int, rows: int, fp8_rows: tuple[int, ...]
) -> DenseDims:
    """The plan's :class:`DenseDims` at ``rows`` token rows: the K splits of
    the regular path's FP8 decode GEMM for ``gate_up_proj`` ``[2 inter,
    hidden]`` and ``down_proj`` ``[hidden, inter]``. At ``fp8_rows`` the
    regular path's producers quantize the GEMMs' inputs; at the other rows
    the GEMM takes the BF16 rows where it prefers to quantize them itself
    (its own tile), else the caller's codes.

    Raises:
        ValueError: The regular path runs either projection on another GEMM
            or with a tile the stages do not reproduce.
    """
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.blockscale_decode import (
        _choose_config,
        gluon_mm_fp8_blockscale_decode_quantizes_gfx950,
        prefers_gluon_mm_fp8_blockscale_decode_gfx950,
    )

    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"a dense launch serves 1 to {MAX_ROWS} rows, got {rows}")
    splits = []
    for n, k in ((2 * inter, hidden), (hidden, inter)):
        # The weight offsets are 32-bit.
        if n * k >= 1 << 31 or not prefers_gluon_mm_fp8_blockscale_decode_gfx950(
            rows, n, k
        ):
            raise ValueError(f"the regular path runs [{n}, {k}] on another GEMM")
        quantize = rows not in fp8_rows and (
            gluon_mm_fp8_blockscale_decode_quantizes_gfx950(rows, n, k)
        )
        config = _choose_config(rows, n, k, quantize)
        block_m, _, warps, warps_n, _, split_k = config
        if (block_m, warps_n, split_k) != (16, 1, 1) or warps not in SPLITS:
            raise ValueError(
                f"the regular GEMM runs [{n}, {k}] at {rows} rows with "
                f"another tile {config}"
            )
        splits.append(warps)
    return DenseDims(inter, *splits)


def tasks(hidden: int, dd: DenseDims) -> dict[str, int]:
    """Tasks of the dense stages."""
    return {
        "dup": 2 * dd.inter // span(dd.up_split),
        "ddn": hidden // (int(seam.COLUMNS) * int(DDN_PAIRS)),
    }


def check(hidden: int, dd: DenseDims, rows: int, grid: int) -> None:
    """Raise unless the dense stages serve ``rows`` rows and fit a launch."""
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"a dense launch serves 1 to {MAX_ROWS} rows, got {rows}")
    if hidden % (int(seam.COLUMNS) * int(DDN_PAIRS)):
        raise ValueError(f"hidden {hidden} is not whole ddn tasks")
    for name, count in tasks(hidden, dd).items():
        if count > min(grid, FLAG_SLOTS):
            raise ValueError(f"{name}: {count} tasks exceed the launch")


def regions() -> tuple[tuple[str, int], ...]:
    return (("dupflag", FLAG_SLOTS),)  # row 0: a flag a dup task


STAGES = ("dup", "ddn")


def stages(
    bases: dict[str, int], rows: int, hidden: int, dd: DenseDims
) -> tuple[Stage, ...]:
    """dup and ddn. ddn's chain (dupflag, xflag, the entry's sp) reaches the
    seam's peer regions, so it may store into every rank's ``mpz``."""
    dup, ddn = placement(bases, STAGES)
    n = tasks(hidden, dd)
    partials = ("mpart",) if rows <= int(seam.PAIR_ROWS) else ("mpz",)
    return (
        Stage("dup", n["dup"], dup, reads=("xflag",), writes=("dupflag",)),
        Stage("ddn", n["ddn"], ddn, reads=("dupflag",), writes=partials),
    )


@aggregate
class DenseOps:
    """The dense MLP's weights and workspace (global memory)."""

    w13: gl.tensor  # E4M3 [2 inter, H] gate_up_proj: the gate rows, then up's
    s13: gl.tensor  # FP32 [2 inter / 128, H / 128] its block scales
    w2: gl.tensor  # E4M3 [H, inter] down_proj
    s2: gl.tensor  # FP32 [H / 128, inter / 128] its block scales
    act: gl.tensor  # BF16 [R, inter] workspace: the SwiGLU rows (dup's)


@gluon.constexpr_function
def _mfma(num_warps, split):
    # ``split`` waves split K (the batch dimension, as the regular tile's
    # waves), the others split the task's columns.
    return gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 128],
        transposed=True,
        warps_per_cta=[split, 1, num_warps // split],
    )


@gluon.constexpr_function
def _codes_layout(num_warps, split):
    # [K slice, rows, 128] of a step: each lane moves 16 bytes of one row,
    # the lanes span a group's 128 columns and then rows.
    return gl.BlockedLayout(
        [1, 1, 16], [1, 8, 8], [split, num_warps // split, 1], [2, 1, 0]
    )


@gluon.jit
def _weight_rows(first, n, GATED: gl.constexpr, INTER: gl.constexpr):
    """The weight rows of a tile's columns ``n``: ``first + n``; a gated tile
    (dup's) interleaves gate row ``first + n // 2`` (even ``n``) with its up
    row ``INTER + first + n // 2`` (odd ``n``)."""
    if GATED:
        return (n % 2) * INTER + first + n // 2
    else:
        return first + n


@gluon.jit
def _weights(
    w_ptr,
    s_ptr,
    first,
    K: gl.constexpr,
    SPLIT: gl.constexpr,
    GATED: gl.constexpr,
    INTER: gl.constexpr,
):
    """Every step's weight codes and block scales of a tile's columns
    (:func:`_weight_rows`): step ``i``'s K slice ``w`` is group ``SPLIT i +
    w``. Each column carries its row's block scale."""
    NW: gl.constexpr = gl.num_warps()
    SPAN: gl.constexpr = _span(NW, SPLIT)
    STEPS: gl.constexpr = K // (SPLIT * GROUP)
    gl.static_assert(STEPS * SPLIT * GROUP == K, "K is whole steps")
    mfma: gl.constexpr = _mfma(NW, SPLIT)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mfma, 32)
    bs_l: gl.constexpr = gl.SliceLayout(1, mfma)
    w_b = gl.arange(0, SPLIT, gl.SliceLayout(1, gl.SliceLayout(2, dot_b)))
    k_b = gl.arange(0, GROUP, gl.SliceLayout(0, gl.SliceLayout(2, dot_b)))
    n_b = gl.arange(0, SPAN, gl.SliceLayout(0, gl.SliceLayout(1, dot_b)))
    rows = _weight_rows(first, n_b, GATED, INTER)
    offs = rows[None, None, :] * K + (w_b * GROUP)[:, None, None] + k_b[None, :, None]
    offs = gl.max_contiguous(gl.multiple_of(offs, [1, 16, 1]), [1, 16, 1])
    GROUPS: gl.constexpr = K // GROUP
    w_s = gl.arange(0, SPLIT, gl.SliceLayout(1, bs_l))
    n_s = gl.arange(0, SPAN, gl.SliceLayout(0, bs_l))
    blocks = _weight_rows(first, n_s, GATED, INTER) // GROUP
    s_offs = (blocks * GROUPS)[None, :] + w_s[:, None]
    ws = ()
    for i in gl.static_range(STEPS):
        ws += (
            (
                cdna4.buffer_load(w_ptr + i * (SPLIT * GROUP), offs, cache=".cg"),
                cdna4.buffer_load(s_ptr + i * SPLIT, s_offs, cache=".cg"),
            ),
        )
    return ws


@gluon.jit
def _stage(loads, R: gl.constexpr, K: gl.constexpr, SPLIT: gl.constexpr):
    """Every step's E4M3 codes ``[SPLIT, RP, 128]`` and scales ``[SPLIT,
    RP]`` (``loads``) into LDS, for the tiles of a task."""
    RP: gl.constexpr = triton.next_power_of_2(R)
    STEPS: gl.constexpr = K // (SPLIT * GROUP)
    smem_a = gl.allocate_shared_memory(
        gl.float8e4nv,
        [STEPS, SPLIT, BLOCK_M, GROUP],
        gl.SwizzledSharedLayout(1, 1, 1, order=[2, 1, 0]),
    )
    smem_s = gl.allocate_shared_memory(
        gl.float32,
        [STEPS, SPLIT, BLOCK_M],
        gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]),
    )
    # Rows [RP, BLOCK_M) stay unwritten: an output row depends only on its
    # own A row, and the stores drop rows past R.
    for i in gl.static_range(STEPS):
        smem_a.index(i).slice(0, RP, dim=1).store(loads[i][0])
        smem_s.index(i).slice(0, RP, dim=1).store(loads[i][1])
    gl.barrier()
    return smem_a, smem_s


@gluon.jit
def _mma(staged, ws, K: gl.constexpr, SPLIT: gl.constexpr):
    """A tile's ``[BLOCK_M, span]`` FP32 output: every step's scaled E4M3
    MFMA of the staged rows and the weights ``ws``, the activation scale
    then the block scale applied, the ``SPLIT`` K slices summed in the
    regular tile's reduction."""
    NW: gl.constexpr = gl.num_warps()
    SPAN: gl.constexpr = _span(NW, SPLIT)
    STEPS: gl.constexpr = K // (SPLIT * GROUP)
    mfma: gl.constexpr = _mfma(NW, SPLIT)
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mfma, 32)
    as_l: gl.constexpr = gl.SliceLayout(2, mfma)
    smem_a, smem_s = staged
    acc = gl.zeros((SPLIT, BLOCK_M, SPAN), gl.float32, mfma)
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
            gl.zeros((SPLIT, BLOCK_M, SPAN), gl.float32, mfma),
        )
        acc = gl.fma(partial * a_s[:, :, None], ws[i][1][:, None, :], acc)
    return gl.sum(acc, axis=0)


@gluon.jit
def _pairs(out, SPAN: gl.constexpr):
    """A tile's ``[BLOCK_M, SPAN]`` output rounded to BF16, as its even and
    odd columns ``[BLOCK_M, SPAN / 2]`` (FP32 of the BF16 values)."""
    NW: gl.constexpr = gl.num_warps()
    cl: gl.constexpr = gl.BlockedLayout([1, 2], [4, 16], [NW, 1], [1, 0])
    pl: gl.constexpr = gl.BlockedLayout([1, 1, 2], [4, 16, 1], [NW, 1, 1], [2, 1, 0])
    v = gl.convert_layout(out, cl).to(gl.bfloat16).to(gl.float32)
    v = gl.convert_layout(gl.reshape(v, [BLOCK_M, SPAN // 2, 2]), pl)
    return gl.split(v)


@gluon.jit
def dup_stage(
    mb, task, ops, codes_ptr, scales_ptr, H: gl.constexpr, STAGE: gl.constexpr
):
    """Task ``task`` of dup: intermediate columns ``[span / 2 task, span / 2
    (task + 1))`` of the SwiGLU rows from the entry's codes ``codes_ptr``
    (E4M3 ``[R, H]``) and scales ``scales_ptr`` (FP32 ``[R, H / 128]``).
    Every step's weights issue before the input's poll."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    DD: gl.constexpr = schedule.dims(mb.plan).dense
    I: gl.constexpr = DD.inter
    S: gl.constexpr = DD.up_split
    NW: gl.constexpr = gl.num_warps()
    SPAN: gl.constexpr = _span(NW, S)
    HALF: gl.constexpr = SPAN // 2
    ws = _weights(ops.w13, ops.s13, task * HALF, H, S, True, I)
    RP: gl.constexpr = triton.next_power_of_2(R)
    cl: gl.constexpr = _codes_layout(NW, S)
    g = gl.arange(0, S, gl.SliceLayout(1, gl.SliceLayout(2, cl)))
    r = gl.arange(0, RP, gl.SliceLayout(0, gl.SliceLayout(2, cl)))
    c = gl.arange(0, GROUP, gl.SliceLayout(0, gl.SliceLayout(1, cl)))
    lanes = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
    mb.poll_waves("xflag", gl.minimum(lanes, R - 1), seam.spin_waves(lanes, R))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    # The entry's codes and scales, past the caches (its CTA wrote them
    # through in this launch).
    STEPS: gl.constexpr = H // (S * GROUP)
    GROUPS: gl.constexpr = H // GROUP
    offs = (r * H)[None, :, None] + (g * GROUP)[:, None, None] + c[None, None, :]
    live = (r < R)[None, :, None]
    s_offs = (gl.minimum(r, R - 1) * GROUPS)[None, :] + g[:, None]
    loads = ()
    for i in gl.static_range(STEPS):
        loads += (
            (
                cdna4.buffer_load(
                    codes_ptr + i * (S * GROUP), offs, mask=live, other=0.0, cache=".cv"
                ),
                cdna4.buffer_load(scales_ptr + i * S, s_offs, cache=".cv"),
            ),
        )
    out = _mma(_stage(loads, R, H, S), ws, H, S)
    mb.stamp(STAGE, trace.COMPUTED)
    # The GEMM's BF16 gate and up, then _silu_and_mul_kernel's arithmetic.
    gate, up = _pairs(out, SPAN)
    gate = gl.minimum(gate, LIMIT)
    up = gl.clamp(up, -LIMIT, LIMIT)
    act = (gate * (1.0 / (1.0 + gl.exp(-gate))) * up).to(gl.bfloat16)
    al: gl.constexpr = act.type.layout
    am = gl.arange(0, BLOCK_M, gl.SliceLayout(1, al))
    an = task * HALF + gl.arange(0, HALF, gl.SliceLayout(0, al))
    cdna4.buffer_store(
        act,
        ops.act,
        (am * I)[:, None] + an[None, :],
        mask=(am < R)[:, None],
        cache=".wt",
    )
    mb.raise_flag("dupflag", task)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _put_partial(mb, out, task, H: gl.constexpr, RANK: gl.constexpr):
    """Join task ``task``'s 32 columns of this rank's partial (a down tile's
    ``out``, rounded to BF16) for every rank: up to ``PAIR_ROWS`` rows as
    tagged pairs into every rank's ``mpart``, past them as zero-sentinel
    words into every rank's ``mpz`` (``seam.mpz_word``)."""
    R: gl.constexpr = schedule.rows(mb.plan)
    W: gl.constexpr = schedule.world(mb.plan)
    lo, hi = _pairs(out, seam.COLUMNS)
    word = (lo.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
        hi.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) << 16
    )
    wl: gl.constexpr = word.type.layout
    r = gl.arange(0, BLOCK_M, gl.SliceLayout(1, wl))
    wj = gl.arange(0, seam.COLUMNS // 2, gl.SliceLayout(0, wl))
    live = (r < R)[:, None]
    if R <= seam.PAIR_ROWS:
        at = (mb.row_offset(r) + RANK * (H // 2))[:, None] + (task * 16 + wj)[None, :]
        for p in gl.static_range(W):
            mb.put_peer("mpart", p, at, word, mask=live)
    else:
        # Every rank's one copy of mpz may take this launch's words: the
        # task waited (through every dup task's flag, every row's entry and
        # every seam task, which polls every rank's apart) for every rank's
        # part of this launch, which starts after that rank's join zeroed
        # the last launch's (README "Zero-sentinel words", rule 4). The
        # tile's padding rows store nothing: no join would zero them.
        at = seam.mpz_word(RANK, r[:, None], task * 16 + wj[None, :], H)
        for p in gl.static_range(W):
            mb.store_zs_peer("mpz", p, at, word, mask=live)


@gluon.jit
def ddn_stage(mb, task, ops, H: gl.constexpr, RANK: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of ddn: the SwiGLU rows' group-128 codes, then join
    tasks ``DDN_PAIRS task ..``'s columns of ``down_proj``: this rank's
    partial of the FFN output for every rank (:func:`_put_partial`)."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    DD: gl.constexpr = schedule.dims(mb.plan).dense
    I: gl.constexpr = DD.inter
    S: gl.constexpr = DD.down_split
    NW: gl.constexpr = gl.num_warps()
    SPAN: gl.constexpr = _span(NW, S)
    NDUP: gl.constexpr = 2 * I // _span(NW, DD.up_split)
    STEPS: gl.constexpr = I // (S * GROUP)
    ws = ()
    for p in gl.static_range(DDN_PAIRS):
        ws += (_weights(ops.w2, ops.s2, (task * DDN_PAIRS + p) * SPAN, I, S, False, 0),)
    cl: gl.constexpr = _codes_layout(NW, S)
    g = gl.arange(0, S, gl.SliceLayout(1, gl.SliceLayout(2, cl)))
    r = gl.arange(0, RP, gl.SliceLayout(0, gl.SliceLayout(2, cl)))
    c = gl.arange(0, GROUP, gl.SliceLayout(0, gl.SliceLayout(1, cl)))
    lanes = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
    mb.poll_waves("dupflag", gl.minimum(lanes, NDUP - 1), seam.spin_waves(lanes, NDUP))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    # Every load first, then the codes in the token-group quantizer's
    # reciprocal form.
    live = (r < R)[None, :, None]
    xs = ()
    for i in gl.static_range(STEPS):
        cols = (g * GROUP + i * (S * GROUP))[:, None, None] + c[None, None, :]
        xs += (
            cdna4.buffer_load(
                ops.act,
                (r * I)[None, :, None] + cols,
                mask=live,
                other=0.0,
                cache=".cv",
            ),
        )
    loads = ()
    for i in gl.static_range(STEPS):
        y = xs[i].to(gl.float32)
        scale = gl.maximum(gl.max(gl.abs(y), axis=2), AMAX_EPS) / FP8_MAX
        inverse = 1.0 / scale
        codes = gl.minimum(gl.maximum(y * inverse[:, :, None], -FP8_MAX), FP8_MAX)
        loads += ((codes.to(gl.float8e4nv), scale),)
    staged = _stage(loads, R, I, S)
    mb.stamp(STAGE, trace.COMPUTED)
    for p in gl.static_range(DDN_PAIRS):
        _put_partial(mb, _mma(staged, ws[p], I, S), task * DDN_PAIRS + p, H, RANK)
    mb.stamp(STAGE, trace.END)


__all__ = [
    "DDN_PAIRS",
    "STAGES",
    "DenseDims",
    "DenseOps",
    "check",
    "dense_dims",
    "regions",
    "stages",
    "tasks",
]
