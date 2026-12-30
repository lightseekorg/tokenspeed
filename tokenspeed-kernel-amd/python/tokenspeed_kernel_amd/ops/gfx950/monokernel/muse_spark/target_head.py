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

"""The greedy target LM head of Muse Spark as one launch, one TP8 rank.

Computes the vocabulary-parallel BF16 LM-head projection ``x @ lm_head.T`` and
the global 8-rank greedy argmax (ties broken toward the lower global token id)
for ``rows`` in ``{8, 16}`` (one or two 8-token verification blocks) in a
single persistent launch over Iris:

* ``code``, 64 tasks: warms the launch's own compiled code into the L2s.
* ``lmh``, 256 tasks across all 256 CUs (43 tasks of 7 16-row blocks and 213
  tasks of 6 blocks = 1579 blocks covering the 25256-row rank shard): streams
  ``bf16_tiles`` weights in K-rounds of 256 into a single persistent MFMA
  accumulator, rounds the projection, scale and softcap to BF16, then packs ``(ordered_key << 15) |
  ((1 << 15) - 1 - lid)``, and reduces each task's rows to one int32 per row in
  ``tk``.
* ``merge1``, ``rows`` tasks: reduces the 256 task maxima per row to one rank
  maximum and puts it to every rank's ``rk`` peer region.
* ``merge2``, ``rows`` tasks: reduces the 8 ranks' maxima per row with global
  tie-breaking toward the lower token id and writes ``out_ids[row]`` (int64).

The weights are the packed draft head's (``DraftHeadWeights.lm_head``), so
the target head takes no more weight memory.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import (
    bf16,
    code_warm,
    mailbox,
    mx,
    schedule,
    trace,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark.dims import HIDDEN, WORLD
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark.draft_head import (
    DraftHeadWeights,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, Stage

cdna4 = gl.amd.cdna4

VOCAB = 202048
SHARD = gl.constexpr(VOCAB // WORLD)  # 25256 vocabulary rows per rank
BLOCKS = gl.constexpr(triton.cdiv(SHARD, 16))  # 1579 16-row blocks
LMH_TASKS = gl.constexpr(256)
BIG_TASKS = gl.constexpr(int(BLOCKS) % int(LMH_TASKS))  # 43 tasks x 7 blocks
SMALL_BLOCKS = gl.constexpr(int(BLOCKS) // int(LMH_TASKS))  # 213 tasks x 6 blocks
LMH_KS = gl.constexpr(256)
ID_BITS = gl.constexpr(15)  # 25256 < 2^15
GID_BITS = gl.constexpr(18)  # 202048 < 2^18
CODE_TASKS = 64
WAVES = 8
SUPPORTED_ROWS = (8, 16)

PEERS = ("rk",)


@functools.lru_cache(maxsize=None)
def target_head_plan(rows: int) -> Plan:
    """The plan of the greedy target LM head for ``rows`` in ``{8, 16}``."""
    if rows not in SUPPORTED_ROWS:
        raise ValueError(f"target_head supports rows in {SUPPORTED_ROWS}, got {rows}")
    return Plan(
        grid=int(LMH_TASKS),
        stages=(
            Stage("code", CODE_TASKS, 0),
            Stage("lmh", int(LMH_TASKS), 0, writes=("tk",)),
            Stage("merge1", rows, 0, reads=("tk",), writes=("rk",)),
            Stage("merge2", rows, 0, reads=("rk",)),
        ),
        regions=(
            ("tk", int(LMH_TASKS)),
            ("rk", int(WORLD)),
        ),
        rows=rows,
        chain=rows,
        world=int(WORLD),
        peers=PEERS,
    )


@dataclass(frozen=True)
class TargetHeadWeights:
    """One TP8 rank's target LM head.

    Attributes:
        rank: The rank in the TP8 group.
        lm_head: BF16 ``[1579 * 16, 8192]`` vocabulary shard in
            ``weights.bf16_tiles`` order: the draft head's own tensor.
        scale: The target logits' multiplier (``output_multiplier``).
        softcap: The target's final logit softcap.
    """

    rank: int
    lm_head: torch.Tensor
    scale: float
    softcap: float


def share_draft_head(
    draft: DraftHeadWeights, *, scale: float, softcap: float
) -> TargetHeadWeights:
    """The target head's operands over the packed draft head's vocabulary
    shard, without a copy. The target's ``scale`` and ``softcap`` can differ
    from the draft's."""
    if not math.isfinite(scale) or not math.isfinite(softcap) or softcap <= 0:
        raise ValueError(
            f"Expected finite scale and positive softcap, got {scale}, {softcap}"
        )
    return TargetHeadWeights(
        rank=draft.rank,
        lm_head=draft.lm_head,
        scale=float(scale),
        softcap=float(softcap),
    )


@gluon.jit
def _ordered(value_bf16_bits):
    """A BF16 value's bits as an unsigned 16-bit key in ascending value order."""
    b = value_bf16_bits & 0xFFFF
    return gl.where((b & 0x8000) != 0, (~b) & 0xFFFF, b | 0x8000)


@gluon.jit
def _lmh_tiles(w, nb0, last, kit0, NW: gl.constexpr):
    bl: gl.constexpr = bf16.b_layout(1, NW)
    s = gl.arange(0, 1, gl.SliceLayout(1, gl.SliceLayout(2, bl)))
    k = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(2, bl)))
    n = gl.arange(0, 16 * NW, gl.SliceLayout(0, gl.SliceLayout(1, bl)))
    block = nb0 + gl.minimum(n // 16, last)
    lane = ((k // 8) * 128 + k % 8)[None, :, None] + ((n % 16) * 8)[None, None, :]
    KI: gl.constexpr = HIDDEN // 32
    rel = ((block - nb0)[None, None, :] * KI + (kit0 + s)[:, None, None]) * 512 + lane
    base = w + nb0.to(gl.int64) * (KI * 512)
    tiles = ()
    for i in gl.static_range(LMH_KS // 32):
        tiles += (cdna4.buffer_load(base, rel + i * 512, cache=".cg"),)
    return tiles


@gluon.jit
def _x_round(x, words, kr, R: gl.constexpr):
    RP: gl.constexpr = triton.next_power_of_2(R)
    KP: gl.constexpr = LMH_KS // 32
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    p = gl.arange(0, RP * KP * 16, lanes)
    row = gl.minimum(p // (KP * 16), R - 1)
    at = p % (KP * 16)
    words_ptr = x.to(gl.pointer_type(gl.int32), bitcast=True)
    got = gl.load(words_ptr + row * (HIDDEN // 2) + kr * (LMH_KS // 2) + at)
    gl.barrier()
    words.store(gl.reshape(got, [RP, KP, 16]))
    gl.barrier()
    return words.reinterpret(
        gl.bfloat16, [RP, KP, 32], mx._padded_rows([RP, KP, 32], KP * 32, 16)
    )


@gluon.jit(do_not_specialize=("code_offset", "code_quads", "mask_stride"))
def gluon_muse_spark_target_head_gfx950(
    scratch,
    step,
    bases,
    x,
    lmh_w,
    scale,
    softcap,
    mask_ptr,
    mask_stride,
    out_ids,
    code_offset,
    code_quads,
    trace_buf,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    HAS_MASK: gl.constexpr,
):
    """Greedy target LM-head + 8-rank Iris argmax for ``rows`` in ``{8, 16}``."""
    R: gl.constexpr = schedule.rows(PLAN)
    RP: gl.constexpr = triton.next_power_of_2(R)
    NW: gl.constexpr = gl.num_warps()
    KP: gl.constexpr = LMH_KS // 32
    table_ = trace.allocate(trace_buf)
    peers = mailbox.load_peers(bases, RANK, gl.load(step) & 1, WORLD)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, table_, peers)

    task, active = schedule.stage_task(PLAN, "code")
    if active:
        code_warm.code_warm_stage(
            mb,
            task,
            schedule.stage_tasks(PLAN, "code"),
            scratch,
            code_offset,
            code_quads,
            "code",
        )

    task, active = schedule.stage_task(PLAN, "lmh")
    if active:
        mb.stamp("lmh", trace.START)
        is_big = task < BIG_TASKS
        nb0 = gl.where(
            is_big,
            task * (SMALL_BLOCKS + 1),
            BIG_TASKS * (SMALL_BLOCKS + 1) + (task - BIG_TASKS) * SMALL_BLOCKS,
        )
        last = gl.where(is_big, SMALL_BLOCKS, SMALL_BLOCKS - 1)
        words = gl.allocate_shared_memory(
            gl.int32, [RP, KP, 16], mx._padded_rows([RP, KP, 16], KP * 16, 8)
        )
        tiles = _lmh_tiles(lmh_w, nb0, last, 0, NW)
        al: gl.constexpr = bf16.a_layout(1, NW)
        acc = gl.zeros([1, 16, 16 * NW], gl.float32, bf16.mfma_layout(1, NW))
        for kr in gl.static_range(HIDDEN // LMH_KS):
            if kr + 1 < HIDDEN // LMH_KS:
                nxt = _lmh_tiles(lmh_w, nb0, last, (kr + 1) * KP, NW)
            xs = _x_round(x, words, kr, R)
            for i in gl.static_range(KP):
                a = bf16._a_tile(xs, i, 0, RP, 1, al)
                acc = cdna4.mfma(a, tiles[i], acc)
            if kr + 1 < HIDDEN // LMH_KS:
                tiles = nxt
        res = mx.gemv_result(acc, RP)
        mb.stamp("lmh", trace.COMPUTED)
        bl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [NW, 1], [1, 0])
        v = gl.convert_layout(res, bl)
        r = gl.arange(0, RP, gl.SliceLayout(1, bl))[:, None]
        n = gl.arange(0, 16 * NW, gl.SliceLayout(0, bl))[None, :]
        lid = nb0 * 16 + n
        in_bounds = (n // 16 <= last) & (lid < SHARD) & (r < R)
        # Match the dense target projection, in-place scale and final store.
        # Two unequal raw scores can tie after either rounding step.
        raw = v.to(gl.bfloat16).to(gl.float32)
        scaled = (raw * scale).to(gl.bfloat16).to(gl.float32)
        z = scaled / softcap
        y = ((2.0 * (1.0 / (1.0 + gl.exp(-2.0 * z))) - 1.0) * softcap).to(gl.bfloat16)
        u16 = y.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF
        if HAS_MASK:
            # Match vocab_topk.py: index xgrammar bitmask by global token id;
            # banned tokens become -inf (BF16 0xFF80) BEFORE the NaN skip so
            # an all-masked row still resolves to global id 0.
            gid = RANK * SHARD + lid
            word = gl.load(
                mask_ptr + r.to(gl.int64) * mask_stride + (gid >> 5).to(gl.int64),
                mask=in_bounds,
                other=0,
            )
            allowed = ((word >> (gid & 31)) & 1) != 0
            u16 = gl.where(allowed, u16, 0xFF80)
        is_nan = (u16 & 0x7FFF) > 0x7F80
        key = _ordered(u16)
        # -0.0 (0x7FFF) ties with +0.0 (0x8000), matching vocab_topk.py.
        key = gl.where(key == 0x7FFF, 0x8000, key)
        valid = in_bounds & (~is_nan)
        packed = gl.where(valid, (key << ID_BITS) | ((1 << ID_BITS) - 1 - lid), -1)
        m = gl.max(packed, axis=1)
        rl: gl.constexpr = gl.SliceLayout(1, bl)
        rr = gl.arange(0, RP, rl)
        mb.put("tk", mb.row_offset(rr) + task, m, mask=rr < R)
        mb.stamp("lmh", trace.END)

    row, active = schedule.stage_task(PLAN, "merge1")
    if active:
        mb.stamp("merge1", trace.START)
        mr = mb.row(row)
        l1: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
        t = gl.arange(0, LMH_TASKS, l1)
        (vals,) = mr.poll_many(("tk",), (t,))
        mb.stamp("merge1", trace.READY)
        best = gl.max(vals, axis=0)
        z = gl.arange(0, 1, l1)
        best_v = z * 0 + best
        for p in gl.static_range(WORLD):
            mr.put_peer("rk", p, RANK + z, best_v)
        mb.stamp("merge1", trace.END)

    row, active = schedule.stage_task(PLAN, "merge2")
    if active:
        mb.stamp("merge2", trace.START)
        mr = mb.row(row)
        l2: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
        p = gl.arange(0, WORLD, l2)
        (rk_vals,) = mr.poll_many(("rk",), (p,))
        mb.stamp("merge2", trace.READY)
        has_val = rk_vals >= 0
        keys = (rk_vals >> ID_BITS).to(gl.int64)
        lids = (((1 << ID_BITS) - 1) - (rk_vals & ((1 << ID_BITS) - 1))).to(gl.int64)
        gids = p.to(gl.int64) * SHARD + lids
        score = gl.where(has_val, (keys << GID_BITS) | ((1 << GID_BITS) - 1 - gids), -1)
        win = gl.max(score, axis=0)
        win_gid = gl.where(
            win < 0, -1, ((1 << GID_BITS) - 1) - (win & ((1 << GID_BITS) - 1))
        )
        z = gl.arange(0, 1, l2)
        gl.store(out_ids + row + z, win_gid + z * 0)
        mb.stamp("merge2", trace.END)

    trace.flush(table_, trace_buf)


def launch_gluon_muse_spark_target_head_gfx950(
    weights: TargetHeadWeights,
    *,
    x: torch.Tensor,
    out_ids: torch.Tensor,
    scratch: torch.Tensor,
    step: torch.Tensor,
    peer_bases: torch.Tensor,
    trace_buf,
    compile_only: bool,
    vocab_mask: torch.Tensor | None = None,
) -> None:
    """Launch the 1-shot greedy target LM head on every rank of the TP8 group.

    Args:
        weights: From :func:`share_draft_head`.
        x: Contiguous BF16 ``[rows, 8192]`` final-norm hidden states
            (``rows`` in ``{8, 16}``).
        out_ids: Contiguous int64 ``[rows]`` output tensor of global greedy
            token ids in ``0 .. 202047`` (ties broken toward lower id; ``0``
            when all tokens are masked; ``-1`` when all unmasked tokens are
            NaN).
        scratch: int64 mailbox pairs of at least
            ``target_head_plan(rows).scratch_pairs`` on the Iris symmetric heap.
        step: int32 ``[1]`` (or scalar) counter that changes from launch to
            launch (CUDA graph safe).
        peer_bases: int64 ``[8]`` Iris heap bases of the TP8 group's ranks.
        trace_buf: None, or a trace buffer (``trace.py``).
        compile_only: Only compile the launch for these operands.
        vocab_mask: Optional int32 ``[>= rows, >= ceil(202048 / 32)]`` xgrammar
            bitmask with unit column stride (bit ``t % 32`` of word ``t // 32``
            set when global token ``t`` is allowed). Disallowed logits become
            ``-inf`` before the NaN skip.
    """
    rows = x.shape[0]
    if rows not in SUPPORTED_ROWS:
        raise ValueError(f"target_head supports rows in {SUPPORTED_ROWS}, got {rows}")
    if (
        x.dtype != torch.bfloat16
        or tuple(x.shape) != (rows, int(HIDDEN))
        or not x.is_contiguous()
    ):
        raise ValueError(f"x: contiguous BF16 [{rows}, {int(HIDDEN)}]")
    if (
        out_ids.dtype != torch.int64
        or tuple(out_ids.shape) != (rows,)
        or not out_ids.is_contiguous()
    ):
        raise ValueError(f"out_ids: contiguous int64 [{rows}]")
    mask_words = triton.cdiv(VOCAB, 32)
    if vocab_mask is not None and (
        vocab_mask.dtype != torch.int32
        or vocab_mask.ndim != 2
        or vocab_mask.shape[0] < rows
        or vocab_mask.shape[1] < mask_words
        or vocab_mask.stride(1) != 1
    ):
        raise ValueError(
            f"vocab_mask: int32 [>= {rows}, >= {mask_words}] with unit column "
            f"stride, got {vocab_mask.dtype} {tuple(vocab_mask.shape)} "
            f"stride={vocab_mask.stride()}"
        )
    has_mask = vocab_mask is not None
    mask_ptr = vocab_mask if vocab_mask is not None else step
    mask_stride = int(vocab_mask.stride(0)) if vocab_mask is not None else 0
    plan = target_head_plan(rows)

    def kernel_args(code: tuple[int, int]) -> tuple:
        return (
            scratch,
            step,
            peer_bases,
            x,
            weights.lm_head,
            weights.scale,
            weights.softcap,
            mask_ptr,
            mask_stride,
            out_ids,
            *code,
            trace_buf,
            plan.key,
            weights.rank,
            has_mask,
        )

    kernel = gluon_muse_spark_target_head_gfx950.warmup(
        *kernel_args((0, 0)),
        num_warps=WAVES,
        grid=(plan.grid,),
        **extern_compile_options(),
    )
    if compile_only:
        return
    gluon_muse_spark_target_head_gfx950[(plan.grid,)](
        *kernel_args(code_warm.text_range(kernel)),
        num_warps=WAVES,
        **extern_compile_options(),
    )
