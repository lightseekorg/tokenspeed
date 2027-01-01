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

"""The attention entry of a layer whose input no launch computed.

The attention entry of a layer whose input no launch computed (the first
layer, a layer after an Engram write), at the head of its attention front:
from the complete residual streams to the attention sublayer's mixes and its
input, as ``mhc_mixes`` and ``mhc_apply_pre_quantize_fp8`` compute them (the
join's steps, ``seam.py``, without a fold or post):

* ent, ``H / 32`` tasks: the collapse ``y = bf16(sum_s pre[s] res[s])``
  with the incoming pre mix, as words under a flag a task, and the partial
  sums of ``y^2``, the 24 mixes and the streams' squares.
* exa, ``H / 128`` tasks: the attention input ``bf16(y rs w)`` and its
  group-32 E4M3 codes, written through under a flag a task (the front's
  projections read them in the launch).
* emx, a task a row: the attention sublayer's pre / post / comb mixes.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
    engram,
    moe_input,
    seam,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

HC = seam.HC
XA_COLUMNS = 128  # columns of an exa task (moe_input.COLUMNS)


# The entry's stage and region names; an FFN launch's tail entry past an
# entered front (both in one launch) takes the second set.
NAMES = ("ent", "exn", "exa", "emx")
REGIONS = ("eyw", "eyf", "esp", "exf", "ers")
TAIL_NAMES = ("tnt", "txn", "txa", "tmx")
TAIL_REGIONS = ("tyw", "tyf", "tsp", "txf", "trs")


def regions(
    hidden: int, names: tuple[str, ...] = REGIONS
) -> tuple[tuple[str, int], ...]:
    t = seam.tasks(hidden)
    yw, yf, sp, xf, rs = names
    return (
        (yw, hidden // 4),  # y as BF16 words a row
        (yf, t),  # row 0: a flag an ent task
        (sp, t * int(seam.SP)),  # [task][SP] FP32 partial sums a row
        (xf, hidden // XA_COLUMNS),  # row 0: a flag an exa task
        (rs, 1),  # FP32 rsqrt of the row's mean square of y (exn)
    )


def stages(
    bases: dict[str, int],
    rows: int,
    hidden: int,
    after: tuple[str, ...],
    publish: bool,
    names: tuple[str, ...] = NAMES,
    region_names: tuple[str, ...] = REGIONS,
) -> tuple[Stage, ...]:
    """Return the entry's stages.

    The entry's stages; ent also reads ``after`` (an FFN launch's tail:
    the Engram's streams and the FFN pre); with ``publish`` (a front's
    entry) emx also puts the mixes in ``amx``. ``names`` and
    ``region_names`` (:data:`NAMES`, :data:`REGIONS`): the stages' and
    their regions' names.
    """
    n_ent, n_exn, n_exa, n_emx = names
    yw, yf, sp, xf, rs = region_names
    ent, exn, exa, emx = placement(
        {n: bases[n] for n in names}, (n_ent, n_exn, n_exa, n_emx)
    )
    # Past moe_input.XN_ROWS rows exn sums a row's partials once for exa.
    norm = rows > moe_input.XN_ROWS
    return (
        Stage(
            n_ent,
            seam.tasks(hidden),
            ent,
            reads=after,
            writes=(yw, yf, sp),
        ),
        *((Stage(n_exn, rows, exn, reads=(sp,), writes=(rs,)),) if norm else ()),
        Stage(
            n_exa,
            hidden // XA_COLUMNS,
            exa,
            reads=(yw, yf, rs if norm else sp),
            writes=(xf,),
        ),
        Stage(n_emx, rows, emx, reads=(sp,), writes=("amx",) if publish else ()),
    )


@aggregate
class EntryOps:
    """The entry's operands.

    The entry's operands. The field names follow ``seam.TailOps`` where
    the stages read them alike.
    """

    res: gl.tensor  # BF16 [R, 4, H] the complete residual streams
    pre_in: gl.tensor  # FP32 [R, 4] the incoming pre mix (the collapse's)
    fn: gl.tensor  # FP32 [24, 4 H] the attention mixes' projection
    hc_scale: gl.tensor  # FP32 [3]
    hc_base: gl.tensor  # FP32 [24]
    norm_w: gl.tensor  # BF16 [H] the attention norm
    pre_out: gl.tensor  # FP32 [R, 4] the attention sublayer's mixes
    post_out: gl.tensor  # FP32 [R, 4]
    comb_out: gl.tensor  # FP32 [R, 4, 4]
    x_out: gl.tensor  # BF16 [R, H] the attention input
    x8_out: gl.tensor  # E4M3 [R, H] its group-32 codes
    x8s_out: gl.tensor  # uint8 [R, H / 32] their UE8M0 exponents


@gluon.jit
def ent_stage(
    mb,
    task,
    ops,
    H: gl.constexpr,
    ENGRAM: gl.constexpr,
    STAGE: gl.constexpr,
    YW: gl.constexpr = "eyw",
    YF: gl.constexpr = "eyf",
    SP: gl.constexpr = "esp",
):
    """Run task ``task`` of ent: 32 columns of every row.

    Task ``task`` of ent: columns ``32 task ..`` of every row. With
    ``ENGRAM`` (an FFN launch's tail) the streams are the Engram's, written
    in the launch, and the collapse's pre the FFN sublayer's (``fmx``).
    """
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    cl: gl.constexpr = seam._cols_layout(gl.num_warps())
    r = gl.arange(0, RP, gl.SliceLayout(1, cl))
    c = task * seam.COLUMNS + gl.arange(0, seam.COLUMNS, gl.SliceLayout(0, cl))
    live = (r < R)[:, None]
    rc = gl.minimum(r, R - 1)
    outs = ()
    pre = ()
    if ENGRAM:
        # The pre mixes (fmx: written early in the launch) before the wait
        # on the Engram's streams: their round trip passes under it.
        k = gl.arange(0, 32, gl.SliceLayout(0, cl))[None, :]
        got = mb.poll("fmx", mb.row_offset(rc)[:, None] + gl.minimum(k, HC - 1)).to(
            gl.float32, bitcast=True
        )
        engram.wait_streams(mb, R)
        for s in gl.static_range(HC):
            pre += (gl.sum(gl.where(k == s, got, 0.0), axis=1)[:, None],)
    else:
        for s in gl.static_range(HC):
            pre += (gl.load(ops.pre_in + rc * HC + s)[:, None],)
    for s in gl.static_range(HC):
        outs += (
            cdna4.buffer_load(
                ops.res,
                (r * (HC * H) + s * H)[:, None] + c[None, :],
                mask=live,
                cache=".cv" if ENGRAM else "",
            ).to(gl.float32),
        )
    fn = seam.load_fn(ops.fn, task, H)
    mb.stamp(STAGE, trace.READY)
    seam.publish(mb, task, outs, pre, fn, YW, YF, SP, None, WIDE=True)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def wait_input(mb, first, COUNT: gl.constexpr):
    """Wait for exa tasks to write the attention input.

    Wait until exa tasks ``first .. first + COUNT`` have written the
    attention input.
    """
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    q = gl.minimum(gl.arange(0, triton.next_power_of_2(COUNT), lanes), COUNT - 1)
    mb.poll_flags("exf", first + q)
    gl.barrier()
