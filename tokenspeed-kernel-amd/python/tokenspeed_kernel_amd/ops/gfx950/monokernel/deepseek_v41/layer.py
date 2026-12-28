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

"""The FFN launch of a DeepSeek V4.1 decode layer: from the attention's
unreduced output to the MoE output, all-reduced, as one persistent launch
a TP rank.

Stages in plan order (each module's docstring gives the math):

* ``seam.py``: aput, seam, mix: the attention all-reduce, the attention
  sublayer's post, the FFN sublayer's mixes and input collapse.
* ``moe_input.py``: nrm, xq: the FFN norm and the MoE input's encodings.
* ``router.py``: router, topk: the router logits and the expert selection.
* ``shared.py``: shu, sha, shd: the shared expert.
* ``experts.py``: up, down, red: the routed experts, the MoE output and its
  all-reduce (the launch's output).

A launch with the next layer's boundary (``tail``) replaces red with the
join (``seam.py``: the MoE all-reduce, the FFN sublayer's post and the next
attention input's collapse) and xa (``moe_input.py``: the next attention
input); the next layer's front computes its attention mixes (fmx).
Its outputs are the next layer's attention inputs; the MoE output is not.

The peer regions' copy of a launch is ``parity``, which alternates from one
launch to the next on every rank.
"""

from __future__ import annotations

import functools
import os
from dataclasses import replace
from typing import NamedTuple

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
    compress,
    core,
    engram,
    entry,
    experts,
    front,
    head,
    index,
    moe_input,
    routed,
    router,
    seam,
    shared,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import Dims
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, Stage

GRID = 256
NUM_WARPS = 8
# Token rows of a launch at most: 8 requests of a DSpark verify of 5 drafts.
MAX_ROWS = 48
# Token rows of a launch that writes the next layer's Engram at most.
ENGRAM_MAX_ROWS = 48
RMS_EPS = 1e-20  # the checkpoint's rms_norm_eps
HC_EPS = 1e-6
_RMS_EPS = gl.constexpr(RMS_EPS)  # the device copies
_HC_EPS = gl.constexpr(HC_EPS)

# The stages in plan order: every CTA walks them in this order, so a stage
# that waits on a late input must not come before work its CTAs could run
# sooner. The shared expert's projection streams while the router and top-k
# run; the expert stages come before the shared expert's down projection,
# which waits on its SiLU stage; the mixes (an output only) come last.
ORDER = (
    "aput",
    "seam",
    "nrm",
    "router",
    "xq",
    "shu",
    "topk",
    "sha",
    "up",
    "shd",
    "down",
    "dcb",
    "red",
    "mix",
)

# A launch with the next layer's boundary: mix runs while the CTAs wait on
# the routes (the join reads its outputs), and the tail replaces red.
ORDER_TAIL = (
    "aput",
    "seam",
    "nrm",
    "router",
    "xq",
    "shu",
    "topk",
    "mix",
    "sha",
    "up",
    "shd",
    "down",
    "dcb",
    "join",
    "xn",
    "xa",
)

# A launch whose next layer writes an Engram first ends with that write and
# the next layer's attention entry (``engram.py``, ``entry.py``) in place of
# xa.
ORDER_ENGRAM = ORDER_TAIL[:-3] + (
    "egt",
    "ewk",
    "join",
    "egg",
    "ent",
    "exn",
    "exa",
    "emx",
)
# Past an entered front (its entry in the same launch) the tail's entry
# runs under the second set of names (entry.TAIL_NAMES).
ORDER_ENGRAM_ENTERED = ORDER_ENGRAM[:-4] + entry.TAIL_NAMES

BASES = {
    "aput": 0,
    "seam": 112,
    "nrm": 0,
    "xq": 200,
    "router": 0,
    "shu": 211,
    # On CTAs that run no shu task before it: the routes are on the
    # experts' critical path.
    "topk": 140,
    # Past the up tasks' CTAs: its poll of the shared expert's partials (all
    # rows) would hold their up tasks back.
    "sha": 238,
    "up": 0,
    # Past the CTAs of the routed up tasks (a launch's experts come first):
    # the routed down tasks there do not wait behind it.
    "shd": 176,
    "down": 0,
    # The expert-major down's combine (from EXPERT_DOWN_ROWS).
    "dcb": 0,
    "red": 96,
    "mix": 200,
    # A join task on its seam task's CTA (it reads back that task's res').
    "join": 112,
    # The attention core and output projections, in place of aput.
    "att": 0,
    "atc": 128,
    "woa": 192,
    "wob": 32,
    "xa": 40,
    # Past xa's CTAs and before the join's.
    "xn": 64,
    "egt": 0,
    "ewk": 0,
    "egg": 200,
    "ent": 0,
    "exa": 160,
    "exn": 200,
    "emx": 230,
}
BASES.update(zip(entry.TAIL_NAMES, (BASES[n] for n in entry.NAMES)))


@functools.cache
def ffn_plan(
    dims: Dims,
    rows: int,
    chain: int,
    tail: bool,
    proj: bool,
    core_widths: tuple[int, int] | None,
    engram_tail: bool,
    token_parallel: bool = False,
    token_exit: int = 0,
    entered: bool = False,
) -> Plan:
    """The FFN launch's plan for ``rows`` token rows of requests of
    ``chain`` tokens (1 for decode, ``k + 1`` for a verify of ``k``), with
    the next layer's boundary when ``tail``, and starting from the
    attention output (wo_a and wo_b in place of aput) when ``proj``. With
    ``core_widths`` (the SWA window's and the top-k's widths; needs
    ``proj``) it starts from the rotated query: the attention core runs
    first (``core.py``), the layer's second launch. With ``engram_tail``
    (needs ``tail``) the next layer's Engram write runs before its boundary
    (``engram.py``); with ``entered`` (the launch's front runs its own
    entry) under the tail entry's names (``entry.TAIL_NAMES``)."""
    if engram_tail and (not tail or rows > ENGRAM_MAX_ROWS):
        raise ValueError(
            f"the Engram write ends a launch of up to {ENGRAM_MAX_ROWS} rows "
            "with the next boundary"
        )
    if core_widths is not None and not proj:
        raise ValueError("the attention core feeds the output projections")
    if token_parallel and not token_parallel_ok(dims, rows, tail, proj, engram_tail):
        raise ValueError(f"no token-parallel launch of {rows} rows at TP{dims.world}")
    if token_exit and not token_parallel:
        raise ValueError("an exit ends a token-parallel launch")
    # The per-row stages' rows: a rank's own with token parallel.
    own = rows // dims.world if token_parallel else rows
    if dims.world > int(seam.MAX_WORLD):
        raise ValueError(
            f"the FFN launch's peer regions hold {int(seam.MAX_WORLD)} ranks, "
            f"got {dims.world}"
        )
    if not 1 <= rows <= MAX_ROWS or rows % chain:
        raise ValueError(
            f"a launch serves 1 to {MAX_ROWS} rows of requests of {chain}, got {rows}"
        )
    H = dims.hidden
    regions = (
        seam.regions(H)
        + moe_input.regions(H)
        + router.regions(H, dims.experts, dims.top_k)
        + shared.regions(H, dims.inter)
        + experts.regions(H, dims.inter, dims.top_k)
        # Every FFN launch lays the mailbox out alike, with or without the
        # attention core and projections: consecutive launches share the
        # buffer, and the peer regions' two copies keep a rank a launch
        # ahead off a slower rank's copy only within one layout.
        + head.regions(dims.world)
        + core.regions(dims.world, core.MAX_TILES)
        + engram.regions(H)
        + entry.regions(H)
        + entry.regions(H, entry.TAIL_REGIONS)
        # A layer's launch runs its front first (``layer_plan``): every plan
        # reserves the front's regions too.
        + front.regions(dims.world)
        + index.regions()
        + compress.regions()
    )
    if core_widths is not None and core.tiles(*core_widths) > core.MAX_TILES:
        raise ValueError(f"the attention core serves {core.MAX_TILES} key tiles")

    def bases(*names):
        return {k: BASES[k] for k in names}

    by_name = {
        stage.name: stage
        for stage in (
            seam.stages(bases("aput", "seam", "mix"), own, H)
            + moe_input.stages(bases("nrm", "xq"), own, H)
            + router.stages(
                # Up to SPLIT_ROWS rows the router tasks run on CTAs 16..75:
                # past the seam's wrapped tasks on CTAs 0..15 (160 from base
                # 112). Some of these CTAs hold wob tasks too, but a CTA runs
                # its wob task before its router task, so they are free by
                # the time the seam's y pairs land.
                (
                    {**bases("router", "topk"), "router": 16}
                    if own <= int(router.SPLIT_ROWS)
                    else bases("router", "topk")
                ),
                own,
                H,
                dims.experts,
            )
            + shared.stages(bases("shu", "sha", "shd"), rows, H, dims.inter)
            + experts.stages(
                bases("up", "down", "dcb", "red"),
                rows,
                H,
                dims.inter,
                dims.top_k,
                token_parallel,
            )
            + seam.tail_stages(bases("join"), own, H, token_parallel)
            + moe_input.tail_stages(bases("xn", "xa"), own, H)
            + head.stages(bases("woa", "wob"), rows, H, dims.world)
            + engram.stages(bases("egt", "ewk", "egg"), rows, H, dims.world, own)
            + entry.stages(bases(*entry.NAMES), own, H, ("egr", "fmx"), False)
            + entry.stages(
                bases(*entry.TAIL_NAMES),
                own,
                H,
                ("egr", "fmx"),
                False,
                entry.TAIL_NAMES,
                entry.TAIL_REGIONS,
            )
            + (
                core.stages(
                    bases("att", "atc"), rows, dims.world, core.tiles(*core_widths)
                )
                if core_widths
                else ()
            )
        )
    }
    order = ORDER
    if tail:
        order = ORDER_TAIL
        if engram_tail:
            order = ORDER_ENGRAM_ENTERED if entered else ORDER_ENGRAM
    if proj:
        # woa and wob run one round of tasks (at TP2 past 32 rows woa has 384).
        for name in ("woa", "wob"):
            if by_name[name].tasks > GRID:
                raise ValueError(
                    f"{name} runs one round of {GRID} tasks, got "
                    f"{by_name[name].tasks} at {rows} rows and TP{dims.world}"
                )
        order = ("woa", "wob") + order[1:]
    if core_widths:
        order = ("att", "atc") + order
    if 8 < rows <= 16 and "woa" in by_name:
        # Past 8 rows atc's tasks reach CTA 223 (128 + 96 at 12 rows): woa's
        # from 224 (wrapping onto att's, which end before atc's) do not wait
        # behind them.
        by_name["woa"] = replace(by_name["woa"], base=GRID - 32)
    if (
        16 < rows <= 24
        and "woa" in by_name
        and by_name["woa"].tasks + by_name["wob"].tasks > GRID
    ):
        # At 24 rows woa and wob share CTAs (288 tasks): woa
        # from 64 and wob from 192 put the shared ones on CTAs with no atc
        # task (from 128, wrapping to 63); from 32 they ran att, atc, woa
        # and wob, and their wob ended 7 us after the rest.
        by_name["woa"] = replace(by_name["woa"], base=64)
        by_name["wob"] = replace(by_name["wob"], base=192)
    if "shu" in by_name:
        # shu (2 splits, 72 tasks) runs on the last CTAs, past the routed up
        # tasks (9 a unique expert from CTA 0), which it would delay.
        by_name["shu"] = replace(by_name["shu"], base=GRID - by_name["shu"].tasks)
    if rows <= 8 and "mix" in by_name:
        # Up to 8 rows the mixes run on the last CTAs, past the routed up
        # tasks (about 25 experts x 9 at 6 rows), which they would delay.
        by_name["mix"] = replace(by_name["mix"], base=GRID - 6)
    # dcb runs only with the expert-major down.
    stages = tuple(by_name[name] for name in order if name in by_name)
    if token_parallel:
        stages = tuple(
            replace(
                stage,
                reads=tuple(_TOKEN_REGIONS.get(r, r) for r in stage.reads),
                writes=tuple(_TOKEN_REGIONS.get(r, r) for r in stage.writes),
            )
            for stage in stages
        )
    if token_exit:
        # The exit (every row of the boundary: xex; its taps: xet; the input
        # alone, a last launch's final norm output: xey) copies the peers'
        # rows once their stages' xdn flags are up.
        raising = {1: ("join",), 2: ("join", "mix", "xa"), 3: ("xa",)}[token_exit]
        stages = tuple(
            (
                replace(stage, writes=stage.writes + ("xdn",))
                if stage.name in raising
                else stage
            )
            for stage in stages
        )
        stages += (
            Stage(
                {1: "xet", 2: "xex", 3: "xey"}[token_exit],
                (dims.world - 1) * int(seam.EXIT_CHUNKS),
                0,
                reads=("xdn",),
            ),
        )
    plan = Plan(
        grid=GRID,
        stages=stages,
        regions=regions,
        rows=rows,
        chain=chain,
        world=dims.world,
        # An index source's selection flags: a split selection
        # (index.split_owners) raises them on every rank.
        peers=seam.PEERS
        + shared.PEERS
        + experts.PEERS
        + engram.PEERS
        + (
            (("imf", "xdn", "qwg", "qgf", "kvg") + moe_input.PEERS + router.PEERS)
            if dims.world > 1
            else ()
        ),
        flags=seam.FLAGS
        + shared.FLAGS
        + experts.FLAGS
        + engram.FLAGS
        + ((("imf", "xdn", "qgf") + moe_input.FLAGS) if dims.world > 1 else ()),
        dims=dims,
        token_parallel=token_parallel,
    )
    if _att_zs(dims):
        # att's zero-sentinel states past every row count's rows.
        plan = replace(
            plan,
            fixed=core.fixed(dims.world) + front.zs_fixed() + head.zs_fixed(dims.world),
            fixed_base=MAX_ROWS * plan.row_pairs,
        )
    return plan


def _att_zs(dims: Dims) -> frozenset[str]:
    """The plain front's hand-offs as zero-sentinel words (``core.att_zs``;
    a knob while they are measured, with the spread wqb): ATT_ZS 1 for
    every one, or a comma list of att (att -> atc), q (wqb -> att), xo (atc
    -> woa), qkv (qkv -> qn / kv), qw (qn -> wqb) and wow (woa -> wob)."""
    knob = os.environ.get("TOKENSPEED_DSV41_MONOKERNEL_ATT_ZS", "0")
    if (
        dims.world != 4
        or os.environ.get("TOKENSPEED_DSV41_MONOKERNEL_WQB_SPREAD", "0") != "1"
        or knob in ("", "0")
    ):
        return frozenset()
    hops = ("att", "q", "xo", "qkv", "qw", "wow")
    return frozenset(hops if knob == "1" else knob.split(","))


# The regions a token-parallel launch exchanges in place of the local ones.
_TOKEN_REGIONS = {"xw": "xwp", "xflag": "xflp", "rt": "rtp"}


def token_parallel_ok(
    dims: Dims, rows: int, tail: bool, proj: bool, engram_tail: bool
) -> bool:
    """Whether a launch of ``rows`` rows can run token parallel: every rank
    owns the same rows, few enough for tagged pairs (``seam.PAIR_ROWS``), in
    a launch from the attention output to the next boundary."""
    return (
        dims.world > 1
        and rows % dims.world == 0
        and 12 <= rows
        and rows // dims.world <= int(seam.PAIR_ROWS)
        and tail
        and proj
    )


# The attention front (a layer's first launch): qkv on CTAs 0..139, the
# norms on CTAs past them, so they and the wq_b weights start at once. An
# index source's front adds the indexer's query (its weights on CTAs
# 64..95, its projection before wqb on CTAs 128..255: the attention core
# waits for the selection, which waits for the query) and the top-k
# selection: the scores and the chunks' selects on every CTA, the candidate
# source's block select and the final selects past them.
# A KV source's front runs its compressor first: the projection on CTAs
# 96.. (no wait), a row's pool and cache writes on CTAs 232.., the tail
# writes on CTAs 200... Past 12 rows the projection runs from CTA 0 (it
# fills the wait for the q latent past qkv) and the pool and cache writes
# from CTA 64 (from 232 they wrap past 24 rows and run behind iqb).
FRONT_BASES = {"qkv": 0, "qn": 144, "kv": 196, "wqb": 0}
# A token-parallel front's start flag (xgs): past fmx's CTAs, before the
# last 8 (they warm the code first).
XGS_BASE = 240
INDEX_BASES = {"iqb": 128, "iqw": 64}
COMPRESS_BASES = {"cpj": 96, "cwr": 232, "ctl": 200}
# A front from the residual streams (``entry.py``) runs its entry first: the
# collapse on CTAs 0..159, the input on 160..199, the mixes past them.
ENTRY_BASES = {"ent": 0, "exn": 200, "exa": 160, "emx": 200}
SELECT_BASES = {"isc": 0, "isl": 0, "imr": 224}
PRODUCE_BASES = {**SELECT_BASES, "ibm": 128, "ibs": 192}
# The selections an index source's front runs: a Full source scores its
# visible rows, the candidate source (``produce``) also selects the Reindex
# sources' candidate blocks, a Reindex source scores its candidates.
SELECTS = (None, "full", "produce", "reindex")


@functools.cache
def front_plan(
    dims: Dims,
    rows: int,
    chain: int,
    select: str | None,
    compress_ratio: int,
    entered: bool,
    mixes: bool,
    owners: int = 1,
    token_parallel: bool = False,
    token_input: bool = False,
) -> Plan:
    """Return the attention front's plan.

    The attention front's plan for ``rows`` token rows of requests of
    ``chain`` tokens; for an index source (``select`` one of ``SELECTS``)
    with the indexer's query and the top-k selection, for a KV source
    (``compress_ratio`` 1 or 2, else 0) with its compressor first; with
    ``entered``, from the residual streams (the attention entry first);
    with ``mixes``, the layer's attention mixes from the previous launch's
    join partials first (fmx, on qn's CTAs, which wait on qkv). It
    exchanges nothing with other ranks.

    Args:
        dims: One rank's layer dimensions (its ``world`` sets the local
            heads).
        rows: Token rows of the launch, 1 to ``MAX_ROWS``.
        chain: Tokens of a request; ``rows`` is a multiple of it.
        select: The selection of an index source: "full" (score the
            visible rows), "produce" (also emit candidate blocks for later
            sources) or "reindex" (score the supplied candidate blocks);
            None for a layer without one.
        compress_ratio: A KV source's compressor ratio, 1 or 2 (with
            ``select`` "full" or "produce"); 0 without a compressor.
        entered: Whether the front starts from the residual streams.
        mixes: Whether the front computes the attention mixes from the
            previous launch's join partials (not with ``entered``).

    Returns:
        The plan.

    Raises:
        ValueError: The arguments are not a supported front.
    """
    if mixes and entered:
        raise ValueError("an entered front computes its mixes in its entry")
    if not 1 <= rows <= MAX_ROWS or rows % chain:
        raise ValueError(
            f"a launch serves 1 to {MAX_ROWS} rows of requests of {chain}, got {rows}"
        )
    if select not in SELECTS:
        raise ValueError(f"select must be one of {SELECTS}, got {select}")
    if compress_ratio and select not in ("full", "produce"):
        raise ValueError("a KV source's front runs its index source's selection")
    stages = ()
    regions = front.regions(dims.world)
    if mixes:
        # From CTA 224 while its tasks fit there (no qkv task there: on qkv's
        # CTAs it held their qkv tasks, which qn waits for, ~3 us); past that
        # on qn's CTAs, which wait on qkv (from 224 they would wrap onto
        # qkv's first CTAs).
        own = rows // dims.world if token_parallel else rows
        fmx = 224 if own <= 32 else FRONT_BASES["qn"]
        stages += (Stage("fmx", own, fmx, writes=("amx",)),)
    if token_input:
        # The input codes from the last launch's owners (their joins put
        # them in xg): each rank's flag as its launch starts.
        regions += tuple(
            r for r in moe_input.regions(dims.hidden) if r[0] in ("xg", "xgf")
        )
        stages += (Stage("xgs", 1, XGS_BASE, writes=("xgf",)),)
    if entered:
        stages += entry.stages(ENTRY_BASES, rows, dims.hidden, (), True)
        regions += entry.regions(dims.hidden)
    # A plain front up to 8 rows: qn and kv past fmx's CTAs, on CTAs without
    # a qkv task (a CTA's poll waits for its own last puts: a qkv task's).
    fbases = FRONT_BASES
    if select is None and not compress_ratio and not entered and rows <= 8:
        fbases = dict(FRONT_BASES, qn=230, kv=236)
    # A token-parallel plain front from 24 rows: qkv, qn and kv on the
    # rank's own rows, the q latent and the SWA records to every rank
    # (front.own_rows).
    own = 0
    if token_parallel and select is None and not compress_ratio and not entered:
        own = rows // dims.world if rows >= 24 else 0
    # Past 24 rows a plain front's qn and kv also go from CTA 224 when both
    # fit there: their CTAs then run no qkv task and issue their wqb task's
    # weights first (front.wqb_early). At 24 rows in serving: slower.
    nq = own or rows
    if (
        select is None
        and not compress_ratio
        and not entered
        and rows > 24
        and 224 + 2 * nq <= 256
    ):
        fbases = dict(FRONT_BASES, qn=224, kv=224 + nq)
    stages += front.stages(fbases, rows, dims.world, entered, own)
    if token_input:
        stages = tuple(
            (
                replace(stage, reads=stage.reads + ("xgf",))
                if stage.name == "qkv"
                else stage
            )
            for stage in stages
        )
    if select is not None:
        produce = select == "produce"
        stages += front.index_stages(INDEX_BASES, entered)
        skip = None
        if compress_ratio:
            cstages = compress.stages(
                COMPRESS_BASES if rows <= 12 else dict(COMPRESS_BASES, cpj=0, cwr=64),
                rows,
                compress_ratio,
                entered,
            )
            stages += cstages
            regions += compress.regions()
            cwr = next(s for s in cstages if s.name == "cwr")
            if cwr.tasks == rows:
                # A cwr task a row runs first on its CTA (the front's
                # CWR_EARLY): the scores take the other CTAs.
                skip = (cwr.base, cwr.tasks)
        sbases = PRODUCE_BASES if produce else SELECT_BASES
        if produce and rows <= 8:
            # The block select (for later layers) on CTAs without an attention
            # task up to wob: a slow row's select there held a woa task.
            sbases = dict(sbases, ibs=176)
        stages += index.stages(
            sbases,
            rows,
            produce,
            compress_ratio > 0,
            1 if select == "reindex" else index.split_run(rows, chain, owners),
            select == "reindex",
            owners,
            skip,
        )
        regions += index.regions()
    return Plan(
        grid=GRID,
        stages=stages,
        regions=regions,
        rows=rows,
        chain=chain,
        world=1,
        dims=dims,
    )


@functools.cache
def layer_plan(
    dims: Dims,
    rows: int,
    chain: int,
    select: str | None,
    compress_ratio: int,
    entered: bool,
    mixes: bool,
    tail: bool,
    engram_tail: bool,
    core_widths: tuple[int, int],
    split: bool = False,
    token_parallel: bool = False,
    token_input: bool = False,
    token_exit: int = 0,
) -> Plan:
    """Return a decoder layer's plan: its front, then its FFN launch's
    stages from the rotated query, in one launch.

    The front's arguments are ``front_plan``'s, the rest ``ffn_plan``'s
    (with ``proj``). The attention core polls the front's flags: the query
    (every wqb task), the step's SWA rows and an index source's selection.
    The mailbox is laid out as every FFN plan's (``ffn_plan``).

    An entered front and an Engram tail both run the entry's stages: the
    tail's run under the second set of names (``entry.TAIL_NAMES``).

    Raises:
        ValueError: The arguments are not a supported layer.
    """
    # With split (the selection's outputs on the symmetric heap) the ranks
    # split an index source's requests (index.split_owners).
    owners = index.split_owners(rows, chain, dims.world) if split and select else 1
    first = front_plan(
        dims,
        rows,
        chain,
        select,
        compress_ratio,
        entered,
        mixes,
        owners,
        token_parallel,
        token_input,
    )
    if token_input and not token_parallel:
        raise ValueError("the input from the owners needs a token-parallel launch")
    rest = ffn_plan(
        dims,
        rows,
        chain,
        tail,
        True,
        core_widths,
        engram_tail,
        token_parallel,
        token_exit,
        entered,
    )
    reads = {
        "att": ("qp", "kvf") + (("imf",) if select is not None else ()),
        # The seam polls the front's attention mixes (fmx or the entry's emx).
        "seam": ("amx",) if mixes or entered else (),
    }
    # A plain layer up to 8 rows: wqb runs on the first half of the CTAs
    # (front.wqb_columns), so the attention core's tasks go to the second
    # (their keys load as the query lands, not past a wqb task), atc's past
    # them there (its polls wait for att anyway; on the first half it
    # delayed the wob tasks that share CTAs with it).
    plain = select is None and not compress_ratio and not entered and tail
    bases = (
        {"att": GRID // 2, "atc": GRID // 2}
        if plain and not engram_tail and rows <= 8
        else {}
    )
    front_stages = first.stages
    # Spread wqb (front.wqb_spread; a knob while it is measured): the plain
    # front's wqb in 16-column tasks, a few a CTA off the attention core's and
    # the row tasks' CTAs, every task's weights in before q lands.
    if (
        bases
        and dims.world == 4
        and os.environ.get("TOKENSPEED_DSV41_MONOKERNEL_WQB_SPREAD", "0") == "1"
    ):
        tasks = front.local_heads(dims.world) * int(front.HEAD_DIM)
        front_stages = tuple(
            (
                replace(stage, tasks=tasks // int(front.SPREAD_COLUMNS), base=0)
                if stage.name == "wqb"
                else stage
            )
            for stage in front_stages
        )
    stages = front_stages + tuple(
        replace(
            stage,
            reads=stage.reads + reads.get(stage.name, ()),
            base=bases.get(stage.name, stage.base),
        )
        for stage in rest.stages
    )
    hops = _att_zs(dims)
    if bases and hops and core.zs_groups(core.tiles(*core_widths)):
        # qkv's partials, qn's q latent, att's states, wqb's query and atc's
        # output as zero-sentinel words (core.att_zs): no flags. qn and kv
        # zero their partials (each word's one reader); att zeroes the q
        # latent (past every wqb task, its readers); atc zeroes the states
        # (their one reader) and the query (past att's tasks of its row, its
        # readers); wob zeroes atc's output (past every woa task, its
        # readers); router zeroes woa's output (past the seam's wait for every
        # wob task, its readers).
        renames = {"q": ("qp", "qz"), "xo": ("xo8p", "xoz"), "qw": ("qwp", "qwz")}
        renames["wow"] = ("wowp", "wowz")
        names = dict(renames[h] for h in hops if h in renames)

        def zs(stage):
            reads = tuple(names.get(r, r) for r in stage.reads)
            writes = tuple(names.get(r, r) for r in stage.writes)
            clears = ()
            if "qkv" in hops and stage.name == "qkv":
                writes = tuple(r for r in writes if r != "qkvp") + ("qkqz", "qkkz")
            if "qkv" in hops and stage.name in ("qn", "kv"):
                z = "qkqz" if stage.name == "qn" else "qkkz"
                reads = tuple(z if r == "qkvp" else r for r in reads)
                clears = (z,)
            if stage.name == "att":
                writes = ("atz",) if "att" in hops else writes
                clears = ("qwz",) if "qw" in hops else ()
            if stage.name == "atc":
                if "att" in hops:
                    reads = tuple(r for r in reads if r not in ("atp", "atf"))
                    reads += ("atz",)
                    clears += ("atz",)
                if "q" in hops:
                    clears += ("qz",)
            if "xo" in hops and stage.name == "woa":
                reads += ("xoz",)
            if "xo" in hops and stage.name == "wob":
                clears = ("xoz",)
            if "wow" in hops and stage.name == "router":
                clears = ("wowz",)
            return replace(stage, reads=reads, writes=writes, clears=clears)

        stages = tuple(zs(stage) for stage in stages)
    return Plan(
        grid=GRID,
        stages=stages,
        regions=rest.regions,
        rows=rows,
        chain=chain,
        world=dims.world,
        peers=rest.peers,
        flags=rest.flags,
        dims=dims,
        token_parallel=token_parallel,
        fixed=rest.fixed,
        fixed_base=rest.fixed_base,
    )


def advance_plan(plan: Plan) -> Plan:
    """Return ``plan`` ending with the step counter's advance: the last CTA
    to finish moves the step on (the forward's last launch, so the model
    adds no kernel for it). A marker stage (one task, which runs nothing)
    says so, so the launch compiles its own binary."""
    if plan.has_stage("adv"):
        return plan
    return replace(plan, stages=plan.stages + (Stage("adv", 1, 0),))


def fold_plan(plan: Plan, fold_in: bool, fold_out: bool) -> Plan:
    """Return ``plan`` with the attention norm folded across the layer
    boundary.

    With ``fold_out`` the launch has no xa: its join writes the next layer's
    input codes of the unnormalized ``y2 w``. With ``fold_in`` (the last
    launch folded its out) fmx publishes each row's rsqrt mean square of
    ``y2`` (``rsx``) and qkv scales its output by it. The plan's stages say
    which, so each case compiles its own binary.
    """
    if fold_in and not plan.has_stage("fmx"):
        raise ValueError("fold_in needs fmx: the front's mixes give the rsqrt")
    if fold_out and not plan.has_stage("xa"):
        raise ValueError("fold_out needs the next layer's boundary (xa)")
    stages = []
    for stage in plan.stages:
        if fold_out and stage.name in ("xn", "xa"):
            continue
        if fold_in and stage.name == "fmx":
            stage = replace(stage, writes=stage.writes + ("rsx",))
        if fold_in and stage.name in ("qkv", "iqw", "cpj"):
            stage = replace(stage, reads=stage.reads + ("rsx",))
        stages.append(stage)
    return replace(plan, stages=tuple(stages))


# The stages of each part of a launch (the entry's stages are the front's
# unless the launch ends with an Engram write).
_FRONT_STAGES = (
    "fmx",
    "xgs",
    "qkv",
    "qn",
    "kv",
    "wqb",
    "iqw",
    "iqb",
    "cpj",
    "cwr",
    "ctl",
    "isc",
    "isl",
    "ibm",
    "ibs",
    "imr",
)
_FFN_STAGES = (
    "att",
    "atc",
    "woa",
    "wob",
    "aput",
    "seam",
    "nrm",
    "router",
    "xq",
    "shu",
    "topk",
    "mix",
    "sha",
    "up",
    "shd",
    "down",
    "dcb",
    "red",
    "egt",
    "join",
    "xn",
    "xa",
    "ewk",
    "egg",
)


@gluon.constexpr_function
def _has_front(plan):
    p = plan.plan
    front_entry = p.has_stage("ent") and (
        not p.has_stage("egt") or p.has_stage(entry.TAIL_NAMES[0])
    )
    return any(p.has_stage(name) for name in _FRONT_STAGES) or front_entry


@gluon.constexpr_function
def _mix_region(plan):
    """The region the seam polls the attention mixes from: ``amx`` when
    the launch's front computes them (fmx, or the front's own entry), else
    "" (the seam loads them)."""
    p = plan.plan
    front_entry = p.has_stage("emx") and (
        not p.has_stage("egt") or p.has_stage(entry.TAIL_NAMES[0])
    )
    return "amx" if p.has_stage("fmx") or front_entry else ""


@gluon.constexpr_function
def _front_entry_c(plan):
    """Whether the front runs its own entry (``ent`` is not an Engram
    tail's, unless the tail's runs under entry.TAIL_NAMES)."""
    p = plan.plan
    return p.has_stage("ent") and (
        not p.has_stage("egt") or p.has_stage(entry.TAIL_NAMES[0])
    )


@gluon.constexpr_function
def _tail_entry(plan, i):
    """Name ``i`` of the tail entry's stages then regions (``entry.NAMES +
    entry.REGIONS``, or the TAIL_ sets past an entered front)."""
    names = entry.NAMES + entry.REGIONS
    if plan.plan.has_stage(entry.TAIL_NAMES[0]):
        names = entry.TAIL_NAMES + entry.TAIL_REGIONS
    return names[i]


@gluon.constexpr_function
def _has_ffn(plan):
    return any(plan.plan.has_stage(name) for name in _FFN_STAGES)


def _split(ops: tuple, runtime: bool) -> tuple[tuple, tuple]:
    """``ops``'s tensors (the kernel's runtime arguments) and its layout: a
    tensor's place among them, or ``("c", value)`` for any other field, which
    the kernel takes as a constant (a cache geometry, a stride: fixed for a
    server's lifetime). Fewer runtime arguments hold fewer SGPRs. With
    ``runtime`` the other fields are runtime arguments too."""
    tensors, layout = [], []
    for value in ops:
        if isinstance(value, torch.Tensor) or runtime:
            layout.append(len(tensors))
            tensors.append(value)
        else:
            layout.append(("c", value))
    return tuple(tensors), tuple(layout)


@gluon.constexpr_function
def _fields(layout):
    return len(layout)


@gluon.constexpr_function
def _is_constant(layout, i):
    return not isinstance(layout[i], int)


@gluon.constexpr_function
def _constant(layout, i):
    return layout[i][1]


@gluon.constexpr_function
def _place(layout, i):
    return layout[i]


@gluon.jit
def _args(tensors, LAYOUT: gl.constexpr):
    """The fields of an operand group from its tensors and layout
    (:func:`_split`)."""
    out = ()
    for i in gl.static_range(_fields(LAYOUT)):
        if _is_constant(LAYOUT, i):
            out = out + (_constant(LAYOUT, i),)
        else:
            out = out + (tensors[_place(LAYOUT, i)],)
    return out


@gluon.jit
def _front_part(
    mb,
    mbo,
    PLAN: gl.constexpr,
    OPS: gl.constexpr,
    RANK: gl.constexpr,
    bases,
    parity,
    front_ops,
    index_ops,
    select_ops,
    compress_ops,
    entry_ops,
    mix_ops,
    swa_page_stride,
    swa_pages,
    Q_EPS: gl.constexpr,
    KV_EPS: gl.constexpr,
    IQ_SCALE: gl.constexpr,
    SELECT_DIMS: gl.constexpr,
    COMPRESS_DIMS: gl.constexpr,
):
    """The front's stages of a launch (``gluon_deepseek_v41_layer_gfx950``
    gives the arguments)."""
    H: gl.constexpr = schedule.dims(PLAN).hidden
    G: gl.constexpr = schedule.grid(PLAN)
    ops = front.FrontOps(*_args(front_ops, OPS[0]))
    if schedule.has_stage(PLAN, "xgs"):
        # This rank started the launch: its last launch's stores are in.
        task, active = schedule.stage_task(PLAN, "xgs")
        if active:
            mb.stamp("xgs", trace.START)
            mb.raise_flag_peers("xgf", RANK)
            mb.stamp("xgs", trace.END)
        gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "fmx"):
        task, active = schedule.stage_task(PLAN, "fmx")
        if active:
            seam.mix_stage(
                mbo.row(task),
                task,
                seam.MixOps(*_args(mix_ops, OPS[5])),
                H,
                _RMS_EPS,
                _HC_EPS,
                "fmx",
                "sp",
                "amx",
                True,
            )
        gl.amd.hint.sched_barrier()
    # The front's own entry (an Engram tail's entry is the FFN part's).
    ENTRY: gl.constexpr = _front_entry_c(PLAN)
    if ENTRY:
        eops = entry.EntryOps(*_args(entry_ops, OPS[4]))
        task, active = schedule.stage_task(PLAN, "ent")
        if active:
            entry.ent_stage(mb, task, eops, H, False, "ent")
        gl.amd.hint.sched_barrier()
        if schedule.has_stage(PLAN, "exn"):
            task, active = schedule.stage_task(PLAN, "exn")
            if active:
                moe_input.nrm_stage(mb.row(task), H, _RMS_EPS, "exn", "esp", "ers")
            gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "exa")
        if active:
            moe_input.xa_stage(
                mb,
                task,
                eops,
                H,
                _RMS_EPS,
                "exa",
                "eyw",
                "eyf",
                "esp",
                "exf",
                "ers" if schedule.has_stage(PLAN, "exn") else "",
            )
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "emx")
        if active:
            seam.mix_stage(
                mb.row(task),
                task,
                eops,
                H,
                _RMS_EPS,
                _HC_EPS,
                "emx",
                "esp",
                "amx",
                False,
            )
        gl.amd.hint.sched_barrier()
    OWN: gl.constexpr = front.own_rows(PLAN)
    if schedule.has_stage(PLAN, "qkv"):
        task, rounds = schedule.stage_rounds(PLAN, "qkv")
        for i in range(rounds):
            front.qkv_stage(mb, task + i * G, ops, H, ENTRY, "qkv", RANK, OWN)
    gl.amd.hint.sched_barrier()
    # The CTA's first wqb task's weights issue past the qn / kv tasks (below),
    # under the wait on every row's q. Past one round (TP2) a task loads its
    # own. (A plan without wqb is a test's stage subset.)
    WQB_ON: gl.constexpr = schedule.has_stage(PLAN, "wqb")
    if WQB_ON:
        WQB: gl.constexpr = schedule.stage_tasks(PLAN, "wqb")
        wqb_task, wqb_rounds = schedule.stage_rounds(PLAN, "wqb")
    # With qn and kv on CTAs without a qkv task their wqb weights issue
    # first (front.wqb_early).
    WQB_EARLY: gl.constexpr = front.wqb_early(PLAN)
    if WQB_EARLY:
        wqb_wts = front.wqb_weights(
            gl.minimum(wqb_task, WQB - 1),
            ops,
            front.wqb_columns(schedule.rows(PLAN)),
            wqb_rounds > 0,
        )
    SPREAD: gl.constexpr = front.wqb_spread(PLAN)
    if SPREAD:
        # The spread tasks' weights (front.wqb_spread_weights) past the CTA's
        # qkv task and before its qn / kv task (up to 8 rows those CTAs run no
        # qkv task: their weights land before their polls). An attention core
        # CTA runs its task here too (the plain kernel runs it past its keys'
        # loads: core.att_keys).
        sp_first, sp_count = front.wqb_spread_cta(PLAN)
        sp_wts = front.wqb_spread_weights(PLAN, ops, sp_first, sp_count)
    if schedule.has_stage(PLAN, "qn"):
        task, active = schedule.stage_task(PLAN, "qn")
        if active:
            front.qn_stage(mb, RANK * OWN + task, ops, Q_EPS, "qn", OWN > 0)
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "kv"):
        task, active = schedule.stage_task(PLAN, "kv")
        if active:
            front.kv_stage(
                mb,
                RANK * OWN + task,
                ops,
                swa_page_stride,
                swa_pages,
                KV_EPS,
                "kv",
                True,
                OWN > 0,
                RANK,
            )
    gl.amd.hint.sched_barrier()
    if not SPREAD and WQB_ON and not WQB_EARLY:
        # Past the qn / kv tasks (their issue held those tasks ~2.5 us past
        # 8 rows, where their CTAs have wqb tasks). A CTA without a wqb task
        # loads none.
        wqb_wts = front.wqb_weights(
            gl.minimum(wqb_task, WQB - 1),
            ops,
            front.wqb_columns(schedule.rows(PLAN)),
            wqb_rounds > 0,
        )
    if schedule.has_stage(PLAN, "iqw"):
        iops = front.IndexOps(*_args(index_ops, OPS[1]), IQ_SCALE)
        task, active = schedule.stage_task(PLAN, "iqw")
        if active:
            front.iqw_stage(mb, task, iops, H, ENTRY, "iqw")
        gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "cpj"):
        cmp_ops = compress.CompressOps(
            *_args(compress_ops, OPS[3]),
            COMPRESS_DIMS[0],
            COMPRESS_DIMS[1],
            COMPRESS_DIMS[2],
        )
        task, active = schedule.stage_task(PLAN, "cpj")
        if active:
            compress.cpj_stage(mb, task, cmp_ops, H, ENTRY, "cpj")
        gl.amd.hint.sched_barrier()
    # Without a compressor (its pool goes in past wqb) a CTA with an iqb task
    # runs its isc tasks past it, before wqb: the attention core's selection
    # waits on every isc task of a row, wqb's query lands before it anyway.
    INDEX_ON: gl.constexpr = index.selects(PLAN, RANK)
    ISC_EARLY: gl.constexpr = (
        INDEX_ON
        and schedule.has_stage(PLAN, "iqb")
        and schedule.has_stage(PLAN, "isc")
        and not schedule.has_stage(PLAN, "cwr")
    )
    if schedule.has_stage(PLAN, "isc"):
        sops = index.SelectOps(
            *_args(select_ops, OPS[2]), SELECT_DIMS[0], SELECT_DIMS[1]
        )
    iqb_active = False
    if schedule.has_stage(PLAN, "iqb"):
        # The indexer's query before wqb: an index source's attention core
        # waits for the selection, which waits for this query.
        gl.amd.hint.sched_barrier()
        task, iqb_active = schedule.stage_task(PLAN, "iqb")
        if iqb_active:
            front.iqb_stage(mb, task, ops, iops, front.iqb_weights(task, iops), "iqb")
        gl.amd.hint.sched_barrier()
        if ISC_EARLY:
            if iqb_active:
                task, rounds = schedule.stage_rounds(PLAN, "isc")
                for i in range(rounds):
                    index.isc_stage(
                        mb, task + i * schedule.grid(PLAN), sops, False, RANK, "isc"
                    )
            gl.amd.hint.sched_barrier()
    # A compressor of a task a row (past 12 rows) runs its cwr tasks before
    # wqb, on CTAs without an isc task (``index.stages``): the scores' fresh
    # tasks wait on every row's cwr, and wqb's query lands before the
    # selection anyway. (A row's slices end on slice 0's late flag.)
    CWR_EARLY: gl.constexpr = (
        schedule.has_stage(PLAN, "cwr")
        and schedule.has_stage(PLAN, "isc")
        and schedule.stage_tasks(PLAN, "cwr") == schedule.rows(PLAN)
    )
    cwr_here = False
    if CWR_EARLY:
        cwr_task, cwr_rounds = schedule.stage_rounds(PLAN, "cwr")
        cwr_here = cwr_rounds > 0
        if cwr_here:
            gl.amd.hint.sched_barrier()
            for i in range(cwr_rounds):
                compress.cwr_stage(mb, cwr_task + i * G, cmp_ops, ops, "cwr")
            if schedule.has_stage(PLAN, "ctl") and schedule.has_stage(PLAN, "ibm"):
                # A candidate source keeps the tail writes here (its registers).
                gl.amd.hint.sched_barrier()
                task, active = schedule.stage_task(PLAN, "ctl")
                if active:
                    compress.ctl_stage(mb, task, cmp_ops, "ctl")
            gl.amd.hint.sched_barrier()
            if INDEX_ON:
                task, rounds = schedule.stage_rounds(PLAN, "isc")
                for i in range(rounds):
                    index.isc_stage(
                        mb, task + i * schedule.grid(PLAN), sops, True, RANK, "isc"
                    )
        gl.amd.hint.sched_barrier()
    if WQB_ON:
        if SPREAD:
            if sp_count > 0:
                front.wqb_spread_stage(
                    mb, sp_first, sp_count, ops, sp_wts, "wqb", OWN > 0
                )
        elif wqb_rounds > 0:
            front.wqb_stage(mb, wqb_task, ops, wqb_wts, "wqb", OWN > 0)
        gl.amd.hint.sched_barrier()
        if schedule.has_stage(PLAN, "kvc"):
            # The peers' rows' SWA records, from their owners' kv, past the
            # CTA's wqb task (they land as it runs).
            task, active = schedule.stage_task(PLAN, "kvc")
            if active:
                front.kvc_stage(
                    mb,
                    gl.where(task >= RANK * OWN, task + OWN, task),
                    ops,
                    swa_page_stride,
                    swa_pages,
                    "kvc",
                )
            gl.amd.hint.sched_barrier()
        if WQB > G and not SPREAD:
            for i in range(1, wqb_rounds):
                gl.amd.hint.sched_barrier()
                task = wqb_task + i * G
                front.wqb_stage(
                    mb,
                    task,
                    ops,
                    front.wqb_weights(
                        task, ops, front.wqb_columns(schedule.rows(PLAN))
                    ),
                    "wqb",
                    OWN > 0,
                )
    if schedule.has_stage(PLAN, "cwr") and not CWR_EARLY:
        gl.amd.hint.sched_barrier()
        task, rounds = schedule.stage_rounds(PLAN, "cwr")
        for i in range(rounds):
            compress.cwr_stage(mb, task + i * G, cmp_ops, ops, "cwr")
        if schedule.has_stage(PLAN, "ctl") and schedule.has_stage(PLAN, "ibm"):
            # A candidate source keeps the tail writes here (its registers).
            gl.amd.hint.sched_barrier()
            task, active = schedule.stage_task(PLAN, "ctl")
            if active:
                compress.ctl_stage(mb, task, cmp_ops, "ctl")
    if INDEX_ON and schedule.has_stage(PLAN, "isc"):
        gl.amd.hint.sched_barrier()
        # Past 32 rows of one-row groups isc takes two rounds (8 tasks a row).
        if not ((ISC_EARLY and iqb_active) or (CWR_EARLY and cwr_here)):
            task, rounds = schedule.stage_rounds(PLAN, "isc")
            for i in range(rounds):
                index.isc_stage(
                    mb,
                    task + i * schedule.grid(PLAN),
                    sops,
                    schedule.has_stage(PLAN, "cwr"),
                    RANK,
                    "isc",
                )
        gl.amd.hint.sched_barrier()
        if schedule.has_stage(PLAN, "isl"):
            task, rounds = schedule.stage_rounds(PLAN, "isl")
            for i in range(rounds):
                index.isl_stage(mb, task + i * schedule.grid(PLAN), sops, RANK, "isl")
        if schedule.has_stage(PLAN, "ibm"):
            gl.amd.hint.sched_barrier()
            task, rounds = schedule.stage_rounds(PLAN, "ibm")
            for i in range(rounds):
                index.ibm_stage(mb, task + i * schedule.grid(PLAN), sops, RANK, "ibm")
            gl.amd.hint.sched_barrier()
            task, active = schedule.stage_task(PLAN, "ibs")
            if active:
                index.ibs_stage(mb, task, sops, RANK, "ibs")
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "imr")
        if active:
            if schedule.is_peer(PLAN, "imf"):
                # The selection's flags (and a split one's outputs) go to
                # peer ranks.
                mbp = mailbox.Mailbox(
                    mb.scratch,
                    mb.tag,
                    PLAN,
                    mb.trace,
                    mailbox.load_peers(bases, RANK, parity, schedule.world(PLAN)),
                )
                index.imr_stage(mbp, task, sops, RANK, "imr")
            else:
                index.imr_stage(mb, task, sops, RANK, "imr")
    if schedule.has_stage(PLAN, "ctl") and not schedule.has_stage(PLAN, "ibm"):
        # The tail writes past the CTA's selection tasks: ctl waits for every
        # row's pool (cwr), and an isc task behind it on its CTA held up the
        # selection.
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "ctl")
        if active:
            compress.ctl_stage(mb, task, cmp_ops, "ctl")


@gluon.jit
def _ffn_part(
    mb,
    mbo,
    PLAN: gl.constexpr,
    OPS: gl.constexpr,
    RANK: gl.constexpr,
    seam_ops,
    norm_ops,
    router_ops,
    shared_ops,
    expert_ops,
    tail_ops,
    head_ops,
    core_ops,
    engram_ops,
    RMS_EPS_C: gl.constexpr,
    HC_EPS_C: gl.constexpr,
    CORE_DIMS: gl.constexpr,
    ENGRAM_EPS: gl.constexpr,
    select_ops,
    SELECT_DIMS: gl.constexpr,
):
    """The FFN launch's stages of a launch (``gluon_deepseek_v41_layer_gfx950``
    gives the arguments)."""
    D: gl.constexpr = schedule.dims(PLAN)
    H: gl.constexpr = D.hidden
    ops = seam.SeamOps(*_args(seam_ops, OPS[6]))
    nops = moe_input.NormOps(*_args(norm_ops, OPS[7]))
    rops = router.RouterOps(*_args(router_ops, OPS[8]))
    sops = shared.SharedOps(*_args(shared_ops, OPS[9]))
    eops = experts.ExpertOps(*_args(expert_ops, OPS[10]))
    tops = seam.TailOps(*_args(tail_ops, OPS[11]))
    hops = head.HeadOps(*_args(head_ops, OPS[12]))
    G: gl.constexpr = schedule.grid(PLAN)
    CORE: gl.constexpr = schedule.has_stage(PLAN, "att")
    if CORE:
        cops = core.CoreOps(
            *_args(core_ops, OPS[13]), CORE_DIMS[0], CORE_DIMS[1], CORE_DIMS[2]
        )
        task, rounds = schedule.stage_rounds(PLAN, "att")
        if schedule.has_stage(PLAN, "cwr") and schedule.has_stage(PLAN, "imr"):
            # A KV source's launch: its selection's logical rows tell the
            # core which rows the compressor may have written.
            sel = index.SelectOps(
                *_args(select_ops, OPS[2]), SELECT_DIMS[0], SELECT_DIMS[1]
            )
            for i in range(rounds):
                core.att_stage(mb, task + i * G, cops, "att", sel.rows_out, sel.RATIO)
        else:
            for i in range(rounds):
                core.att_stage(mb, task + i * G, cops, "att")
        gl.amd.hint.sched_barrier()
        task, rounds = schedule.stage_rounds(PLAN, "atc")
        for i in range(rounds):
            core.atc_stage(mb, task + i * G, cops, "atc")
        gl.amd.hint.sched_barrier()
    # A scheduling barrier between stages keeps each stage's loads and
    # registers in its own region: without them the scheduler interleaved
    # stages' code and the whole kernel spilled.
    INTER: gl.constexpr = D.inter
    if schedule.has_stage(PLAN, "woa"):
        task, active = schedule.stage_task(PLAN, "woa")
        if active:
            head.woa_stage(mb, task, hops, CORE, "woa")
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "wob")
        if active:
            head.wob_stage(mb, task, hops, H, RANK, "wob")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "aput"):
        task, active = schedule.stage_task(PLAN, "aput")
        if active:
            seam.aput_stage(mb, task, ops, H, RANK, "aput")
    gl.amd.hint.sched_barrier()
    # A runtime-true branch around seam (as around the front): the join
    # runs on seam's CTAs with the same index and address arithmetic, which
    # the compiler would otherwise keep live from seam to the join.
    if schedule.has_stage(PLAN, "seam") and gl.program_id(0) < schedule.grid(PLAN):
        task, active = schedule.stage_task(PLAN, "seam")
        if active:
            seam.seam_stage(mbo, task, ops, H, "seam", False, "", _mix_region(PLAN))
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "nrm"):
        task, active = schedule.stage_task(PLAN, "nrm")
        if active:
            moe_input.nrm_stage(mbo.row(task), H, RMS_EPS_C, "nrm")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "router"):
        task, active = schedule.stage_task(PLAN, "router")
        if active:
            router.router_stage(mbo, task, rops, nops, H, "router")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "xq"):
        task, active = schedule.stage_task(PLAN, "xq")
        if active:
            moe_input.xq_stage(mbo, task, nops, H, "xq", RANK)
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "shu"):
        task, rounds = schedule.stage_rounds(PLAN, "shu")
        for i in range(rounds):
            shared.shu_stage(mb, task + i * G, sops, H, INTER, "shu")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "topk"):
        task, active = schedule.stage_task(PLAN, "topk")
        if active:
            router.topk_stage(mbo.row(task), rops, H, "topk")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "join"):
        # A tail plan runs mix here (ORDER_TAIL), publishing for the join.
        if schedule.has_stage(PLAN, "mix"):
            task, active = schedule.stage_task(PLAN, "mix")
            if active:
                seam.mix_stage(
                    mbo.row(task),
                    task,
                    ops,
                    H,
                    RMS_EPS_C,
                    HC_EPS_C,
                    "mix",
                    "sp",
                    "fmx",
                    False,
                )
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "sha"):
        task, active = schedule.stage_task(PLAN, "sha")
        if active:
            shared.sha_stage(mb, task, INTER, "sha")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "up"):
        routed.routed_stages(mb, PLAN, eops, sops, H, INTER, RANK)
    elif schedule.has_stage(PLAN, "shd"):
        task, active = schedule.stage_task(PLAN, "shd")
        if active:
            shared.shd_stage(mb, task, sops, H, INTER, RANK, "shd")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "red"):
        task, active = schedule.stage_task(PLAN, "red")
        if active:
            experts.red_stage(mb, task, eops, H, "red")
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(PLAN, "egt"):
        # The Engram's gather needs no FFN result: it runs first.
        gops = engram.EngramOps(*_args(engram_ops, OPS[14]), ENGRAM_EPS)
        task, rounds = schedule.stage_rounds(PLAN, "egt")
        for i in range(rounds):
            engram.egt_stage(mb, task + i * G, gops, RANK, "egt")
        gl.amd.hint.sched_barrier()
        # wkv's share before the join: past the MoE every CTA streams its
        # weights (past its join task they took ~15 us a task at 6 rows).
        task, rounds = schedule.stage_rounds(PLAN, "ewk")
        for i in range(rounds):
            engram.ewk_stage(mb, task + i * G, gops, H, RANK, "ewk")
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, "join")
        if active:
            seam.seam_stage(mbo, task, tops, H, "join", True, ".wt", "")
        gl.amd.hint.sched_barrier()
        task, rounds = schedule.stage_rounds(PLAN, "egg")
        for i in range(rounds):
            engram.egg_stage(mbo, mb, task + i * G, gops, H, "egg")
        gl.amd.hint.sched_barrier()
        # The next layer's attention entry, from the Engram's streams.
        nops = entry.EntryOps(
            tops.res_out,
            tops.pre_out,
            tops.fn,
            tops.hc_scale,
            tops.hc_base,
            tops.norm_w,
            tops.pre_out,
            tops.post_out,
            tops.comb_out,
            tops.x_out,
            tops.x8_out,
            tops.x8s_out,
        )
        # Past an entered front the tail's entry runs under entry.TAIL_*.
        N_ENT: gl.constexpr = _tail_entry(PLAN, 0)
        N_EXN: gl.constexpr = _tail_entry(PLAN, 1)
        N_EXA: gl.constexpr = _tail_entry(PLAN, 2)
        N_EMX: gl.constexpr = _tail_entry(PLAN, 3)
        R_YW: gl.constexpr = _tail_entry(PLAN, 4)
        R_YF: gl.constexpr = _tail_entry(PLAN, 5)
        R_SP: gl.constexpr = _tail_entry(PLAN, 6)
        R_XF: gl.constexpr = _tail_entry(PLAN, 7)
        R_RS: gl.constexpr = _tail_entry(PLAN, 8)
        task, active = schedule.stage_task(PLAN, N_ENT)
        if active:
            entry.ent_stage(mbo, task, nops, H, True, N_ENT, R_YW, R_YF, R_SP)
        gl.amd.hint.sched_barrier()
        if schedule.has_stage(PLAN, N_EXN):
            task, active = schedule.stage_task(PLAN, N_EXN)
            if active:
                moe_input.nrm_stage(mbo.row(task), H, RMS_EPS_C, N_EXN, R_SP, R_RS)
            gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, N_EXA)
        if active:
            moe_input.xa_stage(
                mbo,
                task,
                nops,
                H,
                RMS_EPS_C,
                N_EXA,
                R_YW,
                R_YF,
                R_SP,
                R_XF,
                R_RS if schedule.has_stage(PLAN, N_EXN) else "",
            )
        gl.amd.hint.sched_barrier()
        task, active = schedule.stage_task(PLAN, N_EMX)
        if active:
            seam.mix_stage(
                mbo.row(task),
                task,
                nops,
                H,
                RMS_EPS_C,
                HC_EPS_C,
                N_EMX,
                R_SP,
                "",
                False,
            )
    elif schedule.has_stage(PLAN, "join"):
        task, active = schedule.stage_task(PLAN, "join")
        if active:
            seam.seam_stage(mbo, task, tops, H, "join", True, "", "")
        gl.amd.hint.sched_barrier()
        if schedule.has_stage(PLAN, "xn"):
            task, active = schedule.stage_task(PLAN, "xn")
            if active:
                moe_input.nrm_stage(mbo.row(task), H, RMS_EPS_C, "xn", "sp2", "rs2")
            gl.amd.hint.sched_barrier()
        if schedule.has_stage(PLAN, "xa"):
            task, active = schedule.stage_task(PLAN, "xa")
            if active:
                moe_input.xa_stage(
                    mbo,
                    task,
                    tops,
                    H,
                    RMS_EPS_C,
                    "xa",
                    "yw2",
                    "yflag2",
                    "sp2",
                    None,
                    "rs2" if schedule.has_stage(PLAN, "xn") else "",
                )
        if schedule.has_stage(PLAN, "xex"):
            gl.amd.hint.sched_barrier()
            task, rounds = schedule.stage_rounds(PLAN, "xex")
            for i in range(rounds):
                seam.xex_stage(mb, task + i * G, tops, H, RANK, "xex")
        if schedule.has_stage(PLAN, "xet"):
            gl.amd.hint.sched_barrier()
            task, rounds = schedule.stage_rounds(PLAN, "xet")
            for i in range(rounds):
                seam.xex_stage(mb, task + i * G, tops, H, RANK, "xet")
        if schedule.has_stage(PLAN, "xey"):
            gl.amd.hint.sched_barrier()
            task, rounds = schedule.stage_rounds(PLAN, "xey")
            for i in range(rounds):
                seam.xex_stage(mb, task + i * G, tops, H, RANK, "xey")
    elif schedule.has_stage(PLAN, "mix"):
        task, active = schedule.stage_task(PLAN, "mix")
        if active:
            seam.mix_stage(
                mb.row(task),
                task,
                ops,
                H,
                RMS_EPS_C,
                HC_EPS_C,
                "mix",
                "sp",
                "",
                False,
            )


# ``layer``, ``parity`` and the SWA cache's geometry are runtime values: one
# binary serves every layer and both peer copies (an integer argument of 1
# would otherwise specialize).
@gluon.jit(do_not_specialize=["layer", "parity", "swa_page_stride", "swa_pages"])
def gluon_deepseek_v41_layer_gfx950(
    scratch,
    step,
    layer,
    bases,
    parity,
    front_ops,
    index_ops,
    select_ops,
    compress_ops,
    entry_ops,
    mix_ops,
    swa_page_stride,
    swa_pages,
    seam_ops,
    norm_ops,
    router_ops,
    shared_ops,
    expert_ops,
    tail_ops,
    head_ops,
    core_ops,
    engram_ops,
    trace_buf,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    OPS: gl.constexpr,
    Q_EPS: gl.constexpr,
    KV_EPS: gl.constexpr,
    IQ_SCALE: gl.constexpr,
    SELECT_DIMS: gl.constexpr,
    COMPRESS_DIMS: gl.constexpr,
    CORE_DIMS: gl.constexpr,
    ENGRAM_EPS: gl.constexpr,
):
    """One rank's launch of ``PLAN``: a layer (``layer_plan``), its front
    alone (``front_plan``) or its FFN launch alone (``ffn_plan``). Every CTA
    runs its tasks of each stage in plan order, and the stages pass data
    through the mailbox.

    Args:
        scratch: int64 mailbox pairs (on the group's symmetric heap for a
            plan of world > 1: peer ranks write their partials into it);
            nothing clears it.
        step: int32 [1] device step counter; with layer, it tags this
            launch's mailbox flags.
        layer: The layer slot of the launch tag.
        bases: int64 [world] symmetric heap bases of the group (unread at
            world 1).
        parity: The peer regions' copy of this launch (0 or 1).
        front_ops, index_ops, select_ops, compress_ops, entry_ops, mix_ops,
        swa_page_stride, swa_pages: The front's operands
            (``FrontArgs``); placeholders without a front.
        seam_ops, norm_ops, router_ops, shared_ops, expert_ops, tail_ops,
        head_ops, core_ops, engram_ops: The FFN launch's operands
            (``FfnArgs``); placeholders without one.
        trace_buf: None, or int64 [grid, trace.EVENTS, num_warps] stage
            timestamps.
        PLAN: The plan key (``Plan.key``): the stages, their tasks and the
            mailbox layout.
        RANK: This rank in the group.
        OPS: Every operand group's layout (``_split``): its tensors' places
            among the group's runtime argument, and its other fields as
            constants, in the order of the groups above.
        Q_EPS, KV_EPS, IQ_SCALE, SELECT_DIMS, COMPRESS_DIMS: The front's
            constants (``FrontArgs``).
        CORE_DIMS, ENGRAM_EPS: The FFN launch's constants (``FfnArgs``).
    """
    table = trace.allocate(trace_buf)
    W: gl.constexpr = schedule.world(PLAN)
    # One CTA an XCD (the last 8) reads the code into its XCD's L2: a layer's
    # weights streamed through it since the last launch.
    if gl.program_id(0) >= gl.num_programs(0) - 8:
        mailbox.warm_code(320 * 1024)
    TOKPAR: gl.constexpr = schedule.token_parallel(PLAN)
    if TOKPAR:
        # Token parallel: one mailbox with the peers for every stage, and
        # the view of the rank's own rows (the per-row stages').
        tag = mailbox.launch_tag(step, layer)
        peers = mailbox.load_peers(bases, RANK, parity, W)
        mb = mailbox.Mailbox(scratch, tag, PLAN, table, peers)
        mbo = mailbox.Mailbox(
            scratch + RANK * schedule.owner_rows(PLAN) * schedule.row_pairs(PLAN),
            tag,
            schedule.own_plan(PLAN),
            table,
            peers,
        )
        if _has_front(PLAN) and layer < 1 << 30:
            _front_part(
                mb,
                mbo,
                PLAN,
                OPS,
                RANK,
                bases,
                parity,
                front_ops,
                index_ops,
                select_ops,
                compress_ops,
                entry_ops,
                mix_ops,
                swa_page_stride,
                swa_pages,
                Q_EPS,
                KV_EPS,
                IQ_SCALE,
                SELECT_DIMS,
                COMPRESS_DIMS,
            )
        gl.amd.hint.sched_barrier()
        _ffn_part(
            mb,
            mbo,
            PLAN,
            OPS,
            RANK,
            seam_ops,
            norm_ops,
            router_ops,
            shared_ops,
            expert_ops,
            tail_ops,
            head_ops,
            core_ops,
            engram_ops,
            _RMS_EPS,
            _HC_EPS,
            CORE_DIMS,
            ENGRAM_EPS,
            select_ops,
            SELECT_DIMS,
        )
    elif _has_front(PLAN):
        # The front's mailbox has no peers (an index source's imr loads
        # them), and the FFN part loads its tag and peers itself, so neither
        # lives through the front.
        # A runtime-true branch around the front: the front's code then
        # dominates none of the FFN part's, so the compiler does not reuse
        # its index and address arithmetic there (keeping it live across).
        if layer < 1 << 30:
            fmb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, layer), PLAN, table)
            _front_part(
                fmb,
                fmb,
                PLAN,
                OPS,
                RANK,
                bases,
                parity,
                front_ops,
                index_ops,
                select_ops,
                compress_ops,
                entry_ops,
                mix_ops,
                swa_page_stride,
                swa_pages,
                Q_EPS,
                KV_EPS,
                IQ_SCALE,
                SELECT_DIMS,
                COMPRESS_DIMS,
            )
        gl.amd.hint.sched_barrier()
    if _has_ffn(PLAN) and not TOKPAR:
        tag = mailbox.launch_tag(step, layer)
        if W > 1:
            peers = mailbox.load_peers(bases, RANK, parity, W)
            mb = mailbox.Mailbox(scratch, tag, PLAN, table, peers)
        else:
            mb = mailbox.Mailbox(scratch, tag, PLAN, table)
        _ffn_part(
            mb,
            mb,
            PLAN,
            OPS,
            RANK,
            seam_ops,
            norm_ops,
            router_ops,
            shared_ops,
            expert_ops,
            tail_ops,
            head_ops,
            core_ops,
            engram_ops,
            _RMS_EPS,
            _HC_EPS,
            CORE_DIMS,
            ENGRAM_EPS,
            select_ops,
            SELECT_DIMS,
        )
    trace.flush(table, trace_buf)


class FrontArgs(NamedTuple):
    """A launch's front operands.

    Args:
        front_ops: ``front.FrontOps``'s fields in order.
        swa_page_stride: Bytes between pages of the SWA cache
            (``front_ops``'s ``swa``).
        swa_pages: Pages of the SWA cache.
        q_eps: The q norm's epsilon.
        kv_eps: The kv norm's epsilon.
        index_ops: ``front.IndexOps``'s tensor fields in order for a plan
            with the indexer's query, else None.
        select_ops: ``index.SelectOps``'s fields but the last two, in order,
            for a plan with the selection, else None.
        compress_ops: ``compress.CompressOps``'s fields but the last three,
            in order, for a plan with the compressor, else None.
        entry_ops: ``entry.EntryOps``'s fields in order for a plan from the
            residual streams (``front_ops``'s input codes are its outputs),
            else None.
        mix_ops: ``seam.MixOps``'s fields in order for a plan with the mixes
            (``mixes``), else None.
        iq_scale: The indexer's head weight scale (with ``index_ops``).
        select_dims: ``index.SelectOps``'s ``(CAND, RATIO)``.
        compress_dims: ``compress.CompressOps``'s ``(RATIO, EPS, K_EPS)``.
    """

    front_ops: tuple
    swa_page_stride: int
    swa_pages: int
    q_eps: float
    kv_eps: float
    index_ops: tuple | None = None
    select_ops: tuple | None = None
    compress_ops: tuple | None = None
    entry_ops: tuple | None = None
    mix_ops: tuple | None = None
    iq_scale: float = 0.0
    select_dims: tuple[int, int] = (-1, 1)
    compress_dims: tuple[int, float, float] = (0, 0.0, 0.0)


class FfnArgs(NamedTuple):
    """A launch's FFN operands.

    Args:
        seam_ops: ``seam.SeamOps``'s fields in order.
        norm_ops: ``moe_input.NormOps``'s fields in order.
        router_ops: ``router.RouterOps``'s fields in order.
        shared_ops: ``shared.SharedOps``'s fields in order.
        expert_ops: ``experts.ExpertOps``'s fields in order.
        tail_ops: ``seam.TailOps``'s fields in order, for a plan with the
            next layer's boundary; None for another plan.
        head_ops: ``head.HeadOps``'s fields in order, for a plan that starts
            from the attention output (``proj``); None for another plan.
        core_ops: ``core.CoreOps``'s fields in order (the last three, its
            constants, become compile-time), for a plan that starts from the
            rotated query (``core_widths``); None for another plan.
        engram_ops: ``engram.EngramOps``'s fields in order (the last, its
            epsilon, becomes compile-time), for a plan with the next layer's
            Engram write (``engram_tail``); None for another plan.
    """

    seam_ops: tuple
    norm_ops: tuple
    router_ops: tuple
    shared_ops: tuple
    expert_ops: tuple
    tail_ops: tuple | None = None
    head_ops: tuple | None = None
    core_ops: tuple | None = None
    engram_ops: tuple | None = None


def unread_tail_ops(seam_ops: tuple, norm_ops: tuple) -> tuple:
    """``tail_ops`` for a plan without the next layer's boundary (unread)."""
    res, fn, scale, base = seam_ops[1], seam_ops[5], seam_ops[6], seam_ops[7]
    return (
        *(res, fn, scale, base, norm_ops[0], res, *seam_ops[9:]),
        *(res, res, res, res, res),
    )


def unread_head_ops(seam_ops: tuple) -> tuple:
    """``head_ops`` for a plan that starts from aput (unread)."""
    part = seam_ops[0]
    return (part, 0, part, part, part, part)


# The per-row fields of the operand groups a token-parallel launch's own
# rows' stages read (SeamOps, TailOps, MixOps).
_SEAM_ROWS = (0, 1, 2, 3, 4, 8, 9, 10, 11)
_TAIL_ROWS = (0, 5, 6, 7, 8, 9, 10, 11, 12, 13)
_MIX_ROWS = (2, 3, 4, 5)
# EngramOps' per-row tensors egg reads (the mask, the streams); egt reads
# every row's hashes.
_ENGRAM_ROWS = (2, 14)


def _own_rows(ops: tuple, fields: tuple[int, ...], rows: int, first: int) -> tuple:
    """``ops`` with its per-row tensors ``fields`` from row ``first`` (a
    1-D tensor holds ``numel / rows`` values a row)."""
    out = list(ops)
    for i in fields:
        t = out[i]
        if t.dim() > 1 and t.shape[0] == rows:
            out[i] = t[first:]
        else:
            out[i] = t[first * (t.numel() // rows) :]
    return tuple(out)


def launch_gluon_deepseek_v41_layer_gfx950(
    plan: Plan,
    scratch: torch.Tensor,
    step: torch.Tensor,
    layer: int,
    bases: torch.Tensor | None,
    parity: int,
    rank: int,
    front_args: FrontArgs | None,
    ffn_args: FfnArgs | None,
    trace_buf: torch.Tensor | None,
    warmup: bool = False,
    kernel=None,
) -> None:
    """Run one launch of ``plan`` on this rank (with ``warmup``, compile
    and load its binary only), by ``kernel`` (default
    ``gluon_deepseek_v41_layer_gfx950``; a variant's kernel of the same
    arguments, e.g. ``plain.gluon_deepseek_v41_plain_gfx950``).

    Args:
        plan: A plan from ``layer_plan``, ``front_plan`` or ``ffn_plan``.
        scratch: int64 mailbox pairs, at least ``plan.scratch_pairs``; on
            the group's symmetric heap for a plan of world > 1.
        step: int32 ``[1]`` device step counter.
        layer: The layer slot of the launch tag (``< plan.LAYER_SLOTS``).
        bases: int64 ``[world]`` symmetric heap bases (``IrisGroup.bases``);
            None at world 1.
        parity: The peer regions' copy of this launch (0 or 1); it alternates
            from one launch to the next on every rank.
        rank: This rank in the TP group.
        front_args: The front's operands for a plan with a front, else None.
        ffn_args: The FFN launch's operands for a plan with one, else None.
        trace_buf: None, or int64 ``[grid, trace.EVENTS, num_warps]``.
        warmup: Compile and load the binary without launching it (the
            operands' values are unread).
    """
    if plan.token_parallel:
        # The own rows' stages read and write the rank's rows from row 0.
        first = rank * (plan.rows // plan.world)
        if front_args is not None and front_args.mix_ops is not None:
            front_args = front_args._replace(
                mix_ops=_own_rows(front_args.mix_ops, _MIX_ROWS, plan.rows, first)
            )
        ffn_args = ffn_args._replace(
            seam_ops=_own_rows(ffn_args.seam_ops, _SEAM_ROWS, plan.rows, first),
            tail_ops=_own_rows(ffn_args.tail_ops, _TAIL_ROWS, plan.rows, first),
        )
        if ffn_args.engram_ops is not None:
            ffn_args = ffn_args._replace(
                engram_ops=_own_rows(
                    ffn_args.engram_ops, _ENGRAM_ROWS, plan.rows, first
                )
            )
    unread = (scratch,)
    if front_args is None:
        front = (unread,) * 6 + (0, 0)
        front_consts = (0.0, 0.0, 0.0, (-1, 1), (0, 0.0, 0.0))
    else:
        a = front_args
        front = (
            a.front_ops,
            *(
                ops if ops is not None else unread
                for ops in (
                    a.index_ops,
                    a.select_ops,
                    a.compress_ops,
                    a.entry_ops,
                    a.mix_ops,
                )
            ),
            a.swa_page_stride,
            a.swa_pages,
        )
        front_consts = (
            a.q_eps,
            a.kv_eps,
            a.iq_scale,
            tuple(a.select_dims),
            tuple(a.compress_dims),
        )
    if ffn_args is None:
        ffn = (unread,) * 9
        ffn_consts = ((0, 0, 0.0), 0.0)
    else:
        a = ffn_args
        engram_ops, engram_eps = unread, 0.0
        if a.engram_ops is not None:
            engram_ops, engram_eps = a.engram_ops[:-1], a.engram_ops[-1]
        core_ops, core_dims = unread, (0, 0, 0.0)
        if a.core_ops is not None:
            core_ops, core_dims = a.core_ops[:-3], tuple(a.core_ops[-3:])
        ffn = (
            a.seam_ops,
            a.norm_ops,
            a.router_ops,
            a.shared_ops,
            a.expert_ops,
            (
                a.tail_ops
                if a.tail_ops is not None
                else unread_tail_ops(a.seam_ops, a.norm_ops)
            ),
            a.head_ops if a.head_ops is not None else unread_head_ops(a.seam_ops),
            core_ops,
            engram_ops,
        )
        ffn_consts = (core_dims, engram_eps)
    # The groups' tensors as runtime arguments, their other fields as
    # constants (front: 6 groups, then the SWA geometry; FFN: 9 groups).
    # The selection's geometry stays a runtime value: as constants its loops
    # unroll and spill. The compressor's, the attention core's and the
    # Engram's geometry (caches, tables, a hash-id view) stay runtime values
    # too: a binary compiled ahead from placeholders then serves them.
    groups = [
        _split(ops, i in (2, 3, 13, 14)) for i, ops in enumerate((*front[:6], *ffn))
    ]
    tensors = [g[0] for g in groups]
    args = (
        scratch,
        step,
        layer,
        bases if bases is not None else step,
        parity,
        *tensors[:6],
        *front[6:],
        *tensors[6:],
        trace_buf,
        plan.key,
        rank,
        tuple(g[1] for g in groups),
        *front_consts,
        *ffn_consts,
    )
    kernel = gluon_deepseek_v41_layer_gfx950 if kernel is None else kernel
    if warmup:
        compile_ahead(
            kernel,
            *args,
            num_warps=NUM_WARPS,
            **extern_compile_options(),
        )
        return
    kernel[(plan.grid,)](*args, num_warps=NUM_WARPS, **extern_compile_options())


def launch_gluon_deepseek_v41_ffn_gfx950(
    plan: Plan,
    scratch: torch.Tensor,
    step: torch.Tensor,
    layer: int,
    bases: torch.Tensor,
    parity: int,
    rank: int,
    seam_ops: tuple,
    norm_ops: tuple,
    router_ops: tuple,
    shared_ops: tuple,
    expert_ops: tuple,
    trace_buf: torch.Tensor | None,
    tail_ops: tuple | None = None,
    head_ops: tuple | None = None,
    core_ops: tuple | None = None,
    engram_ops: tuple | None = None,
) -> None:
    """Run one FFN launch of ``plan`` (``ffn_plan``) on this rank: the
    launch of a layer without its front (``launch_gluon_deepseek_v41_layer_gfx950``
    with ``FfnArgs``)."""
    launch_gluon_deepseek_v41_layer_gfx950(
        plan,
        scratch,
        step,
        layer,
        bases,
        parity,
        rank,
        None,
        FfnArgs(
            seam_ops,
            norm_ops,
            router_ops,
            shared_ops,
            expert_ops,
            tail_ops,
            head_ops,
            core_ops,
            engram_ops,
        ),
        trace_buf,
    )


def launch_gluon_deepseek_v41_front_gfx950(
    plan: Plan,
    scratch: torch.Tensor,
    step: torch.Tensor,
    layer: int,
    front_ops: tuple,
    index_ops: tuple | None,
    select_ops: tuple | None,
    compress_ops: tuple | None,
    entry_ops: tuple | None,
    swa_page_stride: int,
    swa_pages: int,
    q_eps: float,
    kv_eps: float,
    iq_scale: float,
    select_dims: tuple[int, int],
    compress_dims: tuple[int, float, float],
    trace_buf: torch.Tensor | None,
    mix_ops: tuple | None,
) -> None:
    """Run one attention front launch of ``plan`` (``front_plan``) on this
    rank: a layer's front alone (``launch_gluon_deepseek_v41_layer_gfx950``
    with ``FrontArgs``); it exchanges nothing with other ranks."""
    launch_gluon_deepseek_v41_layer_gfx950(
        plan,
        scratch,
        step,
        layer,
        None,
        0,
        0,
        FrontArgs(
            front_ops,
            swa_page_stride,
            swa_pages,
            q_eps,
            kv_eps,
            index_ops,
            select_ops,
            compress_ops,
            entry_ops,
            mix_ops,
            iq_scale,
            select_dims,
            compress_dims,
        ),
        None,
        trace_buf,
    )
