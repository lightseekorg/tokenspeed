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

"""QSA full-attention decode stages (TokenSpeed ``Qwen4ExpAttentionDecoderLayer``
with its ``QSAIndexer``, one token at position ``L`` per row).

Each Q1 task serves every row of the launch, so Q1 reads each weight once.
Q2 and Q4-Q6 run one row per task. There, ``mb`` is the view of that row, and
the per-step operands (``seq_len``, ``positions``, page tables) are that row's:
the positions and the staging have one entry a row, the lengths and the
page tables one a request (a row's length is its request's, less the tokens
of the request that follow the row's).

The plan's dimensions (``dims.QsaDims``) give ``HEADS`` query heads of 256
over 2 KV heads (``GROUP`` query heads each) and ``HIDDEN`` (Qwen3.8 Flash
Next: 24, 12, 2560; Qwen4-35B-A3B: 16, 8, 2048).

* projection (Q1), ``QKV_N / 64 + 10`` tasks of 64 rows: ``qkv_proj``
  (``[q | gate]`` per head, then k and v: ``QKV_N = 512 (HEADS + 2)`` rows)
  and ``index_qk_proj`` (4 index q heads, then the index key), BF16 weights
  (``128 HIDDEN`` bytes a task) or weight-only FP8 ones (E4M3 rows widened
  to BF16, each FP32 sum times its row scale) on the BF16 mixed row, BF16
  out.
* prologue (Q2), ``HEADS + 7`` tasks:
  - ``HEADS`` q heads and 2 k heads: Gemma RMS norm (``1 + w`` in FP32), then NeoX
    MRoPE on dims 0-63 of the FP32 normed values. A k task also writes the
    rotated k and the raw v to the KV cache slot of position ``L``, each
    rounded once to the cache dtype (BF16, or FP8 E4M3 at unit scale).
  - 4 index q heads: Gemma RMS norm with the BF16 ``1 + w``, then MRoPE.
  - the index key: writes the raw key to its recent ring slot (and the
    group's rope position at a group start). When ``L`` completes a 4-token
    block, the task mean-pools the raw keys of the block. Then it normalizes
    the result, rotates it at the group start and stores the compressed key.
* block scores (Q3), ``SCORE_TASKS`` tasks a launch: ``sum_h relu(q_h .
  k_b)`` of every complete block of a request, only when there are more
  than ``TOPK_BLOCKS``. The rows come in groups of up to ``SCORE_ROWS`` rows
  of a request, which share each key tile (one MFMA of their 16 index
  heads). The tasks share out the blocks of all groups evenly
  (:func:`score_stage`).
* top-k (Q4), a task per chunk of up to ``SELECT_CHUNK`` blocks
  (``QsaDims.select_chunks`` a row; :func:`topk_stage` sizes the chunks): the ``TOPK_BLOCKS`` best blocks of the
  row, in ascending order (TokenSpeed's selection). A tie goes to the lower
  block. Each task polls the scores of its chunk once into LDS and runs up
  to four 8-bit radix passes there. In a context of more than one chunk,
  the chunks run each pass together: every chunk publishes its digit counts
  and takes the digit from the sum of all chunks' counts, so all of them
  end with the row's threshold, and with the selected blocks of the chunks
  before them. Each chunk then publishes its own selected blocks at their
  places in the selection: no task reads another's keys.
* attention (Q5), ``KV_HEADS * SPLITS`` tasks: the attended tokens are the
  tokens of the selected blocks, then the tokens of the partial block. An
  FP8 cache's K / V widen to BF16 (exact), as the regular sparse kernel
  reads them; BF16 MFMAs either way. Split
  ``s`` takes tokens ``SPLIT_TOKENS * s ..`` (:func:`used_splits`), so the
  splits past the tokens have no work. Each task of a used split publishes
  its FP32 ``acc / l`` and base-2 ``lse`` for the ``GROUP`` q heads of its
  KV head.
* merge (Q6), ``2 HEADS`` tasks of 128 dims of a head: LSE merge of the used splits,
  BF16, then ``bf16(a * sigmoid(gate))`` published as BF16 for ``o_proj``.

The current token's k and v come from mailboxes, not from the cache. The
cache write of another CTA in the same launch need not be visible yet.

A launch can verify ``Plan.chain`` tokens per request (TokenSpeed's MTP
verify). Each row is one token, at its own ``seq_len``. Every value that a
token of this launch produced comes from the row of that token:

* the members and the first position of a compression block (Q2),
* the compressed key of a block that an earlier token completed (Q3),
* the k / v of the earlier tokens of the request (Q5).

The launch writes the KV and compressed caches as in decode. The index key
goes to the verify staging of TokenSpeed instead of the recent ring.
TokenSpeed fills the recent ring for the accepted tokens.

An MTP draft step (one row per request) stages its index key in the QSA
indexer's draft scratch instead of the ring, tagged with its position. A
block member that an earlier draft step staged comes from there.

The prefix launch of an MTP draft's first step (``accepted``) is the one
launch of chained rows that writes the ring. A ring page holds one block's
keys and rope position, so the rows after a block's last row write over what
that row reads for its compressed key (the block's members before the
launch, the block's rope position). No order holds between the rows' tasks,
so the block's last row makes those writes itself, after its reads
(:func:`_ring_ahead`).
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import (
    bf16,
    mailbox,
    mx,
    schedule,
    trace,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp import dims as _dims
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp.dims import EPS

KV_HEADS = gl.constexpr(2)
HEAD = gl.constexpr(_dims.QSA_HEAD)
IDX_HEADS = gl.constexpr(4)
IDX_DIM = gl.constexpr(128)
ROWS = gl.constexpr(_dims.TILE_ROWS)  # projection rows of a Q1 task
ROT_HALF = gl.constexpr(32)  # NeoX pairs (i, i + 32) over the 64 rotary dims
COMPRESS = gl.constexpr(_dims.INDEX_COMPRESS)
TOPK_BLOCKS = gl.constexpr(512)
# The blocks of the longest context (``QsaDims.max_blocks``) size the score
# region, Q4's chunks per row (``QsaDims.select_chunks``) and the pages of
# compressed keys (64 blocks each) that a Q3 task's run spans
# (``QsaDims.score_pages``).
SELECT_CHUNK = gl.constexpr(_dims.SELECT_CHUNK)  # blocks of a Q4 task
SELECT_TILE = gl.constexpr(4096)  # keys per pass of the select loops
# Q4's chunks shrink with the context, so a row's blocks spread over all of
# its tasks: a chunk is SELECT_SMALL blocks (one tile of that many keys)
# while they hold the row, then SELECT_TILE, then SELECT_CHUNK blocks.
SELECT_SMALL = gl.constexpr(1024)
HIST_COPIES = gl.constexpr(16)  # radix histogram copies (see _radix_select)
SCORE_TASKS = gl.constexpr(_dims.SCORE_TASKS)  # Q3 tasks a launch: every CTA
SCORE_CHUNK = gl.constexpr(128)  # blocks of a Q3 key tile (32 KB of keys)
# Key tiles a Q3 task has in flight. One tile at a time left the task
# waiting on every tile's loads (512k tokens, 8 draft rows: 80 us of Q3
# against 63 us with two). A third tile in flight measured no faster.
SCORE_AHEAD = gl.constexpr(2)
# Rows of one request a Q3 task scores together: their 4 index heads each
# fill the 16 rows of one MFMA, which reads each key tile once for them.
SCORE_ROWS = gl.constexpr(4)
SPLITS = gl.constexpr(32)
TILE = gl.constexpr(16)
# The tokens of a split. 17 splits hold the most attended tokens,
# COMPRESS * TOPK_BLOCKS + COMPRESS - 1. A split that holds every token
# it can makes few splits to publish and merge: a merge task polls 1 KiB
# per split.
SPLIT_TOKENS = gl.constexpr(128)
ATTN_TASKS = gl.constexpr(64)  # KV_HEADS * SPLITS
assert int(SPLITS) * int(SPLIT_TOKENS) >= int(COMPRESS) * (int(TOPK_BLOCKS) + 1) - 1
# Q6 runs at least this many rows of merge tasks at once (see merge_rows).
MERGE_ROWS = 2
QK_SCALE = gl.constexpr(0.09016844005556021)  # HEAD ** -0.5 * log2(e)


def merge_rows(dims: _dims.QsaDims, rows: int) -> int:
    """The rows of merge tasks Q6 runs at once: those whose tasks fit on the
    CTAs C1 does not run on (2 rows fit before C1's), so C1's weights stream
    while Q6 runs. A task of a plan with more rows merges one task of each
    further row too, in turn: each turn is a hop of the launch's chain."""
    return min(
        rows, max(MERGE_ROWS, (_dims.GRID - dims.column_tasks) // dims.merge_tasks)
    )


def write_regions(dims: _dims.QsaDims) -> tuple[tuple[str, int], ...]:
    """The mailbox regions of Q1 and Q2 (:func:`write_stages`)."""
    return (
        ("qp", dims.proj_n // 2),  # BF16 pairs of the projections
        ("qn", dims.heads * int(HEAD) // 2),  # normed, rotated q (BF16 pairs)
        ("kn", int(KV_HEADS * HEAD) // 2),  # normed, rotated k of the token
        ("iq", int(IDX_HEADS * IDX_DIM) // 2),  # normed, rotated index q
        ("ck", int(IDX_DIM) // 2),  # compressed key the token completes
    )


def regions(dims: _dims.QsaDims) -> tuple[tuple[str, int], ...]:
    """The mailbox regions of Q1 to Q6."""
    return write_regions(dims) + (
        ("isc", dims.max_blocks),  # FP32 block scores
        # The Q4 chunks' radix digit counts [pass, chunk, 128] (two bins a
        # word), and the selected block ids.
        ("sh", 4 * dims.select_chunks * 128),
        ("sel", int(TOPK_BLOCKS)),
        # FP32 split outputs [split, kv head, head, dim], split base-2 LSE
        # [split, head], and BF16 pairs of the gated attention output.
        ("part", int(SPLITS * HEAD) * dims.heads),
        ("lse", int(SPLITS) * dims.heads),
        ("obf", dims.heads * int(HEAD) // 2),
    )


def prologue_tasks(dims: _dims.QsaDims) -> int:
    """Q2 tasks a row: the q heads, 2 k heads, 4 index q heads, the index
    key."""
    return dims.heads + int(KV_HEADS) + int(IDX_HEADS) + 1


def score_groups(rows: int, chain: int) -> int:
    """Q3's row groups of a launch of ``rows`` rows, ``chain`` per request:
    each request's rows in groups of up to ``SCORE_ROWS``."""
    return rows // chain * -(-chain // int(SCORE_ROWS))


def write_stages(
    bases: dict[str, int], rows: int, X: str, dims: _dims.QsaDims
) -> tuple[Stage, ...]:
    """Q1 and Q2 for ``rows`` rows, placed by ``bases``: the stages up to the
    cache writes. ``X`` is the region prefix of the mixed row (the row of the
    attention mixer). Q2 reads Q1's region only, so its tasks past the grid
    run in rounds."""
    q1, q2 = placement(bases, ("q1", "q2"))
    return (
        Stage("q1", dims.proj_tasks, q1, reads=(X + "xbf",), writes=("qp",)),
        Stage(
            "q2",
            prologue_tasks(dims) * rows,
            q2,
            reads=("qp",),
            writes=("qn", "kn", "iq", "ck"),
        ),
    )


def stages(
    bases: dict[str, int], rows: int, chain: int, X: str, dims: _dims.QsaDims
) -> tuple[Stage, ...]:
    """Q1-Q6 for ``rows`` rows, ``chain`` per request, placed by ``bases``.
    ``X`` is the region prefix of the mixed row (the row of the attention
    mixer)."""
    q1, q2, q3, q4, q5, q6 = placement(bases, ("q1", "q2", "q3", "q4", "q5", "q6"))
    # Q4's tasks exchange their digit counts (``sh``) within the stage, so
    # the stage is one round of tasks: each on its own CTA
    # (:func:`_shared_counts`).
    assert dims.select_chunks * rows <= _dims.GRID
    return (
        *write_stages({"q1": q1, "q2": q2}, rows, X, dims),
        Stage(
            "q3",
            int(SCORE_TASKS),
            q3,
            reads=("iq", "ck"),
            writes=("isc",),
        ),
        Stage(
            "q4",
            dims.select_chunks * rows,
            q4,
            reads=("isc",),
            writes=("sh", "sel"),
        ),
        Stage(
            "q5",
            int(ATTN_TASKS) * rows,
            q5,
            reads=("sel", "qn", "kn", "qp"),
            writes=("part", "lse"),
        ),
        Stage(
            "q6",
            dims.merge_tasks * merge_rows(dims, rows),
            q6,
            reads=("part", "lse", "qp"),
            writes=("obf",),
        ),
    )


@aggregate
class Weights:
    """A QSA attention layer's weights (``weights.QsaLayerWeights``)."""

    # qkv_proj [QKV_N, HIDDEN] and index_qk_proj [640, HIDDEN], BF16 or FP8
    # E4M3 (weights.bf16_tiles).
    qkv_w: gl.tensor
    idx_w: gl.tensor
    q_norm_w: gl.tensor  # Gemma weight [HEAD] (raw w)
    k_norm_w: gl.tensor  # Gemma weight [HEAD] (raw w)
    iq_norm_w: gl.tensor  # the indexer's BF16 1 + w [IDX_DIM]
    ik_norm_w: gl.tensor  # the indexer's BF16 1 + w [IDX_DIM]
    # FP32 row scales of FP8 qkv_w / idx_w, or None for BF16.
    qkv_s: gl.tensor | gl.constexpr
    idx_s: gl.tensor | gl.constexpr


@aggregate
class Cache:
    """A launch's attention caches and per-row operands, seen from one row
    (:meth:`row`): ``positions`` and the staging rows point at that row's
    entry; ``seq_len``, the page tables and ``accepted`` at its request's
    (row ``r`` is token ``r % chain`` of request ``r // chain``)."""

    cos_sin: gl.tensor  # FP32 [max_position, 64] ([cos(32) | sin(32)])
    # int64 position of axis 0 of the row. Axis a is a * pos_stride later.
    positions: gl.tensor
    pos_stride: gl.tensor | gl.constexpr
    # int32: the request's L + 1 for its last token at L (:meth:`length`).
    seq_len: gl.tensor
    full_table: gl.tensor  # the row's KV page table
    full_stride: gl.tensor | gl.constexpr
    page_size: gl.tensor | gl.constexpr
    k_cache: gl.tensor  # [slots, KV_HEADS, HEAD], kv_stride elements a slot
    v_cache: gl.tensor
    kv_stride: gl.tensor | gl.constexpr
    qsa_table: gl.tensor  # compressed-key page table (256 tokens a page)
    qsa_stride: gl.tensor | gl.constexpr
    recent_table: gl.tensor  # recent-ring page table (64 tokens a page)
    recent_stride: gl.tensor | gl.constexpr
    # Compressed keys, 64 rows of IDX_DIM a page, compressed_stride a page.
    compressed: gl.tensor
    compressed_stride: gl.tensor | gl.constexpr
    # Raw index keys, 4 ring slots of IDX_DIM a page, raw_stride a page.
    raw_key: gl.tensor
    raw_stride: gl.tensor | gl.constexpr
    # int64 [3] group-start positions a page, rope_stride a page.
    rope_position: gl.tensor
    rope_stride: gl.tensor | gl.constexpr
    # None in decode (the index keys go to the recent ring). In a verify, the
    # row of TokenSpeed's QSAVerifyState that the launch writes instead of the
    # ring: raw key [IDX_DIM], positions [3], logical position, recent location.
    staged_k: gl.tensor | gl.constexpr
    staged_positions: gl.tensor | gl.constexpr
    staged_logical: gl.tensor | gl.constexpr
    staged_recent: gl.tensor | gl.constexpr
    # None, or in an MTP draft step (one row per request) the request's draft
    # scratch that the launch writes instead of the ring: raw keys [COMPRESS,
    # IDX_DIM] by position % COMPRESS, int64 group-start positions [3] and
    # int64 position tags [COMPRESS] (TokenSpeed's QSA draft staging).
    draft_k: gl.tensor | gl.constexpr
    draft_positions: gl.tensor | gl.constexpr
    draft_logical: gl.tensor | gl.constexpr
    # None, or in the prefix launch of an MTP draft's first step (over the
    # verified rows) the request's int32 accepted length: a row at or past it
    # is a rejected token. It writes its K / V, but no index or compressed key.
    accepted: gl.tensor | gl.constexpr
    # What the row adds to its request's seq_len: t - chain + 1 for token t
    # (0 before :meth:`row`).
    seq_offset: gl.tensor | gl.constexpr

    @gluon.jit
    def length(self):
        """``L + 1`` for the row's token at ``L``."""
        return gl.load(self.seq_len) + self.seq_offset

    @gluon.jit
    def row(self, r, CHAIN: gl.constexpr):
        """This cache as seen by row ``r`` (token ``r % CHAIN`` of request
        ``r // CHAIN``). The view of a row is a cache of one request, whose
        row 0 with ``CHAIN`` 1 is that row again."""
        request = r // CHAIN
        staged_k = self.staged_k
        staged_positions = self.staged_positions
        staged_logical = self.staged_logical
        staged_recent = self.staged_recent
        if self.staged_k is not None:
            staged_k = self.staged_k + r * IDX_DIM
            staged_positions = self.staged_positions + r * 3
            staged_logical = self.staged_logical + r
            staged_recent = self.staged_recent + r
        draft_k = self.draft_k
        draft_positions = self.draft_positions
        draft_logical = self.draft_logical
        if self.draft_k is not None:
            draft_k = self.draft_k + r * (COMPRESS * IDX_DIM)
            draft_positions = self.draft_positions + r * 3
            draft_logical = self.draft_logical + r * COMPRESS
        accepted = self.accepted
        if self.accepted is not None:
            accepted = self.accepted + request
        return Cache(
            self.cos_sin,
            self.positions + r,
            self.pos_stride,
            self.seq_len + request,
            self.full_table + request * self.full_stride,
            self.full_stride,
            self.page_size,
            self.k_cache,
            self.v_cache,
            self.kv_stride,
            self.qsa_table + request * self.qsa_stride,
            self.qsa_stride,
            self.recent_table + request * self.recent_stride,
            self.recent_stride,
            self.compressed,
            self.compressed_stride,
            self.raw_key,
            self.raw_stride,
            self.rope_position,
            self.rope_stride,
            staged_k,
            staged_positions,
            staged_logical,
            staged_recent,
            draft_k,
            draft_positions,
            draft_logical,
            accepted,
            self.seq_offset + r % CHAIN - CHAIN + 1,
        )


@gluon.jit
def projection_stage(mb, task, weights, X: gl.constexpr, STAGE: gl.constexpr):
    """Q1 task ``task``: 64 projection rows of ``qkv_proj`` or
    ``index_qk_proj`` (``X``: region prefix of the mixed row)."""
    mb.stamp(STAGE, trace.START)
    tiles = _projection_issue(task, weights, mb.plan)
    gl.amd.hint.sched_barrier()
    _projection_finish(mb, task, tiles, X, STAGE)


@gluon.jit
def _projection_issue(task, weights, PLAN: gl.constexpr):
    """Issue Q1 task ``task``'s weight loads: 4 16-row blocks, each split
    over two waves along K (``128 HIDDEN`` bytes per task, half of it for
    FP8), and their row scales for an FP8 weight. Returns ``(tiles,
    scales)``."""
    D: gl.constexpr = schedule.dims(PLAN)
    HIDDEN: gl.constexpr = D.hidden
    QKV_TASKS: gl.constexpr = D.qkv_tasks
    is_idx = task >= QKV_TASKS
    w = gl.where(is_idx, weights.idx_w, weights.qkv_w)
    nb0 = gl.where(is_idx, task - QKV_TASKS, task) * (ROWS // 16)
    tiles = bf16.load_weight_tiles(
        w,
        nb0=nb0,
        K=HIDDEN,
        kit0=0,
        KITS=HIDDEN // 32,
        SPLIT=2,
        NW=4,
        GROUP=4,
        GROUP_STRIDE=0,
    )
    if weights.qkv_s is None:
        scale = weights.qkv_s
    else:
        scale = gl.where(is_idx, weights.idx_s, weights.qkv_s)
    return tiles, bf16.load_row_scales(scale, nb0, 4, 4, 0)


@gluon.jit
def _projection_finish(mb, task, loaded, X: gl.constexpr, STAGE: gl.constexpr):
    """Q1 task ``task`` after its weight loads: GEMV and publish, for every
    row."""
    PASSES: gl.constexpr = bf16.row_passes(mb.plan)
    # The rows in passes on the same weight tiles (bf16.PASS_ROWS): a pass
    # publishes its rows before the next one polls.
    for p in gl.static_range(PASSES):
        _projection_rows(
            bf16.pass_mailbox(mb, p), task, loaded, X, STAGE, p == 0, p == PASSES - 1
        )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _projection_rows(
    mb,
    task,
    loaded,
    X: gl.constexpr,
    STAGE: gl.constexpr,
    HEAD: gl.constexpr,
    LAST: gl.constexpr,
):
    """The rows of one pass of :func:`_projection_finish` (``mb``: the
    pass's mailbox). ``HEAD`` / ``LAST``: the launch's first / last pass,
    which stamp the stage's trace points."""
    tiles, scales = loaded
    HIDDEN: gl.constexpr = schedule.dims(mb.plan).hidden
    R: gl.constexpr = schedule.rows(mb.plan)
    x_smem, _ = bf16.load_rows(mb, X + "xbf", 0, HIDDEN, R)
    if HEAD:
        mb.stamp(STAGE, trace.READY)
    projs = bf16.scale_rows(bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R), scales)
    if LAST:
        mb.stamp(STAGE, trace.COMPUTED)
    mx.put_bf16_rows(mb, "qp", task * (ROWS // 2), projs)


@gluon.jit
def _rope_tables(cos_sin, pos_ptr, pos_stride, d, valid):
    """MRoPE ``(cos, sin)`` of dims ``d`` (interleaved sections [11, 11, 10]).

    Pair ``i = d % 32`` reads the position of axis 1 when ``i % 3 == 1``,
    axis 2 when ``i % 3 == 2`` and ``i < 30``, else axis 0. For text the
    three positions are equal.

    ``valid``: None, or whether ``pos_ptr`` holds positions yet. Where it
    does not, the tables are those of position 0: what is there instead must
    not index the rotary cache.
    """
    i = d % ROT_HALF
    axis = gl.where(i % 3 == 1, 1, gl.where((i % 3 == 2) & (i < 30), 2, 0))
    pos = gl.load(pos_ptr + axis * pos_stride)
    if valid is not None:
        pos = gl.where(valid, pos, 0)
    row = cos_sin + pos * (2 * ROT_HALF)
    return gl.load(row + i), gl.load(row + ROT_HALF + i)


@gluon.jit
def _partner(d):
    """The NeoX partner of rotary dim ``d`` (``d`` itself past dim 63)."""
    return gl.where(
        d < ROT_HALF, d + ROT_HALF, gl.where(d < 2 * ROT_HALF, d - ROT_HALF, d)
    )


@gluon.jit
def _gemma_rotate(x, xp, w1, w1p, cos, sin, d, N: gl.constexpr):
    """TokenSpeed's ``_gqa_prologue``: ``(x * rsqrt(mean(x^2) + eps)) * (1 + w)``
    in FP32, then NeoX rotation of the FP32 normed values (FMA form)."""
    inv = gl.rsqrt(gl.sum(x * x, axis=0) * (1.0 / N) + EPS)
    n = x * inv * w1
    np_ = xp * inv * w1p
    lo = gl.fma(n, cos, -np_ * sin)
    hi = gl.fma(n, cos, np_ * sin)
    return gl.where(d < ROT_HALF, lo, gl.where(d < 2 * ROT_HALF, hi, n))


@gluon.jit
def _index_norm_rotate(x, xp, w, wp, cos, sin, d):
    """TokenSpeed's indexer norm and rope: ``1 / sqrt(s / 128 + eps)`` with
    ``s`` summed in three parts (dims 0-31, 32-63, 64-127), the BF16
    ``1 + w``, then the plain rotation."""
    s1 = gl.sum(gl.where(d < ROT_HALF, x * x, 0.0), axis=0)
    s2 = gl.sum(gl.where((d >= ROT_HALF) & (d < 2 * ROT_HALF), x * x, 0.0), axis=0)
    s3 = gl.sum(gl.where(d >= 2 * ROT_HALF, x * x, 0.0), axis=0)
    scale = 1.0 / gl.sqrt((s1 + s2 + s3) / IDX_DIM + EPS)
    n = x * scale * w
    np_ = xp * scale * wp
    lo = n * cos - np_ * sin
    hi = n * cos + np_ * sin
    return gl.where(d < ROT_HALF, lo, gl.where(d < 2 * ROT_HALF, hi, n))


@gluon.jit
def prologue_stage(mb, task, tok, weights, cache, STAGE: gl.constexpr):
    """Q2 task ``task`` of a row that is token ``tok`` of its request (see
    the module docstring). ``mb`` and ``cache`` are the views of the row."""
    mb.stamp(STAGE, trace.START)
    HEADS: gl.constexpr = schedule.dims(mb.plan).heads
    # A row before its request's first token is no token: the verified rows
    # of a padded request of a draft's first step (a decode graph pads a
    # request to length 1 and page 0). It runs as position 0 and writes no
    # request's cache entry.
    L = cache.length() - 1
    live = L >= 0
    L = gl.maximum(L, 0)
    if task < HEADS + KV_HEADS:
        _qk_head(mb, task, L, live, weights, cache, STAGE)
    elif task < HEADS + KV_HEADS + IDX_HEADS:
        _index_q_head(mb, task - HEADS - KV_HEADS, weights, cache, STAGE)
    else:
        _index_key(mb, L, live, tok, weights, cache, STAGE)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _qk_head(mb, task, L, live, weights, cache, STAGE: gl.constexpr):
    """A q head (``task < HEADS``) or a k head, with the KV cache write (to
    slot 0, no request's, unless the row is ``live`` and has a page)."""
    D: gl.constexpr = schedule.dims(mb.plan)
    HEADS: gl.constexpr = D.heads
    K_OFF: gl.constexpr = D.q_gate
    V_OFF: gl.constexpr = D.v_off
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    d = gl.arange(0, HEAD, lanes)
    dp = _partner(d)
    is_k = task >= HEADS
    base = gl.where(is_k, K_OFF + (task - HEADS) * HEAD, task * 2 * HEAD)
    norm_w = gl.where(is_k, weights.k_norm_w, weights.q_norm_w)
    w1 = gl.load(norm_w + d).to(gl.float32) + 1.0
    w1p = gl.load(norm_w + dp).to(gl.float32) + 1.0
    cos, sin = _rope_tables(
        cache.cos_sin, cache.positions, cache.pos_stride, d, valid=None
    )
    gl.amd.hint.sched_barrier()
    vbase = V_OFF + gl.maximum(task - HEADS, 0) * HEAD
    got, gotp, got_v = mb.poll_many(
        ("qp", "qp", "qp"), ((base + d) // 2, (base + dp) // 2, (vbase + d) // 2)
    )
    mb.stamp(STAGE, trace.READY)
    x = mx.bf16_half(got, base + d)
    xp = mx.bf16_half(gotp, base + dp)
    o = _gemma_rotate(x, xp, w1, w1p, cos, sin, d, HEAD)
    mb.stamp(STAGE, trace.COMPUTED)
    if is_k:
        kh = task - HEADS
        # The cache row rounds once from FP32 to the cache dtype (BF16, or
        # unit-scale FP8 E4M3 as the regular prologue writes it). The
        # mailbox carries the k the cache holds: FP8 values are BF16 values.
        kv_dtype: gl.constexpr = cache.k_cache.dtype.element_ty
        k = o.to(kv_dtype)
        mx.put_bf16(mb, "kn", kh * (HEAD // 2), k)
        page_size = cache.page_size
        page = gl.load(cache.full_table + L // page_size)
        # Page ids are int32; their token slots pass int32 on large pools.
        loc = gl.where(
            (page > 0) & live, page.to(gl.int64) * page_size + L % page_size, 0
        )
        gl.store(cache.k_cache + loc * cache.kv_stride + kh * HEAD + d, k)
        v = mx.bf16_half(got_v, vbase + d)
        gl.store(cache.v_cache + loc * cache.kv_stride + kh * HEAD + d, v.to(kv_dtype))
    else:
        mx.put_bf16(mb, "qn", task * (HEAD // 2), o)


@gluon.jit
def _index_q_head(mb, j, weights, cache, STAGE: gl.constexpr):
    """Index q head ``j``."""
    IDX_Q_OFF: gl.constexpr = schedule.dims(mb.plan).qkv_n
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    d = gl.arange(0, IDX_DIM, lanes)
    dp = _partner(d)
    w = gl.load(weights.iq_norm_w + d).to(gl.float32)
    wp = gl.load(weights.iq_norm_w + dp).to(gl.float32)
    cos, sin = _rope_tables(
        cache.cos_sin, cache.positions, cache.pos_stride, d, valid=None
    )
    gl.amd.hint.sched_barrier()
    base = IDX_Q_OFF + j * IDX_DIM
    got, gotp = mb.poll_many(("qp", "qp"), ((base + d) // 2, (base + dp) // 2))
    mb.stamp(STAGE, trace.READY)
    x = mx.bf16_half(got, base + d)
    xp = mx.bf16_half(gotp, base + dp)
    o = _index_norm_rotate(x, xp, w, wp, cos, sin, d)
    mb.stamp(STAGE, trace.COMPUTED)
    mx.put_bf16(mb, "iq", j * (IDX_DIM // 2), o)


@gluon.jit
def _index_key(mb, L, live, tok, weights, cache, STAGE: gl.constexpr):
    """The index key: compression, then the recent ring, the verify staging
    or the draft scratch. A row that is not ``live`` keeps no key.

    A block member (and the first position of the block) at or after the
    first token of the request in the launch, ``L - tok``, comes from the row
    of that token (this launch). Earlier members come from the ring, which
    earlier steps wrote. In a draft step, a member that an earlier draft step
    staged comes from the draft scratch, where its position tag matches.
    """
    IDX_K_OFF: gl.constexpr = schedule.dims(mb.plan).qkv_n + IDX_HEADS * IDX_DIM
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    d = gl.arange(0, IDX_DIM, lanes)
    dp = _partner(d)
    positions = cache.positions
    pos_stride = cache.pos_stride
    rpage = gl.load(cache.recent_table + L // 64)
    ring = gl.where(rpage > 0, rpage, 0).to(gl.int64)
    recent_ok = rpage > 0
    qpage = gl.load(cache.qsa_table + L // 256)
    qsa_ok = qpage > 0
    completes = (L + 1) % COMPRESS == 0
    # Members L-3 .. L-1 of the block from the ring (earlier steps).
    ring_row = cache.raw_key + ring * cache.raw_stride
    k0 = gl.load(ring_row + ((L + 1) % COMPRESS) * IDX_DIM + d).to(gl.float32)
    k1 = gl.load(ring_row + ((L + 2) % COMPRESS) * IDX_DIM + d).to(gl.float32)
    k2 = gl.load(ring_row + ((L + 3) % COMPRESS) * IDX_DIM + d).to(gl.float32)
    k0p = gl.load(ring_row + ((L + 1) % COMPRESS) * IDX_DIM + dp).to(gl.float32)
    k1p = gl.load(ring_row + ((L + 2) % COMPRESS) * IDX_DIM + dp).to(gl.float32)
    k2p = gl.load(ring_row + ((L + 3) % COMPRESS) * IDX_DIM + dp).to(gl.float32)
    w = gl.load(weights.ik_norm_w + d).to(gl.float32)
    wp = gl.load(weights.ik_norm_w + dp).to(gl.float32)
    # The rope position of the block is the position of its first token. It
    # comes from the ring page (written at L - 3) or from the positions of the
    # row of that token in this launch.
    head_here = tok >= COMPRESS - 1
    start = gl.where(
        head_here,
        positions - (COMPRESS - 1),
        cache.rope_position + ring * cache.rope_stride,
    )
    if cache.draft_k is not None:
        k0, k0p = _draft_member(cache, L - 3, k0, k0p, d, dp)
        k1, k1p = _draft_member(cache, L - 2, k1, k1p, d, dp)
        k2, k2p = _draft_member(cache, L - 1, k2, k2p, d, dp)
        head_tag = gl.load(cache.draft_logical + (L + 1) % COMPRESS)
        start = gl.where(
            (L >= COMPRESS - 1) & (head_tag == L - (COMPRESS - 1)),
            cache.draft_positions,
            start,
        )
    # Only a row that completes its block uses the tables. The ring page of
    # another row may not hold its block's position yet (the block's first
    # token writes it).
    cos, sin = _rope_tables(
        cache.cos_sin, start, gl.where(head_here, pos_stride, 1), d, completes
    )
    gl.amd.hint.sched_barrier()
    # The raw keys of the members that can be rows of this launch, the last
    # min(chain, COMPRESS) members. Member L - M + 1 + m is at row offset
    # m - M + 1. A member before the launch reads the current row.
    M: gl.constexpr = _launch_members(schedule.chain(mb.plan))
    ml: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [1, gl.num_warps()], [1, 0])
    m = gl.arange(0, M, gl.SliceLayout(1, ml))[:, None]
    dm = gl.arange(0, IDX_DIM, gl.SliceLayout(0, ml))[None, :]
    back = gl.where(m - (M - 1) >= -tok, m - (M - 1), 0)
    got, gotp = mb.poll_many(
        ("qp", "qp"),
        (
            mb.row_offset(back) + (IDX_K_OFF + dm) // 2,
            mb.row_offset(back) + (IDX_K_OFF + _partner(dm)) // 2,
        ),
    )
    mb.stamp(STAGE, trace.READY)
    here = mx.bf16_half(got, IDX_K_OFF + dm)
    here_p = mx.bf16_half(gotp, IDX_K_OFF + _partner(dm))
    k3 = _member(here, m, M - 1, lanes)
    k3p = _member(here_p, m, M - 1, lanes)
    if M > 1:
        k2 = gl.where(tok >= 1, _member(here, m, M - 2, lanes), k2)
        k2p = gl.where(tok >= 1, _member(here_p, m, M - 2, lanes), k2p)
    if M > 2:
        k1 = gl.where(tok >= 2, _member(here, m, M - 3, lanes), k1)
        k1p = gl.where(tok >= 2, _member(here_p, m, M - 3, lanes), k1p)
    if M > 3:
        k0 = gl.where(tok >= 3, _member(here, m, M - 4, lanes), k0)
        k0p = gl.where(tok >= 3, _member(here_p, m, M - 4, lanes), k0p)
    pooled = (((k0 + k1) + k2) + k3) / 4.0
    pooled_p = (((k0p + k1p) + k2p) + k3p) / 4.0
    ck = _index_norm_rotate(pooled, pooled_p, w, wp, cos, sin, d).to(gl.bfloat16)
    keep = live
    if cache.accepted is not None:
        keep = live & (L < gl.load(cache.accepted))
    write = completes & qsa_ok & recent_ok & keep
    mb.stamp(STAGE, trace.COMPUTED)
    mx.put_bf16(mb, "ck", 0, gl.where(write, ck.to(gl.float32), 0.0))
    # FlatKV atom pages times 256 tokens pass int32 on large pools.
    qsa_loc = qpage.to(gl.int64) * 256 + L % 256
    row = (qsa_loc // 256) * 64 + (qsa_loc % 256) // COMPRESS
    dst = (
        cache.compressed
        + (row // 64).to(gl.int64) * cache.compressed_stride
        + (row % 64) * IDX_DIM
    )
    gl.store(dst + d, ck, mask=(d >= 0) & write)
    a = gl.arange(0, 4, lanes)
    pos = gl.load(positions + gl.minimum(a, 2) * pos_stride)
    if cache.draft_k is not None:
        # A draft step writes no ring: its keys are speculative. The scratch
        # keeps them for the next draft step's compression.
        slot = L % COMPRESS
        gl.store(cache.draft_k + slot * IDX_DIM + d, k3.to(gl.bfloat16), mask=recent_ok)
        gl.store(
            cache.draft_logical + slot + a,
            (L + a * 0).to(gl.int64),
            mask=(a < 1) & recent_ok,
        )
        gl.store(
            cache.draft_positions + a,
            pos,
            mask=(a < 3) & (slot == 0) & recent_ok,
        )
    elif cache.staged_k is None:
        own = keep
        if schedule.chain(mb.plan) > 1:
            # A row whose block follows one that a row of this launch
            # completes leaves its ring writes to that row
            # (:func:`_ring_ahead`).
            own = keep & ~(
                (L % COMPRESS < COMPRESS - 1) & (tok > L % COMPRESS) & (L >= COMPRESS)
            )
        gl.store(ring_row + (L % COMPRESS) * IDX_DIM + d, k3.to(gl.bfloat16), mask=own)
        # A block's first token writes the block's rope position to the ring
        # page. (``start`` can point at a row of this launch instead.)
        header = cache.rope_position + ring * cache.rope_stride
        gl.store(header + a, pos, mask=(a < 3) & (L % COMPRESS == 0) & own)
        if schedule.chain(mb.plan) > 1:
            _ring_ahead(mb, L, tok, completes & live, cache)
    else:
        # A verify writes no ring: TokenSpeed commits the accepted tokens'
        # staged keys after acceptance.
        gl.store(cache.staged_k + d, k3.to(gl.bfloat16))
        gl.store(cache.staged_positions + a, pos, mask=a < 3)
        gl.store(cache.staged_logical + a, (L + a * 0).to(gl.int64), mask=a < 1)
        recent_loc = gl.where(recent_ok, ring * 64 + L % 64, 0)
        gl.store(cache.staged_recent + a, recent_loc + a * 0, mask=a < 1)


@gluon.jit
def _ring_ahead(mb, L, tok, completes, cache):
    """The ring writes of the request's rows after a row that ``completes``
    its block, in a launch of chained rows that writes the ring (the prefix
    launch of a draft's first step): the raw keys of the up to ``COMPRESS -
    1`` rows that follow in the launch, and the next block's rope position.

    Those rows' keys go to the ring slots of this block's members before
    the launch, and the next block's position replaces this block's on the
    ring page. This row reads both for its compressed key. So it writes them
    itself, after its reads: a row of another CTA could write before them.
    """
    CHAIN: gl.constexpr = schedule.chain(mb.plan)
    IDX_K_OFF: gl.constexpr = schedule.dims(mb.plan).qkv_n + IDX_HEADS * IDX_DIM
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    d = gl.arange(0, IDX_DIM, lanes)
    a = gl.arange(0, 4, lanes)
    for f in gl.static_range(1, _rows_ahead(CHAIN) + 1):
        there = completes & (tok + f < CHAIN)
        kept = there
        if cache.accepted is not None:
            kept = there & (L + f < gl.load(cache.accepted))
        # A row past the request's reads this row (and writes nothing).
        ahead = gl.where(there, f, 0)
        got = mb.poll("qp", mb.row_offset(ahead) + (IDX_K_OFF + d) // 2)
        key = mx.bf16_half(got, IDX_K_OFF + d).to(gl.bfloat16)
        rpage = gl.load(cache.recent_table + (L + ahead) // 64)
        ring = gl.where(rpage > 0, rpage, 0).to(gl.int64)
        slot = (L + f) % COMPRESS
        gl.store(
            cache.raw_key + ring * cache.raw_stride + slot * IDX_DIM + d,
            key,
            mask=(d >= 0) & kept,
        )
        if f == 1:
            # The row after a block's last is the next block's first.
            pos = gl.load(cache.positions + ahead + gl.minimum(a, 2) * cache.pos_stride)
            gl.store(
                cache.rope_position + ring * cache.rope_stride + a,
                pos,
                mask=(a < 3) & kept,
            )


@gluon.constexpr_function
def _rows_ahead(chain):
    """Rows after a block's last row whose ring writes that row makes
    (:func:`_ring_ahead`): up to the row before the next block's last."""
    return min(chain, COMPRESS) - 1


@gluon.jit
def _draft_member(cache, e, k, kp, d, dp):
    """Block member at position ``e`` (and its NeoX partners): the draft
    scratch's key when its tag is ``e``, else ``k`` / ``kp`` (the ring's)."""
    slot = (e + COMPRESS) % COMPRESS
    tagged = (e >= 0) & (gl.load(cache.draft_logical + slot) == e)
    row = cache.draft_k + slot * IDX_DIM
    k = gl.where(tagged, gl.load(row + d).to(gl.float32), k)
    kp = gl.where(tagged, gl.load(row + dp).to(gl.float32), kp)
    return k, kp


@gluon.constexpr_function
def _launch_members(chain):
    """Block members that can be rows of this launch, a power of two."""
    return 1 << (min(chain, COMPRESS) - 1).bit_length()


@gluon.jit
def _member(x, m, M: gl.constexpr, layout: gl.constexpr):
    """Row ``M`` of ``x [COMPRESS, IDX_DIM]`` in ``layout``."""
    return gl.convert_layout(gl.sum(gl.where(m == M, x, 0.0), axis=0), layout)


@gluon.constexpr_function
def _score_layouts(num_warps):
    """(MFMA, compressed-key operand, query poll) layouts of Q3. MFMA row ``m``
    is index head ``m % IDX_HEADS`` of the group's row ``m // IDX_HEADS``. In
    the untransposed layout a lane holds four consecutive MFMA rows of one
    block, so a row's heads sum within the lane."""
    mma = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=False,
        warps_per_cta=[1, num_warps],
    )
    return (
        mma,
        gl.DotOperandLayout(1, mma, 8),
        gl.BlockedLayout([1, 1], [2, 32], [num_warps, 1], [1, 0]),
    )


@gluon.constexpr_function
def _score_groups(plan):
    """Q3's row groups of the plan's launch (:func:`score_groups`)."""
    chain = plan.plan.chain
    return plan.plan.rows // chain * -(-chain // int(SCORE_ROWS))


@gluon.constexpr_function
def _group_token(plan, group):
    """The first row of Q3 group ``group`` as its token in its request."""
    return group % -(-plan.plan.chain // int(SCORE_ROWS)) * int(SCORE_ROWS)


@gluon.constexpr_function
def _group_row(plan, group):
    """The first row of Q3 group ``group``."""
    chain, group_rows = plan.plan.chain, int(SCORE_ROWS)
    request, part = divmod(group, -(-chain // group_rows))
    return request * chain + part * group_rows


@gluon.constexpr_function
def _group_rows(plan, group):
    """The rows of Q3 group ``group``."""
    chain, group_rows = plan.plan.chain, int(SCORE_ROWS)
    return min(chain - group % -(-chain // group_rows) * group_rows, group_rows)


@gluon.constexpr_function
def _score_pages(plan):
    """Pages of one group a Q3 task stages (``QsaDims.score_pages``)."""
    return plan.plan.dims.score_pages(_score_groups(plan))


@gluon.jit
def score_stage(mb, task, cache, STAGE: gl.constexpr):
    """Q3 task ``task`` of a launch (``mb`` and ``cache`` are the launch's
    views): the scores of a contiguous run of complete blocks.

    The launch's rows come in groups of up to ``SCORE_ROWS`` rows of one
    request (:func:`score_groups`). A group has its request's complete
    blocks to score when there are more than ``TOPK_BLOCKS``, and the
    groups' blocks in group order are one sequence, which the tasks share
    out evenly. Thus every CTA streams the same number of keys whatever the
    requests' lengths, and a task's run lies in one group, or crosses into
    the next ones.

    Before the first tile, the task stages the pages of compressed keys of
    all of its run in LDS, a slot of ``QsaDims.score_pages`` pages a group.
    A tile's gather then waits on no global load behind the tiles in
    flight, and the first tile of the next group loads while the task polls
    that group's index queries.
    """
    mb.stamp(STAGE, trace.START)
    PLAN: gl.constexpr = mb.plan
    GROUPS: gl.constexpr = _score_groups(PLAN)
    CHAIN: gl.constexpr = schedule.chain(PLAN)
    PAGES: gl.constexpr = _score_pages(PLAN)
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    gl.static_assert(PAGES <= 64 * gl.num_warps(), "a lane stages one page of a group")
    # Each group's last token position and its blocks to score.
    lengths = ()
    blocks = ()
    for g in gl.static_range(GROUPS):
        L = cache.row(_group_row(PLAN, g), CHAIN).length() - 1
        # The group's last row has the most complete blocks.
        complete = (L + _group_rows(PLAN, g)) // COMPRESS
        lengths += (L,)
        blocks += (gl.where(complete > TOPK_BLOCKS, complete, 0),)
    total = blocks[0]
    for g in gl.static_range(1, GROUPS):
        total += blocks[g]
    per = (total + SCORE_TASKS - 1) // SCORE_TASKS
    run_first = task * per
    run_last = gl.minimum(total, run_first + per)
    if run_first < run_last:
        pages = gl.allocate_shared_memory(
            gl.int32,
            [triton.next_power_of_2(GROUPS) * PAGES],
            gl.SwizzledSharedLayout(1, 1, 1, [0]),
        )
        pi = gl.arange(0, PAGES, lanes)
        # The run's part of each group: blocks first .. last of the group.
        firsts = ()
        lasts = ()
        before = blocks[0] * 0
        for g in gl.static_range(GROUPS):
            first = gl.minimum(gl.maximum(run_first - before, 0), blocks[g])
            last = gl.minimum(gl.maximum(run_last - before, 0), blocks[g])
            before += blocks[g]
            firsts += (first,)
            lasts += (last,)
            page0 = first // 64
            pages.slice(g * PAGES, PAGES).store(
                gl.load(
                    cache.row(_group_row(PLAN, g), CHAIN).qsa_table + page0 + pi,
                    mask=(first < last) & (page0 + pi <= (last - 1) // 64),
                    other=0,
                )
            )
        gl.barrier()
        for g in gl.static_range(GROUPS):
            if firsts[g] < lasts[g]:
                _score_run(
                    mb.row(_group_row(PLAN, g)),
                    cache.row(_group_row(PLAN, g), CHAIN),
                    lengths[g],
                    firsts[g],
                    lasts[g],
                    pages,
                    g * PAGES,
                    _group_token(PLAN, g),
                    _group_rows(PLAN, g),
                    STAGE,
                )
        mb.stamp(STAGE, trace.COMPUTED)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _score_run(
    mb,
    cache,
    L,
    first,
    last,
    pages,
    SLOT: gl.constexpr,
    TOK: gl.constexpr,
    ROWS_G: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Blocks ``first .. last`` of a group of ``ROWS_G`` rows of one request,
    tokens ``TOK ..`` of the request's tokens in the launch (``mb`` and
    ``cache`` are the views of the group's first row, at position ``L``):
    their scores for every row of the group. ``pages`` holds the blocks'
    pages of compressed keys from slot ``SLOT`` on.

    The rows share each compressed key tile: their index heads are the 16
    rows of one MFMA. A row's score of a block does not depend on the other
    rows, nor on where the run starts. The first ``SCORE_AHEAD`` tiles need
    no mailbox input, so they load before the task polls the index queries.
    The task then keeps ``SCORE_AHEAD`` tiles in flight: it issues a tile's
    loads when it scores the tile ``SCORE_AHEAD`` before it.
    """
    mma: gl.constexpr = _score_layouts(gl.num_warps())[0]
    k_layout: gl.constexpr = _score_layouts(gl.num_warps())[1]
    ql: gl.constexpr = _score_layouts(gl.num_warps())[2]
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    page0 = first // 64
    keys = ()
    for i in gl.static_range(SCORE_AHEAD):
        keys += (_score_keys(first + i * SCORE_CHUNK, last, page0, pages, SLOT, cache),)
    gl.amd.hint.sched_barrier()
    # The tokens of this launch complete at most one block: a request has
    # at most COMPRESS tokens in a launch. A row reads that block from the
    # mailbox of the token that completes it (the group's rows that
    # complete it all see the same block). The cache write of that block
    # need not be visible yet.
    Ln = L + ROWS_G - 1
    end = Ln - (Ln + 1) % COMPRESS
    here = end >= L - TOK
    back = gl.where(here, end - L, 0)
    m = gl.arange(0, 16, gl.SliceLayout(1, ql))[:, None]
    p = gl.arange(0, IDX_DIM // 2, gl.SliceLayout(0, ql))[None, :]
    dc = gl.arange(0, IDX_DIM, lanes)
    qw, cw = mb.poll_many(
        ("iq", "ck"),
        (
            mb.row_offset(gl.minimum(m // IDX_HEADS, ROWS_G - 1))
            + (m % IDX_HEADS) * (IDX_DIM // 2)
            + p,
            mb.row_offset(back) + dc // 2,
        ),
    )
    mb.stamp(STAGE, trace.READY)
    q = _bf16_values(qw)
    q_rows = gl.arange(0, 16, gl.SliceLayout(1, q.type.layout))[:, None]
    q = gl.where(q_rows // IDX_HEADS < ROWS_G, q, 0.0).to(gl.bfloat16)
    q = gl.convert_layout(q, gl.DotOperandLayout(0, mma, 8))
    ck = gl.convert_layout(
        mx.bf16_half(cw, dc).to(gl.bfloat16), gl.SliceLayout(1, k_layout)
    )
    fresh = gl.where(here, (end + 1) // COMPRESS - 1, -1)
    # SCORE_AHEAD tiles are in flight: each part of the loop scores one and
    # issues the tile that takes its place.
    for c in range(first, last, SCORE_AHEAD * SCORE_CHUNK):
        loaded = ()
        for i in gl.static_range(SCORE_AHEAD):
            score = _score_tile(c + i * SCORE_CHUNK, keys[i], q, ck, fresh)
            loaded += (
                _score_keys(
                    c + (SCORE_AHEAD + i) * SCORE_CHUNK, last, page0, pages, SLOT, cache
                ),
            )
            # The next tile's loads issue before the puts, not after them.
            gl.amd.hint.sched_barrier()
            _score_put(mb, c + i * SCORE_CHUNK, score, ROWS_G, L, last)
        keys = loaded


@gluon.jit
def _score_keys(c, last, page0, pages, SLOT: gl.constexpr, cache):
    """BF16 compressed keys ``[IDX_DIM, SCORE_CHUNK]`` of blocks ``c ..``
    below ``last``, in the MFMA operand layout. A column past the run reads
    block ``last - 1`` again: the loads need no mask (a masked load ends
    the tiles in flight), and ``_score_put`` publishes no score past
    ``last``. ``pages`` holds the run's pages from page ``page0`` at slot
    ``SLOT`` on."""
    k_layout: gl.constexpr = _score_layouts(gl.num_warps())[1]
    b = c + gl.arange(0, SCORE_CHUNK, gl.SliceLayout(0, k_layout))
    d = gl.arange(0, IDX_DIM, gl.SliceLayout(1, k_layout))
    b = gl.minimum(b, last - 1)
    page = pages.gather(SLOT + b // 64 - page0, 0)
    src = (
        cache.compressed
        + page.to(gl.int64) * cache.compressed_stride
        + (b % 64) * IDX_DIM
    )
    return gl.load(src[None, :] + d[:, None])


@gluon.jit
def _score_tile(c, keys, q, ck, fresh):
    """``relu(q_m . k_b)`` summed over each row's heads, ``[SCORE_ROWS,
    SCORE_CHUNK]``, of blocks ``c ..``. Block ``fresh`` takes the mailbox key
    ``ck``."""
    mma: gl.constexpr = _score_layouts(gl.num_warps())[0]
    k_layout: gl.constexpr = _score_layouts(gl.num_warps())[1]
    b = c + gl.arange(0, SCORE_CHUNK, gl.SliceLayout(0, k_layout))
    keys = gl.where((b == fresh)[None, :], ck[:, None], keys)
    acc = gl.amd.cdna4.mfma(q, keys, gl.zeros([16, SCORE_CHUNK], gl.float32, mma))
    acc = gl.maximum(acc, 0.0)
    # Heads (h, h + 2) first, then the two sums: the lane's tree order.
    halves = gl.sum(gl.reshape(acc, [SCORE_ROWS, 2, 2, SCORE_CHUNK]), axis=1)
    return gl.sum(gl.reshape(halves, [SCORE_ROWS, 2, SCORE_CHUNK]), axis=1)


@gluon.jit
def _score_put(mb, c, score, rows, L, last):
    """Publish the scores of blocks ``c ..`` of the group's rows ``r <
    rows``, each below ``last`` and the row's own complete blocks."""
    r = gl.arange(0, SCORE_ROWS, gl.SliceLayout(1, score.type.layout))[:, None]
    b = c + gl.arange(0, SCORE_CHUNK, gl.SliceLayout(0, score.type.layout))[None, :]
    ok = (r < rows) & (b < last) & (b < (L + r + 1) // COMPRESS)
    mb.put(
        "isc",
        mb.row_offset(gl.minimum(r, rows - 1)) + b,
        score.to(gl.int32, bitcast=True),
        mask=ok,
    )


@gluon.constexpr_function
def _select_layouts(num_warps, tile):
    """(layout of ``[tile]`` keys, layout of ``[256]`` histogram bins: every
    wave holds all of them, so a scan of the bins stays within the wave)."""
    return (
        gl.BlockedLayout([tile // (64 * num_warps)], [64], [num_warps], [0]),
        gl.BlockedLayout([4], [64], [num_warps], [0]),
    )


@gluon.jit
def _ordered_key(values):
    # Monotonic map from FP32 to uint32: larger floats give larger keys.
    bits = values.to(gl.uint32, bitcast=True)
    return bits ^ gl.where((bits >> 31) != 0, 0xFFFFFFFF, 0x80000000).to(gl.uint32)


@gluon.jit
def _radix_select(
    mb, chunk, chunks, keys_smem, count, MAX_CHUNK: gl.constexpr, TILE: gl.constexpr
):
    """``(prefix, remaining, bits, before, equal_before)`` for the
    ``TOPK_BLOCKS`` largest keys of a row's ``chunks`` chunks, seen from
    chunk ``chunk``, whose first ``count`` of up to ``MAX_CHUNK`` keys are
    in LDS (tiles of ``TILE`` keys).

    Key 0 marks an unused entry, and used keys are above 0. The function does
    not read the tiles past ``count``. On their high ``bits`` bits, the top
    keys are the keys above ``prefix`` and the first ``remaining`` keys equal
    to it (in block order, over all chunks). ``before`` of the keys above
    ``prefix`` and ``equal_before`` of the keys equal to it are in earlier
    chunks.

    The function runs up to four 8-bit radix passes over LDS. Each pass has
    its own histogram. The function zeroes all histograms first, so no pass
    waits to clear one. With more than one chunk, each pass publishes the
    chunk's counts and takes its digit from the counts of every chunk
    (:func:`_shared_counts`), so every chunk of the row follows the same
    digits. The passes stop when the top keys include every key that is left
    in the chosen bin.
    """
    NW: gl.constexpr = gl.num_warps()
    kl: gl.constexpr = _select_layouts(NW, TILE)[0]
    # HIST_COPIES copies of each bin, picked by lane. The top digits of the
    # scores are mostly equal. With one copy, the atomics of a wave would
    # serialize on one bin (64-way).
    C: gl.constexpr = HIST_COPIES
    copies: gl.constexpr = gl.BlockedLayout([1, C], [64, 1], [NW, 1], [1, 0])
    cols = gl.arange(0, TILE, kl)
    bl: gl.constexpr = _select_layouts(NW, TILE)[1]
    bins = gl.arange(0, 256, bl)
    copy = (cols // (TILE // (64 * NW))) % C
    hist_smem = gl.allocate_shared_memory(
        gl.int32, [4 * 256, C], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    )
    flat_hist = hist_smem.reshape([4 * 256 * C])
    for start in gl.static_range(0, 4 * 256 * C, TILE):
        flat_hist.slice(start, TILE).store(gl.zeros([TILE], gl.int32, kl))
    gl.barrier()
    prefix = gl.to_tensor(0).to(gl.uint32)
    remaining = gl.to_tensor(TOPK_BLOCKS)
    bits = gl.to_tensor(0)
    done = gl.to_tensor(0)
    before = gl.to_tensor(0)
    equal_before = gl.to_tensor(0)
    for p in gl.static_range(4):
        if done == 0:
            for start in gl.static_range(0, MAX_CHUNK, TILE):
                if start < count:
                    keys = keys_smem.slice(start, TILE).load(kl)
                    _count_digits(keys, flat_hist, prefix, p, copy, C)
            gl.barrier()
            if chunks > 1:
                counts, earlier = _shared_counts(mb, hist_smem, chunk, chunks, p)
            else:
                counts = gl.convert_layout(
                    gl.sum(hist_smem.slice(p * 256, 256).load(copies), axis=1),
                    bl,
                )
                earlier = gl.zeros_like(counts)
            # at_least[b]: matching keys with digit >= b. The chosen digit is
            # the highest b with at_least[b] >= remaining. The keys above it
            # are at_least[digit + 1], the largest at_least below remaining.
            # The chosen bin holds at_least[digit] - above keys.
            at_least = gl.cumsum(counts, axis=0, reverse=True)
            enough = at_least >= remaining
            digit_plus, above, through = gl.reduce(
                (
                    gl.where(enough, bins + 1, 0),
                    gl.where(enough, 0, at_least),
                    gl.where(enough, at_least, 1 << 30),
                ),
                0,
                _select_combine,
            )
            prefix = prefix | ((digit_plus - 1).to(gl.uint32) << (24 - 8 * p))
            before += gl.sum(gl.where(bins >= digit_plus, earlier, 0), axis=0)
            equal_before = gl.sum(gl.where(bins + 1 == digit_plus, earlier, 0), axis=0)
            remaining = remaining - above
            bits = bits * 0 + (8 * p + 8)
            # Done when the rest of the chosen bin is exactly what is left.
            done = (through - above == remaining).to(gl.int32)
    return prefix, remaining, bits, before, equal_before


@gluon.constexpr_function
def _shared_groups(chunks):
    """Groups of ``SELECT_GROUP`` chunks that hold ``chunks`` chunks, a
    power of two (tensor shapes are)."""
    return 1 << (chunks // _dims.SELECT_GROUP - 1).bit_length()


@gluon.constexpr_function
def _shared_layouts(chunks, num_warps):
    """Layouts of :func:`_shared_counts` for ``chunks`` chunks a row:
    (the poll's ``[groups, SELECT_GROUP, 128]`` count words, where a thread
    holds the chunks of one group and the waves share out the groups;
    ``[groups, 128]`` sums of a group's chunks, where a thread holds every
    group; ``[256, HIST_COPIES]`` with a pair of bins per thread)."""
    groups = _shared_groups(chunks)
    # QsaDims.unsupported bounds a row's chunks: a wave holds every pair of
    # bins of its group.
    assert groups * 2 <= num_warps
    return (
        gl.BlockedLayout(
            [1, _dims.SELECT_GROUP, 1],
            [1, 1, 64],
            [groups, 1, num_warps // groups],
            [2, 1, 0],
        ),
        gl.BlockedLayout([groups, 2], [1, 64], [1, num_warps], [1, 0]),
        gl.BlockedLayout([2, int(HIST_COPIES)], [64, 1], [num_warps, 1], [1, 0]),
    )


@gluon.jit
def _shared_counts(mb, hist_smem, chunk, chunks, P: gl.constexpr):
    """Radix pass ``P`` of a row of ``chunks`` chunks, from chunk ``chunk``:
    publish the chunk's digit counts (histogram ``P`` in LDS), poll every
    chunk's, and return ``(counts, earlier)``: per digit, the keys of all
    chunks and of the chunks before this one.

    A word carries the counts of bins ``2 j`` (low half) and ``2 j + 1``: a
    chunk has fewer than 2^16 keys. Every chunk puts a pass's counts before
    it polls that pass, and a row's chunks are on distinct CTAs, so no chunk
    waits on one that waits on it.
    """
    NW: gl.constexpr = gl.num_warps()
    CHUNKS: gl.constexpr = schedule.dims(mb.plan).select_chunks
    GROUP: gl.constexpr = _dims.SELECT_GROUP
    G: gl.constexpr = _shared_groups(CHUNKS)
    pl: gl.constexpr = _shared_layouts(CHUNKS, NW)[0]
    gl_: gl.constexpr = _shared_layouts(CHUNKS, NW)[1]
    pairs: gl.constexpr = _shared_layouts(CHUNKS, NW)[2]
    bl: gl.constexpr = _select_layouts(NW, int(SELECT_TILE))[1]
    own = gl.sum(hist_smem.slice(P * 256, 256).load(pairs), axis=1)
    own_lo, own_hi = gl.split(gl.reshape(own, [128, 2]))
    j = gl.arange(0, 128, own_lo.type.layout)
    mb.put("sh", (P * CHUNKS + chunk) * 128 + j, own_lo | (own_hi << 16))
    g = gl.arange(0, G, gl.SliceLayout(1, gl.SliceLayout(2, pl)))[:, None, None]
    i = gl.arange(0, GROUP, gl.SliceLayout(0, gl.SliceLayout(2, pl)))[None, :, None]
    j = gl.arange(0, 128, gl.SliceLayout(0, gl.SliceLayout(1, pl)))[None, None, :]
    source = g * GROUP + i
    got = mb.poll("sh", (P * CHUNKS + gl.minimum(source, chunks - 1)) * 128 + j)
    # Each thread sums the chunks of its group. The sums of every group
    # then meet in LDS, where a thread reads all groups of its bins.
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    sums = ()
    for part in gl.static_range(4):
        words = (got >> (16 * (part % 2))) & 0xFFFF
        used = source < gl.where(part < 2, chunks, chunk)
        partial = gl.sum(gl.where(used, words, 0), axis=1)
        sums += (gl.allocate_shared_memory(gl.int32, [G, 128], flat, partial),)
    gl.barrier()
    counts = gl.join(
        gl.sum(sums[0].load(gl_), axis=0), gl.sum(sums[1].load(gl_), axis=0)
    )
    earlier = gl.join(
        gl.sum(sums[2].load(gl_), axis=0), gl.sum(sums[3].load(gl_), axis=0)
    )
    return (
        gl.convert_layout(gl.reshape(counts, [256]), bl),
        gl.convert_layout(gl.reshape(earlier, [256]), bl),
    )


@gluon.jit
def _count_digits(keys, flat_hist, prefix, p: gl.constexpr, copy, C: gl.constexpr):
    """Radix pass ``p``: count the 8-bit digits of the keys that match the
    digits chosen so far into histogram ``p`` (``C`` copies per bin)."""
    match = keys != 0
    if p > 0:
        match = match & ((keys >> (32 - 8 * p)) == (prefix >> (32 - 8 * p)))
    digits = ((keys >> (24 - 8 * p)) & 0xFF).to(gl.int32)
    flat_hist.atomic_scatter_add(
        gl.full_like(digits, 1), (p * 256 + digits) * C + copy, 0, mask=match
    )


@gluon.jit
def _select_combine(a0, a1, a2, b0, b1, b2):
    return gl.maximum(a0, b0), gl.maximum(a1, b1), gl.minimum(a2, b2)


@gluon.jit
def _emit_top(
    mb,
    keys_smem,
    first,
    count,
    prefix,
    remaining,
    bits,
    before,
    equal_before,
    MAX_CHUNK: gl.constexpr,
    TILE: gl.constexpr,
):
    """Publish to ``sel`` the top keys' blocks (see :func:`_radix_select`) of
    the chunk whose first ``count`` keys are in LDS, blocks ``first ..``, in
    block order, after the ``before + min(equal_before, remaining)`` that
    the earlier chunks publish."""
    kl: gl.constexpr = _select_layouts(gl.num_warps(), TILE)[0]
    cols = gl.arange(0, TILE, kl)
    threshold = prefix >> (32 - bits)
    # The equal keys the earlier chunks publish, and those still to take.
    equal_taken = gl.minimum(equal_before, remaining)
    written = before + equal_taken
    for start in gl.static_range(0, MAX_CHUNK, TILE):
        if start < count:
            keys = keys_smem.slice(start, TILE).load(kl)
            valid = keys != 0
            high = keys >> (32 - bits)
            above = valid & (high > threshold)
            equal = valid & (high == threshold)
            # One scan counts both: the keys above in the low half of a
            # word, the equal keys in the high half (a tile has fewer than
            # 2^16 keys).
            seen = gl.cumsum(above.to(gl.int32) + (equal.to(gl.int32) << 16), axis=0)
            equal_rank = (seen >> 16) - 1
            left = remaining - equal_taken
            take = above | (equal & (equal_rank < left))
            position = written + (seen & 0xFFFF) + gl.minimum(seen >> 16, left) - 1
            mb.put("sel", position, first + start + cols, mask=take)
            total = gl.max(seen, axis=0)
            taken = gl.minimum(total >> 16, left)
            written += (total & 0xFFFF) + taken
            equal_taken += taken


@gluon.jit
def topk_stage(mb, task, length, STAGE: gl.constexpr):
    """Q4 task ``task`` = chunk ``c`` of the row's blocks: the blocks of the
    chunk that are among the row's top ``TOPK_BLOCKS`` (ties: the lower
    block), published at their places in the ascending selection.

    A chunk is the smallest of ``SELECT_SMALL``, ``SELECT_TILE`` and
    ``SELECT_CHUNK`` blocks whose ``QsaDims.select_chunks`` chunks hold the
    row. A task's time is its instructions, a fixed count per tile, and the
    poll of its scores: at 131072 tokens, 32 tasks of 1024 blocks finish 7 us
    before 4 tasks of 8192. The selection does not depend on the chunks.
    """
    mb.stamp(STAGE, trace.START)
    CHUNKS: gl.constexpr = schedule.dims(mb.plan).select_chunks
    n = length // COMPRESS
    if n > TOPK_BLOCKS:
        if n <= CHUNKS * SELECT_SMALL:
            _topk_chunk(mb, task, n, SELECT_SMALL, SELECT_SMALL, SELECT_SMALL, STAGE)
        else:
            chunk_blocks = gl.where(
                n <= CHUNKS * SELECT_TILE, SELECT_TILE, SELECT_CHUNK
            )
            _topk_chunk(mb, task, n, chunk_blocks, SELECT_CHUNK, SELECT_TILE, STAGE)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _topk_chunk(
    mb,
    task,
    n,
    chunk_blocks,
    MAX_CHUNK: gl.constexpr,
    TILE: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Q4 task ``task`` of a row of ``n`` blocks in chunks of
    ``chunk_blocks`` blocks (at most ``MAX_CHUNK``), in tiles of ``TILE``
    keys."""
    first = task * chunk_blocks
    if first < n:
        kl: gl.constexpr = _select_layouts(gl.num_warps(), TILE)[0]
        flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
        keys_smem = gl.allocate_shared_memory(gl.uint32, [MAX_CHUNK], flat)
        cols = gl.arange(0, TILE, kl)
        # Poll the scores of the chunk once. The radix passes read LDS. Key 0
        # marks the entries past the last block.
        count = gl.minimum(n - first, chunk_blocks)
        for start in gl.static_range(0, MAX_CHUNK, TILE):
            if start < count:
                b = first + start + cols
                got = mb.poll("isc", gl.minimum(b, n - 1))
                keys = _ordered_key(got.to(gl.float32, bitcast=True))
                keys_smem.slice(start, TILE).store(gl.where(b < first + count, keys, 0))
        gl.barrier()
        mb.stamp(STAGE, trace.READY)
        chunks = (n + chunk_blocks - 1) // chunk_blocks
        prefix, remaining, bits, before, equal_before = _radix_select(
            mb, task, chunks, keys_smem, count, MAX_CHUNK, TILE
        )
        mb.stamp(STAGE, trace.COMPUTED)
        _emit_top(
            mb,
            keys_smem,
            first,
            count,
            prefix,
            remaining,
            bits,
            before,
            equal_before,
            MAX_CHUNK,
            TILE,
        )


@gluon.jit
def _attend_tokens(blk, L, tok, j, n, nsel, complete, cache):
    """``(slot, valid, launch, position)`` of attended tokens ``j``: their KV
    slots, and whether each is a token of this launch (position ``L - tok``
    or later: its K / V come from its row's mailbox, not the cache).

    Token ``j < 4 * nsel`` is ``4 * sel[j // 4] + j % 4`` (``blk``: the
    polled ``sel`` entry of ``j // 4``, or ``j // 4`` without the top-k).
    Later tokens are the tokens of the partial block, ``4 * complete ..``.
    """
    ok = j < n
    head = j < COMPRESS * nsel
    pos = gl.where(
        head, blk * COMPRESS + j % COMPRESS, COMPRESS * complete + (j - COMPRESS * nsel)
    )
    ok = ok & (pos >= 0) & (pos <= L) & (gl.where(head, blk < complete, True))
    page_size = cache.page_size
    page = gl.load(
        cache.full_table + gl.where(ok, pos, 0) // page_size, mask=ok, other=0
    )
    ok = ok & (page > 0)
    # Page ids are int32; their token slots pass int32 on large pools.
    slot = page.to(gl.int64) * page_size + pos % page_size
    return gl.where(ok, slot, 0), ok, ok & (pos >= L - tok), pos


@gluon.jit
def _attended(cache):
    """The number of attended tokens of ``cache``'s row (see
    :func:`_attend_tokens`)."""
    L = cache.length() - 1
    complete = (L + 1) // COMPRESS
    nsel = gl.minimum(complete, TOPK_BLOCKS)
    return COMPRESS * nsel + (L + 1 - COMPRESS * complete)


@gluon.jit
def used_splits(cache):
    """The splits of ``SPLIT_TOKENS`` tokens that hold ``cache``'s row's
    attended tokens."""
    return (_attended(cache) + SPLIT_TOKENS - 1) // SPLIT_TOKENS


@gluon.jit
def attention_stage(mb, task, tok, cache, CHAIN: gl.constexpr, STAGE: gl.constexpr):
    """Q5 task ``task`` = (KV head ``g``, split ``s``) of a row that is token
    ``tok`` of its request, of a launch of ``CHAIN`` tokens per request (the
    launch's ``Plan.chain``, also when ``mb`` is the view of one row)."""
    mb.stamp(STAGE, trace.START)
    # A split past the attended tokens has no work, and Q6 does not read it.
    if task % SPLITS < used_splits(cache):
        kv = _attention_issue(mb, task, tok, cache)
        gl.amd.hint.sched_barrier()
        _attention_finish(
            mb, task, tok, kv, cache.k_cache.dtype.element_ty, CHAIN, STAGE
        )
    # The next stage on this CTA issues its weight loads after every wave's
    # stores here. Else the late waves' stores queue behind those loads, and
    # Q6 waits about 10 us for them (4 rows).
    gl.barrier()


@gluon.jit
def attention_stage_pair(
    mb, task_a, task_b, tok, cache, CHAIN: gl.constexpr, STAGE: gl.constexpr
):
    """The two Q5 tasks of a CTA of a plan with two rounds of them, both of
    one KV head of one row: as :func:`attention_stage` of each.

    When ``task_b`` has tokens to attend (at 8 rows: the split of the
    partial block past the top-k blocks), both tasks' gathers issue before
    either attends, and both attend one poll of the row's q, k and v. The
    second task then costs its attention's instructions (5 us); after the
    first it cost its own poll, page reads and gather too (11 us).
    """
    mb.stamp(STAGE, trace.START)
    kv_dtype: gl.constexpr = cache.k_cache.dtype.element_ty
    used = used_splits(cache)
    if task_b % SPLITS < used:
        # The first task holds tokens when a later split does.
        kv_b = _attention_issue(mb, task_b, tok, cache)
        kv_a = _attention_issue(mb, task_a, tok, cache)
        gl.amd.hint.sched_barrier()
        ops = _attention_operands(mb, task_a, tok, kv_dtype, CHAIN, STAGE)
        _attention_attend(mb, task_b, kv_b, ops, kv_dtype, CHAIN, STAGE)
        _attention_attend(mb, task_a, kv_a, ops, kv_dtype, CHAIN, STAGE)
    else:
        if task_a % SPLITS < used:
            kv = _attention_issue(mb, task_a, tok, cache)
            gl.amd.hint.sched_barrier()
            _attention_finish(mb, task_a, tok, kv, kv_dtype, CHAIN, STAGE)
    # As attention_stage: the next stage's weight loads issue after every
    # wave's stores here.
    gl.barrier()


@gluon.constexpr_function
def _attention_layouts(nw, word):
    """(qk MFMA, pv MFMA, K operand, V operand, K load, V load) layouts of
    Q5. The loads give each lane 16 consecutive dims of a token, ``word``
    of them to an element: a token's row of a head is one contiguous run
    across 16 lanes."""
    qk_mma = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[1, nw]
    )
    pv_mma = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 16], transposed=True, warps_per_cta=[1, nw]
    )
    return (
        qk_mma,
        pv_mma,
        gl.DotOperandLayout(1, qk_mma, 8),
        gl.DotOperandLayout(1, pv_mma, 4),
        gl.BlockedLayout([16 // word, 1], [16, 4], [1, nw], [0, 1]),
        gl.BlockedLayout([1, 16 // word], [4, 16], [nw, 1], [1, 0]),
    )


@gluon.constexpr_function
def _attention_smem_layouts(word):
    """LDS layouts of Q5's K ``[HEAD, BN]`` and V ``[BN, HEAD]`` tiles: K's
    16-byte chunks swizzled by token, V's rows padded, so the MFMA operand
    reads hit distinct banks. ``word`` elements to a stored element give the
    same bytes at the same addresses."""
    return (
        gl.SwizzledSharedLayout(vec=8 // word, per_phase=1, max_phase=16, order=[0, 1]),
        gl.PaddedSharedLayout.with_identity_for(
            [[int(HEAD) // word, 16 // word]],
            [int(SPLIT_TOKENS), int(HEAD) // word],
            [1, 0],
        ),
    )


@gluon.jit
def _attention_issue(mb, task, tok, cache):
    """Issue Q5 task ``task``'s K / V gather from the cache.

    Returns ``(keys [HEAD, BN], values [BN, HEAD], valid, the launch masks
    and the positions of the keys and of the values, and the position of the
    request's first token in this launch)``, in the load layouts, the cache's
    elements packed in 64-bit words along ``HEAD``. The entries of the tokens
    of this launch are zero (they come from the mailbox).
    """
    g = task // SPLITS
    s = task % SPLITS
    L = cache.length() - 1
    complete = (L + 1) // COMPRESS
    nsel = gl.minimum(complete, TOPK_BLOCKS)
    n = COMPRESS * nsel + (L + 1 - COMPRESS * complete)
    first = s * SPLIT_TOKENS
    WORD: gl.constexpr = 64 // cache.k_cache.dtype.element_ty.primitive_bitwidth
    k_load: gl.constexpr = _attention_layouts(gl.num_warps(), WORD)[4]
    v_load: gl.constexpr = _attention_layouts(gl.num_warps(), WORD)[5]
    BN: gl.constexpr = SPLIT_TOKENS

    # Token slots in the K (columns) and V (rows) load layouts.
    jk = first + gl.arange(0, BN, gl.SliceLayout(0, k_load))
    jv = first + gl.arange(0, BN, gl.SliceLayout(1, v_load))
    end = gl.minimum(n, first + SPLIT_TOKENS)
    jk = gl.where(jk < end, jk, n)
    jv = gl.where(jv < end, jv, n)
    # Both layouts' block ids in one poll round trip. A split past the top-k
    # blocks' tokens (the partial block) does not wait for Q4.
    if (complete > TOPK_BLOCKS) & (first < COMPRESS * nsel):
        bk, bv = mb.poll_many(
            ("sel", "sel"),
            (
                gl.minimum(jk // COMPRESS, TOPK_BLOCKS - 1),
                gl.minimum(jv // COMPRESS, TOPK_BLOCKS - 1),
            ),
        )
    else:
        bk = jk // COMPRESS
        bv = jv // COMPRESS
    slot_k, ok_k, cur_k, pos_k = _attend_tokens(
        bk, L, tok, jk, n, nsel, complete, cache
    )
    slot_v, ok_v, cur_v, pos_v = _attend_tokens(
        bv, L, tok, jv, n, nsel, complete, cache
    )
    # The tiles stay packed, WORD cache elements to a 64-bit word, from the
    # gather to LDS: a lane's 16 BF16 dims of a token are 4 words
    # rather than 16 registers, and nothing unpacks or repacks them.
    # A word's address is its first element's (a row may start at any
    # element: the slot stride is the cache's).
    words: gl.constexpr = gl.pointer_type(gl.uint64)
    dk = WORD * gl.arange(0, HEAD // WORD, gl.SliceLayout(1, k_load))
    dv = WORD * gl.arange(0, HEAD // WORD, gl.SliceLayout(0, v_load))
    k_at = cache.k_cache + g * HEAD + slot_k[None, :] * cache.kv_stride + dk[:, None]
    v_at = cache.v_cache + g * HEAD + slot_v[:, None] * cache.kv_stride + dv[None, :]
    keys = gl.load(k_at.to(words, bitcast=True), mask=(ok_k & ~cur_k)[None, :], other=0)
    values = gl.load(
        v_at.to(words, bitcast=True), mask=(ok_v & ~cur_v)[:, None], other=0
    )
    return keys, values, ok_k, cur_k, pos_k, cur_v, pos_v, L - tok


@gluon.jit
def _attention_finish(
    mb, task, tok, kv, kv_dtype: gl.constexpr, CHAIN: gl.constexpr, STAGE: gl.constexpr
):
    """Q5 task ``task`` after :func:`_attention_issue`: poll q and the k / v of
    the request's tokens in this launch (rows ``-tok .. 0`` from this one),
    attend, publish the split's output and LSE."""
    ops = _attention_operands(mb, task, tok, kv_dtype, CHAIN, STAGE)
    _attention_attend(mb, task, kv, ops, kv_dtype, CHAIN, STAGE)


@gluon.jit
def _attention_operands(
    mb, task, tok, kv_dtype: gl.constexpr, CHAIN: gl.constexpr, STAGE: gl.constexpr
):
    """``(q, k, v)`` of Q5 task ``task``'s KV head (every split of the head
    has the same): q in the QK operand layout, and the LDS lines of the k / v
    of the request's tokens in this launch (rows ``-tok .. 0`` from this
    one), in the cache dtype."""
    D: gl.constexpr = schedule.dims(mb.plan)
    HEADS: gl.constexpr = D.heads
    GROUP: gl.constexpr = D.group
    V_OFF: gl.constexpr = D.v_off
    N: gl.constexpr = CHAIN
    NP: gl.constexpr = triton.next_power_of_2(N)
    g = task // SPLITS
    nw: gl.constexpr = gl.num_warps()
    WORD: gl.constexpr = 64 // kv_dtype.primitive_bitwidth
    qk_mma: gl.constexpr = _attention_layouts(nw, WORD)[0]
    q_layout: gl.constexpr = gl.DotOperandLayout(0, qk_mma, 8)

    # q of the GROUP heads of the KV head (rows GROUP .. 15 are zero), and k, v of
    # the tokens of the request in the launch ([token, HEAD]). Token u is row
    # u - tok from this one, and later tokens read this row. The poll uses
    # plain blocked layouts: the asm of the poll wants one value per register,
    # which MFMA operand layouts do not give.
    # The polls read pairs (two BF16 values), one load per pair: indexing
    # the values loads each pair twice and holds both in registers.
    ql: gl.constexpr = gl.BlockedLayout([1, 2], [2, 32], [nw, 1], [1, 0])
    tl_: gl.constexpr = gl.BlockedLayout([NP, 1], [1, 64], [1, nw], [1, 0])
    qr = gl.arange(0, 16, gl.SliceLayout(1, ql))[:, None]
    qp = gl.arange(0, HEAD // 2, gl.SliceLayout(0, ql))[None, :]
    u = gl.arange(0, NP, gl.SliceLayout(1, tl_))[:, None]
    p = gl.arange(0, HEAD // 2, gl.SliceLayout(0, tl_))[None, :]
    rows = mb.row_offset(gl.where(u <= tok, u - tok, 0))
    head = gl.minimum(g * GROUP + qr, HEADS - 1)
    got_q, got_k, got_v = mb.poll_many(
        ("qn", "kn", "qp"),
        (
            head * (HEAD // 2) + qp,
            rows + g * (HEAD // 2) + p,
            rows + (V_OFF + g * HEAD) // 2 + p,
        ),
    )
    mb.stamp(STAGE, trace.READY)
    q = _bf16_values(got_q)
    q_rows = gl.arange(0, 16, gl.SliceLayout(1, q.type.layout))[:, None]
    q = gl.where(q_rows < GROUP, q, 0.0).to(gl.bfloat16)
    q = gl.convert_layout(q, q_layout)
    # The tokens' k and v go through LDS once, in the cache dtype: Q2
    # published each k rounded to it, and each v rounds here as Q2 wrote it
    # (an FP8 E4M3 cache at unit scale holds values that BF16 represents
    # exactly).
    line: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    tok_k = gl.allocate_shared_memory(kv_dtype, [NP * HEAD], line)
    tok_v = gl.allocate_shared_memory(kv_dtype, [NP * HEAD], line)
    tok_k.store(gl.reshape(_bf16_values(got_k).to(kv_dtype), [NP * HEAD]))
    tok_v.store(gl.reshape(_bf16_values(got_v).to(kv_dtype), [NP * HEAD]))
    gl.barrier()
    return q, tok_k, tok_v


@gluon.jit
def _attention_attend(
    mb, task, kv, ops, kv_dtype: gl.constexpr, CHAIN: gl.constexpr, STAGE: gl.constexpr
):
    """Attend Q5 task ``task``'s tokens (``kv`` of :func:`_attention_issue`,
    ``ops`` of :func:`_attention_operands`) and publish the split's output
    and LSE."""
    keys, values, ok_k, cur_k, pos_k, cur_v, pos_v, start = kv
    q, tok_k, tok_v = ops
    D: gl.constexpr = schedule.dims(mb.plan)
    HEADS: gl.constexpr = D.heads
    GROUP: gl.constexpr = D.group
    N: gl.constexpr = CHAIN
    NP: gl.constexpr = triton.next_power_of_2(N)
    g = task // SPLITS
    s = task % SPLITS
    nw: gl.constexpr = gl.num_warps()
    WORD: gl.constexpr = 64 // kv_dtype.primitive_bitwidth
    WORDS: gl.constexpr = HEAD // WORD
    qk_mma: gl.constexpr = _attention_layouts(nw, WORD)[0]
    pv_mma: gl.constexpr = _attention_layouts(nw, WORD)[1]
    k_layout: gl.constexpr = _attention_layouts(nw, WORD)[2]
    p_layout: gl.constexpr = gl.DotOperandLayout(0, pv_mma, 4)
    v_layout: gl.constexpr = _attention_layouts(nw, WORD)[3]
    BN: gl.constexpr = SPLIT_TOKENS
    # Each column's token of this launch replaces the column: one LDS gather
    # of its packed row and one select per register, whatever the chain.
    own_k = tok_k.reinterpret(
        gl.uint64, [WORDS, NP], gl.SwizzledSharedLayout(1, 1, 1, [0, 1])
    )
    own_v = tok_v.reinterpret(
        gl.uint64, [NP, WORDS], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    )
    # A launch token is at ``start + (0 .. tok)``; the other columns gather
    # token 0 and keep the cache's value.
    tok_col = gl.where(cur_k, pos_k - start, 0)
    at_k = tok_col[None, :] + gl.zeros_like(keys).to(gl.int32)
    keys = gl.where(cur_k[None, :], own_k.gather(at_k, 1), keys)
    tok_row = gl.where(cur_v, pos_v - start, 0)
    at_v = tok_row[:, None] + gl.zeros_like(values).to(gl.int32)
    values = gl.where(cur_v[:, None], own_v.gather(at_v, 0), values)
    # The gathered tiles reach the MFMA layouts through LDS in the cache
    # dtype (the gathers read whole rows; the operand layouts' 8-byte
    # pieces of 16 tokens would not), and widen to BF16 there, as the
    # regular sparse kernel reads an FP8 cache.
    k_smem_layout: gl.constexpr = _attention_smem_layouts(1)[0]
    v_smem_layout: gl.constexpr = _attention_smem_layouts(1)[1]
    k_packed: gl.constexpr = _attention_smem_layouts(WORD)[0]
    v_packed: gl.constexpr = _attention_smem_layouts(WORD)[1]
    k_smem = gl.allocate_shared_memory(gl.uint64, [WORDS, BN], k_packed, keys)
    v_smem = gl.allocate_shared_memory(gl.uint64, [BN, WORDS], v_packed, values)
    k_smem = k_smem.reinterpret(kv_dtype, [HEAD, BN], k_smem_layout)
    v_smem = v_smem.reinterpret(kv_dtype, [BN, HEAD], v_smem_layout)
    gl.barrier()
    k_op = k_smem.load(k_layout).to(gl.bfloat16)
    scores = gl.zeros([16, BN], gl.float32, qk_mma)
    scores = gl.amd.cdna4.mfma(q, k_op, scores)
    valid = gl.convert_layout(ok_k, gl.SliceLayout(0, qk_mma))
    scores = gl.where(valid[None, :], scores * QK_SCALE, float("-inf"))
    m = gl.max(scores, axis=1)
    m_safe = gl.where(m == float("-inf"), 0.0, m)
    p = gl.exp2(scores - m_safe[:, None])
    l = gl.sum(p, axis=1)
    p_op = gl.convert_layout(p.to(gl.bfloat16), p_layout)
    v_op = v_smem.load(v_layout).to(gl.bfloat16)
    acc = gl.zeros([16, HEAD], gl.float32, pv_mma)
    acc = gl.amd.cdna4.mfma(p_op, v_op, acc)
    mb.stamp(STAGE, trace.COMPUTED)
    l_acc = gl.convert_layout(l, gl.SliceLayout(1, pv_mma))
    out = acc / gl.where(l_acc > 0, l_acc, 1.0)[:, None]
    lse = gl.where(l > 0, m + gl.log2(gl.where(l > 0, l, 1.0)), float("-inf"))
    r = gl.arange(0, 16, gl.SliceLayout(1, pv_mma))
    c = gl.arange(0, HEAD, gl.SliceLayout(0, pv_mma))
    part = ((s * KV_HEADS + g) * GROUP + r[:, None]) * HEAD + c[None, :]
    mb.put("part", part, out.to(gl.int32, bitcast=True), mask=(r < GROUP)[:, None])
    rl = gl.arange(0, 16, gl.SliceLayout(1, qk_mma))
    mb.put(
        "lse",
        s * HEADS + g * GROUP + rl,
        lse.to(gl.int32, bitcast=True),
        mask=rl < GROUP,
    )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _bf16_values(words):
    """FP32 ``[..., 2 n]`` of the BF16 pairs ``words [..., n]``: value ``2 p``
    is the low half of pair ``p``."""
    lo = (words << 16).to(gl.float32, bitcast=True)
    hi = (words & -65536).to(gl.float32, bitcast=True)
    shape: gl.constexpr = [words.shape[0], 2 * words.shape[1]]
    return gl.reshape(gl.join(lo, hi), shape)


@gluon.jit
def merge_stage(mb, task, cache, STAGE: gl.constexpr):
    """Q6 task ``task`` = (head ``h``, dims ``128 * half ..``) of
    ``cache``'s row: the LSE merge of the splits that hold its tokens."""
    mb.stamp(STAGE, trace.START)
    D: gl.constexpr = schedule.dims(mb.plan)
    HEADS: gl.constexpr = D.heads
    GROUP: gl.constexpr = D.group
    h = task // 2
    half = task % 2
    g = h // GROUP
    hh = h % GROUP
    NW: gl.constexpr = gl.num_warps()
    # [split, dim]: wave w holds splits 8 (w // 2) .. 8 (w // 2) + 7, so a
    # wave without a used split skips the poll.
    ml: gl.constexpr = gl.BlockedLayout([SPLITS // 4, 1], [1, 64], [4, NW // 4], [1, 0])
    s = gl.arange(0, SPLITS, gl.SliceLayout(1, ml))
    c = half * 128 + gl.arange(0, 128, gl.SliceLayout(0, ml))
    used = used_splits(cache)
    # Q2 published the gate long before Q5 ends: this poll returns while
    # Q5 runs.
    gate = (h * 2 * HEAD + HEAD + c) // 2
    (got_g,) = mb.poll_many(("qp",), (gate,))
    # The pairs of a split past the used ones repeat the last used one.
    sp = gl.minimum(s, used - 1)
    part = ((sp[:, None] * KV_HEADS + g) * GROUP + hh) * HEAD + c[None, :]
    lanes = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
    spin = (lanes // 64 // (NW // 4) * (SPLITS // 4) < used).to(gl.int32)
    got_p, got_l = mb.poll_many_waves(("part", "lse"), (part, sp * HEADS + h), spin)
    mb.stamp(STAGE, trace.READY)
    on = s < used
    lse = gl.where(on, got_l.to(gl.float32, bitcast=True), float("-inf"))
    top = gl.max(lse, axis=0)
    w = gl.exp2(lse - top)
    p = gl.where(on[:, None], got_p.to(gl.float32, bitcast=True), 0.0)
    out = gl.sum(p * w[:, None], axis=0) / gl.sum(w, axis=0)
    a = out.to(gl.bfloat16).to(gl.float32)
    gated = a * mx.sigmoid(mx.bf16_half(got_g, HEAD + c))
    mb.stamp(STAGE, trace.COMPUTED)
    mx.put_bf16(mb, "obf", (h * HEAD + half * 128) // 2, gated)
    mb.stamp(STAGE, trace.END)


__all__ = [
    "ATTN_TASKS",
    "Cache",
    "MERGE_ROWS",
    "SCORE_ROWS",
    "SCORE_TASKS",
    "Weights",
    "attention_stage",
    "attention_stage_pair",
    "merge_rows",
    "merge_stage",
    "projection_stage",
    "prologue_stage",
    "prologue_tasks",
    "regions",
    "score_groups",
    "score_stage",
    "topk_stage",
    "used_splits",
    "write_regions",
    "write_stages",
]
