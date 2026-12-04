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

"""The dimensions of a Qwen4-Exp decoder layer that its monokernel serves.

A plan carries its layer's :class:`DeltaDims` or :class:`QsaDims`
(``Plan.dims``), and the stages read them from the plan at compile time
(``schedule.dims(plan)``). So one kernel source serves every geometry of the
architecture (Qwen3.8-Flash-Next, Qwen4-35B-A3B, ...) and each geometry
compiles its own launches; the dimensions are fixed once the server starts.

The fields are the dimensions that differ between the served checkpoints.
The ones every checkpoint of the architecture shares stay constants of the
stage modules, and the packing checks them on the weights: 4
hyper-connection streams, 128-wide Gated DeltaNet heads with a 4-tap conv,
256-wide attention heads with 64 rotary dims, the indexer's 4 heads of 128
with 4-token blocks and a 512-block top-k, and the PLE block's 16 n-gram
heads with a 9-tap state.

:meth:`Dims.unsupported` states the geometries a stage's structure serves
(task counts that fit the grid, tiles that divide a width, the MFMA rows of
a head group, LDS layouts of powers of two). The packing refuses any other
geometry (``weights.UnsupportedLayer``), and the kernel boundary's
``prepare_*`` then returns None.
"""

from __future__ import annotations

from dataclasses import dataclass

from tokenspeed_kernel_amd._triton import gl

STREAMS = gl.constexpr(4)  # hyper-connection streams
EPS = gl.constexpr(1e-6)  # RMS norm epsilon
GRID = 256  # resident CTAs of a launch (one per CU)

GDN_HEAD = 128  # Gated DeltaNet key and value head width
QSA_HEAD = 256  # attention head width
TILE_ROWS = 64  # projection rows of a B1 / Q1 / P1 task
# The indexer's projection rows: 4 index q heads of 128, then the index key.
INDEX_ROWS = 640
# The indexer's selection (qsa.py Q3 / Q4): blocks of 4 tokens; a Q4 task
# selects from a chunk of blocks, a Q4M or Q4F task from the candidates of up
# to 8 chunks or groups; a Q3 task stages pages of 64 compressed keys.
INDEX_COMPRESS = 4
SELECT_CHUNK = 8192
SELECT_FAN_IN = 8
SCORE_TASKS = 255
SCORE_PAGE = 64


def _pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


@dataclass(frozen=True)
class Dims:
    """The dimensions that every layer kind's stages read (the mixers, the
    output projection's combine and the MoE).

    Args:
        hidden: Width of one hyper-connection stream (the model's hidden size).
        lowrank: The hyper-connection mixers' low rank.
        experts: Routed experts.
        top_k: Routed experts a token takes.
        inter: Intermediate width of a routed expert and of the shared
            expert.
    """

    hidden: int
    lowrank: int
    experts: int
    top_k: int
    inter: int

    @property
    def width(self) -> int:
        """The layer's streams, ``STREAMS * hidden`` values a row."""
        return int(STREAMS) * self.hidden

    # The hyper-connection mixers (hc.py).
    @property
    def groups(self) -> int:
        """32-value groups of a stream."""
        return self.hidden // 32

    @property
    def group_slots(self) -> int:
        """A stream's groups in a tile of a power of two."""
        return _pow2(self.groups)

    @property
    def lowrank_tasks(self) -> int:
        """A mixer reduce stage's low-rank tasks: 16 low-rank columns of one
        stream, for every row."""
        return self.lowrank // 16 * int(STREAMS)

    @property
    def mix_tasks(self) -> int:
        """A mixer mix stage's tasks: 32 columns of every stream."""
        return self.hidden // 32

    @property
    def up_kits(self) -> int:
        """32-value k-iterations of the mixers' up projection."""
        return self.lowrank // 32

    # The output projection's combine (out_proj.py) and the MoE down stage.
    @property
    def column_tasks(self) -> int:
        """Tasks of 16 hidden columns (C1, M5)."""
        return self.hidden // 16

    # The MoE (moe.py, moe_bf16.py).
    @property
    def ranks(self) -> int:
        """The routed top k, then the shared expert."""
        return self.top_k + 1

    @property
    def router_tasks(self) -> int:
        """M3 tasks a row group: blocks of 8 experts, then the shared expert
        gate."""
        return self.experts // 8 + 1

    @property
    def rank_blocks(self) -> int:
        """32-column intermediate blocks of a rank (an MXFP4 M4 task's)."""
        return self.inter // 32

    @property
    def up_blocks(self) -> int:
        """32-column intermediate blocks of every rank."""
        return self.ranks * self.rank_blocks

    @property
    def hidden_kits(self) -> int:
        """MXFP4 k-iterations (128 values) of the hidden width."""
        return self.hidden // 128

    @property
    def inter_kits(self) -> int:
        """MXFP4 k-iterations (128 values) of the intermediate width."""
        return self.inter // 128

    @property
    def w13_cells(self) -> int:
        """256-wide ``"n32"`` K cells of the hidden width."""
        return self.hidden // 256

    @property
    def w2_cells(self) -> int:
        """256-wide ``"n32"`` K cells of the intermediate width, padded to
        whole cells."""
        return -(-self.inter // 256)

    @property
    def logit_slots(self) -> int:
        """The routing's logit words (two experts each) a row."""
        return self.experts // 2

    # The PLE block (ple.py).
    @property
    def ple_rows(self) -> int:
        """``kv_proj`` rows: the key (the streams' width), then the value."""
        return self.width + self.hidden

    @property
    def ngram_dim(self) -> int:
        """Values of one n-gram head's table row (16 heads a row)."""
        return self.hidden // 16

    def unsupported(self) -> list[str]:
        """The structural preconditions of the shared stages that this
        geometry breaks (none: the stages serve it)."""
        reasons = []
        if self.hidden % 256 or not 512 <= self.hidden <= 4096:
            # MXFP4 K cells of 256; PLE conv tasks of 256 channels; C1 / M5
            # tasks of 16 columns fit one round of the grid; a stream tile of
            # at most 128 groups.
            reasons.append(
                f"hidden {self.hidden}: not a multiple of 256 in [512, 4096]"
            )
        if self.lowrank % 32 or not 32 <= self.lowrank <= 512:
            # The up projection's k-iterations fill at most 16 LDS slots.
            reasons.append(f"lowrank {self.lowrank}: not a multiple of 32 up to 512")
        if self.lowrank_tasks + 8 * 8 > GRID:
            reasons.append(f"lowrank {self.lowrank}: reduce tasks exceed the grid")
        if self.experts not in (128, 256, 512):
            # The routing holds a row's logit words in whole wave lanes (a
            # power of two of 64 or more) and keys an expert in 9 bits.
            reasons.append(f"{self.experts} experts: not 128, 256 or 512")
        if not 1 <= self.top_k <= 15:
            # The routed ranks and the shared expert take one lane each of 16.
            reasons.append(f"top_k {self.top_k}: not 1 to 15")
        if self.inter % 128 or not 128 <= self.inter <= 1024:
            # Whole MXFP4 k-iterations, at most 8 in M5's LDS and 4 scale
            # cells in its 1 KiB scale runs.
            reasons.append(f"inter {self.inter}: not a multiple of 128 up to 1024")
        elif self.up_blocks > GRID:
            reasons.append(
                f"top_k {self.top_k}, inter {self.inter}: M4 tasks exceed the grid"
            )
        return reasons


@dataclass(frozen=True)
class DeltaDims(Dims):
    """The dimensions of a Gated DeltaNet layer.

    Args:
        key_heads: Key (and query) heads of 128.
        value_heads: Value heads of 128.
    """

    key_heads: int
    value_heads: int

    @property
    def key_dim(self) -> int:
        """Width of q (and of k)."""
        return self.key_heads * GDN_HEAD

    @property
    def value_dim(self) -> int:
        """Width of v, z and the attention output."""
        return self.value_heads * GDN_HEAD

    @property
    def qkv(self) -> int:
        """Conv channels: q | k | v."""
        return 2 * self.key_dim + self.value_dim

    @property
    def proj_rows(self) -> int:
        """``in_proj_qkvzba`` rows: q | k | v | z | b | a."""
        return self.qkv + self.value_dim + 2 * self.value_heads

    @property
    def conv_tasks(self) -> int:
        """B1 tasks of conv channels."""
        return self.qkv // TILE_ROWS

    @property
    def proj_tasks(self) -> int:
        """B1 tasks: the conv tasks, then the z tasks (each also one b / a
        logit)."""
        return (self.qkv + self.value_dim) // TILE_ROWS

    @property
    def out_k(self) -> int:
        """K of the output projection."""
        return self.value_dim

    def unsupported(self) -> list[str]:
        reasons = super().unsupported()
        if self.key_heads < 1 or self.value_heads % self.key_heads:
            reasons.append(
                f"{self.value_heads} value heads are no groups of "
                f"{self.key_heads} key heads"
            )
        if self.proj_tasks > GRID:
            reasons.append(f"in_proj_qkvz: {self.proj_tasks} B1 tasks exceed the grid")
        return reasons


@dataclass(frozen=True)
class QsaDims(Dims):
    """The dimensions of a QSA attention layer.

    Args:
        heads: Query heads of 256.
        kv_heads: KV heads of 256.
        max_blocks: Index blocks of the longest context the layer serves
            (:meth:`blocks_of`): what the score region, Q4's chunks per row
            and Q3's staged pages are sized for.
    """

    heads: int
    kv_heads: int
    max_blocks: int = SELECT_FAN_IN * SELECT_CHUNK

    @staticmethod
    def blocks_of(max_positions: int) -> int:
        """``max_blocks`` for contexts of up to ``max_positions`` tokens:
        their blocks, in whole groups of ``SELECT_FAN_IN`` chunks."""
        group = SELECT_FAN_IN * SELECT_CHUNK
        return max(1, -(-max_positions // (INDEX_COMPRESS * group))) * group

    @property
    def select_chunks(self) -> int:
        """Q4 tasks a row: chunks of ``SELECT_CHUNK`` blocks."""
        return self.max_blocks // SELECT_CHUNK

    @property
    def select_groups(self) -> int:
        """Q4M tasks a row: groups of ``SELECT_FAN_IN`` chunks whose
        candidates a middle level reduces for Q4F. 0 when Q4F reads every
        chunk's candidates itself."""
        chunks = self.select_chunks
        return chunks // SELECT_FAN_IN if chunks > SELECT_FAN_IN else 0

    @property
    def score_pages(self) -> int:
        """Pages of compressed keys a Q3 task's run of blocks spans at most,
        a power of two."""
        run = -(-self.max_blocks // SCORE_TASKS)
        return _pow2(-(-(run + SCORE_PAGE - 1) // SCORE_PAGE))

    @property
    def group(self) -> int:
        """Query heads a KV head."""
        return self.heads // self.kv_heads

    @property
    def q_gate(self) -> int:
        """Rows of ``[q | gate]`` per head, the start of k."""
        return 2 * self.heads * QSA_HEAD

    @property
    def v_off(self) -> int:
        return self.q_gate + self.kv_heads * QSA_HEAD

    @property
    def qkv_n(self) -> int:
        """``qkv_proj`` rows."""
        return self.v_off + self.kv_heads * QSA_HEAD

    @property
    def proj_n(self) -> int:
        """Q1's rows: ``qkv_proj``, then ``index_qk_proj``."""
        return self.qkv_n + INDEX_ROWS

    @property
    def qkv_tasks(self) -> int:
        return self.qkv_n // TILE_ROWS

    @property
    def proj_tasks(self) -> int:
        return self.proj_n // TILE_ROWS

    @property
    def merge_tasks(self) -> int:
        """Q6 tasks a row: 128 dims of a head."""
        return 2 * self.heads

    @property
    def out_k(self) -> int:
        """K of the output projection."""
        return self.heads * QSA_HEAD

    def unsupported(self) -> list[str]:
        reasons = super().unsupported()
        if self.kv_heads < 1 or self.heads % self.kv_heads or self.group > 16:
            # A KV head's query heads are the 16 rows of one MFMA.
            reasons.append(
                f"{self.heads} query heads are no groups of at most 16 for "
                f"{self.kv_heads} KV heads"
            )
        if self.kv_heads != 2:
            # Q5's 64 tasks a row: 2 KV heads of 32 splits.
            reasons.append(f"{self.kv_heads} KV heads: not 2")
        if self.proj_tasks > GRID:
            reasons.append(f"qkv_proj: {self.proj_tasks} Q1 tasks exceed the grid")
        group = SELECT_FAN_IN * SELECT_CHUNK
        if (
            self.max_blocks % group
            or not 1 <= self.max_blocks // group <= SELECT_FAN_IN
            or self.select_chunks * 8 > GRID
        ):
            # Q4 is one round of chunks at the most rows of a launch (8),
            # and Q4F reads at most SELECT_FAN_IN groups.
            reasons.append(
                f"contexts of {INDEX_COMPRESS * self.max_blocks} tokens: more "
                f"than {INDEX_COMPRESS * GRID // 8 * SELECT_CHUNK}"
            )
        if 2 * self.merge_tasks > 96:
            # Q6's tasks of 2 rows fit on the CTAs before C1's (layer.C1_BASE).
            reasons.append(f"{self.heads} query heads: Q6 tasks exceed CTAs 0-95")
        return reasons


__all__ = [
    "Dims",
    "DeltaDims",
    "EPS",
    "GDN_HEAD",
    "GRID",
    "INDEX_COMPRESS",
    "INDEX_ROWS",
    "QSA_HEAD",
    "QsaDims",
    "SCORE_PAGE",
    "SCORE_TASKS",
    "SELECT_CHUNK",
    "SELECT_FAN_IN",
    "STREAMS",
    "TILE_ROWS",
]
