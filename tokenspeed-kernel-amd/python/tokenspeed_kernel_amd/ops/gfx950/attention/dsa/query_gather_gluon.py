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

"""GFX950 TP8 query projection, gather, and W_UK absorption."""

from __future__ import annotations

from typing import NamedTuple

import torch
from tokenspeed_kernel_amd._extern import (
    extern_compile_options,
    release_wait_vmem,
    sleep_one,
)
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail.peer_memory import PeerBuffer

cdna4 = gl.amd.cdna4

WORLD = 8
HEADS = 12
Q_LORA = 1536
Q_NOPE = 128
Q_ROPE = 64
Q_HEAD = Q_NOPE + Q_ROPE
Q_COLUMNS = HEADS * Q_HEAD
KV_LORA = 512
OUT_HEAD = KV_LORA + Q_ROPE
TILE = 16
MAX_ROWS = 480
MAX_TILES = MAX_ROWS // TILE
MIN_COLUMNS = 16
MAX_COLUMN_BLOCKS = Q_COLUMNS // MIN_COLUMNS

_WORLD = gl.constexpr(WORLD)
_HEADS = gl.constexpr(HEADS)
_Q_LORA = gl.constexpr(Q_LORA)
_Q_NOPE = gl.constexpr(Q_NOPE)
_Q_ROPE = gl.constexpr(Q_ROPE)
_Q_HEAD = gl.constexpr(Q_HEAD)
_Q_HEAD_PAD = gl.constexpr(256)
_Q_COLUMNS = gl.constexpr(Q_COLUMNS)
_KV_LORA = gl.constexpr(KV_LORA)
_OUT_HEAD = gl.constexpr(OUT_HEAD)
_STREAM = gl.constexpr(cdna4.CachePolicy(nontemporal=True))
_TILE = gl.constexpr(TILE)
_MAX_TILES = gl.constexpr(MAX_TILES)
_MIN_COLUMNS = gl.constexpr(MIN_COLUMNS)

AREA_ELEMENTS = WORLD * MAX_TILES * TILE * Q_COLUMNS
AREA_BYTES = AREA_ELEMENTS * 2
READY_OFFSET = 2 * AREA_BYTES
READY_WORDS = WORLD * MAX_TILES * MAX_COLUMN_BLOCKS
FREE_OFFSET = READY_OFFSET + READY_WORDS * 4
BUFFER_BYTES = FREE_OFFSET + 256

_AREA_BYTES = gl.constexpr(AREA_BYTES)
_READY_OFFSET = gl.constexpr(READY_OFFSET)
_FREE_OFFSET = gl.constexpr(FREE_OFFSET)
_READY_BYTES = gl.constexpr(READY_WORDS * 4)


class LatentWrite(NamedTuple):
    """The optional latent-cache write performed by a query-gather launch.

    Attributes:
        latent: BF16 ``[rows, 576]`` latent rows.
        kv_buffer: FP8 paged cache receiving the rows.
        slots: Flattened destination slot per row.
        write_mask: Optional row mask; false rows are not written.
        sanitize: Whether to replace NaNs and clamp before FP8 conversion.
        max_finite: Largest magnitude representable by both source and cache.
    """

    latent: torch.Tensor
    kv_buffer: torch.Tensor
    slots: torch.Tensor
    write_mask: torch.Tensor | None
    sanitize: bool
    max_finite: float


class GluonQueryGatherConfig(NamedTuple):
    """One row tier of the fused query-gather launch.

    Attributes:
        columns: Q_B output columns projected and pushed by one producer block.
        tile_splits: Partitions of the tier's 16-row tiles across producers.
        num_warps: Waves in each producer and consumer program.
        bound: Inclusive row ceiling and static row extent of this tier.
        stagger: Per-tile-split delay factor before its first push.
    """

    columns: int
    tile_splits: int
    num_warps: int
    bound: int
    stagger: int


_TIERS = (
    (16, 16, 1, 8, 0),
    (32, 32, 2, 8, 0),
    (48, 32, 3, 4, 0),
    (64, 32, 3, 4, 0),
    (80, 32, 3, 4, 0),
    (96, 32, 3, 4, 0),
    (128, 32, 3, 4, 3),
    (160, 32, 4, 4, 3),
    (192, 32, 4, 4, 3),
    (256, 64, 4, 8, 0),
    (288, 64, 4, 8, 0),
    (336, 64, 4, 8, 0),
    (384, 64, 4, 8, 0),
    (432, 64, 4, 8, 0),
    (480, 64, 4, 8, 0),
)


def pack_q_b(weight: torch.Tensor) -> torch.Tensor:
    """Reorder a rank's Q_B weight into the producers' operand order.

    Per 16-column tile and 32-wide K step, each lane's eight consecutive K
    values of one column form one 16-byte run.

    Args:
        weight: Contiguous BF16 Q_B weight ``[2304, 1536]``.

    Returns:
        A contiguous BF16 ``[2304, 1536]`` tensor in producer operand order.
    """
    return (
        weight.view(Q_COLUMNS // 16, 16, Q_LORA // 32, 4, 8)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .view(Q_COLUMNS, Q_LORA)
    )


def gluon_query_gather_config(rows: int) -> GluonQueryGatherConfig:
    """Select the first fused query-gather launch tier covering ``rows``.

    Args:
        rows: Positive number of query rows in the collective call.

    Returns:
        The launch configuration whose inclusive row bound covers ``rows``.

    Raises:
        ValueError: If positive ``rows`` exceeds ``MAX_ROWS``.
    """
    for bound, columns, tile_splits, num_warps, stagger in _TIERS:
        if rows <= bound:
            return GluonQueryGatherConfig(
                columns, tile_splits, num_warps, bound, stagger
            )
    raise ValueError(f"the fused query gather cannot serve {rows} rows")


@gluon.constexpr_function
def _staged_layout(columns, tile):
    """A head's staged tile as [tile, 256] columns, stored like the data area
    as [256 // columns][tile][columns]."""
    bases = [[0, 1 << i] for i in range(columns.bit_length() - 1)]
    bases += [[1 << i, 0] for i in range(tile.bit_length() - 1)]
    bases += [[0, columns << i] for i in range((256 // columns).bit_length() - 1)]
    return gl.SharedLinearLayout(offset_bases=bases)


def _grid(config: GluonQueryGatherConfig) -> tuple[int, int]:
    column_blocks = Q_COLUMNS // config.columns
    producers = WORLD * triton.cdiv(column_blocks, WORLD) * config.tile_splits
    consumers = (WORLD // config.num_warps) * WORLD * HEADS
    return producers, consumers


MAX_PROGRAMS = max(
    sum(_grid(GluonQueryGatherConfig(columns, splits, warps, bound, stagger)))
    for bound, columns, splits, warps, stagger in _TIERS
)
_MAX_PROGRAMS = gl.constexpr(MAX_PROGRAMS)


@gluon.jit
def _thread_ids(NUM_WARPS: gl.constexpr):
    return gl.arange(
        0, 64 * NUM_WARPS, layout=gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    )


@gluon.jit
def _publish_word(
    peers,
    byte_offset,
    region_bytes: gl.constexpr,
    index,
    value,
    NUM_WARPS: gl.constexpr,
):
    """Have lane 0 publish one word to every peer."""
    tid = _thread_ids(NUM_WARPS)
    for peer_rank in gl.static_range(_WORLD):
        region = cdna4.buffer.make_buffer_descriptor(
            (peers[peer_rank].to(gl.uint64) + byte_offset).to(
                gl.pointer_type(gl.int32)
            ),
            region_bytes,
        )
        cdna4.buffer.store(
            tid * 0 + value,
            region,
            tid * 0 + index,
            mask=tid == 0,
            scope="sys",
        )


@gluon.jit
def _bit_or(left, right):
    return left | right


@gluon.jit
def _wait_words_from(desc, first, count, target, seen, NUM_WARPS: gl.constexpr):
    """Wait until the ``count`` words from ``first`` (at most one a lane) reach
    ``target``, starting from the words ``seen`` loaded earlier, so that words
    already set cost no load."""
    tid = _thread_ids(NUM_WARPS)
    live = tid < count
    pending = gl.max(gl.where(live & ((seen - target) < 0), 1, 0), axis=0)
    while pending != 0:
        sleep_one()
        seen = cdna4.buffer.atomic_load(
            desc, first + tid, mask=live, sem="relaxed", scope="sys"
        )
        pending = gl.max(gl.where(live & ((seen - target) < 0), 1, 0), axis=0)


@gluon.jit
def _load_projection_rows(
    x_desc,
    rows,
    stride,
    tile,
    wave,
    row,
    k,
    step,
    K_STEPS_PER_WAVE: gl.constexpr,
):
    token = tile * _TILE + row
    offsets = (
        token[None, :, None] * stride
        + (wave[:, None, None] * K_STEPS_PER_WAVE + step) * 32
        + k[None, None, :]
    )
    offsets = gl.max_contiguous(gl.multiple_of(offsets, [1, 1, 8]), [1, 1, 8])
    return cdna4.buffer.load(x_desc, offsets, mask=token[None, :, None] < rows)


@gluon.jit
def _write_latent_part(
    latent_ptr,
    latent_stride,
    kv_ptr,
    kv_stride_t,
    kv_stride_p,
    slots_ptr,
    slot_stride,
    write_mask_ptr,
    rows,
    first,
    COLUMN: gl.constexpr,
    WIDTH: gl.constexpr,
    LAYOUT: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    HAS_WRITE_MASK: gl.constexpr,
    SANITIZE: gl.constexpr,
    MAX_FINITE: gl.constexpr,
):
    """One latent row a wave: ``WIDTH`` columns from ``COLUMN`` into the FP8
    cache at the row's slot, as the MLA prologue's store writes them."""
    token = first + gl.arange(0, NUM_WARPS, layout=gl.SliceLayout(1, LAYOUT))
    column = COLUMN + gl.arange(0, WIDTH, layout=gl.SliceLayout(0, LAYOUT))
    live = token < rows
    loc = gl.load(slots_ptr + token * slot_stride, mask=live, other=0).to(gl.int64)
    store = live
    if HAS_WRITE_MASK:
        store = store & (gl.load(write_mask_ptr + token, mask=live, other=0) != 0)
    x = gl.load(
        latent_ptr + token[:, None].to(gl.int64) * latent_stride + column[None, :],
        mask=live[:, None],
        other=0.0,
    )
    if SANITIZE:
        x = x.to(gl.float32)
        x = gl.where(x != x, 0.0, x)
        x = gl.minimum(gl.maximum(x, -MAX_FINITE), MAX_FINITE)
    dest = kv_ptr + (loc // PAGE_SIZE) * kv_stride_p + (loc % PAGE_SIZE) * kv_stride_t
    gl.store(
        dest[:, None] + column[None, :],
        x.to(kv_ptr.dtype.element_ty),
        mask=store[:, None],
    )


def _launch_metadata(grid, kernel, args):
    rows = args["rows"]
    return {
        "name": kernel.name,
        # This rank's q_b projection, then every rank's heads absorbed.
        "flops16": 2 * rows * Q_LORA * Q_COLUMNS
        + 2 * WORLD * rows * HEADS * Q_NOPE * KV_LORA,
        # q_a and the weights read, the projected rows pushed to and read back
        # from every rank, the FP8 query written and the latent rows copied.
        "bytes": rows * Q_LORA * 2
        + (Q_COLUMNS * Q_LORA + WORLD * HEADS * KV_LORA * Q_NOPE) * 2
        + 2 * WORLD * rows * Q_COLUMNS * 2
        + WORLD * rows * HEADS * OUT_HEAD
        + (rows * OUT_HEAD * 3 if args["WRITE_LATENT"] else 0),
    }


@gluon.jit(
    launch_metadata=_launch_metadata,
    do_not_specialize=["rows", "x_stride", "latent_stride", "slot_stride"],
)
def gluon_dsa_query_gather_gfx950(
    x_ptr,
    q_weight_ptr,
    w_uk_ptr,
    out_ptr,
    state_ptr,
    rows,
    x_stride,
    peers,
    latent_ptr,
    latent_stride,
    kv_ptr,
    kv_stride_t,
    kv_stride_p,
    slots_ptr,
    slot_stride,
    write_mask_ptr,
    RANK: gl.constexpr,
    COLUMNS: gl.constexpr,
    TILE_SPLITS: gl.constexpr,
    ROW_BOUND: gl.constexpr,
    STAGGER: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    WRITE_LATENT: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    HAS_WRITE_MASK: gl.constexpr,
    SANITIZE: gl.constexpr,
    MAX_FINITE: gl.constexpr,
    LATENT_ALIGNED: gl.constexpr,
):
    """Project, exchange, and absorb every rank's query blocks.

    Producers push ``[TILE, COLUMNS]`` blocks. Consumers absorb one head's
    slice of every rank into FP8 ``out``. With ``WRITE_LATENT``, trailing
    programs also write ``NUM_WARPS`` latent-cache rows each. Pointer and
    stride operands describe the query, weights, output, mailbox, and optional
    cache write; constexpr parameters select rank, launch tier, and cache
    behavior.
    """
    gl.static_assert(COLUMNS >= _MIN_COLUMNS, "a producer projects 16 columns or more")
    # Each producer pushes its [TILE, COLUMNS] block, with its own ready word,
    # as one contiguous run.
    COLUMN_BLOCKS: gl.constexpr = _Q_COLUMNS // COLUMNS
    HEAD_BLOCKS: gl.constexpr = _Q_HEAD // COLUMNS
    ROW_TILES: gl.constexpr = ROW_BOUND // _TILE
    SLOTS: gl.constexpr = ROW_TILES if ROW_TILES <= 2 else (4 if ROW_TILES <= 4 else 8)
    TILES_PER_SPLIT: gl.constexpr = (ROW_TILES + TILE_SPLITS - 1) // TILE_SPLITS
    K_STEPS_PER_WAVE: gl.constexpr = (_Q_LORA // 32) // NUM_WARPS
    HEAD_SPLITS: gl.constexpr = _WORLD // NUM_WARPS
    PRODUCERS: gl.constexpr = _WORLD * triton.cdiv(COLUMN_BLOCKS, _WORLD) * TILE_SPLITS
    CONSUMERS: gl.constexpr = HEAD_SPLITS * _WORLD * _HEADS
    PROGRAMS: gl.constexpr = PRODUCERS + CONSUMERS

    pid = gl.program_id(0)
    tid = _thread_ids(NUM_WARPS)
    # Each branch issues its weight loads before anything waits on this.
    epoch = gl.load(state_ptr + gl.minimum(pid, PROGRAMS - 1))

    if pid < PRODUCERS:
        xcd = pid % _WORLD
        producer = pid // _WORLD
        column_block = xcd + _WORLD * (producer // TILE_SPLITS)
        tile_split = producer % TILE_SPLITS
        if column_block < COLUMN_BLOCKS:
            mfma: gl.constexpr = gl.amd.AMDMFMALayout(
                version=4,
                instr_shape=[16, 16, 32],
                transposed=True,
                warps_per_cta=[NUM_WARPS, 1, 1],
            )
            a_layout: gl.constexpr = gl.DotOperandLayout(0, mfma, 8)
            b_layout: gl.constexpr = gl.DotOperandLayout(1, mfma, 8)
            wave_a = gl.arange(
                0,
                NUM_WARPS,
                layout=gl.SliceLayout(1, gl.SliceLayout(2, a_layout)),
            )
            row_a = gl.arange(
                0, _TILE, layout=gl.SliceLayout(0, gl.SliceLayout(2, a_layout))
            )
            k_a = gl.arange(
                0,
                32,
                layout=gl.SliceLayout(0, gl.SliceLayout(1, a_layout)),
            )
            wave_b = gl.arange(
                0,
                NUM_WARPS,
                layout=gl.SliceLayout(1, gl.SliceLayout(2, b_layout)),
            )
            k_b = gl.arange(
                0,
                32,
                layout=gl.SliceLayout(0, gl.SliceLayout(2, b_layout)),
            )
            column_b = gl.arange(
                0, COLUMNS, layout=gl.SliceLayout(0, gl.SliceLayout(1, b_layout))
            )

            # Announce this call and read the peers' announcements before the
            # weight loads, so that the free check later finds them arrived.
            own_free = cdna4.buffer.make_buffer_descriptor(
                (peers[RANK].to(gl.uint64) + _FREE_OFFSET).to(
                    gl.pointer_type(gl.int32)
                ),
                256,
            )
            if pid == 0:
                _publish_word(peers, _FREE_OFFSET, 256, RANK, epoch + 1, NUM_WARPS)
            free_seen = cdna4.buffer.atomic_load(
                own_free, tid, mask=tid < _WORLD, sem="relaxed", scope="sys"
            )
            gl.amd.hint.sched_barrier()
            weight_base = q_weight_ptr + column_block * COLUMNS * _Q_LORA
            weight_desc = cdna4.buffer.make_buffer_descriptor(
                gl.multiple_of(weight_base, 16), COLUMNS * _Q_LORA * 2
            )
            weights = ()
            for weight_step in gl.static_range(K_STEPS_PER_WAVE):
                # The packed order of pack_q_b: a lane's operand is one run.
                weight_offsets = (
                    (
                        (column_b[None, None, :] // 16) * (_Q_LORA // 32)
                        + wave_b[:, None, None] * K_STEPS_PER_WAVE
                        + weight_step
                    )
                    * 64
                    + column_b[None, None, :] % 16
                    + 16 * (k_b[None, :, None] // 8)
                ) * 8 + k_b[None, :, None] % 8
                weight_offsets = gl.max_contiguous(
                    gl.multiple_of(weight_offsets, [1, 8, 1]), [1, 8, 1]
                )
                weights += (cdna4.buffer.load(weight_desc, weight_offsets),)
            x_desc = cdna4.buffer.make_buffer_descriptor(
                gl.multiple_of(x_ptr, 16), rows * x_stride * 2
            )
            current = ()
            for input_step in gl.static_range(K_STEPS_PER_WAVE):
                current += (
                    _load_projection_rows(
                        x_desc,
                        rows,
                        x_stride,
                        tile_split,
                        wave_a,
                        row_a,
                        k_a,
                        input_step,
                        K_STEPS_PER_WAVE,
                    ),
                )
            area = (epoch & 1).to(gl.uint64) * _AREA_BYTES

            # Eight columns (16 bytes) per lane, so that every push is one
            # contiguous run of 16-byte stores.
            STORE_VECTOR: gl.constexpr = 8
            COLUMN_LANES: gl.constexpr = COLUMNS // STORE_VECTOR
            reduction_layout: gl.constexpr = gl.BlockedLayout(
                [NUM_WARPS, 1, STORE_VECTOR],
                [1, 64 // COLUMN_LANES, COLUMN_LANES],
                [1, NUM_WARPS, 1],
                [2, 1, 0],
            )
            store_layout: gl.constexpr = gl.SliceLayout(0, reduction_layout)
            reduction = gl.allocate_shared_memory(
                gl.float32,
                [NUM_WARPS, _TILE, COLUMNS],
                gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0]),
            )
            store_row = gl.arange(0, _TILE, layout=gl.SliceLayout(1, store_layout))
            store_column = gl.arange(0, COLUMNS, layout=gl.SliceLayout(0, store_layout))

            for iteration in gl.static_range(TILES_PER_SPLIT):
                tile = tile_split + iteration * TILE_SPLITS
                if iteration + 1 < TILES_PER_SPLIT:
                    following = ()
                    for following_step in gl.static_range(K_STEPS_PER_WAVE):
                        following += (
                            _load_projection_rows(
                                x_desc,
                                rows,
                                x_stride,
                                tile + TILE_SPLITS,
                                wave_a,
                                row_a,
                                k_a,
                                following_step,
                                K_STEPS_PER_WAVE,
                            ),
                        )
                gl.amd.hint.sched_barrier()
                if tile < gl.cdiv(rows, _TILE):
                    partial = gl.zeros([NUM_WARPS, _TILE, COLUMNS], gl.float32, mfma)
                    for mfma_step in gl.static_range(K_STEPS_PER_WAVE):
                        partial = cdna4.mfma(
                            current[mfma_step], weights[mfma_step], partial
                        )
                    reduction.store(partial)
                    gl.barrier()
                    if iteration == 0:
                        # Before the first remote store every peer must have
                        # started its previous call, whose consumers read the
                        # area this call writes.
                        _wait_words_from(
                            own_free, 0, _WORLD, epoch, free_seen, NUM_WARPS
                        )
                        if STAGGER > 0:
                            for _ in range(tile_split * STAGGER * 19):
                                sleep_one()
                    projected = gl.sum(reduction.load(reduction_layout), axis=0).to(
                        gl.bfloat16
                    )
                    data_offset = (
                        ((RANK * _MAX_TILES + tile) * COLUMN_BLOCKS + column_block)
                        * _TILE
                        + store_row[:, None]
                    ) * COLUMNS + store_column[None, :]
                    data_offset = gl.max_contiguous(
                        gl.multiple_of(data_offset, [1, STORE_VECTOR]),
                        [1, STORE_VECTOR],
                    )
                    # Plain stores: the peer memory is uncached, and the
                    # release wait below orders them before the ready word.
                    for peer_rank in gl.static_range(_WORLD):
                        data_desc = cdna4.buffer.make_buffer_descriptor(
                            gl.multiple_of(
                                (peers[peer_rank].to(gl.uint64) + area).to(
                                    gl.pointer_type(gl.bfloat16)
                                ),
                                16,
                            ),
                            _AREA_BYTES,
                        )
                        cdna4.buffer.store(
                            projected,
                            data_desc,
                            data_offset,
                            mask=(tile * _TILE + store_row[:, None]) < rows,
                        )
                    release_wait_vmem()
                    gl.barrier()
                    ready_index = (
                        RANK * _MAX_TILES + tile
                    ) * COLUMN_BLOCKS + column_block
                    _publish_word(
                        peers,
                        _READY_OFFSET,
                        _READY_BYTES,
                        ready_index,
                        epoch + 1,
                        NUM_WARPS,
                    )
                if iteration + 1 < TILES_PER_SPLIT:
                    current = following

    elif pid < PROGRAMS:
        consumer = pid - PRODUCERS
        split = consumer % HEAD_SPLITS
        head = consumer // HEAD_SPLITS
        source_rank = head // _HEADS
        local_head = head % _HEADS

        mfma: gl.constexpr = gl.amd.AMDMFMALayout(
            version=4,
            instr_shape=[16, 16, 32],
            transposed=True,
            warps_per_cta=[NUM_WARPS, 1, 1],
        )
        a_layout: gl.constexpr = gl.DotOperandLayout(0, mfma, 8)
        b_layout: gl.constexpr = gl.DotOperandLayout(1, mfma, 8)
        row_a = gl.arange(
            0, _TILE, layout=gl.SliceLayout(0, gl.SliceLayout(2, a_layout))
        )
        k_a = gl.arange(0, 32, layout=gl.SliceLayout(0, gl.SliceLayout(1, a_layout)))
        wave_b = gl.arange(
            0,
            NUM_WARPS,
            layout=gl.SliceLayout(1, gl.SliceLayout(2, b_layout)),
        )
        k_b = gl.arange(0, 32, layout=gl.SliceLayout(0, gl.SliceLayout(2, b_layout)))
        column_b = gl.arange(
            0, 64, layout=gl.SliceLayout(0, gl.SliceLayout(1, b_layout))
        )
        group = split * NUM_WARPS + wave_b
        weight_desc = cdna4.buffer.make_buffer_descriptor(
            gl.multiple_of(w_uk_ptr, 16),
            _WORLD * _HEADS * _KV_LORA * _Q_NOPE * 2,
        )
        weights = ()
        for weight_step in gl.static_range(4):
            weight_offsets = (
                (head * _KV_LORA + group[:, None, None] * 64 + column_b[None, None, :])
                * _Q_NOPE
                + weight_step * 32
                + k_b[None, :, None]
            )
            # Each consumer reads its W_UK slice once a call: stream it.
            weights += (
                cdna4.buffer.load(weight_desc, weight_offsets, cache_policy=_STREAM),
            )
        area = (epoch & 1).to(gl.uint64) * _AREA_BYTES
        own = peers[RANK].to(gl.uint64)
        own_ready = cdna4.buffer.make_buffer_descriptor(
            (own + _READY_OFFSET).to(gl.pointer_type(gl.int32)), _READY_BYTES
        )
        data_ptr = gl.multiple_of((own + area).to(gl.pointer_type(gl.bfloat16)), 16)
        # A head's tile is one contiguous run of [TILE, COLUMNS] blocks; it is
        # staged in LDS in the same block order so that every wave of the
        # direct-to-LDS copy writes one contiguous range, and read through
        # STAGED_LAYOUT as [TILE, Q_HEAD_PAD].
        STAGED_LAYOUT: gl.constexpr = _staged_layout(COLUMNS, _TILE)
        PE_COLUMNS: gl.constexpr = COLUMNS if COLUMNS > 32 else 32
        PE_BLOCKS: gl.constexpr = _Q_ROPE // PE_COLUMNS
        copy_layout: gl.constexpr = gl.BlockedLayout([8], [64], [NUM_WARPS], [0])
        copy_index = gl.arange(0, _TILE * _Q_HEAD_PAD, layout=copy_layout)
        query_shared = gl.allocate_shared_memory(
            gl.bfloat16,
            [SLOTS * _TILE * _Q_HEAD_PAD],
            gl.SwizzledSharedLayout(1, 1, 1, [0]),
        )
        query_layout: gl.constexpr = gl.SliceLayout(0, a_layout)
        pe_layout: gl.constexpr = gl.BlockedLayout(
            [1, 8],
            [512 // PE_COLUMNS, PE_COLUMNS // 8],
            [NUM_WARPS, 1],
            [1, 0],
        )
        pe_row = gl.arange(0, _TILE, layout=gl.SliceLayout(1, pe_layout))
        pe_column = gl.arange(0, PE_COLUMNS, layout=gl.SliceLayout(0, pe_layout))
        output_wave = gl.arange(
            0, NUM_WARPS, layout=gl.SliceLayout(1, gl.SliceLayout(2, mfma))
        )
        output_row = gl.arange(
            0, _TILE, layout=gl.SliceLayout(0, gl.SliceLayout(2, mfma))
        )
        output_column = gl.arange(
            0, 64, layout=gl.SliceLayout(0, gl.SliceLayout(1, mfma))
        )

        # Rounds: poll the flag words of every tile not yet done (lane i
        # takes block i % HEAD_SLOTS of tile i // HEAD_SLOTS), then copy and
        # absorb every tile whose words are all set. A round defers a tile
        # whose LDS slot another tile of the round takes.
        HEAD_SLOTS: gl.constexpr = (
            4 if HEAD_BLOCKS <= 4 else (8 if HEAD_BLOCKS <= 8 else 16)
        )
        tiles = gl.cdiv(rows, _TILE)
        poll_tile = tid // HEAD_SLOTS
        poll_block = tid % HEAD_SLOTS
        poll_live = (poll_tile < tiles) & (poll_block < HEAD_BLOCKS)
        poll_bit = gl.where(poll_live, 1 << (poll_tile & 31), 0)
        poll_index = (
            (source_rank * _MAX_TILES + poll_tile) * COLUMN_BLOCKS
            + local_head * HEAD_BLOCKS
            + poll_block
        )
        full = (1 << tiles) - 1
        done = tiles * 0
        # This head's rows of its source rank's block of ``out``.
        out_head = out_ptr + (source_rank * rows * _HEADS + local_head) * _OUT_HEAD
        while done != full:
            open_word = poll_live & ((poll_bit & done) == 0)
            seen = cdna4.buffer.atomic_load(
                own_ready, poll_index, mask=open_word, sem="relaxed", scope="sys"
            )
            missing = gl.reduce(
                gl.where(open_word & ((seen - (epoch + 1)) < 0), poll_bit, 0),
                0,
                _bit_or,
            )
            todo = full & ~(missing | done)
            if SLOTS < ROW_TILES:
                todo = todo & ~(todo << SLOTS)
            if todo == 0:
                sleep_one()
            else:
                for tile in gl.static_range(ROW_TILES):
                    if ((todo >> tile) & 1) != 0:
                        run = (
                            (source_rank * _MAX_TILES + tile) * _Q_COLUMNS
                            + local_head * _Q_HEAD
                        ) * _TILE
                        cdna4.async_copy.buffer_load_to_shared(
                            query_shared.slice(
                                (tile % SLOTS) * _TILE * _Q_HEAD_PAD,
                                _TILE * _Q_HEAD_PAD,
                            ),
                            data_ptr,
                            run + copy_index,
                            mask=copy_index < _TILE * _Q_HEAD,
                            cache_modifier=".cv",
                        )
                cdna4.async_copy.commit_group()
                cdna4.async_copy.wait_group(0)
                gl.barrier()
                for tile in gl.static_range(ROW_TILES):
                    if ((todo >> tile) & 1) != 0:
                        query_view = query_shared.slice(
                            (tile % SLOTS) * _TILE * _Q_HEAD_PAD,
                            _TILE * _Q_HEAD_PAD,
                        ).reinterpret(gl.bfloat16, [_TILE, _Q_HEAD_PAD], STAGED_LAYOUT)
                        absorbed = gl.zeros([NUM_WARPS, _TILE, 64], gl.float32, mfma)
                        for mfma_step in gl.static_range(4):
                            query_slice = query_view.slice(
                                mfma_step * 32, 32, dim=1
                            ).load(query_layout)
                            query = query_slice[None, :, :].broadcast_to(
                                NUM_WARPS, _TILE, 32
                            )
                            absorbed = cdna4.mfma(query, weights[mfma_step], absorbed)
                        absorbed = absorbed.to(gl.bfloat16).to(out_ptr.dtype.element_ty)
                        output_offsets = (
                            (tile * _TILE + output_row[None, :, None])
                            * (_HEADS * _OUT_HEAD)
                            + (split * NUM_WARPS + output_wave[:, None, None]) * 64
                            + output_column[None, None, :]
                        )
                        gl.store(
                            out_head + output_offsets,
                            absorbed,
                            mask=(tile * _TILE + output_row[None, :, None]) < rows,
                        )

                        pe_token = tile * _TILE + pe_row[:, None]
                        for pe_block in gl.static_range(PE_BLOCKS):
                            pe = query_view.slice(
                                _Q_NOPE + pe_block * PE_COLUMNS, PE_COLUMNS, dim=1
                            ).load(pe_layout)
                            output_pe = (
                                pe_token * (_HEADS * _OUT_HEAD)
                                + _KV_LORA
                                + pe_block * PE_COLUMNS
                                + pe_column[None, :]
                            )
                            gl.store(
                                out_head + output_pe,
                                pe.to(out_ptr.dtype.element_ty),
                                mask=(pe_token < rows)
                                & ((pe_token % HEAD_SPLITS) == split),
                            )
                done = done | todo
    elif WRITE_LATENT:
        if LATENT_ALIGNED:
            latent_stride = gl.multiple_of(latent_stride, 8)
        first = (pid - PROGRAMS) * NUM_WARPS
        nope_layout: gl.constexpr = gl.BlockedLayout(
            [1, 8], [1, 64], [NUM_WARPS, 1], [1, 0]
        )
        rope_layout: gl.constexpr = gl.BlockedLayout(
            [1, 1], [1, 64], [NUM_WARPS, 1], [1, 0]
        )
        _write_latent_part(
            latent_ptr,
            latent_stride,
            kv_ptr,
            kv_stride_t,
            kv_stride_p,
            slots_ptr,
            slot_stride,
            write_mask_ptr,
            rows,
            first,
            0,
            _KV_LORA,
            nope_layout,
            NUM_WARPS,
            PAGE_SIZE,
            HAS_WRITE_MASK,
            SANITIZE,
            MAX_FINITE,
        )
        _write_latent_part(
            latent_ptr,
            latent_stride,
            kv_ptr,
            kv_stride_t,
            kv_stride_p,
            slots_ptr,
            slot_stride,
            write_mask_ptr,
            rows,
            first,
            _KV_LORA,
            _Q_ROPE,
            rope_layout,
            NUM_WARPS,
            PAGE_SIZE,
            HAS_WRITE_MASK,
            SANITIZE,
            MAX_FINITE,
        )

    # Every program advances its own epoch word and those of the programs a
    # smaller grid does not launch, so that the words stay equal whichever
    # tier runs next; no program waits for another to finish the call.
    for extra in gl.static_range(triton.cdiv(_MAX_PROGRAMS, PROGRAMS)):
        target = pid + extra * PROGRAMS
        gl.store(
            state_ptr + target,
            epoch + 1,
            mask=(target < _MAX_PROGRAMS) & (pid < PROGRAMS),
        )


class GluonQueryGatherBuffers:
    """Shared peer storage and epochs for one TP8 query-gather collective.

    Attributes:
        rank: This rank's index in the collective.
        world: Number of ranks; always eight.
        peer: This rank's uncached peer-visible allocation.
        addresses: Device addresses of every rank's peer allocation.
        state: Per-program device epoch words shared by captured launches.
    """

    def __init__(self, cpu_group, rank: int, world: int, device: torch.device):
        """Collectively allocate this rank's peer-visible storage.

        Args:
            cpu_group: Gloo process group containing the eight TP ranks.
            rank: This rank's index in ``cpu_group``.
            world: Number of ranks; must be eight.
            device: Device on which to allocate the peer buffer and epochs.

        Every rank in the TP8 group must construct the buffers together.
        """
        if world != WORLD:
            raise ValueError(
                f"the fused query gather requires TP{WORLD}, got TP{world}"
            )
        self.rank = rank
        self.world = world
        self.peer = PeerBuffer(BUFFER_BYTES, cpu_group, rank, world, device)
        self.addresses = tuple(self.peer.addresses.tolist())
        # One epoch word per program of the widest grid.
        self.state = torch.zeros(MAX_PROGRAMS, dtype=torch.int32, device=device)
        torch.cuda.synchronize(device)


def launch_gluon_dsa_query_gather_gfx950(
    buffers: GluonQueryGatherBuffers,
    q_a: torch.Tensor,
    packed_q_b: torch.Tensor,
    w_uk: torch.Tensor,
    out: torch.Tensor,
    *,
    latent_write: LatentWrite | None = None,
    config: GluonQueryGatherConfig | None = None,
) -> torch.Tensor:
    """Project, gather, and absorb query rows into ``out``.

    Args:
        buffers: Collectively constructed peer storage and epochs.
        q_a: Normalized BF16 query rows ``[rows, 1536]``.
        packed_q_b: This rank's Q_B weight from :func:`pack_q_b`.
        w_uk: Every rank's contiguous BF16 W_UK heads.
        out: Contiguous FP8 E4M3 ``[8, rows, 12, 576]`` destination.
        latent_write: Optional latent-cache write performed in this launch.
        config: Optional explicit row-tier configuration; None selects it.

    Returns:
        ``out``, containing each rank's absorbed NoPE and RoPE query columns.
    """
    rows = q_a.shape[0] if q_a.dim() == 2 else 0
    if (
        not 0 < rows <= MAX_ROWS
        or q_a.shape != (rows, Q_LORA)
        or q_a.dtype != torch.bfloat16
        or q_a.stride(1) != 1
        or q_a.stride(0) % 8
        or packed_q_b.shape != (Q_COLUMNS, Q_LORA)
        or packed_q_b.dtype != torch.bfloat16
        or not packed_q_b.is_contiguous()
        or w_uk.shape != (WORLD * HEADS, KV_LORA, Q_NOPE)
        or w_uk.dtype != torch.bfloat16
        or not w_uk.is_contiguous()
        or out.shape != (WORLD, rows, HEADS, OUT_HEAD)
        or out.dtype != torch.float8_e4m3fn
        or not out.is_contiguous()
    ):
        raise ValueError("unsupported fused DCP query-gather inputs")
    selected = config or gluon_query_gather_config(rows)
    if rows > selected.bound:
        raise ValueError(
            f"the explicit query-gather config covers {selected.bound} rows, got {rows}"
        )
    producers, consumers = _grid(selected)
    writes = {
        "latent_ptr": q_a,
        "latent_stride": 0,
        "kv_ptr": out,
        "kv_stride_t": 0,
        "kv_stride_p": 0,
        "slots_ptr": buffers.state,
        "slot_stride": 0,
        "write_mask_ptr": None,
        "PAGE_SIZE": 1,
        "HAS_WRITE_MASK": False,
        "SANITIZE": False,
        "MAX_FINITE": 0.0,
        "LATENT_ALIGNED": False,
    }
    writers = 0
    if latent_write is not None:
        latent, kv_buffer, slots, write_mask, sanitize, max_finite = latent_write
        if (
            latent.shape != (rows, OUT_HEAD)
            or latent.stride(1) != 1
            or kv_buffer.dim() != 3
            or kv_buffer.shape[2] != OUT_HEAD
            or kv_buffer.stride(2) != 1
            or slots.shape != (rows,)
            or (write_mask is not None and write_mask.shape != (rows,))
        ):
            raise ValueError("the latent write does not cover the query's rows")
        writes.update(
            latent_ptr=latent,
            latent_stride=latent.stride(0),
            kv_ptr=kv_buffer,
            kv_stride_t=kv_buffer.stride(1),
            kv_stride_p=kv_buffer.stride(0),
            slots_ptr=slots,
            slot_stride=slots.stride(0),
            write_mask_ptr=write_mask,
            PAGE_SIZE=kv_buffer.shape[1],
            HAS_WRITE_MASK=write_mask is not None,
            SANITIZE=bool(sanitize),
            MAX_FINITE=float(max_finite),
            LATENT_ALIGNED=latent.stride(0) % 8 == 0,
        )
        writers = triton.cdiv(rows, selected.num_warps)
    gluon_dsa_query_gather_gfx950[(producers + consumers + writers,)](
        q_a,
        packed_q_b,
        w_uk,
        out,
        buffers.state,
        rows,
        q_a.stride(0),
        buffers.addresses,
        **writes,
        RANK=buffers.rank,
        COLUMNS=selected.columns,
        TILE_SPLITS=selected.tile_splits,
        ROW_BOUND=selected.bound,
        STAGGER=selected.stagger,
        NUM_WARPS=selected.num_warps,
        WRITE_LATENT=latent_write is not None,
        num_warps=selected.num_warps,
        **extern_compile_options(),
    )
    return out


__all__ = [
    "GluonQueryGatherBuffers",
    "GluonQueryGatherConfig",
    "LatentWrite",
    "launch_gluon_dsa_query_gather_gfx950",
    "gluon_query_gather_config",
    "pack_q_b",
]
